"""Experiment 02 (Phase 2.1): Testing Gyroscopic-Lyapunov coupled control against all 4 Gate-2 criteria."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_spectral_thd
from src.models_phase2 import (
    Phase2Batch,
    Phase2ModelName,
    Phase2Params,
    check_linear_eigenvalues_batch,
    compute_linear_frf,
    integrate_rk4_p2_gpu,
    make_phase2_batch,
    make_scipy_rhs_p2_single,
)

MODELS: list[Phase2ModelName] = [
    "passive_chain",
    "gyro_only",
    "gyro_lyapunov_exact",
    "gyro_nl_hybrid",
    "threshold_gated_nhse",
]


def run_check_20a_crosscheck(device: torch.device) -> dict:
    """Rule #4: Cross-check GPU RK4 vs CPU SciPy DOP853 for all 5 Phase 2 models."""
    print("\n=== CHECK 2.0A: Solver Cross-Check (GPU RK4 vs CPU SciPy DOP853) ===")
    params = Phase2Params(g_val=4.0, gamma_ratio=0.95)
    n_sites = 20
    dt = 0.005
    t_max = 40.0
    drive_amp = 0.05
    drive_omega = 2.0

    batch = make_phase2_batch(
        batch_size=1, n_sites=n_sites, disorder_w=0.25, params=params,
        bc="OBC", seed=321, device=device, dtype=torch.float64,
    )
    gen = torch.Generator(device="cpu").manual_seed(888)
    u0_cpu = 0.01 * torch.randn((1, n_sites), generator=gen, dtype=torch.float64)
    v0_cpu = 0.01 * torch.randn((1, n_sites), generator=gen, dtype=torch.float64)
    u0, v0 = u0_cpu.to(device), v0_cpu.to(device)

    m_np = batch.m[0].cpu().numpy()
    c_np = batch.c[0].cpu().numpy()
    k0_np = batch.k0[0].cpu().numpy()
    k_np = batch.k[0].cpu().numpy()
    g_np = batch.g[0].cpu().numpy()
    eps_t_np = batch.eps_t[0].cpu().numpy()
    y0_np = np.concatenate([u0_cpu[0].numpy(), v0_cpu[0].numpy()])

    results = {}
    all_passed = True
    for model in MODELS:
        res_gpu = integrate_rk4_p2_gpu(
            batch, model=model, params=params, u0=u0, v0=v0,
            dt=dt, t_max=t_max, drive_site=0, drive_amp=drive_amp, drive_omega=drive_omega,
        )
        state_gpu = np.concatenate([res_gpu["final_u"][0].cpu().numpy(), res_gpu["final_v"][0].cpu().numpy()])

        rhs_np = make_scipy_rhs_p2_single(
            m_np, c_np, k0_np, k_np, g_np, eps_t_np, "OBC", model, params,
            drive_site=0, drive_amp=drive_amp, drive_omega=drive_omega,
        )
        sol = solve_ivp(rhs_np, (0.0, t_max), y0_np, method="DOP853", rtol=1e-9, atol=1e-11)
        assert sol.success, f"SciPy failed for {model}: {sol.message}"
        state_ref = sol.y[:, -1]

        rel_err = float(np.linalg.norm(state_gpu - state_ref) / (np.linalg.norm(state_ref) + 1e-15))
        passed = rel_err < 1e-4
        all_passed = all_passed and passed
        results[model] = {"rel_error": rel_err, "passed": passed}
        print(f"  {model:22s} | max_rel_err = {rel_err:.3e} | {'PASS' if passed else 'FAIL'}")

    if not all_passed:
        raise RuntimeError("Check 2.0A solver cross-check FAILED!")
    return results


def run_check_20b_lyapunov_theorem() -> dict:
    """Verify exact 2N x 2N eigenvalues across 1,000 disordered chains (OBC & PBC, W=0.45)."""
    print("\n=== CHECK 2.0B: Analytical Lyapunov Eigenvalue Stress-Check (1,000 chains/case) ===")
    summary = {}
    for bc in ["OBC", "PBC"]:
        summary[bc] = {}
        for g_val in [1.0, 4.0, 10.0]:
            params = Phase2Params(g_val=g_val, gamma_ratio=0.95)
            batch = make_phase2_batch(
                batch_size=1000, n_sites=40, disorder_w=0.45, params=params,
                bc=bc, seed=4200 + int(g_val * 10), device=None, dtype=torch.float64,
            )
            max_re_safe = check_linear_eigenvalues_batch(batch, gamma_ratio=0.95)
            n_unstable_safe = int(np.sum(max_re_safe >= 0.0))

            max_re_violated = check_linear_eigenvalues_batch(batch, gamma_ratio=1.50)
            n_unstable_violated = int(np.sum(max_re_violated >= 0.0))

            entry = {
                "safe_gamma_0.95": {
                    "n_unstable": n_unstable_safe,
                    "worst_max_re": float(np.max(max_re_safe)),
                    "median_max_re": float(np.median(max_re_safe)),
                },
                "violated_gamma_1.50": {
                    "n_unstable": n_unstable_violated,
                    "worst_max_re": float(np.max(max_re_violated)),
                },
            }
            summary[bc][f"g_{g_val:.1f}"] = entry
            print(
                f"  {bc} g={g_val:4.1f} | safe (gamma=0.95*min c/m): unstable={n_unstable_safe}/1000 "
                f"(worst Re={entry['safe_gamma_0.95']['worst_max_re']:.5f}) | "
                f"violated (1.50): unstable={n_unstable_violated}/1000"
            )
            if n_unstable_safe > 0:
                raise RuntimeError(f"Lyapunov condition failed unexpectedly at {bc}, g={g_val}!")
    return summary


def run_check_21_self_oscillation(device: torch.device) -> dict:
    """Gate 2 Criteria #1 & #2: Zero blow-up and zero self-oscillation under tiny (1e-3) and large (0.5) kicks."""
    print("\n=== CHECK 2.1: Zero-Drive Self-Oscillation (Tiny=1e-3 & Large=0.5 kicks, N=40, W=0.30) ===")
    params = Phase2Params(g_val=4.0, gamma_ratio=0.95)
    n_sites = 40
    batch_size = 50
    dt = 0.005
    t_max = 200.0
    summary = {}

    for bc in ["OBC", "PBC"]:
        summary[bc] = {}
        batch = make_phase2_batch(
            batch_size=batch_size, n_sites=n_sites, disorder_w=0.30, params=params,
            bc=bc, seed=6000 + (0 if bc == "OBC" else 1), device=device, dtype=torch.float64,
        )
        for kick_label, kick_amp in [("tiny_1e-3", 1e-3), ("large_0.5", 0.5)]:
            summary[bc][kick_label] = {}
            gen = torch.Generator(device="cpu").manual_seed(900)
            u0 = kick_amp * torch.randn((batch_size, n_sites), generator=gen, dtype=torch.float64).to(device)
            v0 = torch.zeros((batch_size, n_sites), device=device, dtype=torch.float64)

            for model in MODELS:
                res = integrate_rk4_p2_gpu(
                    batch, model=model, params=params, u0=u0, v0=v0,
                    dt=dt, t_max=t_max, drive_site=None, drive_amp=0.0,
                    record_sites=(0, n_sites - 1), record_start_frac=0.75,
                )
                blown = res["blown_up"].cpu().numpy()
                rx = res["rec_u"][:, :, 1].cpu().numpy()
                rms_rx = np.sqrt(np.mean(rx**2, axis=-1))
                stable_rms = rms_rx[~blown]
                med_rms = float(np.median(stable_rms)) if len(stable_rms) > 0 else None
                max_rms = float(np.max(stable_rms)) if len(stable_rms) > 0 else None
                blown_pct = float(100.0 * np.mean(blown))
                summary[bc][kick_label][model] = {
                    "blown_pct": blown_pct,
                    "ss_rms_median": med_rms,
                    "ss_rms_max": max_rms,
                }
                med_s = f"{med_rms:.3e}" if med_rms is not None else "N/A"
                max_s = f"{max_rms:.3e}" if max_rms is not None else "N/A"
                print(f"  {bc} {kick_label:9s} | {model:20s} | blow={blown_pct:5.1f}% | med_RMS={med_s} | max_RMS={max_s}")
    return summary


def run_check_22_frf_and_disorder(device: torch.device) -> dict:
    """Scan FRF to find passband optimum, cross-check RK4 vs FRF, and run 100-realization disorder stress-test."""
    print("\n=== CHECK 2.2A: Exact Frequency-Response (FRF) Scan (N=40, OBC, W=0.0 & W=0.30) ===")
    omegas = np.linspace(0.2, 6.0, 117)
    n_sites = 40
    drive_amp = 0.05
    frf_summary = {}
    chosen_omegas = {}

    for g_val in [1.0, 4.0]:
        reg_key = f"g_{g_val:.1f}"
        frf_summary[reg_key] = {}
        params = Phase2Params(g_val=g_val, gamma_ratio=0.95)
        b_clean = make_phase2_batch(1, n_sites, 0.0, params, bc="OBC", seed=1)
        b_dis = make_phase2_batch(50, n_sites, 0.30, params, bc="OBC", seed=777)

        for w_label, b_cur in [("W_0.00", b_clean), ("W_0.30", b_dis)]:
            frf_summary[reg_key][w_label] = {}
            for m_lin in ["passive_chain", "gyro_only", "gyro_lyapunov_exact"]:
                frf = compute_linear_frf(b_cur, omegas, model=m_lin, gamma_ratio=0.95, drive_amp=drive_amp)  # type: ignore[arg-type]
                med_fwd = np.median(frf["fwd_rms"], axis=0)
                med_bwd = np.median(frf["bwd_rms"], axis=0)
                med_iso = np.median(frf["iso_db"], axis=0)

                best_fwd_idx = int(np.argmax(med_fwd))
                # Best omega balancing strong transmission (fwd >= 1e-4) and isolation
                viable = med_fwd >= 1e-4
                if np.any(viable):
                    score = np.where(viable, med_iso + 10.0 * np.log10(med_fwd + 1e-12), -1e9)
                    best_combo_idx = int(np.argmax(score))
                else:
                    best_combo_idx = best_fwd_idx

                frf_summary[reg_key][w_label][m_lin] = {
                    "omegas": omegas.tolist(),
                    "med_fwd": med_fwd.tolist(),
                    "med_bwd": med_bwd.tolist(),
                    "med_iso_db": med_iso.tolist(),
                    "peak_fwd_omega": float(omegas[best_fwd_idx]),
                    "peak_fwd_rms": float(med_fwd[best_fwd_idx]),
                    "peak_fwd_iso_db": float(med_iso[best_fwd_idx]),
                    "opt_omega": float(omegas[best_combo_idx]),
                    "opt_fwd_rms": float(med_fwd[best_combo_idx]),
                    "opt_bwd_rms": float(med_bwd[best_combo_idx]),
                    "opt_iso_db": float(med_iso[best_combo_idx]),
                }
                print(
                    f"  {reg_key} {w_label} | {m_lin:20s} | peak_fwd={med_fwd[best_fwd_idx]:.4e}@{omegas[best_fwd_idx]:.2f} "
                    f"(iso={med_iso[best_fwd_idx]:6.2f} dB) | opt_iso={med_iso[best_combo_idx]:6.2f} dB@{omegas[best_combo_idx]:.2f} "
                    f"(fwd={med_fwd[best_combo_idx]:.4e})"
                )

        # Pick omega maximizing gyro_lyapunov_exact clean transmission + isolation on W=0.30
        chosen_omegas[reg_key] = frf_summary[reg_key]["W_0.30"]["gyro_lyapunov_exact"]["opt_omega"]

    print("\n=== CHECK 2.2B: Time-Domain Disorder Stress-Test (N=40, B=100, T=200) ===")
    dt = 0.005
    t_max = 200.0
    batch_size = 100
    w_list = [0.0, 0.15, 0.30, 0.45]
    td_summary = {}

    for g_val in [1.0, 4.0]:
        reg_key = f"g_{g_val:.1f}"
        drive_omega = chosen_omegas[reg_key]
        params = Phase2Params(g_val=g_val, gamma_ratio=0.95)
        td_summary[reg_key] = {"drive_omega": drive_omega, "by_W": {}}
        print(f"\n--- Regime {reg_key} at drive_omega = {drive_omega:.3f} rad/s ---")

        for w in w_list:
            w_key = f"W_{w:.2f}"
            td_summary[reg_key]["by_W"][w_key] = {}
            batch = make_phase2_batch(
                batch_size=batch_size, n_sites=n_sites, disorder_w=w, params=params,
                bc="OBC", seed=8000 + int(round(w * 100)) + int(round(g_val * 10)),
                device=device, dtype=torch.float64,
            )
            dual_batch = Phase2Batch(
                m=torch.cat([batch.m, batch.m], dim=0),
                c=torch.cat([batch.c, batch.c], dim=0),
                k0=torch.cat([batch.k0, batch.k0], dim=0),
                k=torch.cat([batch.k, batch.k], dim=0),
                g=torch.cat([batch.g, batch.g], dim=0),
                eps_t=torch.cat([batch.eps_t, batch.eps_t], dim=0),
                gamma_base=torch.cat([batch.gamma_base, batch.gamma_base], dim=0),
                gamma0=torch.cat([batch.gamma0, batch.gamma0], dim=0),
                delta_gamma=torch.cat([batch.delta_gamma, batch.delta_gamma], dim=0),
                bc=batch.bc,
            )
            u0 = torch.zeros((2 * batch_size, n_sites), device=device, dtype=torch.float64)
            v0 = torch.zeros((2 * batch_size, n_sites), device=device, dtype=torch.float64)
            drive_sites = torch.cat(
                [
                    torch.zeros(batch_size, device=device, dtype=torch.long),
                    torch.full((batch_size,), n_sites - 1, device=device, dtype=torch.long),
                ],
                dim=0,
            )

            for model in MODELS:
                t0 = time.perf_counter()
                both = integrate_rk4_p2_gpu(
                    dual_batch, model=model, params=params, u0=u0, v0=v0,
                    dt=dt, t_max=t_max, drive_site=drive_sites,
                    drive_amp=drive_amp, drive_omega=drive_omega,
                    record_sites=(0, n_sites - 1), record_start_frac=0.6,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                rec_u = both["rec_u"].cpu().numpy()
                rec_p = both["rec_power"].cpu().numpy()
                blown_all = both["blown_up"].cpu().numpy()

                u_fwd_rx = rec_u[:batch_size, :, 1]
                u_bwd_rx = rec_u[batch_size:, :, 0]
                rms_fwd = np.sqrt(np.mean(u_fwd_rx**2, axis=-1))
                rms_bwd = np.sqrt(np.mean(u_bwd_rx**2, axis=-1))
                iso_db = 20.0 * np.log10(np.maximum(rms_fwd, 1e-300) / np.maximum(rms_bwd, 1e-300))
                spec = compute_spectral_thd(u_fwd_rx, dt=dt, drive_omega=drive_omega)
                mean_pwr = np.mean(rec_p[:batch_size], axis=-1)
                either_blown = blown_all[:batch_size] | blown_all[batch_size:]
                blown_pct = float(100.0 * np.mean(either_blown))
                stable_mask = ~either_blown

                def stats(arr: np.ndarray) -> dict:
                    v = arr[stable_mask]
                    if len(v) == 0:
                        return {"median": None, "p10": None, "p90": None}
                    return {
                        "median": float(np.median(v)),
                        "p10": float(np.percentile(v, 10)),
                        "p90": float(np.percentile(v, 90)),
                    }

                entry = {
                    "blown_pct": blown_pct,
                    "isolation_db": stats(iso_db),
                    "rms_fwd": stats(rms_fwd),
                    "rms_bwd": stats(rms_bwd),
                    "thd_pct": stats(spec["thd_pct"]),
                    "spurious_pct": stats(spec["spurious_pct"]),
                    "mean_power_per_cell": stats(mean_pwr),
                    "runtime_s": float(elapsed),
                }
                td_summary[reg_key]["by_W"][w_key][model] = entry

                print(
                    f"  W={w:.2f} | {model:20s} | blow={blown_pct:4.1f}% | "
                    f"iso={entry['isolation_db']['median']:6.2f} dB | "
                    f"fwd={entry['rms_fwd']['median']:.3e} | bwd={entry['rms_bwd']['median']:.3e} | "
                    f"THD={entry['thd_pct']['median']:4.1f}% (p90 {entry['thd_pct']['p90']:4.1f}%) | "
                    f"spur={entry['spurious_pct']['median']:4.1f}% (p90 {entry['spurious_pct']['p90']:5.1f}%) | "
                    f"pwr={entry['mean_power_per_cell']['median']:.3e} ({elapsed:.1f}s)"
                )

        # Cross-check RK4 W=0.00 against exact FRF for gyro_lyapunov_exact
        frf_check = compute_linear_frf(
            make_phase2_batch(1, n_sites, 0.0, params, bc="OBC", seed=1),
            np.array([drive_omega]),
            model="gyro_lyapunov_exact",
            gamma_ratio=0.95,
            drive_amp=drive_amp,
        )
        rk4_e = td_summary[reg_key]["by_W"]["W_0.00"]["gyro_lyapunov_exact"]
        td_summary[reg_key]["frf_vs_rk4_w0"] = {
            "frf_fwd_rms": float(frf_check["fwd_rms"][0, 0]),
            "rk4_fwd_rms": rk4_e["rms_fwd"]["median"],
            "frf_bwd_rms": float(frf_check["bwd_rms"][0, 0]),
            "rk4_bwd_rms": rk4_e["rms_bwd"]["median"],
            "frf_iso_db": float(frf_check["iso_db"][0, 0]),
            "rk4_iso_db": rk4_e["isolation_db"]["median"],
        }
        print(
            f"  [FRF vs RK4 W=0 check] FRF iso={frf_check['iso_db'][0,0]:.2f} dB (fwd={frf_check['fwd_rms'][0,0]:.3e}) "
            f"vs RK4 iso={rk4_e['isolation_db']['median']:.2f} dB (fwd={rk4_e['rms_fwd']['median']:.3e})"
        )

    return {"frf": frf_summary, "time_domain": td_summary}


def make_overview_plot(summary: dict, out_path: Path) -> None:
    """Plot FRF comparison (g=1, g=4) and disorder robustness across Phase 2 models."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)

    # Top row: FRF Forward RMS & Isolation for g=1.0 and g=4.0 at W=0.30
    frf_g4 = summary["check22"]["frf"]["g_4.0"]["W_0.30"]
    lin_colors = {"passive_chain": "#7f7f7f", "gyro_only": "#1f77b4", "gyro_lyapunov_exact": "#2ca02c"}
    for m_lin, col in lin_colors.items():
        d = frf_g4[m_lin]
        axes[0, 0].semilogy(d["omegas"], np.maximum(d["med_fwd"], 1e-12), label=m_lin, color=col)
        axes[0, 1].plot(d["omegas"], d["med_iso_db"], label=m_lin, color=col)
    axes[0, 0].set_title("FRF Forward RMS (g=4.0, W=0.30)")
    axes[0, 0].set_xlabel("Frequency omega [rad/s]")
    axes[0, 0].set_ylabel("Forward RMS (site N-1)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].set_title("FRF Isolation dB (g=4.0, W=0.30)")
    axes[0, 1].set_xlabel("Frequency omega [rad/s]")
    axes[0, 1].set_ylabel("Isolation [dB]")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    # Bottom row: Time-domain isolation and spurious_pct vs W at g=4.0
    w_vals = [0.0, 0.15, 0.30, 0.45]
    td_g4 = summary["check22"]["time_domain"]["g_4.0"]["by_W"]
    m_colors = {
        "passive_chain": "#7f7f7f",
        "gyro_only": "#1f77b4",
        "gyro_lyapunov_exact": "#2ca02c",
        "gyro_nl_hybrid": "#9467bd",
        "threshold_gated_nhse": "#d62728",
    }
    for model, col in m_colors.items():
        isos = [td_g4[f"W_{w:.2f}"][model]["isolation_db"]["median"] for w in w_vals]
        spurs = [td_g4[f"W_{w:.2f}"][model]["spurious_pct"]["p90"] for w in w_vals]
        axes[1, 0].plot(w_vals, isos, marker="o", label=model, color=col)
        axes[1, 1].plot(w_vals, spurs, marker="s", label=model, color=col)

    axes[1, 0].set_title(f"Time-Domain Isolation vs Disorder (g=4.0, w={summary['check22']['time_domain']['g_4.0']['drive_omega']:.2f})")
    axes[1, 0].set_xlabel("Disorder W")
    axes[1, 0].set_ylabel("Median Isolation [dB]")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].set_title("90th-Percentile Spurious Frequency Ratio vs Disorder")
    axes[1, 1].set_xlabel("Disorder W")
    axes[1, 1].set_ylabel("Spurious p90 [%]")
    axes[1, 1].axhline(5.0, color="k", linestyle="--", linewidth=1, label="Gate 2 limit (5%)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    device = torch.device("cuda")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "device": torch.cuda.get_device_name(0),
        "check20a_crosscheck": run_check_20a_crosscheck(device),
        "check20b_lyapunov_theorem": run_check_20b_lyapunov_theorem(),
        "check21_self_oscillation": run_check_21_self_oscillation(device),
        "check22": run_check_22_frf_and_disorder(device),
    }

    json_path = results_dir / "exp02_phase2_1_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = results_dir / "exp02_phase2_1_overview.png"
    make_overview_plot(summary, plot_path)
    print(f"\nSaved summary -> {json_path}")
    print(f"Saved figure  -> {plot_path}")


if __name__ == "__main__":
    main()
