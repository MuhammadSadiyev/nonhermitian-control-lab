"""Experiment 01: Baseline verification, solver cross-check, blow-up scaling, and disorder stress-test."""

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

from src.metrics import compute_transmission_and_isolation
from src.models import (
    ControlParams,
    LatticeBatch,
    ModelName,
    integrate_rk4_gpu,
    make_disordered_batch,
    make_scipy_rhs_single,
)

MODELS: list[ModelName] = [
    "linear_nhse",
    "saturated_nhse",
    "energy_regulated_nhse",
    "power_barrier_nhse",
]


def run_test0_solver_crosscheck(device: torch.device, ctrl: ControlParams) -> dict:
    """Rule #4: Cross-check GPU RK4 (dt=0.005) against CPU SciPy DOP853 (rtol=1e-9, atol=1e-11)."""
    print("\n=== TEST 0: Solver Cross-Check (GPU RK4 vs CPU SciPy DOP853) ===")
    n_sites = 20
    dt = 0.005
    t_max = 40.0
    drive_amp = 0.05
    drive_omega = float(np.sqrt(0.5 + 2.0 * 1.0))

    batch = make_disordered_batch(
        batch_size=1,
        n_sites=n_sites,
        disorder_w=0.25,
        eps_val=0.6,
        bc="OBC",
        seed=123,
        device=device,
        dtype=torch.float64,
    )
    gen = torch.Generator(device="cpu").manual_seed(999)
    u0_cpu = 0.01 * torch.randn((1, n_sites), generator=gen, dtype=torch.float64)
    v0_cpu = 0.01 * torch.randn((1, n_sites), generator=gen, dtype=torch.float64)
    u0 = u0_cpu.to(device)
    v0 = v0_cpu.to(device)

    m_np = batch.m[0].cpu().numpy()
    c_np = batch.c[0].cpu().numpy()
    k0_np = batch.k0[0].cpu().numpy()
    k_np = batch.k[0].cpu().numpy()
    eps_np = batch.eps[0].cpu().numpy()
    y0_np = np.concatenate([u0_cpu[0].numpy(), v0_cpu[0].numpy()])

    results = {}
    all_passed = True
    for model in MODELS:
        res_gpu = integrate_rk4_gpu(
            batch,
            model=model,
            ctrl=ctrl,
            u0=u0,
            v0=v0,
            dt=dt,
            t_max=t_max,
            drive_site=0,
            drive_amp=drive_amp,
            drive_omega=drive_omega,
        )
        u_gpu = res_gpu["final_u"][0].cpu().numpy()
        v_gpu = res_gpu["final_v"][0].cpu().numpy()

        rhs_np = make_scipy_rhs_single(
            m_np, c_np, k0_np, k_np, eps_np, "OBC", model, ctrl,
            drive_site=0, drive_amp=drive_amp, drive_omega=drive_omega,
        )
        sol = solve_ivp(rhs_np, (0.0, t_max), y0_np, method="DOP853", rtol=1e-9, atol=1e-11)
        assert sol.success, f"SciPy DOP853 failed for {model}: {sol.message}"
        u_ref = sol.y[:n_sites, -1]
        v_ref = sol.y[n_sites:, -1]

        state_gpu = np.concatenate([u_gpu, v_gpu])
        state_ref = np.concatenate([u_ref, v_ref])
        rel_err = float(np.linalg.norm(state_gpu - state_ref) / (np.linalg.norm(state_ref) + 1e-15))
        passed = rel_err < 1e-4
        all_passed = all_passed and passed
        results[model] = {"rel_error": rel_err, "passed": passed}
        print(f"  {model:24s} | max_rel_err = {rel_err:.3e} | {'PASS' if passed else 'FAIL'}")

    if not all_passed:
        raise RuntimeError("Test 0 solver cross-check FAILED!")
    return results


def run_test1_stability_scaling(device: torch.device, ctrl: ControlParams) -> dict:
    """Test 1: Stability & Blow-Up Scaling across N, eps/k, and OBC vs PBC (zero external drive)."""
    print("\n=== TEST 1: Stability & Blow-Up Scaling (OBC vs PBC, T=150) ===")
    n_list = [10, 25, 50, 100]
    eps_list = [0.2, 0.5, 0.8, 1.2]
    bcs = ["OBC", "PBC"]
    dt = 0.005
    t_max = 150.0

    summary = {}
    for bc in bcs:
        summary[bc] = {}
        for n_sites in n_list:
            summary[bc][str(n_sites)] = {f"{e:.1f}": {} for e in eps_list}
            gen = torch.Generator(device="cpu").manual_seed(77 + n_sites)
            u0_single = 1e-3 * torch.randn((1, n_sites), generator=gen, dtype=torch.float64).to(device)
            u0_batch = u0_single.repeat(len(eps_list), 1)
            v0_batch = torch.zeros((len(eps_list), n_sites), device=device, dtype=torch.float64)

            base_batch = make_disordered_batch(
                batch_size=len(eps_list),
                n_sites=n_sites,
                disorder_w=0.0,
                eps_val=0.0,
                bc=bc,  # type: ignore[arg-type]
                seed=1,
                device=device,
                dtype=torch.float64,
            )
            for idx_e, eps_val in enumerate(eps_list):
                base_batch.eps[idx_e, :] = eps_val
                if bc == "OBC":
                    base_batch.eps[idx_e, -1] = 0.0

            for model in MODELS:
                res = integrate_rk4_gpu(
                    base_batch, model=model, ctrl=ctrl, u0=u0_batch, v0=v0_batch,
                    dt=dt, t_max=t_max, drive_site=None, drive_amp=0.0,
                )
                for idx_e, eps_val in enumerate(eps_list):
                    blown = bool(res["blown_up"][idx_e].item())
                    max_u = float(res["max_abs_u"][idx_e].item())
                    summary[bc][str(n_sites)][f"{eps_val:.1f}"][model] = {
                        "blown_up": blown,
                        "max_abs_u": max_u,
                    }

            for eps_val in eps_list:
                row = summary[bc][str(n_sites)][f"{eps_val:.1f}"]
                parts = []
                for m in MODELS:
                    val_str = "BLOW" if row[m]["blown_up"] else f"{row[m]['max_abs_u']:.3f}"
                    parts.append(f"{m[:6]}:{val_str}")
                status_str = " | ".join(parts)
                print(f"  {bc} N={n_sites:3d} eps/k={eps_val:.1f} -> {status_str}")
    return summary


def run_test2_disorder_stress(device: torch.device, ctrl: ControlParams) -> dict:
    """Test 2: 200-realization GPU Monte Carlo disorder stress-test."""
    print("\n=== TEST 2: Disorder Stress-Test (N=40, B=200 realizations, T=200) ===")
    n_sites = 40
    batch_size = 200
    dt = 0.005
    t_max = 200.0
    drive_amp = 0.05
    drive_omega = float(np.sqrt(0.5 + 2.0 * 1.0))
    w_list = [0.0, 0.15, 0.30, 0.45]
    eps_regimes = [0.6, 1.1]

    summary = {}
    for eps_val in eps_regimes:
        reg_key = f"eps_{eps_val:.1f}"
        summary[reg_key] = {}
        print(f"\n--- Regime eps/k = {eps_val:.1f} ---")
        for w in w_list:
            w_key = f"W_{w:.2f}"
            summary[reg_key][w_key] = {}
            batch = make_disordered_batch(
                batch_size=batch_size,
                n_sites=n_sites,
                disorder_w=w,
                eps_val=eps_val,
                bc="OBC",
                seed=1000 + int(round(w * 100)) + int(round(eps_val * 10)),
                device=device,
                dtype=torch.float64,
            )
            u0 = torch.zeros((2 * batch_size, n_sites), device=device, dtype=torch.float64)
            v0 = torch.zeros((2 * batch_size, n_sites), device=device, dtype=torch.float64)
            dual_batch = LatticeBatch(
                m=torch.cat([batch.m, batch.m], dim=0),
                c=torch.cat([batch.c, batch.c], dim=0),
                k0=torch.cat([batch.k0, batch.k0], dim=0),
                k=torch.cat([batch.k, batch.k], dim=0),
                eps=torch.cat([batch.eps, batch.eps], dim=0),
                bc=batch.bc,
            )
            drive_sites = torch.cat(
                [
                    torch.zeros(batch_size, device=device, dtype=torch.long),
                    torch.full((batch_size,), n_sites - 1, device=device, dtype=torch.long),
                ],
                dim=0,
            )

            for model in MODELS:
                t0 = time.perf_counter()
                both = integrate_rk4_gpu(
                    dual_batch, model=model, ctrl=ctrl, u0=u0, v0=v0,
                    dt=dt, t_max=t_max,
                    drive_site=drive_sites, drive_amp=drive_amp, drive_omega=drive_omega,
                    record_sites=(0, n_sites - 1), record_start_frac=0.6,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0

                rec_u_np = both["rec_u"].cpu().numpy()
                rec_p_np = both["rec_power"].cpu().numpy()
                blown_np = both["blown_up"].cpu().numpy()

                m = compute_transmission_and_isolation(
                    rec_u_np[:batch_size],
                    rec_u_np[batch_size:],
                    rec_p_np[:batch_size],
                    blown_np[:batch_size],
                    blown_np[batch_size:],
                    dt=dt,
                    drive_omega=drive_omega,
                )

                blown_pct = float(100.0 * np.mean(m["blown_up"]))
                stable_mask = ~m["blown_up"]

                def stats(arr: np.ndarray) -> dict:
                    valid = arr[stable_mask]
                    if len(valid) == 0:
                        return {"median": None, "p10": None, "p90": None}
                    return {
                        "median": float(np.median(valid)),
                        "p10": float(np.percentile(valid, 10)),
                        "p90": float(np.percentile(valid, 90)),
                    }

                entry = {
                    "n_realizations": batch_size,
                    "n_stable": int(np.sum(stable_mask)),
                    "blown_pct": blown_pct,
                    "isolation_db": stats(m["isolation_db"]),
                    "rms_fwd": stats(m["rms_fwd"]),
                    "rms_bwd": stats(m["rms_bwd"]),
                    "thd_pct": stats(m["thd_pct"]),
                    "spurious_pct": stats(m["spurious_pct"]),
                    "mean_power_per_cell": stats(m["mean_power_per_cell"]),
                    "runtime_s": float(elapsed),
                }
                summary[reg_key][w_key][model] = entry

                iso_med = entry["isolation_db"]["median"]
                fwd_med = entry["rms_fwd"]["median"]
                thd_med = entry["thd_pct"]["median"]
                pwr_med = entry["mean_power_per_cell"]["median"]
                iso_s = f"{iso_med:6.2f}" if iso_med is not None else "   N/A"
                fwd_s = f"{fwd_med:.4f}" if fwd_med is not None else "   N/A"
                thd_s = f"{thd_med:5.1f}%" if thd_med is not None else "  N/A"
                pwr_s = f"{pwr_med:.4f}" if pwr_med is not None else "   N/A"
                print(
                    f"  W={w:.2f} | {model:22s} | blow={blown_pct:5.1f}% | "
                    f"iso={iso_s} dB | fwd={fwd_s} | THD={thd_s} | pwr={pwr_s} ({elapsed:.1f}s)"
                )
    return summary


def run_test3_self_oscillation_check(device: torch.device, ctrl: ControlParams) -> dict:
    """Test 3: Zero-drive autonomous limit-cycle / self-oscillation check (50 realizations)."""
    print("\n=== TEST 3: Zero-Drive Self-Oscillation Check (N=40, B=50, T=200) ===")
    n_sites = 40
    batch_size = 50
    dt = 0.005
    t_max = 200.0
    summary = {}

    for eps_val in [0.6, 1.1]:
        reg_key = f"eps_{eps_val:.1f}"
        summary[reg_key] = {}
        for w in [0.0, 0.30]:
            w_key = f"W_{w:.2f}"
            summary[reg_key][w_key] = {}
            batch = make_disordered_batch(
                batch_size=batch_size,
                n_sites=n_sites,
                disorder_w=w,
                eps_val=eps_val,
                bc="OBC",
                seed=5000 + int(round(w * 100)) + int(round(eps_val * 10)),
                device=device,
                dtype=torch.float64,
            )
            gen = torch.Generator(device="cpu").manual_seed(777)
            u0 = 1e-3 * torch.randn((batch_size, n_sites), generator=gen, dtype=torch.float64).to(device)
            v0 = torch.zeros((batch_size, n_sites), device=device, dtype=torch.float64)

            for model in MODELS:
                res = integrate_rk4_gpu(
                    batch, model=model, ctrl=ctrl, u0=u0, v0=v0,
                    dt=dt, t_max=t_max, drive_site=None, drive_amp=0.0,
                    record_sites=(0, n_sites - 1), record_start_frac=0.6,
                )
                blown = res["blown_up"].cpu().numpy()
                rx = res["rec_u"][:, :, 1].cpu().numpy()
                rms_rx = np.sqrt(np.mean(rx**2, axis=-1))
                stable_rms = rms_rx[~blown]
                med_rms = float(np.median(stable_rms)) if len(stable_rms) > 0 else None
                max_rms = float(np.max(stable_rms)) if len(stable_rms) > 0 else None
                blown_pct = float(100.0 * np.mean(blown))
                summary[reg_key][w_key][model] = {
                    "blown_pct": blown_pct,
                    "ss_rms_median": med_rms,
                    "ss_rms_max": max_rms,
                }
                med_s = f"{med_rms:.3e}" if med_rms is not None else "N/A"
                print(f"  eps={eps_val:.1f} W={w:.2f} | {model:22s} | blow={blown_pct:5.1f}% | zero-drive RMS={med_s}")
    return summary


def make_overview_plot(summary: dict, out_path: Path) -> None:
    """Create a 2x2 figure summarizing isolation, blow-up, forward RMS, and THD."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    w_vals = [0.0, 0.15, 0.30, 0.45]
    colors = {
        "linear_nhse": "#1f77b4",
        "saturated_nhse": "#ff7f0e",
        "energy_regulated_nhse": "#2ca02c",
        "power_barrier_nhse": "#d62728",
    }

    t2 = summary["test2_disorder"]
    for col, eps_key in enumerate(["eps_0.6", "eps_1.1"]):
        ax_iso = axes[0, col]
        ax_thd = axes[1, col]
        for model in MODELS:
            isos, p10s, p90s, thds, blows = [], [], [], [], []
            for w in w_vals:
                e = t2[eps_key][f"W_{w:.2f}"][model]
                blows.append(e["blown_pct"])
                isos.append(e["isolation_db"]["median"] if e["isolation_db"]["median"] is not None else np.nan)
                p10s.append(e["isolation_db"]["p10"] if e["isolation_db"]["p10"] is not None else np.nan)
                p90s.append(e["isolation_db"]["p90"] if e["isolation_db"]["p90"] is not None else np.nan)
                thds.append(e["thd_pct"]["median"] if e["thd_pct"]["median"] is not None else np.nan)

            ax_iso.plot(w_vals, isos, marker="o", label=f"{model} (max blow {max(blows):.0f}%)", color=colors[model])
            ax_iso.fill_between(w_vals, p10s, p90s, color=colors[model], alpha=0.15)
            ax_thd.plot(w_vals, thds, marker="s", label=model, color=colors[model])

        ax_iso.set_title(f"Isolation (dB) vs Disorder ({eps_key.replace('_', '=')})")
        ax_iso.set_xlabel("Disorder strength W")
        ax_iso.set_ylabel("Isolation [dB]")
        ax_iso.grid(True, alpha=0.3)
        ax_iso.legend(fontsize=8)

        ax_thd.set_title(f"Receiver THD (%) vs Disorder ({eps_key.replace('_', '=')})")
        ax_thd.set_xlabel("Disorder strength W")
        ax_thd.set_ylabel("THD [%]")
        ax_thd.grid(True, alpha=0.3)
        ax_thd.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Experiment 01, but torch.cuda.is_available() is False.")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Using device: {device} ({gpu_name})")

    ctrl = ControlParams()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "device": gpu_name,
        "control_params": ctrl.__dict__,
        "test0_crosscheck": run_test0_solver_crosscheck(device, ctrl),
        "test1_stability": run_test1_stability_scaling(device, ctrl),
        "test2_disorder": run_test2_disorder_stress(device, ctrl),
        "test3_self_oscillation": run_test3_self_oscillation_check(device, ctrl),
    }

    json_path = results_dir / "exp01_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = results_dir / "exp01_overview.png"
    make_overview_plot(summary, plot_path)
    print(f"\nSaved summary -> {json_path}")
    print(f"Saved figure  -> {plot_path}")


if __name__ == "__main__":
    main()
