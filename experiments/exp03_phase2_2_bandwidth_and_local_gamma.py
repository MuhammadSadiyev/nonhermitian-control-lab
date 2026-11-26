"""Experiment 03 (Phase 2.2): Analytical isolation law, (g, omega) passband map, and local-gamma audit."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_spectral_thd
from src.models_phase2 import (
    Phase2Batch,
    Phase2ModelName,
    Phase2Params,
    compute_linear_frf,
    integrate_rk4_p2_gpu,
    make_phase2_batch,
)


def analytical_isolation_db(k: np.ndarray, g: np.ndarray, gamma: float, omega: float) -> np.ndarray:
    """Exact closed-form OBC isolation law for tridiagonal A = gamma * G.

    Args:
        k: Shape (B, N-1) reciprocal bond stiffnesses.
        g: Shape (B, N-1) gyroscopic couplings.
        gamma: Scalar coupling ratio (or shape (B, 1)).
        omega: Angular frequency.
    """
    num = (k + gamma * g) ** 2 + (omega * g) ** 2
    den = (k - gamma * g) ** 2 + (omega * g) ** 2
    return np.sum(10.0 * np.log10(num / den), axis=-1)


def run_check_221_analytical_law() -> dict:
    """Verify exact closed-form isolation law against full 40x40 FRF across 3,200 cases."""
    print("\n=== CHECK 2.2.1: Exact Analytical Isolation Law Verification (3,200 cases) ===")
    n_sites = 40
    batch_size = 200
    g_list = [0.5, 1.0, 1.5, 4.0]
    omegas = np.array([0.5, 0.85, 1.2, 2.0])

    max_abs_err_db = 0.0
    by_g = {}
    for g_val in g_list:
        params = Phase2Params(g_val=g_val, gamma_ratio=0.95)
        batch = make_phase2_batch(
            batch_size=batch_size, n_sites=n_sites, disorder_w=0.45, params=params,
            bc="OBC", seed=2210 + int(round(g_val * 10)), device=None, dtype=torch.float64,
        )
        frf = compute_linear_frf(batch, omegas, model="gyro_lyapunov_exact", gamma_ratio=0.95, drive_amp=0.05)

        k_bonds = batch.k[:, :-1].numpy()
        g_bonds = batch.g[:, :-1].numpy()
        gamma_vec = batch.gamma_base.numpy()  # (B, 1)

        errs = []
        for iw, w in enumerate(omegas):
            iso_th = analytical_isolation_db(k_bonds, g_bonds, gamma_vec, float(w))
            err = np.abs(frf["iso_db"][:, iw] - iso_th)
            errs.append(float(np.max(err)))
            max_abs_err_db = max(max_abs_err_db, float(np.max(err)))

        by_g[f"g_{g_val:.1f}"] = {
            "max_abs_err_db_by_omega": {f"{w:.2f}": e for w, e in zip(omegas, errs)},
            "med_iso_db_by_omega": {f"{w:.2f}": float(np.median(frf["iso_db"][:, iw])) for iw, w in enumerate(omegas)},
        }
        print(f"  g={g_val:.1f} | max |FRF - Theory| = {max(errs):.3e} dB | med_iso@0.85 = {by_g[f'g_{g_val:.1f}']['med_iso_db_by_omega']['0.85']:.2f} dB")

    # Verify g_opt(omega) = k / sqrt(gamma^2 + omega^2) on clean chain W=0
    gamma_clean = 0.95 * 0.15
    k_clean = 1.0
    omega_test = 1.0
    g_opt = k_clean / np.sqrt(gamma_clean**2 + omega_test**2)
    iso_opt_theory = 20.0 * np.log10((np.sqrt(gamma_clean**2 + omega_test**2) + gamma_clean) / omega_test)
    g_grid = np.linspace(0.2, 3.0, 281)
    iso_bond_grid = [
        float(analytical_isolation_db(np.array([[k_clean]]), np.array([[gv]]), gamma_clean, omega_test)[0])
        for gv in g_grid
    ]
    g_grid_best = float(g_grid[int(np.argmax(iso_bond_grid))])
    iso_grid_best = float(np.max(iso_bond_grid))

    print(f"  Overall max |FRF - Theory| across 3,200 cases = {max_abs_err_db:.3e} dB")
    print(f"  Single-bond optimum at omega=1.0: g_opt={g_opt:.4f} (grid={g_grid_best:.4f}), max_bond_iso={iso_opt_theory:.4f} dB (grid={iso_grid_best:.4f} dB)")

    if max_abs_err_db >= 1e-8:
        raise RuntimeError(f"Check 2.2.1 failed: max_abs_err_db = {max_abs_err_db}")

    return {
        "max_abs_err_db": max_abs_err_db,
        "passed": True,
        "by_g": by_g,
        "g_opt_omega1": {
            "g_opt_theory": float(g_opt),
            "g_opt_grid": g_grid_best,
            "iso_bond_max_theory_db": float(iso_opt_theory),
            "iso_bond_max_grid_db": iso_grid_best,
        },
    }


def _batched_frf_gpu(
    m: torch.Tensor,
    c: torch.Tensor,
    k0: torch.Tensor,
    k: torch.Tensor,
    g_vals: np.ndarray,
    omegas: np.ndarray,
    gamma: float,
    drive_amp: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute median forward RMS and median isolation (dB) over (len(g_vals), len(omegas)) on GPU."""
    b_size, n = m.shape
    n_g = len(g_vals)
    n_w = len(omegas)

    m_mat = torch.diag_embed(m).to(torch.complex128)
    c_mat = torch.diag_embed(c).to(torch.complex128)
    k_sym = torch.diag_embed(k0).to(torch.complex128)
    idx = torch.arange(n - 1, device=device)
    k_b = k[:, :-1].to(torch.complex128)
    k_sym[:, idx, idx] += k_b
    k_sym[:, idx + 1, idx + 1] += k_b
    k_sym[:, idx, idx + 1] -= k_b
    k_sym[:, idx + 1, idx] -= k_b

    g_unit = torch.zeros((1, n, n), device=device, dtype=torch.complex128)
    g_unit[0, idx, idx + 1] = 1.0
    g_unit[0, idx + 1, idx] = -1.0

    w_t = torch.tensor(omegas, device=device, dtype=torch.complex128)
    w2_m = -(w_t**2).view(1, n_w, 1, 1) * m_mat.unsqueeze(1)
    k_base = k_sym.unsqueeze(1)
    c_base = (1j * w_t).view(1, n_w, 1, 1) * c_mat.unsqueeze(1)

    rhs = torch.zeros((b_size, n_w, n, 2), device=device, dtype=torch.complex128)
    rhs[:, :, 0, 0] = drive_amp
    rhs[:, :, n - 1, 1] = drive_amp

    med_fwd = np.empty((n_g, n_w), dtype=np.float64)
    med_iso = np.empty((n_g, n_w), dtype=np.float64)

    with torch.no_grad():
        for ig, gv in enumerate(g_vals):
            g_mat = gv * g_unit
            a_mat = gamma * g_mat
            z_dyn = w2_m + k_base + a_mat.unsqueeze(1) + c_base + (1j * w_t).view(1, n_w, 1, 1) * g_mat.unsqueeze(1)
            sol = torch.linalg.solve(z_dyn, rhs)
            fwd = torch.abs(sol[:, :, n - 1, 0]) / np.sqrt(2.0)
            bwd = torch.abs(sol[:, :, 0, 1]) / np.sqrt(2.0)
            iso = 20.0 * torch.log10(torch.clamp(fwd, min=1e-300) / torch.clamp(bwd, min=1e-300))
            med_fwd[ig] = torch.median(fwd, dim=0).values.cpu().numpy()
            med_iso[ig] = torch.median(iso, dim=0).values.cpu().numpy()

    return med_fwd, med_iso


def run_check_222_map_and_passband_td(device: torch.device) -> dict:
    """2D (g, omega) FRF map + clean time-domain GPU RK4 verification inside true passband."""
    print("\n=== CHECK 2.2.2: 2D (g, omega) Passband Map & True-Passband Time-Domain Check ===")
    n_sites = 40
    drive_amp = 0.05
    g_vals = np.linspace(0.2, 6.0, 30)
    omegas = np.linspace(0.3, 4.0, 38)
    gamma_design = 0.95 * 0.15 / 1.30  # fixed design bound for W=0.30

    b_map = make_phase2_batch(
        20, n_sites, 0.30, Phase2Params(g_val=1.0, gamma_ratio=0.95),
        bc="OBC", seed=555, device=device, dtype=torch.float64,
    )
    med_fwd, med_iso = _batched_frf_gpu(
        b_map.m, b_map.c, b_map.k0, b_map.k, g_vals, omegas, gamma_design, drive_amp, device,
    )

    sweet_mask = (med_fwd >= 2e-3) & (med_iso >= 30.0)
    n_sweet = int(np.sum(sweet_mask))
    best_sweet = None
    if n_sweet > 0:
        # Find sweet-spot point with highest isolation * fwd balance
        score = np.where(sweet_mask, med_iso + 20.0 * np.log10(med_fwd + 1e-12), -1e9)
        ig_b, iw_b = np.unravel_index(int(np.argmax(score)), score.shape)
        best_sweet = {
            "g": float(g_vals[ig_b]),
            "omega": float(omegas[iw_b]),
            "med_fwd": float(med_fwd[ig_b, iw_b]),
            "med_iso_db": float(med_iso[ig_b, iw_b]),
        }
    print(f"  2D map sweet-spot points (fwd>=2e-3 & iso>=30 dB): {n_sweet} / {med_fwd.size} | best={best_sweet}")

    # Time-domain GPU RK4 at 3 true-passband operating points (T=300, steady-state [180, 300])
    operating_points = [
        ("g1.0_w0.65", 1.0, 0.65),
        ("g1.0_w1.00", 1.0, 1.00),
        ("g4.0_w0.85", 4.0, 0.85),
    ]
    td_models: list[Phase2ModelName] = ["passive_chain", "gyro_only", "gyro_lyapunov_exact"]
    w_list = [0.0, 0.30, 0.45]
    batch_size = 100
    dt = 0.005
    t_max = 300.0

    td_results = {}
    for label, g_val, drive_omega in operating_points:
        params = Phase2Params(g_val=g_val, gamma_ratio=0.95)
        td_results[label] = {"g_val": g_val, "drive_omega": drive_omega, "by_W": {}}
        print(f"\n--- Operating point {label} (g={g_val:.1f}, omega={drive_omega:.2f}, T=300) ---")

        for w in w_list:
            w_key = f"W_{w:.2f}"
            td_results[label]["by_W"][w_key] = {}
            batch = make_phase2_batch(
                batch_size, n_sites, w, params, bc="OBC",
                seed=9100 + int(round(w * 100)) + int(round(g_val * 10)),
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

            for model in td_models:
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

                def stats(arr: np.ndarray) -> dict:
                    v = arr[~either_blown]
                    return {
                        "median": float(np.median(v)),
                        "p10": float(np.percentile(v, 10)),
                        "p90": float(np.percentile(v, 90)),
                    }

                entry = {
                    "blown_pct": float(100.0 * np.mean(either_blown)),
                    "isolation_db": stats(iso_db),
                    "rms_fwd": stats(rms_fwd),
                    "rms_bwd": stats(rms_bwd),
                    "thd_pct": stats(spec["thd_pct"]),
                    "spurious_pct": stats(spec["spurious_pct"]),
                    "mean_power_per_cell": stats(mean_pwr),
                    "runtime_s": float(elapsed),
                }
                td_results[label]["by_W"][w_key][model] = entry
                print(
                    f"  W={w:.2f} | {model:20s} | blow={entry['blown_pct']:4.1f}% | "
                    f"iso={entry['isolation_db']['median']:6.2f} dB | fwd={entry['rms_fwd']['median']:.3e} | "
                    f"THD={entry['thd_pct']['median']:4.1f}% (p90 {entry['thd_pct']['p90']:4.1f}%) | "
                    f"spur={entry['spurious_pct']['median']:4.1f}% (p90 {entry['spurious_pct']['p90']:4.1f}%) | "
                    f"pwr={entry['mean_power_per_cell']['median']:.3e} ({elapsed:.1f}s)"
                )

        # FRF check on W=0.00
        frf0 = compute_linear_frf(
            make_phase2_batch(1, n_sites, 0.0, params, bc="OBC", seed=1),
            np.array([drive_omega]), model="gyro_lyapunov_exact", gamma_ratio=0.95, drive_amp=drive_amp,
        )
        rk4_0 = td_results[label]["by_W"]["W_0.00"]["gyro_lyapunov_exact"]
        td_results[label]["frf_vs_rk4_w0"] = {
            "frf_iso_db": float(frf0["iso_db"][0, 0]),
            "rk4_iso_db": rk4_0["isolation_db"]["median"],
            "frf_fwd_rms": float(frf0["fwd_rms"][0, 0]),
            "rk4_fwd_rms": rk4_0["rms_fwd"]["median"],
        }
        print(
            f"  [FRF vs RK4 W=0] FRF iso={frf0['iso_db'][0,0]:.2f} dB (fwd={frf0['fwd_rms'][0,0]:.3e}) "
            f"vs RK4 iso={rk4_0['isolation_db']['median']:.2f} dB (fwd={rk4_0['rms_fwd']['median']:.3e})"
        )

    return {
        "g_vals": g_vals.tolist(),
        "omegas": omegas.tolist(),
        "med_fwd": med_fwd.tolist(),
        "med_iso_db": med_iso.tolist(),
        "n_sweet_points": n_sweet,
        "best_sweet": best_sweet,
        "time_domain": td_results,
    }


def run_check_223_local_gamma_audit(device: torch.device) -> dict:
    """Audit 4 gamma-specification variants across 2,000 random disordered chains (W=0.45)."""
    print("\n=== CHECK 2.2.3: Local-Gamma Stability & Isolation Audit (2,000 chains/case, W=0.45) ===")
    n_sites = 40
    n_chains = 2000
    chunk_b = 500
    variants = [
        "uniform_design_bound",
        "bond_local_skew",
        "site_local_G_Gamma",
        "local_damping_matched",
    ]
    gamma_design = 0.95 * 0.15 / 1.45  # min(c)/max(m) bound
    gamma_target = 0.95 * 0.15 / 1.00  # clean nominal rate = 0.1425
    omega_frf = 0.85

    audit = {}
    for bc in ["OBC", "PBC"]:
        audit[bc] = {}
        for g_val in [1.0, 4.0, 10.0]:
            params = Phase2Params(g_val=g_val, gamma_ratio=0.95)
            batch = make_phase2_batch(
                n_chains, n_sites, 0.45, params, bc=bc,  # type: ignore[arg-type]
                seed=7000 + int(g_val * 10) + (0 if bc == "OBC" else 1),
                device=device, dtype=torch.float64,
            )
            audit[bc][f"g_{g_val:.1f}"] = {}

            m_all = batch.m
            c_all = batch.c
            k0_all = batch.k0
            k_all = batch.k
            g_all = batch.g

            n_bonds = n_sites if bc == "PBC" else n_sites - 1
            idx_i = torch.arange(n_bonds, device=device)
            idx_j = (idx_i + 1) % n_sites

            for var in variants:
                max_re_chunks = []
                iso_chunks = []

                with torch.no_grad():
                    for b0 in range(0, n_chains, chunk_b):
                        b1 = b0 + chunk_b
                        m = m_all[b0:b1]
                        c = c_all[b0:b1]
                        k0 = k0_all[b0:b1]
                        k = k_all[b0:b1]
                        g = g_all[b0:b1]
                        bs = m.shape[0]

                        if var == "local_damping_matched":
                            c_eff = torch.maximum(c, (gamma_target / 0.95) * m)
                        else:
                            c_eff = c

                        m_mat = torch.diag_embed(m)
                        inv_m = torch.diag_embed(1.0 / m)
                        c_mat = torch.diag_embed(c_eff)
                        k_sym = torch.diag_embed(k0)
                        g_mat = torch.zeros((bs, n_sites, n_sites), device=device, dtype=torch.float64)
                        a_mat = torch.zeros((bs, n_sites, n_sites), device=device, dtype=torch.float64)

                        k_b = k[:, idx_i]
                        g_b = g[:, idx_i]
                        k_sym[:, idx_i, idx_i] += k_b
                        k_sym[:, idx_j, idx_j] += k_b
                        k_sym[:, idx_i, idx_j] -= k_b
                        k_sym[:, idx_j, idx_i] -= k_b

                        g_mat[:, idx_i, idx_j] += g_b
                        g_mat[:, idx_j, idx_i] -= g_b

                        if var == "uniform_design_bound":
                            a_mat = gamma_design * g_mat
                        elif var == "local_damping_matched":
                            a_mat = gamma_target * g_mat
                        elif var == "bond_local_skew":
                            cm = 0.95 * (c / m)
                            gam_bond = torch.minimum(cm[:, idx_i], cm[:, idx_j])
                            a_mat[:, idx_i, idx_j] += gam_bond * g_b
                            a_mat[:, idx_j, idx_i] -= gam_bond * g_b
                        elif var == "site_local_G_Gamma":
                            gam_site = torch.diag_embed(0.95 * (c / m))
                            a_mat = g_mat @ gam_site

                        # Build 2N x 2N Jacobian on GPU
                        j_mat = torch.zeros((bs, 2 * n_sites, 2 * n_sites), device=device, dtype=torch.float64)
                        j_mat[:, :n_sites, n_sites:] = torch.eye(n_sites, device=device, dtype=torch.float64)
                        j_mat[:, n_sites:, :n_sites] = -inv_m @ (k_sym + a_mat)
                        j_mat[:, n_sites:, n_sites:] = -inv_m @ (c_mat + g_mat)

                        eigs = torch.linalg.eigvals(j_mat)
                        max_re_chunks.append(torch.amax(eigs.real, dim=-1).cpu().numpy())

                        if bc == "OBC":
                            z_dyn = (
                                -(omega_frf**2) * m_mat.to(torch.complex128)
                                + 1j * omega_frf * (c_mat + g_mat).to(torch.complex128)
                                + (k_sym + a_mat).to(torch.complex128)
                            )
                            rhs = torch.zeros((bs, n_sites, 2), device=device, dtype=torch.complex128)
                            rhs[:, 0, 0] = 0.05
                            rhs[:, n_sites - 1, 1] = 0.05
                            sol = torch.linalg.solve(z_dyn, rhs)
                            fwd = torch.abs(sol[:, n_sites - 1, 0])
                            bwd = torch.abs(sol[:, 0, 1])
                            iso = 20.0 * torch.log10(torch.clamp(fwd, min=1e-300) / torch.clamp(bwd, min=1e-300))
                            iso_chunks.append(iso.cpu().numpy())

                max_re_all = np.concatenate(max_re_chunks)
                n_unst = int(np.sum(max_re_all >= 0.0))
                worst_re = float(np.max(max_re_all))
                med_iso = float(np.median(np.concatenate(iso_chunks))) if bc == "OBC" else None

                audit[bc][f"g_{g_val:.1f}"][var] = {
                    "n_unstable": n_unst,
                    "n_total": n_chains,
                    "worst_max_re": worst_re,
                    "med_iso_db_w085": med_iso,
                }
                iso_s = f"{med_iso:6.2f} dB" if med_iso is not None else "  PBC N/A"
                print(
                    f"  {bc} g={g_val:4.1f} | {var:22s} | unstable={n_unst:4d}/2000 "
                    f"(worst Re={worst_re:+.5f}) | iso@0.85={iso_s}"
                )
    return audit


def make_phase2_2_plot(summary: dict, out_path: Path) -> None:
    """Create 2x2 summary figure for Phase 2.2."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)

    c22 = summary["check222"]
    g_vals = np.array(c22["g_vals"])
    omegas = np.array(c22["omegas"])
    med_fwd = np.array(c22["med_fwd"])
    med_iso = np.array(c22["med_iso_db"])

    # Panel 1: 2D Forward transmission heatmap
    im0 = axes[0, 0].pcolormesh(omegas, g_vals, np.log10(np.maximum(med_fwd, 1e-10)), shading="auto", cmap="viridis")
    fig.colorbar(im0, ax=axes[0, 0], label="log10(Forward RMS)")
    axes[0, 0].set_title("2D Passband Map: Forward RMS (W=0.30, OBC)")
    axes[0, 0].set_xlabel("Frequency omega [rad/s]")
    axes[0, 0].set_ylabel("Gyroscopic coupling g")

    # Panel 2: 2D Isolation heatmap + g_opt(omega) curve
    im1 = axes[0, 1].pcolormesh(omegas, g_vals, np.clip(med_iso, 0, 150), shading="auto", cmap="plasma")
    fig.colorbar(im1, ax=axes[0, 1], label="Isolation [dB]")
    gamma_design = 0.95 * 0.15 / 1.30
    g_opt_curve = 1.0 / np.sqrt(gamma_design**2 + omegas**2)
    axes[0, 1].plot(omegas, g_opt_curve, "w--", linewidth=2.0, label=r"$g_{\mathrm{opt}}(\omega)=k/\sqrt{\gamma^2+\omega^2}$")
    axes[0, 1].set_ylim(g_vals[0], g_vals[-1])
    axes[0, 1].set_title("2D Isolation Map (dB) + Optimal Coupling Curve")
    axes[0, 1].set_xlabel("Frequency omega [rad/s]")
    axes[0, 1].set_ylabel("Gyroscopic coupling g")
    axes[0, 1].legend(loc="upper right", fontsize=8)

    # Panel 3: Time-domain Isolation vs W for the 3 true-passband operating points
    td = c22["time_domain"]
    w_vals = [0.0, 0.30, 0.45]
    pts = [("g1.0_w0.65", "#2ca02c"), ("g1.0_w1.00", "#1f77b4"), ("g4.0_w0.85", "#d62728")]
    for lbl, col in pts:
        isos = [td[lbl]["by_W"][f"W_{w:.2f}"]["gyro_lyapunov_exact"]["isolation_db"]["median"] for w in w_vals]
        axes[1, 0].plot(w_vals, isos, marker="o", label=f"gyro_lyap ({lbl})", color=col)
    axes[1, 0].set_title("True-Passband Isolation vs Disorder (GPU RK4, T=300)")
    axes[1, 0].set_xlabel("Disorder W")
    axes[1, 0].set_ylabel("Median Isolation [dB]")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    # Panel 4: Local-gamma audit (unstable count vs worst Re for W=0.45)
    aud = summary["check223"]["OBC"]["g_4.0"]
    vars_list = ["uniform_design_bound", "bond_local_skew", "site_local_G_Gamma", "local_damping_matched"]
    short_names = ["uniform\nbound", "bond_local\nskew", "site_local\nG*Gamma", "local_damp\nmatched"]
    isos_aud = [aud[v]["med_iso_db_w085"] for v in vars_list]
    unst_aud = [aud[v]["n_unstable"] for v in vars_list]
    bars = axes[1, 1].bar(short_names, isos_aud, color=["#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"])
    for bar, nu in zip(bars, unst_aud):
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0,
            f"unst:\n{nu}/2000", ha="center", va="bottom", fontsize=8,
        )
    axes[1, 1].set_title("Local-Gamma Audit (OBC, g=4.0, W=0.45, w=0.85)")
    axes[1, 1].set_ylabel("Median Isolation [dB]")
    axes[1, 1].set_ylim(0, max(isos_aud) * 1.22)
    axes[1, 1].grid(True, axis="y", alpha=0.3)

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
        "check221_analytical_law": run_check_221_analytical_law(),
        "check222": run_check_222_map_and_passband_td(device),
        "check223": run_check_223_local_gamma_audit(device),
    }

    json_path = results_dir / "exp03_phase2_2_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = results_dir / "exp03_phase2_2_map.png"
    make_phase2_2_plot(summary, plot_path)
    print(f"\nSaved summary -> {json_path}")
    print(f"Saved figure  -> {plot_path}")


if __name__ == "__main__":
    main()
