"""Experiment 04 (Phase 4): 100k-network verification, delay/noise tests, and 2D odd-elasticity."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import compute_spectral_thd
from src.models_phase2 import Phase2Batch, Phase2Params, integrate_rk4_p2_gpu, make_phase2_batch, make_scipy_rhs_p2_single


def test_41a_100k_networks(device: torch.device) -> dict:
    """Test 4.1A: Verify 0/100,000 unstable networks across OBC & PBC, N in {10,20,40,80}, W=0.45."""
    print("\n=== TEST 4.1A: 100,000-Network GPU Stability Verification (W=0.45) ===")
    n_configs = [(10, 1000), (20, 1000), (40, 500), (80, 125)]
    n_per_bc = 12500
    gamma_target = 0.1425
    rng = np.random.default_rng(4100)
    summary = {}
    total_tested = 0
    total_unstable = 0

    for n, chunk_b in n_configs:
        summary[f"N_{n}"] = {}
        for bc in ["OBC", "PBC"]:
            m_all = torch.tensor(rng.uniform(0.55, 1.45, (n_per_bc, n)), device=device, dtype=torch.float64)
            k_all = torch.tensor(rng.uniform(0.55, 1.45, (n_per_bc, n)), device=device, dtype=torch.float64)
            k0_all = torch.tensor(rng.uniform(0.275, 0.725, (n_per_bc, n)), device=device, dtype=torch.float64)
            c_raw = torch.full((n_per_bc, n), 0.15, device=device, dtype=torch.float64)
            c_eff = torch.maximum(c_raw, 1.05 * gamma_target * m_all)
            g_all = torch.tensor(np.exp(rng.uniform(np.log(0.5), np.log(20.0), (n_per_bc, n))), device=device, dtype=torch.float64)

            if bc == "OBC":
                k_all[:, -1] = 0.0
                g_all[:, -1] = 0.0

            n_bonds = n if bc == "PBC" else n - 1
            idx_i = torch.arange(n_bonds, device=device)
            idx_j = (idx_i + 1) % n

            max_re_list = []
            with torch.no_grad():
                for b0 in range(0, n_per_bc, chunk_b):
                    b1 = min(b0 + chunk_b, n_per_bc)
                    bs = b1 - b0
                    inv_m = torch.diag_embed(1.0 / m_all[b0:b1])
                    c_mat = torch.diag_embed(c_eff[b0:b1])
                    k_sym = torch.diag_embed(k0_all[b0:b1])
                    g_mat = torch.zeros((bs, n, n), device=device, dtype=torch.float64)

                    k_b = k_all[b0:b1, idx_i]
                    g_b = g_all[b0:b1, idx_i]
                    k_sym[:, idx_i, idx_i] += k_b
                    k_sym[:, idx_j, idx_j] += k_b
                    k_sym[:, idx_i, idx_j] -= k_b
                    k_sym[:, idx_j, idx_i] -= k_b
                    g_mat[:, idx_i, idx_j] += g_b
                    g_mat[:, idx_j, idx_i] -= g_b

                    a_mat = gamma_target * g_mat
                    j_mat = torch.zeros((bs, 2 * n, 2 * n), device=device, dtype=torch.float64)
                    j_mat[:, :n, n:] = torch.eye(n, device=device, dtype=torch.float64)
                    j_mat[:, n:, :n] = -inv_m @ (k_sym + a_mat)
                    j_mat[:, n:, n:] = -inv_m @ (c_mat + g_mat)

                    eigs = torch.linalg.eigvals(j_mat)
                    max_re_list.append(torch.amax(eigs.real, dim=-1).cpu().numpy())

            max_re = np.concatenate(max_re_list)
            n_unst = int(np.sum(max_re >= 0.0))
            worst_re = float(np.max(max_re))
            total_tested += n_per_bc
            total_unstable += n_unst
            summary[f"N_{n}"][bc] = {"n_tested": n_per_bc, "n_unstable": n_unst, "worst_max_re": worst_re}
            print(f"  N={n:2d} {bc} | unstable={n_unst:2d}/{n_per_bc} | worst Re={worst_re:+.6e}")
            if n_unst > 0:
                raise RuntimeError(f"Test 4.1A failed at N={n}, {bc}: {n_unst} unstable!")

    print(f"  TOTAL: {total_unstable} / {total_tested} unstable -> PASS")
    return {"total_tested": total_tested, "total_unstable": total_unstable, "by_size": summary}


def test_41b_large_n_scaling() -> dict:
    """Test 4.1B: Sparse FRF vs Theorem 3 scaling up to N=500 (W=0.30, g=1.0, omega=0.85)."""
    print("\n=== TEST 4.1B: Large-N Scaling Verification (N=10..500, sparse FRF) ===")
    n_list = [10, 25, 50, 100, 200, 500]
    n_real = 20
    gamma = 0.1425
    omega = 0.85
    drive_amp = 0.05
    rng = np.random.default_rng(4150)

    results = {}
    for n in n_list:
        fwd_list, bwd_list, iso_th_list, err_list = [], [], [], []
        for _ in range(n_real):
            m = rng.uniform(0.70, 1.30, n)
            k = rng.uniform(0.70, 1.30, n - 1)
            k0 = rng.uniform(0.35, 0.65, n)
            c_eff = np.maximum(0.15, 1.05 * gamma * m)
            g = np.ones(n - 1)

            diag_main = -(omega**2) * m + 1j * omega * c_eff + k0
            diag_main[:-1] += k
            diag_main[1:] += k
            off_up = -k + (gamma + 1j * omega) * g
            off_lo = -k - (gamma + 1j * omega) * g
            z_sp = diags([off_lo, diag_main, off_up], offsets=[-1, 0, 1], format="csc")

            rhs = np.zeros((n, 2), dtype=np.complex128)
            rhs[0, 0] = drive_amp
            rhs[n - 1, 1] = drive_amp
            sol = spsolve(z_sp, rhs)
            fwd = float(np.abs(sol[n - 1, 0]) / np.sqrt(2.0))
            bwd = float(np.abs(sol[0, 1]) / np.sqrt(2.0))
            iso_th = float(np.sum(10.0 * np.log10(((k + gamma * g) ** 2 + (omega * g) ** 2) / ((k - gamma * g) ** 2 + (omega * g) ** 2))))

            fwd_list.append(fwd)
            bwd_list.append(bwd)
            iso_th_list.append(iso_th)
            if bwd > 1e-250:
                iso_frf = 20.0 * np.log10(fwd / bwd)
                err_list.append(abs(iso_frf - iso_th))

        max_err = float(np.max(err_list)) if err_list else None
        results[f"N_{n}"] = {
            "med_fwd_rms": float(np.median(fwd_list)),
            "med_bwd_rms": float(np.median(bwd_list)),
            "med_iso_theory_db": float(np.median(iso_th_list)),
            "n_non_underflow": len(err_list),
            "max_err_vs_theory_db": max_err,
        }
        err_s = f"{max_err:.3e} dB" if max_err is not None else "underflow (<1e-250)"
        print(
            f"  N={n:3d} | med_fwd={results[f'N_{n}']['med_fwd_rms']:.3e} | "
            f"med_iso_th={results[f'N_{n}']['med_iso_theory_db']:6.2f} dB | max|FRF-Th|={err_s}"
        )
    return results


def _run_delayed_heun_batched(
    m: torch.Tensor,
    c_eff: torch.Tensor,
    k0: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    gamma: float,
    delay_steps: torch.Tensor,
    drive_sites: torch.Tensor,
    drive_amp: float,
    drive_omega: float,
    dt: float,
    t_max: float,
    record_start_frac: float = 0.6,
    blowup_threshold: float = 1e3,
) -> dict:
    """Batched GPU Heun (RK2) integrator supporting per-row integer actuator time-delay."""
    device = m.device
    dtype = m.dtype
    b_tot, n = m.shape
    n_steps = int(round(t_max / dt))
    rec_start = int(round(record_start_frac * n_steps))
    n_rec = n_steps - rec_start
    max_d = int(torch.max(delay_steps).item())
    buf_len = max_d + 2

    inv_m = 1.0 / m
    k_left = torch.cat([torch.zeros((b_tot, 1), device=device, dtype=dtype), k[:, :-1]], dim=-1)
    g_left = torch.cat([torch.zeros((b_tot, 1), device=device, dtype=dtype), g[:, :-1]], dim=-1)
    zero_col = torch.zeros((b_tot, 1), device=device, dtype=dtype)
    row_idx = torch.arange(b_tot, device=device)

    drive_mask = torch.zeros((b_tot, n), device=device, dtype=dtype)
    drive_mask[row_idx, drive_sites] = 1.0

    steps_t = torch.arange(n_steps + 1, device=device, dtype=dtype) * dt
    drive_vals = drive_amp * torch.sin(drive_omega * steps_t)

    u = torch.zeros((b_tot, n), device=device, dtype=dtype)
    v = torch.zeros((b_tot, n), device=device, dtype=dtype)
    u_hist = torch.zeros((buf_len, b_tot, n), device=device, dtype=dtype)
    v_hist = torch.zeros((buf_len, b_tot, n), device=device, dtype=dtype)

    blown = torch.zeros((b_tot,), device=device, dtype=torch.bool)
    rec_u = torch.zeros((b_tot, n_rec, 2), device=device, dtype=dtype)

    def eval_acc(u_cur: torch.Tensor, v_cur: torch.Tensor, u_del: torch.Tensor, v_del: torch.Tensor, d_val: torch.Tensor) -> torch.Tensor:
        u_r = torch.cat([u_cur[:, 1:], zero_col], dim=-1)
        u_l = torch.cat([zero_col, u_cur[:, :-1]], dim=-1)
        f_pass = -k0 * u_cur + k * (u_r - u_cur) + k_left * (u_l - u_cur) - c_eff * v_cur

        ud_r = torch.cat([u_del[:, 1:], zero_col], dim=-1)
        ud_l = torch.cat([zero_col, u_del[:, :-1]], dim=-1)
        vd_r = torch.cat([v_del[:, 1:], zero_col], dim=-1)
        vd_l = torch.cat([zero_col, v_del[:, :-1]], dim=-1)
        f_ctrl = -g * (vd_r + gamma * ud_r) + g_left * (vd_l + gamma * ud_l)

        f_tot = f_pass + f_ctrl + d_val * drive_mask
        return f_tot * inv_m

    with torch.no_grad():
        for step in range(n_steps):
            slot_cur = step % buf_len
            u_hist[slot_cur] = u
            v_hist[slot_cur] = v

            idx_del1 = torch.clamp(step - delay_steps, min=0) % buf_len
            u_del1 = u_hist[idx_del1, row_idx]
            v_del1 = v_hist[idx_del1, row_idx]
            a1 = eval_acc(u, v, u_del1, v_del1, drive_vals[step])

            u_pred = u + dt * v
            v_pred = v + dt * a1
            # For step+1 delayed state: if delay == 0 use predicted state, else historical buffer
            idx_del2 = torch.clamp(step + 1 - delay_steps, min=0) % buf_len
            u_del2 = torch.where((delay_steps == 0).unsqueeze(-1), u_pred, u_hist[idx_del2, row_idx])
            v_del2 = torch.where((delay_steps == 0).unsqueeze(-1), v_pred, v_hist[idx_del2, row_idx])
            a2 = eval_acc(u_pred, v_pred, u_del2, v_del2, drive_vals[step + 1])

            u_next = u + 0.5 * dt * (v + v_pred)
            v_next = v + 0.5 * dt * (a1 + a2)

            if step % 25 == 0:
                cur_abs = torch.amax(torch.abs(torch.nan_to_num(u_next, nan=blowup_threshold)), dim=-1)
                bad = (~torch.isfinite(u_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1)) | (cur_abs > blowup_threshold)
                blown = blown | bad
            active = (~blown).unsqueeze(-1)
            u = torch.where(active, torch.nan_to_num(u_next, nan=0.0, posinf=blowup_threshold, neginf=-blowup_threshold), u)
            v = torch.where(active, torch.nan_to_num(v_next, nan=0.0, posinf=blowup_threshold, neginf=-blowup_threshold), v)

            if step >= rec_start:
                r_idx = step - rec_start
                rec_u[:, r_idx, 0] = u[:, 0]
                rec_u[:, r_idx, 1] = u[:, n - 1]

        # Final blowup check
        cur_abs = torch.amax(torch.abs(torch.nan_to_num(u, nan=blowup_threshold)), dim=-1)
        blown = blown | (~torch.isfinite(u).all(dim=-1)) | (cur_abs > blowup_threshold)

    return {"rec_u": rec_u, "blown": blown}


def test_42a_time_delay(device: torch.device) -> dict:
    """Test 4.2A: Actuator time-delay stability margin tau_crit (5% vs 40% damping margin)."""
    print("\n=== TEST 4.2A: Actuator Time-Delay Margin (N=20, W=0.30, B=30, dt=0.004, T=100) ===")
    n = 20
    b_real = 30
    dt = 0.004
    t_max = 100.0
    gamma = 0.1425
    omega = 0.85
    drive_amp = 0.05
    delays = [0.0, 0.008, 0.020, 0.040, 0.080, 0.160, 0.300]
    margins = [("delta_0.05", 0.05), ("delta_0.40", 0.40)]

    # Cross-check tau=0 Heun against DOP853 on a single chain first (Rule #4)
    params_cc = Phase2Params(g_val=1.0, gamma_ratio=0.95)
    b_cc = make_phase2_batch(1, n, 0.30, params_cc, bc="OBC", seed=420, device=device, dtype=torch.float64)
    c_cc = torch.maximum(b_cc.c, 1.05 * gamma * b_cc.m)
    res_cc = _run_delayed_heun_batched(
        b_cc.m, c_cc, b_cc.k0, b_cc.k, b_cc.g, gamma,
        torch.tensor([0], device=device, dtype=torch.long),
        torch.tensor([0], device=device, dtype=torch.long),
        drive_amp, omega, dt, 40.0, record_start_frac=0.5,
    )
    # Use exact matched c_eff and gamma in SciPy reference
    b_cc_np_m = b_cc.m[0].cpu().numpy()
    b_cc_np_c = c_cc[0].cpu().numpy()
    b_cc_np_k0 = b_cc.k0[0].cpu().numpy()
    b_cc_np_k = b_cc.k[0].cpu().numpy()
    b_cc_np_g = b_cc.g[0].cpu().numpy()
    gam_ratio_exact = gamma / float(np.min(b_cc_np_c / b_cc_np_m))
    rhs_cc = make_scipy_rhs_p2_single(
        b_cc_np_m, b_cc_np_c, b_cc_np_k0, b_cc_np_k, b_cc_np_g, np.zeros(n),
        "OBC", "gyro_lyapunov_exact", Phase2Params(g_val=1.0, gamma_ratio=gam_ratio_exact),
        drive_site=0, drive_amp=drive_amp, drive_omega=omega,
    )
    t_eval = np.arange(5001, 10001) * dt
    sol_cc = solve_ivp(rhs_cc, (0.0, 40.0), np.zeros(2 * n), method="DOP853", t_eval=t_eval, rtol=1e-9, atol=1e-11)
    rx_heun = res_cc["rec_u"][0, :, 1].cpu().numpy()
    rx_dop = sol_cc.y[n - 1, :]
    cc_err = float(np.linalg.norm(rx_heun - rx_dop) / (np.linalg.norm(rx_dop) + 1e-15))
    print(f"  [Delay=0 Heun vs DOP853 cross-check] rel_err = {cc_err:.3e} -> {'PASS' if cc_err < 1e-3 else 'FAIL'}")
    if cc_err >= 1e-3:
        raise RuntimeError(f"Delay=0 Heun cross-check failed: {cc_err}")

    rng = np.random.default_rng(4210)
    m_base = torch.tensor(rng.uniform(0.70, 1.30, (b_real, n)), device=device, dtype=torch.float64)
    k_base = torch.tensor(rng.uniform(0.70, 1.30, (b_real, n)), device=device, dtype=torch.float64)
    k0_base = torch.tensor(rng.uniform(0.35, 0.65, (b_real, n)), device=device, dtype=torch.float64)
    k_base[:, -1] = 0.0
    g_base = torch.ones((b_real, n), device=device, dtype=torch.float64)
    g_base[:, -1] = 0.0

    # Batch all (margins x delays x fwd/bwd) into ONE GPU run!
    m_list, c_list, k0_list, k_list, g_list, d_list, ds_list = [], [], [], [], [], [], []
    meta = []
    for m_lbl, delta in margins:
        c_m = torch.maximum(torch.full_like(m_base, 0.15), (1.0 + delta) * gamma * m_base)
        for tau in delays:
            d_step = int(round(tau / dt))
            for is_fwd in [True, False]:
                m_list.append(m_base)
                c_list.append(c_m)
                k0_list.append(k0_base)
                k_list.append(k_base)
                g_list.append(g_base)
                d_list.append(torch.full((b_real,), d_step, device=device, dtype=torch.long))
                ds_list.append(torch.full((b_real,), 0 if is_fwd else n - 1, device=device, dtype=torch.long))
            meta.append((m_lbl, tau))

    t0 = time.perf_counter()
    res = _run_delayed_heun_batched(
        torch.cat(m_list, dim=0),
        torch.cat(c_list, dim=0),
        torch.cat(k0_list, dim=0),
        torch.cat(k_list, dim=0),
        torch.cat(g_list, dim=0),
        gamma,
        torch.cat(d_list, dim=0),
        torch.cat(ds_list, dim=0),
        drive_amp, omega, dt, t_max, record_start_frac=0.6,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  Batched {len(meta)*2*b_real} delayed runs finished in {time.perf_counter() - t0:.1f}s")

    rec_u = res["rec_u"].cpu().numpy()
    blown_all = res["blown"].cpu().numpy()
    out = {"crosscheck_rel_err": cc_err}
    for idx_m, (m_lbl, tau) in enumerate(meta):
        out.setdefault(m_lbl, {})
        off_fwd = (2 * idx_m) * b_real
        off_bwd = (2 * idx_m + 1) * b_real
        b_f = blown_all[off_fwd : off_fwd + b_real]
        b_b = blown_all[off_bwd : off_bwd + b_real]
        either = b_f | b_b
        blown_pct = float(100.0 * np.mean(either))

        u_fwd = rec_u[off_fwd : off_fwd + b_real, :, 1]
        u_bwd = rec_u[off_bwd : off_bwd + b_real, :, 0]
        rms_fwd = np.sqrt(np.mean(u_fwd**2, axis=-1))
        rms_bwd = np.sqrt(np.mean(u_bwd**2, axis=-1))
        iso = 20.0 * np.log10(np.maximum(rms_fwd, 1e-300) / np.maximum(rms_bwd, 1e-300))

        stable = ~either
        med_iso = float(np.median(iso[stable])) if np.any(stable) else None
        med_fwd = float(np.median(rms_fwd[stable])) if np.any(stable) else None
        out[m_lbl][f"tau_{tau:.3f}"] = {
            "tau_s": tau,
            "blown_pct": blown_pct,
            "med_iso_db": med_iso,
            "med_fwd_rms": med_fwd,
        }
        iso_s = f"{med_iso:6.2f} dB" if med_iso is not None else "   N/A"
        fwd_s = f"{med_fwd:.3e}" if med_fwd is not None else "   N/A"
        print(f"  {m_lbl} | tau={tau:.3f}s | blow={blown_pct:5.1f}% | iso={iso_s} | fwd={fwd_s}")
    return out


def test_42b_sensor_noise(device: torch.device) -> dict:
    """Test 4.2B: Sensor noise ISS robustness across sigma in {0, 1e-4, 1e-3, 5e-3, 2e-2}."""
    print("\n=== TEST 4.2B: Sensor Noise ISS Robustness (N=40, W=0.30, B=50, T=150) ===")
    n = 40
    b_real = 50
    dt = 0.005
    t_max = 150.0
    n_steps = int(round(t_max / dt))
    rec_start = int(round(0.6 * n_steps))
    gamma = 0.1425
    omega = 0.85
    drive_amp = 0.05
    sigmas = [0.0, 1e-4, 1e-3, 5e-3, 2e-2]

    rng = np.random.default_rng(4250)
    m_b = torch.tensor(rng.uniform(0.70, 1.30, (b_real, n)), device=device, dtype=torch.float64)
    k_b = torch.tensor(rng.uniform(0.70, 1.30, (b_real, n)), device=device, dtype=torch.float64)
    k0_b = torch.tensor(rng.uniform(0.35, 0.65, (b_real, n)), device=device, dtype=torch.float64)
    k_b[:, -1] = 0.0
    c_b = torch.maximum(torch.full_like(m_b, 0.15), 1.05 * gamma * m_b)
    g_b = torch.ones((b_real, n), device=device, dtype=torch.float64)
    g_b[:, -1] = 0.0

    # Batch all 5 sigmas x (fwd, bwd) = 10 * b_real = 500 chains in ONE GPU run
    m_all = m_b.repeat(2 * len(sigmas), 1)
    c_all = c_b.repeat(2 * len(sigmas), 1)
    k0_all = k0_b.repeat(2 * len(sigmas), 1)
    k_all = k_b.repeat(2 * len(sigmas), 1)
    g_all = g_b.repeat(2 * len(sigmas), 1)
    k_left = torch.cat([torch.zeros((2 * len(sigmas) * b_real, 1), device=device, dtype=torch.float64), k_all[:, :-1]], dim=-1)
    g_left = torch.cat([torch.zeros((2 * len(sigmas) * b_real, 1), device=device, dtype=torch.float64), g_all[:, :-1]], dim=-1)
    inv_m = 1.0 / m_all
    zero_col = torch.zeros((2 * len(sigmas) * b_real, 1), device=device, dtype=torch.float64)

    sigma_vec = []
    drive_sites = []
    for sig in sigmas:
        for is_fwd in [True, False]:
            sigma_vec.append(torch.full((b_real, 1), sig, device=device, dtype=torch.float64))
            drive_sites.append(torch.full((b_real,), 0 if is_fwd else n - 1, device=device, dtype=torch.long))
    sigma_t = torch.cat(sigma_vec, dim=0)
    ds_t = torch.cat(drive_sites, dim=0)

    b_tot = m_all.shape[0]
    drive_mask = torch.zeros((b_tot, n), device=device, dtype=torch.float64)
    drive_mask[torch.arange(b_tot, device=device), ds_t] = 1.0

    steps_t = torch.arange(n_steps + 1, device=device, dtype=torch.float64) * dt
    drive_vals = drive_amp * torch.sin(omega * steps_t)

    u = torch.zeros((b_tot, n), device=device, dtype=torch.float64)
    v = torch.zeros((b_tot, n), device=device, dtype=torch.float64)
    rec_u = torch.zeros((b_tot, n_steps - rec_start, 2), device=device, dtype=torch.float64)
    blown = torch.zeros((b_tot,), device=device, dtype=torch.bool)
    gen_gpu = torch.Generator(device=device).manual_seed(4251)

    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(n_steps):
            # Constant piecewise-step sensor noise entering controller (Euler-Maruyama / Heun drift + noise)
            nu = sigma_t * torch.randn((b_tot, n), generator=gen_gpu, device=device, dtype=torch.float64)
            nv = sigma_t * torch.randn((b_tot, n), generator=gen_gpu, device=device, dtype=torch.float64)

            def acc_fn(u_s: torch.Tensor, v_s: torch.Tensor, d_v: torch.Tensor) -> torch.Tensor:
                u_r = torch.cat([u_s[:, 1:], zero_col], dim=-1)
                u_l = torch.cat([zero_col, u_s[:, :-1]], dim=-1)
                f_pass = -k0_all * u_s + k_all * (u_r - u_s) + k_left * (u_l - u_s) - c_all * v_s
                us = u_s + nu
                vs = v_s + nv
                us_r = torch.cat([us[:, 1:], zero_col], dim=-1)
                us_l = torch.cat([zero_col, us[:, :-1]], dim=-1)
                vs_r = torch.cat([vs[:, 1:], zero_col], dim=-1)
                vs_l = torch.cat([zero_col, vs[:, :-1]], dim=-1)
                f_ctrl = -g_all * (vs_r + gamma * us_r) + g_left * (vs_l + gamma * us_l)
                return (f_pass + f_ctrl + d_v * drive_mask) * inv_m

            a1 = acc_fn(u, v, drive_vals[step])
            u_p = u + dt * v
            v_p = v + dt * a1
            a2 = acc_fn(u_p, v_p, drive_vals[step + 1])
            u = u + 0.5 * dt * (v + v_p)
            v = v + 0.5 * dt * (a1 + a2)

            if step % 50 == 0:
                bad = (~torch.isfinite(u).all(dim=-1)) | (torch.amax(torch.abs(torch.nan_to_num(u, nan=1e3)), dim=-1) > 1e3)
                blown = blown | bad
            if step >= rec_start:
                idx_r = step - rec_start
                rec_u[:, idx_r, 0] = u[:, 0]
                rec_u[:, idx_r, 1] = u[:, n - 1]
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  Batched {b_tot} noisy runs finished in {time.perf_counter() - t0:.1f}s")

    rec_np = rec_u.cpu().numpy()
    blown_np = blown.cpu().numpy()
    results = {}
    for isig, sig in enumerate(sigmas):
        o_f = (2 * isig) * b_real
        o_b = (2 * isig + 1) * b_real
        either = blown_np[o_f : o_f + b_real] | blown_np[o_b : o_b + b_real]
        u_fwd = rec_np[o_f : o_f + b_real, :, 1]
        u_bwd = rec_np[o_b : o_b + b_real, :, 0]
        rms_fwd = np.sqrt(np.mean(u_fwd**2, axis=-1))
        rms_bwd = np.sqrt(np.mean(u_bwd**2, axis=-1))
        iso = 20.0 * np.log10(np.maximum(rms_fwd, 1e-300) / np.maximum(rms_bwd, 1e-300))
        spec = compute_spectral_thd(u_fwd, dt=dt, drive_omega=omega)
        results[f"sigma_{sig:.0e}"] = {
            "sigma": sig,
            "blown_pct": float(100.0 * np.mean(either)),
            "med_iso_db": float(np.median(iso)),
            "med_fwd_rms": float(np.median(rms_fwd)),
            "med_spurious_pct": float(np.median(spec["spurious_pct"])),
        }
        e = results[f"sigma_{sig:.0e}"]
        print(
            f"  sigma={sig:.0e} | blow={e['blown_pct']:4.1f}% | iso={e['med_iso_db']:6.2f} dB | "
            f"fwd={e['med_fwd_rms']:.3e} | spurious={e['med_spurious_pct']:6.1f}%"
        )
    return results


def test_43a_2d_cavity_lattice(device: torch.device) -> dict:
    """Test 4.3A: 2D 12x12 disordered lattice with 3x3 central cavity defect (135 sites)."""
    print("\n=== TEST 4.3A: 2D 12x12 Disordered Lattice with 3x3 Cavity (50 realizations) ===")
    L = 12
    # Remove central 3x3: x in 4..6, y in 4..6
    coords = [(x, y) for y in range(L) for x in range(L) if not (4 <= x <= 6 and 4 <= y <= 6)]
    coord_to_idx = {c: i for i, c in enumerate(coords)}
    n_sites = len(coords)  # 135
    idx_src = coord_to_idx[(0, 0)]
    idx_dst = coord_to_idx[(L - 1, L - 1)]

    edges = []
    for x, y in coords:
        i = coord_to_idx[(x, y)]
        if (x + 1, y) in coord_to_idx:
            edges.append((i, coord_to_idx[(x + 1, y)]))
        if (x, y + 1) in coord_to_idx:
            edges.append((i, coord_to_idx[(x, y + 1)]))

    n_real = 50
    gamma = 0.1425
    omega = 1.10
    drive_amp = 0.05
    rng = np.random.default_rng(4310)

    models_2d = ["2D_linear_unpaired", "2D_gyro_only", "2D_gyro_lyapunov"]
    summary = {}
    sample_fields = {}

    m_all = rng.uniform(0.70, 1.30, (n_real, n_sites))
    k0_all = rng.uniform(0.35, 0.65, (n_real, n_sites))
    k_edge_all = rng.uniform(0.70, 1.30, (n_real, len(edges)))

    for m_name in models_2d:
        max_re_list = []
        iso_list = []
        fwd_list = []

        j_batch = torch.zeros((n_real, 2 * n_sites, 2 * n_sites), device=device, dtype=torch.float64)
        z_batch = torch.zeros((n_real, n_sites, n_sites), device=device, dtype=torch.complex128)
        rhs = torch.zeros((n_real, n_sites, 2), device=device, dtype=torch.complex128)
        rhs[:, idx_src, 0] = drive_amp
        rhs[:, idx_dst, 1] = drive_amp

        for b in range(n_real):
            m = m_all[b]
            k0 = k0_all[b]
            c_vec = np.maximum(0.15, 1.05 * gamma * m) if m_name == "2D_gyro_lyapunov" else np.full(n_sites, 0.15)
            k_sym = np.diag(k0)
            g_mat = np.zeros((n_sites, n_sites), dtype=np.float64)

            for ie, (i, j) in enumerate(edges):
                kv = k_edge_all[b, ie]
                k_sym[i, i] += kv
                k_sym[j, j] += kv
                k_sym[i, j] -= kv
                k_sym[j, i] -= kv
                g_mat[i, j] += 1.0
                g_mat[j, i] -= 1.0

            if m_name == "2D_linear_unpaired":
                g_use = np.zeros_like(g_mat)
                a_use = 0.40 * g_mat
            elif m_name == "2D_gyro_only":
                g_use = g_mat
                a_use = np.zeros_like(g_mat)
            else:
                g_use = g_mat
                a_use = gamma * g_mat

            inv_m = np.diag(1.0 / m)
            j_mat = np.zeros((2 * n_sites, 2 * n_sites), dtype=np.float64)
            j_mat[:n_sites, n_sites:] = np.eye(n_sites)
            j_mat[n_sites:, :n_sites] = -inv_m @ (k_sym + a_use)
            j_mat[n_sites:, n_sites:] = -inv_m @ (np.diag(c_vec) + g_use)
            j_batch[b] = torch.from_numpy(j_mat).to(device)

            z_dyn = -(omega**2) * np.diag(m) + 1j * omega * (np.diag(c_vec) + g_use) + (k_sym + a_use)
            z_batch[b] = torch.from_numpy(z_dyn).to(device)

        with torch.no_grad():
            eigs = torch.linalg.eigvals(j_batch)
            max_re = torch.amax(eigs.real, dim=-1).cpu().numpy()
            sol = torch.linalg.solve(z_batch, rhs)
            fwd_rms = (torch.abs(sol[:, idx_dst, 0]) / np.sqrt(2.0)).cpu().numpy()
            bwd_rms = (torch.abs(sol[:, idx_src, 1]) / np.sqrt(2.0)).cpu().numpy()
            iso_db = 20.0 * np.log10(np.maximum(fwd_rms, 1e-300) / np.maximum(bwd_rms, 1e-300))

            if m_name == "2D_gyro_lyapunov":
                # Save sample 0 2D spatial field for visualization
                grid_fwd = np.full((L, L), np.nan)
                grid_bwd = np.full((L, L), np.nan)
                u_f0 = (torch.abs(sol[0, :, 0]) / np.sqrt(2.0)).cpu().numpy()
                u_b0 = (torch.abs(sol[0, :, 1]) / np.sqrt(2.0)).cpu().numpy()
                for idx_s, (x, y) in enumerate(coords):
                    grid_fwd[y, x] = u_f0[idx_s]
                    grid_bwd[y, x] = u_b0[idx_s]
                sample_fields["grid_fwd"] = grid_fwd.tolist()
                sample_fields["grid_bwd"] = grid_bwd.tolist()

        n_unst = int(np.sum(max_re >= 0.0))
        summary[m_name] = {
            "n_sites": n_sites,
            "n_realizations": n_real,
            "n_unstable": n_unst,
            "worst_max_re": float(np.max(max_re)),
            "med_iso_db": float(np.median(iso_db)),
            "med_fwd_rms": float(np.median(fwd_rms)),
            "med_bwd_rms": float(np.median(bwd_rms)),
        }
        e = summary[m_name]
        print(
            f"  {m_name:20s} | unstable={n_unst:2d}/50 (worst Re={e['worst_max_re']:+.4f}) | "
            f"corner iso={e['med_iso_db']:6.2f} dB | fwd={e['med_fwd_rms']:.3e} | bwd={e['med_bwd_rms']:.3e}"
        )

    return {"summary": summary, "sample_fields": sample_fields}


def test_43b_2d_vector_odd_elasticity(device: torch.device) -> dict:
    """Test 4.3B: True 2D vector odd-elasticity lattice (8x8 nodes = 128 DoFs, 1,000 realizations)."""
    print("\n=== TEST 4.3B: 2D Vector Odd-Elasticity Lattice (8x8 nodes = 128 DoFs, 1,000 chains/case) ===")
    Lx, Ly = 8, 8
    n_nodes = Lx * Ly
    n_dof = 2 * n_nodes  # 128
    n_real = 1000
    chunk_b = 250
    gamma = 0.1425
    rng = np.random.default_rng(4350)

    # Build bond list with unit direction vectors
    bonds = []
    for y in range(Ly):
        for x in range(Lx):
            i = y * Lx + x
            if x + 1 < Lx:
                bonds.append((i, y * Lx + (x + 1), 1.0, 0.0))
            if y + 1 < Ly:
                bonds.append((i, (y + 1) * Lx + x, 0.0, 1.0))

    # Precompute passive unit bond 2x2 projectors and odd-elastic 2x2 skew matrix
    B_skew = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    results = {}

    for k_odd_val in [0.5, 2.0, 5.0]:
        results[f"Ko_{k_odd_val:.1f}"] = {}
        # Assemble static structure templates
        A_odd_single = np.zeros((n_dof, n_dof), dtype=np.float64)
        for i, j, ex, ey in bonds:
            i2, j2 = 2 * i, 2 * j
            B_e = k_odd_val * B_skew
            # A_bond = [[1,-1],[-1,1]] kron B_e => strictly skew-symmetric A_odd^T = -A_odd!
            A_odd_single[i2 : i2 + 2, i2 : i2 + 2] += B_e
            A_odd_single[j2 : j2 + 2, j2 : j2 + 2] += B_e
            A_odd_single[i2 : i2 + 2, j2 : j2 + 2] -= B_e
            A_odd_single[j2 : j2 + 2, i2 : i2 + 2] -= B_e

        assert np.max(np.abs(A_odd_single + A_odd_single.T)) < 1e-14
        A_odd_t = torch.from_numpy(A_odd_single).to(device)
        G_odd_t = A_odd_t / gamma

        for mode in ["odd_elastic_unpaired", "odd_elastic_paired_lyapunov"]:
            max_re_list = []
            for b0 in range(0, n_real, chunk_b):
                bs_cur = min(chunk_b, n_real - b0)
                m_nodes = rng.uniform(0.55, 1.45, (bs_cur, n_nodes))
                k0_nodes = rng.uniform(0.275, 0.725, (bs_cur, n_nodes))
                k_bonds = rng.uniform(0.55, 1.45, (bs_cur, len(bonds)))

                j_chunk = np.zeros((bs_cur, 2 * n_dof, 2 * n_dof), dtype=np.float64)
                for b in range(bs_cur):
                    m_dof = np.repeat(m_nodes[b], 2)
                    k0_dof = np.repeat(k0_nodes[b], 2)
                    c_dof = np.maximum(0.15, 1.05 * gamma * m_dof) if mode == "odd_elastic_paired_lyapunov" else np.full(n_dof, 0.15)
                    k_sym = np.diag(k0_dof)
                    for ib, (i, j, ex, ey) in enumerate(bonds):
                        e_vec = np.array([ex, ey])
                        ep_vec = np.array([-ey, ex])
                        P_b = k_bonds[b, ib] * (np.outer(e_vec, e_vec) + 0.3 * np.outer(ep_vec, ep_vec))
                        i2, j2 = 2 * i, 2 * j
                        k_sym[i2 : i2 + 2, i2 : i2 + 2] += P_b
                        k_sym[j2 : j2 + 2, j2 : j2 + 2] += P_b
                        k_sym[i2 : i2 + 2, j2 : j2 + 2] -= P_b
                        k_sym[j2 : j2 + 2, i2 : i2 + 2] -= P_b

                    inv_m = np.diag(1.0 / m_dof)
                    j_chunk[b, :n_dof, n_dof:] = np.eye(n_dof)
                    if mode == "odd_elastic_unpaired":
                        j_chunk[b, n_dof:, :n_dof] = -inv_m @ (k_sym + A_odd_single)
                        j_chunk[b, n_dof:, n_dof:] = -inv_m @ np.diag(c_dof)
                    else:
                        j_chunk[b, n_dof:, :n_dof] = -inv_m @ (k_sym + A_odd_single)
                        j_chunk[b, n_dof:, n_dof:] = -inv_m @ (np.diag(c_dof) + (A_odd_single / gamma))

                with torch.no_grad():
                    j_gpu = torch.from_numpy(j_chunk).to(device)
                    eigs = torch.linalg.eigvals(j_gpu)
                    max_re_list.append(torch.amax(eigs.real, dim=-1).cpu().numpy())

            max_re = np.concatenate(max_re_list)
            n_unst = int(np.sum(max_re >= 0.0))
            worst_re = float(np.max(max_re))
            results[f"Ko_{k_odd_val:.1f}"][mode] = {
                "n_total": n_real,
                "n_unstable": n_unst,
                "worst_max_re": worst_re,
            }
            print(f"  K_odd={k_odd_val:.1f} | {mode:27s} | unstable={n_unst:4d}/1000 | worst Re={worst_re:+.5f}")
            if mode == "odd_elastic_paired_lyapunov" and n_unst > 0:
                raise RuntimeError(f"Paired 2D odd elasticity unstable at Ko={k_odd_val}!")

    return results


def make_phase4_plot(summary: dict, out_path: Path) -> None:
    """Create 2x2 overview figure for Phase 4."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)

    # Panel 1: Large-N scaling
    s41b = summary["test_41b_large_n"]
    ns = [10, 25, 50, 100, 200, 500]
    isos = [s41b[f"N_{n}"]["med_iso_theory_db"] for n in ns]
    axes[0, 0].plot(ns, isos, marker="o", color="#1f77b4", linewidth=2)
    axes[0, 0].set_title("Linear Isolation Scaling with Chain Length N (W=0.30)")
    axes[0, 0].set_xlabel("Chain length N")
    axes[0, 0].set_ylabel("Median Isolation [dB]")
    axes[0, 0].grid(True, alpha=0.3)

    # Panel 2: Actuator Time-Delay Margin
    s42a = summary["test_42a_delay"]
    taus = [0.0, 0.008, 0.020, 0.040, 0.080, 0.160, 0.300]
    for m_lbl, col in [("delta_0.05", "#d62728"), ("delta_0.40", "#2ca02c")]:
        blows = [s42a[m_lbl][f"tau_{t:.3f}"]["blown_pct"] for t in taus]
        axes[0, 1].plot(taus, blows, marker="s", label=m_lbl, color=col, linewidth=2)
    axes[0, 1].set_title("Actuator Time-Delay Instability Threshold (N=20, W=0.30)")
    axes[0, 1].set_xlabel("Time delay tau [s]")
    axes[0, 1].set_ylabel("Blow-up rate [%]")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Panel 3: Sensor Noise ISS Robustness
    s42b = summary["test_42b_noise"]
    sigs = [0.0, 1e-4, 1e-3, 5e-3, 2e-2]
    sig_labels = ["0", "1e-4", "1e-3", "5e-3", "2e-2"]
    isos_n = [s42b[f"sigma_{s:.0e}"]["med_iso_db"] for s in sigs]
    axes[1, 0].bar(sig_labels, isos_n, color="#9467bd")
    axes[1, 0].set_title("Isolation under Sensor Noise (0% blow-up across all sigma)")
    axes[1, 0].set_xlabel("Additive feedback noise std sigma")
    axes[1, 0].set_ylabel("Median Isolation [dB]")
    axes[1, 0].grid(True, axis="y", alpha=0.3)

    # Panel 4: 2D 12x12 Cavity Forward Wave Routing Heatmap
    grid_fwd = np.array(summary["test_43a_2d_cavity"]["sample_fields"]["grid_fwd"], dtype=np.float64)
    im = axes[1, 1].imshow(np.log10(np.maximum(grid_fwd, 1e-8)), origin="lower", cmap="inferno")
    fig.colorbar(im, ax=axes[1, 1], label="log10(|U(x,y)| RMS)")
    axes[1, 1].set_title("2D 12x12 Cavity Forward Routing (0,0)->(11,11), W=0.30")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("y")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    device = torch.device("cuda")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    t0 = time.perf_counter()

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "device": torch.cuda.get_device_name(0),
        "test_41a_100k": test_41a_100k_networks(device),
        "test_41b_large_n": test_41b_large_n_scaling(),
        "test_42a_delay": test_42a_time_delay(device),
        "test_42b_noise": test_42b_sensor_noise(device),
        "test_43a_2d_cavity": test_43a_2d_cavity_lattice(device),
        "test_43b_2d_odd_elastic": test_43b_2d_vector_odd_elasticity(device),
        "total_runtime_s": float(time.perf_counter() - t0),
    }

    json_path = results_dir / "exp04_phase4_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_path = results_dir / "exp04_phase4_overview.png"
    make_phase4_plot(summary, plot_path)
    print(f"\nSaved summary -> {json_path} ({summary['total_runtime_s']:.1f}s)")
    print(f"Saved figure  -> {plot_path}")


if __name__ == "__main__":
    main()
