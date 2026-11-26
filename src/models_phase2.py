"""Phase 2 models: Gyroscopic-Lyapunov coupled non-reciprocal control and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

Phase2ModelName = Literal[
    "passive_chain",
    "gyro_only",
    "gyro_lyapunov_exact",
    "gyro_nl_hybrid",
    "threshold_gated_nhse",
]
BoundaryCondition = Literal["OBC", "PBC"]

_MODEL_IDS: Dict[Phase2ModelName, int] = {
    "passive_chain": 0,
    "gyro_only": 1,
    "gyro_lyapunov_exact": 2,
    "gyro_nl_hybrid": 3,
    "threshold_gated_nhse": 4,
}


@dataclass(frozen=True)
class Phase2Params:
    """Hyperparameters for Phase 2.1 decentralized control laws."""

    g_val: float = 1.0           # Gyroscopic bond coupling strength
    gamma_ratio: float = 0.95    # gamma = gamma_ratio * min_i(c_i / m_i)
    # Hybrid nonlinear extension
    gamma0_ratio: float = 0.85
    delta_gamma_ratio: float = 0.45
    e_on: float = 0.005
    e_off: float = 0.20
    eta_nl: float = 2.0
    # Threshold-gated NHSE without gyroscopic coupling
    eps_thresh: float = 0.60
    gamma_d: float = 2.0


@dataclass
class Phase2Batch:
    """Parameters for a batch of B 1D oscillator chains of length N."""

    m: torch.Tensor       # (B, N)
    c: torch.Tensor       # (B, N)
    k0: torch.Tensor      # (B, N)
    k: torch.Tensor       # (B, N) reciprocal bond stiffness
    g: torch.Tensor       # (B, N) gyroscopic skew-symmetric coupling
    eps_t: torch.Tensor   # (B, N) threshold-gated non-reciprocal coupling
    gamma_base: torch.Tensor  # (B, 1) global-safe local rate = ratio * min_i(c_i/m_i)
    gamma0: torch.Tensor      # (B, 1) hybrid base rate
    delta_gamma: torch.Tensor # (B, 1) hybrid adaptive boost
    bc: BoundaryCondition = "OBC"

    def to(self, device: torch.device, dtype: torch.dtype) -> "Phase2Batch":
        return Phase2Batch(
            m=self.m.to(device=device, dtype=dtype),
            c=self.c.to(device=device, dtype=dtype),
            k0=self.k0.to(device=device, dtype=dtype),
            k=self.k.to(device=device, dtype=dtype),
            g=self.g.to(device=device, dtype=dtype),
            eps_t=self.eps_t.to(device=device, dtype=dtype),
            gamma_base=self.gamma_base.to(device=device, dtype=dtype),
            gamma0=self.gamma0.to(device=device, dtype=dtype),
            delta_gamma=self.delta_gamma.to(device=device, dtype=dtype),
            bc=self.bc,
        )


def make_phase2_batch(
    batch_size: int,
    n_sites: int,
    disorder_w: float,
    params: Phase2Params,
    k_mean: float = 1.0,
    k0_mean: float = 0.5,
    c_mean: float = 0.15,
    m_mean: float = 1.0,
    bc: BoundaryCondition = "OBC",
    seed: int = 42,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
) -> Phase2Batch:
    """Generate a reproducible batch of disordered 1D chains for Phase 2."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def uniform_around(mean: float) -> torch.Tensor:
        if disorder_w == 0.0:
            return torch.full((batch_size, n_sites), mean, dtype=dtype)
        low = mean * (1.0 - disorder_w)
        high = mean * (1.0 + disorder_w)
        r = torch.rand((batch_size, n_sites), generator=gen, dtype=dtype)
        return low + (high - low) * r

    m = uniform_around(m_mean)
    k = uniform_around(k_mean)
    k0 = uniform_around(k0_mean)
    c = torch.full((batch_size, n_sites), c_mean, dtype=dtype)
    g = torch.full((batch_size, n_sites), params.g_val, dtype=dtype)
    eps_t = torch.full((batch_size, n_sites), params.eps_thresh, dtype=dtype)

    if bc == "OBC":
        k[:, -1] = 0.0
        g[:, -1] = 0.0
        eps_t[:, -1] = 0.0

    min_cm = torch.amin(c / m, dim=-1, keepdim=True)
    gamma_base = params.gamma_ratio * min_cm
    gamma0 = params.gamma0_ratio * min_cm
    delta_gamma = params.delta_gamma_ratio * min_cm

    batch = Phase2Batch(
        m=m, c=c, k0=k0, k=k, g=g, eps_t=eps_t,
        gamma_base=gamma_base, gamma0=gamma0, delta_gamma=delta_gamma, bc=bc,
    )
    if device is not None:
        batch = batch.to(device=device, dtype=dtype)
    return batch


def _eval_rhs_p2(
    u: torch.Tensor,
    v: torch.Tensor,
    u_pad: torch.Tensor,
    v_pad: torch.Tensor,
    m: torch.Tensor,
    inv_m: torch.Tensor,
    c: torch.Tensor,
    k0: torch.Tensor,
    k: torch.Tensor,
    k_left: torch.Tensor,
    g: torch.Tensor,
    g_left: torch.Tensor,
    eps_t: torch.Tensor,
    eps_t_left: torch.Tensor,
    gamma_base: torch.Tensor,
    gamma0: torch.Tensor,
    delta_gamma: torch.Tensor,
    e_on: float,
    e_off: float,
    eta_nl: float,
    gamma_d: float,
    is_pbc: bool,
    model_id: int,
    drive_mask: torch.Tensor,
    drive_val: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    u_pad[:, 1:-1].copy_(u)
    v_pad[:, 1:-1].copy_(v)
    if is_pbc:
        u_pad[:, 0].copy_(u[:, -1])
        u_pad[:, -1].copy_(u[:, 0])
        v_pad[:, 0].copy_(v[:, -1])
        v_pad[:, -1].copy_(v[:, 0])

    u_right = u_pad[:, 2:]
    u_left = u_pad[:, :-2]
    v_right = v_pad[:, 2:]
    v_left = v_pad[:, :-2]

    du_right = u_right - u
    du_left = u_left - u

    f_pass = -k0 * u + k * du_right + k_left * du_left - c * v

    if model_id == 0:  # passive_chain
        f_ctrl = torch.zeros_like(u)
        f_tot = f_pass
    elif model_id == 1:  # gyro_only
        f_ctrl = -g * v_right + g_left * v_left
        f_tot = f_pass + f_ctrl
    elif model_id == 2:  # gyro_lyapunov_exact
        f_ctrl = -g * (v_right + gamma_base * u_right) + g_left * (v_left + gamma_base * u_left)
        f_tot = f_pass + f_ctrl
    elif model_id == 3:  # gyro_nl_hybrid
        e_loc = (
            0.5 * m * (v * v)
            + 0.5 * k0 * (u * u)
            + 0.25 * k_left * (du_left * du_left)
            + 0.25 * k * (du_right * du_right)
        )
        r_on = (e_loc / e_on) ** 2
        r_off = (e_loc / e_off) ** 2
        w_e = (r_on / (1.0 + r_on)) * (1.0 / (1.0 + r_off))
        gamma_loc = gamma0 + delta_gamma * w_e
        f_gyro = -g * v_right + g_left * v_left
        f_skew_u = -g * u_right + g_left * u_left
        z0 = v + gamma0 * u
        f_damp_nl = -eta_nl * (z0 * z0 * z0)
        f_ctrl = f_gyro + gamma_loc * f_skew_u + f_damp_nl
        f_tot = f_pass + f_ctrl
    else:  # threshold_gated_nhse
        e_loc = (
            0.5 * m * (v * v)
            + 0.5 * k0 * (u * u)
            + 0.25 * k_left * (du_left * du_left)
            + 0.25 * k * (du_right * du_right)
        )
        r_on = (e_loc / e_on) ** 2
        r_off = (e_loc / e_off) ** 2
        w_e = (r_on / (1.0 + r_on)) * (1.0 / (1.0 + r_off))
        f_act_lin = -eps_t * du_right + eps_t_left * du_left
        f_ctrl = w_e * f_act_lin - gamma_d * (v * v * v)
        f_tot = f_pass + f_ctrl

    f_tot.addcmul_(drive_mask, drive_val)
    return f_tot * inv_m, f_ctrl


def _rk4_step_p2(
    u: torch.Tensor,
    v: torch.Tensor,
    u_pad: torch.Tensor,
    v_pad: torch.Tensor,
    m: torch.Tensor,
    inv_m: torch.Tensor,
    c: torch.Tensor,
    k0: torch.Tensor,
    k: torch.Tensor,
    k_left: torch.Tensor,
    g: torch.Tensor,
    g_left: torch.Tensor,
    eps_t: torch.Tensor,
    eps_t_left: torch.Tensor,
    gamma_base: torch.Tensor,
    gamma0: torch.Tensor,
    delta_gamma: torch.Tensor,
    e_on: float,
    e_off: float,
    eta_nl: float,
    gamma_d: float,
    is_pbc: bool,
    model_id: int,
    dt: float,
    drive_mask: torch.Tensor,
    d0: torch.Tensor,
    d_mid: torch.Tensor,
    d_end: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a1, f_ctrl1 = _eval_rhs_p2(
        u, v, u_pad, v_pad, m, inv_m, c, k0, k, k_left, g, g_left, eps_t, eps_t_left,
        gamma_base, gamma0, delta_gamma, e_on, e_off, eta_nl, gamma_d,
        is_pbc, model_id, drive_mask, d0,
    )
    k1_u, k1_v = v, a1

    u2 = u + 0.5 * dt * k1_u
    v2 = v + 0.5 * dt * k1_v
    a2, _ = _eval_rhs_p2(
        u2, v2, u_pad, v_pad, m, inv_m, c, k0, k, k_left, g, g_left, eps_t, eps_t_left,
        gamma_base, gamma0, delta_gamma, e_on, e_off, eta_nl, gamma_d,
        is_pbc, model_id, drive_mask, d_mid,
    )
    k2_u, k2_v = v2, a2

    u3 = u + 0.5 * dt * k2_u
    v3 = v + 0.5 * dt * k2_v
    a3, _ = _eval_rhs_p2(
        u3, v3, u_pad, v_pad, m, inv_m, c, k0, k, k_left, g, g_left, eps_t, eps_t_left,
        gamma_base, gamma0, delta_gamma, e_on, e_off, eta_nl, gamma_d,
        is_pbc, model_id, drive_mask, d_mid,
    )
    k3_u, k3_v = v3, a3

    u4 = u + dt * k3_u
    v4 = v + dt * k3_v
    a4, _ = _eval_rhs_p2(
        u4, v4, u_pad, v_pad, m, inv_m, c, k0, k, k_left, g, g_left, eps_t, eps_t_left,
        gamma_base, gamma0, delta_gamma, e_on, e_off, eta_nl, gamma_d,
        is_pbc, model_id, drive_mask, d_end,
    )
    k4_u, k4_v = v4, a4

    u_next = u + (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    power_step = torch.mean(torch.abs(f_ctrl1 * v), dim=-1)
    return u_next, v_next, power_step


def integrate_rk4_p2_gpu(
    lattice: Phase2Batch,
    model: Phase2ModelName,
    params: Phase2Params,
    u0: torch.Tensor,
    v0: torch.Tensor,
    dt: float,
    t_max: float,
    drive_site: Optional[Union[int, torch.Tensor]] = None,
    drive_amp: float = 0.0,
    drive_omega: float = 0.0,
    record_sites: Tuple[int, int] = (0, -1),
    record_start_frac: float = 0.0,
    blowup_threshold: float = 1e4,
) -> Dict[str, torch.Tensor]:
    """Fixed-step RK4 integrator using CUDA Graphs for Phase 2 models."""
    device = u0.device
    dtype = u0.dtype
    batch_size, n_sites = u0.shape
    n_steps = int(round(t_max / dt))
    record_start_step = int(round(record_start_frac * n_steps))
    n_rec = max(0, n_steps - record_start_step)
    is_pbc = lattice.bc == "PBC"
    model_id = _MODEL_IDS[model]

    if is_pbc:
        k_left = torch.roll(lattice.k, shifts=1, dims=-1)
        g_left = torch.roll(lattice.g, shifts=1, dims=-1)
        eps_t_left = torch.roll(lattice.eps_t, shifts=1, dims=-1)
    else:
        k_left = F.pad(lattice.k[:, :-1], (1, 0), value=0.0)
        g_left = F.pad(lattice.g[:, :-1], (1, 0), value=0.0)
        eps_t_left = F.pad(lattice.eps_t[:, :-1], (1, 0), value=0.0)

    inv_m = 1.0 / lattice.m
    drive_mask = torch.zeros((batch_size, n_sites), device=device, dtype=dtype)
    if drive_site is not None and drive_amp != 0.0:
        if isinstance(drive_site, torch.Tensor):
            row_idx = torch.arange(batch_size, device=device)
            s_idx = torch.where(drive_site >= 0, drive_site, n_sites + drive_site)
            drive_mask[row_idx, s_idx] = 1.0
        else:
            d_idx = drive_site if drive_site >= 0 else n_sites + drive_site
            drive_mask[:, d_idx] = 1.0

    site_a = record_sites[0] if record_sites[0] >= 0 else n_sites + record_sites[0]
    site_b = record_sites[1] if record_sites[1] >= 0 else n_sites + record_sites[1]

    if drive_site is not None and drive_amp != 0.0:
        steps_t = torch.arange(n_steps, device=device, dtype=dtype) * dt
        drive_all = drive_amp * torch.stack(
            [
                torch.sin(drive_omega * steps_t),
                torch.sin(drive_omega * (steps_t + 0.5 * dt)),
                torch.sin(drive_omega * (steps_t + dt)),
            ],
            dim=-1,
        )
    else:
        drive_all = torch.zeros((n_steps, 3), device=device, dtype=dtype)

    rec_u = torch.zeros((batch_size, n_rec, 2), device=device, dtype=dtype)
    rec_power = torch.zeros((batch_size, n_rec), device=device, dtype=dtype)

    with torch.no_grad():
        chunk = 20
        use_cuda_graph = (
            (device.type == "cuda")
            and (n_steps >= chunk)
            and (n_steps % chunk == 0)
            and (record_start_step % chunk == 0)
        )

        if use_cuda_graph:
            u_buf = u0.clone()
            v_buf = v0.clone()
            u_prev = u0.clone()
            v_prev = v0.clone()
            u_pad = torch.zeros((batch_size, n_sites + 2), device=device, dtype=dtype)
            v_pad = torch.zeros((batch_size, n_sites + 2), device=device, dtype=dtype)
            blown_buf = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            max_abs_buf = torch.amax(torch.abs(u_buf), dim=-1)
            drive_chunk = torch.zeros((chunk, 3), device=device, dtype=dtype)
            rec_u_chunk = torch.zeros((batch_size, chunk, 2), device=device, dtype=dtype)
            rec_p_chunk = torch.zeros((batch_size, chunk), device=device, dtype=dtype)

            def run_chunk() -> None:
                u_prev.copy_(u_buf)
                v_prev.copy_(v_buf)
                for j in range(chunk):
                    u_n, v_n, p_s = _rk4_step_p2(
                        u_buf, v_buf, u_pad, v_pad,
                        lattice.m, inv_m, lattice.c, lattice.k0, lattice.k, k_left,
                        lattice.g, g_left, lattice.eps_t, eps_t_left,
                        lattice.gamma_base, lattice.gamma0, lattice.delta_gamma,
                        params.e_on, params.e_off, params.eta_nl, params.gamma_d,
                        is_pbc, model_id, dt, drive_mask,
                        drive_chunk[j, 0], drive_chunk[j, 1], drive_chunk[j, 2],
                    )
                    u_buf.copy_(u_n)
                    v_buf.copy_(v_n)
                    rec_u_chunk[:, j, 0].copy_(u_buf[:, site_a])
                    rec_u_chunk[:, j, 1].copy_(u_buf[:, site_b])
                    rec_p_chunk[:, j].copy_(p_s)

                u_clean = torch.nan_to_num(u_buf, nan=blowup_threshold, posinf=blowup_threshold, neginf=-blowup_threshold)
                v_clean = torch.nan_to_num(v_buf, nan=0.0, posinf=blowup_threshold, neginf=-blowup_threshold)
                cur_abs = torch.amax(torch.abs(u_clean), dim=-1)
                bad = (~torch.isfinite(u_buf).all(dim=-1)) | (~torch.isfinite(v_buf).all(dim=-1)) | (cur_abs > blowup_threshold)
                newly_blown = bad & (~blown_buf)
                blown_buf.logical_or_(bad)
                active = (~blown_buf).unsqueeze(-1)
                u_buf.copy_(torch.where(active, u_clean, u_prev))
                v_buf.copy_(torch.where(active, v_clean, v_prev))
                valid_abs = torch.where(blown_buf, max_abs_buf, torch.maximum(max_abs_buf, cur_abs))
                max_abs_buf.copy_(torch.where(newly_blown, torch.full_like(max_abs_buf, blowup_threshold), valid_abs))

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                run_chunk()
            torch.cuda.current_stream().wait_stream(s)

            u_buf.copy_(u0)
            v_buf.copy_(v0)
            blown_buf.zero_()
            max_abs_buf.copy_(torch.amax(torch.abs(u_buf), dim=-1))

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_chunk()

            u_buf.copy_(u0)
            v_buf.copy_(v0)
            blown_buf.zero_()
            max_abs_buf.copy_(torch.amax(torch.abs(u_buf), dim=-1))

            n_chunks = n_steps // chunk
            for c_idx in range(n_chunks):
                s0 = c_idx * chunk
                drive_chunk.copy_(drive_all[s0 : s0 + chunk])
                graph.replay()
                if s0 >= record_start_step:
                    r0 = s0 - record_start_step
                    rec_u[:, r0 : r0 + chunk, :].copy_(rec_u_chunk)
                    rec_power[:, r0 : r0 + chunk].copy_(rec_p_chunk)

            u, v, blown_up, max_abs_u = u_buf, v_buf, blown_buf, max_abs_buf
        else:
            u = u0.clone()
            v = v0.clone()
            u_pad = torch.zeros((batch_size, n_sites + 2), device=device, dtype=dtype)
            v_pad = torch.zeros((batch_size, n_sites + 2), device=device, dtype=dtype)
            blown_up = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            max_abs_u = torch.amax(torch.abs(u), dim=-1)
            for step in range(n_steps):
                u_next, v_next, p_s = _rk4_step_p2(
                    u, v, u_pad, v_pad,
                    lattice.m, inv_m, lattice.c, lattice.k0, lattice.k, k_left,
                    lattice.g, g_left, lattice.eps_t, eps_t_left,
                    lattice.gamma_base, lattice.gamma0, lattice.delta_gamma,
                    params.e_on, params.e_off, params.eta_nl, params.gamma_d,
                    is_pbc, model_id, dt, drive_mask,
                    drive_all[step, 0], drive_all[step, 1], drive_all[step, 2],
                )
                u_clean = torch.nan_to_num(u_next, nan=blowup_threshold, posinf=blowup_threshold, neginf=-blowup_threshold)
                v_clean = torch.nan_to_num(v_next, nan=0.0, posinf=blowup_threshold, neginf=-blowup_threshold)
                cur_abs = torch.amax(torch.abs(u_clean), dim=-1)
                bad = (~torch.isfinite(u_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1)) | (cur_abs > blowup_threshold)
                newly_blown = bad & (~blown_up)
                blown_up = blown_up | bad
                active = (~blown_up).unsqueeze(-1)
                u = torch.where(active, u_clean, u)
                v = torch.where(active, v_clean, v)
                valid_abs = torch.where(blown_up, max_abs_u, torch.maximum(max_abs_u, cur_abs))
                max_abs_u = torch.where(newly_blown, torch.full_like(max_abs_u, blowup_threshold), valid_abs)
                if step >= record_start_step:
                    idx = step - record_start_step
                    rec_u[:, idx, 0] = u[:, site_a]
                    rec_u[:, idx, 1] = u[:, site_b]
                    rec_power[:, idx] = p_s

    return {
        "rec_u": rec_u,
        "rec_power": rec_power,
        "blown_up": blown_up,
        "max_abs_u": max_abs_u,
        "final_u": u,
        "final_v": v,
    }


def make_scipy_rhs_p2_single(
    m: np.ndarray,
    c: np.ndarray,
    k0: np.ndarray,
    k: np.ndarray,
    g: np.ndarray,
    eps_t: np.ndarray,
    bc: BoundaryCondition,
    model: Phase2ModelName,
    params: Phase2Params,
    drive_site: Optional[int] = None,
    drive_amp: float = 0.0,
    drive_omega: float = 0.0,
):
    """Pure NumPy/SciPy reference RHS for Phase 2 cross-checking."""
    n_sites = len(m)
    min_cm = float(np.min(c / m))
    gamma_base = params.gamma_ratio * min_cm
    gamma0 = params.gamma0_ratio * min_cm
    delta_gamma = params.delta_gamma_ratio * min_cm

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        u = y[:n_sites]
        v = y[n_sites:]

        if bc == "PBC":
            u_right = np.roll(u, -1)
            u_left = np.roll(u, 1)
            v_right = np.roll(v, -1)
            v_left = np.roll(v, 1)
            k_left = np.roll(k, 1)
            g_left = np.roll(g, 1)
            eps_t_left = np.roll(eps_t, 1)
        else:
            u_right = np.concatenate([u[1:], [0.0]])
            u_left = np.concatenate([[0.0], u[:-1]])
            v_right = np.concatenate([v[1:], [0.0]])
            v_left = np.concatenate([[0.0], v[:-1]])
            k_left = np.concatenate([[0.0], k[:-1]])
            g_left = np.concatenate([[0.0], g[:-1]])
            eps_t_left = np.concatenate([[0.0], eps_t[:-1]])

        du_right = u_right - u
        du_left = u_left - u
        f_pass = -k0 * u + k * du_right + k_left * du_left - c * v

        if model == "passive_chain":
            f_ctrl = np.zeros_like(u)
        elif model == "gyro_only":
            f_ctrl = -g * v_right + g_left * v_left
        elif model == "gyro_lyapunov_exact":
            f_ctrl = -g * (v_right + gamma_base * u_right) + g_left * (v_left + gamma_base * u_left)
        elif model == "gyro_nl_hybrid":
            e_loc = 0.5 * m * v**2 + 0.5 * k0 * u**2 + 0.25 * k_left * du_left**2 + 0.25 * k * du_right**2
            r_on = (e_loc / params.e_on) ** 2
            r_off = (e_loc / params.e_off) ** 2
            w_e = (r_on / (1.0 + r_on)) * (1.0 / (1.0 + r_off))
            gamma_loc = gamma0 + delta_gamma * w_e
            f_gyro = -g * v_right + g_left * v_left
            f_skew_u = -g * u_right + g_left * u_left
            z0 = v + gamma0 * u
            f_ctrl = f_gyro + gamma_loc * f_skew_u - params.eta_nl * (z0**3)
        elif model == "threshold_gated_nhse":
            e_loc = 0.5 * m * v**2 + 0.5 * k0 * u**2 + 0.25 * k_left * du_left**2 + 0.25 * k * du_right**2
            r_on = (e_loc / params.e_on) ** 2
            r_off = (e_loc / params.e_off) ** 2
            w_e = (r_on / (1.0 + r_on)) * (1.0 / (1.0 + r_off))
            f_act_lin = -eps_t * du_right + eps_t_left * du_left
            f_ctrl = w_e * f_act_lin - params.gamma_d * (v**3)
        else:
            raise ValueError(f"Unknown model: {model}")

        f_tot = f_pass + f_ctrl
        if drive_site is not None and drive_amp != 0.0:
            f_tot[drive_site] += drive_amp * np.sin(drive_omega * t)

        return np.concatenate([v, f_tot / m])

    return rhs


def build_linear_matrices_np(
    m: np.ndarray,
    c: np.ndarray,
    k0: np.ndarray,
    k: np.ndarray,
    g: np.ndarray,
    gamma: float,
    bc: BoundaryCondition,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build M, C, G, K_sym, A matrices for linear spectral and FRF analysis."""
    n = len(m)
    m_mat = np.diag(m)
    c_mat = np.diag(c)
    k_sym = np.diag(k0)
    g_mat = np.zeros((n, n), dtype=np.float64)

    n_bonds = n if bc == "PBC" else n - 1
    for i in range(n_bonds):
        j = (i + 1) % n
        k_sym[i, i] += k[i]
        k_sym[j, j] += k[i]
        k_sym[i, j] -= k[i]
        k_sym[j, i] -= k[i]

        g_mat[i, j] += g[i]
        g_mat[j, i] -= g[i]

    a_mat = gamma * g_mat
    return m_mat, c_mat, g_mat, k_sym, a_mat


def check_linear_eigenvalues_batch(
    batch: Phase2Batch,
    gamma_ratio: float,
) -> np.ndarray:
    """Compute max Re(lambda) of the exact 2N x 2N state-space Jacobian for each realization."""
    m_np = batch.m.cpu().numpy()
    c_np = batch.c.cpu().numpy()
    k0_np = batch.k0.cpu().numpy()
    k_np = batch.k.cpu().numpy()
    g_np = batch.g.cpu().numpy()
    b_size, n = m_np.shape
    max_re = np.empty(b_size, dtype=np.float64)

    for b in range(b_size):
        gamma = gamma_ratio * float(np.min(c_np[b] / m_np[b]))
        m_mat, c_mat, g_mat, k_sym, a_mat = build_linear_matrices_np(
            m_np[b], c_np[b], k0_np[b], k_np[b], g_np[b], gamma, batch.bc,
        )
        inv_m = np.diag(1.0 / m_np[b])
        j_top = np.hstack([np.zeros((n, n)), np.eye(n)])
        j_bot = np.hstack([-inv_m @ (k_sym + a_mat), -inv_m @ (c_mat + g_mat)])
        j_mat = np.vstack([j_top, j_bot])
        eigs = np.linalg.eigvals(j_mat)
        max_re[b] = float(np.max(np.real(eigs)))

    return max_re


def compute_linear_frf(
    batch: Phase2Batch,
    omegas: np.ndarray,
    model: Literal["passive_chain", "gyro_only", "gyro_lyapunov_exact"],
    gamma_ratio: float = 0.95,
    drive_amp: float = 0.05,
) -> Dict[str, np.ndarray]:
    """Compute exact steady-state harmonic FRF (RMS at site N-1 fwd and site 0 bwd).

    Notice RMS of A * sin(omega * t) response with complex phasor U is |U| / sqrt(2).
    """
    m_np = batch.m.cpu().numpy()
    c_np = batch.c.cpu().numpy()
    k0_np = batch.k0.cpu().numpy()
    k_np = batch.k.cpu().numpy()
    g_np = batch.g.cpu().numpy()
    b_size, n = m_np.shape
    n_w = len(omegas)

    fwd_rms = np.empty((b_size, n_w), dtype=np.float64)
    bwd_rms = np.empty((b_size, n_w), dtype=np.float64)
    f_fwd = np.zeros(n, dtype=np.complex128)
    f_fwd[0] = drive_amp
    f_bwd = np.zeros(n, dtype=np.complex128)
    f_bwd[-1] = drive_amp
    rhs_pair = np.column_stack([f_fwd, f_bwd])

    for b in range(b_size):
        gamma = gamma_ratio * float(np.min(c_np[b] / m_np[b])) if model == "gyro_lyapunov_exact" else 0.0
        g_use = np.zeros_like(g_np[b]) if model == "passive_chain" else g_np[b]
        m_mat, c_mat, g_mat, k_sym, a_mat = build_linear_matrices_np(
            m_np[b], c_np[b], k0_np[b], k_np[b], g_use, gamma, batch.bc,
        )
        d_mat = c_mat + g_mat
        k_tot = k_sym + a_mat
        for iw, w in enumerate(omegas):
            z_dyn = -(w**2) * m_mat + 1j * w * d_mat + k_tot
            sol = np.linalg.solve(z_dyn, rhs_pair)
            fwd_rms[b, iw] = float(np.abs(sol[n - 1, 0]) / np.sqrt(2.0))
            bwd_rms[b, iw] = float(np.abs(sol[0, 1]) / np.sqrt(2.0))

    iso_db = 20.0 * np.log10(np.maximum(fwd_rms, 1e-300) / np.maximum(bwd_rms, 1e-300))
    return {
        "omegas": omegas,
        "fwd_rms": fwd_rms,
        "bwd_rms": bwd_rms,
        "iso_db": iso_db,
    }
