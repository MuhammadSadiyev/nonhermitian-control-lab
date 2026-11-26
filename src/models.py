"""Batched GPU (PyTorch + CUDA Graph) and CPU reference models for decentralized nonlinear non-Hermitian lattices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

ModelName = Literal[
    "linear_nhse",
    "saturated_nhse",
    "energy_regulated_nhse",
    "power_barrier_nhse",
]
BoundaryCondition = Literal["OBC", "PBC"]

_MODEL_IDS: Dict[ModelName, int] = {
    "linear_nhse": 0,
    "saturated_nhse": 1,
    "energy_regulated_nhse": 2,
    "power_barrier_nhse": 3,
}


@dataclass(frozen=True)
class ControlParams:
    """Fixed hyperparameters for the benchmarked decentralized control laws."""

    # Baseline 2: naive actuator saturation
    f_max: float = 0.20
    # Candidate A: energy-regulated gain scheduling + cubic/energy damping
    alpha: float = 5.0
    gamma: float = 2.0
    beta: float = 2.0
    # Candidate B: smooth local passivity / energy-barrier gate
    e_ref: float = 0.15
    w_e: float = 0.04
    gamma_bar: float = 1.5


@dataclass
class LatticeBatch:
    """Parameters for a batch of B 1D oscillator chains of length N."""

    m: torch.Tensor       # (B, N)
    c: torch.Tensor       # (B, N)
    k0: torch.Tensor      # (B, N)
    k: torch.Tensor       # (B, N) bond i connects site i and (i+1) % N
    eps: torch.Tensor     # (B, N) active coupling on bond i
    bc: BoundaryCondition = "OBC"

    def to(self, device: torch.device, dtype: torch.dtype) -> "LatticeBatch":
        return LatticeBatch(
            m=self.m.to(device=device, dtype=dtype),
            c=self.c.to(device=device, dtype=dtype),
            k0=self.k0.to(device=device, dtype=dtype),
            k=self.k.to(device=device, dtype=dtype),
            eps=self.eps.to(device=device, dtype=dtype),
            bc=self.bc,
        )


def make_disordered_batch(
    batch_size: int,
    n_sites: int,
    disorder_w: float,
    eps_val: float,
    k_mean: float = 1.0,
    k0_mean: float = 0.5,
    c_mean: float = 0.15,
    m_mean: float = 1.0,
    bc: BoundaryCondition = "OBC",
    seed: int = 42,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float64,
) -> LatticeBatch:
    """Generate a reproducible batch of disordered 1D chains."""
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
    eps = torch.full((batch_size, n_sites), eps_val, dtype=dtype)

    if bc == "OBC":
        k[:, -1] = 0.0
        eps[:, -1] = 0.0

    batch = LatticeBatch(m=m, c=c, k0=k0, k=k, eps=eps, bc=bc)
    if device is not None:
        batch = batch.to(device=device, dtype=dtype)
    return batch


def _eval_rhs(
    u: torch.Tensor,
    v: torch.Tensor,
    u_pad: torch.Tensor,
    m: torch.Tensor,
    inv_m: torch.Tensor,
    c: torch.Tensor,
    k0: torch.Tensor,
    k: torch.Tensor,
    k_left: torch.Tensor,
    eps: torch.Tensor,
    eps_left: torch.Tensor,
    is_pbc: bool,
    model_id: int,
    f_max: float,
    alpha: float,
    gamma: float,
    beta: float,
    e_ref: float,
    w_e: float,
    gamma_bar: float,
    drive_mask: torch.Tensor,
    drive_val: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    u_pad[:, 1:-1].copy_(u)
    if is_pbc:
        u_pad[:, 0].copy_(u[:, -1])
        u_pad[:, -1].copy_(u[:, 0])

    du_right = u_pad[:, 2:] - u
    du_left = u_pad[:, :-2] - u

    f_pass = -k0 * u + k * du_right + k_left * du_left - c * v
    f_act_lin = -eps * du_right + eps_left * du_left

    if model_id == 0:
        f_act = f_act_lin
        f_tot = f_pass + f_act
    elif model_id == 1:
        f_act = f_max * torch.tanh(f_act_lin / f_max)
        f_tot = f_pass + f_act
    elif model_id == 2:
        e_loc = (
            0.5 * m * (v * v)
            + 0.5 * k0 * (u * u)
            + 0.25 * k_left * (du_left * du_left)
            + 0.25 * k * (du_right * du_right)
        )
        f_act = f_act_lin / (1.0 + alpha * e_loc)
        g_nl = gamma * (v * v * v) + beta * e_loc * v
        f_tot = f_pass + f_act - g_nl
    else:
        e_loc = (
            0.5 * m * (v * v)
            + 0.5 * k0 * (u * u)
            + 0.25 * k_left * (du_left * du_left)
            + 0.25 * k * (du_right * du_right)
        )
        scaled_e = (e_loc - e_ref) / w_e
        sigma = 0.5 * (1.0 - torch.tanh(scaled_e))
        f_act = sigma * f_act_lin
        g_nl = gamma_bar * F.softplus(scaled_e) * v
        f_tot = f_pass + f_act - g_nl

    f_tot.addcmul_(drive_mask, drive_val)
    return f_tot * inv_m, f_act


def _rk4_step_raw(
    u: torch.Tensor,
    v: torch.Tensor,
    u_pad: torch.Tensor,
    m: torch.Tensor,
    inv_m: torch.Tensor,
    c: torch.Tensor,
    k0: torch.Tensor,
    k: torch.Tensor,
    k_left: torch.Tensor,
    eps: torch.Tensor,
    eps_left: torch.Tensor,
    is_pbc: bool,
    model_id: int,
    f_max: float,
    alpha: float,
    gamma: float,
    beta: float,
    e_ref: float,
    w_e: float,
    gamma_bar: float,
    dt: float,
    drive_mask: torch.Tensor,
    d0: torch.Tensor,
    d_mid: torch.Tensor,
    d_end: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a1, f_act1 = _eval_rhs(
        u, v, u_pad, m, inv_m, c, k0, k, k_left, eps, eps_left,
        is_pbc, model_id, f_max, alpha, gamma, beta, e_ref, w_e, gamma_bar,
        drive_mask, d0,
    )
    k1_u, k1_v = v, a1

    u2 = u + 0.5 * dt * k1_u
    v2 = v + 0.5 * dt * k1_v
    a2, _ = _eval_rhs(
        u2, v2, u_pad, m, inv_m, c, k0, k, k_left, eps, eps_left,
        is_pbc, model_id, f_max, alpha, gamma, beta, e_ref, w_e, gamma_bar,
        drive_mask, d_mid,
    )
    k2_u, k2_v = v2, a2

    u3 = u + 0.5 * dt * k2_u
    v3 = v + 0.5 * dt * k2_v
    a3, _ = _eval_rhs(
        u3, v3, u_pad, m, inv_m, c, k0, k, k_left, eps, eps_left,
        is_pbc, model_id, f_max, alpha, gamma, beta, e_ref, w_e, gamma_bar,
        drive_mask, d_mid,
    )
    k3_u, k3_v = v3, a3

    u4 = u + dt * k3_u
    v4 = v + dt * k3_v
    a4, _ = _eval_rhs(
        u4, v4, u_pad, m, inv_m, c, k0, k, k_left, eps, eps_left,
        is_pbc, model_id, f_max, alpha, gamma, beta, e_ref, w_e, gamma_bar,
        drive_mask, d_end,
    )
    k4_u, k4_v = v4, a4

    u_next = u + (dt / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    power_step = torch.mean(torch.abs(f_act1 * v), dim=-1)
    return u_next, v_next, power_step


def integrate_rk4_gpu(
    lattice: LatticeBatch,
    model: ModelName,
    ctrl: ControlParams,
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
    """Fixed-step RK4 integrator using CUDA Graphs for fast batched GPU execution.

    `drive_site` may be None, an int (same site for whole batch), or a 1D int tensor
    of shape (B,) specifying a drive site per realization in the batch.
    """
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
        eps_left = torch.roll(lattice.eps, shifts=1, dims=-1)
    else:
        k_left = F.pad(lattice.k[:, :-1], (1, 0), value=0.0)
        eps_left = F.pad(lattice.eps[:, :-1], (1, 0), value=0.0)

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
        chunk = 10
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
            blown_buf = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            max_abs_buf = torch.amax(torch.abs(u_buf), dim=-1)
            drive_chunk = torch.zeros((chunk, 3), device=device, dtype=dtype)
            rec_u_chunk = torch.zeros((batch_size, chunk, 2), device=device, dtype=dtype)
            rec_p_chunk = torch.zeros((batch_size, chunk), device=device, dtype=dtype)

            def run_chunk() -> None:
                u_prev.copy_(u_buf)
                v_prev.copy_(v_buf)
                for j in range(chunk):
                    u_n, v_n, p_s = _rk4_step_raw(
                        u_buf, v_buf, u_pad,
                        lattice.m, inv_m, lattice.c, lattice.k0, lattice.k, k_left,
                        lattice.eps, eps_left, is_pbc, model_id,
                        ctrl.f_max, ctrl.alpha, ctrl.gamma, ctrl.beta,
                        ctrl.e_ref, ctrl.w_e, ctrl.gamma_bar,
                        dt, drive_mask,
                        drive_chunk[j, 0], drive_chunk[j, 1], drive_chunk[j, 2],
                    )
                    u_buf.copy_(u_n)
                    v_buf.copy_(v_n)
                    rec_u_chunk[:, j, 0].copy_(u_buf[:, site_a])
                    rec_u_chunk[:, j, 1].copy_(u_buf[:, site_b])
                    rec_p_chunk[:, j].copy_(p_s)

                # Check blow-up once per chunk (10 steps = 0.05s cannot overflow float64)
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
            blown_up = torch.zeros((batch_size,), device=device, dtype=torch.bool)
            max_abs_u = torch.amax(torch.abs(u), dim=-1)
            for step in range(n_steps):
                u_next, v_next, p_s = _rk4_step_raw(
                    u, v, u_pad,
                    lattice.m, inv_m, lattice.c, lattice.k0, lattice.k, k_left,
                    lattice.eps, eps_left, is_pbc, model_id,
                    ctrl.f_max, ctrl.alpha, ctrl.gamma, ctrl.beta,
                    ctrl.e_ref, ctrl.w_e, ctrl.gamma_bar,
                    dt, drive_mask,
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


def make_scipy_rhs_single(
    m: np.ndarray,
    c: np.ndarray,
    k0: np.ndarray,
    k: np.ndarray,
    eps: np.ndarray,
    bc: BoundaryCondition,
    model: ModelName,
    ctrl: ControlParams,
    drive_site: Optional[int] = None,
    drive_amp: float = 0.0,
    drive_omega: float = 0.0,
):
    """Pure NumPy/SciPy reference RHS for independent cross-checking (single chain)."""
    n_sites = len(m)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        u = y[:n_sites]
        v = y[n_sites:]

        if bc == "PBC":
            u_right = np.roll(u, -1)
            u_left = np.roll(u, 1)
            k_left = np.roll(k, 1)
            eps_left = np.roll(eps, 1)
        else:
            u_right = np.concatenate([u[1:], [0.0]])
            u_left = np.concatenate([[0.0], u[:-1]])
            k_left = np.concatenate([[0.0], k[:-1]])
            eps_left = np.concatenate([[0.0], eps[:-1]])

        du_right = u_right - u
        du_left = u_left - u

        f_pass = -k0 * u + k * du_right + k_left * du_left - c * v
        f_act_lin = -eps * du_right + eps_left * du_left
        e_loc = 0.5 * m * v**2 + 0.5 * k0 * u**2 + 0.25 * k_left * du_left**2 + 0.25 * k * du_right**2

        if model == "linear_nhse":
            f_act = f_act_lin
            g_nl = np.zeros_like(v)
        elif model == "saturated_nhse":
            f_act = ctrl.f_max * np.tanh(f_act_lin / ctrl.f_max)
            g_nl = np.zeros_like(v)
        elif model == "energy_regulated_nhse":
            f_act = f_act_lin / (1.0 + ctrl.alpha * e_loc)
            g_nl = ctrl.gamma * (v**3) + ctrl.beta * e_loc * v
        elif model == "power_barrier_nhse":
            scaled_e = (e_loc - ctrl.e_ref) / ctrl.w_e
            sigma = 0.5 * (1.0 - np.tanh(scaled_e))
            f_act = sigma * f_act_lin
            g_nl = ctrl.gamma_bar * np.logaddexp(0.0, scaled_e) * v
        else:
            raise ValueError(f"Unknown model: {model}")

        f_tot = f_pass + f_act - g_nl
        if drive_site is not None and drive_amp != 0.0:
            f_tot[drive_site] += drive_amp * np.sin(drive_omega * t)

        return np.concatenate([v, f_tot / m])

    return rhs
