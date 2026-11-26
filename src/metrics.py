"""Metrics for directional wave isolation, distortion (THD), stability, and power."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_spectral_thd(
    signal: np.ndarray,
    dt: float,
    drive_omega: float,
) -> Dict[str, np.ndarray]:
    """Compute fundamental amplitude, harmonic THD (%), and out-of-band spurious ratio (%).

    Args:
        signal: Shape (B, M) steady-state time series.
        dt: Sample step.
        drive_omega: Driving angular frequency (rad/s).
    """
    b_size, m_len = signal.shape
    # Remove DC offset and apply Hann window to suppress spectral leakage
    sig = signal - np.mean(signal, axis=-1, keepdims=True)
    win = np.hanning(m_len)[None, :]
    sig_w = sig * win
    freqs = np.fft.rfftfreq(m_len, d=dt)
    spec = np.abs(np.fft.rfft(sig_w, axis=-1))

    f_drive = drive_omega / (2.0 * np.pi)
    df = freqs[1] - freqs[0]
    band_half = max(2.5 * df, 0.04 * f_drive)

    # Fundamental power around f_drive
    fund_mask = np.abs(freqs - f_drive) <= band_half
    p_fund = np.sum(spec[:, fund_mask] ** 2, axis=-1)

    # Harmonics 2*f_drive .. 5*f_drive
    p_harm = np.zeros(b_size, dtype=np.float64)
    harm_union = np.zeros_like(fund_mask)
    for h in range(2, 6):
        h_mask = np.abs(freqs - h * f_drive) <= band_half
        harm_union |= h_mask
        p_harm += np.sum(spec[:, h_mask] ** 2, axis=-1)

    # Out-of-band spurious power (neither DC, fundamental, nor harmonics)
    dc_mask = freqs <= 1.5 * df
    spurious_mask = ~(fund_mask | harm_union | dc_mask)
    p_spurious = np.sum(spec[:, spurious_mask] ** 2, axis=-1)

    eps = 1e-30
    thd_pct = 100.0 * np.sqrt(p_harm / (p_fund + eps))
    spurious_pct = 100.0 * np.sqrt(p_spurious / (p_fund + eps))
    return {
        "thd_pct": thd_pct,
        "spurious_pct": spurious_pct,
        "p_fund": p_fund,
    }


def compute_transmission_and_isolation(
    fwd_rec_u: np.ndarray,
    bwd_rec_u: np.ndarray,
    fwd_power: np.ndarray,
    fwd_blown: np.ndarray,
    bwd_blown: np.ndarray,
    dt: float,
    drive_omega: float,
) -> Dict[str, np.ndarray]:
    """Compute isolation (dB), forward/backward RMS, THD, and power for a batch.

    Assumes `fwd_rec_u` recorded sites `(0, N-1)` when driven at `0`,
    and `bwd_rec_u` recorded sites `(0, N-1)` when driven at `N-1`.
    So receiver for forward run is index `1` (site N-1),
    and receiver for backward run is index `0` (site 0).
    """
    u_fwd_rx = fwd_rec_u[:, :, 1]
    u_bwd_rx = bwd_rec_u[:, :, 0]

    rms_fwd = np.sqrt(np.mean(u_fwd_rx**2, axis=-1))
    rms_bwd = np.sqrt(np.mean(u_bwd_rx**2, axis=-1))

    isolation_db = 20.0 * np.log10((rms_fwd + 1e-15) / (rms_bwd + 1e-15))
    spec_stats = compute_spectral_thd(u_fwd_rx, dt=dt, drive_omega=drive_omega)
    mean_power_per_cell = np.mean(fwd_power, axis=-1)
    either_blown = fwd_blown | bwd_blown

    return {
        "rms_fwd": rms_fwd,
        "rms_bwd": rms_bwd,
        "isolation_db": isolation_db,
        "thd_pct": spec_stats["thd_pct"],
        "spurious_pct": spec_stats["spurious_pct"],
        "mean_power_per_cell": mean_power_per_cell,
        "blown_up": either_blown,
    }
