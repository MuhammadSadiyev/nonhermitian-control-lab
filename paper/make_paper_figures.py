"""Generate all 4 publication-grade figures strictly from verified results/*.json files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1() -> None:
    """Fig 1: Phase 1 limit-cycle failure vs Phase 2 zero self-oscillation + Phase 3 40k hunt."""
    with open(RESULTS / "exp01_summary.json", encoding="utf-8") as f:
        e1 = json.load(f)
    with open(RESULTS / "exp02_phase2_1_summary.json", encoding="utf-8") as f:
        e2 = json.load(f)
    with open(RESULTS / "phase3_proofs_summary.json", encoding="utf-8") as f:
        p3 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel (a): Zero-drive steady-state RMS (OBC, W=0.30, tiny kick 1e-3)
    labels_a = [
        "Naive Sat.\n(Phase 1)",
        "Energy Reg.\n(Phase 1)",
        "Power Bar.\n(Phase 1)",
        "Gyro-Lyap.\n(Phase 2)",
    ]
    vals_a = [
        e1["test3_self_oscillation"]["eps_0.6"]["W_0.30"]["saturated_nhse"]["ss_rms_median"],
        e1["test3_self_oscillation"]["eps_0.6"]["W_0.30"]["energy_regulated_nhse"]["ss_rms_median"],
        e1["test3_self_oscillation"]["eps_0.6"]["W_0.30"]["power_barrier_nhse"]["ss_rms_median"],
        e2["check21_self_oscillation"]["OBC"]["tiny_1e-3"]["gyro_lyapunov_exact"]["ss_rms_median"],
    ]
    cols_a = ["#ff7f0e", "#d62728", "#9467bd", "#2ca02c"]
    bars_a = ax1.bar(labels_a, vals_a, color=cols_a, edgecolor="black", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_ylim(1e-9, 5.0)
    ax1.axhline(1e-6, color="black", linestyle="--", linewidth=1.0, label="Gate 2 threshold ($10^{-6}$)")
    for b, v in zip(bars_a, vals_a):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.45, f"{v:.2e}", ha="center", va="bottom", fontsize=8)
    ax1.set_title("(a) Zero-Drive Self-Oscillation Check ($W=0.30$, OBC)")
    ax1.set_ylabel("Median Steady-State RMS ($A=0$)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel (b): Phase 3 Adversarial Hunt (40,000 extreme networks, N=20 shown)
    vars_b = [
        ("uniform_exact_boundary", "Uniform\n$\\gamma=\\min(c/m)$"),
        ("local_damping_matched", "Local Damping\nMatched"),
        ("bond_local_skew", "Bond-Local\nSkew $\\gamma_{ij}$"),
        ("site_local_G_Gamma", "Site-Local\n$G\\Gamma$"),
    ]
    obc_pct = [100.0 * p3["hunt_34_adversarial"]["by_case"]["OBC"]["N_20"][k]["n_unstable_gt_0"] / 5000.0 for k, _ in vars_b]
    pbc_pct = [100.0 * p3["hunt_34_adversarial"]["by_case"]["PBC"]["N_20"][k]["n_unstable_gt_0"] / 5000.0 for k, _ in vars_b]
    x = np.arange(len(vars_b))
    w = 0.36
    b1 = ax2.bar(x - w / 2, obc_pct, width=w, label="OBC ($N=20$, 5k)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    b2 = ax2.bar(x + w / 2, pbc_pct, width=w, label="PBC ($N=20$, 5k)", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    for bar, pct in list(zip(b1, obc_pct)) + list(zip(b2, pbc_pct)):
        ax2.text(bar.get_x() + bar.get_width() / 2, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in vars_b], fontsize=8.5)
    ax2.set_ylim(0, 68)
    ax2.set_title("(b) Adversarial Heterogeneity Hunt ($m,k \\in [0.05, 20]$)")
    ax2.set_ylabel("Unstable Networks [%]")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    _save_fig(fig, "fig1_stability_and_counterexamples")


def make_fig2() -> None:
    """Fig 2: 2D (g, omega) isolation & forward maps + Large-N scaling up to N=500."""
    with open(RESULTS / "exp03_phase2_2_summary.json", encoding="utf-8") as f:
        e3 = json.load(f)
    with open(RESULTS / "exp04_phase4_summary.json", encoding="utf-8") as f:
        e4 = json.load(f)

    c22 = e3["check222"]
    g_vals = np.array(c22["g_vals"])
    omegas = np.array(c22["omegas"])
    med_iso = np.array(c22["med_iso_db"])
    med_fwd = np.array(c22["med_fwd"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel (a): 2D Isolation + analytical g_opt
    im1 = ax1.pcolormesh(omegas, g_vals, np.clip(med_iso, 0, 140), shading="auto", cmap="plasma")
    fig.colorbar(im1, ax=ax1, label="Isolation [dB]")
    gamma_d = 0.95 * 0.15 / 1.30
    g_opt = 1.0 / np.sqrt(gamma_d**2 + omegas**2)
    ax1.plot(omegas, g_opt, "w--", linewidth=2.0, label=r"$g_{\mathrm{opt}}(\omega)$")
    ax1.set_ylim(g_vals[0], g_vals[-1])
    ax1.set_title("(a) 2D Isolation Map ($N=40$, $W=0.30$)")
    ax1.set_xlabel(r"Frequency $\omega$ [rad/s]")
    ax1.set_ylabel(r"Gyroscopic coupling $g$")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel (b): 2D Forward RMS passband
    im2 = ax2.pcolormesh(omegas, g_vals, np.log10(np.maximum(med_fwd, 1e-8)), shading="auto", cmap="viridis")
    fig.colorbar(im2, ax=ax2, label=r"$\log_{10}(\mathrm{Forward\;RMS})$")
    ax2.set_title("(b) Passband Forward Transmission ($W=0.30$)")
    ax2.set_xlabel(r"Frequency $\omega$ [rad/s]")
    ax2.set_ylabel(r"Gyroscopic coupling $g$")

    # Panel (c): Large-N scaling (N=10..500)
    ns = [10, 25, 50, 100, 200, 500]
    isos = [e4["test_41b_large_n"][f"N_{n}"]["med_iso_theory_db"] for n in ns]
    fwds = [e4["test_41b_large_n"][f"N_{n}"]["med_fwd_rms"] for n in ns]
    ax3.plot(ns, isos, "o-", color="#1f77b4", linewidth=2.0, label="Isolation [dB]")
    ax3.set_title("(c) Scaling to $N=500$ ($W=0.30$, $\\omega=0.85$)")
    ax3.set_xlabel("Chain length $N$")
    ax3.set_ylabel("Median Isolation [dB]", color="#1f77b4")
    ax3.tick_params(axis="y", labelcolor="#1f77b4")
    ax3.grid(True, alpha=0.3)

    ax3_r = ax3.twinx()
    ax3_r.semilogy(ns, fwds, "s--", color="#d62728", linewidth=1.8, label="Forward RMS")
    ax3_r.set_ylabel("Median Forward RMS", color="#d62728")
    ax3_r.tick_params(axis="y", labelcolor="#d62728")

    plt.tight_layout()
    _save_fig(fig, "fig2_isolation_law_and_scaling")


def make_fig3() -> None:
    """Fig 3: Actuator time-delay stability limit and sensor-noise ISS curves."""
    with open(RESULTS / "exp04_phase4_summary.json", encoding="utf-8") as f:
        e4 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel (a): Time delay
    d42a = e4["test_42a_delay"]
    taus = [0.0, 0.008, 0.020, 0.040, 0.080, 0.160, 0.300]
    b05 = [d42a["delta_0.05"][f"tau_{t:.3f}"]["blown_pct"] for t in taus]
    b40 = [d42a["delta_0.40"][f"tau_{t:.3f}"]["blown_pct"] for t in taus]
    ax1.plot(taus, b05, "o-", color="#d62728", linewidth=2.0, label=r"Blow-up ($\delta=0.05$)")
    ax1.plot(taus, b40, "s--", color="#2ca02c", linewidth=2.0, label=r"Blow-up ($\delta=0.40$)")
    ax1.axvspan(0.04, 0.08, color="gray", alpha=0.18, label=r"$\tau_{\mathrm{crit}} \in (0.04, 0.08)\,\mathrm{s}$")
    ax1.set_title("(a) Actuator Loop Time-Delay Threshold ($N=20$, $W=0.30$)")
    ax1.set_xlabel(r"Actuator Delay $\tau$ [s]")
    ax1.set_ylabel("Blow-up Rate [%]")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="center right", fontsize=8)

    # Panel (b): Sensor noise ISS
    d42b = e4["test_42b_noise"]
    sigs = [0.0, 1e-4, 1e-3, 5e-3, 2e-2]
    sig_lbls = ["0", "$10^{-4}$", "$10^{-3}$", "$5\\times 10^{-3}$", "$2\\times 10^{-2}$"]
    isos = [d42b[f"sigma_{s:.0e}"]["med_iso_db"] for s in sigs]
    spurs = [d42b[f"sigma_{s:.0e}"]["med_spurious_pct"] for s in sigs]
    x = np.arange(len(sigs))
    ax2.bar(x, isos, width=0.55, color="#9467bd", alpha=0.85, edgecolor="black", linewidth=0.6, label="Isolation [dB]")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sig_lbls)
    ax2.set_title("(b) Sensor-Noise ISS Robustness (0% Blow-up for all $\\sigma$)")
    ax2.set_xlabel(r"Feedback Noise Std $\sigma$")
    ax2.set_ylabel("Median Isolation [dB]", color="#5c3586")
    ax2.grid(True, axis="y", alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, spurs, "D-", color="#d62728", linewidth=2.0, label="Spurious [%]")
    ax2_r.set_ylabel("Spurious Frequency Ratio [%]", color="#d62728")
    ax2_r.tick_params(axis="y", labelcolor="#d62728")

    plt.tight_layout()
    _save_fig(fig, "fig3_mechatronic_robustness")


def make_fig4() -> None:
    """Fig 4: 2D 12x12 cavity routing (fwd vs bwd) + 2D vector odd-elasticity stabilization."""
    with open(RESULTS / "exp04_phase4_summary.json", encoding="utf-8") as f:
        e4 = json.load(f)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))
    g_fwd = np.array(e4["test_43a_2d_cavity"]["sample_fields"]["grid_fwd"], dtype=np.float64)
    g_bwd = np.array(e4["test_43a_2d_cavity"]["sample_fields"]["grid_bwd"], dtype=np.float64)

    vmin = -6.0
    vmax = -1.2
    im1 = ax1.imshow(np.log10(np.maximum(g_fwd, 1e-8)), origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    fig.colorbar(im1, ax=ax1, label=r"$\log_{10}|U(x,y)|$")
    ax1.set_title(r"(a) 2D Cavity Fwd $(0,0)\to(11,11)$")
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")

    im2 = ax2.imshow(np.log10(np.maximum(g_bwd, 1e-8)), origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    fig.colorbar(im2, ax=ax2, label=r"$\log_{10}|U(x,y)|$")
    ax2.set_title(r"(b) 2D Cavity Bwd $(11,11)\to(0,0)$ (25.6 dB Iso)")
    ax2.set_xlabel("$x$")
    ax2.set_ylabel("$y$")

    # Panel (c): 2D vector odd elasticity
    d43b = e4["test_43b_2d_odd_elastic"]
    kos = ["0.5", "2.0", "5.0"]
    unp = [100.0 * d43b[f"Ko_{k}"]["odd_elastic_unpaired"]["n_unstable"] / 1000.0 for k in kos]
    prd = [100.0 * d43b[f"Ko_{k}"]["odd_elastic_paired_lyapunov"]["n_unstable"] / 1000.0 for k in kos]
    x = np.arange(len(kos))
    w = 0.35
    ax3.bar(x - w / 2, unp, width=w, color="#d62728", edgecolor="black", linewidth=0.6, label="Unpaired Odd Elasticity")
    ax3.bar(x + w / 2, prd, width=w, color="#2ca02c", edgecolor="black", linewidth=0.6, label="Theorem 1 Paired ($G=\\gamma^{-1}A_{\\mathrm{odd}}$)")
    for xi, u, p in zip(x, unp, prd):
        ax3.text(xi - w / 2, u + 1.5, f"{u:.0f}%", ha="center", va="bottom", fontsize=8)
        ax3.text(xi + w / 2, p + 1.5, f"{p:.0f}%", ha="center", va="bottom", fontsize=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"$K^o={k}$" for k in kos])
    ax3.set_ylim(0, 118)
    ax3.set_title("(c) 2D Vector Odd Solid ($8\\times 8$, 128 DoFs, 1k/case)")
    ax3.set_ylabel("Unstable Realizations [%]")
    ax3.legend(loc="center right", fontsize=8)
    ax3.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    _save_fig(fig, "fig4_2d_cavity_and_odd_elasticity")


def main() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"Generated 4 publication figures (PDF + PNG) in {FIG_DIR}")


if __name__ == "__main__":
    main()
