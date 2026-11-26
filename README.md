# Global Lyapunov Stabilization and Exact Unidirectional Isolation Bounds in Disordered Active Non-Reciprocal and Odd-Elastic Metamaterials

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24557341.svg)](https://doi.org/10.5281/zenodo.24557341)

**Author:** Mukhammad Sadiev  
**Affiliation:** Mechatronics and Robotics, Faculty of Oil and Gas Technologies, Tashkent Institute of Chemical Technology, Tashkent, Uzbekistan  
**Preprint (Zenodo):** https://doi.org/10.5281/zenodo.24557341

---

## Overview

Active non-reciprocal mechanical lattices and odd-elastic solids break Maxwell–Betti reciprocity to achieve unidirectional wave transport and topological skin localization, yet routinely suffer from explosive temporal instabilities, disorder sensitivity, and parasitic self-oscillations under naive amplitude limiting.

This repository contains the complete analytical manuscript (`REVTeX4-2`), exact `SymPy` symbolic proofs, GPU/CPU simulation scripts, and verification outputs showing that pairing any skew-symmetric gyroscopic velocity coupling $G = -G^T$ with proportional non-reciprocal stiffness $A = \gamma G$ on an arbitrary network

$$M\ddot{u} + (C+G)\dot{u} + (K_{\mathrm{sym}} + A)u = f^{\mathrm{ext}}(t) - h_{\mathrm{nl}}(\dot{u} + \gamma u)$$

guarantees global exponential and input-to-state stability (ISS) whenever $0 < \gamma \le \lambda_{\min}(M^{-1/2} C M^{-1/2})$, uniformly in system size $N$, boundary conditions, disorder, and coupling strength $\|G\|$.

---

## Verified Key Findings

- **Naive Nonlinear Bounding Failure (`exp01`):** Purely local saturation, energy-regulated gain reduction, and power-barrier gating eliminate linear blow-up (`0.0%`) in $N=40$ open chains, but leave sustained autonomous zero-drive limit cycles (`median RMS = 0.252–0.823` at $\varepsilon/k = 0.6$, $W = 0.30$) and strong out-of-band spurious spectra under disorder.
- **Theorem 1 — Graph-General Lyapunov & ISS Theorem (`SymPy` residual `0`):** Proportional pairing $A = \gamma G$ cancels every $G$-dependent term identically in the quadratic Lyapunov functional $V_2(u,\dot{u})$. Strictly site-local damping matching ($c_i^{\mathrm{eff}} = \max(c_i, (1+\delta)\gamma m_i)$) satisfies Theorem 1 using local parameters only.
- **Theorem 2 — Sharp Periodic-Ring Phase Boundary (`SymPy` + `20/20` Hopf check):** On uniform 1D rings, $\gamma \le c/m$ is both necessary and sufficient for $g$-independent stability, with exact closed-form Hopf threshold $|g| > g_{\mathrm{crit}}(q) = \frac{\sqrt{m}\,\Omega_0(q)}{2|\sin q|\sqrt{r(r-1)}}$ for $r = m\gamma/c > 1$.
- **Theorem 3 — Exact Disordered Isolation Law & $\operatorname{arsinh}$ Bound:** On-site mass, pinning, and damping disorder cancel identically in the forward-to-backward Green's function ratio (matching exact matrix FRF to `3.13e-13 dB` across `3,200` disordered $40$-site chains at $W=0.45$):
  - Pure gyroscopic coupling ($\gamma = 0$) yields identically zero isolation ($\mathcal{I}(\omega) \equiv 0\text{ dB}$).
  - Each bond is uniquely maximized at $g_{\mathrm{opt},i}(\omega) = k_i / \sqrt{\gamma^2 + \omega^2}$ with universal ceiling $\frac{20}{\ln 10}\operatorname{arsinh}(\gamma/\omega)\,\mathrm{dB}$ and first-order immunity to bond-stiffness disorder.
- **Minimal $N=3$ Counterexamples (`40,000` adversarial chains):** Naive heterogeneous ratios $\gamma_i = 0.95 c_i/m_i$ without damping matching fail in `58/5,000` to `2,915/5,000` cases (`bond_local_skew` and `site_local_G_Gamma`), whereas uniform exact-boundary and local damping-matched laws yield `0/40,000` unstable networks.
- **Large-Scale, Delay, Noise, and 2D Odd-Elastic Solids (`exp04`):**
  - `0/100,000` unstable disordered chains ($N \in \{10, 20, 40, 80\}$, OBC and PBC).
  - Sparse FRF scaling up to $N = 500$ reaches `705.81 dB` isolation (matching Theorem 3 to `2.27e-13 dB`).
  - Actuator loop time-delay margin: `0%` blow-up up to $\tau = 0.040\text{ s}$, `100%` blow-up for $\tau \ge 0.080\text{ s}$; sensor noise up to $\sigma = 2\times 10^{-2}$ yields `0%` blow-up (ISS).
  - 2D $12\times 12$ cavity routing achieves `25.62 dB` median isolation vs. `0.96 dB` (gyro-only).
  - Disordered 2D vector odd-elastic solids ($8\times 8$, $128$ DoFs): `1,000/1,000` unstable unpaired vs. `0/3,000` unstable when paired via Theorem 1 ($G = \gamma^{-1}A_{\mathrm{odd}}$).

---

## Quick Verification & Reproducibility

```bash
pip install -r requirements.txt

# Fast verification (~15 s): re-runs SymPy proofs, rebuilds paper figures, checks JSON metrics & LaTeX
python reproduce_all.py --verify-fast

# Full end-to-end GPU/CPU suite (cross-checked against SciPy DOP853)
python reproduce_all.py --full
```

---

## Repository Structure

```text
├── paper/
│   ├── main.tex                  # REVTeX4-2 manuscript
│   ├── refs.bib                  # BibTeX references (12 verified citations)
│   ├── make_paper_figures.py     # Publication figure generator (PDF + PNG)
│   ├── REFEREE_AUDIT.md          # Anticipated referee questions & responses
│   └── figures/                  # Generated vector PDF and PNG figures
├── proofs/
│   ├── phase3_symbolic_proofs.py # SymPy exact proofs + 40,000-network adversarial hunt
│   └── THEOREMS.md               # Formal theorem statements & proof notes
├── experiments/
│   ├── exp01_baseline_and_candidates.py
│   ├── exp02_phase2_1_zero_self_oscillation.py
│   ├── exp03_phase2_2_bandwidth_and_local_gamma.py
│   └── exp04_phase4_stress_and_2d.py
├── src/
│   ├── models.py                 # Phase 1 nonlinear NHSE models & RK4/DOP853 solvers
│   ├── models_phase2.py          # Gyroscopic-Lyapunov models, exact FRF & eigensolvers
│   └── metrics.py                # Isolation, THD, spurious spectral ratio, active power
├── docs/
│   ├── PRIOR_ART_AUDIT.md        # 13-paper comparison & primary-source check (arXiv:2507.23761)
│   └── SUBMISSION_AND_OUTREACH.md
├── results/                      # Verified JSON metrics and overview plots
├── reproduce_all.py
├── ROADMAP.md
└── requirements.txt
```

---

## Scope & Limitations

All results in this project are **analytical and computational**. Because dissipative matrices $C \succ 0$ attenuate forward waves exponentially over very long chains (e.g., $N = 500$), practical active isolation devices target moderate chain lengths ($N \lesssim 50$). Finite digital control latency requires $\tau < 0.04$ in normalized time units, and hardware validation on robotic active metamaterial platforms remains natural future work.

---

## Citation

```bibtex
@misc{sadiev2026lyapunov,
  author       = {Sadiev, Mukhammad},
  title        = {Global Lyapunov Stabilization and Exact Unidirectional Isolation Bounds in Disordered Active Non-Reciprocal and Odd-Elastic Metamaterials},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24557341},
  url          = {https://doi.org/10.5281/zenodo.24557341}
}
```
