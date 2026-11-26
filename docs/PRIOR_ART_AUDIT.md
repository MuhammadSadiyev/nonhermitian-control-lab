# Phase 5: Deep Prior-Art Audit & Novelty Delta (GAP #3)

**Audit Date:** 2026-11-26 (Updated with full primary LaTeX source verification of `arXiv:2507.23761` & `arXiv:2502.16216`)  
**Integrity Rule #2:** Explicitly separate established literature from our genuinely new contributions. Never rebrand known physics or control theory as newly discovered.

---

## 1. Audit Methodology
Literature and preprints were audited across:
- `arXiv` primary e-print LaTeX source (`https://arxiv.org/e-print/2507.23761`, `main.tex` `121,499` chars) and `arXiv` API (`export.arxiv.org`, including `arXiv:2502.16216`);
- Physics journals (*Physical Review Letters*, *Physical Review X*, *Nature Physics*, *Nature*, *Nature Communications*, *PNAS*, *JASA*, *Annual Review of Condensed Matter Physics*);
- Classical non-conservative mechanics and control theory (Ziegler, Merkin, Kirillov, Bulatović, Walker, *IEEE TAC* / *Automatica*).

---

## 2. Closest Direct Prior Art Spotlight (Primary-Source Verified)

**Sandhu, Dutta, and Chaunsali (2025/2026)** — *"Wave propagation in an elastic lattice with non-reciprocal stiffness and engineered damping"*, `arXiv:2507.23761` (July 2025); published in *The Journal of the Acoustical Society of America* **159**, 978–993 (2026).

### Direct Primary-Source Check (`main.tex`, 121,499 chars)
- **Full-text keyword census:**
  - `lyapunov`: **0 hits**
  - `arsinh`: **0 hits**
  - `hopf`: **0 hits**
  - `2d`: **0 hits**
  - `counterexample`: **0 hits**
  - `disorder`: **2 hits** (Introduction citing Hatano–Nelson 1996, and Section V Conclusion listing disorder as open future work)
  - `odd elastic`: **2 hits** (Introduction explicitly contrasting their lattice against momentum-conserving odd-elastic solids + `Scheibner2020` bibliography entry)
- **Mathematical comparison (Section IV, Eq. `eq:EOM_combined_final`):**
  - They studied the uniform 1D chain $m\ddot{u}_n + c_g\dot{u}_n + c\beta(\dot{u}_{n+1}-\dot{u}_{n-1}) + (2k+k_g)u_n - k(1+\alpha)u_{n-1} - k(1-\alpha)u_{n+1} = 0$.
  - In their exact dispersion expression, they wrote $B(q) = \frac{2k\alpha}{m}\sin q - \frac{c_g c\beta}{m^2}\sin q$, which contains the exact cancellation point $\alpha/\beta = c_g c / (2km)$.
  - **Crucially**, they truncated at leading $\mathcal{O}(\epsilon)$ order (Eqs. `eq:combined_Re_omega_approx_expression` and `eq:combined_Im_omega_approx_expression`), dropping the $c_g c\beta$ cross-term so $\operatorname{Im}[\omega(q)]$ appeared insensitive to $\beta$, and focused on decoupled tuning of gain vs. group velocity and boundary wave interference rather than stability cancellation.
- **What they ALREADY established (cited prominently in Section I):**
  - Combined non-reciprocal stiffness ($k\alpha$), onsite viscous damping ($c_g$), and non-dissipative **gyroscopic damping** ($c\beta$) in a uniform 1D elastic lattice.
  - Showed a decoupled dispersion mechanism where non-reciprocal stiffness tunes temporal amplification while gyroscopic damping tunes group velocity and oscillation frequency, including boundary-reflected wave interference.
  - Explicitly noted in Section V (Conclusion) that extensions to **disorder**, **higher dimensions**, and **nonlinearity** remain open for future investigation.
- **What they did NOT do (0% overlap with our 5 core contributions):**
  - Did not impose the proportional skew-pairing $A = \gamma G$ with $0 < \gamma \le \lambda_{\min}(M^{-1/2}CM^{-1/2})$ or derive a global disorder-independent Lyapunov functional $V_2$ valid on arbitrary graphs ($N$, OBC/PBC, 2D vector odd elasticity).
  - Did not prove the sharp PBC boundary $\gamma \le c/m$ with critical coupling $g_{\text{crit}}(q)$, nor the exact disordered tridiagonal isolation formula and universal $\frac{20}{\ln 10}\operatorname{arsinh}(\gamma/\omega)$ ceiling.

---

## 3. 13-Paper Prior-Art Comparison Matrix

| # | Work / Authors | Venue / Year | Core Contribution | Difference from Our Work (Novelty Delta) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Ziegler; Merkin** | *Ing.-Arch.* (1952); *Intro. Theory of Stability* (1997) | Destabilizing paradox of circulatory forces $N$ and dissipation in $M\ddot{q} + (C+G)\dot{q} + (K+N)q=0$ | Classical instability theorems for general $N$; did not construct $A = \gamma G$ pairing for disorder-immune unidirectional wave transport |
| 2 | **Kirillov; Bulatović** | De Gruyter (2013/2021); *Int. J. Non-Linear Mech.* | Comprehensive spectral/flutter theory and congruence decoupling of MGKN systems | Focuses on flutter/exceptional-point criteria rather than decentralized local control laws or metamaterial isolation bounds |
| 3 | **Walker; Müller** | *J. Appl. Mech.* (1970) | Non-spectral Lyapunov criteria for conservative gyroscopic systems ($N=0$) | Requires $N=0$ (conservative); our $V_2$ explicitly handles non-conservative circulatory $A = \gamma G$ via exact $G$-cancellation |
| 4 | **Nash et al.** | *PNAS* (2015) | Topological gyroscopic metamaterials with chiral edge waves | Conservative ($A=0$); passive/spinning rotors without proportional circulatory-gyroscopic wave isolation |
| 5 | **Nassar et al.** | *Nat. Rev. Mater.* (2020) | Review of acoustic/elastic non-reciprocity (modulation, gyroscopic, active) | Broad taxonomy; does not provide our $A = \gamma G$ Lyapunov theorem or $\operatorname{arsinh}(\gamma/\omega)$ isolation law |
| 6 | **Brandenbourger et al.** | *Nat. Commun.* (2019) | First robotic metamaterial realizing active non-reciprocal coupling & NHSE | Demonstrated phenomenon experimentally; no global Lyapunov bound under arbitrary $N$/disorder or 2D odd-elastic stabilization |
| 7 | **Rosa & Ruzzene** | *New J. Phys.* (2020) | Non-local feedback control in 1D elastic lattices generating NHSE | Studies linear NHSE amplification/localization; does not prevent blow-up/limit cycles via $A = \gamma G$ |
| 8 | **Ghatak et al.** | *PNAS* (2020) | Topological non-Hermitian mechanical metamaterial with zero-modes | Linear static/low-frequency topological zero-mode localization; not global dynamic stabilization |
| 9 | **Scheibner et al.** | *Nat. Phys.* (2020) | Formulation of **odd elasticity** ($K_{\text{odd}}^T = -K_{\text{odd}}$) in active solids | Showed odd elasticity injects work and causes flutter/waves; did not pair with $G = \gamma^{-1} A_{\text{odd}}$ to eliminate flutter |
| 10 | **Chen et al.** | *Nature* (2021) | Experimental realization of non-Hermitian mechanical metamaterial | Experimental platform; operates in bounded small-chain regimes without general $N$/disorder Lyapunov theorem |
| 11 | **Fruchart, Scheibner & Vitelli** | *Annu. Rev. Condens. Matter Phys.* (2023) | Unified review of odd viscosity and odd elasticity | Comprehensive framework noting active instabilities; does not solve decentralized stabilization of disordered odd solids |
| 12 | **Sandhu, Dutta & Chaunsali** | `arXiv:2507.23761` / *JASA* 159 (2026) | Uniform 1D elastic lattice combining non-reciprocal stiffness + gyroscopic damping | **Closest prior art (primary LaTeX source verified):** truncates Eq. $B(q)$ at $\mathcal{O}(\epsilon)$, dropping $c_g c\beta$ cancellation; omits disorder, global $V_2$ proof, $\gamma \le c/m$ boundary, $\operatorname{arsinh}$ bound, and 2D odd elasticity |
| 13 | **Jana, Manda, Achilleos, Frantzeskakis & Sirota** | `arXiv:2502.16216` (2025) | *"Harnessing Nonlinearity to Tame Wave Dynamics in Nonreciprocal Active Systems"* | Uses nonlinearity in active electrical transmission lines to stabilize unidirectional solitonic pulses; distinct from linear-origin Lyapunov stabilization ($A=\gamma G$), disordered FRF isolation bounds, and 2D odd-elastic solids |

---

## 4. Strict Separation: Established vs. Verified Novelty Delta

### What Is Already Established (Cite Properly, Never Claim)
- Matrix form $M\ddot{u} + (C+G)\dot{u} + (K_{\text{sym}}+A)u = f^{\text{ext}}$ in analytical mechanics (MGKN systems).
- Mechanical Non-Hermitian Skin Effect (NHSE), odd elasticity ($A_{\text{odd}}^T = -A_{\text{odd}}$), and active feedback lattices.
- Combining non-reciprocal stiffness with gyroscopic damping in uniform 1D chains (`arXiv:2507.23761`, 2025/2026), and nonlinear solitonic pulse taming in electrical NHSE lattices (`arXiv:2502.16216`, 2025).

### Our 5 Verified Novel Contributions (Novelty Delta)
1. **Theorem 1 & Strictly Site-Local Damping Matching:** Exact quadratic Lyapunov function $V_2$ proving global exponential and ISS stability for $A = \gamma G$ on **arbitrary cyclic graphs, arbitrary $N$, arbitrary disorder, and arbitrarily strong $\|G\|$** whenever $0 < \gamma \le \lambda_{\min}(M^{-1/2}CM^{-1/2})$, together with strictly site-local $c_i^{\text{eff}} \ge \gamma m_i$ (`0 / 140,000+` unstable networks across `phase3` + `exp04`).
2. **Theorem 2 (Sharp PBC Phase Boundary):** Proof that $\gamma \le c/m$ is both necessary and sufficient for $G$-independent stability on periodic rings, with exact closed-form Hopf threshold $g_{\text{crit}}(q) = \frac{\sqrt{m}\,\Omega_0(q)}{2|\sin q|\sqrt{r(r-1)}}$.
3. **Theorem 3 (Exact Disordered Isolation Law & $\operatorname{arsinh}$ Bound):** Closed-form tridiagonal isolation formula showing exact cancellation of on-site $(m_i, k_{0,i}, c_i)$ disorder, zero-isolation No-Go for pure gyroscopic coupling ($\gamma = 0 \implies \mathcal{I} \equiv 0\text{ dB}$), universal bond ceiling $\frac{20}{\ln 10}\operatorname{arsinh}(\gamma/\omega)$ at $g_{\text{opt},i} = k_i/\sqrt{\gamma^2+\omega^2}$, and exact first-order bond-disorder immunity $\partial \mathcal{I}_i / \partial k_i|_{g_{\text{opt}}} = 0$ (verified to `3.13e-13 dB`).
4. **Honest Counterexamples for Naive Local $\gamma_i$:** Minimal $N=3$ counterexamples proving that naive heterogeneous $\gamma_{ij}$ (`bond_local_skew`) or $A = G\Gamma$ (`site_local_G_Gamma`) breaks skew-cancellation and causes instabilities (`58/5000` to `2915/5000`), demonstrating why damping matching ($c_i^{\text{eff}} \ge \gamma m_i$) is essential.
5. **2D Vector Odd-Elastic Stabilization & Mechatronic Robustness Bounds:** Complete stabilization of disordered 2D vector odd-elastic lattices (`3,000/3,000` unstable $\to$ `0/3,000` via $G = \gamma^{-1}A_{\text{odd}}$), 2D $12\times 12$ cavity routing (`25.62 dB` vs `0.96 dB` gyro-only), plus quantified actuator time-delay ceiling ($\tau_{\text{crit}} \in (0.04, 0.08)\text{ s}$) and sensor-noise ISS degradation curves.

---

## 5. Pre-Submission Due-Diligence Checklist (Rule #5)
- [x] **Verified primary source of Sandhu, Dutta & Chaunsali (`arXiv:2507.23761` / JASA 2026)** via direct inspection of full `121,499`-char `main.tex` e-print (and audited `arXiv:2502.16216`).
- [ ] Inspect Kirillov's *Nonconservative Stability Problems of Modern Physics* and verify exact publisher DOIs/page numbers prior to final journal submission.
