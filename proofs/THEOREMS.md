# Phase 3 Mathematical Theorems and Verification Summary (GAP #3)

All theorems below apply to general active non-reciprocal mechanical networks:
$$M \ddot{u} + (C + G)\dot{u} + (K_{\text{sym}} + A)u = f^{\text{ext}}(t) - h_{\text{nl}}(\dot{u} + \gamma u)$$
where $M = M^T \succ 0$, $K_{\text{sym}} = K_{\text{sym}}^T \succ 0$, $C = C^T \succ 0$, $G = -G^T$ is an arbitrary skew-symmetric gyroscopic matrix on **any** graph topology (1D OBC/PBC, 2D/3D, or cyclic networks), and $A$ is the non-reciprocal position coupling.

---

## Theorem 1 — Global Exponential & ISS Stability on Arbitrary Non-Reciprocal Networks

**Statement.** Let $A = \gamma G$ with a uniform scalar constant $\gamma > 0$ satisfying
$$0 < \gamma \le \lambda_{\min}\!\left(M^{-1/2} C M^{-1/2}\right)$$
(for diagonal $M = \operatorname{diag}(m_i)$ and $C = \operatorname{diag}(c_i)$, equivalently $c_i \ge \gamma m_i$ at every site $i$). Consider the quadratic Lyapunov function
$$V_2(u, \dot{u}) = \frac{1}{2}\dot{u}^T M \dot{u} + \gamma u^T M \dot{u} + \frac{1}{2} u^T (K_{\text{sym}} + \gamma C) u.$$
1. **Positive Definiteness:** $V_2$ admits the exact sum-of-squares decomposition
   $$V_2(u, \dot{u}) = \frac{1}{2}(\dot{u} + \gamma u)^T M (\dot{u} + \gamma u) + \frac{1}{2} u^T \left(K_{\text{sym}} + \gamma(C - \gamma M)\right) u > 0 \quad \forall (u, \dot{u}) \neq (0, 0).$$
2. **Exact Energy-Rate Identity ($G$-cancellation):** Along trajectories with any local monotone nonlinear damping $h_{\text{nl}}(z)$ satisfying $z^T h_{\text{nl}}(z) \ge 0$,
   $$\dot{V}_2 = -\dot{u}^T (C - \gamma M)\dot{u} - \gamma u^T K_{\text{sym}} u - (\dot{u} + \gamma u)^T h_{\text{nl}}(\dot{u} + \gamma u) + (\dot{u} + \gamma u)^T f^{\text{ext}}(t).$$
   Every $G$-dependent term cancels identically because $(\dot{u}+\gamma u)^T G (\dot{u}+\gamma u) = 0$.
3. **Global Stability:**
   - For $0 < \gamma < \lambda_{\min}(M^{-1/2} C M^{-1/2})$, the zero equilibrium ($f^{\text{ext}} \equiv 0$) is **globally exponentially stable** and the forced system is **Input-to-State Stable (ISS)** uniformly in $N$, boundary conditions, and arbitrarily large $\|G\|$.
   - Even at the exact boundary $\gamma = \lambda_{\min}(M^{-1/2} C M^{-1/2})$ (where $C - \gamma M \succeq 0$ may be singular), $V_2 > 0$ and $\dot{V}_2 \le -\gamma u^T K_{\text{sym}} u \le 0$ guarantee global asymptotic stability by LaSalle's Invariance Principle (if $u(t) \equiv 0$, then $\dot{u}(t) \equiv 0$).

**Corollary (Strictly Site-Local Damping Matching).** If each site $i$ enforces local damping $c_i^{\text{eff}} \ge \gamma m_i$ (e.g., $c_i^{\text{eff}} = \max(c_i, (1 + \delta)\gamma m_i)$), the entire network obeys Theorem 1 with a fixed design constant $\gamma$ using **100% site-local parameters** and zero global communication.

**Verification:** `SymPy` symbolic verification (`proofs/phase3_symbolic_proofs.py`, Proof 3.1) confirmed exact `0` residuals for both the SoS decomposition and $\dot{V}_2$ identity on general all-to-all cyclic graphs ($N=3, N=4$). Adversarial GPU testing (Hunt 3.4) across **40,000** extreme heterogeneous networks ($m_i \in [0.05, 20]$, $k_i \in [0.05, 20]$, $g_i \in [0.5, 100]$, OBC & PBC) yielded **0 / 40,000** unstable networks for `uniform_exact_boundary`, `uniform_interior_999`, and `local_damping_matched`.

---

## Theorem 2 — Sharpness of the Stability Boundary on Periodic Chains

**Statement.** Consider a uniform 1D PBC ring ($m_i = m, c_i = c, k_{0,i} = k_0, k_i = k, g_i = g$) with Bloch wavenumber $q$ and passive stiffness dispersion $\Omega_0^2(q) = k_0 + 2k(1 - \cos q) > 0$. Under $A = \gamma G$:
1. At the exact boundary $\gamma = c/m$, the characteristic polynomial factors as
   $$\left(\omega + i\frac{c}{m}\right)\left(\omega - 2\frac{g}{m}\sin q\right) - \frac{\Omega_0^2(q)}{m} = 0,$$
   and $\operatorname{Im}(\omega) < 0$ for all $g \in \mathbb{R}$ and all $q$ (with $\sin q \neq 0$ modes strictly damped).
2. Whenever $\gamma > c/m$ ($r := \frac{m\gamma}{c} > 1$), for every mode with $\sin q \neq 0$, a Hopf instability ($\operatorname{Im}(\omega) > 0$) occurs **if and only if**
   $$|g| > g_{\text{crit}}(q) = \frac{\sqrt{m}\,\Omega_0(q)}{2|\sin q|\sqrt{r(r-1)}}.$$
Hence $\gamma \le c/m$ is **both sufficient and necessary** for coupling-independent ($G$-independent) global stability.

**Verification:** `SymPy` Proof 3.2 confirmed exact symbolic factorization and the $g_{\text{crit}}^2(q)$ formula; 20 random parameter checks yielded `20/20` stable at $0.99 g_{\text{crit}}$ and `20/20` unstable at $1.01 g_{\text{crit}}$.

---

## Theorem 3 — Exact Tridiagonal Isolation Law & Universal $\operatorname{arsinh}$ Bound

**Statement.** For **any** disordered 1D tridiagonal OBC chain ($N$ sites, arbitrary $m_i, c_i, k_{0,i}, k_i > 0, g_i$) with $A = \gamma G$ and harmonic drive at $\omega > 0$:
1. **Exact Closed-Form Isolation:** On-site $m_i, k_{0,i}, c_i$ and $\det Z(\omega)$ cancel identically in the forward-to-backward Green's function ratio, yielding
   $$\mathcal{I}(\omega) := 20\log_{10}\!\left|\frac{Z^{-1}_{N-1,0}(\omega)}{Z^{-1}_{0,N-1}(\omega)}\right| = \sum_{i=0}^{N-2} 10\log_{10}\!\left(\frac{(k_i + \gamma g_i)^2 + (\omega g_i)^2}{(k_i - \gamma g_i)^2 + (\omega g_i)^2}\right).$$
   In particular, pure gyroscopic coupling ($\gamma = 0$) gives $\mathcal{I}(\omega) \equiv 0\text{ dB}$ identically for all disordered chains.
2. **Universal Single-Bond Ceiling & Optimal Coupling:** For each bond $i$, $\mathcal{I}_i(\omega)$ is uniquely maximized at
   $$g_{\text{opt}, i}(\omega) = \frac{k_i}{\sqrt{\gamma^2 + \omega^2}}, \qquad \max_{g_i > 0}\mathcal{I}_i(\omega) = \frac{20}{\ln 10}\operatorname{arsinh}\!\left(\frac{\gamma}{\omega}\right)\text{ dB}.$$
3. **First-Order Disorder Immunity:** At $g_i = g_{\text{opt}, i}(\omega)$, $\left.\frac{\partial \mathcal{I}_i}{\partial k_i}\right|_{g_{\text{opt},i}} = 0$, so small bond-stiffness disorder causes zero first-order isolation loss.

**Verification:** `SymPy` Proof 3.3 verified the cofactor ratio identity, $\partial R/\partial g = 0$, $\partial R/\partial k = 0$, and the $\exp(\operatorname{arsinh}(\gamma/\omega))$ identity with `0` symbolic residual. `exp03` Check 2.2.1 confirmed `max |FRF - Theory| = 3.126e-13 dB` across 3,200 disordered 40-site chains.

---

## Negative Result (Honest Counterexamples for Naive Heterogeneous $\gamma_i$)

Do naive site- or bond-heterogeneous choices of $\gamma$ preserve unconditional stability? **No.** In Adversarial Hunt 3.4 (40,000 extreme networks, $m_i \in [0.05, 20], k_i \in [0.05, 20], c_i \in [0.02, 2], g_i \in [0.5, 100]$):
- `bond_local_skew` ($A_{ij} = 0.95\min(c_i/m_i, c_j/m_j)\,g_{ij}$): unstable in `58/5000` (`OBC N=3`, $\max\text{Re}=+0.367$) up to `891/5000` (`PBC N=20`) and `worst Re = +15.70` (`PBC N=4`).
- `site_local_G_Gamma` ($A = G\operatorname{diag}(0.95 c_i/m_i)$): unstable in `676/5000` (`OBC N=3`, $\max\text{Re}=+3.25$) up to `2915/5000` (`OBC N=20`, $\max\text{Re}=+3.51$).

**Why:** Non-uniform $\gamma_i$ breaks the skew-symmetry alignment $A = \gamma G$, preventing $(\dot{u} + \gamma u)^T G (\dot{u} + \gamma u) = 0$ cancellation in $\dot{V}_2$. Thus, preserving a uniform $\gamma$ via either a conservative design bound ($\gamma \le \min_i c_i/m_i$) or **site-local damping matching** ($c_i^{\text{eff}} \ge \gamma m_i$) is essential for guaranteed global stability.
