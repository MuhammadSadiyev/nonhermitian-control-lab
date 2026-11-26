# Decentralized Nonlinear Control of Disordered Non-Hermitian Mechanical Metamaterials (GAP #3)

## Research Objective
Investigate strictly **decentralized** (local-information-only) nonlinear feedback control laws for active non-Hermitian mechanical lattices exhibiting the Non-Hermitian Skin Effect (NHSE) / odd-elastic-like non-reciprocal coupling. Specifically:
1. Eliminate explosive temporal instabilities across arbitrary chain lengths $N$, boundary conditions (`OBC` and `PBC`), and strong non-reciprocity ($\varepsilon > k$).
2. Preserve unidirectional wave transmission and isolation under strong structural disorder ($W \in [0, 0.45]$).
3. Quantify fundamental trade-offs between **Isolation (dB)**, **Global Boundedness**, **Total Harmonic Distortion (THD)**, **Autonomous Self-Oscillation**, and **Active Power Consumption**.

## 5 Scientific Integrity Rules
1. **No fake hype / no hiding failures:** Report negative results, trade-offs, and solver issues transparently.
2. **Mandatory Prior-Art Audit:** Separate established literature from genuinely new contributions.
3. **Clear attribution:** Never claim existing phenomena as newly discovered.
4. **Independent Verification:** Cross-check GPU RK4 against CPU SciPy `DOP853` (`rtol=1e-9, atol=1e-11`) before trusting any simulation.
5. **Explicit Limitations:** Clearly state simulation assumptions, parameter choices, and experimental validation requirements.

## Governing Equations
For a 1D chain of $N$ oscillators ($i = 0, \dots, N-1$) with masses $m_i$, damping $c_i$, on-site stiffness $k_{0,i}$, bond stiffness $k_i$ connecting $i$ and $i+1$, and active non-reciprocal coupling $\varepsilon_i$:

$$m_i \ddot{u}_i = F_i^{\text{pass}} + F_i^{\text{act}} - g_i^{\text{nl}} + F_i^{\text{ext}}(t)$$

where:
- **Passive backbone force:**
  $$F_i^{\text{pass}} = -k_{0,i} u_i + k_i (u_{i+1} - u_i) + k_{i-1} (u_{i-1} - u_i) - c_i \dot{u}_i$$
- **Linear non-reciprocal active force (amplifying $0 \to N-1$):**
  $$F_i^{\text{act,lin}} = -\varepsilon_i (u_{i+1} - u_i) + \varepsilon_{i-1} (u_{i-1} - u_i)$$
- **Strictly local cell energy:**
  $$E_i^{\text{loc}} = \frac{1}{2} m_i \dot{u}_i^2 + \frac{1}{2} k_{0,i} u_i^2 + \frac{1}{4} k_{i-1}(u_i - u_{i-1})^2 + \frac{1}{4} k_i(u_{i+1} - u_i)^2$$

### Benchmark Models (All Decentralized)
1. `linear_nhse`: $F_i^{\text{act}} = F_i^{\text{act,lin}}$, $g_i^{\text{nl}} = 0$.
2. `saturated_nhse`: $F_i^{\text{act}} = F_{\max} \tanh(F_i^{\text{act,lin}} / F_{\max})$, $g_i^{\text{nl}} = 0$.
3. `energy_regulated_nhse` (Candidate A):
   $$F_i^{\text{act}} = \frac{F_i^{\text{act,lin}}}{1 + \alpha E_i^{\text{loc}}}, \quad g_i^{\text{nl}} = \gamma \dot{u}_i^3 + \beta E_i^{\text{loc}} \dot{u}_i$$
4. `power_barrier_nhse` (Candidate B):
   $$\sigma(E_i^{\text{loc}}) = \frac{1}{2}\left(1 - \tanh\!\left(\frac{E_i^{\text{loc}} - E_{\text{ref}}}{w_E}\right)\right)$$
   $$F_i^{\text{act}} = \sigma(E_i^{\text{loc}}) F_i^{\text{act,lin}}, \quad g_i^{\text{nl}} = \gamma_{\text{bar}} \, \text{softplus}\!\left(\frac{E_i^{\text{loc}} - E_{\text{ref}}}{w_E}\right) \dot{u}_i$$
