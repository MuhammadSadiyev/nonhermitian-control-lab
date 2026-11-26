# Adversarial Referee Audit (Phase 6)

Simulating a strict *Physical Review E / Physical Review Letters* referee to stress-test every claim, number, and limitation before arXiv/journal submission.

---

### Critique 1: "At $N=500$ your forward transmission drops to `1.30e-13`, so isn't your device uselessly attenuating signals at large $N$?"
- **Assessment:** **Valid criticism if misrepresented.** We must NOT claim lossless infinite-range transport.
- **Quantitative Response & Manuscript Fix:** Because $C \succ 0$ is genuinely dissipative ($\dot{V}_2 < 0$), forward waves attenuate exponentially over very long chains ($N \gg 50$). In the practical regime **$N \in [10, 40]$**, however, our paired control achieves `13–58x` **higher** forward amplitude than the passive chain (`fwd = 7.35e-3` to `1.32e-2` vs `2.60e-4` to `1.03e-3` at $g=1.0, \omega=1.00$; `1.10e-2` vs `1.88e-4` at $g=4.0, \omega=0.85, W=0.45$) while delivering `21–68 dB` isolation and `0.0%` THD. Section VI explicitly states the attenuation length trade-off and practical length scale ($N \lesssim 50$).

### Critique 2: "How does $A = \gamma G$ differ from Sandhu, Dutta & Chaunsali (JASA 2026 / arXiv:2507.23761) and classical MGKN stability theory?"
- **Assessment:** **Critical novelty boundary.**
- **Quantitative Response & Manuscript Fix:** Sandhu et al. (2026) analyzed uniform 1D lattices combining non-reciprocal stiffness with gyroscopic damping for decoupled dispersion tuning, and explicitly left **disorder** and nonlinearity open. Classical MGKN literature (Ziegler, Merkin, Kirillov, Walker) establishes instability paradoxes and conservative Lyapunov criteria ($N=0$), whereas our **Theorem 1** constructs the exact non-conservative $V_2$ cross-term canceling arbitrary $G = -G^T$ on arbitrary disordered cyclic graphs, **Theorem 2** proves $\gamma \le c/m$ sharpness on PBC rings, **Theorem 3** derives the exact disordered isolation law and $\operatorname{arsinh}(\gamma/\omega)$ ceiling, and **Section IV** provides $N=3$ counterexamples proving naive local $\gamma_i$ fails without damping matching. Before final submission, full PDF inspection of Sandhu et al. (2026) is still marked as a pre-submission checklist item.

### Critique 3: "How can an active robotic cell physically implement gyroscopic velocity coupling $-g_i \dot{u}_{i+1}$ without destabilizing under finite digital loop latency $\tau$?"
- **Assessment:** **Essential mechatronic reality check.**
- **Quantitative Response & Manuscript Fix:** In active robotic metamaterials (e.g., Brandenbourger et al. 2019), each cell's microcontroller reads neighbor encoders/velocities $(u_{i\pm 1}, \dot{u}_{i\pm 1})$ and commands actuator force $-g_i(\dot{u}_{i+1} + \gamma u_{i+1}) + g_{i-1}(\dot{u}_{i-1} + \gamma u_{i-1})$. **Test 4.2A** directly quantifies the hardware latency limit: `0%` blow-up up to $\tau = 0.040\text{ s}$ (with $\delta=0.40$ margin maintaining `29.08 dB` isolation), and `100%` blow-up at $\tau \ge 0.080\text{ s}$ due to phase lag at high lattice frequencies ($\omega_{\max}\tau \sim O(1)$). Thus hardware requires control bandwidth $\tau \ll 0.04$ (in normalized stiffness-to-mass units).

### Critique 4: "In Test 4.3A (`2D_linear_unpaired`) had 0/50 unstable and 165.9 dB isolation! Why do we need your paired law in 2D?"
- **Assessment:** **Important honesty check — do not cherry-pick!**
- **Quantitative Response & Manuscript Fix:** At small size ($12\times 12$) and moderate coupling ($\varepsilon = 0.40 < k=1.0$) on OBC, the linear unpaired 2D lattice sits below its flutter threshold—yet already exhibits an enormous `fwd = 27.68` (553x drive amplitude!) skin-amplification spike near instability. More dramatically, in a true **2D vector odd-elastic solid** ($8\times 8$, 128 DoFs, Test 4.3B), the unpaired system (`odd_elastic_unpaired`) is **100% unstable (`3,000 / 3,000` disordered lattices blow up!)**, whereas our Theorem 1 pairing ($G = \gamma^{-1} A_{\text{odd}}$) stabilizes **`3,000 / 3,000` (`0` unstable)** across $K^o \in \{0.5, 2.0, 5.0\}$. Both facts are reported transparently in Section V and Table II.

### Critique 5: "Does your controller waste more actuator power than pure gyroscopic or naive nonlinear schemes?"
- **Assessment:** **Fair efficiency question.**
- **Quantitative Response & Manuscript Fix:** In `exp03`, at $g=1.0, \omega=0.65, W=0.45$, `gyro_lyapunov_exact` consumes `5.65e-5` mean active power per cell—**27% less** than `gyro_only` (`7.77e-5`) while achieving `46.64 dB` isolation vs `-0.00 dB`! At $g=4.0, \omega=0.85, W=0.45$, it uses `3.87e-5` vs `4.83e-5` for `gyro_only`.

### Critique 6: "Theorem 1 is linear—what happens if nonlinearities (e.g., actuator saturation or cubic damping) are present?"
- **Assessment:** **Valid scope check.**
- **Quantitative Response & Manuscript Fix:** Theorem 1 explicitly proves that ANY local monotone nonlinear damping $h_i(\dot{u}_i + \gamma u_i)$ with $s\,h_i(s) \ge 0$ preserves $\dot{V}_2 \le 0$. Furthermore, `exp02` tested `gyro_nl_hybrid` numerically and confirmed `0%` blow-up, `0` self-oscillation (`med_RMS = 1.74e-6` after `0.5` kick), and `41.9–56.1 dB` isolation. Conversely, naive saturation/energy-gating without $A=\gamma G$ (`exp01`) caused persistent limit cycles (`0.11–1.01` zero-drive RMS).

### Critique 7: "Notice `pdflatex` is not installed locally—was `main.tex` actually compiled to PDF?"
- **Assessment:** **Strict Rule #5 honesty check.**
- **Response:** No `pdflatex` / `xelatex` / `tectonic` binary is present on this Windows machine. Therefore `reproduce_all.py --verify-fast` validates all `\cite{}` keys against `refs.bib`, verifies all `\includegraphics` paths exist, and checks LaTeX brace/environment balance programmatically, while explicitly reporting that final PDF compilation requires Overleaf or a TeX Live/MiKTeX installation.
