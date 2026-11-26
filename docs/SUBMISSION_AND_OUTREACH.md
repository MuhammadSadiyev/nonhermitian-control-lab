# Phase 7: Nuqta B — Submission & Experimental Outreach Guide

> **Holat (Scope note):** Ushbu loyiha 100% **hisoblash va simvolik nazariya (computational & symbolic theory)** asosida bajarilgan. Mahalliy kompyuterda `pdflatex`/`tectonic` o‘rnatilmaganligi sababli yakuniy PDF kompilyatsiyasi Overleaf yoki tashqi TeX Live muhitida amalga oshiriladi, hamda tashqi laboratoriyalar bilan aloqa muallifning o‘z tomonidan yuboriladi.

---

## 5-Qadamli Nuqta B Tekshiruv Ro‘yxati (Checklist)

1. **Overleaf-da PDF kompilyatsiya qilish:**
   - Yangilangan `paper/overleaf_arxiv_bundle.zip` faylini [Overleaf](https://www.overleaf.com/) ga **Upload Project** orqali yuklang (`main.tex` da `Mukhammad Sadiev` va `Tashkent Institute of Chemical Technology` allaqachon kiritilgan, shuningdek maket va backtick/underscore to‘qnashuvlari tuzatilgan).
   - `pdfLaTeX` + `BibTeX` bilan kompilyatsiya qiling; barcha 12 ta iqtibos va 4 ta vektor PDF rasm xatosiz va ustma-ust tushmasdan chiqqanini ko‘zdan kechiring.
2. **Eng yaqin oldingi ish (`arXiv:2507.23761`) bilan birlamchi manba solishtiruvi — BAJARILDI:**
   - Sandhu, Dutta & Chaunsali (*JASA* 159, 978–993, 2026 / `arXiv:2507.23761`) maqolasining to‘liq `121,499` belgili LaTeX manbasi (`main.tex`) hamda `arXiv:2502.16216` bevosita tekshirildi (`docs/PRIOR_ART_AUDIT.md` ga qarang): `lyapunov`, `arsinh`, `hopf`, `2d`, `counterexample` atamalari `0` marta uchraydi; ularning IV-bo‘limidagi $B(q)=\frac{2k\alpha}{m}\sin q - \frac{c_g c\beta}{m^2}\sin q$ ifodasi $\mathcal{O}(\epsilon)$ da kesilgani sababli $A=\gamma G$ barqarorlik bekor qilinishi o‘rganilmagani tasdiqlandi.
3. **Kod bazasi va takrorlanuvchanlikni tekshirish:**
   - GitHub omborini toza holatda push qiling (`.gitignore` `.venv/`, vaqtinchalik LaTeX fayllari va `.zip` arxivini chiqarib tashlaydi).
   - Yakuniy tasdiq uchun `reproduce_all.py --verify-fast` (yoki to‘liq qayta hisoblash uchun `--full`) bajarilganini va `requirements.txt` mavjudligini tekshiring.
4. **arXiv / Jurnalga topshirish (Preprint):**
   - Overleaf’dan **Submit → arXiv** uchun tayyor manba to‘plamini yuklab oling va `cond-mat.soft` (birlamchi) yoki `physics.class-ph` / `nlin.CD` toifasiga joylashtiring (universitet ilmiy rahbari yoki arXiv endorsement talab qilinishi mumkin).
   - Jurnal variantlari sifatida *Physical Review Applied*, *Physical Review E* yoki *JASA* ko‘rib chiqilishi mumkin (ilmiy rahbar maslahati bilan).
5. **Eksperimental hamkorlik xatlarini yuborish:**
   - Quyidagi 3 ta halol, mubolag‘asiz (zero-hype) xat shablonidan foydalaning. Faqat simulyatsiya va analitik natijalarni yozing; tasdiqlanmagan tajriba natijasini da’vo qilmang.

---

## Xat Shablonlari (Zero-Hype Outreach Templates)

### 1-Shablon: Universitet ilmiy rahbari uchun (O‘zbek tilida)

**Mavzu:** Non-Hermitian mexanik metamateriallarni giroskopik-dempferlash orqali barqarorlashtirish bo‘yicha ilmiy-tadqiqot qo‘lyozmasi (1-kurs, Mexatronika va Robototexnika)

Assalomu alaykum, hurmatli [Ilmiy rahbar ismi / unvoni]!

Men Toshkent kimyo-texnologiya instituti, Neft va gaz texnologiyalari fakulteti, Mexatronika va robototexnika yo‘nalishi 1-bosqich talabasi Mukhammad Sadievman. Aktiv non-Hermitian (nosimmetrik bog‘lanishli) mexanik metamateriallardagi o‘z-o‘zidan tebranish (self-oscillation) va chegara beqarorligini nazorat qilish mavzusida hisoblash va simvolik tahlil (SymPy + Python/PyTorch) loyihasini bajardim.

Qisqacha natijalarimiz:
- Chegara (OBC/PBC) sharoitida chiziqsiz amplituda-cheklovchi boshqaruv qonunlari blow-up ni to‘xtatsa-da, tashqi signalsiz ham o‘z-o‘zidan limit siklga kirishini (`zero-drive RMS = 0.11–1.01`) modellashtirdik.
- Bir tekis giroskopik bog‘lanish va lokal moslashtirilgan dempferlash kombinatsiyasi orqali 100,000 ta tasodifiy tartibsiz zanjirda (`N=10..80`) beqarorliksiz barqarorlikni hamda `3 ta` analitik teoremani (SymPy qoldig‘i `0`) tekshirdik; shuningdek mahalliy `bond-local` va `site-local` sxemalardagi minimal `N=3` aks-misollarni topdik.
- Mexatronik realizatsiya cheklovlari sifatida aktuator kechikishi (`tau <= 0.040 s` xavfsiz chegara, `tau >= 0.080 s` da 100% beqarorlik) va 2D `12x12` rezonatorda energiya yo‘naltirish (`25.62 dB` vs faqat giroskopik `0.96 dB`) baholandi.

Bu ish **to‘liq nazariy va simulyatsion** bosqichda; mexatronik stendda tekshirish yoki maqolani ilmiy tahrirdan o‘tkazish bo‘yicha sizning fikringiz va rahbarligingizni olishdan mamnun bo‘lardim. Ilovada qo‘lyozma PDF (Overleaf’dan) va kod havolasini yuboryapman.

Hurmat bilan,  
Mukhammad Sadiev  
Toshkent kimyo-texnologiya instituti  
[Telefon / Email / GitHub havolasi]

---

### 2-Shablon: Prof. Rajesh Chaunsali uchun (`arXiv:2507.23761` muallifi, Ingliz tilida)

**Subject:** Computational & symbolic follow-up on stabilizing active non-Hermitian lattices (inspired by JASA 2026 / arXiv:2507.23761)

Dear Prof. Chaunsali,

I am a first-year undergraduate student in Mechatronics and Robotics at Tashkent Institute of Chemical Technology (Uzbekistan). While studying your work with Harshit Kumar Sandhu and Saurav Dutta on wave propagation in elastic lattices with non-reciprocal stiffness and gyroscopic damping (*JASA* 159, 978–993, 2026; `arXiv:2507.23761`), I became particularly interested in how the dissipative-gyroscopic cross-term in your Section IV dispersion quantity $B(q) = \frac{2k\alpha}{m}\sin q - \frac{c_g c\beta}{m^2}\sin q$ extends beyond the uniform $\mathcal{O}(\epsilon)$ regime into the disordered, nonlinear, and higher-dimensional directions highlighted in your Conclusion.

I am writing humbly to share a purely computational and symbolic study I developed around this question, together with an open reproducibility codebase:
- Using `SymPy` and numerical sweeps, we verified a graph-general quadratic Lyapunov functional (`Theorem 1`) for $A = \gamma G$ under $0 < \gamma \le \lambda_{\min}(M^{-1/2}CM^{-1/2})$ and derived an exact disordered 1D tridiagonal isolation law with a universal $\frac{20}{\ln 10}\operatorname{arsinh}(\gamma/\omega)$ per-bond ceiling (`Theorem 3`), observing `0` unstable realizations across `40,000` adversarial networks and `100,000` disordered chains (`N = 10..80`, `OBC/PBC`).
- We isolated minimal `N = 3` counterexamples showing how naive `bond-local skew` and `site-local` feedback schemes can still trigger Ziegler-type destabilization under disorder unless site-local damping is matched ($c_i^{\mathrm{eff}} \ge \gamma m_i$).
- From a mechatronic control perspective, we quantified finite actuator delay margins (`tau <= 0.040 s` safe vs. `tau >= 0.080 s` full blow-up in the tested model) and compared 2D `12x12` cavity routing (`25.62 dB` with coupled gyroscopic + matched damping vs. `0.96 dB` gyroscopic-only) and paired vs. unpaired 2D `8x8` odd-elastic lattices (`0/3000` vs. `1000/1000` unstable).

Because all results are computational and theoretical, I would be sincerely grateful for any critical feedback on whether our physical framing or citations could be improved.

Preprint / manuscript PDF: [link]  
Code & symbolic verification repository: [link]

Best regards,  
Mukhammad Sadiev  
Tashkent Institute of Chemical Technology

---

### 3-Shablon: Eksperimental aktiv metamaterial laboratoriyalari uchun (AMOLF / CU Boulder / UChicago — Ingliz tilida)

**Subject:** Proposal for experimental test of gyroscopic + matched-damping stabilization in active non-Hermitian lattices (computational/symbolic study)

Dear Prof. [Last Name] and Group,

I am a first-year Mechatronics and Robotics undergraduate at Tashkent Institute of Chemical Technology. Inspired by experimental realizations of non-reciprocal and odd-elastic robotic metamaterials from groups such as AMOLF, CU Boulder, and UChicago, I conducted a purely computational and symbolic investigation into stabilizing active non-Hermitian lattices without autonomous self-oscillation.

Key findings from our simulations and symbolic proofs (which we hope could inform a tabletop mechatronic test):
1. Purely amplitude-limiting nonlinear controllers suppress blow-up in our benchmarks but leave zero-drive autonomous limit cycles (`RMS = 0.11–1.01`).
2. Combining uniform gyroscopic coupling with locally matched linear damping preserves linear stability across `100,000` tested disordered chains (`N=10..80`) and yields an exact isolation scaling verified numerically (`3.126e-13 dB` max discrepancy against the analytical law; `THD = 0.0%` in the linear passband).
3. Crucially for hardware implementation, we observe a sharp actuator-delay destabilization threshold (`tau <= 0.040 s` safe vs. `tau >= 0.080 s` blow-up under the tested parameters) and identify minimal `N = 3` instability mechanisms when gyroscopic feedback is applied in a naive local pattern.
4. In 2D (`12x12`), combining gyroscopic coupling with matched damping improves directional cavity routing (`25.62 dB` vs. `0.96 dB` gyroscopic-only).

I recognize the gap between simplified lumped-parameter ODE/symbolic models and real robotic/electromechanical units with friction, saturation, and finite sampling. If any of these stability boundaries or delay tolerances align with your group's active metamaterial platforms, I would be honored to share our code and manuscript for feedback or potential collaboration.

Manuscript PDF: [link]  
Reproducibility repo: [link]

Best regards,  
Mukhammad Sadiev  
Tashkent Institute of Chemical Technology
