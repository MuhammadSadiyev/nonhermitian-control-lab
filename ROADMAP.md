# Nuqta A → Nuqta B: 7 Fazali Tadqiqot Yo‘l Xaritasi (GAP #3)

**Maqsad (Nuqta B):** Tartibsiz aktiv No-Ermit mexanik metamateriallarda global barqarorlik va bir tomonlama to‘lqin uzatishni bir vaqtning o‘zida ta’minlaydigan (yoki ularning fundamental chegara qonunini belgilaydigan) **markazlashmagan boshqaruv nazariyasi va faza diagrammasini** yaratish, ham matematik teorema, ham 100 000+ GPU simulyatsiya bilan tasdiqlab, `arXiv` va xalqaro fizika jurnaliga (*PRL / PRX / PRE*) tayyorlash.

## 5 ta Ilmiy Halollik Qoidasi
1. **Nol yolg‘on va nol soxta maqtov:** Kamchilik va muvaffaqiyatsizliklar ochiq yoziladi.
2. **Majburiy Prior-Art auditi:** Barcha yaqin maqolalardan farqimiz aniq tekshiriladi.
3. **Aniq chegara:** Mavjud bilim va yangi hissa aralashtirilmaydi.
4. **Qayta tekshiruv (Verification):** Har bir GPU natija CPU `DOP853` va analitik tekshiruvdan o‘tadi.
5. **Cheklovlarni ochiq aytish:** Simulyatsiya farazlari va eksperimental shartlar yashirilmaydi.

---

## Fazalar va O‘tish Shartlari (Gates)

- [x] **Faza 0 — Poydevor va Aniqlik**
  - Python 3.12 + PyTorch CUDA (`RTX 4050`) muhiti, `DOP853` bilan cross-check.
  - **Gate 0:** Barcha modellarda GPU/CPU xatosi `< 1e-4` (✅ `1e-9` bilan o‘tdi).

- [x] **Faza 1 — Baseline va Diagnoz (`exp01`)**
  - Chiziqli NHSE portlash masshtabi va 1-avlod energiya-chegaralovchi qonunlarning stress-testi.
  - **Gate 1:** Asosiy to‘siqni aniq aniqlash (✅ Topildi: 1-avlod portlashni `0%` ga tushirdi, lekin `A=0` da avto-tebranishga (`limit cycle`) tushib qoldi).

- [x] **Faza 2 — Yangi Qonun Izlash (Kashfiyot Sikli)**
  - [x] **Faza 2.1 (`exp02`):** *Gyroscopic-Lyapunov* bog‘langan qonuni ($A = \gamma G$, $c_i > \gamma m_i$) `g=1.0` rejimida Gate 2 ning barcha 4 ta shartidan o‘tdi (`0%` portlash, `0` avto-tebranish, `46.7–67.8 dB` izolyatsiya, `THD=0.1%`, `spurious=1.4%`).
  - [x] **Faza 2.2 (`exp03`):** Analitik izolyatsiya qonuni `3.13e-13 dB` aniqlikda tasdiqlandi; haqiqiy passband da (`g=1.0` va `g=4.0`) `THD=0.0%`, `spurious <= 2.0%`; 48,000 ta tasodifiy panjarada barcha 4 ta lokal-$\gamma$ variant `0/2000` beqarorlik berdi (`local_damping_matched` $W=0.45$ da `54.16 dB`).
  - **Gate 2 (4 ta majburiy shart):** ✅ **TO‘LIQ O‘TDI**
    1. `0%` portlash (har qanday $N$, `OBC`/`PBC`, tartibsizlikda).
    2. **`0` avto-tebranish** (`A=0` da ham kichik, ham katta turtkidan keyin `RMS < 1e-6`).
    3. Kuchli tartibsizlikda ($W \ge 30\%$) haqiqiy bir tomonlama uzatish va izolyatsiya.
    4. Toza signal (`THD < 5%` va `spurious < 5%`).

- [x] **Faza 3 — Matematik Isbot**
  - [x] **Faza 3.1 (`proofs/THEOREMS.md`, `phase3_symbolic_proofs.py`):**
    - Teorema 1 (Istalgan grafikda $V_2$ global eksponensial + ISS barqarorlik) `SymPy` da `0` qoldiq bilan isbotlandi.
    - Teorema 2 (PBC da $\gamma \le c/m$ zarur va yetarli chegara + $g_{\text{crit}}(q)$) `SymPy` + 20/20 Hopf testida tasdiqlandi.
    - Teorema 3 (Aniq izolyatsiya qonuni va universal $\operatorname{arsinh}(\gamma/\omega)$ chegarasi) `SymPy` da `0` qoldiq bilan isbotlandi.
    - 40,000 ta ekstremal tarmoqdagi *adversarial* ov: `uniform_exact_boundary`, `uniform_interior_999` va `local_damping_matched` **`0 / 40,000`** beqarorlik; oddiy lokal variantlar (`bond_local_skew`, `site_local_G_Gamma`) esa ekstremal kontrastda sinishi halol qayd etildi (`N=3` aks-misollar topildi).
  - **Gate 3:** ✅ **O‘TDI**

- [x] **Faza 4 — Katta Stress-Test (10 000–100 000+) va 2D Odd Elasticity**
  - [x] **Test 4.1A–B:** `100,000` ta tasodifiy panjarada (`OBC`/`PBC`, $N=10\dots 80$, $W=0.45$) **`0 / 100,000`** beqarorlik; $N=500$ gacha siyrak FRF Teorema 3 bilan **`2.27e-13 dB`** aniqlikda mos keldi.
  - [x] **Test 4.2A–B (Mexatronika cheklovlari):** Aktuator kechikishi $\tau \le 0.040\text{ s}$ da `0%` portlash (`21–29 dB`), $\tau \ge 0.080\text{ s}$ da esa kechikish sababli beqarorlik (`100%` portlash — aniq $\tau_{\text{crit}}$ chegarasi topildi); sensor shovqinida $\sigma=2\times 10^{-2}$ gacha `0.0%` portlash (ISS tasdiqlandi).
  - [x] **Test 4.3A–B (2D & Odd Elasticity):** $12\times 12$ markaziy teshikli ($3\times 3$) 2D panjarada burchakdan burchakka `25.62 dB` izolyatsiya (`2D_gyro_only`: `0.96 dB`); $8\times 8$ vektor *odd-elastic* panjarada oddiy tizim **`1000/1000`** portlasa, bizning Teorema 1 juftlash qonunimiz **`0/3000`** beqarorlik bilan to‘liq barqarorlashtirdi!
  - **Gate 4:** ✅ **O‘TDI**

- [x] **Faza 5 — Chuqur Prior-Art Auditi**
  - [x] **Faza 5.1 (`docs/PRIOR_ART_AUDIT.md`):** Eng yaqin to‘g‘ridan-to‘g‘ri maqola — **Sandhu, Dutta & Chaunsali (`arXiv:2507.23761` / *JASA* 2026)** hamda 12 ta asosiy fizika/boshqaruv manbalari (Ziegler, Merkin, Kirillov, Bulatović, Walker, Scheibner, Brandenbourger va b.) bilan solishtirilib, **5 ta aniq *Novelty Delta*** ajratildi.
  - **Gate 5:** ✅ **O‘TDI**

- [x] **Faza 6 — Maqola (`LaTeX`) va Shafqatsiz Taqriz Simulyatsiyasi**
  - [x] **Faza 6.1 (`paper/main.tex`, `paper/refs.bib`, `paper/make_paper_figures.py`):** *REVTeX4-2* formatida to‘liq qo‘lyozma, 12 ta tekshirilgan iqtibos, 4 ta nashr grafigi (`PDF`+`PNG`), `paper/REFEREE_AUDIT.md` (7 ta qattiq hakam savoli va javobi) hamda `reproduce_all.py` yaratildi.
  - **Gate 6:** ✅ **O‘TDI** (`reproduce_all.py --verify-fast`: 12/12 iqtibos, 4/4 grafik, SymPy isbotlar va 5 ta JSON baza 100% tasdiqlandi; eslatma: kompyuterda `pdflatex` bo‘lmagani uchun yakuniy PDF kompilyatsiyasi Overleaf/TeX Live da qilinadi).

- [/] **Faza 7 — `arXiv` va Eksperimental Hamkorlik (Nuqta B)**
  - [x] **Faza 7.1 (Qadoqlash va birlamchi audit):** `.gitignore`, `docs/SUBMISSION_AND_OUTREACH.md`, `paper/overleaf_arxiv_bundle.zip` (`main.tex` layout tuzatilgan), `arXiv:2507.23761` birlamchi LaTeX manba auditi va professional `README.md` yakunlandi.
  - [x] **Faza 7.2 (Rasmiy Zenodo Preprint DOI):** Overleaf PDF kompilyatsiya qilindi va rasmiy DOI nashr etildi — [`https://doi.org/10.5281/zenodo.24557341`](https://doi.org/10.5281/zenodo.24557341).
  - [ ] **Faza 7.3 (Maksimal yakunlash — foydalanuvchi harakati):** `git push -u origin main`, `arXiv` (`physics.app-ph` / `cond-mat.soft`) endorsement so‘rovi va *Physical Review E* (*Traditional \$0*) jurnaliga topshirish.
  - **Gate 7:** Rasmiy preprint (`Zenodo` + `arXiv`) va *Physical Review E* ga topshirish.
