"""One-button verification and reproducibility script for GAP #3."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def validate_latex_and_bibtex() -> None:
    """Verify all citations in paper/main.tex exist in refs.bib, figures exist, and syntax balances."""
    tex_path = ROOT / "paper" / "main.tex"
    bib_path = ROOT / "paper" / "refs.bib"
    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")

    # 1. Extract bib keys
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)", bib))
    cited = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex):
        for k in grp.split(","):
            cited.add(k.strip())
    missing_cites = sorted(cited - bib_keys)
    if missing_cites:
        raise RuntimeError(f"Missing BibTeX keys in refs.bib: {missing_cites}")

    # 2. Check all \includegraphics files exist (both .pdf and .png)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if len(figs) < 4:
        raise RuntimeError(f"Expected >=4 figures in main.tex, found {len(figs)}")
    for rel_fig in figs:
        fp = ROOT / "paper" / rel_fig
        if not fp.exists():
            raise RuntimeError(f"Missing figure file referenced in main.tex: {fp}")
        png_fp = fp.with_suffix(".png")
        if not png_fp.exists():
            raise RuntimeError(f"Missing PNG companion figure: {png_fp}")

    # 3. Check balanced environments and braces (ignoring escaped \% comments)
    clean_lines = [re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines()]
    clean_tex = "\n".join(clean_lines)
    begins = re.findall(r"\\begin\{([^}]+)\}", clean_tex)
    ends = re.findall(r"\\end\{([^}]+)\}", clean_tex)
    if begins != ends:
        # Check counts per environment (stack check)
        stack = []
        tokens = re.finditer(r"\\(begin|end)\{([^}]+)\}", clean_tex)
        for m in tokens:
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                if not stack or stack[-1] != env:
                    raise RuntimeError(f"Mismatched LaTeX environment at \\end{{{env}}}; stack={stack}")
                stack.pop()
        if stack:
            raise RuntimeError(f"Unclosed LaTeX environments: {stack}")

    depth = 0
    i = 0
    while i < len(clean_tex):
        ch = clean_tex[i]
        if ch == "\\" and i + 1 < len(clean_tex):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise RuntimeError("Negative brace depth in paper/main.tex")
        i += 1
    if depth != 0:
        raise RuntimeError(f"Unbalanced braces in paper/main.tex: final depth={depth}")

    # 4. Reject stray markdown backticks and unescaped underscores in prose
    if re.search(r"(?<!`)`(?!`)", clean_tex):
        raise RuntimeError("Stray single backtick (`) found in paper/main.tex")
    prose_only = clean_tex
    prose_only = re.sub(
        r"\\begin\{(?:equation|align|gather|multline)\*?\}[\s\S]*?\\end\{(?:equation|align|gather|multline)\*?\}",
        " ",
        prose_only,
    )
    prose_only = re.sub(r"\$\$[\s\S]*?\$\$", " ", prose_only)
    prose_only = re.sub(r"(?<!\\)\$[^$]+\$", " ", prose_only)
    prose_only = re.sub(
        r"\\(?:includegraphics(?:\[[^\]]*\])?|label|ref|eqref|cite|bibliographystyle|bibliography|texttt)\{[^}]*\}",
        " ",
        prose_only,
    )
    m_under = re.search(r"(?<!\\)_", prose_only)
    if m_under:
        ctx = prose_only[max(0, m_under.start() - 25):m_under.end() + 25].replace("\n", " ")
        raise RuntimeError(f"Unescaped underscore (_) in prose in paper/main.tex near: {ctx!r}")

    print(
        f"[LaTeX Check] {len(cited)}/{len(cited)} citations resolved, {len(figs)} figures verified, "
        "braces/envs balanced, no stray backticks/unescaped underscores -> PASS"
    )


def validate_results_and_symbolic() -> None:
    """Validate stored JSON metrics and re-run SymPy symbolic proofs."""
    # Re-run SymPy proofs directly
    sys.path.insert(0, str(ROOT))
    from proofs.phase3_symbolic_proofs import (
        proof_31_lyapunov_theorem,
        proof_32_sharpness_pbc,
        proof_33_isolation_law,
    )

    p31 = proof_31_lyapunov_theorem()
    p32 = proof_32_sharpness_pbc()
    p33 = proof_33_isolation_law()
    assert all(v["passed"] for v in p31.values())
    assert p32["passed"] and p33["passed"]

    # Validate JSON artifacts
    with open(ROOT / "results" / "exp01_summary.json", encoding="utf-8") as f:
        e1 = json.load(f)
    for k, v in e1["test0_crosscheck"].items():
        assert v["passed"] and v["rel_error"] < 1e-4, f"exp01 test0 failed: {k}"

    with open(ROOT / "results" / "exp02_phase2_1_summary.json", encoding="utf-8") as f:
        e2 = json.load(f)
    for k, v in e2["check20a_crosscheck"].items():
        assert v["passed"] and v["rel_error"] < 1e-4, f"exp02 check20a failed: {k}"

    with open(ROOT / "results" / "exp03_phase2_2_summary.json", encoding="utf-8") as f:
        e3 = json.load(f)
    assert e3["check221_analytical_law"]["max_abs_err_db"] < 1e-8

    with open(ROOT / "results" / "phase3_proofs_summary.json", encoding="utf-8") as f:
        p3 = json.load(f)
    for bc in ["OBC", "PBC"]:
        for n in ["N_3", "N_4", "N_8", "N_20"]:
            for var in ["uniform_exact_boundary", "uniform_interior_999", "local_damping_matched"]:
                assert p3["hunt_34_adversarial"]["by_case"][bc][n][var]["n_unstable_gt_0"] == 0

    with open(ROOT / "results" / "exp04_phase4_summary.json", encoding="utf-8") as f:
        e4 = json.load(f)
    assert e4["test_41a_100k"]["total_tested"] == 100000
    assert e4["test_41a_100k"]["total_unstable"] == 0
    for ko in ["Ko_0.5", "Ko_2.0", "Ko_5.0"]:
        assert e4["test_43b_2d_odd_elastic"][ko]["odd_elastic_paired_lyapunov"]["n_unstable"] == 0

    print("[JSON & SymPy Check] All 5 result artifacts and 3 symbolic proofs verified -> PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce and verify GAP #3 research artifacts.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify-fast", action="store_true", help="Verify SymPy proofs, JSON assertions, figures, and LaTeX/BibTeX.")
    group.add_argument("--full", action="store_true", help="Re-run all GPU/CPU experiments end-to-end and rebuild figures.")
    args = parser.parse_args()

    py = sys.executable
    if args.full:
        scripts = [
            "experiments/exp01_baseline_and_candidates.py",
            "experiments/exp02_phase2_1_zero_self_oscillation.py",
            "experiments/exp03_phase2_2_bandwidth_and_local_gamma.py",
            "proofs/phase3_symbolic_proofs.py",
            "experiments/exp04_phase4_stress_and_2d.py",
        ]
        for s in scripts:
            print(f"\n>>> Running {s} ...")
            subprocess.run([py, "-u", str(ROOT / s)], check=True)

    print("\n>>> Building publication figures ...")
    subprocess.run([py, "-u", str(ROOT / "paper" / "make_paper_figures.py")], check=True)
    validate_results_and_symbolic()
    validate_latex_and_bibtex()
    print("\nALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
