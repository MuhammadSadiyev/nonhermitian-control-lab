"""Phase 3: SymPy symbolic proofs (Theorems 1-3) and 40,000-network adversarial GPU audit."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def proof_31_lyapunov_theorem() -> dict:
    """SymPy Proof 3.1: Verify V_2 and dV_2/dt identities on general cyclic graphs (N=3, N=4)."""
    print("\n=== PROOF 3.1: Theorem 1 Symbolic Proof (General Cyclic Graphs N=3, N=4) ===")
    results = {}
    gamma = sp.Symbol("gamma", positive=True, real=True)

    for n in [3, 4]:
        u = sp.Matrix(sp.symbols(f"u0:{n}", real=True))
        v = sp.Matrix(sp.symbols(f"v0:{n}", real=True))
        f_ext = sp.Matrix(sp.symbols(f"f0:{n}", real=True))
        m_vec = sp.symbols(f"m0:{n}", positive=True)
        c_vec = sp.symbols(f"c0:{n}", positive=True)
        k0_vec = sp.symbols(f"k0_0:{n}", positive=True)

        M = sp.diag(*m_vec)
        C = sp.diag(*c_vec)
        K_sym = sp.diag(*k0_vec)
        G = sp.zeros(n, n)

        # General all-to-all cyclic graph couplings (includes triangles/cycles!)
        for i in range(n):
            for j in range(i + 1, n):
                k_ij = sp.Symbol(f"k_{i}_{j}", nonnegative=True, real=True)
                g_ij = sp.Symbol(f"g_{i}_{j}", real=True)
                K_sym[i, i] += k_ij
                K_sym[j, j] += k_ij
                K_sym[i, j] -= k_ij
                K_sym[j, i] -= k_ij
                G[i, j] = g_ij
                G[j, i] = -g_ij

        A = gamma * G
        # Equation of motion: M * a = f_ext - (C + G)*v - (K_sym + A)*u
        a = M.inv() * (f_ext - (C + G) * v - (K_sym + A) * u)

        V2 = sp.Rational(1, 2) * (v.T * M * v)[0, 0] + gamma * (u.T * M * v)[0, 0] + sp.Rational(1, 2) * (u.T * (K_sym + gamma * C) * u)[0, 0]
        V2_sos = (
            sp.Rational(1, 2) * ((v + gamma * u).T * M * (v + gamma * u))[0, 0]
            + sp.Rational(1, 2) * (u.T * (K_sym + gamma * (C - gamma * M)) * u)[0, 0]
        )
        diff_V2_sos = sp.expand(V2 - V2_sos)

        # Total time derivative: dV2/dt = grad_u(V2)*v + grad_v(V2)*a
        dV2_dt = sum(sp.diff(V2, u[i]) * v[i] + sp.diff(V2, v[i]) * a[i] for i in range(n))
        dV2_expected = (
            -(v.T * (C - gamma * M) * v)[0, 0]
            - gamma * (u.T * K_sym * u)[0, 0]
            + ((v + gamma * u).T * f_ext)[0, 0]
        )
        diff_dV2 = sp.expand(dV2_dt - dV2_expected)

        assert diff_V2_sos == 0, f"V2 SoS mismatch for N={n}: {diff_V2_sos}"
        assert diff_dV2 == 0, f"dV2/dt mismatch for N={n}: {diff_dV2}"
        results[f"N_{n}_cyclic_graph"] = {"v2_sos_residual": "0", "dv2_dt_residual": "0", "passed": True}
        print(f"  General cyclic graph N={n}: V2 SoS residual = 0, dV2/dt residual = 0 -> PASS")

    return results


def proof_32_sharpness_pbc() -> dict:
    """SymPy Proof 3.2: Sharpness of gamma <= c/m and critical coupling g_crit(q) on PBC."""
    print("\n=== PROOF 3.2: Theorem 2 Symbolic & Numerical Sharpness Proof (PBC) ===")
    w, m, c, gamma, g, Omega0_sq, q = sp.symbols("w m c gamma g Omega0_sq q", real=True)
    m, c, gamma, Omega0_sq = sp.symbols("m c gamma Omega0_sq", positive=True)

    # Characteristic polynomial: w^2 + i*(c/m)*w - 2*(g/m)*w*sin(q) - Omega0_sq/m - 2*i*(gamma*g/m)*sin(q)
    char_poly = w**2 + sp.I * (c / m) * w - 2 * (g / m) * w * sp.sin(q) - Omega0_sq / m - 2 * sp.I * (gamma * g / m) * sp.sin(q)

    # Check exact factorization at gamma = c/m
    poly_at_boundary = char_poly.subs(gamma, c / m)
    factored = (w + sp.I * c / m) * (w - 2 * (g / m) * sp.sin(q)) - Omega0_sq / m
    assert sp.expand(poly_at_boundary - factored) == 0, "Factorization at gamma=c/m failed!"

    # Check real-omega Hopf boundary when gamma > c/m
    r = sp.Symbol("r", real=True)
    re_part = sp.re(char_poly.subs({gamma: r * c / m}))
    im_part = sp.im(char_poly.subs({gamma: r * c / m}))
    w_hopf = sp.solve(im_part, w)[0]
    g2_sol = sp.solve(sp.simplify(re_part.subs(w, w_hopf)), g**2)[0]
    g2_expected = m * Omega0_sq / (4 * r * (r - 1) * sp.sin(q) ** 2)
    assert sp.simplify(g2_sol - g2_expected) == 0, f"g_crit^2 mismatch: {g2_sol} vs {g2_expected}"
    print("  Symbolic PBC boundary factorization & g_crit(q) identity -> PASS")

    # Numerical cross-check on 20 (r > 1, q) pairs at 0.99*g_crit vs 1.01*g_crit
    rng = np.random.default_rng(320)
    n_pairs = 20
    stable_below = 0
    unstable_above = 0
    for _ in range(n_pairs):
        mv = float(rng.uniform(0.5, 2.0))
        cv = float(rng.uniform(0.05, 0.3))
        rv = float(rng.uniform(1.1, 2.5))
        gv_gamma = rv * cv / mv
        qv = float(rng.uniform(0.2, np.pi - 0.2))
        om0_sq = 0.5 + 2.0 * 1.0 * (1.0 - np.cos(qv))
        g_crit = float(np.sqrt(mv * om0_sq / (4.0 * rv * (rv - 1.0) * (np.sin(qv) ** 2))))

        for mult, is_above in [(0.99, False), (1.01, True)]:
            gv = mult * g_crit
            # Solve w^2 + (i*c/m - 2*g/m*sin(q))*w - (om0_sq/m + 2i*gamma*g/m*sin(q)) = 0
            coeffs = [1.0, 1j * (cv / mv) - 2.0 * (gv / mv) * np.sin(qv), -(om0_sq / mv) - 2j * (gv_gamma * gv / mv) * np.sin(qv)]
            roots = np.roots(coeffs)
            # Note ansatz u ~ exp(-i*w*t) => growth rate is Im(w)!
            max_im = float(np.max(np.imag(roots)))
            if not is_above and max_im < 0.0:
                stable_below += 1
            if is_above and max_im > 0.0:
                unstable_above += 1

    assert stable_below == n_pairs and unstable_above == n_pairs
    print(f"  Numerical Hopf check: {stable_below}/{n_pairs} stable at 0.99*g_crit, {unstable_above}/{n_pairs} unstable at 1.01*g_crit -> PASS")
    return {
        "boundary_factorization_residual": "0",
        "g_crit_sq_formula": "m * Omega0_sq / (4 * r * (r - 1) * sin(q)^2)",
        "numerical_stable_below": stable_below,
        "numerical_unstable_above": unstable_above,
        "passed": True,
    }


def proof_33_isolation_law() -> dict:
    """SymPy Proof 3.3: Tridiagonal N=3 exact isolation ratio & arsinh universal bound."""
    print("\n=== PROOF 3.3: Theorem 3 Symbolic Isolation & arsinh Bound Proof ===")
    m0, m1, m2 = sp.symbols("m0 m1 m2", positive=True)
    c0, c1, c2 = sp.symbols("c0 c1 c2", positive=True)
    k00, k01, k02 = sp.symbols("k00 k01 k02", positive=True)
    k0, k1 = sp.symbols("k0 k1", positive=True)
    g0, g1 = sp.symbols("g0 g1", positive=True)
    gamma, w = sp.symbols("gamma w", positive=True)

    Z = sp.Matrix([
        [-w**2 * m0 + sp.I * w * c0 + k00 + k0, -k0 + (gamma + sp.I * w) * g0, 0],
        [-k0 - (gamma + sp.I * w) * g0, -w**2 * m1 + sp.I * w * c1 + k01 + k0 + k1, -k1 + (gamma + sp.I * w) * g1],
        [0, -k1 - (gamma + sp.I * w) * g1, -w**2 * m2 + sp.I * w * c2 + k02 + k1],
    ])
    adj = Z.adjugate()
    # Z^{-1}_{2,0} / Z^{-1}_{0,2} = adj[2,0] / adj[0,2] (determinant cancels identically!)
    ratio_adj = sp.simplify(adj[2, 0] / adj[0, 2])
    ratio_expected = ((k0 + (gamma + sp.I * w) * g0) * (k1 + (gamma + sp.I * w) * g1)) / (
        (k0 - (gamma + sp.I * w) * g0) * (k1 - (gamma + sp.I * w) * g1)
    )
    assert sp.simplify(ratio_adj - ratio_expected) == 0, "Tridiagonal cofactor ratio failed!"

    # Single-bond squared magnitude ratio R(g, k, gamma, w)
    k_s, g_s = sp.symbols("k_s g_s", positive=True)
    R = ((k_s + gamma * g_s) ** 2 + (w * g_s) ** 2) / ((k_s - gamma * g_s) ** 2 + (w * g_s) ** 2)
    g_opt = k_s / sp.sqrt(gamma**2 + w**2)

    dR_dg_opt = sp.simplify(sp.diff(R, g_s).subs(g_s, g_opt))
    dR_dk_opt = sp.simplify(sp.diff(R, k_s).subs(g_s, g_opt))
    R_opt = sp.simplify(R.subs(g_s, g_opt))
    R_opt_expected = ((sp.sqrt(gamma**2 + w**2) + gamma) / w) ** 2
    diff_R_opt = sp.simplify(sp.factor(R_opt - R_opt_expected))

    assert dR_dg_opt == 0, f"dR/dg at g_opt != 0: {dR_dg_opt}"
    assert dR_dk_opt == 0, f"dR/dk at g_opt != 0: {dR_dk_opt}"
    assert diff_R_opt == 0, f"R_opt mismatch: {diff_R_opt}"

    # Verify (sqrt(gamma^2 + w^2) + gamma)/w == exp(asinh(gamma/w))
    arsinh_check = sp.simplify(sp.exp(sp.asinh(gamma / w).rewrite(sp.log)) - (sp.sqrt(gamma**2 + w**2) + gamma) / w)
    assert arsinh_check == 0, f"arsinh identity mismatch: {arsinh_check}"

    print("  N=3 tridiagonal ratio = 0 residual, dR/dg=0, dR/dk=0, exp(asinh(gamma/w)) -> PASS")
    return {
        "n3_cofactor_ratio_residual": "0",
        "dR_dg_at_gopt": "0",
        "dR_dk_at_gopt": "0",
        "arsinh_bound_residual": "0",
        "passed": True,
    }


def hunt_34_adversarial_counterexamples(device: torch.device) -> dict:
    """Hunt for counterexamples across 40,000 extreme heterogeneous networks (OBC & PBC)."""
    print("\n=== ADVERSARIAL HUNT 3.4: 40,000 Extreme Heterogeneous Networks on GPU ===")
    n_list = [3, 4, 8, 20]
    n_per_case = 5000
    chunk_b = 1000
    variants = [
        "uniform_exact_boundary",   # gamma = 1.000 * min(c/m)
        "uniform_interior_999",     # gamma = 0.999 * min(c/m)
        "local_damping_matched",    # c_eff = max(c, 1.05 * gamma_t * m)
        "bond_local_skew",          # A_ij = min(0.95*c_i/m_i, 0.95*c_j/m_j) * g_ij
        "site_local_G_Gamma",       # A = G * diag(0.95 * c_i / m_i)
    ]
    gamma_target = 0.50

    summary = {}
    minimal_counterexamples = {}
    rng = np.random.default_rng(3400)

    for bc in ["OBC", "PBC"]:
        summary[bc] = {}
        for n in n_list:
            summary[bc][f"N_{n}"] = {}
            # Extreme log-uniform heterogeneity: m in [0.05, 20], k in [0.05, 20], k0 in [0.01, 10], c in [0.02, 2.0], g in [0.5, 100]
            m_all = torch.tensor(np.exp(rng.uniform(np.log(0.05), np.log(20.0), (n_per_case, n))), device=device, dtype=torch.float64)
            k_all = torch.tensor(np.exp(rng.uniform(np.log(0.05), np.log(20.0), (n_per_case, n))), device=device, dtype=torch.float64)
            k0_all = torch.tensor(np.exp(rng.uniform(np.log(0.01), np.log(10.0), (n_per_case, n))), device=device, dtype=torch.float64)
            c_all = torch.tensor(np.exp(rng.uniform(np.log(0.02), np.log(2.0), (n_per_case, n))), device=device, dtype=torch.float64)
            g_all = torch.tensor(np.exp(rng.uniform(np.log(0.5), np.log(100.0), (n_per_case, n))), device=device, dtype=torch.float64)

            if bc == "OBC":
                k_all[:, -1] = 0.0
                g_all[:, -1] = 0.0

            n_bonds = n if bc == "PBC" else n - 1
            idx_i = torch.arange(n_bonds, device=device)
            idx_j = (idx_i + 1) % n

            for var in variants:
                max_re_chunks = []
                with torch.no_grad():
                    for b0 in range(0, n_per_case, chunk_b):
                        b1 = b0 + chunk_b
                        m = m_all[b0:b1]
                        c = c_all[b0:b1]
                        k0 = k0_all[b0:b1]
                        k = k_all[b0:b1]
                        g = g_all[b0:b1]
                        bs = m.shape[0]

                        c_eff = torch.maximum(c, 1.05 * gamma_target * m) if var == "local_damping_matched" else c
                        inv_m = torch.diag_embed(1.0 / m)
                        c_mat = torch.diag_embed(c_eff)
                        k_sym = torch.diag_embed(k0)
                        g_mat = torch.zeros((bs, n, n), device=device, dtype=torch.float64)
                        a_mat = torch.zeros((bs, n, n), device=device, dtype=torch.float64)

                        k_b = k[:, idx_i]
                        g_b = g[:, idx_i]
                        k_sym[:, idx_i, idx_i] += k_b
                        k_sym[:, idx_j, idx_j] += k_b
                        k_sym[:, idx_i, idx_j] -= k_b
                        k_sym[:, idx_j, idx_i] -= k_b
                        g_mat[:, idx_i, idx_j] += g_b
                        g_mat[:, idx_j, idx_i] -= g_b

                        if var == "uniform_exact_boundary":
                            gam = torch.amin(c / m, dim=-1).view(bs, 1, 1)
                            a_mat = gam * g_mat
                        elif var == "uniform_interior_999":
                            gam = 0.999 * torch.amin(c / m, dim=-1).view(bs, 1, 1)
                            a_mat = gam * g_mat
                        elif var == "local_damping_matched":
                            a_mat = gamma_target * g_mat
                        elif var == "bond_local_skew":
                            cm = 0.95 * (c / m)
                            gam_bond = torch.minimum(cm[:, idx_i], cm[:, idx_j])
                            a_mat[:, idx_i, idx_j] += gam_bond * g_b
                            a_mat[:, idx_j, idx_i] -= gam_bond * g_b
                        elif var == "site_local_G_Gamma":
                            gam_site = torch.diag_embed(0.95 * (c / m))
                            a_mat = g_mat @ gam_site

                        j_mat = torch.zeros((bs, 2 * n, 2 * n), device=device, dtype=torch.float64)
                        j_mat[:, :n, n:] = torch.eye(n, device=device, dtype=torch.float64)
                        j_mat[:, n:, :n] = -inv_m @ (k_sym + a_mat)
                        j_mat[:, n:, n:] = -inv_m @ (c_mat + g_mat)

                        eigs = torch.linalg.eigvals(j_mat)
                        max_re_chunks.append(torch.amax(eigs.real, dim=-1).cpu().numpy())

                max_re_all = np.concatenate(max_re_chunks)
                n_unst_strict = int(np.sum(max_re_all > 0.0))
                n_unst_tol = int(np.sum(max_re_all > 1e-10))
                worst_re = float(np.max(max_re_all))

                summary[bc][f"N_{n}"][var] = {
                    "n_total": n_per_case,
                    "n_unstable_gt_0": n_unst_strict,
                    "n_unstable_gt_1e-10": n_unst_tol,
                    "worst_max_re": worst_re,
                }
                print(
                    f"  {bc} N={n:2d} | {var:23s} | unst(>0)={n_unst_strict:4d}/5000 | "
                    f"unst(>1e-10)={n_unst_tol:4d}/5000 | worst Re={worst_re:+.6e}"
                )

                # Save cleanest counterexample if genuinely unstable (> 1e-6) and not yet saved for this variant
                if n_unst_tol > 0 and var not in minimal_counterexamples:
                    bad_idx = int(np.argmax(max_re_all))
                    minimal_counterexamples[var] = {
                        "bc": bc,
                        "N": n,
                        "max_re": float(max_re_all[bad_idx]),
                        "m": m_all[bad_idx].cpu().numpy().tolist(),
                        "c": c_all[bad_idx].cpu().numpy().tolist(),
                        "k0": k0_all[bad_idx].cpu().numpy().tolist(),
                        "k": k_all[bad_idx].cpu().numpy().tolist(),
                        "g": g_all[bad_idx].cpu().numpy().tolist(),
                    }

    return {"by_case": summary, "minimal_counterexamples": minimal_counterexamples}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    device = torch.device("cuda")
    t0 = time.perf_counter()

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "device": torch.cuda.get_device_name(0),
        "proof_31_lyapunov": proof_31_lyapunov_theorem(),
        "proof_32_sharpness": proof_32_sharpness_pbc(),
        "proof_33_isolation": proof_33_isolation_law(),
        "hunt_34_adversarial": hunt_34_adversarial_counterexamples(device),
        "runtime_s": float(time.perf_counter() - t0),
    }

    out_path = results_dir / "phase3_proofs_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Phase 3 summary -> {out_path} ({summary['runtime_s']:.1f}s)")


if __name__ == "__main__":
    main()
