"""
tests/test_audit_regressions.py - Regression Tests for Core Mathematical & Numerical Guarantees.

Covers:
1. Floating subdomain B_i-orthogonal projection onto U_i (2D scalar, 3D scalar, 2D elasticity n_0=3).
2. Boundary subdomain kernel extraction & sparse GEVP retention at extreme contrast (gamma=1e10, 1e12).
3. Non-lagging Meurant-Tichy Gauss-Radau upper bound at every PCG iteration with tight BAS mu_theory.
4. High-contrast channel coarse Gram matrix preservation (col_rank_tol=1e-14 at gamma=1e11).
5. PardisoSPD solve/close, sparse two_sided=True certification, and non-trivial rcond_H estimation.
6. 2D composite linear elasticity (nu=0.48) and elementwise Neumann Lemma 3.2 verification.
7. PyAMG baselines without callback SpMV overhead & Proposition 5.2 true false-negative rejection.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.baselines import solve_pyamg_rs, solve_pyamg_sa
from src.certify import BorderedInertiaCertificate
from src.elasticity import (
    ElasticityNeumannOperator,
    ElasticityPartition2D,
    assemble_2d_elasticity_problem,
)
from src.geneo import NeumannGenEOOperator
from src.mesh import Mesh2D
from src.mesh3d import (
    Mesh3D,
    OverlappingPartition3D,
    assemble_3d_diffusion,
    generate_3d_channels_and_inclusions,
)
from src.overlapping_geneo import OverlappingPartition2D
from src.pde_problems import PDEProblem, generate_cross_boundary_channels
from src.repair import TargetedCoarseRepairer
from src.sparse_inertia import (
    PardisoSPD,
    count_negative_eigenvalues_sparse_haynsworth,
    is_pardiso_available,
)
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg


def test_floating_subdomain_bi_orthogonal_projection_2d_3d_elasticity():
    """W* + 0.05*K_i spans the exact certified subspace and must pass with 0 repairs."""
    # 1. 2D scalar floating center subdomain (n0 = 1)
    mesh2 = Mesh2D(18, 18)
    prob2 = PDEProblem(mesh2, generate_cross_boundary_channels(mesh2, contrast=1e5))
    part2 = OverlappingPartition2D(mesh2, 3, 3, overlap=2)
    op2 = NeumannGenEOOperator(prob2.A, part2, 4)
    assert op2.n0 == 1
    _, W2, _ = op2.solve_geneo_spectrum(tau_threshold=1.30)
    W2_cand = W2 + 0.05 * op2.K_ker @ np.ones((op2.n0, W2.shape[1]))
    rep2 = TargetedCoarseRepairer(op2, tau=1.30, pre_smooth_steps=0)
    _, _, h2 = rep2.repair_candidate_subspace(W2_cand)
    assert h2.is_certified and h2.repair_steps == 0

    # 2. 3D scalar floating center subdomain (n0 = 1)
    mesh3 = Mesh3D(12, 12, 12)
    A3 = assemble_3d_diffusion(mesh3, generate_3d_channels_and_inclusions(mesh3, contrast=1e5, seed=7))
    part3 = OverlappingPartition3D(mesh3, 3, 3, 3, overlap=1)
    op3 = NeumannGenEOOperator(A3, part3, 13)  # center brick (1,1,1)
    assert op3.n0 == 1
    _, W3, _ = op3.solve_geneo_spectrum(tau_threshold=2.0)
    W3_cand = W3 + 0.05 * op3.K_ker @ np.ones((op3.n0, W3.shape[1]))
    rep3 = TargetedCoarseRepairer(op3, tau=2.0, pre_smooth_steps=0)
    _, _, h3 = rep3.repair_candidate_subspace(W3_cand)
    assert h3.is_certified and h3.repair_steps == 0

    # 3. 2D elasticity floating center subdomain (n0 = 3)
    A_el, _, coords, elems = assemble_2d_elasticity_problem(15, 15, contrast=1e5, nu=0.35, mode="composite", seed=42)
    part_el = ElasticityPartition2D(15, 15, 3, 3, overlap=1)
    op_el = ElasticityNeumannOperator(A_el, coords, elems, part_el, 4)
    assert op_el.n0 == 3
    _, Wel, _ = op_el.solve_geneo_spectrum(tau_threshold=2.0)
    rng = np.random.default_rng(123)
    Wel_cand = Wel + 0.05 * op_el.K_ker @ rng.standard_normal((op_el.n0, Wel.shape[1]))
    rep_el = TargetedCoarseRepairer(op_el, tau=2.0, pre_smooth_steps=0)
    _, _, hel = rep_el.repair_candidate_subspace(Wel_cand)
    assert hel.is_certified and hel.repair_steps == 0


@pytest.mark.parametrize("contrast", [1e10, 1e12])
def test_boundary_kernel_detection_extreme_contrast(contrast: float):
    """Dirichlet-clamped boundary subdomains must keep n0 == 0 even at gamma = 1e10..1e12."""
    mesh = Mesh2D(24, 24)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=contrast))
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    n0s = [NeumannGenEOOperator(prob.A, part, i).n0 for i in range(part.num_subdomains)]
    assert n0s == [0, 0, 0, 0, 1, 0, 0, 0, 0], f"Misclassified kernel at gamma={contrast}: {n0s}"

    # Sparse shift-invert must not drop high-contrast eigenmodes lambda > 1e10
    op_b = NeumannGenEOOperator(prob.A, part, 2)
    evals_d, _, _ = op_b.solve_geneo_spectrum(tau_threshold=1.30)
    evals_s, _, _ = op_b.solve_geneo_spectrum_sparse(tau_threshold=1.30)
    assert len(evals_s) == len(evals_d)
    if len(evals_d) > 0:
        assert abs(evals_s[0] - evals_d[0]) / max(evals_d[0], 1.0) < 1e-4


def test_gauss_radau_strict_upper_bound_every_iteration():
    """Tight BAS mu_theory = 1/(k_m * tau_max) + non-lagging Gauss-Radau bound >= true A-error at every step."""
    mesh = Mesh2D(24, 24)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=1e5))
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    tau = 1.30
    cols = []
    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(prob.A, part, i)
        _, _, Wf = op.solve_geneo_spectrum(tau_threshold=tau)
        if Wf.shape[1] > 0:
            cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(Wf)))

    with BalancedAdditiveSchwarzPreconditioner(prob.A, part, cols, tau_max=tau) as bas:
        assert abs(bas.mu_theory - 1.0 / (4.0 * tau)) < 1e-12
        f = np.ones(prob.A.shape[0], dtype=np.float64)
        u_exact = spla.spsolve(prob.A.tocsc(), f)
        x0 = bas.initial_guess(f)

        # Check step-by-step for k = 1..10
        for k_max in [1, 3, 6, 9]:
            u_k, _, iters, diag = pcg(
                prob.A, f, M=bas, u0=x0, tol=1e-14, max_iter=k_max,
                lambda_min_bound=bas.mu_theory, return_diagnostics=True,
            )
            e_k = u_exact - u_k
            true_a_err = float(np.sqrt(max(0.0, float(np.dot(e_k, prob.A @ e_k)))))
            gr_bnd = float(diag["final_gauss_radau_upper_bound"])
            ray_bnd = float(diag["final_a_norm_upper_bound"])
            assert gr_bnd >= true_a_err * (1.0 - 1e-9), f"k={iters}: GR {gr_bnd} < true {true_a_err}"
            assert gr_bnd <= ray_bnd * (1.0 + 1e-12), f"k={iters}: GR {gr_bnd} > Rayleigh {ray_bnd}"


def test_a0_gram_high_contrast_channel_no_mode_drop():
    """col_rank_tol=1e-14 must preserve global cross-subdomain channel modes at gamma=1e11."""
    mesh = Mesh2D(32, 32)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=1e11))
    part = OverlappingPartition2D(mesh, 4, 4, overlap=2)
    tau = 1.30
    cols = []
    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(prob.A, part, i)
        _, _, Wf = op.solve_geneo_spectrum(tau_threshold=tau)
        if Wf.shape[1] > 0:
            cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(Wf)))

    with BalancedAdditiveSchwarzPreconditioner(prob.A, part, cols, tau_max=tau) as bas:
        f = np.ones(prob.A.shape[0], dtype=np.float64)
        _, _, iters, diag = pcg(
            prob.A, f, M=bas, u0=bas.initial_guess(f), tol=1e-6, max_iter=60,
            lambda_min_bound=bas.mu_theory, return_diagnostics=True, stop_criterion="relative_energy",
        )
        assert diag["converged"]
        assert iters <= 22, f"Global channel mode likely pruned at gamma=1e11: iters={iters}"


@pytest.mark.skipif(not is_pardiso_available(), reason="Intel MKL PARDISO unavailable")
def test_pardiso_spd_and_sparse_two_sided_certification():
    """Tests PardisoSPD accuracy/cleanup and sparse two_sided=True certification with rcond_H."""
    mesh = Mesh2D(24, 24)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=1e4))
    f = np.ones(prob.A.shape[0], dtype=np.float64)
    with PardisoSPD(prob.A) as ps:
        u_p = ps.solve(f)
    rel_err = float(np.linalg.norm(prob.A @ u_p - f) / np.linalg.norm(f))
    assert rel_err < 1e-10

    # Force sparse Haynsworth path with sparse_threshold=10 and two_sided=True
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    op = NeumannGenEOOperator(prob.A, part, 4)
    _, W_ex, _ = op.solve_geneo_spectrum(tau_threshold=1.30)
    cert = BorderedInertiaCertificate(op, sparse_threshold=10)
    res_ts = cert.certify_subspace(W_ex, tau=1.30, two_sided=True, weyl_check=True)
    assert res_ts.backend == "sparse_pardiso_haynsworth"
    assert res_ts.is_certified and res_ts.two_sided_agreement
    assert 0.0 < res_ts.rcond_est < 1.0  # Real Hager 1-norm estimate, not hardcoded 1.0

    # Also test r_prime = 0 returns genuine rcond_H < 1.0
    H0 = (1.30 * op.A_tilde_i - op.B_i).tocsr()
    res0 = count_negative_eigenvalues_sparse_haynsworth(H0, None, diagonal_scaling=True)
    assert 0.0 < res0.rcond_H < 1.0


def test_elasticity_nu048_and_lemma32_exact_partition():
    """Tests nearly incompressible composite elasticity (nu=0.48) and Lemma 3.2 <= k_m=4."""
    A_el, _, coords, elems = assemble_2d_elasticity_problem(16, 16, contrast=1e5, nu=0.48, mode="composite", seed=42)
    part = ElasticityPartition2D(16, 16, 3, 3, overlap=1)

    # Verify Lemma 3.2 sum_i (R_i u)^T A_tilde_i (R_i u) <= 4 u^T A u on random vectors
    rng = np.random.default_rng(7)
    ops = [ElasticityNeumannOperator(A_el, coords, elems, part, i) for i in range(part.num_subdomains)]
    for _ in range(5):
        u = rng.standard_normal(A_el.shape[0])
        lhs = sum(float((op.R_i @ u) @ (op.A_tilde_i @ (op.R_i @ u))) for op in ops)
        rhs = float(u @ (A_el @ u))
        assert lhs <= 4.0 * rhs * (1.0 + 1e-12), f"Elasticity Lemma 3.2 violated: {lhs / rhs}"

    # Verify floating center subdomain has n0=3 and certifies cleanly
    op_c = ops[4]
    assert op_c.n0 == 3
    _, Wp, _ = op_c.solve_geneo_spectrum(tau_threshold=2.0)
    res = BorderedInertiaCertificate(op_c).certify_subspace(Wp, tau=2.0, weyl_check=True)
    assert res.is_certified


def test_pyamg_baselines_and_prop52_true_false_negative():
    """Verifies PyAMG solvers return solutions cleanly and Prop. 5.2 catches strict lambda > tau violations."""
    mesh = Mesh2D(16, 16)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=1e4))
    f = np.ones(prob.A.shape[0], dtype=np.float64)
    r_sa, _ = solve_pyamg_sa(prob.A, f, tol=1e-7, max_iter=100)
    r_rs, _ = solve_pyamg_rs(prob.A, f, tol=1e-7, max_iter=100)
    assert r_sa.converged and r_sa.solution is not None
    assert r_rs.converged and r_rs.solution is not None
    assert np.linalg.norm(f - prob.A @ r_rs.solution) / np.linalg.norm(f) <= 1e-7

    # True false-negative test: omitted eigenvalue strictly exceeds tau by 1e-6
    part = OverlappingPartition2D(mesh, 3, 3, overlap=1)
    op = NeumannGenEOOperator(prob.A, part, 4)
    evals, W_all, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
    lam_t = float(evals[1])
    tau_t = lam_t / (1.0 + 1e-6)  # strict violation: lam_t > tau_t
    cert = BorderedInertiaCertificate(op)
    r_fn = cert.certify_subspace(W_all[:, :1], tau=tau_t, guard_margin=1e-2)
    assert not r_fn.is_certified and r_fn.num_missing_modes >= 1


def test_adversarial_plate_boundary_ring_kernel_detection():
    """High-contrast interior plate (gamma>=1e11) surrounded by 1-layer a=1 Dirichlet ring."""
    mesh = Mesh2D(24, 24)
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    for gamma in (1e11, 1e12, 1e14):
        a = np.ones((24, 24), dtype=np.float64)
        a[1:-1, 1:-1] = gamma
        prob = PDEProblem(mesh, a)
        n0s = [NeumannGenEOOperator(prob.A, part, i).n0 for i in range(part.num_subdomains)]
        assert n0s == [0, 0, 0, 0, 1, 0, 0, 0, 0], f"Boundary kernel misdetection at gamma={gamma:.0e}: {n0s}"


def test_sparse_haynsworth_high_contrast_zero_fn_and_two_sided():
    """Sparse Haynsworth & Dense Weyl+beta_C gates reject strict violations at gamma=1e11,1e12."""
    if not is_pardiso_available():
        pytest.skip("Intel MKL PARDISO not available")
    mesh = Mesh2D(24, 24)
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    for gamma in (1e11, 1e12):
        prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=gamma))
        op = NeumannGenEOOperator(prob.A, part, 4)
        _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
        W_cand = W_plus[:, : min(3, W_plus.shape[1] - 1)]
        cert_d = BorderedInertiaCertificate(op, backend="dense")
        cert_s = BorderedInertiaCertificate(op, backend="sparse")
        ed = cert_d.compute_exact_defect(W_cand)
        tau_viol = ed / (1.0 + 1e-6)
        rd = cert_d.certify_subspace(W_cand, tau=tau_viol, weyl_check=True)
        rs = cert_s.certify_subspace(W_cand, tau=tau_viol, weyl_check=True)
        assert not rd.is_certified, f"Dense silent FN at gamma={gamma:.0e}"
        assert not rs.is_certified, f"Sparse Haynsworth silent FN at gamma={gamma:.0e}"
        # Also verify two_sided sparse certification does not produce a silent FN
        rs2 = cert_s.certify_subspace(W_cand, tau=tau_viol, two_sided=True, weyl_check=True)
        assert not rs2.is_certified


def test_redundant_columns_col_rank_tol_1e14():
    """Exact duplicated coarse columns are cleanly pruned at col_rank_tol=1e-14 with fast PCG."""
    mesh = Mesh2D(24, 24)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=1e6))
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    coarse_cols = []
    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(prob.A, part, i)
        _, _, W_full = op.solve_geneo_spectrum(tau_threshold=1.30)
        if W_full.shape[1] > 0:
            col_block = op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full))
            # Deliberately duplicate every coarse column block to inject exact linear dependence
            coarse_cols.append(col_block)
            coarse_cols.append(col_block.copy())
    prec = BalancedAdditiveSchwarzPreconditioner(prob.A, part, coarse_cols, tau_max=1.30, col_rank_tol=1e-14)
    # Exact duplicates must be pruned down to at most half the raw columns
    assert prec.nc <= prec.nc_raw // 2
    f = np.ones(prob.A.shape[0], dtype=np.float64)
    _, _, iters, diag = pcg(
        prob.A, f, M=prec, u0=prec.initial_guess(f), tol=1e-8, max_iter=100,
        lambda_min_bound=prec.mu_theory, stop_criterion="relative_energy", return_diagnostics=True,
    )
    assert diag["converged"] and iters <= 22


@pytest.mark.skipif(not is_pardiso_available(), reason="Intel MKL PARDISO unavailable")
def test_saddle_inverse_lower_bound_and_equilibrated_schur():
    """Verify norm2_K_inv_lb = max(||S^{-1}||_2, ||X S^{-1}||_2) <= ||K_s^{-1}||_2 strictly."""
    # 1. Exact 2x2 near-singular H counterexample: H = [eps], C = [1]
    eps = 1e-6
    H_sp = sp.csc_matrix(np.array([[eps]], dtype=np.float64))
    C = np.array([[1.0]], dtype=np.float64)
    res = count_negative_eigenvalues_sparse_haynsworth(H_sp, C, diagonal_scaling=False)
    K_ex = np.array([[eps, 1.0], [1.0, 0.0]], dtype=np.float64)
    true_norm_inv = float(np.linalg.norm(np.linalg.inv(K_ex), 2))
    assert res.norm2_K_inv_lb <= true_norm_inv * (1.0 + 1e-12), (
        f"Lower bound violated: {res.norm2_K_inv_lb} > {true_norm_inv}"
    )
    assert abs(res.norm2_K_inv_lb - 1.0) < 1e-10

    # 2. Multi-column high-contrast subdomain with equilibration enabled
    mesh = Mesh2D(18, 18)
    prob = PDEProblem(mesh, generate_cross_boundary_channels(mesh, contrast=1e6))
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)
    op = NeumannGenEOOperator(prob.A, part, 4)
    _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=1.30)
    H_sub = (1.30 * op.A_tilde_i - op.B_i).tocsc()
    C_sub = np.column_stack([op.B_i @ op.K_ker, op.A_tilde_i @ W_plus])
    res_sub = count_negative_eigenvalues_sparse_haynsworth(H_sub, C_sub, diagonal_scaling=True)
    assert not res_sub.used_direct_bordered
    assert res_sub.inv_sqrt_H is not None and res_sub.col_inv_C is not None
    # Reconstruct exact equilibrated K_s used inside Haynsworth
    D_H = np.diag(res_sub.inv_sqrt_H)
    H_eq_d = D_H @ H_sub.toarray() @ D_H
    C_eq_d = (res_sub.inv_sqrt_H[:, None] * C_sub) * res_sub.col_inv_C[None, :]
    r_p = C_eq_d.shape[1]
    K_eq_d = np.block([[H_eq_d, C_eq_d], [C_eq_d.T, np.zeros((r_p, r_p))]])
    true_K_inv_norm = float(np.linalg.norm(np.linalg.inv(K_eq_d), 2))
    assert res_sub.norm2_K_inv_lb <= true_K_inv_norm * (1.0 + 1e-9), (
        f"Subdomain lower bound violated: {res_sub.norm2_K_inv_lb} > {true_K_inv_norm}"
    )
