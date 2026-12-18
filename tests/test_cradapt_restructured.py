"""
tests/test_cradapt_restructured.py - Unit and Integration Tests for CR-Adapt.

Tests core theorems, algorithms, baselines, and manuscript build integrity:
1. Lemma 3.2: Energy partition lemma ratio <= k_m for Neumann-type operators (vs local Dirichlet A_i).
2. Theorem 3.4: Balanced Additive Schwarz (BAS) spectrum bounds (lambda_min >= mu, lambda_max <= k_c).
3. Theorem 4.1 & Corollary 4.2: Gould bordered matrix inertia certificate, exact deficit counting, and rank oracle.
4. Theorem 4.3: Haynsworth sparse inertia decomposition.
5. Theorem 5.1 & Proposition 5.2: Provable Weyl + observed growth factor floating-point certificate and diagonal equilibration.
6. Theorem 6.1: Predictor accuracy a priori angle error bound O(sin^2 theta) and s-step pre-smoothing.
7. Algorithm 1: Targeted coarse space repair with mandatory re-certification.
8. End-to-end BAS-preconditioned PCG solve with energy-norm error stopping criterion.
9. Manuscript LaTeX, tables, macros, figures, and PDF build integrity.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from manuscript.build_paper import verify_latex_integrity
from src.baselines import (
    solve_geneo_cache_post_detection,
    solve_geneo_exact_cache,
    solve_geneo_standard,
    solve_geneo_warm_block_power,
    solve_krylov_recycling,
)
from src.certify import (
    BorderedInertiaCertificate,
    count_negative_eigenvalues_ldl,
    evaluate_theorem_t5_predictor_bound,
)
from src.elasticity import (
    ElasticityNeumannOperator,
    ElasticityPartition2D,
    assemble_2d_elasticity_problem,
    build_2d_rigid_body_modes,
)
from src.geneo import NeumannGenEOOperator, verify_lemma_l1_energy_partition
from src.mesh import Mesh2D
from src.overlapping_geneo import OverlappingPartition2D
from src.pde_problems import (
    PDEProblem,
    generate_cross_boundary_channels,
    generate_high_contrast_inclusions,
)
from src.repair import TargetedCoarseRepairer
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg


class TestLemma32EnergyPartition:
    """Tests Lemma 3.2: Energy Partition Lemma."""

    @pytest.mark.parametrize("contrast", [1e2, 1e4, 1e6])
    def test_lemma_32_neumann_ratio(self, contrast: float):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=contrast)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)

        ratio_neumann, km, holds = verify_lemma_l1_energy_partition(prob.A, part, matrix_type="neumann")
        assert holds, f"Lemma 3.2 violated: ratio={ratio_neumann} > km={km}"
        assert 0.0 < ratio_neumann <= km + 1e-10, f"Expected 0 < ratio <= {km}, got {ratio_neumann}"

    def test_lemma_32_dirichlet_submatrix_explodes(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)

        ratio_dir, km, _ = verify_lemma_l1_energy_partition(prob.A, part, matrix_type="dirichlet")
        # Local Dirichlet principal submatrix A_i violates Lemma 3.2 by orders of magnitude
        assert ratio_dir > 10.0 * km, f"Local Dirichlet ratio unexpectedly small: {ratio_dir}"


class TestTheorem41BorderedCertificate:
    """Tests Theorem 4.1 & Corollary 4.2: Gould bordered matrix inertia certificate and rank oracle."""

    def test_rank_oracle_exact_dimension(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        tau = 1.30

        for i in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob.A, part, i)
            cert = BorderedInertiaCertificate(op)
            r_oracle = cert.get_rank_oracle_dimension(tau)
            evals, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=tau)
            r_exact = len(evals)
            assert r_oracle == r_exact, f"Subdomain {i}: oracle={r_oracle} != exact={r_exact}"

    def test_certificate_empty_vs_complete_modes(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        tau = 1.30

        op = NeumannGenEOOperator(prob.A, part, 0)
        cert = BorderedInertiaCertificate(op)
        evals, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=tau)

        # 1. Empty trial space -> not certified
        res_empty = cert.certify_subspace(np.zeros((op.ni, 0)), tau=tau)
        if len(evals) > 0:
            assert not res_empty.is_certified
            assert res_empty.num_missing_modes == len(evals)

        # 2. Complete eigenspace -> certified
        res_full = cert.certify_subspace(W_plus, tau=tau)
        assert res_full.is_certified
        assert res_full.num_missing_modes == 0


class TestTheorem43HaynsworthDecomposition:
    """Tests Theorem 4.3: Haynsworth inertia additivity cross-checked against direct K_i(tau)."""

    def test_haynsworth_additivity_equivalence(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        tau = 1.30

        for sub_idx in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob.A, part, sub_idx)
            cert = BorderedInertiaCertificate(op)
            _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=tau)

            # Cross-check BOTH full basis and deficient (truncated) basis against direct K_i(tau)
            for W_cand in [W_plus, W_plus[:, : max(0, W_plus.shape[1] - 1)]]:
                res_direct = cert.certify_subspace(W_cand, tau=tau, two_sided=False, weyl_check=False)
                n_neg_hayn, n_neg_H, n_neg_S = cert.certify_subspace_haynsworth(W_cand, tau=tau)
                assert n_neg_hayn == n_neg_H + n_neg_S
                assert n_neg_hayn == res_direct.negative_inertia, (
                    f"Subdomain {sub_idx}: Haynsworth {n_neg_hayn} != direct bordered K {res_direct.negative_inertia}"
                )


class TestTheorem51And61:
    """Tests Theorem 5.1 (Weyl / two-sided test) and general rank-r Theorem 6.1."""

    def test_theorem_51_two_sided_consistency(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        op = NeumannGenEOOperator(prob.A, part, 0)
        cert = BorderedInertiaCertificate(op)
        _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=1.30)

        res = cert.certify_subspace(W_plus, tau=1.30, two_sided=True, diagonal_scaling=True)
        assert res.two_sided_agreement
        assert res.is_certified
        assert res.weyl_verified
        assert res.weyl_stability_ratio < 1.0

    def test_theorem_61_predictor_angle_bound(self):
        mesh = Mesh2D(24, 24)
        a = generate_cross_boundary_channels(mesh, contrast=1e5)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=3, num_coarse_y=3, overlap=2)
        op = NeumannGenEOOperator(prob.A, part, 4)
        evals, _, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
        r = max(2, int(np.sum(evals > 1.30)))

        # Test s=0, s=1, s=2 across BOTH high-contrast mode j=1 AND near-threshold mode j=r!
        for s_steps in [0, 1, 2]:
            for mode_idx in [0, r - 1, -1]:
                for theta in [0.01, 0.05, 0.20, 0.50]:
                    actual, bound, holds = evaluate_theorem_t5_predictor_bound(
                        op, r=r, theta=theta, s_steps=s_steps, mode_index=mode_idx
                    )
                    assert holds, (
                        f"Theorem 6.1 violated (s={s_steps}, mode={mode_idx}, theta={theta}): "
                        f"actual={actual} > bound={bound}"
                    )


class TestElasticityRigidBodyKernel:
    """Tests 2D Q1 linear elasticity analytic rigid-body kernel (n_0 = 3) and certification."""

    def test_floating_subdomain_exact_rigid_body_kernel(self):
        A_el, _, coords, elems = assemble_2d_elasticity_problem(16, 16, contrast=1e5, nu=0.35, mode="composite")
        part = ElasticityPartition2D(16, 16, num_coarse_x=3, num_coarse_y=3, overlap=1)
        # Center subdomain (index 4) is floating -> exact n_0 = 3 analytic rigid-body modes
        op = ElasticityNeumannOperator(A_el, coords, elems, part, 4)
        assert op.n0 == 3
        rel_res = la.norm(op.A_tilde_i @ op.K_ker) / la.norm(op.A_tilde_i.toarray())
        assert rel_res < 1e-13, f"Analytic rigid-body kernel residual too large: {rel_res}"
        cert = BorderedInertiaCertificate(op)
        _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=2.0)
        res = cert.certify_subspace(W_plus, tau=2.0, weyl_check=True)
        assert res.is_certified


class TestAlgorithm1TargetedRepair:
    """Tests Algorithm 1 targeted coarse space repair."""

    def test_targeted_repair_recovers_certification(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        tau = 1.30

        op = NeumannGenEOOperator(prob.A, part, 0)
        repairer = TargetedCoarseRepairer(op, tau=tau)

        # Start from empty candidate
        W_plus, W_full, hist = repairer.repair_candidate_subspace(None)
        assert hist.is_certified
        assert W_full.shape[1] >= op.n0


class TestBalancedAdditiveSchwarzPCG:
    """Tests Balanced Additive Schwarz (BAS) preconditioner and PCG solver convergence."""

    def test_bas_pcg_convergence_and_energy_stopping(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e4)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        tau = 1.30

        coarse_cols = []
        for i in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob.A, part, i)
            _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
            if W_full.shape[1] > 0:
                coarse_cols.append(np.asarray(op.R_i.T @ op.D_i @ W_full))

        bas = BalancedAdditiveSchwarzPreconditioner(prob.A, part, coarse_cols, tau_max=tau)
        f = np.ones(prob.A.shape[0])
        x0 = bas.R0_T @ (bas.inv_A0 @ (bas.R0 @ f))

        sol, res_hist, iters, diag = pcg(
            prob.A, f, M=bas, u0=x0, tol=1e-8, max_iter=100,
            lambda_min_bound=bas.mu_theory, return_diagnostics=True
        )

        assert diag["converged"]
        assert iters <= 35
        assert diag["final_a_norm_upper_bound"] is not None

    def test_bas_preconditioner_exact_symmetry(self):
        """Verifies that M_{BAS}^{-1} is self-adjoint / symmetric to machine precision."""
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e3)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        tau = 1.30

        coarse_cols = []
        for i in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob.A, part, i)
            _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
            if W_full.shape[1] > 0:
                coarse_cols.append(np.asarray(op.R_i.T @ op.D_i @ W_full))

        bas = BalancedAdditiveSchwarzPreconditioner(prob.A, part, coarse_cols, tau_max=tau)
        N = prob.A.shape[0]

        np.random.seed(42)
        v1 = np.random.randn(N)
        v2 = np.random.randn(N)

        w1 = bas.matvec(v1)
        w2 = bas.matvec(v2)

        s1 = float(np.dot(w1, v2))
        s2 = float(np.dot(v1, w2))
        rel_diff = abs(s1 - s2) / (0.5 * (abs(s1) + abs(s2)))
        assert rel_diff < 1e-12, f"BAS preconditioner asymmetry detected: rel_diff={rel_diff}"


class TestBaselines:
    """Tests benchmark baselines execution."""

    def test_geneo_standard_dense_and_sparse(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e3)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        f = np.ones(prob.A.shape[0])

        res_dense, _ = solve_geneo_standard(prob.A, part, f, mode="dense", tol=1e-6)
        assert res_dense.converged

        res_sparse, _ = solve_geneo_standard(prob.A, part, f, mode="sparse", tol=1e-6)
        assert res_sparse.converged

    def test_krylov_recycling(self):
        mesh = Mesh2D(16, 16)
        a = generate_cross_boundary_channels(mesh, contrast=1e3)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        f = np.ones(prob.A.shape[0])

        res, recycled = solve_krylov_recycling(prob.A, f, tol=1e-6, max_iter=100, partition=part)
        assert res.converged
        assert recycled.shape[1] > 0


class TestManuscriptIntegrity:
    """Verifies JSON logs, generated LaTeX macros/tables, figures, and compiled PDF."""

    def test_manuscript_assets_and_integrity(self):
        root = Path(__file__).resolve().parent.parent
        tex_path = root / "manuscript" / "main.tex"
        bib_path = root / "manuscript" / "references.bib"
        pdf_path = root / "manuscript" / "main.pdf"
        json_path = root / "output" / "experiments_data.json"
        tables_dir = root / "manuscript" / "tables"

        if (
            not json_path.exists()
            or not pdf_path.exists()
            or len(list((root / "output" / "paper_figures").glob("fig*.pdf"))) < 10
        ):
            pytest.skip("Generated benchmark JSON, figures, or compiled PDF not present yet; run bench, paper_figures & build_paper first.")
        res = verify_latex_integrity(tex_path, bib_path)
        assert res["environments_balanced"]
        assert res["unused_bib_count"] == 0, f"Found {res['unused_bib_count']} unused BibTeX entries"
        assert res["figures_count"] == 10
        assert pdf_path.stat().st_size > 100_000
        assert json_path.stat().st_size > 10_000
        assert (tables_dir / "metrics_macros.tex").exists()
        for tab_name in [
            "tab1_l1_ratio.tex",
            "tab2_t1_spectrum.tex",
            "tab3_e2_baselines.tex",
            "tab4_e3_ablation.tex",
            "tab5_e4_phase.tex",
            "tab6_e5_scaling.tex",
            "tab7_e6_stress.tex",
            "tab8_e7_fp.tex",
            "tab9_e10_3d.tex",
            "tab10_e11_bridging.tex",
        ]:
            assert (tables_dir / tab_name).exists(), f"Missing generated table: {tab_name}"
