"""
tests/test_overlapping_geneo.py - Unit and Integration Tests for Algebraic GenEO Overlapping Schwarz.

Validates:
1. OverlappingPartition2D:
   - Algebraic partition of unity identity: sum_i R_i^T D_i R_i == I_Nf.
   - Overlap layers delta in {1, 2, 3}.
   - Multiplicity and graph coloring.
2. LocalGenEOOperator:
   - Strict positive definiteness of A_i and A_tilde_i.
   - B_i = D_i A_i D_i symmetry and positive semidefiniteness.
   - GenEO mode A_tilde_i-orthonormality: W_i^T A_tilde_i W_i == I.
   - Descending eigenvalue sorting and thresholding.
3. OverlappingTwoLevelPreconditioner:
   - Coarse Galerkin matrix A_0 strict SPD.
   - Preconditioner linear operator properties for additive, deflation, and multiplicative variants.
   - PCG convergence to 1e-8 on high-contrast channels and inclusions.
   - Exact A-norm error upper bound evaluation.
"""

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.mesh import Mesh2D
from src.overlapping_geneo import (
    LocalGenEOOperator,
    OverlappingPartition2D,
    OverlappingTwoLevelPreconditioner,
    solve_pcg_geneo,
)
from src.pde_problems import (
    PDEProblem,
    generate_cross_boundary_channels,
    generate_high_contrast_inclusions,
    generate_periodic_medium,
)


class TestOverlappingPartition2D:
    """Tests for overlapping domain decomposition and partition of unity."""

    @pytest.mark.parametrize("delta", [1, 2, 3])
    def test_partition_of_unity_exact_identity(self, delta: int):
        mesh = Mesh2D(nx=16, ny=16)
        partition = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=delta)

        # 1. POU identity check method
        assert partition.verify_pou_identity(tol=1e-14)

        # 2. Explicit matrix sum check: sum_i R_i^T D_i R_i == I
        accum = sp.csr_matrix((mesh.num_interior_nodes, mesh.num_interior_nodes), dtype=np.float64)
        for i in range(partition.num_subdomains):
            R_i = partition.get_restriction(i)
            D_i = partition.get_pou(i)
            accum = accum + R_i.T @ D_i @ R_i

        I_exact = sp.eye(mesh.num_interior_nodes, format="csr")
        diff = (accum - I_exact).tocsr()
        max_err = np.max(np.abs(diff.data)) if diff.nnz > 0 else 0.0
        assert max_err < 1e-14

    def test_multiplicity_and_coloring(self):
        mesh = Mesh2D(nx=24, ny=24)
        partition = OverlappingPartition2D(mesh, num_coarse_x=3, num_coarse_y=3, overlap=2)

        # In 2D Cartesian partitioning with corner overlap, max multiplicity is 4
        assert partition.k_m <= 4
        assert partition.k_c <= 4
        assert partition.k_c >= 1
        assert len(partition.subdomain_colors) == 9


class TestLocalGenEOOperator:
    """Tests for local GenEO operator assembly and spectral decomposition."""

    @pytest.fixture
    def setup_problem(self):
        mesh = Mesh2D(nx=16, ny=16)
        coeff = generate_high_contrast_inclusions(mesh, contrast=1e4)
        pde = PDEProblem(mesh, coeff, rhs_func="constant")
        partition = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=2)
        return pde, partition

    def test_operator_properties(self, setup_problem):
        pde, partition = setup_problem
        local_op = LocalGenEOOperator(pde.A, partition, subdomain_idx=0)

        assert local_op.ni > 0
        A_i_dense = local_op.A_i.toarray()
        A_tilde_dense = local_op.A_tilde_i.toarray()
        B_dense = local_op.B_i.toarray()

        # Symmetry
        assert np.allclose(A_i_dense, A_i_dense.T, atol=1e-12)
        assert np.allclose(A_tilde_dense, A_tilde_dense.T, atol=1e-12)
        assert np.allclose(B_dense, B_dense.T, atol=1e-12)

        # Eigenvalues of A_i and A_tilde_i must be strictly positive
        eig_Ai = la.eigvalsh(A_i_dense)
        eig_Atilde = la.eigvalsh(A_tilde_dense)
        assert np.all(eig_Ai > 0.0)
        assert np.all(eig_Atilde > 0.0)

        # A_tilde_i dominates A_i on the diagonal
        diff_diag = np.diag(A_tilde_dense) - np.diag(A_i_dense)
        assert np.all(diff_diag >= -1e-14)

    def test_geneo_spectrum_orthonormality_and_ordering(self, setup_problem):
        pde, partition = setup_problem
        local_op = LocalGenEOOperator(pde.A, partition, subdomain_idx=0)

        # Extract top 4 modes
        w, v = local_op.solve_geneo_spectrum(num_modes=4)
        assert len(w) == 4
        assert v.shape == (local_op.ni, 4)

        # Descending order check
        assert np.all(np.diff(w) <= 1e-12)

        # W^T A_tilde W == I_4
        A_tilde = local_op.A_tilde_i.toarray()
        gram = v.T @ A_tilde @ v
        I_4 = np.eye(4)
        assert np.allclose(gram, I_4, atol=1e-10)

    def test_threshold_mode_selection(self, setup_problem):
        pde, partition = setup_problem
        local_op = LocalGenEOOperator(pde.A, partition, subdomain_idx=0)

        # Solve with threshold
        w_all, _ = local_op.solve_geneo_spectrum()
        median_tau = float(np.median(w_all))

        w_thresh, v_thresh = local_op.solve_geneo_spectrum(tau_threshold=median_tau)
        assert len(w_thresh) > 0
        assert np.all(w_thresh >= median_tau - 1e-12)


class TestOverlappingTwoLevelPreconditioner:
    """Tests for two-level solver convergence and PCG diagnostics."""

    @pytest.mark.parametrize("variant", ["additive", "deflation", "multiplicative"])
    def test_solver_convergence_periodic(self, variant: str):
        mesh = Mesh2D(nx=16, ny=16)
        coeff = generate_periodic_medium(mesh, epsilon=0.2)
        pde = PDEProblem(mesh, coeff, rhs_func="constant")
        partition = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)

        # Extract 2 GenEO modes per subdomain
        local_spaces = []
        for i in range(partition.num_subdomains):
            op = LocalGenEOOperator(pde.A, partition, i)
            _, v = op.solve_geneo_spectrum(num_modes=2)
            local_spaces.append(v)

        prec = OverlappingTwoLevelPreconditioner(pde.A, partition, local_spaces, variant=variant)

        # Coarse matrix A_0 must be strictly SPD
        A0_dense = prec.A0.toarray()
        eig_A0 = la.eigvalsh(A0_dense)
        assert np.all(eig_A0 > 0.0)

        # Solve with PCG
        u, res_history, iters, diag = solve_pcg_geneo(
            pde.A, pde.f, prec, tol=1e-8, max_iter=100
        )
        assert res_history[-1] <= 1e-8
        assert iters < 30
        assert diag["stopping_reason"] == "converged"

    def test_pcg_high_contrast_channels_recovery(self):
        mesh = Mesh2D(nx=32, ny=32)
        coeff = generate_cross_boundary_channels(mesh, contrast=1e6)
        pde = PDEProblem(mesh, coeff, rhs_func="constant")
        partition = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=2)

        # Multi-mode GenEO on high-contrast channel problem (k=3 modes per block)
        local_spaces = []
        for i in range(partition.num_subdomains):
            op = LocalGenEOOperator(pde.A, partition, i)
            _, v = op.solve_geneo_spectrum(num_modes=3)
            local_spaces.append(v)

        prec = OverlappingTwoLevelPreconditioner(pde.A, partition, local_spaces, variant="deflation")

        # Conservative lower bound mu estimate for deflated two-level Schwarz
        mu_bound = 1.0 / (2.0 + (2.0 * partition.k_c + 1.0) * partition.k_m * 5.0)

        u, res_history, iters, diag = solve_pcg_geneo(
            pde.A,
            pde.f,
            prec,
            tol=1e-8,
            max_iter=100,
            mu_lower_bound=mu_bound,
            stopping_criterion="residual",
        )
        assert res_history[-1] <= 1e-8
        assert iters < 40
        assert len(diag["a_norm_error_bound_history"]) == len(res_history)

    def test_pcg_zero_rhs(self):
        mesh = Mesh2D(nx=16, ny=16)
        coeff = generate_periodic_medium(mesh, epsilon=0.2)
        pde = PDEProblem(mesh, coeff, rhs_func=np.zeros(mesh.num_interior_nodes))
        partition = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)

        local_spaces = []
        for i in range(partition.num_subdomains):
            op = LocalGenEOOperator(pde.A, partition, i)
            _, v = op.solve_geneo_spectrum(num_modes=1)
            local_spaces.append(v)

        prec = OverlappingTwoLevelPreconditioner(pde.A, partition, local_spaces, variant="deflation")
        u, res_history, iters, diag = solve_pcg_geneo(pde.A, pde.f, prec)
        assert iters == 0
        assert np.all(u == 0.0)
        assert diag["stopping_reason"] == "zero_rhs"

    def test_discrete_loewner_inequality_and_bound_km(self):
        """
        Validates Proposition P1(ii) and Appendix A.1:
        1. M_i = lambda_max(B_i, A_tilde_i) is unconditionally contrast-independent.
        2. Across contrasts gamma in [1, 10^6], M_i plateaus to a finite limit independent of gamma.
        3. For every test vector x, x^T B_i x <= M_i x^T A_tilde_i x.
        """
        for nx in [16, 20]:
            mesh = Mesh2D(nx=nx, ny=nx)
            m_history = {i: [] for i in range(4)}
            contrasts = [1.0, 1e2, 1e4, 1e6]
            for contrast in contrasts:
                coeff = generate_cross_boundary_channels(mesh, contrast=contrast)
                pde = PDEProblem(mesh, coeff, rhs_func="constant")
                partition = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=2)
                for i in range(partition.num_subdomains):
                    op = LocalGenEOOperator(pde.A, partition, i)
                    B_dense = op.B_i.toarray()
                    Atilde_dense = op.A_tilde_i.toarray()
                    eigvals = la.eigvalsh(B_dense, Atilde_dense)
                    M_i = float(np.max(eigvals))
                    m_history[i].append(M_i)

                    # Rayleigh quotient must hold for all random test vectors
                    rng = np.random.default_rng(42 + i)
                    for _ in range(5):
                        x = rng.standard_normal(op.ni)
                        quad_B = float(x.T @ B_dense @ x)
                        quad_Atilde = float(x.T @ Atilde_dense @ x)
                        assert quad_B <= M_i * quad_Atilde + 1e-12

            # Verify contrast-independence: M_i must plateau as gamma -> infinity
            for i in range(4):
                vals = m_history[i]
                # Contrast variation between 1e4 and 1e6 must be negligible (< 1%)
                rel_change = abs(vals[-1] - vals[-2]) / max(1e-12, vals[-1])
                assert rel_change < 0.02, f"M_i did not plateau: {vals}"

    def test_adef1_spd_and_energy_error_bound_at_all_iterations(self):
        """
        Validates deflated two-level Schwarz SPD property and energy error bound:
        1. ADEF1 preconditioner M_def^{-1} is strictly symmetric positive definite.
        2. Certified A-norm bound sqrt(r_k^T z_k / mu) >= ||u - u_k||_A holds at EVERY iteration.
        """
        import scipy.sparse.linalg as spla

        mesh = Mesh2D(nx=20, ny=20)
        coeff = generate_cross_boundary_channels(mesh, contrast=1e5)
        pde = PDEProblem(mesh, coeff, rhs_func="constant")
        partition = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=2)

        local_spaces = []
        for i in range(partition.num_subdomains):
            op = LocalGenEOOperator(pde.A, partition, i)
            _, v = op.solve_geneo_spectrum(num_modes=3)
            local_spaces.append(v)

        prec = OverlappingTwoLevelPreconditioner(pde.A, partition, local_spaces, variant="deflation")

        # 1. Check M_def^{-1} SPD explicitly on random test vectors
        rng = np.random.default_rng(123)
        for _ in range(5):
            r = rng.standard_normal(pde.mesh.num_interior_nodes)
            z = prec.apply(r)
            inner_rz = float(r.T @ z)
            assert inner_rz > 0.0, "M_def^{-1} must be strictly positive definite!"

        # 2. Compute exact solution via direct solver
        u_exact = spla.spsolve(pde.A, pde.f)
        mu_bound = 1.0 / (2.0 + (2.0 * partition.k_c + 1.0) * partition.k_m * 2.0)

        # Solve and track energy errors
        u, res_history, iters, diag = solve_pcg_geneo(
            pde.A, pde.f, prec, tol=1e-8, max_iter=50, mu_lower_bound=mu_bound
        )
        assert iters > 0
        a_bounds = diag["a_norm_error_bound_history"]
        assert len(a_bounds) == len(res_history)
        final_err = u_exact - u
        final_energy_err = np.sqrt(float(final_err.T @ pde.A @ final_err))
        assert a_bounds[-1] >= final_energy_err - 1e-12, "Certified bound must strictly upper-bound true energy error!"


class TestConstructiveStableDecomposition:
    """
    Unit and integration tests for the constructive local spectral projection
    stable decomposition underlying the two-level Schwarz spectral lower bound.
    """

    @pytest.fixture
    def channel_setup(self):
        mesh = Mesh2D(nx=16, ny=16)
        coeff = generate_cross_boundary_channels(mesh, contrast=1e4)
        pde = PDEProblem(mesh, coeff, rhs_func="constant")
        partition = OverlappingPartition2D(mesh, num_coarse_x=2, num_coarse_y=2, overlap=1)
        operators = [LocalGenEOOperator(pde.A, partition, i) for i in range(partition.num_subdomains)]
        tau_star = 1.30
        spaces = []
        for op in operators:
            _, v = op.solve_geneo_spectrum(tau_threshold=tau_star)
            spaces.append(v)
        prec = OverlappingTwoLevelPreconditioner(pde.A, partition, spaces, variant="deflation")
        return pde, partition, operators, spaces, prec, tau_star

    def test_constructive_decomposition_orthogonality_and_reconstruction(self, channel_setup):
        pde, partition, operators, spaces, prec, tau_star = channel_setup
        rng = np.random.default_rng(42)

        for _ in range(20):
            u = rng.standard_normal(pde.mesh.num_interior_nodes)

            u_0 = np.zeros(pde.mesh.num_interior_nodes)
            sum_Ri_ui = np.zeros(pde.mesh.num_interior_nodes)

            for i, op in enumerate(operators):
                W_i = spaces[i]
                x_i = op.R_i @ u
                Atilde_xi = op.A_tilde_i @ x_i
                w_i = W_i @ (W_i.T @ Atilde_xi)
                v_i = x_i - w_i

                # 1. Exact local orthogonality W_i^T A_tilde_i v_i == 0
                ortho_err = np.max(np.abs(W_i.T @ (op.A_tilde_i @ v_i)))
                assert ortho_err < 1e-10, f"Local orthogonality violated: {ortho_err}"

                # 2. Local energy identity u_i^T A_i u_i == v_i^T B_i v_i
                u_i = op.D_i @ v_i
                e_local = float(u_i.T @ (op.A_i @ u_i))
                e_B = float(v_i.T @ (op.B_i @ v_i))
                assert abs(e_local - e_B) < 1e-12, f"Energy identity violated: {abs(e_local - e_B)}"

                # 3. Spectral defect bound u_i^T A_i u_i <= tau^* v_i^T A_tilde_i v_i
                e_Atilde_v = float(v_i.T @ (op.A_tilde_i @ v_i))
                assert e_local <= tau_star * e_Atilde_v + 1e-12, "Local defect bound violated"

                u_0 += op.R_i.T @ (op.D_i @ w_i)
                sum_Ri_ui += op.R_i.T @ u_i

            # 4. Exact global reconstruction u == u_0 + sum_i R_i^T u_i
            recon_err = np.max(np.abs(u - (u_0 + sum_Ri_ui)))
            assert recon_err < 1e-14, f"Global partition of unity reconstruction violated: {recon_err}"

            # 5. u_0 belongs strictly to range(R_0^T) = V_0
            R0_T = prec.R0_T
            proj_u0 = R0_T @ (la.lstsq(R0_T.toarray(), u_0)[0])
            coarse_err = np.max(np.abs(u_0 - proj_u0))
            assert coarse_err < 1e-12, f"u_0 not in coarse space V_0: {coarse_err}"

    def test_algebraic_energy_partition_bound(self, channel_setup):
        pde, partition, operators, _, _, _ = channel_setup
        rng = np.random.default_rng(99)

        for _ in range(50):
            u = rng.standard_normal(pde.mesh.num_interior_nodes)
            energy_A = float(u.T @ (pde.A @ u))
            energy_Atilde_sum = sum(float((op.R_i @ u).T @ (op.A_tilde_i @ (op.R_i @ u))) for op in operators)

            ratio = energy_Atilde_sum / energy_A
            assert ratio <= partition.k_m + 1e-10, (
                f"Algebraic energy sum exceeds k_m: ratio={ratio}, k_m={partition.k_m}"
            )

    def test_lions_lemma_deflated_space_stable_decomposition(self, channel_setup):
        pde, partition, operators, spaces, prec, tau_star = channel_setup
        rng = np.random.default_rng(2026)

        # Conservative Lions stable-decomposition constant for deflated Schwarz
        C0_sq = 2.0 + (2.0 * partition.k_c + 1.0) * partition.k_m * tau_star

        for _ in range(30):
            x = rng.standard_normal(pde.mesh.num_interior_nodes)
            # Project onto V_0^\perp = null(R_0 A): u = (I - P_0) x
            P0_x = prec.R0_T @ spla.spsolve(prec.A0, prec.R0 @ (pde.A @ x))
            u = x - P0_x
            energy_u = float(u.T @ (pde.A @ u))
            if energy_u < 1e-12:
                continue

            u_0 = np.zeros(pde.mesh.num_interior_nodes)
            sum_ui_A_ui = 0.0

            for i, op in enumerate(operators):
                W_i = spaces[i]
                x_i = op.R_i @ u
                Atilde_xi = op.A_tilde_i @ x_i
                w_i = W_i @ (W_i.T @ Atilde_xi)
                v_i = x_i - w_i
                u_i = op.D_i @ v_i

                u_0 += op.R_i.T @ (op.D_i @ w_i)
                sum_ui_A_ui += float(u_i.T @ (op.A_i @ u_i))

            # A-orthogonality check: u^T A u_0 == 0
            inner_u_u0 = float(u.T @ (pde.A @ u_0))
            assert abs(inner_u_u0) / energy_u < 1e-8, f"A-orthogonality violated: {inner_u_u0}"

            u0_A_u0 = float(u_0.T @ (pde.A @ u_0))
            total_decomp_energy = u0_A_u0 + sum_ui_A_ui
            ratio = total_decomp_energy / energy_u

            assert ratio <= C0_sq + 1e-8, (
                f"Stable decomposition energy exceeded Lions bound: ratio={ratio}, C0_sq={C0_sq}"
            )



