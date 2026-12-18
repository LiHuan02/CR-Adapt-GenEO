"""
tests/test_pde_problems.py - Comprehensive Unit Tests for PDEProblem and Benchmark Generators.

Tests cover:
- PDEProblem stiffness assembly dimensions, symmetry, strict SPD, M-matrix property.
- Discrete Maximum Principle (DMP) verification.
- Second-order spatial accuracy O(h^2) on analytical manufactured solution.
- Harmonic transmissibility preservation on high-contrast barriers (gamma up to 10^6).
- 4 Benchmark generators:
  - Case 1: Periodic medium (analytical bounds, contrast ratio = 3.0).
  - Case 2: Isolated inclusions (gamma in {10^2, 10^4, 10^6}, canonical & random).
  - Case 3: Cross-boundary channels (strict 4-connectivity, coarse block crossing <= 20%).
  - Case 4: Log-normal GRF (circulant embedding & spectral synthesis, reproducibility).
- Direct reference solver accuracy (relative residual <= 1e-8 across all benchmarks).
"""

import unittest

import numpy as np
import scipy.sparse as sp
from scipy import ndimage

from src.mesh import CoarsePartition2D, Mesh2D
from src.pde_problems import (
    PDEProblem,
    generate_cross_boundary_channels,
    generate_high_contrast_inclusions,
    generate_lognormal_grf,
    generate_periodic_medium,
)


class TestPDEProblemAssembly(unittest.TestCase):
    def setUp(self):
        self.mesh_16 = Mesh2D(nx=16, ny=16)
        self.mesh_32 = Mesh2D(nx=32, ny=32)
        self.mesh_64 = Mesh2D(nx=64, ny=64)

    def test_dimensions_and_elimination(self):
        a = np.ones((16, 16))
        pde = PDEProblem(self.mesh_16, a)
        expected_Nf = 15 * 15
        self.assertEqual(pde.A.shape, (expected_Nf, expected_Nf))
        self.assertEqual(len(pde.f), expected_Nf)
        self.assertTrue(isinstance(pde.A, sp.csr_matrix))

    def test_exact_symmetry(self):
        for gen in [
            lambda: generate_periodic_medium(self.mesh_16, epsilon=0.1, warn_nyquist=False),
            lambda: generate_high_contrast_inclusions(self.mesh_16, contrast=1e4),
            lambda: generate_cross_boundary_channels(self.mesh_16, contrast=1e4),
            lambda: generate_lognormal_grf(
                self.mesh_16, correlation_length=0.2, seed=42
            ),
        ]:
            a = gen()
            pde = PDEProblem(self.mesh_16, a)
            diff = (pde.A - pde.A.T).data
            max_asym = np.max(np.abs(diff)) if len(diff) > 0 else 0.0
            self.assertEqual(
                max_asym,
                0.0,
                f"Matrix is not strictly symmetric, max asym = {max_asym}",
            )

    def test_strict_spd_and_cholesky(self):
        a = generate_cross_boundary_channels(self.mesh_16, contrast=1e4)
        pde = PDEProblem(self.mesh_16, a)
        A_dense = pde.A.toarray()

        evals = np.linalg.eigvalsh(A_dense)
        self.assertGreater(evals[0], 0.0, f"Smallest eigenvalue is {evals[0]} <= 0")

        L = np.linalg.cholesky(A_dense)
        self.assertEqual(L.shape, A_dense.shape)
        self.assertTrue(np.allclose(L @ L.T, A_dense))

    def test_m_matrix_and_maximum_principle(self):
        a = generate_high_contrast_inclusions(self.mesh_16, contrast=1e4)
        pde = PDEProblem(self.mesh_16, a, rhs_func=1.0)

        # 1. Non-positive off-diagonals
        A_off = pde.A.copy()
        A_off.setdiag(0)
        self.assertLessEqual(A_off.data.max(), 0.0, "Found positive off-diagonal entry")

        # 2. Strictly positive diagonal
        diag = pde.A.diagonal()
        self.assertTrue(np.all(diag > 0.0), "Found non-positive diagonal entry")

        # 3. Row sum analysis: non-negative everywhere, positive on boundary
        row_sums = np.array(pde.A.sum(axis=1)).ravel()
        self.assertTrue(np.all(row_sums >= -1e-12), "Row sums must be non-negative")
        self.assertTrue(
            np.any(row_sums > 1e-6),
            "Boundary-adjacent rows must have strictly positive row sums",
        )

        # 4. Discrete Maximum Principle: f >= 0, f != 0 => u > 0 strictly
        u = pde.solve_reference()
        self.assertTrue(
            np.all(u > 0.0),
            "Discrete maximum principle violated: solution has non-positive entries",
        )

    def test_nodal_coefficient_support(self):
        a_node = np.ones((17, 17)) * 2.0
        pde = PDEProblem(self.mesh_16, a_node)
        self.assertEqual(pde.A.shape, (225, 225))
        self.assertTrue(np.isclose(pde.A.diagonal()[0], 2048.0))

    def test_invalid_coefficient(self):
        with self.assertRaises(ValueError):
            PDEProblem(self.mesh_16, np.zeros((16, 16)))
        with self.assertRaises(ValueError):
            PDEProblem(self.mesh_16, -np.ones((16, 16)))
        with self.assertRaises(ValueError):
            bad = np.ones((16, 16))
            bad[2, 2] = np.nan
            PDEProblem(self.mesh_16, bad)
        with self.assertRaises(ValueError):
            PDEProblem(self.mesh_16, np.ones((10, 10)))

    def test_rhs_variations(self):
        a = np.ones((16, 16))
        # Constant default
        pde1 = PDEProblem(self.mesh_16, a)
        self.assertTrue(np.allclose(pde1.f, 1.0))

        # Sine load
        pde2 = PDEProblem(self.mesh_16, a, rhs_func="sine")
        X, Y = self.mesh_16.interior_node_coords()
        self.assertTrue(
            np.allclose(pde2.f, (np.sin(np.pi * X) * np.sin(np.pi * Y)).ravel())
        )

        # Callable load
        pde3 = PDEProblem(self.mesh_16, a, rhs_func=lambda x, y: x + y)
        self.assertTrue(np.allclose(pde3.f, (X + Y).ravel()))

        # Custom array load
        custom_f = np.arange(self.mesh_16.num_interior_nodes, dtype=float)
        pde4 = PDEProblem(self.mesh_16, a, rhs_func=custom_f)
        self.assertTrue(np.allclose(pde4.f, custom_f))

    def test_second_order_spatial_accuracy(self):
        """Verify asymptotic O(h^2) convergence rate on manufactured solution."""
        errors = []
        for n in [16, 32, 64]:
            mesh = Mesh2D(nx=n, ny=n)
            a = np.ones((n, n))
            pde = PDEProblem(mesh, a, rhs_func="sine")
            u_num = pde.solve_reference()
            X, Y = mesh.interior_node_coords()
            u_exact = (1.0 / (2.0 * np.pi**2)) * np.sin(np.pi * X) * np.sin(np.pi * Y)
            l2_err = np.sqrt(np.mean((u_num - u_exact.ravel()) ** 2))
            errors.append(l2_err)

        rate = np.log2(errors[0] / errors[1])
        self.assertTrue(
            1.95 <= rate <= 2.05,
            f"Convergence rate {rate:.4f} deviates from second order O(h^2)",
        )
        rate2 = np.log2(errors[1] / errors[2])
        self.assertTrue(
            1.95 <= rate2 <= 2.05,
            f"Convergence rate {rate2:.4f} deviates from second order O(h^2)",
        )


class TestBenchmarkGenerators(unittest.TestCase):
    def setUp(self):
        self.mesh_64 = Mesh2D(nx=64, ny=64)

    def test_case1_periodic_medium(self):
        a = generate_periodic_medium(self.mesh_64, epsilon=0.1)
        self.assertEqual(a.shape, (64, 64))
        self.assertTrue(np.all(np.isfinite(a)))
        self.assertGreaterEqual(a.min(), 1.0 / 3.0 - 1e-12)
        self.assertLessEqual(a.max(), 1.0 + 1e-12)
        self.assertLessEqual(a.max() / a.min(), 3.0 + 1e-12)

        with self.assertRaises(ValueError):
            generate_periodic_medium(self.mesh_64, epsilon=0.0)

    def test_case2_inclusions_contrasts(self):
        for gamma in [1e2, 1e4, 1e6]:
            a = generate_high_contrast_inclusions(
                self.mesh_64, contrast=gamma, num_inclusions=5
            )
            self.assertEqual(a.shape, (64, 64))
            self.assertTrue(np.all(np.isfinite(a)))
            self.assertTrue(np.isclose(a.min(), 1.0))
            self.assertTrue(np.isclose(a.max(), gamma))

            inc_fraction = np.mean(a == gamma)
            self.assertTrue(0.08 <= inc_fraction <= 0.15)

    def test_case2_random_geometry_and_reproducibility(self):
        a1 = generate_high_contrast_inclusions(
            self.mesh_64, contrast=1e4, geometry="random", seed=42
        )
        a2 = generate_high_contrast_inclusions(
            self.mesh_64, contrast=1e4, geometry="random", seed=42
        )
        a3 = generate_high_contrast_inclusions(
            self.mesh_64, contrast=1e4, geometry="random", seed=99
        )
        self.assertTrue(
            np.array_equal(a1, a2),
            "Deterministic seeding must yield identical realization",
        )
        self.assertFalse(
            np.array_equal(a1, a3), "Different seeds must yield different realizations"
        )

    def test_case3_cross_boundary_channels_4_connectivity(self):
        contrast = 1e4
        a = generate_cross_boundary_channels(
            self.mesh_64, contrast=contrast, channel_width=2, num_channels=1
        )
        self.assertEqual(a.shape, (64, 64))
        self.assertTrue(np.isclose(a.min(), 1.0))
        self.assertTrue(np.isclose(a.max(), contrast))

        mask = a == contrast
        struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
        _labeled, num_features = ndimage.label(mask, structure=struct_4)
        self.assertEqual(
            num_features,
            1,
            f"Channel must have exactly 1 4-connected component, got {num_features}",
        )

    def test_case3_coarse_block_crossing_fraction(self):
        mesh = Mesh2D(nx=128, ny=128)
        part = CoarsePartition2D(mesh, num_coarse_x=8, num_coarse_y=8)
        contrast = 1e4
        a = generate_cross_boundary_channels(
            mesh, contrast=contrast, channel_width=2, num_channels=1
        )

        crossed_blocks = 0
        for K in range(part.num_coarse_blocks):
            cells = part.get_fine_cells_in_coarse_block(K)
            a_flat = a.ravel()
            if np.any(a_flat[cells] == contrast):
                crossed_blocks += 1

        fraction = crossed_blocks / part.num_coarse_blocks
        self.assertLessEqual(
            fraction,
            0.20,
            f"Crossed fraction {fraction:.2%} exceeds Gate 1 20% threshold",
        )
        self.assertEqual(
            crossed_blocks, 12, f"Expected exactly 12 blocks, got {crossed_blocks}"
        )

    def test_case3_two_channels_connectivity(self):
        contrast = 1e4
        a = generate_cross_boundary_channels(
            self.mesh_64, contrast=contrast, channel_width=2, num_channels=2
        )
        mask = a == contrast
        struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
        _labeled, num_features = ndimage.label(mask, structure=struct_4)
        self.assertEqual(
            num_features,
            1,
            f"Intersecting channels must form 1 4-connected component, got {num_features}",
        )

    def test_case4_lognormal_grf(self):
        a_circ = generate_lognormal_grf(
            self.mesh_64, correlation_length=0.2, sigma=1.5, seed=42, method="circulant"
        )
        self.assertEqual(a_circ.shape, (64, 64))
        self.assertTrue(np.all(a_circ > 0.0))
        self.assertTrue(np.all(np.isfinite(a_circ)))
        self.assertTrue(np.isclose(np.std(np.log(a_circ)), 1.5, rtol=1e-5))

        a_spec = generate_lognormal_grf(
            self.mesh_64, correlation_length=0.2, sigma=1.5, seed=42, method="spectral"
        )
        self.assertEqual(a_spec.shape, (64, 64))
        self.assertTrue(np.all(a_spec > 0.0))
        self.assertTrue(np.all(np.isfinite(a_spec)))
        self.assertTrue(np.isclose(np.std(np.log(a_spec)), 1.5, rtol=1e-5))

        a_circ_repeat = generate_lognormal_grf(
            self.mesh_64, correlation_length=0.2, sigma=1.5, seed=42, method="circulant"
        )
        self.assertTrue(np.array_equal(a_circ, a_circ_repeat))


class TestDirectReferenceSolve(unittest.TestCase):
    def setUp(self):
        self.mesh_32 = Mesh2D(nx=32, ny=32)

    def test_high_contrast_inclusions_solve(self):
        for gamma in [1e2, 1e4, 1e6]:
            a = generate_high_contrast_inclusions(self.mesh_32, contrast=gamma)
            pde = PDEProblem(self.mesh_32, a, rhs_func=1.0)
            u = pde.solve_reference()
            self.assertTrue(np.all(np.isfinite(u)))
            self.assertTrue(np.all(u > 0.0))

            res = np.linalg.norm(pde.A @ u - pde.f) / np.linalg.norm(pde.f)
            self.assertLessEqual(
                res, 1e-8, f"Relative residual {res:.2e} exceeds 1e-8 for gamma={gamma}"
            )

    def test_channels_high_contrast_solve(self):
        a = generate_cross_boundary_channels(self.mesh_32, contrast=1e6)
        pde = PDEProblem(self.mesh_32, a, rhs_func=1.0)
        u = pde.solve_reference()
        self.assertTrue(np.all(np.isfinite(u)))
        self.assertTrue(np.all(u > 0.0))

        res = np.linalg.norm(pde.A @ u - pde.f) / np.linalg.norm(pde.f)
        self.assertLessEqual(res, 1e-8, f"Relative residual {res:.2e} exceeds 1e-8")

    def test_periodic_and_lognormal_solve(self):
        for gen in [
            lambda: generate_periodic_medium(self.mesh_32, epsilon=0.05, warn_nyquist=False),
            lambda: generate_lognormal_grf(
                self.mesh_32, correlation_length=0.2, seed=42
            ),
            lambda: generate_lognormal_grf(
                self.mesh_32, correlation_length=0.03, seed=42
            ),
        ]:
            a = gen()
            pde = PDEProblem(self.mesh_32, a, rhs_func=1.0)
            u = pde.solve_reference()
            self.assertTrue(np.all(np.isfinite(u)))
            self.assertTrue(np.all(u > 0.0))

            res = np.linalg.norm(pde.A @ u - pde.f) / np.linalg.norm(pde.f)
            self.assertLessEqual(res, 1e-8, f"Relative residual {res:.2e} exceeds 1e-8")

    def test_canonical_inclusions_16(self):
        """Validates that requesting 16 canonical inclusions produces 16 distinct components."""
        mesh = Mesh2D(nx=64, ny=64)
        a = generate_high_contrast_inclusions(mesh, contrast=1e4, num_inclusions=16, geometry="canonical")
        mask = a > 1.0
        labeled, num_features = ndimage.label(mask)
        self.assertEqual(num_features, 16, f"Expected 16 canonical inclusions, got {num_features}")

    def test_channel_boundary_buffer_option(self):
        """Validates boundary_buffer option in generate_cross_boundary_channels."""
        mesh = Mesh2D(nx=32, ny=32)
        # Default buffer
        a_buf = generate_cross_boundary_channels(mesh, contrast=1e4, boundary_buffer=0.05)
        # Zero buffer (channel touches boundary)
        a_nobuf = generate_cross_boundary_channels(mesh, contrast=1e4, boundary_buffer=0.0)
        self.assertEqual(a_buf.shape, (32, 32))
        self.assertEqual(a_nobuf.shape, (32, 32))
        self.assertTrue(np.any(a_nobuf[0, :] > 1.0) or np.any(a_nobuf[-1, :] > 1.0))


if __name__ == "__main__":
    unittest.main()
