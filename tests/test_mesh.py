"""
tests/test_mesh.py - Comprehensive Unit Tests for Mesh2D and CoarsePartition2D.

Tests cover:
- Mesh2D geometric definitions, dimensions, coordinate generation, index conversions.
- Boundary vs interior node classification.
- CoarsePartition2D partitioning completeness, disjointness, partition of unity.
- Restriction matrix algebraic properties (R_K R_K^T = I, sum R_K^T R_K = I).
- Submatrix SPD preservation.
- Edge cases: m=1 (empty interior nodes), 1x1 coarse block, non-square domains.
"""

import unittest

import numpy as np
import scipy.sparse as sp

from src.mesh import CoarsePartition2D, Mesh2D


class TestMesh2D(unittest.TestCase):
    def test_mesh_properties_64x64(self):
        mesh = Mesh2D(nx=64, ny=64, lx=1.0, ly=1.0)
        self.assertEqual(mesh.nx, 64)
        self.assertEqual(mesh.ny, 64)
        self.assertEqual(mesh.lx, 1.0)
        self.assertEqual(mesh.ly, 1.0)
        self.assertTrue(np.isclose(mesh.hx, 1.0 / 64))
        self.assertTrue(np.isclose(mesh.hy, 1.0 / 64))
        self.assertEqual(mesh.num_cells, 64 * 64)
        self.assertEqual(mesh.num_interior_nodes, 63 * 63)
        self.assertEqual(mesh.shape_cells, (64, 64))
        self.assertEqual(mesh.shape_interior_nodes, (63, 63))

    def test_mesh_properties_128x128(self):
        mesh = Mesh2D(nx=128, ny=128, lx=1.0, ly=1.0)
        self.assertEqual(mesh.num_cells, 16384)
        self.assertEqual(mesh.num_interior_nodes, 16129)
        self.assertTrue(np.isclose(mesh.hx, 1.0 / 128))
        self.assertTrue(np.isclose(mesh.hy, 1.0 / 128))

    def test_cell_coords_and_indexing(self):
        nx, ny = 16, 8
        mesh = Mesh2D(nx=nx, ny=ny, lx=2.0, ly=1.0)
        Xc, Yc = mesh.cell_centers()
        self.assertEqual(Xc.shape, (nx, ny))
        self.assertEqual(Yc.shape, (nx, ny))
        self.assertTrue(np.isclose(Xc[0, 0], 0.5 * mesh.hx))
        self.assertTrue(np.isclose(Yc[0, 0], 0.5 * mesh.hy))
        self.assertTrue(np.isclose(Xc[-1, -1], mesh.lx - 0.5 * mesh.hx))
        self.assertTrue(np.isclose(Yc[-1, -1], mesh.ly - 0.5 * mesh.hy))

        # Bijection test
        for i in range(nx):
            for j in range(ny):
                idx = mesh.get_cell_index(i, j)
                i_dec, j_dec = mesh.get_cell_coords(idx)
                self.assertEqual((i_dec, j_dec), (i, j))
                self.assertTrue(np.isclose(Xc[i, j], (i + 0.5) * mesh.hx))
                self.assertTrue(np.isclose(Yc[i, j], (j + 0.5) * mesh.hy))

    def test_node_coords_and_indexing(self):
        nx, ny = 16, 8
        mesh = Mesh2D(nx=nx, ny=ny, lx=2.0, ly=1.0)
        Xn, Yn = mesh.interior_node_coords()
        self.assertEqual(Xn.shape, (nx - 1, ny - 1))
        self.assertEqual(Yn.shape, (nx - 1, ny - 1))
        self.assertTrue(np.isclose(Xn[0, 0], 1.0 * mesh.hx))
        self.assertTrue(np.isclose(Yn[0, 0], 1.0 * mesh.hy))
        self.assertTrue(np.isclose(Xn[-1, -1], mesh.lx - 1.0 * mesh.hx))
        self.assertTrue(np.isclose(Yn[-1, -1], mesh.ly - 1.0 * mesh.hy))

        # Bijection test
        for i in range(nx - 1):
            for j in range(ny - 1):
                node_idx = mesh.get_node_index(i, j)
                i_dec, j_dec = mesh.get_node_coords(node_idx)
                self.assertEqual((i_dec, j_dec), (i, j))
                self.assertTrue(np.isclose(Xn[i, j], (i + 1.0) * mesh.hx))
                self.assertTrue(np.isclose(Yn[i, j], (j + 1.0) * mesh.hy))

    def test_grid_vertices(self):
        mesh = Mesh2D(nx=4, ny=4)
        Xv, Yv = mesh.grid_vertices()
        self.assertEqual(Xv.shape, (5, 5))
        self.assertEqual(Yv.shape, (5, 5))
        self.assertTrue(np.isclose(Xv[0, 0], 0.0))
        self.assertTrue(np.isclose(Yv[0, 0], 0.0))
        self.assertTrue(np.isclose(Xv[-1, -1], 1.0))
        self.assertTrue(np.isclose(Yv[-1, -1], 1.0))

    def test_vertex_boundary_classification(self):
        mesh = Mesh2D(nx=8, ny=8)
        # All boundary vertices should map to -1
        for k in range(9):
            self.assertEqual(mesh.global_vertex_to_interior_index(k, 0), -1)
            self.assertEqual(mesh.global_vertex_to_interior_index(k, 8), -1)
        for l in range(9):
            self.assertEqual(mesh.global_vertex_to_interior_index(0, l), -1)
            self.assertEqual(mesh.global_vertex_to_interior_index(8, l), -1)

        # Interior vertices should map to valid DOFs in [0, 49 - 1]
        seen_dofs = set()
        for k in range(1, 8):
            for l in range(1, 8):
                dof = mesh.global_vertex_to_interior_index(k, l)
                self.assertTrue(0 <= dof < 49)
                self.assertEqual(dof, mesh.get_node_index(k - 1, l - 1))
                seen_dofs.add(dof)
        self.assertEqual(len(seen_dofs), 49)

    def test_invalid_construction(self):
        with self.assertRaises(AssertionError):
            Mesh2D(nx=1, ny=4)
        with self.assertRaises(AssertionError):
            Mesh2D(nx=4, ny=1)
        with self.assertRaises(AssertionError):
            Mesh2D(nx=4, ny=4, lx=-1.0)
        with self.assertRaises(AssertionError):
            Mesh2D(nx=4, ny=4, ly=0.0)


class TestCoarsePartition2D(unittest.TestCase):
    def test_coarse_partition_divisibility(self):
        mesh = Mesh2D(nx=64, ny=64)
        part = CoarsePartition2D(mesh, num_coarse_x=8, num_coarse_y=8)
        self.assertEqual(part.mx, 8)
        self.assertEqual(part.my, 8)
        self.assertEqual(part.num_coarse_blocks, 64)

        with self.assertRaises(AssertionError):
            CoarsePartition2D(mesh, num_coarse_x=7, num_coarse_y=8)
        with self.assertRaises(AssertionError):
            CoarsePartition2D(mesh, num_coarse_x=8, num_coarse_y=5)

    def test_cell_partition_completeness(self):
        mesh = Mesh2D(nx=32, ny=32)
        part = CoarsePartition2D(mesh, num_coarse_x=4, num_coarse_y=4)
        all_cells = []
        for K in range(part.num_coarse_blocks):
            cells = part.get_fine_cells_in_coarse_block(K)
            self.assertEqual(len(cells), part.mx * part.my)
            all_cells.extend(cells)

        self.assertEqual(len(all_cells), mesh.num_cells)
        self.assertEqual(len(set(all_cells)), mesh.num_cells)
        self.assertEqual(set(all_cells), set(range(mesh.num_cells)))

    def test_node_partition_completeness(self):
        mesh = Mesh2D(nx=32, ny=32)
        part = CoarsePartition2D(mesh, num_coarse_x=4, num_coarse_y=4)
        all_nodes = []
        for K in range(part.num_coarse_blocks):
            nodes = part.get_interior_nodes_in_coarse_block(K)
            all_nodes.extend(nodes)

        self.assertEqual(len(all_nodes), mesh.num_interior_nodes)
        self.assertEqual(len(set(all_nodes)), mesh.num_interior_nodes)
        self.assertEqual(set(all_nodes), set(range(mesh.num_interior_nodes)))

    def test_restriction_matrix_algebra(self):
        mesh = Mesh2D(nx=16, ny=16)
        part = CoarsePartition2D(mesh, num_coarse_x=4, num_coarse_y=4)
        N_f = mesh.num_interior_nodes

        for K in range(part.num_coarse_blocks):
            R_K = part.get_block_restriction_matrix(K)
            nodes = part.get_interior_nodes_in_coarse_block(K)
            NK = len(nodes)

            self.assertTrue(isinstance(R_K, sp.csr_matrix))
            self.assertEqual(R_K.shape, (NK, N_f))

            if NK > 0:
                R_RT = (R_K @ R_K.T).toarray()
                self.assertTrue(np.allclose(R_RT, np.eye(NK)))

    def test_partition_of_unity(self):
        mesh = Mesh2D(nx=32, ny=32)
        part = CoarsePartition2D(mesh, num_coarse_x=8, num_coarse_y=8)
        N_f = mesh.num_interior_nodes

        sum_proj = sp.csr_matrix((N_f, N_f), dtype=np.float64)
        for K in range(part.num_coarse_blocks):
            R_K = part.get_block_restriction_matrix(K)
            if R_K.shape[0] > 0:
                sum_proj = sum_proj + (R_K.T @ R_K)

        I_Nf = sp.eye(N_f, format="csr", dtype=np.float64)
        diff = sum_proj - I_Nf
        self.assertTrue(diff.nnz == 0 or np.allclose(diff.data, 0.0))

    def test_submatrix_spd_extraction(self):
        mesh = Mesh2D(nx=16, ny=16)
        part = CoarsePartition2D(mesh, num_coarse_x=4, num_coarse_y=4)
        N_f = mesh.num_interior_nodes

        rng = np.random.default_rng(123)
        M = rng.standard_normal((N_f, N_f))
        A_spd = M.T @ M + 1.0 * np.eye(N_f)
        A_sp = sp.csr_matrix(A_spd)

        for K in range(part.num_coarse_blocks):
            R_K = part.get_block_restriction_matrix(K)
            if R_K.shape[0] > 0:
                A_K = (R_K @ A_sp @ R_K.T).toarray()
                self.assertTrue(np.allclose(A_K, A_K.T))
                evals = np.linalg.eigvalsh(A_K)
                self.assertGreater(evals[0], 0.0)

    def test_edge_case_m1_empty_blocks(self):
        mesh = Mesh2D(nx=4, ny=4)
        part = CoarsePartition2D(mesh, num_coarse_x=4, num_coarse_y=4)
        self.assertEqual(part.mx, 1)
        self.assertEqual(part.my, 1)

        total_nodes = 0
        for K in range(part.num_coarse_blocks):
            nodes = part.get_interior_nodes_in_coarse_block(K)
            R_K = part.get_block_restriction_matrix(K)
            self.assertTrue(isinstance(R_K, sp.csr_matrix))
            self.assertEqual(R_K.shape, (len(nodes), mesh.num_interior_nodes))
            total_nodes += len(nodes)

        self.assertEqual(total_nodes, mesh.num_interior_nodes)

    def test_edge_case_single_block(self):
        mesh = Mesh2D(nx=8, ny=8)
        part = CoarsePartition2D(mesh, num_coarse_x=1, num_coarse_y=1)
        self.assertEqual(part.num_coarse_blocks, 1)
        cells = part.get_fine_cells_in_coarse_block(0)
        self.assertEqual(len(cells), mesh.num_cells)
        nodes = part.get_interior_nodes_in_coarse_block(0)
        self.assertEqual(len(nodes), mesh.num_interior_nodes)

        R_0 = part.get_block_restriction_matrix(0)
        self.assertEqual(R_0.shape, (mesh.num_interior_nodes, mesh.num_interior_nodes))
        diff = R_0 - sp.eye(mesh.num_interior_nodes, format="csr")
        self.assertTrue(diff.nnz == 0 or np.allclose(diff.data, 0.0))

    def test_non_square_domain(self):
        mesh = Mesh2D(nx=16, ny=32, lx=1.0, ly=2.0)
        part = CoarsePartition2D(mesh, num_coarse_x=4, num_coarse_y=8)
        self.assertEqual(part.mx, 4)
        self.assertEqual(part.my, 4)
        self.assertTrue(np.isclose(part.Hx, 4 * (1.0 / 16)))
        self.assertTrue(np.isclose(part.Hy, 4 * (2.0 / 32)))
        self.assertEqual(part.num_coarse_blocks, 32)

        x0, x1, y0, y1 = part.get_block_bounding_box(0)
        self.assertEqual((x0, x1, y0, y1), (0.0, part.Hx, 0.0, part.Hy))


if __name__ == "__main__":
    unittest.main()
