"""
src/mesh.py - 2D Fine Mesh Discretization and Coarse Grid Partitioning.

Provides:
- Mesh2D: Cell-centered uniform 2D Cartesian grid with interior node DOF mapping.
- CoarsePartition2D: Non-overlapping coarse grid partition with block restriction matrices.
"""

import numpy as np
import scipy.sparse as sp


class Mesh2D:
    """
    Cell-centered uniform 2D grid on [0, lx] x [0, ly] with nx x ny cells.

    Unknowns (DOFs) live on interior nodes after eliminating homogeneous Dirichlet
    boundary conditions u|_{partial \\Omega} = 0.

    Attributes
    ----------
    nx : int
        Number of cells in x-direction.
    ny : int
        Number of cells in y-direction.
    lx : float
        Domain length in x-direction.
    ly : float
        Domain length in y-direction.
    hx : float
        Grid spacing in x: lx / nx.
    hy : float
        Grid spacing in y: ly / ny.
    """

    def __init__(self, nx: int, ny: int, lx: float = 1.0, ly: float = 1.0):
        assert isinstance(nx, (int, np.integer)) and nx >= 2, (
            f"nx must be integer >= 2, got {nx}"
        )
        assert isinstance(ny, (int, np.integer)) and ny >= 2, (
            f"ny must be integer >= 2, got {ny}"
        )
        assert isinstance(lx, (int, float, np.floating)) and lx > 0.0, (
            f"lx must be positive, got {lx}"
        )
        assert isinstance(ly, (int, float, np.floating)) and ly > 0.0, (
            f"ly must be positive, got {ly}"
        )

        self.nx = int(nx)
        self.ny = int(ny)
        self.lx = float(lx)
        self.ly = float(ly)
        self.hx = self.lx / self.nx
        self.hy = self.ly / self.ny

    @property
    def num_cells(self) -> int:
        """Total number of fine cells: nx * ny."""
        return self.nx * self.ny

    @property
    def num_interior_nodes(self) -> int:
        """Total number of interior nodes (active DOFs): (nx - 1) * (ny - 1)."""
        return (self.nx - 1) * (self.ny - 1)

    @property
    def shape_cells(self) -> tuple[int, int]:
        """2D shape of cell grid: (nx, ny)."""
        return (self.nx, self.ny)

    @property
    def shape_interior_nodes(self) -> tuple[int, int]:
        """2D shape of interior node grid: (nx - 1, ny - 1)."""
        return (self.nx - 1, self.ny - 1)

    @property
    def xc(self) -> np.ndarray:
        """1D array of cell center x-coordinates."""
        return (np.arange(self.nx, dtype=np.float64) + 0.5) * self.hx

    @property
    def yc(self) -> np.ndarray:
        """1D array of cell center y-coordinates."""
        return (np.arange(self.ny, dtype=np.float64) + 0.5) * self.hy

    @property
    def xn(self) -> np.ndarray:
        """1D array of interior node x-coordinates."""
        return (np.arange(self.nx - 1, dtype=np.float64) + 1.0) * self.hx

    @property
    def yn(self) -> np.ndarray:
        """1D array of interior node y-coordinates."""
        return (np.arange(self.ny - 1, dtype=np.float64) + 1.0) * self.hy

    def cell_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns cell center coordinates (Xc, Yc) as 2D arrays of shape (nx, ny).
        Xc[i, j] = (i + 0.5) * hx, Yc[i, j] = (j + 0.5) * hy.
        """
        return np.meshgrid(self.xc, self.yc, indexing="ij")

    def interior_node_coords(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns interior node coordinates (Xn, Yn) as 2D arrays of shape (nx - 1, ny - 1).
        Xn[i, j] = (i + 1) * hx, Yn[i, j] = (j + 1) * hy.
        """
        return np.meshgrid(self.xn, self.yn, indexing="ij")

    def grid_vertices(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns all grid vertex coordinates (Xv, Yv) as 2D arrays of shape (nx + 1, ny + 1).
        Includes boundary vertices at x=0, lx and y=0, ly.
        """
        xv = np.arange(self.nx + 1, dtype=np.float64) * self.hx
        yv = np.arange(self.ny + 1, dtype=np.float64) * self.hy
        return np.meshgrid(xv, yv, indexing="ij")

    def get_cell_index(self, i: int, j: int) -> int:
        """Flattens 2D cell coordinate (i, j) into 1D index using C-order (row-major)."""
        assert 0 <= i < self.nx and 0 <= j < self.ny, (
            f"Cell index ({i}, {j}) out of bounds"
        )
        return i * self.ny + j

    def get_cell_coords(self, idx: int) -> tuple[int, int]:
        """Unflattens 1D cell index into 2D coordinate (i, j)."""
        assert 0 <= idx < self.num_cells, f"Cell index {idx} out of bounds"
        return idx // self.ny, idx % self.ny

    def get_node_index(self, i: int, j: int) -> int:
        """Flattens 2D interior node coordinate (i, j) into 1D DOF index."""
        assert 0 <= i < self.nx - 1 and 0 <= j < self.ny - 1, (
            f"Node index ({i}, {j}) out of bounds"
        )
        return i * (self.ny - 1) + j

    def get_node_coords(self, node_idx: int) -> tuple[int, int]:
        """Unflattens 1D interior DOF index into 2D coordinate (i, j)."""
        assert 0 <= node_idx < self.num_interior_nodes, (
            f"Node index {node_idx} out of bounds"
        )
        return node_idx // (self.ny - 1), node_idx % (self.ny - 1)

    def global_vertex_to_interior_index(self, k: int, l: int) -> int:
        """
        Maps global vertex (k, l) where 0 <= k <= nx, 0 <= l <= ny to interior DOF index.
        Returns -1 if (k, l) lies on the Dirichlet boundary.
        """
        assert 0 <= k <= self.nx and 0 <= l <= self.ny, (
            f"Vertex ({k}, {l}) out of bounds"
        )
        if k == 0 or k == self.nx or l == 0 or l == self.ny:
            return -1
        return self.get_node_index(k - 1, l - 1)


class CoarsePartition2D:
    """
    Non-overlapping coarse grid partition into num_coarse_x x num_coarse_y blocks.

    Attributes
    ----------
    fine_mesh : Mesh2D
        The fine grid instance.
    num_coarse_x : int
        Number of coarse blocks in x-direction.
    num_coarse_y : int
        Number of coarse blocks in y-direction.
    mx : int
        Number of fine cells per coarse block in x: fine_mesh.nx // num_coarse_x.
    my : int
        Number of fine cells per coarse block in y: fine_mesh.ny // num_coarse_y.
    Hx : float
        Physical width of coarse block: mx * fine_mesh.hx.
    Hy : float
        Physical height of coarse block: my * fine_mesh.hy.
    """

    def __init__(self, fine_mesh: Mesh2D, num_coarse_x: int, num_coarse_y: int):
        assert isinstance(num_coarse_x, (int, np.integer)) and num_coarse_x >= 1
        assert isinstance(num_coarse_y, (int, np.integer)) and num_coarse_y >= 1
        assert fine_mesh.nx % num_coarse_x == 0, (
            f"fine_mesh.nx ({fine_mesh.nx}) must be divisible by num_coarse_x ({num_coarse_x})"
        )
        assert fine_mesh.ny % num_coarse_y == 0, (
            f"fine_mesh.ny ({fine_mesh.ny}) must be divisible by num_coarse_y ({num_coarse_y})"
        )

        self.fine_mesh = fine_mesh
        self.num_coarse_x = int(num_coarse_x)
        self.num_coarse_y = int(num_coarse_y)
        self.mx = fine_mesh.nx // self.num_coarse_x
        self.my = fine_mesh.ny // self.num_coarse_y
        self.Hx = self.mx * fine_mesh.hx
        self.Hy = self.my * fine_mesh.hy

        # Precompute mappings for O(1) retrieval during solver cycles
        self._cells_per_block = [
            self._compute_fine_cells(K) for K in range(self.num_coarse_blocks)
        ]
        self._nodes_per_block = [
            self._compute_interior_nodes(K) for K in range(self.num_coarse_blocks)
        ]

    @property
    def num_coarse_blocks(self) -> int:
        """Total number of coarse blocks: num_coarse_x * num_coarse_y."""
        return self.num_coarse_x * self.num_coarse_y

    @property
    def shape_coarse(self) -> tuple[int, int]:
        """2D shape of coarse block grid: (num_coarse_x, num_coarse_y)."""
        return (self.num_coarse_x, self.num_coarse_y)

    def get_coarse_block_coords(self, K: int) -> tuple[int, int]:
        """Unflattens 1D coarse block index K into 2D coordinate (I, J)."""
        assert 0 <= K < self.num_coarse_blocks, f"Coarse block index {K} out of bounds"
        return K // self.num_coarse_y, K % self.num_coarse_y

    def get_coarse_block_index(self, I: int, J: int) -> int:
        """Flattens 2D coarse block coordinate (I, J) into 1D index K."""
        assert 0 <= I < self.num_coarse_x and 0 <= J < self.num_coarse_y, (
            f"Coarse block coords ({I}, {J}) out of bounds"
        )
        return I * self.num_coarse_y + J

    def _compute_fine_cells(self, K: int) -> np.ndarray:
        I, J = self.get_coarse_block_coords(K)
        i_vals = np.arange(I * self.mx, (I + 1) * self.mx)
        j_vals = np.arange(J * self.my, (J + 1) * self.my)
        ig, jg = np.meshgrid(i_vals, j_vals, indexing="ij")
        return np.ascontiguousarray(
            (ig * self.fine_mesh.ny + jg).ravel(), dtype=np.int64
        )

    def _compute_interior_nodes(self, K: int) -> np.ndarray:
        I, J = self.get_coarse_block_coords(K)
        i_min = I * self.mx
        i_max = min((I + 1) * self.mx - 1, self.fine_mesh.nx - 2)
        j_min = J * self.my
        j_max = min((J + 1) * self.my - 1, self.fine_mesh.ny - 2)

        if i_min > i_max or j_min > j_max:
            return np.array([], dtype=np.int64)

        i_vals = np.arange(i_min, i_max + 1)
        j_vals = np.arange(j_min, j_max + 1)
        ig, jg = np.meshgrid(i_vals, j_vals, indexing="ij")
        return np.ascontiguousarray(
            (ig * (self.fine_mesh.ny - 1) + jg).ravel(), dtype=np.int64
        )

    def get_fine_cells_in_coarse_block(self, K: int) -> np.ndarray:
        """Returns 1D array of fine cell indices belonging to coarse block K."""
        assert 0 <= K < self.num_coarse_blocks, f"Coarse block {K} out of bounds"
        return self._cells_per_block[K]

    def get_interior_nodes_in_coarse_block(self, K: int) -> np.ndarray:
        """Returns 1D array of interior DOF indices belonging to coarse block K."""
        assert 0 <= K < self.num_coarse_blocks, f"Coarse block {K} out of bounds"
        return self._nodes_per_block[K]

    def get_block_restriction_matrix(self, K: int) -> sp.csr_matrix:
        """
        Constructs block restriction matrix R_K of shape (N_K, N_f) as scipy.sparse.csr_matrix.
        If block K contains 0 interior nodes, returns CSR of shape (0, N_f).
        """
        assert 0 <= K < self.num_coarse_blocks, f"Coarse block {K} out of bounds"
        nodes = self.get_interior_nodes_in_coarse_block(K)
        NK = len(nodes)
        N_f = self.fine_mesh.num_interior_nodes
        if NK == 0:
            return sp.csr_matrix((0, N_f), dtype=np.float64)
        row = np.arange(NK, dtype=np.int32)
        col = np.asarray(nodes, dtype=np.int32)
        data = np.ones(NK, dtype=np.float64)
        return sp.csr_matrix((data, (row, col)), shape=(NK, N_f))

    def get_block_bounding_box(self, K: int) -> tuple[float, float, float, float]:
        """Returns physical bounding box (x_min, x_max, y_min, y_max) for coarse block K."""
        I, J = self.get_coarse_block_coords(K)
        return (I * self.Hx, (I + 1) * self.Hx, J * self.Hy, (J + 1) * self.Hy)
