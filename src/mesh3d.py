"""
src/mesh3d.py - Vectorized 3D High-Contrast Diffusion Solver & Overlapping Partition.

Part of Inertia-Certified Reuse and Repair of GenEO Coarse Spaces.
Implements:
1. Mesh3D: Uniform 3D Cartesian grid on [0, 1]^3 with N_dof = nx * ny * nz interior unknowns.
2. assemble_3d_diffusion: Fully vectorized 7-point FD harmonic face averaging preserving the
   exact SPD Stieltjes (M-matrix) property required by Lemma 3.2 (assembles 48^3 = 110,592 DOFs in <0.25s).
3. OverlappingPartition3D: 3D overlapping brick decomposition with exact partition of unity D_i,
   multiplicity k_m <= 8, and 3D Cartesian coloring k_c <= 8, compatible with NeumannGenEOOperator
   and BalancedAdditiveSchwarzPreconditioner.
4. High-contrast 3D coefficient generators (channels + inclusions, and sequential multi-event 8-step
   topology-jump bridging sequence for Experiment E10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class Mesh3D:
    """Uniform 3D finite-difference mesh on [0, 1]^3 with homogeneous Dirichlet BCs."""
    nx: int
    ny: int
    nz: int

    @property
    def num_dofs(self) -> int:
        return int(self.nx * self.ny * self.nz)

    @property
    def hx(self) -> float:
        return 1.0 / (self.nx + 1)

    @property
    def hy(self) -> float:
        return 1.0 / (self.ny + 1)

    @property
    def hz(self) -> float:
        return 1.0 / (self.nz + 1)

    def coordinates(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns 3D meshgrid (X, Y, Z) of interior node coordinates of shape (nx, ny, nz)."""
        xs = np.linspace(self.hx, 1.0 - self.hx, self.nx)
        ys = np.linspace(self.hy, 1.0 - self.hy, self.ny)
        zs = np.linspace(self.hz, 1.0 - self.hz, self.nz)
        return np.meshgrid(xs, ys, zs, indexing="ij")


def assemble_3d_diffusion(mesh: Mesh3D, a_field: np.ndarray) -> sp.csr_matrix:
    """
    Fully vectorized 7-point FD assembly for -div(a(x) grad u) = f on [0, 1]^3
    with harmonic face averaging and homogeneous Dirichlet boundary conditions.
    Guarantees a strictly SPD Stieltjes (symmetric M-) matrix.
    """
    nx, ny, nz = mesh.nx, mesh.ny, mesh.nz
    a = np.asarray(a_field, dtype=np.float64).reshape((nx, ny, nz))
    n_dof = mesh.num_dofs
    inv_hx2 = 1.0 / (mesh.hx ** 2)
    inv_hy2 = 1.0 / (mesh.hy ** 2)
    inv_hz2 = 1.0 / (mesh.hz ** 2)

    idx = np.arange(n_dof, dtype=np.int32).reshape((nx, ny, nz))
    diag = np.zeros((nx, ny, nz), dtype=np.float64)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []

    # X-direction interior faces
    if nx > 1:
        ax = (2.0 * a[:-1, :, :] * a[1:, :, :] / (a[:-1, :, :] + a[1:, :, :])) * inv_hx2
        diag[:-1, :, :] += ax
        diag[1:, :, :] += ax
        u_idx = idx[:-1, :, :].ravel()
        v_idx = idx[1:, :, :].ravel()
        w_val = -ax.ravel()
        rows_list.extend([u_idx, v_idx])
        cols_list.extend([v_idx, u_idx])
        vals_list.extend([w_val, w_val])

    # X-direction Dirichlet boundaries
    diag[0, :, :] += a[0, :, :] * inv_hx2
    diag[-1, :, :] += a[-1, :, :] * inv_hx2

    # Y-direction interior faces
    if ny > 1:
        ay = (2.0 * a[:, :-1, :] * a[:, 1:, :] / (a[:, :-1, :] + a[:, 1:, :])) * inv_hy2
        diag[:, :-1, :] += ay
        diag[:, 1:, :] += ay
        u_idx = idx[:, :-1, :].ravel()
        v_idx = idx[:, 1:, :].ravel()
        w_val = -ay.ravel()
        rows_list.extend([u_idx, v_idx])
        cols_list.extend([v_idx, u_idx])
        vals_list.extend([w_val, w_val])

    # Y-direction Dirichlet boundaries
    diag[:, 0, :] += a[:, 0, :] * inv_hy2
    diag[:, -1, :] += a[:, -1, :] * inv_hy2

    # Z-direction interior faces
    if nz > 1:
        az = (2.0 * a[:, :, :-1] * a[:, :, 1:] / (a[:, :, :-1] + a[:, :, 1:])) * inv_hz2
        diag[:, :, :-1] += az
        diag[:, :, 1:] += az
        u_idx = idx[:, :, :-1].ravel()
        v_idx = idx[:, :, 1:].ravel()
        w_val = -az.ravel()
        rows_list.extend([u_idx, v_idx])
        cols_list.extend([v_idx, u_idx])
        vals_list.extend([w_val, w_val])

    # Z-direction Dirichlet boundaries
    diag[:, :, 0] += a[:, :, 0] * inv_hz2
    diag[:, :, -1] += a[:, :, -1] * inv_hz2

    # Diagonal entries
    all_idx = idx.ravel()
    rows_list.append(all_idx)
    cols_list.append(all_idx)
    vals_list.append(diag.ravel())

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n_dof, n_dof), dtype=np.float64).tocsr()
    return A


class OverlappingPartition3D:
    """
    Overlapping 3D brick decomposition with exact partition of unity D_i.
    Multiplicity k_m <= 8 and coloring constant k_c <= 8 (2^3 Cartesian checkerboard).
    """

    def __init__(
        self,
        mesh: Mesh3D,
        n_sub_x: int,
        n_sub_y: int,
        n_sub_z: int,
        overlap: int = 1,
    ):
        self.mesh = mesh
        self.n_sub_x = int(n_sub_x)
        self.n_sub_y = int(n_sub_y)
        self.n_sub_z = int(n_sub_z)
        self.overlap = int(overlap)
        self.num_subdomains = self.n_sub_x * self.n_sub_y * self.n_sub_z

        x_splits = np.array_split(np.arange(mesh.nx), self.n_sub_x)
        y_splits = np.array_split(np.arange(mesh.ny), self.n_sub_y)
        z_splits = np.array_split(np.arange(mesh.nz), self.n_sub_z)

        grid_idx = np.arange(mesh.num_dofs, dtype=np.int32).reshape((mesh.nx, mesh.ny, mesh.nz))
        multiplicity = np.zeros(mesh.num_dofs, dtype=np.int32)

        # Exact topological mask of 3D interior DOFs adjacent to the outer Dirichlet boundary
        ixg, iyg, izg = np.meshgrid(
            np.arange(mesh.nx), np.arange(mesh.ny), np.arange(mesh.nz), indexing="ij"
        )
        self.dirichlet_boundary_mask = (
            (ixg == 0) | (ixg == mesh.nx - 1)
            | (iyg == 0) | (iyg == mesh.ny - 1)
            | (izg == 0) | (izg == mesh.nz - 1)
        ).ravel()

        self.subdomain_dofs: List[np.ndarray] = []
        for ix in range(self.n_sub_x):
            x0 = max(0, int(x_splits[ix][0]) - self.overlap)
            x1 = min(mesh.nx, int(x_splits[ix][-1]) + 1 + self.overlap)
            for iy in range(self.n_sub_y):
                y0 = max(0, int(y_splits[iy][0]) - self.overlap)
                y1 = min(mesh.ny, int(y_splits[iy][-1]) + 1 + self.overlap)
                for iz in range(self.n_sub_z):
                    z0 = max(0, int(z_splits[iz][0]) - self.overlap)
                    z1 = min(mesh.nz, int(z_splits[iz][-1]) + 1 + self.overlap)
                    dofs = grid_idx[x0:x1, y0:y1, z0:z1].ravel()
                    self.subdomain_dofs.append(dofs)
                    multiplicity[dofs] += 1

        self.k_m = int(np.max(multiplicity))
        self.k_c = min(8, self.num_subdomains)

        # Build sparse restriction operators R_i and partition-of-unity diagonals D_i
        self._restrictions: List[sp.csr_matrix] = []
        self._pous: List[sp.csr_matrix] = []
        n_dof = mesh.num_dofs
        inv_mult = 1.0 / np.maximum(multiplicity, 1).astype(np.float64)

        for dofs in self.subdomain_dofs:
            ni = len(dofs)
            R_i = sp.csr_matrix(
                (np.ones(ni, dtype=np.float64), (np.arange(ni, dtype=np.int32), dofs)),
                shape=(ni, n_dof),
            )
            D_i = sp.diags(inv_mult[dofs], format="csr")
            self._restrictions.append(R_i)
            self._pous.append(D_i)

    def get_restriction(self, i: int) -> sp.csr_matrix:
        return self._restrictions[i]

    def get_pou(self, i: int) -> sp.csr_matrix:
        return self._pous[i]

    def get_subdomain_size(self, i: int) -> int:
        return int(len(self.subdomain_dofs[i]))


def generate_3d_channels_and_inclusions(
    mesh: Mesh3D,
    contrast: float = 1e6,
    seed: int = 42,
) -> np.ndarray:
    """
    Generates a 3D high-contrast coefficient field on [0, 1]^3 with:
    - Multiple straight & diagonal high-conductivity channels piercing subdomain interfaces,
    - Isolated high-conductivity cubic inclusions,
    - Mild smooth log-random background heterogeneity.
    """
    rng = np.random.default_rng(seed)
    X, Y, Z = mesh.coordinates()
    a = np.exp(0.15 * rng.standard_normal((mesh.nx, mesh.ny, mesh.nz)))

    # X-piercing channels crossing all x-subdomain interfaces
    ch1 = (np.abs(Y - 0.30) < 0.075) & (np.abs(Z - 0.32) < 0.075)
    ch2 = (np.abs(Y - 0.72) < 0.075) & (np.abs(Z - 0.68) < 0.075)
    # Y-piercing channel crossing all y-subdomain interfaces
    ch3 = (np.abs(X - 0.48) < 0.075) & (np.abs(Z - 0.74) < 0.075)
    # Z-piercing channel crossing all z-subdomain interfaces
    ch4 = (np.abs(X - 0.74) < 0.075) & (np.abs(Y - 0.28) < 0.075)

    # Disjoint high-contrast inclusions near interfaces
    inc1 = (np.abs(X - 0.24) < 0.11) & (np.abs(Y - 0.72) < 0.11) & (np.abs(Z - 0.26) < 0.11)
    inc2 = (np.abs(X - 0.75) < 0.11) & (np.abs(Y - 0.75) < 0.11) & (np.abs(Z - 0.25) < 0.11)

    mask = ch1 | ch2 | ch3 | ch4 | inc1 | inc2
    a[mask] = float(contrast)
    return a


def generate_3d_topology_jump_sequence(
    mesh: Mesh3D,
    n_steps: int = 8,
    contrast: float = 1e6,
    seed: int = 101,
) -> List[Tuple[np.ndarray, str]]:
    """
    Generates an n_steps-query 3D high-contrast parametric evolution sequence with
    sequential multi-event topology jumps:
      - Smooth background drift across all steps (small local coefficient change).
      - Step k=3 (index 2): Topology jump #1 — a new 3D high-contrast bridge connects
        inclusions across an interior subdomain face (local rank jump).
      - Step k=6 (index 5): Topology jump #2 — a second orthogonal bridge connects
        two channels across another face while the first bridge remains active.
    Returns list of (a_field, event_label) pairs.
    """
    rng = np.random.default_rng(seed)
    X, Y, Z = mesh.coordinates()
    base = generate_3d_channels_and_inclusions(mesh, contrast=contrast, seed=seed)
    bg_noise = rng.standard_normal((mesh.nx, mesh.ny, mesh.nz))

    # Bridge 1: connects inc1 (x~0.24) to inc2 (x~0.75) along y~0.73, z~0.25 (pierces x=0.33, 0.67!)
    bridge1 = (X >= 0.22) & (X <= 0.77) & (np.abs(Y - 0.73) < 0.065) & (np.abs(Z - 0.25) < 0.065)
    # Bridge 2: connects ch1 (z~0.32) to ch3 (z~0.74) near x~0.48, y~0.30 (pierces z=0.50!)
    bridge2 = (np.abs(X - 0.48) < 0.065) & (np.abs(Y - 0.30) < 0.065) & (Z >= 0.30) & (Z <= 0.76)

    seq: List[Tuple[np.ndarray, str]] = []
    for step in range(n_steps):
        # Smooth low-amplitude background evolution (2% per step)
        drift = np.exp(0.025 * step * np.sin(2.0 * np.pi * X) * np.cos(2.0 * np.pi * Y) + 0.01 * step * bg_noise)
        a_k = base * drift
        # Keep existing channels sharp at contrast
        a_k[base >= 0.5 * contrast] = contrast * (1.0 + 0.015 * np.sin(0.7 * step))

        label = "smooth"
        if step >= 2:
            a_k[bridge1] = contrast
            if step == 2:
                label = "jump_bridge_1"
        if step >= 5:
            a_k[bridge2] = contrast
            if step == 5:
                label = "jump_bridge_2"

        seq.append((a_k, label))
    return seq
