"""
src/elasticity.py - 2D Plane-Strain Q1 Linear Elasticity Assembler, Analytic Rigid-Body
Near-Nullspace Modes (n_0 = 3), and Elementwise SPSD Neumann Subdomain Operators.

Provides:
1. assemble_2d_elasticity_problem: High-contrast 2D Q1 plane-strain elasticity with
   either heterogeneous composite inclusions/fibers or cross-boundary stiff channels.
2. build_2d_rigid_body_modes: Analytic 3-vector rigid-body basis (x-translation,
   y-translation, infinitesimal rotation) for both PyAMG-SA near-nullspace B and
   exact zero-eigensolve floating-subdomain kernel K_i.
3. ElasticityNeumannOperator: Subdomain operator compatible with BorderedInertiaCertificate
   and TargetedCoarseRepairer for full CR-Adapt multi-query elasticity benchmarks.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


def _q1_element_stiffness(E: float, nu: float, hx: float, hy: float) -> np.ndarray:
    """Computes 8x8 plane-strain Q1 bilinear element stiffness matrix via 2x2 Gauss quadrature."""
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    C = np.array(
        [
            [lam + 2.0 * mu, lam, 0.0],
            [lam, lam + 2.0 * mu, 0.0],
            [0.0, 0.0, mu],
        ],
        dtype=np.float64,
    )
    gp = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    Ke = np.zeros((8, 8), dtype=np.float64)
    detJ = 0.25 * hx * hy

    for xi in gp:
        for eta in gp:
            dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            dN_dx = (2.0 / hx) * dN_dxi
            dN_dy = (2.0 / hy) * dN_deta

            B = np.zeros((3, 8), dtype=np.float64)
            for a in range(4):
                B[0, 2 * a] = dN_dx[a]
                B[1, 2 * a + 1] = dN_dy[a]
                B[2, 2 * a] = dN_dy[a]
                B[2, 2 * a + 1] = dN_dx[a]
            Ke += (B.T @ C @ B) * detJ
    return 0.5 * (Ke + Ke.T)


def build_2d_rigid_body_modes(coords: np.ndarray) -> np.ndarray:
    """
    Constructs the exact 3 analytic 2D rigid-body modes on a set of nodal coordinates:
      col 0: x-translation (1, 0)
      col 1: y-translation (0, 1)
      col 2: infinitesimal rotation (-(y - y_mean), +(x - x_mean))
    Returned columns are orthonormalized for numerical conditioning.
    """
    n_nodes = coords.shape[0]
    n_dofs = 2 * n_nodes
    B = np.zeros((n_dofs, 3), dtype=np.float64)
    if n_nodes == 0:
        return B
    cx = coords[:, 0] - float(np.mean(coords[:, 0]))
    cy = coords[:, 1] - float(np.mean(coords[:, 1]))
    B[0::2, 0] = 1.0
    B[1::2, 1] = 1.0
    B[0::2, 2] = -cy
    B[1::2, 2] = cx
    Q, _ = la.qr(B, mode="economic")
    return Q


def assemble_2d_elasticity_problem(
    nx: int = 32,
    ny: int = 32,
    contrast: float = 1e6,
    nu: float = 0.35,
    mode: str = "composite",
    seed: int = 42,
    E_field_override: Optional[np.ndarray] = None,
) -> Tuple[sp.csr_matrix, np.ndarray, np.ndarray, List[Tuple[int, int, np.ndarray]]]:
    """
    Assembles 2D plane-strain Q1 linear elasticity with homogeneous Dirichlet BCs on all 4 sides.

    Parameters
    ----------
    mode : str
        - 'composite': Heterogeneous stiff composite (35% random stiff elements at E = contrast).
        - 'channels': Two horizontal + one vertical stiff channels at E = contrast.
    E_field_override : np.ndarray, optional
        Custom elementwise Young's modulus array of shape (nx, ny).
    """
    hx, hy = 1.0 / nx, 1.0 / ny
    if E_field_override is not None:
        E_field = np.asarray(E_field_override, dtype=np.float64)
    elif mode == "composite":
        rng = np.random.default_rng(seed)
        E_field = np.where(rng.random((nx, ny)) < 0.35, contrast, 1.0)
    else:
        E_field = np.ones((nx, ny), dtype=np.float64)
        E_field[:, ny // 4 : ny // 4 + 2] = contrast
        E_field[:, (3 * ny) // 4 : (3 * ny) // 4 + 2] = contrast
        E_field[nx // 2 : nx // 2 + 2, :] = contrast

    Ke_unit = _q1_element_stiffness(1.0, nu, hx, hy)

    n_ix, n_iy = nx - 1, ny - 1
    n_nodes_int = n_ix * n_iy
    n_dofs = 2 * n_nodes_int

    def node_id(ix: int, iy: int) -> int:
        if ix <= 0 or ix >= nx or iy <= 0 or iy >= ny:
            return -1
        return (iy - 1) * n_ix + (ix - 1)

    rows, cols, vals = [], [], []
    elem_data = []

    for ex in range(nx):
        for ey in range(ny):
            E_val = float(E_field[ex, ey])
            Ke = E_val * Ke_unit
            elem_data.append((ex, ey, Ke))
            nids = [
                node_id(ex, ey),
                node_id(ex + 1, ey),
                node_id(ex + 1, ey + 1),
                node_id(ex, ey + 1),
            ]
            dofs = []
            for nid in nids:
                if nid >= 0:
                    dofs.extend([2 * nid, 2 * nid + 1])
                else:
                    dofs.extend([-1, -1])
            for a in range(8):
                da = dofs[a]
                if da < 0:
                    continue
                for b in range(8):
                    db = dofs[b]
                    if db < 0:
                        continue
                    rows.append(da)
                    cols.append(db)
                    vals.append(Ke[a, b])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    A = 0.5 * (A + A.T)

    coords = np.zeros((n_nodes_int, 2), dtype=np.float64)
    for iy in range(1, ny):
        for ix in range(1, nx):
            nid = (iy - 1) * n_ix + (ix - 1)
            coords[nid, 0] = ix * hx
            coords[nid, 1] = iy * hy

    return A, E_field, coords, elem_data


class ElasticityPartition2D:
    """Overlapping 2D vector-DOF subdomain partition for plane-strain Q1 elasticity."""

    def __init__(self, nx: int, ny: int, num_coarse_x: int = 4, num_coarse_y: int = 4, overlap: int = 1):
        self.nx = nx
        self.ny = ny
        self.n_ix = nx - 1
        self.n_iy = ny - 1
        self.n_dofs = 2 * self.n_ix * self.n_iy
        self.k_c = 4
        self.k_m = 4

        def _make_ranges(n_int: int, nc: int, ov: int) -> List[Tuple[int, int]]:
            step = n_int // nc
            out = []
            for k in range(nc):
                s0 = max(0, k * step - ov)
                s1 = min(n_int, (k + 1) * step + ov) if k < nc - 1 else n_int
                out.append((s0, s1))
            return out

        xr = _make_ranges(self.n_ix, num_coarse_x, overlap)
        yr = _make_ranges(self.n_iy, num_coarse_y, overlap)

        self.dof_lists: List[np.ndarray] = []
        self.node_lists: List[np.ndarray] = []
        self.node_sets: List[set] = []
        self.is_floating: List[bool] = []
        mult_node = np.zeros(self.n_ix * self.n_iy, dtype=np.float64)

        for sx0, sx1 in xr:
            for sy0, sy1 in yr:
                nodes = [iy * self.n_ix + ix for iy in range(sy0, sy1) for ix in range(sx0, sx1)]
                for nid in nodes:
                    mult_node[nid] += 1.0
                dofs = [d for nid in nodes for d in (2 * nid, 2 * nid + 1)]
                self.node_lists.append(np.array(nodes, dtype=int))
                self.node_sets.append(set(nodes))
                self.dof_lists.append(np.array(dofs, dtype=int))
                touches_dirichlet = (sx0 == 0) or (sx1 == self.n_ix) or (sy0 == 0) or (sy1 == self.n_iy)
                self.is_floating.append(not touches_dirichlet)

        self.mult_node = mult_node
        self.num_subdomains = len(self.dof_lists)
        # Precompute per-subdomain element lists & local DOF maps (avoids O(M * N_elem) scan per query)
        self._sub_elem_maps: List[List[Tuple[int, List[int]]]] = []
        for idx in range(self.num_subdomains):
            dofs_sub = self.dof_lists[idx]
            node_set = self.node_sets[idx]
            dof_map = {int(g): l for l, g in enumerate(dofs_sub)}
            emap: List[Tuple[int, List[int]]] = []
            elem_idx = 0
            for ex in range(nx):
                for ey in range(ny):
                    enids = []
                    in_sub = True
                    has_any = False
                    for cx, cy in [(ex, ey), (ex + 1, ey), (ex + 1, ey + 1), (ex, ey + 1)]:
                        if 1 <= cx < nx and 1 <= cy < ny:
                            nid = (cy - 1) * self.n_ix + (cx - 1)
                            enids.append(nid)
                            has_any = True
                            if nid not in node_set:
                                in_sub = False
                        else:
                            enids.append(-1)
                    if has_any and in_sub:
                        ldofs = []
                        for nid in enids:
                            if nid >= 0:
                                ldofs.extend([dof_map[2 * nid], dof_map[2 * nid + 1]])
                            else:
                                ldofs.extend([-1, -1])
                        emap.append((elem_idx, ldofs))
                    elem_idx += 1
            self._sub_elem_maps.append(emap)

        self._R_cache = [
            sp.csr_matrix(
                (np.ones(len(dl)), (np.arange(len(dl)), dl)),
                shape=(len(dl), self.n_dofs),
            )
            for dl in self.dof_lists
        ]
        self._D_cache = [
            sp.diags(np.array([1.0 / self.mult_node[g // 2] for g in dl], dtype=np.float64), format="csr")
            for dl in self.dof_lists
        ]

    def get_restriction(self, idx: int) -> sp.csr_matrix:
        return self._R_cache[idx]

    def get_pou(self, idx: int) -> sp.csr_matrix:
        return self._D_cache[idx]

    def get_subdomain_size(self, idx: int) -> int:
        return len(self.dof_lists[idx])


class ElasticityNeumannOperator:
    """
    Elementwise SPSD Neumann local GenEO operator for 2D linear elasticity.
    Uses exact analytic rigid-body modes (n_0 = 3) on floating interior subdomains
    (zero eigensolve for kernel extraction!) and exposes the same interface as
    NeumannGenEOOperator so BorderedInertiaCertificate and TargetedCoarseRepairer
    apply directly without modification.
    """

    def __init__(
        self,
        A_el: sp.csr_matrix,
        coords: np.ndarray,
        elem_data: List[Tuple[int, int, np.ndarray]],
        partition: ElasticityPartition2D,
        idx: int,
    ):
        self.idx = idx
        self.R_i = partition.get_restriction(idx)
        self.D_i = partition.get_pou(idx)
        dofs_sub = partition.dof_lists[idx]
        nodes_sub = partition.node_lists[idx]
        node_set = partition.node_sets[idx]
        self.ni = len(dofs_sub)

        self.A_i = (self.R_i @ A_el @ self.R_i.T).tocsr()
        self.B_i = (self.D_i @ self.A_i @ self.D_i).tocsr()

        # Elementwise SPSD Neumann assembly using pre-indexed subdomain element map
        A_tilde_d = np.zeros((self.ni, self.ni), dtype=np.float64)
        for elem_idx, ldofs in partition._sub_elem_maps[idx]:
            Ke = elem_data[elem_idx][2]
            valid_a = [(a_l, ldofs[a_l]) for a_l in range(8) if ldofs[a_l] >= 0]
            loc_pos = [v[0] for v in valid_a]
            glob_pos = [v[1] for v in valid_a]
            A_tilde_d[np.ix_(glob_pos, glob_pos)] += Ke[np.ix_(loc_pos, loc_pos)]
        A_tilde_d = 0.5 * (A_tilde_d + A_tilde_d.T)
        self.A_tilde_i = sp.csr_matrix(A_tilde_d)

        # Analytic exact kernel extraction: n_0 = 3 rigid-body modes on floating subdomains, n_0 = 0 on boundary
        if partition.is_floating[idx]:
            self.K_ker = build_2d_rigid_body_modes(coords[nodes_sub])
            self.n0 = 3
        else:
            self.K_ker = np.zeros((self.ni, 0), dtype=np.float64)
            self.n0 = 0

    def solve_geneo_spectrum(
        self,
        tau_threshold: float = 1.30,
        max_modes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solves B_i v = lambda A_tilde_i v on U_i = {v : K_i^T B_i v = 0}."""
        if self.ni == 0:
            return np.array([]), np.zeros((0, 0)), np.zeros((0, 0))
        A_d = 0.5 * (self.A_tilde_i.toarray() + self.A_tilde_i.toarray().T)
        B_d = 0.5 * (self.B_i.toarray() + self.B_i.toarray().T)

        if self.n0 > 0:
            C_k = B_d @ self.K_ker
            Q_k, _ = la.qr(C_k, mode="full")
            Z0 = Q_k[:, self.n0:]
            ZB = 0.5 * (Z0.T @ B_d @ Z0 + (Z0.T @ B_d @ Z0).T)
            ZA = 0.5 * (Z0.T @ A_d @ Z0 + (Z0.T @ A_d @ Z0).T)
            try:
                w_ge, v_ge = la.eigh(ZB, ZA)
            except la.LinAlgError:
                shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(ZA)))))
                w_ge, v_ge = la.eigh(ZB, ZA + shift * np.eye(ZA.shape[0]))
            idx_desc = np.argsort(w_ge)[::-1]
            evals = w_ge[idx_desc]
            evecs = Z0 @ v_ge[:, idx_desc]
        else:
            try:
                w_ge, v_ge = la.eigh(B_d, A_d)
            except la.LinAlgError:
                shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(A_d)))))
                w_ge, v_ge = la.eigh(B_d, A_d + shift * np.eye(self.ni))
            idx_desc = np.argsort(w_ge)[::-1]
            evals = w_ge[idx_desc]
            evecs = v_ge[:, idx_desc]

        mask = evals > tau_threshold
        sel_evals = evals[mask]
        W_plus = evecs[:, mask]
        if max_modes is not None and W_plus.shape[1] > max_modes:
            sel_evals = sel_evals[:max_modes]
            W_plus = W_plus[:, :max_modes]

        W_full = (
            np.column_stack([self.K_ker, W_plus])
            if (self.n0 > 0 and W_plus.shape[1] > 0)
            else (self.K_ker if self.n0 > 0 else W_plus)
        )
        return sel_evals, W_plus, W_full
