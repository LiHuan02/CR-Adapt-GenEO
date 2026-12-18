"""
src/overlapping_geneo.py - Algebraic Two-Level Overlapping Schwarz Preconditioner (GenEO Type).

Implements:
1. OverlappingPartition2D:
   - Non-overlapping Cartesian partition extended by delta overlap layers.
   - Algebraic Partition of Unity (POU) D_i satisfying sum_i R_i^T D_i R_i = I.
   - Restriction matrices R_i in sparse CSR format.
   - Subdomain coloring (chromatic number k_c, max overlap multiplicity k_m).
2. LocalGenEOOperator:
   - Local Dirichlet matrix A_i = R_i A R_i^T.
   - Local Dirichlet principal submatrix: A_i = R_i A R_i^T.
   - Local GenEO generalized eigenvalue problem: (D_i A_i D_i) v = lambda A_tilde_i v.
   - Mode extraction by eigenvalue threshold tau* or fixed mode count k.
3. OverlappingTwoLevelPreconditioner:
   - Coarse prolongation R_0^T = [R_1^T D_1 W_1, ..., R_M^T D_M W_M].
   - Coarse Galerkin matrix A_0 = R_0 A R_0^T.
   - Additive Schwarz, Restricted Additive Schwarz (RAS), and Deflation (ADEF1).
4. solve_pcg_geneo:
   - PCG solver with GenEO preconditioner.
   - Exact A-norm error upper bound evaluation via global certificate lower bound mu.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.mesh import Mesh2D


class OverlappingPartition2D:
    """
    Overlapping 2D domain decomposition with algebraic Partition of Unity (POU).

    Given a fine grid with N_f interior nodes and a coarse grid of M_x x M_y subdomains,
    each subdomain Omega_i^0 is extended by delta grid layers into Omega_i^delta.

    Attributes
    ----------
    mesh : Mesh2D
        The fine grid instance.
    num_coarse_x : int
        Number of coarse subdomains in x.
    num_coarse_y : int
        Number of coarse subdomains in y.
    num_subdomains : int
        Total number of subdomains M = num_coarse_x * num_coarse_y.
    overlap : int
        Number of overlap grid layers delta >= 1.
    """

    def __init__(
        self,
        mesh: Mesh2D,
        num_coarse_x: int,
        num_coarse_y: int,
        overlap: int = 2,
    ):
        assert isinstance(num_coarse_x, (int, np.integer)) and num_coarse_x >= 1
        assert isinstance(num_coarse_y, (int, np.integer)) and num_coarse_y >= 1
        assert isinstance(overlap, (int, np.integer)) and overlap >= 1

        self.mesh = mesh
        self.num_coarse_x = int(num_coarse_x)
        self.num_coarse_y = int(num_coarse_y)
        self.num_subdomains = self.num_coarse_x * self.num_coarse_y
        self.overlap = int(overlap)

        self.mx = mesh.nx // self.num_coarse_x
        self.my = mesh.ny // self.num_coarse_y
        self.Nf = mesh.num_interior_nodes

        # Precompute subdomain node sets and restriction operators
        self._non_overlapping_nodes: list[np.ndarray] = []
        self._overlapping_nodes: list[np.ndarray] = []
        self._restrictions: list[sp.csr_matrix] = []

        self._build_partitions()
        self._build_pou()
        self._compute_coloring()

    def _build_partitions(self) -> None:
        """Constructs non-overlapping and overlapping node index sets."""
        nx_int = self.mesh.nx - 1
        ny_int = self.mesh.ny - 1

        # Exact topological mask of interior DOFs adjacent to the outer Dirichlet boundary
        ii_all, jj_all = np.meshgrid(np.arange(nx_int), np.arange(ny_int), indexing="ij")
        self.dirichlet_boundary_mask = (
            (ii_all == 0) | (ii_all == nx_int - 1) | (jj_all == 0) | (jj_all == ny_int - 1)
        ).ravel()

        for idx in range(self.num_subdomains):
            I = idx // self.num_coarse_y
            J = idx % self.num_coarse_y

            # Non-overlapping index ranges in 2D interior node grid
            i_min_0 = I * self.mx
            i_max_0 = min((I + 1) * self.mx - 1, nx_int - 1)
            j_min_0 = J * self.my
            j_max_0 = min((J + 1) * self.my - 1, ny_int - 1)

            if i_min_0 <= i_max_0 and j_min_0 <= j_max_0:
                ig0, jg0 = np.meshgrid(
                    np.arange(i_min_0, i_max_0 + 1),
                    np.arange(j_min_0, j_max_0 + 1),
                    indexing="ij",
                )
                nodes_0 = np.ascontiguousarray((ig0 * ny_int + jg0).ravel(), dtype=np.int64)
            else:
                nodes_0 = np.array([], dtype=np.int64)

            self._non_overlapping_nodes.append(nodes_0)

            # Overlapping index ranges extended by delta layers
            i_min_d = max(0, i_min_0 - self.overlap)
            i_max_d = min(nx_int - 1, i_max_0 + self.overlap)
            j_min_d = max(0, j_min_0 - self.overlap)
            j_max_d = min(ny_int - 1, j_max_0 + self.overlap)

            if i_min_d <= i_max_d and j_min_d <= j_max_d:
                igd, jgd = np.meshgrid(
                    np.arange(i_min_d, i_max_d + 1),
                    np.arange(j_min_d, j_max_d + 1),
                    indexing="ij",
                )
                nodes_d = np.ascontiguousarray((igd * ny_int + jgd).ravel(), dtype=np.int64)
            else:
                nodes_d = np.array([], dtype=np.int64)

            self._overlapping_nodes.append(nodes_d)

            # Sparse restriction operator R_i of shape (n_i, Nf)
            ni = len(nodes_d)
            if ni > 0:
                row = np.arange(ni, dtype=np.int32)
                col = np.asarray(nodes_d, dtype=np.int32)
                data = np.ones(ni, dtype=np.float64)
                R_i = sp.csr_matrix((data, (row, col)), shape=(ni, self.Nf))
            else:
                R_i = sp.csr_matrix((0, self.Nf), dtype=np.float64)

            self._restrictions.append(R_i)

    def _build_pou(self) -> None:
        """
        Builds algebraic Partition of Unity (POU) matrices D_i.

        For each global node j, multiplicity mu(j) = sum_i 1_{j in Omega_i^delta}.
        Local diagonal entry (D_i)_kk = 1.0 / mu(j).
        This guarantees sum_i R_i^T D_i R_i = I_Nf.
        """
        multiplicity = np.zeros(self.Nf, dtype=np.float64)
        for nodes_d in self._overlapping_nodes:
            if len(nodes_d) > 0:
                multiplicity[nodes_d] += 1.0

        assert np.all(multiplicity >= 1.0), "Every interior node must belong to at least one subdomain!"

        self._multiplicity = multiplicity
        self._pou_diagonals: list[np.ndarray] = []
        self._pou_matrices: list[sp.dia_matrix] = []

        for nodes_d in self._overlapping_nodes:
            ni = len(nodes_d)
            if ni > 0:
                d_diag = 1.0 / multiplicity[nodes_d]
                D_i = sp.dia_matrix((d_diag, 0), shape=(ni, ni)).tocsr()
            else:
                d_diag = np.array([], dtype=np.float64)
                D_i = sp.csr_matrix((0, 0), dtype=np.float64)

            self._pou_diagonals.append(d_diag)
            self._pou_matrices.append(D_i)

    def _compute_coloring(self) -> None:
        """
        Computes subdomain graph coloring to determine chromatic number k_c
        and maximum overlap multiplicity k_m.
        """
        self.k_m = int(np.max(self._multiplicity))

        # Adjacency matrix of subdomains based on shared overlapping nodes
        adj = np.zeros((self.num_subdomains, self.num_subdomains), dtype=bool)
        for i in range(self.num_subdomains):
            nodes_i = set(self._overlapping_nodes[i])
            for j in range(i + 1, self.num_subdomains):
                if len(nodes_i.intersection(self._overlapping_nodes[j])) > 0:
                    adj[i, j] = True
                    adj[j, i] = True

        # Greedy coloring
        colors = np.full(self.num_subdomains, -1, dtype=int)
        for i in range(self.num_subdomains):
            neighbor_colors = {colors[j] for j in range(self.num_subdomains) if adj[i, j] and colors[j] != -1}
            color = 0
            while color in neighbor_colors:
                color += 1
            colors[i] = color

        self.k_c = int(np.max(colors)) + 1
        self.subdomain_colors = colors

    def verify_pou_identity(self, tol: float = 1e-14) -> bool:
        """
        Verifies that sum_i R_i^T D_i R_i == I_Nf.
        """
        accum = np.zeros(self.Nf, dtype=np.float64)
        for i in range(self.num_subdomains):
            nodes_d = self._overlapping_nodes[i]
            if len(nodes_d) > 0:
                accum[nodes_d] += self._pou_diagonals[i]
        diff = np.max(np.abs(accum - 1.0))
        return bool(diff < tol)

    def get_restriction(self, i: int) -> sp.csr_matrix:
        """Returns restriction matrix R_i of shape (n_i, Nf)."""
        return self._restrictions[i]

    def get_pou(self, i: int) -> sp.csr_matrix:
        """Returns POU diagonal matrix D_i of shape (n_i, n_i)."""
        return self._pou_matrices[i]

    def get_overlapping_nodes(self, i: int) -> np.ndarray:
        """Returns 1D array of interior node indices in Omega_i^delta."""
        return self._overlapping_nodes[i]

    def get_subdomain_size(self, i: int) -> int:
        """Returns number of DOFs in Omega_i^delta."""
        return len(self._overlapping_nodes[i])


class LocalGenEOOperator:
    """
    Constructs local GenEO operators and solves the local generalized eigenvalue problem.

    For subdomain i:
    - Dirichlet submatrix: A_i = R_i A R_i^T
    - Local operator (Dirichlet reference): A_tilde_i = A_i
    - POU-weighted operator: B_i = D_i A_i D_i
    - Generalized eigenvalue problem:
          B_i v = lambda A_tilde_i v
    """

    def __init__(
        self,
        A: sp.csr_matrix,
        partition: OverlappingPartition2D,
        subdomain_idx: int,
    ):
        self.A = A
        self.partition = partition
        self.idx = subdomain_idx

        self.R_i = partition.get_restriction(subdomain_idx)
        self.D_i = partition.get_pou(subdomain_idx)
        self.ni = partition.get_subdomain_size(subdomain_idx)

        self._build_operators()

    def _build_operators(self) -> None:
        """Assembles A_i, A_tilde_i, and B_i."""
        if self.ni == 0:
            self.A_i = sp.csr_matrix((0, 0), dtype=np.float64)
            self.A_tilde_i = sp.csr_matrix((0, 0), dtype=np.float64)
            self.B_i = sp.csr_matrix((0, 0), dtype=np.float64)
            return

        # Local Dirichlet principal submatrix A_i = R_i A R_i^T
        self.A_i = (self.R_i @ self.A @ self.R_i.T).tocsr()

        # Cut-edge flux vector s_i = R_i |A| 1 - |A_i| 1 (retained for diagnostics)
        abs_A = sp.csr_matrix((np.abs(self.A.data), self.A.indices, self.A.indptr), shape=self.A.shape)
        global_row_sums = np.asarray(abs_A.sum(axis=1)).ravel()
        local_target_sums = self.R_i @ global_row_sums

        abs_A_i = sp.csr_matrix((np.abs(self.A_i.data), self.A_i.indices, self.A_i.indptr), shape=self.A_i.shape)
        local_row_sums = np.asarray(abs_A_i.sum(axis=1)).ravel()

        self.boundary_flux_diag = np.maximum(0.0, local_target_sums - local_row_sums)
        self.A_tilde_i = self.A_i.copy()

        # B_i = D_i A_i D_i
        self.B_i = (self.D_i @ self.A_i @ self.D_i).tocsr()

    def solve_geneo_spectrum(
        self,
        tau_threshold: Optional[float] = None,
        num_modes: Optional[int] = None,
        tau_star: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Solves local generalized eigenvalue problem B_i v = lambda A_tilde_i v.

        Eigenvalues are sorted in descending order: lambda_1 >= lambda_2 >= ... >= lambda_n.

        Parameters
        ----------
        tau_threshold : float, optional
            Select all modes with lambda_j >= tau_threshold.
        num_modes : int, optional
            Select top num_modes modes with largest eigenvalues.
        tau_star : float, optional
            Alias for tau_threshold.

        Returns
        -------
        eigenvalues : np.ndarray
            Sorted eigenvalues in descending order.
        eigenvectors : np.ndarray
            Matrix W_i of shape (n_i, r) normalized such that W_i^T A_tilde_i W_i = I.
        """
        if tau_threshold is None and tau_star is not None:
            tau_threshold = tau_star

        if self.ni == 0:
            return np.array([]), np.zeros((0, 0))

        # For typical subdomain sizes (e.g. ni <= 2000), dense solver is highly robust and accurate
        B_dense = self.B_i.toarray()
        # Symmetrize numerically
        B_dense = 0.5 * (B_dense + B_dense.T)
        A_tilde_dense = self.A_tilde_i.toarray()
        A_tilde_dense = 0.5 * (A_tilde_dense + A_tilde_dense.T)

        # eigh returns ascending order
        w, v = la.eigh(B_dense, A_tilde_dense)

        # Reverse to descending order
        w = w[::-1]
        v = v[:, ::-1]

        # Clean numerical round-off < 0
        w = np.maximum(w, 0.0)

        # Filter modes
        if tau_threshold is not None:
            mask = w >= tau_threshold
            selected_w = w[mask]
            selected_v = v[:, mask]
            if len(selected_w) == 0:
                # Keep at least the single leading mode
                selected_w = w[:1]
                selected_v = v[:, :1]
        elif num_modes is not None:
            k = min(int(num_modes), self.ni)
            selected_w = w[:k]
            selected_v = v[:, :k]
        else:
            selected_w = w
            selected_v = v

        return selected_w, selected_v


class OverlappingTwoLevelPreconditioner:
    """
    Two-Level Overlapping Schwarz Preconditioner with GenEO Coarse Space.

    Supports:
    - 'additive': M^{-1} = R_0^T A_0^{-1} R_0 + sum_i R_i^T A_i^{-1} R_i
    - 'deflation': ADEF1 balanced coarse grid correction
    - 'multiplicative': Symmetric two-level V-cycle

    Attributes
    ----------
    partition : OverlappingPartition2D
        The overlapping domain decomposition partition.
    local_spaces : list[np.ndarray]
        List of local coarse bases W_i for each subdomain.
    R0_T : sp.csr_matrix
        Global coarse prolongation operator of shape (Nf, Nc).
    A0 : np.ndarray or sp.csc_matrix
        Coarse Galerkin operator of shape (Nc, Nc).
    """

    def __init__(
        self,
        A: sp.csr_matrix,
        partition: OverlappingPartition2D,
        local_spaces: Sequence[np.ndarray],
        variant: str = "deflation",
    ):
        self.A = A
        self.partition = partition
        self.local_spaces = list(local_spaces)
        assert variant in ("additive", "deflation", "multiplicative"), (
            f"Unsupported variant: {variant}"
        )
        self.variant = variant

        self._build_coarse_operator()
        self._build_subdomain_solvers()

    def _build_coarse_operator(self) -> None:
        """Assembles R_0^T = [R_1^T D_1 W_1, ..., R_M^T D_M W_M] and A_0 = R_0 A R_0^T."""
        prolongation_blocks = []
        total_coarse_dofs = 0

        for i, W_i in enumerate(self.local_spaces):
            if W_i.size == 0:
                continue
            # Phi_i = R_i^T (D_i W_i)
            R_i = self.partition.get_restriction(i)
            D_i = self.partition.get_pou(i)
            # D_i is diagonal CSR, W_i is dense (n_i, r_i)
            DW_i = D_i @ W_i
            Phi_i = R_i.T @ DW_i
            prolongation_blocks.append(Phi_i)
            total_coarse_dofs += W_i.shape[1]

        if total_coarse_dofs == 0:
            raise ValueError("Total coarse dimension is zero! At least one mode required.")

        # Horizontally stack into R_0^T of shape (Nf, Nc)
        if isinstance(prolongation_blocks[0], np.ndarray):
            self.R0_T = sp.csr_matrix(np.hstack(prolongation_blocks))
        else:
            self.R0_T = sp.hstack(prolongation_blocks, format="csr")

        self.R0 = self.R0_T.T.tocsr()
        self.Nc = total_coarse_dofs

        # Assemble coarse Galerkin matrix A_0 = R_0 A R_0^T
        self.A0 = (self.R0 @ self.A @ self.R0_T).tocsr()

        # Factorize coarse operator
        if self.Nc <= 3000:
            A0_dense = self.A0.toarray()
            A0_dense = 0.5 * (A0_dense + A0_dense.T)
            # Cholesky factorization
            self._cho_A0 = la.cho_factor(A0_dense)
            self._use_dense_coarse = True
        else:
            self._lu_A0 = spla.splu(self.A0.tocsc())
            self._use_dense_coarse = False

    def _build_subdomain_solvers(self) -> None:
        """Factorizes local Dirichlet submatrices A_i = R_i A R_i^T."""
        self._local_solvers = []
        for i in range(self.partition.num_subdomains):
            R_i = self.partition.get_restriction(i)
            ni = self.partition.get_subdomain_size(i)
            if ni == 0:
                self._local_solvers.append(None)
                continue
            A_i = (R_i @ self.A @ R_i.T).tocsc()
            # Factorize with splu
            lu_i = spla.splu(A_i)
            self._local_solvers.append(lu_i)

    def solve_coarse(self, r: np.ndarray) -> np.ndarray:
        """Solves A_0 u_c = r."""
        if self._use_dense_coarse:
            return la.cho_solve(self._cho_A0, r)
        return self._lu_A0.solve(r)

    def apply_one_level(self, r: np.ndarray) -> np.ndarray:
        """Applies one-level Additive Schwarz smoother: sum_i R_i^T A_i^{-1} R_i r."""
        out = np.zeros_like(r)
        for i, lu_i in enumerate(self._local_solvers):
            if lu_i is None:
                continue
            R_i = self.partition.get_restriction(i)
            local_r = R_i @ r
            local_sol = lu_i.solve(local_r)
            out += R_i.T @ local_sol
        return out

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Applies two-level preconditioner M^{-1} r."""
        if self.variant == "additive":
            # Coarse solve
            rc = self.R0 @ r
            uc = self.solve_coarse(rc)
            coarse_corr = self.R0_T @ uc
            # Fine solve
            fine_corr = self.apply_one_level(r)
            return coarse_corr + fine_corr

        elif self.variant == "deflation":
            # ADEF1 balanced preconditioner
            # u1 = R_0^T A_0^{-1} R_0 r
            rc = self.R0 @ r
            u1 = self.R0_T @ self.solve_coarse(rc)
            # r1 = r - A u1
            r1 = r - self.A @ u1
            # u2 = M_1^{-1} r1
            u2 = self.apply_one_level(r1)
            # u = u1 + u2 - R_0^T A_0^{-1} R_0 A u2
            Au2 = self.A @ u2
            corr2 = self.R0_T @ self.solve_coarse(self.R0 @ Au2)
            return u1 + u2 - corr2

        elif self.variant == "multiplicative":
            # In overlapping Schwarz, undamped Additive Schwarz has rho(M_1^{-1} A) up to k_m.
            # Damping by omega = 1.0 / k_m ensures rho(omega M_1^{-1} A) <= 1, guaranteeing contractivity.
            omega = 1.0 / float(self.partition.k_m)
            # Pre-smoothing
            u = omega * self.apply_one_level(r)
            # Coarse correction on residual
            res = r - self.A @ u
            rc = self.R0 @ res
            u += self.R0_T @ self.solve_coarse(rc)
            # Post-smoothing
            res2 = r - self.A @ u
            u += omega * self.apply_one_level(res2)
            return u

    def as_linear_operator(self) -> spla.LinearOperator:
        """Wraps preconditioner as a scipy.sparse.linalg.LinearOperator."""
        return spla.LinearOperator(
            shape=self.A.shape,
            matvec=self.apply,
            dtype=np.float64,
        )


def solve_pcg_geneo(
    A: sp.csr_matrix,
    f: np.ndarray,
    preconditioner: OverlappingTwoLevelPreconditioner,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-8,
    max_iter: int = 500,
    mu_lower_bound: Optional[float] = None,
    stopping_criterion: str = "residual",
) -> tuple[np.ndarray, list[float], int, dict[str, Any]]:
    """
    Solves A u = f using PCG with the GenEO two-level overlapping preconditioner.

    Parameters
    ----------
    A : sp.csr_matrix
        Global fine-grid SPD matrix.
    f : np.ndarray
        Right-hand side vector.
    preconditioner : OverlappingTwoLevelPreconditioner
        Two-level preconditioner instance.
    x0 : np.ndarray, optional
        Initial guess (default: zero vector).
    tol : float
        Tolerance for convergence.
    max_iter : int
        Maximum PCG iterations.
    mu_lower_bound : float, optional
        Certified lower bound mu <= lambda_min(M^{-1} A).
        Enables exact A-norm error upper bound evaluation: ||e_k||_A <= sqrt((r_k, z_k) / mu).
    stopping_criterion : str
        'residual': ||r_k||_2 / ||f||_2 <= tol.
        'a_norm': ||e_k||_A <= tol * ||u||_A (requires mu_lower_bound).

    Returns
    -------
    u : np.ndarray
        Approximate solution.
    res_history : list[float]
        Relative residual history ||r_k||_2 / ||f||_2.
    iters : int
        Number of iterations performed.
    diagnostics : dict
        Additional metrics including estimated A-norm error bounds.
    """
    norm_f = la.norm(f)
    if norm_f == 0.0:
        zeros = np.zeros_like(f)
        return zeros, [0.0], 0, {
            "residual_history": [0.0],
            "a_norm_error_bound_history": [0.0],
            "stopping_reason": "zero_rhs",
        }

    x = np.zeros_like(f) if x0 is None else x0.copy()
    r = f - A @ x
    norm_r0 = la.norm(r)

    rel_res = norm_r0 / norm_f
    res_history = [rel_res]
    a_norm_bound_history = []

    if rel_res <= tol and stopping_criterion == "residual":
        return x, res_history, 0, {
            "residual_history": res_history,
            "a_norm_error_bound_history": [],
            "stopping_reason": "initial_residual_below_tol",
        }

    z = preconditioner.apply(r)
    p = z.copy()
    rz_old = float(np.dot(r, z))

    # Evaluate initial A-norm bound if mu is provided
    if mu_lower_bound is not None and mu_lower_bound > 0.0:
        a_err_bound = np.sqrt(max(0.0, rz_old) / mu_lower_bound)
        a_norm_bound_history.append(a_err_bound)

    iters = 0
    while iters < max_iter:
        iters += 1
        Ap = A @ p
        pAp = float(np.dot(p, Ap))

        if pAp <= 0.0:
            # Breakdown detected
            break

        alpha = rz_old / pAp
        x += alpha * p
        r -= alpha * Ap

        norm_r = la.norm(r)
        rel_res = norm_r / norm_f
        res_history.append(rel_res)

        z = preconditioner.apply(r)
        rz_new = float(np.dot(r, z))

        if mu_lower_bound is not None and mu_lower_bound > 0.0:
            a_err_bound = np.sqrt(max(0.0, rz_new) / mu_lower_bound)
            a_norm_bound_history.append(a_err_bound)

            if stopping_criterion in ("a_norm", "certified_a_norm"):
                norm_u_approx = np.sqrt(max(1e-12, float(np.dot(x, A @ x))))
                # Rigorous certified relative stopping criterion:
                # ||e_k||_A / ||u||_A <= a_err_bound / (||u_k||_A - a_err_bound) <= tol
                # <=> a_err_bound <= (tol / (1.0 + tol)) * norm_u_approx
                tol_factor = tol / (1.0 + tol)
                if a_err_bound <= tol_factor * norm_u_approx:
                    break
            elif stopping_criterion == "a_norm_abs":
                if a_err_bound <= tol:
                    break

        if stopping_criterion == "residual" and rel_res <= tol:
            break

        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new

    diagnostics = {
        "residual_history": res_history,
        "a_norm_error_bound_history": a_norm_bound_history,
        "stopping_reason": "converged" if (iters < max_iter or rel_res <= tol) else "max_iter_reached",
        "coarse_dimension": preconditioner.Nc,
        "subdomain_chromatic_number": preconditioner.partition.k_c,
        "subdomain_max_overlap": preconditioner.partition.k_m,
    }

    return x, res_history, iters, diagnostics
