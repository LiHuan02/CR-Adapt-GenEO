"""
src/geneo.py - Neumann-Type Local Operators, Kernel Spaces, and Partition of Unity for GenEO.

Part of Inertia-Certified Reuse and Repair of GenEO Coarse Spaces.
Implements:
1. Neumann-type local matrix:
   A_tilde_i = A_i - diag(s_i), where (s_i)_j = sum_{l not in Omega_i} |A_{j, l}|.
   This guarantees the Energy Partition Lemma (Lemma 3.2):
       sum_i (R_i u)^T A_tilde_i (R_i u) <= k_m u^T A u.
2. Kernel space extraction:
   K_i = ker(A_tilde_i) corresponding to connected components not touching Dirichlet boundary.
3. Constrained generalized eigensolve on U_i = {v : K_i^T B_i v = 0}:
   Z_0^T B_i Z_0 y = lambda Z_0^T A_tilde_i Z_0 y.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.mesh import Mesh2D
from src.overlapping_geneo import OverlappingPartition2D


class NeumannGenEOOperator:
    """
    Constructs Neumann-type local operators for subdomain i:
    - Local Dirichlet matrix: A_i = R_i A R_i^T
    - Neumann-type local matrix: A_tilde_i = A_i - diag(s_i), where (s_i)_j = sum_{l not in Omega_i} |A_{j, l}|
    - POU-weighted operator: B_i = D_i A_i D_i
    - Kernel space: K_i = ker(A_tilde_i), n_0 = dim(K_i)
    - Constrained subspace: U_i = {v in R^{n_i} : K_i^T B_i v = 0}
    """

    def __init__(
        self,
        A: sp.csr_matrix,
        partition: OverlappingPartition2D,
        subdomain_idx: int,
        kernel_tol: float = 1e-6,
    ):
        self.A = A
        self.partition = partition
        self.idx = subdomain_idx
        self.kernel_tol = kernel_tol

        self.R_i = partition.get_restriction(subdomain_idx)
        self.D_i = partition.get_pou(subdomain_idx)
        self.ni = partition.get_subdomain_size(subdomain_idx)

        self._build_operators()

    def _build_operators(self) -> None:
        """Assembles A_i, A_tilde_i (Neumann-type), B_i, and extracts kernel space K_i."""
        if self.ni == 0:
            self.A_i = sp.csr_matrix((0, 0), dtype=np.float64)
            self.A_tilde_i = sp.csr_matrix((0, 0), dtype=np.float64)
            self.B_i = sp.csr_matrix((0, 0), dtype=np.float64)
            self.K_ker = np.zeros((0, 0), dtype=np.float64)
            self.n0 = 0
            return

        # 1. Local Dirichlet matrix
        self.A_i = (self.R_i @ self.A @ self.R_i.T).tocsr()

        # 2. Off-subdomain coupling: (s_i)_j = sum_{l not in Omega_i} |A_{j, l}|
        abs_A = sp.csr_matrix((np.abs(self.A.data), self.A.indices, self.A.indptr), shape=self.A.shape)
        global_row_sums = np.asarray(abs_A.sum(axis=1)).ravel()
        local_target_sums = self.R_i @ global_row_sums

        abs_A_i = sp.csr_matrix((np.abs(self.A_i.data), self.A_i.indices, self.A_i.indptr), shape=self.A_i.shape)
        local_row_sums = np.asarray(abs_A_i.sum(axis=1)).ravel()

        s_i = np.maximum(0.0, local_target_sums - local_row_sums)
        self.s_i = s_i

        # Neumann-type local matrix: A_tilde_i = A_i - diag(s_i)
        shift_diag = sp.dia_matrix((s_i, 0), shape=(self.ni, self.ni)).tocsr()
        self.A_tilde_i = (self.A_i - shift_diag).tocsr()

        # 3. POU-weighted operator: B_i = D_i A_i D_i
        self.B_i = (self.D_i @ self.A_i @ self.D_i).tocsr()

        # 4. Extract exact algebraic kernel space K_i of A_tilde_i in O(n_i) via graph components
        # For an SDDM matrix, sigma_j = sum_l A_{j,l} >= 0 is the global Dirichlet conductance.
        # A connected component C of Omega_i^delta lies in ker(A_tilde_i) iff no node in C is
        # clamped to the outer Dirichlet boundary. When the partition provides an exact
        # topological Dirichlet boundary mask, use it directly so even extreme contrast
        # (gamma >= 10^11 on an interior plate surrounded by an a=1 boundary ring) cannot mask
        # boundary clamping via floating-point cancellation in A.sum(axis=1).
        geom_dmask = getattr(self.partition, "dirichlet_boundary_mask", None)
        use_geom_mask = (
            geom_dmask is not None
            and len(geom_dmask) == self.A.shape[0]
        )
        if use_geom_mask:
            local_dmask = (self.R_i @ np.asarray(geom_dmask, dtype=np.float64)) > 0.5
        else:
            global_signed_row_sums = np.asarray(self.A.sum(axis=1)).ravel()
            local_sigma = self.R_i @ global_signed_row_sums
            local_diag = np.abs(self.A_i.diagonal())

        n_comp, labels = sp.csgraph.connected_components(self.A_i, directed=False)
        ker_cols = []
        for comp_id in range(n_comp):
            mask_c = labels == comp_id
            is_floating = (
                (not bool(np.any(local_dmask[mask_c])))
                if use_geom_mask
                else bool(np.all(np.abs(local_sigma[mask_c]) <= 1e-14 * np.maximum(1.0, local_diag[mask_c])))
            )
            if is_floating:
                v_c = np.zeros(self.ni, dtype=np.float64)
                v_c[mask_c] = 1.0 / np.sqrt(float(np.sum(mask_c)))
                ker_cols.append(v_c)

        self.n0 = len(ker_cols)
        if self.n0 > 0:
            self.K_ker = np.column_stack(ker_cols)
        else:
            self.K_ker = np.zeros((self.ni, 0), dtype=np.float64)

    def solve_geneo_spectrum(
        self,
        tau_threshold: float = 1.30,
        max_modes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solves generalized eigenvalue problem for GenEO coarse space:
        Kernel modes K_i are included unconditionally.
        On U_i = {v : K_i^T B_i v = 0}, solves:
            Z_0^T B_i Z_0 y = lambda Z_0^T A_tilde_i Z_0 y
        and selects modes with lambda > tau_threshold.

        Returns
        -------
        eigenvalues : np.ndarray
            Sorted eigenvalues corresponding to W_plus modes.
        W_plus : np.ndarray
            A_tilde_i-orthonormal modes on U_i with lambda > tau_threshold.
        W_full : np.ndarray
            Combined basis [K_i, W_plus].
        """
        if self.ni == 0:
            return np.array([]), np.zeros((0, 0)), np.zeros((0, 0))

        A_tilde_dense = 0.5 * (self.A_tilde_i.toarray() + self.A_tilde_i.toarray().T)
        B_dense = 0.5 * (self.B_i.toarray() + self.B_i.toarray().T)

        if self.n0 > 0:
            # Constraint matrix: C = B_i @ K_ker
            C = B_dense @ self.K_ker
            _, _, vh = la.svd(C.T)
            Z0 = vh[self.n0:].T  # (ni, ni - n0) basis for U_i

            ZB = 0.5 * (Z0.T @ B_dense @ Z0 + (Z0.T @ B_dense @ Z0).T)
            ZA = 0.5 * (Z0.T @ A_tilde_dense @ Z0 + (Z0.T @ A_tilde_dense @ Z0).T)
            # Regularize ZA minimally for positive definiteness on U_i
            min_diag = np.min(np.diag(ZA))
            if min_diag < 1e-12:
                ZA += 1e-12 * np.eye(ZA.shape[0])

            try:
                w_ge, v_ge = la.eigh(ZB, ZA)
            except la.LinAlgError:
                shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(ZA)))))
                w_ge, v_ge = la.eigh(ZB, ZA + shift * np.eye(ZA.shape[0]))
            w_ge = w_ge[::-1]
            v_ge = v_ge[:, ::-1]

            if max_modes is not None:
                mask = np.zeros(len(w_ge), dtype=bool)
                mask[:min(len(w_ge), max_modes)] = True
            elif tau_threshold <= 0.0:
                mask = np.ones(len(w_ge), dtype=bool)
            else:
                mask = w_ge > tau_threshold

            evals_sel = w_ge[mask]
            W_plus_coords = v_ge[:, mask]
            W_plus = Z0 @ W_plus_coords

            # A_tilde-orthonormalize W_plus while strictly preserving eigenvector ordering
            if W_plus.shape[1] > 0:
                norms = np.sqrt(np.maximum(np.sum(W_plus * (A_tilde_dense @ W_plus), axis=0), 1e-30))
                W_plus = W_plus / norms[None, :]

            W_full = np.column_stack([self.K_ker, W_plus]) if W_plus.shape[1] > 0 else self.K_ker
            return evals_sel, W_plus, W_full
        else:
            try:
                w_ge, v_ge = la.eigh(B_dense, A_tilde_dense)
            except la.LinAlgError:
                shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(A_tilde_dense)))))
                w_ge, v_ge = la.eigh(B_dense, A_tilde_dense + shift * np.eye(self.ni))
            w_ge = w_ge[::-1]
            v_ge = v_ge[:, ::-1]

            if max_modes is not None:
                mask = np.zeros(len(w_ge), dtype=bool)
                mask[:min(len(w_ge), max_modes)] = True
            elif tau_threshold <= 0.0:
                mask = np.ones(len(w_ge), dtype=bool)
            else:
                mask = w_ge > tau_threshold

            evals_sel = w_ge[mask]
            W_plus = v_ge[:, mask]
            if W_plus.shape[1] > 0:
                norms = np.sqrt(np.maximum(np.sum(W_plus * (A_tilde_dense @ W_plus), axis=0), 1e-30))
                W_plus = W_plus / norms[None, :]

            return evals_sel, W_plus, W_plus

    def solve_geneo_spectrum_sparse(
        self,
        tau_threshold: float = 1.30,
        max_modes: Optional[int] = None,
        k_init: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Sparse shift-invert generalized eigensolve on U_i = {v : K_i^T B_i v = 0}
        for large 2D/3D subdomains (avoids O(n_i^3) dense eigh). Uses MKL PARDISO
        for the symmetric indefinite bordered saddle-point operator when available,
        falling back to SciPy SuperLU.
        """
        if self.ni == 0 or (max_modes is not None and max_modes == 0):
            empty = np.zeros((self.ni, 0), dtype=np.float64)
            W_full = self.K_ker if self.n0 > 0 else empty
            return np.zeros(0, dtype=np.float64), empty, W_full

        if self.ni <= 64:
            return self.solve_geneo_spectrum(tau_threshold=tau_threshold, max_modes=max_modes)

        from src.sparse_inertia import PardisoSPD, PardisoSymmetricIndefinite, is_pardiso_available

        A_csc = self.A_tilde_i.tocsc()
        B_csc = self.B_i.tocsc()
        if self.n0 > 0:
            C_k = sp.csc_matrix(B_csc @ self.K_ker)
            Z_0 = sp.csc_matrix((self.n0, self.n0), dtype=np.float64)
            M_bord = sp.bmat([[A_csc, C_k], [C_k.T, Z_0]], format="csc")
        else:
            M_bord = A_csc

        pardiso_solver = None
        try:
            if is_pardiso_available():
                if self.n0 > 0:
                    pardiso_solver = PardisoSymmetricIndefinite(M_bord)
                else:
                    pardiso_solver = PardisoSPD(M_bord)

                def _opinv(x: np.ndarray) -> np.ndarray:
                    if self.n0 > 0:
                        rhs = np.concatenate([x, np.zeros(self.n0, dtype=np.float64)])
                        return pardiso_solver.solve(rhs)[: self.ni]
                    return pardiso_solver.solve(x)
            else:
                lu_b = spla.splu(M_bord)

                def _opinv(x: np.ndarray) -> np.ndarray:
                    if self.n0 > 0:
                        rhs = np.concatenate([x, np.zeros(self.n0, dtype=np.float64)])
                        return lu_b.solve(rhs)[: self.ni]
                    return lu_b.solve(x)

            op_inv = spla.LinearOperator((self.ni, self.ni), matvec=_opinv, dtype=np.float64)
            max_k = max(1, self.ni - self.n0 - 1)
            k_req = min(max(k_init, (max_modes + 2) if max_modes is not None else k_init), max_k)
            evals_sel = np.zeros(0, dtype=np.float64)
            W_plus = np.zeros((self.ni, 0), dtype=np.float64)

            while True:
                mu_sp, evecs_sp = spla.eigsh(
                    A_csc, k=k_req, M=B_csc, sigma=0.0, which="LM", OPinv=op_inv
                )
                valid_mu = mu_sp > 1e-14
                lam_sp = 1.0 / mu_sp[valid_mu]
                vecs_sp = evecs_sp[:, valid_mu]
                order = np.argsort(lam_sp)[::-1]
                lam_sp = lam_sp[order]
                vecs_sp = vecs_sp[:, order]

                if max_modes is not None:
                    if len(lam_sp) >= max_modes or k_req >= max_k:
                        evals_sel = lam_sp[:max_modes]
                        W_plus = vecs_sp[:, :max_modes]
                        break
                else:
                    if (len(lam_sp) > 0 and float(lam_sp[-1]) <= tau_threshold) or k_req >= max_k:
                        mask = np.ones(len(lam_sp), dtype=bool) if tau_threshold <= 0.0 else (lam_sp > tau_threshold)
                        evals_sel = lam_sp[mask]
                        W_plus = vecs_sp[:, mask]
                        break
                k_req = min(max_k, max(k_req * 2, k_req + 8))

            if W_plus.shape[1] > 0:
                AW = A_csc @ W_plus
                norms = np.sqrt(np.maximum(np.sum(W_plus * AW, axis=0), 1e-30))
                W_plus = W_plus / norms[None, :]

            W_full = (
                np.column_stack([self.K_ker, W_plus])
                if (self.n0 > 0 and W_plus.shape[1] > 0)
                else (self.K_ker if self.n0 > 0 else W_plus)
            )
            return evals_sel, W_plus, W_full
        finally:
            if pardiso_solver is not None:
                pardiso_solver.close()


def verify_lemma_l1_energy_partition(
    A: sp.csr_matrix,
    partition: OverlappingPartition2D,
    matrix_type: str = "neumann",
) -> Tuple[float, float, bool]:
    """
    Verifies Lemma 3.2 (Energy Partition Lemma):
        sum_i (R_i u)^T A_tilde_i (R_i u) <= k_m u^T A u for all u.

    Parameters
    ----------
    matrix_type : {'neumann', 'dirichlet'}
        - 'neumann': Neumann-type local operator A_tilde_i = A_i - diag(s_i) (satisfies <= k_m).
        - 'dirichlet': Local Dirichlet principal submatrix A_i = R_i A R_i^T without
          subtracting diag(s_i) (retains cut-edge boundary penalty and violates <= k_m by O(gamma)).

    Returns
    -------
    max_ratio : float
        Maximum generalized eigenvalue lambda_max(sum_i R_i^T M_i R_i, A).
    k_m : float
        Maximum overlap multiplicity.
    holds : bool
        True if max_ratio <= k_m + 1e-10.
    """
    sum_Atilde = sp.csr_matrix(A.shape, dtype=np.float64)
    abs_A = sp.csr_matrix((np.abs(A.data), A.indices, A.indptr), shape=A.shape)
    global_row_sums = np.asarray(abs_A.sum(axis=1)).ravel()

    for i in range(partition.num_subdomains):
        R_i = partition.get_restriction(i)
        A_i = (R_i @ A @ R_i.T).tocsr()

        if matrix_type == "neumann":
            abs_A_i = sp.csr_matrix((np.abs(A_i.data), A_i.indices, A_i.indptr), shape=A_i.shape)
            local_target_sums = R_i @ global_row_sums
            local_row_sums = np.asarray(abs_A_i.sum(axis=1)).ravel()
            s_i = np.maximum(0.0, local_target_sums - local_row_sums)
            shift_diag = sp.dia_matrix((s_i, 0), shape=A_i.shape).tocsr()
            local_op_i = A_i - shift_diag
        elif matrix_type == "dirichlet":
            local_op_i = A_i
        else:
            raise ValueError(f"Unknown matrix_type={matrix_type!r}; expected 'neumann' or 'dirichlet'.")

        sum_Atilde = sum_Atilde + R_i.T @ local_op_i @ R_i

    # Compute largest generalized eigenvalue lambda_max(sum_Atilde, A)
    n_dof = A.shape[0]
    if n_dof <= 400:
        sum_Atilde_dense = 0.5 * (sum_Atilde.toarray() + sum_Atilde.toarray().T)
        A_dense = 0.5 * (A.toarray() + A.toarray().T)
        w = la.eigvalsh(sum_Atilde_dense, A_dense)
        max_ratio = float(np.max(w))
    else:
        # Sparse generalized eigensolve for largest eigenvalue via Cholesky/LU of A
        sum_sym = 0.5 * (sum_Atilde + sum_Atilde.T).tocsc()
        A_csc = A.tocsc()
        lu_A = spla.splu(A_csc)
        # Solve sum_sym v = lambda A v  <=>  A^{-1} sum_sym v = lambda v (self-adjoint in A-inner-product)
        w, _ = spla.eigsh(sum_sym, k=1, M=A_csc, which="LA", Minv=spla.LinearOperator(A.shape, matvec=lu_A.solve))
        max_ratio = float(np.max(w))

    k_m = float(partition.k_m)
    holds = bool(max_ratio <= k_m + 1e-10)

    return max_ratio, k_m, holds
