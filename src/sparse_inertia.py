"""
src/sparse_inertia.py - Sparse Symmetric Indefinite Haynsworth Inertia Engine via Intel MKL PARDISO.

Part of Inertia-Certified Reuse and Repair of GenEO Coarse Spaces.
Implements Theorem 4.3 (Haynsworth inertia additivity) using Intel MKL PARDISO
(mtype = -2, real symmetric indefinite Bunch-Kaufman 1x1/2x2 pivoting) to compute
exact bordered matrix inertia n_-(K_i(tau)) in O(n_i^1.5) (2D) / O(n_i^2) (3D)
without forming dense n_i x n_i arrays:
    n_-(K_i(tau)) = n_-(H_i(tau)) + n_-(-C_i^T H_i(tau)^{-1} C_i),
with automatic sparse bordered PARDISO fallback if H_i(tau) has perturbed pivots.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


_MKL_LIB: Optional[ctypes.CDLL] = None
_MKL_SEARCHED: bool = False


def _load_mkl_library() -> Optional[ctypes.CDLL]:
    """Lazily locates and loads Intel MKL runtime (mkl_rt) and binds pardiso."""
    global _MKL_LIB, _MKL_SEARCHED
    if _MKL_SEARCHED:
        return _MKL_LIB
    _MKL_SEARCHED = True

    candidates = []
    # 1. Search inside active Python prefix (uv / venv / conda)
    prefix = sys.prefix
    if os.name == "nt":
        bin_dirs = [
            os.path.join(prefix, "Library", "bin"),
            os.path.join(prefix, "Scripts"),
            os.path.join(prefix, "DLLs"),
            os.path.join(prefix, "Lib", "site-packages", "mkl", "lib"),
        ]
        for d in bin_dirs:
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
                candidates.extend(sorted(glob.glob(os.path.join(d, "mkl_rt*.dll")), reverse=True))
        candidates.extend(["mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll"])
    else:
        lib_dirs = [
            os.path.join(prefix, "lib"),
            os.path.join(prefix, "lib64"),
        ]
        for d in lib_dirs:
            if os.path.isdir(d):
                candidates.extend(sorted(glob.glob(os.path.join(d, "libmkl_rt*")), reverse=True))
        candidates.extend(["libmkl_rt.so.2", "libmkl_rt.so", "libmkl_rt.dylib"])

    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            if not hasattr(lib, "pardiso"):
                continue
            # Configure pardiso C prototype
            c_int_p = ctypes.POINTER(ctypes.c_int32)
            c_dbl_p = ctypes.POINTER(ctypes.c_double)
            c_void_p = ctypes.c_void_p
            lib.pardiso.argtypes = [
                c_void_p,   # pt
                c_int_p,    # maxfct
                c_int_p,    # mnum
                c_int_p,    # mtype
                c_int_p,    # phase
                c_int_p,    # n
                c_dbl_p,    # a
                c_int_p,    # ia
                c_int_p,    # ja
                c_int_p,    # perm
                c_int_p,    # nrhs
                c_int_p,    # iparm
                c_int_p,    # msglvl
                c_dbl_p,    # b
                c_dbl_p,    # x
                c_int_p,    # error
            ]
            lib.pardiso.restype = None

            # Enforce MKL thread count from environment (default 1 for reproducible timings)
            if hasattr(lib, "MKL_Set_Num_Threads"):
                lib.MKL_Set_Num_Threads.argtypes = [ctypes.c_int32]
                lib.MKL_Set_Num_Threads.restype = None
                n_threads = int(os.environ.get("MKL_NUM_THREADS", "1"))
                lib.MKL_Set_Num_Threads(ctypes.c_int32(max(1, n_threads)))

            _MKL_LIB = lib
            return _MKL_LIB
        except OSError:
            continue

    _MKL_LIB = None
    return None


def is_pardiso_available() -> bool:
    """Returns True iff Intel MKL PARDISO is available via mkl_rt."""
    return _load_mkl_library() is not None


def _to_upper_csr_1based(M: sp.spmatrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Converts a symmetric sparse matrix M to 1-based upper-triangular CSR arrays
    (a, ia, ja) with explicit diagonal entries (including zeros) and sorted column indices,
    as strictly required by MKL PARDISO for mtype = -2.
    """
    n = M.shape[0]
    M_sym = (0.5 * (M + M.T)).tocoo()
    # Keep upper triangle only (col >= row)
    mask = M_sym.col >= M_sym.row
    rows = M_sym.row[mask]
    cols = M_sym.col[mask]
    data = M_sym.data[mask]

    # Append explicit structural diagonal (0.0) so every (i, i) exists in CSR
    diag_idx = np.arange(n, dtype=np.int32)
    rows_all = np.concatenate([rows.astype(np.int32, copy=False), diag_idx])
    cols_all = np.concatenate([cols.astype(np.int32, copy=False), diag_idx])
    data_all = np.concatenate([data.astype(np.float64, copy=False), np.zeros(n, dtype=np.float64)])

    U = sp.coo_matrix((data_all, (rows_all, cols_all)), shape=(n, n), dtype=np.float64).tocsr()
    U.sum_duplicates()
    U.sort_indices()

    ia = np.ascontiguousarray(U.indptr.astype(np.int32) + 1)
    ja = np.ascontiguousarray(U.indices.astype(np.int32) + 1)
    a = np.ascontiguousarray(U.data, dtype=np.float64)
    return a, ia, ja


class PardisoSymmetricIndefinite:
    """
    Context-managed MKL PARDISO real symmetric indefinite (mtype = -2) solver
    exposing exact eigenvalue inertia (iparm[21] positive, iparm[22] negative),
    perturbed pivot diagnostics (iparm[13]), and fast multi-RHS solves.
    """

    def __init__(self, M: sp.spmatrix, pivot_perturbation_exp: int = 13, use_matching: bool = True):
        self._lib = _load_mkl_library()
        if self._lib is None:
            raise RuntimeError("Intel MKL PARDISO (mkl_rt) is not available.")

        self.n = int(M.shape[0])
        self._pt = np.zeros(64, dtype=np.int64)
        self._iparm = np.zeros(64, dtype=np.int32)
        self._maxfct = ctypes.c_int32(1)
        self._mnum = ctypes.c_int32(1)
        self._mtype = ctypes.c_int32(-2)  # Real symmetric indefinite
        self._msglvl = ctypes.c_int32(0)
        self._n_c = ctypes.c_int32(self.n)
        self._perm = np.zeros(max(1, self.n), dtype=np.int32)
        self._closed = False

        # Configure exact-inertia symmetric indefinite PARDISO parameters
        self._iparm[0] = 1                          # Use custom iparm
        self._iparm[1] = 2                          # METIS fill-reducing ordering
        self._iparm[7] = 2                          # Max iterative refinement steps
        self._iparm[9] = int(pivot_perturbation_exp)  # 10^(-13) pivot perturbation
        self._iparm[10] = 1 if use_matching else 0  # Enable symmetric scaling
        self._iparm[12] = 1 if use_matching else 0  # Enable weighted matching
        self._iparm[17] = -1                        # Report nnz in factors
        self._iparm[18] = 0                         # Disable MFLOPS report
        self._iparm[20] = 1                         # 1x1 and 2x2 Bunch-Kaufman pivoting
        self._iparm[23] = 0                         # Classic mode (required for exact iparm[21:23])
        self._iparm[34] = 0                         # 1-based indexing

        self._a, self._ia, self._ja = _to_upper_csr_1based(M)

        self.n_pos: int = 0
        self.n_neg: int = 0
        self.n_zero: int = 0
        self.n_perturbed: int = 0
        self.nnz_factors: int = 0
        self.factorize()

    def _call(self, phase: int, nrhs: int = 0, b: Optional[np.ndarray] = None, x: Optional[np.ndarray] = None) -> int:
        phase_c = ctypes.c_int32(phase)
        nrhs_c = ctypes.c_int32(nrhs)
        err_c = ctypes.c_int32(0)
        b_ptr = b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if b is not None else ctypes.POINTER(ctypes.c_double)()
        x_ptr = x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if x is not None else ctypes.POINTER(ctypes.c_double)()

        self._lib.pardiso(
            self._pt.ctypes.data_as(ctypes.c_void_p),
            ctypes.byref(self._maxfct),
            ctypes.byref(self._mnum),
            ctypes.byref(self._mtype),
            ctypes.byref(phase_c),
            ctypes.byref(self._n_c),
            self._a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            self._ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._ja.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._perm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(nrhs_c),
            self._iparm.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(self._msglvl),
            b_ptr,
            x_ptr,
            ctypes.byref(err_c),
        )
        return int(err_c.value)

    def factorize(self) -> None:
        """Runs PARDISO phase 12 (symbolic analysis + numerical LDL^T factorization)."""
        if self.n == 0:
            return
        err = self._call(phase=12, nrhs=0)
        if err != 0:
            self.close()
            raise RuntimeError(f"MKL PARDISO phase=12 failed with error code {err}.")
        self.n_pos = int(self._iparm[21])
        self.n_neg = int(self._iparm[22])
        self.n_zero = max(0, self.n - self.n_pos - self.n_neg)
        self.n_perturbed = int(self._iparm[13])
        self.nnz_factors = int(self._iparm[17])

    def solve(self, B: np.ndarray) -> np.ndarray:
        """Solves M X = B for 1D vector or 2D dense multi-RHS matrix B (Fortran layout)."""
        if self.n == 0:
            return np.zeros_like(B, dtype=np.float64)
        is_1d = B.ndim == 1
        B_2d = B[:, None] if is_1d else B
        nrhs = int(B_2d.shape[1])
        if nrhs == 0:
            return np.zeros((self.n, 0), dtype=np.float64)
        B_f = np.asfortranarray(B_2d, dtype=np.float64)
        X_f = np.empty((self.n, nrhs), dtype=np.float64, order="F")
        err = self._call(phase=33, nrhs=nrhs, b=B_f, x=X_f)
        if err != 0:
            raise RuntimeError(f"MKL PARDISO phase=33 solve failed with error code {err}.")
        return X_f[:, 0] if is_1d else np.ascontiguousarray(X_f)

    def close(self) -> None:
        """Releases all internal PARDISO memory (phase = -1)."""
        if not self._closed and self._lib is not None and self.n > 0:
            self._call(phase=-1, nrhs=0)
            self._closed = True

    def __enter__(self) -> "PardisoSymmetricIndefinite":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class PardisoSPD(PardisoSymmetricIndefinite):
    """
    MKL PARDISO real symmetric positive definite (mtype = 2) sparse Cholesky solver
    with METIS fill-reducing ordering for fast 3D local Dirichlet solves A_i^{-1}.
    """

    def __init__(self, M: sp.spmatrix):
        self._lib = _load_mkl_library()
        if self._lib is None:
            raise RuntimeError("Intel MKL PARDISO (mkl_rt) is not available.")

        self.n = int(M.shape[0])
        self._pt = np.zeros(64, dtype=np.int64)
        self._iparm = np.zeros(64, dtype=np.int32)
        self._maxfct = ctypes.c_int32(1)
        self._mnum = ctypes.c_int32(1)
        self._mtype = ctypes.c_int32(2)  # Real symmetric positive definite
        self._msglvl = ctypes.c_int32(0)
        self._n_c = ctypes.c_int32(self.n)
        self._perm = np.zeros(max(1, self.n), dtype=np.int32)
        self._closed = False

        self._iparm[0] = 1
        self._iparm[1] = 2   # METIS fill-reducing ordering
        self._iparm[7] = 0   # No extra refinement needed for well-conditioned SPD solves
        self._iparm[17] = -1
        self._iparm[18] = 0
        self._iparm[34] = 0  # 1-based indexing

        self._a, self._ia, self._ja = _to_upper_csr_1based(M)
        self.n_pos = self.n
        self.n_neg = 0
        self.n_zero = 0
        self.n_perturbed = 0
        self.nnz_factors = 0
        if self.n > 0:
            err = self._call(phase=12, nrhs=0)
            if err != 0:
                self.close()
                raise RuntimeError(f"MKL PARDISO SPD phase=12 failed with error code {err}.")
            self.nnz_factors = int(self._iparm[17])


@dataclass
class SparseHaynsworthResult:
    """Diagnostics for sparse symmetric indefinite Haynsworth inertia evaluation."""
    n_neg: int
    n_pos: int
    is_stable: bool
    rcond_schur: float
    rho_schur: float
    n_perturbed_pivots: int
    used_direct_bordered: bool
    factor_time_ms: float
    schur_time_ms: float
    total_time_ms: float
    nnz_factors: int
    rcond_H: float = 1.0
    schur_cancel_amp: float = 1.0
    norm_H_eq_1: float = 1.0
    inv_sqrt_H: Optional[np.ndarray] = None
    col_inv_C: Optional[np.ndarray] = None
    s_inv_S: Optional[np.ndarray] = None
    norm_S_eq_1: float = 1.0
    norm2_K_inv_lb: float = 0.0
    X_sS_abs: Optional[np.ndarray] = None
    norm_K_eq_1: float = 1.0


def _estimate_sparse_rcond_1(M_csr: sp.csr_matrix, solver: PardisoSymmetricIndefinite) -> float:
    """
    Fast Hager-style 1-norm reciprocal condition estimator for symmetric sparse M_csr
    using 2-3 cheap triangular solves against an already-factored PARDISO handle.
    """
    n = int(M_csr.shape[0])
    if n == 0:
        return 1.0
    norm_1 = float(np.max(np.abs(M_csr).sum(axis=1)))
    if not np.isfinite(norm_1) or norm_1 <= 0.0:
        return 0.0
    try:
        x = np.full(n, 1.0 / n, dtype=np.float64)
        w = solver.solve(x)
        gamma_est = float(np.sum(np.abs(w)))
        xi = np.where(w >= 0.0, 1.0, -1.0)
        z = solver.solve(xi)
        idx_max = int(np.argmax(np.abs(z)))
        if abs(float(z[idx_max])) > float(np.dot(z, x)):
            e_j = np.zeros(n, dtype=np.float64)
            e_j[idx_max] = 1.0
            w2 = solver.solve(e_j)
            gamma_est = max(gamma_est, float(np.sum(np.abs(w2))))
        if not np.isfinite(gamma_est) or gamma_est <= 0.0:
            return 0.0
        return float(min(1.0, 1.0 / max(norm_1 * gamma_est, 1.0)))
    except Exception:
        return 0.0


def count_negative_eigenvalues_sparse_haynsworth(
    H_sp: sp.spmatrix,
    C_dense: Optional[np.ndarray] = None,
    rcond_tol: float = 1e-12,
    diagonal_scaling: bool = True,
) -> SparseHaynsworthResult:
    """
    Computes exact negative inertia n_-(K) of the bordered symmetric saddle-point matrix
        K = [[H_sp, C_dense], [C_dense^T, 0]]
    using Theorem 4.3 (Haynsworth inertia additivity) powered by Intel MKL PARDISO:
        n_-(K) = n_-(H_s) + n_-(-C_s^T H_s^{-1} C_s),
    where H_s = D_H H_sp D_H is symmetrically diagonally equilibrated.
    If H_s exhibits any perturbed pivots (near-singular H_s), automatically falls back
    to direct sparse PARDISO factorization of the full bordered sparse matrix K_s.
    """
    from src.certify import count_negative_eigenvalues_ldl

    t_all0 = time.perf_counter()
    n = int(H_sp.shape[0])
    r_prime = 0 if (C_dense is None or C_dense.size == 0) else int(C_dense.shape[1])

    if n == 0:
        return SparseHaynsworthResult(
            n_neg=0, n_pos=0, is_stable=True, rcond_schur=1.0, rho_schur=1.0,
            n_perturbed_pivots=0, used_direct_bordered=False,
            factor_time_ms=0.0, schur_time_ms=0.0, total_time_ms=0.0, nnz_factors=0,
        )

    H_csr = (0.5 * (H_sp + H_sp.T)).tocsr()

    # Exact power-of-2 congruent symmetric diagonal equilibration D_H H D_H (zero mantissa rounding)
    if diagonal_scaling:
        row_abs_max = np.asarray(np.abs(H_csr).max(axis=1).toarray()).ravel()
        row_scale = np.maximum(row_abs_max, 1e-15)
        inv_sqrt = np.ldexp(1.0, np.rint(-0.5 * np.log2(row_scale)).astype(np.int32))
        D_H = sp.diags(inv_sqrt, format="csr")
        H_eq = (D_H @ H_csr @ D_H).tocsr()
        if r_prime > 0:
            C_eq = inv_sqrt[:, None] * np.asarray(C_dense, dtype=np.float64)
            col_max = np.maximum(np.max(np.abs(C_eq), axis=0), 1e-15)
            col_inv = np.ldexp(1.0, np.rint(-np.log2(col_max)).astype(np.int32))
            C_eq = C_eq * col_inv[None, :]
        else:
            col_inv = np.ones(0, dtype=np.float64)
            C_eq = None
    else:
        inv_sqrt = np.ones(n, dtype=np.float64)
        col_inv = np.ones(r_prime, dtype=np.float64)
        H_eq = H_csr
        C_eq = np.asarray(C_dense, dtype=np.float64) if r_prime > 0 else None

    norm_H_eq_1 = float(np.max(np.abs(H_eq).sum(axis=1))) if n > 0 else 1.0

    t_fac0 = time.perf_counter()
    with PardisoSymmetricIndefinite(H_eq) as solver_H:
        t_fac_ms = (time.perf_counter() - t_fac0) * 1000.0
        n_neg_H = solver_H.n_neg
        n_pos_H = solver_H.n_pos
        n_pert_H = solver_H.n_perturbed
        nnz_fac = solver_H.nnz_factors

        # Fast Haynsworth path when H_eq is cleanly nonsingular
        if n_pert_H == 0 and (n_neg_H + n_pos_H == n):
            rcond_H = _estimate_sparse_rcond_1(H_eq, solver_H)
            stable_H = bool(rcond_H > rcond_tol)
            if r_prime == 0:
                total_ms = (time.perf_counter() - t_all0) * 1000.0
                return SparseHaynsworthResult(
                    n_neg=n_neg_H, n_pos=n_pos_H, is_stable=stable_H,
                    rcond_schur=float(rcond_H), rho_schur=1.0, n_perturbed_pivots=0,
                    used_direct_bordered=False, factor_time_ms=t_fac_ms,
                    schur_time_ms=0.0, total_time_ms=total_ms, nnz_factors=nnz_fac,
                    rcond_H=float(rcond_H), schur_cancel_amp=1.0,
                    norm_H_eq_1=norm_H_eq_1, inv_sqrt_H=inv_sqrt,
                )

            t_schur0 = time.perf_counter()
            X = solver_H.solve(C_eq)
            S = -(C_eq.T @ X)
            S = 0.5 * (S + S.T)

            # Scale Schur complement symmetrically (power-of-2) before dense Bunch-Kaufman inertia count
            s_row = np.maximum(np.max(np.abs(S), axis=1), 1e-15)
            s_inv = np.ldexp(1.0, np.rint(-0.5 * np.log2(s_row)).astype(np.int32))
            S_eq = (s_inv[:, None] * S) * s_inv[None, :]

            # Exact entrywise r' x r' Schur-complement cancellation amplification:
            # || |D_S C_s^T| @ |X D_S| ||_inf / ||S_eq||_1 (zero spurious n_i inflation; captures r'=1 & matrix cancellation)
            C_sS_abs = np.abs(C_eq * s_inv[None, :])
            X_sS_abs = np.abs(X * s_inv[None, :])
            norm_S_eq_1 = float(np.max(np.sum(np.abs(S_eq), axis=1)))
            schur_cancel_amp = float(
                max(1.0, float(np.max(np.sum(C_sS_abs.T @ X_sS_abs, axis=1))) / max(norm_S_eq_1, 1e-300))
            )

            # Strict sub-block lower bound on ||K_eq^{-1}||_2 from the (1,2) and (2,2) inverse blocks:
            # ||K_eq^{-1}||_2 >= max(||S^{-1}||_2, ||X S^{-1}||_2) = max(||S^{-1}||_2, ||G_X^{1/2} S^{-1}||_2),
            # evaluated strictly via the equilibrated S_eq = D_S S D_S (so S^{-1} = D_S S_eq^{-1} D_S).
            norm2_K_inv_lb = 0.0
            try:
                S_inv_half = la.solve(S_eq, np.diag(s_inv))
                S_inv = s_inv[:, None] * S_inv_half
                S_inv = 0.5 * (S_inv + S_inv.T)
                norm2_S_inv = float(np.max(np.abs(la.eigvalsh(S_inv))))
                G_X = 0.5 * (X.T @ X + (X.T @ X).T)
                ev_gx, V_gx = la.eigh(G_X)
                G_half = V_gx @ (np.sqrt(np.maximum(ev_gx, 0.0))[:, None] * V_gx.T)
                norm2_XS_inv = float(la.norm(G_half @ S_inv, 2))
                norm2_K_inv_lb = float(max(norm2_S_inv, norm2_XS_inv))
            except (la.LinAlgError, ValueError):
                norm2_K_inv_lb = float("inf")

            norm_K_eq_1 = float(
                max(
                    norm_H_eq_1 + float(np.max(np.sum(np.abs(C_eq), axis=1))),
                    float(np.max(np.sum(np.abs(C_eq), axis=0))),
                )
            )

            n_neg_S, stable_S, rcond_S, rho_S = count_negative_eigenvalues_ldl(
                S_eq, rcond_tol=rcond_tol, return_diagnostics=True, return_growth=True
            )
            t_schur_ms = (time.perf_counter() - t_schur0) * 1000.0
            total_ms = (time.perf_counter() - t_all0) * 1000.0
            n_neg_tot = int(n_neg_H + n_neg_S)
            n_pos_tot = int((n + r_prime) - n_neg_tot)
            return SparseHaynsworthResult(
                n_neg=n_neg_tot, n_pos=n_pos_tot, is_stable=bool(stable_H and stable_S),
                rcond_schur=float(rcond_S), rho_schur=float(rho_S),
                n_perturbed_pivots=0, used_direct_bordered=False,
                factor_time_ms=t_fac_ms, schur_time_ms=t_schur_ms,
                total_time_ms=total_ms, nnz_factors=nnz_fac,
                rcond_H=float(rcond_H), schur_cancel_amp=schur_cancel_amp,
                norm_H_eq_1=norm_H_eq_1, inv_sqrt_H=inv_sqrt,
                col_inv_C=col_inv, s_inv_S=s_inv,
                norm_S_eq_1=norm_S_eq_1, norm2_K_inv_lb=norm2_K_inv_lb,
                X_sS_abs=X_sS_abs, norm_K_eq_1=norm_K_eq_1,
            )

    # Fallback: H_eq is near-singular -> factor full sparse bordered matrix K_eq directly via PARDISO
    if r_prime > 0:
        C_sp = sp.csc_matrix(C_eq)
        Z_0 = sp.csc_matrix((r_prime, r_prime), dtype=np.float64)
        K_sp = sp.bmat([[H_eq, C_sp], [C_sp.T, Z_0]], format="csr")
    else:
        K_sp = H_eq

    norm_K_sp_1 = float(np.max(np.abs(K_sp).sum(axis=1))) if K_sp.shape[0] > 0 else 1.0
    t_b0 = time.perf_counter()
    rcond_K_est = 0.0
    rho_K = 1.0
    try:
        with PardisoSymmetricIndefinite(K_sp, use_matching=True) as solver_K:
            t_b_ms = (time.perf_counter() - t_b0) * 1000.0
            n_neg_K = solver_K.n_neg
            n_pos_K = solver_K.n_pos
            n_pert_K = solver_K.n_perturbed
            nnz_K = solver_K.nnz_factors
            if n_pert_K == 0 and (n_neg_K + n_pos_K == n + r_prime):
                rcond_K_est = _estimate_sparse_rcond_1(K_sp, solver_K)
                stable_K = bool(rcond_K_est > rcond_tol)
            else:
                stable_K = False
    except RuntimeError:
        # Pathological disconnected/nearly-diagonal graph fallback
        K_dense = K_sp.toarray()
        n_neg_K, stable_K, rcond_K_est, rho_K = count_negative_eigenvalues_ldl(
            K_dense, rcond_tol=rcond_tol, return_diagnostics=True, return_growth=True
        )
        t_b_ms = (time.perf_counter() - t_b0) * 1000.0
        n_pos_K = (n + r_prime) - int(n_neg_K)
        n_pert_K = 0 if stable_K else 1
        nnz_K = K_dense.size

    total_ms = (time.perf_counter() - t_all0) * 1000.0
    return SparseHaynsworthResult(
        n_neg=int(n_neg_K), n_pos=int(n_pos_K), is_stable=stable_K,
        rcond_schur=float(rcond_K_est), rho_schur=float(rho_K),
        n_perturbed_pivots=int(n_pert_K), used_direct_bordered=True,
        factor_time_ms=t_b_ms, schur_time_ms=0.0, total_time_ms=total_ms,
        nnz_factors=nnz_K, rcond_H=float(rcond_K_est), schur_cancel_amp=1.0,
        norm_H_eq_1=norm_K_sp_1, inv_sqrt_H=inv_sqrt, col_inv_C=col_inv,
    )
