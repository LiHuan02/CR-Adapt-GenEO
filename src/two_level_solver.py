"""
src/two_level_solver.py - Balanced Two-Level Additive Schwarz Preconditioner and PCG Solver.

Implements:
1. BalancedAdditiveSchwarzPreconditioner:
       M_{BAS}^{-1} = R_0^T A_0^{-1} R_0 + (I - P_0) (sum_{i=1}^M R_i^T A_i^{-1} R_i) (I - P_0^T)
   using a factored sparse representation R_0^T = R_{0,sp}^T T_0 (with A_0 = R_0 A R_0^T = I_{N_c})
   that avoids dense N x N_c materialization and redundant sparse re-assembly.
2. Preconditioned Conjugate Gradient (PCG) supporting both relative Euclidean residual
   and Meurant-Tichy (2013) Gauss-Radau relative energy-norm stopping criteria.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class BalancedAdditiveSchwarzPreconditioner(spla.LinearOperator):
    """
    Balanced Two-Level Additive Schwarz Preconditioner (Deflated / Hybrid Schwarz).
        M_{BAS}^{-1} = R_0^T A_0^{-1} R_0 + (I - P_0) (sum_{i=1}^M R_i^T A_i^{-1} R_i) (I - P_0^T)
    where P_0 = R_0^T A_0^{-1} R_0 A is the A-orthogonal coarse projection.
    """

    def __init__(
        self,
        A: sp.csr_matrix,
        partition: Any,
        coarse_basis_cols: list[np.ndarray | sp.spmatrix] | np.ndarray | sp.spmatrix,
        tau_max: float = 1.30,
        col_rank_tol: float = 1e-14,
    ):
        self.A = A.tocsr()
        self.partition = partition
        self.tau_max = tau_max
        N = self.A.shape[0]
        super().__init__(dtype=np.float64, shape=(N, N))

        # Assemble R_{0,raw}^T in sparse CSC format (each local block has support O(n_i) << N)
        if isinstance(coarse_basis_cols, list):
            sp_blocks = []
            for blk in coarse_basis_cols:
                if sp.issparse(blk):
                    if blk.shape[1] > 0:
                        sp_blocks.append(blk.tocsc())
                else:
                    arr = np.asarray(blk, dtype=np.float64)
                    if arr.ndim == 1:
                        arr = arr[:, None]
                    if arr.shape[1] > 0:
                        sp_blocks.append(sp.csc_matrix(arr))
            if sp_blocks:
                R0_T_raw_sp = sp.hstack(sp_blocks, format="csc")
            else:
                R0_T_raw_sp = sp.csc_matrix((N, 0), dtype=np.float64)
        elif sp.issparse(coarse_basis_cols):
            R0_T_raw_sp = coarse_basis_cols.tocsc()
        else:
            arr = np.asarray(coarse_basis_cols, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            R0_T_raw_sp = sp.csc_matrix(arr)

        self.nc_raw = int(R0_T_raw_sp.shape[1])

        # Sparse A-normalization and Gram eigendecomposition (avoids forming dense N x N_c)
        if self.nc_raw > 0:
            AR_raw_sp = (self.A @ R0_T_raw_sp).tocsc()
            a_norms_sq = np.asarray(R0_T_raw_sp.multiply(AR_raw_sp).sum(axis=0)).ravel()
            valid_cols = a_norms_sq > 1e-24
            if np.any(valid_cols):
                inv_a = sp.diags(1.0 / np.sqrt(a_norms_sq[valid_cols]), format="csc")
                R0_T_scaled_sp = (R0_T_raw_sp[:, valid_cols] @ inv_a).tocsc()
                AR_scaled_sp = (AR_raw_sp[:, valid_cols] @ inv_a).tocsc()

                A0_scaled = (R0_T_scaled_sp.T @ AR_scaled_sp).toarray()
                A0_scaled = 0.5 * (A0_scaled + A0_scaled.T)
                w0, v0 = la.eigh(A0_scaled)
                keep = w0 > col_rank_tol * max(1.0, float(np.max(w0)))
                if np.any(keep):
                    self._R0_T_sp = R0_T_scaled_sp
                    self._R0_sp = R0_T_scaled_sp.T.tocsr()
                    self._T0 = v0[:, keep] / np.sqrt(w0[keep])[None, :]
                    self.nc = int(self._T0.shape[1])
                    # A0 = T0^T A0_scaled T0 == I_{nc} up to machine precision (no redundant R0 A R0^T!)
                    A0_orth = self._T0.T @ A0_scaled @ self._T0
                    self.A0_dense = 0.5 * (A0_orth + A0_orth.T)
                    try:
                        c_fac, low = la.cho_factor(self.A0_dense)
                        self._a0_cho = (c_fac, low)
                        self.inv_A0 = la.cho_solve((c_fac, low), np.eye(self.nc))
                    except la.LinAlgError:
                        self._a0_cho = None
                        inv_A0_raw = la.pinv(self.A0_dense, rcond=1e-12)
                        self.inv_A0 = 0.5 * (inv_A0_raw + inv_A0_raw.T)
                else:
                    self._init_empty_coarse(N)
            else:
                self._init_empty_coarse(N)
        else:
            self._init_empty_coarse(N)

        self._R0_T_cache: np.ndarray | None = None

        self.local_solvers = []
        from src.sparse_inertia import PardisoSPD, is_pardiso_available
        use_pardiso_local = is_pardiso_available()
        for i in range(partition.num_subdomains):
            R_i = partition.get_restriction(i)
            ni = partition.get_subdomain_size(i)
            if ni > 0:
                A_i = (R_i @ self.A @ R_i.T).tocsc()
                if use_pardiso_local and ni > 400:
                    solver_i = PardisoSPD(A_i)
                else:
                    solver_i = spla.splu(A_i)
                self.local_solvers.append((R_i, solver_i))

        kc = getattr(partition, "k_c", 4)
        km = getattr(partition, "k_m", 4)
        # Tight Balanced Additive Schwarz lower bound (Theorem 3.4):
        # lambda_min(M_BAS^{-1} A) >= min(1, 1 / (k_m * tau_max))
        self.mu_theory = min(1.0, 1.0 / (km * max(self.tau_max, 1.0)))
        self._closed = False

    def close(self) -> None:
        """Release any native MKL PARDISO local solver handles."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        for _, solver_i in getattr(self, "local_solvers", []):
            if hasattr(solver_i, "close"):
                solver_i.close()

    def __enter__(self) -> "BalancedAdditiveSchwarzPreconditioner":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _init_empty_coarse(self, N: int) -> None:
        self._R0_T_sp = sp.csc_matrix((N, 0), dtype=np.float64)
        self._R0_sp = sp.csr_matrix((0, N), dtype=np.float64)
        self._T0 = np.zeros((0, 0), dtype=np.float64)
        self.nc = 0
        self.A0_dense = np.zeros((0, 0), dtype=np.float64)
        self._a0_cho = None
        self.inv_A0 = np.zeros((0, 0), dtype=np.float64)

    @property
    def R0_T(self) -> np.ndarray:
        """Dense coarse prolongation matrix R_0^T (lazily materialized only if requested)."""
        if self._R0_T_cache is None:
            if self.nc > 0:
                self._R0_T_cache = np.asarray(self._R0_T_sp @ self._T0, dtype=np.float64)
            else:
                self._R0_T_cache = np.zeros((self.shape[0], 0), dtype=np.float64)
        return self._R0_T_cache

    @property
    def R0(self) -> np.ndarray:
        """Dense coarse restriction matrix R_0 (lazily materialized only if requested)."""
        return self.R0_T.T

    def apply_R0(self, v: np.ndarray) -> np.ndarray:
        """Applies R_0 v = T_0^T (R_{0,sp} v) without forming dense N x N_c."""
        if self.nc == 0:
            return np.zeros(0, dtype=np.float64)
        return self._T0.T @ (self._R0_sp @ v)

    def apply_R0_T(self, y: np.ndarray) -> np.ndarray:
        """Applies R_0^T y = R_{0,sp}^T (T_0 y) without forming dense N x N_c."""
        if self.nc == 0:
            return np.zeros(self.shape[0], dtype=np.float64)
        return np.asarray(self._R0_T_sp @ (self._T0 @ y), dtype=np.float64)

    def initial_guess(self, f: np.ndarray) -> np.ndarray:
        """Computes the coarse-projected initial guess x_0 = R_0^T A_0^{-1} R_0 f."""
        if self.nc == 0:
            return np.zeros_like(f, dtype=np.float64)
        return self.apply_R0_T(self._solve_coarse(self.apply_R0(f)))

    def _solve_coarse(self, rhs_c: np.ndarray) -> np.ndarray:
        if self._a0_cho is not None:
            return la.cho_solve(self._a0_cho, rhs_c)
        return self.inv_A0 @ rhs_c

    def _matvec(self, r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        if self.nc > 0:
            r_c = self.apply_R0(r_arr)
            u_c = self.apply_R0_T(self._solve_coarse(r_c))
            r_proj = r_arr - self.A @ u_c
        else:
            u_c = np.zeros_like(r_arr)
            r_proj = r_arr

        z_loc = np.zeros_like(r_arr)
        for R_i, lu in self.local_solvers:
            r_loc = R_i @ r_proj
            x_loc = lu.solve(r_loc)
            z_loc += R_i.T @ x_loc

        if self.nc > 0:
            Az = self.A @ z_loc
            P0_z = self.apply_R0_T(self._solve_coarse(self.apply_R0(Az)))
            return u_c + (z_loc - P0_z)
        return z_loc


def pcg(
    A: sp.csr_matrix | sp.csc_matrix | spla.LinearOperator,
    f: np.ndarray,
    M: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None = None,
    u0: np.ndarray | None = None,
    tol: float = 1e-8,
    max_iter: int = 300,
    lambda_min_bound: float | None = None,
    return_diagnostics: bool = False,
    stop_criterion: str = "relative_residual",
) -> tuple[np.ndarray, list[float], int] | tuple[np.ndarray, list[float], int, dict[str, Any]]:
    """Preconditioned Conjugate Gradient (PCG) with Gauss-Radau energy-norm diagnostics."""
    f_arr = np.asarray(f, dtype=np.float64)
    norm_f = float(np.linalg.norm(f_arr))

    rz_history: list[float] = []
    a_norm_bound_history: list[float] = []
    gauss_radau_bound_history: list[float] = []
    gamma_gr = (1.0 / lambda_min_bound) if (lambda_min_bound is not None and lambda_min_bound > 0.0) else None
    final_rel_energy_bound: float | None = None

    def _record_metrics(rz_val: float, gamma_val: float | None = None):
        rz_history.append(rz_val)
        if lambda_min_bound is not None and lambda_min_bound > 0.0:
            a_norm_bound_history.append(float(np.sqrt(max(0.0, rz_val / lambda_min_bound))))
            g_use = gamma_val if (gamma_val is not None and gamma_val > 0.0) else (1.0 / lambda_min_bound)
            gauss_radau_bound_history.append(float(np.sqrt(max(0.0, g_use * rz_val))))

    def _pack_result(sol: np.ndarray, hist: list[float], iters: int, converged: bool):
        if not return_diagnostics:
            return sol, hist, iters
        diag = {
            "converged": converged,
            "rz_history": rz_history,
            "a_norm_upper_bound_history": a_norm_bound_history,
            "gauss_radau_upper_bound_history": gauss_radau_bound_history,
            "final_a_norm_upper_bound": a_norm_bound_history[-1] if a_norm_bound_history else None,
            "final_gauss_radau_upper_bound": gauss_radau_bound_history[-1] if gauss_radau_bound_history else None,
            "final_rel_energy_bound": final_rel_energy_bound,
        }
        return sol, hist, iters, diag

    if norm_f == 0.0:
        _record_metrics(0.0)
        final_rel_energy_bound = 0.0
        return _pack_result(np.zeros_like(f_arr), [0.0], 0, True)

    if M is None:
        def apply_M(v: np.ndarray) -> np.ndarray:
            return v.copy()
    elif isinstance(M, spla.LinearOperator):
        def apply_M(v: np.ndarray) -> np.ndarray:
            return M.matvec(v)
    elif callable(M):
        apply_M = M
    else:
        raise TypeError(f"Preconditioner M must be callable or LinearOperator, got {type(M)}")

    norm_f_inf = float(np.max(np.abs(f_arr)))
    eps_mach = float(np.finfo(np.float64).eps)
    norm_A_1 = float(np.max(np.abs(A).sum(axis=1))) if sp.issparse(A) else None

    if u0 is None:
        u = np.zeros_like(f_arr)
        r = f_arr.copy()
    else:
        u = np.array(u0, dtype=np.float64, copy=True)
        r = f_arr - A @ u

    norm_r = float(np.linalg.norm(r))
    rel_res = norm_r / norm_f
    res_history = [rel_res]

    if stop_criterion == "relative_residual" and rel_res <= tol:
        _record_metrics(0.0)
        final_rel_energy_bound = 0.0
        return _pack_result(u, res_history, 0, True)

    z = apply_M(r)
    rz = float(np.dot(r, z))
    if rz <= 0.0:
        if rel_res <= tol:
            _record_metrics(0.0)
            final_rel_energy_bound = 0.0
            return _pack_result(u, res_history, 0, True)
        raise ArithmeticError(f"PCG preconditioner breakdown: initial r^T z = {rz:.6e} <= 0.")

    _record_metrics(rz)
    if stop_criterion == "relative_energy" and lambda_min_bound is not None and lambda_min_bound > 0.0:
        uAu = float(np.dot(u, f_arr - r))
        e_bnd = gauss_radau_bound_history[-1] if gauss_radau_bound_history else a_norm_bound_history[-1]
        if uAu > 0.0:
            final_rel_energy_bound = float(e_bnd / np.sqrt(uAu))
            if final_rel_energy_bound <= tol:
                return _pack_result(u, res_history, 0, True)

    p = z.copy()

    for k in range(1, max_iter + 1):
        Ap = A @ p
        pAp = float(np.dot(p, Ap))
        if pAp <= 0.0:
            raise ArithmeticError(f"PCG curvature breakdown: p^T A p = {pAp:.6e} <= 0 at iteration {k}.")

        alpha = rz / pAp
        u += alpha * p
        r -= alpha * Ap

        norm_r = float(np.linalg.norm(r))
        rel_res = norm_r / norm_f
        res_history.append(rel_res)

        if stop_criterion == "relative_residual" and rel_res <= tol:
            r_true = f_arr - A @ u
            rel_res_true = float(np.linalg.norm(r_true)) / norm_f
            if rel_res_true <= tol:
                res_history[-1] = rel_res_true
                return _pack_result(u, res_history, k, True)
            r = r_true
            norm_r = float(np.linalg.norm(r))
            rel_res = rel_res_true
            res_history[-1] = rel_res

        z = apply_M(r)
        rz_new = float(np.dot(r, z))
        if rz_new <= 0.0:
            raise ArithmeticError(f"PCG preconditioner breakdown: r^T z = {rz_new:.6e} <= 0 at iteration {k}.")

        beta = rz_new / rz
        if gamma_gr is not None and lambda_min_bound is not None and lambda_min_bound > 0.0:
            diff_g = gamma_gr - alpha
            denom_g = lambda_min_bound * diff_g + beta
            gamma_gr = (diff_g / denom_g) if (diff_g > 0.0 and denom_g > 0.0) else (1.0 / lambda_min_bound)

        _record_metrics(rz_new, gamma_gr)

        if stop_criterion == "relative_energy" and lambda_min_bound is not None and lambda_min_bound > 0.0:
            # Fast estimate u^T A u = u^T (f - r); verify with exact A @ u once near threshold
            uAu_est = float(np.dot(u, f_arr - r))
            e_bnd = gauss_radau_bound_history[-1] if gauss_radau_bound_history else a_norm_bound_history[-1]
            if uAu_est > 0.0:
                final_rel_energy_bound = float(e_bnd / np.sqrt(uAu_est))
                if final_rel_energy_bound <= tol:
                    uAu_true = float(np.dot(u, A @ u))
                    if uAu_true > 0.0:
                        final_rel_energy_bound = float(e_bnd / np.sqrt(uAu_true))
                        if final_rel_energy_bound <= tol:
                            r_true = f_arr - A @ u
                            res_history[-1] = float(np.linalg.norm(r_true)) / norm_f
                            return _pack_result(u, res_history, k, True)

        p = z + beta * p
        rz = rz_new

    if stop_criterion == "relative_residual" and norm_A_1 is not None:
        norm_u_inf = float(np.linalg.norm(u, np.inf))
        tau_roundoff = 10.0 * eps_mach * (norm_A_1 * norm_u_inf + norm_f_inf) / norm_f
        r_final = f_arr - A @ u
        rel_final = float(np.linalg.norm(r_final)) / norm_f
        if rel_final <= max(tol, tau_roundoff):
            res_history[-1] = rel_final
            return _pack_result(u, res_history, max_iter, True)

    return _pack_result(u, res_history, max_iter, False)


solve_pcg = pcg
