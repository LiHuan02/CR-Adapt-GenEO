"""
src/certify.py - Sylvester Bordered Matrix Inertia Certificate, Provable Weyl Stability,
Rump Verified Definiteness, Bordered Block Power Iteration, and Mode-Weighted Angle Bound.

Part of Inertia-Certified Reuse and Repair of GenEO Coarse Spaces.
Implements:
1. Single-factorization LAPACK dsytrf + dsycon inertia counting (with observed growth factor rho_obs).
2. Bordered Matrix Inertia Certificate (Theorem 4.1) & Rank Oracle (Corollary 4.2).
3. Haynsworth Inertia Additivity (Theorem 4.3).
4. Audited Floating-Point Inertia Stability (Theorem 5.1: Weyl + Higham backward error rcond criterion)
   and Rump (2006) verified positive definiteness check.
5. Exact bordered saddle-point preconditioned block power iteration and
   general rank-r mode-weighted s-step Theorem 6.1 + real subspace principal angle computation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.linalg.lapack as clapack
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.geneo import NeumannGenEOOperator


def count_negative_eigenvalues_ldl(
    K_dense: np.ndarray,
    tol: float = 1e-12,
    conservative: bool = False,
    uncertainty_tol: float = 1e-11,
    eps_pivot: float = 1e-12,
    rcond_tol: float = 1e-12,
    return_diagnostics: bool = False,
    return_growth: bool = False,
) -> int | Tuple[int, bool, float] | Tuple[int, bool, float, float]:
    """
    Counts strictly negative eigenvalues of symmetric matrix K via a SINGLE
    LAPACK Bunch-Kaufman factorization (dsytrf, lower=1) and optional dsycon.
    Eliminates redundant double-factorization overhead while extracting exact
    1x1 and 2x2 pivots and the observed pivot growth factor rho_obs.
    """
    n = K_dense.shape[0]
    if n == 0:
        if return_growth:
            return 0, True, 1.0, 1.0
        return (0, True, 1.0) if return_diagnostics else 0

    K_sym = np.asfortranarray(0.5 * (K_dense + K_dense.T), dtype=np.float64)
    a_fac, ipiv, info_trf = clapack.dsytrf(K_sym, lower=1)

    norm_K_1 = float(np.linalg.norm(K_sym, 1))
    max_K = float(np.max(np.abs(K_sym)))

    rcond_est = 1.0
    is_stable = True
    if return_diagnostics or return_growth:
        if info_trf == 0 and norm_K_1 > 0.0:
            rcond_val, info_con = clapack.dsycon(a_fac, ipiv, norm_K_1, lower=1)
            if info_con == 0 and np.isfinite(rcond_val):
                rcond_est = float(max(0.0, rcond_val))
            else:
                rcond_est = 0.0
        else:
            rcond_est = 0.0
        is_stable = bool(rcond_est >= rcond_tol)

    # Extract 1x1 and 2x2 block pivots directly from LAPACK dsytrf(lower=1)
    num_neg = 0
    max_pivot = 0.0
    i = 0
    effective_band = max(tol, uncertainty_tol, 1e-15 * max(norm_K_1, 1.0))
    pivot_threshold = eps_pivot * max(norm_K_1, 1.0)
    pivot_threshold_sq = (eps_pivot ** 2) * max(norm_K_1 ** 2, 1.0)

    while i < n:
        if ipiv[i] > 0:
            val = float(a_fac[i, i])
            if abs(val) > max_pivot:
                max_pivot = abs(val)
            if abs(val) < pivot_threshold:
                is_stable = False
            if val < -tol or (conservative and abs(val) <= effective_band):
                num_neg += 1
            i += 1
        else:
            # 2x2 pivot block at (i, i+1) in lower triangle
            a = float(a_fac[i, i])
            b = float(a_fac[i + 1, i])
            c = float(a_fac[i + 1, i + 1])
            max_pivot = max(max_pivot, abs(a), abs(b), abs(c))
            det_block = abs(a * c - b * b)
            if det_block < pivot_threshold_sq:
                is_stable = False
            tr = a + c
            disc = np.sqrt(max(0.0, (a - c) ** 2 + 4.0 * (b ** 2)))
            lam1 = 0.5 * (tr + disc)
            lam2 = 0.5 * (tr - disc)
            for lam in (lam1, lam2):
                if lam < -tol or (conservative and abs(lam) <= effective_band):
                    num_neg += 1
            i += 2

    rho_obs = max(1.0, max_pivot / max(max_K, 1e-30))

    if return_growth:
        return num_neg, is_stable, rcond_est, rho_obs
    if return_diagnostics:
        return num_neg, is_stable, rcond_est
    return num_neg


def rump_verify_spd(M: np.ndarray) -> bool:
    """
    Rump (2006, BIT Numerical Mathematics 46:433-452) verified positive definiteness test.
    Uses diagonal scaling to unit diagonal followed by floating-point Cholesky on
    M_s - alpha * I with explicit rounding-error shift alpha = ((m+1)*u/(1-(m+1)*u))*||M_s||_inf + 2*u.
    Returns True iff M is rigorously verified SPD in IEEE 754 double precision.
    """
    m = M.shape[0]
    if m == 0:
        return True
    M_sym = 0.5 * (M + M.T)
    diag_M = np.diag(M_sym)
    if np.any(diag_M <= 0.0):
        return False

    inv_sqrt_d = 1.0 / np.sqrt(diag_M)
    M_s = (inv_sqrt_d[:, None] * M_sym) * inv_sqrt_d[None, :]
    M_s = 0.5 * (M_s + M_s.T)

    u = float(np.finfo(np.float64).eps) / 2.0  # unit roundoff 2^-53
    norm_inf = float(np.linalg.norm(M_s, np.inf))
    denom = max(1e-12, 1.0 - (m + 1) * u)
    alpha = ((m + 1) * u / denom) * norm_inf + 2.0 * u

    try:
        la.cholesky(M_s - alpha * np.eye(m), lower=True)
        return True
    except la.LinAlgError:
        return False


def bordered_block_power_step(
    op: NeumannGenEOOperator,
    W_plus: np.ndarray,
    s_steps: int = 1,
    rayleigh_ritz: bool = True,
    prune_below: Optional[float] = None,
) -> np.ndarray:
    """
    Exact bordered saddle-point preconditioned block power iteration:
        [ A_tilde_i   B_i K_i ] [ Y      ] = [ B_i W_curr ]
        [ K_i^T B_i     0     ] [ Lambda ]   [     0      ]
    Solves the exact pseudoinverse of A_tilde_i on U_i = {v : K_i^T B_i v = 0}
    with ZERO regularization shift distortion. Each step damps non-leading mode
    leakage by (lambda_{r+1} / lambda_j), raising theta_crit from O(10^-3) to O(1).
    """
    if W_plus.size == 0 or W_plus.shape[1] == 0 or s_steps <= 0:
        return W_plus.copy()

    ni = op.ni
    n0 = op.n0
    A_sp = op.A_tilde_i.tocsc()
    B_sp = op.B_i.tocsc()

    # Assemble & factor the exact SPARSE bordered saddle-point matrix ONCE (O(n_i^1.5) vs O(n_i^3)!)
    if n0 > 0:
        C_k = sp.csc_matrix(B_sp @ op.K_ker)
        Z_0 = sp.csc_matrix((n0, n0), dtype=np.float64)
        M_bord_sp = sp.bmat([[A_sp, C_k], [C_k.T, Z_0]], format="csc")
        lu_sp = spla.splu(M_bord_sp)
    else:
        try:
            lu_sp = spla.splu(A_sp)
        except RuntimeError:
            shift = 1e-12 * max(1.0, float(np.max(np.abs(A_sp.diagonal()))))
            lu_sp = spla.splu((A_sp + shift * sp.eye(ni, format="csc")).tocsc())

    W_curr = np.asarray(W_plus, dtype=np.float64).copy()
    for _ in range(s_steps):
        rhs_top = B_sp @ W_curr
        if n0 > 0:
            rhs = np.vstack([rhs_top, np.zeros((n0, W_curr.shape[1]), dtype=np.float64)])
            sol = lu_sp.solve(rhs)
            Y = sol[:ni, :]
        else:
            Y = lu_sp.solve(rhs_top)

        # A_tilde-orthonormalize Y using sparse matrix-vector products
        AY = A_sp @ Y
        G = 0.5 * (Y.T @ AY + (Y.T @ AY).T)
        wg, vg = la.eigh(G)
        valid = wg > 1e-12 * max(1.0, float(np.max(wg)))
        if not np.any(valid):
            return np.zeros((ni, 0), dtype=np.float64)
        W_curr = Y @ (vg[:, valid] / np.sqrt(wg[valid])[None, :])

    if rayleigh_ritz and W_curr.shape[1] > 0:
        # Project (B_i, A_tilde_i) onto span(W_curr) and sort Ritz vectors descending
        BW = B_sp @ W_curr
        H_rr = 0.5 * (W_curr.T @ BW + (W_curr.T @ BW).T)
        w_rr, v_rr = la.eigh(H_rr)
        w_rr = w_rr[::-1]
        v_rr = v_rr[:, ::-1]
        if prune_below is not None:
            keep_rr = w_rr >= prune_below
            v_rr = v_rr[:, keep_rr]
        W_curr = W_curr @ v_rr if v_rr.shape[1] > 0 else np.zeros((ni, 0), dtype=np.float64)

    return W_curr


def compute_subspace_principal_angle(
    op: NeumannGenEOOperator,
    W_cand: np.ndarray,
    W_star: np.ndarray,
) -> float:
    """
    Computes the largest principal angle theta_max in [0, pi/2] between range(W_cand)
    and range(W_star) in the A_tilde_i-inner product (Knyazev & Argentati 2002).
    """
    if W_star.shape[1] == 0:
        return 0.0
    if W_cand.shape[1] == 0:
        return float(0.5 * np.pi)

    A_d = 0.5 * (op.A_tilde_i.toarray() + op.A_tilde_i.toarray().T)

    def _orthonorm(W: np.ndarray) -> np.ndarray:
        G = 0.5 * (W.T @ A_d @ W + (W.T @ A_d @ W).T)
        wg, vg = la.eigh(G)
        valid = wg > 1e-12 * max(1.0, float(np.max(wg)))
        if not np.any(valid):
            return np.zeros((W.shape[0], 0), dtype=np.float64)
        return W @ (vg[:, valid] / np.sqrt(wg[valid])[None, :])

    Q_c = _orthonorm(W_cand)
    Q_s = _orthonorm(W_star)
    if Q_c.shape[1] < Q_s.shape[1]:
        return float(0.5 * np.pi)

    M_cross = Q_s.T @ (A_d @ Q_c)
    svals = la.svdvals(M_cross)
    cos_min = float(np.clip(np.min(svals), 0.0, 1.0))
    return float(np.arccos(cos_min))


@dataclass
class InertiaCertificateResult:
    """Diagnostic output for local GenEO inertia certificate."""
    subdomain_idx: int
    is_certified: bool
    tau_target: float
    num_kernel_modes: int
    num_trial_modes: int
    r_prime: int
    negative_inertia: int
    num_missing_modes: int
    rank_oracle_dim: int
    factorization_time_ms: float
    is_numerically_stable: bool = True
    rcond_est: Optional[float] = None
    rho_obs: float = 1.0
    weyl_verified: bool = True
    weyl_stability_ratio: float = 0.0
    two_sided_agreement: bool = True
    exact_defect: Optional[float] = None
    backend: str = "dense_ldl"
    guard_margin: float = 0.0


def compute_ldl_backward_error_norm(K_sym: np.ndarray) -> float:
    """
    Computes the exact normwise backward error ||P^T L D L^T P - K_s||_2 / ||K_s||_2
    for scipy.linalg.ldl (LAPACK dsytrf) as an independent audit in Experiment E7.
    """
    n = K_sym.shape[0]
    if n == 0:
        return 0.0
    norm_K = float(la.norm(K_sym, 2))
    if norm_K == 0.0:
        return 0.0
    L, D, perm = la.ldl(K_sym, lower=True, check_finite=False)
    # scipy.linalg.ldl returns permuted L such that L @ D @ L.T == K_sym (up to roundoff)
    K_rec = L @ D @ L.T
    err = float(la.norm(K_rec - K_sym, 2))
    return err / norm_K


class BorderedInertiaCertificate:
    """
    Computable certificate for local coarse spaces in GenEO preconditioning.
    Automatically dispatches between:
      - Single equilibrated LAPACK dsytrf + dsycon (dense) for small subdomains (n_i <= sparse_threshold),
      - Sparse MKL PARDISO symmetric indefinite Haynsworth inertia (Theorem 4.3) for large 2D/3D subdomains
        (n_i > sparse_threshold) without materializing dense n_i x n_i arrays.
    """

    def __init__(
        self,
        op: NeumannGenEOOperator,
        sparse_threshold: int = 400,
        backend: str = "auto",  # 'auto', 'dense', or 'sparse'
    ):
        self.op = op
        self.ni = op.ni
        self.A_tilde_i = op.A_tilde_i
        self.B_i = op.B_i
        self.K_ker = op.K_ker
        self.n0 = op.n0
        self.sparse_threshold = int(sparse_threshold)
        self.backend = backend

        self._A_tilde_dense_cache: Optional[np.ndarray] = None
        self._B_dense_cache: Optional[np.ndarray] = None
        self._abs_A_tilde_sp: Optional[sp.csr_matrix] = None
        self._abs_B_sp: Optional[sp.csr_matrix] = None

        if self.ni > 0:
            self._BK_ker = (
                np.asarray(self.B_i @ self.K_ker, dtype=np.float64)
                if self.n0 > 0
                else np.zeros((self.ni, 0), dtype=np.float64)
            )
            if not self._should_use_sparse():
                self._ensure_dense()
            else:
                A_csr = self.A_tilde_i.tocsr()
                B_csr = self.B_i.tocsr()
                self._abs_A_tilde_sp = sp.csr_matrix((np.abs(A_csr.data), A_csr.indices, A_csr.indptr), shape=A_csr.shape)
                self._abs_B_sp = sp.csr_matrix((np.abs(B_csr.data), B_csr.indices, B_csr.indptr), shape=B_csr.shape)
        else:
            self._A_tilde_dense_cache = np.zeros((0, 0), dtype=np.float64)
            self._B_dense_cache = np.zeros((0, 0), dtype=np.float64)
            self._BK_ker = np.zeros((0, 0), dtype=np.float64)

    def _should_use_sparse(self) -> bool:
        if self.backend == "dense":
            return False
        from src.sparse_inertia import is_pardiso_available
        if not is_pardiso_available():
            return False
        if self.backend == "sparse":
            return True
        return self.ni > self.sparse_threshold

    def _ensure_dense(self) -> None:
        if self._A_tilde_dense_cache is None:
            A_arr = self.A_tilde_i.toarray()
            B_arr = self.B_i.toarray()
            self._A_tilde_dense_cache = 0.5 * (A_arr + A_arr.T)
            self._B_dense_cache = 0.5 * (B_arr + B_arr.T)

    @property
    def _A_tilde_dense(self) -> np.ndarray:
        self._ensure_dense()
        assert self._A_tilde_dense_cache is not None
        return self._A_tilde_dense_cache

    @property
    def _B_dense(self) -> np.ndarray:
        self._ensure_dense()
        assert self._B_dense_cache is not None
        return self._B_dense_cache

    def get_rank_oracle_dimension(self, tau: float) -> int:
        """
        Rank Oracle Corollary:
        With W_i^+ empty and C_i = B_i K_i, returns r_i^* = n_-(K_i(tau)) - n_{0,i},
        the exact number of GenEO modes on U_i with lambda > tau.
        """
        if self.ni == 0:
            return 0
        if self._should_use_sparse():
            from src.sparse_inertia import count_negative_eigenvalues_sparse_haynsworth
            H_sp = (tau * self.A_tilde_i - self.B_i).tocsr()
            C = self._BK_ker if self.n0 > 0 else None
            res = count_negative_eigenvalues_sparse_haynsworth(H_sp, C, diagonal_scaling=True)
            return max(0, int(res.n_neg) - self.n0)

        H = tau * self._A_tilde_dense - self._B_dense
        H = 0.5 * (H + H.T)
        C = self._BK_ker
        K_mat = np.block([[H, C], [C.T, np.zeros((self.n0, self.n0), dtype=np.float64)]])
        row_scale = np.maximum(np.max(np.abs(K_mat), axis=1), 1e-15)
        inv_sqrt = np.ldexp(1.0, np.rint(-0.5 * np.log2(row_scale)).astype(np.int32))
        K_eq = (inv_sqrt[:, None] * K_mat) * inv_sqrt[None, :]
        n_neg = count_negative_eigenvalues_ldl(K_eq, return_diagnostics=False)
        return max(0, int(n_neg) - self.n0)

    def certify_subspace(
        self,
        W_plus: np.ndarray,
        tau: float,
        eps_margin: float = 1e-4,
        two_sided: bool = False,
        weyl_check: bool = True,
        diagonal_scaling: bool = True,
        compute_exact_defect: bool = False,
        compute_rank_oracle: bool = False,
        guard_margin: float = 0.0,
    ) -> InertiaCertificateResult:
        """
        Certifies candidate subspace W_plus on U_i = {v : K_i^T B_i v = 0}.

        - For n_i <= sparse_threshold: executes a SINGLE power-of-2 equilibrated dense
          dsytrf + dsycon factorization with the Weyl + Higham stability gate (Theorem 5.1):
              (c_weyl * m * rho_obs + form_amp) * u / rcond_1(K_s) < 1.
        - For n_i > sparse_threshold: executes sparse MKL PARDISO Haynsworth inertia (Theorem 4.3)
          with sparse assembly cancellation + product Schur-complement stability diagnostics.
        - Proposition 5.2 (Conservative Guard Margin): when guard_margin > 0, certifies at
          tau_cert = tau * (1 - guard_margin) with fail-safe rejection on any Weyl or pivot failure.
        """
        t0 = time.perf_counter()
        r_plus = W_plus.shape[1] if W_plus.size > 0 else 0
        r_prime = self.n0 + r_plus
        tau_cert = float(tau * (1.0 - guard_margin)) if guard_margin > 0.0 else float(tau)

        if self.ni == 0:
            return InertiaCertificateResult(
                subdomain_idx=self.op.idx,
                is_certified=True,
                tau_target=tau,
                num_kernel_modes=0,
                num_trial_modes=0,
                r_prime=0,
                negative_inertia=0,
                num_missing_modes=0,
                rank_oracle_dim=0,
                factorization_time_ms=0.0,
                guard_margin=guard_margin,
            )

        use_sparse = self._should_use_sparse()
        cols = []
        if self.n0 > 0:
            cols.append(self._BK_ker)
        if r_plus > 0:
            cols.append(
                np.asarray(self.A_tilde_i @ W_plus, dtype=np.float64)
                if use_sparse
                else (self._A_tilde_dense @ W_plus)
            )
        C = np.column_stack(cols) if cols else np.zeros((self.ni, 0), dtype=np.float64)

        u = float(np.finfo(np.float64).eps) / 2.0  # 2^-53
        m_dim = self.ni + r_prime
        c_weyl = 4.0

        # Precompute elementwise magnitude bound for border-block assembly error:
        # |Delta C_i| <= d_max * u * [|B_i||K_i|, |A_tilde_i||W_plus|]
        if self._abs_A_tilde_sp is None or self._abs_B_sp is None:
            A_csr = self.A_tilde_i.tocsr()
            B_csr = self.B_i.tocsr()
            self._abs_A_tilde_sp = sp.csr_matrix((np.abs(A_csr.data), A_csr.indices, A_csr.indptr), shape=A_csr.shape)
            self._abs_B_sp = sp.csr_matrix((np.abs(B_csr.data), B_csr.indices, B_csr.indptr), shape=B_csr.shape)
        nnz_row_a = np.diff(self._abs_A_tilde_sp.indptr)
        nnz_row_b = np.diff(self._abs_B_sp.indptr)
        d_max_row = float(max(1, int(np.max(nnz_row_a)) if nnz_row_a.size else 1, int(np.max(nnz_row_b)) if nnz_row_b.size else 1))
        dC_cols = []
        if self.n0 > 0:
            dC_cols.append(np.asarray(self._abs_B_sp @ np.abs(self.K_ker), dtype=np.float64))
        if r_plus > 0:
            dC_cols.append(np.asarray(self._abs_A_tilde_sp @ np.abs(W_plus), dtype=np.float64))
        dC_mag = (d_max_row * np.column_stack(dC_cols)) if dC_cols else np.zeros((self.ni, 0), dtype=np.float64)

        if use_sparse:
            from src.sparse_inertia import count_negative_eigenvalues_sparse_haynsworth
            backend_name = "sparse_pardiso_haynsworth"

            def _sparse_weyl_ratio(tau_val: float, res_obj) -> float:
                if res_obj.n_perturbed_pivots > 0:
                    return float("inf")
                s_h = (
                    res_obj.inv_sqrt_H
                    if res_obj.inv_sqrt_H is not None
                    else np.ones(self.ni, dtype=np.float64)
                )
                # Sparse IEEE 754 matrix-assembly cancellation bound on H_i:
                # |Delta H_{jl}| <= 2*u*(tau*|A_tilde_{jl}| + |B_{jl}|)
                beta_form_h = float(
                    np.max(s_h * ((2.0 * tau_val * self._abs_A_tilde_sp + 2.0 * self._abs_B_sp) @ s_h))
                )
                form_amp_h = beta_form_h / max(float(res_obj.norm_H_eq_1), 1e-30)
                rcond_h = max(float(res_obj.rcond_H), 1e-30)
                rho_h = float(res_obj.rho_schur) if res_obj.used_direct_bordered else 1.0
                if res_obj.used_direct_bordered or r_prime == 0:
                    beta_c_k = 0.0
                    if r_prime > 0 and res_obj.col_inv_C is not None and dC_mag.size > 0:
                        dC_k = s_h[:, None] * dC_mag * res_obj.col_inv_C[None, :]
                        beta_c_k = float(max(np.max(np.sum(dC_k, axis=0)), np.max(np.sum(dC_k, axis=1))))
                    form_amp_k = (beta_form_h + beta_c_k) / max(float(res_obj.norm_H_eq_1), 1e-30)
                    return float((c_weyl * float(m_dim if res_obj.used_direct_bordered else self.ni) * rho_h + form_amp_k) * u / rcond_h)

                eta_h = (c_weyl * float(np.sqrt(self.ni)) * rho_h + form_amp_h) * u / rcond_h
                # Two-stage Haynsworth stability gate combining:
                # (1) dense S_eq factorization; (2) H_s -> X -> S_eq propagation via rcond_H*rcond_S and
                # exact entrywise Schur cancellation || |D_S C_s^T| |X D_S| ||_inf / ||S_eq||_1;
                # (3) border-block C_i assembly error in S_eq (symmetric M + M^T norm) and in the strict
                # saddle-matrix inverse lower bound max(||S_i^{-1}||_2, ||X S_i^{-1}||_2).
                rcond_s = max(float(res_obj.rcond_schur), 1e-30)
                eta_s_fac = (c_weyl * float(r_prime) * float(res_obj.rho_schur) * u) / rcond_s
                eta_s_prop = (
                    (c_weyl * float(np.sqrt(self.ni)) + form_amp_h) * u * float(res_obj.schur_cancel_amp)
                ) / max(rcond_h * rcond_s, 1e-300)
                eta_s_c = 0.0
                eta_k_blk = 0.0
                if res_obj.col_inv_C is not None and dC_mag.size > 0:
                    if res_obj.s_inv_S is not None and res_obj.X_sS_abs is not None:
                        dC_sS = np.abs(s_h[:, None] * dC_mag * (res_obj.col_inv_C * res_obj.s_inv_S)[None, :])
                        M_sc = dC_sS.T @ res_obj.X_sS_abs
                        eta_s_c = (
                            float(np.max(np.sum(M_sc + M_sc.T, axis=1))) * u
                        ) / max(float(res_obj.norm_S_eq_1) * rcond_s, 1e-300)
                    dC_k = s_h[:, None] * dC_mag * res_obj.col_inv_C[None, :]
                    beta_c_k = float(max(np.max(np.sum(dC_k, axis=0)), np.max(np.sum(dC_k, axis=1))))
                    form_amp_k = (beta_form_h + beta_c_k) / max(float(res_obj.norm_K_eq_1), 1e-30)
                    rcond_k_est = min(rcond_h, 1.0 / max(float(res_obj.norm_K_eq_1) * float(res_obj.norm2_K_inv_lb), 1.0))
                    eta_k_blk = (c_weyl * float(np.sqrt(m_dim)) + form_amp_k) * u / max(rcond_k_est, 1e-30)
                return float(max(eta_h, eta_k_blk, eta_s_fac + eta_s_prop + eta_s_c))

            if two_sided:
                tau_m = tau_cert * (1.0 - eps_margin)
                tau_p = tau_cert * (1.0 + eps_margin)
                H_m = (tau_m * self.A_tilde_i - self.B_i).tocsr()
                H_p = (tau_p * self.A_tilde_i - self.B_i).tocsr()
                res_m = count_negative_eigenvalues_sparse_haynsworth(H_m, C, diagonal_scaling=diagonal_scaling)
                res_p = count_negative_eigenvalues_sparse_haynsworth(H_p, C, diagonal_scaling=diagonal_scaling)
                n_neg = int(res_m.n_neg)
                no_pert = bool(res_m.n_perturbed_pivots == 0 and res_p.n_perturbed_pivots == 0)
                is_stable = bool(res_m.is_stable and res_p.is_stable and no_pert)
                rcond_est = float(min(res_m.rcond_H, res_p.rcond_H, res_m.rcond_schur, res_p.rcond_schur))
                rho_obs = float(max(res_m.rho_schur, res_p.rho_schur))
                monotonic = bool(res_m.n_neg >= res_p.n_neg)
                two_sided_agreement = bool(res_m.n_neg == res_p.n_neg)
                weyl_ratio = float(max(_sparse_weyl_ratio(tau_m, res_m), _sparse_weyl_ratio(tau_p, res_p)))
                weyl_verified = bool(weyl_ratio < 1.0 and no_pert)
                is_certified = bool(
                    (res_m.n_neg == r_prime)
                    and (res_p.n_neg == r_prime)
                    and is_stable
                    and monotonic
                    and (weyl_verified if weyl_check else True)
                )
            else:
                H_sp = (tau_cert * self.A_tilde_i - self.B_i).tocsr()
                res_s = count_negative_eigenvalues_sparse_haynsworth(H_sp, C, diagonal_scaling=diagonal_scaling)
                n_neg = int(res_s.n_neg)
                no_pert = bool(res_s.n_perturbed_pivots == 0)
                is_stable = bool(res_s.is_stable and no_pert)
                rcond_est = float(min(res_s.rcond_H, res_s.rcond_schur))
                rho_obs = float(res_s.rho_schur)
                two_sided_agreement = True
                weyl_ratio = _sparse_weyl_ratio(tau_cert, res_s)
                weyl_verified = bool(weyl_ratio < 1.0 and no_pert)
                is_certified = bool(
                    (n_neg == r_prime)
                    and is_stable
                    and (weyl_verified if weyl_check else True)
                )
        else:
            backend_name = "dense_ldl"

            def build_K(tau_val: float) -> Tuple[np.ndarray, float]:
                H = tau_val * self._A_tilde_dense - self._B_dense
                H = 0.5 * (H + H.T)
                K = np.block([[H, C], [C.T, np.zeros((r_prime, r_prime), dtype=np.float64)]])
                if diagonal_scaling:
                    row_scale = np.maximum(np.max(np.abs(K), axis=1), 1e-15)
                    # Exact power-of-2 equilibration: shifts exponents only, zero mantissa rounding!
                    inv_sqrt = np.ldexp(1.0, np.rint(-0.5 * np.log2(row_scale)).astype(np.int32))
                    K = (inv_sqrt[:, None] * K) * inv_sqrt[None, :]
                    s_h = inv_sqrt[: self.ni]
                    s_c = inv_sqrt[self.ni :]
                else:
                    s_h = np.ones(self.ni, dtype=np.float64)
                    s_c = np.ones(r_prime, dtype=np.float64)
                K = 0.5 * (K + K.T)
                norm_K_1 = float(np.max(np.sum(np.abs(K), axis=1)))
                # IEEE 754 matrix-assembly cancellation bound on BOTH H_i and border block C_i:
                # |Delta H_{jl}| <= 2*u*(tau*|A_tilde_{jl}| + |B_{jl}|), |Delta C_i| <= d_max*u*[|B||K|, |A_tilde||W^+|]
                H_abs_bnd = 2.0 * (tau_val * np.abs(self._A_tilde_dense) + np.abs(self._B_dense))
                beta_h = float(np.max(s_h * (H_abs_bnd @ s_h)))
                beta_c = 0.0
                if r_prime > 0 and dC_mag.size > 0:
                    dC_scaled = s_h[:, None] * dC_mag * s_c[None, :]
                    beta_c = float(max(np.max(np.sum(dC_scaled, axis=0)), np.max(np.sum(dC_scaled, axis=1))))
                form_amp = (beta_h + beta_c) / max(norm_K_1, 1e-30)
                return K, form_amp

            if two_sided:
                K_minus, form_amp = build_K(tau_cert * (1.0 - eps_margin))
                n_neg_minus, is_stable, rcond_est, rho_obs = count_negative_eigenvalues_ldl(
                    K_minus, return_diagnostics=True, return_growth=True
                )
                K_plus, _ = build_K(tau_cert * (1.0 + eps_margin))
                n_neg_plus = count_negative_eigenvalues_ldl(K_plus, return_diagnostics=False)
                monotonic = bool(n_neg_minus >= n_neg_plus)
                two_sided_agreement = bool(n_neg_minus == n_neg_plus)
                n_neg = int(n_neg_minus)
                weyl_thresh = (c_weyl * float(m_dim) * rho_obs + form_amp) * u
                weyl_ratio = float(weyl_thresh / max(rcond_est, 1e-30))
                weyl_verified = bool(weyl_ratio < 1.0)
                is_certified = bool(
                    (n_neg_minus == r_prime)
                    and (n_neg_plus == r_prime)
                    and is_stable
                    and monotonic
                    and (weyl_verified if weyl_check else True)
                )
            else:
                K_primary, form_amp = build_K(tau_cert)
                n_neg, is_stable, rcond_est, rho_obs = count_negative_eigenvalues_ldl(
                    K_primary, return_diagnostics=True, return_growth=True
                )
                n_neg = int(n_neg)
                two_sided_agreement = True
                weyl_thresh = (c_weyl * float(m_dim) * rho_obs + form_amp) * u
                weyl_ratio = float(weyl_thresh / max(rcond_est, 1e-30))
                weyl_verified = bool(weyl_ratio < 1.0)
                is_certified = bool(
                    (n_neg == r_prime)
                    and is_stable
                    and (weyl_verified if weyl_check else True)
                )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        n_missing = max(0, n_neg - r_prime)
        r_star = self.get_rank_oracle_dimension(tau_cert) if compute_rank_oracle else -1
        exact_defect = self.compute_exact_defect(W_plus) if compute_exact_defect else None

        return InertiaCertificateResult(
            subdomain_idx=self.op.idx,
            is_certified=is_certified,
            tau_target=tau,
            num_kernel_modes=self.n0,
            num_trial_modes=r_plus,
            r_prime=r_prime,
            negative_inertia=n_neg,
            num_missing_modes=n_missing,
            rank_oracle_dim=r_star,
            factorization_time_ms=dt_ms,
            is_numerically_stable=is_stable,
            rcond_est=rcond_est,
            rho_obs=rho_obs,
            weyl_verified=weyl_verified,
            weyl_stability_ratio=weyl_ratio,
            two_sided_agreement=two_sided_agreement,
            exact_defect=exact_defect,
            backend=backend_name,
            guard_margin=guard_margin,
        )

    def certify_subspace_rump(self, W_plus: np.ndarray, tau: float) -> bool:
        """
        Rump (2006) verified positive definiteness check applied to Z^T (tau A_tilde - B) Z
        as a rigorous floating-point comparison reference for Experiment E7.
        """
        r_plus = W_plus.shape[1] if W_plus.size > 0 else 0
        r_prime = self.n0 + r_plus
        if self.ni - r_prime <= 0:
            return True
        if r_prime == 0:
            Z = np.eye(self.ni)
        else:
            cols = []
            if self.n0 > 0:
                cols.append(self._BK_ker)
            if r_plus > 0:
                cols.append(self._A_tilde_dense @ W_plus)
            C = np.column_stack(cols)
            Q_c, _ = la.qr(C, mode="full")
            Z = Q_c[:, r_prime:]
        H = tau * self._A_tilde_dense - self._B_dense
        ZHZ = 0.5 * (Z.T @ H @ Z + (Z.T @ H @ Z).T)
        return rump_verify_spd(ZHZ)

    def sturm_bisection_defect(
        self,
        W_plus: np.ndarray,
        tau_hi: float,
        tau_lo: float = 0.0,
        num_steps: int = 10,
    ) -> Tuple[float, float]:
        """Optional a posteriori Sturm bisection to bracket tau_hat_i(W_i)."""
        t0 = time.perf_counter()
        lo, hi = float(tau_lo), float(tau_hi)
        for _ in range(num_steps):
            mid = 0.5 * (lo + hi)
            res = self.certify_subspace(
                W_plus, tau=mid, two_sided=False, weyl_check=False, diagonal_scaling=True
            )
            if res.is_certified:
                hi = mid
            else:
                lo = mid
        return hi, (time.perf_counter() - t0) * 1000.0

    def certify_subspace_haynsworth(
        self,
        W_plus: np.ndarray,
        tau: float,
        singularity_shift: float = 0.0,
    ) -> Tuple[int, int, int]:
        """
        Theorem 4.3 (Haynsworth Inertia Additivity):
            In(K_i(tau)) = In(H_i(tau)) + In(-C_i^T H_i(tau)^{-1} C_i)
        Evaluated at exact tau (falling back to a tiny shift only if H_i(tau) is singular).
        """
        r_plus = W_plus.shape[1] if W_plus.size > 0 else 0
        r_prime = self.n0 + r_plus
        tau_eff = tau * (1.0 - singularity_shift)
        H = tau_eff * self._A_tilde_dense - self._B_dense
        H = 0.5 * (H + H.T)
        cols = []
        if self.n0 > 0:
            cols.append(self._BK_ker)
        if r_plus > 0:
            cols.append(self._A_tilde_dense @ W_plus)
        C = np.column_stack(cols) if cols else np.zeros((self.ni, 0), dtype=np.float64)

        n_neg_H = int(count_negative_eigenvalues_ldl(H, return_diagnostics=False))
        if r_prime > 0:
            try:
                X = la.solve(H, C, assume_a="sym")
            except la.LinAlgError:
                # H_i(tau) is numerically singular (tau hits an exact eigenvalue)
                H = (tau * (1.0 - 1e-8)) * self._A_tilde_dense - self._B_dense
                H = 0.5 * (H + H.T)
                n_neg_H = int(count_negative_eigenvalues_ldl(H, return_diagnostics=False))
                X = la.solve(H, C, assume_a="sym")
            Schur = 0.5 * ((-C.T @ X) + (-C.T @ X).T)
            n_neg_Schur = int(count_negative_eigenvalues_ldl(Schur, return_diagnostics=False))
        else:
            n_neg_Schur = 0
        return n_neg_H + n_neg_Schur, n_neg_H, n_neg_Schur

    def compute_exact_defect(self, W_plus: np.ndarray) -> float:
        """Exact maximum Rayleigh quotient on constrained subspace null(C_i^T)."""
        r_plus = W_plus.shape[1] if W_plus.size > 0 else 0
        r_prime = self.n0 + r_plus
        if self.ni - r_prime <= 0:
            return 0.0

        if r_prime == 0:
            try:
                w = la.eigvalsh(self._B_dense, self._A_tilde_dense)
            except la.LinAlgError:
                shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(self._A_tilde_dense)))))
                w = la.eigvalsh(self._B_dense, self._A_tilde_dense + shift * np.eye(self.ni))
            return float(np.max(w))

        cols = []
        if self.n0 > 0:
            cols.append(self._BK_ker)
        if r_plus > 0:
            cols.append(self._A_tilde_dense @ W_plus)
        C = np.column_stack(cols)
        Q_c, _ = la.qr(C, mode="full")
        Z = Q_c[:, r_prime:]

        ZB = 0.5 * (Z.T @ self._B_dense @ Z + (Z.T @ self._B_dense @ Z).T)
        ZA = 0.5 * (Z.T @ self._A_tilde_dense @ Z + (Z.T @ self._A_tilde_dense @ Z).T)
        try:
            w = la.eigvalsh(ZB, ZA)
        except la.LinAlgError:
            shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(ZA)))))
            w = la.eigvalsh(ZB, ZA + shift * np.eye(ZA.shape[0]))
        return float(np.max(w))


def evaluate_theorem_t5_predictor_bound(
    op: NeumannGenEOOperator,
    r: int,
    theta: float,
    s_steps: int = 0,
    mode_index: int = -1,
) -> Tuple[float, float, bool]:
    """
    Evaluates the general rank-r, mode-weighted s-step angle bound (Theorem 6.1):
    - s_steps == 0:
        tau_hat(W^(0)) <= lambda_{r+1} + (lambda_1 - lambda_{r+1}) * sin^2(theta)
    - s_steps >= 1 (general rank-r subspace with principal angle theta < pi/2):
        Phi_s = max_{1 <= j <= r} (lambda_j - lambda_{r+1}) * (lambda_{r+1} / lambda_j)^{2s}
              <= lambda_{r+1} * (2s - 1)^{2s - 1} / (2s)^{2s}   (contrast-independent!)
        tau_hat(W^(s)) <= lambda_{r+1} + Phi_s * tan^2(theta).

    Parameters
    ----------
    mode_index : int
        - If mode_index == -1 (default for general test): rotates ALL r target modes
          simultaneously (or mode argmax Phi_s) to test the general worst-case bound Phi_s.
        - If 0 <= mode_index < r: rotates specifically mode j = mode_index (0-based,
          e.g., 0 for highest-contrast mode lambda_1, r-1 for near-threshold mode lambda_r)
          into mode r+1 and returns the general Phi_s bound (which rigorously upper-bounds
          every mode j = 1..r).
    """
    evals, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
    if len(evals) < r + 1:
        return 0.0, 0.0, True

    lam_top = np.asarray(evals[:r], dtype=np.float64)
    lam_1 = float(lam_top[0])
    lam_rplus1 = float(evals[r])

    W_star = W_plus[:, :r]
    W_pert = W_star.copy()
    w_target = W_plus[:, r]

    if mode_index == -1:
        # Pick the exact worst-case mode maximizing (lam_j - lam_{r+1}) * (lam_{r+1}/lam_j)^{2s}
        if s_steps > 0:
            weights = (lam_top - lam_rplus1) * ((lam_rplus1 / np.maximum(lam_top, 1e-30)) ** (2 * s_steps))
            j_worst = int(np.argmax(weights))
        else:
            j_worst = 0
        W_pert[:, j_worst] = np.cos(theta) * W_star[:, j_worst] + np.sin(theta) * w_target
    else:
        j_idx = int(np.clip(mode_index, 0, r - 1))
        W_pert[:, j_idx] = np.cos(theta) * W_star[:, j_idx] + np.sin(theta) * w_target

    if s_steps > 0:
        W_eval = bordered_block_power_step(op, W_pert, s_steps=s_steps, rayleigh_ritz=True)
        phi_s = float(
            np.max((lam_top - lam_rplus1) * ((lam_rplus1 / np.maximum(lam_top, 1e-30)) ** (2 * s_steps)))
        )
        tan_th = np.tan(theta) if theta < 0.5 * np.pi - 1e-9 else 1e9
        theory_bound = lam_rplus1 + phi_s * (tan_th ** 2)
    else:
        W_eval = W_pert
        theory_bound = lam_rplus1 + (lam_1 - lam_rplus1) * (np.sin(theta) ** 2)

    cert = BorderedInertiaCertificate(op)
    actual_defect = cert.compute_exact_defect(W_eval)
    holds = bool(actual_defect <= theory_bound * (1.0 + 1e-7) + 1e-9)
    return actual_defect, float(theory_bound), holds
