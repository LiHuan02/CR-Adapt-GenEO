"""
src/repair.py - Targeted Coarse Space Repair and Exact Bordered Pre-Smoothing (Algorithm 1).

Part of Inertia-Certified Reuse and Repair of GenEO Coarse Spaces.
Implements:
1. Shared sparse bordered saddle-point factorization [[A_tilde_i, B_i K_i], [K_i^T B_i, 0]]
   used for BOTH exact bordered block power pre-smoothing (Theorem 6.1) AND deflated
   sparse block-Krylov extraction of the exact n_e missing modes (zero dense QR / Z^T B Z!).
2. Fast single-factorization Weyl-verified bordered inertia certification (Theorems 4.1 & 5.1).
3. Mandatory re-certification after every repair step with fallback preserving weyl_check.
4. Detailed stage-by-stage timing breakdown (pre_smooth, cert, repair).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.certify import BorderedInertiaCertificate


@dataclass
class RepairHistory:
    """Diagnostic record for subdomain coarse space certification and repair."""
    subdomain_idx: int
    initial_modes: int
    final_modes: int
    repair_steps: int
    is_certified: bool
    missing_modes_history: List[int] = field(default_factory=list)
    certificate_times_ms: List[float] = field(default_factory=list)
    repair_times_ms: List[float] = field(default_factory=list)
    pre_smooth_time_ms: float = 0.0
    total_time_ms: float = 0.0


class TargetedCoarseRepairer:
    """
    Certification and targeted repair loop for subdomain coarse spaces.
    Deficient subdomains undergo targeted deflated block-Krylov extraction of the
    exact deficit count n_e (reusing the sparse bordered factorization from pre-smoothing),
    followed by mandatory re-certification.
    """

    def __init__(
        self,
        op: Any,
        tau: float = 1.30,
        eps_margin: float = 1e-4,
        max_repair_budget: int = 3,
        pre_smooth_steps: int = 0,
        two_sided: bool = False,
        weyl_check: bool = True,
        prune_ritz_factor: float = 0.85,
        guard_margin: float = 0.0,
        sparse_threshold: int = 400,
    ):
        self.op = op
        self.tau = tau
        self.eps_margin = eps_margin
        self.max_repair_budget = max_repair_budget
        self.pre_smooth_steps = pre_smooth_steps
        self.two_sided = two_sided
        self.weyl_check = weyl_check
        self.prune_ritz_factor = prune_ritz_factor
        self.guard_margin = guard_margin
        self.sparse_threshold = int(sparse_threshold)
        self.certificate = BorderedInertiaCertificate(op, sparse_threshold=sparse_threshold)

    def _build_sparse_bordered_operator(self):
        """Factors the exact sparse bordered saddle-point matrix ONCE for T_i = (A_tilde_i|_{U_i})^{-1}(B_i|_{U_i})."""
        ni = self.op.ni
        n0 = self.op.n0
        A_sp = self.op.A_tilde_i.tocsc()
        B_sp = self.op.B_i.tocsc()

        from src.sparse_inertia import PardisoSPD, PardisoSymmetricIndefinite, is_pardiso_available

        use_pardiso = (ni > self.sparse_threshold) and is_pardiso_available()
        if n0 > 0:
            C_k = sp.csc_matrix(B_sp @ self.op.K_ker)
            Z_0 = sp.csc_matrix((n0, n0), dtype=np.float64)
            M_bord = sp.bmat([[A_sp, C_k], [C_k.T, Z_0]], format="csc")
            if use_pardiso:
                p_solver = PardisoSymmetricIndefinite(M_bord)

                def apply_T(X: np.ndarray) -> np.ndarray:
                    rhs = np.vstack([B_sp @ X, np.zeros((n0, X.shape[1]), dtype=np.float64)])
                    return p_solver.solve(rhs)[:ni, :]

                return A_sp, B_sp, apply_T, p_solver
            lu_b = spla.splu(M_bord)

            def apply_T(X: np.ndarray) -> np.ndarray:
                rhs = np.vstack([B_sp @ X, np.zeros((n0, X.shape[1]), dtype=np.float64)])
                return lu_b.solve(rhs)[:ni, :]

            return A_sp, B_sp, apply_T, None
        else:
            if use_pardiso:
                p_solver = PardisoSPD(A_sp)

                def apply_T(X: np.ndarray) -> np.ndarray:
                    return p_solver.solve(B_sp @ X)

                return A_sp, B_sp, apply_T, p_solver
            try:
                lu_b = spla.splu(A_sp)
            except RuntimeError:
                shift = 1e-12 * max(1.0, float(np.max(np.abs(A_sp.diagonal()))))
                lu_b = spla.splu((A_sp + shift * sp.eye(ni, format="csc")).tocsc())

            def apply_T(X: np.ndarray) -> np.ndarray:
                return lu_b.solve(B_sp @ X)

            return A_sp, B_sp, apply_T, None

    def repair_candidate_subspace(
        self,
        W_candidate_plus: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, RepairHistory]:
        """Executes Algorithm 1 with shared sparse bordered pre-smoothing and deflated Krylov repair."""
        t_start = time.perf_counter()
        ni = self.op.ni
        n0 = self.op.n0
        K_ker = self.op.K_ker

        if ni == 0:
            return (
                np.zeros((0, 0), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
                RepairHistory(self.op.idx, 0, 0, 0, True, total_time_ms=0.0),
            )

        A_sp = self.op.A_tilde_i.tocsc()
        B_sp = self.op.B_i.tocsc()
        apply_T = None  # Lazily factored ONCE and shared between pre-smoothing & repair!
        pardiso_handle = None

        def _orthonorm_A(W: np.ndarray, tol_g: float = 1e-10) -> np.ndarray:
            if W.size == 0 or W.shape[1] == 0:
                return np.zeros((ni, 0), dtype=np.float64)
            AW = A_sp @ W
            G = 0.5 * (W.T @ AW + (W.T @ AW).T)
            w_g, v_g = la.eigh(G)
            keep_mask = w_g > tol_g * max(1.0, float(np.max(w_g)))
            if not np.any(keep_mask):
                return np.zeros((ni, 0), dtype=np.float64)
            return W @ (v_g[:, keep_mask] / np.sqrt(w_g[keep_mask])[None, :])

        try:
            # 1. Prepare initial candidate on U_i = {v : K_ker^T B_i v = 0}
            t_pre0 = time.perf_counter()
            if W_candidate_plus is not None and W_candidate_plus.size > 0:
                W_curr = np.asarray(W_candidate_plus, dtype=np.float64).copy()
                if n0 > 0:
                    # Exact B_i-orthogonal projection onto U_i = {v : K_i^T B_i v = 0},
                    # preserving span(K_i, W_curr) without introducing high-contrast B_i K_i spikes.
                    BK = self.certificate._BK_ker
                    G_ker = 0.5 * (K_ker.T @ BK + (K_ker.T @ BK).T)
                    try:
                        coeffs_ker = la.solve(G_ker, BK.T @ W_curr, assume_a="pos")
                    except la.LinAlgError:
                        coeffs_ker, *_ = la.lstsq(G_ker, BK.T @ W_curr)
                    W_curr = W_curr - K_ker @ coeffs_ker
                W_curr = _orthonorm_A(W_curr)

                tau_prune_ref = self.tau * (1.0 - self.guard_margin) if self.guard_margin > 0.0 else self.tau
                # Exact bordered saddle-point preconditioned block power iteration (Theorem 6.1)
                if self.pre_smooth_steps > 0 and W_curr.shape[1] > 0:
                    A_sp, B_sp, apply_T, pardiso_handle = self._build_sparse_bordered_operator()
                    for _ in range(self.pre_smooth_steps):
                        Y = apply_T(W_curr)
                        W_curr = _orthonorm_A(Y, tol_g=1e-12)
                        if W_curr.shape[1] == 0:
                            break
                    if W_curr.shape[1] > 0:
                        BW = B_sp @ W_curr
                        H_rr = 0.5 * (W_curr.T @ BW + (W_curr.T @ BW).T)
                        w_rr, v_rr = la.eigh(H_rr)
                        w_rr = w_rr[::-1]
                        v_rr = v_rr[:, ::-1]
                        if self.prune_ritz_factor > 0.0:
                            keep_rr = w_rr >= self.prune_ritz_factor * tau_prune_ref
                            v_rr = v_rr[:, keep_rr]
                        W_curr = W_curr @ v_rr if v_rr.shape[1] > 0 else np.zeros((ni, 0), dtype=np.float64)
            else:
                W_curr = np.zeros((ni, 0), dtype=np.float64)
            pre_smooth_ms = (time.perf_counter() - t_pre0) * 1000.0

            init_modes = W_curr.shape[1]
            history = RepairHistory(
                subdomain_idx=self.op.idx,
                initial_modes=init_modes,
                final_modes=init_modes,
                repair_steps=0,
                is_certified=False,
                pre_smooth_time_ms=pre_smooth_ms,
            )

            is_certified = False

            # 2. Certification and targeted repair loop
            for step in range(self.max_repair_budget + 1):
                t_cert0 = time.perf_counter()
                cert_res = self.certificate.certify_subspace(
                    W_curr,
                    tau=self.tau,
                    eps_margin=self.eps_margin,
                    two_sided=self.two_sided,
                    weyl_check=self.weyl_check,
                    diagonal_scaling=True,
                    guard_margin=self.guard_margin,
                )
                dt_cert = (time.perf_counter() - t_cert0) * 1000.0

                history.certificate_times_ms.append(dt_cert)
                history.missing_modes_history.append(cert_res.num_missing_modes)

                if cert_res.is_certified:
                    is_certified = True
                    break

                if step == self.max_repair_budget:
                    break

                # 3. Targeted defect repair: extract top n_e modes on U_i \cap null(W_curr^T A_tilde)
                t_rep0 = time.perf_counter()
                n_e = cert_res.num_missing_modes
                if n_e == 0:
                    # Failed stability check rather than missing modes -> fallback
                    break
                r_plus = W_curr.shape[1]
                r_prime = n0 + r_plus
                m_z = ni - r_prime
                if m_z <= 0:
                    break

                n_extract = min(n_e, m_z)
                # Cold start on large sparse subdomains (n_i > sparse_threshold): Corollary 4.2 Rank Oracle
                # already gives exact r_i^* = n_e -> jump directly to rank-oracle-guided sparse eigensolve!
                if r_plus == 0 and ni > self.sparse_threshold and hasattr(self.op, "solve_geneo_spectrum_sparse"):
                    tau_fb = self.tau * (1.0 - self.guard_margin) if self.guard_margin > 0.0 else self.tau
                    _, W_curr, _ = self.op.solve_geneo_spectrum_sparse(tau_threshold=tau_fb, max_modes=n_extract)
                    dt_rep = (time.perf_counter() - t_rep0) * 1000.0
                    history.repair_times_ms.append(dt_rep)
                    history.repair_steps += 1
                    continue

                use_sparse_krylov = (ni > 64) and (n_extract <= m_z // 3)

                if use_sparse_krylov:
                    # Fast deflated sparse block-Krylov reusing the bordered saddle-point factorization!
                    if apply_T is None:
                        A_sp, B_sp, apply_T, pardiso_handle = self._build_sparse_bordered_operator()
                    AW_c = A_sp @ W_curr if r_plus > 0 else np.zeros((ni, 0), dtype=np.float64)

                    def _defl(X: np.ndarray) -> np.ndarray:
                        if r_plus == 0:
                            return X
                        # Double Gram-Schmidt in A_tilde-inner product for numerical orthogonality
                        X = X - W_curr @ (AW_c.T @ X)
                        X = X - W_curr @ (AW_c.T @ X)
                        return X

                    rng_k = np.random.default_rng(10007 + self.op.idx * 31 + step)
                    if ni > self.sparse_threshold:
                        blk_sz = min(max(n_extract + 3, 5), m_z)
                        k_target = 8
                    else:
                        blk_sz = min(max(n_extract + 2, 4), m_z)
                        k_target = 5
                    n_ksteps = k_target if m_z >= k_target * blk_sz else max(2, m_z // max(blk_sz, 1))
                    V_cur = _defl(apply_T(rng_k.standard_normal((ni, blk_sz))))
                    basis_blocks: List[Tuple[np.ndarray, np.ndarray]] = []
                    for _ in range(n_ksteps):
                        for B_prev, AB_prev in basis_blocks:
                            V_cur = V_cur - B_prev @ (AB_prev.T @ V_cur)
                        V_cur = _defl(V_cur)
                        Q_blk = _orthonorm_A(V_cur, tol_g=1e-12)
                        if Q_blk.shape[1] == 0:
                            break
                        basis_blocks.append((Q_blk, A_sp @ Q_blk))
                        V_cur = _defl(apply_T(Q_blk))

                    if basis_blocks:
                        Q_all = np.column_stack([b[0] for b in basis_blocks])
                        BQ = B_sp @ Q_all
                        H_rr = 0.5 * (Q_all.T @ BQ + (Q_all.T @ BQ).T)
                        _, v_rr = la.eigh(H_rr)
                        V_add = Q_all @ v_rr[:, ::-1][:, : min(n_extract, Q_all.shape[1])]
                    else:
                        use_sparse_krylov = False

                if not use_sparse_krylov:
                    # Exact dense QR + partial dsygvx for small subdomains or large deficit fractions
                    A_tilde_dense = self.certificate._A_tilde_dense
                    B_dense = self.certificate._B_dense
                    if r_prime == 0:
                        Z = np.eye(ni, dtype=np.float64)
                    else:
                        cols = []
                        if n0 > 0:
                            cols.append(self.certificate._BK_ker)
                        if r_plus > 0:
                            cols.append(A_tilde_dense @ W_curr)
                        C = np.column_stack(cols)
                        Q_c, _ = la.qr(C, mode="full")
                        Z = Q_c[:, r_prime:]
                    ZB = 0.5 * (Z.T @ B_dense @ Z + (Z.T @ B_dense @ Z).T)
                    ZA = 0.5 * (Z.T @ A_tilde_dense @ Z + (Z.T @ A_tilde_dense @ Z).T)
                    try:
                        _, v_z = la.eigh(ZB, ZA, subset_by_index=[m_z - n_extract, m_z - 1])
                    except la.LinAlgError:
                        shift = 1e-11 * max(1.0, float(np.max(np.abs(np.diag(ZA)))))
                        _, v_z = la.eigh(ZB, ZA + shift * np.eye(m_z), subset_by_index=[m_z - n_extract, m_z - 1])
                    V_add = Z @ v_z[:, ::-1]

                # Re-orthonormalize combined [W_curr, V_add] and apply lightweight Rayleigh-Ritz pruning
                W_comb = np.column_stack([W_curr, V_add]) if W_curr.shape[1] > 0 else V_add
                W_curr = _orthonorm_A(W_comb, tol_g=1e-10)
                if self.prune_ritz_factor > 0.0 and W_curr.shape[1] > 1:
                    BW_c = B_sp @ W_curr
                    H_rr_c = 0.5 * (W_curr.T @ BW_c + (W_curr.T @ BW_c).T)
                    w_rr_c, v_rr_c = la.eigh(H_rr_c)
                    w_rr_c = w_rr_c[::-1]
                    v_rr_c = v_rr_c[:, ::-1]
                    tau_prune_ref = self.tau * (1.0 - self.guard_margin) if self.guard_margin > 0.0 else self.tau
                    keep_rr_c = w_rr_c >= self.prune_ritz_factor * tau_prune_ref
                    if np.any(keep_rr_c):
                        W_curr = W_curr @ v_rr_c[:, keep_rr_c]

                dt_rep = (time.perf_counter() - t_rep0) * 1000.0
                history.repair_times_ms.append(dt_rep)
                history.repair_steps += 1

            # 4. Fallback to rank-oracle-guided exact eigensolve if not certified (preserves weyl_check!)
            if not is_certified:
                t_fb0 = time.perf_counter()
                tau_fb = self.tau * (1.0 - self.guard_margin) if self.guard_margin > 0.0 else self.tau
                r_star = self.certificate.get_rank_oracle_dimension(tau_fb)
                if ni > self.sparse_threshold and hasattr(self.op, "solve_geneo_spectrum_sparse"):
                    _, W_curr, _ = self.op.solve_geneo_spectrum_sparse(tau_threshold=tau_fb, max_modes=r_star)
                else:
                    _, W_curr, _ = self.op.solve_geneo_spectrum(tau_threshold=tau_fb, max_modes=r_star)
                final_cert = self.certificate.certify_subspace(
                    W_curr, tau=self.tau, two_sided=False, weyl_check=self.weyl_check, guard_margin=self.guard_margin
                )
                is_certified = final_cert.is_certified
                history.repair_times_ms.append((time.perf_counter() - t_fb0) * 1000.0)
        finally:
            if pardiso_handle is not None:
                pardiso_handle.close()

        history.final_modes = W_curr.shape[1]
        history.is_certified = is_certified
        history.total_time_ms = (time.perf_counter() - t_start) * 1000.0

        W_full = (
            np.column_stack([K_ker, W_curr])
            if (n0 > 0 and W_curr.shape[1] > 0)
            else (K_ker if n0 > 0 else W_curr)
        )
        return W_curr, W_full, history
