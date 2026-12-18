"""
src/baselines.py - Unified Benchmark Baselines for High-Contrast Domain Decomposition.

Part of Inertia-Certified Reuse and Repair of GenEO Coarse Spaces.
Implements the baselines B0 - B7:
- B0: PyAMG (Smoothed Aggregation default/tuned with optional vector near-nullspace B & BSR blocksize,
      and Ruge-Stuben), including setup reuse.
- B1: GenEO + B_i-symmetric Sparse Shift-Invert (ARPACK spla.eigsh) with dynamic threshold parity.
- B2: GenEO + Dense Eigensolve.
- B3: Warm-Start 2-Step Exact Bordered Block Power (BP2) & Real Warm-Start Preconditioned LOBPCG.
- B4: Cache Reuse + Post-Detection (reuse previous coarse space; if PCG stalls, recompute).
- B5: Exact-Match Cache (detect unchanged subdomain matrices via SHA-256).
- B6: Krylov Recycling (Deflated PCG with 1-level Additive Schwarz or Jacobi base preconditioner).
- B7: Coefficient-norm (Frobenius) heuristic trigger baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyamg
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.certify import bordered_block_power_step
from src.geneo import NeumannGenEOOperator
from src.overlapping_geneo import OverlappingPartition2D
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg


@dataclass
class BaselineResult:
    """Standardized performance metrics for linear solvers and baselines."""
    name: str
    num_iterations: int
    converged: bool
    setup_time_ms: float
    solve_time_ms: float
    total_time_ms: float
    final_relative_residual: float
    residual_history: List[float] = field(default_factory=list)
    coarse_dimension: int = 0
    num_recomputed_subdomains: int = 0
    solution: Optional[np.ndarray] = None


# =========================================================================
# B0: PyAMG Solvers
# =========================================================================

def solve_pyamg_sa(
    A: sp.csr_matrix,
    f: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 300,
    cached_hierarchy: Optional[Any] = None,
    tuned: bool = False,
    B: Optional[np.ndarray] = None,
    blocksize: Optional[Tuple[int, int]] = None,
) -> Tuple[BaselineResult, Any]:
    """
    B0-SA: PyAMG Smoothed Aggregation solver (default or high-contrast tuned).
    For vector elasticity systems, pass B (3 rigid-body near-nullspace modes) and blocksize=(2, 2).
    """
    if cached_hierarchy is None:
        t_setup0 = time.perf_counter()
        A_amg = A.tobsr(blocksize=blocksize) if blocksize is not None else A
        sa_kwargs: Dict[str, Any] = {}
        if B is not None:
            sa_kwargs["B"] = B
        if tuned:
            sa_kwargs.update(
                strength=("evolution", {"k": 2, "epsilon": 4.0}),
                smooth=("energy", {"krylov": "cg", "maxiter": 4}),
                improve_candidates=[("block_gauss_seidel", {"sweep": "symmetric", "iterations": 4})],
            )
        ml = pyamg.smoothed_aggregation_solver(A_amg, **sa_kwargs)
        setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0
    else:
        ml = cached_hierarchy
        setup_time_ms = 0.0

    t_solve0 = time.perf_counter()
    res_raw: List[float] = []
    x = ml.solve(f, tol=tol, maxiter=max_iter, residuals=res_raw, accel="cg")
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    norm_f = float(np.linalg.norm(f))
    res_hist = [float(rv / max(norm_f, 1e-30)) for rv in res_raw[1:]]
    num_iters = max(0, len(res_raw) - 1)

    r_final = f - A @ x
    rel_res = float(np.linalg.norm(r_final) / max(norm_f, 1e-30))
    converged = rel_res <= tol

    suffix = " (RBM, Tuned)" if (B is not None and tuned) else (
        " (RBM)" if B is not None else (" (Tuned)" if tuned else "")
    )
    result = BaselineResult(
        name=f"PyAMG-SA{suffix}",
        num_iterations=num_iters,
        converged=converged,
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=rel_res,
        residual_history=res_hist,
        solution=x,
    )
    return result, ml


def solve_pyamg_rs(
    A: sp.csr_matrix,
    f: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 300,
    cached_hierarchy: Optional[Any] = None,
) -> Tuple[BaselineResult, Any]:
    """B0-RS: PyAMG Classical Ruge-Stuben solver, supporting hierarchy reuse."""
    if cached_hierarchy is None:
        t_setup0 = time.perf_counter()
        ml = pyamg.ruge_stuben_solver(A)
        setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0
    else:
        ml = cached_hierarchy
        setup_time_ms = 0.0

    t_solve0 = time.perf_counter()
    res_raw: List[float] = []
    x = ml.solve(f, tol=tol, maxiter=max_iter, residuals=res_raw, accel="cg")
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    norm_f = float(np.linalg.norm(f))
    res_hist = [float(rv / max(norm_f, 1e-30)) for rv in res_raw[1:]]
    num_iters = max(0, len(res_raw) - 1)

    r_final = f - A @ x
    rel_res = float(np.linalg.norm(r_final) / max(norm_f, 1e-30))
    converged = rel_res <= tol

    result = BaselineResult(
        name="PyAMG-RS",
        num_iterations=num_iters,
        converged=converged,
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=rel_res,
        residual_history=res_hist,
        solution=x,
    )
    return result, ml


# =========================================================================
# B1 & B2: Standard GenEO (Sparse Shift-Invert & Dense)
# =========================================================================

def solve_geneo_standard(
    A: sp.csr_matrix,
    partition: OverlappingPartition2D,
    f: np.ndarray,
    tau: float = 1.30,
    tol: float = 1e-8,
    max_iter: int = 300,
    mode: str = "dense",  # 'dense' (B2) or 'sparse' (B1)
    stop_criterion: str = "relative_residual",
) -> Tuple[BaselineResult, BalancedAdditiveSchwarzPreconditioner]:
    """
    Standard GenEO benchmark:
    - B2 ('dense'): computes dense generalized eigensolve per subdomain.
    - B1 ('sparse'): uses sparse shift-invert ARPACK (spla.eigsh) for modes above tau.
    """
    t_setup0 = time.perf_counter()
    coarse_cols = []

    for i in range(partition.num_subdomains):
        op = NeumannGenEOOperator(A, partition, i)
        if op.ni == 0:
            continue

        if mode == "sparse" and op.ni > 24:
            try:
                _, _, W_full = op.solve_geneo_spectrum_sparse(tau_threshold=tau)
            except Exception:
                _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
        else:
            _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)

        if W_full.shape[1] > 0:
            coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))

    bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = bas.initial_guess(f)
    u, res_hist, iters, diag = pcg(
        A, f, M=bas, u0=x0, tol=tol, max_iter=max_iter,
        lambda_min_bound=bas.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    name = "GenEO-Sparse-ARPACK (B1)" if mode == "sparse" else "GenEO-Dense (B2)"
    result = BaselineResult(
        name=name,
        num_iterations=iters,
        converged=diag["converged"],
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=res_hist[-1] if res_hist else 1.0,
        residual_history=res_hist,
        coarse_dimension=bas.nc,
        num_recomputed_subdomains=partition.num_subdomains,
    )
    return result, bas


# =========================================================================
# B3: Warm-Start 2-Step Bordered Block Power (Fixed Rank, Uncertified)
# =========================================================================

def solve_geneo_warm_block_power(
    A: sp.csr_matrix,
    partition: OverlappingPartition2D,
    f: np.ndarray,
    cached_coarse_modes: Dict[int, np.ndarray],
    tau: float = 1.30,
    tol: float = 1e-8,
    max_iter: int = 300,
    stop_criterion: str = "relative_residual",
) -> Tuple[BaselineResult, Dict[int, np.ndarray]]:
    """
    B3: Warm-Start 2-Step Exact Bordered Block Power (BP2), seeded with prior coarse modes.
    Fixes each subdomain's trial rank to the prior query's rank without inertia certification;
    fails when new high-contrast defects increase the true local GenEO rank r_i^*.
    """
    t_setup0 = time.perf_counter()
    coarse_cols = []
    updated_modes: Dict[int, np.ndarray] = {}

    for i in range(partition.num_subdomains):
        op = NeumannGenEOOperator(A, partition, i)
        if op.ni == 0:
            continue

        prev_W = cached_coarse_modes.get(i, None)
        if prev_W is not None and prev_W.shape[1] > op.n0:
            W_plus_init = prev_W[:, op.n0:]
            W_plus = bordered_block_power_step(op, W_plus_init, s_steps=2, rayleigh_ritz=True)
        else:
            _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=tau)

        W_full = (
            np.column_stack([op.K_ker, W_plus])
            if (op.n0 > 0 and W_plus.shape[1] > 0)
            else (op.K_ker if op.n0 > 0 else W_plus)
        )
        updated_modes[i] = W_full

        if W_full.shape[1] > 0:
            coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))

    bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = bas.initial_guess(f)
    u, res_hist, iters, diag = pcg(
        A, f, M=bas, u0=x0, tol=tol, max_iter=max_iter,
        lambda_min_bound=bas.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    result = BaselineResult(
        name="Warm-Start BP2 (B3)",
        num_iterations=iters,
        converged=diag["converged"],
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=res_hist[-1] if res_hist else 1.0,
        residual_history=res_hist,
        coarse_dimension=bas.nc,
    )
    return result, updated_modes


# =========================================================================
# B4: Cache Reuse + Post-Detection
# =========================================================================

def solve_geneo_cache_post_detection(
    A: sp.csr_matrix,
    partition: OverlappingPartition2D,
    f: np.ndarray,
    cached_coarse_modes: Dict[int, np.ndarray],
    stagnation_iter_threshold: int = 40,
    tau: float = 1.30,
    tol: float = 1e-8,
    max_iter: int = 300,
    stop_criterion: str = "relative_residual",
) -> Tuple[BaselineResult, Dict[int, np.ndarray]]:
    """
    B4: Cache Reuse + Post-Detection.
    Directly reuses cached coarse space. Runs PCG up to stagnation_iter_threshold.
    If not converged by stagnation_iter_threshold, triggers full recomputation.
    """
    t_setup0 = time.perf_counter()
    coarse_cols = []
    num_recomputed = 0

    for i in range(partition.num_subdomains):
        W_i = cached_coarse_modes.get(i, None)
        if W_i is not None and W_i.shape[1] > 0:
            op_R_i = partition.get_restriction(i)
            op_D_i = partition.get_pou(i)
            coarse_cols.append(op_R_i.T @ (op_D_i @ sp.csc_matrix(W_i)))

    bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = bas.initial_guess(f)
    u, res_hist, iters, diag = pcg(
        A, f, M=bas, u0=x0, tol=tol, max_iter=stagnation_iter_threshold,
        lambda_min_bound=bas.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0

    updated_modes = dict(cached_coarse_modes)

    if not diag["converged"]:
        t_recomp0 = time.perf_counter()
        coarse_cols = []
        for i in range(partition.num_subdomains):
            op = NeumannGenEOOperator(A, partition, i)
            _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
            updated_modes[i] = W_full
            if W_full.shape[1] > 0:
                coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))
        num_recomputed = partition.num_subdomains
        bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
        setup_time_ms += (time.perf_counter() - t_recomp0) * 1000.0

        t_solve_fb = time.perf_counter()
        x0 = bas.initial_guess(f)
        u, res_hist_fallback, iters_fb, diag = pcg(
            A, f, M=bas, u0=x0, tol=tol, max_iter=max_iter,
            lambda_min_bound=bas.mu_theory, return_diagnostics=True,
            stop_criterion=stop_criterion,
        )
        solve_time_ms += (time.perf_counter() - t_solve_fb) * 1000.0
        res_hist.extend(res_hist_fallback)
        iters += iters_fb

    total_time_ms = setup_time_ms + solve_time_ms

    result = BaselineResult(
        name="Cache+PostDetect (B4)",
        num_iterations=iters,
        converged=diag["converged"],
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=res_hist[-1] if res_hist else 1.0,
        residual_history=res_hist,
        coarse_dimension=bas.nc,
        num_recomputed_subdomains=num_recomputed,
    )
    return result, updated_modes


# =========================================================================
# B5: Exact-Match Cache
# =========================================================================

def solve_geneo_exact_cache(
    A: sp.csr_matrix,
    partition: OverlappingPartition2D,
    f: np.ndarray,
    cached_coarse_modes: Dict[int, np.ndarray],
    cached_local_hashes: Dict[int, str],
    tau: float = 1.30,
    tol: float = 1e-8,
    max_iter: int = 300,
    stop_criterion: str = "relative_residual",
) -> Tuple[BaselineResult, Dict[int, np.ndarray], Dict[int, str]]:
    """
    B5: Exact-Match Cache.
    Checks whether local subdomain matrix entries changed; recomputes only changed subdomains.
    """
    t_setup0 = time.perf_counter()
    coarse_cols = []
    num_recomputed = 0
    updated_modes = dict(cached_coarse_modes)
    updated_hashes = dict(cached_local_hashes)

    import hashlib

    for i in range(partition.num_subdomains):
        R_i = partition.get_restriction(i)
        A_i = (R_i @ A @ R_i.T).tocsr()
        A_i.sort_indices()
        h = hashlib.sha256()
        h.update(np.round(A_i.data, 12).tobytes())
        h.update(A_i.indices.tobytes())
        h.update(A_i.indptr.tobytes())
        h_val = h.hexdigest()

        prev_h = cached_local_hashes.get(i, None)
        if prev_h is not None and h_val == prev_h and i in cached_coarse_modes:
            W_full = cached_coarse_modes[i]
        else:
            op = NeumannGenEOOperator(A, partition, i)
            _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
            updated_modes[i] = W_full
            updated_hashes[i] = h_val
            num_recomputed += 1

        if W_full.shape[1] > 0:
            D_i = partition.get_pou(i)
            coarse_cols.append(R_i.T @ (D_i @ sp.csc_matrix(W_full)))

    bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = bas.initial_guess(f)
    u, res_hist, iters, diag = pcg(
        A, f, M=bas, u0=x0, tol=tol, max_iter=max_iter,
        lambda_min_bound=bas.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    result = BaselineResult(
        name="Exact-Match Cache (B5)",
        num_iterations=iters,
        converged=diag["converged"],
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=res_hist[-1] if res_hist else 1.0,
        residual_history=res_hist,
        coarse_dimension=bas.nc,
        num_recomputed_subdomains=num_recomputed,
    )
    return result, updated_modes, updated_hashes


# =========================================================================
# B6: Krylov Recycling (Deflated PCG with 1-Level Additive Schwarz)
# =========================================================================

def solve_krylov_recycling(
    A: sp.csr_matrix,
    f: np.ndarray,
    recycled_subspace: Optional[np.ndarray] = None,
    num_recycle_vectors: int = 16,
    tol: float = 1e-8,
    max_iter: int = 300,
    partition: Optional[OverlappingPartition2D] = None,
) -> Tuple[BaselineResult, np.ndarray]:
    """
    B6: Krylov Recycling (Deflated PCG).
    When `partition` is supplied, uses a 1-level Additive Schwarz base preconditioner
    (identical local subdomain solves as GenEO/CR-Adapt) for a fair apples-to-apples
    comparison; otherwise falls back to Jacobi preconditioning. Recycles approximate
    lowest Ritz vectors extracted from the Krylov search directions of the solve.
    """
    N = A.shape[0]
    t_setup0 = time.perf_counter()

    # Build base preconditioner (1-level Additive Schwarz when partition is given)
    if partition is not None:
        local_solvers = []
        for i in range(partition.num_subdomains):
            R_i = partition.get_restriction(i)
            if partition.get_subdomain_size(i) > 0:
                A_i = (R_i @ A @ R_i.T).tocsc()
                local_solvers.append((R_i, spla.splu(A_i)))

        def base_M(r: np.ndarray) -> np.ndarray:
            z_loc = np.zeros_like(r)
            for R_i, lu in local_solvers:
                z_loc += R_i.T @ lu.solve(R_i @ r)
            return z_loc
    else:
        diag_A = A.diagonal()
        inv_diag = 1.0 / np.maximum(diag_A, 1e-12)

        def base_M(r: np.ndarray) -> np.ndarray:
            return inv_diag * r

    # Build deflation projection from recycled vectors U (all timed inside setup_time_ms)
    if recycled_subspace is not None and recycled_subspace.shape[1] > 0:
        U = np.asarray(recycled_subspace, dtype=np.float64)
        AU = A @ U
        UAU = 0.5 * (U.T @ AU + (U.T @ AU).T)
        w_u, v_u = la.eigh(UAU)
        keep_u = w_u > 1e-10 * max(1.0, float(np.max(w_u)))
        if np.any(keep_u):
            U = U @ (v_u[:, keep_u] / np.sqrt(w_u[keep_u])[None, :])
            AU = A @ U
        else:
            U = np.zeros((N, 0), dtype=np.float64)
            AU = np.zeros((N, 0), dtype=np.float64)
    else:
        U = np.zeros((N, 0), dtype=np.float64)
        AU = np.zeros((N, 0), dtype=np.float64)

    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    # Because U^T A U = I, initial coarse projection is simply U @ (U^T @ f)
    x0 = U @ (U.T @ f) if U.shape[1] > 0 else np.zeros(N, dtype=np.float64)
    r = f - A @ x0
    norm_f = float(np.linalg.norm(f))
    res_hist = [float(np.linalg.norm(r) / norm_f)]

    # Collect Krylov basis vectors to extract lowest Ritz vectors for next query
    V_krylov: List[np.ndarray] = []

    z = base_M(r)
    if U.shape[1] > 0:
        z = z - U @ (AU.T @ z)
    p = z.copy()
    rz = float(np.dot(r, z))

    iters = 0
    converged = False
    if res_hist[0] <= tol:
        converged = True
    else:
        for k in range(1, max_iter + 1):
            iters = k
            Ap = A @ p
            pAp = float(np.dot(p, Ap))
            if pAp <= 0.0:
                break
            alpha = rz / pAp
            x0 += alpha * p
            r -= alpha * Ap
            rel_res = float(np.linalg.norm(r) / norm_f)
            res_hist.append(rel_res)

            if len(V_krylov) < max(2 * num_recycle_vectors, 32):
                pn = float(np.linalg.norm(p))
                if pn > 1e-14:
                    V_krylov.append(p / pn)

            if rel_res <= tol:
                r_true = f - A @ x0
                rel_true = float(np.linalg.norm(r_true) / norm_f)
                if rel_true <= tol:
                    res_hist[-1] = rel_true
                    converged = True
                    break
                r = r_true
                res_hist[-1] = rel_true

            z = base_M(r)
            if U.shape[1] > 0:
                z = z - U @ (AU.T @ z)
            rz_new = float(np.dot(r, z))
            if rz_new <= 0.0:
                break
            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new

    # Extract lowest Ritz vectors from collected Krylov search space for next query
    if V_krylov:
        V_mat = np.column_stack(V_krylov)
        Q_v, _ = la.qr(V_mat, mode="economic")
        H_v = 0.5 * (Q_v.T @ (A @ Q_v) + (Q_v.T @ (A @ Q_v)).T)
        _, evec_v = la.eigh(H_v)
        k_keep = min(num_recycle_vectors, Q_v.shape[1])
        new_recycle = Q_v @ evec_v[:, :k_keep]
    else:
        new_recycle = np.zeros((N, 0), dtype=np.float64)

    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    result = BaselineResult(
        name="Krylov Recycling (B6)",
        num_iterations=iters,
        converged=converged,
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=res_hist[-1] if res_hist else 1.0,
        residual_history=res_hist,
        coarse_dimension=U.shape[1],
    )
    return result, new_recycle


# =========================================================================
# B3-LOBPCG: Real Warm-Started Sparse Preconditioned LOBPCG
# =========================================================================

def solve_local_geneo_lobpcg(
    op: NeumannGenEOOperator,
    W_init_plus: Optional[np.ndarray],
    tau: float = 1.30,
    pad_vectors: int = 1,
    tol: float = 1e-3,
    maxiter: int = 25,
    seed: int = 42,
    fallback_counter: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Runs actual scipy.sparse.linalg.lobpcg for A_tilde_i v = mu B_i v (largest=False,
    corresponding to largest GenEO eigenvalues lambda = 1/mu) on U_i = {v : K_i^T B_i v = 0},
    warm-started from W_init_plus (padded with random probes for rank growth) and
    preconditioned by the exact sparse bordered saddle-point inverse (PARDISO / SuperLU).
    """
    ni = op.ni
    n0 = op.n0
    if ni == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty, empty

    rng = np.random.default_rng(seed + op.idx * 17)
    n_avail = ni - n0
    if n_avail <= 2:
        _, W_p, W_f = op.solve_geneo_spectrum(tau_threshold=tau)
        return W_p, W_f

    # Assemble warm-start block X (prior modes + random probes so new modes can emerge)
    if W_init_plus is not None and W_init_plus.size > 0:
        k_init = W_init_plus.shape[1]
        n_pad = min(max(pad_vectors, 1), max(0, n_avail - k_init - 1))
        X_raw = (
            np.column_stack([W_init_plus, rng.standard_normal((ni, n_pad))])
            if n_pad > 0
            else W_init_plus.copy()
        )
    else:
        k_blk = min(max(6, pad_vectors + 4), max(1, n_avail // 3))
        X_raw = rng.standard_normal((ni, k_blk))

    # Cap block size to valid LOBPCG regime (scipy lobpcg requires n > 5*k ideally, strictly k < n_avail)
    k_max = max(1, min(X_raw.shape[1], max(1, n_avail // 4)))
    X_init = X_raw[:, :k_max].copy()

    # For very small subdomains where dense eigh is needed by lobpcg, ensure clean conditioning
    A_sp = op.A_tilde_i.tocsc()
    B_sp = op.B_i.tocsc()
    Y_cons = op.K_ker if n0 > 0 else None

    # Build exact sparse bordered saddle-point preconditioner M_prec = (A_tilde_i|_{U_i})^{-1}
    from src.sparse_inertia import PardisoSPD, PardisoSymmetricIndefinite, is_pardiso_available

    if n0 > 0:
        C_k = sp.csc_matrix(B_sp @ op.K_ker)
        Z_0 = sp.csc_matrix((n0, n0), dtype=np.float64)
        M_bord = sp.bmat([[A_sp, C_k], [C_k.T, Z_0]], format="csc")
    else:
        M_bord = A_sp

    p_solver = None
    try:
        if ni > 400 and is_pardiso_available():
            if n0 > 0:
                p_solver = PardisoSymmetricIndefinite(M_bord)
            else:
                p_solver = PardisoSPD(M_bord)

            def _apply_prec(V: np.ndarray) -> np.ndarray:
                V_2d = V[:, None] if V.ndim == 1 else V
                if n0 > 0:
                    rhs = np.vstack([V_2d, np.zeros((n0, V_2d.shape[1]), dtype=np.float64)])
                    out = p_solver.solve(rhs)[:ni, :]
                else:
                    out = p_solver.solve(V_2d)
                return out[:, 0] if V.ndim == 1 else out
        else:
            lu_b = spla.splu(M_bord)

            def _apply_prec(V: np.ndarray) -> np.ndarray:
                V_2d = V[:, None] if V.ndim == 1 else V
                if n0 > 0:
                    rhs = np.vstack([V_2d, np.zeros((n0, V_2d.shape[1]), dtype=np.float64)])
                    out = lu_b.solve(rhs)[:ni, :]
                else:
                    out = lu_b.solve(V_2d)
                return out[:, 0] if V.ndim == 1 else out

        M_op = spla.LinearOperator((ni, ni), matvec=_apply_prec, matmat=_apply_prec, dtype=np.float64)

        # Ensure X_init is linearly independent and B-orthogonal to Y_cons
        if Y_cons is not None:
            BY = B_sp @ Y_cons
            YtBY = 0.5 * (Y_cons.T @ BY + (Y_cons.T @ BY).T)
            X_init = X_init - Y_cons @ la.solve(YtBY, BY.T @ X_init, assume_a="pos")
        X_init, _ = la.qr(X_init, mode="economic")

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            mu_vals, vecs = spla.lobpcg(
                A_sp,
                X_init,
                B=B_sp,
                M=M_op,
                Y=Y_cons,
                tol=tol,
                maxiter=maxiter,
                largest=False,
            )
        valid = mu_vals > 1e-14
        lam_vals = np.where(valid, 1.0 / np.maximum(mu_vals, 1e-14), 0.0)
        keep = lam_vals > tau
        W_plus = vecs[:, keep]
        if W_plus.shape[1] > 0:
            AW = A_sp @ W_plus
            norms = np.sqrt(np.maximum(np.sum(W_plus * AW, axis=0), 1e-30))
            W_plus = W_plus / norms[None, :]
        W_full = (
            np.column_stack([op.K_ker, W_plus])
            if (n0 > 0 and W_plus.shape[1] > 0)
            else (op.K_ker if n0 > 0 else W_plus)
        )
        return W_plus, W_full
    except (la.LinAlgError, ValueError, RuntimeError):
        if fallback_counter is not None:
            fallback_counter.append(op.idx)
        _, W_p, W_f = (
            op.solve_geneo_spectrum_sparse(tau_threshold=tau)
            if ni > 400
            else op.solve_geneo_spectrum(tau_threshold=tau)
        )
        return W_p, W_f
    finally:
        if p_solver is not None:
            p_solver.close()


def solve_geneo_warm_lobpcg(
    A: sp.csr_matrix,
    partition: Any,
    f: np.ndarray,
    cached_modes: Dict[int, np.ndarray],
    tau: float = 1.30,
    tol: float = 1e-8,
    max_iter: int = 300,
    lobpcg_tol: float = 1e-3,
    lobpcg_maxiter: int = 25,
    pad_vectors: int = 1,
    stop_criterion: str = "relative_residual",
) -> Tuple[BaselineResult, Dict[int, np.ndarray]]:
    """
    B3-LOBPCG: Real warm-started sparse preconditioned LOBPCG executed on EVERY subdomain.
    Contrasts all-subdomain warm eigensolving against CR-Adapt's certify-and-repair-only-deficient.
    """
    t_setup0 = time.perf_counter()
    coarse_cols = []
    updated_modes: Dict[int, np.ndarray] = {}

    for i in range(partition.num_subdomains):
        op = NeumannGenEOOperator(A, partition, i)
        if op.ni == 0:
            continue
        W_prev = cached_modes.get(i)
        W_prev_plus = (
            W_prev[:, op.n0 :]
            if (W_prev is not None and W_prev.shape[1] > op.n0)
            else None
        )
        _, W_full = solve_local_geneo_lobpcg(
            op,
            W_prev_plus,
            tau=tau,
            pad_vectors=pad_vectors,
            tol=lobpcg_tol,
            maxiter=lobpcg_maxiter,
        )
        updated_modes[i] = W_full
        if W_full.shape[1] > 0:
            coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))

    bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = bas.initial_guess(f)
    _, res_hist, iters, diag = pcg(
        A, f, M=bas, u0=x0, tol=tol, max_iter=max_iter,
        lambda_min_bound=bas.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    result = BaselineResult(
        name="Warm-Start LOBPCG (B3-LOBPCG)",
        num_iterations=iters,
        converged=bool(diag["converged"]),
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=float(res_hist[-1]),
        residual_history=res_hist,
        coarse_dimension=bas.nc,
        num_recomputed_subdomains=partition.num_subdomains,
    )
    return result, updated_modes


# =========================================================================
# B7: Heuristic Coefficient-Norm Trigger (Uncertified Relative Frobenius Rule)
# =========================================================================

def solve_geneo_heuristic_trigger(
    A: sp.csr_matrix,
    partition: Any,
    f: np.ndarray,
    cached_modes: Dict[int, np.ndarray],
    cached_local_mats: Dict[int, sp.csr_matrix],
    tau: float = 1.30,
    rel_change_thresh: float = 0.05,
    tol: float = 1e-8,
    max_iter: int = 300,
    stop_criterion: str = "relative_residual",
) -> Tuple[BaselineResult, Dict[int, np.ndarray], Dict[int, sp.csr_matrix], List[float]]:
    """
    B7: Heuristic Coefficient-Norm Trigger baseline.
    Recomputes local GenEO on subdomain i iff ||A_i^(k) - A_i^(k-1)||_F / ||A_i^(k-1)||_F > rel_change_thresh;
    otherwise blindly reuses cached_modes[i] without spectral certification.
    """
    t_setup0 = time.perf_counter()
    coarse_cols = []
    updated_modes: Dict[int, np.ndarray] = {}
    updated_mats: Dict[int, sp.csr_matrix] = {}
    rel_changes: List[float] = []
    num_recomputed = 0

    for i in range(partition.num_subdomains):
        R_i = partition.get_restriction(i)
        ni = partition.get_subdomain_size(i)
        if ni == 0:
            continue
        A_i = (R_i @ A @ R_i.T).tocsr()
        A_prev = cached_local_mats.get(i)

        if A_prev is not None and i in cached_modes:
            diff_norm = float(spla.norm(A_i - A_prev, ord="fro"))
            base_norm = max(float(spla.norm(A_prev, ord="fro")), 1e-30)
            rel_chg = diff_norm / base_norm
        else:
            rel_chg = float("inf")
        rel_changes.append(rel_chg)

        if rel_chg > rel_change_thresh or i not in cached_modes:
            op = NeumannGenEOOperator(A, partition, i)
            if op.ni > 400:
                _, _, W_full = op.solve_geneo_spectrum_sparse(tau_threshold=tau)
            else:
                _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
            updated_modes[i] = W_full
            updated_mats[i] = A_i
            num_recomputed += 1
        else:
            W_full = cached_modes[i]
            updated_modes[i] = W_full
            updated_mats[i] = A_prev  # Keep reference snapshot from last rebuild

        if W_full.shape[1] > 0:
            D_i = partition.get_pou(i)
            coarse_cols.append(R_i.T @ (D_i @ sp.csc_matrix(W_full)))

    bas = BalancedAdditiveSchwarzPreconditioner(A, partition, coarse_cols, tau_max=tau)
    setup_time_ms = (time.perf_counter() - t_setup0) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = bas.initial_guess(f)
    _, res_hist, iters, diag = pcg(
        A, f, M=bas, u0=x0, tol=tol, max_iter=max_iter,
        lambda_min_bound=bas.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_time_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_time_ms = setup_time_ms + solve_time_ms

    result = BaselineResult(
        name=f"Heuristic Trigger (B7, d={rel_change_thresh:.2f})",
        num_iterations=iters,
        converged=bool(diag["converged"]),
        setup_time_ms=setup_time_ms,
        solve_time_ms=solve_time_ms,
        total_time_ms=total_time_ms,
        final_relative_residual=float(res_hist[-1]),
        residual_history=res_hist,
        coarse_dimension=bas.nc,
        num_recomputed_subdomains=num_recomputed,
    )
    return result, updated_modes, updated_mats, rel_changes
