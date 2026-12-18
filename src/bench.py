"""
src/bench.py - Comprehensive Scientific Benchmark Suite (Experiments E1 - E11).

Enforces single-threaded BLAS/MKL (OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1)
before importing NumPy/SciPy so per-subdomain wall-clock timings reflect true algorithmic
work without OpenBLAS/MKL thread-pool spinlock contention on small blocks.

Single source of truth for all manuscript macros, tables, and figures (output/experiments_data.json):
- E1: Lemma 3.2 (N=16..128), Multi-Scale Theorem 3.4 Additive Spectrum (M=9, 16, 64 subdomains),
      and Independent Theorem 4.1 Validation (200 distinct random PDEs vs full-space GEVP).
- E2: Equal-quality multi-seed baselines (PyAMG-SA Default/Tuned, PyAMG-RS, equal-quality B1/B2,
      1-level Schwarz Krylov Recycling B6, CR-Adapt Cold/Cached/Cached+BP1) + stage profile.
- E3: Candidate source ablation with exact bordered 1-step block power, real theta_max,
      and rank inflation N_c / r*.
- E4: (a) Multi-seed perturbation sweep (10 seeds x 16 subdomains, Warm-Start BP2 B3 & Schwarz B6);
      (b) Converged Large-Scale N=128 (M=64) cost-model evaluation with Gauss-Radau energy stopping;
      (c) 10-step multi-query parametric evolution sequence on N=128 (M=64) cumulative timing.
- E5: Dense LDL^T vs Dense eigh vs B_i-symmetric Sparse Shift-Invert ARPACK vs Warm-Start LOBPCG
      vs MKL PARDISO Haynsworth (2D & 3D, equal rank r_c=k=6, true 5% A-norm warm-start, + floating n_0=1).
- E6: (a) gamma = 10^7 energy-norm vs residual stopping (with measured float64 residual floor);
      (b) 2D high-contrast heterogeneous composite linear elasticity (E_max/E_min = 10^6, nu=0.35 & 0.48,
          PyAMG-SA with 2x2 BSR + 3 exact rigid-body near-nullspace modes, analytic n_0=3 kernel,
          and true relative A-norm error verification).
- E7: Ill-conditioned floating-point sweep across gamma in {1e4, 1e6, 1e8, 1e10, 1e12} comparing
      1-sided LDL^T, Weyl stability criterion (with exact reconstructed backward-error audit),
      and Rump (2006) verified SPD check.
- E8: Corollary 3.7 vs Meurant-Tichy (2013) Gauss-Radau energy-norm efficiency index.
- E9: General rank-r, contrast-independent mode-weighted s-step Theorem 6.1 (s=0, 1, 2)
      testing BOTH high-contrast mode j=1 AND near-threshold worst-case mode j=r.
- E10: 3D high-contrast diffusion weak scaling (M=8, 27, 64 up to 48^3=110,592 DOFs) and
       8-step 3D sequential multi-event topology-jump sequence (36^3=46,656 DOFs, M=27).
- E11: Adversarial thin-fracture percolation counterexample vs Frobenius heuristic trigger B7
       and Proposition 5.2 near-threshold false-negative & guard-band audit.
"""

from __future__ import annotations

import os

# Must be set before importing numpy/scipy for clean, reproducible per-subdomain BLAS/MKL timings
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyamg
import scipy
import scipy.linalg as la
import scipy.linalg.lapack as clapack
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.baselines import (
    solve_geneo_cache_post_detection,
    solve_geneo_heuristic_trigger,
    solve_geneo_standard,
    solve_geneo_warm_block_power,
    solve_geneo_warm_lobpcg,
    solve_krylov_recycling,
    solve_local_geneo_lobpcg,
    solve_pyamg_rs,
    solve_pyamg_sa,
)
from src.certify import (
    BorderedInertiaCertificate,
    bordered_block_power_step,
    compute_ldl_backward_error_norm,
    compute_subspace_principal_angle,
    evaluate_theorem_t5_predictor_bound,
)
from src.elasticity import (
    ElasticityNeumannOperator,
    ElasticityPartition2D,
    assemble_2d_elasticity_problem,
    build_2d_rigid_body_modes,
)
from src.geneo import NeumannGenEOOperator, verify_lemma_l1_energy_partition
from src.mesh import Mesh2D
from src.mesh3d import (
    Mesh3D,
    OverlappingPartition3D,
    assemble_3d_diffusion,
    generate_3d_channels_and_inclusions,
    generate_3d_topology_jump_sequence,
)
from src.overlapping_geneo import OverlappingPartition2D
from src.pde_problems import (
    PDEProblem,
    generate_cross_boundary_channels,
    generate_high_contrast_inclusions,
    generate_lognormal_grf,
    generate_percolation_bridge_pair,
)
from src.repair import TargetedCoarseRepairer
from src.sparse_inertia import (
    PardisoSPD,
    count_negative_eigenvalues_sparse_haynsworth,
    is_pardiso_available,
)
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg


def _warmup_solvers() -> None:
    """Warm up PyAMG, LAPACK dsytrf/dsycon/eigh, SuperLU, and MKL PARDISO before timed benchmarks."""
    mesh = Mesh2D(16, 16)
    a = generate_cross_boundary_channels(mesh, contrast=1e2)
    prob = PDEProblem(mesh, a)
    f = np.ones(prob.A.shape[0], dtype=np.float64)
    _ = solve_pyamg_sa(prob.A, f, tol=1e-6, max_iter=20)
    _ = solve_pyamg_rs(prob.A, f, tol=1e-6, max_iter=20)
    K_w = np.asfortranarray(np.eye(64, dtype=np.float64))
    a_f, ip, _ = clapack.dsytrf(K_w, lower=1)
    _ = clapack.dsycon(a_f, ip, 1.0, lower=1)
    if is_pardiso_available():
        from src.sparse_inertia import PardisoSymmetricIndefinite
        with PardisoSPD(prob.A) as ps:
            _ = ps.solve(f)
        with PardisoSymmetricIndefinite(prob.A) as pi:
            _ = pi.solve(f)


def _solve_cr_adapt(
    A: sp.csr_matrix,
    part: Any,
    f: np.ndarray,
    tau: float = 1.30,
    tol: float = 1e-8,
    max_iter: int = 300,
    candidate_modes: Dict[int, np.ndarray] | None = None,
    pre_smooth_steps: int = 0,
    eps_margin: float = 1e-4,
    two_sided: bool = False,
    stop_criterion: str = "relative_residual",
    op_builder: Any = None,
    guard_margin: float = 0.0,
) -> Dict[str, Any]:
    """Run Algorithm 1 (CR-Adapt) with full stage-by-stage timing breakdown."""
    t_op = 0.0
    t_pre = 0.0
    t_cert = 0.0
    t_rep = 0.0
    t_prec = 0.0
    coarse_cols: List[sp.csc_matrix] = []
    updated_modes: Dict[int, np.ndarray] = {}
    pass_count = 0
    total_deficits = 0
    deficit_list: List[int] = []

    t_setup_start = time.perf_counter()
    for i in range(part.num_subdomains):
        t0 = time.perf_counter()
        op = op_builder(i) if op_builder is not None else NeumannGenEOOperator(A, part, i)
        if op.ni == 0:
            t_op += (time.perf_counter() - t0) * 1000.0
            continue

        W_init = None
        if candidate_modes is not None and i in candidate_modes:
            W_cand = candidate_modes[i]
            if W_cand.shape[1] > op.n0:
                W_init = W_cand[:, op.n0:]

        repairer = TargetedCoarseRepairer(
            op,
            tau=tau,
            eps_margin=eps_margin,
            max_repair_budget=3,
            pre_smooth_steps=pre_smooth_steps,
            two_sided=two_sided,
            weyl_check=True,
            guard_margin=guard_margin,
        )
        t_op += (time.perf_counter() - t0) * 1000.0
        _, W_full, hist = repairer.repair_candidate_subspace(W_init)
        updated_modes[i] = W_full

        t_pre += hist.pre_smooth_time_ms
        t_cert += sum(hist.certificate_times_ms)
        t_rep += sum(hist.repair_times_ms)

        init_def = hist.missing_modes_history[0] if hist.missing_modes_history else 0
        deficit_list.append(int(init_def))
        total_deficits += int(init_def)
        if hist.repair_steps == 0 and hist.is_certified:
            pass_count += 1

        if W_full.shape[1] > 0:
            t_p0 = time.perf_counter()
            coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))
            t_prec += (time.perf_counter() - t_p0) * 1000.0

    t_prec0 = time.perf_counter()
    prec = BalancedAdditiveSchwarzPreconditioner(A, part, coarse_cols, tau_max=tau)
    t_prec += (time.perf_counter() - t_prec0) * 1000.0
    setup_ms = (time.perf_counter() - t_setup_start) * 1000.0

    t_solve0 = time.perf_counter()
    x0 = prec.initial_guess(f)
    u, res_hist, iters, diag = pcg(
        A, f, M=prec, u0=x0, tol=tol, max_iter=max_iter,
        lambda_min_bound=prec.mu_theory, return_diagnostics=True,
        stop_criterion=stop_criterion,
    )
    solve_ms = (time.perf_counter() - t_solve0) * 1000.0
    total_ms = setup_ms + solve_ms

    return {
        "solution": u,
        "setup_time_ms": round(setup_ms, 2),
        "solve_time_ms": round(solve_ms, 2),
        "total_time_ms": round(total_ms, 2),
        "stages_ms": {
            "op_init": round(t_op, 2),
            "pre_smooth": round(t_pre, 2),
            "cert": round(t_cert, 2),
            "repair": round(t_rep, 2),
            "prec_init": round(t_prec, 2),
            "pcg": round(solve_ms, 2),
        },
        "iterations": int(iters),
        "converged": bool(diag["converged"]),
        "final_residual": float(f"{res_hist[-1]:.2e}") if res_hist else 1.0,
        "final_rel_energy_bound": (
            float(f"{diag['final_rel_energy_bound']:.2e}")
            if diag["final_rel_energy_bound"] is not None
            else None
        ),
        "coarse_dim": int(prec.nc),
        "pass_rate_pct": round(100.0 * pass_count / max(1, part.num_subdomains), 2),
        "total_deficits": int(total_deficits),
        "deficits_per_subdomain": deficit_list,
        "updated_modes": updated_modes,
    }


def _compute_exact_r_star_total(A: sp.csr_matrix, part: OverlappingPartition2D, tau: float) -> int:
    total = 0
    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(A, part, i)
        if op.ni == 0:
            continue
        cert = BorderedInertiaCertificate(op)
        total += op.n0 + cert.get_rank_oracle_dimension(tau)
    return int(total)


# =========================================================================
# E1: Lemma 3.2, Multi-Scale Theorem 3.4 (M=9, 16, 64), and Theorem 4.1 Validation
# =========================================================================

def run_experiment_e1() -> Dict[str, Any]:
    print("[E1] Running Lemma 3.2, Multi-Scale Theorem 3.4 (M=9, 16, 64), and Theorem 4.1 (200 random PDEs)...")
    results: Dict[str, Any] = {}

    l1_data = []
    for N in [16, 32, 48, 64, 128]:
        for gamma in [1e2, 1e4, 1e6]:
            mesh = Mesh2D(N, N)
            a = generate_cross_boundary_channels(mesh, contrast=gamma)
            prob = PDEProblem(mesh, a)
            part = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=2)
            ratio_neumann, km, holds_neumann = verify_lemma_l1_energy_partition(
                prob.A, part, matrix_type="neumann"
            )
            ratio_dir, _, _ = verify_lemma_l1_energy_partition(
                prob.A, part, matrix_type="dirichlet"
            )
            l1_data.append({
                "N": N,
                "gamma": float(gamma),
                "k_m": float(km),
                "ratio_neumann": round(ratio_neumann, 4),
                "ratio_dirichlet": round(ratio_dir, 2),
                "holds_neumann": bool(holds_neumann),
            })
    results["L1_energy_partition"] = l1_data

    t1_configs = [
        (24, 3, 1e3, True),
        (24, 3, 1e5, True),
        (24, 3, 1e7, True),
        (48, 4, 1e6, False),
        (64, 8, 1e6, False),
    ]
    t1_data = []
    tau = 1.30
    kc, km = 4, 4
    mu_theory = min(1.0, 1.0 / (km * tau))

    for N_g, n_sub_1d, gamma, use_dense in t1_configs:
        mesh = Mesh2D(N_g, N_g)
        a = generate_cross_boundary_channels(mesh, contrast=gamma)
        prob = PDEProblem(mesh, a)
        part = OverlappingPartition2D(mesh, num_coarse_x=n_sub_1d, num_coarse_y=n_sub_1d, overlap=2)
        coarse_cols = []
        for i in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob.A, part, i)
            _, _, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
            if W_full.shape[1] > 0:
                coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))

        prec = BalancedAdditiveSchwarzPreconditioner(prob.A, part, coarse_cols, tau_max=tau)
        n_dof = prob.A.shape[0]
        if use_dense:
            M_inv_A = np.zeros((n_dof, n_dof), dtype=np.float64)
            for col in range(n_dof):
                e_col = np.zeros(n_dof, dtype=np.float64)
                e_col[col] = 1.0
                M_inv_A[:, col] = prec.matvec(prob.A @ e_col)
            evals_p = la.eigvals(M_inv_A).real
            lam_min, lam_max = float(np.min(evals_p)), float(np.max(evals_p))
        else:
            rng_l = np.random.default_rng(100 + N_g)
            r_v = rng_l.standard_normal(n_dof)
            z_v = prec.matvec(r_v)
            p_v = z_v.copy()
            rz_v = float(np.dot(r_v, z_v))
            alphas, betas = [], []
            for _ in range(45):
                Ap_v = prob.A @ p_v
                pAp_v = float(np.dot(p_v, Ap_v))
                if pAp_v <= 1e-30:
                    break
                al = rz_v / pAp_v
                alphas.append(al)
                r_v = r_v - al * Ap_v
                z_v = prec.matvec(r_v)
                rz_new = float(np.dot(r_v, z_v))
                if rz_new <= 1e-30:
                    break
                be = rz_new / rz_v
                betas.append(be)
                p_v = z_v + be * p_v
                rz_v = rz_new
            m_t = len(alphas)
            diag_t = np.zeros(m_t, dtype=np.float64)
            diag_t[0] = 1.0 / alphas[0]
            for j in range(1, m_t):
                diag_t[j] = 1.0 / alphas[j] + betas[j - 1] / alphas[j - 1]
            off_t = np.array([-np.sqrt(betas[j]) / alphas[j] for j in range(m_t - 1)], dtype=np.float64)
            eigs_t = la.eigh_tridiagonal(diag_t, off_t, eigvals_only=True)
            lam_min, lam_max = float(eigs_t[0]), float(eigs_t[-1])

        t1_data.append({
            "N": N_g,
            "num_subdomains": n_sub_1d * n_sub_1d,
            "gamma": float(gamma),
            "coarse_dim": int(prec.nc),
            "lambda_min_observed": round(lam_min, 4),
            "lambda_max_observed": round(lam_max, 4),
            "condition_number": round(lam_max / max(lam_min, 1e-12), 2),
            "mu_theoretical_bound": round(mu_theory, 4),
            "upper_bound": float(kc),
            "bound_satisfied": bool(lam_min >= mu_theory - 1e-8),
            "upper_bound_satisfied": bool(lam_max <= kc + 1e-6),
        })
    results["T1_spectrum_bounds"] = t1_data

    # 3. Independent Theorem 4.1 Validation: 200 distinct random PDEs vs full-space GEVP
    rng = np.random.default_rng(20260)
    mesh_ind = Mesh2D(20, 20)
    part_ind = OverlappingPartition2D(mesh_ind, num_coarse_x=3, num_coarse_y=3, overlap=2)
    n_ind_trials = 200
    ind_cert_matches = 0
    ind_deficit_matches = 0
    oracle_matches = 0

    for t in range(n_ind_trials):
        gamma_t = float(10.0 ** rng.uniform(2.0, 6.0))
        a_t = generate_lognormal_grf(mesh_ind, sigma=1.5, correlation_length=0.2, seed=5000 + t)
        a_t = np.clip(a_t / max(float(np.min(a_t)), 1e-12), 1.0, gamma_t)
        row_c = int(rng.integers(3, 17))
        a_t[row_c : row_c + 2, :] = gamma_t
        prob_t = PDEProblem(mesh_ind, a_t)
        sub_idx = int(t % part_ind.num_subdomains)
        op = NeumannGenEOOperator(prob_t.A, part_ind, sub_idx)

        evals_full, W_full_plus, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
        r_true = int(np.sum(evals_full > tau))

        cert = BorderedInertiaCertificate(op)
        r_oracle = cert.get_rank_oracle_dimension(tau)
        if r_oracle == r_true:
            oracle_matches += 1

        drop = int(rng.integers(0, min(4, max(1, r_true + 1))))
        keep_idx = list(range(drop, r_true))
        if rng.random() < 0.3 and r_true < W_full_plus.shape[1]:
            keep_idx.append(r_true)
        W_cand = W_full_plus[:, keep_idx] if keep_idx else np.zeros((op.ni, 0), dtype=np.float64)

        true_missing = drop
        true_pass = (drop == 0)
        res = cert.certify_subspace(W_cand, tau=tau, two_sided=False, weyl_check=True)
        if res.is_certified == true_pass:
            ind_cert_matches += 1
        if res.num_missing_modes == true_missing:
            ind_deficit_matches += 1

    results["T2_certificate_validation"] = {
        "n_independent_trials": n_ind_trials,
        "cert_matches": ind_cert_matches,
        "cert_accuracy_pct": round(100.0 * ind_cert_matches / n_ind_trials, 2),
        "deficit_matches": ind_deficit_matches,
        "deficit_accuracy_pct": round(100.0 * ind_deficit_matches / n_ind_trials, 2),
        "rank_oracle_matches": oracle_matches,
        "rank_oracle_accuracy_pct": round(100.0 * oracle_matches / n_ind_trials, 2),
    }
    return results


# =========================================================================
# E2: Equal-Quality Multi-Seed Baselines + Stage-by-Stage Profile
# =========================================================================

def run_experiment_e2() -> Dict[str, Any]:
    print("[E2] Running equal-quality multi-seed baselines (P1, P2, P3, fair Schwarz B6) + stage profile...")
    results: Dict[str, Any] = {}
    N = 48
    n_seeds = 5
    mesh = Mesh2D(N, N)
    part = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=2)
    tau = 1.30

    problem_configs = [
        ("P1_Channels_1e4", lambda s: generate_cross_boundary_channels(mesh, contrast=1e4)),
        ("P1_Channels_1e6", lambda s: generate_cross_boundary_channels(mesh, contrast=1e6)),
        ("P2_Inclusions_1e5", lambda s: generate_high_contrast_inclusions(mesh, contrast=1e5)),
        ("P3_LogNormal_GRF", lambda s: generate_lognormal_grf(mesh, sigma=2.0, correlation_length=0.15, seed=100 + s)),
    ]

    stage_profile_p1: Dict[str, float] = {}

    for prob_name, coeff_fn in problem_configs:
        method_records: Dict[str, List[Dict[str, Any]]] = {
            "PyAMG-SA (Default)": [],
            "PyAMG-SA (Tuned)": [],
            "PyAMG-RS": [],
            "GenEO-Sparse (B1)": [],
            "GenEO-Dense (B2)": [],
            "Krylov-Recycling (B6)": [],
            "CR-Adapt (Cold)": [],
            "CR-Adapt (Cached)": [],
            "CR-Adapt (Cached+BP1)": [],
        }

        for seed in range(n_seeds):
            rng = np.random.default_rng(42 + seed)
            a_base = coeff_fn(seed)
            prob = PDEProblem(mesh, a_base)
            f = rng.standard_normal(prob.A.shape[0])
            f /= np.linalg.norm(f)

            res_sa, _ = solve_pyamg_sa(prob.A, f, tol=1e-8, max_iter=300, tuned=False)
            res_sat, _ = solve_pyamg_sa(prob.A, f, tol=1e-8, max_iter=300, tuned=True)
            res_rs, _ = solve_pyamg_rs(prob.A, f, tol=1e-8, max_iter=300)
            res_b1, _ = solve_geneo_standard(prob.A, part, f, tau=tau, mode="sparse")
            res_b2, _ = solve_geneo_standard(prob.A, part, f, tau=tau, mode="dense")

            a_prev = a_base * np.exp(0.05 * rng.standard_normal(a_base.shape))
            prob_prev = PDEProblem(mesh, a_prev)
            cached_modes_prev: Dict[int, np.ndarray] = {}
            for i in range(part.num_subdomains):
                op_p = NeumannGenEOOperator(prob_prev.A, part, i)
                _, _, W_f = op_p.solve_geneo_spectrum(tau_threshold=tau)
                cached_modes_prev[i] = W_f

            # Fair B6: recycle Krylov Ritz vectors from actually solving prob_prev with 1-level Schwarz!
            _, U_rec_prev = solve_krylov_recycling(
                prob_prev.A, f, recycled_subspace=None, num_recycle_vectors=16,
                tol=1e-8, max_iter=300, partition=part,
            )
            res_b6, _ = solve_krylov_recycling(
                prob.A, f, recycled_subspace=U_rec_prev, num_recycle_vectors=16,
                tol=1e-8, max_iter=300, partition=part,
            )

            res_cr_cold = _solve_cr_adapt(prob.A, part, f, tau=tau, candidate_modes=None)
            res_cr_cached = _solve_cr_adapt(prob.A, part, f, tau=tau, candidate_modes=cached_modes_prev, pre_smooth_steps=0)
            res_cr_bp1 = _solve_cr_adapt(prob.A, part, f, tau=tau, candidate_modes=cached_modes_prev, pre_smooth_steps=1)

            if prob_name == "P1_Channels_1e6" and seed == 0:
                stage_profile_p1 = {
                    "cached_raw": res_cr_cached["stages_ms"],
                    "cached_bp1": res_cr_bp1["stages_ms"],
                    "cold": res_cr_cold["stages_ms"],
                }

            for m_name, res_obj in [
                ("PyAMG-SA (Default)", res_sa),
                ("PyAMG-SA (Tuned)", res_sat),
                ("PyAMG-RS", res_rs),
                ("GenEO-Sparse (B1)", res_b1),
                ("GenEO-Dense (B2)", res_b2),
                ("Krylov-Recycling (B6)", res_b6),
            ]:
                method_records[m_name].append({
                    "setup_time_ms": res_obj.setup_time_ms,
                    "solve_time_ms": res_obj.solve_time_ms,
                    "total_time_ms": res_obj.setup_time_ms + res_obj.solve_time_ms,
                    "iterations": res_obj.num_iterations,
                    "converged": res_obj.converged,
                    "coarse_dim": res_obj.coarse_dimension,
                })

            for m_name, d_obj in [
                ("CR-Adapt (Cold)", res_cr_cold),
                ("CR-Adapt (Cached)", res_cr_cached),
                ("CR-Adapt (Cached+BP1)", res_cr_bp1),
            ]:
                method_records[m_name].append({
                    "setup_time_ms": d_obj["setup_time_ms"],
                    "solve_time_ms": d_obj["solve_time_ms"],
                    "total_time_ms": d_obj["total_time_ms"],
                    "iterations": d_obj["iterations"],
                    "converged": d_obj["converged"],
                    "coarse_dim": d_obj["coarse_dim"],
                })

        summary_list = []
        for m_name, recs in method_records.items():
            s_mean = round(float(np.mean([r["setup_time_ms"] for r in recs])), 2)
            v_mean = round(float(np.mean([r["solve_time_ms"] for r in recs])), 2)
            summary_list.append({
                "method": m_name,
                "setup_time_ms": s_mean,
                "solve_time_ms": v_mean,
                "total_time_ms": round(s_mean + v_mean, 2),
                "total_time_std_ms": round(float(np.std([r["total_time_ms"] for r in recs])), 2),
                "iterations": round(float(np.mean([r["iterations"] for r in recs])), 1),
                "iterations_std": round(float(np.std([r["iterations"] for r in recs])), 2),
                "coarse_dim": int(round(float(np.mean([r["coarse_dim"] for r in recs])))),
                "converged_pct": round(100.0 * sum(1 for r in recs if r["converged"]) / len(recs), 1),
            })
        results[prob_name] = summary_list

    results["E2_stage_profile_P1_1e6"] = stage_profile_p1
    return results


# =========================================================================
# E3: Candidate Source Ablation + Real theta_max + Exact Bordered Power
# =========================================================================

def run_experiment_e3() -> Dict[str, Any]:
    print("[E3] Running candidate ablation with exact bordered 1-step power & real theta_max...")
    N = 48
    mesh = Mesh2D(N, N)
    part = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=2)
    tau = 1.30
    rng = np.random.default_rng(123)

    a_base = generate_cross_boundary_channels(mesh, contrast=1e6)
    a_pert = np.clip(a_base * np.exp(0.10 * rng.standard_normal(a_base.shape)), 1.0, 1e6)
    prob_base = PDEProblem(mesh, a_base)
    prob_pert = PDEProblem(mesh, a_pert)
    f = np.ones(prob_pert.A.shape[0], dtype=np.float64)

    r_star_total = _compute_exact_r_star_total(prob_pert.A, part, tau)

    cached_modes: Dict[int, np.ndarray] = {}
    exact_pert_modes: Dict[int, np.ndarray] = {}
    for i in range(part.num_subdomains):
        op_b = NeumannGenEOOperator(prob_base.A, part, i)
        _, _, cached_modes[i] = op_b.solve_geneo_spectrum(tau_threshold=tau)
        op_p = NeumannGenEOOperator(prob_pert.A, part, i)
        _, exact_pert_modes[i], _ = op_p.solve_geneo_spectrum(tau_threshold=tau)

    ablation_records = []
    real_theta_summary: Dict[str, Dict[str, float]] = {}

    for src_name in ["none", "low_freq", "cached", "cached_bp1"]:
        angles = []
        for i in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob_pert.A, part, i)
            W_star = exact_pert_modes[i]
            if W_star.shape[1] == 0:
                continue
            if src_name == "none":
                W_c = np.zeros((op.ni, 0))
            elif src_name == "low_freq":
                xc = np.linspace(0.0, 1.0, op.ni)
                W_c = np.column_stack([np.sin(np.pi * xc), np.cos(np.pi * xc)])
            elif src_name == "cached":
                W_raw = cached_modes[i]
                W_c = W_raw[:, op.n0:] if W_raw.shape[1] > op.n0 else np.zeros((op.ni, 0))
            else:
                W_raw = cached_modes[i]
                W_in = W_raw[:, op.n0:] if W_raw.shape[1] > op.n0 else np.zeros((op.ni, 0))
                W_c = bordered_block_power_step(op, W_in, s_steps=1, rayleigh_ritz=True)
            angles.append(compute_subspace_principal_angle(op, W_c, W_star))

        real_theta_summary[src_name] = {
            "theta_max_mean_rad": round(float(np.mean(angles)), 4) if angles else 0.0,
            "theta_max_median_rad": round(float(np.median(angles)), 4) if angles else 0.0,
            "theta_max_worst_rad": round(float(np.max(angles)), 4) if angles else 0.0,
        }

        for certified in [False, True]:
            t_setup0 = time.perf_counter()
            coarse_cols = []
            pass_cnt = 0
            for i in range(part.num_subdomains):
                op = NeumannGenEOOperator(prob_pert.A, part, i)
                if op.ni == 0:
                    continue
                if src_name == "none":
                    W_init = np.zeros((op.ni, 0))
                elif src_name == "low_freq":
                    xc = np.linspace(0.0, 1.0, op.ni)
                    W_init = np.column_stack([np.sin(np.pi * xc), np.cos(np.pi * xc)])
                else:
                    W_raw = cached_modes[i]
                    W_init = W_raw[:, op.n0:] if W_raw.shape[1] > op.n0 else np.zeros((op.ni, 0))

                pre_s = 1 if src_name == "cached_bp1" else 0
                if certified:
                    rep = TargetedCoarseRepairer(op, tau=tau, pre_smooth_steps=pre_s, two_sided=False, weyl_check=True)
                    _, W_full, hist = rep.repair_candidate_subspace(W_init)
                    if hist.repair_steps == 0 and hist.is_certified:
                        pass_cnt += 1
                else:
                    W_curr = bordered_block_power_step(op, W_init, s_steps=pre_s, rayleigh_ritz=True) if pre_s > 0 else W_init
                    W_full = (
                        np.column_stack([op.K_ker, W_curr])
                        if (op.n0 > 0 and W_curr.shape[1] > 0)
                        else (op.K_ker if op.n0 > 0 else W_curr)
                    )
                if W_full.shape[1] > 0:
                    coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))

            prec = BalancedAdditiveSchwarzPreconditioner(prob_pert.A, part, coarse_cols, tau_max=tau)
            setup_ms = (time.perf_counter() - t_setup0) * 1000.0
            t_solve0 = time.perf_counter()
            x0 = prec.initial_guess(f)
            # tol=1e-7 stays safely above the ~1e-8 float64 Euclidean residual floor at gamma=1e6
            # while applying an identical stopping criterion to certified and uncertified runs.
            _, _, iters, diag = pcg(
                prob_pert.A, f, M=prec, u0=x0, tol=1e-7, max_iter=300,
                lambda_min_bound=prec.mu_theory, return_diagnostics=True,
                stop_criterion="relative_residual",
            )
            solve_ms = (time.perf_counter() - t_solve0) * 1000.0

            ablation_records.append({
                "source": src_name,
                "certified": certified,
                "theta_max_mean_rad": real_theta_summary[src_name]["theta_max_mean_rad"],
                "setup_time_ms": round(setup_ms, 2),
                "solve_time_ms": round(solve_ms, 2),
                "total_time_ms": round(setup_ms + solve_ms, 2),
                "iterations": int(iters),
                "converged": bool(diag["converged"]),
                "pass_rate_pct": round(100.0 * pass_cnt / part.num_subdomains, 1) if certified else 0.0,
                "coarse_dim": int(prec.nc),
                "r_star_total": r_star_total,
                "rank_inflation": round(prec.nc / max(1, r_star_total), 2),
            })

    return {
        "ablation_study": ablation_records,
        "r_star_total": r_star_total,
        "E3_real_theta_summary": real_theta_summary,
    }


# =========================================================================
# E4: Multi-Seed Perturbation Sweep + Converged N=128 (M=64) + 10-Step Sequence
# =========================================================================

def run_experiment_e4() -> Dict[str, Any]:
    print("[E4] Running multi-seed eta sweep (N=48, 10 seeds) + Converged N=128 (M=64) & 10-step sequence...")
    N = 48
    mesh = Mesh2D(N, N)
    part = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=2)
    tau = 1.30
    n_seeds = 10

    a_base = generate_cross_boundary_channels(mesh, contrast=1e6)
    prob_base = PDEProblem(mesh, a_base)
    f = np.ones(prob_base.A.shape[0], dtype=np.float64)

    base_modes: Dict[int, np.ndarray] = {}
    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(prob_base.A, part, i)
        _, _, base_modes[i] = op.solve_geneo_spectrum(tau_threshold=tau)

    # Fair B6 base recycled subspace from solving prob_base with 1-level Schwarz (tol=1e-7 across E4 N=48)
    tol_e4 = 1e-7
    _, U_rec_base = solve_krylov_recycling(
        prob_base.A, f, recycled_subspace=None, num_recycle_vectors=16,
        tol=tol_e4, max_iter=300, partition=part,
    )

    etas = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    phase_data = []

    for eta in etas:
        pr_raw, pr_bp1 = [], []
        cr_times, cr_bp1_times, cr_iters, cr_bp1_fails = [], [], [], 0
        b3_times, b3_fails = [], 0
        b4_times, b4_rebuilds = [], 0
        b6_times, b6_fails = [], 0
        nc_ratios, all_deficits = [], []

        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + int(eta * 1000) + seed)
            if eta == 0.0:
                a_curr = a_base.copy()
            else:
                noise = np.exp(eta * 2.5 * rng.standard_normal(a_base.shape))
                a_curr = np.clip(a_base * noise, 1.0, 1e6)
                n_defects = int(np.floor(eta * 10.0))
                for _ in range(n_defects):
                    cx = int(rng.integers(4, N - 4))
                    cy = int(rng.integers(4, N - 4))
                    a_curr[cx - 2 : cx + 2, cy - 2 : cy + 2] = 1e6

            prob_curr = PDEProblem(mesh, a_curr)
            r_star_curr = _compute_exact_r_star_total(prob_curr.A, part, tau)

            res_cr = _solve_cr_adapt(prob_curr.A, part, f, tau=tau, tol=tol_e4, candidate_modes=base_modes, pre_smooth_steps=0)
            res_bp1 = _solve_cr_adapt(prob_curr.A, part, f, tau=tau, tol=tol_e4, candidate_modes=base_modes, pre_smooth_steps=1)

            pr_raw.append(res_cr["pass_rate_pct"])
            pr_bp1.append(res_bp1["pass_rate_pct"])
            cr_times.append(res_cr["total_time_ms"])
            cr_bp1_times.append(res_bp1["total_time_ms"])
            cr_iters.append(res_bp1["iterations"])
            if not res_bp1["converged"]:
                cr_bp1_fails += 1
            nc_ratios.append(res_bp1["coarse_dim"] / max(1, r_star_curr))
            all_deficits.extend(res_cr["deficits_per_subdomain"])

            res_b3, _ = solve_geneo_warm_block_power(prob_curr.A, part, f, base_modes, tau=tau, tol=tol_e4, max_iter=300)
            b3_times.append(res_b3.total_time_ms)
            if not res_b3.converged:
                b3_fails += 1

            res_b4, _ = solve_geneo_cache_post_detection(
                prob_curr.A, part, f, base_modes, stagnation_iter_threshold=35, tau=tau, tol=tol_e4, max_iter=300
            )
            b4_times.append(res_b4.total_time_ms)
            if res_b4.num_recomputed_subdomains > 0:
                b4_rebuilds += 1

            res_b6, _ = solve_krylov_recycling(
                prob_curr.A, f, recycled_subspace=U_rec_base, num_recycle_vectors=16,
                tol=tol_e4, max_iter=300, partition=part,
            )
            b6_times.append(res_b6.total_time_ms)
            if not res_b6.converged:
                b6_fails += 1

        phase_data.append({
            "eta": float(eta),
            "n_seeds": n_seeds,
            "pass_rate_raw_pct": round(float(np.mean(pr_raw)), 1),
            "pass_rate_raw_std_pct": round(float(np.std(pr_raw)), 1),
            "pass_rate_bp1_pct": round(float(np.mean(pr_bp1)), 1),
            "pass_rate_bp1_std_pct": round(float(np.std(pr_bp1)), 1),
            "mean_deficits_per_subdomain": round(float(np.mean(all_deficits)), 2),
            "rank_inflation_bp1": round(float(np.mean(nc_ratios)), 2),
            "cr_raw_mean_ms": round(float(np.mean(cr_times)), 1),
            "cr_bp1_mean_ms": round(float(np.mean(cr_bp1_times)), 1),
            "cr_bp1_max_ms": round(float(np.max(cr_bp1_times)), 1),
            "cr_bp1_mean_iters": round(float(np.mean(cr_iters)), 1),
            "cr_bp1_fail_pct": round(100.0 * cr_bp1_fails / n_seeds, 1),
            "b3_mean_ms": round(float(np.mean(b3_times)), 1),
            "b3_fail_pct": round(100.0 * b3_fails / n_seeds, 1),
            "b4_mean_ms": round(float(np.mean(b4_times)), 1),
            "b4_max_ms": round(float(np.max(b4_times)), 1),
            "b4_rebuild_pct": round(100.0 * b4_rebuilds / n_seeds, 1),
            "b6_mean_ms": round(float(np.mean(b6_times)), 1),
            "b6_fail_pct": round(100.0 * b6_fails / n_seeds, 1),
        })

    # E4-Large: Converged N = 128 x 128, M = 64 (8x8), gamma = 10^6 (Gauss-Radau relative energy tol=1e-8!)
    mesh_L = Mesh2D(128, 128)
    part_L = OverlappingPartition2D(mesh_L, num_coarse_x=8, num_coarse_y=8, overlap=2)
    a_L0 = generate_cross_boundary_channels(mesh_L, contrast=1e6)
    prob_L0 = PDEProblem(mesh_L, a_L0)
    f_L = np.ones(prob_L0.A.shape[0], dtype=np.float64)

    base_modes_L: Dict[int, np.ndarray] = {}
    for i in range(part_L.num_subdomains):
        op_L = NeumannGenEOOperator(prob_L0.A, part_L, i)
        _, _, base_modes_L[i] = op_L.solve_geneo_spectrum(tau_threshold=tau)

    # Single-query large test with 3 new cross-subdomain channels (triggers B4 rebuild)
    rng_L = np.random.default_rng(777)
    a_L1 = np.clip(a_L0 * np.exp(0.05 * rng_L.standard_normal(a_L0.shape)), 1.0, 1e6)
    a_L1[24:28, 10:118] = 1e6
    a_L1[96:100, 10:118] = 1e6
    a_L1[10:118, 60:64] = 1e6
    prob_L1 = PDEProblem(mesh_L, a_L1)
    u_L1_exact = spla.spsolve(prob_L1.A.tocsc(), f_L)
    u_L1_anorm = float(np.sqrt(np.dot(u_L1_exact, prob_L1.A @ u_L1_exact)))

    res_L_b2, _ = solve_geneo_standard(
        prob_L1.A, part_L, f_L, tau=tau, tol=1e-8, max_iter=300,
        mode="dense", stop_criterion="relative_energy",
    )
    res_L_b4, _ = solve_geneo_cache_post_detection(
        prob_L1.A, part_L, f_L, base_modes_L, stagnation_iter_threshold=35,
        tau=tau, tol=1e-8, max_iter=300, stop_criterion="relative_energy",
    )
    res_L_cr = _solve_cr_adapt(
        prob_L1.A, part_L, f_L, tau=tau, tol=1e-8, max_iter=300,
        candidate_modes=base_modes_L, pre_smooth_steps=1,
        stop_criterion="relative_energy",
    )
    e_cr = u_L1_exact - res_L_cr["solution"]
    true_rel_a_cr = float(np.sqrt(max(0.0, float(np.dot(e_cr, prob_L1.A @ e_cr)))) / u_L1_anorm)

    e4_large = {
        "N": 128,
        "num_dofs": int(prob_L1.A.shape[0]),
        "num_subdomains": 64,
        "stop_criterion": "relative_energy (Gauss-Radau tol=1e-8)",
        "b2_dense_total_ms": round(res_L_b2.total_time_ms, 1),
        "b2_dense_iters": int(res_L_b2.num_iterations),
        "b2_converged": bool(res_L_b2.converged),
        "b2_final_residual": float(f"{res_L_b2.final_relative_residual:.2e}"),
        "b2_coarse_dim": int(res_L_b2.coarse_dimension),
        "b4_total_ms": round(res_L_b4.total_time_ms, 1),
        "b4_iters": int(res_L_b4.num_iterations),
        "b4_converged": bool(res_L_b4.converged),
        "b4_final_residual": float(f"{res_L_b4.final_relative_residual:.2e}"),
        "b4_rebuilt": bool(res_L_b4.num_recomputed_subdomains > 0),
        "cr_bp1_total_ms": res_L_cr["total_time_ms"],
        "cr_bp1_stages_ms": res_L_cr["stages_ms"],
        "cr_bp1_iters": res_L_cr["iterations"],
        "cr_bp1_converged": res_L_cr["converged"],
        "cr_bp1_final_residual": res_L_cr["final_residual"],
        "cr_bp1_final_rel_energy_bound": res_L_cr["final_rel_energy_bound"],
        "cr_bp1_true_rel_a_error": float(f"{true_rel_a_cr:.2e}"),
        "cr_bp1_pass_rate_pct": res_L_cr["pass_rate_pct"],
        "cr_bp1_coarse_dim": res_L_cr["coarse_dim"],
        "speedup_vs_b2": round(res_L_b2.total_time_ms / max(res_L_cr["total_time_ms"], 1e-6), 2),
        "speedup_vs_b4": round(res_L_b4.total_time_ms / max(res_L_cr["total_time_ms"], 1e-6), 2),
    }

    # E4-MultiQuery: 10-step parametric evolution sequence on N = 128, M = 64 (cumulative wall-clock!)
    print("[E4-Seq] Running 10-step multi-query sequence on N=128, M=64 (cumulative B2 vs B4 vs CR-Adapt)...")
    rng_seq = np.random.default_rng(2026)
    a_seq = a_L0.copy()
    modes_cr_seq = dict(base_modes_L)
    modes_b4_seq = dict(base_modes_L)
    seq_steps = []
    cum_b2 = cum_b4 = cum_cr = 0.0
    b4_rebuild_count = 0
    for step in range(1, 11):
        # Smooth evolution every step + localized new fracture channel on steps 3, 6, 9
        a_seq = np.clip(a_seq * np.exp(0.03 * rng_seq.standard_normal(a_seq.shape)), 1.0, 1e6)
        has_event = step in (3, 6, 9)
        if step == 3:
            a_seq[24:28, 12:116] = 1e6
        elif step == 6:
            a_seq[96:100, 12:116] = 1e6
        elif step == 9:
            a_seq[12:116, 62:66] = 1e6
        prob_s = PDEProblem(mesh_L, a_seq)

        r_b2_s, _ = solve_geneo_standard(
            prob_s.A, part_L, f_L, tau=tau, tol=1e-8, max_iter=300,
            mode="dense", stop_criterion="relative_energy",
        )
        r_cr_s = _solve_cr_adapt(
            prob_s.A, part_L, f_L, tau=tau, tol=1e-8, max_iter=300,
            candidate_modes=modes_cr_seq, pre_smooth_steps=1,
            stop_criterion="relative_energy",
        )
        modes_cr_seq = r_cr_s["updated_modes"]

        r_b4_s, modes_b4_seq = solve_geneo_cache_post_detection(
            prob_s.A, part_L, f_L, modes_b4_seq, stagnation_iter_threshold=35,
            tau=tau, tol=1e-8, max_iter=300, stop_criterion="relative_energy",
        )
        if r_b4_s.num_recomputed_subdomains > 0:
            b4_rebuild_count += 1

        cum_b2 += r_b2_s.total_time_ms
        cum_cr += r_cr_s["total_time_ms"]
        cum_b4 += r_b4_s.total_time_ms
        seq_steps.append({
            "step": step,
            "structural_event": has_event,
            "b2_ms": round(r_b2_s.total_time_ms, 1),
            "b2_iters": int(r_b2_s.num_iterations),
            "b2_converged": bool(r_b2_s.converged),
            "cr_ms": round(r_cr_s["total_time_ms"], 1),
            "cr_iters": int(r_cr_s["iterations"]),
            "cr_converged": bool(r_cr_s["converged"]),
            "cr_pass_rate_pct": r_cr_s["pass_rate_pct"],
            "b4_ms": round(r_b4_s.total_time_ms, 1),
            "b4_iters": int(r_b4_s.num_iterations),
            "b4_converged": bool(r_b4_s.converged),
            "b4_rebuilt": bool(r_b4_s.num_recomputed_subdomains > 0),
        })

    e4_seq = {
        "N": 128,
        "num_subdomains": 64,
        "num_steps": 10,
        "cum_b2_s": round(cum_b2 / 1000.0, 2),
        "cum_cr_s": round(cum_cr / 1000.0, 2),
        "cum_b4_s": round(cum_b4 / 1000.0, 2),
        "b4_rebuilds": b4_rebuild_count,
        "speedup_cr_vs_b2": round(cum_b2 / max(cum_cr, 1e-6), 2),
        "speedup_cr_vs_b4": round(cum_b4 / max(cum_cr, 1e-6), 2),
        "mean_cr_pass_rate_pct": round(float(np.mean([s["cr_pass_rate_pct"] for s in seq_steps])), 1),
        "all_converged": bool(all(s["b2_converged"] and s["cr_converged"] and s["b4_converged"] for s in seq_steps)),
        "steps": seq_steps,
    }

    return {
        "eta_phase_diagram": phase_data,
        "E4_large_128_M64": e4_large,
        "E4_multiquery_10step": e4_seq,
    }


# =========================================================================
# E5: Dense LDL^T vs Sparse PARDISO Haynsworth vs ARPACK vs Warm-Start LOBPCG
#     in BOTH 2D (n_i = 64 .. 10,000) and 3D (n_i = 64 .. 10,648)
# =========================================================================

def _bench_local_e5_point(
    A_sp: sp.csc_matrix,
    B_sp: sp.csc_matrix,
    tau: float,
    rng: np.random.Generator,
    run_dense: bool,
    n_rep: int,
    dim_label: str,
    K_ker: np.ndarray | None = None,
) -> Dict[str, Any]:
    """
    Benchmarks all 5 local methods on a single subdomain (A_sp, B_sp) with equal rank r_c = k = 6,
    full matrix/constraint assembly included in certification timings, and genuine 5% A-norm warm-start LOBPCG.
    Supports both Dirichlet (n0 = 0) and floating Neumann (n0 >= 1, K_ker != None) subdomains.
    """
    import warnings
    from src.certify import count_negative_eigenvalues_ldl
    from src.sparse_inertia import PardisoSymmetricIndefinite

    ni = A_sp.shape[0]
    k_modes = 6
    n0 = 0 if K_ker is None else int(K_ker.shape[1])
    W_trial = rng.standard_normal((ni, k_modes))
    if n0 > 0:
        BK_ker = np.asarray(B_sp @ K_ker, dtype=np.float64)
        G_ker = 0.5 * (K_ker.T @ BK_ker + (K_ker.T @ BK_ker).T)
        W_trial = W_trial - K_ker @ la.solve(G_ker, BK_ker.T @ W_trial, assume_a="pos")

    # 1. Dense LDL^T (including build_K + power-of-2 equilibration) and Dense eigh
    ldl_ms: float | None = None
    eigh_ms: float | None = None
    if run_dense:
        A_d = A_sp.toarray()
        B_d = B_sp.toarray()
        r_prime = n0 + k_modes

        t0 = time.perf_counter()
        for _ in range(n_rep):
            H_d = 0.5 * ((tau * A_d - B_d) + (tau * A_d - B_d).T)
            C_d = np.column_stack([BK_ker, A_d @ W_trial]) if n0 > 0 else (A_d @ W_trial)
            K_d = np.block([[H_d, C_d], [C_d.T, np.zeros((r_prime, r_prime), dtype=np.float64)]])
            row_sc = np.maximum(np.max(np.abs(K_d), axis=1), 1e-15)
            inv_sq = np.ldexp(1.0, np.rint(-0.5 * np.log2(row_sc)).astype(np.int32))
            K_d = np.asfortranarray((inv_sq[:, None] * K_d) * inv_sq[None, :])
            _ = count_negative_eigenvalues_ldl(K_d, return_diagnostics=True, return_growth=True)
        ldl_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        n_rep_eigh = min(n_rep, 2 if ni <= 400 else 1)
        t0 = time.perf_counter()
        for _ in range(n_rep_eigh):
            if n0 > 0:
                _, _, vh = la.svd(BK_ker.T)
                Z0 = vh[n0:].T
                _ = la.eigh(0.5 * (Z0.T @ B_d @ Z0 + (Z0.T @ B_d @ Z0).T),
                            0.5 * (Z0.T @ A_d @ Z0 + (Z0.T @ A_d @ Z0).T))
            else:
                _ = la.eigh(B_d, A_d)
        eigh_ms = (time.perf_counter() - t0) * 1000.0 / n_rep_eigh

    # 2. Sparse PARDISO Haynsworth LDL^T (Theorem 4.3, including H_sp & C_dense assembly!)
    t0 = time.perf_counter()
    res_h = None
    for _ in range(n_rep):
        H_sp = (tau * A_sp - B_sp).tocsr()
        AW_t = np.asarray(A_sp @ W_trial, dtype=np.float64)
        C_dense = np.column_stack([B_sp @ K_ker, AW_t]) if n0 > 0 else AW_t
        res_h = count_negative_eigenvalues_sparse_haynsworth(H_sp, C_dense, diagonal_scaling=True)
    sparse_hayn_ms = (time.perf_counter() - t0) * 1000.0 / n_rep
    assert res_h is not None

    # 3. Sparse Shift-Invert ARPACK (equal rank k=6, MKL PARDISO SPD for n0=0 or bordered indefinite for n0>0)
    use_p = is_pardiso_available()
    t0 = time.perf_counter()
    evecs_ref = None
    for _ in range(n_rep):
        if n0 > 0:
            C_k = sp.csc_matrix(B_sp @ K_ker)
            Z_0 = sp.csc_matrix((n0, n0), dtype=np.float64)
            M_bord = sp.bmat([[A_sp, C_k], [C_k.T, Z_0]], format="csc")
            if use_p:
                with PardisoSymmetricIndefinite(M_bord) as p_ind:
                    def _opinv_f(x: np.ndarray) -> np.ndarray:
                        return p_ind.solve(np.concatenate([x, np.zeros(n0, dtype=np.float64)]))[:ni]
                    op_inv = spla.LinearOperator((ni, ni), matvec=_opinv_f, dtype=np.float64)
                    _, evecs_ref = spla.eigsh(A_sp, k=k_modes, M=B_sp, sigma=0.0, which="LM", OPinv=op_inv)
            else:
                lu_b = spla.splu(M_bord)
                def _opinv_f(x: np.ndarray) -> np.ndarray:
                    return lu_b.solve(np.concatenate([x, np.zeros(n0, dtype=np.float64)]))[:ni]
                op_inv = spla.LinearOperator((ni, ni), matvec=_opinv_f, dtype=np.float64)
                _, evecs_ref = spla.eigsh(A_sp, k=k_modes, M=B_sp, sigma=0.0, which="LM", OPinv=op_inv)
        else:
            if use_p:
                with PardisoSPD(A_sp) as p_spd:
                    op_inv = spla.LinearOperator((ni, ni), matvec=p_spd.solve, dtype=np.float64)
                    _, evecs_ref = spla.eigsh(A_sp, k=k_modes, M=B_sp, sigma=0.0, which="LM", OPinv=op_inv)
            else:
                lu_A = spla.splu(A_sp)
                op_inv = spla.LinearOperator((ni, ni), matvec=lu_A.solve, dtype=np.float64)
                _, evecs_ref = spla.eigsh(A_sp, k=k_modes, M=B_sp, sigma=0.0, which="LM", OPinv=op_inv)
    sparse_si_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    # 4. Real Warm-Start LOBPCG (equal rank k=6, genuine 5% A-norm perturbation -> theta_A ~ 0.05 rad!)
    assert evecs_ref is not None
    V_ref = evecs_ref[:, :k_modes].copy()
    if n0 > 0:
        V_ref = V_ref - K_ker @ la.solve(G_ker, BK_ker.T @ V_ref, assume_a="pos")
    v_anorms = np.sqrt(np.maximum(np.sum(V_ref * (A_sp @ V_ref), axis=0), 1e-30))
    V_ref = V_ref / v_anorms[None, :]

    Z_noise = rng.standard_normal((ni, k_modes))
    if n0 > 0:
        Z_noise = Z_noise - K_ker @ la.solve(G_ker, BK_ker.T @ Z_noise, assume_a="pos")
    z_anorms = np.sqrt(np.maximum(np.sum(Z_noise * (A_sp @ Z_noise), axis=0), 1e-30))
    Z_noise = Z_noise / z_anorms[None, :]

    X_warm = V_ref + 0.05 * Z_noise
    if n0 > 0:
        X_warm = X_warm - K_ker @ la.solve(G_ker, BK_ker.T @ X_warm, assume_a="pos")
    # Measure genuine sparse A-principal angle between X_warm and V_ref (no dense n_i x n_i!)
    def _sparse_a_angle(W1: np.ndarray, W2: np.ndarray) -> float:
        G1 = W1.T @ (A_sp @ W1)
        G1 = 0.5 * (G1 + G1.T)
        w1, v1 = la.eigh(G1)
        m1 = w1 > 1e-14 * max(1.0, float(np.max(w1)))
        Q1 = W1 @ (v1[:, m1] / np.sqrt(w1[m1])[None, :])
        G2 = W2.T @ (A_sp @ W2)
        G2 = 0.5 * (G2 + G2.T)
        w2, v2 = la.eigh(G2)
        m2 = w2 > 1e-14 * max(1.0, float(np.max(w2)))
        Q2 = W2 @ (v2[:, m2] / np.sqrt(w2[m2])[None, :])
        svals = la.svdvals(Q1.T @ (A_sp @ Q2))
        return float(np.arccos(np.clip(float(np.min(svals)), -1.0, 1.0)))

    init_angle_rad = _sparse_a_angle(X_warm, V_ref)
    X_warm, _ = la.qr(X_warm, mode="economic")

    t0 = time.perf_counter()
    for _ in range(n_rep):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if n0 > 0:
                C_k = sp.csc_matrix(B_sp @ K_ker)
                Z_0 = sp.csc_matrix((n0, n0), dtype=np.float64)
                M_bord = sp.bmat([[A_sp, C_k], [C_k.T, Z_0]], format="csc")
                if use_p:
                    with PardisoSymmetricIndefinite(M_bord) as p_ind:
                        def _prec_f(V: np.ndarray) -> np.ndarray:
                            V2 = V[:, None] if V.ndim == 1 else V
                            out = p_ind.solve(np.vstack([V2, np.zeros((n0, V2.shape[1]), dtype=np.float64)]))[:ni, :]
                            return out[:, 0] if V.ndim == 1 else out
                        M_op = spla.LinearOperator((ni, ni), matvec=_prec_f, matmat=_prec_f, dtype=np.float64)
                        _ = spla.lobpcg(A_sp, X_warm.copy(), B=B_sp, M=M_op, Y=K_ker, tol=1e-3, maxiter=20, largest=False)
                else:
                    lu_b = spla.splu(M_bord)
                    def _prec_f(V: np.ndarray) -> np.ndarray:
                        V2 = V[:, None] if V.ndim == 1 else V
                        out = lu_b.solve(np.vstack([V2, np.zeros((n0, V2.shape[1]), dtype=np.float64)]))[:ni, :]
                        return out[:, 0] if V.ndim == 1 else out
                    M_op = spla.LinearOperator((ni, ni), matvec=_prec_f, matmat=_prec_f, dtype=np.float64)
                    _ = spla.lobpcg(A_sp, X_warm.copy(), B=B_sp, M=M_op, Y=K_ker, tol=1e-3, maxiter=20, largest=False)
            else:
                if use_p:
                    with PardisoSPD(A_sp) as p_spd:
                        M_op = spla.LinearOperator(
                            (ni, ni), matvec=p_spd.solve, matmat=p_spd.solve, dtype=np.float64
                        )
                        _ = spla.lobpcg(A_sp, X_warm.copy(), B=B_sp, M=M_op, tol=1e-3, maxiter=20, largest=False)
                else:
                    lu_A = spla.splu(A_sp)
                    M_op = spla.LinearOperator(
                        (ni, ni), matvec=lu_A.solve, matmat=lu_A.solve, dtype=np.float64
                    )
                    _ = spla.lobpcg(A_sp, X_warm.copy(), B=B_sp, M=M_op, tol=1e-3, maxiter=20, largest=False)
    lobpcg_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

    best_cert_ms = min(ldl_ms, sparse_hayn_ms) if ldl_ms is not None else sparse_hayn_ms
    return {
        "dim": dim_label,
        "subdomain_size_ni": int(ni),
        "n0": int(n0),
        "rank_k": int(k_modes),
        "n_rep": int(n_rep),
        "warm_lobpcg_init_angle_rad": round(float(init_angle_rad), 4),
        "dense_ldl_ms": round(ldl_ms, 2) if ldl_ms is not None else None,
        "dense_eigh_ms": round(eigh_ms, 2) if eigh_ms is not None else None,
        "sparse_pardiso_haynsworth_ms": round(sparse_hayn_ms, 2),
        "sparse_shift_invert_ms": round(sparse_si_ms, 2),
        "warm_lobpcg_ms": round(lobpcg_ms, 2),
        "speedup_ldl_vs_eigh": round(eigh_ms / max(ldl_ms, 1e-6), 2) if (eigh_ms is not None and ldl_ms is not None) else None,
        "speedup_ldl_vs_sparse_si": round(sparse_si_ms / max(ldl_ms, 1e-6), 2) if ldl_ms is not None else None,
        "speedup_haynsworth_vs_sparse_si": round(sparse_si_ms / max(sparse_hayn_ms, 1e-6), 2),
        "speedup_haynsworth_vs_lobpcg": round(lobpcg_ms / max(sparse_hayn_ms, 1e-6), 2),
        "speedup_best_cert_vs_sparse_si": round(sparse_si_ms / max(best_cert_ms, 1e-6), 2),
        "nnz_factors": int(res_h.nnz_factors),
    }


def run_experiment_e5() -> Dict[str, Any]:
    print("[E5] Running 2D (n_i=64..10,000) & 3D (n_i=64..10,648) Sparse PARDISO Haynsworth vs ARPACK vs Warm-LOBPCG (+ floating n0=1)...")
    tau = 1.30
    rng = np.random.default_rng(77)

    # 2D subdomains: 8^2=64 up to 100^2=10,000
    scaling_2d = []
    A_2d_max = B_2d_max = None
    for side in [8, 12, 16, 20, 25, 32, 40, 60, 80, 100]:
        mesh_loc = Mesh2D(side + 1, side + 1)
        a_loc = generate_cross_boundary_channels(mesh_loc, contrast=1e5)
        prob_loc = PDEProblem(mesh_loc, a_loc)
        A_sp = prob_loc.A.tocsc()
        ni = A_sp.shape[0]

        d_pou = np.ones(ni, dtype=np.float64)
        idx_2d = np.arange(ni).reshape(side, side)
        d_pou[idx_2d[0, :]] = 0.5
        d_pou[idx_2d[-1, :]] = 0.5
        d_pou[idx_2d[:, 0]] = 0.5
        d_pou[idx_2d[:, -1]] = 0.5
        D_sp = sp.diags(d_pou, format="csc")
        B_sp = (D_sp @ A_sp @ D_sp).tocsc()

        n_rep = 4 if ni <= 400 else (2 if ni <= 4000 else 1)
        rec = _bench_local_e5_point(
            A_sp, B_sp, tau=tau, rng=rng, run_dense=(ni <= 1600), n_rep=n_rep, dim_label="2D"
        )
        scaling_2d.append(rec)
        if side == 100:
            A_2d_max, B_2d_max = A_sp, B_sp

    # 3D subdomains: 4^3=64 up to 22^3=10,648
    scaling_3d = []
    A_3d_max = B_3d_max = None
    for side in [4, 6, 8, 10, 12, 16, 20, 22]:
        mesh3 = Mesh3D(side, side, side)
        a3 = generate_3d_channels_and_inclusions(mesh3, contrast=1e5, seed=77)
        A_sp = assemble_3d_diffusion(mesh3, a3).tocsc()
        ni = A_sp.shape[0]

        d_pou = np.ones(ni, dtype=np.float64)
        idx_3d = np.arange(ni).reshape(side, side, side)
        d_pou[idx_3d[0, :, :]] = 0.5
        d_pou[idx_3d[-1, :, :]] = 0.5
        d_pou[idx_3d[:, 0, :]] = 0.5
        d_pou[idx_3d[:, -1, :]] = 0.5
        d_pou[idx_3d[:, :, 0]] = 0.5
        d_pou[idx_3d[:, :, -1]] = 0.5
        D_sp = sp.diags(d_pou, format="csc")
        B_sp = (D_sp @ A_sp @ D_sp).tocsc()

        n_rep = 3 if ni <= 1000 else (2 if ni <= 4096 else 1)
        rec = _bench_local_e5_point(
            A_sp, B_sp, tau=1.50, rng=rng, run_dense=(ni <= 1000), n_rep=n_rep, dim_label="3D"
        )
        scaling_3d.append(rec)
        if side == 22:
            A_3d_max, B_3d_max = A_sp, B_sp

    # Floating Neumann subdomains (n0 = 1 constant kernel) at max 2D (10,000) & 3D (10,648) sizes
    floating_rows = []
    for dim_lbl, A_m, B_m, tau_m in [
        ("2D-float", A_2d_max, B_2d_max, tau),
        ("3D-float", A_3d_max, B_3d_max, 1.50),
    ]:
        assert A_m is not None and B_m is not None
        row_s = np.asarray(A_m.sum(axis=1)).ravel()
        A_neu = (A_m - sp.diags(row_s, format="csc")).tocsc()
        ni_m = A_neu.shape[0]
        K_const = np.full((ni_m, 1), 1.0 / np.sqrt(float(ni_m)), dtype=np.float64)
        floating_rows.append(
            _bench_local_e5_point(
                A_neu, B_m, tau=tau_m, rng=rng, run_dense=False, n_rep=1, dim_label=dim_lbl, K_ker=K_const
            )
        )

    # Real 5% lognormal physical-perturbation comparison on 2D n_i = 10,000 (k = 6)
    # Note: clipping perturbed coefficients to the fixed contrast window [1.0, 1e5]
    # keeps contrast gamma = 1e5 identical across queries (yielding theta_A ~ 0.067 rad).
    mesh_p = Mesh2D(101, 101)
    a_p0 = generate_cross_boundary_channels(mesh_p, contrast=1e5)
    rng_p = np.random.default_rng(2027)
    a_p1 = np.clip(a_p0 * np.exp(0.05 * rng_p.standard_normal(a_p0.shape)), 1.0, 1e5)
    A_p0 = PDEProblem(mesh_p, a_p0).A.tocsc()
    A_p1 = PDEProblem(mesh_p, a_p1).A.tocsc()
    ni_p = A_p0.shape[0]
    d_p = np.ones(ni_p, dtype=np.float64)
    idx_p = np.arange(ni_p).reshape(100, 100)
    d_p[idx_p[0, :]] = d_p[idx_p[-1, :]] = d_p[idx_p[:, 0]] = d_p[idx_p[:, -1]] = 0.5
    D_p = sp.diags(d_p, format="csc")
    B_p0 = (D_p @ A_p0 @ D_p).tocsc()
    B_p1 = (D_p @ A_p1 @ D_p).tocsc()
    use_p = is_pardiso_available()
    k_p = 6
    if use_p:
        with PardisoSPD(A_p0) as p0:
            _, V_p0 = spla.eigsh(A_p0, k=k_p, M=B_p0, sigma=0.0, which="LM",
                                 OPinv=spla.LinearOperator((ni_p, ni_p), matvec=p0.solve, dtype=np.float64))
        with PardisoSPD(A_p1) as p1:
            _, V_p1 = spla.eigsh(A_p1, k=k_p, M=B_p1, sigma=0.0, which="LM",
                                 OPinv=spla.LinearOperator((ni_p, ni_p), matvec=p1.solve, dtype=np.float64))
    else:
        lu0 = spla.splu(A_p0)
        _, V_p0 = spla.eigsh(A_p0, k=k_p, M=B_p0, sigma=0.0, which="LM",
                             OPinv=spla.LinearOperator((ni_p, ni_p), matvec=lu0.solve, dtype=np.float64))
        lu1 = spla.splu(A_p1)
        _, V_p1 = spla.eigsh(A_p1, k=k_p, M=B_p1, sigma=0.0, which="LM",
                             OPinv=spla.LinearOperator((ni_p, ni_p), matvec=lu1.solve, dtype=np.float64))
    # Compute true A_p1-principal angle between cached V_p0 and target V_p1
    def _a_angle_p(W1: np.ndarray, W2: np.ndarray) -> float:
        G1 = 0.5 * (W1.T @ (A_p1 @ W1) + (W1.T @ (A_p1 @ W1)).T)
        w1, v1 = la.eigh(G1)
        Q1 = W1 @ (v1[:, w1 > 1e-14 * np.max(w1)] / np.sqrt(w1[w1 > 1e-14 * np.max(w1)])[None, :])
        G2 = 0.5 * (W2.T @ (A_p1 @ W2) + (W2.T @ (A_p1 @ W2)).T)
        w2, v2 = la.eigh(G2)
        Q2 = W2 @ (v2[:, w2 > 1e-14 * np.max(w2)] / np.sqrt(w2[w2 > 1e-14 * np.max(w2)])[None, :])
        return float(np.arccos(np.clip(float(np.min(la.svdvals(Q1.T @ (A_p1 @ Q2)))), -1.0, 1.0)))

    phys_angle_rad = _a_angle_p(V_p0, V_p1)
    # Time Sparse Haynsworth on (A_p1, B_p1, V_p0)
    t_ph0 = time.perf_counter()
    H_p1 = (tau * A_p1 - B_p1).tocsr()
    C_p1 = np.asarray(A_p1 @ V_p0, dtype=np.float64)
    _ = count_negative_eigenvalues_sparse_haynsworth(H_p1, C_p1, diagonal_scaling=True)
    phys_hayn_ms = (time.perf_counter() - t_ph0) * 1000.0
    # Time Warm-LOBPCG starting from physical cached V_p0 on (A_p1, B_p1)
    X_p0, _ = la.qr(V_p0, mode="economic")
    t_pl0 = time.perf_counter()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if use_p:
            with PardisoSPD(A_p1) as p1_l:
                M_p1 = spla.LinearOperator((ni_p, ni_p), matvec=p1_l.solve, matmat=p1_l.solve, dtype=np.float64)
                _ = spla.lobpcg(A_p1, X_p0, B=B_p1, M=M_p1, tol=1e-3, maxiter=25, largest=False)
        else:
            lu1_l = spla.splu(A_p1)
            M_p1 = spla.LinearOperator((ni_p, ni_p), matvec=lu1_l.solve, matmat=lu1_l.solve, dtype=np.float64)
            _ = spla.lobpcg(A_p1, X_p0, B=B_p1, M=M_p1, tol=1e-3, maxiter=25, largest=False)
    phys_lob_ms = (time.perf_counter() - t_pl0) * 1000.0

    e5_phys_2d = {
        "subdomain_size_ni": int(ni_p),
        "k_modes": k_p,
        "phys_pert_sigma": 0.05,
        "init_angle_rad": round(phys_angle_rad, 4),
        "sparse_pardiso_haynsworth_ms": round(phys_hayn_ms, 2),
        "warm_lobpcg_ms": round(phys_lob_ms, 2),
        "speedup_haynsworth_vs_lobpcg": round(phys_lob_ms / max(phys_hayn_ms, 1e-6), 2),
    }

    return {
        "cost_scaling_E5": scaling_2d,
        "cost_scaling_E5_3d": scaling_3d,
        "cost_scaling_E5_floating": floating_rows,
        "cost_scaling_E5_phys_2d": e5_phys_2d,
    }


# =========================================================================
# E6: (a) gamma=1e7 Energy-Norm Stopping; (b) 2D Heterogeneous Elasticity (Fair PyAMG-RBM + Multi-Query)
# =========================================================================

def run_experiment_e6() -> Dict[str, Any]:
    print("[E6] Running (a) gamma=10^7 energy-norm stopping & (b) 2D Composite Elasticity (Fair PyAMG-RBM + Multi-Query)...")
    # Part (a): Scalar gamma = 10^7 comparing relative residual vs relative energy-norm stopping
    N = 48
    mesh = Mesh2D(N, N)
    part = OverlappingPartition2D(mesh, num_coarse_x=4, num_coarse_y=4, overlap=2)
    tau = 1.30
    a_comp = np.maximum(
        generate_cross_boundary_channels(mesh, contrast=1e7),
        generate_high_contrast_inclusions(mesh, contrast=1e7),
    )
    prob = PDEProblem(mesh, a_comp)
    f = np.ones(prob.A.shape[0], dtype=np.float64)
    tol_e6 = 1e-6

    # Measure direct solver float64 Euclidean residual floor honestly
    u_dir = spla.spsolve(prob.A.tocsc(), f)
    res_floor = float(np.linalg.norm(f - prob.A @ u_dir) / np.linalg.norm(f))

    res_sa, _ = solve_pyamg_sa(prob.A, f, tol=tol_e6, max_iter=300, tuned=False)
    res_sat, _ = solve_pyamg_sa(prob.A, f, tol=tol_e6, max_iter=300, tuned=True)
    res_rs, _ = solve_pyamg_rs(prob.A, f, tol=tol_e6, max_iter=300)
    res_b2, _ = solve_geneo_standard(prob.A, part, f, tau=tau, tol=tol_e6, mode="dense")
    res_cr_res = _solve_cr_adapt(prob.A, part, f, tau=tau, tol=tol_e6, stop_criterion="relative_residual")
    res_cr_ene = _solve_cr_adapt(prob.A, part, f, tau=tau, tol=tol_e6, stop_criterion="relative_energy")

    e6_scalar = []
    for name, r in [
        ("PyAMG-SA (Default)", res_sa),
        ("PyAMG-SA (Tuned)", res_sat),
        ("PyAMG-RS", res_rs),
        ("GenEO-Dense (B2)", res_b2),
    ]:
        e6_scalar.append({
            "method": name,
            "setup_time_ms": round(r.setup_time_ms, 2),
            "solve_time_ms": round(r.solve_time_ms, 2),
            "total_time_ms": round(r.setup_time_ms + r.solve_time_ms, 2),
            "iterations": int(r.num_iterations),
            "final_residual": float(f"{r.final_relative_residual:.2e}"),
            "converged": bool(r.converged),
            "coarse_dim": int(r.coarse_dimension),
        })
    for label, d_obj in [
        ("CR-Adapt (Rel. Residual)", res_cr_res),
        ("CR-Adapt (Rel. Energy)", res_cr_ene),
    ]:
        e6_scalar.append({
            "method": label,
            "setup_time_ms": d_obj["setup_time_ms"],
            "solve_time_ms": d_obj["solve_time_ms"],
            "total_time_ms": d_obj["total_time_ms"],
            "iterations": d_obj["iterations"],
            "final_residual": d_obj["final_residual"],
            "converged": d_obj["converged"],
            "coarse_dim": d_obj["coarse_dim"],
        })

    # Part (b): 2D Heterogeneous High-Contrast Plane-Strain Q1 Linear Elasticity
    # (32x32 elements, 1922 DOFs, E_max/E_min = 10^6, nu = 0.35 & nu = 0.48, tau_el = 2.0 explicitly reported!)
    # Fair comparison: PyAMG-SA receives 2x2 BSR blocks AND all 3 exact rigid-body near-nullspace modes B_rbm!
    nx_e, ny_e = 32, 32
    tau_el = 2.0
    part_el = ElasticityPartition2D(nx_e, ny_e, num_coarse_x=4, num_coarse_y=4, overlap=1)

    el_by_nu: Dict[str, Any] = {}
    for nu_val, nu_key in [(0.35, "nu_035"), (0.48, "nu_048")]:
        A_el, E_el, coords_el, elem_data = assemble_2d_elasticity_problem(
            nx_e, ny_e, contrast=1e6, nu=nu_val, mode="composite", seed=42
        )
        n_dofs_el = A_el.shape[0]
        f_el = np.ones(n_dofs_el, dtype=np.float64)
        B_rbm = build_2d_rigid_body_modes(coords_el)

        u_el_exact = spla.spsolve(A_el.tocsc(), f_el)
        u_el_anorm = float(np.sqrt(max(1e-30, float(np.dot(u_el_exact, A_el @ u_el_exact)))))

        def _rel_a_err(u_approx: np.ndarray, A_mat: sp.csr_matrix, u_ref: np.ndarray, ref_anorm: float) -> float:
            diff = u_ref - u_approx
            return float(np.sqrt(max(0.0, float(np.dot(diff, A_mat @ diff)))) / ref_anorm)

        # PyAMG-SA with 3 exact rigid-body near-nullspace modes + 2x2 BSR block format
        r_sa_rbm, _ = solve_pyamg_sa(A_el, f_el, tol=1e-6, max_iter=300, tuned=False, B=B_rbm, blocksize=(2, 2))
        r_sat_rbm, _ = solve_pyamg_sa(A_el, f_el, tol=1e-6, max_iter=300, tuned=True, B=B_rbm, blocksize=(2, 2))
        r_rs_el, _ = solve_pyamg_rs(A_el, f_el, tol=1e-6, max_iter=300)

        # Verify analytic n_0 = 3 kernel residual on floating subdomains & run CR-Adapt Cold (Cert GenEO)
        max_ker_res = 0.0
        cert_pass_cnt = 0
        t_el_cold = time.perf_counter()
        coarse_cols_el = []
        base_modes_el: Dict[int, np.ndarray] = {}
        for i in range(part_el.num_subdomains):
            op_e = ElasticityNeumannOperator(A_el, coords_el, elem_data, part_el, i)
            if op_e.n0 > 0:
                kr = float(la.norm(op_e.A_tilde_i @ op_e.K_ker) / la.norm(op_e.A_tilde_i.toarray()))
                max_ker_res = max(max_ker_res, kr)
            _, Wp_e, Wf_e = op_e.solve_geneo_spectrum(tau_threshold=tau_el)
            cert_e = BorderedInertiaCertificate(op_e)
            cres_e = cert_e.certify_subspace(Wp_e, tau=tau_el, weyl_check=True)
            if cres_e.is_certified:
                cert_pass_cnt += 1
            base_modes_el[i] = Wf_e
            if Wf_e.shape[1] > 0:
                coarse_cols_el.append(op_e.R_i.T @ (op_e.D_i @ sp.csc_matrix(Wf_e)))

        prec_el = BalancedAdditiveSchwarzPreconditioner(A_el, part_el, coarse_cols_el, tau_max=tau_el)
        el_setup_ms = (time.perf_counter() - t_el_cold) * 1000.0
        t_els0 = time.perf_counter()
        u_el_cold, hist_el, iters_el, diag_el = pcg(
            A_el, f_el, M=prec_el, u0=prec_el.initial_guess(f_el),
            tol=1e-6, max_iter=300, lambda_min_bound=prec_el.mu_theory,
            return_diagnostics=True, stop_criterion="relative_energy",
        )
        el_solve_ms = (time.perf_counter() - t_els0) * 1000.0

        # Also test cached CR-Adapt (BP1) on a 3% perturbed elasticity query!
        rng_ep = np.random.default_rng(999)
        E_el_pert = np.clip(E_el * np.exp(0.03 * rng_ep.standard_normal(E_el.shape)), 1.0, 1e6)
        A_el_p, _, _, elem_p = assemble_2d_elasticity_problem(
            nx_e, ny_e, contrast=1e6, nu=nu_val, E_field_override=E_el_pert
        )
        u_el_p_exact = spla.spsolve(A_el_p.tocsc(), f_el)
        u_el_p_anorm = float(np.sqrt(max(1e-30, float(np.dot(u_el_p_exact, A_el_p @ u_el_p_exact)))))
        res_el_cr_bp1 = _solve_cr_adapt(
            A_el_p, part_el, f_el, tau=tau_el, tol=1e-6, max_iter=300,
            candidate_modes=base_modes_el, pre_smooth_steps=1,
            stop_criterion="relative_energy",
            op_builder=lambda idx, _A=A_el_p, _c=coords_el, _e=elem_p: ElasticityNeumannOperator(_A, _c, _e, part_el, idx),
        )

        el_by_nu[nu_key] = {
            "nu": nu_val,
            "tau_el": tau_el,
            "num_dofs": n_dofs_el,
            "contrast": 1e6,
            "floating_kernel_dim_n0": 3,
            "analytic_kernel_max_rel_res": float(f"{max_ker_res:.2e}"),
            "subdomains_certified": f"{cert_pass_cnt}/{part_el.num_subdomains}",
            "cr_bp1_pass_rate_pct": res_el_cr_bp1["pass_rate_pct"],
            "methods": [
                {
                    "method": "PyAMG-SA (RBM, Default)",
                    "setup_time_ms": round(r_sa_rbm.setup_time_ms, 2),
                    "solve_time_ms": round(r_sa_rbm.solve_time_ms, 2),
                    "total_time_ms": round(r_sa_rbm.total_time_ms, 2),
                    "iterations": int(r_sa_rbm.num_iterations),
                    "converged": bool(r_sa_rbm.converged),
                    "final_residual": float(f"{r_sa_rbm.final_relative_residual:.2e}"),
                    "true_rel_a_error": float(f"{_rel_a_err(r_sa_rbm.solution, A_el, u_el_exact, u_el_anorm):.2e}"),
                    "coarse_dim": 0,
                },
                {
                    "method": "PyAMG-SA (RBM, Tuned)",
                    "setup_time_ms": round(r_sat_rbm.setup_time_ms, 2),
                    "solve_time_ms": round(r_sat_rbm.solve_time_ms, 2),
                    "total_time_ms": round(r_sat_rbm.total_time_ms, 2),
                    "iterations": int(r_sat_rbm.num_iterations),
                    "converged": bool(r_sat_rbm.converged),
                    "final_residual": float(f"{r_sat_rbm.final_relative_residual:.2e}"),
                    "true_rel_a_error": float(f"{_rel_a_err(r_sat_rbm.solution, A_el, u_el_exact, u_el_anorm):.2e}"),
                    "coarse_dim": 0,
                },
                {
                    "method": "PyAMG-RS",
                    "setup_time_ms": round(r_rs_el.setup_time_ms, 2),
                    "solve_time_ms": round(r_rs_el.solve_time_ms, 2),
                    "total_time_ms": round(r_rs_el.total_time_ms, 2),
                    "iterations": int(r_rs_el.num_iterations),
                    "converged": bool(r_rs_el.converged),
                    "final_residual": float(f"{r_rs_el.final_relative_residual:.2e}"),
                    "true_rel_a_error": float(f"{_rel_a_err(r_rs_el.solution, A_el, u_el_exact, u_el_anorm):.2e}"),
                    "coarse_dim": 0,
                },
                {
                    "method": "Certified GenEO (Cold)",
                    "setup_time_ms": round(el_setup_ms, 2),
                    "solve_time_ms": round(el_solve_ms, 2),
                    "total_time_ms": round(el_setup_ms + el_solve_ms, 2),
                    "iterations": int(iters_el),
                    "converged": bool(diag_el["converged"]),
                    "final_residual": float(f"{hist_el[-1]:.2e}") if hist_el else 1.0,
                    "true_rel_a_error": float(f"{_rel_a_err(u_el_cold, A_el, u_el_exact, u_el_anorm):.2e}"),
                    "coarse_dim": int(prec_el.nc),
                },
                {
                    "method": "CR-Adapt (Cached+BP1)",
                    "setup_time_ms": res_el_cr_bp1["setup_time_ms"],
                    "solve_time_ms": res_el_cr_bp1["solve_time_ms"],
                    "total_time_ms": res_el_cr_bp1["total_time_ms"],
                    "iterations": res_el_cr_bp1["iterations"],
                    "converged": res_el_cr_bp1["converged"],
                    "final_residual": res_el_cr_bp1["final_residual"],
                    "true_rel_a_error": float(f"{_rel_a_err(res_el_cr_bp1['solution'], A_el_p, u_el_p_exact, u_el_p_anorm):.2e}"),
                    "coarse_dim": res_el_cr_bp1["coarse_dim"],
                },
            ],
        }

    return {
        "E6_gamma_1e7_stress": e6_scalar,
        "E6_tol": tol_e6,
        "E6_direct_res_floor": float(f"{res_floor:.2e}"),
        "E6_2d_elasticity": el_by_nu["nu_035"],
        "E6_2d_elasticity_nu048": el_by_nu["nu_048"],
    }


# =========================================================================
# E7: Ill-Conditioned Floating-Point Sweep (gamma=1e4..1e12) + Backward-Error Audit + Rump
# =========================================================================

def run_experiment_e7() -> Dict[str, Any]:
    print("[E7] Running ill-conditioned FP sweep (gamma=1e4..1e12) + Exact Bwd Error + Weyl + Rump...")
    mesh = Mesh2D(24, 24)
    part = OverlappingPartition2D(mesh, num_coarse_x=3, num_coarse_y=3, overlap=2)
    u_mach = float(np.finfo(np.float64).eps) / 2.0

    e7_rows = []
    for gamma in [1e4, 1e6, 1e8, 1e10, 1e11, 1e12]:
        a = generate_cross_boundary_channels(mesh, contrast=gamma)
        prob = PDEProblem(mesh, a)
        rconds, rhos, weyl_ratios, bwd_errs, higham_scales = [], [], [], [], []
        sp_weyl_ratios = []
        fp_1sided, fp_weyl, fp_sp_weyl, fp_rump = 0, 0, 0, 0
        or_1sided, or_weyl, or_sp_weyl, or_rump = 0, 0, 0, 0
        n_tested = 0

        for idx in range(part.num_subdomains):
            op = NeumannGenEOOperator(prob.A, part, idx)
            if op.ni == 0:
                continue
            _, W_plus, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
            r_k = min(3, W_plus.shape[1] - 1)
            W_cand = W_plus[:, :r_k]
            cert = BorderedInertiaCertificate(op, backend="dense")
            cert_sp = BorderedInertiaCertificate(op, backend="sparse")
            exact_def = cert.compute_exact_defect(W_cand)
            if exact_def <= 0.1:
                continue
            n_tested += 1

            delta = 1e-6
            # Case A: true defect > tau (should reject; pass is FN)
            tau_a = exact_def / (1.0 + delta)
            res_1a = cert.certify_subspace(W_cand, tau=tau_a, two_sided=False, weyl_check=False)
            res_wa = cert.certify_subspace(W_cand, tau=tau_a, two_sided=False, weyl_check=True)
            res_sa = cert_sp.certify_subspace(W_cand, tau=tau_a, two_sided=False, weyl_check=True)
            rump_a = cert.certify_subspace_rump(W_cand, tau=tau_a)
            if res_1a.is_certified:
                fp_1sided += 1
            if res_wa.is_certified:
                fp_weyl += 1
            if res_sa.is_certified:
                fp_sp_weyl += 1
            if rump_a:
                fp_rump += 1

            # Case B: true defect < tau (should accept; reject is OR)
            tau_b = exact_def / (1.0 - delta)
            res_1b = cert.certify_subspace(W_cand, tau=tau_b, two_sided=False, weyl_check=False)
            res_wb = cert.certify_subspace(W_cand, tau=tau_b, two_sided=False, weyl_check=True)
            res_sb = cert_sp.certify_subspace(W_cand, tau=tau_b, two_sided=False, weyl_check=True)
            rump_b = cert.certify_subspace_rump(W_cand, tau=tau_b)
            if not res_1b.is_certified:
                or_1sided += 1
            if not res_wb.is_certified:
                or_weyl += 1
            if not res_sb.is_certified:
                or_sp_weyl += 1
            if not rump_b:
                or_rump += 1

            # Independently audit exact reconstructed backward error ||L D L^T - K_s||_2 / ||K_s||_2
            cols_c = ([cert._BK_ker] if cert.n0 > 0 else []) + ([cert._A_tilde_dense @ W_cand] if r_k > 0 else [])
            C_c = np.column_stack(cols_c)
            H_c = 0.5 * ((tau_a * cert._A_tilde_dense - cert._B_dense) + (tau_a * cert._A_tilde_dense - cert._B_dense).T)
            K_c = np.block([[H_c, C_c], [C_c.T, np.zeros((cert.n0 + r_k, cert.n0 + r_k))]])
            rs_c = np.maximum(np.max(np.abs(K_c), axis=1), 1e-15)
            inv_sq_c = np.ldexp(1.0, np.rint(-0.5 * np.log2(rs_c)).astype(np.int32))
            K_cs = 0.5 * ((inv_sq_c[:, None] * K_c * inv_sq_c[None, :]) + (inv_sq_c[:, None] * K_c * inv_sq_c[None, :]).T)
            bwd_err = compute_ldl_backward_error_norm(K_cs)
            m_dim = K_cs.shape[0]
            h_scale = 4.0 * m_dim * res_wa.rho_obs * u_mach

            rconds.append(res_wa.rcond_est if res_wa.rcond_est is not None else 0.0)
            rhos.append(res_wa.rho_obs)
            weyl_ratios.append(res_wa.weyl_stability_ratio)
            sp_weyl_ratios.append(res_sa.weyl_stability_ratio)
            bwd_errs.append(bwd_err)
            higham_scales.append(h_scale)

        nt = max(1, n_tested)
        e7_rows.append({
            "gamma": float(gamma),
            "n_subdomains": nt,
            "rcond_min": float(f"{np.min(rconds):.2e}"),
            "rcond_median": float(f"{np.median(rconds):.2e}"),
            "rho_obs_max": round(float(np.max(rhos)), 2),
            "exact_bwd_err_max": float(f"{np.max(bwd_errs):.2e}"),
            "higham_diag_scale_max": float(f"{np.max(higham_scales):.2e}"),
            "weyl_ratio_max": float(f"{np.max(weyl_ratios):.2e}"),
            "weyl_ratio_sparse_max": float(f"{np.max(sp_weyl_ratios):.2e}"),
            "fp_1sided_pct": round(100.0 * fp_1sided / nt, 1),
            "fp_weyl_pct": round(100.0 * fp_weyl / nt, 1),
            "fp_sparse_weyl_pct": round(100.0 * fp_sp_weyl / nt, 1),
            "fp_rump_pct": round(100.0 * fp_rump / nt, 1),
            "or_1sided_pct": round(100.0 * or_1sided / nt, 1),
            "or_weyl_pct": round(100.0 * or_weyl / nt, 1),
            "or_sparse_weyl_pct": round(100.0 * or_sp_weyl / nt, 1),
            "or_rump_pct": round(100.0 * or_rump / nt, 1),
        })

    return {"E7_ill_conditioned_fp": e7_rows}


# =========================================================================
# E8 & E9: Gauss-Radau vs Cor 3.7 Efficiency & General Rank-r Theorem 6.1
# =========================================================================

def run_experiment_e8_e9() -> Dict[str, Any]:
    print("[E8 & E9] Running Gauss-Radau efficiency & general rank-r s-step Theorem 6.1 (j=1 & j=r)...")
    mesh = Mesh2D(24, 24)
    a = generate_cross_boundary_channels(mesh, contrast=1e5)
    prob = PDEProblem(mesh, a)
    part = OverlappingPartition2D(mesh, num_coarse_x=3, num_coarse_y=3, overlap=2)
    tau = 1.30
    f = np.ones(prob.A.shape[0], dtype=np.float64)
    u_exact = spla.spsolve(prob.A.tocsc(), f)

    coarse_cols = []
    tau_sturm_list = []
    sturm_ms = 0.0
    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(prob.A, part, i)
        _, W_plus, W_full = op.solve_geneo_spectrum(tau_threshold=tau)
        cert = BorderedInertiaCertificate(op)
        th, dt = cert.sturm_bisection_defect(W_plus, tau_hi=tau, tau_lo=0.0, num_steps=10)
        tau_sturm_list.append(th)
        sturm_ms += dt
        if W_full.shape[1] > 0:
            coarse_cols.append(op.R_i.T @ (op.D_i @ sp.csc_matrix(W_full)))

    tau_max_sturm = float(np.max(tau_sturm_list))
    kc, km = 4, 4
    kappa_star = kc * km * tau
    kappa_post = kc * km * tau_max_sturm
    prec = BalancedAdditiveSchwarzPreconditioner(prob.A, part, coarse_cols, tau_max=tau_max_sturm)

    x0 = prec.initial_guess(f)
    u_k, _, _, diag_k = pcg(
        prob.A, f, M=prec, u0=x0, tol=1e-12, max_iter=8,
        lambda_min_bound=prec.mu_theory, return_diagnostics=True,
    )
    e_true = u_exact - u_k
    true_a_err = float(np.sqrt(max(0.0, float(np.dot(e_true, prob.A @ e_true)))))
    cor36_bnd = float(diag_k["final_a_norm_upper_bound"])
    gr_bnd = float(diag_k["final_gauss_radau_upper_bound"])

    e8_data = {
        "tau_target": tau,
        "tau_max_sturm": round(tau_max_sturm, 4),
        "sturm_bisection_ms": round(sturm_ms, 2),
        "kappa_worst_case": round(kappa_star, 2),
        "kappa_a_posteriori": round(kappa_post, 2),
        "true_a_norm_err_k8": float(f"{true_a_err:.3e}"),
        "cor36_bound_k8": float(f"{cor36_bnd:.3e}"),
        "gauss_radau_bound_k8": float(f"{gr_bnd:.3e}"),
        "cor36_efficiency_index": round(cor36_bnd / max(true_a_err, 1e-30), 2),
        "gauss_radau_efficiency_index": round(gr_bnd / max(true_a_err, 1e-30), 2),
    }

    # E9: General Rank-r Mode-Weighted s-Step Theorem 6.1 (testing BOTH j=1 AND near-threshold j=r!)
    op_ref = NeumannGenEOOperator(prob.A, part, 4)
    evals_ref, _, _ = op_ref.solve_geneo_spectrum(tau_threshold=0.0)
    r_ref = int(np.sum(evals_ref > tau))
    lam_top = np.asarray(evals_ref[:r_ref], dtype=np.float64)
    lam1 = float(lam_top[0])
    lam_r = float(lam_top[-1])
    lam_rp1 = float(evals_ref[r_ref])

    phi_1 = float(np.max((lam_top - lam_rp1) * ((lam_rp1 / lam_top) ** 2)))
    phi_2 = float(np.max((lam_top - lam_rp1) * ((lam_rp1 / lam_top) ** 4)))
    phi_1_univ = 0.25 * lam_rp1  # spectrum-free contrast-independent upper bound!

    theta_crit_s0 = float(np.arcsin(np.sqrt(min(1.0, (tau - lam_rp1) / (lam1 - lam_rp1)))))
    theta_crit_s1_general = float(np.arctan(np.sqrt((tau - lam_rp1) / phi_1)))
    theta_crit_s1_univ = float(np.arctan(np.sqrt((tau - lam_rp1) / phi_1_univ)))
    theta_crit_s2_general = float(np.arctan(np.sqrt((tau - lam_rp1) / phi_2)))

    t5_rows = []
    for theta in [0.0, 0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80]:
        d0_j1, b0, h0 = evaluate_theorem_t5_predictor_bound(op_ref, r=r_ref, theta=theta, s_steps=0, mode_index=0)
        d1_j1, b1_gen, h1_j1 = evaluate_theorem_t5_predictor_bound(op_ref, r=r_ref, theta=theta, s_steps=1, mode_index=0)
        d1_jr, _, h1_jr = evaluate_theorem_t5_predictor_bound(op_ref, r=r_ref, theta=theta, s_steps=1, mode_index=r_ref - 1)
        d2_jr, b2_gen, h2_jr = evaluate_theorem_t5_predictor_bound(op_ref, r=r_ref, theta=theta, s_steps=2, mode_index=r_ref - 1)
        t5_rows.append({
            "theta_rad": float(theta),
            "s0_actual_j1": round(d0_j1, 4),
            "s0_bound": round(b0, 4),
            "s0_holds": bool(h0),
            "s1_actual_j1": round(d1_j1, 6),
            "s1_actual_jr": round(d1_jr, 6),
            "s1_general_bound": round(b1_gen, 6),
            "s1_holds_all_modes": bool(h1_j1 and h1_jr),
            "s2_actual_jr": round(d2_jr, 6),
            "s2_general_bound": round(b2_gen, 6),
            "s2_holds": bool(h2_jr),
        })

    return {
        "E8_a_posteriori_bound": e8_data,
        "E9_theorem_t5_meta": {
            "r_ref": r_ref,
            "lambda_1": round(lam1, 2),
            "lambda_r": round(lam_r, 4),
            "lambda_r_plus_1": round(lam_rp1, 4),
            "phi_1_exact": round(phi_1, 4),
            "phi_1_universal": round(phi_1_univ, 4),
            "tau_target": tau,
            "theta_crit_s0_rad": round(theta_crit_s0, 5),
            "theta_crit_s1_general_rad": round(theta_crit_s1_general, 4),
            "theta_crit_s1_univ_rad": round(theta_crit_s1_univ, 4),
            "theta_crit_s2_general_rad": round(theta_crit_s2_general, 4),
            "crit_angle_gain_s1": round(theta_crit_s1_general / max(theta_crit_s0, 1e-12), 1),
        },
        "E9_theorem_t5": t5_rows,
    }


# =========================================================================
# E10: 3D High-Contrast Diffusion Weak Scaling (M = 8, 27, 64; N up to 48^3)
#      & 8-Step 3D Sequential Multi-Event Topology-Jump Sequence
# =========================================================================

def run_experiment_e10() -> Dict[str, Any]:
    print("[E10] Running 3D High-Contrast Weak Scaling (M=8, 27, 64; N up to 110,592) & 8-Step 3D Topology-Jump Sequence...")
    tau_3d = 1.50
    tol_3d = 1e-7
    gamma_3d = 1e6

    # Part (a): 3D Weak Scaling (fixed local brick 12^3, overlap=1 -> interior n_i = 14^3 = 2,744)
    weak_rows = []
    for m_side in [2, 3, 4]:
        n_side = 12 * m_side
        M_sub = m_side ** 3
        mesh3 = Mesh3D(n_side, n_side, n_side)
        part3 = OverlappingPartition3D(mesh3, m_side, m_side, m_side, overlap=1)
        max_ni = max(part3.get_subdomain_size(i) for i in range(M_sub))

        a0 = generate_3d_channels_and_inclusions(mesh3, contrast=gamma_3d, seed=42)
        # Query k: smooth 3% background drift + localized inclusion shift in one octant
        X, Y, Z = mesh3.coordinates()
        a1 = a0 * np.exp(0.03 * np.sin(2.0 * np.pi * X) * np.cos(2.0 * np.pi * Y))
        a1[a0 >= 0.5 * gamma_3d] = gamma_3d * 1.02
        # Add localized bridge perturbation affecting ~15-25% of subdomains
        loc_pert = (X >= 0.25) & (X <= 0.72) & (np.abs(Y - 0.72) < 0.06) & (np.abs(Z - 0.26) < 0.06)
        a1[loc_pert] = gamma_3d

        A0 = assemble_3d_diffusion(mesh3, a0)
        A1 = assemble_3d_diffusion(mesh3, a1)
        f3 = np.ones(mesh3.num_dofs, dtype=np.float64)

        # Build prior query k-1 cache once (offline prior step)
        cached_3d: Dict[int, np.ndarray] = {}
        for i in range(M_sub):
            op0 = NeumannGenEOOperator(A0, part3, i)
            _, _, W_f0 = op0.solve_geneo_spectrum_sparse(tau_threshold=tau_3d)
            cached_3d[i] = W_f0

        # 1. PyAMG-SA (Tuned)
        res_amg, _ = solve_pyamg_sa(A1, f3, tol=tol_3d, max_iter=200, tuned=True)

        # 2. Fresh Sparse GenEO (B1, PARDISO-backed)
        res_b1, _ = solve_geneo_standard(
            A1, part3, f3, tau=tau_3d, tol=tol_3d, max_iter=150, mode="sparse",
            stop_criterion="relative_energy",
        )

        # 3. Real Warm-Start LOBPCG (B3-LOBPCG, PARDISO-backed)
        res_lob, _ = solve_geneo_warm_lobpcg(
            A1, part3, f3, cached_3d, tau=tau_3d, tol=tol_3d, max_iter=150,
            stop_criterion="relative_energy",
        )

        # 4. Sparse-PARDISO CR-Adapt (Cached + 1-Step Exact Bordered Power BP1)
        res_cr = _solve_cr_adapt(
            A1, part3, f3, tau=tau_3d, tol=tol_3d, max_iter=150,
            candidate_modes=cached_3d, pre_smooth_steps=1,
            stop_criterion="relative_energy",
        )

        print(
            f"   3D Weak Scaling M={M_sub} (N={mesh3.num_dofs}, max_ni={max_ni}): "
            f"B1={res_b1.total_time_ms:.0f}ms ({res_b1.num_iterations}it) | "
            f"LOBPCG={res_lob.total_time_ms:.0f}ms ({res_lob.num_iterations}it) | "
            f"CR-Adapt={res_cr['total_time_ms']:.0f}ms ({res_cr['iterations']}it, pass={res_cr['pass_rate_pct']}%) | "
            f"PyAMG-SA-T={res_amg.total_time_ms:.0f}ms ({res_amg.num_iterations}it, conv={res_amg.converged})"
        )

        weak_rows.append({
            "m_side": m_side,
            "num_subdomains": M_sub,
            "grid_side": n_side,
            "num_dofs": mesh3.num_dofs,
            "max_ni": max_ni,
            "k_m": part3.k_m,
            "k_c": part3.k_c,
            "pyamg_sa_tuned_iters": res_amg.num_iterations,
            "pyamg_sa_tuned_converged": res_amg.converged,
            "pyamg_sa_tuned_total_ms": round(res_amg.total_time_ms, 1),
            "b1_sparse_geneo_iters": res_b1.num_iterations,
            "b1_sparse_geneo_converged": res_b1.converged,
            "b1_sparse_geneo_nc": res_b1.coarse_dimension,
            "b1_sparse_geneo_setup_ms": round(res_b1.setup_time_ms, 1),
            "b1_sparse_geneo_solve_ms": round(res_b1.solve_time_ms, 1),
            "b1_sparse_geneo_total_ms": round(res_b1.total_time_ms, 1),
            "b3_lobpcg_iters": res_lob.num_iterations,
            "b3_lobpcg_converged": res_lob.converged,
            "b3_lobpcg_nc": res_lob.coarse_dimension,
            "b3_lobpcg_setup_ms": round(res_lob.setup_time_ms, 1),
            "b3_lobpcg_solve_ms": round(res_lob.solve_time_ms, 1),
            "b3_lobpcg_total_ms": round(res_lob.total_time_ms, 1),
            "cr_adapt_iters": res_cr["iterations"],
            "cr_adapt_converged": res_cr["converged"],
            "cr_adapt_nc": res_cr["coarse_dim"],
            "cr_adapt_pass_rate_pct": res_cr["pass_rate_pct"],
            "cr_adapt_cert_ms": round(res_cr["stages_ms"]["cert"], 1),
            "cr_adapt_repair_ms": round(res_cr["stages_ms"]["repair"], 1),
            "cr_adapt_setup_ms": round(res_cr["setup_time_ms"], 1),
            "cr_adapt_solve_ms": round(res_cr["solve_time_ms"], 1),
            "cr_adapt_total_ms": round(res_cr["total_time_ms"], 1),
            "speedup_cr_vs_b1": round(res_b1.total_time_ms / max(res_cr["total_time_ms"], 1e-6), 2),
            "speedup_cr_vs_lobpcg": round(res_lob.total_time_ms / max(res_cr["total_time_ms"], 1e-6), 2),
        })

    # Part (b): 8-Step 3D Sequential Multi-Event Topology-Jump Sequence (36^3 = 46,656 DOFs, M = 27)
    mesh_seq = Mesh3D(36, 36, 36)
    part_seq = OverlappingPartition3D(mesh_seq, 3, 3, 3, overlap=1)
    f_seq = np.ones(mesh_seq.num_dofs, dtype=np.float64)
    seq_3d = generate_3d_topology_jump_sequence(mesh_seq, n_steps=8, contrast=gamma_3d, seed=101)

    seq_rows = []
    cache_cr: Dict[int, np.ndarray] | None = None
    cache_lob: Dict[int, np.ndarray] = {}
    cache_heur_modes: Dict[int, np.ndarray] = {}
    cache_heur_mats: Dict[int, sp.csr_matrix] = {}

    cum_b1_ms = 0.0
    cum_lob_ms = 0.0
    cum_heur_ms = 0.0
    cum_cr_ms = 0.0

    for step_idx, (a_k, evt_label) in enumerate(seq_3d):
        A_k = assemble_3d_diffusion(mesh_seq, a_k)

        r_b1, _ = solve_geneo_standard(
            A_k, part_seq, f_seq, tau=tau_3d, tol=tol_3d, max_iter=150, mode="sparse",
            stop_criterion="relative_energy",
        )
        r_lob, cache_lob = solve_geneo_warm_lobpcg(
            A_k, part_seq, f_seq, cache_lob, tau=tau_3d, tol=tol_3d, max_iter=150,
            stop_criterion="relative_energy",
        )
        r_heur, cache_heur_modes, cache_heur_mats, _ = solve_geneo_heuristic_trigger(
            A_k, part_seq, f_seq, cache_heur_modes, cache_heur_mats,
            tau=tau_3d, rel_change_thresh=0.05, tol=tol_3d, max_iter=150,
            stop_criterion="relative_energy",
        )
        r_cr = _solve_cr_adapt(
            A_k, part_seq, f_seq, tau=tau_3d, tol=tol_3d, max_iter=150,
            candidate_modes=cache_cr, pre_smooth_steps=1,
            stop_criterion="relative_energy",
        )
        cache_cr = r_cr["updated_modes"]

        cum_b1_ms += r_b1.total_time_ms
        cum_lob_ms += r_lob.total_time_ms
        cum_heur_ms += r_heur.total_time_ms
        cum_cr_ms += r_cr["total_time_ms"]

        n_repaired = int(round(part_seq.num_subdomains * (1.0 - r_cr["pass_rate_pct"] / 100.0)))
        seq_rows.append({
            "step": step_idx + 1,
            "event": evt_label,
            "b1_ms": round(r_b1.total_time_ms, 1),
            "b1_iters": r_b1.num_iterations,
            "lobpcg_ms": round(r_lob.total_time_ms, 1),
            "lobpcg_iters": r_lob.num_iterations,
            "heur_ms": round(r_heur.total_time_ms, 1),
            "heur_iters": r_heur.num_iterations,
            "heur_recomputed": r_heur.num_recomputed_subdomains,
            "cr_ms": round(r_cr["total_time_ms"], 1),
            "cr_iters": r_cr["iterations"],
            "cr_pass_rate_pct": r_cr["pass_rate_pct"],
            "cr_repaired_subdomains": n_repaired,
            "cr_cert_ms": round(r_cr["stages_ms"]["cert"], 1),
            "cr_repair_ms": round(r_cr["stages_ms"]["repair"], 1),
            "all_converged": bool(r_b1.converged and r_lob.converged and r_cr["converged"]),
        })

    e10_seq = {
        "grid_side": 36,
        "num_dofs": mesh_seq.num_dofs,
        "num_subdomains": part_seq.num_subdomains,
        "num_steps": 8,
        "gamma": gamma_3d,
        "cum_b1_s": round(cum_b1_ms / 1000.0, 2),
        "cum_lobpcg_s": round(cum_lob_ms / 1000.0, 2),
        "cum_heur_s": round(cum_heur_ms / 1000.0, 2),
        "cum_cr_s": round(cum_cr_ms / 1000.0, 2),
        "speedup_cr_vs_b1": round(cum_b1_ms / max(cum_cr_ms, 1e-6), 2),
        "speedup_cr_vs_lobpcg": round(cum_lob_ms / max(cum_cr_ms, 1e-6), 2),
        "mean_cr_pass_rate_after_step1_pct": round(
            float(np.mean([s["cr_pass_rate_pct"] for s in seq_rows[1:]])), 1
        ),
        "steps": seq_rows,
    }

    return {
        "E10_3d_weak_scaling": weak_rows,
        "E10_3d_topology_sequence": e10_seq,
    }


# =========================================================================
# E11: Adversarial Percolation / Bridging Counterexample vs Heuristic B7
#      & Proposition 5.2 Conservative Guard Margin Verification
# =========================================================================

def run_experiment_e11() -> Dict[str, Any]:
    print("[E11] Running Adversarial Percolation Bridging Counterexample (vs Heuristic B7) & Prop. 5.2 Verification...")
    mesh = Mesh2D(64, 64)
    part = OverlappingPartition2D(mesh, 4, 4, overlap=2)
    tau = 1.30
    tol = 1e-7
    a_prev, a_curr = generate_percolation_bridge_pair(mesh, contrast=1e6, bridge_contrast=1.5e4, n_sub=4)
    prob_prev = PDEProblem(mesh, a_prev)
    prob_curr = PDEProblem(mesh, a_curr)
    f = np.ones(prob_curr.A.shape[0], dtype=np.float64)

    cached_modes: Dict[int, np.ndarray] = {}
    cached_mats: Dict[int, sp.csr_matrix] = {}
    for i in range(part.num_subdomains):
        op0 = NeumannGenEOOperator(prob_prev.A, part, i)
        _, _, W_f0 = op0.solve_geneo_spectrum(tau_threshold=tau)
        cached_modes[i] = W_f0
        R_i = part.get_restriction(i)
        cached_mats[i] = (R_i @ prob_prev.A @ R_i.T).tocsr()

    # Fresh GenEO B2 reference
    res_b2, _ = solve_geneo_standard(prob_curr.A, part, f, tau=tau, tol=tol, max_iter=300, mode="dense")

    # Heuristic Trigger B7 at delta in {0.02, 0.05, 0.10}
    heur_results = []
    rel_changes_all: List[float] = []
    heur_trace: List[float] = []
    for delta_thr in [0.02, 0.05, 0.10]:
        r_h, _, _, dc = solve_geneo_heuristic_trigger(
            prob_curr.A, part, f, cached_modes, cached_mats,
            tau=tau, rel_change_thresh=delta_thr, tol=tol, max_iter=300,
        )
        if delta_thr == 0.05:
            rel_changes_all = [float(x) for x in dc]
            heur_trace = [float(f"{v:.3e}") for v in r_h.residual_history]
        heur_results.append({
            "threshold_pct": round(delta_thr * 100.0, 1),
            "recomputed_subdomains": r_h.num_recomputed_subdomains,
            "iterations": r_h.num_iterations,
            "converged": r_h.converged,
            "total_time_ms": round(r_h.total_time_ms, 2),
        })

    # CR-Adapt Cached (standard) and CR-Adapt Cached with Proposition 5.2 guard_margin=1e-2
    res_cr = _solve_cr_adapt(
        prob_curr.A, part, f, tau=tau, tol=tol, max_iter=300,
        candidate_modes=cached_modes, pre_smooth_steps=0, guard_margin=0.0,
    )
    res_cr_guard = _solve_cr_adapt(
        prob_curr.A, part, f, tau=tau, tol=tol, max_iter=300,
        candidate_modes=cached_modes, pre_smooth_steps=0, guard_margin=1e-2,
    )

    # Compute exact residual trace for CR-Adapt for plotting
    cols_cr = [
        part.get_restriction(i).T @ (part.get_pou(i) @ sp.csc_matrix(res_cr["updated_modes"][i]))
        for i in range(part.num_subdomains)
        if res_cr["updated_modes"][i].shape[1] > 0
    ]
    bas_cr = BalancedAdditiveSchwarzPreconditioner(prob_curr.A, part, cols_cr, tau_max=tau)
    _, cr_trace_raw, _ = pcg(prob_curr.A, f, M=bas_cr, u0=bas_cr.initial_guess(f), tol=tol, max_iter=300)
    cr_trace = [float(f"{v:.3e}") for v in cr_trace_raw]

    # Measure largest newly emerged GenEO eigenvalue across bridged subdomains
    max_new_lam = 0.0
    for i in range(part.num_subdomains):
        op1 = NeumannGenEOOperator(prob_curr.A, part, i)
        cert1 = BorderedInertiaCertificate(op1)
        Wi = cached_modes[i][:, op1.n0 :] if cached_modes[i].shape[1] > op1.n0 else np.zeros((op1.ni, 0))
        d_ex = cert1.compute_exact_defect(Wi)
        if d_ex > max_new_lam:
            max_new_lam = d_ex

    # Proposition 5.2 audit across 20 TRUE false-negative trials (omitted lambda_t strictly > tau_t)
    # AND 20 conservative guard-band trials (omitted lambda_t in (tau_cert, tau_t])
    mesh_p = Mesh2D(24, 24)
    part_p = OverlappingPartition2D(mesh_p, 3, 3, overlap=2)
    prob_p = PDEProblem(mesh_p, generate_cross_boundary_channels(mesh_p, contrast=1e6))
    eps_guard = 1e-2
    prop52_trials = 0
    prop52_fn = 0
    prop52_guard_band_trials = 0
    prop52_guard_band_caught = 0
    for i_sub in range(part_p.num_subdomains):
        op_p = NeumannGenEOOperator(prob_p.A, part_p, i_sub)
        evals_p, W_all_p, _ = op_p.solve_geneo_spectrum(tau_threshold=0.0)
        cert_p = BorderedInertiaCertificate(op_p)
        for idx_m in range(min(3, len(evals_p) - 1)):
            lam_t = float(evals_p[idx_m])
            if lam_t <= 1.05:
                continue
            W_c = W_all_p[:, :idx_m]
            # (a) True false-negative trials: lam_t strictly exceeds tau_t by delta in {1e-6, 1e-4}
            for delta_above in (1e-6, 1e-4):
                if prop52_trials >= 20:
                    break
                tau_t = lam_t / (1.0 + delta_above)  # strict violation: lam_t > tau_t
                r_fn = cert_p.certify_subspace(W_c, tau=tau_t, guard_margin=eps_guard)
                prop52_trials += 1
                if r_fn.is_certified:
                    prop52_fn += 1
            # (b) Guard-band conservative rejection trials: lam_t in (tau_cert, tau_t]
            for frac in (0.1, 0.5):
                if prop52_guard_band_trials >= 20:
                    break
                tau_gb = lam_t / (1.0 - frac * eps_guard)
                r_gb = cert_p.certify_subspace(W_c, tau=tau_gb, guard_margin=eps_guard)
                prop52_guard_band_trials += 1
                if not r_gb.is_certified:
                    prop52_guard_band_caught += 1
        if prop52_trials >= 20 and prop52_guard_band_trials >= 20:
            break

    n_repaired_cr = int(round(part.num_subdomains * (1.0 - res_cr["pass_rate_pct"] / 100.0)))
    n_repaired_guard = int(round(part.num_subdomains * (1.0 - res_cr_guard["pass_rate_pct"] / 100.0)))
    repaired_indices = [i for i, d_cnt in enumerate(res_cr["deficits_per_subdomain"]) if d_cnt > 0]
    return {
        "E11_bridging_counterexample": {
            "N": 64,
            "num_subdomains": part.num_subdomains,
            "contrast_plates": 1e6,
            "contrast_fractures": 1.5e4,
            "max_local_frobenius_change_pct": round(max(rel_changes_all) * 100.0, 2),
            "local_frobenius_changes_pct": [round(x * 100.0, 2) for x in rel_changes_all],
            "local_frobenius_changes_pct_exact": [float(f"{x * 100.0:.3e}") for x in rel_changes_all],
            "repaired_subdomain_indices": repaired_indices,
            "max_uncaptured_geneo_eigenvalue": round(max_new_lam, 1),
            "b2_fresh_iters": res_b2.num_iterations,
            "b2_fresh_total_ms": round(res_b2.total_time_ms, 2),
            "heuristic_b7_sweep": heur_results,
            "heuristic_b7_iters_5pct": heur_results[1]["iterations"],
            "heuristic_b7_recomputed_5pct": heur_results[1]["recomputed_subdomains"],
            "cr_adapt_iters": res_cr["iterations"],
            "cr_adapt_total_ms": round(res_cr["total_time_ms"], 2),
            "cr_adapt_repaired_subdomains": n_repaired_cr,
            "cr_adapt_total_deficits": res_cr["total_deficits"],
            "cr_adapt_guard_iters": res_cr_guard["iterations"],
            "cr_adapt_guard_total_ms": round(res_cr_guard["total_time_ms"], 2),
            "cr_adapt_guard_repaired_subdomains": n_repaired_guard,
            "iter_blowup_ratio": round(heur_results[1]["iterations"] / max(res_cr["iterations"], 1), 2),
            "iter_blowup_vs_b2": round(heur_results[1]["iterations"] / max(res_b2.num_iterations, 1), 2),
            "heur_residual_trace": heur_trace,
            "cr_residual_trace": cr_trace,
            "prop52_trials": prop52_trials,
            "prop52_false_negatives": prop52_fn,
            "prop52_guard_band_trials": prop52_guard_band_trials,
            "prop52_guard_band_caught": prop52_guard_band_caught,
            "prop52_guard_margin": eps_guard,
        }
    }


def main() -> None:
    print("=" * 80)
    print("  EXECUTING COMPREHENSIVE BENCHMARKS (E1 - E11, SINGLE-THREAD BLAS/MKL)")
    print("=" * 80)
    t_total0 = time.perf_counter()
    _warmup_solvers()

    import importlib.metadata as _ilm
    try:
        mkl_ver = _ilm.version("mkl")
    except Exception:
        mkl_ver = "N/A"

    all_data: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": {
            "title": "Inertia-Certified Reuse and Repair of GenEO Coarse Spaces",
            "preconditioner": "Balanced Two-Level Additive Schwarz (Factored Sparse Coarse Projection)",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pyamg_version": pyamg.__version__,
            "mkl_version": mkl_ver,
            "mkl_pardiso_available": is_pardiso_available(),
            "blas_threads": 1,
        },
    }

    all_data.update(run_experiment_e1())
    all_data.update(run_experiment_e2())
    all_data.update(run_experiment_e3())
    all_data.update(run_experiment_e4())
    all_data.update(run_experiment_e5())
    all_data.update(run_experiment_e6())
    all_data.update(run_experiment_e7())
    all_data.update(run_experiment_e8_e9())
    all_data.update(run_experiment_e10())
    all_data.update(run_experiment_e11())

    out_path = Path("output/experiments_data.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_data, f, indent=2)

    dt_total = time.perf_counter() - t_total0
    print("=" * 80)
    print(f"  BENCHMARK SUITE COMPLETED IN {dt_total:.2f}s")
    print(f"  Saved to: {out_path.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
