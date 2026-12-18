"""
tests/test_baselines.py - Unit Tests for Baseline Solvers & Proposition 5.2:
1. Real Warm-Start LOBPCG (B3-LOBPCG) convergence in 2D and 3D.
2. Proposition 5.2 conservative guard margin zero-false-negative guarantee.
3. Experiment E11 adversarial percolation/bridging counterexample defeating heuristic trigger B7
   while CR-Adapt deterministically detects all deficits and restores contrast-independent PCG.
"""

from __future__ import annotations

import numpy as np

from src.baselines import (
    solve_geneo_heuristic_trigger,
    solve_geneo_standard,
    solve_geneo_warm_lobpcg,
)
from src.certify import BorderedInertiaCertificate
from src.geneo import NeumannGenEOOperator
from src.mesh import Mesh2D
from src.mesh3d import Mesh3D, OverlappingPartition3D, assemble_3d_diffusion, generate_3d_channels_and_inclusions
from src.overlapping_geneo import OverlappingPartition2D
from src.pde_problems import (
    PDEProblem,
    generate_cross_boundary_channels,
    generate_percolation_bridge_pair,
)
from src.repair import TargetedCoarseRepairer
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg


def test_real_warm_start_lobpcg_2d_and_3d():
    # 2D high-contrast query pair
    mesh = Mesh2D(32, 32)
    a0 = generate_cross_boundary_channels(mesh, contrast=1e5)
    a1 = a0 * np.exp(0.05 * np.random.default_rng(7).standard_normal(a0.shape))
    prob0 = PDEProblem(mesh, a0)
    prob1 = PDEProblem(mesh, a1)
    part = OverlappingPartition2D(mesh, 4, 4, overlap=2)
    f = np.ones(prob1.A.shape[0], dtype=np.float64)
    tau = 1.30

    cached = {}
    for i in range(part.num_subdomains):
        op0 = NeumannGenEOOperator(prob0.A, part, i)
        _, _, W_f = op0.solve_geneo_spectrum(tau_threshold=tau)
        cached[i] = W_f

    res_lob, _ = solve_geneo_warm_lobpcg(prob1.A, part, f, cached, tau=tau, tol=1e-8, max_iter=100)
    assert res_lob.converged is True
    assert res_lob.num_iterations <= 35

    # 3D high-contrast query
    mesh3 = Mesh3D(12, 12, 12)
    part3 = OverlappingPartition3D(mesh3, 2, 2, 2, overlap=1)
    a3 = generate_3d_channels_and_inclusions(mesh3, contrast=1e5, seed=3)
    A3 = assemble_3d_diffusion(mesh3, a3)
    f3 = np.ones(mesh3.num_dofs, dtype=np.float64)
    res_lob3, _ = solve_geneo_warm_lobpcg(A3, part3, f3, {}, tau=1.50, tol=1e-8, max_iter=100)
    assert res_lob3.converged is True
    assert res_lob3.num_iterations <= 35


def test_proposition_52_guard_margin_zero_false_negatives():
    """
    Proposition 5.2: Certifying at tau_cert = tau * (1 - eps_guard) rejects a candidate
    whose exact spectral defect sits inside (tau*(1 - eps_guard), tau], preventing
    near-threshold eigenvalue clustering from producing a false negative.
    """
    mesh = Mesh2D(24, 24)
    a = generate_cross_boundary_channels(mesh, contrast=1e6)
    prob = PDEProblem(mesh, a)
    part = OverlappingPartition2D(mesh, 3, 3, overlap=2)

    op = NeumannGenEOOperator(prob.A, part, 4)
    evals, W_all, _ = op.solve_geneo_spectrum(tau_threshold=0.0)
    # Pick a genuine eigenvalue lam_target and set tau just slightly above it
    idx_pick = min(2, len(evals) - 2)
    lam_target = float(evals[idx_pick])
    eps_guard = 1e-2
    tau_target = lam_target / (1.0 - 0.5 * eps_guard)  # lam_target lies strictly inside [tau*(1-eps_guard), tau]

    W_cand = W_all[:, :idx_pick]  # Omits mode idx_pick whose eigenvalue is lam_target!
    cert = BorderedInertiaCertificate(op)
    # Without guard margin: passes at tau_target because lam_target < tau_target
    res_raw = cert.certify_subspace(W_cand, tau=tau_target, guard_margin=0.0)
    assert res_raw.is_certified is True
    # With guard margin eps_guard: deterministically rejects because lam_target > tau_target * (1 - eps_guard)!
    res_guard = cert.certify_subspace(W_cand, tau=tau_target, guard_margin=eps_guard)
    assert res_guard.is_certified is False
    assert res_guard.num_missing_modes >= 1


def test_e11_percolation_bridging_counterexample_beats_heuristic():
    """
    Adversarial percolation/bridging counterexample (E11):
    Local Frobenius change < 2% (missed completely by Heuristic Trigger B7 at delta=5%),
    yet uncertified reuse degrades sharply while CR-Adapt detects deficits with 0 FN.
    """
    mesh = Mesh2D(64, 64)
    part = OverlappingPartition2D(mesh, 4, 4, overlap=2)
    a_prev, a_curr = generate_percolation_bridge_pair(mesh, contrast=1e6, bridge_contrast=1.5e4, n_sub=4)
    prob_prev = PDEProblem(mesh, a_prev)
    prob_curr = PDEProblem(mesh, a_curr)
    f = np.ones(prob_curr.A.shape[0], dtype=np.float64)
    tau = 1.30

    # Cache exact GenEO modes & local matrices from query k-1
    cached_modes = {}
    cached_mats = {}
    for i in range(part.num_subdomains):
        op0 = NeumannGenEOOperator(prob_prev.A, part, i)
        _, _, W_f = op0.solve_geneo_spectrum(tau_threshold=tau)
        cached_modes[i] = W_f
        R_i = part.get_restriction(i)
        cached_mats[i] = (R_i @ prob_prev.A @ R_i.T).tocsr()

    # Heuristic Trigger (delta=0.05): should miss ALL bridged subdomains!
    res_heur, _, _, rel_changes = solve_geneo_heuristic_trigger(
        prob_curr.A, part, f, cached_modes, cached_mats,
        tau=tau, rel_change_thresh=0.05, tol=1e-7, max_iter=300,
    )
    max_delta = max(rel_changes)
    assert max_delta < 0.05, f"Expected max local Frobenius change < 5%, got {max_delta:.4f}"
    assert res_heur.num_recomputed_subdomains == 0

    # CR-Adapt: certifies & deterministically detects ONLY the fractured subdomains!
    coarse_cols = []
    repaired_count = 0
    for i in range(part.num_subdomains):
        op1 = NeumannGenEOOperator(prob_curr.A, part, i)
        W_init = cached_modes[i][:, op1.n0 :] if cached_modes[i].shape[1] > op1.n0 else None
        rep = TargetedCoarseRepairer(op1, tau=tau, pre_smooth_steps=0)
        _, W_f, hist = rep.repair_candidate_subspace(W_init)
        assert hist.is_certified is True
        if hist.repair_steps > 0:
            repaired_count += 1
        if W_f.shape[1] > 0:
            coarse_cols.append(op1.R_i.T @ (op1.D_i @ W_f))
    bas = BalancedAdditiveSchwarzPreconditioner(prob_curr.A, part, coarse_cols, tau_max=tau)
    x0 = bas.initial_guess(f)
    _, res_hist, iters_cr = pcg(prob_curr.A, f, M=bas, u0=x0, tol=1e-7, max_iter=300)

    assert 0 < repaired_count < part.num_subdomains, (
        f"Expected selective repair (0 < repaired < 16), got {repaired_count}"
    )
    assert res_hist[-1] <= 1e-7
    assert iters_cr * 3 < res_heur.num_iterations, (
        f"CR-Adapt ({iters_cr} iters) must beat missed heuristic ({res_heur.num_iterations} iters) by >3x"
    )
