"""
tests/test_mesh3d.py - Unit Tests for 3D High-Contrast Diffusion, Lemma 3.2 (k_m <= 8),
and Sparse-PARDISO 3D Two-Level GenEO / CR-Adapt Preconditioning.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la

from src.geneo import NeumannGenEOOperator, verify_lemma_l1_energy_partition
from src.mesh3d import (
    Mesh3D,
    OverlappingPartition3D,
    assemble_3d_diffusion,
    generate_3d_channels_and_inclusions,
    generate_3d_topology_jump_sequence,
)
from src.repair import TargetedCoarseRepairer
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg


def test_3d_stiffness_is_spd_stieltjes():
    mesh = Mesh3D(8, 8, 8)
    a = generate_3d_channels_and_inclusions(mesh, contrast=1e5, seed=7)
    A = assemble_3d_diffusion(mesh, a)
    assert A.shape == (512, 512)
    # Symmetry
    assert (A - A.T).nnz == 0 or np.max(np.abs((A - A.T).data)) < 1e-12
    # Stieltjes: strictly positive diagonal, non-positive off-diagonals
    assert np.all(A.diagonal() > 0.0)
    A_off = A - np.diag(A.diagonal())
    assert np.all(A_off <= 1e-14)
    # SPD check
    evals = la.eigvalsh(A.toarray())
    assert evals[0] > 0.0


def test_3d_lemma_l1_energy_partition_bound():
    mesh = Mesh3D(10, 10, 10)
    a = generate_3d_channels_and_inclusions(mesh, contrast=1e6, seed=11)
    A = assemble_3d_diffusion(mesh, a)
    part = OverlappingPartition3D(mesh, 2, 2, 2, overlap=1)
    assert part.k_m == 8
    assert part.k_c == 8

    max_ratio, k_m, holds = verify_lemma_l1_energy_partition(A, part, matrix_type="neumann")
    assert holds is True
    assert max_ratio <= k_m + 1e-8


def test_3d_cradapt_sparse_pardiso_convergence_and_contrast_robustness():
    mesh = Mesh3D(14, 14, 14)  # 2,744 DOFs, 2x2x2=8 subdomains of size ~8^3=512 (> 400 -> sparse PARDISO!)
    part = OverlappingPartition3D(mesh, 2, 2, 2, overlap=1)
    f = np.ones(mesh.num_dofs, dtype=np.float64)
    tau = 1.50

    iters_by_gamma = {}
    for gamma in (1e2, 1e6):
        a = generate_3d_channels_and_inclusions(mesh, contrast=gamma, seed=42)
        A = assemble_3d_diffusion(mesh, a)
        coarse_cols = []
        used_sparse = False
        for i in range(part.num_subdomains):
            op = NeumannGenEOOperator(A, part, i)
            rep = TargetedCoarseRepairer(op, tau=tau, sparse_threshold=400)
            _, W_full, hist = rep.repair_candidate_subspace(None)
            assert hist.is_certified is True
            if rep.certificate._should_use_sparse():
                used_sparse = True
            if W_full.shape[1] > 0:
                coarse_cols.append(op.R_i.T @ (op.D_i @ W_full))
        assert used_sparse is True
        bas = BalancedAdditiveSchwarzPreconditioner(A, part, coarse_cols, tau_max=tau)
        x0 = bas.initial_guess(f)
        _, res_hist, iters = pcg(A, f, M=bas, u0=x0, tol=1e-8, max_iter=100)
        assert res_hist[-1] <= 1e-8
        iters_by_gamma[gamma] = iters

    # Contrast-independent 3D convergence (gamma=1e6 iterations close to gamma=1e2)
    assert iters_by_gamma[1e6] <= 30
    assert abs(iters_by_gamma[1e6] - iters_by_gamma[1e2]) <= 10


def test_3d_topology_jump_sequence_generator():
    mesh = Mesh3D(12, 12, 12)
    seq = generate_3d_topology_jump_sequence(mesh, n_steps=6, contrast=1e5, seed=99)
    assert len(seq) == 6
    assert seq[2][1] == "jump_bridge_1"
    assert seq[5][1] == "jump_bridge_2"
    # Verify bridge actually changes coefficient field cleanly
    assert np.max(np.abs(seq[2][0] - seq[1][0])) > 1e4
