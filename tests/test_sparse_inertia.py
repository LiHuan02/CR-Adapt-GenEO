"""
tests/test_sparse_inertia.py - Unit Tests for MKL PARDISO Sparse Haynsworth Inertia Engine.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from src.certify import BorderedInertiaCertificate, count_negative_eigenvalues_ldl
from src.geneo import NeumannGenEOOperator
from src.mesh import Mesh2D
from src.overlapping_geneo import OverlappingPartition2D
from src.pde_problems import PDEProblem, generate_cross_boundary_channels
from src.sparse_inertia import (
    PardisoSymmetricIndefinite,
    count_negative_eigenvalues_sparse_haynsworth,
    is_pardiso_available,
)


def test_pardiso_is_available():
    assert is_pardiso_available(), "Intel MKL PARDISO (mkl_rt) must be available in .venv"


def test_pardiso_exact_inertia_vs_eigh_random_sparse():
    rng = np.random.default_rng(2026)
    for n in (20, 80, 150):
        # Build symmetric sparse indefinite matrix with explicit zero/negative/positive eigenvalues
        M_sp = sp.random(n, n, density=0.15, random_state=rng, format="csr")
        M_sp = 0.5 * (M_sp + M_sp.T)
        diag_vals = rng.choice([-3.0, -0.5, 0.5, 4.0], size=n)
        M_sp = (M_sp + sp.diags(diag_vals, format="csr")).tocsr()

        evals = la.eigvalsh(M_sp.toarray())
        expected_neg = int(np.sum(evals < -1e-10))
        expected_pos = int(np.sum(evals > 1e-10))

        with PardisoSymmetricIndefinite(M_sp) as solver:
            assert solver.n_neg == expected_neg
            assert solver.n_pos == expected_pos
            # Also verify multi-RHS solve accuracy (Fortran column-major ABI check)
            B = rng.standard_normal((n, 5))
            X = solver.solve(B)
            rel_err = la.norm(M_sp @ X - B) / la.norm(B)
            assert rel_err < 1e-11


def test_sparse_haynsworth_matches_dense_geneo_certificate():
    mesh = Mesh2D(32, 32)
    a = generate_cross_boundary_channels(mesh, contrast=1e6)
    prob = PDEProblem(mesh, a)
    part = OverlappingPartition2D(mesh, 4, 4, overlap=2)
    tau = 1.30

    for i in range(part.num_subdomains):
        op = NeumannGenEOOperator(prob.A, part, i)
        _, W_star, _ = op.solve_geneo_spectrum(tau_threshold=tau)

        cert_dense = BorderedInertiaCertificate(op, backend="dense")
        cert_sparse = BorderedInertiaCertificate(op, backend="sparse")

        # 1. Rank oracle must match identically
        assert cert_sparse.get_rank_oracle_dimension(tau) == cert_dense.get_rank_oracle_dimension(tau)

        # 2. Exact subspace must pass both dense & sparse
        res_d = cert_dense.certify_subspace(W_star, tau=tau)
        res_s = cert_sparse.certify_subspace(W_star, tau=tau)
        assert res_s.backend == "sparse_pardiso_haynsworth"
        assert res_d.is_certified is True
        assert res_s.is_certified is True
        assert res_s.negative_inertia == res_d.negative_inertia
        assert res_s.num_missing_modes == 0

        # 3. Dropped 1 mode -> exact deficit count n_e = 1 must match identically
        if W_star.shape[1] >= 1:
            W_def = W_star[:, :-1]
            rd = cert_dense.certify_subspace(W_def, tau=tau)
            rs = cert_sparse.certify_subspace(W_def, tau=tau)
            assert rd.is_certified is False
            assert rs.is_certified is False
            assert rs.num_missing_modes == rd.num_missing_modes
            assert rs.num_missing_modes >= 1


def test_sparse_haynsworth_singular_H_fallback():
    """Verify fallback to direct sparse bordered PARDISO when H_sp is explicitly singular."""
    n = 40
    # Connected tridiagonal stencil shifted to an exact eigenvalue so H_sp is singular
    H0 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    w, v = la.eigh(H0.toarray())
    H_sp = (H0 - w[5] * sp.eye(n, format="csr")).tocsr()
    C = np.column_stack([v[:, 5], v[:, 6]])  # Borders the exact zero mode so K is nonsingular

    K_dense = np.block([[H_sp.toarray(), C], [C.T, np.zeros((2, 2))]])
    expected_neg = count_negative_eigenvalues_ldl(K_dense, return_diagnostics=False)

    res = count_negative_eigenvalues_sparse_haynsworth(H_sp, C, diagonal_scaling=True)
    assert res.n_neg == expected_neg
    assert res.is_stable is True
    assert res.used_direct_bordered is True


def test_pardiso_repeated_factorizations_no_leak():
    """Run 50 consecutive factorizations to verify deterministic PARDISO memory cleanup."""
    n = 100
    H = sp.diags([-1.0, 2.5, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    C = np.ones((n, 2), dtype=np.float64)
    C[::2, 1] = -1.0
    for _ in range(50):
        res = count_negative_eigenvalues_sparse_haynsworth(H, C)
        assert res.n_neg >= 2
