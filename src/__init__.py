"""
CR-Adapt: Inertia-Certified Reuse and Repair of GenEO Coarse Spaces
for Sequences of High-Contrast Elliptic and Elasticity Problems.
"""

import os

# Enforce single-threaded BLAS before NumPy/SciPy load OpenBLAS to avoid thread-pool
# spinlock contention on small subdomain matrices (typically n_i <= 1600).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from src.certify import (
    BorderedInertiaCertificate,
    InertiaCertificateResult,
    bordered_block_power_step,
    compute_subspace_principal_angle,
    count_negative_eigenvalues_ldl,
    evaluate_theorem_t5_predictor_bound,
    rump_verify_spd,
)
from src.elasticity import assemble_2d_elasticity_problem
from src.geneo import NeumannGenEOOperator, verify_lemma_l1_energy_partition
from src.mesh import CoarsePartition2D, Mesh2D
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
    generate_periodic_medium,
)
from src.repair import RepairHistory, TargetedCoarseRepairer
from src.sparse_inertia import (
    PardisoSPD,
    PardisoSymmetricIndefinite,
    count_negative_eigenvalues_sparse_haynsworth,
    is_pardiso_available,
)
from src.two_level_solver import BalancedAdditiveSchwarzPreconditioner, pcg, solve_pcg

__all__ = [
    "Mesh2D",
    "Mesh3D",
    "CoarsePartition2D",
    "OverlappingPartition2D",
    "OverlappingPartition3D",
    "PDEProblem",
    "assemble_3d_diffusion",
    "generate_periodic_medium",
    "generate_high_contrast_inclusions",
    "generate_cross_boundary_channels",
    "generate_lognormal_grf",
    "generate_percolation_bridge_pair",
    "generate_3d_channels_and_inclusions",
    "generate_3d_topology_jump_sequence",
    "assemble_2d_elasticity_problem",
    "NeumannGenEOOperator",
    "verify_lemma_l1_energy_partition",
    "BorderedInertiaCertificate",
    "InertiaCertificateResult",
    "count_negative_eigenvalues_ldl",
    "count_negative_eigenvalues_sparse_haynsworth",
    "PardisoSymmetricIndefinite",
    "PardisoSPD",
    "is_pardiso_available",
    "rump_verify_spd",
    "bordered_block_power_step",
    "compute_subspace_principal_angle",
    "evaluate_theorem_t5_predictor_bound",
    "TargetedCoarseRepairer",
    "RepairHistory",
    "BalancedAdditiveSchwarzPreconditioner",
    "pcg",
    "solve_pcg",
]
