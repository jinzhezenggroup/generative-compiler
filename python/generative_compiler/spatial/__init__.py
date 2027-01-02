"""Domain-agnostic 3D spatial point-cloud cutoff lowering and cluster-nonbonded utilities.

Exposes reusable spatial compiler passes and data structures independently of
domain-specific MLIP wrappers:

- **Spatial cutoff lowering & CSR cell lists** (:mod:`.cutoff_lowering`):
  :class:`AllPairsCutoffMatch`, :func:`detect_all_pairs_cutoff`,
  :func:`lower_all_pairs_to_edge_graph`, and :func:`build_spatial_cell_list_csr`
  (plus legacy aliases :func:`detect_all_pairs_spatial_cutoff` and
  :func:`lower_all_pairs_o_n2_to_o_n`).
- **8x8 cluster nonbonded planning & builders** (:mod:`.cluster_nonbonded`):
  :class:`SiteSpec`, :class:`ClusterNonbondedSpec`,
  :class:`ClusterNonbondedPlan`, :class:`ClusterNonbondedArtifact`,
  :func:`plan_cluster_nonbonded`, :func:`emit_cluster_nonbonded_cuda`, and
  :func:`compile_cluster_nonbonded_cuda_bundle`.
"""

from __future__ import annotations

from .cluster_nonbonded import (
    COULOMB_EV_ANG,
    ClusterNonbondedArtifact,
    ClusterNonbondedPlan,
    ClusterNonbondedSpec,
    SiteSpec,
    compile_cluster_nonbonded_cuda_bundle,
    emit_cluster_nonbonded_cuda,
    plan_cluster_nonbonded,
)
from .cutoff_lowering import (
    AllPairsCutoffMatch,
    build_spatial_cell_list_csr,
    detect_all_pairs_cutoff,
    detect_all_pairs_spatial_cutoff,
    lower_all_pairs_o_n2_to_o_n,
    lower_all_pairs_to_edge_graph,
)

__all__ = [
    "COULOMB_EV_ANG",
    "AllPairsCutoffMatch",
    "ClusterNonbondedArtifact",
    "ClusterNonbondedPlan",
    "ClusterNonbondedSpec",
    "SiteSpec",
    "build_spatial_cell_list_csr",
    "compile_cluster_nonbonded_cuda_bundle",
    "detect_all_pairs_cutoff",
    "detect_all_pairs_spatial_cutoff",
    "emit_cluster_nonbonded_cuda",
    "lower_all_pairs_o_n2_to_o_n",
    "lower_all_pairs_to_edge_graph",
    "plan_cluster_nonbonded",
]
