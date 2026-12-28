"""Dynamic graph tracing, static-weight folding, and AOT CUDA/WASM export utilities
for atomistic MLIPs and graph-structured scientific potentials.
"""

from __future__ import annotations

from .array_api_trace import (
    ArrayApiTracer,
    TracedMlipProgram,
    _prune_ad_zero_branches,
    fold_static_weight_subgraphs,
)
from .optimizations import (
    CompiledResidentMlipMd,
    ConservativeAmpPlan,
    CsrNeighborList,
    RematerializedMultihopGradResult,
    RematerializedMultihopProgram,
    ResidentMlipMdBurstResult,
    ResidentMlipMdTrajectoryResult,
    SharedEdgeGeometry,
    TabulatedRadialResult,
    apply_conservative_amp_policy,
    build_dual_stream_short_long_program,
    build_edge_geometry_nodes,
    build_flash_neighbor_attention_program,
    build_mlip_energy_force_virial_program,
    build_rematerialized_multihop_program,
    build_resident_mlip_md_while_loop,
    build_shared_edge_geometry_program,
    compile_resident_mlip_md_graph,
    fit_hermite_cubic_table,
    morton_reorder_atoms,
    pack_csr_neighbors,
    tabulate_radial_mlp_program,
)
from .spec import MlipModelSpec

__all__ = [
    "ArrayApiTracer",
    "CompiledResidentMlipMd",
    "ConservativeAmpPlan",
    "CsrNeighborList",
    "MlipModelSpec",
    "RematerializedMultihopGradResult",
    "RematerializedMultihopProgram",
    "ResidentMlipMdBurstResult",
    "ResidentMlipMdTrajectoryResult",
    "SharedEdgeGeometry",
    "TabulatedRadialResult",
    "TracedMlipProgram",
    "_prune_ad_zero_branches",
    "apply_conservative_amp_policy",
    "build_dual_stream_short_long_program",
    "build_edge_geometry_nodes",
    "build_flash_neighbor_attention_program",
    "build_mlip_energy_force_virial_program",
    "build_rematerialized_multihop_program",
    "build_resident_mlip_md_while_loop",
    "build_shared_edge_geometry_program",
    "compile_resident_mlip_md_graph",
    "fit_hermite_cubic_table",
    "fold_static_weight_subgraphs",
    "morton_reorder_atoms",
    "pack_csr_neighbors",
    "tabulate_radial_mlp_program",
]
