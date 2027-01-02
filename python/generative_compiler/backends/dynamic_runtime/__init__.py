"""Hardware-independent dynamic graph scheduling and workspace arena planning.

Provides backend-agnostic primitives extracted from the CUDA dynamic runtime so
CUDA, AMD HIP, Apple Metal, WebGPU, and CPU dynamic runtimes can share identical
multi-stream DAG coalescing/scheduling and symbolic first-fit workspace arena
packing without importing :mod:`generative_compiler.backends.cuda` or NumPy.
"""

from __future__ import annotations

from .arena_packer import (
    ALIGNMENT,
    DEFAULT_BASELINE_TIER1_BPU,
    DEFAULT_BASELINE_TIER2_BPU,
    DEFAULT_MIN_CUT_TIER1_BPU,
    DEFAULT_MIN_CUT_TIER2_BPU,
    MAX_INT64,
    MAX_UINT64,
    ArenaAllocationInterval,
    ArenaPackingResult,
    DynamicRematConfig,
    TargetWorkspacePolicy,
    WorkspaceBreakdown,
    WorkspaceBudgetExceededError,
    align_up,
    build_workspace_breakdown,
    normalize_bound_extents,
    pack_first_fit_intervals,
    validate_workspace_budget,
)
from .dag_schedule import (
    FP16_SCRATCH_RESOURCE,
    LOWP_SCRATCH_RESOURCE,
    DagOp,
    DagSchedule,
    coalesce_symbolic_dag_ops,
    effective_scratch_producer,
    prepare_coalesce_targets,
    remap_reordered_dag_ops,
    schedule_cuda_dag_lanes,
    schedule_dag_lanes,
    select_chunked_segments,
)

__all__ = [
    "ALIGNMENT",
    "DEFAULT_BASELINE_TIER1_BPU",
    "DEFAULT_BASELINE_TIER2_BPU",
    "DEFAULT_MIN_CUT_TIER1_BPU",
    "DEFAULT_MIN_CUT_TIER2_BPU",
    "FP16_SCRATCH_RESOURCE",
    "LOWP_SCRATCH_RESOURCE",
    "MAX_INT64",
    "MAX_UINT64",
    "ArenaAllocationInterval",
    "ArenaPackingResult",
    "DagOp",
    "DagSchedule",
    "DynamicRematConfig",
    "TargetWorkspacePolicy",
    "WorkspaceBreakdown",
    "WorkspaceBudgetExceededError",
    "align_up",
    "build_workspace_breakdown",
    "coalesce_symbolic_dag_ops",
    "effective_scratch_producer",
    "normalize_bound_extents",
    "pack_first_fit_intervals",
    "prepare_coalesce_targets",
    "remap_reordered_dag_ops",
    "schedule_cuda_dag_lanes",
    "schedule_dag_lanes",
    "select_chunked_segments",
    "validate_workspace_budget",
]
