"""Backwards-compatible CUDA re-export facade for multi-stream DAG scheduling.

The canonical hardware-independent implementation lives in
:mod:`generative_compiler.backends.dynamic_runtime.dag_schedule`. This module
re-exports the exact same symbols so existing CUDA backend callers, tests, and
legacy ``generative_compiler.tensor.cuda_dag_schedule`` shims preserve full
object identity and API compatibility.
"""

from __future__ import annotations

from ..dynamic_runtime.dag_schedule import (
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
from ..dynamic_runtime.dag_schedule import (
    _default_hazard as _default_hazard,  # noqa: PLC0414
)
from ..dynamic_runtime.dag_schedule import (
    _resource_conflict as _resource_conflict,  # noqa: PLC0414
)

__all__ = [
    "FP16_SCRATCH_RESOURCE",
    "LOWP_SCRATCH_RESOURCE",
    "DagOp",
    "DagSchedule",
    "coalesce_symbolic_dag_ops",
    "effective_scratch_producer",
    "prepare_coalesce_targets",
    "remap_reordered_dag_ops",
    "schedule_cuda_dag_lanes",
    "schedule_dag_lanes",
    "select_chunked_segments",
]
