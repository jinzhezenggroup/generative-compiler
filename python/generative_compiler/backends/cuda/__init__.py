"""CUDA dynamic resident AOT, DAG scheduling, and workspace budgeting backend."""

from __future__ import annotations

import importlib
import typing

from ...low_ir.emit_cuda import emit_cuda_kernel, emit_cuda_module
from ._cuda_dynamic.fusion_pipeline import (
    DynamicFusionPass,
    DynamicFusionPipeline,
    FusionCostEstimate,
    FusionPassConfig,
    PassDecision,
    RegionClaimConflictError,
    RegionClaimTable,
)
from .cuda_dag_schedule import (
    DagOp,
    coalesce_symbolic_dag_ops,
    schedule_cuda_dag_lanes,
    select_chunked_segments,
)
from .cuda_plan import TensorSchedule, plan_cuda
from .cuda_resident_dynamic_emit import (
    SUPPORTED_GEMM_PRECISIONS,
    CudaResidentDynamicBundle,
    EvalChunkInfo,
    emit_cuda_resident_dynamic_source,
    pack_cuda_resident_dynamic_bundle,
)
from .cuda_workspace_budget import (
    BudgetedDynamicCudaBundle,
    DynamicCudaWorkspaceEstimate,
    DynamicCudaWorkspaceLayout,
    DynamicRematConfig,
    WorkspaceBudgetExceededError,
    compile_dynamic_cuda_budgeted,
    estimate_dynamic_cuda_workspace,
    extract_dynamic_cuda_workspace_layout,
)

if typing.TYPE_CHECKING:
    from ...tensor.export import CudaCompileOptions


def __getattr__(name: str) -> typing.Any:
    if name == "CudaCompileOptions":
        val = importlib.import_module(
            "generative_compiler.tensor.export"
        ).CudaCompileOptions
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SUPPORTED_GEMM_PRECISIONS",
    "BudgetedDynamicCudaBundle",
    "CudaCompileOptions",
    "CudaResidentDynamicBundle",
    "DagOp",
    "DynamicCudaWorkspaceEstimate",
    "DynamicCudaWorkspaceLayout",
    "DynamicFusionPass",
    "DynamicFusionPipeline",
    "DynamicRematConfig",
    "EvalChunkInfo",
    "FusionCostEstimate",
    "FusionPassConfig",
    "PassDecision",
    "RegionClaimConflictError",
    "RegionClaimTable",
    "TensorSchedule",
    "WorkspaceBudgetExceededError",
    "coalesce_symbolic_dag_ops",
    "compile_dynamic_cuda_budgeted",
    "emit_cuda_kernel",
    "emit_cuda_module",
    "emit_cuda_resident_dynamic_source",
    "estimate_dynamic_cuda_workspace",
    "extract_dynamic_cuda_workspace_layout",
    "pack_cuda_resident_dynamic_bundle",
    "plan_cuda",
    "schedule_cuda_dag_lanes",
    "select_chunked_segments",
]
