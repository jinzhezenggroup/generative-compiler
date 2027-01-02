"""CUDA dynamic resident AOT, DAG scheduling, and workspace budgeting backend."""

from __future__ import annotations

from ...low_ir.emit_cuda import emit_cuda_kernel, emit_cuda_module
from ...tensor.cuda_dag_schedule import (
    DagOp,
    coalesce_symbolic_dag_ops,
    schedule_cuda_dag_lanes,
    select_chunked_segments,
)
from ...tensor.cuda_plan import TensorSchedule, plan_cuda
from ...tensor.cuda_resident_dynamic_emit import (
    SUPPORTED_GEMM_PRECISIONS,
    CudaResidentDynamicBundle,
    EvalChunkInfo,
    emit_cuda_resident_dynamic_source,
    pack_cuda_resident_dynamic_bundle,
)
from ...tensor.cuda_workspace_budget import (
    BudgetedDynamicCudaBundle,
    DynamicCudaWorkspaceEstimate,
    DynamicCudaWorkspaceLayout,
    DynamicRematConfig,
    WorkspaceBudgetExceededError,
    compile_dynamic_cuda_budgeted,
    estimate_dynamic_cuda_workspace,
    extract_dynamic_cuda_workspace_layout,
)
from ...tensor.export import CudaCompileOptions

__all__ = [
    "SUPPORTED_GEMM_PRECISIONS",
    "BudgetedDynamicCudaBundle",
    "CudaCompileOptions",
    "CudaResidentDynamicBundle",
    "DagOp",
    "DynamicCudaWorkspaceEstimate",
    "DynamicCudaWorkspaceLayout",
    "DynamicRematConfig",
    "EvalChunkInfo",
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
