"""Structured Low-Level Tile / Loop IR (``low_ir``) package.

Provides an immutable, stdlib-only intermediate representation between
high-level ``TensorIR`` and concrete target emitters (CUDA C++, CPU C++17 /
OpenMP, and WebGPU WGSL), together with structural verification and composable
optimization passes (algebraic simplification, FMA contraction, LICM, CSE, DCE).
"""

from __future__ import annotations

import importlib
import typing

from .emit_cpp import emit_cpp_kernel, emit_cpp_module
from .emit_cuda import emit_cuda_kernel, emit_cuda_module
from .emit_wgsl import emit_wgsl_kernel, emit_wgsl_module
from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    Barrier,
    BarrierKind,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IntrinsicKind,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    LowIrModule,
    MathCall,
    MemSpace,
    ParallelKind,
    RawStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    SharedBuffer,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
    WarpReduce,
    WarpReduceOp,
    WhileLoop,
    expr_free_vars,
    expr_has_intrinsic,
    expr_read_buffers,
    is_float_type,
    is_int_type,
    kernel_is_spmd,
    map_expr,
    map_stmt_exprs,
    scalar_bytes,
    stmt_has_intrinsic,
    stmt_has_sync,
    tensor_dtype_to_low_ir,
)
from .lower_tensor import (
    LoweredBufferSpec,
    LoweredKernelCall,
    LoweredLowIrProgram,
    estimate_grid_elements,
    lower_tensor_program,
)
from .passes import (
    LowIrPassReport,
    eliminate_cse,
    eliminate_dead_code,
    hoist_loop_invariants,
    optimize_kernel,
    optimize_module,
    simplify_expr,
    simplify_kernel,
)
from .schedule import (
    ElementwiseSchedule,
    GemmSchedule,
    ReductionSchedule,
    ScheduleCandidate,
    ScheduleSelection,
    TargetBackend,
    TargetProfile,
    build_dynk_gemm_kernel,
    build_tiled_gemm_kernel,
    build_warp_reduction_kernel,
    enumerate_gemm_schedules,
    select_best_gemm_schedule,
)
from .verify import (
    LowIrKernelStats,
    LowIrVerificationError,
    verify_kernel,
    verify_module,
)

__all__ = [
    "Assign",
    "AsyncCopy",
    "AtomicAdd",
    "Barrier",
    "BarrierKind",
    "BinaryOp",
    "BufferParam",
    "CastOp",
    "Comment",
    "Const",
    "DeclVar",
    "ElementwiseSchedule",
    "Expr",
    "FmaOp",
    "ForLoop",
    "GemmSchedule",
    "IfStmt",
    "IntrinsicIdx",
    "IntrinsicKind",
    "KernelFunc",
    "KernelParam",
    "Let",
    "Load",
    "LowIrKernelStats",
    "LowIrModule",
    "LowIrPassReport",
    "LowIrVerificationError",
    "LoweredBufferSpec",
    "LoweredKernelCall",
    "LoweredLowIrProgram",
    "MathCall",
    "MemSpace",
    "ParallelKind",
    "RawStmt",
    "ReductionSchedule",
    "ScalarParam",
    "ScalarType",
    "ScheduleCandidate",
    "ScheduleSelection",
    "SelectOp",
    "SharedBuffer",
    "Stmt",
    "Store",
    "TargetBackend",
    "TargetProfile",
    "UnaryOp",
    "Var",
    "VectorLoad",
    "WarpReduce",
    "WarpReduceOp",
    "WhileLoop",
    "build_dynk_gemm_kernel",
    "build_tiled_gemm_kernel",
    "build_warp_reduction_kernel",
    "compile_dynamic_program_via_low_ir",
    "eliminate_cse",
    "eliminate_dead_code",
    "emit_cpp_kernel",
    "emit_cpp_module",
    "emit_cuda_kernel",
    "emit_cuda_module",
    "emit_wgsl_kernel",
    "emit_wgsl_module",
    "enumerate_gemm_schedules",
    "estimate_grid_elements",
    "expr_free_vars",
    "expr_has_intrinsic",
    "expr_read_buffers",
    "hoist_loop_invariants",
    "is_float_type",
    "is_int_type",
    "kernel_is_spmd",
    "lower_tensor_program",
    "map_expr",
    "map_stmt_exprs",
    "optimize_kernel",
    "optimize_module",
    "scalar_bytes",
    "select_best_gemm_schedule",
    "simplify_expr",
    "simplify_kernel",
    "stmt_has_intrinsic",
    "stmt_has_sync",
    "tensor_dtype_to_low_ir",
    "verify_kernel",
    "verify_module",
]

if typing.TYPE_CHECKING:
    from .dynamic_bridge import compile_dynamic_program_via_low_ir


def __getattr__(name: str) -> typing.Any:
    if name == "compile_dynamic_program_via_low_ir":
        mod = importlib.import_module(".dynamic_bridge", __name__)
        val = mod.compile_dynamic_program_via_low_ir
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
