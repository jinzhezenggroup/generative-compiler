"""Unified JAX-like dynamic multi-backend compiler facade for TensorIR programs.

Compiles *any* TensorIR :class:`~generative_compiler.tensor.program.Program`
(whether traced from DFT SCF, a dynamic-grid XC functional, coupled-cluster
equations, or an Array-API MLIP with reverse-mode AD) through the single shared
:func:`~generative_compiler.tensor.cuda_plan.plan_cuda` pipeline to:

- ``backend="cuda"``: zero-LibTorch native CUDA C++ (NodeLocal SMEM/``float4``
  fusion, CSR edge fusion, small-M WMMA + large-M cuBLAS GEMMs) + external
  ``weights.bin``.
- ``backend="cpu"``: portable C++17 / WASM-SIMD dynamic resident bundle +
  byte-identical ``weights.bin``.
- ``backend="webgpu"``: WGSL compute shaders + TypeScript runtime +
  byte-identical ``weights.bin``.
"""

from __future__ import annotations

import typing

from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)

from .contracts import (
    DynamicBackendName,
    GemmPrecisionMode,
    WeightStorageDtype,
)
from .cpu_resident_dynamic_emit import pack_cpu_resident_dynamic_bundle
from .cuda_plan import TensorSchedule, plan_cuda
from .cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
    pack_cuda_resident_dynamic_bundle,
)
from .dynamic_symbolic import DynamicAxisSpec
from .webgpu_emit import pack_webgpu_dynamic_bundle

if typing.TYPE_CHECKING:
    from pathlib import Path

    from .cpu_resident_emit import CpuResidentBundle
    from .cuda_workspace_budget import BudgetedDynamicCudaBundle
    from .program import Program
    from .webgpu_emit import WebGpuDynamicBundle

DEFAULT_DYNAMIC_SCHEDULE = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def compile_dynamic_program(
    program: Program,
    *,
    backend: DynamicBackendName = "cuda",
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] = (),
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: bool = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
) -> (
    CudaResidentDynamicBundle
    | BudgetedDynamicCudaBundle
    | CpuResidentBundle
    | WebGpuDynamicBundle
):
    """Plan and emit any TensorIR ``Program`` for CUDA, CPU/WASM, or WebGPU.

    Every domain (DFT SCF/XC, post-HF, geometry, MLIP) enters through the same
    TensorIR + :func:`plan_cuda` + backend emitter stack, sharing identical
    symbolic-axis propagation and ``weights.bin`` serialization.

    When ``workspace_budget_remat=True`` (opt-in, ``backend="cuda"`` only),
    returns a :class:`BudgetedDynamicCudaBundle` containing at most two
    deduplicated variants (``"baseline"`` and ``"min_cut"``) for runtime
    workspace-budget-driven selection.
    """
    if workspace_budget_remat:
        if backend != "cuda":
            raise ValueError(
                "workspace_budget_remat=True is supported only for backend='cuda'"
            )
        from .cuda_workspace_budget import compile_dynamic_cuda_budgeted

        return compile_dynamic_cuda_budgeted(
            program,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            weight_feeds=weight_feeds,
            index_target_symbols=index_target_symbols,
            target=target,
            schedule=schedule,
            max_bytes=max_bytes,
            gemm_precision=gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_source=extra_source,
            enable_csr_edge_fusion=enable_csr_edge_fusion,
            enable_node_local_fusion=enable_node_local_fusion,
            min_cut_tier1_bpu=min_cut_tier1_bpu,
            min_cut_tier2_bpu=min_cut_tier2_bpu,
        )
    resolved_target = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    dyn_axes = dict(dynamic_axes or {})
    weights = dict(weight_feeds or {})
    remat_spec = (
        (dyn_axes, tuple(symbol_order), index_target_symbols, str(gemm_precision))
        if backend == "cuda" and dyn_axes and symbol_order
        else None
    )
    plan = plan_cuda(
        program,
        resolved_target,
        max_bytes=max_bytes,
        schedule=schedule,
        dynamic_remat_spec=remat_spec,
    )

    if backend == "cuda":
        return pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=symbol_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            gemm_precision=gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_cuda=extra_source,
            enable_csr_edge_fusion=enable_csr_edge_fusion,
            enable_node_local_fusion=enable_node_local_fusion,
        )
    if backend == "cpu":
        return pack_cpu_resident_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=symbol_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_cpp=extra_source,
            out_dir=out_dir,
        )
    if backend == "webgpu":
        return pack_webgpu_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=symbol_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            out_dir=out_dir,
        )
    raise ValueError(
        f"unsupported dynamic backend {backend!r}; expected 'cuda', 'cpu', or 'webgpu'"
    )
