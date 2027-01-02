"""Symbolic dynamic-extent native CUDA resident AOT emitter for planned TensorIR programs.

Sibling of :mod:`generative_compiler.tensor.cpu_resident_dynamic_emit` and
:mod:`generative_compiler.tensor.webgpu_emit`: compiles ANY dynamic-extent
:class:`TensorPlan` (such as an Array-API traced MLIP energy + reverse-mode AD
program with symbolic axes ``N`` and ``E``) into standalone zero-LibTorch CUDA
C++ source plus an external ``weights.bin`` sharing the exact byte layout of
the CPU/WASM and WebGPU emitters.

Key generic compiler passes
---------------------------
1. **Factorized CSR EdgeMapReduce / EdgeAdjoint fusion**
   (:mod:`generative_compiler.tensor.cuda_dynamic_edge_fusion`): eliminates
   multi-GB ``[E, C]`` HBM materialization and emits warp-cooperative
   ``EdgeWidth=8`` coalesced ``float4`` spline kernels with distributive-law
   per-source-type affine hoisting and deterministic 64-bit fixed-point atomic
   force scatter.
2. **Per-node subgraph fusion (``NodeLocal``)**:
   - Pure elementwise chains on uniform ``(N, W)`` shapes emit 128-bit
     vectorized ``float4`` register-fused kernels (zero SMEM, zero write-back).
   - General per-node contraction/gather/scatter/concat subgraphs emit
     ``NodeWidth=8`` warp-cooperative shared-memory kernels with greedy
     first-fit intra-region SMEM lifetime packing and ``__syncwarp()``
     synchronization (zero ``__syncthreads()``, zero HBM traffic for internal
     intermediates).
3. **Direct cuBLAS GEMM lowering**: large ``(N, K) @ (K, M)`` contractions
   lower to ``cublasGemmEx`` supporting ``fp32``, ``tf32``, and ``fp16``
   (``CUDA_R_16F`` with ``CUBLAS_COMPUTE_32F`` FP32 accumulation and
   pre-converted static FP16 weight shadow buffers).
4. **General standalone dynamic CUDA fallback**: every remaining TensorIR
   primitive (including warp/block-parallel FP64 scalar reductions and
   ``cubic_spline_1d``) lowers to exact dynamic-extent CUDA kernels so 100% of
   TensorIR programs compile cleanly.
"""

from __future__ import annotations

import dataclasses
import math
import typing
from fractions import Fraction

from ._cuda_dynamic.dag_chunk_emit import (
    DagChunkEmitContext,
    run_dag_coalesce_and_chunk,
)
from ._cuda_dynamic.dynk_prologue import (
    DynkPrologueContext,
    build_dynk_prologues,
)
from ._cuda_dynamic.fused_static_chain import (
    FusedStaticChainRegion,
    emit_fused_static_chain_helpers,
    match_fused_static_chains,
)
from ._cuda_dynamic.fusion_pipeline import (
    DynamicFusionPipeline,
    PassDecision,
    RegionClaimTable,
)
from ._cuda_dynamic.gemm_fusion_match import (
    GemmFusionMatchContext,
    match_gemm_fusions,
)
from ._cuda_dynamic.macro_tile_band import (
    select_receiver_band_segments,
)
from ._cuda_dynamic.manifest_builder import (
    ManifestBuildContext,
    assemble_cuda_source_and_manifest,
)
from ._cuda_dynamic.nodelocal_emit import (
    NodeLocalEmitContext,
)
from ._cuda_dynamic.nodelocal_receiver_csr import (
    ReceiverCsrBudget,
)
from ._cuda_dynamic.nodelocal_segment import (
    NodeLocalSegmentContext,
    segment_nodelocal_regions,
)
from ._cuda_dynamic.receiver_moment_csr import (
    ReceiverMomentBudget,
    emit_receiver_moment_bwd_kernel_and_launch,
    emit_receiver_moment_fwd_kernel_and_launch,
    match_receiver_moment_csr,
)
from ._cuda_dynamic.run_grouped_mma import (
    RunGroupedMmaBudget,
    RunGroupedSimtFp32Budget,
    emit_run_grouped_mma_helpers,
)
from ._cuda_dynamic.sparse_static_gemm import (
    SparseStaticGemmBudget,
    match_sparse_static_gemms,
)
from ._cuda_dynamic.step_emit import (
    StepEmitContext,
    emit_plan_steps,
)
from ._cuda_dynamic.tile_gemm_fusion import (
    TileCrossGemmRegion,
    emit_tile_cross_gemm_helpers,
    match_tile_cross_gemm_regions,
)
from ._cuda_dynamic.warp_matmul import (
    _compute_structural_sparsity_masks as _compute_structural_sparsity_masks,
)
from ._cuda_dynamic.warp_matmul import (
    _try_emit_warp_2d_matmul as _try_emit_warp_2d_matmul,
)
from ._cuda_dynamic.warp_matmul import (
    _try_emit_warp_sampled_contract as _try_emit_warp_sampled_contract,
)
from .cpu_resident_dynamic_emit import _uniform_constant_value
from .cpu_resident_emit import (
    _PREFIX_RE,
)
from .cuda_dag_schedule import (
    DagOp,
    coalesce_symbolic_dag_ops,
    select_chunked_segments,
)
from .cuda_dynamic_bilinear_scatter import (
    BilinearSplineScatterMatch,
    emit_bilinear_spline_scatter_bwd_call,
    emit_bilinear_spline_scatter_fwd_call,
    emit_bilinear_spline_scatter_kernels,
    match_bilinear_spline_scatter_regions,
)
from .cuda_dynamic_bss_inline_edge import (
    BssInlineEdgeMatch,
    emit_bss_inline_edge_kernels,
    match_bss_inline_edge_csr,
)
from .cuda_dynamic_edge_demat import (
    GeneralEdgeDematMatch,
    emit_general_edge_demat_kernels,
    match_general_edge_demat_csr,
)
from .cuda_dynamic_edge_fusion import (
    FactorizedCsrEdgeMatch,
    emit_factorized_csr_edge_kernels,
    match_factorized_csr_edge_regions,
)
from .cuda_dynamic_edge_gemm_csr import (
    EdgeGemmCsrDiagnostic,
    EdgeGemmCsrMatch,
    emit_edge_gemm_csr_kernels,
    match_edge_gemm_csr,
)
from .cuda_dynamic_mlp_fusion import (
    FusedFp32ForwardMlpMatch,
    FusedFp32MlpMatch,
    FusedMlpSelectionDecision,
    emit_fused_fp8_mlp_kernels,
    emit_fused_fp16_mlp_kernels,
    emit_fused_fp32_forward_mlp_kernels,
    emit_fused_fp32_mlp_kernels,
    emit_fused_fp32_tc_mlp_kernels,
    match_fused_fp32_forward_mlp_chain,
    match_fused_fp32_mlp_chain,
    select_fused_mlp_implementation,
)
from .cuda_plan import _index_table_values, aligned
from .cuda_resident_dynamic_expr import (
    _emit_device_read_expr as _emit_device_read_expr,
)
from .cuda_resident_dynamic_expr import (
    _emit_step_compute_stmt as _emit_step_compute_stmt,
)
from .cuda_resident_dynamic_plan import (
    CudaResidentDynamicBundle as CudaResidentDynamicBundle,
)
from .cuda_resident_dynamic_plan import (
    _BroadcastBatchedGemm as _BroadcastBatchedGemm,
)
from .cuda_resident_dynamic_plan import (
    _collect_virtual_deps as _collect_virtual_deps,
)
from .cuda_resident_dynamic_plan import (
    _cuda_cast as _cuda_cast,
)
from .cuda_resident_dynamic_plan import (
    _cuda_lit as _cuda_lit,
)
from .cuda_resident_dynamic_plan import (
    _cuda_sym_coord as _cuda_sym_coord,
)
from .cuda_resident_dynamic_plan import (
    _cuda_sym_expr as _cuda_sym_expr,
)
from .cuda_resident_dynamic_plan import (
    _cuda_sym_flat as _cuda_sym_flat,
)
from .cuda_resident_dynamic_plan import (
    _emit_cuda_rational_power as _emit_cuda_rational_power,
)
from .cuda_resident_dynamic_plan import (
    _find_region_structural_cse as _find_region_structural_cse,
)
from .cuda_resident_dynamic_plan import (
    _hbm_node_offset_expr as _hbm_node_offset_expr,
)
from .cuda_resident_dynamic_plan import (
    _is_cublas_gemm_step as _is_cublas_gemm_step,
)
from .cuda_resident_dynamic_plan import (
    _is_node_local_step as _is_node_local_step,
)
from .cuda_resident_dynamic_plan import (
    _is_order_preserving_transpose as _is_order_preserving_transpose,
)
from .cuda_resident_dynamic_plan import (
    _is_pure_vec_ew_step as _is_pure_vec_ew_step,
)
from .cuda_resident_dynamic_plan import (
    _leading_sym_axis as _leading_sym_axis,
)
from .cuda_resident_dynamic_plan import (
    _local_eff_shape as _local_eff_shape,
)
from .cuda_resident_dynamic_plan import (
    _match_broadcast_batched_gemm as _match_broadcast_batched_gemm,
)
from .cuda_resident_dynamic_plan import (
    _match_run_grouped_batched_gemm as _match_run_grouped_batched_gemm,
)
from .cuda_resident_dynamic_plan import (
    _NodeLocalRegion as _NodeLocalRegion,
)
from .cuda_resident_dynamic_plan import (
    _nonlead_sym_layout as _nonlead_sym_layout,
)
from .cuda_resident_dynamic_plan import (
    _pack_smem_intervals as _pack_smem_intervals,
)
from .cuda_resident_dynamic_plan import (
    _plan_node_local_regions as _plan_node_local_regions,
)
from .cuda_resident_dynamic_plan import (
    _RunGroupedBatchedGemm as _RunGroupedBatchedGemm,
)
from .cuda_resident_dynamic_plan import (
    _simplify_reg_array_subscripts as _simplify_reg_array_subscripts,
)
from .cuda_resident_dynamic_plan import (
    _single_sym_axis as _single_sym_axis,
)
from .cuda_resident_dynamic_plan import (
    infer_dynamic_symbol_roles as infer_dynamic_symbol_roles,
)
from .dynamic_remat import _compute_phases
from .dynamic_symbolic import (
    DynamicAxisSpec,
    SymDim,
    _gemm_sym_dims,
    _pack_static_arena,
    _sym_product,
    pack_dynamic_weights_blob,
    propagate_symbolic_shapes,
)
from .static_support import (
    analyze_plan_static_support,
)

SUPPORTED_GEMM_PRECISIONS: tuple[str, ...] = (
    "fp64",
    "fp32",
    "fp32_native",
    "tf32",
    "fp16",
    "fp16_fast",
    "bf16",
    "fp8",
)


@dataclasses.dataclass(frozen=True)
class EvalChunkInfo:
    """Explicit symbolic-axis chunking metadata attached to one lowered eval op."""

    chunk_sym: str | None = None
    chunk_kind: str = "none"
    pre_zero_stmt: str = ""
    chunk_stmt: str = ""
    mode1_band_stmt: str = ""
    mode2_chunk_stmt: str = ""
    is_dst_csr_reduction: bool = False
    is_pointwise_node_op: bool = False
    reads_dst_only_node_slots: frozenset[int] = frozenset()
    reads_non_dst_node_slots: frozenset[int] = frozenset()


def emit_cuda_resident_dynamic_source(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    static_input_names: typing.Iterable[str] = (),
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    gemm_precision: str = "fp32",
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cuda: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
) -> tuple[str, dict[str, typing.Any]]:
    """Emit standalone zero-LibTorch dynamic-extent CUDA C++ source and layout manifest."""
    if not _PREFIX_RE.match(prefix):
        raise ValueError("CUDA resident symbol prefix must be empty or a C identifier")
    if gemm_precision not in SUPPORTED_GEMM_PRECISIONS:
        raise ValueError(
            "gemm_precision must be 'fp64', 'fp32', 'fp32_native', 'tf32', 'fp16', 'fp16_fast', 'bf16', or 'fp8'"
        )
    use_fp16_gemm = gemm_precision in ("fp16", "fp16_fast")
    use_bf16_gemm = gemm_precision in ("bf16", "fp8")
    use_lowp_gemm = use_fp16_gemm or use_bf16_gemm
    lowp_ty = "__nv_bfloat16" if use_bf16_gemm else "__half"
    lowp_ty2 = "__nv_bfloat162" if use_bf16_gemm else "__half2"
    lowp_cuda_ty = "CUDA_R_16BF" if use_bf16_gemm else "CUDA_R_16F"
    lowp_f_to_1 = "__float2bfloat16" if use_bf16_gemm else "__float2half_rn"
    lowp_1_to_f = "__bfloat162float" if use_bf16_gemm else "__half2float"
    lowp_f2_to_2 = "__float22bfloat162_rn" if use_bf16_gemm else "__float22half2_rn"
    lowp_2_to_f2 = "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
    lowp_cast_kname = (
        f"{prefix}cast_f32_to_bf16_vec"
        if use_bf16_gemm
        else f"{prefix}cast_f32_to_f16_vec"
    )
    if weight_storage_dtype not in ("float32", "float16", "float64"):
        raise ValueError(
            "weight_storage_dtype must be 'float32', 'float16', or 'float64'"
        )
    for step in plan.steps:
        if (
            not step.virtual
            and step.layout is not None
            and not step.layout.is_c_contiguous
        ):
            raise ValueError(
                "dynamic CUDA resident emitter requires C-contiguous layouts"
            )

    static_names = frozenset(static_input_names)
    sym_order = tuple(symbol_order)
    sym_ids = {s: idx for idx, s in enumerate(sym_order)}
    sym_shapes, trace_extents = propagate_symbolic_shapes(
        plan,
        dynamic_axes,
        sym_order,
        index_target_symbols=index_target_symbols,
    )
    sym_roles = infer_dynamic_symbol_roles(plan, sym_shapes, sym_order)
    row_sym = sym_roles.primary_row_sym
    edge_sym = sym_roles.scatter_src_sym
    has_row_edge = row_sym is not None and edge_sym is not None

    output_step_set = {idx for _, idx in plan.outputs}
    # Keep public output steps materialized in static/dynamic arenas rather than
    # folding them into scalar literals, so callers always read valid storage.
    uniform_constants: dict[int, typing.Any] = {}

    def _is_unif_zero(ch: int) -> bool:
        if ch not in uniform_constants:
            return False
        uv = uniform_constants[ch]
        return uv == (0, 1) or uv == 0 or uv == 0.0

    _STANDALONE_EXTRA_OPS = frozenset(
        (
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
            "prng_uniform",
            "prng_normal",
            "conv_nd",
            "conv_nd_transpose",
        )
    )
    extra_ptr_inputs = {
        ch
        for st in plan.steps
        if st.node.op in _STANDALONE_EXTRA_OPS
        for ch in st.inputs
    }

    def _unif_as_frac(ch: int) -> Fraction | None:
        if ch not in uniform_constants:
            return None
        uv = uniform_constants[ch]
        if isinstance(uv, tuple) and len(uv) == 2:
            return Fraction(int(uv[0]), int(uv[1]))
        if isinstance(uv, bool):
            return None
        if isinstance(uv, int):
            return Fraction(uv, 1)
        return None

    def _store_unif_frac(step_idx: int, frac_val: Fraction, dtype_s: str) -> None:
        if frac_val.denominator > 10**12:
            return
        if dtype_s == "int64":
            if frac_val.denominator == 1:
                uniform_constants[step_idx] = int(frac_val.numerator)
        elif dtype_s in ("float32", "float64"):
            uniform_constants[step_idx] = (
                int(frac_val.numerator),
                int(frac_val.denominator),
            )

    for i, step in enumerate(plan.steps):
        if i in output_step_set or i in extra_ptr_inputs:
            continue
        op_i = step.node.op
        if op_i == "constant":
            is_unif, val = _uniform_constant_value(step.node)
            if is_unif:
                uniform_constants[i] = val
        elif op_i in (
            "reshape",
            "broadcast",
            "transpose",
            "slice",
            "stop_gradient",
            "gather",
            "indexed_gather",
        ):
            if step.inputs and step.inputs[0] in uniform_constants:
                uniform_constants[i] = uniform_constants[step.inputs[0]]
        elif op_i == "add":
            # Fold constant linear combinations (including dead all-zero AD
            # sums and `0.0 + 1.0` masks) into exact uniform scalar literals.
            coeffs = step.node.attrs["coefficients"]
            if all(
                cf == (0, 1) or _is_unif_zero(ch)
                for ch, cf in zip(step.inputs, coeffs, strict=True)
            ):
                uniform_constants[i] = (0, 1)
            else:
                acc_f = Fraction(0, 1)
                all_f = True
                for ch, cf in zip(step.inputs, coeffs, strict=True):
                    if cf == (0, 1) or _is_unif_zero(ch):
                        continue
                    fv = _unif_as_frac(ch)
                    if fv is None:
                        all_f = False
                        break
                    acc_f += fv * Fraction(int(cf[0]), int(cf[1]))
                if all_f:
                    _store_unif_frac(i, acc_f, step.node.spec.dtype)
        elif op_i == "multiply":
            if any(_is_unif_zero(ch) for ch in step.inputs):
                uniform_constants[i] = (0, 1)
            else:
                acc_m = Fraction(1, 1)
                all_m = True
                for ch in step.inputs:
                    fv = _unif_as_frac(ch)
                    if fv is None:
                        all_m = False
                        break
                    acc_m *= fv
                if all_m and step.inputs:
                    _store_unif_frac(i, acc_m, step.node.spec.dtype)
        elif op_i == "einsum":
            if step.node.attrs.get("coefficient") == (0, 1) or any(
                _is_unif_zero(ch) for ch in step.inputs
            ):
                uniform_constants[i] = (0, 1)
        elif op_i == "reduce" and step.inputs:
            ch_r = step.inputs[0]
            if _is_unif_zero(ch_r):
                uniform_constants[i] = (0, 1)
            elif ch_r in uniform_constants:
                src_sh_r = sym_shapes[ch_r]
                red_axes_r = tuple(step.node.attrs["axes"])
                if all(src_sh_r[ax].is_static for ax in red_axes_r):
                    red_prod_r = 1
                    for ax in red_axes_r:
                        red_prod_r *= int(src_sh_r[ax].factor)
                    red_op_r = str(step.node.attrs.get("op", "sum"))
                    if red_op_r == "sum":
                        fv = _unif_as_frac(ch_r)
                        if fv is not None:
                            _store_unif_frac(i, fv * red_prod_r, step.node.spec.dtype)
                    elif red_op_r in ("max", "min") and red_prod_r > 0:
                        uniform_constants[i] = uniform_constants[ch_r]
        elif (
            op_i == "runtime_indexed_scatter_add"
            and step.inputs
            and _is_unif_zero(step.inputs[0])
        ):
            uniform_constants[i] = (0, 1)
        elif op_i == "scatter_add":
            positions_sa = step.node.attrs.get("positions", ())
            if not positions_sa or (step.inputs and _is_unif_zero(step.inputs[0])):
                uniform_constants[i] = (0, 1)
        elif op_i == "concat" and step.inputs:
            if all(_is_unif_zero(ch) for ch in step.inputs):
                uniform_constants[i] = (0, 1)
            elif all(ch in uniform_constants for ch in step.inputs):
                u0_c = uniform_constants[step.inputs[0]]
                if all(uniform_constants[ch] == u0_c for ch in step.inputs[1:]):
                    uniform_constants[i] = u0_c
        elif op_i == "where" and len(step.inputs) == 3:
            c_w, t_w, f_w = step.inputs
            if _is_unif_zero(t_w) and _is_unif_zero(f_w):
                uniform_constants[i] = (0, 1)
            elif (
                t_w in uniform_constants
                and f_w in uniform_constants
                and uniform_constants[t_w] == uniform_constants[f_w]
            ):
                uniform_constants[i] = uniform_constants[t_w]
            elif c_w in uniform_constants and isinstance(uniform_constants[c_w], bool):
                chosen_w = t_w if uniform_constants[c_w] else f_w
                if chosen_w in uniform_constants:
                    uniform_constants[i] = uniform_constants[chosen_w]
        elif op_i == "scaled_bilinear" and len(step.inputs) == 6:
            z01_sb = _is_unif_zero(step.inputs[0]) or _is_unif_zero(step.inputs[1])
            z23_sb = _is_unif_zero(step.inputs[2]) or _is_unif_zero(step.inputs[3])
            if z01_sb and z23_sb:
                uniform_constants[i] = (0, 1)
        elif op_i == "cast" and step.inputs and step.inputs[0] in uniform_constants:
            src_u = uniform_constants[step.inputs[0]]
            dst_dt = step.node.spec.dtype
            if dst_dt == "bool":
                if isinstance(src_u, bool):
                    uniform_constants[i] = src_u
                elif _is_unif_zero(step.inputs[0]):
                    uniform_constants[i] = False
            elif dst_dt in ("float32", "float64", "int64"):
                fv_c = _unif_as_frac(step.inputs[0])
                if fv_c is not None:
                    _store_unif_frac(i, fv_c, dst_dt)
        elif (
            op_i == "runtime_indexed_select"
            and step.inputs
            and step.inputs[0] in uniform_constants
        ):
            uniform_constants[i] = uniform_constants[step.inputs[0]]

    # Identify dynamic N-axis steps that do NOT depend on any dynamic input
    # (e.g. broadcast(1.0) @ W_out = identical [W] vector for every atom) and hoist
    # them into static_arena (1 KB L1-cached instead of 67 MB HBM!).
    # Identify steps whose values depend on dynamic runtime inputs or runtime
    # symbolic extents (e.g. reducing/contracting over a symbolic axis of a
    # broadcast weight) so they are never evaluated at load time with sym=0 or
    # hoisted into load-time static_arena slots.
    def _depends_on_sym_extent(step_idx: int) -> bool:
        st = plan.steps[step_idx]
        op = st.node.op
        out_sym = sym_shapes[step_idx]
        if op == "reduce":
            src_sym = sym_shapes[st.inputs[0]]
            return any(not src_sym[ax].is_static for ax in st.node.attrs["axes"])
        if op in ("einsum", "grouped_einsum"):
            out_labels = set(st.node.attrs["output"])
            for ch, lbls in zip(st.inputs, st.node.attrs["labels"], strict=True):
                ch_sym = sym_shapes[ch]
                for ax, lbl in enumerate(lbls):
                    if lbl not in out_labels and not ch_sym[ax].is_static:
                        return True
            return False
        if op in (
            "segment_sum",
            "runtime_segment_sum",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
        ):
            return any(not _sym_product(sym_shapes[ch]).is_static for ch in st.inputs)
        if op == "concat":
            ax_c = st.node.attrs["axis"]
            return any(not sym_shapes[ch][ax_c].is_static for ch in st.inputs)
        if op == "reshape":
            in_sym = sym_shapes[st.inputs[0]]
            # A trailing reshape (sym, *static_in) -> (sym, *static_out) is per-row invariant.
            if (
                in_sym
                and out_sym
                and in_sym[0] == out_sym[0]
                and all(d.is_static for d in in_sym[1:])
                and all(d.is_static for d in out_sym[1:])
            ):
                return False
            return any(not _sym_product(sym_shapes[ch]).is_static for ch in st.inputs)
        if op == "slice":
            in_sym = sym_shapes[st.inputs[0]]
            return any(
                not in_sym[ax].is_static and out_sym[ax] != in_sym[ax]
                for ax in range(len(in_sym))
            )
        if op in ("gather", "scatter_add", "indexed_gather"):
            ax_op = st.node.attrs["axis"]
            return not sym_shapes[st.inputs[0]][ax_op].is_static
        return False

    depends_on_runtime_input: list[bool] = [False] * len(plan.steps)
    for i, step in enumerate(plan.steps):
        if step.node.op == "input":
            depends_on_runtime_input[i] = step.node.attrs["name"] not in static_names
        else:
            depends_on_runtime_input[i] = any(
                depends_on_runtime_input[ch] for ch in step.inputs
            ) or _depends_on_sym_extent(i)
    depends_on_dyn_input: list[bool] = list(depends_on_runtime_input)

    # Never compact a step (or its downstream consumers) into a 1-node static_arena
    # slot or hoist it to load-time if any consumer gathers from it via
    # runtime_indexed_select (whose generated code indexes axis 0 by [0, N)).
    indexed_select_tables: set[int] = set()
    for st in plan.steps:
        if st.node.op == "runtime_indexed_select" and st.inputs:
            tbl = st.inputs[0]
            if not _sym_product(sym_shapes[tbl]).is_static:
                indexed_select_tables.add(tbl)
                for v_dep in _collect_virtual_deps(plan, tbl):
                    indexed_select_tables.add(v_dep)
    if indexed_select_tables:
        for i, step in enumerate(plan.steps):
            if (
                i in indexed_select_tables
                or step.node.op in _STANDALONE_EXTRA_OPS
                or any(depends_on_dyn_input[ch] for ch in step.inputs)
            ):
                depends_on_dyn_input[i] = True

    node_invariant_widths: dict[int, int] = {}
    for i, step in enumerate(plan.steps):
        if (
            not step.virtual
            and i not in uniform_constants
            and i not in output_step_set
            and step.node.op not in ("input", "constant")
            and not depends_on_dyn_input[i]
            and sym_shapes[i]
            and row_sym is not None
            and sym_shapes[i][0].sym == row_sym
            and sym_shapes[i][0].factor == 1
            and all(d.is_static for d in sym_shapes[i][1:])
        ):
            w_inv = int(_sym_product(sym_shapes[i][1:]).factor)
            if w_inv <= 4096:
                node_invariant_widths[i] = w_inv

    is_dynamic_step: list[bool] = [
        (not _sym_product(s).is_static)
        and (i not in uniform_constants)
        and (i not in node_invariant_widths)
        for i, s in enumerate(sym_shapes)
    ]
    # Steps whose value depends transitively on any dynamic-extent tensor or sym extent.
    # Static-shape steps with `depends_on_dyn_shape == False` depend solely on static
    # constants and trainable parameters and execute once per eval (never inside chunks).
    depends_on_dyn_shape: list[bool] = [False] * len(plan.steps)
    for i, step in enumerate(plan.steps):
        depends_on_dyn_shape[i] = (
            is_dynamic_step[i]
            or _depends_on_sym_extent(i)
            or any(depends_on_dyn_shape[ch] for ch in step.inputs)
        )

    # Compile-time evaluate small static-only float32 tensors (<= 4096 elems, e.g.
    # sparse Clebsch-Gordan / spherical-coupling matrices) so NodeLocal contractions
    # can skip exact-zero entries and eliminate wasted dense FMA loops & __ldg traffic.
    static_const_values: dict[int, typing.Any] = {}
    if weight_feeds:
        import numpy as np  # noqa: TID251

        for i, st in enumerate(plan.steps):
            if is_dynamic_step[i] or depends_on_dyn_input[i]:
                continue
            if not _sym_product(sym_shapes[i]).is_static:
                continue
            sz_i = int(_sym_product(sym_shapes[i]).factor)
            if sz_i <= 0 or sz_i > 4096:
                continue
            nd = st.node
            op_i = nd.op
            try:
                if op_i == "input":
                    nm = nd.attrs.get("name", "")
                    if nm in weight_feeds:
                        arr = np.asarray(weight_feeds[nm], dtype=np.float32)
                        if arr.size == sz_i:
                            static_const_values[i] = arr.reshape(
                                tuple(int(d.factor) for d in sym_shapes[i])
                            )
                elif op_i == "constant":
                    v = nd.attrs.get("value")
                    if v is not None:
                        arr = np.asarray(v, dtype=np.float32)
                        if arr.size == sz_i:
                            static_const_values[i] = arr.reshape(
                                tuple(int(d.factor) for d in sym_shapes[i])
                            )
                elif all(ch in static_const_values for ch in st.inputs):
                    in_arrs = [static_const_values[ch] for ch in st.inputs]
                    out_sh = tuple(int(d.factor) for d in sym_shapes[i])
                    if op_i in ("reshape", "stop_gradient"):
                        static_const_values[i] = in_arrs[0].reshape(out_sh)
                    elif op_i == "transpose":
                        static_const_values[i] = np.transpose(
                            in_arrs[0], nd.attrs["axes"]
                        ).copy()
                    elif op_i == "slice":
                        sl = tuple(
                            slice(int(st_a), int(en_a))
                            for st_a, en_a in nd.attrs["ranges"]
                        )
                        static_const_values[i] = in_arrs[0][sl].copy()
                    elif op_i == "broadcast":
                        static_const_values[i] = np.broadcast_to(
                            in_arrs[0], out_sh
                        ).copy()
                    elif op_i == "concat":
                        static_const_values[i] = np.concatenate(
                            in_arrs, axis=int(nd.attrs["axis"])
                        )
                    elif op_i == "neg":
                        static_const_values[i] = -in_arrs[0]
                    elif op_i == "scale":
                        num, den = nd.attrs["factor"]
                        static_const_values[i] = in_arrs[0] * np.float32(num / den)
                    elif op_i == "multiply":
                        static_const_values[i] = in_arrs[0] * in_arrs[1]
                    elif op_i == "add":
                        acc = np.zeros(out_sh, dtype=np.float32)
                        for a_in, (num, den) in zip(
                            in_arrs, nd.attrs["coefficients"], strict=True
                        ):
                            acc = acc + a_in * np.float32(num / den)
                        static_const_values[i] = acc
                    elif op_i == "gather":
                        pos = [int(p) for p in nd.attrs["positions"]]
                        static_const_values[i] = np.take(
                            in_arrs[0], pos, axis=int(nd.attrs["axis"])
                        )
            except (ValueError, KeyError, IndexError, TypeError):
                # Best-effort compile-time constant folding for static sparsity detection.
                continue

    static_support_map, struct_sparsity_masks, demand_sparsity_masks = (
        analyze_plan_static_support(
            plan, sym_shapes, depends_on_runtime_input, weight_feeds, output_step_set
        )
    )

    pinned_load_time_static = frozenset(
        i
        for i, st in enumerate(plan.steps)
        if not st.virtual
        and not is_dynamic_step[i]
        and i not in uniform_constants
        and not depends_on_dyn_input[i]
    )
    static_offsets, table_offsets, static_arena_bytes = _pack_static_arena(
        plan,
        is_dynamic_step,
        uniform_constants,
        pinned_static_steps=pinned_load_time_static,
    )
    # Allocate compact 1-node slots at the tail of static_arena for node-invariant tensors
    # without altering any constant/weight offsets or weights.bin bytes.
    for i, w_inv in sorted(node_invariant_widths.items()):
        if i not in static_offsets:
            static_arena_bytes = (static_arena_bytes + 15) & ~15
            static_offsets[i] = static_arena_bytes
            static_arena_bytes += w_inv * int(plan.steps[i].node.spec.itemsize)
    static_arena_bytes = (static_arena_bytes + 15) & ~15
    # Static-shape buffers written at runtime during cuda_eval (e.g. global
    # pooled graph heads, scalar reductions, and their reverse-AD gradients).
    # They must never use non-coherent __ldg() reads and must participate in
    # 4-stream CUDA DAG RAW/WAR/WAW hazard tracking.
    mutable_static_steps: frozenset[int] = frozenset(
        i
        for i in static_offsets
        if i not in pinned_load_time_static and depends_on_dyn_input[i]
    )

    def _is_immutable_load_time_static(step_idx: int) -> bool:
        """Return True iff ``step_idx`` is an immutable load-time weight/constant.

        Trainable/mutable runtime-supplied parameters (absent from ``static_names``
        or marked ``differentiable=True``) must never be packed into load-time
        device arenas such as ``csr_spline_arena`` or ``mlp_wt_arena``.
        """
        return (
            step_idx in static_offsets
            and not depends_on_runtime_input[step_idx]
            and not plan.steps[step_idx].node.spec.differentiable
        )

    # 1. Detect factorized CSR edge fusion (edge_sym->row_sym forward + reverse).
    csr_match: FactorizedCsrEdgeMatch | None = None
    if enable_csr_edge_fusion and has_row_edge:
        assert row_sym is not None and edge_sym is not None
        cand_csr = match_factorized_csr_edge_regions(
            plan, sym_shapes, row_sym=row_sym, edge_sym=edge_sym
        )
        if cand_csr is not None:
            csr_table_steps = [
                cand_csr.spline_coeffs_step,
                cand_csr.scale_table_step,
                cand_csr.shift_table_step,
            ]
            if cand_csr.mix_table_step is not None:
                csr_table_steps.append(cand_csr.mix_table_step)
            if all(_is_immutable_load_time_static(s) for s in csr_table_steps):
                csr_match = cand_csr
    csr_absorbed = csr_match.absorbed_steps if csr_match is not None else frozenset()

    # 1b. Detect generic bilinear-spline edge scatter/gather regions (MACE, SeA,
    #     NequIP, SevenNet, etc.) whenever full DPA4-style CSR fusion did not absorb them.
    bss_matches: list[BilinearSplineScatterMatch] = []
    if enable_csr_edge_fusion and has_row_edge:
        assert row_sym is not None and edge_sym is not None
        bss_matches = match_bilinear_spline_scatter_regions(
            plan,
            sym_shapes,
            excluded_steps=csr_absorbed,
            uniform_constants=uniform_constants,
            row_sym=row_sym,
            edge_sym=edge_sym,
        )
    bss_inline_match: BssInlineEdgeMatch | None = None
    if csr_match is None and len(bss_matches) == 1:
        assert edge_sym is not None
        bss_inline_match = match_bss_inline_edge_csr(
            plan,
            sym_shapes,
            bss_matches[0],
            weight_feeds=weight_feeds or {},
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            edge_sym=edge_sym,
        )
    if bss_inline_match is None:
        # Standalone BSS keeps M accumulators in per-thread registers and smem_b[M]
        # loaded by tid < M; restrict fallback standalone BSS to M <= 32.
        bss_matches = [m for m in bss_matches if m.n_m <= 32]

    # 1c. Pass 3: General E-axis dematerialization & symbolic rematerialization for
    #     arbitrary non-BSS edge-update + scatter graphs (Morse/Yukawa/LJ/SchNet-style),
    #     plus Issue #78 fused small static-weight per-edge GEMM + CSR reduction (+ VJP).
    edge_demat_match: GeneralEdgeDematMatch | None = None
    edge_gemm_csr_match: EdgeGemmCsrMatch | None = None
    edge_gemm_csr_diag: EdgeGemmCsrDiagnostic | None = None
    if (
        enable_csr_edge_fusion
        and csr_match is None
        and bss_inline_match is None
        and not bss_matches
        and has_row_edge
        and row_sym is not None
        and edge_sym is not None
    ):
        edge_gemm_csr_match, edge_gemm_csr_diag = match_edge_gemm_csr(
            plan,
            sym_shapes,
            excluded_steps=csr_absorbed,
            static_names=static_names,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            mutable_static_steps=mutable_static_steps,
            trace_extents=trace_extents,
            row_sym=row_sym,
            edge_sym=edge_sym,
            canonical_dst_idx_step=sym_roles.canonical_dst_idx_step,
        )
        # Run general multi-scatter / spline / small-einsum edge dematerialization
        # whenever the single-scatter edge-GEMM-CSR pass did not match and did not
        # explicitly decline a single-scatter edge-GEMM candidate on cost/safety
        # grounds (multi-scatter graphs are outside edge-GEMM-CSR's single-scatter
        # scope and should fall through to general edge demat).
        _edge_gemm_declined_single = (
            edge_gemm_csr_diag is not None
            and edge_gemm_csr_diag.candidate_seen
            and edge_gemm_csr_diag.rejection_reason != "multiple_scatter_reductions"
        )
        if edge_gemm_csr_match is None and not _edge_gemm_declined_single:
            edge_demat_match = match_general_edge_demat_csr(
                plan,
                sym_shapes,
                excluded_steps=csr_absorbed,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                mutable_static_steps=mutable_static_steps,
                pinned_static_steps=pinned_load_time_static,
                row_sym=row_sym,
                edge_sym=edge_sym,
                canonical_dst_idx_step=sym_roles.canonical_dst_idx_step,
            )
    elif not enable_csr_edge_fusion and has_row_edge:
        edge_gemm_csr_diag = EdgeGemmCsrDiagnostic(
            matched=False,
            candidate_seen=False,
            rejection_reason="csr_edge_fusion_disabled",
            rejection_detail="enable_csr_edge_fusion=False disabled fused edge-GEMM-CSR lowering.",
        )

    bss_absorbed: frozenset[int] = (
        bss_inline_match.all_absorbed_e_steps
        if bss_inline_match is not None
        else (
            edge_demat_match.all_absorbed_e_steps
            if edge_demat_match is not None
            else (
                edge_gemm_csr_match.all_absorbed_e_steps
                if edge_gemm_csr_match is not None
                else frozenset().union(*(m.absorbed_steps for m in bss_matches))
            )
        )
    )
    bss_bwd_skip_steps: set[int] = set()
    bss_hbm_keep: set[int] = set()
    force_materialize_steps: set[int] = set()
    if bss_inline_match is not None:
        bm0 = bss_inline_match.bss
        bss_hbm_keep.update((bm0.fwd_scatter_step, bm0.dacc_step))
        if plan.steps[bm0.dacc_step].virtual:
            force_materialize_steps.add(bm0.dacc_step)
    elif edge_demat_match is not None:
        bss_hbm_keep.update(edge_demat_match.fwd_scatter_steps)
        for d_s in edge_demat_match.bwd_d_out_steps:
            bss_hbm_keep.add(d_s)
            if plan.steps[d_s].virtual:
                force_materialize_steps.add(d_s)
    elif edge_gemm_csr_match is not None:
        bss_hbm_keep.add(edge_gemm_csr_match.fwd_scatter_step)
        if edge_gemm_csr_match.d_out_step is not None:
            bss_hbm_keep.add(edge_gemm_csr_match.d_out_step)
            if plan.steps[edge_gemm_csr_match.d_out_step].virtual:
                force_materialize_steps.add(edge_gemm_csr_match.d_out_step)
        if edge_gemm_csr_match.edge_grad_step is not None:
            # Keep public edge_grad output slot for direct dynamic execution
            # (zero bytes when MLIP bridge prepares E=0 with kCsrFused=1).
            bss_hbm_keep.add(edge_gemm_csr_match.edge_grad_step)
    else:
        for bm in bss_matches:
            bss_hbm_keep.update(
                s
                for s in (
                    bm.fwd_scatter_step,
                    bm.dacc_step,
                    bm.x_step,
                    bm.b_step,
                    bm.dst_idx_step,
                    bm.h_table_step,
                    bm.h_idx_step,
                    bm.dx_step,
                    bm.db_step,
                    bm.dh_table_step,
                )
                if s is not None
            )
            for s_req in (
                bm.x_step,
                bm.b_step,
                bm.dacc_step,
                bm.h_table_step,
                bm.db_step,
            ):
                if s_req is not None and plan.steps[s_req].virtual:
                    force_materialize_steps.add(s_req)
            for s_out in (bm.dx_step, bm.db_step, bm.dh_table_step):
                if s_out is not None and s_out != bm.bwd_trigger_step:
                    bss_bwd_skip_steps.add(s_out)
    csr_absorbed = csr_absorbed | bss_absorbed | frozenset(bss_bwd_skip_steps)

    # 1d. Detect receiver-centric bilinear edge-to-node moment scatter / gather-contract
    #     groups (both forward and reverse-mode AD) so (E, m_rows, K) moments are
    #     never materialized in HBM or scattered with edge-parallel atomics.
    rc_moment_budget = ReceiverMomentBudget.from_target(plan.target)
    rc_moment_match = match_receiver_moment_csr(
        plan,
        sym_shapes,
        output_step_set,
        csr_absorbed,
        rc_moment_budget,
        row_sym=row_sym or "N",
        edge_sym=edge_sym or "E",
    )
    rc_moment_absorbed = rc_moment_match.absorbed_steps
    if rc_moment_match.fwd_groups or rc_moment_match.bwd_groups:
        bss_hbm_keep.update(rc_moment_match.hbm_keep)
        force_materialize_steps.update(rc_moment_match.force_materialize)
        csr_absorbed = csr_absorbed | rc_moment_absorbed

    # 1e. Detect sparse static-weight 2D contractions (e.g. `(S, K) @ W(K, N)`
    #     or `(K, S)^T @ W(K, N)` where immutable static weight `W` has low
    #     nonzero density) BEFORE cuBLAS GEMM and NodeLocal planning, fusing
    #     single-use transpose/multiply input producers and storing `(N, S)`
    #     directly when all downstream consumers are transposed `step_gen`s.
    _early_consumers: list[list[int]] = [[] for _ in range(len(plan.steps))]
    for _ec_i, _ec_st in enumerate(plan.steps):
        for _ec_ch in _ec_st.inputs:
            _early_consumers[_ec_ch].append(_ec_i)
    for _ec_o in output_step_set:
        _early_consumers[_ec_o].append(-1)
    sparse_gemm_budget = SparseStaticGemmBudget.from_target(plan.target)
    sparse_gemm_specs, sparse_gemm_absorbed, transposed_ns_slots = (
        match_sparse_static_gemms(
            plan,
            sym_shapes,
            static_const_values=static_const_values,
            weight_feeds=weight_feeds,
            is_immutable_static=_is_immutable_load_time_static,
            all_consumers=_early_consumers,
            output_step_set=output_step_set,
            csr_absorbed=csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
            use_lowp_gemm=use_lowp_gemm,
            budget=sparse_gemm_budget,
        )
    )
    if sparse_gemm_absorbed:
        csr_absorbed = csr_absorbed | sparse_gemm_absorbed
    sparse_gemm_val_offsets: dict[int, int] = {}
    for _sg_i, _sg_spec in sorted(sparse_gemm_specs.items()):
        static_arena_bytes = (static_arena_bytes + 15) & ~15
        sparse_gemm_val_offsets[_sg_i] = static_arena_bytes
        static_arena_bytes += _sg_spec.packed_floats * 4
    static_arena_bytes = (static_arena_bytes + 15) & ~15

    # 2. Identify large cuBLAS GEMMs and row-wise (N, W) @ (W,) -> (N,) dot-product
    #    einsums BEFORE node-local region planning so forward/backward vec_ew steps
    #    spanning a row_dot can fuse into ONE single warp-coalesced float4 kernel!
    gemm_steps = frozenset(
        i
        for i in range(len(plan.steps))
        if i not in sparse_gemm_specs
        and _is_cublas_gemm_step(
            plan,
            i,
            sym_shapes,
            csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
            scatter_src_sym=edge_sym,
        )
    )
    broadcast_batched_gemms: dict[int, _BroadcastBatchedGemm] = {}
    run_grouped_gemms: dict[int, _RunGroupedBatchedGemm] = {}
    for i in range(len(plan.steps)):
        if i in gemm_steps or i in sparse_gemm_specs:
            continue
        bbg = _match_broadcast_batched_gemm(
            plan,
            i,
            sym_shapes,
            csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
            scatter_src_sym=edge_sym,
        )
        if bbg is not None:
            broadcast_batched_gemms[i] = bbg
            continue
        rgg = _match_run_grouped_batched_gemm(
            plan,
            i,
            sym_shapes,
            csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
        )
        if rgg is not None:
            run_grouped_gemms[i] = rgg
    all_gemm_steps = (
        gemm_steps
        | frozenset(sparse_gemm_specs)
        | frozenset(broadcast_batched_gemms)
        | frozenset(run_grouped_gemms)
    )

    row_dot_info: dict[int, tuple[int, int, int, float]] = {}
    for i, st in enumerate(plan.steps):
        if (
            st.virtual
            or i in csr_absorbed
            or i in all_gemm_steps
            or i in uniform_constants
            or i in node_invariant_widths
            or st.node.op != "einsum"
            or st.node.spec.dtype != "float32"
            or len(st.inputs) != 2
        ):
            continue
        if row_sym is None or _sym_product(sym_shapes[i]) != SymDim(row_sym, 1):
            continue
        in0, in1 = st.inputs
        if (
            plan.steps[in0].virtual
            or plan.steps[in1].virtual
            or in0 in node_invariant_widths
            or in1 in node_invariant_widths
        ):
            continue
        if (
            plan.steps[in0].node.spec.dtype != "float32"
            or plan.steps[in1].node.spec.dtype != "float32"
        ):
            continue
        p0, p1 = _sym_product(sym_shapes[in0]), _sym_product(sym_shapes[in1])
        if (
            p0.sym == row_sym
            and p1.is_static
            and p0.factor == p1.factor
            and p0.factor >= 32
            and (p0.factor % 4 == 0)
        ):
            x_s, w_s, w_len = in0, in1, int(p0.factor)
            x_pos, w_pos = 0, 1
        elif (
            p1.sym == row_sym
            and p0.is_static
            and p1.factor == p0.factor
            and p1.factor >= 32
            and (p1.factor % 4 == 0)
        ):
            x_s, w_s, w_len = in1, in0, int(p1.factor)
            x_pos, w_pos = 1, 0
        else:
            continue
        in_lbls = st.node.attrs["labels"]
        out_lbls = set(st.node.attrs["output"])
        x_sh = sym_shapes[x_s]
        w_sh = sym_shapes[w_s]
        n_lbls = [
            l for l, d in zip(in_lbls[x_pos], x_sh, strict=True) if d.sym == row_sym
        ]
        k_lbls_x = [
            l
            for l, d in zip(in_lbls[x_pos], x_sh, strict=True)
            if d.is_static and d.factor == w_len
        ]
        k_lbls_w = [
            l
            for l, d in zip(in_lbls[w_pos], w_sh, strict=True)
            if d.is_static and d.factor == w_len
        ]
        if w_s not in static_offsets:
            continue
        if (
            len(n_lbls) == 1
            and len(k_lbls_x) == 1
            and k_lbls_x == k_lbls_w
            and n_lbls[0] in out_lbls
            and k_lbls_x[0] not in out_lbls
        ):
            alpha_f = float(Fraction(*st.node.attrs["coefficient"]))
            row_dot_info[i] = (x_s, w_s, w_len, alpha_f)

    # Separate unbatched dynamic-M (B=1, dynamic M, static K) GEMMs for fused MLP / FP16-dyn / beta=1 passes.
    unbatched_gemm_steps = frozenset(
        g_s
        for g_s in gemm_steps
        if (
            (dims_u := _gemm_sym_dims(plan, g_s, sym_shapes))[0].is_static
            and dims_u[0].factor == 1
            and not dims_u[1].is_static
            and dims_u[3].is_static
        )
    )

    # 2b. Fully-fused residual-MLP forward+head+backward pass (separated match -> decision -> emit),
    #     plus pure-forward multi-layer MLP fallback for arbitrary d_out >= 1:
    mlp_match: FusedFp32MlpMatch | None = None
    fwd_mlp_match: FusedFp32ForwardMlpMatch | None = None
    mlp_decision: FusedMlpSelectionDecision | None = None
    target_sm_major = int(getattr(plan.target, "compute_capability_major", 8))
    target_sm_minor = int(getattr(plan.target, "compute_capability_minor", 0))
    use_fp8_fused_mlp = False
    use_fp32_tc_fused_mlp = False
    from generative_compiler.common.env import env_flag_enabled, env_get

    fp32_tc_env = (
        (env_get("GC_FP32_TC_MLP", "GQC_FP32_TC_MLP", default="auto") or "auto")
        .strip()
        .lower()
    )
    max_smem_optin = int(getattr(plan.target, "shared_memory_per_block_optin", 101376))
    if (
        gemm_precision
        in ("fp32", "fp32_native", "fp64", "fp16", "fp16_fast", "bf16", "fp8")
        and enable_node_local_fusion
        and row_sym is not None
    ):
        cand_mlp = match_fused_fp32_mlp_chain(
            plan,
            sym_shapes,
            unbatched_gemm_steps,
            row_dot_info,
            static_offsets,
            uniform_constants,
            output_step_set,
            csr_absorbed,
            row_sym=row_sym,
            max_layers=6,
        )
        if cand_mlp is not None:
            mlp_weight_steps = [cand_mlp.w_out_step]
            if cand_mlp.b_out_step is not None:
                mlp_weight_steps.append(cand_mlp.b_out_step)
            for layer in cand_mlp.layers:
                mlp_weight_steps.append(layer.weight_step)
                mlp_weight_steps.append(layer.bias_step)
            if not all(_is_immutable_load_time_static(s) for s in mlp_weight_steps):
                cand_mlp = None
        if cand_mlp is not None:
            mlp_decision = select_fused_mlp_implementation(
                cand_mlp,
                gemm_precision=gemm_precision,
                target_sm_major=target_sm_major,
                target_sm_minor=target_sm_minor,
                max_smem_per_block=max_smem_optin,
                fp32_tc_policy=fp32_tc_env,
            )
            if mlp_decision.selected is not None:
                mlp_match = cand_mlp
                use_fp8_fused_mlp = mlp_decision.selected == "fp8_tc"
                use_fp32_tc_fused_mlp = (
                    mlp_decision.selected == "fp32_3xfp16_compensated_tc"
                )
        if mlp_match is None:
            cand_fwd_mlp = match_fused_fp32_forward_mlp_chain(
                plan,
                sym_shapes,
                unbatched_gemm_steps,
                row_dot_info,
                static_offsets,
                uniform_constants,
                output_step_set,
                csr_absorbed,
                is_dynamic_step,
                row_sym=row_sym,
                max_layers=6,
            )
            if cand_fwd_mlp is not None:
                fwd_weight_steps = [ly.weight_step for ly in cand_fwd_mlp.layers]
                for ly in cand_fwd_mlp.layers:
                    if ly.bias_step is not None:
                        fwd_weight_steps.append(ly.bias_step)
                if all(_is_immutable_load_time_static(s) for s in fwd_weight_steps):
                    fwd_mlp_match = cand_fwd_mlp
    mlp_absorbed = (
        mlp_match.absorbed_steps
        if mlp_match is not None
        else (
            fwd_mlp_match.absorbed_steps if fwd_mlp_match is not None else frozenset()
        )
    )
    mlp_hbm_keep = (
        mlp_match.hbm_keep_steps
        if mlp_match is not None
        else (
            fwd_mlp_match.hbm_keep_steps if fwd_mlp_match is not None else frozenset()
        )
    )
    if mlp_match is not None or fwd_mlp_match is not None:
        gemm_steps = gemm_steps - mlp_absorbed
        unbatched_gemm_steps = unbatched_gemm_steps - mlp_absorbed
        for k_rd in list(row_dot_info):
            if k_rd in mlp_absorbed:
                row_dot_info.pop(k_rd, None)

    # 2c. General Tile-IR Cross-GEMM 2-Layer fusion:
    #     Matches arbitrary 2-GEMM chains (G1 -> lane-private pointwise DAG -> G2)
    #     on any dynamic leading axis (E or N) and fuses them into either a single
    #     sm_80+ BF16/FP16 MMA kernel or a strict IEEE FP32 SIMT register-tiled
    #     kernel keeping the intermediate activation tile in shared memory.
    #     For strict FP32 SIMT, restrict to high-cardinality non-target dynamic
    #     axes (e.g. edge axis E) where grid parallelism saturates all SMs without
    #     Split-K, keeping small target-axis (N) projections on cuBLAS Split-K.
    tile_gemm_simt_fp32 = gemm_precision == "fp32"
    _idx_tgt_syms = frozenset((index_target_symbols or {}).values())
    _high_card_syms = (
        frozenset(s for s in sym_order if s not in _idx_tgt_syms)
        if (len(sym_order) > 1 and _idx_tgt_syms)
        else None
    )
    _simt_allowed_syms = _high_card_syms if tile_gemm_simt_fp32 else None
    tile_gemm_regions: list[TileCrossGemmRegion] = []
    if enable_node_local_fusion and (
        (gemm_precision in ("bf16", "fp16", "fp16_fast") and target_sm_major >= 8)
        or tile_gemm_simt_fp32
    ):
        tile_gemm_regions = match_tile_cross_gemm_regions(
            plan,
            sym_shapes,
            is_dynamic_step,
            unbatched_gemm_steps,
            target=plan.target,
            excluded_steps=(
                csr_absorbed
                | mlp_absorbed
                | frozenset(broadcast_batched_gemms)
                | frozenset(run_grouped_gemms)
                | frozenset(row_dot_info)
                | frozenset(node_invariant_widths)
            ),
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            output_step_set=output_step_set,
            simt_fp32=tile_gemm_simt_fp32,
            allowed_syms=_simt_allowed_syms,
            nk_allowed_syms=_high_card_syms,
        )
    tile_gemm_by_anchor: dict[int, TileCrossGemmRegion] = {
        r.anchor_step: r for r in tile_gemm_regions
    }
    tile_gemm_absorbed: frozenset[int] = frozenset().union(
        *(r.absorbed_steps for r in tile_gemm_regions)
    )
    tile_gemm_hbm_keep: frozenset[int] = frozenset(
        s for r in tile_gemm_regions for s in r.hbm_output_steps
    )
    if tile_gemm_regions:
        gemm_steps = gemm_steps - tile_gemm_absorbed
        unbatched_gemm_steps = unbatched_gemm_steps - tile_gemm_absorbed

    # 2d. Persistent cp.async Weight-Ring FusedStaticChain (1..4-stage static-weight
    #     contraction chains with optional prologues, epilogues, and SMEM bridges):
    #     Captures single- and multi-stage static-weight linear/gated/VJP chains
    #     (K, N <= 192, r in {1, 2}) in both strict IEEE FP32 SIMT and sm_80+
    #     BF16/FP16 Tensor Core MMA, absorbing wide E-axis projections and serialized
    #     cuBLAS WMMA launches into uses_cublas=False persistent kernels.
    fsc_enabled = env_flag_enabled(
        "GC_FUSED_STATIC_CHAIN", "GQC_FUSED_STATIC_CHAIN", default=True
    )
    fsc_use_mma = (
        gemm_precision in ("bf16", "fp16", "fp16_fast") and target_sm_major >= 8
    )
    fsc_regions: list[FusedStaticChainRegion] = []
    if (
        enable_node_local_fusion
        and fsc_enabled
        and (fsc_use_mma or gemm_precision == "fp32")
    ):
        fsc_regions = match_fused_static_chains(
            plan,
            sym_shapes,
            is_dynamic_step,
            unbatched_gemm_steps,
            target=plan.target,
            excluded_steps=(
                csr_absorbed
                | mlp_absorbed
                | tile_gemm_absorbed
                | frozenset(broadcast_batched_gemms)
                | frozenset(run_grouped_gemms)
                | frozenset(row_dot_info)
                | frozenset(v[0] for v in row_dot_info.values())
                | frozenset(sparse_gemm_specs)
                | sparse_gemm_absorbed
                | frozenset(node_invariant_widths)
            ),
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            mutable_static_steps=mutable_static_steps,
            output_step_set=output_step_set,
            sym_order=sym_order,
            index_target_symbols=index_target_symbols,
            use_mma=fsc_use_mma,
        )
    fsc_by_anchor: dict[int, FusedStaticChainRegion] = {
        r.anchor_step: r for r in fsc_regions
    }
    fsc_absorbed: frozenset[int] = frozenset().union(
        *(r.absorbed_steps for r in fsc_regions)
    )
    fsc_hbm_keep: frozenset[int] = frozenset(
        s for r in fsc_regions for s in r.hbm_output_steps
    )
    if fsc_regions:
        gemm_steps = gemm_steps - fsc_absorbed
        unbatched_gemm_steps = unbatched_gemm_steps - fsc_absorbed

    # 3. Partition per-row fused SymAxisLocal regions (both N-axis NodeLocal and
    #    E-axis EdgeLocal, or any dynamic symbol in sym_order: float4 EW + SMEM!).
    #    Break chains at CSR kernel launch barriers so no fused region ever spans
    #    across csr_edge_fwd or csr_edge_bwd.
    csr_barriers = (
        frozenset((csr_match.fwd_scatter_step, csr_match.bwd_grad_output_step))
        if csr_match is not None
        else frozenset()
    )
    if mlp_match is not None:
        csr_barriers = csr_barriers | frozenset((mlp_match.anchor_step,))
    elif fwd_mlp_match is not None:
        csr_barriers = csr_barriers | frozenset((fwd_mlp_match.anchor_step,))
    csr_hbm_keep: set[int] = set()
    if csr_match is not None:
        csr_hbm_keep.add(csr_match.fwd_scatter_step)
        csr_hbm_keep.add(plan.steps[csr_match.bwd_select_step].inputs[0])
    csr_hbm_keep |= bss_hbm_keep
    if bss_matches:
        bss_barriers = {bm.fwd_scatter_step for bm in bss_matches} | {
            bm.bwd_trigger_step for bm in bss_matches
        }
        csr_barriers = csr_barriers | frozenset(bss_barriers)
    if edge_demat_match is not None:
        csr_barriers = csr_barriers | frozenset(
            (*edge_demat_match.fwd_scatter_steps, edge_demat_match.edge_grad_step)
        )
    if edge_gemm_csr_match is not None:
        eg_barriers = [edge_gemm_csr_match.fwd_scatter_step]
        if edge_gemm_csr_match.edge_grad_step is not None:
            eg_barriers.append(edge_gemm_csr_match.edge_grad_step)
        csr_barriers = csr_barriers | frozenset(eg_barriers)
    if rc_moment_match.barriers:
        csr_barriers = csr_barriers | rc_moment_match.barriers

    # 3a-0. Cross-symbol runtime_indexed_select virtualization:
    #       When a materialized gather expands a smaller table (e.g. (N, W) or static)
    #       onto a larger dynamic axis (e.g. (E, W)) and every consumer is an inline
    #       expression/NodeLocal/reduction/scatter op (not a direct GEMM or fused
    #       library kernel), mark it virtual so consumers read the L2-resident source
    #       table directly via __ldg without writing/reading multi-GB gathered buffers.
    _virt_sel_users: dict[int, list[int]] = {
        idx_u: [] for idx_u in range(len(plan.steps))
    }
    for idx_u, st_u in enumerate(plan.steps):
        for ch_u in st_u.inputs:
            _virt_sel_users[ch_u].append(idx_u)
    _virt_sel_protected: set[int] = (
        set(output_step_set)
        | set(csr_hbm_keep)
        | set(csr_absorbed)
        | set(mlp_absorbed)
        | set(tile_gemm_absorbed)
        | set(tile_gemm_hbm_keep)
        | set(fsc_absorbed)
        | set(fsc_hbm_keep)
        | set(force_materialize_steps)
        | set(node_invariant_widths)
        | set(row_dot_info)
        | set(all_gemm_steps)
    )
    for _tgr in tile_gemm_regions:
        _virt_sel_protected.add(_tgr.gemm1.in_step)
        _virt_sel_protected.update(_tgr.pointwise.ext_inputs)
    for _fscr in fsc_regions:
        _virt_sel_protected.update(_fscr.ext_dyn_inputs)
    if mlp_match is not None:
        _virt_sel_protected.add(mlp_match.x_step)
        if mlp_match.e_bias_step is not None:
            _virt_sel_protected.add(mlp_match.e_bias_step)
    elif fwd_mlp_match is not None:
        _virt_sel_protected.add(fwd_mlp_match.x_step)
    if csr_match is not None:
        _virt_sel_protected.add(csr_match.bwd_select_step)
    for bm_p in bss_matches:
        for s_p in (
            bm_p.x_step,
            bm_p.b_step,
            bm_p.dst_idx_step,
            bm_p.dacc_step,
            bm_p.h_table_step,
            bm_p.h_idx_step,
        ):
            if s_p is not None:
                _virt_sel_protected.add(s_p)
    _virt_sel_disallowed_cons = (
        set(all_gemm_steps)
        | set(row_dot_info)
        | set(csr_absorbed)
        | set(mlp_absorbed)
        | set(node_invariant_widths)
    )
    _virt_sel_updates: dict[int, int] = {}  # s -> max consumer step
    _virt_sel_set: set[int] = set()
    _view_only_ops = frozenset(
        (
            "concat",
            "reshape",
            "transpose",
            "slice",
            "broadcast",
            "stop_gradient",
            "cast",
            "gather",
            "indexed_gather",
            "add",
            "multiply",
            "divide",
            "where",
        )
    )
    for s_vs, st_vs in enumerate(plan.steps):
        if (
            st_vs.virtual
            or st_vs.node.op != "runtime_indexed_select"
            or not is_dynamic_step[s_vs]
            or s_vs in _virt_sel_protected
            or s_vs in uniform_constants
        ):
            continue
        sh_vs = sym_shapes[s_vs]
        if (
            not sh_vs
            or sh_vs[0].sym is None
            or sh_vs[0].factor != 1
            or not all(d.is_static for d in sh_vs[1:])
        ):
            continue
        sym_vs = sh_vs[0].sym
        tbl_vs = st_vs.inputs[0]
        tbl_s = sym_shapes[tbl_vs]
        sel_axes_vs = set(st_vs.node.attrs["axes"])
        if any(d.sym == sym_vs for d in tbl_s):
            continue
        if any(not d.is_static and ax not in sel_axes_vs for ax, d in enumerate(tbl_s)):
            continue
        tbl_ok = True
        if plan.steps[tbl_vs].virtual:
            v_deps_tbl = (tbl_vs, *_collect_virtual_deps(plan, tbl_vs))
            if len(v_deps_tbl) > 12 or plan.steps[tbl_vs].node.op not in _view_only_ops:
                tbl_ok = False
            else:
                for v_dep in v_deps_tbl:
                    if plan.steps[v_dep].node.op not in _view_only_ops:
                        tbl_ok = False
                        break
                    for v_ch in plan.steps[v_dep].inputs:
                        if not plan.steps[v_ch].virtual:
                            if any(d.sym == sym_vs for d in sym_shapes[v_ch]):
                                tbl_ok = False
                                break
                            if v_ch in mutable_static_steps and plan.steps[
                                v_ch
                            ].node.op not in ("input", "constant"):
                                tbl_ok = False
                                break
                    if not tbl_ok:
                        break
        elif tbl_vs in mutable_static_steps and plan.steps[tbl_vs].node.op not in (
            "input",
            "constant",
        ):
            tbl_ok = False
        if not tbl_ok:
            continue
        maps_ok = True
        for m_vs in st_vs.inputs[1:]:
            if sym_shapes[m_vs] != (SymDim(sym_vs, 1),):
                maps_ok = False
                break
            if plan.steps[m_vs].virtual and plan.steps[m_vs].node.op not in (
                "reshape",
                "slice",
                "broadcast",
                "stop_gradient",
            ):
                maps_ok = False
                break
        if not maps_ok:
            continue
        nv_cons: set[int] = set()
        stk_vs = list(_virt_sel_users[s_vs])
        seen_vs: set[int] = set()
        cons_ok = True
        while stk_vs:
            cu = stk_vs.pop()
            if cu in seen_vs:
                continue
            seen_vs.add(cu)
            if plan.steps[cu].virtual:
                stk_vs.extend(_virt_sel_users[cu])
                continue
            if (
                cu in _virt_sel_disallowed_cons
                or plan.steps[cu].node.op in _STANDALONE_EXTRA_OPS
                or plan.steps[cu].node.op == "cubic_spline_1d"
            ):
                cons_ok = False
                break
            nv_cons.add(cu)
        if not cons_ok or not (1 <= len(nv_cons) <= 12):
            continue
        _virt_sel_set.add(s_vs)
        _virt_sel_updates[s_vs] = max(nv_cons)

    if _virt_sel_set:
        cloned_steps = list(plan.steps)
        for s_vs in _virt_sel_set:
            cloned_steps[s_vs] = dataclasses.replace(cloned_steps[s_vs], virtual=True)
        temp_plan = dataclasses.replace(plan, steps=tuple(cloned_steps))
        for s_vs, max_c in _virt_sel_updates.items():
            for dep_vs in (s_vs, *_collect_virtual_deps(temp_plan, s_vs)):
                for ch_vs in cloned_steps[dep_vs].inputs:
                    if (
                        not cloned_steps[ch_vs].virtual
                        and cloned_steps[ch_vs].last_use < max_c
                    ):
                        cloned_steps[ch_vs] = dataclasses.replace(
                            cloned_steps[ch_vs], last_use=max_c
                        )
        plan = dataclasses.replace(plan, steps=tuple(cloned_steps))

    node_regions: list[_NodeLocalRegion] = []
    step_to_region: dict[int, _NodeLocalRegion] = {}
    internal_smem_only: set[int] = set()
    _nls_res = segment_nodelocal_regions(
        NodeLocalSegmentContext(
            all_gemm_steps=all_gemm_steps,
            broadcast_batched_gemms=broadcast_batched_gemms,
            bss_absorbed=bss_absorbed,
            csr_absorbed=csr_absorbed,
            csr_barriers=csr_barriers,
            csr_hbm_keep=csr_hbm_keep,
            edge_sym=edge_sym,
            enable_node_local_fusion=enable_node_local_fusion,
            extra_ptr_inputs=extra_ptr_inputs,
            force_materialize_steps=force_materialize_steps,
            fsc_absorbed=fsc_absorbed,
            fsc_regions=fsc_regions,
            fwd_mlp_match=fwd_mlp_match,
            gemm_precision=gemm_precision,
            gemm_steps=gemm_steps,
            index_target_symbols=index_target_symbols,
            internal_smem_only=internal_smem_only,
            is_dynamic_step=is_dynamic_step,
            mlp_absorbed=mlp_absorbed,
            mlp_hbm_keep=mlp_hbm_keep,
            mlp_match=mlp_match,
            mutable_static_steps=mutable_static_steps,
            node_invariant_widths=node_invariant_widths,
            node_regions=node_regions,
            output_step_set=output_step_set,
            plan=plan,
            row_dot_info=row_dot_info,
            run_grouped_gemms=run_grouped_gemms,
            static_arena_bytes=static_arena_bytes,
            static_offsets=static_offsets,
            static_support_map=static_support_map,
            step_to_region=step_to_region,
            sym_order=sym_order,
            sym_shapes=sym_shapes,
            tile_gemm_absorbed=tile_gemm_absorbed,
            tile_gemm_hbm_keep=tile_gemm_hbm_keep,
            tile_gemm_regions=tile_gemm_regions,
            unbatched_gemm_steps=unbatched_gemm_steps,
            uniform_constants=uniform_constants,
        )
    )
    _eff_nonvirt_deps = _nls_res._eff_nonvirt_deps
    all_consumers = _nls_res.all_consumers
    direct_sparse_a_info = _nls_res.direct_sparse_a_info
    folded_stranded_steps = _nls_res.folded_stranded_steps
    gemm_steps = _nls_res.gemm_steps
    inline_gemm_absorbed = _nls_res.inline_gemm_absorbed
    inline_mma_absorbed = _nls_res.inline_mma_absorbed
    inline_mma_budget = _nls_res.inline_mma_budget
    inline_simt_absorbed = _nls_res.inline_simt_absorbed
    inline_simt_budget = _nls_res.inline_simt_budget
    node_regions = _nls_res.node_regions
    reg_ext_dyn_in = _nls_res.reg_ext_dyn_in
    static_arena_bytes = _nls_res.static_arena_bytes
    step_to_region = _nls_res.step_to_region
    support_backing_sources = _nls_res.support_backing_sources
    support_elided_steps = _nls_res.support_elided_steps
    support_step_dep_overrides = _nls_res.support_step_dep_overrides
    unbatched_gemm_steps = _nls_res.unbatched_gemm_steps

    # 3c. Fuse pre-detected row_dot (N, W) @ (W,) -> (N,) steps directly into the
    #     vec_ew region producing x_s when x_s is only consumed by dot_step and no
    #     step inside the region depends on dot_step! This fuses forward + dot +
    #     backward into ONE warp-coalesced float4 kernel and eliminates x_s from HBM.
    _gfm_res = match_gemm_fusions(
        GemmFusionMatchContext(
            _STANDALONE_EXTRA_OPS=_STANDALONE_EXTRA_OPS,
            all_consumers=all_consumers,
            all_gemm_steps=all_gemm_steps,
            broadcast_batched_gemms=broadcast_batched_gemms,
            bss_absorbed=bss_absorbed,
            csr_absorbed=csr_absorbed,
            csr_hbm_keep=csr_hbm_keep,
            depends_on_dyn_input=depends_on_dyn_input,
            depends_on_runtime_input=depends_on_runtime_input,
            edge_sym=edge_sym,
            enable_node_local_fusion=enable_node_local_fusion,
            force_materialize_steps=force_materialize_steps,
            fsc_absorbed=fsc_absorbed,
            fsc_by_anchor=fsc_by_anchor,
            fsc_hbm_keep=fsc_hbm_keep,
            fsc_regions=fsc_regions,
            fwd_mlp_match=fwd_mlp_match,
            gemm_steps=gemm_steps,
            inline_gemm_absorbed=inline_gemm_absorbed,
            internal_smem_only=internal_smem_only,
            is_dynamic_step=is_dynamic_step,
            mlp_absorbed=mlp_absorbed,
            mlp_hbm_keep=mlp_hbm_keep,
            mlp_match=mlp_match,
            mutable_static_steps=mutable_static_steps,
            node_invariant_widths=node_invariant_widths,
            node_regions=node_regions,
            output_step_set=output_step_set,
            plan=plan,
            rc_moment_match=rc_moment_match,
            reg_ext_dyn_in=reg_ext_dyn_in,
            row_dot_info=row_dot_info,
            row_sym=row_sym,
            run_grouped_gemms=run_grouped_gemms,
            static_offsets=static_offsets,
            step_to_region=step_to_region,
            support_elided_steps=support_elided_steps,
            sym_ids=sym_ids,
            sym_shapes=sym_shapes,
            tile_gemm_absorbed=tile_gemm_absorbed,
            tile_gemm_by_anchor=tile_gemm_by_anchor,
            tile_gemm_hbm_keep=tile_gemm_hbm_keep,
            tile_gemm_regions=tile_gemm_regions,
            unbatched_gemm_steps=unbatched_gemm_steps,
            uniform_constants=uniform_constants,
            use_lowp_gemm=use_lowp_gemm,
        )
    )
    concat_gemm_elided = _gfm_res.concat_gemm_elided
    fp16_dyn_steps = _gfm_res.fp16_dyn_steps
    fused_dot_absorbed = _gfm_res.fused_dot_absorbed
    fused_dot_by_reg = _gfm_res.fused_dot_by_reg
    fused_dot_epilogue = _gfm_res.fused_dot_epilogue
    gemm_beta1_alias = _gfm_res.gemm_beta1_alias
    interleaved_a_src = _gfm_res.interleaved_a_src
    interleaved_b_src = _gfm_res.interleaved_b_src
    interleaved_batched_elided = _gfm_res.interleaved_batched_elided
    interleaved_c_alias = _gfm_res.interleaved_c_alias
    nl_scatter_absorbed = _gfm_res.nl_scatter_absorbed
    nl_scatter_by_reg = _gfm_res.nl_scatter_by_reg
    nl_scatter_elided_outputs = _gfm_res.nl_scatter_elided_outputs
    nl_scatter_epilogue = _gfm_res.nl_scatter_epilogue
    node_regions = _gfm_res.node_regions
    reg_zero_inputs = _gfm_res.reg_zero_inputs
    slice_gemm_elided = _gfm_res.slice_gemm_elided
    step_to_region = _gfm_res.step_to_region
    topo_invariant_steps = _gfm_res.topo_invariant_steps
    used_beta1_res = _gfm_res.used_beta1_res
    zero_add_alias = _gfm_res.zero_add_alias

    # 4. Assign dynamic_arena slots ONLY for materialized dynamic tensors that live in HBM.
    #    Extend lifetimes across fused NodeLocalRegions and CSR kernels and sort by
    #    first_step so first-fit lifetime packing never aliases a kernel's input/output.
    dyn_slot_id: dict[int, int] = {}
    dyn_slot_specs: list[tuple[int, int, int, int]] = []
    # 4a. Dead identity-copy `step_gen` elision via zero-copy slot aliasing:
    #     When a standalone materialized step (outside NodeLocal / GEMM / fused
    #     kernels and not a public output) is a pure flat-memory identity view
    #     (`reshape`, `stop_gradient`, order-preserving `transpose`, unit-axis
    #     `broadcast`, full-extent `slice`, or unit-coeff `add(x, 0)`) of an
    #     already-materialized tensor with matching dtype, total symbolic size,
    #     and storage precision (`fp16_dyn_steps`), alias its slot directly and
    #     elide the copy kernel completely.
    identity_copy_alias: dict[int, int] = {}
    static_identity_alias: dict[int, int] = {}
    _nl_scatter_dst_steps = {
        sc_s for lst in nl_scatter_by_reg.values() for _, sc_s, _, _, _ in lst
    }
    _id_copy_excluded = (
        set(output_step_set)
        | set(internal_smem_only)
        | set(step_to_region)
        | set(gemm_steps)
        | set(all_gemm_steps)
        | set(gemm_beta1_alias)
        | set(used_beta1_res)
        | set(zero_add_alias)
        | set(concat_gemm_elided)
        | set(slice_gemm_elided)
        | set(interleaved_c_alias)
        | set(interleaved_batched_elided)
        | set(csr_absorbed)
        | set(bss_absorbed)
        | set(mlp_absorbed)
        | set(tile_gemm_absorbed)
        | set(fsc_absorbed)
        | set(support_elided_steps)
        | set(nl_scatter_absorbed)
        | set(nl_scatter_elided_outputs)
        | set(_nl_scatter_dst_steps)
        | set(fused_dot_absorbed)
        | set(extra_ptr_inputs)
        | set(uniform_constants)
        | set(folded_stranded_steps)
    )

    def _resolve_identity_view_source(step_idx: int) -> int | None:
        cur = step_idx
        visited_iv: set[int] = set()
        while cur == step_idx or plan.steps[cur].virtual:
            if cur in visited_iv:
                return None
            visited_iv.add(cur)
            st_v = plan.steps[cur]
            op_v = st_v.node.op
            if op_v in ("reshape", "stop_gradient") and len(st_v.inputs) == 1:
                cur = st_v.inputs[0]
                continue
            if op_v == "transpose" and len(st_v.inputs) == 1:
                in_sh_v = sym_shapes[st_v.inputs[0]]
                if _is_order_preserving_transpose(in_sh_v, st_v.node.attrs["axes"]):
                    cur = st_v.inputs[0]
                    continue
                return None
            if op_v == "broadcast" and len(st_v.inputs) == 1:
                if _sym_product(sym_shapes[cur]) == _sym_product(
                    sym_shapes[st_v.inputs[0]]
                ):
                    cur = st_v.inputs[0]
                    continue
                return None
            if op_v == "slice" and len(st_v.inputs) == 1:
                src_nd_sh = plan.steps[st_v.inputs[0]].node.spec.shape
                rngs_v = st_v.node.attrs["ranges"]
                if all(rngs_v[k] == (0, src_nd_sh[k]) for k in range(len(rngs_v))):
                    cur = st_v.inputs[0]
                    continue
                return None
            if op_v == "add":
                coeffs_v = tuple(st_v.node.attrs["coefficients"])
                live_terms = [
                    (ch_v, cf_v)
                    for ch_v, cf_v in zip(st_v.inputs, coeffs_v, strict=True)
                    if cf_v != (0, 1) and not _is_unif_zero(ch_v)
                ]
                if (
                    len(live_terms) == 1
                    and live_terms[0][1] == (1, 1)
                    and sym_shapes[live_terms[0][0]] == sym_shapes[cur]
                ):
                    cur = live_terms[0][0]
                    continue
                return None
            return None
        if cur == step_idx or plan.steps[cur].virtual:
            return None
        if plan.steps[cur].node.spec.dtype != plan.steps[step_idx].node.spec.dtype:
            return None
        if _sym_product(sym_shapes[cur]) != _sym_product(sym_shapes[step_idx]):
            return None
        if is_dynamic_step[cur] != is_dynamic_step[step_idx]:
            return None
        return cur

    dyn_slot_step: list[int] = []
    full_life = len(plan.steps)

    slot_first: dict[int, int] = {}
    slot_last: dict[int, int] = {}
    for i, step in enumerate(plan.steps):
        if (
            (step.virtual and i not in force_materialize_steps)
            or not is_dynamic_step[i]
            or i in uniform_constants
        ):
            continue
        if (
            i in internal_smem_only
            or i in gemm_beta1_alias
            or i in concat_gemm_elided
            or i in slice_gemm_elided
            or i in interleaved_c_alias
            or (
                i in interleaved_batched_elided
                and i not in interleaved_c_alias.values()
            )
        ):
            continue
        if i in csr_absorbed and i not in csr_hbm_keep:
            continue
        if i in mlp_absorbed and i not in mlp_hbm_keep:
            continue
        if i in tile_gemm_absorbed and i not in tile_gemm_hbm_keep:
            continue
        if i in fsc_absorbed and i not in fsc_hbm_keep:
            continue
        if i in support_elided_steps or i in nl_scatter_elided_outputs:
            continue
        if step.node.op == "input" or i in topo_invariant_steps:
            slot_first[i] = 0
            slot_last[i] = full_life
        else:
            slot_first[i] = i
            slot_last[i] = int(step.last_use)

    for _sg_i, _sg_spec in sparse_gemm_specs.items():
        if _sg_spec.x_step in slot_last:
            slot_last[_sg_spec.x_step] = max(slot_last[_sg_spec.x_step], _sg_i)
        if _sg_spec.x_mul_step is not None and _sg_spec.x_mul_step in slot_last:
            slot_last[_sg_spec.x_mul_step] = max(slot_last[_sg_spec.x_mul_step], _sg_i)

    # Resolve dynamic-to-dynamic and load-time-static identity copies.
    for i, step in enumerate(plan.steps):
        if (
            (step.virtual and i not in force_materialize_steps)
            or i in _id_copy_excluded
            or step.node.op in ("input", "constant")
        ):
            continue
        src_iv = _resolve_identity_view_source(i)
        if src_iv is None:
            continue
        if is_dynamic_step[i]:
            src_eff = identity_copy_alias.get(
                src_iv, zero_add_alias.get(src_iv, gemm_beta1_alias.get(src_iv, src_iv))
            )
            if (
                i in slot_first
                and src_eff in slot_first
                and src_eff != i
                and src_eff not in used_beta1_res
                and src_eff not in _nl_scatter_dst_steps
                and (i in fp16_dyn_steps) == (src_eff in fp16_dyn_steps)
                and not (
                    i in topo_invariant_steps and src_eff not in topo_invariant_steps
                )
            ):
                identity_copy_alias[i] = src_eff
                slot_first.pop(i, None)
                i_last = slot_last.pop(i, int(step.last_use))
                slot_last[src_eff] = max(slot_last[src_eff], i_last)
        elif (
            i in static_offsets
            and src_iv in static_offsets
            and src_iv in pinned_load_time_static
            and i not in node_invariant_widths
            and src_iv not in node_invariant_widths
            and not depends_on_dyn_input[i]
        ):
            src_st_eff = static_identity_alias.get(src_iv, src_iv)
            static_identity_alias[i] = src_st_eff
            static_offsets[i] = static_offsets[src_st_eff]

    if static_identity_alias:
        mutable_static_steps = frozenset(
            s for s in mutable_static_steps if s not in static_identity_alias
        )

    for reg in node_regions:
        r_first = reg.steps[0]
        r_last = reg.steps[-1]
        if reg.region_id in fused_dot_by_reg:
            d_step = fused_dot_by_reg[reg.region_id][0]
            if d_step in slot_first:
                slot_first[d_step] = min(slot_first[d_step], r_first)
        if reg.region_id in fused_dot_epilogue:
            ea_step, tot_step = fused_dot_epilogue[reg.region_id]
            if ea_step in slot_first:
                slot_first[ea_step] = min(slot_first[ea_step], r_first)
            if tot_step is not None and tot_step in slot_first:
                slot_first[tot_step] = min(slot_first[tot_step], r_first)
            for dd in (ea_step, *_collect_virtual_deps(plan, ea_step)):
                for ch in plan.steps[dd].inputs:
                    ch_eff = gemm_beta1_alias.get(ch, ch)
                    if ch_eff in slot_last:
                        slot_last[ch_eff] = max(slot_last[ch_eff], r_last)
        remat_set = set(reg.remat_steps)
        for s in (*reg.remat_steps, *reg.steps):
            if s not in remat_set and s in slot_first:
                slot_first[s] = min(slot_first[s], r_first)
            for ch in _eff_nonvirt_deps(s):
                ch_eff = zero_add_alias.get(ch, gemm_beta1_alias.get(ch, ch))
                if ch_eff in slot_last:
                    slot_last[ch_eff] = max(slot_last[ch_eff], r_last)
        for _, sc_s, map_s, _, _ in nl_scatter_by_reg.get(reg.region_id, ()):
            if sc_s in slot_first:
                slot_first[sc_s] = min(slot_first[sc_s], r_first)
            if map_s in slot_last:
                slot_last[map_s] = max(slot_last[map_s], r_last)
    for c_el, slices_el in concat_gemm_elided.items():
        max_g_el = max(all_consumers[c_el], default=c_el)
        for sub_ch, _, _ in slices_el:
            sub_eff = zero_add_alias.get(sub_ch, gemm_beta1_alias.get(sub_ch, sub_ch))
            if sub_eff in slot_last:
                slot_last[sub_eff] = max(slot_last[sub_eff], max_g_el)
    for sl_el, (base_sl_el, _, _) in slice_gemm_elided.items():
        max_g_sl = max(all_consumers[sl_el], default=sl_el)
        base_eff = zero_add_alias.get(
            base_sl_el, gemm_beta1_alias.get(base_sl_el, base_sl_el)
        )
        if base_eff in slot_last:
            slot_last[base_eff] = max(slot_last[base_eff], max_g_sl)
    for _tgr in tile_gemm_regions:
        for _tout in _tgr.hbm_output_steps:
            if _tout in slot_first:
                slot_first[_tout] = min(slot_first[_tout], _tgr.first_step)
        for _tin in (_tgr.gemm1.in_step, *_tgr.pointwise.ext_inputs):
            _tin_eff = zero_add_alias.get(_tin, gemm_beta1_alias.get(_tin, _tin))
            if _tin_eff in slot_last:
                slot_last[_tin_eff] = max(slot_last[_tin_eff], _tgr.anchor_step)
    for _fscr in fsc_regions:
        for _fout in _fscr.hbm_output_steps:
            if _fout in slot_first:
                slot_first[_fout] = min(slot_first[_fout], _fscr.anchor_step)
        for _fin in _fscr.ext_dyn_inputs:
            _fin_eff = zero_add_alias.get(_fin, gemm_beta1_alias.get(_fin, _fin))
            if _fin_eff in slot_last:
                slot_last[_fin_eff] = max(slot_last[_fin_eff], _fscr.anchor_step)
    if csr_match is not None:
        bwd_in = plan.steps[csr_match.bwd_select_step].inputs[0]
        if bwd_in in slot_last:
            slot_last[bwd_in] = max(slot_last[bwd_in], csr_match.bwd_grad_output_step)
    if bss_inline_match is not None:
        bm0 = bss_inline_match.bss
        if bm0.dacc_step in slot_last:
            slot_last[bm0.dacc_step] = max(
                slot_last[bm0.dacc_step], bss_inline_match.edge_grad_step
            )
    elif edge_demat_match is not None:
        for sc_s in edge_demat_match.fwd_scatter_steps:
            if sc_s in slot_first:
                slot_first[sc_s] = min(
                    slot_first[sc_s], edge_demat_match.fwd_anchor_step
                )
        for d_s in edge_demat_match.bwd_d_out_steps:
            if d_s in slot_last:
                slot_last[d_s] = max(slot_last[d_s], edge_demat_match.edge_grad_step)
    elif edge_gemm_csr_match is not None:
        if (
            edge_gemm_csr_match.edge_grad_step is not None
            and edge_gemm_csr_match.d_out_step is not None
            and edge_gemm_csr_match.d_out_step in slot_last
        ):
            slot_last[edge_gemm_csr_match.d_out_step] = max(
                slot_last[edge_gemm_csr_match.d_out_step],
                edge_gemm_csr_match.edge_grad_step,
            )
    else:
        for bm in bss_matches:
            for s_in in (
                bm.x_step,
                bm.b_step,
                bm.dst_idx_step,
                bm.dacc_step,
                bm.h_table_step,
                bm.h_idx_step,
            ):
                if s_in is not None and s_in in slot_last:
                    slot_last[s_in] = max(
                        slot_last[s_in], bm.fwd_scatter_step, bm.bwd_trigger_step
                    )
            for s_out in (bm.dx_step, bm.db_step, bm.dh_table_step):
                if s_out is not None and s_out in slot_first:
                    slot_first[s_out] = min(slot_first[s_out], bm.bwd_trigger_step)
    for fg in rc_moment_match.fwd_groups:
        for s_in in (fg.u_base_step, fg.dst_idx_step, *(it.r_step for it in fg.items)):
            if s_in in slot_last:
                slot_last[s_in] = max(slot_last[s_in], fg.anchor_step)
        for it in fg.items:
            if it.m_step in slot_first:
                slot_first[it.m_step] = min(slot_first[it.m_step], fg.anchor_step)
    for bg in rc_moment_match.bwd_groups:
        bwd_ins: list[int] = [bg.dst_idx_step]
        if bg.u_base_step is not None:
            bwd_ins.append(bg.u_base_step)
        for it in bg.items:
            bwd_ins.append(it.dm_step)
            if it.r_step is not None:
                bwd_ins.append(it.r_step)
        for s_in in bwd_ins:
            if s_in in slot_last:
                slot_last[s_in] = max(slot_last[s_in], bg.anchor_step)
        bwd_outs: list[int] = []
        if bg.du_merged and bg.du_out_step is not None:
            bwd_outs.append(bg.du_out_step)
        else:
            bwd_outs.extend(it.du_step for it in bg.items if it.du_step is not None)
        bwd_outs.extend(it.dr_step for it in bg.items if it.dr_step is not None)
        for s_out in bwd_outs:
            if s_out in slot_first:
                slot_first[s_out] = min(slot_first[s_out], bg.anchor_step)
    if mlp_match is not None:
        if mlp_match.x_step in slot_last:
            slot_last[mlp_match.x_step] = max(
                slot_last[mlp_match.x_step], mlp_match.anchor_step
            )
        if mlp_match.e_bias_step is not None and mlp_match.e_bias_step in slot_last:
            slot_last[mlp_match.e_bias_step] = max(
                slot_last[mlp_match.e_bias_step], mlp_match.anchor_step
            )
        if mlp_match.dx_step in slot_first:
            slot_first[mlp_match.dx_step] = min(
                slot_first[mlp_match.dx_step], mlp_match.first_step
            )
        if (
            mlp_match.atom_energy_step is not None
            and mlp_match.atom_energy_step in slot_first
        ):
            slot_first[mlp_match.atom_energy_step] = min(
                slot_first[mlp_match.atom_energy_step], mlp_match.first_step
            )
    elif fwd_mlp_match is not None:
        if fwd_mlp_match.x_step in slot_last:
            slot_last[fwd_mlp_match.x_step] = max(
                slot_last[fwd_mlp_match.x_step], fwd_mlp_match.anchor_step
            )
        if fwd_mlp_match.out_step in slot_first:
            slot_first[fwd_mlp_match.out_step] = min(
                slot_first[fwd_mlp_match.out_step], fwd_mlp_match.first_step
            )

    for g_step, res_s in gemm_beta1_alias.items():
        if res_s in slot_last:
            slot_last[res_s] = max(slot_last[res_s], int(plan.steps[g_step].last_use))
    for z_step, x_src in zero_add_alias.items():
        if x_src in slot_last:
            slot_last[x_src] = max(slot_last[x_src], int(plan.steps[z_step].last_use))
    for id_step, id_src in identity_copy_alias.items():
        if id_src in slot_last:
            slot_last[id_src] = max(
                slot_last[id_src],
                int(plan.steps[id_step].last_use),
                max(all_consumers[id_step], default=id_step),
            )
    for g_step, tr_out in interleaved_c_alias.items():
        if tr_out in slot_first:
            slot_first[tr_out] = min(slot_first[tr_out], g_step)
    for g_step, a_src_i in interleaved_a_src.items():
        a_eff = zero_add_alias.get(a_src_i, gemm_beta1_alias.get(a_src_i, a_src_i))
        if a_eff in slot_last:
            slot_last[a_eff] = max(slot_last[a_eff], g_step)
    for g_step, b_src_i in interleaved_b_src.items():
        b_eff = zero_add_alias.get(b_src_i, gemm_beta1_alias.get(b_src_i, b_src_i))
        if b_eff in slot_last:
            slot_last[b_eff] = max(slot_last[b_eff], g_step)

    for i in sorted(slot_first, key=lambda idx: (slot_first[idx], idx)):
        step = plan.steps[i]
        total = _sym_product(sym_shapes[i])
        assert total.sym is not None
        sid = sym_ids[total.sym]
        item_sz = 2 if i in fp16_dyn_steps else int(step.node.spec.itemsize)
        bytes_per_unit = int(total.factor * item_sz)
        dyn_slot_id[i] = len(dyn_slot_specs)
        dyn_slot_specs.append((sid, bytes_per_unit, slot_first[i], slot_last[i]))
        dyn_slot_step.append(i)
    for g_step, res_s in gemm_beta1_alias.items():
        dyn_slot_id[g_step] = dyn_slot_id[res_s]
    for z_step, x_src in zero_add_alias.items():
        dyn_slot_id[z_step] = dyn_slot_id[x_src]
    for id_step, id_src in identity_copy_alias.items():
        dyn_slot_id[id_step] = dyn_slot_id[id_src]
    for g_step, tr_out in interleaved_c_alias.items():
        dyn_slot_id[g_step] = dyn_slot_id[tr_out]

    # 5. Build static blob layout (matching cpu_resident_dynamic_emit.py byte-for-byte!).
    static_entries: list[dict[str, int]] = []
    weight_entries: list[dict[str, typing.Any]] = []
    blob_cursor = 0
    for step_idx, step in enumerate(plan.steps):
        node = step.node
        if (
            node.op == "constant"
            and node.spec.size
            and step_idx not in uniform_constants
        ):
            nbytes = int(node.spec.size * node.spec.itemsize)
            static_entries.append(
                {
                    "arena_offset": static_offsets[step_idx],
                    "blob_offset": blob_cursor,
                    "nbytes": nbytes,
                }
            )
            blob_cursor += nbytes
        table_vals = _index_table_values(node)
        if table_vals:
            nbytes = len(table_vals) * 8
            static_entries.append(
                {
                    "arena_offset": table_offsets[step_idx],
                    "blob_offset": blob_cursor,
                    "nbytes": nbytes,
                }
            )
            blob_cursor += nbytes

    public_slots: list[tuple[bool, int, int]] = []
    dynamic_inputs: dict[str, dict[str, typing.Any]] = {}
    outputs_meta: dict[str, dict[str, typing.Any]] = {}
    n_parameters = 0

    for step_idx in plan.inputs:
        node = plan.steps[step_idx].node
        name = node.attrs["name"]
        dtype = node.spec.dtype
        if name in static_names:
            count = int(node.spec.size)
            nbytes = int(count * node.spec.itemsize)
            use_fp16 = weight_storage_dtype == "float16" and dtype == "float32"
            blob_nbytes = count * 2 if use_fp16 else nbytes
            weight_entries.append(
                {
                    "name": name,
                    "shape": list(node.spec.shape),
                    "dtype": dtype,
                    "storage_dtype": "float16" if use_fp16 else dtype,
                    "arena_offset": static_offsets[step_idx],
                    "blob_offset": blob_cursor,
                    "blob_nbytes": blob_nbytes,
                    "nbytes": nbytes,
                    "elements": count,
                }
            )
            blob_cursor += blob_nbytes
            if dtype in ("float32", "float64"):
                n_parameters += count
        else:
            is_dyn = step_idx in dyn_slot_id
            slot_id = len(public_slots)
            if is_dyn:
                public_slots.append((True, dyn_slot_id[step_idx], 0))
            else:
                public_slots.append(
                    (
                        False,
                        static_offsets[step_idx],
                        int(node.spec.size * node.spec.itemsize),
                    )
                )
            dynamic_inputs[name] = {
                "slot": slot_id,
                "dtype": dtype,
                "is_dynamic": is_dyn,
                "step": step_idx,
            }

    for out_name, step_idx in plan.outputs:
        node = plan.steps[step_idx].node
        is_dyn = step_idx in dyn_slot_id
        slot_id = len(public_slots)
        if is_dyn:
            public_slots.append((True, dyn_slot_id[step_idx], 0))
        elif step_idx in static_offsets:
            public_slots.append(
                (
                    False,
                    static_offsets[step_idx],
                    int(node.spec.size * node.spec.itemsize),
                )
            )
        else:
            # Absorbed output (e.g. edge_grad written directly to forces/virial in csr_edge_bwd)
            public_slots.append((False, 0, 0))
        outputs_meta[out_name] = {
            "slot": slot_id,
            "dtype": node.spec.dtype,
            "is_dynamic": is_dyn,
            "step": step_idx,
            "sym_shape": [
                d.factor
                if d.sym is None
                else (d.sym if d.factor == 1 else f"{d.factor}*{d.sym}")
                for d in sym_shapes[step_idx]
            ],
        }

    # 6. Pre-plan FP16 static weight shadow buffers & per-symbol FP16 activation scratch.
    fp16_weight_map: dict[
        int, tuple[int, int]
    ] = {}  # static step_idx -> (lowp_byte_off, n_elems)
    mutable_fp16_weight_steps: set[int] = set()
    computed_fp16_weight_steps: set[int] = set()
    fp16_weights_bytes = 0
    fp16_scratch_by_sym: dict[int, int] = {}  # sym_id -> max elems per sym unit
    fp16_scratch_static = 0
    fp16_scratch_pad = 0

    def _can_precast_computed_static_wt(ch: int) -> bool:
        """Return True if `ch` is a computed static-only float32 weight eligible
        for one-time FP32->lowp conversion right after its producer op in eval."""
        return (
            ch in mutable_static_steps
            and ch not in dyn_slot_id
            and ch not in node_invariant_widths
            and ch in static_offsets
            and not plan.steps[ch].virtual
            and plan.steps[ch].node.op != "input"
            and plan.steps[ch].node.spec.dtype == "float32"
            and int(plan.steps[ch].node.spec.size) > 0
            and not depends_on_dyn_shape[ch]
            and ch not in uniform_constants
            and ch not in gemm_beta1_alias
            and ch not in concat_gemm_elided
            and ch not in csr_absorbed
            and ch not in mlp_absorbed
            and ch not in tile_gemm_absorbed
            and ch not in fsc_absorbed
            and ch not in step_to_region
        )

    if use_lowp_gemm:
        for i in sorted(gemm_steps):
            st = plan.steps[i]
            if st.node.spec.dtype != "float32":
                continue
            kind = str(st.gemm)
            swapped = kind.startswith("direct-swap-")
            a_step, b_step = (
                (st.inputs[1], st.inputs[0])
                if swapped
                else (st.inputs[0], st.inputs[1])
            )
            b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
            if swapped:
                # direct-swap-* swaps operands at launch so the dynamic axis is
                # M_g (cast into fp16_scratch) and the static weight is N_out.
                m_dim, n_dim = n_dim, m_dim
            if b_dim.is_static:
                if not k_dim.is_static:
                    # Case 1b/2b dynamic-K weight-gradient GEMM: both dynamic
                    # operands A and B are cast into fp16_scratch on the fly.
                    assert k_dim.sym is not None
                    k_sid = sym_ids[k_dim.sym]
                    a_fac = int(b_dim.factor) * int(m_dim.factor) * int(k_dim.factor)
                    b_fac = int(b_dim.factor) * int(k_dim.factor) * int(n_dim.factor)
                    fp16_scratch_by_sym[k_sid] = max(
                        fp16_scratch_by_sym.get(k_sid, 0), a_fac + b_fac
                    )
                    fp16_scratch_pad = max(fp16_scratch_pad, 128)
                    continue
                elems_factor = int(b_dim.factor) * int(m_dim.factor) * int(k_dim.factor)
                if m_dim.sym is not None:
                    m_sid = sym_ids[m_dim.sym]
                    fp16_scratch_by_sym[m_sid] = max(
                        fp16_scratch_by_sym.get(m_sid, 0), elems_factor
                    )
                else:
                    fp16_scratch_static = max(fp16_scratch_static, elems_factor)
                if b_step in mutable_static_steps:
                    fp16_scratch_static = max(
                        fp16_scratch_static,
                        int(plan.steps[b_step].node.spec.size) + 128,
                    )
                    fp16_scratch_pad = max(
                        fp16_scratch_pad,
                        int(plan.steps[b_step].node.spec.size) + 128,
                    )
            else:
                assert b_dim.sym is not None
                b_sid = sym_ids[b_dim.sym]
                a_fac = int(b_dim.factor) * int(m_dim.factor) * int(k_dim.factor)
                b_fac = (
                    int(b_dim.factor) * int(k_dim.factor) * int(n_dim.factor)
                    if (b_step in dyn_slot_id or b_step in node_invariant_widths)
                    else 0
                )
                fp16_scratch_by_sym[b_sid] = max(
                    fp16_scratch_by_sym.get(b_sid, 0), a_fac + b_fac
                )
                if b_fac > 0:
                    fp16_scratch_pad = max(fp16_scratch_pad, 128)
            for ch in st.inputs:
                is_const_wt = (
                    ch not in dyn_slot_id
                    and ch not in node_invariant_widths
                    and ch not in mutable_static_steps
                    and ch in static_offsets
                )
                is_mut_input_wt = (
                    ch in mutable_static_steps
                    and ch not in dyn_slot_id
                    and ch not in node_invariant_widths
                    and ch in static_offsets
                    and plan.steps[ch].node.op == "input"
                    and plan.steps[ch].node.spec.dtype == "float32"
                )
                is_comp_wt = _can_precast_computed_static_wt(ch)
                if (
                    is_const_wt or is_mut_input_wt or is_comp_wt
                ) and ch not in fp16_weight_map:
                    elems = int(plan.steps[ch].node.spec.size)
                    off16 = aligned(fp16_weights_bytes)
                    fp16_weight_map[ch] = (off16, elems)
                    fp16_weights_bytes = off16 + elems * 2
                    if is_mut_input_wt:
                        mutable_fp16_weight_steps.add(ch)
                    elif is_comp_wt:
                        computed_fp16_weight_steps.add(ch)
        for i, bbg in sorted(broadcast_batched_gemms.items()):
            st = plan.steps[i]
            if st.node.spec.dtype != "float32":
                continue
            assert bbg.b_dim.sym is not None
            b_sid = sym_ids[bbg.b_dim.sym]
            dyn_fac = (
                int(bbg.b_dim.factor) * int(bbg.m_dim.factor) * int(bbg.k_dim.factor)
                if bbg.a_batched
                else int(bbg.b_dim.factor)
                * int(bbg.k_dim.factor)
                * int(bbg.n_dim.factor)
            )
            fp16_scratch_by_sym[b_sid] = max(fp16_scratch_by_sym.get(b_sid, 0), dyn_fac)
            for ch in (bbg.a_step, bbg.b_step):
                is_const_wt = (
                    ch not in dyn_slot_id
                    and ch not in mutable_static_steps
                    and ch in static_offsets
                )
                is_mut_input_wt = (
                    ch in mutable_static_steps
                    and ch not in dyn_slot_id
                    and ch in static_offsets
                    and plan.steps[ch].node.op == "input"
                    and plan.steps[ch].node.spec.dtype == "float32"
                )
                is_comp_wt = _can_precast_computed_static_wt(ch)
                if (
                    is_const_wt or is_mut_input_wt or is_comp_wt
                ) and ch not in fp16_weight_map:
                    elems = int(plan.steps[ch].node.spec.size)
                    off16 = aligned(fp16_weights_bytes)
                    fp16_weight_map[ch] = (off16, elems)
                    fp16_weights_bytes = off16 + elems * 2
                    if is_mut_input_wt:
                        mutable_fp16_weight_steps.add(ch)
                    elif is_comp_wt:
                        computed_fp16_weight_steps.add(ch)
        for i, rgg in sorted(run_grouped_gemms.items()):
            st = plan.steps[i]
            if st.node.spec.dtype != "float32":
                continue
            assert rgg.m_dim.sym is not None
            m_sid = sym_ids[rgg.m_dim.sym]
            a_fac = rgg.b_total * int(rgg.m_dim.factor) * int(rgg.k_dim.factor)
            fp16_scratch_by_sym[m_sid] = max(fp16_scratch_by_sym.get(m_sid, 0), a_fac)
            if (
                rgg.w_step in mutable_static_steps
                and rgg.w_step not in dyn_slot_id
                and rgg.w_step in static_offsets
                and plan.steps[rgg.w_step].node.op == "input"
                and plan.steps[rgg.w_step].node.spec.dtype == "float32"
            ):
                if rgg.w_step not in fp16_weight_map:
                    elems = int(plan.steps[rgg.w_step].node.spec.size)
                    off16 = aligned(fp16_weights_bytes)
                    fp16_weight_map[rgg.w_step] = (off16, elems)
                    fp16_weights_bytes = off16 + elems * 2
                    mutable_fp16_weight_steps.add(rgg.w_step)
            elif _can_precast_computed_static_wt(rgg.w_step):
                if rgg.w_step not in fp16_weight_map:
                    elems = int(plan.steps[rgg.w_step].node.spec.size)
                    off16 = aligned(fp16_weights_bytes)
                    fp16_weight_map[rgg.w_step] = (off16, elems)
                    fp16_weights_bytes = off16 + elems * 2
                    computed_fp16_weight_steps.add(rgg.w_step)
            elif rgg.w_step in mutable_static_steps:
                w_sz = int(plan.steps[rgg.w_step].node.spec.size) + 128
                fp16_scratch_static = max(fp16_scratch_static, w_sz)
                fp16_scratch_pad = max(fp16_scratch_pad, w_sz)
            elif (
                rgg.w_step not in dyn_slot_id
                and rgg.w_step in static_offsets
                and rgg.w_step not in fp16_weight_map
            ):
                elems = int(plan.steps[rgg.w_step].node.spec.size)
                off16 = aligned(fp16_weights_bytes)
                fp16_weight_map[rgg.w_step] = (off16, elems)
                fp16_weights_bytes = off16 + elems * 2
        for _spec_im in inline_mma_absorbed.values():
            _wb_im = _spec_im.b_step
            if _wb_im not in dyn_slot_id and _wb_im in static_offsets:
                if _wb_im not in fp16_weight_map:
                    elems = int(plan.steps[_wb_im].node.spec.size)
                    off16 = aligned(fp16_weights_bytes)
                    fp16_weight_map[_wb_im] = (off16, elems)
                    fp16_weights_bytes = off16 + elems * 2
                if _wb_im in mutable_static_steps:
                    mutable_fp16_weight_steps.add(_wb_im)
        for _fscr_w in fsc_regions:
            if not _fscr_w.use_mma:
                continue
            for _stg_w in _fscr_w.stages:
                _wb_f = _stg_w.weight_step
                if _wb_f not in dyn_slot_id and _wb_f in static_offsets:
                    if _wb_f not in fp16_weight_map:
                        elems = int(plan.steps[_wb_f].node.spec.size)
                        off16 = aligned(fp16_weights_bytes)
                        fp16_weight_map[_wb_f] = (off16, elems)
                        fp16_weights_bytes = off16 + elems * 2
                    if _wb_f in mutable_static_steps:
                        if plan.steps[_wb_f].node.op == "input":
                            mutable_fp16_weight_steps.add(_wb_f)
                        elif _can_precast_computed_static_wt(_wb_f):
                            computed_fp16_weight_steps.add(_wb_f)

    # 6b. Detect SymAxisLocal -> FP16 cuBLAS GEMM pairs (both vec_ew and SMEM regions!)
    #     where we can fuse FP16 conversion directly into the producer kernel and skip
    #     the separate cast_f32_to_f16_vec launch! When the GEMM is the ONLY consumer
    #     of `a_step`, skip the FP32 HBM write too.
    fused_fp16_reg_step: dict[
        int, tuple[int, bool]
    ] = {}  # reg_id -> (a_step, skip_fp32_store)
    fused_fp16_gemms: set[int] = set()
    if use_lowp_gemm:
        sorted_gemms = sorted(gemm_steps)
        all_scratch_gemm_steps = sorted(
            set(gemm_steps) | set(broadcast_batched_gemms) | set(run_grouped_gemms)
        )
        for g_idx_pos, g_step in enumerate(sorted_gemms):
            st = plan.steps[g_step]
            if st.node.spec.dtype != "float32" or g_step in interleaved_a_src:
                continue
            kind = str(st.gemm)
            swapped = kind.startswith("direct-swap-")
            flags = kind.removeprefix("direct-swap-").removeprefix("direct-")
            trans_a = flags[0] == "T"
            a_step, b_step = (
                (st.inputs[1], st.inputs[0])
                if swapped
                else (st.inputs[0], st.inputs[1])
            )
            b_dim_f, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if b_dim_f.is_static and b_dim_f.factor == 1:
                if trans_a or b_step not in fp16_weight_map:
                    continue
            elif b_dim_f.is_static and b_dim_f.factor > 1:
                if b_step not in fp16_weight_map:
                    continue
            else:
                if b_step not in dyn_slot_id:
                    continue
            if a_step not in dyn_slot_id or a_step in fp16_dyn_steps:
                continue
            reg = step_to_region.get(a_step)
            if (
                reg is None
                or reg.region_id in fused_fp16_reg_step
                or any(s in inline_gemm_absorbed for s in reg.steps)
                or _leading_sym_axis(sym_shapes[a_step], reg.sym_name) is None
            ):
                continue
            prev_gemm = sorted_gemms[g_idx_pos - 1] if g_idx_pos > 0 else -1
            if prev_gemm > reg.steps[0]:
                continue
            if any(reg.steps[0] < s_mid < g_step for s_mid in all_scratch_gemm_steps):
                continue
            skip_fp32 = all_consumers[a_step] == {g_step}
            fused_fp16_reg_step[reg.region_id] = (a_step, skip_fp32)
            fused_fp16_gemms.add(g_step)

    # 7. Emit kernels & dispatch sequence!
    kernel_defs: list[str] = []
    uses_cusolver = False
    uses_conv_gemm = False
    uses_dynk_gemm_tn_64 = False
    uses_dynk_gemm_tn_64_b2 = False
    uses_dynk_gemm_tn_64_sum2 = False
    uses_dynk_gemm_tn_narrow = False
    uses_dynk_gemm_tn_narrow_b2 = False
    uses_dynk_gemm_tn_narrow_sum2 = False
    uses_dynk_gemm_tn_wmma = False
    uses_dynk_gemm_tn_wmma_b2 = False
    uses_dynk_gemm_tn_wmma_sum2 = False
    _dynk_target_ctas_per_sm = min(
        4, max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))
    )

    def _dynk_tn_size_ok(m_v: int, n_v: int) -> bool:
        """Size gate for split-K dynamic-K TN GEMM kernels (tiled across grid_dk).

        Lifts the legacy 8192-element cap to full `128x128` (<=2x2 64x64 WMMA
        spatial tiles, <=2x operand reads) so `96x96` and `128x128` weight
        gradients avoid cuBLAS serialization + `fp16_scratch` casts, while
        letting `>128` matrices (where 3x3+ tiling amplifies HBM traffic) stay
        on cuBLAS's large-tile Tensor Core kernels.
        """
        if use_lowp_gemm:
            return m_v <= 128 and n_v <= 128
        return m_v <= 128 and n_v <= 128 and (m_v * n_v) <= 16384

    def _dynk_splitk_params(
        el_v: int, *, gxy_v: int = 1, wmma_v: bool = True
    ) -> tuple[int, str]:
        """Hardware-parameterized (target_ctas_per_sm, k_per_cta_expr) for split-K TN GEMMs.

        Balances single-kernel SM saturation against multi-stream concurrency
        (preserving 4-stream overlap across lanes[0..3] on small/medium output
        tiles while scaling `max_sk` up to `_dynk_target_ctas_per_sm` for wide
        tiled outputs `M*N > 16384`).
        """
        sk_m = 1 if el_v <= 4096 else (2 if el_v <= 16384 else _dynk_target_ctas_per_sm)
        if el_v <= 512:
            kc = "(K_g64 >= 16384LL ? 1024LL : 512LL)"
        elif el_v <= 2048:
            kc = "(K_g64 >= 16384LL ? 512LL : 256LL)"
        elif wmma_v and gxy_v == 1:
            kc = "(K_g64 >= 24576LL ? 512LL : 256LL)"
        else:
            kc = "256LL"
        return sk_m, kc

    uses_lowp_bcast_a_gemm = False
    uses_lowp_bcast_a_tiled_gemm = False
    uses_auto_csr = False
    # Identify static_arena computed buffers whose byte intervals are strictly
    # disjoint from all other non-aliased static buffers so their initial
    # zeroing (e.g. split-K / chunk-accumulated weight gradients) can be fused
    # into one batched zero_static_batch launch at eval entry instead of
    # hundreds of per-GEMM cudaMemsetAsync calls.
    _static_intervals: list[tuple[int, int, int]] = []
    for _si, _soff in static_offsets.items():
        if (
            _si in gemm_beta1_alias
            or _si in zero_add_alias
            or _si in static_identity_alias
        ):
            continue
        _snd = plan.steps[_si].node
        _snb = int(math.prod(d.factor for d in sym_shapes[_si])) * int(
            _snd.spec.itemsize
        )
        if _snb > 0:
            _static_intervals.append((_soff, _soff + _snb, _si))
    for _ti_key, _toff in table_offsets.items():
        if (
            isinstance(_ti_key, tuple)
            and len(_ti_key) >= 2
            and isinstance(_ti_key[1], int)
        ):
            _static_intervals.append((_toff, _toff + max(1, _ti_key[1]), -1))
    _static_intervals.sort()
    disjoint_static_zero_steps: set[int] = set()
    _running_max_hi = 0
    for _idx_iv, (_lo_iv, _hi_iv, _si) in enumerate(_static_intervals):
        _ov_prev = _running_max_hi > _lo_iv
        _running_max_hi = max(_running_max_hi, _hi_iv)
        if _si < 0 or _si in pinned_load_time_static:
            continue
        if plan.steps[_si].node.op in ("input", "constant"):
            continue
        _ov_next = (
            _idx_iv + 1 < len(_static_intervals)
            and _static_intervals[_idx_iv + 1][0] < _hi_iv
        )
        if not _ov_prev and not _ov_next:
            disjoint_static_zero_steps.add(_si)
    batched_static_zero_ranges: dict[int, int] = {}  # static_off -> nbytes
    # Pass 3A (In-Place Static Weight-Gradient Add-of-GEMM Fusion):
    # In second-order AD (and multi-branch training), parameter weight gradients
    # take the form `dW = sum_k c_k * (A_k^T @ B_k)` where every child is a
    # single-consumer static-output dynamic-K GEMM with the exact same shape.
    # Redirecting every child GEMM to accumulate directly into `dW`'s static
    # buffer (pre-zeroed once by `zero_static_batch` when disjoint, or by the
    # earliest child otherwise) elides the trailing elementwise add kernel and
    # all redundant intermediate static gradient buffers/zeros.
    static_gemm_add_elided: set[int] = set()
    static_gemm_add_target: dict[int, int] = {}
    static_gemm_add_scale: dict[int, float] = {}
    static_gemm_add_beta1: set[int] = set()
    static_gemm_add_read_target: set[int] = set()
    for _add_s, _st_a in enumerate(plan.steps):
        if (
            is_dynamic_step[_add_s]
            or _st_a.virtual
            or _st_a.node.op != "add"
            or _st_a.node.spec.dtype != "float32"
            or _add_s not in static_offsets
            or _add_s in pinned_load_time_static
            or _add_s in computed_fp16_weight_steps
            or _add_s in csr_absorbed
            or _add_s in bss_absorbed
            or _add_s in mlp_absorbed
            or _add_s in uniform_constants
            or _add_s in step_to_region
        ):
            continue
        _a_ins = _st_a.inputs
        if len(_a_ins) < 2 or len(set(_a_ins)) != len(_a_ins):
            continue
        _a_coeffs = tuple(
            float(Fraction(*cf)) for cf in _st_a.node.attrs["coefficients"]
        )
        if any(cf == 0.0 for cf in _a_coeffs):
            continue
        _ok_add = True
        for _ch_a in _a_ins:
            if (
                _ch_a not in gemm_steps
                or _ch_a in broadcast_batched_gemms
                or _ch_a in run_grouped_gemms
                or _ch_a in step_to_region
                or is_dynamic_step[_ch_a]
                or plan.steps[_ch_a].virtual
                or _ch_a in dyn_slot_id
                or _ch_a in output_step_set
                or _ch_a in pinned_load_time_static
                or _ch_a in gemm_beta1_alias
                or _ch_a in concat_gemm_elided
                or _ch_a in static_gemm_add_target
                or _ch_a in csr_absorbed
                or _ch_a in bss_absorbed
                or _ch_a in mlp_absorbed
                or plan.steps[_ch_a].node.spec.dtype != "float32"
                or sym_shapes[_ch_a] != sym_shapes[_add_s]
                or all_consumers[_ch_a] != {_add_s}
                or not depends_on_dyn_input[_ch_a]
            ):
                _ok_add = False
                break
            _bd_c, _md_c, _nd_c, _kd_c = _gemm_sym_dims(plan, _ch_a, sym_shapes)
            if not (_bd_c.is_static and not _kd_c.is_static):
                _ok_add = False
                break
        if not _ok_add:
            continue
        static_gemm_add_elided.add(_add_s)
        _chs_ord = sorted(_a_ins)
        if _add_s not in disjoint_static_zero_steps:
            # Give this fused add-of-GEMM target a dedicated disjoint slot at
            # the tail of static_arena so early child GEMMs cannot alias an
            # overlapping intermediate static buffer that is still live between
            # min(_a_ins) and _add_s, and so zero_static_batch can pre-zero all
            # fused gradient buffers in one launch.
            static_arena_bytes = (static_arena_bytes + 15) & ~15
            _new_add_off = static_arena_bytes
            static_arena_bytes += int(_st_a.node.spec.size) * 4
            static_arena_bytes = (static_arena_bytes + 15) & ~15
            static_offsets[_add_s] = _new_add_off
            disjoint_static_zero_steps.add(_add_s)
            for _om in outputs_meta.values():
                if not _om["is_dynamic"] and _om["step"] == _add_s:
                    _ps_idx = _om["slot"]
                    public_slots[_ps_idx] = (
                        False,
                        _new_add_off,
                        public_slots[_ps_idx][2],
                    )
        batched_static_zero_ranges[static_offsets[_add_s]] = (
            int(_st_a.node.spec.size) * 4
        )
        for _ch_a in _chs_ord:
            static_gemm_add_beta1.add(_ch_a)
        for _ch_a in _chs_ord[1:]:
            static_gemm_add_read_target.add(_ch_a)
        for _ch_a, _cf_a in zip(_a_ins, _a_coeffs, strict=True):
            static_gemm_add_target[_ch_a] = _add_s
            static_gemm_add_scale[_ch_a] = _cf_a

    # Pass 3A-Dual (Dual-Sum Dynamic-K Weight-Gradient Fusion):
    # Hook onto Pass 3A (`static_gemm_add_elided`) to fuse pairs of same-shape,
    # same-K `TN` dynamic-K contractions `C += alpha0*(A0^T@B0) + alpha1*(A1^T@B1)`
    # into ONE single split-K CTA kernel anchored at the later step `g1`,
    # reusing 1x SMEM + 1x FP32 accumulator registers sequentially (or loading A
    # once when A0 == A1). Chunk-safety guard: only pair across the same phase
    # on high-cardinality chunked axes so no dynamic operand crosses a chunk
    # segment boundary.
    _beta1_aliased_dyn_slots: set[int] = {
        dyn_slot_id[s_b1] for s_b1 in gemm_beta1_alias if s_b1 in dyn_slot_id
    }
    dual_sum_dynk_partner: dict[int, int] = {}  # g1 (anchor) -> g0 (elided)
    dual_sum_dynk_elided: set[int] = set()  # {g0, ...}
    _ds2_meta: dict[
        int, tuple[int, int, int, int, SymDim]
    ] = {}  # g -> (a, b, m, n, kd)
    _ds2_nodes_proxy = [(st.node, st.inputs) for st in plan.steps]
    _ds2_step_sym = [_sym_product(sym_shapes[k]).sym for k in range(len(plan.steps))]
    _ds2_phase_cache: dict[str, list[int]] = {}
    _ds2_idx_targets = frozenset((index_target_symbols or {}).values())
    for _add_s in sorted(static_gemm_add_elided):
        _a_ins_d = plan.steps[_add_s].inputs
        _cands_by_sig: dict[tuple[int, int, SymDim], list[int]] = {}
        for _cg in sorted(_a_ins_d):
            if (
                _cg in broadcast_batched_gemms
                or _cg in run_grouped_gemms
                or _cg in step_to_region
                or _cg in dyn_slot_id
                or _cg in csr_absorbed
                or _cg in bss_absorbed
                or _cg in mlp_absorbed
                or _cg in interleaved_a_src
                or _cg in interleaved_b_src
                or plan.steps[_cg].virtual
                or plan.steps[_cg].node.spec.dtype != "float32"
            ):
                continue
            _bd_d, _md_d, _nd_d, _kd_d = _gemm_sym_dims(plan, _cg, sym_shapes)
            if not (
                _bd_d.is_static
                and _bd_d.factor == 1
                and not _kd_d.is_static
                and _kd_d.sym is not None
                and _md_d.is_static
                and _nd_d.is_static
            ):
                continue
            _kind_d = str(plan.steps[_cg].gemm)
            _sw_d = _kind_d.startswith("direct-swap-")
            _fl_d = _kind_d.removeprefix("direct-swap-").removeprefix("direct-")
            if not (_fl_d[0] == "T" and _fl_d[1] == "N"):
                continue
            _as_d, _bs_d = (
                (plan.steps[_cg].inputs[1], plan.steps[_cg].inputs[0])
                if _sw_d
                else (plan.steps[_cg].inputs[0], plan.steps[_cg].inputs[1])
            )
            if _sw_d:
                _md_d, _nd_d = _nd_d, _md_d
            _mv_d, _nv_d = int(_md_d.factor), int(_nd_d.factor)
            if not _dynk_tn_size_ok(_mv_d, _nv_d):
                continue
            if (
                _as_d in concat_gemm_elided
                or _bs_d in concat_gemm_elided
                or _as_d not in dyn_slot_id
                or _bs_d not in dyn_slot_id
                or dyn_slot_id[_as_d] in _beta1_aliased_dyn_slots
                or dyn_slot_id[_bs_d] in _beta1_aliased_dyn_slots
            ):
                continue
            _ds2_meta[_cg] = (_as_d, _bs_d, _mv_d, _nv_d, _kd_d)
            _cands_by_sig.setdefault((_mv_d, _nv_d, _kd_d), []).append(_cg)
        for (_mv_d, _nv_d, _kd_d), _cg_list in _cands_by_sig.items():
            if len(_cg_list) < 2:
                continue
            _sym_d = _kd_d.sym
            assert _sym_d is not None
            _is_low_card = (len(sym_order) > 1) and (_sym_d in _ds2_idx_targets)
            if not _is_low_card and _sym_d not in _ds2_phase_cache:
                _ep_d, _, _ = _compute_phases(_ds2_nodes_proxy, _ds2_step_sym, _sym_d)
                _ds2_phase_cache[_sym_d] = _ep_d
            _used_d: set[int] = set()
            for _i0, _g0_d in enumerate(_cg_list):
                if _i0 in _used_d:
                    continue
                for _i1 in range(_i0 + 1, len(_cg_list)):
                    if _i1 in _used_d:
                        continue
                    _g1_d = _cg_list[_i1]
                    if not _is_low_card:
                        _ep_s = _ds2_phase_cache[_sym_d]
                        if _ep_s[_g0_d] != _ep_s[_g1_d]:
                            continue
                    dual_sum_dynk_partner[_g1_d] = _g0_d
                    dual_sum_dynk_elided.add(_g0_d)
                    _used_d.add(_i0)
                    _used_d.add(_i1)
                    break

    # Pass 3B (Generalized Shared-A Dual-Output Dynamic-K GEMM Fusion):
    # Pair two independent Case 1b dynamic-K weight-gradient GEMMs (A^T @ B0 -> C0,
    # A^T @ B1 -> C1) sharing the exact same activation matrix A and K extent when
    # B1 is already live at g0, fusing both into ONE `dynk_gemm_tn_*_b2` launch
    # that reads A once and halves Split-K launch overhead (e.g., SwiGLU gate/up,
    # attention Q/K/V, or twin projection weight gradients).
    shared_a_b2_partner: dict[int, int] = {}  # g0 -> g1
    shared_a_b2_elided: set[int] = set()  # {g1, ...}
    _sb2_meta: dict[int, tuple[int, int, int, int, SymDim, int, int, int]] = {}
    for _gi in sorted(gemm_steps):
        if (
            _gi in dual_sum_dynk_partner
            or _gi in dual_sum_dynk_elided
            or _gi in broadcast_batched_gemms
            or _gi in run_grouped_gemms
            or _gi in step_to_region
            or _gi in dyn_slot_id
            or _gi in csr_absorbed
            or _gi in bss_absorbed
            or _gi in mlp_absorbed
            or plan.steps[_gi].virtual
            or plan.steps[_gi].node.spec.dtype != "float32"
        ):
            continue
        _bd, _md, _nd, _kd = _gemm_sym_dims(plan, _gi, sym_shapes)
        if not (
            _bd.is_static
            and _bd.factor == 1
            and not _kd.is_static
            and _md.is_static
            and _nd.is_static
        ):
            continue
        _kind = str(plan.steps[_gi].gemm)
        _sw = _kind.startswith("direct-swap-")
        _fl = _kind.removeprefix("direct-swap-").removeprefix("direct-")
        if not (_fl[0] == "T" and _fl[1] == "N"):
            continue
        _as, _bs = (
            (plan.steps[_gi].inputs[1], plan.steps[_gi].inputs[0])
            if _sw
            else (plan.steps[_gi].inputs[0], plan.steps[_gi].inputs[1])
        )
        if _sw:
            _md, _nd = _nd, _md
        if (
            _as in concat_gemm_elided
            or _bs in concat_gemm_elided
            or _as not in dyn_slot_id
            or _bs not in dyn_slot_id
        ):
            continue
        _mv, _nv = int(_md.factor), int(_nd.factor)
        _is_wide_b2 = 16 <= _mv <= 64 and 8 <= _nv <= 64 and (_nv % 8 == 0)
        _is_narrow_b2 = (
            (not _is_wide_b2)
            and 4 <= _mv <= 32
            and (_mv % 4 == 0)
            and 4 <= _nv <= 8
            and (_nv % 4 == 0)
        )
        if not (_is_wide_b2 or _is_narrow_b2):
            continue
        _cout = static_gemm_add_target.get(_gi, _gi)
        if _cout not in static_offsets:
            continue
        _sb2_meta[_gi] = (
            _as,
            _bs,
            _mv,
            _nv,
            _kd,
            _cout,
            int(_bs in fp16_dyn_steps),
            int(_is_narrow_b2),
        )
    _sb2_by_a: dict[tuple[int, SymDim, int, int, int], list[int]] = {}
    for _gi, (_as, _bs, _mv, _nv, _kd, _cout, _blp, _is_nr_b2) in _sb2_meta.items():
        _sb2_by_a.setdefault((_as, _kd, _mv, _blp, _is_nr_b2), []).append(_gi)
    for _glist in _sb2_by_a.values():
        if len(_glist) < 2:
            continue
        _used_idx: set[int] = set()
        for _idx0, _g0 in enumerate(_glist):
            if _idx0 in _used_idx:
                continue
            _as0, _bs0, _mv0, _nv0, _kd0, _cout0, _blp0, _is_nr0 = _sb2_meta[_g0]
            for _idx1 in range(_idx0 + 1, len(_glist)):
                if _idx1 in _used_idx:
                    continue
                _g1 = _glist[_idx1]
                _as1, _bs1, _mv1, _nv1, _kd1, _cout1, _blp1, _is_nr1 = _sb2_meta[_g1]
                if _is_nr0:
                    if _nv0 + _nv1 > 16:
                        continue
                else:
                    if _nv0 + _nv1 > 128:
                        continue
                    if use_lowp_gemm and (_nv0 + _nv1) > 64 and _mv0 > 32:
                        continue
                if _cout0 == _cout1:
                    continue
                # Require b1 already live at g0 (zero lifetime extension / chunk-safe)
                # and c_out_1 disjoint-prezeroed so atomicAdd at g0 is always safe.
                if _bs1 >= _g0:
                    continue
                if _cout1 not in disjoint_static_zero_steps:
                    continue
                # Ensure g0 and g1 are close (no intermediate consumer of c_out_1).
                if any(
                    _g0 <= _cu < _g1
                    for _cu in all_consumers.get(_cout1, ())
                    if _cu >= 0
                ):
                    continue
                batched_static_zero_ranges[static_offsets[_cout1]] = _mv1 * _nv1 * 4
                if _cout0 in disjoint_static_zero_steps:
                    batched_static_zero_ranges[static_offsets[_cout0]] = _mv0 * _nv0 * 4
                shared_a_b2_partner[_g0] = _g1
                shared_a_b2_elided.add(_g1)
                _used_idx.add(_idx0)
                _used_idx.add(_idx1)
                break
    auto_csr_dst_idx_slot: int | None = None
    canonical_csr_map_slot: int | None = None
    if (
        has_row_edge
        and sym_roles.canonical_dst_idx_step is not None
        and sym_roles.canonical_dst_idx_step in dyn_slot_id
    ):
        canonical_csr_map_slot = dyn_slot_id[sym_roles.canonical_dst_idx_step]
    nl_receiver_csr_budget = ReceiverCsrBudget.from_target(plan.target)
    nl_receiver_csr_launches: dict[int, tuple[str, str, str]] = {}
    load_time_stmts: list[str] = []
    topo_eval_stmts: list[str] = []
    eval_stmts: list[str] = []
    eval_dag_ops: list[DagOp] = []
    eval_step_ranges: list[tuple[int, int]] = []
    # Per-op symbolic-axis chunking metadata (never derived from emitted C++ text).
    eval_chunk_info: list[EvalChunkInfo] = []
    emitted_computed_fp16_casts: set[int] = set()

    # Precompute canonical receiver index step (e.g. dst_idx) for receiver-band analysis.
    _rb_dst_idx_step = sym_roles.canonical_dst_idx_step
    _rb_dst_idx_name = (
        plan.steps[_rb_dst_idx_step].node.attrs.get("name")
        if _rb_dst_idx_step is not None
        else None
    )
    _rb_node_sym = (
        (index_target_symbols or {}).get(_rb_dst_idx_name)
        if _rb_dst_idx_name is not None
        else None
    ) or row_sym
    _rb_node_sid = sym_ids.get(_rb_node_sym, -1) if _rb_node_sym is not None else -1

    def _unwrap_idx_step(s_idx: int) -> int:
        cur = s_idx
        seen: set[int] = set()
        while cur not in seen:
            seen.add(cur)
            st_c = plan.steps[cur]
            if st_c.node.op in ("reshape", "stop_gradient") and len(st_c.inputs) == 1:
                cur = st_c.inputs[0]
                continue
            break
        return cur

    def _classify_step_node_reads(
        step_ids: typing.Iterable[int],
    ) -> tuple[frozenset[int], frozenset[int]]:
        """Classify materialized ``node_sym`` slot reads into dst_idx-only vs non-dst."""
        if _rb_node_sid < 0 or _rb_dst_idx_step is None:
            return frozenset(), frozenset()
        dst_only_cands: set[int] = set()
        non_dst_reads: set[int] = set()
        all_s: set[int] = set()
        for s_root in step_ids:
            all_s.add(s_root)
            all_s.update(_collect_virtual_deps(plan, s_root))
        for s_cur in all_s:
            st_c = plan.steps[s_cur]
            nd_c = st_c.node
            is_dst_sel = (
                nd_c.op == "runtime_indexed_select"
                and len(st_c.inputs) == 2
                and tuple(nd_c.attrs.get("axes", ())) == (0,)
                and _unwrap_idx_step(st_c.inputs[1]) == _rb_dst_idx_step
            )
            for inp_pos, ch in enumerate(st_c.inputs):
                ch_b = ch
                seen_v: set[int] = set()
                while ch_b not in seen_v and plan.steps[ch_b].virtual:
                    seen_v.add(ch_b)
                    v_nd = plan.steps[ch_b].node
                    if (
                        v_nd.op
                        in (
                            "reshape",
                            "broadcast",
                            "slice",
                            "transpose",
                            "stop_gradient",
                        )
                        and len(plan.steps[ch_b].inputs) == 1
                    ):
                        ch_b = plan.steps[ch_b].inputs[0]
                        continue
                    break
                if ch_b in dyn_slot_id:
                    sl_b = dyn_slot_id[ch_b]
                    if dyn_slot_specs[sl_b][0] == _rb_node_sid:
                        if is_dst_sel and inp_pos == 0:
                            dst_only_cands.add(sl_b)
                        else:
                            non_dst_reads.add(sl_b)
        return frozenset(dst_only_cands - non_dst_reads), frozenset(non_dst_reads)

    def _is_pure_pointwise_node_op(
        step_ids: typing.Iterable[int],
        writes_rw: typing.Iterable[typing.Any],
        reads_rw: typing.Iterable[typing.Any],
        *,
        uses_offs_ptr: bool = False,
    ) -> bool:
        """Return True iff every step in ``step_ids`` is strictly pointwise on leading ``node_sym``."""
        if _rb_node_sym is None or _rb_node_sid < 0 or uses_offs_ptr:
            return False
        for sl in (*writes_rw, *reads_rw):
            if isinstance(sl, int):
                if dyn_slot_specs[sl][0] != _rb_node_sid:
                    return False
                st_sl = dyn_slot_step[sl]
                sh_sl = sym_shapes[st_sl]
                if not (
                    sh_sl
                    and sh_sl[0] == SymDim(_rb_node_sym, 1)
                    and all(d.is_static for d in sh_sl[1:])
                ):
                    return False
        all_s: set[int] = set()
        for s_root in step_ids:
            all_s.add(s_root)
            all_s.update(_collect_virtual_deps(plan, s_root))
        for s_cur in all_s:
            op_c = plan.steps[s_cur].node.op
            if op_c in (
                "runtime_indexed_select",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
                "gather",
                "scatter_add",
                "reduce",
                "einsum",
                "sampled_contract",
            ):
                return False
        return True

    def _add_eval(
        stmt: str,
        step_start: int,
        step_end: int,
        writes: typing.Iterable[typing.Any],
        reads: typing.Iterable[typing.Any],
        *,
        uses_cublas: bool = False,
        force_lane0: bool = False,
        cost: int = 1,
        chunk_sym: str | None = None,
        chunk_kind: str = "none",
        pre_zero_stmt: str = "",
        chunk_stmt: str = "",
        mode1_band_stmt: str = "",
        mode2_chunk_stmt: str = "",
        reads_scratch: bool = False,
        writes_scratch: bool = False,
        scratch_producer_op: int | None = None,
        coalescing_barrier: bool = False,
        accum_writes: typing.Iterable[typing.Any] = (),
        is_dst_csr_reduction: bool = False,
        is_pointwise_node_op: bool = False,
        reads_dst_only_node_slots: frozenset[int] = frozenset(),
        reads_non_dst_node_slots: frozenset[int] = frozenset(),
    ) -> int:
        op_id = len(eval_stmts)
        if computed_fp16_weight_steps:
            cast_suffix_parts: list[str] = []
            for _cw in range(step_start, step_end + 1):
                if (
                    _cw in computed_fp16_weight_steps
                    and _cw not in emitted_computed_fp16_casts
                ):
                    emitted_computed_fp16_casts.add(_cw)
                    _off16_cw, _el_cw = fp16_weight_map[_cw]
                    cast_suffix_parts.append(
                        f"\n  {lowp_cast_kname}<<<static_cast<int>(({_el_cw}LL + 1023LL) / 1024LL), 256, 0, stream>>>("
                        f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[_cw]}ULL), "
                        f"reinterpret_cast<{lowp_ty}*>(ctx->fp16_weights_arena + {_off16_cw}ULL), {_el_cw}LL);"
                    )
            if cast_suffix_parts:
                _csuf = "".join(cast_suffix_parts)
                stmt = stmt + _csuf
                if chunk_stmt:
                    chunk_stmt = chunk_stmt + _csuf
                if mode1_band_stmt:
                    mode1_band_stmt = mode1_band_stmt + _csuf
                if mode2_chunk_stmt:
                    mode2_chunk_stmt = mode2_chunk_stmt + _csuf
        eval_stmts.append(stmt)
        eval_chunk_info.append(
            EvalChunkInfo(
                chunk_sym=chunk_sym,
                chunk_kind=chunk_kind,
                pre_zero_stmt=pre_zero_stmt,
                chunk_stmt=chunk_stmt or stmt,
                mode1_band_stmt=mode1_band_stmt or chunk_stmt or stmt,
                mode2_chunk_stmt=mode2_chunk_stmt or chunk_stmt or stmt,
                is_dst_csr_reduction=is_dst_csr_reduction,
                is_pointwise_node_op=is_pointwise_node_op,
                reads_dst_only_node_slots=reads_dst_only_node_slots,
                reads_non_dst_node_slots=reads_non_dst_node_slots,
            )
        )
        eval_dag_ops.append(
            DagOp(
                op_id=op_id,
                writes=tuple(writes),
                reads=tuple(reads),
                uses_cublas=uses_cublas,
                cost=cost,
                force_lane0=force_lane0,
                reads_scratch=reads_scratch,
                writes_scratch=writes_scratch,
                scratch_producer_op=scratch_producer_op if reads_scratch else None,
                coalescing_barrier=coalescing_barrier,
                accum_writes=tuple(accum_writes),
            )
        )
        eval_step_ranges.append((step_start, step_end))
        return op_id

    def _static_key(step_idx: int) -> tuple[str, int, int]:
        """Return exact byte-interval resource key for a static_arena buffer."""
        off = static_offsets[step_idx]
        spec = plan.steps[step_idx].node.spec
        nb = int(spec.size * spec.itemsize)
        return ("static_range", off, off + max(1, nb))

    def _static_read_keys(roots: typing.Iterable[int]) -> set[typing.Any]:
        """Collect DAG resource keys for runtime-mutable static_arena reads."""
        out: set[typing.Any] = set()
        for r in roots:
            if not plan.steps[r].virtual and r in mutable_static_steps:
                out.add(_static_key(r))
            for d in (r, *_collect_virtual_deps(plan, r)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch in mutable_static_steps:
                        out.add(_static_key(ch))
        return out

    dynk_prologue_detached_outputs: set[int] = set()
    dynk_prologue_pinned_outputs: set[int] = set()

    def _region_live_steps(
        reg: _NodeLocalRegion,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Prune dead internal/rematerialized steps inside ``reg`` that do not
        feed any live external output or fused epilogue/fp16 output."""
        fused_fp16_r = fused_fp16_reg_step.get(reg.region_id)
        fd_r = fused_dot_by_reg.get(reg.region_id)
        fe_r = fused_dot_epilogue.get(reg.region_id)
        all_s = (*reg.remat_steps, *reg.steps)
        all_set = set(all_s)
        roots: list[int] = [
            s
            for s in reg.steps
            if s in reg.external_outputs
            and s in dyn_slot_id
            and s not in dynk_prologue_detached_outputs
        ]
        if fused_fp16_r is not None:
            roots.append(fused_fp16_r[0])
        if fd_r is not None:
            roots.append(fd_r[1])
        if fe_r is not None:
            roots.append(fe_r[0])
        for u_sc_r, _, _, _, _ in nl_scatter_by_reg.get(reg.region_id, ()):
            roots.append(u_sc_r)
        if not roots:
            return (), ()
        live: set[int] = set()
        al_target_map_lr = dict(reg.smem_alias_targets)
        stk = list(roots)
        while stk:
            u = stk.pop()
            if u in live:
                continue
            live.add(u)
            if u in al_target_map_lr:
                tgt_u = al_target_map_lr[u]
                if tgt_u not in live:
                    stk.append(tgt_u)
                continue
            for ch in support_step_dep_overrides.get(u, plan.steps[u].inputs):
                if ch not in live and (
                    ch in all_set
                    or plan.steps[ch].virtual
                    or ch in reg.smem_inlines
                    or ch in reg.smem_aliases
                ):
                    stk.append(ch)
        return (
            tuple(s for s in reg.remat_steps if s in live),
            tuple(s for s in reg.steps if s in live),
        )

    def _region_rw_slots(
        reg: _NodeLocalRegion,
    ) -> tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]:
        w_slots: set[typing.Any] = set()
        r_slots: set[typing.Any] = set()
        live_remat_r, live_steps_r = _region_live_steps(reg)
        all_s = (*live_remat_r, *live_steps_r)
        all_set = set(all_s)
        zero_ins_r = reg_zero_inputs.get(reg.region_id, set())
        fused_fp16_r = fused_fp16_reg_step.get(reg.region_id)
        fp16_s_r = fused_fp16_r[0] if fused_fp16_r is not None else -1
        fp16_skip_r = fused_fp16_r[1] if fused_fp16_r is not None else False
        for s in live_steps_r:
            if (
                s in reg.external_outputs
                and s in dyn_slot_id
                and s not in dynk_prologue_detached_outputs
                and not (s == fp16_s_r and fp16_skip_r)
            ):
                w_slots.add(dyn_slot_id[s])
        fd_r = fused_dot_by_reg.get(reg.region_id)
        fe_r = fused_dot_epilogue.get(reg.region_id)
        if fd_r is not None and fe_r is None and fd_r[0] in dyn_slot_id:
            w_slots.add(dyn_slot_id[fd_r[0]])
        if fe_r is not None:
            ea_s, tot_s = fe_r
            if ea_s in dyn_slot_id:
                w_slots.add(dyn_slot_id[ea_s])
            if tot_s is not None:
                w_slots.add(
                    dyn_slot_id[tot_s] if tot_s in dyn_slot_id else _static_key(tot_s)
                )
            for dd in (ea_s, *_collect_virtual_deps(plan, ea_s)):
                for ch in plan.steps[dd].inputs:
                    if not plan.steps[ch].virtual and ch in dyn_slot_id:
                        r_slots.add(dyn_slot_id[ch])
                    elif not plan.steps[ch].virtual and ch in mutable_static_steps:
                        r_slots.add(_static_key(ch))
        for s in all_s:
            for ch in _eff_nonvirt_deps(s):
                if ch in zero_ins_r:
                    continue
                if (
                    ch in dyn_slot_id
                    and ch not in reg.smem_offsets
                    and ch not in reg.smem_inlines
                    and (ch not in all_set or ch in reg.external_outputs)
                ):
                    r_slots.add(dyn_slot_id[ch])
                elif ch in mutable_static_steps:
                    r_slots.add(_static_key(ch))
        for _u_sc_r, sc_s_r, map_s_r, _, _ in nl_scatter_by_reg.get(reg.region_id, ()):
            if sc_s_r in dyn_slot_id:
                w_slots.add(dyn_slot_id[sc_s_r])
            if map_s_r in dyn_slot_id:
                r_slots.add(dyn_slot_id[map_s_r])
        return tuple(w_slots), tuple(r_slots)

    _pro_res = build_dynk_prologues(
        DynkPrologueContext(
            _beta1_aliased_dyn_slots=_beta1_aliased_dyn_slots,
            _region_live_steps=_region_live_steps,
            _sb2_meta=_sb2_meta,
            _static_read_keys=_static_read_keys,
            all_consumers=all_consumers,
            broadcast_batched_gemms=broadcast_batched_gemms,
            bss_absorbed=bss_absorbed,
            concat_gemm_elided=concat_gemm_elided,
            csr_absorbed=csr_absorbed,
            dual_sum_dynk_elided=dual_sum_dynk_elided,
            dual_sum_dynk_partner=dual_sum_dynk_partner,
            dyn_slot_id=dyn_slot_id,
            dyn_slot_specs=dyn_slot_specs,
            dynk_prologue_detached_outputs=dynk_prologue_detached_outputs,
            dynk_prologue_pinned_outputs=dynk_prologue_pinned_outputs,
            fp16_dyn_steps=fp16_dyn_steps,
            fused_dot_by_reg=fused_dot_by_reg,
            fused_dot_epilogue=fused_dot_epilogue,
            fused_fp16_reg_step=fused_fp16_reg_step,
            gemm_steps=gemm_steps,
            lowp_1_to_f=lowp_1_to_f,
            lowp_2_to_f2=lowp_2_to_f2,
            lowp_f2_to_2=lowp_f2_to_2,
            lowp_ty=lowp_ty,
            lowp_ty2=lowp_ty2,
            mlp_absorbed=mlp_absorbed,
            mutable_static_steps=mutable_static_steps,
            node_invariant_widths=node_invariant_widths,
            output_step_set=output_step_set,
            plan=plan,
            prefix=prefix,
            reg_zero_inputs=reg_zero_inputs,
            run_grouped_gemms=run_grouped_gemms,
            shared_a_b2_elided=shared_a_b2_elided,
            shared_a_b2_partner=shared_a_b2_partner,
            static_offsets=static_offsets,
            step_to_region=step_to_region,
            sym_ids=sym_ids,
            sym_order=sym_order,
            sym_shapes=sym_shapes,
            table_offsets=table_offsets,
            topo_invariant_steps=topo_invariant_steps,
            uniform_constants=uniform_constants,
            use_bf16_gemm=use_bf16_gemm,
            use_lowp_gemm=use_lowp_gemm,
        )
    )
    _match_vec_slice_src_for_sym = _pro_res.match_vec_slice_src_for_sym
    _emit_dynk_prologue_kernel = _pro_res.emit_dynk_prologue_kernel
    dynk_b2_a_prologue = _pro_res.dynk_b2_a_prologue
    dynk_concat_b2_a_prologue = _pro_res.dynk_concat_b2_a_prologue
    dynk_prologue_elided_regions = _pro_res.dynk_prologue_elided_regions
    dynk_single_prologue = _pro_res.dynk_single_prologue

    csr_fwd_launch = ""
    csr_bwd_launch = ""
    csr_spline_bytes = 0
    if csr_match is not None:
        (
            csr_code,
            csr_load_stmts,
            csr_fwd_launch,
            csr_bwd_launch,
            csr_spline_bytes,
        ) = emit_factorized_csr_edge_kernels(
            csr_match,
            prefix=prefix,
            spline_off=static_offsets[csr_match.spline_coeffs_step],
            scale_off=static_offsets[csr_match.scale_table_step],
            shift_off=static_offsets[csr_match.shift_table_step],
            mix_off=(
                static_offsets[csr_match.mix_table_step]
                if csr_match.mix_table_step is not None
                else None
            ),
            fwd_out_dyn_slot=dyn_slot_id[csr_match.fwd_scatter_step],
            bwd_in_dyn_slot=dyn_slot_id[
                plan.steps[csr_match.bwd_select_step].inputs[0]
            ],
            fp16_channels=use_fp16_gemm,
        )
        kernel_defs.append(csr_code)
        if csr_load_stmts:
            load_time_stmts.append(csr_load_stmts)

    bss_fwd_launch_by_step: dict[int, str] = {}
    bss_bwd_launch_by_step: dict[int, str] = {}
    if bss_inline_match is not None:
        bm0 = bss_inline_match.bss
        in_code, in_fwd, in_bwd = emit_bss_inline_edge_kernels(
            bss_inline_match,
            plan=plan,
            sym_shapes=sym_shapes,
            prefix=prefix,
            coeffs_static_off=static_offsets[bm0.coeffs_step],
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            fwd_out_dyn_slot=dyn_slot_id[bm0.fwd_scatter_step],
            bwd_in_dyn_slot=dyn_slot_id[bm0.dacc_step],
        )
        kernel_defs.append(in_code)
        bss_fwd_launch_by_step[bm0.fwd_scatter_step] = in_fwd
        bss_bwd_launch_by_step[bss_inline_match.edge_grad_step] = in_bwd
    elif edge_demat_match is not None:
        ed_code, ed_fwd, ed_bwd, ed_load = emit_general_edge_demat_kernels(
            edge_demat_match,
            plan=plan,
            sym_shapes=sym_shapes,
            prefix=prefix,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            fwd_out_dyn_slots=[
                dyn_slot_id[sc.fwd_scatter_step] for sc in edge_demat_match.fwd_scatters
            ],
            bwd_in_dyn_slots=[
                dyn_slot_id[g.d_out_step] if g.d_out_step is not None else None
                for g in edge_demat_match.bwd_gathers
            ],
            target=plan.target,
        )
        kernel_defs.append(ed_code)
        if ed_load:
            load_time_stmts.append(ed_load)
        bss_fwd_launch_by_step[edge_demat_match.fwd_anchor_step] = ed_fwd
        bss_bwd_launch_by_step[edge_demat_match.edge_grad_step] = ed_bwd
    elif edge_gemm_csr_match is not None:
        assert row_sym is not None and edge_sym is not None
        eg_code, eg_fwd, eg_bwd = emit_edge_gemm_csr_kernels(
            edge_gemm_csr_match,
            plan=plan,
            sym_shapes=sym_shapes,
            prefix=prefix,
            sym_n_id=sym_ids[row_sym],
            sym_e_id=sym_ids[edge_sym],
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            edge_vec_dyn_slot=dyn_slot_id[edge_gemm_csr_match.edge_vec_step],
            dst_idx_dyn_slot=dyn_slot_id[edge_gemm_csr_match.dst_idx_step],
            dst_type_e_dyn_slot=(
                dyn_slot_id[edge_gemm_csr_match.dst_type_e_step]
                if edge_gemm_csr_match.dst_type_e_step is not None
                and edge_gemm_csr_match.dst_type_e_step in dyn_slot_id
                else None
            ),
            src_type_e_dyn_slot=(
                dyn_slot_id[edge_gemm_csr_match.src_type_e_step]
                if edge_gemm_csr_match.src_type_e_step is not None
                and edge_gemm_csr_match.src_type_e_step in dyn_slot_id
                else None
            ),
            fwd_out_dyn_slot=dyn_slot_id[edge_gemm_csr_match.fwd_scatter_step],
            bwd_in_dyn_slot=(
                dyn_slot_id[edge_gemm_csr_match.d_out_step]
                if edge_gemm_csr_match.d_out_step is not None
                else None
            ),
            edge_grad_dyn_slot=(
                dyn_slot_id[edge_gemm_csr_match.edge_grad_step]
                if edge_gemm_csr_match.edge_grad_step is not None
                and edge_gemm_csr_match.edge_grad_step in dyn_slot_id
                else None
            ),
        )
        kernel_defs.append(eg_code)
        bss_fwd_launch_by_step[edge_gemm_csr_match.fwd_scatter_step] = eg_fwd
        if edge_gemm_csr_match.edge_grad_step is not None and eg_bwd is not None:
            bss_bwd_launch_by_step[edge_gemm_csr_match.edge_grad_step] = eg_bwd
        # Enable GPU auto-CSR construction for direct dynamic execution mode
        # (skipped at runtime whenever ctx->csr.d_row_ptr is provided by MLIP bridge).
        uses_auto_csr = True
        auto_csr_dst_idx_slot = dyn_slot_id[edge_gemm_csr_match.dst_idx_step]
    else:
        for bm in bss_matches:
            assert row_sym is not None and edge_sym is not None
            h_tab_dyn = (
                dyn_slot_id[bm.h_table_step]
                if bm.h_table_step is not None and bm.h_table_step in dyn_slot_id
                else None
            )
            h_tab_stat = (
                static_offsets[bm.h_table_step]
                if bm.h_table_step is not None and bm.h_table_step not in dyn_slot_id
                else None
            )
            h_idx_dyn = (
                dyn_slot_id[bm.h_idx_step] if bm.h_idx_step is not None else None
            )
            kernel_defs.append(
                emit_bilinear_spline_scatter_kernels(
                    bm,
                    prefix=prefix,
                    coeffs_static_off=static_offsets[bm.coeffs_step],
                    h_table_static_off=h_tab_stat,
                )
            )
            bss_fwd_launch_by_step[bm.fwd_scatter_step] = (
                emit_bilinear_spline_scatter_fwd_call(
                    bm,
                    prefix=prefix,
                    sym_n_id=sym_ids[row_sym],
                    sym_e_id=sym_ids[edge_sym],
                    x_dyn_slot=dyn_slot_id[bm.x_step],
                    b_dyn_slot=dyn_slot_id[bm.b_step],
                    dst_idx_dyn_slot=dyn_slot_id[bm.dst_idx_step],
                    acc_dyn_slot=dyn_slot_id[bm.fwd_scatter_step],
                    h_table_dyn_slot=h_tab_dyn,
                    h_table_static_off=h_tab_stat,
                    h_idx_dyn_slot=h_idx_dyn,
                )
            )
            bss_bwd_launch_by_step[bm.bwd_trigger_step] = (
                emit_bilinear_spline_scatter_bwd_call(
                    bm,
                    prefix=prefix,
                    sym_n_id=sym_ids[row_sym],
                    sym_e_id=sym_ids[edge_sym],
                    dacc_dyn_slot=dyn_slot_id[bm.dacc_step],
                    x_dyn_slot=dyn_slot_id[bm.x_step],
                    b_dyn_slot=dyn_slot_id[bm.b_step],
                    dst_idx_dyn_slot=dyn_slot_id[bm.dst_idx_step],
                    h_table_dyn_slot=h_tab_dyn,
                    h_table_static_off=h_tab_stat,
                    h_idx_dyn_slot=h_idx_dyn,
                    dx_dyn_slot=(
                        dyn_slot_id[bm.dx_step] if bm.dx_step is not None else None
                    ),
                    db_dyn_slot=(
                        dyn_slot_id[bm.db_step] if bm.db_step is not None else None
                    ),
                    dh_table_dyn_slot=(
                        dyn_slot_id[bm.dh_table_step]
                        if bm.dh_table_step is not None
                        else None
                    ),
                )
            )

    rc_moment_fwd_launch: dict[
        int, tuple[str, str, str, str, str, str, bool, list[int], list[int]]
    ] = {}
    rc_moment_bwd_launch: dict[
        int, tuple[str, str, str, str, str, frozenset[int], list[int], list[int]]
    ] = {}
    if rc_moment_match.fwd_groups or rc_moment_match.bwd_groups:
        if (
            auto_csr_dst_idx_slot is None
            and rc_moment_match.auto_csr_dst_idx_step is not None
            and rc_moment_match.auto_csr_dst_idx_step in dyn_slot_id
        ):
            uses_auto_csr = True
            auto_csr_dst_idx_slot = dyn_slot_id[rc_moment_match.auto_csr_dst_idx_step]
        for fg in rc_moment_match.fwd_groups:
            fg_dst_slot = dyn_slot_id[fg.dst_idx_step]
            fg_can_auto = (
                fg.e_sym == edge_sym
                and fg.n_sym == row_sym
                and fg.dst_idx_dtype == "int64"
                and auto_csr_dst_idx_slot is not None
                and fg_dst_slot == auto_csr_dst_idx_slot
            )
            fg_r_slots = tuple(dyn_slot_id[it.r_step] for it in fg.items)
            fg_m_slots = tuple(dyn_slot_id[it.m_step] for it in fg.items)
            fg_u_slot = dyn_slot_id[fg.u_base_step]
            (
                fg_ksrc,
                fg_full,
                fg_chunk,
                fg_band_m1,
                fg_band_m2,
                fg_pre_zero,
            ) = emit_receiver_moment_fwd_kernel_and_launch(
                fg,
                prefix=prefix,
                sym_e_id=sym_ids[fg.e_sym],
                sym_n_id=sym_ids[fg.n_sym],
                u_base_slot=fg_u_slot,
                dst_slot=fg_dst_slot,
                r_slots=fg_r_slots,
                m_slots=fg_m_slots,
                can_use_auto_csr=fg_can_auto,
                budget=rc_moment_budget,
                u_is_lowp=(fg.u_base_step in fp16_dyn_steps),
                lowp_ty=lowp_ty,
                lowp_1_to_f=lowp_1_to_f,
            )
            kernel_defs.append(fg_ksrc)
            rc_moment_fwd_launch[fg.anchor_step] = (
                fg_full,
                fg_chunk,
                fg_band_m1,
                fg_band_m2,
                fg_pre_zero,
                fg.e_sym,
                fg_can_auto,
                list(fg_m_slots),
                [fg_u_slot, fg_dst_slot, *fg_r_slots],
            )
        for bg in rc_moment_match.bwd_groups:
            bg_dst_slot = dyn_slot_id[bg.dst_idx_step]
            bg_can_auto = (
                bg.e_sym == edge_sym
                and bg.n_sym == row_sym
                and bg.dst_idx_dtype == "int64"
                and auto_csr_dst_idx_slot is not None
                and bg_dst_slot == auto_csr_dst_idx_slot
            )
            bg_u_slot = (
                dyn_slot_id[bg.u_base_step] if bg.u_base_step is not None else None
            )
            bg_dm_slots = tuple(dyn_slot_id[it.dm_step] for it in bg.items)
            bg_r_slots = tuple(
                dyn_slot_id[it.r_step] if it.r_step is not None else None
                for it in bg.items
            )
            bg_du_out_slot = (
                dyn_slot_id[bg.du_out_step]
                if bg.du_merged and bg.du_out_step is not None
                else None
            )
            bg_du_item_slots = tuple(
                dyn_slot_id[it.du_step]
                if (not bg.du_merged and it.du_step is not None)
                else None
                for it in bg.items
            )
            bg_dr_slots = tuple(
                dyn_slot_id[it.dr_step] if it.dr_step is not None else None
                for it in bg.items
            )
            (
                bg_ksrc,
                bg_full,
                bg_chunk,
                bg_band_m1,
                bg_band_m2,
            ) = emit_receiver_moment_bwd_kernel_and_launch(
                bg,
                prefix=prefix,
                sym_e_id=sym_ids[bg.e_sym],
                sym_n_id=sym_ids[bg.n_sym],
                u_base_slot=bg_u_slot,
                dst_slot=bg_dst_slot,
                dm_slots=bg_dm_slots,
                r_slots=bg_r_slots,
                du_out_slot=bg_du_out_slot,
                du_item_slots=bg_du_item_slots,
                dr_slots=bg_dr_slots,
                can_use_auto_csr=bg_can_auto,
                budget=rc_moment_budget,
                u_is_lowp=(
                    bg.u_base_step is not None and bg.u_base_step in fp16_dyn_steps
                ),
                du_out_is_lowp=(
                    bg.du_merged
                    and bg.du_out_step is not None
                    and bg.du_out_step in fp16_dyn_steps
                ),
                du_item_is_lowp=tuple(
                    (
                        not bg.du_merged
                        and it.du_step is not None
                        and it.du_step in fp16_dyn_steps
                    )
                    for it in bg.items
                ),
                lowp_ty=lowp_ty,
                lowp_1_to_f=lowp_1_to_f,
                lowp_f_to_1=lowp_f_to_1,
            )
            kernel_defs.append(bg_ksrc)
            bg_reads = [bg_dst_slot, *bg_dm_slots]
            if bg_u_slot is not None:
                bg_reads.append(bg_u_slot)
            bg_reads.extend(sl for sl in bg_r_slots if sl is not None)
            bg_writes: list[int] = []
            if bg_du_out_slot is not None:
                bg_writes.append(bg_du_out_slot)
            bg_writes.extend(sl for sl in bg_du_item_slots if sl is not None)
            bg_writes.extend(sl for sl in bg_dr_slots if sl is not None)
            rc_moment_bwd_launch[bg.anchor_step] = (
                bg_full,
                bg_chunk,
                bg_band_m1,
                bg_band_m2,
                bg.e_sym,
                frozenset(bg_dm_slots) if bg_can_auto else frozenset(),
                bg_writes,
                bg_reads,
            )

    mlp_create_setup = ""
    mlp_eval_launch = ""
    mlp_wt_bytes = 0
    mlp_scratch_bufs = 0
    mlp_scratch_width = 0
    if mlp_match is not None:
        assert row_sym is not None
        if use_fp8_fused_mlp:
            (
                mlp_code,
                mlp_create_setup,
                mlp_load_stmts,
                mlp_eval_launch,
                mlp_wt_bytes,
                mlp_scratch_bufs,
                mlp_scratch_width,
            ) = emit_fused_fp8_mlp_kernels(
                mlp_match,
                prefix=prefix,
                static_offsets=static_offsets,
                dyn_slot_id=dyn_slot_id,
                n_sym_id=sym_ids[row_sym],
                max_smem_per_block=max_smem_optin,
                x_is_bf16=(mlp_match.x_step in fp16_dyn_steps),
            )
        elif use_lowp_gemm:
            (
                mlp_code,
                mlp_create_setup,
                mlp_load_stmts,
                mlp_eval_launch,
                mlp_wt_bytes,
                mlp_scratch_bufs,
                mlp_scratch_width,
            ) = emit_fused_fp16_mlp_kernels(
                mlp_match,
                prefix=prefix,
                static_offsets=static_offsets,
                dyn_slot_id=dyn_slot_id,
                n_sym_id=sym_ids[row_sym],
                max_smem_per_block=max_smem_optin,
                x_is_fp16=(mlp_match.x_step in fp16_dyn_steps),
                fp16_acc=(gemm_precision == "fp16_fast"),
                use_bf16=use_bf16_gemm,
            )
        elif use_fp32_tc_fused_mlp:
            (
                mlp_code,
                mlp_create_setup,
                mlp_load_stmts,
                mlp_eval_launch,
                mlp_wt_bytes,
                mlp_scratch_bufs,
                mlp_scratch_width,
            ) = emit_fused_fp32_tc_mlp_kernels(
                mlp_match,
                prefix=prefix,
                static_offsets=static_offsets,
                dyn_slot_id=dyn_slot_id,
                n_sym_id=sym_ids[row_sym],
                max_smem_per_block=max_smem_optin,
            )
        else:
            (
                mlp_code,
                mlp_create_setup,
                mlp_load_stmts,
                mlp_eval_launch,
                mlp_wt_bytes,
                mlp_scratch_bufs,
                mlp_scratch_width,
            ) = emit_fused_fp32_mlp_kernels(
                mlp_match,
                prefix=prefix,
                static_offsets=static_offsets,
                dyn_slot_id=dyn_slot_id,
                n_sym_id=sym_ids[row_sym],
                max_smem_per_block=max_smem_optin,
            )
        kernel_defs.append(mlp_code)
        if mlp_load_stmts:
            load_time_stmts.append(mlp_load_stmts)
    elif fwd_mlp_match is not None:
        assert row_sym is not None
        mlp_code, mlp_eval_launch = emit_fused_fp32_forward_mlp_kernels(
            fwd_mlp_match,
            prefix=prefix,
            static_offsets=static_offsets,
            dyn_slot_id=dyn_slot_id,
            n_sym_id=sym_ids[row_sym],
            x_is_lowp=(fwd_mlp_match.x_step in fp16_dyn_steps),
            use_bf16=use_bf16_gemm,
        )
        kernel_defs.append(mlp_code)

    rgg_mma_budget = RunGroupedMmaBudget.from_target(plan.target)
    rgg_simt_budget = RunGroupedSimtFp32Budget.from_target(plan.target)
    rgg_mma_configs: dict[int, tuple[int, int, int, bool]] = {}
    rgg_simt_configs: dict[int, tuple[int, int, int, int, bool]] = {}
    single_mma_configs: dict[int, tuple[int, int, int, bool]] = {}
    single_simt_configs: dict[
        int, tuple[tuple[int, int, int, int, bool], int, bool]
    ] = {}
    uses_simt_fp32_grouped_gemm = False
    _bcast_a_max_elems = max(1024, min(4096, rgg_simt_budget.cta_smem_bytes // 4))
    _rgg_idx_targets = set((index_target_symbols or {}).values())
    if (not use_lowp_gemm) and gemm_precision == "fp32" and rgg_simt_budget.supported:
        for _rgg_i, _rgg_obj in run_grouped_gemms.items():
            if plan.steps[_rgg_i].node.spec.dtype != "float32":
                continue
            _cfg_rs = rgg_simt_budget.select_config(
                k_dim=int(_rgg_obj.k_dim.factor),
                n_dim=int(_rgg_obj.n_dim.factor),
                n_runs=len(_rgg_obj.runs),
                lda_row=int(_rgg_obj.k_dim.factor),
                ldc_row=int(_rgg_obj.n_dim.factor),
                sub_b=1,
                prefer_bm128=(
                    int(_rgg_obj.k_dim.factor) >= 64 or int(_rgg_obj.n_dim.factor) >= 64
                ),
            )
            if _cfg_rs is not None:
                rgg_simt_configs[_rgg_i] = _cfg_rs
        # Route 16B-aligned static-weight unbatched strict-FP32 GEMMs to the
        # custom cp.async.cg + float4 LDS.128 SIMT SGEMM kernel (uses_cublas=False
        # for 4-stream concurrency and avoids cuBLAS 13 scalar align1 dispatch).
        for _sg_i in gemm_steps:
            _sg_st = plan.steps[_sg_i]
            if (
                _sg_st.node.spec.dtype != "float32"
                or _sg_i not in dyn_slot_id
                or _sg_i in static_gemm_add_scale
                or _sg_i in interleaved_a_src
                or _sg_i in interleaved_b_src
                or _sg_i in interleaved_c_alias
            ):
                continue
            _sb_d, _sm_d, _sn_d, _sk_d = _gemm_sym_dims(plan, _sg_i, sym_shapes)
            _skind = str(_sg_st.gemm)
            _sswap = _skind.startswith("direct-swap-")
            _sflags = _skind.removeprefix("direct-swap-").removeprefix("direct-")
            _str_a = _sflags[0] == "T"
            _sa_s, _sb_s = (
                (_sg_st.inputs[1], _sg_st.inputs[0])
                if _sswap
                else (_sg_st.inputs[0], _sg_st.inputs[1])
            )
            if _sswap:
                _sm_d, _sn_d = _sn_d, _sm_d
            if (
                _str_a
                or not (_sb_d.is_static and int(_sb_d.factor) == 1)
                or _sm_d.sym is None
                or not (_sk_d.is_static and _sn_d.is_static)
                or _sb_s in dyn_slot_id
                or _sb_s not in static_offsets
                or _sb_s in mutable_static_steps
                or _sb_s in concat_gemm_elided
                or _sa_s in concat_gemm_elided
            ):
                continue
            _sk_v = int(_sk_d.factor)
            _sn_v = int(_sn_d.factor)
            # On high-cardinality axes (e.g. edge axis where A exceeds L2 when
            # re-read across multiple BN=64 tiles), restrict to single-N-tile
            # (N <= 64) where reading A once beats cuBLAS by 1.7-1.9x; on smaller
            # target axes or single-symbol graphs, route all 16B-aligned shapes.
            _is_high_card_sym = (
                len(sym_order) > 1
                and bool(_rgg_idx_targets)
                and _sm_d.sym not in _rgg_idx_targets
            )
            if _is_high_card_sym and _sn_v > 64:
                continue
            if _sa_s in dyn_slot_id:
                _s_lda = _sk_v
                _s_aoff = 0
            elif _sa_s in slice_gemm_elided and int(_sm_d.factor) == 1:
                _, _s_aoff, _s_lda = slice_gemm_elided[_sa_s]
                _s_aoff = int(_s_aoff)
                _s_lda = int(_s_lda)
            else:
                continue
            if (
                (_sk_v % 4) != 0
                or (_sn_v % 4) != 0
                or (_s_lda % 4) != 0
                or (_s_aoff % 4) != 0
            ):
                continue
            _cfg_sf = rgg_simt_budget.select_config(
                k_dim=_sk_v,
                n_dim=_sn_v,
                n_runs=1,
                lda_row=_s_lda,
                ldc_row=_sn_v,
                sub_b=1,
                a_col_offset=_s_aoff,
                prefer_bm128=True,
            )
            if _cfg_sf is not None and _cfg_sf[4]:
                single_simt_configs[_sg_i] = (
                    _cfg_sf,
                    _s_lda,
                    _sg_i in gemm_beta1_alias,
                )
    if use_lowp_gemm and rgg_mma_budget.supported:
        for _rgg_i, _rgg_obj in run_grouped_gemms.items():
            if plan.steps[_rgg_i].node.spec.dtype != "float32":
                continue
            if (
                _rgg_obj.w_step not in fp16_weight_map
                and _rgg_obj.w_step not in mutable_static_steps
            ):
                continue
            _cfg_rgg = rgg_mma_budget.select_config(
                k_dim=int(_rgg_obj.k_dim.factor),
                n_dim=int(_rgg_obj.n_dim.factor),
                trans_b=bool(_rgg_obj.trans_b),
                a_is_lowp=(_rgg_obj.a_step in fp16_dyn_steps),
                n_runs=len(_rgg_obj.runs),
                prefer_bm64=(
                    int(_rgg_obj.k_dim.factor) >= 128
                    or int(_rgg_obj.n_dim.factor) >= 128
                ),
            )
            if _cfg_rgg is not None:
                rgg_mma_configs[_rgg_i] = _cfg_rgg
        for _sg_i in gemm_steps:
            _sg_st = plan.steps[_sg_i]
            if (
                _sg_st.node.spec.dtype != "float32"
                or _sg_i not in dyn_slot_id
                or _sg_i in fused_fp16_gemms
                or _sg_i in gemm_beta1_alias
                or _sg_i in static_gemm_add_scale
                or _sg_i in interleaved_a_src
                or _sg_i in interleaved_b_src
                or _sg_i in interleaved_c_alias
            ):
                continue
            _sb_d, _sm_d, _sn_d, _sk_d = _gemm_sym_dims(plan, _sg_i, sym_shapes)
            _skind = str(_sg_st.gemm)
            _sswap = _skind.startswith("direct-swap-")
            _sflags = _skind.removeprefix("direct-swap-").removeprefix("direct-")
            _str_a = _sflags[0] == "T"
            _str_b = _sflags[1] == "T"
            _sa_s, _sb_s = (
                (_sg_st.inputs[1], _sg_st.inputs[0])
                if _sswap
                else (_sg_st.inputs[0], _sg_st.inputs[1])
            )
            if _sswap:
                _sm_d, _sn_d = _sn_d, _sm_d
            if (
                _str_a
                or not (_sb_d.is_static and int(_sb_d.factor) == 1)
                or _sm_d.sym is None
                or not (_sk_d.is_static and _sn_d.is_static)
                or _sb_s not in fp16_weight_map
                or _sa_s not in dyn_slot_id
                or _sa_s in slice_gemm_elided
                or _sa_s in concat_gemm_elided
            ):
                continue
            _sk_v = int(_sk_d.factor)
            _sn_v = int(_sn_d.factor)
            if _sk_v > 512 or _sn_v > 512:
                continue
            _is_unaligned = (_sk_v % 8) != 0 or (_sn_v % 8) != 0
            _is_small_target_sym = (
                not _is_unaligned
                and len(sym_order) > 1
                and _sm_d.sym in _rgg_idx_targets
                and _sk_v <= 256
                and _sn_v <= 256
            )
            if not (_is_unaligned or _is_small_target_sym):
                continue
            _cfg_sg = rgg_mma_budget.select_config(
                k_dim=_sk_v,
                n_dim=_sn_v,
                trans_b=_str_b,
                a_is_lowp=(_sa_s in fp16_dyn_steps),
                n_runs=1,
                prefer_bm64=True,
                allow_unaligned=_is_unaligned,
            )
            if _cfg_sg is not None:
                single_mma_configs[_sg_i] = _cfg_sg

    if (
        (tile_gemm_regions and not tile_gemm_simt_fp32)
        or (fsc_regions and fsc_use_mma)
        or inline_mma_absorbed
        or rgg_mma_configs
        or single_mma_configs
    ):
        kernel_defs.append(
            emit_tile_cross_gemm_helpers(prefix=prefix, use_bf16=use_bf16_gemm)
        )
    if fsc_regions:
        kernel_defs.append(emit_fused_static_chain_helpers(prefix=prefix))
    if rgg_mma_configs or single_mma_configs:
        kernel_defs.append(
            emit_run_grouped_mma_helpers(
                prefix=prefix,
                use_bf16=use_bf16_gemm,
                min_ctas=rgg_mma_budget.min_ctas_per_sm,
            )
        )

    # Emit kernels for each NodeLocalRegion.
    region_emitted: set[int] = set()

    nl_emit_ctx = NodeLocalEmitContext(
        _eff_nonvirt_deps=_eff_nonvirt_deps,
        _match_vec_slice_src_for_sym=_match_vec_slice_src_for_sym,
        _region_live_steps=_region_live_steps,
        all_consumers=all_consumers,
        auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
        canonical_csr_map_slot=canonical_csr_map_slot,
        demand_sparsity_masks=demand_sparsity_masks,
        direct_sparse_a_info=direct_sparse_a_info,
        dyn_slot_id=dyn_slot_id,
        dynk_prologue_detached_outputs=dynk_prologue_detached_outputs,
        edge_sym=edge_sym,
        fp16_dyn_steps=fp16_dyn_steps,
        fp16_weight_map=fp16_weight_map,
        fused_dot_by_reg=fused_dot_by_reg,
        fused_dot_epilogue=fused_dot_epilogue,
        fused_fp16_reg_step=fused_fp16_reg_step,
        inline_mma_absorbed=inline_mma_absorbed,
        inline_mma_budget=inline_mma_budget,
        inline_simt_absorbed=inline_simt_absorbed,
        inline_simt_budget=inline_simt_budget,
        lowp_1_to_f=lowp_1_to_f,
        lowp_2_to_f2=lowp_2_to_f2,
        lowp_f2_to_2=lowp_f2_to_2,
        lowp_f_to_1=lowp_f_to_1,
        lowp_ty=lowp_ty,
        lowp_ty2=lowp_ty2,
        mutable_static_steps=mutable_static_steps,
        nl_receiver_csr_budget=nl_receiver_csr_budget,
        nl_receiver_csr_launches=nl_receiver_csr_launches,
        nl_scatter_by_reg=nl_scatter_by_reg,
        nl_scatter_elided_outputs=nl_scatter_elided_outputs,
        nl_scatter_epilogue=nl_scatter_epilogue,
        node_invariant_widths=node_invariant_widths,
        plan=plan,
        prefix=prefix,
        reg_zero_inputs=reg_zero_inputs,
        row_sym=row_sym,
        static_const_values=static_const_values,
        static_offsets=static_offsets,
        struct_sparsity_masks=struct_sparsity_masks,
        support_backing_sources=support_backing_sources,
        support_step_dep_overrides=support_step_dep_overrides,
        sym_ids=sym_ids,
        sym_order=sym_order,
        sym_shapes=sym_shapes,
        table_offsets=table_offsets,
        uniform_constants=uniform_constants,
        use_bf16_gemm=use_bf16_gemm,
        uses_auto_csr=uses_auto_csr,
    )
    _se_res = emit_plan_steps(
        StepEmitContext(
            _add_eval=_add_eval,
            _bcast_a_max_elems=_bcast_a_max_elems,
            _classify_step_node_reads=_classify_step_node_reads,
            _ds2_meta=_ds2_meta,
            _dynk_splitk_params=_dynk_splitk_params,
            _dynk_target_ctas_per_sm=_dynk_target_ctas_per_sm,
            _dynk_tn_size_ok=_dynk_tn_size_ok,
            _emit_dynk_prologue_kernel=_emit_dynk_prologue_kernel,
            _is_pure_pointwise_node_op=_is_pure_pointwise_node_op,
            _rb_node_sym=_rb_node_sym,
            _region_rw_slots=_region_rw_slots,
            _sb2_meta=_sb2_meta,
            _static_key=_static_key,
            _static_read_keys=_static_read_keys,
            auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
            batched_static_zero_ranges=batched_static_zero_ranges,
            broadcast_batched_gemms=broadcast_batched_gemms,
            bss_absorbed=bss_absorbed,
            bss_bwd_launch_by_step=bss_bwd_launch_by_step,
            bss_bwd_skip_steps=bss_bwd_skip_steps,
            bss_fwd_launch_by_step=bss_fwd_launch_by_step,
            bss_inline_match=bss_inline_match,
            bss_matches=bss_matches,
            concat_gemm_elided=concat_gemm_elided,
            csr_absorbed=csr_absorbed,
            csr_bwd_launch=csr_bwd_launch,
            csr_fwd_launch=csr_fwd_launch,
            csr_match=csr_match,
            depends_on_dyn_input=depends_on_dyn_input,
            disjoint_static_zero_steps=disjoint_static_zero_steps,
            dual_sum_dynk_elided=dual_sum_dynk_elided,
            dual_sum_dynk_partner=dual_sum_dynk_partner,
            dyn_slot_id=dyn_slot_id,
            dynk_b2_a_prologue=dynk_b2_a_prologue,
            dynk_concat_b2_a_prologue=dynk_concat_b2_a_prologue,
            dynk_prologue_elided_regions=dynk_prologue_elided_regions,
            dynk_single_prologue=dynk_single_prologue,
            edge_demat_match=edge_demat_match,
            edge_gemm_csr_match=edge_gemm_csr_match,
            edge_sym=edge_sym,
            folded_stranded_steps=folded_stranded_steps,
            force_materialize_steps=force_materialize_steps,
            fp16_dyn_steps=fp16_dyn_steps,
            fp16_weight_map=fp16_weight_map,
            fsc_absorbed=fsc_absorbed,
            fsc_by_anchor=fsc_by_anchor,
            fsc_regions=fsc_regions,
            fused_dot_absorbed=fused_dot_absorbed,
            fused_dot_by_reg=fused_dot_by_reg,
            fused_dot_epilogue=fused_dot_epilogue,
            fused_fp16_gemms=fused_fp16_gemms,
            fused_fp16_reg_step=fused_fp16_reg_step,
            fwd_mlp_match=fwd_mlp_match,
            gemm_beta1_alias=gemm_beta1_alias,
            gemm_precision=gemm_precision,
            gemm_steps=gemm_steps,
            has_row_edge=has_row_edge,
            identity_copy_alias=identity_copy_alias,
            interleaved_a_src=interleaved_a_src,
            interleaved_b_src=interleaved_b_src,
            interleaved_batched_elided=interleaved_batched_elided,
            interleaved_c_alias=interleaved_c_alias,
            is_dynamic_step=is_dynamic_step,
            kernel_defs=kernel_defs,
            load_time_stmts=load_time_stmts,
            lowp_1_to_f=lowp_1_to_f,
            lowp_cast_kname=lowp_cast_kname,
            lowp_cuda_ty=lowp_cuda_ty,
            lowp_f_to_1=lowp_f_to_1,
            lowp_ty=lowp_ty,
            mlp_absorbed=mlp_absorbed,
            mlp_eval_launch=mlp_eval_launch,
            mlp_match=mlp_match,
            mutable_static_steps=mutable_static_steps,
            nl_emit_ctx=nl_emit_ctx,
            nl_receiver_csr_launches=nl_receiver_csr_launches,
            nl_scatter_absorbed=nl_scatter_absorbed,
            nl_scatter_by_reg=nl_scatter_by_reg,
            node_invariant_widths=node_invariant_widths,
            plan=plan,
            prefix=prefix,
            rc_moment_absorbed=rc_moment_absorbed,
            rc_moment_bwd_launch=rc_moment_bwd_launch,
            rc_moment_fwd_launch=rc_moment_fwd_launch,
            reg_ext_dyn_in=reg_ext_dyn_in,
            region_emitted=region_emitted,
            rgg_mma_configs=rgg_mma_configs,
            rgg_simt_budget=rgg_simt_budget,
            rgg_simt_configs=rgg_simt_configs,
            row_dot_info=row_dot_info,
            row_sym=row_sym,
            run_grouped_gemms=run_grouped_gemms,
            shared_a_b2_elided=shared_a_b2_elided,
            shared_a_b2_partner=shared_a_b2_partner,
            single_mma_configs=single_mma_configs,
            single_simt_configs=single_simt_configs,
            slice_gemm_elided=slice_gemm_elided,
            sparse_gemm_absorbed=sparse_gemm_absorbed,
            sparse_gemm_specs=sparse_gemm_specs,
            sparse_gemm_val_offsets=sparse_gemm_val_offsets,
            static_gemm_add_beta1=static_gemm_add_beta1,
            static_gemm_add_elided=static_gemm_add_elided,
            static_gemm_add_read_target=static_gemm_add_read_target,
            static_gemm_add_scale=static_gemm_add_scale,
            static_gemm_add_target=static_gemm_add_target,
            static_identity_alias=static_identity_alias,
            static_offsets=static_offsets,
            step_to_region=step_to_region,
            support_elided_steps=support_elided_steps,
            sym_ids=sym_ids,
            sym_order=sym_order,
            sym_roles=sym_roles,
            sym_shapes=sym_shapes,
            table_offsets=table_offsets,
            tile_gemm_absorbed=tile_gemm_absorbed,
            tile_gemm_by_anchor=tile_gemm_by_anchor,
            tile_gemm_regions=tile_gemm_regions,
            tile_gemm_simt_fp32=tile_gemm_simt_fp32,
            topo_eval_stmts=topo_eval_stmts,
            topo_invariant_steps=topo_invariant_steps,
            transposed_ns_slots=transposed_ns_slots,
            uniform_constants=uniform_constants,
            use_bf16_gemm=use_bf16_gemm,
            use_lowp_gemm=use_lowp_gemm,
            uses_auto_csr=uses_auto_csr,
            uses_conv_gemm=uses_conv_gemm,
            uses_cusolver=uses_cusolver,
            uses_dynk_gemm_tn_64=uses_dynk_gemm_tn_64,
            uses_dynk_gemm_tn_64_b2=uses_dynk_gemm_tn_64_b2,
            uses_dynk_gemm_tn_64_sum2=uses_dynk_gemm_tn_64_sum2,
            uses_dynk_gemm_tn_narrow=uses_dynk_gemm_tn_narrow,
            uses_dynk_gemm_tn_narrow_b2=uses_dynk_gemm_tn_narrow_b2,
            uses_dynk_gemm_tn_narrow_sum2=uses_dynk_gemm_tn_narrow_sum2,
            uses_dynk_gemm_tn_wmma=uses_dynk_gemm_tn_wmma,
            uses_dynk_gemm_tn_wmma_b2=uses_dynk_gemm_tn_wmma_b2,
            uses_dynk_gemm_tn_wmma_sum2=uses_dynk_gemm_tn_wmma_sum2,
            uses_lowp_bcast_a_gemm=uses_lowp_bcast_a_gemm,
            uses_lowp_bcast_a_tiled_gemm=uses_lowp_bcast_a_tiled_gemm,
            uses_simt_fp32_grouped_gemm=uses_simt_fp32_grouped_gemm,
        )
    )
    auto_csr_dst_idx_slot = _se_res.auto_csr_dst_idx_slot
    tcsr_maps = _se_res.tcsr_maps
    uses_auto_csr = _se_res.uses_auto_csr
    uses_conv_gemm = _se_res.uses_conv_gemm
    uses_cusolver = _se_res.uses_cusolver
    uses_dynk_gemm_tn_64 = _se_res.uses_dynk_gemm_tn_64
    uses_dynk_gemm_tn_64_b2 = _se_res.uses_dynk_gemm_tn_64_b2
    uses_dynk_gemm_tn_64_sum2 = _se_res.uses_dynk_gemm_tn_64_sum2
    uses_dynk_gemm_tn_narrow = _se_res.uses_dynk_gemm_tn_narrow
    uses_dynk_gemm_tn_narrow_b2 = _se_res.uses_dynk_gemm_tn_narrow_b2
    uses_dynk_gemm_tn_narrow_sum2 = _se_res.uses_dynk_gemm_tn_narrow_sum2
    uses_dynk_gemm_tn_wmma = _se_res.uses_dynk_gemm_tn_wmma
    uses_dynk_gemm_tn_wmma_b2 = _se_res.uses_dynk_gemm_tn_wmma_b2
    uses_dynk_gemm_tn_wmma_sum2 = _se_res.uses_dynk_gemm_tn_wmma_sum2
    uses_lowp_bcast_a_gemm = _se_res.uses_lowp_bcast_a_gemm
    uses_lowp_bcast_a_tiled_gemm = _se_res.uses_lowp_bcast_a_tiled_gemm
    uses_simt_fp32_grouped_gemm = _se_res.uses_simt_fp32_grouped_gemm

    # 7a-0. Dependency-preserving symbolic-axis op coalescing:
    #       Reorders independent static or lower-cardinality ops out of the middle
    #       of high-cardinality symbolic-axis runs so Pass 7a can form maximal
    #       L2-resident chunked segments while strictly preserving all RAW/WAR/WAW
    #       hazards, fp16_scratch sequencing, and fused-library barriers.
    _dag_res = run_dag_coalesce_and_chunk(
        DagChunkEmitContext(
            _rb_node_sid=_rb_node_sid,
            _rb_node_sym=_rb_node_sym,
            auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
            dyn_slot_id=dyn_slot_id,
            dyn_slot_specs=dyn_slot_specs,
            edge_demat_match=edge_demat_match,
            enable_macro_tile=enable_macro_tile,
            eval_chunk_info=eval_chunk_info,
            eval_dag_ops=eval_dag_ops,
            eval_step_ranges=eval_step_ranges,
            eval_stmts=eval_stmts,
            index_target_symbols=index_target_symbols,
            kernel_defs=kernel_defs,
            plan=plan,
            prefix=prefix,
            public_slots=public_slots,
            row_sym=row_sym,
            sym_ids=sym_ids,
            sym_order=sym_order,
            target_sm_major=target_sm_major,
            topo_invariant_steps=topo_invariant_steps,
            trace_extents=trace_extents,
            use_lowp_gemm=use_lowp_gemm,
            uses_auto_csr=uses_auto_csr,
            coalesce_symbolic_dag_ops=coalesce_symbolic_dag_ops,
            select_chunked_segments=select_chunked_segments,
            select_receiver_band_segments=select_receiver_band_segments,
        )
    )
    _macro_tile_on = _dag_res._macro_tile_on
    band_staging_min_cap = _dag_res.band_staging_min_cap
    band_staging_slot_maps = _dag_res.band_staging_slot_maps
    band_staging_total_bytes = _dag_res.band_staging_total_bytes
    best_chunk_segs = _dag_res.best_chunk_segs
    chunk_size = _dag_res.chunk_size
    chunk_slot_caps = _dag_res.chunk_slot_caps
    chunk_sym_id = _dag_res.chunk_sym_id
    dag_create_code = _dag_res.dag_create_code
    dag_ctx_fields = _dag_res.dag_ctx_fields
    dag_destroy_code = _dag_res.dag_destroy_code
    dyn_slot_specs = _dag_res.dyn_slot_specs
    final_eval_stmts = _dag_res.final_eval_stmts
    has_dag_lanes = _dag_res.has_dag_lanes
    macro_tile_band_capped_slots = _dag_res.macro_tile_band_capped_slots
    macro_tile_collapsed_reds = _dag_res.macro_tile_collapsed_reds
    macro_tile_rb_count = _dag_res.macro_tile_rb_count
    max_dag_lanes = _dag_res.max_dag_lanes
    pinned_full_slots = _dag_res.pinned_full_slots
    public_dyn_slots = _dag_res.public_dyn_slots
    topo_dyn_slots = _dag_res.topo_dyn_slots

    # 8. Assemble static/weight upload & FP16 conversion tables.
    fusion_claims = RegionClaimTable()
    fusion_decisions: list[PassDecision] = []
    for _pid, _prio, _steps, _detail in (
        (
            "csr_edge_fusion",
            10,
            csr_absorbed,
            "factorized/edge-demat/edge-gemm CSR fusion",
        ),
        (
            "bilinear_spline_scatter",
            20,
            bss_absorbed,
            f"{len(bss_matches)} bilinear spline scatter match(es)",
        ),
        (
            "receiver_moment_csr",
            25,
            rc_moment_absorbed,
            f"{len(rc_moment_match.fwd_groups)} fwd, {len(rc_moment_match.bwd_groups)} bwd",
        ),
        (
            "fused_mlp",
            30,
            mlp_absorbed,
            "fused forward/backward MLP chain",
        ),
        (
            "tile_cross_gemm",
            40,
            tile_gemm_absorbed,
            f"{len(tile_gemm_regions)} tile cross-GEMM region(s)",
        ),
        (
            "fused_static_chain",
            45,
            fsc_absorbed,
            f"{len(fsc_regions)} fused static chain region(s)",
        ),
        (
            "sparse_static_gemm",
            50,
            sparse_gemm_absorbed,
            f"{len(sparse_gemm_specs)} sparse static GEMM(s)",
        ),
        (
            "nodelocal_fusion",
            60,
            set(step_to_region),
            f"{len(node_regions)} NodeLocal region(s)",
        ),
        (
            "nl_scatter_epilogue",
            65,
            nl_scatter_absorbed,
            f"{len(nl_scatter_epilogue)} NodeLocal scatter epilogue(s)",
        ),
        (
            "fused_dot_epilogue",
            70,
            fused_dot_absorbed,
            f"{len(fused_dot_by_reg)} fused dot epilogue(s)",
        ),
        (
            "concat_slice_gemm_elision",
            75,
            set(concat_gemm_elided) | set(slice_gemm_elided),
            f"{len(concat_gemm_elided)} concat, {len(slice_gemm_elided)} slice elided",
        ),
        (
            "interleaved_batched_gemm",
            80,
            interleaved_batched_elided,
            f"{len(interleaved_batched_elided)} interleaved GEMM step(s) elided",
        ),
        (
            "dynk_dual_and_shared_a",
            85,
            dual_sum_dynk_elided | shared_a_b2_elided,
            f"{len(dual_sum_dynk_elided)} dual-sum, {len(shared_a_b2_elided)} shared-A b2",
        ),
    ):
        _claimed = fusion_claims.claim(_pid, _steps, allow_overlap=True)
        fusion_decisions.append(
            PassDecision(
                pass_id=_pid,
                priority=_prio,
                matched=bool(_steps),
                claimed_steps=_claimed,
                detail=_detail,
            )
        )
    fusion_pipeline_manifest = DynamicFusionPipeline.format_manifest(
        fusion_claims, fusion_decisions
    )
    cuda_source, manifest = assemble_cuda_source_and_manifest(
        ManifestBuildContext(
            _macro_tile_on=_macro_tile_on,
            auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
            band_staging_min_cap=band_staging_min_cap,
            band_staging_slot_maps=band_staging_slot_maps,
            band_staging_total_bytes=band_staging_total_bytes,
            batched_static_zero_ranges=batched_static_zero_ranges,
            best_chunk_segs=best_chunk_segs,
            blob_cursor=blob_cursor,
            bss_inline_match=bss_inline_match,
            bss_matches=bss_matches,
            chunk_size=chunk_size,
            chunk_slot_caps=chunk_slot_caps,
            chunk_sym_id=chunk_sym_id,
            computed_fp16_weight_steps=computed_fp16_weight_steps,
            csr_match=csr_match,
            csr_spline_bytes=csr_spline_bytes,
            dag_create_code=dag_create_code,
            dag_ctx_fields=dag_ctx_fields,
            dag_destroy_code=dag_destroy_code,
            dyn_slot_specs=dyn_slot_specs,
            dyn_slot_step=dyn_slot_step,
            dynamic_inputs=dynamic_inputs,
            edge_demat_match=edge_demat_match,
            edge_gemm_csr_diag=edge_gemm_csr_diag,
            edge_gemm_csr_match=edge_gemm_csr_match,
            edge_sym=edge_sym,
            emitted_computed_fp16_casts=emitted_computed_fp16_casts,
            extra_cuda=extra_cuda,
            final_eval_stmts=final_eval_stmts,
            fp16_dyn_steps=fp16_dyn_steps,
            fp16_scratch_by_sym=fp16_scratch_by_sym,
            fp16_scratch_pad=fp16_scratch_pad,
            fp16_scratch_static=fp16_scratch_static,
            fp16_weight_map=fp16_weight_map,
            fp16_weights_bytes=fp16_weights_bytes,
            fusion_pipeline_manifest=fusion_pipeline_manifest,
            fwd_mlp_match=fwd_mlp_match,
            gemm_precision=gemm_precision,
            gemm_steps=gemm_steps,
            has_dag_lanes=has_dag_lanes,
            kernel_defs=kernel_defs,
            load_time_stmts=load_time_stmts,
            lowp_1_to_f=lowp_1_to_f,
            lowp_2_to_f2=lowp_2_to_f2,
            lowp_cast_kname=lowp_cast_kname,
            lowp_f2_to_2=lowp_f2_to_2,
            lowp_ty=lowp_ty,
            lowp_ty2=lowp_ty2,
            macro_tile_band_capped_slots=macro_tile_band_capped_slots,
            macro_tile_collapsed_reds=macro_tile_collapsed_reds,
            macro_tile_rb_count=macro_tile_rb_count,
            max_dag_lanes=max_dag_lanes,
            mlp_create_setup=mlp_create_setup,
            mlp_decision=mlp_decision,
            mlp_match=mlp_match,
            mlp_scratch_bufs=mlp_scratch_bufs,
            mlp_scratch_width=mlp_scratch_width,
            mlp_wt_bytes=mlp_wt_bytes,
            mutable_fp16_weight_steps=mutable_fp16_weight_steps,
            n_parameters=n_parameters,
            node_regions=node_regions,
            outputs_meta=outputs_meta,
            pinned_full_slots=pinned_full_slots,
            plan=plan,
            prefix=prefix,
            public_dyn_slots=public_dyn_slots,
            public_slots=public_slots,
            rc_moment_match=rc_moment_match,
            rgg_simt_budget=rgg_simt_budget,
            row_sym=row_sym,
            sparse_gemm_specs=sparse_gemm_specs,
            static_arena_bytes=static_arena_bytes,
            static_entries=static_entries,
            static_offsets=static_offsets,
            sym_ids=sym_ids,
            sym_order=sym_order,
            tcsr_maps=tcsr_maps,
            topo_dyn_slots=topo_dyn_slots,
            topo_eval_stmts=topo_eval_stmts,
            trace_extents=trace_extents,
            use_bf16_gemm=use_bf16_gemm,
            use_fp8_fused_mlp=use_fp8_fused_mlp,
            use_lowp_gemm=use_lowp_gemm,
            uses_auto_csr=uses_auto_csr,
            uses_conv_gemm=uses_conv_gemm,
            uses_cusolver=uses_cusolver,
            uses_dynk_gemm_tn_64=uses_dynk_gemm_tn_64,
            uses_dynk_gemm_tn_64_b2=uses_dynk_gemm_tn_64_b2,
            uses_dynk_gemm_tn_64_sum2=uses_dynk_gemm_tn_64_sum2,
            uses_dynk_gemm_tn_narrow=uses_dynk_gemm_tn_narrow,
            uses_dynk_gemm_tn_narrow_b2=uses_dynk_gemm_tn_narrow_b2,
            uses_dynk_gemm_tn_narrow_sum2=uses_dynk_gemm_tn_narrow_sum2,
            uses_dynk_gemm_tn_wmma=uses_dynk_gemm_tn_wmma,
            uses_dynk_gemm_tn_wmma_b2=uses_dynk_gemm_tn_wmma_b2,
            uses_dynk_gemm_tn_wmma_sum2=uses_dynk_gemm_tn_wmma_sum2,
            uses_lowp_bcast_a_gemm=uses_lowp_bcast_a_gemm,
            uses_lowp_bcast_a_tiled_gemm=uses_lowp_bcast_a_tiled_gemm,
            uses_simt_fp32_grouped_gemm=uses_simt_fp32_grouped_gemm,
            weight_entries=weight_entries,
            weight_storage_dtype=weight_storage_dtype,
        )
    )
    return cuda_source, manifest


def pack_cuda_resident_dynamic_bundle(
    plan: typing.Any,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    weight_feeds: typing.Mapping[str, typing.Any],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    gemm_precision: str = "fp32",
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_cuda: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
) -> CudaResidentDynamicBundle:
    """Emit dynamic CUDA C++ source and pack the matching external ``weights.bin`` blob."""
    cuda_source, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=weight_feeds.keys(),
        weight_feeds=weight_feeds,
        index_target_symbols=index_target_symbols,
        gemm_precision=gemm_precision,
        weight_storage_dtype=weight_storage_dtype,
        prefix=prefix,
        extra_cuda=extra_cuda,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
        enable_macro_tile=enable_macro_tile,
    )
    # Share the exact dynamic weights.bin binary serializer with CPU/WASM & WebGPU emitters.
    weights_blob = pack_dynamic_weights_blob(plan, manifest, weight_feeds)
    return CudaResidentDynamicBundle(
        cuda_source=cuda_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )
