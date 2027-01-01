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
import os
import typing
from fractions import Fraction

from ._cuda_dynamic.nodelocal_inline_mma import (
    InlineMmaBudget,
    InlineMmaGemmSpec,
    emit_inline_mma_step_code,
    match_inline_mma_gemms,
)
from ._cuda_dynamic.run_grouped_mma import (
    RunGroupedMmaBudget,
    emit_run_grouped_mma_helpers,
)
from ._cuda_dynamic.tile_gemm_fusion import (
    TileCrossGemmRegion,
    emit_tile_cross_gemm_helpers,
    emit_tile_cross_gemm_kernel,
    match_tile_cross_gemm_regions,
)
from .cpu_resident_dynamic_emit import _uniform_constant_value
from .cpu_resident_emit import (
    _PREFIX_RE,
    _accumulation_dtype,
    _ctype,
    _zero,
)
from .cuda_dag_schedule import (
    DagOp,
    coalesce_symbolic_dag_ops,
    prepare_coalesce_targets,
    remap_reordered_dag_ops,
    schedule_cuda_dag_lanes,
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
    FusedFp32MlpMatch,
    FusedMlpSelectionDecision,
    emit_fused_fp8_mlp_kernels,
    emit_fused_fp16_mlp_kernels,
    emit_fused_fp32_mlp_kernels,
    emit_fused_fp32_tc_mlp_kernels,
    match_fused_fp32_mlp_chain,
    select_fused_mlp_implementation,
)
from .cuda_gemm import gemm_contract
from .cuda_plan import ALIGNMENT, ELEMENTWISE, _index_table_values, aligned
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
    _is_cublas_gemm_step as _is_cublas_gemm_step,
)
from .cuda_resident_dynamic_plan import (
    _is_node_local_step as _is_node_local_step,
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
    _pack_smem_intervals as _pack_smem_intervals,
)
from .cuda_resident_dynamic_plan import (
    _plan_node_local_regions as _plan_node_local_regions,
)
from .cuda_resident_dynamic_plan import (
    _RunGroupedBatchedGemm as _RunGroupedBatchedGemm,
)
from .dynamic_symbolic import (
    DynamicAxisSpec,
    SymDim,
    _gemm_sym_dims,
    _pack_static_arena,
    _sym_product,
    pack_dynamic_weights_blob,
    propagate_symbolic_shapes,
)
from .scaled_arithmetic import emit_scaled_bilinear
from .static_support import (
    SP_ONE as _SP_ONE,
)
from .static_support import (
    SP_ZERO as _SP_ZERO,
)
from .static_support import (
    AffineEntry,
    StaticSupport,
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


def _compute_structural_sparsity_masks(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    depends_on_runtime_input: list[bool],
    weight_feeds: typing.Mapping[str, typing.Any] | None,
    output_step_set: typing.AbstractSet[int] = (),
) -> tuple[
    dict[int, tuple[str | None, int | None, tuple[int, ...], list[int]]],
    dict[int, tuple[str | None, int | None, tuple[int, ...], list[int]]],
]:
    """Propagate compile-time structural zero/one masks (forward) and live demand masks (backward)."""
    _, struct_masks, demand_masks = analyze_plan_static_support(
        plan,
        sym_shapes,
        depends_on_runtime_input,
        weight_feeds,
        output_step_set,
    )
    return struct_masks, demand_masks


def _try_emit_warp_2d_matmul(
    *,
    s: int,
    st_s: typing.Any,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    reg: typing.Any,
    reg_sym: str,
    eff_smem_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: typing.AbstractSet[int],
    eff_use_offs_ptr: bool,
    fp16_step: int | None,
    fp16_skip_f32: bool,
    lowp_ty: str,
    lowp_f_to_1: str,
    lowp_1_to_f: str,
    struct_masks: typing.Mapping[int, tuple[str | None, int | None, typing.Any]]
    | None = None,
    demand_masks: typing.Mapping[int, tuple[str | None, int | None, typing.Any]]
    | None = None,
    is_small_region: bool = False,
    direct_sparse_a: tuple[int, bool, StaticSupport, tuple[int, ...]] | None = None,
    static_offsets: typing.Mapping[int, int] | None = None,
    uniform_constants: typing.Mapping[int, typing.Any] | None = None,
    nl_reg_promoted: typing.Mapping[int, int] | None = None,
    nl_reg_var_names: typing.Mapping[int, str] | None = None,
    nl_scatter_store_fn: typing.Callable[[int, str, bool], list[str]] | None = None,
) -> str | None:
    """Emit a warp-cooperative register-tiled 2D batched matmul (NT / NN / TN) inside NodeLocal.

    Handles arbitrary static inner dimensions ``(M, N, K)`` by tiling ``N`` (or ``K`` for NT)
    across 32-lane warp strips while capping per-lane register arrays so occupancy stays high.
    Returns the CUDA block statement or ``None`` if the step does not match a 3D batched matmul.
    """
    a_mm = st_s.node.attrs
    out_lbls_mm = tuple(a_mm["output"])
    sh_mm = sym_shapes[s]
    if not (
        len(st_s.inputs) == 2
        and len(out_lbls_mm) == 3
        and sh_mm
        and sh_mm[0].sym == reg_sym
        and sh_mm[0].factor == 1
        and len(sh_mm) == 3
        and sh_mm[1].is_static
        and sh_mm[2].is_static
    ):
        return None
    m_mm, n_mm = int(sh_mm[1].factor), int(sh_mm[2].factor)
    m_lbl_mm, n_lbl_mm = out_lbls_mm[1], out_lbls_mm[2]
    in0_mm, in1_mm = st_s.inputs
    l0_mm, l1_mm = tuple(a_mm["labels"][0]), tuple(a_mm["labels"][1])
    sh0_mm, sh1_mm = sym_shapes[in0_mm], sym_shapes[in1_mm]

    def _unwrap_mm_operand(ch_raw: int, expected_elems: int) -> int | None:
        """Unwrap contiguous virtual reshape/stop_gradient views to a materialized SMEM/HBM source."""
        cur = ch_raw
        while plan.steps[cur].virtual:
            nd_c = plan.steps[cur].node
            if (
                nd_c.op in ("reshape", "stop_gradient")
                and len(plan.steps[cur].inputs) == 1
            ):
                cur = plan.steps[cur].inputs[0]
            else:
                return None
        sh_c = sym_shapes[cur]
        if not (
            sh_c
            and sh_c[0].sym == reg_sym
            and sh_c[0].factor == 1
            and all(d.is_static for d in sh_c[1:])
            and math.prod(int(d.factor) for d in sh_c[1:]) == expected_elems
            and plan.steps[cur].node.spec.dtype == "float32"
        ):
            return None
        if (
            cur not in eff_smem_offsets
            and cur not in dyn_slot_id
            and (nl_reg_promoted is None or cur not in nl_reg_promoted)
        ):
            return None
        return cur

    if not (
        len(l0_mm) == 3
        and len(l1_mm) == 3
        and l0_mm[0] == out_lbls_mm[0]
        and l1_mm[0] == out_lbls_mm[0]
        and sh0_mm[0].sym == reg_sym
        and sh0_mm[0].factor == 1
        and sh1_mm[0].sym == reg_sym
        and sh1_mm[0].factor == 1
        and sh0_mm[1].is_static
        and sh0_mm[2].is_static
        and sh1_mm[1].is_static
        and sh1_mm[2].is_static
        and plan.steps[in0_mm].node.spec.dtype == "float32"
        and plan.steps[in1_mm].node.spec.dtype == "float32"
    ):
        return None
    in0_src = (
        -1
        if (direct_sparse_a is not None and direct_sparse_a[0] == 0)
        else _unwrap_mm_operand(in0_mm, int(sh0_mm[1].factor) * int(sh0_mm[2].factor))
    )
    in1_src = (
        -1
        if (direct_sparse_a is not None and direct_sparse_a[0] == 1)
        else _unwrap_mm_operand(in1_mm, int(sh1_mm[1].factor) * int(sh1_mm[2].factor))
    )
    if in0_src is None or in1_src is None:
        return None

    def _in_fast_local(ch_x: int) -> bool:
        return ch_x in eff_smem_offsets or (
            nl_reg_promoted is not None and ch_x in nl_reg_promoted
        )

    def _mm_load_2d(
        ch_x: int, r_expr: str, c_expr: str, n_rows_x: int, n_cols_x: int
    ) -> str | None:
        if nl_reg_promoted and ch_x in nl_reg_promoted:
            if (
                n_cols_x == 32
                and nl_reg_promoted[ch_x] == n_rows_x * 32
                and c_expr in ("col", "l_lane", "static_cast<unsigned int>(l_lane)")
            ):
                _rv_x = (
                    nl_reg_var_names.get(ch_x, f"reg_s{ch_x}")
                    if nl_reg_var_names
                    else f"reg_s{ch_x}"
                )
                return f"{_rv_x}[{r_expr}]"
            return None
        flat_x = f"{r_expr} * {n_cols_x}u + {c_expr}"
        if ch_x in eff_smem_offsets:
            return f"sm_node[{eff_smem_offsets[ch_x]} + {flat_x}]"
        if ch_x in dyn_slot_id:
            sl_x = dyn_slot_id[ch_x]
            off_x = (
                f"__ldg(dyn_offs + {sl_x})" if eff_use_offs_ptr else f"dyn_off_{sl_x}"
            )
            if ch_x in fp16_dyn_steps:
                return (
                    f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_x}) "
                    f"+ static_cast<size_t>(node_i) * {n_rows_x * n_cols_x}ULL + {flat_x}))"
                )
            return (
                f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_x}) "
                f"+ static_cast<size_t>(node_i) * {n_rows_x * n_cols_x}ULL + {flat_x})"
            )
        return None

    def _mm_stores(col_expr: str, row_expr: str = "am") -> list[str]:
        stores: list[str] = []
        if (
            nl_reg_promoted
            and s in nl_reg_promoted
            and n_mm == 32
            and nl_reg_promoted[s] == m_mm * 32
            and col_expr in ("col", "l_lane", "static_cast<unsigned int>(l_lane)")
        ):
            _rv_s = (
                nl_reg_var_names.get(s, f"reg_s{s}")
                if nl_reg_var_names
                else f"reg_s{s}"
            )
            stores.append(f"{_rv_s}[{row_expr}] = val_s;")
        elif s in eff_smem_offsets and s in reg.smem_offsets:
            stores.append(
                f"sm_node[{eff_smem_offsets[s]} + {row_expr} * {n_mm}u + {col_expr}] = val_s;"
            )
        if nl_scatter_store_fn is not None:
            _sc_blk_ok = bool(
                n_mm == 32
                and col_expr in ("col", "l_lane", "static_cast<unsigned int>(l_lane)")
            )
            _sc_ep = nl_scatter_store_fn(
                s, f"{row_expr} * {n_mm}u + {col_expr}", _sc_blk_ok
            )
            if _sc_ep:
                stores.extend(_sc_ep)
        if s in reg.external_outputs and s in dyn_slot_id:
            sl_o = dyn_slot_id[s]
            off_o = (
                f"__ldg(dyn_offs + {sl_o})" if eff_use_offs_ptr else f"dyn_off_{sl_o}"
            )
            if not (s == fp16_step and fp16_skip_f32):
                if s in fp16_dyn_steps:
                    stores.append(
                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_o})"
                        f"[static_cast<size_t>(node_i) * {m_mm * n_mm}ULL + {row_expr} * {n_mm}u + {col_expr}] = {lowp_f_to_1}(val_s);"
                    )
                else:
                    stores.append(
                        f"reinterpret_cast<float*>(dyn_arena + {off_o})"
                        f"[static_cast<size_t>(node_i) * {m_mm * n_mm}ULL + {row_expr} * {n_mm}u + {col_expr}] = val_s;"
                    )
            if s == fp16_step:
                stores.append(
                    f"fp16_out[static_cast<size_t>(node_i) * {m_mm * n_mm}ULL + {row_expr} * {n_mm}u + {col_expr}] = {lowp_f_to_1}(val_s);"
                )
        return stores

    coeff = a_mm["coefficient"]
    # Path A: NT (K innermost on both operands, K >= 16, M >= 4, N >= 4).
    if (
        4 <= m_mm
        and 4 <= n_mm
        and l0_mm[2] == l1_mm[2]
        and l0_mm[2] not in out_lbls_mm
        and int(sh0_mm[2].factor) >= 16
        and int(sh0_mm[2].factor) == int(sh1_mm[2].factor)
        and (
            (l0_mm[1] == m_lbl_mm and l1_mm[1] == n_lbl_mm)
            or (l0_mm[1] == n_lbl_mm and l1_mm[1] == m_lbl_mm)
        )
    ):
        k_nt = int(sh0_mm[2].factor)
        a_ch_nt, b_ch_nt = (
            (in0_src, in1_src) if l0_mm[1] == m_lbl_mm else (in1_src, in0_src)
        )
        scaled_nt = (
            "row_out"
            if coeff == (1, 1)
            else f"({_cuda_lit('float32', coeff)} * row_out)"
        )
        if k_nt <= 32:
            # Resolve optional backward output demand mask (M, N) to skip dead dot products.
            nt_dmask: list[list[int]] | None = None
            if demand_masks and s in demand_masks and m_mm <= 32 and n_mm <= 32:
                _dsym, _dax, _dsh, _dvals = demand_masks[s]
                if (_dsym is None or (_dsym == reg_sym and _dax == 0)) and len(
                    _dvals
                ) == m_mm * n_mm:
                    if sum(_dvals) <= int(0.75 * m_mm * n_mm):
                        nt_dmask = [
                            _dvals[r * n_mm : (r + 1) * n_mm] for r in range(m_mm)
                        ]
            a_ld_raw = _mm_load_2d(
                a_ch_nt, "am", "static_cast<unsigned int>(l_lane)", m_mm, k_nt
            )
            b_ld_raw = _mm_load_2d(
                b_ch_nt, "bn", "static_cast<unsigned int>(l_lane)", n_mm, k_nt
            )
            if a_ld_raw is not None and b_ld_raw is not None:
                a_ld = (
                    a_ld_raw
                    if k_nt == 32
                    else f"((l_lane < {k_nt}) ? ({a_ld_raw}) : 0.0f)"
                )
                b_ld = (
                    b_ld_raw
                    if k_nt == 32
                    else f"((l_lane < {k_nt}) ? ({b_ld_raw}) : 0.0f)"
                )
                if nt_dmask is not None and (
                    (_in_fast_local(b_ch_nt) and n_mm <= 32)
                    or (_in_fast_local(a_ch_nt) and m_mm <= 32 and n_mm <= 32)
                ):
                    # Block-grouped demand-masked NT contraction:
                    # Partition active rows by their identical live-column masks.
                    # Whenever every group has <= 4 live columns, load each group's
                    # B columns ONCE into registers, interleave the 5-stage warp
                    # shuffle butterfly across all live columns for 2x-4x shuffle
                    # ILP, and emit 100% coalesced row-major stores (eliminating
                    # strided scattered stores and redundant SMEM/HBM reloads).
                    _grp_rows: dict[tuple[int, ...], list[int]] = {}
                    _zero_rows: list[int] = []
                    for am_i in range(m_mm):
                        cols_i = tuple(
                            bn_i for bn_i in range(n_mm) if bool(nt_dmask[am_i][bn_i])
                        )
                        if not cols_i:
                            _zero_rows.append(am_i)
                        else:
                            _grp_rows.setdefault(cols_i, []).append(am_i)
                    if _grp_rows and all(len(cols_g) <= 8 for cols_g in _grp_rows):
                        _internal_only_nt = (
                            s not in reg.external_outputs and s in eff_smem_offsets
                        )
                        _reg_coal_hbm = (
                            (not _internal_only_nt)
                            and (s in reg.external_outputs)
                            and (s in dyn_slot_id)
                            and (s not in eff_smem_offsets)
                            and (s != fp16_step)
                            and (m_mm * n_mm <= 128)
                        )
                        blk_blocks: list[str] = []
                        if _reg_coal_hbm:
                            n_flat_nt = m_mm * n_mm
                            n_slots_nt = (n_flat_nt + 31) // 32
                            for sk_i in range(n_slots_nt):
                                blk_blocks.append(f"    float nt_out_{sk_i} = 0.0f;")
                        elif not _internal_only_nt:
                            for am_z in _zero_rows:
                                stores_z = _mm_stores(
                                    "static_cast<unsigned int>(l_lane)",
                                    row_expr=f"{am_z}u",
                                )
                                blk_blocks.append(
                                    f"    if (l_lane < {n_mm}) {{ const float val_s = 0.0f; {' '.join(stores_z)} }}"
                                )

                        def _emit_butterfly_reduce_lines(
                            acc_vars: list[str],
                        ) -> tuple[list[str], str]:
                            """Emit butterfly warp reduce-scatter for 2..8 accumulators.

                            Halves the active accumulator count at each power-of-2
                            stride (bit = 1, 2, ...), then finishes the remaining
                            XOR shuffles on a single scalar ``rs`` so lane ``m``
                            (and ``m + k*p2``) holds ``sum(acc_vars[m])``.
                            """
                            n_a = len(acc_vars)
                            p2 = 1 << (n_a - 1).bit_length()
                            cur: list[str | None] = list(acc_vars) + [None] * (p2 - n_a)
                            out_l: list[str] = []
                            st_i = 0
                            bit = 1
                            while len(cur) > 1:
                                nxt: list[str | None] = []
                                for k_i in range(0, len(cur), 2):
                                    lo_v, hi_v = cur[k_i], cur[k_i + 1]
                                    if lo_v is None and hi_v is None:
                                        nxt.append(None)
                                        continue
                                    lo_e = lo_v if lo_v is not None else "0.0f"
                                    hi_e = hi_v if hi_v is not None else "0.0f"
                                    vn = f"br_{st_i}_{k_i // 2}"
                                    out_l.append(
                                        f"        float {vn} = ((l_lane & {bit}) ? ({lo_e}) : ({hi_e}));"
                                    )
                                    out_l.append(
                                        f"        {vn} = ((l_lane & {bit}) ? ({hi_e}) : ({lo_e})) + __shfl_xor_sync(node_mask, {vn}, {bit}, 32);"
                                    )
                                    nxt.append(vn)
                                cur = nxt
                                bit <<= 1
                                st_i += 1
                            rs_v = cur[0]
                            assert rs_v is not None
                            sh_off = p2
                            while sh_off <= 16:
                                out_l.append(
                                    f"        {rs_v} += __shfl_xor_sync(node_mask, {rs_v}, {sh_off}, 32);"
                                )
                                sh_off <<= 1
                            return out_l, rs_v

                        for cols_g, rows_g in _grp_rows.items():
                            g_lines: list[str] = ["    {"]
                            for ci_g, bn_g in enumerate(cols_g):
                                b_ld_g = _mm_load_2d(
                                    b_ch_nt,
                                    f"{bn_g}u",
                                    "static_cast<unsigned int>(l_lane)",
                                    n_mm,
                                    k_nt,
                                )
                                assert b_ld_g is not None
                                b_ld_ge = (
                                    b_ld_g
                                    if k_nt == 32
                                    else f"((l_lane < {k_nt}) ? ({b_ld_g}) : 0.0f)"
                                )
                                g_lines.append(
                                    f"      const float bg_{ci_g} = {b_ld_ge};"
                                )
                            live_col_cond = (
                                " || ".join(f"(l_lane == {c_g})" for c_g in cols_g)
                                if _internal_only_nt
                                else f"l_lane < {n_mm}"
                            )
                            # Batch pairs of rows into a single <=8-way butterfly
                            # warp reduce-scatter when writing register-buffered
                            # outputs, cutting __shfl_xor_sync counts by ~3x.
                            row_batches: list[list[int]] = []
                            if _reg_coal_hbm and 2 <= len(cols_g) <= 4:
                                r_pos = 0
                                while r_pos < len(rows_g):
                                    if r_pos + 1 < len(rows_g):
                                        row_batches.append(
                                            [rows_g[r_pos], rows_g[r_pos + 1]]
                                        )
                                        r_pos += 2
                                    else:
                                        row_batches.append([rows_g[r_pos]])
                                        r_pos += 1
                            else:
                                row_batches = [[am_i] for am_i in rows_g]

                            for r_batch in row_batches:
                                g_lines.append("      {")
                                acc_vars: list[str] = []
                                batch_meta: list[tuple[int, int]] = []
                                for rb_i, am_i in enumerate(r_batch):
                                    a_ld_c = _mm_load_2d(
                                        a_ch_nt,
                                        f"{am_i}u",
                                        "static_cast<unsigned int>(l_lane)",
                                        m_mm,
                                        k_nt,
                                    )
                                    assert a_ld_c is not None
                                    a_ld_ce = (
                                        a_ld_c
                                        if k_nt == 32
                                        else f"((l_lane < {k_nt}) ? ({a_ld_c}) : 0.0f)"
                                    )
                                    a_vn = (
                                        "a_val"
                                        if len(r_batch) == 1
                                        else f"a_val_{rb_i}"
                                    )
                                    g_lines.append(
                                        f"        const float {a_vn} = {a_ld_ce};"
                                    )
                                    for ci_g, bn_g in enumerate(cols_g):
                                        av_name = f"acc_{len(acc_vars)}"
                                        g_lines.append(
                                            f"        float {av_name} = {a_vn} * bg_{ci_g};"
                                        )
                                        acc_vars.append(av_name)
                                        batch_meta.append((am_i, bn_g))

                                if len(acc_vars) >= 2:
                                    bf_lines, rs_var = _emit_butterfly_reduce_lines(
                                        acc_vars
                                    )
                                    g_lines.extend(bf_lines)
                                    if _reg_coal_hbm:
                                        sk_groups: dict[int, list[tuple[int, int]]] = {}
                                        for m_idx, (am_i, bn_g) in enumerate(
                                            batch_meta
                                        ):
                                            flat_i = am_i * n_mm + bn_g
                                            sk_groups.setdefault(
                                                flat_i // 32, []
                                            ).append((flat_i % 32, m_idx))
                                        for sk_i, items in sk_groups.items():
                                            g_lines.append("        {")
                                            g_lines.append("          int src_l = 0;")
                                            for it_k, (ow_l, m_idx) in enumerate(items):
                                                kw_s = "if" if it_k == 0 else "else if"
                                                g_lines.append(
                                                    f"          {kw_s} (l_lane == {ow_l}) src_l = {m_idx};"
                                                )
                                            g_lines.append(
                                                f"          const float v_r = __shfl_sync(node_mask, {rs_var}, src_l, 32);"
                                            )
                                            v_out = (
                                                "v_r"
                                                if coeff == (1, 1)
                                                else f"({_cuda_lit('float32', coeff)} * v_r)"
                                            )
                                            ow_cond = " || ".join(
                                                f"(l_lane == {ow_l})"
                                                for ow_l, _ in items
                                            )
                                            g_lines.append(
                                                f"          if ({ow_cond}) nt_out_{sk_i} = {v_out};"
                                            )
                                            g_lines.append("        }")
                                    else:
                                        am_i = r_batch[0]
                                        stores_am = _mm_stores(
                                            "static_cast<unsigned int>(l_lane)",
                                            row_expr=f"{am_i}u",
                                        )
                                        g_lines.append("        int src_l = 0;")
                                        for ci_g, bn_g in enumerate(cols_g):
                                            kw_s = "if" if ci_g == 0 else "else if"
                                            g_lines.append(
                                                f"        {kw_s} (l_lane == {bn_g}) src_l = {ci_g};"
                                            )
                                        g_lines.append(
                                            f"        const float v_r = __shfl_sync(node_mask, {rs_var}, src_l, 32);"
                                        )
                                        col_hit = " || ".join(
                                            f"(l_lane == {bn_g})" for bn_g in cols_g
                                        )
                                        g_lines.append(
                                            f"        const float row_out = ({col_hit}) ? v_r : 0.0f;"
                                        )
                                        g_lines.append(
                                            f"        if ({live_col_cond}) {{"
                                        )
                                        g_lines.append(
                                            f"          const float val_s = {scaled_nt};"
                                        )
                                        g_lines.append(
                                            f"          {' '.join(stores_am)}"
                                        )
                                        g_lines.append("        }")
                                else:
                                    for sh_off in (16, 8, 4, 2, 1):
                                        g_lines.append(
                                            f"        acc_0 += __shfl_xor_sync(node_mask, acc_0, {sh_off}, 32);"
                                        )
                                    am_i, bn_g = batch_meta[0]
                                    if _reg_coal_hbm:
                                        flat_i = am_i * n_mm + bn_g
                                        sk_i = flat_i // 32
                                        ow_l = flat_i % 32
                                        v_acc = (
                                            "acc_0"
                                            if coeff == (1, 1)
                                            else f"({_cuda_lit('float32', coeff)} * acc_0)"
                                        )
                                        g_lines.append(
                                            f"        if (l_lane == {ow_l}) nt_out_{sk_i} = {v_acc};"
                                        )
                                    else:
                                        stores_am = _mm_stores(
                                            "static_cast<unsigned int>(l_lane)",
                                            row_expr=f"{am_i}u",
                                        )
                                        g_lines.append(
                                            f"        const float row_out = (l_lane == {bn_g}) ? acc_0 : 0.0f;"
                                        )
                                        g_lines.append(
                                            f"        if ({live_col_cond}) {{"
                                        )
                                        g_lines.append(
                                            f"          const float val_s = {scaled_nt};"
                                        )
                                        g_lines.append(
                                            f"          {' '.join(stores_am)}"
                                        )
                                        g_lines.append("        }")
                                g_lines.append("      }")
                            g_lines.append("    }")
                            blk_blocks.append("\n".join(g_lines))
                        if _reg_coal_hbm:
                            sl_nt = dyn_slot_id[s]
                            off_nt = (
                                f"__ldg(dyn_offs + {sl_nt})"
                                if eff_use_offs_ptr
                                else f"dyn_off_{sl_nt}"
                            )
                            n_flat_nt = m_mm * n_mm
                            n_slots_nt = (n_flat_nt + 31) // 32
                            for sk_i in range(n_slots_nt):
                                base_nt = sk_i * 32
                                rem_nt = n_flat_nt - base_nt
                                if s in fp16_dyn_steps:
                                    st_nt = (
                                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_nt})"
                                        f"[static_cast<size_t>(node_i) * {n_flat_nt}ULL + {base_nt}u + static_cast<unsigned int>(l_lane)]"
                                        f" = {lowp_f_to_1}(nt_out_{sk_i});"
                                    )
                                else:
                                    st_nt = (
                                        f"reinterpret_cast<float*>(dyn_arena + {off_nt})"
                                        f"[static_cast<size_t>(node_i) * {n_flat_nt}ULL + {base_nt}u + static_cast<unsigned int>(l_lane)]"
                                        f" = nt_out_{sk_i};"
                                    )
                                if rem_nt >= 32:
                                    blk_blocks.append(f"    {st_nt}")
                                else:
                                    blk_blocks.append(
                                        f"    if (l_lane < {rem_nt}) {{ {st_nt} }}"
                                    )
                        return "  {\n" + "\n".join(blk_blocks) + "\n  }"
                if nt_dmask is not None and _in_fast_local(b_ch_nt) and n_mm <= 32:
                    # Demand-masked streaming SMEM-B NT contraction: skip all provably
                    # dead (am, bn) dot products (zero b_reg, 0 SMEM bank conflicts).
                    row_blocks: list[str] = []
                    for am_i in range(m_mm):
                        live_bns = [
                            bn_i for bn_i in range(n_mm) if bool(nt_dmask[am_i][bn_i])
                        ]
                        stores_am = _mm_stores(
                            "static_cast<unsigned int>(l_lane)", row_expr=f"{am_i}u"
                        )
                        if not live_bns:
                            row_blocks.append(
                                f"    if (l_lane < {n_mm}) {{ const float val_s = 0.0f; {' '.join(stores_am)} }}"
                            )
                            continue
                        a_ld_c = _mm_load_2d(
                            a_ch_nt,
                            f"{am_i}u",
                            "static_cast<unsigned int>(l_lane)",
                            m_mm,
                            k_nt,
                        )
                        assert a_ld_c is not None
                        a_ld_ce = (
                            a_ld_c
                            if k_nt == 32
                            else f"((l_lane < {k_nt}) ? ({a_ld_c}) : 0.0f)"
                        )
                        bns_lit = ", ".join(str(x) for x in live_bns)
                        row_blocks.append(
                            f"    {{\n"
                            f"      static constexpr uint8_t kBns[{len(live_bns)}] = {{{bns_lit}}};\n"
                            f"      const float a_val = {a_ld_ce};\n"
                            f"      float row_out = 0.0f;\n"
                            f"#pragma unroll 1\n"
                            f"      for (unsigned int bi = 0; bi < {len(live_bns)}u; ++bi) {{\n"
                            f"        const unsigned int bn = static_cast<unsigned int>(kBns[bi]);\n"
                            f"        float acc = a_val * ({b_ld});\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                            f"        if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                            f"      }}\n"
                            f"      if (l_lane < {n_mm}) {{\n"
                            f"        const float val_s = {scaled_nt};\n"
                            f"        {' '.join(stores_am)}\n"
                            f"      }}\n"
                            f"    }}"
                        )
                    return "  {\n" + "\n".join(row_blocks) + "\n  }"
                if nt_dmask is not None and _in_fast_local(a_ch_nt) and m_mm <= 32:
                    # Demand-masked streaming SMEM-A / HBM-B NT contraction: coalesced
                    # once-per-live-column HBM load + skip all dead (am, bn) dot products.
                    scaled_col = (
                        "col_out"
                        if coeff == (1, 1)
                        else f"({_cuda_lit('float32', coeff)} * col_out)"
                    )
                    col_blocks: list[str] = []
                    for bn_i in range(n_mm):
                        live_ams = [
                            am_i for am_i in range(m_mm) if bool(nt_dmask[am_i][bn_i])
                        ]
                        stores_bn = _mm_stores(
                            f"{bn_i}u", row_expr="static_cast<unsigned int>(l_lane)"
                        )
                        if not live_ams:
                            col_blocks.append(
                                f"    if (l_lane < {m_mm}) {{ const float val_s = 0.0f; {' '.join(stores_bn)} }}"
                            )
                            continue
                        b_ld_c = _mm_load_2d(
                            b_ch_nt,
                            f"{bn_i}u",
                            "static_cast<unsigned int>(l_lane)",
                            n_mm,
                            k_nt,
                        )
                        assert b_ld_c is not None
                        b_ld_ce = (
                            b_ld_c
                            if k_nt == 32
                            else f"((l_lane < {k_nt}) ? ({b_ld_c}) : 0.0f)"
                        )
                        ams_lit = ", ".join(str(x) for x in live_ams)
                        col_blocks.append(
                            f"    {{\n"
                            f"      static constexpr uint8_t kAms[{len(live_ams)}] = {{{ams_lit}}};\n"
                            f"      const float b_val = {b_ld_ce};\n"
                            f"      float col_out = 0.0f;\n"
                            f"#pragma unroll 1\n"
                            f"      for (unsigned int ai = 0; ai < {len(live_ams)}u; ++ai) {{\n"
                            f"        const unsigned int am = static_cast<unsigned int>(kAms[ai]);\n"
                            f"        float acc = ({a_ld}) * b_val;\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                            f"        if (l_lane == static_cast<int>(am)) col_out = acc;\n"
                            f"      }}\n"
                            f"      if (l_lane < {m_mm}) {{\n"
                            f"        const float val_s = {scaled_col};\n"
                            f"        {' '.join(stores_bn)}\n"
                            f"      }}\n"
                            f"    }}"
                        )
                    return "  {\n" + "\n".join(col_blocks) + "\n  }"
                if (is_small_region and n_mm <= 16) or (
                    _in_fast_local(b_ch_nt) and n_mm <= 4
                ):
                    # Sub-case A1: Register-cached b_reg[N] for tiny regions or N <= 4.
                    stores_nt = _mm_stores("static_cast<unsigned int>(l_lane)")
                    return (
                        f"  {{\n"
                        f"    float b_reg[{n_mm}];\n"
                        f"#pragma unroll\n"
                        f"    for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{ b_reg[bn] = {b_ld}; }}\n"
                        f"    for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"      const float a_val = {a_ld};\n"
                        f"      float row_out = 0.0f;\n"
                        f"#pragma unroll\n"
                        f"      for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{\n"
                        f"        float acc = a_val * b_reg[bn];\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                        f"        if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                        f"      }}\n"
                        f"      if (l_lane < {n_mm}) {{\n"
                        f"        const float val_s = {scaled_nt};\n"
                        f"        {' '.join(stores_nt)}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"  }}"
                    )
                if _in_fast_local(b_ch_nt) and n_mm <= 32:
                    # Sub-case A2: Zero-b_reg streaming SMEM-B NT contraction.
                    # Keeps register footprint minimal in large regions while achieving
                    # 100% coalesced reads and 0 SMEM bank conflicts across k = l_lane.
                    stores_nt = _mm_stores("static_cast<unsigned int>(l_lane)")
                    return (
                        f"  {{\n"
                        f"#pragma unroll 1\n"
                        f"    for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"      const float a_val = {a_ld};\n"
                        f"      float row_out = 0.0f;\n"
                        f"#pragma unroll 1\n"
                        f"      for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{\n"
                        f"        float acc = a_val * ({b_ld});\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                        f"        if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                        f"      }}\n"
                        f"      if (l_lane < {n_mm}) {{\n"
                        f"        const float val_s = {scaled_nt};\n"
                        f"        {' '.join(stores_nt)}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"  }}"
                    )
                if _in_fast_local(a_ch_nt) and m_mm <= 32:
                    # Sub-case A3: Zero-b_reg streaming SMEM-A / HBM-B NT contraction.
                    # Outer loop loads each HBM row B[bn, l_lane] once (100% coalesced)
                    # and streams SMEM rows A[am, l_lane] conflict-free with 0 register array.
                    scaled_col = (
                        "col_out"
                        if coeff == (1, 1)
                        else f"({_cuda_lit('float32', coeff)} * col_out)"
                    )
                    stores_nt_c = _mm_stores(
                        "bn", row_expr="static_cast<unsigned int>(l_lane)"
                    )
                    return (
                        f"  {{\n"
                        f"#pragma unroll 1\n"
                        f"    for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{\n"
                        f"      const float b_val = {b_ld};\n"
                        f"      float col_out = 0.0f;\n"
                        f"#pragma unroll 1\n"
                        f"      for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"        float acc = ({a_ld}) * b_val;\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                        f"        if (l_lane == static_cast<int>(am)) col_out = acc;\n"
                        f"      }}\n"
                        f"      if (l_lane < {m_mm}) {{\n"
                        f"        const float val_s = {scaled_col};\n"
                        f"        {' '.join(stores_nt_c)}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"  }}"
                    )
        elif 32 < k_nt <= 256 and (b_ch_nt in eff_smem_offsets or is_small_region):
            k_chunks = (k_nt + 31) // 32
            n_blk = min(n_mm, 16 if k_chunks == 1 else (8 if k_chunks <= 2 else 4))
            a_ld_t = _mm_load_2d(a_ch_nt, "am", "kk", m_mm, k_nt)
            b_ld_t = _mm_load_2d(b_ch_nt, "bn_g", "kk", n_mm, k_nt)
            if a_ld_t is not None and b_ld_t is not None:
                k_exact = (k_nt % 32) == 0
                a_expr_t = (
                    a_ld_t if k_exact else f"((kk < {k_nt}u) ? ({a_ld_t}) : 0.0f)"
                )
                b_cond_t = (
                    f"bn_g < {n_mm}u"
                    if k_exact
                    else f"(bn_g < {n_mm}u && kk < {k_nt}u)"
                )
                stores_nt_t = _mm_stores("out_col")
                return (
                    f"  {{\n"
                    f"    for (unsigned int bn_base = 0; bn_base < {n_mm}u; bn_base += {n_blk}u) {{\n"
                    f"      float b_reg[{n_blk}][{k_chunks}];\n"
                    f"#pragma unroll\n"
                    f"      for (unsigned int bn = 0; bn < {n_blk}u; ++bn) {{\n"
                    f"        const unsigned int bn_g = bn_base + bn;\n"
                    f"#pragma unroll\n"
                    f"        for (unsigned int kc = 0; kc < {k_chunks}u; ++kc) {{\n"
                    f"          const unsigned int kk = kc * 32u + static_cast<unsigned int>(l_lane);\n"
                    f"          b_reg[bn][kc] = ({b_cond_t}) ? ({b_ld_t}) : 0.0f;\n"
                    f"        }}\n"
                    f"      }}\n"
                    f"      for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                    f"        float a_reg[{k_chunks}];\n"
                    f"#pragma unroll\n"
                    f"        for (unsigned int kc = 0; kc < {k_chunks}u; ++kc) {{\n"
                    f"          const unsigned int kk = kc * 32u + static_cast<unsigned int>(l_lane);\n"
                    f"          a_reg[kc] = {a_expr_t};\n"
                    f"        }}\n"
                    f"        float row_out = 0.0f;\n"
                    f"#pragma unroll\n"
                    f"        for (unsigned int bn = 0; bn < {n_blk}u; ++bn) {{\n"
                    f"          float acc = 0.0f;\n"
                    f"#pragma unroll\n"
                    f"          for (unsigned int kc = 0; kc < {k_chunks}u; ++kc) {{\n"
                    f"            acc = fmaf(a_reg[kc], b_reg[bn][kc], acc);\n"
                    f"          }}\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                    f"          if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                    f"        }}\n"
                    f"        const unsigned int out_col = bn_base + static_cast<unsigned int>(l_lane);\n"
                    f"        if (l_lane < {n_blk} && out_col < {n_mm}u) {{\n"
                    f"          const float val_s = {scaled_nt};\n"
                    f"          {' '.join(stores_nt_t)}\n"
                    f"        }}\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"  }}"
                )

    # Path B: NN/TN column-register-tiled (N >= 16, K >= 4, M >= 4).
    if 4 <= m_mm and 16 <= n_mm:
        a_ch_nn: int | None = None
        b_ch_nn: int | None = None
        a_trans_nn = False
        k_nn = 0
        a_raw_nn: int | None = None
        if l1_mm[2] == n_lbl_mm and l1_mm[1] not in out_lbls_mm:
            k_lbl_nn = l1_mm[1]
            if l0_mm[1] == m_lbl_mm and l0_mm[2] == k_lbl_nn:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in0_src,
                    in1_src,
                    False,
                    int(sh1_mm[1].factor),
                    in0_mm,
                )
            elif l0_mm[1] == k_lbl_nn and l0_mm[2] == m_lbl_mm:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in0_src,
                    in1_src,
                    True,
                    int(sh1_mm[1].factor),
                    in0_mm,
                )
        elif l0_mm[2] == n_lbl_mm and l0_mm[1] not in out_lbls_mm:
            k_lbl_nn = l0_mm[1]
            if l1_mm[1] == m_lbl_mm and l1_mm[2] == k_lbl_nn:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in1_src,
                    in0_src,
                    False,
                    int(sh0_mm[1].factor),
                    in1_mm,
                )
            elif l1_mm[1] == k_lbl_nn and l1_mm[2] == m_lbl_mm:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in1_src,
                    in0_src,
                    True,
                    int(sh0_mm[1].factor),
                    in1_mm,
                )
        # Direct source-backed block-partitioned sparse Path B:
        # Reads nonzero entries of op(A)[M, K] straight from compact backing
        # tensors discovered by StaticSupport, eliminating dense sparse-assembly
        # SMEM/HBM buffers and loading only one connected block's B columns at a time.
        if (
            direct_sparse_a is not None
            and a_ch_nn == -1
            and b_ch_nn is not None
            and b_ch_nn >= 0
            and 4 <= k_nn <= 28
        ):
            _, _sp_trans, sup_a, _ = direct_sparse_a
            scaled_nn = (
                "ein_acc"
                if coeff == (1, 1)
                else f"({_cuda_lit('float32', coeff)} * ein_acc)"
            )
            col_loop_open = (
                "    const unsigned int col = static_cast<unsigned int>(l_lane);\n"
                if n_mm <= 32
                else f"    for (unsigned int col_base = 0; col_base < {n_mm}u; col_base += 32u) {{\n"
                f"      const unsigned int col = col_base + static_cast<unsigned int>(l_lane);\n"
            )
            col_loop_close = "" if n_mm <= 32 else "    }\n"
            col_guard_open = (
                "" if (n_mm % 32 == 0) else f"      if (col < {n_mm}u) {{\n"
            )
            col_guard_close = "" if (n_mm % 32 == 0) else "      }\n"

            def _load_support_src(src_id: int, flat_idx: int) -> str | None:
                if uniform_constants and src_id in uniform_constants:
                    return _cuda_lit("float32", uniform_constants[src_id])
                if src_id in eff_smem_offsets:
                    return f"sm_node[{eff_smem_offsets[src_id]} + {flat_idx}u]"
                if src_id in dyn_slot_id:
                    sl_src = dyn_slot_id[src_id]
                    off_src = (
                        f"__ldg(dyn_offs + {sl_src})"
                        if eff_use_offs_ptr
                        else f"dyn_off_{sl_src}"
                    )
                    w_src = int(_sym_product(sym_shapes[src_id]).factor)
                    if src_id in fp16_dyn_steps:
                        return (
                            f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_src}) "
                            f"+ static_cast<size_t>(node_i) * {w_src}ULL + {flat_idx}u))"
                        )
                    return (
                        f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_src}) "
                        f"+ static_cast<size_t>(node_i) * {w_src}ULL + {flat_idx}u)"
                    )
                if static_offsets and src_id in static_offsets:
                    return (
                        f"__ldg(reinterpret_cast<const float*>(static_arena + {static_offsets[src_id]}ULL) "
                        f"+ {flat_idx}u)"
                    )
                return None

            def _emit_affine_expr(entry: AffineEntry) -> str | None:
                parts: list[str] = []
                if entry.const != 0:
                    parts.append(
                        _cuda_lit(
                            "float32",
                            (entry.const.numerator, entry.const.denominator),
                        )
                    )
                for sid, sflat, cf in entry.terms:
                    ld = _load_support_src(sid, sflat)
                    if ld is None:
                        return None
                    if cf == 1:
                        parts.append(ld)
                    elif cf == -1:
                        parts.append(f"(-({ld}))")
                    else:
                        lit = _cuda_lit("float32", (cf.numerator, cf.denominator))
                        parts.append(f"({lit} * ({ld}))")
                if not parts:
                    return "0.0f"
                if len(parts) == 1:
                    return parts[0]
                return "(" + " + ".join(parts) + ")"

            grid_2d = sup_a.grid_2d(m_mm, k_nn, transpose=a_trans_nn)
            blocks_2d = sup_a.connected_blocks_2d(m_mm, k_nn, transpose=a_trans_nn)
            covered_rows = {r for rows_b, _ in blocks_2d for r in rows_b}
            zero_rows_sp = [r for r in range(m_mm) if r not in covered_rows]
            same_smem_b = (
                s in eff_smem_offsets
                and b_ch_nn in eff_smem_offsets
                and eff_smem_offsets[s] == eff_smem_offsets[b_ch_nn]
            )
            ok_ds = True
            body_chunks: list[str] = []
            if same_smem_b or len(blocks_2d) <= 1:
                active_cols = sorted({c for _, cols_b in blocks_2d for c in cols_b})
                col_to_slot = {c: idx_c for idx_c, c in enumerate(active_cols)}
                if active_cols:
                    body_chunks.append(f"        float b_col[{len(active_cols)}];")
                    for idx_c, bk_i in enumerate(active_cols):
                        b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                        if b_ld_i is None:
                            ok_ds = False
                            break
                        body_chunks.append(f"        b_col[{idx_c}] = {b_ld_i};")
                if ok_ds:
                    for am_i in range(m_mm):
                        stores_am = _mm_stores("col", row_expr=f"{am_i}u")
                        nz_e = [
                            (bk_i, grid_2d[am_i][bk_i])
                            for bk_i in range(k_nn)
                            if grid_2d[am_i][bk_i] is not None
                            and not grid_2d[am_i][bk_i].is_zero
                        ]
                        if not nz_e:
                            body_chunks.append(
                                f"        {{ const float val_s = 0.0f; {' '.join(stores_am)} }}"
                            )
                            continue
                        row_stmts: list[str] = []
                        for t_idx, (bk_i, ent) in enumerate(nz_e):
                            assert ent is not None
                            bv = f"b_col[{col_to_slot[bk_i]}]"
                            if ent.is_one:
                                row_stmts.append(
                                    f"float ein_acc = {bv};"
                                    if t_idx == 0
                                    else f"ein_acc += {bv};"
                                )
                            else:
                                a_ex = _emit_affine_expr(ent)
                                if a_ex is None:
                                    ok_ds = False
                                    break
                                row_stmts.append(
                                    f"float ein_acc = ({a_ex}) * {bv};"
                                    if t_idx == 0
                                    else f"ein_acc = fmaf({a_ex}, {bv}, ein_acc);"
                                )
                        if not ok_ds:
                            break
                        row_stmts.append(f"const float val_s = {scaled_nn};")
                        row_stmts.append(" ".join(stores_am))
                        body_chunks.append("        { " + " ".join(row_stmts) + " }")
            else:
                # Disjoint connected blocks: load only one block's B columns at a time
                # to minimize live register footprint (e.g. max 3-5 floats instead of K).
                for am_z in zero_rows_sp:
                    stores_z = _mm_stores("col", row_expr=f"{am_z}u")
                    body_chunks.append(
                        f"        {{ const float val_s = 0.0f; {' '.join(stores_z)} }}"
                    )
                for rows_b, cols_b in blocks_2d:
                    blk_lines: list[str] = ["        {"]
                    blk_lines.append(f"          float b_blk[{len(cols_b)}];")
                    col_to_slot = {c: idx_c for idx_c, c in enumerate(cols_b)}
                    for idx_c, bk_i in enumerate(cols_b):
                        b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                        if b_ld_i is None:
                            ok_ds = False
                            break
                        blk_lines.append(f"          b_blk[{idx_c}] = {b_ld_i};")
                    if not ok_ds:
                        break
                    for am_i in rows_b:
                        stores_am = _mm_stores("col", row_expr=f"{am_i}u")
                        nz_e = [
                            (bk_i, grid_2d[am_i][bk_i])
                            for bk_i in cols_b
                            if grid_2d[am_i][bk_i] is not None
                            and not grid_2d[am_i][bk_i].is_zero
                        ]
                        row_stmts = []
                        for t_idx, (bk_i, ent) in enumerate(nz_e):
                            assert ent is not None
                            bv = f"b_blk[{col_to_slot[bk_i]}]"
                            if ent.is_one:
                                row_stmts.append(
                                    f"float ein_acc = {bv};"
                                    if t_idx == 0
                                    else f"ein_acc += {bv};"
                                )
                            else:
                                a_ex = _emit_affine_expr(ent)
                                if a_ex is None:
                                    ok_ds = False
                                    break
                                row_stmts.append(
                                    f"float ein_acc = ({a_ex}) * {bv};"
                                    if t_idx == 0
                                    else f"ein_acc = fmaf({a_ex}, {bv}, ein_acc);"
                                )
                        if not ok_ds:
                            break
                        row_stmts.append(f"const float val_s = {scaled_nn};")
                        row_stmts.append(" ".join(stores_am))
                        blk_lines.append("          { " + " ".join(row_stmts) + " }")
                    if not ok_ds:
                        break
                    blk_lines.append("        }")
                    body_chunks.append("\n".join(blk_lines))
            if ok_ds:
                return (
                    f"  {{\n"
                    f"{col_loop_open}{col_guard_open}"
                    + "\n".join(body_chunks)
                    + f"\n{col_guard_close}{col_loop_close}"
                    f"  }}"
                )
        # Resolve compile-time structural zero/one mask for op(A)[M, K] when available.
        a_sp_mask: list[list[int]] | None = None
        a_sp_nnz = m_mm * k_nn
        if a_ch_nn is not None and struct_masks and m_mm <= 16 and 4 <= k_nn <= 28:
            _cand_m = (
                struct_masks.get(a_raw_nn)
                if a_raw_nn is not None and a_raw_nn in struct_masks
                else struct_masks.get(a_ch_nn)
            )
            if _cand_m is not None:
                _msym, _maxis, _msh, _mvals = _cand_m
                if ((_msym is None) or (_msym == reg_sym and _maxis == 0)) and len(
                    _mvals
                ) == m_mm * k_nn:
                    if a_trans_nn:
                        _m2d = [
                            [_mvals[bk * m_mm + am] for bk in range(k_nn)]
                            for am in range(m_mm)
                        ]
                    else:
                        _m2d = [
                            _mvals[am * k_nn : (am + 1) * k_nn] for am in range(m_mm)
                        ]
                    _nnz = sum(1 for row in _m2d for v in row if v != _SP_ZERO)
                    _nones = sum(1 for row in _m2d for v in row if v == _SP_ONE)
                    if _nnz <= int(0.75 * m_mm * k_nn) or _nones >= 1:
                        a_sp_mask = _m2d
                        a_sp_nnz = _nnz
        if (
            a_ch_nn is not None
            and b_ch_nn is not None
            and k_nn >= 4
            and (
                a_ch_nn in eff_smem_offsets
                or is_small_region
                or (a_sp_mask is not None and a_sp_nnz <= 28 and k_nn <= 8)
                or (_in_fast_local(b_ch_nn) and k_nn <= 16 and m_mm * k_nn <= 64)
            )
        ):
            scaled_nn = (
                "ein_acc"
                if coeff == (1, 1)
                else f"({_cuda_lit('float32', coeff)} * ein_acc)"
            )
            stores_nn = _mm_stores("col")
            col_loop_open = (
                "    const unsigned int col = static_cast<unsigned int>(l_lane);\n"
                if n_mm <= 32
                else f"    for (unsigned int col_base = 0; col_base < {n_mm}u; col_base += 32u) {{\n"
                f"      const unsigned int col = col_base + static_cast<unsigned int>(l_lane);\n"
            )
            col_loop_close = "" if n_mm <= 32 else "    }\n"
            col_guard_open = (
                "" if (n_mm % 32 == 0) else f"      if (col < {n_mm}u) {{\n"
            )
            col_guard_close = "" if (n_mm % 32 == 0) else "      }\n"
            if a_sp_mask is not None and k_nn <= 28:
                # Sparse compile-time-unrolled Path B: skip all provable structural zeros
                # and elide multiplications by provable structural ones.
                b_ld_nn = _mm_load_2d(b_ch_nn, "bk", "col", k_nn, n_mm)
                if b_ld_nn is not None:
                    sp_rows: list[str] = []
                    ok_sp_emit = True
                    for am_i in range(m_mm):
                        nz_terms = [
                            (bk_i, int(a_sp_mask[am_i][bk_i]))
                            for bk_i in range(k_nn)
                            if int(a_sp_mask[am_i][bk_i]) != _SP_ZERO
                        ]
                        stores_am = _mm_stores("col", row_expr=f"{am_i}u")
                        if not nz_terms:
                            sp_rows.append(
                                f"        {{ const float val_s = 0.0f; {' '.join(stores_am)} }}"
                            )
                            continue
                        row_stmts: list[str] = []
                        for t_idx, (bk_i, st_code) in enumerate(nz_terms):
                            if st_code == _SP_ONE:
                                if t_idx == 0:
                                    row_stmts.append(f"float ein_acc = b_col[{bk_i}];")
                                else:
                                    row_stmts.append(f"ein_acc += b_col[{bk_i}];")
                            else:
                                a_ld_c = (
                                    _mm_load_2d(
                                        a_ch_nn, f"{bk_i}u", f"{am_i}u", k_nn, m_mm
                                    )
                                    if a_trans_nn
                                    else _mm_load_2d(
                                        a_ch_nn, f"{am_i}u", f"{bk_i}u", m_mm, k_nn
                                    )
                                )
                                if a_ld_c is None:
                                    ok_sp_emit = False
                                    break
                                if t_idx == 0:
                                    row_stmts.append(
                                        f"float ein_acc = ({a_ld_c}) * b_col[{bk_i}];"
                                    )
                                else:
                                    row_stmts.append(
                                        f"ein_acc = fmaf({a_ld_c}, b_col[{bk_i}], ein_acc);"
                                    )
                        if not ok_sp_emit:
                            break
                        row_stmts.append(f"const float val_s = {scaled_nn};")
                        row_stmts.append(" ".join(stores_am))
                        sp_rows.append("        { " + " ".join(row_stmts) + " }")
                    if ok_sp_emit:
                        return (
                            f"  {{\n"
                            f"{col_loop_open}{col_guard_open}"
                            f"        float b_col[{k_nn}];\n"
                            f"#pragma unroll\n"
                            f"        for (unsigned int bk = 0; bk < {k_nn}u; ++bk) {{ b_col[bk] = {b_ld_nn}; }}\n"
                            + "\n".join(sp_rows)
                            + f"\n{col_guard_close}{col_loop_close}"
                            f"  }}"
                        )
            if k_nn <= 28:
                a_ld_nn = (
                    _mm_load_2d(a_ch_nn, "bk", "am", k_nn, m_mm)
                    if a_trans_nn
                    else _mm_load_2d(a_ch_nn, "am", "bk", m_mm, k_nn)
                )
                b_ld_nn = _mm_load_2d(b_ch_nn, "bk", "col", k_nn, n_mm)
                if a_ld_nn is not None and b_ld_nn is not None:
                    return (
                        f"  {{\n"
                        f"{col_loop_open}{col_guard_open}"
                        f"        float b_col[{k_nn}];\n"
                        f"#pragma unroll\n"
                        f"        for (unsigned int bk = 0; bk < {k_nn}u; ++bk) {{ b_col[bk] = {b_ld_nn}; }}\n"
                        f"        for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"          float ein_acc = 0.0f;\n"
                        f"#pragma unroll\n"
                        f"          for (unsigned int bk = 0; bk < {k_nn}u; ++bk) {{\n"
                        f"            ein_acc = fmaf({a_ld_nn}, b_col[bk], ein_acc);\n"
                        f"          }}\n"
                        f"          const float val_s = {scaled_nn};\n"
                        f"          {' '.join(stores_nn)}\n"
                        f"        }}\n"
                        f"{col_guard_close}{col_loop_close}"
                        f"  }}"
                    )
            else:
                a_ld_nn2 = (
                    _mm_load_2d(a_ch_nn, "(k_base + bk)", "am", k_nn, m_mm)
                    if a_trans_nn
                    else _mm_load_2d(a_ch_nn, "am", "(k_base + bk)", m_mm, k_nn)
                )
                b_ld_nn2 = _mm_load_2d(b_ch_nn, "(k_base + bk)", "col", k_nn, n_mm)
                if a_ld_nn2 is not None and b_ld_nn2 is not None:
                    return (
                        f"  {{\n"
                        f"{col_loop_open}{col_guard_open}"
                        f"        for (unsigned int am_base = 0; am_base < {m_mm}u; am_base += 8u) {{\n"
                        f"          float acc_m[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n"
                        f"          for (unsigned int k_base = 0; k_base < {k_nn}u; k_base += 16u) {{\n"
                        f"            const unsigned int k_lim = (k_base + 16u < {k_nn}u) ? 16u : ({k_nn}u - k_base);\n"
                        f"            float b_col[16];\n"
                        f"            for (unsigned int bk = 0; bk < k_lim; ++bk) {{ b_col[bk] = {b_ld_nn2}; }}\n"
                        f"            for (unsigned int dm = 0; dm < 8u && (am_base + dm) < {m_mm}u; ++dm) {{\n"
                        f"              const unsigned int am = am_base + dm;\n"
                        f"              float s_acc = acc_m[dm];\n"
                        f"              for (unsigned int bk = 0; bk < k_lim; ++bk) {{\n"
                        f"                s_acc = fmaf({a_ld_nn2}, b_col[bk], s_acc);\n"
                        f"              }}\n"
                        f"              acc_m[dm] = s_acc;\n"
                        f"            }}\n"
                        f"          }}\n"
                        f"          for (unsigned int dm = 0; dm < 8u && (am_base + dm) < {m_mm}u; ++dm) {{\n"
                        f"            const unsigned int am = am_base + dm;\n"
                        f"            const float ein_acc = acc_m[dm];\n"
                        f"            const float val_s = {scaled_nn};\n"
                        f"            {' '.join(stores_nn)}\n"
                        f"          }}\n"
                        f"        }}\n"
                        f"{col_guard_close}{col_loop_close}"
                        f"  }}"
                    )
    return None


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
            # Fold dead all-zero linear combinations (e.g. 0*x + 0*y emitted by AD) into scalar 0!
            coeffs = step.node.attrs["coefficients"]
            if all(
                cf == (0, 1) or _is_unif_zero(ch)
                for ch, cf in zip(step.inputs, coeffs, strict=True)
            ):
                uniform_constants[i] = (0, 1)
        elif op_i == "multiply":
            if any(_is_unif_zero(ch) for ch in step.inputs):
                uniform_constants[i] = (0, 1)
        elif op_i == "einsum":
            if step.node.attrs.get("coefficient") == (0, 1) or any(
                _is_unif_zero(ch) for ch in step.inputs
            ):
                uniform_constants[i] = (0, 1)
        elif (
            op_i in ("reduce", "runtime_indexed_scatter_add")
            and step.inputs
            and _is_unif_zero(step.inputs[0])
        ):
            uniform_constants[i] = (0, 1)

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
            and sym_shapes[i][0].sym == "N"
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

    # 1. Detect factorized CSR edge fusion (E->N forward + N->E backward).
    csr_match: FactorizedCsrEdgeMatch | None = None
    if enable_csr_edge_fusion and "N" in sym_ids and "E" in sym_ids:
        cand_csr = match_factorized_csr_edge_regions(plan, sym_shapes)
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
    if enable_csr_edge_fusion and "N" in sym_ids and "E" in sym_ids:
        bss_matches = match_bilinear_spline_scatter_regions(
            plan,
            sym_shapes,
            excluded_steps=csr_absorbed,
            uniform_constants=uniform_constants,
        )
    bss_inline_match: BssInlineEdgeMatch | None = None
    if csr_match is None and len(bss_matches) == 1:
        bss_inline_match = match_bss_inline_edge_csr(
            plan,
            sym_shapes,
            bss_matches[0],
            weight_feeds=weight_feeds or {},
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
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
        and "N" in sym_ids
        and "E" in sym_ids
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
            )
    elif not enable_csr_edge_fusion and "N" in sym_ids and "E" in sym_ids:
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

    # 2. Identify large cuBLAS GEMMs and row-wise (N, W) @ (W,) -> (N,) dot-product
    #    einsums BEFORE node-local region planning so forward/backward vec_ew steps
    #    spanning a row_dot can fuse into ONE single warp-coalesced float4 kernel!
    gemm_steps = frozenset(
        i
        for i in range(len(plan.steps))
        if _is_cublas_gemm_step(
            plan,
            i,
            sym_shapes,
            csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
        )
    )
    broadcast_batched_gemms: dict[int, _BroadcastBatchedGemm] = {}
    run_grouped_gemms: dict[int, _RunGroupedBatchedGemm] = {}
    for i in range(len(plan.steps)):
        if i in gemm_steps:
            continue
        bbg = _match_broadcast_batched_gemm(
            plan,
            i,
            sym_shapes,
            csr_absorbed,
            uniform_constants=uniform_constants,
            node_invariant_widths=node_invariant_widths,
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
        gemm_steps | frozenset(broadcast_batched_gemms) | frozenset(run_grouped_gemms)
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
        if _sym_product(sym_shapes[i]) != SymDim("N", 1):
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
            p0.sym == "N"
            and p1.is_static
            and p0.factor == p1.factor
            and p0.factor >= 32
            and (p0.factor % 4 == 0)
        ):
            x_s, w_s, w_len = in0, in1, int(p0.factor)
            x_pos, w_pos = 0, 1
        elif (
            p1.sym == "N"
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
        n_lbls = [l for l, d in zip(in_lbls[x_pos], x_sh, strict=True) if d.sym == "N"]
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

    # 2b. Fully-fused residual-MLP forward+head+backward pass (separated match -> decision -> emit):
    mlp_match: FusedFp32MlpMatch | None = None
    mlp_decision: FusedMlpSelectionDecision | None = None
    target_sm_major = int(getattr(plan.target, "compute_capability_major", 8))
    target_sm_minor = int(getattr(plan.target, "compute_capability_minor", 0))
    use_fp8_fused_mlp = False
    use_fp32_tc_fused_mlp = False
    fp32_tc_env = (os.environ.get("GQC_FP32_TC_MLP") or "auto").strip().lower()
    max_smem_optin = int(getattr(plan.target, "shared_memory_per_block_optin", 101376))
    if (
        gemm_precision in ("fp32", "fp32_native", "fp16", "fp16_fast", "bf16", "fp8")
        and enable_node_local_fusion
        and "N" in sym_ids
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
    mlp_absorbed = mlp_match.absorbed_steps if mlp_match is not None else frozenset()
    mlp_hbm_keep = mlp_match.hbm_keep_steps if mlp_match is not None else frozenset()
    if mlp_match is not None:
        gemm_steps = gemm_steps - mlp_absorbed
        unbatched_gemm_steps = unbatched_gemm_steps - mlp_absorbed
        for k_rd in list(row_dot_info):
            if k_rd in mlp_absorbed:
                row_dot_info.pop(k_rd, None)

    # 2c. General Tile-IR Cross-GEMM 2-Layer BF16/FP16 Tensor Core fusion:
    #     Matches arbitrary 2-GEMM chains (G1 -> lane-private pointwise DAG -> G2)
    #     on any dynamic leading axis (E or N) and fuses them into a single sm_80+
    #     MMA kernel keeping the intermediate activation tile in shared memory.
    tile_gemm_regions: list[TileCrossGemmRegion] = []
    if (
        gemm_precision in ("bf16", "fp16", "fp16_fast")
        and enable_node_local_fusion
        and target_sm_major >= 8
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
        | set(force_materialize_steps)
        | set(node_invariant_widths)
        | set(row_dot_info)
        | set(all_gemm_steps)
    )
    for _tgr in tile_gemm_regions:
        _virt_sel_protected.add(_tgr.gemm1.in_step)
        _virt_sel_protected.update(_tgr.pointwise.ext_inputs)
    if mlp_match is not None:
        _virt_sel_protected.add(mlp_match.x_step)
        if mlp_match.e_bias_step is not None:
            _virt_sel_protected.add(mlp_match.e_bias_step)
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
    direct_sparse_a_info: dict[
        int, tuple[int, bool, StaticSupport, tuple[int, ...]]
    ] = {}
    support_step_dep_overrides: dict[int, tuple[int, ...]] = {}
    support_backing_sources: frozenset[int] = frozenset()
    support_elided_steps: frozenset[int] = frozenset()
    if enable_node_local_fusion:
        raw_regions: list[_NodeLocalRegion] = []
        base_region_absorbed = (
            csr_absorbed
            | mlp_absorbed
            | tile_gemm_absorbed
            | frozenset(node_invariant_widths)
            | frozenset(row_dot_info)
        )
        # Collect ONLY true live boundary inputs consumed by absorbed fused kernels
        # (avoiding dead internal intermediates inside csr_absorbed / mlp_absorbed).
        absorbed_boundary_ins: set[int] = set()
        if mlp_match is not None:
            absorbed_boundary_ins.add(mlp_match.x_step)
            if mlp_match.e_bias_step is not None:
                absorbed_boundary_ins.add(mlp_match.e_bias_step)
        for _tgr in tile_gemm_regions:
            absorbed_boundary_ins.add(_tgr.gemm1.in_step)
            for _ei in _tgr.pointwise.ext_inputs:
                if _ei not in base_region_absorbed:
                    absorbed_boundary_ins.add(_ei)
        for i_niw in frozenset(node_invariant_widths) | frozenset(row_dot_info):
            if i_niw in csr_absorbed or i_niw in mlp_absorbed:
                continue
            for d in (i_niw, *_collect_virtual_deps(plan, i_niw)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in base_region_absorbed:
                        absorbed_boundary_ins.add(ch)

        # Static-support direct source-backed sparse contractions:
        # For any NodeLocal-eligible 3D float32 NN/TN einsum whose sparse operand A
        # has exact affine StaticSupport backed by compact materialized source(s),
        # bypass the dense sparse-assembly chain (concat/gather/scatter_add/transpose)
        # and dead-code-elide any assembly steps that become unreferenced.
        def _unwrap_b_candidate(
            ch_raw: int, reg_sym_c: str, expected_elems: int
        ) -> int | None:
            cur = ch_raw
            while plan.steps[cur].virtual:
                nd_c = plan.steps[cur].node
                if (
                    nd_c.op in ("reshape", "stop_gradient")
                    and len(plan.steps[cur].inputs) == 1
                ):
                    cur = plan.steps[cur].inputs[0]
                else:
                    return None
            sh_c = sym_shapes[cur]
            if (
                sh_c
                and sh_c[0].sym == reg_sym_c
                and sh_c[0].factor == 1
                and all(d.is_static for d in sh_c[1:])
                and math.prod(int(d.factor) for d in sh_c[1:]) == expected_elems
                and plan.steps[cur].node.spec.dtype == "float32"
                and cur not in base_region_absorbed
            ):
                return cur
            return None

        bypassed_a_roots: set[int] = set()
        backing_src_set: set[int] = set()
        for s_ds, st_ds in enumerate(plan.steps):
            if (
                st_ds.virtual
                or s_ds in base_region_absorbed
                or s_ds in all_gemm_steps
                or st_ds.node.op != "einsum"
                or len(st_ds.inputs) != 2
                or st_ds.node.spec.dtype != "float32"
                or _accumulation_dtype(plan, s_ds) != "float32"
            ):
                continue
            sh_ds = sym_shapes[s_ds]
            if not (
                len(sh_ds) == 3
                and sh_ds[0].sym is not None
                and sh_ds[0].factor == 1
                and sh_ds[1].is_static
                and sh_ds[2].is_static
            ):
                continue
            reg_sym_ds = sh_ds[0].sym
            if not _is_node_local_step(
                plan,
                s_ds,
                sym_shapes,
                uniform_constants,
                base_region_absorbed,
                all_gemm_steps,
                reg_sym_ds,
            ):
                continue
            m_ds, n_ds = int(sh_ds[1].factor), int(sh_ds[2].factor)
            if not (4 <= m_ds <= 16 and 16 <= n_ds and m_ds * n_ds >= 64):
                continue
            a_ds = st_ds.node.attrs
            out_lbls_ds = tuple(a_ds["output"])
            if len(out_lbls_ds) != 3:
                continue
            m_lbl_ds, n_lbl_ds = out_lbls_ds[1], out_lbls_ds[2]
            in0_ds, in1_ds = st_ds.inputs
            l0_ds, l1_ds = tuple(a_ds["labels"][0]), tuple(a_ds["labels"][1])
            sh0_ds, sh1_ds = sym_shapes[in0_ds], sym_shapes[in1_ds]
            if not (
                len(l0_ds) == 3
                and len(l1_ds) == 3
                and l0_ds[0] == out_lbls_ds[0]
                and l1_ds[0] == out_lbls_ds[0]
                and sh0_ds[0].sym == reg_sym_ds
                and sh0_ds[0].factor == 1
                and sh1_ds[0].sym == reg_sym_ds
                and sh1_ds[0].factor == 1
                and sh0_ds[1].is_static
                and sh0_ds[2].is_static
                and sh1_ds[1].is_static
                and sh1_ds[2].is_static
            ):
                continue
            a_pos_ds: int | None = None
            a_raw_ds = -1
            b_raw_ds = -1
            a_trans_ds = False
            k_ds = 0
            if l1_ds[2] == n_lbl_ds and l1_ds[1] not in out_lbls_ds:
                k_lbl_ds = l1_ds[1]
                if l0_ds[1] == m_lbl_ds and l0_ds[2] == k_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        0,
                        in0_ds,
                        in1_ds,
                        False,
                        int(sh1_ds[1].factor),
                    )
                elif l0_ds[1] == k_lbl_ds and l0_ds[2] == m_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        0,
                        in0_ds,
                        in1_ds,
                        True,
                        int(sh1_ds[1].factor),
                    )
            elif l0_ds[2] == n_lbl_ds and l0_ds[1] not in out_lbls_ds:
                k_lbl_ds = l0_ds[1]
                if l1_ds[1] == m_lbl_ds and l1_ds[2] == k_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        1,
                        in1_ds,
                        in0_ds,
                        False,
                        int(sh0_ds[1].factor),
                    )
                elif l1_ds[1] == k_lbl_ds and l1_ds[2] == m_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        1,
                        in1_ds,
                        in0_ds,
                        True,
                        int(sh0_ds[1].factor),
                    )
            if a_pos_ds is None or not (4 <= k_ds <= 28):
                continue
            if _unwrap_b_candidate(b_raw_ds, reg_sym_ds, k_ds * n_ds) is None:
                continue
            sup_ds = static_support_map.get(a_raw_ds)
            if sup_ds is None:
                continue
            if not (
                (
                    sup_ds.sym is None
                    or (sup_ds.sym == reg_sym_ds and sup_ds.sym_ax == 0)
                )
                and len(sup_ds.entries) == m_ds * k_ds
            ):
                continue
            if not all(e is not None and len(e.terms) <= 2 for e in sup_ds.entries):
                continue
            nnz_ds = sum(1 for e in sup_ds.entries if e is not None and not e.is_zero)
            srcs_ds = tuple(sorted(sup_ds.source_ids()))
            if len(srcs_ds) > 4:
                continue
            if a_raw_ds in srcs_ds:
                continue
            srcs_ok = True
            total_src_w = 0
            for src_id in srcs_ds:
                st_src = plan.steps[src_id]
                if (
                    st_src.virtual
                    or st_src.node.spec.dtype != "float32"
                    or (
                        src_id in base_region_absorbed
                        and src_id not in tile_gemm_hbm_keep
                    )
                ):
                    srcs_ok = False
                    break
                if src_id in uniform_constants or src_id in static_offsets:
                    total_src_w += int(_sym_product(sym_shapes[src_id]).factor)
                elif (
                    is_dynamic_step[src_id]
                    and _leading_sym_axis(sym_shapes[src_id], reg_sym_ds) is not None
                ):
                    total_src_w += int(_sym_product(sym_shapes[src_id]).factor)
                else:
                    srcs_ok = False
                    break
            if not srcs_ok:
                continue
            if not (nnz_ds <= int(0.75 * m_ds * k_ds) or total_src_w < m_ds * k_ds):
                continue
            direct_sparse_a_info[s_ds] = (a_pos_ds, a_trans_ds, sup_ds, srcs_ds)
            support_step_dep_overrides[s_ds] = (b_raw_ds, *srcs_ds)
            bypassed_a_roots.add(a_raw_ds)
            backing_src_set.update(srcs_ds)

        if direct_sparse_a_info:
            support_backing_sources = frozenset(backing_src_set)
            # Collect candidate assembly steps reachable backward from bypassed
            # sparse A operands (stopping at backing sources / inputs / constants).
            bypassed_anc: set[int] = set()
            anc_stk = list(bypassed_a_roots)
            while anc_stk:
                cur_a = anc_stk.pop()
                if (
                    cur_a in bypassed_anc
                    or cur_a in backing_src_set
                    or cur_a in base_region_absorbed
                    or plan.steps[cur_a].node.op in ("input", "constant")
                ):
                    continue
                bypassed_anc.add(cur_a)
                for ch_a in plan.steps[cur_a].inputs:
                    if ch_a not in bypassed_anc:
                        anc_stk.append(ch_a)
            raw_cons_ds: dict[int, set[int]] = {
                idx_d: set() for idx_d in range(len(plan.steps))
            }
            for idx_d, st_d in enumerate(plan.steps):
                if (
                    (st_d.virtual and idx_d not in csr_hbm_keep)
                    or idx_d in csr_absorbed
                    or idx_d in mlp_absorbed
                    or idx_d in uniform_constants
                ):
                    continue
                if idx_d in support_step_dep_overrides:
                    for ch_d in support_step_dep_overrides[idx_d]:
                        if not plan.steps[ch_d].virtual:
                            raw_cons_ds[ch_d].add(idx_d)
                        else:
                            for dv_d in (ch_d, *_collect_virtual_deps(plan, ch_d)):
                                for ch_dv in plan.steps[dv_d].inputs:
                                    if not plan.steps[ch_dv].virtual:
                                        raw_cons_ds[ch_dv].add(idx_d)
                else:
                    for dv_d in (idx_d, *_collect_virtual_deps(plan, idx_d)):
                        for ch_d in plan.steps[dv_d].inputs:
                            if not plan.steps[ch_d].virtual:
                                raw_cons_ds[ch_d].add(idx_d)
            protected_ds = (
                set(output_step_set)
                | set(csr_hbm_keep)
                | set(mlp_hbm_keep)
                | set(force_materialize_steps)
                | set(all_gemm_steps)
                | set(base_region_absorbed)
                | set(absorbed_boundary_ins)
                | backing_src_set
            )
            elided_ds: set[int] = set()
            for u_a in sorted(bypassed_anc, reverse=True):
                if u_a in protected_ds or plan.steps[u_a].virtual:
                    continue
                if raw_cons_ds[u_a].issubset(elided_ds):
                    elided_ds.add(u_a)
            support_elided_steps = frozenset(elided_ds)

        region_absorbed = base_region_absorbed | support_elided_steps
        region_barriers = set(csr_barriers) | set(row_dot_info)
        if mlp_match is not None:
            region_barriers.add(mlp_match.anchor_step)
        for _tgr in tile_gemm_regions:
            region_barriers.add(_tgr.anchor_step)
        inline_mma_budget = InlineMmaBudget.from_target(plan.target)
        inline_mma_candidates: dict[int, InlineMmaGemmSpec] = {}
        if (
            gemm_precision in ("bf16", "fp16", "fp16_fast")
            and enable_node_local_fusion
            and inline_mma_budget.supported
        ):
            inline_mma_candidates = match_inline_mma_gemms(
                plan,
                sym_shapes,
                is_dynamic_step,
                unbatched_gemm_steps,
                budget=inline_mma_budget,
                excluded_steps=(
                    region_absorbed
                    | frozenset(region_barriers)
                    | frozenset(broadcast_batched_gemms)
                    | frozenset(run_grouped_gemms)
                    | frozenset(node_invariant_widths)
                ),
                static_offsets=static_offsets,
                mutable_static_steps=mutable_static_steps,
                sym_order=sym_order,
                index_target_symbols=index_target_symbols,
            )
        nl_dep_overrides: dict[int, tuple[int, ...]] = dict(support_step_dep_overrides)
        nl_no_inline: set[int] = set(support_backing_sources)
        for _g_im, _sp_im in inline_mma_candidates.items():
            nl_dep_overrides[_g_im] = (_sp_im.a_base_step,)
            nl_no_inline.add(_g_im)
            nl_no_inline.add(_sp_im.a_base_step)
        _inline_mma_max_smf = (
            inline_mma_budget.max_smem_floats_for(
                inline_mma_budget.max_r, inline_mma_budget.max_n
            )
            if inline_mma_candidates
            else 0
        )
        _inline_mma_single_smf = (
            inline_mma_budget.max_smem_floats_for(
                inline_mma_budget.max_r,
                inline_mma_budget.max_n,
                single_gemm=True,
            )
            if inline_mma_candidates
            else 0
        )
        for axis_sym in sym_order:
            axis_mma_steps = frozenset(
                g for g, sp in inline_mma_candidates.items() if sp.sym_name == axis_sym
            )
            raw_regions.extend(
                _plan_node_local_regions(
                    plan,
                    sym_shapes,
                    uniform_constants,
                    region_absorbed,
                    all_gemm_steps,
                    axis_sym,
                    barriers=frozenset(region_barriers),
                    force_materialize=frozenset(csr_hbm_keep),
                    absorbed_boundary_inputs=frozenset(absorbed_boundary_ins),
                    step_dep_overrides=nl_dep_overrides or None,
                    no_inline_steps=frozenset(nl_no_inline),
                    inline_mma_steps=axis_mma_steps,
                    inline_mma_max_smem_floats=_inline_mma_max_smf,
                    inline_mma_single_max_smem_floats=_inline_mma_single_smf,
                )
            )
        # Barrier-aware NodeLocal output partitioning:
        # When a multi-output NodeLocal region produces both tiny early outputs
        # (<=16 floats) feeding an immediate cross-symbol reduction barrier
        # (e.g. scatter_add / indexed_max / segment_sum) AND wide late outputs
        # (>=64 floats) consumed strictly AFTER that reduction barrier, fusing
        # both into one kernel hoists the wide outputs across the barrier and
        # forces them out of post-barrier L2 chunking into full-size HBM buffers.
        # Split such regions cleanly into an early pre-barrier slice and a late
        # slice so ALAP phase scheduling sinks the wide outputs into L2 chunks.
        _CROSS_RED_BARRIER_OPS = frozenset(
            (
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
                "runtime_segment_sum",
                "runtime_cartesian_scatter_add",
            )
        )
        _split_raw_cons: dict[int, set[int]] = {
            idx_c: set() for idx_c in range(len(plan.steps))
        }
        _cross_red_steps: list[int] = []
        for idx_c, st_c in enumerate(plan.steps):
            if (
                (st_c.virtual and idx_c not in csr_hbm_keep)
                or idx_c in region_absorbed
                or idx_c in uniform_constants
            ):
                continue
            if st_c.node.op in _CROSS_RED_BARRIER_OPS:
                _cross_red_steps.append(idx_c)
            if idx_c in support_step_dep_overrides:
                for ch_c in support_step_dep_overrides[idx_c]:
                    if not plan.steps[ch_c].virtual:
                        _split_raw_cons[ch_c].add(idx_c)
                    else:
                        for dv_c in (ch_c, *_collect_virtual_deps(plan, ch_c)):
                            for ch_vc in plan.steps[dv_c].inputs:
                                if not plan.steps[ch_vc].virtual:
                                    _split_raw_cons[ch_vc].add(idx_c)
            else:
                for dv_c in (idx_c, *_collect_virtual_deps(plan, idx_c)):
                    for ch_vc in plan.steps[dv_c].inputs:
                        if not plan.steps[ch_vc].virtual:
                            _split_raw_cons[ch_vc].add(idx_c)
        for _tgr_s in tile_gemm_regions:
            _split_raw_cons[_tgr_s.gemm1.in_step].add(_tgr_s.anchor_step)
            for _ei_s in _tgr_s.pointwise.ext_inputs:
                _split_raw_cons[_ei_s].add(_tgr_s.anchor_step)
        for _out_s in output_step_set:
            _split_raw_cons[_out_s].add(len(plan.steps))

        if _cross_red_steps:
            _partitioned_regions: list[_NodeLocalRegion] = []
            for r in raw_regions:
                if (
                    r.is_vec_ew
                    or len(r.external_outputs) < 2
                    or len(r.steps) < 3
                    or any(s in inline_mma_candidates for s in r.steps)
                ):
                    _partitioned_regions.append(r)
                    continue
                r_set = set(r.steps)
                out_min_c: dict[int, int] = {}
                for o_s in r.external_outputs:
                    ext_cs = [c for c in _split_raw_cons[o_s] if c not in r_set]
                    out_min_c[o_s] = min(ext_cs) if ext_cs else len(plan.steps)
                lo_c = min(out_min_c.values())
                hi_c = max(out_min_c.values())
                # Find the earliest cross-symbol reduction barrier strictly separating
                # tiny early outputs from wide late outputs.
                chosen_barrier: int | None = None
                for b_s in _cross_red_steps:
                    if b_s <= r.steps[-1]:
                        continue
                    if b_s >= hi_c:
                        break
                    if b_s < lo_c:
                        continue
                    o_early = {o for o, mc in out_min_c.items() if mc <= b_s}
                    o_late = {o for o, mc in out_min_c.items() if mc > b_s}
                    if not o_early or not o_late:
                        continue
                    # Require at least one early output to directly feed this barrier.
                    if not any(b_s in _split_raw_cons[o] for o in o_early):
                        continue
                    w_early = sum(
                        int(_sym_product(sym_shapes[o]).factor) for o in o_early
                    )
                    w_late = sum(
                        int(_sym_product(sym_shapes[o]).factor) for o in o_late
                    )
                    if w_early <= 16 and w_late >= 64:
                        chosen_barrier = b_s
                        break
                if chosen_barrier is None:
                    _partitioned_regions.append(r)
                    continue
                o_early = {o for o, mc in out_min_c.items() if mc <= chosen_barrier}
                o_late = {o for o, mc in out_min_c.items() if mc > chosen_barrier}
                # Compute internal backward closure of O_early within r_set.
                s_early_set: set[int] = set(o_early)
                stk_e = list(o_early)
                while stk_e:
                    cur_e = stk_e.pop()
                    deps_e = (
                        support_step_dep_overrides[cur_e]
                        if cur_e in support_step_dep_overrides
                        else (
                            ch_e
                            for dv_e in (cur_e, *_collect_virtual_deps(plan, cur_e))
                            for ch_e in plan.steps[dv_e].inputs
                            if not plan.steps[ch_e].virtual
                        )
                    )
                    for ch_e in deps_e:
                        if ch_e in r_set and ch_e not in s_early_set:
                            s_early_set.add(ch_e)
                            stk_e.append(ch_e)
                s_late_steps = [s for s in r.steps if s not in s_early_set]
                if not s_late_steps:
                    _partitioned_regions.append(r)
                    continue
                # Any step in S_early consumed by S_late becomes a small external output
                # of S_early; abort split if that interface is wide (> 16 floats).
                s_shared: set[int] = set()
                for s_l in s_late_steps:
                    deps_l = (
                        support_step_dep_overrides[s_l]
                        if s_l in support_step_dep_overrides
                        else (
                            ch_l
                            for dv_l in (s_l, *_collect_virtual_deps(plan, s_l))
                            for ch_l in plan.steps[dv_l].inputs
                            if not plan.steps[ch_l].virtual
                        )
                    )
                    for ch_l in deps_l:
                        if ch_l in s_early_set:
                            s_shared.add(ch_l)
                w_shared = sum(
                    int(_sym_product(sym_shapes[s]).factor) for s in s_shared
                )
                if w_shared > 16:
                    _partitioned_regions.append(r)
                    continue
                s_early_steps = [s for s in r.steps if s in s_early_set]
                s_late_set = set(s_late_steps)

                # Causal invariant: each NodeLocal region launches at its first step
                # `sub[0]` in topological plan order. Reject the split if either
                # sub-region depends on any non-virtual step produced at or after
                # its own launch step `sub[0]` outside itself (which would read an
                # uninitialized slot before its producer runs).
                def _causal_sub_ok(sub_steps: list[int], sub_set: set[int]) -> bool:
                    if not sub_steps:
                        return True
                    sub_start = sub_steps[0]
                    for s_k in sub_steps:
                        deps_k = (
                            support_step_dep_overrides[s_k]
                            if s_k in support_step_dep_overrides
                            else (
                                ch_k
                                for dv_k in (s_k, *_collect_virtual_deps(plan, s_k))
                                for ch_k in plan.steps[dv_k].inputs
                                if not plan.steps[ch_k].virtual
                            )
                        )
                        for ch_k in deps_k:
                            if ch_k in sub_set:
                                continue
                            if (
                                ch_k not in uniform_constants
                                and plan.steps[ch_k].node.op
                                not in ("input", "constant")
                                and ch_k >= sub_start
                            ):
                                return False
                    return True

                if not (
                    _causal_sub_ok(s_early_steps, s_early_set)
                    and _causal_sub_ok(s_late_steps, s_late_set)
                ):
                    _partitioned_regions.append(r)
                    continue
                # Preserve every original external output belonging to each partition
                # (including any o_late step pulled into s_early_set by shared deps),
                # and only commit the split when wide outputs (>=64 floats) actually
                # migrate into the post-barrier late partition.
                ext_early = frozenset((r.external_outputs & s_early_set) | s_shared)
                ext_late = frozenset(r.external_outputs & s_late_set)
                w_late_eff = sum(
                    int(_sym_product(sym_shapes[o]).factor) for o in ext_late
                )
                if not ext_late or w_late_eff < 64:
                    _partitioned_regions.append(r)
                    continue
                # Keep each sub-group as a repacked NodeLocal region if it has >=2 steps
                # (1-step scalar early groups fall back naturally to lightweight step_gen).
                for sub_steps, sub_ext in (
                    (s_early_steps, ext_early),
                    (s_late_steps, ext_late),
                ):
                    if len(sub_steps) < 2:
                        continue
                    sub_offs, sub_smf, sub_al, sub_inl = _pack_smem_intervals(
                        sub_steps,
                        plan,
                        sym_shapes,
                        sub_ext,
                        step_dep_overrides=nl_dep_overrides or None,
                        no_inline_steps=frozenset(nl_no_inline),
                    )
                    _partitioned_regions.append(
                        _NodeLocalRegion(
                            region_id=0,
                            steps=tuple(sub_steps),
                            external_outputs=sub_ext,
                            smem_offsets=sub_offs,
                            smem_floats=sub_smf,
                            is_vec_ew=False,
                            vec_width=0,
                            sym_name=r.sym_name,
                            smem_aliases=sub_al,
                            smem_inlines=sub_inl,
                        )
                    )
            raw_regions = _partitioned_regions

        # Sort by first step and assign contiguous region_ids across all symbols.
        raw_regions.sort(key=lambda r: r.steps[0])
        node_regions = [
            _NodeLocalRegion(
                region_id=idx_r,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
            )
            for idx_r, r in enumerate(raw_regions)
        ]

    inline_mma_absorbed: dict[int, InlineMmaGemmSpec] = (
        {
            s: inline_mma_candidates[s]
            for r in node_regions
            for s in r.steps
            if s in inline_mma_candidates
        }
        if enable_node_local_fusion
        else {}
    )
    if inline_mma_absorbed:
        _mma_abs_set = frozenset(inline_mma_absorbed)
        gemm_steps = gemm_steps - _mma_abs_set
        unbatched_gemm_steps = unbatched_gemm_steps - _mma_abs_set
    # Restrict inline-MMA dependency/no-inline overrides strictly to absorbed
    # GEMMs so unabsorbed candidates never suppress inlining in non-MMA regions.
    if enable_node_local_fusion:
        nl_dep_overrides = dict(support_step_dep_overrides)
        nl_no_inline = set(support_backing_sources)
        for _g_im, _sp_im in inline_mma_absorbed.items():
            nl_dep_overrides[_g_im] = (_sp_im.a_base_step,)
            nl_no_inline.add(_g_im)
            nl_no_inline.add(_sp_im.a_base_step)

    def _eff_nonvirt_deps(step_i: int) -> tuple[int, ...]:
        if step_i in inline_mma_absorbed:
            return (inline_mma_absorbed[step_i].a_base_step,)
        if step_i in support_step_dep_overrides:
            out_d: list[int] = []
            for ch in support_step_dep_overrides[step_i]:
                if not plan.steps[ch].virtual:
                    out_d.append(ch)
                else:
                    for dv in (ch, *_collect_virtual_deps(plan, ch)):
                        for ch_v in plan.steps[dv].inputs:
                            if not plan.steps[ch_v].virtual:
                                out_d.append(ch_v)
            return tuple(out_d)
        return tuple(
            ch
            for d in (step_i, *_collect_virtual_deps(plan, step_i))
            for ch in plan.steps[d].inputs
            if not plan.steps[ch].virtual
        )

    # 3b. Generic cheap-elementwise rematerialization across vec_ew regions:
    #     If a vec_ew region writes an activation intermediate (e.g. exp(-z), sigmoid(z))
    #     solely consumed by later vec_ew region(s) of the same width that ALREADY read
    #     all of its external dynamic inputs, recompute it in registers inside the
    #     consumer and eliminate the intermediate's HBM write/read/slot entirely!
    all_consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if (
            (st.virtual and i not in csr_hbm_keep)
            or i in csr_absorbed
            or i in mlp_absorbed
            or i in tile_gemm_absorbed
            or i in support_elided_steps
            or i in uniform_constants
        ):
            continue
        for ch in _eff_nonvirt_deps(i):
            all_consumers[ch].add(i)
    if mlp_match is not None:
        all_consumers[mlp_match.x_step].add(mlp_match.anchor_step)
        if mlp_match.e_bias_step is not None:
            all_consumers[mlp_match.e_bias_step].add(mlp_match.anchor_step)
    for _tgr in tile_gemm_regions:
        all_consumers[_tgr.gemm1.in_step].add(_tgr.anchor_step)
        all_consumers[_tgr.gemm1.weight_step].add(_tgr.anchor_step)
        all_consumers[_tgr.gemm2.weight_step].add(_tgr.anchor_step)
        for _ei in _tgr.pointwise.ext_inputs:
            all_consumers[_ei].add(_tgr.anchor_step)
    for out_s in output_step_set:
        all_consumers[out_s].add(-1)
    for k_s in csr_hbm_keep:
        all_consumers[k_s].add(-2)

    # 3a-merge. Dependency-safe hoist-merge of pure vec_ew regions on the same
    #           (sym_name, vec_width) separated by unrelated steps on other branches
    #           (e.g. z = X@W + b and SiLU(z) split by an interleaved reduction/gather).
    #           Hoisting reg_c into reg_p is sound whenever every non-virtual input of
    #           reg_c outside (reg_p | reg_c) is already produced before reg_p.steps[0].
    if node_regions:
        merged_regs: list[_NodeLocalRegion] = list(node_regions)
        changed = True
        while changed:
            changed = False
            s2idx = {s: idx for idx, r in enumerate(merged_regs) for s in r.steps}
            for p_idx in range(len(merged_regs)):
                reg_p = merged_regs[p_idx]
                if not reg_p.is_vec_ew:
                    continue
                p_set = set(reg_p.steps)
                p_first = reg_p.steps[0]
                cand_c_indices: set[int] = set()
                for s_out in reg_p.external_outputs:
                    for c_step in all_consumers[s_out]:
                        c_idx = s2idx.get(c_step)
                        if c_idx is not None and c_idx > p_idx:
                            cand_c_indices.add(c_idx)
                for c_idx in sorted(cand_c_indices):
                    reg_c = merged_regs[c_idx]
                    if (
                        not reg_c.is_vec_ew
                        or reg_c.sym_name != reg_p.sym_name
                        or reg_c.vec_width != reg_p.vec_width
                    ):
                        continue
                    c_first = reg_c.steps[0]
                    if (c_first - p_first) > 250:
                        continue
                    c_set = set(reg_c.steps)
                    union_set = p_set | c_set
                    hoist_ok = True
                    for sc in reg_c.steps:
                        for d in (sc, *_collect_virtual_deps(plan, sc)):
                            for ch in plan.steps[d].inputs:
                                if plan.steps[ch].virtual or ch in union_set:
                                    continue
                                if (
                                    is_dynamic_step[ch] or ch in mutable_static_steps
                                ) and ch >= p_first:
                                    hoist_ok = False
                                    break
                            if not hoist_ok:
                                break
                        if not hoist_ok:
                            break
                    if not hoist_ok:
                        continue
                    new_steps = tuple(sorted(union_set))
                    new_ext = frozenset(
                        s
                        for s in new_steps
                        if s in output_step_set
                        or s in csr_hbm_keep
                        or s in force_materialize_steps
                        or any(u not in union_set for u in all_consumers[s])
                    )
                    merged_regs[p_idx] = _NodeLocalRegion(
                        region_id=reg_p.region_id,
                        steps=new_steps,
                        external_outputs=new_ext,
                        smem_offsets={},
                        smem_floats=0,
                        is_vec_ew=True,
                        vec_width=reg_p.vec_width,
                        sym_name=reg_p.sym_name,
                    )
                    merged_regs.pop(c_idx)
                    changed = True
                    break
                if changed:
                    break
        node_regions = [
            _NodeLocalRegion(
                region_id=new_id,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
            )
            for new_id, r in enumerate(merged_regs)
        ]
        step_to_region = {s: r for r in node_regions for s in r.steps}

    if node_regions:
        tmp_s2r = {s: reg for reg in node_regions for s in reg.steps}
        reg_ext_dyn_in: dict[int, set[int]] = {}
        for reg in node_regions:
            rset = set(reg.steps)
            ins: set[int] = set()
            for s in reg.steps:
                for ch in _eff_nonvirt_deps(s):
                    if is_dynamic_step[ch] and ch not in rset:
                        ins.add(ch)
            reg_ext_dyn_in[reg.region_id] = ins

        remat_ops = frozenset(
            (
                "add",
                "multiply",
                "divide",
                "exp",
                "expm1",
                "tanh",
                "sqrt",
                "sin",
                "cos",
                "log1p",
                "where",
                "broadcast",
                "reshape",
                "cast",
                "scaled_bilinear",
                "stop_gradient",
                "logical_and",
                "logical_or",
                "logical_not",
                "equal",
                "not_equal",
                "less",
                "less_equal",
                "greater",
                "greater_equal",
                "slice",
                "transpose",
                "runtime_indexed_select",
            )
        )
        remat_drop_by_prod: dict[int, set[int]] = {}
        remat_pinned_by_prod: dict[int, set[int]] = {}
        remat_add_by_cons: dict[int, set[int]] = {}
        remat_new_ext_by_cons: dict[int, set[int]] = {}
        all_dropped_3bi: set[int] = set()
        reg_by_id_3bi = {reg.region_id: reg for reg in node_regions}
        for reg_p in node_regions:
            if not reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in csr_absorbed
                    or s in remat_pinned_by_prod.get(reg_p.region_id, set())
                ):
                    continue
                cons = all_consumers[s] - p_set
                if not cons:
                    continue
                cons_regs: set[int] = set()
                ok = True
                for c in cons:
                    rc = tmp_s2r.get(c)
                    if (
                        rc is None
                        or rc.region_id <= reg_p.region_id
                        or rc.sym_name != reg_p.sym_name
                        or (rc.is_vec_ew and rc.vec_width != reg_p.vec_width)
                    ):
                        ok = False
                        break
                    cons_regs.add(rc.region_id)
                if not ok:
                    continue
                # Collect intra-region closure of `s` and verify every op is cheap and
                # rematerializing strictly reduces net HBM traffic across producer+consumers.
                closure: set[int] = set()
                ext_dyn: set[int] = set()
                pinned_here: set[int] = set()
                dropped_here = remat_drop_by_prod.get(reg_p.region_id, set())
                stack = [s]
                while stack:
                    cur = stack.pop()
                    if cur in closure:
                        continue
                    closure.add(cur)
                    if len(closure) > 12:
                        ok = False
                        break
                    for d in (cur, *_collect_virtual_deps(plan, cur)):
                        if plan.steps[d].node.op not in remat_ops:
                            ok = False
                            break
                        for ch in plan.steps[d].inputs:
                            if plan.steps[ch].virtual:
                                continue
                            if ch in p_set:
                                if (
                                    ch in reg_p.external_outputs
                                    and ch not in dropped_here
                                    and all(
                                        ch in reg_ext_dyn_in[rc_id]
                                        for rc_id in cons_regs
                                    )
                                ):
                                    ext_dyn.add(ch)
                                    pinned_here.add(ch)
                                else:
                                    stack.append(ch)
                            elif is_dynamic_step[ch]:
                                if ch in all_dropped_3bi:
                                    ok = False
                                    break
                                ext_dyn.add(ch)
                    if not ok:
                        break
                if not ok or not closure:
                    continue
                # Ensure any SMEM consumer stays within static SMEM occupancy budget.
                for rc_id in cons_regs:
                    rc_obj = reg_by_id_3bi[rc_id]
                    if not rc_obj.is_vec_ew:
                        cand_rem = sorted(
                            set(rc_obj.remat_steps)
                            | remat_add_by_cons.get(rc_id, set())
                            | closure
                        )
                        _, cand_smem_f, _, _ = _pack_smem_intervals(
                            (*cand_rem, *rc_obj.steps),
                            plan,
                            sym_shapes,
                            rc_obj.external_outputs,
                            step_dep_overrides=nl_dep_overrides or None,
                            no_inline_steps=frozenset(nl_no_inline),
                        )
                        _nl_smem_blk_3bi = min(
                            48128,
                            int(getattr(plan.target, "shared_memory_per_block", 49152)),
                        )
                        _nl_smem_sm_3bi = int(
                            getattr(plan.target, "shared_memory_per_sm", 102400)
                        )
                        _nl_max_blk_3bi = max(
                            1, int(getattr(plan.target, "maximum_blocks_per_sm", 16))
                        )
                        _nl_remat_smf = (
                            min(
                                _nl_smem_blk_3bi,
                                _nl_smem_sm_3bi // min(4, _nl_max_blk_3bi),
                            )
                            // 32
                        )
                        _n_mma_rc = sum(
                            1 for _x in rc_obj.steps if _x in inline_mma_absorbed
                        )
                        _rc_sm_lim = (
                            (
                                _inline_mma_single_smf
                                if (_n_mma_rc == 1 and _inline_mma_single_smf > 0)
                                else _inline_mma_max_smf
                            )
                            if (_inline_mma_max_smf > 0 and _n_mma_rc > 0)
                            else _nl_remat_smf
                        )
                        if cand_smem_f > _rc_sm_lim or any(
                            _x in inline_mma_absorbed for _x in closure
                        ):
                            ok = False
                            break
                if not ok:
                    continue
                w_s = int(_sym_product(sym_shapes[s]).factor)
                saved_fl = w_s * (1 + len(cons_regs))

                # If an external dynamic input `ch` is only accessed through `slice`
                # views inside `closure` (e.g. half-channel gated activations), threads
                # only fetch the sliced sub-range from HBM rather than the full width.
                def _eff_read_floats(ch_i: int) -> int:
                    full_w = int(_sym_product(sym_shapes[ch_i]).factor)
                    if _sym_product(sym_shapes[ch_i]).sym != reg_p.sym_name:
                        return max(1, full_w // 16)
                    only_sliced = True
                    sliced_w = 0
                    for cur_cl in closure:
                        for d_cl in (cur_cl, *_collect_virtual_deps(plan, cur_cl)):
                            st_cl = plan.steps[d_cl]
                            if ch_i in st_cl.inputs:
                                if st_cl.node.op == "slice":
                                    sliced_w = max(
                                        sliced_w,
                                        int(_sym_product(sym_shapes[d_cl]).factor),
                                    )
                                else:
                                    only_sliced = False
                                    break
                        if not only_sliced:
                            break
                    if only_sliced and 0 < sliced_w < full_w:
                        return sliced_w
                    return full_w

                added_fl = sum(
                    _eff_read_floats(ch)
                    for rc_id in cons_regs
                    for ch in (ext_dyn - reg_ext_dyn_in[rc_id])
                )
                if saved_fl > added_fl:
                    remat_drop_by_prod.setdefault(reg_p.region_id, set()).add(s)
                    all_dropped_3bi.add(s)
                    if pinned_here:
                        remat_pinned_by_prod.setdefault(reg_p.region_id, set()).update(
                            pinned_here
                        )
                    for rc_id in cons_regs:
                        remat_add_by_cons.setdefault(rc_id, set()).update(closure)
                        remat_new_ext_by_cons.setdefault(rc_id, set()).update(ext_dyn)
                        reg_ext_dyn_in[rc_id].update(ext_dyn)

        if remat_drop_by_prod:
            new_regions: list[_NodeLocalRegion] = []
            for reg in node_regions:
                dropped = remat_drop_by_prod.get(reg.region_id, set())
                added = tuple(
                    sorted(
                        set(reg.remat_steps)
                        | remat_add_by_cons.get(reg.region_id, set())
                    )
                )
                for ch in remat_new_ext_by_cons.get(reg.region_id, set()):
                    all_consumers[ch].add(reg.steps[0])
                if dropped or (added != reg.remat_steps):
                    new_ext = reg.external_outputs - dropped
                    if reg.is_vec_ew:
                        sm_offs, sm_f, sm_al, sm_in = (
                            reg.smem_offsets,
                            reg.smem_floats,
                            reg.smem_aliases,
                            reg.smem_inlines,
                        )
                    else:
                        sm_offs, sm_f, sm_al, sm_in = _pack_smem_intervals(
                            (*added, *reg.steps),
                            plan,
                            sym_shapes,
                            new_ext,
                            step_dep_overrides=nl_dep_overrides or None,
                            no_inline_steps=frozenset(nl_no_inline),
                        )
                    new_regions.append(
                        _NodeLocalRegion(
                            region_id=reg.region_id,
                            steps=reg.steps,
                            external_outputs=new_ext,
                            smem_offsets=sm_offs,
                            smem_floats=sm_f,
                            is_vec_ew=reg.is_vec_ew,
                            vec_width=reg.vec_width,
                            sym_name=reg.sym_name,
                            remat_steps=added,
                            smem_aliases=sm_al,
                            smem_inlines=sm_in,
                        )
                    )
                else:
                    new_regions.append(reg)
            node_regions = new_regions

        # 3b-ii. Generic Cross-Region SMEM NodeLocal Rematerialization:
        #        When an earlier SMEM NodeLocal region `reg_p` (e.g. descriptor/moment
        #        forward or E-axis spherical harmonics) writes intermediates solely
        #        consumed by downstream NodeLocal regions (SMEM or pure vec_ew), and
        #        recomputing their intra-`reg_p` closure at the start of each consumer
        #        reduces net HBM traffic within static SMEM / vec_ew constraints, drop
        #        those intermediates from `reg_p.external_outputs` (zero HBM write/read).
        smem_s2r = {s: reg for reg in node_regions for s in reg.steps}
        reg_by_id = {reg.region_id: reg for reg in node_regions}
        droppable_by_group: dict[tuple[int, tuple[int, ...]], set[int]] = {}
        for reg_p in node_regions:
            if reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if s in output_step_set or s in csr_hbm_keep or s in csr_absorbed:
                    continue
                cons = all_consumers[s] - p_set
                if not cons:
                    continue
                target_c_ids: set[int] = set()
                ok = True
                for c in cons:
                    rc = smem_s2r.get(c)
                    if (
                        rc is None
                        or rc.region_id <= reg_p.region_id
                        or rc.sym_name != reg_p.sym_name
                    ):
                        ok = False
                        break
                    target_c_ids.add(rc.region_id)
                max_consumers = 6 if reg_p.sym_name == "E" else 2
                if ok and 1 <= len(target_c_ids) <= max_consumers:
                    c_key = tuple(sorted(target_c_ids))
                    droppable_by_group.setdefault((reg_p.region_id, c_key), set()).add(
                        s
                    )

        if droppable_by_group:
            max_static_smem = min(
                48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
            )
            # Keep <32, 4> (4 nodes/block * 4 bytes/float = 16 bytes per smem float) within static SMEM.
            max_remat_smem_floats = max_static_smem // 16

            def _einsum_fmas_per_node(rs: int) -> int:
                nd = plan.steps[rs].node
                lbl_ext: dict[str, int] = {}
                for ch_i, lbls in zip(
                    plan.steps[rs].inputs, nd.attrs["labels"], strict=True
                ):
                    for ax_i, lbl in enumerate(lbls):
                        d_i = sym_shapes[ch_i][ax_i]
                        if d_i.is_static:
                            lbl_ext[lbl] = max(lbl_ext.get(lbl, 1), int(d_i.factor))
                prod = 1
                for ext in lbl_ext.values():
                    prod *= ext
                return prod

            for (p_id, c_ids), drop_set in sorted(droppable_by_group.items()):
                reg_p = reg_by_id[p_id]
                p_all_steps = (*reg_p.remat_steps, *reg_p.steps)
                p_set = set(p_all_steps)
                # Cap per-node SMEM after remat so N-axis <32, 8> regions stay <= 24.3 KB/block
                # (4 * (24320 + 1024) = 101376 B -> 4 blocks/SM = 32 warps/SM on sm_80..sm_120)
                # instead of spilling over 32 KB/block and halving occupancy to 2 blocks/SM.
                optin_smem = int(
                    getattr(
                        plan.target, "shared_memory_per_block_optin", max_static_smem
                    )
                )
                n_cap_4blk = 760 if optin_smem >= 98304 else (max_static_smem // 64)
                eff_max_smem_f = (
                    max_remat_smem_floats
                    if reg_p.sym_name == "E"
                    else min(max_remat_smem_floats, n_cap_4blk)
                )

                def _try_drop_subset(
                    cand_drop: set[int],
                ) -> (
                    tuple[
                        set[int],
                        list[
                            tuple[
                                int,
                                tuple[int, ...],
                                set[int],
                                dict[int, int],
                                int,
                                frozenset[int],
                                frozenset[int],
                            ]
                        ],
                    ]
                    | None
                ):
                    if not cand_drop:
                        return None
                    dropped_floats = sum(
                        int(_sym_product(sym_shapes[s]).factor) for s in cand_drop
                    )
                    per_consumer_plan: list[
                        tuple[
                            int,
                            tuple[int, ...],
                            set[int],
                            dict[int, int],
                            int,
                            frozenset[int],
                            frozenset[int],
                        ]
                    ] = []
                    total_extra_in_floats = 0
                    for c_id in c_ids:
                        reg_c = reg_by_id[c_id]
                        c_step_set = set(reg_c.steps)
                        c_existing = c_step_set | set(reg_c.remat_steps)
                        drop_for_c = {
                            s
                            for s in cand_drop
                            if (all_consumers[s] - p_set) & c_step_set
                        }
                        if not drop_for_c:
                            return None
                        closure: set[int] = set()
                        ext_dyn_in: set[int] = set()
                        stack = list(drop_for_c)
                        while stack:
                            cur = stack.pop()
                            if cur in closure:
                                continue
                            closure.add(cur)
                            for ch in _eff_nonvirt_deps(cur):
                                if ch in p_set:
                                    stack.append(ch)
                                elif is_dynamic_step[ch]:
                                    ext_dyn_in.add(ch)
                        if not closure or (closure & c_existing):
                            return None
                        remat_from_p = tuple(s for s in p_all_steps if s in closure)
                        remat_einsum_fmas = sum(
                            _einsum_fmas_per_node(rs)
                            for rs in remat_from_p
                            if plan.steps[rs].node.op == "einsum"
                        )
                        max_einsum_fmas = (
                            0
                            if len(c_ids) > 1
                            else max(512, 8 * (1 + len(c_ids)) * dropped_floats)
                        )
                        if remat_einsum_fmas > max_einsum_fmas:
                            return None
                        c_ext_in = reg_ext_dyn_in.get(c_id, set())
                        # Cross-symbol inputs (e.g. N-axis node tables gathered by E-axis
                        # edges) are orders of magnitude smaller than E-axis buffers and
                        # stay L2-resident; weight them accordingly in the HBM cost model.
                        total_extra_in_floats += sum(
                            (
                                int(_sym_product(sym_shapes[ch]).factor)
                                if _sym_product(sym_shapes[ch]).sym == reg_p.sym_name
                                else max(
                                    1, int(_sym_product(sym_shapes[ch]).factor) // 16
                                )
                            )
                            for ch in ext_dyn_in
                            if ch not in c_ext_in
                        )
                        comb_remat = tuple(
                            sorted(set(reg_c.remat_steps) | set(remat_from_p))
                        )
                        comb_steps = (*comb_remat, *reg_c.steps)
                        if reg_c.is_vec_ew:
                            if len(remat_from_p) > 12 or not all(
                                _is_pure_vec_ew_step(
                                    plan,
                                    rs,
                                    sym_shapes,
                                    reg_c.vec_width,
                                    reg_c.sym_name,
                                )
                                for rs in remat_from_p
                            ):
                                return None
                            c_offs, c_smem_f, c_aliases, c_inlines = (
                                {},
                                0,
                                frozenset(),
                                frozenset(),
                            )
                        else:
                            if any(_x in inline_mma_absorbed for _x in remat_from_p):
                                return None
                            c_offs, c_smem_f, c_aliases, c_inlines = (
                                _pack_smem_intervals(
                                    comb_steps,
                                    plan,
                                    sym_shapes,
                                    reg_c.external_outputs,
                                    step_dep_overrides=nl_dep_overrides or None,
                                    no_inline_steps=frozenset(nl_no_inline),
                                )
                            )
                            _n_mma_c = sum(
                                1 for _x in reg_c.steps if _x in inline_mma_absorbed
                            )
                            _c_im_lim = (
                                _inline_mma_single_smf
                                if (_n_mma_c == 1 and _inline_mma_single_smf > 0)
                                else _inline_mma_max_smf
                            )
                            _c_sm_lim = (
                                min(eff_max_smem_f, _c_im_lim)
                                if (_c_im_lim > 0 and _n_mma_c > 0)
                                else eff_max_smem_f
                            )
                            if c_smem_f > _c_sm_lim:
                                return None
                        per_consumer_plan.append(
                            (
                                c_id,
                                remat_from_p,
                                ext_dyn_in,
                                c_offs,
                                c_smem_f,
                                c_aliases,
                                c_inlines,
                            )
                        )
                    saved_hbm = (1 + len(c_ids)) * dropped_floats
                    if (
                        saved_hbm
                        <= (2 if len(c_ids) > 1 else 1) * total_extra_in_floats
                    ):
                        return None
                    return cand_drop, per_consumer_plan

                chosen = _try_drop_subset(drop_set)
                if chosen is None and len(drop_set) > 1:
                    # Full drop_set exceeded eff_max_smem_f or FMA budget: greedily
                    # rematerialize cheap/zero-einsum slices first (largest HBM savings
                    # first) while strictly preserving 4 blocks/SM SMEM occupancy!
                    def _cand_priority(s_item: int) -> tuple[float, int, int]:
                        fl = max(1, int(_sym_product(sym_shapes[s_item]).factor))
                        clo: set[int] = set()
                        stk = [s_item]
                        while stk:
                            cur = stk.pop()
                            if cur in clo:
                                continue
                            clo.add(cur)
                            for d in (cur, *_collect_virtual_deps(plan, cur)):
                                for ch in plan.steps[d].inputs:
                                    if not plan.steps[ch].virtual and ch in p_set:
                                        stk.append(ch)
                        fmas = sum(
                            _einsum_fmas_per_node(rs)
                            for rs in clo
                            if plan.steps[rs].node.op == "einsum"
                        )
                        return (fmas / fl, -fl, s_item)

                    acc_drop: set[int] = set()
                    acc_plan = None
                    for s_cand in sorted(drop_set, key=_cand_priority):
                        res = _try_drop_subset(acc_drop | {s_cand})
                        if res is not None:
                            acc_drop, acc_plan = res
                    if acc_plan is not None:
                        chosen = (acc_drop, acc_plan)

                if chosen is None:
                    continue
                accepted_drop, per_consumer_plan = chosen
                new_ext_p = reg_p.external_outputs - accepted_drop
                p_offs, p_smem_f, p_aliases, p_inlines = _pack_smem_intervals(
                    (*reg_p.remat_steps, *reg_p.steps),
                    plan,
                    sym_shapes,
                    new_ext_p,
                    step_dep_overrides=nl_dep_overrides or None,
                    no_inline_steps=frozenset(nl_no_inline),
                )
                reg_by_id[p_id] = _NodeLocalRegion(
                    region_id=reg_p.region_id,
                    steps=reg_p.steps,
                    external_outputs=new_ext_p,
                    smem_offsets=p_offs,
                    smem_floats=p_smem_f,
                    is_vec_ew=False,
                    vec_width=0,
                    sym_name=reg_p.sym_name,
                    remat_steps=reg_p.remat_steps,
                    smem_aliases=p_aliases,
                    smem_inlines=p_inlines,
                )
                for (
                    c_id,
                    remat_from_p,
                    ext_dyn_in,
                    c_offs,
                    c_smem_f,
                    c_aliases,
                    c_inlines,
                ) in per_consumer_plan:
                    reg_c = reg_by_id[c_id]
                    reg_by_id[c_id] = _NodeLocalRegion(
                        region_id=reg_c.region_id,
                        steps=reg_c.steps,
                        external_outputs=reg_c.external_outputs,
                        smem_offsets=c_offs,
                        smem_floats=c_smem_f,
                        is_vec_ew=reg_c.is_vec_ew,
                        vec_width=reg_c.vec_width,
                        sym_name=reg_c.sym_name,
                        remat_steps=tuple(
                            sorted(set(reg_c.remat_steps) | set(remat_from_p))
                        ),
                        smem_aliases=c_aliases,
                        smem_inlines=c_inlines,
                    )
                    reg_ext_dyn_in[c_id] = reg_ext_dyn_in.get(c_id, set()) | ext_dyn_in
                    # Record newly introduced rematerialized reads in all_consumers
                    # so later liveness/in-place passes (e.g. gemm_beta1_alias) do
                    # not overwrite a still-live dynamic tensor before reg_c runs.
                    for ch in ext_dyn_in:
                        all_consumers[ch].add(reg_c.steps[0])
            node_regions = [reg_by_id[reg.region_id] for reg in node_regions]

        # Relocate any reusable mutable static-arena step whose read lifetime was
        # extended past its original plan.steps[ch].last_use by cross-region
        # rematerialization (Pass 3b-i or 3b-ii) to a dedicated tail slot in
        # static_arena. This prevents later reusable static steps from clobbering
        # it before the consumer region runs while preserving all pinned prefix
        # weight/table offsets and full Pass 3b-ii HBM savings.
        extended_mut_static: set[int] = set()
        for reg in node_regions:
            if not reg.remat_steps:
                continue
            r_end = reg.steps[-1]
            for s_rm in reg.remat_steps:
                for d_rm in (s_rm, *_collect_virtual_deps(plan, s_rm)):
                    for ch_rm in plan.steps[d_rm].inputs:
                        if (
                            not plan.steps[ch_rm].virtual
                            and ch_rm in mutable_static_steps
                            and plan.steps[ch_rm].node.op not in ("input", "constant")
                            and ch_rm not in node_invariant_widths
                            and plan.steps[ch_rm].node.spec.size > 0
                            and int(plan.steps[ch_rm].last_use) < r_end
                        ):
                            extended_mut_static.add(ch_rm)
        for ch_ext in sorted(extended_mut_static):
            static_arena_bytes = (static_arena_bytes + 15) & ~15
            static_offsets[ch_ext] = static_arena_bytes
            static_arena_bytes += int(
                plan.steps[ch_ext].node.spec.size
                * plan.steps[ch_ext].node.spec.itemsize
            )
        static_arena_bytes = (static_arena_bytes + 15) & ~15

        for reg in node_regions:
            for s in reg.steps:
                step_to_region[s] = reg
                if s not in reg.external_outputs:
                    internal_smem_only.add(s)

    # 3c. Fuse pre-detected row_dot (N, W) @ (W,) -> (N,) steps directly into the
    #     vec_ew region producing x_s when x_s is only consumed by dot_step and no
    #     step inside the region depends on dot_step! This fuses forward + dot +
    #     backward into ONE warp-coalesced float4 kernel and eliminates x_s from HBM.
    fused_dot_by_reg: dict[
        int, tuple[int, int, int, float]
    ] = {}  # reg_id -> (dot_step, x_step, w_step, alpha)
    fused_dot_absorbed: set[int] = set()
    dot_drop_by_reg: dict[int, set[int]] = {}
    for d_step, (x_s, w_s, w_len, alpha_f) in sorted(row_dot_info.items()):
        reg = step_to_region.get(x_s)
        if (
            reg is not None
            and reg.is_vec_ew
            and reg.vec_width == w_len
            and reg.region_id not in fused_dot_by_reg
            and x_s not in output_step_set
            and all_consumers[x_s] == {d_step}
            and d_step > x_s
            and d_step not in reg_ext_dyn_in.get(reg.region_id, set())
        ):
            fused_dot_by_reg[reg.region_id] = (d_step, x_s, w_s, alpha_f)
            fused_dot_absorbed.add(d_step)
            internal_smem_only.add(x_s)
            dot_drop_by_reg.setdefault(reg.region_id, set()).add(x_s)

    if dot_drop_by_reg:
        updated_regions: list[_NodeLocalRegion] = []
        for reg in node_regions:
            dropped = dot_drop_by_reg.get(reg.region_id)
            cur_reg = (
                _NodeLocalRegion(
                    region_id=reg.region_id,
                    steps=reg.steps,
                    external_outputs=reg.external_outputs - dropped,
                    smem_offsets=reg.smem_offsets,
                    smem_floats=reg.smem_floats,
                    is_vec_ew=reg.is_vec_ew,
                    vec_width=reg.vec_width,
                    sym_name=reg.sym_name,
                    remat_steps=reg.remat_steps,
                    smem_aliases=reg.smem_aliases,
                    smem_inlines=reg.smem_inlines,
                )
                if dropped
                else reg
            )
            updated_regions.append(cur_reg)
        node_regions = updated_regions
        step_to_region = {s: reg for reg in node_regions for s in reg.steps}

    # 3c-ii. Fuse per-node scalar epilogue (e.g. e_atom = double(e_raw + b) + e_bias)
    #        and trailing scalar reduction (E_total = sum(e_atom)) directly into the
    #        fused_dot warp kernel! Eliminates 2 kernel launches + 1 dynamic slot.
    #        Maps reg_id -> (ea_step, tot_step_or_None)
    fused_dot_epilogue: dict[int, tuple[int, int | None]] = {}
    for reg_id, (d_step, _x_s, _w_s, _alpha_f) in sorted(fused_dot_by_reg.items()):
        if d_step in output_step_set or d_step in csr_hbm_keep:
            continue
        cons_d = all_consumers[d_step]
        if len(cons_d) != 1:
            continue
        ea_step = next(iter(cons_d))
        if (
            ea_step < 0
            or ea_step in step_to_region
            or ea_step in csr_absorbed
            or ea_step in gemm_steps
            or ea_step in row_dot_info
            or ea_step in fused_dot_absorbed
        ):
            continue
        st_ea = plan.steps[ea_step]
        if (
            st_ea.virtual
            or st_ea.node.op not in ELEMENTWISE
            or _sym_product(sym_shapes[ea_step]) != SymDim("N", 1)
        ):
            continue
        reg_d = node_regions[reg_id]
        # Every external dynamic input of ea_step besides d_step must already be ready before reg_d.
        ea_ext_dyn = set()
        for dd in (ea_step, *_collect_virtual_deps(plan, ea_step)):
            for ch in plan.steps[dd].inputs:
                if not plan.steps[ch].virtual and is_dynamic_step[ch] and ch != d_step:
                    ea_ext_dyn.add(ch)
        if any(ch >= reg_d.steps[0] for ch in ea_ext_dyn):
            continue
        # Optionally absorb a trailing scalar reduce `tot_step = sum(ea_step)`.
        tot_step: int | None = None
        cons_ea = [c for c in all_consumers[ea_step] if c >= 0]
        if len(cons_ea) == 1:
            cand_tot = cons_ea[0]
            st_tot = plan.steps[cand_tot]
            if (
                not st_tot.virtual
                and st_tot.node.op == "reduce"
                and not sym_shapes[cand_tot]
                and st_tot.inputs == (ea_step,)
                and cand_tot not in fused_dot_absorbed
                and st_tot.node.spec.dtype in ("float32", "float64")
            ):
                tot_step = cand_tot
        fused_dot_epilogue[reg_id] = (ea_step, tot_step)
        fused_dot_absorbed.add(ea_step)
        if tot_step is not None:
            fused_dot_absorbed.add(tot_step)
        internal_smem_only.add(d_step)

    # 3c-iii. Algebraic concat-GEMM splitting:
    #         When a materialized 2D channel-axis concat C = concat(A_0, ..., A_{k-1}, axis=1)
    #         is consumed solely by unbatched Case 1 (C @ W) and/or Case 1b (C^T @ B or
    #         A^T @ C) GEMMs, elide the concat HBM buffer and kernel completely and emit
    #         the mathematically identical sliced sub-GEMMs directly over A_0..A_{k-1}:
    #           concat(A_0, A_1) @ W     = A_0 @ W[:K_0, :] + A_1 @ W[K_0:, :]  (beta=1)
    #           concat(A_0, A_1)^T @ B   = [A_0^T @ B; A_1^T @ B]               (row slices)
    #           A^T @ concat(B_0, B_1)   = [A^T @ B_0, A^T @ B_1]               (col slices)
    concat_gemm_elided: dict[int, tuple[tuple[int, int, int], ...]] = {}
    concat_drop_by_reg: dict[int, set[int]] = {}
    for c_step, st_c in enumerate(plan.steps):
        if (
            st_c.virtual
            or not is_dynamic_step[c_step]
            or st_c.node.op != "concat"
            or st_c.node.spec.dtype != "float32"
            or c_step in output_step_set
            or c_step in csr_hbm_keep
            or c_step in csr_absorbed
            or c_step in mlp_absorbed
            or c_step in tile_gemm_absorbed
            or c_step in internal_smem_only
            or c_step in uniform_constants
            or c_step in force_materialize_steps
        ):
            continue
        sh_c = sym_shapes[c_step]
        if (
            len(sh_c) < 2
            or sh_c[0].sym is None
            or not all(d.is_static for d in sh_c[1:])
            or int(st_c.node.attrs["axis"]) != 1
            or not (2 <= len(st_c.inputs) <= 8)
        ):
            continue
        cons_c = all_consumers[c_step]
        if not cons_c or not all(g in gemm_steps for g in cons_c):
            continue
        tail_w_c = 1
        for d_tail in sh_c[2:]:
            tail_w_c *= int(d_tail.factor)
        total_w_c = int(sh_c[1].factor) * tail_w_c
        slices_c: list[tuple[int, int, int]] = []
        off_c = 0
        subs_ok = True
        for sub_ch in st_c.inputs:
            sh_sub = sym_shapes[sub_ch]
            if (
                len(sh_sub) != len(sh_c)
                or sh_sub[0] != sh_c[0]
                or sh_sub[2:] != sh_c[2:]
                or not sh_sub[1].is_static
                or int(sh_sub[1].factor) <= 0
            ):
                subs_ok = False
                break
            w_sub = int(sh_sub[1].factor) * tail_w_c
            # Unwrap zero-copy contiguous views (reshape / stop_gradient).
            base_sub = sub_ch
            while plan.steps[base_sub].virtual and plan.steps[base_sub].node.op in (
                "reshape",
                "stop_gradient",
            ):
                base_sub = plan.steps[base_sub].inputs[0]
            st_sub = plan.steps[base_sub]
            if (
                st_sub.virtual
                or not is_dynamic_step[base_sub]
                or st_sub.node.spec.dtype != "float32"
                or base_sub in internal_smem_only
                or base_sub in csr_absorbed
                or base_sub in mlp_absorbed
                or (
                    base_sub in tile_gemm_absorbed
                    and base_sub not in tile_gemm_hbm_keep
                )
                or base_sub in uniform_constants
                or base_sub in concat_gemm_elided
                or _sym_product(sym_shapes[base_sub])
                != SymDim(sh_c[0].sym, w_sub * int(sh_c[0].factor))
            ):
                subs_ok = False
                break
            slices_c.append((base_sub, off_c, w_sub))
            off_c += w_sub
        if not subs_ok or off_c != total_w_c:
            continue
        gemms_ok = True
        for g_c in cons_c:
            st_gc = plan.steps[g_c]
            if st_gc.node.spec.dtype != "float32":
                gemms_ok = False
                break
            bd_gc, _, _, kd_gc = _gemm_sym_dims(plan, g_c, sym_shapes)
            if not (bd_gc.is_static and bd_gc.factor == 1):
                gemms_ok = False
                break
            kind_gc = str(st_gc.gemm)
            sw_gc = kind_gc.startswith("direct-swap-")
            fl_gc = kind_gc.removeprefix("direct-swap-").removeprefix("direct-")
            ta_gc, tb_gc = (fl_gc[0] == "T"), (fl_gc[1] == "T")
            a_gc, b_gc = (
                (st_gc.inputs[1], st_gc.inputs[0])
                if sw_gc
                else (st_gc.inputs[0], st_gc.inputs[1])
            )
            if kd_gc.is_static:
                if not (
                    not ta_gc
                    and a_gc == c_step
                    and b_gc != c_step
                    and not is_dynamic_step[b_gc]
                    and b_gc in static_offsets
                    and b_gc not in node_invariant_widths
                ):
                    gemms_ok = False
                    break
            else:
                if not (
                    ta_gc
                    and not tb_gc
                    and (a_gc == c_step) != (b_gc == c_step)
                    and a_gc not in concat_gemm_elided
                    and b_gc not in concat_gemm_elided
                    and is_dynamic_step[a_gc]
                    and is_dynamic_step[b_gc]
                ):
                    gemms_ok = False
                    break
        if not gemms_ok:
            continue
        concat_gemm_elided[c_step] = tuple(slices_c)
        internal_smem_only.add(c_step)
        if c_step in step_to_region:
            concat_drop_by_reg.setdefault(step_to_region[c_step].region_id, set()).add(
                c_step
            )
        for sub_ch, _, _ in slices_c:
            all_consumers[sub_ch].update(cons_c)

    # 3c-ii. General Zero-Copy Contiguous Inner-Slice GEMM Elision:
    #        When a materialized step `sl_step` (either `slice` or `reshape(slice(...))`)
    #        extracts a contiguous inner channel range `[col_lo : col_lo + K]` from a
    #        materialized dynamic tensor `base_src` of width `src_w` on the same leading
    #        dynamic axis, and every consumer is a Case-1 `not trans_a` static-weight
    #        cuBLAS GEMM, elide the slice copy kernel completely and pass
    #        `(base_ptr + col_lo, lda = src_w)` directly to cuBLAS!
    slice_gemm_elided: dict[int, tuple[int, int, int]] = {}
    for sl_step, st_sl in enumerate(plan.steps):
        if (
            st_sl.virtual
            or not is_dynamic_step[sl_step]
            or st_sl.node.spec.dtype != "float32"
            or sl_step in output_step_set
            or sl_step in csr_hbm_keep
            or sl_step in csr_absorbed
            or sl_step in mlp_absorbed
            or sl_step in tile_gemm_absorbed
            or sl_step in internal_smem_only
            or sl_step in uniform_constants
            or sl_step in force_materialize_steps
            or sl_step in concat_gemm_elided
        ):
            continue
        # Match `slice` or `reshape(slice)` (with optional stop_gradient).
        cur_sl = sl_step
        while (
            plan.steps[cur_sl].node.op in ("reshape", "stop_gradient")
            and len(plan.steps[cur_sl].inputs) == 1
        ):
            nxt_sl = plan.steps[cur_sl].inputs[0]
            if not plan.steps[nxt_sl].virtual and nxt_sl != cur_sl:
                break
            cur_sl = nxt_sl
        st_raw_sl = plan.steps[cur_sl]
        if st_raw_sl.node.op != "slice" or len(st_raw_sl.inputs) != 1:
            continue
        sh_sl_out = sym_shapes[sl_step]
        sl_sym = next((d.sym for d in sh_sl_out if d.sym is not None), None)
        if sl_sym is None or _leading_sym_axis(sh_sl_out, sl_sym) is None:
            continue
        raw_src = st_raw_sl.inputs[0]
        src_sh = sym_shapes[raw_src]
        sl_raw_sh = sym_shapes[cur_sl]
        ranges_sl = st_raw_sl.node.attrs["ranges"]
        src_nd_sh = plan.steps[raw_src].node.spec.shape
        sym_ax_sl = _leading_sym_axis(src_sh, sl_sym)
        if (
            sym_ax_sl is None
            or _leading_sym_axis(sl_raw_sh, sl_sym) != sym_ax_sl
            or len(ranges_sl) <= sym_ax_sl + 1
            or len(src_sh) != len(ranges_sl)
            or src_sh[sym_ax_sl] != SymDim(sl_sym, 1)
            or sl_raw_sh[sym_ax_sl] != SymDim(sl_sym, 1)
            or any(ranges_sl[k] != (0, src_nd_sh[k]) for k in range(sym_ax_sl + 1))
            or any(not d.is_static for d in src_sh[sym_ax_sl + 1 :])
            or any(not d.is_static for d in sl_raw_sh[sym_ax_sl + 1 :])
        ):
            continue
        # Verify ranges slice a single contiguous inner block `[col_lo : col_lo + k_w]`.
        strides_sl = [1] * len(src_sh)
        for ax_k in range(len(src_sh) - 2, sym_ax_sl, -1):
            strides_sl[ax_k] = strides_sl[ax_k + 1] * int(src_sh[ax_k + 1].factor)
        col_lo_sl = 0
        saw_part_sl = False
        contig_ok = True
        for ax_k in range(sym_ax_sl + 1, len(ranges_sl)):
            lo_k, hi_k = int(ranges_sl[ax_k][0]), int(ranges_sl[ax_k][1])
            dim_k = int(src_sh[ax_k].factor)
            if not saw_part_sl:
                if lo_k == 0 and hi_k == dim_k:
                    if any(
                        int(ranges_sl[m][0]) != 0
                        or int(ranges_sl[m][1]) != int(src_sh[m].factor)
                        for m in range(ax_k + 1, len(ranges_sl))
                    ):
                        contig_ok = False
                    break
                col_lo_sl += lo_k * strides_sl[ax_k]
                if (hi_k - lo_k) > 1:
                    saw_part_sl = True
            else:
                if lo_k != 0 or hi_k != dim_k:
                    contig_ok = False
                    break
        if not contig_ok:
            continue
        src_w_sl = int(_sym_product(src_sh).factor)
        k_w_sl = int(_sym_product(sh_sl_out).factor)
        if k_w_sl <= 0 or col_lo_sl < 0 or (col_lo_sl + k_w_sl) > src_w_sl:
            continue
        # Tensor Core align8 requirement for strided low-precision cuBLAS inputs.
        if use_lowp_gemm and ((col_lo_sl % 8) != 0 or (src_w_sl % 8) != 0):
            continue
        # Unwrap zero-copy identity views (reshape, stop_gradient, unit-extent
        # broadcast, and order-preserving unit-axis transpose) on raw_src to
        # find the backing materialized tensor.
        base_sl = raw_src
        while plan.steps[base_sl].virtual:
            st_bv = plan.steps[base_sl]
            op_bv = st_bv.node.op
            if op_bv in ("reshape", "stop_gradient") and len(st_bv.inputs) == 1:
                base_sl = st_bv.inputs[0]
            elif (
                op_bv == "broadcast"
                and len(st_bv.inputs) == 1
                and _sym_product(sym_shapes[base_sl])
                == _sym_product(sym_shapes[st_bv.inputs[0]])
            ):
                base_sl = st_bv.inputs[0]
            elif op_bv == "transpose" and len(st_bv.inputs) == 1:
                in_sh_bv = sym_shapes[st_bv.inputs[0]]
                axes_bv = tuple(int(a) for a in st_bv.node.attrs.get("axes", ()))
                non_unit_bv = [
                    a
                    for a in axes_bv
                    if not (in_sh_bv[a].is_static and in_sh_bv[a].factor == 1)
                ]
                if non_unit_bv == sorted(non_unit_bv):
                    base_sl = st_bv.inputs[0]
                else:
                    break
            else:
                break
        st_base_sl = plan.steps[base_sl]
        if (
            st_base_sl.virtual
            or not is_dynamic_step[base_sl]
            or st_base_sl.node.spec.dtype != "float32"
            or (use_lowp_gemm and st_base_sl.node.op == "input")
            or base_sl in internal_smem_only
            or base_sl in csr_absorbed
            or base_sl in mlp_absorbed
            or (base_sl in tile_gemm_absorbed and base_sl not in tile_gemm_hbm_keep)
            or base_sl in uniform_constants
            or base_sl in concat_gemm_elided
            or base_sl in slice_gemm_elided
            or _sym_product(sym_shapes[base_sl]) != SymDim(sl_sym, src_w_sl)
        ):
            continue
        cons_sl = all_consumers[sl_step]
        if not cons_sl or not all(
            g in gemm_steps and g not in run_grouped_gemms for g in cons_sl
        ):
            continue
        sl_gemms_ok = True
        for g_s in cons_sl:
            st_gs = plan.steps[g_s]
            if st_gs.node.spec.dtype != "float32":
                sl_gemms_ok = False
                break
            bd_gs, md_gs, nd_gs, kd_gs = _gemm_sym_dims(plan, g_s, sym_shapes)
            r_sub_gs = int(md_gs.factor) if md_gs.sym == sl_sym else 0
            k_gs_val = int(kd_gs.factor) if kd_gs.is_static else 0
            n_gs_val = int(nd_gs.factor) if nd_gs.is_static else 0
            if not (
                bd_gs.is_static
                and bd_gs.factor == 1
                and md_gs.sym == sl_sym
                and r_sub_gs in (1, 2)
                and kd_gs.is_static
                and nd_gs.is_static
                and r_sub_gs * k_gs_val == k_w_sl
            ):
                sl_gemms_ok = False
                break
            if (
                r_sub_gs > 1
                and use_lowp_gemm
                and ((k_gs_val % 8) != 0 or (n_gs_val % 8) != 0)
            ):
                sl_gemms_ok = False
                break
            kind_gs = str(st_gs.gemm)
            sw_gs = kind_gs.startswith("direct-swap-")
            fl_gs = kind_gs.removeprefix("direct-swap-").removeprefix("direct-")
            ta_gs = fl_gs[0] == "T"
            a_gs, b_gs = (
                (st_gs.inputs[1], st_gs.inputs[0])
                if sw_gs
                else (st_gs.inputs[0], st_gs.inputs[1])
            )
            if not (
                not ta_gs
                and a_gs == sl_step
                and b_gs != sl_step
                and not is_dynamic_step[b_gs]
                and b_gs in static_offsets
                and b_gs not in node_invariant_widths
            ):
                sl_gemms_ok = False
                break
        if not sl_gemms_ok:
            continue
        slice_gemm_elided[sl_step] = (base_sl, col_lo_sl, src_w_sl)
        internal_smem_only.add(sl_step)
        if sl_step in step_to_region:
            concat_drop_by_reg.setdefault(step_to_region[sl_step].region_id, set()).add(
                sl_step
            )
        all_consumers[base_sl].update(cons_sl)

    if concat_drop_by_reg:
        updated_regions_c: list[_NodeLocalRegion] = []
        for reg in node_regions:
            dropped = concat_drop_by_reg.get(reg.region_id)
            cur_reg = (
                _NodeLocalRegion(
                    region_id=reg.region_id,
                    steps=reg.steps,
                    external_outputs=reg.external_outputs - dropped,
                    smem_offsets=reg.smem_offsets,
                    smem_floats=reg.smem_floats,
                    is_vec_ew=reg.is_vec_ew,
                    vec_width=reg.vec_width,
                    sym_name=reg.sym_name,
                    remat_steps=reg.remat_steps,
                    smem_aliases=reg.smem_aliases,
                    smem_inlines=reg.smem_inlines,
                )
                if dropped
                else reg
            )
            updated_regions_c.append(cur_reg)
        node_regions = updated_regions_c
        step_to_region = {s: reg for reg in node_regions for s in reg.steps}

    # 3d. Generic FP16 dynamic storage (fp16 mode only):
    #     When a vec_ew float32 output feeds one or more FP16 cuBLAS GEMMs (unbatched
    #     OR batched Case 2/3!) and all of its remaining consumers are same-width/symbol
    #     vec_ew regions (or other FP16 GEMMs), store it ONCE as __half2 in its own
    #     compact 2-byte/elem dynamic slot (halving HBM traffic and eliminating
    #     standalone cast_f32_to_f16_vec launches!).
    fp16_dyn_steps: set[int] = set()
    fp16_dyn_gemms: set[int] = set()
    if use_lowp_gemm:
        # Map every dynamic float32 candidate step to the set of GEMM steps that can
        # consume it directly as __half without an extra cast.
        fp16_gemm_eligible_uses: dict[int, set[int]] = {}
        for g_step in sorted(gemm_steps):
            st = plan.steps[g_step]
            if st.node.spec.dtype != "float32":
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
            b_dim_g, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if b_dim_g.is_static and b_dim_g.factor == 1:
                if (
                    not trans_a
                    and not is_dynamic_step[b_step]
                    and b_step in static_offsets
                    and is_dynamic_step[a_step]
                ):
                    fp16_gemm_eligible_uses.setdefault(a_step, set()).add(g_step)
            elif b_dim_g.is_static and b_dim_g.factor > 1:
                if (
                    not is_dynamic_step[b_step]
                    and b_step in static_offsets
                    and is_dynamic_step[a_step]
                ):
                    fp16_gemm_eligible_uses.setdefault(a_step, set()).add(g_step)
            else:
                if is_dynamic_step[a_step] and is_dynamic_step[b_step]:
                    fp16_gemm_eligible_uses.setdefault(a_step, set()).add(g_step)
                    fp16_gemm_eligible_uses.setdefault(b_step, set()).add(g_step)

        for cand_step, g_uses in sorted(fp16_gemm_eligible_uses.items()):
            if (
                cand_step in output_step_set
                or cand_step in csr_hbm_keep
                or cand_step in internal_smem_only
                or cand_step in fp16_dyn_steps
                or plan.steps[cand_step].node.spec.dtype != "float32"
            ):
                continue
            reg_p = step_to_region.get(cand_step)
            is_vec_prod = reg_p is not None and reg_p.is_vec_ew
            # Also allow FP16-mode cuBLAS GEMM outputs to write CUDA_R_16F directly
            # (with CUBLAS_COMPUTE_32F accumulation!) when all consumers are FP16 GEMMs
            # and/or same-width vec_ew regions.
            is_gemm_prod = cand_step in gemm_steps
            if not is_vec_prod and not is_gemm_prod:
                continue
            ext_cons = all_consumers[cand_step] - (
                set(reg_p.steps) if reg_p is not None else set()
            )
            if not ext_cons:
                continue
            other_cons = ext_cons - g_uses
            # Keep single-consumer unbatched GEMM on fused_fp16_reg_step (zero HBM slot!)
            # when no other consumer exists and it's eligible for fp16_scratch fusion.
            if is_vec_prod and not other_cons and len(g_uses) == 1:
                only_g = next(iter(g_uses))
                if only_g in unbatched_gemm_steps:
                    continue
            if is_vec_prod:
                assert reg_p is not None
                prod_sym = reg_p.sym_name
                prod_w = reg_p.vec_width
            else:
                sp_cand = _sym_product(sym_shapes[cand_step])
                if sp_cand.sym is None:
                    continue
                prod_sym = sp_cand.sym
                prod_w = int(sp_cand.factor)
                # Ensure GEMM producer actually runs in FP16 Tensor Core mode.
                st_p = plan.steps[cand_step]
                kind_p = str(st_p.gemm)
                sw_p = kind_p.startswith("direct-swap-")
                fl_p = kind_p.removeprefix("direct-swap-").removeprefix("direct-")
                ta_p = fl_p[0] == "T"
                a_p, b_p = (
                    (st_p.inputs[1], st_p.inputs[0])
                    if sw_p
                    else (st_p.inputs[0], st_p.inputs[1])
                )
                bd_p, _, _, _ = _gemm_sym_dims(plan, cand_step, sym_shapes)
                if bd_p.is_static and bd_p.factor == 1:
                    if (
                        ta_p
                        or is_dynamic_step[b_p]
                        or b_p not in static_offsets
                        or not is_dynamic_step[a_p]
                    ):
                        continue
                elif bd_p.is_static and bd_p.factor > 1:
                    if (
                        is_dynamic_step[b_p]
                        or b_p not in static_offsets
                        or not is_dynamic_step[a_p]
                    ):
                        continue
                else:
                    if not (is_dynamic_step[a_p] and is_dynamic_step[b_p]):
                        continue
            if all(
                (rc := step_to_region.get(c)) is not None
                and rc.is_vec_ew
                and rc.sym_name == prod_sym
                and rc.vec_width == prod_w
                for c in other_cons
            ):
                fp16_dyn_steps.add(cand_step)
                fp16_dyn_gemms.update(g_uses)

    # 3e. Generic cuBLAS beta=1.0 in-place residual gradient accumulation:
    #     When a GEMM output `g_step` is solely consumed by one vec_ew region `reg_c`
    #     in a paired `+1` additive chain with a dying (N, W) float32 tensor `res_step`,
    #     accumulate `g_step` directly into `res_step` via `beta=1.0f` and drop `res_step`'s
    #     HBM read inside `reg_c` (saving 1 dynamic slot + 1 full-tensor HBM read!).
    def _flatten_unit_add(idx_s: int, out_terms: list[int]) -> None:
        st_s = plan.steps[idx_s]
        if (
            st_s.virtual
            and st_s.node.op == "add"
            and all(cf == (1, 1) for cf in st_s.node.attrs["coefficients"])
        ):
            for ch_s in st_s.inputs:
                _flatten_unit_add(ch_s, out_terms)
        else:
            out_terms.append(idx_s)

    def _subtree_uses(idx_s: int, target_set: set[int], reg_set: set[int]) -> bool:
        if idx_s in target_set:
            return True
        st_s = plan.steps[idx_s]
        if not st_s.virtual:
            return False
        return any(_subtree_uses(ch_s, target_set, reg_set) for ch_s in st_s.inputs)

    def _is_paired_add_only(
        idx_s: int, res_s: int, g_s: int, reg_set: set[int]
    ) -> bool:
        if idx_s == res_s or idx_s == g_s:
            return False
        st_s = plan.steps[idx_s]
        if (
            st_s.virtual
            and st_s.node.op == "add"
            and all(cf == (1, 1) for cf in st_s.node.attrs["coefficients"])
        ):
            terms: list[int] = []
            _flatten_unit_add(idx_s, terms)
            if terms.count(res_s) == 1 and terms.count(g_s) == 1:
                return all(
                    t in (res_s, g_s) or not _subtree_uses(t, {res_s, g_s}, reg_set)
                    for t in terms
                )
        for ch_s in st_s.inputs:
            if ch_s == res_s or ch_s == g_s:
                return False
            if plan.steps[ch_s].virtual and not _is_paired_add_only(
                ch_s, res_s, g_s, reg_set
            ):
                return False
        return True

    gemm_beta1_alias: dict[int, int] = {}  # g_step -> res_step
    reg_zero_inputs: dict[int, set[int]] = {}  # reg_id -> {res_step, ...}
    used_beta1_res: set[int] = set()
    for g_step in sorted(unbatched_gemm_steps):
        if (
            plan.steps[g_step].node.spec.dtype != "float32"
            or g_step in output_step_set
            or g_step in csr_hbm_keep
            or g_step in fp16_dyn_steps
        ):
            continue
        cons_g = all_consumers[g_step]
        if not cons_g:
            continue
        reg_ids_g = {
            step_to_region[c].region_id if c in step_to_region else -1 for c in cons_g
        }
        if len(reg_ids_g) != 1 or -1 in reg_ids_g:
            continue
        reg_c = node_regions[next(iter(reg_ids_g))]
        if reg_c is None or not reg_c.is_vec_ew:
            continue
        w_g = int(_sym_product(sym_shapes[g_step]).factor)
        if w_g != reg_c.vec_width:
            continue
        reg_c_set = set(reg_c.steps)
        # Candidate dying residual inputs to reg_c of the exact same (N, W) float32 shape.
        cand_res: set[int] = set()
        for s_c in reg_c.steps:
            for d_c in (s_c, *_collect_virtual_deps(plan, s_c)):
                for ch_c in plan.steps[d_c].inputs:
                    if (
                        not plan.steps[ch_c].virtual
                        and ch_c < g_step
                        and ch_c not in gemm_beta1_alias
                        and is_dynamic_step[ch_c]
                        and plan.steps[ch_c].node.op != "input"
                        and plan.steps[ch_c].node.spec.dtype == "float32"
                        and _sym_product(sym_shapes[ch_c])
                        == SymDim(reg_c.sym_name, w_g)
                        and ch_c not in output_step_set
                        and ch_c not in csr_hbm_keep
                        and ch_c not in fp16_dyn_steps
                        and ch_c not in used_beta1_res
                        and ch_c not in reg_c_set
                    ):
                        cand_res.add(ch_c)
        for res_s in sorted(cand_res):
            # Ensure res_s is dead after reg_c and never used between g_step and reg_c.
            if any(u >= g_step and u not in reg_c_set for u in all_consumers[res_s]):
                continue
            if all(
                _is_paired_add_only(s_c, res_s, g_step, reg_c_set)
                for s_c in (*reg_c.remat_steps, *reg_c.steps)
            ):
                gemm_beta1_alias[g_step] = res_s
                used_beta1_res.add(res_s)
                reg_zero_inputs.setdefault(reg_c.region_id, set()).add(res_s)
                break

    # 3e-ii. Generic FP16 Tensor Core GEMM-output storage for pure vec_ew consumers
    #        (e.g. MLP pre-activations z = X @ W saved across fwd SiLU -> bwd d_SiLU,
    #        and backward d_h gradients feeding vec_ew regions). Runs after 3e so
    #        beta=1.0 residual aliasing still eliminates buffers whenever possible,
    #        while all remaining FP16 GEMM outputs write CUDA_R_16F directly (halving
    #        HBM traffic and dynamic arena VRAM for wide MLPs across all architectures).
    # 3e-0. Trivial zero-add identity HBM aliasing across NodeLocal regions (lossless):
    #       When a NodeLocal external output is `add(0.0, x)` (or `add(x, 0.0)`) with
    #       unit coefficients and `x` is already an unmutated dynamic HBM tensor of the
    #       same shape/dtype, drop the redundant HBM write and alias `s` to `x`'s slot!
    #       Runs BEFORE FP16 saved-intermediate tagging so identity copies are aliased
    #       directly instead of written out in FP16.
    zero_add_alias: dict[int, int] = {}
    if enable_node_local_fusion:
        for r_idx_z, reg_z in enumerate(node_regions):
            if reg_z.is_vec_ew:
                continue
            z_set = set(reg_z.steps)
            drop_z: set[int] = set()
            for s in sorted(reg_z.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in gemm_beta1_alias
                    or s in used_beta1_res
                    or s in fp16_dyn_steps
                ):
                    continue
                st_s = plan.steps[s]
                if st_s.node.op != "add":
                    continue
                coeffs_z = tuple(st_s.node.attrs["coefficients"])
                x_cand: int | None = None
                if len(st_s.inputs) == 1 and coeffs_z == ((1, 1),):
                    x_cand = st_s.inputs[0]
                elif len(st_s.inputs) == 2 and coeffs_z == ((1, 1), (1, 1)):
                    i0, i1 = st_s.inputs
                    if i0 in uniform_constants and uniform_constants[i0] == (0, 1):
                        x_cand = i1
                    elif i1 in uniform_constants and uniform_constants[i1] == (0, 1):
                        x_cand = i0
                if (
                    x_cand is not None
                    and not plan.steps[x_cand].virtual
                    and x_cand not in z_set
                    and x_cand not in internal_smem_only
                    and x_cand not in gemm_beta1_alias
                    and x_cand not in used_beta1_res
                    and x_cand not in fp16_dyn_steps
                    and is_dynamic_step[x_cand]
                    and sym_shapes[x_cand] == sym_shapes[s]
                    and plan.steps[x_cand].node.spec.dtype == st_s.node.spec.dtype
                ):
                    zero_add_alias[s] = x_cand
                    drop_z.add(s)
            if drop_z:
                new_reg_z = _NodeLocalRegion(
                    region_id=reg_z.region_id,
                    steps=reg_z.steps,
                    external_outputs=reg_z.external_outputs - drop_z,
                    smem_offsets=reg_z.smem_offsets,
                    smem_floats=reg_z.smem_floats,
                    is_vec_ew=reg_z.is_vec_ew,
                    vec_width=reg_z.vec_width,
                    sym_name=reg_z.sym_name,
                    remat_steps=reg_z.remat_steps,
                    smem_aliases=reg_z.smem_aliases,
                    smem_inlines=reg_z.smem_inlines,
                )
                node_regions[r_idx_z] = new_reg_z
                for s_m in reg_z.steps:
                    step_to_region[s_m] = new_reg_z
                internal_smem_only.update(drop_z)

    if use_lowp_gemm:
        for g_step in sorted(gemm_steps):
            if (
                g_step in output_step_set
                or g_step in csr_hbm_keep
                or g_step in internal_smem_only
                or g_step in fp16_dyn_steps
                or g_step in gemm_beta1_alias
                or g_step in used_beta1_res
                or plan.steps[g_step].node.spec.dtype != "float32"
            ):
                continue
            ext_cons = all_consumers[g_step]
            if not ext_cons:
                continue
            sp_g = _sym_product(sym_shapes[g_step])
            if sp_g.sym is None:
                continue
            g_sym, g_w = sp_g.sym, int(sp_g.factor)
            if g_w < 32 or (g_w % 4) != 0:
                continue
            st_p = plan.steps[g_step]
            kind_p = str(st_p.gemm)
            sw_p = kind_p.startswith("direct-swap-")
            fl_p = kind_p.removeprefix("direct-swap-").removeprefix("direct-")
            ta_p = fl_p[0] == "T"
            a_p, b_p = (
                (st_p.inputs[1], st_p.inputs[0])
                if sw_p
                else (st_p.inputs[0], st_p.inputs[1])
            )
            bd_p, _, _, _ = _gemm_sym_dims(plan, g_step, sym_shapes)
            if bd_p.is_static and bd_p.factor == 1:
                if (
                    ta_p
                    or is_dynamic_step[b_p]
                    or b_p not in static_offsets
                    or not is_dynamic_step[a_p]
                ):
                    continue
            elif bd_p.is_static and bd_p.factor > 1:
                if (
                    is_dynamic_step[b_p]
                    or b_p not in static_offsets
                    or not is_dynamic_step[a_p]
                ):
                    continue
            else:
                if not (is_dynamic_step[a_p] and is_dynamic_step[b_p]):
                    continue
            if all(
                (rc := step_to_region.get(c)) is not None
                and rc.is_vec_ew
                and rc.sym_name == g_sym
                and rc.vec_width == g_w
                for c in ext_cons
            ):
                fp16_dyn_steps.add(g_step)

        # Store fused TileCrossGemmRegion outputs (Y, and saved Z / H) in compact
        # BF16/FP16 whenever every consumer supports lowp reads (vec_ew or
        # another TileCrossGemmRegion), halving HBM traffic across tile chains.
        for _tgr in tile_gemm_regions:
            for _ts in _tgr.hbm_output_steps:
                if (
                    _ts in output_step_set
                    or _ts in csr_hbm_keep
                    or _ts in internal_smem_only
                    or _ts in fp16_dyn_steps
                    or _ts in gemm_beta1_alias
                    or _ts in used_beta1_res
                    or plan.steps[_ts].node.spec.dtype != "float32"
                ):
                    continue
                _t_cons = all_consumers[_ts]
                if not _t_cons:
                    continue
                _sp_t = _sym_product(sym_shapes[_ts])
                if (
                    _sp_t.sym is None
                    or int(_sp_t.factor) < 32
                    or (int(_sp_t.factor) % 4) != 0
                ):
                    continue
                if all(
                    (
                        (rc := step_to_region.get(c)) is not None
                        and rc.is_vec_ew
                        and rc.sym_name == _sp_t.sym
                        and rc.vec_width == int(_sp_t.factor)
                    )
                    or (c in tile_gemm_by_anchor)
                    for c in _t_cons
                ):
                    fp16_dyn_steps.add(_ts)

        # Also store wide pure vec_ew outputs (e.g. z = X@W + b saved for backward
        # d_SiLU/d_GELU) in compact FP16 when all consumers are same-symbol/width
        # vec_ew regions, halving saved-activation VRAM and HBM traffic.
        for reg_p in node_regions:
            if (
                not reg_p.is_vec_ew
                or reg_p.vec_width < 16
                or (reg_p.vec_width % 4) != 0
            ):
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in internal_smem_only
                    or s in fp16_dyn_steps
                    or s in gemm_beta1_alias
                    or s in used_beta1_res
                    or plan.steps[s].node.spec.dtype != "float32"
                ):
                    continue
                ext_cons = all_consumers[s] - p_set
                if not ext_cons:
                    continue
                if all(
                    (
                        (rc := step_to_region.get(c)) is not None
                        and rc.is_vec_ew
                        and rc.sym_name == reg_p.sym_name
                        and rc.vec_width == reg_p.vec_width
                    )
                    or (c in tile_gemm_by_anchor)
                    for c in ext_cons
                ):
                    fp16_dyn_steps.add(s)

        # Extend compact FP16 saved-intermediate storage to cross-region SMEM
        # NodeLocal outputs (width >= 8) whose external consumers are all SMEM
        # NodeLocal regions (plus the fused FP16 MLP input X), halving cross-region
        # HBM bandwidth and keeping saved activations L2-resident on modern GPUs.
        for reg_p in node_regions:
            if reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in internal_smem_only
                    or s in fp16_dyn_steps
                    or s in gemm_beta1_alias
                    or s in used_beta1_res
                    or plan.steps[s].node.spec.dtype != "float32"
                ):
                    continue
                s_prod = _sym_product(sym_shapes[s])
                if s_prod.sym != reg_p.sym_name or int(s_prod.factor) < 8:
                    continue
                ext_cons = all_consumers[s] - p_set
                if not ext_cons:
                    continue
                if mlp_match is not None and s == mlp_match.x_step:
                    if all(
                        c == mlp_match.anchor_step
                        or (
                            (rc := step_to_region.get(c)) is not None
                            and not rc.is_vec_ew
                            and rc.sym_name == reg_p.sym_name
                        )
                        for c in ext_cons
                    ):
                        fp16_dyn_steps.add(s)
                    continue
                if all(
                    (rc := step_to_region.get(c)) is not None
                    and not rc.is_vec_ew
                    and rc.sym_name == reg_p.sym_name
                    for c in ext_cons
                ):
                    fp16_dyn_steps.add(s)

        # 3e-iii. Universal FP16 dynamic storage across ALL non-scatter TensorIR
        #         producers/consumers (SMEM NodeLocal, vec_ew, step_gen, coop_red,
        #         rscatter, and FP16 cuBLAS GEMMs). Because every device reader
        #         decodes `fp16_dyn_steps` via `__half2float(__ldg(...))`, any
        #         dynamic float32 buffer fed into >=1 FP16 GEMM (or emitted by an
        #         FP16 GEMM, or wide E-axis intermediate >= 64) can be stored ONCE
        #         as compact 2-byte __half, eliminating standalone cast_f32_to_f16
        #         launches and halving HBM bandwidth on deep multi-block graphs.
        raw_f32_required: set[int] = (
            set(output_step_set)
            | set(csr_hbm_keep)
            | set(internal_smem_only)
            | set(gemm_beta1_alias)
            | set(used_beta1_res)
            | set(zero_add_alias)
            | set(zero_add_alias.values())
        )
        for rd_i, (rd_x, _, _, _) in row_dot_info.items():
            raw_f32_required.add(rd_i)
            raw_f32_required.add(rd_x)
        if mlp_match is not None:
            for ms in mlp_hbm_keep:
                if ms != mlp_match.x_step:
                    raw_f32_required.add(ms)
            if mlp_match.e_bias_step is not None:
                raw_f32_required.add(mlp_match.e_bias_step)
        for st_ex in plan.steps:
            if st_ex.node.op in _STANDALONE_EXTRA_OPS:
                raw_f32_required.update(st_ex.inputs)
        # Dynamic-axis reductions use atomicAdd into float* output buffers.
        for s_rd_chk, st_rd_chk in enumerate(plan.steps):
            if st_rd_chk.node.op == "reduce" and st_rd_chk.inputs:
                red_ax_chk = tuple(st_rd_chk.node.attrs["axes"])
                src_sh_chk = sym_shapes[st_rd_chk.inputs[0]]
                if any(not src_sh_chk[ax].is_static for ax in red_ax_chk):
                    raw_f32_required.add(s_rd_chk)
        fp16_gemm_outputs_elig: set[int] = set()
        fp16_gemm_inputs_elig: dict[int, set[int]] = {}
        for g_step in sorted(gemm_steps):
            st_g = plan.steps[g_step]
            if st_g.node.spec.dtype != "float32":
                continue
            kind_g = str(st_g.gemm)
            sw_g = kind_g.startswith("direct-swap-")
            fl_g = kind_g.removeprefix("direct-swap-").removeprefix("direct-")
            ta_g = fl_g[0] == "T"
            a_g, b_g = (
                (st_g.inputs[1], st_g.inputs[0])
                if sw_g
                else (st_g.inputs[0], st_g.inputs[1])
            )
            bd_g, md_g, nd_g, kd_g = _gemm_sym_dims(plan, g_step, sym_shapes)
            if sw_g:
                md_g, nd_g = nd_g, md_g
            tb_g = fl_g[1] == "T"
            if bd_g.is_static and bd_g.factor == 1:
                if not kd_g.is_static:
                    m_gv, n_gv = int(md_g.factor), int(nd_g.factor)
                    can_lowp_dk = (is_dynamic_step[a_g] and is_dynamic_step[b_g]) or (
                        ta_g
                        and not tb_g
                        and m_gv <= 128
                        and n_gv <= 128
                        and (m_gv * n_gv) <= 8192
                    )
                    if can_lowp_dk:
                        if a_g in concat_gemm_elided:
                            for sub_a, _, _ in concat_gemm_elided[a_g]:
                                fp16_gemm_inputs_elig.setdefault(sub_a, set()).add(
                                    g_step
                                )
                        elif is_dynamic_step[a_g]:
                            fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                        if b_g in concat_gemm_elided:
                            for sub_b, _, _ in concat_gemm_elided[b_g]:
                                fp16_gemm_inputs_elig.setdefault(sub_b, set()).add(
                                    g_step
                                )
                        elif is_dynamic_step[b_g]:
                            fp16_gemm_inputs_elig.setdefault(b_g, set()).add(g_step)
                        raw_f32_required.add(g_step)
                    else:
                        raw_f32_required.update((a_g, b_g, g_step))
                else:
                    is_f16_g = (
                        not ta_g
                        and not is_dynamic_step[b_g]
                        and b_g not in node_invariant_widths
                        and b_g in static_offsets
                        and is_dynamic_step[a_g]
                    )
                    if is_f16_g:
                        if a_g in concat_gemm_elided:
                            for sub_a, _, _ in concat_gemm_elided[a_g]:
                                fp16_gemm_inputs_elig.setdefault(sub_a, set()).add(
                                    g_step
                                )
                        elif a_g in slice_gemm_elided:
                            fp16_gemm_inputs_elig.setdefault(
                                slice_gemm_elided[a_g][0], set()
                            ).add(g_step)
                        else:
                            fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                        fp16_gemm_outputs_elig.add(g_step)
                    else:
                        raw_f32_required.update((a_g, b_g, g_step))
            elif bd_g.is_static and bd_g.factor > 1:
                if not kd_g.is_static:
                    b_gv = int(bd_g.factor)
                    m_gv, n_gv = int(md_g.factor), int(nd_g.factor)
                    can_lowp_dk_b = (is_dynamic_step[a_g] and is_dynamic_step[b_g]) or (
                        ta_g
                        and not tb_g
                        and m_gv <= 128
                        and n_gv <= 128
                        and (m_gv * n_gv) <= 8192
                        and b_gv * ((m_gv + 63) // 64) * ((n_gv + 63) // 64) <= 64
                    )
                    if can_lowp_dk_b:
                        if is_dynamic_step[a_g]:
                            fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                        if is_dynamic_step[b_g]:
                            fp16_gemm_inputs_elig.setdefault(b_g, set()).add(g_step)
                        raw_f32_required.add(g_step)
                    else:
                        raw_f32_required.update((a_g, b_g, g_step))
                else:
                    is_f16_g = (
                        not is_dynamic_step[b_g]
                        and (
                            b_g not in mutable_static_steps
                            or plan.steps[b_g].node.op == "input"
                        )
                        and b_g not in node_invariant_widths
                        and b_g in static_offsets
                        and is_dynamic_step[a_g]
                    )
                    if is_f16_g:
                        fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                        fp16_gemm_outputs_elig.add(g_step)
                    else:
                        raw_f32_required.update((a_g, b_g, g_step))
            else:
                is_f16_g = (is_dynamic_step[a_g] or a_g in node_invariant_widths) and (
                    is_dynamic_step[b_g] or b_g in node_invariant_widths
                )
                if is_f16_g:
                    if is_dynamic_step[a_g]:
                        fp16_gemm_inputs_elig.setdefault(a_g, set()).add(g_step)
                    if is_dynamic_step[b_g]:
                        fp16_gemm_inputs_elig.setdefault(b_g, set()).add(g_step)
                    fp16_gemm_outputs_elig.add(g_step)
                else:
                    raw_f32_required.update((a_g, b_g, g_step))
        for b_i, bbg in sorted(broadcast_batched_gemms.items()):
            if plan.steps[b_i].node.spec.dtype != "float32":
                continue
            b_elig = (
                bbg.a_batched
                and is_dynamic_step[bbg.a_step]
                and not is_dynamic_step[bbg.b_step]
                and (
                    bbg.b_step not in mutable_static_steps
                    or plan.steps[bbg.b_step].node.op == "input"
                )
                and bbg.b_step in static_offsets
            ) or (
                bbg.b_batched
                and is_dynamic_step[bbg.b_step]
                and not is_dynamic_step[bbg.a_step]
                and (
                    bbg.a_step not in mutable_static_steps
                    or plan.steps[bbg.a_step].node.op == "input"
                )
                and bbg.a_step in static_offsets
            )
            if b_elig:
                dyn_in = bbg.a_step if bbg.a_batched else bbg.b_step
                fp16_gemm_inputs_elig.setdefault(dyn_in, set()).add(b_i)
                fp16_gemm_outputs_elig.add(b_i)
            else:
                raw_f32_required.update((bbg.a_step, bbg.b_step, b_i))
        for r_i, rgg in sorted(run_grouped_gemms.items()):
            if plan.steps[r_i].node.spec.dtype != "float32":
                continue
            r_elig = is_dynamic_step[rgg.a_step] and (
                rgg.w_step in mutable_static_steps
                or (not is_dynamic_step[rgg.w_step] and rgg.w_step in static_offsets)
            )
            if r_elig:
                fp16_gemm_inputs_elig.setdefault(rgg.a_step, set()).add(r_i)
                fp16_gemm_outputs_elig.add(r_i)
            else:
                raw_f32_required.update((rgg.a_step, r_i))

        non_f16_producer_ops = frozenset(
            (
                "input",
                "constant",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
                "runtime_cartesian_scatter_add",
                "runtime_segment_sum",
                "runtime_segment_broadcast",
                "cubic_spline_1d",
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
        # Identify wide node-axis tensors (`N`, width >= 64) gathered across a
        # larger dynamic symbol (`E`) via `runtime_indexed_select`; storing them
        # in lowp halves cross-axis gather bandwidth without affecting scalar or
        # coordinate precision.
        wide_cross_gather_srcs: set[int] = set()
        for _g_idx, _g_st in enumerate(plan.steps):
            if _g_st.node.op == "runtime_indexed_select" and _g_st.inputs:
                _src_g = _g_st.inputs[0]
                while plan.steps[_src_g].virtual and plan.steps[_src_g].node.op in (
                    "reshape",
                    "stop_gradient",
                ):
                    _src_g = plan.steps[_src_g].inputs[0]
                _sp_src = _sym_product(sym_shapes[_src_g])
                _sp_dst = _sym_product(sym_shapes[_g_idx])
                if (
                    _sp_src.sym is not None
                    and _sp_dst.sym is not None
                    and _sp_src.sym != _sp_dst.sym
                    and int(_sp_src.factor) >= 64
                    and (int(_sp_src.factor) % 4) == 0
                ):
                    wide_cross_gather_srcs.add(_src_g)
        sorted_gemms_3e = sorted(gemm_steps)
        prev_gemm_of_3e: dict[int, int] = {
            g_s: (sorted_gemms_3e[pos - 1] if pos > 0 else -1)
            for pos, g_s in enumerate(sorted_gemms_3e)
        }
        claimed_fused_regs_3e: set[int] = set()
        for s_cand in range(len(plan.steps)):
            st_c = plan.steps[s_cand]
            if (
                st_c.virtual
                or not is_dynamic_step[s_cand]
                or s_cand in raw_f32_required
                or s_cand in fp16_dyn_steps
                or s_cand in uniform_constants
                or s_cand in csr_absorbed
                or s_cand in mlp_absorbed
                or (
                    s_cand in tile_gemm_absorbed
                    and not (
                        bool(mutable_static_steps) and s_cand in tile_gemm_hbm_keep
                    )
                )
                or st_c.node.spec.dtype != "float32"
                or st_c.node.op in non_f16_producer_ops
            ):
                continue
            sp_c = _sym_product(sym_shapes[s_cand])
            if sp_c.sym is None:
                continue
            w_c = int(sp_c.factor)
            if w_c < 8:
                continue
            # Also exclude steps whose virtual inputs include a spline or scatter
            # (keep spline evaluations FP32 for exact smooth force derivatives).
            if any(
                plan.steps[d].node.op == "cubic_spline_1d"
                for d in _collect_virtual_deps(plan, s_cand)
            ):
                continue
            reg_c = step_to_region.get(s_cand)
            ext_cons_c = all_consumers[s_cand] - (
                set(reg_c.steps) if reg_c is not None else set()
            )
            if not ext_cons_c:
                continue
            # Never truncate scalar reductions or external outputs.
            if any(u < 0 for u in ext_cons_c):
                continue
            g_uses_c = fp16_gemm_inputs_elig.get(s_cand, set())
            # Keep single-consumer unbatched GEMM on zero-slot fused_fp16_reg_step
            # ONLY when Pass 6b will actually accept it (no intervening GEMM and
            # region not already claimed by another GEMM output); otherwise store
            # directly in fp16_dyn_steps to eliminate standalone cast_f32_to_f16_vec.
            if (
                reg_c is not None
                and len(g_uses_c) == 1
                and ext_cons_c == g_uses_c
                and next(iter(g_uses_c)) in unbatched_gemm_steps
                and prev_gemm_of_3e[next(iter(g_uses_c))] <= reg_c.steps[0]
                and reg_c.region_id not in claimed_fused_regs_3e
            ):
                claimed_fused_regs_3e.add(reg_c.region_id)
                continue
            is_gemm_in = bool(g_uses_c)
            is_gemm_out = (
                s_cand in fp16_gemm_outputs_elig and w_c >= 16 and (w_c % 4 == 0)
            )
            is_wide_edge_act = sp_c.sym == "E" and w_c >= 16 and (w_c % 4 == 0)
            is_wide_cross_gather = s_cand in wide_cross_gather_srcs
            if is_gemm_in or is_gemm_out or is_wide_edge_act or is_wide_cross_gather:
                fp16_dyn_steps.add(s_cand)
                if g_uses_c:
                    fp16_dyn_gemms.update(g_uses_c)

        # Propagate low-precision storage backward one hop to ultra-wide dynamic
        # intermediates (W >= 256, W % 4 == 0, e.g. padded scatter/concat views
        # on node-axis tensors) whose external consumers are all already stored
        # in low precision, halving HBM traffic without extra rounding loss.
        for s_cand, st_c in enumerate(plan.steps):
            if (
                st_c.virtual
                or not is_dynamic_step[s_cand]
                or s_cand in fp16_dyn_steps
                or s_cand in raw_f32_required
                or st_c.node.spec.dtype != "float32"
                or st_c.node.op in non_f16_producer_ops
            ):
                continue
            sp_c = _sym_product(sym_shapes[s_cand])
            if sp_c.sym is None:
                continue
            w_c = int(sp_c.factor)
            if w_c < 256 or (w_c % 4) != 0:
                continue
            if any(
                plan.steps[d].node.op == "cubic_spline_1d"
                for d in _collect_virtual_deps(plan, s_cand)
            ):
                continue
            reg_c = step_to_region.get(s_cand)
            ext_cons_c = all_consumers[s_cand] - (
                set(reg_c.steps) if reg_c is not None else set()
            )
            if not ext_cons_c or any(u < 0 for u in ext_cons_c):
                continue
            if all(u in fp16_dyn_steps for u in ext_cons_c):
                fp16_dyn_steps.add(s_cand)

    # 3f. Identify topology-invariant steps depending ONLY on `dst_type` (+ static weights),
    #     so they execute ONCE per neighbor rebuild (gqc_cuda_topo_eval) instead of every step!
    dst_type_step: int | None = None
    for inp_i in plan.inputs:
        if plan.steps[inp_i].node.attrs.get("name") == "dst_type":
            dst_type_step = inp_i
            break
    topo_invariant_steps: set[int] = set()
    if dst_type_step is not None:
        for i, st in enumerate(plan.steps):
            if (
                st.virtual
                or not is_dynamic_step[i]
                or st.node.op in ("input", "constant")
                or i in uniform_constants
                or i in csr_absorbed
                or i in gemm_steps
                or i in row_dot_info
                or i in step_to_region
                or i in output_step_set
            ):
                continue
            if st.node.op == "reduce" and not sym_shapes[i]:
                continue
            dyn_deps: set[int] = set()
            has_mutable_static_dep = False
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual:
                        if is_dynamic_step[ch]:
                            dyn_deps.add(ch)
                        elif depends_on_runtime_input[ch] or (
                            plan.steps[ch].node.op not in ("input", "constant")
                            and depends_on_dyn_input[ch]
                        ):
                            # Static-shape runtime inputs (e.g. trainable parameters
                            # such as type_emb), expressions derived from them, and
                            # computed static steps not hoisted to load_time_stmts
                            # are evaluated in cuda_eval (after cuda_topo_eval), so
                            # dependents must never be hoisted into cuda_topo_eval.
                            has_mutable_static_dep = True
                            break
                if has_mutable_static_dep:
                    break
            if (
                not has_mutable_static_dep
                and dyn_deps
                and dyn_deps.issubset({dst_type_step, *topo_invariant_steps})
            ):
                topo_invariant_steps.add(i)

    # 3g. Pass 4A (Interleaved-Batch Strided Batched GEMM):
    #     Multi-head attention and equivariant/spherical-channel layers store
    #     activations in interleaved layout `(M, B, K)` (or `(M, B, 1, K)`) and
    #     wrap batched linear projections in `transpose -> reshape -> GEMM ->
    #     reshape -> transpose`. Because `cublasGemmStridedBatchedEx` natively
    #     supports strided batch matrices (`lda = B*K, strideA = K` and
    #     `ldc = B*N, strideC = N`), we elide both pre-GEMM and post-GEMM
    #     transpose+reshape kernels and run cuBLAS directly on `(M, B, *)`!
    def _non_unit_dims(
        sh: tuple[SymDim, ...],
    ) -> list[tuple[int, SymDim]]:
        return [
            (ax, d) for ax, d in enumerate(sh) if not (d.is_static and d.factor == 1)
        ]

    def _match_interleaved_in(
        in_step: int, b_cnt: int, dyn_dim: SymDim, trail_k: int
    ) -> tuple[int, tuple[int, ...]] | None:
        """Match optional reshape + transpose converting (dyn_dim, B, trail_k) -> (B, dyn_dim, trail_k)."""
        elidable: list[int] = []
        cur = in_step
        if (
            plan.steps[cur].node.op == "reshape"
            and len(plan.steps[cur].inputs) == 1
            and cur not in output_step_set
            and cur not in step_to_region
            and cur not in csr_absorbed
            and cur not in bss_absorbed
            and cur not in mlp_absorbed
            and cur not in tile_gemm_absorbed
            and cur not in topo_invariant_steps
            and cur not in zero_add_alias
            and cur not in gemm_beta1_alias
        ):
            elidable.append(cur)
            cur = plan.steps[cur].inputs[0]
        if (
            (plan.steps[cur].virtual and not elidable)
            or plan.steps[cur].node.op != "transpose"
            or len(plan.steps[cur].inputs) != 1
            or cur in output_step_set
            or cur in step_to_region
            or cur in csr_absorbed
            or cur in bss_absorbed
            or cur in mlp_absorbed
            or cur in tile_gemm_absorbed
            or cur in topo_invariant_steps
            or cur in zero_add_alias
            or cur in gemm_beta1_alias
        ):
            return None
        tr_src = plan.steps[cur].inputs[0]
        if (
            plan.steps[tr_src].virtual
            or not is_dynamic_step[tr_src]
            or tr_src in internal_smem_only
            or tr_src in concat_gemm_elided
            or tr_src in csr_absorbed
            or tr_src in mlp_absorbed
            or (tr_src in tile_gemm_absorbed and tr_src not in tile_gemm_hbm_keep)
            or plan.steps[tr_src].node.spec.dtype != plan.steps[in_step].node.spec.dtype
        ):
            return None
        src_nu = _non_unit_dims(sym_shapes[tr_src])
        out_nu = _non_unit_dims(sym_shapes[cur])
        if len(src_nu) != 3 or len(out_nu) != 3:
            return None
        (ax_m, d_m), (ax_b, d_b), (ax_k, d_k) = src_nu
        if not (
            d_m == dyn_dim
            and d_b == SymDim(None, b_cnt)
            and d_k == SymDim(None, trail_k)
        ):
            return None
        perm = tuple(int(a) for a in plan.steps[cur].node.attrs["axes"])
        out_src_axes = [perm[ax] for ax, _ in out_nu]
        if out_src_axes != [ax_b, ax_m, ax_k]:
            return None
        elidable.append(cur)
        return tr_src, tuple(elidable)

    def _match_interleaved_out(
        g_step: int, b_cnt: int, dyn_dim: SymDim, trail_n: int
    ) -> tuple[int, tuple[int, ...]] | None:
        """Match single-consumer optional reshape + transpose converting (B, dyn_dim, trail_n) -> (dyn_dim, B, trail_n)."""
        if (
            g_step in output_step_set
            or g_step in gemm_beta1_alias
            or g_step in csr_hbm_keep
            or g_step in mlp_hbm_keep
            or g_step in tile_gemm_hbm_keep
        ):
            return None
        cons = all_consumers[g_step]
        if len(cons) != 1:
            return None
        nxt = next(iter(cons))
        elidable: list[int] = []
        if (
            plan.steps[nxt].node.op == "reshape"
            and len(plan.steps[nxt].inputs) == 1
            and plan.steps[nxt].inputs[0] == g_step
            and nxt not in output_step_set
            and nxt not in step_to_region
            and nxt not in csr_absorbed
            and nxt not in bss_absorbed
            and nxt not in mlp_absorbed
            and nxt not in tile_gemm_absorbed
            and nxt not in topo_invariant_steps
            and nxt not in zero_add_alias
            and nxt not in gemm_beta1_alias
        ):
            elidable.append(nxt)
            cons2 = all_consumers[nxt]
            if len(cons2) != 1:
                return None
            tr_out = next(iter(cons2))
        else:
            tr_out = nxt
        if (
            tr_out < 0
            or plan.steps[tr_out].virtual
            or plan.steps[tr_out].node.op != "transpose"
            or len(plan.steps[tr_out].inputs) != 1
            or tr_out in step_to_region
            or tr_out in csr_absorbed
            or tr_out in bss_absorbed
            or tr_out in mlp_absorbed
            or tr_out in tile_gemm_absorbed
            or tr_out in topo_invariant_steps
            or tr_out in zero_add_alias
            or tr_out in gemm_beta1_alias
            or tr_out in concat_gemm_elided
            or tr_out in internal_smem_only
            or not is_dynamic_step[tr_out]
            or plan.steps[tr_out].node.spec.dtype != plan.steps[g_step].node.spec.dtype
        ):
            return None
        in_of_tr = plan.steps[tr_out].inputs[0]
        expected_prev = elidable[-1] if elidable else g_step
        if in_of_tr != expected_prev:
            # Allow a single virtual zero-copy reshape between g_step and tr_out
            # (all_consumers skips virtual steps and links g_step -> tr_out directly).
            if (
                plan.steps[in_of_tr].virtual
                and plan.steps[in_of_tr].node.op == "reshape"
                and len(plan.steps[in_of_tr].inputs) == 1
                and plan.steps[in_of_tr].inputs[0] == expected_prev
            ):
                pass
            else:
                return None
        in_nu = _non_unit_dims(sym_shapes[in_of_tr])
        out_nu = _non_unit_dims(sym_shapes[tr_out])
        if len(in_nu) != 3 or len(out_nu) != 3:
            return None
        (ax_b, d_b), (ax_m, d_m), (ax_n, d_n) = in_nu
        if not (
            d_b == SymDim(None, b_cnt)
            and d_m == dyn_dim
            and d_n == SymDim(None, trail_n)
        ):
            return None
        perm = tuple(int(a) for a in plan.steps[tr_out].node.attrs["axes"])
        out_src_axes = [perm[ax] for ax, _ in out_nu]
        if out_src_axes != [ax_m, ax_b, ax_n]:
            return None
        elidable.append(tr_out)
        return tr_out, tuple(elidable)

    interleaved_a_src: dict[int, int] = {}  # gemm_step -> interleaved a_src
    interleaved_b_src: dict[int, int] = {}  # gemm_step -> interleaved b_src (Case 2b)
    interleaved_c_alias: dict[int, int] = {}  # gemm_step -> tr_out_step (Case 2)
    interleaved_batched_elided: set[int] = set()
    _interleaved_in_candidates: dict[
        int, set[int]
    ] = {}  # step -> gemm consumers satisfied
    _interleaved_in_chain: dict[int, tuple[int, ...]] = {}
    for _gi in sorted(gemm_steps):
        if (
            _gi in broadcast_batched_gemms
            or _gi in run_grouped_gemms
            or _gi in step_to_region
            or _gi in csr_absorbed
            or _gi in mlp_absorbed
            or _gi in tile_gemm_absorbed
            or _gi in bss_absorbed
            or plan.steps[_gi].virtual
        ):
            continue
        _bd, _md, _nd, _kd = _gemm_sym_dims(plan, _gi, sym_shapes)
        if not (_bd.is_static and _bd.factor > 1):
            continue
        _kind = str(plan.steps[_gi].gemm)
        _swapped = _kind.startswith("direct-swap-")
        _flags = _kind.removeprefix("direct-swap-").removeprefix("direct-")
        _ta = _flags[0] == "T"
        _tb = _flags[1] == "T"
        _as, _bs = (
            (plan.steps[_gi].inputs[1], plan.steps[_gi].inputs[0])
            if _swapped
            else (plan.steps[_gi].inputs[0], plan.steps[_gi].inputs[1])
        )
        if _swapped:
            _md, _nd = _nd, _md
        _b_cnt = int(_bd.factor)
        if (
            not _md.is_static
            and _nd.is_static
            and _kd.is_static
            and not _ta
            and _as not in concat_gemm_elided
        ):
            # Case 2: B>1 static, dynamic M, static N & K, A non-transposed.
            _ma = _match_interleaved_in(_as, _b_cnt, _md, int(_kd.factor))
            if _ma is not None:
                _a_src_i, _a_elid = _ma
                interleaved_a_src[_gi] = _a_src_i
                for _es in _a_elid:
                    _interleaved_in_candidates.setdefault(_es, set()).add(_gi)
                    _interleaved_in_chain[_es] = _a_elid
            _mc = _match_interleaved_out(_gi, _b_cnt, _md, int(_nd.factor))
            if _mc is not None:
                _tr_out_i, _c_elid = _mc
                interleaved_c_alias[_gi] = _tr_out_i
                interleaved_batched_elided.update(_c_elid)
        elif (
            not _kd.is_static
            and _md.is_static
            and _nd.is_static
            and _ta
            and not _tb
            and _as not in concat_gemm_elided
            and _bs not in concat_gemm_elided
        ):
            # Case 2b: B>1 static, dynamic K, static M & N, A^T @ B.
            _ma2 = _match_interleaved_in(_as, _b_cnt, _kd, int(_md.factor))
            if _ma2 is not None:
                _a_src_i, _a_elid = _ma2
                interleaved_a_src[_gi] = _a_src_i
                for _es in _a_elid:
                    _interleaved_in_candidates.setdefault(_es, set()).add(_gi)
                    _interleaved_in_chain[_es] = _a_elid
            _mb2 = _match_interleaved_in(_bs, _b_cnt, _kd, int(_nd.factor))
            if _mb2 is not None:
                _b_src_i, _b_elid = _mb2
                interleaved_b_src[_gi] = _b_src_i
                for _es in _b_elid:
                    _interleaved_in_candidates.setdefault(_es, set()).add(_gi)
                    _interleaved_in_chain[_es] = _b_elid
    # Elide an input reshape/transpose step iff ALL of its consumers are satisfied
    # (either eligible interleaved GEMMs or already-elided downstream reshapes).
    _changed_il = True
    while _changed_il:
        _changed_il = False
        for _es, _gs in list(_interleaved_in_candidates.items()):
            if _es in interleaved_batched_elided:
                continue
            _cons_es = all_consumers[_es]
            if not _cons_es and plan.steps[_es].virtual:
                interleaved_batched_elided.add(_es)
                _changed_il = True
            elif _cons_es and _cons_es.issubset(_gs | interleaved_batched_elided):
                interleaved_batched_elided.add(_es)
                _changed_il = True

    # 3g. NodeLocal -> ScatterAdd epilogue fusion:
    #     When a non-vec_ew NodeLocal output u (float32, shape (sym, W) with
    #     W >= 32 and W % 32 == 0) is consumed exclusively by one or more
    #     runtime_indexed_scatter_add(axes=(0,), reduce="sum") ops along the
    #     same symbol whose index maps are causally available before the region,
    #     accumulate directly into the scatter destination(s) inside the
    #     NodeLocal kernel (using 8-warp block reduction when sorted and
    #     coalesced warp atomicAdd when unsorted). Eliminates both the (sym, W)
    #     HBM intermediate buffer and 1-2 standalone scatter kernel launches.
    nl_scatter_epilogue: dict[int, list[tuple[int, int, int, int]]] = {}
    nl_scatter_by_reg: dict[int, list[tuple[int, int, int, int, int]]] = {}
    nl_scatter_absorbed: set[int] = set()
    nl_scatter_elided_outputs: set[int] = set()
    if enable_node_local_fusion:
        # Promote standalone 1-step wide pointwise producers (W >= 64, W % 32 == 0)
        # whose sole external consumers are runtime_indexed_scatter_add(axes=(0,),
        # reduce="sum") ops on the same symbol into single-step NodeLocal regions
        # so pass 3g fuses them directly with their scatter(s) and eliminates the
        # entire (sym, W) HBM intermediate buffer.
        _existing_nl_steps = {s for r in node_regions for s in r.steps}
        _next_nl_rid = max((r.region_id for r in node_regions), default=-1) + 1
        _PROMOTE_1STEP_OPS = frozenset(
            {
                "add",
                "subtract",
                "multiply",
                "divide",
                "safe_divide",
                "neg",
                "abs",
                "square",
                "sqrt",
                "rsqrt",
                "exp",
                "log",
                "tanh",
                "sigmoid",
                "silu",
                "where",
                "maximum",
                "minimum",
                "concat",
                "slice",
            }
        )
        for _p1_i, _p1_st in enumerate(plan.steps):
            if (
                _p1_st.virtual
                or _p1_i in _existing_nl_steps
                or _p1_i in uniform_constants
                or _p1_i in gemm_steps
                or _p1_i in all_gemm_steps
                or _p1_i in csr_absorbed
                or _p1_i in bss_absorbed
                or _p1_i in mlp_absorbed
                or _p1_i in tile_gemm_absorbed
                or _p1_i in support_elided_steps
                or _p1_i in output_step_set
                or _p1_i in force_materialize_steps
                or _p1_i in csr_hbm_keep
                or _p1_i in topo_invariant_steps
                or _p1_i in gemm_beta1_alias
                or _p1_i in zero_add_alias
                or _p1_i in concat_gemm_elided
                or _p1_i in slice_gemm_elided
                or _p1_i in interleaved_batched_elided
                or not is_dynamic_step[_p1_i]
                or _p1_st.node.op not in _PROMOTE_1STEP_OPS
                or _p1_st.node.spec.dtype != "float32"
            ):
                continue
            _p1_sh = sym_shapes[_p1_i]
            if not (
                _p1_sh
                and _p1_sh[0].sym is not None
                and int(_p1_sh[0].factor) == 1
                and all(d.is_static for d in _p1_sh[1:])
            ):
                continue
            _p1_w = int(_sym_product(_p1_sh).factor)
            if _p1_w < 64 or (_p1_w % 32) != 0:
                continue
            _p1_cons = all_consumers[_p1_i]
            if not _p1_cons or not all(
                c >= 0
                and plan.steps[c].node.op == "runtime_indexed_scatter_add"
                and plan.steps[c].node.attrs.get("reduce", "sum") == "sum"
                and tuple(plan.steps[c].node.attrs.get("axes", ())) == (0,)
                for c in _p1_cons
            ):
                continue
            _new_reg_p1 = _NodeLocalRegion(
                region_id=_next_nl_rid,
                steps=(_p1_i,),
                external_outputs=frozenset((_p1_i,)),
                smem_offsets={},
                smem_floats=0,
                is_vec_ew=False,
                vec_width=0,
                sym_name=_p1_sh[0].sym,
            )
            node_regions.append(_new_reg_p1)
            step_to_region[_p1_i] = _new_reg_p1
            _existing_nl_steps.add(_p1_i)
            _next_nl_rid += 1
        node_regions.sort(key=lambda r: r.steps[0])

    if enable_node_local_fusion and node_regions:
        _nl_step_to_reg_sc = {s: r for r in node_regions for s in r.steps}
        for _reg_sc in node_regions:
            if (
                _reg_sc.is_vec_ew
                or _reg_sc.region_id in fused_dot_by_reg
                or _reg_sc.region_id in fused_dot_epilogue
                or any(s in inline_mma_absorbed for s in _reg_sc.steps)
            ):
                continue
            _r_set_sc = set(_reg_sc.steps)
            _r_first_sc = _reg_sc.steps[0]
            _reg_fused_list: list[tuple[int, int, int, int, int]] = []
            for _u_sc in sorted(_reg_sc.external_outputs):
                if (
                    _u_sc in output_step_set
                    or _u_sc in force_materialize_steps
                    or _u_sc in csr_hbm_keep
                    or _u_sc in internal_smem_only
                    or _u_sc in gemm_beta1_alias
                    or _u_sc in zero_add_alias
                    or _u_sc in concat_gemm_elided
                    or _u_sc in slice_gemm_elided
                    or _u_sc in interleaved_batched_elided
                    or _u_sc in support_elided_steps
                    or _u_sc in topo_invariant_steps
                ):
                    continue
                _u_st = plan.steps[_u_sc]
                if _u_st.node.spec.dtype != "float32" or not is_dynamic_step[_u_sc]:
                    continue
                _u_sh = sym_shapes[_u_sc]
                if not (
                    _u_sh
                    and _u_sh[0] == SymDim(_reg_sc.sym_name, 1)
                    and all(d.is_static for d in _u_sh[1:])
                ):
                    continue
                _u_w = int(_sym_product(_u_sh).factor)
                if _u_w < 32 or (_u_w % 32) != 0:
                    continue
                _ext_cons_u = [c for c in all_consumers[_u_sc] if c not in _r_set_sc]
                if not _ext_cons_u:
                    continue
                _matched_scs: list[tuple[int, int, int, int]] = []
                _all_sc_ok = True
                for _sc_i in sorted(_ext_cons_u):
                    if (
                        _sc_i < 0
                        or _sc_i in nl_scatter_absorbed
                        or _sc_i in csr_absorbed
                        or _sc_i in bss_absorbed
                        or _sc_i in mlp_absorbed
                        or _sc_i in tile_gemm_absorbed
                        or _sc_i in support_elided_steps
                        or not is_dynamic_step[_sc_i]
                    ):
                        _all_sc_ok = False
                        break
                    _sc_st = plan.steps[_sc_i]
                    _sc_nd = _sc_st.node
                    if (
                        _sc_nd.op != "runtime_indexed_scatter_add"
                        or _sc_nd.attrs.get("reduce", "sum") != "sum"
                        or tuple(_sc_nd.attrs.get("axes", ())) != (0,)
                        or _sc_nd.spec.dtype != "float32"
                        or len(_sc_st.inputs) != 2
                    ):
                        _all_sc_ok = False
                        break
                    _src_sc, _map_sc = _sc_st.inputs
                    # Unwrap virtual reshape/stop_gradient views preserving flat layout.
                    _cur_src = _src_sc
                    while (
                        plan.steps[_cur_src].virtual
                        and plan.steps[_cur_src].node.op in ("reshape", "stop_gradient")
                        and len(plan.steps[_cur_src].inputs) == 1
                    ):
                        _cur_src = plan.steps[_cur_src].inputs[0]
                    if _cur_src != _u_sc:
                        _all_sc_ok = False
                        break
                    _src_sh = sym_shapes[_src_sc]
                    _dst_sh = sym_shapes[_sc_i]
                    if not (
                        _src_sh
                        and _src_sh[0] == SymDim(_reg_sc.sym_name, 1)
                        and all(d.is_static for d in _src_sh[1:])
                        and int(_sym_product(_src_sh).factor) == _u_w
                        and _dst_sh
                        and _dst_sh[0].sym is not None
                        and int(_dst_sh[0].factor) == 1
                        and _dst_sh[0].sym != _reg_sc.sym_name
                        and all(d.is_static for d in _dst_sh[1:])
                        and int(_sym_product(_dst_sh).factor) == _u_w
                    ):
                        _all_sc_ok = False
                        break
                    _cur_map = _map_sc
                    while (
                        plan.steps[_cur_map].virtual
                        and plan.steps[_cur_map].node.op in ("reshape", "stop_gradient")
                        and len(plan.steps[_cur_map].inputs) == 1
                    ):
                        _cur_map = plan.steps[_cur_map].inputs[0]
                    _m_st = plan.steps[_cur_map]
                    if (
                        _m_st.virtual
                        or not is_dynamic_step[_cur_map]
                        or _m_st.node.spec.dtype not in ("int64", "int32")
                        or sym_shapes[_cur_map] != (SymDim(_reg_sc.sym_name, 1),)
                    ):
                        _all_sc_ok = False
                        break
                    # Causal availability check: index map must already exist before reg launches.
                    if _m_st.node.op != "input":
                        if (
                            _cur_map >= _r_first_sc
                            or _cur_map in csr_absorbed
                            or _cur_map in bss_absorbed
                            or _cur_map in mlp_absorbed
                            or _cur_map in tile_gemm_absorbed
                            or (
                                _cur_map in _nl_step_to_reg_sc
                                and _nl_step_to_reg_sc[_cur_map].steps[0] >= _r_first_sc
                            )
                        ):
                            _all_sc_ok = False
                            break
                    _dst_sid_sc = sym_ids[_dst_sh[0].sym]
                    _matched_scs.append((_sc_i, _cur_map, _dst_sid_sc, _u_w))
                if _all_sc_ok and _matched_scs:
                    nl_scatter_epilogue[_u_sc] = _matched_scs
                    nl_scatter_elided_outputs.add(_u_sc)
                    for _sc_i, _cur_map, _dst_sid_sc, _u_w in _matched_scs:
                        nl_scatter_absorbed.add(_sc_i)
                        _reg_fused_list.append(
                            (_u_sc, _sc_i, _cur_map, _dst_sid_sc, _u_w)
                        )
            if _reg_fused_list:
                nl_scatter_by_reg[_reg_sc.region_id] = _reg_fused_list

    # 4. Assign dynamic_arena slots ONLY for materialized dynamic tensors that live in HBM.
    #    Extend lifetimes across fused NodeLocalRegions and CSR kernels and sort by
    #    first_step so first-fit lifetime packing never aliases a kernel's input/output.
    dyn_slot_id: dict[int, int] = {}
    dyn_slot_specs: list[tuple[int, int, int, int]] = []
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
        if i in support_elided_steps or i in nl_scatter_elided_outputs:
            continue
        if step.node.op == "input" or i in topo_invariant_steps:
            slot_first[i] = 0
            slot_last[i] = full_life
        else:
            slot_first[i] = i
            slot_last[i] = int(step.last_use)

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

    for g_step, res_s in gemm_beta1_alias.items():
        if res_s in slot_last:
            slot_last[res_s] = max(slot_last[res_s], int(plan.steps[g_step].last_use))
    for z_step, x_src in zero_add_alias.items():
        if x_src in slot_last:
            slot_last[x_src] = max(slot_last[x_src], int(plan.steps[z_step].last_use))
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
                or any(s in inline_mma_absorbed for s in reg.steps)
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
    uses_dynk_gemm_tn_narrow = False
    uses_dynk_gemm_tn_narrow_b2 = False
    uses_dynk_gemm_tn_wmma = False
    uses_dynk_gemm_tn_wmma_b2 = False
    uses_lowp_bcast_a_gemm = False
    uses_auto_csr = False
    # Identify static_arena computed buffers whose byte intervals are strictly
    # disjoint from all other non-aliased static buffers so their initial
    # zeroing (e.g. split-K / chunk-accumulated weight gradients) can be fused
    # into one batched zero_static_batch launch at eval entry instead of
    # hundreds of per-GEMM cudaMemsetAsync calls.
    _static_intervals: list[tuple[int, int, int]] = []
    for _si, _soff in static_offsets.items():
        if _si in gemm_beta1_alias or _si in zero_add_alias:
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

    # Pass 3B (Generalized Shared-A Dual-Output Dynamic-K GEMM Fusion):
    # Pair two independent Case 1b dynamic-K weight-gradient GEMMs (A^T @ B0 -> C0,
    # A^T @ B1 -> C1) sharing the exact same activation matrix A and K extent when
    # B1 is already live at g0, fusing both into ONE `dynk_gemm_tn_*_b2` launch
    # that reads A once and halves Split-K launch overhead (e.g., SwiGLU gate/up,
    # attention Q/K/V, or twin projection weight gradients).
    shared_a_b2_partner: dict[int, int] = {}  # g0 -> g1
    shared_a_b2_elided: set[int] = set()  # {g1, ...}
    _sb2_meta: dict[int, tuple[int, int, int, int, SymDim, int, int]] = {}
    for _gi in sorted(gemm_steps):
        if (
            _gi in broadcast_batched_gemms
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
    for _key_a, _glist in _sb2_by_a.items():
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
    load_time_stmts: list[str] = []
    topo_eval_stmts: list[str] = []
    eval_stmts: list[str] = []
    eval_dag_ops: list[DagOp] = []
    eval_step_ranges: list[tuple[int, int]] = []
    # Per-op symbolic-axis chunking metadata (never derived from emitted C++ text).
    eval_chunk_info: list[EvalChunkInfo] = []
    emitted_computed_fp16_casts: set[int] = set()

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
        reads_scratch: bool = False,
        writes_scratch: bool = False,
        scratch_producer_op: int | None = None,
        coalescing_barrier: bool = False,
        accum_writes: typing.Iterable[typing.Any] = (),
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
        eval_stmts.append(stmt)
        eval_chunk_info.append(
            EvalChunkInfo(
                chunk_sym=chunk_sym,
                chunk_kind=chunk_kind,
                pre_zero_stmt=pre_zero_stmt,
                chunk_stmt=chunk_stmt or stmt,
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
        stk = list(roots)
        while stk:
            u = stk.pop()
            if u in live:
                continue
            live.add(u)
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

    _PROLOGUE_POINTWISE_OPS = frozenset(
        {
            "add",
            "subtract",
            "multiply",
            "divide",
            "safe_divide",
            "neg",
            "abs",
            "square",
            "sqrt",
            "rsqrt",
            "exp",
            "expm1",
            "log",
            "log1p",
            "sin",
            "cos",
            "tanh",
            "where",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
            "logical_and",
            "logical_or",
            "logical_not",
            "maximum",
            "minimum",
            "pow",
            "stop_gradient",
            "cast",
            "constant",
        }
    )

    def _match_vec_slice_src_for_sym(
        vs: int, target_w: int, reg_sym: str
    ) -> tuple[int, int, int] | None:
        """If virtual step ``vs`` is a contiguous 4-aligned inner slice (through
        optional reshapes) of a materialized float32 dynamic buffer ``src`` with
        shape ``(reg_sym, w_src)`` (``w_src % 4 == 0``), return ``(src, w_src, col_off)``."""
        cur = vs
        if (
            not plan.steps[cur].virtual
            or plan.steps[cur].node.spec.dtype != "float32"
            or _sym_product(sym_shapes[cur]) != SymDim(reg_sym, target_w)
        ):
            return None
        for _ in range(4):
            st_c = plan.steps[cur]
            if st_c.node.op == "reshape" and len(st_c.inputs) == 1:
                cur = st_c.inputs[0]
                if not plan.steps[cur].virtual:
                    return None
                continue
            break
        st_sl = plan.steps[cur]
        if st_sl.node.op != "slice" or len(st_sl.inputs) != 1:
            return None
        src = st_sl.inputs[0]
        ranges_s = st_sl.node.attrs["ranges"]
        src_sym = sym_shapes[src]
        out_sym = sym_shapes[cur]
        src_nd_shape = plan.steps[src].node.spec.shape
        if (
            len(ranges_s) < 2
            or len(src_sym) != len(ranges_s)
            or src_sym[0] != SymDim(reg_sym, 1)
            or out_sym[0] != SymDim(reg_sym, 1)
            or ranges_s[0] != (0, src_nd_shape[0])
            or any(not d.is_static for d in src_sym[1:])
            or any(not d.is_static for d in out_sym[1:])
        ):
            return None
        mat_src = src
        while (
            plan.steps[mat_src].virtual
            and plan.steps[mat_src].node.op == "reshape"
            and len(plan.steps[mat_src].inputs) == 1
        ):
            mat_src = plan.steps[mat_src].inputs[0]
        if (
            plan.steps[mat_src].virtual
            or mat_src not in dyn_slot_id
            or plan.steps[mat_src].node.spec.dtype != "float32"
        ):
            return None
        w_src = int(_sym_product(src_sym).factor)
        if w_src % 4 != 0 or _sym_product(sym_shapes[mat_src]) != SymDim(
            reg_sym, w_src
        ):
            return None
        strides_src = [1] * len(src_sym)
        for ax_i in range(len(src_sym) - 2, 0, -1):
            strides_src[ax_i] = strides_src[ax_i + 1] * int(src_sym[ax_i + 1].factor)
        col_off = 0
        saw_partial = False
        for ax_i in range(1, len(ranges_s)):
            lo_i, hi_i = int(ranges_s[ax_i][0]), int(ranges_s[ax_i][1])
            dim_i = int(src_sym[ax_i].factor)
            if not saw_partial:
                if lo_i == 0 and hi_i == dim_i:
                    if any(
                        int(ranges_s[k][0]) != 0
                        or int(ranges_s[k][1]) != int(src_sym[k].factor)
                        for k in range(ax_i + 1, len(ranges_s))
                    ):
                        return None
                    break
                col_off += lo_i * strides_src[ax_i]
                if (hi_i - lo_i) > 1:
                    saw_partial = True
            else:
                if lo_i != 0 or hi_i != dim_i:
                    return None
        if (col_off % 4) != 0 or (col_off + target_w) > w_src:
            return None
        return mat_src, w_src, col_off

    # Pass 3C (General Dynamic-K GEMM Operand Prologue Fusion):
    # Fuse single-consumer pointwise / lane-register concat NodeLocal regions
    # directly into the SMEM tile loader of single-tile (gx=1, gy=1) dynamic-K
    # weight-gradient GEMMs (standalone, concat-split `_b2`, and shared-A `_b2`).
    # Each element is computed once (zero recomputation), eliminating the HBM
    # write, HBM read, kernel launch, and arena allocation of the intermediate.
    dynk_b2_a_prologue: dict[int, dict[str, typing.Any]] = {}
    dynk_concat_b2_a_prologue: dict[int, dict[str, typing.Any]] = {}
    dynk_single_prologue: dict[int, tuple[str, dict[str, typing.Any]]] = {}
    dynk_prologue_elided_regions: set[int] = set()
    dynk_prologue_elided_steps: set[int] = set()
    _beta1_aliased_dyn_slots: set[int] = {
        dyn_slot_id[s_b1] for s_b1 in gemm_beta1_alias if s_b1 in dyn_slot_id
    }

    _PROLOGUE_EXPENSIVE_OPS = frozenset(
        {
            "exp",
            "expm1",
            "log",
            "log1p",
            "sin",
            "cos",
            "tanh",
            "pow",
            "sqrt",
            "rsqrt",
            "divide",
            "safe_divide",
        }
    )

    def _match_dynk_operand_prologue(
        target_step: int,
        expected_w: int,
        gemm_k_sym: str,
        allowed_consumers: set[int],
        g_launch: int,
    ) -> dict[str, typing.Any] | None:
        if (
            expected_w <= 0
            or (expected_w % 4) != 0
            or target_step not in dyn_slot_id
            or target_step in output_step_set
            or target_step in topo_invariant_steps
            or target_step in dynk_prologue_elided_steps
            or target_step in dynk_prologue_pinned_outputs
            or target_step not in step_to_region
        ):
            return None
        reg_p = step_to_region[target_step]
        if (
            reg_p.region_id in dynk_prologue_elided_regions
            or reg_p.sym_name != gemm_k_sym
            or reg_p.region_id in fused_dot_by_reg
            or reg_p.region_id in fused_dot_epilogue
            or reg_p.region_id in fused_fp16_reg_step
            or reg_zero_inputs.get(reg_p.region_id)
            or reg_p.steps[0] >= g_launch
        ):
            return None
        cons_t = all_consumers.get(target_step, set())
        if not cons_t or not cons_t.issubset(allowed_consumers):
            return None
        live_remat_p, live_steps_p = _region_live_steps(reg_p)
        ext_outs_p = [
            s
            for s in live_steps_p
            if s in reg_p.external_outputs
            and s in dyn_slot_id
            and s not in dynk_prologue_detached_outputs
        ]
        if target_step not in ext_outs_p:
            return None
        full_all_p = (*live_remat_p, *live_steps_p)
        full_all_set = set(full_all_p)
        if _sym_product(sym_shapes[target_step]) != SymDim(gemm_k_sym, expected_w):
            return None

        is_full_elide = ext_outs_p == [target_step]
        pinned_deps: set[int] = set()
        if is_full_elide:
            all_p = full_all_p
        else:
            other_ext = set(ext_outs_p) - {target_step}
            # Compute steps still needed by the remaining external outputs of reg_p.
            other_live: set[int] = set()
            o_stk = list(other_ext)
            while o_stk:
                ou = o_stk.pop()
                if ou in other_live:
                    continue
                other_live.add(ou)
                for ch in plan.steps[ou].inputs:
                    if ch not in other_live and (
                        ch in full_all_set
                        or plan.steps[ch].virtual
                        or ch in reg_p.smem_inlines
                        or ch in reg_p.smem_aliases
                    ):
                        o_stk.append(ch)
            if target_step in other_live:
                return None
            # Extract backward slice of target_step inside reg_p, stopping at any
            # sibling external output already materialized by reg_p.
            sub_live: set[int] = set()
            s_stk = [target_step]
            while s_stk:
                su = s_stk.pop()
                if su in sub_live:
                    continue
                sub_live.add(su)
                for ch in plan.steps[su].inputs:
                    if ch in other_ext:
                        pinned_deps.add(ch)
                        continue
                    if ch not in sub_live and (
                        ch in full_all_set
                        or plan.steps[ch].virtual
                        or ch in reg_p.smem_inlines
                        or ch in reg_p.smem_aliases
                    ):
                        s_stk.append(ch)
            all_p = tuple(s for s in full_all_p if s in sub_live)
            shared_steps = {s for s in all_p if s in other_live}
            if len(shared_steps) > 4 or any(
                plan.steps[s].node.op in _PROLOGUE_EXPENSIVE_OPS for s in shared_steps
            ):
                return None

        if not all_p or len(all_p) > 24:
            return None
        if any(plan.steps[s].node.spec.dtype != "float32" for s in all_p):
            return None
        all_p_set = set(all_p)

        # Collect external dynamic inputs and guard against aliasing/mutation hazards.
        ext_slots_p: set[int] = set()
        ext_in_steps_p: set[int] = set()
        for s_p in all_p:
            for d_p in (s_p, *_collect_virtual_deps(plan, s_p)):
                for ch_p in plan.steps[d_p].inputs:
                    if plan.steps[ch_p].virtual:
                        continue
                    if ch_p in dyn_slot_id and ch_p not in all_p_set:
                        if ch_p >= g_launch or ch_p in dynk_prologue_elided_steps:
                            return None
                        sl_ch = dyn_slot_id[ch_p]
                        if sl_ch in _beta1_aliased_dyn_slots:
                            return None
                        ext_slots_p.add(sl_ch)
                        ext_in_steps_p.add(ch_p)
        if len(ext_slots_p) > 6:
            return None
        static_rkeys_p = _static_read_keys(all_p)
        if static_rkeys_p:
            return None

        # For partial detachment from a multi-output region, verify strict HBM
        # bandwidth savings: extra reads of inputs still shared with reg_p must
        # be strictly smaller than the eliminated write + read of target_step.
        if not is_full_elide:
            other_ext_slots: set[int] = set()
            for s_o in full_all_p:
                if s_o not in other_live:
                    continue
                for d_o in (s_o, *_collect_virtual_deps(plan, s_o)):
                    for ch_o in plan.steps[d_o].inputs:
                        if not plan.steps[ch_o].virtual and ch_o in dyn_slot_id:
                            other_ext_slots.add(dyn_slot_id[ch_o])
            for u_p in pinned_deps:
                other_ext_slots.add(dyn_slot_id[u_p])
            tgt_bpu = int(dyn_slot_specs[dyn_slot_id[target_step]][1])
            shared_read_bpu = sum(
                int(dyn_slot_specs[sl][1])
                for sl in ext_slots_p
                if sl in other_ext_slots
            )
            if shared_read_bpu >= 2 * tgt_bpu:
                return None

        def _pro_virt_ok(root_s: int, lane_w_chk: int) -> bool:
            for d_lr in (root_s, *_collect_virtual_deps(plan, root_s)):
                st_d = plan.steps[d_lr]
                op_d = st_d.node.op
                if op_d in _PROLOGUE_POINTWISE_OPS or op_d in ("reshape", "broadcast"):
                    for ch_d in st_d.inputs:
                        if ch_d in all_p_set and int(
                            _sym_product(sym_shapes[ch_d]).factor
                        ) not in (1, lane_w_chk):
                            return False
                    continue
                if op_d in ("slice", "runtime_indexed_select"):
                    if st_d.inputs[0] in all_p_set:
                        return False
                    continue
                return False
            return True

        # Mode 1: Pure vectorized elementwise slice of width expected_w.
        if (reg_p.is_vec_ew and reg_p.vec_width == expected_w) or (
            plan.steps[target_step].node.op != "concat"
            and all(
                int(_sym_product(sym_shapes[s_p]).factor) in (1, expected_w)
                and _pro_virt_ok(s_p, expected_w)
                for s_p in all_p
            )
        ):
            return {
                "reg": reg_p,
                "mode": "vec_ew",
                "target_step": target_step,
                "live_remat": tuple(s for s in live_remat_p if s in all_p_set),
                "live_steps": tuple(s for s in live_steps_p if s in all_p_set),
                "all_steps": all_p,
                "lane_w": expected_w,
                "concat_inputs": (),
                "ext_slots": tuple(sorted(ext_slots_p)),
                "ext_in_steps": tuple(sorted(ext_in_steps_p)),
                "static_read_keys": static_rkeys_p,
                "is_full_elide": is_full_elide,
                "pinned_deps": tuple(sorted(pinned_deps)),
            }

        # Mode 2: Lane-private pointwise slice ending in a contiguous concat
        # (e.g. gated-MLP backward combining two width-W branches into width 2*W).
        st_tgt = plan.steps[target_step]
        if st_tgt.node.op != "concat" or len(st_tgt.inputs) < 2:
            return None
        ax_c = int(st_tgt.node.attrs.get("axis", -1))
        ndim_c = len(sym_shapes[target_step])
        if ax_c < 0:
            ax_c += ndim_c
        if ax_c < 1 or any(
            int(sym_shapes[target_step][a].factor) != 1 for a in range(1, ax_c)
        ):
            return None
        seg_ws = {int(_sym_product(sym_shapes[c]).factor) for c in st_tgt.inputs}
        if len(seg_ws) != 1:
            return None
        seg_w = next(iter(seg_ws))
        if seg_w < 4 or (seg_w % 4) != 0 or seg_w * len(st_tgt.inputs) != expected_w:
            return None
        for s_p in all_p:
            if s_p == target_step:
                continue
            w_sp = int(_sym_product(sym_shapes[s_p]).factor)
            if w_sp not in (1, seg_w) or not _pro_virt_ok(s_p, seg_w):
                return None
        for ch_c in st_tgt.inputs:
            if (
                ch_c not in all_p_set
                and not (not plan.steps[ch_c].virtual and ch_c in dyn_slot_id)
                and not (plan.steps[ch_c].virtual and _pro_virt_ok(ch_c, seg_w))
            ):
                return None
        return {
            "reg": reg_p,
            "mode": "concat",
            "target_step": target_step,
            "live_remat": tuple(s for s in live_remat_p if s in all_p_set),
            "live_steps": tuple(s for s in live_steps_p if s in all_p_set),
            "all_steps": all_p,
            "lane_w": seg_w,
            "concat_inputs": tuple(st_tgt.inputs),
            "ext_slots": tuple(sorted(ext_slots_p)),
            "ext_in_steps": tuple(sorted(ext_in_steps_p)),
            "static_read_keys": static_rkeys_p,
            "is_full_elide": is_full_elide,
            "pinned_deps": tuple(sorted(pinned_deps)),
        }

    def _register_dynk_prologue(pro_m: dict[str, typing.Any]) -> None:
        dynk_prologue_detached_outputs.add(pro_m["target_step"])
        dynk_prologue_elided_steps.add(pro_m["target_step"])
        dynk_prologue_pinned_outputs.update(pro_m["pinned_deps"])
        if pro_m["is_full_elide"]:
            dynk_prologue_elided_regions.add(pro_m["reg"].region_id)

    # Scan dual-output `_b2` GEMMs first for shared-A prologues.
    for _g0_p, _g1_p in sorted(shared_a_b2_partner.items()):
        _as0_p, _bs0_p, _mv0_p, _nv0_p, _kd0_p, _, _, _is_nr0_p = _sb2_meta[_g0_p]
        _, _bs1_p, _, _nv1_p, _, _, _, _ = _sb2_meta[_g1_p]
        _max_nb2_p = 128 if (use_lowp_gemm and _mv0_p <= 32) else 64
        if (
            _is_nr0_p
            or _kd0_p.sym is None
            or _kd0_p.factor != 1
            or _mv0_p > 64
            or (_mv0_p % 4) != 0
            or (_nv0_p + _nv1_p) > _max_nb2_p
            or _as0_p == _bs0_p
            or _as0_p == _bs1_p
        ):
            continue
        _pro_b2 = _match_dynk_operand_prologue(
            _as0_p, _mv0_p, _kd0_p.sym, {_g0_p, _g1_p}, _g0_p
        )
        if _pro_b2 is not None:
            dynk_b2_a_prologue[_g0_p] = _pro_b2
            _register_dynk_prologue(_pro_b2)

    # Scan standalone & 2-slice concat-split Case-1b dynamic-K GEMMs for prologues.
    for _gi_p in sorted(gemm_steps):
        if (
            _gi_p in shared_a_b2_partner
            or _gi_p in shared_a_b2_elided
            or _gi_p in broadcast_batched_gemms
            or _gi_p in run_grouped_gemms
            or _gi_p in step_to_region
            or _gi_p in dyn_slot_id
            or _gi_p in csr_absorbed
            or _gi_p in bss_absorbed
            or _gi_p in mlp_absorbed
            or plan.steps[_gi_p].virtual
            or plan.steps[_gi_p].node.spec.dtype != "float32"
        ):
            continue
        _bd_p, _md_p, _nd_p, _kd_p = _gemm_sym_dims(plan, _gi_p, sym_shapes)
        if not (
            _bd_p.is_static
            and _bd_p.factor == 1
            and not _kd_p.is_static
            and _kd_p.sym is not None
            and _kd_p.factor == 1
            and _md_p.is_static
            and _nd_p.is_static
        ):
            continue
        _kind_p = str(plan.steps[_gi_p].gemm)
        _sw_p = _kind_p.startswith("direct-swap-")
        _fl_p = _kind_p.removeprefix("direct-swap-").removeprefix("direct-")
        if not (_fl_p[0] == "T" and _fl_p[1] == "N"):
            continue
        _as_p, _bs_p = (
            (plan.steps[_gi_p].inputs[1], plan.steps[_gi_p].inputs[0])
            if _sw_p
            else (plan.steps[_gi_p].inputs[0], plan.steps[_gi_p].inputs[1])
        )
        if _sw_p:
            _md_p, _nd_p = _nd_p, _md_p
        _mv_p, _nv_p = int(_md_p.factor), int(_nd_p.factor)
        if _bs_p in concat_gemm_elided and _as_p not in concat_gemm_elided:
            _cb_slices = concat_gemm_elided[_bs_p]
            if (
                _as_p in dyn_slot_id
                and len(_cb_slices) == 2
                and 16 <= _mv_p <= 64
                and 16 <= _nv_p <= 64
                and (_mv_p % 4) == 0
            ):
                (_sb0_p, _off0_p, _sn0_p), (_sb1_p, _off1_p, _sn1_p) = _cb_slices
                if (
                    _off0_p == 0
                    and _off1_p == _sn0_p
                    and _sn0_p + _sn1_p == _nv_p
                    and _sn0_p >= 8
                    and _sn1_p >= 8
                    and (_sn0_p % 8 == 0)
                    and (_sn1_p % 8 == 0)
                    and _as_p != _sb0_p
                    and _as_p != _sb1_p
                    and ((_sb0_p in fp16_dyn_steps) == (_sb1_p in fp16_dyn_steps))
                ):
                    _pro_cb2 = _match_dynk_operand_prologue(
                        _as_p, _mv_p, _kd_p.sym, {_gi_p}, _gi_p
                    )
                    if _pro_cb2 is not None:
                        dynk_concat_b2_a_prologue[_gi_p] = _pro_cb2
                        _register_dynk_prologue(_pro_cb2)
            continue
        if (
            _as_p == _bs_p
            or _as_p in concat_gemm_elided
            or _bs_p in concat_gemm_elided
            or _as_p not in dyn_slot_id
            or _bs_p not in dyn_slot_id
        ):
            continue
        if _mv_p > 64 or _nv_p > 64:
            continue
        if use_lowp_gemm:
            _a_lp = _as_p in fp16_dyn_steps
            _b_lp = _bs_p in fp16_dyn_steps
            _wmma_ok = (
                (_mv_p >= 16 and _nv_p >= 16)
                or (_a_lp and _b_lp and _mv_p >= 8 and _nv_p >= 16)
                or (_a_lp and _b_lp and _nv_p >= 8 and _mv_p >= 16)
            )
            if not _wmma_ok:
                continue
        else:
            _narrow_p = (
                (_mv_p <= 32 and _nv_p <= 16)
                or (_nv_p <= 32 and _mv_p <= 16)
                or (_mv_p <= 64 and (_mv_p % 4 == 0) and _nv_p <= 8)
                or (_nv_p <= 64 and (_nv_p % 4 == 0) and _mv_p <= 8)
            )
            if _narrow_p or _mv_p < 16 or _nv_p < 16:
                continue
        _pro_b = _match_dynk_operand_prologue(_bs_p, _nv_p, _kd_p.sym, {_gi_p}, _gi_p)
        if _pro_b is not None:
            dynk_single_prologue[_gi_p] = ("B", _pro_b)
            _register_dynk_prologue(_pro_b)
            continue
        _pro_a = _match_dynk_operand_prologue(_as_p, _mv_p, _kd_p.sym, {_gi_p}, _gi_p)
        if _pro_a is not None:
            dynk_single_prologue[_gi_p] = ("A", _pro_a)
            _register_dynk_prologue(_pro_a)

    def _emit_dynk_prologue_fill(
        pro: dict[str, typing.Any],
        *,
        smem_ptr: str,
        smem_stride: str,
        op_w: int,
        tile_w: int,
        k_bk: int,
        store_lowp: bool,
        kk_var: str = "kk",
    ) -> str:
        """Emit the 4-lane vectorized SMEM tile filler for a fused dynK operand
        prologue (either ``vec_ew`` or lane-private ``concat``)."""
        reg_p = pro["reg"]
        reg_sym = reg_p.sym_name
        mode_p = pro["mode"]
        tgt_s = pro["target_step"]
        all_p = pro["all_steps"]
        lane_w = int(pro["lane_w"])
        w4 = lane_w // 4
        n_groups = k_bk * w4
        ext_in_p = pro["ext_in_steps"]

        in4_steps_p = [
            ch
            for ch in ext_in_p
            if plan.steps[ch].node.spec.dtype == "float32"
            and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, lane_w)
        ]
        slice_map_p: dict[int, tuple[int, int, int]] = {}
        vis_sl: set[int] = set()
        stk_sl = list(all_p)
        while stk_sl:
            cur_s = stk_sl.pop()
            for ch_s in plan.steps[cur_s].inputs:
                if ch_s in vis_sl or not plan.steps[ch_s].virtual:
                    continue
                vis_sl.add(ch_s)
                m_sl = _match_vec_slice_src_for_sym(ch_s, lane_w, reg_sym)
                if m_sl is not None:
                    slice_map_p[ch_s] = m_sl
                else:
                    stk_sl.append(ch_s)

        loads_p: list[str] = []
        for ch in in4_steps_p:
            sl_ch = dyn_slot_id[ch]
            if ch in fp16_dyn_steps:
                loads_p.append(
                    f"      const uint2 raw16_s{ch} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ch})[idx4]; "
                    f"const float2 f16lo_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.x)); "
                    f"const float2 f16hi_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.y)); "
                    f"const float4 in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y);"
                )
            else:
                loads_p.append(
                    f"      const float4 in4_s{ch} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ch})[idx4];"
                )
        for vs_k in sorted(slice_map_p):
            ms_v, ws_v, co_v = slice_map_p[vs_k]
            sl_ms = dyn_slot_id[ms_v]
            sidx4 = f"(node_i * ({ws_v // 4}LL) + ({co_v // 4}LL) + c4)"
            if ms_v in fp16_dyn_steps:
                loads_p.append(
                    f"      const uint2 raw16_s{vs_k} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ms})[{sidx4}]; "
                    f"const float2 f16lo_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.x)); "
                    f"const float2 f16hi_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.y)); "
                    f"const float4 in4_s{vs_k} = make_float4(f16lo_s{vs_k}.x, f16lo_s{vs_k}.y, f16hi_s{vs_k}.x, f16hi_s{vs_k}.y);"
                )
            else:
                loads_p.append(
                    f"      const float4 in4_s{vs_k} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ms})[{sidx4}];"
                )

        comps = ("x", "y", "z", "w")
        n_segs = len(pro["concat_inputs"]) if mode_p == "concat" else 1
        out_decls_p: list[str] = [
            f"      float pout_{seg_i}_0 = 0.0f, pout_{seg_i}_1 = 0.0f, pout_{seg_i}_2 = 0.0f, pout_{seg_i}_3 = 0.0f;"
            for seg_i in range(n_segs)
        ]
        lanes_p: list[str] = []
        for lane_k in range(4):
            lvars_k: dict[int, str] = {
                ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps_p
            }
            for vs_k in sorted(slice_map_p):
                lvars_k[vs_k] = f"in4_s{vs_k}.{comps[lane_k]}"
            lane_tmp_k = [0]
            lanes_p.append(f"      {{ // lane {lane_k}")
            lanes_p.append(f"        const int loc = base_c + {lane_k};")
            for s_p in all_p:
                if mode_p == "concat" and s_p == tgt_s:
                    for seg_i, ch_c in enumerate(pro["concat_inputs"]):
                        if ch_c in lvars_k:
                            v_c = lvars_k[ch_c]
                        elif plan.steps[ch_c].virtual:
                            pre_cc, v_c = _emit_step_compute_stmt(
                                ch_c,
                                "loc",
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                mutable_static_steps=mutable_static_steps,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=None,
                                node_var="node_i",
                                node_sym=reg_sym,
                                local_vars=lvars_k,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=False,
                                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                lowp_is_bf16=use_bf16_gemm,
                                tmp_counter=lane_tmp_k,
                            )
                            for pl in pre_cc:
                                lanes_p.append(f"        {pl}")
                        else:
                            sl_ch = dyn_slot_id[ch_c]
                            if ch_c in fp16_dyn_steps:
                                v_c = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {lane_w}ULL + loc))"
                            else:
                                v_c = f"__ldg(reinterpret_cast<const float*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {lane_w}ULL + loc)"
                        lanes_p.append(f"        pout_{seg_i}_{lane_k} = {v_c};")
                    continue
                pre_p, val_p = _emit_step_compute_stmt(
                    s_p,
                    "loc",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var="node_i",
                    node_sym=reg_sym,
                    local_vars=lvars_k,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=False,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=lane_tmp_k,
                )
                for pl in pre_p:
                    lanes_p.append(f"        {pl}")
                vname_p = f"reg_s{s_p}_{lane_k}"
                lanes_p.append(f"        const float {vname_p} = {val_p};")
                lvars_k[s_p] = vname_p
                if mode_p == "vec_ew" and s_p == tgt_s:
                    lanes_p.append(f"        pout_0_{lane_k} = {vname_p};")
            lanes_p.append("      }")

        stores_p: list[str] = []
        zeros_p: list[str] = []
        for seg_i in range(n_segs):
            col_off_expr = f"({seg_i * lane_w} + base_c)" if seg_i > 0 else "base_c"
            dst_ptr_e = f"{smem_ptr} + r * {smem_stride} + {col_off_expr}"
            if store_lowp:
                stores_p.append(
                    f"      {{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(pout_{seg_i}_0, pout_{seg_i}_1)); "
                    f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(pout_{seg_i}_2, pout_{seg_i}_3)); "
                    f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                    f"*reinterpret_cast<uint2*>({dst_ptr_e}) = u; }}"
                )
                zeros_p.append(
                    f"      *reinterpret_cast<uint2*>({dst_ptr_e}) = make_uint2(0u, 0u);"
                )
            else:
                stores_p.append(
                    f"      *reinterpret_cast<float4*>({dst_ptr_e}) = make_float4(pout_{seg_i}_0, pout_{seg_i}_1, pout_{seg_i}_2, pout_{seg_i}_3);"
                )
                zeros_p.append(
                    f"      *reinterpret_cast<float4*>({dst_ptr_e}) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                )

        pad_code = ""
        if op_w < tile_w:
            pad_w4 = (tile_w - op_w) // 4
            n_pad = k_bk * pad_w4
            z_expr = (
                "make_uint2(0u, 0u)"
                if store_lowp
                else "make_float4(0.0f, 0.0f, 0.0f, 0.0f)"
            )
            z_cast = "uint2" if store_lowp else "float4"
            pad_code = f"""
    for (int g = tid; g < {n_pad}; g += 256) {{
      const int r = g / {pad_w4};
      const int c4 = g - r * {pad_w4};
      *reinterpret_cast<{z_cast}*>({smem_ptr} + r * {smem_stride} + {op_w} + (c4 << 2)) = {z_expr};
    }}"""
        return f"""    for (int g = tid; g < {n_groups}; g += 256) {{
      const int r = g / {w4};
      const int c4 = g - r * {w4};
      const int64_t node_i = {kk_var} + r;
      const int base_c = c4 << 2;
      if (node_i < k_end) {{
        const int64_t idx4 = node_i * ({w4}LL) + c4;
{chr(10).join(loads_p)}
{chr(10).join(out_decls_p)}
{chr(10).join(lanes_p)}
{chr(10).join(stores_p)}
      }} else {{
{chr(10).join(zeros_p)}
      }}
    }}{pad_code}"""

    def _emit_dynk_prologue_kernel(
        kname: str,
        pro: dict[str, typing.Any],
        *,
        is_b2: bool,
        pro_side: str,
        m_val: int,
        n0_val: int,
        n1_val: int,
        bm: int,
        bn: int,
        other_ty: str,
        use_wmma: bool,
        ldc0: int | None = None,
        ldc1: int | None = None,
    ) -> str:
        """Emit a specialized single-stage split-K dynamic-K GEMM kernel whose A
        or B operand tile is produced on-the-fly in SMEM by ``pro`` while the
        other operand loads from HBM (overlapped via ``cp.async.cg`` when aligned)."""
        n_tot = n0_val + n1_val if is_b2 else n0_val
        eff_ldc0 = n0_val if ldc0 is None else ldc0
        eff_ldc1 = n1_val if ldc1 is None else ldc1
        pro_slot_params = "".join(f", size_t dyn_off_{sl}" for sl in pro["ext_slots"])
        pro_sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        op_w = m_val if pro_side == "A" else n_tot
        tile_w = bm if pro_side == "A" else bn
        smem_ptr = "sA" if pro_side == "A" else "sB"
        smem_stride = "kSA" if pro_side == "A" else "kSB"

        if use_wmma:
            k_mt = bm // 16
            k_nt = bn // 16
            k_mnt = k_mt * k_nt
            k_bk = 128 if k_mnt == 1 else (32 if (k_mnt == 16 or bn == 128) else 64)
            other_is_lowp = other_ty == lowp_ty
            # Derive 2-stage cp.async SMEM eligibility from CudaTargetInfo so
            # we overlap next-tile HBM fetches with current-tile WMMA + prologue
            # while sustaining >= 3 resident CTAs/SM.
            _pro_smem_sm = int(getattr(plan.target, "shared_memory_per_sm", 102400))
            _pro_smem_blk = int(getattr(plan.target, "shared_memory_per_block", 49152))
            _pro_max_blk = max(
                1, int(getattr(plan.target, "maximum_blocks_per_sm", 16))
            )
            _pro_smem_budget = min(_pro_smem_blk, _pro_smem_sm // min(3, _pro_max_blk))
            _pro_stage_bytes = k_bk * ((bm + 8) + (bn + 8)) * 2
            use_2stage = other_is_lowp and (2 * _pro_stage_bytes <= _pro_smem_budget)
            pro_fill = _emit_dynk_prologue_fill(
                pro,
                smem_ptr=smem_ptr,
                smem_stride=smem_stride,
                op_w=op_w,
                tile_w=tile_w,
                k_bk=k_bk,
                store_lowp=True,
                kk_var="kk_s" if use_2stage else "kk",
            )
            if is_b2:
                # Dual-output `_b2` with A-prologue, loading B0 and B1 from HBM.
                if use_2stage:
                    return f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha0, float alpha1,
    const {other_ty}* __restrict__ B0,
    const {other_ty}* __restrict__ B1,
    float* __restrict__ C0,
    float* __restrict__ C1,
    int split_k,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int kM_T = {bm // 16};
  constexpr int kN_T = {bn // 16};
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = {k_bk};
  constexpr int kSA = {bm + 8};
  constexpr int kSB = {bn + 8};
  constexpr int kTileElems = {bm * bn};
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof({lowp_ty});
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  {lowp_ty}* sm_base = reinterpret_cast<{lowp_ty}*>(sm_buf);
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool b0_vec8 = (({n0_val} & 7) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec8 = (({n1_val} & 7) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
  const {lowp_ty} zval = {prefix}dynk_zero<{lowp_ty}>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, {lowp_ty}, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, {lowp_ty}, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  constexpr int kBcols8 = {bn >> 3};
  constexpr int kBgroups8 = kBK * kBcols8;
  auto issue_b = [&](int stage, int64_t kk_s) {{
    {lowp_ty}* sB = sm_base + stage * kStageElems + kBK * kSA;
    if (b0_vec8 && b1_vec8) {{
#pragma unroll
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk_s + r;
        const bool in0 = (c8 < {n0_val});
        const bool ok = (kc < k_end) && (c8 + 7 < {n_tot});
        const void* gp = ok
            ? (in0 ? static_cast<const void*>(B0 + kc * {n0_val}LL + c8)
                   : static_cast<const void*>(B1 + kc * {n1_val}LL + (c8 - {n0_val})))
            : static_cast<const void*>(B0);
        {prefix}dynk_cp_async_cg_16(sB + r * kSB + c8, gp, ok);
      }}
      asm volatile("cp.async.commit_group;\\n");
    }} else {{
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk_s + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          const int cc = c8 + q;
          sB[r * kSB + cc] = (kc < k_end && cc < {n_tot})
              ? (cc < {n0_val} ? B0[kc * {n0_val}LL + cc] : B1[kc * {n1_val}LL + (cc - {n0_val})])
              : zval;
        }}
      }}
    }}
  }};
  auto fill_pro = [&](int stage, int64_t kk_s) {{
    {lowp_ty}* sA = sm_base + stage * kStageElems;
    {lowp_ty}* sB = sA + kBK * kSA;
    (void)sA; (void)sB;
{pro_fill}
  }};
  auto compute_stage = [&](const {lowp_ty}* sA_c, const {lowp_ty}* sB_c) {{
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      constexpr int kNPairs = kN_T / 2;
      const int wm = (warp_id / kNPairs) * 16;
      const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
  }};
  const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
  issue_b(0, k_start);
  fill_pro(0, k_start);
  if (b0_vec8 && b1_vec8) asm volatile("cp.async.wait_group 0;\\n");
  __syncthreads();
  for (int64_t it = 0; it < n_iters; ++it) {{
    const int cur = static_cast<int>(it & 1LL);
    const int nxt = cur ^ 1;
    const int64_t kk_nxt = k_start + (it + 1) * static_cast<int64_t>(kBK);
    if (it + 1 < n_iters) {{
      issue_b(nxt, kk_nxt);
    }}
    const {lowp_ty}* sA_c = sm_base + cur * kStageElems;
    const {lowp_ty}* sB_c = sA_c + kBK * kSA;
    compute_stage(sA_c, sB_c);
    if (it + 1 < n_iters) {{
      fill_pro(nxt, kk_nxt);
      if (b0_vec8 && b1_vec8) asm volatile("cp.async.wait_group 0;\\n");
      __syncthreads();
    }}
  }}
  __syncthreads();
  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
  }} else {{
    constexpr int kNPairs = kN_T / 2;
    const int wm = (warp_id / kNPairs) * 16;
    const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn + 16, fc1, {bn}, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = e / {bn};
    const int c = e - r * {bn};
    if (r < {m_val} && c < {n_tot}) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      if (c < {n0_val}) {{
        atomicAdd(C0 + r * {eff_ldc0} + c, alpha0 * sum);
      }} else {{
        atomicAdd(C1 + r * {eff_ldc1} + (c - {n0_val}), alpha1 * sum);
      }}
    }}
  }}
#endif
}}
"""
                if other_is_lowp:
                    other_async_pre = f"""    if (b0_vec8 && b1_vec8) {{
#pragma unroll
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
        const bool in0 = (c8 < {n0_val});
        const bool ok = (kc < k_end) && (c8 + 7 < {n_tot});
        const void* gp = ok
            ? (in0 ? static_cast<const void*>(B0 + kc * {n0_val}LL + c8)
                   : static_cast<const void*>(B1 + kc * {n1_val}LL + (c8 - {n0_val})))
            : static_cast<const void*>(B0);
        {prefix}dynk_cp_async_cg_16(sB + r * kSB + c8, gp, ok);
      }}
      asm volatile("cp.async.commit_group;\\n");
    }} else {{
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          const int cc = c8 + q;
          sB[r * kSB + cc] = (kc < k_end && cc < {n_tot})
              ? (cc < {n0_val} ? B0[kc * {n0_val}LL + cc] : B1[kc * {n1_val}LL + (cc - {n0_val})])
              : zval;
        }}
      }}
    }}"""
                    other_async_wait = '    if (b0_vec8 && b1_vec8) asm volatile("cp.async.wait_group 0;\\n");'
                else:
                    other_async_pre = f"""    for (int g = tid; g < kBgroups8; g += 256) {{
      const int r = g / kBcols8;
      const int c8 = (g - r * kBcols8) << 3;
      const int64_t kc = kk + r;
#pragma unroll
      for (int q = 0; q < 8; ++q) {{
        const int cc = c8 + q;
        sB[r * kSB + cc] = (kc < k_end && cc < {n_tot})
            ? {prefix}dynk_from_f32<{lowp_ty}>(__ldg(cc < {n0_val} ? (B0 + kc * {n0_val}LL + cc) : (B1 + kc * {n1_val}LL + (cc - {n0_val}))))
            : zval;
      }}
    }}"""
                    other_async_wait = ""
                return f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha0, float alpha1,
    const {other_ty}* __restrict__ B0,
    const {other_ty}* __restrict__ B1,
    float* __restrict__ C0,
    float* __restrict__ C1,
    int split_k,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int kM_T = {bm // 16};
  constexpr int kN_T = {bn // 16};
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = {k_bk};
  constexpr int kSA = {bm + 8};
  constexpr int kSB = {bn + 8};
  constexpr int kTileElems = {bm * bn};
  constexpr size_t kSmemAB = static_cast<size_t>(kBK * (kSA + kSB)) * sizeof({lowp_ty});
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  {lowp_ty}* sA = reinterpret_cast<{lowp_ty}*>(sm_buf);
  {lowp_ty}* sB = sA + kBK * kSA;
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool b0_vec8 = (({n0_val} & 7) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec8 = (({n1_val} & 7) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
  const {lowp_ty} zval = {prefix}dynk_zero<{lowp_ty}>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, {lowp_ty}, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, {lowp_ty}, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  constexpr int kBcols8 = {bn >> 3};
  constexpr int kBgroups8 = kBK * kBcols8;
  for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{other_async_pre}
{pro_fill}
{other_async_wait}
    __syncthreads();
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      constexpr int kNPairs = kN_T / 2;
      const int wm = (warp_id / kNPairs) * 16;
      const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
    __syncthreads();
  }}
  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
  }} else {{
    constexpr int kNPairs = kN_T / 2;
    const int wm = (warp_id / kNPairs) * 16;
    const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn + 16, fc1, {bn}, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = e / {bn};
    const int c = e - r * {bn};
    if (r < {m_val} && c < {n_tot}) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      if (c < {n0_val}) {{
        atomicAdd(C0 + r * {eff_ldc0} + c, alpha0 * sum);
      }} else {{
        atomicAdd(C1 + r * {eff_ldc1} + (c - {n0_val}), alpha1 * sum);
      }}
    }}
  }}
#endif
}}
"""
            # Standalone single-output WMMA with A-prologue or B-prologue.
            other_w = m_val if pro_side == "B" else n0_val
            other_tw = bm if pro_side == "B" else bn
            other_sm = "sA" if pro_side == "B" else "sB"
            other_str = "kSA" if pro_side == "B" else "kSB"
            other_cols8 = other_tw >> 3
            other_grps8 = k_bk * other_cols8
            if use_2stage:
                return f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha,
    const {other_ty}* __restrict__ Other,
    float* __restrict__ C,
    int split_k, int write_direct,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int kM_T = {bm // 16};
  constexpr int kN_T = {bn // 16};
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = {k_bk};
  constexpr int kSA = {bm + 8};
  constexpr int kSB = {bn + 8};
  constexpr int kTileElems = {bm * bn};
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof({lowp_ty});
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  {lowp_ty}* sm_base = reinterpret_cast<{lowp_ty}*>(sm_buf);
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool other_vec8 = (({other_w} & 7) == 0) && ((reinterpret_cast<uintptr_t>(Other) & 15u) == 0u);
  const {lowp_ty} zval = {prefix}dynk_zero<{lowp_ty}>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, {lowp_ty}, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, {lowp_ty}, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  auto issue_other = [&](int stage, int64_t kk_s) {{
    {lowp_ty}* sA = sm_base + stage * kStageElems;
    {lowp_ty}* sB = sA + kBK * kSA;
    (void)sA; (void)sB;
    if (other_vec8) {{
#pragma unroll
      for (int g = tid; g < {other_grps8}; g += 256) {{
        const int r = g / {other_cols8};
        const int c8 = (g - r * {other_cols8}) << 3;
        const int64_t kc = kk_s + r;
        const bool ok = (kc < k_end) && (c8 + 7 < {other_w});
        const void* gp = ok ? static_cast<const void*>(Other + kc * {other_w}LL + c8) : static_cast<const void*>(Other);
        {prefix}dynk_cp_async_cg_16({other_sm} + r * {other_str} + c8, gp, ok);
      }}
      asm volatile("cp.async.commit_group;\\n");
    }} else {{
      for (int g = tid; g < {other_grps8}; g += 256) {{
        const int r = g / {other_cols8};
        const int c8 = (g - r * {other_cols8}) << 3;
        const int64_t kc = kk_s + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          {other_sm}[r * {other_str} + c8 + q] = (kc < k_end && c8 + q < {other_w}) ? Other[kc * {other_w}LL + c8 + q] : zval;
        }}
      }}
    }}
  }};
  auto fill_pro = [&](int stage, int64_t kk_s) {{
    {lowp_ty}* sA = sm_base + stage * kStageElems;
    {lowp_ty}* sB = sA + kBK * kSA;
    (void)sA; (void)sB;
{pro_fill}
  }};
  auto compute_stage = [&](const {lowp_ty}* sA_c, const {lowp_ty}* sB_c) {{
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      const int wm = (warp_id >> 1) * 16;
      const int wn = (warp_id & 1) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
  }};
  const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
  issue_other(0, k_start);
  fill_pro(0, k_start);
  if (other_vec8) asm volatile("cp.async.wait_group 0;\\n");
  __syncthreads();
  for (int64_t it = 0; it < n_iters; ++it) {{
    const int cur = static_cast<int>(it & 1LL);
    const int nxt = cur ^ 1;
    const int64_t kk_nxt = k_start + (it + 1) * static_cast<int64_t>(kBK);
    if (it + 1 < n_iters) {{
      issue_other(nxt, kk_nxt);
    }}
    const {lowp_ty}* sA_c = sm_base + cur * kStageElems;
    const {lowp_ty}* sB_c = sA_c + kBK * kSA;
    compute_stage(sA_c, sB_c);
    if (it + 1 < n_iters) {{
      fill_pro(nxt, kk_nxt);
      if (other_vec8) asm volatile("cp.async.wait_group 0;\\n");
      __syncthreads();
    }}
  }}
  __syncthreads();
  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
  }} else {{
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn + 16, fc1, {bn}, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = e / {bn};
    const int c = e - r * {bn};
    if (r < {m_val} && c < {n0_val}) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      const float v = alpha * sum;
      if (write_direct) C[r * {n0_val} + c] = v;
      else atomicAdd(C + r * {n0_val} + c, v);
    }}
  }}
#endif
}}
"""
            if other_is_lowp:
                other_async_pre = f"""    if (other_vec8) {{
#pragma unroll
      for (int g = tid; g < {other_grps8}; g += 256) {{
        const int r = g / {other_cols8};
        const int c8 = (g - r * {other_cols8}) << 3;
        const int64_t kc = kk + r;
        const bool ok = (kc < k_end) && (c8 + 7 < {other_w});
        const void* gp = ok ? static_cast<const void*>(Other + kc * {other_w}LL + c8) : static_cast<const void*>(Other);
        {prefix}dynk_cp_async_cg_16({other_sm} + r * {other_str} + c8, gp, ok);
      }}
      asm volatile("cp.async.commit_group;\\n");
    }} else {{
      for (int g = tid; g < {other_grps8}; g += 256) {{
        const int r = g / {other_cols8};
        const int c8 = (g - r * {other_cols8}) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          {other_sm}[r * {other_str} + c8 + q] = (kc < k_end && c8 + q < {other_w}) ? Other[kc * {other_w}LL + c8 + q] : zval;
        }}
      }}
    }}"""
                other_async_wait = (
                    '    if (other_vec8) asm volatile("cp.async.wait_group 0;\\n");'
                )
            else:
                other_async_pre = f"""    for (int g = tid; g < {other_grps8}; g += 256) {{
      const int r = g / {other_cols8};
      const int c8 = (g - r * {other_cols8}) << 3;
      const int64_t kc = kk + r;
      if (kc < k_end && other_vec4 && (c8 + 7 < {other_w})) {{
        float v0[4], v1[4];
        {prefix}dynk_load4(Other + kc * {other_w}LL + c8, v0);
        {prefix}dynk_load4(Other + kc * {other_w}LL + c8 + 4, v1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {{
          {other_sm}[r * {other_str} + c8 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v0[q]);
          {other_sm}[r * {other_str} + c8 + 4 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v1[q]);
        }}
      }} else {{
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          {other_sm}[r * {other_str} + c8 + q] = (kc < k_end && c8 + q < {other_w}) ? {prefix}dynk_from_f32<{lowp_ty}>(__ldg(Other + kc * {other_w}LL + c8 + q)) : zval;
        }}
      }}
    }}"""
                other_async_wait = ""
            return f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha,
    const {other_ty}* __restrict__ Other,
    float* __restrict__ C,
    int split_k, int write_direct,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int kM_T = {bm // 16};
  constexpr int kN_T = {bn // 16};
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = {k_bk};
  constexpr int kSA = {bm + 8};
  constexpr int kSB = {bn + 8};
  constexpr int kTileElems = {bm * bn};
  constexpr size_t kSmemAB = static_cast<size_t>(kBK * (kSA + kSB)) * sizeof({lowp_ty});
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  {lowp_ty}* sA = reinterpret_cast<{lowp_ty}*>(sm_buf);
  {lowp_ty}* sB = sA + kBK * kSA;
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool other_vec8 = (({other_w} & 7) == 0) && ((reinterpret_cast<uintptr_t>(Other) & 15u) == 0u);
  const bool other_vec4 = (({other_w} & 3) == 0) && ((reinterpret_cast<uintptr_t>(Other) & (sizeof({other_ty}) * 4u - 1u)) == 0u);
  const {lowp_ty} zval = {prefix}dynk_zero<{lowp_ty}>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, {lowp_ty}, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, {lowp_ty}, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{other_async_pre}
{pro_fill}
{other_async_wait}
    __syncthreads();
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      const int wm = (warp_id >> 1) * 16;
      const int wn = (warp_id & 1) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
    __syncthreads();
  }}
  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
  }} else {{
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn, fc0, {bn}, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * {bn} + wn + 16, fc1, {bn}, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = e / {bn};
    const int c = e - r * {bn};
    if (r < {m_val} && c < {n0_val}) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      const float v = alpha * sum;
      if (write_direct) C[r * {n0_val} + c] = v;
      else atomicAdd(C + r * {n0_val} + c, v);
    }}
  }}
#endif
}}
"""

        # FP32 64x64 / 64x64_b2 path (exact FP32 arithmetic, no Tensor Core rounding).
        k_bk_f = 32
        pro_fill_f = _emit_dynk_prologue_fill(
            pro,
            smem_ptr=smem_ptr,
            smem_stride=smem_stride,
            op_w=op_w,
            tile_w=bm if pro_side == "A" else 64,
            k_bk=k_bk_f,
            store_lowp=False,
        )
        if is_b2:
            return f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha0, float alpha1,
    const float* __restrict__ B0,
    const float* __restrict__ B1,
    float* __restrict__ C0,
    float* __restrict__ C1,
    int split_k,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{
  constexpr int kKSplit = {64 // bm};
  constexpr int kBK = 32;
  constexpr int kKPerGrp = kBK / kKSplit;
  constexpr int kSA = {bm + 4};
  constexpr int kSB = 68;
  constexpr size_t kSmemAB = static_cast<size_t>(kBK * (kSA + kSB)) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * {bm} * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sA = reinterpret_cast<float*>(sm_buf);
  float* sB = sA + kBK * kSA;
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / ({bm} * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * ({bm} * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  const bool b0_vec4 = (({n0_val} & 3) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec4 = (({n1_val} & 3) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
  for (int64_t kk = k_start; kk < k_end; kk += 32LL) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if (b0_vec4 && b1_vec4) {{
#pragma unroll
      for (int g = tid; g < 512; g += 256) {{
        const int lr = g >> 4;
        const int lc4 = (g & 15) << 2;
        const int64_t kc = kk + lr;
        const bool in0 = (lc4 < {n0_val});
        const bool ok = (kc < k_end) && (lc4 + 3 < {n_tot});
        const void* gp = ok
            ? (in0 ? static_cast<const void*>(B0 + kc * {n0_val}LL + lc4)
                   : static_cast<const void*>(B1 + kc * {n1_val}LL + (lc4 - {n0_val})))
            : static_cast<const void*>(B0);
        {prefix}dynk_cp_async_cg_16(sB + lr * kSB + lc4, gp, ok);
      }}
      asm volatile("cp.async.commit_group;\\n");
    }} else
#endif
    {{
      for (int g = tid; g < 512; g += 256) {{
        const int lr = g >> 4;
        const int lc4 = (g & 15) << 2;
        const int64_t kc = kk + lr;
        float vb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          const int cc = lc4 + c;
          vb[c] = (kc < k_end && cc < {n_tot})
              ? __ldg(cc < {n0_val} ? (B0 + kc * {n0_val}LL + cc) : (B1 + kc * {n1_val}LL + (cc - {n0_val})))
              : 0.0f;
        }}
        *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
      }}
    }}
{pro_fill_f}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if (b0_vec4 && b1_vec4) asm volatile("cp.async.wait_group 0;\\n");
#endif
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kKPerGrp; ++k) {{
      const float4 va = *reinterpret_cast<const float4*>(sA + (k_lo + k) * kSA + ty * 4);
      const float4 vb = *reinterpret_cast<const float4*>(sB + (k_lo + k) * kSB + tx * 4);
      acc[0][0] = fmaf(va.x, vb.x, acc[0][0]); acc[0][1] = fmaf(va.x, vb.y, acc[0][1]); acc[0][2] = fmaf(va.x, vb.z, acc[0][2]); acc[0][3] = fmaf(va.x, vb.w, acc[0][3]);
      acc[1][0] = fmaf(va.y, vb.x, acc[1][0]); acc[1][1] = fmaf(va.y, vb.y, acc[1][1]); acc[1][2] = fmaf(va.y, vb.z, acc[1][2]); acc[1][3] = fmaf(va.y, vb.w, acc[1][3]);
      acc[2][0] = fmaf(va.z, vb.x, acc[2][0]); acc[2][1] = fmaf(va.z, vb.y, acc[2][1]); acc[2][2] = fmaf(va.z, vb.z, acc[2][2]); acc[2][3] = fmaf(va.z, vb.w, acc[2][3]);
      acc[3][0] = fmaf(va.w, vb.x, acc[3][0]); acc[3][1] = fmaf(va.w, vb.y, acc[3][1]); acc[3][2] = fmaf(va.w, vb.z, acc[3][2]); acc[3][3] = fmaf(va.w, vb.w, acc[3][3]);
    }}
    __syncthreads();
  }}
  if constexpr (kKSplit == 1) {{
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      const int r = ty * 4 + i;
      if (r < {m_val}) {{
#pragma unroll
        for (int j = 0; j < 4; ++j) {{
          const int c = tx * 4 + j;
          if (c < {n0_val}) atomicAdd(C0 + r * {eff_ldc0} + c, alpha0 * acc[i][j]);
          else if (c < {n_tot}) atomicAdd(C1 + r * {eff_ldc1} + (c - {n0_val}), alpha1 * acc[i][j]);
        }}
      }}
    }}
  }} else {{
    float* sm_r = reinterpret_cast<float*>(sm_buf);
    constexpr int kTileElems = {bm} * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      *reinterpret_cast<float4*>(sm_r + grp * kTileElems + (ty * 4 + i) * 64 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }}
    __syncthreads();
    for (int e = tid; e < kTileElems; e += 256) {{
      const int r = e >> 6;
      const int c = e & 63;
      if (r < {m_val} && c < {n_tot}) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        if (c < {n0_val}) atomicAdd(C0 + r * {eff_ldc0} + c, alpha0 * sum);
        else atomicAdd(C1 + r * {eff_ldc1} + (c - {n0_val}), alpha1 * sum);
      }}
    }}
  }}
}}
"""
        other_w_f = m_val if pro_side == "B" else n0_val
        other_tw_f = bm if pro_side == "B" else 64
        other_sm_f = "sA" if pro_side == "B" else "sB"
        other_str_f = "kSA" if pro_side == "B" else "kSB"
        other_c4_f = other_tw_f >> 2
        other_grps_f = 32 * other_c4_f
        return f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha,
    const float* __restrict__ Other,
    float* __restrict__ C,
    int split_k, int write_direct,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{
  constexpr int kKSplit = {64 // bm};
  constexpr int kBK = 32;
  constexpr int kKPerGrp = kBK / kKSplit;
  constexpr int kSA = {bm + 4};
  constexpr int kSB = 68;
  constexpr size_t kSmemAB = static_cast<size_t>(kBK * (kSA + kSB)) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * {bm} * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sA = reinterpret_cast<float*>(sm_buf);
  float* sB = sA + kBK * kSA;
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / ({bm} * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * ({bm} * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  const bool other_vec4 = (({other_w_f} & 3) == 0) && ((reinterpret_cast<uintptr_t>(Other) & 15u) == 0u);
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
  for (int64_t kk = k_start; kk < k_end; kk += 32LL) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if (other_vec4) {{
#pragma unroll
      for (int g = tid; g < {other_grps_f}; g += 256) {{
        const int lr = g / {other_c4_f};
        const int lc4 = (g - lr * {other_c4_f}) << 2;
        const int64_t kc = kk + lr;
        const bool ok = (kc < k_end) && (lc4 + 3 < {other_w_f});
        const void* gp = ok ? static_cast<const void*>(Other + kc * {other_w_f}LL + lc4) : static_cast<const void*>(Other);
        {prefix}dynk_cp_async_cg_16({other_sm_f} + lr * {other_str_f} + lc4, gp, ok);
      }}
      asm volatile("cp.async.commit_group;\\n");
    }} else
#endif
    {{
      for (int g = tid; g < {other_grps_f}; g += 256) {{
        const int lr = g / {other_c4_f};
        const int lc4 = (g - lr * {other_c4_f}) << 2;
        const int64_t kc = kk + lr;
        float vo[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          vo[c] = (kc < k_end && lc4 + c < {other_w_f}) ? __ldg(Other + kc * {other_w_f}LL + lc4 + c) : 0.0f;
        }}
        *reinterpret_cast<float4*>({other_sm_f} + lr * {other_str_f} + lc4) = make_float4(vo[0], vo[1], vo[2], vo[3]);
      }}
    }}
{pro_fill_f}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if (other_vec4) asm volatile("cp.async.wait_group 0;\\n");
#endif
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kKPerGrp; ++k) {{
      const float4 va = *reinterpret_cast<const float4*>(sA + (k_lo + k) * kSA + ty * 4);
      const float4 vb = *reinterpret_cast<const float4*>(sB + (k_lo + k) * kSB + tx * 4);
      acc[0][0] = fmaf(va.x, vb.x, acc[0][0]); acc[0][1] = fmaf(va.x, vb.y, acc[0][1]); acc[0][2] = fmaf(va.x, vb.z, acc[0][2]); acc[0][3] = fmaf(va.x, vb.w, acc[0][3]);
      acc[1][0] = fmaf(va.y, vb.x, acc[1][0]); acc[1][1] = fmaf(va.y, vb.y, acc[1][1]); acc[1][2] = fmaf(va.y, vb.z, acc[1][2]); acc[1][3] = fmaf(va.y, vb.w, acc[1][3]);
      acc[2][0] = fmaf(va.z, vb.x, acc[2][0]); acc[2][1] = fmaf(va.z, vb.y, acc[2][1]); acc[2][2] = fmaf(va.z, vb.z, acc[2][2]); acc[2][3] = fmaf(va.z, vb.w, acc[2][3]);
      acc[3][0] = fmaf(va.w, vb.x, acc[3][0]); acc[3][1] = fmaf(va.w, vb.y, acc[3][1]); acc[3][2] = fmaf(va.w, vb.z, acc[3][2]); acc[3][3] = fmaf(va.w, vb.w, acc[3][3]);
    }}
    __syncthreads();
  }}
  if constexpr (kKSplit == 1) {{
    if (write_direct) {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = ty * 4 + i;
        if (r < {m_val}) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = tx * 4 + j;
            if (c < {n0_val}) C[r * {n0_val} + c] = alpha * acc[i][j];
          }}
        }}
      }}
    }} else {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = ty * 4 + i;
        if (r < {m_val}) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = tx * 4 + j;
            if (c < {n0_val}) atomicAdd(C + r * {n0_val} + c, alpha * acc[i][j]);
          }}
        }}
      }}
    }}
  }} else {{
    float* sm_r = reinterpret_cast<float*>(sm_buf);
    constexpr int kTileElems = {bm} * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      *reinterpret_cast<float4*>(sm_r + grp * kTileElems + (ty * 4 + i) * 64 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }}
    __syncthreads();
    for (int e = tid; e < kTileElems; e += 256) {{
      const int r = e >> 6;
      const int c = e & 63;
      if (r < {m_val} && c < {n0_val}) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        const float v = alpha * sum;
        if (write_direct) C[r * {n0_val} + c] = v;
        else atomicAdd(C + r * {n0_val} + c, v);
      }}
    }}
  }}
}}
"""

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
        eg_code, eg_fwd, eg_bwd = emit_edge_gemm_csr_kernels(
            edge_gemm_csr_match,
            plan=plan,
            sym_shapes=sym_shapes,
            prefix=prefix,
            sym_n_id=sym_ids["N"],
            sym_e_id=sym_ids["E"],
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
                    sym_n_id=sym_ids["N"],
                    sym_e_id=sym_ids["E"],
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
                    sym_n_id=sym_ids["N"],
                    sym_e_id=sym_ids["E"],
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

    mlp_create_setup = ""
    mlp_eval_launch = ""
    mlp_wt_bytes = 0
    mlp_scratch_bufs = 0
    mlp_scratch_width = 0
    if mlp_match is not None:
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
                n_sym_id=sym_ids["N"],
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
                n_sym_id=sym_ids["N"],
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
                n_sym_id=sym_ids["N"],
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
                n_sym_id=sym_ids["N"],
                max_smem_per_block=max_smem_optin,
            )
        kernel_defs.append(mlp_code)
        if mlp_load_stmts:
            load_time_stmts.append(mlp_load_stmts)

    rgg_mma_budget = RunGroupedMmaBudget.from_target(plan.target)
    rgg_mma_configs: dict[int, tuple[int, int, int, bool]] = {}
    single_mma_configs: dict[int, tuple[int, int, int, bool]] = {}
    _rgg_idx_targets = set((index_target_symbols or {}).values())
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
        tile_gemm_regions
        or inline_mma_absorbed
        or rgg_mma_configs
        or single_mma_configs
    ):
        kernel_defs.append(
            emit_tile_cross_gemm_helpers(prefix=prefix, use_bf16=use_bf16_gemm)
        )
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

    def _emit_region_kernel(reg: _NodeLocalRegion) -> tuple[str, str]:
        reg_sym = reg.sym_name
        reg_sid = sym_ids[reg_sym]
        fused_fp16_info = fused_fp16_reg_step.get(reg.region_id)
        fp16_step = fused_fp16_info[0] if fused_fp16_info is not None else -1
        fp16_skip_f32 = fused_fp16_info[1] if fused_fp16_info is not None else False
        fused_dot_info = fused_dot_by_reg.get(reg.region_id)
        fused_epi_info = fused_dot_epilogue.get(reg.region_id)
        zero_ins = reg_zero_inputs.get(reg.region_id, set())
        live_remat_steps, live_reg_steps = _region_live_steps(reg)
        all_eval_steps = (*live_remat_steps, *live_reg_steps)
        all_eval_set = set(all_eval_steps)

        # Skip dead regions whose outputs were completely eliminated by cross-region remat.
        if (
            not reg.external_outputs
            and fused_dot_info is None
            and fused_epi_info is None
            and fused_fp16_info is None
        ) or not all_eval_steps:
            return "", ""

        # Collect external dynamic slots referenced by this region.
        ext_slots: set[int] = set()
        ext_in_steps: set[int] = set()
        for s in live_reg_steps:
            if (
                s in reg.external_outputs
                and s in dyn_slot_id
                and s not in dynk_prologue_detached_outputs
                and not (s == fp16_step and fp16_skip_f32)
            ):
                ext_slots.add(dyn_slot_id[s])
        if fused_dot_info is not None and fused_epi_info is None:
            ext_slots.add(dyn_slot_id[fused_dot_info[0]])
        if fused_epi_info is not None:
            ea_step_e, _ = fused_epi_info
            if ea_step_e in dyn_slot_id:
                ext_slots.add(dyn_slot_id[ea_step_e])
            for dd in (ea_step_e, *_collect_virtual_deps(plan, ea_step_e)):
                for ch in plan.steps[dd].inputs:
                    if not plan.steps[ch].virtual and ch in dyn_slot_id:
                        ext_slots.add(dyn_slot_id[ch])
        reg_scatters = nl_scatter_by_reg.get(reg.region_id, ())
        for _, sc_s_e, map_s_e, _, _ in reg_scatters:
            if sc_s_e in dyn_slot_id:
                ext_slots.add(dyn_slot_id[sc_s_e])
            if map_s_e in dyn_slot_id:
                ext_slots.add(dyn_slot_id[map_s_e])
        for s in all_eval_steps:
            for ch in _eff_nonvirt_deps(s):
                if ch in zero_ins:
                    continue
                if (
                    ch in dyn_slot_id
                    and ch not in reg.smem_offsets
                    and ch not in reg.smem_inlines
                    and (ch not in all_eval_set or ch in reg.external_outputs)
                ):
                    ext_slots.add(dyn_slot_id[ch])
                    if ch not in all_eval_set:
                        ext_in_steps.add(ch)
        sorted_slots = sorted(ext_slots)
        slot_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_slots)
        slot_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_slots)
        if fused_fp16_info is not None:
            slot_params += f", {lowp_ty}* __restrict__ fp16_out"
            slot_args += f", reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"
        if fused_epi_info is not None and fused_epi_info[1] is not None:
            tot_step_e = fused_epi_info[1]
            tot_ty = _ctype(plan.steps[tot_step_e].node.spec.dtype)
            slot_params += f", {tot_ty}* __restrict__ out_scalar"
            tot_ptr_expr = (
                f"reinterpret_cast<{tot_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[tot_step_e]}])"
                if tot_step_e in dyn_slot_id
                else f"reinterpret_cast<{tot_ty}*>(ctx->static_arena + {static_offsets[tot_step_e]}ULL)"
            )
            slot_args += ", out_s"
        else:
            tot_ty = ""
            tot_ptr_expr = ""
        sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
        kname = f"{prefix}nodelocal_r{reg.region_id}"

        def _match_vec_slice_src(vs: int, target_w: int) -> tuple[int, int, int] | None:
            return _match_vec_slice_src_for_sym(vs, target_w, reg_sym)

        def _collect_vec_slice_inputs(target_w: int) -> dict[int, tuple[int, int, int]]:
            """Collect virtual contiguous-slice steps referenced by ``all_eval_steps``."""
            found_sl: dict[int, tuple[int, int, int]] = {}
            visited_sl: set[int] = set()
            stack_sl = list(all_eval_steps)
            while stack_sl:
                cur_s = stack_sl.pop()
                for ch_s in plan.steps[cur_s].inputs:
                    if ch_s in visited_sl or not plan.steps[ch_s].virtual:
                        continue
                    visited_sl.add(ch_s)
                    m_sl = _match_vec_slice_src(ch_s, target_w)
                    if m_sl is not None:
                        found_sl[ch_s] = m_sl
                    else:
                        stack_sl.append(ch_s)
            return found_sl

        def _vec_in4_load(ch: int, indent: str) -> str:
            sl = dyn_slot_id[ch]
            if ch in fp16_dyn_steps:
                return (
                    f"{indent}const uint2 raw16_s{ch} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl})[idx4]; "
                    f"const float2 f16lo_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.x)); "
                    f"const float2 f16hi_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.y)); "
                    f"const float4 in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y);"
                )
            return f"{indent}const float4 in4_s{ch} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl})[idx4];"

        def _vec_slice_in4_load(
            vs: int, mat_src: int, w_src: int, col_off: int, c4_expr: str, indent: str
        ) -> str:
            sl = dyn_slot_id[mat_src]
            sidx4 = f"(node_i * ({w_src // 4}LL) + ({col_off // 4}LL) + ({c4_expr}))"
            if mat_src in fp16_dyn_steps:
                return (
                    f"{indent}const uint2 raw16_s{vs} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl})[{sidx4}]; "
                    f"const float2 f16lo_s{vs} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs}.x)); "
                    f"const float2 f16hi_s{vs} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs}.y)); "
                    f"const float4 in4_s{vs} = make_float4(f16lo_s{vs}.x, f16lo_s{vs}.y, f16hi_s{vs}.x, f16hi_s{vs}.y);"
                )
            return f"{indent}const float4 in4_s{vs} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl})[{sidx4}];"

        def _vec_out_stores(indent: str) -> tuple[list[str], list[str]]:
            decls: list[str] = []
            stores: list[str] = []
            for s in live_reg_steps:
                if (
                    s in reg.external_outputs
                    and s not in dynk_prologue_detached_outputs
                    and s in dyn_slot_id
                ):
                    sl = dyn_slot_id[s]
                    if plan.steps[s].node.spec.dtype == "bool":
                        decls.append(
                            f"{indent}uint8_t out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3;"
                        )
                        stores.append(
                            f"{indent}reinterpret_cast<uchar4*>(dyn_arena + dyn_off_{sl})[idx4] = make_uchar4(out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3);"
                        )
                        continue
                    decls.append(
                        f"{indent}float out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3;"
                    )
                    if s in fp16_dyn_steps:
                        stores.append(
                            f"{indent}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_0, out_f4_{sl}_1)); "
                            f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_2, out_f4_{sl}_3)); "
                            f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                            f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl})[idx4] = u; }}"
                        )
                    else:
                        if not (s == fp16_step and fp16_skip_f32):
                            stores.append(
                                f"{indent}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl})[idx4] = make_float4(out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3);"
                            )
                        if s == fp16_step:
                            stores.append(
                                f"{indent}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_0, out_f4_{sl}_1)); "
                                f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_2, out_f4_{sl}_3)); "
                                f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                f"reinterpret_cast<uint2*>(fp16_out)[idx4] = u; }}"
                            )
            return decls, stores

        if reg.is_vec_ew and fused_dot_info is not None:
            # 1-warp-per-atom (32 threads/atom, 8 atoms/blk = 256 threads) coalesced float4
            # vec_ew + trailing row dot-product + fused backward + optional scalar epilogue/reduce!
            d_step, x_step, w_step, alpha_f = fused_dot_info
            w = reg.vec_width
            w_off = static_offsets[w_step]
            in4_steps = sorted(
                ch
                for ch in ext_in_steps
                if plan.steps[ch].node.spec.dtype == "float32"
                and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, w)
            )
            in4_loads = [_vec_in4_load(ch, "      ") for ch in in4_steps]
            comps = ("x", "y", "z", "w")
            lanes_body: list[str] = []
            for lane_k in range(4):
                lvars: dict[int, str] = {
                    ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps
                }
                for zs in zero_ins:
                    lvars[zs] = "0.0f"
                lane_tmp = [0]
                lanes_body.append(f"      {{ // float4 lane {lane_k}")
                lanes_body.append(f"        const int loc = base_c + {lane_k};")
                for s in all_eval_steps:
                    pre, val = _emit_step_compute_stmt(
                        s,
                        "loc",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var="node_i",
                        node_sym=reg_sym,
                        local_vars=lvars,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=lane_tmp,
                    )
                    for pl in pre:
                        lanes_body.append(f"        {pl}")
                    vname = f"reg_s{s}_{lane_k}"
                    s_is_b = plan.steps[s].node.spec.dtype == "bool"
                    v_cty = "bool" if s_is_b else "float"
                    lanes_body.append(f"        const {v_cty} {vname} = {val};")
                    lvars[s] = vname
                    if s == x_step:
                        lanes_body.append(
                            f"        dot_acc = fmaf({vname}, w4.{comps[lane_k]}, dot_acc);"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        if s_is_b:
                            lanes_body.append(
                                f"        out_f4_{sl}_{lane_k} = static_cast<uint8_t>({vname} ? 1 : 0);"
                            )
                        else:
                            lanes_body.append(
                                f"        out_f4_{sl}_{lane_k} = {vname};"
                            )
                lanes_body.append("      }")
            out_decls, out_stores = _vec_out_stores("      ")
            scale_expr = "dot_acc" if alpha_f == 1.0 else f"(dot_acc * {alpha_f:.9e}f)"
            if fused_epi_info is not None:
                ea_step_e, tot_step_e = fused_epi_info
                ea_ty = _ctype(plan.steps[ea_step_e].node.spec.dtype)
                pre_ea, val_ea = _emit_step_compute_stmt(
                    ea_step_e,
                    "node_i",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    local_vars={d_step: "dot_val"},
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=[0],
                )
                ea_pre_str = "\n      ".join(pre_ea)
                ea_store_str = (
                    f"reinterpret_cast<{ea_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[ea_step_e]})[node_i] = ea_val;"
                    if ea_step_e in dyn_slot_id
                    else ""
                )
                if tot_step_e is not None:
                    sm_decl = "  __shared__ double sm_e[8];\n"
                    lane0_body = f"""    if (lane == 0) {{
      const float dot_val = {scale_expr};
      {ea_pre_str}
      const {ea_ty} ea_val = {val_ea};
      {ea_store_str}
      sm_e[warp_in_blk] = static_cast<double>(ea_val);
    }}"""
                    else_inactive = (
                        "  } else if (lane == 0) {\n    sm_e[warp_in_blk] = 0.0;\n  }"
                    )
                    block_reduce_tail = f"""  __syncthreads();
  if (threadIdx.x < 8) {{
    double v = sm_e[threadIdx.x];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) atomicAdd(out_scalar, static_cast<{tot_ty}>(v));
  }}"""
                    pre_launch = f"    {tot_ty}* out_s = {tot_ptr_expr};\n    cudaMemsetAsync(out_s, 0, sizeof({tot_ty}), stream);\n"
                else:
                    sm_decl = ""
                    lane0_body = f"""    if (lane == 0) {{
      const float dot_val = {scale_expr};
      {ea_pre_str}
      const {ea_ty} ea_val = {val_ea};
      {ea_store_str}
    }}"""
                    else_inactive = "  }"
                    block_reduce_tail = ""
                    pre_launch = ""
            else:
                d_sl = dyn_slot_id[d_step]
                sm_decl = ""
                lane0_body = f"    if (lane == 0) {{\n      reinterpret_cast<float*>(dyn_arena + dyn_off_{d_sl})[node_i] = {scale_expr};\n    }}"
                else_inactive = "  }"
                block_reduce_tail = ""
                pre_launch = ""

            ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}{sym_params}) {{
{sm_decl}  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * 8LL + warp_in_blk;
  if (node_i < n_nodes) {{
    const float4* __restrict__ w4_ptr = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);
    float dot_acc = 0.0f;
    for (int c4 = lane; c4 < {w // 4}; c4 += 32) {{
      const int64_t idx4 = node_i * ({w // 4}LL) + c4;
      const int base_c = c4 * 4;
      const float4 w4 = __ldg(w4_ptr + c4);
{chr(10).join(in4_loads)}
{chr(10).join(out_decls)}
{chr(10).join(lanes_body)}
{chr(10).join(out_stores)}
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot_acc += __shfl_down_sync(0xffffffffu, dot_acc, off);
{lane0_body}
{else_inactive}
{block_reduce_tail}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
{pre_launch}    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 7LL) / 8LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch

        if reg.is_vec_ew:
            # 128-bit float4 register-fused elementwise kernel with vectorized float4/half2
            # loads (including contiguous inner slices such as SwiGLU/gated-activation
            # splits), optional register rematerialization, and optional fused FP16 output!
            w = reg.vec_width
            in4_steps = sorted(
                ch
                for ch in ext_in_steps
                if plan.steps[ch].node.spec.dtype == "float32"
                and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, w)
            )
            vec_slice_map = _collect_vec_slice_inputs(w)
            in4_loads = [_vec_in4_load(ch, "  ") for ch in in4_steps]
            for vs_k in sorted(vec_slice_map):
                ms_v, ws_v, co_v = vec_slice_map[vs_k]
                in4_loads.append(
                    _vec_slice_in4_load(vs_k, ms_v, ws_v, co_v, "c4", "  ")
                )
            comps = ("x", "y", "z", "w")
            lanes_body = []
            for lane_k in range(4):
                lvars = {ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps}
                for vs_k in sorted(vec_slice_map):
                    lvars[vs_k] = f"in4_s{vs_k}.{comps[lane_k]}"
                for zs in zero_ins:
                    lvars[zs] = "0.0f"
                lane_tmp = [0]
                lanes_body.append(f"  {{ // float4 lane {lane_k}")
                lanes_body.append(f"    const int loc = base_c + {lane_k};")
                for s in all_eval_steps:
                    pre, val = _emit_step_compute_stmt(
                        s,
                        "loc",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var="node_i",
                        node_sym=reg_sym,
                        local_vars=lvars,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=lane_tmp,
                    )
                    for pl in pre:
                        lanes_body.append(f"    {pl}")
                    vname = f"reg_s{s}_{lane_k}"
                    s_is_b = plan.steps[s].node.spec.dtype == "bool"
                    v_cty = "bool" if s_is_b else "float"
                    lanes_body.append(f"    const {v_cty} {vname} = {val};")
                    lvars[s] = vname
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        if s_is_b:
                            lanes_body.append(
                                f"    out_f4_{sl}_{lane_k} = static_cast<uint8_t>({vname} ? 1 : 0);"
                            )
                        else:
                            lanes_body.append(f"    out_f4_{sl}_{lane_k} = {vname};")
                lanes_body.append("  }")
            out_decls, out_stores = _vec_out_stores("  ")
            ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}{sym_params}) {{
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = n_nodes * ({w // 4}LL);
  if (idx4 >= total4) return;
  const int64_t node_i = idx4 / ({w // 4}LL);
  const int c4 = static_cast<int>(idx4 % ({w // 4}LL));
  const int base_c = c4 * 4;
{chr(10).join(in4_loads)}
{chr(10).join(out_decls)}
{chr(10).join(lanes_body)}
{chr(10).join(out_stores)}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total4 = n_nodes * {w // 4}LL;
      const int blocks = static_cast<int>((total4 + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch

        # Warp-cooperative SMEM kernel with constant-bank parameter offsets (up to 48
        # slots = 384 B in CUDA's 4 KB parameter bank, avoiding repeated L1TEX pointer
        # chasing on ctx->d_dyn_offsets), zero-SMEM transpose/scatter_add inlining,
        # warp-parallel scalar reduce, and NodeWidth=8/16/32.
        use_offs_ptr = len(sorted_slots) > 48
        smem_slot_params = (
            ", const size_t* __restrict__ dyn_offs" if use_offs_ptr else slot_params
        )
        smem_slot_args = ", ctx->d_dyn_offsets" if use_offs_ptr else slot_args
        if use_offs_ptr and fused_fp16_info is not None:
            smem_slot_params += f", {lowp_ty}* __restrict__ fp16_out"
            smem_slot_args += f", reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"

        # Hoist dyn_offs[] into uniform registers ONCE at kernel entry only when using
        # the global pointer path for <= 12 slots; constant-bank args need no hoisting.
        eff_use_offs_ptr = bool(use_offs_ptr and len(sorted_slots) > 12)
        hoisted_offs = (
            "".join(
                f"  const size_t dyn_off_{sl} = __ldg(dyn_offs + {sl});\n"
                for sl in sorted_slots
            )
            if (use_offs_ptr and not eff_use_offs_ptr)
            else ""
        )
        active_eval_steps = [
            s
            for s in all_eval_steps
            if s not in reg.smem_aliases and s not in reg.smem_inlines
        ]
        # Prune dead internal/rematerialized steps inside the region that do not
        # feed any live external output (or fused epilogue), saving SMEM and ALU.
        _nl_remat_set = frozenset(reg.remat_steps)
        _nl_eval_set = set(all_eval_steps)
        _nl_live_roots: list[int] = [
            s
            for s in all_eval_steps
            if (
                s not in _nl_remat_set
                and s in reg.external_outputs
                and s in dyn_slot_id
            )
        ]
        if reg.region_id in fused_dot_epilogue:
            _nl_live_roots.append(fused_dot_epilogue[reg.region_id][0])
        if fused_fp16_info is not None:
            _nl_live_roots.append(fused_fp16_info[0])
        for _u_sc_lr, _, _, _, _ in reg_scatters:
            _nl_live_roots.append(_u_sc_lr)
        if _nl_live_roots:
            _nl_live: set[int] = set()
            _nl_stk = list(_nl_live_roots)
            while _nl_stk:
                _u = _nl_stk.pop()
                if _u in _nl_live:
                    continue
                _nl_live.add(_u)
                for _ch in support_step_dep_overrides.get(_u, plan.steps[_u].inputs):
                    if _ch not in _nl_live and (
                        _ch in _nl_eval_set
                        or plan.steps[_ch].virtual
                        or _ch in reg.smem_inlines
                        or _ch in reg.smem_aliases
                    ):
                        _nl_stk.append(_ch)
            active_eval_steps = [s for s in active_eval_steps if s in _nl_live]

        # 1-thread-per-row (kNodeW=1) register-resident fast path for scalar-dominated
        # regions (e.g., E-axis radial/bond-order/spherical-harmonic chains where
        # kNodeW=8/32 leaves 87%-97% of lanes idle on width-1 steps, serializes wide
        # concat branches across lanes, and pays __syncwarp).
        # Pack live intermediates (including rematerialized steps) with 1-float alignment
        # and unroll inner<=64 loops so NVCC constant-folds concat branches and promotes
        # sm_node[] into coalesced per-thread registers with 0 shared memory and 0 barriers.
        remat_step_set = frozenset(reg.remat_steps)
        if (
            active_eval_steps
            and not zero_ins
            and reg.region_id not in fused_dot_epilogue
            and not reg_scatters
        ):
            s_offs, s_floats, s_aliases, s_inlines = _pack_smem_intervals(
                list(all_eval_steps),
                plan,
                sym_shapes,
                reg.external_outputs,
                align=1,
                step_dep_overrides=support_step_dep_overrides or None,
                no_inline_steps=support_backing_sources,
            )
            s_active = [
                s for s in all_eval_steps if s not in s_aliases and s not in s_inlines
            ]
            has_heavy_op = any(
                plan.steps[s].node.op == "einsum"
                or (
                    plan.steps[s].node.op == "reduce"
                    and int(_sym_product(sym_shapes[plan.steps[s].inputs[0]]).factor)
                    > 64
                )
                for s in s_active
            )
            s_widths = [int(_sym_product(sym_shapes[s]).factor) for s in s_active]
            s_max_w = max(s_widths, default=0)
            s_stored_max_w = max(
                (
                    int(_sym_product(sym_shapes[s]).factor)
                    for s in s_active
                    if s in s_offs
                ),
                default=0,
            )
            # Detect wide external float32 or BF16/FP16 outputs (8 <= inner <= 64)
            # that can be staged sequentially through a bank-conflict-free per-warp
            # SMEM tile for 100% coalesced stores instead of stride-inner writes.
            tiled_store_steps: set[int] = set()
            max_tiled_w = 0
            cand_tiled = [
                (s, int(_sym_product(sym_shapes[s]).factor))
                for s in s_active
                if 8 <= int(_sym_product(sym_shapes[s]).factor) <= 64
                and s not in remat_step_set
                and s in reg.external_outputs
                and s in dyn_slot_id
                and s != fp16_step
                and plan.steps[s].node.spec.dtype == "float32"
            ]
            if (
                cand_tiled
                and len(cand_tiled) <= 4
                and sum(w_t for _, w_t in cand_tiled) <= 64
            ):
                for s_t, w_t in cand_tiled:
                    tiled_store_steps.add(s_t)
                    max_tiled_w = max(max_tiled_w, w_t)
            s_eval_set = frozenset(all_eval_steps)
            # Reject 1-thread-per-row when it would issue uncoalesced wide (>=16) HBM
            # loads or untiled wide HBM stores, or when every active step already has
            # width >= 8 (where kNodeW=8/16 achieves 100% lane utilization and
            # coalesced memory transactions without SMEM staging).
            has_wide_ext_read = any(
                inp not in s_eval_set
                and inp in dyn_slot_id
                and int(_sym_product(sym_shapes[inp]).factor) >= 16
                for s in s_active
                for inp in plan.steps[s].inputs
            )
            has_narrow_step = any(w < 8 for w in s_widths)
            untiled_store_widths = [
                int(_sym_product(sym_shapes[s]).factor)
                for s in s_active
                if s not in remat_step_set
                and s in reg.external_outputs
                and s in dyn_slot_id
                and s not in tiled_store_steps
            ]
            has_untiled_wide_store = any(w > 16 for w in untiled_store_widths) or (
                any(w >= 8 for w in untiled_store_widths)
                and sum(untiled_store_widths) > 32
            )
            is_scalar_dominated = s_max_w <= 16 or (
                len(s_widths) > 0 and sum(s_widths) <= 8 * len(s_widths)
            )
            use_scalar_row = (
                (not has_heavy_op)
                and has_narrow_step
                and (not has_wide_ext_read)
                and (not has_untiled_wide_store)
                and is_scalar_dominated
                and s_stored_max_w <= 32
                and s_max_w <= 64
                and s_floats <= 64
            )
            if use_scalar_row:
                blk_thr = 256 if s_floats <= 32 else 128
                # Avoid burning 100+ registers hoisting dyn_offs[] when a region touches
                # many slots; __ldg(dyn_offs + sl) hits L1 read-only cache in 1 cycle.
                s_use_offs_ptr = eff_use_offs_ptr
                s_hoisted_offs = "" if s_use_offs_ptr else hoisted_offs
                if tiled_store_steps:
                    blk_thr = 128  # 4 warps * 32 * 65 * 4 B = 33.2 KB <= 48 KB SMEM
                has_tiled = bool(tiled_store_steps)
                tile_stride = (
                    (max_tiled_w + 1) if (max_tiled_w % 2 == 0) else max_tiled_w
                )
                s_body: list[str] = []
                for s in s_active:
                    inner = int(_sym_product(sym_shapes[s]).factor)
                    pre, val = _emit_step_compute_stmt(
                        s,
                        "j",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=s_offs,
                        node_var="node_i",
                        node_sym=reg_sym,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=s_use_offs_ptr,
                        smem_inlines=s_inlines,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                    )
                    stores: list[str] = []
                    s_is_b_sc = plan.steps[s].node.spec.dtype == "bool"
                    if s in s_offs:
                        stores.append(
                            f"sm_node[{s_offs[s]} + j] = ({'val_s ? 1.0f : 0.0f' if s_is_b_sc else 'val_s'});"
                        )
                    is_tiled_s = s in tiled_store_steps
                    if is_tiled_s:
                        stores.append("sm_out_tile[warp_id][lane][j] = val_s;")
                    elif (
                        s not in remat_step_set
                        and s in reg.external_outputs
                        and s in dyn_slot_id
                    ):
                        sl = dyn_slot_id[s]
                        off_e = (
                            f"__ldg(dyn_offs + {sl})"
                            if s_use_offs_ptr
                            else f"dyn_off_{sl}"
                        )
                        if s_is_b_sc:
                            stores.append(
                                f"reinterpret_cast<uint8_t*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = static_cast<uint8_t>(val_s ? 1 : 0);"
                            )
                        else:
                            if not (s == fp16_step and fp16_skip_f32):
                                if s in fp16_dyn_steps:
                                    stores.append(
                                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                                    )
                                else:
                                    stores.append(
                                        f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                                    )
                            if s == fp16_step:
                                stores.append(
                                    f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                                )
                    v_cty_sc = "bool" if s_is_b_sc else "float"
                    inner_block = "\n    ".join(
                        [*pre, f"const {v_cty_sc} val_s = {val};", *stores]
                    )
                    if inner == 1:
                        step_code = (
                            f"  {{\n"
                            f"    const unsigned int j = 0u;\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    elif inner <= 64:
                        step_code = (
                            f"#pragma unroll\n"
                            f"  for (unsigned int j = 0u; j < {inner}u; ++j) {{\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    else:
                        step_code = (
                            f"  for (unsigned int j = 0u; j < {inner}u; ++j) {{\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    if has_tiled:
                        s_body.append(f"  if (active) {{\n{step_code}\n  }}")
                        if is_tiled_s:
                            sl = dyn_slot_id[s]
                            off_e = (
                                f"__ldg(dyn_offs + {sl})"
                                if s_use_offs_ptr
                                else f"dyn_off_{sl}"
                            )
                            if s in fp16_dyn_steps:
                                out_cast_t = f"{lowp_ty}* __restrict__ out_p = reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e}) + static_cast<size_t>(warp_base) * {inner}ULL;"
                                out_wr_t = f"out_p[t] = {lowp_f_to_1}(sm_out_tile[warp_id][r][c]);"
                            else:
                                out_cast_t = f"float* __restrict__ out_p = reinterpret_cast<float*>(dyn_arena + {off_e}) + static_cast<size_t>(warp_base) * {inner}ULL;"
                                out_wr_t = "out_p[t] = sm_out_tile[warp_id][r][c];"
                            s_body.append(
                                f"  __syncwarp(0xffffffffu);\n"
                                f"  {{\n"
                                f"    {out_cast_t}\n"
                                f"    const int tot_t = n_valid * {inner};\n"
                                f"    for (int t = lane; t < tot_t; t += 32) {{\n"
                                f"      const int r = t / {inner};\n"
                                f"      const int c = t - r * {inner};\n"
                                f"      {out_wr_t}\n"
                                f"    }}\n"
                                f"  }}\n"
                                f"  __syncwarp(0xffffffffu);"
                            )
                    else:
                        s_body.append(step_code)
                local_sm_decl = (
                    f"  float sm_node[{s_floats}];\n" if s_floats > 0 else ""
                )
                if has_tiled:
                    tile_decl = f"  __shared__ float sm_out_tile[{blk_thr // 32}][32][{tile_stride}];\n"
                    hdr_idx = (
                        "  const int64_t warp_base = static_cast<int64_t>(blockIdx.x) * blockDim.x + static_cast<int64_t>(threadIdx.x & ~31);\n"
                        "  if (warp_base >= n_nodes) return;\n"
                        "  const int lane = threadIdx.x & 31;\n"
                        "  const int warp_id = threadIdx.x >> 5;\n"
                        "  const int64_t node_i = warp_base + lane;\n"
                        "  const bool active = (node_i < n_nodes);\n"
                        "  const int n_valid = static_cast<int>((n_nodes - warp_base) < 32LL ? (n_nodes - warp_base) : 32LL);\n"
                    )
                else:
                    tile_decl = ""
                    hdr_idx = (
                        "  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        "  if (node_i >= n_nodes) return;\n"
                    )
                ksrc = f"""
__global__ void __launch_bounds__({blk_thr}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{tile_decl}{hdr_idx}{s_hoisted_offs}{local_sm_decl}{chr(10).join(s_body)}
}}
"""
                launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {blk_thr - 1}LL) / {blk_thr}LL);
      {kname}<<<blocks, {blk_thr}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                return ksrc, launch

        # Zero-SMEM lane-private register kernel for multi-width pointwise regions
        # (e.g., gated activation backward slicing width 2*W -> W and concatenating
        # width W + W -> 2*W) where every internal step has width == lane_w or 1
        # and zero cross-lane reductions/contractions exist. Eliminates 10-15 KB
        # SMEM allocation, __syncwarp barriers, and repeated global input reloads.
        _LANE_REG_POINTWISE_OPS = frozenset(
            {
                "add",
                "subtract",
                "multiply",
                "divide",
                "safe_divide",
                "neg",
                "abs",
                "square",
                "sqrt",
                "rsqrt",
                "exp",
                "expm1",
                "log",
                "log1p",
                "sin",
                "cos",
                "tanh",
                "where",
                "less",
                "less_equal",
                "greater",
                "greater_equal",
                "equal",
                "not_equal",
                "logical_and",
                "logical_or",
                "logical_not",
                "maximum",
                "minimum",
                "pow",
                "stop_gradient",
                "cast",
                "constant",
            }
        )
        if (
            active_eval_steps
            and not zero_ins
            and reg.region_id not in fused_dot_epilogue
            and not reg_scatters
            and fused_fp16_info is None
            and all(plan.steps[s].node.spec.dtype == "float32" for s in all_eval_steps)
        ):
            all_eval_set_lr = set(all_eval_steps)
            lr_widths = [
                int(_sym_product(sym_shapes[s]).factor)
                for s in active_eval_steps
                if plan.steps[s].node.op != "concat"
            ]
            cand_w_set = {w for w in lr_widths if w > 1}
            is_multi_w_lr = len(cand_w_set) > 1
            if len(cand_w_set) == 1:
                lane_w_lr = next(iter(cand_w_set))
                can_lane_reg = 8 <= lane_w_lr <= 128
            elif (
                2 <= len(cand_w_set) <= 4
                and not eff_use_offs_ptr
                and all(w % 4 == 0 for w in cand_w_set)
            ):
                # Multi-width zero-SMEM float4/uint2 fast path: when every non-scalar
                # step has width a multiple of 4 <= 128 and no cross-width indexing
                # occurs between distinct widths, launch at max(cand_w_set)//4 threads/node
                # and guard narrower widths with `if (c4 < w4)`.
                lane_w_lr = max(cand_w_set)
                can_lane_reg = 8 <= lane_w_lr <= 128
            else:
                lane_w_lr = 0
                can_lane_reg = False
            lr_concat_outputs: dict[int, tuple[int, ...]] = {}
            lr_concat_seg_w: dict[int, int] = {}

            def _lane_reg_virtual_ok(root_s: int, expected_w: int) -> bool:
                for d_lr in (root_s, *_collect_virtual_deps(plan, root_s)):
                    st_d = plan.steps[d_lr]
                    op_d = st_d.node.op
                    if op_d in _LANE_REG_POINTWISE_OPS:
                        for ch_d in st_d.inputs:
                            if ch_d in all_eval_set_lr or (
                                is_multi_w_lr
                                and ch_d in ext_in_steps
                                and _sym_product(sym_shapes[ch_d]).sym == reg_sym
                            ):
                                w_ch_d = int(_sym_product(sym_shapes[ch_d]).factor)
                                if w_ch_d not in (1, expected_w):
                                    return False
                        continue
                    if op_d in ("reshape", "broadcast"):
                        for ch_d in st_d.inputs:
                            if (
                                ch_d in all_eval_set_lr
                                or (
                                    is_multi_w_lr
                                    and ch_d in ext_in_steps
                                    and _sym_product(sym_shapes[ch_d]).sym == reg_sym
                                )
                            ) and int(_sym_product(sym_shapes[ch_d]).factor) not in (
                                1,
                                expected_w,
                            ):
                                return False
                        continue
                    if op_d == "slice":
                        # Slicing an external tensor along inner axes is lane-private
                        # (each lane j reads start + j); disallow slicing internal steps
                        # whose values only live in lane-private registers.
                        if st_d.inputs[0] in all_eval_set_lr:
                            return False
                        if is_multi_w_lr and int(
                            _sym_product(sym_shapes[d_lr]).factor
                        ) not in (1, expected_w):
                            return False
                        continue
                    if op_d == "runtime_indexed_select":
                        if st_d.inputs[0] in all_eval_set_lr:
                            return False
                        continue
                    return False
                return True

            if can_lane_reg:
                for s in all_eval_steps:
                    st_s = plan.steps[s]
                    op_s = st_s.node.op
                    w_s = int(_sym_product(sym_shapes[s]).factor)
                    if op_s == "concat":
                        ax_c = int(st_s.node.attrs.get("axis", -1))
                        ndim_c = len(sym_shapes[s])
                        if ax_c < 0:
                            ax_c += ndim_c
                        seg_ws_c = {
                            int(_sym_product(sym_shapes[c]).factor) for c in st_s.inputs
                        }
                        seg_w_c = next(iter(seg_ws_c)) if len(seg_ws_c) == 1 else 0
                        if (
                            s in reg.external_outputs
                            and s not in remat_step_set
                            and s in dyn_slot_id
                            and ax_c >= 1
                            and seg_w_c in cand_w_set
                            and (not is_multi_w_lr or seg_w_c % 4 == 0)
                            and all(
                                (
                                    c in all_eval_set_lr
                                    or (not plan.steps[c].virtual and c in dyn_slot_id)
                                    or (
                                        plan.steps[c].virtual
                                        and _lane_reg_virtual_ok(c, seg_w_c)
                                    )
                                )
                                for c in st_s.inputs
                            )
                            and all(
                                cons not in all_eval_set_lr for cons in all_consumers[s]
                            )
                        ):
                            lr_concat_outputs[s] = tuple(st_s.inputs)
                            lr_concat_seg_w[s] = seg_w_c
                            continue
                        can_lane_reg = False
                        break
                    if w_s != 1 and w_s not in cand_w_set:
                        can_lane_reg = False
                        break
                    if not _lane_reg_virtual_ok(s, lane_w_lr if w_s == 1 else w_s):
                        can_lane_reg = False
                        break
            if can_lane_reg and lane_w_lr > 0:
                lr_use_offs_ptr = eff_use_offs_ptr
                lr_hoisted_offs = "" if lr_use_offs_ptr else hoisted_offs
                # Vectorized 4-element-per-thread path (float4 / uint2) when lane_w_lr
                # is a multiple of 4: slashes thread count by 4x, coalesces sliced 2*W
                # BF16/FP32 loads (e.g. SwiGLU / gated-activation backward) into single
                # uint2/float4 loads with automatic CSE, and vectorizes concat stores!
                if lane_w_lr % 4 == 0 and not lr_use_offs_ptr:
                    w4_lr = lane_w_lr // 4
                    in4_lr_steps = sorted(
                        ch
                        for ch in ext_in_steps
                        if plan.steps[ch].node.spec.dtype == "float32"
                        and _sym_product(sym_shapes[ch]).sym == reg_sym
                        and int(_sym_product(sym_shapes[ch]).factor) in cand_w_set
                    )
                    slice_lr_map: dict[int, tuple[int, int, int, int]] = {}
                    for tw_sl in sorted(cand_w_set):
                        for vs_k, (ms_v, ws_v, co_v) in _collect_vec_slice_inputs(
                            tw_sl
                        ).items():
                            slice_lr_map[vs_k] = (ms_v, ws_v, co_v, tw_sl)
                    lr4_loads: list[str] = []
                    for ch in in4_lr_steps:
                        w_ch_lr = int(_sym_product(sym_shapes[ch]).factor)
                        if w_ch_lr == lane_w_lr:
                            lr4_loads.append(_vec_in4_load(ch, "  "))
                        else:
                            sl_ch = dyn_slot_id[ch]
                            w4_ch = w_ch_lr // 4
                            idx_ch = f"(node_i * ({w4_ch}LL) + c4)"
                            if ch in fp16_dyn_steps:
                                lr4_loads.append(
                                    f"  float4 in4_s{ch} = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
                                    f"  if (c4 < {w4_ch}) {{ const uint2 raw16_s{ch} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ch})[{idx_ch}]; "
                                    f"const float2 f16lo_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.x)); "
                                    f"const float2 f16hi_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.y)); "
                                    f"in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y); }}"
                                )
                            else:
                                lr4_loads.append(
                                    f"  float4 in4_s{ch} = (c4 < {w4_ch}) ? reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ch})[{idx_ch}] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                                )
                    for vs_k in sorted(slice_lr_map):
                        ms_v, ws_v, co_v, tw_v = slice_lr_map[vs_k]
                        if tw_v == lane_w_lr:
                            lr4_loads.append(
                                _vec_slice_in4_load(vs_k, ms_v, ws_v, co_v, "c4", "  ")
                            )
                        else:
                            sl_ms = dyn_slot_id[ms_v]
                            w4_v = tw_v // 4
                            sidx4 = f"(node_i * ({ws_v // 4}LL) + ({co_v // 4}LL) + c4)"
                            if ms_v in fp16_dyn_steps:
                                lr4_loads.append(
                                    f"  float4 in4_s{vs_k} = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
                                    f"  if (c4 < {w4_v}) {{ const uint2 raw16_s{vs_k} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ms})[{sidx4}]; "
                                    f"const float2 f16lo_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.x)); "
                                    f"const float2 f16hi_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.y)); "
                                    f"in4_s{vs_k} = make_float4(f16lo_s{vs_k}.x, f16lo_s{vs_k}.y, f16hi_s{vs_k}.x, f16hi_s{vs_k}.y); }}"
                                )
                            else:
                                lr4_loads.append(
                                    f"  float4 in4_s{vs_k} = (c4 < {w4_v}) ? reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ms})[{sidx4}] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                                )
                    lr4_out_decls: list[str] = []
                    lr4_out_stores: list[str] = []
                    lr4_concat_segs: list[tuple[int, int, int, int]] = []
                    for s in all_eval_steps:
                        if s in lr_concat_outputs:
                            sl_c = dyn_slot_id[s]
                            tot_w_c = int(_sym_product(sym_shapes[s]).factor)
                            tot_w4_c = tot_w_c // 4
                            seg_w_c = lr_concat_seg_w[s]
                            seg_w4_c = seg_w_c // 4
                            guard_c = (
                                f"if (c4 < {seg_w4_c}) " if seg_w_c < lane_w_lr else ""
                            )
                            for seg_i, ch_c in enumerate(lr_concat_outputs[s]):
                                lr4_concat_segs.append((s, seg_i, ch_c, tot_w4_c))
                                lr4_out_decls.append(
                                    f"  float out_c_{s}_{seg_i}_0 = 0.0f, out_c_{s}_{seg_i}_1 = 0.0f, out_c_{s}_{seg_i}_2 = 0.0f, out_c_{s}_{seg_i}_3 = 0.0f;"
                                )
                                cidx4 = f"(node_i * ({tot_w4_c}LL) + ({seg_i * seg_w4_c}LL) + c4)"
                                if s in fp16_dyn_steps:
                                    lr4_out_stores.append(
                                        f"  {guard_c}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_c_{s}_{seg_i}_0, out_c_{s}_{seg_i}_1)); "
                                        f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_c_{s}_{seg_i}_2, out_c_{s}_{seg_i}_3)); "
                                        f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                        f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl_c})[{cidx4}] = u; }}"
                                    )
                                else:
                                    lr4_out_stores.append(
                                        f"  {guard_c}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl_c})[{cidx4}] = "
                                        f"make_float4(out_c_{s}_{seg_i}_0, out_c_{s}_{seg_i}_1, out_c_{s}_{seg_i}_2, out_c_{s}_{seg_i}_3);"
                                    )
                        elif (
                            s not in remat_step_set
                            and s in reg.external_outputs
                            and s in dyn_slot_id
                        ):
                            w_s = int(_sym_product(sym_shapes[s]).factor)
                            sl_o = dyn_slot_id[s]
                            if w_s == 1:
                                lr4_out_decls.append(f"  float out_s1_{sl_o} = 0.0f;")
                                if s in fp16_dyn_steps:
                                    lr4_out_stores.append(
                                        f"  if (c4 == 0) reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{sl_o})[node_i] = {lowp_f_to_1}(out_s1_{sl_o});"
                                    )
                                else:
                                    lr4_out_stores.append(
                                        f"  if (c4 == 0) reinterpret_cast<float*>(dyn_arena + dyn_off_{sl_o})[node_i] = out_s1_{sl_o};"
                                    )
                            else:
                                lr4_out_decls.append(
                                    f"  float out_f4_{sl_o}_0 = 0.0f, out_f4_{sl_o}_1 = 0.0f, out_f4_{sl_o}_2 = 0.0f, out_f4_{sl_o}_3 = 0.0f;"
                                )
                                w4_s = w_s // 4
                                oidx4 = (
                                    "idx4"
                                    if w_s == lane_w_lr
                                    else f"(node_i * ({w4_s}LL) + c4)"
                                )
                                guard_o = (
                                    f"if (c4 < {w4_s}) " if w_s < lane_w_lr else ""
                                )
                                if s in fp16_dyn_steps:
                                    lr4_out_stores.append(
                                        f"  {guard_o}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_f4_{sl_o}_0, out_f4_{sl_o}_1)); "
                                        f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_f4_{sl_o}_2, out_f4_{sl_o}_3)); "
                                        f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                        f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl_o})[{oidx4}] = u; }}"
                                    )
                                else:
                                    lr4_out_stores.append(
                                        f"  {guard_o}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl_o})[{oidx4}] = "
                                        f"make_float4(out_f4_{sl_o}_0, out_f4_{sl_o}_1, out_f4_{sl_o}_2, out_f4_{sl_o}_3);"
                                    )
                    comps_lr = ("x", "y", "z", "w")
                    lr4_lanes: list[str] = []
                    for lane_k in range(4):
                        lvars_k: dict[int, str] = {
                            ch: f"in4_s{ch}.{comps_lr[lane_k]}" for ch in in4_lr_steps
                        }
                        for vs_k in sorted(slice_lr_map):
                            lvars_k[vs_k] = f"in4_s{vs_k}.{comps_lr[lane_k]}"
                        for zs in zero_ins:
                            lvars_k[zs] = "0.0f"
                        lane_tmp_k = [0]
                        lr4_lanes.append(f"  {{ // float4 lane {lane_k}")
                        lr4_lanes.append(
                            f"    const unsigned int loc = static_cast<unsigned int>(base_c + {lane_k});"
                        )
                        for s in all_eval_steps:
                            if s in lr_concat_outputs:
                                seg_w_c = lr_concat_seg_w[s]
                                narrow_c = seg_w_c < lane_w_lr
                                if narrow_c:
                                    lr4_lanes.append(f"    if (c4 < {seg_w_c // 4}) {{")
                                pad_c = "      " if narrow_c else "    "
                                for seg_i, ch_c in enumerate(lr_concat_outputs[s]):
                                    if ch_c in lvars_k:
                                        v_c = lvars_k[ch_c]
                                    elif plan.steps[ch_c].virtual:
                                        pre_cc, v_c = _emit_step_compute_stmt(
                                            ch_c,
                                            "loc",
                                            plan=plan,
                                            sym_shapes=sym_shapes,
                                            sym_ids=sym_ids,
                                            uniform_constants=uniform_constants,
                                            static_offsets=static_offsets,
                                            table_offsets=table_offsets,
                                            mutable_static_steps=mutable_static_steps,
                                            dyn_slot_id=dyn_slot_id,
                                            smem_offsets=None,
                                            node_var="node_i",
                                            node_sym=reg_sym,
                                            local_vars=lvars_k,
                                            node_invariant_widths=node_invariant_widths,
                                            use_dyn_offs_ptr=False,
                                            fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                            lowp_is_bf16=use_bf16_gemm,
                                            tmp_counter=lane_tmp_k,
                                        )
                                        for pl in pre_cc:
                                            lr4_lanes.append(f"{pad_c}{pl}")
                                    else:
                                        sl_ch = dyn_slot_id[ch_c]
                                        if ch_c in fp16_dyn_steps:
                                            v_c = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {seg_w_c}ULL + loc))"
                                        else:
                                            v_c = f"__ldg(reinterpret_cast<const float*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {seg_w_c}ULL + loc)"
                                    lr4_lanes.append(
                                        f"{pad_c}out_c_{s}_{seg_i}_{lane_k} = {v_c};"
                                    )
                                if narrow_c:
                                    lr4_lanes.append("    }")
                                continue
                            w_s = int(_sym_product(sym_shapes[s]).factor)
                            pre_lr, val_lr = _emit_step_compute_stmt(
                                s,
                                "0u" if w_s == 1 else "loc",
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                mutable_static_steps=mutable_static_steps,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=None,
                                node_var="node_i",
                                node_sym=reg_sym,
                                local_vars=lvars_k,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=False,
                                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                lowp_is_bf16=use_bf16_gemm,
                                tmp_counter=lane_tmp_k,
                            )
                            vname_k = f"reg_s{s}_{lane_k}"
                            narrow_s = 1 < w_s < lane_w_lr
                            if narrow_s:
                                lr4_lanes.append(f"    float {vname_k} = 0.0f;")
                                lr4_lanes.append(f"    if (c4 < {w_s // 4}) {{")
                                for pl in pre_lr:
                                    lr4_lanes.append(f"      {pl}")
                                lr4_lanes.append(f"      {vname_k} = {val_lr};")
                                lr4_lanes.append("    }")
                            else:
                                for pl in pre_lr:
                                    lr4_lanes.append(f"    {pl}")
                                lr4_lanes.append(
                                    f"    const float {vname_k} = {val_lr};"
                                )
                            lvars_k[s] = vname_k
                            if (
                                s not in remat_step_set
                                and s in reg.external_outputs
                                and s in dyn_slot_id
                            ):
                                sl_o = dyn_slot_id[s]
                                if w_s == 1:
                                    if lane_k == 0:
                                        lr4_lanes.append(
                                            f"    out_s1_{sl_o} = {vname_k};"
                                        )
                                else:
                                    lr4_lanes.append(
                                        f"    out_f4_{sl_o}_{lane_k} = {vname_k};"
                                    )
                        lr4_lanes.append("  }")
                    if (w4_lr & (w4_lr - 1)) == 0:
                        sh_w4 = w4_lr.bit_length() - 1
                        idx_hdr_lr4 = (
                            f"  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            f"  const int64_t total4 = n_nodes << {sh_w4};\n"
                            f"  if (idx4 >= total4) return;\n"
                            f"  const int64_t node_i = idx4 >> {sh_w4};\n"
                            f"  const int c4 = static_cast<int>(idx4 & {w4_lr - 1}LL);\n"
                            f"  const int base_c = c4 * 4;\n"
                        )
                    else:
                        idx_hdr_lr4 = (
                            f"  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            f"  const int64_t total4 = n_nodes * ({w4_lr}LL);\n"
                            f"  if (idx4 >= total4) return;\n"
                            f"  const int64_t node_i = idx4 / ({w4_lr}LL);\n"
                            f"  const int c4 = static_cast<int>(idx4 - node_i * ({w4_lr}LL));\n"
                            f"  const int base_c = c4 * 4;\n"
                        )
                    ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{idx_hdr_lr4}{lr_hoisted_offs}{chr(10).join(lr4_loads)}
{chr(10).join(lr4_out_decls)}
{chr(10).join(lr4_lanes)}
{chr(10).join(lr4_out_stores)}
}}
"""
                    launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total4 = n_nodes * ({w4_lr}LL);
      const int blocks = static_cast<int>((total4 + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                    return ksrc, launch
                lvars_lr: dict[int, str] = {}
                lr_body: list[str] = []
                lr_tmp = [0]
                for s in all_eval_steps:
                    if s in lr_concat_outputs:
                        sl_c = dyn_slot_id[s]
                        off_c = (
                            f"__ldg(dyn_offs + {sl_c})"
                            if lr_use_offs_ptr
                            else f"dyn_off_{sl_c}"
                        )
                        tot_w_c = int(_sym_product(sym_shapes[s]).factor)
                        for seg_i, ch_c in enumerate(lr_concat_outputs[s]):
                            if ch_c in lvars_lr:
                                v_c = lvars_lr[ch_c]
                            elif plan.steps[ch_c].virtual:
                                pre_cc, v_c = _emit_step_compute_stmt(
                                    ch_c,
                                    "j",
                                    plan=plan,
                                    sym_shapes=sym_shapes,
                                    sym_ids=sym_ids,
                                    uniform_constants=uniform_constants,
                                    static_offsets=static_offsets,
                                    table_offsets=table_offsets,
                                    mutable_static_steps=mutable_static_steps,
                                    dyn_slot_id=dyn_slot_id,
                                    smem_offsets=None,
                                    node_var="node_i",
                                    node_sym=reg_sym,
                                    local_vars=lvars_lr,
                                    node_invariant_widths=node_invariant_widths,
                                    use_dyn_offs_ptr=lr_use_offs_ptr,
                                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                    lowp_is_bf16=use_bf16_gemm,
                                    tmp_counter=lr_tmp,
                                )
                                for pl in pre_cc:
                                    lr_body.append(f"  {pl}")
                            else:
                                sl_ch = dyn_slot_id[ch_c]
                                off_ch = (
                                    f"__ldg(dyn_offs + {sl_ch})"
                                    if lr_use_offs_ptr
                                    else f"dyn_off_{sl_ch}"
                                )
                                if ch_c in fp16_dyn_steps:
                                    v_c = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_ch}) + static_cast<size_t>(node_i) * {lane_w_lr}ULL + j))"
                                else:
                                    v_c = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_ch}) + static_cast<size_t>(node_i) * {lane_w_lr}ULL + j)"
                            col_off = (
                                f"{seg_i * lane_w_lr}ULL + j" if seg_i > 0 else "j"
                            )
                            if s in fp16_dyn_steps:
                                lr_body.append(
                                    f"  reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_c})[static_cast<size_t>(node_i) * {tot_w_c}ULL + {col_off}] = {lowp_f_to_1}({v_c});"
                                )
                            else:
                                lr_body.append(
                                    f"  reinterpret_cast<float*>(dyn_arena + {off_c})[static_cast<size_t>(node_i) * {tot_w_c}ULL + {col_off}] = {v_c};"
                                )
                        continue
                    w_s = int(_sym_product(sym_shapes[s]).factor)
                    pre_lr, val_lr = _emit_step_compute_stmt(
                        s,
                        "0u" if w_s == 1 else "j",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var="node_i",
                        node_sym=reg_sym,
                        local_vars=lvars_lr,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=lr_use_offs_ptr,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=lr_tmp,
                    )
                    for pl in pre_lr:
                        lr_body.append(f"  {pl}")
                    vname_lr = f"reg_s{s}"
                    lr_body.append(f"  const float {vname_lr} = {val_lr};")
                    lvars_lr[s] = vname_lr
                    if (
                        s not in remat_step_set
                        and s in reg.external_outputs
                        and s in dyn_slot_id
                    ):
                        sl_o = dyn_slot_id[s]
                        off_o = (
                            f"__ldg(dyn_offs + {sl_o})"
                            if lr_use_offs_ptr
                            else f"dyn_off_{sl_o}"
                        )
                        if w_s == 1:
                            if s in fp16_dyn_steps:
                                lr_body.append(
                                    f"  if (j == 0u) reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_o})[node_i] = {lowp_f_to_1}({vname_lr});"
                                )
                            else:
                                lr_body.append(
                                    f"  if (j == 0u) reinterpret_cast<float*>(dyn_arena + {off_o})[node_i] = {vname_lr};"
                                )
                        elif s in fp16_dyn_steps:
                            lr_body.append(
                                f"  reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_o})[static_cast<size_t>(node_i) * {w_s}ULL + j] = {lowp_f_to_1}({vname_lr});"
                            )
                        else:
                            lr_body.append(
                                f"  reinterpret_cast<float*>(dyn_arena + {off_o})[static_cast<size_t>(node_i) * {w_s}ULL + j] = {vname_lr};"
                            )
                if (lane_w_lr & (lane_w_lr - 1)) == 0:
                    sh_lr = lane_w_lr.bit_length() - 1
                    idx_hdr_lr = (
                        f"  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  const int64_t total = n_nodes << {sh_lr};\n"
                        f"  if (tid >= total) return;\n"
                        f"  const int64_t node_i = tid >> {sh_lr};\n"
                        f"  const unsigned int j = static_cast<unsigned int>(tid & {lane_w_lr - 1}LL);\n"
                    )
                else:
                    idx_hdr_lr = (
                        f"  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  const int64_t total = n_nodes * {lane_w_lr}LL;\n"
                        f"  if (tid >= total) return;\n"
                        f"  const int64_t node_i = tid / {lane_w_lr}LL;\n"
                        f"  const unsigned int j = static_cast<unsigned int>(tid - node_i * {lane_w_lr}LL);\n"
                    )
                ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{idx_hdr_lr}{lr_hoisted_offs}{chr(10).join(lr_body)}
}}
"""
                launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total = n_nodes * {lane_w_lr}LL;
      const int blocks = static_cast<int>((total + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                return ksrc, launch

        # Derive per-block SMEM occupancy thresholds from the shared CudaTargetInfo.
        # Prefer full 32-thread warp-per-atom (kNodeW=32) when wide steps (>=16) dominate
        # the region's work, otherwise fall back to kNodeW=8 (16 rows/block) so narrow
        # steps do not waste 75%+ of warp lanes.
        smem_per_sm_nl = int(getattr(plan.target, "shared_memory_per_sm", 102400))
        max_static_smem = min(
            48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
        )
        nl_target_ctas = min(
            5, max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))
        )
        # Keep per-block static SMEM within `shared_memory_per_sm // nl_target_ctas`
        # so multi-CTA residency is sustained across SM generations.
        target_smem_blk = min(smem_per_sm_nl // nl_target_ctas, max_static_smem)
        opt_stage_smem_blk = target_smem_blk
        smem_f = max(4, reg.smem_floats)
        reg_mma_specs = [
            inline_mma_absorbed[s]
            for s in active_eval_steps
            if s in inline_mma_absorbed
        ]
        has_inline_mma = bool(reg_mma_specs)
        step_ws = [int(_sym_product(sym_shapes[s]).factor) for s in active_eval_steps]
        max_inner = max(step_ws, default=0)
        wide_work = sum(w for w in step_ws if w >= 16)
        narrow_work = sum(w for w in step_ws if w < 16)
        prefer_w32 = (
            has_inline_mma
            or bool(reg_scatters)
            or (max_inner >= 32 and (max_inner >= 64 or wide_work >= narrow_work))
        )

        # Per-step lane-register promotion for kNodeW=32 regions (runs BEFORE
        # SMEM operand staging so freeing SMEM via register promotion creates
        # extra headroom for staging contraction operands without dropping
        # block occupancy).
        nl_reg_promoted: dict[int, int] = {}
        nl_reg_var_names: dict[int, str] = {}
        nl_local_vars: dict[int, str] = {}
        nl_reg_decls: list[str] = []
        eff_smem_offsets: dict[int, int] = dict(reg.smem_offsets)
        for _s_al_init in all_eval_steps:
            if _s_al_init in reg.smem_aliases and plan.steps[_s_al_init].inputs:
                _al_src_init = plan.steps[_s_al_init].inputs[0]
                if _al_src_init in eff_smem_offsets:
                    eff_smem_offsets[_s_al_init] = eff_smem_offsets[_al_src_init]
        smem_alias_targets_nl = {
            plan.steps[al].inputs[0] for al in reg.smem_aliases if plan.steps[al].inputs
        }
        if not has_inline_mma:
            step_direct_or_virt_consumers: dict[int, list[tuple[int, bool, bool]]] = {
                s_c: [] for s_c in active_eval_steps if s_c in reg.smem_offsets
            }
            ext_direct_or_virt_consumers: dict[int, list[tuple[int, bool, bool]]] = {
                e_c: [] for e_c in ext_in_steps if not plan.steps[e_c].virtual
            }
            _LANE_PRES_OPS = _LANE_REG_POINTWISE_OPS | {
                "reshape",
                "cast",
                "stop_gradient",
            }

            def _is_unit_extent_reduce(st_idx: int) -> bool:
                nd_r = plan.steps[st_idx].node
                if nd_r.op != "reduce" or not plan.steps[st_idx].inputs:
                    return False
                in_sh = sym_shapes[plan.steps[st_idx].inputs[0]]
                axes_r = nd_r.attrs.get("axes", ())
                return bool(axes_r) and all(
                    in_sh[int(ax)].is_static and in_sh[int(ax)].factor == 1
                    for ax in axes_r
                )

            def _is_outer32_reduce(st_idx: int) -> bool:
                """True if reduce preserves inner-32 lane alignment with unrolled outer loop."""
                nd_r = plan.steps[st_idx].node
                if (
                    nd_r.op != "reduce"
                    or not plan.steps[st_idx].inputs
                    or nd_r.spec.dtype != "float32"
                    or _accumulation_dtype(plan, st_idx) != "float32"
                ):
                    return False
                out_w_r = int(_sym_product(sym_shapes[st_idx]).factor)
                if out_w_r < 32 or (out_w_r % 32) != 0:
                    return False
                in_sh = sym_shapes[plan.steps[st_idx].inputs[0]]
                axes_r = tuple(int(a) for a in nd_r.attrs.get("axes", ()))
                if not axes_r:
                    return False
                red_p = 1
                for ax in axes_r:
                    if not in_sh[ax].is_static:
                        return False
                    red_p *= int(in_sh[ax].factor)
                    tail_p = 1
                    for d_t in in_sh[ax + 1 :]:
                        if not d_t.is_static:
                            return False
                        tail_p *= int(d_t.factor)
                    if (tail_p % 32) != 0:
                        return False
                return 1 <= red_p <= 16

            def _is_identity_view_step(st_idx: int) -> bool:
                """Return True if virtual/alias step preserves exact flat lane index ``j``."""
                st_v = plan.steps[st_idx]
                op_v = st_v.node.op
                if op_v in _LANE_PRES_OPS:
                    return True
                if op_v == "broadcast" and len(st_v.inputs) == 1:
                    return _sym_product(sym_shapes[st_idx]) == _sym_product(
                        sym_shapes[st_v.inputs[0]]
                    )
                if op_v == "transpose" and len(st_v.inputs) == 1:
                    in_sh_t = sym_shapes[st_v.inputs[0]]
                    axes_t = tuple(int(a) for a in st_v.node.attrs.get("axes", ()))
                    non_unit_t = [
                        a
                        for a in axes_t
                        if not (in_sh_t[a].is_static and in_sh_t[a].factor == 1)
                    ]
                    return non_unit_t == sorted(non_unit_t)
                return False

            def _is_lane32_view_step(st_idx: int) -> bool:
                """True if virtual/alias step preserves inner-32 lane offset (``flat % 32 == l_lane``)."""
                if _is_identity_view_step(st_idx):
                    return True
                st_v = plan.steps[st_idx]
                op_v = st_v.node.op
                if op_v == "slice" and len(st_v.inputs) == 1:
                    in_sh = sym_shapes[st_v.inputs[0]]
                    nd_in_sh = plan.steps[st_v.inputs[0]].node.spec.shape
                    ranges_v = tuple(st_v.node.attrs.get("ranges", ()))
                    if len(ranges_v) != len(in_sh):
                        return False
                    stride = 1
                    for ax in range(len(in_sh) - 1, -1, -1):
                        lo_v, hi_v = int(ranges_v[ax][0]), int(ranges_v[ax][1])
                        if lo_v != 0 or hi_v != int(nd_in_sh[ax]):
                            if (stride % 32) != 0:
                                return False
                        if not in_sh[ax].is_static:
                            break
                        stride *= int(in_sh[ax].factor)
                    return True
                if op_v == "concat" and st_v.inputs:
                    ax_c = int(st_v.node.attrs["axis"])
                    out_sh = sym_shapes[st_idx]
                    tail = out_sh[ax_c + 1 :]
                    if all(d.is_static for d in tail):
                        tail_w = 1
                        for d in tail:
                            tail_w *= int(d.factor)
                        return (tail_w % 32) == 0
                    return False
                if op_v == "broadcast" and len(st_v.inputs) == 1:
                    in_sh = sym_shapes[st_v.inputs[0]]
                    out_sh = sym_shapes[st_idx]
                    axes_b = tuple(int(a) for a in st_v.node.attrs.get("axes", ()))
                    if (
                        in_sh
                        and out_sh
                        and axes_b
                        and axes_b[-1] == len(out_sh) - 1
                        and in_sh[-1].is_static
                        and out_sh[-1] == in_sh[-1]
                        and (int(in_sh[-1].factor) % 32) == 0
                    ):
                        return True
                return False

            for u_c in active_eval_steps:
                u_op = plan.steps[u_c].node.op
                u_w_c = int(_sym_product(sym_shapes[u_c]).factor)
                u_pres = u_op in _LANE_PRES_OPS or _is_unit_extent_reduce(u_c)
                u_l32 = (
                    (u_w_c >= 32)
                    and ((u_w_c % 32) == 0)
                    and (u_pres or _is_lane32_view_step(u_c) or _is_outer32_reduce(u_c))
                )
                stack_u: list[tuple[int, bool, bool]] = [(u_c, u_pres, u_l32)]
                seen_u: set[tuple[int, bool, bool]] = set()
                while stack_u:
                    cur_u, pres_ok, l32_ok = stack_u.pop()
                    if (cur_u, pres_ok, l32_ok) in seen_u:
                        continue
                    seen_u.add((cur_u, pres_ok, l32_ok))
                    for ch_u in support_step_dep_overrides.get(
                        cur_u, plan.steps[cur_u].inputs
                    ):
                        if ch_u in step_direct_or_virt_consumers:
                            step_direct_or_virt_consumers[ch_u].append(
                                (u_c, pres_ok, l32_ok)
                            )
                        elif ch_u in ext_direct_or_virt_consumers:
                            ext_direct_or_virt_consumers[ch_u].append(
                                (u_c, pres_ok, l32_ok)
                            )
                        elif (
                            plan.steps[ch_u].virtual
                            or ch_u in reg.smem_inlines
                            or ch_u in reg.smem_aliases
                        ):
                            ch_pres = pres_ok and _is_identity_view_step(ch_u)
                            ch_l32 = l32_ok and _is_lane32_view_step(ch_u)
                            stack_u.append((ch_u, ch_pres, ch_l32))
            # Derive per-lane promoted register budget from CudaTargetInfo
            # registers/SM and track PEAK-LIVE overlapping register intervals
            # so sequentially non-overlapping multi-row arrays reuse registers
            # without dropping multi-CTA residency.
            _regs_per_sm_nl = int(getattr(plan.target, "registers_per_sm", 65536))
            _target_threads_nl = (
                min(4, max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16))))
                * 256
            )
            _regs_per_thr_nl = _regs_per_sm_nl // max(1, _target_threads_nl)
            reg_budget_floats = max(8, min(24, _regs_per_thr_nl - 40))
            multi_row_reg_budget = max(0, min(18, _regs_per_thr_nl - 46))
            _pos_of_reg = {s_r: idx_r for idx_r, s_r in enumerate(active_eval_steps)}
            _live_reg_iv: list[tuple[int, int, int]] = []
            _live_mr_iv: list[tuple[int, int, int]] = []

            def _peak_with(
                ivs: list[tuple[int, int, int]], b_new: int, d_new: int, nf_new: int
            ) -> int:
                pts = [b_new] + [b for b, d, _ in ivs if b_new <= b <= d_new]
                return max(
                    (sum(nf for b, d, nf in ivs if b <= t <= d) + nf_new for t in pts),
                    default=nf_new,
                )

            def _unwrap_lane_mm_in(ch_raw: int) -> int | None:
                cur = ch_raw
                while plan.steps[cur].virtual:
                    nd_c = plan.steps[cur].node
                    if (
                        nd_c.op in ("reshape", "stop_gradient")
                        and len(plan.steps[cur].inputs) == 1
                    ):
                        cur = plan.steps[cur].inputs[0]
                    else:
                        return None
                return cur

            def _is_lane_aligned_mm_producer(st_idx: int, m_rows: int) -> bool:
                """True if ``st_idx`` lowers via Path-B/direct-sparse (M, K)@(K, 32)->(M, 32)."""
                if not prefer_w32 or m_rows < 4:
                    return False
                st_m = plan.steps[st_idx]
                if (
                    st_m.node.op != "einsum"
                    or len(st_m.inputs) != 2
                    or st_m.node.spec.dtype != "float32"
                    or _accumulation_dtype(plan, st_idx) != "float32"
                ):
                    return False
                sh_m = sym_shapes[st_idx]
                a_m = st_m.node.attrs
                out_l = tuple(a_m["output"])
                if not (
                    len(out_l) == 3
                    and len(sh_m) == 3
                    and sh_m[0].sym == reg_sym
                    and sh_m[0].factor == 1
                    and sh_m[1].is_static
                    and sh_m[2].is_static
                    and int(sh_m[1].factor) == m_rows
                    and int(sh_m[2].factor) == 32
                ):
                    return False
                in0, in1 = st_m.inputs
                l0, l1 = tuple(a_m["labels"][0]), tuple(a_m["labels"][1])
                sh0, sh1 = sym_shapes[in0], sym_shapes[in1]
                if not (
                    len(l0) == 3
                    and len(l1) == 3
                    and l0[0] == out_l[0]
                    and l1[0] == out_l[0]
                    and sh0[0].sym == reg_sym
                    and sh0[0].factor == 1
                    and sh1[0].sym == reg_sym
                    and sh1[0].factor == 1
                    and all(d.is_static for d in sh0[1:])
                    and all(d.is_static for d in sh1[1:])
                    and plan.steps[in0].node.spec.dtype == "float32"
                    and plan.steps[in1].node.spec.dtype == "float32"
                ):
                    return False
                # Verify operand layout matches Path-B NN/TN or direct-sparse A.
                m_l, n_l = out_l[1], out_l[2]
                ds_info = direct_sparse_a_info.get(st_idx)
                if l1[2] == n_l and l1[1] not in out_l:
                    k_l = l1[1]
                    k_v = int(sh1[1].factor)
                    a_ok = (l0[1] == m_l and l0[2] == k_l) or (
                        l0[1] == k_l and l0[2] == m_l
                    )
                    if not a_ok or not (4 <= k_v <= 28):
                        return False
                    if ds_info is not None and ds_info[0] == 0:
                        return _unwrap_lane_mm_in(in1) is not None
                    u0, u1 = _unwrap_lane_mm_in(in0), _unwrap_lane_mm_in(in1)
                    return (
                        u0 is not None
                        and u1 is not None
                        and (u0 in reg.smem_offsets or u0 in dyn_slot_id)
                        and (
                            u1 in reg.smem_offsets
                            or u1 in dyn_slot_id
                            or u1 in nl_reg_promoted
                        )
                    )
                if l0[2] == n_l and l0[1] not in out_l:
                    k_l = l0[1]
                    k_v = int(sh0[1].factor)
                    a_ok = (l1[1] == m_l and l1[2] == k_l) or (
                        l1[1] == k_l and l1[2] == m_l
                    )
                    if not a_ok or not (4 <= k_v <= 28):
                        return False
                    if ds_info is not None and ds_info[0] == 1:
                        return _unwrap_lane_mm_in(in0) is not None
                    u0, u1 = _unwrap_lane_mm_in(in0), _unwrap_lane_mm_in(in1)
                    return (
                        u0 is not None
                        and u1 is not None
                        and (u1 in reg.smem_offsets or u1 in dyn_slot_id)
                        and (
                            u0 in reg.smem_offsets
                            or u0 in dyn_slot_id
                            or u0 in nl_reg_promoted
                        )
                    )
                return False

            def _is_lane_aligned_mm_consumer(
                u_c: int, src_step: int, m_rows: int
            ) -> bool:
                """True if ``u_c`` only reads ``src_step`` at lane-aligned ``(row, l_lane)``."""
                st_m = plan.steps[u_c]
                if (
                    st_m.node.op != "einsum"
                    or len(st_m.inputs) != 2
                    or st_m.node.spec.dtype != "float32"
                    or _accumulation_dtype(plan, u_c) != "float32"
                ):
                    return False
                sh_m = sym_shapes[u_c]
                a_m = st_m.node.attrs
                out_l = tuple(a_m["output"])
                if not (
                    len(out_l) == 3
                    and len(sh_m) == 3
                    and sh_m[0].sym == reg_sym
                    and sh_m[0].factor == 1
                    and sh_m[1].is_static
                    and sh_m[2].is_static
                    and int(sh_m[1].factor) * int(sh_m[2].factor) >= 16
                ):
                    return False
                m_u, n_u = int(sh_m[1].factor), int(sh_m[2].factor)
                in0, in1 = st_m.inputs
                l0, l1 = tuple(a_m["labels"][0]), tuple(a_m["labels"][1])
                sh0, sh1 = sym_shapes[in0], sym_shapes[in1]
                if not (
                    len(l0) == 3
                    and len(l1) == 3
                    and l0[0] == out_l[0]
                    and l1[0] == out_l[0]
                    and sh0[0].sym == reg_sym
                    and sh0[0].factor == 1
                    and sh1[0].sym == reg_sym
                    and sh1[0].factor == 1
                    and all(d.is_static for d in sh0[1:])
                    and all(d.is_static for d in sh1[1:])
                    and plan.steps[in0].node.spec.dtype == "float32"
                    and plan.steps[in1].node.spec.dtype == "float32"
                ):
                    return False
                # Reject if src_step is also used as a sparse support backing source.
                ds_info = direct_sparse_a_info.get(u_c)
                if ds_info is not None and src_step in ds_info[3]:
                    return False
                u0 = (
                    -1
                    if (ds_info is not None and ds_info[0] == 0)
                    else _unwrap_lane_mm_in(in0)
                )
                u1 = (
                    -1
                    if (ds_info is not None and ds_info[0] == 1)
                    else _unwrap_lane_mm_in(in1)
                )
                if u0 is None or u1 is None:
                    return False
                if (
                    u0 >= 0
                    and u0 != src_step
                    and u0 not in reg.smem_offsets
                    and u0 not in dyn_slot_id
                    and u0 not in nl_reg_promoted
                ) or (
                    u1 >= 0
                    and u1 != src_step
                    and u1 not in reg.smem_offsets
                    and u1 not in dyn_slot_id
                    and u1 not in nl_reg_promoted
                ):
                    return False
                m_l, n_l = out_l[1], out_l[2]
                # Path-A NT: (M, 32) @ (N, 32)^T -> both A and B accessed at (row, l_lane).
                if (
                    m_u >= 4
                    and n_u >= 4
                    and l0[2] == l1[2]
                    and l0[2] not in out_l
                    and int(sh0[2].factor) == 32
                    and int(sh1[2].factor) == 32
                    and (
                        (l0[1] == m_l and l1[1] == n_l)
                        or (l0[1] == n_l and l1[1] == m_l)
                    )
                ):
                    ok0 = u0 != src_step or int(sh0[1].factor) == m_rows
                    ok1 = u1 != src_step or int(sh1[1].factor) == m_rows
                    return ok0 and ok1 and (u0 == src_step or u1 == src_step)
                # Path-B / direct-sparse NN/TN: (M, K) @ (K, 32) -> only B accessed at (row, col=l_lane).
                if m_u >= 4 and n_u == 32:
                    if (
                        l1[2] == n_l
                        and l1[1] not in out_l
                        and u1 == src_step
                        and u0 != src_step
                    ):
                        k_l = l1[1]
                        k_v = int(sh1[1].factor)
                        return (
                            k_v == m_rows
                            and 4 <= k_v <= 28
                            and (
                                (l0[1] == m_l and l0[2] == k_l)
                                or (l0[1] == k_l and l0[2] == m_l)
                            )
                        )
                    if (
                        l0[2] == n_l
                        and l0[1] not in out_l
                        and u0 == src_step
                        and u1 != src_step
                    ):
                        k_l = l0[1]
                        k_v = int(sh0[1].factor)
                        return (
                            k_v == m_rows
                            and 4 <= k_v <= 28
                            and (
                                (l1[1] == m_l and l1[2] == k_l)
                                or (l1[1] == k_l and l1[2] == m_l)
                            )
                        )
                return False

            def _is_lane_aligned_full_reduce_consumer(
                u_c: int, src_step: int, w_src: int
            ) -> bool:
                """True if ``u_c`` is an inner-1 full reduction accessing ``src_step``
                strictly at lane-aligned ``red_r = (_rr << 5) + l_lane``."""
                st_r = plan.steps[u_c]
                if (
                    st_r.node.op != "reduce"
                    or st_r.node.spec.dtype != "float32"
                    or _accumulation_dtype(plan, u_c) != "float32"
                    or int(_sym_product(sym_shapes[u_c]).factor) != 1
                    or not st_r.inputs
                ):
                    return False
                ch_r = st_r.inputs[0]
                sh_ch = sym_shapes[ch_r]
                _, eff_ch = _local_eff_shape(sh_ch, reg_sym)
                if not (
                    all(d.is_static for d in eff_ch)
                    and int(_sym_product(eff_ch).factor) == w_src
                ):
                    return False
                # Verify every path from ch_r down to src_step preserves flat
                # element index (mod 32 == l_lane); ignore sibling branches
                # (such as a gathered weight/grad operand) that never reach src_step.
                _R_PRES = _LANE_PRES_OPS | {
                    "reshape",
                    "cast",
                    "stop_gradient",
                    "broadcast",
                }
                _reach_cache: dict[int, bool] = {}

                def _reaches_src(st_k: int) -> bool:
                    if st_k == src_step:
                        return True
                    if st_k in _reach_cache:
                        return _reach_cache[st_k]
                    _reach_cache[st_k] = False
                    if not (
                        plan.steps[st_k].virtual
                        or st_k in reg.smem_inlines
                        or st_k in reg.smem_aliases
                        or st_k == ch_r
                    ):
                        return False
                    hit = any(_reaches_src(c_k) for c_k in plan.steps[st_k].inputs)
                    _reach_cache[st_k] = hit
                    return hit

                if not _reaches_src(ch_r):
                    return False
                _stk_r = [ch_r]
                _vis_r: set[int] = set()
                while _stk_r:
                    _cur_r = _stk_r.pop()
                    if _cur_r == src_step or _cur_r in _vis_r:
                        continue
                    _vis_r.add(_cur_r)
                    _cnd = plan.steps[_cur_r].node
                    if _cnd.op not in _R_PRES:
                        return False
                    if _cnd.op == "broadcast":
                        _b_in = plan.steps[_cur_r].inputs[0]
                        _b_sh = sym_shapes[_b_in]
                        if (
                            _b_in == src_step
                            and int(_sym_product(_b_sh).factor) != w_src
                        ):
                            return False
                    for _sub_r in plan.steps[_cur_r].inputs:
                        if _sub_r != src_step and _reaches_src(_sub_r):
                            _stk_r.append(_sub_r)
                return True

            # Map each promoted multi-row register array's last-use position and
            # interval index so dying same-width register arrays can be reused
            # in-place by lane-preserving consumers (0 extra registers, 0 SMEM).
            _reg_arr_last_pos: dict[int, int] = {}
            _reg_arr_iv_idx: dict[str, tuple[int, int]] = {}
            _reg_arr_dead_step: dict[str, int] = {}

            for s_p in active_eval_steps:
                if (
                    s_p not in reg.smem_offsets
                    or s_p in smem_alias_targets_nl
                    or plan.steps[s_p].node.spec.dtype != "float32"
                ):
                    continue
                op_p = plan.steps[s_p].node.op
                is_unit_red_p = _is_unit_extent_reduce(s_p)
                is_outer32_red_p = _is_outer32_reduce(s_p)
                if op_p == "reduce" and not (is_unit_red_p or is_outer32_red_p):
                    continue
                w_p = int(_sym_product(sym_shapes[s_p]).factor)
                cons_list = step_direct_or_virt_consumers.get(s_p, [])
                if not cons_list:
                    continue
                b_p = _pos_of_reg[s_p]
                d_p = max(_pos_of_reg[u_c] for u_c, _, _ in cons_list)
                if w_p == 1:
                    if op_p == "einsum":
                        continue
                    # Uniform scalar promotion: every lane computes the identical
                    # scalar in a per-lane register, eliminating `if (l_lane < 1)`
                    # divergence, SMEM traffic, and intra-warp `__syncwarp` barriers!
                    if (
                        s_p in reg.external_outputs
                        or plan.steps[s_p].node.spec.dtype != "float32"
                        or _peak_with(_live_reg_iv, b_p, d_p, 1) > reg_budget_floats
                    ):
                        continue
                    # Promote uniform scalars across all kNodeW widths whenever
                    # consumers read through elementwise or warp-reduce paths
                    # (both receive local_vars=nl_local_vars), avoiding SMEM
                    # padding and intra-warp barriers on narrow-lane regions.
                    if all(
                        plan.steps[u_c].node.op != "einsum" for u_c, _, _ in cons_list
                    ):
                        nl_reg_promoted[s_p] = 1
                        _live_reg_iv.append((b_p, d_p, 1))
                        nl_reg_decls.append(f"  float reg_s{s_p} = 0.0f;")
                        nl_local_vars[s_p] = f"reg_s{s_p}"
                    continue
                if not prefer_w32 or (w_p % 32) != 0:
                    continue
                need_rf = w_p // 32
                if need_rf in (1, 2):
                    if (
                        op_p == "einsum"
                        or _peak_with(_live_reg_iv, b_p, d_p, need_rf)
                        > reg_budget_floats
                    ):
                        continue
                    prod_ok_12 = (
                        (op_p in _LANE_PRES_OPS)
                        or _is_lane32_view_step(s_p)
                        or op_p == "scatter_add"
                        or is_unit_red_p
                        or is_outer32_red_p
                    )
                    if not prod_ok_12:
                        continue
                    if all(
                        (pres_ok and int(_sym_product(sym_shapes[u_c]).factor) == w_p)
                        or l32_ok
                        for u_c, pres_ok, l32_ok in cons_list
                    ):
                        nl_reg_promoted[s_p] = w_p
                        _live_reg_iv.append((b_p, d_p, need_rf))
                        if w_p == 32:
                            nl_reg_decls.append(f"  float reg_s{s_p} = 0.0f;")
                            nl_local_vars[s_p] = f"reg_s{s_p}"
                        else:
                            nl_reg_decls.append(
                                f"  float reg_s{s_p}[2] = {{0.0f, 0.0f}};"
                            )
                            nl_local_vars[s_p] = f"reg_s{s_p}[({{z}}) >> 5u]"
                elif 3 <= need_rf <= 9:
                    # Lane-aligned multi-row (M, 32) register-array promotion:
                    # eliminates large per-row SMEM buffers, STS/LDS traffic, and
                    # __syncwarp barriers when producer and every consumer access
                    # strictly at `(row, l_lane)`.
                    prod_ok = (
                        (op_p in _LANE_PRES_OPS)
                        or _is_lane32_view_step(s_p)
                        or op_p == "scatter_add"
                        or is_unit_red_p
                        or is_outer32_red_p
                        or _is_lane_aligned_mm_producer(s_p, need_rf)
                    )
                    if not prod_ok:
                        continue
                    if not all(
                        (pres_ok and int(_sym_product(sym_shapes[u_c]).factor) == w_p)
                        or l32_ok
                        or _is_lane_aligned_mm_consumer(u_c, s_p, need_rf)
                        or _is_lane_aligned_full_reduce_consumer(u_c, s_p, w_p)
                        for u_c, pres_ok, l32_ok in cons_list
                    ):
                        continue
                    # Check if a dying same-width register array can be reused
                    # in-place by this lane-preserving step (0 extra registers!).
                    _reuse_var: str | None = None
                    if op_p in _LANE_PRES_OPS or is_unit_red_p:
                        for _cand_v, _cand_s in list(_reg_arr_dead_step.items()):
                            if (
                                nl_reg_promoted.get(_cand_s) == w_p
                                and _reg_arr_last_pos.get(_cand_s) == b_p
                            ):
                                _c_recs_r = [
                                    p_ok
                                    for u_c, p_ok, _ in step_direct_or_virt_consumers.get(
                                        _cand_s, []
                                    )
                                    if u_c == s_p
                                ]
                                if _c_recs_r and all(_c_recs_r):
                                    _reuse_var = _cand_v
                                    break
                    if _reuse_var is not None:
                        _r_i, _m_i = _reg_arr_iv_idx[_reuse_var]
                        _ob, _od, _onf = _live_reg_iv[_r_i]
                        _live_reg_iv[_r_i] = (_ob, max(_od, d_p), _onf)
                        _mb, _md, _mnf = _live_mr_iv[_m_i]
                        _live_mr_iv[_m_i] = (_mb, max(_md, d_p), _mnf)
                        nl_reg_promoted[s_p] = w_p
                        nl_reg_var_names[s_p] = _reuse_var
                        nl_local_vars[s_p] = f"{_reuse_var}[({{z}}) >> 5u]"
                        _reg_arr_last_pos[s_p] = d_p
                        _reg_arr_dead_step[_reuse_var] = s_p
                        continue
                    if (
                        _peak_with(_live_reg_iv, b_p, d_p, need_rf) > reg_budget_floats
                        or _peak_with(_live_mr_iv, b_p, d_p, need_rf)
                        > multi_row_reg_budget
                    ):
                        continue
                    _vname_p = f"reg_s{s_p}"
                    nl_reg_promoted[s_p] = w_p
                    nl_reg_var_names[s_p] = _vname_p
                    _r_idx_p = len(_live_reg_iv)
                    _m_idx_p = len(_live_mr_iv)
                    _live_reg_iv.append((b_p, d_p, need_rf))
                    _live_mr_iv.append((b_p, d_p, need_rf))
                    _reg_arr_iv_idx[_vname_p] = (_r_idx_p, _m_idx_p)
                    _reg_arr_last_pos[s_p] = d_p
                    _reg_arr_dead_step[_vname_p] = s_p
                    nl_reg_decls.append(f"  float {_vname_p}[{need_rf}] = {{}};")
                    nl_local_vars[s_p] = f"{_vname_p}[({{z}}) >> 5u]"
            if any(s_r in reg.smem_offsets for s_r in active_eval_steps):
                rem_smem_steps = [
                    s_r
                    for s_r in active_eval_steps
                    if s_r in reg.smem_offsets and s_r not in nl_reg_promoted
                ]
                pos_of_nl = {s_r: idx_r for idx_r, s_r in enumerate(active_eval_steps)}
                last_use_nl: dict[int, int] = {
                    s_r: pos_of_nl[s_r] for s_r in rem_smem_steps
                }
                for s_r in rem_smem_steps:
                    for u_c, _, _ in step_direct_or_virt_consumers.get(s_r, []):
                        if pos_of_nl[u_c] > last_use_nl[s_r]:
                            last_use_nl[s_r] = pos_of_nl[u_c]
                    if s_r in smem_alias_targets_nl:
                        last_use_nl[s_r] = len(active_eval_steps) - 1
                new_smem_offs: dict[int, int] = {}
                live_iv: list[tuple[int, int, int, int]] = []
                new_smem_peak = 0
                # Also record coalesced in-place chains so if online first-fit
                # fragments SMEM above the 8-node/CTA occupancy threshold, an
                # offline descending-size allocator can eliminate fragmentation.
                _chain_of: dict[int, int] = {}
                _chains: list[list[typing.Any]] = []
                for s_r in rem_smem_steps:
                    cur_pos = pos_of_nl[s_r]
                    live_iv = [iv for iv in live_iv if iv[2] >= cur_pos]
                    w_sr_raw = int(_sym_product(sym_shapes[s_r]).factor)
                    sz_r = (w_sr_raw + 3) & ~3
                    # Lane-preserving pointwise steps (and provably static extent-1
                    # reductions) can safely overwrite a same-width SMEM operand
                    # in-place when this step is its final consumer. Similarly,
                    # single-pass Path-B 2D matmuls (N == 32, 4 <= K <= 28) preload
                    # all K elements of each lane's column `b_col[0..K-1]` into
                    # registers before any store, so they can safely overwrite a
                    # dying B operand (`iv1 - iv0 >= sz_r`) in-place.
                    inplace_idx: int | None = None
                    if (
                        plan.steps[s_r].node.op in _LANE_PRES_OPS
                        or _is_unit_extent_reduce(s_r)
                    ) and s_r not in smem_alias_targets_nl:
                        for iv_i, (iv0, iv1, iv_last, iv_step) in enumerate(live_iv):
                            if (
                                iv_last == cur_pos
                                and (iv1 - iv0) == sz_r
                                and int(_sym_product(sym_shapes[iv_step]).factor)
                                == w_sr_raw
                                and iv_step not in smem_alias_targets_nl
                            ):
                                c_recs = [
                                    p_ok
                                    for u_c, p_ok, _ in step_direct_or_virt_consumers.get(
                                        iv_step, []
                                    )
                                    if u_c == s_r
                                ]
                                if c_recs and all(c_recs):
                                    inplace_idx = iv_i
                                    break
                    if (
                        inplace_idx is None
                        and plan.steps[s_r].node.op == "einsum"
                        and len(plan.steps[s_r].inputs) == 2
                        and plan.steps[s_r].node.spec.dtype == "float32"
                        and _accumulation_dtype(plan, s_r) == "float32"
                        and s_r not in smem_alias_targets_nl
                    ):
                        st_mm = plan.steps[s_r]
                        a_mm = st_mm.node.attrs
                        out_lbls_mm = tuple(a_mm["output"])
                        sh_mm = sym_shapes[s_r]
                        if (
                            len(out_lbls_mm) == 3
                            and sh_mm
                            and sh_mm[0].sym == reg_sym
                            and sh_mm[0].factor == 1
                            and sh_mm[1].is_static
                            and sh_mm[2].is_static
                            and int(sh_mm[1].factor) >= 4
                            and int(sh_mm[2].factor) == 32
                        ):
                            m_mm_i = int(sh_mm[1].factor)
                            m_lbl_i, n_lbl_i = out_lbls_mm[1], out_lbls_mm[2]
                            in0_i, in1_i = st_mm.inputs
                            l0_i, l1_i = (
                                tuple(a_mm["labels"][0]),
                                tuple(a_mm["labels"][1]),
                            )
                            sh0_i, sh1_i = sym_shapes[in0_i], sym_shapes[in1_i]
                            if (
                                len(l0_i) == 3
                                and len(l1_i) == 3
                                and l0_i[0] == out_lbls_mm[0]
                                and l1_i[0] == out_lbls_mm[0]
                                and sh0_i[0].sym == reg_sym
                                and sh0_i[0].factor == 1
                                and sh1_i[0].sym == reg_sym
                                and sh1_i[0].factor == 1
                                and all(d.is_static for d in sh0_i[1:])
                                and all(d.is_static for d in sh1_i[1:])
                                and plan.steps[in0_i].node.spec.dtype == "float32"
                                and plan.steps[in1_i].node.spec.dtype == "float32"
                            ):

                                def _unwrap_mm_in(ch_raw: int) -> int | None:
                                    cur = ch_raw
                                    while plan.steps[cur].virtual:
                                        nd_c = plan.steps[cur].node
                                        if (
                                            nd_c.op in ("reshape", "stop_gradient")
                                            and len(plan.steps[cur].inputs) == 1
                                        ):
                                            cur = plan.steps[cur].inputs[0]
                                        else:
                                            return None
                                    return cur

                                u0_i = _unwrap_mm_in(in0_i)
                                u1_i = _unwrap_mm_in(in1_i)
                                a_cand_i: int | None = None
                                b_cand_i: int | None = None
                                k_cand_i = 0
                                if (
                                    u0_i is not None
                                    and u1_i is not None
                                    and u0_i != u1_i
                                ):
                                    if (
                                        l1_i[2] == n_lbl_i
                                        and l1_i[1] not in out_lbls_mm
                                    ):
                                        k_lbl_i = l1_i[1]
                                        if (
                                            l0_i[1] == m_lbl_i and l0_i[2] == k_lbl_i
                                        ) or (
                                            l0_i[1] == k_lbl_i and l0_i[2] == m_lbl_i
                                        ):
                                            a_cand_i, b_cand_i, k_cand_i = (
                                                u0_i,
                                                u1_i,
                                                int(sh1_i[1].factor),
                                            )
                                    elif (
                                        l0_i[2] == n_lbl_i
                                        and l0_i[1] not in out_lbls_mm
                                    ):
                                        k_lbl_i = l0_i[1]
                                        if (
                                            l1_i[1] == m_lbl_i and l1_i[2] == k_lbl_i
                                        ) or (
                                            l1_i[1] == k_lbl_i and l1_i[2] == m_lbl_i
                                        ):
                                            a_cand_i, b_cand_i, k_cand_i = (
                                                u1_i,
                                                u0_i,
                                                int(sh0_i[1].factor),
                                            )
                                if (
                                    a_cand_i is not None
                                    and b_cand_i is not None
                                    and 4 <= k_cand_i <= 28
                                    and (
                                        a_cand_i in new_smem_offs
                                        or s_r in direct_sparse_a_info
                                        or len(active_eval_steps) <= 8
                                        or (k_cand_i <= 16 and m_mm_i * k_cand_i <= 64)
                                    )
                                ):
                                    for iv_i, (iv0, iv1, iv_last, iv_step) in enumerate(
                                        live_iv
                                    ):
                                        if (
                                            iv_step == b_cand_i
                                            and iv_last == cur_pos
                                            and (iv1 - iv0) >= sz_r
                                            and iv_step not in smem_alias_targets_nl
                                        ):
                                            inplace_idx = iv_i
                                            break
                    if inplace_idx is not None:
                        iv0, iv1, _, iv_prev_step = live_iv.pop(inplace_idx)
                        cand_off = iv0
                        _cid = _chain_of[iv_prev_step]
                        _chain_of[s_r] = _cid
                        _chains[_cid][1] = max(_chains[_cid][1], last_use_nl[s_r])
                        _chains[_cid][2] = max(_chains[_cid][2], sz_r)
                        _chains[_cid][3].append(s_r)
                    else:
                        live_sorted = sorted(live_iv, key=lambda x: x[0])
                        cand_off = 0
                        for iv0, iv1, _, _ in live_sorted:
                            if cand_off + sz_r <= iv0:
                                break
                            if iv1 > cand_off:
                                cand_off = iv1
                        _cid = len(_chains)
                        _chain_of[s_r] = _cid
                        _chains.append([cur_pos, last_use_nl[s_r], sz_r, [s_r]])
                    new_smem_offs[s_r] = cand_off
                    live_iv.append((cand_off, cand_off + sz_r, last_use_nl[s_r], s_r))
                    if cand_off + sz_r > new_smem_peak:
                        new_smem_peak = cand_off + sz_r
                # Offline descending-size coalesced-chain repacking fallback:
                # prevents in-place shrink-then-reallocate holes from pushing a
                # region over the multi-CTA occupancy threshold (target_smem_blk).
                if new_smem_peak * 8 * 4 > target_smem_blk and len(_chains) >= 2:
                    _placed_ch: list[tuple[int, int, int, int]] = []
                    _off_smem_offs: dict[int, int] = {}
                    _off_peak = 0
                    for _cb, _cd, _csz, _cmem in sorted(
                        _chains, key=lambda c: (-c[2], c[0])
                    ):
                        _conf = sorted(
                            (p0, p1)
                            for p0, p1, pb, pd in _placed_ch
                            if not (pd < _cb or _cd < pb)
                        )
                        _coff = 0
                        for p0, p1 in _conf:
                            if _coff + _csz <= p0:
                                break
                            if p1 > _coff:
                                _coff = p1
                        _placed_ch.append((_coff, _coff + _csz, _cb, _cd))
                        for _ms in _cmem:
                            _off_smem_offs[_ms] = _coff
                        if _coff + _csz > _off_peak:
                            _off_peak = _coff + _csz
                    if _off_peak < new_smem_peak:
                        new_smem_offs = _off_smem_offs
                        new_smem_peak = _off_peak
                # Preserve SMEM alias offsets (e.g. reshape aliases of SMEM steps).
                for s_al in all_eval_steps:
                    if s_al in reg.smem_aliases and plan.steps[s_al].inputs:
                        al_src = plan.steps[s_al].inputs[0]
                        if al_src in new_smem_offs:
                            new_smem_offs[s_al] = new_smem_offs[al_src]
                eff_smem_offsets = new_smem_offs
                smem_f = new_smem_peak

        # Coalesced SMEM operand staging for NodeLocal einsum contractions:
        # When an einsum reads an external dynamic FP32 or BF16/FP16 tensor on `reg_sym`
        # with reuse (out_inner * red_end > operand_width), preloading it once into
        # SMEM with contiguous coalesced loads (and one-time lowp->f32 decode) turns
        # redundant uncoalesced HBM reads into L0 SMEM broadcasts within the current
        # occupancy tier's SMEM headroom (never reducing nodes_per_blk).
        staged_einsum_inputs: dict[int, int] = {}
        staged_reg_inputs: list[tuple[int, int]] = []
        if has_inline_mma:
            est_nodes_per_blk = 16
            _max_r_st = max(sp.r_sub for sp in reg_mma_specs)
            _max_np_st = max(sp.n_pad for sp in reg_mma_specs)
            stage_smem_limit = (
                inline_mma_budget.cta_smem_bytes
                - inline_mma_budget.mma_scratch_bytes(_max_r_st, _max_np_st)
                - 256
            )
        elif prefer_w32:
            if smem_f == 0 or smem_f * 8 * 4 <= target_smem_blk:
                est_nodes_per_blk = 8
                stage_smem_limit = opt_stage_smem_blk
            elif smem_f * 4 * 4 <= max_static_smem:
                est_nodes_per_blk = 4
                stage_smem_limit = max_static_smem
            else:
                est_nodes_per_blk = 2
                stage_smem_limit = max_static_smem
        elif smem_f * 16 * 4 <= min(32768, max_static_smem):
            est_nodes_per_blk = 16
            stage_smem_limit = min(32768, max_static_smem)
        elif smem_f * 8 * 4 <= min(32768, max_static_smem):
            est_nodes_per_blk = 8
            stage_smem_limit = min(32768, max_static_smem)
        else:
            est_nodes_per_blk = 4
            stage_smem_limit = max_static_smem
        stage_cursor = (smem_f + 3) & ~3
        # Identify external tensors that are solely consumed as the right-hand
        # `(K, 32)` operand `B` of a single-pass Path-B `b_col[K]` matmul:
        # every warp lane already loads each element of `B` exactly once into
        # `b_col[0..K-1]` registers, so staging `B` into SMEM only wastes SMEM
        # capacity and adds redundant SMEM writes + syncwarp + SMEM reads.
        _single_pass_b_only: set[int] = set()
        if prefer_w32:
            _ext_consumers: dict[int, set[int]] = {}
            for _s_e in active_eval_steps:
                for _ch_e in support_step_dep_overrides.get(
                    _s_e, plan.steps[_s_e].inputs
                ):
                    if _ch_e in ext_in_steps:
                        _ext_consumers.setdefault(_ch_e, set()).add(_s_e)
            for _ch_e, _cons_e in _ext_consumers.items():
                if len(_cons_e) != 1:
                    continue
                _s_only = next(iter(_cons_e))
                _nd_only = plan.steps[_s_only].node
                _sh_only = sym_shapes[_s_only]
                _sh_ch = sym_shapes[_ch_e]
                if (
                    _nd_only.op == "einsum"
                    and len(plan.steps[_s_only].inputs) == 2
                    and _nd_only.spec.dtype == "float32"
                    and len(_sh_only) == 3
                    and len(_sh_ch) == 3
                    and _sh_only[0].sym == reg_sym
                    and _sh_only[0].factor == 1
                    and _sh_only[1].is_static
                    and _sh_only[2].is_static
                    and int(_sh_only[1].factor) >= 4
                    and int(_sh_only[2].factor) == 32
                    and _sh_ch[0].sym == reg_sym
                    and _sh_ch[0].factor == 1
                    and _sh_ch[1].is_static
                    and _sh_ch[2].is_static
                    and 4 <= int(_sh_ch[1].factor) <= 28
                    and int(_sh_ch[2].factor) == 32
                ):
                    _a_o = _nd_only.attrs
                    _out_o = tuple(_a_o["output"])
                    _in_idx = plan.steps[_s_only].inputs.index(_ch_e)
                    _lbl_ch = tuple(_a_o["labels"][_in_idx])
                    if (
                        len(_lbl_ch) == 3
                        and _lbl_ch[2] == _out_o[2]
                        and _lbl_ch[1] not in _out_o
                    ):
                        _single_pass_b_only.add(_ch_e)
                elif (
                    _nd_only.op == "einsum"
                    and len(plan.steps[_s_only].inputs) == 2
                    and _nd_only.spec.dtype == "float32"
                    and _s_only in demand_sparsity_masks
                    and len(_sh_only) == 3
                    and len(_sh_ch) == 3
                    and _sh_only[0].sym == reg_sym
                    and _sh_only[0].factor == 1
                    and _sh_only[1].is_static
                    and _sh_only[2].is_static
                    and 4 <= int(_sh_only[1].factor) <= 32
                    and 4 <= int(_sh_only[2].factor) <= 32
                    and _sh_ch[0].sym == reg_sym
                    and _sh_ch[0].factor == 1
                    and _sh_ch[1].is_static
                    and _sh_ch[2].is_static
                    and 4 <= int(_sh_ch[1].factor) <= 32
                    and 16 <= int(_sh_ch[2].factor) <= 32
                ):
                    # Also exclude the right-hand `(N, K)` operand `B` of a
                    # demand-masked block-grouped NT contraction when `A` is
                    # already in SMEM: each live column of `B` is loaded once
                    # per block group into registers (`bg_i`) and dead rows are
                    # never read at all, so SMEM staging only wastes occupancy.
                    _a_o = _nd_only.attrs
                    _out_o = tuple(_a_o["output"])
                    _in_idx = plan.steps[_s_only].inputs.index(_ch_e)
                    _other_idx = 1 - _in_idx
                    _other_e = plan.steps[_s_only].inputs[_other_idx]
                    _lbl_ch = tuple(_a_o["labels"][_in_idx])
                    _lbl_ot = tuple(_a_o["labels"][_other_idx])
                    if (
                        len(_lbl_ch) == 3
                        and len(_lbl_ot) == 3
                        and (
                            _other_e in eff_smem_offsets or _other_e in nl_reg_promoted
                        )
                        and _lbl_ch[1] == _out_o[2]
                        and _lbl_ot[1] == _out_o[1]
                        and _lbl_ch[2] == _lbl_ot[2]
                        and _lbl_ch[2] not in _out_o
                    ):
                        _m_nt = int(_sh_only[1].factor)
                        _n_nt = int(_sh_only[2].factor)
                        _ds, _da, _, _dv = demand_sparsity_masks[_s_only]
                        if (
                            (_ds is None or (_ds == reg_sym and _da == 0))
                            and len(_dv) == _m_nt * _n_nt
                            and sum(_dv) <= int(0.75 * _m_nt * _n_nt)
                        ):
                            _cols_per_row = [
                                sum(1 for c_i in range(_n_nt) if _dv[r_i * _n_nt + c_i])
                                for r_i in range(_m_nt)
                            ]
                            if max(_cols_per_row, default=0) <= 8:
                                _single_pass_b_only.add(_ch_e)
        for s_st in active_eval_steps:
            nd_st = plan.steps[s_st].node
            if nd_st.op != "einsum" or nd_st.spec.dtype != "float32":
                continue
            out_inner_st = int(_sym_product(sym_shapes[s_st]).factor)
            out_lbls_st = set(nd_st.attrs["output"])
            red_prod_st = 1
            seen_red_st: set[int] = set()
            for ch_st, lbls_st in zip(
                plan.steps[s_st].inputs, nd_st.attrs["labels"], strict=True
            ):
                cs_st = sym_shapes[ch_st]
                for lb_st, dm_st in zip(lbls_st, cs_st, strict=True):
                    if (
                        lb_st not in out_lbls_st
                        and lb_st not in seen_red_st
                        and dm_st.is_static
                    ):
                        seen_red_st.add(lb_st)
                        red_prod_st *= int(dm_st.factor)
            for ch_st in support_step_dep_overrides.get(s_st, plan.steps[s_st].inputs):
                if (
                    ch_st in staged_einsum_inputs
                    or ch_st in eff_smem_offsets
                    or ch_st in nl_reg_promoted
                    or ch_st in _single_pass_b_only
                    or ch_st not in ext_in_steps
                    or ch_st not in dyn_slot_id
                    or plan.steps[ch_st].virtual
                ):
                    continue
                ch_nd = plan.steps[ch_st].node
                if ch_nd.spec.dtype != "float32":
                    continue
                if _leading_sym_axis(sym_shapes[ch_st], reg_sym) != 0:
                    continue
                ch_w = int(_sym_product(sym_shapes[ch_st]).factor)
                if ch_w < 16 or ch_w > 384:
                    continue
                if out_inner_st * red_prod_st <= ch_w:
                    continue
                # Promote lane-aligned (M, 32) external contraction inputs directly
                # into per-lane register arrays instead of SMEM + __syncwarp().
                if (
                    not has_inline_mma
                    and prefer_w32
                    and (ch_w % 32) == 0
                    and 2 <= (ch_w // 32) <= 9
                ):
                    _need_ext_rf = ch_w // 32
                    _cons_ext = ext_direct_or_virt_consumers.get(ch_st, [])
                    if _cons_ext:
                        _d_ext = max(_pos_of_reg[u_c] for u_c, _, _ in _cons_ext)
                        if (
                            _peak_with(_live_reg_iv, 0, _d_ext, _need_ext_rf)
                            <= reg_budget_floats
                            and (
                                _need_ext_rf < 3
                                or _peak_with(_live_mr_iv, 0, _d_ext, _need_ext_rf)
                                <= multi_row_reg_budget
                            )
                            and all(
                                (
                                    pres_ok
                                    and int(_sym_product(sym_shapes[u_c]).factor)
                                    == ch_w
                                )
                                or l32_ok
                                or _is_lane_aligned_mm_consumer(
                                    u_c, ch_st, _need_ext_rf
                                )
                                for u_c, pres_ok, l32_ok in _cons_ext
                            )
                        ):
                            nl_reg_promoted[ch_st] = ch_w
                            _live_reg_iv.append((0, _d_ext, _need_ext_rf))
                            if _need_ext_rf >= 3:
                                _live_mr_iv.append((0, _d_ext, _need_ext_rf))
                            nl_reg_decls.append(
                                f"  float reg_s{ch_st}[{_need_ext_rf}] = {{}};"
                            )
                            nl_local_vars[ch_st] = f"reg_s{ch_st}[({{z}}) >> 5u]"
                            staged_reg_inputs.append((ch_st, _need_ext_rf))
                            continue
                aligned_w = (ch_w + 3) & ~3
                if (
                    stage_cursor + aligned_w
                ) * est_nodes_per_blk * 4 <= stage_smem_limit:
                    staged_einsum_inputs[ch_st] = stage_cursor
                    stage_cursor += aligned_w
        # Also stage external dynamic tensors on `reg_sym` that are read multiple
        # times or along strided non-innermost reduction axes inside `reduce` steps
        # (e.g. left+right contractions of a per-edge matrix `(E, M, N)`), turning
        # repeated / stride-N uncoalesced half-warp HBM reads into one coalesced
        # 32-lane preload within the current occupancy tier's SMEM headroom.
        _red_ext_uses: dict[int, int] = {}
        _red_ext_strided: set[int] = set()
        for s_st in active_eval_steps:
            nd_st = plan.steps[s_st].node
            if nd_st.op != "reduce" or nd_st.spec.dtype != "float32":
                continue
            out_inner_st = int(_sym_product(sym_shapes[s_st]).factor)
            red_axes_st = tuple(int(a) for a in nd_st.attrs.get("axes", ()))
            in_sh_st = sym_shapes[plan.steps[s_st].inputs[0]]
            is_strided_red = (
                out_inner_st < 32
                and bool(red_axes_st)
                and any(ax < len(in_sh_st) - 1 for ax in red_axes_st)
            )
            _r_seen: set[int] = set()
            _r_stk = [s_st]
            _r_found: set[int] = set()
            while _r_stk:
                _rc = _r_stk.pop()
                if _rc in _r_seen:
                    continue
                _r_seen.add(_rc)
                _rc_st = plan.steps[_rc]
                for _rp, _rch in enumerate(_rc_st.inputs):
                    if _rp == 0 and _rc_st.node.op == "runtime_indexed_select":
                        continue
                    if _rch in ext_in_steps and not plan.steps[_rch].virtual:
                        _r_found.add(_rch)
                    elif plan.steps[_rch].virtual:
                        _r_stk.append(_rch)
            for _rch in _r_found:
                _red_ext_uses[_rch] = _red_ext_uses.get(_rch, 0) + 1
                if is_strided_red:
                    _red_ext_strided.add(_rch)
        for ch_st in sorted(_red_ext_uses):
            if has_inline_mma:
                break
            if (
                ch_st in staged_einsum_inputs
                or ch_st in eff_smem_offsets
                or ch_st in nl_reg_promoted
                or ch_st not in dyn_slot_id
                or plan.steps[ch_st].node.spec.dtype != "float32"
                or _leading_sym_axis(sym_shapes[ch_st], reg_sym) != 0
            ):
                continue
            ch_w = int(_sym_product(sym_shapes[ch_st]).factor)
            if ch_w < 32 or ch_w > 384:
                continue
            if _red_ext_uses[ch_st] < 2 and ch_st not in _red_ext_strided:
                continue
            aligned_w = (ch_w + 3) & ~3
            if (stage_cursor + aligned_w) * est_nodes_per_blk * 4 <= stage_smem_limit:
                staged_einsum_inputs[ch_st] = stage_cursor
                stage_cursor += aligned_w
        if staged_einsum_inputs:
            smem_f = stage_cursor
            eff_smem_offsets.update(staged_einsum_inputs)

        # Hoist repeated external width-1 scalar inputs on `reg_sym` (e.g. edge
        # unit vectors, envelope scalars, or int64 type/dst indices) once into
        # per-lane registers at kernel entry so downstream loops and divergent
        # concat branches do not re-issue duplicate global __ldg loads.
        _nl_gather_srcs: set[int] = set()
        _nl_ext_use_cnt: dict[int, int] = {}
        _nl_ext_in_wide: set[int] = set()
        for _u_s in active_eval_steps:
            _u_w = int(_sym_product(sym_shapes[_u_s]).factor)
            _u_stk = [_u_s]
            _u_vis: set[int] = set()
            while _u_stk:
                _cur = _u_stk.pop()
                if _cur in _u_vis:
                    continue
                _u_vis.add(_cur)
                _cst = plan.steps[_cur]
                if _cst.node.op in ("runtime_indexed_select", "gather") and _cst.inputs:
                    _nl_gather_srcs.add(_cst.inputs[0])
                for _ch in support_step_dep_overrides.get(_cur, _cst.inputs):
                    if _ch in ext_in_steps:
                        _nl_ext_use_cnt[_ch] = _nl_ext_use_cnt.get(_ch, 0) + 1
                        if _u_w > 1 or _cst.node.op in (
                            "concat",
                            "runtime_indexed_select",
                            "gather",
                            "reduce",
                            "einsum",
                        ):
                            _nl_ext_in_wide.add(_ch)
                    elif (
                        plan.steps[_ch].virtual
                        or _ch in reg.smem_inlines
                        or _ch in reg.smem_aliases
                    ):
                        _u_stk.append(_ch)
        _hoisted_in1_cnt = 0
        for _ch_h in sorted(_nl_ext_use_cnt):
            if _hoisted_in1_cnt >= 12:
                break
            if (
                _ch_h in nl_local_vars
                or _ch_h in eff_smem_offsets
                or _ch_h in uniform_constants
                or _ch_h in zero_ins
                or _ch_h in _nl_gather_srcs
                or _ch_h not in dyn_slot_id
                or _ch_h in fp16_dyn_steps
                or plan.steps[_ch_h].virtual
            ):
                continue
            _ch_dt = plan.steps[_ch_h].node.spec.dtype
            if _ch_dt not in ("float32", "int64"):
                continue
            if _leading_sym_axis(sym_shapes[_ch_h], reg_sym) != 0:
                continue
            if int(_sym_product(sym_shapes[_ch_h]).factor) != 1:
                continue
            if _nl_ext_use_cnt[_ch_h] < 2 and _ch_h not in _nl_ext_in_wide:
                continue
            _sl_h = dyn_slot_id[_ch_h]
            _off_h = (
                f"__ldg(dyn_offs + {_sl_h})" if eff_use_offs_ptr else f"dyn_off_{_sl_h}"
            )
            _ct_h = "float" if _ch_dt == "float32" else "std::int64_t"
            _vn_h = f"nl_in1_s{_ch_h}"
            nl_reg_decls.append(
                f"  const {_ct_h} {_vn_h} = __ldg(reinterpret_cast<const {_ct_h}*>(dyn_arena + {_off_h}) + static_cast<size_t>(node_i));"
            )
            nl_local_vars[_ch_h] = _vn_h
            _hoisted_in1_cnt += 1

        _sc_unique_maps: list[tuple[int, int]] = []
        _sc_map_idx: dict[tuple[int, int], int] = {}
        for _, _, _ms_u, _ds_u, _ in reg_scatters:
            _mk = (_ms_u, _ds_u)
            if _mk not in _sc_map_idx:
                _sc_map_idx[_mk] = len(_sc_unique_maps)
                _sc_unique_maps.append(_mk)
        _sc_extra_smem_per_node = (
            (33 * 4 + len(_sc_unique_maps) * 8) if reg_scatters else 0
        )
        _sc_extra_smem_fixed = (len(_sc_unique_maps) * 4) if reg_scatters else 0

        if prefer_w32:
            node_w = 32
            if (
                smem_f * 4 + _sc_extra_smem_per_node
            ) * 8 + _sc_extra_smem_fixed <= target_smem_blk:
                nodes_per_blk = 8
            elif (
                smem_f * 4 + _sc_extra_smem_per_node
            ) * 4 + _sc_extra_smem_fixed <= max_static_smem:
                nodes_per_blk = 4
            else:
                nodes_per_blk = 2
        elif smem_f * 16 * 4 <= min(32768, max_static_smem):
            node_w = 8
            nodes_per_blk = 16
        elif smem_f * 8 * 4 <= min(32768, max_static_smem):
            node_w = 16
            nodes_per_blk = 8
        else:
            node_w = 32
            nodes_per_blk = 4
        threads_per_blk = nodes_per_blk * node_w
        # Hoist repeated lane-aligned external vector inputs (1 < W <= 32, both FP32
        # and BF16/FP16, plus contiguous virtual slices) into per-lane registers when
        # node_w == 32 (both <32, 1> and <32, nodes_per_blk> launch with kNodeW=32,
        # so j == l_lane identically), eliminating 3x-7x redundant global __ldg loads.
        if node_w == 32 and not has_inline_mma:
            _LANE_VEC_PRES = _LANE_REG_POINTWISE_OPS | {
                "reshape",
                "cast",
                "stop_gradient",
            }
            # Direct external inputs and virtual slice inputs: key -> (use_count, ok, step_ids, spec)
            _vec_ext_uses: dict[tuple[int, int, int, int], list[int]] = {}
            _vec_ext_ok: dict[tuple[int, int, int, int], bool] = {}
            _vec_ext_steps: dict[tuple[int, int, int, int], set[int]] = {}
            for _u_v in active_eval_steps:
                _u_w = int(_sym_product(sym_shapes[_u_v]).factor)
                _u_pres_v = (
                    plan.steps[_u_v].node.op in _LANE_VEC_PRES and 1 < _u_w <= 32
                )
                _stk_v: list[tuple[int, bool]] = [(_u_v, _u_pres_v)]
                _vis_v: set[int] = set()
                while _stk_v:
                    _cur_v, _ok_v = _stk_v.pop()
                    if _cur_v in _vis_v:
                        continue
                    _vis_v.add(_cur_v)
                    for _ch_v in plan.steps[_cur_v].inputs:
                        if _ch_v in ext_in_steps and _ch_v in dyn_slot_id:
                            if (
                                _ch_v in nl_local_vars
                                or _ch_v in eff_smem_offsets
                                or _ch_v in uniform_constants
                                or _ch_v in zero_ins
                                or _ch_v in _nl_gather_srcs
                                or plan.steps[_ch_v].virtual
                                or plan.steps[_ch_v].node.spec.dtype != "float32"
                                or _leading_sym_axis(sym_shapes[_ch_v], reg_sym) != 0
                            ):
                                continue
                            _w_ch = int(_sym_product(sym_shapes[_ch_v]).factor)
                            if not (1 < _w_ch <= 32):
                                continue
                            _vk = (_ch_v, _w_ch, 0, _w_ch)
                            _vec_ext_uses.setdefault(_vk, []).append(_u_v)
                            _vec_ext_steps.setdefault(_vk, set()).add(_ch_v)
                            _is_ok_now = _ok_v and (_u_w == _w_ch)
                            _vec_ext_ok[_vk] = _vec_ext_ok.get(_vk, True) and _is_ok_now
                        elif plan.steps[_ch_v].virtual:
                            _w_vs = int(_sym_product(sym_shapes[_ch_v]).factor)
                            _m_vs = (
                                _match_vec_slice_src(_ch_v, _w_vs)
                                if (1 < _w_vs <= 32)
                                else None
                            )
                            if _m_vs is not None:
                                _ms_v, _ws_v, _co_v = _m_vs
                                if (
                                    _ms_v not in eff_smem_offsets
                                    and _ms_v not in zero_ins
                                    and _ms_v not in _nl_gather_srcs
                                ):
                                    _vk = (_ms_v, _ws_v, _co_v, _w_vs)
                                    _vec_ext_uses.setdefault(_vk, []).append(_u_v)
                                    _vec_ext_steps.setdefault(_vk, set()).add(_ch_v)
                                    _is_ok_now = _ok_v and (_u_w == _w_vs)
                                    _vec_ext_ok[_vk] = (
                                        _vec_ext_ok.get(_vk, True) and _is_ok_now
                                    )
                                    continue
                            _ch_ok_v = _ok_v and (
                                plan.steps[_ch_v].node.op in _LANE_VEC_PRES
                            )
                            _stk_v.append((_ch_v, _ch_ok_v))
                        elif _ch_v in reg.smem_inlines or _ch_v in reg.smem_aliases:
                            _ch_ok_v = _ok_v and (
                                plan.steps[_ch_v].node.op in _LANE_VEC_PRES
                            )
                            _stk_v.append((_ch_v, _ch_ok_v))
            _hoist_cands = [
                (len(set(_us)), _vk)
                for _vk, _us in _vec_ext_uses.items()
                if _vec_ext_ok.get(_vk, False) and len(set(_us)) >= 2
            ]
            _hoist_cands.sort(key=lambda x: (-x[0], x[1]))
            for _, (_ms_h, _ws_h, _co_h, _wh) in _hoist_cands[:8]:
                _sl_vh = dyn_slot_id[_ms_h]
                _off_vh = (
                    f"__ldg(dyn_offs + {_sl_vh})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{_sl_vh}"
                )
                _vn_vh = f"nl_inv_s{_ms_h}_{_co_h}"
                _idx_vh = (
                    f"static_cast<size_t>(node_i) * {_ws_h}ULL + {_co_h}ULL + static_cast<unsigned int>(l_lane)"
                    if _co_h > 0
                    else f"static_cast<size_t>(node_i) * {_ws_h}ULL + static_cast<unsigned int>(l_lane)"
                )
                if _ms_h in fp16_dyn_steps:
                    _ld_vh = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {_off_vh}) + {_idx_vh}))"
                else:
                    _ld_vh = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {_off_vh}) + {_idx_vh})"
                if _wh == 32:
                    nl_reg_decls.append(f"  const float {_vn_vh} = {_ld_vh};")
                else:
                    nl_reg_decls.append(
                        f"  const float {_vn_vh} = (l_lane < {_wh}) ? {_ld_vh} : 0.0f;"
                    )
                for _sid_vh in _vec_ext_steps[(_ms_h, _ws_h, _co_h, _wh)]:
                    nl_local_vars[_sid_vh] = _vn_vh

        def _emit_nl_scatter_epilogue(
            step_u: int, elem_off_expr: str, can_blk_red: bool
        ) -> list[str]:
            scs_u = nl_scatter_epilogue.get(step_u)
            if not scs_u:
                return []
            out_sc: list[str] = []
            for sc_step_u, map_u, dst_sid_u, w_sc_u in scs_u:
                mi_u = _sc_map_idx[(map_u, dst_sid_u)]
                dst_sl_u = dyn_slot_id[sc_step_u]
                dst_off_u = (
                    f"__ldg(dyn_offs + {dst_sl_u})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{dst_sl_u}"
                )
                if can_blk_red:
                    out_sc.append(
                        f"if constexpr (kNodesPerBlk > 1) {{ "
                        f"if (blk_single_{mi_u}) {{ "
                        f"sm_sc_red[node_in_blk][l_lane] = val_s; __syncthreads(); "
                        f"if (node_in_blk == 0) {{ float _sc_sum = 0.0f; "
                        f"for (int _k = 0; _k < kNodesPerBlk; ++_k) _sc_sum += sm_sc_red[_k][l_lane]; "
                        f"atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sm_sc_d_{mi_u}[0]) * {w_sc_u}ULL + ({elem_off_expr}), _sc_sum); }} "
                        f"__syncthreads(); "
                        f"}} else if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ "
                        f"atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sc_d_{mi_u}) * {w_sc_u}ULL + ({elem_off_expr}), val_s); }} "
                        f"}} else {{ "
                        f"if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ "
                        f"atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sc_d_{mi_u}) * {w_sc_u}ULL + ({elem_off_expr}), val_s); }} "
                        f"}}"
                    )
                else:
                    out_sc.append(
                        f"if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ "
                        f"atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sc_d_{mi_u}) * {w_sc_u}ULL + ({elem_off_expr}), val_s); }}"
                    )
            return out_sc

        body_lines: list[str] = []
        if staged_reg_inputs:
            for ch_sr, n_sr in staged_reg_inputs:
                sl_sr = dyn_slot_id[ch_sr]
                ch_w_sr = n_sr * 32
                off_sr = (
                    f"__ldg(dyn_offs + {sl_sr})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{sl_sr}"
                )
                if ch_sr in fp16_dyn_steps:
                    ld_sr = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_sr}) + static_cast<size_t>(node_i) * {ch_w_sr}ULL + (_r << 5u) + static_cast<unsigned int>(l_lane)))"
                else:
                    ld_sr = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_sr}) + static_cast<size_t>(node_i) * {ch_w_sr}ULL + (_r << 5u) + static_cast<unsigned int>(l_lane))"
                body_lines.append(
                    f"#pragma unroll\n"
                    f"  for (unsigned int _r = 0u; _r < {n_sr}u; ++_r) {{\n"
                    f"    reg_s{ch_sr}[_r] = {ld_sr};\n"
                    f"  }}"
                )
        if staged_einsum_inputs:
            if has_inline_mma:
                body_lines.append(
                    "  for (int _ep = 0; _ep < 2; ++_ep) {\n"
                    "    const int node_in_blk = warp_id * 2 + _ep;\n"
                    "    const int64_t node_i = blk_m0 + node_in_blk;\n"
                    "    if (node_i < n_nodes) {\n"
                    "      float* __restrict__ sm_node = sm_all[node_in_blk];"
                )
            for ch_st, st_off in staged_einsum_inputs.items():
                sl_st = dyn_slot_id[ch_st]
                ch_w = int(_sym_product(sym_shapes[ch_st]).factor)
                off_st = (
                    f"__ldg(dyn_offs + {sl_st})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{sl_st}"
                )
                if (
                    not has_inline_mma
                    and node_w == 32
                    and ch_st in fp16_dyn_steps
                    and ch_w >= 256
                    and (ch_w % 8) == 0
                ):
                    _lp2_to_f2 = (
                        "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
                    )
                    _lp2_ty = "__nv_bfloat162" if use_bf16_gemm else "__half2"
                    body_lines.append(
                        f"  for (unsigned int _v8 = static_cast<unsigned int>(l_lane) * 8u; _v8 < {ch_w}u; _v8 += 256u) {{\n"
                        f"    const uint4 _u4 = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + _v8));\n"
                        f"    const float2 _f0 = {_lp2_to_f2}(*reinterpret_cast<const {_lp2_ty}*>(&_u4.x));\n"
                        f"    const float2 _f1 = {_lp2_to_f2}(*reinterpret_cast<const {_lp2_ty}*>(&_u4.y));\n"
                        f"    const float2 _f2 = {_lp2_to_f2}(*reinterpret_cast<const {_lp2_ty}*>(&_u4.z));\n"
                        f"    const float2 _f3 = {_lp2_to_f2}(*reinterpret_cast<const {_lp2_ty}*>(&_u4.w));\n"
                        f"    sm_node[{st_off} + _v8 + 0u] = _f0.x; sm_node[{st_off} + _v8 + 1u] = _f0.y;\n"
                        f"    sm_node[{st_off} + _v8 + 2u] = _f1.x; sm_node[{st_off} + _v8 + 3u] = _f1.y;\n"
                        f"    sm_node[{st_off} + _v8 + 4u] = _f2.x; sm_node[{st_off} + _v8 + 5u] = _f2.y;\n"
                        f"    sm_node[{st_off} + _v8 + 6u] = _f3.x; sm_node[{st_off} + _v8 + 7u] = _f3.y;\n"
                        f"  }}"
                    )
                elif (
                    not has_inline_mma
                    and node_w == 32
                    and ch_st in fp16_dyn_steps
                    and ch_w >= 128
                    and (ch_w % 4) == 0
                ):
                    _lp2_to_f2 = (
                        "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
                    )
                    _lp2_ty = "__nv_bfloat162" if use_bf16_gemm else "__half2"
                    body_lines.append(
                        f"  for (unsigned int _v4 = static_cast<unsigned int>(l_lane) * 4u; _v4 < {ch_w}u; _v4 += 128u) {{\n"
                        f"    const uint2 _u2 = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + _v4));\n"
                        f"    const float2 _f0 = {_lp2_to_f2}(*reinterpret_cast<const {_lp2_ty}*>(&_u2.x));\n"
                        f"    const float2 _f1 = {_lp2_to_f2}(*reinterpret_cast<const {_lp2_ty}*>(&_u2.y));\n"
                        f"    sm_node[{st_off} + _v4 + 0u] = _f0.x; sm_node[{st_off} + _v4 + 1u] = _f0.y;\n"
                        f"    sm_node[{st_off} + _v4 + 2u] = _f1.x; sm_node[{st_off} + _v4 + 3u] = _f1.y;\n"
                        f"  }}"
                    )
                elif (
                    not has_inline_mma
                    and node_w == 32
                    and ch_st not in fp16_dyn_steps
                    and ch_w >= 128
                    and (ch_w % 4) == 0
                ):
                    body_lines.append(
                        f"  for (unsigned int _v4 = static_cast<unsigned int>(l_lane) * 4u; _v4 < {ch_w}u; _v4 += 128u) {{\n"
                        f"    const float4 _f4 = __ldg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + _v4));\n"
                        f"    sm_node[{st_off} + _v4 + 0u] = _f4.x; sm_node[{st_off} + _v4 + 1u] = _f4.y;\n"
                        f"    sm_node[{st_off} + _v4 + 2u] = _f4.z; sm_node[{st_off} + _v4 + 3u] = _f4.w;\n"
                        f"  }}"
                    )
                else:
                    if ch_st in fp16_dyn_steps:
                        ld_st = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + j))"
                    else:
                        ld_st = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + j)"
                    body_lines.append(
                        f"  for (unsigned int j = static_cast<unsigned int>(l_lane); j < {ch_w}u; j += kNodeW) {{\n"
                        f"    sm_node[{st_off} + j] = {ld_st};\n"
                        f"  }}"
                    )
            if has_inline_mma:
                body_lines.append("      __syncwarp(node_mask);\n    }\n  }")
            else:
                body_lines.append("  __syncwarp(node_mask);")

        # Exact SMEM-interval data-hazard analysis (RAW / WAR / WAW): emit
        # __syncwarp(node_mask) ONLY before a step that actually depends on or
        # aliases an SMEM slot touched since the last barrier, slashing redundant
        # intra-warp barriers across independent steps by ~50%.
        def _smem_interval_of(step_i: int) -> tuple[int, int]:
            off_i = eff_smem_offsets[step_i]
            sz_i = (int(_sym_product(sym_shapes[step_i]).factor) + 3) & ~3
            return (off_i, off_i + sz_i)

        def _collect_smem_reads(step_i: int) -> list[tuple[int, int]]:
            out_iv: list[tuple[int, int]] = []
            seen_r: set[int] = set()
            stack_r: list[int] = [step_i]
            while stack_r:
                cur_r = stack_r.pop()
                if cur_r in seen_r:
                    continue
                seen_r.add(cur_r)
                for ch_r in support_step_dep_overrides.get(
                    cur_r, plan.steps[cur_r].inputs
                ):
                    if (
                        plan.steps[ch_r].virtual
                        or ch_r in reg.smem_inlines
                        or ch_r in reg.smem_aliases
                    ):
                        stack_r.append(ch_r)
                    elif ch_r in eff_smem_offsets and ch_r not in staged_einsum_inputs:
                        out_iv.append(_smem_interval_of(ch_r))
            return out_iv

        def _intervals_overlap(
            a_list: list[tuple[int, int]], b_list: list[tuple[int, int]]
        ) -> bool:
            for a0, a1 in a_list:
                for b0, b1 in b_list:
                    if a0 < b1 and b0 < a1:
                        return True
            return False

        dirty_writes: list[tuple[int, int]] = []
        dirty_reads: list[tuple[int, int]] = []
        in_nl_ep_loop = False
        for _s_idx, s in enumerate(active_eval_steps):
            if s in inline_mma_absorbed:
                if in_nl_ep_loop:
                    body_lines.append("    }\n  }\n  __syncthreads();")
                    in_nl_ep_loop = False
                dirty_writes.clear()
                dirty_reads.clear()
                _sp_im = inline_mma_absorbed[s]
                _w16_off_im = fp16_weight_map[_sp_im.b_step][0]
                _a_sm_im = eff_smem_offsets.get(_sp_im.a_base_step)
                _a_sl_im = (
                    None
                    if _a_sm_im is not None
                    else dyn_slot_id.get(_sp_im.a_base_step)
                )
                _y_sm_im = eff_smem_offsets.get(s)
                _y_sl_im = (
                    dyn_slot_id[s]
                    if (s in reg.external_outputs and s in dyn_slot_id)
                    else None
                )
                body_lines.append(
                    emit_inline_mma_step_code(
                        _sp_im,
                        prefix=prefix,
                        use_bf16=use_bf16_gemm,
                        w16_off=_w16_off_im,
                        a_smem_off=_a_sm_im,
                        a_dyn_slot=_a_sl_im,
                        a_is_lowp=(_sp_im.a_base_step in fp16_dyn_steps),
                        y_smem_off=_y_sm_im,
                        y_dyn_slot=_y_sl_im,
                        y_is_lowp=(s in fp16_dyn_steps),
                        use_dyn_offs_ptr=eff_use_offs_ptr,
                        smem_f=smem_f,
                    )
                )
                continue
            if has_inline_mma and not in_nl_ep_loop:
                _ep_in1 = (
                    ("\n" + "\n".join("    " + d for d in nl_reg_decls))
                    if nl_reg_decls
                    else ""
                )
                body_lines.append(
                    "  for (int _ep = 0; _ep < 2; ++_ep) {\n"
                    "    const int node_in_blk = warp_id * 2 + _ep;\n"
                    "    const int64_t node_i = blk_m0 + node_in_blk;\n"
                    "    if (node_i < n_nodes) {\n"
                    "      float* __restrict__ sm_node = sm_all[node_in_blk];" + _ep_in1
                )
                in_nl_ep_loop = True
            inner = int(_sym_product(sym_shapes[s]).factor)
            if inner == 0:
                continue
            st_s = plan.steps[s]
            step_reads = _collect_smem_reads(s)
            step_writes = (
                [_smem_interval_of(s)]
                if (s in eff_smem_offsets and s not in staged_einsum_inputs)
                else []
            )
            need_pre_sync = (
                _intervals_overlap(step_reads, dirty_writes)
                or _intervals_overlap(step_writes, dirty_reads)
                or _intervals_overlap(step_writes, dirty_writes)
            )
            if need_pre_sync:
                body_lines.append("  __syncwarp(node_mask);")
                dirty_writes.clear()
                dirty_reads.clear()
            dirty_reads.extend(step_reads)
            dirty_writes.extend(step_writes)
            # Trailing __syncwarp is replaced by exact pre-step hazard barriers above.
            need_sync = False
            # Warp-parallel reduction for small-output reductions (inner == 1 on any
            # warp width, or 2 <= inner <= 16 on kNodeW == 32 via power-of-two
            # split-K lane sharding), keeping all 32 warp lanes active with
            # O(log2(32 / out_pow2)) shuffle steps instead of 5*inner serial shuffles.
            if (
                st_s.node.op == "reduce"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and (inner == 1 or (node_w == 32 and 2 <= inner <= 16))
            ):
                child = st_s.inputs[0]
                src_s = sym_shapes[child]
                _, eff_src = _local_eff_shape(src_s, reg_sym)
                red_axes = tuple(st_s.node.attrs["axes"])
                red_set = set(red_axes)
                red_shape = tuple(eff_src[ax] for ax in red_axes)
                out_shape_r = tuple(
                    eff_src[ax] for ax in range(len(eff_src)) if ax not in red_set
                )
                red_dim = _sym_product(red_shape)
                out_pow2 = 1 if inner == 1 else (1 << (inner - 1).bit_length())
                n_parts = 32 // out_pow2
                min_red = 8 if inner == 1 else max(4, n_parts)
                if (
                    red_dim.is_static
                    and red_dim.factor >= min_red
                    and all(d.is_static for d in out_shape_r)
                    and int(_sym_product(out_shape_r).factor) == inner
                ):
                    red_end = int(red_dim.factor)
                    red_coords = [
                        _cuda_sym_coord("red_r", red_shape, ax, sym_ids, use_i32=True)
                        for ax in range(len(red_shape))
                    ]
                    out_coords_r = (
                        []
                        if inner == 1
                        else [
                            _cuda_sym_coord(
                                "out_j", out_shape_r, ax, sym_ids, use_i32=True
                            )
                            for ax in range(len(out_shape_r))
                        ]
                    )
                    src_c: list[str] = []
                    r_pos = 0
                    o_pos = 0
                    for ax in range(len(eff_src)):
                        if ax in red_set:
                            src_c.append(red_coords[r_pos])
                            r_pos += 1
                        else:
                            src_c.append("0" if inner == 1 else out_coords_r[o_pos])
                            o_pos += 1
                    sub_pre: list[str] = []
                    contrib = _emit_device_read_expr(
                        child,
                        _cuda_sym_flat(src_c, eff_src, sym_ids, use_i32=True),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=eff_smem_offsets,
                        node_var="node_i",
                        node_sym=reg_sym,
                        local_vars=nl_local_vars or None,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=eff_use_offs_ptr,
                        smem_inlines=reg.smem_inlines,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=[0],
                        preamble=sub_pre,
                    )
                    stores_r: list[str] = []
                    if inner == 1:
                        if s in eff_smem_offsets and s not in staged_einsum_inputs:
                            stores_r.append(f"sm_node[{eff_smem_offsets[s]}] = val_s;")
                        if s in reg.external_outputs and s in dyn_slot_id:
                            sl = dyn_slot_id[s]
                            off_e = (
                                f"__ldg(dyn_offs + {sl})"
                                if eff_use_offs_ptr
                                else f"dyn_off_{sl}"
                            )
                            if s in fp16_dyn_steps:
                                stores_r.append(
                                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[static_cast<size_t>(node_i)] = {lowp_f_to_1}(val_s);"
                                )
                            else:
                                stores_r.append(
                                    f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i)] = val_s;"
                                )
                        loop_body = "\n      ".join(
                            [*sub_pre, f"red_acc += {contrib};"]
                        )
                        if (
                            node_w == 32
                            and red_end >= 64
                            and (red_end % 32) == 0
                            and "reg_s" in loop_body
                        ):
                            _red_for = (
                                f"#pragma unroll\n"
                                f"    for (int _rr = 0; _rr < {red_end // 32}; ++_rr) {{\n"
                                f"      const int red_r = (_rr << 5) + l_lane;\n"
                                f"      {loop_body}\n"
                                f"    }}"
                            )
                        else:
                            _red_for = (
                                f"    for (int red_r = l_lane; red_r < {red_end}; red_r += kNodeW) {{\n"
                                f"      {loop_body}\n"
                                f"    }}"
                            )
                        body_lines.append(
                            f"  {{\n"
                            f"    float red_acc = 0.0f;\n"
                            f"{_red_for}\n"
                            f"#pragma unroll\n"
                            f"    for (int off = kNodeW / 2; off >= 1; off >>= 1) red_acc += __shfl_down_sync(node_mask, red_acc, off, kNodeW);\n"
                            f"    if (l_lane == 0) {{\n"
                            f"      const float val_s = red_acc;\n"
                            f"      {' '.join(stores_r)}\n"
                            f"    }}\n"
                            f"  }}"
                        )
                    else:
                        if s in eff_smem_offsets and s not in staged_einsum_inputs:
                            stores_r.append(
                                f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;"
                            )
                        if s in reg.external_outputs and s in dyn_slot_id:
                            sl = dyn_slot_id[s]
                            off_e = (
                                f"__ldg(dyn_offs + {sl})"
                                if eff_use_offs_ptr
                                else f"dyn_off_{sl}"
                            )
                            if not (s == fp16_step and fp16_skip_f32):
                                if s in fp16_dyn_steps:
                                    stores_r.append(
                                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = {lowp_f_to_1}(val_s);"
                                    )
                                else:
                                    stores_r.append(
                                        f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = val_s;"
                                    )
                            if s == fp16_step:
                                stores_r.append(
                                    f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = {lowp_f_to_1}(val_s);"
                                )
                        out_shift = out_pow2.bit_length() - 1
                        shfl_steps: list[str] = []
                        shfl_off = 16
                        while shfl_off >= out_pow2:
                            shfl_steps.append(
                                f"    red_acc += __shfl_down_sync(node_mask, red_acc, {shfl_off}, 32);"
                            )
                            shfl_off >>= 1
                        shfl_code = "\n".join(shfl_steps)
                        loop_body = "\n      ".join(
                            [*sub_pre, f"red_acc += {contrib};"]
                        )
                        red_loop = (
                            f"#pragma unroll\n"
                            f"    for (int red_r = k_part; red_r < {red_end}; red_r += {n_parts}) {{\n"
                            f"      {loop_body}\n"
                            f"    }}"
                        )
                        if inner < out_pow2:
                            red_loop = (
                                f"    if (out_j < {inner}u) {{\n{red_loop}\n    }}"
                            )
                        body_lines.append(
                            f"  {{\n"
                            f"    const unsigned int out_j = static_cast<unsigned int>(l_lane & {out_pow2 - 1});\n"
                            f"    const int k_part = l_lane >> {out_shift};\n"
                            f"    float red_acc = 0.0f;\n"
                            f"{red_loop}\n"
                            f"{shfl_code}\n"
                            f"    if (l_lane < {inner}) {{\n"
                            f"      const float val_s = red_acc;\n"
                            f"      {' '.join(stores_r)}\n"
                            f"    }}\n"
                            f"  }}"
                        )
                    continue

            # Compile-time sparse static matrix contraction: when a 2-operand float32
            # NodeLocal einsum contracts against a known static constant tensor with
            # >= 55% exact zeros (e.g. Clebsch-Gordan / Wigner-3j coupling matrices in
            # equivariant MLIPs), emit a compact constexpr CSR loop over non-zero entries
            # only (zero HBM __ldg weight reads, zero wasted zero-multiplies, bit-exact).
            if (
                st_s.node.op == "einsum"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and len(st_s.inputs) == 2
                and static_const_values
            ):
                a_sp = st_s.node.attrs
                sh_sp = sym_shapes[s]
                _, eff_sp = _local_eff_shape(sh_sp, reg_sym)
                dom_sp: dict[int, SymDim] = {}
                for ch_sp, lbls_sp in zip(st_s.inputs, a_sp["labels"], strict=True):
                    _, eff_c_sp = _local_eff_shape(sym_shapes[ch_sp], reg_sym)
                    for lbl_sp, dim_sp in zip(lbls_sp, eff_c_sp, strict=True):
                        dom_sp[lbl_sp] = dim_sp
                out_lbls_sp = tuple(a_sp["output"])
                red_lbls_sp = sorted(lbl for lbl in dom_sp if lbl not in out_lbls_sp)
                red_shape_sp = tuple(dom_sp[lbl] for lbl in red_lbls_sp)
                red_dim_sp = _sym_product(red_shape_sp)
                if (
                    red_dim_sp.is_static
                    and red_dim_sp.factor >= 3
                    and all(d.is_static for d in eff_sp)
                ):
                    red_end_sp = int(red_dim_sp.factor)
                    sparse_emitted = False
                    for w_pos in (0, 1):
                        ch_w = st_s.inputs[w_pos]
                        ch_x = st_s.inputs[1 - w_pos]
                        if (
                            ch_w not in static_const_values
                            or ch_w in dyn_slot_id
                            or ch_x in static_const_values
                        ):
                            continue
                        w_arr = static_const_values[ch_w]
                        w_lbls = tuple(a_sp["labels"][w_pos])
                        x_lbls = tuple(a_sp["labels"][1 - w_pos])
                        if len(w_lbls) != w_arr.ndim:
                            continue
                        if not set(red_lbls_sp).issubset(set(w_lbls)):
                            continue
                        nnz_w = int((w_arr != 0.0).sum())
                        if nnz_w > int(0.45 * w_arr.size):
                            continue
                        w_out_lbls = tuple(
                            lbl for lbl in out_lbls_sp if lbl in set(w_lbls)
                        )
                        w_out_shape = tuple(
                            int(dom_sp[lbl].factor) for lbl in w_out_lbls
                        )
                        n_w_out = math.prod(w_out_shape) if w_out_shape else 1
                        if n_w_out > 256 or nnz_w > 1024:
                            continue
                        # Build exact compact CSR: for each w_out_flat -> [(ein_r, coeff*w_val), ...]
                        c_num, c_den = a_sp["coefficient"]
                        c_scale = float(c_num) / float(c_den)
                        red_dims_int = tuple(int(d.factor) for d in red_shape_sp)
                        sp_ptr = [0]
                        sp_r: list[int] = []
                        sp_v: list[float] = []
                        for wf in range(n_w_out):
                            rem = wf
                            w_out_c: dict[int, int] = {}
                            for lbl, ext in zip(
                                reversed(w_out_lbls),
                                reversed(w_out_shape),
                                strict=True,
                            ):
                                w_out_c[lbl] = rem % ext
                                rem //= ext
                            for rf in range(red_end_sp):
                                r_rem = rf
                                r_c: dict[int, int] = {}
                                for lbl, ext in zip(
                                    reversed(red_lbls_sp),
                                    reversed(red_dims_int),
                                    strict=True,
                                ):
                                    r_c[lbl] = r_rem % ext
                                    r_rem //= ext
                                idx_t = tuple(
                                    w_out_c[lbl] if lbl in w_out_c else r_c[lbl]
                                    for lbl in w_lbls
                                )
                                val_f = float(w_arr[idx_t]) * c_scale
                                if val_f != 0.0:
                                    sp_r.append(rf)
                                    sp_v.append(val_f)
                            sp_ptr.append(len(sp_r))
                        # Emit sparse kernel block using constexpr CSR tables.
                        c_sp = [
                            _cuda_sym_coord("j", eff_sp, ax, sym_ids, use_i32=True)
                            for ax in range(len(eff_sp))
                        ]
                        hoist_oc_sp: list[str] = []
                        out_map_sp: dict[int, str] = {}
                        for ax, lbl in enumerate(out_lbls_sp):
                            ce_i = c_sp[ax]
                            if "/" in ce_i or "%" in ce_i:
                                oc_v = f"oc_{ax}"
                                hoist_oc_sp.append(
                                    f"    const unsigned int {oc_v} = {ce_i};"
                                )
                                out_map_sp[lbl] = oc_v
                            else:
                                out_map_sp[lbl] = ce_i
                        if w_out_lbls:
                            w_out_flat_e = _cuda_sym_flat(
                                [out_map_sp[lbl] for lbl in w_out_lbls],
                                tuple(dom_sp[lbl] for lbl in w_out_lbls),
                                sym_ids,
                                use_i32=True,
                            )
                        else:
                            w_out_flat_e = "0u"
                        red_map_sp = {
                            lbl: _cuda_sym_coord(
                                "ein_r", red_shape_sp, ax, sym_ids, use_i32=True
                            )
                            for ax, lbl in enumerate(red_lbls_sp)
                        }
                        all_map_sp = {**out_map_sp, **red_map_sp}
                        _, eff_x_sp = _local_eff_shape(sym_shapes[ch_x], reg_sym)
                        flat_x_sp = _cuda_sym_flat(
                            [all_map_sp[lbl] for lbl in x_lbls],
                            eff_x_sp,
                            sym_ids,
                            use_i32=True,
                        )
                        sub_pre_sp: list[str] = []
                        x_rd_sp = _emit_device_read_expr(
                            ch_x,
                            flat_x_sp,
                            plan=plan,
                            sym_shapes=sym_shapes,
                            sym_ids=sym_ids,
                            uniform_constants=uniform_constants,
                            static_offsets=static_offsets,
                            table_offsets=table_offsets,
                            mutable_static_steps=mutable_static_steps,
                            dyn_slot_id=dyn_slot_id,
                            smem_offsets=eff_smem_offsets,
                            node_var="node_i",
                            node_sym=reg_sym,
                            node_invariant_widths=node_invariant_widths,
                            use_dyn_offs_ptr=eff_use_offs_ptr,
                            smem_inlines=reg.smem_inlines,
                            fp16_dyn_steps=frozenset(fp16_dyn_steps),
                            lowp_is_bf16=use_bf16_gemm,
                            tmp_counter=[0],
                            preamble=sub_pre_sp,
                        )
                        stores_sp: list[str] = []
                        if s in eff_smem_offsets and s not in staged_einsum_inputs:
                            stores_sp.append(
                                f"sm_node[{eff_smem_offsets[s]} + j] = val_s;"
                            )
                        stores_sp.extend(
                            _emit_nl_scatter_epilogue(
                                s, "j", node_w == 32 and (inner % 32) == 0
                            )
                        )
                        if s in reg.external_outputs and s in dyn_slot_id:
                            sl_sp = dyn_slot_id[s]
                            off_sp = (
                                f"__ldg(dyn_offs + {sl_sp})"
                                if eff_use_offs_ptr
                                else f"dyn_off_{sl_sp}"
                            )
                            if not (s == fp16_step and fp16_skip_f32):
                                if s in fp16_dyn_steps:
                                    stores_sp.append(
                                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_sp})[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                                    )
                                else:
                                    stores_sp.append(
                                        f"reinterpret_cast<float*>(dyn_arena + {off_sp})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                                    )
                            if s == fp16_step:
                                stores_sp.append(
                                    f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                                )
                        sync_tail_sp = "\n  __syncwarp(node_mask);" if need_sync else ""
                        if not sp_r:
                            body_in = (
                                f"const float val_s = 0.0f;\n    {' '.join(stores_sp)}"
                            )
                        else:
                            ptr_init = ", ".join(str(x) for x in sp_ptr)
                            r_init = ", ".join(str(x) for x in sp_r)
                            v_init = ", ".join(f"{float(x).hex()}f" for x in sp_v)
                            inner_sp = "\n      ".join(
                                [
                                    *sub_pre_sp,
                                    f"ein_acc = fmaf(({x_rd_sp}), sp_v[sq], ein_acc);",
                                ]
                            )
                            body_in = (
                                f"static constexpr uint16_t sp_ptr[{len(sp_ptr)}] = {{{ptr_init}}};\n"
                                f"    static constexpr uint16_t sp_r[{len(sp_r)}] = {{{r_init}}};\n"
                                f"    static constexpr float sp_v[{len(sp_v)}] = {{{v_init}}};\n"
                                + (
                                    ("\n".join(hoist_oc_sp) + "\n    ")
                                    if hoist_oc_sp
                                    else ""
                                )
                                + f"const unsigned int wf = static_cast<unsigned int>({w_out_flat_e});\n"
                                f"    const unsigned int sb = static_cast<unsigned int>(sp_ptr[wf]);\n"
                                f"    const unsigned int se = static_cast<unsigned int>(sp_ptr[wf + 1u]);\n"
                                f"    float ein_acc = 0.0f;\n"
                                f"    for (unsigned int sq = sb; sq < se; ++sq) {{\n"
                                f"      const unsigned int ein_r = static_cast<unsigned int>(sp_r[sq]);\n"
                                f"      {inner_sp}\n"
                                f"    }}\n"
                                f"    const float val_s = ein_acc;\n"
                                f"    {' '.join(stores_sp)}"
                            )
                        if inner <= node_w:
                            body_lines.append(
                                f"  if (l_lane < {inner}) {{\n"
                                f"    const unsigned int j = static_cast<unsigned int>(l_lane);\n"
                                f"    {body_in}\n"
                                f"  }}{sync_tail_sp}"
                            )
                        else:
                            body_lines.append(
                                f"  for (unsigned int j = static_cast<unsigned int>(l_lane); j < {inner}u; j += kNodeW) {{\n"
                                f"    {body_in}\n"
                                f"  }}{sync_tail_sp}"
                            )
                        sparse_emitted = True
                        break
                    if sparse_emitted:
                        continue

            # Warp-cooperative register-tiled 2D per-row matmul fast paths (kNodeW=32).
            # Checked before k_split_r so 4x4 = (4, 32) @ (4, 32)^T contractions use
            # bank-conflict-free warp-wide K-reductions rather than strided k_split_r=2.
            if (
                node_w == 32
                and st_s.node.op == "einsum"
                and len(st_s.inputs) == 2
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and inner >= 16
            ):
                mm_code = _try_emit_warp_2d_matmul(
                    s=s,
                    st_s=st_s,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    reg=reg,
                    reg_sym=reg_sym,
                    eff_smem_offsets=eff_smem_offsets,
                    dyn_slot_id=dyn_slot_id,
                    fp16_dyn_steps=fp16_dyn_steps,
                    eff_use_offs_ptr=eff_use_offs_ptr,
                    fp16_step=fp16_step,
                    fp16_skip_f32=fp16_skip_f32,
                    lowp_ty=lowp_ty,
                    lowp_f_to_1=lowp_f_to_1,
                    lowp_1_to_f=lowp_1_to_f,
                    struct_masks=struct_sparsity_masks,
                    demand_masks=demand_sparsity_masks,
                    is_small_region=(len(active_eval_steps) <= 8),
                    direct_sparse_a=direct_sparse_a_info.get(s),
                    static_offsets=static_offsets,
                    uniform_constants=uniform_constants,
                    nl_reg_promoted=nl_reg_promoted,
                    nl_reg_var_names=nl_reg_var_names,
                    nl_scatter_store_fn=(
                        _emit_nl_scatter_epilogue if reg_scatters else None
                    ),
                )
                if mm_code is not None:
                    body_lines.append(mm_code)
                    continue

            # 2D Warp-parallel einsum: split the contraction axis `ein_r` across
            # kSplitR lanes per output element `j` whenever inner <= min(node_w, 32) // 2
            # and red_end >= 8, turning 10-lane x 49-iter serial loops into 30-lane parallel reductions!
            if (
                st_s.node.op == "einsum"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and 1 <= inner <= min(node_w, 32) // 2
            ):
                a_e = st_s.node.attrs
                sh_e = sym_shapes[s]
                _, eff_e = _local_eff_shape(sh_e, reg_sym)
                domains_e: dict[int, SymDim] = {}
                for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                    cs_e = sym_shapes[ch_e]
                    _, eff_ce = _local_eff_shape(cs_e, reg_sym)
                    for lbl_e, dim_e in zip(lbls_e, eff_ce, strict=True):
                        domains_e[lbl_e] = dim_e
                out_lbls_e = tuple(a_e["output"])
                red_lbls_e = sorted(lbl for lbl in domains_e if lbl not in out_lbls_e)
                red_shape_e = tuple(domains_e[lbl] for lbl in red_lbls_e)
                red_dim_e = _sym_product(red_shape_e)
                if (
                    red_dim_e.is_static
                    and red_dim_e.factor >= 8
                    and all(d.is_static for d in eff_e)
                ):
                    red_end = int(red_dim_e.factor)
                    max_split = min(min(node_w, 32) // inner, red_end)
                    # Choose kSplitR in {32, 16, 8, 4, 3, 2} for exact warp-shuffle reduction.
                    if max_split >= 4:
                        k_split_r = 1 << (max_split.bit_length() - 1)
                    else:
                        k_split_r = max_split  # 2 or 3
                    c_e = [
                        _cuda_sym_coord("ein_j", eff_e, ax, sym_ids, use_i32=True)
                        for ax in range(len(eff_e))
                    ]
                    hoist_oc_e: list[str] = []
                    out_map_e: dict[int, str] = {}
                    for ax, lbl in enumerate(out_lbls_e):
                        ce_i = c_e[ax]
                        if "/" in ce_i or "%" in ce_i:
                            oc_v = f"oc_{ax}"
                            hoist_oc_e.append(
                                f"      const unsigned int {oc_v} = {ce_i};"
                            )
                            out_map_e[lbl] = oc_v
                        else:
                            out_map_e[lbl] = ce_i
                    red_map_e = {
                        lbl: _cuda_sym_coord(
                            "ein_r", red_shape_e, ax, sym_ids, use_i32=True
                        )
                        for ax, lbl in enumerate(red_lbls_e)
                    }
                    all_map_e = {**out_map_e, **red_map_e}
                    sub_pre_e: list[str] = []
                    factors_e: list[str] = []
                    tmp_e = [0]
                    for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                        cs_e = sym_shapes[ch_e]
                        _, eff_ce = _local_eff_shape(cs_e, reg_sym)
                        flat_ce = _cuda_sym_flat(
                            [all_map_e[lbl] for lbl in lbls_e],
                            eff_ce,
                            sym_ids,
                            use_i32=True,
                        )
                        factors_e.append(
                            _emit_device_read_expr(
                                ch_e,
                                flat_ce,
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                mutable_static_steps=mutable_static_steps,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=eff_smem_offsets,
                                node_var="node_i",
                                node_sym=reg_sym,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=eff_use_offs_ptr,
                                smem_inlines=reg.smem_inlines,
                                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                lowp_is_bf16=use_bf16_gemm,
                                tmp_counter=tmp_e,
                                preamble=sub_pre_e,
                            )
                        )
                    prod_e = " * ".join(f"({f})" for f in factors_e) or "1.0f"
                    coeff_e = a_e["coefficient"]
                    scaled_e = (
                        "ein_acc"
                        if coeff_e == (1, 1)
                        else f"({_cuda_lit('float32', coeff_e)} * ein_acc)"
                    )
                    stores_e: list[str] = []
                    if s in eff_smem_offsets and s not in staged_einsum_inputs:
                        stores_e.append(
                            f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl_e = dyn_slot_id[s]
                        off_ee = (
                            f"__ldg(dyn_offs + {sl_e})"
                            if eff_use_offs_ptr
                            else f"dyn_off_{sl_e}"
                        )
                        if not (s == fp16_step and fp16_skip_f32):
                            if s in fp16_dyn_steps:
                                stores_e.append(
                                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_ee})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = {lowp_f_to_1}(val_s);"
                                )
                            else:
                                stores_e.append(
                                    f"reinterpret_cast<float*>(dyn_arena + {off_ee})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = val_s;"
                                )
                        if s == fp16_step:
                            stores_e.append(
                                f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = {lowp_f_to_1}(val_s);"
                            )
                    if k_split_r == 3:
                        shfl_code = (
                            f"    const float ein_p1 = __shfl_down_sync(node_mask, ein_acc, {inner}, kNodeW);\n"
                            f"    const float ein_p2 = __shfl_down_sync(node_mask, ein_acc, {2 * inner}, kNodeW);\n"
                            f"    ein_acc += ein_p1 + ein_p2;"
                        )
                    else:
                        shfl_code = (
                            f"#pragma unroll\n"
                            f"    for (int off = {k_split_r // 2}; off >= 1; off >>= 1) "
                            f"ein_acc += __shfl_down_sync(node_mask, ein_acc, off * {inner}, kNodeW);"
                        )
                    unroll_e = (
                        "#pragma unroll\n      "
                        if ((red_end + k_split_r - 1) // k_split_r <= 20)
                        else ""
                    )
                    loop_inner_e = "\n        ".join(
                        [*sub_pre_e, f"ein_acc += {prod_e};"]
                    )
                    sync_tail_e = "\n  __syncwarp(node_mask);" if need_sync else ""
                    hoist_block_e = ("\n".join(hoist_oc_e) + "\n") if hoist_oc_e else ""
                    body_lines.append(
                        f"  {{\n"
                        f"    float ein_acc = 0.0f;\n"
                        f"    if (l_lane < {inner * k_split_r}) {{\n"
                        f"      const unsigned int ein_part = static_cast<unsigned int>(l_lane) / {inner}u;\n"
                        f"      const unsigned int ein_j = static_cast<unsigned int>(l_lane) - ein_part * {inner}u;\n"
                        f"{hoist_block_e}"
                        f"      {unroll_e}for (unsigned int ein_r = ein_part; ein_r < {red_end}u; ein_r += {k_split_r}u) {{\n"
                        f"        {loop_inner_e}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"{shfl_code}\n"
                        f"    if (l_lane < {inner}) {{\n"
                        f"      const float val_s = {scaled_e};\n"
                        f"      {' '.join(stores_e)}\n"
                        f"    }}\n"
                        f"  }}{sync_tail_e}"
                    )
                    continue

            # 2D Warp-parallel einsum: split the contraction axis `ein_r` across
            # kSplitR lanes per output element `j` whenever inner <= min(node_w, 32) // 2
            # and red_end >= 8, turning 10-lane x 49-iter serial loops into 30-lane parallel reductions!
            if (
                st_s.node.op == "einsum"
                and st_s.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, s) == "float32"
                and 1 <= inner <= min(node_w, 32) // 2
            ):
                a_e = st_s.node.attrs
                sh_e = sym_shapes[s]
                eff_e = (
                    (SymDim(None, sh_e[0].factor), *sh_e[1:])
                    if (sh_e and sh_e[0].sym == reg_sym)
                    else sh_e
                )
                domains_e: dict[int, SymDim] = {}
                for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                    cs_e = sym_shapes[ch_e]
                    eff_ce = (
                        (SymDim(None, cs_e[0].factor), *cs_e[1:])
                        if (cs_e and cs_e[0].sym == reg_sym)
                        else cs_e
                    )
                    for lbl_e, dim_e in zip(lbls_e, eff_ce, strict=True):
                        domains_e[lbl_e] = dim_e
                out_lbls_e = tuple(a_e["output"])
                red_lbls_e = sorted(lbl for lbl in domains_e if lbl not in out_lbls_e)
                red_shape_e = tuple(domains_e[lbl] for lbl in red_lbls_e)
                red_dim_e = _sym_product(red_shape_e)
                if (
                    red_dim_e.is_static
                    and red_dim_e.factor >= 8
                    and all(d.is_static for d in eff_e)
                ):
                    red_end = int(red_dim_e.factor)
                    max_split = min(min(node_w, 32) // inner, red_end)
                    # Choose kSplitR in {32, 16, 8, 4, 3, 2} for exact warp-shuffle reduction.
                    if max_split >= 4:
                        k_split_r = 1 << (max_split.bit_length() - 1)
                    else:
                        k_split_r = max_split  # 2 or 3
                    c_e = [
                        _cuda_sym_coord("ein_j", eff_e, ax, sym_ids, use_i32=True)
                        for ax in range(len(eff_e))
                    ]
                    out_map_e = {lbl: c_e[ax] for ax, lbl in enumerate(out_lbls_e)}
                    red_map_e = {
                        lbl: _cuda_sym_coord(
                            "ein_r", red_shape_e, ax, sym_ids, use_i32=True
                        )
                        for ax, lbl in enumerate(red_lbls_e)
                    }
                    all_map_e = {**out_map_e, **red_map_e}
                    sub_pre_e: list[str] = []
                    factors_e: list[str] = []
                    tmp_e = [0]
                    for ch_e, lbls_e in zip(st_s.inputs, a_e["labels"], strict=True):
                        cs_e = sym_shapes[ch_e]
                        eff_ce = (
                            (SymDim(None, cs_e[0].factor), *cs_e[1:])
                            if (cs_e and cs_e[0].sym == reg_sym)
                            else cs_e
                        )
                        flat_ce = _cuda_sym_flat(
                            [all_map_e[lbl] for lbl in lbls_e],
                            eff_ce,
                            sym_ids,
                            use_i32=True,
                        )
                        factors_e.append(
                            _emit_device_read_expr(
                                ch_e,
                                flat_ce,
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=eff_smem_offsets,
                                node_var="node_i",
                                node_sym=reg_sym,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=eff_use_offs_ptr,
                                smem_inlines=reg.smem_inlines,
                                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                lowp_is_bf16=use_bf16_gemm,
                                tmp_counter=tmp_e,
                                preamble=sub_pre_e,
                            )
                        )
                    prod_e = " * ".join(f"({f})" for f in factors_e) or "1.0f"
                    coeff_e = a_e["coefficient"]
                    scaled_e = (
                        "ein_acc"
                        if coeff_e == (1, 1)
                        else f"({_cuda_lit('float32', coeff_e)} * ein_acc)"
                    )
                    stores_e: list[str] = []
                    if s in eff_smem_offsets and s not in staged_einsum_inputs:
                        stores_e.append(
                            f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl_e = dyn_slot_id[s]
                        off_ee = (
                            f"__ldg(dyn_offs + {sl_e})"
                            if eff_use_offs_ptr
                            else f"dyn_off_{sl_e}"
                        )
                        if not (s == fp16_step and fp16_skip_f32):
                            if s in fp16_dyn_steps:
                                stores_e.append(
                                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_ee})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = {lowp_f_to_1}(val_s);"
                                )
                            else:
                                stores_e.append(
                                    f"reinterpret_cast<float*>(dyn_arena + {off_ee})[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = val_s;"
                                )
                        if s == fp16_step:
                            stores_e.append(
                                f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + l_lane] = {lowp_f_to_1}(val_s);"
                            )
                    if k_split_r == 3:
                        shfl_code = (
                            f"    const float ein_p1 = __shfl_down_sync(node_mask, ein_acc, {inner}, kNodeW);\n"
                            f"    const float ein_p2 = __shfl_down_sync(node_mask, ein_acc, {2 * inner}, kNodeW);\n"
                            f"    ein_acc += ein_p1 + ein_p2;"
                        )
                    else:
                        shfl_code = (
                            f"#pragma unroll\n"
                            f"    for (int off = {k_split_r // 2}; off >= 1; off >>= 1) "
                            f"ein_acc += __shfl_down_sync(node_mask, ein_acc, off * {inner}, kNodeW);"
                        )
                    unroll_e = (
                        "#pragma unroll\n      "
                        if ((red_end + k_split_r - 1) // k_split_r <= 20)
                        else ""
                    )
                    loop_inner_e = "\n        ".join(
                        [*sub_pre_e, f"ein_acc += {prod_e};"]
                    )
                    sync_tail_e = "\n  __syncwarp(node_mask);" if need_sync else ""
                    body_lines.append(
                        f"  {{\n"
                        f"    float ein_acc = 0.0f;\n"
                        f"    if (l_lane < {inner * k_split_r}) {{\n"
                        f"      const int ein_part = l_lane / {inner};\n"
                        f"      const int ein_j = l_lane - ein_part * {inner};\n"
                        f"      {unroll_e}for (int ein_r = ein_part; ein_r < {red_end}; ein_r += {k_split_r}) {{\n"
                        f"        {loop_inner_e}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"{shfl_code}\n"
                        f"    if (l_lane < {inner}) {{\n"
                        f"      const float val_s = {scaled_e};\n"
                        f"      {' '.join(stores_e)}\n"
                        f"    }}\n"
                        f"  }}{sync_tail_e}"
                    )
                    continue

            pre, val = _emit_step_compute_stmt(
                s,
                "j",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=eff_smem_offsets,
                node_var="node_i",
                node_sym=reg_sym,
                local_vars=nl_local_vars if nl_local_vars else None,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=eff_use_offs_ptr,
                smem_inlines=reg.smem_inlines,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
            )
            stores: list[str] = []
            s_is_b_nl = plan.steps[s].node.spec.dtype == "bool"
            if s in nl_reg_promoted:
                _rv_nl = nl_reg_var_names.get(s, f"reg_s{s}")
                if nl_reg_promoted[s] in (1, 32):
                    stores.append(f"{_rv_nl} = val_s;")
                else:
                    stores.append(f"{_rv_nl}[(j) >> 5u] = val_s;")
            elif s in eff_smem_offsets and s not in staged_einsum_inputs:
                stores.append(
                    f"sm_node[{eff_smem_offsets[s]} + j] = ({'val_s ? 1.0f : 0.0f' if s_is_b_nl else 'val_s'});"
                )
            if not s_is_b_nl and reg_scatters:
                stores.extend(
                    _emit_nl_scatter_epilogue(
                        s, "j", node_w == 32 and inner >= 32 and (inner % 32) == 0
                    )
                )
            if s in reg.external_outputs and s in dyn_slot_id:
                sl = dyn_slot_id[s]
                off_e = (
                    f"__ldg(dyn_offs + {sl})" if eff_use_offs_ptr else f"dyn_off_{sl}"
                )
                if s_is_b_nl:
                    stores.append(
                        f"reinterpret_cast<uint8_t*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = static_cast<uint8_t>(val_s ? 1 : 0);"
                    )
                else:
                    if not (s == fp16_step and fp16_skip_f32):
                        if s in fp16_dyn_steps:
                            stores.append(
                                f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                            )
                        else:
                            stores.append(
                                f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                            )
                    if s == fp16_step:
                        stores.append(
                            f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                        )
            v_cty_nl = "bool" if s_is_b_nl else "float"
            inner_block = "\n    ".join(
                [*pre, f"const {v_cty_nl} val_s = {val};", *stores]
            )
            sync_tail = "\n  __syncwarp(node_mask);" if need_sync else ""
            if s in nl_reg_promoted and nl_reg_promoted[s] == 1:
                body_lines.append(
                    f"  {{\n"
                    f"    const unsigned int j = 0u;\n"
                    f"    {inner_block}\n"
                    f"  }}{sync_tail}"
                )
            elif inner <= 8:
                body_lines.append(
                    f"  if (l_lane < {inner}) {{\n"
                    f"    const unsigned int j = static_cast<unsigned int>(l_lane);\n"
                    f"    {inner_block}\n"
                    f"  }}{sync_tail}"
                )
            elif (
                node_w == 32
                and inner >= 64
                and (inner % 32) == 0
                and (
                    (s in nl_reg_promoted and nl_reg_promoted[s] >= 64)
                    or "reg_s" in inner_block
                )
            ):
                # Unroll lane-aligned multi-row register-array loops so `(j) >> 5u`
                # constant-folds to compile-time indices and avoids local-memory spill.
                body_lines.append(
                    f"#pragma unroll\n"
                    f"  for (unsigned int _r = 0u; _r < {inner // 32}u; ++_r) {{\n"
                    f"    const unsigned int j = (_r << 5u) + static_cast<unsigned int>(l_lane);\n"
                    f"    {inner_block}\n"
                    f"  }}{sync_tail}"
                )
            else:
                body_lines.append(
                    f"  for (unsigned int j = static_cast<unsigned int>(l_lane); j < {inner}u; j += kNodeW) {{\n"
                    f"    {inner_block}\n"
                    f"  }}{sync_tail}"
                )
        if in_nl_ep_loop:
            body_lines.append("    }\n  }")
        if has_inline_mma:
            _max_r_im = max(sp.r_sub for sp in reg_mma_specs)
            _max_np_im = max(sp.n_pad for sp in reg_mma_specs)
            _mma_a_elems = _max_r_im * 16 * 40
            _mma_w_elems = 32 * (_max_np_im + 8)
            _im_total_smem_b = 16 * smem_f * 4 + (_mma_a_elems + _mma_w_elems) * 2
            _im_min_ctas = max(
                2,
                min(
                    inline_mma_budget.target_ctas,
                    smem_per_sm_nl // max(1, _im_total_smem_b),
                ),
            )
            ksrc = f"""
__global__ void __launch_bounds__(256, {_im_min_ctas}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ fp16_weights_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  constexpr int kNodeW = 32;
  __shared__ float sm_all[16][{smem_f}];
  __shared__ {lowp_ty} sm_mma_a[{_mma_a_elems}];
  __shared__ {lowp_ty} sm_mma_w[{_mma_w_elems}];
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int l_lane = tid & 31;
  const unsigned node_mask = 0xffffffffu;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * 16LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(16), n_nodes - blk_m0));
  if (valid_m <= 0) return;
{hoisted_offs}{chr(10).join(body_lines)}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 15LL) / 16LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->fp16_weights_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch
        sc_smem_decl_nl = ""
        sc_init_nl = ""
        if reg_scatters:
            _sc_sm_lines = ["  __shared__ float sm_sc_red[kNodesPerBlk][33];"]
            _sc_d_loads: list[str] = []
            _sc_sm_stores: list[str] = []
            _sc_chk_lines: list[str] = []
            _sc_blk_reads: list[str] = []
            for _mi_s, (_ms_s, _ds_s) in enumerate(_sc_unique_maps):
                _sc_sm_lines.append(
                    f"  __shared__ int64_t sm_sc_d_{_mi_s}[kNodesPerBlk];"
                )
                _sc_sm_lines.append(f"  __shared__ int sm_sc_single_{_mi_s};")
                _m_sl_s = dyn_slot_id[_ms_s]
                _m_off_s = (
                    f"__ldg(dyn_offs + {_m_sl_s})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{_m_sl_s}"
                )
                _m_cty_s = (
                    "std::int64_t"
                    if plan.steps[_ms_s].node.spec.dtype == "int64"
                    else "std::int32_t"
                )
                _sc_d_loads.append(
                    f"  const int64_t sc_d_{_mi_s} = static_cast<int64_t>(__ldg(reinterpret_cast<const {_m_cty_s}*>(dyn_arena + {_m_off_s}) + static_cast<size_t>(node_i)));\n"
                    f"  bool blk_single_{_mi_s} = false;"
                )
                _sc_sm_stores.append(
                    f"      if (l_lane == 0) sm_sc_d_{_mi_s}[node_in_blk] = sc_d_{_mi_s};"
                )
                _sc_chk_lines.append(
                    f"        {{ const int64_t _d0 = sm_sc_d_{_mi_s}[0]; int _ok = (_d0 >= 0LL && _d0 < sym{_ds_s}) ? 1 : 0;\n"
                    f"        for (int _k = 1; _k < kNodesPerBlk; ++_k) {{ if (sm_sc_d_{_mi_s}[_k] != _d0) _ok = 0; }}\n"
                    f"        sm_sc_single_{_mi_s} = _ok; }}"
                )
                _sc_blk_reads.append(
                    f"      blk_single_{_mi_s} = (sm_sc_single_{_mi_s} != 0);"
                )
            sc_smem_decl_nl = "\n".join(_sc_sm_lines) + "\n"
            sc_init_nl = (
                "  const bool full_blk = (static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + kNodesPerBlk <= n_nodes);\n"
                + "\n".join(_sc_d_loads)
                + "\n  if constexpr (kNodesPerBlk > 1) {\n"
                "    if (full_blk) {\n"
                + "\n".join(_sc_sm_stores)
                + "\n      __syncthreads();\n"
                "      if (threadIdx.x == 0) {\n"
                + "\n".join(_sc_chk_lines)
                + "\n      }\n"
                "      __syncthreads();\n" + "\n".join(_sc_blk_reads) + "\n    }\n  }\n"
            )
        smem_decl_nl = (
            f"  __shared__ float sm_all[kNodesPerBlk][{smem_f}];\n"
            if smem_f > 0
            else ""
        ) + sc_smem_decl_nl
        smem_ptr_nl = (
            "  float* __restrict__ sm_node = sm_all[node_in_blk];\n"
            if smem_f > 0
            else ""
        )
        reg_decls_nl = ("\n".join(nl_reg_decls) + "\n") if nl_reg_decls else ""
        # Derive minBlocksPerMultiprocessor from CudaTargetInfo SMEM and 64-reg
        # occupancy budgets so kernels just above 64 regs (e.g. 66..74 regs) do
        # not drop a full CTA/SM occupancy wave.
        _regs_sm_lb = int(getattr(plan.target, "registers_per_sm", 65536))
        _max_blk_lb = max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))
        _smem_blk_lb = max(
            1,
            nodes_per_blk * (smem_f * 4 + _sc_extra_smem_per_node)
            + _sc_extra_smem_fixed,
        )
        _ctas_smem_lb = smem_per_sm_nl // _smem_blk_lb
        _ctas_64r_lb = _regs_sm_lb // (64 * threads_per_blk)
        nl_min_ctas_main = max(2, min(_max_blk_lb, _ctas_smem_lb, _ctas_64r_lb))
        ksrc = f"""
template <int kNodeW, int kNodesPerBlk>
__global__ void __launch_bounds__(kNodeW * kNodesPerBlk, (kNodesPerBlk == 1 ? 4 : {nl_min_ctas_main})) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{smem_decl_nl}  constexpr int kNodeShift = (kNodeW == 8) ? 3 : ((kNodeW == 16) ? 4 : 5);
  const int node_in_blk = (kNodesPerBlk == 1) ? 0 : (threadIdx.x >> kNodeShift);
  const int l_lane = threadIdx.x & (kNodeW - 1);
  const unsigned node_mask = (kNodeW == 8)
      ? (0xffu << ((node_in_blk & 3) * 8))
      : ((kNodeW == 16) ? ((node_in_blk & 1) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu);
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + node_in_blk;
  if (node_i >= n_nodes) return;
{hoisted_offs}{sc_init_nl}{smem_ptr_nl}{reg_decls_nl}{chr(10).join(body_lines)}
}}
"""
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      if (n_nodes <= 1536) {{
        {kname}<32, 1><<<static_cast<int>(n_nodes), 32, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }} else {{
        const int blocks = static_cast<int>((n_nodes + {nodes_per_blk - 1}LL) / {nodes_per_blk}LL);
        {kname}<{node_w}, {nodes_per_blk}><<<blocks, {threads_per_blk}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }}
    }}
  }}"""
        return ksrc, launch

    # Emit standalone general kernels & dispatch statements in exact topological plan order.
    # Track the step and producing eval op_id currently cached at offset 0 of
    # ctx->fp16_scratch_offset so consecutive GEMMs consuming the same activation
    # skip redundant casts AND record exact structured scratch producer dependencies.
    last_fp16_scratch_step: int | None = None
    last_fp16_scratch_op: int | None = None

    def _set_fp16_scratch_cache(step_id: int | None, producer_op: int | None) -> None:
        nonlocal last_fp16_scratch_step, last_fp16_scratch_op
        last_fp16_scratch_step = step_id
        last_fp16_scratch_op = producer_op if step_id is not None else None

    for i, step in enumerate(plan.steps):
        if (
            (step.virtual and i not in force_materialize_steps)
            or i in uniform_constants
            or i in fused_dot_absorbed
            or i in concat_gemm_elided
            or i in slice_gemm_elided
            or i in static_gemm_add_elided
            or i in interleaved_batched_elided
            or i in shared_a_b2_elided
            or i in nl_scatter_absorbed
        ):
            continue
        if step.node.op in ("input", "constant"):
            continue
        if i in bss_fwd_launch_by_step:
            bm_f = next(
                (bm for bm in bss_matches if bm.fwd_scatter_step == i),
                bss_inline_match.bss if bss_inline_match is not None else None,
            )
            r_bm = (
                [
                    dyn_slot_id[s]
                    for s in (
                        bm_f.x_step,
                        bm_f.b_step,
                        bm_f.dst_idx_step,
                        bm_f.h_table_step,
                        bm_f.h_idx_step,
                    )
                    if s is not None and s in dyn_slot_id
                ]
                if bm_f is not None
                else (
                    [
                        dyn_slot_id[s]
                        for s in (
                            edge_gemm_csr_match.edge_vec_step,
                            edge_gemm_csr_match.dst_idx_step,
                            edge_gemm_csr_match.dst_type_e_step,
                            edge_gemm_csr_match.src_type_e_step,
                        )
                        if s is not None and s in dyn_slot_id
                    ]
                    if edge_gemm_csr_match is not None
                    and edge_gemm_csr_match.fwd_scatter_step == i
                    else []
                )
            )
            if edge_demat_match is not None and edge_demat_match.fwd_anchor_step == i:
                w_bm = [
                    dyn_slot_id[s]
                    for s in edge_demat_match.fwd_scatter_steps
                    if s in dyn_slot_id
                ]
                r_bm = [_static_key(s) for s in edge_demat_match.mutable_static_deps]
            else:
                w_bm = [dyn_slot_id[i]] if i in dyn_slot_id else []
            _add_eval(
                bss_fwd_launch_by_step[i],
                i,
                i,
                w_bm,
                r_bm,
                force_lane0=True,
                cost=3,
                coalescing_barrier=True,
            )
            continue
        if i in bss_bwd_launch_by_step:
            bm_b = next(
                (bm for bm in bss_matches if bm.bwd_trigger_step == i),
                bss_inline_match.bss if bss_inline_match is not None else None,
            )
            if bm_b is not None:
                r_bm = [
                    dyn_slot_id[s]
                    for s in (
                        bm_b.dacc_step,
                        bm_b.x_step,
                        bm_b.b_step,
                        bm_b.dst_idx_step,
                        bm_b.h_table_step,
                        bm_b.h_idx_step,
                    )
                    if s is not None and s in dyn_slot_id
                ]
                w_bm = [
                    dyn_slot_id[s]
                    for s in (bm_b.dx_step, bm_b.db_step, bm_b.dh_table_step)
                    if s is not None and s in dyn_slot_id
                ]
            elif edge_demat_match is not None and edge_demat_match.edge_grad_step == i:
                r_bm = [
                    dyn_slot_id[d_s]
                    for d_s in edge_demat_match.bwd_d_out_steps
                    if d_s in dyn_slot_id
                ] + [_static_key(s) for s in edge_demat_match.mutable_static_deps]
                w_bm = []
            elif (
                edge_gemm_csr_match is not None
                and edge_gemm_csr_match.edge_grad_step == i
            ):
                r_bm = [
                    dyn_slot_id[s]
                    for s in (
                        edge_gemm_csr_match.d_out_step,
                        edge_gemm_csr_match.edge_vec_step,
                        edge_gemm_csr_match.dst_idx_step,
                        edge_gemm_csr_match.dst_type_e_step,
                        edge_gemm_csr_match.src_type_e_step,
                    )
                    if s is not None and s in dyn_slot_id
                ]
                w_bm = [dyn_slot_id[i]] if i in dyn_slot_id else []
            else:
                r_bm = []
                w_bm = []
            _add_eval(
                bss_bwd_launch_by_step[i],
                i,
                i,
                w_bm,
                r_bm,
                force_lane0=True,
                cost=3,
                coalescing_barrier=True,
            )
            continue
        if i in bss_bwd_skip_steps or i in bss_absorbed:
            continue
        if csr_match is not None:
            if i == csr_match.fwd_scatter_step:
                _add_eval(
                    csr_fwd_launch,
                    i,
                    i,
                    (dyn_slot_id[i],),
                    (),
                    force_lane0=True,
                    cost=3,
                    coalescing_barrier=True,
                )
                continue
            if i == csr_match.bwd_grad_output_step:
                bwd_in_s = plan.steps[csr_match.bwd_select_step].inputs[0]
                _add_eval(
                    csr_bwd_launch,
                    i,
                    i,
                    (),
                    (dyn_slot_id[bwd_in_s],) if bwd_in_s in dyn_slot_id else (),
                    force_lane0=True,
                    cost=3,
                    coalescing_barrier=True,
                )
                continue
            if i in csr_absorbed:
                continue
        if mlp_match is not None:
            if i == mlp_match.anchor_step:
                r_mlp = [
                    dyn_slot_id[s]
                    for s in (mlp_match.x_step, mlp_match.e_bias_step)
                    if s is not None and s in dyn_slot_id
                ]
                w_mlp = [
                    dyn_slot_id[s] if s in dyn_slot_id else _static_key(s)
                    for s in (
                        mlp_match.dx_step,
                        mlp_match.atom_energy_step,
                        mlp_match.total_energy_step,
                    )
                    if s is not None and (s in dyn_slot_id or s in mutable_static_steps)
                ]
                _add_eval(
                    mlp_eval_launch,
                    mlp_match.first_step,
                    i,
                    w_mlp,
                    r_mlp,
                    uses_cublas=True,
                    force_lane0=True,
                    cost=4,
                    coalescing_barrier=True,
                )
                continue
            if i in mlp_absorbed:
                continue

        if i in tile_gemm_absorbed:
            if i in tile_gemm_by_anchor:
                _tgr = tile_gemm_by_anchor[i]
                _tg_ksrc, _tg_launch, _tg_w, _tg_r = emit_tile_cross_gemm_kernel(
                    _tgr,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    fp16_weight_map=fp16_weight_map,
                    node_invariant_widths=node_invariant_widths,
                    use_bf16=use_bf16_gemm,
                    prefix=prefix,
                )
                kernel_defs.append(_tg_ksrc)
                _add_eval(
                    _tg_launch,
                    _tgr.first_step,
                    _tgr.anchor_step,
                    _tg_w,
                    _tg_r,
                    uses_cublas=False,
                    force_lane0=False,
                    cost=2,
                    chunk_sym=_tgr.sym_name,
                    chunk_kind="normal",
                )
            continue

        if i in support_elided_steps:
            continue
        if i in step_to_region:
            reg = step_to_region[i]
            if reg.region_id in dynk_prologue_elided_regions:
                region_emitted.add(reg.region_id)
                continue
            if reg.region_id not in region_emitted:
                region_emitted.add(reg.region_id)
                ksrc, launch = _emit_region_kernel(reg)
                if not launch:
                    continue
                kernel_defs.append(ksrc)
                w_r, r_r = _region_rw_slots(reg)
                uses_fp16_scr = reg.region_id in fused_fp16_reg_step
                fe_r = fused_dot_epilogue.get(reg.region_id)
                writes_static = bool(
                    fe_r is not None
                    and fe_r[1] is not None
                    and fe_r[1] not in dyn_slot_id
                )
                nl_chunk_ok = (
                    reg.region_id not in fused_dot_by_reg
                    and reg.region_id not in fused_dot_epilogue
                )
                reg_sc_list = nl_scatter_by_reg.get(reg.region_id)
                if reg_sc_list:
                    _sc_zero_parts = [
                        f"  {{\n"
                        f"    const int64_t dst_cnt = ({_w_z}LL * ctx->sym_extents[{_ds_z}]);\n"
                        f"    if (dst_cnt > 0) {{\n"
                        f"      cudaMemsetAsync(reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[_sc_z]}]), 0, static_cast<size_t>(dst_cnt) * sizeof(float), stream);\n"
                        f"    }}\n"
                        f"  }}"
                        for _, _sc_z, _, _ds_z, _w_z in reg_sc_list
                    ]
                    nl_pre_zero = "\n".join(_sc_zero_parts)
                    nl_full_stmt = f"{nl_pre_zero}\n{launch}"
                    nl_chunk_kind = "accum" if nl_chunk_ok else "none"
                    nl_acc_writes = tuple(
                        dyn_slot_id[_sc_z]
                        for _, _sc_z, _, _, _ in reg_sc_list
                        if _sc_z in dyn_slot_id
                    )
                else:
                    nl_pre_zero = ""
                    nl_full_stmt = launch
                    nl_chunk_kind = "normal" if nl_chunk_ok else "none"
                    nl_acc_writes = ()
                reg_op_id = _add_eval(
                    nl_full_stmt,
                    reg.steps[0],
                    reg.steps[-1],
                    w_r,
                    r_r,
                    uses_cublas=uses_fp16_scr,
                    force_lane0=uses_fp16_scr or writes_static,
                    chunk_sym=reg.sym_name if nl_chunk_ok else None,
                    chunk_kind=nl_chunk_kind,
                    pre_zero_stmt=nl_pre_zero if nl_chunk_ok else "",
                    chunk_stmt=launch if (reg_sc_list and nl_chunk_ok) else "",
                    writes_scratch=uses_fp16_scr,
                    accum_writes=nl_acc_writes,
                )
                if uses_fp16_scr:
                    _set_fp16_scratch_cache(
                        fused_fp16_reg_step[reg.region_id][0], reg_op_id
                    )
            continue

        if i in row_dot_info:
            # Coalesced 1-warp-per-atom float4 row dot-product kernel (replaces
            # 32x-uncoalesced 1-thread-per-atom einsum loop).
            x_s, w_s, w_len, alpha_f = row_dot_info[i]
            x_sl = dyn_slot_id[x_s]
            d_sl = dyn_slot_id[i]
            w_off = static_offsets[w_s]
            kname = f"{prefix}step_{i}_rowdot"
            scale_expr = "acc" if alpha_f == 1.0 else f"(acc * {alpha_f:.9e}f)"
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena, size_t dyn_off_x, size_t dyn_off_out) {{
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * 8LL + warp_in_blk;
  if (node_i >= n_nodes) return;
  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_x) + node_i * ({w_len // 4}LL);
  const float4* __restrict__ w4 = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);
  float acc = 0.0f;
  for (int c4 = lane; c4 < {w_len // 4}; c4 += 32) {{
    const float4 xv = x4[c4];
    const float4 wv = __ldg(w4 + c4);
    acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) reinterpret_cast<float*>(dyn_arena + dyn_off_out)[node_i] = {scale_expr};
}}
""")
            n_sid = sym_ids["N"]
            _add_eval(
                f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{n_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 7LL) / 8LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena, ctx->dyn_offsets[{x_sl}], ctx->dyn_offsets[{d_sl}]);
    }}
  }}""",
                i,
                i,
                (d_sl,),
                (x_sl,),
            )
            continue

        if i in broadcast_batched_gemms:
            # Broadcast-batched strided GEMM (one operand unbatched with stride=0,
            # one operand batched on dynamic leading symbol B).
            bbg = broadcast_batched_gemms[i]
            assert bbg.b_dim.sym is not None
            op_a_cm = "CUBLAS_OP_T" if bbg.trans_a else "CUBLAS_OP_N"
            op_b_cm = "CUBLAS_OP_T" if bbg.trans_b else "CUBLAS_OP_N"
            g_dtype = step.node.spec.dtype
            g_cty = _ctype(g_dtype)
            g_cuda_ty = "CUDA_R_64F" if g_dtype == "float64" else "CUDA_R_32F"
            compute_t = (
                "CUBLAS_COMPUTE_64F" if g_dtype == "float64" else "CUBLAS_COMPUTE_32F"
            )
            g_alpha_lit = (
                f"{bbg.alpha:.17e}" if g_dtype == "float64" else f"{bbg.alpha:.9e}f"
            )
            m_g_val = int(bbg.m_dim.factor)
            n_g_val = int(bbg.n_dim.factor)
            k_g_val = int(bbg.k_dim.factor)
            lda_val = m_g_val if bbg.trans_a else k_g_val
            ldb_val = k_g_val if bbg.trans_b else n_g_val
            ldc_val = n_g_val
            stride_a = (m_g_val * k_g_val) if bbg.a_batched else 0
            stride_b = (k_g_val * n_g_val) if bbg.b_batched else 0
            stride_c = m_g_val * n_g_val
            b_host_expr = (
                f"ctx->sym_extents[{sym_ids[bbg.b_dim.sym]}]"
                if bbg.b_dim.factor == 1
                else f"({bbg.b_dim.factor}LL * ctx->sym_extents[{sym_ids[bbg.b_dim.sym]}])"
            )

            def _bbg_ptr(s_idx: int) -> str:
                if s_idx in dyn_slot_id:
                    return f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[s_idx]}])"
                return f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[s_idx]}ULL)"

            a_ptr_b = _bbg_ptr(bbg.a_step)
            b_ptr_b = _bbg_ptr(bbg.b_step)
            c_ptr_b = f"reinterpret_cast<{g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            bbg_w_sl = [dyn_slot_id[i]]
            bbg_r_sl = [
                dyn_slot_id[s] for s in (bbg.a_step, bbg.b_step) if s in dyn_slot_id
            ]
            use_lowp_bbg = (
                use_lowp_gemm
                and g_dtype == "float32"
                and (
                    (
                        bbg.a_batched
                        and bbg.a_step in dyn_slot_id
                        and bbg.b_step in fp16_weight_map
                    )
                    or (
                        bbg.b_batched
                        and bbg.b_step in dyn_slot_id
                        and bbg.a_step in fp16_weight_map
                    )
                )
            )
            bbg_writes_scratch = False
            bbg_cache_step: int | None = None
            if use_lowp_bbg:
                c_cuda_ty_b = lowp_cuda_ty if i in fp16_dyn_steps else "CUDA_R_32F"
                c_ptr_lowp = (
                    f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                    if i in fp16_dyn_steps
                    else c_ptr_b
                )
                if bbg.a_batched:
                    b16_off, _ = fp16_weight_map[bbg.b_step]
                    if bbg.a_step in fp16_dyn_steps:
                        setup_b = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[bbg.a_step]}]);\n"
                    else:
                        setup_b = (
                            f"      const int64_t total_dyn = static_cast<int64_t>(B_g) * {m_g_val * k_g_val}LL;\n"
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_dyn + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr_b}, a16, total_dyn);\n"
                        )
                        bbg_writes_scratch = True
                        bbg_cache_step = bbg.a_step
                    setup_b += f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);\n"
                else:
                    a16_off, _ = fp16_weight_map[bbg.a_step]
                    setup_b = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {a16_off}ULL);\n"
                    if bbg.b_step in fp16_dyn_steps:
                        setup_b += f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[bbg.b_step]}]);\n"
                    else:
                        setup_b += (
                            f"      const int64_t total_dyn = static_cast<int64_t>(B_g) * {k_g_val * n_g_val}LL;\n"
                            f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_dyn + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr_b}, b16, total_dyn);\n"
                        )
                        bbg_writes_scratch = True
                        bbg_cache_step = bbg.b_step
                bbg_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const float alpha = {bbg.alpha:.9e}f, beta = 0.0f;
{setup_b}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_val}, {stride_b}LL,
          a16, {lowp_cuda_ty}, {lda_val}, {stride_a}LL,
          &beta,
          {c_ptr_lowp}, {c_cuda_ty_b}, {ldc_val}, {stride_c}LL,
          B_g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
            else:
                bbg_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = 0;
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          {b_ptr_b}, {g_cuda_ty}, {ldb_val}, {stride_b}LL,
          {a_ptr_b}, {g_cuda_ty}, {lda_val}, {stride_a}LL,
          &beta,
          {c_ptr_b}, {g_cuda_ty}, {ldc_val}, {stride_c}LL,
          B_g, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            bbg_op_id = _add_eval(
                bbg_stmt,
                i,
                i,
                bbg_w_sl,
                bbg_r_sl,
                uses_cublas=True,
                cost=3,
                chunk_sym=bbg.b_dim.sym,
                chunk_kind="normal" if bbg.b_dim.sym is not None else "none",
                writes_scratch=bbg_writes_scratch,
            )
            if bbg_writes_scratch:
                _set_fp16_scratch_cache(bbg_cache_step, bbg_op_id)
            continue

        if i in run_grouped_gemms:
            # Run-grouped static-batch GEMM over a repeated-index gather weight:
            # emits one contiguous cublasGemmEx per unique weight run, eliminating
            # 4x-49x weight duplication and increasing Tensor Core occupancy.
            rgg = run_grouped_gemms[i]
            assert rgg.m_dim.sym is not None
            op_b_cm = "CUBLAS_OP_T" if rgg.trans_b else "CUBLAS_OP_N"
            g_dtype = step.node.spec.dtype
            g_cty = _ctype(g_dtype)
            g_cuda_ty = "CUDA_R_64F" if g_dtype == "float64" else "CUDA_R_32F"
            compute_t = (
                "CUBLAS_COMPUTE_64F"
                if g_dtype == "float64"
                else (
                    "CUBLAS_COMPUTE_32F_FAST_TF32"
                    if gemm_precision == "tf32"
                    else "CUBLAS_COMPUTE_32F"
                )
            )
            g_alpha_lit = (
                f"{rgg.alpha:.17e}" if g_dtype == "float64" else f"{rgg.alpha:.9e}f"
            )
            n_g_val = int(rgg.n_dim.factor)
            k_g_val = int(rgg.k_dim.factor)
            ldb_cm = k_g_val if rgg.trans_b else n_g_val
            ldc_cm = n_g_val
            m_host_expr = (
                f"ctx->sym_extents[{sym_ids[rgg.m_dim.sym]}]"
                if rgg.m_dim.factor == 1
                else f"({rgg.m_dim.factor}LL * ctx->sym_extents[{sym_ids[rgg.m_dim.sym]}])"
            )
            a_ptr_r = f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[rgg.a_step]}])"
            w_ptr_r = f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[rgg.w_step]}ULL)"
            c_ptr_r = f"reinterpret_cast<{g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            rgg_w_sl = [dyn_slot_id[i]]
            rgg_r_sl = tuple(
                {
                    dyn_slot_id[rgg.a_step],
                    *_static_read_keys((rgg.w_step,)),
                }
            )
            use_lowp_rgg = (
                use_lowp_gemm
                and g_dtype == "float32"
                and (
                    rgg.w_step in fp16_weight_map or rgg.w_step in mutable_static_steps
                )
            )
            rgg_reads_scratch = False
            rgg_writes_scratch = False
            rgg_scratch_producer_op: int | None = None
            rgg_cache_action: tuple[str, int | None] = ("keep", None)
            rgg_uses_cublas = True
            if use_lowp_rgg and i in rgg_mma_configs:
                # Fused multi-group Tensor-Core MMA kernel: executes all weight
                # runs in one saturated grid launch, reads FP32 or BF16/FP16 A
                # directly (zero scratch cast), and frees the cuBLAS stream.
                rgg_bm, rgg_bn, rgg_stages, rgg_aligned = rgg_mma_configs[i]
                rgg_a_lowp = rgg.a_step in fp16_dyn_steps
                rgg_y_lowp = i in fp16_dyn_steps
                rgg_uses_cublas = False
                rgg_setup_m: list[str] = []
                if rgg.w_step in fp16_weight_map:
                    w16_off, _ = fp16_weight_map[rgg.w_step]
                    rgg_setup_m.append(
                        f"      const {lowp_ty}* w16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {w16_off}ULL);"
                    )
                else:
                    w_tot = int(plan.steps[rgg.w_step].node.spec.size)
                    rgg_setup_m.append(
                        f"      {lowp_ty}* w16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                    rgg_setup_m.append(
                        f"      {lowp_cast_kname}<<<static_cast<int>(({w_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({w_ptr_r}, w16, {w_tot}LL);"
                    )
                    rgg_writes_scratch = True
                    rgg_cache_action = ("clear", None)
                a_raw_expr = f"static_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[rgg.a_step]}])"
                y_raw_expr = f"static_cast<void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                n_runs_m = len(rgg.runs)
                sb_init = ", ".join(str(sb) for sb, _, _ in rgg.runs)
                rl_init = ", ".join(str(rl) for _, rl, _ in rgg.runs)
                si_init = ", ".join(str(si) for _, _, si in rgg.runs)
                tot_tiles_expr = " + ".join(
                    f"static_cast<int>((({rl}LL * M_g) + {rgg_bm - 1}LL) / {rgg_bm}LL)"
                    for _, rl, _ in rgg.runs
                )
                n_tiles_m = (n_g_val + rgg_bn - 1) // rgg_bn
                rgg_threads_m = 256 if (rgg_bm == 64 or rgg_bn >= 64) else 128
                rgg_tb_s = "true" if rgg.trans_b else "false"
                rgg_al_s = "true" if rgg_a_lowp else "false"
                rgg_yl_s = "true" if rgg_y_lowp else "false"
                rgg_alg_s = "true" if rgg_aligned else "false"
                rgg_stmt = (
                    "  {\n"
                    f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                    "    if (M_g > 0) {\n"
                    + "\n".join(rgg_setup_m)
                    + "\n"
                    + f"      const {prefix}RggRuns rgg_runs = {{{n_runs_m}, {{{sb_init}}}, {{{rl_init}}}, {{{si_init}}}}};\n"
                    + f"      const int tot_m_tiles = {tot_tiles_expr};\n"
                    + f"      dim3 rgg_grid(tot_m_tiles, {n_tiles_m});\n"
                    + f"      {prefix}run_grouped_mma<{rgg_bm}, {rgg_bn}, {rgg_tb_s}, {rgg_al_s}, {rgg_yl_s}, {rgg_stages}, {rgg_alg_s}><<<rgg_grid, {rgg_threads_m}, 0, stream>>>(\n"
                    + f"          {a_raw_expr}, w16, {y_raw_expr}, M_g, {k_g_val}, {n_g_val}, {rgg.alpha:.9e}f, rgg_runs);\n"
                    + "    }\n  }"
                )
            elif use_lowp_rgg:
                c_cuda_ty_r = lowp_cuda_ty if i in fp16_dyn_steps else "CUDA_R_32F"
                c_ptr_lowp_r = (
                    f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                    if i in fp16_dyn_steps
                    else c_ptr_r
                )
                setup_lines_r: list[str] = []
                if rgg.a_step in fp16_dyn_steps:
                    setup_lines_r.append(
                        f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[rgg.a_step]}]);"
                    )
                elif (
                    last_fp16_scratch_step == rgg.a_step
                    and rgg.w_step not in mutable_static_steps
                ):
                    setup_lines_r.append(
                        f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                    rgg_reads_scratch = True
                    rgg_scratch_producer_op = last_fp16_scratch_op
                else:
                    setup_lines_r.append(
                        f"      const int64_t total_a = {rgg.b_total}LL * static_cast<int64_t>(M_g) * {k_g_val}LL;"
                    )
                    setup_lines_r.append(
                        f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                    setup_lines_r.append(
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr_r}, a16, total_a);"
                    )
                    rgg_writes_scratch = True
                if rgg.w_step in fp16_weight_map:
                    w16_off, _ = fp16_weight_map[rgg.w_step]
                    setup_lines_r.append(
                        f"      const {lowp_ty}* w16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {w16_off}ULL);"
                    )
                    if rgg.a_step not in fp16_dyn_steps and not rgg_reads_scratch:
                        rgg_cache_action = ("set", rgg.a_step)
                else:
                    w_tot = int(plan.steps[rgg.w_step].node.spec.size)
                    if rgg.a_step in fp16_dyn_steps:
                        setup_lines_r.append(
                            f"      {lowp_ty}* w16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                    else:
                        setup_lines_r.append(
                            "      const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                        )
                        setup_lines_r.append(f"      {lowp_ty}* w16 = a16 + a16_al;")
                    setup_lines_r.append(
                        f"      {lowp_cast_kname}<<<static_cast<int>(({w_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({w_ptr_r}, w16, {w_tot}LL);"
                    )
                    rgg_writes_scratch = True
                    rgg_cache_action = ("clear", None)
                run_calls: list[str] = []
                for start_b, run_len, src_idx in rgg.runs:
                    run_calls.append(
                        f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, {run_len} * M_g, {k_g_val},\n"
                        f"                   &alpha, w16 + {src_idx * k_g_val * n_g_val}LL, {lowp_cuda_ty}, {ldb_cm},\n"
                        f"                   a16 + {start_b * k_g_val}LL * static_cast<int64_t>(M_g), {lowp_cuda_ty}, {k_g_val},\n"
                        f"                   &beta, ({c_ptr_lowp_r}) + {start_b * n_g_val}LL * static_cast<int64_t>(M_g), {c_cuda_ty_r}, {ldc_cm},\n"
                        f"                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);"
                    )
                rgg_stmt = (
                    "  {\n"
                    f"    const int M_g = static_cast<int>({m_host_expr});\n"
                    "    if (M_g > 0) {\n"
                    f"      const float alpha = {rgg.alpha:.9e}f, beta = 0.0f;\n"
                    + "\n".join(setup_lines_r)
                    + "\n"
                    + "\n".join(run_calls)
                    + "\n    }\n  }"
                )
            else:
                run_calls_f: list[str] = []
                for start_b, run_len, src_idx in rgg.runs:
                    run_calls_f.append(
                        f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, {run_len} * M_g, {k_g_val},\n"
                        f"                   &alpha, ({w_ptr_r}) + {src_idx * k_g_val * n_g_val}LL, {g_cuda_ty}, {ldb_cm},\n"
                        f"                   ({a_ptr_r}) + {start_b * k_g_val}LL * static_cast<int64_t>(M_g), {g_cuda_ty}, {k_g_val},\n"
                        f"                   &beta, ({c_ptr_r}) + {start_b * n_g_val}LL * static_cast<int64_t>(M_g), {g_cuda_ty}, {ldc_cm},\n"
                        f"                   {compute_t}, CUBLAS_GEMM_DEFAULT);"
                    )
                rgg_stmt = (
                    "  {\n"
                    f"    const int M_g = static_cast<int>({m_host_expr});\n"
                    "    if (M_g > 0) {\n"
                    f"      const {g_cty} alpha = {g_alpha_lit}, beta = 0;\n"
                    + "\n".join(run_calls_f)
                    + "\n    }\n  }"
                )
            rgg_op_id = _add_eval(
                rgg_stmt,
                i,
                i,
                rgg_w_sl,
                rgg_r_sl,
                uses_cublas=rgg_uses_cublas,
                cost=3,
                chunk_sym=rgg.m_dim.sym,
                chunk_kind="normal" if rgg.m_dim.sym is not None else "none",
                reads_scratch=rgg_reads_scratch,
                writes_scratch=rgg_writes_scratch,
                scratch_producer_op=rgg_scratch_producer_op,
            )
            if rgg_cache_action[0] == "set":
                _set_fp16_scratch_cache(rgg_cache_action[1], rgg_op_id)
            elif rgg_cache_action[0] == "clear":
                _set_fp16_scratch_cache(None, None)
            continue

        if i in gemm_steps:
            # Direct cuBLAS GEMM (unbatched cublasGemmEx and static/dynamic batched
            # cublasGemmStridedBatchedEx; row-major C[B,M,N] = alpha*op(A)@op(B) + beta*C
            #  <=> col-major C^T[N,M] = alpha*op(B)^T @ op(A)^T + beta*C^T).
            g = gemm_contract(step.node)
            assert g is not None
            b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
            kind = str(step.gemm)
            swapped = kind.startswith("direct-swap-")
            flags = kind.removeprefix("direct-swap-").removeprefix("direct-")
            trans_a = flags[0] == "T"
            trans_b = flags[1] == "T"
            a_step, b_step = (
                (step.inputs[1], step.inputs[0])
                if swapped
                else (step.inputs[0], step.inputs[1])
            )
            a_is_interleaved = i in interleaved_a_src
            b_is_interleaved = i in interleaved_b_src
            c_is_interleaved = i in interleaved_c_alias
            if a_is_interleaved:
                a_step = interleaved_a_src[i]
            if b_is_interleaved:
                b_step = interleaved_b_src[i]
            if swapped:
                m_dim, n_dim = n_dim, m_dim
            op_a_cm = "CUBLAS_OP_T" if trans_a else "CUBLAS_OP_N"
            op_b_cm = "CUBLAS_OP_T" if trans_b else "CUBLAS_OP_N"
            n_g_val = int(n_dim.factor)
            k_g_val = int(k_dim.factor)
            ldb_cm = k_g_val if trans_b else n_g_val
            ldc_cm = n_g_val
            alpha_val = float(Fraction(*step.node.attrs["coefficient"]))
            if i in static_gemm_add_scale:
                alpha_val *= static_gemm_add_scale[i]
            step_is_f64 = step.node.spec.dtype == "float64"
            g_cty = "double" if step_is_f64 else "float"
            g_cuda_ty = "CUDA_R_64F" if step_is_f64 else "CUDA_R_32F"
            g_alpha_lit = f"{alpha_val:.17e}" if step_is_f64 else f"{alpha_val:.9e}f"
            a_ptr = (
                ""
                if a_step in concat_gemm_elided
                else (
                    f"(reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[slice_gemm_elided[a_step][0]]}]) + {slice_gemm_elided[a_step][1]}LL)"
                    if a_step in slice_gemm_elided
                    else (
                        f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                        if a_step in dyn_slot_id
                        else f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
                    )
                )
            )
            b_ptr = (
                ""
                if b_step in concat_gemm_elided
                else (
                    f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                    if b_step in dyn_slot_id
                    else f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
                )
            )
            c_out_dyn_step = interleaved_c_alias.get(i, i)
            c_is_f16 = (not step_is_f64) and (c_out_dyn_step in fp16_dyn_steps)
            c_out_step = static_gemm_add_target.get(i, i)
            is_beta1_gemm = (i in gemm_beta1_alias) or (i in static_gemm_add_beta1)
            if i in dyn_slot_id:
                c_ptr = (
                    f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                    if c_is_f16
                    else f"reinterpret_cast<{g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                )
                gemm_w_sl: tuple[typing.Any, ...] = (dyn_slot_id[i],)
            else:
                c_ptr = f"reinterpret_cast<{g_cty}*>(ctx->static_arena + {static_offsets[c_out_step]}ULL)"
                gemm_w_sl = (_static_key(c_out_step),)
            c_cuda_ty = lowp_cuda_ty if c_is_f16 else g_cuda_ty
            beta_val = (
                ("1.0" if is_beta1_gemm else "0.0")
                if step_is_f64
                else ("1.0f" if is_beta1_gemm else "0.0f")
            )
            compute_t = (
                "CUBLAS_COMPUTE_64F"
                if step_is_f64
                else (
                    "CUBLAS_COMPUTE_32F_FAST_TF32"
                    if gemm_precision == "tf32"
                    else "CUBLAS_COMPUTE_32F"
                )
            )
            use_lowp_step = use_lowp_gemm and not step_is_f64
            gemm_dyn_reads: list[int] = []
            for ch_gr in (a_step, b_step):
                if ch_gr in concat_gemm_elided:
                    for sub_gr, _, _ in concat_gemm_elided[ch_gr]:
                        if sub_gr in dyn_slot_id:
                            gemm_dyn_reads.append(dyn_slot_id[sub_gr])
                elif ch_gr in slice_gemm_elided:
                    sub_sl_gr = slice_gemm_elided[ch_gr][0]
                    if sub_sl_gr in dyn_slot_id:
                        gemm_dyn_reads.append(dyn_slot_id[sub_sl_gr])
                elif ch_gr in dyn_slot_id:
                    gemm_dyn_reads.append(dyn_slot_id[ch_gr])
            gemm_r_sl = tuple(
                {
                    *gemm_dyn_reads,
                    *_static_read_keys(step.inputs),
                    *([dyn_slot_id[i]] if i in gemm_beta1_alias else []),
                    *(
                        [_static_key(c_out_step)]
                        if i in static_gemm_add_read_target
                        else []
                    ),
                }
            )
            gemm_uses_cublas = True
            gemm_reads_scratch = False
            gemm_writes_scratch = False
            gemm_scratch_producer_op: int | None = None
            gemm_scratch_cache_action: tuple[str, int | None] = ("keep", None)
            if b_dim.is_static and b_dim.factor == 1 and not k_dim.is_static:
                # Case 1b: Unbatched dynamic-K GEMM (training weight gradients A^T @ B).
                assert k_dim.sym is not None
                m_g_val = int(m_dim.factor)
                k_host_expr = (
                    f"ctx->sym_extents[{sym_ids[k_dim.sym]}]"
                    if k_dim.factor == 1
                    else f"({k_dim.factor}LL * ctx->sym_extents[{sym_ids[k_dim.sym]}])"
                )
                lda_dynk = f"{m_g_val}" if trans_a else "K_g"
                ldb_dynk = "K_g" if trans_b else f"{n_g_val}"
                if a_step in concat_gemm_elided or b_step in concat_gemm_elided:
                    # Algebraic concat-GEMM split for Case 1b:
                    #   concat(A_0, ...)^T @ B -> row slices of C (ldc = N)
                    #   A^T @ concat(B_0, ...) -> col slices of C (ldc = N)
                    beta_is_one = is_beta1_gemm
                    can_batch_zero_1b = (
                        (not beta_is_one)
                        and (i not in dyn_slot_id)
                        and (c_out_step in disjoint_static_zero_steps)
                        and (not step_is_f64)
                    )
                    if can_batch_zero_1b:
                        batched_static_zero_ranges[static_offsets[c_out_step]] = (
                            m_g_val * n_g_val * 4
                        )
                    split_calls: list[str] = []
                    any_cublas_sub = False
                    if a_step in concat_gemm_elided:
                        sub_specs_1b = [
                            (sub_a, b_step, m_w, n_g_val, m_off * n_g_val)
                            for sub_a, m_off, m_w in concat_gemm_elided[a_step]
                        ]
                    else:
                        sub_specs_1b = [
                            (a_step, sub_b, m_g_val, n_w, n_off)
                            for sub_b, n_off, n_w in concat_gemm_elided[b_step]
                        ]
                    zero_full_c = (
                        ""
                        if (beta_is_one or can_batch_zero_1b)
                        else f"      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                    )
                    # Fuse 2-slice A^T @ concat(B0, B1) into a single dynamic-K
                    # launch that reads the shared A matrix once per tile.
                    fused_b2_done = False
                    if (
                        b_step in concat_gemm_elided
                        and a_step not in concat_gemm_elided
                        and len(sub_specs_1b) == 2
                        and m_g_val <= 64
                        and n_g_val <= 64
                        and m_g_val >= 16
                        and n_g_val >= 16
                    ):
                        (_, sb0, _, sn0, off0), (_, sb1, _, sn1, off1) = sub_specs_1b
                        if (
                            off0 == 0
                            and off1 == sn0
                            and sn0 + sn1 == n_g_val
                            and sn0 >= 8
                            and sn1 >= 8
                            and (sn0 % 8 == 0)
                            and (sn1 % 8 == 0)
                            and ((sb0 in fp16_dyn_steps) == (sb1 in fp16_dyn_steps))
                        ):
                            sa_lp2 = a_step in fp16_dyn_steps
                            sb_lp2 = sb0 in fp16_dyn_steps
                            sa_ty2 = lowp_ty if sa_lp2 else "float"
                            sb_ty2 = lowp_ty if sb_lp2 else "float"
                            sa_p2 = (
                                f"reinterpret_cast<const {sa_ty2}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                                if a_step in dyn_slot_id
                                else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
                            )
                            sb0_p2 = (
                                f"reinterpret_cast<const {sb_ty2}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sb0]}])"
                                if sb0 in dyn_slot_id
                                else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sb0]}ULL)"
                            )
                            sb1_p2 = (
                                f"reinterpret_cast<const {sb_ty2}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sb1]}])"
                                if sb1 in dyn_slot_id
                                else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sb1]}ULL)"
                            )
                            sk_mult_2 = 1 if (m_g_val * n_g_val <= 1024) else 2
                            if i in dynk_concat_b2_a_prologue:
                                pro_cb2 = dynk_concat_b2_a_prologue[i]
                                a_sl_el2 = dyn_slot_id[a_step]
                                gemm_dyn_reads = [
                                    *[sl for sl in gemm_dyn_reads if sl != a_sl_el2],
                                    *pro_cb2["ext_slots"],
                                ]
                                gemm_r_sl = tuple(
                                    {
                                        *(sl for sl in gemm_r_sl if sl != a_sl_el2),
                                        *pro_cb2["ext_slots"],
                                        *pro_cb2["static_read_keys"],
                                    }
                                )
                                bm_2 = (
                                    16
                                    if m_g_val <= 16
                                    else (32 if m_g_val <= 32 else 64)
                                )
                                bn_2 = 32 if n_g_val <= 32 else 64
                                if use_lowp_gemm:
                                    uses_dynk_gemm_tn_wmma = True
                                else:
                                    uses_dynk_gemm_tn_64 = True
                                pro_kname2 = f"{prefix}dynk_gemm_tn_b2_pro_{i}"
                                kernel_defs.append(
                                    _emit_dynk_prologue_kernel(
                                        pro_kname2,
                                        pro_cb2,
                                        is_b2=True,
                                        pro_side="A",
                                        m_val=m_g_val,
                                        n0_val=sn0,
                                        n1_val=sn1,
                                        bm=bm_2,
                                        bn=bn_2,
                                        other_ty=sb_ty2,
                                        use_wmma=use_lowp_gemm,
                                        ldc0=n_g_val,
                                        ldc1=n_g_val,
                                    )
                                )
                                pro_sl_args2 = "".join(
                                    f", ctx->dyn_offsets[{sl}]"
                                    for sl in pro_cb2["ext_slots"]
                                )
                                pro_sym_args2 = "".join(
                                    f", ctx->sym_extents[{k}]"
                                    for k in range(len(sym_order))
                                )
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_2} * ctx->sm_count)); int split_k = static_cast<int>((K_g64 + 127LL) / 128LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                                    f"        dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));\n"
                                    f"        {pro_kname2}<<<grid_dk, 256, 0, stream>>>(\n"
                                    f"            K_g64, {alpha_val:.9e}f, {alpha_val:.9e}f, {sb0_p2}, {sb1_p2}, {c_ptr}, (({c_ptr}) + {sn0}LL), split_k, ctx->static_arena, ctx->dynamic_arena{pro_sl_args2}{pro_sym_args2}); }}"
                                )
                                fused_b2_done = True
                            elif use_lowp_gemm:
                                uses_dynk_gemm_tn_wmma = True
                                uses_dynk_gemm_tn_wmma_b2 = True
                                bm_2 = (
                                    16
                                    if m_g_val <= 16
                                    else (32 if m_g_val <= 32 else 64)
                                )
                                bn_2 = 32 if n_g_val <= 32 else 64
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_2} * ctx->sm_count)); int split_k = static_cast<int>((K_g64 + 127LL) / 128LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                                    f"        dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));\n"
                                    f"        {prefix}dynk_gemm_tn_wmma_b2<{lowp_ty}, {sa_ty2}, {sb_ty2}, {bm_2}, {bn_2}><<<grid_dk, 256, 0, stream>>>(\n"
                                    f"            {m_g_val}, {sn0}, {sn1}, K_g64, {alpha_val:.9e}f, {alpha_val:.9e}f, {sa_p2}, {sb0_p2}, {sb1_p2}, {c_ptr}, {n_g_val}, (({c_ptr}) + {sn0}LL), {n_g_val}, split_k, 0, 0); }}"
                                )
                                fused_b2_done = True
                            else:
                                uses_dynk_gemm_tn_64 = True
                                uses_dynk_gemm_tn_64_b2 = True
                                bm_2 = (
                                    16
                                    if m_g_val <= 16
                                    else (32 if m_g_val <= 32 else 64)
                                )
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_2} * ctx->sm_count)); int split_k = static_cast<int>((K_g64 + 127LL) / 128LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                                    f"        dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));\n"
                                    f"        {prefix}dynk_gemm_tn_64x64_b2<{sa_ty2}, {sb_ty2}, {bm_2}><<<grid_dk, 256, 0, stream>>>(\n"
                                    f"            {m_g_val}, {sn0}, {sn1}, K_g64, {alpha_val:.9e}f, {alpha_val:.9e}f, {sa_p2}, {sb0_p2}, {sb1_p2}, {c_ptr}, {n_g_val}, (({c_ptr}) + {sn0}LL), {n_g_val}, split_k, 0, 0); }}"
                                )
                                fused_b2_done = True
                    for sub_a_s, sub_b_s, sm_v, sn_v, c_off_el in (
                        [] if fused_b2_done else sub_specs_1b
                    ):
                        sa_lowp = sub_a_s in fp16_dyn_steps
                        sb_lowp = sub_b_s in fp16_dyn_steps
                        sa_ty = lowp_ty if sa_lowp else "float"
                        sb_ty = lowp_ty if sb_lowp else "float"
                        sa_p = (
                            f"reinterpret_cast<const {sa_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a_s]}])"
                            if sub_a_s in dyn_slot_id
                            else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sub_a_s]}ULL)"
                        )
                        sb_p = (
                            f"reinterpret_cast<const {sb_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_b_s]}])"
                            if sub_b_s in dyn_slot_id
                            else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sub_b_s]}ULL)"
                        )
                        sc_p = f"(({c_ptr}) + {c_off_el}LL)"
                        if sm_v <= 128 and sn_v <= 128 and (sm_v * sn_v) <= 8192:
                            use_wmma_s = use_lowp_gemm and (
                                (sm_v >= 16 and sn_v >= 16)
                                or (sa_lowp and sb_lowp and sm_v >= 8 and sn_v >= 16)
                                or (sa_lowp and sb_lowp and sn_v >= 8 and sm_v >= 16)
                            )
                            use_nr_s = (not use_wmma_s) and (
                                (sm_v <= 32 and sn_v <= 16)
                                or (sn_v <= 32 and sm_v <= 16)
                                or (sm_v <= 64 and (sm_v % 4 == 0) and sn_v <= 8)
                                or (sn_v <= 64 and (sn_v % 4 == 0) and sm_v <= 8)
                            )
                            if use_nr_s:
                                uses_dynk_gemm_tn_narrow = True
                                sw_nr = (sm_v < sn_v) and (
                                    sn_v > 16 or (sn_v > 8 and sm_v <= 8)
                                )
                                nm_s, nn_s = (sn_v, sm_v) if sw_nr else (sm_v, sn_v)
                                na_s, nb_s = (sb_p, sa_p) if sw_nr else (sa_p, sb_p)
                                nta_s, ntb_s = (
                                    (sb_ty, sa_ty) if sw_nr else (sa_ty, sb_ty)
                                )
                                ntr_s = 1 if sw_nr else 0
                                max_m_s = (
                                    4
                                    if nm_s <= 4
                                    else (
                                        8
                                        if nm_s <= 8
                                        else (
                                            16
                                            if nm_s <= 16
                                            else (32 if nm_s <= 32 else 64)
                                        )
                                    )
                                )
                                max_n_s = 4 if nn_s <= 4 else (8 if nn_s <= 8 else 16)
                                sk_mult_s = 1 if (sm_v * sn_v <= 1024) else 2
                                k_cta_s = 1024 if (sm_v * sn_v <= 64) else 256
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count)); int split_k = static_cast<int>((K_g64 + {k_cta_s - 1}LL) / {k_cta_s}LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                                    f"        {prefix}dynk_gemm_tn_narrow<{nta_s}, {ntb_s}, {max_m_s}, {max_n_s}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(\n"
                                    f"            {nm_s}, {nn_s}, K_g64, {alpha_val:.9e}f, {na_s}, {nb_s}, {sc_p}, {n_g_val}, split_k, 0, {ntr_s}); }}"
                                )
                            elif use_wmma_s:
                                uses_dynk_gemm_tn_wmma = True
                                bm_s = 16 if sm_v <= 16 else (32 if sm_v <= 32 else 64)
                                bn_s = 16 if sn_v <= 16 else (32 if sn_v <= 32 else 64)
                                gx_s = (sn_v + bn_s - 1) // bn_s
                                gy_s = (sm_v + bm_s - 1) // bm_s
                                gxy_s = max(1, gx_s * gy_s)
                                # Small output tiles (<= 1024 floats = 4 KB) contend on L2
                                # atomicAdd at 2*sm_count CTAs; cap split-K to 1*sm_count.
                                sk_mult_s = 1 if (sm_v * sn_v <= 1024) else 2
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count) / {gxy_s}); int split_k = static_cast<int>((K_g64 + 127LL) / 128LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                                    f"        dim3 grid_dk({gx_s}u, {gy_s}u, static_cast<unsigned int>(split_k));\n"
                                    f"        {prefix}dynk_gemm_tn_wmma<{lowp_ty}, {sa_ty}, {sb_ty}, {bm_s}, {bn_s}><<<grid_dk, 256, 0, stream>>>(\n"
                                    f"            {sm_v}, {sn_v}, K_g64, {alpha_val:.9e}f, {sa_p}, {sb_p}, {sc_p}, {n_g_val}, split_k, 0); }}"
                                )
                            else:
                                bm_s = 16 if sm_v <= 16 else (32 if sm_v <= 32 else 64)
                                gx_s = (sn_v + 63) // 64
                                gy_s = (sm_v + bm_s - 1) // bm_s
                                gxy_s = max(1, gx_s * gy_s)
                                uses_dynk_gemm_tn_64 = True
                                sk_mult_s = 1 if (sm_v * sn_v <= 1024) else 2
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count) / {gxy_s}); int split_k = static_cast<int>((K_g64 + 127LL) / 128LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                                    f"        dim3 grid_dk({gx_s}u, {gy_s}u, static_cast<unsigned int>(split_k));\n"
                                    f"        {prefix}dynk_gemm_tn_64x64<{sa_ty}, {sb_ty}, {bm_s}><<<grid_dk, 256, 0, stream>>>(\n"
                                    f"            {sm_v}, {sn_v}, K_g64, {alpha_val:.9e}f, {sa_p}, {sb_p}, {sc_p}, {n_g_val}, split_k, 0); }}"
                                )
                        else:
                            any_cublas_sub = True
                            if (
                                use_lowp_step
                                and sub_a_s in dyn_slot_id
                                and sub_b_s in dyn_slot_id
                            ):
                                st_lines: list[str] = [
                                    "      { const int K_g = static_cast<int>(K_g64); const float alpha = "
                                    + f"{alpha_val:.9e}f, beta = {beta_val};"
                                ]
                                if sa_lowp:
                                    st_lines.append(
                                        f"        const {lowp_ty}* a16 = {sa_p};"
                                    )
                                else:
                                    st_lines.append(
                                        f"        const int64_t total_a = K_g64 * {sm_v}LL;"
                                    )
                                    st_lines.append(
                                        f"        {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                    )
                                    st_lines.append(
                                        f"        {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({sa_p}, a16, total_a);"
                                    )
                                if sb_lowp:
                                    st_lines.append(
                                        f"        const {lowp_ty}* b16 = {sb_p};"
                                    )
                                else:
                                    st_lines.append(
                                        f"        const int64_t total_b = K_g64 * {sn_v}LL;"
                                    )
                                    if sa_lowp:
                                        st_lines.append(
                                            f"        {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                        )
                                    else:
                                        st_lines.append(
                                            "        const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                                        )
                                        st_lines.append(
                                            f"        {lowp_ty}* b16 = a16 + a16_al;"
                                        )
                                    st_lines.append(
                                        f"        {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({sb_p}, b16, total_b);"
                                    )
                                if not (sa_lowp and sb_lowp):
                                    gemm_writes_scratch = True
                                    gemm_scratch_cache_action = ("clear", None)
                                st_lines.append(
                                    f"        cublasGemmEx(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T, {sn_v}, {sm_v}, K_g,\n"
                                    f"                     &alpha, b16, {lowp_cuda_ty}, {sn_v}, a16, {lowp_cuda_ty}, {sm_v},\n"
                                    f"                     &beta, {sc_p}, CUDA_R_32F, {n_g_val},\n"
                                    f"                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP); }}"
                                )
                                split_calls.append("\n".join(st_lines))
                            else:
                                split_calls.append(
                                    f"      {{ const int K_g = static_cast<int>(K_g64); const float alpha = {alpha_val:.9e}f, beta = {beta_val};\n"
                                    f"        cublasGemmEx(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T, {sn_v}, {sm_v}, K_g,\n"
                                    f"                     &alpha, {sb_p}, CUDA_R_32F, {sn_v}, {sa_p}, CUDA_R_32F, {sm_v},\n"
                                    f"                     &beta, {sc_p}, CUDA_R_32F, {n_g_val},\n"
                                    f"                     {compute_t}, CUBLAS_GEMM_DEFAULT); }}"
                                )
                    gemm_uses_cublas = any_cublas_sub
                    gemm_stmt = (
                        "  {\n"
                        f"    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});\n"
                        f"{zero_full_c}"
                        "    if (K_g64 > 0) {\n"
                        + "\n".join(split_calls)
                        + "\n    }\n  }"
                    )
                else:
                    use_splitk_tn = (
                        not step_is_f64
                        and trans_a
                        and not trans_b
                        and i not in fp16_dyn_steps
                        and m_g_val <= 128
                        and n_g_val <= 128
                        and (m_g_val * n_g_val) <= 8192
                    )
                    a_is_lowp_dk = (not step_is_f64) and (a_step in fp16_dyn_steps)
                    b_is_lowp_dk = (not step_is_f64) and (b_step in fp16_dyn_steps)
                    ta_dk = lowp_ty if a_is_lowp_dk else "float"
                    tb_dk = lowp_ty if b_is_lowp_dk else "float"
                    a_ptr_dk = (
                        f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                        if a_is_lowp_dk
                        else a_ptr
                    )
                    b_ptr_dk = (
                        f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                        if b_is_lowp_dk
                        else b_ptr
                    )
                    if i in shared_a_b2_partner:
                        # Pass 3B: Emit fused shared-A dual-output dynamic-K GEMM for (i, g1).
                        g1_b2 = shared_a_b2_partner[i]
                        _, b1_s_b2, _, n1_b2, _, c1_out_s, _, _ = _sb2_meta[g1_b2]
                        alpha1_b2 = float(
                            Fraction(*plan.steps[g1_b2].node.attrs["coefficient"])
                        )
                        if g1_b2 in static_gemm_add_scale:
                            alpha1_b2 *= static_gemm_add_scale[g1_b2]
                        c1_ptr_b2 = f"reinterpret_cast<float*>(ctx->static_arena + {static_offsets[c1_out_s]}ULL)"
                        b1_ptr_b2 = (
                            f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b1_s_b2]}])"
                            if b_is_lowp_dk
                            else f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b1_s_b2]}])"
                        )
                        gemm_dyn_reads.append(dyn_slot_id[b1_s_b2])
                        gemm_r_sl = tuple(
                            {
                                *gemm_r_sl,
                                dyn_slot_id[b1_s_b2],
                                *(
                                    [_static_key(c1_out_s)]
                                    if g1_b2 in static_gemm_add_read_target
                                    else []
                                ),
                            }
                        )
                        gemm_w_sl = tuple({*gemm_w_sl, _static_key(c1_out_s)})
                        gemm_uses_cublas = False
                        beta0_one = is_beta1_gemm
                        can_bz0 = (not beta0_one) and (
                            c_out_step in disjoint_static_zero_steps
                        )
                        if can_bz0:
                            batched_static_zero_ranges[static_offsets[c_out_step]] = (
                                m_g_val * n_g_val * 4
                            )
                        z0_pre = (
                            ""
                            if (beta0_one or can_bz0)
                            else f"      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                        )
                        n_tot_b2 = n_g_val + n1_b2
                        sk_mult_p = 1 if (m_g_val * n_tot_b2 <= 1024) else 2
                        is_narrow_pair = bool(_sb2_meta[i][7])
                        if is_narrow_pair:
                            uses_dynk_gemm_tn_narrow_b2 = True
                            max_m_nb2 = (
                                4
                                if m_g_val <= 4
                                else (
                                    8 if m_g_val <= 8 else (16 if m_g_val <= 16 else 32)
                                )
                            )
                            max_n0_nb2 = 4 if n_g_val <= 4 else 8
                            max_n1_nb2 = 4 if n1_b2 <= 4 else 8
                            k_cta_nb2 = 1024 if (m_g_val * n_tot_b2 <= 64) else 256
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + {k_cta_nb2 - 1}LL) / {k_cta_nb2}LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      {prefix}dynk_gemm_tn_narrow_b2<{ta_dk}, {tb_dk}, {max_m_nb2}, {max_n0_nb2}, {max_n1_nb2}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, {n1_b2}, K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {n_g_val}, {c1_ptr_b2}, {n1_b2}, split_k);
    }}
  }}"""
                        elif i in dynk_b2_a_prologue:
                            pro_b2 = dynk_b2_a_prologue[i]
                            a_sl_el = dyn_slot_id[a_step]
                            gemm_dyn_reads = [
                                *[sl for sl in gemm_dyn_reads if sl != a_sl_el],
                                *pro_b2["ext_slots"],
                            ]
                            gemm_r_sl = tuple(
                                {
                                    *(sl for sl in gemm_r_sl if sl != a_sl_el),
                                    *pro_b2["ext_slots"],
                                    *pro_b2["static_read_keys"],
                                }
                            )
                            bm_p = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            bn_p = (
                                32
                                if n_tot_b2 <= 32
                                else (64 if n_tot_b2 <= 64 else 128)
                            )
                            if use_lowp_gemm:
                                uses_dynk_gemm_tn_wmma = True
                            else:
                                uses_dynk_gemm_tn_64 = True
                            pro_kname = f"{prefix}dynk_gemm_tn_b2_pro_{i}"
                            kernel_defs.append(
                                _emit_dynk_prologue_kernel(
                                    pro_kname,
                                    pro_b2,
                                    is_b2=True,
                                    pro_side="A",
                                    m_val=m_g_val,
                                    n0_val=n_g_val,
                                    n1_val=n1_b2,
                                    bm=bm_p,
                                    bn=bn_p,
                                    other_ty=tb_dk,
                                    use_wmma=use_lowp_gemm,
                                )
                            )
                            pro_sl_args = "".join(
                                f", ctx->dyn_offsets[{sl}]"
                                for sl in pro_b2["ext_slots"]
                            )
                            pro_sym_args = "".join(
                                f", ctx->sym_extents[{k}]"
                                for k in range(len(sym_order))
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));
      {pro_kname}<<<grid_dk, 256, 0, stream>>>(
          K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {c1_ptr_b2}, split_k, ctx->static_arena, ctx->dynamic_arena{pro_sl_args}{pro_sym_args});
    }}
  }}"""
                        elif use_lowp_gemm:
                            uses_dynk_gemm_tn_wmma = True
                            uses_dynk_gemm_tn_wmma_b2 = True
                            bm_p = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            bn_p = (
                                32
                                if n_tot_b2 <= 32
                                else (64 if n_tot_b2 <= 64 else 128)
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_wmma_b2<{lowp_ty}, {ta_dk}, {tb_dk}, {bm_p}, {bn_p}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, {n1_b2}, K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {n_g_val}, {c1_ptr_b2}, {n1_b2}, split_k, 0, 0);
    }}
  }}"""
                        else:
                            uses_dynk_gemm_tn_64 = True
                            uses_dynk_gemm_tn_64_b2 = True
                            bm_p = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            gx_p = (n_tot_b2 + 63) // 64
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count) / {gx_p});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_p}u, 1u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_64x64_b2<{ta_dk}, {tb_dk}, {bm_p}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, {n1_b2}, K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {n_g_val}, {c1_ptr_b2}, {n1_b2}, split_k, 0, 0);
    }}
  }}"""
                    elif use_splitk_tn:
                        # High-occupancy split-K dynamic-K GEMM for small/medium output
                        # matrices (M, N <= 128): saturates all GPU SMs instead of cuBLAS's
                        # low-CTA large-K path and reads BF16/FP16 activations directly
                        # while accumulating into FP32.
                        gemm_uses_cublas = False
                        beta_is_one = is_beta1_gemm
                        can_batch_zero_dk = (
                            (not beta_is_one)
                            and (i not in dyn_slot_id)
                            and (c_out_step in disjoint_static_zero_steps)
                        )
                        if can_batch_zero_dk:
                            batched_static_zero_ranges[static_offsets[c_out_step]] = (
                                m_g_val * n_g_val * 4
                            )
                        zero_on_empty = (
                            ""
                            if (beta_is_one or can_batch_zero_dk)
                            else f"      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                        )
                        zero_before_split = (
                            ""
                            if (beta_is_one or can_batch_zero_dk)
                            else f"      if (split_k > 1) cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                        )
                        wd_expr = "0" if beta_is_one else "(split_k == 1 ? 1 : 0)"
                        use_wmma_dk = use_lowp_gemm and (
                            (m_g_val >= 16 and n_g_val >= 16)
                            or (
                                a_is_lowp_dk
                                and b_is_lowp_dk
                                and m_g_val >= 8
                                and n_g_val >= 16
                            )
                            or (
                                a_is_lowp_dk
                                and b_is_lowp_dk
                                and n_g_val >= 8
                                and m_g_val >= 16
                            )
                        )
                        use_narrow_dk = (not use_wmma_dk) and (
                            (m_g_val <= 32 and n_g_val <= 16)
                            or (n_g_val <= 32 and m_g_val <= 16)
                            or (m_g_val <= 64 and (m_g_val % 4 == 0) and n_g_val <= 8)
                            or (n_g_val <= 64 and (n_g_val % 4 == 0) and m_g_val <= 8)
                        )
                        if i in dynk_single_prologue:
                            pro_side, pro_s = dynk_single_prologue[i]
                            el_step = a_step if pro_side == "A" else b_step
                            el_sl = dyn_slot_id[el_step]
                            gemm_dyn_reads = [
                                *[sl for sl in gemm_dyn_reads if sl != el_sl],
                                *pro_s["ext_slots"],
                            ]
                            gemm_r_sl = tuple(
                                {
                                    *(sl for sl in gemm_r_sl if sl != el_sl),
                                    *pro_s["ext_slots"],
                                    *pro_s["static_read_keys"],
                                }
                            )
                            bm_tk = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            bn_tk = (
                                16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                            )
                            if use_wmma_dk:
                                uses_dynk_gemm_tn_wmma = True
                            else:
                                uses_dynk_gemm_tn_64 = True
                            pro_kname = f"{prefix}dynk_gemm_tn_pro_{i}"
                            other_ptr_dk = a_ptr_dk if pro_side == "B" else b_ptr_dk
                            other_ty_dk = ta_dk if pro_side == "B" else tb_dk
                            kernel_defs.append(
                                _emit_dynk_prologue_kernel(
                                    pro_kname,
                                    pro_s,
                                    is_b2=False,
                                    pro_side=pro_side,
                                    m_val=m_g_val,
                                    n0_val=n_g_val,
                                    n1_val=0,
                                    bm=bm_tk,
                                    bn=bn_tk,
                                    other_ty=other_ty_dk,
                                    use_wmma=use_wmma_dk,
                                )
                            )
                            pro_sl_args = "".join(
                                f", ctx->dyn_offsets[{sl}]" for sl in pro_s["ext_slots"]
                            )
                            pro_sym_args = "".join(
                                f", ctx->sym_extents[{k}]"
                                for k in range(len(sym_order))
                            )
                            sk_mult_tk = 1 if (m_g_val * n_g_val <= 1024) else 2
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));
      {pro_kname}<<<grid_dk, 256, 0, stream>>>(
          K_g64, {alpha_val:.9e}f, {other_ptr_dk}, {c_ptr}, split_k, {wd_expr},
          ctx->static_arena, ctx->dynamic_arena{pro_sl_args}{pro_sym_args});
    }} else {{
{zero_on_empty}    }}
  }}"""
                        elif use_narrow_dk:
                            uses_dynk_gemm_tn_narrow = True
                            swap_nr = (m_g_val < n_g_val) and (
                                n_g_val > 16 or (n_g_val > 8 and m_g_val <= 8)
                            )
                            nr_m, nr_n = (
                                (n_g_val, m_g_val) if swap_nr else (m_g_val, n_g_val)
                            )
                            nr_a, nr_b = (
                                (b_ptr_dk, a_ptr_dk)
                                if swap_nr
                                else (a_ptr_dk, b_ptr_dk)
                            )
                            nr_ta, nr_tb = (tb_dk, ta_dk) if swap_nr else (ta_dk, tb_dk)
                            nr_tr = 1 if swap_nr else 0
                            max_m_nr = (
                                4
                                if nr_m <= 4
                                else (
                                    8
                                    if nr_m <= 8
                                    else (
                                        16 if nr_m <= 16 else (32 if nr_m <= 32 else 64)
                                    )
                                )
                            )
                            max_n_nr = 4 if nr_n <= 4 else (8 if nr_n <= 8 else 16)
                            sk_mult_nr = 1 if (m_g_val * n_g_val <= 1024) else 2
                            k_cta_nr = 1024 if (m_g_val * n_g_val <= 64) else 256
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_nr} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + {k_cta_nr - 1}LL) / {k_cta_nr}LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      {prefix}dynk_gemm_tn_narrow<{nr_ta}, {nr_tb}, {max_m_nr}, {max_n_nr}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(
          {nr_m}, {nr_n}, K_g64, {alpha_val:.9e}f, {nr_a}, {nr_b}, {c_ptr},
          {n_g_val}, split_k, {wd_expr}, {nr_tr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                        elif use_wmma_dk:
                            uses_dynk_gemm_tn_wmma = True
                            bm_tk = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            bn_tk = (
                                16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                            )
                            gx_tk = (n_g_val + bn_tk - 1) // bn_tk
                            gy_tk = (m_g_val + bm_tk - 1) // bm_tk
                            gxy_tk = max(1, gx_tk * gy_tk)
                            sk_mult_tk = 1 if (m_g_val * n_g_val <= 1024) else 2
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_wmma<{lowp_ty}, {ta_dk}, {tb_dk}, {bm_tk}, {bn_tk}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                        else:
                            bm_tk = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            gx_tk = (n_g_val + 63) // 64
                            gy_tk = (m_g_val + bm_tk - 1) // bm_tk
                            gxy_tk = max(1, gx_tk * gy_tk)
                            uses_dynk_gemm_tn_64 = True
                            sk_mult_tk = 1 if (m_g_val * n_g_val <= 1024) else 2
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_64x64<{ta_dk}, {tb_dk}, {bm_tk}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                    elif (
                        use_lowp_step
                        and a_step in dyn_slot_id
                        and b_step in dyn_slot_id
                    ):
                        dk_setup_1b: list[str] = []
                        if a_is_lowp_dk:
                            dk_setup_1b.append(
                                f"      const {lowp_ty}* a16 = {a_ptr_dk};"
                            )
                        else:
                            dk_setup_1b.append(
                                f"      const int64_t total_a = static_cast<int64_t>(K_g) * {m_g_val}LL;"
                            )
                            dk_setup_1b.append(
                                f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                            )
                            dk_setup_1b.append(
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                            )
                        if b_is_lowp_dk:
                            dk_setup_1b.append(
                                f"      const {lowp_ty}* b16 = {b_ptr_dk};"
                            )
                        else:
                            dk_setup_1b.append(
                                f"      const int64_t total_b = static_cast<int64_t>(K_g) * {n_g_val}LL;"
                            )
                            if a_is_lowp_dk:
                                dk_setup_1b.append(
                                    f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                )
                            else:
                                dk_setup_1b.append(
                                    "      const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                                )
                                dk_setup_1b.append(
                                    f"      {lowp_ty}* b16 = a16 + a16_al;"
                                )
                            dk_setup_1b.append(
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                            )
                        if not (a_is_lowp_dk and b_is_lowp_dk):
                            gemm_writes_scratch = True
                            gemm_scratch_cache_action = ("clear", None)
                        dk_setup_1b_str = "\n".join(dk_setup_1b) + "\n"
                        empty_zero_1b = (
                            ""
                            if is_beta1_gemm
                            else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                        )
                        gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{dk_setup_1b_str}      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
                   &alpha, b16, {lowp_cuda_ty}, {ldb_dynk}, a16, {lowp_cuda_ty}, {lda_dynk},
                   &beta, {c_ptr}, CUDA_R_32F, {ldc_cm},
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
{empty_zero_1b}    }}
  }}"""
                    else:
                        empty_zero_1b_g = (
                            ""
                            if is_beta1_gemm
                            else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof({g_cty}), stream);\n"
                        )
                        gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
                   &alpha, {b_ptr}, {g_cuda_ty}, {ldb_dynk}, {a_ptr}, {g_cuda_ty}, {lda_dynk},
                   &beta, {c_ptr}, {g_cuda_ty}, {ldc_cm},
                   {compute_t}, CUBLAS_GEMM_DEFAULT);
{empty_zero_1b_g}    }}
  }}"""
            elif b_dim.is_static and b_dim.factor > 1 and not k_dim.is_static:
                # Case 2b: Static batch B > 1, dynamic-K strided batched GEMM.
                assert k_dim.sym is not None
                b_cnt = int(b_dim.factor)
                m_g_val = int(m_dim.factor)
                k_host_expr = (
                    f"ctx->sym_extents[{sym_ids[k_dim.sym]}]"
                    if k_dim.factor == 1
                    else f"({k_dim.factor}LL * ctx->sym_extents[{sym_ids[k_dim.sym]}])"
                )
                lda_dynk = (
                    f"{b_cnt * m_g_val}"
                    if a_is_interleaved
                    else (f"{m_g_val}" if trans_a else "K_g")
                )
                ldb_dynk = (
                    f"{b_cnt * n_g_val}"
                    if b_is_interleaved
                    else ("K_g" if trans_b else f"{n_g_val}")
                )
                stride_a_2b = (
                    f"{m_g_val}LL"
                    if a_is_interleaved
                    else f"static_cast<long long>(K_g) * {m_g_val}LL"
                )
                stride_b_2b = (
                    f"{n_g_val}LL"
                    if b_is_interleaved
                    else f"static_cast<long long>(K_g) * {n_g_val}LL"
                )
                use_splitk_batched_tn = (
                    not step_is_f64
                    and not a_is_interleaved
                    and not b_is_interleaved
                    and trans_a
                    and not trans_b
                    and i not in fp16_dyn_steps
                    and m_g_val <= 128
                    and n_g_val <= 128
                    and (m_g_val * n_g_val) <= 8192
                    and b_cnt * ((m_g_val + 63) // 64) * ((n_g_val + 63) // 64) <= 64
                )
                a_is_lowp_dkb = (not step_is_f64) and (a_step in fp16_dyn_steps)
                b_is_lowp_dkb = (not step_is_f64) and (b_step in fp16_dyn_steps)
                ta_dkb = lowp_ty if a_is_lowp_dkb else "float"
                tb_dkb = lowp_ty if b_is_lowp_dkb else "float"
                a_ptr_dkb = (
                    f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                    if a_is_lowp_dkb
                    else a_ptr
                )
                b_ptr_dkb = (
                    f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                    if b_is_lowp_dkb
                    else b_ptr
                )
                if use_splitk_batched_tn:
                    # Low-batch strided dynamic-K GEMM: cuBLAS launches only B CTAs
                    # (e.g. 4 or 9 CTAs on 170 SMs); split-K saturates the whole GPU
                    # and reads BF16/FP16 activations directly while accumulating FP32.
                    gemm_uses_cublas = False
                    beta_is_one = is_beta1_gemm
                    tot_c_b = b_cnt * m_g_val * n_g_val
                    zero_on_empty = (
                        ""
                        if beta_is_one
                        else f"      cudaMemsetAsync({c_ptr}, 0, {tot_c_b}ULL * sizeof(float), stream);\n"
                    )
                    zero_before_split = (
                        ""
                        if beta_is_one
                        else f"      if (split_k > 1) cudaMemsetAsync({c_ptr}, 0, {tot_c_b}ULL * sizeof(float), stream);\n"
                    )
                    wd_expr = "0" if beta_is_one else "(split_k == 1 ? 1 : 0)"
                    use_wmma_dkb = use_lowp_gemm and (
                        (m_g_val >= 16 and n_g_val >= 16)
                        or (
                            a_is_lowp_dkb
                            and b_is_lowp_dkb
                            and m_g_val >= 8
                            and n_g_val >= 16
                        )
                        or (
                            a_is_lowp_dkb
                            and b_is_lowp_dkb
                            and n_g_val >= 8
                            and m_g_val >= 16
                        )
                    )
                    use_narrow_dk = (not use_wmma_dkb) and (
                        (m_g_val <= 32 and n_g_val <= 16)
                        or (n_g_val <= 32 and m_g_val <= 16)
                        or (m_g_val <= 64 and (m_g_val % 4 == 0) and n_g_val <= 8)
                        or (n_g_val <= 64 and (n_g_val % 4 == 0) and m_g_val <= 8)
                    )
                    if use_narrow_dk:
                        uses_dynk_gemm_tn_narrow = True
                        swap_nr = (m_g_val < n_g_val) and (
                            n_g_val > 16 or (n_g_val > 8 and m_g_val <= 8)
                        )
                        nr_m, nr_n = (
                            (n_g_val, m_g_val) if swap_nr else (m_g_val, n_g_val)
                        )
                        nr_a, nr_b = (
                            (b_ptr_dkb, a_ptr_dkb)
                            if swap_nr
                            else (a_ptr_dkb, b_ptr_dkb)
                        )
                        nr_ta, nr_tb = (tb_dkb, ta_dkb) if swap_nr else (ta_dkb, tb_dkb)
                        nr_tr = 1 if swap_nr else 0
                        max_m_nrb = 32 if nr_m <= 32 else 64
                        max_n_nrb = 4 if nr_n <= 4 else (8 if nr_n <= 8 else 16)
                        gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, (2 * ctx->sm_count) / {b_cnt});
      int split_k = static_cast<int>((K_g64 + 255LL) / 256LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      {prefix}dynk_gemm_tn_narrow<{nr_ta}, {nr_tb}, {max_m_nrb}, {max_n_nrb}><<<static_cast<unsigned int>({b_cnt} * split_k), 256, 0, stream>>>(
          {nr_m}, {nr_n}, K_g64, {alpha_val:.9e}f, {nr_a}, {nr_b}, {c_ptr},
          {n_g_val}, split_k, {wd_expr}, {nr_tr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                    elif use_wmma_dkb:
                        uses_dynk_gemm_tn_wmma = True
                        bm_tkb = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                        bn_tkb = 16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                        gx_tk = (n_g_val + bn_tkb - 1) // bn_tkb
                        gy_tk = (m_g_val + bm_tkb - 1) // bm_tkb
                        gxy_tk = max(1, gx_tk * gy_tk * b_cnt)
                        gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, (2 * ctx->sm_count) / {gxy_tk});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>({b_cnt} * split_k));
      {prefix}dynk_gemm_tn_wmma<{lowp_ty}, {ta_dkb}, {tb_dkb}, {bm_tkb}, {bn_tkb}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dkb}, {b_ptr_dkb}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                    else:
                        bm_tkb = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                        gx_tk = (n_g_val + 63) // 64
                        gy_tk = (m_g_val + bm_tkb - 1) // bm_tkb
                        gxy_tk = max(1, gx_tk * gy_tk * b_cnt)
                        uses_dynk_gemm_tn_64 = True
                        gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, (2 * ctx->sm_count) / {gxy_tk});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>({b_cnt} * split_k));
      {prefix}dynk_gemm_tn_64x64<{ta_dkb}, {tb_dkb}, {bm_tkb}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dkb}, {b_ptr_dkb}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                elif use_lowp_step and a_step in dyn_slot_id and b_step in dyn_slot_id:
                    dk_setup_2b: list[str] = []
                    if a_is_lowp_dkb:
                        dk_setup_2b.append(f"      const {lowp_ty}* a16 = {a_ptr_dkb};")
                    else:
                        dk_setup_2b.append(
                            f"      const int64_t total_a = {b_cnt}LL * static_cast<int64_t>(K_g) * {m_g_val}LL;"
                        )
                        dk_setup_2b.append(
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                        dk_setup_2b.append(
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                        )
                    if b_is_lowp_dkb:
                        dk_setup_2b.append(f"      const {lowp_ty}* b16 = {b_ptr_dkb};")
                    else:
                        dk_setup_2b.append(
                            f"      const int64_t total_b = {b_cnt}LL * static_cast<int64_t>(K_g) * {n_g_val}LL;"
                        )
                        if a_is_lowp_dkb:
                            dk_setup_2b.append(
                                f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                            )
                        else:
                            dk_setup_2b.append(
                                "      const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                            )
                            dk_setup_2b.append(f"      {lowp_ty}* b16 = a16 + a16_al;")
                        dk_setup_2b.append(
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                        )
                    if not (a_is_lowp_dkb and b_is_lowp_dkb):
                        gemm_writes_scratch = True
                        gemm_scratch_cache_action = ("clear", None)
                    dk_setup_2b_str = "\n".join(dk_setup_2b) + "\n"
                    empty_zero_2b = (
                        ""
                        if is_beta1_gemm
                        else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {b_cnt * m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                    )
                    gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{dk_setup_2b_str}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_dynk}, {stride_b_2b},
          a16, {lowp_cuda_ty}, {lda_dynk}, {stride_a_2b},
          &beta,
          {c_ptr}, CUDA_R_32F, {ldc_cm}, {m_g_val * n_g_val}LL,
          {b_cnt}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
{empty_zero_2b}    }}
  }}"""
                else:
                    empty_zero_2b_g = (
                        ""
                        if is_beta1_gemm
                        else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {b_cnt * m_g_val * n_g_val}ULL * sizeof({g_cty}), stream);\n"
                    )
                    gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
          &alpha,
          {b_ptr}, {g_cuda_ty}, {ldb_dynk}, {stride_b_2b},
          {a_ptr}, {g_cuda_ty}, {lda_dynk}, {stride_a_2b},
          &beta,
          {c_ptr}, {g_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          {b_cnt}, {compute_t}, CUBLAS_GEMM_DEFAULT);
{empty_zero_2b_g}    }}
  }}"""
            elif (
                b_dim.is_static
                and b_dim.factor == 1
                and m_dim.is_static
                and n_dim.is_static
                and k_dim.is_static
            ):
                # Case 1c: All-static GEMM (e.g. weight-space contractions) -> cublasGemmEx.
                m_s = int(m_dim.factor)
                n_s = int(n_dim.factor)
                k_s = int(k_dim.factor)
                lda_s = m_s if trans_a else k_s
                ldb_s = k_s if trans_b else n_s
                gemm_stmt = f"""  {{
    const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
    cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_s}, {m_s}, {k_s},
                 &alpha, {b_ptr}, {g_cuda_ty}, {ldb_s}, {a_ptr}, {g_cuda_ty}, {lda_s},
                 &beta, {c_ptr}, {g_cuda_ty}, {n_s},
                 {compute_t}, CUBLAS_GEMM_DEFAULT);
  }}"""
            elif b_dim.is_static and b_dim.factor == 1:
                assert m_dim.sym is not None
                m_host_expr = (
                    f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                    if m_dim.factor == 1
                    else f"({m_dim.factor}LL * ctx->sym_extents[{sym_ids[m_dim.sym]}])"
                )
                lda_expr = (
                    f"{slice_gemm_elided[a_step][2]}"
                    if (a_step in slice_gemm_elided and not trans_a)
                    else (
                        f"static_cast<int>({m_host_expr})" if trans_a else f"{k_g_val}"
                    )
                )
                if a_step in concat_gemm_elided:
                    # Algebraic concat-GEMM split for Case 1:
                    #   concat(A_0, A_1) @ W = A_0 @ W[:K_0, :] + A_1 @ W[K_0:, :]
                    c1_slices = concat_gemm_elided[a_step]
                    use_lowp_c1s = use_lowp_step and (
                        b_step in fp16_weight_map or b_step in mutable_static_steps
                    )
                    c1_lines: list[str] = []
                    if use_lowp_c1s:
                        if b_step in fp16_weight_map:
                            b16_off, _ = fp16_weight_map[b_step]
                            c1_lines.append(
                                f"      const {lowp_ty}* b16_base = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);"
                            )
                            b16_scr_pad = 0
                        else:
                            b_tot = int(plan.steps[b_step].node.spec.size)
                            b16_scr_pad = (b_tot + 127) & ~127
                            c1_lines.append(
                                f"      {lowp_ty}* b16_base = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                            )
                            c1_lines.append(
                                f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16_base, {b_tot}LL);"
                            )
                            gemm_writes_scratch = True
                            gemm_scratch_cache_action = ("clear", None)
                        for j_sl, (sub_a, k_off, k_w) in enumerate(c1_slices):
                            sub_beta_lit = beta_val if j_sl == 0 else "1.0f"
                            b_off_el = k_off if trans_b else k_off * n_g_val
                            if sub_a in fp16_dyn_steps:
                                a16_s = f"      const {lowp_ty}* a16_{j_sl} = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a]}]);"
                            else:
                                sa_f_p = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a]}])"
                                a16_dst = (
                                    f"b16_base + {b16_scr_pad}LL"
                                    if b16_scr_pad > 0
                                    else f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"
                                )
                                a16_s = (
                                    f"      {lowp_ty}* a16_{j_sl} = {a16_dst};\n"
                                    f"      const int64_t total_a_{j_sl} = static_cast<int64_t>(M_g) * {k_w}LL;\n"
                                    f"      {lowp_cast_kname}<<<static_cast<int>((total_a_{j_sl} + 1023LL) / 1024LL), 256, 0, stream>>>({sa_f_p}, a16_{j_sl}, total_a_{j_sl});"
                                )
                                gemm_writes_scratch = True
                                gemm_scratch_cache_action = ("clear", None)
                            c1_lines.append(a16_s)
                            c1_lines.append(
                                f"      const float beta_{j_sl} = {sub_beta_lit};"
                            )
                            c1_lines.append(
                                f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, M_g, {k_w},\n"
                                f"                   &alpha, b16_base + {b_off_el}LL, {lowp_cuda_ty}, {ldb_cm}, a16_{j_sl}, {lowp_cuda_ty}, {k_w},\n"
                                f"                   &beta_{j_sl}, {c_ptr}, {c_cuda_ty}, {ldc_cm},\n"
                                f"                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);"
                            )
                    else:
                        for j_sl, (sub_a, k_off, k_w) in enumerate(c1_slices):
                            sub_beta_lit = beta_val if j_sl == 0 else "1.0f"
                            b_off_el = k_off if trans_b else k_off * n_g_val
                            sa_f_p = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a]}])"
                            c1_lines.append(
                                f"      const float beta_{j_sl} = {sub_beta_lit};"
                            )
                            c1_lines.append(
                                f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, M_g, {k_w},\n"
                                f"                   &alpha, ({b_ptr}) + {b_off_el}LL, CUDA_R_32F, {ldb_cm}, {sa_f_p}, CUDA_R_32F, {k_w},\n"
                                f"                   &beta_{j_sl}, {c_ptr}, CUDA_R_32F, {ldc_cm},\n"
                                f"                   {compute_t}, CUBLAS_GEMM_DEFAULT);"
                            )
                    gemm_stmt = (
                        "  {\n"
                        f"    const int M_g = static_cast<int>({m_host_expr});\n"
                        "    if (M_g > 0) {\n"
                        f"      const float alpha = {alpha_val:.9e}f;\n"
                        + "\n".join(c1_lines)
                        + "\n    }\n  }"
                    )
                elif i in single_mma_configs:
                    sg_bm, sg_bn, sg_stages, sg_aligned = single_mma_configs[i]
                    b16_off_s, _ = fp16_weight_map[b_step]
                    sg_a_lowp = a_step in fp16_dyn_steps
                    sg_y_lowp = i in fp16_dyn_steps
                    gemm_uses_cublas = False
                    sg_threads = 256 if (sg_bm == 64 or sg_bn >= 64) else 128
                    sg_ntiles = (n_g_val + sg_bn - 1) // sg_bn
                    sg_tb_s = "true" if trans_b else "false"
                    sg_al_s = "true" if sg_a_lowp else "false"
                    sg_yl_s = "true" if sg_y_lowp else "false"
                    sg_alg_s = "true" if sg_aligned else "false"
                    a_raw_s = f"static_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                    y_raw_s = f"static_cast<void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                    gemm_stmt = f"""  {{
    const int64_t M_g = static_cast<int64_t>({m_host_expr});
    if (M_g > 0) {{
      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off_s}ULL);
      const {prefix}RggRuns sg_runs = {{1, {{0}}, {{1}}, {{0}}}};
      const int m_tiles = static_cast<int>((M_g + {sg_bm - 1}LL) / {sg_bm}LL);
      dim3 sg_grid(m_tiles, {sg_ntiles});
      {prefix}run_grouped_mma<{sg_bm}, {sg_bn}, {sg_tb_s}, {sg_al_s}, {sg_yl_s}, {sg_stages}, {sg_alg_s}><<<sg_grid, {sg_threads}, 0, stream>>>(
          {a_raw_s}, b16, {y_raw_s}, M_g, {k_g_val}, {n_g_val}, {alpha_val:.9e}f, sg_runs);
    }}
  }}"""
                elif (
                    use_lowp_step
                    and (b_step in fp16_weight_map or b_step in mutable_static_steps)
                    and (
                        a_step in dyn_slot_id
                        or (
                            a_step in slice_gemm_elided
                            and slice_gemm_elided[a_step][0] in fp16_dyn_steps
                            and slice_gemm_elided[a_step][0] in dyn_slot_id
                        )
                    )
                    and not trans_a
                ):
                    if b_step in fp16_weight_map:
                        b16_off, _ = fp16_weight_map[b_step]
                        if a_step in slice_gemm_elided:
                            _sl_b, _sl_off, _ = slice_gemm_elided[a_step]
                            a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[_sl_b]}]) + {_sl_off}LL;\n"
                        elif a_step in fp16_dyn_steps:
                            a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                        elif i in fused_fp16_gemms or last_fp16_scratch_step == a_step:
                            a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            gemm_reads_scratch = True
                            gemm_scratch_producer_op = last_fp16_scratch_op
                        else:
                            a16_setup = (
                                f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                                f"      const int64_t total_a = static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                            )
                            gemm_writes_scratch = True
                            gemm_scratch_cache_action = ("set", a_step)
                        b16_setup = f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);\n"
                    else:
                        b_tot = int(plan.steps[b_step].node.spec.size)
                        if a_step in slice_gemm_elided:
                            _sl_b, _sl_off, _ = slice_gemm_elided[a_step]
                            a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[_sl_b]}]) + {_sl_off}LL;\n"
                            b16_setup = (
                                f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                                f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, {b_tot}LL);\n"
                            )
                        elif a_step in fp16_dyn_steps:
                            a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                            b16_setup = (
                                f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                                f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, {b_tot}LL);\n"
                            )
                        else:
                            a16_setup = (
                                f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                                f"      const int64_t total_a = static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                            )
                            b16_setup = (
                                "      const int64_t a16_al = (total_a + 127LL) & ~127LL;\n"
                                f"      {lowp_ty}* b16 = a16 + a16_al;\n"
                                f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, {b_tot}LL);\n"
                            )
                        gemm_writes_scratch = True
                        gemm_scratch_cache_action = ("clear", None)
                    if a_step in slice_gemm_elided and int(m_dim.factor) > 1:
                        _r_sub = int(m_dim.factor)
                        _m_e_expr = f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                        gemm_stmt = f"""  {{
    const int M_e = static_cast<int>({_m_e_expr});
    if (M_e > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup}{b16_setup}      cublasGemmStridedBatchedEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_e, {k_g_val},
                                 &alpha, b16, {lowp_cuda_ty}, {ldb_cm}, 0LL,
                                 a16, {lowp_cuda_ty}, {lda_expr}, {k_g_val}LL,
                                 &beta, {c_ptr}, {c_cuda_ty}, {_r_sub * n_g_val}, {n_g_val}LL,
                                 {_r_sub}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                    else:
                        gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup}{b16_setup}      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
                   &alpha, b16, {lowp_cuda_ty}, {ldb_cm}, a16, {lowp_cuda_ty}, {lda_expr},
                   &beta, {c_ptr}, {c_cuda_ty}, {ldc_cm},
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    if a_step in slice_gemm_elided and int(m_dim.factor) > 1:
                        _r_sub = int(m_dim.factor)
                        _m_e_expr = f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                        gemm_stmt = f"""  {{
    const int M_e = static_cast<int>({_m_e_expr});
    if (M_e > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_e, {k_g_val},
                                 &alpha, {b_ptr}, {g_cuda_ty}, {ldb_cm}, 0LL,
                                 {a_ptr}, {g_cuda_ty}, {lda_expr}, {k_g_val}LL,
                                 &beta, {c_ptr}, {g_cuda_ty}, {_r_sub * n_g_val}, {n_g_val}LL,
                                 {_r_sub}, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
                    else:
                        gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
                   &alpha, {b_ptr}, {g_cuda_ty}, {ldb_cm}, {a_ptr}, {g_cuda_ty}, {lda_expr},
                   &beta, {c_ptr}, {g_cuda_ty}, {ldc_cm},
                   {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            elif b_dim.is_static and b_dim.factor > 1:
                # Case 2: Static batch B > 1, dynamic M, static N & K.
                assert m_dim.sym is not None
                b_cnt = int(b_dim.factor)
                m_host_expr = (
                    f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                    if m_dim.factor == 1
                    else f"({m_dim.factor}LL * ctx->sym_extents[{sym_ids[m_dim.sym]}])"
                )
                lda_expr = (
                    f"{b_cnt * k_g_val}"
                    if a_is_interleaved
                    else (
                        f"static_cast<int>({m_host_expr})" if trans_a else f"{k_g_val}"
                    )
                )
                stride_a_c2 = (
                    f"{k_g_val}LL"
                    if a_is_interleaved
                    else f"static_cast<long long>(M_g) * {k_g_val}LL"
                )
                ldc_c2 = b_cnt * n_g_val if c_is_interleaved else ldc_cm
                stride_c_c2 = (
                    f"{n_g_val}LL"
                    if c_is_interleaved
                    else f"static_cast<long long>(M_g) * {n_g_val}LL"
                )
                if (
                    use_lowp_step
                    and b_step in fp16_weight_map
                    and a_step in dyn_slot_id
                ):
                    b16_off, _ = fp16_weight_map[b_step]
                    if a_step in fp16_dyn_steps:
                        a16_setup_b2 = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                    elif i in fused_fp16_gemms or last_fp16_scratch_step == a_step:
                        a16_setup_b2 = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        gemm_reads_scratch = True
                        gemm_scratch_producer_op = last_fp16_scratch_op
                    else:
                        a16_setup_b2 = (
                            f"      const int64_t total_a = {b_cnt}LL * static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                        )
                        gemm_writes_scratch = True
                        gemm_scratch_cache_action = ("set", a_step)
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup_b2}      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_cm}, {k_g_val * n_g_val}LL,
          a16, {lowp_cuda_ty}, {lda_expr}, {stride_a_c2},
          &beta,
          {c_ptr}, {c_cuda_ty}, {ldc_c2}, {stride_c_c2},
          {b_cnt}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
          &alpha,
          {b_ptr}, {g_cuda_ty}, {ldb_cm}, {k_g_val * n_g_val}LL,
          {a_ptr}, {g_cuda_ty}, {lda_expr}, {stride_a_c2},
          &beta,
          {c_ptr}, {g_cuda_ty}, {ldc_c2}, {stride_c_c2},
          {b_cnt}, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            else:
                # Case 3: Dynamic batch B, static M, N, K (dynamic x dynamic or
                # broadcast node-invariant x dynamic via stride=0 on Tensor Cores!).
                assert b_dim.sym is not None
                m_g_val = int(m_dim.factor)
                lda_val = m_g_val if trans_a else k_g_val
                a_is_niw = a_step in node_invariant_widths
                b_is_niw = b_step in node_invariant_widths
                stride_a_c3 = 0 if a_is_niw else m_g_val * k_g_val
                stride_b_c3 = 0 if b_is_niw else k_g_val * n_g_val
                b_host_expr = (
                    f"ctx->sym_extents[{sym_ids[b_dim.sym]}]"
                    if b_dim.factor == 1
                    else f"({b_dim.factor}LL * ctx->sym_extents[{sym_ids[b_dim.sym]}])"
                )
                if (
                    (not step_is_f64)
                    and a_is_niw
                    and (not b_is_niw)
                    and b_step in dyn_slot_id
                    and (not trans_b)
                    and 1 <= m_g_val <= 32
                    and 1 <= k_g_val <= 32
                    and m_g_val * k_g_val <= 1024
                    and 32 <= n_g_val <= 512
                    and (n_g_val % 32) == 0
                ):
                    uses_lowp_bcast_a_gemm = True
                    gemm_uses_cublas = False
                    a_is_f16_bc = a_step in fp16_dyn_steps
                    b_is_f16_bc = b_step in fp16_dyn_steps
                    a_ptr_bc = (
                        f"reinterpret_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                        if a_is_f16_bc
                        else f"reinterpret_cast<const void*>({a_ptr})"
                    )
                    b_ptr_bc = (
                        f"reinterpret_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                        if b_is_f16_bc
                        else f"reinterpret_cast<const void*>({b_ptr})"
                    )
                    c_ptr_bc = f"reinterpret_cast<void*>({c_ptr})"
                    ta_bc = "true" if trans_a else "false"
                    al_bc = "true" if a_is_f16_bc else "false"
                    bl_bc = "true" if b_is_f16_bc else "false"
                    ol_bc = "true" if c_is_f16 else "false"
                    b1_bc = "true" if is_beta1_gemm else "false"
                    cols2_bc = n_g_val // 2
                    b_per_blk_bc = (
                        4 if cols2_bc <= 64 else (2 if cols2_bc <= 128 else 1)
                    )
                    nthr_bc = b_per_blk_bc * cols2_bc
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const int blks_bc = (B_g + {b_per_blk_bc - 1}) / {b_per_blk_bc};
      {prefix}lowp_bcast_a_batched_gemm<{m_g_val}, {n_g_val}, {k_g_val}, {ta_bc}, {al_bc}, {bl_bc}, {ol_bc}, {b1_bc}><<<blks_bc, {nthr_bc}, 0, stream>>>(
          B_g, {alpha_val:.9e}f, {a_ptr_bc}, {b_ptr_bc}, {c_ptr_bc});
    }}
  }}"""
                elif use_lowp_step and (
                    (a_step in dyn_slot_id or a_is_niw)
                    and (b_step in dyn_slot_id or b_is_niw)
                ):
                    a_is_f16 = a_step in fp16_dyn_steps
                    b_is_f16 = b_step in fp16_dyn_steps
                    a_in_scratch = (
                        not a_is_f16
                        and not a_is_niw
                        and (i in fused_fp16_gemms or last_fp16_scratch_step == a_step)
                    )
                    ab_setup_lines: list[str] = []
                    a_tot_expr = (
                        f"{m_g_val * k_g_val}LL"
                        if a_is_niw
                        else f"static_cast<int64_t>(B_g) * {m_g_val * k_g_val}LL"
                    )
                    b_tot_expr = (
                        f"{k_g_val * n_g_val}LL"
                        if b_is_niw
                        else f"static_cast<int64_t>(B_g) * {k_g_val * n_g_val}LL"
                    )
                    if a_is_f16:
                        ab_setup_lines.append(
                            f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);"
                        )
                    elif a_in_scratch:
                        ab_setup_lines.append(
                            f"      const int64_t total_a = {a_tot_expr};"
                        )
                        ab_setup_lines.append(
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                        gemm_reads_scratch = True
                        gemm_scratch_producer_op = last_fp16_scratch_op
                    else:
                        ab_setup_lines.append(
                            f"      const int64_t total_a = {a_tot_expr};"
                        )
                        ab_setup_lines.append(
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                        ab_setup_lines.append(
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                        )
                        gemm_writes_scratch = True
                    if b_is_f16:
                        ab_setup_lines.append(
                            f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}]);"
                        )
                        if not a_is_f16:
                            if a_is_niw:
                                gemm_scratch_cache_action = ("clear", None)
                            elif not a_in_scratch:
                                gemm_scratch_cache_action = ("set", a_step)
                    else:
                        ab_setup_lines.append(
                            f"      const int64_t total_b = {b_tot_expr};"
                        )
                        if a_is_f16:
                            if not b_is_niw and last_fp16_scratch_step == b_step:
                                ab_setup_lines.append(
                                    f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                )
                                gemm_reads_scratch = True
                                gemm_scratch_producer_op = last_fp16_scratch_op
                            else:
                                ab_setup_lines.append(
                                    f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                )
                                ab_setup_lines.append(
                                    f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                                )
                                gemm_writes_scratch = True
                                gemm_scratch_cache_action = (
                                    ("clear", None) if b_is_niw else ("set", b_step)
                                )
                        else:
                            # Simultaneous read+write when a_in_scratch=True:
                            # a16 reads the prior scratch value at offset 0 while
                            # b16 casts into a disjoint upper slice of scratch.
                            ab_setup_lines.append(
                                "      const int64_t a16_aligned = (total_a + 127LL) & ~127LL;"
                            )
                            ab_setup_lines.append(
                                f"      {lowp_ty}* b16 = a16 + a16_aligned;"
                            )
                            ab_setup_lines.append(
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                            )
                            gemm_writes_scratch = True
                            if a_is_niw:
                                gemm_scratch_cache_action = ("clear", None)
                            elif not a_in_scratch:
                                gemm_scratch_cache_action = ("set", a_step)
                    ab_setup_str = "\n".join(ab_setup_lines) + "\n"
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{ab_setup_str}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_cm}, {stride_b_c3}LL,
          a16, {lowp_cuda_ty}, {lda_val}, {stride_a_c3}LL,
          &beta,
          {c_ptr}, {c_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          B_g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          {b_ptr}, {g_cuda_ty}, {ldb_cm}, {stride_b_c3}LL,
          {a_ptr}, {g_cuda_ty}, {lda_val}, {stride_a_c3}LL,
          &beta,
          {c_ptr}, {g_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          B_g, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
            gemm_chunk_sym: str | None = None
            gemm_chunk_kind = "none"
            gemm_pre_zero = ""
            gemm_chunk_stmt = ""
            if b_dim.is_static and not k_dim.is_static:
                if (
                    i not in dyn_slot_id
                    and k_dim.sym is not None
                    and (
                        (not a_is_interleaved and not b_is_interleaved)
                        or (a_is_interleaved and b_is_interleaved)
                    )
                ):
                    gemm_chunk_sym = k_dim.sym
                    gemm_chunk_kind = "accum"
                    tot_c_chk = int(b_dim.factor) * int(m_dim.factor) * n_g_val
                    if not is_beta1_gemm:
                        if c_out_step in disjoint_static_zero_steps:
                            item_b_chk = 8 if step_is_f64 else 4
                            batched_static_zero_ranges[static_offsets[c_out_step]] = (
                                tot_c_chk * item_b_chk
                            )
                            gemm_pre_zero = ""
                        else:
                            gemm_pre_zero = f"  cudaMemsetAsync({c_ptr}, 0, {tot_c_chk}ULL * sizeof({g_cty}), stream);"
                    # Strip per-chunk zeroing and switch to accumulation (write_direct=0 / beta=1).
                    c_lines_dk: list[str] = []
                    for ln_dk in gemm_stmt.splitlines():
                        if f"cudaMemsetAsync({c_ptr}," in ln_dk:
                            continue
                        ln_dk = ln_dk.replace("(split_k == 1 ? 1 : 0)", "0")
                        ln_dk = ln_dk.replace("beta = 0.0f;", "beta = 1.0f;")
                        ln_dk = ln_dk.replace("beta = 0.0;", "beta = 1.0;")
                        c_lines_dk.append(ln_dk)
                    gemm_chunk_stmt = "\n".join(c_lines_dk)
            elif b_dim.is_static and k_dim.is_static:
                if m_dim.sym is not None and (
                    (not a_is_interleaved and not c_is_interleaved)
                    or (a_is_interleaved and c_is_interleaved)
                ):
                    gemm_chunk_sym = m_dim.sym
                    gemm_chunk_kind = "normal"
            elif not b_dim.is_static and b_dim.sym is not None:
                gemm_chunk_sym = b_dim.sym
                gemm_chunk_kind = "normal"
            is_load_time_gemm = (
                (not is_dynamic_step[i])
                and (not depends_on_dyn_input[i])
                and gemm_chunk_kind == "none"
            )
            if is_load_time_gemm:
                # Purely weight-only static GEMMs (e.g. type-pair embedding MLPs)
                # must execute in load_time_stmts in topological order BEFORE any
                # downstream load-time static kernels consume their outputs, and
                # doing so eliminates redundant GEMM launches from every eval step!
                if gemm_uses_cublas:
                    load_time_stmts.append("  cublasSetStream(ctx->cublas, 0);")
                load_time_stmts.append(gemm_stmt)
                if gemm_scratch_cache_action[0] == "clear":
                    _set_fp16_scratch_cache(None, None)
                continue
            gemm_op_id = _add_eval(
                gemm_stmt,
                i,
                i,
                gemm_w_sl,
                gemm_r_sl,
                uses_cublas=gemm_uses_cublas,
                cost=3,
                chunk_sym=gemm_chunk_sym,
                chunk_kind=gemm_chunk_kind,
                pre_zero_stmt=gemm_pre_zero,
                chunk_stmt=gemm_chunk_stmt,
                reads_scratch=gemm_reads_scratch,
                writes_scratch=gemm_writes_scratch,
                scratch_producer_op=gemm_scratch_producer_op,
            )
            if gemm_scratch_cache_action[0] == "set":
                _set_fp16_scratch_cache(gemm_scratch_cache_action[1], gemm_op_id)
            elif gemm_scratch_cache_action[0] == "clear":
                _set_fp16_scratch_cache(None, None)
            continue

        # Standalone step (including fast warp/block-parallel scalar FP64 reduce!).
        node = step.node
        dtype = node.spec.dtype
        ty = _ctype(dtype)
        total_sym = _sym_product(sym_shapes[i])

        # Fast block-parallel scalar reduction (e.g., total_energy = sum_i atom_energy[i]).
        if (
            node.op == "reduce"
            and not sym_shapes[i]
            and len(sym_shapes[step.inputs[0]]) == 1
            and not sym_shapes[step.inputs[0]][0].is_static
        ):
            src_idx = step.inputs[0]
            src_total = _sym_product(sym_shapes[src_idx])
            assert src_total.sym is not None
            sid = sym_ids[src_total.sym]
            ext_slots_s = {dyn_slot_id[src_idx]} if src_idx in dyn_slot_id else set()
            if plan.steps[src_idx].virtual:
                for d in (src_idx, *_collect_virtual_deps(plan, src_idx)):
                    for ch in plan.steps[d].inputs:
                        if not plan.steps[ch].virtual and ch in dyn_slot_id:
                            ext_slots_s.add(dyn_slot_id[ch])
            sorted_sl = sorted(ext_slots_s)
            sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
            sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
            sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
            sym_args = "".join(
                f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
            )
            pre_r: list[str] = []
            rd_val = _emit_device_read_expr(
                src_idx,
                "idx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                tmp_counter=[0],
                preamble=pre_r,
            )
            kname = f"{prefix}step_{i}_sreduce"
            out_ptr = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    {ty}* __restrict__ out_scalar{sl_params}{sym_params}) {{
  __shared__ double sm[8];
  double acc = 0.0;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {{
    {" ".join(pre_r)}
    acc += static_cast<double>({rd_val});
  }}
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {{
    double v = sm[threadIdx.x];
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) atomicAdd(out_scalar, static_cast<{ty}>(v));
  }}
}}
""")
            cnt_expr = f"({src_total.factor}LL * ctx->sym_extents[{sid}])"
            sr_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            sr_r = tuple(
                {
                    *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                    *_static_read_keys((src_idx,)),
                }
            )
            _add_eval(
                f"""  {{
    const int64_t cnt = {cnt_expr};
    {ty}* out_s = {out_ptr};
    cudaMemsetAsync(out_s, 0, sizeof({ty}), stream);
    if (cnt > 0) {{
      int blks = static_cast<int>((cnt + 255LL) / 256LL);
      if (blks > 256) blks = 256;
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->dynamic_arena, out_s{sl_args}{sym_args});
    }}
  }}""",
                i,
                i,
                sr_w,
                sr_r,
                force_lane0=(i not in dyn_slot_id),
            )
            continue

        # Standalone batched dense linear algebra CUDA kernels (small-N inline, large-N cuSOLVER/cuBLAS).
        if node.op in (
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
        ):
            a_step = step.inputs[0]
            a_sym = sym_shapes[a_step]
            n_mat = int(a_sym[-1].factor)
            nrhs_check = 1
            if node.op in ("triangular_solve", "solve"):
                b_sym_c = sym_shapes[step.inputs[1]]
                is_vec_c = len(b_sym_c) == len(a_sym) - 1
                nrhs_check = 1 if is_vec_c else int(b_sym_c[-1].factor)
            if n_mat == 0 or nrhs_check == 0:
                continue
            use_large_linalg = n_mat > 32 or (
                node.op == "solve" and n_mat * (n_mat + nrhs_check) > 1024
            )
            if use_large_linalg:
                uses_cusolver = True
                if not any(
                    "gc_cuda_cusolver_batched_cholesky" in kd for kd in kernel_defs
                ):
                    from .linalg_codegen import CUDA_CUSOLVER_HELPERS

                    kernel_defs.append(CUDA_CUSOLVER_HELPERS)
            else:
                if not any(
                    "gc_cuda_batched_cholesky_kernel" in kd for kd in kernel_defs
                ):
                    from .linalg_codegen import CUDA_LINALG_HELPERS

                    kernel_defs.append(CUDA_LINALG_HELPERS)
            batch_dim = _sym_product(a_sym[:-2])
            batch_expr = (
                f"{batch_dim.factor}LL"
                if batch_dim.is_static
                else f"({batch_dim.factor}LL * ctx->sym_extents[{sym_ids[batch_dim.sym]}])"
            )
            a_ptr = (
                f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                if a_step in dyn_slot_id
                else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
            )
            out_ptr = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            r_slots: list[typing.Any] = []
            for ch in step.inputs:
                if ch in dyn_slot_id:
                    r_slots.append(dyn_slot_id[ch])
                elif ch in static_offsets:
                    r_slots.append(_static_key(ch))
            w_slots = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            if use_large_linalg:
                if node.op == "cholesky":
                    call_stmt = (
                        f"int rc_l = gc_cuda_cusolver_batched_cholesky<{ty}>("
                        f"ctx->cusolver, &ctx->cusolver_work, &ctx->cusolver_work_bytes, &ctx->d_cusolver_info, "
                        f"{a_ptr}, {out_ptr}, batch_n, {n_mat}, ctx->d_linalg_err, stream);\n"
                        f"      if (rc_l != 0) return rc_l;"
                    )
                elif node.op in ("eigh_values", "eigh_vectors"):
                    want_v = "true" if node.op == "eigh_vectors" else "false"
                    call_stmt = (
                        f"int rc_l = gc_cuda_cusolver_batched_eigh<{ty}>("
                        f"ctx->cusolver, &ctx->cusolver_work, &ctx->cusolver_work_bytes, &ctx->d_cusolver_info, "
                        f"{a_ptr}, {out_ptr}, batch_n, {n_mat}, {want_v}, ctx->d_linalg_err, stream);\n"
                        f"      if (rc_l != 0) return rc_l;"
                    )
                else:
                    b_step = step.inputs[1]
                    b_sym = sym_shapes[b_step]
                    is_vec = len(b_sym) == len(a_sym) - 1
                    nrhs = 1 if is_vec else int(b_sym[-1].factor)
                    b_ptr = (
                        f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                        if b_step in dyn_slot_id
                        else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
                    )
                    if node.op == "triangular_solve":
                        lo = "true" if bool(node.attrs["lower"]) else "false"
                        tr_a = "true" if bool(node.attrs["transpose_a"]) else "false"
                        ud = "true" if bool(node.attrs["unit_diagonal"]) else "false"
                        call_stmt = (
                            f"int rc_l = gc_cuda_cublas_batched_trsm<{ty}>("
                            f"ctx->cublas, {a_ptr}, {b_ptr}, {out_ptr}, batch_n, {n_mat}, {nrhs}, "
                            f"{lo}, {tr_a}, {ud}, stream);\n"
                            f"      if (rc_l != 0) return rc_l;"
                        )
                    else:
                        call_stmt = (
                            f"int rc_l = gc_cuda_cusolver_batched_solve<{ty}>("
                            f"ctx->cusolver, &ctx->cusolver_work, &ctx->cusolver_work_bytes, "
                            f"&ctx->d_cusolver_piv, &ctx->cusolver_piv_bytes, &ctx->d_cusolver_info, "
                            f"{a_ptr}, {b_ptr}, {out_ptr}, batch_n, {n_mat}, {nrhs}, ctx->d_linalg_err, stream);\n"
                            f"      if (rc_l != 0) return rc_l;"
                        )
                _add_eval(
                    f"""  {{
    const int64_t batch_n = {batch_expr};
    if (batch_n > 0) {{
      {call_stmt}
    }}
  }}""",
                    i,
                    i,
                    w_slots,
                    tuple(r_slots),
                    force_lane0=True,
                    coalescing_barrier=True,
                )
                continue
            if node.op == "cholesky":
                launch = (
                    f"gc_cuda_batched_cholesky_kernel<{ty}><<<blks, 64, 0, stream>>>("
                    f"{a_ptr}, {out_ptr}, batch_n, {n_mat}, ctx->d_linalg_err);"
                )
            elif node.op in ("eigh_values", "eigh_vectors"):
                want_v = "true" if node.op == "eigh_vectors" else "false"
                launch = (
                    f"gc_cuda_batched_eigh_kernel<{ty}, {n_mat}, {want_v}><<<blks, 64, 0, stream>>>("
                    f"{a_ptr}, {out_ptr}, batch_n, ctx->d_linalg_err);"
                )
            else:
                b_step = step.inputs[1]
                b_sym = sym_shapes[b_step]
                is_vec = len(b_sym) == len(a_sym) - 1
                nrhs = 1 if is_vec else int(b_sym[-1].factor)
                b_ptr = (
                    f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                    if b_step in dyn_slot_id
                    else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
                )
                if node.op == "triangular_solve":
                    lo = 1 if bool(node.attrs["lower"]) else 0
                    tr_a = 1 if bool(node.attrs["transpose_a"]) else 0
                    ud = 1 if bool(node.attrs["unit_diagonal"]) else 0
                    launch = (
                        f"gc_cuda_batched_trsm_kernel<{ty}><<<blks, 64, 0, stream>>>("
                        f"{a_ptr}, {b_ptr}, {out_ptr}, batch_n, {n_mat}, {nrhs}, {lo}, {tr_a}, {ud}, ctx->d_linalg_err);"
                    )
                else:
                    launch = (
                        f"gc_cuda_batched_lu_solve_kernel<{ty}, {n_mat}, {nrhs}><<<blks, 64, 0, stream>>>("
                        f"{a_ptr}, {b_ptr}, {out_ptr}, batch_n, ctx->d_linalg_err);"
                    )
            _add_eval(
                f"""  {{
    const int64_t batch_n = {batch_expr};
    if (batch_n > 0) {{
      const int blks = static_cast<int>((batch_n + 63LL) / 64LL);
      {launch}
    }}
  }}""",
                i,
                i,
                w_slots,
                tuple(r_slots),
                force_lane0=(i not in dyn_slot_id),
                coalescing_barrier=True,
            )
            continue

        # Standalone stateless Philox-4x32-10 PRNG CUDA kernels.
        if node.op in ("prng_uniform", "prng_normal"):
            if not any("gc_cuda_prng_uniform_kernel" in kd for kd in kernel_defs):
                from .prng import CUDA_PRNG_HELPERS

                kernel_defs.append(CUDA_PRNG_HELPERS)
            key_step = step.inputs[0]
            key_ptr = (
                f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[key_step]}])"
                if key_step in dyn_slot_id
                else f"reinterpret_cast<const int64_t*>(ctx->static_arena + {static_offsets[key_step]}ULL)"
            )
            out_ptr = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            cnt_dim = _sym_product(sym_shapes[i])
            cnt_expr = (
                f"{cnt_dim.factor}LL"
                if cnt_dim.is_static
                else f"({cnt_dim.factor}LL * ctx->sym_extents[{sym_ids[cnt_dim.sym]}])"
            )
            ctr = int(node.attrs["counter"])
            kfn = (
                f"gc_cuda_prng_uniform_kernel<{ty}>"
                if node.op == "prng_uniform"
                else f"gc_cuda_prng_normal_kernel<{ty}>"
            )
            r_slots_p = (
                (dyn_slot_id[key_step],)
                if key_step in dyn_slot_id
                else (_static_key(key_step),)
            )
            w_slots_p = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            _add_eval(
                f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int64_t n_blocks = (cnt + 3LL) / 4LL;
      const int blks = static_cast<int>((n_blocks + 127LL) / 128LL);
      {kfn}<<<blks, 128, 0, stream>>>({key_ptr}, {out_ptr}, cnt, {ctr}ULL);
    }}
  }}""",
                i,
                i,
                w_slots_p,
                r_slots_p,
                force_lane0=(i not in dyn_slot_id),
            )
            continue

        # Standalone 1D/2D/3D convolution & transposed convolution CUDA kernels
        # (Im2Col + cublasGemmEx for medium/large convs; direct kernel for tiny shapes).
        if node.op in ("conv_nd", "conv_nd_transpose"):
            x_step, w_step = step.inputs[0], step.inputs[1]
            x_sym = sym_shapes[x_step]
            w_sym = sym_shapes[w_step]
            y_sym = sym_shapes[i]
            n_dim = x_sym[0]
            n_expr = (
                f"{n_dim.factor}LL"
                if n_dim.is_static
                else f"({n_dim.factor}LL * ctx->sym_extents[{sym_ids[n_dim.sym]}])"
            )
            co = int(w_sym[0].factor)
            ci = int(w_sym[1].factor)
            spatial = len(x_sym) - 2
            pad_lead = 3 - spatial
            if node.op == "conv_nd":
                d_sp = (1,) * pad_lead + tuple(int(d.factor) for d in x_sym[2:])
                o_sp = (1,) * pad_lead + tuple(int(d.factor) for d in y_sym[2:])
                out_elems_per_n = co * o_sp[0] * o_sp[1] * o_sp[2]
                kfn = f"gc_cuda_conv_nd_kernel<{ty}>"
            else:
                o_sp = (1,) * pad_lead + tuple(int(d.factor) for d in x_sym[2:])
                d_sp = (1,) * pad_lead + tuple(int(d.factor) for d in y_sym[2:])
                out_elems_per_n = ci * d_sp[0] * d_sp[1] * d_sp[2]
                kfn = f"gc_cuda_conv_nd_transpose_kernel<{ty}>"
            k_sp = (1,) * pad_lead + tuple(int(d.factor) for d in w_sym[2:])
            s_sp = (1,) * pad_lead + tuple(int(v) for v in node.attrs["strides"])
            p_sp = (0,) * pad_lead + tuple(int(p[0]) for p in node.attrs["padding"])
            l_sp = (1,) * pad_lead + tuple(int(v) for v in node.attrs["dilations"])
            k_vol = k_sp[0] * k_sp[1] * k_sp[2]
            o_vol = o_sp[0] * o_sp[1] * o_sp[2]
            use_im2col_gemm = (
                co * ci * k_vol >= 64
                and o_vol >= 4
                and ci * k_vol * o_vol <= 64 * 1024 * 1024
            )
            x_ptr = (
                f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[x_step]}])"
                if x_step in dyn_slot_id
                else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[x_step]}ULL)"
            )
            w_ptr = (
                f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[w_step]}])"
                if w_step in dyn_slot_id
                else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[w_step]}ULL)"
            )
            out_ptr = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            r_slots_c = tuple(
                dyn_slot_id[ch] if ch in dyn_slot_id else _static_key(ch)
                for ch in step.inputs
                if ch in dyn_slot_id or ch in static_offsets
            )
            w_slots_c = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            if use_im2col_gemm:
                uses_conv_gemm = True
                if not any("gc_cuda_conv_nd_gemm" in kd for kd in kernel_defs):
                    from .conv_codegen import CUDA_CONV_IM2COL_HELPERS

                    kernel_defs.append(CUDA_CONV_IM2COL_HELPERS)
                gfn = (
                    f"gc_cuda_conv_nd_gemm<{ty}>"
                    if node.op == "conv_nd"
                    else f"gc_cuda_conv_nd_transpose_gemm<{ty}>"
                )
                use_tf32 = "true" if gemm_precision == "tf32" else "false"
                _add_eval(
                    f"""  {{
    const int64_t n_b = {n_expr};
    if (n_b > 0) {{
      int rc_c = {gfn}(ctx->cublas, &ctx->conv_im2col_buf, &ctx->conv_im2col_bytes,
          {x_ptr}, {w_ptr}, {out_ptr}, n_b, {ci}, {co},
          {d_sp[0]}, {d_sp[1]}, {d_sp[2]}, {k_sp[0]}, {k_sp[1]}, {k_sp[2]},
          {o_sp[0]}, {o_sp[1]}, {o_sp[2]}, {s_sp[0]}, {s_sp[1]}, {s_sp[2]},
          {p_sp[0]}, {p_sp[1]}, {p_sp[2]}, {l_sp[0]}, {l_sp[1]}, {l_sp[2]},
          {use_tf32}, stream);
      if (rc_c != 0) return rc_c;
    }}
  }}""",
                    i,
                    i,
                    w_slots_c,
                    r_slots_c,
                    force_lane0=True,
                    coalescing_barrier=True,
                )
            else:
                if not any("gc_cuda_conv_nd_kernel" in kd for kd in kernel_defs):
                    from .conv_codegen import CUDA_CONV_HELPERS

                    kernel_defs.append(CUDA_CONV_HELPERS)
                _add_eval(
                    f"""  {{
    const int64_t n_b = {n_expr};
    const int64_t tot = n_b * {out_elems_per_n}LL;
    if (tot > 0) {{
      const int blks = static_cast<int>((tot + 127LL) / 128LL);
      {kfn}<<<blks, 128, 0, stream>>>({x_ptr}, {w_ptr}, {out_ptr}, n_b, {ci}, {co},
          {d_sp[0]}, {d_sp[1]}, {d_sp[2]}, {k_sp[0]}, {k_sp[1]}, {k_sp[2]},
          {o_sp[0]}, {o_sp[1]}, {o_sp[2]}, {s_sp[0]}, {s_sp[1]}, {s_sp[2]},
          {p_sp[0]}, {p_sp[1]}, {p_sp[2]}, {l_sp[0]}, {l_sp[1]}, {l_sp[2]});
    }}
  }}""",
                    i,
                    i,
                    w_slots_c,
                    r_slots_c,
                    force_lane0=(i not in dyn_slot_id),
                )
            continue

        # General standalone CUDA kernel for runtime_indexed_scatter_add and
        # runtime_indexed_max (supports any non-CSR-fused edge graph, softmax
        # max-reduction over runtime neighborhoods, or reverse-mode AD of
        # runtime_indexed_select). When scattering E->N along the CSR-sorted
        # `dst_idx` input, also emit a zero-atomic coalesced CSR segmented
        # reduction kernel (used automatically whenever ctx->csr.d_row_ptr != nullptr).
        if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            is_max = node.op == "runtime_indexed_max"
            init_step = step.inputs[0] if is_max else None
            src_step = step.inputs[1] if is_max else step.inputs[0]
            maps = step.inputs[2:] if is_max else step.inputs[1:]
            src_sym = sym_shapes[src_step]
            dst_sym = sym_shapes[i]
            src_total = _sym_product(src_sym)
            dst_total = _sym_product(dst_sym)
            dst_idx_in_step = next(
                (
                    inp_i
                    for inp_i in plan.inputs
                    if plan.steps[inp_i].node.attrs.get("name") == "dst_idx"
                ),
                None,
            )
            can_csr_seg = False
            if (
                "N" in sym_ids
                and "E" in sym_ids
                and len(maps) == 1
                and tuple(node.attrs["axes"]) == (0,)
                and dtype in ("float32", "float64")
                and src_sym
                and src_sym[0] == SymDim("E", 1)
                and all(d.is_static for d in src_sym[1:])
                and dst_sym
                and dst_sym[0] == SymDim("N", 1)
                and all(d.is_static for d in dst_sym[1:])
                and int(src_total.factor) == int(dst_total.factor)
                and int(src_total.factor) >= 1
            ):
                m0_root = maps[0]
                while (
                    plan.steps[m0_root].node.op in ("reshape", "stop_gradient")
                    and len(plan.steps[m0_root].inputs) == 1
                ):
                    m0_root = plan.steps[m0_root].inputs[0]
                if dst_idx_in_step is not None and m0_root == dst_idx_in_step:
                    can_csr_seg = True
            ext_slots_sc: set[int] = set()
            if i in dyn_slot_id:
                ext_slots_sc.add(dyn_slot_id[i])
            dep_roots = (
                (init_step, src_step, *maps)
                if init_step is not None
                else (src_step, *maps)
            )
            for dep_root in dep_roots:
                if not plan.steps[dep_root].virtual and dep_root in dyn_slot_id:
                    ext_slots_sc.add(dyn_slot_id[dep_root])
                for d in (dep_root, *_collect_virtual_deps(plan, dep_root)):
                    for ch in plan.steps[d].inputs:
                        if not plan.steps[ch].virtual and ch in dyn_slot_id:
                            ext_slots_sc.add(dyn_slot_id[ch])
            sorted_sl = sorted(ext_slots_sc)
            sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
            sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
            sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
            sym_args = "".join(
                f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
            )
            pre_sc: list[str] = []
            tmp_sc = [0]
            c_src = [
                _cuda_sym_coord("idx", src_sym, ax, sym_ids)
                for ax in range(len(src_sym))
            ]
            dom_c = c_src[0] if c_src else "0LL"
            selected_sc: dict[int, str] = {}
            bounds_checks: list[str] = []
            for ord_i, (ax_d, m_step) in enumerate(
                zip(node.attrs["axes"], maps, strict=True)
            ):
                mv = f"sc_m_{ord_i}"
                m_rd = _emit_device_read_expr(
                    m_step,
                    dom_c,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=tmp_sc,
                    preamble=pre_sc,
                )
                ext_e = _cuda_sym_expr(dst_sym[ax_d], sym_ids)
                pre_sc.append(f"const int64_t {mv} = {m_rd};")
                bounds_checks.append(f"if ({mv} < 0LL || {mv} >= ({ext_e})) return;")
                selected_sc[ax_d] = mv
            dst_coords: list[str] = []
            src_ax = 1
            for ax_d in range(len(dst_sym)):
                if ax_d in selected_sc:
                    dst_coords.append(selected_sc[ax_d])
                else:
                    dst_coords.append(c_src[src_ax] if src_ax < len(c_src) else "0LL")
                    src_ax += 1
            dst_flat = _cuda_sym_flat(dst_coords, dst_sym, sym_ids)
            val_sc = _emit_device_read_expr(
                src_step,
                "idx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                tmp_counter=tmp_sc,
                preamble=pre_sc,
            )
            kname = f"{prefix}step_{i}_{'rmax' if is_max else 'rscatter'}"
            dst_ptr_host = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            dst_ptr_dev = (
                f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
            )
            atomic_stmt = (
                f"gqc_atomic_max({dst_ptr_dev} + dst_flat, {val_sc});"
                if is_max
                else f"atomicAdd({dst_ptr_dev} + dst_flat, {val_sc});"
            )
            use_smem_small_table_sc = (
                (not is_max)
                and (not can_csr_seg)
                and dtype == "float32"
                and dst_total.sym is None
                and 1 <= int(dst_total.factor) <= 4096
            )
            if use_smem_small_table_sc:
                # Block-SMEM pre-reduction for small static destination tables (e.g.
                # embedding/categorical parameter gradients): eliminates global atomicAdd
                # contention across large dynamic source counts while preserving exact
                # bounds checks inside the grid-stride loop.
                d_table_sz = int(dst_total.factor)
                guarded_bchk = " ".join(
                    b.replace("return;", "{ sc_ok = false; }") for b in bounds_checks
                )
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t src_count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  __shared__ float sm_dst[{d_table_sz}];
  for (int k = threadIdx.x; k < {d_table_sz}; k += 256) sm_dst[k] = 0.0f;
  __syncthreads();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < src_count; idx += stride) {{
    {chr(10).join("    " + p for p in pre_sc)}
    bool sc_ok = true;
    {guarded_bchk}
    if (sc_ok) {{
      const int64_t dst_flat = {dst_flat};
      atomicAdd(sm_dst + dst_flat, {val_sc});
    }}
  }}
  __syncthreads();
  for (int k = threadIdx.x; k < {d_table_sz}; k += 256) {{
    const float v_sm = sm_dst[k];
    if (v_sm != 0.0f) atomicAdd(({dst_ptr_dev}) + k, v_sm);
  }}
}}
""")
            else:
                gs_bchk = [b.replace("return;", "continue;") for b in bounds_checks]
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t src_count,
    const int32_t* __restrict__ d_skip_flag,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < src_count; idx += stride) {{
    {chr(10).join("    " + p for p in pre_sc)}
    {chr(10).join("    " + b for b in gs_bchk)}
    const int64_t dst_flat = {dst_flat};
    {atomic_stmt}
  }}
}}
""")
            if is_max and init_step is not None:
                pre_init: list[str] = []
                tmp_init = [0]
                init_val = _emit_device_read_expr(
                    init_step,
                    "idx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=tmp_init,
                    preamble=pre_init,
                )
                init_kname = f"{prefix}step_{i}_rmax_init"
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {init_kname}(
    int64_t dst_count,
    const int32_t* __restrict__ d_skip_flag,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= dst_count) return;
  {chr(10).join("  " + p for p in pre_init)}
  ({dst_ptr_dev})[idx] = {init_val};
}}
""")
                init_launch = f"""const int init_blks = static_cast<int>((dst_cnt + 255LL) / 256LL);
      {init_kname}<<<init_blks, 256, 0, stream>>>(dst_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            else:
                init_launch = f"cudaMemsetAsync({dst_ptr_host}, 0, static_cast<size_t>(dst_cnt) * sizeof({ty}), stream);"
            src_cnt_expr = (
                f"{src_total.factor}LL"
                if src_total.sym is None
                else f"({src_total.factor}LL * ctx->sym_extents[{sym_ids[src_total.sym]}])"
            )
            dst_cnt_expr = (
                f"{dst_total.factor}LL"
                if dst_total.sym is None
                else f"({dst_total.factor}LL * ctx->sym_extents[{sym_ids[dst_total.sym]}])"
            )
            # Coalesced 32-row x 32-col segmented scatter-add kernel for wide
            # (W >= 16) dynamic scatters: eliminates uncoalesced atomics, handles
            # both sorted (single-dst block reduction -> 32x fewer atomics!) and
            # unsorted/boundary runs (4-row warp-coalesced mini-segments), and runs
            # inside chunked loops with zero full-N CSR scans or fallback launches.
            can_seg_rscatter = (
                (not is_max)
                and dtype == "float32"
                and len(maps) == 1
                and tuple(node.attrs["axes"]) == (0,)
                and src_sym
                and src_sym[0].sym is not None
                and int(src_sym[0].factor) == 1
                and all(d.is_static for d in src_sym[1:])
                and dst_sym
                and dst_sym[0].sym is not None
                and int(dst_sym[0].factor) == 1
                and all(d.is_static for d in dst_sym[1:])
                and dst_sym[0].sym != src_sym[0].sym
                and int(src_total.factor) == int(dst_total.factor)
                and int(src_total.factor) >= 16
            )
            seg_kname = f"{prefix}step_{i}_rscatter_seg"
            seg_launch_code = ""
            if can_seg_rscatter:
                w_seg = int(src_total.factor)
                src_sid_seg = sym_ids[src_sym[0].sym]
                dst_sid_seg = sym_ids[dst_sym[0].sym]
                pre_seg_m: list[str] = []
                tmp_seg_m = [0]
                m_rd_seg = _emit_device_read_expr(
                    maps[0],
                    "e_ld",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=tmp_seg_m,
                    preamble=pre_seg_m,
                )
                pre_seg_v: list[str] = []
                tmp_seg_v = [0]
                val_seg = _emit_device_read_expr(
                    src_step,
                    "idx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=tmp_seg_v,
                    preamble=pre_seg_v,
                )
                pre_seg_m_code = "\n    ".join(pre_seg_m)
                pre_seg_v_code = "\n      ".join(pre_seg_v)
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {seg_kname}(
    int64_t n_edges,
    int64_t n_dst_rows,
    const int32_t* __restrict__ d_skip_flag,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  constexpr int64_t kW = {w_seg}LL;
  __shared__ int64_t sm_dst[32];
  __shared__ float sm_red[8][33];
  __shared__ int sm_single;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t e_stride = static_cast<int64_t>(gridDim.x) * 32LL;
  const bool multi_col_loop = (gridDim.y == 1u);
  const int64_t c0_blk = static_cast<int64_t>(blockIdx.y) * 32LL;
  for (int64_t e_base = static_cast<int64_t>(blockIdx.x) * 32LL; e_base < n_edges; e_base += e_stride) {{
    const int n_e = static_cast<int>((n_edges - e_base < 32LL) ? (n_edges - e_base) : 32LL);
    if (tid < 32) {{
      int64_t d_ld = -1LL;
      if (tid < n_e) {{
        const int64_t e_ld = e_base + tid;
        {pre_seg_m_code}
        d_ld = {m_rd_seg};
      }}
      sm_dst[tid] = d_ld;
      const int64_t d0_w = __shfl_sync(0xffffffffu, d_ld, 0);
      const bool ok_w = (tid >= n_e) || (d_ld == d0_w);
      const bool single_dst = (d0_w >= 0LL && d0_w < n_dst_rows) && (__all_sync(0xffffffffu, ok_w) != 0);
      if (tid == 0) sm_single = single_dst ? 1 : 0;
    }}
    __syncthreads();
    if (sm_single) {{
      const int64_t d0 = sm_dst[0];
      const int64_t c_end = multi_col_loop ? kW : (c0_blk + 32LL);
      for (int64_t c0 = multi_col_loop ? 0LL : c0_blk; c0 < c_end; c0 += 32LL) {{
        const int64_t col = c0 + lane;
        const bool col_ok = (col < kW);
        float acc = 0.0f;
        if (col_ok) {{
          for (int r = warp_id; r < n_e; r += 8) {{
            const int64_t idx = (e_base + r) * kW + col;
            {pre_seg_v_code}
            acc += {val_seg};
          }}
        }}
        sm_red[warp_id][lane] = acc;
        __syncthreads();
        if (warp_id == 0 && col_ok) {{
          float sum = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane]
                    + sm_red[4][lane] + sm_red[5][lane] + sm_red[6][lane] + sm_red[7][lane];
          atomicAdd(({dst_ptr_dev}) + d0 * kW + col, sum);
        }}
        if (c0 + 32LL < c_end) __syncthreads();
      }}
    }} else {{
      const int r_beg = warp_id * 4;
      const int r_end = (r_beg + 4 < n_e) ? (r_beg + 4) : n_e;
      const int64_t c_end = multi_col_loop ? kW : (c0_blk + 32LL);
      if (multi_col_loop) {{
        // Unsorted multi-strip scatter: reuse sm_dst[r] across all 32-lane column
        // strips (eliminates gridDim.y redundant index loads and barriers).
        for (int r = r_beg; r < r_end; ++r) {{
          const int64_t d = sm_dst[r];
          if (d < 0LL || d >= n_dst_rows) continue;
          const int64_t e_row = (e_base + r) * kW;
          float* const dst_row = ({dst_ptr_dev}) + d * kW;
          for (int64_t col = lane; col < kW; col += 32LL) {{
            const int64_t idx = e_row + col;
            {pre_seg_v_code}
            atomicAdd(dst_row + col, {val_seg});
          }}
        }}
      }} else {{
        const int64_t col = c0_blk + lane;
        if (col < kW) {{
          int64_t cur_d = -1LL;
          float acc = 0.0f;
          for (int r = r_beg; r < r_end; ++r) {{
            const int64_t d = sm_dst[r];
            if (d < 0LL || d >= n_dst_rows) continue;
            const int64_t idx = (e_base + r) * kW + col;
            {pre_seg_v_code}
            const float v_e = {val_seg};
            if (d == cur_d) {{
              acc += v_e;
            }} else {{
              if (cur_d >= 0LL) atomicAdd(({dst_ptr_dev}) + cur_d * kW + col, acc);
              cur_d = d;
              acc = v_e;
            }}
          }}
          if (cur_d >= 0LL) atomicAdd(({dst_ptr_dev}) + cur_d * kW + col, acc);
        }}
      }}
    }}
    if (e_base + e_stride < n_edges) __syncthreads();
  }}
}}
""")
                seg_ny_full = (w_seg + 31) // 32
                seg_gy_expr = (
                    f"(n_seg_e >= 2048LL ? 1u : {seg_ny_full}u)"
                    if (w_seg >= 64 and (w_seg % 32) == 0)
                    else f"{seg_ny_full}u"
                )
                seg_launch_code = (
                    f"      const int64_t n_seg_e = ctx->sym_extents[{src_sid_seg}];\n"
                    f"      const int64_t n_seg_d = ctx->sym_extents[{dst_sid_seg}];\n"
                    f"      if (n_seg_e > 0 && n_seg_d > 0) {{\n"
                    f"        dim3 grid_seg(static_cast<unsigned int>((n_seg_e + 31LL) / 32LL), {seg_gy_expr});\n"
                    f"        {seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                    f"      }}"
                )
                seg_launch_skip_code = (
                    f"      const int64_t n_seg_e = ctx->sym_extents[{src_sid_seg}];\n"
                    f"      const int64_t n_seg_d = ctx->sym_extents[{dst_sid_seg}];\n"
                    f"      if (n_seg_e > 0 && n_seg_d > 0) {{\n"
                    f"        const unsigned int gx_skip = std::min<unsigned int>(static_cast<unsigned int>((n_seg_e + 31LL) / 32LL), static_cast<unsigned int>(std::max(64, ctx->sm_count)));\n"
                    f"        dim3 grid_seg(gx_skip, {(w_seg + 31) // 32}u);\n"
                    f"        {seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                    f"      }}"
                )
            if can_csr_seg:
                can_auto_csr_step = (
                    dst_idx_in_step is not None and dst_idx_in_step in dyn_slot_id
                )
                if can_auto_csr_step:
                    uses_auto_csr = True
                    auto_csr_dst_idx_slot = dyn_slot_id[dst_idx_in_step]
                w_sc = int(src_total.factor)
                pre_csr_val: list[str] = []
                tmp_csr = [0]
                val_csr = _emit_device_read_expr(
                    src_step,
                    "idx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=tmp_csr,
                    preamble=pre_csr_val,
                )
                if is_max and init_step is not None:
                    pre_csr_init: list[str] = []
                    tmp_ci = [0]
                    csr_init_val = _emit_device_read_expr(
                        init_step,
                        "tid",
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=None,
                        node_var=None,
                        node_sym=None,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=tmp_ci,
                        preamble=pre_csr_init,
                    )
                    csr_init_block = "\n  ".join(
                        [*pre_csr_init, f"{ty} acc = {csr_init_val};"]
                    )
                    csr_upd = (
                        f"const {ty} v_csr = {val_csr}; if (v_csr > acc) acc = v_csr;"
                    )
                else:
                    csr_init_block = f"{ty} acc = {_zero(dtype)};"
                    csr_upd = f"acc += ({val_csr});"
                csr_kname = f"{kname}_csr"
                use_warp_csr_sc = 1 <= w_sc <= 8
                can_vec4_csr = False
                can_vec2_csr = False
                can_f32_vec4_csr = False
                if use_warp_csr_sc:
                    k_sub_w = 32 // w_sc
                    k_active = k_sub_w * w_sc
                    # Exact O(ceil(log2(kSubW))) warp-shuffle tree across edge groups 0..kSubW-1
                    shfl_lines: list[str] = []
                    rem_g = k_sub_w
                    while rem_g > 1:
                        stride_g = (rem_g + 1) // 2
                        active_recv = rem_g - stride_g
                        shfl_op = (
                            "if (v_sh > acc) acc = v_sh;" if is_max else "acc += v_sh;"
                        )
                        shfl_lines.append(
                            f"  {{ const {ty} v_sh = __shfl_down_sync(0xffffffffu, acc, {stride_g * w_sc});"
                            f" if (eg < {active_recv}) {{ {shfl_op} }} }}"
                        )
                        rem_g = stride_g
                    col_expr = "0" if w_sc == 1 else f"(lane % {w_sc})"
                    eg_expr = "lane" if w_sc == 1 else f"(lane / {w_sc})"
                    lane_guard = "" if k_active == 32 else f"if (lane < {k_active}) "
                    warp_store_accum = (
                        f"const {ty} _cur = ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane];"
                        f" if (acc > _cur) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = acc;"
                        if is_max
                        else f"({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] += acc;"
                    )
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp_in_blk;
  if (row >= n_nodes) return;
  const int col = {col_expr};
  const int eg = {eg_expr};
  const int64_t tid = static_cast<int64_t>(row) * kW + col;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  {csr_init_block}
  {lane_guard}for (int32_t e = beg + eg; e < end; e += {k_sub_w}) {{
    const int64_t idx = static_cast<int64_t>(e) * kW + col;
    {chr(10).join("    " + p for p in pre_csr_val)}
    {csr_upd}
  }}
{chr(10).join(shfl_lines)}
  if (lane < {w_sc}) {{
    if (accum_only) {{ {warp_store_accum} }}
    else ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = acc;
  }}
}}
""")
                else:
                    # Hoist loop-invariant axis-1 concat dispatch outside the edge loop
                    # so inner CSR accumulation avoids 64-bit div/mod and per-edge branching.
                    src_nd_csr = plan.steps[src_step].node
                    hoisted_concat_branches: (
                        list[tuple[int, int, str, int, bool]] | None
                    ) = None
                    if (
                        not is_max
                        and src_nd_csr.op == "concat"
                        and len(sym_shapes[src_step]) == 2
                        and int(src_nd_csr.attrs.get("axis", -1)) in (1, -1)
                    ):
                        c_branches: list[tuple[int, int, str, int, bool]] = []
                        c_off = 0
                        c_ok = True
                        for ch_c in plan.steps[src_step].inputs:
                            ch_b = ch_c
                            while (
                                plan.steps[ch_b].virtual
                                and plan.steps[ch_b].node.op
                                in ("reshape", "stop_gradient")
                                and len(plan.steps[ch_b].inputs) == 1
                            ):
                                ch_b = plan.steps[ch_b].inputs[0]
                            ch_s = sym_shapes[ch_c]
                            if (
                                ch_b not in dyn_slot_id
                                or plan.steps[ch_b].virtual
                                or len(ch_s) not in (1, 2)
                                or plan.steps[ch_b].node.spec.dtype != dtype
                                or _sym_product(sym_shapes[ch_b]) != _sym_product(ch_s)
                            ):
                                c_ok = False
                                break
                            ch_w = 1 if len(ch_s) == 1 else int(ch_s[1].factor)
                            if ch_w <= 0:
                                c_ok = False
                                break
                            ch_lowp = (ch_b in fp16_dyn_steps) and (dtype == "float32")
                            c_branches.append(
                                (
                                    c_off,
                                    c_off + ch_w,
                                    f"dyn_off_{dyn_slot_id[ch_b]}",
                                    ch_w,
                                    ch_lowp,
                                )
                            )
                            c_off += ch_w
                        if c_ok and c_off == w_sc and c_branches:
                            hoisted_concat_branches = c_branches

                    def _emit_csr_edge_loop(
                        eg_start: str, eg_step: str, indent: str = "  "
                    ) -> str:
                        if hoisted_concat_branches is not None:
                            lines_c: list[str] = []
                            for b_idx, (
                                c_lo,
                                c_hi,
                                d_off_v,
                                ch_w,
                                ch_lowp,
                            ) in enumerate(hoisted_concat_branches):
                                kw = "if" if b_idx == 0 else "else if"
                                lines_c.append(f"{indent}{kw} (col < {c_hi}LL) {{")
                                c_loc = "col" if c_lo == 0 else f"(col - {c_lo}LL)"
                                if ch_lowp:
                                    lines_c.append(
                                        f"{indent}  const {lowp_ty}* __restrict__ sp = reinterpret_cast<const {lowp_ty}*>(dyn_arena + {d_off_v}) + {c_loc};"
                                    )
                                    lines_c.append(
                                        f"{indent}  for (int32_t e = beg + {eg_start}; e < end; e += {eg_step}) acc += {lowp_1_to_f}(sp[static_cast<int64_t>(e) * {ch_w}LL]);"
                                    )
                                else:
                                    lines_c.append(
                                        f"{indent}  const {ty}* __restrict__ sp = reinterpret_cast<const {ty}*>(dyn_arena + {d_off_v}) + {c_loc};"
                                    )
                                    lines_c.append(
                                        f"{indent}  for (int32_t e = beg + {eg_start}; e < end; e += {eg_step}) acc += sp[static_cast<int64_t>(e) * {ch_w}LL];"
                                    )
                                lines_c.append(f"{indent}}}")
                            return "\n".join(lines_c)
                        inner = "\n".join(f"{indent}  {p}" for p in pre_csr_val)
                        return (
                            f"{indent}for (int32_t e = beg + {eg_start}; e < end; e += {eg_step}) {{\n"
                            f"{indent}  const int64_t idx = static_cast<int64_t>(e) * kW + col;\n"
                            f"{inner}\n"
                            f"{indent}  {csr_upd}\n"
                            f"{indent}}}"
                        )

                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n_nodes) * kW;
  if (tid >= total) return;
  const int32_t row = static_cast<int32_t>(tid / kW);
  const int64_t col = tid - static_cast<int64_t>(row) * kW;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  {csr_init_block}
{_emit_csr_edge_loop("0", "1", "  ")}
  if (accum_only) {{ {f"const {ty} _cur = ({dst_ptr_dev})[tid]; if (acc > _cur) ({dst_ptr_dev})[tid] = acc;" if is_max else f"({dst_ptr_dev})[tid] += acc;"} }}
  else ({dst_ptr_dev})[tid] = acc;
}}
""")
                    # Unwrap zero-copy virtual reshape/stop_gradient views so
                    # contiguous BF16/FP16 or FP32 buffers (e.g. `(E, 4, 32) -> (E, 128)`)
                    # qualify for lock-free vectorized `uint2`/`float4` CSR reduction.
                    src_csr_base = src_step
                    while (
                        plan.steps[src_csr_base].virtual
                        and plan.steps[src_csr_base].node.op
                        in ("reshape", "stop_gradient")
                        and len(plan.steps[src_csr_base].inputs) == 1
                    ):
                        src_csr_base = plan.steps[src_csr_base].inputs[0]
                    src_csr_flat_ok = (
                        (not is_max)
                        and dtype == "float32"
                        and (not plan.steps[src_csr_base].virtual)
                        and (src_csr_base in dyn_slot_id)
                        and (plan.steps[src_csr_base].node.spec.dtype == "float32")
                        and (_sym_product(sym_shapes[src_csr_base]) == src_total)
                    )
                    can_vec4_csr = (
                        src_csr_flat_ok
                        and (src_csr_base in fp16_dyn_steps)
                        and (w_sc >= 128)
                        and (w_sc % 4 == 0)
                    )
                    can_vec2_csr = (
                        (not can_vec4_csr)
                        and src_csr_flat_ok
                        and (src_csr_base in fp16_dyn_steps)
                        and (w_sc >= 32)
                        and (w_sc % 2 == 0)
                    )
                    can_f32_vec4_csr = (
                        (not can_vec4_csr)
                        and (not can_vec2_csr)
                        and src_csr_flat_ok
                        and (src_csr_base not in fp16_dyn_steps)
                        and (w_sc >= 32)
                        and (w_sc % 4 == 0)
                    )
                    lowp2_ty_vc = "__nv_bfloat162" if use_bf16_gemm else "__half2"
                    lowp2_f2_vc = (
                        "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
                    )
                    if can_vec4_csr:
                        csr_v4_kname = f"{csr_kname}_v4"
                        kw4_sc = w_sc // 4
                        src_sl_v4 = dyn_slot_id[src_csr_base]
                        if kw4_sc <= 256:
                            # 1-row-per-block warp-uniform launch: eliminates
                            # 64-bit `tid / kW4` division and cross-row warp
                            # divergence while quadrupling active blocks per
                            # chunk on wide GPUs.
                            v4_threads = max(32, ((kw4_sc + 31) // 32) * 32)
                            kernel_defs.append(f"""
__global__ void __launch_bounds__({v4_threads}) {csr_v4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int64_t col4 = static_cast<int64_t>(threadIdx.x);
  if (row >= n_nodes || col4 >= kW4) return;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const int64_t tid = static_cast<int64_t>(row) * kW4 + col4;
  const uint2* __restrict__ sp = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{src_sl_v4}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const uint2 u = __ldg(sp + static_cast<int64_t>(e) * kW4);
    const float2 f0 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.x));
    const float2 f1 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.y));
    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
  }}
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
                            csr_wide_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                            csr_wide_chunk_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                        else:
                            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_v4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (tid >= total4) return;
  const int32_t row = static_cast<int32_t>(tid / kW4);
  const int64_t col4 = tid - static_cast<int64_t>(row) * kW4;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const uint2* __restrict__ sp = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{src_sl_v4}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const uint2 u = __ldg(sp + static_cast<int64_t>(e) * kW4);
    const float2 f0 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.x));
    const float2 f1 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.y));
    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
  }}
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
                            csr_wide_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                            csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                    elif can_vec2_csr:
                        csr_v2_kname = f"{csr_kname}_v2"
                        kw2_sc = w_sc // 2
                        src_sl_v2 = dyn_slot_id[src_csr_base]
                        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_v2_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW2 = {kw2_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total2 = static_cast<int64_t>(n_nodes) * kW2;
  if (tid >= total2) return;
  const int32_t row = static_cast<int32_t>(tid / kW2);
  const int64_t col2 = tid - static_cast<int64_t>(row) * kW2;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const uint32_t* __restrict__ sp = reinterpret_cast<const uint32_t*>(dyn_arena + dyn_off_{src_sl_v2}) + col2;
  float a0 = 0.0f, a1 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const uint32_t u = __ldg(sp + static_cast<int64_t>(e) * kW2);
    const float2 f0 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u));
    a0 += f0.x; a1 += f0.y;
  }}
  float2* __restrict__ dp = reinterpret_cast<float2*>({dst_ptr_dev});
  if (accum_only) {{
    float2 cur = dp[tid];
    cur.x += a0; cur.y += a1;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float2(a0, a1);
  }}
}}
""")
                        csr_wide_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw2_sc}LL + 255LL) / 256LL);
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw2_sc}LL + 255LL) / 256LL);
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                    elif can_f32_vec4_csr:
                        csr_f4_kname = f"{csr_kname}_f4"
                        kw4_sc = w_sc // 4
                        src_sl_f4 = dyn_slot_id[src_csr_base]
                        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_f4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (tid >= total4) return;
  const int32_t row = static_cast<int32_t>(tid / kW4);
  const int64_t col4 = tid - static_cast<int64_t>(row) * kW4;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const float4* __restrict__ sp = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{src_sl_f4}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const float4 v = __ldg(sp + static_cast<int64_t>(e) * kW4);
    a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
  }}
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
                        csr_wide_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                    else:
                        csr_wide_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""

                    use_sm_row_csr = (not is_max) and (9 <= w_sc <= 128)
                    if use_sm_row_csr:
                        k_sub_sm = 256 // w_sc
                        k_act_sm = k_sub_sm * w_sc
                        csr_sm_kname = f"{csr_kname}_sm"
                        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_sm_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  constexpr int kSub = {k_sub_sm};
  __shared__ {ty} sm_acc[{k_act_sm}];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_nodes) return;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const int tid_b = threadIdx.x;
  if (tid_b < {k_act_sm}) {{
    const int eg = tid_b / {w_sc};
    const int64_t col = static_cast<int64_t>(tid_b - eg * {w_sc});
    {ty} acc = {_zero(dtype)};
{_emit_csr_edge_loop("eg", "kSub", "    ")}
    sm_acc[tid_b] = acc;
  }}
  __syncthreads();
  if (tid_b < {w_sc}) {{
    {ty} sum = sm_acc[tid_b];
#pragma unroll
    for (int g = 1; g < kSub; ++g) sum += sm_acc[g * {w_sc} + tid_b];
    if (accum_only) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + tid_b] += sum;
    else ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + tid_b] = sum;
  }}
}}
""")
                        csr_launch_block = f"""if (n_csr_nodes <= 512) {{
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }} else {{
        {csr_wide_launch}
      }}"""
                        csr_chunk_launch_block = f"""if (n_csr_nodes <= 512) {{
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }} else {{
        {csr_wide_chunk_launch}
      }}"""
                    else:
                        csr_launch_block = csr_wide_launch
                        csr_chunk_launch_block = csr_wide_chunk_launch
                if use_warp_csr_sc:
                    csr_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                    csr_chunk_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                n_sid_csr = sym_ids["N"]
                sc_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                sc_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys(dep_roots),
                    }
                )
                if can_auto_csr_step:
                    if is_max and init_step is not None:
                        auto_zero_call = (
                            f"const int init_blks = static_cast<int>((dst_cnt + 255LL) / 256LL); "
                            f"{init_kname}<<<init_blks, 256, 0, stream>>>(dst_cnt, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"
                        )
                    else:
                        auto_zero_call = (
                            f"{prefix}auto_csr_zero_if_invalid_f32<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>({dst_ptr_host}, dst_cnt, d_rval_csr);"
                            if dtype == "float32"
                            else f"{prefix}auto_csr_zero_if_invalid_f64<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>({dst_ptr_host}, dst_cnt, d_rval_csr);"
                        )
                    csr_fallback_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    if (dst_cnt > 0 && n_csr_nodes > 0) {{
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      {csr_launch_block}
      if (!has_ext_csr) {{
        {auto_zero_call}
        const int64_t src_cnt = {src_cnt_expr};
        if (src_cnt > 0) {{
          const int blks = std::min<int>(static_cast<int>((src_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4));
          {kname}<<<blks, 256, 0, stream>>>(src_cnt, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
        }}
      }}
    }}
  }}"""
                else:
                    csr_fallback_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    if (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes) {{
      if (dst_cnt > 0) {{
        const int32_t* d_rptr_csr = ctx->csr.d_row_ptr;
        const int32_t* d_rval_csr = nullptr;
        {csr_launch_block}
      }}
    }} else {{
      if (dst_cnt > 0) {{
        {init_launch}
      }}
      const int64_t src_cnt = {src_cnt_expr};
      if (src_cnt > 0 && dst_cnt > 0) {{
        const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
        {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
                sc_chunk_ok = (
                    src_total.sym is not None and dst_total.sym != src_total.sym
                )
                sc_pre_zero = (
                    f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                    f"    if (dst_cnt > 0) {{\n      {init_launch}\n    }}\n  }}"
                    if sc_chunk_ok
                    else ""
                )
                if (
                    sc_chunk_ok
                    and can_seg_rscatter
                    and can_auto_csr_step
                    and (not use_warp_csr_sc)
                    and (
                        can_vec4_csr
                        or can_vec2_csr
                        or can_f32_vec4_csr
                        or (hoisted_concat_branches is not None)
                    )
                ):
                    sc_chunk_body = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    if (dst_cnt > 0 && n_csr_nodes >= 512) {{
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      {csr_chunk_launch_block}
      if (!has_ext_csr) {{
{seg_launch_skip_code}
      }}
    }} else if (dst_cnt > 0) {{
{seg_launch_code}
    }}
  }}"""
                elif sc_chunk_ok and can_seg_rscatter:
                    sc_chunk_body = f"  {{\n{seg_launch_code}\n  }}"
                elif sc_chunk_ok and can_auto_csr_step:
                    sc_chunk_body = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    if (dst_cnt > 0 && n_csr_nodes > 0) {{
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      {csr_chunk_launch_block}
      if (!has_ext_csr) {{
        const int64_t src_cnt = {src_cnt_expr};
        if (src_cnt > 0) {{
          const int blks = std::min<int>(static_cast<int>((src_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4));
          {kname}<<<blks, 256, 0, stream>>>(src_cnt, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
        }}
      }}
    }}
  }}"""
                elif sc_chunk_ok:
                    sc_chunk_body = (
                        f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                        f"    const int64_t src_cnt = {src_cnt_expr};\n"
                        f"    if (src_cnt > 0 && dst_cnt > 0) {{\n"
                        f"      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);\n"
                        f"      {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                        f"    }}\n  }}"
                    )
                else:
                    sc_chunk_body = ""
                _add_eval(
                    csr_fallback_stmt,
                    i,
                    i,
                    sc_w,
                    sc_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=src_total.sym if sc_chunk_ok else None,
                    chunk_kind="accum" if sc_chunk_ok else "none",
                    pre_zero_stmt=sc_pre_zero,
                    chunk_stmt=sc_chunk_body,
                )
            else:
                sc_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                sc_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys(dep_roots),
                    }
                )
                if use_smem_small_table_sc:
                    sc_launch_code = f"""      int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      if (blks > 256) blks = 256;
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                elif can_seg_rscatter:
                    sc_launch_code = seg_launch_code
                else:
                    sc_launch_code = f"""      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                sc_chunk_ok2 = (
                    src_total.sym is not None and dst_total.sym != src_total.sym
                )
                sc_pre_zero2 = (
                    f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                    f"    if (dst_cnt > 0) {{\n      {init_launch}\n    }}\n  }}"
                    if sc_chunk_ok2
                    else ""
                )
                sc_chunk_body2 = (
                    f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                    f"    const int64_t src_cnt = {src_cnt_expr};\n"
                    f"    if (src_cnt > 0 && dst_cnt > 0) {{\n{sc_launch_code}\n    }}\n  }}"
                    if sc_chunk_ok2
                    else ""
                )
                _add_eval(
                    f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    if (dst_cnt > 0) {{
      {init_launch}
    }}
    const int64_t src_cnt = {src_cnt_expr};
    if (src_cnt > 0 && dst_cnt > 0) {{
{sc_launch_code}
    }}
  }}""",
                    i,
                    i,
                    sc_w,
                    sc_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=src_total.sym if sc_chunk_ok2 else None,
                    chunk_kind="accum" if sc_chunk_ok2 else "none",
                    pre_zero_stmt=sc_pre_zero2,
                    chunk_stmt=sc_chunk_body2,
                )
            continue

        # DFT-style warp/block-cooperative reduction for standalone reduce steps with
        # large static reduction extents (red_end >= 32), avoiding 1-thread serial loops
        # that starve GPU SMs when output count is small (e.g. N=384, red_end=1024).
        is_node_inv = i in node_invariant_widths
        is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])
        if (
            node.op == "reduce"
            and node.attrs.get("operation", "sum") == "sum"
            and dtype in ("float32", "float64")
            and not is_node_inv
            and not is_load_time
        ):
            child_r = step.inputs[0]
            src_s_r = sym_shapes[child_r]
            red_axes_r = tuple(node.attrs["axes"])
            red_shape_r = tuple(src_s_r[ax] for ax in red_axes_r)
            red_dim_r = _sym_product(red_shape_r)
            if (red_dim_r.is_static and int(red_dim_r.factor) >= 32) or (
                not red_dim_r.is_static and i not in fp16_dyn_steps
            ):
                ext_slots_r: set[int] = set()
                if i in dyn_slot_id:
                    ext_slots_r.add(dyn_slot_id[i])
                for d in (i, *_collect_virtual_deps(plan, i)):
                    for ch in plan.steps[d].inputs:
                        if ch in dyn_slot_id:
                            ext_slots_r.add(dyn_slot_id[ch])
                sorted_sl = sorted(ext_slots_r)
                sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
                sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
                sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
                sym_args = "".join(
                    f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                )
                out_c_r = [
                    _cuda_sym_coord("idx", sym_shapes[i], ax, sym_ids)
                    for ax in range(len(sym_shapes[i]))
                ]
                red_c_r = [
                    _cuda_sym_coord("red_r", red_shape_r, ax, sym_ids)
                    for ax in range(len(red_shape_r))
                ]
                red_set_r = set(red_axes_r)
                src_c_r: list[str] = []
                d_pos = r_pos = 0
                for ax in range(len(src_s_r)):
                    if ax in red_set_r:
                        src_c_r.append(red_c_r[r_pos])
                        r_pos += 1
                    else:
                        src_c_r.append(out_c_r[d_pos])
                        d_pos += 1
                sub_pre_r: list[str] = []
                contrib_r = _emit_device_read_expr(
                    child_r,
                    _cuda_sym_flat(src_c_r, src_s_r, sym_ids),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=[0],
                    preamble=sub_pre_r,
                )
                acc_dt_r = _accumulation_dtype(plan, i)
                acc_ty_r = _ctype(acc_dt_r)
                kname_r = f"{prefix}step_{i}_coop_red"
                if i in dyn_slot_id and i in fp16_dyn_steps and dtype == "float32":
                    out_store_r = f"reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {lowp_f_to_1}({_cuda_cast('acc', acc_dt_r, dtype)});"
                elif i in dyn_slot_id:
                    out_store_r = f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {_cuda_cast('acc', acc_dt_r, dtype)};"
                else:
                    out_store_r = f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)[idx] = {_cuda_cast('acc', acc_dt_r, dtype)};"
                cnt_expr = (
                    f"{total_sym.factor}LL"
                    if total_sym.sym is None
                    else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
                )
                if not red_dim_r.is_static:
                    # 2D block-cooperative parallel reduction over a dynamic axis (e.g.
                    # bias/norm gradients dL/db = sum_{e=0}^{E-1} dY[e, c]).
                    assert red_dim_r.sym is not None
                    red_end_host = (
                        f"ctx->sym_extents[{sym_ids[red_dim_r.sym]}]"
                        if red_dim_r.factor == 1
                        else f"({red_dim_r.factor}LL * ctx->sym_extents[{sym_ids[red_dim_r.sym]}])"
                    )
                    out_ptr_host_r = (
                        f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                        if i in dyn_slot_id
                        else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
                    )
                    out_ptr_dev_r = (
                        f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
                        if i in dyn_slot_id
                        else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
                    )
                    # When reducing a contiguous leading prefix of axes into a static
                    # contiguous trailing slice W >= 8, map threadIdx.x across W for
                    # 100% coalesced HBM loads and direct linear addressing (red_r * W + idx).
                    is_outer_prefix_red = (
                        red_axes_r == tuple(range(len(red_axes_r)))
                        and total_sym.is_static
                        and int(total_sym.factor) >= 8
                    )
                    if is_outer_prefix_red:
                        w_out_r = int(total_sym.factor)
                        sub_pre_co: list[str] = []
                        contrib_co = _emit_device_read_expr(
                            child_r,
                            f"((red_r) * ({w_out_r}LL) + (idx))",
                            plan=plan,
                            sym_shapes=sym_shapes,
                            sym_ids=sym_ids,
                            uniform_constants=uniform_constants,
                            static_offsets=static_offsets,
                            table_offsets=table_offsets,
                            mutable_static_steps=mutable_static_steps,
                            dyn_slot_id=dyn_slot_id,
                            smem_offsets=None,
                            node_var=None,
                            node_sym=None,
                            node_invariant_widths=node_invariant_widths,
                            fp16_dyn_steps=frozenset(fp16_dyn_steps),
                            lowp_is_bf16=use_bf16_gemm,
                            tmp_counter=[0],
                            preamble=sub_pre_co,
                        )
                        bx_r = (
                            32
                            if w_out_r <= 32
                            else (
                                64
                                if w_out_r <= 64
                                else (128 if w_out_r <= 128 else 256)
                            )
                        )
                        by_r = 256 // bx_r
                        if by_r > 1:
                            epilogue_co = f"""  __shared__ {acc_ty_r} sm_c[{by_r}][{bx_r}];
  sm_c[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && idx < count) {{
    {acc_ty_r} sum = sm_c[0][tx];
#pragma unroll
    for (int r = 1; r < {by_r}; ++r) sum += sm_c[r][tx];
    const {ty} out_v = {_cuda_cast("sum", acc_dt_r, dtype)};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_r})[idx] = out_v;
    else atomicAdd({out_ptr_dev_r} + idx, out_v);
  }}"""
                        else:
                            epilogue_co = f"""  if (idx < count) {{
    const {ty} out_v = {_cuda_cast("acc", acc_dt_r, dtype)};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_r})[idx] = out_v;
    else atomicAdd({out_ptr_dev_r} + idx, out_v);
  }}"""
                        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    int64_t red_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * {bx_r}LL + tx;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  if (idx < count) {{
    const int64_t stride = static_cast<int64_t>(gridDim.y) * {by_r}LL;
    for (int64_t red_r = static_cast<int64_t>(blockIdx.y) * {by_r}LL + ty; red_r < red_end; red_r += stride) {{
      {chr(10).join("      " + p for p in sub_pre_co)}
      acc += {_cuda_cast(contrib_co, dtype, acc_dt_r)};
    }}
  }}
{epilogue_co}
}}
""")
                        gx_r = (w_out_r + bx_r - 1) // bx_r
                        tile_div_r = max(1, by_r * 32)
                        cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0) {{
      if (red_end <= 0) {{
        cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
      }} else {{
        int k_tiles = static_cast<int>((red_end + {tile_div_r - 1}LL) / {tile_div_r}LL);
        if (k_tiles < 1) k_tiles = 1;
        if (k_tiles > 256) k_tiles = 256;
        if (k_tiles > 1) {{
          cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
        }}
        dim3 grid_r({gx_r}u, static_cast<unsigned int>(k_tiles));
        dim3 blk_r({bx_r}u, {by_r}u);
        {kname_r}<<<grid_r, blk_r, 0, stream>>>(cnt, red_end, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
                        cr_chunk_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0 && red_end > 0) {{
      int k_tiles = static_cast<int>((red_end + {tile_div_r - 1}LL) / {tile_div_r}LL);
      if (k_tiles < 1) k_tiles = 1;
      if (k_tiles > 256) k_tiles = 256;
      dim3 grid_r({gx_r}u, static_cast<unsigned int>(k_tiles));
      dim3 blk_r({bx_r}u, {by_r}u);
      {kname_r}<<<grid_r, blk_r, 0, stream>>>(cnt, red_end, 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                    else:
                        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    int64_t red_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= count) return;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  const int64_t stride = static_cast<int64_t>(gridDim.y) * 256LL;
  for (int64_t red_r = static_cast<int64_t>(blockIdx.y) * 256LL + threadIdx.x; red_r < red_end; red_r += stride) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ {acc_ty_r} sm_w[8];
  if ((threadIdx.x & 31) == 0) sm_w[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {{
    acc = sm_w[threadIdx.x];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffu, acc, off);
    if (threadIdx.x == 0) {{
      const {ty} out_v = {_cuda_cast("acc", acc_dt_r, dtype)};
      if (!accum_only && gridDim.y == 1) ({out_ptr_dev_r})[idx] = out_v;
      else atomicAdd({out_ptr_dev_r} + idx, out_v);
    }}
  }}
}}
""")
                        cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0) {{
      if (red_end <= 0) {{
        cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
      }} else {{
        int k_tiles = static_cast<int>((red_end + 1023LL) / 1024LL);
        if (k_tiles < 1) k_tiles = 1;
        if (k_tiles > 64) k_tiles = 64;
        if (k_tiles > 1) {{
          cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
        }}
        dim3 grid_r(static_cast<unsigned int>(cnt), static_cast<unsigned int>(k_tiles));
        {kname_r}<<<grid_r, 256, 0, stream>>>(cnt, red_end, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
                        cr_chunk_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0 && red_end > 0) {{
      int k_tiles = static_cast<int>((red_end + 1023LL) / 1024LL);
      if (k_tiles < 1) k_tiles = 1;
      if (k_tiles > 64) k_tiles = 64;
      dim3 grid_r(static_cast<unsigned int>(cnt), static_cast<unsigned int>(k_tiles));
      {kname_r}<<<grid_r, 256, 0, stream>>>(cnt, red_end, 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                elif int(red_dim_r.factor) >= 512:
                    red_end_val = int(red_dim_r.factor)
                    # 1 block (128 threads = 4 warps) per output element.
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(128) {kname_r}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= count) return;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  for (int64_t red_r = threadIdx.x; red_r < {red_end_val}LL; red_r += 128LL) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ {acc_ty_r} sm_w[4];
  if ((threadIdx.x & 31) == 0) sm_w[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 4) {{
    acc = sm_w[threadIdx.x];
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) acc += __shfl_down_sync(0xfu, acc, off);
    if (threadIdx.x == 0) {{
      {out_store_r}
    }}
  }}
}}
""")
                    cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      {kname_r}<<<static_cast<int>(cnt), 128, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                else:
                    red_end_val = int(red_dim_r.factor)
                    # 1 warp (32 threads) per output element, 8 outputs per 256-thread block.
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
  if (idx >= count) return;
  const int lane = threadIdx.x & 31;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  for (int64_t red_r = lane; red_r < {red_end_val}LL; red_r += 32LL) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) {{
    {out_store_r}
  }}
}}
""")
                    cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + 7LL) / 8LL);
      {kname_r}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                if i in topo_invariant_steps:
                    topo_eval_stmts.append(cr_stmt)
                else:
                    cr_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                    cr_r = tuple(
                        {
                            *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                            *_static_read_keys((i,)),
                        }
                    )
                    cr_chunk_ok = (
                        (not red_dim_r.is_static)
                        and (i not in dyn_slot_id)
                        and (red_dim_r.sym is not None)
                    )
                    cr_pre_zero = (
                        f"  {{ const int64_t cnt = {cnt_expr}; if (cnt > 0) cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream); }}"
                        if cr_chunk_ok
                        else ""
                    )
                    _add_eval(
                        cr_stmt,
                        i,
                        i,
                        cr_w,
                        cr_r,
                        force_lane0=(i not in dyn_slot_id),
                        chunk_sym=(
                            red_dim_r.sym
                            if cr_chunk_ok
                            else (
                                total_sym.sym
                                if (
                                    red_dim_r.is_static
                                    and total_sym.sym is not None
                                    and i in dyn_slot_id
                                )
                                else None
                            )
                        ),
                        chunk_kind=(
                            "accum"
                            if cr_chunk_ok
                            else (
                                "normal"
                                if (
                                    red_dim_r.is_static
                                    and total_sym.sym is not None
                                    and i in dyn_slot_id
                                )
                                else "none"
                            )
                        ),
                        pre_zero_stmt=cr_pre_zero,
                        chunk_stmt=cr_chunk_stmt if cr_chunk_ok else "",
                    )
                continue

        # General standalone 1D kernel for any remaining TensorIR primitive.
        # Parallel 2D dynamic-K contraction for standalone non-GEMM einsums (e.g.
        # rank-1 vector-matrix `n,nc->c`) that otherwise fall back to a 1-block
        # serial loop over N or E in `_gen`.
        if (
            node.op == "einsum"
            and dtype in ("float32", "float64")
            and not is_node_inv
            and not is_load_time
            and total_sym.is_static
            and int(total_sym.factor) >= 1
            and i not in fp16_dyn_steps
        ):
            ein_out_lbls = node.attrs["output"]
            ein_out_set = set(ein_out_lbls)
            ein_red_lbls: list[str] = []
            ein_red_shape: list[SymDim] = []
            for ch_e, lbls_e in zip(step.inputs, node.attrs["labels"], strict=True):
                for ax_e, lbl_e in enumerate(lbls_e):
                    if lbl_e not in ein_out_set and lbl_e not in ein_red_lbls:
                        ein_red_lbls.append(lbl_e)
                        ein_red_shape.append(sym_shapes[ch_e][ax_e])
            ein_red_dim = _sym_product(tuple(ein_red_shape))
            if not ein_red_dim.is_static:
                assert ein_red_dim.sym is not None
                ext_slots_e: set[int] = set()
                if i in dyn_slot_id:
                    ext_slots_e.add(dyn_slot_id[i])
                for d in (i, *_collect_virtual_deps(plan, i)):
                    for ch in plan.steps[d].inputs:
                        if ch in dyn_slot_id:
                            ext_slots_e.add(dyn_slot_id[ch])
                sorted_sl = sorted(ext_slots_e)
                sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
                sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
                sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
                sym_args = "".join(
                    f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                )
                out_map_e = {
                    lbl: _cuda_sym_coord("idx", sym_shapes[i], ax, sym_ids)
                    for ax, lbl in enumerate(ein_out_lbls)
                }
                red_map_e = {
                    lbl: _cuda_sym_coord("red_r", tuple(ein_red_shape), ax, sym_ids)
                    for ax, lbl in enumerate(ein_red_lbls)
                }
                all_map_e = {**out_map_e, **red_map_e}
                sub_pre_e: list[str] = []
                factors_e: list[str] = []
                for ch_e, lbls_e in zip(step.inputs, node.attrs["labels"], strict=True):
                    coords_e = [all_map_e[lbl] for lbl in lbls_e]
                    factors_e.append(
                        _emit_device_read_expr(
                            ch_e,
                            _cuda_sym_flat(coords_e, sym_shapes[ch_e], sym_ids),
                            plan=plan,
                            sym_shapes=sym_shapes,
                            sym_ids=sym_ids,
                            uniform_constants=uniform_constants,
                            static_offsets=static_offsets,
                            table_offsets=table_offsets,
                            mutable_static_steps=mutable_static_steps,
                            dyn_slot_id=dyn_slot_id,
                            smem_offsets=None,
                            node_var=None,
                            node_sym=None,
                            node_invariant_widths=node_invariant_widths,
                            fp16_dyn_steps=frozenset(fp16_dyn_steps),
                            lowp_is_bf16=use_bf16_gemm,
                            tmp_counter=[0],
                            preamble=sub_pre_e,
                        )
                    )
                prod_e = " * ".join(f"({f})" for f in factors_e) or _cuda_lit(
                    dtype, (1, 1)
                )
                acc_dt_e = _accumulation_dtype(plan, i)
                acc_ty_e = _ctype(acc_dt_e)
                coeff_e = node.attrs["coefficient"]
                scale_e = (
                    f"({_cuda_cast('sum', acc_dt_e, dtype)} * {_cuda_lit(dtype, coeff_e)})"
                    if coeff_e != (1, 1)
                    else _cuda_cast("sum", acc_dt_e, dtype)
                )
                kname_e = f"{prefix}step_{i}_coop_ein"
                out_ptr_host_e = (
                    f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                    if i in dyn_slot_id
                    else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
                )
                out_ptr_dev_e = (
                    f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
                    if i in dyn_slot_id
                    else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
                )
                w_out_e = int(total_sym.factor)
                bx_e = (
                    32
                    if w_out_e <= 32
                    else (64 if w_out_e <= 64 else (128 if w_out_e <= 128 else 256))
                )
                by_e = 256 // bx_e
                if by_e > 1:
                    epilogue_e = f"""  __shared__ {acc_ty_e} sm_c[{by_e}][{bx_e}];
  sm_c[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && idx < count) {{
    {acc_ty_e} sum = sm_c[0][tx];
#pragma unroll
    for (int r = 1; r < {by_e}; ++r) sum += sm_c[r][tx];
    const {ty} out_v = {scale_e};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_e})[idx] = out_v;
    else atomicAdd({out_ptr_dev_e} + idx, out_v);
  }}"""
                else:
                    scale_e1 = (
                        f"({_cuda_cast('acc', acc_dt_e, dtype)} * {_cuda_lit(dtype, coeff_e)})"
                        if coeff_e != (1, 1)
                        else _cuda_cast("acc", acc_dt_e, dtype)
                    )
                    epilogue_e = f"""  if (idx < count) {{
    const {ty} out_v = {scale_e1};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_e})[idx] = out_v;
    else atomicAdd({out_ptr_dev_e} + idx, out_v);
  }}"""
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_e}(
    int64_t count,
    int64_t red_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * {bx_e}LL + tx;
  {acc_ty_e} acc = {_zero(acc_dt_e)};
  if (idx < count) {{
    const int64_t stride = static_cast<int64_t>(gridDim.y) * {by_e}LL;
    for (int64_t red_r = static_cast<int64_t>(blockIdx.y) * {by_e}LL + ty; red_r < red_end; red_r += stride) {{
      {chr(10).join("      " + p for p in sub_pre_e)}
      acc += {_cuda_cast(prod_e, dtype, acc_dt_e)};
    }}
  }}
{epilogue_e}
}}
""")
                red_end_host_e = (
                    f"ctx->sym_extents[{sym_ids[ein_red_dim.sym]}]"
                    if ein_red_dim.factor == 1
                    else f"({ein_red_dim.factor}LL * ctx->sym_extents[{sym_ids[ein_red_dim.sym]}])"
                )
                gx_e = (w_out_e + bx_e - 1) // bx_e
                tile_div_e = max(1, by_e * 32)
                ce_stmt = f"""  {{
    const int64_t cnt = {w_out_e}LL;
    const int64_t red_end = {red_end_host_e};
    if (cnt > 0) {{
      if (red_end <= 0) {{
        cudaMemsetAsync({out_ptr_host_e}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
      }} else {{
        int k_tiles = static_cast<int>((red_end + {tile_div_e - 1}LL) / {tile_div_e}LL);
        if (k_tiles < 1) k_tiles = 1;
        if (k_tiles > 256) k_tiles = 256;
        if (k_tiles > 1) {{
          cudaMemsetAsync({out_ptr_host_e}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
        }}
        dim3 grid_e({gx_e}u, static_cast<unsigned int>(k_tiles));
        dim3 blk_e({bx_e}u, {by_e}u);
        {kname_e}<<<grid_e, blk_e, 0, stream>>>(cnt, red_end, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
                ce_chunk_stmt = f"""  {{
    const int64_t cnt = {w_out_e}LL;
    const int64_t red_end = {red_end_host_e};
    if (cnt > 0 && red_end > 0) {{
      int k_tiles = static_cast<int>((red_end + {tile_div_e - 1}LL) / {tile_div_e}LL);
      if (k_tiles < 1) k_tiles = 1;
      if (k_tiles > 256) k_tiles = 256;
      dim3 grid_e({gx_e}u, static_cast<unsigned int>(k_tiles));
      dim3 blk_e({bx_e}u, {by_e}u);
      {kname_e}<<<grid_e, blk_e, 0, stream>>>(cnt, red_end, 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                if i in topo_invariant_steps:
                    topo_eval_stmts.append(ce_stmt)
                else:
                    ce_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                    ce_r = tuple(
                        {
                            *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                            *_static_read_keys((i,)),
                        }
                    )
                    ce_chunk_ok = (i not in dyn_slot_id) and (
                        ein_red_dim.sym is not None
                    )
                    ce_pre_zero = (
                        f"  cudaMemsetAsync({out_ptr_host_e}, 0, {w_out_e}ULL * sizeof({ty}), stream);"
                        if ce_chunk_ok
                        else ""
                    )
                    _add_eval(
                        ce_stmt,
                        i,
                        i,
                        ce_w,
                        ce_r,
                        force_lane0=(i not in dyn_slot_id),
                        chunk_sym=ein_red_dim.sym if ce_chunk_ok else None,
                        chunk_kind="accum" if ce_chunk_ok else "none",
                        pre_zero_stmt=ce_pre_zero,
                        chunk_stmt=ce_chunk_stmt if ce_chunk_ok else "",
                    )
                continue

        ext_slots_g: set[int] = set()
        if i in dyn_slot_id:
            ext_slots_g.add(dyn_slot_id[i])
        for d in (i, *_collect_virtual_deps(plan, i)):
            for ch in plan.steps[d].inputs:
                if ch in dyn_slot_id:
                    ext_slots_g.add(dyn_slot_id[ch])
        sorted_sl = sorted(ext_slots_g)
        sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
        sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
        sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
        is_node_inv = i in node_invariant_widths
        # For standalone dynamic kernels whose leading axis is a single dynamic
        # symbol (e.g. `(E, W)` or `(N, W)`), decompose `idx` into `(row_i, j)`
        # using fast 32-bit unsigned division when `count <= INT32_MAX` so all
        # inner coordinate arithmetic uses 32-bit integer ops + `__ldg` loads.
        lead_sym_g = (
            total_sym.sym if (not is_node_inv and total_sym.sym is not None) else None
        )
        inner_w_g = int(total_sym.factor)
        can_row_decomp = (
            lead_sym_g is not None
            and inner_w_g >= 1
            and _leading_sym_axis(sym_shapes[i], lead_sym_g) == 0
            and all(d.is_static for d in sym_shapes[i][1:])
            and step.node.op != "reduce"
        )
        if can_row_decomp:
            for d_chk in (i, *_collect_virtual_deps(plan, i)):
                st_chk = plan.steps[d_chk]
                for inp_p, ch_chk in enumerate(st_chk.inputs):
                    if inp_p == 0 and st_chk.node.op == "runtime_indexed_select":
                        if any(dim.sym == lead_sym_g for dim in sym_shapes[ch_chk]):
                            can_row_decomp = False
                            break
                        continue
                    if plan.steps[ch_chk].virtual:
                        continue
                    cs_chk = sym_shapes[ch_chk]
                    if any(dim.sym == lead_sym_g for dim in cs_chk):
                        if _leading_sym_axis(cs_chk, lead_sym_g) != 0 or not all(
                            dim.is_static for dim in cs_chk[1:]
                        ):
                            can_row_decomp = False
                            break
                if not can_row_decomp:
                    break
        pre_g, val_g = _emit_step_compute_stmt(
            i,
            "j" if can_row_decomp else "idx",
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=None,
            node_var="row_i" if can_row_decomp else ("0LL" if is_node_inv else None),
            node_sym=lead_sym_g if can_row_decomp else ("N" if is_node_inv else None),
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=frozenset(fp16_dyn_steps),
            lowp_is_bf16=use_bf16_gemm,
        )
        kname = f"{prefix}step_{i}_gen"

        def _format_gen_val(val_expr: str) -> tuple[bool, str]:
            """Return (is_lowp_direct, rhs_expr) for a step_gen output value."""
            if i in dyn_slot_id and i in fp16_dyn_steps and dtype == "float32":
                # Strip redundant lowp -> f32 -> lowp round-trips on pure view copies.
                prefix_lp = f"{lowp_1_to_f}("
                if val_expr.startswith(prefix_lp) and val_expr.endswith(")"):
                    # Verify outer parens match (not e.g. `lowp(a) + lowp(b)`).
                    depth_p = 0
                    matched_outer = True
                    for ch_pos in range(len(prefix_lp) - 1, len(val_expr) - 1):
                        c_p = val_expr[ch_pos]
                        if c_p == "(":
                            depth_p += 1
                        elif c_p == ")":
                            depth_p -= 1
                            if depth_p == 0:
                                matched_outer = False
                                break
                    if matched_outer:
                        return True, val_expr[len(prefix_lp) : -1]
                return True, f"{lowp_f_to_1}({val_expr})"
            return False, val_expr

        def _format_gen_store(val_expr: str) -> str:
            is_lp, rhs = _format_gen_val(val_expr)
            if is_lp:
                return f"reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {rhs};"
            if i in dyn_slot_id:
                return f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {rhs};"
            return f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)[idx] = {rhs};"

        out_store = _format_gen_store(val_g)
        # For non-row-decomposed standalone dynamic kernels (e.g. `(B, sym, W)`
        # transposes/concats/slices), emit a runtime-guarded 32-bit unsigned
        # index fast-path when `count` and all referenced input totals fit in
        # `INT32_MAX`, replacing 64-bit software division by `sym` with fast
        # 32-bit unsigned division.
        is_small_static_red_g = False
        if step.node.op == "reduce" and len(step.inputs) == 1:
            _rs_chk = sym_shapes[step.inputs[0]]
            _r_axes_chk = tuple(step.node.attrs.get("axes", ()))
            _r_dim_chk = _sym_product(tuple(_rs_chk[ax] for ax in _r_axes_chk))
            is_small_static_red_g = (
                _r_dim_chk.is_static and 1 <= int(_r_dim_chk.factor) <= 16
            )
        can_i32_gen = (
            not can_row_decomp
            and lead_sym_g is not None
            and not is_node_inv
            and (
                step.node.op
                not in (
                    "reduce",
                    "einsum",
                    "runtime_indexed_select",
                    "runtime_indexed_scatter_add",
                    "runtime_indexed_max",
                )
                or is_small_static_red_g
            )
        )
        i32_guard_terms: list[str] = ["count <= 2147483647LL"]
        if can_i32_gen:
            for d_chk in (i, *_collect_virtual_deps(plan, i)):
                st_chk = plan.steps[d_chk]
                if st_chk.node.op in (
                    "reduce",
                    "einsum",
                    "runtime_indexed_select",
                    "runtime_indexed_scatter_add",
                    "runtime_indexed_max",
                ) and not (d_chk == i and is_small_static_red_g):
                    can_i32_gen = False
                    break
                for ch_chk in (d_chk, *st_chk.inputs):
                    tot_ch = _sym_product(sym_shapes[ch_chk])
                    if tot_ch.sym is None:
                        if tot_ch.factor > 2147483647:
                            can_i32_gen = False
                            break
                    else:
                        sid_c = sym_ids[tot_ch.sym]
                        lim_c = 2147483647 // max(1, int(tot_ch.factor))
                        term_c = f"sym{sid_c} <= {lim_c}LL"
                        if term_c not in i32_guard_terms:
                            i32_guard_terms.append(term_c)
                if not can_i32_gen:
                    break
        # Vectorize wide dynamic float32 / lowp step_gen kernels (4 contiguous
        # elements per thread -> uint2 for BF16/FP16, float4 for FP32) whenever
        # the static factor is >= 32 and a multiple of 4, cutting thread count,
        # index arithmetic, and store instructions by 4x.
        can_vec4_gen = (
            i in dyn_slot_id
            and dtype == "float32"
            and (can_row_decomp or can_i32_gen)
            and int(total_sym.factor) >= 32
            and (int(total_sym.factor) % 4) == 0
        )
        # Specialized vectorized uint2/float4 hoisted-branch path for contiguous
        # injective static zero-pad scatters (e.g. padding a `(sym, M_in, W)`
        # tensor into `(sym, M_out, W)` with `W % 4 == 0`), avoiding 4x scalar
        # modulo/div and lowp<->fp32 round-trips on zero lanes.
        _vec4_zpad_scatter: tuple[int, int, int, int, int, int, bool] | None = None
        if (
            can_vec4_gen
            and step.node.op == "scatter_add"
            and len(step.inputs) == 1
            and i in dyn_slot_id
            and dtype == "float32"
            and lead_sym_g is not None
            and _leading_sym_axis(sym_shapes[i], lead_sym_g) == 0
            and all(d.is_static for d in sym_shapes[i][1:])
        ):
            _sc_src = step.inputs[0]
            if (
                not plan.steps[_sc_src].virtual
                and _sc_src in dyn_slot_id
                and (i in fp16_dyn_steps) == (_sc_src in fp16_dyn_steps)
                and plan.steps[_sc_src].node.spec.dtype == "float32"
                and _leading_sym_axis(sym_shapes[_sc_src], lead_sym_g) == 0
                and all(d.is_static for d in sym_shapes[_sc_src][1:])
                and len(sym_shapes[_sc_src]) == len(sym_shapes[i])
            ):
                _sc_ax = int(step.node.attrs["axis"])
                _sc_idxs = tuple(int(v) for v in step.node.attrs["positions"])
                if (
                    _sc_ax >= 1
                    and _sc_idxs
                    and all(
                        _sc_idxs[k] == _sc_idxs[0] + k for k in range(len(_sc_idxs))
                    )
                    and all(
                        sym_shapes[_sc_src][ax] == sym_shapes[i][ax]
                        for ax in range(len(sym_shapes[i]))
                        if ax != _sc_ax
                    )
                ):
                    _sc_tail = 1
                    for _d_t in sym_shapes[i][_sc_ax + 1 :]:
                        _sc_tail *= int(_d_t.factor)
                    _sc_out_ax = int(sym_shapes[i][_sc_ax].factor)
                    _sc_in_ax = int(sym_shapes[_sc_src][_sc_ax].factor)
                    if (
                        (_sc_tail % 4) == 0
                        and _sc_in_ax == len(_sc_idxs)
                        and 0 <= _sc_idxs[0]
                        and _sc_idxs[0] + _sc_in_ax <= _sc_out_ax
                    ):
                        _sc_src_inner = int(_sym_product(sym_shapes[_sc_src]).factor)
                        _vec4_zpad_scatter = (
                            _sc_src,
                            _sc_tail,
                            _sc_out_ax,
                            _sc_in_ax,
                            _sc_idxs[0],
                            _sc_src_inner,
                            i in fp16_dyn_steps,
                        )
        if _vec4_zpad_scatter is not None:
            (
                _zs_src,
                _zs_tail,
                _zs_out_ax,
                _zs_in_ax,
                _zs_lo,
                _zs_src_inner,
                _zs_lp,
            ) = _vec4_zpad_scatter
            _zs_hi = _zs_lo + _zs_in_ax
            _zs_block_out = _zs_out_ax * _zs_tail
            _zs_block_in = _zs_in_ax * _zs_tail
            _zs_vec_ty = "uint2" if _zs_lp else "float4"
            _zs_el_ty = lowp_ty if _zs_lp else "float"
            _zs_zero = (
                "make_uint2(0u, 0u)"
                if _zs_lp
                else "make_float4(0.0f, 0.0f, 0.0f, 0.0f)"
            )
            _zs_dst_off = dyn_slot_id[i]
            _zs_src_off = dyn_slot_id[_zs_src]
            body_gen = (
                f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                f"  if (idx4 >= count) return;\n"
                f"  const int64_t blk_i = idx4 / {_zs_block_out}LL;\n"
                f"  const int64_t blk_rem = idx4 - blk_i * {_zs_block_out}LL;\n"
                f"  const unsigned int sc_t = static_cast<unsigned int>(blk_rem / {_zs_tail}LL);\n"
                f"  {_zs_vec_ty} v_out = {_zs_zero};\n"
                f"  if (sc_t >= {_zs_lo}u && sc_t < {_zs_hi}u) {{\n"
                f"    const int64_t tail_off = blk_rem - static_cast<int64_t>(sc_t) * {_zs_tail}LL;\n"
                f"    const int64_t src_idx4 = blk_i * {_zs_block_in}LL + static_cast<int64_t>(sc_t - {_zs_lo}u) * {_zs_tail}LL + tail_off;\n"
                f"    v_out = __ldg(reinterpret_cast<const {_zs_vec_ty}*>(reinterpret_cast<const {_zs_el_ty}*>(dyn_arena + dyn_off_{_zs_src_off}) + src_idx4));\n"
                f"  }}\n"
                f"  *reinterpret_cast<{_zs_vec_ty}*>(reinterpret_cast<{_zs_el_ty}*>(dyn_arena + dyn_off_{_zs_dst_off}) + idx4) = v_out;"
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_gen}
}}
""")
        elif can_vec4_gen and can_row_decomp:
            is_lp_v, rhs_v = _format_gen_val(val_g)
            out_decl = (
                f"  union {{ {lowp_ty} v[4]; uint2 u; }} out_u;"
                if is_lp_v
                else "  float out_v[4];"
            )
            out_assign = "out_u.v[_v]" if is_lp_v else "out_v[_v]"
            vec_store_stmt = (
                f"  *reinterpret_cast<uint2*>(reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = out_u.u;"
                if is_lp_v
                else f"  *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);"
            )
            body_gen = (
                f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                f"  if (idx4 >= count) return;\n"
                f"  int64_t row_i;\n"
                f"  unsigned int j0;\n"
                f"  if (count <= 2147483647LL) {{\n"
                f"    const unsigned int uidx4 = static_cast<unsigned int>(idx4);\n"
                f"    const unsigned int urow = uidx4 / {inner_w_g}u;\n"
                f"    row_i = static_cast<int64_t>(urow);\n"
                f"    j0 = uidx4 - urow * {inner_w_g}u;\n"
                f"  }} else {{\n"
                f"    row_i = idx4 / {inner_w_g}LL;\n"
                f"    j0 = static_cast<unsigned int>(idx4 - row_i * {inner_w_g}LL);\n"
                f"  }}\n"
                f"{out_decl}\n"
                f"#pragma unroll\n"
                f"  for (unsigned int _v = 0; _v < 4u; ++_v) {{\n"
                f"    const unsigned int j = j0 + _v;\n"
                f"    {chr(10).join('    ' + p for p in pre_g)}\n"
                f"    {out_assign} = {rhs_v};\n"
                f"  }}\n"
                f"{vec_store_stmt}"
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_gen}
}}
""")
        elif can_vec4_gen and can_i32_gen:
            pre_g32, val_g32 = _emit_step_compute_stmt(
                i,
                "uidx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                force_i32=True,
            )
            is_lp_v, rhs_v32 = _format_gen_val(val_g32)
            _, rhs_v64 = _format_gen_val(val_g)
            out_decl = (
                f"  union {{ {lowp_ty} v[4]; uint2 u; }} out_u;"
                if is_lp_v
                else "  float out_v[4];"
            )
            out_assign = "out_u.v[_v]" if is_lp_v else "out_v[_v]"
            vec_store_stmt = (
                f"  *reinterpret_cast<uint2*>(reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = out_u.u;"
                if is_lp_v
                else f"  *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);"
            )
            guard_expr = " && ".join(i32_guard_terms)
            body_gen = (
                f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                f"  if (idx4 >= count) return;\n"
                f"{out_decl}\n"
                f"  if ({guard_expr}) {{\n"
                f"    const unsigned int uidx4 = static_cast<unsigned int>(idx4);\n"
                f"#pragma unroll\n"
                f"    for (unsigned int _v = 0; _v < 4u; ++_v) {{\n"
                f"      const unsigned int uidx = uidx4 + _v;\n"
                f"      {chr(10).join('      ' + p for p in pre_g32)}\n"
                f"      {out_assign} = {rhs_v32};\n"
                f"    }}\n"
                f"  }} else {{\n"
                f"#pragma unroll\n"
                f"    for (int64_t _v = 0; _v < 4LL; ++_v) {{\n"
                f"      const int64_t idx = idx4 + _v;\n"
                f"      {chr(10).join('      ' + p for p in pre_g)}\n"
                f"      {out_assign} = {rhs_v64};\n"
                f"    }}\n"
                f"  }}\n"
                f"{vec_store_stmt}"
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_gen}
}}
""")
        else:
            if can_row_decomp:
                if inner_w_g == 1:
                    decomp_hdr = (
                        "  const int64_t row_i = idx;\n  const unsigned int j = 0u;\n"
                    )
                else:
                    decomp_hdr = (
                        f"  int64_t row_i;\n"
                        f"  unsigned int j;\n"
                        f"  if (count <= 2147483647LL) {{\n"
                        f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                        f"    const unsigned int urow = uidx / {inner_w_g}u;\n"
                        f"    row_i = static_cast<int64_t>(urow);\n"
                        f"    j = uidx - urow * {inner_w_g}u;\n"
                        f"  }} else {{\n"
                        f"    row_i = idx / {inner_w_g}LL;\n"
                        f"    j = static_cast<unsigned int>(idx - row_i * {inner_w_g}LL);\n"
                        f"  }}\n"
                    )
                body_gen = (
                    f"{decomp_hdr}"
                    f"  {chr(10).join('  ' + p for p in pre_g)}\n"
                    f"  {out_store}"
                )
            elif can_i32_gen:
                pre_g32, val_g32 = _emit_step_compute_stmt(
                    i,
                    "uidx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    force_i32=True,
                )
                out_store32 = _format_gen_store(val_g32)
                guard_expr = " && ".join(i32_guard_terms)
                body_gen = (
                    f"  if ({guard_expr}) {{\n"
                    f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                    f"    {chr(10).join('    ' + p for p in pre_g32)}\n"
                    f"    {out_store32}\n"
                    f"  }} else {{\n"
                    f"    {chr(10).join('    ' + p for p in pre_g)}\n"
                    f"    {out_store}\n"
                    f"  }}"
                )
            else:
                body_gen = f"  {chr(10).join('  ' + p for p in pre_g)}\n  {out_store}"
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
{body_gen}
}}
""")
        blks_div_g = 1024 if can_vec4_gen else 256
        cnt_expr = (
            f"{node_invariant_widths[i]}LL"
            if is_node_inv
            else (
                f"{total_sym.factor}LL"
                if total_sym.sym is None
                else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
            )
        )
        is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])
        if is_load_time:
            zero_syms = "".join(", 0LL" for _ in range(len(sym_order)))
            load_time_stmts.append(f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + {blks_div_g - 1}LL) / {blks_div_g}LL);
      {kname}<<<blks, 256>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{zero_syms});
    }}
  }}""")
        else:
            gen_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + {blks_div_g - 1}LL) / {blks_div_g}LL);
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
            if i in topo_invariant_steps:
                topo_eval_stmts.append(gen_stmt)
            else:
                g_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                g_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys((i,)),
                    }
                )
                gen_chunk_ok = (
                    lead_sym_g is not None
                    and i in dyn_slot_id
                    and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
                )
                if gen_chunk_ok:
                    for d_chk in (i, *_collect_virtual_deps(plan, i)):
                        st_chk = plan.steps[d_chk]
                        if st_chk.node.op == "reduce":
                            src_r_chk = sym_shapes[st_chk.inputs[0]]
                            if any(
                                src_r_chk[ax].sym == lead_sym_g
                                for ax in st_chk.node.attrs["axes"]
                            ):
                                gen_chunk_ok = False
                                break
                        elif st_chk.node.op == "einsum":
                            if _leading_sym_axis(sym_shapes[d_chk], lead_sym_g) is None:
                                gen_chunk_ok = False
                                break
                        for inp_p, ch_chk in enumerate(st_chk.inputs):
                            if (
                                inp_p == 0
                                and st_chk.node.op == "runtime_indexed_select"
                            ):
                                if any(
                                    dim.sym == lead_sym_g for dim in sym_shapes[ch_chk]
                                ):
                                    gen_chunk_ok = False
                                    break
                                continue
                            if plan.steps[ch_chk].virtual:
                                continue
                            cs_chk = sym_shapes[ch_chk]
                            if any(dim.sym == lead_sym_g for dim in cs_chk):
                                if _leading_sym_axis(cs_chk, lead_sym_g) is None:
                                    gen_chunk_ok = False
                                    break
                        if not gen_chunk_ok:
                            break
                _add_eval(
                    gen_stmt,
                    i,
                    i,
                    g_w,
                    g_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=lead_sym_g if gen_chunk_ok else None,
                    chunk_kind="normal" if gen_chunk_ok else "none",
                )

    # 7a-0. Dependency-preserving symbolic-axis op coalescing:
    #       Reorders independent static or lower-cardinality ops out of the middle
    #       of high-cardinality symbolic-axis runs so Pass 7a can form maximal
    #       L2-resident chunked segments while strictly preserving all RAW/WAR/WAW
    #       hazards, fp16_scratch sequencing, and fused-library barriers.
    public_dyn_slots: set[int] = {int(val) for is_d, val, _ in public_slots if is_d}
    topo_dyn_slots: set[int] = {
        dyn_slot_id[s_t] for s_t in topo_invariant_steps if s_t in dyn_slot_id
    }
    pinned_full_slots: set[int] = public_dyn_slots | topo_dyn_slots
    if auto_csr_dst_idx_slot is not None:
        pinned_full_slots.add(auto_csr_dst_idx_slot)

    _idx_target_syms = set((index_target_symbols or {}).values())
    raw_chunk_syms = [cinfo.chunk_sym for cinfo in eval_chunk_info]
    raw_chunk_kinds = [cinfo.chunk_kind for cinfo in eval_chunk_info]
    coal_syms, coal_kinds = prepare_coalesce_targets(
        eval_dag_ops, raw_chunk_syms, raw_chunk_kinds
    )
    coalesce_sym: str | None = None
    best_coal_score = 0
    for cand_sym in sym_order:
        cand_cnt = sum(1 for cs in coal_syms if cs == cand_sym)
        if cand_cnt < 2:
            continue
        w_sym = max(1, int(trace_extents.get(cand_sym, 1))) * (
            1 if cand_sym in _idx_target_syms else 64
        )
        score = cand_cnt * w_sym
        if score > best_coal_score:
            best_coal_score = score
            coalesce_sym = cand_sym

    if coalesce_sym is not None and len(eval_dag_ops) > 2:
        _coal_sid = sym_ids[coalesce_sym]
        _coal_slot_bytes = {
            sl_i: int(bpu_s)
            for sl_i, (sid_s, bpu_s, _, _) in enumerate(dyn_slot_specs)
            if sid_s == _coal_sid and int(bpu_s) > 0
        }
        perm = coalesce_symbolic_dag_ops(
            eval_dag_ops,
            coal_syms,
            coal_kinds,
            target_sym=coalesce_sym,
            slot_bytes=_coal_slot_bytes,
            pinned_slots=pinned_full_slots,
        )
        if perm != list(range(len(eval_dag_ops))):
            eval_stmts = [eval_stmts[k] for k in perm]
            eval_chunk_info = [eval_chunk_info[k] for k in perm]
            eval_dag_ops = remap_reordered_dag_ops(eval_dag_ops, perm)

    # 7a. Symbolic-axis chunked/tiled L2-resident streaming:
    #     Automatically detects maximal contiguous runs of S-chunkable ops whose
    #     strictly segment-local S-slots exceed L2 cache on large extents (S > S_CHUNK).
    #     Caps those segment-local slots to min(S, S_CHUNK) in cuda_prepare and tiles
    #     execution over [0, S) in S_CHUNK-sized chunks so transient intermediates stay
    #     hot in L2 cache and peak VRAM drops sharply, with zero overhead when S <= S_CHUNK.

    # Record the [first_op, last_op] span of every dynamic slot across eval_dag_ops
    # and unconditionally normalize eval_step_ranges + dyn_slot_specs to op-index
    # coordinates so cross-chunk liveness extension and 4-stream DAG lifetime
    # extension always operate in the exact same coordinate system (even when
    # coalesce_symbolic_dag_ops returns the identity permutation).
    slot_op_first: dict[int, int] = {}
    slot_op_last: dict[int, int] = {}
    for op_i, op_item in enumerate(eval_dag_ops):
        for sl in (*op_item.reads, *op_item.writes):
            if isinstance(sl, int):
                if sl not in slot_op_first:
                    slot_op_first[sl] = op_i
                slot_op_last[sl] = op_i
    if eval_dag_ops:
        n_ops_norm = len(eval_dag_ops)
        eval_step_ranges = [(op_i, op_i) for op_i in range(n_ops_norm)]
        for sl_i, (sid_s, bpu_s, _, _) in enumerate(dyn_slot_specs):
            if sl_i in pinned_full_slots:
                dyn_slot_specs[sl_i] = (sid_s, bpu_s, 0, n_ops_norm)
            elif sl_i not in slot_op_first:
                dyn_slot_specs[sl_i] = (sid_s, 0, 0, 0)
            else:
                nf = slot_op_first[sl_i]
                nl = slot_op_last[sl_i]
                dyn_slot_specs[sl_i] = (sid_s, bpu_s, nf, nl)

    best_chunk_sym: str | None = None
    best_chunk_segs: list[tuple[int, int, set[int], int]] = []
    best_chunk_total_bpu = 0
    _min_seg_bpu = 256 if use_lowp_gemm else 512
    post_chunk_syms = [cinfo.chunk_sym for cinfo in eval_chunk_info]
    post_chunk_kinds = [cinfo.chunk_kind for cinfo in eval_chunk_info]
    for cand_sym in sym_order:
        cand_sid = sym_ids[cand_sym]
        segs_c = select_chunked_segments(
            eval_dag_ops,
            post_chunk_syms,
            post_chunk_kinds,
            target_sym=cand_sym,
            target_sid=cand_sid,
            dyn_slot_specs=dyn_slot_specs,
            pinned_full_slots=pinned_full_slots,
            slot_op_first=slot_op_first,
            slot_op_last=slot_op_last,
            min_seg_bpu=_min_seg_bpu,
        )
        # High-cardinality source symbols (not gather/scatter index targets) dominate
        # memory traffic in graph/sparse/batched workloads; weight them accordingly.
        sym_card_weight = max(1, int(trace_extents.get(cand_sym, 1))) * (
            1 if cand_sym in _idx_target_syms else 64
        )
        tot_bpu_c = sum(x[3] for x in segs_c) * sym_card_weight
        if tot_bpu_c > best_chunk_total_bpu:
            best_chunk_total_bpu = tot_bpu_c
            best_chunk_sym = cand_sym
            best_chunk_segs = segs_c

    chunk_slot_caps: dict[int, int] = {}
    chunk_size = 0
    chunk_sym_id = -1
    seg_chunk_sizes: list[int] = []
    if best_chunk_sym is not None and best_chunk_segs:
        chunk_sym_id = sym_ids[best_chunk_sym]
        # Compute exact peak simultaneously live local scratch bytes/unit per
        # segment (`seg_peak_bpus`), cross-segment streaming same-symbol working
        # set (`seg_ext_bpus`), and whether each segment contains static-output
        # accumulators (e.g., dynamic-K weight-gradient GEMMs with high L2 reuse
        # and no CSR scan overhead) so each segment selects its largest L2-fit
        # power-of-2 chunk size derived directly from `CudaTargetInfo`.
        seg_peak_bpus: list[int] = []
        seg_ext_bpus: list[int] = []
        seg_has_static_accum: list[bool] = []
        total_chunk_ops = 0
        for seg_s, seg_e, local_sl, _ in best_chunk_segs:
            total_chunk_ops += seg_e - seg_s + 1
            ev_bpu: list[tuple[int, int]] = []
            for sl_c in local_sl:
                bpu_i = int(dyn_slot_specs[sl_c][1])
                ev_bpu.append((slot_op_first[sl_c], bpu_i))
                ev_bpu.append((slot_op_last[sl_c] + 1, -bpu_i))
            ev_bpu.sort()
            cur_bpu = 0
            seg_peak_bpu = 0
            for _, db in ev_bpu:
                cur_bpu += db
                if cur_bpu > seg_peak_bpu:
                    seg_peak_bpu = cur_bpu
            seg_peak_bpus.append(seg_peak_bpu)
            ext_sl: set[int] = set()
            has_st_acc = False
            for oi_s in range(seg_s, seg_e + 1):
                op_s = eval_dag_ops[oi_s]
                if post_chunk_kinds[oi_s] == "accum" and any(
                    not isinstance(w_k, int) for w_k in op_s.writes
                ):
                    has_st_acc = True
                for sl_x in (*op_s.reads, *op_s.writes):
                    if (
                        isinstance(sl_x, int)
                        and sl_x not in local_sl
                        and dyn_slot_specs[sl_x][0] == chunk_sym_id
                    ):
                        ext_sl.add(sl_x)
            seg_ext_bpus.append(sum(int(dyn_slot_specs[sl_x][1]) for sl_x in ext_sl))
            seg_has_static_accum.append(has_st_acc)
        # Derive L2 chunking budgets from CudaTargetInfo's hardware profile
        # instead of hardcoded SM-major constants.
        _n_only_demat = edge_demat_match is not None and best_chunk_sym == "N"
        _hw_prof = getattr(plan.target, "hardware_profile", None)
        _prof_l2 = getattr(_hw_prof, "l2_cache_bytes", None)
        if isinstance(_prof_l2, int) and _prof_l2 > 0:
            _full_l2 = _prof_l2
        else:
            _full_l2 = (
                96 * 1024 * 1024
                if target_sm_major >= 10
                else (48 * 1024 * 1024 if target_sm_major >= 9 else 24 * 1024 * 1024)
            )
        _half_l2 = max(8 * 1024 * 1024, (_full_l2 * 46) // 100)
        _target_l2_bytes = max(64 * 1024 * 1024, (_full_l2 * 8) // 3)

        any_static_accum = any(seg_has_static_accum)

        def _pick_seg_chunk_size(peak_bpu: int, ext_bpu: int) -> int:
            # Programs with static-output accumulators (dynamic-K weight-gradient
            # GEMMs) stream saved activations across phases and re-read chunk
            # activations repeatedly without CSR scan overhead, so require local
            # + 0.5x cross-segment working set to fit within half L2 for 64K
            # chunks across all segments; inference graphs with CSR scatters keep
            # local peak within full L2 to amortize per-chunk launch/CSR cost.
            eff_bpu = peak_bpu + (ext_bpu // 2)
            if _n_only_demat:
                if target_sm_major >= 10 and peak_bpu * 262144 <= _target_l2_bytes:
                    return 262144
                if target_sm_major >= 10 and peak_bpu * 131072 <= _target_l2_bytes:
                    return 131072
                if target_sm_major >= 10 and peak_bpu * 65536 <= _target_l2_bytes:
                    return 65536
                if peak_bpu * 32768 <= _target_l2_bytes:
                    return 32768
                if peak_bpu * 16384 <= _target_l2_bytes:
                    return 16384
                return 8192
            if (
                not any_static_accum
                and target_sm_major >= 10
                and total_chunk_ops >= (60 if use_lowp_gemm else 120)
                and peak_bpu * 65536 <= _full_l2
            ):
                return 65536
            if target_sm_major >= 10 and eff_bpu * 65536 <= _half_l2:
                return 65536
            if peak_bpu * 32768 <= _full_l2:
                return 32768
            if peak_bpu * 16384 <= _full_l2:
                return 16384
            return 8192

        seg_chunk_sizes = [
            _pick_seg_chunk_size(p, e)
            for p, e in zip(seg_peak_bpus, seg_ext_bpus, strict=True)
        ]
        # Base chunk-offset table stride is the minimum power-of-2 segment chunk
        # size so every segment with seg_cs = stride * chunk_size indexes exact
        # precomputed offset rows at `_c * stride` with zero extra scratch tables.
        chunk_size = min(seg_chunk_sizes)
        for (_, _, local_sl, _), seg_cs in zip(
            best_chunk_segs, seg_chunk_sizes, strict=True
        ):
            for sl_c in local_sl:
                chunk_slot_caps[sl_c] = seg_cs

    # 7b. Shared DFT+MLIP 4-Stream Parallel CUDA DAG scheduling (cuda_dag_schedule.py):
    #     Fans out hazard-free dynamic ops onto 4 CUDA streams with exact RAW/WAR/WAW
    #     event synchronization so both direct execution and CUDA Graph capture run as
    #     a hardware-parallel DAG. Extends dynamic_arena lifetimes across concurrent
    #     cross-lane ops so first-fit lifetime packing is 100% alias-free.
    def _emit_dag_block(
        op_indices: list[int],
        stmts_src: list[str],
        *,
        min_ops_dag: int,
        extend_lifetimes: bool,
        indent: str = "",
    ) -> tuple[list[str], bool, int]:
        gi_to_local = {gi: local_i for local_i, gi in enumerate(op_indices)}
        sub_ops = [
            DagOp(
                op_id=local_i,
                writes=eval_dag_ops[gi].writes,
                reads=eval_dag_ops[gi].reads,
                uses_cublas=eval_dag_ops[gi].uses_cublas,
                cost=eval_dag_ops[gi].cost,
                force_lane0=eval_dag_ops[gi].force_lane0,
                reads_scratch=eval_dag_ops[gi].reads_scratch,
                writes_scratch=eval_dag_ops[gi].writes_scratch,
                scratch_producer_op=(
                    gi_to_local[eval_dag_ops[gi].scratch_producer_op]
                    if eval_dag_ops[gi].scratch_producer_op in gi_to_local
                    else None
                ),
                coalescing_barrier=eval_dag_ops[gi].coalescing_barrier,
            )
            for local_i, gi in enumerate(op_indices)
        ]
        sched = schedule_cuda_dag_lanes(
            sub_ops, n_lanes=4, n_events=256, min_ops=min_ops_dag
        )
        if not sched.has_parallel_lanes:
            return [f"{indent}{stmts_src[gi]}" for gi in op_indices], False, 1
        if extend_lifetimes:
            lane_hist: list[list[int]] = [[] for _ in range(4)]
            for local_i, _op_it in enumerate(sub_ops):
                lb = sched.lane_of[local_i]
                clk = sched.step_clock[local_i]
                b_end = eval_step_ranges[op_indices[local_i]][1]
                for la in range(4):
                    if la == lb:
                        continue
                    sync_ord = clk[la]
                    for prev_l in reversed(lane_hist[la]):
                        if sched.ord_of[prev_l] <= sync_ord:
                            break
                        prev_op = sub_ops[prev_l]
                        for sl in (*prev_op.reads, *prev_op.writes):
                            if isinstance(sl, int):
                                sid_s, bpu_s, f_s, l_s = dyn_slot_specs[sl]
                                if b_end > l_s:
                                    dyn_slot_specs[sl] = (sid_s, bpu_s, f_s, b_end)
                lane_hist[lb].append(local_i)
        out_lines: list[str] = [
            f"{indent}  cudaEventRecord(ctx->dag_events[0], lanes[0]);",
            f"{indent}  for (int _s = 1; _s < 4; ++_s) cudaStreamWaitEvent(lanes[_s], ctx->dag_events[0], 0);",
        ]
        for local_i, gi in enumerate(op_indices):
            lane = sched.lane_of[local_i]
            for pred_l in sched.waits_before[local_i]:
                ev_idx = sched.event_slot[pred_l]
                out_lines.append(
                    f"{indent}  cudaStreamWaitEvent(lanes[{lane}], ctx->dag_events[{ev_idx}], 0);"
                )
            st_e = stmts_src[gi]
            if lane > 0:
                st_e = st_e.replace(", stream>>>", f", lanes[{lane}]>>>").replace(
                    ", stream);", f", lanes[{lane}]);"
                )
            out_lines.append(f"{indent}{st_e}")
            if local_i in sched.event_slot:
                ev_idx = sched.event_slot[local_i]
                out_lines.append(
                    f"{indent}  cudaEventRecord(ctx->dag_events[{ev_idx}], lanes[{lane}]);"
                )
        out_lines.append(
            f"{indent}  for (int _s = 1; _s < 4; ++_s) {{\n"
            f"{indent}    cudaEventRecord(ctx->dag_events[_s], lanes[_s]);\n"
            f"{indent}    cudaStreamWaitEvent(lanes[0], ctx->dag_events[_s], 0);\n"
            f"{indent}  }}"
        )
        return out_lines, True, len(set(sched.lane_of.values()))

    has_dag_lanes = False
    max_dag_lanes = 1
    if not best_chunk_segs:
        blk_lines, used_dag, n_lanes_used = _emit_dag_block(
            list(range(len(eval_stmts))),
            eval_stmts,
            min_ops_dag=128,
            extend_lifetimes=True,
        )
        has_dag_lanes = used_dag
        max_dag_lanes = n_lanes_used
        if has_dag_lanes:
            final_eval_stmts = [
                "  cudaStream_t lanes[4] = {stream, ctx->dag_streams[0], ctx->dag_streams[1], ctx->dag_streams[2]};",
                *blk_lines,
            ]
        else:
            final_eval_stmts = blk_lines
    else:
        chunk_stmts_all = [info.chunk_stmt for info in eval_chunk_info]
        seg_body_stmts: list[str] = []
        cursor_op = 0
        for (seg_lo, seg_hi, _, _), seg_cs in zip(
            best_chunk_segs, seg_chunk_sizes, strict=True
        ):
            seg_stride = seg_cs // chunk_size
            row_idx_expr = (
                "static_cast<size_t>(_c)"
                if seg_stride == 1
                else f"(static_cast<size_t>(_c) * {seg_stride}ULL)"
            )
            if cursor_op < seg_lo:
                pre_idxs = list(range(cursor_op, seg_lo))
                pre_lines, u_d, n_l = _emit_dag_block(
                    pre_idxs,
                    eval_stmts,
                    min_ops_dag=16,
                    extend_lifetimes=True,
                )
                has_dag_lanes = has_dag_lanes or u_d
                max_dag_lanes = max(max_dag_lanes, n_l)
                seg_body_stmts.extend(pre_lines)
            seg_idxs = list(range(seg_lo, seg_hi + 1))
            fast_lines, u_df, n_lf = _emit_dag_block(
                seg_idxs,
                eval_stmts,
                min_ops_dag=16,
                extend_lifetimes=True,
                indent="  ",
            )
            chunk_lines, u_dc, n_lc = _emit_dag_block(
                seg_idxs,
                chunk_stmts_all,
                min_ops_dag=16,
                extend_lifetimes=False,
                indent="    ",
            )
            has_dag_lanes = has_dag_lanes or u_df or u_dc
            max_dag_lanes = max(max_dag_lanes, n_lf, n_lc)
            pre_zeros = [
                f"    {eval_chunk_info[gi].pre_zero_stmt}"
                for gi in seg_idxs
                if eval_chunk_info[gi].pre_zero_stmt
            ]
            seg_body_stmts.append(
                f"  if (ctx->sym_extents[{chunk_sym_id}] <= {seg_cs}LL) {{\n"
                + "\n".join(fast_lines)
                + "\n  } else {\n"
                + ("\n".join(pre_zeros) + "\n" if pre_zeros else "")
                + f"    const int64_t _orig_S = ctx->sym_extents[{chunk_sym_id}];\n"
                + "    size_t* const _orig_d_offs = ctx->d_dyn_offsets;\n"
                + f"    size_t _saved_offs[{max(1, len(dyn_slot_specs))}];\n"
                + "    std::memcpy(_saved_offs, ctx->dyn_offsets, sizeof(_saved_offs));\n"
                + f"    const int _n_chunks = static_cast<int>((_orig_S + {seg_cs - 1}LL) / {seg_cs}LL);\n"
                + "    for (int _c = 0; _c < _n_chunks; ++_c) {\n"
                + f"      const int64_t _s0 = static_cast<int64_t>(_c) * {seg_cs}LL;\n"
                + f"      const int64_t _s_len = (_orig_S - _s0 < {seg_cs}LL) ? (_orig_S - _s0) : {seg_cs}LL;\n"
                + f"      ctx->sym_extents[{chunk_sym_id}] = _s_len;\n"
                + f"      std::memcpy(ctx->dyn_offsets, ctx->host_chunk_offsets.data() + {row_idx_expr} * {prefix}kNumDynSlots, sizeof(_saved_offs));\n"
                + f"      ctx->d_dyn_offsets = reinterpret_cast<size_t*>(ctx->dynamic_arena + ctx->chunk_offsets_arena_off) + {row_idx_expr} * {prefix}kNumDynSlots;\n"
                + "\n".join(chunk_lines)
                + "\n    }\n"
                + f"    ctx->sym_extents[{chunk_sym_id}] = _orig_S;\n"
                + "    ctx->d_dyn_offsets = _orig_d_offs;\n"
                + "    std::memcpy(ctx->dyn_offsets, _saved_offs, sizeof(_saved_offs));\n"
                + "  }"
            )
            cursor_op = seg_hi + 1
        if cursor_op < len(eval_stmts):
            tail_idxs = list(range(cursor_op, len(eval_stmts)))
            tail_lines, u_dt, n_lt = _emit_dag_block(
                tail_idxs,
                eval_stmts,
                min_ops_dag=16,
                extend_lifetimes=True,
            )
            has_dag_lanes = has_dag_lanes or u_dt
            max_dag_lanes = max(max_dag_lanes, n_lt)
            seg_body_stmts.extend(tail_lines)
        # Cross-chunk liveness safety: every non-capped slot intersecting a chunked
        # segment [seg_lo, seg_hi] must remain live across the ENTIRE segment so
        # chunk iteration _c > 0 cannot overwrite earlier chunks' data or clobber
        # still-needed inputs for later chunks.
        for seg_lo, seg_hi, local_sl, _ in best_chunk_segs:
            for sl_i, (sid_s, bpu_s, f_s, l_s) in enumerate(dyn_slot_specs):
                if sl_i not in local_sl and f_s <= seg_hi and l_s >= seg_lo:
                    dyn_slot_specs[sl_i] = (
                        sid_s,
                        bpu_s,
                        min(f_s, seg_lo),
                        max(l_s, seg_hi),
                    )
        if has_dag_lanes:
            final_eval_stmts = [
                "  cudaStream_t lanes[4] = {stream, ctx->dag_streams[0], ctx->dag_streams[1], ctx->dag_streams[2]};",
                *seg_body_stmts,
            ]
        else:
            final_eval_stmts = seg_body_stmts

    dag_ctx_fields = (
        "  cudaStream_t dag_streams[3] = {nullptr, nullptr, nullptr};\n"
        "  cudaEvent_t dag_events[256] = {};\n"
        if has_dag_lanes
        else ""
    )
    dag_create_code = (
        "  for (int _s = 0; _s < 3; ++_s) {\n"
        "    if (cudaStreamCreateWithFlags(&ctx->dag_streams[_s], cudaStreamNonBlocking) != cudaSuccess) {\n"
        f"      {prefix}cuda_destroy(ctx);\n"
        "      return nullptr;\n"
        "    }\n"
        "  }\n"
        "  for (int _e = 0; _e < 256; ++_e) {\n"
        "    if (cudaEventCreateWithFlags(&ctx->dag_events[_e], cudaEventDisableTiming) != cudaSuccess) {\n"
        f"      {prefix}cuda_destroy(ctx);\n"
        "      return nullptr;\n"
        "    }\n"
        "  }\n"
        if has_dag_lanes
        else ""
    )
    dag_destroy_code = (
        "  for (int _e = 0; _e < 256; ++_e) {\n"
        "    if (ctx->dag_events[_e]) cudaEventDestroy(ctx->dag_events[_e]);\n"
        "  }\n"
        "  for (int _s = 0; _s < 3; ++_s) {\n"
        "    if (ctx->dag_streams[_s]) cudaStreamDestroy(ctx->dag_streams[_s]);\n"
        "  }\n"
        if has_dag_lanes
        else ""
    )

    # 8. Assemble static/weight upload & FP16 conversion tables.
    static_copy_init = ",\n  ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['nbytes']}ULL, 0}}"
        for e in static_entries
    )
    weight_copy_init = ",\n  ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['blob_nbytes']}ULL, {1 if e['storage_dtype'] == 'float16' else 0}}}"
        for e in weight_entries
    )
    all_copy_inits = ",\n  ".join(x for x in (static_copy_init, weight_copy_init) if x)
    n_copy_entries = len(static_entries) + len(weight_entries)

    fp16_conv_stmts = []
    mutable_fp16_eval_stmts = []
    mut_fp16_specs: list[tuple[int, int, int]] = []
    assert computed_fp16_weight_steps <= emitted_computed_fp16_casts, (
        f"Unemitted computed lowp weights: {computed_fp16_weight_steps - emitted_computed_fp16_casts}"
    )
    for ch, (off16, elems) in sorted(fp16_weight_map.items()):
        if ch in computed_fp16_weight_steps:
            continue
        if ch in mutable_fp16_weight_steps:
            mut_fp16_specs.append((static_offsets[ch], off16, elems))
        else:
            fp16_conv_stmts.append(
                f"  {lowp_cast_kname}<<<static_cast<int>(({elems}LL + 1023LL) / 1024LL), 256>>>("
                f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[ch]}ULL), "
                f"reinterpret_cast<{lowp_ty}*>(ctx->fp16_weights_arena + {off16}ULL), {elems}LL);"
            )
    if len(mut_fp16_specs) >= 2:
        # Fuse all mutable FP32->BF16/FP16 weight conversions into a single
        # batched kernel launch (eliminates 16..200+ tiny cast launches/step).
        conv_op_b = "__float2bfloat16" if lowp_ty == "__nv_bfloat16" else "__float2half"
        mut_tbl = ",\n  ".join(
            f"{{{s_off}ULL, {d_off}ULL, {el}LL}}" for s_off, d_off, el in mut_fp16_specs
        )
        kernel_defs.append(
            f"""
struct {prefix}MutLowpSpec {{
  size_t src_off;
  size_t dst_off;
  int64_t elems;
}};
static __constant__ {prefix}MutLowpSpec {prefix}kMutLowpSpecs[{len(mut_fp16_specs)}] = {{
  {mut_tbl}
}};
__global__ void {prefix}cast_f32_to_lowp_batch(
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ fp16_weights_arena) {{
  const int item = static_cast<int>(blockIdx.x);
  const {prefix}MutLowpSpec sp = {prefix}kMutLowpSpecs[item];
  const float* __restrict__ src = reinterpret_cast<const float*>(static_arena + sp.src_off);
  {lowp_ty}* __restrict__ dst = reinterpret_cast<{lowp_ty}*>(fp16_weights_arena + sp.dst_off);
  const int64_t n = sp.elems;
  const int64_t n4 = n >> 2;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n4; i += 256LL) {{
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    {lowp_ty} out4[4];
    out4[0] = {conv_op_b}(v.x);
    out4[1] = {conv_op_b}(v.y);
    out4[2] = {conv_op_b}(v.z);
    out4[3] = {conv_op_b}(v.w);
    reinterpret_cast<uint2*>(dst)[i] = *reinterpret_cast<const uint2*>(out4);
  }}
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(threadIdx.x); i < n; i += 256LL) {{
    dst[i] = {conv_op_b}(src[i]);
  }}
}}
"""
        )
        mutable_fp16_eval_stmts.append(
            f"  {prefix}cast_f32_to_lowp_batch<<<{len(mut_fp16_specs)}, 256, 0, stream>>>("
            f"ctx->static_arena, ctx->fp16_weights_arena);"
        )
    elif len(mut_fp16_specs) == 1:
        s_off, d_off, el = mut_fp16_specs[0]
        mutable_fp16_eval_stmts.append(
            f"  {lowp_cast_kname}<<<static_cast<int>(({el}LL + 1023LL) / 1024LL), 256, 0, stream>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {s_off}ULL), "
            f"reinterpret_cast<{lowp_ty}*>(ctx->fp16_weights_arena + {d_off}ULL), {el}LL);"
        )

    if batched_static_zero_ranges:
        z_items = sorted(batched_static_zero_ranges.items())
        if len(z_items) >= 2:
            z_tbl = ",\n  ".join(
                f"{{{z_off}ULL, {z_nb}ULL}}" for z_off, z_nb in z_items
            )
            kernel_defs.append(
                f"""
struct {prefix}StaticZeroSpec {{
  size_t off;
  size_t nbytes;
}};
static __constant__ {prefix}StaticZeroSpec {prefix}kStaticZeroSpecs[{len(z_items)}] = {{
  {z_tbl}
}};
__global__ void {prefix}zero_static_batch(uint8_t* __restrict__ static_arena) {{
  const int item = static_cast<int>(blockIdx.x);
  const {prefix}StaticZeroSpec sp = {prefix}kStaticZeroSpecs[item];
  uint8_t* __restrict__ dst = static_arena + sp.off;
  const size_t nb = sp.nbytes;
  const size_t n16 = nb >> 4;
  uint4* dst16 = reinterpret_cast<uint4*>(dst);
  const uint4 z16 = make_uint4(0u, 0u, 0u, 0u);
  for (size_t i = static_cast<size_t>(threadIdx.x); i < n16; i += 128ULL) dst16[i] = z16;
  for (size_t i = (n16 << 4) + static_cast<size_t>(threadIdx.x); i < nb; i += 128ULL) dst[i] = 0;
}}
"""
            )
            mutable_fp16_eval_stmts.append(
                f"  {prefix}zero_static_batch<<<{len(z_items)}, 128, 0, stream>>>(ctx->static_arena);"
            )
        else:
            z_off, z_nb = z_items[0]
            mutable_fp16_eval_stmts.append(
                f"  cudaMemsetAsync(ctx->static_arena + {z_off}ULL, 0, {z_nb}ULL, stream);"
            )

    dyn_spec_init = ",\n  ".join(
        f"{{{sid}, {bpu}ULL, {first}, {last}, {chunk_slot_caps.get(sl_idx, 0)}LL}}"
        for sl_idx, (sid, bpu, first, last) in enumerate(dyn_slot_specs)
    )
    pub_slot_init = ",\n  ".join(
        f"{{{1 if is_d else 0}, {val}ULL, {nb}ULL}}" for is_d, val, nb in public_slots
    )

    n_sym_id = sym_ids.get("N", -1)
    if use_lowp_gemm and (fp16_scratch_by_sym or fp16_scratch_static > 0):
        need_lines = [
            f"  size_t fp16_need = {fp16_scratch_static}ULL * sizeof({lowp_ty});"
        ]
        for m_sid, factor in sorted(fp16_scratch_by_sym.items()):
            need_lines.append(
                f"  {{\n"
                f"    const size_t _ext_m = static_cast<size_t>(next_extents[{m_sid}]);\n"
                f"    const size_t _fac_m = static_cast<size_t>({factor}ULL);\n"
                f"    const size_t _pad_m = static_cast<size_t>({fp16_scratch_pad}ULL);\n"
                f"    const size_t _max_el = std::numeric_limits<size_t>::max() / sizeof({lowp_ty});\n"
                f"    if (_pad_m > _max_el || (_fac_m > 0 && _ext_m > (_max_el - _pad_m) / _fac_m)) return -5;\n"
                f"    const size_t _cand_m = (_ext_m * _fac_m + _pad_m) * sizeof({lowp_ty});\n"
                f"    fp16_need = std::max(fp16_need, _cand_m);\n"
                f"  }}"
            )
        need_lines.extend(
            [
                f"  if (peak > std::numeric_limits<size_t>::max() - {ALIGNMENT - 1}ULL) return -5;",
                f"  peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;",
                "  next_fp16_scratch_offset = peak;",
                "  if (fp16_need > std::numeric_limits<size_t>::max() - peak) return -5;",
                "  peak += fp16_need;",
            ]
        )
        fp16_scratch_code = "\n".join(need_lines)
    else:
        fp16_scratch_code = "  next_fp16_scratch_offset = 0ULL;"

    mlp_scratch_code = (
        f"  if (next_extents[{n_sym_id}] > 0) {{\n"
        f"    const size_t _n_mlp = static_cast<size_t>(next_extents[{n_sym_id}]);\n"
        f"    const size_t _row_b = {mlp_scratch_width}ULL * sizeof(float);\n"
        f"    if (_row_b > 0 && _n_mlp > (std::numeric_limits<size_t>::max() - 255ULL) / _row_b) return -5;\n"
        f"    const size_t bstr = (_n_mlp * _row_b + 255ULL) & ~255ULL;\n"
        f"    if (bstr > std::numeric_limits<size_t>::max() / {mlp_scratch_bufs}ULL) return -5;\n"
        f"    const size_t _mlp_tot = {mlp_scratch_bufs}ULL * bstr;\n"
        f"    if (peak > std::numeric_limits<size_t>::max() - {ALIGNMENT - 1}ULL) return -5;\n"
        f"    peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;\n"
        f"    next_mlp_scratch_offset = peak;\n"
        f"    if (_mlp_tot > std::numeric_limits<size_t>::max() - peak) return -5;\n"
        f"    peak += _mlp_tot;\n"
        f"  }} else {{\n"
        f"    next_mlp_scratch_offset = 0ULL;\n"
        f"  }}"
        if (mlp_match is not None and mlp_scratch_bufs > 0 and n_sym_id >= 0)
        else "  next_mlp_scratch_offset = 0ULL;"
    )

    if uses_lowp_bcast_a_gemm:
        kernel_defs.insert(
            0,
            f"""
template <int M_DIM, int N_DIM, int K_DIM, bool TRANS_A, bool A_LOWP, bool B_LOWP, bool OUT_LOWP, bool BETA1>
__global__ void __launch_bounds__(256) {prefix}lowp_bcast_a_batched_gemm(
    int B, float alpha,
    const void* __restrict__ A_in,
    const void* __restrict__ B_in,
    void* __restrict__ C_out) {{
  constexpr int kCols2 = N_DIM >> 1;
  constexpr int kBPerBlk = (kCols2 <= 64) ? 4 : ((kCols2 <= 128) ? 2 : 1);
  constexpr int kTotalA = M_DIM * K_DIM;
  __shared__ float a_sm[M_DIM][K_DIM];
  const int tid = threadIdx.x;
  for (int idx = tid; idx < kTotalA; idx += blockDim.x) {{
    float av;
    if constexpr (A_LOWP) {{
      av = {lowp_1_to_f}(reinterpret_cast<const {lowp_ty}*>(A_in)[idx]);
    }} else {{
      av = reinterpret_cast<const float*>(A_in)[idx];
    }}
    if constexpr (TRANS_A) {{
      const int kk = idx / M_DIM;
      const int mm = idx - kk * M_DIM;
      a_sm[mm][kk] = av;
    }} else {{
      const int mm = idx / K_DIM;
      const int kk = idx - mm * K_DIM;
      a_sm[mm][kk] = av;
    }}
  }}
  __syncthreads();
  const int sub_b = tid / kCols2;
  const int col2 = tid - sub_b * kCols2;
  const int64_t b = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kBPerBlk) + static_cast<int64_t>(sub_b);
  if (sub_b >= kBPerBlk || b >= static_cast<int64_t>(B)) return;
  if constexpr (B_LOWP) {{
    // Vectorized 2-column lowp2 loads (1 reg/k) with compile-time unrolled K
    // indexing so b_reg16 stays 100% in hardware registers (zero local spill).
    {lowp_ty2} b_reg16[K_DIM];
    const {lowp_ty2}* __restrict__ b_lp2 = reinterpret_cast<const {lowp_ty2}*>(B_in);
#pragma unroll
    for (int k = 0; k < K_DIM; ++k) {{
      b_reg16[k] = __ldg(b_lp2 + (b * K_DIM + k) * kCols2 + col2);
    }}
#pragma unroll
    for (int m = 0; m < M_DIM; ++m) {{
      float acc0 = 0.0f;
      float acc1 = 0.0f;
#pragma unroll
      for (int k = 0; k < K_DIM; ++k) {{
        const float av = a_sm[m][k];
        if (av != 0.0f) {{
          const float2 bv = {lowp_2_to_f2}(b_reg16[k]);
          acc0 = fmaf(av, bv.x, acc0);
          acc1 = fmaf(av, bv.y, acc1);
        }}
      }}
      float v0 = alpha * acc0;
      float v1 = alpha * acc1;
      const int64_t c_idx2 = (b * M_DIM + m) * kCols2 + col2;
      if constexpr (OUT_LOWP) {{
        {lowp_ty2}* c_lp2 = reinterpret_cast<{lowp_ty2}*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = {lowp_2_to_f2}(c_lp2[c_idx2]);
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_lp2[c_idx2] = {lowp_f2_to_2}(make_float2(v0, v1));
      }} else {{
        float2* c_f2 = reinterpret_cast<float2*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = c_f2[c_idx2];
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_f2[c_idx2] = make_float2(v0, v1);
      }}
    }}
  }} else {{
    float2 b_reg[K_DIM];
    const float2* __restrict__ b_f2 = reinterpret_cast<const float2*>(B_in);
#pragma unroll
    for (int k = 0; k < K_DIM; ++k) {{
      b_reg[k] = __ldg(b_f2 + (b * K_DIM + k) * kCols2 + col2);
    }}
#pragma unroll
    for (int m = 0; m < M_DIM; ++m) {{
      float acc0 = 0.0f;
      float acc1 = 0.0f;
#pragma unroll
      for (int k = 0; k < K_DIM; ++k) {{
        const float av = a_sm[m][k];
        if (av != 0.0f) {{
          acc0 = fmaf(av, b_reg[k].x, acc0);
          acc1 = fmaf(av, b_reg[k].y, acc1);
        }}
      }}
      float v0 = alpha * acc0;
      float v1 = alpha * acc1;
      const int64_t c_idx2 = (b * M_DIM + m) * kCols2 + col2;
      if constexpr (OUT_LOWP) {{
        {lowp_ty2}* c_lp2 = reinterpret_cast<{lowp_ty2}*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = {lowp_2_to_f2}(c_lp2[c_idx2]);
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_lp2[c_idx2] = {lowp_f2_to_2}(make_float2(v0, v1));
      }} else {{
        float2* c_f2 = reinterpret_cast<float2*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = c_f2[c_idx2];
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_f2[c_idx2] = make_float2(v0, v1);
      }}
    }}
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_wmma:
        kernel_defs.insert(
            0,
            f"""
template <typename T_WMMA, typename TA, typename TB, int BM, int BN>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_wmma(
    int M, int N, int64_t K, float alpha,
    const TA* __restrict__ A,
    const TB* __restrict__ B,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  constexpr int kM_T = BM / 16;
  constexpr int kN_T = BN / 16;
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = (kMN_T == 1) ? 128 : ((kMN_T == 16) ? 32 : 64);
  constexpr int kSA = BM + 8;
  constexpr int kSB = BN + 8;
  constexpr int kTileElems = BM * BN;
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(T_WMMA);
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  T_WMMA* sm_base = reinterpret_cast<T_WMMA*>(sm_buf);
  const int b_idx = static_cast<int>(blockIdx.z) / split_k;
  const int sk_idx = static_cast<int>(blockIdx.z) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(M) * static_cast<int64_t>(ldc);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool a_vec8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & 15u) == 0u);
  const bool b_vec8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & 15u) == 0u);
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
  const T_WMMA zval = {prefix}dynk_zero<T_WMMA>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, T_WMMA, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, T_WMMA, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  constexpr int kAgroups8 = kBK * (BM >> 3);
  constexpr int kBgroups8 = kBK * (BN >> 3);
  constexpr int kAcols8 = BM >> 3;
  constexpr int kBcols8 = BN >> 3;
  auto compute_stage = [&](const T_WMMA* sA_c, const T_WMMA* sB_c) {{
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      const int wm = (warp_id >> 1) * 16;
      const int wn = (warp_id & 1) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
  }};
  if constexpr (sizeof(TA) == sizeof(T_WMMA) && sizeof(TB) == sizeof(T_WMMA)) {{
    if (a_vec8 && b_vec8) {{
      // 2-stage cp.async.cg double-buffered pipeline: bypasses register file for
      // A/B loads, cuts per-tile barriers in half (1 __syncthreads per kBK), and
      // overlaps next-tile HBM fetches with current-tile Tensor Core MMA.
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        T_WMMA* sA_s = sm_base + stage * kStageElems;
        T_WMMA* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool ok = (kc < k_end) && (m0 + c8 + 7 < M);
          const void* gp = ok ? static_cast<const void*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8) : static_cast<const void*>(Ab);
          {prefix}dynk_cp_async_cg_16(sA_s + r * kSA + c8, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool ok = (kc < k_end) && (n0 + c8 + 7 < N);
          const void* gp = ok ? static_cast<const void*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8) : static_cast<const void*>(Bb);
          {prefix}dynk_cp_async_cg_16(sB_s + r * kSB + c8, gp, ok);
        }}
        asm volatile("cp.async.commit_group;\\n");
      }};
      const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
      issue_async_stage(0, k_start);
      asm volatile("cp.async.wait_group 0;\\n");
      __syncthreads();
      for (int64_t it = 0; it < n_iters; ++it) {{
        const int cur = static_cast<int>(it & 1LL);
        const int nxt = cur ^ 1;
        if (it + 1 < n_iters) {{
          issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
        }}
        const T_WMMA* sA_c = sm_base + cur * kStageElems;
        const T_WMMA* sB_c = sA_c + kBK * kSA;
        compute_stage(sA_c, sB_c);
        if (it + 1 < n_iters) {{
          asm volatile("cp.async.wait_group 0;\\n");
          __syncthreads();
        }}
      }}
      __syncthreads();
    }} else {{
      T_WMMA* sA = sm_base;
      T_WMMA* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk + r;
          if (kc < k_end && a_vec8 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint4*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint4*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
          }} else if (kc < k_end && a_vec4 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint2*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
            *reinterpret_cast<uint2*>(sA + r * kSA + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? reinterpret_cast<const T_WMMA*>(Ab)[kc * static_cast<int64_t>(M) + m0 + c8 + q] : zval;
            }}
          }}
        }}
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk + r;
          if (kc < k_end && b_vec8 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint4*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint4*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
          }} else if (kc < k_end && b_vec4 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint2*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
            *reinterpret_cast<uint2*>(sB + r * kSB + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? reinterpret_cast<const T_WMMA*>(Bb)[kc * static_cast<int64_t>(N) + n0 + c8 + q] : zval;
            }}
          }}
        }}
        __syncthreads();
        compute_stage(sA, sB);
        __syncthreads();
      }}
    }}
  }} else {{
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAgroups8; g += 256) {{
        const int r = g / kAcols8;
        const int c8 = (g - r * kAcols8) << 3;
        const int64_t kc = kk + r;
        if constexpr (sizeof(TA) == sizeof(T_WMMA)) {{
          if (kc < k_end && a_vec8 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint4*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint4*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
          }} else if (kc < k_end && a_vec4 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint2*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
            *reinterpret_cast<uint2*>(sA + r * kSA + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? reinterpret_cast<const T_WMMA*>(Ab)[kc * static_cast<int64_t>(M) + m0 + c8 + q] : zval;
            }}
          }}
        }} else {{
          if (kc < k_end && a_vec4 && (m0 + c8 + 7 < M)) {{
            float v0[4], v1[4];
            {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + c8, v0);
            {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + 4, v1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              sA[r * kSA + c8 + q] = {prefix}dynk_from_f32<T_WMMA>(v0[q]);
              sA[r * kSA + c8 + 4 + q] = {prefix}dynk_from_f32<T_WMMA>(v1[q]);
            }}
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + q))) : zval;
            }}
          }}
        }}
      }}
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
        if constexpr (sizeof(TB) == sizeof(T_WMMA)) {{
          if (kc < k_end && b_vec8 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint4*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint4*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
          }} else if (kc < k_end && b_vec4 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint2*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
            *reinterpret_cast<uint2*>(sB + r * kSB + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? reinterpret_cast<const T_WMMA*>(Bb)[kc * static_cast<int64_t>(N) + n0 + c8 + q] : zval;
            }}
          }}
        }} else {{
          if (kc < k_end && b_vec4 && (n0 + c8 + 7 < N)) {{
            float v0[4], v1[4];
            {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + c8, v0);
            {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + 4, v1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              sB[r * kSB + c8 + q] = {prefix}dynk_from_f32<T_WMMA>(v0[q]);
              sB[r * kSB + c8 + 4 + q] = {prefix}dynk_from_f32<T_WMMA>(v1[q]);
            }}
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + q))) : zval;
            }}
          }}
        }}
      }}
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
  }}
  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * BN + wn, fc0, BN, nvcuda::wmma::mem_row_major);
  }} else {{
    const int wm = (warp_id >> 1) * 16;
    const int wn = (warp_id & 1) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * BN + wn, fc0, BN, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * BN + wn + 16, fc1, BN, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = m0 + (e / BN);
    const int c = n0 + (e - (e / BN) * BN);
    if (r < M && c < N) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      const float v = alpha * sum;
      if (write_direct) Cb[r * ldc + c] = v;
      else atomicAdd(Cb + r * ldc + c, v);
    }}
  }}
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_64:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int BM = 64>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_64x64(
    int M, int N, int64_t K, float alpha,
    const TA* __restrict__ A,
    const TB* __restrict__ B,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct) {{
  constexpr int kKSplit = 64 / BM;
  constexpr int kBK = 32;
  constexpr int kKPerGrp = kBK / kKSplit;
  constexpr int kSA = BM + 4;
  constexpr int kSB = 68;
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * BM * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sm_base = reinterpret_cast<float*>(sm_buf);
  const int b_idx = static_cast<int>(blockIdx.z) / split_k;
  const int sk_idx = static_cast<int>(blockIdx.z) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(M) * static_cast<int64_t>(ldc);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / (BM * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * (BM * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
  constexpr int kAGrps = kBK * (BM >> 2);
  constexpr int kBGrps = kBK * 16;
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
  auto compute_tile = [&](const float* sA_c, const float* sB_c) {{
#pragma unroll
    for (int k = 0; k < kKPerGrp; ++k) {{
      const float4 va = *reinterpret_cast<const float4*>(sA_c + (k_lo + k) * kSA + ty * 4);
      const float4 vb = *reinterpret_cast<const float4*>(sB_c + (k_lo + k) * kSB + tx * 4);
      acc[0][0] = fmaf(va.x, vb.x, acc[0][0]); acc[0][1] = fmaf(va.x, vb.y, acc[0][1]); acc[0][2] = fmaf(va.x, vb.z, acc[0][2]); acc[0][3] = fmaf(va.x, vb.w, acc[0][3]);
      acc[1][0] = fmaf(va.y, vb.x, acc[1][0]); acc[1][1] = fmaf(va.y, vb.y, acc[1][1]); acc[1][2] = fmaf(va.y, vb.z, acc[1][2]); acc[1][3] = fmaf(va.y, vb.w, acc[1][3]);
      acc[2][0] = fmaf(va.z, vb.x, acc[2][0]); acc[2][1] = fmaf(va.z, vb.y, acc[2][1]); acc[2][2] = fmaf(va.z, vb.z, acc[2][2]); acc[2][3] = fmaf(va.z, vb.w, acc[2][3]);
      acc[3][0] = fmaf(va.w, vb.x, acc[3][0]); acc[3][1] = fmaf(va.w, vb.y, acc[3][1]); acc[3][2] = fmaf(va.w, vb.z, acc[3][2]); acc[3][3] = fmaf(va.w, vb.w, acc[3][3]);
    }}
  }};
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  if constexpr (sizeof(TA) == 4 && sizeof(TB) == 4) {{
    if (a_vec4 && b_vec4) {{
      // 2-stage cp.async.cg double-buffered pipeline for FP32 dynamic-K GEMM:
      // overlaps global A/B fetches with 4x4 register-blocked FMA and halves barriers.
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        float* sA_s = sm_base + stage * kStageElems;
        float* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk_s + lr;
          const bool ok = (kc < k_end) && (m0 + lc4 + 3 < M);
          const void* gp = ok ? static_cast<const void*>(Ab + kc * static_cast<int64_t>(M) + m0 + lc4) : static_cast<const void*>(Ab);
          {prefix}dynk_cp_async_cg_16(sA_s + lr * kSA + lc4, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int64_t kc = kk_s + lr;
          const bool ok = (kc < k_end) && (n0 + lc4 + 3 < N);
          const void* gp = ok ? static_cast<const void*>(Bb + kc * static_cast<int64_t>(N) + n0 + lc4) : static_cast<const void*>(Bb);
          {prefix}dynk_cp_async_cg_16(sB_s + lr * kSB + lc4, gp, ok);
        }}
        asm volatile("cp.async.commit_group;\\n");
      }};
      const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
      issue_async_stage(0, k_start);
      asm volatile("cp.async.wait_group 0;\\n");
      __syncthreads();
      for (int64_t it = 0; it < n_iters; ++it) {{
        const int cur = static_cast<int>(it & 1LL);
        const int nxt = cur ^ 1;
        if (it + 1 < n_iters) {{
          issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
        }}
        const float* sA_c = sm_base + cur * kStageElems;
        const float* sB_c = sA_c + kBK * kSA;
        compute_tile(sA_c, sB_c);
        if (it + 1 < n_iters) {{
          asm volatile("cp.async.wait_group 0;\\n");
          __syncthreads();
        }}
      }}
      if constexpr (kKSplit > 1) __syncthreads();
    }} else {{
      float* sA = sm_base;
      float* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk + lr;
          float va[4];
          if (kc < k_end && a_vec4 && (m0 + lc4 + 3 < M)) {{
            {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + lc4, va);
          }} else {{
#pragma unroll
            for (int c = 0; c < 4; ++c) {{
              va[c] = (kc < k_end && m0 + lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(Ab + kc * static_cast<int64_t>(M) + m0 + lc4 + c)) : 0.0f;
            }}
          }}
          *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int64_t kc = kk + lr;
          float vb[4];
          if (kc < k_end && b_vec4 && (n0 + lc4 + 3 < N)) {{
            {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + lc4, vb);
          }} else {{
#pragma unroll
            for (int c = 0; c < 4; ++c) {{
              vb[c] = (kc < k_end && n0 + lc4 + c < N) ? {prefix}dynk_to_f32(__ldg(Bb + kc * static_cast<int64_t>(N) + n0 + lc4 + c)) : 0.0f;
            }}
          }}
          *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
        }}
        __syncthreads();
        compute_tile(sA, sB);
        __syncthreads();
      }}
    }}
  }} else
#endif
  {{
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAGrps; g += 256) {{
        const int lr = g / (BM >> 2);
        const int lc4 = (g - lr * (BM >> 2)) << 2;
        const int64_t kc = kk + lr;
        float va[4];
        if (kc < k_end && a_vec4 && (m0 + lc4 + 3 < M)) {{
          {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + lc4, va);
        }} else {{
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            va[c] = (kc < k_end && m0 + lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(Ab + kc * static_cast<int64_t>(M) + m0 + lc4 + c)) : 0.0f;
          }}
        }}
        *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
      }}
#pragma unroll
      for (int g = tid; g < kBGrps; g += 256) {{
        const int lr = g >> 4;
        const int lc4 = (g & 15) << 2;
        const int64_t kc = kk + lr;
        float vb[4];
        if (kc < k_end && b_vec4 && (n0 + lc4 + 3 < N)) {{
          {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + lc4, vb);
        }} else {{
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            vb[c] = (kc < k_end && n0 + lc4 + c < N) ? {prefix}dynk_to_f32(__ldg(Bb + kc * static_cast<int64_t>(N) + n0 + lc4 + c)) : 0.0f;
          }}
        }}
        *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
      }}
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
  }}
  if constexpr (kKSplit == 1) {{
    if (write_direct) {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < M) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < N) Cb[r * ldc + c] = alpha * acc[i][j];
          }}
        }}
      }}
    }} else {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < M) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < N) atomicAdd(Cb + r * ldc + c, alpha * acc[i][j]);
          }}
        }}
      }}
    }}
  }} else {{
    float* sm_r = reinterpret_cast<float*>(sm_buf);
    constexpr int kTileElems = BM * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      *reinterpret_cast<float4*>(sm_r + grp * kTileElems + (ty * 4 + i) * 64 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }}
    __syncthreads();
    for (int e = tid; e < kTileElems; e += 256) {{
      const int r = m0 + (e >> 6);
      const int c = n0 + (e & 63);
      if (r < M && c < N) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        const float v = alpha * sum;
        if (write_direct) Cb[r * ldc + c] = v;
        else atomicAdd(Cb + r * ldc + c, v);
      }}
    }}
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_wmma_b2:
        kernel_defs.insert(
            0,
            f"""
template <typename T_WMMA, typename TA, typename TB, int BM, int BN>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_wmma_b2(
    int M, int N0, int N1, int64_t K, float alpha0, float alpha1,
    const TA* __restrict__ A,
    const TB* __restrict__ B0,
    const TB* __restrict__ B1,
    float* __restrict__ C0, int ldc0,
    float* __restrict__ C1, int ldc1,
    int split_k, int write_direct0, int write_direct1) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const int N = N0 + N1;
  constexpr int kM_T = BM / 16;
  constexpr int kN_T = BN / 16;
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = (kMN_T == 1) ? 128 : ((kMN_T == 16 || BN == 128) ? 32 : 64);
  constexpr int kSA = BM + 8;
  constexpr int kSB = BN + 8;
  constexpr int kTileElems = BM * BN;
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(T_WMMA);
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  T_WMMA* sm_base = reinterpret_cast<T_WMMA*>(sm_buf);
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool a_vec8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  const bool b0_vec8 = ((N0 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec8 = ((N1 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
  const T_WMMA zval = {prefix}dynk_zero<T_WMMA>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, T_WMMA, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, T_WMMA, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  constexpr int kAgroups8 = kBK * (BM >> 3);
  constexpr int kBgroups8 = kBK * (BN >> 3);
  constexpr int kAcols8 = BM >> 3;
  constexpr int kBcols8 = BN >> 3;
  auto compute_stage = [&](const T_WMMA* sA_c, const T_WMMA* sB_c) {{
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      constexpr int kNPairs = kN_T / 2;
      const int wm = (warp_id / kNPairs) * 16;
      const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
  }};
  if constexpr (sizeof(TA) == sizeof(T_WMMA) && sizeof(TB) == sizeof(T_WMMA)) {{
    if (a_vec8 && b0_vec8 && b1_vec8) {{
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        T_WMMA* sA_s = sm_base + stage * kStageElems;
        T_WMMA* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool ok = (kc < k_end) && (c8 + 7 < M);
          const void* gp = ok ? static_cast<const void*>(A + kc * static_cast<int64_t>(M) + c8) : static_cast<const void*>(A);
          {prefix}dynk_cp_async_cg_16(sA_s + r * kSA + c8, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool in0 = (c8 < N0);
          const bool ok = (kc < k_end) && (c8 + 7 < N);
          const void* gp = ok
              ? (in0 ? static_cast<const void*>(B0 + kc * static_cast<int64_t>(N0) + c8)
                     : static_cast<const void*>(B1 + kc * static_cast<int64_t>(N1) + (c8 - N0)))
              : static_cast<const void*>(B0);
          {prefix}dynk_cp_async_cg_16(sB_s + r * kSB + c8, gp, ok);
        }}
        asm volatile("cp.async.commit_group;\\n");
      }};
      const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
      issue_async_stage(0, k_start);
      asm volatile("cp.async.wait_group 0;\\n");
      __syncthreads();
      for (int64_t it = 0; it < n_iters; ++it) {{
        const int cur = static_cast<int>(it & 1LL);
        const int nxt = cur ^ 1;
        if (it + 1 < n_iters) {{
          issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
        }}
        const T_WMMA* sA_c = sm_base + cur * kStageElems;
        const T_WMMA* sB_c = sA_c + kBK * kSA;
        compute_stage(sA_c, sB_c);
        if (it + 1 < n_iters) {{
          asm volatile("cp.async.wait_group 0;\\n");
          __syncthreads();
        }}
      }}
      __syncthreads();
    }} else {{
      T_WMMA* sA = sm_base;
      T_WMMA* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk + r;
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sA[r * kSA + c8 + q] = (kc < k_end && c8 + q < M) ? reinterpret_cast<const T_WMMA*>(A)[kc * static_cast<int64_t>(M) + c8 + q] : zval;
          }}
        }}
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk + r;
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            const int cc = c8 + q;
            sB[r * kSB + cc] = (kc < k_end && cc < N)
                ? (cc < N0 ? reinterpret_cast<const T_WMMA*>(B0)[kc * static_cast<int64_t>(N0) + cc]
                           : reinterpret_cast<const T_WMMA*>(B1)[kc * static_cast<int64_t>(N1) + (cc - N0)])
                : zval;
          }}
        }}
        __syncthreads();
        compute_stage(sA, sB);
        __syncthreads();
      }}
    }}
  }} else {{
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAgroups8; g += 256) {{
        const int r = g / kAcols8;
        const int c8 = (g - r * kAcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          sA[r * kSA + c8 + q] = (kc < k_end && c8 + q < M) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + c8 + q))) : zval;
        }}
      }}
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          const int cc = c8 + q;
          sB[r * kSB + cc] = (kc < k_end && cc < N)
              ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0)))))
              : zval;
        }}
      }}
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
  }}
  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * BN + wn, fc0, BN, nvcuda::wmma::mem_row_major);
  }} else {{
    constexpr int kNPairs = kN_T / 2;
    const int wm = (warp_id / kNPairs) * 16;
    const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * BN + wn, fc0, BN, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * BN + wn + 16, fc1, BN, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = e / BN;
    const int c = e - r * BN;
    if (r < M && c < N) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      if (c < N0) {{
        const float v = alpha0 * sum;
        if (write_direct0) C0[r * ldc0 + c] = v;
        else atomicAdd(C0 + r * ldc0 + c, v);
      }} else {{
        const float v = alpha1 * sum;
        const int c1 = c - N0;
        if (write_direct1) C1[r * ldc1 + c1] = v;
        else atomicAdd(C1 + r * ldc1 + c1, v);
      }}
    }}
  }}
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_64_b2:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int BM = 64>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_64x64_b2(
    int M, int N0, int N1, int64_t K, float alpha0, float alpha1,
    const TA* __restrict__ A,
    const TB* __restrict__ B0,
    const TB* __restrict__ B1,
    float* __restrict__ C0, int ldc0,
    float* __restrict__ C1, int ldc1,
    int split_k, int write_direct0, int write_direct1) {{
  const int N = N0 + N1;
  const int col0 = static_cast<int>(blockIdx.x) * 64;
  constexpr int kKSplit = 64 / BM;
  constexpr int kBK = 32;
  constexpr int kKPerGrp = kBK / kKSplit;
  constexpr int kSA = BM + 4;
  constexpr int kSB = 68;
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * BM * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sm_base = reinterpret_cast<float*>(sm_buf);
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / (BM * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * (BM * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  const bool b0_vec4 = ((N0 & 3) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec4 = ((N1 & 3) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
  constexpr int kAGrps = kBK * (BM >> 2);
  constexpr int kBGrps = kBK * 16;
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
  auto compute_tile = [&](const float* sA_c, const float* sB_c) {{
#pragma unroll
    for (int k = 0; k < kKPerGrp; ++k) {{
      const float4 va = *reinterpret_cast<const float4*>(sA_c + (k_lo + k) * kSA + ty * 4);
      const float4 vb = *reinterpret_cast<const float4*>(sB_c + (k_lo + k) * kSB + tx * 4);
      acc[0][0] = fmaf(va.x, vb.x, acc[0][0]); acc[0][1] = fmaf(va.x, vb.y, acc[0][1]); acc[0][2] = fmaf(va.x, vb.z, acc[0][2]); acc[0][3] = fmaf(va.x, vb.w, acc[0][3]);
      acc[1][0] = fmaf(va.y, vb.x, acc[1][0]); acc[1][1] = fmaf(va.y, vb.y, acc[1][1]); acc[1][2] = fmaf(va.y, vb.z, acc[1][2]); acc[1][3] = fmaf(va.y, vb.w, acc[1][3]);
      acc[2][0] = fmaf(va.z, vb.x, acc[2][0]); acc[2][1] = fmaf(va.z, vb.y, acc[2][1]); acc[2][2] = fmaf(va.z, vb.z, acc[2][2]); acc[2][3] = fmaf(va.z, vb.w, acc[2][3]);
      acc[3][0] = fmaf(va.w, vb.x, acc[3][0]); acc[3][1] = fmaf(va.w, vb.y, acc[3][1]); acc[3][2] = fmaf(va.w, vb.z, acc[3][2]); acc[3][3] = fmaf(va.w, vb.w, acc[3][3]);
    }}
  }};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (sizeof(TA) == sizeof(float) && sizeof(TB) == sizeof(float)) {{
    if (a_vec4 && b0_vec4 && b1_vec4) {{
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        float* sA_s = sm_base + stage * kStageElems;
        float* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk_s + lr;
          const bool ok = (kc < k_end) && (lc4 + 3 < M);
          const void* gp = ok ? static_cast<const void*>(A + kc * static_cast<int64_t>(M) + lc4) : static_cast<const void*>(A);
          {prefix}dynk_cp_async_cg_16(sA_s + lr * kSA + lc4, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int gc4 = col0 + lc4;
          const int64_t kc = kk_s + lr;
          const bool in0 = (gc4 < N0);
          const bool ok = (kc < k_end) && (gc4 + 3 < N);
          const void* gp = ok
              ? (in0 ? static_cast<const void*>(B0 + kc * static_cast<int64_t>(N0) + gc4)
                     : static_cast<const void*>(B1 + kc * static_cast<int64_t>(N1) + (gc4 - N0)))
              : static_cast<const void*>(B0);
          {prefix}dynk_cp_async_cg_16(sB_s + lr * kSB + lc4, gp, ok);
        }}
        asm volatile("cp.async.commit_group;\\n");
      }};
      const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
      issue_async_stage(0, k_start);
      asm volatile("cp.async.wait_group 0;\\n");
      __syncthreads();
      for (int64_t it = 0; it < n_iters; ++it) {{
        const int cur = static_cast<int>(it & 1LL);
        const int nxt = cur ^ 1;
        if (it + 1 < n_iters) {{
          issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
        }}
        const float* sA_c = sm_base + cur * kStageElems;
        const float* sB_c = sA_c + kBK * kSA;
        compute_tile(sA_c, sB_c);
        if (it + 1 < n_iters) {{
          asm volatile("cp.async.wait_group 0;\\n");
          __syncthreads();
        }}
      }}
      if constexpr (kKSplit > 1) __syncthreads();
    }} else {{
      float* sA = sm_base;
      float* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk + lr;
          float va[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            va[c] = (kc < k_end && lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + lc4 + c)) : 0.0f;
          }}
          *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int64_t kc = kk + lr;
          float vb[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            const int cc = col0 + lc4 + c;
            vb[c] = (kc < k_end && cc < N)
                ? {prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0))))
                : 0.0f;
          }}
          *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
        }}
        __syncthreads();
        compute_tile(sA, sB);
        __syncthreads();
      }}
    }}
  }} else
#endif
  {{
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAGrps; g += 256) {{
        const int lr = g / (BM >> 2);
        const int lc4 = (g - lr * (BM >> 2)) << 2;
        const int64_t kc = kk + lr;
        float va[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          va[c] = (kc < k_end && lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + lc4 + c)) : 0.0f;
        }}
        *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
      }}
#pragma unroll
      for (int g = tid; g < kBGrps; g += 256) {{
        const int lr = g >> 4;
        const int lc4 = (g & 15) << 2;
        const int64_t kc = kk + lr;
        float vb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          const int cc = col0 + lc4 + c;
          vb[c] = (kc < k_end && cc < N)
              ? {prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0))))
              : 0.0f;
        }}
        *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
      }}
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
  }}
  if constexpr (kKSplit == 1) {{
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      const int r = ty * 4 + i;
      if (r < M) {{
#pragma unroll
        for (int j = 0; j < 4; ++j) {{
          const int c = col0 + tx * 4 + j;
          if (c < N) {{
            if (c < N0) {{
              const float v = alpha0 * acc[i][j];
              if (write_direct0) C0[r * ldc0 + c] = v;
              else atomicAdd(C0 + r * ldc0 + c, v);
            }} else {{
              const float v = alpha1 * acc[i][j];
              const int c1 = c - N0;
              if (write_direct1) C1[r * ldc1 + c1] = v;
              else atomicAdd(C1 + r * ldc1 + c1, v);
            }}
          }}
        }}
      }}
    }}
  }} else {{
    float* sm_r = reinterpret_cast<float*>(sm_buf);
    constexpr int kTileElems = BM * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      *reinterpret_cast<float4*>(sm_r + grp * kTileElems + (ty * 4 + i) * 64 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }}
    __syncthreads();
    for (int e = tid; e < kTileElems; e += 256) {{
      const int r = e >> 6;
      const int c = col0 + (e & 63);
      if (r < M && c < N) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        if (c < N0) {{
          const float v = alpha0 * sum;
          if (write_direct0) C0[r * ldc0 + c] = v;
          else atomicAdd(C0 + r * ldc0 + c, v);
        }} else {{
          const float v = alpha1 * sum;
          const int c1 = c - N0;
          if (write_direct1) C1[r * ldc1 + c1] = v;
          else atomicAdd(C1 + r * ldc1 + c1, v);
        }}
      }}
    }}
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_wmma or uses_dynk_gemm_tn_64:
        kernel_defs.insert(
            0,
            f"""
__device__ __forceinline__ void {prefix}dynk_cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool pred) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_narrow:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int kMaxM = 32, int kMaxN = 16>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_narrow(
    int M, int N, int64_t K, float alpha,
    const TA* __restrict__ A,
    const TB* __restrict__ B,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct, int transpose_out) {{
  const int b_idx = static_cast<int>(blockIdx.x) / split_k;
  const int sk_idx = static_cast<int>(blockIdx.x) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(transpose_out ? N : M) * static_cast<int64_t>(ldc);
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_r[8][kMaxN][kMaxM];
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  if (a_vec4) {{
    // Vectorized 4-element-per-lane path: 4x wider coalesced global loads (LDG.64/LDG.128),
    // 2x K-loop unrolling for memory latency hiding, and compile-time kMaxN unrolling.
    const int m4 = M >> 2;
    const int m4_pad = (m4 <= 1) ? 1 : ((m4 <= 2) ? 2 : ((m4 <= 4) ? 4 : ((m4 <= 8) ? 8 : 16)));
    const int shift_m4 = (m4 <= 1) ? 0 : ((m4 <= 2) ? 1 : ((m4 <= 4) ? 2 : ((m4 <= 8) ? 3 : 4)));
    const int rows_per_warp = 32 >> shift_m4;
    const int col_m4 = lane & (m4_pad - 1);
    const int sub_r = lane >> shift_m4;
    const int warp_k0 = warp_id * rows_per_warp;
    const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
    const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
    const int n4 = N >> 2;
    const int src_base = sub_r << shift_m4;
    float acc[4][kMaxN];
#pragma unroll
    for (int q = 0; q < 4; ++q) {{
#pragma unroll
      for (int j = 0; j < kMaxN; ++j) acc[q][j] = 0.0f;
    }}
    if (b_vec4 && n4 <= m4_pad) {{
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += 2LL * blk_k_stride) {{
        const int64_t k0 = kb + sub_r;
        const int64_t k1 = k0 + blk_k_stride;
        const bool v0 = (k0 < k_end);
        const bool v1 = (k1 < k_end);
        float a0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float b0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float a1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float b1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        if (v0 && col_m4 < m4) {prefix}dynk_load4(Ab + k0 * static_cast<int64_t>(M) + (col_m4 << 2), a0);
        if (v0 && col_m4 < n4) {prefix}dynk_load4(Bb + k0 * static_cast<int64_t>(N) + (col_m4 << 2), b0);
        if (v1 && col_m4 < m4) {prefix}dynk_load4(Ab + k1 * static_cast<int64_t>(M) + (col_m4 << 2), a1);
        if (v1 && col_m4 < n4) {prefix}dynk_load4(Bb + k1 * static_cast<int64_t>(N) + (col_m4 << 2), b1);
#pragma unroll
        for (int g = 0; g < (kMaxN >> 2); ++g) {{
          if (g < n4) {{
            const float b00 = __shfl_sync(0xffffffffu, b0[0], src_base + g);
            const float b01 = __shfl_sync(0xffffffffu, b0[1], src_base + g);
            const float b02 = __shfl_sync(0xffffffffu, b0[2], src_base + g);
            const float b03 = __shfl_sync(0xffffffffu, b0[3], src_base + g);
            const float b10 = __shfl_sync(0xffffffffu, b1[0], src_base + g);
            const float b11 = __shfl_sync(0xffffffffu, b1[1], src_base + g);
            const float b12 = __shfl_sync(0xffffffffu, b1[2], src_base + g);
            const float b13 = __shfl_sync(0xffffffffu, b1[3], src_base + g);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc[q][g * 4 + 0] = fmaf(a0[q], b00, fmaf(a1[q], b10, acc[q][g * 4 + 0]));
              acc[q][g * 4 + 1] = fmaf(a0[q], b01, fmaf(a1[q], b11, acc[q][g * 4 + 1]));
              acc[q][g * 4 + 2] = fmaf(a0[q], b02, fmaf(a1[q], b12, acc[q][g * 4 + 2]));
              acc[q][g * 4 + 3] = fmaf(a0[q], b03, fmaf(a1[q], b13, acc[q][g * 4 + 3]));
            }}
          }}
        }}
      }}
    }} else if (b_vec4) {{
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
        const int64_t k = kb + sub_r;
        if (k < k_end && col_m4 < m4) {{
          float av[4];
          {prefix}dynk_load4(Ab + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
          for (int g = 0; g < (kMaxN >> 2); ++g) {{
            if (g < n4) {{
              float bv[4];
              {prefix}dynk_load4(Bb + k * static_cast<int64_t>(N) + (g << 2), bv);
#pragma unroll
              for (int q = 0; q < 4; ++q) {{
                acc[q][g * 4 + 0] = fmaf(av[q], bv[0], acc[q][g * 4 + 0]);
                acc[q][g * 4 + 1] = fmaf(av[q], bv[1], acc[q][g * 4 + 1]);
                acc[q][g * 4 + 2] = fmaf(av[q], bv[2], acc[q][g * 4 + 2]);
                acc[q][g * 4 + 3] = fmaf(av[q], bv[3], acc[q][g * 4 + 3]);
              }}
            }}
          }}
        }}
      }}
    }} else {{
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
        const int64_t k = kb + sub_r;
        if (k < k_end && col_m4 < m4) {{
          float av[4];
          {prefix}dynk_load4(Ab + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
          for (int j = 0; j < kMaxN; ++j) {{
            if (j < N) {{
              const float bj = {prefix}dynk_to_f32(__ldg(Bb + k * static_cast<int64_t>(N) + j));
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[q][j] = fmaf(av[q], bj, acc[q][j]);
            }}
          }}
        }}
      }}
    }}
#pragma unroll
    for (int j = 0; j < kMaxN; ++j) {{
      if (j < N) {{
#pragma unroll
        for (int q = 0; q < 4; ++q) {{
          float v = acc[q][j];
          for (int off = 16; off >= m4_pad; off >>= 1) {{
            v += __shfl_down_sync(0xffffffffu, v, off);
          }}
          if (sub_r == 0 && col_m4 < m4) sm_r[warp_id][j][(col_m4 << 2) + q] = v;
        }}
      }}
    }}
  }} else {{
    const int m_pad = (M <= 4) ? 4 : ((M <= 8) ? 8 : ((M <= 16) ? 16 : 32));
    const int shift_m = (M <= 4) ? 2 : ((M <= 8) ? 3 : ((M <= 16) ? 4 : 5));
    const int rows_per_warp = 32 >> shift_m;
    const int col_m = lane & (m_pad - 1);
    const int sub_r = lane >> shift_m;
    const int warp_k0 = warp_id * rows_per_warp;
    const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
    const bool use_shfl_b = (N <= m_pad);
    float acc[kMaxN];
#pragma unroll
    for (int j = 0; j < kMaxN; ++j) acc[j] = 0.0f;
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
      const int64_t k = kb + sub_r;
      const bool valid = (k < k_end);
      const float a_v = (valid && col_m < M) ? {prefix}dynk_to_f32(__ldg(Ab + k * static_cast<int64_t>(M) + col_m)) : 0.0f;
      if (use_shfl_b) {{
        const float b_own = (valid && col_m < N) ? {prefix}dynk_to_f32(__ldg(Bb + k * static_cast<int64_t>(N) + col_m)) : 0.0f;
        const int src_base = sub_r << shift_m;
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {{
          if (j < N) {{
            const float b_j = __shfl_sync(0xffffffffu, b_own, src_base + j);
            acc[j] = fmaf(a_v, b_j, acc[j]);
          }}
        }}
      }} else if (valid) {{
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {{
          if (j < N) {{
            const float b_j = {prefix}dynk_to_f32(__ldg(Bb + k * static_cast<int64_t>(N) + j));
            acc[j] = fmaf(a_v, b_j, acc[j]);
          }}
        }}
      }}
    }}
#pragma unroll
    for (int j = 0; j < kMaxN; ++j) {{
      if (j < N) {{
        float v = acc[j];
        for (int off = 16; off >= m_pad; off >>= 1) {{
          v += __shfl_down_sync(0xffffffffu, v, off);
        }}
        if (sub_r == 0 && col_m < M) sm_r[warp_id][j][col_m] = v;
      }}
    }}
  }}
  __syncthreads();
  const int mn_tot = M * N;
  for (int idx = tid; idx < mn_tot; idx += 256) {{
    const int r_m = idx / N;
    const int r_j = idx - r_m * N;
    float sum = sm_r[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += sm_r[w][r_j][r_m];
    const int out_idx = transpose_out ? (r_j * ldc + r_m) : (r_m * ldc + r_j);
    if (write_direct) Cb[out_idx] = alpha * sum;
    else atomicAdd(Cb + out_idx, alpha * sum);
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_narrow_b2:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int kMaxM = 32, int kMaxN0 = 8, int kMaxN1 = 8>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_narrow_b2(
    int M, int N0, int N1, int64_t K, float alpha0, float alpha1,
    const TA* __restrict__ A,
    const TB* __restrict__ B0,
    const TB* __restrict__ B1,
    float* __restrict__ C0, int ldc0,
    float* __restrict__ C1, int ldc1,
    int split_k) {{
  const int sk_idx = static_cast<int>(blockIdx.x);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_r0[8][kMaxN0][kMaxM];
  __shared__ float sm_r1[8][kMaxN1][kMaxM];
  const int m4 = M >> 2;
  const int n0_4 = N0 >> 2;
  const int n1_4 = N1 >> 2;
  const int m4_pad = (m4 <= 1) ? 1 : ((m4 <= 2) ? 2 : ((m4 <= 4) ? 4 : 8));
  const int shift_m4 = (m4 <= 1) ? 0 : ((m4 <= 2) ? 1 : ((m4 <= 4) ? 2 : 3));
  const int rows_per_warp = 32 >> shift_m4;
  const int col_m4 = lane & (m4_pad - 1);
  const int sub_r = lane >> shift_m4;
  const int warp_k0 = warp_id * rows_per_warp;
  const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
  const int src_base = sub_r << shift_m4;
  float acc0[4][kMaxN0];
  float acc1[4][kMaxN1];
#pragma unroll
  for (int q = 0; q < 4; ++q) {{
#pragma unroll
    for (int j = 0; j < kMaxN0; ++j) acc0[q][j] = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxN1; ++j) acc1[q][j] = 0.0f;
  }}
  if (n0_4 <= m4_pad && n1_4 <= m4_pad) {{
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += 2LL * blk_k_stride) {{
      const int64_t k0 = kb + sub_r;
      const int64_t k1 = k0 + blk_k_stride;
      const bool v0 = (k0 < k_end);
      const bool v1 = (k1 < k_end);
      float a0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float a1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float b0_0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, b0_1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float b1_0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, b1_1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      if (v0 && col_m4 < m4) {prefix}dynk_load4(A + k0 * static_cast<int64_t>(M) + (col_m4 << 2), a0);
      if (v0 && col_m4 < n0_4) {prefix}dynk_load4(B0 + k0 * static_cast<int64_t>(N0) + (col_m4 << 2), b0_0);
      if (v0 && col_m4 < n1_4) {prefix}dynk_load4(B1 + k0 * static_cast<int64_t>(N1) + (col_m4 << 2), b1_0);
      if (v1 && col_m4 < m4) {prefix}dynk_load4(A + k1 * static_cast<int64_t>(M) + (col_m4 << 2), a1);
      if (v1 && col_m4 < n0_4) {prefix}dynk_load4(B0 + k1 * static_cast<int64_t>(N0) + (col_m4 << 2), b0_1);
      if (v1 && col_m4 < n1_4) {prefix}dynk_load4(B1 + k1 * static_cast<int64_t>(N1) + (col_m4 << 2), b1_1);
#pragma unroll
      for (int g = 0; g < (kMaxN0 >> 2); ++g) {{
        if (g < n0_4) {{
          const float u00 = __shfl_sync(0xffffffffu, b0_0[0], src_base + g);
          const float u01 = __shfl_sync(0xffffffffu, b0_0[1], src_base + g);
          const float u02 = __shfl_sync(0xffffffffu, b0_0[2], src_base + g);
          const float u03 = __shfl_sync(0xffffffffu, b0_0[3], src_base + g);
          const float u10 = __shfl_sync(0xffffffffu, b0_1[0], src_base + g);
          const float u11 = __shfl_sync(0xffffffffu, b0_1[1], src_base + g);
          const float u12 = __shfl_sync(0xffffffffu, b0_1[2], src_base + g);
          const float u13 = __shfl_sync(0xffffffffu, b0_1[3], src_base + g);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            acc0[q][g * 4 + 0] = fmaf(a0[q], u00, fmaf(a1[q], u10, acc0[q][g * 4 + 0]));
            acc0[q][g * 4 + 1] = fmaf(a0[q], u01, fmaf(a1[q], u11, acc0[q][g * 4 + 1]));
            acc0[q][g * 4 + 2] = fmaf(a0[q], u02, fmaf(a1[q], u12, acc0[q][g * 4 + 2]));
            acc0[q][g * 4 + 3] = fmaf(a0[q], u03, fmaf(a1[q], u13, acc0[q][g * 4 + 3]));
          }}
        }}
      }}
#pragma unroll
      for (int g = 0; g < (kMaxN1 >> 2); ++g) {{
        if (g < n1_4) {{
          const float w00 = __shfl_sync(0xffffffffu, b1_0[0], src_base + g);
          const float w01 = __shfl_sync(0xffffffffu, b1_0[1], src_base + g);
          const float w02 = __shfl_sync(0xffffffffu, b1_0[2], src_base + g);
          const float w03 = __shfl_sync(0xffffffffu, b1_0[3], src_base + g);
          const float w10 = __shfl_sync(0xffffffffu, b1_1[0], src_base + g);
          const float w11 = __shfl_sync(0xffffffffu, b1_1[1], src_base + g);
          const float w12 = __shfl_sync(0xffffffffu, b1_1[2], src_base + g);
          const float w13 = __shfl_sync(0xffffffffu, b1_1[3], src_base + g);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            acc1[q][g * 4 + 0] = fmaf(a0[q], w00, fmaf(a1[q], w10, acc1[q][g * 4 + 0]));
            acc1[q][g * 4 + 1] = fmaf(a0[q], w01, fmaf(a1[q], w11, acc1[q][g * 4 + 1]));
            acc1[q][g * 4 + 2] = fmaf(a0[q], w02, fmaf(a1[q], w12, acc1[q][g * 4 + 2]));
            acc1[q][g * 4 + 3] = fmaf(a0[q], w03, fmaf(a1[q], w13, acc1[q][g * 4 + 3]));
          }}
        }}
      }}
    }}
  }} else {{
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
      const int64_t k = kb + sub_r;
      if (k < k_end && col_m4 < m4) {{
        float av[4];
        {prefix}dynk_load4(A + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
        for (int g = 0; g < (kMaxN0 >> 2); ++g) {{
          if (g < n0_4) {{
            float bv[4];
            {prefix}dynk_load4(B0 + k * static_cast<int64_t>(N0) + (g << 2), bv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc0[q][g * 4 + 0] = fmaf(av[q], bv[0], acc0[q][g * 4 + 0]);
              acc0[q][g * 4 + 1] = fmaf(av[q], bv[1], acc0[q][g * 4 + 1]);
              acc0[q][g * 4 + 2] = fmaf(av[q], bv[2], acc0[q][g * 4 + 2]);
              acc0[q][g * 4 + 3] = fmaf(av[q], bv[3], acc0[q][g * 4 + 3]);
            }}
          }}
        }}
#pragma unroll
        for (int g = 0; g < (kMaxN1 >> 2); ++g) {{
          if (g < n1_4) {{
            float bv[4];
            {prefix}dynk_load4(B1 + k * static_cast<int64_t>(N1) + (g << 2), bv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc1[q][g * 4 + 0] = fmaf(av[q], bv[0], acc1[q][g * 4 + 0]);
              acc1[q][g * 4 + 1] = fmaf(av[q], bv[1], acc1[q][g * 4 + 1]);
              acc1[q][g * 4 + 2] = fmaf(av[q], bv[2], acc1[q][g * 4 + 2]);
              acc1[q][g * 4 + 3] = fmaf(av[q], bv[3], acc1[q][g * 4 + 3]);
            }}
          }}
        }}
      }}
    }}
  }}
#pragma unroll
  for (int j = 0; j < kMaxN0; ++j) {{
    if (j < N0) {{
#pragma unroll
      for (int q = 0; q < 4; ++q) {{
        float v = acc0[q][j];
        for (int off = 16; off >= m4_pad; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (sub_r == 0 && col_m4 < m4) sm_r0[warp_id][j][(col_m4 << 2) + q] = v;
      }}
    }}
  }}
#pragma unroll
  for (int j = 0; j < kMaxN1; ++j) {{
    if (j < N1) {{
#pragma unroll
      for (int q = 0; q < 4; ++q) {{
        float v = acc1[q][j];
        for (int off = 16; off >= m4_pad; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (sub_r == 0 && col_m4 < m4) sm_r1[warp_id][j][(col_m4 << 2) + q] = v;
      }}
    }}
  }}
  __syncthreads();
  const int mn0 = M * N0;
  for (int idx = tid; idx < mn0; idx += 256) {{
    const int r_m = idx / N0;
    const int r_j = idx - r_m * N0;
    float sum = sm_r0[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += sm_r0[w][r_j][r_m];
    atomicAdd(C0 + r_m * ldc0 + r_j, alpha0 * sum);
  }}
  const int mn1 = M * N1;
  for (int idx = tid; idx < mn1; idx += 256) {{
    const int r_m = idx / N1;
    const int r_j = idx - r_m * N1;
    float sum = sm_r1[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += sm_r1[w][r_j][r_m];
    atomicAdd(C1 + r_m * ldc1 + r_j, alpha1 * sum);
  }}
}}
""",
        )

    if (
        uses_dynk_gemm_tn_64
        or uses_dynk_gemm_tn_narrow
        or uses_dynk_gemm_tn_narrow_b2
        or uses_dynk_gemm_tn_wmma
    ):
        bf16_dynk_helpers = (
            f"""
template <>
__device__ __forceinline__ __nv_bfloat16 {prefix}dynk_zero<__nv_bfloat16>() {{
  return __float2bfloat16(0.0f);
}}
template <>
__device__ __forceinline__ __nv_bfloat16 {prefix}dynk_from_f32<__nv_bfloat16>(float v) {{
  return __float2bfloat16(v);
}}
template <>
__device__ __forceinline__ float {prefix}dynk_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {{
  return __bfloat162float(v);
}}
__device__ __forceinline__ void {prefix}dynk_load4(const __nv_bfloat16* __restrict__ p, float out[4]) {{
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
  const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
  const float2 f0 = __bfloat1622float2(h0);
  const float2 f1 = __bfloat1622float2(h1);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}}
"""
            if use_bf16_gemm
            else ""
        )
        kernel_defs.insert(
            0,
            f"""
template <typename T>
__device__ __forceinline__ T {prefix}dynk_zero() {{
  return static_cast<T>(0.0f);
}}
template <>
__device__ __forceinline__ __half {prefix}dynk_zero<__half>() {{
  return __float2half(0.0f);
}}
template <typename T>
__device__ __forceinline__ T {prefix}dynk_from_f32(float v) {{
  return static_cast<T>(v);
}}
template <>
__device__ __forceinline__ __half {prefix}dynk_from_f32<__half>(float v) {{
  return __float2half_rn(v);
}}
template <typename T>
__device__ __forceinline__ float {prefix}dynk_to_f32(T v) {{
  return static_cast<float>(v);
}}
template <>
__device__ __forceinline__ float {prefix}dynk_to_f32<__half>(__half v) {{
  return __half2float(v);
}}
__device__ __forceinline__ void {prefix}dynk_load4(const float* __restrict__ p, float out[4]) {{
  const float4 v = __ldg(reinterpret_cast<const float4*>(p));
  out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}}
__device__ __forceinline__ void {prefix}dynk_load4(const __half* __restrict__ p, float out[4]) {{
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}}
{bf16_dynk_helpers}""",
        )

    if (
        uses_auto_csr
        and auto_csr_dst_idx_slot is not None
        and "N" in sym_ids
        and "E" in sym_ids
    ):
        kernel_defs.insert(
            0,
            f"""
__global__ void __launch_bounds__(256) {prefix}auto_csr_zero_init(
    int32_t* __restrict__ row_ptr, int32_t n_nodes, int64_t n_edges,
    int32_t* __restrict__ d_valid) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx == 0) {{
    *d_valid = (n_nodes > 0 && n_nodes <= 1048576 && n_edges >= 0 && n_edges <= 2147483647LL) ? 1 : 0;
  }}
  if (idx <= n_nodes) row_ptr[idx] = 0;
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_mark(
    const int64_t* __restrict__ dst_idx, int64_t n_edges, int32_t n_nodes,
    int32_t* __restrict__ row_ptr, int32_t* __restrict__ d_valid) {{
  const int64_t e = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x;
  if (e >= n_edges) return;
  const int64_t d = __ldg(dst_idx + e);
  if (d < 0LL || d >= static_cast<int64_t>(n_nodes)) {{
    *d_valid = 0;
    return;
  }}
  if (e > 0LL && d < __ldg(dst_idx + e - 1LL)) {{
    *d_valid = 0;
    return;
  }}
  if (e + 1LL == n_edges || d != __ldg(dst_idx + e + 1LL)) {{
    row_ptr[static_cast<int32_t>(d) + 1] = static_cast<int32_t>(e + 1LL);
  }}
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_scan_blk(
    int32_t* __restrict__ arr, int32_t m_len, int32_t* __restrict__ blk_max,
    const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0) return;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int base = static_cast<int>(blockIdx.x) * 1024 + t * 4;
  int32_t v0 = (base + 0 < m_len) ? arr[base + 0] : 0;
  int32_t v1 = (base + 1 < m_len) ? arr[base + 1] : 0;
  int32_t v2 = (base + 2 < m_len) ? arr[base + 2] : 0;
  int32_t v3 = (base + 3 < m_len) ? arr[base + 3] : 0;
  v1 = (v1 > v0) ? v1 : v0;
  v2 = (v2 > v1) ? v2 : v1;
  v3 = (v3 > v2) ? v3 : v2;
  int32_t w = v3;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {{
    int32_t u = __shfl_up_sync(0xffffffffu, w, d);
    if (lane >= d && u > w) w = u;
  }}
  __shared__ int32_t sm_w[8];
  if (lane == 31) sm_w[warp] = w;
  __syncthreads();
  if (warp == 0) {{
    int32_t bw = (lane < 8) ? sm_w[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {{
      int32_t u = __shfl_up_sync(0xffffffffu, bw, d);
      if (lane >= d && u > bw) bw = u;
    }}
    if (lane < 8) sm_w[lane] = bw;
  }}
  __syncthreads();
  int32_t pfx = (warp > 0) ? sm_w[warp - 1] : 0;
  int32_t prev_l = __shfl_up_sync(0xffffffffu, w, 1);
  if (lane > 0 && prev_l > pfx) pfx = prev_l;
  if (base + 0 < m_len) arr[base + 0] = (v0 > pfx) ? v0 : pfx;
  if (base + 1 < m_len) arr[base + 1] = (v1 > pfx) ? v1 : pfx;
  if (base + 2 < m_len) arr[base + 2] = (v2 > pfx) ? v2 : pfx;
  if (base + 3 < m_len) arr[base + 3] = (v3 > pfx) ? v3 : pfx;
  if (t == 255 && blk_max != nullptr) blk_max[blockIdx.x] = sm_w[7];
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_apply_pfx(
    int32_t* __restrict__ arr, int32_t m_len, const int32_t* __restrict__ blk_max,
    const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0 || blockIdx.x == 0) return;
  const int32_t pfx = blk_max[blockIdx.x - 1];
  const int base = static_cast<int>(blockIdx.x) * 1024 + threadIdx.x * 4;
#pragma unroll
  for (int k = 0; k < 4; ++k) {{
    if (base + k < m_len && arr[base + k] < pfx) arr[base + k] = pfx;
  }}
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_zero_if_invalid_f32(
    float* __restrict__ dst, int64_t n, const int32_t* __restrict__ d_valid) {{
  if (*d_valid != 0) return;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < n; idx += stride) {{
    dst[idx] = 0.0f;
  }}
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_zero_if_invalid_f64(
    double* __restrict__ dst, int64_t n, const int32_t* __restrict__ d_valid) {{
  if (*d_valid != 0) return;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < n; idx += stride) {{
    dst[idx] = 0.0;
  }}
}}
""",
        )
        n_sid_ac = sym_ids["N"]
        e_sid_ac = sym_ids["E"]
        auto_csr_scratch_code = f"""  if (next_extents[{n_sid_ac}] > 0) {{
    const size_t n_ac = static_cast<size_t>(next_extents[{n_sid_ac}]);
    if (n_ac > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t) - 1ULL) return -5;
    const size_t rp_bytes = ((n_ac + 1ULL) * sizeof(int32_t) + 255ULL) & ~255ULL;
    if (n_ac > std::numeric_limits<size_t>::max() - 1024ULL) return -5;
    const size_t nb_ac = (n_ac + 1024ULL) / 1024ULL;
    if (nb_ac > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t)) return -5;
    const size_t bm_bytes = (nb_ac * sizeof(int32_t) + 255ULL) & ~255ULL;
    if (peak > std::numeric_limits<size_t>::max() - {ALIGNMENT - 1}ULL) return -5;
    peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;
    next_auto_csr_offset = peak;
    if (256ULL > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += 256ULL;
    if (rp_bytes > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += rp_bytes;
    next_auto_csr_blk_offset = peak;
    if (bm_bytes > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += bm_bytes;
  }} else {{
    next_auto_csr_offset = 0ULL;
    next_auto_csr_blk_offset = 0ULL;
  }}"""
        auto_csr_eval_code = f"""  if (ctx->csr.d_row_ptr == nullptr && ctx->sym_extents[{n_sid_ac}] > 0) {{
    const int32_t n_ac = static_cast<int32_t>(ctx->sym_extents[{n_sid_ac}]);
    const int64_t e_ac = ctx->sym_extents[{e_sid_ac}];
    int32_t* d_valid_ac = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
    int32_t* d_rptr_ac = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
    int32_t* d_bmax_ac = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->auto_csr_blk_offset);
    const int64_t* d_dst_ac = reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{auto_csr_dst_idx_slot}]);
    {prefix}auto_csr_zero_init<<<static_cast<int>((static_cast<int64_t>(n_ac) + 256LL) / 256LL), 256, 0, stream>>>(d_rptr_ac, n_ac, e_ac, d_valid_ac);
    if (e_ac > 0) {{
      {prefix}auto_csr_mark<<<static_cast<int>((e_ac + 255LL) / 256LL), 256, 0, stream>>>(d_dst_ac, e_ac, n_ac, d_rptr_ac, d_valid_ac);
    }}
    const int32_t m_ac = n_ac + 1;
    const int n_blk_ac = static_cast<int>((m_ac + 1023) / 1024);
    {prefix}auto_csr_scan_blk<<<n_blk_ac, 256, 0, stream>>>(d_rptr_ac, m_ac, (n_blk_ac > 1 ? d_bmax_ac : nullptr), d_valid_ac);
    if (n_blk_ac > 1) {{
      {prefix}auto_csr_scan_blk<<<1, 256, 0, stream>>>(d_bmax_ac, n_blk_ac, nullptr, d_valid_ac);
      {prefix}auto_csr_apply_pfx<<<n_blk_ac, 256, 0, stream>>>(d_rptr_ac, m_ac, d_bmax_ac, d_valid_ac);
    }}
  }}"""
    else:
        auto_csr_scratch_code = (
            "  next_auto_csr_offset = 0ULL;\n  next_auto_csr_blk_offset = 0ULL;"
        )
        auto_csr_eval_code = ""

    if mutable_fp16_eval_stmts:
        mut_cast_block = "\n".join(mutable_fp16_eval_stmts)
        auto_csr_eval_code = (
            f"{mut_cast_block}\n{auto_csr_eval_code}"
            if auto_csr_eval_code
            else mut_cast_block
        )

    scaled_bilinear_defs = emit_scaled_bilinear(
        "gqc_sb_f32_", dtype="float32", atomic_error=False
    ) + emit_scaled_bilinear("gqc_sb_f64_", dtype="float64", atomic_error=False)

    from ._cuda_dynamic.host_api_template import render_cuda_dynamic_source

    if chunk_size > 0 and chunk_sym_id >= 0:
        chunk_scratch_code = f"""  if (next_extents[{chunk_sym_id}] > {chunk_size}LL) {{
    const size_t _c_ext = static_cast<size_t>(next_extents[{chunk_sym_id}]);
    if (_c_ext > std::numeric_limits<size_t>::max() - {chunk_size - 1}ULL) return -5;
    const size_t _n_chunks = (_c_ext + {chunk_size - 1}ULL) / {chunk_size}ULL;
    const size_t _n_slots = static_cast<size_t>({prefix}kNumDynSlots);
    if (_n_slots > 0 && _n_chunks > std::numeric_limits<size_t>::max() / _n_slots) return -5;
    const size_t _n_entries = _n_chunks * _n_slots;
    if (_n_entries > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(size_t)) return -5;
    const size_t _c_bytes = (_n_entries * sizeof(size_t) + 255ULL) & ~255ULL;
    if (peak > std::numeric_limits<size_t>::max() - 255ULL) return -5;
    const size_t _c_off = (peak + 255ULL) & ~255ULL;
    if (_c_bytes > std::numeric_limits<size_t>::max() - _c_off) return -5;
    if (enforce_budget && _c_off + _c_bytes > max_workspace_bytes) return -6;
    next_host_chunk_offsets.resize(_n_entries);
    for (size_t _c = 0; _c < _n_chunks; ++_c) {{
      const size_t _s0 = _c * static_cast<size_t>({chunk_size}ULL);
      for (int _sl = 0; _sl < {prefix}kNumDynSlots; ++_sl) {{
        const auto& _sp = {prefix}kDynSpecs[_sl];
        const size_t _shift = (_sp.sym_id == {chunk_sym_id} && _sp.max_extent_cap == 0) ? (_s0 * _sp.bytes_per_unit) : 0ULL;
        next_host_chunk_offsets[_c * _n_slots + static_cast<size_t>(_sl)] = next_offs[_sl] + _shift;
      }}
    }}
    next_chunk_offsets_arena_off = _c_off;
    peak = _c_off + _c_bytes;
  }} else {{
    next_host_chunk_offsets.clear();
    next_chunk_offsets_arena_off = 0ULL;
  }}"""
        chunk_upload_code = f"""  if (!ctx->host_chunk_offsets.empty() && (offs_changed || ctx->chunk_prepared_extent != next_extents[{chunk_sym_id}])) {{
    if (cudaMemcpy(ctx->dynamic_arena + ctx->chunk_offsets_arena_off, ctx->host_chunk_offsets.data(),
                   ctx->host_chunk_offsets.size() * sizeof(size_t), cudaMemcpyHostToDevice) != cudaSuccess) {{
      ctx->prepared = false;
      ctx->chunk_prepared_extent = -1;
      return -4;
    }}
    ctx->chunk_prepared_extent = next_extents[{chunk_sym_id}];
  }} else if (ctx->host_chunk_offsets.empty()) {{
    ctx->chunk_prepared_extent = next_extents[{chunk_sym_id}];
  }}"""
    else:
        chunk_scratch_code = ""
        chunk_upload_code = ""

    cuda_source = render_cuda_dynamic_source(
        prefix=prefix,
        uses_cusolver=uses_cusolver,
        uses_conv_gemm=uses_conv_gemm,
        use_bf16_gemm=use_bf16_gemm,
        use_wmma_dynk=uses_dynk_gemm_tn_wmma,
        use_fp8_fused_mlp=use_fp8_fused_mlp,
        scaled_bilinear_defs=scaled_bilinear_defs,
        static_arena_bytes=static_arena_bytes,
        blob_cursor=blob_cursor,
        fp16_weights_bytes=fp16_weights_bytes,
        mlp_wt_bytes=mlp_wt_bytes,
        csr_spline_bytes=csr_spline_bytes,
        sym_order=sym_order,
        dyn_slot_specs=dyn_slot_specs,
        public_slots=public_slots,
        n_copy_entries=n_copy_entries,
        all_copy_inits=all_copy_inits,
        dyn_spec_init=dyn_spec_init,
        pub_slot_init=pub_slot_init,
        kernel_defs=kernel_defs,
        dag_ctx_fields=dag_ctx_fields,
        mlp_create_setup=mlp_create_setup,
        dag_create_code=dag_create_code,
        dag_destroy_code=dag_destroy_code,
        load_time_stmts=load_time_stmts,
        fp16_conv_stmts=fp16_conv_stmts,
        fp16_scratch_code=fp16_scratch_code,
        mlp_scratch_code=mlp_scratch_code,
        auto_csr_scratch_code=auto_csr_scratch_code,
        auto_csr_eval_code=auto_csr_eval_code,
        chunk_scratch_code=chunk_scratch_code,
        chunk_upload_code=chunk_upload_code,
        topo_eval_stmts=topo_eval_stmts,
        final_eval_stmts=final_eval_stmts,
        extra_cuda=extra_cuda,
    )

    auto_csr_active = bool(
        uses_auto_csr
        and auto_csr_dst_idx_slot is not None
        and "N" in sym_ids
        and "E" in sym_ids
    )
    lowp_dtype_name = (
        "bfloat16" if use_bf16_gemm else ("float16" if use_lowp_gemm else "none")
    )
    workspace_layout_slots: list[dict[str, typing.Any]] = []
    for sl_idx, (sid, bpu, first, last) in enumerate(dyn_slot_specs):
        step_i = dyn_slot_step[sl_idx]
        logical_dt = str(plan.steps[step_i].node.spec.dtype)
        is_lowp_sl = step_i in fp16_dyn_steps
        storage_dt = lowp_dtype_name if is_lowp_sl else logical_dt
        workspace_layout_slots.append(
            {
                "slot_id": int(sl_idx),
                "sym_id": int(sid),
                "sym": sym_order[sid],
                "bytes_per_unit": int(bpu),
                "first_step": int(first),
                "last_step": int(last),
                "max_extent_cap": int(chunk_slot_caps.get(sl_idx, 0)),
                "storage_dtype": storage_dt,
                "logical_dtype": logical_dt,
                "pinned": bool(sl_idx in pinned_full_slots),
                "is_public_io": bool(sl_idx in public_dyn_slots),
                "is_topo_invariant": bool(sl_idx in topo_dyn_slots),
                "is_auto_csr_dst": bool(
                    auto_csr_dst_idx_slot is not None
                    and sl_idx == auto_csr_dst_idx_slot
                ),
                "lowp_lowered": bool(is_lowp_sl),
            }
        )

    workspace_layout = {
        "version": 1,
        "alignment": int(ALIGNMENT),
        "symbol_order": list(sym_order),
        "storage_precision": str(gemm_precision).lower(),
        "use_lowp_gemm": bool(use_lowp_gemm),
        "lowp_dtype": lowp_dtype_name,
        "dyn_slots": workspace_layout_slots,
        "fp16_scratch": {
            "enabled": bool(
                use_lowp_gemm and (fp16_scratch_by_sym or fp16_scratch_static > 0)
            ),
            "element_bytes": 2,
            "static_elements": int(fp16_scratch_static),
            "pad_elements": int(fp16_scratch_pad),
            "by_sym": {
                sym_order[m_sid]: int(fac)
                for m_sid, fac in sorted(fp16_scratch_by_sym.items())
            },
        },
        "mlp_scratch": {
            "enabled": bool(
                mlp_match is not None and mlp_scratch_bufs > 0 and n_sym_id >= 0
            ),
            "sym": sym_order[n_sym_id] if n_sym_id >= 0 else None,
            "num_bufs": int(mlp_scratch_bufs),
            "width": int(mlp_scratch_width),
            "element_bytes": 4,
        },
        "auto_csr_scratch": {
            "enabled": auto_csr_active,
            "sym": "N" if auto_csr_active else None,
        },
        "chunk_offsets_scratch": {
            "enabled": bool(chunk_size > 0 and chunk_sym_id >= 0),
            "sym": (
                sym_order[chunk_sym_id]
                if (chunk_size > 0 and chunk_sym_id >= 0)
                else None
            ),
            "chunk_size": int(chunk_size),
            "num_dyn_slots": int(len(dyn_slot_specs)),
            "entry_bytes": 8,
        },
        "persistent": {
            "static_arena_bytes": int(static_arena_bytes),
            "fp16_weights_bytes": int(fp16_weights_bytes),
            "mlp_wt_bytes": int(mlp_wt_bytes),
            "csr_spline_bytes": int(csr_spline_bytes),
            "weight_entries_arena_bytes": int(
                sum(int(e["nbytes"]) for e in weight_entries)
            ),
            "static_constants_and_tables_bytes": int(
                sum(int(e["nbytes"]) for e in static_entries)
            ),
            "static_io_bytes": int(
                sum(int(nb) for is_d, _, nb in public_slots if not is_d)
            ),
        },
    }

    manifest = {
        "format": "gqc-tensor-cuda-dynamic-v1",
        "prefix": prefix,
        "gemm_precision": gemm_precision,
        "symbol_order": list(sym_order),
        "trace_extents": dict(trace_extents),
        "static_arena_bytes": int(static_arena_bytes),
        "fp16_weights_bytes": int(fp16_weights_bytes),
        "dyn_slot_count": len(dyn_slot_specs),
        "workspace_layout": workspace_layout,
        "cublas_gemm_count": len(gemm_steps),
        "node_local_region_count": len(node_regions),
        "dag_parallel_lanes": int(max_dag_lanes if has_dag_lanes else 1),
        "chunked_segments": int(len(best_chunk_segs)),
        "chunked_capped_slots": int(len(chunk_slot_caps)),
        "chunk_size": int(chunk_size),
        "csr_edge_fused": (
            (csr_match is not None)
            or (bss_inline_match is not None)
            or (edge_demat_match is not None)
            or (
                edge_gemm_csr_match is not None
                and edge_gemm_csr_match.supports_csr_x4_bridge
            )
        ),
        "bilinear_spline_scatter_count": len(bss_matches),
        "bss_inline_edge_fused": bss_inline_match is not None,
        "edge_demat_fused": (
            (edge_demat_match is not None) or (edge_gemm_csr_match is not None)
        ),
        "edge_demat_saved_e_slots": (
            edge_demat_match.cost.saved_e_slots
            if edge_demat_match is not None
            else (
                edge_gemm_csr_match.cost.saved_e_slots
                if edge_gemm_csr_match is not None
                else 0
            )
        ),
        "edge_demat_saved_bytes_per_edge": (
            edge_demat_match.cost.saved_bytes_per_edge
            if edge_demat_match is not None
            else (
                edge_gemm_csr_match.cost.saved_bytes_per_edge
                if edge_gemm_csr_match is not None
                else 0
            )
        ),
        "edge_gemm_csr_fused": edge_gemm_csr_match is not None,
        "edge_gemm_csr_rejection_reason": (
            edge_gemm_csr_diag.rejection_reason
            if edge_gemm_csr_diag is not None
            else None
        ),
        "edge_gemm_csr_cost": (
            edge_gemm_csr_match.cost.to_manifest_dict()
            if edge_gemm_csr_match is not None
            else (
                edge_gemm_csr_diag.cost.to_manifest_dict()
                if (
                    edge_gemm_csr_diag is not None
                    and edge_gemm_csr_diag.cost is not None
                )
                else None
            )
        ),
        "fused_fp32_mlp": mlp_match is not None,
        "fused_mlp_implementation": (
            mlp_decision.selected if mlp_decision is not None else None
        ),
        "fused_mlp_operand_precision": (
            mlp_decision.operand_precision if mlp_decision is not None else "none"
        ),
        "fused_mlp_accum_precision": (
            mlp_decision.accum_precision if mlp_decision is not None else "none"
        ),
        "fused_mlp_declined_candidates": (
            [[k, v] for k, v in mlp_decision.declined_candidates]
            if mlp_decision is not None
            else []
        ),
        "uses_cusolver": uses_cusolver,
        "uses_conv_gemm": uses_conv_gemm,
        "dynamic_inputs": dynamic_inputs,
        "outputs": outputs_meta,
        "weights_bin": {
            "nbytes": int(blob_cursor),
            "n_parameters": int(n_parameters),
            "weight_storage_dtype": weight_storage_dtype,
            "static_entries": static_entries,
            "weights": weight_entries,
        },
    }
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
    )
    # Share the exact dynamic weights.bin binary serializer with CPU/WASM & WebGPU emitters.
    weights_blob = pack_dynamic_weights_blob(plan, manifest, weight_feeds)
    return CudaResidentDynamicBundle(
        cuda_source=cuda_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )
