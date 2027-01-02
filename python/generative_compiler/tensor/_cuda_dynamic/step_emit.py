"""Standalone TensorPlan step emitter for dynamic CUDA resident codegen.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` to
isolate the topological per-step dispatch loop (sparse static GEMMs, fused
TileCrossGemm/FusedStaticChain anchors, CSR/MLP/NodeLocal launches, cuBLAS &
custom dynamic-K GEMMs, batched/grouped GEMMs, reductions, scatter/gather,
transposes, linear algebra, and general dynamic fallback kernels).
"""

from __future__ import annotations

import dataclasses
import math
import typing
from fractions import Fraction

from ..cpu_resident_emit import _accumulation_dtype, _ctype, _zero
from ..cuda_gemm import gemm_contract
from ..cuda_resident_dynamic_expr import _emit_device_read_expr, _emit_step_compute_stmt
from ..cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _cuda_cast,
    _cuda_lit,
    _cuda_sym_coord,
    _cuda_sym_expr,
    _cuda_sym_flat,
    _leading_sym_axis,
    _NodeLocalRegion,
    _nonlead_sym_layout,
)
from ..dynamic_symbolic import SymDim, _gemm_sym_dims, _sym_product
from .auto_transpose_csr import (
    emit_tcsr_rscatter_kernels_and_launch,
    select_auto_transpose_csr_maps,
)
from .fused_static_chain import (
    emit_fused_static_chain_mma_kernel,
    emit_fused_static_chain_simt_kernel,
)
from .nodelocal_emit import emit_region_kernel
from .sparse_static_gemm import emit_sparse_static_gemm_kernels_and_launch
from .tile_gemm_fusion import (
    emit_tile_cross_gemm_kernel,
    emit_tile_cross_gemm_simt_kernel,
)


@dataclasses.dataclass
class StepEmitContext:
    """Explicit emitter state passed to :func:`emit_plan_steps`."""

    _add_eval: typing.Any
    _bcast_a_max_elems: typing.Any
    _classify_step_node_reads: typing.Any
    _ds2_meta: typing.Any
    _dynk_splitk_params: typing.Any
    _dynk_target_ctas_per_sm: typing.Any
    _dynk_tn_size_ok: typing.Any
    _emit_dynk_prologue_kernel: typing.Any
    _is_pure_pointwise_node_op: typing.Any
    _rb_node_sym: typing.Any
    _region_rw_slots: typing.Any
    _sb2_meta: typing.Any
    _static_key: typing.Any
    _static_read_keys: typing.Any
    auto_csr_dst_idx_slot: typing.Any
    batched_static_zero_ranges: typing.Any
    broadcast_batched_gemms: typing.Any
    bss_absorbed: typing.Any
    bss_bwd_launch_by_step: typing.Any
    bss_bwd_skip_steps: typing.Any
    bss_fwd_launch_by_step: typing.Any
    bss_inline_match: typing.Any
    bss_matches: typing.Any
    concat_gemm_elided: typing.Any
    csr_absorbed: typing.Any
    csr_bwd_launch: typing.Any
    csr_fwd_launch: typing.Any
    csr_match: typing.Any
    depends_on_dyn_input: typing.Any
    disjoint_static_zero_steps: typing.Any
    dual_sum_dynk_elided: typing.Any
    dual_sum_dynk_partner: typing.Any
    dyn_slot_id: typing.Any
    dynk_b2_a_prologue: typing.Any
    dynk_concat_b2_a_prologue: typing.Any
    dynk_prologue_elided_regions: typing.Any
    dynk_single_prologue: typing.Any
    edge_demat_match: typing.Any
    edge_gemm_csr_match: typing.Any
    edge_sym: typing.Any
    folded_stranded_steps: typing.Any
    force_materialize_steps: typing.Any
    fp16_dyn_steps: typing.Any
    fp16_weight_map: typing.Any
    fsc_absorbed: typing.Any
    fsc_by_anchor: typing.Any
    fsc_regions: typing.Any
    fused_dot_absorbed: typing.Any
    fused_dot_by_reg: typing.Any
    fused_dot_epilogue: typing.Any
    fused_fp16_gemms: typing.Any
    fused_fp16_reg_step: typing.Any
    fwd_mlp_match: typing.Any
    gemm_beta1_alias: typing.Any
    gemm_precision: typing.Any
    gemm_steps: typing.Any
    has_row_edge: typing.Any
    identity_copy_alias: typing.Any
    interleaved_a_src: typing.Any
    interleaved_b_src: typing.Any
    interleaved_batched_elided: typing.Any
    interleaved_c_alias: typing.Any
    is_dynamic_step: typing.Any
    kernel_defs: typing.Any
    load_time_stmts: typing.Any
    lowp_1_to_f: typing.Any
    lowp_cast_kname: typing.Any
    lowp_cuda_ty: typing.Any
    lowp_f_to_1: typing.Any
    lowp_ty: typing.Any
    mlp_absorbed: typing.Any
    mlp_eval_launch: typing.Any
    mlp_match: typing.Any
    mutable_static_steps: typing.Any
    nl_emit_ctx: typing.Any
    nl_receiver_csr_launches: typing.Any
    nl_scatter_absorbed: typing.Any
    nl_scatter_by_reg: typing.Any
    node_invariant_widths: typing.Any
    plan: typing.Any
    prefix: typing.Any
    rc_moment_absorbed: typing.Any
    rc_moment_bwd_launch: typing.Any
    rc_moment_fwd_launch: typing.Any
    reg_ext_dyn_in: typing.Any
    region_emitted: typing.Any
    rgg_mma_configs: typing.Any
    rgg_simt_budget: typing.Any
    rgg_simt_configs: typing.Any
    row_dot_info: typing.Any
    row_sym: typing.Any
    run_grouped_gemms: typing.Any
    shared_a_b2_elided: typing.Any
    shared_a_b2_partner: typing.Any
    single_mma_configs: typing.Any
    single_simt_configs: typing.Any
    slice_gemm_elided: typing.Any
    sparse_gemm_absorbed: typing.Any
    sparse_gemm_specs: typing.Any
    sparse_gemm_val_offsets: typing.Any
    static_gemm_add_beta1: typing.Any
    static_gemm_add_elided: typing.Any
    static_gemm_add_read_target: typing.Any
    static_gemm_add_scale: typing.Any
    static_gemm_add_target: typing.Any
    static_identity_alias: typing.Any
    static_offsets: typing.Any
    step_to_region: typing.Any
    support_elided_steps: typing.Any
    sym_ids: typing.Any
    sym_order: typing.Any
    sym_roles: typing.Any
    sym_shapes: typing.Any
    table_offsets: typing.Any
    tile_gemm_absorbed: typing.Any
    tile_gemm_by_anchor: typing.Any
    tile_gemm_regions: typing.Any
    tile_gemm_simt_fp32: typing.Any
    topo_eval_stmts: typing.Any
    topo_invariant_steps: typing.Any
    transposed_ns_slots: typing.Any
    uniform_constants: typing.Any
    use_bf16_gemm: typing.Any
    use_lowp_gemm: typing.Any
    uses_auto_csr: typing.Any
    uses_conv_gemm: typing.Any
    uses_cusolver: typing.Any
    uses_dynk_gemm_tn_64: typing.Any
    uses_dynk_gemm_tn_64_b2: typing.Any
    uses_dynk_gemm_tn_64_sum2: typing.Any
    uses_dynk_gemm_tn_narrow: typing.Any
    uses_dynk_gemm_tn_narrow_b2: typing.Any
    uses_dynk_gemm_tn_narrow_sum2: typing.Any
    uses_dynk_gemm_tn_wmma: typing.Any
    uses_dynk_gemm_tn_wmma_b2: typing.Any
    uses_dynk_gemm_tn_wmma_sum2: typing.Any
    uses_lowp_bcast_a_gemm: typing.Any
    uses_lowp_bcast_a_tiled_gemm: typing.Any
    uses_simt_fp32_grouped_gemm: typing.Any


@dataclasses.dataclass
class StepEmitResult:
    """Updated template flags and auto-transpose CSR metadata returned by :func:`emit_plan_steps`."""

    auto_csr_dst_idx_slot: typing.Any
    tcsr_maps: typing.Any
    uses_auto_csr: typing.Any
    uses_conv_gemm: typing.Any
    uses_cusolver: typing.Any
    uses_dynk_gemm_tn_64: typing.Any
    uses_dynk_gemm_tn_64_b2: typing.Any
    uses_dynk_gemm_tn_64_sum2: typing.Any
    uses_dynk_gemm_tn_narrow: typing.Any
    uses_dynk_gemm_tn_narrow_b2: typing.Any
    uses_dynk_gemm_tn_narrow_sum2: typing.Any
    uses_dynk_gemm_tn_wmma: typing.Any
    uses_dynk_gemm_tn_wmma_b2: typing.Any
    uses_dynk_gemm_tn_wmma_sum2: typing.Any
    uses_lowp_bcast_a_gemm: typing.Any
    uses_lowp_bcast_a_tiled_gemm: typing.Any
    uses_simt_fp32_grouped_gemm: typing.Any


def emit_plan_steps(ctx: StepEmitContext) -> StepEmitResult:
    """Emit CUDA kernels and eval launch statements for all steps in topological order."""
    _add_eval = ctx._add_eval
    _bcast_a_max_elems = ctx._bcast_a_max_elems
    _classify_step_node_reads = ctx._classify_step_node_reads
    _ds2_meta = ctx._ds2_meta
    _dynk_splitk_params = ctx._dynk_splitk_params
    _dynk_target_ctas_per_sm = ctx._dynk_target_ctas_per_sm
    _dynk_tn_size_ok = ctx._dynk_tn_size_ok
    _emit_dynk_prologue_kernel = ctx._emit_dynk_prologue_kernel
    _is_pure_pointwise_node_op = ctx._is_pure_pointwise_node_op
    _rb_node_sym = ctx._rb_node_sym
    _region_rw_slots = ctx._region_rw_slots
    _sb2_meta = ctx._sb2_meta
    _static_key = ctx._static_key
    _static_read_keys = ctx._static_read_keys
    auto_csr_dst_idx_slot = ctx.auto_csr_dst_idx_slot
    batched_static_zero_ranges = ctx.batched_static_zero_ranges
    broadcast_batched_gemms = ctx.broadcast_batched_gemms
    bss_absorbed = ctx.bss_absorbed
    bss_bwd_launch_by_step = ctx.bss_bwd_launch_by_step
    bss_bwd_skip_steps = ctx.bss_bwd_skip_steps
    bss_fwd_launch_by_step = ctx.bss_fwd_launch_by_step
    bss_inline_match = ctx.bss_inline_match
    bss_matches = ctx.bss_matches
    concat_gemm_elided = ctx.concat_gemm_elided
    csr_absorbed = ctx.csr_absorbed
    csr_bwd_launch = ctx.csr_bwd_launch
    csr_fwd_launch = ctx.csr_fwd_launch
    csr_match = ctx.csr_match
    depends_on_dyn_input = ctx.depends_on_dyn_input
    disjoint_static_zero_steps = ctx.disjoint_static_zero_steps
    dual_sum_dynk_elided = ctx.dual_sum_dynk_elided
    dual_sum_dynk_partner = ctx.dual_sum_dynk_partner
    dyn_slot_id = ctx.dyn_slot_id
    dynk_b2_a_prologue = ctx.dynk_b2_a_prologue
    dynk_concat_b2_a_prologue = ctx.dynk_concat_b2_a_prologue
    dynk_prologue_elided_regions = ctx.dynk_prologue_elided_regions
    dynk_single_prologue = ctx.dynk_single_prologue
    edge_demat_match = ctx.edge_demat_match
    edge_gemm_csr_match = ctx.edge_gemm_csr_match
    edge_sym = ctx.edge_sym
    folded_stranded_steps = ctx.folded_stranded_steps
    force_materialize_steps = ctx.force_materialize_steps
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_weight_map = ctx.fp16_weight_map
    fsc_absorbed = ctx.fsc_absorbed
    fsc_by_anchor = ctx.fsc_by_anchor
    fsc_regions = ctx.fsc_regions
    fused_dot_absorbed = ctx.fused_dot_absorbed
    fused_dot_by_reg = ctx.fused_dot_by_reg
    fused_dot_epilogue = ctx.fused_dot_epilogue
    fused_fp16_gemms = ctx.fused_fp16_gemms
    fused_fp16_reg_step = ctx.fused_fp16_reg_step
    fwd_mlp_match = ctx.fwd_mlp_match
    gemm_beta1_alias = ctx.gemm_beta1_alias
    gemm_precision = ctx.gemm_precision
    gemm_steps = ctx.gemm_steps
    has_row_edge = ctx.has_row_edge
    identity_copy_alias = ctx.identity_copy_alias
    interleaved_a_src = ctx.interleaved_a_src
    interleaved_b_src = ctx.interleaved_b_src
    interleaved_batched_elided = ctx.interleaved_batched_elided
    interleaved_c_alias = ctx.interleaved_c_alias
    is_dynamic_step = ctx.is_dynamic_step
    kernel_defs = ctx.kernel_defs
    load_time_stmts = ctx.load_time_stmts
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_cast_kname = ctx.lowp_cast_kname
    lowp_cuda_ty = ctx.lowp_cuda_ty
    lowp_f_to_1 = ctx.lowp_f_to_1
    lowp_ty = ctx.lowp_ty
    mlp_absorbed = ctx.mlp_absorbed
    mlp_eval_launch = ctx.mlp_eval_launch
    mlp_match = ctx.mlp_match
    mutable_static_steps = ctx.mutable_static_steps
    nl_emit_ctx = ctx.nl_emit_ctx
    nl_receiver_csr_launches = ctx.nl_receiver_csr_launches
    nl_scatter_absorbed = ctx.nl_scatter_absorbed
    nl_scatter_by_reg = ctx.nl_scatter_by_reg
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    rc_moment_absorbed = ctx.rc_moment_absorbed
    rc_moment_bwd_launch = ctx.rc_moment_bwd_launch
    rc_moment_fwd_launch = ctx.rc_moment_fwd_launch
    reg_ext_dyn_in = ctx.reg_ext_dyn_in
    region_emitted = ctx.region_emitted
    rgg_mma_configs = ctx.rgg_mma_configs
    rgg_simt_budget = ctx.rgg_simt_budget
    rgg_simt_configs = ctx.rgg_simt_configs
    row_dot_info = ctx.row_dot_info
    row_sym = ctx.row_sym
    run_grouped_gemms = ctx.run_grouped_gemms
    shared_a_b2_elided = ctx.shared_a_b2_elided
    shared_a_b2_partner = ctx.shared_a_b2_partner
    single_mma_configs = ctx.single_mma_configs
    single_simt_configs = ctx.single_simt_configs
    slice_gemm_elided = ctx.slice_gemm_elided
    sparse_gemm_absorbed = ctx.sparse_gemm_absorbed
    sparse_gemm_specs = ctx.sparse_gemm_specs
    sparse_gemm_val_offsets = ctx.sparse_gemm_val_offsets
    static_gemm_add_beta1 = ctx.static_gemm_add_beta1
    static_gemm_add_elided = ctx.static_gemm_add_elided
    static_gemm_add_read_target = ctx.static_gemm_add_read_target
    static_gemm_add_scale = ctx.static_gemm_add_scale
    static_gemm_add_target = ctx.static_gemm_add_target
    static_identity_alias = ctx.static_identity_alias
    static_offsets = ctx.static_offsets
    step_to_region = ctx.step_to_region
    support_elided_steps = ctx.support_elided_steps
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_roles = ctx.sym_roles
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    tile_gemm_absorbed = ctx.tile_gemm_absorbed
    tile_gemm_by_anchor = ctx.tile_gemm_by_anchor
    tile_gemm_regions = ctx.tile_gemm_regions
    tile_gemm_simt_fp32 = ctx.tile_gemm_simt_fp32
    topo_eval_stmts = ctx.topo_eval_stmts
    topo_invariant_steps = ctx.topo_invariant_steps
    transposed_ns_slots = ctx.transposed_ns_slots
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    use_lowp_gemm = ctx.use_lowp_gemm
    uses_auto_csr = ctx.uses_auto_csr
    uses_conv_gemm = ctx.uses_conv_gemm
    uses_cusolver = ctx.uses_cusolver
    uses_dynk_gemm_tn_64 = ctx.uses_dynk_gemm_tn_64
    uses_dynk_gemm_tn_64_b2 = ctx.uses_dynk_gemm_tn_64_b2
    uses_dynk_gemm_tn_64_sum2 = ctx.uses_dynk_gemm_tn_64_sum2
    uses_dynk_gemm_tn_narrow = ctx.uses_dynk_gemm_tn_narrow
    uses_dynk_gemm_tn_narrow_b2 = ctx.uses_dynk_gemm_tn_narrow_b2
    uses_dynk_gemm_tn_narrow_sum2 = ctx.uses_dynk_gemm_tn_narrow_sum2
    uses_dynk_gemm_tn_wmma = ctx.uses_dynk_gemm_tn_wmma
    uses_dynk_gemm_tn_wmma_b2 = ctx.uses_dynk_gemm_tn_wmma_b2
    uses_dynk_gemm_tn_wmma_sum2 = ctx.uses_dynk_gemm_tn_wmma_sum2
    uses_lowp_bcast_a_gemm = ctx.uses_lowp_bcast_a_gemm
    uses_lowp_bcast_a_tiled_gemm = ctx.uses_lowp_bcast_a_tiled_gemm
    uses_simt_fp32_grouped_gemm = ctx.uses_simt_fp32_grouped_gemm

    def _emit_region_kernel(reg: _NodeLocalRegion) -> tuple[str, str]:
        nonlocal uses_auto_csr, auto_csr_dst_idx_slot
        nl_emit_ctx.uses_auto_csr = uses_auto_csr
        nl_emit_ctx.auto_csr_dst_idx_slot = auto_csr_dst_idx_slot
        res = emit_region_kernel(nl_emit_ctx, reg)
        uses_auto_csr = nl_emit_ctx.uses_auto_csr
        auto_csr_dst_idx_slot = nl_emit_ctx.auto_csr_dst_idx_slot
        return res

    last_fp16_scratch_step: int | None = None
    last_fp16_scratch_op: int | None = None

    def _set_fp16_scratch_cache(step_id: int | None, producer_op: int | None) -> None:
        nonlocal last_fp16_scratch_step, last_fp16_scratch_op
        last_fp16_scratch_step = step_id
        last_fp16_scratch_op = producer_op if step_id is not None else None

    _sorted_dst_idx_steps = frozenset(
        inp_i
        for inp_i in plan.inputs
        if plan.steps[inp_i].node.attrs.get("name") == "dst_idx"
    )
    tcsr_maps, tcsr_step_map = select_auto_transpose_csr_maps(
        plan,
        sym_shapes,
        sym_ids,
        dyn_slot_id,
        excluded_steps=(
            csr_absorbed
            | nl_scatter_absorbed
            | frozenset(step_to_region)
            | mlp_absorbed
            | tile_gemm_absorbed
            | fsc_absorbed
        ),
        excluded_idx_steps=_sorted_dst_idx_steps,
    )

    emitted_tile_gemm_ids: set[int] = set()
    emitted_fsc_ids: set[int] = set()
    for i, step in enumerate(plan.steps):
        if i in sparse_gemm_specs:
            _sg_spec = sparse_gemm_specs[i]
            _sg_defs, _sg_load, _sg_eval = emit_sparse_static_gemm_kernels_and_launch(
                _sg_spec,
                prefix=prefix,
                sym_ids=sym_ids,
                dyn_slot_id=dyn_slot_id,
                static_offsets=static_offsets,
                fp16_dyn_steps=fp16_dyn_steps,
                use_bf16_gemm=use_bf16_gemm,
                sp_val_arena_off=sparse_gemm_val_offsets[i],
            )
            kernel_defs.append(_sg_defs)
            load_time_stmts.append(_sg_load)
            _sg_reads: list[typing.Any] = [dyn_slot_id[_sg_spec.x_step]]
            if _sg_spec.x_mul_step is not None:
                _sg_reads.append(dyn_slot_id[_sg_spec.x_mul_step])
            _sg_chunk_ok = (not _sg_spec.x_is_ks) and (not _sg_spec.store_as_ns)
            _add_eval(
                _sg_eval,
                i,
                i,
                (dyn_slot_id[i],),
                tuple(_sg_reads),
                force_lane0=False,
                cost=2,
                chunk_sym=_sg_spec.sym if _sg_chunk_ok else None,
                chunk_kind="normal" if _sg_chunk_ok else "none",
            )
            continue
        if (
            i not in tile_gemm_by_anchor
            and i not in fsc_by_anchor
            and (
                (step.virtual and i not in force_materialize_steps)
                or i in uniform_constants
                or i in fused_dot_absorbed
                or i in concat_gemm_elided
                or i in slice_gemm_elided
                or i in static_gemm_add_elided
                or i in dual_sum_dynk_elided
                or i in interleaved_batched_elided
                or i in shared_a_b2_elided
                or i in nl_scatter_absorbed
                or i in sparse_gemm_absorbed
                or i in identity_copy_alias
                or i in static_identity_alias
                or i in folded_stranded_steps
            )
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
        if i in rc_moment_fwd_launch:
            (
                _rm_full,
                _rm_chunk,
                _rm_m1,
                _rm_m2,
                _rm_pz,
                _rm_sym,
                _rm_is_csr_red,
                _rm_w,
                _rm_r,
            ) = rc_moment_fwd_launch[i]
            _add_eval(
                _rm_full,
                i,
                i,
                _rm_w,
                _rm_r,
                force_lane0=False,
                cost=3,
                chunk_sym=_rm_sym,
                chunk_kind="accum",
                pre_zero_stmt=_rm_pz,
                chunk_stmt=_rm_chunk,
                mode1_band_stmt=_rm_m1,
                mode2_chunk_stmt=_rm_m2,
                accum_writes=tuple(_rm_w),
                is_dst_csr_reduction=_rm_is_csr_red,
            )
            continue
        if i in rc_moment_bwd_launch:
            (
                _rm_full,
                _rm_chunk,
                _rm_m1,
                _rm_m2,
                _rm_sym,
                _rm_dst_n_slots,
                _rm_w,
                _rm_r,
            ) = rc_moment_bwd_launch[i]
            _add_eval(
                _rm_full,
                i,
                i,
                _rm_w,
                _rm_r,
                force_lane0=False,
                cost=3,
                chunk_sym=_rm_sym,
                chunk_kind="normal",
                chunk_stmt=_rm_chunk,
                mode1_band_stmt=_rm_m1,
                mode2_chunk_stmt=_rm_m2,
                reads_dst_only_node_slots=_rm_dst_n_slots,
            )
            continue
        if i in bss_bwd_skip_steps or i in bss_absorbed or i in rc_moment_absorbed:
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
        elif fwd_mlp_match is not None:
            if i == fwd_mlp_match.anchor_step:
                r_mlp = (
                    [dyn_slot_id[fwd_mlp_match.x_step]]
                    if fwd_mlp_match.x_step in dyn_slot_id
                    else []
                )
                w_mlp = (
                    [dyn_slot_id[fwd_mlp_match.out_step]]
                    if fwd_mlp_match.out_step in dyn_slot_id
                    else []
                )
                _add_eval(
                    mlp_eval_launch,
                    fwd_mlp_match.first_step,
                    i,
                    w_mlp,
                    r_mlp,
                    uses_cublas=False,
                    force_lane0=False,
                    cost=3,
                    coalescing_barrier=True,
                )
                continue
            if i in mlp_absorbed:
                continue

        if i in tile_gemm_absorbed:
            if i in tile_gemm_by_anchor:
                _tgr = tile_gemm_by_anchor[i]
                if tile_gemm_simt_fp32:
                    _tg_ksrc, _tg_launch, _tg_w, _tg_r = (
                        emit_tile_cross_gemm_simt_kernel(
                            _tgr,
                            plan=plan,
                            sym_shapes=sym_shapes,
                            sym_ids=sym_ids,
                            uniform_constants=uniform_constants,
                            static_offsets=static_offsets,
                            table_offsets=table_offsets,
                            mutable_static_steps=mutable_static_steps,
                            dyn_slot_id=dyn_slot_id,
                            node_invariant_widths=node_invariant_widths,
                            prefix=prefix,
                        )
                    )
                else:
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
                emitted_tile_gemm_ids.add(_tgr.region_id)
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

        if i in fsc_absorbed:
            if i in fsc_by_anchor:
                _fscr = fsc_by_anchor[i]
                if _fscr.use_mma:
                    _fsc_ksrc, _fsc_launch, _fsc_w, _fsc_r = (
                        emit_fused_static_chain_mma_kernel(
                            _fscr,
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
                    )
                else:
                    _fsc_ksrc, _fsc_launch, _fsc_w, _fsc_r = (
                        emit_fused_static_chain_simt_kernel(
                            _fscr,
                            plan=plan,
                            sym_shapes=sym_shapes,
                            sym_ids=sym_ids,
                            uniform_constants=uniform_constants,
                            static_offsets=static_offsets,
                            table_offsets=table_offsets,
                            mutable_static_steps=mutable_static_steps,
                            dyn_slot_id=dyn_slot_id,
                            node_invariant_widths=node_invariant_widths,
                            prefix=prefix,
                        )
                    )
                kernel_defs.append(_fsc_ksrc)
                emitted_fsc_ids.add(_fscr.region_id)
                _add_eval(
                    _fsc_launch,
                    _fscr.first_step,
                    _fscr.anchor_step,
                    _fsc_w,
                    _fsc_r,
                    uses_cublas=False,
                    force_lane0=False,
                    cost=2,
                    chunk_sym=_fscr.sym_name,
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
                _reg_has_nonlead_io = any(
                    _nonlead_sym_layout(sym_shapes[s_io], reg.sym_name) is not None
                    for s_io in reg.external_outputs
                ) or any(
                    _nonlead_sym_layout(sym_shapes[ch_io], reg.sym_name) is not None
                    for ch_io in reg_ext_dyn_in.get(reg.region_id, ())
                )
                nl_chunk_ok = (
                    reg.region_id not in fused_dot_by_reg
                    and reg.region_id not in fused_dot_epilogue
                    and not _reg_has_nonlead_io
                )
                reg_sc_list = nl_scatter_by_reg.get(reg.region_id)
                if reg_sc_list:
                    if reg.region_id in nl_receiver_csr_launches:
                        nl_full_stmt, nl_pre_zero, nl_chunk_launch = (
                            nl_receiver_csr_launches[reg.region_id]
                        )
                    else:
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
                        nl_chunk_launch = launch
                    nl_chunk_kind = "accum" if nl_chunk_ok else "none"
                    nl_acc_writes = tuple(
                        dyn_slot_id[_sc_z]
                        for _, _sc_z, _, _, _ in reg_sc_list
                        if _sc_z in dyn_slot_id
                    )
                else:
                    nl_pre_zero = ""
                    nl_full_stmt = launch
                    nl_chunk_launch = ""
                    nl_chunk_kind = "normal" if nl_chunk_ok else "none"
                    nl_acc_writes = ()
                nl_all_steps = (*reg.remat_steps, *reg.steps)
                nl_dst_only_n, nl_non_dst_n = _classify_step_node_reads(nl_all_steps)
                nl_uses_offs_ptr = "ctx->d_dyn_offsets" in launch
                nl_is_pw_node = (
                    nl_chunk_ok
                    and nl_chunk_kind == "normal"
                    and reg.sym_name == _rb_node_sym
                    and (not uses_fp16_scr)
                    and (not writes_static)
                    and _is_pure_pointwise_node_op(
                        nl_all_steps, w_r, r_r, uses_offs_ptr=nl_uses_offs_ptr
                    )
                )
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
                    chunk_stmt=nl_chunk_launch if (reg_sc_list and nl_chunk_ok) else "",
                    writes_scratch=uses_fp16_scr,
                    accum_writes=nl_acc_writes,
                    is_pointwise_node_op=nl_is_pw_node,
                    reads_dst_only_node_slots=nl_dst_only_n,
                    reads_non_dst_node_slots=nl_non_dst_n,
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
            assert row_sym is not None
            n_sid = sym_ids[row_sym]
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
            elif (not use_lowp_rgg) and i in rgg_simt_configs:
                # Fused multi-group strict IEEE FP32 SIMT kernel: dispatches to
                # BM=64 on small M for CTA occupancy and 128x64 / 128x128 on
                # larger M for peak FP32 FMA throughput, with uses_cublas=False.
                rs_bms, rs_bns, rs_bml, rs_bnl, rs_aligned4 = rgg_simt_configs[i]
                rgg_uses_cublas = False
                uses_simt_fp32_grouped_gemm = True
                n_runs_s = len(rgg.runs)
                sb_init_s = ", ".join(str(sb) for sb, _, _ in rgg.runs)
                rl_init_s = ", ".join(str(rl) for _, rl, _ in rgg.runs)
                si_init_s = ", ".join(str(si) for _, _, si in rgg.runs)
                rs_tb_s = "true" if rgg.trans_b else "false"
                rs_alg_s = "true" if rs_aligned4 else "false"

                def _rgg_launch(bm_v: int, bn_v: int, ind: str) -> str:
                    tot_t = " + ".join(
                        f"static_cast<int>((({rl}LL * M_g) + {bm_v - 1}LL) / {bm_v}LL)"
                        for _, rl, _ in rgg.runs
                    )
                    nt_v = (n_g_val + bn_v - 1) // bn_v
                    thr_v = 128 if bn_v == 32 else 256
                    return (
                        f"{ind}const int tot_m_tiles = {tot_t};\n"
                        f"{ind}dim3 rgg_grid(tot_m_tiles, {nt_v});\n"
                        f"{ind}{prefix}run_grouped_simt_fp32<{bm_v}, {bn_v}, {rs_tb_s}, {rs_alg_s}, 1><<<rgg_grid, {thr_v}, 0, stream>>>(\n"
                        f"{ind}    {a_ptr_r}, {w_ptr_r}, {c_ptr_r}, M_g, {k_g_val}, {n_g_val}, {k_g_val}, {n_g_val}, {rgg.alpha:.9e}f, rgg_runs);"
                    )

                if (rs_bms, rs_bns) == (rs_bml, rs_bnl):
                    rgg_body_s = _rgg_launch(rs_bml, rs_bnl, "      ")
                else:
                    _rgg_tot_rl = sum(rl for _, rl, _ in rgg.runs)
                    _rgg_ntl = (n_g_val + rs_bnl - 1) // rs_bnl
                    rgg_body_s = (
                        f"      if ({_rgg_tot_rl}LL * M_g * {_rgg_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {rs_bml * 2}LL) {{\n"
                        + _rgg_launch(rs_bms, rs_bns, "        ")
                        + "\n      } else {\n"
                        + _rgg_launch(rs_bml, rs_bnl, "        ")
                        + "\n      }"
                    )
                rgg_stmt = (
                    "  {\n"
                    f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                    "    if (M_g > 0) {\n"
                    + f"      const {prefix}RggSimtRuns rgg_runs = {{{n_runs_s}, {{{sb_init_s}}}, {{{rl_init_s}}}, {{{si_init_s}}}}};\n"
                    + rgg_body_s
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
                    _max_nb2_c = 128 if (use_lowp_gemm and m_g_val <= 32) else 64
                    if (
                        b_step in concat_gemm_elided
                        and a_step not in concat_gemm_elided
                        and len(sub_specs_1b) == 2
                        and m_g_val <= 64
                        and n_g_val <= _max_nb2_c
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

                            def _dynk_splitk_setup_2(
                                m_o: int,
                                n_o: int,
                                *,
                                gxy_o: int = 1,
                                wmma_o: bool = True,
                            ) -> str:
                                sm_o, kc_o = _dynk_splitk_params(
                                    m_o * n_o, gxy_v=gxy_o, wmma_v=wmma_o
                                )
                                ms_rhs = (
                                    f"({sm_o} * ctx->sm_count)"
                                    if gxy_o == 1
                                    else f"({sm_o} * ctx->sm_count) / {gxy_o}"
                                )
                                return (
                                    f"const int max_sk = std::max(1, {ms_rhs}); "
                                    f"const int64_t k_cta = {kc_o}; "
                                    "int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta); "
                                    "if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;"
                                )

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
                                bn_2 = (
                                    32
                                    if n_g_val <= 32
                                    else (64 if n_g_val <= 64 else 128)
                                )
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
                                sk_s_2 = _dynk_splitk_setup_2(
                                    m_g_val, n_g_val, wmma_o=use_lowp_gemm
                                )
                                split_calls.append(
                                    f"      {{ {sk_s_2}\n"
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
                                bn_2 = (
                                    32
                                    if n_g_val <= 32
                                    else (64 if n_g_val <= 64 else 128)
                                )
                                sk_s_2 = _dynk_splitk_setup_2(
                                    m_g_val, n_g_val, wmma_o=True
                                )
                                split_calls.append(
                                    f"      {{ {sk_s_2}\n"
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
                                sk_s_2 = _dynk_splitk_setup_2(
                                    m_g_val, n_g_val, wmma_o=False
                                )
                                split_calls.append(
                                    f"      {{ {sk_s_2}\n"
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
                        if _dynk_tn_size_ok(sm_v, sn_v):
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
                                el_s = sm_v * sn_v
                                sk_mult_s, kc_s = _dynk_splitk_params(
                                    el_s, gxy_v=gxy_s, wmma_v=True
                                )
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count) / {gxy_s}); const int64_t k_cta = {kc_s}; int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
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
                                el_s = sm_v * sn_v
                                sk_mult_s = 1 if el_s <= 4096 else 2
                                kc_s = (
                                    "(K_g64 >= 16384LL ? 1024LL : 512LL)"
                                    if el_s <= 512
                                    else (
                                        "(K_g64 >= 16384LL ? 512LL : 256LL)"
                                        if el_s <= 2048
                                        else "256LL"
                                    )
                                )
                                split_calls.append(
                                    f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count) / {gxy_s}); const int64_t k_cta = {kc_s}; int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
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
                        and _dynk_tn_size_ok(m_g_val, n_g_val)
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
                    if i in dual_sum_dynk_partner:
                        # Pass 3A-Dual: Emit fused Dual-Sum dynamic-K GEMM for (g0, i):
                        # C += alpha0 * (A0^T @ B0) + alpha1 * (A1^T @ B1) in one CTA launch.
                        g0_ds = dual_sum_dynk_partner[i]
                        a0_ds, b0_ds, _, _, _ = _ds2_meta[g0_ds]
                        alpha0_ds = float(
                            Fraction(*plan.steps[g0_ds].node.attrs["coefficient"])
                        )
                        if g0_ds in static_gemm_add_scale:
                            alpha0_ds *= static_gemm_add_scale[g0_ds]
                        a0_lp_ds = a0_ds in fp16_dyn_steps
                        b0_lp_ds = b0_ds in fp16_dyn_steps
                        ta0_ds = lowp_ty if a0_lp_ds else "float"
                        tb0_ds = lowp_ty if b0_lp_ds else "float"
                        a0_ptr_ds = f"reinterpret_cast<const {ta0_ds}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a0_ds]}])"
                        b0_ptr_ds = f"reinterpret_cast<const {tb0_ds}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b0_ds]}])"
                        gemm_dyn_reads.extend([dyn_slot_id[a0_ds], dyn_slot_id[b0_ds]])
                        gemm_r_sl = tuple(
                            {
                                *gemm_r_sl,
                                dyn_slot_id[a0_ds],
                                dyn_slot_id[b0_ds],
                            }
                        )
                        gemm_uses_cublas = False
                        # Always accumulate via atomicAdd (`write_direct = 0`):
                        # Pass 3A pre-zeros every `static_gemm_add_elided` target
                        # in `batched_static_zero_ranges`, and chunked E-axis
                        # loops may hit `split_k == 1` on a short tail chunk,
                        # where `write_direct = 1` would overwrite prior chunks.
                        wd_ds = "0"
                        shared_a_ds = (a0_ds == a_step) and (alpha0_ds == alpha_val)
                        shared_a_lit = "true" if shared_a_ds else "false"
                        use_wmma_ds = use_lowp_gemm and (
                            (m_g_val >= 16 and n_g_val >= 16)
                            or (
                                a0_lp_ds
                                and b0_lp_ds
                                and a_is_lowp_dk
                                and b_is_lowp_dk
                                and m_g_val >= 8
                                and n_g_val >= 16
                            )
                            or (
                                a0_lp_ds
                                and b0_lp_ds
                                and a_is_lowp_dk
                                and b_is_lowp_dk
                                and n_g_val >= 8
                                and m_g_val >= 16
                            )
                        )
                        use_narrow_ds = (not use_wmma_ds) and (
                            (m_g_val <= 32 and n_g_val <= 16)
                            or (n_g_val <= 32 and m_g_val <= 16)
                            or (m_g_val <= 64 and (m_g_val % 4 == 0) and n_g_val <= 8)
                            or (n_g_val <= 64 and (n_g_val % 4 == 0) and m_g_val <= 8)
                        )
                        if use_narrow_ds:
                            uses_dynk_gemm_tn_narrow_sum2 = True
                            swap_nr = (m_g_val < n_g_val) and (
                                n_g_val > 16 or (n_g_val > 8 and m_g_val <= 8)
                            )
                            nr_m, nr_n = (
                                (n_g_val, m_g_val) if swap_nr else (m_g_val, n_g_val)
                            )
                            nr_a0, nr_b0 = (
                                (b0_ptr_ds, a0_ptr_ds)
                                if swap_nr
                                else (a0_ptr_ds, b0_ptr_ds)
                            )
                            nr_a1, nr_b1 = (
                                (b_ptr_dk, a_ptr_dk)
                                if swap_nr
                                else (a_ptr_dk, b_ptr_dk)
                            )
                            nr_ta0, nr_tb0 = (
                                (tb0_ds, ta0_ds) if swap_nr else (ta0_ds, tb0_ds)
                            )
                            nr_ta1, nr_tb1 = (
                                (tb_dk, ta_dk) if swap_nr else (ta_dk, tb_dk)
                            )
                            nr_shared_a = (
                                (nr_m <= 32)
                                and (
                                    (b0_ds == b_step) if swap_nr else (a0_ds == a_step)
                                )
                                and (alpha0_ds == alpha_val)
                            )
                            nr_sh_lit = "true" if nr_shared_a else "false"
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
      {prefix}dynk_gemm_tn_narrow_sum2<{nr_ta0}, {nr_tb0}, {nr_ta1}, {nr_tb1}, {max_m_nr}, {max_n_nr}, {nr_sh_lit}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(
          {nr_m}, {nr_n}, K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {nr_a0}, {nr_b0}, {nr_a1}, {nr_b1}, {c_ptr},
          {n_g_val}, split_k, {wd_ds}, {nr_tr});
    }}
  }}"""
                        elif use_wmma_ds:
                            uses_dynk_gemm_tn_wmma_sum2 = True
                            bm_ds = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            bn_ds = (
                                16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                            )
                            gx_ds = (n_g_val + bn_ds - 1) // bn_ds
                            gy_ds = (m_g_val + bm_ds - 1) // bm_ds
                            gxy_ds = max(1, gx_ds * gy_ds)
                            el_ds = m_g_val * n_g_val
                            sk_mult_ds, kc_ds = _dynk_splitk_params(
                                el_ds, gxy_v=gxy_ds, wmma_v=True
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_ds} * ctx->sm_count) / {gxy_ds});
      const int64_t k_cta = {kc_ds};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_ds}u, {gy_ds}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_wmma_sum2<{lowp_ty}, {ta0_ds}, {tb0_ds}, {ta_dk}, {tb_dk}, {bm_ds}, {bn_ds}, {shared_a_lit}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {a0_ptr_ds}, {b0_ptr_ds}, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_ds});
    }}
  }}"""
                        else:
                            uses_dynk_gemm_tn_64_sum2 = True
                            bm_ds = (
                                16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                            )
                            gx_ds = (n_g_val + 63) // 64
                            gy_ds = (m_g_val + bm_ds - 1) // bm_ds
                            gxy_ds = max(1, gx_ds * gy_ds)
                            el_ds = m_g_val * n_g_val
                            sk_mult_ds, kc_ds = _dynk_splitk_params(
                                el_ds, gxy_v=gxy_ds, wmma_v=False
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_ds} * ctx->sm_count) / {gxy_ds});
      const int64_t k_cta = {kc_ds};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_ds}u, {gy_ds}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_64x64_sum2<{ta0_ds}, {tb0_ds}, {ta_dk}, {tb_dk}, {bm_ds}, {shared_a_lit}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {a0_ptr_ds}, {b0_ptr_ds}, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_ds});
    }}
  }}"""
                    elif i in shared_a_b2_partner:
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
                        el_b2 = m_g_val * n_tot_b2
                        sk_mult_p, kc_b2_wmma = _dynk_splitk_params(
                            el_b2, gxy_v=1, wmma_v=True
                        )
                        _, kc_b2_f32 = _dynk_splitk_params(el_b2, gxy_v=1, wmma_v=False)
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
                            kc_pro_b2 = kc_b2_wmma if use_lowp_gemm else kc_b2_f32
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      const int64_t k_cta = {kc_pro_b2};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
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
      const int64_t k_cta = {kc_b2_wmma};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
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
      const int64_t k_cta = {kc_b2_f32};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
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
                            el_tk = m_g_val * n_g_val
                            sk_mult_tk, kc_tk = _dynk_splitk_params(
                                el_tk, gxy_v=1, wmma_v=use_wmma_dk
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count));
      const int64_t k_cta = {kc_tk};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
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
                            el_tk = m_g_val * n_g_val
                            sk_mult_tk, kc_tk = _dynk_splitk_params(
                                el_tk, gxy_v=gxy_tk, wmma_v=True
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      const int64_t k_cta = {kc_tk};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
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
                            el_tk = m_g_val * n_g_val
                            sk_mult_tk, kc_tk = _dynk_splitk_params(
                                el_tk, gxy_v=gxy_tk, wmma_v=False
                            )
                            gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      const int64_t k_cta = {kc_tk};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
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
                    and _dynk_tn_size_ok(m_g_val, n_g_val)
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
                        sk_mult_b = _dynk_target_ctas_per_sm if gxy_tk >= 4 else 2
                        gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_b} * ctx->sm_count) / {gxy_tk});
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
                elif i in single_simt_configs:
                    (_sf_bms, _sf_bns, _sf_bml, _sf_bnl, _sf_alg4), _sf_lda, _sf_b1 = (
                        single_simt_configs[i]
                    )
                    gemm_uses_cublas = False
                    uses_simt_fp32_grouped_gemm = True
                    _sf_tb = "true" if trans_b else "false"
                    _sf_al = "true" if _sf_alg4 else "false"
                    _sf_b1_s = "true" if _sf_b1 else "false"

                    def _sf_launch(bm_v: int, bn_v: int, ind: str) -> str:
                        thr_v = 128 if bn_v == 32 else 256
                        nt_v = (n_g_val + bn_v - 1) // bn_v
                        return (
                            f"{ind}const int m_tiles = static_cast<int>((M_g + {bm_v - 1}LL) / {bm_v}LL);\n"
                            f"{ind}dim3 sf_grid(m_tiles, {nt_v});\n"
                            f"{ind}{prefix}static_simt_fp32<{bm_v}, {bn_v}, {_sf_tb}, {_sf_al}, 1, {_sf_b1_s}><<<sf_grid, {thr_v}, 0, stream>>>(\n"
                            f"{ind}    {a_ptr}, {b_ptr}, {c_ptr}, M_g, {k_g_val}, {n_g_val}, {_sf_lda}, {n_g_val}, {alpha_val:.9e}f);"
                        )

                    if (_sf_bms, _sf_bns) == (_sf_bml, _sf_bnl):
                        _sf_body = _sf_launch(_sf_bml, _sf_bnl, "      ")
                    else:
                        _sf_ntl = (n_g_val + _sf_bnl - 1) // _sf_bnl
                        _sf_body = (
                            f"      if (M_g * {_sf_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {_sf_bml * 2}LL) {{\n"
                            + _sf_launch(_sf_bms, _sf_bns, "        ")
                            + "\n      } else {\n"
                            + _sf_launch(_sf_bml, _sf_bnl, "        ")
                            + "\n      }"
                        )
                    gemm_stmt = (
                        "  {\n"
                        f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                        "    if (M_g > 0) {\n" + _sf_body + "\n    }\n  }"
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
                        _sl_base_s, _sl_col_off_s, _sl_src_w_s = slice_gemm_elided[
                            a_step
                        ]
                        _sl_simt_cfg = (
                            rgg_simt_budget.select_config(
                                k_dim=k_g_val,
                                n_dim=n_g_val,
                                n_runs=1,
                                lda_row=int(_sl_src_w_s),
                                ldc_row=_r_sub * n_g_val,
                                sub_b=_r_sub,
                                a_col_offset=int(_sl_col_off_s),
                                prefer_bm128=(k_g_val >= 64 or n_g_val >= 64),
                            )
                            if (
                                gemm_precision == "fp32"
                                and not step_is_f64
                                and not trans_a
                                and not is_beta1_gemm
                                and b_step not in dyn_slot_id
                                and b_step not in concat_gemm_elided
                                and i in dyn_slot_id
                            )
                            else None
                        )
                        if _sl_simt_cfg is not None:
                            _s_bms, _s_bns, _s_bml, _s_bnl, _s_alg4 = _sl_simt_cfg
                            gemm_uses_cublas = False
                            uses_simt_fp32_grouped_gemm = True
                            _s_tb = "true" if trans_b else "false"
                            _s_al = "true" if _s_alg4 else "false"

                            def _sl_launch(bm_v: int, bn_v: int, ind: str) -> str:
                                thr_v = 128 if bn_v == 32 else 256
                                nt_v = (n_g_val + bn_v - 1) // bn_v
                                return (
                                    f"{ind}const int m_tiles = static_cast<int>((M_e * {_r_sub}LL + {bm_v - 1}LL) / {bm_v}LL);\n"
                                    f"{ind}dim3 sl_grid(m_tiles, {nt_v});\n"
                                    f"{ind}{prefix}static_simt_fp32<{bm_v}, {bn_v}, {_s_tb}, {_s_al}, {_r_sub}><<<sl_grid, {thr_v}, 0, stream>>>(\n"
                                    f"{ind}    {a_ptr}, {b_ptr}, {c_ptr}, M_e, {k_g_val}, {n_g_val}, {int(_sl_src_w_s)}, {_r_sub * n_g_val}, {alpha_val:.9e}f);"
                                )

                            if (_s_bms, _s_bns) == (_s_bml, _s_bnl):
                                _sl_body = _sl_launch(_s_bml, _s_bnl, "      ")
                            else:
                                _sl_ntl = (n_g_val + _s_bnl - 1) // _s_bnl
                                _sl_body = (
                                    f"      if (M_e * {_r_sub * _sl_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {_s_bml * 2}LL) {{\n"
                                    + _sl_launch(_s_bms, _s_bns, "        ")
                                    + "\n      } else {\n"
                                    + _sl_launch(_s_bml, _s_bnl, "        ")
                                    + "\n      }"
                                )
                            gemm_stmt = (
                                "  {\n"
                                f"    const int64_t M_e = static_cast<int64_t>({_m_e_expr});\n"
                                "    if (M_e > 0) {\n" + _sl_body + "\n    }\n  }"
                            )
                        else:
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
                    _c2_simt_cfg = (
                        rgg_simt_budget.select_config(
                            k_dim=k_g_val,
                            n_dim=n_g_val,
                            n_runs=b_cnt,
                            lda_row=k_g_val,
                            ldc_row=n_g_val,
                            sub_b=1,
                            prefer_bm128=(k_g_val >= 64 and n_g_val >= 64),
                        )
                        if (
                            gemm_precision == "fp32"
                            and not step_is_f64
                            and not trans_a
                            and not is_beta1_gemm
                            and not a_is_interleaved
                            and not c_is_interleaved
                            and a_step in dyn_slot_id
                            and a_step not in slice_gemm_elided
                            and a_step not in concat_gemm_elided
                            and b_step not in dyn_slot_id
                            and b_step not in concat_gemm_elided
                            and i in dyn_slot_id
                        )
                        else None
                    )
                    if _c2_simt_cfg is not None:
                        _c2_bms, _c2_bns, _c2_bml, _c2_bnl, _c2_alg4 = _c2_simt_cfg
                        gemm_uses_cublas = False
                        uses_simt_fp32_grouped_gemm = True
                        _c2_tb = "true" if trans_b else "false"
                        _c2_al = "true" if _c2_alg4 else "false"
                        _c2_sb = ", ".join(str(bi) for bi in range(b_cnt))
                        _c2_rl = ", ".join("1" for _ in range(b_cnt))

                        def _c2_launch(bm_v: int, bn_v: int, ind: str) -> str:
                            thr_v = 128 if bn_v == 32 else 256
                            nt_v = (n_g_val + bn_v - 1) // bn_v
                            return (
                                f"{ind}const int m_tiles = {b_cnt} * static_cast<int>((M_g + {bm_v - 1}LL) / {bm_v}LL);\n"
                                f"{ind}dim3 c2_grid(m_tiles, {nt_v});\n"
                                f"{ind}{prefix}run_grouped_simt_fp32<{bm_v}, {bn_v}, {_c2_tb}, {_c2_al}, 1><<<c2_grid, {thr_v}, 0, stream>>>(\n"
                                f"{ind}    {a_ptr}, {b_ptr}, {c_ptr}, M_g, {k_g_val}, {n_g_val}, {k_g_val}, {n_g_val}, {alpha_val:.9e}f, c2_runs);"
                            )

                        if (_c2_bms, _c2_bns) == (_c2_bml, _c2_bnl):
                            _c2_body = _c2_launch(_c2_bml, _c2_bnl, "      ")
                        else:
                            _c2_ntl = (n_g_val + _c2_bnl - 1) // _c2_bnl
                            _c2_body = (
                                f"      if ({b_cnt}LL * M_g * {_c2_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {_c2_bml * 2}LL) {{\n"
                                + _c2_launch(_c2_bms, _c2_bns, "        ")
                                + "\n      } else {\n"
                                + _c2_launch(_c2_bml, _c2_bnl, "        ")
                                + "\n      }"
                            )
                        gemm_stmt = (
                            "  {\n"
                            f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                            "    if (M_g > 0) {\n"
                            f"      const {prefix}RggSimtRuns c2_runs = {{{b_cnt}, {{{_c2_sb}}}, {{{_c2_rl}}}, {{{_c2_sb}}}}};\n"
                            + _c2_body
                            + "\n    }\n  }"
                        )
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
                    and 1 <= m_g_val <= 128
                    and 1 <= k_g_val <= 128
                    and m_g_val * k_g_val <= _bcast_a_max_elems
                    and 32 <= n_g_val <= 512
                    and (n_g_val % 32) == 0
                ):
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
                    use_tiled_bc = (
                        (
                            (not b_is_f16_bc and k_g_val > 16)
                            or (b_is_f16_bc and k_g_val > 32)
                        )
                        and m_g_val >= 8
                        and n_g_val >= 64
                        and (n_g_val % 64) == 0
                    )
                    if use_tiled_bc:
                        uses_lowp_bcast_a_tiled_gemm = True
                        n_tiles_bc = n_g_val // 64
                        gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      dim3 grid_bc(static_cast<unsigned int>(B_g), {n_tiles_bc}u);
      {prefix}lowp_bcast_a_batched_gemm_tiled<{m_g_val}, {n_g_val}, {k_g_val}, {ta_bc}, {al_bc}, {bl_bc}, {ol_bc}, {b1_bc}><<<grid_bc, 128, 0, stream>>>(
          B_g, {alpha_val:.9e}f, {a_ptr_bc}, {b_ptr_bc}, {c_ptr_bc});
    }}
  }}"""
                    else:
                        uses_lowp_bcast_a_gemm = True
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
                    for raw_ln_dk in gemm_stmt.splitlines():
                        if f"cudaMemsetAsync({c_ptr}," in raw_ln_dk:
                            continue
                        ln_dk = raw_ln_dk.replace("(split_k == 1 ? 1 : 0)", "0")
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
                    from ..linalg_codegen import CUDA_CUSOLVER_HELPERS

                    kernel_defs.append(CUDA_CUSOLVER_HELPERS)
            else:
                if not any(
                    "gc_cuda_batched_cholesky_kernel" in kd for kd in kernel_defs
                ):
                    from ..linalg_codegen import CUDA_LINALG_HELPERS

                    kernel_defs.append(CUDA_LINALG_HELPERS)
            batch_dim = _sym_product(a_sym[:-2])
            batch_expr = (
                f"{batch_dim.factor}LL"
                if batch_dim.sym is None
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
                from ..prng import CUDA_PRNG_HELPERS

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
                if cnt_dim.sym is None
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
                    from ..conv_codegen import CUDA_CONV_IM2COL_HELPERS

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
                    from ..conv_codegen import CUDA_CONV_HELPERS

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
            dst_idx_in_step = sym_roles.canonical_dst_idx_step
            can_csr_seg = False
            if (
                has_row_edge
                and len(maps) == 1
                and tuple(node.attrs["axes"]) == (0,)
                and dtype in ("float32", "float64")
                and src_sym
                and src_sym[0] == SymDim(edge_sym, 1)
                and all(d.is_static for d in src_sym[1:])
                and dst_sym
                and dst_sym[0] == SymDim(row_sym, 1)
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr,
    int32_t band_n0 = 0,
    int32_t band_n1 = 0) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  if (d_band_rptr != nullptr) {{
    const int64_t _be = static_cast<int64_t>(__ldg(d_band_rptr + band_n1) - __ldg(d_band_rptr + band_n0));
    const int64_t _bsrc = (_be > 0LL ? _be : 0LL) * {int(src_total.factor)}LL;
    if (_bsrc < src_count) src_count = _bsrc;
  }}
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr,
    int32_t band_n0 = 0,
    int32_t band_n1 = 0) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  if (d_band_rptr != nullptr) {{
    const int64_t _be = static_cast<int64_t>(__ldg(d_band_rptr + band_n1) - __ldg(d_band_rptr + band_n0));
    if (_be < n_edges) n_edges = (_be > 0LL ? _be : 0LL);
  }}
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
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
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n_nodes) * kW;
  if (tid >= total) return;
  const int32_t row = static_cast<int32_t>(tid / kW);
  const int64_t col = tid - static_cast<int64_t>(row) * kW;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int64_t col4 = static_cast<int64_t>(threadIdx.x);
  if (row >= n_nodes || col4 >= kW4) return;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
                            csr_wide_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                            csr_wide_chunk_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (tid >= total4) return;
  const int32_t row = static_cast<int32_t>(tid / kW4);
  const int64_t col4 = tid - static_cast<int64_t>(row) * kW4;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                            csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW2 = {kw2_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total2 = static_cast<int64_t>(n_nodes) * kW2;
  if (tid >= total2) return;
  const int32_t row = static_cast<int32_t>(tid / kW2);
  const int64_t col2 = tid - static_cast<int64_t>(row) * kW2;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw2_sc}LL + 255LL) / 256LL);
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (tid >= total4) return;
  const int32_t row = static_cast<int32_t>(tid / kW4);
  const int64_t col4 = tid - static_cast<int64_t>(row) * kW4;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    else:
                        csr_wide_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""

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
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  constexpr int kSub = {k_sub_sm};
  __shared__ {ty} sm_acc[{k_act_sm}];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_nodes) return;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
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
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);
      }} else {{
        {csr_wide_launch}
      }}"""
                        csr_chunk_launch_block = f"""if (n_csr_nodes <= 512) {{
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);
      }} else {{
        {csr_wide_chunk_launch}
      }}"""
                    else:
                        csr_launch_block = csr_wide_launch
                        csr_chunk_launch_block = csr_wide_chunk_launch
                if use_warp_csr_sc:
                    csr_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_chunk_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                assert row_sym is not None
                n_sid_csr = sym_ids[row_sym]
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
      const int32_t* d_rcnt_csr = has_ext_csr ? ctx->csr.d_row_counts : nullptr;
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
        const int32_t* d_rcnt_csr = ctx->csr.d_row_counts;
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
      const int32_t* d_rcnt_csr = has_ext_csr ? ctx->csr.d_row_counts : nullptr;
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
      const int32_t* d_rcnt_csr = has_ext_csr ? ctx->csr.d_row_counts : nullptr;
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
                sc_dst_only_n, sc_non_dst_n = _classify_step_node_reads((i, *dep_roots))
                sc_mode2_body = sc_chunk_body
                if sc_chunk_ok and can_seg_rscatter:
                    sc_mode2_body = sc_mode2_body.replace(
                        f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                        f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                    )
                if sc_chunk_ok and (not can_seg_rscatter):
                    sc_mode2_body = sc_mode2_body.replace(
                        f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                        f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                    )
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
                    mode2_chunk_stmt=sc_mode2_body,
                    is_dst_csr_reduction=bool(can_csr_seg and sc_chunk_ok),
                    reads_dst_only_node_slots=sc_dst_only_n,
                    reads_non_dst_node_slots=sc_non_dst_n,
                )
            else:
                sc_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                sc_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys(dep_roots),
                    }
                )
                sc_chunk_ok2 = (
                    src_total.sym is not None and dst_total.sym != src_total.sym
                )
                sc2_dst_only_n, sc2_non_dst_n = _classify_step_node_reads(
                    (i, *dep_roots)
                )
                if (
                    i in tcsr_step_map
                    and (not is_max)
                    and (not use_smem_small_table_sc)
                ):
                    tmap_i = tcsr_step_map[i]
                    w_tc = int(src_total.factor)
                    pre_tc_val: list[str] = []
                    tmp_tc = [0]
                    val_tc = _emit_device_read_expr(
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
                        transposed_ns_slots=transposed_ns_slots,
                        tmp_counter=tmp_tc,
                        preamble=pre_tc_val,
                    )
                    src_tc_base = src_step
                    while (
                        plan.steps[src_tc_base].virtual
                        and plan.steps[src_tc_base].node.op
                        in ("reshape", "stop_gradient")
                        and len(plan.steps[src_tc_base].inputs) == 1
                    ):
                        src_tc_base = plan.steps[src_tc_base].inputs[0]
                    src_tc_flat_ok = (
                        dtype == "float32"
                        and (not plan.steps[src_tc_base].virtual)
                        and (src_tc_base in dyn_slot_id)
                        and (plan.steps[src_tc_base].node.spec.dtype == "float32")
                        and (_sym_product(sym_shapes[src_tc_base]) == src_total)
                    )
                    hoisted_tc_concat: list[tuple[int, int, str, int, bool]] | None = (
                        None
                    )
                    src_nd_tc = plan.steps[src_step].node
                    if (
                        src_nd_tc.op == "concat"
                        and len(sym_shapes[src_step]) == 2
                        and int(src_nd_tc.attrs.get("axis", -1)) in (1, -1)
                    ):
                        tc_branches: list[tuple[int, int, str, int, bool]] = []
                        tc_off = 0
                        tc_ok = True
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
                                tc_ok = False
                                break
                            ch_w = 1 if len(ch_s) == 1 else int(ch_s[1].factor)
                            if ch_w <= 0:
                                tc_ok = False
                                break
                            tc_branches.append(
                                (
                                    tc_off,
                                    tc_off + ch_w,
                                    f"dyn_off_{dyn_slot_id[ch_b]}",
                                    ch_w,
                                    (ch_b in fp16_dyn_steps) and (dtype == "float32"),
                                )
                            )
                            tc_off += ch_w
                        if tc_ok and tc_off == w_tc and tc_branches:
                            hoisted_tc_concat = tc_branches
                    (
                        tc_defs,
                        tc_full_stmt,
                        tc_pre_zero,
                        tc_chunk_stmt,
                        tc_mode2_stmt,
                    ) = emit_tcsr_rscatter_kernels_and_launch(
                        step_idx=i,
                        tmap=tmap_i,
                        w_sc=w_tc,
                        dtype=dtype,
                        ty=ty,
                        zero_lit=_zero(dtype),
                        kname=kname,
                        seg_kname=seg_kname,
                        can_seg_rscatter=bool(can_seg_rscatter),
                        seg_launch_code=seg_launch_code,
                        dst_ptr_dev=dst_ptr_dev,
                        dst_ptr_host=dst_ptr_host,
                        dst_cnt_expr=dst_cnt_expr,
                        src_cnt_expr=src_cnt_expr,
                        sl_params=sl_params,
                        sl_args=sl_args,
                        sym_params=sym_params,
                        sym_args=sym_args,
                        pre_csr_val=pre_tc_val,
                        val_csr=val_tc,
                        src_csr_base=src_tc_base,
                        src_csr_flat_ok=src_tc_flat_ok,
                        hoisted_concat_branches=hoisted_tc_concat,
                        dyn_slot_id=dyn_slot_id,
                        fp16_dyn_steps=fp16_dyn_steps,
                        use_bf16_gemm=use_bf16_gemm,
                        prefix=prefix,
                        sc_chunk_ok=sc_chunk_ok2,
                        init_launch=init_launch,
                        auto_zero_prefix=prefix,
                    )
                    kernel_defs.extend(tc_defs)
                    _add_eval(
                        tc_full_stmt,
                        i,
                        i,
                        sc_w,
                        sc_r,
                        force_lane0=(i not in dyn_slot_id),
                        chunk_sym=src_total.sym if sc_chunk_ok2 else None,
                        chunk_kind="accum" if sc_chunk_ok2 else "none",
                        pre_zero_stmt=tc_pre_zero,
                        chunk_stmt=tc_chunk_stmt,
                        mode2_chunk_stmt=tc_mode2_stmt,
                        reads_dst_only_node_slots=sc2_dst_only_n,
                        reads_non_dst_node_slots=sc2_non_dst_n,
                    )
                    continue
                if use_smem_small_table_sc:
                    sc_launch_code = f"""      int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      if (blks > 256) blks = 256;
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
                elif can_seg_rscatter:
                    sc_launch_code = seg_launch_code
                else:
                    sc_launch_code = f"""      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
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
                sc_mode2_body2 = sc_chunk_body2
                if sc_chunk_ok2 and can_seg_rscatter:
                    sc_mode2_body2 = sc_mode2_body2.replace(
                        f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                        f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                    )
                elif sc_chunk_ok2 and (not use_smem_small_table_sc):
                    sc_mode2_body2 = sc_mode2_body2.replace(
                        f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                        f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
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
                    mode2_chunk_stmt=sc_mode2_body2,
                    reads_dst_only_node_slots=sc2_dst_only_n,
                    reads_non_dst_node_slots=sc2_non_dst_n,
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
            and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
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
                    if (
                        any(dim.sym == lead_sym_g for dim in cs_chk)
                        and _leading_sym_axis(cs_chk, lead_sym_g) is None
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
            transposed_ns_slots=transposed_ns_slots,
        )
        kname = f"{prefix}step_{i}_gen"

        # Fast-path elision for standalone constant zero-fill kernels (e.g.
        # public all-zero outputs excluded from `uniform_constants`): replace
        # the custom kernel with a single `cudaMemsetAsync`.
        _is_zero_fill_gen = (
            not pre_g
            and val_g.strip()
            in (
                "0.0f",
                "0.0",
                "0x0.0p+0f",
                "0x0.0p+0",
                "0LL",
                "0",
                "false",
            )
            and i in dyn_slot_id
            and not is_node_inv
        )
        if _is_zero_fill_gen:
            cnt_z = (
                f"{total_sym.factor}LL"
                if total_sym.sym is None
                else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
            )
            el_sz_z = (
                f"sizeof({lowp_ty})"
                if (i in fp16_dyn_steps and dtype == "float32")
                else f"sizeof({ty})"
            )
            z_stmt = (
                f"  {{\n"
                f"    const int64_t cnt = {cnt_z};\n"
                f"    if (cnt > 0) {{\n"
                f"      cudaMemsetAsync(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}], 0, static_cast<size_t>(cnt) * {el_sz_z}, stream);\n"
                f"    }}\n"
                f"  }}"
            )
            if i in topo_invariant_steps:
                topo_eval_stmts.append(z_stmt)
            else:
                z_chunk_ok = (
                    lead_sym_g is not None
                    and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
                )
                _add_eval(
                    z_stmt,
                    i,
                    i,
                    (dyn_slot_id[i],),
                    (),
                    force_lane0=False,
                    chunk_sym=lead_sym_g if z_chunk_ok else None,
                    chunk_kind="normal" if z_chunk_ok else "none",
                )
            continue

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
        # 2D prefix grid lowering for `(*static_prefix, SymDim(S, 1), *static_tail)`
        # kernels (`2 <= P <= 65535`): maps `blockIdx.y` to the static prefix `P`
        # and `blockIdx.x` to `S * T` (vectorized float4/uint2 when `T % 4 == 0`),
        # eliminating every runtime integer division/modulo by `T * S` and giving
        # warp-uniform static prefix coordinates with 100% coalesced stores.
        _sh_g = sym_shapes[i]
        _g_sym_axes = [ax for ax, d in enumerate(_sh_g) if d.sym is not None]
        _g_sym_ax = (
            _g_sym_axes[0]
            if (
                len(_g_sym_axes) == 1
                and _g_sym_axes[0] >= 1
                and int(_sh_g[_g_sym_axes[0]].factor) == 1
            )
            else -1
        )
        _trailing_sym_2d_p = (
            math.prod(int(d.factor) for d in _sh_g[:_g_sym_ax]) if _g_sym_ax >= 1 else 0
        )
        _trailing_sym_2d_t = (
            math.prod(int(d.factor) for d in _sh_g[_g_sym_ax + 1 :])
            if _g_sym_ax >= 1
            else 0
        )
        can_trailing_sym_2d_gen = (
            not can_row_decomp
            and not is_node_inv
            and is_dynamic_step[i]
            and _g_sym_ax >= 1
            and 2 <= _trailing_sym_2d_p <= 65535
            and step.node.op
            not in (
                "runtime_indexed_select",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
            )
        )
        can_2d_vec4_gen = (
            can_trailing_sym_2d_gen
            and _trailing_sym_2d_t >= 4
            and (_trailing_sym_2d_t % 4) == 0
            and i in dyn_slot_id
            and dtype == "float32"
        )
        # Vectorize wide dynamic float32 / lowp step_gen kernels (4 contiguous
        # elements per thread -> uint2 for BF16/FP16, float4 for FP32) whenever
        # the static factor is >= 32 and a multiple of 4, cutting thread count,
        # index arithmetic, and store instructions by 4x.
        can_vec4_gen = (
            not can_trailing_sym_2d_gen
            and i in dyn_slot_id
            and dtype == "float32"
            and (can_row_decomp or can_i32_gen)
            and int(total_sym.factor) >= 32
            and (int(total_sym.factor) % 4) == 0
        )
        # Specialized vectorized uint2/float4 hoisted-branch path for contiguous
        # injective static zero-pad scatters (e.g. padding a `(sym, M_in, W)`
        # tensor into `(sym, M_out, W)` with `W % 4 == 0`), avoiding 4x scalar
        # modulo/div and lowp<->fp32 round-trips on zero lanes.
        _vec4_zpad_scatter: tuple[int, int, int, int, int, int, int, bool] | None = None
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
            # Peel contiguous virtual reshape/slice views to a materialized backing slot
            # so zero-pad scatters of sliced buffers also hit the vectorized fast path.
            _sc_base = _sc_src
            _sc_col_off = 0
            _sc_peel_ok = True
            _sc_saw_slice = False
            while plan.steps[_sc_base].virtual:
                _st_p = plan.steps[_sc_base]
                _op_p = _st_p.node.op
                if _op_p in ("reshape", "stop_gradient") and len(_st_p.inputs) == 1:
                    _sc_base = _st_p.inputs[0]
                elif _op_p == "slice" and len(_st_p.inputs) == 1:
                    _p_in = _st_p.inputs[0]
                    _p_sh = sym_shapes[_p_in]
                    _p_rngs = tuple(_st_p.node.attrs["ranges"])
                    if (
                        _leading_sym_axis(_p_sh, lead_sym_g) == 0
                        and all(d.is_static for d in _p_sh[1:])
                        and len(_p_rngs) == len(_p_sh)
                        and _p_rngs[0][0] == 0
                        and _p_rngs[0][1] == int(_st_p.node.spec.shape[0])
                    ):
                        _sliced_axes = [
                            ax
                            for ax in range(1, len(_p_sh))
                            if _p_rngs[ax] != (0, int(_p_sh[ax].factor))
                        ]
                        if len(_sliced_axes) == 1:
                            _sax = _sliced_axes[0]
                            _pre_prod = 1
                            for _d_pre in _p_sh[1:_sax]:
                                _pre_prod *= int(_d_pre.factor)
                            _post_prod = 1
                            for _d_post in _p_sh[_sax + 1 :]:
                                _post_prod *= int(_d_post.factor)
                            if _pre_prod == 1:
                                _sc_col_off += int(_p_rngs[_sax][0]) * _post_prod
                                _sc_saw_slice = True
                                _sc_base = _p_in
                                continue
                    _sc_peel_ok = False
                    break
                else:
                    _sc_peel_ok = False
                    break
            if (
                _sc_peel_ok
                and not plan.steps[_sc_base].virtual
                and _sc_base in dyn_slot_id
                and (i in fp16_dyn_steps) == (_sc_base in fp16_dyn_steps)
                and plan.steps[_sc_base].node.spec.dtype == "float32"
                and _leading_sym_axis(sym_shapes[_sc_base], lead_sym_g) == 0
                and all(d.is_static for d in sym_shapes[_sc_base][1:])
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
                    _sc_mid = 1
                    for _d_m in sym_shapes[i][1:_sc_ax]:
                        _sc_mid *= int(_d_m.factor)
                    _sc_tail = 1
                    for _d_t in sym_shapes[i][_sc_ax + 1 :]:
                        _sc_tail *= int(_d_t.factor)
                    _sc_out_ax = int(sym_shapes[i][_sc_ax].factor)
                    _sc_in_ax = int(sym_shapes[_sc_src][_sc_ax].factor)
                    _sc_base_row = int(_sym_product(sym_shapes[_sc_base]).factor)
                    _sc_block_in_val = _sc_in_ax * _sc_tail
                    if (
                        (_sc_tail % 4) == 0
                        and (_sc_col_off % 4) == 0
                        and (_sc_base_row % 4) == 0
                        and (not _sc_saw_slice or _sc_mid == 1)
                        and _sc_in_ax == len(_sc_idxs)
                        and 0 <= _sc_idxs[0]
                        and _sc_idxs[0] + _sc_in_ax <= _sc_out_ax
                    ):
                        _sc_src_stride = (
                            _sc_base_row if _sc_saw_slice else _sc_block_in_val
                        )
                        _vec4_zpad_scatter = (
                            _sc_base,
                            _sc_tail,
                            _sc_out_ax,
                            _sc_in_ax,
                            _sc_idxs[0],
                            _sc_src_stride,
                            _sc_col_off,
                            i in fp16_dyn_steps,
                        )
        if can_trailing_sym_2d_gen:
            _ts_sym = _sh_g[_g_sym_ax].sym
            assert _ts_sym is not None
            _ts_sid = sym_ids[_ts_sym]
            _pref_sh = _sh_g[:_g_sym_ax]
            _tail_sh = _sh_g[_g_sym_ax + 1 :]
            _pref_decls_32: list[str] = []
            _pref_coords_32: list[str] = []
            _pref_decls_64: list[str] = []
            _pref_coords_64: list[str] = []
            if len(_pref_sh) == 1:
                _pref_coords_32.append("p_idx")
                _pref_coords_64.append("p_idx64")
            else:
                for _pax in range(len(_pref_sh)):
                    _pc32 = _cuda_sym_coord(
                        "p_idx", _pref_sh, _pax, sym_ids, use_i32=True
                    )
                    _pref_decls_32.append(
                        f"    const unsigned int p_c{_pax} = static_cast<unsigned int>({_pc32});"
                    )
                    _pref_coords_32.append(f"p_c{_pax}")
                    _pref_decls_64.append(
                        f"    const int64_t p_c64_{_pax} = static_cast<int64_t>({_pc32});"
                    )
                    _pref_coords_64.append(f"p_c64_{_pax}")

            if _trailing_sym_2d_t == 1:
                # Trailing symbolic axis `(*P, S)` (plus any trailing unit axes):
                # 1D thread index along `S` with constant 0 coords for trailing 1s.
                _n_tail_ones = max(0, len(_sh_g) - len(_pref_sh) - 1)
                _ts_coords_64 = (*_pref_coords_64, "e_idx", *("0LL",) * _n_tail_ones)
                _ts_coords_32 = (*_pref_coords_32, "ue_idx", *("0u",) * _n_tail_ones)
                pre_ts64, val_ts64 = _emit_step_compute_stmt(
                    i,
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
                    force_i32=False,
                    coords_hint=(_sh_g, _ts_coords_64),
                    transposed_ns_slots=transposed_ns_slots,
                )
                out_store_ts64 = _format_gen_store(val_ts64)
                if can_i32_gen:
                    pre_ts32, val_ts32 = _emit_step_compute_stmt(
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
                        coords_hint=(_sh_g, _ts_coords_32),
                        transposed_ns_slots=transposed_ns_slots,
                    )
                    out_store_ts32 = _format_gen_store(val_ts32)
                    guard_expr = " && ".join(i32_guard_terms)
                    body_ts = (
                        f"  const int64_t e_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  if (e_idx >= sym{_ts_sid}) return;\n"
                        f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                        f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                        f"  const int64_t idx = p_idx64 * sym{_ts_sid} + e_idx;\n"
                        f"  if ({guard_expr}) {{\n"
                        f"    const unsigned int ue_idx = static_cast<unsigned int>(e_idx);\n"
                        f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                        + ("\n".join(_pref_decls_32) + "\n" if _pref_decls_32 else "")
                        + f"    {chr(10).join('    ' + p for p in pre_ts32)}\n"
                        + f"    {out_store_ts32}\n"
                        + "  } else {\n"
                        + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                        + f"    {chr(10).join('    ' + p for p in pre_ts64)}\n"
                        + f"    {out_store_ts64}\n"
                        + "  }"
                    )
                else:
                    body_ts = (
                        f"  const int64_t e_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  if (e_idx >= sym{_ts_sid}) return;\n"
                        f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                        f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                        f"  const int64_t idx = p_idx64 * sym{_ts_sid} + e_idx;\n"
                        + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                        + f"  {chr(10).join('  ' + p for p in pre_ts64)}\n"
                        + f"  {out_store_ts64}"
                    )
            else:
                # Middle symbolic axis `(*P, S, *T)` with static tail `T >= 2`:
                # `blockIdx.y = p_idx`, `blockIdx.x` covers `S * T` (vectorized 4x
                # when `T % 4 == 0`), so dividing by compile-time constant `T`
                # recovers `s_coord` and `tail_coords` with ZERO divisions by `sym`.
                _t2d = _trailing_sym_2d_t
                _tail_decls_32: list[str] = []
                _tail_coords_32: list[str] = []
                _tail_decls_64: list[str] = []
                _tail_coords_64: list[str] = []
                if len(_tail_sh) == 1:
                    _tail_coords_32.append("ut_lin")
                    _tail_coords_64.append("t_lin64")
                else:
                    for _tax in range(len(_tail_sh)):
                        _tc32 = _cuda_sym_coord(
                            "ut_lin", _tail_sh, _tax, sym_ids, use_i32=True
                        )
                        _tail_decls_32.append(
                            f"      const unsigned int t_c{_tax} = static_cast<unsigned int>({_tc32});"
                        )
                        _tail_coords_32.append(f"t_c{_tax}")
                        _tc64 = _cuda_sym_coord(
                            "t_lin64", _tail_sh, _tax, sym_ids, use_i32=False
                        )
                        _tail_decls_64.append(
                            f"      const int64_t t_c64_{_tax} = static_cast<int64_t>({_tc64});"
                        )
                        _tail_coords_64.append(f"t_c64_{_tax}")
                pre_mt64, val_mt64 = _emit_step_compute_stmt(
                    i,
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
                    force_i32=False,
                    coords_hint=(
                        _sh_g,
                        (*_pref_coords_64, "s_idx64", *_tail_coords_64),
                    ),
                    transposed_ns_slots=transposed_ns_slots,
                )
                pre_mt32, val_mt32 = (
                    _emit_step_compute_stmt(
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
                        coords_hint=(
                            _sh_g,
                            (*_pref_coords_32, "us_idx", *_tail_coords_32),
                        ),
                        transposed_ns_slots=transposed_ns_slots,
                    )
                    if can_i32_gen
                    else ([], "")
                )
                if can_2d_vec4_gen:
                    _sl_2d = dyn_slot_id[i]
                    if i in fp16_dyn_steps:
                        _lp_p2 = (
                            "__floats2bfloat162_rn"
                            if use_bf16_gemm
                            else "__floats2half2_rn"
                        )
                        _lp_t2 = "__nv_bfloat162" if use_bf16_gemm else "__half2"
                        _v4_st_2d = (
                            f"  {{\n"
                            f"    const {_lp_t2} h01 = {_lp_p2}(out_v[0], out_v[1]);\n"
                            f"    const {_lp_t2} h23 = {_lp_p2}(out_v[2], out_v[3]);\n"
                            f"    *reinterpret_cast<uint2*>(reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{_sl_2d}) + idx4) = "
                            f"make_uint2(*reinterpret_cast<const unsigned int*>(&h01), *reinterpret_cast<const unsigned int*>(&h23));\n"
                            f"  }}"
                        )
                    else:
                        _v4_st_2d = (
                            f"  *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{_sl_2d}) + idx4) = "
                            f"make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);"
                        )
                    _st_lim = f"(sym{_ts_sid} * {_t2d}LL)"
                    if can_i32_gen:
                        guard_expr = " && ".join(i32_guard_terms)
                        body_ts = (
                            f"  const int64_t st_idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                            f"  const int64_t st_lim = {_st_lim};\n"
                            f"  if (st_idx4 >= st_lim) return;\n"
                            f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                            f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                            f"  const int64_t idx4 = p_idx64 * st_lim + st_idx4;\n"
                            f"  const int64_t s_idx64 = st_idx4 / {_t2d}LL;\n"
                            f"  const int64_t t_base64 = st_idx4 - s_idx64 * {_t2d}LL;\n"
                            f"  float out_v[4];\n"
                            f"  if ({guard_expr}) {{\n"
                            f"    const unsigned int us_idx = static_cast<unsigned int>(s_idx64);\n"
                            f"    const unsigned int ut_base = static_cast<unsigned int>(t_base64);\n"
                            f"    const unsigned int uidx4 = static_cast<unsigned int>(idx4);\n"
                            + (
                                "\n".join(_pref_decls_32) + "\n"
                                if _pref_decls_32
                                else ""
                            )
                            + "#pragma unroll\n"
                            + "    for (unsigned int _v = 0u; _v < 4u; ++_v) {\n"
                            + "      const unsigned int ut_lin = ut_base + _v;\n"
                            + "      const unsigned int uidx = uidx4 + _v;\n"
                            + (
                                "\n".join(_tail_decls_32) + "\n"
                                if _tail_decls_32
                                else ""
                            )
                            + f"      {chr(10).join('      ' + p for p in pre_mt32)}\n"
                            + f"      out_v[_v] = ({val_mt32});\n"
                            + "    }\n"
                            + "  } else {\n"
                            + (
                                "\n".join(_pref_decls_64) + "\n"
                                if _pref_decls_64
                                else ""
                            )
                            + "#pragma unroll\n"
                            + "    for (int64_t _v = 0; _v < 4LL; ++_v) {\n"
                            + "      const int64_t t_lin64 = t_base64 + _v;\n"
                            + "      const int64_t idx = idx4 + _v;\n"
                            + (
                                "\n".join(_tail_decls_64) + "\n"
                                if _tail_decls_64
                                else ""
                            )
                            + f"      {chr(10).join('      ' + p for p in pre_mt64)}\n"
                            + f"      out_v[_v] = ({val_mt64});\n"
                            + "    }\n"
                            + "  }\n"
                            + _v4_st_2d
                        )
                    else:
                        body_ts = (
                            f"  const int64_t st_idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                            f"  const int64_t st_lim = {_st_lim};\n"
                            f"  if (st_idx4 >= st_lim) return;\n"
                            f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                            f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                            f"  const int64_t idx4 = p_idx64 * st_lim + st_idx4;\n"
                            f"  const int64_t s_idx64 = st_idx4 / {_t2d}LL;\n"
                            f"  const int64_t t_base64 = st_idx4 - s_idx64 * {_t2d}LL;\n"
                            f"  float out_v[4];\n"
                            + (
                                "\n".join(_pref_decls_64) + "\n"
                                if _pref_decls_64
                                else ""
                            )
                            + "#pragma unroll\n"
                            + "  for (int64_t _v = 0; _v < 4LL; ++_v) {\n"
                            + "    const int64_t t_lin64 = t_base64 + _v;\n"
                            + "    const int64_t idx = idx4 + _v;\n"
                            + (
                                "\n".join(_tail_decls_64) + "\n"
                                if _tail_decls_64
                                else ""
                            )
                            + f"    {chr(10).join('    ' + p for p in pre_mt64)}\n"
                            + f"    out_v[_v] = ({val_mt64});\n"
                            + "  }\n"
                            + _v4_st_2d
                        )
                else:
                    out_store_mt64 = _format_gen_store(val_mt64)
                    _st_lim = f"(sym{_ts_sid} * {_t2d}LL)"
                    if can_i32_gen:
                        out_store_mt32 = _format_gen_store(val_mt32)
                        guard_expr = " && ".join(i32_guard_terms)
                        body_ts = (
                            f"  const int64_t st_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            f"  const int64_t st_lim = {_st_lim};\n"
                            f"  if (st_idx >= st_lim) return;\n"
                            f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                            f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                            f"  const int64_t idx = p_idx64 * st_lim + st_idx;\n"
                            f"  const int64_t s_idx64 = st_idx / {_t2d}LL;\n"
                            f"  const int64_t t_lin64 = st_idx - s_idx64 * {_t2d}LL;\n"
                            f"  if ({guard_expr}) {{\n"
                            f"    const unsigned int us_idx = static_cast<unsigned int>(s_idx64);\n"
                            f"    const unsigned int ut_lin = static_cast<unsigned int>(t_lin64);\n"
                            f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                            + (
                                "\n".join(_pref_decls_32) + "\n"
                                if _pref_decls_32
                                else ""
                            )
                            + (
                                "\n".join(_tail_decls_32) + "\n"
                                if _tail_decls_32
                                else ""
                            )
                            + f"    {chr(10).join('    ' + p for p in pre_mt32)}\n"
                            + f"    {out_store_mt32}\n"
                            + "  } else {\n"
                            + (
                                "\n".join(_pref_decls_64) + "\n"
                                if _pref_decls_64
                                else ""
                            )
                            + (
                                "\n".join(_tail_decls_64) + "\n"
                                if _tail_decls_64
                                else ""
                            )
                            + f"    {chr(10).join('    ' + p for p in pre_mt64)}\n"
                            + f"    {out_store_mt64}\n"
                            + "  }"
                        )
                    else:
                        body_ts = (
                            f"  const int64_t st_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            f"  const int64_t st_lim = {_st_lim};\n"
                            f"  if (st_idx >= st_lim) return;\n"
                            f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                            f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                            f"  const int64_t idx = p_idx64 * st_lim + st_idx;\n"
                            f"  const int64_t s_idx64 = st_idx / {_t2d}LL;\n"
                            f"  const int64_t t_lin64 = st_idx - s_idx64 * {_t2d}LL;\n"
                            + (
                                "\n".join(_pref_decls_64) + "\n"
                                if _pref_decls_64
                                else ""
                            )
                            + (
                                "\n".join(_tail_decls_64) + "\n"
                                if _tail_decls_64
                                else ""
                            )
                            + f"  {chr(10).join('  ' + p for p in pre_mt64)}\n"
                            + f"  {out_store_mt64}"
                        )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_ts}
}}
""")
        elif _vec4_zpad_scatter is not None:
            (
                _zs_src,
                _zs_tail,
                _zs_out_ax,
                _zs_in_ax,
                _zs_lo,
                _zs_src_stride,
                _zs_col_off,
                _zs_lp,
            ) = _vec4_zpad_scatter
            _zs_hi = _zs_lo + _zs_in_ax
            _zs_block_out = _zs_out_ax * _zs_tail
            _zs_vec_ty = "uint2" if _zs_lp else "float4"
            _zs_el_ty = lowp_ty if _zs_lp else "float"
            _zs_zero = (
                "make_uint2(0u, 0u)"
                if _zs_lp
                else "make_float4(0.0f, 0.0f, 0.0f, 0.0f)"
            )
            _zs_dst_off = dyn_slot_id[i]
            _zs_src_off = dyn_slot_id[_zs_src]
            _zs_off_term = f" + {_zs_col_off}LL" if _zs_col_off > 0 else ""
            body_gen = (
                f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                f"  if (idx4 >= count) return;\n"
                f"  const int64_t blk_i = idx4 / {_zs_block_out}LL;\n"
                f"  const int64_t blk_rem = idx4 - blk_i * {_zs_block_out}LL;\n"
                f"  const unsigned int sc_t = static_cast<unsigned int>(blk_rem / {_zs_tail}LL);\n"
                f"  {_zs_vec_ty} v_out = {_zs_zero};\n"
                f"  if (sc_t >= {_zs_lo}u && sc_t < {_zs_hi}u) {{\n"
                f"    const int64_t tail_off = blk_rem - static_cast<int64_t>(sc_t) * {_zs_tail}LL;\n"
                f"    const int64_t src_idx4 = blk_i * {_zs_src_stride}LL{_zs_off_term} + static_cast<int64_t>(sc_t - {_zs_lo}u) * {_zs_tail}LL + tail_off;\n"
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
                transposed_ns_slots=transposed_ns_slots,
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
                    transposed_ns_slots=transposed_ns_slots,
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
        if can_trailing_sym_2d_gen:
            _ts_sym_l = _sh_g[_g_sym_ax].sym
            assert _ts_sym_l is not None
            _ts_sid_l = sym_ids[_ts_sym_l]
            _gx_div = 1024 if can_2d_vec4_gen else 256
            _st_mul_expr = (
                f"(ctx->sym_extents[{_ts_sid_l}] * {_trailing_sym_2d_t}LL)"
                if _trailing_sym_2d_t > 1
                else f"ctx->sym_extents[{_ts_sid_l}]"
            )
            gen_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t s_ext = {_st_mul_expr};
    if (cnt > 0 && s_ext > 0) {{
      dim3 grid_2d(static_cast<unsigned int>((s_ext + {_gx_div - 1}LL) / {_gx_div}LL), {_trailing_sym_2d_p}u);
      {kname}<<<grid_2d, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
        elif is_load_time:
            zero_syms = "".join(", 0LL" for _ in range(len(sym_order)))
            load_time_stmts.append(f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + {blks_div_g - 1}LL) / {blks_div_g}LL);
      {kname}<<<blks, 256>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{zero_syms});
    }}
  }}""")
            gen_stmt = ""
        else:
            gen_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + {blks_div_g - 1}LL) / {blks_div_g}LL);
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
        if not is_load_time:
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
                        elif (
                            st_chk.node.op == "einsum"
                            and _leading_sym_axis(sym_shapes[d_chk], lead_sym_g) is None
                        ):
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
                            if (
                                any(dim.sym == lead_sym_g for dim in cs_chk)
                                and _leading_sym_axis(cs_chk, lead_sym_g) is None
                            ):
                                gen_chunk_ok = False
                                break
                        if not gen_chunk_ok:
                            break
                g_dst_only_n, g_non_dst_n = _classify_step_node_reads((i,))
                g_is_pw_node = (
                    gen_chunk_ok
                    and lead_sym_g == _rb_node_sym
                    and (i in dyn_slot_id)
                    and _is_pure_pointwise_node_op((i,), g_w, g_r, uses_offs_ptr=False)
                )
                _add_eval(
                    gen_stmt,
                    i,
                    i,
                    g_w,
                    g_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=lead_sym_g if gen_chunk_ok else None,
                    chunk_kind="normal" if gen_chunk_ok else "none",
                    is_pointwise_node_op=g_is_pw_node,
                    reads_dst_only_node_slots=g_dst_only_n,
                    reads_non_dst_node_slots=g_non_dst_n,
                )

    if len(emitted_tile_gemm_ids) != len(tile_gemm_regions):
        missing_tg = sorted(
            r.region_id
            for r in tile_gemm_regions
            if r.region_id not in emitted_tile_gemm_ids
        )
        raise RuntimeError(
            f"TileCrossGemm anchor emission mismatch: missing region_ids {missing_tg}"
        )
    if len(emitted_fsc_ids) != len(fsc_regions):
        missing_fsc = sorted(
            r.region_id for r in fsc_regions if r.region_id not in emitted_fsc_ids
        )
        raise RuntimeError(
            f"FusedStaticChain anchor emission mismatch: missing region_ids {missing_fsc}"
        )

    return StepEmitResult(
        auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
        tcsr_maps=tcsr_maps,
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
