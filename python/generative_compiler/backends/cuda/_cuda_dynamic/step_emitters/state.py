"""Shared state dataclasses for dynamic CUDA step emitters."""

from __future__ import annotations

import dataclasses
import typing

from ..nodelocal_emit import emit_region_kernel

if typing.TYPE_CHECKING:
    from ...cuda_resident_dynamic_plan import _NodeLocalRegion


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
    _emit_dynk_sum2_prologue_kernel: typing.Any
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
    csr_tile_absorbed: typing.Any
    csr_tile_launch: typing.Any
    depends_on_dyn_input: typing.Any
    disjoint_static_zero_steps: typing.Any
    dual_sum_dynk_elided: typing.Any
    dual_sum_dynk_partner: typing.Any
    dyn_slot_id: typing.Any
    dynk_b2_a_prologue: typing.Any
    dynk_concat_b2_a_prologue: typing.Any
    dynk_prologue_elided_regions: typing.Any
    dynk_single_prologue: typing.Any
    dynk_sum2_prologue: typing.Any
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
    ext_sym_ids: typing.Any = None
    low_ir_kernels: set[str] = dataclasses.field(default_factory=set)
    ext_out_steps_by_parent: typing.Any = None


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


@dataclasses.dataclass
class StepEmitState:
    """Mutable per-plan loop state shared across step sub-emitters."""

    ctx: StepEmitContext
    tcsr_maps: typing.Any
    tcsr_step_map: typing.Any
    last_fp16_scratch_step: int | None = None
    last_fp16_scratch_op: int | None = None
    emitted_tile_gemm_ids: set[int] = dataclasses.field(default_factory=set)
    emitted_fsc_ids: set[int] = dataclasses.field(default_factory=set)

    def emit_region_kernel(self, reg: _NodeLocalRegion) -> tuple[str, str]:
        """Emit a NodeLocal region kernel and synchronize auto-CSR flags."""
        nl_ctx = self.ctx.nl_emit_ctx
        nl_ctx.uses_auto_csr = self.ctx.uses_auto_csr
        nl_ctx.auto_csr_dst_idx_slot = self.ctx.auto_csr_dst_idx_slot
        res = emit_region_kernel(nl_ctx, reg)
        self.ctx.uses_auto_csr = nl_ctx.uses_auto_csr
        self.ctx.auto_csr_dst_idx_slot = nl_ctx.auto_csr_dst_idx_slot
        return res

    def set_fp16_scratch_cache(
        self, step_id: int | None, producer_op: int | None
    ) -> None:
        """Update or clear the active FP16 activation-scratch cache entry."""
        self.last_fp16_scratch_step = step_id
        self.last_fp16_scratch_op = producer_op if step_id is not None else None


__all__ = ["StepEmitContext", "StepEmitResult", "StepEmitState"]
