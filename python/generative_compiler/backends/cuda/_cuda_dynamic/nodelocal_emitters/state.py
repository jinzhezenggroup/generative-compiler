"""Shared context and per-region working state for NodeLocal CUDA emitters."""

from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
    from ...cuda_resident_dynamic_plan import _NodeLocalRegion


@dataclasses.dataclass
class NodeLocalEmitContext:
    """Explicit emitter state passed to :func:`emit_region_kernel`."""

    _eff_nonvirt_deps: typing.Any
    _match_vec_slice_src_for_sym: typing.Any
    _region_live_steps: typing.Any
    all_consumers: typing.Any
    auto_csr_dst_idx_slot: typing.Any
    canonical_csr_map_slot: typing.Any
    demand_sparsity_masks: typing.Any
    direct_sparse_a_info: typing.Any
    dyn_slot_id: typing.Any
    dynk_prologue_detached_outputs: typing.Any
    edge_sym: typing.Any
    fp16_dyn_steps: typing.Any
    fp16_weight_map: typing.Any
    fused_dot_by_reg: typing.Any
    fused_dot_epilogue: typing.Any
    fused_fp16_reg_step: typing.Any
    inline_mma_absorbed: typing.Any
    inline_mma_budget: typing.Any
    inline_simt_absorbed: typing.Any
    inline_simt_budget: typing.Any
    lowp_1_to_f: typing.Any
    lowp_2_to_f2: typing.Any
    lowp_f2_to_2: typing.Any
    lowp_f_to_1: typing.Any
    lowp_ty: typing.Any
    lowp_ty2: typing.Any
    mutable_static_steps: typing.Any
    nl_receiver_csr_budget: typing.Any
    nl_receiver_csr_launches: typing.Any
    nl_scatter_by_reg: typing.Any
    nl_scatter_elided_outputs: typing.Any
    nl_scatter_epilogue: typing.Any
    node_invariant_widths: typing.Any
    plan: typing.Any
    prefix: typing.Any
    reg_zero_inputs: typing.Any
    row_sym: typing.Any
    static_const_values: typing.Any
    static_offsets: typing.Any
    struct_sparsity_masks: typing.Any
    support_backing_sources: typing.Any
    support_step_dep_overrides: typing.Any
    sym_ids: typing.Any
    sym_order: typing.Any
    sym_shapes: typing.Any
    table_offsets: typing.Any
    uniform_constants: typing.Any
    use_bf16_gemm: typing.Any
    uses_auto_csr: typing.Any
    low_ir_kernels: set[str] = dataclasses.field(default_factory=set)


@dataclasses.dataclass
class NodeLocalRegionState:
    """Mutable per-region lowering state threaded across NodeLocal emitter phases."""

    ctx: NodeLocalEmitContext
    reg: _NodeLocalRegion
    _LANE_REG_POINTWISE_OPS: typing.Any = None
    _al_target_map: typing.Any = None
    _emit_nl_scatter_epilogue: typing.Any = None
    _epilogue_pinned_steps: typing.Any = None
    _find_dead_smem_gap: typing.Any = None
    _is_lane_aligned_mm_consumer: typing.Any = None
    _live_mr_iv: typing.Any = None
    _live_reg_iv: typing.Any = None
    _match_vec_slice_src: typing.Any = None
    _nl_alias_target: typing.Any = None
    _nl_gather_srcs: typing.Any = None
    _peak_with: typing.Any = None
    _pos_act: typing.Any = None
    _pos_of_reg: typing.Any = None
    _sc_blk_red_maps: typing.Any = None
    _sc_dead_tile: typing.Any = None
    _sc_direct_sparse_steps: typing.Any = None
    _sc_extra_smem_fixed: typing.Any = None
    _sc_extra_smem_per_node: typing.Any = None
    _sc_map_idx: typing.Any = None
    _sc_sm_red_rows: typing.Any = None
    _sc_tail_stage_off: typing.Any = None
    _sc_unique_maps: typing.Any = None
    active_eval_steps: typing.Any = None
    all_eval_set: typing.Any = None
    all_eval_steps: typing.Any = None
    body_lines: typing.Any = None
    eff_smem_offsets: typing.Any = None
    eff_use_offs_ptr: typing.Any = None
    ext_direct_or_virt_consumers: typing.Any = None
    ext_in_steps: typing.Any = None
    fp16_skip_f32: typing.Any = None
    fp16_step: typing.Any = None
    fused_dot_info: typing.Any = None
    fused_epi_info: typing.Any = None
    fused_fp16_info: typing.Any = None
    has_inline_gemm: typing.Any = None
    has_inline_mma: typing.Any = None
    has_inline_simt: typing.Any = None
    hoisted_offs: typing.Any = None
    kname: typing.Any = None
    live_reg_steps: typing.Any = None
    max_static_smem: typing.Any = None
    multi_row_reg_budget: typing.Any = None
    nl_local_vars: typing.Any = None
    nl_occ_budget: typing.Any = None
    nl_reg_decls: typing.Any = None
    nl_reg_promoted: typing.Any = None
    nl_reg_var_names: typing.Any = None
    nl_virtual_row_loads: typing.Any = None
    node_w: typing.Any = None
    nodes_per_blk: typing.Any = None
    prefer_w32: typing.Any = None
    rc_spec: typing.Any = None
    rc_used_direct_atomic: typing.Any = None
    reg_budget_floats: typing.Any = None
    reg_mma_specs: typing.Any = None
    reg_scatters: typing.Any = None
    reg_sid: typing.Any = None
    reg_simt_specs: typing.Any = None
    reg_sym: typing.Any = None
    simt_smem_f_pad: typing.Any = None
    slot_args: typing.Any = None
    slot_params: typing.Any = None
    smem_f: typing.Any = None
    smem_per_sm_nl: typing.Any = None
    smem_slot_args: typing.Any = None
    smem_slot_params: typing.Any = None
    sorted_slots: typing.Any = None
    staged_einsum_inputs: typing.Any = None
    staged_reg_inputs: typing.Any = None
    step_direct_or_virt_consumers: typing.Any = None
    sym_args: typing.Any = None
    sym_params: typing.Any = None
    threads_per_blk: typing.Any = None
    tot_ptr_expr: typing.Any = None
    tot_ty: typing.Any = None
    virtual_bs_aliases: typing.Any = None
    virtual_bs_specs: typing.Any = None
    virtual_ga_aliases: typing.Any = None
    virtual_ga_specs: typing.Any = None
    weighted_fold_specs: typing.Any = None
    zero_ins: typing.Any = None


__all__ = ["NodeLocalEmitContext", "NodeLocalRegionState"]
