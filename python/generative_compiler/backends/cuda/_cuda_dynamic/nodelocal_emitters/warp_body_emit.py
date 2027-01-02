"""NodeLocal warp-cooperative SMEM step body emitter (inline MMA/SIMT, reductions, matmuls)."""

from __future__ import annotations

import math
import re
import typing

from .....backends.cpu.cpu_resident_emit import _accumulation_dtype
from .....ir.dynamic_symbolic import SymDim, _sym_product
from ...cuda_resident_dynamic_expr import (
    _emit_device_read_expr,
    _emit_step_compute_stmt,
)
from ...cuda_resident_dynamic_plan import (
    _cuda_lit,
    _cuda_sym_coord,
    _cuda_sym_flat,
    _hbm_node_offset_expr,
    _local_eff_shape,
    _simplify_reg_array_subscripts,
)
from ..nodelocal_inline_mma import emit_inline_mma_step_code
from ..nodelocal_inline_simt import InlineSimtBudget, emit_inline_simt_step_code
from ..nodelocal_opt import (
    emit_warp_coalesced_inner32_reduce,
)
from ..warp_matmul import (
    _try_emit_warp_2d_matmul,
    _try_emit_warp_sampled_contract,
)

if typing.TYPE_CHECKING:
    from .state import NodeLocalRegionState


def emit_warp_region_body(rs: NodeLocalRegionState) -> None:
    """NodeLocal warp-cooperative SMEM step body emitter (inline MMA/SIMT, reductions, matmuls)."""
    ctx = rs.ctx
    reg = rs.reg
    demand_sparsity_masks = ctx.demand_sparsity_masks
    direct_sparse_a_info = ctx.direct_sparse_a_info
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_weight_map = ctx.fp16_weight_map
    inline_mma_absorbed = ctx.inline_mma_absorbed
    inline_simt_absorbed = ctx.inline_simt_absorbed
    inline_simt_budget = ctx.inline_simt_budget
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_f_to_1 = ctx.lowp_f_to_1
    lowp_ty = ctx.lowp_ty
    mutable_static_steps = ctx.mutable_static_steps
    nl_scatter_epilogue = ctx.nl_scatter_epilogue
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    static_const_values = ctx.static_const_values
    static_offsets = ctx.static_offsets
    struct_sparsity_masks = ctx.struct_sparsity_masks
    support_step_dep_overrides = ctx.support_step_dep_overrides
    sym_ids = ctx.sym_ids
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    _al_target_map = rs._al_target_map
    _emit_nl_scatter_epilogue = rs._emit_nl_scatter_epilogue
    _find_dead_smem_gap = rs._find_dead_smem_gap
    _sc_blk_red_maps = rs._sc_blk_red_maps
    _sc_dead_tile = rs._sc_dead_tile
    _sc_direct_sparse_steps = rs._sc_direct_sparse_steps
    _sc_map_idx = rs._sc_map_idx
    _sc_sm_red_rows = rs._sc_sm_red_rows
    _sc_tail_stage_off = rs._sc_tail_stage_off
    active_eval_steps = rs.active_eval_steps
    body_lines = rs.body_lines
    eff_smem_offsets = rs.eff_smem_offsets
    eff_use_offs_ptr = rs.eff_use_offs_ptr
    fp16_skip_f32 = rs.fp16_skip_f32
    fp16_step = rs.fp16_step
    has_inline_gemm = rs.has_inline_gemm
    has_inline_simt = rs.has_inline_simt
    nl_local_vars = rs.nl_local_vars
    nl_reg_decls = rs.nl_reg_decls
    nl_reg_promoted = rs.nl_reg_promoted
    nl_reg_var_names = rs.nl_reg_var_names
    nl_virtual_row_loads = rs.nl_virtual_row_loads
    node_w = rs.node_w
    rc_spec = rs.rc_spec
    reg_scatters = rs.reg_scatters
    reg_sym = rs.reg_sym
    simt_smem_f_pad = rs.simt_smem_f_pad
    smem_f = rs.smem_f
    staged_einsum_inputs = rs.staged_einsum_inputs
    staged_reg_inputs = rs.staged_reg_inputs
    virtual_bs_aliases = rs.virtual_bs_aliases
    virtual_bs_specs = rs.virtual_bs_specs
    weighted_fold_specs = rs.weighted_fold_specs
    body_lines: list[str] = []
    if staged_reg_inputs:
        for ch_sr, n_sr in staged_reg_inputs:
            sl_sr = dyn_slot_id[ch_sr]
            ch_w_sr = n_sr * 32
            off_sr = (
                f"__ldg(dyn_offs + {sl_sr})" if eff_use_offs_ptr else f"dyn_off_{sl_sr}"
            )
            if ch_sr in fp16_dyn_steps:
                ld_sr = f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_sr}) + static_cast<size_t>(node_i) * {ch_w_sr}ULL + (_r << 5u) + static_cast<unsigned int>(l_lane)))"
            else:
                ld_sr = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_sr}) + static_cast<size_t>(node_i) * {ch_w_sr}ULL + (_r << 5u) + static_cast<unsigned int>(l_lane))"
            body_lines.append(
                f"#pragma unroll\n"
                f"  for (unsigned int _r = 0u; _r < {n_sr}u; ++_r) {{\n"
                f"    reg_s{ch_sr}[_r] = {ld_sr};\n"
                f"  }}"
            )
    if staged_einsum_inputs:
        if has_inline_gemm:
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
                f"__ldg(dyn_offs + {sl_st})" if eff_use_offs_ptr else f"dyn_off_{sl_st}"
            )
            if (
                not has_inline_gemm
                and node_w == 32
                and ch_st in fp16_dyn_steps
                and ch_w >= 256
                and (ch_w % 8) == 0
            ):
                _lp2_to_f2 = "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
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
                not has_inline_gemm
                and node_w == 32
                and ch_st in fp16_dyn_steps
                and ch_w >= 128
                and (ch_w % 4) == 0
            ):
                _lp2_to_f2 = "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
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
                not has_inline_gemm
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
                    ld_st = f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + j))"
                else:
                    ld_st = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + j)"
                body_lines.append(
                    f"  for (unsigned int j = static_cast<unsigned int>(l_lane); j < {ch_w}u; j += kNodeW) {{\n"
                    f"    sm_node[{st_off} + j] = {ld_st};\n"
                    f"  }}"
                )
        if has_inline_gemm:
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
            _r_chs = (
                (_al_target_map[cur_r],)
                if cur_r in _al_target_map
                else support_step_dep_overrides.get(cur_r, plan.steps[cur_r].inputs)
            )
            for ch_r in _r_chs:
                if ch_r in virtual_bs_aliases:
                    _y_bs = virtual_bs_specs[virtual_bs_aliases[ch_r]].src_y_step
                    if _y_bs in eff_smem_offsets and _y_bs not in staged_einsum_inputs:
                        out_iv.append(_smem_interval_of(_y_bs))
                elif (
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
    simt_smem_f_pad = (
        InlineSimtBudget.sm_all_stride_for(smem_f) if has_inline_simt else smem_f
    )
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
                None if _a_sm_im is not None else dyn_slot_id.get(_sp_im.a_base_step)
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
        if s in inline_simt_absorbed:
            if in_nl_ep_loop:
                body_lines.append("    }\n  }\n  __syncthreads();")
                in_nl_ep_loop = False
            dirty_writes.clear()
            dirty_reads.clear()
            _sp_is = inline_simt_absorbed[s]
            _w_off_is = static_offsets[_sp_is.b_step]
            _a_sm_is = eff_smem_offsets.get(_sp_is.a_base_step)
            _a_sl_is = (
                None if _a_sm_is is not None else dyn_slot_id.get(_sp_is.a_base_step)
            )
            _y_sm_is = eff_smem_offsets.get(s)
            _y_sl_is = (
                dyn_slot_id[s]
                if (s in reg.external_outputs and s in dyn_slot_id)
                else None
            )
            body_lines.append(
                emit_inline_simt_step_code(
                    _sp_is,
                    w_static_off=_w_off_is,
                    a_smem_off=_a_sm_is,
                    a_dyn_slot=_a_sl_is,
                    y_smem_off=_y_sm_is,
                    y_dyn_slot=_y_sl_is,
                    use_dyn_offs_ptr=eff_use_offs_ptr,
                    smem_f_pad=simt_smem_f_pad,
                    bk=inline_simt_budget.bk,
                )
            )
            continue
        if has_inline_gemm and not in_nl_ep_loop:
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
        # Reserve dead-SMEM scratch intervals (if used by sampled_contract
        # coalesced staging or batched scatter reduction) in hazard tracking!
        _sc_stage_off_s: int | None = None
        if (
            node_w == 32
            and st_s.node.op == "sampled_contract"
            and st_s.node.spec.dtype == "float32"
            and inner > 64
            and s in reg.external_outputs
            and s not in eff_smem_offsets
        ):
            _g_sc_o = _find_dead_smem_gap(_s_idx, (inner + 3) & ~3)
            if _g_sc_o is not None:
                _sc_stage_off_s = _g_sc_o[0]
            elif _sc_tail_stage_off is not None and inner <= 256:
                _sc_stage_off_s = _sc_tail_stage_off
            if _sc_stage_off_s is not None:
                _iv_sc_o = (_sc_stage_off_s, _sc_stage_off_s + ((inner + 3) & ~3))
                step_writes.append(_iv_sc_o)
                step_reads.append(_iv_sc_o)
        if s in _sc_dead_tile and rc_spec is None:
            _dt_off, _dt_rows = _sc_dead_tile[s]
            _iv_dt = (_dt_off, _dt_off + _dt_rows * 32)
            step_writes.append(_iv_dt)
            step_reads.append(_iv_dt)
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
        # Fused direct-sparse einsum + weighted K-fold consumer (zero SMEM).
        if node_w == 32 and s in weighted_fold_specs:
            _wf_sp_cur = weighted_fold_specs[s]
            _src_e_cur = _wf_sp_cur.src_einsum_step
            mm_wf_code = _try_emit_warp_2d_matmul(
                s=_src_e_cur,
                st_s=plan.steps[_src_e_cur],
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
                direct_sparse_a=direct_sparse_a_info.get(_src_e_cur),
                static_offsets=static_offsets,
                uniform_constants=uniform_constants,
                nl_reg_promoted=nl_reg_promoted,
                nl_reg_var_names=nl_reg_var_names,
                nl_scatter_store_fn=(
                    _emit_nl_scatter_epilogue if reg_scatters else None
                ),
                nl_virtual_row_loads=nl_virtual_row_loads or None,
                nl_weighted_fold=_wf_sp_cur,
            )
            if mm_wf_code is not None:
                body_lines.append(mm_wf_code)
                continue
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
                        _cuda_sym_coord("out_j", out_shape_r, ax, sym_ids, use_i32=True)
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
                    loop_body = "\n      ".join([*sub_pre, f"red_acc += {contrib};"])
                    if (
                        node_w == 32
                        and red_end >= 64
                        and (red_end % 32) == 0
                        and "reg_s" in loop_body
                    ):
                        # Replace `reg_sN[(((red_r))) >> 5u]` with compile-time
                        # constant `reg_sN[_rr]` and use unsigned `red_r` so
                        # nvcc keeps promoted register arrays in registers (STACK: 0).
                        _rr_body = re.sub(
                            r"(reg_s\d+)\[\(\(\(red_r\)\)\)\s*>>\s*5u\]",
                            r"\1[_rr]",
                            loop_body,
                        )
                        _rr_body = re.sub(
                            r"(reg_s\d+)\[\(\(red_r\)\)\s*>>\s*5u\]",
                            r"\1[_rr]",
                            _rr_body,
                        )
                        _rr_body = re.sub(
                            r"(reg_s\d+)\[\(red_r\)\s*>>\s*5u\]",
                            r"\1[_rr]",
                            _rr_body,
                        )
                        _red_for = (
                            f"#pragma unroll\n"
                            f"    for (unsigned int _rr = 0u; _rr < {red_end // 32}u; ++_rr) {{\n"
                            f"      const unsigned int red_r = (_rr << 5u) + static_cast<unsigned int>(l_lane);\n"
                            f"      {_rr_body}\n"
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
                        _st_off_r = _hbm_node_offset_expr(
                            "node_i", "l_lane", sym_shapes[s], reg_sym, sym_ids
                        )
                        if not (s == fp16_step and fp16_skip_f32):
                            if s in fp16_dyn_steps:
                                stores_r.append(
                                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[{_st_off_r}] = {lowp_f_to_1}(val_s);"
                                )
                            else:
                                stores_r.append(
                                    f"reinterpret_cast<float*>(dyn_arena + {off_e})[{_st_off_r}] = val_s;"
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
                    loop_body = "\n      ".join([*sub_pre, f"red_acc += {contrib};"])
                    red_loop = (
                        f"#pragma unroll\n"
                        f"    for (int red_r = k_part; red_r < {red_end}; red_r += {n_parts}) {{\n"
                        f"      {loop_body}\n"
                        f"    }}"
                    )
                    if inner < out_pow2:
                        red_loop = f"    if (out_j < {inner}u) {{\n{red_loop}\n    }}"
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

        # Warp-coalesced butterfly reduction for medium-output reductions
        # (`17 <= inner <= 64`) over a trailing 32-aligned reduction axis:
        # runs warp lanes contiguously along `red_r` (128B coalesced HBM loads)
        # instead of strided per-lane serial loops.
        if (
            node_w == 32
            and st_s.node.op == "reduce"
            and st_s.node.attrs.get("kind", "sum") == "sum"
            and st_s.node.spec.dtype == "float32"
            and _accumulation_dtype(plan, s) == "float32"
            and 17 <= inner <= 64
        ):
            child_c = st_s.inputs[0]
            src_sc = sym_shapes[child_c]
            _, eff_src_c = _local_eff_shape(src_sc, reg_sym)
            red_axes_c = tuple(int(a) for a in st_s.node.attrs["axes"])
            red_set_c = set(red_axes_c)
            red_shape_c = tuple(eff_src_c[ax] for ax in red_axes_c)
            out_shape_c = tuple(
                eff_src_c[ax] for ax in range(len(eff_src_c)) if ax not in red_set_c
            )
            red_dim_c = _sym_product(red_shape_c)
            if (
                red_dim_c.is_static
                and int(red_dim_c.factor) >= 32
                and (int(red_dim_c.factor) % 32) == 0
                and int(red_dim_c.factor) <= 128
                and (len(eff_src_c) - 1) in red_set_c
                and all(d.is_static for d in out_shape_c)
                and int(_sym_product(out_shape_c).factor) == inner
            ):
                red_end_c = int(red_dim_c.factor)

                def _eval_c32(j_expr: str, r_expr: str) -> tuple[list[str], str]:
                    rc_l = [
                        _cuda_sym_coord(r_expr, red_shape_c, ax, sym_ids, use_i32=True)
                        for ax in range(len(red_shape_c))
                    ]
                    oc_l = [
                        _cuda_sym_coord(j_expr, out_shape_c, ax, sym_ids, use_i32=True)
                        for ax in range(len(out_shape_c))
                    ]
                    sc_l: list[str] = []
                    rp_c = 0
                    op_c = 0
                    for ax in range(len(eff_src_c)):
                        if ax in red_set_c:
                            sc_l.append(rc_l[rp_c])
                            rp_c += 1
                        else:
                            sc_l.append(oc_l[op_c])
                            op_c += 1
                    pre_c: list[str] = []
                    val_c = _emit_device_read_expr(
                        child_c,
                        _cuda_sym_flat(sc_l, eff_src_c, sym_ids, use_i32=True),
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
                        preamble=pre_c,
                    )
                    return pre_c, val_c

                def _stores_c32(out_j_e: str, _val_e: str) -> list[str]:
                    st_l: list[str] = []
                    if s in eff_smem_offsets and s not in staged_einsum_inputs:
                        st_l.append(
                            f"sm_node[{eff_smem_offsets[s]}u + {out_j_e}] = val_s;"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl_c = dyn_slot_id[s]
                        off_c = (
                            f"__ldg(dyn_offs + {sl_c})"
                            if eff_use_offs_ptr
                            else f"dyn_off_{sl_c}"
                        )
                        _h_off_c = _hbm_node_offset_expr(
                            "node_i", out_j_e, sym_shapes[s], reg_sym, sym_ids
                        )
                        if not (s == fp16_step and fp16_skip_f32):
                            if s in fp16_dyn_steps:
                                st_l.append(
                                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_c})[{_h_off_c}] = {lowp_f_to_1}(val_s);"
                                )
                            else:
                                st_l.append(
                                    f"reinterpret_cast<float*>(dyn_arena + {off_c})[{_h_off_c}] = val_s;"
                                )
                        if s == fp16_step:
                            st_l.append(
                                f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + {out_j_e}] = {lowp_f_to_1}(val_s);"
                            )
                    return st_l

                body_lines.append(
                    emit_warp_coalesced_inner32_reduce(
                        inner=inner,
                        red_end=red_end_c,
                        eval_contrib_fn=_eval_c32,
                        stores_fn=_stores_c32,
                    )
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
                    w_out_lbls = tuple(lbl for lbl in out_lbls_sp if lbl in set(w_lbls))
                    w_out_shape = tuple(int(dom_sp[lbl].factor) for lbl in w_out_lbls)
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
                        stores_sp.append(f"sm_node[{eff_smem_offsets[s]} + j] = val_s;")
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
                nl_virtual_row_loads=nl_virtual_row_loads or None,
                nl_scatter_batch_ctx=(
                    (
                        nl_scatter_epilogue[s],
                        _sc_map_idx,
                        _sc_dead_tile[s][0] if s in _sc_dead_tile else None,
                        _sc_dead_tile[s][1]
                        if s in _sc_dead_tile
                        else max(1, _sc_sm_red_rows),
                        (_s_idx == len(active_eval_steps) - 1),
                        _sc_blk_red_maps,
                    )
                    if (
                        rc_spec is None
                        and s in _sc_direct_sparse_steps
                        and s in nl_scatter_epilogue
                    )
                    else None
                ),
            )
            if mm_code is not None:
                body_lines.append(mm_code)
                continue

        if (
            node_w == 32
            and st_s.node.op == "sampled_contract"
            and st_s.node.spec.dtype == "float32"
            and _accumulation_dtype(plan, s) == "float32"
        ):
            sc_code = _try_emit_warp_sampled_contract(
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
                nl_reg_promoted=nl_reg_promoted,
                nl_reg_var_names=nl_reg_var_names,
                nl_virtual_row_loads=nl_virtual_row_loads or None,
                smem_stage_off=_sc_stage_off_s,
            )
            if sc_code is not None:
                body_lines.append(sc_code)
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
                        hoist_oc_e.append(f"      const unsigned int {oc_v} = {ce_i};")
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
                    stores_e.append(f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;")
                if s in reg.external_outputs and s in dyn_slot_id:
                    sl_e = dyn_slot_id[s]
                    off_ee = (
                        f"__ldg(dyn_offs + {sl_e})"
                        if eff_use_offs_ptr
                        else f"dyn_off_{sl_e}"
                    )
                    _st_off_e = _hbm_node_offset_expr(
                        "node_i", "l_lane", sym_shapes[s], reg_sym, sym_ids
                    )
                    if not (s == fp16_step and fp16_skip_f32):
                        if s in fp16_dyn_steps:
                            stores_e.append(
                                f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_ee})[{_st_off_e}] = {lowp_f_to_1}(val_s);"
                            )
                        else:
                            stores_e.append(
                                f"reinterpret_cast<float*>(dyn_arena + {off_ee})[{_st_off_e}] = val_s;"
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
                loop_inner_e = "\n        ".join([*sub_pre_e, f"ein_acc += {prod_e};"])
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
                    stores_e.append(f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;")
                if s in reg.external_outputs and s in dyn_slot_id:
                    sl_e = dyn_slot_id[s]
                    off_ee = (
                        f"__ldg(dyn_offs + {sl_e})"
                        if eff_use_offs_ptr
                        else f"dyn_off_{sl_e}"
                    )
                    _st_off_e = _hbm_node_offset_expr(
                        "node_i", "l_lane", sym_shapes[s], reg_sym, sym_ids
                    )
                    if not (s == fp16_step and fp16_skip_f32):
                        if s in fp16_dyn_steps:
                            stores_e.append(
                                f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_ee})[{_st_off_e}] = {lowp_f_to_1}(val_s);"
                            )
                        else:
                            stores_e.append(
                                f"reinterpret_cast<float*>(dyn_arena + {off_ee})[{_st_off_e}] = val_s;"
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
                loop_inner_e = "\n        ".join([*sub_pre_e, f"ein_acc += {prod_e};"])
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
            off_e = f"__ldg(dyn_offs + {sl})" if eff_use_offs_ptr else f"dyn_off_{sl}"
            _st_off_nl = _hbm_node_offset_expr(
                "node_i", "j", sym_shapes[s], reg_sym, sym_ids
            )
            if s_is_b_nl:
                stores.append(
                    f"reinterpret_cast<uint8_t*>(dyn_arena + {off_e})[{_st_off_nl}] = static_cast<uint8_t>(val_s ? 1 : 0);"
                )
            else:
                if not (s == fp16_step and fp16_skip_f32):
                    if s in fp16_dyn_steps:
                        stores.append(
                            f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[{_st_off_nl}] = {lowp_f_to_1}(val_s);"
                        )
                    else:
                        stores.append(
                            f"reinterpret_cast<float*>(dyn_arena + {off_e})[{_st_off_nl}] = val_s;"
                        )
                if s == fp16_step:
                    stores.append(
                        f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                    )
        v_cty_nl = "bool" if s_is_b_nl else "float"
        inner_block = "\n    ".join([*pre, f"const {v_cty_nl} val_s = {val};", *stores])
        sync_tail = "\n  __syncwarp(node_mask);" if need_sync else ""
        if s in nl_reg_promoted and nl_reg_promoted[s] == 1:
            body_lines.append(
                f"  {{\n"
                f"    const unsigned int j = 0u;\n"
                f"    {inner_block}\n"
                f"  }}{sync_tail}"
            )
        elif inner <= 8:
            _ib_s8 = _simplify_reg_array_subscripts(
                inner_block, row_var=None, lane_var="j", shift=5
            )
            body_lines.append(
                f"  if (l_lane < {inner}) {{\n"
                f"    const unsigned int j = static_cast<unsigned int>(l_lane);\n"
                f"    {_ib_s8}\n"
                f"  }}{sync_tail}"
            )
        elif (
            node_w == 32 and inner == 32 and bool(re.search(r"reg_s\d+\[", inner_block))
        ):
            _ib_s32 = _simplify_reg_array_subscripts(
                inner_block, row_var=None, lane_var="j", shift=5
            )
            body_lines.append(
                f"  {{\n"
                f"    const unsigned int j = static_cast<unsigned int>(l_lane);\n"
                f"    {_ib_s32}\n"
                f"  }}{sync_tail}"
            )
        elif (
            node_w == 32
            and inner > 32
            and (
                (s in nl_reg_promoted and nl_reg_promoted[s] >= 64)
                or bool(re.search(r"reg_s\d+\[", inner_block))
                or bool(re.search(r"sc_acc_\d+\[", inner_block))
            )
        ):
            # Unroll lane-aligned multi-row register-array loops and algebraically
            # simplify `(((_r << 5) + l_lane) % M) >> 5` -> `(_r % (M >> 5))` so
            # every unrolled register-array subscript constant-folds with 0 B spill.
            _trips = (inner + 31) // 32
            _ib_unroll = _simplify_reg_array_subscripts(
                inner_block, row_var="_r", lane_var="j", shift=5
            )
            if _trips <= 64 or s in nl_reg_promoted:
                _unroll_dir = "#pragma unroll"
            else:
                _ref_periods = [
                    nl_reg_promoted[int(m_id)] // 32
                    for m_id in re.findall(r"reg_s(\d+)\[", _ib_unroll)
                    if int(m_id) in nl_reg_promoted and nl_reg_promoted[int(m_id)] >= 64
                ]
                _unroll_p = math.lcm(*_ref_periods) if _ref_periods else 8
                if 1 < _unroll_p <= 16 and (_trips % _unroll_p) == 0:
                    _unroll_dir = f"#pragma unroll {_unroll_p}"
                else:
                    _unroll_dir = "#pragma unroll"
            if (inner % 32) == 0:
                body_lines.append(
                    f"{_unroll_dir}\n"
                    f"  for (unsigned int _r = 0u; _r < {_trips}u; ++_r) {{\n"
                    f"    const unsigned int j = (_r << 5u) + static_cast<unsigned int>(l_lane);\n"
                    f"    {_ib_unroll}\n"
                    f"  }}{sync_tail}"
                )
            else:
                body_lines.append(
                    f"{_unroll_dir}\n"
                    f"  for (unsigned int _r = 0u; _r < {_trips}u; ++_r) {{\n"
                    f"    const unsigned int j = (_r << 5u) + static_cast<unsigned int>(l_lane);\n"
                    f"    if (j < {inner}u) {{\n"
                    f"      {_ib_unroll}\n"
                    f"    }}\n"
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
    rs.body_lines = body_lines
    rs.simt_smem_f_pad = simt_smem_f_pad
