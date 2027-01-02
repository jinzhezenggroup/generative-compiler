"""NodeLocal warp/block geometry, receiver-CSR matching, and scatter epilogue preparation."""

from __future__ import annotations

import typing

from .....ir.dynamic_symbolic import _sym_product
from ...cuda_resident_dynamic_plan import (
    _leading_sym_axis,
)
from ..nodelocal_receiver_csr import (
    emit_receiver_csr_scatter_stmt,
    match_receiver_csr_region,
)

if typing.TYPE_CHECKING:
    from .state import NodeLocalRegionState


def prepare_warp_geometry_and_scatters(rs: NodeLocalRegionState) -> None:
    """NodeLocal warp/block geometry, receiver-CSR matching, and scatter epilogue preparation."""
    ctx = rs.ctx
    reg = rs.reg
    auto_csr_dst_idx_slot = ctx.auto_csr_dst_idx_slot
    canonical_csr_map_slot = ctx.canonical_csr_map_slot
    direct_sparse_a_info = ctx.direct_sparse_a_info
    dyn_slot_id = ctx.dyn_slot_id
    dynk_prologue_detached_outputs = ctx.dynk_prologue_detached_outputs
    edge_sym = ctx.edge_sym
    fp16_dyn_steps = ctx.fp16_dyn_steps
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_ty = ctx.lowp_ty
    nl_receiver_csr_budget = ctx.nl_receiver_csr_budget
    nl_scatter_elided_outputs = ctx.nl_scatter_elided_outputs
    nl_scatter_epilogue = ctx.nl_scatter_epilogue
    plan = ctx.plan
    row_sym = ctx.row_sym
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    uniform_constants = ctx.uniform_constants
    uses_auto_csr = ctx.uses_auto_csr
    _LANE_REG_POINTWISE_OPS = rs._LANE_REG_POINTWISE_OPS
    _find_dead_smem_gap = rs._find_dead_smem_gap
    _match_vec_slice_src = rs._match_vec_slice_src
    _nl_gather_srcs = rs._nl_gather_srcs
    _pos_act = rs._pos_act
    _sc_blk_red_maps = rs._sc_blk_red_maps
    _sc_dead_tile = rs._sc_dead_tile
    _sc_direct_sparse_steps = rs._sc_direct_sparse_steps
    _sc_extra_smem_fixed = rs._sc_extra_smem_fixed
    _sc_extra_smem_per_node = rs._sc_extra_smem_per_node
    _sc_map_idx = rs._sc_map_idx
    _sc_sm_red_rows = rs._sc_sm_red_rows
    _sc_tail_stage_off = rs._sc_tail_stage_off
    _sc_unique_maps = rs._sc_unique_maps
    active_eval_steps = rs.active_eval_steps
    all_eval_set = rs.all_eval_set
    eff_smem_offsets = rs.eff_smem_offsets
    eff_use_offs_ptr = rs.eff_use_offs_ptr
    ext_in_steps = rs.ext_in_steps
    fp16_skip_f32 = rs.fp16_skip_f32
    fp16_step = rs.fp16_step
    has_inline_gemm = rs.has_inline_gemm
    live_reg_steps = rs.live_reg_steps
    max_static_smem = rs.max_static_smem
    nl_local_vars = rs.nl_local_vars
    nl_occ_budget = rs.nl_occ_budget
    nl_reg_decls = rs.nl_reg_decls
    nl_reg_promoted = rs.nl_reg_promoted
    nl_reg_var_names = rs.nl_reg_var_names
    node_w = rs.node_w
    nodes_per_blk = rs.nodes_per_blk
    prefer_w32 = rs.prefer_w32
    rc_spec = rs.rc_spec
    rc_used_direct_atomic = rs.rc_used_direct_atomic
    reg_scatters = rs.reg_scatters
    reg_sym = rs.reg_sym
    smem_f = rs.smem_f
    threads_per_blk = rs.threads_per_blk
    zero_ins = rs.zero_ins
    _sc_unique_maps: list[tuple[int, int]] = []
    _sc_map_idx: dict[tuple[int, int], int] = {}
    for _, _, _ms_u, _ds_u, _ in reg_scatters:
        _mk = (_ms_u, _ds_u)
        if _mk not in _sc_map_idx:
            _sc_map_idx[_mk] = len(_sc_unique_maps)
            _sc_unique_maps.append(_mk)
    _eff_csr_slot_nl = (
        auto_csr_dst_idx_slot
        if auto_csr_dst_idx_slot is not None
        else canonical_csr_map_slot
    )
    # Only allocate sm_sc_red / blk_single CTA block reductions for maps
    # eligible for sorted/CSR ordering (matching the canonical CSR map when
    # known, or the sole map in a single-map region). Unsorted secondary
    # maps (e.g. source indices) almost never satisfy blk_single, so
    # skipping sm_sc_red for them eliminates wasted shared memory, branch
    # divergence, and 2x __syncthreads() per row while preserving the 8x
    # L2 atomic reduction on the sorted primary map.
    _sc_blk_red_maps: set[int] = set()
    for _mi_br, (_ms_br, _ds_br) in enumerate(_sc_unique_maps):
        if _eff_csr_slot_nl is not None:
            if dyn_slot_id.get(_ms_br) == _eff_csr_slot_nl:
                _sc_blk_red_maps.add(_mi_br)
        elif len(_sc_unique_maps) == 1:
            _sc_blk_red_maps.add(_mi_br)

    # Identify direct-sparse scatter-epilogue steps that can reuse dead `sm_all`
    # gaps for batched multi-row CTA reduction (0 extra SMEM!).
    _sc_dead_tile: dict[int, tuple[int, int]] = {}
    _sc_direct_sparse_steps: set[int] = set()
    if _sc_blk_red_maps and prefer_w32 and not has_inline_gemm:
        for _s_sc in active_eval_steps:
            if (
                _s_sc in nl_scatter_epilogue
                and _s_sc in direct_sparse_a_info
                and (
                    _s_sc not in reg.external_outputs
                    or _s_sc in nl_scatter_elided_outputs
                )
                and not (_s_sc in eff_smem_offsets and _s_sc in reg.smem_offsets)
                and _s_sc not in nl_reg_promoted
            ):
                _sc_direct_sparse_steps.add(_s_sc)
                _g_sc = _find_dead_smem_gap(_pos_act[_s_sc], 64)
                if _g_sc is not None:
                    _sc_dead_tile[_s_sc] = (_g_sc[0], min(8, _g_sc[1] // 32))

    _sc_needs_dedicated_red = bool(_sc_blk_red_maps) and any(
        _s_u not in _sc_dead_tile for _s_u in nl_scatter_epilogue if _s_u in _pos_act
    )
    _sc_sm_red_rows = 1 if _sc_needs_dedicated_red else 0
    _sc_extra_smem_fixed = len(_sc_blk_red_maps) * 4 if _sc_blk_red_maps else 0
    _sc_extra_smem_per_node = (
        (_sc_sm_red_rows * 33 * 4 + len(_sc_blk_red_maps) * 8)
        if _sc_blk_red_maps
        else 0
    )

    if prefer_w32:
        node_w = 32
        nodes_per_blk, _ = nl_occ_budget.best_w32_nodes_per_blk(
            smem_f,
            extra_smem_per_node=_sc_extra_smem_per_node,
            extra_smem_fixed=_sc_extra_smem_fixed,
        )
        # If any wide external `sampled_contract` (`q_len > 64`) lacks a dead
        # SMEM hole, allocate a shared staging tail at `smem_f` when doing so
        # preserves the exact same CTA occupancy tier (turns scattered stride-24
        # HBM writes into 100% coalesced 32-lane stores at zero occupancy cost).
        _sc_tail_stage_off: int | None = None
        if not has_inline_gemm:
            _need_tail_q = 0
            for _s_idx_q, _s_q in enumerate(active_eval_steps):
                _st_q = plan.steps[_s_q]
                if (
                    _st_q.node.op == "sampled_contract"
                    and _st_q.node.spec.dtype == "float32"
                    and _s_q in reg.external_outputs
                    and _s_q not in eff_smem_offsets
                ):
                    _q_w = int(_sym_product(sym_shapes[_s_q]).factor)
                    if _q_w > 64 and _q_w <= 256:
                        _q_al = (_q_w + 3) & ~3
                        if _find_dead_smem_gap(_s_idx_q, _q_al) is None:
                            _need_tail_q = max(_need_tail_q, _q_al)
            if _need_tail_q > 0:
                _base_sm_tail = (smem_f + 3) & ~3
                _w_before_q = nl_occ_budget.warps_per_sm(
                    smem_f,
                    nodes_per_blk,
                    node_w=32,
                    extra_smem_per_node=_sc_extra_smem_per_node,
                    extra_smem_fixed=_sc_extra_smem_fixed,
                )
                _w_after_q = nl_occ_budget.warps_per_sm(
                    _base_sm_tail + _need_tail_q,
                    nodes_per_blk,
                    node_w=32,
                    extra_smem_per_node=_sc_extra_smem_per_node,
                    extra_smem_fixed=_sc_extra_smem_fixed,
                )
                if _w_after_q >= _w_before_q and _w_after_q > 0:
                    _sc_tail_stage_off = _base_sm_tail
                    smem_f = _base_sm_tail + _need_tail_q
        # If any direct-sparse scatter step needs dedicated `sm_sc_red`, upgrade
        # to 8-row (or 4-row) batched `sm_sc_red[kNodesPerBlk][R][33]` when it
        # preserves the exact same CTA occupancy tier!
        if _sc_needs_dedicated_red and any(
            _s_d not in _sc_dead_tile for _s_d in _sc_direct_sparse_steps
        ):
            _w1 = nl_occ_budget.warps_per_sm(
                smem_f,
                nodes_per_blk,
                node_w=32,
                extra_smem_per_node=_sc_extra_smem_per_node,
                extra_smem_fixed=_sc_extra_smem_fixed,
            )
            for _cand_rows in (8, 4):
                if _cand_rows > nodes_per_blk:
                    continue
                _extra_cr = _cand_rows * 33 * 4 + len(_sc_unique_maps) * 8
                _w_cr = nl_occ_budget.warps_per_sm(
                    smem_f,
                    nodes_per_blk,
                    node_w=32,
                    extra_smem_per_node=_extra_cr,
                    extra_smem_fixed=_sc_extra_smem_fixed,
                )
                if _w_cr >= _w1 and _w_cr > 0:
                    _sc_sm_red_rows = _cand_rows
                    _sc_extra_smem_per_node = _extra_cr
                    break
    else:
        _sc_tail_stage_off = None
    if not prefer_w32:
        if smem_f * 16 * 4 <= min(32768, max_static_smem):
            node_w = 8
            nodes_per_blk = 16
        elif smem_f * 8 * 4 <= min(32768, max_static_smem):
            node_w = 16
            nodes_per_blk = 8
        else:
            node_w = 32
            nodes_per_blk = 4
    threads_per_blk = nodes_per_blk * node_w
    has_non_scatter_edge_outputs = (fp16_step >= 0) or any(
        s in reg.external_outputs
        and s not in nl_scatter_elided_outputs
        and s in dyn_slot_id
        and s not in dynk_prologue_detached_outputs
        and not (s == fp16_step and fp16_skip_f32)
        for s in live_reg_steps
    )
    _rc_seen_rv: set[str] = set()
    _rc_existing_reg_floats = 0
    for _s_rp, _w_rp in nl_reg_promoted.items():
        _rv_rp = nl_reg_var_names.get(_s_rp, f"reg_s{_s_rp}")
        if _rv_rp not in _rc_seen_rv:
            _rc_seen_rv.add(_rv_rp)
            _rc_existing_reg_floats += 1 if _w_rp <= 32 else (_w_rp // 32)
    rc_spec = match_receiver_csr_region(
        plan=plan,
        sym_shapes=sym_shapes,
        sym_order=sym_order,
        reg_sym=reg_sym,
        reg_scatters=reg_scatters,
        active_eval_steps=active_eval_steps,
        all_eval_set=all_eval_set,
        smem_inlines=reg.smem_inlines,
        smem_aliases=reg.smem_aliases,
        dyn_slot_id=dyn_slot_id,
        fp16_dyn_steps=fp16_dyn_steps,
        zero_ins=zero_ins,
        node_w=node_w,
        smem_f=smem_f,
        has_inline_mma=has_inline_gemm,
        has_non_scatter_edge_outputs=has_non_scatter_edge_outputs,
        auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
        preferred_csr_map_slot=canonical_csr_map_slot,
        existing_reg_floats=_rc_existing_reg_floats,
        budget=nl_receiver_csr_budget,
        row_sym=row_sym or "N",
        edge_sym=edge_sym or "E",
    )
    rc_used_direct_atomic = [False]
    if rc_spec is not None:
        if rc_spec.enables_new_auto_csr:
            uses_auto_csr = True
            auto_csr_dst_idx_slot = rc_spec.primary_map_slot
        # Reuse `cur_d` directly in registers instead of reloading primary map.
        _pm_cty = (
            "std::int64_t" if rc_spec.primary_map_dtype == "int64" else "std::int32_t"
        )
        _pm_vn = nl_local_vars.get(rc_spec.primary_map_step)
        if _pm_vn is not None:
            nl_reg_decls = [
                (
                    f"  const {_pm_cty} {_pm_vn} = static_cast<{_pm_cty}>(cur_d);"
                    if f"const {_pm_cty} {_pm_vn} =" in _d_ln
                    else _d_ln
                )
                for _d_ln in nl_reg_decls
            ]
        else:
            nl_local_vars[rc_spec.primary_map_step] = (
                "cur_d"
                if rc_spec.primary_map_dtype == "int64"
                else "static_cast<std::int32_t>(cur_d)"
            )
        for _hg in rc_spec.hoisted_gathers:
            nl_local_vars[_hg.sel_step] = _hg.var_name
    # Hoist repeated lane-aligned external vector inputs (1 < W <= 32, both FP32
    # and BF16/FP16, plus contiguous virtual slices) into per-lane registers when
    # node_w == 32 (both <32, 1> and <32, nodes_per_blk> launch with kNodeW=32,
    # so j == l_lane identically), eliminating 3x-7x redundant global __ldg loads.
    if node_w == 32 and not has_inline_gemm:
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
            _u_pres_v = plan.steps[_u_v].node.op in _LANE_VEC_PRES and 1 < _u_w <= 32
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
                _ld_vh = f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {_off_vh}) + {_idx_vh}))"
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
            if rc_spec is not None:
                out_sc.append(
                    emit_receiver_csr_scatter_stmt(
                        rc_spec,
                        sc_step=sc_step_u,
                        map_step=map_u,
                        dst_sid=dst_sid_u,
                        w_sc=w_sc_u,
                        elem_off_expr=elem_off_expr,
                        can_blk_red=can_blk_red,
                        dyn_slot_id=dyn_slot_id,
                        eff_use_offs_ptr=eff_use_offs_ptr,
                        map_dtype=plan.steps[map_u].node.spec.dtype,
                        used_direct_atomic_flag=rc_used_direct_atomic,
                    )
                )
                continue
            mi_u = _sc_map_idx[(map_u, dst_sid_u)]
            dst_sl_u = dyn_slot_id[sc_step_u]
            dst_off_u = (
                f"__ldg(dyn_offs + {dst_sl_u})"
                if eff_use_offs_ptr
                else f"dyn_off_{dst_sl_u}"
            )
            if can_blk_red and mi_u in _sc_blk_red_maps:
                _sm_sc_w = (
                    "sm_sc_red[node_in_blk][0][l_lane]"
                    if _sc_sm_red_rows > 1
                    else "sm_sc_red[node_in_blk][l_lane]"
                )
                _sm_sc_r = (
                    "sm_sc_red[_k][0][l_lane]"
                    if _sc_sm_red_rows > 1
                    else "sm_sc_red[_k][l_lane]"
                )
                out_sc.append(
                    f"if constexpr (kNodesPerBlk > 1) {{ "
                    f"if (blk_single_{mi_u}) {{ "
                    f"{_sm_sc_w} = val_s; __syncthreads(); "
                    f"if (node_in_blk == 0) {{ float _sc_sum = 0.0f; "
                    f"for (int _k = 0; _k < kNodesPerBlk; ++_k) _sc_sum += {_sm_sc_r}; "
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

    rs._emit_nl_scatter_epilogue = _emit_nl_scatter_epilogue
    rs._sc_blk_red_maps = _sc_blk_red_maps
    rs._sc_dead_tile = _sc_dead_tile
    rs._sc_direct_sparse_steps = _sc_direct_sparse_steps
    rs._sc_extra_smem_fixed = _sc_extra_smem_fixed
    rs._sc_extra_smem_per_node = _sc_extra_smem_per_node
    rs._sc_map_idx = _sc_map_idx
    rs._sc_sm_red_rows = _sc_sm_red_rows
    rs._sc_tail_stage_off = _sc_tail_stage_off
    rs._sc_unique_maps = _sc_unique_maps
    rs.nl_reg_decls = nl_reg_decls
    rs.node_w = node_w
    rs.nodes_per_blk = nodes_per_blk
    rs.rc_spec = rc_spec
    rs.rc_used_direct_atomic = rc_used_direct_atomic
    rs.smem_f = smem_f
    rs.threads_per_blk = threads_per_blk
    ctx.uses_auto_csr = uses_auto_csr
    ctx.auto_csr_dst_idx_slot = auto_csr_dst_idx_slot
