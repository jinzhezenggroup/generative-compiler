"""NodeLocal occupancy-preserving SMEM/register operand staging and virtual row loaders."""

from __future__ import annotations

import typing

from .....ir.dynamic_symbolic import _sym_product
from ...cuda_resident_dynamic_plan import (
    _leading_sym_axis,
)
from ..nodelocal_opt import (
    make_broadcast_scale_row_loader,
    make_gather_add_row_loader,
)

if typing.TYPE_CHECKING:
    from .state import NodeLocalRegionState


def stage_smem_and_reg_operands(rs: NodeLocalRegionState) -> None:
    """NodeLocal occupancy-preserving SMEM/register operand staging and virtual row loaders."""
    ctx = rs.ctx
    reg = rs.reg
    demand_sparsity_masks = ctx.demand_sparsity_masks
    direct_sparse_a_info = ctx.direct_sparse_a_info
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    inline_mma_budget = ctx.inline_mma_budget
    inline_simt_budget = ctx.inline_simt_budget
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_ty = ctx.lowp_ty
    plan = ctx.plan
    static_offsets = ctx.static_offsets
    support_step_dep_overrides = ctx.support_step_dep_overrides
    sym_shapes = ctx.sym_shapes
    uniform_constants = ctx.uniform_constants
    _epilogue_pinned_steps = rs._epilogue_pinned_steps
    _is_lane_aligned_mm_consumer = rs._is_lane_aligned_mm_consumer
    _live_mr_iv = rs._live_mr_iv
    _live_reg_iv = rs._live_reg_iv
    _nl_gather_srcs = rs._nl_gather_srcs
    _peak_with = rs._peak_with
    _pos_act = rs._pos_act
    _pos_of_reg = rs._pos_of_reg
    active_eval_steps = rs.active_eval_steps
    eff_smem_offsets = rs.eff_smem_offsets
    eff_use_offs_ptr = rs.eff_use_offs_ptr
    ext_direct_or_virt_consumers = rs.ext_direct_or_virt_consumers
    ext_in_steps = rs.ext_in_steps
    has_inline_gemm = rs.has_inline_gemm
    has_inline_mma = rs.has_inline_mma
    has_inline_simt = rs.has_inline_simt
    max_static_smem = rs.max_static_smem
    multi_row_reg_budget = rs.multi_row_reg_budget
    nl_local_vars = rs.nl_local_vars
    nl_occ_budget = rs.nl_occ_budget
    nl_reg_decls = rs.nl_reg_decls
    nl_reg_promoted = rs.nl_reg_promoted
    nl_reg_var_names = rs.nl_reg_var_names
    nl_virtual_row_loads = rs.nl_virtual_row_loads
    prefer_w32 = rs.prefer_w32
    reg_budget_floats = rs.reg_budget_floats
    reg_mma_specs = rs.reg_mma_specs
    reg_simt_specs = rs.reg_simt_specs
    reg_sym = rs.reg_sym
    smem_f = rs.smem_f
    staged_einsum_inputs = rs.staged_einsum_inputs
    staged_reg_inputs = rs.staged_reg_inputs
    step_direct_or_virt_consumers = rs.step_direct_or_virt_consumers
    virtual_bs_aliases = rs.virtual_bs_aliases
    virtual_bs_specs = rs.virtual_bs_specs
    virtual_ga_aliases = rs.virtual_ga_aliases
    virtual_ga_specs = rs.virtual_ga_specs
    weighted_fold_specs = rs.weighted_fold_specs
    zero_ins = rs.zero_ins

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
    elif has_inline_simt:
        est_nodes_per_blk = inline_simt_budget.bm
        _max_r_st = max(sp.r_sub for sp in reg_simt_specs)
        _max_n_st = max(sp.n_dim for sp in reg_simt_specs)
        _needs_a_st = any(
            eff_smem_offsets.get(sp.a_base_step) is None for sp in reg_simt_specs
        )
        stage_smem_limit = (
            inline_simt_budget.cta_smem_bytes
            - inline_simt_budget.simt_scratch_bytes(
                _max_r_st, _max_n_st, needs_a_smem=_needs_a_st
            )
            - 256
        )
    elif prefer_w32:
        est_nodes_per_blk, _ = nl_occ_budget.best_w32_nodes_per_blk(smem_f)
        stage_smem_limit = nl_occ_budget.occupancy_preserving_stage_limit(
            smem_f, est_nodes_per_blk, node_w=32
        )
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
            for _ch_e in support_step_dep_overrides.get(_s_e, plan.steps[_s_e].inputs):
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
                and 4 <= int(_sh_ch[1].factor) <= 48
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
                and 4 <= int(_sh_only[1].factor) <= 48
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
                    and (_other_e in eff_smem_offsets or _other_e in nl_reg_promoted)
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
                        if max(_cols_per_row, default=0) <= 16:
                            _single_pass_b_only.add(_ch_e)
            elif (
                _nd_only.op == "sampled_contract"
                and len(plan.steps[_s_only].inputs) == 2
                and _nd_only.spec.dtype == "float32"
                and len(_sh_only) == 2
                and len(_sh_ch) == 3
                and _sh_only[0].sym == reg_sym
                and _sh_only[0].factor == 1
                and _sh_only[1].is_static
                and _sh_ch[0].sym == reg_sym
                and _sh_ch[0].factor == 1
                and _sh_ch[1].is_static
                and _sh_ch[2].is_static
                and 4 <= int(_sh_ch[1].factor) <= 32
                and 16 <= int(_sh_ch[2].factor) <= 32
            ):
                _in_idx = plan.steps[_s_only].inputs.index(_ch_e)
                _other_e = plan.steps[_s_only].inputs[1 - _in_idx]
                if _other_e in eff_smem_offsets or _other_e in nl_reg_promoted:
                    _sc_r = tuple(int(r) for r in _nd_only.attrs["row_indices"])
                    _sc_c = tuple(int(c) for c in _nd_only.attrs["col_indices"])
                    _swapped = len(set(_sc_c)) > len(set(_sc_r))
                    _b_idx = 0 if _swapped else 1
                    if _in_idx == _b_idx:
                        _single_pass_b_only.add(_ch_e)
    for s_st in active_eval_steps:
        nd_st = plan.steps[s_st].node
        if (
            nd_st.op not in ("einsum", "sampled_contract")
            or nd_st.spec.dtype != "float32"
        ):
            continue
        out_inner_st = int(_sym_product(sym_shapes[s_st]).factor)
        if nd_st.op == "sampled_contract":
            _k_sc_st = sym_shapes[plan.steps[s_st].inputs[0]][-1]
            red_prod_st = int(_k_sc_st.factor) if _k_sc_st.is_static else 1
        else:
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
            # For direct-sparse einsum steps, check actual sparse affine
            # reference count rather than dense `out_inner * red_prod`:
            # staging a 130-float backing table when only 21–48 elements are
            # read once each wastes HBM bandwidth and SMEM occupancy vs __ldg.
            if s_st in direct_sparse_a_info:
                _ds_i_st, _ds_tr_st, _ds_sup_st, _ds_srcs_st = direct_sparse_a_info[
                    s_st
                ]
                if ch_st in _ds_srcs_st:
                    _sh_o_st = sym_shapes[s_st]
                    _b_i_st = plan.steps[s_st].inputs[1 - _ds_i_st]
                    _sh_b_st = sym_shapes[_b_i_st]
                    if (
                        len(_sh_o_st) == 3
                        and len(_sh_b_st) == 3
                        and _sh_o_st[1].is_static
                        and _sh_b_st[1].is_static
                    ):
                        _g2_st = _ds_sup_st.grid_2d(
                            int(_sh_o_st[1].factor),
                            int(_sh_b_st[1].factor),
                            transpose=_ds_tr_st,
                        )
                        _actual_refs = sum(
                            1
                            for _row_g in _g2_st
                            for _ent_g in _row_g
                            if _ent_g is not None and not _ent_g.is_zero
                            for _sid_g, _, _ in _ent_g.terms
                            if _sid_g == ch_st
                        )
                        if _actual_refs <= ch_w:
                            continue
            # Promote lane-aligned (M, 32) external contraction inputs directly
            # into per-lane register arrays instead of SMEM + __syncwarp().
            if (
                not has_inline_gemm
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
                                and int(_sym_product(sym_shapes[u_c]).factor) == ch_w
                            )
                            or l32_ok
                            or _is_lane_aligned_mm_consumer(u_c, ch_st, _need_ext_rf)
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
            if (stage_cursor + aligned_w) * est_nodes_per_blk * 4 <= stage_smem_limit:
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
        if has_inline_gemm:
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
    for _ga_sp in virtual_ga_specs.values():
        for _t_tbl, _t_idx, _, _, _ in _ga_sp.terms:
            _nl_gather_srcs.add(_t_tbl)
            _nl_ext_use_cnt[_t_idx] = _nl_ext_use_cnt.get(_t_idx, 0) + 2
            _nl_ext_in_wide.add(_t_idx)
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

    # Build virtual row loaders for zero-SMEM broadcast-scale and rematerialized
    # gather-add operands (must run after scalar index hoisting so `nl_local_vars`
    # provides hoisted index registers cleanly).
    nl_virtual_row_loads: dict[int, typing.Callable[[str, str], str]] = {}
    for _s_bs, _bs_sp in virtual_bs_specs.items():
        _w_off_bs = static_offsets[_bs_sp.w_static_step]
        _n_w_rows = 1 if _bs_sp.w_single_row else _bs_sp.k_rep
        for _kw_i in range(_n_w_rows):
            nl_reg_decls.append(
                f"  const float {_bs_sp.var_prefix}_{_kw_i} = "
                f"__ldg(reinterpret_cast<const float*>(static_arena + {_w_off_bs}ULL) "
                f"+ {_kw_i * 32}u + static_cast<unsigned int>(l_lane));"
            )
        if _n_w_rows > 2:
            _arr_init = ", ".join(
                f"{_bs_sp.var_prefix}_{_kw_i}" for _kw_i in range(_n_w_rows)
            )
            nl_reg_decls.append(
                f"  const float {_bs_sp.var_prefix}_arr[{_n_w_rows}] = {{{_arr_init}}};"
            )
        _y_sm_bs = eff_smem_offsets.get(_bs_sp.src_y_step)
        _y_rv_bs = (
            nl_reg_var_names.get(_bs_sp.src_y_step, f"reg_s{_bs_sp.src_y_step}")
            if _bs_sp.src_y_step in nl_reg_promoted
            else None
        )
        _bs_ldr = make_broadcast_scale_row_loader(
            _bs_sp, y_smem_off=_y_sm_bs, y_reg_var=_y_rv_bs
        )
        assert _bs_ldr is not None
        nl_virtual_row_loads[_s_bs] = _bs_ldr
        for _al_id, _root_bs in virtual_bs_aliases.items():
            if _root_bs == _s_bs:
                nl_virtual_row_loads[_al_id] = _bs_ldr
    for _s_ga, _ga_sp in virtual_ga_specs.items():
        _ga_ldr = make_gather_add_row_loader(
            _ga_sp,
            plan=plan,
            dyn_slot_id=dyn_slot_id,
            fp16_dyn_steps=fp16_dyn_steps,
            eff_use_offs_ptr=eff_use_offs_ptr,
            lowp_ty=lowp_ty,
            lowp_1_to_f=lowp_1_to_f,
            nl_local_vars=nl_local_vars,
        )
        nl_virtual_row_loads[_s_ga] = _ga_ldr
        for _al_id, _root_ga in virtual_ga_aliases.items():
            if _root_ga == _s_ga:
                nl_virtual_row_loads[_al_id] = _ga_ldr
    for _wf_sp in weighted_fold_specs.values():
        _w_off_wf = static_offsets[_wf_sp.w_static_step]
        _n_wf_rows = 1 if _wf_sp.w_single_row else _wf_sp.k_fold
        for _kw_i in range(_n_wf_rows):
            nl_reg_decls.append(
                f"  const float {_wf_sp.var_prefix}_{_kw_i} = "
                f"__ldg(reinterpret_cast<const float*>(static_arena + {_w_off_wf}ULL) "
                f"+ {_kw_i * 32}u + static_cast<unsigned int>(l_lane));"
            )

    # Precompute exact SMEM liveness intervals across `active_eval_steps` so
    # dead `sm_all` holes can be reused (0 extra SMEM!) for coalesced
    # `sampled_contract` staging and batched multi-row CTA scatter reductions.
    _pos_act = {s_k: idx_k for idx_k, s_k in enumerate(active_eval_steps)}
    _sm_live_spans: list[tuple[int, int, int, int]] = []  # (p0, p1, sm0, sm1)
    for _ch_st, _st_off in staged_einsum_inputs.items():
        _st_w = (int(_sym_product(sym_shapes[_ch_st]).factor) + 3) & ~3
        _sm_live_spans.append(
            (0, max(0, len(active_eval_steps) - 1), _st_off, _st_off + _st_w)
        )
    if not has_inline_gemm:
        _last_u_map: dict[int, int] = {}
        for _s_m in active_eval_steps:
            if _s_m in eff_smem_offsets and _s_m not in staged_einsum_inputs:
                _lu = _pos_act[_s_m]
                for _uc_m, _, _ in step_direct_or_virt_consumers.get(_s_m, []):
                    if _uc_m in _pos_act:
                        _lu = max(_lu, _pos_act[_uc_m])
                if _s_m in _epilogue_pinned_steps:
                    _lu = len(active_eval_steps) - 1
                _last_u_map[_s_m] = _lu
                _sm0 = eff_smem_offsets[_s_m]
                _sm_w = (int(_sym_product(sym_shapes[_s_m]).factor) + 3) & ~3
                _sm_live_spans.append((_pos_act[_s_m], _lu, _sm0, _sm0 + _sm_w))

    def _find_dead_smem_gap(step_pos: int, need_floats: int) -> tuple[int, int] | None:
        if smem_f < need_floats or has_inline_gemm:
            return None
        busy = sorted(
            (sm0, sm1) for p0, p1, sm0, sm1 in _sm_live_spans if p0 <= step_pos <= p1
        )
        cur = 0
        best_gap: tuple[int, int] | None = None
        for b0, b1 in busy:
            if b0 > cur and (b0 - cur) >= need_floats:
                cand = (cur, b0 - cur)
                if best_gap is None or cand[1] > best_gap[1]:
                    best_gap = cand
            cur = max(cur, b1)
        if smem_f > cur and (smem_f - cur) >= need_floats:
            cand = (cur, smem_f - cur)
            if best_gap is None or cand[1] > best_gap[1]:
                best_gap = cand
        return best_gap

    rs._find_dead_smem_gap = _find_dead_smem_gap
    rs._nl_gather_srcs = _nl_gather_srcs
    rs._pos_act = _pos_act
    rs.nl_virtual_row_loads = nl_virtual_row_loads
    rs.smem_f = smem_f
    rs.staged_einsum_inputs = staged_einsum_inputs
    rs.staged_reg_inputs = staged_reg_inputs
