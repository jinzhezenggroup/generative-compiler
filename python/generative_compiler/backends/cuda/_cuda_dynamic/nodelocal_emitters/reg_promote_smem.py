"""NodeLocal step scheduling, lane-register promotion, virtual fusion, and SMEM repacking."""

from __future__ import annotations

import typing

from .....backends.cpu.cpu_resident_emit import _accumulation_dtype
from .....ir.dynamic_symbolic import _sym_product
from ...cuda_resident_dynamic_plan import (
    _leading_sym_axis,
    _local_eff_shape,
)
from ..nodelocal_opt import (
    BroadcastScaleVirtual,
    GatherAddVirtual,
    NodeLocalOccupancyBudget,
    WeightedFoldConsumer,
    _match_broadcast_scale_mapping,
    match_weighted_fold_consumer,
    match_wide_gather_add_step,
    schedule_nodelocal_steps,
)

if typing.TYPE_CHECKING:
    from .state import NodeLocalRegionState


def plan_reg_promotion_and_smem(rs: NodeLocalRegionState) -> None:
    """NodeLocal step scheduling, lane-register promotion, virtual fusion, and SMEM repacking."""
    ctx = rs.ctx
    reg = rs.reg
    direct_sparse_a_info = ctx.direct_sparse_a_info
    dyn_slot_id = ctx.dyn_slot_id
    fused_dot_epilogue = ctx.fused_dot_epilogue
    inline_mma_absorbed = ctx.inline_mma_absorbed
    inline_simt_absorbed = ctx.inline_simt_absorbed
    mutable_static_steps = ctx.mutable_static_steps
    nl_scatter_epilogue = ctx.nl_scatter_epilogue
    plan = ctx.plan
    static_offsets = ctx.static_offsets
    support_step_dep_overrides = ctx.support_step_dep_overrides
    sym_ids = ctx.sym_ids
    sym_shapes = ctx.sym_shapes
    _LANE_REG_POINTWISE_OPS = rs._LANE_REG_POINTWISE_OPS
    _al_target_map = rs._al_target_map
    _epilogue_pinned_steps = rs._epilogue_pinned_steps
    _is_lane_aligned_mm_consumer = rs._is_lane_aligned_mm_consumer
    _live_mr_iv = rs._live_mr_iv
    _live_reg_iv = rs._live_reg_iv
    _nl_alias_target = rs._nl_alias_target
    _peak_with = rs._peak_with
    _pos_of_reg = rs._pos_of_reg
    active_eval_steps = rs.active_eval_steps
    all_eval_steps = rs.all_eval_steps
    eff_smem_offsets = rs.eff_smem_offsets
    ext_direct_or_virt_consumers = rs.ext_direct_or_virt_consumers
    ext_in_steps = rs.ext_in_steps
    fused_fp16_info = rs.fused_fp16_info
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
    prefer_w32 = rs.prefer_w32
    reg_budget_floats = rs.reg_budget_floats
    reg_mma_specs = rs.reg_mma_specs
    reg_scatters = rs.reg_scatters
    reg_simt_specs = rs.reg_simt_specs
    reg_sym = rs.reg_sym
    smem_f = rs.smem_f
    smem_per_sm_nl = rs.smem_per_sm_nl
    step_direct_or_virt_consumers = rs.step_direct_or_virt_consumers
    virtual_bs_aliases = rs.virtual_bs_aliases
    virtual_bs_specs = rs.virtual_bs_specs
    virtual_ga_aliases = rs.virtual_ga_aliases
    virtual_ga_specs = rs.virtual_ga_specs
    weighted_fold_specs = rs.weighted_fold_specs

    # Derive per-block SMEM occupancy thresholds from the shared CudaTargetInfo.
    # Prefer full 32-thread warp-per-atom (kNodeW=32) when wide steps (>=16) dominate
    # the region's work, otherwise fall back to kNodeW=8 (16 rows/block) so narrow
    # steps do not waste 75%+ of warp lanes.
    smem_per_sm_nl = int(getattr(plan.target, "shared_memory_per_sm", 102400))
    max_static_smem = min(
        48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
    )
    nl_occ_budget = NodeLocalOccupancyBudget.from_target(plan.target)
    nl_target_ctas = min(
        5, max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))
    )
    # Keep per-block static SMEM within `shared_memory_per_sm // nl_target_ctas`
    # so multi-CTA residency is sustained across SM generations.
    target_smem_blk = min(smem_per_sm_nl // nl_target_ctas, max_static_smem)
    smem_f = max(4, reg.smem_floats)
    reg_mma_specs = [
        inline_mma_absorbed[s] for s in active_eval_steps if s in inline_mma_absorbed
    ]
    reg_simt_specs = [
        inline_simt_absorbed[s] for s in active_eval_steps if s in inline_simt_absorbed
    ]
    has_inline_mma = bool(reg_mma_specs)
    has_inline_simt = bool(reg_simt_specs)
    has_inline_gemm = has_inline_mma or has_inline_simt
    if not has_inline_gemm and len(active_eval_steps) >= 3:
        _sched_barriers = {
            s_b for s_b in active_eval_steps if s_b in nl_scatter_epilogue
        }
        active_eval_steps = schedule_nodelocal_steps(
            active_eval_steps,
            plan=plan,
            sym_shapes=sym_shapes,
            smem_offsets=reg.smem_offsets,
            smem_inlines=reg.smem_inlines,
            smem_aliases=reg.smem_aliases,
            alias_target_map=_al_target_map,
            step_dep_overrides=support_step_dep_overrides,
            barrier_steps=_sched_barriers,
        )
    step_ws = [int(_sym_product(sym_shapes[s]).factor) for s in active_eval_steps]
    max_inner = max(step_ws, default=0)
    has_warp_mm = any(
        (
            plan.steps[s].node.op == "einsum"
            and len(plan.steps[s].inputs) == 2
            and len(sym_shapes[s]) == 3
            and int(_sym_product(sym_shapes[s]).factor) >= 16
        )
        or (
            plan.steps[s].node.op == "sampled_contract"
            and len(plan.steps[s].inputs) == 2
            and len(sym_shapes[s]) == 2
        )
        for s in active_eval_steps
    )
    # Exact warp lane-cycle cost model: executing a width-w step on kNodeW
    # lanes occupies ceil(w / kNodeW) * kNodeW lane-cycles. Avoid forcing
    # narrow-dominated regions (e.g. 20+ width-1..4 ops and only 2-3 width-32
    # ops) to kNodeW=32 where 75-87% of warp lanes sit idle.
    cost_w8 = sum(((w + 7) // 8) * 8 for w in step_ws if w > 0)
    cost_w32 = sum(((w + 31) // 32) * 32 for w in step_ws if w > 0)
    # External wide-HBM coalescing guard: when a region streams wide (>= 64)
    # dynamic inputs or >= 4 distinct 32-wide dynamic HBM tensors on `reg_sym`,
    # kNodeW=8 amplifies every warp memory load into 4 uncoalesced cache lines
    # and doubles SMEM/CTA. Promoting to kNodeW=32 restores 128B coalescing.
    _ext_dyn_ws_on_sym = [
        int(_sym_product(sym_shapes[e_c]).factor)
        for e_c in ext_in_steps
        if not plan.steps[e_c].virtual
        and e_c in dyn_slot_id
        and _leading_sym_axis(sym_shapes[e_c], reg_sym) == 0
        and all(d.is_static for d in sym_shapes[e_c][1:])
    ]
    _max_ext_in_w = max(_ext_dyn_ws_on_sym, default=0)
    _n_w32_hbm = sum(
        1 for w_e in _ext_dyn_ws_on_sym if w_e >= 32 and (w_e % 32) == 0
    ) + sum(
        1
        for s_o in reg.external_outputs
        if s_o in dyn_slot_id
        and (w_o := int(_sym_product(sym_shapes[s_o]).factor)) >= 32
        and (w_o % 32) == 0
    )
    prefer_w32 = (
        has_inline_gemm
        or bool(reg_scatters)
        or has_warp_mm
        or max_inner >= 64
        or _max_ext_in_w >= 64
        or _n_w32_hbm >= 4
        or (max_inner >= 32 and cost_w32 * 2 <= cost_w8 * 3)
    )

    # Per-step lane-register promotion for kNodeW=32 regions (runs BEFORE
    # SMEM operand staging so freeing SMEM via register promotion creates
    # extra headroom for staging contraction operands without dropping
    # block occupancy).
    nl_reg_promoted: dict[int, int] = {}
    nl_reg_var_names: dict[int, str] = {}
    nl_local_vars: dict[int, str] = {}
    nl_reg_decls: list[str] = []
    virtual_bs_specs: dict[int, BroadcastScaleVirtual] = {}
    virtual_bs_aliases: dict[int, int] = {}
    virtual_ga_specs: dict[int, GatherAddVirtual] = {}
    virtual_ga_aliases: dict[int, int] = {}
    weighted_fold_specs: dict[int, WeightedFoldConsumer] = {}
    eff_smem_offsets: dict[int, int] = dict(reg.smem_offsets)
    for _s_al_init in all_eval_steps:
        if _s_al_init in reg.smem_aliases:
            _al_src_init = _nl_alias_target(_s_al_init)
            if _al_src_init is not None and _al_src_init in eff_smem_offsets:
                eff_smem_offsets[_s_al_init] = eff_smem_offsets[_al_src_init]
    smem_alias_targets_nl = {
        tgt for al in reg.smem_aliases if (tgt := _nl_alias_target(al)) is not None
    }
    _epilogue_pinned_steps: set[int] = set()
    if reg.region_id in fused_dot_epilogue:
        _epilogue_pinned_steps.add(fused_dot_epilogue[reg.region_id][0])
    if fused_fp16_info is not None:
        _epilogue_pinned_steps.add(fused_fp16_info[0])
    if not has_inline_gemm:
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
                in_sh[int(ax)].is_static and in_sh[int(ax)].factor == 1 for ax in axes_r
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
                    if (lo_v != 0 or hi_v != int(nd_in_sh[ax])) and (stride % 32) != 0:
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
                _next_chs = (
                    (_al_target_map[cur_u],)
                    if cur_u in _al_target_map
                    else support_step_dep_overrides.get(cur_u, plan.steps[cur_u].inputs)
                )
                for ch_u in _next_chs:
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
                        ch_pres = pres_ok and (
                            ch_u in _al_target_map or _is_identity_view_step(ch_u)
                        )
                        ch_l32 = l32_ok and (
                            ch_u in _al_target_map or _is_lane32_view_step(ch_u)
                        )
                        stack_u.append((ch_u, ch_pres, ch_l32))
        # Derive per-lane promoted register budget from CudaTargetInfo
        # registers/SM and track PEAK-LIVE overlapping register intervals
        # so sequentially non-overlapping multi-row arrays reuse registers
        # without dropping multi-CTA residency.
        _regs_per_sm_nl = int(getattr(plan.target, "registers_per_sm", 65536))
        _target_threads_nl = (
            min(4, max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))) * 256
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

        def _is_lane_aligned_mm_consumer(u_c: int, src_step: int, m_rows: int) -> bool:
            """True if ``u_c`` only reads ``src_step`` at lane-aligned ``(row, l_lane)``."""
            st_m = plan.steps[u_c]
            if (
                st_m.node.op == "sampled_contract"
                and len(st_m.inputs) == 2
                and st_m.node.spec.dtype == "float32"
                and _accumulation_dtype(plan, u_c) == "float32"
            ):
                sh_m = sym_shapes[u_c]
                if not (
                    len(sh_m) == 2
                    and sh_m[0].sym == reg_sym
                    and sh_m[0].factor == 1
                    and sh_m[1].is_static
                    and 0 < int(sh_m[1].factor) <= 1024
                ):
                    return False
                in0, in1 = st_m.inputs
                sh0, sh1 = sym_shapes[in0], sym_shapes[in1]
                if not (
                    len(sh0) == 3
                    and len(sh1) == 3
                    and sh0[0].sym == reg_sym
                    and sh0[0].factor == 1
                    and sh1[0].sym == reg_sym
                    and sh1[0].factor == 1
                    and sh0[1].is_static
                    and sh0[2].is_static
                    and sh1[1].is_static
                    and sh1[2].is_static
                    and int(sh0[2].factor) == 32
                    and int(sh1[2].factor) == 32
                    and plan.steps[in0].node.spec.dtype == "float32"
                    and plan.steps[in1].node.spec.dtype == "float32"
                ):
                    return False
                u0 = _unwrap_lane_mm_in(in0)
                u1 = _unwrap_lane_mm_in(in1)
                if u0 is None or u1 is None:
                    return False
                if (
                    u0 != src_step
                    and u0 not in reg.smem_offsets
                    and u0 not in dyn_slot_id
                    and u0 not in nl_reg_promoted
                ) or (
                    u1 != src_step
                    and u1 not in reg.smem_offsets
                    and u1 not in dyn_slot_id
                    and u1 not in nl_reg_promoted
                ):
                    return False
                ok0 = u0 != src_step or int(sh0[1].factor) == m_rows
                ok1 = u1 != src_step or int(sh1[1].factor) == m_rows
                return ok0 and ok1 and (u0 == src_step or u1 == src_step)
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
                and ((l0[1] == m_l and l1[1] == n_l) or (l0[1] == n_l and l1[1] == m_l))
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
                        and 4 <= k_v <= 48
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
                        and 4 <= k_v <= 48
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
                    if _b_in == src_step and int(_sym_product(_b_sh).factor) != w_src:
                        return False
                for _sub_r in plan.steps[_cur_r].inputs:
                    if _sub_r != src_step and _reaches_src(_sub_r):
                        _stk_r.append(_sub_r)
            return True

        # Pass 1: Zero-SMEM broadcast-scale virtualization (`multiply(broadcast(Y), W_static)`).
        # Eliminating wide `(R_y * k_rep, 32)` expansions before register promotion
        # and SMEM interval packing slashes peak SMEM and lets `Y` retain exact
        # liveness through all downstream consumers of `Z`.
        if prefer_w32:
            _act_set_bs = set(active_eval_steps)
            _bs_to_drop: set[int] = set()
            for _s_bs in list(active_eval_steps):
                if (
                    _s_bs not in reg.smem_offsets
                    or _s_bs in reg.external_outputs
                    or _s_bs in nl_scatter_epilogue
                    or _s_bs in _epilogue_pinned_steps
                ):
                    continue
                _mul_bs = _s_bs
                while (
                    plan.steps[_mul_bs].node.op in ("reshape", "stop_gradient")
                    and len(plan.steps[_mul_bs].inputs) == 1
                    and plan.steps[plan.steps[_mul_bs].inputs[0]].virtual
                ):
                    _mul_bs = plan.steps[_mul_bs].inputs[0]
                _st_bs = plan.steps[_mul_bs]
                if _st_bs.node.op != "multiply" or len(_st_bs.inputs) != 2:
                    continue
                _bs_cand = _match_broadcast_scale_mapping(
                    plan,
                    sym_shapes,
                    reg_sym,
                    _st_bs.inputs[0],
                    _st_bs.inputs[1],
                    _s_bs,
                    _act_set_bs,
                    static_offsets,
                    mutable_static_steps,
                )
                if _bs_cand is None:
                    _bs_cand = _match_broadcast_scale_mapping(
                        plan,
                        sym_shapes,
                        reg_sym,
                        _st_bs.inputs[1],
                        _st_bs.inputs[0],
                        _s_bs,
                        _act_set_bs,
                        static_offsets,
                        mutable_static_steps,
                    )
                if _bs_cand is None or _bs_cand.src_y_step in _bs_to_drop:
                    continue
                _bs_cons = step_direct_or_virt_consumers.get(_s_bs, [])
                if not _bs_cons:
                    continue
                _bs_aids = [_s_bs] + [
                    al_b for al_b in reg.smem_aliases if _nl_alias_target(al_b) == _s_bs
                ]
                if all(
                    any(
                        _is_lane_aligned_mm_consumer(u_c, aid, _bs_cand.r_out)
                        for aid in _bs_aids
                    )
                    for u_c, _, _ in _bs_cons
                ):
                    virtual_bs_specs[_s_bs] = _bs_cand
                    for aid in _bs_aids:
                        virtual_bs_aliases[aid] = _s_bs
                    _bs_to_drop.add(_s_bs)
            if _bs_to_drop:
                active_eval_steps = [
                    s_k for s_k in active_eval_steps if s_k not in _bs_to_drop
                ]
                _pos_of_reg = {
                    s_r: idx_r for idx_r, s_r in enumerate(active_eval_steps)
                }
                # Transfer consumers of virtualized broadcast-scale steps onto
                # their backing `src_y_step` (removing the dropped `_s_bs` consumer)
                # so `Y` stays alive until the final downstream consumer of `Z`.
                for _s_bs, _bs_sp in virtual_bs_specs.items():
                    _y_s = _bs_sp.src_y_step
                    if _y_s in step_direct_or_virt_consumers:
                        step_direct_or_virt_consumers[_y_s] = [
                            rec
                            for rec in step_direct_or_virt_consumers[_y_s]
                            if rec[0] != _s_bs
                        ]
                        for _uc_b, _, _ in step_direct_or_virt_consumers.get(_s_bs, []):
                            if _uc_b in _pos_of_reg:
                                # Mark pres_ok=False, l32_ok=False so Y is only
                                # promoted/overwritten when valid for all consumers.
                                step_direct_or_virt_consumers[_y_s].append(
                                    (_uc_b, False, False)
                                )
                    step_direct_or_virt_consumers.pop(_s_bs, None)

            # Pass 1b: Fused weighted K-fold epilogue (`einsum -> reduce_sum(X * W_static)`).
            # Eliminates intermediate `(R_out * K, 32)` SMEM buffers produced by a
            # single-use direct-sparse einsum when every folded group fits within one
            # connected block of `blocks_2d`.
            _wf_dropped: set[int] = set()
            _act_set_wf = set(active_eval_steps)
            for _s_wf in list(active_eval_steps):
                if (
                    _s_wf in nl_scatter_epilogue
                    or _s_wf in _epilogue_pinned_steps
                    or _s_wf in smem_alias_targets_nl
                ):
                    continue
                _wf_cand = match_weighted_fold_consumer(
                    fold_step=_s_wf,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    reg_sym=reg_sym,
                    active_set=_act_set_wf,
                    static_offsets=static_offsets,
                    mutable_static_steps=mutable_static_steps,
                    smem_inlines=reg.smem_inlines,
                )
                if _wf_cand is None:
                    continue
                _src_e = _wf_cand.src_einsum_step
                if (
                    _src_e in _wf_dropped
                    or _src_e not in direct_sparse_a_info
                    or _src_e in reg.external_outputs
                    or _src_e in nl_scatter_epilogue
                    or _src_e in _epilogue_pinned_steps
                    or _src_e in smem_alias_targets_nl
                ):
                    continue
                _e_cons = [
                    u_c for u_c, _, _ in step_direct_or_virt_consumers.get(_src_e, [])
                ]
                if not _e_cons or any(u_c != _s_wf for u_c in _e_cons):
                    continue
                # Verify every folded output row's non-zero source rows stay
                # inside a single connected block of `direct_sparse_a_info[_src_e]`.
                _ds_idx_e, _ds_tr_e, _ds_sup_e, _ = direct_sparse_a_info[_src_e]
                _sh_e_src = sym_shapes[_src_e]
                _b_in_e = plan.steps[_src_e].inputs[1 - _ds_idx_e]
                _sh_b_e = sym_shapes[_b_in_e]
                if not (
                    len(_sh_b_e) == 3
                    and _sh_b_e[1].is_static
                    and _sh_b_e[2].is_static
                    and int(_sh_b_e[2].factor) == 32
                ):
                    continue
                _m_e = int(_sh_e_src[1].factor)
                _k_e = int(_sh_b_e[1].factor)
                _blks_e = _ds_sup_e.connected_blocks_2d(_m_e, _k_e, transpose=_ds_tr_e)
                if len(_blks_e) <= 1:
                    continue
                _ro_to_blk: dict[int, int] = {}
                _blk_ok_wf = True
                for _bi_e, (_rb_e, _) in enumerate(_blks_e):
                    for _am_e in _rb_e:
                        _ro_e = _am_e // _wf_cand.k_fold
                        if _ro_e in _ro_to_blk and _ro_to_blk[_ro_e] != _bi_e:
                            _blk_ok_wf = False
                            break
                        _ro_to_blk[_ro_e] = _bi_e
                    if not _blk_ok_wf:
                        break
                if not _blk_ok_wf:
                    continue
                weighted_fold_specs[_s_wf] = _wf_cand
                _wf_dropped.add(_src_e)
            if _wf_dropped:
                active_eval_steps = [
                    s_k for s_k in active_eval_steps if s_k not in _wf_dropped
                ]
                _pos_of_reg = {
                    s_r: idx_r for idx_r, s_r in enumerate(active_eval_steps)
                }
                # Redirect consumers of all inputs of fused `_src_e` to `_s_wf`
                # and carry over `support_step_dep_overrides` so SMEM liveness,
                # hazard barriers, and scheduling remain exact.
                _src_to_fold = {
                    sp.src_einsum_step: sf for sf, sp in weighted_fold_specs.items()
                }
                for _s_k, _c_list in step_direct_or_virt_consumers.items():
                    step_direct_or_virt_consumers[_s_k] = [
                        (_src_to_fold[u_c], False, False)
                        if u_c in _src_to_fold
                        else (u_c, p_ok, l_ok)
                        for u_c, p_ok, l_ok in _c_list
                    ]
                for _sf, _sp_wf in weighted_fold_specs.items():
                    _src_e = _sp_wf.src_einsum_step
                    step_direct_or_virt_consumers.pop(_src_e, None)
                    _e_deps = support_step_dep_overrides.get(
                        _src_e, plan.steps[_src_e].inputs
                    )
                    support_step_dep_overrides[_sf] = tuple(_e_deps)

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
                    plan.steps[u_c].node.op not in ("einsum", "sampled_contract")
                    for u_c, _, _ in cons_list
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
                    or _peak_with(_live_reg_iv, b_p, d_p, need_rf) > reg_budget_floats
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
                        nl_reg_decls.append(f"  float reg_s{s_p}[2] = {{0.0f, 0.0f}};")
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
                    or _peak_with(_live_mr_iv, b_p, d_p, need_rf) > multi_row_reg_budget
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

            def _repack_smem_for(
                cur_active: list[int],
            ) -> tuple[dict[int, int], int, dict[int, int]]:
                rem_sm = [
                    s_r
                    for s_r in cur_active
                    if s_r in reg.smem_offsets
                    and s_r not in nl_reg_promoted
                    and (
                        bool(step_direct_or_virt_consumers.get(s_r))
                        or s_r in _epilogue_pinned_steps
                        or s_r in smem_alias_targets_nl
                    )
                ]
                pos_of_nl = {s_r: idx_r for idx_r, s_r in enumerate(cur_active)}
                last_use_nl: dict[int, int] = {s_r: pos_of_nl[s_r] for s_r in rem_sm}
                for s_r in rem_sm:
                    for u_c, _, _ in step_direct_or_virt_consumers.get(s_r, []):
                        if u_c in pos_of_nl:
                            last_use_nl[s_r] = max(last_use_nl[s_r], pos_of_nl[u_c])
                    if s_r in _epilogue_pinned_steps:
                        last_use_nl[s_r] = len(cur_active) - 1
                new_offs: dict[int, int] = {}
                live_iv: list[tuple[int, int, int, int]] = []
                new_peak = 0
                _chain_of: dict[int, int] = {}
                _chains: list[list[typing.Any]] = []
                for s_r in rem_sm:
                    cur_pos = pos_of_nl[s_r]
                    live_iv = [iv for iv in live_iv if iv[2] >= cur_pos]
                    w_sr_raw = int(_sym_product(sym_shapes[s_r]).factor)
                    sz_r = (w_sr_raw + 3) & ~3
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
                                        a_cand_i in new_offs
                                        or s_r in direct_sparse_a_info
                                        or len(cur_active) <= 8
                                        or (k_cand_i <= 16 and m_mm_i * k_cand_i <= 64)
                                    )
                                ):
                                    for iv_i, (
                                        iv0,
                                        iv1,
                                        iv_last,
                                        iv_step,
                                    ) in enumerate(live_iv):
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
                            cand_off = max(cand_off, iv1)
                        _cid = len(_chains)
                        _chain_of[s_r] = _cid
                        _chains.append([cur_pos, last_use_nl[s_r], sz_r, [s_r]])
                    new_offs[s_r] = cand_off
                    live_iv.append((cand_off, cand_off + sz_r, last_use_nl[s_r], s_r))
                    new_peak = max(new_peak, cand_off + sz_r)
                # Offline descending-size coalesced-chain repacking fallback:
                # prevents in-place shrink-then-reallocate holes from pushing a
                # region over the multi-CTA occupancy threshold (target_smem_blk).
                if new_peak * 8 * 4 > target_smem_blk and len(_chains) >= 2:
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
                            _coff = max(_coff, p1)
                        _placed_ch.append((_coff, _coff + _csz, _cb, _cd))
                        for _ms in _cmem:
                            _off_smem_offs[_ms] = _coff
                        _off_peak = max(_off_peak, _coff + _csz)
                    if _off_peak < new_peak:
                        new_offs = _off_smem_offs
                        new_peak = _off_peak
                return new_offs, new_peak, last_use_nl

            new_smem_offs, new_smem_peak, _nl_smem_last_use = _repack_smem_for(
                active_eval_steps
            )

            # Pass 2: Occupancy-driven wide gather-add rematerialization.
            # Drops wide `(R >= 12, 32)` gather/gather-add SMEM buffers (including
            # aliased ones via `virtual_ga_aliases`) when they have zero SMEM reuse
            # (single consumer) OR when dropping them strictly increases achievable
            # SM warp occupancy under CudaTargetInfo.
            if prefer_w32 and new_smem_peak > 0:
                _ga_dropped = False
                for _s_ga in list(active_eval_steps):
                    if (
                        _s_ga not in new_smem_offs
                        or _s_ga in reg.external_outputs
                        or _s_ga in nl_scatter_epilogue
                        or _s_ga in _epilogue_pinned_steps
                    ):
                        continue
                    _ga_aids = [_s_ga] + [
                        al_g
                        for al_g in reg.smem_aliases
                        if _nl_alias_target(al_g) == _s_ga
                    ]
                    if any(
                        aid in reg.external_outputs
                        or aid in nl_scatter_epilogue
                        or aid in _epilogue_pinned_steps
                        for aid in _ga_aids
                    ):
                        continue
                    _ga_spec = match_wide_gather_add_step(
                        step_i=_s_ga,
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        reg_sym=reg_sym,
                        dyn_slot_id=dyn_slot_id,
                        min_rows=12,
                    )
                    if _ga_spec is None:
                        continue
                    _ga_cons = [
                        u_c
                        for u_c, _, _ in step_direct_or_virt_consumers.get(_s_ga, [])
                    ]
                    _ga_ucons = sorted(set(_ga_cons))
                    if not _ga_ucons or len(_ga_ucons) > 2:
                        continue
                    if not all(
                        any(
                            _is_lane_aligned_mm_consumer(u_c, aid, _ga_spec.r_rows)
                            for aid in _ga_aids
                        )
                        for u_c in _ga_ucons
                    ):
                        continue
                    _cand_act = [x for x in active_eval_steps if x != _s_ga]
                    _cand_offs, _cand_peak, _cand_lu = _repack_smem_for(_cand_act)
                    _warps_before = nl_occ_budget.best_w32_nodes_per_blk(new_smem_peak)[
                        1
                    ]
                    _warps_after = nl_occ_budget.best_w32_nodes_per_blk(_cand_peak)[1]
                    if (len(_ga_ucons) == 1) or (_warps_after > _warps_before):
                        virtual_ga_specs[_s_ga] = _ga_spec
                        for aid in _ga_aids:
                            virtual_ga_aliases[aid] = _s_ga
                        active_eval_steps = _cand_act
                        new_smem_offs = _cand_offs
                        new_smem_peak = _cand_peak
                        _nl_smem_last_use = _cand_lu
                        _ga_dropped = True
                if _ga_dropped:
                    _pos_of_reg = {
                        s_r: idx_r for idx_r, s_r in enumerate(active_eval_steps)
                    }

            # Preserve SMEM alias offsets (e.g. reshape & CSE aliases of SMEM steps).
            for s_al in all_eval_steps:
                if s_al in reg.smem_aliases:
                    al_src = _nl_alias_target(s_al)
                    if al_src is not None and al_src in new_smem_offs:
                        new_smem_offs[s_al] = new_smem_offs[al_src]
            eff_smem_offsets = new_smem_offs
            smem_f = new_smem_peak
    rs._epilogue_pinned_steps = _epilogue_pinned_steps
    rs._is_lane_aligned_mm_consumer = _is_lane_aligned_mm_consumer
    rs._live_mr_iv = _live_mr_iv
    rs._live_reg_iv = _live_reg_iv
    rs._peak_with = _peak_with
    rs._pos_of_reg = _pos_of_reg
    rs.active_eval_steps = active_eval_steps
    rs.eff_smem_offsets = eff_smem_offsets
    rs.ext_direct_or_virt_consumers = ext_direct_or_virt_consumers
    rs.has_inline_gemm = has_inline_gemm
    rs.has_inline_mma = has_inline_mma
    rs.has_inline_simt = has_inline_simt
    rs.max_static_smem = max_static_smem
    rs.multi_row_reg_budget = multi_row_reg_budget
    rs.nl_local_vars = nl_local_vars
    rs.nl_occ_budget = nl_occ_budget
    rs.nl_reg_decls = nl_reg_decls
    rs.nl_reg_promoted = nl_reg_promoted
    rs.nl_reg_var_names = nl_reg_var_names
    rs.prefer_w32 = prefer_w32
    rs.reg_budget_floats = reg_budget_floats
    rs.reg_mma_specs = reg_mma_specs
    rs.reg_simt_specs = reg_simt_specs
    rs.smem_f = smem_f
    rs.smem_per_sm_nl = smem_per_sm_nl
    rs.step_direct_or_virt_consumers = step_direct_or_virt_consumers
    rs.virtual_bs_aliases = virtual_bs_aliases
    rs.virtual_bs_specs = virtual_bs_specs
    rs.virtual_ga_aliases = virtual_ga_aliases
    rs.virtual_ga_specs = virtual_ga_specs
    rs.weighted_fold_specs = weighted_fold_specs
