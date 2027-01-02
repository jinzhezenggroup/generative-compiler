"""Dynamic-K GEMM operand prologue matching and fused fill/kernel emitters.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` so
dynamic-K operand prologue fusion (matching, register/shared-memory fill codegen,
and dedicated prologue kernel emission) is isolated into a cohesive module.
"""

from __future__ import annotations

import dataclasses
import typing
from fractions import Fraction

from ....ir.dynamic_symbolic import SymDim, _gemm_sym_dims, _sym_product
from ..cuda_resident_dynamic_expr import _emit_step_compute_stmt
from ..cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
)


@dataclasses.dataclass
class DynkPrologueContext:
    """Explicit read-only/mutable emitter state required by dynamic-K prologue fusion."""

    _beta1_aliased_dyn_slots: typing.Any
    _ds2_meta: typing.Any
    _region_live_steps: typing.Any
    _sb2_meta: typing.Any
    _static_read_keys: typing.Any
    all_consumers: typing.Any
    broadcast_batched_gemms: typing.Any
    bss_absorbed: typing.Any
    concat_gemm_elided: typing.Any
    csr_absorbed: typing.Any
    dual_sum_dynk_elided: typing.Any
    dual_sum_dynk_partner: typing.Any
    dyn_slot_id: typing.Any
    dyn_slot_specs: typing.Any
    dynk_prologue_detached_outputs: typing.Any
    dynk_prologue_pinned_outputs: typing.Any
    fp16_dyn_steps: typing.Any
    fused_dot_by_reg: typing.Any
    fused_dot_epilogue: typing.Any
    fused_fp16_reg_step: typing.Any
    gemm_steps: typing.Any
    lowp_1_to_f: typing.Any
    lowp_2_to_f2: typing.Any
    lowp_f2_to_2: typing.Any
    lowp_ty: typing.Any
    lowp_ty2: typing.Any
    mlp_absorbed: typing.Any
    mutable_static_steps: typing.Any
    mutated_static_keys: typing.Any
    node_invariant_widths: typing.Any
    output_step_set: typing.Any
    plan: typing.Any
    prefix: typing.Any
    reg_zero_inputs: typing.Any
    run_grouped_gemms: typing.Any
    shared_a_b2_elided: typing.Any
    shared_a_b2_partner: typing.Any
    static_gemm_add_scale: typing.Any
    static_offsets: typing.Any
    step_to_region: typing.Any
    sym_ids: typing.Any
    sym_order: typing.Any
    sym_shapes: typing.Any
    table_offsets: typing.Any
    tile_gemm_regions: typing.Any
    topo_invariant_steps: typing.Any
    uniform_constants: typing.Any
    use_bf16_gemm: typing.Any
    use_lowp_gemm: typing.Any


@dataclasses.dataclass
class DynkPrologueResult:
    """Outputs produced by :func:`build_dynk_prologues`."""

    match_vec_slice_src_for_sym: typing.Any
    emit_dynk_prologue_kernel: typing.Any
    emit_dynk_sum2_prologue_kernel: typing.Any
    dynk_b2_a_prologue: dict[int, dict[str, typing.Any]]
    dynk_concat_b2_a_prologue: dict[int, dict[str, typing.Any]]
    dynk_prologue_elided_regions: set[int]
    dynk_single_prologue: dict[int, tuple[str, dict[str, typing.Any]]]
    dynk_sum2_prologue: dict[int, dict[str, dict[str, typing.Any]]]
    tile_gemm_drop_save_h: set[int]


def build_dynk_prologues(ctx: DynkPrologueContext) -> DynkPrologueResult:
    """Match dynamic-K operand prologues and return their emitter callables & tables."""
    _beta1_aliased_dyn_slots = ctx._beta1_aliased_dyn_slots
    _ds2_meta = ctx._ds2_meta
    _region_live_steps = ctx._region_live_steps
    _sb2_meta = ctx._sb2_meta
    _static_read_keys = ctx._static_read_keys
    all_consumers = ctx.all_consumers
    broadcast_batched_gemms = ctx.broadcast_batched_gemms
    bss_absorbed = ctx.bss_absorbed
    concat_gemm_elided = ctx.concat_gemm_elided
    csr_absorbed = ctx.csr_absorbed
    dual_sum_dynk_elided = ctx.dual_sum_dynk_elided
    dual_sum_dynk_partner = ctx.dual_sum_dynk_partner
    dyn_slot_id = ctx.dyn_slot_id
    dyn_slot_specs = ctx.dyn_slot_specs
    dynk_prologue_detached_outputs = ctx.dynk_prologue_detached_outputs
    dynk_prologue_pinned_outputs = ctx.dynk_prologue_pinned_outputs
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fused_dot_by_reg = ctx.fused_dot_by_reg
    fused_dot_epilogue = ctx.fused_dot_epilogue
    fused_fp16_reg_step = ctx.fused_fp16_reg_step
    gemm_steps = ctx.gemm_steps
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_2_to_f2 = ctx.lowp_2_to_f2
    lowp_f2_to_2 = ctx.lowp_f2_to_2
    lowp_ty = ctx.lowp_ty
    lowp_ty2 = ctx.lowp_ty2
    mlp_absorbed = ctx.mlp_absorbed
    mutable_static_steps = ctx.mutable_static_steps
    mutated_static_keys = ctx.mutated_static_keys
    node_invariant_widths = ctx.node_invariant_widths
    output_step_set = ctx.output_step_set
    plan = ctx.plan
    prefix = ctx.prefix
    reg_zero_inputs = ctx.reg_zero_inputs
    run_grouped_gemms = ctx.run_grouped_gemms
    shared_a_b2_elided = ctx.shared_a_b2_elided
    shared_a_b2_partner = ctx.shared_a_b2_partner
    static_gemm_add_scale = ctx.static_gemm_add_scale
    static_offsets = ctx.static_offsets
    step_to_region = ctx.step_to_region
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    tile_gemm_regions = ctx.tile_gemm_regions
    topo_invariant_steps = ctx.topo_invariant_steps
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    use_lowp_gemm = ctx.use_lowp_gemm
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
    dynk_sum2_prologue: dict[int, dict[str, dict[str, typing.Any]]] = {}
    dynk_prologue_elided_regions: set[int] = set()
    dynk_prologue_elided_steps: set[int] = set()
    tile_gemm_drop_save_h: set[int] = set()

    # Pre-index TileCrossGemmRegion post-activation outputs ``H = phi(Z_saved)``
    # that can be consumer-rematerialized inside dynK operand prologues when all
    # external consumers of H are eligible dynK weight-gradient GEMMs, allowing
    # TileCrossGemm to drop ``save_h=True -> save_h=False``!
    tile_h_remat_candidates: dict[int, dict[str, typing.Any]] = {}
    for _tgr_h in tile_gemm_regions:
        if (
            not _tgr_h.save_h
            or _tgr_h.sym_factor != 1
            or _tgr_h.pointwise.gate_mode != "standard"
        ):
            continue
        _hs = _tgr_h.h_save_step
        _pw_w = int(_tgr_h.pointwise.width)
        if (
            _hs < 0
            or _hs not in dyn_slot_id
            or _hs in output_step_set
            or _hs in topo_invariant_steps
            or _pw_w <= 0
            or (_pw_w % 4) != 0
        ):
            continue
        _z_anc = -1
        if (
            _tgr_h.phi_save_step >= 0
            and _tgr_h.phi_save_step in dyn_slot_id
            and _tgr_h.phi_save_step != _hs
        ):
            _z_anc = _tgr_h.phi_save_step
        elif (
            _tgr_h.save_z
            and _tgr_h.gemm1.gemm_step in dyn_slot_id
            and _tgr_h.gemm1.gemm_step != _hs
        ):
            _z_anc = _tgr_h.gemm1.gemm_step
        if _z_anc < 0:
            continue
        _pw_set = set(_tgr_h.pointwise.steps)
        _sub_vis: set[int] = set()
        _sub_stk = [_hs]
        _sub_ok = True
        _saw_z_anc = False
        while _sub_stk:
            _su = _sub_stk.pop()
            if _su in _sub_vis:
                continue
            _sub_vis.add(_su)
            for _ch in plan.steps[_su].inputs:
                if _ch == _z_anc:
                    _saw_z_anc = True
                    continue
                if _ch == _tgr_h.gemm1.gemm_step:
                    # Depends on unsaved G1 output outside z_anchor -> cannot remat.
                    _sub_ok = False
                    break
                if (_ch in _pw_set or plan.steps[_ch].virtual) and _ch not in _sub_vis:
                    _sub_stk.append(_ch)
            if not _sub_ok:
                break
        if not _sub_ok or not _saw_z_anc:
            continue
        _sub_steps = tuple(
            s
            for s in _tgr_h.pointwise.steps
            if s in _sub_vis and not plan.steps[s].virtual
        )
        if not _sub_steps or len(_sub_steps) > 16:
            continue
        if any(plan.steps[s].node.spec.dtype != "float32" for s in _sub_steps):
            continue
        _sub_set = set(_sub_steps)
        _ext_sl_h: set[int] = set()
        _ext_in_h: set[int] = set()
        _ops_ok_h = True
        for _s_h in _sub_steps:
            for _d_h in (_s_h, *_collect_virtual_deps(plan, _s_h)):
                _op_h = plan.steps[_d_h].node.op
                if _op_h not in _PROLOGUE_POINTWISE_OPS and _op_h not in (
                    "reshape",
                    "broadcast",
                    "slice",
                    "runtime_indexed_select",
                ):
                    _ops_ok_h = False
                    break
                if (
                    _op_h in ("slice", "runtime_indexed_select")
                    and plan.steps[_d_h].inputs[0] in _sub_set
                ):
                    _ops_ok_h = False
                    break
                if _d_h in _sub_set and int(
                    _sym_product(sym_shapes[_d_h]).factor
                ) not in (
                    1,
                    _pw_w,
                ):
                    _ops_ok_h = False
                    break
                for _ch_h in plan.steps[_d_h].inputs:
                    if plan.steps[_ch_h].virtual or _ch_h in _sub_set:
                        continue
                    if _ch_h in dyn_slot_id:
                        _sl_ch = dyn_slot_id[_ch_h]
                        if _sl_ch in _beta1_aliased_dyn_slots:
                            _ops_ok_h = False
                            break
                        _ext_sl_h.add(_sl_ch)
                        _ext_in_h.add(_ch_h)
                    elif _ch_h not in static_offsets and _ch_h not in uniform_constants:
                        _ops_ok_h = False
                        break
            if not _ops_ok_h:
                break
        if not _ops_ok_h or len(_ext_sl_h) > 4 or _z_anc not in _ext_in_h:
            continue
        _srk_h = _static_read_keys(_sub_steps)
        if _srk_h & mutated_static_keys:
            continue
        tile_h_remat_candidates[_hs] = {
            "tgr": _tgr_h,
            "all_steps": _sub_steps,
            "lane_w": _pw_w,
            "ext_slots": tuple(sorted(_ext_sl_h)),
            "ext_in_steps": tuple(sorted(_ext_in_h)),
            "static_read_keys": _srk_h,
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
        *,
        allow_concat: bool = True,
    ) -> dict[str, typing.Any] | None:
        if (
            expected_w <= 0
            or (expected_w % 4) != 0
            or target_step not in dyn_slot_id
            or target_step in output_step_set
            or target_step in topo_invariant_steps
            or target_step in dynk_prologue_elided_steps
            or target_step in dynk_prologue_pinned_outputs
        ):
            return None
        # Consumer-rematerialization of TileCrossGemmRegion post-activation H = phi(Z_saved)
        # when all external consumers of H are this dynK kernel, letting TileCrossGemm
        # drop `save_h=True -> save_h=False`.
        if target_step not in step_to_region:
            _cand_h = tile_h_remat_candidates.get(target_step)
            if _cand_h is None:
                return None
            _tgr_c = _cand_h["tgr"]
            if (
                _tgr_c.sym_name != gemm_k_sym
                or _cand_h["lane_w"] != expected_w
                or _tgr_c.anchor_step >= g_launch
            ):
                return None
            _cons_h = all_consumers.get(target_step, set())
            if not _cons_h or not _cons_h.issubset(allowed_consumers):
                return None
            if any(
                e >= g_launch or e in dynk_prologue_elided_steps
                for e in _cand_h["ext_in_steps"]
            ):
                return None
            for _s_h in _cand_h["all_steps"]:
                for _d_h in (_s_h, *_collect_virtual_deps(plan, _s_h)):
                    for _ch_h in plan.steps[_d_h].inputs:
                        if (
                            not plan.steps[_ch_h].virtual
                            and _ch_h in mutable_static_steps
                            and _ch_h >= g_launch
                        ):
                            return None
            return {
                "reg": None,
                "reg_sym": _tgr_c.sym_name,
                "mode": "vec_ew",
                "target_step": target_step,
                "live_remat": (),
                "live_steps": _cand_h["all_steps"],
                "all_steps": _cand_h["all_steps"],
                "lane_w": expected_w,
                "concat_inputs": (),
                "ext_slots": _cand_h["ext_slots"],
                "ext_in_steps": _cand_h["ext_in_steps"],
                "static_read_keys": _cand_h["static_read_keys"],
                "is_full_elide": False,
                "pinned_deps": (),
                "tile_gemm_drop_h_region_id": _tgr_c.region_id,
                "g_launch": g_launch,
            }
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
        if static_rkeys_p & mutated_static_keys:
            return None
        for s_p in all_p:
            for d_p in (s_p, *_collect_virtual_deps(plan, s_p)):
                for ch_p in plan.steps[d_p].inputs:
                    if (
                        not plan.steps[ch_p].virtual
                        and ch_p in mutable_static_steps
                        and ch_p >= g_launch
                    ):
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
                "reg_sym": reg_p.sym_name,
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
                "g_launch": g_launch,
            }

        # Mode 2: Lane-private pointwise slice ending in a contiguous concat
        # (e.g. gated-MLP backward combining two width-W branches into width 2*W).
        if not allow_concat:
            return None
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
            "reg_sym": reg_p.sym_name,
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
            "g_launch": g_launch,
        }

    def _register_dynk_prologue(pro_m: dict[str, typing.Any]) -> None:
        dynk_prologue_detached_outputs.add(pro_m["target_step"])
        dynk_prologue_elided_steps.add(pro_m["target_step"])
        dynk_prologue_pinned_outputs.update(pro_m["pinned_deps"])
        if pro_m["is_full_elide"] and pro_m.get("reg") is not None:
            dynk_prologue_elided_regions.add(pro_m["reg"].region_id)
        if "tile_gemm_drop_h_region_id" in pro_m:
            tile_gemm_drop_save_h.add(int(pro_m["tile_gemm_drop_h_region_id"]))
        g_l = int(pro_m.get("g_launch", -1))
        if g_l >= 0:
            for sl_u in pro_m["ext_slots"]:
                sid_s, bpu_s, f_s, l_s = dyn_slot_specs[sl_u]
                if l_s < g_l:
                    dyn_slot_specs[sl_u] = (sid_s, bpu_s, f_s, g_l)

    # Scan Dual-Sum (`sum2`) dynamic-K GEMMs for operand prologues (including
    # shared-A prologues and TileCrossGemm consumer-remat H = phi(Z_saved)).
    for _g1_ds, _g0_ds in sorted(dual_sum_dynk_partner.items()):
        _a0_d, _b0_d, _mv_d, _nv_d, _kd0_d = _ds2_meta[_g0_ds]
        _a1_d, _b1_d, _, _, _ = _ds2_meta[_g1_ds]
        if _kd0_d.sym is None or _kd0_d.factor != 1 or _mv_d > 128 or _nv_d > 128:
            continue
        _a0_lp_d = _a0_d in fp16_dyn_steps
        _b0_lp_d = _b0_d in fp16_dyn_steps
        _a1_lp_d = _a1_d in fp16_dyn_steps
        _b1_lp_d = _b1_d in fp16_dyn_steps
        _wmma_ds_ok = use_lowp_gemm and (
            (_mv_d >= 16 and _nv_d >= 16)
            or (
                _a0_lp_d
                and _b0_lp_d
                and _a1_lp_d
                and _b1_lp_d
                and _mv_d >= 8
                and _nv_d >= 16
            )
            or (
                _a0_lp_d
                and _b0_lp_d
                and _a1_lp_d
                and _b1_lp_d
                and _nv_d >= 8
                and _mv_d >= 16
            )
        )
        _narrow_ds_ok = (not _wmma_ds_ok) and (
            (_mv_d <= 32 and _nv_d <= 16)
            or (_nv_d <= 32 and _mv_d <= 16)
            or (_mv_d <= 64 and (_mv_d % 4 == 0) and _nv_d <= 8)
            or (_nv_d <= 64 and (_nv_d % 4 == 0) and _mv_d <= 8)
        )
        if _narrow_ds_ok or (not _wmma_ds_ok and (_mv_d < 16 or _nv_d < 16)):
            continue
        _alpha0_d = float(Fraction(*plan.steps[_g0_ds].node.attrs["coefficient"]))
        if _g0_ds in static_gemm_add_scale:
            _alpha0_d *= static_gemm_add_scale[_g0_ds]
        _alpha1_d = float(Fraction(*plan.steps[_g1_ds].node.attrs["coefficient"]))
        if _g1_ds in static_gemm_add_scale:
            _alpha1_d *= static_gemm_add_scale[_g1_ds]
        _shared_a_d = (_a0_d == _a1_d) and (_alpha0_d == _alpha1_d)
        _ds_pros: dict[str, dict[str, typing.Any]] = {}
        _ds_ext_slots: set[int] = set()
        _ds_matched_steps: dict[int, dict[str, typing.Any]] = {}
        _ops_all = (_a0_d, _b0_d, _a1_d, _b1_d)

        def _try_ds_op(
            role: str,
            op_s: int,
            op_w: int,
            partner_roles: tuple[str, ...],
        ) -> bool:
            if role in _ds_pros:
                return False
            # Do not elide an operand that also appears in an incompatible role.
            other_ops = [
                _ops_all[idx]
                for idx, rname in enumerate(("A0", "B0", "A1", "B1"))
                if rname != role and rname not in partner_roles
            ]
            if op_s in other_ops:
                return False
            if op_s in _ds_matched_steps:
                _ds_pros[role] = _ds_matched_steps[op_s]
                return True
            allowed_c = (
                {_g0_ds, _g1_ds}
                if partner_roles
                else ({_g0_ds} if role.endswith("0") else {_g1_ds})
            )
            _pm = _match_dynk_operand_prologue(
                op_s,
                op_w,
                _kd0_d.sym,
                allowed_c,
                _g1_ds,
                allow_concat=(op_w <= 64),
            )
            if _pm is None:
                return False
            if len(_ds_ext_slots | set(_pm["ext_slots"])) > 10:
                return False
            _ds_ext_slots.update(_pm["ext_slots"])
            _ds_matched_steps[op_s] = _pm
            _ds_pros[role] = _pm
            for pr in partner_roles:
                _ds_pros[pr] = _pm
            return True

        if _shared_a_d:
            _try_ds_op("A0", _a0_d, _mv_d, ("A1",))
            if _b0_d == _b1_d:
                _try_ds_op("B0", _b0_d, _nv_d, ("B1",))
            else:
                _try_ds_op("B0", _b0_d, _nv_d, ())
                _try_ds_op("B1", _b1_d, _nv_d, ())
        else:
            if _a0_d == _a1_d:
                _try_ds_op("A0", _a0_d, _mv_d, ("A1",))
            if _b0_d == _b1_d:
                _try_ds_op("B0", _b0_d, _nv_d, ("B1",))
            if "B0" not in _ds_pros:
                _try_ds_op("B0", _b0_d, _nv_d, ())
            if "A0" not in _ds_pros:
                _try_ds_op("A0", _a0_d, _mv_d, ())
            if "B1" not in _ds_pros:
                _try_ds_op("B1", _b1_d, _nv_d, ())
            if "A1" not in _ds_pros:
                _try_ds_op("A1", _a1_d, _mv_d, ())
        if _ds_pros:
            for _pm_u in _ds_matched_steps.values():
                _register_dynk_prologue(_pm_u)
            dynk_sum2_prologue[_g1_ds] = _ds_pros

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
            _gi_p in dual_sum_dynk_partner
            or _gi_p in dual_sum_dynk_elided
            or _gi_p in shared_a_b2_partner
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
            _cb_max_n = 128 if (use_lowp_gemm and _mv_p <= 32) else 64
            if (
                _as_p in dyn_slot_id
                and len(_cb_slices) == 2
                and 16 <= _mv_p <= 64
                and 16 <= _nv_p <= _cb_max_n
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
        if _mv_p > 128 or _nv_p > 128:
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
        _pro_b = _match_dynk_operand_prologue(
            _bs_p, _nv_p, _kd_p.sym, {_gi_p}, _gi_p, allow_concat=(_nv_p <= 64)
        )
        if _pro_b is not None:
            dynk_single_prologue[_gi_p] = ("B", _pro_b)
            _register_dynk_prologue(_pro_b)
            continue
        _pro_a = _match_dynk_operand_prologue(
            _as_p, _mv_p, _kd_p.sym, {_gi_p}, _gi_p, allow_concat=(_mv_p <= 64)
        )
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
        split_prefetch: bool = False,
        tile_col_offset_expr: str | None = None,
    ) -> str | tuple[str, str, str]:
        """Emit the 4-lane vectorized SMEM tile filler for a fused dynK operand
        prologue (either ``vec_ew`` or lane-private ``concat``).

        When ``tile_col_offset_expr`` is set (e.g. ``"m0"`` or ``"n0"`` for
        multi-tile ``gx/gy <= 2`` grids), fills only the CTA's ``tile_w`` column
        slice while indexing global inputs at global column ``tile_col_offset_expr + c4_loc*4``.

        When ``split_prefetch=True`` and the raw HBM loads fit within a 16-register
        prefetch budget, returns ``(full_fill, prefetch_code, commit_code)`` so
        2-stage WMMA loops can issue prologue ``__ldg`` reads BEFORE
        ``compute_stage(cur)`` and overlap HBM latency with Tensor Core MMA.
        """
        reg_sym = pro["reg_sym"]
        mode_p = pro["mode"]
        tgt_s = pro["target_step"]
        all_p = pro["all_steps"]
        lane_w = int(pro["lane_w"])
        w4 = lane_w // 4
        tiled = tile_col_offset_expr is not None
        tw4 = (tile_w // 4) if tiled else w4
        n_groups = k_bk * tw4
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
        raw_specs_p: list[tuple[str, bool, str]] = []
        for ch in in4_steps_p:
            sl_ch = dyn_slot_id[ch]
            if ch in fp16_dyn_steps:
                loads_p.append(
                    f"      const uint2 raw16_s{ch} = __ldg(reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ch}) + idx4); "
                    f"const float2 f16lo_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.x)); "
                    f"const float2 f16hi_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.y)); "
                    f"const float4 in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y);"
                )
                raw_specs_p.append(
                    (
                        f"s{ch}",
                        True,
                        f"__ldg(reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ch}) + idx4)",
                    )
                )
            else:
                loads_p.append(
                    f"      const float4 in4_s{ch} = __ldg(reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ch}) + idx4);"
                )
                raw_specs_p.append(
                    (
                        f"s{ch}",
                        False,
                        f"__ldg(reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ch}) + idx4)",
                    )
                )
        for vs_k in sorted(slice_map_p):
            ms_v, ws_v, co_v = slice_map_p[vs_k]
            sl_ms = dyn_slot_id[ms_v]
            sidx4 = f"(node_i * ({ws_v // 4}LL) + ({co_v // 4}LL) + c4)"
            if ms_v in fp16_dyn_steps:
                loads_p.append(
                    f"      const uint2 raw16_s{vs_k} = __ldg(reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ms}) + ({sidx4})); "
                    f"const float2 f16lo_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.x)); "
                    f"const float2 f16hi_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.y)); "
                    f"const float4 in4_s{vs_k} = make_float4(f16lo_s{vs_k}.x, f16lo_s{vs_k}.y, f16hi_s{vs_k}.x, f16hi_s{vs_k}.y);"
                )
                raw_specs_p.append(
                    (
                        f"s{vs_k}",
                        True,
                        f"__ldg(reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ms}) + ({sidx4}))",
                    )
                )
            else:
                loads_p.append(
                    f"      const float4 in4_s{vs_k} = __ldg(reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ms}) + ({sidx4}));"
                )
                raw_specs_p.append(
                    (
                        f"s{vs_k}",
                        False,
                        f"__ldg(reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ms}) + ({sidx4}))",
                    )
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
                                v_c = f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {lane_w}ULL + loc))"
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
            if tiled:
                col_off_expr = "(c4_loc << 2)"
            else:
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
        if (not tiled) and op_w < tile_w:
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
        if tiled:
            c4_setup = (
                f"const int c4_loc = g - r * {tw4};\n"
                f"      const int c4 = (({tile_col_offset_expr}) >> 2) + c4_loc;"
            )
            in_bounds_cond = f"(node_i < k_end && base_c < {op_w})"
        else:
            c4_setup = f"const int c4 = g - r * {tw4};"
            in_bounds_cond = "node_i < k_end"
        full_fill = f"""    for (int g = tid; g < {n_groups}; g += 256) {{
      const int r = g / {tw4};
      {c4_setup}
      const int64_t node_i = {kk_var} + r;
      const int base_c = c4 << 2;
      if ({in_bounds_cond}) {{
        const int64_t idx4 = node_i * ({w4}LL) + c4;
{chr(10).join(loads_p)}
{chr(10).join(out_decls_p)}
{chr(10).join(lanes_p)}
{chr(10).join(stores_p)}
      }} else {{
{chr(10).join(zeros_p)}
      }}
    }}{pad_code}"""
        if not split_prefetch:
            return full_fill
        regs_per_g = sum(2 if is_lp else 4 for _, is_lp, _ in raw_specs_p)
        n_pf = (
            min(n_groups // 256, 16 // regs_per_g)
            if (raw_specs_p and regs_per_g > 0 and n_groups >= 256)
            else 0
        )
        if n_pf <= 0:
            return full_fill, "", ""
        pf_lines: list[str] = []
        cm_lines: list[str] = []
        for p_it in range(n_pf):
            g_expr = "tid" if p_it == 0 else f"(tid + {p_it * 256})"
            for tag_r, is_lp_r, _ in raw_specs_p:
                if is_lp_r:
                    pf_lines.append(
                        f"    uint2 pf_{p_it}_{tag_r} = make_uint2(0u, 0u);"
                    )
                else:
                    pf_lines.append(
                        f"    float4 pf_{p_it}_{tag_r} = make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                    )
            pf_lines.append("    if (it + 1 < n_iters) {")
            pf_lines.append(f"      const int g = {g_expr};")
            pf_lines.append(f"      const int r = g / {tw4};")
            if tiled:
                pf_lines.append(f"      const int c4_loc = g - r * {tw4};")
                pf_lines.append(
                    f"      const int c4 = (({tile_col_offset_expr}) >> 2) + c4_loc;"
                )
            else:
                pf_lines.append(f"      const int c4 = g - r * {tw4};")
            pf_lines.append("      const int64_t node_i = kk_nxt + r;")
            pf_lines.append("      const int base_c = c4 << 2;")
            pf_lines.append(f"      if ({in_bounds_cond}) {{")
            pf_lines.append(f"        const int64_t idx4 = node_i * ({w4}LL) + c4;")
            for tag_r, _, ld_expr_r in raw_specs_p:
                pf_lines.append(f"        pf_{p_it}_{tag_r} = {ld_expr_r};")
            pf_lines.append("      }")
            pf_lines.append("    }")

            unpack_l: list[str] = []
            for tag_r, is_lp_r, _ in raw_specs_p:
                if is_lp_r:
                    unpack_l.append(
                        f"        const float2 f16lo_{tag_r} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&pf_{p_it}_{tag_r}.x)); "
                        f"const float2 f16hi_{tag_r} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&pf_{p_it}_{tag_r}.y)); "
                        f"const float4 in4_{tag_r} = make_float4(f16lo_{tag_r}.x, f16lo_{tag_r}.y, f16hi_{tag_r}.x, f16hi_{tag_r}.y);"
                    )
                else:
                    unpack_l.append(
                        f"        const float4 in4_{tag_r} = pf_{p_it}_{tag_r};"
                    )
            cm_lines.append("      {")
            cm_lines.append(f"        const int g = {g_expr};")
            cm_lines.append(f"        const int r = g / {tw4};")
            if tiled:
                cm_lines.append(f"        const int c4_loc = g - r * {tw4};")
                cm_lines.append(
                    f"        const int c4 = (({tile_col_offset_expr}) >> 2) + c4_loc;"
                )
            else:
                cm_lines.append(f"        const int c4 = g - r * {tw4};")
            cm_lines.append("        const int64_t node_i = kk_nxt + r;")
            cm_lines.append("        const int base_c = c4 << 2;")
            cm_lines.append(f"        if ({in_bounds_cond}) {{")
            cm_lines.extend(unpack_l)
            cm_lines.extend(out_decls_p)
            cm_lines.extend(lanes_p)
            cm_lines.extend(stores_p)
            cm_lines.append("        } else {")
            cm_lines.extend(zeros_p)
            cm_lines.append("        }")
            cm_lines.append("      }")
        if n_pf * 256 < n_groups:
            cm_lines.append(
                f"""      for (int g = tid + {n_pf * 256}; g < {n_groups}; g += 256) {{
        const int r = g / {tw4};
        {c4_setup}
        const int64_t node_i = kk_nxt + r;
        const int base_c = c4 << 2;
        if ({in_bounds_cond}) {{
          const int64_t idx4 = node_i * ({w4}LL) + c4;
{chr(10).join(loads_p)}
{chr(10).join(out_decls_p)}
{chr(10).join(lanes_p)}
{chr(10).join(stores_p)}
        }} else {{
{chr(10).join(zeros_p)}
        }}
      }}"""
            )
        if pad_code:
            cm_lines.append(pad_code)
        return full_fill, "\n".join(pf_lines), "\n".join(cm_lines)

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
            pro_col_off = (
                ("m0" if pro_side == "A" else "n0")
                if (not is_b2 and op_w > tile_w)
                else None
            )
            pro_fill_res = _emit_dynk_prologue_fill(
                pro,
                smem_ptr=smem_ptr,
                smem_stride=smem_stride,
                op_w=op_w,
                tile_w=tile_w,
                k_bk=k_bk,
                store_lowp=True,
                kk_var="kk_s" if use_2stage else "kk",
                split_prefetch=use_2stage,
                tile_col_offset_expr=pro_col_off,
            )
            if use_2stage:
                assert isinstance(pro_fill_res, tuple)
                pro_fill, pro_pf_code, pro_cm_code = pro_fill_res
            else:
                assert isinstance(pro_fill_res, str)
                pro_fill, pro_pf_code, pro_cm_code = pro_fill_res, "", ""
            if is_b2:
                # Dual-output `_b2` with A-prologue, loading B0 and B1 from HBM.
                b2_header = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha0, float alpha1,
    const {other_ty}* __restrict__ B0,
    const {other_ty}* __restrict__ B1,
    float* __restrict__ C0,
    float* __restrict__ C1,
    int split_k,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{"""
                if use_2stage:
                    return (
                        b2_header
                        + f"""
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
{pro_pf_code}
    const {lowp_ty}* sA_c = sm_base + cur * kStageElems;
    const {lowp_ty}* sB_c = sA_c + kBK * kSA;
    compute_stage(sA_c, sB_c);
    if (it + 1 < n_iters) {{
{f"      {{{chr(10)}        {lowp_ty}* sA = sm_base + nxt * kStageElems;{chr(10)}        {lowp_ty}* sB = sA + kBK * kSA;{chr(10)}        (void)sA; (void)sB;{chr(10)}{pro_cm_code}{chr(10)}      }}" if pro_cm_code else "      fill_pro(nxt, kk_nxt);"}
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
                    )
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
                return (
                    b2_header
                    + f"""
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
                )
            # Standalone single-output WMMA with A-prologue or B-prologue (supports gx, gy <= 2).
            other_w = m_val if pro_side == "B" else n0_val
            other_tw = bm if pro_side == "B" else bn
            other_sm = "sA" if pro_side == "B" else "sB"
            other_str = "kSA" if pro_side == "B" else "kSB"
            other_off = "m0" if pro_side == "B" else "n0"
            other_cols8 = other_tw >> 3
            other_grps8 = k_bk * other_cols8
            single_header = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha,
    const {other_ty}* __restrict__ Other,
    float* __restrict__ C,
    int split_k, int write_direct,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{"""
            if use_2stage:
                return (
                    single_header
                    + f"""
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
  const int m0 = static_cast<int>(blockIdx.y) * {bm};
  const int n0 = static_cast<int>(blockIdx.x) * {bn};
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
        const bool ok = (kc < k_end) && ({other_off} + c8 + 7 < {other_w});
        const void* gp = ok ? static_cast<const void*>(Other + kc * {other_w}LL + {other_off} + c8) : static_cast<const void*>(Other);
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
          {other_sm}[r * {other_str} + c8 + q] = (kc < k_end && {other_off} + c8 + q < {other_w}) ? Other[kc * {other_w}LL + {other_off} + c8 + q] : zval;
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
{pro_pf_code}
    const {lowp_ty}* sA_c = sm_base + cur * kStageElems;
    const {lowp_ty}* sB_c = sA_c + kBK * kSA;
    compute_stage(sA_c, sB_c);
    if (it + 1 < n_iters) {{
{f"      {{{chr(10)}        {lowp_ty}* sA = sm_base + nxt * kStageElems;{chr(10)}        {lowp_ty}* sB = sA + kBK * kSA;{chr(10)}        (void)sA; (void)sB;{chr(10)}{pro_cm_code}{chr(10)}      }}" if pro_cm_code else "      fill_pro(nxt, kk_nxt);"}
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
    const int r = m0 + (e / {bn});
    const int c = n0 + (e - (e / {bn}) * {bn});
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
                )
            if other_is_lowp:
                other_async_pre = f"""    if (other_vec8) {{
#pragma unroll
      for (int g = tid; g < {other_grps8}; g += 256) {{
        const int r = g / {other_cols8};
        const int c8 = (g - r * {other_cols8}) << 3;
        const int64_t kc = kk + r;
        const bool ok = (kc < k_end) && ({other_off} + c8 + 7 < {other_w});
        const void* gp = ok ? static_cast<const void*>(Other + kc * {other_w}LL + {other_off} + c8) : static_cast<const void*>(Other);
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
          {other_sm}[r * {other_str} + c8 + q] = (kc < k_end && {other_off} + c8 + q < {other_w}) ? Other[kc * {other_w}LL + {other_off} + c8 + q] : zval;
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
      if (kc < k_end && other_vec4 && ({other_off} + c8 + 7 < {other_w})) {{
        float v0[4], v1[4];
        {prefix}dynk_load4(Other + kc * {other_w}LL + {other_off} + c8, v0);
        {prefix}dynk_load4(Other + kc * {other_w}LL + {other_off} + c8 + 4, v1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {{
          {other_sm}[r * {other_str} + c8 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v0[q]);
          {other_sm}[r * {other_str} + c8 + 4 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v1[q]);
        }}
      }} else {{
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          {other_sm}[r * {other_str} + c8 + q] = (kc < k_end && {other_off} + c8 + q < {other_w}) ? {prefix}dynk_from_f32<{lowp_ty}>(__ldg(Other + kc * {other_w}LL + {other_off} + c8 + q)) : zval;
        }}
      }}
    }}"""
                other_async_wait = ""
            return (
                single_header
                + f"""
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
  const int m0 = static_cast<int>(blockIdx.y) * {bm};
  const int n0 = static_cast<int>(blockIdx.x) * {bn};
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
    const int r = m0 + (e / {bn});
    const int c = n0 + (e - (e / {bn}) * {bn});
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
            )

        # FP32 64x64 / 64x64_b2 path (exact FP32 arithmetic, no Tensor Core rounding).
        k_bk_f = 32
        tile_w_f = bm if pro_side == "A" else 64
        pro_col_off_f = (
            ("m0" if pro_side == "A" else "n0")
            if (not is_b2 and op_w > tile_w_f)
            else None
        )
        pro_fill_f = _emit_dynk_prologue_fill(
            pro,
            smem_ptr=smem_ptr,
            smem_stride=smem_stride,
            op_w=op_w,
            tile_w=tile_w_f,
            k_bk=k_bk_f,
            store_lowp=False,
            tile_col_offset_expr=pro_col_off_f,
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
        other_off_f = "m0" if pro_side == "B" else "n0"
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
  const int m0 = static_cast<int>(blockIdx.y) * {bm};
  const int n0 = static_cast<int>(blockIdx.x) * 64;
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
        const bool ok = (kc < k_end) && ({other_off_f} + lc4 + 3 < {other_w_f});
        const void* gp = ok ? static_cast<const void*>(Other + kc * {other_w_f}LL + {other_off_f} + lc4) : static_cast<const void*>(Other);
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
          vo[c] = (kc < k_end && {other_off_f} + lc4 + c < {other_w_f}) ? __ldg(Other + kc * {other_w_f}LL + {other_off_f} + lc4 + c) : 0.0f;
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
        const int r = m0 + ty * 4 + i;
        if (r < {m_val}) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < {n0_val}) C[r * {n0_val} + c] = alpha * acc[i][j];
          }}
        }}
      }}
    }} else {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < {m_val}) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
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
      const int r = m0 + (e >> 6);
      const int c = n0 + (e & 63);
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

    def _emit_dynk_sum2_prologue_kernel(
        kname: str,
        pro_map: dict[str, dict[str, typing.Any]],
        *,
        m_val: int,
        n_val: int,
        bm: int,
        bn: int,
        ta0: str,
        tb0: str,
        ta1: str,
        tb1: str,
        shared_a: bool,
        use_wmma: bool,
    ) -> str:
        """Emit a specialized Dual-Sum dynamic-K GEMM kernel where one or more
        of (A0, B0, A1, B1) are produced on-the-fly in SMEM by fused prologues."""
        all_ext_slots = sorted({sl for p in pro_map.values() for sl in p["ext_slots"]})
        pro_slot_params = "".join(f", size_t dyn_off_{sl}" for sl in all_ext_slots)
        pro_sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))

        def _op_fill_or_load(role: str, k_bk_v: int, bn_eff: int, is_lp: bool) -> str:
            is_a = role[0] == "A"
            sm_p = "sA" if is_a else "sB"
            sm_s = "kSA" if is_a else "kSB"
            op_w = m_val if is_a else n_val
            tw = bm if is_a else bn_eff
            off_e = "m0" if is_a else "n0"
            if role in pro_map:
                res = _emit_dynk_prologue_fill(
                    pro_map[role],
                    smem_ptr=sm_p,
                    smem_stride=sm_s,
                    op_w=op_w,
                    tile_w=tw,
                    k_bk=k_bk_v,
                    store_lowp=is_lp,
                    kk_var="kk",
                    split_prefetch=False,
                    tile_col_offset_expr=off_e if op_w > tw else None,
                )
                assert isinstance(res, str)
                return res
            if is_lp:
                fn = "load_a_tile" if is_a else "load_b_tile"
                v8 = f"{role.lower()}_v8"
                v4 = f"{role.lower()}_v4"
                return f"    {fn}({sm_p}, {role}, kk, {v8}, {v4});"
            fn = "load_a_f32" if is_a else "load_b_f32"
            v4 = f"{role.lower()}_v4"
            return f"    {fn}({sm_p}, {role}, kk, {v4});"

        sum2_header = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t K, float alpha0, float alpha1,
    const {ta0}* __restrict__ A0,
    const {tb0}* __restrict__ B0,
    const {ta1}* __restrict__ A1,
    const {tb1}* __restrict__ B1,
    float* __restrict__ C,
    int split_k, int write_direct,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{pro_slot_params}{pro_sym_params}) {{"""
        if use_wmma:
            k_mt = bm // 16
            k_nt = bn // 16
            k_mnt = k_mt * k_nt
            k_bk = 128 if k_mnt == 1 else (32 if (k_mnt == 16 or bn == 128) else 64)
            f_a0 = _op_fill_or_load("A0", k_bk, bn, True)
            f_b0 = _op_fill_or_load("B0", k_bk, bn, True)
            f_a1 = _op_fill_or_load("A1", k_bk, bn, True)
            f_b1 = _op_fill_or_load("B1", k_bk, bn, True)
            vec_decls: list[str] = []
            for role_k, dim_k, ty_k in (
                ("A0", m_val, ta0),
                ("B0", n_val, tb0),
                ("A1", m_val, ta1),
                ("B1", n_val, tb1),
            ):
                if role_k in pro_map:
                    vec_decls.append(f"  (void){role_k};")
                else:
                    rk = role_k.lower()
                    vec_decls.append(
                        f"  const bool {rk}_v8 = (({dim_k} & 7) == 0) && ((reinterpret_cast<uintptr_t>({role_k}) & 15u) == 0u);"
                    )
                    vec_decls.append(
                        f"  const bool {rk}_v4 = (({dim_k} & 3) == 0) && ((reinterpret_cast<uintptr_t>({role_k}) & (sizeof({ty_k}) * 4u - 1u)) == 0u);"
                    )
            if shared_a:
                loop_code = f"""  for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{f_a0}
{f_b0}
    __syncthreads();
    compute_stage(sA, sB);
    __syncthreads();
{f_b1}
    __syncthreads();
    compute_stage(sA, sB);
    __syncthreads();
  }}"""
            else:
                loop_code = f"""  for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{f_a0}
{f_b0}
    __syncthreads();
    compute_stage(sA, sB);
    __syncthreads();
  }}
  if (alpha0 != alpha1) {{
    const float ratio = alpha0 / alpha1;
#pragma unroll
    for (int qi = 0; qi < fc0.num_elements; ++qi) fc0.x[qi] *= ratio;
    if constexpr (kMN_T == 16) {{
#pragma unroll
      for (int qi = 0; qi < fc1.num_elements; ++qi) fc1.x[qi] *= ratio;
    }}
  }}
  for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{f_a1}
{f_b1}
    __syncthreads();
    compute_stage(sA, sB);
    __syncthreads();
  }}"""
            return (
                sum2_header
                + f"""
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
  const int m0 = static_cast<int>(blockIdx.y) * {bm};
  const int n0 = static_cast<int>(blockIdx.x) * {bn};
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const {lowp_ty} zval = {prefix}dynk_zero<{lowp_ty}>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, {lowp_ty}, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, {lowp_ty}, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  constexpr int kAgroups8 = kBK * ({bm} >> 3);
  constexpr int kBgroups8 = kBK * ({bn} >> 3);
  constexpr int kAcols8 = {bm} >> 3;
  constexpr int kBcols8 = {bn} >> 3;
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
  auto load_a_tile = [&]({lowp_ty}* sAp, auto const* Ap, int64_t kk, bool a_v8, bool a_v4) {{
    for (int g = tid; g < kAgroups8; g += 256) {{
      const int r = g / kAcols8;
      const int c8 = (g - r * kAcols8) << 3;
      const int64_t kc = kk + r;
      if constexpr (sizeof(*Ap) == sizeof({lowp_ty})) {{
        if (kc < k_end && a_v8 && (m0 + c8 + 7 < {m_val})) {{
          *reinterpret_cast<uint4*>(sAp + r * kSA + c8) = __ldg(reinterpret_cast<const uint4*>(Ap + kc * {m_val}LL + m0 + c8));
        }} else if (kc < k_end && a_v4 && (m0 + c8 + 7 < {m_val})) {{
          *reinterpret_cast<uint2*>(sAp + r * kSA + c8) = __ldg(reinterpret_cast<const uint2*>(Ap + kc * {m_val}LL + m0 + c8));
          *reinterpret_cast<uint2*>(sAp + r * kSA + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Ap + kc * {m_val}LL + m0 + c8 + 4));
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sAp[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < {m_val}) ? reinterpret_cast<const {lowp_ty}*>(Ap)[kc * {m_val}LL + m0 + c8 + q] : zval;
          }}
        }}
      }} else {{
        if (kc < k_end && a_v4 && (m0 + c8 + 7 < {m_val})) {{
          float v0[4], v1[4];
          {prefix}dynk_load4(Ap + kc * {m_val}LL + m0 + c8, v0);
          {prefix}dynk_load4(Ap + kc * {m_val}LL + m0 + c8 + 4, v1);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            sAp[r * kSA + c8 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v0[q]);
            sAp[r * kSA + c8 + 4 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v1[q]);
          }}
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sAp[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < {m_val}) ? {prefix}dynk_from_f32<{lowp_ty}>({prefix}dynk_to_f32(__ldg(Ap + kc * {m_val}LL + m0 + c8 + q))) : zval;
          }}
        }}
      }}
    }}
  }};
  auto load_b_tile = [&]({lowp_ty}* sBp, auto const* Bp, int64_t kk, bool b_v8, bool b_v4) {{
    for (int g = tid; g < kBgroups8; g += 256) {{
      const int r = g / kBcols8;
      const int c8 = (g - r * kBcols8) << 3;
      const int64_t kc = kk + r;
      if constexpr (sizeof(*Bp) == sizeof({lowp_ty})) {{
        if (kc < k_end && b_v8 && (n0 + c8 + 7 < {n_val})) {{
          *reinterpret_cast<uint4*>(sBp + r * kSB + c8) = __ldg(reinterpret_cast<const uint4*>(Bp + kc * {n_val}LL + n0 + c8));
        }} else if (kc < k_end && b_v4 && (n0 + c8 + 7 < {n_val})) {{
          *reinterpret_cast<uint2*>(sBp + r * kSB + c8) = __ldg(reinterpret_cast<const uint2*>(Bp + kc * {n_val}LL + n0 + c8));
          *reinterpret_cast<uint2*>(sBp + r * kSB + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Bp + kc * {n_val}LL + n0 + c8 + 4));
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sBp[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < {n_val}) ? reinterpret_cast<const {lowp_ty}*>(Bp)[kc * {n_val}LL + n0 + c8 + q] : zval;
          }}
        }}
      }} else {{
        if (kc < k_end && b_v4 && (n0 + c8 + 7 < {n_val})) {{
          float v0[4], v1[4];
          {prefix}dynk_load4(Bp + kc * {n_val}LL + n0 + c8, v0);
          {prefix}dynk_load4(Bp + kc * {n_val}LL + n0 + c8 + 4, v1);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            sBp[r * kSB + c8 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v0[q]);
            sBp[r * kSB + c8 + 4 + q] = {prefix}dynk_from_f32<{lowp_ty}>(v1[q]);
          }}
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sBp[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < {n_val}) ? {prefix}dynk_from_f32<{lowp_ty}>({prefix}dynk_to_f32(__ldg(Bp + kc * {n_val}LL + n0 + c8 + q))) : zval;
          }}
        }}
      }}
    }}
  }};
  (void)load_a_tile; (void)load_b_tile;
{chr(10).join(vec_decls)}
{loop_code}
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
    const int r = m0 + (e / {bn});
    const int c = n0 + (e - (e / {bn}) * {bn});
    if (r < {m_val} && c < {n_val}) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      const float v = alpha1 * sum;
      if (write_direct) C[r * {n_val} + c] = v;
      else atomicAdd(C + r * {n_val} + c, v);
    }}
  }}
#endif
}}
"""
            )

        # FP32 64x64 Dual-Sum with fused prologues.
        f_a0 = _op_fill_or_load("A0", 32, 64, False)
        f_b0 = _op_fill_or_load("B0", 32, 64, False)
        f_a1 = _op_fill_or_load("A1", 32, 64, False)
        f_b1 = _op_fill_or_load("B1", 32, 64, False)
        vec_decls_f: list[str] = []
        for role_k, dim_k, ty_k in (
            ("A0", m_val, ta0),
            ("B0", n_val, tb0),
            ("A1", m_val, ta1),
            ("B1", n_val, tb1),
        ):
            if role_k in pro_map:
                vec_decls_f.append(f"  (void){role_k};")
            else:
                rk = role_k.lower()
                vec_decls_f.append(
                    f"  const bool {rk}_v4 = (({dim_k} & 3) == 0) && ((reinterpret_cast<uintptr_t>({role_k}) & (sizeof({ty_k}) * 4u - 1u)) == 0u);"
                )
        if shared_a:
            loop_code_f = f"""  for (int64_t kk = k_start; kk < k_end; kk += 32LL) {{
{f_a0}
{f_b0}
    __syncthreads();
    compute_tile(sA, sB);
    __syncthreads();
{f_b1}
    __syncthreads();
    compute_tile(sA, sB);
    __syncthreads();
  }}"""
        else:
            loop_code_f = f"""  for (int64_t kk = k_start; kk < k_end; kk += 32LL) {{
{f_a0}
{f_b0}
    __syncthreads();
    compute_tile(sA, sB);
    __syncthreads();
  }}
  if (alpha0 != alpha1) {{
    const float ratio = alpha0 / alpha1;
#pragma unroll
    for (int ii = 0; ii < 4; ++ii)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[ii][jj] *= ratio;
  }}
  for (int64_t kk = k_start; kk < k_end; kk += 32LL) {{
{f_a1}
{f_b1}
    __syncthreads();
    compute_tile(sA, sB);
    __syncthreads();
  }}"""
        return (
            sum2_header
            + f"""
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
  const int m0 = static_cast<int>(blockIdx.y) * {bm};
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / ({bm} * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * ({bm} * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  constexpr int kAGrps = kBK * ({bm} >> 2);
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
  auto load_a_f32 = [&](float* sAp, auto const* Ap, int64_t kk, bool a_v4) {{
    for (int g = tid; g < kAGrps; g += 256) {{
      const int lr = g / ({bm} >> 2);
      const int lc4 = (g - lr * ({bm} >> 2)) << 2;
      const int64_t kc = kk + lr;
      float va[4];
      if (kc < k_end && a_v4 && (m0 + lc4 + 3 < {m_val})) {{
        {prefix}dynk_load4(Ap + kc * {m_val}LL + m0 + lc4, va);
      }} else {{
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          va[c] = (kc < k_end && m0 + lc4 + c < {m_val}) ? {prefix}dynk_to_f32(__ldg(Ap + kc * {m_val}LL + m0 + lc4 + c)) : 0.0f;
        }}
      }}
      *reinterpret_cast<float4*>(sAp + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
    }}
  }};
  auto load_b_f32 = [&](float* sBp, auto const* Bp, int64_t kk, bool b_v4) {{
    for (int g = tid; g < kBGrps; g += 256) {{
      const int lr = g >> 4;
      const int lc4 = (g & 15) << 2;
      const int64_t kc = kk + lr;
      float vb[4];
      if (kc < k_end && b_v4 && (n0 + lc4 + 3 < {n_val})) {{
        {prefix}dynk_load4(Bp + kc * {n_val}LL + n0 + lc4, vb);
      }} else {{
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          vb[c] = (kc < k_end && n0 + lc4 + c < {n_val}) ? {prefix}dynk_to_f32(__ldg(Bp + kc * {n_val}LL + n0 + lc4 + c)) : 0.0f;
        }}
      }}
      *reinterpret_cast<float4*>(sBp + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
    }}
  }};
  (void)load_a_f32; (void)load_b_f32;
{chr(10).join(vec_decls_f)}
{loop_code_f}
  if constexpr (kKSplit == 1) {{
    if (write_direct) {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < {m_val}) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < {n_val}) C[r * {n_val} + c] = alpha1 * acc[i][j];
          }}
        }}
      }}
    }} else {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < {m_val}) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < {n_val}) atomicAdd(C + r * {n_val} + c, alpha1 * acc[i][j]);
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
      const int r = m0 + (e >> 6);
      const int c = n0 + (e & 63);
      if (r < {m_val} && c < {n_val}) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        const float v = alpha1 * sum;
        if (write_direct) C[r * {n_val} + c] = v;
        else atomicAdd(C + r * {n_val} + c, v);
      }}
    }}
  }}
}}
"""
        )

    return DynkPrologueResult(
        match_vec_slice_src_for_sym=_match_vec_slice_src_for_sym,
        emit_dynk_prologue_kernel=_emit_dynk_prologue_kernel,
        emit_dynk_sum2_prologue_kernel=_emit_dynk_sum2_prologue_kernel,
        dynk_b2_a_prologue=dynk_b2_a_prologue,
        dynk_concat_b2_a_prologue=dynk_concat_b2_a_prologue,
        dynk_prologue_elided_regions=dynk_prologue_elided_regions,
        dynk_single_prologue=dynk_single_prologue,
        dynk_sum2_prologue=dynk_sum2_prologue,
        tile_gemm_drop_save_h=tile_gemm_drop_save_h,
    )
