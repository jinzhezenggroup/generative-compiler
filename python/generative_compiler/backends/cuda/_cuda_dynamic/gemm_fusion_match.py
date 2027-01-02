"""GEMM fusion matchers: fused-dot, concat/slice elision, lowp lowering, interleaved GEMM, and scatter epilogues.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` so
post-NodeLocal GEMM operand/epilogue fusion analyses live in a dedicated module.
"""

from __future__ import annotations

import dataclasses
import typing

from ....ir.dynamic_symbolic import SymDim, _gemm_sym_dims, _sym_product
from ..cuda_plan import ELEMENTWISE
from ..cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _leading_sym_axis,
    _NodeLocalRegion,
)


@dataclasses.dataclass
class GemmFusionMatchContext:
    """Explicit inputs for :func:`match_gemm_fusions`."""

    _STANDALONE_EXTRA_OPS: typing.Any
    all_consumers: typing.Any
    all_gemm_steps: typing.Any
    broadcast_batched_gemms: typing.Any
    bss_absorbed: typing.Any
    csr_absorbed: typing.Any
    csr_hbm_keep: typing.Any
    depends_on_dyn_input: typing.Any
    depends_on_runtime_input: typing.Any
    edge_sym: typing.Any
    enable_node_local_fusion: typing.Any
    force_materialize_steps: typing.Any
    fsc_absorbed: typing.Any
    fsc_by_anchor: typing.Any
    fsc_hbm_keep: typing.Any
    fsc_regions: typing.Any
    fwd_mlp_match: typing.Any
    gemm_steps: typing.Any
    inline_gemm_absorbed: typing.Any
    internal_smem_only: typing.Any
    is_dynamic_step: typing.Any
    mlp_absorbed: typing.Any
    mlp_hbm_keep: typing.Any
    mlp_match: typing.Any
    mutable_static_steps: typing.Any
    node_invariant_widths: typing.Any
    node_regions: typing.Any
    output_step_set: typing.Any
    plan: typing.Any
    rc_moment_match: typing.Any
    reg_ext_dyn_in: typing.Any
    row_dot_info: typing.Any
    row_sym: typing.Any
    run_grouped_gemms: typing.Any
    static_offsets: typing.Any
    step_to_region: typing.Any
    support_elided_steps: typing.Any
    sym_ids: typing.Any
    sym_shapes: typing.Any
    tile_gemm_absorbed: typing.Any
    tile_gemm_by_anchor: typing.Any
    tile_gemm_hbm_keep: typing.Any
    tile_gemm_regions: typing.Any
    unbatched_gemm_steps: typing.Any
    uniform_constants: typing.Any
    use_lowp_gemm: typing.Any
    enable_fused_dot_epilogue: bool = True
    enable_concat_slice_elision: bool = True
    enable_interleaved_batched_gemm: bool = True
    enable_nl_scatter_epilogue: bool = True


@dataclasses.dataclass
class GemmFusionMatchResult:
    """Matched GEMM fusion maps and updated NodeLocal regions."""

    concat_gemm_elided: typing.Any
    fp16_dyn_steps: typing.Any
    fused_dot_absorbed: typing.Any
    fused_dot_by_reg: typing.Any
    fused_dot_epilogue: typing.Any
    gemm_beta1_alias: typing.Any
    interleaved_a_src: typing.Any
    interleaved_b_src: typing.Any
    interleaved_batched_elided: typing.Any
    interleaved_c_alias: typing.Any
    nl_scatter_absorbed: typing.Any
    nl_scatter_by_reg: typing.Any
    nl_scatter_elided_outputs: typing.Any
    nl_scatter_epilogue: typing.Any
    node_regions: typing.Any
    reg_zero_inputs: typing.Any
    slice_gemm_elided: typing.Any
    step_to_region: typing.Any
    topo_invariant_steps: typing.Any
    used_beta1_res: typing.Any
    zero_add_alias: typing.Any


def match_gemm_fusions(ctx: GemmFusionMatchContext) -> GemmFusionMatchResult:
    """Run concat/slice/lowp/interleaved/dot/scatter GEMM fusion matchers."""
    _STANDALONE_EXTRA_OPS = ctx._STANDALONE_EXTRA_OPS
    all_consumers = ctx.all_consumers
    all_gemm_steps = ctx.all_gemm_steps
    broadcast_batched_gemms = ctx.broadcast_batched_gemms
    bss_absorbed = ctx.bss_absorbed
    csr_absorbed = ctx.csr_absorbed
    csr_hbm_keep = ctx.csr_hbm_keep
    depends_on_dyn_input = ctx.depends_on_dyn_input
    depends_on_runtime_input = ctx.depends_on_runtime_input
    edge_sym = ctx.edge_sym
    enable_node_local_fusion = ctx.enable_node_local_fusion
    force_materialize_steps = ctx.force_materialize_steps
    fsc_absorbed = ctx.fsc_absorbed
    fsc_by_anchor = ctx.fsc_by_anchor
    fsc_hbm_keep = ctx.fsc_hbm_keep
    fsc_regions = ctx.fsc_regions
    fwd_mlp_match = ctx.fwd_mlp_match
    gemm_steps = ctx.gemm_steps
    inline_gemm_absorbed = ctx.inline_gemm_absorbed
    internal_smem_only = ctx.internal_smem_only
    is_dynamic_step = ctx.is_dynamic_step
    mlp_absorbed = ctx.mlp_absorbed
    mlp_hbm_keep = ctx.mlp_hbm_keep
    mlp_match = ctx.mlp_match
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    node_regions = ctx.node_regions
    output_step_set = ctx.output_step_set
    plan = ctx.plan
    rc_moment_match = ctx.rc_moment_match
    reg_ext_dyn_in = ctx.reg_ext_dyn_in
    row_dot_info = ctx.row_dot_info
    row_sym = ctx.row_sym
    run_grouped_gemms = ctx.run_grouped_gemms
    static_offsets = ctx.static_offsets
    step_to_region = ctx.step_to_region
    support_elided_steps = ctx.support_elided_steps
    sym_ids = ctx.sym_ids
    sym_shapes = ctx.sym_shapes
    tile_gemm_absorbed = ctx.tile_gemm_absorbed
    tile_gemm_by_anchor = ctx.tile_gemm_by_anchor
    tile_gemm_hbm_keep = ctx.tile_gemm_hbm_keep
    tile_gemm_regions = ctx.tile_gemm_regions
    unbatched_gemm_steps = ctx.unbatched_gemm_steps
    uniform_constants = ctx.uniform_constants
    use_lowp_gemm = ctx.use_lowp_gemm
    fused_dot_by_reg: dict[
        int, tuple[int, int, int, float]
    ] = {}  # reg_id -> (dot_step, x_step, w_step, alpha)
    fused_dot_absorbed: set[int] = set()
    dot_drop_by_reg: dict[int, set[int]] = {}
    if ctx.enable_fused_dot_epilogue:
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
                    smem_alias_targets=reg.smem_alias_targets,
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
            or row_sym is None
            or _sym_product(sym_shapes[ea_step]) != SymDim(row_sym, 1)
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
    for c_step, st_c in (
        enumerate(plan.steps) if ctx.enable_concat_slice_elision else ()
    ):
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
            or c_step in fsc_absorbed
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
                or (base_sub in fsc_absorbed and base_sub not in fsc_hbm_keep)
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
    for sl_step, st_sl in (
        enumerate(plan.steps) if ctx.enable_concat_slice_elision else ()
    ):
        if (
            st_sl.virtual
            or not is_dynamic_step[sl_step]
            or st_sl.node.spec.dtype != "float32"
            or sl_step in output_step_set
            or sl_step in csr_hbm_keep
            or sl_step in csr_absorbed
            or sl_step in mlp_absorbed
            or sl_step in tile_gemm_absorbed
            or sl_step in fsc_absorbed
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
            if (op_bv in ("reshape", "stop_gradient") and len(st_bv.inputs) == 1) or (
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
            or (base_sl in fsc_absorbed and base_sl not in fsc_hbm_keep)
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
                    smem_alias_targets=reg.smem_alias_targets,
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
                    smem_alias_targets=reg_z.smem_alias_targets,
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
                (
                    (rc := step_to_region.get(c)) is not None
                    and rc.is_vec_ew
                    and rc.sym_name == g_sym
                    and rc.vec_width == g_w
                )
                or (c in fsc_by_anchor)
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
                    or (c in fsc_by_anchor)
                    for c in _t_cons
                ):
                    fp16_dyn_steps.add(_ts)

        for _fscr in fsc_regions:
            if not _fscr.use_mma:
                continue
            for _fs in _fscr.hbm_output_steps:
                if (
                    _fs in output_step_set
                    or _fs in csr_hbm_keep
                    or _fs in internal_smem_only
                    or _fs in fp16_dyn_steps
                    or _fs in gemm_beta1_alias
                    or _fs in used_beta1_res
                    or plan.steps[_fs].node.spec.dtype != "float32"
                ):
                    continue
                _f_cons = all_consumers[_fs]
                if not _f_cons:
                    continue
                _sp_f = _sym_product(sym_shapes[_fs])
                if (
                    _sp_f.sym is None
                    or int(_sp_f.factor) < 32
                    or (int(_sp_f.factor) % 4) != 0
                ):
                    continue
                if all(
                    (
                        (rc := step_to_region.get(c)) is not None
                        and rc.is_vec_ew
                        and rc.sym_name == _sp_f.sym
                        and rc.vec_width == int(_sp_f.factor)
                    )
                    or (c in tile_gemm_by_anchor)
                    or (c in fsc_by_anchor)
                    for c in _f_cons
                ):
                    fp16_dyn_steps.add(_fs)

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
                    or (c in fsc_by_anchor)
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
                    (
                        (rc := step_to_region.get(c)) is not None
                        and not rc.is_vec_ew
                        and rc.sym_name == reg_p.sym_name
                    )
                    or (c in fsc_by_anchor)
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
            | (set(csr_hbm_keep) - rc_moment_match.lowp_eligible)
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
        elif fwd_mlp_match is not None:
            raw_f32_required.add(fwd_mlp_match.x_step)
            raw_f32_required.add(fwd_mlp_match.out_step)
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
        slice_elided_gemm_bases: dict[int, int] = {}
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
                        ta_g and not tb_g and m_gv <= 256 and n_gv <= 256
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
                            slice_elided_gemm_bases[g_step] = slice_gemm_elided[a_g][0]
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
                        and m_gv <= 256
                        and n_gv <= 256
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
        for _fscr in fsc_regions:
            if not _fscr.use_mma:
                continue
            for _ei_f in _fscr.ext_dyn_inputs:
                if (
                    is_dynamic_step[_ei_f]
                    and plan.steps[_ei_f].node.spec.dtype == "float32"
                ):
                    fp16_gemm_inputs_elig.setdefault(_ei_f, set()).add(
                        _fscr.anchor_step
                    )
            for _fs_f in _fscr.hbm_output_steps:
                if plan.steps[_fs_f].node.spec.dtype == "float32":
                    fp16_gemm_outputs_elig.add(_fs_f)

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
                "external_call",
                "external_call_out",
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
                (st_c.virtual and s_cand not in rc_moment_match.lowp_eligible)
                or not is_dynamic_step[s_cand]
                or s_cand in raw_f32_required
                or s_cand in fp16_dyn_steps
                or s_cand in uniform_constants
                or (
                    s_cand in csr_absorbed
                    and s_cand not in rc_moment_match.lowp_eligible
                )
                or s_cand in mlp_absorbed
                or (
                    s_cand in tile_gemm_absorbed
                    and not (
                        bool(mutable_static_steps) and s_cand in tile_gemm_hbm_keep
                    )
                )
                or (s_cand in fsc_absorbed and s_cand not in fsc_hbm_keep)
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
            # Never truncate scalar reductions or external outputs (-1).
            # Sentinel -2 marks CSR/moment hbm_keep consumers, which natively
            # support low-precision U/dU buffers listed in rc_moment_match.lowp_eligible.
            if any(
                u == -1 or (u < 0 and s_cand not in rc_moment_match.lowp_eligible)
                for u in ext_cons_c
            ):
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
            is_wide_edge_act = (
                edge_sym is not None
                and sp_c.sym == edge_sym
                and w_c >= 16
                and (w_c % 4 == 0)
            )
            is_wide_cross_gather = s_cand in wide_cross_gather_srcs
            if is_gemm_in or is_gemm_out or is_wide_edge_act or is_wide_cross_gather:
                fp16_dyn_steps.add(s_cand)
                if g_uses_c:
                    fp16_dyn_gemms.update(g for g in g_uses_c if g in gemm_steps)

        # A slice-elided GEMM only takes the low-precision cuBLAS path when its
        # base tensor is stored in low precision; when the base stays FP32 (e.g.
        # a scatter_add output), keep the GEMM output FP32 so cuBLAS never writes
        # CUDA_R_32F into a half-width low-precision buffer.
        for _g_sl, _b_sl in slice_elided_gemm_bases.items():
            if _b_sl not in fp16_dyn_steps:
                fp16_dyn_steps.discard(_g_sl)
                fp16_dyn_gemms.discard(_g_sl)
                raw_f32_required.add(_g_sl)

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
            and cur not in fsc_absorbed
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
            or cur in fsc_absorbed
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
            or (tr_src in fsc_absorbed and tr_src not in fsc_hbm_keep)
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
            or g_step in fsc_hbm_keep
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
            and nxt not in fsc_absorbed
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
            or tr_out in fsc_absorbed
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
    for _gi in sorted(gemm_steps) if ctx.enable_interleaved_batched_gemm else ():
        if (
            _gi in broadcast_batched_gemms
            or _gi in run_grouped_gemms
            or _gi in step_to_region
            or _gi in csr_absorbed
            or _gi in mlp_absorbed
            or _gi in tile_gemm_absorbed
            or _gi in fsc_absorbed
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
            if (not _cons_es and plan.steps[_es].virtual) or (
                _cons_es and _cons_es.issubset(_gs | interleaved_batched_elided)
            ):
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
    if enable_node_local_fusion and ctx.enable_nl_scatter_epilogue:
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
                or _p1_i in fsc_absorbed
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

    if enable_node_local_fusion and ctx.enable_nl_scatter_epilogue and node_regions:
        _nl_step_to_reg_sc = {s: r for r in node_regions for s in r.steps}
        for _reg_sc in node_regions:
            if (
                _reg_sc.is_vec_ew
                or _reg_sc.region_id in fused_dot_by_reg
                or _reg_sc.region_id in fused_dot_epilogue
                or any(s in inline_gemm_absorbed for s in _reg_sc.steps)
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
                        or _sc_i in fsc_absorbed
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
                    if _m_st.node.op != "input" and (
                        _cur_map >= _r_first_sc
                        or _cur_map in csr_absorbed
                        or _cur_map in bss_absorbed
                        or _cur_map in mlp_absorbed
                        or _cur_map in tile_gemm_absorbed
                        or _cur_map in fsc_absorbed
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

    return GemmFusionMatchResult(
        concat_gemm_elided=concat_gemm_elided,
        fp16_dyn_steps=fp16_dyn_steps,
        fused_dot_absorbed=fused_dot_absorbed,
        fused_dot_by_reg=fused_dot_by_reg,
        fused_dot_epilogue=fused_dot_epilogue,
        gemm_beta1_alias=gemm_beta1_alias,
        interleaved_a_src=interleaved_a_src,
        interleaved_b_src=interleaved_b_src,
        interleaved_batched_elided=interleaved_batched_elided,
        interleaved_c_alias=interleaved_c_alias,
        nl_scatter_absorbed=nl_scatter_absorbed,
        nl_scatter_by_reg=nl_scatter_by_reg,
        nl_scatter_elided_outputs=nl_scatter_elided_outputs,
        nl_scatter_epilogue=nl_scatter_epilogue,
        node_regions=node_regions,
        reg_zero_inputs=reg_zero_inputs,
        slice_gemm_elided=slice_gemm_elided,
        step_to_region=step_to_region,
        topo_invariant_steps=topo_invariant_steps,
        used_beta1_res=used_beta1_res,
        zero_add_alias=zero_add_alias,
    )
