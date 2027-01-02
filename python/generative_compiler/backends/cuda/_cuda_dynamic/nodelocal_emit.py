"""NodeLocal per-node fused CUDA kernel emitter coordinator.

Orchestrates the focused phase modules under
:mod:`generative_compiler.tensor._cuda_dynamic.nodelocal_emitters`:

- :mod:`.nodelocal_emitters.vec_ew_emit`: vectorized ``float4`` elementwise
  and lane-register fast-path emitters.
- :mod:`.nodelocal_emitters.reg_promote_smem`: step scheduling, lane-register
  promotion, virtual fusion, and SMEM lifetime repacking.
- :mod:`.nodelocal_emitters.smem_stage`: occupancy-preserving SMEM/register
  operand staging and virtual row loaders.
- :mod:`.nodelocal_emitters.scatter_epilogue_emit`: warp/block geometry,
  receiver-CSR matching, and scatter epilogue preparation.
- :mod:`.nodelocal_emitters.warp_body_emit`: warp-cooperative SMEM step body
  codegen (inline MMA/SIMT, reductions, warp matmuls).
- :mod:`.nodelocal_emitters.kernel_render`: final CUDA kernel and host launch
  rendering.
"""

from __future__ import annotations

import typing

from ....backends.cpu.cpu_resident_emit import _ctype
from ..cuda_resident_dynamic_plan import _collect_virtual_deps
from .nodelocal_emitters import (
    NodeLocalEmitContext,
    NodeLocalRegionState,
    emit_warp_region_body,
    plan_reg_promotion_and_smem,
    prepare_warp_geometry_and_scatters,
    render_warp_region_kernel,
    stage_smem_and_reg_operands,
    try_emit_vec_ew_or_lane_reg,
)

if typing.TYPE_CHECKING:
    from ..cuda_resident_dynamic_plan import _NodeLocalRegion


def emit_region_kernel(
    ctx: NodeLocalEmitContext,
    reg: _NodeLocalRegion,
) -> tuple[str, str]:
    """Emit the CUDA kernel definition and host launch statement for one NodeLocal region."""
    _eff_nonvirt_deps = ctx._eff_nonvirt_deps
    _region_live_steps = ctx._region_live_steps
    dyn_slot_id = ctx.dyn_slot_id
    dynk_prologue_detached_outputs = ctx.dynk_prologue_detached_outputs
    fused_dot_by_reg = ctx.fused_dot_by_reg
    fused_dot_epilogue = ctx.fused_dot_epilogue
    fused_fp16_reg_step = ctx.fused_fp16_reg_step
    lowp_ty = ctx.lowp_ty
    nl_scatter_by_reg = ctx.nl_scatter_by_reg
    plan = ctx.plan
    prefix = ctx.prefix
    reg_zero_inputs = ctx.reg_zero_inputs
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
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

    rs = NodeLocalRegionState(
        ctx=ctx,
        reg=reg,
        all_eval_set=all_eval_set,
        all_eval_steps=all_eval_steps,
        ext_in_steps=ext_in_steps,
        fp16_skip_f32=fp16_skip_f32,
        fp16_step=fp16_step,
        fused_dot_info=fused_dot_info,
        fused_epi_info=fused_epi_info,
        fused_fp16_info=fused_fp16_info,
        kname=kname,
        live_reg_steps=live_reg_steps,
        reg_scatters=reg_scatters,
        reg_sid=reg_sid,
        reg_sym=reg_sym,
        slot_args=slot_args,
        slot_params=slot_params,
        sorted_slots=sorted_slots,
        sym_args=sym_args,
        sym_params=sym_params,
        tot_ptr_expr=tot_ptr_expr,
        tot_ty=tot_ty,
        zero_ins=zero_ins,
    )

    fast = try_emit_vec_ew_or_lane_reg(rs)
    if fast is not None:
        return fast

    plan_reg_promotion_and_smem(rs)
    stage_smem_and_reg_operands(rs)
    prepare_warp_geometry_and_scatters(rs)
    emit_warp_region_body(rs)
    return render_warp_region_kernel(rs)


__all__ = ["NodeLocalEmitContext", "emit_region_kernel"]
