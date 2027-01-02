"""Standalone TensorPlan step emitter dispatcher for dynamic CUDA resident codegen.

Delegates topological per-step code generation to focused sub-modules under
:mod:`generative_compiler.tensor._cuda_dynamic.step_emitters`:

- :mod:`.step_emitters.fused_anchors`: sparse static GEMMs, CSR/BSS/moment
  anchors, fused MLP, TileCrossGemm, FusedStaticChain, NodeLocal regions, and
  row-dot reductions.
- :mod:`.step_emitters.batched_gemm_emit`: broadcast-batched and run-grouped GEMMs.
- :mod:`.step_emitters.gemm_emit` & :mod:`.step_emitters.gemm_dynk_emit`: direct
  cuBLAS, low-precision, SIMT/MMA, and dynamic-K split-K GEMMs.
- :mod:`.step_emitters.linalg_conv_emit`: scalar full-array reductions, cuSOLVER
  linear algebra, PRNG, and convolutions.
- :mod:`.step_emitters.scatter_emit`: runtime indexed scatter-add and scatter-max.
- :mod:`.step_emitters.reduction_einsum_emit`: cooperative reductions and einsums.
- :mod:`.step_emitters.generic_fallback_emit`: general ``step_gen`` fallback.
"""

from __future__ import annotations

from .auto_transpose_csr import select_auto_transpose_csr_maps
from .step_emitters import (
    StepEmitContext,
    StepEmitResult,
    StepEmitState,
    emit_generic_fallback_step,
    try_emit_batched_gemm,
    try_emit_external_call_step,
    try_emit_fused_anchor,
    try_emit_gemm_step,
    try_emit_linalg_or_conv_step,
    try_emit_reduction_or_einsum_step,
    try_emit_scatter_step,
)


def emit_plan_steps(ctx: StepEmitContext) -> StepEmitResult:
    """Emit CUDA kernels and eval launch statements for all steps in topological order."""
    plan = ctx.plan
    _sorted_dst_idx_steps = frozenset(
        inp_i
        for inp_i in plan.inputs
        if plan.steps[inp_i].node.attrs.get("name") == "dst_idx"
    )
    tcsr_maps, tcsr_step_map = select_auto_transpose_csr_maps(
        plan,
        ctx.sym_shapes,
        ctx.sym_ids,
        ctx.dyn_slot_id,
        excluded_steps=(
            ctx.csr_absorbed
            | ctx.nl_scatter_absorbed
            | frozenset(ctx.step_to_region)
            | ctx.mlp_absorbed
            | ctx.tile_gemm_absorbed
            | ctx.fsc_absorbed
        ),
        excluded_idx_steps=_sorted_dst_idx_steps,
    )
    state = StepEmitState(
        ctx=ctx,
        tcsr_maps=tcsr_maps,
        tcsr_step_map=tcsr_step_map,
    )

    for i, step in enumerate(plan.steps):
        if try_emit_fused_anchor(state, i, step):
            continue
        if try_emit_batched_gemm(state, i, step):
            continue
        if try_emit_gemm_step(state, i, step):
            continue
        if try_emit_linalg_or_conv_step(state, i, step):
            continue
        if try_emit_external_call_step(state, i, step):
            continue
        if try_emit_scatter_step(state, i, step):
            continue
        if try_emit_reduction_or_einsum_step(state, i, step):
            continue
        emit_generic_fallback_step(state, i, step)

    if len(state.emitted_tile_gemm_ids) != len(ctx.tile_gemm_regions):
        missing_tg = sorted(
            r.region_id
            for r in ctx.tile_gemm_regions
            if r.region_id not in state.emitted_tile_gemm_ids
        )
        raise RuntimeError(
            f"TileCrossGemm anchor emission mismatch: missing region_ids {missing_tg}"
        )
    if len(state.emitted_fsc_ids) != len(ctx.fsc_regions):
        missing_fsc = sorted(
            r.region_id
            for r in ctx.fsc_regions
            if r.region_id not in state.emitted_fsc_ids
        )
        raise RuntimeError(
            f"FusedStaticChain anchor emission mismatch: missing region_ids {missing_fsc}"
        )

    return StepEmitResult(
        auto_csr_dst_idx_slot=ctx.auto_csr_dst_idx_slot,
        tcsr_maps=tcsr_maps,
        uses_auto_csr=ctx.uses_auto_csr,
        uses_conv_gemm=ctx.uses_conv_gemm,
        uses_cusolver=ctx.uses_cusolver,
        uses_dynk_gemm_tn_64=ctx.uses_dynk_gemm_tn_64,
        uses_dynk_gemm_tn_64_b2=ctx.uses_dynk_gemm_tn_64_b2,
        uses_dynk_gemm_tn_64_sum2=ctx.uses_dynk_gemm_tn_64_sum2,
        uses_dynk_gemm_tn_narrow=ctx.uses_dynk_gemm_tn_narrow,
        uses_dynk_gemm_tn_narrow_b2=ctx.uses_dynk_gemm_tn_narrow_b2,
        uses_dynk_gemm_tn_narrow_sum2=ctx.uses_dynk_gemm_tn_narrow_sum2,
        uses_dynk_gemm_tn_wmma=ctx.uses_dynk_gemm_tn_wmma,
        uses_dynk_gemm_tn_wmma_b2=ctx.uses_dynk_gemm_tn_wmma_b2,
        uses_dynk_gemm_tn_wmma_sum2=ctx.uses_dynk_gemm_tn_wmma_sum2,
        uses_lowp_bcast_a_gemm=ctx.uses_lowp_bcast_a_gemm,
        uses_lowp_bcast_a_tiled_gemm=ctx.uses_lowp_bcast_a_tiled_gemm,
        uses_simt_fp32_grouped_gemm=ctx.uses_simt_fp32_grouped_gemm,
    )


__all__ = ["StepEmitContext", "StepEmitResult", "emit_plan_steps"]
