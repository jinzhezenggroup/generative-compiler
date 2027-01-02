"""NodeLocal per-node fused CUDA kernel emitter.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` to
isolate vectorized ``float4`` elementwise fusion, warp-cooperative SMEM
contraction/reduction kernels, inline MMA/SIMT GEMMs, and scatter epilogues.
"""

from __future__ import annotations

import dataclasses
import math
import re
import typing

from ..cpu_resident_emit import _accumulation_dtype, _ctype
from ..cuda_resident_dynamic_expr import _emit_device_read_expr, _emit_step_compute_stmt
from ..cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _cuda_lit,
    _cuda_sym_coord,
    _cuda_sym_flat,
    _hbm_node_offset_expr,
    _is_order_preserving_transpose,
    _leading_sym_axis,
    _local_eff_shape,
    _NodeLocalRegion,
    _pack_smem_intervals,
    _simplify_reg_array_subscripts,
)
from ..dynamic_symbolic import SymDim, _sym_product
from .nodelocal_inline_mma import (
    emit_inline_mma_step_code,
)
from .nodelocal_inline_simt import (
    InlineSimtBudget,
    emit_inline_simt_step_code,
)
from .nodelocal_opt import (
    BroadcastScaleVirtual,
    GatherAddVirtual,
    NodeLocalOccupancyBudget,
    WeightedFoldConsumer,
    _match_broadcast_scale_mapping,
    emit_warp_coalesced_inner32_reduce,
    make_broadcast_scale_row_loader,
    make_gather_add_row_loader,
    match_weighted_fold_consumer,
    match_wide_gather_add_step,
    schedule_nodelocal_steps,
)
from .nodelocal_receiver_csr import (
    emit_receiver_csr_kernel_and_launches,
    emit_receiver_csr_scatter_stmt,
    match_receiver_csr_region,
)
from .warp_matmul import (
    _try_emit_warp_2d_matmul,
    _try_emit_warp_sampled_contract,
)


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


def emit_region_kernel(
    ctx: NodeLocalEmitContext,
    reg: _NodeLocalRegion,
) -> tuple[str, str]:
    """Emit the CUDA kernel definition and host launch statement for one NodeLocal region."""
    _eff_nonvirt_deps = ctx._eff_nonvirt_deps
    _match_vec_slice_src_for_sym = ctx._match_vec_slice_src_for_sym
    _region_live_steps = ctx._region_live_steps
    all_consumers = ctx.all_consumers
    auto_csr_dst_idx_slot = ctx.auto_csr_dst_idx_slot
    canonical_csr_map_slot = ctx.canonical_csr_map_slot
    demand_sparsity_masks = ctx.demand_sparsity_masks
    direct_sparse_a_info = ctx.direct_sparse_a_info
    dyn_slot_id = ctx.dyn_slot_id
    dynk_prologue_detached_outputs = ctx.dynk_prologue_detached_outputs
    edge_sym = ctx.edge_sym
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_weight_map = ctx.fp16_weight_map
    fused_dot_by_reg = ctx.fused_dot_by_reg
    fused_dot_epilogue = ctx.fused_dot_epilogue
    fused_fp16_reg_step = ctx.fused_fp16_reg_step
    inline_mma_absorbed = ctx.inline_mma_absorbed
    inline_mma_budget = ctx.inline_mma_budget
    inline_simt_absorbed = ctx.inline_simt_absorbed
    inline_simt_budget = ctx.inline_simt_budget
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_2_to_f2 = ctx.lowp_2_to_f2
    lowp_f2_to_2 = ctx.lowp_f2_to_2
    lowp_f_to_1 = ctx.lowp_f_to_1
    lowp_ty = ctx.lowp_ty
    lowp_ty2 = ctx.lowp_ty2
    mutable_static_steps = ctx.mutable_static_steps
    nl_receiver_csr_budget = ctx.nl_receiver_csr_budget
    nl_receiver_csr_launches = ctx.nl_receiver_csr_launches
    nl_scatter_by_reg = ctx.nl_scatter_by_reg
    nl_scatter_elided_outputs = ctx.nl_scatter_elided_outputs
    nl_scatter_epilogue = ctx.nl_scatter_epilogue
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    reg_zero_inputs = ctx.reg_zero_inputs
    row_sym = ctx.row_sym
    static_const_values = ctx.static_const_values
    static_offsets = ctx.static_offsets
    struct_sparsity_masks = ctx.struct_sparsity_masks
    support_backing_sources = ctx.support_backing_sources
    support_step_dep_overrides = ctx.support_step_dep_overrides
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    uses_auto_csr = ctx.uses_auto_csr

    def _emit_region_kernel(reg: _NodeLocalRegion) -> tuple[str, str]:
        nonlocal uses_auto_csr, auto_csr_dst_idx_slot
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

        def _match_vec_slice_src(vs: int, target_w: int) -> tuple[int, int, int] | None:
            return _match_vec_slice_src_for_sym(vs, target_w, reg_sym)

        def _collect_vec_slice_inputs(target_w: int) -> dict[int, tuple[int, int, int]]:
            """Collect virtual contiguous-slice steps referenced by ``all_eval_steps``."""
            found_sl: dict[int, tuple[int, int, int]] = {}
            visited_sl: set[int] = set()
            stack_sl = list(all_eval_steps)
            while stack_sl:
                cur_s = stack_sl.pop()
                for ch_s in plan.steps[cur_s].inputs:
                    if ch_s in visited_sl or not plan.steps[ch_s].virtual:
                        continue
                    visited_sl.add(ch_s)
                    m_sl = _match_vec_slice_src(ch_s, target_w)
                    if m_sl is not None:
                        found_sl[ch_s] = m_sl
                    else:
                        stack_sl.append(ch_s)
            return found_sl

        def _vec_in4_load(ch: int, indent: str) -> str:
            sl = dyn_slot_id[ch]
            if ch in fp16_dyn_steps:
                return (
                    f"{indent}const uint2 raw16_s{ch} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl})[idx4]; "
                    f"const float2 f16lo_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.x)); "
                    f"const float2 f16hi_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.y)); "
                    f"const float4 in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y);"
                )
            return f"{indent}const float4 in4_s{ch} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl})[idx4];"

        def _vec_slice_in4_load(
            vs: int, mat_src: int, w_src: int, col_off: int, c4_expr: str, indent: str
        ) -> str:
            sl = dyn_slot_id[mat_src]
            sidx4 = f"(node_i * ({w_src // 4}LL) + ({col_off // 4}LL) + ({c4_expr}))"
            if mat_src in fp16_dyn_steps:
                return (
                    f"{indent}const uint2 raw16_s{vs} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl})[{sidx4}]; "
                    f"const float2 f16lo_s{vs} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs}.x)); "
                    f"const float2 f16hi_s{vs} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs}.y)); "
                    f"const float4 in4_s{vs} = make_float4(f16lo_s{vs}.x, f16lo_s{vs}.y, f16hi_s{vs}.x, f16hi_s{vs}.y);"
                )
            return f"{indent}const float4 in4_s{vs} = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl})[{sidx4}];"

        def _vec_out_stores(indent: str) -> tuple[list[str], list[str]]:
            decls: list[str] = []
            stores: list[str] = []
            for s in live_reg_steps:
                if (
                    s in reg.external_outputs
                    and s not in dynk_prologue_detached_outputs
                    and s in dyn_slot_id
                ):
                    sl = dyn_slot_id[s]
                    if plan.steps[s].node.spec.dtype == "bool":
                        decls.append(
                            f"{indent}uint8_t out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3;"
                        )
                        stores.append(
                            f"{indent}reinterpret_cast<uchar4*>(dyn_arena + dyn_off_{sl})[idx4] = make_uchar4(out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3);"
                        )
                        continue
                    decls.append(
                        f"{indent}float out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3;"
                    )
                    if s in fp16_dyn_steps:
                        stores.append(
                            f"{indent}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_0, out_f4_{sl}_1)); "
                            f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_2, out_f4_{sl}_3)); "
                            f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                            f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl})[idx4] = u; }}"
                        )
                    else:
                        if not (s == fp16_step and fp16_skip_f32):
                            stores.append(
                                f"{indent}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl})[idx4] = make_float4(out_f4_{sl}_0, out_f4_{sl}_1, out_f4_{sl}_2, out_f4_{sl}_3);"
                            )
                        if s == fp16_step:
                            stores.append(
                                f"{indent}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_0, out_f4_{sl}_1)); "
                                f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_f4_{sl}_2, out_f4_{sl}_3)); "
                                f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                f"reinterpret_cast<uint2*>(fp16_out)[idx4] = u; }}"
                            )
            return decls, stores

        def _collect_nonlinear_in4_excluded() -> set[int]:
            """Return external materialized steps reached beneath an index-remapping
            virtual op (``slice``/``concat``/``broadcast``/non-identity ``transpose``)
            so ``in4_steps`` never preloads them at the unshifted ``loc`` coordinate."""
            excl: set[int] = set()
            seen_nl: set[tuple[int, bool]] = set()
            stk_nl: list[tuple[int, bool]] = [(s, False) for s in all_eval_steps]
            while stk_nl:
                cur_n, remapped = stk_nl.pop()
                if (cur_n, remapped) in seen_nl:
                    continue
                seen_nl.add((cur_n, remapped))
                st_n = plan.steps[cur_n]
                op_n = st_n.node.op
                child_remapped = remapped or (
                    op_n in ("slice", "concat", "broadcast", "gather", "indexed_gather")
                )
                if op_n == "transpose" and st_n.inputs:
                    child_remapped = child_remapped or (
                        not _is_order_preserving_transpose(
                            sym_shapes[st_n.inputs[0]], st_n.node.attrs["axes"]
                        )
                    )
                for inp_p, ch_n in enumerate(st_n.inputs):
                    if inp_p == 0 and op_n == "runtime_indexed_select":
                        continue
                    if plan.steps[ch_n].virtual:
                        stk_nl.append((ch_n, child_remapped))
                    elif child_remapped:
                        excl.add(ch_n)
            return excl

        if reg.is_vec_ew and fused_dot_info is not None:
            # 1-warp-per-atom (32 threads/atom, 8 atoms/blk = 256 threads) coalesced float4
            # vec_ew + trailing row dot-product + fused backward + optional scalar epilogue/reduce!
            d_step, x_step, w_step, alpha_f = fused_dot_info
            w = reg.vec_width
            w_off = static_offsets[w_step]
            _nl_in4_excl = _collect_nonlinear_in4_excluded()
            in4_steps = sorted(
                ch
                for ch in ext_in_steps
                if ch not in _nl_in4_excl
                and plan.steps[ch].node.spec.dtype == "float32"
                and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, w)
            )
            in4_loads = [_vec_in4_load(ch, "      ") for ch in in4_steps]
            comps = ("x", "y", "z", "w")
            lanes_body: list[str] = []
            for lane_k in range(4):
                lvars: dict[int, str] = {
                    ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps
                }
                for zs in zero_ins:
                    lvars[zs] = "0.0f"
                lane_tmp = [0]
                lanes_body.append(f"      {{ // float4 lane {lane_k}")
                lanes_body.append(f"        const int loc = base_c + {lane_k};")
                for s in all_eval_steps:
                    pre, val = _emit_step_compute_stmt(
                        s,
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
                        local_vars=lvars,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=lane_tmp,
                    )
                    for pl in pre:
                        lanes_body.append(f"        {pl}")
                    vname = f"reg_s{s}_{lane_k}"
                    s_is_b = plan.steps[s].node.spec.dtype == "bool"
                    v_cty = "bool" if s_is_b else "float"
                    lanes_body.append(f"        const {v_cty} {vname} = {val};")
                    lvars[s] = vname
                    if s == x_step:
                        lanes_body.append(
                            f"        dot_acc = fmaf({vname}, w4.{comps[lane_k]}, dot_acc);"
                        )
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        if s_is_b:
                            lanes_body.append(
                                f"        out_f4_{sl}_{lane_k} = static_cast<uint8_t>({vname} ? 1 : 0);"
                            )
                        else:
                            lanes_body.append(
                                f"        out_f4_{sl}_{lane_k} = {vname};"
                            )
                lanes_body.append("      }")
            out_decls, out_stores = _vec_out_stores("      ")
            scale_expr = "dot_acc" if alpha_f == 1.0 else f"(dot_acc * {alpha_f:.9e}f)"
            if fused_epi_info is not None:
                ea_step_e, tot_step_e = fused_epi_info
                ea_ty = _ctype(plan.steps[ea_step_e].node.spec.dtype)
                pre_ea, val_ea = _emit_step_compute_stmt(
                    ea_step_e,
                    "node_i",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    local_vars={d_step: "dot_val"},
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    tmp_counter=[0],
                )
                ea_pre_str = "\n      ".join(pre_ea)
                ea_store_str = (
                    f"reinterpret_cast<{ea_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[ea_step_e]})[node_i] = ea_val;"
                    if ea_step_e in dyn_slot_id
                    else ""
                )
                if tot_step_e is not None:
                    sm_decl = "  __shared__ double sm_e[8];\n"
                    lane0_body = f"""    if (lane == 0) {{
      const float dot_val = {scale_expr};
      {ea_pre_str}
      const {ea_ty} ea_val = {val_ea};
      {ea_store_str}
      sm_e[warp_in_blk] = static_cast<double>(ea_val);
    }}"""
                    else_inactive = (
                        "  } else if (lane == 0) {\n    sm_e[warp_in_blk] = 0.0;\n  }"
                    )
                    block_reduce_tail = f"""  __syncthreads();
  if (threadIdx.x < 8) {{
    double v = sm_e[threadIdx.x];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) atomicAdd(out_scalar, static_cast<{tot_ty}>(v));
  }}"""
                    pre_launch = f"    {tot_ty}* out_s = {tot_ptr_expr};\n    cudaMemsetAsync(out_s, 0, sizeof({tot_ty}), stream);\n"
                else:
                    sm_decl = ""
                    lane0_body = f"""    if (lane == 0) {{
      const float dot_val = {scale_expr};
      {ea_pre_str}
      const {ea_ty} ea_val = {val_ea};
      {ea_store_str}
    }}"""
                    else_inactive = "  }"
                    block_reduce_tail = ""
                    pre_launch = ""
            else:
                d_sl = dyn_slot_id[d_step]
                sm_decl = ""
                lane0_body = f"    if (lane == 0) {{\n      reinterpret_cast<float*>(dyn_arena + dyn_off_{d_sl})[node_i] = {scale_expr};\n    }}"
                else_inactive = "  }"
                block_reduce_tail = ""
                pre_launch = ""

            ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}{sym_params}) {{
{sm_decl}  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * 8LL + warp_in_blk;
  if (node_i < n_nodes) {{
    const float4* __restrict__ w4_ptr = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);
    float dot_acc = 0.0f;
    for (int c4 = lane; c4 < {w // 4}; c4 += 32) {{
      const int64_t idx4 = node_i * ({w // 4}LL) + c4;
      const int base_c = c4 * 4;
      const float4 w4 = __ldg(w4_ptr + c4);
{chr(10).join(in4_loads)}
{chr(10).join(out_decls)}
{chr(10).join(lanes_body)}
{chr(10).join(out_stores)}
    }}
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot_acc += __shfl_down_sync(0xffffffffu, dot_acc, off);
{lane0_body}
{else_inactive}
{block_reduce_tail}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
{pre_launch}    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 7LL) / 8LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch

        if reg.is_vec_ew:
            # 128-bit float4 register-fused elementwise kernel with vectorized float4/half2
            # loads (including contiguous inner slices such as SwiGLU/gated-activation
            # splits), optional register rematerialization, and optional fused FP16 output!
            w = reg.vec_width
            _nl_in4_excl = _collect_nonlinear_in4_excluded()
            in4_steps = sorted(
                ch
                for ch in ext_in_steps
                if ch not in _nl_in4_excl
                and plan.steps[ch].node.spec.dtype == "float32"
                and _sym_product(sym_shapes[ch]) == SymDim(reg_sym, w)
            )
            vec_slice_map = _collect_vec_slice_inputs(w)
            in4_loads = [_vec_in4_load(ch, "  ") for ch in in4_steps]
            for vs_k in sorted(vec_slice_map):
                ms_v, ws_v, co_v = vec_slice_map[vs_k]
                in4_loads.append(
                    _vec_slice_in4_load(vs_k, ms_v, ws_v, co_v, "c4", "  ")
                )
            comps = ("x", "y", "z", "w")
            lanes_body = []
            for lane_k in range(4):
                lvars = {ch: f"in4_s{ch}.{comps[lane_k]}" for ch in in4_steps}
                for vs_k in sorted(vec_slice_map):
                    lvars[vs_k] = f"in4_s{vs_k}.{comps[lane_k]}"
                for zs in zero_ins:
                    lvars[zs] = "0.0f"
                lane_tmp = [0]
                lanes_body.append(f"  {{ // float4 lane {lane_k}")
                lanes_body.append(f"    const int loc = base_c + {lane_k};")
                for s in all_eval_steps:
                    pre, val = _emit_step_compute_stmt(
                        s,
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
                        local_vars=lvars,
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=lane_tmp,
                    )
                    for pl in pre:
                        lanes_body.append(f"    {pl}")
                    vname = f"reg_s{s}_{lane_k}"
                    s_is_b = plan.steps[s].node.spec.dtype == "bool"
                    v_cty = "bool" if s_is_b else "float"
                    lanes_body.append(f"    const {v_cty} {vname} = {val};")
                    lvars[s] = vname
                    if s in reg.external_outputs and s in dyn_slot_id:
                        sl = dyn_slot_id[s]
                        if s_is_b:
                            lanes_body.append(
                                f"    out_f4_{sl}_{lane_k} = static_cast<uint8_t>({vname} ? 1 : 0);"
                            )
                        else:
                            lanes_body.append(f"    out_f4_{sl}_{lane_k} = {vname};")
                lanes_body.append("  }")
            out_decls, out_stores = _vec_out_stores("  ")
            ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}{sym_params}) {{
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = n_nodes * ({w // 4}LL);
  if (idx4 >= total4) return;
  const int64_t node_i = idx4 / ({w // 4}LL);
  const int c4 = static_cast<int>(idx4 % ({w // 4}LL));
  const int base_c = c4 * 4;
{chr(10).join(in4_loads)}
{chr(10).join(out_decls)}
{chr(10).join(lanes_body)}
{chr(10).join(out_stores)}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total4 = n_nodes * {w // 4}LL;
      const int blocks = static_cast<int>((total4 + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch

        # Warp-cooperative SMEM kernel with constant-bank parameter offsets (up to 48
        # slots = 384 B in CUDA's 4 KB parameter bank, avoiding repeated L1TEX pointer
        # chasing on ctx->d_dyn_offsets), zero-SMEM transpose/scatter_add inlining,
        # warp-parallel scalar reduce, and NodeWidth=8/16/32.
        use_offs_ptr = len(sorted_slots) > 48
        smem_slot_params = (
            ", const size_t* __restrict__ dyn_offs" if use_offs_ptr else slot_params
        )
        smem_slot_args = ", ctx->d_dyn_offsets" if use_offs_ptr else slot_args
        if use_offs_ptr and fused_fp16_info is not None:
            smem_slot_params += f", {lowp_ty}* __restrict__ fp16_out"
            smem_slot_args += f", reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"

        # Hoist dyn_offs[] into uniform registers ONCE at kernel entry only when using
        # the global pointer path for <= 12 slots; constant-bank args need no hoisting.
        eff_use_offs_ptr = bool(use_offs_ptr and len(sorted_slots) > 12)
        hoisted_offs = (
            "".join(
                f"  const size_t dyn_off_{sl} = __ldg(dyn_offs + {sl});\n"
                for sl in sorted_slots
            )
            if (use_offs_ptr and not eff_use_offs_ptr)
            else ""
        )
        active_eval_steps = [
            s
            for s in all_eval_steps
            if s not in reg.smem_aliases and s not in reg.smem_inlines
        ]
        # Prune dead internal/rematerialized steps inside the region that do not
        # feed any live external output (or fused epilogue), saving SMEM and ALU.
        _nl_remat_set = frozenset(reg.remat_steps)
        _nl_eval_set = set(all_eval_steps)
        _nl_live_roots: list[int] = [
            s
            for s in all_eval_steps
            if (
                s not in _nl_remat_set
                and s in reg.external_outputs
                and s in dyn_slot_id
            )
        ]
        if reg.region_id in fused_dot_epilogue:
            _nl_live_roots.append(fused_dot_epilogue[reg.region_id][0])
        if fused_fp16_info is not None:
            _nl_live_roots.append(fused_fp16_info[0])
        for _u_sc_lr, _, _, _, _ in reg_scatters:
            _nl_live_roots.append(_u_sc_lr)
        _al_target_map = dict(reg.smem_alias_targets)

        def _nl_alias_target(al_s: int) -> int | None:
            if al_s in _al_target_map:
                return _al_target_map[al_s]
            return plan.steps[al_s].inputs[0] if plan.steps[al_s].inputs else None

        if _nl_live_roots:
            _nl_live: set[int] = set()
            _nl_stk = list(_nl_live_roots)
            while _nl_stk:
                _u = _nl_stk.pop()
                if _u in _nl_live:
                    continue
                _nl_live.add(_u)
                if _u in _al_target_map:
                    _tgt_u = _al_target_map[_u]
                    if _tgt_u not in _nl_live:
                        _nl_stk.append(_tgt_u)
                    continue
                for _ch in support_step_dep_overrides.get(_u, plan.steps[_u].inputs):
                    if _ch not in _nl_live and (
                        _ch in _nl_eval_set
                        or plan.steps[_ch].virtual
                        or _ch in reg.smem_inlines
                        or _ch in reg.smem_aliases
                    ):
                        _nl_stk.append(_ch)
            active_eval_steps = [s for s in active_eval_steps if s in _nl_live]

        # 1-thread-per-row (kNodeW=1) register-resident fast path for scalar-dominated
        # regions (e.g., E-axis radial/bond-order/spherical-harmonic chains where
        # kNodeW=8/32 leaves 87%-97% of lanes idle on width-1 steps, serializes wide
        # concat branches across lanes, and pays __syncwarp).
        # Pack live intermediates (including rematerialized steps) with 1-float alignment
        # and unroll inner<=64 loops so NVCC constant-folds concat branches and promotes
        # sm_node[] into coalesced per-thread registers with 0 shared memory and 0 barriers.
        remat_step_set = frozenset(reg.remat_steps)
        if (
            active_eval_steps
            and not zero_ins
            and reg.region_id not in fused_dot_epilogue
            and not reg_scatters
        ):
            s_offs, s_floats, s_aliases, s_inlines = _pack_smem_intervals(
                list(all_eval_steps),
                plan,
                sym_shapes,
                reg.external_outputs,
                align=1,
                step_dep_overrides=support_step_dep_overrides or None,
                no_inline_steps=support_backing_sources,
            )
            s_active = [
                s for s in all_eval_steps if s not in s_aliases and s not in s_inlines
            ]
            has_heavy_op = any(
                plan.steps[s].node.op == "einsum"
                or (
                    plan.steps[s].node.op == "reduce"
                    and int(_sym_product(sym_shapes[plan.steps[s].inputs[0]]).factor)
                    > 64
                )
                for s in s_active
            )
            s_widths = [int(_sym_product(sym_shapes[s]).factor) for s in s_active]
            s_max_w = max(s_widths, default=0)
            s_stored_max_w = max(
                (
                    int(_sym_product(sym_shapes[s]).factor)
                    for s in s_active
                    if s in s_offs
                ),
                default=0,
            )
            # Detect wide external float32 or BF16/FP16 outputs (8 <= inner <= 64)
            # that can be staged sequentially through a bank-conflict-free per-warp
            # SMEM tile for 100% coalesced stores instead of stride-inner writes.
            tiled_store_steps: set[int] = set()
            max_tiled_w = 0
            cand_tiled = [
                (s, int(_sym_product(sym_shapes[s]).factor))
                for s in s_active
                if 8 <= int(_sym_product(sym_shapes[s]).factor) <= 64
                and s not in remat_step_set
                and s in reg.external_outputs
                and s in dyn_slot_id
                and s != fp16_step
                and plan.steps[s].node.spec.dtype == "float32"
            ]
            if (
                cand_tiled
                and len(cand_tiled) <= 4
                and sum(w_t for _, w_t in cand_tiled) <= 64
            ):
                for s_t, w_t in cand_tiled:
                    tiled_store_steps.add(s_t)
                    max_tiled_w = max(max_tiled_w, w_t)
            s_eval_set = frozenset(all_eval_steps)
            # Reject 1-thread-per-row when it would issue uncoalesced wide (>=16) HBM
            # loads or untiled wide HBM stores, or when every active step already has
            # width >= 8 (where kNodeW=8/16 achieves 100% lane utilization and
            # coalesced memory transactions without SMEM staging).
            has_wide_ext_read = any(
                inp not in s_eval_set
                and inp in dyn_slot_id
                and int(_sym_product(sym_shapes[inp]).factor) >= 16
                for s in s_active
                for inp in plan.steps[s].inputs
            )
            has_narrow_step = any(w < 8 for w in s_widths)
            untiled_store_widths = [
                int(_sym_product(sym_shapes[s]).factor)
                for s in s_active
                if s not in remat_step_set
                and s in reg.external_outputs
                and s in dyn_slot_id
                and s not in tiled_store_steps
            ]
            has_untiled_wide_store = any(w > 16 for w in untiled_store_widths) or (
                any(w >= 8 for w in untiled_store_widths)
                and sum(untiled_store_widths) > 32
            )
            is_scalar_dominated = s_max_w <= 16 or (
                len(s_widths) > 0 and sum(s_widths) <= 8 * len(s_widths)
            )
            use_scalar_row = (
                (not has_heavy_op)
                and has_narrow_step
                and (not has_wide_ext_read)
                and (not has_untiled_wide_store)
                and is_scalar_dominated
                and s_stored_max_w <= 32
                and s_max_w <= 64
                and s_floats <= 64
            )
            if use_scalar_row:
                blk_thr = 256 if s_floats <= 32 else 128
                # Avoid burning 100+ registers hoisting dyn_offs[] when a region touches
                # many slots; __ldg(dyn_offs + sl) hits L1 read-only cache in 1 cycle.
                s_use_offs_ptr = eff_use_offs_ptr
                s_hoisted_offs = "" if s_use_offs_ptr else hoisted_offs
                if tiled_store_steps:
                    blk_thr = 128  # 4 warps * 32 * 65 * 4 B = 33.2 KB <= 48 KB SMEM
                has_tiled = bool(tiled_store_steps)
                tile_stride = (
                    (max_tiled_w + 1) if (max_tiled_w % 2 == 0) else max_tiled_w
                )
                s_body: list[str] = []
                for s in s_active:
                    inner = int(_sym_product(sym_shapes[s]).factor)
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
                        smem_offsets=s_offs,
                        node_var="node_i",
                        node_sym=reg_sym,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=s_use_offs_ptr,
                        smem_inlines=s_inlines,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                    )
                    stores: list[str] = []
                    s_is_b_sc = plan.steps[s].node.spec.dtype == "bool"
                    if s in s_offs:
                        stores.append(
                            f"sm_node[{s_offs[s]} + j] = ({'val_s ? 1.0f : 0.0f' if s_is_b_sc else 'val_s'});"
                        )
                    is_tiled_s = s in tiled_store_steps
                    if is_tiled_s:
                        stores.append("sm_out_tile[warp_id][lane][j] = val_s;")
                    elif (
                        s not in remat_step_set
                        and s in reg.external_outputs
                        and s in dyn_slot_id
                    ):
                        sl = dyn_slot_id[s]
                        off_e = (
                            f"__ldg(dyn_offs + {sl})"
                            if s_use_offs_ptr
                            else f"dyn_off_{sl}"
                        )
                        if s_is_b_sc:
                            stores.append(
                                f"reinterpret_cast<uint8_t*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = static_cast<uint8_t>(val_s ? 1 : 0);"
                            )
                        else:
                            if not (s == fp16_step and fp16_skip_f32):
                                if s in fp16_dyn_steps:
                                    stores.append(
                                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                                    )
                                else:
                                    stores.append(
                                        f"reinterpret_cast<float*>(dyn_arena + {off_e})[static_cast<size_t>(node_i) * {inner}ULL + j] = val_s;"
                                    )
                            if s == fp16_step:
                                stores.append(
                                    f"fp16_out[static_cast<size_t>(node_i) * {inner}ULL + j] = {lowp_f_to_1}(val_s);"
                                )
                    v_cty_sc = "bool" if s_is_b_sc else "float"
                    inner_block = "\n    ".join(
                        [*pre, f"const {v_cty_sc} val_s = {val};", *stores]
                    )
                    if inner == 1:
                        step_code = (
                            f"  {{\n"
                            f"    const unsigned int j = 0u;\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    elif inner <= 64:
                        step_code = (
                            f"#pragma unroll\n"
                            f"  for (unsigned int j = 0u; j < {inner}u; ++j) {{\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    else:
                        step_code = (
                            f"  for (unsigned int j = 0u; j < {inner}u; ++j) {{\n"
                            f"    {inner_block}\n"
                            f"  }}"
                        )
                    if has_tiled:
                        s_body.append(f"  if (active) {{\n{step_code}\n  }}")
                        if is_tiled_s:
                            sl = dyn_slot_id[s]
                            off_e = (
                                f"__ldg(dyn_offs + {sl})"
                                if s_use_offs_ptr
                                else f"dyn_off_{sl}"
                            )
                            if s in fp16_dyn_steps:
                                out_cast_t = f"{lowp_ty}* __restrict__ out_p = reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_e}) + static_cast<size_t>(warp_base) * {inner}ULL;"
                                out_wr_t = f"out_p[t] = {lowp_f_to_1}(sm_out_tile[warp_id][r][c]);"
                            else:
                                out_cast_t = f"float* __restrict__ out_p = reinterpret_cast<float*>(dyn_arena + {off_e}) + static_cast<size_t>(warp_base) * {inner}ULL;"
                                out_wr_t = "out_p[t] = sm_out_tile[warp_id][r][c];"
                            s_body.append(
                                f"  __syncwarp(0xffffffffu);\n"
                                f"  {{\n"
                                f"    {out_cast_t}\n"
                                f"    const int tot_t = n_valid * {inner};\n"
                                f"    for (int t = lane; t < tot_t; t += 32) {{\n"
                                f"      const int r = t / {inner};\n"
                                f"      const int c = t - r * {inner};\n"
                                f"      {out_wr_t}\n"
                                f"    }}\n"
                                f"  }}\n"
                                f"  __syncwarp(0xffffffffu);"
                            )
                    else:
                        s_body.append(step_code)
                local_sm_decl = (
                    f"  float sm_node[{s_floats}];\n" if s_floats > 0 else ""
                )
                if has_tiled:
                    tile_decl = f"  __shared__ float sm_out_tile[{blk_thr // 32}][32][{tile_stride}];\n"
                    hdr_idx = (
                        "  const int64_t warp_base = static_cast<int64_t>(blockIdx.x) * blockDim.x + static_cast<int64_t>(threadIdx.x & ~31);\n"
                        "  if (warp_base >= n_nodes) return;\n"
                        "  const int lane = threadIdx.x & 31;\n"
                        "  const int warp_id = threadIdx.x >> 5;\n"
                        "  const int64_t node_i = warp_base + lane;\n"
                        "  const bool active = (node_i < n_nodes);\n"
                        "  const int n_valid = static_cast<int>((n_nodes - warp_base) < 32LL ? (n_nodes - warp_base) : 32LL);\n"
                    )
                else:
                    tile_decl = ""
                    hdr_idx = (
                        "  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        "  if (node_i >= n_nodes) return;\n"
                    )
                ksrc = f"""
__global__ void __launch_bounds__({blk_thr}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{tile_decl}{hdr_idx}{s_hoisted_offs}{local_sm_decl}{chr(10).join(s_body)}
}}
"""
                launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {blk_thr - 1}LL) / {blk_thr}LL);
      {kname}<<<blocks, {blk_thr}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                return ksrc, launch

        # Zero-SMEM lane-private register kernel for multi-width pointwise regions
        # (e.g., gated activation backward slicing width 2*W -> W and concatenating
        # width W + W -> 2*W) where every internal step has width == lane_w or 1
        # and zero cross-lane reductions/contractions exist. Eliminates 10-15 KB
        # SMEM allocation, __syncwarp barriers, and repeated global input reloads.
        _LANE_REG_POINTWISE_OPS = frozenset(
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
        if (
            active_eval_steps
            and not zero_ins
            and reg.region_id not in fused_dot_epilogue
            and not reg_scatters
            and fused_fp16_info is None
            and all(plan.steps[s].node.spec.dtype == "float32" for s in all_eval_steps)
        ):
            all_eval_set_lr = set(all_eval_steps)
            lr_widths = [
                int(_sym_product(sym_shapes[s]).factor)
                for s in active_eval_steps
                if plan.steps[s].node.op != "concat"
            ]
            cand_w_set = {w for w in lr_widths if w > 1}
            is_multi_w_lr = len(cand_w_set) > 1
            if len(cand_w_set) == 1:
                lane_w_lr = next(iter(cand_w_set))
                can_lane_reg = 8 <= lane_w_lr <= 128
            elif (
                2 <= len(cand_w_set) <= 4
                and not eff_use_offs_ptr
                and all(w % 4 == 0 for w in cand_w_set)
            ):
                # Multi-width zero-SMEM float4/uint2 fast path: when every non-scalar
                # step has width a multiple of 4 <= 128 and no cross-width indexing
                # occurs between distinct widths, launch at max(cand_w_set)//4 threads/node
                # and guard narrower widths with `if (c4 < w4)`.
                lane_w_lr = max(cand_w_set)
                can_lane_reg = 8 <= lane_w_lr <= 128
            else:
                lane_w_lr = 0
                can_lane_reg = False
            lr_concat_outputs: dict[int, tuple[int, ...]] = {}
            lr_concat_seg_w: dict[int, int] = {}

            def _lane_reg_virtual_ok(root_s: int, expected_w: int) -> bool:
                for d_lr in (root_s, *_collect_virtual_deps(plan, root_s)):
                    st_d = plan.steps[d_lr]
                    op_d = st_d.node.op
                    if op_d in _LANE_REG_POINTWISE_OPS:
                        for ch_d in st_d.inputs:
                            if ch_d in all_eval_set_lr or (
                                is_multi_w_lr
                                and ch_d in ext_in_steps
                                and _sym_product(sym_shapes[ch_d]).sym == reg_sym
                            ):
                                w_ch_d = int(_sym_product(sym_shapes[ch_d]).factor)
                                if w_ch_d not in (1, expected_w):
                                    return False
                        continue
                    if op_d in ("reshape", "broadcast"):
                        for ch_d in st_d.inputs:
                            if (
                                ch_d in all_eval_set_lr
                                or (
                                    is_multi_w_lr
                                    and ch_d in ext_in_steps
                                    and _sym_product(sym_shapes[ch_d]).sym == reg_sym
                                )
                            ) and int(_sym_product(sym_shapes[ch_d]).factor) not in (
                                1,
                                expected_w,
                            ):
                                return False
                        continue
                    if op_d == "slice":
                        # Slicing an external tensor along inner axes is lane-private
                        # (each lane j reads start + j); disallow slicing internal steps
                        # whose values only live in lane-private registers.
                        if st_d.inputs[0] in all_eval_set_lr:
                            return False
                        if is_multi_w_lr and int(
                            _sym_product(sym_shapes[d_lr]).factor
                        ) not in (1, expected_w):
                            return False
                        continue
                    if op_d == "runtime_indexed_select":
                        if st_d.inputs[0] in all_eval_set_lr:
                            return False
                        continue
                    return False
                return True

            if can_lane_reg:
                for s in all_eval_steps:
                    st_s = plan.steps[s]
                    op_s = st_s.node.op
                    w_s = int(_sym_product(sym_shapes[s]).factor)
                    if op_s == "concat":
                        ax_c = int(st_s.node.attrs.get("axis", -1))
                        ndim_c = len(sym_shapes[s])
                        if ax_c < 0:
                            ax_c += ndim_c
                        seg_ws_c = {
                            int(_sym_product(sym_shapes[c]).factor) for c in st_s.inputs
                        }
                        seg_w_c = next(iter(seg_ws_c)) if len(seg_ws_c) == 1 else 0
                        if (
                            s in reg.external_outputs
                            and s not in remat_step_set
                            and s in dyn_slot_id
                            and ax_c >= 1
                            and seg_w_c in cand_w_set
                            and (not is_multi_w_lr or seg_w_c % 4 == 0)
                            and all(
                                (
                                    c in all_eval_set_lr
                                    or (not plan.steps[c].virtual and c in dyn_slot_id)
                                    or (
                                        plan.steps[c].virtual
                                        and _lane_reg_virtual_ok(c, seg_w_c)
                                    )
                                )
                                for c in st_s.inputs
                            )
                            and all(
                                cons not in all_eval_set_lr for cons in all_consumers[s]
                            )
                        ):
                            lr_concat_outputs[s] = tuple(st_s.inputs)
                            lr_concat_seg_w[s] = seg_w_c
                            continue
                        can_lane_reg = False
                        break
                    if w_s != 1 and w_s not in cand_w_set:
                        can_lane_reg = False
                        break
                    if not _lane_reg_virtual_ok(s, lane_w_lr if w_s == 1 else w_s):
                        can_lane_reg = False
                        break
            if can_lane_reg and lane_w_lr > 0:
                lr_use_offs_ptr = eff_use_offs_ptr
                lr_hoisted_offs = "" if lr_use_offs_ptr else hoisted_offs
                # Vectorized 4-element-per-thread path (float4 / uint2) when lane_w_lr
                # is a multiple of 4: slashes thread count by 4x, coalesces sliced 2*W
                # BF16/FP32 loads (e.g. SwiGLU / gated-activation backward) into single
                # uint2/float4 loads with automatic CSE, and vectorizes concat stores!
                if lane_w_lr % 4 == 0 and not lr_use_offs_ptr:
                    w4_lr = lane_w_lr // 4
                    in4_lr_steps = sorted(
                        ch
                        for ch in ext_in_steps
                        if plan.steps[ch].node.spec.dtype == "float32"
                        and _sym_product(sym_shapes[ch]).sym == reg_sym
                        and int(_sym_product(sym_shapes[ch]).factor) in cand_w_set
                    )
                    slice_lr_map: dict[int, tuple[int, int, int, int]] = {}
                    for tw_sl in sorted(cand_w_set):
                        for vs_k, (ms_v, ws_v, co_v) in _collect_vec_slice_inputs(
                            tw_sl
                        ).items():
                            slice_lr_map[vs_k] = (ms_v, ws_v, co_v, tw_sl)
                    lr4_loads: list[str] = []
                    for ch in in4_lr_steps:
                        w_ch_lr = int(_sym_product(sym_shapes[ch]).factor)
                        if w_ch_lr == lane_w_lr:
                            lr4_loads.append(_vec_in4_load(ch, "  "))
                        else:
                            sl_ch = dyn_slot_id[ch]
                            w4_ch = w_ch_lr // 4
                            idx_ch = f"(node_i * ({w4_ch}LL) + c4)"
                            if ch in fp16_dyn_steps:
                                lr4_loads.append(
                                    f"  float4 in4_s{ch} = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
                                    f"  if (c4 < {w4_ch}) {{ const uint2 raw16_s{ch} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ch})[{idx_ch}]; "
                                    f"const float2 f16lo_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.x)); "
                                    f"const float2 f16hi_s{ch} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{ch}.y)); "
                                    f"in4_s{ch} = make_float4(f16lo_s{ch}.x, f16lo_s{ch}.y, f16hi_s{ch}.x, f16hi_s{ch}.y); }}"
                                )
                            else:
                                lr4_loads.append(
                                    f"  float4 in4_s{ch} = (c4 < {w4_ch}) ? reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ch})[{idx_ch}] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                                )
                    for vs_k in sorted(slice_lr_map):
                        ms_v, ws_v, co_v, tw_v = slice_lr_map[vs_k]
                        if tw_v == lane_w_lr:
                            lr4_loads.append(
                                _vec_slice_in4_load(vs_k, ms_v, ws_v, co_v, "c4", "  ")
                            )
                        else:
                            sl_ms = dyn_slot_id[ms_v]
                            w4_v = tw_v // 4
                            sidx4 = f"(node_i * ({ws_v // 4}LL) + ({co_v // 4}LL) + c4)"
                            if ms_v in fp16_dyn_steps:
                                lr4_loads.append(
                                    f"  float4 in4_s{vs_k} = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
                                    f"  if (c4 < {w4_v}) {{ const uint2 raw16_s{vs_k} = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{sl_ms})[{sidx4}]; "
                                    f"const float2 f16lo_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.x)); "
                                    f"const float2 f16hi_s{vs_k} = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw16_s{vs_k}.y)); "
                                    f"in4_s{vs_k} = make_float4(f16lo_s{vs_k}.x, f16lo_s{vs_k}.y, f16hi_s{vs_k}.x, f16hi_s{vs_k}.y); }}"
                                )
                            else:
                                lr4_loads.append(
                                    f"  float4 in4_s{vs_k} = (c4 < {w4_v}) ? reinterpret_cast<const float4*>(dyn_arena + dyn_off_{sl_ms})[{sidx4}] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                                )
                    lr4_out_decls: list[str] = []
                    lr4_out_stores: list[str] = []
                    lr4_concat_segs: list[tuple[int, int, int, int]] = []
                    for s in all_eval_steps:
                        if s in lr_concat_outputs:
                            sl_c = dyn_slot_id[s]
                            tot_w_c = int(_sym_product(sym_shapes[s]).factor)
                            tot_w4_c = tot_w_c // 4
                            seg_w_c = lr_concat_seg_w[s]
                            seg_w4_c = seg_w_c // 4
                            guard_c = (
                                f"if (c4 < {seg_w4_c}) " if seg_w_c < lane_w_lr else ""
                            )
                            for seg_i, ch_c in enumerate(lr_concat_outputs[s]):
                                lr4_concat_segs.append((s, seg_i, ch_c, tot_w4_c))
                                lr4_out_decls.append(
                                    f"  float out_c_{s}_{seg_i}_0 = 0.0f, out_c_{s}_{seg_i}_1 = 0.0f, out_c_{s}_{seg_i}_2 = 0.0f, out_c_{s}_{seg_i}_3 = 0.0f;"
                                )
                                cidx4 = f"(node_i * ({tot_w4_c}LL) + ({seg_i * seg_w4_c}LL) + c4)"
                                if s in fp16_dyn_steps:
                                    lr4_out_stores.append(
                                        f"  {guard_c}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_c_{s}_{seg_i}_0, out_c_{s}_{seg_i}_1)); "
                                        f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_c_{s}_{seg_i}_2, out_c_{s}_{seg_i}_3)); "
                                        f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                        f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl_c})[{cidx4}] = u; }}"
                                    )
                                else:
                                    lr4_out_stores.append(
                                        f"  {guard_c}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl_c})[{cidx4}] = "
                                        f"make_float4(out_c_{s}_{seg_i}_0, out_c_{s}_{seg_i}_1, out_c_{s}_{seg_i}_2, out_c_{s}_{seg_i}_3);"
                                    )
                        elif (
                            s not in remat_step_set
                            and s in reg.external_outputs
                            and s in dyn_slot_id
                        ):
                            w_s = int(_sym_product(sym_shapes[s]).factor)
                            sl_o = dyn_slot_id[s]
                            if w_s == 1:
                                lr4_out_decls.append(f"  float out_s1_{sl_o} = 0.0f;")
                                if s in fp16_dyn_steps:
                                    lr4_out_stores.append(
                                        f"  if (c4 == 0) reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{sl_o})[node_i] = {lowp_f_to_1}(out_s1_{sl_o});"
                                    )
                                else:
                                    lr4_out_stores.append(
                                        f"  if (c4 == 0) reinterpret_cast<float*>(dyn_arena + dyn_off_{sl_o})[node_i] = out_s1_{sl_o};"
                                    )
                            else:
                                lr4_out_decls.append(
                                    f"  float out_f4_{sl_o}_0 = 0.0f, out_f4_{sl_o}_1 = 0.0f, out_f4_{sl_o}_2 = 0.0f, out_f4_{sl_o}_3 = 0.0f;"
                                )
                                w4_s = w_s // 4
                                oidx4 = (
                                    "idx4"
                                    if w_s == lane_w_lr
                                    else f"(node_i * ({w4_s}LL) + c4)"
                                )
                                guard_o = (
                                    f"if (c4 < {w4_s}) " if w_s < lane_w_lr else ""
                                )
                                if s in fp16_dyn_steps:
                                    lr4_out_stores.append(
                                        f"  {guard_o}{{ {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(out_f4_{sl_o}_0, out_f4_{sl_o}_1)); "
                                        f"{lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(out_f4_{sl_o}_2, out_f4_{sl_o}_3)); "
                                        f"uint2 u; u.x = *reinterpret_cast<const uint32_t*>(&h0); u.y = *reinterpret_cast<const uint32_t*>(&h1); "
                                        f"reinterpret_cast<uint2*>(dyn_arena + dyn_off_{sl_o})[{oidx4}] = u; }}"
                                    )
                                else:
                                    lr4_out_stores.append(
                                        f"  {guard_o}reinterpret_cast<float4*>(dyn_arena + dyn_off_{sl_o})[{oidx4}] = "
                                        f"make_float4(out_f4_{sl_o}_0, out_f4_{sl_o}_1, out_f4_{sl_o}_2, out_f4_{sl_o}_3);"
                                    )
                    comps_lr = ("x", "y", "z", "w")
                    lr4_lanes: list[str] = []
                    for lane_k in range(4):
                        lvars_k: dict[int, str] = {
                            ch: f"in4_s{ch}.{comps_lr[lane_k]}" for ch in in4_lr_steps
                        }
                        for vs_k in sorted(slice_lr_map):
                            lvars_k[vs_k] = f"in4_s{vs_k}.{comps_lr[lane_k]}"
                        for zs in zero_ins:
                            lvars_k[zs] = "0.0f"
                        lane_tmp_k = [0]
                        lr4_lanes.append(f"  {{ // float4 lane {lane_k}")
                        lr4_lanes.append(
                            f"    const unsigned int loc = static_cast<unsigned int>(base_c + {lane_k});"
                        )
                        for s in all_eval_steps:
                            if s in lr_concat_outputs:
                                seg_w_c = lr_concat_seg_w[s]
                                narrow_c = seg_w_c < lane_w_lr
                                if narrow_c:
                                    lr4_lanes.append(f"    if (c4 < {seg_w_c // 4}) {{")
                                pad_c = "      " if narrow_c else "    "
                                for seg_i, ch_c in enumerate(lr_concat_outputs[s]):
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
                                            lr4_lanes.append(f"{pad_c}{pl}")
                                    else:
                                        sl_ch = dyn_slot_id[ch_c]
                                        if ch_c in fp16_dyn_steps:
                                            v_c = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {seg_w_c}ULL + loc))"
                                        else:
                                            v_c = f"__ldg(reinterpret_cast<const float*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {seg_w_c}ULL + loc)"
                                    lr4_lanes.append(
                                        f"{pad_c}out_c_{s}_{seg_i}_{lane_k} = {v_c};"
                                    )
                                if narrow_c:
                                    lr4_lanes.append("    }")
                                continue
                            w_s = int(_sym_product(sym_shapes[s]).factor)
                            pre_lr, val_lr = _emit_step_compute_stmt(
                                s,
                                "0u" if w_s == 1 else "loc",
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
                            vname_k = f"reg_s{s}_{lane_k}"
                            narrow_s = 1 < w_s < lane_w_lr
                            if narrow_s:
                                lr4_lanes.append(f"    float {vname_k} = 0.0f;")
                                lr4_lanes.append(f"    if (c4 < {w_s // 4}) {{")
                                for pl in pre_lr:
                                    lr4_lanes.append(f"      {pl}")
                                lr4_lanes.append(f"      {vname_k} = {val_lr};")
                                lr4_lanes.append("    }")
                            else:
                                for pl in pre_lr:
                                    lr4_lanes.append(f"    {pl}")
                                lr4_lanes.append(
                                    f"    const float {vname_k} = {val_lr};"
                                )
                            lvars_k[s] = vname_k
                            if (
                                s not in remat_step_set
                                and s in reg.external_outputs
                                and s in dyn_slot_id
                            ):
                                sl_o = dyn_slot_id[s]
                                if w_s == 1:
                                    if lane_k == 0:
                                        lr4_lanes.append(
                                            f"    out_s1_{sl_o} = {vname_k};"
                                        )
                                else:
                                    lr4_lanes.append(
                                        f"    out_f4_{sl_o}_{lane_k} = {vname_k};"
                                    )
                        lr4_lanes.append("  }")
                    if (w4_lr & (w4_lr - 1)) == 0:
                        sh_w4 = w4_lr.bit_length() - 1
                        idx_hdr_lr4 = (
                            f"  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            f"  const int64_t total4 = n_nodes << {sh_w4};\n"
                            f"  if (idx4 >= total4) return;\n"
                            f"  const int64_t node_i = idx4 >> {sh_w4};\n"
                            f"  const int c4 = static_cast<int>(idx4 & {w4_lr - 1}LL);\n"
                            f"  const int base_c = c4 * 4;\n"
                        )
                    else:
                        idx_hdr_lr4 = (
                            f"  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                            f"  const int64_t total4 = n_nodes * ({w4_lr}LL);\n"
                            f"  if (idx4 >= total4) return;\n"
                            f"  const int64_t node_i = idx4 / ({w4_lr}LL);\n"
                            f"  const int c4 = static_cast<int>(idx4 - node_i * ({w4_lr}LL));\n"
                            f"  const int base_c = c4 * 4;\n"
                        )
                    ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{idx_hdr_lr4}{lr_hoisted_offs}{chr(10).join(lr4_loads)}
{chr(10).join(lr4_out_decls)}
{chr(10).join(lr4_lanes)}
{chr(10).join(lr4_out_stores)}
}}
"""
                    launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total4 = n_nodes * ({w4_lr}LL);
      const int blocks = static_cast<int>((total4 + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                    return ksrc, launch
                lvars_lr: dict[int, str] = {}
                lr_body: list[str] = []
                lr_tmp = [0]
                for s in all_eval_steps:
                    if s in lr_concat_outputs:
                        sl_c = dyn_slot_id[s]
                        off_c = (
                            f"__ldg(dyn_offs + {sl_c})"
                            if lr_use_offs_ptr
                            else f"dyn_off_{sl_c}"
                        )
                        tot_w_c = int(_sym_product(sym_shapes[s]).factor)
                        for seg_i, ch_c in enumerate(lr_concat_outputs[s]):
                            if ch_c in lvars_lr:
                                v_c = lvars_lr[ch_c]
                            elif plan.steps[ch_c].virtual:
                                pre_cc, v_c = _emit_step_compute_stmt(
                                    ch_c,
                                    "j",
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
                                    local_vars=lvars_lr,
                                    node_invariant_widths=node_invariant_widths,
                                    use_dyn_offs_ptr=lr_use_offs_ptr,
                                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                                    lowp_is_bf16=use_bf16_gemm,
                                    tmp_counter=lr_tmp,
                                )
                                for pl in pre_cc:
                                    lr_body.append(f"  {pl}")
                            else:
                                sl_ch = dyn_slot_id[ch_c]
                                off_ch = (
                                    f"__ldg(dyn_offs + {sl_ch})"
                                    if lr_use_offs_ptr
                                    else f"dyn_off_{sl_ch}"
                                )
                                if ch_c in fp16_dyn_steps:
                                    v_c = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_ch}) + static_cast<size_t>(node_i) * {lane_w_lr}ULL + j))"
                                else:
                                    v_c = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_ch}) + static_cast<size_t>(node_i) * {lane_w_lr}ULL + j)"
                            col_off = (
                                f"{seg_i * lane_w_lr}ULL + j" if seg_i > 0 else "j"
                            )
                            if s in fp16_dyn_steps:
                                lr_body.append(
                                    f"  reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_c})[static_cast<size_t>(node_i) * {tot_w_c}ULL + {col_off}] = {lowp_f_to_1}({v_c});"
                                )
                            else:
                                lr_body.append(
                                    f"  reinterpret_cast<float*>(dyn_arena + {off_c})[static_cast<size_t>(node_i) * {tot_w_c}ULL + {col_off}] = {v_c};"
                                )
                        continue
                    w_s = int(_sym_product(sym_shapes[s]).factor)
                    pre_lr, val_lr = _emit_step_compute_stmt(
                        s,
                        "0u" if w_s == 1 else "j",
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
                        local_vars=lvars_lr,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=lr_use_offs_ptr,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=lr_tmp,
                    )
                    for pl in pre_lr:
                        lr_body.append(f"  {pl}")
                    vname_lr = f"reg_s{s}"
                    lr_body.append(f"  const float {vname_lr} = {val_lr};")
                    lvars_lr[s] = vname_lr
                    if (
                        s not in remat_step_set
                        and s in reg.external_outputs
                        and s in dyn_slot_id
                    ):
                        sl_o = dyn_slot_id[s]
                        off_o = (
                            f"__ldg(dyn_offs + {sl_o})"
                            if lr_use_offs_ptr
                            else f"dyn_off_{sl_o}"
                        )
                        if w_s == 1:
                            if s in fp16_dyn_steps:
                                lr_body.append(
                                    f"  if (j == 0u) reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_o})[node_i] = {lowp_f_to_1}({vname_lr});"
                                )
                            else:
                                lr_body.append(
                                    f"  if (j == 0u) reinterpret_cast<float*>(dyn_arena + {off_o})[node_i] = {vname_lr};"
                                )
                        elif s in fp16_dyn_steps:
                            lr_body.append(
                                f"  reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_o})[static_cast<size_t>(node_i) * {w_s}ULL + j] = {lowp_f_to_1}({vname_lr});"
                            )
                        else:
                            lr_body.append(
                                f"  reinterpret_cast<float*>(dyn_arena + {off_o})[static_cast<size_t>(node_i) * {w_s}ULL + j] = {vname_lr};"
                            )
                if (lane_w_lr & (lane_w_lr - 1)) == 0:
                    sh_lr = lane_w_lr.bit_length() - 1
                    idx_hdr_lr = (
                        f"  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  const int64_t total = n_nodes << {sh_lr};\n"
                        f"  if (tid >= total) return;\n"
                        f"  const int64_t node_i = tid >> {sh_lr};\n"
                        f"  const unsigned int j = static_cast<unsigned int>(tid & {lane_w_lr - 1}LL);\n"
                    )
                else:
                    idx_hdr_lr = (
                        f"  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  const int64_t total = n_nodes * {lane_w_lr}LL;\n"
                        f"  if (tid >= total) return;\n"
                        f"  const int64_t node_i = tid / {lane_w_lr}LL;\n"
                        f"  const unsigned int j = static_cast<unsigned int>(tid - node_i * {lane_w_lr}LL);\n"
                    )
                ksrc = f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{idx_hdr_lr}{lr_hoisted_offs}{chr(10).join(lr_body)}
}}
"""
                launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int64_t total = n_nodes * {lane_w_lr}LL;
      const int blocks = static_cast<int>((total + 255LL) / 256LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
                return ksrc, launch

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
            inline_mma_absorbed[s]
            for s in active_eval_steps
            if s in inline_mma_absorbed
        ]
        reg_simt_specs = [
            inline_simt_absorbed[s]
            for s in active_eval_steps
            if s in inline_simt_absorbed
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
                    in_sh[int(ax)].is_static and in_sh[int(ax)].factor == 1
                    for ax in axes_r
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
                        if (lo_v != 0 or hi_v != int(nd_in_sh[ax])) and (
                            stride % 32
                        ) != 0:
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
                        else support_step_dep_overrides.get(
                            cur_u, plan.steps[cur_u].inputs
                        )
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
                min(4, max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16))))
                * 256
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

            def _is_lane_aligned_mm_consumer(
                u_c: int, src_step: int, m_rows: int
            ) -> bool:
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
                    and (
                        (l0[1] == m_l and l1[1] == n_l)
                        or (l0[1] == n_l and l1[1] == m_l)
                    )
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
                        if (
                            _b_in == src_step
                            and int(_sym_product(_b_sh).factor) != w_src
                        ):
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
                        al_b
                        for al_b in reg.smem_aliases
                        if _nl_alias_target(al_b) == _s_bs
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
                            for _uc_b, _, _ in step_direct_or_virt_consumers.get(
                                _s_bs, []
                            ):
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
                        u_c
                        for u_c, _, _ in step_direct_or_virt_consumers.get(_src_e, [])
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
                    _blks_e = _ds_sup_e.connected_blocks_2d(
                        _m_e, _k_e, transpose=_ds_tr_e
                    )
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
                        or _peak_with(_live_reg_iv, b_p, d_p, need_rf)
                        > reg_budget_floats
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
                            nl_reg_decls.append(
                                f"  float reg_s{s_p}[2] = {{0.0f, 0.0f}};"
                            )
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
                        or _peak_with(_live_mr_iv, b_p, d_p, need_rf)
                        > multi_row_reg_budget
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
                    last_use_nl: dict[int, int] = {
                        s_r: pos_of_nl[s_r] for s_r in rem_sm
                    }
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
                            for iv_i, (iv0, iv1, iv_last, iv_step) in enumerate(
                                live_iv
                            ):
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
                                                l0_i[1] == m_lbl_i
                                                and l0_i[2] == k_lbl_i
                                            ) or (
                                                l0_i[1] == k_lbl_i
                                                and l0_i[2] == m_lbl_i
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
                                                l1_i[1] == m_lbl_i
                                                and l1_i[2] == k_lbl_i
                                            ) or (
                                                l1_i[1] == k_lbl_i
                                                and l1_i[2] == m_lbl_i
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
                                            or (
                                                k_cand_i <= 16
                                                and m_mm_i * k_cand_i <= 64
                                            )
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
                        live_iv.append(
                            (cand_off, cand_off + sz_r, last_use_nl[s_r], s_r)
                        )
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
                            for u_c, _, _ in step_direct_or_virt_consumers.get(
                                _s_ga, []
                            )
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
                        _warps_before = nl_occ_budget.best_w32_nodes_per_blk(
                            new_smem_peak
                        )[1]
                        _warps_after = nl_occ_budget.best_w32_nodes_per_blk(_cand_peak)[
                            1
                        ]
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
                for _ch_e in support_step_dep_overrides.get(
                    _s_e, plan.steps[_s_e].inputs
                ):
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
                        and (
                            _other_e in eff_smem_offsets or _other_e in nl_reg_promoted
                        )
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
                                    and int(_sym_product(sym_shapes[u_c]).factor)
                                    == ch_w
                                )
                                or l32_ok
                                or _is_lane_aligned_mm_consumer(
                                    u_c, ch_st, _need_ext_rf
                                )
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
                if (
                    stage_cursor + aligned_w
                ) * est_nodes_per_blk * 4 <= stage_smem_limit:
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
        for _s_wf, _wf_sp in weighted_fold_specs.items():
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

        def _find_dead_smem_gap(
            step_pos: int, need_floats: int
        ) -> tuple[int, int] | None:
            if smem_f < need_floats or has_inline_gemm:
                return None
            busy = sorted(
                (sm0, sm1)
                for p0, p1, sm0, sm1 in _sm_live_spans
                if p0 <= step_pos <= p1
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
            _s_u not in _sc_dead_tile
            for _s_u in nl_scatter_epilogue
            if _s_u in _pos_act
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
                "std::int64_t"
                if rc_spec.primary_map_dtype == "int64"
                else "std::int32_t"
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
                _u_pres_v = (
                    plan.steps[_u_v].node.op in _LANE_VEC_PRES and 1 < _u_w <= 32
                )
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
                    _ld_vh = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {_off_vh}) + {_idx_vh}))"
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

        body_lines: list[str] = []
        if staged_reg_inputs:
            for ch_sr, n_sr in staged_reg_inputs:
                sl_sr = dyn_slot_id[ch_sr]
                ch_w_sr = n_sr * 32
                off_sr = (
                    f"__ldg(dyn_offs + {sl_sr})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{sl_sr}"
                )
                if ch_sr in fp16_dyn_steps:
                    ld_sr = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_sr}) + static_cast<size_t>(node_i) * {ch_w_sr}ULL + (_r << 5u) + static_cast<unsigned int>(l_lane)))"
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
                    f"__ldg(dyn_offs + {sl_st})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{sl_st}"
                )
                if (
                    not has_inline_gemm
                    and node_w == 32
                    and ch_st in fp16_dyn_steps
                    and ch_w >= 256
                    and (ch_w % 8) == 0
                ):
                    _lp2_to_f2 = (
                        "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
                    )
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
                    _lp2_to_f2 = (
                        "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
                    )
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
                        ld_st = f"{lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_st}) + static_cast<size_t>(node_i) * {ch_w}ULL + j))"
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
                        if (
                            _y_bs in eff_smem_offsets
                            and _y_bs not in staged_einsum_inputs
                        ):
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
                    None
                    if _a_sm_im is not None
                    else dyn_slot_id.get(_sp_im.a_base_step)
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
                    None
                    if _a_sm_is is not None
                    else dyn_slot_id.get(_sp_is.a_base_step)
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
                            _cuda_sym_coord(
                                "out_j", out_shape_r, ax, sym_ids, use_i32=True
                            )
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
                        loop_body = "\n      ".join(
                            [*sub_pre, f"red_acc += {contrib};"]
                        )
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
                        loop_body = "\n      ".join(
                            [*sub_pre, f"red_acc += {contrib};"]
                        )
                        red_loop = (
                            f"#pragma unroll\n"
                            f"    for (int red_r = k_part; red_r < {red_end}; red_r += {n_parts}) {{\n"
                            f"      {loop_body}\n"
                            f"    }}"
                        )
                        if inner < out_pow2:
                            red_loop = (
                                f"    if (out_j < {inner}u) {{\n{red_loop}\n    }}"
                            )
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
                            _cuda_sym_coord(
                                r_expr, red_shape_c, ax, sym_ids, use_i32=True
                            )
                            for ax in range(len(red_shape_c))
                        ]
                        oc_l = [
                            _cuda_sym_coord(
                                j_expr, out_shape_c, ax, sym_ids, use_i32=True
                            )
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
                        w_out_lbls = tuple(
                            lbl for lbl in out_lbls_sp if lbl in set(w_lbls)
                        )
                        w_out_shape = tuple(
                            int(dom_sp[lbl].factor) for lbl in w_out_lbls
                        )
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
                            stores_sp.append(
                                f"sm_node[{eff_smem_offsets[s]} + j] = val_s;"
                            )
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
                            hoist_oc_e.append(
                                f"      const unsigned int {oc_v} = {ce_i};"
                            )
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
                        stores_e.append(
                            f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;"
                        )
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
                    loop_inner_e = "\n        ".join(
                        [*sub_pre_e, f"ein_acc += {prod_e};"]
                    )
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
                        stores_e.append(
                            f"sm_node[{eff_smem_offsets[s]} + l_lane] = val_s;"
                        )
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
                    loop_inner_e = "\n        ".join(
                        [*sub_pre_e, f"ein_acc += {prod_e};"]
                    )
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
                off_e = (
                    f"__ldg(dyn_offs + {sl})" if eff_use_offs_ptr else f"dyn_off_{sl}"
                )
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
            inner_block = "\n    ".join(
                [*pre, f"const {v_cty_nl} val_s = {val};", *stores]
            )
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
                node_w == 32
                and inner == 32
                and bool(re.search(r"reg_s\d+\[", inner_block))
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
                        if int(m_id) in nl_reg_promoted
                        and nl_reg_promoted[int(m_id)] >= 64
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
        if has_inline_mma:
            _max_r_im = max(sp.r_sub for sp in reg_mma_specs)
            _max_np_im = max(sp.n_pad for sp in reg_mma_specs)
            _mma_a_elems = _max_r_im * 16 * 40
            _mma_w_elems = 32 * (_max_np_im + 8)
            _im_total_smem_b = 16 * smem_f * 4 + (_mma_a_elems + _mma_w_elems) * 2
            _im_min_ctas = max(
                2,
                min(
                    inline_mma_budget.target_ctas,
                    smem_per_sm_nl // max(1, _im_total_smem_b),
                ),
            )
            ksrc = f"""
__global__ void __launch_bounds__(256, {_im_min_ctas}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ fp16_weights_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  constexpr int kNodeW = 32;
  __shared__ float sm_all[16][{smem_f}];
  __shared__ {lowp_ty} sm_mma_a[{_mma_a_elems}];
  __shared__ {lowp_ty} sm_mma_w[{_mma_w_elems}];
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int l_lane = tid & 31;
  const unsigned node_mask = 0xffffffffu;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * 16LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(16), n_nodes - blk_m0));
  if (valid_m <= 0) return;
{hoisted_offs}{chr(10).join(body_lines)}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 15LL) / 16LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->fp16_weights_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch
        if has_inline_simt:
            _is_bm = inline_simt_budget.bm
            _is_bk = inline_simt_budget.bk
            _is_max_w_stride = max(
                InlineSimtBudget.w_stride_for(sp.n_dim) for sp in reg_simt_specs
            )
            _is_ext_a_specs = [
                sp
                for sp in reg_simt_specs
                if eff_smem_offsets.get(sp.a_base_step) is None
            ]
            _is_w_elems = _is_bk * _is_max_w_stride
            _is_a_elems = (
                max(sp.r_sub for sp in _is_ext_a_specs) * _is_bm * (_is_bk + 4)
                if _is_ext_a_specs
                else 0
            )
            _is_total_smem_b = (
                _is_bm * simt_smem_f_pad + _is_w_elems + _is_a_elems
            ) * 4
            _is_min_ctas = max(
                2,
                min(
                    inline_simt_budget.target_ctas,
                    smem_per_sm_nl // max(1, _is_total_smem_b),
                ),
            )
            _is_a_decl = (
                f"  alignas(16) __shared__ float sm_simt_a[{_is_a_elems}];\n"
                if _is_a_elems > 0
                else ""
            )
            ksrc = f"""
__global__ void __launch_bounds__(256, {_is_min_ctas}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  constexpr int kNodeW = 32;
  alignas(16) __shared__ float sm_all[{_is_bm}][{simt_smem_f_pad}];
  alignas(16) __shared__ float sm_simt_w[{_is_w_elems}];
{_is_a_decl}  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int l_lane = tid & 31;
  const unsigned node_mask = 0xffffffffu;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * {_is_bm}LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>({_is_bm}), n_nodes - blk_m0));
  if (valid_m <= 0) return;
{hoisted_offs}{chr(10).join(body_lines)}
}}
"""
            launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {_is_bm - 1}LL) / {_is_bm}LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
            return ksrc, launch
        if rc_spec is not None:
            rc_ksrc, rc_full, rc_pre_zero, rc_chunk = (
                emit_receiver_csr_kernel_and_launches(
                    rc_spec,
                    kname=kname,
                    prefix=prefix,
                    reg_sid=reg_sid,
                    smem_f=smem_f,
                    smem_slot_params=smem_slot_params,
                    smem_slot_args=smem_slot_args,
                    sym_params=sym_params,
                    sym_args=sym_args,
                    hoisted_offs=hoisted_offs,
                    nl_reg_decls=nl_reg_decls,
                    body_lines=body_lines,
                    dyn_slot_id=dyn_slot_id,
                    eff_use_offs_ptr=eff_use_offs_ptr,
                    lowp_ty=lowp_ty,
                    lowp_1_to_f=lowp_1_to_f,
                    budget=nl_receiver_csr_budget,
                    used_direct_atomic_on_primary=rc_used_direct_atomic[0],
                )
            )
            nl_receiver_csr_launches[reg.region_id] = (
                rc_full,
                rc_pre_zero,
                rc_chunk,
            )
            return rc_ksrc, rc_full
        sc_smem_decl_nl = ""
        sc_init_nl = ""
        if reg_scatters:
            _sc_sm_lines: list[str] = []
            if _sc_blk_red_maps:
                if _sc_sm_red_rows > 1:
                    _sc_sm_lines.append(
                        f"  __shared__ float sm_sc_red[kNodesPerBlk][{_sc_sm_red_rows}][33];"
                    )
                elif _sc_sm_red_rows == 1:
                    _sc_sm_lines.append(
                        "  __shared__ float sm_sc_red[kNodesPerBlk][33];"
                    )
            _sc_d_loads: list[str] = []
            _sc_sm_stores: list[str] = []
            _sc_chk_lines: list[str] = []
            _sc_blk_reads: list[str] = []
            for _mi_s, (_ms_s, _ds_s) in enumerate(_sc_unique_maps):
                _m_sl_s = dyn_slot_id[_ms_s]
                _m_off_s = (
                    f"__ldg(dyn_offs + {_m_sl_s})"
                    if eff_use_offs_ptr
                    else f"dyn_off_{_m_sl_s}"
                )
                _m_cty_s = (
                    "std::int64_t"
                    if plan.steps[_ms_s].node.spec.dtype == "int64"
                    else "std::int32_t"
                )
                if _mi_s in _sc_blk_red_maps:
                    _sc_sm_lines.append(
                        f"  __shared__ int64_t sm_sc_d_{_mi_s}[kNodesPerBlk];"
                    )
                    _sc_sm_lines.append(f"  __shared__ int sm_sc_single_{_mi_s};")
                    _sc_d_loads.append(
                        f"  const int64_t sc_d_{_mi_s} = static_cast<int64_t>(__ldg(reinterpret_cast<const {_m_cty_s}*>(dyn_arena + {_m_off_s}) + static_cast<size_t>(node_i)));\n"
                        f"  bool blk_single_{_mi_s} = false;"
                    )
                    _sc_sm_stores.append(
                        f"      if (l_lane == 0) sm_sc_d_{_mi_s}[node_in_blk] = sc_d_{_mi_s};"
                    )
                    _sc_chk_lines.append(
                        f"        {{ const int64_t _d0 = sm_sc_d_{_mi_s}[0]; int _ok = (_d0 >= 0LL && _d0 < sym{_ds_s}) ? 1 : 0;\n"
                        f"        for (int _k = 1; _k < kNodesPerBlk; ++_k) {{ if (sm_sc_d_{_mi_s}[_k] != _d0) _ok = 0; }}\n"
                        f"        sm_sc_single_{_mi_s} = _ok; }}"
                    )
                    _sc_blk_reads.append(
                        f"      blk_single_{_mi_s} = (sm_sc_single_{_mi_s} != 0);"
                    )
                else:
                    _sc_d_loads.append(
                        f"  const int64_t sc_d_{_mi_s} = static_cast<int64_t>(__ldg(reinterpret_cast<const {_m_cty_s}*>(dyn_arena + {_m_off_s}) + static_cast<size_t>(node_i)));"
                    )
            sc_smem_decl_nl = ("\n".join(_sc_sm_lines) + "\n") if _sc_sm_lines else ""
            if _sc_blk_red_maps:
                sc_init_nl = (
                    "  const bool full_blk = (static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + kNodesPerBlk <= n_nodes);\n"
                    + "\n".join(_sc_d_loads)
                    + "\n  if constexpr (kNodesPerBlk > 1) {\n"
                    "    if (full_blk) {\n"
                    + "\n".join(_sc_sm_stores)
                    + "\n      __syncthreads();\n"
                    "      if (threadIdx.x == 0) {\n"
                    + "\n".join(_sc_chk_lines)
                    + "\n      }\n"
                    "      __syncthreads();\n"
                    + "\n".join(_sc_blk_reads)
                    + "\n    }\n  }\n"
                )
            else:
                sc_init_nl = "\n".join(_sc_d_loads) + "\n"
        smem_decl_nl = (
            f"  __shared__ float sm_all[kNodesPerBlk][{smem_f}];\n"
            if smem_f > 0
            else ""
        ) + sc_smem_decl_nl
        smem_ptr_nl = (
            "  float* __restrict__ sm_node = sm_all[node_in_blk];\n"
            if smem_f > 0
            else ""
        )
        reg_decls_nl = ("\n".join(nl_reg_decls) + "\n") if nl_reg_decls else ""
        # Derive minBlocksPerMultiprocessor from CudaTargetInfo SMEM and 64-reg
        # occupancy budgets so kernels just above 64 regs (e.g. 66..74 regs) do
        # not drop a full CTA/SM occupancy wave.
        _regs_sm_lb = int(getattr(plan.target, "registers_per_sm", 65536))
        _max_blk_lb = max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))
        _smem_blk_lb = max(
            1,
            nodes_per_blk * (smem_f * 4 + _sc_extra_smem_per_node)
            + _sc_extra_smem_fixed,
        )
        _ctas_smem_lb = smem_per_sm_nl // _smem_blk_lb
        _ctas_64r_lb = _regs_sm_lb // (64 * threads_per_blk)
        nl_min_ctas_main = max(2, min(_max_blk_lb, _ctas_smem_lb, _ctas_64r_lb))
        ksrc = f"""
template <int kNodeW, int kNodesPerBlk>
__global__ void __launch_bounds__(kNodeW * kNodesPerBlk, (kNodesPerBlk == 1 ? 4 : {nl_min_ctas_main})) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
{smem_decl_nl}  constexpr int kNodeShift = (kNodeW == 8) ? 3 : ((kNodeW == 16) ? 4 : 5);
  const int node_in_blk = (kNodesPerBlk == 1) ? 0 : (threadIdx.x >> kNodeShift);
  const int l_lane = threadIdx.x & (kNodeW - 1);
  const unsigned node_mask = (kNodeW == 8)
      ? (0xffu << ((node_in_blk & 3) * 8))
      : ((kNodeW == 16) ? ((node_in_blk & 1) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu);
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + node_in_blk;
  if (node_i >= n_nodes) return;
{hoisted_offs}{sc_init_nl}{smem_ptr_nl}{reg_decls_nl}{chr(10).join(body_lines)}
}}
"""
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      if (n_nodes <= 1536) {{
        {kname}<32, 1><<<static_cast<int>(n_nodes), 32, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }} else {{
        const int blocks = static_cast<int>((n_nodes + {nodes_per_blk - 1}LL) / {nodes_per_blk}LL);
        {kname}<{node_w}, {nodes_per_blk}><<<blocks, {threads_per_blk}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }}
    }}
  }}"""
        return ksrc, launch

    res = _emit_region_kernel(reg)
    ctx.uses_auto_csr = uses_auto_csr
    ctx.auto_csr_dst_idx_slot = auto_csr_dst_idx_slot
    return res
