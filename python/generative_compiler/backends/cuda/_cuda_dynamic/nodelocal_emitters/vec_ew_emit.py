"""Vectorized float4 elementwise and lane-register NodeLocal fast-path emitters."""

from __future__ import annotations

import typing

from .....backends.cpu.cpu_resident_emit import _ctype
from .....ir.dynamic_symbolic import SymDim, _sym_product
from ...cuda_resident_dynamic_expr import (
    _emit_step_compute_stmt,
)
from ...cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _is_order_preserving_transpose,
    _pack_smem_intervals,
)
from ..low_ir_emitters import try_emit_simple_nodelocal_ew_via_low_ir

if typing.TYPE_CHECKING:
    from .state import NodeLocalRegionState


def try_emit_vec_ew_or_lane_reg(rs: NodeLocalRegionState) -> tuple[str, str] | None:
    """Vectorized float4 elementwise and lane-register NodeLocal fast-path emitters."""
    ctx = rs.ctx
    reg = rs.reg
    _match_vec_slice_src_for_sym = ctx._match_vec_slice_src_for_sym
    all_consumers = ctx.all_consumers
    dyn_slot_id = ctx.dyn_slot_id
    dynk_prologue_detached_outputs = ctx.dynk_prologue_detached_outputs
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fused_dot_epilogue = ctx.fused_dot_epilogue
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_2_to_f2 = ctx.lowp_2_to_f2
    lowp_f2_to_2 = ctx.lowp_f2_to_2
    lowp_f_to_1 = ctx.lowp_f_to_1
    lowp_ty = ctx.lowp_ty
    lowp_ty2 = ctx.lowp_ty2
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    static_offsets = ctx.static_offsets
    support_backing_sources = ctx.support_backing_sources
    support_step_dep_overrides = ctx.support_step_dep_overrides
    sym_ids = ctx.sym_ids
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    _LANE_REG_POINTWISE_OPS = rs._LANE_REG_POINTWISE_OPS
    _al_target_map = rs._al_target_map
    active_eval_steps = rs.active_eval_steps
    all_eval_steps = rs.all_eval_steps
    eff_use_offs_ptr = rs.eff_use_offs_ptr
    ext_in_steps = rs.ext_in_steps
    fp16_skip_f32 = rs.fp16_skip_f32
    fp16_step = rs.fp16_step
    fused_dot_info = rs.fused_dot_info
    fused_epi_info = rs.fused_epi_info
    fused_fp16_info = rs.fused_fp16_info
    hoisted_offs = rs.hoisted_offs
    kname = rs.kname
    live_reg_steps = rs.live_reg_steps
    reg_scatters = rs.reg_scatters
    reg_sid = rs.reg_sid
    reg_sym = rs.reg_sym
    slot_args = rs.slot_args
    slot_params = rs.slot_params
    smem_slot_args = rs.smem_slot_args
    smem_slot_params = rs.smem_slot_params
    sorted_slots = rs.sorted_slots
    sym_args = rs.sym_args
    sym_params = rs.sym_params
    tot_ptr_expr = rs.tot_ptr_expr
    tot_ty = rs.tot_ty
    zero_ins = rs.zero_ins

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
                        lanes_body.append(f"        out_f4_{sl}_{lane_k} = {vname};")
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

    # Verified, optimized low_ir fast path for pure uniform elementwise NodeLocal
    # regions (FP32 and FP64, arbitrary inner width W >= 1, zero SMEM/barriers).
    low_ir_nl = try_emit_simple_nodelocal_ew_via_low_ir(rs)
    if low_ir_nl is not None:
        ctx.low_ir_kernels.add(kname)
        return low_ir_nl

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
            in4_loads.append(_vec_slice_in4_load(vs_k, ms_v, ws_v, co_v, "c4", "  "))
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
        if (s not in _nl_remat_set and s in reg.external_outputs and s in dyn_slot_id)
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
                and int(_sym_product(sym_shapes[plan.steps[s].inputs[0]]).factor) > 64
            )
            for s in s_active
        )
        s_widths = [int(_sym_product(sym_shapes[s]).factor) for s in s_active]
        s_max_w = max(s_widths, default=0)
        s_stored_max_w = max(
            (int(_sym_product(sym_shapes[s]).factor) for s in s_active if s in s_offs),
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
            any(w >= 8 for w in untiled_store_widths) and sum(untiled_store_widths) > 32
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
            tile_stride = (max_tiled_w + 1) if (max_tiled_w % 2 == 0) else max_tiled_w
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
                        f"__ldg(dyn_offs + {sl})" if s_use_offs_ptr else f"dyn_off_{sl}"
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
                        f"  {{\n    const unsigned int j = 0u;\n    {inner_block}\n  }}"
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
                            out_wr_t = (
                                f"out_p[t] = {lowp_f_to_1}(sm_out_tile[warp_id][r][c]);"
                            )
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
            local_sm_decl = f"  float sm_node[{s_floats}];\n" if s_floats > 0 else ""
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
                            guard_o = f"if (c4 < {w4_s}) " if w_s < lane_w_lr else ""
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
                                        v_c = f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + dyn_off_{sl_ch}) + static_cast<size_t>(node_i) * {seg_w_c}ULL + loc))"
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
                            lr4_lanes.append(f"    const float {vname_k} = {val_lr};")
                        lvars_k[s] = vname_k
                        if (
                            s not in remat_step_set
                            and s in reg.external_outputs
                            and s in dyn_slot_id
                        ):
                            sl_o = dyn_slot_id[s]
                            if w_s == 1:
                                if lane_k == 0:
                                    lr4_lanes.append(f"    out_s1_{sl_o} = {vname_k};")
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
                                v_c = f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_ch}) + static_cast<size_t>(node_i) * {lane_w_lr}ULL + j))"
                            else:
                                v_c = f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_ch}) + static_cast<size_t>(node_i) * {lane_w_lr}ULL + j)"
                        col_off = f"{seg_i * lane_w_lr}ULL + j" if seg_i > 0 else "j"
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
    rs._LANE_REG_POINTWISE_OPS = _LANE_REG_POINTWISE_OPS
    rs._al_target_map = _al_target_map
    rs._match_vec_slice_src = _match_vec_slice_src
    rs._nl_alias_target = _nl_alias_target
    rs.active_eval_steps = active_eval_steps
    rs.eff_use_offs_ptr = eff_use_offs_ptr
    rs.hoisted_offs = hoisted_offs
    rs.smem_slot_args = smem_slot_args
    rs.smem_slot_params = smem_slot_params
    return None
