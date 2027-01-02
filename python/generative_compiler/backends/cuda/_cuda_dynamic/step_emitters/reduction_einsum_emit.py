"""Warp/block-cooperative standalone reduce-sum and einsum step emitter."""

from __future__ import annotations

import typing

from .....backends.cpu.cpu_resident_emit import _accumulation_dtype, _ctype, _zero
from .....ir.dynamic_symbolic import SymDim, _sym_product
from ...cuda_resident_dynamic_expr import (
    _emit_device_read_expr,
)
from ...cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _cuda_cast,
    _cuda_lit,
    _cuda_sym_coord,
    _cuda_sym_flat,
)
from ..low_ir_emitters import try_emit_row_reduction_kernel_via_low_ir

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_reduction_or_einsum_step(
    state: StepEmitState, i: int, step: typing.Any
) -> bool:
    """Emit standalone cooperative reductions and contractions; return True if handled."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _classify_step_node_reads = ctx._classify_step_node_reads
    _is_pure_pointwise_node_op = ctx._is_pure_pointwise_node_op
    _rb_node_sym = ctx._rb_node_sym
    _static_key = ctx._static_key
    _static_read_keys = ctx._static_read_keys
    depends_on_dyn_input = ctx.depends_on_dyn_input
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    is_dynamic_step = ctx.is_dynamic_step
    kernel_defs = ctx.kernel_defs
    lowp_f_to_1 = ctx.lowp_f_to_1
    lowp_ty = ctx.lowp_ty
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    topo_eval_stmts = ctx.topo_eval_stmts
    topo_invariant_steps = ctx.topo_invariant_steps
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    total_sym = _sym_product(sym_shapes[i])
    # Verified, optimized low_ir fast path for contiguous inner-axis (sum/max/min)
    # and dynamic outer-prefix (sum) reductions.
    low_ir_red = try_emit_row_reduction_kernel_via_low_ir(ctx, i, step)
    if low_ir_red is not None:
        kname_r, ksrc_r, cr_stmt, cr_chunk_stmt, cr_pre_zero, is_outer_dyn = low_ir_red
        kernel_defs.append(ksrc_r)
        ctx.low_ir_kernels.add(kname_r)
        ext_slots_r: set[int] = set()
        if i in dyn_slot_id:
            ext_slots_r.add(dyn_slot_id[i])
        for d in (i, *_collect_virtual_deps(plan, i)):
            for ch in plan.steps[d].inputs:
                if ch in dyn_slot_id:
                    ext_slots_r.add(dyn_slot_id[ch])
        sorted_sl = sorted(ext_slots_r)
        if i in topo_invariant_steps:
            topo_eval_stmts.append(cr_stmt)
        else:
            child_r = step.inputs[0]
            src_s_r = sym_shapes[child_r]
            red_axes_r = tuple(node.attrs["axes"])
            red_dim_r = _sym_product(tuple(src_s_r[ax] for ax in red_axes_r))
            cr_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            cr_r = tuple(
                {
                    *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                    *_static_read_keys((i,)),
                }
            )
            cr_chunk_ok = (
                is_outer_dyn
                and (not red_dim_r.is_static)
                and (i not in dyn_slot_id)
                and (red_dim_r.sym is not None)
            )
            cr_dst_n, cr_non_dst_n = _classify_step_node_reads((i,))
            cr_chunk_sym = (
                red_dim_r.sym
                if cr_chunk_ok
                else (
                    total_sym.sym
                    if (
                        red_dim_r.is_static
                        and total_sym.sym is not None
                        and i in dyn_slot_id
                    )
                    else None
                )
            )
            cr_chunk_kind = (
                "accum"
                if cr_chunk_ok
                else (
                    "normal"
                    if (
                        red_dim_r.is_static
                        and total_sym.sym is not None
                        and i in dyn_slot_id
                    )
                    else "none"
                )
            )
            cr_is_row_node = (
                cr_chunk_sym == _rb_node_sym
                and cr_chunk_kind == "normal"
                and ("ctx->d_dyn_offsets" not in cr_stmt)
                and _is_pure_pointwise_node_op((i,), cr_w, cr_r, uses_offs_ptr=False)
            )
            _add_eval(
                cr_stmt,
                i,
                i,
                cr_w,
                cr_r,
                force_lane0=(i not in dyn_slot_id),
                chunk_sym=cr_chunk_sym,
                chunk_kind=cr_chunk_kind,
                pre_zero_stmt=cr_pre_zero if cr_chunk_ok else "",
                chunk_stmt=cr_chunk_stmt if cr_chunk_ok else "",
                is_pointwise_node_op=cr_is_row_node,
                reads_dst_only_node_slots=cr_dst_n,
                reads_non_dst_node_slots=cr_non_dst_n,
            )
        return True

    # DFT-style warp/block-cooperative reduction for standalone reduce steps with
    # large static reduction extents (red_end >= 32), avoiding 1-thread serial loops
    # that starve GPU SMs when output count is small (e.g. N=384, red_end=1024).
    is_node_inv = i in node_invariant_widths
    is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])
    if (
        node.op == "reduce"
        and node.attrs.get("operation", "sum") == "sum"
        and dtype in ("float32", "float64")
        and not is_node_inv
        and not is_load_time
    ):
        child_r = step.inputs[0]
        src_s_r = sym_shapes[child_r]
        red_axes_r = tuple(node.attrs["axes"])
        red_shape_r = tuple(src_s_r[ax] for ax in red_axes_r)
        red_dim_r = _sym_product(red_shape_r)
        if (red_dim_r.is_static and int(red_dim_r.factor) >= 32) or (
            not red_dim_r.is_static and i not in fp16_dyn_steps
        ):
            ext_slots_r: set[int] = set()
            if i in dyn_slot_id:
                ext_slots_r.add(dyn_slot_id[i])
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if ch in dyn_slot_id:
                        ext_slots_r.add(dyn_slot_id[ch])
            sorted_sl = sorted(ext_slots_r)
            sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
            sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
            sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
            sym_args = "".join(
                f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
            )
            out_c_r = [
                _cuda_sym_coord("idx", sym_shapes[i], ax, sym_ids)
                for ax in range(len(sym_shapes[i]))
            ]
            red_c_r = [
                _cuda_sym_coord("red_r", red_shape_r, ax, sym_ids)
                for ax in range(len(red_shape_r))
            ]
            red_set_r = set(red_axes_r)
            src_c_r: list[str] = []
            d_pos = r_pos = 0
            for ax in range(len(src_s_r)):
                if ax in red_set_r:
                    src_c_r.append(red_c_r[r_pos])
                    r_pos += 1
                else:
                    src_c_r.append(out_c_r[d_pos])
                    d_pos += 1
            sub_pre_r: list[str] = []
            contrib_r = _emit_device_read_expr(
                child_r,
                _cuda_sym_flat(src_c_r, src_s_r, sym_ids),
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
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                tmp_counter=[0],
                preamble=sub_pre_r,
            )
            acc_dt_r = _accumulation_dtype(plan, i)
            acc_ty_r = _ctype(acc_dt_r)
            kname_r = f"{prefix}step_{i}_coop_red"
            if i in dyn_slot_id and i in fp16_dyn_steps and dtype == "float32":
                out_store_r = f"reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {lowp_f_to_1}({_cuda_cast('acc', acc_dt_r, dtype)});"
            elif i in dyn_slot_id:
                out_store_r = f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {_cuda_cast('acc', acc_dt_r, dtype)};"
            else:
                out_store_r = f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)[idx] = {_cuda_cast('acc', acc_dt_r, dtype)};"
            cnt_expr = (
                f"{total_sym.factor}LL"
                if total_sym.sym is None
                else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
            )
            if not red_dim_r.is_static:
                # 2D block-cooperative parallel reduction over a dynamic axis (e.g.
                # bias/norm gradients dL/db = sum_{e=0}^{E-1} dY[e, c]).
                assert red_dim_r.sym is not None
                red_end_host = (
                    f"ctx->sym_extents[{sym_ids[red_dim_r.sym]}]"
                    if red_dim_r.factor == 1
                    else f"({red_dim_r.factor}LL * ctx->sym_extents[{sym_ids[red_dim_r.sym]}])"
                )
                out_ptr_host_r = (
                    f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                    if i in dyn_slot_id
                    else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
                )
                out_ptr_dev_r = (
                    f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
                    if i in dyn_slot_id
                    else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
                )
                # When reducing a contiguous leading prefix of axes into a static
                # contiguous trailing slice W >= 8, map threadIdx.x across W for
                # 100% coalesced HBM loads and direct linear addressing (red_r * W + idx).
                is_outer_prefix_red = (
                    red_axes_r == tuple(range(len(red_axes_r)))
                    and total_sym.is_static
                    and int(total_sym.factor) >= 8
                )
                if is_outer_prefix_red:
                    w_out_r = int(total_sym.factor)
                    sub_pre_co: list[str] = []
                    contrib_co = _emit_device_read_expr(
                        child_r,
                        f"((red_r) * ({w_out_r}LL) + (idx))",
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
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=[0],
                        preamble=sub_pre_co,
                    )
                    bx_r = (
                        32
                        if w_out_r <= 32
                        else (64 if w_out_r <= 64 else (128 if w_out_r <= 128 else 256))
                    )
                    by_r = 256 // bx_r
                    if by_r > 1:
                        epilogue_co = f"""  __shared__ {acc_ty_r} sm_c[{by_r}][{bx_r}];
  sm_c[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && idx < count) {{
    {acc_ty_r} sum = sm_c[0][tx];
#pragma unroll
    for (int r = 1; r < {by_r}; ++r) sum += sm_c[r][tx];
    const {ty} out_v = {_cuda_cast("sum", acc_dt_r, dtype)};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_r})[idx] = out_v;
    else atomicAdd({out_ptr_dev_r} + idx, out_v);
  }}"""
                    else:
                        epilogue_co = f"""  if (idx < count) {{
    const {ty} out_v = {_cuda_cast("acc", acc_dt_r, dtype)};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_r})[idx] = out_v;
    else atomicAdd({out_ptr_dev_r} + idx, out_v);
  }}"""
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    int64_t red_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * {bx_r}LL + tx;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  if (idx < count) {{
    const int64_t stride = static_cast<int64_t>(gridDim.y) * {by_r}LL;
    for (int64_t red_r = static_cast<int64_t>(blockIdx.y) * {by_r}LL + ty; red_r < red_end; red_r += stride) {{
      {chr(10).join("      " + p for p in sub_pre_co)}
      acc += {_cuda_cast(contrib_co, dtype, acc_dt_r)};
    }}
  }}
{epilogue_co}
}}
""")
                    gx_r = (w_out_r + bx_r - 1) // bx_r
                    tile_div_r = max(1, by_r * 32)
                    cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0) {{
      if (red_end <= 0) {{
        cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
      }} else {{
        int k_tiles = static_cast<int>((red_end + {tile_div_r - 1}LL) / {tile_div_r}LL);
        if (k_tiles < 1) k_tiles = 1;
        if (k_tiles > 256) k_tiles = 256;
        if (k_tiles > 1) {{
          cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
        }}
        dim3 grid_r({gx_r}u, static_cast<unsigned int>(k_tiles));
        dim3 blk_r({bx_r}u, {by_r}u);
        {kname_r}<<<grid_r, blk_r, 0, stream>>>(cnt, red_end, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
                    cr_chunk_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0 && red_end > 0) {{
      int k_tiles = static_cast<int>((red_end + {tile_div_r - 1}LL) / {tile_div_r}LL);
      if (k_tiles < 1) k_tiles = 1;
      if (k_tiles > 256) k_tiles = 256;
      dim3 grid_r({gx_r}u, static_cast<unsigned int>(k_tiles));
      dim3 blk_r({bx_r}u, {by_r}u);
      {kname_r}<<<grid_r, blk_r, 0, stream>>>(cnt, red_end, 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
                else:
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    int64_t red_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= count) return;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  const int64_t stride = static_cast<int64_t>(gridDim.y) * 256LL;
  for (int64_t red_r = static_cast<int64_t>(blockIdx.y) * 256LL + threadIdx.x; red_r < red_end; red_r += stride) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ {acc_ty_r} sm_w[8];
  if ((threadIdx.x & 31) == 0) sm_w[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {{
    acc = sm_w[threadIdx.x];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) acc += __shfl_down_sync(0xffu, acc, off);
    if (threadIdx.x == 0) {{
      const {ty} out_v = {_cuda_cast("acc", acc_dt_r, dtype)};
      if (!accum_only && gridDim.y == 1) ({out_ptr_dev_r})[idx] = out_v;
      else atomicAdd({out_ptr_dev_r} + idx, out_v);
    }}
  }}
}}
""")
                    cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0) {{
      if (red_end <= 0) {{
        cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
      }} else {{
        int k_tiles = static_cast<int>((red_end + 1023LL) / 1024LL);
        if (k_tiles < 1) k_tiles = 1;
        if (k_tiles > 64) k_tiles = 64;
        if (k_tiles > 1) {{
          cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
        }}
        dim3 grid_r(static_cast<unsigned int>(cnt), static_cast<unsigned int>(k_tiles));
        {kname_r}<<<grid_r, 256, 0, stream>>>(cnt, red_end, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
                    cr_chunk_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t red_end = {red_end_host};
    if (cnt > 0 && red_end > 0) {{
      int k_tiles = static_cast<int>((red_end + 1023LL) / 1024LL);
      if (k_tiles < 1) k_tiles = 1;
      if (k_tiles > 64) k_tiles = 64;
      dim3 grid_r(static_cast<unsigned int>(cnt), static_cast<unsigned int>(k_tiles));
      {kname_r}<<<grid_r, 256, 0, stream>>>(cnt, red_end, 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
            elif int(red_dim_r.factor) >= 512:
                red_end_val = int(red_dim_r.factor)
                # 1 block (128 threads = 4 warps) per output element.
                kernel_defs.append(f"""
__global__ void __launch_bounds__(128) {kname_r}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x);
  if (idx >= count) return;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  for (int64_t red_r = threadIdx.x; red_r < {red_end_val}LL; red_r += 128LL) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ {acc_ty_r} sm_w[4];
  if ((threadIdx.x & 31) == 0) sm_w[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 4) {{
    acc = sm_w[threadIdx.x];
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) acc += __shfl_down_sync(0xfu, acc, off);
    if (threadIdx.x == 0) {{
      {out_store_r}
    }}
  }}
}}
""")
                cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      {kname_r}<<<static_cast<int>(cnt), 128, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
            else:
                red_end_val = int(red_dim_r.factor)
                # 1 warp (32 threads) per output element, 8 outputs per 256-thread block.
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_r}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = (static_cast<int64_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
  if (idx >= count) return;
  const int lane = threadIdx.x & 31;
  {acc_ty_r} acc = {_zero(acc_dt_r)};
  for (int64_t red_r = lane; red_r < {red_end_val}LL; red_r += 32LL) {{
    {chr(10).join("    " + p for p in sub_pre_r)}
    acc += {_cuda_cast(contrib_r, dtype, acc_dt_r)};
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) {{
    {out_store_r}
  }}
}}
""")
                cr_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + 7LL) / 8LL);
      {kname_r}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
            if i in topo_invariant_steps:
                topo_eval_stmts.append(cr_stmt)
            else:
                cr_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                cr_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys((i,)),
                    }
                )
                cr_chunk_ok = (
                    (not red_dim_r.is_static)
                    and (i not in dyn_slot_id)
                    and (red_dim_r.sym is not None)
                )
                cr_pre_zero = (
                    f"  {{ const int64_t cnt = {cnt_expr}; if (cnt > 0) cudaMemsetAsync({out_ptr_host_r}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream); }}"
                    if cr_chunk_ok
                    else ""
                )
                cr_dst_n, cr_non_dst_n = _classify_step_node_reads((i,))
                cr_chunk_sym = (
                    red_dim_r.sym
                    if cr_chunk_ok
                    else (
                        total_sym.sym
                        if (
                            red_dim_r.is_static
                            and total_sym.sym is not None
                            and i in dyn_slot_id
                        )
                        else None
                    )
                )
                cr_chunk_kind = (
                    "accum"
                    if cr_chunk_ok
                    else (
                        "normal"
                        if (
                            red_dim_r.is_static
                            and total_sym.sym is not None
                            and i in dyn_slot_id
                        )
                        else "none"
                    )
                )
                cr_is_row_node = (
                    cr_chunk_sym == _rb_node_sym
                    and cr_chunk_kind == "normal"
                    and ("ctx->d_dyn_offsets" not in cr_stmt)
                    and _is_pure_pointwise_node_op(
                        (i,), cr_w, cr_r, uses_offs_ptr=False
                    )
                )
                _add_eval(
                    cr_stmt,
                    i,
                    i,
                    cr_w,
                    cr_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=cr_chunk_sym,
                    chunk_kind=cr_chunk_kind,
                    pre_zero_stmt=cr_pre_zero,
                    chunk_stmt=cr_chunk_stmt if cr_chunk_ok else "",
                    is_pointwise_node_op=cr_is_row_node,
                    reads_dst_only_node_slots=cr_dst_n,
                    reads_non_dst_node_slots=cr_non_dst_n,
                )
            return True

    # General standalone 1D kernel for any remaining TensorIR primitive.
    # Parallel 2D dynamic-K contraction for standalone non-GEMM einsums (e.g.
    # rank-1 vector-matrix `n,nc->c`) that otherwise fall back to a 1-block
    # serial loop over N or E in `_gen`.
    if (
        node.op == "einsum"
        and dtype in ("float32", "float64")
        and not is_node_inv
        and not is_load_time
        and total_sym.is_static
        and int(total_sym.factor) >= 1
        and i not in fp16_dyn_steps
    ):
        ein_out_lbls = node.attrs["output"]
        ein_out_set = set(ein_out_lbls)
        ein_red_lbls: list[str] = []
        ein_red_shape: list[SymDim] = []
        for ch_e, lbls_e in zip(step.inputs, node.attrs["labels"], strict=True):
            for ax_e, lbl_e in enumerate(lbls_e):
                if lbl_e not in ein_out_set and lbl_e not in ein_red_lbls:
                    ein_red_lbls.append(lbl_e)
                    ein_red_shape.append(sym_shapes[ch_e][ax_e])
        ein_red_dim = _sym_product(tuple(ein_red_shape))
        if not ein_red_dim.is_static:
            assert ein_red_dim.sym is not None
            ext_slots_e: set[int] = set()
            if i in dyn_slot_id:
                ext_slots_e.add(dyn_slot_id[i])
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if ch in dyn_slot_id:
                        ext_slots_e.add(dyn_slot_id[ch])
            sorted_sl = sorted(ext_slots_e)
            sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
            sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
            sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
            sym_args = "".join(
                f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
            )
            out_map_e = {
                lbl: _cuda_sym_coord("idx", sym_shapes[i], ax, sym_ids)
                for ax, lbl in enumerate(ein_out_lbls)
            }
            red_map_e = {
                lbl: _cuda_sym_coord("red_r", tuple(ein_red_shape), ax, sym_ids)
                for ax, lbl in enumerate(ein_red_lbls)
            }
            all_map_e = {**out_map_e, **red_map_e}
            sub_pre_e: list[str] = []
            factors_e: list[str] = []
            for ch_e, lbls_e in zip(step.inputs, node.attrs["labels"], strict=True):
                coords_e = [all_map_e[lbl] for lbl in lbls_e]
                factors_e.append(
                    _emit_device_read_expr(
                        ch_e,
                        _cuda_sym_flat(coords_e, sym_shapes[ch_e], sym_ids),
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
                        node_invariant_widths=node_invariant_widths,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        lowp_is_bf16=use_bf16_gemm,
                        tmp_counter=[0],
                        preamble=sub_pre_e,
                    )
                )
            prod_e = " * ".join(f"({f})" for f in factors_e) or _cuda_lit(dtype, (1, 1))
            acc_dt_e = _accumulation_dtype(plan, i)
            acc_ty_e = _ctype(acc_dt_e)
            coeff_e = node.attrs["coefficient"]
            scale_e = (
                f"({_cuda_cast('sum', acc_dt_e, dtype)} * {_cuda_lit(dtype, coeff_e)})"
                if coeff_e != (1, 1)
                else _cuda_cast("sum", acc_dt_e, dtype)
            )
            kname_e = f"{prefix}step_{i}_coop_ein"
            out_ptr_host_e = (
                f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
            )
            out_ptr_dev_e = (
                f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
                if i in dyn_slot_id
                else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
            )
            w_out_e = int(total_sym.factor)
            bx_e = (
                32
                if w_out_e <= 32
                else (64 if w_out_e <= 64 else (128 if w_out_e <= 128 else 256))
            )
            by_e = 256 // bx_e
            if by_e > 1:
                epilogue_e = f"""  __shared__ {acc_ty_e} sm_c[{by_e}][{bx_e}];
  sm_c[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && idx < count) {{
    {acc_ty_e} sum = sm_c[0][tx];
#pragma unroll
    for (int r = 1; r < {by_e}; ++r) sum += sm_c[r][tx];
    const {ty} out_v = {scale_e};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_e})[idx] = out_v;
    else atomicAdd({out_ptr_dev_e} + idx, out_v);
  }}"""
            else:
                scale_e1 = (
                    f"({_cuda_cast('acc', acc_dt_e, dtype)} * {_cuda_lit(dtype, coeff_e)})"
                    if coeff_e != (1, 1)
                    else _cuda_cast("acc", acc_dt_e, dtype)
                )
                epilogue_e = f"""  if (idx < count) {{
    const {ty} out_v = {scale_e1};
    if (!accum_only && gridDim.y == 1) ({out_ptr_dev_e})[idx] = out_v;
    else atomicAdd({out_ptr_dev_e} + idx, out_v);
  }}"""
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname_e}(
    int64_t count,
    int64_t red_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * {bx_e}LL + tx;
  {acc_ty_e} acc = {_zero(acc_dt_e)};
  if (idx < count) {{
    const int64_t stride = static_cast<int64_t>(gridDim.y) * {by_e}LL;
    for (int64_t red_r = static_cast<int64_t>(blockIdx.y) * {by_e}LL + ty; red_r < red_end; red_r += stride) {{
      {chr(10).join("      " + p for p in sub_pre_e)}
      acc += {_cuda_cast(prod_e, dtype, acc_dt_e)};
    }}
  }}
{epilogue_e}
}}
""")
            red_end_host_e = (
                f"ctx->sym_extents[{sym_ids[ein_red_dim.sym]}]"
                if ein_red_dim.factor == 1
                else f"({ein_red_dim.factor}LL * ctx->sym_extents[{sym_ids[ein_red_dim.sym]}])"
            )
            gx_e = (w_out_e + bx_e - 1) // bx_e
            tile_div_e = max(1, by_e * 32)
            ce_stmt = f"""  {{
    const int64_t cnt = {w_out_e}LL;
    const int64_t red_end = {red_end_host_e};
    if (cnt > 0) {{
      if (red_end <= 0) {{
        cudaMemsetAsync({out_ptr_host_e}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
      }} else {{
        int k_tiles = static_cast<int>((red_end + {tile_div_e - 1}LL) / {tile_div_e}LL);
        if (k_tiles < 1) k_tiles = 1;
        if (k_tiles > 256) k_tiles = 256;
        if (k_tiles > 1) {{
          cudaMemsetAsync({out_ptr_host_e}, 0, static_cast<size_t>(cnt) * sizeof({ty}), stream);
        }}
        dim3 grid_e({gx_e}u, static_cast<unsigned int>(k_tiles));
        dim3 blk_e({bx_e}u, {by_e}u);
        {kname_e}<<<grid_e, blk_e, 0, stream>>>(cnt, red_end, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
            ce_chunk_stmt = f"""  {{
    const int64_t cnt = {w_out_e}LL;
    const int64_t red_end = {red_end_host_e};
    if (cnt > 0 && red_end > 0) {{
      int k_tiles = static_cast<int>((red_end + {tile_div_e - 1}LL) / {tile_div_e}LL);
      if (k_tiles < 1) k_tiles = 1;
      if (k_tiles > 256) k_tiles = 256;
      dim3 grid_e({gx_e}u, static_cast<unsigned int>(k_tiles));
      dim3 blk_e({bx_e}u, {by_e}u);
      {kname_e}<<<grid_e, blk_e, 0, stream>>>(cnt, red_end, 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
            if i in topo_invariant_steps:
                topo_eval_stmts.append(ce_stmt)
            else:
                ce_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
                ce_r = tuple(
                    {
                        *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                        *_static_read_keys((i,)),
                    }
                )
                ce_chunk_ok = (i not in dyn_slot_id) and (ein_red_dim.sym is not None)
                ce_pre_zero = (
                    f"  cudaMemsetAsync({out_ptr_host_e}, 0, {w_out_e}ULL * sizeof({ty}), stream);"
                    if ce_chunk_ok
                    else ""
                )
                _add_eval(
                    ce_stmt,
                    i,
                    i,
                    ce_w,
                    ce_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=ein_red_dim.sym if ce_chunk_ok else None,
                    chunk_kind="accum" if ce_chunk_ok else "none",
                    pre_zero_stmt=ce_pre_zero,
                    chunk_stmt=ce_chunk_stmt if ce_chunk_ok else "",
                )
            return True

    return False
