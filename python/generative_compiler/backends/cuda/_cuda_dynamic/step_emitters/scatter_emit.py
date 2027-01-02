"""Standalone runtime_indexed_scatter_add and runtime_indexed_max step emitter."""

from __future__ import annotations

import typing

from .....backends.cpu.cpu_resident_emit import _ctype, _zero
from .....ir.dynamic_symbolic import SymDim, _sym_product
from ...cuda_resident_dynamic_expr import (
    _emit_device_read_expr,
)
from ...cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _cuda_sym_coord,
    _cuda_sym_expr,
    _cuda_sym_flat,
)
from ..auto_transpose_csr import (
    emit_tcsr_rscatter_kernels_and_launch,
)

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_scatter_step(state: StepEmitState, i: int, step: typing.Any) -> bool:
    """Emit runtime indexed scatter/max kernels (including CSR and TCSR paths)."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _classify_step_node_reads = ctx._classify_step_node_reads
    _static_key = ctx._static_key
    _static_read_keys = ctx._static_read_keys
    dyn_slot_id = ctx.dyn_slot_id
    edge_sym = ctx.edge_sym
    fp16_dyn_steps = ctx.fp16_dyn_steps
    has_row_edge = ctx.has_row_edge
    kernel_defs = ctx.kernel_defs
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_ty = ctx.lowp_ty
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    row_sym = ctx.row_sym
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_roles = ctx.sym_roles
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    transposed_ns_slots = ctx.transposed_ns_slots
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    tcsr_step_map = state.tcsr_step_map
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    # General standalone CUDA kernel for runtime_indexed_scatter_add and
    # runtime_indexed_max (supports any non-CSR-fused edge graph, softmax
    # max-reduction over runtime neighborhoods, or reverse-mode AD of
    # runtime_indexed_select). When scattering E->N along the CSR-sorted
    # `dst_idx` input, also emit a zero-atomic coalesced CSR segmented
    # reduction kernel (used automatically whenever ctx->csr.d_row_ptr != nullptr).
    if node.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
        is_max = node.op == "runtime_indexed_max"
        init_step = step.inputs[0] if is_max else None
        src_step = step.inputs[1] if is_max else step.inputs[0]
        maps = step.inputs[2:] if is_max else step.inputs[1:]
        src_sym = sym_shapes[src_step]
        dst_sym = sym_shapes[i]
        src_total = _sym_product(src_sym)
        dst_total = _sym_product(dst_sym)
        dst_idx_in_step = sym_roles.canonical_dst_idx_step
        can_csr_seg = False
        if (
            has_row_edge
            and len(maps) == 1
            and tuple(node.attrs["axes"]) == (0,)
            and dtype in ("float32", "float64")
            and src_sym
            and src_sym[0] == SymDim(edge_sym, 1)
            and all(d.is_static for d in src_sym[1:])
            and dst_sym
            and dst_sym[0] == SymDim(row_sym, 1)
            and all(d.is_static for d in dst_sym[1:])
            and int(src_total.factor) == int(dst_total.factor)
            and int(src_total.factor) >= 1
        ):
            m0_root = maps[0]
            while (
                plan.steps[m0_root].node.op in ("reshape", "stop_gradient")
                and len(plan.steps[m0_root].inputs) == 1
            ):
                m0_root = plan.steps[m0_root].inputs[0]
            if dst_idx_in_step is not None and m0_root == dst_idx_in_step:
                can_csr_seg = True
        ext_slots_sc: set[int] = set()
        if i in dyn_slot_id:
            ext_slots_sc.add(dyn_slot_id[i])
        dep_roots = (
            (init_step, src_step, *maps) if init_step is not None else (src_step, *maps)
        )
        for dep_root in dep_roots:
            if not plan.steps[dep_root].virtual and dep_root in dyn_slot_id:
                ext_slots_sc.add(dyn_slot_id[dep_root])
            for d in (dep_root, *_collect_virtual_deps(plan, dep_root)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch in dyn_slot_id:
                        ext_slots_sc.add(dyn_slot_id[ch])
        sorted_sl = sorted(ext_slots_sc)
        sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
        sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
        sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
        pre_sc: list[str] = []
        tmp_sc = [0]
        c_src = [
            _cuda_sym_coord("idx", src_sym, ax, sym_ids) for ax in range(len(src_sym))
        ]
        dom_c = c_src[0] if c_src else "0LL"
        selected_sc: dict[int, str] = {}
        bounds_checks: list[str] = []
        for ord_i, (ax_d, m_step) in enumerate(
            zip(node.attrs["axes"], maps, strict=True)
        ):
            mv = f"sc_m_{ord_i}"
            m_rd = _emit_device_read_expr(
                m_step,
                dom_c,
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
                tmp_counter=tmp_sc,
                preamble=pre_sc,
            )
            ext_e = _cuda_sym_expr(dst_sym[ax_d], sym_ids)
            pre_sc.append(f"const int64_t {mv} = {m_rd};")
            bounds_checks.append(f"if ({mv} < 0LL || {mv} >= ({ext_e})) return;")
            selected_sc[ax_d] = mv
        dst_coords: list[str] = []
        src_ax = 1
        for ax_d in range(len(dst_sym)):
            if ax_d in selected_sc:
                dst_coords.append(selected_sc[ax_d])
            else:
                dst_coords.append(c_src[src_ax] if src_ax < len(c_src) else "0LL")
                src_ax += 1
        dst_flat = _cuda_sym_flat(dst_coords, dst_sym, sym_ids)
        val_sc = _emit_device_read_expr(
            src_step,
            "idx",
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
            tmp_counter=tmp_sc,
            preamble=pre_sc,
        )
        kname = f"{prefix}step_{i}_{'rmax' if is_max else 'rscatter'}"
        dst_ptr_host = (
            f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            if i in dyn_slot_id
            else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
        )
        dst_ptr_dev = (
            f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})"
            if i in dyn_slot_id
            else f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)"
        )
        atomic_stmt = (
            f"gqc_atomic_max({dst_ptr_dev} + dst_flat, {val_sc});"
            if is_max
            else f"atomicAdd({dst_ptr_dev} + dst_flat, {val_sc});"
        )
        use_smem_small_table_sc = (
            (not is_max)
            and (not can_csr_seg)
            and dtype == "float32"
            and dst_total.sym is None
            and 1 <= int(dst_total.factor) <= 4096
        )
        if use_smem_small_table_sc:
            # Block-SMEM pre-reduction for small static destination tables (e.g.
            # embedding/categorical parameter gradients): eliminates global atomicAdd
            # contention across large dynamic source counts while preserving exact
            # bounds checks inside the grid-stride loop.
            d_table_sz = int(dst_total.factor)
            guarded_bchk = " ".join(
                b.replace("return;", "{ sc_ok = false; }") for b in bounds_checks
            )
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t src_count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  __shared__ float sm_dst[{d_table_sz}];
  for (int k = threadIdx.x; k < {d_table_sz}; k += 256) sm_dst[k] = 0.0f;
  __syncthreads();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < src_count; idx += stride) {{
    {chr(10).join("    " + p for p in pre_sc)}
    bool sc_ok = true;
    {guarded_bchk}
    if (sc_ok) {{
      const int64_t dst_flat = {dst_flat};
      atomicAdd(sm_dst + dst_flat, {val_sc});
    }}
  }}
  __syncthreads();
  for (int k = threadIdx.x; k < {d_table_sz}; k += 256) {{
    const float v_sm = sm_dst[k];
    if (v_sm != 0.0f) atomicAdd(({dst_ptr_dev}) + k, v_sm);
  }}
}}
""")
        else:
            gs_bchk = [b.replace("return;", "continue;") for b in bounds_checks]
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t src_count,
    const int32_t* __restrict__ d_skip_flag,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr,
    int32_t band_n0 = 0,
    int32_t band_n1 = 0) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  if (d_band_rptr != nullptr) {{
    const int64_t _be = static_cast<int64_t>(__ldg(d_band_rptr + band_n1) - __ldg(d_band_rptr + band_n0));
    const int64_t _bsrc = (_be > 0LL ? _be : 0LL) * {int(src_total.factor)}LL;
    if (_bsrc < src_count) src_count = _bsrc;
  }}
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < src_count; idx += stride) {{
    {chr(10).join("    " + p for p in pre_sc)}
    {chr(10).join("    " + b for b in gs_bchk)}
    const int64_t dst_flat = {dst_flat};
    {atomic_stmt}
  }}
}}
""")
        if is_max and init_step is not None:
            pre_init: list[str] = []
            tmp_init = [0]
            init_val = _emit_device_read_expr(
                init_step,
                "idx",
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
                tmp_counter=tmp_init,
                preamble=pre_init,
            )
            init_kname = f"{prefix}step_{i}_rmax_init"
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {init_kname}(
    int64_t dst_count,
    const int32_t* __restrict__ d_skip_flag,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= dst_count) return;
  {chr(10).join("  " + p for p in pre_init)}
  ({dst_ptr_dev})[idx] = {init_val};
}}
""")
            init_launch = f"""const int init_blks = static_cast<int>((dst_cnt + 255LL) / 256LL);
      {init_kname}<<<init_blks, 256, 0, stream>>>(dst_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
        else:
            init_launch = f"cudaMemsetAsync({dst_ptr_host}, 0, static_cast<size_t>(dst_cnt) * sizeof({ty}), stream);"
        src_cnt_expr = (
            f"{src_total.factor}LL"
            if src_total.sym is None
            else f"({src_total.factor}LL * ctx->sym_extents[{sym_ids[src_total.sym]}])"
        )
        dst_cnt_expr = (
            f"{dst_total.factor}LL"
            if dst_total.sym is None
            else f"({dst_total.factor}LL * ctx->sym_extents[{sym_ids[dst_total.sym]}])"
        )
        # Coalesced 32-row x 32-col segmented scatter-add kernel for wide
        # (W >= 16) dynamic scatters: eliminates uncoalesced atomics, handles
        # both sorted (single-dst block reduction -> 32x fewer atomics!) and
        # unsorted/boundary runs (4-row warp-coalesced mini-segments), and runs
        # inside chunked loops with zero full-N CSR scans or fallback launches.
        can_seg_rscatter = (
            (not is_max)
            and dtype == "float32"
            and len(maps) == 1
            and tuple(node.attrs["axes"]) == (0,)
            and src_sym
            and src_sym[0].sym is not None
            and int(src_sym[0].factor) == 1
            and all(d.is_static for d in src_sym[1:])
            and dst_sym
            and dst_sym[0].sym is not None
            and int(dst_sym[0].factor) == 1
            and all(d.is_static for d in dst_sym[1:])
            and dst_sym[0].sym != src_sym[0].sym
            and int(src_total.factor) == int(dst_total.factor)
            and int(src_total.factor) >= 16
        )
        seg_kname = f"{prefix}step_{i}_rscatter_seg"
        seg_launch_code = ""
        if can_seg_rscatter:
            w_seg = int(src_total.factor)
            src_sid_seg = sym_ids[src_sym[0].sym]
            dst_sid_seg = sym_ids[dst_sym[0].sym]
            pre_seg_m: list[str] = []
            tmp_seg_m = [0]
            m_rd_seg = _emit_device_read_expr(
                maps[0],
                "e_ld",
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
                tmp_counter=tmp_seg_m,
                preamble=pre_seg_m,
            )
            pre_seg_v: list[str] = []
            tmp_seg_v = [0]
            val_seg = _emit_device_read_expr(
                src_step,
                "idx",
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
                tmp_counter=tmp_seg_v,
                preamble=pre_seg_v,
            )
            pre_seg_m_code = "\n    ".join(pre_seg_m)
            pre_seg_v_code = "\n      ".join(pre_seg_v)
            kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {seg_kname}(
    int64_t n_edges,
    int64_t n_dst_rows,
    const int32_t* __restrict__ d_skip_flag,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr,
    int32_t band_n0 = 0,
    int32_t band_n1 = 0) {{
  if (d_skip_flag != nullptr && *d_skip_flag != 0) return;
  if (d_band_rptr != nullptr) {{
    const int64_t _be = static_cast<int64_t>(__ldg(d_band_rptr + band_n1) - __ldg(d_band_rptr + band_n0));
    if (_be < n_edges) n_edges = (_be > 0LL ? _be : 0LL);
  }}
  constexpr int64_t kW = {w_seg}LL;
  __shared__ int64_t sm_dst[32];
  __shared__ float sm_red[8][33];
  __shared__ int sm_single;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t e_stride = static_cast<int64_t>(gridDim.x) * 32LL;
  const bool multi_col_loop = (gridDim.y == 1u);
  const int64_t c0_blk = static_cast<int64_t>(blockIdx.y) * 32LL;
  for (int64_t e_base = static_cast<int64_t>(blockIdx.x) * 32LL; e_base < n_edges; e_base += e_stride) {{
    const int n_e = static_cast<int>((n_edges - e_base < 32LL) ? (n_edges - e_base) : 32LL);
    if (tid < 32) {{
      int64_t d_ld = -1LL;
      if (tid < n_e) {{
        const int64_t e_ld = e_base + tid;
        {pre_seg_m_code}
        d_ld = {m_rd_seg};
      }}
      sm_dst[tid] = d_ld;
      const int64_t d0_w = __shfl_sync(0xffffffffu, d_ld, 0);
      const bool ok_w = (tid >= n_e) || (d_ld == d0_w);
      const bool single_dst = (d0_w >= 0LL && d0_w < n_dst_rows) && (__all_sync(0xffffffffu, ok_w) != 0);
      if (tid == 0) sm_single = single_dst ? 1 : 0;
    }}
    __syncthreads();
    if (sm_single) {{
      const int64_t d0 = sm_dst[0];
      const int64_t c_end = multi_col_loop ? kW : (c0_blk + 32LL);
      for (int64_t c0 = multi_col_loop ? 0LL : c0_blk; c0 < c_end; c0 += 32LL) {{
        const int64_t col = c0 + lane;
        const bool col_ok = (col < kW);
        float acc = 0.0f;
        if (col_ok) {{
          for (int r = warp_id; r < n_e; r += 8) {{
            const int64_t idx = (e_base + r) * kW + col;
            {pre_seg_v_code}
            acc += {val_seg};
          }}
        }}
        sm_red[warp_id][lane] = acc;
        __syncthreads();
        if (warp_id == 0 && col_ok) {{
          float sum = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane]
                    + sm_red[4][lane] + sm_red[5][lane] + sm_red[6][lane] + sm_red[7][lane];
          atomicAdd(({dst_ptr_dev}) + d0 * kW + col, sum);
        }}
        if (c0 + 32LL < c_end) __syncthreads();
      }}
    }} else {{
      const int r_beg = warp_id * 4;
      const int r_end = (r_beg + 4 < n_e) ? (r_beg + 4) : n_e;
      const int64_t c_end = multi_col_loop ? kW : (c0_blk + 32LL);
      if (multi_col_loop) {{
        // Unsorted multi-strip scatter: reuse sm_dst[r] across all 32-lane column
        // strips (eliminates gridDim.y redundant index loads and barriers).
        for (int r = r_beg; r < r_end; ++r) {{
          const int64_t d = sm_dst[r];
          if (d < 0LL || d >= n_dst_rows) continue;
          const int64_t e_row = (e_base + r) * kW;
          float* const dst_row = ({dst_ptr_dev}) + d * kW;
          for (int64_t col = lane; col < kW; col += 32LL) {{
            const int64_t idx = e_row + col;
            {pre_seg_v_code}
            atomicAdd(dst_row + col, {val_seg});
          }}
        }}
      }} else {{
        const int64_t col = c0_blk + lane;
        if (col < kW) {{
          int64_t cur_d = -1LL;
          float acc = 0.0f;
          for (int r = r_beg; r < r_end; ++r) {{
            const int64_t d = sm_dst[r];
            if (d < 0LL || d >= n_dst_rows) continue;
            const int64_t idx = (e_base + r) * kW + col;
            {pre_seg_v_code}
            const float v_e = {val_seg};
            if (d == cur_d) {{
              acc += v_e;
            }} else {{
              if (cur_d >= 0LL) atomicAdd(({dst_ptr_dev}) + cur_d * kW + col, acc);
              cur_d = d;
              acc = v_e;
            }}
          }}
          if (cur_d >= 0LL) atomicAdd(({dst_ptr_dev}) + cur_d * kW + col, acc);
        }}
      }}
    }}
    if (e_base + e_stride < n_edges) __syncthreads();
  }}
}}
""")
            seg_ny_full = (w_seg + 31) // 32
            seg_gy_expr = (
                f"(n_seg_e >= 2048LL ? 1u : {seg_ny_full}u)"
                if (w_seg >= 64 and (w_seg % 32) == 0)
                else f"{seg_ny_full}u"
            )
            seg_launch_code = (
                f"      const int64_t n_seg_e = ctx->sym_extents[{src_sid_seg}];\n"
                f"      const int64_t n_seg_d = ctx->sym_extents[{dst_sid_seg}];\n"
                f"      if (n_seg_e > 0 && n_seg_d > 0) {{\n"
                f"        dim3 grid_seg(static_cast<unsigned int>((n_seg_e + 31LL) / 32LL), {seg_gy_expr});\n"
                f"        {seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                f"      }}"
            )
            seg_launch_skip_code = (
                f"      const int64_t n_seg_e = ctx->sym_extents[{src_sid_seg}];\n"
                f"      const int64_t n_seg_d = ctx->sym_extents[{dst_sid_seg}];\n"
                f"      if (n_seg_e > 0 && n_seg_d > 0) {{\n"
                f"        const unsigned int gx_skip = std::min<unsigned int>(static_cast<unsigned int>((n_seg_e + 31LL) / 32LL), static_cast<unsigned int>(std::max(64, ctx->sm_count)));\n"
                f"        dim3 grid_seg(gx_skip, {(w_seg + 31) // 32}u);\n"
                f"        {seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                f"      }}"
            )
        if can_csr_seg:
            can_auto_csr_step = (
                dst_idx_in_step is not None and dst_idx_in_step in dyn_slot_id
            )
            if can_auto_csr_step:
                ctx.uses_auto_csr = True
                ctx.auto_csr_dst_idx_slot = dyn_slot_id[dst_idx_in_step]
            w_sc = int(src_total.factor)
            pre_csr_val: list[str] = []
            tmp_csr = [0]
            val_csr = _emit_device_read_expr(
                src_step,
                "idx",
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
                tmp_counter=tmp_csr,
                preamble=pre_csr_val,
            )
            if is_max and init_step is not None:
                pre_csr_init: list[str] = []
                tmp_ci = [0]
                csr_init_val = _emit_device_read_expr(
                    init_step,
                    "tid",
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
                    tmp_counter=tmp_ci,
                    preamble=pre_csr_init,
                )
                csr_init_block = "\n  ".join(
                    [*pre_csr_init, f"{ty} acc = {csr_init_val};"]
                )
                csr_upd = f"const {ty} v_csr = {val_csr}; if (v_csr > acc) acc = v_csr;"
            else:
                csr_init_block = f"{ty} acc = {_zero(dtype)};"
                csr_upd = f"acc += ({val_csr});"
            csr_kname = f"{kname}_csr"
            use_warp_csr_sc = 1 <= w_sc <= 8
            can_vec4_csr = False
            can_vec2_csr = False
            can_f32_vec4_csr = False
            if use_warp_csr_sc:
                k_sub_w = 32 // w_sc
                k_active = k_sub_w * w_sc
                # Exact O(ceil(log2(kSubW))) warp-shuffle tree across edge groups 0..kSubW-1
                shfl_lines: list[str] = []
                rem_g = k_sub_w
                while rem_g > 1:
                    stride_g = (rem_g + 1) // 2
                    active_recv = rem_g - stride_g
                    shfl_op = (
                        "if (v_sh > acc) acc = v_sh;" if is_max else "acc += v_sh;"
                    )
                    shfl_lines.append(
                        f"  {{ const {ty} v_sh = __shfl_down_sync(0xffffffffu, acc, {stride_g * w_sc});"
                        f" if (eg < {active_recv}) {{ {shfl_op} }} }}"
                    )
                    rem_g = stride_g
                col_expr = "0" if w_sc == 1 else f"(lane % {w_sc})"
                eg_expr = "lane" if w_sc == 1 else f"(lane / {w_sc})"
                lane_guard = "" if k_active == 32 else f"if (lane < {k_active}) "
                warp_store_accum = (
                    f"const {ty} _cur = ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane];"
                    f" if (acc > _cur) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = acc;"
                    if is_max
                    else f"({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] += acc;"
                )
                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t _lrow = static_cast<int32_t>(blockIdx.x) * 8 + warp_in_blk;
  if (_lrow >= n_nodes) return;
  const int32_t row = row_off + _lrow;
  const int col = {col_expr};
  const int eg = {eg_expr};
  const int64_t tid = static_cast<int64_t>(row) * kW + col;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  {csr_init_block}
  {lane_guard}for (int32_t e = beg + eg; e < end; e += {k_sub_w}) {{
    const int64_t idx = static_cast<int64_t>(e) * kW + col;
    {chr(10).join("    " + p for p in pre_csr_val)}
    {csr_upd}
  }}
{chr(10).join(shfl_lines)}
  if (lane < {w_sc}) {{
    if (accum_only) {{ {warp_store_accum} }}
    else ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = acc;
  }}
}}
""")
            else:
                # Hoist loop-invariant axis-1 concat dispatch outside the edge loop
                # so inner CSR accumulation avoids 64-bit div/mod and per-edge branching.
                src_nd_csr = plan.steps[src_step].node
                hoisted_concat_branches: (
                    list[tuple[int, int, str, int, bool]] | None
                ) = None
                if (
                    not is_max
                    and src_nd_csr.op == "concat"
                    and len(sym_shapes[src_step]) == 2
                    and int(src_nd_csr.attrs.get("axis", -1)) in (1, -1)
                ):
                    c_branches: list[tuple[int, int, str, int, bool]] = []
                    c_off = 0
                    c_ok = True
                    for ch_c in plan.steps[src_step].inputs:
                        ch_b = ch_c
                        while (
                            plan.steps[ch_b].virtual
                            and plan.steps[ch_b].node.op in ("reshape", "stop_gradient")
                            and len(plan.steps[ch_b].inputs) == 1
                        ):
                            ch_b = plan.steps[ch_b].inputs[0]
                        ch_s = sym_shapes[ch_c]
                        if (
                            ch_b not in dyn_slot_id
                            or plan.steps[ch_b].virtual
                            or len(ch_s) not in (1, 2)
                            or plan.steps[ch_b].node.spec.dtype != dtype
                            or _sym_product(sym_shapes[ch_b]) != _sym_product(ch_s)
                        ):
                            c_ok = False
                            break
                        ch_w = 1 if len(ch_s) == 1 else int(ch_s[1].factor)
                        if ch_w <= 0:
                            c_ok = False
                            break
                        ch_lowp = (ch_b in fp16_dyn_steps) and (dtype == "float32")
                        c_branches.append(
                            (
                                c_off,
                                c_off + ch_w,
                                f"dyn_off_{dyn_slot_id[ch_b]}",
                                ch_w,
                                ch_lowp,
                            )
                        )
                        c_off += ch_w
                    if c_ok and c_off == w_sc and c_branches:
                        hoisted_concat_branches = c_branches

                def _emit_csr_edge_loop(
                    eg_start: str, eg_step: str, indent: str = "  "
                ) -> str:
                    if hoisted_concat_branches is not None:
                        lines_c: list[str] = []
                        for b_idx, (
                            c_lo,
                            c_hi,
                            d_off_v,
                            ch_w,
                            ch_lowp,
                        ) in enumerate(hoisted_concat_branches):
                            kw = "if" if b_idx == 0 else "else if"
                            lines_c.append(f"{indent}{kw} (col < {c_hi}LL) {{")
                            c_loc = "col" if c_lo == 0 else f"(col - {c_lo}LL)"
                            if ch_lowp:
                                lines_c.append(
                                    f"{indent}  const {lowp_ty}* __restrict__ sp = reinterpret_cast<const {lowp_ty}*>(dyn_arena + {d_off_v}) + {c_loc};"
                                )
                                lines_c.append(
                                    f"{indent}  for (int32_t e = beg + {eg_start}; e < end; e += {eg_step}) acc += {lowp_1_to_f}(sp[static_cast<int64_t>(e) * {ch_w}LL]);"
                                )
                            else:
                                lines_c.append(
                                    f"{indent}  const {ty}* __restrict__ sp = reinterpret_cast<const {ty}*>(dyn_arena + {d_off_v}) + {c_loc};"
                                )
                                lines_c.append(
                                    f"{indent}  for (int32_t e = beg + {eg_start}; e < end; e += {eg_step}) acc += sp[static_cast<int64_t>(e) * {ch_w}LL];"
                                )
                            lines_c.append(f"{indent}}}")
                        return "\n".join(lines_c)
                    inner = "\n".join(f"{indent}  {p}" for p in pre_csr_val)
                    return (
                        f"{indent}for (int32_t e = beg + {eg_start}; e < end; e += {eg_step}) {{\n"
                        f"{indent}  const int64_t idx = static_cast<int64_t>(e) * kW + col;\n"
                        f"{inner}\n"
                        f"{indent}  {csr_upd}\n"
                        f"{indent}}}"
                    )

                kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int64_t _ltid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n_nodes) * kW;
  if (_ltid >= total) return;
  const int32_t _lrow = static_cast<int32_t>(_ltid / kW);
  const int64_t col = _ltid - static_cast<int64_t>(_lrow) * kW;
  const int32_t row = row_off + _lrow;
  const int64_t tid = static_cast<int64_t>(row) * kW + col;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  {csr_init_block}
{_emit_csr_edge_loop("0", "1", "  ")}
  if (accum_only) {{ {f"const {ty} _cur = ({dst_ptr_dev})[tid]; if (acc > _cur) ({dst_ptr_dev})[tid] = acc;" if is_max else f"({dst_ptr_dev})[tid] += acc;"} }}
  else ({dst_ptr_dev})[tid] = acc;
}}
""")
                # Unwrap zero-copy virtual reshape/stop_gradient views so
                # contiguous BF16/FP16 or FP32 buffers (e.g. `(E, 4, 32) -> (E, 128)`)
                # qualify for lock-free vectorized `uint2`/`float4` CSR reduction.
                src_csr_base = src_step
                while (
                    plan.steps[src_csr_base].virtual
                    and plan.steps[src_csr_base].node.op in ("reshape", "stop_gradient")
                    and len(plan.steps[src_csr_base].inputs) == 1
                ):
                    src_csr_base = plan.steps[src_csr_base].inputs[0]
                src_csr_flat_ok = (
                    (not is_max)
                    and dtype == "float32"
                    and (not plan.steps[src_csr_base].virtual)
                    and (src_csr_base in dyn_slot_id)
                    and (plan.steps[src_csr_base].node.spec.dtype == "float32")
                    and (_sym_product(sym_shapes[src_csr_base]) == src_total)
                )
                can_vec4_csr = (
                    src_csr_flat_ok
                    and (src_csr_base in fp16_dyn_steps)
                    and (w_sc >= 128)
                    and (w_sc % 4 == 0)
                )
                can_vec2_csr = (
                    (not can_vec4_csr)
                    and src_csr_flat_ok
                    and (src_csr_base in fp16_dyn_steps)
                    and (w_sc >= 32)
                    and (w_sc % 2 == 0)
                )
                can_f32_vec4_csr = (
                    (not can_vec4_csr)
                    and (not can_vec2_csr)
                    and src_csr_flat_ok
                    and (src_csr_base not in fp16_dyn_steps)
                    and (w_sc >= 32)
                    and (w_sc % 4 == 0)
                )
                lowp2_ty_vc = "__nv_bfloat162" if use_bf16_gemm else "__half2"
                lowp2_f2_vc = (
                    "__bfloat1622float2" if use_bf16_gemm else "__half22float2"
                )
                if can_vec4_csr:
                    csr_v4_kname = f"{csr_kname}_v4"
                    kw4_sc = w_sc // 4
                    src_sl_v4 = dyn_slot_id[src_csr_base]
                    if kw4_sc <= 256:
                        # 1-row-per-block warp-uniform launch: eliminates
                        # 64-bit `tid / kW4` division and cross-row warp
                        # divergence while quadrupling active blocks per
                        # chunk on wide GPUs.
                        v4_threads = max(32, ((kw4_sc + 31) // 32) * 32)
                        kernel_defs.append(f"""
__global__ void __launch_bounds__({v4_threads}) {csr_v4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int32_t _lrow = static_cast<int32_t>(blockIdx.x);
  const int64_t col4 = static_cast<int64_t>(threadIdx.x);
  if (_lrow >= n_nodes || col4 >= kW4) return;
  const int32_t row = row_off + _lrow;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const int64_t tid = static_cast<int64_t>(row) * kW4 + col4;
  const uint2* __restrict__ sp = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{src_sl_v4}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const uint2 u = __ldg(sp + static_cast<int64_t>(e) * kW4);
    const float2 f0 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.x));
    const float2 f1 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.y));
    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
  }}
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
                        csr_wide_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_chunk_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_mode1_launch = f"""{csr_v4_kname}<<<n_csr_nodes, {v4_threads}, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);"""
                    else:
                        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_v4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int64_t _ltid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (_ltid >= total4) return;
  const int32_t _lrow = static_cast<int32_t>(_ltid / kW4);
  const int64_t col4 = _ltid - static_cast<int64_t>(_lrow) * kW4;
  const int32_t row = row_off + _lrow;
  const int64_t tid = static_cast<int64_t>(row) * kW4 + col4;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const uint2* __restrict__ sp = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{src_sl_v4}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const uint2 u = __ldg(sp + static_cast<int64_t>(e) * kW4);
    const float2 f0 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.x));
    const float2 f1 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u.y));
    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
  }}
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
                        csr_wide_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                        csr_wide_mode1_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_v4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);"""
                elif can_vec2_csr:
                    csr_v2_kname = f"{csr_kname}_v2"
                    kw2_sc = w_sc // 2
                    src_sl_v2 = dyn_slot_id[src_csr_base]
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_v2_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW2 = {kw2_sc}LL;
  const int64_t _ltid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total2 = static_cast<int64_t>(n_nodes) * kW2;
  if (_ltid >= total2) return;
  const int32_t _lrow = static_cast<int32_t>(_ltid / kW2);
  const int64_t col2 = _ltid - static_cast<int64_t>(_lrow) * kW2;
  const int32_t row = row_off + _lrow;
  const int64_t tid = static_cast<int64_t>(row) * kW2 + col2;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const uint32_t* __restrict__ sp = reinterpret_cast<const uint32_t*>(dyn_arena + dyn_off_{src_sl_v2}) + col2;
  float a0 = 0.0f, a1 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const uint32_t u = __ldg(sp + static_cast<int64_t>(e) * kW2);
    const float2 f0 = {lowp2_f2_vc}(*reinterpret_cast<const {lowp2_ty_vc}*>(&u));
    a0 += f0.x; a1 += f0.y;
  }}
  float2* __restrict__ dp = reinterpret_cast<float2*>({dst_ptr_dev});
  if (accum_only) {{
    float2 cur = dp[tid];
    cur.x += a0; cur.y += a1;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float2(a0, a1);
  }}
}}
""")
                    csr_wide_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw2_sc}LL + 255LL) / 256LL);
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw2_sc}LL + 255LL) / 256LL);
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_wide_mode1_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw2_sc}LL + 255LL) / 256LL);
        {csr_v2_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);"""
                elif can_f32_vec4_csr:
                    csr_f4_kname = f"{csr_kname}_f4"
                    kw4_sc = w_sc // 4
                    src_sl_f4 = dyn_slot_id[src_csr_base]
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_f4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW4 = {kw4_sc}LL;
  const int64_t _ltid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (_ltid >= total4) return;
  const int32_t _lrow = static_cast<int32_t>(_ltid / kW4);
  const int64_t col4 = _ltid - static_cast<int64_t>(_lrow) * kW4;
  const int32_t row = row_off + _lrow;
  const int64_t tid = static_cast<int64_t>(row) * kW4 + col4;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const float4* __restrict__ sp = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{src_sl_f4}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int32_t e = beg; e < end; ++e) {{
    const float4 v = __ldg(sp + static_cast<int64_t>(e) * kW4);
    a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
  }}
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
                    csr_wide_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_wide_mode1_launch = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) * {kw4_sc}LL + 255LL) / 256LL);
        {csr_f4_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);"""
                else:
                    csr_wide_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_wide_chunk_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                    csr_wide_mode1_launch = f"""const int blks_csr = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);"""

                use_sm_row_csr = (not is_max) and (9 <= w_sc <= 128)
                if use_sm_row_csr:
                    k_sub_sm = 256 // w_sc
                    k_act_sm = k_sub_sm * w_sc
                    csr_sm_kname = f"{csr_kname}_sm"
                    kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {csr_sm_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_csr_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_row_counts = nullptr,
    int32_t row_off = 0) {{
  if (d_csr_valid != nullptr && *d_csr_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  constexpr int kSub = {k_sub_sm};
  __shared__ {ty} sm_acc[{k_act_sm}];
  const int32_t _lrow = static_cast<int32_t>(blockIdx.x);
  if (_lrow >= n_nodes) return;
  const int32_t row = row_off + _lrow;
  int32_t beg = __ldg(d_row_ptr + row);
  int32_t end = (d_row_counts != nullptr) ? (beg + __ldg(d_row_counts + row)) : __ldg(d_row_ptr + row + 1);
  if (accum_only) {{
    if (edge_beg < 0) {{
      const int32_t _bn0 = -1 - edge_beg;
      const int32_t _bn1 = edge_end;
      edge_beg = __ldg(d_row_ptr + _bn0);
      edge_end = __ldg(d_row_ptr + _bn1);
    }}
    if (beg < edge_beg) beg = edge_beg;
    if (end > edge_end) end = edge_end;
    if (beg >= end) return;
    beg -= edge_beg;
    end -= edge_beg;
  }} else if (edge_beg > 0) {{
    beg -= edge_beg;
    end -= edge_beg;
  }}
  const int tid_b = threadIdx.x;
  if (tid_b < {k_act_sm}) {{
    const int eg = tid_b / {w_sc};
    const int64_t col = static_cast<int64_t>(tid_b - eg * {w_sc});
    {ty} acc = {_zero(dtype)};
{_emit_csr_edge_loop("eg", "kSub", "    ")}
    sm_acc[tid_b] = acc;
  }}
  __syncthreads();
  if (tid_b < {w_sc}) {{
    {ty} sum = sm_acc[tid_b];
#pragma unroll
    for (int g = 1; g < kSub; ++g) sum += sm_acc[g * {w_sc} + tid_b];
    if (accum_only) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + tid_b] += sum;
    else ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + tid_b] = sum;
  }}
}}
""")
                    csr_launch_block = f"""if (n_csr_nodes <= 512) {{
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);
      }} else {{
        {csr_wide_launch}
      }}"""
                    csr_chunk_launch_block = f"""if (n_csr_nodes <= 512) {{
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);
      }} else {{
        {csr_wide_chunk_launch}
      }}"""
                    csr_mode1_launch_block = f"""if (n_csr_nodes <= 512) {{
        {csr_sm_kname}<<<n_csr_nodes, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);
      }} else {{
        {csr_wide_mode1_launch}
      }}"""
                else:
                    csr_launch_block = csr_wide_launch
                    csr_chunk_launch_block = csr_wide_chunk_launch
                    csr_mode1_launch_block = csr_wide_mode1_launch
            if use_warp_csr_sc:
                csr_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                csr_chunk_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr);"""
                csr_mode1_launch_block = f"""const int blks_csr = static_cast<int>((static_cast<int64_t>(n_csr_nodes) + 7LL) / 8LL);
        {csr_kname}<<<blks_csr, 256, 0, stream>>>(n_csr_nodes, d_rptr_csr, d_rval_csr, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, d_rcnt_csr, _n0);"""
            assert row_sym is not None
            n_sid_csr = sym_ids[row_sym]
            sc_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            sc_r = tuple(
                {
                    *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                    *_static_read_keys(dep_roots),
                }
            )
            if can_auto_csr_step:
                if is_max and init_step is not None:
                    auto_zero_call = (
                        f"const int init_blks = static_cast<int>((dst_cnt + 255LL) / 256LL); "
                        f"{init_kname}<<<init_blks, 256, 0, stream>>>(dst_cnt, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"
                    )
                else:
                    auto_zero_call = (
                        f"{prefix}auto_csr_zero_if_invalid_f32<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>({dst_ptr_host}, dst_cnt, d_rval_csr);"
                        if dtype == "float32"
                        else f"{prefix}auto_csr_zero_if_invalid_f64<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>({dst_ptr_host}, dst_cnt, d_rval_csr);"
                    )
                csr_fallback_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    if (dst_cnt > 0 && n_csr_nodes > 0) {{
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      const int32_t* d_rcnt_csr = has_ext_csr ? ctx->csr.d_row_counts : nullptr;
      {csr_launch_block}
      if (!has_ext_csr) {{
        {auto_zero_call}
        const int64_t src_cnt = {src_cnt_expr};
        if (src_cnt > 0) {{
          const int blks = std::min<int>(static_cast<int>((src_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4));
          {kname}<<<blks, 256, 0, stream>>>(src_cnt, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
        }}
      }}
    }}
  }}"""
            else:
                csr_fallback_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    if (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes) {{
      if (dst_cnt > 0) {{
        const int32_t* d_rptr_csr = ctx->csr.d_row_ptr;
        const int32_t* d_rval_csr = nullptr;
        const int32_t* d_rcnt_csr = ctx->csr.d_row_counts;
        {csr_launch_block}
      }}
    }} else {{
      if (dst_cnt > 0) {{
        {init_launch}
      }}
      const int64_t src_cnt = {src_cnt_expr};
      if (src_cnt > 0 && dst_cnt > 0) {{
        const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
        {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}
    }}
  }}"""
            sc_chunk_ok = src_total.sym is not None and dst_total.sym != src_total.sym
            sc_pre_zero = (
                f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                f"    if (dst_cnt > 0) {{\n      {init_launch}\n    }}\n  }}"
                if sc_chunk_ok
                else ""
            )
            if (
                sc_chunk_ok
                and can_seg_rscatter
                and can_auto_csr_step
                and (not use_warp_csr_sc)
                and (
                    can_vec4_csr
                    or can_vec2_csr
                    or can_f32_vec4_csr
                    or (hoisted_concat_branches is not None)
                )
            ):
                sc_chunk_body = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    if (dst_cnt > 0 && n_csr_nodes >= 512) {{
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      const int32_t* d_rcnt_csr = has_ext_csr ? ctx->csr.d_row_counts : nullptr;
      {csr_chunk_launch_block}
      if (!has_ext_csr) {{
{seg_launch_skip_code}
      }}
    }} else if (dst_cnt > 0) {{
{seg_launch_code}
    }}
  }}"""
            elif sc_chunk_ok and can_seg_rscatter:
                sc_chunk_body = f"  {{\n{seg_launch_code}\n  }}"
            elif sc_chunk_ok and can_auto_csr_step:
                sc_chunk_body = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_csr_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid_csr}]);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    if (dst_cnt > 0 && n_csr_nodes > 0) {{
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      const int32_t* d_rcnt_csr = has_ext_csr ? ctx->csr.d_row_counts : nullptr;
      {csr_chunk_launch_block}
      if (!has_ext_csr) {{
        const int64_t src_cnt = {src_cnt_expr};
        if (src_cnt > 0) {{
          const int blks = std::min<int>(static_cast<int>((src_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4));
          {kname}<<<blks, 256, 0, stream>>>(src_cnt, d_rval_csr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
        }}
      }}
    }}
  }}"""
            elif sc_chunk_ok:
                sc_chunk_body = (
                    f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                    f"    const int64_t src_cnt = {src_cnt_expr};\n"
                    f"    if (src_cnt > 0 && dst_cnt > 0) {{\n"
                    f"      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);\n"
                    f"      {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                    f"    }}\n  }}"
                )
            else:
                sc_chunk_body = ""
            sc_dst_only_n, sc_non_dst_n = _classify_step_node_reads((i, *dep_roots))
            sc_mode1_body = (
                f"""  {{
    const int32_t n_csr_nodes = static_cast<int32_t>(_n1 - _n0);
    const int64_t dst_cnt = static_cast<int64_t>(n_csr_nodes) * {w_sc}LL;
    if (n_csr_nodes > 0) {{
      const int32_t* d_rptr_csr = _d_rptr_rb;
      const int32_t* d_rval_csr = nullptr;
      const int32_t* d_rcnt_csr = _has_ext_csr_rb ? ctx->csr.d_row_counts : nullptr;
      {csr_mode1_launch_block}
    }}
  }}"""
                if (can_csr_seg and sc_chunk_ok)
                else ""
            )
            sc_mode2_body = sc_chunk_body
            if sc_chunk_ok and can_seg_rscatter:
                sc_mode2_body = sc_mode2_body.replace(
                    f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                    f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                )
            if sc_chunk_ok and (not can_seg_rscatter):
                sc_mode2_body = sc_mode2_body.replace(
                    f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                    f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                )
            _add_eval(
                csr_fallback_stmt,
                i,
                i,
                sc_w,
                sc_r,
                force_lane0=(i not in dyn_slot_id),
                chunk_sym=src_total.sym if sc_chunk_ok else None,
                chunk_kind="accum" if sc_chunk_ok else "none",
                pre_zero_stmt=sc_pre_zero,
                chunk_stmt=sc_chunk_body,
                mode1_band_stmt=sc_mode1_body,
                mode2_chunk_stmt=sc_mode2_body,
                mode1_skips_pre_zero=bool(can_csr_seg and sc_chunk_ok),
                is_dst_csr_reduction=bool(can_csr_seg and sc_chunk_ok),
                reads_dst_only_node_slots=sc_dst_only_n,
                reads_non_dst_node_slots=sc_non_dst_n,
            )
        else:
            sc_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            sc_r = tuple(
                {
                    *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                    *_static_read_keys(dep_roots),
                }
            )
            sc_chunk_ok2 = src_total.sym is not None and dst_total.sym != src_total.sym
            sc2_dst_only_n, sc2_non_dst_n = _classify_step_node_reads((i, *dep_roots))
            if i in tcsr_step_map and (not is_max) and (not use_smem_small_table_sc):
                tmap_i = tcsr_step_map[i]
                w_tc = int(src_total.factor)
                pre_tc_val: list[str] = []
                tmp_tc = [0]
                val_tc = _emit_device_read_expr(
                    src_step,
                    "idx",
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
                    transposed_ns_slots=transposed_ns_slots,
                    tmp_counter=tmp_tc,
                    preamble=pre_tc_val,
                )
                src_tc_base = src_step
                while (
                    plan.steps[src_tc_base].virtual
                    and plan.steps[src_tc_base].node.op in ("reshape", "stop_gradient")
                    and len(plan.steps[src_tc_base].inputs) == 1
                ):
                    src_tc_base = plan.steps[src_tc_base].inputs[0]
                src_tc_flat_ok = (
                    dtype == "float32"
                    and (not plan.steps[src_tc_base].virtual)
                    and (src_tc_base in dyn_slot_id)
                    and (plan.steps[src_tc_base].node.spec.dtype == "float32")
                    and (_sym_product(sym_shapes[src_tc_base]) == src_total)
                )
                hoisted_tc_concat: list[tuple[int, int, str, int, bool]] | None = None
                src_nd_tc = plan.steps[src_step].node
                if (
                    src_nd_tc.op == "concat"
                    and len(sym_shapes[src_step]) == 2
                    and int(src_nd_tc.attrs.get("axis", -1)) in (1, -1)
                ):
                    tc_branches: list[tuple[int, int, str, int, bool]] = []
                    tc_off = 0
                    tc_ok = True
                    for ch_c in plan.steps[src_step].inputs:
                        ch_b = ch_c
                        while (
                            plan.steps[ch_b].virtual
                            and plan.steps[ch_b].node.op in ("reshape", "stop_gradient")
                            and len(plan.steps[ch_b].inputs) == 1
                        ):
                            ch_b = plan.steps[ch_b].inputs[0]
                        ch_s = sym_shapes[ch_c]
                        if (
                            ch_b not in dyn_slot_id
                            or plan.steps[ch_b].virtual
                            or len(ch_s) not in (1, 2)
                            or plan.steps[ch_b].node.spec.dtype != dtype
                            or _sym_product(sym_shapes[ch_b]) != _sym_product(ch_s)
                        ):
                            tc_ok = False
                            break
                        ch_w = 1 if len(ch_s) == 1 else int(ch_s[1].factor)
                        if ch_w <= 0:
                            tc_ok = False
                            break
                        tc_branches.append(
                            (
                                tc_off,
                                tc_off + ch_w,
                                f"dyn_off_{dyn_slot_id[ch_b]}",
                                ch_w,
                                (ch_b in fp16_dyn_steps) and (dtype == "float32"),
                            )
                        )
                        tc_off += ch_w
                    if tc_ok and tc_off == w_tc and tc_branches:
                        hoisted_tc_concat = tc_branches
                (
                    tc_defs,
                    tc_full_stmt,
                    tc_pre_zero,
                    tc_chunk_stmt,
                    tc_mode2_stmt,
                ) = emit_tcsr_rscatter_kernels_and_launch(
                    step_idx=i,
                    tmap=tmap_i,
                    w_sc=w_tc,
                    dtype=dtype,
                    ty=ty,
                    zero_lit=_zero(dtype),
                    kname=kname,
                    seg_kname=seg_kname,
                    can_seg_rscatter=bool(can_seg_rscatter),
                    seg_launch_code=seg_launch_code,
                    dst_ptr_dev=dst_ptr_dev,
                    dst_ptr_host=dst_ptr_host,
                    dst_cnt_expr=dst_cnt_expr,
                    src_cnt_expr=src_cnt_expr,
                    sl_params=sl_params,
                    sl_args=sl_args,
                    sym_params=sym_params,
                    sym_args=sym_args,
                    pre_csr_val=pre_tc_val,
                    val_csr=val_tc,
                    src_csr_base=src_tc_base,
                    src_csr_flat_ok=src_tc_flat_ok,
                    hoisted_concat_branches=hoisted_tc_concat,
                    dyn_slot_id=dyn_slot_id,
                    fp16_dyn_steps=fp16_dyn_steps,
                    use_bf16_gemm=use_bf16_gemm,
                    prefix=prefix,
                    sc_chunk_ok=sc_chunk_ok2,
                    init_launch=init_launch,
                    auto_zero_prefix=prefix,
                )
                kernel_defs.extend(tc_defs)
                _add_eval(
                    tc_full_stmt,
                    i,
                    i,
                    sc_w,
                    sc_r,
                    force_lane0=(i not in dyn_slot_id),
                    chunk_sym=src_total.sym if sc_chunk_ok2 else None,
                    chunk_kind="accum" if sc_chunk_ok2 else "none",
                    pre_zero_stmt=tc_pre_zero,
                    chunk_stmt=tc_chunk_stmt,
                    mode2_chunk_stmt=tc_mode2_stmt,
                    reads_dst_only_node_slots=sc2_dst_only_n,
                    reads_non_dst_node_slots=sc2_non_dst_n,
                )
                return True
            if use_smem_small_table_sc:
                sc_launch_code = f"""      int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      if (blks > 256) blks = 256;
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            elif can_seg_rscatter:
                sc_launch_code = seg_launch_code
            else:
                sc_launch_code = f"""      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);
      {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            sc_pre_zero2 = (
                f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                f"    if (dst_cnt > 0) {{\n      {init_launch}\n    }}\n  }}"
                if sc_chunk_ok2
                else ""
            )
            sc_chunk_body2 = (
                f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                f"    const int64_t src_cnt = {src_cnt_expr};\n"
                f"    if (src_cnt > 0 && dst_cnt > 0) {{\n{sc_launch_code}\n    }}\n  }}"
                if sc_chunk_ok2
                else ""
            )
            sc_mode2_body2 = sc_chunk_body2
            if sc_chunk_ok2 and can_seg_rscatter:
                sc_mode2_body2 = sc_mode2_body2.replace(
                    f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                    f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                )
            elif sc_chunk_ok2 and (not use_smem_small_table_sc):
                sc_mode2_body2 = sc_mode2_body2.replace(
                    f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                    f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                )
            _add_eval(
                f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    if (dst_cnt > 0) {{
      {init_launch}
    }}
    const int64_t src_cnt = {src_cnt_expr};
    if (src_cnt > 0 && dst_cnt > 0) {{
{sc_launch_code}
    }}
  }}""",
                i,
                i,
                sc_w,
                sc_r,
                force_lane0=(i not in dyn_slot_id),
                chunk_sym=src_total.sym if sc_chunk_ok2 else None,
                chunk_kind="accum" if sc_chunk_ok2 else "none",
                pre_zero_stmt=sc_pre_zero2,
                chunk_stmt=sc_chunk_body2,
                mode2_chunk_stmt=sc_mode2_body2,
                reads_dst_only_node_slots=sc2_dst_only_n,
                reads_non_dst_node_slots=sc2_non_dst_n,
            )
        return True

    return False
