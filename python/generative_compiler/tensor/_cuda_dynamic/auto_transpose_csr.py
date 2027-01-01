"""Runtime-cached ``auto_transpose_csr`` builder and atomics-free scatter lowering.

Automatically detects unsorted integer index maps ``idx_k: [S_src] -> [0, S_dst)``
(distinct from any already-sorted CSR index map) that serve as targets of multiple
wide ``runtime_indexed_scatter_add`` sinks, and lowers those scatters to:

1. A lightweight GPU counting-sort builder producing ``(t_row_ptr[N+1], t_perm[E])``
   in ``dynamic_arena`` (~35 us at E=173K on RTX 5090), cached in ``CudaContext``
   and rebuilt only when topology changes (``run_topo=true`` or dynamic active-edge
   filtering ``row_ptr_is_dynamic != 0``).
2. Atomics-free, coalesced gather-reduce kernels over ``t_row_ptr[row]..t_row_ptr[row+1]``
   via ``e = __ldg(t_perm + p)``, supporting both full-extent and chunked/band-tiled
   accumulation with exact fallback when ``N > 1048576`` or ``E > INT32_MAX``.

100% model-agnostic: relies exclusively on TensorIR shapes, index-map usage counts,
and scatter widths.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from ..dynamic_symbolic import SymDim

# Maximum destination-node count supported by the 2-level 256-thread block scan
# (1024 elements/block * 1024 blocks = 1,048,576 nodes). Larger inputs fall back
# cleanly to the atomic scatter kernel at runtime.
TCSR_MAX_NODES = 1048576

# Degree threshold above which a destination row is classified as "heavy" and
# reduced cooperatively across multiple thread blocks instead of serially by a
# single thread/warp (prevents tail-latency cliffs on padded or hub rows).
TCSR_HEAVY_DEG = 512

# Minimum scatter width for which transpose-CSR beats atomicAdd inside multi-chunk
# E-chunking (where `d_perm` is scanned once per chunk). Narrower chunked scatters
# (< 128 floats) stay on `O(E)` segmented L2-hot atomics, while unchunked scatters
# (single `O(E)` pass) always use atomics-free transpose-CSR.
TCSR_CHUNKED_MIN_WIDTH = 128


@dataclass(frozen=True)
class AutoTransposeCsrMap:
    """Metadata for one runtime-cached transpose-CSR index map ``idx_k: [E] -> [0, N)``."""

    map_id: int
    idx_step: int
    idx_slot: int
    idx_dtype: str
    src_sym: str
    dst_sym: str
    src_sid: int
    dst_sid: int
    scatter_steps: frozenset[int]
    total_width: int
    max_width: int


def _sym_product_local(shape: typing.Sequence[SymDim]) -> SymDim:
    sym: str | None = None
    fac = 1
    for d in shape:
        if d.sym is not None:
            sym = d.sym
        fac *= int(d.factor)
    return SymDim(sym, fac)


def _unwrap_index_root(plan: typing.Any, step_idx: int) -> int:
    cur = step_idx
    while (
        plan.steps[cur].node.op in ("reshape", "stop_gradient")
        and len(plan.steps[cur].inputs) == 1
    ):
        cur = plan.steps[cur].inputs[0]
    return cur


def select_auto_transpose_csr_maps(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    dyn_slot_id: typing.Mapping[int, int],
    *,
    excluded_steps: typing.AbstractSet[int],
    excluded_idx_steps: typing.AbstractSet[int],
    min_wide_sinks: int = 3,
    wide_threshold: int = 32,
    min_total_width: int = 128,
) -> tuple[list[AutoTransposeCsrMap], dict[int, AutoTransposeCsrMap]]:
    """Select unsorted index maps eligible for runtime-cached ``auto_transpose_csr``.

    Triggers for an integer index tensor ``idx_k: [S_src] -> [0, S_dst)`` whenever
    it is targeted by at least ``min_wide_sinks`` scatters of width >= ``wide_threshold``
    OR total scattered width across sinks >= ``min_total_width``.

    Returns ``(maps_list, step_to_tcsr_map)``.
    """
    groups: dict[tuple[int, str, str], list[tuple[int, int]]] = {}
    for i, st in enumerate(plan.steps):
        if st.virtual or i in excluded_steps:
            continue
        nd = st.node
        if nd.op != "runtime_indexed_scatter_add":
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if len(st.inputs) != 2 or tuple(nd.attrs.get("axes", ())) != (0,):
            continue
        src_s, map_s = st.inputs
        src_sh = sym_shapes[src_s]
        dst_sh = sym_shapes[i]
        if (
            not src_sh
            or not dst_sh
            or src_sh[0].sym is None
            or int(src_sh[0].factor) != 1
            or not all(d.is_static for d in src_sh[1:])
            or dst_sh[0].sym is None
            or int(dst_sh[0].factor) != 1
            or not all(d.is_static for d in dst_sh[1:])
            or src_sh[0].sym == dst_sh[0].sym
        ):
            continue
        src_tot = _sym_product_local(src_sh)
        dst_tot = _sym_product_local(dst_sh)
        if int(src_tot.factor) != int(dst_tot.factor) or int(src_tot.factor) < 1:
            continue
        idx_root = _unwrap_index_root(plan, map_s)
        if idx_root in excluded_idx_steps or idx_root not in dyn_slot_id:
            continue
        idx_nd = plan.steps[idx_root].node
        if idx_nd.spec.dtype not in ("int64", "int32"):
            continue
        idx_sh = sym_shapes[idx_root]
        if len(idx_sh) != 1 or idx_sh[0] != src_sh[0]:
            continue
        key = (idx_root, src_sh[0].sym, dst_sh[0].sym)
        groups.setdefault(key, []).append((i, int(src_tot.factor)))

    selected: list[AutoTransposeCsrMap] = []
    step_to_map: dict[int, AutoTransposeCsrMap] = {}
    for (idx_root, src_sym, dst_sym), sinks in sorted(groups.items()):
        n_wide = sum(1 for _, w in sinks if w >= wide_threshold)
        tot_w = sum(w for _, w in sinks)
        if n_wide < min_wide_sinks and tot_w < min_total_width:
            continue
        tmap = AutoTransposeCsrMap(
            map_id=len(selected),
            idx_step=idx_root,
            idx_slot=dyn_slot_id[idx_root],
            idx_dtype=str(plan.steps[idx_root].node.spec.dtype),
            src_sym=src_sym,
            dst_sym=dst_sym,
            src_sid=sym_ids[src_sym],
            dst_sid=sym_ids[dst_sym],
            scatter_steps=frozenset(s for s, _ in sinks),
            total_width=tot_w,
            max_width=max(w for _, w in sinks),
        )
        selected.append(tmap)
        for s_i, _ in sinks:
            step_to_map[s_i] = tmap

    return selected, step_to_map


def emit_auto_transpose_csr_infra(
    tcsr_maps: typing.Sequence[AutoTransposeCsrMap],
    *,
    prefix: str,
    alignment: int = 256,
    chunk_sym_id: int = -1,
    chunk_size: int = 0,
) -> tuple[str, str, str, str, str, str]:
    """Emit builder kernels, ``CudaContext`` fields, prepare scratch/commit, and eval build code.

    Returns ``(builder_kernels, ctx_fields, prepare_decls, prepare_scratch_code, prepare_commit_code, eval_build_code)``.
    """
    if not tcsr_maps:
        return "", "", "", "", "", ""

    n_maps = len(tcsr_maps)
    builder_kernels = f"""
__global__ void __launch_bounds__(256) {prefix}tcsr_init_counts(
    int32_t* __restrict__ counts, int32_t n_nodes, int64_t n_edges,
    int32_t* __restrict__ d_valid) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx == 0) {{
    d_valid[0] = (n_nodes > 0 && n_nodes <= {TCSR_MAX_NODES} && n_edges >= 0 && n_edges <= 2147483647LL) ? 1 : 0;
    d_valid[1] = 0;
  }}
  if (idx <= n_nodes) counts[idx] = 0;
}}

template <typename IdxT>
__global__ void __launch_bounds__(256) {prefix}tcsr_histogram(
    const IdxT* __restrict__ map_idx, int64_t n_edges, int32_t n_nodes,
    int32_t* __restrict__ counts, const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0) return;
  const int64_t e = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x;
  if (e >= n_edges) return;
  const int64_t d = static_cast<int64_t>(__ldg(map_idx + e));
  if (d >= 0LL && d < static_cast<int64_t>(n_nodes)) {{
    atomicAdd(counts + static_cast<int32_t>(d), 1);
  }}
}}

// 2-level exclusive prefix sum over 1024-element blocks (handles up to 1,048,576 nodes).
__global__ void __launch_bounds__(256) {prefix}tcsr_excl_scan_blk(
    const int32_t* __restrict__ in_arr,
    int32_t* __restrict__ out_arr,
    int32_t m_len,
    int32_t* __restrict__ blk_sums,
    const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0) return;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int base = static_cast<int>(blockIdx.x) * 1024 + t * 4;
  const int32_t c0 = (base + 0 < m_len) ? in_arr[base + 0] : 0;
  const int32_t c1 = (base + 1 < m_len) ? in_arr[base + 1] : 0;
  const int32_t c2 = (base + 2 < m_len) ? in_arr[base + 2] : 0;
  const int32_t c3 = (base + 3 < m_len) ? in_arr[base + 3] : 0;
  const int32_t s1 = c0;
  const int32_t s2 = s1 + c1;
  const int32_t s3 = s2 + c2;
  const int32_t tot = s3 + c3;
  int32_t w = tot;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {{
    int32_t u = __shfl_up_sync(0xffffffffu, w, d);
    if (lane >= d) w += u;
  }}
  __shared__ int32_t sm_w[8];
  if (lane == 31) sm_w[warp] = w;
  __syncthreads();
  if (warp == 0) {{
    int32_t bw = (lane < 8) ? sm_w[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {{
      int32_t u = __shfl_up_sync(0xffffffffu, bw, d);
      if (lane >= d) bw += u;
    }}
    if (lane < 8) sm_w[lane] = bw;
  }}
  __syncthreads();
  const int32_t warp_pfx = (warp > 0) ? sm_w[warp - 1] : 0;
  const int32_t prev_l = __shfl_up_sync(0xffffffffu, w, 1);
  const int32_t pfx = warp_pfx + ((lane > 0) ? prev_l : 0);
  if (base + 0 < m_len) out_arr[base + 0] = pfx;
  if (base + 1 < m_len) out_arr[base + 1] = pfx + s1;
  if (base + 2 < m_len) out_arr[base + 2] = pfx + s2;
  if (base + 3 < m_len) out_arr[base + 3] = pfx + s3;
  if (t == 255 && blk_sums != nullptr) blk_sums[blockIdx.x] = sm_w[7];
}}

__global__ void __launch_bounds__(256) {prefix}tcsr_apply_scan_and_cursor(
    int32_t* __restrict__ row_ptr,
    int32_t* __restrict__ cursor,
    int32_t m_len,
    const int32_t* __restrict__ blk_pfx,
    int32_t* __restrict__ d_valid,
    int32_t* __restrict__ d_heavy_rows) {{
  if (d_valid[0] == 0) return;
  const int32_t n_nodes = m_len - 1;
  const int32_t pfx = (blk_pfx != nullptr && blockIdx.x > 0) ? blk_pfx[blockIdx.x] : 0;
  const int base = static_cast<int>(blockIdx.x) * 1024 + threadIdx.x * 4;
#pragma unroll
  for (int k = 0; k < 4; ++k) {{
    const int idx = base + k;
    if (idx < m_len) {{
      const int32_t deg = cursor[idx];
      const int32_t v = row_ptr[idx] + pfx;
      row_ptr[idx] = v;
      cursor[idx] = v;
      if (idx < n_nodes && deg > {TCSR_HEAVY_DEG}) {{
        const int32_t hpos = atomicAdd(d_valid + 1, 1);
        d_heavy_rows[hpos] = idx;
      }}
    }}
  }}
}}

template <typename IdxT>
__global__ void __launch_bounds__(256) {prefix}tcsr_scatter_perm(
    const IdxT* __restrict__ map_idx, int64_t n_edges, int32_t n_nodes,
    int32_t* __restrict__ cursor, int32_t* __restrict__ perm,
    const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0) return;
  const int64_t e = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x;
  if (e >= n_edges) return;
  const int64_t d = static_cast<int64_t>(__ldg(map_idx + e));
  if (d >= 0LL && d < static_cast<int64_t>(n_nodes)) {{
    const int32_t pos = atomicAdd(cursor + static_cast<int32_t>(d), 1);
    perm[pos] = static_cast<int32_t>(e);
  }}
}}
"""

    ctx_fields = (
        f"  size_t tcsr_valid_off[{n_maps}] = {{}};\n"
        f"  size_t tcsr_rptr_off[{n_maps}] = {{}};\n"
        f"  size_t tcsr_cursor_off[{n_maps}] = {{}};\n"
        f"  size_t tcsr_heavy_rows_off[{n_maps}] = {{}};\n"
        f"  size_t tcsr_blk_off[{n_maps}] = {{}};\n"
        f"  size_t tcsr_perm_off[{n_maps}] = {{}};\n"
        f"  bool tcsr_built = false;\n"
    )

    prepare_decls = (
        f"  size_t next_tcsr_valid_off[{n_maps}] = {{}};\n"
        f"  size_t next_tcsr_rptr_off[{n_maps}] = {{}};\n"
        f"  size_t next_tcsr_cursor_off[{n_maps}] = {{}};\n"
        f"  size_t next_tcsr_heavy_rows_off[{n_maps}] = {{}};\n"
        f"  size_t next_tcsr_blk_off[{n_maps}] = {{}};\n"
        f"  size_t next_tcsr_perm_off[{n_maps}] = {{}};\n"
    )

    prep_lines: list[str] = []
    for tm in tcsr_maps:
        k = tm.map_id
        prep_lines.append(f"""  if (next_extents[{tm.dst_sid}] > 0) {{
    const size_t n_tc = static_cast<size_t>(next_extents[{tm.dst_sid}]);
    const size_t e_tc = static_cast<size_t>(next_extents[{tm.src_sid}] > 0 ? next_extents[{tm.src_sid}] : 1LL);
    if (n_tc > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t) - 1ULL) return -5;
    if (e_tc > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t)) return -5;
    const size_t rp_bytes_tc = ((n_tc + 1ULL) * sizeof(int32_t) + 255ULL) & ~255ULL;
    const size_t nb_tc = (n_tc + 1024ULL) / 1024ULL;
    const size_t bm_bytes_tc = (nb_tc * sizeof(int32_t) + 255ULL) & ~255ULL;
    const size_t perm_bytes_tc = (e_tc * sizeof(int32_t) + 255ULL) & ~255ULL;
    if (peak > std::numeric_limits<size_t>::max() - {alignment - 1}ULL) return -5;
    peak = (peak + {alignment - 1}ULL) & ~{alignment - 1}ULL;
    next_tcsr_valid_off[{k}] = peak;
    if (256ULL > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += 256ULL;
    next_tcsr_rptr_off[{k}] = peak;
    if (rp_bytes_tc > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += rp_bytes_tc;
    next_tcsr_cursor_off[{k}] = peak;
    if (rp_bytes_tc > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += rp_bytes_tc;
    next_tcsr_heavy_rows_off[{k}] = peak;
    if (rp_bytes_tc > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += rp_bytes_tc;
    next_tcsr_blk_off[{k}] = peak;
    if (bm_bytes_tc > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += bm_bytes_tc;
    next_tcsr_perm_off[{k}] = peak;
    if (perm_bytes_tc > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += perm_bytes_tc;
  }}""")
    prep_commit = (
        "  const bool _tcsr_ext_changed = (std::memcmp(ctx->sym_extents, next_extents, sizeof(next_extents)) != 0);\n"
        "  std::memcpy(ctx->tcsr_valid_off, next_tcsr_valid_off, sizeof(next_tcsr_valid_off));\n"
        "  std::memcpy(ctx->tcsr_rptr_off, next_tcsr_rptr_off, sizeof(next_tcsr_rptr_off));\n"
        "  std::memcpy(ctx->tcsr_cursor_off, next_tcsr_cursor_off, sizeof(next_tcsr_cursor_off));\n"
        "  std::memcpy(ctx->tcsr_heavy_rows_off, next_tcsr_heavy_rows_off, sizeof(next_tcsr_heavy_rows_off));\n"
        "  std::memcpy(ctx->tcsr_blk_off, next_tcsr_blk_off, sizeof(next_tcsr_blk_off));\n"
        "  std::memcpy(ctx->tcsr_perm_off, next_tcsr_perm_off, sizeof(next_tcsr_perm_off));\n"
        "  if (need_realloc || _tcsr_ext_changed) ctx->tcsr_built = false;"
    )

    eval_blocks: list[str] = []
    for tm in tcsr_maps:
        k = tm.map_id
        idx_cty = "int64_t" if tm.idx_dtype == "int64" else "int32_t"
        # When all sinks of this map have width < TCSR_CHUNKED_MIN_WIDTH, the
        # E-chunked execution path stays on O(E) segmented/atomic scatter, so
        # skip rebuilding transpose-CSR when `E > chunk_size` (0.000 ms overhead).
        if (
            chunk_size > 0
            and tm.src_sid == chunk_sym_id
            and tm.max_width < TCSR_CHUNKED_MIN_WIDTH
        ):
            build_cond = (
                f"ctx->sym_extents[{tm.dst_sid}] > 0 && "
                f"ctx->sym_extents[{tm.src_sid}] <= {chunk_size}LL"
            )
        else:
            build_cond = f"ctx->sym_extents[{tm.dst_sid}] > 0"
        eval_blocks.append(f"""    if ({build_cond}) {{
      const int32_t n_tc = static_cast<int32_t>(ctx->sym_extents[{tm.dst_sid}]);
      const int64_t e_tc = ctx->sym_extents[{tm.src_sid}];
      int32_t* d_val_tc = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->tcsr_valid_off[{k}]);
      int32_t* d_rptr_tc = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->tcsr_rptr_off[{k}]);
      int32_t* d_cur_tc = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->tcsr_cursor_off[{k}]);
      int32_t* d_hrows_tc = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->tcsr_heavy_rows_off[{k}]);
      int32_t* d_blk_tc = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->tcsr_blk_off[{k}]);
      int32_t* d_perm_tc = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->tcsr_perm_off[{k}]);
      const {idx_cty}* d_idx_tc = reinterpret_cast<const {idx_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{tm.idx_slot}]);
      {prefix}tcsr_init_counts<<<static_cast<int>((static_cast<int64_t>(n_tc) + 256LL) / 256LL), 256, 0, stream>>>(d_cur_tc, n_tc, e_tc, d_val_tc);
      if (e_tc > 0) {{
        {prefix}tcsr_histogram<{idx_cty}><<<static_cast<int>((e_tc + 255LL) / 256LL), 256, 0, stream>>>(d_idx_tc, e_tc, n_tc, d_cur_tc, d_val_tc);
      }}
      const int32_t m_tc = n_tc + 1;
      const int n_blk_tc = static_cast<int>((m_tc + 1023) / 1024);
      {prefix}tcsr_excl_scan_blk<<<n_blk_tc, 256, 0, stream>>>(d_cur_tc, d_rptr_tc, m_tc, (n_blk_tc > 1 ? d_blk_tc : nullptr), d_val_tc);
      if (n_blk_tc > 1) {{
        {prefix}tcsr_excl_scan_blk<<<1, 256, 0, stream>>>(d_blk_tc, d_blk_tc, n_blk_tc, nullptr, d_val_tc);
      }}
      {prefix}tcsr_apply_scan_and_cursor<<<n_blk_tc, 256, 0, stream>>>(d_rptr_tc, d_cur_tc, m_tc, (n_blk_tc > 1 ? d_blk_tc : nullptr), d_val_tc, d_hrows_tc);
      if (e_tc > 0) {{
        {prefix}tcsr_scatter_perm<{idx_cty}><<<static_cast<int>((e_tc + 255LL) / 256LL), 256, 0, stream>>>(d_idx_tc, e_tc, n_tc, d_cur_tc, d_perm_tc, d_val_tc);
      }}
    }}""")

    eval_build_code = (
        "  if (run_topo || (ctx->csr.row_ptr_is_dynamic != 0) || !ctx->tcsr_built) {\n"
        + "\n".join(eval_blocks)
        + "\n    ctx->tcsr_built = true;\n  }"
    )
    return (
        builder_kernels,
        ctx_fields,
        prepare_decls,
        "\n".join(prep_lines),
        prep_commit,
        eval_build_code,
    )


def emit_tcsr_rscatter_kernels_and_launch(
    *,
    step_idx: int,
    tmap: AutoTransposeCsrMap,
    w_sc: int,
    dtype: str,
    ty: str,
    zero_lit: str,
    kname: str,
    seg_kname: str,
    can_seg_rscatter: bool,
    seg_launch_code: str,
    dst_ptr_dev: str,
    dst_ptr_host: str,
    dst_cnt_expr: str,
    src_cnt_expr: str,
    sl_params: str,
    sl_args: str,
    sym_params: str,
    sym_args: str,
    pre_csr_val: list[str],
    val_csr: str,
    src_csr_base: int,
    src_csr_flat_ok: bool,
    hoisted_concat_branches: list[tuple[int, int, str, int, bool]] | None,
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: frozenset[int] | set[int],
    use_bf16_gemm: bool,
    prefix: str,
    sc_chunk_ok: bool,
    init_launch: str,
    auto_zero_prefix: str,
) -> tuple[list[str], str, str, str, str]:
    """Emit atomics-free transpose-CSR scatter kernels and full/chunk/mode2 launch code.

    Returns ``(kernel_defs_to_add, full_stmt, pre_zero_stmt, chunk_stmt, mode2_chunk_stmt)``.
    """
    k_id = tmap.map_id
    n_sid = tmap.dst_sid
    src_sid = tmap.src_sid
    tcsr_kname = f"{kname}_tcsr"
    lowp_ty = "__nv_bfloat16" if use_bf16_gemm else "__half"
    lowp_1_to_f = "__bfloat162float" if use_bf16_gemm else "__half2float"
    lowp2_ty = "__nv_bfloat162" if use_bf16_gemm else "__half2"
    lowp2_f2 = "__bfloat1622float2" if use_bf16_gemm else "__half22float2"

    defs: list[str] = []
    use_warp_tcsr = 1 <= w_sc <= 8

    # Common edge-range decoder for chunked / receiver-band accumulation.
    band_decode = """  if (accum_only && edge_beg < 0) {
    const int32_t _bn0 = -1 - edge_beg;
    const int32_t _bn1 = edge_end;
    edge_beg = __ldg(d_band_rptr + _bn0);
    edge_end = __ldg(d_band_rptr + _bn1);
  }"""

    def _emit_tcsr_edge_loop(eg_start: str, eg_step: str, indent: str = "  ") -> str:
        if hoisted_concat_branches is not None:
            lines_c: list[str] = []
            for b_idx, (c_lo, c_hi, d_off_v, ch_w, ch_lowp) in enumerate(
                hoisted_concat_branches
            ):
                kw = "if" if b_idx == 0 else "else if"
                lines_c.append(f"{indent}{kw} (col < {c_hi}LL) {{")
                c_loc = "col" if c_lo == 0 else f"(col - {c_lo}LL)"
                if ch_lowp:
                    lines_c.append(
                        f"{indent}  const {lowp_ty}* __restrict__ sp = reinterpret_cast<const {lowp_ty}*>(dyn_arena + {d_off_v}) + {c_loc};"
                    )
                    ld_e = f"{lowp_1_to_f}(__ldg(sp + static_cast<int64_t>(le) * {ch_w}LL))"
                else:
                    lines_c.append(
                        f"{indent}  const {ty}* __restrict__ sp = reinterpret_cast<const {ty}*>(dyn_arena + {d_off_v}) + {c_loc};"
                    )
                    ld_e = f"__ldg(sp + static_cast<int64_t>(le) * {ch_w}LL)"
                lines_c.append(
                    f"{indent}  if (accum_only) {{\n"
                    f"{indent}    for (int32_t p = beg + {eg_start}; p < end; p += {eg_step}) {{\n"
                    f"{indent}      const int32_t ge = __ldg(d_perm + p);\n"
                    f"{indent}      if (ge >= edge_beg && ge < edge_end) {{ const int32_t le = ge - edge_beg; acc += {ld_e}; }}\n"
                    f"{indent}    }}\n"
                    f"{indent}  }} else {{\n"
                    f"{indent}    for (int32_t p = beg + {eg_start}; p < end; p += {eg_step}) {{\n"
                    f"{indent}      const int32_t le = __ldg(d_perm + p);\n"
                    f"{indent}      acc += {ld_e};\n"
                    f"{indent}    }}\n"
                    f"{indent}  }}"
                )
                lines_c.append(f"{indent}}}")
            return "\n".join(lines_c)
        inner_pre = "\n".join(f"{indent}      {p}" for p in pre_csr_val)
        return (
            f"{indent}if (accum_only) {{\n"
            f"{indent}  for (int32_t p = beg + {eg_start}; p < end; p += {eg_step}) {{\n"
            f"{indent}    const int32_t ge = __ldg(d_perm + p);\n"
            f"{indent}    if (ge >= edge_beg && ge < edge_end) {{\n"
            f"{indent}      const int64_t idx = static_cast<int64_t>(ge - edge_beg) * kW + col;\n"
            f"{inner_pre}\n"
            f"{indent}      acc += ({val_csr});\n"
            f"{indent}    }}\n"
            f"{indent}  }}\n"
            f"{indent}}} else {{\n"
            f"{indent}  for (int32_t p = beg + {eg_start}; p < end; p += {eg_step}) {{\n"
            f"{indent}    const int64_t idx = static_cast<int64_t>(__ldg(d_perm + p)) * kW + col;\n"
            f"{inner_pre}\n"
            f"{indent}    acc += ({val_csr});\n"
            f"{indent}  }}\n"
            f"{indent}}}"
        )

    heavy_kname = f"{tcsr_kname}_heavy"
    heavy_launch_grid = "const int h_blks_tc = std::min<int>(256, std::max<int>(64, ctx->sm_count * 2));"
    # Emit one general 8-warp-per-block cooperative heavy-row reduction kernel
    # (for rows with degree > TCSR_HEAVY_DEG, e.g. padded Verlet rows or hub nodes).
    # Early-exits in one instruction when `d_valid[1] <= 0`.
    if (
        not use_warp_tcsr
        and src_csr_flat_ok
        and (src_csr_base not in fp16_dyn_steps)
        and w_sc >= 16
        and (w_sc % 4) == 0
    ):
        kw4_h = w_sc // 4
        src_sl_h = dyn_slot_id[src_csr_base]
        defs.append(f"""
__global__ void __launch_bounds__(256, 2) {heavy_kname}(
    const int32_t* __restrict__ d_heavy_rows,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && (d_valid[0] == 0 || d_valid[1] <= 0)) return;
  const int32_t nh = __ldg(d_valid + 1);
  if (nh <= 0) return;
{band_decode}
  constexpr int32_t kW4 = {kw4_h};
  __shared__ float sm_h[8][32][4];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t stride_e = static_cast<int32_t>(gridDim.x) * 8;
  const int32_t start_off = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
  for (int32_t hi = 0; hi < nh; ++hi) {{
    const int32_t row = __ldg(d_heavy_rows + hi);
    const int32_t beg = __ldg(d_row_ptr + row);
    const int32_t end = __ldg(d_row_ptr + row + 1);
    float* __restrict__ dp_row = ({dst_ptr_dev}) + static_cast<int64_t>(row) * {w_sc}LL;
    for (int32_t c_base = 0; c_base < kW4; c_base += 32) {{
      const int32_t col4 = c_base + lane;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      if (col4 < kW4) {{
        const float4* __restrict__ sp = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{src_sl_h}) + col4;
        if (accum_only) {{
          for (int32_t p = beg + start_off; p < end; p += stride_e) {{
            const int32_t ge = __ldg(d_perm + p);
            if (ge >= edge_beg && ge < edge_end) {{
              const float4 v = __ldg(sp + static_cast<int64_t>(ge - edge_beg) * static_cast<int64_t>(kW4));
              a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
            }}
          }}
        }} else {{
          for (int32_t p = beg + start_off; p < end; p += stride_e) {{
            const float4 v = __ldg(sp + static_cast<int64_t>(__ldg(d_perm + p)) * static_cast<int64_t>(kW4));
            a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
          }}
        }}
      }}
      sm_h[warp_id][lane][0] = a0;
      sm_h[warp_id][lane][1] = a1;
      sm_h[warp_id][lane][2] = a2;
      sm_h[warp_id][lane][3] = a3;
      __syncthreads();
      if (warp_id == 0 && col4 < kW4) {{
        float s0 = sm_h[0][lane][0], s1 = sm_h[0][lane][1], s2 = sm_h[0][lane][2], s3 = sm_h[0][lane][3];
#pragma unroll
        for (int w = 1; w < 8; ++w) {{
          s0 += sm_h[w][lane][0];
          s1 += sm_h[w][lane][1];
          s2 += sm_h[w][lane][2];
          s3 += sm_h[w][lane][3];
        }}
        const int32_t c_out = col4 * 4;
        if (s0 != 0.0f) atomicAdd(dp_row + c_out + 0, s0);
        if (s1 != 0.0f) atomicAdd(dp_row + c_out + 1, s1);
        if (s2 != 0.0f) atomicAdd(dp_row + c_out + 2, s2);
        if (s3 != 0.0f) atomicAdd(dp_row + c_out + 3, s3);
      }}
      __syncthreads();
    }}
  }}
}}
""")
    elif (
        not use_warp_tcsr
        and src_csr_flat_ok
        and (src_csr_base in fp16_dyn_steps)
        and w_sc >= 32
        and (w_sc % 4) == 0
    ):
        kw4_h = w_sc // 4
        src_sl_h = dyn_slot_id[src_csr_base]
        defs.append(f"""
__global__ void __launch_bounds__(256) {heavy_kname}(
    const int32_t* __restrict__ d_heavy_rows,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && (d_valid[0] == 0 || d_valid[1] <= 0)) return;
  const int32_t nh = __ldg(d_valid + 1);
  if (nh <= 0) return;
{band_decode}
  constexpr int64_t kW4 = {kw4_h}LL;
  __shared__ float sm_h[8][32][4];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t stride_e = static_cast<int32_t>(gridDim.x) * 8;
  const int32_t start_off = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
  for (int32_t hi = 0; hi < nh; ++hi) {{
    const int32_t row = __ldg(d_heavy_rows + hi);
    const int32_t beg = __ldg(d_row_ptr + row);
    const int32_t end = __ldg(d_row_ptr + row + 1);
    float* __restrict__ dp_row = ({dst_ptr_dev}) + static_cast<int64_t>(row) * {w_sc}LL;
    for (int64_t c_base = 0; c_base < kW4; c_base += 32LL) {{
      const int64_t col4 = c_base + lane;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      if (col4 < kW4) {{
        const uint2* __restrict__ sp = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{src_sl_h}) + col4;
        if (accum_only) {{
          for (int32_t p = beg + start_off; p < end; p += stride_e) {{
            const int32_t ge = __ldg(d_perm + p);
            if (ge >= edge_beg && ge < edge_end) {{
              const uint2 u = __ldg(sp + static_cast<int64_t>(ge - edge_beg) * kW4);
              const float2 f0 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.x));
              const float2 f1 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.y));
              a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
            }}
          }}
        }} else {{
          for (int32_t p = beg + start_off; p < end; p += stride_e) {{
            const uint2 u = __ldg(sp + static_cast<int64_t>(__ldg(d_perm + p)) * kW4);
            const float2 f0 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.x));
            const float2 f1 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.y));
            a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
          }}
        }}
      }}
      sm_h[warp_id][lane][0] = a0;
      sm_h[warp_id][lane][1] = a1;
      sm_h[warp_id][lane][2] = a2;
      sm_h[warp_id][lane][3] = a3;
      __syncthreads();
      if (warp_id == 0 && col4 < kW4) {{
        float s0 = sm_h[0][lane][0], s1 = sm_h[0][lane][1], s2 = sm_h[0][lane][2], s3 = sm_h[0][lane][3];
#pragma unroll
        for (int w = 1; w < 8; ++w) {{
          s0 += sm_h[w][lane][0];
          s1 += sm_h[w][lane][1];
          s2 += sm_h[w][lane][2];
          s3 += sm_h[w][lane][3];
        }}
        if (s0 != 0.0f) atomicAdd(dp_row + col4 * 4LL + 0LL, s0);
        if (s1 != 0.0f) atomicAdd(dp_row + col4 * 4LL + 1LL, s1);
        if (s2 != 0.0f) atomicAdd(dp_row + col4 * 4LL + 2LL, s2);
        if (s3 != 0.0f) atomicAdd(dp_row + col4 * 4LL + 3LL, s3);
      }}
      __syncthreads();
    }}
  }}
}}
""")
    else:
        defs.append(f"""
__global__ void __launch_bounds__(256) {heavy_kname}(
    const int32_t* __restrict__ d_heavy_rows,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && (d_valid[0] == 0 || d_valid[1] <= 0)) return;
  const int32_t nh = __ldg(d_valid + 1);
  if (nh <= 0) return;
{band_decode}
  constexpr int64_t kW = {w_sc}LL;
  __shared__ {ty} sm_h[8][32];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t stride_e = static_cast<int32_t>(gridDim.x) * 8;
  const int32_t start_off = static_cast<int32_t>(blockIdx.x) * 8 + warp_id;
  for (int32_t hi = 0; hi < nh; ++hi) {{
    const int32_t row = __ldg(d_heavy_rows + hi);
    const int32_t beg = __ldg(d_row_ptr + row);
    const int32_t end = __ldg(d_row_ptr + row + 1);
    {ty}* __restrict__ dp_row = ({dst_ptr_dev}) + static_cast<int64_t>(row) * kW;
    for (int64_t c_base = 0; c_base < kW; c_base += 32LL) {{
      const int64_t col = c_base + lane;
      {ty} acc = {zero_lit};
      if (col < kW) {{
{_emit_tcsr_edge_loop("start_off", "stride_e", "        ")}
      }}
      sm_h[warp_id][lane] = acc;
      __syncthreads();
      if (warp_id == 0 && col < kW) {{
        {ty} s = sm_h[0][lane];
#pragma unroll
        for (int w = 1; w < 8; ++w) s += sm_h[w][lane];
        if (s != {zero_lit}) atomicAdd(dp_row + col, s);
      }}
      __syncthreads();
    }}
  }}
}}
""")

    heavy_full_call = (
        f"{heavy_launch_grid}\n"
        f"        {heavy_kname}<<<h_blks_tc, 256, 0, stream>>>(d_hrows_tc, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"
    )
    heavy_chunk_call = (
        f"{heavy_launch_grid}\n"
        f"        {heavy_kname}<<<h_blks_tc, 256, 0, stream>>>(d_hrows_tc, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"
    )
    heavy_mode2_call = (
        f"{heavy_launch_grid}\n"
        f"        {heavy_kname}<<<h_blks_tc, 256, 0, stream>>>(d_hrows_tc, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);"
    )

    if use_warp_tcsr:
        k_sub_w = 32 // w_sc
        k_active = k_sub_w * w_sc
        shfl_lines: list[str] = []
        rem_g = k_sub_w
        while rem_g > 1:
            stride_g = (rem_g + 1) // 2
            active_recv = rem_g - stride_g
            shfl_lines.append(
                f"  {{ const {ty} v_sh = __shfl_down_sync(0xffffffffu, acc, {stride_g * w_sc});"
                f" if (eg < {active_recv}) {{ acc += v_sh; }} }}"
            )
            rem_g = stride_g
        col_expr = "0" if w_sc == 1 else f"(lane % {w_sc})"
        eg_expr = "lane" if w_sc == 1 else f"(lane / {w_sc})"
        lane_guard = "" if k_active == 32 else f"if (lane < {k_active}) "
        inner_pre_w = "\n".join(f"        {p}" for p in pre_csr_val)
        defs.append(f"""
__global__ void __launch_bounds__(256) {tcsr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && *d_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 8 + warp_in_blk;
  if (row >= n_nodes) return;
{band_decode}
  const int col = {col_expr};
  const int eg = {eg_expr};
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  if (end - beg > {TCSR_HEAVY_DEG}) {{
    if (!accum_only && lane < {w_sc}) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = {zero_lit};
    return;
  }}
  {ty} acc = {zero_lit};
  {lane_guard}{{
    if (accum_only) {{
      for (int32_t p = beg + eg; p < end; p += {k_sub_w}) {{
        const int32_t ge = __ldg(d_perm + p);
        if (ge >= edge_beg && ge < edge_end) {{
          const int64_t idx = static_cast<int64_t>(ge - edge_beg) * kW + col;
{inner_pre_w}
          acc += ({val_csr});
        }}
      }}
    }} else {{
      for (int32_t p = beg + eg; p < end; p += {k_sub_w}) {{
        const int64_t idx = static_cast<int64_t>(__ldg(d_perm + p)) * kW + col;
{inner_pre_w}
        acc += ({val_csr});
      }}
    }}
  }}
{chr(10).join(shfl_lines)}
  if (lane < {w_sc}) {{
    if (accum_only) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] += acc;
    else ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + lane] = acc;
  }}
}}
""")
        tcsr_full_launch = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) + 7LL) / 8LL);
        {tcsr_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
        {heavy_full_call}"""
        tcsr_chunk_launch = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) + 7LL) / 8LL);
        {tcsr_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
        {heavy_chunk_call}"""
        tcsr_mode2_launch = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) + 7LL) / 8LL);
        {tcsr_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);
        {heavy_mode2_call}"""
    else:
        can_vec4_tc = (
            src_csr_flat_ok
            and (src_csr_base in fp16_dyn_steps)
            and (w_sc >= 32)
            and (w_sc % 4 == 0)
        )
        can_vec2_tc = (
            (not can_vec4_tc)
            and src_csr_flat_ok
            and (src_csr_base in fp16_dyn_steps)
            and (w_sc >= 16)
            and (w_sc % 2 == 0)
        )
        can_f32_vec4_tc = (
            (not can_vec4_tc)
            and (not can_vec2_tc)
            and src_csr_flat_ok
            and (src_csr_base not in fp16_dyn_steps)
            and (w_sc >= 16)
            and (w_sc % 4 == 0)
        )
        if can_vec4_tc:
            tc_v4_kname = f"{tcsr_kname}_v4"
            kw4 = w_sc // 4
            src_sl = dyn_slot_id[src_csr_base]
            defs.append(f"""
__global__ void __launch_bounds__(256) {tc_v4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && *d_valid == 0) return;
  constexpr int64_t kW4 = {kw4}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (tid >= total4) return;
{band_decode}
  const int32_t row = static_cast<int32_t>(tid / kW4);
  const int64_t col4 = tid - static_cast<int64_t>(row) * kW4;
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (end - beg > {TCSR_HEAVY_DEG}) {{
    if (!accum_only) dp[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }}
  const uint2* __restrict__ sp = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{src_sl}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (accum_only) {{
    for (int32_t p = beg; p < end; ++p) {{
      const int32_t ge = __ldg(d_perm + p);
      if (ge >= edge_beg && ge < edge_end) {{
        const uint2 u = __ldg(sp + static_cast<int64_t>(ge - edge_beg) * kW4);
        const float2 f0 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.x));
        const float2 f1 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.y));
        a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
      }}
    }}
  }} else {{
    for (int32_t p = beg; p < end; ++p) {{
      const uint2 u = __ldg(sp + static_cast<int64_t>(__ldg(d_perm + p)) * kW4);
      const float2 f0 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.x));
      const float2 f1 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u.y));
      a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
    }}
  }}
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
            tcsr_wide_full = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw4}LL + 255LL) / 256LL);
        {tc_v4_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_chunk = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw4}LL + 255LL) / 256LL);
        {tc_v4_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_mode2 = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw4}LL + 255LL) / 256LL);
        {tc_v4_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);"""
        elif can_vec2_tc:
            tc_v2_kname = f"{tcsr_kname}_v2"
            kw2 = w_sc // 2
            src_sl = dyn_slot_id[src_csr_base]
            defs.append(f"""
__global__ void __launch_bounds__(256) {tc_v2_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && *d_valid == 0) return;
  constexpr int64_t kW2 = {kw2}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total2 = static_cast<int64_t>(n_nodes) * kW2;
  if (tid >= total2) return;
{band_decode}
  const int32_t row = static_cast<int32_t>(tid / kW2);
  const int64_t col2 = tid - static_cast<int64_t>(row) * kW2;
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  float2* __restrict__ dp = reinterpret_cast<float2*>({dst_ptr_dev});
  if (end - beg > {TCSR_HEAVY_DEG}) {{
    if (!accum_only) dp[tid] = make_float2(0.0f, 0.0f);
    return;
  }}
  const uint32_t* __restrict__ sp = reinterpret_cast<const uint32_t*>(dyn_arena + dyn_off_{src_sl}) + col2;
  float a0 = 0.0f, a1 = 0.0f;
  if (accum_only) {{
    for (int32_t p = beg; p < end; ++p) {{
      const int32_t ge = __ldg(d_perm + p);
      if (ge >= edge_beg && ge < edge_end) {{
        const uint32_t u = __ldg(sp + static_cast<int64_t>(ge - edge_beg) * kW2);
        const float2 f0 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u));
        a0 += f0.x; a1 += f0.y;
      }}
    }}
  }} else {{
    for (int32_t p = beg; p < end; ++p) {{
      const uint32_t u = __ldg(sp + static_cast<int64_t>(__ldg(d_perm + p)) * kW2);
      const float2 f0 = {lowp2_f2}(*reinterpret_cast<const {lowp2_ty}*>(&u));
      a0 += f0.x; a1 += f0.y;
    }}
  }}
  if (accum_only) {{
    float2 cur = dp[tid];
    cur.x += a0; cur.y += a1;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float2(a0, a1);
  }}
}}
""")
            tcsr_wide_full = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw2}LL + 255LL) / 256LL);
        {tc_v2_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_chunk = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw2}LL + 255LL) / 256LL);
        {tc_v2_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_mode2 = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw2}LL + 255LL) / 256LL);
        {tc_v2_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);"""
        elif can_f32_vec4_tc:
            tc_f4_kname = f"{tcsr_kname}_f4"
            kw4 = w_sc // 4
            src_sl = dyn_slot_id[src_csr_base]
            defs.append(f"""
__global__ void __launch_bounds__(256) {tc_f4_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && *d_valid == 0) return;
  constexpr int64_t kW4 = {kw4}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total4 = static_cast<int64_t>(n_nodes) * kW4;
  if (tid >= total4) return;
{band_decode}
  const int32_t row = static_cast<int32_t>(tid / kW4);
  const int64_t col4 = tid - static_cast<int64_t>(row) * kW4;
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  float4* __restrict__ dp = reinterpret_cast<float4*>({dst_ptr_dev});
  if (end - beg > {TCSR_HEAVY_DEG}) {{
    if (!accum_only) dp[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }}
  const float4* __restrict__ sp = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{src_sl}) + col4;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  if (accum_only) {{
    for (int32_t p = beg; p < end; ++p) {{
      const int32_t ge = __ldg(d_perm + p);
      if (ge >= edge_beg && ge < edge_end) {{
        const float4 v = __ldg(sp + static_cast<int64_t>(ge - edge_beg) * kW4);
        a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
      }}
    }}
  }} else {{
    for (int32_t p = beg; p < end; ++p) {{
      const float4 v = __ldg(sp + static_cast<int64_t>(__ldg(d_perm + p)) * kW4);
      a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
    }}
  }}
  if (accum_only) {{
    float4 cur = dp[tid];
    cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
    dp[tid] = cur;
  }} else {{
    dp[tid] = make_float4(a0, a1, a2, a3);
  }}
}}
""")
            tcsr_wide_full = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw4}LL + 255LL) / 256LL);
        {tc_f4_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_chunk = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw4}LL + 255LL) / 256LL);
        {tc_f4_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_mode2 = f"""const int blks_tc = static_cast<int>((static_cast<int64_t>(n_tc_nodes) * {kw4}LL + 255LL) / 256LL);
        {tc_f4_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);"""
        else:
            defs.append(f"""
__global__ void __launch_bounds__(256) {tcsr_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && *d_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = static_cast<int64_t>(n_nodes) * kW;
  if (tid >= total) return;
{band_decode}
  const int32_t row = static_cast<int32_t>(tid / kW);
  const int64_t col = tid - static_cast<int64_t>(row) * kW;
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  if (end - beg > {TCSR_HEAVY_DEG}) {{
    if (!accum_only) ({dst_ptr_dev})[tid] = {zero_lit};
    return;
  }}
  {ty} acc = {zero_lit};
{_emit_tcsr_edge_loop("0", "1", "  ")}
  if (accum_only) ({dst_ptr_dev})[tid] += acc;
  else ({dst_ptr_dev})[tid] = acc;
}}
""")
            tcsr_wide_full = f"""const int blks_tc = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {tcsr_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_chunk = f"""const int blks_tc = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {tcsr_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});"""
            tcsr_wide_mode2 = f"""const int blks_tc = static_cast<int>((dst_cnt + 255LL) / 256LL);
        {tcsr_kname}<<<blks_tc, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);"""

        if 9 <= w_sc <= 128:
            k_sub_sm = 256 // w_sc
            k_act_sm = k_sub_sm * w_sc
            tc_sm_kname = f"{tcsr_kname}_sm"
            defs.append(f"""
__global__ void __launch_bounds__(256) {tc_sm_kname}(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_perm,
    const int32_t* __restrict__ d_valid,
    int32_t edge_beg,
    int32_t edge_end,
    int accum_only,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params},
    const int32_t* __restrict__ d_band_rptr = nullptr) {{
  if (d_valid != nullptr && *d_valid == 0) return;
  constexpr int64_t kW = {w_sc}LL;
  constexpr int kSub = {k_sub_sm};
  __shared__ {ty} sm_acc[{k_act_sm}];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_nodes) return;
{band_decode}
  const int32_t beg = __ldg(d_row_ptr + row);
  const int32_t end = __ldg(d_row_ptr + row + 1);
  const int tid_b = threadIdx.x;
  if (end - beg > {TCSR_HEAVY_DEG}) {{
    if (!accum_only && tid_b < {w_sc}) ({dst_ptr_dev})[static_cast<int64_t>(row) * kW + tid_b] = {zero_lit};
    return;
  }}
  if (tid_b < {k_act_sm}) {{
    const int eg = tid_b / {w_sc};
    const int64_t col = static_cast<int64_t>(tid_b - eg * {w_sc});
    {ty} acc = {zero_lit};
{_emit_tcsr_edge_loop("eg", "kSub", "    ")}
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
            tcsr_full_launch = f"""if (n_tc_nodes <= 512) {{
        {tc_sm_kname}<<<n_tc_nodes, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, 0, 2147483647, 0, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }} else {{
        {tcsr_wide_full}
      }}
        {heavy_full_call}"""
            tcsr_chunk_launch = f"""if (n_tc_nodes <= 512) {{
        {tc_sm_kname}<<<n_tc_nodes, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, static_cast<int32_t>(_s0), static_cast<int32_t>(_s0 + _s_len), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }} else {{
        {tcsr_wide_chunk}
      }}
        {heavy_chunk_call}"""
            tcsr_mode2_launch = f"""if (n_tc_nodes <= 512) {{
        {tc_sm_kname}<<<n_tc_nodes, 256, 0, stream>>>(n_tc_nodes, d_rptr_tc, d_perm_tc, d_val_tc, -1 - static_cast<int32_t>(_n0), static_cast<int32_t>(_n1), 1, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb);
      }} else {{
        {tcsr_wide_mode2}
      }}
        {heavy_mode2_call}"""
        else:
            tcsr_full_launch = f"{tcsr_wide_full}\n        {heavy_full_call}"
            tcsr_chunk_launch = f"{tcsr_wide_chunk}\n        {heavy_chunk_call}"
            tcsr_mode2_launch = f"{tcsr_wide_mode2}\n        {heavy_mode2_call}"

    # Fallback atomic launch (guarded by `d_val_tc != 0`, so 0-work early return on normal path).
    if can_seg_rscatter:
        fb_launch = f"""      const int64_t n_seg_e = ctx->sym_extents[{src_sid}];
      const int64_t n_seg_d = ctx->sym_extents[{n_sid}];
      if (n_seg_e > 0 && n_seg_d > 0) {{
        const unsigned int gx_skip = std::min<unsigned int>(static_cast<unsigned int>((n_seg_e + 31LL) / 32LL), static_cast<unsigned int>(std::max(64, ctx->sm_count)));
        dim3 grid_seg(gx_skip, {(w_sc + 31) // 32}u);
        {seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, d_val_tc, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}"""
        fb_mode2_launch = fb_launch.replace(
            f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, d_val_tc, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
            f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, d_val_tc, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
        )
    else:
        fb_launch = f"""      const int64_t src_cnt = {src_cnt_expr};
      if (src_cnt > 0) {{
        const int blks = std::min<int>(static_cast<int>((src_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4));
        {kname}<<<blks, 256, 0, stream>>>(src_cnt, d_val_tc, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
      }}"""
        fb_mode2_launch = fb_launch.replace(
            f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, d_val_tc, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
            f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, d_val_tc, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
        )

    zero_if_inv = (
        f"{auto_zero_prefix}auto_csr_zero_if_invalid_f32<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>({dst_ptr_host}, dst_cnt, d_val_tc);"
        if dtype == "float32"
        else f"{auto_zero_prefix}auto_csr_zero_if_invalid_f64<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>({dst_ptr_host}, dst_cnt, d_val_tc);"
    )

    full_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_tc_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid}]);
    if (dst_cnt > 0 && n_tc_nodes > 0) {{
      if (ctx->sym_extents[{n_sid}] <= {TCSR_MAX_NODES}LL && ctx->sym_extents[{src_sid}] <= 2147483647LL) {{
        const int32_t* d_val_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_valid_off[{k_id}]);
        const int32_t* d_rptr_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_rptr_off[{k_id}]);
        const int32_t* d_perm_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_perm_off[{k_id}]);
        const int32_t* d_hrows_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_heavy_rows_off[{k_id}]);
        {tcsr_full_launch}
      }} else {{
        {init_launch}
        const int32_t* d_val_tc = nullptr;
{fb_launch}
      }}
    }}
  }}"""

    pre_zero_stmt = (
        f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
        f"    if (dst_cnt > 0) {{\n      {init_launch}\n    }}\n  }}"
        if sc_chunk_ok
        else ""
    )

    if sc_chunk_ok:
        if w_sc >= TCSR_CHUNKED_MIN_WIDTH:
            chunk_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_tc_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid}]);
    if (dst_cnt > 0 && n_tc_nodes > 0) {{
      if (ctx->sym_extents[{n_sid}] <= {TCSR_MAX_NODES}LL && ctx->sym_extents[{src_sid}] <= 2147483647LL) {{
        const int32_t* d_val_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_valid_off[{k_id}]);
        const int32_t* d_rptr_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_rptr_off[{k_id}]);
        const int32_t* d_perm_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_perm_off[{k_id}]);
        const int32_t* d_hrows_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_heavy_rows_off[{k_id}]);
        {tcsr_chunk_launch}
      }} else {{
        const int32_t* d_val_tc = nullptr;
{fb_launch}
      }}
    }}
  }}"""
            mode2_chunk_stmt = f"""  {{
    const int64_t dst_cnt = {dst_cnt_expr};
    const int32_t n_tc_nodes = static_cast<int32_t>(ctx->sym_extents[{n_sid}]);
    if (dst_cnt > 0 && n_tc_nodes > 0) {{
      if (ctx->sym_extents[{n_sid}] <= {TCSR_MAX_NODES}LL && ctx->sym_extents[{src_sid}] <= 2147483647LL) {{
        const int32_t* d_val_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_valid_off[{k_id}]);
        const int32_t* d_rptr_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_rptr_off[{k_id}]);
        const int32_t* d_perm_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_perm_off[{k_id}]);
        const int32_t* d_hrows_tc = reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->tcsr_heavy_rows_off[{k_id}]);
        {tcsr_mode2_launch}
      }} else {{
        const int32_t* d_val_tc = nullptr;
{fb_mode2_launch}
      }}
    }}
  }}"""
        else:
            # Narrow E-chunked scatter (`W < 128`): stay on the exact O(E)
            # segmented/atomic scatter launch to avoid O(C * E) redundant
            # transpose-CSR scans across chunks with zero grid throttling.
            if can_seg_rscatter:
                chunk_stmt = f"  {{\n{seg_launch_code}\n  }}"
                mode2_chunk_stmt = chunk_stmt.replace(
                    f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                    f"{seg_kname}<<<grid_seg, 256, 0, stream>>>(n_seg_e, n_seg_d, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                )
            else:
                chunk_stmt = (
                    f"  {{\n    const int64_t dst_cnt = {dst_cnt_expr};\n"
                    f"    const int64_t src_cnt = {src_cnt_expr};\n"
                    f"    if (src_cnt > 0 && dst_cnt > 0) {{\n"
                    f"      const int blks = static_cast<int>((src_cnt + 255LL) / 256LL);\n"
                    f"      {kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});\n"
                    f"    }}\n  }}"
                )
                mode2_chunk_stmt = chunk_stmt.replace(
                    f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});",
                    f"{kname}<<<blks, 256, 0, stream>>>(src_cnt, nullptr, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args}, _d_rptr_rb, _n0, _n1);",
                )
    else:
        chunk_stmt = ""
        mode2_chunk_stmt = ""

    _ = (step_idx, seg_launch_code, prefix, zero_if_inv)
    return defs, full_stmt, pre_zero_stmt, chunk_stmt, mode2_chunk_stmt
