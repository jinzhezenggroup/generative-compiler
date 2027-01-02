"""Shared non-kernel CUDA snippet builders for dynamic-K GEMM emitters.

Factors repeated WMMA, FP32 64x64 SIMT, narrow-shape warp-shuffle, and
``cp.async`` double-buffered loop boilerplate across :mod:`dynk_dual_sum`,
:mod:`dynk_gemm_templates`, and :mod:`dynk_prologue`.

All helpers in this module emit device-function snippets or kernel body
fragments only (never kernel entry headers), preserving the repository's
compiler-boundary ratchet invariants.
"""

from __future__ import annotations

WMMA_DEFAULT_KBK = "(kMN_T == 1) ? 128 : ((kMN_T == 16 || BN == 128) ? 32 : 64)"


def emit_dynk_cp_async_helper(prefix: str) -> str:
    """Emit the SM80+ 16-byte predicated ``cp.async.cg`` device helper."""
    return f"""
__device__ __forceinline__ void {prefix}dynk_cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool pred) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#endif
}}
"""


def _emit_dynk_lowp_specializations(
    prefix: str,
    *,
    ty: str,
    ty2: str,
    zero_expr: str,
    from_f32_expr: str,
    to_f32_expr: str,
    to_f2_fn: str,
) -> str:
    """Emit ``dynk_zero``/``dynk_from_f32``/``dynk_to_f32``/``dynk_load4`` for one lowp type."""
    return f"""template <>
__device__ __forceinline__ {ty} {prefix}dynk_zero<{ty}>() {{
  return {zero_expr};
}}
template <>
__device__ __forceinline__ {ty} {prefix}dynk_from_f32<{ty}>(float v) {{
  return {from_f32_expr};
}}
template <>
__device__ __forceinline__ float {prefix}dynk_to_f32<{ty}>({ty} v) {{
  return {to_f32_expr};
}}
__device__ __forceinline__ void {prefix}dynk_load4(const {ty}* __restrict__ p, float out[4]) {{
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const {ty2} h0 = *reinterpret_cast<const {ty2}*>(&u.x);
  const {ty2} h1 = *reinterpret_cast<const {ty2}*>(&u.y);
  const float2 f0 = {to_f2_fn}(h0);
  const float2 f1 = {to_f2_fn}(h1);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}}
"""


def emit_dynk_type_helpers(prefix: str, *, use_bf16_gemm: bool) -> str:
    """Emit generic FP32 + FP16 (and optional BF16) dynamic-K conversion & load4 helpers."""
    fp16_spec = _emit_dynk_lowp_specializations(
        prefix,
        ty="__half",
        ty2="__half2",
        zero_expr="__float2half(0.0f)",
        from_f32_expr="__float2half_rn(v)",
        to_f32_expr="__half2float(v)",
        to_f2_fn="__half22float2",
    )
    bf16_spec = (
        _emit_dynk_lowp_specializations(
            prefix,
            ty="__nv_bfloat16",
            ty2="__nv_bfloat162",
            zero_expr="__float2bfloat16(0.0f)",
            from_f32_expr="__float2bfloat16(v)",
            to_f32_expr="__bfloat162float(v)",
            to_f2_fn="__bfloat1622float2",
        )
        if use_bf16_gemm
        else ""
    )
    return f"""
template <typename T>
__device__ __forceinline__ T {prefix}dynk_zero() {{
  return static_cast<T>(0.0f);
}}
template <typename T>
__device__ __forceinline__ T {prefix}dynk_from_f32(float v) {{
  return static_cast<T>(v);
}}
template <typename T>
__device__ __forceinline__ float {prefix}dynk_to_f32(T v) {{
  return static_cast<float>(v);
}}
__device__ __forceinline__ void {prefix}dynk_load4(const float* __restrict__ p, float out[4]) {{
  const float4 v = __ldg(reinterpret_cast<const float4*>(p));
  out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}}
{fp16_spec}{bf16_spec}"""


def emit_split_k_bounds(
    *,
    block_idx_expr: str = "blockIdx.z",
    batched: bool = False,
) -> str:
    """Emit split-K range computation (with optional batch index unpacking)."""
    if batched:
        return f"""  const int b_idx = static_cast<int>({block_idx_expr}) / split_k;
  const int sk_idx = static_cast<int>({block_idx_expr}) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;"""
    return f"""  const int sk_idx = static_cast<int>({block_idx_expr});
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;"""


def emit_wmma_setup(
    *,
    t_wmma: str,
    bm_expr: str,
    bn_expr: str,
    k_bk_expr: str = WMMA_DEFAULT_KBK,
    two_stage: bool = True,
) -> str:
    """Emit WMMA tile geometry constants and shared-memory staging declarations."""
    if two_stage:
        smem_decls = f"""  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof({t_wmma});
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  {t_wmma}* sm_base = reinterpret_cast<{t_wmma}*>(sm_buf);"""
    else:
        smem_decls = f"""  constexpr size_t kSmemAB = static_cast<size_t>(kBK * (kSA + kSB)) * sizeof({t_wmma});
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  {t_wmma}* sA = reinterpret_cast<{t_wmma}*>(sm_buf);
  {t_wmma}* sB = sA + kBK * kSA;"""
    return f"""  constexpr int kM_T = ({bm_expr}) / 16;
  constexpr int kN_T = ({bn_expr}) / 16;
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = {k_bk_expr};
  constexpr int kSA = ({bm_expr}) + 8;
  constexpr int kSB = ({bn_expr}) + 8;
  constexpr int kTileElems = ({bm_expr}) * ({bn_expr});
{smem_decls}"""


def emit_wmma_fragments(prefix: str, t_wmma: str) -> str:
    """Emit zero sentinel and zero-initialized WMMA A/B/accumulator fragments."""
    return f"""  const {t_wmma} zval = {prefix}dynk_zero<{t_wmma}>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, {t_wmma}, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, {t_wmma}, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);"""


def emit_wmma_compute_stage(
    t_wmma: str,
    *,
    as_lambda: bool = True,
    s_a: str = "sA_c",
    s_b: str = "sB_c",
) -> str:
    """Emit warp-level WMMA MMA loop (either as ``compute_stage`` lambda or inline)."""
    body = f"""    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, {s_a} + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, {s_b} + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      constexpr int kNPairs = kN_T / 2;
      const int wm = (warp_id / kNPairs) * 16;
      const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, {s_a} + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, {s_b} + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, {s_b} + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}"""
    if not as_lambda:
        return body
    return f"""  auto compute_stage = [&](const {t_wmma}* {s_a}, const {t_wmma}* {s_b}) {{
{body}
  }};"""


def _emit_c_store_stmt(
    c_ptr: str,
    offset_expr: str,
    val_expr: str,
    wd_expr: str | None,
    *,
    indent: str,
) -> str:
    """Emit either conditional write_direct/atomicAdd or unconditional atomicAdd."""
    if wd_expr is None:
        return f"{indent}atomicAdd({c_ptr} + {offset_expr}, {val_expr});"
    return (
        f"{indent}const float v = {val_expr};\n"
        f"{indent}if ({wd_expr}) {c_ptr}[{offset_expr}] = v;\n"
        f"{indent}else atomicAdd({c_ptr} + {offset_expr}, v);"
    )


def emit_wmma_epilogue(
    *,
    bn_expr: str,
    m_expr: str,
    n_expr: str,
    m0_expr: str | None = "m0",
    n0_expr: str | None = "n0",
    is_b2: bool = False,
    n0_split_expr: str = "N0",
    alpha0_expr: str = "alpha",
    alpha1_expr: str = "alpha1",
    c0_expr: str = "C",
    ldc0_expr: str = "ldc",
    wd0_expr: str | None = "write_direct",
    c1_expr: str = "C1",
    ldc1_expr: str = "ldc1",
    wd1_expr: str | None = "write_direct1",
) -> str:
    """Emit WMMA fragment store into SMEM, warp-K reduction, and global C store."""
    r_expr = f"{m0_expr} + (e / ({bn_expr}))" if m0_expr else f"e / ({bn_expr})"
    c_expr = (
        f"{n0_expr} + (e - (e / ({bn_expr})) * ({bn_expr}))"
        if n0_expr
        else f"e - r * ({bn_expr})"
    )
    if is_b2:
        st0 = _emit_c_store_stmt(
            c0_expr,
            f"r * ({ldc0_expr}) + c",
            f"({alpha0_expr}) * sum",
            wd0_expr,
            indent="        ",
        )
        st1 = _emit_c_store_stmt(
            c1_expr,
            f"r * ({ldc1_expr}) + (c - ({n0_split_expr}))",
            f"({alpha1_expr}) * sum",
            wd1_expr,
            indent="        ",
        )
        write_block = f"""      if (c < ({n0_split_expr})) {{
{st0}
      }} else {{
{st1}
      }}"""
    else:
        write_block = _emit_c_store_stmt(
            c0_expr,
            f"r * ({ldc0_expr}) + c",
            f"({alpha0_expr}) * sum",
            wd0_expr,
            indent="      ",
        )
    return f"""  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * ({bn_expr}) + wn, fc0, ({bn_expr}), nvcuda::wmma::mem_row_major);
  }} else {{
    constexpr int kNPairs = kN_T / 2;
    const int wm = (warp_id / kNPairs) * 16;
    const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * ({bn_expr}) + wn, fc0, ({bn_expr}), nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * ({bn_expr}) + wn + 16, fc1, ({bn_expr}), nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = {r_expr};
    const int c = {c_expr};
    if (r < ({m_expr}) && c < ({n_expr})) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
{write_block}
    }}
  }}"""


def emit_wmma_load_tile_body(
    prefix: str,
    *,
    smem: str,
    ptr: str,
    groups8: str,
    cols8: str,
    stride: str,
    offset0: str,
    dim_expr: str,
    kk_expr: str,
    v8_expr: str,
    v4_expr: str,
    same_ty_cond: str,
    t_wmma: str = "T_WMMA",
    indent: str = "    ",
) -> str:
    """Emit vectorized 8-element SMEM tile loader supporting same-type and FP32->lowp."""
    pos_c8 = f"{offset0} + c8" if offset0 else "c8"
    pos_q = f"{offset0} + c8 + q" if offset0 else "c8 + q"
    idx_c8 = f"kc * static_cast<int64_t>({dim_expr}) + {pos_c8}"
    idx_q = f"kc * static_cast<int64_t>({dim_expr}) + {pos_q}"
    i = indent
    return f"""{i}for (int g = tid; g < {groups8}; g += 256) {{
{i}  const int r = g / {cols8};
{i}  const int c8 = (g - r * {cols8}) << 3;
{i}  const int64_t kc = {kk_expr} + r;
{i}  if constexpr ({same_ty_cond}) {{
{i}    if (kc < k_end && {v8_expr} && ({pos_c8} + 7 < {dim_expr})) {{
{i}      *reinterpret_cast<uint4*>({smem} + r * {stride} + c8) = __ldg(reinterpret_cast<const uint4*>({ptr} + {idx_c8}));
{i}    }} else if (kc < k_end && {v4_expr} && ({pos_c8} + 7 < {dim_expr})) {{
{i}      *reinterpret_cast<uint2*>({smem} + r * {stride} + c8) = __ldg(reinterpret_cast<const uint2*>({ptr} + {idx_c8}));
{i}      *reinterpret_cast<uint2*>({smem} + r * {stride} + c8 + 4) = __ldg(reinterpret_cast<const uint2*>({ptr} + {idx_c8} + 4));
{i}    }} else {{
#pragma unroll
{i}      for (int q = 0; q < 8; ++q) {{
{i}        {smem}[r * {stride} + c8 + q] = (kc < k_end && {pos_q} < {dim_expr}) ? reinterpret_cast<const {t_wmma}*>({ptr})[{idx_q}] : zval;
{i}      }}
{i}    }}
{i}  }} else {{
{i}    if (kc < k_end && {v4_expr} && ({pos_c8} + 7 < {dim_expr})) {{
{i}      float v0[4], v1[4];
{i}      {prefix}dynk_load4({ptr} + {idx_c8}, v0);
{i}      {prefix}dynk_load4({ptr} + {idx_c8} + 4, v1);
#pragma unroll
{i}      for (int q = 0; q < 4; ++q) {{
{i}        {smem}[r * {stride} + c8 + q] = {prefix}dynk_from_f32<{t_wmma}>(v0[q]);
{i}        {smem}[r * {stride} + c8 + 4 + q] = {prefix}dynk_from_f32<{t_wmma}>(v1[q]);
{i}      }}
{i}    }} else {{
#pragma unroll
{i}      for (int q = 0; q < 8; ++q) {{
{i}        {smem}[r * {stride} + c8 + q] = (kc < k_end && {pos_q} < {dim_expr}) ? {prefix}dynk_from_f32<{t_wmma}>({prefix}dynk_to_f32(__ldg({ptr} + {idx_q}))) : zval;
{i}      }}
{i}    }}
{i}  }}
{i}}}"""


def _emit_grid_rc_lines(
    cols: str,
    vec_shift: int,
    pow2_cols_shift: int | None,
    indent: str,
    *,
    row_var: str = "r",
    col_var: str = "cc",
) -> str:
    """Emit ``(row, col)`` index unpacking from linear group index ``g``."""
    if pow2_cols_shift is not None:
        return (
            f"{indent}  const int {row_var} = g >> {pow2_cols_shift};\n"
            f"{indent}  const int {col_var} = (g & {(1 << pow2_cols_shift) - 1}) << {vec_shift};"
        )
    return (
        f"{indent}  const int {row_var} = g / ({cols});\n"
        f"{indent}  const int {col_var} = (g - {row_var} * ({cols})) << {vec_shift};"
    )


def emit_cp_async_single_tile_loop(
    prefix: str,
    *,
    smem: str,
    ptr: str,
    groups: str,
    cols: str,
    vec_shift: int,
    stride: str,
    offset0: str,
    dim_expr: str,
    kk_expr: str,
    pow2_cols_shift: int | None = None,
    indent: str = "        ",
) -> str:
    """Emit a predicated 16-byte ``cp.async.cg`` tile fetch loop for one matrix."""
    vec_last = (1 << vec_shift) - 1
    rc_lines = _emit_grid_rc_lines(cols, vec_shift, pow2_cols_shift, indent)
    pos_e = f"{offset0} + cc" if offset0 else "cc"
    i = indent
    return f"""#pragma unroll
{i}for (int g = tid; g < {groups}; g += 256) {{
{rc_lines}
{i}  const int64_t kc = {kk_expr} + r;
{i}  const bool ok = (kc < k_end) && ({pos_e} + {vec_last} < ({dim_expr}));
{i}  const void* gp = ok ? static_cast<const void*>({ptr} + kc * static_cast<int64_t>({dim_expr}) + {pos_e}) : static_cast<const void*>({ptr});
{i}  {prefix}dynk_cp_async_cg_16({smem} + r * {stride} + cc, gp, ok);
{i}}}"""


def emit_cp_async_b2_tile_loop(
    prefix: str,
    *,
    smem: str,
    b0_ptr: str,
    b1_ptr: str,
    n0_expr: str,
    n1_expr: str,
    n_tot_expr: str,
    groups: str,
    cols: str,
    vec_shift: int,
    stride: str,
    kk_expr: str,
    col0_expr: str | None = None,
    pow2_cols_shift: int | None = None,
    indent: str = "        ",
) -> str:
    """Emit a predicated 16-byte ``cp.async.cg`` tile fetch loop split across ``B0`` and ``B1``."""
    vec_last = (1 << vec_shift) - 1
    rc_lines = _emit_grid_rc_lines(cols, vec_shift, pow2_cols_shift, indent)
    gc_expr = f"({col0_expr}) + cc" if col0_expr else "cc"
    i = indent
    return f"""#pragma unroll
{i}for (int g = tid; g < {groups}; g += 256) {{
{rc_lines}
{i}  const int gc = {gc_expr};
{i}  const int64_t kc = {kk_expr} + r;
{i}  const bool in0 = (gc < ({n0_expr}));
{i}  const bool ok = (kc < k_end) && (gc + {vec_last} < ({n_tot_expr}));
{i}  const void* gp = ok
{i}      ? (in0 ? static_cast<const void*>({b0_ptr} + kc * static_cast<int64_t>({n0_expr}) + gc)
{i}             : static_cast<const void*>({b1_ptr} + kc * static_cast<int64_t>({n1_expr}) + (gc - ({n0_expr}))))
{i}      : static_cast<const void*>({b0_ptr});
{i}  {prefix}dynk_cp_async_cg_16({smem} + r * {stride} + cc, gp, ok);
{i}}}"""


def emit_cp_async_2stage_loop(
    *,
    elem_ty: str,
    compute_call: str,
    post_sync: str = "__syncthreads();",
    indent: str = "      ",
) -> str:
    """Emit the 2-stage ``cp.async`` double-buffered ping-pong main loop."""
    i = indent
    post_ln = f"\n{i}{post_sync}" if post_sync else ""
    return f"""{i}const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
{i}issue_async_stage(0, k_start);
{i}asm volatile("cp.async.wait_group 0;\\n");
{i}__syncthreads();
{i}for (int64_t it = 0; it < n_iters; ++it) {{
{i}  const int cur = static_cast<int>(it & 1LL);
{i}  const int nxt = cur ^ 1;
{i}  if (it + 1 < n_iters) {{
{i}    issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
{i}  }}
{i}  const {elem_ty}* sA_c = sm_base + cur * kStageElems;
{i}  const {elem_ty}* sB_c = sA_c + kBK * kSA;
{i}  {compute_call};
{i}  if (it + 1 < n_iters) {{
{i}    asm volatile("cp.async.wait_group 0;\\n");
{i}    __syncthreads();
{i}  }}
{i}}}{post_ln}"""


def emit_simt64_setup(*, bm_expr: str, two_stage: bool = True) -> str:
    """Emit FP32 64x64 SIMT tile geometry constants and SMEM buffer declarations."""
    if two_stage:
        smem_decls = f"""  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * ({bm_expr}) * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sm_base = reinterpret_cast<float*>(sm_buf);"""
    else:
        smem_decls = f"""  constexpr size_t kSmemAB = static_cast<size_t>(kBK * (kSA + kSB)) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * ({bm_expr}) * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sA = reinterpret_cast<float*>(sm_buf);
  float* sB = sA + kBK * kSA;"""
    return f"""  constexpr int kKSplit = 64 / ({bm_expr});
  constexpr int kBK = 32;
  constexpr int kKPerGrp = kBK / kKSplit;
  constexpr int kSA = ({bm_expr}) + 4;
  constexpr int kSB = 68;
{smem_decls}"""


def emit_simt64_thread_coords(*, bm_expr: str) -> str:
    """Emit FP32 64x64 SIMT thread/group decomposition and accumulator declaration."""
    return f"""  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / (({bm_expr}) * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * (({bm_expr}) * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;"""


def emit_simt64_compute_tile(
    *,
    as_lambda: bool = True,
    s_a: str = "sA_c",
    s_b: str = "sB_c",
) -> str:
    """Emit the 4x4 register-blocked outer-product FMA inner loop."""
    body = f"""#pragma unroll
    for (int k = 0; k < kKPerGrp; ++k) {{
      const float4 va = *reinterpret_cast<const float4*>({s_a} + (k_lo + k) * kSA + ty * 4);
      const float4 vb = *reinterpret_cast<const float4*>({s_b} + (k_lo + k) * kSB + tx * 4);
      acc[0][0] = fmaf(va.x, vb.x, acc[0][0]); acc[0][1] = fmaf(va.x, vb.y, acc[0][1]); acc[0][2] = fmaf(va.x, vb.z, acc[0][2]); acc[0][3] = fmaf(va.x, vb.w, acc[0][3]);
      acc[1][0] = fmaf(va.y, vb.x, acc[1][0]); acc[1][1] = fmaf(va.y, vb.y, acc[1][1]); acc[1][2] = fmaf(va.y, vb.z, acc[1][2]); acc[1][3] = fmaf(va.y, vb.w, acc[1][3]);
      acc[2][0] = fmaf(va.z, vb.x, acc[2][0]); acc[2][1] = fmaf(va.z, vb.y, acc[2][1]); acc[2][2] = fmaf(va.z, vb.z, acc[2][2]); acc[2][3] = fmaf(va.z, vb.w, acc[2][3]);
      acc[3][0] = fmaf(va.w, vb.x, acc[3][0]); acc[3][1] = fmaf(va.w, vb.y, acc[3][1]); acc[3][2] = fmaf(va.w, vb.z, acc[3][2]); acc[3][3] = fmaf(va.w, vb.w, acc[3][3]);
    }}"""
    if not as_lambda:
        return body
    return f"""  auto compute_tile = [&](const float* {s_a}, const float* {s_b}) {{
{body}
  }};"""


def emit_simt64_load_tile_body(
    prefix: str,
    *,
    smem: str,
    ptr: str,
    groups: str,
    cols4: str,
    stride: str,
    offset0: str,
    dim_expr: str,
    kk_expr: str,
    v4_expr: str | None,
    pow2_cols_shift: int | None = None,
    unroll_outer: bool = False,
    indent: str = "    ",
) -> str:
    """Emit FP32 4-element SMEM tile loader (vectorized ``dynk_load4`` + scalar tail)."""
    i = indent
    rc_lines = _emit_grid_rc_lines(
        cols4, 2, pow2_cols_shift, i, row_var="lr", col_var="lc4"
    )
    pos_c4 = f"{offset0} + lc4" if offset0 else "lc4"
    pos_c = f"{offset0} + lc4 + c" if offset0 else "lc4 + c"
    scalar_loop = f"""#pragma unroll
{i}    for (int c = 0; c < 4; ++c) {{
{i}      v4[c] = (kc < k_end && {pos_c} < ({dim_expr})) ? {prefix}dynk_to_f32(__ldg({ptr} + kc * static_cast<int64_t>({dim_expr}) + {pos_c})) : 0.0f;
{i}    }}"""
    if v4_expr is not None:
        load_body = f"""{i}  if (kc < k_end && {v4_expr} && ({pos_c4} + 3 < ({dim_expr}))) {{
{i}    {prefix}dynk_load4({ptr} + kc * static_cast<int64_t>({dim_expr}) + {pos_c4}, v4);
{i}  }} else {{
{scalar_loop}
{i}  }}"""
    else:
        load_body = scalar_loop
    unroll_ln = "#pragma unroll\n" if unroll_outer else ""
    return f"""{unroll_ln}{i}for (int g = tid; g < {groups}; g += 256) {{
{rc_lines}
{i}  const int64_t kc = {kk_expr} + lr;
{i}  float v4[4];
{load_body}
{i}  *reinterpret_cast<float4*>({smem} + lr * {stride} + lc4) = make_float4(v4[0], v4[1], v4[2], v4[3]);
{i}}}"""


def emit_simt64_epilogue(
    *,
    bm_expr: str,
    m_expr: str,
    n_expr: str,
    m0_expr: str | None = "m0",
    n0_expr: str | None = "n0",
    is_b2: bool = False,
    n0_split_expr: str = "N0",
    alpha0_expr: str = "alpha",
    alpha1_expr: str = "alpha1",
    c0_expr: str = "C",
    ldc0_expr: str = "ldc",
    wd0_expr: str | None = "write_direct",
    c1_expr: str = "C1",
    ldc1_expr: str = "ldc1",
    wd1_expr: str | None = "write_direct1",
) -> str:
    """Emit FP32 64x64 SIMT epilogue for both ``kKSplit == 1`` and ``kKSplit > 1``."""
    r1_expr = f"{m0_expr} + ty * 4 + i" if m0_expr else "ty * 4 + i"
    c1_col_expr = f"{n0_expr} + tx * 4 + j" if n0_expr else "tx * 4 + j"
    r2_expr = f"{m0_expr} + (e >> 6)" if m0_expr else "e >> 6"
    c2_expr = f"{n0_expr} + (e & 63)" if n0_expr else "e & 63"

    if is_b2:
        k1_inner = f"""          if (c < ({n_expr})) {{
            if (c < ({n0_split_expr})) {{
{_emit_c_store_stmt(c0_expr, f"r * ({ldc0_expr}) + c", f"({alpha0_expr}) * acc[i][j]", wd0_expr, indent="              ")}
            }} else {{
{_emit_c_store_stmt(c1_expr, f"r * ({ldc1_expr}) + (c - ({n0_split_expr}))", f"({alpha1_expr}) * acc[i][j]", wd1_expr, indent="              ")}
            }}
          }}"""
        k2_inner = f"""        if (c < ({n0_split_expr})) {{
{_emit_c_store_stmt(c0_expr, f"r * ({ldc0_expr}) + c", f"({alpha0_expr}) * sum", wd0_expr, indent="          ")}
        }} else {{
{_emit_c_store_stmt(c1_expr, f"r * ({ldc1_expr}) + (c - ({n0_split_expr}))", f"({alpha1_expr}) * sum", wd1_expr, indent="          ")}
        }}"""
    else:
        k1_inner = f"""          if (c < ({n_expr})) {{
{_emit_c_store_stmt(c0_expr, f"r * ({ldc0_expr}) + c", f"({alpha0_expr}) * acc[i][j]", wd0_expr, indent="            ")}
          }}"""
        k2_inner = _emit_c_store_stmt(
            c0_expr,
            f"r * ({ldc0_expr}) + c",
            f"({alpha0_expr}) * sum",
            wd0_expr,
            indent="        ",
        )
    k1_block = f"""#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      const int r = {r1_expr};
      if (r < ({m_expr})) {{
#pragma unroll
        for (int j = 0; j < 4; ++j) {{
          const int c = {c1_col_expr};
{k1_inner}
        }}
      }}
    }}"""

    return f"""  if constexpr (kKSplit == 1) {{
{k1_block}
  }} else {{
    float* sm_r = reinterpret_cast<float*>(sm_buf);
    constexpr int kTileElems = ({bm_expr}) * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      *reinterpret_cast<float4*>(sm_r + grp * kTileElems + (ty * 4 + i) * 64 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }}
    __syncthreads();
    for (int e = tid; e < kTileElems; e += 256) {{
      const int r = {r2_expr};
      const int c = {c2_expr};
      if (r < ({m_expr}) && c < ({n_expr})) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
{k2_inner}
      }}
    }}
  }}"""


def emit_narrow_vec4_setup(
    *,
    b_ptr: str,
    b_ty_expr: str,
    indent: str = "    ",
) -> str:
    """Emit warp-layout variables and zeroed ``acc[4][kMaxN]`` for narrow vec4 paths."""
    i = indent
    return f"""{i}const int m4 = M >> 2;
{i}const int m4_pad = (m4 <= 1) ? 1 : ((m4 <= 2) ? 2 : ((m4 <= 4) ? 4 : ((m4 <= 8) ? 8 : 16)));
{i}const int shift_m4 = (m4 <= 1) ? 0 : ((m4 <= 2) ? 1 : ((m4 <= 4) ? 2 : ((m4 <= 8) ? 3 : 4)));
{i}const int rows_per_warp = 32 >> shift_m4;
{i}const int col_m4 = lane & (m4_pad - 1);
{i}const int sub_r = lane >> shift_m4;
{i}const int warp_k0 = warp_id * rows_per_warp;
{i}const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
{i}const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>({b_ptr}) & ({b_ty_expr} * 4u - 1u)) == 0u);
{i}const int n4 = N >> 2;
{i}const int src_base = sub_r << shift_m4;
{i}float acc[4][kMaxN];
#pragma unroll
{i}for (int q = 0; q < 4; ++q) {{
#pragma unroll
{i}  for (int j = 0; j < kMaxN; ++j) acc[q][j] = 0.0f;
{i}}}"""


def emit_narrow_vec4_scalar_b_loop(
    prefix: str,
    *,
    a_ptr: str,
    b_ptr: str,
    indent: str = "      ",
) -> str:
    """Emit narrow vec4-A / scalar-B fallback K-reduction loop."""
    i = indent
    return f"""{i}for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
{i}  const int64_t k = kb + sub_r;
{i}  if (k < k_end && col_m4 < m4) {{
{i}    float av[4];
{i}    {prefix}dynk_load4({a_ptr} + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
{i}    for (int j = 0; j < kMaxN; ++j) {{
{i}      if (j < N) {{
{i}        const float bj = {prefix}dynk_to_f32(__ldg({b_ptr} + k * static_cast<int64_t>(N) + j));
#pragma unroll
{i}        for (int q = 0; q < 4; ++q) acc[q][j] = fmaf(av[q], bj, acc[q][j]);
{i}      }}
{i}    }}
{i}  }}
{i}}}"""


def emit_narrow_vec4_reduce(
    *,
    acc_name: str = "acc",
    sm_name: str = "sm_r",
    max_n_expr: str = "kMaxN",
    n_expr: str = "N",
    store_expr: str | None = None,
    indent: str = "    ",
) -> str:
    """Emit warp-shuffle reduction for narrow-shape vec4 accumulators into ``sm_r``."""
    i = indent
    if store_expr is None:
        store_block = f"{i}        if (sub_r == 0 && col_m4 < m4) {sm_name}[warp_id][j][(col_m4 << 2) + q] = v;"
    else:
        store_block = f"{i}        if (sub_r == 0 && col_m4 < m4) {{\n{i}          {store_expr}\n{i}        }}"
    return f"""#pragma unroll
{i}for (int j = 0; j < {max_n_expr}; ++j) {{
{i}  if (j < {n_expr}) {{
#pragma unroll
{i}    for (int q = 0; q < 4; ++q) {{
{i}      float v = {acc_name}[q][j];
{i}      for (int off = 16; off >= m4_pad; off >>= 1) {{
{i}        v += __shfl_down_sync(0xffffffffu, v, off);
{i}      }}
{store_block}
{i}    }}
{i}  }}
{i}}}"""


def emit_narrow_scalar_setup(*, indent: str = "    ") -> str:
    """Emit warp-layout variables and zeroed ``acc[kMaxN]`` for narrow scalar paths."""
    i = indent
    return f"""{i}const int m_pad = (M <= 4) ? 4 : ((M <= 8) ? 8 : ((M <= 16) ? 16 : 32));
{i}const int shift_m = (M <= 4) ? 2 : ((M <= 8) ? 3 : ((M <= 16) ? 4 : 5));
{i}const int rows_per_warp = 32 >> shift_m;
{i}const int col_m = lane & (m_pad - 1);
{i}const int sub_r = lane >> shift_m;
{i}const int warp_k0 = warp_id * rows_per_warp;
{i}const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
{i}float acc[kMaxN];
#pragma unroll
{i}for (int j = 0; j < kMaxN; ++j) acc[j] = 0.0f;"""


def emit_narrow_scalar_reduce(
    *,
    store_expr: str | None = None,
    indent: str = "    ",
) -> str:
    """Emit warp-shuffle reduction for narrow scalar ``acc[kMaxN]`` into ``sm_r``."""
    i = indent
    if store_expr is None:
        store_block = (
            f"{i}    if (sub_r == 0 && col_m < M) sm_r[warp_id][j][col_m] = v;"
        )
    else:
        store_block = (
            f"{i}    if (sub_r == 0 && col_m < M) {{\n{i}      {store_expr}\n{i}    }}"
        )
    return f"""#pragma unroll
{i}for (int j = 0; j < kMaxN; ++j) {{
{i}  if (j < N) {{
{i}    float v = acc[j];
{i}    for (int off = 16; off >= m_pad; off >>= 1) {{
{i}      v += __shfl_down_sync(0xffffffffu, v, off);
{i}    }}
{store_block}
{i}  }}
{i}}}"""


def emit_narrow_scalar_body(
    prefix: str,
    *,
    a_ptr: str,
    b_ptr: str,
    store_expr: str | None = None,
    indent: str = "    ",
) -> str:
    """Emit narrow-shape scalar (non-4-aligned M) warp-shuffle accumulation & SMEM store."""
    i = indent
    return f"""{emit_narrow_scalar_setup(indent=i)}
{i}const bool use_shfl_b = (N <= m_pad);
{i}for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
{i}  const int64_t k = kb + sub_r;
{i}  const bool valid = (k < k_end);
{i}  const float a_v = (valid && col_m < M) ? {prefix}dynk_to_f32(__ldg({a_ptr} + k * static_cast<int64_t>(M) + col_m)) : 0.0f;
{i}  if (use_shfl_b) {{
{i}    const float b_own = (valid && col_m < N) ? {prefix}dynk_to_f32(__ldg({b_ptr} + k * static_cast<int64_t>(N) + col_m)) : 0.0f;
{i}    const int src_base = sub_r << shift_m;
#pragma unroll
{i}    for (int j = 0; j < kMaxN; ++j) {{
{i}      if (j < N) {{
{i}        const float b_j = __shfl_sync(0xffffffffu, b_own, src_base + j);
{i}        acc[j] = fmaf(a_v, b_j, acc[j]);
{i}      }}
{i}    }}
{i}  }} else if (valid) {{
#pragma unroll
{i}    for (int j = 0; j < kMaxN; ++j) {{
{i}      if (j < N) {{
{i}        const float b_j = {prefix}dynk_to_f32(__ldg({b_ptr} + k * static_cast<int64_t>(N) + j));
{i}        acc[j] = fmaf(a_v, b_j, acc[j]);
{i}      }}
{i}    }}
{i}  }}
{i}}}
{emit_narrow_scalar_reduce(store_expr=store_expr, indent=i)}"""


def emit_narrow_final_epilogue(
    *,
    c_expr: str = "C",
    sm_name: str = "sm_r",
    n_expr: str = "N",
    ldc_expr: str = "ldc",
    alpha_expr: str | None = "alpha",
    transpose_out: bool = True,
    write_direct: bool = True,
) -> str:
    """Emit cross-warp SMEM reduction and output store for narrow-shape dynamic-K kernels."""
    val_expr = f"{alpha_expr} * sum" if alpha_expr is not None else "sum"
    idx_expr = (
        f"transpose_out ? (r_j * {ldc_expr} + r_m) : (r_m * {ldc_expr} + r_j)"
        if transpose_out
        else f"r_m * {ldc_expr} + r_j"
    )
    if write_direct:
        store_ln = (
            f"    if (write_direct) {c_expr}[out_idx] = {val_expr};\n"
            f"    else atomicAdd({c_expr} + out_idx, {val_expr});"
        )
    else:
        store_ln = f"    atomicAdd({c_expr} + out_idx, {val_expr});"
    return f"""  const int mn_{sm_name} = M * {n_expr};
  for (int idx = tid; idx < mn_{sm_name}; idx += 256) {{
    const int r_m = idx / {n_expr};
    const int r_j = idx - r_m * {n_expr};
    float sum = {sm_name}[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += {sm_name}[w][r_j][r_m];
    const int out_idx = {idx_expr};
{store_ln}
  }}"""
