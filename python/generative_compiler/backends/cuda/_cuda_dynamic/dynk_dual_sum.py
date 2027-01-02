"""Dual-Sum Dynamic-K Contraction Kernel Emitters (C += alpha0 * A0^T @ B0 + alpha1 * A1^T @ B1).

In reverse-over-reverse second-order automatic differentiation, every trainable
weight tensor typically receives a two-term dynamic-K gradient accumulation of
the form ``dW = alpha0 * (A0^T @ B0) + alpha1 * (A1^T @ B1)`` reducing over the
same dynamic extent ``K``.  Fusing both terms into a single split-K CTA kernel
reuses one shared-memory staging buffer and one set of FP32 accumulator
registers sequentially across both contractions (or loads ``A`` once per tile
when ``A0 == A1``), halving kernel launches, warp-K epilogue reductions, and
split-K ``atomicAdd`` contention on ``C`` with zero extra SMEM or register
footprint.
"""

from __future__ import annotations

from ._dynk_common import (
    emit_cp_async_2stage_loop,
    emit_cp_async_single_tile_loop,
    emit_narrow_final_epilogue,
    emit_narrow_scalar_body,
    emit_narrow_scalar_reduce,
    emit_narrow_scalar_setup,
    emit_narrow_vec4_reduce,
    emit_narrow_vec4_scalar_b_loop,
    emit_narrow_vec4_setup,
    emit_simt64_compute_tile,
    emit_simt64_epilogue,
    emit_simt64_load_tile_body,
    emit_simt64_setup,
    emit_simt64_thread_coords,
    emit_split_k_bounds,
    emit_wmma_compute_stage,
    emit_wmma_epilogue,
    emit_wmma_fragments,
    emit_wmma_load_tile_body,
    emit_wmma_setup,
)


def emit_dynk_gemm_tn_wmma_sum2(prefix: str) -> str:
    """Emit the BF16/FP16 Tensor Core WMMA Dual-Sum dynamic-K kernel template."""
    load_b = emit_wmma_load_tile_body(
        prefix,
        smem="sB",
        ptr="Bp",
        groups8="kBgroups8",
        cols8="kBcols8",
        stride="kSB",
        offset0="n0",
        dim_expr="N",
        kk_expr="kk",
        v8_expr="b_v8",
        v4_expr="b_v4",
        same_ty_cond="sizeof(*Bp) == sizeof(T_WMMA)",
    )
    load_a = emit_wmma_load_tile_body(
        prefix,
        smem="sA",
        ptr="Ap",
        groups8="kAgroups8",
        cols8="kAcols8",
        stride="kSA",
        offset0="m0",
        dim_expr="M",
        kk_expr="kk",
        v8_expr="a_v8",
        v4_expr="a_v4",
        same_ty_cond="sizeof(*Ap) == sizeof(T_WMMA)",
    )
    async_a = emit_cp_async_single_tile_loop(
        prefix,
        smem="sA_s",
        ptr="Ap",
        groups="kAgroups8",
        cols="kAcols8",
        vec_shift=3,
        stride="kSA",
        offset0="m0",
        dim_expr="M",
        kk_expr="kk_s",
        indent="          ",
    )
    async_b = emit_cp_async_single_tile_loop(
        prefix,
        smem="sB_s",
        ptr="Bp",
        groups="kBgroups8",
        cols="kBcols8",
        vec_shift=3,
        stride="kSB",
        offset0="n0",
        dim_expr="N",
        kk_expr="kk_s",
        indent="          ",
    )
    async_loop = emit_cp_async_2stage_loop(
        elem_ty="T_WMMA",
        compute_call="compute_stage(sA_c, sB_c)",
        indent="        ",
    )
    return f"""
template <typename T_WMMA, typename TA0, typename TB0, typename TA1, typename TB1, int BM, int BN, bool kSharedA>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_wmma_sum2(
    int M, int N, int64_t K, float alpha0, float alpha1,
    const TA0* __restrict__ A0,
    const TB0* __restrict__ B0,
    const TA1* __restrict__ A1,
    const TB1* __restrict__ B1,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
{emit_wmma_setup(t_wmma="T_WMMA", bm_expr="BM", bn_expr="BN")}
{emit_split_k_bounds()}
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
{emit_wmma_fragments(prefix, "T_WMMA")}
  constexpr int kAgroups8 = kBK * (BM >> 3);
  constexpr int kBgroups8 = kBK * (BN >> 3);
  constexpr int kAcols8 = BM >> 3;
  constexpr int kBcols8 = BN >> 3;
{emit_wmma_compute_stage("T_WMMA")}

  auto load_b_tile = [&](T_WMMA* sB, auto const* Bp, int64_t kk, bool b_v8, bool b_v4) {{
{load_b}
  }};

  auto load_a_tile = [&](T_WMMA* sA, auto const* Ap, int64_t kk, bool a_v8, bool a_v4) {{
{load_a}
  }};

  auto run_term = [&](auto const* Ap, auto const* Bp) {{
    const bool a_v8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(Ap) & 15u) == 0u);
    const bool b_v8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Bp) & 15u) == 0u);
    const bool a_v4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ap) & (sizeof(*Ap) * 4u - 1u)) == 0u);
    const bool b_v4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bp) & (sizeof(*Bp) * 4u - 1u)) == 0u);
    if constexpr (sizeof(*Ap) == sizeof(T_WMMA) && sizeof(*Bp) == sizeof(T_WMMA)) {{
      if (a_v8 && b_v8) {{
        auto issue_async_stage = [&](int stage, int64_t kk_s) {{
          T_WMMA* sA_s = sm_base + stage * kStageElems;
          T_WMMA* sB_s = sA_s + kBK * kSA;
{async_a}
{async_b}
          asm volatile("cp.async.commit_group;\\n");
        }};
{async_loop}
        return;
      }}
    }}
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      load_a_tile(sA, Ap, kk, a_v8, a_v4);
      load_b_tile(sB, Bp, kk, b_v8, b_v4);
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
  }};

  if constexpr (kSharedA) {{
    // Shared-A path (A0 == A1 and alpha0 == alpha1): load A tile once per kBK
    // into sA and reuse it for both B0 and B1, halving A HBM bandwidth.
    const bool a_v8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(A0) & 15u) == 0u);
    const bool a_v4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(A0) & (sizeof(TA0) * 4u - 1u)) == 0u);
    const bool b0_v8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
    const bool b0_v4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(B0) & (sizeof(TB0) * 4u - 1u)) == 0u);
    const bool b1_v8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
    const bool b1_v4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(B1) & (sizeof(TB1) * 4u - 1u)) == 0u);
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      load_a_tile(sA, A0, kk, a_v8, a_v4);
      load_b_tile(sB, B0, kk, b0_v8, b0_v4);
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
      load_b_tile(sB, B1, kk, b1_v8, b1_v4);
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
  }} else {{
    run_term(A0, B0);
    if (alpha0 != alpha1) {{
      const float ratio = alpha0 / alpha1;
#pragma unroll
      for (int qi = 0; qi < fc0.num_elements; ++qi) fc0.x[qi] *= ratio;
      if constexpr (kMN_T == 16) {{
#pragma unroll
        for (int qi = 0; qi < fc1.num_elements; ++qi) fc1.x[qi] *= ratio;
      }}
    }}
    run_term(A1, B1);
  }}

{emit_wmma_epilogue(bn_expr="BN", m_expr="M", n_expr="N", alpha0_expr="alpha1")}
#endif
}}
"""


def emit_dynk_gemm_tn_64x64_sum2(prefix: str) -> str:
    """Emit the FP32 64x64 SIMT Dual-Sum dynamic-K kernel template."""
    load_a = emit_simt64_load_tile_body(
        prefix,
        smem="sA",
        ptr="Ap",
        groups="kAGrps",
        cols4="BM >> 2",
        stride="kSA",
        offset0="m0",
        dim_expr="M",
        kk_expr="kk",
        v4_expr="a_v4",
    )
    load_b = emit_simt64_load_tile_body(
        prefix,
        smem="sB",
        ptr="Bp",
        groups="kBGrps",
        cols4="16",
        stride="kSB",
        offset0="n0",
        dim_expr="N",
        kk_expr="kk",
        v4_expr="b_v4",
        pow2_cols_shift=4,
        unroll_outer=True,
    )
    async_a = emit_cp_async_single_tile_loop(
        prefix,
        smem="sA_s",
        ptr="Ap",
        groups="kAGrps",
        cols="BM >> 2",
        vec_shift=2,
        stride="kSA",
        offset0="m0",
        dim_expr="M",
        kk_expr="kk_s",
        indent="          ",
    )
    async_b = emit_cp_async_single_tile_loop(
        prefix,
        smem="sB_s",
        ptr="Bp",
        groups="kBGrps",
        cols="16",
        vec_shift=2,
        stride="kSB",
        offset0="n0",
        dim_expr="N",
        kk_expr="kk_s",
        pow2_cols_shift=4,
        indent="          ",
    )
    async_loop = emit_cp_async_2stage_loop(
        elem_ty="float",
        compute_call="compute_tile(sA_c, sB_c)",
        indent="        ",
    )
    return f"""
template <typename TA0, typename TB0, typename TA1, typename TB1, int BM, bool kSharedA>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_64x64_sum2(
    int M, int N, int64_t K, float alpha0, float alpha1,
    const TA0* __restrict__ A0,
    const TB0* __restrict__ B0,
    const TA1* __restrict__ A1,
    const TB1* __restrict__ B1,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct) {{
{emit_simt64_setup(bm_expr="BM")}
{emit_split_k_bounds()}
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
{emit_simt64_thread_coords(bm_expr="BM")}
  constexpr int kAGrps = kBK * (BM >> 2);
  constexpr int kBGrps = kBK * 16;
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
{emit_simt64_compute_tile()}
  auto load_a_f32 = [&](float* sA, auto const* Ap, int64_t kk, bool a_v4) {{
{load_a}
  }};
  auto load_b_f32 = [&](float* sB, auto const* Bp, int64_t kk, bool b_v4) {{
{load_b}
  }};
  auto run_term_f32 = [&](auto const* Ap, auto const* Bp) {{
    const bool a_v4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ap) & (sizeof(*Ap) * 4u - 1u)) == 0u);
    const bool b_v4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bp) & (sizeof(*Bp) * 4u - 1u)) == 0u);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    if constexpr (sizeof(*Ap) == 4 && sizeof(*Bp) == 4) {{
      if (a_v4 && b_v4) {{
        auto issue_async_stage = [&](int stage, int64_t kk_s) {{
          float* sA_s = sm_base + stage * kStageElems;
          float* sB_s = sA_s + kBK * kSA;
{async_a}
{async_b}
          asm volatile("cp.async.commit_group;\\n");
        }};
{async_loop}
        return;
      }}
    }}
#endif
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      load_a_f32(sA, Ap, kk, a_v4);
      load_b_f32(sB, Bp, kk, b_v4);
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
  }};

  if constexpr (kSharedA) {{
    const bool a_v4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(A0) & (sizeof(TA0) * 4u - 1u)) == 0u);
    const bool b0_v4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(B0) & (sizeof(TB0) * 4u - 1u)) == 0u);
    const bool b1_v4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(B1) & (sizeof(TB1) * 4u - 1u)) == 0u);
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      load_a_f32(sA, A0, kk, a_v4);
      load_b_f32(sB, B0, kk, b0_v4);
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
      load_b_f32(sB, B1, kk, b1_v4);
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
  }} else {{
    run_term_f32(A0, B0);
    if (alpha0 != alpha1) {{
      const float ratio = alpha0 / alpha1;
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] *= ratio;
      }}
    }}
    run_term_f32(A1, B1);
  }}

{emit_simt64_epilogue(bm_expr="BM", m_expr="M", n_expr="N", alpha0_expr="alpha1")}
}}
"""


def emit_dynk_gemm_tn_narrow_sum2(prefix: str) -> str:
    """Emit the narrow-shape Dual-Sum dynamic-K kernel template."""
    vec4_store = (
        "const float sv = term_alpha * v;\n"
        "              if (is_first) sm_r[warp_id][j][(col_m4 << 2) + q] = sv;\n"
        "              else sm_r[warp_id][j][(col_m4 << 2) + q] += sv;"
    )
    scalar_store = (
        "const float sv = term_alpha * v;\n"
        "            if (is_first) sm_r[warp_id][j][col_m] = sv;\n"
        "            else sm_r[warp_id][j][col_m] += sv;"
    )
    return f"""
template <typename TA0, typename TB0, typename TA1, typename TB1, int kMaxM = 32, int kMaxN = 16, bool kSharedA = false>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_narrow_sum2(
    int M, int N, int64_t K, float alpha0, float alpha1,
    const TA0* __restrict__ A0,
    const TB0* __restrict__ B0,
    const TA1* __restrict__ A1,
    const TB1* __restrict__ B1,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct, int transpose_out) {{
{emit_split_k_bounds(block_idx_expr="blockIdx.x")}
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_r[8][kMaxN][kMaxM];

  auto accum_narrow_term = [&](auto const* Ap, auto const* Bp, float term_alpha, bool is_first) {{
    const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ap) & (sizeof(*Ap) * 4u - 1u)) == 0u);
    if (a_vec4) {{
{emit_narrow_vec4_setup(b_ptr="Bp", b_ty_expr="sizeof(*Bp)", indent="      ")}
      if (b_vec4 && n4 <= m4_pad) {{
        for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
          const int64_t k0 = kb + sub_r;
          const bool v0 = (k0 < k_end);
          float a0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
          float b0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
          if (v0 && col_m4 < m4) {prefix}dynk_load4(Ap + k0 * static_cast<int64_t>(M) + (col_m4 << 2), a0);
          if (v0 && col_m4 < n4) {prefix}dynk_load4(Bp + k0 * static_cast<int64_t>(N) + (col_m4 << 2), b0);
#pragma unroll
          for (int g = 0; g < (kMaxN >> 2); ++g) {{
            if (g < n4) {{
              const float b00 = __shfl_sync(0xffffffffu, b0[0], src_base + g);
              const float b01 = __shfl_sync(0xffffffffu, b0[1], src_base + g);
              const float b02 = __shfl_sync(0xffffffffu, b0[2], src_base + g);
              const float b03 = __shfl_sync(0xffffffffu, b0[3], src_base + g);
#pragma unroll
              for (int q = 0; q < 4; ++q) {{
                acc[q][g * 4 + 0] = fmaf(a0[q], b00, acc[q][g * 4 + 0]);
                acc[q][g * 4 + 1] = fmaf(a0[q], b01, acc[q][g * 4 + 1]);
                acc[q][g * 4 + 2] = fmaf(a0[q], b02, acc[q][g * 4 + 2]);
                acc[q][g * 4 + 3] = fmaf(a0[q], b03, acc[q][g * 4 + 3]);
              }}
            }}
          }}
        }}
      }} else {{
{emit_narrow_vec4_scalar_b_loop(prefix, a_ptr="Ap", b_ptr="Bp", indent="        ")}
      }}
{emit_narrow_vec4_reduce(store_expr=vec4_store, indent="      ")}
    }} else {{
{emit_narrow_scalar_body(prefix, a_ptr="Ap", b_ptr="Bp", store_expr=scalar_store, indent="      ")}
    }}
  }};

  if constexpr (kSharedA) {{
    // Shared-A path (A0 == A1 and alpha0 == alpha1): load A once per row and
    // accumulate A * (B0 + B1) directly in registers.
{emit_narrow_scalar_setup(indent="    ")}
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
      const int64_t k = kb + sub_r;
      if (k < k_end && col_m < M) {{
        const float a_v = {prefix}dynk_to_f32(__ldg(A0 + k * static_cast<int64_t>(M) + col_m));
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) {{
          if (j < N) {{
            const float b_sum =
                {prefix}dynk_to_f32(__ldg(B0 + k * static_cast<int64_t>(N) + j)) +
                {prefix}dynk_to_f32(__ldg(B1 + k * static_cast<int64_t>(N) + j));
            acc[j] = fmaf(a_v, b_sum, acc[j]);
          }}
        }}
      }}
    }}
{emit_narrow_scalar_reduce(store_expr="sm_r[warp_id][j][col_m] = alpha1 * v;", indent="    ")}
  }} else {{
    accum_narrow_term(A0, B0, alpha0, true);
    accum_narrow_term(A1, B1, alpha1, false);
  }}
  __syncthreads();
{emit_narrow_final_epilogue(alpha_expr=None)}
}}
"""
