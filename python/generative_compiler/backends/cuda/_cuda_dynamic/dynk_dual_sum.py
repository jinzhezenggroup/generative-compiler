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


def emit_dynk_gemm_tn_wmma_sum2(prefix: str) -> str:
    """Emit the BF16/FP16 Tensor Core WMMA Dual-Sum dynamic-K kernel template."""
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
  constexpr int kM_T = BM / 16;
  constexpr int kN_T = BN / 16;
  constexpr int kMN_T = kM_T * kN_T;
  constexpr int kWKSplit = (kMN_T <= 8) ? (8 / kMN_T) : 1;
  constexpr int kBK = (kMN_T == 1) ? 128 : ((kMN_T == 16 || BN == 128) ? 32 : 64);
  constexpr int kSA = BM + 8;
  constexpr int kSB = BN + 8;
  constexpr int kTileElems = BM * BN;
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(T_WMMA);
  constexpr size_t kSmemC = static_cast<size_t>(kWKSplit * kTileElems) * sizeof(float);
  alignas(16) __shared__ uint4 sm_buf[((kSmemAB > kSmemC ? kSmemAB : kSmemC) + 15) / 16];
  T_WMMA* sm_base = reinterpret_cast<T_WMMA*>(sm_buf);
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const T_WMMA zval = {prefix}dynk_zero<T_WMMA>();
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, T_WMMA, nvcuda::wmma::col_major> fa;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, T_WMMA, nvcuda::wmma::row_major> fb;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc0;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> fc1;
  nvcuda::wmma::fill_fragment(fc0, 0.0f);
  if constexpr (kMN_T == 16) nvcuda::wmma::fill_fragment(fc1, 0.0f);
  constexpr int kAgroups8 = kBK * (BM >> 3);
  constexpr int kBgroups8 = kBK * (BN >> 3);
  constexpr int kAcols8 = BM >> 3;
  constexpr int kBcols8 = BN >> 3;
  auto compute_stage = [&](const T_WMMA* sA_c, const T_WMMA* sB_c) {{
    if constexpr (kMN_T <= 8) {{
      const int kh = warp_id / kMN_T;
      const int tile_id = warp_id - kh * kMN_T;
      const int wm = (tile_id / kN_T) * 16;
      const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
      constexpr int kKPerWarp = kBK / kWKSplit;
      const int k_base = kh * kKPerWarp;
#pragma unroll
      for (int ks = 0; ks < kKPerWarp; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + (k_base + ks) * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + (k_base + ks) * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
      }}
    }} else {{
      constexpr int kNPairs = kN_T / 2;
      const int wm = (warp_id / kNPairs) * 16;
      const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
#pragma unroll
      for (int ks = 0; ks < 32; ks += 16) {{
        nvcuda::wmma::load_matrix_sync(fa, sA_c + ks * kSA + wm, kSA);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn, kSB);
        nvcuda::wmma::mma_sync(fc0, fa, fb, fc0);
        nvcuda::wmma::load_matrix_sync(fb, sB_c + ks * kSB + wn + 16, kSB);
        nvcuda::wmma::mma_sync(fc1, fa, fb, fc1);
      }}
    }}
  }};

  auto load_b_tile = [&](T_WMMA* sB, auto const* Bp, int64_t kk, bool b_v8, bool b_v4) {{
    for (int g = tid; g < kBgroups8; g += 256) {{
      const int r = g / kBcols8;
      const int c8 = (g - r * kBcols8) << 3;
      const int64_t kc = kk + r;
      if constexpr (sizeof(*Bp) == sizeof(T_WMMA)) {{
        if (kc < k_end && b_v8 && (n0 + c8 + 7 < N)) {{
          *reinterpret_cast<uint4*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint4*>(Bp + kc * static_cast<int64_t>(N) + n0 + c8));
        }} else if (kc < k_end && b_v4 && (n0 + c8 + 7 < N)) {{
          *reinterpret_cast<uint2*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint2*>(Bp + kc * static_cast<int64_t>(N) + n0 + c8));
          *reinterpret_cast<uint2*>(sB + r * kSB + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Bp + kc * static_cast<int64_t>(N) + n0 + c8 + 4));
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? reinterpret_cast<const T_WMMA*>(Bp)[kc * static_cast<int64_t>(N) + n0 + c8 + q] : zval;
          }}
        }}
      }} else {{
        if (kc < k_end && b_v4 && (n0 + c8 + 7 < N)) {{
          float v0[4], v1[4];
          {prefix}dynk_load4(Bp + kc * static_cast<int64_t>(N) + n0 + c8, v0);
          {prefix}dynk_load4(Bp + kc * static_cast<int64_t>(N) + n0 + c8 + 4, v1);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            sB[r * kSB + c8 + q] = {prefix}dynk_from_f32<T_WMMA>(v0[q]);
            sB[r * kSB + c8 + 4 + q] = {prefix}dynk_from_f32<T_WMMA>(v1[q]);
          }}
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(Bp + kc * static_cast<int64_t>(N) + n0 + c8 + q))) : zval;
          }}
        }}
      }}
    }}
  }};

  auto load_a_tile = [&](T_WMMA* sA, auto const* Ap, int64_t kk, bool a_v8, bool a_v4) {{
    for (int g = tid; g < kAgroups8; g += 256) {{
      const int r = g / kAcols8;
      const int c8 = (g - r * kAcols8) << 3;
      const int64_t kc = kk + r;
      if constexpr (sizeof(*Ap) == sizeof(T_WMMA)) {{
        if (kc < k_end && a_v8 && (m0 + c8 + 7 < M)) {{
          *reinterpret_cast<uint4*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint4*>(Ap + kc * static_cast<int64_t>(M) + m0 + c8));
        }} else if (kc < k_end && a_v4 && (m0 + c8 + 7 < M)) {{
          *reinterpret_cast<uint2*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint2*>(Ap + kc * static_cast<int64_t>(M) + m0 + c8));
          *reinterpret_cast<uint2*>(sA + r * kSA + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Ap + kc * static_cast<int64_t>(M) + m0 + c8 + 4));
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? reinterpret_cast<const T_WMMA*>(Ap)[kc * static_cast<int64_t>(M) + m0 + c8 + q] : zval;
          }}
        }}
      }} else {{
        if (kc < k_end && a_v4 && (m0 + c8 + 7 < M)) {{
          float v0[4], v1[4];
          {prefix}dynk_load4(Ap + kc * static_cast<int64_t>(M) + m0 + c8, v0);
          {prefix}dynk_load4(Ap + kc * static_cast<int64_t>(M) + m0 + c8 + 4, v1);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            sA[r * kSA + c8 + q] = {prefix}dynk_from_f32<T_WMMA>(v0[q]);
            sA[r * kSA + c8 + 4 + q] = {prefix}dynk_from_f32<T_WMMA>(v1[q]);
          }}
        }} else {{
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(Ap + kc * static_cast<int64_t>(M) + m0 + c8 + q))) : zval;
          }}
        }}
      }}
    }}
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
#pragma unroll
          for (int g = tid; g < kAgroups8; g += 256) {{
            const int r = g / kAcols8;
            const int c8 = (g - r * kAcols8) << 3;
            const int64_t kc = kk_s + r;
            const bool ok = (kc < k_end) && (m0 + c8 + 7 < M);
            const void* gp = ok ? static_cast<const void*>(Ap + kc * static_cast<int64_t>(M) + m0 + c8) : static_cast<const void*>(Ap);
            {prefix}dynk_cp_async_cg_16(sA_s + r * kSA + c8, gp, ok);
          }}
#pragma unroll
          for (int g = tid; g < kBgroups8; g += 256) {{
            const int r = g / kBcols8;
            const int c8 = (g - r * kBcols8) << 3;
            const int64_t kc = kk_s + r;
            const bool ok = (kc < k_end) && (n0 + c8 + 7 < N);
            const void* gp = ok ? static_cast<const void*>(Bp + kc * static_cast<int64_t>(N) + n0 + c8) : static_cast<const void*>(Bp);
            {prefix}dynk_cp_async_cg_16(sB_s + r * kSB + c8, gp, ok);
          }}
          asm volatile("cp.async.commit_group;\\n");
        }};
        const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
        issue_async_stage(0, k_start);
        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
        for (int64_t it = 0; it < n_iters; ++it) {{
          const int cur = static_cast<int>(it & 1LL);
          const int nxt = cur ^ 1;
          if (it + 1 < n_iters) {{
            issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
          }}
          const T_WMMA* sA_c = sm_base + cur * kStageElems;
          const T_WMMA* sB_c = sA_c + kBK * kSA;
          compute_stage(sA_c, sB_c);
          if (it + 1 < n_iters) {{
            asm volatile("cp.async.wait_group 0;\\n");
            __syncthreads();
          }}
        }}
        __syncthreads();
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

  float* sm_c = reinterpret_cast<float*>(sm_buf);
  if constexpr (kMN_T <= 8) {{
    const int kh = warp_id / kMN_T;
    const int tile_id = warp_id - kh * kMN_T;
    const int wm = (tile_id / kN_T) * 16;
    const int wn = (tile_id - (tile_id / kN_T) * kN_T) * 16;
    nvcuda::wmma::store_matrix_sync(sm_c + kh * kTileElems + wm * BN + wn, fc0, BN, nvcuda::wmma::mem_row_major);
  }} else {{
    constexpr int kNPairs = kN_T / 2;
    const int wm = (warp_id / kNPairs) * 16;
    const int wn = (warp_id - (warp_id / kNPairs) * kNPairs) * 32;
    nvcuda::wmma::store_matrix_sync(sm_c + wm * BN + wn, fc0, BN, nvcuda::wmma::mem_row_major);
    nvcuda::wmma::store_matrix_sync(sm_c + wm * BN + wn + 16, fc1, BN, nvcuda::wmma::mem_row_major);
  }}
  __syncthreads();
  for (int e = tid; e < kTileElems; e += 256) {{
    const int r = m0 + (e / BN);
    const int c = n0 + (e - (e / BN) * BN);
    if (r < M && c < N) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      const float v = alpha1 * sum;
      if (write_direct) C[r * ldc + c] = v;
      else atomicAdd(C + r * ldc + c, v);
    }}
  }}
#endif
}}
"""


def emit_dynk_gemm_tn_64x64_sum2(prefix: str) -> str:
    """Emit the FP32 64x64 SIMT Dual-Sum dynamic-K kernel template."""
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
  constexpr int kKSplit = 64 / BM;
  constexpr int kBK = 32;
  constexpr int kKPerGrp = kBK / kKSplit;
  constexpr int kSA = BM + 4;
  constexpr int kSB = 68;
  constexpr int kStageElems = kBK * (kSA + kSB);
  constexpr size_t kSmemAB = static_cast<size_t>(2 * kStageElems) * sizeof(float);
  constexpr size_t kSmemRed = static_cast<size_t>((kKSplit > 1) ? (kKSplit * BM * 64) : 1) * sizeof(float);
  alignas(16) __shared__ float4 sm_buf[((kSmemAB > kSmemRed ? kSmemAB : kSmemRed) + 15) / 16];
  float* sm_base = reinterpret_cast<float*>(sm_buf);
  const int sk_idx = static_cast<int>(blockIdx.z);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / (BM * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * (BM * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  constexpr int kAGrps = kBK * (BM >> 2);
  constexpr int kBGrps = kBK * 16;
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
  auto compute_tile = [&](const float* sA_c, const float* sB_c) {{
#pragma unroll
    for (int k = 0; k < kKPerGrp; ++k) {{
      const float4 va = *reinterpret_cast<const float4*>(sA_c + (k_lo + k) * kSA + ty * 4);
      const float4 vb = *reinterpret_cast<const float4*>(sB_c + (k_lo + k) * kSB + tx * 4);
      acc[0][0] = fmaf(va.x, vb.x, acc[0][0]); acc[0][1] = fmaf(va.x, vb.y, acc[0][1]); acc[0][2] = fmaf(va.x, vb.z, acc[0][2]); acc[0][3] = fmaf(va.x, vb.w, acc[0][3]);
      acc[1][0] = fmaf(va.y, vb.x, acc[1][0]); acc[1][1] = fmaf(va.y, vb.y, acc[1][1]); acc[1][2] = fmaf(va.y, vb.z, acc[1][2]); acc[1][3] = fmaf(va.y, vb.w, acc[1][3]);
      acc[2][0] = fmaf(va.z, vb.x, acc[2][0]); acc[2][1] = fmaf(va.z, vb.y, acc[2][1]); acc[2][2] = fmaf(va.z, vb.z, acc[2][2]); acc[2][3] = fmaf(va.z, vb.w, acc[2][3]);
      acc[3][0] = fmaf(va.w, vb.x, acc[3][0]); acc[3][1] = fmaf(va.w, vb.y, acc[3][1]); acc[3][2] = fmaf(va.w, vb.z, acc[3][2]); acc[3][3] = fmaf(va.w, vb.w, acc[3][3]);
    }}
  }};
  auto load_a_f32 = [&](float* sA, auto const* Ap, int64_t kk, bool a_v4) {{
    for (int g = tid; g < kAGrps; g += 256) {{
      const int lr = g / (BM >> 2);
      const int lc4 = (g - lr * (BM >> 2)) << 2;
      const int64_t kc = kk + lr;
      float va[4];
      if (kc < k_end && a_v4 && (m0 + lc4 + 3 < M)) {{
        {prefix}dynk_load4(Ap + kc * static_cast<int64_t>(M) + m0 + lc4, va);
      }} else {{
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          va[c] = (kc < k_end && m0 + lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(Ap + kc * static_cast<int64_t>(M) + m0 + lc4 + c)) : 0.0f;
        }}
      }}
      *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
    }}
  }};
  auto load_b_f32 = [&](float* sB, auto const* Bp, int64_t kk, bool b_v4) {{
#pragma unroll
    for (int g = tid; g < kBGrps; g += 256) {{
      const int lr = g >> 4;
      const int lc4 = (g & 15) << 2;
      const int64_t kc = kk + lr;
      float vb[4];
      if (kc < k_end && b_v4 && (n0 + lc4 + 3 < N)) {{
        {prefix}dynk_load4(Bp + kc * static_cast<int64_t>(N) + n0 + lc4, vb);
      }} else {{
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          vb[c] = (kc < k_end && n0 + lc4 + c < N) ? {prefix}dynk_to_f32(__ldg(Bp + kc * static_cast<int64_t>(N) + n0 + lc4 + c)) : 0.0f;
        }}
      }}
      *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
    }}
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
#pragma unroll
          for (int g = tid; g < kAGrps; g += 256) {{
            const int lr = g / (BM >> 2);
            const int lc4 = (g - lr * (BM >> 2)) << 2;
            const int64_t kc = kk_s + lr;
            const bool ok = (kc < k_end) && (m0 + lc4 + 3 < M);
            const void* gp = ok ? static_cast<const void*>(Ap + kc * static_cast<int64_t>(M) + m0 + lc4) : static_cast<const void*>(Ap);
            {prefix}dynk_cp_async_cg_16(sA_s + lr * kSA + lc4, gp, ok);
          }}
#pragma unroll
          for (int g = tid; g < kBGrps; g += 256) {{
            const int lr = g >> 4;
            const int lc4 = (g & 15) << 2;
            const int64_t kc = kk_s + lr;
            const bool ok = (kc < k_end) && (n0 + lc4 + 3 < N);
            const void* gp = ok ? static_cast<const void*>(Bp + kc * static_cast<int64_t>(N) + n0 + lc4) : static_cast<const void*>(Bp);
            {prefix}dynk_cp_async_cg_16(sB_s + lr * kSB + lc4, gp, ok);
          }}
          asm volatile("cp.async.commit_group;\\n");
        }};
        const int64_t n_iters = (k_end - k_start + static_cast<int64_t>(kBK) - 1LL) / static_cast<int64_t>(kBK);
        issue_async_stage(0, k_start);
        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();
        for (int64_t it = 0; it < n_iters; ++it) {{
          const int cur = static_cast<int>(it & 1LL);
          const int nxt = cur ^ 1;
          if (it + 1 < n_iters) {{
            issue_async_stage(nxt, k_start + (it + 1) * static_cast<int64_t>(kBK));
          }}
          const float* sA_c = sm_base + cur * kStageElems;
          const float* sB_c = sA_c + kBK * kSA;
          compute_tile(sA_c, sB_c);
          if (it + 1 < n_iters) {{
            asm volatile("cp.async.wait_group 0;\\n");
            __syncthreads();
          }}
        }}
        __syncthreads();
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

  if constexpr (kKSplit == 1) {{
    if (write_direct) {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < M) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < N) C[r * ldc + c] = alpha1 * acc[i][j];
          }}
        }}
      }}
    }} else {{
#pragma unroll
      for (int i = 0; i < 4; ++i) {{
        const int r = m0 + ty * 4 + i;
        if (r < M) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            const int c = n0 + tx * 4 + j;
            if (c < N) atomicAdd(C + r * ldc + c, alpha1 * acc[i][j]);
          }}
        }}
      }}
    }}
  }} else {{
    float* sm_r = reinterpret_cast<float*>(sm_buf);
    constexpr int kTileElems = BM * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      *reinterpret_cast<float4*>(sm_r + grp * kTileElems + (ty * 4 + i) * 64 + tx * 4) =
          make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }}
    __syncthreads();
    for (int e = tid; e < kTileElems; e += 256) {{
      const int r = m0 + (e >> 6);
      const int c = n0 + (e & 63);
      if (r < M && c < N) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        const float v = alpha1 * sum;
        if (write_direct) C[r * ldc + c] = v;
        else atomicAdd(C + r * ldc + c, v);
      }}
    }}
  }}
}}
"""


def emit_dynk_gemm_tn_narrow_sum2(prefix: str) -> str:
    """Emit the narrow-shape Dual-Sum dynamic-K kernel template."""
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
  const int sk_idx = static_cast<int>(blockIdx.x);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_r[8][kMaxN][kMaxM];

  auto accum_narrow_term = [&](auto const* Ap, auto const* Bp, float term_alpha, bool is_first) {{
    const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ap) & (sizeof(*Ap) * 4u - 1u)) == 0u);
    if (a_vec4) {{
      const int m4 = M >> 2;
      const int m4_pad = (m4 <= 1) ? 1 : ((m4 <= 2) ? 2 : ((m4 <= 4) ? 4 : ((m4 <= 8) ? 8 : 16)));
      const int shift_m4 = (m4 <= 1) ? 0 : ((m4 <= 2) ? 1 : ((m4 <= 4) ? 2 : ((m4 <= 8) ? 3 : 4)));
      const int rows_per_warp = 32 >> shift_m4;
      const int col_m4 = lane & (m4_pad - 1);
      const int sub_r = lane >> shift_m4;
      const int warp_k0 = warp_id * rows_per_warp;
      const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
      const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bp) & (sizeof(*Bp) * 4u - 1u)) == 0u);
      const int n4 = N >> 2;
      const int src_base = sub_r << shift_m4;
      float acc[4][kMaxN];
#pragma unroll
      for (int q = 0; q < 4; ++q) {{
#pragma unroll
        for (int j = 0; j < kMaxN; ++j) acc[q][j] = 0.0f;
      }}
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
        for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
          const int64_t k = kb + sub_r;
          if (k < k_end && col_m4 < m4) {{
            float av[4];
            {prefix}dynk_load4(Ap + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
            for (int j = 0; j < kMaxN; ++j) {{
              if (j < N) {{
                const float bj = {prefix}dynk_to_f32(__ldg(Bp + k * static_cast<int64_t>(N) + j));
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[q][j] = fmaf(av[q], bj, acc[q][j]);
              }}
            }}
          }}
        }}
      }}
#pragma unroll
      for (int j = 0; j < kMaxN; ++j) {{
        if (j < N) {{
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            float v = acc[q][j];
            for (int off = 16; off >= m4_pad; off >>= 1) {{
              v += __shfl_down_sync(0xffffffffu, v, off);
            }}
            if (sub_r == 0 && col_m4 < m4) {{
              const float sv = term_alpha * v;
              if (is_first) sm_r[warp_id][j][(col_m4 << 2) + q] = sv;
              else sm_r[warp_id][j][(col_m4 << 2) + q] += sv;
            }}
          }}
        }}
      }}
    }} else {{
      const int m_pad = (M <= 4) ? 4 : ((M <= 8) ? 8 : ((M <= 16) ? 16 : 32));
      const int shift_m = (M <= 4) ? 2 : ((M <= 8) ? 3 : ((M <= 16) ? 4 : 5));
      const int rows_per_warp = 32 >> shift_m;
      const int col_m = lane & (m_pad - 1);
      const int sub_r = lane >> shift_m;
      const int warp_k0 = warp_id * rows_per_warp;
      const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
      const bool use_shfl_b = (N <= m_pad);
      float acc[kMaxN];
#pragma unroll
      for (int j = 0; j < kMaxN; ++j) acc[j] = 0.0f;
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
        const int64_t k = kb + sub_r;
        const bool valid = (k < k_end);
        const float a_v = (valid && col_m < M) ? {prefix}dynk_to_f32(__ldg(Ap + k * static_cast<int64_t>(M) + col_m)) : 0.0f;
        if (use_shfl_b) {{
          const float b_own = (valid && col_m < N) ? {prefix}dynk_to_f32(__ldg(Bp + k * static_cast<int64_t>(N) + col_m)) : 0.0f;
          const int src_base = sub_r << shift_m;
#pragma unroll
          for (int j = 0; j < kMaxN; ++j) {{
            if (j < N) {{
              const float b_j = __shfl_sync(0xffffffffu, b_own, src_base + j);
              acc[j] = fmaf(a_v, b_j, acc[j]);
            }}
          }}
        }} else if (valid) {{
#pragma unroll
          for (int j = 0; j < kMaxN; ++j) {{
            if (j < N) {{
              const float b_j = {prefix}dynk_to_f32(__ldg(Bp + k * static_cast<int64_t>(N) + j));
              acc[j] = fmaf(a_v, b_j, acc[j]);
            }}
          }}
        }}
      }}
#pragma unroll
      for (int j = 0; j < kMaxN; ++j) {{
        if (j < N) {{
          float v = acc[j];
          for (int off = 16; off >= m_pad; off >>= 1) {{
            v += __shfl_down_sync(0xffffffffu, v, off);
          }}
          if (sub_r == 0 && col_m < M) {{
            const float sv = term_alpha * v;
            if (is_first) sm_r[warp_id][j][col_m] = sv;
            else sm_r[warp_id][j][col_m] += sv;
          }}
        }}
      }}
    }}
  }};

  if constexpr (kSharedA) {{
    // Shared-A path (A0 == A1 and alpha0 == alpha1): load A once per row and
    // accumulate A * (B0 + B1) directly in registers.
    const int m_pad = (M <= 4) ? 4 : ((M <= 8) ? 8 : ((M <= 16) ? 16 : 32));
    const int shift_m = (M <= 4) ? 2 : ((M <= 8) ? 3 : ((M <= 16) ? 4 : 5));
    const int rows_per_warp = 32 >> shift_m;
    const int col_m = lane & (m_pad - 1);
    const int sub_r = lane >> shift_m;
    const int warp_k0 = warp_id * rows_per_warp;
    const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
    float acc[kMaxN];
#pragma unroll
    for (int j = 0; j < kMaxN; ++j) acc[j] = 0.0f;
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
#pragma unroll
    for (int j = 0; j < kMaxN; ++j) {{
      if (j < N) {{
        float v = acc[j];
        for (int off = 16; off >= m_pad; off >>= 1) {{
          v += __shfl_down_sync(0xffffffffu, v, off);
        }}
        if (sub_r == 0 && col_m < M) sm_r[warp_id][j][col_m] = alpha1 * v;
      }}
    }}
  }} else {{
    accum_narrow_term(A0, B0, alpha0, true);
    accum_narrow_term(A1, B1, alpha1, false);
  }}
  __syncthreads();
  const int mn_tot = M * N;
  for (int idx = tid; idx < mn_tot; idx += 256) {{
    const int r_m = idx / N;
    const int r_j = idx - r_m * N;
    float sum = sm_r[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += sm_r[w][r_j][r_m];
    const int out_idx = transpose_out ? (r_j * ldc + r_m) : (r_m * ldc + r_j);
    if (write_direct) C[out_idx] = sum;
    else atomicAdd(C + out_idx, sum);
  }}
}}
"""
