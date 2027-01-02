"""Dynamic-K GEMM, low-precision broadcast-A GEMM, and auto-CSR CUDA kernel templates.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` to
isolate the inline CUDA C++ device kernel templates (WMMA/SIMT dynamic-K TN
GEMMs, dual-output b2 variants, narrow-K reductions, lowp broadcast-A tiled
GEMMs, and GPU auto-CSR row-pointer builders) from host orchestration logic.
"""

from __future__ import annotations

import typing

from ..cuda_plan import ALIGNMENT
from .dynk_dual_sum import (
    emit_dynk_gemm_tn_64x64_sum2,
    emit_dynk_gemm_tn_narrow_sum2,
    emit_dynk_gemm_tn_wmma_sum2,
)
from .run_grouped_mma import emit_run_grouped_simt_fp32_helpers


def prepend_dynk_and_auto_csr_templates(
    kernel_defs: list[str],
    *,
    prefix: str,
    lowp_ty: str,
    lowp_ty2: str,
    lowp_1_to_f: str,
    lowp_2_to_f2: str,
    lowp_f2_to_2: str,
    use_bf16_gemm: bool,
    sym_ids: typing.Mapping[str, int],
    row_sym: str | None,
    edge_sym: str | None,
    rgg_simt_budget: typing.Any,
    uses_lowp_bcast_a_tiled_gemm: bool,
    uses_lowp_bcast_a_gemm: bool,
    uses_simt_fp32_grouped_gemm: bool,
    uses_dynk_gemm_tn_wmma: bool,
    uses_dynk_gemm_tn_64: bool,
    uses_dynk_gemm_tn_wmma_b2: bool,
    uses_dynk_gemm_tn_64_b2: bool,
    uses_dynk_gemm_tn_wmma_sum2: bool,
    uses_dynk_gemm_tn_64_sum2: bool,
    uses_dynk_gemm_tn_narrow_sum2: bool,
    uses_dynk_gemm_tn_narrow: bool,
    uses_dynk_gemm_tn_narrow_b2: bool,
    uses_auto_csr: bool,
    auto_csr_dst_idx_slot: int | None,
) -> tuple[str, str]:
    """Prepend required dynamic-K / lowp-broadcast / auto-CSR templates into ``kernel_defs``.

    Returns ``(auto_csr_scratch_code, auto_csr_eval_code)`` for host prepare/eval assembly.
    """
    if uses_lowp_bcast_a_tiled_gemm:
        kernel_defs.insert(
            0,
            f"""
template <int M_DIM, int N_DIM, int K_DIM, bool TRANS_A, bool A_LOWP, bool B_LOWP, bool OUT_LOWP, bool BETA1>
__global__ void __launch_bounds__(128, 4) {prefix}lowp_bcast_a_batched_gemm_tiled(
    int B, float alpha,
    const void* __restrict__ A_in,
    const void* __restrict__ B_in,
    void* __restrict__ C_out) {{
  // 2D register-tiled (kBM=32, kBN=64, 4x4/thread, 128 threads/CTA) broadcast-A
  // batched GEMM with coalesced float4/uint2 B loads and C stores and zero stack
  // spills. When K_DIM <= 32, stages B once in SMEM across all M tiles (1x HBM
  // read of B). When K_DIM > 32, streams K in kBK=16 panels through SMEM.
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (b >= static_cast<int64_t>(B)) return;
  const int n0 = static_cast<int>(blockIdx.y) * 64;
  const int tid = threadIdx.x;
  const int ty = tid >> 4;   // 0..7 -> 4 rows each = 32 rows
  const int tx = tid & 15;   // 0..15 -> 4 cols each = 64 cols
  auto load_a = [&](int mm, int kk) -> float {{
    const int idx = TRANS_A ? (kk * M_DIM + mm) : (mm * K_DIM + kk);
    if constexpr (A_LOWP) {{
      return {lowp_1_to_f}(__ldg(reinterpret_cast<const {lowp_ty}*>(A_in) + idx));
    }} else {{
      return __ldg(reinterpret_cast<const float*>(A_in) + idx);
    }}
  }};
  auto store_tile = [&](int m0, float acc[4][4]) {{
    const int n_col4 = (n0 >> 2) + tx;
    const int n_dim4 = N_DIM >> 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      const int mm = m0 + ty * 4 + i;
      if (mm < M_DIM) {{
        float v0 = alpha * acc[i][0];
        float v1 = alpha * acc[i][1];
        float v2 = alpha * acc[i][2];
        float v3 = alpha * acc[i][3];
        const int64_t c_idx4 = (b * M_DIM + mm) * n_dim4 + n_col4;
        if constexpr (OUT_LOWP) {{
          uint2* c_u2 = reinterpret_cast<uint2*>(C_out);
          if constexpr (BETA1) {{
            const uint2 prev = c_u2[c_idx4];
            const float2 p0 = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&prev.x));
            const float2 p1 = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&prev.y));
            v0 += p0.x; v1 += p0.y; v2 += p1.x; v3 += p1.y;
          }}
          {lowp_ty2} h0 = {lowp_f2_to_2}(make_float2(v0, v1));
          {lowp_ty2} h1 = {lowp_f2_to_2}(make_float2(v2, v3));
          uint2 out_u;
          out_u.x = *reinterpret_cast<const uint32_t*>(&h0);
          out_u.y = *reinterpret_cast<const uint32_t*>(&h1);
          c_u2[c_idx4] = out_u;
        }} else {{
          float4* c_f4 = reinterpret_cast<float4*>(C_out);
          if constexpr (BETA1) {{
            const float4 prev = c_f4[c_idx4];
            v0 += prev.x; v1 += prev.y; v2 += prev.z; v3 += prev.w;
          }}
          c_f4[c_idx4] = make_float4(v0, v1, v2, v3);
        }}
      }}
    }}
  }};

  if constexpr (K_DIM <= 32) {{
    __shared__ float b_sm[K_DIM][65];
    __shared__ float a_sm[32][K_DIM + 1];
    const int n_dim4 = N_DIM >> 2;
    const int n0_4 = n0 >> 2;
    // Coalesced 128-bit load of B[b, 0..K_DIM-1, n0..n0+63] ONCE into SMEM.
    for (int g = tid; g < K_DIM * 16; g += 128) {{
      const int kk = g >> 4;
      const int c4 = g & 15;
      const int64_t b_idx4 = (b * K_DIM + kk) * n_dim4 + n0_4 + c4;
      if constexpr (B_LOWP) {{
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(B_in) + b_idx4);
        const float2 lo = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw.x));
        const float2 hi = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw.y));
        b_sm[kk][c4 * 4 + 0] = lo.x;
        b_sm[kk][c4 * 4 + 1] = lo.y;
        b_sm[kk][c4 * 4 + 2] = hi.x;
        b_sm[kk][c4 * 4 + 3] = hi.y;
      }} else {{
        const float4 bv = __ldg(reinterpret_cast<const float4*>(B_in) + b_idx4);
        b_sm[kk][c4 * 4 + 0] = bv.x;
        b_sm[kk][c4 * 4 + 1] = bv.y;
        b_sm[kk][c4 * 4 + 2] = bv.z;
        b_sm[kk][c4 * 4 + 3] = bv.w;
      }}
    }}
    for (int m0 = 0; m0 < M_DIM; m0 += 32) {{
      for (int idx = tid; idx < 32 * K_DIM; idx += 128) {{
        const int mr = idx / K_DIM;
        const int kk = idx - mr * K_DIM;
        const int mm = m0 + mr;
        a_sm[mr][kk] = (mm < M_DIM) ? load_a(mm, kk) : 0.0f;
      }}
      __syncthreads();
      float acc[4][4] = {{}};
#pragma unroll
      for (int kk = 0; kk < K_DIM; ++kk) {{
        float ra[4], rb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) ra[i] = a_sm[ty * 4 + i][kk];
#pragma unroll
        for (int j = 0; j < 4; ++j) rb[j] = b_sm[kk][tx * 4 + j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {{
#pragma unroll
          for (int j = 0; j < 4; ++j) {{
            acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
          }}
        }}
      }}
      store_tile(m0, acc);
      __syncthreads();
    }}
  }} else {{
    constexpr int kBK = 16;
    __shared__ float b_sm[kBK][65];
    __shared__ float a_sm[32][kBK + 1];
    const int n_dim4 = N_DIM >> 2;
    const int n0_4 = n0 >> 2;
    for (int m0 = 0; m0 < M_DIM; m0 += 32) {{
      float acc[4][4] = {{}};
      for (int k0 = 0; k0 < K_DIM; k0 += kBK) {{
#pragma unroll
        for (int g = tid; g < kBK * 16; g += 128) {{
          const int kr = g >> 4;
          const int c4 = g & 15;
          const int kk = k0 + kr;
          if (kk < K_DIM) {{
            const int64_t b_idx4 = (b * K_DIM + kk) * n_dim4 + n0_4 + c4;
            if constexpr (B_LOWP) {{
              const uint2 raw = __ldg(reinterpret_cast<const uint2*>(B_in) + b_idx4);
              const float2 lo = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw.x));
              const float2 hi = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw.y));
              b_sm[kr][c4 * 4 + 0] = lo.x;
              b_sm[kr][c4 * 4 + 1] = lo.y;
              b_sm[kr][c4 * 4 + 2] = hi.x;
              b_sm[kr][c4 * 4 + 3] = hi.y;
            }} else {{
              const float4 bv = __ldg(reinterpret_cast<const float4*>(B_in) + b_idx4);
              b_sm[kr][c4 * 4 + 0] = bv.x;
              b_sm[kr][c4 * 4 + 1] = bv.y;
              b_sm[kr][c4 * 4 + 2] = bv.z;
              b_sm[kr][c4 * 4 + 3] = bv.w;
            }}
          }} else {{
            b_sm[kr][c4 * 4 + 0] = 0.0f;
            b_sm[kr][c4 * 4 + 1] = 0.0f;
            b_sm[kr][c4 * 4 + 2] = 0.0f;
            b_sm[kr][c4 * 4 + 3] = 0.0f;
          }}
        }}
#pragma unroll
        for (int idx = tid; idx < 32 * kBK; idx += 128) {{
          const int mr = idx >> 4;
          const int kr = idx & 15;
          const int mm = m0 + mr;
          const int kk = k0 + kr;
          a_sm[mr][kr] = (mm < M_DIM && kk < K_DIM) ? load_a(mm, kk) : 0.0f;
        }}
        __syncthreads();
#pragma unroll
        for (int kr = 0; kr < kBK; ++kr) {{
          float ra[4], rb[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) ra[i] = a_sm[ty * 4 + i][kr];
#pragma unroll
          for (int j = 0; j < 4; ++j) rb[j] = b_sm[kr][tx * 4 + j];
#pragma unroll
          for (int i = 0; i < 4; ++i) {{
#pragma unroll
            for (int j = 0; j < 4; ++j) {{
              acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
            }}
          }}
        }}
        __syncthreads();
      }}
      store_tile(m0, acc);
    }}
  }}
}}
""",
        )

    if uses_lowp_bcast_a_gemm:
        kernel_defs.insert(
            0,
            f"""
template <int M_DIM, int N_DIM, int K_DIM, bool TRANS_A, bool A_LOWP, bool B_LOWP, bool OUT_LOWP, bool BETA1>
__global__ void __launch_bounds__(256) {prefix}lowp_bcast_a_batched_gemm(
    int B, float alpha,
    const void* __restrict__ A_in,
    const void* __restrict__ B_in,
    void* __restrict__ C_out) {{
  constexpr int kCols2 = N_DIM >> 1;
  constexpr int kBPerBlk = (kCols2 <= 64) ? 4 : ((kCols2 <= 128) ? 2 : 1);
  constexpr int kTotalA = M_DIM * K_DIM;
  __shared__ float a_sm[M_DIM][K_DIM];
  const int tid = threadIdx.x;
  for (int idx = tid; idx < kTotalA; idx += blockDim.x) {{
    float av;
    if constexpr (A_LOWP) {{
      av = {lowp_1_to_f}(reinterpret_cast<const {lowp_ty}*>(A_in)[idx]);
    }} else {{
      av = reinterpret_cast<const float*>(A_in)[idx];
    }}
    if constexpr (TRANS_A) {{
      const int kk = idx / M_DIM;
      const int mm = idx - kk * M_DIM;
      a_sm[mm][kk] = av;
    }} else {{
      const int mm = idx / K_DIM;
      const int kk = idx - mm * K_DIM;
      a_sm[mm][kk] = av;
    }}
  }}
  __syncthreads();
  const int sub_b = tid / kCols2;
  const int col2 = tid - sub_b * kCols2;
  const int64_t b = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kBPerBlk) + static_cast<int64_t>(sub_b);
  if (sub_b >= kBPerBlk || b >= static_cast<int64_t>(B)) return;
  if constexpr (B_LOWP && K_DIM <= 32) {{
    // Vectorized 2-column lowp2 loads (1 reg/k) with compile-time unrolled K
    // indexing so b_reg16 stays 100% in hardware registers (zero local spill).
    {lowp_ty2} b_reg16[K_DIM];
    const {lowp_ty2}* __restrict__ b_lp2 = reinterpret_cast<const {lowp_ty2}*>(B_in);
#pragma unroll
    for (int k = 0; k < K_DIM; ++k) {{
      b_reg16[k] = __ldg(b_lp2 + (b * K_DIM + k) * kCols2 + col2);
    }}
    for (int m = 0; m < M_DIM; ++m) {{
      float acc0 = 0.0f;
      float acc1 = 0.0f;
#pragma unroll
      for (int k = 0; k < K_DIM; ++k) {{
        const float av = a_sm[m][k];
        if (av != 0.0f) {{
          const float2 bv = {lowp_2_to_f2}(b_reg16[k]);
          acc0 = fmaf(av, bv.x, acc0);
          acc1 = fmaf(av, bv.y, acc1);
        }}
      }}
      float v0 = alpha * acc0;
      float v1 = alpha * acc1;
      const int64_t c_idx2 = (b * M_DIM + m) * kCols2 + col2;
      if constexpr (OUT_LOWP) {{
        {lowp_ty2}* c_lp2 = reinterpret_cast<{lowp_ty2}*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = {lowp_2_to_f2}(c_lp2[c_idx2]);
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_lp2[c_idx2] = {lowp_f2_to_2}(make_float2(v0, v1));
      }} else {{
        float2* c_f2 = reinterpret_cast<float2*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = c_f2[c_idx2];
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_f2[c_idx2] = make_float2(v0, v1);
      }}
    }}
  }} else if constexpr (!B_LOWP && K_DIM <= 16) {{
    float2 b_reg[K_DIM];
    const float2* __restrict__ b_f2 = reinterpret_cast<const float2*>(B_in);
#pragma unroll
    for (int k = 0; k < K_DIM; ++k) {{
      b_reg[k] = __ldg(b_f2 + (b * K_DIM + k) * kCols2 + col2);
    }}
    for (int m = 0; m < M_DIM; ++m) {{
      float acc0 = 0.0f;
      float acc1 = 0.0f;
#pragma unroll
      for (int k = 0; k < K_DIM; ++k) {{
        const float av = a_sm[m][k];
        if (av != 0.0f) {{
          acc0 = fmaf(av, b_reg[k].x, acc0);
          acc1 = fmaf(av, b_reg[k].y, acc1);
        }}
      }}
      float v0 = alpha * acc0;
      float v1 = alpha * acc1;
      const int64_t c_idx2 = (b * M_DIM + m) * kCols2 + col2;
      if constexpr (OUT_LOWP) {{
        {lowp_ty2}* c_lp2 = reinterpret_cast<{lowp_ty2}*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = {lowp_2_to_f2}(c_lp2[c_idx2]);
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_lp2[c_idx2] = {lowp_f2_to_2}(make_float2(v0, v1));
      }} else {{
        float2* c_f2 = reinterpret_cast<float2*>(C_out);
        if constexpr (BETA1) {{
          const float2 prev = c_f2[c_idx2];
          v0 += prev.x;
          v1 += prev.y;
        }}
        c_f2[c_idx2] = make_float2(v0, v1);
      }}
    }}
  }} else {{
    // Zero-spill M-tiled streaming-K path for wide/tall sparse broadcast-A
    // contractions (e.g. K > 16 in FP32 or K > 32 in BF16/FP16). Warp-uniform
    // non-zero checks skip dead B column loads completely.
    constexpr int kMTile = 16;
    for (int m0 = 0; m0 < M_DIM; m0 += kMTile) {{
      const int m_lim = (M_DIM - m0 < kMTile) ? (M_DIM - m0) : kMTile;
      float acc0[kMTile];
      float acc1[kMTile];
#pragma unroll
      for (int mi = 0; mi < kMTile; ++mi) {{
        acc0[mi] = 0.0f;
        acc1[mi] = 0.0f;
      }}
      for (int k = 0; k < K_DIM; ++k) {{
        bool any_nz = false;
#pragma unroll
        for (int mi = 0; mi < kMTile; ++mi) {{
          if (mi < m_lim && a_sm[m0 + mi][k] != 0.0f) any_nz = true;
        }}
        if (any_nz) {{
          float2 bv;
          if constexpr (B_LOWP) {{
            const {lowp_ty2}* __restrict__ b_lp2 = reinterpret_cast<const {lowp_ty2}*>(B_in);
            bv = {lowp_2_to_f2}(__ldg(b_lp2 + (b * K_DIM + k) * kCols2 + col2));
          }} else {{
            const float2* __restrict__ b_f2 = reinterpret_cast<const float2*>(B_in);
            bv = __ldg(b_f2 + (b * K_DIM + k) * kCols2 + col2);
          }}
#pragma unroll
          for (int mi = 0; mi < kMTile; ++mi) {{
            if (mi < m_lim) {{
              const float av = a_sm[m0 + mi][k];
              if (av != 0.0f) {{
                acc0[mi] = fmaf(av, bv.x, acc0[mi]);
                acc1[mi] = fmaf(av, bv.y, acc1[mi]);
              }}
            }}
          }}
        }}
      }}
      for (int mi = 0; mi < m_lim; ++mi) {{
        float v0 = alpha * acc0[mi];
        float v1 = alpha * acc1[mi];
        const int64_t c_idx2 = (b * M_DIM + (m0 + mi)) * kCols2 + col2;
        if constexpr (OUT_LOWP) {{
          {lowp_ty2}* c_lp2 = reinterpret_cast<{lowp_ty2}*>(C_out);
          if constexpr (BETA1) {{
            const float2 prev = {lowp_2_to_f2}(c_lp2[c_idx2]);
            v0 += prev.x;
            v1 += prev.y;
          }}
          c_lp2[c_idx2] = {lowp_f2_to_2}(make_float2(v0, v1));
        }} else {{
          float2* c_f2 = reinterpret_cast<float2*>(C_out);
          if constexpr (BETA1) {{
            const float2 prev = c_f2[c_idx2];
            v0 += prev.x;
            v1 += prev.y;
          }}
          c_f2[c_idx2] = make_float2(v0, v1);
        }}
      }}
    }}
  }}
}}
""",
        )

    if uses_simt_fp32_grouped_gemm:
        kernel_defs.insert(
            0,
            emit_run_grouped_simt_fp32_helpers(
                prefix=prefix,
                min_ctas=rgg_simt_budget.min_ctas_per_sm,
            ),
        )

    if uses_dynk_gemm_tn_wmma:
        kernel_defs.insert(
            0,
            f"""
template <typename T_WMMA, typename TA, typename TB, int BM, int BN>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_wmma(
    int M, int N, int64_t K, float alpha,
    const TA* __restrict__ A,
    const TB* __restrict__ B,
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
  const int b_idx = static_cast<int>(blockIdx.z) / split_k;
  const int sk_idx = static_cast<int>(blockIdx.z) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(M) * static_cast<int64_t>(ldc);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool a_vec8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & 15u) == 0u);
  const bool b_vec8 = ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & 15u) == 0u);
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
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
  if constexpr (sizeof(TA) == sizeof(T_WMMA) && sizeof(TB) == sizeof(T_WMMA)) {{
    if (a_vec8 && b_vec8) {{
      // 2-stage cp.async.cg double-buffered pipeline: bypasses register file for
      // A/B loads, cuts per-tile barriers in half (1 __syncthreads per kBK), and
      // overlaps next-tile HBM fetches with current-tile Tensor Core MMA.
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        T_WMMA* sA_s = sm_base + stage * kStageElems;
        T_WMMA* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool ok = (kc < k_end) && (m0 + c8 + 7 < M);
          const void* gp = ok ? static_cast<const void*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8) : static_cast<const void*>(Ab);
          {prefix}dynk_cp_async_cg_16(sA_s + r * kSA + c8, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool ok = (kc < k_end) && (n0 + c8 + 7 < N);
          const void* gp = ok ? static_cast<const void*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8) : static_cast<const void*>(Bb);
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
    }} else {{
      T_WMMA* sA = sm_base;
      T_WMMA* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk + r;
          if (kc < k_end && a_vec8 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint4*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint4*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
          }} else if (kc < k_end && a_vec4 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint2*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
            *reinterpret_cast<uint2*>(sA + r * kSA + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? reinterpret_cast<const T_WMMA*>(Ab)[kc * static_cast<int64_t>(M) + m0 + c8 + q] : zval;
            }}
          }}
        }}
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk + r;
          if (kc < k_end && b_vec8 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint4*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint4*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
          }} else if (kc < k_end && b_vec4 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint2*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
            *reinterpret_cast<uint2*>(sB + r * kSB + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? reinterpret_cast<const T_WMMA*>(Bb)[kc * static_cast<int64_t>(N) + n0 + c8 + q] : zval;
            }}
          }}
        }}
        __syncthreads();
        compute_stage(sA, sB);
        __syncthreads();
      }}
    }}
  }} else {{
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAgroups8; g += 256) {{
        const int r = g / kAcols8;
        const int c8 = (g - r * kAcols8) << 3;
        const int64_t kc = kk + r;
        if constexpr (sizeof(TA) == sizeof(T_WMMA)) {{
          if (kc < k_end && a_vec8 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint4*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint4*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
          }} else if (kc < k_end && a_vec4 && (m0 + c8 + 7 < M)) {{
            *reinterpret_cast<uint2*>(sA + r * kSA + c8) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8));
            *reinterpret_cast<uint2*>(sA + r * kSA + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? reinterpret_cast<const T_WMMA*>(Ab)[kc * static_cast<int64_t>(M) + m0 + c8 + q] : zval;
            }}
          }}
        }} else {{
          if (kc < k_end && a_vec4 && (m0 + c8 + 7 < M)) {{
            float v0[4], v1[4];
            {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + c8, v0);
            {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + 4, v1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              sA[r * kSA + c8 + q] = {prefix}dynk_from_f32<T_WMMA>(v0[q]);
              sA[r * kSA + c8 + 4 + q] = {prefix}dynk_from_f32<T_WMMA>(v1[q]);
            }}
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sA[r * kSA + c8 + q] = (kc < k_end && m0 + c8 + q < M) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(Ab + kc * static_cast<int64_t>(M) + m0 + c8 + q))) : zval;
            }}
          }}
        }}
      }}
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
        if constexpr (sizeof(TB) == sizeof(T_WMMA)) {{
          if (kc < k_end && b_vec8 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint4*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint4*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
          }} else if (kc < k_end && b_vec4 && (n0 + c8 + 7 < N)) {{
            *reinterpret_cast<uint2*>(sB + r * kSB + c8) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8));
            *reinterpret_cast<uint2*>(sB + r * kSB + c8 + 4) = __ldg(reinterpret_cast<const uint2*>(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + 4));
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? reinterpret_cast<const T_WMMA*>(Bb)[kc * static_cast<int64_t>(N) + n0 + c8 + q] : zval;
            }}
          }}
        }} else {{
          if (kc < k_end && b_vec4 && (n0 + c8 + 7 < N)) {{
            float v0[4], v1[4];
            {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + c8, v0);
            {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + 4, v1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              sB[r * kSB + c8 + q] = {prefix}dynk_from_f32<T_WMMA>(v0[q]);
              sB[r * kSB + c8 + 4 + q] = {prefix}dynk_from_f32<T_WMMA>(v1[q]);
            }}
          }} else {{
#pragma unroll
            for (int q = 0; q < 8; ++q) {{
              sB[r * kSB + c8 + q] = (kc < k_end && n0 + c8 + q < N) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(Bb + kc * static_cast<int64_t>(N) + n0 + c8 + q))) : zval;
            }}
          }}
        }}
      }}
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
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
      const float v = alpha * sum;
      if (write_direct) Cb[r * ldc + c] = v;
      else atomicAdd(Cb + r * ldc + c, v);
    }}
  }}
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_64:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int BM = 64>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_64x64(
    int M, int N, int64_t K, float alpha,
    const TA* __restrict__ A,
    const TB* __restrict__ B,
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
  const int b_idx = static_cast<int>(blockIdx.z) / split_k;
  const int sk_idx = static_cast<int>(blockIdx.z) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(M) * static_cast<int64_t>(ldc);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / (BM * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * (BM * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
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
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  if constexpr (sizeof(TA) == 4 && sizeof(TB) == 4) {{
    if (a_vec4 && b_vec4) {{
      // 2-stage cp.async.cg double-buffered pipeline for FP32 dynamic-K GEMM:
      // overlaps global A/B fetches with 4x4 register-blocked FMA and halves barriers.
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        float* sA_s = sm_base + stage * kStageElems;
        float* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk_s + lr;
          const bool ok = (kc < k_end) && (m0 + lc4 + 3 < M);
          const void* gp = ok ? static_cast<const void*>(Ab + kc * static_cast<int64_t>(M) + m0 + lc4) : static_cast<const void*>(Ab);
          {prefix}dynk_cp_async_cg_16(sA_s + lr * kSA + lc4, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int64_t kc = kk_s + lr;
          const bool ok = (kc < k_end) && (n0 + lc4 + 3 < N);
          const void* gp = ok ? static_cast<const void*>(Bb + kc * static_cast<int64_t>(N) + n0 + lc4) : static_cast<const void*>(Bb);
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
      if constexpr (kKSplit > 1) __syncthreads();
    }} else {{
      float* sA = sm_base;
      float* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk + lr;
          float va[4];
          if (kc < k_end && a_vec4 && (m0 + lc4 + 3 < M)) {{
            {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + lc4, va);
          }} else {{
#pragma unroll
            for (int c = 0; c < 4; ++c) {{
              va[c] = (kc < k_end && m0 + lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(Ab + kc * static_cast<int64_t>(M) + m0 + lc4 + c)) : 0.0f;
            }}
          }}
          *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int64_t kc = kk + lr;
          float vb[4];
          if (kc < k_end && b_vec4 && (n0 + lc4 + 3 < N)) {{
            {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + lc4, vb);
          }} else {{
#pragma unroll
            for (int c = 0; c < 4; ++c) {{
              vb[c] = (kc < k_end && n0 + lc4 + c < N) ? {prefix}dynk_to_f32(__ldg(Bb + kc * static_cast<int64_t>(N) + n0 + lc4 + c)) : 0.0f;
            }}
          }}
          *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
        }}
        __syncthreads();
        compute_tile(sA, sB);
        __syncthreads();
      }}
    }}
  }} else
#endif
  {{
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAGrps; g += 256) {{
        const int lr = g / (BM >> 2);
        const int lc4 = (g - lr * (BM >> 2)) << 2;
        const int64_t kc = kk + lr;
        float va[4];
        if (kc < k_end && a_vec4 && (m0 + lc4 + 3 < M)) {{
          {prefix}dynk_load4(Ab + kc * static_cast<int64_t>(M) + m0 + lc4, va);
        }} else {{
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            va[c] = (kc < k_end && m0 + lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(Ab + kc * static_cast<int64_t>(M) + m0 + lc4 + c)) : 0.0f;
          }}
        }}
        *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
      }}
#pragma unroll
      for (int g = tid; g < kBGrps; g += 256) {{
        const int lr = g >> 4;
        const int lc4 = (g & 15) << 2;
        const int64_t kc = kk + lr;
        float vb[4];
        if (kc < k_end && b_vec4 && (n0 + lc4 + 3 < N)) {{
          {prefix}dynk_load4(Bb + kc * static_cast<int64_t>(N) + n0 + lc4, vb);
        }} else {{
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            vb[c] = (kc < k_end && n0 + lc4 + c < N) ? {prefix}dynk_to_f32(__ldg(Bb + kc * static_cast<int64_t>(N) + n0 + lc4 + c)) : 0.0f;
          }}
        }}
        *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
      }}
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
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
            if (c < N) Cb[r * ldc + c] = alpha * acc[i][j];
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
            if (c < N) atomicAdd(Cb + r * ldc + c, alpha * acc[i][j]);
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
        const float v = alpha * sum;
        if (write_direct) Cb[r * ldc + c] = v;
        else atomicAdd(Cb + r * ldc + c, v);
      }}
    }}
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_wmma_b2:
        kernel_defs.insert(
            0,
            f"""
template <typename T_WMMA, typename TA, typename TB, int BM, int BN>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_wmma_b2(
    int M, int N0, int N1, int64_t K, float alpha0, float alpha1,
    const TA* __restrict__ A,
    const TB* __restrict__ B0,
    const TB* __restrict__ B1,
    float* __restrict__ C0, int ldc0,
    float* __restrict__ C1, int ldc1,
    int split_k, int write_direct0, int write_direct1) {{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  const int N = N0 + N1;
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
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool a_vec8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  const bool b0_vec8 = ((N0 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec8 = ((N1 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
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
  if constexpr (sizeof(TA) == sizeof(T_WMMA) && sizeof(TB) == sizeof(T_WMMA)) {{
    if (a_vec8 && b0_vec8 && b1_vec8) {{
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        T_WMMA* sA_s = sm_base + stage * kStageElems;
        T_WMMA* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool ok = (kc < k_end) && (c8 + 7 < M);
          const void* gp = ok ? static_cast<const void*>(A + kc * static_cast<int64_t>(M) + c8) : static_cast<const void*>(A);
          {prefix}dynk_cp_async_cg_16(sA_s + r * kSA + c8, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk_s + r;
          const bool in0 = (c8 < N0);
          const bool ok = (kc < k_end) && (c8 + 7 < N);
          const void* gp = ok
              ? (in0 ? static_cast<const void*>(B0 + kc * static_cast<int64_t>(N0) + c8)
                     : static_cast<const void*>(B1 + kc * static_cast<int64_t>(N1) + (c8 - N0)))
              : static_cast<const void*>(B0);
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
    }} else {{
      T_WMMA* sA = sm_base;
      T_WMMA* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAgroups8; g += 256) {{
          const int r = g / kAcols8;
          const int c8 = (g - r * kAcols8) << 3;
          const int64_t kc = kk + r;
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            sA[r * kSA + c8 + q] = (kc < k_end && c8 + q < M) ? reinterpret_cast<const T_WMMA*>(A)[kc * static_cast<int64_t>(M) + c8 + q] : zval;
          }}
        }}
        for (int g = tid; g < kBgroups8; g += 256) {{
          const int r = g / kBcols8;
          const int c8 = (g - r * kBcols8) << 3;
          const int64_t kc = kk + r;
#pragma unroll
          for (int q = 0; q < 8; ++q) {{
            const int cc = c8 + q;
            sB[r * kSB + cc] = (kc < k_end && cc < N)
                ? (cc < N0 ? reinterpret_cast<const T_WMMA*>(B0)[kc * static_cast<int64_t>(N0) + cc]
                           : reinterpret_cast<const T_WMMA*>(B1)[kc * static_cast<int64_t>(N1) + (cc - N0)])
                : zval;
          }}
        }}
        __syncthreads();
        compute_stage(sA, sB);
        __syncthreads();
      }}
    }}
  }} else {{
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAgroups8; g += 256) {{
        const int r = g / kAcols8;
        const int c8 = (g - r * kAcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          sA[r * kSA + c8 + q] = (kc < k_end && c8 + q < M) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + c8 + q))) : zval;
        }}
      }}
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          const int cc = c8 + q;
          sB[r * kSB + cc] = (kc < k_end && cc < N)
              ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0)))))
              : zval;
        }}
      }}
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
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
    const int r = e / BN;
    const int c = e - r * BN;
    if (r < M && c < N) {{
      float sum = sm_c[e];
#pragma unroll
      for (int kh = 1; kh < kWKSplit; ++kh) sum += sm_c[kh * kTileElems + e];
      if (c < N0) {{
        const float v = alpha0 * sum;
        if (write_direct0) C0[r * ldc0 + c] = v;
        else atomicAdd(C0 + r * ldc0 + c, v);
      }} else {{
        const float v = alpha1 * sum;
        const int c1 = c - N0;
        if (write_direct1) C1[r * ldc1 + c1] = v;
        else atomicAdd(C1 + r * ldc1 + c1, v);
      }}
    }}
  }}
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_64_b2:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int BM = 64>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_64x64_b2(
    int M, int N0, int N1, int64_t K, float alpha0, float alpha1,
    const TA* __restrict__ A,
    const TB* __restrict__ B0,
    const TB* __restrict__ B1,
    float* __restrict__ C0, int ldc0,
    float* __restrict__ C1, int ldc1,
    int split_k, int write_direct0, int write_direct1) {{
  const int N = N0 + N1;
  const int col0 = static_cast<int>(blockIdx.x) * 64;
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
  const int tid = threadIdx.x;
  const int grp = (kKSplit == 1) ? 0 : (tid / (BM * 4));
  const int ltid = (kKSplit == 1) ? tid : (tid - grp * (BM * 4));
  const int ty = ltid >> 4;
  const int tx = ltid & 15;
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  const bool b0_vec4 = ((N0 & 3) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec4 = ((N1 & 3) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (sizeof(TA) == sizeof(float) && sizeof(TB) == sizeof(float)) {{
    if (a_vec4 && b0_vec4 && b1_vec4) {{
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        float* sA_s = sm_base + stage * kStageElems;
        float* sB_s = sA_s + kBK * kSA;
#pragma unroll
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk_s + lr;
          const bool ok = (kc < k_end) && (lc4 + 3 < M);
          const void* gp = ok ? static_cast<const void*>(A + kc * static_cast<int64_t>(M) + lc4) : static_cast<const void*>(A);
          {prefix}dynk_cp_async_cg_16(sA_s + lr * kSA + lc4, gp, ok);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int gc4 = col0 + lc4;
          const int64_t kc = kk_s + lr;
          const bool in0 = (gc4 < N0);
          const bool ok = (kc < k_end) && (gc4 + 3 < N);
          const void* gp = ok
              ? (in0 ? static_cast<const void*>(B0 + kc * static_cast<int64_t>(N0) + gc4)
                     : static_cast<const void*>(B1 + kc * static_cast<int64_t>(N1) + (gc4 - N0)))
              : static_cast<const void*>(B0);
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
      if constexpr (kKSplit > 1) __syncthreads();
    }} else {{
      float* sA = sm_base;
      float* sB = sA + kBK * kSA;
      for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
        for (int g = tid; g < kAGrps; g += 256) {{
          const int lr = g / (BM >> 2);
          const int lc4 = (g - lr * (BM >> 2)) << 2;
          const int64_t kc = kk + lr;
          float va[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            va[c] = (kc < k_end && lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + lc4 + c)) : 0.0f;
          }}
          *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
        }}
#pragma unroll
        for (int g = tid; g < kBGrps; g += 256) {{
          const int lr = g >> 4;
          const int lc4 = (g & 15) << 2;
          const int64_t kc = kk + lr;
          float vb[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {{
            const int cc = col0 + lc4 + c;
            vb[c] = (kc < k_end && cc < N)
                ? {prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0))))
                : 0.0f;
          }}
          *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
        }}
        __syncthreads();
        compute_tile(sA, sB);
        __syncthreads();
      }}
    }}
  }} else
#endif
  {{
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAGrps; g += 256) {{
        const int lr = g / (BM >> 2);
        const int lc4 = (g - lr * (BM >> 2)) << 2;
        const int64_t kc = kk + lr;
        float va[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          va[c] = (kc < k_end && lc4 + c < M) ? {prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + lc4 + c)) : 0.0f;
        }}
        *reinterpret_cast<float4*>(sA + lr * kSA + lc4) = make_float4(va[0], va[1], va[2], va[3]);
      }}
#pragma unroll
      for (int g = tid; g < kBGrps; g += 256) {{
        const int lr = g >> 4;
        const int lc4 = (g & 15) << 2;
        const int64_t kc = kk + lr;
        float vb[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {{
          const int cc = col0 + lc4 + c;
          vb[c] = (kc < k_end && cc < N)
              ? {prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0))))
              : 0.0f;
        }}
        *reinterpret_cast<float4*>(sB + lr * kSB + lc4) = make_float4(vb[0], vb[1], vb[2], vb[3]);
      }}
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
  }}
  if constexpr (kKSplit == 1) {{
#pragma unroll
    for (int i = 0; i < 4; ++i) {{
      const int r = ty * 4 + i;
      if (r < M) {{
#pragma unroll
        for (int j = 0; j < 4; ++j) {{
          const int c = col0 + tx * 4 + j;
          if (c < N) {{
            if (c < N0) {{
              const float v = alpha0 * acc[i][j];
              if (write_direct0) C0[r * ldc0 + c] = v;
              else atomicAdd(C0 + r * ldc0 + c, v);
            }} else {{
              const float v = alpha1 * acc[i][j];
              const int c1 = c - N0;
              if (write_direct1) C1[r * ldc1 + c1] = v;
              else atomicAdd(C1 + r * ldc1 + c1, v);
            }}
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
      const int r = e >> 6;
      const int c = col0 + (e & 63);
      if (r < M && c < N) {{
        float sum = sm_r[e];
#pragma unroll
        for (int g = 1; g < kKSplit; ++g) sum += sm_r[g * kTileElems + e];
        if (c < N0) {{
          const float v = alpha0 * sum;
          if (write_direct0) C0[r * ldc0 + c] = v;
          else atomicAdd(C0 + r * ldc0 + c, v);
        }} else {{
          const float v = alpha1 * sum;
          const int c1 = c - N0;
          if (write_direct1) C1[r * ldc1 + c1] = v;
          else atomicAdd(C1 + r * ldc1 + c1, v);
        }}
      }}
    }}
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_wmma_sum2:
        kernel_defs.insert(0, emit_dynk_gemm_tn_wmma_sum2(prefix))
    if uses_dynk_gemm_tn_64_sum2:
        kernel_defs.insert(0, emit_dynk_gemm_tn_64x64_sum2(prefix))
    if uses_dynk_gemm_tn_narrow_sum2:
        kernel_defs.insert(0, emit_dynk_gemm_tn_narrow_sum2(prefix))

    if (
        uses_dynk_gemm_tn_wmma
        or uses_dynk_gemm_tn_64
        or uses_dynk_gemm_tn_wmma_sum2
        or uses_dynk_gemm_tn_64_sum2
    ):
        kernel_defs.insert(
            0,
            f"""
__device__ __forceinline__ void {prefix}dynk_cp_async_cg_16(
    void* smem_ptr, const void* gmem_ptr, bool pred) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_narrow:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int kMaxM = 32, int kMaxN = 16>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_narrow(
    int M, int N, int64_t K, float alpha,
    const TA* __restrict__ A,
    const TB* __restrict__ B,
    float* __restrict__ C,
    int ldc, int split_k, int write_direct, int transpose_out) {{
  const int b_idx = static_cast<int>(blockIdx.x) / split_k;
  const int sk_idx = static_cast<int>(blockIdx.x) - b_idx * split_k;
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(transpose_out ? N : M) * static_cast<int64_t>(ldc);
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_r[8][kMaxN][kMaxM];
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  if (a_vec4) {{
    // Vectorized 4-element-per-lane path: 4x wider coalesced global loads (LDG.64/LDG.128),
    // 2x K-loop unrolling for memory latency hiding, and compile-time kMaxN unrolling.
    const int m4 = M >> 2;
    const int m4_pad = (m4 <= 1) ? 1 : ((m4 <= 2) ? 2 : ((m4 <= 4) ? 4 : ((m4 <= 8) ? 8 : 16)));
    const int shift_m4 = (m4 <= 1) ? 0 : ((m4 <= 2) ? 1 : ((m4 <= 4) ? 2 : ((m4 <= 8) ? 3 : 4)));
    const int rows_per_warp = 32 >> shift_m4;
    const int col_m4 = lane & (m4_pad - 1);
    const int sub_r = lane >> shift_m4;
    const int warp_k0 = warp_id * rows_per_warp;
    const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
    const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
    const int n4 = N >> 2;
    const int src_base = sub_r << shift_m4;
    float acc[4][kMaxN];
#pragma unroll
    for (int q = 0; q < 4; ++q) {{
#pragma unroll
      for (int j = 0; j < kMaxN; ++j) acc[q][j] = 0.0f;
    }}
    if (b_vec4 && n4 <= m4_pad) {{
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += 2LL * blk_k_stride) {{
        const int64_t k0 = kb + sub_r;
        const int64_t k1 = k0 + blk_k_stride;
        const bool v0 = (k0 < k_end);
        const bool v1 = (k1 < k_end);
        float a0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float b0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float a1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        float b1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        if (v0 && col_m4 < m4) {prefix}dynk_load4(Ab + k0 * static_cast<int64_t>(M) + (col_m4 << 2), a0);
        if (v0 && col_m4 < n4) {prefix}dynk_load4(Bb + k0 * static_cast<int64_t>(N) + (col_m4 << 2), b0);
        if (v1 && col_m4 < m4) {prefix}dynk_load4(Ab + k1 * static_cast<int64_t>(M) + (col_m4 << 2), a1);
        if (v1 && col_m4 < n4) {prefix}dynk_load4(Bb + k1 * static_cast<int64_t>(N) + (col_m4 << 2), b1);
#pragma unroll
        for (int g = 0; g < (kMaxN >> 2); ++g) {{
          if (g < n4) {{
            const float b00 = __shfl_sync(0xffffffffu, b0[0], src_base + g);
            const float b01 = __shfl_sync(0xffffffffu, b0[1], src_base + g);
            const float b02 = __shfl_sync(0xffffffffu, b0[2], src_base + g);
            const float b03 = __shfl_sync(0xffffffffu, b0[3], src_base + g);
            const float b10 = __shfl_sync(0xffffffffu, b1[0], src_base + g);
            const float b11 = __shfl_sync(0xffffffffu, b1[1], src_base + g);
            const float b12 = __shfl_sync(0xffffffffu, b1[2], src_base + g);
            const float b13 = __shfl_sync(0xffffffffu, b1[3], src_base + g);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc[q][g * 4 + 0] = fmaf(a0[q], b00, fmaf(a1[q], b10, acc[q][g * 4 + 0]));
              acc[q][g * 4 + 1] = fmaf(a0[q], b01, fmaf(a1[q], b11, acc[q][g * 4 + 1]));
              acc[q][g * 4 + 2] = fmaf(a0[q], b02, fmaf(a1[q], b12, acc[q][g * 4 + 2]));
              acc[q][g * 4 + 3] = fmaf(a0[q], b03, fmaf(a1[q], b13, acc[q][g * 4 + 3]));
            }}
          }}
        }}
      }}
    }} else if (b_vec4) {{
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
        const int64_t k = kb + sub_r;
        if (k < k_end && col_m4 < m4) {{
          float av[4];
          {prefix}dynk_load4(Ab + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
          for (int g = 0; g < (kMaxN >> 2); ++g) {{
            if (g < n4) {{
              float bv[4];
              {prefix}dynk_load4(Bb + k * static_cast<int64_t>(N) + (g << 2), bv);
#pragma unroll
              for (int q = 0; q < 4; ++q) {{
                acc[q][g * 4 + 0] = fmaf(av[q], bv[0], acc[q][g * 4 + 0]);
                acc[q][g * 4 + 1] = fmaf(av[q], bv[1], acc[q][g * 4 + 1]);
                acc[q][g * 4 + 2] = fmaf(av[q], bv[2], acc[q][g * 4 + 2]);
                acc[q][g * 4 + 3] = fmaf(av[q], bv[3], acc[q][g * 4 + 3]);
              }}
            }}
          }}
        }}
      }}
    }} else {{
      for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
        const int64_t k = kb + sub_r;
        if (k < k_end && col_m4 < m4) {{
          float av[4];
          {prefix}dynk_load4(Ab + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
          for (int j = 0; j < kMaxN; ++j) {{
            if (j < N) {{
              const float bj = {prefix}dynk_to_f32(__ldg(Bb + k * static_cast<int64_t>(N) + j));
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
          if (sub_r == 0 && col_m4 < m4) sm_r[warp_id][j][(col_m4 << 2) + q] = v;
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
      const float a_v = (valid && col_m < M) ? {prefix}dynk_to_f32(__ldg(Ab + k * static_cast<int64_t>(M) + col_m)) : 0.0f;
      if (use_shfl_b) {{
        const float b_own = (valid && col_m < N) ? {prefix}dynk_to_f32(__ldg(Bb + k * static_cast<int64_t>(N) + col_m)) : 0.0f;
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
            const float b_j = {prefix}dynk_to_f32(__ldg(Bb + k * static_cast<int64_t>(N) + j));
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
        if (sub_r == 0 && col_m < M) sm_r[warp_id][j][col_m] = v;
      }}
    }}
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
    if (write_direct) Cb[out_idx] = alpha * sum;
    else atomicAdd(Cb + out_idx, alpha * sum);
  }}
}}
""",
        )

    if uses_dynk_gemm_tn_narrow_b2:
        kernel_defs.insert(
            0,
            f"""
template <typename TA, typename TB, int kMaxM = 32, int kMaxN0 = 8, int kMaxN1 = 8>
__global__ void __launch_bounds__(256) {prefix}dynk_gemm_tn_narrow_b2(
    int M, int N0, int N1, int64_t K, float alpha0, float alpha1,
    const TA* __restrict__ A,
    const TB* __restrict__ B0,
    const TB* __restrict__ B1,
    float* __restrict__ C0, int ldc0,
    float* __restrict__ C1, int ldc1,
    int split_k) {{
  const int sk_idx = static_cast<int>(blockIdx.x);
  const int64_t k_start = (K * static_cast<int64_t>(sk_idx)) / split_k;
  const int64_t k_end = (K * static_cast<int64_t>(sk_idx + 1)) / split_k;
  if (k_start >= k_end) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  __shared__ float sm_r0[8][kMaxN0][kMaxM];
  __shared__ float sm_r1[8][kMaxN1][kMaxM];
  const int m4 = M >> 2;
  const int n0_4 = N0 >> 2;
  const int n1_4 = N1 >> 2;
  const int m4_pad = (m4 <= 1) ? 1 : ((m4 <= 2) ? 2 : ((m4 <= 4) ? 4 : 8));
  const int shift_m4 = (m4 <= 1) ? 0 : ((m4 <= 2) ? 1 : ((m4 <= 4) ? 2 : 3));
  const int rows_per_warp = 32 >> shift_m4;
  const int col_m4 = lane & (m4_pad - 1);
  const int sub_r = lane >> shift_m4;
  const int warp_k0 = warp_id * rows_per_warp;
  const int64_t blk_k_stride = static_cast<int64_t>(8 * rows_per_warp);
  const int src_base = sub_r << shift_m4;
  float acc0[4][kMaxN0];
  float acc1[4][kMaxN1];
#pragma unroll
  for (int q = 0; q < 4; ++q) {{
#pragma unroll
    for (int j = 0; j < kMaxN0; ++j) acc0[q][j] = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxN1; ++j) acc1[q][j] = 0.0f;
  }}
  if (n0_4 <= m4_pad && n1_4 <= m4_pad) {{
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += 2LL * blk_k_stride) {{
      const int64_t k0 = kb + sub_r;
      const int64_t k1 = k0 + blk_k_stride;
      const bool v0 = (k0 < k_end);
      const bool v1 = (k1 < k_end);
      float a0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float a1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float b0_0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, b0_1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      float b1_0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}}, b1_1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
      if (v0 && col_m4 < m4) {prefix}dynk_load4(A + k0 * static_cast<int64_t>(M) + (col_m4 << 2), a0);
      if (v0 && col_m4 < n0_4) {prefix}dynk_load4(B0 + k0 * static_cast<int64_t>(N0) + (col_m4 << 2), b0_0);
      if (v0 && col_m4 < n1_4) {prefix}dynk_load4(B1 + k0 * static_cast<int64_t>(N1) + (col_m4 << 2), b1_0);
      if (v1 && col_m4 < m4) {prefix}dynk_load4(A + k1 * static_cast<int64_t>(M) + (col_m4 << 2), a1);
      if (v1 && col_m4 < n0_4) {prefix}dynk_load4(B0 + k1 * static_cast<int64_t>(N0) + (col_m4 << 2), b0_1);
      if (v1 && col_m4 < n1_4) {prefix}dynk_load4(B1 + k1 * static_cast<int64_t>(N1) + (col_m4 << 2), b1_1);
#pragma unroll
      for (int g = 0; g < (kMaxN0 >> 2); ++g) {{
        if (g < n0_4) {{
          const float u00 = __shfl_sync(0xffffffffu, b0_0[0], src_base + g);
          const float u01 = __shfl_sync(0xffffffffu, b0_0[1], src_base + g);
          const float u02 = __shfl_sync(0xffffffffu, b0_0[2], src_base + g);
          const float u03 = __shfl_sync(0xffffffffu, b0_0[3], src_base + g);
          const float u10 = __shfl_sync(0xffffffffu, b0_1[0], src_base + g);
          const float u11 = __shfl_sync(0xffffffffu, b0_1[1], src_base + g);
          const float u12 = __shfl_sync(0xffffffffu, b0_1[2], src_base + g);
          const float u13 = __shfl_sync(0xffffffffu, b0_1[3], src_base + g);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            acc0[q][g * 4 + 0] = fmaf(a0[q], u00, fmaf(a1[q], u10, acc0[q][g * 4 + 0]));
            acc0[q][g * 4 + 1] = fmaf(a0[q], u01, fmaf(a1[q], u11, acc0[q][g * 4 + 1]));
            acc0[q][g * 4 + 2] = fmaf(a0[q], u02, fmaf(a1[q], u12, acc0[q][g * 4 + 2]));
            acc0[q][g * 4 + 3] = fmaf(a0[q], u03, fmaf(a1[q], u13, acc0[q][g * 4 + 3]));
          }}
        }}
      }}
#pragma unroll
      for (int g = 0; g < (kMaxN1 >> 2); ++g) {{
        if (g < n1_4) {{
          const float w00 = __shfl_sync(0xffffffffu, b1_0[0], src_base + g);
          const float w01 = __shfl_sync(0xffffffffu, b1_0[1], src_base + g);
          const float w02 = __shfl_sync(0xffffffffu, b1_0[2], src_base + g);
          const float w03 = __shfl_sync(0xffffffffu, b1_0[3], src_base + g);
          const float w10 = __shfl_sync(0xffffffffu, b1_1[0], src_base + g);
          const float w11 = __shfl_sync(0xffffffffu, b1_1[1], src_base + g);
          const float w12 = __shfl_sync(0xffffffffu, b1_1[2], src_base + g);
          const float w13 = __shfl_sync(0xffffffffu, b1_1[3], src_base + g);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            acc1[q][g * 4 + 0] = fmaf(a0[q], w00, fmaf(a1[q], w10, acc1[q][g * 4 + 0]));
            acc1[q][g * 4 + 1] = fmaf(a0[q], w01, fmaf(a1[q], w11, acc1[q][g * 4 + 1]));
            acc1[q][g * 4 + 2] = fmaf(a0[q], w02, fmaf(a1[q], w12, acc1[q][g * 4 + 2]));
            acc1[q][g * 4 + 3] = fmaf(a0[q], w03, fmaf(a1[q], w13, acc1[q][g * 4 + 3]));
          }}
        }}
      }}
    }}
  }} else {{
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
      const int64_t k = kb + sub_r;
      if (k < k_end && col_m4 < m4) {{
        float av[4];
        {prefix}dynk_load4(A + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
#pragma unroll
        for (int g = 0; g < (kMaxN0 >> 2); ++g) {{
          if (g < n0_4) {{
            float bv[4];
            {prefix}dynk_load4(B0 + k * static_cast<int64_t>(N0) + (g << 2), bv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc0[q][g * 4 + 0] = fmaf(av[q], bv[0], acc0[q][g * 4 + 0]);
              acc0[q][g * 4 + 1] = fmaf(av[q], bv[1], acc0[q][g * 4 + 1]);
              acc0[q][g * 4 + 2] = fmaf(av[q], bv[2], acc0[q][g * 4 + 2]);
              acc0[q][g * 4 + 3] = fmaf(av[q], bv[3], acc0[q][g * 4 + 3]);
            }}
          }}
        }}
#pragma unroll
        for (int g = 0; g < (kMaxN1 >> 2); ++g) {{
          if (g < n1_4) {{
            float bv[4];
            {prefix}dynk_load4(B1 + k * static_cast<int64_t>(N1) + (g << 2), bv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc1[q][g * 4 + 0] = fmaf(av[q], bv[0], acc1[q][g * 4 + 0]);
              acc1[q][g * 4 + 1] = fmaf(av[q], bv[1], acc1[q][g * 4 + 1]);
              acc1[q][g * 4 + 2] = fmaf(av[q], bv[2], acc1[q][g * 4 + 2]);
              acc1[q][g * 4 + 3] = fmaf(av[q], bv[3], acc1[q][g * 4 + 3]);
            }}
          }}
        }}
      }}
    }}
  }}
#pragma unroll
  for (int j = 0; j < kMaxN0; ++j) {{
    if (j < N0) {{
#pragma unroll
      for (int q = 0; q < 4; ++q) {{
        float v = acc0[q][j];
        for (int off = 16; off >= m4_pad; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (sub_r == 0 && col_m4 < m4) sm_r0[warp_id][j][(col_m4 << 2) + q] = v;
      }}
    }}
  }}
#pragma unroll
  for (int j = 0; j < kMaxN1; ++j) {{
    if (j < N1) {{
#pragma unroll
      for (int q = 0; q < 4; ++q) {{
        float v = acc1[q][j];
        for (int off = 16; off >= m4_pad; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (sub_r == 0 && col_m4 < m4) sm_r1[warp_id][j][(col_m4 << 2) + q] = v;
      }}
    }}
  }}
  __syncthreads();
  const int mn0 = M * N0;
  for (int idx = tid; idx < mn0; idx += 256) {{
    const int r_m = idx / N0;
    const int r_j = idx - r_m * N0;
    float sum = sm_r0[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += sm_r0[w][r_j][r_m];
    atomicAdd(C0 + r_m * ldc0 + r_j, alpha0 * sum);
  }}
  const int mn1 = M * N1;
  for (int idx = tid; idx < mn1; idx += 256) {{
    const int r_m = idx / N1;
    const int r_j = idx - r_m * N1;
    float sum = sm_r1[0][r_j][r_m];
#pragma unroll
    for (int w = 1; w < 8; ++w) sum += sm_r1[w][r_j][r_m];
    atomicAdd(C1 + r_m * ldc1 + r_j, alpha1 * sum);
  }}
}}
""",
        )

    if (
        uses_dynk_gemm_tn_64
        or uses_dynk_gemm_tn_64_sum2
        or uses_dynk_gemm_tn_narrow
        or uses_dynk_gemm_tn_narrow_b2
        or uses_dynk_gemm_tn_narrow_sum2
        or uses_dynk_gemm_tn_wmma
        or uses_dynk_gemm_tn_wmma_sum2
    ):
        bf16_dynk_helpers = (
            f"""
template <>
__device__ __forceinline__ __nv_bfloat16 {prefix}dynk_zero<__nv_bfloat16>() {{
  return __float2bfloat16(0.0f);
}}
template <>
__device__ __forceinline__ __nv_bfloat16 {prefix}dynk_from_f32<__nv_bfloat16>(float v) {{
  return __float2bfloat16(v);
}}
template <>
__device__ __forceinline__ float {prefix}dynk_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {{
  return __bfloat162float(v);
}}
__device__ __forceinline__ void {prefix}dynk_load4(const __nv_bfloat16* __restrict__ p, float out[4]) {{
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
  const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
  const float2 f0 = __bfloat1622float2(h0);
  const float2 f1 = __bfloat1622float2(h1);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}}
"""
            if use_bf16_gemm
            else ""
        )
        kernel_defs.insert(
            0,
            f"""
template <typename T>
__device__ __forceinline__ T {prefix}dynk_zero() {{
  return static_cast<T>(0.0f);
}}
template <>
__device__ __forceinline__ __half {prefix}dynk_zero<__half>() {{
  return __float2half(0.0f);
}}
template <typename T>
__device__ __forceinline__ T {prefix}dynk_from_f32(float v) {{
  return static_cast<T>(v);
}}
template <>
__device__ __forceinline__ __half {prefix}dynk_from_f32<__half>(float v) {{
  return __float2half_rn(v);
}}
template <typename T>
__device__ __forceinline__ float {prefix}dynk_to_f32(T v) {{
  return static_cast<float>(v);
}}
template <>
__device__ __forceinline__ float {prefix}dynk_to_f32<__half>(__half v) {{
  return __half2float(v);
}}
__device__ __forceinline__ void {prefix}dynk_load4(const float* __restrict__ p, float out[4]) {{
  const float4 v = __ldg(reinterpret_cast<const float4*>(p));
  out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}}
__device__ __forceinline__ void {prefix}dynk_load4(const __half* __restrict__ p, float out[4]) {{
  const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
  const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}}
{bf16_dynk_helpers}""",
        )

    n_sid_ac = sym_ids.get(row_sym) if isinstance(row_sym, str) else None
    e_sid_ac = sym_ids.get(edge_sym) if isinstance(edge_sym, str) else None
    if (
        uses_auto_csr
        and auto_csr_dst_idx_slot is not None
        and n_sid_ac is not None
        and e_sid_ac is not None
    ):
        kernel_defs.insert(
            0,
            f"""
__global__ void __launch_bounds__(256) {prefix}auto_csr_zero_init(
    int32_t* __restrict__ row_ptr, int32_t n_nodes, int64_t n_edges,
    int32_t* __restrict__ d_valid) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx == 0) {{
    *d_valid = (n_nodes > 0 && n_nodes <= 1048576 && n_edges >= 0 && n_edges <= 2147483647LL) ? 1 : 0;
  }}
  if (idx <= n_nodes) row_ptr[idx] = 0;
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_mark(
    const int64_t* __restrict__ dst_idx, int64_t n_edges, int32_t n_nodes,
    int32_t* __restrict__ row_ptr, int32_t* __restrict__ d_valid) {{
  const int64_t e = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x;
  if (e >= n_edges) return;
  const int64_t d = __ldg(dst_idx + e);
  if (d < 0LL || d >= static_cast<int64_t>(n_nodes)) {{
    *d_valid = 0;
    return;
  }}
  if (e > 0LL && d < __ldg(dst_idx + e - 1LL)) {{
    *d_valid = 0;
    return;
  }}
  if (e + 1LL == n_edges || d != __ldg(dst_idx + e + 1LL)) {{
    row_ptr[static_cast<int32_t>(d) + 1] = static_cast<int32_t>(e + 1LL);
  }}
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_scan_blk(
    int32_t* __restrict__ arr, int32_t m_len, int32_t* __restrict__ blk_max,
    const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0) return;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int base = static_cast<int>(blockIdx.x) * 1024 + t * 4;
  int32_t v0 = (base + 0 < m_len) ? arr[base + 0] : 0;
  int32_t v1 = (base + 1 < m_len) ? arr[base + 1] : 0;
  int32_t v2 = (base + 2 < m_len) ? arr[base + 2] : 0;
  int32_t v3 = (base + 3 < m_len) ? arr[base + 3] : 0;
  v1 = (v1 > v0) ? v1 : v0;
  v2 = (v2 > v1) ? v2 : v1;
  v3 = (v3 > v2) ? v3 : v2;
  int32_t w = v3;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {{
    int32_t u = __shfl_up_sync(0xffffffffu, w, d);
    if (lane >= d && u > w) w = u;
  }}
  __shared__ int32_t sm_w[8];
  if (lane == 31) sm_w[warp] = w;
  __syncthreads();
  if (warp == 0) {{
    int32_t bw = (lane < 8) ? sm_w[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {{
      int32_t u = __shfl_up_sync(0xffffffffu, bw, d);
      if (lane >= d && u > bw) bw = u;
    }}
    if (lane < 8) sm_w[lane] = bw;
  }}
  __syncthreads();
  int32_t pfx = (warp > 0) ? sm_w[warp - 1] : 0;
  int32_t prev_l = __shfl_up_sync(0xffffffffu, w, 1);
  if (lane > 0 && prev_l > pfx) pfx = prev_l;
  if (base + 0 < m_len) arr[base + 0] = (v0 > pfx) ? v0 : pfx;
  if (base + 1 < m_len) arr[base + 1] = (v1 > pfx) ? v1 : pfx;
  if (base + 2 < m_len) arr[base + 2] = (v2 > pfx) ? v2 : pfx;
  if (base + 3 < m_len) arr[base + 3] = (v3 > pfx) ? v3 : pfx;
  if (t == 255 && blk_max != nullptr) blk_max[blockIdx.x] = sm_w[7];
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_apply_pfx(
    int32_t* __restrict__ arr, int32_t m_len, const int32_t* __restrict__ blk_max,
    const int32_t* __restrict__ d_valid) {{
  if (*d_valid == 0 || blockIdx.x == 0) return;
  const int32_t pfx = blk_max[blockIdx.x - 1];
  const int base = static_cast<int>(blockIdx.x) * 1024 + threadIdx.x * 4;
#pragma unroll
  for (int k = 0; k < 4; ++k) {{
    if (base + k < m_len && arr[base + k] < pfx) arr[base + k] = pfx;
  }}
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_zero_if_invalid_f32(
    float* __restrict__ dst, int64_t n, const int32_t* __restrict__ d_valid) {{
  if (*d_valid != 0) return;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < n; idx += stride) {{
    dst[idx] = 0.0f;
  }}
}}

__global__ void __launch_bounds__(256) {prefix}auto_csr_zero_if_invalid_f64(
    double* __restrict__ dst, int64_t n, const int32_t* __restrict__ d_valid) {{
  if (*d_valid != 0) return;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * 256LL;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256LL + threadIdx.x; idx < n; idx += stride) {{
    dst[idx] = 0.0;
  }}
}}
""",
        )
        auto_csr_scratch_code = f"""  if (next_extents[{n_sid_ac}] > 0) {{
    const size_t n_ac = static_cast<size_t>(next_extents[{n_sid_ac}]);
    if (n_ac > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t) - 1ULL) return -5;
    const size_t rp_bytes = ((n_ac + 1ULL) * sizeof(int32_t) + 255ULL) & ~255ULL;
    if (n_ac > std::numeric_limits<size_t>::max() - 1024ULL) return -5;
    const size_t nb_ac = (n_ac + 1024ULL) / 1024ULL;
    if (nb_ac > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(int32_t)) return -5;
    const size_t bm_bytes = (nb_ac * sizeof(int32_t) + 255ULL) & ~255ULL;
    if (peak > std::numeric_limits<size_t>::max() - {ALIGNMENT - 1}ULL) return -5;
    peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;
    next_auto_csr_offset = peak;
    if (256ULL > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += 256ULL;
    if (rp_bytes > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += rp_bytes;
    next_auto_csr_blk_offset = peak;
    if (bm_bytes > std::numeric_limits<size_t>::max() - peak) return -5;
    peak += bm_bytes;
  }} else {{
    next_auto_csr_offset = 0ULL;
    next_auto_csr_blk_offset = 0ULL;
  }}"""
        auto_csr_eval_code = f"""  if (ctx->csr.d_row_ptr == nullptr && ctx->sym_extents[{n_sid_ac}] > 0) {{
    const int32_t n_ac = static_cast<int32_t>(ctx->sym_extents[{n_sid_ac}]);
    const int64_t e_ac = ctx->sym_extents[{e_sid_ac}];
    int32_t* d_valid_ac = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
    int32_t* d_rptr_ac = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
    int32_t* d_bmax_ac = reinterpret_cast<int32_t*>(ctx->dynamic_arena + ctx->auto_csr_blk_offset);
    const int64_t* d_dst_ac = reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{auto_csr_dst_idx_slot}]);
    {prefix}auto_csr_zero_init<<<static_cast<int>((static_cast<int64_t>(n_ac) + 256LL) / 256LL), 256, 0, stream>>>(d_rptr_ac, n_ac, e_ac, d_valid_ac);
    if (e_ac > 0) {{
      {prefix}auto_csr_mark<<<static_cast<int>((e_ac + 255LL) / 256LL), 256, 0, stream>>>(d_dst_ac, e_ac, n_ac, d_rptr_ac, d_valid_ac);
    }}
    const int32_t m_ac = n_ac + 1;
    const int n_blk_ac = static_cast<int>((m_ac + 1023) / 1024);
    {prefix}auto_csr_scan_blk<<<n_blk_ac, 256, 0, stream>>>(d_rptr_ac, m_ac, (n_blk_ac > 1 ? d_bmax_ac : nullptr), d_valid_ac);
    if (n_blk_ac > 1) {{
      {prefix}auto_csr_scan_blk<<<1, 256, 0, stream>>>(d_bmax_ac, n_blk_ac, nullptr, d_valid_ac);
      {prefix}auto_csr_apply_pfx<<<n_blk_ac, 256, 0, stream>>>(d_rptr_ac, m_ac, d_bmax_ac, d_valid_ac);
    }}
  }}"""
    else:
        auto_csr_scratch_code = (
            "  next_auto_csr_offset = 0ULL;\n  next_auto_csr_blk_offset = 0ULL;"
        )
        auto_csr_eval_code = ""

    return auto_csr_scratch_code, auto_csr_eval_code
