"""Dynamic-K GEMM, low-precision broadcast-A GEMM, and auto-CSR CUDA kernel templates.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` to
isolate the inline CUDA C++ device kernel templates (WMMA/SIMT dynamic-K TN
GEMMs, dual-output b2 variants, narrow-K reductions, lowp broadcast-A tiled
GEMMs, and GPU auto-CSR row-pointer builders) from host orchestration logic.
"""

from __future__ import annotations

import typing

from ..cuda_plan import ALIGNMENT
from ._dynk_common import (
    emit_cp_async_2stage_loop,
    emit_cp_async_b2_tile_loop,
    emit_cp_async_single_tile_loop,
    emit_dynk_cp_async_helper,
    emit_dynk_type_helpers,
    emit_narrow_final_epilogue,
    emit_narrow_scalar_body,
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
from .dynk_dual_sum import (
    emit_dynk_gemm_tn_64x64_sum2,
    emit_dynk_gemm_tn_narrow_sum2,
    emit_dynk_gemm_tn_wmma_sum2,
)
from .low_ir_csr_emitters import emit_auto_csr_scan_blk_via_low_ir
from .low_ir_emitters import (
    emit_auto_csr_apply_pfx_via_low_ir,
    emit_auto_csr_mark_via_low_ir,
    emit_auto_csr_zero_if_invalid_via_low_ir,
    emit_auto_csr_zero_init_via_low_ir,
)
from .run_grouped_mma import emit_run_grouped_simt_fp32_helpers


def _emit_bcast_load_b4(
    lowp_2_to_f2: str,
    lowp_ty2: str,
    *,
    sm_row: str,
    indent: str,
) -> str:
    """Emit coalesced 4-element B tile load into ``b_sm[sm_row][c4*4..+3]``."""
    i = indent
    return f"""{i}if constexpr (B_LOWP) {{
{i}  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(B_in) + b_idx4);
{i}  const float2 lo = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw.x));
{i}  const float2 hi = {lowp_2_to_f2}(*reinterpret_cast<const {lowp_ty2}*>(&raw.y));
{i}  b_sm[{sm_row}][c4 * 4 + 0] = lo.x;
{i}  b_sm[{sm_row}][c4 * 4 + 1] = lo.y;
{i}  b_sm[{sm_row}][c4 * 4 + 2] = hi.x;
{i}  b_sm[{sm_row}][c4 * 4 + 3] = hi.y;
{i}}} else {{
{i}  const float4 bv = __ldg(reinterpret_cast<const float4*>(B_in) + b_idx4);
{i}  b_sm[{sm_row}][c4 * 4 + 0] = bv.x;
{i}  b_sm[{sm_row}][c4 * 4 + 1] = bv.y;
{i}  b_sm[{sm_row}][c4 * 4 + 2] = bv.z;
{i}  b_sm[{sm_row}][c4 * 4 + 3] = bv.w;
{i}}}"""


def _emit_bcast_fma_tile(k_var: str, k_bound: str, *, indent: str) -> str:
    """Emit the 4x4 register-tiled FMA inner loop over ``a_sm`` and ``b_sm``."""
    i = indent
    return f"""#pragma unroll
{i}for (int {k_var} = 0; {k_var} < {k_bound}; ++{k_var}) {{
{i}  float ra[4], rb[4];
#pragma unroll
{i}  for (int i = 0; i < 4; ++i) ra[i] = a_sm[ty * 4 + i][{k_var}];
#pragma unroll
{i}  for (int j = 0; j < 4; ++j) rb[j] = b_sm[{k_var}][tx * 4 + j];
#pragma unroll
{i}  for (int i = 0; i < 4; ++i) {{
#pragma unroll
{i}    for (int j = 0; j < 4; ++j) {{
{i}      acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
{i}    }}
{i}  }}
{i}}}"""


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
    low_ir_kernels: set[str] | None = None,
) -> tuple[str, str]:
    """Prepend required dynamic-K / lowp-broadcast / auto-CSR templates into ``kernel_defs``.

    Returns ``(auto_csr_scratch_code, auto_csr_eval_code)`` for host prepare/eval assembly.
    """
    if uses_lowp_bcast_a_tiled_gemm:
        load_b_small = _emit_bcast_load_b4(
            lowp_2_to_f2, lowp_ty2, sm_row="kk", indent="      "
        )
        load_b_stream = _emit_bcast_load_b4(
            lowp_2_to_f2, lowp_ty2, sm_row="kr", indent="            "
        )
        fma_small = _emit_bcast_fma_tile("kk", "K_DIM", indent="      ")
        fma_stream = _emit_bcast_fma_tile("kr", "kBK", indent="        ")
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
      return {lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(A_in) + idx));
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

  const int n_dim4 = N_DIM >> 2;
  const int n0_4 = n0 >> 2;
  if constexpr (K_DIM <= 32) {{
    __shared__ float b_sm[K_DIM][65];
    __shared__ float a_sm[32][K_DIM + 1];
    // Coalesced 128-bit load of B[b, 0..K_DIM-1, n0..n0+63] ONCE into SMEM.
    for (int g = tid; g < K_DIM * 16; g += 128) {{
      const int kk = g >> 4;
      const int c4 = g & 15;
      const int64_t b_idx4 = (b * K_DIM + kk) * n_dim4 + n0_4 + c4;
{load_b_small}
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
{fma_small}
      store_tile(m0, acc);
      __syncthreads();
    }}
  }} else {{
    constexpr int kBK = 16;
    __shared__ float b_sm[kBK][65];
    __shared__ float a_sm[32][kBK + 1];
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
{load_b_stream}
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
{fma_stream}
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
  auto store_c2 = [&](int m_row, float acc0, float acc1) {{
    float v0 = alpha * acc0;
    float v1 = alpha * acc1;
    const int64_t c_idx2 = (b * M_DIM + m_row) * kCols2 + col2;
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
  }};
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
      store_c2(m, acc0, acc1);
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
      store_c2(m, acc0, acc1);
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
        store_c2(m0 + mi, acc0[mi], acc1[mi]);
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
        async_a = emit_cp_async_single_tile_loop(
            prefix,
            smem="sA_s",
            ptr="Ab",
            groups="kAgroups8",
            cols="kAcols8",
            vec_shift=3,
            stride="kSA",
            offset0="m0",
            dim_expr="M",
            kk_expr="kk_s",
        )
        async_b = emit_cp_async_single_tile_loop(
            prefix,
            smem="sB_s",
            ptr="Bb",
            groups="kBgroups8",
            cols="kBcols8",
            vec_shift=3,
            stride="kSB",
            offset0="n0",
            dim_expr="N",
            kk_expr="kk_s",
        )
        load_a = emit_wmma_load_tile_body(
            prefix,
            smem="sA",
            ptr="Ab",
            groups8="kAgroups8",
            cols8="kAcols8",
            stride="kSA",
            offset0="m0",
            dim_expr="M",
            kk_expr="kk",
            v8_expr="a_vec8",
            v4_expr="a_vec4",
            same_ty_cond="sizeof(TA) == sizeof(T_WMMA)",
            indent="      ",
        )
        load_b = emit_wmma_load_tile_body(
            prefix,
            smem="sB",
            ptr="Bb",
            groups8="kBgroups8",
            cols8="kBcols8",
            stride="kSB",
            offset0="n0",
            dim_expr="N",
            kk_expr="kk",
            v8_expr="b_vec8",
            v4_expr="b_vec4",
            same_ty_cond="sizeof(TB) == sizeof(T_WMMA)",
            indent="      ",
        )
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
{emit_wmma_setup(t_wmma="T_WMMA", bm_expr="BM", bn_expr="BN")}
{emit_split_k_bounds(batched=True)}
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
{emit_wmma_fragments(prefix, "T_WMMA")}
  constexpr int kAgroups8 = kBK * (BM >> 3);
  constexpr int kBgroups8 = kBK * (BN >> 3);
  constexpr int kAcols8 = BM >> 3;
  constexpr int kBcols8 = BN >> 3;
{emit_wmma_compute_stage("T_WMMA")}
  bool ran_async = false;
  if constexpr (sizeof(TA) == sizeof(T_WMMA) && sizeof(TB) == sizeof(T_WMMA)) {{
    if (a_vec8 && b_vec8) {{
      // 2-stage cp.async.cg double-buffered pipeline: bypasses register file for
      // A/B loads, cuts per-tile barriers in half (1 __syncthreads per kBK), and
      // overlaps next-tile HBM fetches with current-tile Tensor Core MMA.
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        T_WMMA* sA_s = sm_base + stage * kStageElems;
        T_WMMA* sB_s = sA_s + kBK * kSA;
{async_a}
{async_b}
        asm volatile("cp.async.commit_group;\\n");
      }};
{emit_cp_async_2stage_loop(elem_ty="T_WMMA", compute_call="compute_stage(sA_c, sB_c)")}
      ran_async = true;
    }}
  }}
  if (!ran_async) {{
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{load_a}
{load_b}
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
  }}
{emit_wmma_epilogue(bn_expr="BN", m_expr="M", n_expr="N", c0_expr="Cb")}
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_64:
        async_a = emit_cp_async_single_tile_loop(
            prefix,
            smem="sA_s",
            ptr="Ab",
            groups="kAGrps",
            cols="BM >> 2",
            vec_shift=2,
            stride="kSA",
            offset0="m0",
            dim_expr="M",
            kk_expr="kk_s",
        )
        async_b = emit_cp_async_single_tile_loop(
            prefix,
            smem="sB_s",
            ptr="Bb",
            groups="kBGrps",
            cols="16",
            vec_shift=2,
            stride="kSB",
            offset0="n0",
            dim_expr="N",
            kk_expr="kk_s",
            pow2_cols_shift=4,
        )
        load_a = emit_simt64_load_tile_body(
            prefix,
            smem="sA",
            ptr="Ab",
            groups="kAGrps",
            cols4="BM >> 2",
            stride="kSA",
            offset0="m0",
            dim_expr="M",
            kk_expr="kk",
            v4_expr="a_vec4",
            indent="      ",
        )
        load_b = emit_simt64_load_tile_body(
            prefix,
            smem="sB",
            ptr="Bb",
            groups="kBGrps",
            cols4="16",
            stride="kSB",
            offset0="n0",
            dim_expr="N",
            kk_expr="kk",
            v4_expr="b_vec4",
            pow2_cols_shift=4,
            unroll_outer=True,
            indent="      ",
        )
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
{emit_simt64_setup(bm_expr="BM")}
{emit_split_k_bounds(batched=True)}
  const TA* __restrict__ Ab = A + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(M);
  const TB* __restrict__ Bb = B + static_cast<int64_t>(b_idx) * K * static_cast<int64_t>(N);
  float* __restrict__ Cb = C + static_cast<int64_t>(b_idx) * static_cast<int64_t>(M) * static_cast<int64_t>(ldc);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int n0 = static_cast<int>(blockIdx.x) * 64;
{emit_simt64_thread_coords(bm_expr="BM")}
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(Ab) & (sizeof(TA) * 4u - 1u)) == 0u);
  const bool b_vec4 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Bb) & (sizeof(TB) * 4u - 1u)) == 0u);
  constexpr int kAGrps = kBK * (BM >> 2);
  constexpr int kBGrps = kBK * 16;
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
{emit_simt64_compute_tile()}
  bool ran_async = false;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  if constexpr (sizeof(TA) == 4 && sizeof(TB) == 4) {{
    if (a_vec4 && b_vec4) {{
      // 2-stage cp.async.cg double-buffered pipeline for FP32 dynamic-K GEMM:
      // overlaps global A/B fetches with 4x4 register-blocked FMA and halves barriers.
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        float* sA_s = sm_base + stage * kStageElems;
        float* sB_s = sA_s + kBK * kSA;
{async_a}
{async_b}
        asm volatile("cp.async.commit_group;\\n");
      }};
{emit_cp_async_2stage_loop(elem_ty="float", compute_call="compute_tile(sA_c, sB_c)", post_sync="if constexpr (kKSplit > 1) __syncthreads();")}
      ran_async = true;
    }}
  }}
#endif
  if (!ran_async) {{
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{load_a}
{load_b}
      __syncthreads();
      compute_tile(sA, sB);
      __syncthreads();
    }}
  }}
{emit_simt64_epilogue(bm_expr="BM", m_expr="M", n_expr="N", c0_expr="Cb")}
}}
""",
        )

    if uses_dynk_gemm_tn_wmma_b2:
        async_a = emit_cp_async_single_tile_loop(
            prefix,
            smem="sA_s",
            ptr="A",
            groups="kAgroups8",
            cols="kAcols8",
            vec_shift=3,
            stride="kSA",
            offset0="",
            dim_expr="M",
            kk_expr="kk_s",
        )
        async_b = emit_cp_async_b2_tile_loop(
            prefix,
            smem="sB_s",
            b0_ptr="B0",
            b1_ptr="B1",
            n0_expr="N0",
            n1_expr="N1",
            n_tot_expr="N",
            groups="kBgroups8",
            cols="kBcols8",
            vec_shift=3,
            stride="kSB",
            kk_expr="kk_s",
        )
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
{emit_wmma_setup(t_wmma="T_WMMA", bm_expr="BM", bn_expr="BN")}
{emit_split_k_bounds()}
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const bool a_vec8 = ((M & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  const bool b0_vec8 = ((N0 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec8 = ((N1 & 7) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
{emit_wmma_fragments(prefix, "T_WMMA")}
  constexpr int kAgroups8 = kBK * (BM >> 3);
  constexpr int kBgroups8 = kBK * (BN >> 3);
  constexpr int kAcols8 = BM >> 3;
  constexpr int kBcols8 = BN >> 3;
{emit_wmma_compute_stage("T_WMMA")}
  bool ran_async = false;
  if constexpr (sizeof(TA) == sizeof(T_WMMA) && sizeof(TB) == sizeof(T_WMMA)) {{
    if (a_vec8 && b0_vec8 && b1_vec8) {{
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        T_WMMA* sA_s = sm_base + stage * kStageElems;
        T_WMMA* sB_s = sA_s + kBK * kSA;
{async_a}
{async_b}
        asm volatile("cp.async.commit_group;\\n");
      }};
{emit_cp_async_2stage_loop(elem_ty="T_WMMA", compute_call="compute_stage(sA_c, sB_c)")}
      ran_async = true;
    }}
  }}
  if (!ran_async) {{
    T_WMMA* sA = sm_base;
    T_WMMA* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
      for (int g = tid; g < kAgroups8; g += 256) {{
        const int r = g / kAcols8;
        const int c8 = (g - r * kAcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          if constexpr (sizeof(TA) == sizeof(T_WMMA)) {{
            sA[r * kSA + c8 + q] = (kc < k_end && c8 + q < M) ? reinterpret_cast<const T_WMMA*>(A)[kc * static_cast<int64_t>(M) + c8 + q] : zval;
          }} else {{
            sA[r * kSA + c8 + q] = (kc < k_end && c8 + q < M) ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(A + kc * static_cast<int64_t>(M) + c8 + q))) : zval;
          }}
        }}
      }}
      for (int g = tid; g < kBgroups8; g += 256) {{
        const int r = g / kBcols8;
        const int c8 = (g - r * kBcols8) << 3;
        const int64_t kc = kk + r;
#pragma unroll
        for (int q = 0; q < 8; ++q) {{
          const int cc = c8 + q;
          if constexpr (sizeof(TB) == sizeof(T_WMMA)) {{
            sB[r * kSB + cc] = (kc < k_end && cc < N)
                ? (cc < N0 ? reinterpret_cast<const T_WMMA*>(B0)[kc * static_cast<int64_t>(N0) + cc]
                           : reinterpret_cast<const T_WMMA*>(B1)[kc * static_cast<int64_t>(N1) + (cc - N0)])
                : zval;
          }} else {{
            sB[r * kSB + cc] = (kc < k_end && cc < N)
                ? {prefix}dynk_from_f32<T_WMMA>({prefix}dynk_to_f32(__ldg(cc < N0 ? (B0 + kc * static_cast<int64_t>(N0) + cc) : (B1 + kc * static_cast<int64_t>(N1) + (cc - N0)))))
                : zval;
          }}
        }}
      }}
      __syncthreads();
      compute_stage(sA, sB);
      __syncthreads();
    }}
  }}
{emit_wmma_epilogue(bn_expr="BN", m_expr="M", n_expr="N", m0_expr=None, n0_expr=None, is_b2=True, alpha0_expr="alpha0", alpha1_expr="alpha1", c0_expr="C0", ldc0_expr="ldc0", wd0_expr="write_direct0", c1_expr="C1", ldc1_expr="ldc1", wd1_expr="write_direct1")}
#endif
}}
""",
        )

    if uses_dynk_gemm_tn_64_b2:
        async_a = emit_cp_async_single_tile_loop(
            prefix,
            smem="sA_s",
            ptr="A",
            groups="kAGrps",
            cols="BM >> 2",
            vec_shift=2,
            stride="kSA",
            offset0="",
            dim_expr="M",
            kk_expr="kk_s",
        )
        async_b = emit_cp_async_b2_tile_loop(
            prefix,
            smem="sB_s",
            b0_ptr="B0",
            b1_ptr="B1",
            n0_expr="N0",
            n1_expr="N1",
            n_tot_expr="N",
            groups="kBGrps",
            cols="16",
            vec_shift=2,
            stride="kSB",
            kk_expr="kk_s",
            col0_expr="col0",
            pow2_cols_shift=4,
        )
        load_a = emit_simt64_load_tile_body(
            prefix,
            smem="sA",
            ptr="A",
            groups="kAGrps",
            cols4="BM >> 2",
            stride="kSA",
            offset0="",
            dim_expr="M",
            kk_expr="kk",
            v4_expr=None,
            indent="      ",
        )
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
{emit_simt64_setup(bm_expr="BM")}
{emit_split_k_bounds()}
{emit_simt64_thread_coords(bm_expr="BM")}
  const bool a_vec4 = ((M & 3) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
  const bool b0_vec4 = ((N0 & 3) == 0) && ((reinterpret_cast<uintptr_t>(B0) & 15u) == 0u);
  const bool b1_vec4 = ((N1 & 3) == 0) && ((reinterpret_cast<uintptr_t>(B1) & 15u) == 0u);
  constexpr int kAGrps = kBK * (BM >> 2);
  constexpr int kBGrps = kBK * 16;
  float acc[4][4] = {{{{0.0f}}}};
  const int k_lo = grp * kKPerGrp;
{emit_simt64_compute_tile()}
  bool ran_async = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (sizeof(TA) == sizeof(float) && sizeof(TB) == sizeof(float)) {{
    if (a_vec4 && b0_vec4 && b1_vec4) {{
      auto issue_async_stage = [&](int stage, int64_t kk_s) {{
        float* sA_s = sm_base + stage * kStageElems;
        float* sB_s = sA_s + kBK * kSA;
{async_a}
{async_b}
        asm volatile("cp.async.commit_group;\\n");
      }};
{emit_cp_async_2stage_loop(elem_ty="float", compute_call="compute_tile(sA_c, sB_c)", post_sync="if constexpr (kKSplit > 1) __syncthreads();")}
      ran_async = true;
    }}
  }}
#endif
  if (!ran_async) {{
    float* sA = sm_base;
    float* sB = sA + kBK * kSA;
    for (int64_t kk = k_start; kk < k_end; kk += static_cast<int64_t>(kBK)) {{
{load_a}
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
{emit_simt64_epilogue(bm_expr="BM", m_expr="M", n_expr="N", m0_expr=None, n0_expr="col0", is_b2=True, alpha0_expr="alpha0", alpha1_expr="alpha1", c0_expr="C0", ldc0_expr="ldc0", wd0_expr="write_direct0", c1_expr="C1", ldc1_expr="ldc1", wd1_expr="write_direct1")}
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
        kernel_defs.insert(0, emit_dynk_cp_async_helper(prefix))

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
{emit_split_k_bounds(block_idx_expr="blockIdx.x", batched=True)}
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
{emit_narrow_vec4_setup(b_ptr="Bb", b_ty_expr="sizeof(TB)", indent="    ")}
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
{emit_narrow_vec4_scalar_b_loop(prefix, a_ptr="Ab", b_ptr="Bb", indent="      ")}
    }}
{emit_narrow_vec4_reduce()}
  }} else {{
{emit_narrow_scalar_body(prefix, a_ptr="Ab", b_ptr="Bb")}
  }}
  __syncthreads();
{emit_narrow_final_epilogue(c_expr="Cb")}
}}
""",
        )

    if uses_dynk_gemm_tn_narrow_b2:
        b2_shfl_blocks: list[str] = []
        b2_direct_blocks: list[str] = []
        b2_red_blocks: list[str] = []
        b2_epi_blocks: list[str] = []
        for idx_b, (n_e, max_n, n4_e, b_ptr, c_ptr, ldc_e, alpha_e) in enumerate(
            (
                ("N0", "kMaxN0", "n0_4", "B0", "C0", "ldc0", "alpha0"),
                ("N1", "kMaxN1", "n1_4", "B1", "C1", "ldc1", "alpha1"),
            )
        ):
            u = "u" if idx_b == 0 else "w"
            b2_shfl_blocks.append(
                f"""#pragma unroll
      for (int g = 0; g < ({max_n} >> 2); ++g) {{
        if (g < {n4_e}) {{
          const float {u}00 = __shfl_sync(0xffffffffu, b{idx_b}_0[0], src_base + g);
          const float {u}01 = __shfl_sync(0xffffffffu, b{idx_b}_0[1], src_base + g);
          const float {u}02 = __shfl_sync(0xffffffffu, b{idx_b}_0[2], src_base + g);
          const float {u}03 = __shfl_sync(0xffffffffu, b{idx_b}_0[3], src_base + g);
          const float {u}10 = __shfl_sync(0xffffffffu, b{idx_b}_1[0], src_base + g);
          const float {u}11 = __shfl_sync(0xffffffffu, b{idx_b}_1[1], src_base + g);
          const float {u}12 = __shfl_sync(0xffffffffu, b{idx_b}_1[2], src_base + g);
          const float {u}13 = __shfl_sync(0xffffffffu, b{idx_b}_1[3], src_base + g);
#pragma unroll
          for (int q = 0; q < 4; ++q) {{
            acc{idx_b}[q][g * 4 + 0] = fmaf(a0[q], {u}00, fmaf(a1[q], {u}10, acc{idx_b}[q][g * 4 + 0]));
            acc{idx_b}[q][g * 4 + 1] = fmaf(a0[q], {u}01, fmaf(a1[q], {u}11, acc{idx_b}[q][g * 4 + 1]));
            acc{idx_b}[q][g * 4 + 2] = fmaf(a0[q], {u}02, fmaf(a1[q], {u}12, acc{idx_b}[q][g * 4 + 2]));
            acc{idx_b}[q][g * 4 + 3] = fmaf(a0[q], {u}03, fmaf(a1[q], {u}13, acc{idx_b}[q][g * 4 + 3]));
          }}
        }}
      }}"""
            )
            b2_direct_blocks.append(
                f"""#pragma unroll
        for (int g = 0; g < ({max_n} >> 2); ++g) {{
          if (g < {n4_e}) {{
            float bv[4];
            {prefix}dynk_load4({b_ptr} + k * static_cast<int64_t>({n_e}) + (g << 2), bv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {{
              acc{idx_b}[q][g * 4 + 0] = fmaf(av[q], bv[0], acc{idx_b}[q][g * 4 + 0]);
              acc{idx_b}[q][g * 4 + 1] = fmaf(av[q], bv[1], acc{idx_b}[q][g * 4 + 1]);
              acc{idx_b}[q][g * 4 + 2] = fmaf(av[q], bv[2], acc{idx_b}[q][g * 4 + 2]);
              acc{idx_b}[q][g * 4 + 3] = fmaf(av[q], bv[3], acc{idx_b}[q][g * 4 + 3]);
            }}
          }}
        }}"""
            )
            b2_red_blocks.append(
                emit_narrow_vec4_reduce(
                    acc_name=f"acc{idx_b}",
                    sm_name=f"sm_r{idx_b}",
                    max_n_expr=max_n,
                    n_expr=n_e,
                    indent="  ",
                )
            )
            b2_epi_blocks.append(
                emit_narrow_final_epilogue(
                    c_expr=c_ptr,
                    sm_name=f"sm_r{idx_b}",
                    n_expr=n_e,
                    ldc_expr=ldc_e,
                    alpha_expr=alpha_e,
                    transpose_out=False,
                    write_direct=False,
                )
            )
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
{emit_split_k_bounds(block_idx_expr="blockIdx.x")}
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
{chr(10).join(b2_shfl_blocks)}
    }}
  }} else {{
    for (int64_t kb = k_start + warp_k0; kb < k_end; kb += blk_k_stride) {{
      const int64_t k = kb + sub_r;
      if (k < k_end && col_m4 < m4) {{
        float av[4];
        {prefix}dynk_load4(A + k * static_cast<int64_t>(M) + (col_m4 << 2), av);
{chr(10).join(b2_direct_blocks)}
      }}
    }}
  }}
{chr(10).join(b2_red_blocks)}
  __syncthreads();
{chr(10).join(b2_epi_blocks)}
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
        kernel_defs.insert(
            0, emit_dynk_type_helpers(prefix, use_bf16_gemm=use_bf16_gemm)
        )

    n_sid_ac = sym_ids.get(row_sym) if isinstance(row_sym, str) else None
    e_sid_ac = sym_ids.get(edge_sym) if isinstance(edge_sym, str) else None
    if (
        uses_auto_csr
        and auto_csr_dst_idx_slot is not None
        and n_sid_ac is not None
        and e_sid_ac is not None
    ):
        # Emit auto-CSR utility kernels through verified, optimized low_ir AST.
        zero_init_src, zero_init_name = emit_auto_csr_zero_init_via_low_ir(prefix)
        mark_src, mark_name = emit_auto_csr_mark_via_low_ir(prefix)
        apply_pfx_src, apply_pfx_name = emit_auto_csr_apply_pfx_via_low_ir(prefix)
        zero_inv_f32_src, zero_inv_f32_name = emit_auto_csr_zero_if_invalid_via_low_ir(
            prefix, "float32"
        )
        zero_inv_f64_src, zero_inv_f64_name = emit_auto_csr_zero_if_invalid_via_low_ir(
            prefix, "float64"
        )
        scan_blk_src, scan_blk_name = emit_auto_csr_scan_blk_via_low_ir(prefix)
        if low_ir_kernels is not None:
            low_ir_kernels.update(
                (
                    zero_init_name,
                    mark_name,
                    scan_blk_name,
                    apply_pfx_name,
                    zero_inv_f32_name,
                    zero_inv_f64_name,
                )
            )
        kernel_defs.insert(
            0,
            f"{zero_init_src}\n{mark_src}\n{scan_blk_src}\n{apply_pfx_src}\n{zero_inv_f32_src}\n{zero_inv_f64_src}",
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
