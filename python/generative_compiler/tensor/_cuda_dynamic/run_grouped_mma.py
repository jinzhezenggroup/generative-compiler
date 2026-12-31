"""Fused Tensor-Core MMA kernels for run-grouped and small/unaligned static-weight GEMMs.

When a dynamic CUDA graph performs:
1. A run-grouped batched contraction over repeated gather indices (e.g.
   ``runs = ((0, 1, 0), (1, 3, 1), (4, 5, 2))``), launching one ``cublasGemmEx``
   per weight run under-occupies wide GPUs on small runs and serializes runs on
   the cuBLAS stream.
2. An unaligned-dimension static-weight low-precision GEMM (``K % 8 != 0`` or
   ``N % 8 != 0``), cuBLAS falls back to Turing ``sm_75`` ``align1`` kernels.
3. A small-M (e.g. node-axis) static-weight low-precision GEMM, cuBLAS selects
   1-stage ``32x32`` WMMA kernels and serializes them through ``uses_cublas=True``.

This module emits a compact templated ``mma.sync.aligned.m16n8k16`` kernel
(with tile sizes and 2-stage ``cp.async`` pipelining derived from
:class:`CudaTargetInfo`) that handles all three cases in one saturated launch
with direct FP32 or BF16/FP16 inputs and ``uses_cublas=False`` multi-stream
concurrency.
"""

from __future__ import annotations

import dataclasses

from ...common.cuda_target import CudaTargetInfo


@dataclasses.dataclass(frozen=True)
class RunGroupedMmaBudget:
    """Target-derived SMEM and tile budgets for fused run-grouped / static MMA."""

    supported: bool
    cta_smem_bytes: int
    min_ctas_per_sm: int
    max_runs: int

    @classmethod
    def from_target(cls, target: CudaTargetInfo) -> RunGroupedMmaBudget:
        """Derive SMEM and occupancy limits from ``CudaTargetInfo``."""
        sm_major = int(getattr(target, "compute_capability_major", 8))
        smem_blk = int(getattr(target, "shared_memory_per_block", 49152))
        smem_sm = int(getattr(target, "shared_memory_per_sm", 102400))
        max_blk_sm = max(1, int(getattr(target, "maximum_blocks_per_sm", 16)))
        min_ctas = min(4, max_blk_sm)
        cta_smem = min(smem_blk, smem_sm // min_ctas)
        return cls(
            supported=sm_major >= 8 and cta_smem >= 12288,
            cta_smem_bytes=cta_smem,
            min_ctas_per_sm=min_ctas,
            max_runs=16,
        )

    def _stage_bytes(self, bm: int, bn: int, trans_b: bool) -> int:
        a_bytes = bm * 40 * 2
        w_bytes = (bn * 40 * 2) if trans_b else (32 * (bn + 8) * 2)
        return a_bytes + w_bytes

    def select_config(
        self,
        *,
        k_dim: int,
        n_dim: int,
        trans_b: bool,
        a_is_lowp: bool,
        n_runs: int,
        prefer_bm64: bool = False,
        forbid_bm64: bool = False,
        allow_unaligned: bool = False,
    ) -> tuple[int, int, int, bool] | None:
        """Select ``(bm, bn, stages, aligned)`` if eligible, else ``None``.

        Returns ``(bm, bn, stages, aligned)`` with ``bm in (32, 64)``,
        ``bn in (32, 64)``, ``bk = 32``, and ``stages in (1, 2)`` derived
        strictly from ``cta_smem_bytes``.
        """
        if not self.supported or n_runs < 1 or n_runs > self.max_runs:
            return None
        if k_dim < 16 or n_dim < 16:
            return None
        aligned = (k_dim % 8) == 0 and (n_dim % 8) == 0
        if not aligned and not allow_unaligned:
            return None
        if not aligned:
            bm = 64 if (prefer_bm64 and not forbid_bm64) else 32
            bn = 64 if (bm == 64 or n_dim > 32) else 32
            if self._stage_bytes(bm, bn, trans_b) > self.cta_smem_bytes:
                bm = 32
                bn = 32 if n_dim <= 32 else 64
            if self._stage_bytes(bm, bn, trans_b) > self.cta_smem_bytes:
                return None
            return bm, bn, 1, False

        bn = 32 if n_dim <= 32 else 64
        want_bm64 = (
            not forbid_bm64
            and bn == 64
            and (prefer_bm64 or k_dim >= 128 or n_dim >= 128)
        )
        bm = 64 if want_bm64 else 32
        stage_bytes = self._stage_bytes(bm, bn, trans_b)
        if stage_bytes > self.cta_smem_bytes:
            bm = 32
            stage_bytes = self._stage_bytes(bm, bn, trans_b)
            if stage_bytes > self.cta_smem_bytes:
                return None
        stages = (
            2
            if (a_is_lowp and k_dim >= 64 and 2 * stage_bytes <= self.cta_smem_bytes)
            else 1
        )
        return bm, bn, stages, True


def emit_run_grouped_mma_helpers(
    *,
    prefix: str,
    use_bf16: bool,
    min_ctas: int = 4,
) -> str:
    """Emit the shared templated multi-group / static Tensor-Core MMA kernel."""
    el_ty = "__nv_bfloat16" if use_bf16 else "__half"
    el2_ty = "__nv_bfloat162" if use_bf16 else "__half2"
    f_to_el = "__float2bfloat16" if use_bf16 else "__float2half_rn"
    f2_to_el2 = "__floats2bfloat162_rn" if use_bf16 else "__floats2half2_rn"
    return f"""
struct {prefix}RggRuns {{
  int n_runs;
  int start_b[16];
  int run_len[16];
  int src_idx[16];
}};

__device__ __forceinline__ void {prefix}rgg_cp_async_16(void* smem_ptr, const void* gmem_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(addr), "l"(gmem_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}}

__device__ __forceinline__ void {prefix}rgg_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}

template <int kKeep>
__device__ __forceinline__ void {prefix}rgg_cp_async_wait() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(kKeep));
#endif
}}

template <int kBM, int kBN, bool kTransB, bool kALowp, bool kYLowp, int kStages, bool kAligned>
__global__ void __launch_bounds__(((kBM == 64 || kBN == 64) ? 256 : 128), {max(2, min(4, min_ctas))}) {prefix}run_grouped_mma(
    const void* __restrict__ a_raw,
    const {el_ty}* __restrict__ w_base,
    void* __restrict__ y_raw,
    int64_t M_g,
    int K,
    int N,
    float alpha,
    {prefix}RggRuns runs) {{
  constexpr int kThreads = (kBM == 64 || kBN == 64) ? 256 : 128;
  constexpr int kBK = 32;
  constexpr int kAStride = kBK + 8;
  constexpr int kWStride = kTransB ? (kBK + 8) : (kBN + 8);
  constexpr int kWRows = kTransB ? kBN : kBK;
  constexpr int kWarpNSub = (kBM == 64 && kBN == 64) ? 2 : 1;
  __shared__ {el_ty} sm_a[kStages][kBM][kAStride];
  __shared__ {el_ty} sm_w[kStages][kWRows][kWStride];

  int tile_m = static_cast<int>(blockIdx.x);
  int run_g = 0;
  if (runs.n_runs > 1) {{
    int acc_t = 0;
    for (int r = 0; r < runs.n_runs; ++r) {{
      const int rt = static_cast<int>((static_cast<int64_t>(runs.run_len[r]) * M_g + static_cast<int64_t>(kBM - 1)) / static_cast<int64_t>(kBM));
      if (tile_m < acc_t + rt) {{
        run_g = r;
        tile_m -= acc_t;
        break;
      }}
      acc_t += rt;
    }}
  }}
  const int64_t run_rows = static_cast<int64_t>(runs.run_len[run_g]) * M_g;
  const int64_t row0_base = static_cast<int64_t>(tile_m) * static_cast<int64_t>(kBM);
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(kBM), run_rows - row0_base));
  if (valid_m <= 0) return;

  const int n0 = static_cast<int>(blockIdx.y) * kBN;
  const int64_t a_run_off = static_cast<int64_t>(runs.start_b[run_g]) * M_g * static_cast<int64_t>(K);
  const int64_t y_run_off = static_cast<int64_t>(runs.start_b[run_g]) * M_g * static_cast<int64_t>(N);
  const {el_ty}* __restrict__ w_g = w_base + static_cast<int64_t>(runs.src_idx[run_g]) * static_cast<int64_t>(K) * static_cast<int64_t>(N);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int l_lane = tid & 31;
  const int mw = (kBM == 64) ? (warp_id >> 1) : ((kBN == 64) ? (warp_id >> 2) : (warp_id >> 1));
  const int nw = (kBM == 64) ? (warp_id & 1) : ((kBN == 64) ? (warp_id & 3) : (warp_id & 1));
  const int nw_col_base = nw * (16 * kWarpNSub);

  float acc[kWarpNSub][2][4];
#pragma unroll
  for (int ns = 0; ns < kWarpNSub; ++ns) {{
    acc[ns][0][0] = 0.0f; acc[ns][0][1] = 0.0f; acc[ns][0][2] = 0.0f; acc[ns][0][3] = 0.0f;
    acc[ns][1][0] = 0.0f; acc[ns][1][1] = 0.0f; acc[ns][1][2] = 0.0f; acc[ns][1][3] = 0.0f;
  }}

  auto load_stage = [&](int st, int k0) {{
    if constexpr (kAligned) {{
      if constexpr (kALowp) {{
        const {el_ty}* __restrict__ a_g = reinterpret_cast<const {el_ty}*>(a_raw) + a_run_off;
        constexpr int kAChunks = kBM * 4;
        for (int idx = tid; idx < kAChunks; idx += kThreads) {{
          const int r = idx >> 2;
          const int c8 = (idx & 3) << 3;
          if (r < valid_m && (k0 + c8) < K) {{
            if constexpr (kStages == 2) {{
              {prefix}rgg_cp_async_16(&sm_a[st][r][c8], a_g + (row0_base + r) * static_cast<int64_t>(K) + k0 + c8);
            }} else {{
              *reinterpret_cast<uint4*>(&sm_a[st][r][c8]) =
                  __ldg(reinterpret_cast<const uint4*>(a_g + (row0_base + r) * static_cast<int64_t>(K) + k0 + c8));
            }}
          }} else {{
            *reinterpret_cast<uint4*>(&sm_a[st][r][c8]) = make_uint4(0u, 0u, 0u, 0u);
          }}
        }}
      }} else {{
        const float* __restrict__ a_f = reinterpret_cast<const float*>(a_raw) + a_run_off;
        constexpr int kAChunks4 = kBM * 8;
        for (int idx = tid; idx < kAChunks4; idx += kThreads) {{
          const int r = idx >> 3;
          const int c4 = (idx & 7) << 2;
          if (r < valid_m && (k0 + c4) < K) {{
            const float4 fv = __ldg(reinterpret_cast<const float4*>(a_f + (row0_base + r) * static_cast<int64_t>(K) + k0 + c4));
            union {{ uint2 u; {el2_ty} v2[2]; }} av;
            av.v2[0] = {f2_to_el2}(fv.x, fv.y);
            av.v2[1] = {f2_to_el2}(fv.z, fv.w);
            *reinterpret_cast<uint2*>(&sm_a[st][r][c4]) = av.u;
          }} else {{
            *reinterpret_cast<uint2*>(&sm_a[st][r][c4]) = make_uint2(0u, 0u);
          }}
        }}
      }}

      if constexpr (kTransB) {{
        constexpr int kWChunks = kBN * 4;
        for (int idx = tid; idx < kWChunks; idx += kThreads) {{
          const int rn = idx >> 2;
          const int c8 = (idx & 3) << 3;
          if ((n0 + rn) < N && (k0 + c8) < K) {{
            if constexpr (kStages == 2) {{
              {prefix}rgg_cp_async_16(&sm_w[st][rn][c8], w_g + static_cast<int64_t>(n0 + rn) * static_cast<int64_t>(K) + k0 + c8);
            }} else {{
              *reinterpret_cast<uint4*>(&sm_w[st][rn][c8]) =
                  __ldg(reinterpret_cast<const uint4*>(w_g + static_cast<int64_t>(n0 + rn) * static_cast<int64_t>(K) + k0 + c8));
            }}
          }} else {{
            *reinterpret_cast<uint4*>(&sm_w[st][rn][c8]) = make_uint4(0u, 0u, 0u, 0u);
          }}
        }}
      }} else {{
        constexpr int kNShift = (kBN == 64) ? 3 : 2;
        constexpr int kNMask = (kBN == 64) ? 7 : 3;
        constexpr int kWChunks = 32 * (kBN >> 3);
        for (int idx = tid; idx < kWChunks; idx += kThreads) {{
          const int rk = idx >> kNShift;
          const int c8 = (idx & kNMask) << 3;
          if ((k0 + rk) < K && (n0 + c8) < N) {{
            if constexpr (kStages == 2) {{
              {prefix}rgg_cp_async_16(&sm_w[st][rk][c8], w_g + static_cast<int64_t>(k0 + rk) * static_cast<int64_t>(N) + n0 + c8);
            }} else {{
              *reinterpret_cast<uint4*>(&sm_w[st][rk][c8]) =
                  __ldg(reinterpret_cast<const uint4*>(w_g + static_cast<int64_t>(k0 + rk) * static_cast<int64_t>(N) + n0 + c8));
            }}
          }} else {{
            *reinterpret_cast<uint4*>(&sm_w[st][rk][c8]) = make_uint4(0u, 0u, 0u, 0u);
          }}
        }}
      }}
    }} else {{
      // General unaligned-axis path (e.g. K=25 or N=25): safe bounds-checked SMEM padding.
      const {el_ty} zero_v = {f_to_el}(0.0f);
      if constexpr (kALowp) {{
        const {el_ty}* __restrict__ a_g = reinterpret_cast<const {el_ty}*>(a_raw) + a_run_off;
        for (int idx = tid; idx < kBM * kBK; idx += kThreads) {{
          const int r = idx >> 5;
          const int c = idx & 31;
          sm_a[st][r][c] = (r < valid_m && (k0 + c) < K)
              ? __ldg(a_g + (row0_base + r) * static_cast<int64_t>(K) + k0 + c)
              : zero_v;
        }}
      }} else {{
        const float* __restrict__ a_f = reinterpret_cast<const float*>(a_raw) + a_run_off;
        for (int idx = tid; idx < kBM * kBK; idx += kThreads) {{
          const int r = idx >> 5;
          const int c = idx & 31;
          sm_a[st][r][c] = (r < valid_m && (k0 + c) < K)
              ? {f_to_el}(__ldg(a_f + (row0_base + r) * static_cast<int64_t>(K) + k0 + c))
              : zero_v;
        }}
      }}
      if constexpr (kTransB) {{
        for (int idx = tid; idx < kBN * kBK; idx += kThreads) {{
          const int rn = idx >> 5;
          const int ck = idx & 31;
          sm_w[st][rn][ck] = ((n0 + rn) < N && (k0 + ck) < K)
              ? __ldg(w_g + static_cast<int64_t>(n0 + rn) * static_cast<int64_t>(K) + k0 + ck)
              : zero_v;
        }}
      }} else {{
        constexpr int kWShift = (kBN == 64) ? 6 : 5;
        constexpr int kWMask = (kBN == 64) ? 63 : 31;
        for (int idx = tid; idx < kBK * kBN; idx += kThreads) {{
          const int rk = idx >> kWShift;
          const int cn = idx & kWMask;
          sm_w[st][rk][cn] = ((k0 + rk) < K && (n0 + cn) < N)
              ? __ldg(w_g + static_cast<int64_t>(k0 + rk) * static_cast<int64_t>(N) + n0 + cn)
              : zero_v;
        }}
      }}
    }}
  }};

  const int a_r = mw * 16 + (l_lane & 15);
  const int a_c_off = (l_lane >> 4) << 3;
  const int b_m_idx = l_lane >> 3;
  const int b_k_off_t = ((b_m_idx & 1) << 3) + (l_lane & 7);
  const int b_n_off_t0 = nw_col_base + ((b_m_idx >> 1) << 3);
  const int b_n_row_n0 = nw_col_base + ((b_m_idx >> 1) << 3) + (l_lane & 7);
  const int b_k_col_n = (b_m_idx & 1) << 3;

  auto compute_stage = [&](int st, int k0_c) {{
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {{
      if (k0_c + kk >= K) break;
      uint32_t a0, a1, a2, a3;
      {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_a[st][a_r][kk + a_c_off]);
#pragma unroll
      for (int ns = 0; ns < kWarpNSub; ++ns) {{
        uint32_t b0, b1, b2, b3;
        if constexpr (kTransB) {{
          {prefix}tile_ldmatrix_x4(b0, b1, b2, b3, &sm_w[st][b_n_row_n0 + ns * 16][kk + b_k_col_n]);
        }} else {{
          {prefix}tile_ldmatrix_x4_trans(b0, b1, b2, b3, &sm_w[st][kk + b_k_off_t][b_n_off_t0 + ns * 16]);
        }}
        {prefix}tile_mma_m16n8k16(acc[ns][0][0], acc[ns][0][1], acc[ns][0][2], acc[ns][0][3], a0, a1, a2, a3, b0, b1);
        {prefix}tile_mma_m16n8k16(acc[ns][1][0], acc[ns][1][1], acc[ns][1][2], acc[ns][1][3], a0, a1, a2, a3, b2, b3);
      }}
    }}
  }};

  if constexpr (kStages == 2 && kAligned) {{
    load_stage(0, 0);
    {prefix}rgg_cp_async_commit();
    {prefix}rgg_cp_async_wait<0>();
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += kBK) {{
      const int cur = (k0 >> 5) & 1;
      const int nxt = cur ^ 1;
      if (k0 + kBK < K) {{
        load_stage(nxt, k0 + kBK);
        {prefix}rgg_cp_async_commit();
      }}
      compute_stage(cur, k0);
      if (k0 + kBK < K) {{
        {prefix}rgg_cp_async_wait<0>();
        __syncthreads();
      }}
    }}
  }} else {{
    for (int k0 = 0; k0 < K; k0 += kBK) {{
      load_stage(0, k0);
      __syncthreads();
      compute_stage(0, k0);
      __syncthreads();
    }}
  }}

  const int g = l_lane >> 2;
  const int t = l_lane & 3;
  const int r0 = mw * 16 + g;
  const int r1 = r0 + 8;

  auto store_pair = [&](int rr, int cc, float v0, float v1) {{
    if (rr < valid_m && cc < N) {{
      const float s0 = v0 * alpha;
      const float s1 = v1 * alpha;
      if constexpr (kAligned) {{
        if constexpr (kYLowp) {{
          {el_ty}* __restrict__ y_g = reinterpret_cast<{el_ty}*>(y_raw) + y_run_off;
          *reinterpret_cast<{el2_ty}*>(&y_g[(row0_base + rr) * static_cast<int64_t>(N) + cc]) = {f2_to_el2}(s0, s1);
        }} else {{
          float* __restrict__ y_g = reinterpret_cast<float*>(y_raw) + y_run_off;
          *reinterpret_cast<float2*>(&y_g[(row0_base + rr) * static_cast<int64_t>(N) + cc]) = make_float2(s0, s1);
        }}
      }} else {{
        if constexpr (kYLowp) {{
          {el_ty}* __restrict__ y_g = reinterpret_cast<{el_ty}*>(y_raw) + y_run_off;
          y_g[(row0_base + rr) * static_cast<int64_t>(N) + cc] = {f_to_el}(s0);
          if (cc + 1 < N) y_g[(row0_base + rr) * static_cast<int64_t>(N) + cc + 1] = {f_to_el}(s1);
        }} else {{
          float* __restrict__ y_g = reinterpret_cast<float*>(y_raw) + y_run_off;
          y_g[(row0_base + rr) * static_cast<int64_t>(N) + cc] = s0;
          if (cc + 1 < N) y_g[(row0_base + rr) * static_cast<int64_t>(N) + cc + 1] = s1;
        }}
      }}
    }}
  }};

#pragma unroll
  for (int ns = 0; ns < kWarpNSub; ++ns) {{
    const int c0 = n0 + nw_col_base + ns * 16 + t * 2;
    const int c1 = c0 + 8;
    store_pair(r0, c0, acc[ns][0][0], acc[ns][0][1]);
    store_pair(r1, c0, acc[ns][0][2], acc[ns][0][3]);
    store_pair(r0, c1, acc[ns][1][0], acc[ns][1][1]);
    store_pair(r1, c1, acc[ns][1][2], acc[ns][1][3]);
  }}
}}
"""
