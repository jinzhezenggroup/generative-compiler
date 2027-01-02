"""Reference evaluator and standalone C++17 / CUDA kernels for 1D/2D/3D ``conv_nd`` and ``conv_nd_transpose``."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    import numpy as np  # noqa: TID251


def conv_nd_output_spatial(
    in_spatial: tuple[int, ...],
    k_spatial: tuple[int, ...],
    strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    dilations: tuple[int, ...],
) -> tuple[int, ...]:
    """Compute exact output spatial dimensions for N-D cross-correlation."""
    out: list[int] = []
    for d, k, s, (pl, ph), dil in zip(
        in_spatial, k_spatial, strides, padding, dilations, strict=True
    ):
        eff_k = dil * (k - 1) + 1
        num = d + pl + ph - eff_k
        if num < 0:
            raise ValueError(
                f"conv_nd kernel extent {eff_k} exceeds padded input extent {d + pl + ph}"
            )
        out.append(num // s + 1)
    return tuple(out)


def conv_nd_numpy(
    x: np.ndarray,
    w: np.ndarray,
    *,
    strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    dilations: tuple[int, ...],
) -> np.ndarray:
    """Reference N-D batched cross-correlation (1D/2D/3D) using vectorized im2col-style indexing."""
    import numpy as np  # noqa: TID251

    dtype = x.dtype
    x64 = x.astype(np.float64, copy=False)
    w64 = w.astype(np.float64, copy=False)
    n_batch = x64.shape[0]
    c_out = w64.shape[0]
    in_sp = x64.shape[2:]
    k_sp = w64.shape[2:]
    out_sp = conv_nd_output_spatial(in_sp, k_sp, strides, padding, dilations)
    ndim = len(in_sp)

    pad_width = [(0, 0), (0, 0), *padding]
    x_pad = np.pad(x64, pad_width, mode="constant", constant_values=0.0)
    out = np.zeros((n_batch, c_out, *out_sp), dtype=np.float64)

    if ndim == 1:
        s0, d0, o0, k0 = strides[0], dilations[0], out_sp[0], k_sp[0]
        for ki in range(k0):
            sl = x_pad[:, :, ki * d0 : ki * d0 + o0 * s0 : s0]
            out += np.einsum("nil,oi->nol", sl, w64[:, :, ki])
    elif ndim == 2:
        s0, s1 = strides
        d0, d1 = dilations
        o0, o1 = out_sp
        k0, k1 = k_sp
        for ki in range(k0):
            sl0 = slice(ki * d0, ki * d0 + o0 * s0, s0)
            for kj in range(k1):
                sl1 = slice(kj * d1, kj * d1 + o1 * s1, s1)
                sl = x_pad[:, :, sl0, sl1]
                out += np.einsum("nihw,oi->nohw", sl, w64[:, :, ki, kj])
    elif ndim == 3:
        s0, s1, s2 = strides
        d0, d1, d2 = dilations
        o0, o1, o2 = out_sp
        k0, k1, k2 = k_sp
        for ki in range(k0):
            sl0 = slice(ki * d0, ki * d0 + o0 * s0, s0)
            for kj in range(k1):
                sl1 = slice(kj * d1, kj * d1 + o1 * s1, s1)
                for kk in range(k2):
                    sl2 = slice(kk * d2, kk * d2 + o2 * s2, s2)
                    sl = x_pad[:, :, sl0, sl1, sl2]
                    out += np.einsum("nidhw,oi->nodhw", sl, w64[:, :, ki, kj, kk])
    else:
        raise ValueError(f"conv_nd supports 1D, 2D, or 3D spatial dims, got {ndim}D")
    return np.asarray(out, dtype=dtype)


def conv_nd_transpose_numpy(
    y: np.ndarray,
    w: np.ndarray,
    *,
    output_spatial: tuple[int, ...],
    strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    dilations: tuple[int, ...],
) -> np.ndarray:
    """Exact transpose (adjoint wrt input) of ``conv_nd``."""
    import numpy as np  # noqa: TID251

    dtype = y.dtype
    y64 = y.astype(np.float64, copy=False)
    w64 = w.astype(np.float64, copy=False)
    n_batch, _c_out = y64.shape[0], y64.shape[1]
    c_in = w64.shape[1]
    y_sp = y64.shape[2:]
    k_sp = w64.shape[2:]
    ndim = len(output_spatial)

    pad_shapes = tuple(
        max(d + pl + ph, (o - 1) * s + (k - 1) * dil + 1)
        for d, o, k, s, (pl, ph), dil in zip(
            output_spatial, y_sp, k_sp, strides, padding, dilations, strict=True
        )
    )
    x_pad = np.zeros((n_batch, c_in, *pad_shapes), dtype=np.float64)

    if ndim == 1:
        s0, d0, o0, k0 = strides[0], dilations[0], y_sp[0], k_sp[0]
        for ki in range(k0):
            contrib = np.einsum("nol,oi->nil", y64, w64[:, :, ki])
            x_pad[:, :, ki * d0 : ki * d0 + o0 * s0 : s0] += contrib
        pl0, _ = padding[0]
        out = x_pad[:, :, pl0 : pl0 + output_spatial[0]]
    elif ndim == 2:
        s0, s1 = strides
        d0, d1 = dilations
        o0, o1 = y_sp
        k0, k1 = k_sp
        for ki in range(k0):
            sl0 = slice(ki * d0, ki * d0 + o0 * s0, s0)
            for kj in range(k1):
                sl1 = slice(kj * d1, kj * d1 + o1 * s1, s1)
                contrib = np.einsum("nohw,oi->nihw", y64, w64[:, :, ki, kj])
                x_pad[:, :, sl0, sl1] += contrib
        (pl0, _), (pl1, _) = padding
        out = x_pad[:, :, pl0 : pl0 + output_spatial[0], pl1 : pl1 + output_spatial[1]]
    elif ndim == 3:
        s0, s1, s2 = strides
        d0, d1, d2 = dilations
        o0, o1, o2 = y_sp
        k0, k1, k2 = k_sp
        for ki in range(k0):
            sl0 = slice(ki * d0, ki * d0 + o0 * s0, s0)
            for kj in range(k1):
                sl1 = slice(kj * d1, kj * d1 + o1 * s1, s1)
                for kk in range(k2):
                    sl2 = slice(kk * d2, kk * d2 + o2 * s2, s2)
                    contrib = np.einsum("nodhw,oi->nidhw", y64, w64[:, :, ki, kj, kk])
                    x_pad[:, :, sl0, sl1, sl2] += contrib
        (pl0, _), (pl1, _), (pl2, _) = padding
        out = x_pad[
            :,
            :,
            pl0 : pl0 + output_spatial[0],
            pl1 : pl1 + output_spatial[1],
            pl2 : pl2 + output_spatial[2],
        ]
    else:
        raise ValueError(f"conv_nd_transpose supports 1D, 2D, or 3D, got {ndim}D")
    return np.asarray(out, dtype=dtype)


CPU_CONV_HELPERS = r"""
template <typename T>
inline void gc_dyn_conv_nd(const T* x, const T* w, T* y,
                           std::int64_t N, std::int64_t Ci, std::int64_t Co,
                           std::int64_t D0, std::int64_t D1, std::int64_t D2,
                           std::int64_t K0, std::int64_t K1, std::int64_t K2,
                           std::int64_t O0, std::int64_t O1, std::int64_t O2,
                           std::int64_t S0, std::int64_t S1, std::int64_t S2,
                           std::int64_t P0, std::int64_t P1, std::int64_t P2,
                           std::int64_t L0, std::int64_t L1, std::int64_t L2,
                           int* err, int step_id) noexcept {
    const std::int64_t x_d12 = D1 * D2;
    const std::int64_t x_cd = Ci * D0 * x_d12;
    const std::int64_t w_k12 = K1 * K2;
    const std::int64_t w_ck = Ci * K0 * w_k12;
    const std::int64_t y_o12 = O1 * O2;
    const std::int64_t y_co = Co * O0 * y_o12;
    std::atomic<int> local_err{0};
    #ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(static) if (N * Co >= 4)
    #endif
    for (std::int64_t n = 0; n < N; ++n) {
        for (std::int64_t co = 0; co < Co; ++co) {
            const T* xn = x + n * x_cd;
            T* yn = y + n * y_co;
            const T* wco = w + co * w_ck;
            T* yco = yn + co * O0 * y_o12;
            for (std::int64_t o0 = 0; o0 < O0; ++o0) {
                for (std::int64_t o1 = 0; o1 < O1; ++o1) {
                    for (std::int64_t o2 = 0; o2 < O2; ++o2) {
                        double acc = 0.0;
                        for (std::int64_t ci = 0; ci < Ci; ++ci) {
                            const T* xci = xn + ci * D0 * x_d12;
                            const T* wci = wco + ci * K0 * w_k12;
                            for (std::int64_t k0 = 0; k0 < K0; ++k0) {
                                const std::int64_t i0 = o0 * S0 - P0 + k0 * L0;
                                if (i0 < 0 || i0 >= D0) continue;
                                for (std::int64_t k1 = 0; k1 < K1; ++k1) {
                                    const std::int64_t i1 = o1 * S1 - P1 + k1 * L1;
                                    if (i1 < 0 || i1 >= D1) continue;
                                    const T* xrow = xci + i0 * x_d12 + i1 * D2;
                                    const T* wrow = wci + k0 * w_k12 + k1 * K2;
                                    for (std::int64_t k2 = 0; k2 < K2; ++k2) {
                                        const std::int64_t i2 = o2 * S2 - P2 + k2 * L2;
                                        if (i2 < 0 || i2 >= D2) continue;
                                        acc += static_cast<double>(xrow[i2]) * static_cast<double>(wrow[k2]);
                                    }
                                }
                            }
                        }
                        const T out_v = static_cast<T>(acc);
                        if (!std::isfinite(out_v)) {
                            int expected = 0;
                            local_err.compare_exchange_strong(expected, step_id + 1, std::memory_order_relaxed);
                        }
                        yco[o0 * y_o12 + o1 * O2 + o2] = out_v;
                    }
                }
            }
        }
    }
    const int e_code = local_err.load(std::memory_order_relaxed);
    if (e_code != 0 && err && *err == 0) *err = e_code;
}

template <typename T>
inline void gc_dyn_conv_nd_transpose(const T* y, const T* w, T* x,
                                     std::int64_t N, std::int64_t Ci, std::int64_t Co,
                                     std::int64_t D0, std::int64_t D1, std::int64_t D2,
                                     std::int64_t K0, std::int64_t K1, std::int64_t K2,
                                     std::int64_t O0, std::int64_t O1, std::int64_t O2,
                                     std::int64_t S0, std::int64_t S1, std::int64_t S2,
                                     std::int64_t P0, std::int64_t P1, std::int64_t P2,
                                     std::int64_t L0, std::int64_t L1, std::int64_t L2,
                                     int* err, int step_id) noexcept {
    const std::int64_t x_d12 = D1 * D2;
    const std::int64_t x_cd = Ci * D0 * x_d12;
    const std::int64_t w_k12 = K1 * K2;
    const std::int64_t w_ck = Ci * K0 * w_k12;
    const std::int64_t y_o12 = O1 * O2;
    const std::int64_t y_co = Co * O0 * y_o12;
    for (std::int64_t n = 0; n < N; ++n) {
        const T* yn = y + n * y_co;
        T* xn = x + n * x_cd;
        for (std::int64_t ci = 0; ci < Ci; ++ci) {
            T* xci = xn + ci * D0 * x_d12;
            for (std::int64_t i0 = 0; i0 < D0; ++i0) {
                for (std::int64_t i1 = 0; i1 < D1; ++i1) {
                    for (std::int64_t i2 = 0; i2 < D2; ++i2) {
                        double acc = 0.0;
                        for (std::int64_t co = 0; co < Co; ++co) {
                            const T* yco = yn + co * O0 * y_o12;
                            const T* wci = w + co * w_ck + ci * K0 * w_k12;
                            for (std::int64_t k0 = 0; k0 < K0; ++k0) {
                                const std::int64_t t0 = i0 + P0 - k0 * L0;
                                if (t0 < 0 || (t0 % S0) != 0) continue;
                                const std::int64_t o0 = t0 / S0;
                                if (o0 >= O0) continue;
                                for (std::int64_t k1 = 0; k1 < K1; ++k1) {
                                    const std::int64_t t1 = i1 + P1 - k1 * L1;
                                    if (t1 < 0 || (t1 % S1) != 0) continue;
                                    const std::int64_t o1 = t1 / S1;
                                    if (o1 >= O1) continue;
                                    const T* yrow = yco + o0 * y_o12 + o1 * O2;
                                    const T* wrow = wci + k0 * w_k12 + k1 * K2;
                                    for (std::int64_t k2 = 0; k2 < K2; ++k2) {
                                        const std::int64_t t2 = i2 + P2 - k2 * L2;
                                        if (t2 < 0 || (t2 % S2) != 0) continue;
                                        const std::int64_t o2 = t2 / S2;
                                        if (o2 >= O2) continue;
                                        acc += static_cast<double>(yrow[o2]) * static_cast<double>(wrow[k2]);
                                    }
                                }
                            }
                        }
                        const T out_v = static_cast<T>(acc);
                        if (!std::isfinite(out_v)) {
                            if (err && *err == 0) *err = step_id + 1;
                            return;
                        }
                        xci[i0 * x_d12 + i1 * D2 + i2] = out_v;
                    }
                }
            }
        }
    }
}
"""


CUDA_CONV_HELPERS = r"""
template <typename T>
__global__ void gc_cuda_conv_nd_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                       T* __restrict__ y,
                                       int64_t N, int Ci, int Co,
                                       int D0, int D1, int D2,
                                       int K0, int K1, int K2,
                                       int O0, int O1, int O2,
                                       int S0, int S1, int S2,
                                       int P0, int P1, int P2,
                                       int L0, int L1, int L2) {
  const int64_t total = N * Co * O0 * O1 * O2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t rem = idx;
  const int o2 = static_cast<int>(rem % O2); rem /= O2;
  const int o1 = static_cast<int>(rem % O1); rem /= O1;
  const int o0 = static_cast<int>(rem % O0); rem /= O0;
  const int co = static_cast<int>(rem % Co); rem /= Co;
  const int64_t n = rem;
  const int64_t x_d12 = static_cast<int64_t>(D1) * D2;
  const int64_t x_cd = static_cast<int64_t>(Ci) * D0 * x_d12;
  const int64_t w_k12 = static_cast<int64_t>(K1) * K2;
  const int64_t w_ck = static_cast<int64_t>(Ci) * K0 * w_k12;
  const T* xn = x + n * x_cd;
  const T* wco = w + static_cast<int64_t>(co) * w_ck;
  double acc = 0.0;
  for (int ci = 0; ci < Ci; ++ci) {
    const T* xci = xn + static_cast<int64_t>(ci) * D0 * x_d12;
    const T* wci = wco + static_cast<int64_t>(ci) * K0 * w_k12;
    for (int k0 = 0; k0 < K0; ++k0) {
      const int i0 = o0 * S0 - P0 + k0 * L0;
      if (i0 < 0 || i0 >= D0) continue;
      for (int k1 = 0; k1 < K1; ++k1) {
        const int i1 = o1 * S1 - P1 + k1 * L1;
        if (i1 < 0 || i1 >= D1) continue;
        const T* xrow = xci + static_cast<int64_t>(i0) * x_d12 + static_cast<int64_t>(i1) * D2;
        const T* wrow = wci + static_cast<int64_t>(k0) * w_k12 + static_cast<int64_t>(k1) * K2;
        for (int k2 = 0; k2 < K2; ++k2) {
          const int i2 = o2 * S2 - P2 + k2 * L2;
          if (i2 < 0 || i2 >= D2) continue;
          acc += static_cast<double>(xrow[i2]) * static_cast<double>(wrow[k2]);
        }
      }
    }
  }
  y[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void gc_cuda_conv_nd_transpose_kernel(const T* __restrict__ y, const T* __restrict__ w,
                                                 T* __restrict__ x,
                                                 int64_t N, int Ci, int Co,
                                                 int D0, int D1, int D2,
                                                 int K0, int K1, int K2,
                                                 int O0, int O1, int O2,
                                                 int S0, int S1, int S2,
                                                 int P0, int P1, int P2,
                                                 int L0, int L1, int L2) {
  const int64_t total = N * Ci * D0 * D1 * D2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t rem = idx;
  const int i2 = static_cast<int>(rem % D2); rem /= D2;
  const int i1 = static_cast<int>(rem % D1); rem /= D1;
  const int i0 = static_cast<int>(rem % D0); rem /= D0;
  const int ci = static_cast<int>(rem % Ci); rem /= Ci;
  const int64_t n = rem;
  const int64_t y_o12 = static_cast<int64_t>(O1) * O2;
  const int64_t y_co = static_cast<int64_t>(Co) * O0 * y_o12;
  const int64_t w_k12 = static_cast<int64_t>(K1) * K2;
  const int64_t w_ck = static_cast<int64_t>(Ci) * K0 * w_k12;
  const T* yn = y + n * y_co;
  double acc = 0.0;
  for (int co = 0; co < Co; ++co) {
    const T* yco = yn + static_cast<int64_t>(co) * O0 * y_o12;
    const T* wci = w + static_cast<int64_t>(co) * w_ck + static_cast<int64_t>(ci) * K0 * w_k12;
    for (int k0 = 0; k0 < K0; ++k0) {
      const int t0 = i0 + P0 - k0 * L0;
      if (t0 < 0 || (t0 % S0) != 0) continue;
      const int o0 = t0 / S0;
      if (o0 >= O0) continue;
      for (int k1 = 0; k1 < K1; ++k1) {
        const int t1 = i1 + P1 - k1 * L1;
        if (t1 < 0 || (t1 % S1) != 0) continue;
        const int o1 = t1 / S1;
        if (o1 >= O1) continue;
        const T* yrow = yco + static_cast<int64_t>(o0) * y_o12 + static_cast<int64_t>(o1) * O2;
        const T* wrow = wci + static_cast<int64_t>(k0) * w_k12 + static_cast<int64_t>(k1) * K2;
        for (int k2 = 0; k2 < K2; ++k2) {
          const int t2 = i2 + P2 - k2 * L2;
          if (t2 < 0 || (t2 % S2) != 0) continue;
          const int o2 = t2 / S2;
          if (o2 >= O2) continue;
          acc += static_cast<double>(yrow[o2]) * static_cast<double>(wrow[k2]);
        }
      }
    }
  }
  x[idx] = static_cast<T>(acc);
}
"""


CUDA_CONV_IM2COL_HELPERS = r"""
template <typename T>
__global__ void gc_cuda_im2col_3d_kernel(const T* __restrict__ x_n,
                                         T* __restrict__ col,
                                         int Ci,
                                         int D0, int D1, int D2,
                                         int K0, int K1, int K2,
                                         int O0, int O1, int O2,
                                         int S0, int S1, int S2,
                                         int P0, int P1, int P2,
                                         int L0, int L1, int L2) {
  const int64_t K_col = static_cast<int64_t>(Ci) * K0 * K1 * K2;
  const int64_t O_vol = static_cast<int64_t>(O0) * O1 * O2;
  const int64_t total = K_col * O_vol;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t row = idx / O_vol;  // row in [0, Ci*K0*K1*K2)
  int64_t o_rem = idx % O_vol;
  const int o2 = static_cast<int>(o_rem % O2); o_rem /= O2;
  const int o1 = static_cast<int>(o_rem % O1); o_rem /= O1;
  const int o0 = static_cast<int>(o_rem);
  int64_t r_rem = row;
  const int k2 = static_cast<int>(r_rem % K2); r_rem /= K2;
  const int k1 = static_cast<int>(r_rem % K1); r_rem /= K1;
  const int k0 = static_cast<int>(r_rem % K0); r_rem /= K0;
  const int ci = static_cast<int>(r_rem);
  const int i0 = o0 * S0 - P0 + k0 * L0;
  const int i1 = o1 * S1 - P1 + k1 * L1;
  const int i2 = o2 * S2 - P2 + k2 * L2;
  if (i0 >= 0 && i0 < D0 && i1 >= 0 && i1 < D1 && i2 >= 0 && i2 < D2) {
    col[idx] = x_n[((static_cast<int64_t>(ci) * D0 + i0) * D1 + i1) * D2 + i2];
  } else {
    col[idx] = static_cast<T>(0);
  }
}

template <typename T>
__global__ void gc_cuda_col2im_3d_kernel(const T* __restrict__ col,
                                         T* __restrict__ x_n,
                                         int Ci,
                                         int D0, int D1, int D2,
                                         int K0, int K1, int K2,
                                         int O0, int O1, int O2,
                                         int S0, int S1, int S2,
                                         int P0, int P1, int P2,
                                         int L0, int L1, int L2) {
  const int64_t total = static_cast<int64_t>(Ci) * D0 * D1 * D2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int64_t rem = idx;
  const int i2 = static_cast<int>(rem % D2); rem /= D2;
  const int i1 = static_cast<int>(rem % D1); rem /= D1;
  const int i0 = static_cast<int>(rem % D0); rem /= D0;
  const int ci = static_cast<int>(rem);
  const int64_t O_vol = static_cast<int64_t>(O0) * O1 * O2;
  const int64_t O12 = static_cast<int64_t>(O1) * O2;
  double acc = 0.0;
  for (int k0 = 0; k0 < K0; ++k0) {
    const int t0 = i0 + P0 - k0 * L0;
    if (t0 < 0 || (t0 % S0) != 0) continue;
    const int o0 = t0 / S0;
    if (o0 >= O0) continue;
    for (int k1 = 0; k1 < K1; ++k1) {
      const int t1 = i1 + P1 - k1 * L1;
      if (t1 < 0 || (t1 % S1) != 0) continue;
      const int o1 = t1 / S1;
      if (o1 >= O1) continue;
      for (int k2 = 0; k2 < K2; ++k2) {
        const int t2 = i2 + P2 - k2 * L2;
        if (t2 < 0 || (t2 % S2) != 0) continue;
        const int o2 = t2 / S2;
        if (o2 >= O2) continue;
        const int64_t row = ((static_cast<int64_t>(ci) * K0 + k0) * K1 + k1) * K2 + k2;
        const int64_t o_idx = static_cast<int64_t>(o0) * O12 + static_cast<int64_t>(o1) * O2 + o2;
        acc += static_cast<double>(col[row * O_vol + o_idx]);
      }
    }
  }
  x_n[idx] = static_cast<T>(acc);
}

template <typename T>
inline int gc_cuda_conv_nd_gemm(cublasHandle_t handle,
                                void** col_ptr, size_t* col_cap,
                                const T* x, const T* w, T* y,
                                int64_t N, int Ci, int Co,
                                int D0, int D1, int D2,
                                int K0, int K1, int K2,
                                int O0, int O1, int O2,
                                int S0, int S1, int S2,
                                int P0, int P1, int P2,
                                int L0, int L1, int L2,
                                bool use_tf32,
                                cudaStream_t stream) {
  const int64_t K_col = static_cast<int64_t>(Ci) * K0 * K1 * K2;
  const int64_t O_vol = static_cast<int64_t>(O0) * O1 * O2;
  if (N <= 0 || K_col <= 0 || O_vol <= 0 || Co <= 0) return 0;
  const size_t need = static_cast<size_t>(K_col * O_vol) * sizeof(T);
  if (need > *col_cap || *col_ptr == nullptr) {
    if (*col_ptr) { cudaFree(*col_ptr); *col_ptr = nullptr; *col_cap = 0; }
    if (cudaMalloc(col_ptr, need) != cudaSuccess) return -91;
    *col_cap = need;
  }
  if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return -92;
  T* col = static_cast<T*>(*col_ptr);
  const int64_t x_stride = static_cast<int64_t>(Ci) * D0 * D1 * D2;
  const int64_t y_stride = static_cast<int64_t>(Co) * O_vol;
  const int blks = static_cast<int>((K_col * O_vol + 255LL) / 256LL);
  const T alpha = static_cast<T>(1), beta = static_cast<T>(0);
  for (int64_t n = 0; n < N; ++n) {
    gc_cuda_im2col_3d_kernel<T><<<blks, 256, 0, stream>>>(
        x + n * x_stride, col, Ci, D0, D1, D2, K0, K1, K2, O0, O1, O2, S0, S1, S2, P0, P1, P2, L0, L1, L2);
    // Row-major: Y_n (Co x O_vol) = W (Co x K_col) * Col (K_col x O_vol)
    // Col-major: Y_n^T (O_vol x Co) = Col^T (O_vol x K_col) * W^T (K_col x Co)
    cublasStatus_t st;
    if constexpr (std::is_same_v<T, double>) {
      st = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                       static_cast<int>(O_vol), Co, static_cast<int>(K_col),
                       &alpha, col, static_cast<int>(O_vol), w, static_cast<int>(K_col),
                       &beta, y + n * y_stride, static_cast<int>(O_vol));
    } else {
      const cublasComputeType_t ctype = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        static_cast<int>(O_vol), Co, static_cast<int>(K_col),
                        &alpha, col, CUDA_R_32F, static_cast<int>(O_vol),
                        w, CUDA_R_32F, static_cast<int>(K_col),
                        &beta, y + n * y_stride, CUDA_R_32F, static_cast<int>(O_vol),
                        ctype, CUBLAS_GEMM_DEFAULT);
    }
    if (st != CUBLAS_STATUS_SUCCESS) return -93;
  }
  return 0;
}

template <typename T>
inline int gc_cuda_conv_nd_transpose_gemm(cublasHandle_t handle,
                                          void** col_ptr, size_t* col_cap,
                                          const T* y, const T* w, T* x,
                                          int64_t N, int Ci, int Co,
                                          int D0, int D1, int D2,
                                          int K0, int K1, int K2,
                                          int O0, int O1, int O2,
                                          int S0, int S1, int S2,
                                          int P0, int P1, int P2,
                                          int L0, int L1, int L2,
                                          bool use_tf32,
                                          cudaStream_t stream) {
  const int64_t K_col = static_cast<int64_t>(Ci) * K0 * K1 * K2;
  const int64_t O_vol = static_cast<int64_t>(O0) * O1 * O2;
  const int64_t x_stride = static_cast<int64_t>(Ci) * D0 * D1 * D2;
  const int64_t y_stride = static_cast<int64_t>(Co) * O_vol;
  if (N <= 0 || K_col <= 0 || O_vol <= 0 || Co <= 0) return 0;
  const size_t need = static_cast<size_t>(K_col * O_vol) * sizeof(T);
  if (need > *col_cap || *col_ptr == nullptr) {
    if (*col_ptr) { cudaFree(*col_ptr); *col_ptr = nullptr; *col_cap = 0; }
    if (cudaMalloc(col_ptr, need) != cudaSuccess) return -91;
    *col_cap = need;
  }
  if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return -92;
  T* col = static_cast<T*>(*col_ptr);
  const int blks = static_cast<int>((x_stride + 255LL) / 256LL);
  const T alpha = static_cast<T>(1), beta = static_cast<T>(0);
  for (int64_t n = 0; n < N; ++n) {
    // Row-major: Col (K_col x O_vol) = W^T (K_col x Co) * Y_n (Co x O_vol)
    // Col-major: Col^T (O_vol x K_col) = Y_n^T (O_vol x Co) * W (Co x K_col) = Y_n^T * (W^T)^T
    cublasStatus_t st;
    if constexpr (std::is_same_v<T, double>) {
      st = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                       static_cast<int>(O_vol), static_cast<int>(K_col), Co,
                       &alpha, y + n * y_stride, static_cast<int>(O_vol),
                       w, static_cast<int>(K_col),
                       &beta, col, static_cast<int>(O_vol));
    } else {
      const cublasComputeType_t ctype = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                        static_cast<int>(O_vol), static_cast<int>(K_col), Co,
                        &alpha, y + n * y_stride, CUDA_R_32F, static_cast<int>(O_vol),
                        w, CUDA_R_32F, static_cast<int>(K_col),
                        &beta, col, CUDA_R_32F, static_cast<int>(O_vol),
                        ctype, CUBLAS_GEMM_DEFAULT);
    }
    if (st != CUBLAS_STATUS_SUCCESS) return -93;
    gc_cuda_col2im_3d_kernel<T><<<blks, 256, 0, stream>>>(
        col, x + n * x_stride, Ci, D0, D1, D2, K0, K1, K2, O0, O1, O2, S0, S1, S2, P0, P1, P2, L0, L1, L2);
  }
  return 0;
}
"""
