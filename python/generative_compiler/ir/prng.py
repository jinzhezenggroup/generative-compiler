"""Stateless counter-based Philox-4x32-10 PRNG for NumPy, C++17, and CUDA.

Implements the exact Philox-4x32-10 bijection (Salmon et al., SC'11) so that
``prng_uniform`` and ``prng_normal`` produce bit-reproducible samples across the
reference interpreter, native CPU/WASM C++17 kernels, and CUDA GPU kernels.
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    import numpy as np  # noqa: TID251

_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85


def philox4x32_10_u32(
    key: np.ndarray, count: int, counter_offset: int = 0
) -> np.ndarray:
    """Generate ``count`` uint32 values via Philox-4x32-10 from a 2-element int64 key."""
    import numpy as np  # noqa: TID251

    if count == 0:
        return np.empty((0,), dtype=np.uint32)
    key_arr = np.asarray(key, dtype=np.int64).reshape(-1)
    if key_arr.size != 2:
        raise ValueError(
            f"PRNG key must have exactly 2 int64 entries, got {key_arr.size}"
        )
    k0_init = np.uint32(int(key_arr[0]) & 0xFFFFFFFF)
    k1_init = np.uint32(int(key_arr[1]) & 0xFFFFFFFF)

    n_blocks = (count + 3) // 4
    blk_ids = np.arange(n_blocks, dtype=np.uint64) + np.uint64(counter_offset)
    c0 = (blk_ids & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c1 = ((blk_ids >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    c2 = np.zeros(n_blocks, dtype=np.uint32)
    c3 = np.zeros(n_blocks, dtype=np.uint32)

    k0 = np.full(n_blocks, k0_init, dtype=np.uint32)
    k1 = np.full(n_blocks, k1_init, dtype=np.uint32)
    m0 = np.uint64(_PHILOX_M0)
    m1 = np.uint64(_PHILOX_M1)
    w0 = np.uint32(_PHILOX_W0)
    w1 = np.uint32(_PHILOX_W1)

    with np.errstate(over="ignore"):
        for r in range(10):
            p0 = c0.astype(np.uint64) * m0
            p1 = c2.astype(np.uint64) * m1
            hi0 = (p0 >> np.uint64(32)).astype(np.uint32)
            lo0 = (p0 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            hi1 = (p1 >> np.uint64(32)).astype(np.uint32)
            lo1 = (p1 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
            c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
            if r < 9:
                k0 = (k0 + w0).astype(np.uint32)
                k1 = (k1 + w1).astype(np.uint32)

    out = np.empty((n_blocks, 4), dtype=np.uint32)
    out[:, 0] = c0
    out[:, 1] = c1
    out[:, 2] = c2
    out[:, 3] = c3
    return out.reshape(-1)[:count]


def philox_uniform(
    key: np.ndarray, shape: tuple[int, ...], dtype: str, counter_offset: int = 0
) -> np.ndarray:
    """Open-interval ``(0, 1)`` uniform draws from Philox-4x32-10."""
    import numpy as np  # noqa: TID251

    count = int(np.prod(shape)) if shape else 1
    u32 = philox4x32_10_u32(key, count, counter_offset=counter_offset)
    # Map uint32 -> strictly inside (0, 1); clamp float32 below 1.0f (0x1.fffffep-1f)
    # so large u32 >= 0xFFFFFF80 never round up to 1.0f.
    u = (u32.astype(np.float64) + 0.5) * (1.0 / 4294967296.0)
    out = u.astype(np.dtype(dtype), copy=False)
    if dtype == "float32":
        max_f32 = np.float32(np.nextafter(np.float32(1.0), np.float32(0.0)))
        out = np.minimum(out, max_f32)
    return out.reshape(shape)


def philox_normal(
    key: np.ndarray, shape: tuple[int, ...], dtype: str, counter_offset: int = 0
) -> np.ndarray:
    """Standard normal ``N(0, 1)`` draws via Box-Muller on Philox-4x32-10 pairs."""
    import numpy as np  # noqa: TID251

    count = int(np.prod(shape)) if shape else 1
    if count == 0:
        return np.empty(shape, dtype=np.dtype(dtype))
    n_pairs = (count + 1) // 2
    u32 = philox4x32_10_u32(key, 2 * n_pairs, counter_offset=counter_offset)
    u1 = (u32[0::2].astype(np.float64) + 0.5) * (1.0 / 4294967296.0)
    u2 = (u32[1::2].astype(np.float64) + 0.5) * (1.0 / 4294967296.0)
    r = np.sqrt(-2.0 * np.log(u1))
    theta = (2.0 * np.pi) * u2
    out = np.empty(2 * n_pairs, dtype=np.float64)
    out[0::2] = r * np.cos(theta)
    out[1::2] = r * np.sin(theta)
    return out[:count].astype(np.dtype(dtype), copy=False).reshape(shape)


CPU_PRNG_HELPERS = r"""
inline void gc_philox4x32_10(std::uint32_t k0, std::uint32_t k1,
                             std::uint64_t block_idx, std::uint32_t out[4]) noexcept {
    std::uint32_t c0 = static_cast<std::uint32_t>(block_idx & 0xFFFFFFFFULL);
    std::uint32_t c1 = static_cast<std::uint32_t>((block_idx >> 32) & 0xFFFFFFFFULL);
    std::uint32_t c2 = 0u;
    std::uint32_t c3 = 0u;
    for (int r = 0; r < 10; ++r) {
        const std::uint64_t p0 = static_cast<std::uint64_t>(c0) * 0xD2511F53ULL;
        const std::uint64_t p1 = static_cast<std::uint64_t>(c2) * 0xCD9E8D57ULL;
        const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32);
        const std::uint32_t lo0 = static_cast<std::uint32_t>(p0 & 0xFFFFFFFFULL);
        const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32);
        const std::uint32_t lo1 = static_cast<std::uint32_t>(p1 & 0xFFFFFFFFULL);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        if (r < 9) {
            k0 += 0x9E3779B9u;
            k1 += 0xBB67AE85u;
        }
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

template <typename T>
inline void gc_dyn_prng_uniform(const std::int64_t* key, T* dst,
                                std::int64_t count, std::uint64_t counter_off) noexcept {
    const std::uint32_t k0 = static_cast<std::uint32_t>(key[0] & 0xFFFFFFFFLL);
    const std::uint32_t k1 = static_cast<std::uint32_t>(key[1] & 0xFFFFFFFFLL);
    const std::int64_t n_blocks = (count + 3LL) / 4LL;
    for (std::int64_t b = 0; b < n_blocks; ++b) {
        std::uint32_t w[4];
        gc_philox4x32_10(k0, k1, counter_off + static_cast<std::uint64_t>(b), w);
        for (int j = 0; j < 4; ++j) {
            const std::int64_t idx = b * 4LL + j;
            if (idx < count) {
                const double u = (static_cast<double>(w[j]) + 0.5) * (1.0 / 4294967296.0);
                T val = static_cast<T>(u);
                if constexpr (sizeof(T) == 4) {
                    if (val >= static_cast<T>(1.0f)) val = static_cast<T>(0x1.fffffep-1f);
                }
                dst[idx] = val;
            }
        }
    }
}

template <typename T>
inline void gc_dyn_prng_normal(const std::int64_t* key, T* dst,
                               std::int64_t count, std::uint64_t counter_off) noexcept {
    const std::uint32_t k0 = static_cast<std::uint32_t>(key[0] & 0xFFFFFFFFLL);
    const std::uint32_t k1 = static_cast<std::uint32_t>(key[1] & 0xFFFFFFFFLL);
    const std::int64_t n_pairs = (count + 1LL) / 2LL;
    const std::int64_t n_blocks = (2LL * n_pairs + 3LL) / 4LL;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    for (std::int64_t b = 0; b < n_blocks; ++b) {
        std::uint32_t w[4];
        gc_philox4x32_10(k0, k1, counter_off + static_cast<std::uint64_t>(b), w);
        for (int p = 0; p < 2; ++p) {
            const std::int64_t idx0 = b * 4LL + p * 2LL;
            if (idx0 >= count) break;
            const double u1 = (static_cast<double>(w[p * 2]) + 0.5) * (1.0 / 4294967296.0);
            const double u2 = (static_cast<double>(w[p * 2 + 1]) + 0.5) * (1.0 / 4294967296.0);
            const double rad = std::sqrt(-2.0 * std::log(u1));
            const double th = kTwoPi * u2;
            dst[idx0] = static_cast<T>(rad * std::cos(th));
            if (idx0 + 1LL < count) {
                dst[idx0 + 1LL] = static_cast<T>(rad * std::sin(th));
            }
        }
    }
}
"""


CUDA_PRNG_HELPERS = r"""
__device__ __forceinline__ void gc_cuda_philox4x32_10(
    uint32_t k0, uint32_t k1, uint64_t block_idx, uint32_t out[4]) {
  uint32_t c0 = static_cast<uint32_t>(block_idx & 0xFFFFFFFFULL);
  uint32_t c1 = static_cast<uint32_t>((block_idx >> 32) & 0xFFFFFFFFULL);
  uint32_t c2 = 0u;
  uint32_t c3 = 0u;
  #pragma unroll
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = static_cast<uint64_t>(c0) * 0xD2511F53ULL;
    const uint64_t p1 = static_cast<uint64_t>(c2) * 0xCD9E8D57ULL;
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFULL);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFULL);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    if (r < 9) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
  }
  out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

template <typename T>
__global__ void gc_cuda_prng_uniform_kernel(const int64_t* __restrict__ key,
                                            T* __restrict__ dst,
                                            int64_t count, uint64_t counter_off) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_blocks = (count + 3LL) / 4LL;
  if (b >= n_blocks) return;
  const uint32_t k0 = static_cast<uint32_t>(key[0] & 0xFFFFFFFFLL);
  const uint32_t k1 = static_cast<uint32_t>(key[1] & 0xFFFFFFFFLL);
  uint32_t w[4];
  gc_cuda_philox4x32_10(k0, k1, counter_off + static_cast<uint64_t>(b), w);
  for (int j = 0; j < 4; ++j) {
    const int64_t idx = b * 4LL + j;
    if (idx < count) {
      const double u = (static_cast<double>(w[j]) + 0.5) * (1.0 / 4294967296.0);
      T val = static_cast<T>(u);
      if constexpr (sizeof(T) == 4) {
        if (val >= static_cast<T>(1.0f)) val = static_cast<T>(0x1.fffffep-1f);
      }
      dst[idx] = val;
    }
  }
}

template <typename T>
__global__ void gc_cuda_prng_normal_kernel(const int64_t* __restrict__ key,
                                           T* __restrict__ dst,
                                           int64_t count, uint64_t counter_off) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n_pairs = (count + 1LL) / 2LL;
  const int64_t n_blocks = (2LL * n_pairs + 3LL) / 4LL;
  if (b >= n_blocks) return;
  const uint32_t k0 = static_cast<uint32_t>(key[0] & 0xFFFFFFFFLL);
  const uint32_t k1 = static_cast<uint32_t>(key[1] & 0xFFFFFFFFLL);
  uint32_t w[4];
  gc_cuda_philox4x32_10(k0, k1, counter_off + static_cast<uint64_t>(b), w);
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  for (int p = 0; p < 2; ++p) {
    const int64_t idx0 = b * 4LL + p * 2LL;
    if (idx0 >= count) break;
    const double u1 = (static_cast<double>(w[p * 2]) + 0.5) * (1.0 / 4294967296.0);
    const double u2 = (static_cast<double>(w[p * 2 + 1]) + 0.5) * (1.0 / 4294967296.0);
    const double rad = sqrt(-2.0 * log(u1));
    const double th = kTwoPi * u2;
    dst[idx0] = static_cast<T>(rad * cos(th));
    if (idx0 + 1LL < count) {
      dst[idx0 + 1LL] = static_cast<T>(rad * sin(th));
    }
  }
}
"""
