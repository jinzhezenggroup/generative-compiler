"""Shared domain-agnostic 3D periodic lattice and CUDA/C++17 reduction preludes.

Used by sparse indexed stencil kernels (``tensor.indexed_kernel``), fused
map-reduce loop kernels (``tensor.fused_loop``), and tiled spatial interaction
emitters so generated C++17 / CUDA headers share a single zero-dependency ABI.
"""

from __future__ import annotations

import typing

PreludeTarget = typing.Literal["cuda", "hip", "cpp", "dual"]
DeviceGuardTarget = typing.Literal["cuda", "hip", "dual_gpu"]


def emit_gpu_header_includes(device_target: DeviceGuardTarget = "dual_gpu") -> str:
    """Emit standard GPU runtime ``#include`` directives for ``device_target``."""
    if device_target == "cuda":
        return "#ifdef __CUDACC__\n#include <cuda_runtime.h>\n#endif\n"
    if device_target == "hip":
        return "#ifdef __HIPCC__\n#include <hip/hip_runtime.h>\n#endif\n"
    if device_target == "dual_gpu":
        return (
            "#if defined(__HIPCC__)\n"
            "#include <hip/hip_runtime.h>\n"
            "#elif defined(__CUDACC__)\n"
            "#include <cuda_runtime.h>\n"
            "#endif\n"
        )
    raise ValueError(
        f"Unsupported device_target={device_target!r}; expected 'cuda', 'hip', or 'dual_gpu'"
    )


def gpu_guard_macro(device_target: DeviceGuardTarget = "dual_gpu") -> str:
    """Return the preprocessor ``#if`` guard line for ``device_target``."""
    if device_target == "cuda":
        return "#ifdef __CUDACC__"
    if device_target == "hip":
        return "#ifdef __HIPCC__"
    if device_target == "dual_gpu":
        return "#if defined(__CUDACC__) || defined(__HIPCC__)"
    raise ValueError(
        f"Unsupported device_target={device_target!r}; expected 'cuda', 'hip', or 'dual_gpu'"
    )


def emit_spatial_prelude(
    *,
    target: PreludeTarget = "dual",
    detail_namespace: str = "gc_spatial_detail",
    include_headers: bool = True,
) -> str:
    """Emit shared 3D periodic lattice math and warp/CTA reduction primitives.

    Parameters
    ----------
    target:
        - ``"cuda"``: CUDA compilation unit (unconditional ``__device__`` helpers).
        - ``"hip"``: AMD ROCm HIP compilation unit (unconditional ``__device__`` helpers).
        - ``"cpp"``: Pure host C++17 compilation unit (no GPU runtime headers).
        - ``"dual"``: Header-safe dual C++17 / CUDA / HIP prelude guarded by
          ``#if defined(__CUDACC__) || defined(__HIPCC__)``.
    detail_namespace:
        Internal namespace holding ``Lattice3D`` and reduction helpers.
    include_headers:
        Whether to emit ``#include <cmath>`` / ``<cstdint>`` and GPU runtime headers.
    """
    hdr = ""
    if include_headers:
        if target == "cuda":
            hdr = "#include <cuda_runtime.h>\n#include <cmath>\n#include <cstdint>\n\n"
        elif target == "hip":
            hdr = (
                "#include <hip/hip_runtime.h>\n#include <cmath>\n#include <cstdint>\n\n"
            )
        elif target == "cpp":
            hdr = "#include <cmath>\n#include <cstdint>\n\n"
        else:
            hdr = (
                "#include <cmath>\n"
                "#include <cstdint>\n"
                "#if defined(__HIPCC__)\n"
                "#include <hip/hip_runtime.h>\n"
                "#elif defined(__CUDACC__)\n"
                "#include <cuda_runtime.h>\n"
                "#endif\n\n"
            )

    if target == "cpp":
        hd_qual = "inline"
    elif target in ("cuda", "hip"):
        hd_qual = "__host__ __device__ __forceinline__"
    else:
        hd_qual = "GC_SPATIAL_HD"

    sqrt_fn = (
        "sqrt"
        if target in ("cuda", "hip")
        else ("std::sqrt" if target == "cpp" else "GC_SPATIAL_SQRT")
    )
    sqrt_macro = (
        "#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)\n"
        "#define GC_SPATIAL_SQRT sqrt\n"
        "#else\n"
        "#define GC_SPATIAL_SQRT std::sqrt\n"
        "#endif\n"
        if target == "dual"
        else ""
    )
    hd_macro = (
        "#if defined(__CUDACC__) || defined(__HIPCC__)\n"
        "#define GC_SPATIAL_HD __host__ __device__ __forceinline__\n"
        "#else\n"
        "#define GC_SPATIAL_HD inline\n"
        "#endif\n" + sqrt_macro + "\n"
        if target == "dual"
        else ""
    )
    hd_undef = (
        "\n#undef GC_SPATIAL_HD\n#undef GC_SPATIAL_SQRT\n" if target == "dual" else ""
    )

    rint_body = (
        """#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if (lat.periodic_mask & 1) s0 -= rint(s0);
    if (lat.periodic_mask & 2) s1 -= rint(s1);
    if (lat.periodic_mask & 4) s2 -= rint(s2);
#else
    if (lat.periodic_mask & 1) s0 -= std::nearbyint(s0);
    if (lat.periodic_mask & 2) s1 -= std::nearbyint(s1);
    if (lat.periodic_mask & 4) s2 -= std::nearbyint(s2);
#endif"""
        if target != "cpp"
        else """    if (lat.periodic_mask & 1) s0 -= std::nearbyint(s0);
    if (lat.periodic_mask & 2) s1 -= std::nearbyint(s1);
    if (lat.periodic_mask & 4) s2 -= std::nearbyint(s2);"""
    )

    ortho_rint_x = (
        """#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      if ((lat.periodic_mask & 1) && fabs(ddx) > 0.5 * lat.lx) ddx -= lat.lx * rint(ddx * lat.inv_lx);
      if ((lat.periodic_mask & 2) && fabs(ddy) > 0.5 * lat.ly) ddy -= lat.ly * rint(ddy * lat.inv_ly);
      if ((lat.periodic_mask & 4) && fabs(ddz) > 0.5 * lat.lz) ddz -= lat.lz * rint(ddz * lat.inv_lz);
#else
      if ((lat.periodic_mask & 1) && std::fabs(ddx) > 0.5 * lat.lx) ddx -= lat.lx * std::nearbyint(ddx * lat.inv_lx);
      if ((lat.periodic_mask & 2) && std::fabs(ddy) > 0.5 * lat.ly) ddy -= lat.ly * std::nearbyint(ddy * lat.inv_ly);
      if ((lat.periodic_mask & 4) && std::fabs(ddz) > 0.5 * lat.lz) ddz -= lat.lz * std::nearbyint(ddz * lat.inv_lz);
#endif"""
        if target != "cpp"
        else """      if ((lat.periodic_mask & 1) && std::fabs(ddx) > 0.5 * lat.lx) ddx -= lat.lx * std::nearbyint(ddx * lat.inv_lx);
      if ((lat.periodic_mask & 2) && std::fabs(ddy) > 0.5 * lat.ly) ddy -= lat.ly * std::nearbyint(ddy * lat.inv_ly);
      if ((lat.periodic_mask & 4) && std::fabs(ddz) > 0.5 * lat.lz) ddz -= lat.lz * std::nearbyint(ddz * lat.inv_lz);"""
    )

    cuda_helpers = """#if defined(__HIPCC__)
using gpu_stream_t = hipStream_t;
using gpu_error_t = hipError_t;
inline constexpr gpu_error_t kGpuSuccess = hipSuccess;
inline constexpr gpu_error_t kGpuInvalidValue = hipErrorInvalidValue;
inline gpu_error_t gpu_get_last_error() noexcept { return hipGetLastError(); }
#elif defined(__CUDACC__)
using gpu_stream_t = cudaStream_t;
using gpu_error_t = cudaError_t;
inline constexpr gpu_error_t kGpuSuccess = cudaSuccess;
inline constexpr gpu_error_t kGpuInvalidValue = cudaErrorInvalidValue;
inline gpu_error_t gpu_get_last_error() noexcept { return cudaGetLastError(); }
#endif

__device__ __forceinline__ void apply_dev_lattice_h12(
    Lattice3D& lat, const double* __restrict__ d_lattice_h12) {
  if (d_lattice_h12 != nullptr && lat.periodic_mask != 0) {
    lat.lx = d_lattice_h12[0]; lat.ly = d_lattice_h12[1]; lat.lz = d_lattice_h12[2];
    lat.xy = d_lattice_h12[3]; lat.xz = d_lattice_h12[4]; lat.yz = d_lattice_h12[5];
    lat.inv_lx = d_lattice_h12[6]; lat.inv_ly = d_lattice_h12[7]; lat.inv_lz = d_lattice_h12[8];
    lat.hinv_xy = d_lattice_h12[9]; lat.hinv_xz = d_lattice_h12[10]; lat.hinv_yz = d_lattice_h12[11];
    lat.is_skewed = (lat.xy != 0.0 || lat.xz != 0.0 || lat.yz != 0.0) ? 1 : 0;
    refresh_voronoi_radius(lat);
  }
}

__device__ __forceinline__ void atomic_add_real(float* addr, float val) {
  atomicAdd(addr, val);
}

__device__ __forceinline__ void atomic_add_real(double* addr, double val) {
#if defined(__HIP_DEVICE_COMPILE__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  auto* addr_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *addr_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(
        addr_ull, assumed,
        __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ __forceinline__ void atomic_max_pos_f64(double* addr, double val) {
  if (val <= 0.0) return;
  auto* addr_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *addr_ull;
  unsigned long long int v_ull = __double_as_longlong(val);
  while (v_ull > old) {
    unsigned long long int prev = atomicCAS(addr_ull, old, v_ull);
    if (prev == old) break;
    old = prev;
  }
}

__device__ __forceinline__ double shfl_down_f64(double v, int off) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __shfl_down(v, off);
#else
  return __shfl_down_sync(0xffffffffu, v, off);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_sync_width(
    unsigned mask, T val, int src_lane, int width) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)mask;
  return __shfl(val, src_lane, width);
#else
  return __shfl_sync(mask, val, src_lane, width);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync_width(
    unsigned mask, T val, int delta, int width) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)mask;
  return __shfl_down(val, delta, width);
#else
  return __shfl_down_sync(mask, val, delta, width);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_xor_sync_width(
    unsigned mask, T val, int lane_mask, int width) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)mask;
  return __shfl_xor(val, lane_mask, width);
#else
  return __shfl_xor_sync(mask, val, lane_mask, width);
#endif
}

__device__ __forceinline__ unsigned subwarp8_ballot(
    unsigned submask, int lane32, bool pred) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)submask;
  const uint64_t full = __ballot(pred);
  const int base = (static_cast<int>(threadIdx.x) & (warpSize - 1)) & ~7;
  return static_cast<unsigned>(((full >> base) & 0xFFull) << (lane32 & ~7));
#else
  (void)lane32;
  return __ballot_sync(submask, pred);
#endif
}

__device__ __forceinline__ bool subwarp8_any(
    unsigned submask, int lane32, bool pred) {
#if defined(__HIP_DEVICE_COMPILE__)
  return subwarp8_ballot(submask, lane32, pred) != 0u;
#else
  (void)lane32;
  return __any_sync(submask, pred) != 0;
#endif
}

__device__ __forceinline__ int subgroup_width() {
#if defined(__HIP_DEVICE_COMPILE__)
  return warpSize;
#else
  return 32;
#endif
}

__device__ __forceinline__ void reduce_scalar_warp(double v, double* __restrict__ out) {
  const int ws = subgroup_width();
  for (int off = ws >> 1; off > 0; off >>= 1) v += shfl_down_f64(v, off);
  if ((static_cast<int>(threadIdx.x) & (ws - 1)) == 0 && v != 0.0) atomic_add_real(out, v);
}

__device__ __forceinline__ void reduce_scalar_cta(double v, double* __restrict__ out) {
  const int ws = subgroup_width();
  for (int off = ws >> 1; off > 0; off >>= 1) v += shfl_down_f64(v, off);
  __shared__ double sm[32];
  const int lane = static_cast<int>(threadIdx.x) & (ws - 1);
  const int warp = static_cast<int>(threadIdx.x) / ws;
  const int nwarps = (static_cast<int>(blockDim.x) + ws - 1) / ws;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  if (warp == 0) {
    double s = (lane < nwarps) ? sm[lane] : 0.0;
    for (int off = ws >> 1; off > 0; off >>= 1) s += shfl_down_f64(s, off);
    if (lane == 0 && s != 0.0) atomic_add_real(out, s);
  }
}

__device__ __forceinline__ void reduce_sym_tensor6_cta(
    double t0, double t1, double t2, double t3, double t4, double t5,
    double* __restrict__ out6) {
  const int ws = subgroup_width();
  for (int off = ws >> 1; off > 0; off >>= 1) {
    t0 += shfl_down_f64(t0, off);
    t1 += shfl_down_f64(t1, off);
    t2 += shfl_down_f64(t2, off);
    t3 += shfl_down_f64(t3, off);
    t4 += shfl_down_f64(t4, off);
    t5 += shfl_down_f64(t5, off);
  }
  __shared__ double sm[32 * 6];
  const int lane = static_cast<int>(threadIdx.x) & (ws - 1);
  const int warp = static_cast<int>(threadIdx.x) / ws;
  const int nwarps = (static_cast<int>(blockDim.x) + ws - 1) / ws;
  if (lane == 0) {
    sm[warp * 6 + 0] = t0; sm[warp * 6 + 1] = t1; sm[warp * 6 + 2] = t2;
    sm[warp * 6 + 3] = t3; sm[warp * 6 + 4] = t4; sm[warp * 6 + 5] = t5;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    double sum = 0.0;
    for (int w = 0; w < nwarps; ++w) sum += sm[w * 6 + threadIdx.x];
    if (sum != 0.0) atomic_add_real(out6 + threadIdx.x, sum);
  }
}"""

    if target in ("cuda", "hip"):
        cuda_section = "\n" + cuda_helpers + "\n"
    elif target == "dual":
        cuda_section = (
            "\n#if defined(__CUDACC__) || defined(__HIPCC__)\n"
            + cuda_helpers
            + "\n#endif\n"
        )
    else:
        cuda_section = ""

    return f"""{hdr}{hd_macro}namespace {detail_namespace} {{

struct Lattice3D {{
  double lx, ly, lz, xy, xz, yz;
  double inv_lx, inv_ly, inv_lz, hinv_xy, hinv_xz, hinv_yz;
  double r_voronoi_sq;
  int32_t periodic_mask;
  int32_t is_skewed;
}};

{hd_qual} void refresh_voronoi_radius(Lattice3D& lat) noexcept {{
  if (lat.periodic_mask == 0) {{
    lat.r_voronoi_sq = 1e300;
    return;
  }}
  double h0 = lat.lx, h1 = lat.ly, h2 = lat.lz;
  if (lat.is_skewed) {{
    const double g0 = {sqrt_fn}(
        lat.inv_lx * lat.inv_lx + lat.hinv_xy * lat.hinv_xy + lat.hinv_xz * lat.hinv_xz);
    const double g1 = {sqrt_fn}(lat.inv_ly * lat.inv_ly + lat.hinv_yz * lat.hinv_yz);
    h0 = (g0 > 0.0) ? (1.0 / g0) : lat.lx;
    h1 = (g1 > 0.0) ? (1.0 / g1) : lat.ly;
  }}
  double h_min = 1e30;
  if ((lat.periodic_mask & 1) && h0 < h_min) h_min = h0;
  if ((lat.periodic_mask & 2) && h1 < h_min) h_min = h1;
  if ((lat.periodic_mask & 4) && h2 < h_min) h_min = h2;
  lat.r_voronoi_sq = (h_min < 1e29) ? (0.25 * h_min * h_min - 1e-12) : 1e300;
}}

{hd_qual} Lattice3D make_lattice(
    const double* h6,
    const double* hinv6,
    int32_t periodic_mask,
    bool has_dev_lattice = false) noexcept {{
  Lattice3D lat{{}};
  const bool has_host = (h6 != nullptr && hinv6 != nullptr);
  lat.periodic_mask = (has_host || has_dev_lattice) ? periodic_mask : 0;
  lat.r_voronoi_sq = 1e300;
  if (has_host && lat.periodic_mask != 0) {{
    lat.lx = h6[0]; lat.ly = h6[1]; lat.lz = h6[2];
    lat.xy = h6[3]; lat.xz = h6[4]; lat.yz = h6[5];
    lat.inv_lx = hinv6[0]; lat.inv_ly = hinv6[1]; lat.inv_lz = hinv6[2];
    lat.hinv_xy = hinv6[3]; lat.hinv_xz = hinv6[4]; lat.hinv_yz = hinv6[5];
    lat.is_skewed = (lat.xy != 0.0 || lat.xz != 0.0 || lat.yz != 0.0) ? 1 : 0;
    refresh_voronoi_radius(lat);
  }}
  return lat;
}}

{hd_qual} Lattice3D make_lattice_host(
    const double* h6,
    const double* hinv6,
    int32_t periodic_mask,
    const double* lattice_h12 = nullptr) noexcept {{
  const double* eff_h6 = (lattice_h12 != nullptr) ? lattice_h12 : h6;
  const double* eff_hinv6 = (lattice_h12 != nullptr) ? (lattice_h12 + 6) : hinv6;
  return make_lattice(eff_h6, eff_hinv6, periodic_mask, false);
}}

template <typename Real>
{hd_qual} void minimum_image_delta(
    double x0, double y0, double z0, double x1, double y1, double z1,
    const Lattice3D& lat, Real& dx, Real& dy, Real& dz) noexcept {{
  double ddx = x1 - x0, ddy = y1 - y0, ddz = z1 - z0;
  if (lat.periodic_mask != 0) {{
    if (!lat.is_skewed) {{
{ortho_rint_x}
    }} else {{
      double s0 = lat.inv_lx * ddx + lat.hinv_xy * ddy + lat.hinv_xz * ddz;
      double s1 = lat.inv_ly * ddy + lat.hinv_yz * ddz;
      double s2 = lat.inv_lz * ddz;
{rint_body}
      ddx = lat.lx * s0 + lat.xy * s1 + lat.xz * s2;
      ddy = lat.ly * s1 + lat.yz * s2;
      ddz = lat.lz * s2;
      // Exact Euclidean Voronoi reduction when outside the inscribed sphere
      // (ensures true shortest image on 60/120 deg hexagonal & sheared lattices).
      double best_r2 = ddx * ddx + ddy * ddy + ddz * ddz;
      if (best_r2 >= lat.r_voronoi_sq) {{
        const int ix_lim = (lat.periodic_mask & 1) ? 1 : 0;
        const int iy_lim = (lat.periodic_mask & 2) ? 1 : 0;
        const int iz_lim = (lat.periodic_mask & 4) ? 1 : 0;
        for (int pass = 0; pass < 2; ++pass) {{
          bool improved = false;
          const double cx = ddx, cy = ddy, cz = ddz;
          for (int iz = -iz_lim; iz <= iz_lim; ++iz) {{
            const double tz = static_cast<double>(iz);
            for (int iy = -iy_lim; iy <= iy_lim; ++iy) {{
              const double ty = static_cast<double>(iy);
              const double cand_y = cy + ty * lat.ly + tz * lat.yz;
              const double cand_z = cz + tz * lat.lz;
              const double yz2 = cand_y * cand_y + cand_z * cand_z;
              if (yz2 >= best_r2) continue;
              for (int ix = -ix_lim; ix <= ix_lim; ++ix) {{
                if (ix == 0 && iy == 0 && iz == 0) continue;
                const double cand_x = cx + static_cast<double>(ix) * lat.lx + ty * lat.xy + tz * lat.xz;
                const double r2 = cand_x * cand_x + yz2;
                if (r2 < best_r2 - 1e-14) {{
                  best_r2 = r2;
                  ddx = cand_x;
                  ddy = cand_y;
                  ddz = cand_z;
                  improved = true;
                }}
              }}
            }}
          }}
          if (!improved) break;
        }}
      }}
    }}
  }}
  dx = static_cast<Real>(ddx);
  dy = static_cast<Real>(ddy);
  dz = static_cast<Real>(ddz);
}}
{cuda_section}
}}  // namespace {detail_namespace}
{hd_undef}"""


__all__ = [
    "DeviceGuardTarget",
    "PreludeTarget",
    "emit_gpu_header_includes",
    "emit_spatial_prelude",
    "gpu_guard_macro",
]
