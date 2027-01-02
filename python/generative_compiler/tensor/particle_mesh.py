"""Domain-agnostic 3D cardinal B-spline particle-mesh (spread / spectral / gather) compiler.

Emits precision-parameterized CUDA and C++17 headers for smooth 3D periodic
particle-mesh interpolation and reciprocal-space spectral filtering — applicable
to particle-in-cell (PIC) plasma solvers, NFFT, immersed-boundary methods, and
periodic smooth-mesh electrostatics without hardcoding any physical constants:

1. **Order-4 Cardinal B-Spline Spread**: 4-lane warp-grouped strided scatter
   (eliminating intra-group L2 atomic contention while broadcasting FP64
   fractional-lattice coordinates across 4 lanes via ``__shfl_sync``).
2. **Reciprocal-Space Spectral Multiplier**: Builds optional cached real-to-complex
   multiplier tables ``G(k) = (prefactor / (V * |k|^2)) * B^2(k) * exp(-|k|^2 * decay)``
   and applies either cached force-only or full energy + 6-component symmetric
   spectral stress tensor convolution.
3. **Order-4 Cardinal B-Spline Gradient Gather**: 4-lane warp-grouped gather
   interpolating grid potentials and exact analytical B-spline spatial gradients
   with optional FP64 or FP32 output accumulation, plus arbitrary query-point
   value + gradient evaluation.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass

from generative_compiler.tensor._cuda_spatial_prelude import (
    DeviceGuardTarget,
    emit_gpu_header_includes,
    emit_spatial_prelude,
    gpu_guard_macro,
)

MeshPrecision = typing.Literal["fp64", "fp32"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _unique_precisions(
    precisions: typing.Sequence[MeshPrecision],
) -> tuple[MeshPrecision, ...]:
    """Deduplicate precisions while preserving order and Literal typing."""
    out: list[MeshPrecision] = []
    for prec in precisions:
        if prec not in out:
            out.append(prec)
    return tuple(out)


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid {label}: {name!r}")
    return name


@dataclass(frozen=True)
class ParticleMeshSpec:
    """Configuration for a compiled 3D cardinal B-spline particle-mesh suite."""

    name: str = "bspline4"
    order: typing.Literal[4] = 4
    precisions: tuple[MeshPrecision, ...] = ("fp64", "fp32")
    include_f32_grad_gather: bool = True
    include_query_eval: bool = True
    block_threads: int = 128

    def __post_init__(self) -> None:
        _validate_ident(self.name, "ParticleMeshSpec.name")
        if self.order != 4:
            raise ValueError(f"Only order=4 B-splines are supported, got {self.order}")
        if not self.precisions:
            raise ValueError("precisions must be non-empty")


def _emit_bspline4_helpers(*, ns: str) -> str:
    return f"""namespace {ns} {{

template <typename Real>
__host__ __device__ __forceinline__ void bspline4_weights_only(Real u, Real w[4]) noexcept {{
  const Real c_half = static_cast<Real>(0.5);
  const Real c_sixth = static_cast<Real>(1.0 / 6.0);
  const Real u2 = u * u;
  const Real u3 = u2 * u;
  const Real om = static_cast<Real>(1.0) - u;
  w[0] = c_sixth * u3;
  w[1] = c_sixth * (static_cast<Real>(1.0) + static_cast<Real>(3.0) * u + static_cast<Real>(3.0) * u2 - static_cast<Real>(3.0) * u3);
  w[2] = c_sixth * (static_cast<Real>(4.0) - static_cast<Real>(6.0) * u2 + static_cast<Real>(3.0) * u3);
  w[3] = c_sixth * (om * om * om);
  (void)c_half;
}}

template <typename Real>
__host__ __device__ __forceinline__ void bspline4_weights_and_derivs(
    Real u, Real w[4], Real dw[4]) noexcept {{
  const Real c_half = static_cast<Real>(0.5);
  const Real c_sixth = static_cast<Real>(1.0 / 6.0);
  const Real u2 = u * u;
  const Real u3 = u2 * u;
  const Real om = static_cast<Real>(1.0) - u;
  w[0] = c_sixth * u3;
  w[1] = c_sixth * (static_cast<Real>(1.0) + static_cast<Real>(3.0) * u + static_cast<Real>(3.0) * u2 - static_cast<Real>(3.0) * u3);
  w[2] = c_sixth * (static_cast<Real>(4.0) - static_cast<Real>(6.0) * u2 + static_cast<Real>(3.0) * u3);
  w[3] = c_sixth * (om * om * om);

  dw[0] = c_half * u2;
  dw[1] = c_half * (static_cast<Real>(1.0) + static_cast<Real>(2.0) * u - static_cast<Real>(3.0) * u2);
  dw[2] = static_cast<Real>(-2.0) * u + static_cast<Real>(1.5) * u2;
  dw[3] = -c_half * om * om;
}}

__host__ __device__ __forceinline__ void cart_to_unit_frac(
    double rx, double ry, double rz,
    const gc_spatial_detail::Lattice3D& lat,
    double& fx, double& fy, double& fz) noexcept {{
  if (!lat.is_skewed) {{
    fx = rx * lat.inv_lx;
    fy = ry * lat.inv_ly;
    fz = rz * lat.inv_lz;
  }} else {{
    fz = rz * lat.inv_lz;
    fy = ry * lat.inv_ly + lat.hinv_yz * rz;
    fx = rx * lat.inv_lx + lat.hinv_xy * ry + lat.hinv_xz * rz;
  }}
#ifdef __CUDA_ARCH__
  fx -= floor(fx); fy -= floor(fy); fz -= floor(fz);
#else
  fx -= std::floor(fx); fy -= std::floor(fy); fz -= std::floor(fz);
#endif
  if (fx >= 1.0) fx -= 1.0;
  if (fy >= 1.0) fy -= 1.0;
  if (fz >= 1.0) fz -= 1.0;
}}

}}  // namespace {ns}
"""


def _emit_spread_cuda(
    *, precision: MeshPrecision, prefix: str, bsp_ns: str, block_threads: int
) -> str:
    is_f32 = precision == "fp32"
    real_t = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    floor_fn = "floorf" if is_f32 else "floor"
    k_sym = f"{prefix}_spread_{precision}_kernel"
    return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_points,
    int32_t k0, int32_t k1, int32_t k2,
    gc_spatial_detail::Lattice3D lat,
    double ox, double oy, double oz,
    const double* __restrict__ d_lattice_h12,
    const double* __restrict__ d_origin3,
    const double* __restrict__ coords,
    const double* __restrict__ weights,
    {real_t}* __restrict__ grid_out) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  if (d_origin3 != nullptr) {{
    ox = d_origin3[0];
    oy = d_origin3[1];
    oz = d_origin3[2];
  }}
  const int32_t c = static_cast<int32_t>(threadIdx.x & 3);
  const int32_t i = static_cast<int32_t>(threadIdx.x >> 2) * static_cast<int32_t>(gridDim.x) +
                    static_cast<int32_t>(blockIdx.x);
  if (i >= n_points) return;
  const {real_t} wi = static_cast<{real_t}>(__ldg(weights + i));
  if (wi == 0.0{sfx}) return;

  const unsigned qmask = 0xFu << (threadIdx.x & 28);
  double fx_d = 0.0, fy_d = 0.0, fz_d = 0.0;
  if (c == 0) {{
    {bsp_ns}::cart_to_unit_frac(
        __ldg(coords + 3 * i + 0) - ox,
        __ldg(coords + 3 * i + 1) - oy,
        __ldg(coords + 3 * i + 2) - oz,
        lat, fx_d, fy_d, fz_d);
  }}
  fx_d = gc_spatial_detail::shfl_sync_width(qmask, fx_d, 0, 4);
  fy_d = gc_spatial_detail::shfl_sync_width(qmask, fy_d, 0, 4);
  fz_d = gc_spatial_detail::shfl_sync_width(qmask, fz_d, 0, 4);

  const {real_t} ux = static_cast<{real_t}>(fx_d) * static_cast<{real_t}>(k0);
  const {real_t} uy = static_cast<{real_t}>(fy_d) * static_cast<{real_t}>(k1);
  const {real_t} uz = static_cast<{real_t}>(fz_d) * static_cast<{real_t}>(k2);
  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>({floor_fn}(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>({floor_fn}(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>({floor_fn}(uz))));

  {real_t} mx[4], my[4], mz[4];
  {bsp_ns}::bspline4_weights_only(ux - static_cast<{real_t}>(g0x), mx);
  {bsp_ns}::bspline4_weights_only(uy - static_cast<{real_t}>(g0y), my);
  {bsp_ns}::bspline4_weights_only(uz - static_cast<{real_t}>(g0z), mz);

  int32_t nz = g0z - c;
  if (nz < 0) nz += k2;
  const {real_t} w_mz = wi * mz[c];

#pragma unroll
  for (int a = 0; a < 4; ++a) {{
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const int32_t x_base = nx * k1;
    const {real_t} w_mz_mx = w_mz * mx[a];
#pragma unroll
    for (int b = 0; b < 4; ++b) {{
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      gc_spatial_detail::atomic_add_real(grid_out + ((x_base + ny) * k2 + nz), w_mz_mx * my[b]);
    }}
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_spread_{precision}(
    int32_t n_points, int32_t k0, int32_t k1, int32_t k2,
    const double* h6, const double* hinv6, const double* origin3,
    const double* d_lattice_h12, const double* d_origin3,
    const double* coords, const double* weights, {real_t}* grid_out,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_points <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, d_lattice_h12 != nullptr);
  const double ox = origin3 != nullptr ? origin3[0] : 0.0;
  const double oy = origin3 != nullptr ? origin3[1] : 0.0;
  const double oz = origin3 != nullptr ? origin3[2] : 0.0;
  const int32_t p_per_blk = {block_threads // 4};
  const int32_t grid = (n_points + p_per_blk - 1) / p_per_blk;
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_points, k0, k1, k2, lat, ox, oy, oz, d_lattice_h12, d_origin3, coords, weights, grid_out);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""


def _emit_spectral_cuda(
    *, precision: MeshPrecision, prefix: str, block_threads: int
) -> str:
    is_f32 = precision == "fp32"
    real_t = "float" if is_f32 else "double"
    cplx_t = "float2" if is_f32 else "double2"
    sfx = "f" if is_f32 else ""
    exp_fn = "__expf" if is_f32 else "exp"
    fma_fn = "fmaf" if is_f32 else "fma"
    k_cache = f"{prefix}_build_spectral_cache_{precision}_kernel"
    k_mul = f"{prefix}_spectral_mul_cached_{precision}_kernel"
    k_conv = f"{prefix}_spectral_convolve_{precision}_kernel"
    return f"""static __global__ __launch_bounds__({block_threads}) void {k_cache}(
    int32_t k0, int32_t k1, int32_t k2,
    gc_spatial_detail::Lattice3D lat,
    {real_t} prefactor, {real_t} decay,
    const {real_t}* __restrict__ bm0,
    const {real_t}* __restrict__ bm1,
    const {real_t}* __restrict__ bm2,
    {real_t}* __restrict__ cache_out) {{
  const int32_t k2h = k2 / 2 + 1;
  const int32_t total = k0 * k1 * k2h;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int32_t m2 = idx % k2h;
  const int32_t tmp = idx / k2h;
  const int32_t m1 = tmp % k1;
  const int32_t m0 = tmp / k1;
  if (m0 == 0 && m1 == 0 && m2 == 0) {{
    cache_out[idx] = 0.0{sfx};
    return;
  }}
  const {real_t} fm0 = static_cast<{real_t}>((m0 <= k0 / 2) ? m0 : (m0 - k0));
  const {real_t} fm1 = static_cast<{real_t}>((m1 <= k1 / 2) ? m1 : (m1 - k1));
  const {real_t} fm2 = static_cast<{real_t}>(m2);
  const {real_t} two_pi = static_cast<{real_t}>(6.28318530717958647692);
  const {real_t} kx = two_pi * (static_cast<{real_t}>(lat.inv_lx) * fm0);
  const {real_t} ky = two_pi * (static_cast<{real_t}>(lat.hinv_xy) * fm0 + static_cast<{real_t}>(lat.inv_ly) * fm1);
  const {real_t} kz = two_pi * (static_cast<{real_t}>(lat.hinv_xz) * fm0 + static_cast<{real_t}>(lat.hinv_yz) * fm1 + static_cast<{real_t}>(lat.inv_lz) * fm2);
  const {real_t} k2_sq = {fma_fn}(kx, kx, {fma_fn}(ky, ky, kz * kz));
  const {real_t} vol = static_cast<{real_t}>(lat.lx * lat.ly * lat.lz);
  const {real_t} b2 = __ldg(bm0 + m0) * __ldg(bm1 + m1) * __ldg(bm2 + m2);
  cache_out[idx] = (prefactor / (vol * k2_sq)) * b2 * {exp_fn}(-k2_sq * decay);
}}

static __global__ __launch_bounds__({block_threads}) void {k_mul}(
    int32_t total,
    const {real_t}* __restrict__ cache_g,
    {cplx_t}* __restrict__ spectrum) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const {real_t} g = __ldg(cache_g + idx);
  {cplx_t} qh = spectrum[idx];
  qh.x *= g;
  qh.y *= g;
  spectrum[idx] = qh;
}}

static __global__ __launch_bounds__({block_threads}) void {k_conv}(
    int32_t k0, int32_t k1, int32_t k2,
    gc_spatial_detail::Lattice3D lat,
    const double* __restrict__ d_lattice_h12,
    {real_t} prefactor, {real_t} decay,
    const {real_t}* __restrict__ bm0,
    const {real_t}* __restrict__ bm1,
    const {real_t}* __restrict__ bm2,
    {cplx_t}* __restrict__ spectrum,
    double* __restrict__ out_val,
    double* __restrict__ out_sym6) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t k2h = k2 / 2 + 1;
  const int32_t total = k0 * k1 * k2h;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e_acc = 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;

  if (idx < total) {{
    const int32_t m2 = idx % k2h;
    const int32_t tmp = idx / k2h;
    const int32_t m1 = tmp % k1;
    const int32_t m0 = tmp / k1;
    if (m0 == 0 && m1 == 0 && m2 == 0) {{
      spectrum[idx].x = 0.0{sfx};
      spectrum[idx].y = 0.0{sfx};
    }} else {{
      const {real_t} fm0 = static_cast<{real_t}>((m0 <= k0 / 2) ? m0 : (m0 - k0));
      const {real_t} fm1 = static_cast<{real_t}>((m1 <= k1 / 2) ? m1 : (m1 - k1));
      const {real_t} fm2 = static_cast<{real_t}>(m2);
      const {real_t} two_pi = static_cast<{real_t}>(6.28318530717958647692);
      const {real_t} kx = two_pi * (static_cast<{real_t}>(lat.inv_lx) * fm0);
      const {real_t} ky = two_pi * (static_cast<{real_t}>(lat.hinv_xy) * fm0 + static_cast<{real_t}>(lat.inv_ly) * fm1);
      const {real_t} kz = two_pi * (static_cast<{real_t}>(lat.hinv_xz) * fm0 + static_cast<{real_t}>(lat.hinv_yz) * fm1 + static_cast<{real_t}>(lat.inv_lz) * fm2);
      const {real_t} k2_sq = {fma_fn}(kx, kx, {fma_fn}(ky, ky, kz * kz));
      const {real_t} vol = static_cast<{real_t}>(lat.lx * lat.ly * lat.lz);
      const {real_t} b2 = __ldg(bm0 + m0) * __ldg(bm1 + m1) * __ldg(bm2 + m2);
      const {real_t} g = (prefactor / (vol * k2_sq)) * b2 * {exp_fn}(-k2_sq * decay);
      {cplx_t} qh = spectrum[idx];
      spectrum[idx].x = qh.x * g;
      spectrum[idx].y = qh.y * g;

      if (out_val != nullptr || out_sym6 != nullptr) {{
        const {real_t} q2 = {fma_fn}(qh.x, qh.x, qh.y * qh.y);
        const {real_t} mult = (m2 > 0 && (2 * m2 < k2)) ? 2.0{sfx} : 1.0{sfx};
        const {real_t} em = 0.5{sfx} * mult * g * q2;
        e_acc = static_cast<double>(em);
        if (out_sym6 != nullptr) {{
          const {real_t} ck = 2.0{sfx} * (1.0{sfx} / k2_sq + decay);
          s0 = static_cast<double>(em * {fma_fn}(-ck * kx, kx, 1.0{sfx}));
          s1 = static_cast<double>(em * {fma_fn}(-ck * ky, ky, 1.0{sfx}));
          s2 = static_cast<double>(em * {fma_fn}(-ck * kz, kz, 1.0{sfx}));
          s3 = static_cast<double>(em * (-ck * kx * ky));
          s4 = static_cast<double>(em * (-ck * kx * kz));
          s5 = static_cast<double>(em * (-ck * ky * kz));
        }}
      }}
    }}
  }}
  if (out_val != nullptr) gc_spatial_detail::reduce_scalar_warp(e_acc, out_val);
  if (out_sym6 != nullptr) gc_spatial_detail::reduce_sym_tensor6_cta(s0, s1, s2, s3, s4, s5, out_sym6);
}}

inline gc_spatial_detail::gpu_error_t launch_build_spectral_cache_{precision}(
    int32_t k0, int32_t k1, int32_t k2,
    const double* h6, const double* hinv6,
    {real_t} prefactor, {real_t} decay,
    const {real_t}* bm0, const {real_t}* bm1, const {real_t}* bm2,
    {real_t}* cache_out, gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  const int32_t total = k0 * k1 * (k2 / 2 + 1);
  if (total <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, false);
  const int32_t grid = (total + {block_threads - 1}) / {block_threads};
  {k_cache}<<<grid, {block_threads}, 0, stream>>>(k0, k1, k2, lat, prefactor, decay, bm0, bm1, bm2, cache_out);
  return gc_spatial_detail::gpu_get_last_error();
}}

inline gc_spatial_detail::gpu_error_t launch_spectral_mul_cached_{precision}(
    int32_t total, const {real_t}* cache_g, void* spectrum_ptr,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (total <= 0) return gc_spatial_detail::kGpuSuccess;
  const int32_t grid = (total + {block_threads - 1}) / {block_threads};
  {k_mul}<<<grid, {block_threads}, 0, stream>>>(total, cache_g, static_cast<{cplx_t}*>(spectrum_ptr));
  return gc_spatial_detail::gpu_get_last_error();
}}

inline gc_spatial_detail::gpu_error_t launch_spectral_convolve_{precision}(
    int32_t k0, int32_t k1, int32_t k2,
    const double* h6, const double* hinv6, const double* d_lattice_h12,
    {real_t} prefactor, {real_t} decay,
    const {real_t}* bm0, const {real_t}* bm1, const {real_t}* bm2,
    void* spectrum_ptr, double* out_val, double* out_sym6,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  const int32_t total = k0 * k1 * (k2 / 2 + 1);
  if (total <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, d_lattice_h12 != nullptr);
  const int32_t grid = (total + {block_threads - 1}) / {block_threads};
  {k_conv}<<<grid, {block_threads}, 0, stream>>>(
      k0, k1, k2, lat, d_lattice_h12, prefactor, decay, bm0, bm1, bm2,
      static_cast<{cplx_t}*>(spectrum_ptr), out_val, out_sym6);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""


def _emit_gather_cuda(
    *,
    grid_prec: MeshPrecision,
    out_grad_t: typing.Literal["double", "float"],
    fn_suffix: str,
    prefix: str,
    bsp_ns: str,
    block_threads: int,
) -> str:
    is_f32 = grid_prec == "fp32"
    real_t = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    floor_fn = "floorf" if is_f32 else "floor"
    fma_fn = "fmaf" if is_f32 else "fma"
    k_sym = f"{prefix}_gather_grad_{fn_suffix}_kernel"
    zero_write = (
        """    if (c == 0) {
      out_grad[3 * i + 0] = 0.0f;
      out_grad[3 * i + 1] = 0.0f;
      out_grad[3 * i + 2] = 0.0f;
    }"""
        if out_grad_t == "float"
        else ""
    )
    out_write = (
        """      out_grad[3 * i + 0] = static_cast<float>(gx);
      out_grad[3 * i + 1] = static_cast<float>(gy);
      out_grad[3 * i + 2] = static_cast<float>(gz);"""
        if out_grad_t == "float"
        else """      out_grad[3 * i + 0] += static_cast<double>(gx);
      out_grad[3 * i + 1] += static_cast<double>(gy);
      out_grad[3 * i + 2] += static_cast<double>(gz);"""
    )
    return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_points,
    int32_t k0, int32_t k1, int32_t k2,
    gc_spatial_detail::Lattice3D lat,
    double ox, double oy, double oz,
    const double* __restrict__ d_lattice_h12,
    const double* __restrict__ d_origin3,
    const double* __restrict__ coords,
    const double* __restrict__ weights,
    const {real_t}* __restrict__ field_grid,
    {out_grad_t}* __restrict__ out_grad) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  if (d_origin3 != nullptr) {{
    ox = d_origin3[0];
    oy = d_origin3[1];
    oz = d_origin3[2];
  }}
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t i = tid >> 2;
  if (i >= n_points) return;
  const int32_t c = tid & 3;
  const {real_t} wi = static_cast<{real_t}>(__ldg(weights + i));
  if (wi == 0.0{sfx}) {{
{zero_write}
    return;
  }}

  const unsigned qmask = 0xFu << (threadIdx.x & 28);
  double fx_d = 0.0, fy_d = 0.0, fz_d = 0.0;
  if (c == 0) {{
    {bsp_ns}::cart_to_unit_frac(
        __ldg(coords + 3 * i + 0) - ox,
        __ldg(coords + 3 * i + 1) - oy,
        __ldg(coords + 3 * i + 2) - oz,
        lat, fx_d, fy_d, fz_d);
  }}
  fx_d = gc_spatial_detail::shfl_sync_width(qmask, fx_d, 0, 4);
  fy_d = gc_spatial_detail::shfl_sync_width(qmask, fy_d, 0, 4);
  fz_d = gc_spatial_detail::shfl_sync_width(qmask, fz_d, 0, 4);

  const {real_t} ux = static_cast<{real_t}>(fx_d) * static_cast<{real_t}>(k0);
  const {real_t} uy = static_cast<{real_t}>(fy_d) * static_cast<{real_t}>(k1);
  const {real_t} uz = static_cast<{real_t}>(fz_d) * static_cast<{real_t}>(k2);
  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>({floor_fn}(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>({floor_fn}(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>({floor_fn}(uz))));

  {real_t} mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  {bsp_ns}::bspline4_weights_and_derivs(ux - static_cast<{real_t}>(g0x), mx, dmx);
  {bsp_ns}::bspline4_weights_and_derivs(uy - static_cast<{real_t}>(g0y), my, dmy);
  {bsp_ns}::bspline4_weights_and_derivs(uz - static_cast<{real_t}>(g0z), mz, dmz);

  int32_t nz = g0z - c;
  if (nz < 0) nz += k2;
  const {real_t} mzc = mz[c];
  const {real_t} dmzc = dmz[c];

  {real_t} gs0 = 0.0{sfx}, gs1 = 0.0{sfx}, gs2 = 0.0{sfx};
#pragma unroll
  for (int a = 0; a < 4; ++a) {{
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const int32_t x_base = nx * k1;
    const {real_t} mxa = mx[a];
    const {real_t} dmxa = dmx[a];
    {real_t} r_val = 0.0{sfx}, r_dy = 0.0{sfx};
#pragma unroll
    for (int b = 0; b < 4; ++b) {{
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const {real_t} phi = __ldg(field_grid + ((x_base + ny) * k2 + nz));
      r_val = {fma_fn}(my[b], phi, r_val);
      r_dy = {fma_fn}(dmy[b], phi, r_dy);
    }}
    gs0 = {fma_fn}(dmxa * mzc, r_val, gs0);
    gs1 = {fma_fn}(mxa * mzc, r_dy, gs1);
    gs2 = {fma_fn}(mxa * dmzc, r_val, gs2);
  }}

  gs0 += gc_spatial_detail::shfl_down_sync_width(qmask, gs0, 2, 4);
  gs1 += gc_spatial_detail::shfl_down_sync_width(qmask, gs1, 2, 4);
  gs2 += gc_spatial_detail::shfl_down_sync_width(qmask, gs2, 2, 4);
  gs0 += gc_spatial_detail::shfl_down_sync_width(qmask, gs0, 1, 4);
  gs1 += gc_spatial_detail::shfl_down_sync_width(qmask, gs1, 1, 4);
  gs2 += gc_spatial_detail::shfl_down_sync_width(qmask, gs2, 1, 4);

  if (c == 0) {{
    const {real_t} f0 = -wi * static_cast<{real_t}>(k0) * gs0;
    const {real_t} f1 = -wi * static_cast<{real_t}>(k1) * gs1;
    const {real_t} f2 = -wi * static_cast<{real_t}>(k2) * gs2;
    const {real_t} gx = static_cast<{real_t}>(lat.inv_lx) * f0;
    const {real_t} gy = static_cast<{real_t}>(lat.hinv_xy) * f0 + static_cast<{real_t}>(lat.inv_ly) * f1;
    const {real_t} gz = static_cast<{real_t}>(lat.hinv_xz) * f0 + static_cast<{real_t}>(lat.hinv_yz) * f1 + static_cast<{real_t}>(lat.inv_lz) * f2;
{out_write}
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_gather_grad_{fn_suffix}(
    int32_t n_points, int32_t k0, int32_t k1, int32_t k2,
    const double* h6, const double* hinv6, const double* origin3,
    const double* d_lattice_h12, const double* d_origin3,
    const double* coords, const double* weights,
    const {real_t}* field_grid, {out_grad_t}* out_grad,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_points <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, d_lattice_h12 != nullptr);
  const double ox = origin3 != nullptr ? origin3[0] : 0.0;
  const double oy = origin3 != nullptr ? origin3[1] : 0.0;
  const double oz = origin3 != nullptr ? origin3[2] : 0.0;
  const int32_t total_lanes = n_points * 4;
  const int32_t grid = (total_lanes + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_points, k0, k1, k2, lat, ox, oy, oz, d_lattice_h12, d_origin3, coords, weights, field_grid, out_grad);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""


def _emit_query_eval_cuda(*, prefix: str, bsp_ns: str, block_threads: int) -> str:
    k_sym = f"{prefix}_eval_field_and_grad_fp64_kernel"
    return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_queries,
    int32_t k0, int32_t k1, int32_t k2,
    gc_spatial_detail::Lattice3D lat,
    double ox, double oy, double oz,
    const double* __restrict__ query_coords,
    const double* __restrict__ field_grid,
    double* __restrict__ out_phi,
    double* __restrict__ out_neg_grad3) {{
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_queries) return;
  double fx, fy, fz;
  {bsp_ns}::cart_to_unit_frac(
      query_coords[3 * i + 0] - ox,
      query_coords[3 * i + 1] - oy,
      query_coords[3 * i + 2] - oz,
      lat, fx, fy, fz);
  const double ux = fx * static_cast<double>(k0);
  const double uy = fy * static_cast<double>(k1);
  const double uz = fz * static_cast<double>(k2);
  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floor(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floor(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floor(uz))));

  double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  {bsp_ns}::bspline4_weights_and_derivs(ux - static_cast<double>(g0x), mx, dmx);
  {bsp_ns}::bspline4_weights_and_derivs(uy - static_cast<double>(g0y), my, dmy);
  {bsp_ns}::bspline4_weights_and_derivs(uz - static_cast<double>(g0z), mz, dmz);

  double phi_val = 0.0, gs0 = 0.0, gs1 = 0.0, gs2 = 0.0;
#pragma unroll
  for (int a = 0; a < 4; ++a) {{
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const int32_t x_base = nx * k1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {{
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const int32_t xy_base = (x_base + ny) * k2;
      const double mxa_myb = mx[a] * my[b];
      const double dmxa_myb = dmx[a] * my[b];
      const double mxa_dmyb = mx[a] * dmy[b];
#pragma unroll
      for (int c = 0; c < 4; ++c) {{
        int32_t nz = g0z - c;
        if (nz < 0) nz += k2;
        const double pv = field_grid[xy_base + nz];
        phi_val += mxa_myb * mz[c] * pv;
        gs0 += dmxa_myb * mz[c] * pv;
        gs1 += mxa_dmyb * mz[c] * pv;
        gs2 += mxa_myb * dmz[c] * pv;
      }}
    }}
  }}
  if (out_phi != nullptr) out_phi[i] = phi_val;
  if (out_neg_grad3 != nullptr) {{
    const double f0 = -static_cast<double>(k0) * gs0;
    const double f1 = -static_cast<double>(k1) * gs1;
    const double f2 = -static_cast<double>(k2) * gs2;
    out_neg_grad3[3 * i + 0] = lat.inv_lx * f0;
    out_neg_grad3[3 * i + 1] = lat.hinv_xy * f0 + lat.inv_ly * f1;
    out_neg_grad3[3 * i + 2] = lat.hinv_xz * f0 + lat.hinv_yz * f1 + lat.inv_lz * f2;
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_eval_field_and_grad_fp64(
    int32_t n_queries, int32_t k0, int32_t k1, int32_t k2,
    const double* h6, const double* hinv6, const double* origin3,
    const double* query_coords, const double* field_grid,
    double* out_phi, double* out_neg_grad3,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_queries <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, false);
  const double ox = origin3 != nullptr ? origin3[0] : 0.0;
  const double oy = origin3 != nullptr ? origin3[1] : 0.0;
  const double oz = origin3 != nullptr ? origin3[2] : 0.0;
  const int32_t grid = (n_queries + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_queries, k0, k1, k2, lat, ox, oy, oz, query_coords, field_grid, out_phi, out_neg_grad3);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""


def emit_particle_mesh_header(
    spec: ParticleMeshSpec | None = None,
    *,
    namespace: str = "gc_pm",
    symbol_prefix: str = "gc_pm",
    device_target: DeviceGuardTarget = "dual_gpu",
) -> str:
    """Emit a self-contained dual C++17 / CUDA / HIP header for 3D B-spline particle-mesh ops."""
    cfg = spec if spec is not None else ParticleMeshSpec()
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))

    prelude = emit_spatial_prelude(
        target="dual", detail_namespace="gc_spatial_detail", include_headers=False
    )
    bsp_ns = "gc_bspline_detail"
    bsp_helpers = _emit_bspline4_helpers(ns=bsp_ns)

    cuda_parts: list[str] = []
    for prec in _unique_precisions(cfg.precisions):
        cuda_parts.append(
            _emit_spread_cuda(
                precision=prec,
                prefix=symbol_prefix,
                bsp_ns=bsp_ns,
                block_threads=cfg.block_threads,
            )
        )
        cuda_parts.append(
            _emit_spectral_cuda(
                precision=prec,
                prefix=symbol_prefix,
                block_threads=cfg.block_threads,
            )
        )
        cuda_parts.append(
            _emit_gather_cuda(
                grid_prec=prec,
                out_grad_t="double",
                fn_suffix=f"{prec}_to_fp64",
                prefix=symbol_prefix,
                bsp_ns=bsp_ns,
                block_threads=cfg.block_threads,
            )
        )
        if prec == "fp32" and cfg.include_f32_grad_gather:
            cuda_parts.append(
                _emit_gather_cuda(
                    grid_prec="fp32",
                    out_grad_t="float",
                    fn_suffix="fp32_to_fp32",
                    prefix=symbol_prefix,
                    bsp_ns=bsp_ns,
                    block_threads=cfg.block_threads,
                )
            )
    if cfg.include_query_eval:
        cuda_parts.append(
            _emit_query_eval_cuda(
                prefix=symbol_prefix,
                bsp_ns=bsp_ns,
                block_threads=cfg.block_threads,
            )
        )

    gpu_inc = emit_gpu_header_includes(device_target)
    gpu_guard = gpu_guard_macro(device_target)
    return (
        "// AUTO-GENERATED BY generative-compiler (tensor.particle_mesh)\n"
        "// Domain-agnostic 3D cardinal B-spline particle-mesh CUDA/HIP/C++17 kernels.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        f"{gpu_inc}\n"
        f"{ns_open}\n\n"
        f"{prelude}\n"
        f"{gpu_guard}\n"
        f"{bsp_helpers}\n" + "\n".join(cuda_parts) + "\n#endif\n\n"
        f"{ns_close}\n"
    )


__all__ = [
    "MeshPrecision",
    "ParticleMeshSpec",
    "emit_particle_mesh_header",
]
