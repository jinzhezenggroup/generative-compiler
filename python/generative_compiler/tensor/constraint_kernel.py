"""Domain-agnostic 3D holonomic distance constraint projection compiler.

Emits precision-parameterized CUDA and C++17 headers for exact and iterative
holonomic distance constraints over periodic 3D lattices (applicable to rigid
multibody mechanics, articulated robotics chains, spring-rod meshes, and
constrained molecular topologies without hardcoding any domain constants):

1. **Analytical 3-Vertex Rigid Isosceles Triangle Projection** (closed-form
   position projection via trig-free algebraic rotation + exact 3x3 tangent-space
   velocity projection), in both ``fp64`` and ``fp32_local_frame`` (relative-origin
   FP32 local geometry with FP64 coordinate updates), with optional fused
   vertex-0 drift-flag check and 6-component constraint stress tensor.
2. **Sparse Distance-Graph Cluster Projection** (zero-stack-spill closed-form
   1-edge and 2-edge star Newton fast paths + general Gauss-Seidel fallback for
   position and velocity projection), in both ``fp64`` and ``fp32_local_frame``.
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

ConstraintPrecision = typing.Literal["fp64", "fp32_local_frame"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _unique_precisions(
    precisions: typing.Sequence[ConstraintPrecision],
) -> tuple[ConstraintPrecision, ...]:
    """Deduplicate precisions while preserving order and Literal typing."""
    out: list[ConstraintPrecision] = []
    for prec in precisions:
        if prec not in out:
            out.append(prec)
    return tuple(out)


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid {label}: {name!r}")
    return name


@dataclass(frozen=True)
class ConstraintSuiteSpec:
    """Configuration for compiled holonomic distance constraint projectors."""

    precisions: tuple[ConstraintPrecision, ...] = ("fp64", "fp32_local_frame")
    block_threads: int = 128

    def __post_init__(self) -> None:
        if not self.precisions:
            raise ValueError("precisions must be non-empty")


def _emit_rigid_triangle_pos(
    *,
    prec: ConstraintPrecision,
    target: typing.Literal["cuda", "cpp"],
    prefix: str,
    block_threads: int,
) -> str:
    is_cuda = target == "cuda"
    is_f32 = prec == "fp32_local_frame"
    real_t = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    ns = "" if is_cuda else "std::"
    fmax = f"{ns}fmax{sfx}" if is_cuda else "std::fmax"
    fmin = f"{ns}fmin{sfx}" if is_cuda else "std::fmin"
    sqrt_fn = f"{ns}sqrt{sfx}" if is_cuda else "std::sqrt"
    rsqrt_expr = (
        (lambda e: f"rsqrtf({e})" if is_f32 else f"rsqrt({e})")
        if is_cuda
        else (lambda e: f"(1.0{sfx} / std::sqrt({e}))")
    )
    eps_h = "1e-18f" if is_f32 else "1e-24"
    eps_r = "1e-24f" if is_f32 else "1e-30"
    eps_sin = "1e-6f" if is_f32 else "1e-15"
    cast_d = (lambda x: f"static_cast<double>({x})") if is_f32 else (lambda x: x)

    def ldg(ptr: str, idx: str) -> str:
        return f"__ldg({ptr} + {idx})" if (is_cuda and is_f32) else f"{ptr}[{idx}]"

    def ldg_r(ptr: str, idx: str) -> str:
        raw = ldg(ptr, idx)
        return f"static_cast<float>({raw})" if is_f32 else raw

    drift_block = f"""    if (drift_flag_out != nullptr && coords_ref != nullptr) {{
      const double d0x = (ox0 + {cast_d("dox + dxo")}) - {ldg("coords_ref", "3 * i0 + 0")};
      const double d0y = (oy0 + {cast_d("doy + dyo")}) - {ldg("coords_ref", "3 * i0 + 1")};
      const double d0z = (oz0 + {cast_d("doz + dzo")}) - {ldg("coords_ref", "3 * i0 + 2")};
      if (d0x * d0x + d0y * d0y + d0z * d0z > drift_thresh_sq) {{
        {"atomicOr(drift_flag_out, drift_flag_bit);" if is_cuda else "*drift_flag_out |= drift_flag_bit;"}
      }}
    }}"""

    core = f"""    const int32_t i0 = {ldg("tri_indices", "3 * s + 0")};
    const int32_t i1 = {ldg("tri_indices", "3 * s + 1")};
    const int32_t i2 = {ldg("tri_indices", "3 * s + 2")};
    const {real_t} d_leg = {ldg_r("tri_lengths", "2 * s + 0")};
    const {real_t} d_base = {ldg_r("tri_lengths", "2 * s + 1")};

    const {real_t} m0 = {ldg_r("masses", "i0")};
    const {real_t} m1 = {ldg_r("masses", "i1")};
    const {real_t} inv_mtot = 1.0{sfx} / (m0 + 2.0{sfx} * m1);
    const {real_t} rc = 0.5{sfx} * d_base;
    const {real_t} h = {sqrt_fn}({fmax}(d_leg * d_leg - rc * rc, {eps_h}));
    const {real_t} ra = (2.0{sfx} * m1 * inv_mtot) * h;
    const {real_t} rb = (m0 * inv_mtot) * h;

    const double ox0 = {ldg("coords_prev", "3 * i0 + 0")};
    const double oy0 = {ldg("coords_prev", "3 * i0 + 1")};
    const double oz0 = {ldg("coords_prev", "3 * i0 + 2")};

    {real_t} d1x0, d1y0, d1z0, d2x0, d2y0, d2z0;
    gc_spatial_detail::minimum_image_delta(
        ox0, oy0, oz0, {ldg("coords_prev", "3 * i1 + 0")}, {ldg("coords_prev", "3 * i1 + 1")}, {ldg("coords_prev", "3 * i1 + 2")},
        lat, d1x0, d1y0, d1z0);
    gc_spatial_detail::minimum_image_delta(
        ox0, oy0, oz0, {ldg("coords_prev", "3 * i2 + 0")}, {ldg("coords_prev", "3 * i2 + 1")}, {ldg("coords_prev", "3 * i2 + 2")},
        lat, d2x0, d2y0, d2z0);

    {real_t} dox, doy, doz, dh1x, dh1y, dh1z, dh2x, dh2y, dh2z;
    gc_spatial_detail::minimum_image_delta(
        ox0, oy0, oz0, coords[3 * i0 + 0], coords[3 * i0 + 1], coords[3 * i0 + 2],
        lat, dox, doy, doz);
    gc_spatial_detail::minimum_image_delta(
        ox0, oy0, oz0, coords[3 * i1 + 0], coords[3 * i1 + 1], coords[3 * i1 + 2],
        lat, dh1x, dh1y, dh1z);
    gc_spatial_detail::minimum_image_delta(
        ox0, oy0, oz0, coords[3 * i2 + 0], coords[3 * i2 + 1], coords[3 * i2 + 2],
        lat, dh2x, dh2y, dh2z);

    // Work strictly in relative coordinates around vertex-0 pre-step origin (zero box-origin cancellation).
    const {real_t} cm0x = (m1 * (d1x0 + d2x0)) * inv_mtot;
    const {real_t} cm0y = (m1 * (d1y0 + d2y0)) * inv_mtot;
    const {real_t} cm0z = (m1 * (d1z0 + d2z0)) * inv_mtot;

    const {real_t} cmpx = (m0 * dox + m1 * (dh1x + dh2x)) * inv_mtot;
    const {real_t} cmpy = (m0 * doy + m1 * (dh1y + dh2y)) * inv_mtot;
    const {real_t} cmpz = (m0 * doz + m1 * (dh1z + dh2z)) * inv_mtot;

    const {real_t} a0x = -cm0x, a0y = -cm0y, a0z = -cm0z;
    const {real_t} b0x = d1x0 - cm0x, b0y = d1y0 - cm0y, b0z = d1z0 - cm0z;
    const {real_t} c0x = d2x0 - cm0x, c0y = d2y0 - cm0y, c0z = d2z0 - cm0z;

    const {real_t} apx = dox - cmpx, apy = doy - cmpy, apz = doz - cmpz;
    const {real_t} bpx = dh1x - cmpx, bpy = dh1y - cmpy, bpz = dh1z - cmpz;
    const {real_t} cpx = dh2x - cmpx, cpy = dh2y - cmpy, cpz = dh2z - cmpz;

    {real_t} ezx = d1y0 * d2z0 - d1z0 * d2y0;
    {real_t} ezy = d1z0 * d2x0 - d1x0 * d2z0;
    {real_t} ezz = d1x0 * d2y0 - d1y0 * d2x0;
    const {real_t} inv_ez = {rsqrt_expr(f"{fmax}(ezx * ezx + ezy * ezy + ezz * ezz, {eps_r})")};
    ezx *= inv_ez; ezy *= inv_ez; ezz *= inv_ez;

    const {real_t} a_dot_ez = a0x * ezx + a0y * ezy + a0z * ezz;
    {real_t} eyx = a0x - a_dot_ez * ezx;
    {real_t} eyy = a0y - a_dot_ez * ezy;
    {real_t} eyz = a0z - a_dot_ez * ezz;
    const {real_t} inv_ey = {rsqrt_expr(f"{fmax}(eyx * eyx + eyy * eyy + eyz * eyz, {eps_r})")};
    eyx *= inv_ey; eyy *= inv_ey; eyz *= inv_ey;

    const {real_t} exx = eyy * ezz - eyz * ezy;
    const {real_t} exy = eyz * ezx - eyx * ezz;
    const {real_t} exz = eyx * ezy - eyy * ezx;

    const {real_t} x00 = a0x * exx + a0y * exy + a0z * exz;
    const {real_t} y00 = a0x * eyx + a0y * eyy + a0z * eyz;
    const {real_t} x10 = b0x * exx + b0y * exy + b0z * exz;
    const {real_t} y10 = b0x * eyx + b0y * eyy + b0z * eyz;
    const {real_t} x20 = c0x * exx + c0y * exy + c0z * exz;
    const {real_t} y20 = c0x * eyx + c0y * eyy + c0z * eyz;

    const {real_t} xop = apx * exx + apy * exy + apz * exz;
    const {real_t} yop = apx * eyx + apy * eyy + apz * eyz;
    const {real_t} zop = apx * ezx + apy * ezy + apz * ezz;
    const {real_t} x1p = bpx * exx + bpy * exy + bpz * exz;
    const {real_t} y1p = bpx * eyx + bpy * eyy + bpz * eyz;
    const {real_t} z1p = bpx * ezx + bpy * ezy + bpz * ezz;
    const {real_t} x2p = cpx * exx + cpy * exy + cpz * exz;
    const {real_t} y2p = cpx * eyx + cpy * eyy + cpz * eyz;
    const {real_t} z2p = cpx * ezx + cpy * ezy + cpz * ezz;

    const {real_t} sin_psi = {fmin}(1.0{sfx} - {eps_sin}, {fmax}(-1.0{sfx} + {eps_sin}, (z1p - z2p) / (2.0{sfx} * rc)));
    const {real_t} cos_psi = {sqrt_fn}({fmax}(0.0{sfx}, 1.0{sfx} - sin_psi * sin_psi));
    const {real_t} sin_phi = {fmin}(1.0{sfx} - {eps_sin}, {fmax}(-1.0{sfx} + {eps_sin}, zop / (ra * cos_psi)));
    const {real_t} cos_phi = {sqrt_fn}({fmax}(0.0{sfx}, 1.0{sfx} - sin_phi * sin_phi));

    const {real_t} u0 = ra * sin_phi * sin_psi, v0 = ra * cos_phi, z0 = ra * sin_phi * cos_psi;
    const {real_t} u1 = -rc * cos_psi - rb * sin_phi * sin_psi, v1 = -rb * cos_phi, z1 = rc * sin_psi - rb * sin_phi * cos_psi;
    const {real_t} u2 = rc * cos_psi - rb * sin_phi * sin_psi, v2 = -rb * cos_phi, z2 = -rc * sin_psi - rb * sin_phi * cos_psi;

    const {real_t} alpha_c = m0 * (x00 * u0 + y00 * v0) + m1 * (x10 * u1 + y10 * v1 + x20 * u2 + y20 * v2);
    const {real_t} beta_c = m0 * (x00 * v0 - y00 * u0) + m1 * (x10 * v1 - y10 * u1 + x20 * v2 - y20 * u2);
    const {real_t} gamma_c = m0 * (x00 * yop - y00 * xop) + m1 * (x10 * y1p - y10 * x1p + x20 * y2p - y20 * x2p);
    const {real_t} inv_rab = {rsqrt_expr(f"{fmax}(alpha_c * alpha_c + beta_c * beta_c, {eps_r})")};
    const {real_t} sin_a = {fmin}(1.0{sfx}, {fmax}(-1.0{sfx}, gamma_c * inv_rab));
    const {real_t} cos_a = {sqrt_fn}({fmax}(0.0{sfx}, 1.0{sfx} - sin_a * sin_a));
    const {real_t} cos_b = alpha_c * inv_rab;
    const {real_t} sin_b = beta_c * inv_rab;
    const {real_t} ct = cos_a * cos_b + sin_a * sin_b;
    const {real_t} st = sin_a * cos_b - cos_a * sin_b;

    const {real_t} x0n = u0 * ct - v0 * st, y0n = u0 * st + v0 * ct;
    const {real_t} x1n = u1 * ct - v1 * st, y1n = u1 * st + v1 * ct;
    const {real_t} x2n = u2 * ct - v2 * st, y2n = u2 * st + v2 * ct;

    const {real_t} dxo = (cmpx + x0n * exx + y0n * eyx + z0 * ezx) - dox;
    const {real_t} dyo = (cmpy + x0n * exy + y0n * eyy + z0 * ezy) - doy;
    const {real_t} dzo = (cmpz + x0n * exz + y0n * eyz + z0 * ezz) - doz;

    const {real_t} dx1 = (cmpx + x1n * exx + y1n * eyx + z1 * ezx) - dh1x;
    const {real_t} dy1 = (cmpy + x1n * exy + y1n * eyy + z1 * ezy) - dh1y;
    const {real_t} dz1 = (cmpz + x1n * exz + y1n * eyz + z1 * ezz) - dh1z;

    const {real_t} dx2 = (cmpx + x2n * exx + y2n * eyx + z2 * ezx) - dh2x;
    const {real_t} dy2 = (cmpy + x2n * exy + y2n * eyy + z2 * ezy) - dh2y;
    const {real_t} dz2 = (cmpz + x2n * exz + y2n * eyz + z2 * ezz) - dh2z;

    coords[3 * i0 + 0] += {cast_d("dxo")}; coords[3 * i0 + 1] += {cast_d("dyo")}; coords[3 * i0 + 2] += {cast_d("dzo")};
    coords[3 * i1 + 0] += {cast_d("dx1")}; coords[3 * i1 + 1] += {cast_d("dy1")}; coords[3 * i1 + 2] += {cast_d("dz1")};
    coords[3 * i2 + 0] += {cast_d("dx2")}; coords[3 * i2 + 1] += {cast_d("dy2")}; coords[3 * i2 + 2] += {cast_d("dz2")};

{drift_block}

    if (update_vel && dt > 0.0) {{
      const double inv_dt = 1.0 / dt;
      vels[3 * i0 + 0] += {cast_d("dxo")} * inv_dt; vels[3 * i0 + 1] += {cast_d("dyo")} * inv_dt; vels[3 * i0 + 2] += {cast_d("dzo")} * inv_dt;
      vels[3 * i1 + 0] += {cast_d("dx1")} * inv_dt; vels[3 * i1 + 1] += {cast_d("dy1")} * inv_dt; vels[3 * i1 + 2] += {cast_d("dz1")} * inv_dt;
      vels[3 * i2 + 0] += {cast_d("dx2")} * inv_dt; vels[3 * i2 + 1] += {cast_d("dy2")} * inv_dt; vels[3 * i2 + 2] += {cast_d("dz2")} * inv_dt;

      if (stress6_out != nullptr) {{
        const double fscale = stress_prefactor / (dt * dt);
        const double f0x = fscale * {cast_d("m0 * dxo")}, f0y = fscale * {cast_d("m0 * dyo")}, f0z = fscale * {cast_d("m0 * dzo")};
        const double f1x = fscale * {cast_d("m1 * dx1")}, f1y = fscale * {cast_d("m1 * dy1")}, f1z = fscale * {cast_d("m1 * dz1")};
        const double f2x = fscale * {cast_d("m1 * dx2")}, f2y = fscale * {cast_d("m1 * dy2")}, f2z = fscale * {cast_d("m1 * dz2")};
        s0 = {cast_d("a0x")} * f0x + {cast_d("b0x")} * f1x + {cast_d("c0x")} * f2x;
        s1 = {cast_d("a0y")} * f0y + {cast_d("b0y")} * f1y + {cast_d("c0y")} * f2y;
        s2 = {cast_d("a0z")} * f0z + {cast_d("b0z")} * f1z + {cast_d("c0z")} * f2z;
        s3 = {cast_d("a0x")} * f0y + {cast_d("b0x")} * f1y + {cast_d("c0x")} * f2y;
        s4 = {cast_d("a0x")} * f0z + {cast_d("b0x")} * f1z + {cast_d("c0x")} * f2z;
        s5 = {cast_d("a0y")} * f0z + {cast_d("b0y")} * f1z + {cast_d("c0y")} * f2z;
      }}
    }}"""

    if is_cuda:
        k_sym = f"{prefix}_rigid_triangle_pos_{prec}_kernel"
        return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_triangles, int32_t update_vel, double dt, double stress_prefactor,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ tri_indices, const double* __restrict__ tri_lengths,
    const double* __restrict__ masses, const double* __restrict__ coords_prev,
    double* __restrict__ coords, double* __restrict__ vels,
    double* __restrict__ stress6_out,
    const double* __restrict__ coords_ref, double drift_thresh_sq,
    const double* __restrict__ d_drift_thresh_sq,
    int32_t* __restrict__ drift_flag_out, int32_t drift_flag_bit) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  if (d_drift_thresh_sq != nullptr) drift_thresh_sq = __ldg(d_drift_thresh_sq);
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
  if (s < n_triangles) {{
{core}
  }}
  if (stress6_out != nullptr) {{
    gc_spatial_detail::reduce_sym_tensor6_cta(s0, s1, s2, s3, s4, s5, stress6_out);
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_rigid_triangle_pos_{prec}(
    int32_t n_triangles, int32_t update_vel, double dt, double stress_prefactor,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* tri_indices, const double* tri_lengths,
    const double* masses, const double* coords_prev,
    double* coords, double* vels, double* stress6_out,
    const double* coords_ref = nullptr, double drift_thresh_sq = 0.0,
    const double* d_drift_thresh_sq = nullptr,
    int32_t* drift_flag_out = nullptr, int32_t drift_flag_bit = 1,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_triangles <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_triangles + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_triangles, update_vel, dt, stress_prefactor, lat, d_lattice_h12,
      tri_indices, tri_lengths, masses, coords_prev, coords, vels, stress6_out,
      coords_ref, drift_thresh_sq, d_drift_thresh_sq, drift_flag_out, drift_flag_bit);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""
    return f"""inline int eval_rigid_triangle_pos_{prec}(
    int32_t n_triangles, int32_t update_vel, double dt, double stress_prefactor,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* lattice_h12,
    const int32_t* tri_indices, const double* tri_lengths,
    const double* masses, const double* coords_prev,
    double* coords, double* vels, double* stress6_out,
    const double* coords_ref = nullptr, double drift_thresh_sq = 0.0,
    int32_t* drift_flag_out = nullptr, int32_t drift_flag_bit = 1) noexcept {{
  if (n_triangles <= 0) return 0;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, lattice_h12);
  double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
  for (int32_t s = 0; s < n_triangles; ++s) {{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
{core}
    if (stress6_out != nullptr) {{
      t0 += s0; t1 += s1; t2 += s2; t3 += s3; t4 += s4; t5 += s5;
    }}
  }}
  if (stress6_out != nullptr) {{
    stress6_out[0] += t0; stress6_out[1] += t1; stress6_out[2] += t2;
    stress6_out[3] += t3; stress6_out[4] += t4; stress6_out[5] += t5;
  }}
  return 0;
}}
"""


def _emit_rigid_triangle_vel(
    *,
    prec: ConstraintPrecision,
    target: typing.Literal["cuda", "cpp"],
    prefix: str,
    block_threads: int,
) -> str:
    is_cuda = target == "cuda"
    is_f32 = prec == "fp32_local_frame"
    real_t = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    ns = "" if is_cuda else "std::"
    fmax = f"{ns}fmax{sfx}" if is_cuda else "std::fmax"
    fabs = f"{ns}fabs{sfx}" if is_cuda else "std::fabs"
    rsqrt_expr = (
        (lambda e: f"rsqrtf({e})" if is_f32 else f"rsqrt({e})")
        if is_cuda
        else (lambda e: f"(1.0{sfx} / std::sqrt({e}))")
    )
    eps_r = "1e-24f" if is_f32 else "1e-30"
    cast_d = (lambda x: f"static_cast<double>({x})") if is_f32 else (lambda x: x)

    def ldg(ptr: str, idx: str) -> str:
        return f"__ldg({ptr} + {idx})" if (is_cuda and is_f32) else f"{ptr}[{idx}]"

    def ldg_r(ptr: str, idx: str) -> str:
        raw = ldg(ptr, idx)
        return f"static_cast<float>({raw})" if is_f32 else raw

    core = f"""    const int32_t i0 = {ldg("tri_indices", "3 * s + 0")};
    const int32_t i1 = {ldg("tri_indices", "3 * s + 1")};
    const int32_t i2 = {ldg("tri_indices", "3 * s + 2")};
    const {real_t} w0 = {ldg_r("inv_masses", "i0")}, w1 = {ldg_r("inv_masses", "i1")}, w2 = {ldg_r("inv_masses", "i2")};

    {real_t} e01x, e01y, e01z, e02x, e02y, e02z, e12x, e12y, e12z;
    gc_spatial_detail::minimum_image_delta(
        {ldg("coords", "3 * i0 + 0")}, {ldg("coords", "3 * i0 + 1")}, {ldg("coords", "3 * i0 + 2")},
        {ldg("coords", "3 * i1 + 0")}, {ldg("coords", "3 * i1 + 1")}, {ldg("coords", "3 * i1 + 2")},
        lat, e01x, e01y, e01z);
    gc_spatial_detail::minimum_image_delta(
        {ldg("coords", "3 * i0 + 0")}, {ldg("coords", "3 * i0 + 1")}, {ldg("coords", "3 * i0 + 2")},
        {ldg("coords", "3 * i2 + 0")}, {ldg("coords", "3 * i2 + 1")}, {ldg("coords", "3 * i2 + 2")},
        lat, e02x, e02y, e02z);
    gc_spatial_detail::minimum_image_delta(
        {ldg("coords", "3 * i1 + 0")}, {ldg("coords", "3 * i1 + 1")}, {ldg("coords", "3 * i1 + 2")},
        {ldg("coords", "3 * i2 + 0")}, {ldg("coords", "3 * i2 + 1")}, {ldg("coords", "3 * i2 + 2")},
        lat, e12x, e12y, e12z);

    const {real_t} ir01 = {rsqrt_expr(f"{fmax}(e01x * e01x + e01y * e01y + e01z * e01z, {eps_r})")};
    const {real_t} ir02 = {rsqrt_expr(f"{fmax}(e02x * e02x + e02y * e02y + e02z * e02z, {eps_r})")};
    const {real_t} ir12 = {rsqrt_expr(f"{fmax}(e12x * e12x + e12y * e12y + e12z * e12z, {eps_r})")};
    e01x *= ir01; e01y *= ir01; e01z *= ir01;
    e02x *= ir02; e02y *= ir02; e02z *= ir02;
    e12x *= ir12; e12y *= ir12; e12z *= ir12;

    const {real_t} v0x = static_cast<{real_t}>(vels[3 * i0 + 0]), v0y = static_cast<{real_t}>(vels[3 * i0 + 1]), v0z = static_cast<{real_t}>(vels[3 * i0 + 2]);
    const {real_t} v1x = static_cast<{real_t}>(vels[3 * i1 + 0]), v1y = static_cast<{real_t}>(vels[3 * i1 + 1]), v1z = static_cast<{real_t}>(vels[3 * i1 + 2]);
    const {real_t} v2x = static_cast<{real_t}>(vels[3 * i2 + 0]), v2y = static_cast<{real_t}>(vels[3 * i2 + 1]), v2z = static_cast<{real_t}>(vels[3 * i2 + 2]);

    const {real_t} r0 = -((v1x - v0x) * e01x + (v1y - v0y) * e01y + (v1z - v0z) * e01z);
    const {real_t} r1 = -((v2x - v0x) * e02x + (v2y - v0y) * e02y + (v2z - v0z) * e02z);
    const {real_t} r2 = -((v2x - v1x) * e12x + (v2y - v1y) * e12y + (v2z - v1z) * e12z);

    const {real_t} g00 = w0 + w1, g11 = w0 + w2, g22 = w1 + w2;
    const {real_t} g01 = w0 * (e01x * e02x + e01y * e02y + e01z * e02z);
    const {real_t} g02 = -w1 * (e01x * e12x + e01y * e12y + e01z * e12z);
    const {real_t} g12 = w2 * (e02x * e12x + e02y * e12y + e02z * e12z);

    const {real_t} c00 = g11 * g22 - g12 * g12;
    const {real_t} c01 = g02 * g12 - g01 * g22;
    const {real_t} c02 = g01 * g12 - g02 * g11;
    const {real_t} c11 = g00 * g22 - g02 * g02;
    const {real_t} c12 = g01 * g02 - g00 * g12;
    const {real_t} c22 = g00 * g11 - g01 * g01;
    const {real_t} det = g00 * c00 + g01 * c01 + g02 * c02;
    if ({fabs}(det) > {eps_r}) {{
      const {real_t} inv_det = 1.0{sfx} / det;
      const {real_t} mu01 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det;
      const {real_t} mu02 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det;
      const {real_t} mu12 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det;

      vels[3 * i0 + 0] -= {cast_d("w0 * (mu01 * e01x + mu02 * e02x)")};
      vels[3 * i0 + 1] -= {cast_d("w0 * (mu01 * e01y + mu02 * e02y)")};
      vels[3 * i0 + 2] -= {cast_d("w0 * (mu01 * e01z + mu02 * e02z)")};
      vels[3 * i1 + 0] += {cast_d("w1 * (mu01 * e01x - mu12 * e12x)")};
      vels[3 * i1 + 1] += {cast_d("w1 * (mu01 * e01y - mu12 * e12y)")};
      vels[3 * i1 + 2] += {cast_d("w1 * (mu01 * e01z - mu12 * e12z)")};
      vels[3 * i2 + 0] += {cast_d("w2 * (mu02 * e02x + mu12 * e12x)")};
      vels[3 * i2 + 1] += {cast_d("w2 * (mu02 * e02y + mu12 * e12y)")};
      vels[3 * i2 + 2] += {cast_d("w2 * (mu02 * e02z + mu12 * e12z)")};
    }}"""

    if is_cuda:
        k_sym = f"{prefix}_rigid_triangle_vel_{prec}_kernel"
        return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_triangles,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ tri_indices, const double* __restrict__ inv_masses,
    const double* __restrict__ coords, double* __restrict__ vels) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= n_triangles) return;
{core}
}}

inline gc_spatial_detail::gpu_error_t launch_rigid_triangle_vel_{prec}(
    int32_t n_triangles,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* tri_indices, const double* inv_masses,
    const double* coords, double* vels,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_triangles <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_triangles + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_triangles, lat, d_lattice_h12, tri_indices, inv_masses, coords, vels);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""
    return f"""inline int eval_rigid_triangle_vel_{prec}(
    int32_t n_triangles,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* lattice_h12,
    const int32_t* tri_indices, const double* inv_masses,
    const double* coords, double* vels) noexcept {{
  if (n_triangles <= 0) return 0;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, lattice_h12);
  for (int32_t s = 0; s < n_triangles; ++s) {{
{core}
  }}
  return 0;
}}
"""


def _emit_distance_graph_pos(
    *,
    prec: ConstraintPrecision,
    target: typing.Literal["cuda", "cpp"],
    prefix: str,
    block_threads: int,
) -> str:
    is_cuda = target == "cuda"
    is_f32 = prec == "fp32_local_frame"
    real_t = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    ns = "" if is_cuda else "std::"
    fmax = f"{ns}fmax{sfx}" if is_cuda else "std::fmax"
    fabs = f"{ns}fabs{sfx}" if is_cuda else "std::fabs"
    sqrt_fn = f"{ns}sqrt{sfx}" if is_cuda else "std::sqrt"
    eps_r = "1e-24f" if is_f32 else "1e-30"
    eps_det = "1e-18f" if is_f32 else "1e-24"
    cast_d = (lambda x: f"static_cast<double>({x})") if is_f32 else (lambda x: x)

    def ldg(ptr: str, idx: str) -> str:
        return f"__ldg({ptr} + {idx})" if (is_cuda and is_f32) else f"{ptr}[{idx}]"

    def ldg_r(ptr: str, idx: str) -> str:
        raw = ldg(ptr, idx)
        return f"static_cast<float>({raw})" if is_f32 else raw

    core = f"""    const int32_t beg = cluster_ptr[cl];
    const int32_t end = cluster_ptr[cl + 1];
    const double inv_dt = (update_vel && dt > 0.0) ? (1.0 / dt) : 0.0;
    const double fscale = (update_vel && dt > 0.0 && stress6_out != nullptr) ? (stress_prefactor / (dt * dt)) : 0.0;
    const int32_t ne = end - beg;
    const int32_t nit = (ne <= 1) ? 1 : max_iter;
    bool handled_fast = false;

    if (ne == 1) {{
      const int32_t i = {ldg("edge_indices", "2 * beg + 0")};
      const int32_t j = {ldg("edge_indices", "2 * beg + 1")};
      const {real_t} d_tgt = {ldg_r("edge_lengths", "beg")};
      const {real_t} wi = {ldg_r("inv_masses", "i")}, wj = {ldg_r("inv_masses", "j")};
      const {real_t} wsum = wi + wj;
      if (wsum > 0.0{sfx}) {{
        {real_t} rx, ry, rz;
        gc_spatial_detail::minimum_image_delta(
            coords[3 * i + 0], coords[3 * i + 1], coords[3 * i + 2],
            coords[3 * j + 0], coords[3 * j + 1], coords[3 * j + 2], lat, rx, ry, rz);
        const {real_t} diff = d_tgt * d_tgt - (rx * rx + ry * ry + rz * rz);
        if ({fabs}(diff) > 2.0{sfx} * d_tgt * static_cast<{real_t}>(tol)) {{
          {real_t} r0x, r0y, r0z;
          gc_spatial_detail::minimum_image_delta(
              {ldg("coords_prev", "3 * i + 0")}, {ldg("coords_prev", "3 * i + 1")}, {ldg("coords_prev", "3 * i + 2")},
              {ldg("coords_prev", "3 * j + 0")}, {ldg("coords_prev", "3 * j + 1")}, {ldg("coords_prev", "3 * j + 2")},
              lat, r0x, r0y, r0z);
          const {real_t} a = {fmax}(r0x * r0x + r0y * r0y + r0z * r0z, {eps_r});
          const {real_t} b = rx * r0x + ry * r0y + rz * r0z;
          const {real_t} disc = b * b + a * diff;
          const {real_t} gamma = (disc > 0.0{sfx} && b > 0.0{sfx})
                                     ? ((-b + {sqrt_fn}(disc)) / a)
                                     : (diff / (2.0{sfx} * {fmax}({fabs}(b), 1e-18{sfx})));
          const {real_t} g = gamma / wsum;
          const double dxi = {cast_d("-g * wi * r0x")}, dyi = {cast_d("-g * wi * r0y")}, dzi = {cast_d("-g * wi * r0z")};
          const double dxj = {cast_d("g * wj * r0x")}, dyj = {cast_d("g * wj * r0y")}, dzj = {cast_d("g * wj * r0z")};
          coords[3 * i + 0] += dxi; coords[3 * i + 1] += dyi; coords[3 * i + 2] += dzi;
          coords[3 * j + 0] += dxj; coords[3 * j + 1] += dyj; coords[3 * j + 2] += dzj;
          if (inv_dt > 0.0) {{
            vels[3 * i + 0] += dxi * inv_dt; vels[3 * i + 1] += dyi * inv_dt; vels[3 * i + 2] += dzi * inv_dt;
            vels[3 * j + 0] += dxj * inv_dt; vels[3 * j + 1] += dyj * inv_dt; vels[3 * j + 2] += dzj * inv_dt;
            if (fscale > 0.0) {{
              const double fg = fscale * {cast_d("g")};
              const double r0xd = {cast_d("r0x")}, r0yd = {cast_d("r0y")}, r0zd = {cast_d("r0z")};
              s0 += fg * r0xd * r0xd; s1 += fg * r0yd * r0yd; s2 += fg * r0zd * r0zd;
              s3 += fg * r0xd * r0yd; s4 += fg * r0xd * r0zd; s5 += fg * r0yd * r0zd;
            }}
          }}
        }}
      }}
      handled_fast = true;
    }} else if (ne == 2) {{
      const int32_t a0 = {ldg("edge_indices", "2 * beg + 0")}, b0 = {ldg("edge_indices", "2 * beg + 1")};
      const int32_t a1 = {ldg("edge_indices", "2 * (beg + 1) + 0")}, b1 = {ldg("edge_indices", "2 * (beg + 1) + 1")};
      int32_t ic = -1, ih0 = -1, ih1 = -1;
      if (a0 == a1) {{ ic = a0; ih0 = b0; ih1 = b1; }}
      else if (a0 == b1) {{ ic = a0; ih0 = b0; ih1 = a1; }}
      else if (b0 == a1) {{ ic = b0; ih0 = a0; ih1 = b1; }}
      else if (b0 == b1) {{ ic = b0; ih0 = a0; ih1 = a1; }}
      if (ic >= 0 && ih0 != ih1) {{
        const {real_t} wc = {ldg_r("inv_masses", "ic")}, w0 = {ldg_r("inv_masses", "ih0")}, w1 = {ldg_r("inv_masses", "ih1")};
        const {real_t} d0 = {ldg_r("edge_lengths", "beg")}, d1 = {ldg_r("edge_lengths", "beg + 1")};
        const {real_t} d0_sq = d0 * d0, d1_sq = d1 * d1;
        const {real_t} tol0 = 2.0{sfx} * d0 * static_cast<{real_t}>(tol);
        const {real_t} tol1 = 2.0{sfx} * d1 * static_cast<{real_t}>(tol);
        const double cx0 = {ldg("coords_prev", "3 * ic + 0")};
        const double cy0 = {ldg("coords_prev", "3 * ic + 1")};
        const double cz0 = {ldg("coords_prev", "3 * ic + 2")};
        {real_t} r00x, r00y, r00z, r01x, r01y, r01z;
        gc_spatial_detail::minimum_image_delta(
            cx0, cy0, cz0, {ldg("coords_prev", "3 * ih0 + 0")}, {ldg("coords_prev", "3 * ih0 + 1")}, {ldg("coords_prev", "3 * ih0 + 2")},
            lat, r00x, r00y, r00z);
        gc_spatial_detail::minimum_image_delta(
            cx0, cy0, cz0, {ldg("coords_prev", "3 * ih1 + 0")}, {ldg("coords_prev", "3 * ih1 + 1")}, {ldg("coords_prev", "3 * ih1 + 2")},
            lat, r01x, r01y, r01z);
        {real_t} cx, cy, cz, h0x, h0y, h0z, h1x, h1y, h1z;
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ic + 0], coords[3 * ic + 1], coords[3 * ic + 2], lat, cx, cy, cz);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ih0 + 0], coords[3 * ih0 + 1], coords[3 * ih0 + 2], lat, h0x, h0y, h0z);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ih1 + 0], coords[3 * ih1 + 1], coords[3 * ih1 + 2], lat, h1x, h1y, h1z);
        {real_t} dcx = 0.0{sfx}, dcy = 0.0{sfx}, dcz = 0.0{sfx};
        {real_t} dh0x = 0.0{sfx}, dh0y = 0.0{sfx}, dh0z = 0.0{sfx};
        {real_t} dh1x = 0.0{sfx}, dh1y = 0.0{sfx}, dh1z = 0.0{sfx};
        {real_t} g0_sum = 0.0{sfx}, g1_sum = 0.0{sfx};
        const {real_t} ws0 = wc + w0, ws1 = wc + w1;
        for (int32_t it = 0; it < 16; ++it) {{
          const {real_t} rx0 = h0x - cx, ry0 = h0y - cy, rz0 = h0z - cz;
          const {real_t} rx1 = h1x - cx, ry1 = h1y - cy, rz1 = h1z - cz;
          const {real_t} df0 = d0_sq - (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
          const {real_t} df1 = d1_sq - (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
          if ({fabs}(df0) <= tol0 && {fabs}(df1) <= tol1) {{ handled_fast = true; break; }}
          const {real_t} a00 = ws0 * (rx0 * r00x + ry0 * r00y + rz0 * r00z);
          const {real_t} a01 = wc * (rx0 * r01x + ry0 * r01y + rz0 * r01z);
          const {real_t} a10 = wc * (rx1 * r00x + ry1 * r00y + rz1 * r00z);
          const {real_t} a11 = ws1 * (rx1 * r01x + ry1 * r01y + rz1 * r01z);
          const {real_t} det = a00 * a11 - a01 * a10;
          if ({fabs}(det) <= {eps_det}) break;
          const {real_t} inv_det = 0.5{sfx} / det;
          const {real_t} g0 = (a11 * df0 - a01 * df1) * inv_det;
          const {real_t} g1 = (a00 * df1 - a10 * df0) * inv_det;
          const {real_t} scx = -wc * (g0 * r00x + g1 * r01x), scy = -wc * (g0 * r00y + g1 * r01y), scz = -wc * (g0 * r00z + g1 * r01z);
          const {real_t} sh0x = w0 * g0 * r00x, sh0y = w0 * g0 * r00y, sh0z = w0 * g0 * r00z;
          const {real_t} sh1x = w1 * g1 * r01x, sh1y = w1 * g1 * r01y, sh1z = w1 * g1 * r01z;
          cx += scx; cy += scy; cz += scz; h0x += sh0x; h0y += sh0y; h0z += sh0z; h1x += sh1x; h1y += sh1y; h1z += sh1z;
          dcx += scx; dcy += scy; dcz += scz; dh0x += sh0x; dh0y += sh0y; dh0z += sh0z; dh1x += sh1x; dh1y += sh1y; dh1z += sh1z;
          g0_sum += g0; g1_sum += g1;
        }}
        if (handled_fast) {{
          if (fscale > 0.0) {{
            const double fg0 = fscale * {cast_d("g0_sum")}, fg1 = fscale * {cast_d("g1_sum")};
            const double r00xd = {cast_d("r00x")}, r00yd = {cast_d("r00y")}, r00zd = {cast_d("r00z")};
            const double r01xd = {cast_d("r01x")}, r01yd = {cast_d("r01y")}, r01zd = {cast_d("r01z")};
            s0 += fg0 * r00xd * r00xd + fg1 * r01xd * r01xd;
            s1 += fg0 * r00yd * r00yd + fg1 * r01yd * r01yd;
            s2 += fg0 * r00zd * r00zd + fg1 * r01zd * r01zd;
            s3 += fg0 * r00xd * r00yd + fg1 * r01xd * r01yd;
            s4 += fg0 * r00xd * r00zd + fg1 * r01xd * r01zd;
            s5 += fg0 * r00yd * r00zd + fg1 * r01yd * r01zd;
          }}
          coords[3 * ic + 0] += {cast_d("dcx")}; coords[3 * ic + 1] += {cast_d("dcy")}; coords[3 * ic + 2] += {cast_d("dcz")};
          coords[3 * ih0 + 0] += {cast_d("dh0x")}; coords[3 * ih0 + 1] += {cast_d("dh0y")}; coords[3 * ih0 + 2] += {cast_d("dh0z")};
          coords[3 * ih1 + 0] += {cast_d("dh1x")}; coords[3 * ih1 + 1] += {cast_d("dh1y")}; coords[3 * ih1 + 2] += {cast_d("dh1z")};
          if (inv_dt > 0.0) {{
            vels[3 * ic + 0] += {cast_d("dcx")} * inv_dt; vels[3 * ic + 1] += {cast_d("dcy")} * inv_dt; vels[3 * ic + 2] += {cast_d("dcz")} * inv_dt;
            vels[3 * ih0 + 0] += {cast_d("dh0x")} * inv_dt; vels[3 * ih0 + 1] += {cast_d("dh0y")} * inv_dt; vels[3 * ih0 + 2] += {cast_d("dh0z")} * inv_dt;
            vels[3 * ih1 + 0] += {cast_d("dh1x")} * inv_dt; vels[3 * ih1 + 1] += {cast_d("dh1y")} * inv_dt; vels[3 * ih1 + 2] += {cast_d("dh1z")} * inv_dt;
          }}
        }}
      }}
    }} else if (ne == 3) {{
      const int32_t a0 = {ldg("edge_indices", "2 * beg + 0")}, b0 = {ldg("edge_indices", "2 * beg + 1")};
      const int32_t a1 = {ldg("edge_indices", "2 * (beg + 1) + 0")}, b1 = {ldg("edge_indices", "2 * (beg + 1) + 1")};
      const int32_t a2 = {ldg("edge_indices", "2 * (beg + 2) + 0")}, b2 = {ldg("edge_indices", "2 * (beg + 2) + 1")};
      int32_t ic = -1, ih0 = -1, ih1 = -1, ih2 = -1;
      if ((a0 == a1 || a0 == b1) && (a0 == a2 || a0 == b2)) {{
        ic = a0; ih0 = b0; ih1 = (a1 == a0) ? b1 : a1; ih2 = (a2 == a0) ? b2 : a2;
      }} else if ((b0 == a1 || b0 == b1) && (b0 == a2 || b0 == b2)) {{
        ic = b0; ih0 = a0; ih1 = (a1 == b0) ? b1 : a1; ih2 = (a2 == b0) ? b2 : a2;
      }}
      if (ic >= 0 && ih0 != ih1 && ih0 != ih2 && ih1 != ih2) {{
        const {real_t} wc = {ldg_r("inv_masses", "ic")}, w0 = {ldg_r("inv_masses", "ih0")};
        const {real_t} w1 = {ldg_r("inv_masses", "ih1")}, w2 = {ldg_r("inv_masses", "ih2")};
        const {real_t} d0 = {ldg_r("edge_lengths", "beg")}, d1 = {ldg_r("edge_lengths", "beg + 1")}, d2 = {ldg_r("edge_lengths", "beg + 2")};
        const {real_t} d0_sq = d0 * d0, d1_sq = d1 * d1, d2_sq = d2 * d2;
        const {real_t} tol0 = 2.0{sfx} * d0 * static_cast<{real_t}>(tol);
        const {real_t} tol1 = 2.0{sfx} * d1 * static_cast<{real_t}>(tol);
        const {real_t} tol2 = 2.0{sfx} * d2 * static_cast<{real_t}>(tol);
        const double cx0 = {ldg("coords_prev", "3 * ic + 0")};
        const double cy0 = {ldg("coords_prev", "3 * ic + 1")};
        const double cz0 = {ldg("coords_prev", "3 * ic + 2")};
        {real_t} r00x, r00y, r00z, r01x, r01y, r01z, r02x, r02y, r02z;
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, {ldg("coords_prev", "3 * ih0 + 0")}, {ldg("coords_prev", "3 * ih0 + 1")}, {ldg("coords_prev", "3 * ih0 + 2")}, lat, r00x, r00y, r00z);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, {ldg("coords_prev", "3 * ih1 + 0")}, {ldg("coords_prev", "3 * ih1 + 1")}, {ldg("coords_prev", "3 * ih1 + 2")}, lat, r01x, r01y, r01z);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, {ldg("coords_prev", "3 * ih2 + 0")}, {ldg("coords_prev", "3 * ih2 + 1")}, {ldg("coords_prev", "3 * ih2 + 2")}, lat, r02x, r02y, r02z);
        {real_t} cx, cy, cz, h0x, h0y, h0z, h1x, h1y, h1z, h2x, h2y, h2z;
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ic + 0], coords[3 * ic + 1], coords[3 * ic + 2], lat, cx, cy, cz);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ih0 + 0], coords[3 * ih0 + 1], coords[3 * ih0 + 2], lat, h0x, h0y, h0z);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ih1 + 0], coords[3 * ih1 + 1], coords[3 * ih1 + 2], lat, h1x, h1y, h1z);
        gc_spatial_detail::minimum_image_delta(cx0, cy0, cz0, coords[3 * ih2 + 0], coords[3 * ih2 + 1], coords[3 * ih2 + 2], lat, h2x, h2y, h2z);
        {real_t} dcx = 0.0{sfx}, dcy = 0.0{sfx}, dcz = 0.0{sfx};
        {real_t} dh0x = 0.0{sfx}, dh0y = 0.0{sfx}, dh0z = 0.0{sfx};
        {real_t} dh1x = 0.0{sfx}, dh1y = 0.0{sfx}, dh1z = 0.0{sfx};
        {real_t} dh2x = 0.0{sfx}, dh2y = 0.0{sfx}, dh2z = 0.0{sfx};
        double g0_sum = 0.0, g1_sum = 0.0, g2_sum = 0.0;
        const {real_t} ws0 = wc + w0, ws1 = wc + w1, ws2 = wc + w2;
        for (int32_t it = 0; it < 16; ++it) {{
          const {real_t} rx0 = h0x - cx, ry0 = h0y - cy, rz0 = h0z - cz;
          const {real_t} rx1 = h1x - cx, ry1 = h1y - cy, rz1 = h1z - cz;
          const {real_t} rx2 = h2x - cx, ry2 = h2y - cy, rz2 = h2z - cz;
          const {real_t} df0 = d0_sq - (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
          const {real_t} df1 = d1_sq - (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
          const {real_t} df2 = d2_sq - (rx2 * rx2 + ry2 * ry2 + rz2 * rz2);
          if ({fabs}(df0) <= tol0 && {fabs}(df1) <= tol1 && {fabs}(df2) <= tol2) {{ handled_fast = true; break; }}
          const {real_t} a00 = ws0 * (rx0 * r00x + ry0 * r00y + rz0 * r00z);
          const {real_t} a01 = wc * (rx0 * r01x + ry0 * r01y + rz0 * r01z);
          const {real_t} a02 = wc * (rx0 * r02x + ry0 * r02y + rz0 * r02z);
          const {real_t} a10 = wc * (rx1 * r00x + ry1 * r00y + rz1 * r00z);
          const {real_t} a11 = ws1 * (rx1 * r01x + ry1 * r01y + rz1 * r01z);
          const {real_t} a12 = wc * (rx1 * r02x + ry1 * r02y + rz1 * r02z);
          const {real_t} a20 = wc * (rx2 * r00x + ry2 * r00y + rz2 * r00z);
          const {real_t} a21 = wc * (rx2 * r01x + ry2 * r01y + rz2 * r01z);
          const {real_t} a22 = ws2 * (rx2 * r02x + ry2 * r02y + rz2 * r02z);
          const {real_t} c00 = a11 * a22 - a12 * a21;
          const {real_t} c01 = a02 * a21 - a01 * a22;
          const {real_t} c02 = a01 * a12 - a02 * a11;
          const {real_t} c10 = a12 * a20 - a10 * a22;
          const {real_t} c11 = a00 * a22 - a02 * a20;
          const {real_t} c12 = a02 * a10 - a00 * a12;
          const {real_t} c20 = a10 * a21 - a11 * a20;
          const {real_t} c21 = a01 * a20 - a00 * a21;
          const {real_t} c22 = a00 * a11 - a01 * a10;
          const {real_t} det = a00 * c00 + a01 * c10 + a02 * c20;
          if ({fabs}(det) <= {eps_det}) break;
          const {real_t} inv_det = 0.5{sfx} / det;
          const {real_t} g0 = (c00 * df0 + c01 * df1 + c02 * df2) * inv_det;
          const {real_t} g1 = (c10 * df0 + c11 * df1 + c12 * df2) * inv_det;
          const {real_t} g2 = (c20 * df0 + c21 * df1 + c22 * df2) * inv_det;
          const {real_t} scx = -wc * (g0 * r00x + g1 * r01x + g2 * r02x);
          const {real_t} scy = -wc * (g0 * r00y + g1 * r01y + g2 * r02y);
          const {real_t} scz = -wc * (g0 * r00z + g1 * r01z + g2 * r02z);
          const {real_t} sh0x = w0 * g0 * r00x, sh0y = w0 * g0 * r00y, sh0z = w0 * g0 * r00z;
          const {real_t} sh1x = w1 * g1 * r01x, sh1y = w1 * g1 * r01y, sh1z = w1 * g1 * r01z;
          const {real_t} sh2x = w2 * g2 * r02x, sh2y = w2 * g2 * r02y, sh2z = w2 * g2 * r02z;
          cx += scx; cy += scy; cz += scz;
          h0x += sh0x; h0y += sh0y; h0z += sh0z;
          h1x += sh1x; h1y += sh1y; h1z += sh1z;
          h2x += sh2x; h2y += sh2y; h2z += sh2z;
          dcx += scx; dcy += scy; dcz += scz;
          dh0x += sh0x; dh0y += sh0y; dh0z += sh0z;
          dh1x += sh1x; dh1y += sh1y; dh1z += sh1z;
          dh2x += sh2x; dh2y += sh2y; dh2z += sh2z;
          g0_sum += {cast_d("g0")}; g1_sum += {cast_d("g1")}; g2_sum += {cast_d("g2")};
        }}
        if (handled_fast) {{
          if (fscale > 0.0) {{
            const double fg0 = fscale * g0_sum, fg1 = fscale * g1_sum, fg2 = fscale * g2_sum;
            const double r00xd = {cast_d("r00x")}, r00yd = {cast_d("r00y")}, r00zd = {cast_d("r00z")};
            const double r01xd = {cast_d("r01x")}, r01yd = {cast_d("r01y")}, r01zd = {cast_d("r01z")};
            const double r02xd = {cast_d("r02x")}, r02yd = {cast_d("r02y")}, r02zd = {cast_d("r02z")};
            s0 += fg0 * r00xd * r00xd + fg1 * r01xd * r01xd + fg2 * r02xd * r02xd;
            s1 += fg0 * r00yd * r00yd + fg1 * r01yd * r01yd + fg2 * r02yd * r02yd;
            s2 += fg0 * r00zd * r00zd + fg1 * r01zd * r01zd + fg2 * r02zd * r02zd;
            s3 += fg0 * r00xd * r00yd + fg1 * r01xd * r01yd + fg2 * r02xd * r02yd;
            s4 += fg0 * r00xd * r00zd + fg1 * r01xd * r01zd + fg2 * r02xd * r02zd;
            s5 += fg0 * r00yd * r00zd + fg1 * r01yd * r01zd + fg2 * r02yd * r02zd;
          }}
          coords[3 * ic + 0] += {cast_d("dcx")}; coords[3 * ic + 1] += {cast_d("dcy")}; coords[3 * ic + 2] += {cast_d("dcz")};
          coords[3 * ih0 + 0] += {cast_d("dh0x")}; coords[3 * ih0 + 1] += {cast_d("dh0y")}; coords[3 * ih0 + 2] += {cast_d("dh0z")};
          coords[3 * ih1 + 0] += {cast_d("dh1x")}; coords[3 * ih1 + 1] += {cast_d("dh1y")}; coords[3 * ih1 + 2] += {cast_d("dh1z")};
          coords[3 * ih2 + 0] += {cast_d("dh2x")}; coords[3 * ih2 + 1] += {cast_d("dh2y")}; coords[3 * ih2 + 2] += {cast_d("dh2z")};
          if (inv_dt > 0.0) {{
            vels[3 * ic + 0] += {cast_d("dcx")} * inv_dt; vels[3 * ic + 1] += {cast_d("dcy")} * inv_dt; vels[3 * ic + 2] += {cast_d("dcz")} * inv_dt;
            vels[3 * ih0 + 0] += {cast_d("dh0x")} * inv_dt; vels[3 * ih0 + 1] += {cast_d("dh0y")} * inv_dt; vels[3 * ih0 + 2] += {cast_d("dh0z")} * inv_dt;
            vels[3 * ih1 + 0] += {cast_d("dh1x")} * inv_dt; vels[3 * ih1 + 1] += {cast_d("dh1y")} * inv_dt; vels[3 * ih1 + 2] += {cast_d("dh1z")} * inv_dt;
            vels[3 * ih2 + 0] += {cast_d("dh2x")} * inv_dt; vels[3 * ih2 + 1] += {cast_d("dh2y")} * inv_dt; vels[3 * ih2 + 2] += {cast_d("dh2z")} * inv_dt;
          }}
        }}
      }}
    }}

    if (!handled_fast) {{
      for (int32_t it = 0; it < nit; ++it) {{
        bool done = true;
        for (int32_t c = beg; c < end; ++c) {{
          const int32_t i = edge_indices[2 * c + 0];
          const int32_t j = edge_indices[2 * c + 1];
          const double d_tgt = edge_lengths[c];
          const double wi = inv_masses[i], wj = inv_masses[j];
          const double wsum = wi + wj;
          if (wsum <= 0.0) continue;
          double rx, ry, rz;
          gc_spatial_detail::minimum_image_delta(
              coords[3 * i + 0], coords[3 * i + 1], coords[3 * i + 2],
              coords[3 * j + 0], coords[3 * j + 1], coords[3 * j + 2], lat, rx, ry, rz);
          const double diff = d_tgt * d_tgt - (rx * rx + ry * ry + rz * rz);
          if ({ns}fabs(diff) <= 2.0 * d_tgt * tol) continue;
          done = false;
          double r0x, r0y, r0z;
          gc_spatial_detail::minimum_image_delta(
              coords_prev[3 * i + 0], coords_prev[3 * i + 1], coords_prev[3 * i + 2],
              coords_prev[3 * j + 0], coords_prev[3 * j + 1], coords_prev[3 * j + 2], lat, r0x, r0y, r0z);
          const double a = {ns}fmax(r0x * r0x + r0y * r0y + r0z * r0z, 1e-30);
          const double b = rx * r0x + ry * r0y + rz * r0z;
          const double disc = b * b + a * diff;
          const double gamma = (disc > 0.0 && b > 0.0)
                                   ? ((-b + {ns}sqrt(disc)) / a)
                                   : (diff / (2.0 * {ns}fmax({ns}fabs(b), 1e-18)));
          const double g = gamma / wsum;
          const double dxi = -g * wi * r0x, dyi = -g * wi * r0y, dzi = -g * wi * r0z;
          const double dxj = g * wj * r0x, dyj = g * wj * r0y, dzj = g * wj * r0z;
          coords[3 * i + 0] += dxi; coords[3 * i + 1] += dyi; coords[3 * i + 2] += dzi;
          coords[3 * j + 0] += dxj; coords[3 * j + 1] += dyj; coords[3 * j + 2] += dzj;
          if (inv_dt > 0.0) {{
            vels[3 * i + 0] += dxi * inv_dt; vels[3 * i + 1] += dyi * inv_dt; vels[3 * i + 2] += dzi * inv_dt;
            vels[3 * j + 0] += dxj * inv_dt; vels[3 * j + 1] += dyj * inv_dt; vels[3 * j + 2] += dzj * inv_dt;
            if (fscale > 0.0) {{
              const double fg = fscale * g;
              s0 += fg * r0x * r0x; s1 += fg * r0y * r0y; s2 += fg * r0z * r0z;
              s3 += fg * r0x * r0y; s4 += fg * r0x * r0z; s5 += fg * r0y * r0z;
            }}
          }}
        }}
        if (done) break;
      }}
    }}"""

    if is_cuda:
        k_sym = f"{prefix}_distance_graph_pos_{prec}_kernel"
        return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_clusters, int32_t update_vel, double dt, double stress_prefactor,
    double tol, int32_t max_iter,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ cluster_ptr, const int32_t* __restrict__ edge_indices,
    const double* __restrict__ edge_lengths, const double* __restrict__ inv_masses,
    const double* __restrict__ coords_prev,
    double* __restrict__ coords, double* __restrict__ vels, double* __restrict__ stress6_out) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t cl = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
  if (cl < n_clusters) {{
{core}
  }}
  if (stress6_out != nullptr) {{
    gc_spatial_detail::reduce_sym_tensor6_cta(s0, s1, s2, s3, s4, s5, stress6_out);
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_distance_graph_pos_{prec}(
    int32_t n_clusters, int32_t update_vel, double dt, double stress_prefactor,
    double tol, int32_t max_iter,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* cluster_ptr, const int32_t* edge_indices,
    const double* edge_lengths, const double* inv_masses,
    const double* coords_prev, double* coords, double* vels, double* stress6_out,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_clusters <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_clusters + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_clusters, update_vel, dt, stress_prefactor, tol, max_iter, lat, d_lattice_h12,
      cluster_ptr, edge_indices, edge_lengths, inv_masses, coords_prev, coords, vels, stress6_out);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""
    return f"""inline int eval_distance_graph_pos_{prec}(
    int32_t n_clusters, int32_t update_vel, double dt, double stress_prefactor,
    double tol, int32_t max_iter,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* lattice_h12,
    const int32_t* cluster_ptr, const int32_t* edge_indices,
    const double* edge_lengths, const double* inv_masses,
    const double* coords_prev, double* coords, double* vels, double* stress6_out) noexcept {{
  if (n_clusters <= 0) return 0;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, lattice_h12);
  double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
  for (int32_t cl = 0; cl < n_clusters; ++cl) {{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
{core}
    if (stress6_out != nullptr) {{
      t0 += s0; t1 += s1; t2 += s2; t3 += s3; t4 += s4; t5 += s5;
    }}
  }}
  if (stress6_out != nullptr) {{
    stress6_out[0] += t0; stress6_out[1] += t1; stress6_out[2] += t2;
    stress6_out[3] += t3; stress6_out[4] += t4; stress6_out[5] += t5;
  }}
  return 0;
}}
"""


def _emit_distance_graph_vel(
    *,
    prec: ConstraintPrecision,
    target: typing.Literal["cuda", "cpp"],
    prefix: str,
    block_threads: int,
) -> str:
    is_cuda = target == "cuda"
    is_f32 = prec == "fp32_local_frame"
    real_t = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    ns = "" if is_cuda else "std::"
    fmax = f"{ns}fmax{sfx}" if is_cuda else "std::fmax"
    fabs = f"{ns}fabs{sfx}" if is_cuda else "std::fabs"
    eps_r = "1e-24f" if is_f32 else "1e-30"
    eps_det = "1e-18f" if is_f32 else "1e-24"
    cast_d = (lambda x: f"static_cast<double>({x})") if is_f32 else (lambda x: x)

    def ldg(ptr: str, idx: str) -> str:
        return f"__ldg({ptr} + {idx})" if (is_cuda and is_f32) else f"{ptr}[{idx}]"

    def ldg_r(ptr: str, idx: str) -> str:
        raw = ldg(ptr, idx)
        return f"static_cast<float>({raw})" if is_f32 else raw

    core = f"""    const int32_t beg = cluster_ptr[cl];
    const int32_t end = cluster_ptr[cl + 1];
    const int32_t ne = end - beg;
    const int32_t nit = (ne <= 1) ? 1 : max_iter;
    bool handled_fast = false;

    if (ne == 1) {{
      const int32_t i = {ldg("edge_indices", "2 * beg + 0")};
      const int32_t j = {ldg("edge_indices", "2 * beg + 1")};
      const {real_t} wi = {ldg_r("inv_masses", "i")}, wj = {ldg_r("inv_masses", "j")};
      const {real_t} wsum = wi + wj;
      if (wsum > 0.0{sfx}) {{
        {real_t} rx, ry, rz;
        gc_spatial_detail::minimum_image_delta(
            {ldg("coords", "3 * i + 0")}, {ldg("coords", "3 * i + 1")}, {ldg("coords", "3 * i + 2")},
            {ldg("coords", "3 * j + 0")}, {ldg("coords", "3 * j + 1")}, {ldg("coords", "3 * j + 2")},
            lat, rx, ry, rz);
        const {real_t} r2 = {fmax}(rx * rx + ry * ry + rz * rz, {eps_r});
        const {real_t} rv = rx * static_cast<{real_t}>(vels[3 * j + 0] - vels[3 * i + 0]) +
                            ry * static_cast<{real_t}>(vels[3 * j + 1] - vels[3 * i + 1]) +
                            rz * static_cast<{real_t}>(vels[3 * j + 2] - vels[3 * i + 2]);
        const {real_t} kv = -rv / (wsum * r2);
        vels[3 * i + 0] -= {cast_d("wi * kv * rx")}; vels[3 * i + 1] -= {cast_d("wi * kv * ry")}; vels[3 * i + 2] -= {cast_d("wi * kv * rz")};
        vels[3 * j + 0] += {cast_d("wj * kv * rx")}; vels[3 * j + 1] += {cast_d("wj * kv * ry")}; vels[3 * j + 2] += {cast_d("wj * kv * rz")};
      }}
      handled_fast = true;
    }} else if (ne == 2) {{
      const int32_t a0 = {ldg("edge_indices", "2 * beg + 0")}, b0 = {ldg("edge_indices", "2 * beg + 1")};
      const int32_t a1 = {ldg("edge_indices", "2 * (beg + 1) + 0")}, b1 = {ldg("edge_indices", "2 * (beg + 1) + 1")};
      int32_t ic = -1, ih0 = -1, ih1 = -1;
      if (a0 == a1) {{ ic = a0; ih0 = b0; ih1 = b1; }}
      else if (a0 == b1) {{ ic = a0; ih0 = b0; ih1 = a1; }}
      else if (b0 == a1) {{ ic = b0; ih0 = a0; ih1 = b1; }}
      else if (b0 == b1) {{ ic = b0; ih0 = a0; ih1 = a1; }}
      if (ic >= 0 && ih0 != ih1) {{
        const {real_t} wc = {ldg_r("inv_masses", "ic")}, w0 = {ldg_r("inv_masses", "ih0")}, w1 = {ldg_r("inv_masses", "ih1")};
        const double xc = {ldg("coords", "3 * ic + 0")}, yc = {ldg("coords", "3 * ic + 1")}, zc = {ldg("coords", "3 * ic + 2")};
        {real_t} rx0, ry0, rz0, rx1, ry1, rz1;
        gc_spatial_detail::minimum_image_delta(xc, yc, zc, {ldg("coords", "3 * ih0 + 0")}, {ldg("coords", "3 * ih0 + 1")}, {ldg("coords", "3 * ih0 + 2")}, lat, rx0, ry0, rz0);
        gc_spatial_detail::minimum_image_delta(xc, yc, zc, {ldg("coords", "3 * ih1 + 0")}, {ldg("coords", "3 * ih1 + 1")}, {ldg("coords", "3 * ih1 + 2")}, lat, rx1, ry1, rz1);
        const {real_t} vcx = static_cast<{real_t}>(vels[3 * ic + 0]), vcy = static_cast<{real_t}>(vels[3 * ic + 1]), vcz = static_cast<{real_t}>(vels[3 * ic + 2]);
        const {real_t} v0x = static_cast<{real_t}>(vels[3 * ih0 + 0]), v0y = static_cast<{real_t}>(vels[3 * ih0 + 1]), v0z = static_cast<{real_t}>(vels[3 * ih0 + 2]);
        const {real_t} v1x = static_cast<{real_t}>(vels[3 * ih1 + 0]), v1y = static_cast<{real_t}>(vels[3 * ih1 + 1]), v1z = static_cast<{real_t}>(vels[3 * ih1 + 2]);
        const {real_t} rhs0 = -(rx0 * (v0x - vcx) + ry0 * (v0y - vcy) + rz0 * (v0z - vcz));
        const {real_t} rhs1 = -(rx1 * (v1x - vcx) + ry1 * (v1y - vcy) + rz1 * (v1z - vcz));
        const {real_t} a00 = (wc + w0) * (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
        const {real_t} a01 = wc * (rx0 * rx1 + ry0 * ry1 + rz0 * rz1);
        const {real_t} a11 = (wc + w1) * (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
        const {real_t} det = a00 * a11 - a01 * a01;
        if ({fabs}(det) > {eps_det}) {{
          const {real_t} inv_det = 1.0{sfx} / det;
          const {real_t} k0 = (a11 * rhs0 - a01 * rhs1) * inv_det;
          const {real_t} k1 = (a00 * rhs1 - a01 * rhs0) * inv_det;
          vels[3 * ic + 0] -= {cast_d("wc * (k0 * rx0 + k1 * rx1)")};
          vels[3 * ic + 1] -= {cast_d("wc * (k0 * ry0 + k1 * ry1)")};
          vels[3 * ic + 2] -= {cast_d("wc * (k0 * rz0 + k1 * rz1)")};
          vels[3 * ih0 + 0] += {cast_d("w0 * k0 * rx0")};
          vels[3 * ih0 + 1] += {cast_d("w0 * k0 * ry0")};
          vels[3 * ih0 + 2] += {cast_d("w0 * k0 * rz0")};
          vels[3 * ih1 + 0] += {cast_d("w1 * k1 * rx1")};
          vels[3 * ih1 + 1] += {cast_d("w1 * k1 * ry1")};
          vels[3 * ih1 + 2] += {cast_d("w1 * k1 * rz1")};
          handled_fast = true;
        }}
      }}
    }} else if (ne == 3) {{
      const int32_t a0 = {ldg("edge_indices", "2 * beg + 0")}, b0 = {ldg("edge_indices", "2 * beg + 1")};
      const int32_t a1 = {ldg("edge_indices", "2 * (beg + 1) + 0")}, b1 = {ldg("edge_indices", "2 * (beg + 1) + 1")};
      const int32_t a2 = {ldg("edge_indices", "2 * (beg + 2) + 0")}, b2 = {ldg("edge_indices", "2 * (beg + 2) + 1")};
      int32_t ic = -1, ih0 = -1, ih1 = -1, ih2 = -1;
      if ((a0 == a1 || a0 == b1) && (a0 == a2 || a0 == b2)) {{
        ic = a0; ih0 = b0; ih1 = (a1 == a0) ? b1 : a1; ih2 = (a2 == a0) ? b2 : a2;
      }} else if ((b0 == a1 || b0 == b1) && (b0 == a2 || b0 == b2)) {{
        ic = b0; ih0 = a0; ih1 = (a1 == b0) ? b1 : a1; ih2 = (a2 == b0) ? b2 : a2;
      }}
      if (ic >= 0 && ih0 != ih1 && ih0 != ih2 && ih1 != ih2) {{
        const {real_t} wc = {ldg_r("inv_masses", "ic")}, w0 = {ldg_r("inv_masses", "ih0")};
        const {real_t} w1 = {ldg_r("inv_masses", "ih1")}, w2 = {ldg_r("inv_masses", "ih2")};
        const double xc = {ldg("coords", "3 * ic + 0")}, yc = {ldg("coords", "3 * ic + 1")}, zc = {ldg("coords", "3 * ic + 2")};
        {real_t} rx0, ry0, rz0, rx1, ry1, rz1, rx2, ry2, rz2;
        gc_spatial_detail::minimum_image_delta(xc, yc, zc, {ldg("coords", "3 * ih0 + 0")}, {ldg("coords", "3 * ih0 + 1")}, {ldg("coords", "3 * ih0 + 2")}, lat, rx0, ry0, rz0);
        gc_spatial_detail::minimum_image_delta(xc, yc, zc, {ldg("coords", "3 * ih1 + 0")}, {ldg("coords", "3 * ih1 + 1")}, {ldg("coords", "3 * ih1 + 2")}, lat, rx1, ry1, rz1);
        gc_spatial_detail::minimum_image_delta(xc, yc, zc, {ldg("coords", "3 * ih2 + 0")}, {ldg("coords", "3 * ih2 + 1")}, {ldg("coords", "3 * ih2 + 2")}, lat, rx2, ry2, rz2);
        const {real_t} vcx = static_cast<{real_t}>(vels[3 * ic + 0]), vcy = static_cast<{real_t}>(vels[3 * ic + 1]), vcz = static_cast<{real_t}>(vels[3 * ic + 2]);
        const {real_t} v0x = static_cast<{real_t}>(vels[3 * ih0 + 0]), v0y = static_cast<{real_t}>(vels[3 * ih0 + 1]), v0z = static_cast<{real_t}>(vels[3 * ih0 + 2]);
        const {real_t} v1x = static_cast<{real_t}>(vels[3 * ih1 + 0]), v1y = static_cast<{real_t}>(vels[3 * ih1 + 1]), v1z = static_cast<{real_t}>(vels[3 * ih1 + 2]);
        const {real_t} v2x = static_cast<{real_t}>(vels[3 * ih2 + 0]), v2y = static_cast<{real_t}>(vels[3 * ih2 + 1]), v2z = static_cast<{real_t}>(vels[3 * ih2 + 2]);
        const {real_t} rhs0 = -(rx0 * (v0x - vcx) + ry0 * (v0y - vcy) + rz0 * (v0z - vcz));
        const {real_t} rhs1 = -(rx1 * (v1x - vcx) + ry1 * (v1y - vcy) + rz1 * (v1z - vcz));
        const {real_t} rhs2 = -(rx2 * (v2x - vcx) + ry2 * (v2y - vcy) + rz2 * (v2z - vcz));
        const {real_t} a00 = (wc + w0) * (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
        const {real_t} a01 = wc * (rx0 * rx1 + ry0 * ry1 + rz0 * rz1);
        const {real_t} a02 = wc * (rx0 * rx2 + ry0 * ry2 + rz0 * rz2);
        const {real_t} a11 = (wc + w1) * (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
        const {real_t} a12 = wc * (rx1 * rx2 + ry1 * ry2 + rz1 * rz2);
        const {real_t} a22 = (wc + w2) * (rx2 * rx2 + ry2 * ry2 + rz2 * rz2);
        const {real_t} c00 = a11 * a22 - a12 * a12;
        const {real_t} c01 = a02 * a12 - a01 * a22;
        const {real_t} c02 = a01 * a12 - a02 * a11;
        const {real_t} c11 = a00 * a22 - a02 * a02;
        const {real_t} c12 = a01 * a02 - a00 * a12;
        const {real_t} c22 = a00 * a11 - a01 * a01;
        const {real_t} det = a00 * c00 + a01 * c01 + a02 * c02;
        if ({fabs}(det) > {eps_det}) {{
          const {real_t} inv_det = 1.0{sfx} / det;
          const {real_t} k0 = (c00 * rhs0 + c01 * rhs1 + c02 * rhs2) * inv_det;
          const {real_t} k1 = (c01 * rhs0 + c11 * rhs1 + c12 * rhs2) * inv_det;
          const {real_t} k2 = (c02 * rhs0 + c12 * rhs1 + c22 * rhs2) * inv_det;
          vels[3 * ic + 0] -= {cast_d("wc * (k0 * rx0 + k1 * rx1 + k2 * rx2)")};
          vels[3 * ic + 1] -= {cast_d("wc * (k0 * ry0 + k1 * ry1 + k2 * ry2)")};
          vels[3 * ic + 2] -= {cast_d("wc * (k0 * rz0 + k1 * rz1 + k2 * rz2)")};
          vels[3 * ih0 + 0] += {cast_d("w0 * k0 * rx0")};
          vels[3 * ih0 + 1] += {cast_d("w0 * k0 * ry0")};
          vels[3 * ih0 + 2] += {cast_d("w0 * k0 * rz0")};
          vels[3 * ih1 + 0] += {cast_d("w1 * k1 * rx1")};
          vels[3 * ih1 + 1] += {cast_d("w1 * k1 * ry1")};
          vels[3 * ih1 + 2] += {cast_d("w1 * k1 * rz1")};
          vels[3 * ih2 + 0] += {cast_d("w2 * k2 * rx2")};
          vels[3 * ih2 + 1] += {cast_d("w2 * k2 * ry2")};
          vels[3 * ih2 + 2] += {cast_d("w2 * k2 * rz2")};
          handled_fast = true;
        }}
      }}
    }}

    if (!handled_fast) {{
      for (int32_t it = 0; it < nit; ++it) {{
        bool done = true;
        for (int32_t c = beg; c < end; ++c) {{
          const int32_t i = edge_indices[2 * c + 0];
          const int32_t j = edge_indices[2 * c + 1];
          const double d_tgt = edge_lengths[c];
          const double wi = inv_masses[i], wj = inv_masses[j];
          const double wsum = wi + wj;
          if (wsum <= 0.0) continue;
          double rx, ry, rz;
          gc_spatial_detail::minimum_image_delta(
              coords[3 * i + 0], coords[3 * i + 1], coords[3 * i + 2],
              coords[3 * j + 0], coords[3 * j + 1], coords[3 * j + 2], lat, rx, ry, rz);
          const double r2 = {ns}fmax(rx * rx + ry * ry + rz * rz, 1e-30);
          const double rv = rx * (vels[3 * j + 0] - vels[3 * i + 0]) +
                            ry * (vels[3 * j + 1] - vels[3 * i + 1]) +
                            rz * (vels[3 * j + 2] - vels[3 * i + 2]);
          if ({ns}fabs(rv) <= tol * d_tgt) continue;
          done = false;
          const double k = -rv / (wsum * r2);
          vels[3 * i + 0] -= wi * k * rx; vels[3 * i + 1] -= wi * k * ry; vels[3 * i + 2] -= wi * k * rz;
          vels[3 * j + 0] += wj * k * rx; vels[3 * j + 1] += wj * k * ry; vels[3 * j + 2] += wj * k * rz;
        }}
        if (done) break;
      }}
    }}"""

    if is_cuda:
        k_sym = f"{prefix}_distance_graph_vel_{prec}_kernel"
        return f"""static __global__ __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_clusters, double tol, int32_t max_iter,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ cluster_ptr, const int32_t* __restrict__ edge_indices,
    const double* __restrict__ edge_lengths, const double* __restrict__ inv_masses,
    const double* __restrict__ coords, double* __restrict__ vels) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t cl = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cl >= n_clusters) return;
{core}
}}

inline gc_spatial_detail::gpu_error_t launch_distance_graph_vel_{prec}(
    int32_t n_clusters, double tol, int32_t max_iter,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* cluster_ptr, const int32_t* edge_indices,
    const double* edge_lengths, const double* inv_masses,
    const double* coords, double* vels,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_clusters <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_clusters + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_clusters, tol, max_iter, lat, d_lattice_h12,
      cluster_ptr, edge_indices, edge_lengths, inv_masses, coords, vels);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""
    return f"""inline int eval_distance_graph_vel_{prec}(
    int32_t n_clusters, double tol, int32_t max_iter,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* lattice_h12,
    const int32_t* cluster_ptr, const int32_t* edge_indices,
    const double* edge_lengths, const double* inv_masses,
    const double* coords, double* vels) noexcept {{
  if (n_clusters <= 0) return 0;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, lattice_h12);
  for (int32_t cl = 0; cl < n_clusters; ++cl) {{
{core}
  }}
  return 0;
}}
"""


def emit_constraint_header(
    spec: ConstraintSuiteSpec | None = None,
    *,
    namespace: str = "gc_constraints",
    symbol_prefix: str = "gc_cons",
    device_target: DeviceGuardTarget = "dual_gpu",
) -> str:
    """Emit a self-contained dual C++17 / CUDA / HIP header for holonomic distance constraints."""
    cfg = spec if spec is not None else ConstraintSuiteSpec()
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))

    prelude = emit_spatial_prelude(
        target="dual", detail_namespace="gc_spatial_detail", include_headers=False
    )

    cuda_blocks: list[str] = []
    cpu_blocks: list[str] = []
    for prec in _unique_precisions(cfg.precisions):
        cuda_blocks.append(
            _emit_rigid_triangle_pos(
                prec=prec,
                target="cuda",
                prefix=f"{symbol_prefix}_cu",
                block_threads=cfg.block_threads,
            )
        )
        cuda_blocks.append(
            _emit_rigid_triangle_vel(
                prec=prec,
                target="cuda",
                prefix=f"{symbol_prefix}_cu",
                block_threads=cfg.block_threads,
            )
        )
        cuda_blocks.append(
            _emit_distance_graph_pos(
                prec=prec,
                target="cuda",
                prefix=f"{symbol_prefix}_cu",
                block_threads=cfg.block_threads,
            )
        )
        cuda_blocks.append(
            _emit_distance_graph_vel(
                prec=prec,
                target="cuda",
                prefix=f"{symbol_prefix}_cu",
                block_threads=cfg.block_threads,
            )
        )
    cpu_blocks.append(
        _emit_rigid_triangle_pos(
            prec="fp64",
            target="cpp",
            prefix=f"{symbol_prefix}_cpu",
            block_threads=cfg.block_threads,
        )
    )
    cpu_blocks.append(
        _emit_rigid_triangle_vel(
            prec="fp64",
            target="cpp",
            prefix=f"{symbol_prefix}_cpu",
            block_threads=cfg.block_threads,
        )
    )
    cpu_blocks.append(
        _emit_distance_graph_pos(
            prec="fp64",
            target="cpp",
            prefix=f"{symbol_prefix}_cpu",
            block_threads=cfg.block_threads,
        )
    )
    cpu_blocks.append(
        _emit_distance_graph_vel(
            prec="fp64",
            target="cpp",
            prefix=f"{symbol_prefix}_cpu",
            block_threads=cfg.block_threads,
        )
    )

    gpu_inc = emit_gpu_header_includes(device_target)
    gpu_guard = gpu_guard_macro(device_target)
    return (
        "// AUTO-GENERATED BY generative-compiler (tensor.constraint_kernel)\n"
        "// Domain-agnostic 3D holonomic distance constraint projection CUDA/HIP/C++17 kernels.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        f"{gpu_inc}\n"
        f"{ns_open}\n\n"
        f"{prelude}\n"
        f"{gpu_guard}\n"
        + "\n".join(cuda_blocks)
        + "\n#endif\n\n"
        + "\n".join(cpu_blocks)
        + f"\n\n{ns_close}\n"
    )


__all__ = [
    "ConstraintPrecision",
    "ConstraintSuiteSpec",
    "emit_constraint_header",
]
