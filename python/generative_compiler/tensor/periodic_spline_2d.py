"""Domain-agnostic 2D periodic bicubic spline compiler over paired 4-point twist invariants.

Compiles a pure mathematical 2D periodic C^1 bicubic Catmull-Rom spline evaluated on
pairs of 4-vertex signed twist angles ``(phi_1, phi_2) in [-pi, pi)^2`` into dual
CUDA and host C++17 kernels with exact analytical gradients (via TensorIR symbolic
differentiation of the Catmull-Rom cubic basis) and 6-component affine strain stress.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass
from fractions import Fraction

from ._cuda_spatial_prelude import (
    DeviceGuardTarget,
    emit_gpu_header_includes,
    emit_spatial_prelude,
    gpu_guard_macro,
)
from .ad_program import COTANGENT_PREFIX, transpose_program
from .ir import Node, add, constant, input_tensor, multiply
from .optimize import optimize, prepare_for_backend, prune_ad_zero_branches
from .program import Program
from .scalar_cpp import emit_scalar_cpp
from .types import TensorSpec

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_ident(name: str, label: str) -> None:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid C++ identifier for {label}: {name!r}")


@dataclass(frozen=True)
class TwistSpline2DSpec:
    """Configuration for a 2D periodic bicubic Catmull-Rom spline over paired twists."""

    name: str
    block_threads: int = 128

    def __post_init__(self) -> None:
        _validate_ident(self.name, "TwistSpline2DSpec.name")
        if self.block_threads <= 0 or (self.block_threads % 32) != 0:
            raise ValueError(
                f"block_threads must be a positive multiple of 32, got {self.block_threads}"
            )


def _build_catmull_rom_basis_program() -> Program:
    """Build 1D cubic Catmull-Rom basis weights w0..w3 and symbolic derivatives dw0..dw3."""
    s_diff = TensorSpec((), dtype="float64", role="input", differentiable=True)
    s_const = TensorSpec((), dtype="float64", role="constant")
    u = input_tensor("u", s_diff)
    u2 = multiply(u, u)
    u3 = multiply(u2, u)
    half = constant(Fraction(1, 2), s_const)
    w0 = multiply(
        half,
        add(
            add(
                multiply(constant(Fraction(-1), s_const), u),
                multiply(constant(Fraction(2), s_const), u2),
            ),
            multiply(constant(Fraction(-1), s_const), u3),
        ),
    )
    w1 = multiply(
        half,
        add(
            add(
                constant(Fraction(2), s_const),
                multiply(constant(Fraction(-5), s_const), u2),
            ),
            multiply(constant(Fraction(3), s_const), u3),
        ),
    )
    w2 = multiply(
        half,
        add(
            add(u, multiply(constant(Fraction(4), s_const), u2)),
            multiply(constant(Fraction(-3), s_const), u3),
        ),
    )
    w3 = multiply(half, add(multiply(constant(Fraction(-1), s_const), u2), u3))

    outs: dict[str, Node] = {"w0": w0, "w1": w1, "w2": w2, "w3": w3}
    for k, node in (("w0", w0), ("w1", w1), ("w2", w2), ("w3", w3)):
        vjp = transpose_program(Program({k: node}), (k,), inputs=("u",))
        cot_name = f"{COTANGENT_PREFIX}{k}"
        one = constant(Fraction(1), s_const)
        memo: dict[Node, Node] = {}

        def _subst(nd: Node) -> Node:
            if nd in memo:
                return memo[nd]
            if nd.op == "input" and str(nd.attrs["name"]) == cot_name:
                res = one
            elif nd.op == "input" and str(nd.attrs["name"]) == "u":
                res = u
            elif nd.op == "input":
                res = nd
            else:
                res = Node(
                    nd.op,
                    tuple(_subst(inp) for inp in nd.inputs),
                    nd.spec,
                    nd.attributes,
                )
            memo[nd] = res
            return res

        outs[f"d{k}"] = _subst(vjp.program.outputs[f"{COTANGENT_PREFIX}u"])
    return prepare_for_backend(
        optimize(prune_ad_zero_branches(Program(outs))), "scalar"
    )


def _emit_twist_helper(qual: str, fn_name: str, *, use_cuda_math: bool) -> str:
    fmax_fn = "fmax" if use_cuda_math else "std::fmax"
    sqrt_fn = "sqrt" if use_cuda_math else "std::sqrt"
    atan2_fn = "atan2" if use_cuda_math else "std::atan2"
    return f"""static {qual} double {fn_name}(
    int32_t i, int32_t j, int32_t k, int32_t l,
    const gc_spatial_detail::Lattice3D& lat,
    const double* __restrict__ x,
    double& b1x, double& b1y, double& b1z,
    double& b2x, double& b2y, double& b2z,
    double& b3x, double& b3y, double& b3z,
    double& gix, double& giy, double& giz,
    double& gjx, double& gjy, double& gjz,
    double& gkx, double& gky, double& gkz,
    double& glx, double& gly, double& glz) noexcept {{
  gc_spatial_detail::minimum_image_delta(
      x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
      x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], lat, b1x, b1y, b1z);
  gc_spatial_detail::minimum_image_delta(
      x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
      x[3 * k + 0], x[3 * k + 1], x[3 * k + 2], lat, b2x, b2y, b2z);
  gc_spatial_detail::minimum_image_delta(
      x[3 * k + 0], x[3 * k + 1], x[3 * k + 2],
      x[3 * l + 0], x[3 * l + 1], x[3 * l + 2], lat, b3x, b3y, b3z);

  const double mx = b1y * b2z - b1z * b2y;
  const double my = b1z * b2x - b1x * b2z;
  const double mz = b1x * b2y - b1y * b2x;
  const double nx = b2y * b3z - b2z * b3y;
  const double ny = b2z * b3x - b2x * b3z;
  const double nz = b2x * b3y - b2y * b3x;

  const double b2_sq = {fmax_fn}(b2x * b2x + b2y * b2y + b2z * b2z, 1e-30);
  const double b2_norm = {sqrt_fn}(b2_sq);
  const double inv_b2_sq = 1.0 / b2_sq;
  const double m_sq = {fmax_fn}(mx * mx + my * my + mz * mz, 1e-30);
  const double n_sq = {fmax_fn}(nx * nx + ny * ny + nz * nz, 1e-30);

  const double phi = {atan2_fn}(
      b2_norm * (b1x * nx + b1y * ny + b1z * nz),
      mx * nx + my * ny + mz * nz);
  const double sm = -b2_norm / m_sq;
  const double sn = b2_norm / n_sq;
  gix = sm * mx; giy = sm * my; giz = sm * mz;
  glx = sn * nx; gly = sn * ny; glz = sn * nz;
  const double c12 = (b1x * b2x + b1y * b2y + b1z * b2z) * inv_b2_sq;
  const double c32 = (b3x * b2x + b3y * b2y + b3z * b2z) * inv_b2_sq;
  gjx = -(1.0 + c12) * gix + c32 * glx;
  gjy = -(1.0 + c12) * giy + c32 * gly;
  gjz = -(1.0 + c12) * giz + c32 * glz;
  gkx = -(gix + gjx + glx);
  gky = -(giy + gjy + gly);
  gkz = -(giz + gjz + glz);
  return phi;
}}
"""


def _emit_cuda_spec(
    spec: TwistSpline2DSpec, *, basis_fn: str, twist_fn: str, prefix: str
) -> str:
    k_sym = f"{prefix}_{spec.name}_fp64_kernel"
    bt = spec.block_threads
    return f"""static __global__ __launch_bounds__({bt}) void {k_sym}(
    int32_t n_items, int32_t grid_dim,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ d_indices9,
    const double* __restrict__ d_tables,
    const double* __restrict__ d_x,
    double* __restrict__ d_grad,
    double* __restrict__ d_val,
    double* __restrict__ d_sym6) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double val_acc = 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;

  if (c < n_items && grid_dim >= 4) {{
    const int32_t i1 = d_indices9[9 * c + 0], j1 = d_indices9[9 * c + 1],
                  k1 = d_indices9[9 * c + 2], l1 = d_indices9[9 * c + 3];
    const int32_t i2 = d_indices9[9 * c + 4], j2 = d_indices9[9 * c + 5],
                  k2 = d_indices9[9 * c + 6], l2 = d_indices9[9 * c + 7];
    const int32_t tab_id = d_indices9[9 * c + 8];

    double a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z;
    double gi1x, gi1y, gi1z, gj1x, gj1y, gj1z, gk1x, gk1y, gk1z, gl1x, gl1y, gl1z;
    const double phi = {twist_fn}(
        i1, j1, k1, l1, lat, d_x,
        a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z,
        gi1x, gi1y, gi1z, gj1x, gj1y, gj1z, gk1x, gk1y, gk1z, gl1x, gl1y, gl1z);

    double c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z;
    double gi2x, gi2y, gi2z, gj2x, gj2y, gj2z, gk2x, gk2y, gk2z, gl2x, gl2y, gl2z;
    const double psi = {twist_fn}(
        i2, j2, k2, l2, lat, d_x,
        c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z,
        gi2x, gi2y, gi2z, gj2x, gj2y, gj2z, gk2x, gk2y, gk2z, gl2x, gl2y, gl2z);

    constexpr double kPi = 3.1415926535897932384626433832795;
    const double inv_step = static_cast<double>(grid_dim) / (2.0 * kPi);
    const double s_phi = (phi + kPi) * inv_step;
    const double s_psi = (psi + kPi) * inv_step;
    const int32_t p0 = static_cast<int32_t>(floor(s_phi));
    const int32_t q0 = static_cast<int32_t>(floor(s_psi));
    const double u = s_phi - static_cast<double>(p0);
    const double v = s_psi - static_cast<double>(q0);

    double wu[4], dwu[4], wv[4], dwv[4];
    {basis_fn}(u, wu[0], wu[1], wu[2], wu[3], dwu[0], dwu[1], dwu[2], dwu[3]);
    {basis_fn}(v, wv[0], wv[1], wv[2], wv[3], dwv[0], dwv[1], dwv[2], dwv[3]);

    const double* tab = d_tables + static_cast<size_t>(tab_id) * grid_dim * grid_dim;
    double dval_dphi = 0.0, dval_dpsi = 0.0;
    for (int a = 0; a < 4; ++a) {{
      int32_t ip = (p0 + a - 1) % grid_dim;
      if (ip < 0) ip += grid_dim;
      for (int b = 0; b < 4; ++b) {{
        int32_t iq = (q0 + b - 1) % grid_dim;
        if (iq < 0) iq += grid_dim;
        const double tv = tab[ip * grid_dim + iq];
        val_acc += wu[a] * wv[b] * tv;
        dval_dphi += dwu[a] * wv[b] * tv;
        dval_dpsi += wu[a] * dwv[b] * tv;
      }}
    }}
    const double neg_dphi = -dval_dphi * inv_step;
    const double neg_dpsi = -dval_dpsi * inv_step;

    const double fi1x = neg_dphi * gi1x, fi1y = neg_dphi * gi1y, fi1z = neg_dphi * gi1z;
    const double fj1x = neg_dphi * gj1x, fj1y = neg_dphi * gj1y, fj1z = neg_dphi * gj1z;
    const double fk1x = neg_dphi * gk1x, fk1y = neg_dphi * gk1y, fk1z = neg_dphi * gk1z;
    const double fl1x = neg_dphi * gl1x, fl1y = neg_dphi * gl1y, fl1z = neg_dphi * gl1z;

    const double fi2x = neg_dpsi * gi2x, fi2y = neg_dpsi * gi2y, fi2z = neg_dpsi * gi2z;
    const double fj2x = neg_dpsi * gj2x, fj2y = neg_dpsi * gj2y, fj2z = neg_dpsi * gj2z;
    const double fk2x = neg_dpsi * gk2x, fk2y = neg_dpsi * gk2y, fk2z = neg_dpsi * gk2z;
    const double fl2x = neg_dpsi * gl2x, fl2y = neg_dpsi * gl2y, fl2z = neg_dpsi * gl2z;

    atomicAdd(d_grad + 3 * i1 + 0, fi1x); atomicAdd(d_grad + 3 * i1 + 1, fi1y); atomicAdd(d_grad + 3 * i1 + 2, fi1z);
    atomicAdd(d_grad + 3 * j1 + 0, fj1x); atomicAdd(d_grad + 3 * j1 + 1, fj1y); atomicAdd(d_grad + 3 * j1 + 2, fj1z);
    atomicAdd(d_grad + 3 * k1 + 0, fk1x); atomicAdd(d_grad + 3 * k1 + 1, fk1y); atomicAdd(d_grad + 3 * k1 + 2, fk1z);
    atomicAdd(d_grad + 3 * l1 + 0, fl1x); atomicAdd(d_grad + 3 * l1 + 1, fl1y); atomicAdd(d_grad + 3 * l1 + 2, fl1z);

    atomicAdd(d_grad + 3 * i2 + 0, fi2x); atomicAdd(d_grad + 3 * i2 + 1, fi2y); atomicAdd(d_grad + 3 * i2 + 2, fi2z);
    atomicAdd(d_grad + 3 * j2 + 0, fj2x); atomicAdd(d_grad + 3 * j2 + 1, fj2y); atomicAdd(d_grad + 3 * j2 + 2, fj2z);
    atomicAdd(d_grad + 3 * k2 + 0, fk2x); atomicAdd(d_grad + 3 * k2 + 1, fk2y); atomicAdd(d_grad + 3 * k2 + 2, fk2z);
    atomicAdd(d_grad + 3 * l2 + 0, fl2x); atomicAdd(d_grad + 3 * l2 + 1, fl2y); atomicAdd(d_grad + 3 * l2 + 2, fl2z);

    if (d_sym6 != nullptr) {{
      const double rl1x = a2x + a3x, rl1y = a2y + a3y, rl1z = a2z + a3z;
      const double rl2x = c2x + c3x, rl2y = c2y + c3y, rl2z = c2z + c3z;
      s0 = (-a1x) * fi1x + a2x * fk1x + rl1x * fl1x + (-c1x) * fi2x + c2x * fk2x + rl2x * fl2x;
      s1 = (-a1y) * fi1y + a2y * fk1y + rl1y * fl1y + (-c1y) * fi2y + c2y * fk2y + rl2y * fl2y;
      s2 = (-a1z) * fi1z + a2z * fk1z + rl1z * fl1z + (-c1z) * fi2z + c2z * fk2z + rl2z * fl2z;
      s3 = (-a1x) * fi1y + a2x * fk1y + rl1x * fl1y + (-c1x) * fi2y + c2x * fk2y + rl2x * fl2y;
      s4 = (-a1x) * fi1z + a2x * fk1z + rl1x * fl1z + (-c1x) * fi2z + c2x * fk2z + rl2x * fl2z;
      s5 = (-a1y) * fi1z + a2y * fk1z + rl1y * fl1z + (-c1y) * fi2z + c2y * fk2z + rl2y * fl2z;
    }}
  }}
  if (d_val != nullptr) gc_spatial_detail::reduce_scalar_warp(val_acc, d_val);
  if (d_sym6 != nullptr) gc_spatial_detail::reduce_sym_tensor6_cta(s0, s1, s2, s3, s4, s5, d_sym6);
}}

inline gc_spatial_detail::gpu_error_t launch_{spec.name}_fp64(
    int32_t n_items, int32_t grid_dim,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* d_indices9, const double* d_tables, const double* d_x,
    double* d_grad, double* d_val, double* d_sym6,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_items <= 0 || grid_dim < 4) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_items + {bt - 1}) / {bt};
  {k_sym}<<<grid, {bt}, 0, stream>>>(
      n_items, grid_dim, lat, d_lattice_h12, d_indices9, d_tables, d_x, d_grad, d_val, d_sym6);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""


def _emit_host_spec(spec: TwistSpline2DSpec, *, basis_fn: str, twist_fn: str) -> str:
    return f"""inline void step_{spec.name}_fp64(
    int32_t grid_dim,
    const gc_spatial_detail::Lattice3D& lat,
    const int32_t* idx9,
    const double* tables,
    const double* x,
    double* grad,
    double& val_out,
    double* sym6_out) noexcept {{
  if (grid_dim < 4) return;
  const int32_t i1 = idx9[0], j1 = idx9[1], k1 = idx9[2], l1 = idx9[3];
  const int32_t i2 = idx9[4], j2 = idx9[5], k2 = idx9[6], l2 = idx9[7];
  const int32_t tab_id = idx9[8];

  double a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z;
  double gi1x, gi1y, gi1z, gj1x, gj1y, gj1z, gk1x, gk1y, gk1z, gl1x, gl1y, gl1z;
  const double phi = {twist_fn}(
      i1, j1, k1, l1, lat, x,
      a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z,
      gi1x, gi1y, gi1z, gj1x, gj1y, gj1z, gk1x, gk1y, gk1z, gl1x, gl1y, gl1z);

  double c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z;
  double gi2x, gi2y, gi2z, gj2x, gj2y, gj2z, gk2x, gk2y, gk2z, gl2x, gl2y, gl2z;
  const double psi = {twist_fn}(
      i2, j2, k2, l2, lat, x,
      c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z,
      gi2x, gi2y, gi2z, gj2x, gj2y, gj2z, gk2x, gk2y, gk2z, gl2x, gl2y, gl2z);

  constexpr double kPi = 3.1415926535897932384626433832795;
  const double inv_step = static_cast<double>(grid_dim) / (2.0 * kPi);
  const double s_phi = (phi + kPi) * inv_step;
  const double s_psi = (psi + kPi) * inv_step;
  const int32_t p0 = static_cast<int32_t>(std::floor(s_phi));
  const int32_t q0 = static_cast<int32_t>(std::floor(s_psi));
  const double u = s_phi - static_cast<double>(p0);
  const double v = s_psi - static_cast<double>(q0);

  double wu[4], dwu[4], wv[4], dwv[4];
  {basis_fn}(u, wu[0], wu[1], wu[2], wu[3], dwu[0], dwu[1], dwu[2], dwu[3]);
  {basis_fn}(v, wv[0], wv[1], wv[2], wv[3], dwv[0], dwv[1], dwv[2], dwv[3]);

  const double* tab = tables + static_cast<size_t>(tab_id) * grid_dim * grid_dim;
  double val = 0.0, dval_dphi = 0.0, dval_dpsi = 0.0;
  for (int a = 0; a < 4; ++a) {{
    int32_t ip = (p0 + a - 1) % grid_dim;
    if (ip < 0) ip += grid_dim;
    for (int b = 0; b < 4; ++b) {{
      int32_t iq = (q0 + b - 1) % grid_dim;
      if (iq < 0) iq += grid_dim;
      const double tv = tab[ip * grid_dim + iq];
      val += wu[a] * wv[b] * tv;
      dval_dphi += dwu[a] * wv[b] * tv;
      dval_dpsi += wu[a] * dwv[b] * tv;
    }}
  }}
  val_out += val;
  const double neg_dphi = -dval_dphi * inv_step;
  const double neg_dpsi = -dval_dpsi * inv_step;

  const double fi1x = neg_dphi * gi1x, fi1y = neg_dphi * gi1y, fi1z = neg_dphi * gi1z;
  const double fj1x = neg_dphi * gj1x, fj1y = neg_dphi * gj1y, fj1z = neg_dphi * gj1z;
  const double fk1x = neg_dphi * gk1x, fk1y = neg_dphi * gk1y, fk1z = neg_dphi * gk1z;
  const double fl1x = neg_dphi * gl1x, fl1y = neg_dphi * gl1y, fl1z = neg_dphi * gl1z;

  const double fi2x = neg_dpsi * gi2x, fi2y = neg_dpsi * gi2y, fi2z = neg_dpsi * gi2z;
  const double fj2x = neg_dpsi * gj2x, fj2y = neg_dpsi * gj2y, fj2z = neg_dpsi * gj2z;
  const double fk2x = neg_dpsi * gk2x, fk2y = neg_dpsi * gk2y, fk2z = neg_dpsi * gk2z;
  const double fl2x = neg_dpsi * gl2x, fl2y = neg_dpsi * gl2y, fl2z = neg_dpsi * gl2z;

  grad[3 * i1 + 0] += fi1x; grad[3 * i1 + 1] += fi1y; grad[3 * i1 + 2] += fi1z;
  grad[3 * j1 + 0] += fj1x; grad[3 * j1 + 1] += fj1y; grad[3 * j1 + 2] += fj1z;
  grad[3 * k1 + 0] += fk1x; grad[3 * k1 + 1] += fk1y; grad[3 * k1 + 2] += fk1z;
  grad[3 * l1 + 0] += fl1x; grad[3 * l1 + 1] += fl1y; grad[3 * l1 + 2] += fl1z;

  grad[3 * i2 + 0] += fi2x; grad[3 * i2 + 1] += fi2y; grad[3 * i2 + 2] += fi2z;
  grad[3 * j2 + 0] += fj2x; grad[3 * j2 + 1] += fj2y; grad[3 * j2 + 2] += fj2z;
  grad[3 * k2 + 0] += fk2x; grad[3 * k2 + 1] += fk2y; grad[3 * k2 + 2] += fk2z;
  grad[3 * l2 + 0] += fl2x; grad[3 * l2 + 1] += fl2y; grad[3 * l2 + 2] += fl2z;

  if (sym6_out != nullptr) {{
    const double rl1x = a2x + a3x, rl1y = a2y + a3y, rl1z = a2z + a3z;
    const double rl2x = c2x + c3x, rl2y = c2y + c3y, rl2z = c2z + c3z;
    sym6_out[0] += (-a1x) * fi1x + a2x * fk1x + rl1x * fl1x + (-c1x) * fi2x + c2x * fk2x + rl2x * fl2x;
    sym6_out[1] += (-a1y) * fi1y + a2y * fk1y + rl1y * fl1y + (-c1y) * fi2y + c2y * fk2y + rl2y * fl2y;
    sym6_out[2] += (-a1z) * fi1z + a2z * fk1z + rl1z * fl1z + (-c1z) * fi2z + c2z * fk2z + rl2z * fl2z;
    sym6_out[3] += (-a1x) * fi1y + a2x * fk1y + rl1x * fl1y + (-c1x) * fi2y + c2x * fk2y + rl2x * fl2y;
    sym6_out[4] += (-a1x) * fi1z + a2x * fk1z + rl1x * fl1z + (-c1x) * fi2z + c2x * fk2z + rl2x * fl2z;
    sym6_out[5] += (-a1y) * fi1z + a2y * fk1z + rl1y * fl1z + (-c1y) * fi2z + c2y * fk2z + rl2y * fl2z;
  }}
}}

inline void eval_{spec.name}_fp64(
    int32_t n_items, int32_t grid_dim,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const int32_t* indices9, const double* tables, const double* x,
    double* grad, double* val_out, double* sym6_out) noexcept {{
  if (n_items <= 0 || grid_dim < 4) return;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, nullptr);
  double val_acc = 0.0;
  for (int32_t c = 0; c < n_items; ++c) {{
    step_{spec.name}_fp64(grid_dim, lat, indices9 + 9 * c, tables, x, grad, val_acc, sym6_out);
  }}
  if (val_out != nullptr) *val_out += val_acc;
}}
"""


def emit_periodic_spline_2d_header(
    specs: typing.Sequence[TwistSpline2DSpec],
    *,
    namespace: str = "gc_spline_2d",
    symbol_prefix: str = "gc_sp2d",
    device_target: DeviceGuardTarget = "dual_gpu",
) -> str:
    """Emit a self-contained dual C++17 / CUDA / HIP header for 2D periodic bicubic splines."""
    if not specs:
        raise ValueError("specs must be non-empty")
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate TwistSpline2DSpec name: {sp.name!r}")
        seen.add(sp.name)

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))
    spatial_prelude = emit_spatial_prelude(
        target="dual", detail_namespace="gc_spatial_detail", include_headers=False
    )

    basis_prog = _build_catmull_rom_basis_program()
    out_ord = ("w0", "w1", "w2", "w3", "dw0", "dw1", "dw2", "dw3")
    cu_basis_fn = f"{symbol_prefix}_cu_catmull_rom"
    cpu_basis_fn = f"{symbol_prefix}_cpu_catmull_rom"
    cu_twist_fn = f"{symbol_prefix}_cu_twist_geom"
    cpu_twist_fn = f"{symbol_prefix}_cpu_twist_geom"

    cu_basis = emit_scalar_cpp(
        basis_prog,
        function_name=cu_basis_fn,
        input_order=("u",),
        output_order=out_ord,
        target="cuda",
        scalar_type="double",
        schedule="min_register",
        fused_accumulation=True,
        caller_owned_checks=True,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
    ).replace("static inline void ", "static __device__ __forceinline__ void ", 1)
    cpu_basis = emit_scalar_cpp(
        basis_prog,
        function_name=cpu_basis_fn,
        input_order=("u",),
        output_order=out_ord,
        target="cpp",
        scalar_type="double",
        schedule="min_register",
        fused_accumulation=True,
        caller_owned_checks=True,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
    )
    cu_twist = _emit_twist_helper(
        "__device__ __forceinline__", cu_twist_fn, use_cuda_math=True
    )
    cpu_twist = _emit_twist_helper("inline", cpu_twist_fn, use_cuda_math=False)

    cuda_blocks = [
        _emit_cuda_spec(
            sp, basis_fn=cu_basis_fn, twist_fn=cu_twist_fn, prefix=f"{symbol_prefix}_cu"
        )
        for sp in specs
    ]
    cpu_blocks = [
        _emit_host_spec(sp, basis_fn=cpu_basis_fn, twist_fn=cpu_twist_fn)
        for sp in specs
    ]

    gpu_inc = emit_gpu_header_includes(device_target)
    gpu_guard = gpu_guard_macro(device_target)
    return (
        "// AUTO-GENERATED BY generative-compiler (tensor.periodic_spline_2d)\n"
        "// Domain-agnostic 2D periodic bicubic Catmull-Rom spline over paired 4-point twists.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        f"{gpu_inc}\n"
        f"{ns_open}\n\n"
        f"{spatial_prelude}\n"
        f"{gpu_guard}\n"
        f"{cu_basis}\n"
        f"{cu_twist}\n" + "\n".join(cuda_blocks) + "\n#endif\n\n"
        f"{cpu_basis}\n"
        f"{cpu_twist}\n" + "\n".join(cpu_blocks) + f"\n\n{ns_close}\n"
    )


__all__ = [
    "TwistSpline2DSpec",
    "emit_periodic_spline_2d_header",
]
