"""Domain-agnostic dense cross-set radial & Fourier Gram/contraction CUDA + C++17 compiler.

Compiles declarative TensorIR radial scalar laws ``K(r, p)`` (differentiated
symbolically via ``transpose_program``) into dual CUDA + host C++17 headers for:

1. ``FourierGramSpec`` — trigonometric basis projections, symmetric weighted
   Fourier Gram matrices with radial self-pair correction, and exact analytical
   negative gradients of the quadratic form ``0.5 * scale * q^T G(x) q``:
   - ``launch_<name>_trig`` / ``eval_<name>_trig_fp64``:
     ``cos[k, i] = cos(k_k . x_i)``, ``sin[k, i] = sin(k_k . x_i)`` via ``sincos``.
   - ``launch_<name>_gram`` / ``eval_<name>_gram_fp64``:
     ``G[i, j] = out_scale * (bg + sum_k w_k (C_{k,i} C_{k,j} + S_{k,i} S_{k,j})
     + delta_{ij} * diag_shift - (1 - delta_{ij}) * K(r_{ij}, alpha))``.
   - ``launch_<name>_project`` / ``eval_<name>_project_fp64``:
     ``S_c[k] = sum_i q_i C_{k,i}``, ``S_s[k] = sum_i q_i S_{k,i}``.
   - ``launch_<name>_grad`` / ``eval_<name>_grad_fp64``:
     ``g_i = scale * sum_k w_k q_i (S_{k,i} S_c[k] - C_{k,i} S_s[k]) k_k
           + scale * q_i * sum_{j != i} q_j (K'(r_{ij}, alpha) / r_{ij}) (x_i - x_j)``.

2. ``DenseCrossPairSpec`` — dense bipartite cross-set ``M x N`` radial kernel
   potential reductions and exact paired gradients (with optional device-side
   count pointer and indexed scatter-add):
   - ``launch_<name>_potential`` / ``eval_<name>_potential_fp64``:
     ``out_a[i] = out_scale * (base_a[i] + offset + coeff * sum_j w_b[j] K(r_{ij}, beta))``.
   - ``launch_<name>_grad_a`` / ``eval_<name>_grad_a_fp64``:
     accumulates ``coeff * w_a[i] * sum_j w_b[j] (K'(r_{ij}, beta) / r_{ij}) (x_a[i] - x_b[j])``
     into ``out_grad_a[3*i..]``.
   - ``launch_<name>_grad_b_scatter`` / ``eval_<name>_grad_b_scatter_fp64``:
     scatters ``base_scale * base_grad_b[3*m..] - coeff * w_b[m] * sum_i w_a[i]
     (K'(r_{im}, beta) / r_{im}) (x_a[i] - x_b[m])`` into ``out_grad[3*idx_b[m]..]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._cuda_spatial_prelude import (
    DeviceGuardTarget,
    emit_gpu_header_includes,
    gpu_guard_macro,
)
from .ad_program import COTANGENT_PREFIX, transpose_program
from .ir import Node, constant, input_tensor
from .optimize import optimize, prepare_for_backend, prune_ad_zero_branches
from .program import Program, rebuild_program
from .scalar_cpp import emit_scalar_cpp
from .types import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Sequence

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_RADIAL_INPUTS = frozenset({"r", "param"})


def _validate_ident(name: str, label: str) -> None:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid C++ identifier for {label}: {name!r}")


def _canon_nondiff(program: Program) -> Program:
    memo: dict[Node, Node] = {}

    def clone(node: Node) -> Node:
        if node in memo:
            return memo[node]
        spec = replace(node.spec, differentiable=False)
        out = Node(
            node.op,
            tuple(clone(inp) for inp in node.inputs),
            spec,
            node.attributes,
        )
        memo[node] = out
        return out

    return Program({k: clone(v) for k, v in program.outputs.items()})


def _compile_radial_val_and_deriv(
    radial_program: Program,
) -> tuple[Program, Program, tuple[str, ...], tuple[str, ...]]:
    """Symbolically differentiate ``K(r, param)`` w.r.t. ``r`` via ``transpose_program``."""
    if set(radial_program.outputs.keys()) != {"value"}:
        raise ValueError(
            "radial_program must define single output 'value', "
            f"got {sorted(radial_program.outputs.keys())}"
        )
    r_nodes: list[Node] = []
    for nd in radial_program.live_nodes:
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            if nm not in _ALLOWED_RADIAL_INPUTS:
                raise ValueError(
                    f"Unsupported input {nm!r} in radial_program; "
                    f"allowed={sorted(_ALLOWED_RADIAL_INPUTS)}"
                )
            if nm == "r":
                r_nodes.append(nd)
    if not r_nodes:
        raise ValueError("radial_program must reference differentiable input 'r'")

    val_prog = prepare_for_backend(
        optimize(_canon_nondiff(radial_program)),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )

    diff_repl: dict[Node, Node] = {}
    for nd in radial_program.live_nodes:
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            diff_repl[nd] = input_tensor(
                nm,
                TensorSpec(
                    (), dtype="float64", role="input", differentiable=(nm == "r")
                ),
            )
    diff_prog = rebuild_program(
        radial_program,
        diff_repl,
        recompute_differentiable=True,
        preserve_provenance=False,
    )
    vjp = transpose_program(
        diff_prog,
        ("value",),
        inputs=("r",),
        allow_comparison_where=True,
    )
    seed_in = f"{COTANGENT_PREFIX}value"
    seed_one = constant(1, TensorSpec((), dtype="float64", role="constant"))
    seeded_prog = prune_ad_zero_branches(
        rebuild_program(
            vjp.program,
            {
                nd: seed_one
                for nd in vjp.program.live_nodes
                if nd.op == "input" and str(nd.attrs["name"]) == seed_in
            },
            recompute_differentiable=False,
            preserve_provenance=False,
        )
    )
    cot_key = f"{COTANGENT_PREFIX}r"
    if cot_key not in seeded_prog.outputs:
        raise ValueError(
            f"Failed to extract dr derivative from transpose_program outputs: "
            f"{sorted(seeded_prog.outputs.keys())}"
        )
    deriv_prog = prepare_for_backend(
        optimize(
            prune_ad_zero_branches(
                _canon_nondiff(Program({"dval_dr": seeded_prog.outputs[cot_key]}))
            )
        ),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    val_in_set = {
        str(nd.attrs["name"]) for nd in val_prog.live_nodes if nd.op == "input"
    }
    deriv_in_set = {
        str(nd.attrs["name"]) for nd in deriv_prog.live_nodes if nd.op == "input"
    }
    val_inputs = tuple(nm for nm in ("r", "param") if nm in val_in_set)
    deriv_inputs = tuple(nm for nm in ("r", "param") if nm in deriv_in_set)
    return val_prog, deriv_prog, val_inputs, deriv_inputs


def _emit_radial_device_helpers(
    prefix: str,
    val_prog: Program,
    deriv_prog: Program,
    val_inputs: tuple[str, ...],
    deriv_inputs: tuple[str, ...],
) -> list[str]:
    def _emit_target(target: str) -> list[str]:
        qual = "__device__ __forceinline__" if target == "cuda" else "inline"
        tgt = "cuda" if target == "cuda" else "cpp"
        val_fn = emit_scalar_cpp(
            val_prog,
            function_name=f"{prefix}_val_impl_{tgt}",
            input_order=val_inputs,
            output_order=("value",),
            target=tgt,
            scalar_type="double",
            schedule="min_register",
            fused_accumulation=True,
            caller_owned_checks=True,
            direct_scaled_bilinear=True,
            reciprocal_cse=True,
            inline_constants=True,
            prune_dead_locals=True,
            rational_power_lowering=True,
            allow_where=True,
        ).replace("static inline void ", f"static {qual} void ", 1)
        deriv_fn = emit_scalar_cpp(
            deriv_prog,
            function_name=f"{prefix}_dval_impl_{tgt}",
            input_order=deriv_inputs,
            output_order=("dval_dr",),
            target=tgt,
            scalar_type="double",
            schedule="min_register",
            fused_accumulation=True,
            caller_owned_checks=True,
            direct_scaled_bilinear=True,
            reciprocal_cse=True,
            inline_constants=True,
            prune_dead_locals=True,
            rational_power_lowering=True,
            allow_where=True,
        ).replace("static inline void ", f"static {qual} void ", 1)
        val_call_args = ", ".join([*val_inputs, "val_out"])
        deriv_call_args = ", ".join([*deriv_inputs, "dval_out"])
        unused_val = "" if "param" in val_inputs else "  (void)param;\n"
        unused_deriv = "" if "param" in deriv_inputs else "  (void)param;\n"
        return [
            val_fn,
            deriv_fn,
            f"static {qual} double {prefix}_val_{tgt}(double r, double param) {{",
            f"{unused_val}  double val_out = 0.0;",
            f"  {prefix}_val_impl_{tgt}({val_call_args});",
            "  return val_out;",
            "}",
            f"static {qual} double {prefix}_dval_dr_{tgt}(double r, double param) {{",
            f"{unused_deriv}  double dval_out = 0.0;",
            f"  {prefix}_dval_impl_{tgt}({deriv_call_args});",
            "  return dval_out;",
            "}",
        ]

    return [
        *_emit_target("cpp"),
        "#if defined(__CUDACC__) || defined(__HIPCC__)",
        *_emit_target("cuda"),
        "#endif",
        "",
    ]


@dataclass(frozen=True)
class FourierGramSpec:
    """Specification for trigonometric basis + symmetric Fourier Gram + gradient kernels."""

    name: str
    radial_program: Program
    gram_block_threads: int = 128
    grad_block_threads: int = 256

    def __post_init__(self) -> None:
        _validate_ident(self.name, "FourierGramSpec.name")
        if (
            self.gram_block_threads <= 0
            or (self.gram_block_threads & (self.gram_block_threads - 1)) != 0
        ):
            raise ValueError("gram_block_threads must be a positive power of two")
        if (
            self.grad_block_threads <= 0
            or (self.grad_block_threads & (self.grad_block_threads - 1)) != 0
        ):
            raise ValueError("grad_block_threads must be a positive power of two")


@dataclass(frozen=True)
class DenseCrossPairSpec:
    """Specification for dense bipartite M x N radial potential & gradient kernels."""

    name: str
    radial_program: Program
    reduce_block_threads: int = 256

    def __post_init__(self) -> None:
        _validate_ident(self.name, "DenseCrossPairSpec.name")
        if (
            self.reduce_block_threads <= 0
            or (self.reduce_block_threads & (self.reduce_block_threads - 1)) != 0
        ):
            raise ValueError("reduce_block_threads must be a positive power of two")


def _emit_fourier_spec(spec: FourierGramSpec, symbol_prefix: str) -> list[str]:
    val_prog, deriv_prog, val_in, deriv_in = _compile_radial_val_and_deriv(
        spec.radial_program
    )
    fn_pfx = f"{symbol_prefix}_{spec.name}"
    gblk = spec.gram_block_threads
    fblk = spec.grad_block_threads
    nm = spec.name
    out: list[str] = []
    out.extend(
        _emit_radial_device_helpers(fn_pfx, val_prog, deriv_prog, val_in, deriv_in)
    )

    # --- Host C++17 evaluators ---
    out.extend(
        [
            f"inline void eval_{nm}_trig_fp64(",
            "    int32_t n_k, int32_t n_pts,",
            "    const double* kx, const double* ky, const double* kz,",
            "    const double* x, double* out_cos, double* out_sin) {",
            "  for (int32_t k = 0; k < n_k; ++k) {",
            "    const double k0 = kx[k], k1 = ky[k], k2 = kz[k];",
            "    double* c_row = out_cos + static_cast<size_t>(k) * n_pts;",
            "    double* s_row = out_sin + static_cast<size_t>(k) * n_pts;",
            "    for (int32_t i = 0; i < n_pts; ++i) {",
            "      const double ph = k0 * x[3 * i + 0] + k1 * x[3 * i + 1] + k2 * x[3 * i + 2];",
            "      c_row[i] = std::cos(ph);",
            "      s_row[i] = std::sin(ph);",
            "    }",
            "  }",
            "}",
            "",
            f"inline void eval_{nm}_gram_fp64(",
            "    int32_t n_k, int32_t n_pts, double alpha, double bg_offset,",
            "    double diag_shift, double out_scale, const double* w_k,",
            "    const double* cos_tab, const double* sin_tab, const double* x,",
            "    double* out_gram) {",
            "  for (int32_t i = 0; i < n_pts; ++i) {",
            "    for (int32_t j = 0; j <= i; ++j) {",
            "      double acc = bg_offset;",
            "      for (int32_t k = 0; k < n_k; ++k) {",
            "        const size_t base = static_cast<size_t>(k) * n_pts;",
            "        acc += w_k[k] * (cos_tab[base + i] * cos_tab[base + j] +",
            "                         sin_tab[base + i] * sin_tab[base + j]);",
            "      }",
            "      if (i == j) {",
            "        acc += diag_shift;",
            "      } else {",
            "        const double dx = x[3 * i + 0] - x[3 * j + 0];",
            "        const double dy = x[3 * i + 1] - x[3 * j + 1];",
            "        const double dz = x[3 * i + 2] - x[3 * j + 2];",
            "        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);",
            f"        if (r > 1e-12) acc -= {fn_pfx}_val_cpp(r, alpha);",
            "      }",
            "      const double v = acc * out_scale;",
            "      out_gram[static_cast<size_t>(i) * n_pts + j] = v;",
            "      out_gram[static_cast<size_t>(j) * n_pts + i] = v;",
            "    }",
            "  }",
            "}",
            "",
            f"inline void eval_{nm}_project_fp64(",
            "    int32_t n_k, int32_t n_pts,",
            "    const double* cos_tab, const double* sin_tab, const double* q,",
            "    double* out_sc, double* out_ss) {",
            "  for (int32_t k = 0; k < n_k; ++k) {",
            "    const size_t base = static_cast<size_t>(k) * n_pts;",
            "    double sc = 0.0, ss = 0.0;",
            "    for (int32_t i = 0; i < n_pts; ++i) {",
            "      const double qi = q[i];",
            "      sc += qi * cos_tab[base + i];",
            "      ss += qi * sin_tab[base + i];",
            "    }",
            "    out_sc[k] = sc;",
            "    out_ss[k] = ss;",
            "  }",
            "}",
            "",
            f"inline void eval_{nm}_grad_fp64(",
            "    int32_t n_k, int32_t n_pts, double alpha, double scale,",
            "    const double* x, const double* q,",
            "    const double* kx, const double* ky, const double* kz,",
            "    const double* w_k, const double* cos_tab, const double* sin_tab,",
            "    const double* sc, const double* ss, double* out_grad, bool accumulate = true) {",
            "  for (int32_t i = 0; i < n_pts; ++i) {",
            "    const double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];",
            "    const double qi = q[i];",
            "    double fx = 0.0, fy = 0.0, fz = 0.0;",
            "    for (int32_t k = 0; k < n_k; ++k) {",
            "      const size_t idx = static_cast<size_t>(k) * n_pts + i;",
            "      const double s = scale * w_k[k] * qi * (sin_tab[idx] * sc[k] - cos_tab[idx] * ss[k]);",
            "      fx += s * kx[k];",
            "      fy += s * ky[k];",
            "      fz += s * kz[k];",
            "    }",
            "    for (int32_t j = 0; j < n_pts; ++j) {",
            "      if (j == i) continue;",
            "      const double dx = xi - x[3 * j + 0];",
            "      const double dy = yi - x[3 * j + 1];",
            "      const double dz = zi - x[3 * j + 2];",
            "      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);",
            "      if (r > 1e-12) {",
            f"        const double pref = scale * qi * q[j] * ({fn_pfx}_dval_dr_cpp(r, alpha) / r);",
            "        fx += pref * dx;",
            "        fy += pref * dy;",
            "        fz += pref * dz;",
            "      }",
            "    }",
            "    if (accumulate) {",
            "      out_grad[3 * i + 0] += fx;",
            "      out_grad[3 * i + 1] += fy;",
            "      out_grad[3 * i + 2] += fz;",
            "    } else {",
            "      out_grad[3 * i + 0] = fx;",
            "      out_grad[3 * i + 1] = fy;",
            "      out_grad[3 * i + 2] = fz;",
            "    }",
            "  }",
            "}",
            "",
        ]
    )

    # --- CUDA kernels + launchers ---
    out.extend(
        [
            "#if defined(__CUDACC__) || defined(__HIPCC__)",
            f"inline __global__ void {fn_pfx}_trig_kernel(",
            "    int32_t n_k, int32_t n_pts,",
            "    const double* __restrict__ d_kx,",
            "    const double* __restrict__ d_ky,",
            "    const double* __restrict__ d_kz,",
            "    const double* __restrict__ d_x,",
            "    double* __restrict__ d_cos,",
            "    double* __restrict__ d_sin) {",
            "  const int32_t t = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  const int32_t total = n_k * n_pts;",
            "  if (t >= total) return;",
            "  const int32_t k = t / n_pts;",
            "  const int32_t i = t - k * n_pts;",
            "  const double ph = d_kx[k] * d_x[3 * i + 0] +",
            "                    d_ky[k] * d_x[3 * i + 1] +",
            "                    d_kz[k] * d_x[3 * i + 2];",
            "  double s, c;",
            "  sincos(ph, &s, &c);",
            "  d_cos[t] = c;",
            "  d_sin[t] = s;",
            "}",
            "",
            f"inline __global__ void {fn_pfx}_gram_kernel(",
            "    int32_t n_k, int32_t n_pts, int32_t n_pairs,",
            "    double alpha, double bg_offset, double diag_shift, double out_scale,",
            "    const double* __restrict__ d_w_k,",
            "    const double* __restrict__ d_cos,",
            "    const double* __restrict__ d_sin,",
            "    const double* __restrict__ d_x,",
            "    double* __restrict__ d_gram) {",
            "  const int32_t p = static_cast<int32_t>(blockIdx.x);",
            "  if (p >= n_pairs) return;",
            "  int32_t i = static_cast<int32_t>(floor((sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5));",
            "  while ((i + 1) * (i + 2) / 2 <= p) ++i;",
            "  while (i * (i + 1) / 2 > p) --i;",
            "  const int32_t j = p - i * (i + 1) / 2;",
            "  double acc = 0.0;",
            "  for (int32_t k = threadIdx.x; k < n_k; k += blockDim.x) {",
            "    const int32_t base = k * n_pts;",
            "    acc += d_w_k[k] * (d_cos[base + i] * d_cos[base + j] +",
            "                       d_sin[base + i] * d_sin[base + j]);",
            "  }",
            f"  __shared__ double sm[{gblk}];",
            "  sm[threadIdx.x] = acc;",
            "  __syncthreads();",
            "  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {",
            "    if (threadIdx.x < stride) sm[threadIdx.x] += sm[threadIdx.x + stride];",
            "    __syncthreads();",
            "  }",
            "  if (threadIdx.x == 0) {",
            "    double val = bg_offset + sm[0];",
            "    if (i == j) {",
            "      val += diag_shift;",
            "    } else {",
            "      const double dx = d_x[3 * i + 0] - d_x[3 * j + 0];",
            "      const double dy = d_x[3 * i + 1] - d_x[3 * j + 1];",
            "      const double dz = d_x[3 * i + 2] - d_x[3 * j + 2];",
            "      const double r = sqrt(dx * dx + dy * dy + dz * dz);",
            f"      if (r > 1e-12) val -= {fn_pfx}_val_cuda(r, alpha);",
            "    }",
            "    val *= out_scale;",
            "    d_gram[i * n_pts + j] = val;",
            "    d_gram[j * n_pts + i] = val;",
            "  }",
            "}",
            "",
            f"inline __global__ void {fn_pfx}_project_kernel(",
            "    int32_t n_k, int32_t n_pts,",
            "    const double* __restrict__ d_cos,",
            "    const double* __restrict__ d_sin,",
            "    const double* __restrict__ d_q,",
            "    double* __restrict__ d_sc,",
            "    double* __restrict__ d_ss) {",
            "  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (k >= n_k) return;",
            "  const int32_t base = k * n_pts;",
            "  double sc = 0.0, ss = 0.0;",
            "  for (int32_t i = 0; i < n_pts; ++i) {",
            "    const double qi = d_q[i];",
            "    sc += qi * d_cos[base + i];",
            "    ss += qi * d_sin[base + i];",
            "  }",
            "  d_sc[k] = sc;",
            "  d_ss[k] = ss;",
            "}",
            "",
            f"inline __global__ void {fn_pfx}_grad_kernel(",
            "    int32_t n_k, int32_t n_pts, int32_t active_flag,",
            "    double alpha, double scale, double base_scale,",
            "    const double* __restrict__ d_x,",
            "    const double* __restrict__ d_q,",
            "    const double* __restrict__ d_base_grad,",
            "    const double* __restrict__ d_ext_field,",
            "    const double* __restrict__ d_kx,",
            "    const double* __restrict__ d_ky,",
            "    const double* __restrict__ d_kz,",
            "    const double* __restrict__ d_w_k,",
            "    const double* __restrict__ d_cos,",
            "    const double* __restrict__ d_sin,",
            "    const double* __restrict__ d_sc,",
            "    const double* __restrict__ d_ss,",
            "    double* __restrict__ d_out_grad) {",
            "  const int32_t i = static_cast<int32_t>(blockIdx.x);",
            "  if (i >= n_pts) return;",
            "  if (active_flag == 0) {",
            "    if (threadIdx.x == 0) {",
            "      const double bx = d_base_grad ? (d_base_grad[3 * i + 0] * base_scale) : 0.0;",
            "      const double by = d_base_grad ? (d_base_grad[3 * i + 1] * base_scale) : 0.0;",
            "      const double bz = d_base_grad ? (d_base_grad[3 * i + 2] * base_scale) : 0.0;",
            "      d_out_grad[3 * i + 0] = bx;",
            "      d_out_grad[3 * i + 1] = by;",
            "      d_out_grad[3 * i + 2] = bz;",
            "    }",
            "    return;",
            "  }",
            "  const double xi = d_x[3 * i + 0], yi = d_x[3 * i + 1], zi = d_x[3 * i + 2];",
            "  const double qi = d_q[i];",
            "  double fx = 0.0, fy = 0.0, fz = 0.0;",
            "  for (int32_t k = threadIdx.x; k < n_k; k += blockDim.x) {",
            "    const int32_t idx = k * n_pts + i;",
            "    const double s = d_w_k[k] * qi * (d_sin[idx] * d_sc[k] - d_cos[idx] * d_ss[k]) * scale;",
            "    fx += s * d_kx[k];",
            "    fy += s * d_ky[k];",
            "    fz += s * d_kz[k];",
            "  }",
            "  for (int32_t j = threadIdx.x; j < n_pts; j += blockDim.x) {",
            "    if (j == i) continue;",
            "    const double dx = xi - d_x[3 * j + 0];",
            "    const double dy = yi - d_x[3 * j + 1];",
            "    const double dz = zi - d_x[3 * j + 2];",
            "    const double r = sqrt(dx * dx + dy * dy + dz * dz);",
            "    if (r > 1e-12) {",
            f"      const double pref = scale * qi * d_q[j] * ({fn_pfx}_dval_dr_cuda(r, alpha) / r);",
            "      fx += pref * dx;",
            "      fy += pref * dy;",
            "      fz += pref * dz;",
            "    }",
            "  }",
            f"  __shared__ double sm_x[{fblk}], sm_y[{fblk}], sm_z[{fblk}];",
            "  sm_x[threadIdx.x] = fx;",
            "  sm_y[threadIdx.x] = fy;",
            "  sm_z[threadIdx.x] = fz;",
            "  __syncthreads();",
            "  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {",
            "    if (threadIdx.x < stride) {",
            "      sm_x[threadIdx.x] += sm_x[threadIdx.x + stride];",
            "      sm_y[threadIdx.x] += sm_y[threadIdx.x + stride];",
            "      sm_z[threadIdx.x] += sm_z[threadIdx.x + stride];",
            "    }",
            "    __syncthreads();",
            "  }",
            "  if (threadIdx.x == 0) {",
            "    const double bx = d_base_grad ? (d_base_grad[3 * i + 0] * base_scale) : 0.0;",
            "    const double by = d_base_grad ? (d_base_grad[3 * i + 1] * base_scale) : 0.0;",
            "    const double bz = d_base_grad ? (d_base_grad[3 * i + 2] * base_scale) : 0.0;",
            "    const double ex = d_ext_field ? (qi * d_ext_field[3 * i + 0]) : 0.0;",
            "    const double ey = d_ext_field ? (qi * d_ext_field[3 * i + 1]) : 0.0;",
            "    const double ez = d_ext_field ? (qi * d_ext_field[3 * i + 2]) : 0.0;",
            "    d_out_grad[3 * i + 0] = bx + ex + sm_x[0];",
            "    d_out_grad[3 * i + 1] = by + ey + sm_y[0];",
            "    d_out_grad[3 * i + 2] = bz + ez + sm_z[0];",
            "  }",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_trig(",
            "    int32_t n_k, int32_t n_pts,",
            "    const double* d_kx, const double* d_ky, const double* d_kz,",
            "    const double* d_x, double* d_cos, double* d_sin, gc_dfp_stream_t stream) {",
            "  const int32_t total = n_k * n_pts;",
            "  if (total <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_trig_kernel<<<(total + 255) / 256, 256, 0, stream>>>(",
            "      n_k, n_pts, d_kx, d_ky, d_kz, d_x, d_cos, d_sin);",
            "  return gc_dfp_get_last_error();",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_gram(",
            "    int32_t n_k, int32_t n_pts,",
            "    double alpha, double bg_offset, double diag_shift, double out_scale,",
            "    const double* d_w_k, const double* d_cos, const double* d_sin,",
            "    const double* d_x, double* d_gram, gc_dfp_stream_t stream) {",
            "  const int32_t n_pairs = n_pts * (n_pts + 1) / 2;",
            "  if (n_pairs <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_gram_kernel<<<n_pairs, {gblk}, 0, stream>>>(",
            "      n_k, n_pts, n_pairs, alpha, bg_offset, diag_shift, out_scale,",
            "      d_w_k, d_cos, d_sin, d_x, d_gram);",
            "  return gc_dfp_get_last_error();",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_project(",
            "    int32_t n_k, int32_t n_pts,",
            "    const double* d_cos, const double* d_sin, const double* d_q,",
            "    double* d_sc, double* d_ss, gc_dfp_stream_t stream) {",
            "  if (n_k <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_project_kernel<<<(n_k + 255) / 256, 256, 0, stream>>>(",
            "      n_k, n_pts, d_cos, d_sin, d_q, d_sc, d_ss);",
            "  return gc_dfp_get_last_error();",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_grad(",
            "    int32_t n_k, int32_t n_pts, int32_t active_flag,",
            "    double alpha, double scale, double base_scale,",
            "    const double* d_x, const double* d_q,",
            "    const double* d_base_grad, const double* d_ext_field,",
            "    const double* d_kx, const double* d_ky, const double* d_kz,",
            "    const double* d_w_k, const double* d_cos, const double* d_sin,",
            "    const double* d_sc, const double* d_ss,",
            "    double* d_out_grad, gc_dfp_stream_t stream) {",
            "  if (n_pts <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_grad_kernel<<<n_pts, {fblk}, 0, stream>>>(",
            "      n_k, n_pts, active_flag, alpha, scale, base_scale,",
            "      d_x, d_q, d_base_grad, d_ext_field,",
            "      d_kx, d_ky, d_kz, d_w_k, d_cos, d_sin, d_sc, d_ss, d_out_grad);",
            "  return gc_dfp_get_last_error();",
            "}",
            "#endif  // GPU",
            "",
        ]
    )
    return out


def _emit_cross_pair_spec(spec: DenseCrossPairSpec, symbol_prefix: str) -> list[str]:
    val_prog, deriv_prog, val_in, deriv_in = _compile_radial_val_and_deriv(
        spec.radial_program
    )
    fn_pfx = f"{symbol_prefix}_{spec.name}"
    rblk = spec.reduce_block_threads
    nm = spec.name
    out: list[str] = []
    out.extend(
        _emit_radial_device_helpers(fn_pfx, val_prog, deriv_prog, val_in, deriv_in)
    )

    # --- Host C++17 evaluators ---
    out.extend(
        [
            f"inline void eval_{nm}_potential_fp64(",
            "    int32_t n_a, int32_t n_b, double beta, double coeff,",
            "    double add_offset, double out_scale,",
            "    const double* x_a, const double* base_a,",
            "    const double* x_b, const double* w_b, double* out_a) {",
            "  for (int32_t i = 0; i < n_a; ++i) {",
            "    const double xi = x_a[3 * i + 0], yi = x_a[3 * i + 1], zi = x_a[3 * i + 2];",
            "    double sum = 0.0;",
            "    for (int32_t j = 0; j < n_b; ++j) {",
            "      const double dx = xi - x_b[3 * j + 0];",
            "      const double dy = yi - x_b[3 * j + 1];",
            "      const double dz = zi - x_b[3 * j + 2];",
            "      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);",
            f"      if (r > 1e-12) sum += coeff * w_b[j] * {fn_pfx}_val_cpp(r, beta);",
            "    }",
            "    const double base = base_a ? base_a[i] : 0.0;",
            "    out_a[i] = (base + add_offset + sum) * out_scale;",
            "  }",
            "}",
            "",
            f"inline void eval_{nm}_grad_a_fp64(",
            "    int32_t n_a, int32_t n_b, double beta, double coeff,",
            "    const double* x_a, const double* w_a,",
            "    const double* x_b, const double* w_b, double* acc_grad_a) {",
            "  for (int32_t i = 0; i < n_a; ++i) {",
            "    const double xi = x_a[3 * i + 0], yi = x_a[3 * i + 1], zi = x_a[3 * i + 2];",
            "    const double wi = w_a[i];",
            "    double fx = 0.0, fy = 0.0, fz = 0.0;",
            "    for (int32_t j = 0; j < n_b; ++j) {",
            "      const double dx = xi - x_b[3 * j + 0];",
            "      const double dy = yi - x_b[3 * j + 1];",
            "      const double dz = zi - x_b[3 * j + 2];",
            "      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);",
            "      if (r > 1e-12) {",
            f"        const double pref = coeff * wi * w_b[j] * ({fn_pfx}_dval_dr_cpp(r, beta) / r);",
            "        fx += pref * dx;",
            "        fy += pref * dy;",
            "        fz += pref * dz;",
            "      }",
            "    }",
            "    acc_grad_a[3 * i + 0] += fx;",
            "    acc_grad_a[3 * i + 1] += fy;",
            "    acc_grad_a[3 * i + 2] += fz;",
            "  }",
            "}",
            "",
            f"inline void eval_{nm}_grad_b_scatter_fp64(",
            "    int32_t n_b, int32_t n_a, int32_t active_flag,",
            "    double beta, double coeff, double base_scale,",
            "    const double* x_a, const double* w_a,",
            "    const int32_t* idx_b, const double* x_b, const double* w_b,",
            "    const double* base_grad_b, double* out_grad) {",
            "  for (int32_t m = 0; m < n_b; ++m) {",
            "    double fx = base_grad_b ? (base_grad_b[3 * m + 0] * base_scale) : 0.0;",
            "    double fy = base_grad_b ? (base_grad_b[3 * m + 1] * base_scale) : 0.0;",
            "    double fz = base_grad_b ? (base_grad_b[3 * m + 2] * base_scale) : 0.0;",
            "    if (active_flag != 0) {",
            "      const double xm = x_b[3 * m + 0], ym = x_b[3 * m + 1], zm = x_b[3 * m + 2];",
            "      const double wm = w_b[m];",
            "      for (int32_t i = 0; i < n_a; ++i) {",
            "        const double dx = x_a[3 * i + 0] - xm;",
            "        const double dy = x_a[3 * i + 1] - ym;",
            "        const double dz = x_a[3 * i + 2] - zm;",
            "        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);",
            "        if (r > 1e-12) {",
            f"          const double pref = coeff * w_a[i] * wm * ({fn_pfx}_dval_dr_cpp(r, beta) / r);",
            "          fx -= pref * dx;",
            "          fy -= pref * dy;",
            "          fz -= pref * dz;",
            "        }",
            "      }",
            "    }",
            "    const int32_t dst = idx_b ? idx_b[m] : m;",
            "    out_grad[3 * dst + 0] += fx;",
            "    out_grad[3 * dst + 1] += fy;",
            "    out_grad[3 * dst + 2] += fz;",
            "  }",
            "}",
            "",
        ]
    )

    # --- CUDA kernels + launchers ---
    out.extend(
        [
            "#if defined(__CUDACC__) || defined(__HIPCC__)",
            f"inline __global__ void {fn_pfx}_potential_kernel(",
            "    int32_t n_a, const int32_t* __restrict__ d_n_b, int32_t n_b_val,",
            "    double beta, double coeff, double add_offset, double out_scale,",
            "    const double* __restrict__ d_x_a,",
            "    const double* __restrict__ d_base_a,",
            "    const double* __restrict__ d_x_b,",
            "    const double* __restrict__ d_w_b,",
            "    double* __restrict__ d_out_a) {",
            "  const int32_t i = static_cast<int32_t>(blockIdx.x);",
            "  if (i >= n_a) return;",
            "  const int32_t n_b = (d_n_b != nullptr) ? *d_n_b : n_b_val;",
            "  const double xi = d_x_a[3 * i + 0], yi = d_x_a[3 * i + 1], zi = d_x_a[3 * i + 2];",
            "  double sum = 0.0;",
            "  for (int32_t j = threadIdx.x; j < n_b; j += blockDim.x) {",
            "    const double dx = xi - d_x_b[3 * j + 0];",
            "    const double dy = yi - d_x_b[3 * j + 1];",
            "    const double dz = zi - d_x_b[3 * j + 2];",
            "    const double r = sqrt(dx * dx + dy * dy + dz * dz);",
            f"    if (r > 1e-12) sum += coeff * d_w_b[j] * {fn_pfx}_val_cuda(r, beta);",
            "  }",
            f"  __shared__ double sm[{rblk}];",
            "  sm[threadIdx.x] = sum;",
            "  __syncthreads();",
            "  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {",
            "    if (threadIdx.x < stride) sm[threadIdx.x] += sm[threadIdx.x + stride];",
            "    __syncthreads();",
            "  }",
            "  if (threadIdx.x == 0) {",
            "    const double base = d_base_a ? d_base_a[i] : 0.0;",
            "    d_out_a[i] = (base + add_offset + sm[0]) * out_scale;",
            "  }",
            "}",
            "",
            f"inline __global__ void {fn_pfx}_grad_a_kernel(",
            "    int32_t n_a, const int32_t* __restrict__ d_n_b, int32_t n_b_val,",
            "    double beta, double coeff,",
            "    const double* __restrict__ d_x_a,",
            "    const double* __restrict__ d_w_a,",
            "    const double* __restrict__ d_x_b,",
            "    const double* __restrict__ d_w_b,",
            "    double* __restrict__ d_acc_grad_a) {",
            "  const int32_t i = static_cast<int32_t>(blockIdx.x);",
            "  if (i >= n_a) return;",
            "  const int32_t n_b = (d_n_b != nullptr) ? *d_n_b : n_b_val;",
            "  const double xi = d_x_a[3 * i + 0], yi = d_x_a[3 * i + 1], zi = d_x_a[3 * i + 2];",
            "  const double wi = d_w_a[i];",
            "  double fx = 0.0, fy = 0.0, fz = 0.0;",
            "  for (int32_t j = threadIdx.x; j < n_b; j += blockDim.x) {",
            "    const double dx = xi - d_x_b[3 * j + 0];",
            "    const double dy = yi - d_x_b[3 * j + 1];",
            "    const double dz = zi - d_x_b[3 * j + 2];",
            "    const double r = sqrt(dx * dx + dy * dy + dz * dz);",
            "    if (r > 1e-12) {",
            f"      const double pref = coeff * wi * d_w_b[j] * ({fn_pfx}_dval_dr_cuda(r, beta) / r);",
            "      fx += pref * dx;",
            "      fy += pref * dy;",
            "      fz += pref * dz;",
            "    }",
            "  }",
            f"  __shared__ double sm_x[{rblk}], sm_y[{rblk}], sm_z[{rblk}];",
            "  sm_x[threadIdx.x] = fx;",
            "  sm_y[threadIdx.x] = fy;",
            "  sm_z[threadIdx.x] = fz;",
            "  __syncthreads();",
            "  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {",
            "    if (threadIdx.x < stride) {",
            "      sm_x[threadIdx.x] += sm_x[threadIdx.x + stride];",
            "      sm_y[threadIdx.x] += sm_y[threadIdx.x + stride];",
            "      sm_z[threadIdx.x] += sm_z[threadIdx.x + stride];",
            "    }",
            "    __syncthreads();",
            "  }",
            "  if (threadIdx.x == 0) {",
            "    d_acc_grad_a[3 * i + 0] += sm_x[0];",
            "    d_acc_grad_a[3 * i + 1] += sm_y[0];",
            "    d_acc_grad_a[3 * i + 2] += sm_z[0];",
            "  }",
            "}",
            "",
            f"inline __global__ void {fn_pfx}_grad_b_scatter_kernel(",
            "    int32_t n_b, int32_t n_a, int32_t active_flag,",
            "    double beta, double coeff, double base_scale,",
            "    const double* __restrict__ d_x_a,",
            "    const double* __restrict__ d_w_a,",
            "    const int32_t* __restrict__ d_idx_b,",
            "    const double* __restrict__ d_x_b,",
            "    const double* __restrict__ d_w_b,",
            "    const double* __restrict__ d_base_grad_b,",
            "    double* __restrict__ d_out_grad) {",
            "  const int32_t m = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
            "  if (m >= n_b) return;",
            "  double fx = d_base_grad_b ? (d_base_grad_b[3 * m + 0] * base_scale) : 0.0;",
            "  double fy = d_base_grad_b ? (d_base_grad_b[3 * m + 1] * base_scale) : 0.0;",
            "  double fz = d_base_grad_b ? (d_base_grad_b[3 * m + 2] * base_scale) : 0.0;",
            "  if (active_flag != 0) {",
            "    const double xm = d_x_b[3 * m + 0], ym = d_x_b[3 * m + 1], zm = d_x_b[3 * m + 2];",
            "    const double wm = d_w_b[m];",
            "    for (int32_t i = 0; i < n_a; ++i) {",
            "      const double dx = d_x_a[3 * i + 0] - xm;",
            "      const double dy = d_x_a[3 * i + 1] - ym;",
            "      const double dz = d_x_a[3 * i + 2] - zm;",
            "      const double r = sqrt(dx * dx + dy * dy + dz * dz);",
            "      if (r > 1e-12) {",
            f"        const double pref = coeff * d_w_a[i] * wm * ({fn_pfx}_dval_dr_cuda(r, beta) / r);",
            "        fx -= pref * dx;",
            "        fy -= pref * dy;",
            "        fz -= pref * dz;",
            "      }",
            "    }",
            "  }",
            "  const int32_t dst = d_idx_b ? d_idx_b[m] : m;",
            "  d_out_grad[3 * dst + 0] += fx;",
            "  d_out_grad[3 * dst + 1] += fy;",
            "  d_out_grad[3 * dst + 2] += fz;",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_potential(",
            "    int32_t n_a, const int32_t* d_n_b, int32_t n_b_val,",
            "    double beta, double coeff, double add_offset, double out_scale,",
            "    const double* d_x_a, const double* d_base_a,",
            "    const double* d_x_b, const double* d_w_b,",
            "    double* d_out_a, gc_dfp_stream_t stream) {",
            "  if (n_a <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_potential_kernel<<<n_a, {rblk}, 0, stream>>>(",
            "      n_a, d_n_b, n_b_val, beta, coeff, add_offset, out_scale,",
            "      d_x_a, d_base_a, d_x_b, d_w_b, d_out_a);",
            "  return gc_dfp_get_last_error();",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_grad_a(",
            "    int32_t n_a, const int32_t* d_n_b, int32_t n_b_val,",
            "    double beta, double coeff,",
            "    const double* d_x_a, const double* d_w_a,",
            "    const double* d_x_b, const double* d_w_b,",
            "    double* d_acc_grad_a, gc_dfp_stream_t stream) {",
            "  if (n_a <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_grad_a_kernel<<<n_a, {rblk}, 0, stream>>>(",
            "      n_a, d_n_b, n_b_val, beta, coeff,",
            "      d_x_a, d_w_a, d_x_b, d_w_b, d_acc_grad_a);",
            "  return gc_dfp_get_last_error();",
            "}",
            "",
            f"inline gc_dfp_error_t launch_{nm}_grad_b_scatter(",
            "    int32_t n_b, int32_t n_a, int32_t active_flag,",
            "    double beta, double coeff, double base_scale,",
            "    const double* d_x_a, const double* d_w_a,",
            "    const int32_t* d_idx_b, const double* d_x_b, const double* d_w_b,",
            "    const double* d_base_grad_b, double* d_out_grad, gc_dfp_stream_t stream) {",
            "  if (n_b <= 0) return kGcDfpSuccess;",
            f"  {fn_pfx}_grad_b_scatter_kernel<<<(n_b + 255) / 256, 256, 0, stream>>>(",
            "      n_b, n_a, active_flag, beta, coeff, base_scale,",
            "      d_x_a, d_w_a, d_idx_b, d_x_b, d_w_b, d_base_grad_b, d_out_grad);",
            "  return gc_dfp_get_last_error();",
            "}",
            "#endif  // GPU",
            "",
        ]
    )
    return out


def emit_dense_fourier_pair_header(
    fourier_specs: Sequence[FourierGramSpec] = (),
    cross_pair_specs: Sequence[DenseCrossPairSpec] = (),
    *,
    namespace: str = "compiled_dense_fourier",
    symbol_prefix: str = "dfp",
    device_target: DeviceGuardTarget = "dual_gpu",
) -> str:
    """Emit a self-contained dual CUDA + HIP + C++17 header for Fourier Gram and dense cross-pair ops."""
    if not fourier_specs and not cross_pair_specs:
        raise ValueError("emit_dense_fourier_pair_header requires at least one spec")
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    for p in ns_parts:
        _validate_ident(p, "namespace segment")
    guard = f"GC_DENSE_FOURIER_PAIR_{'_'.join(ns_parts).upper()}_{symbol_prefix.upper()}_CUH"
    gpu_inc = emit_gpu_header_includes(device_target).rstrip("\n")
    gpu_guard = gpu_guard_macro(device_target)

    lines: list[str] = [
        "// SPDX-License-Identifier: GPL-3.0-or-later",
        "// AUTO-GENERATED BY generative-compiler (tensor.dense_fourier_pair)",
        "// Do not edit by hand; regenerate from TensorIR specifications.",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        gpu_inc,
        gpu_guard,
        "#define GC_DFP_HD __host__ __device__ __forceinline__",
        "#else",
        "#define GC_DFP_HD inline",
        "#endif",
        "",
    ]
    for p in ns_parts:
        lines.append(f"namespace {p} {{")
    lines.extend(
        [
            "",
            gpu_guard,
            "#if defined(__HIPCC__)",
            "using gc_dfp_stream_t = hipStream_t;",
            "using gc_dfp_error_t = hipError_t;",
            "inline constexpr gc_dfp_error_t kGcDfpSuccess = hipSuccess;",
            "inline gc_dfp_error_t gc_dfp_get_last_error() noexcept { return hipGetLastError(); }",
            "#else",
            "using gc_dfp_stream_t = cudaStream_t;",
            "using gc_dfp_error_t = cudaError_t;",
            "inline constexpr gc_dfp_error_t kGcDfpSuccess = cudaSuccess;",
            "inline gc_dfp_error_t gc_dfp_get_last_error() noexcept { return cudaGetLastError(); }",
            "#endif",
            "#endif",
            "",
        ]
    )

    body_lines: list[str] = []
    for spec in fourier_specs:
        body_lines.extend(_emit_fourier_spec(spec, symbol_prefix))
    for spec in cross_pair_specs:
        body_lines.extend(_emit_cross_pair_spec(spec, symbol_prefix))
    if device_target != "dual_gpu":
        body_lines = [
            gpu_guard if ln == "#if defined(__CUDACC__) || defined(__HIPCC__)" else ln
            for ln in body_lines
        ]
    lines.extend(body_lines)

    for p in reversed(ns_parts):
        lines.append(f"}}  // namespace {p}")
    lines.extend(["", "#undef GC_DFP_HD", f"#endif  // {guard}", ""])
    return "\n".join(lines)
