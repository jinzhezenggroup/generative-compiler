"""Domain-agnostic local-frame coordinate reconstruction & symbolic VJP pullback compiler.

Compiles declarative TensorIR displacement laws ``d_v(u_1, u_2, w_1, w_2)``
into dual CUDA + C++17 headers containing:

1. Forward coordinate placement kernels ``x[iv] = x[p0] + d_v(u1, u2, w1, w2)``
   using exact periodic Voronoi minimum-image parent vectors ``u1 = MIC(x[p1] - x[p0])``
   and ``u2 = MIC(x[p2] - x[p0])``.
2. Exact reverse-mode VJP pullback kernels derived automatically via
   ``transpose_program``:
   ``f[p1] += (d(d_v)/du_1)^T f_v``, ``f[p2] += (d(d_v)/du_2)^T f_v``,
   ``f[p0] += f_v - f1 - f2``, ``f[iv] = 0``, plus the non-affine symmetric
   strain-stress contribution ``-d_v (x) f_v`` when ``affine_covariant=False``.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass, replace
from fractions import Fraction

from ._cuda_spatial_prelude import emit_spatial_prelude
from .ad_program import COTANGENT_PREFIX, transpose_program
from .ir import Node, add, constant, input_tensor, multiply
from .optimize import optimize, prepare_for_backend, prune_ad_zero_branches
from .program import Program
from .scalar_cpp import emit_scalar_cpp
from .types import TensorSpec

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_INPUTS_2 = frozenset({"u1_x", "u1_y", "u1_z", "w1", "w2"})
_ALLOWED_INPUTS_3 = frozenset(
    {"u1_x", "u1_y", "u1_z", "u2_x", "u2_y", "u2_z", "w1", "w2"}
)


def _validate_ident(name: str, label: str) -> None:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid C++ identifier for {label}: {name!r}")


def _rebuild_with_replacements(
    program: Program, replacements: dict[Node, Node]
) -> Program:
    memo: dict[Node, Node] = {}

    def clone(node: Node) -> Node:
        if node in memo:
            return memo[node]
        if node in replacements:
            out = replacements[node]
        elif node.op == "input":
            out = Node(node.op, (), node.spec, node.attributes)
        else:
            new_inputs = tuple(clone(inp) for inp in node.inputs)
            if node.spec.dtype == "bool" or node.op == "compare":
                diff = False
            elif node.op == "where":
                diff = (
                    new_inputs[1].spec.differentiable
                    or new_inputs[2].spec.differentiable
                )
            else:
                diff = any(inp.spec.differentiable for inp in new_inputs)
            new_spec = replace(node.spec, differentiable=diff)
            out = Node(node.op, new_inputs, new_spec, node.attributes)
        memo[node] = out
        return out

    return Program({k: clone(v) for k, v in program.outputs.items()})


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


@dataclass(frozen=True)
class FrameModeSpec:
    """Declarative TensorIR specification for one local-frame reconstruction mode."""

    mode_id: int
    name: str
    num_parents: typing.Literal[2, 3]
    offset_program: Program
    affine_covariant: bool = False
    is_default: bool = False

    def __post_init__(self) -> None:
        _validate_ident(self.name, "FrameModeSpec.name")
        if self.num_parents not in (2, 3):
            raise ValueError(f"num_parents must be 2 or 3, got {self.num_parents}")
        if set(self.offset_program.outputs.keys()) != {"dx", "dy", "dz"}:
            raise ValueError(
                "offset_program must define exactly outputs {'dx', 'dy', 'dz'}, "
                f"got {sorted(self.offset_program.outputs.keys())}"
            )
        allowed = _ALLOWED_INPUTS_2 if self.num_parents == 2 else _ALLOWED_INPUTS_3
        for nd in self.offset_program.live_nodes:
            if nd.op == "input":
                nm = str(nd.attrs["name"])
                if nm not in allowed:
                    raise ValueError(
                        f"Unsupported input {nm!r} in FrameModeSpec {self.name!r}; "
                        f"allowed={sorted(allowed)}"
                    )


@dataclass(frozen=True)
class FramePullbackSpec:
    """Collection of local-frame placement & pullback modes sharing a single launcher."""

    name: str
    modes: tuple[FrameModeSpec, ...]
    block_threads: int = 128

    def __post_init__(self) -> None:
        _validate_ident(self.name, "FramePullbackSpec.name")
        if not self.modes:
            raise ValueError("FramePullbackSpec.modes must be non-empty")
        seen_ids: set[int] = set()
        seen_names: set[str] = set()
        n_defaults = 0
        for m in self.modes:
            if m.mode_id in seen_ids:
                raise ValueError(f"Duplicate mode_id {m.mode_id} in {self.name!r}")
            if m.name in seen_names:
                raise ValueError(f"Duplicate mode name {m.name!r} in {self.name!r}")
            seen_ids.add(m.mode_id)
            seen_names.add(m.name)
            if m.is_default:
                n_defaults += 1
        if n_defaults > 1:
            raise ValueError("At most one FrameModeSpec may set is_default=True")
        if self.block_threads <= 0 or (self.block_threads % 32) != 0:
            raise ValueError(
                f"block_threads must be a positive multiple of 32, got {self.block_threads}"
            )


@dataclass(frozen=True)
class DifferentiatedFrameMode:
    """Compiled forward displacement + reverse-mode VJP pullback TensorIR programs."""

    spec: FrameModeSpec
    forward_program: Program
    forward_inputs: tuple[str, ...]
    pullback_program: Program
    pullback_inputs: tuple[str, ...]
    pullback_outputs: tuple[str, ...]


def differentiate_frame_mode(mode: FrameModeSpec) -> DifferentiatedFrameMode:
    """Build forward and exact reverse-mode VJP pullback programs for ``mode``."""
    diff_names = ("u1_x", "u1_y", "u1_z") + (
        ("u2_x", "u2_y", "u2_z") if mode.num_parents == 3 else ()
    )
    in_map = {
        str(nd.attrs["name"]): nd
        for nd in mode.offset_program.live_nodes
        if nd.op == "input"
    }
    repl: dict[Node, Node] = {}
    for nm in diff_names:
        if nm in in_map and not in_map[nm].spec.differentiable:
            repl[in_map[nm]] = input_tensor(
                nm, replace(in_map[nm].spec, differentiable=True)
            )
    primal = (
        _rebuild_with_replacements(mode.offset_program, repl)
        if repl
        else mode.offset_program
    )
    fwd_clean = _canon_nondiff(primal)
    fwd_opt = prepare_for_backend(
        fwd_clean,
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    fwd_in_set = {
        str(nd.attrs["name"]) for nd in fwd_opt.live_nodes if nd.op == "input"
    }
    ordered_base = ("u1_x", "u1_y", "u1_z", "u2_x", "u2_y", "u2_z", "w1", "w2")
    fwd_inputs = tuple(nm for nm in ordered_base if nm in fwd_in_set)

    # Scalar pullback objective: dot(d_v, f_v) -> grad wrt u1, u2 is exact (d d_v / d u_k)^T f_v!
    s_in = TensorSpec((), dtype="float64", role="input")
    s_const = TensorSpec((), dtype="float64", role="constant")
    fv_x = input_tensor("fv_x", s_in)
    fv_y = input_tensor("fv_y", s_in)
    fv_z = input_tensor("fv_z", s_in)
    dot_obj = add(
        add(
            multiply(primal.outputs["dx"], fv_x),
            multiply(primal.outputs["dy"], fv_y),
        ),
        multiply(primal.outputs["dz"], fv_z),
    )
    dot_prog = Program({"dot": dot_obj})
    active_diff = [nm for nm in diff_names if nm in in_map]
    vjp = transpose_program(
        dot_prog,
        ("dot",),
        inputs=tuple(active_diff),
        allow_comparison_where=True,
    )
    seed_one = constant(Fraction(1), s_const)
    seed_nm = f"{COTANGENT_PREFIX}dot"
    seeded_vjp = prune_ad_zero_branches(
        _rebuild_with_replacements(
            vjp.program,
            {
                nd: seed_one
                for nd in vjp.program.live_nodes
                if nd.op == "input" and str(nd.attrs["name"]) == seed_nm
            },
        )
    )
    joint_outs: dict[str, Node] = {
        "dx": primal.outputs["dx"],
        "dy": primal.outputs["dy"],
        "dz": primal.outputs["dz"],
    }
    zero = constant(Fraction(0), s_const)
    pb_out_names = ["dx", "dy", "dz"]
    parent_axes: list[tuple[str, str, str]] = [("u1_x", "u1_y", "u1_z")]
    if mode.num_parents == 3:
        parent_axes.append(("u2_x", "u2_y", "u2_z"))
    for idx_p, axis_names in enumerate(parent_axes, start=1):
        for ax, unm in zip(("x", "y", "z"), axis_names, strict=True):
            out_key = f"f{idx_p}_{ax}"
            pb_out_names.append(out_key)
            cot_key = f"{COTANGENT_PREFIX}{unm}"
            if cot_key in seeded_vjp.outputs:
                joint_outs[out_key] = seeded_vjp.outputs[cot_key]
            else:
                joint_outs[out_key] = zero

    # Canonicalize shared input nodes so primal & VJP share identical Node identities.
    canon_inputs: dict[str, Node] = {}
    memo_j: dict[Node, Node] = {}

    def _merge(nd: Node) -> Node:
        if nd in memo_j:
            return memo_j[nd]
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            if nm not in canon_inputs:
                canon_inputs[nm] = input_tensor(
                    nm, replace(nd.spec, differentiable=False)
                )
            out = canon_inputs[nm]
        else:
            out = Node(
                nd.op,
                tuple(_merge(inp) for inp in nd.inputs),
                replace(nd.spec, differentiable=False),
                nd.attributes,
            )
        memo_j[nd] = out
        return out

    pb_prog = Program({k: _merge(v) for k, v in joint_outs.items()})
    pb_opt = prepare_for_backend(
        optimize(prune_ad_zero_branches(pb_prog)),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    pb_in_set = {str(nd.attrs["name"]) for nd in pb_opt.live_nodes if nd.op == "input"}
    ordered_pb = (*ordered_base, "fv_x", "fv_y", "fv_z")
    pb_inputs = tuple(nm for nm in ordered_pb if nm in pb_in_set)
    return DifferentiatedFrameMode(
        spec=mode,
        forward_program=fwd_opt,
        forward_inputs=fwd_inputs,
        pullback_program=pb_opt,
        pullback_inputs=pb_inputs,
        pullback_outputs=tuple(pb_out_names),
    )


def _emit_mode_evaluators(
    dmode: DifferentiatedFrameMode,
    *,
    fn_prefix: str,
    target: typing.Literal["cuda", "cpp"],
) -> tuple[str, str, str]:
    qual = "__device__ __forceinline__" if target == "cuda" else "inline"
    fwd_name = f"{fn_prefix}_{dmode.spec.name}_fwd"
    pb_name = f"{fn_prefix}_{dmode.spec.name}_pb"
    fwd_code = emit_scalar_cpp(
        dmode.forward_program,
        function_name=fwd_name,
        input_order=dmode.forward_inputs,
        output_order=("dx", "dy", "dz"),
        target=target,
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
    pb_code = emit_scalar_cpp(
        dmode.pullback_program,
        function_name=pb_name,
        input_order=dmode.pullback_inputs,
        output_order=dmode.pullback_outputs,
        target=target,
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
    return f"{fwd_code}\n{pb_code}", fwd_name, pb_name


def _emit_place_body(
    dmodes: tuple[DifferentiatedFrameMode, ...],
    fwd_fns: dict[str, str],
    *,
    is_cuda: bool,
) -> str:
    default_mode = next((dm for dm in dmodes if dm.spec.is_default), dmodes[-1])
    explicit_modes = [dm for dm in dmodes if dm is not default_mode]
    ordered = [*explicit_modes, default_mode]
    blocks: list[str] = []
    for idx, dm in enumerate(ordered):
        cond = (
            f"if (mt == {dm.spec.mode_id})"
            if idx == 0 and len(ordered) > 1
            else (
                f"else if (mt == {dm.spec.mode_id})"
                if idx < len(ordered) - 1
                else "else"
            )
        )
        if len(ordered) == 1:
            cond = ""
        lines: list[str] = []
        if dm.spec.num_parents == 3:
            lines.append("    double u2_x = 0.0, u2_y = 0.0, u2_z = 0.0;")
            lines.append(
                "    gc_spatial_detail::minimum_image_delta("
                "x0, y0, z0, x[3 * p2 + 0], x[3 * p2 + 1], x[3 * p2 + 2], "
                "lat, u2_x, u2_y, u2_z);"
            )
        call_args = [*dm.forward_inputs, "dx", "dy", "dz"]
        lines.append(f"    {fwd_fns[dm.spec.name]}({', '.join(call_args)});")
        body = "\n".join(lines)
        if cond:
            blocks.append(f"  {cond} {{\n{body}\n  }}")
        else:
            blocks.append(body)
    return "\n".join(blocks)


def _emit_pullback_body(
    dmodes: tuple[DifferentiatedFrameMode, ...],
    pb_fns: dict[str, str],
    *,
    is_cuda: bool,
) -> str:
    default_mode = next((dm for dm in dmodes if dm.spec.is_default), dmodes[-1])
    explicit_modes = [dm for dm in dmodes if dm is not default_mode]
    ordered = [*explicit_modes, default_mode]
    blocks: list[str] = []

    def add_grad(ptr_idx: str, gx: str, gy: str, gz: str) -> str:
        if is_cuda:
            return (
                f"    atomicAdd(d_grad + 3 * {ptr_idx} + 0, {gx});\n"
                f"    atomicAdd(d_grad + 3 * {ptr_idx} + 1, {gy});\n"
                f"    atomicAdd(d_grad + 3 * {ptr_idx} + 2, {gz});"
            )
        return (
            f"    grad[3 * {ptr_idx} + 0] += {gx};\n"
            f"    grad[3 * {ptr_idx} + 1] += {gy};\n"
            f"    grad[3 * {ptr_idx} + 2] += {gz};"
        )

    for idx, dm in enumerate(ordered):
        cond = (
            f"if (mt == {dm.spec.mode_id})"
            if idx == 0 and len(ordered) > 1
            else (
                f"else if (mt == {dm.spec.mode_id})"
                if idx < len(ordered) - 1
                else "else"
            )
        )
        if len(ordered) == 1:
            cond = ""
        lines: list[str] = []
        if dm.spec.num_parents == 3:
            lines.append("    double u2_x = 0.0, u2_y = 0.0, u2_z = 0.0;")
            lines.append(
                "    gc_spatial_detail::minimum_image_delta("
                "x0, y0, z0, x[3 * p2 + 0], x[3 * p2 + 1], x[3 * p2 + 2], "
                "lat, u2_x, u2_y, u2_z);"
            )
        lines.append("    double dx = 0.0, dy = 0.0, dz = 0.0;")
        lines.append("    double f1_x = 0.0, f1_y = 0.0, f1_z = 0.0;")
        if dm.spec.num_parents == 3:
            lines.append("    double f2_x = 0.0, f2_y = 0.0, f2_z = 0.0;")
        call_args = [*dm.pullback_inputs, *dm.pullback_outputs]
        lines.append(f"    {pb_fns[dm.spec.name]}({', '.join(call_args)});")
        if dm.spec.num_parents == 2:
            lines.append(add_grad("p0", "fv_x - f1_x", "fv_y - f1_y", "fv_z - f1_z"))
            lines.append(add_grad("p1", "f1_x", "f1_y", "f1_z"))
        else:
            lines.append(
                add_grad(
                    "p0",
                    "fv_x - f1_x - f2_x",
                    "fv_y - f1_y - f2_y",
                    "fv_z - f1_z - f2_z",
                )
            )
            lines.append(add_grad("p1", "f1_x", "f1_y", "f1_z"))
            lines.append(add_grad("p2", "f2_x", "f2_y", "f2_z"))
        if not dm.spec.affine_covariant:
            sym_guard = "d_sym6 != nullptr" if is_cuda else "sym6_out != nullptr"
            lines.append(
                f"    if ({sym_guard}) {{\n"
                "      s0 += -dx * fv_x; s1 += -dy * fv_y; s2 += -dz * fv_z;\n"
                "      s3 += -dx * fv_y; s4 += -dx * fv_z; s5 += -dy * fv_z;\n"
                "    }"
            )
        body = "\n".join(lines)
        if cond:
            blocks.append(f"  {cond} {{\n{body}\n  }}")
        else:
            blocks.append(body)
    return "\n".join(blocks)


def _emit_spec_cuda(
    spec: FramePullbackSpec,
    dmodes: tuple[DifferentiatedFrameMode, ...],
    *,
    prefix: str,
) -> str:
    eval_blocks: list[str] = []
    fwd_fns: dict[str, str] = {}
    pb_fns: dict[str, str] = {}
    for dm in dmodes:
        src, fn_f, fn_p = _emit_mode_evaluators(
            dm, fn_prefix=f"{prefix}_{spec.name}", target="cuda"
        )
        eval_blocks.append(src)
        fwd_fns[dm.spec.name] = fn_f
        pb_fns[dm.spec.name] = fn_p

    place_body = _emit_place_body(dmodes, fwd_fns, is_cuda=True)
    pb_body = _emit_pullback_body(dmodes, pb_fns, is_cuda=True)
    k_place = f"{prefix}_{spec.name}_place_kernel"
    k_pb = f"{prefix}_{spec.name}_pullback_kernel"
    bt = spec.block_threads
    return f"""{chr(10).join(eval_blocks)}
static __global__ __launch_bounds__({bt}) void {k_place}(
    int32_t n_sites, int32_t update_hold,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ d_mode_ids,
    const int32_t* __restrict__ d_indices4,
    const double* __restrict__ d_params2,
    double* __restrict__ x,
    double* __restrict__ d_x_hold) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= n_sites) return;
  const int32_t mt = d_mode_ids[s];
  const int32_t iv = d_indices4[4 * s + 0];
  const int32_t p0 = d_indices4[4 * s + 1];
  const int32_t p1 = d_indices4[4 * s + 2];
  const int32_t p2 = d_indices4[4 * s + 3];
  (void)mt; (void)p2;
  const double w1 = d_params2[2 * s + 0];
  const double w2 = d_params2[2 * s + 1];
  (void)w1; (void)w2;
  const double x0 = x[3 * p0 + 0], y0 = x[3 * p0 + 1], z0 = x[3 * p0 + 2];
  double u1_x = 0.0, u1_y = 0.0, u1_z = 0.0;
  gc_spatial_detail::minimum_image_delta(
      x0, y0, z0, x[3 * p1 + 0], x[3 * p1 + 1], x[3 * p1 + 2], lat, u1_x, u1_y, u1_z);
  double dx = 0.0, dy = 0.0, dz = 0.0;
{place_body}
  const double xv = x0 + dx, yv = y0 + dy, zv = z0 + dz;
  x[3 * iv + 0] = xv; x[3 * iv + 1] = yv; x[3 * iv + 2] = zv;
  if (update_hold && d_x_hold != nullptr) {{
    d_x_hold[3 * iv + 0] = xv; d_x_hold[3 * iv + 1] = yv; d_x_hold[3 * iv + 2] = zv;
  }}
}}

inline cudaError_t launch_place_{spec.name}(
    int32_t n_sites, int32_t update_hold,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* d_mode_ids, const int32_t* d_indices4, const double* d_params2,
    double* d_x, double* d_x_hold, cudaStream_t stream = nullptr) {{
  if (n_sites <= 0) return cudaSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_sites + {bt - 1}) / {bt};
  {k_place}<<<grid, {bt}, 0, stream>>>(
      n_sites, update_hold, lat, d_lattice_h12, d_mode_ids, d_indices4, d_params2, d_x, d_x_hold);
  return cudaGetLastError();
}}

static __global__ __launch_bounds__({bt}) void {k_pb}(
    int32_t n_sites,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ d_mode_ids,
    const int32_t* __restrict__ d_indices4,
    const double* __restrict__ d_params2,
    const double* __restrict__ x,
    double* __restrict__ d_grad,
    double* __restrict__ d_sym6) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
  if (s < n_sites) {{
    const int32_t mt = d_mode_ids[s];
    const int32_t iv = d_indices4[4 * s + 0];
    const int32_t p0 = d_indices4[4 * s + 1];
    const int32_t p1 = d_indices4[4 * s + 2];
    const int32_t p2 = d_indices4[4 * s + 3];
    (void)mt; (void)p2;
    const double w1 = d_params2[2 * s + 0];
    const double w2 = d_params2[2 * s + 1];
    (void)w1; (void)w2;
    const double fv_x = d_grad[3 * iv + 0], fv_y = d_grad[3 * iv + 1], fv_z = d_grad[3 * iv + 2];
    d_grad[3 * iv + 0] = 0.0; d_grad[3 * iv + 1] = 0.0; d_grad[3 * iv + 2] = 0.0;
    const double x0 = x[3 * p0 + 0], y0 = x[3 * p0 + 1], z0 = x[3 * p0 + 2];
    double u1_x = 0.0, u1_y = 0.0, u1_z = 0.0;
    gc_spatial_detail::minimum_image_delta(
        x0, y0, z0, x[3 * p1 + 0], x[3 * p1 + 1], x[3 * p1 + 2], lat, u1_x, u1_y, u1_z);
{pb_body}
  }}
  if (d_sym6 != nullptr) gc_spatial_detail::reduce_sym_tensor6_cta(s0, s1, s2, s3, s4, s5, d_sym6);
}}

inline cudaError_t launch_pullback_{spec.name}(
    int32_t n_sites,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* d_mode_ids, const int32_t* d_indices4, const double* d_params2,
    const double* d_x, double* d_grad, double* d_sym6, cudaStream_t stream = nullptr) {{
  if (n_sites <= 0) return cudaSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_sites + {bt - 1}) / {bt};
  {k_pb}<<<grid, {bt}, 0, stream>>>(
      n_sites, lat, d_lattice_h12, d_mode_ids, d_indices4, d_params2, d_x, d_grad, d_sym6);
  return cudaGetLastError();
}}
"""


def _emit_spec_host(
    spec: FramePullbackSpec,
    dmodes: tuple[DifferentiatedFrameMode, ...],
    *,
    prefix: str,
) -> str:
    eval_blocks: list[str] = []
    fwd_fns: dict[str, str] = {}
    pb_fns: dict[str, str] = {}
    for dm in dmodes:
        src, fn_f, fn_p = _emit_mode_evaluators(
            dm, fn_prefix=f"{prefix}_{spec.name}", target="cpp"
        )
        eval_blocks.append(src)
        fwd_fns[dm.spec.name] = fn_f
        pb_fns[dm.spec.name] = fn_p

    place_body = _emit_place_body(dmodes, fwd_fns, is_cuda=False)
    pb_body = _emit_pullback_body(dmodes, pb_fns, is_cuda=False)
    return f"""{chr(10).join(eval_blocks)}
inline void eval_place_{spec.name}_fp64(
    int32_t n_sites,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const int32_t* mode_ids, const int32_t* indices4, const double* params2,
    double* x) noexcept {{
  if (n_sites <= 0) return;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, nullptr);
  for (int32_t s = 0; s < n_sites; ++s) {{
    const int32_t mt = mode_ids[s];
    const int32_t iv = indices4[4 * s + 0];
    const int32_t p0 = indices4[4 * s + 1];
    const int32_t p1 = indices4[4 * s + 2];
    const int32_t p2 = indices4[4 * s + 3];
    (void)mt; (void)p2;
    const double w1 = params2[2 * s + 0];
    const double w2 = params2[2 * s + 1];
    (void)w1; (void)w2;
    const double x0 = x[3 * p0 + 0], y0 = x[3 * p0 + 1], z0 = x[3 * p0 + 2];
    double u1_x = 0.0, u1_y = 0.0, u1_z = 0.0;
    gc_spatial_detail::minimum_image_delta(
        x0, y0, z0, x[3 * p1 + 0], x[3 * p1 + 1], x[3 * p1 + 2], lat, u1_x, u1_y, u1_z);
    double dx = 0.0, dy = 0.0, dz = 0.0;
{place_body}
    x[3 * iv + 0] = x0 + dx; x[3 * iv + 1] = y0 + dy; x[3 * iv + 2] = z0 + dz;
  }}
}}

inline void eval_pullback_{spec.name}_fp64(
    int32_t n_sites,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const int32_t* mode_ids, const int32_t* indices4, const double* params2,
    const double* x, double* grad, double* sym6_out) noexcept {{
  if (n_sites <= 0) return;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, nullptr);
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
  for (int32_t s = 0; s < n_sites; ++s) {{
    const int32_t mt = mode_ids[s];
    const int32_t iv = indices4[4 * s + 0];
    const int32_t p0 = indices4[4 * s + 1];
    const int32_t p1 = indices4[4 * s + 2];
    const int32_t p2 = indices4[4 * s + 3];
    (void)mt; (void)p2;
    const double w1 = params2[2 * s + 0];
    const double w2 = params2[2 * s + 1];
    (void)w1; (void)w2;
    const double fv_x = grad[3 * iv + 0], fv_y = grad[3 * iv + 1], fv_z = grad[3 * iv + 2];
    grad[3 * iv + 0] = 0.0; grad[3 * iv + 1] = 0.0; grad[3 * iv + 2] = 0.0;
    const double x0 = x[3 * p0 + 0], y0 = x[3 * p0 + 1], z0 = x[3 * p0 + 2];
    double u1_x = 0.0, u1_y = 0.0, u1_z = 0.0;
    gc_spatial_detail::minimum_image_delta(
        x0, y0, z0, x[3 * p1 + 0], x[3 * p1 + 1], x[3 * p1 + 2], lat, u1_x, u1_y, u1_z);
{pb_body}
  }}
  if (sym6_out != nullptr) {{
    sym6_out[0] += s0; sym6_out[1] += s1; sym6_out[2] += s2;
    sym6_out[3] += s3; sym6_out[4] += s4; sym6_out[5] += s5;
  }}
}}
"""


def emit_frame_pullback_header(
    specs: typing.Sequence[FramePullbackSpec],
    *,
    namespace: str = "gc_frame_pullback",
    symbol_prefix: str = "gc_fp",
) -> str:
    """Emit a self-contained dual C++17 / CUDA header for frame placement & VJP pullback."""
    if not specs:
        raise ValueError("specs must be non-empty")
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate FramePullbackSpec name: {sp.name!r}")
        seen.add(sp.name)

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))
    spatial_prelude = emit_spatial_prelude(
        target="dual", detail_namespace="gc_spatial_detail", include_headers=False
    )

    cuda_blocks: list[str] = []
    cpu_blocks: list[str] = []
    for sp in specs:
        dmodes = tuple(differentiate_frame_mode(m) for m in sp.modes)
        cuda_blocks.append(_emit_spec_cuda(sp, dmodes, prefix=f"{symbol_prefix}_cu"))
        cpu_blocks.append(_emit_spec_host(sp, dmodes, prefix=f"{symbol_prefix}_cpu"))

    return (
        "// AUTO-GENERATED BY generative-compiler (tensor.frame_pullback)\n"
        "// Domain-agnostic local-frame placement & exact symbolic-AD VJP pullback kernels.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#ifdef __CUDACC__\n"
        "#include <cuda_runtime.h>\n"
        "#endif\n\n"
        f"{ns_open}\n\n"
        f"{spatial_prelude}\n"
        "#ifdef __CUDACC__\n"
        + "\n".join(cuda_blocks)
        + "\n#endif\n\n"
        + "\n".join(cpu_blocks)
        + f"\n\n{ns_close}\n"
    )


__all__ = [
    "DifferentiatedFrameMode",
    "FrameModeSpec",
    "FramePullbackSpec",
    "differentiate_frame_mode",
    "emit_frame_pullback_header",
]
