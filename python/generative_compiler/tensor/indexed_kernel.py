"""Domain-agnostic sparse indexed stencil compiler (TensorIR + AD -> CUDA / C++17).

Lowers arbitrary fixed-arity sparse hyperedge stencils over 3D point clouds
(with optional upper-triangular periodic lattice metric) into fused CUDA and
C++17 kernels without hand-written derivatives:

1. **Symbolic Reverse-Mode AD**: Differentiates a scalar TensorIR objective
   ``value = f(invariants..., params...)`` via :func:`transpose_program`.
2. **Dead-Zero AD Pruning**: Eliminates zero-valued invariant gradient outputs
   (e.g. eliding radial pullbacks on pure angular objectives) via
   :func:`prune_ad_zero_branches`.
3. **Scalar Optimization & Hardware Lowering**: Runs :func:`optimize`,
   :func:`prepare_for_backend(..., "scalar")`, Sethi-Ullman minimum-register
   scheduling, FMA contraction, reciprocal CSE, rational power lowering, and
   CUDA hardware ``sincos`` / ``sincosf`` fusion (:func:`emit_scalar_cpp`).
4. **Exact Pullback & Symmetric Bilinear Stress Tensor**: Fuses the compiled
   invariant derivatives with singularity-free 2/3/4-vertex geometric pullbacks
   and optional 6-component symmetric bilinear reduction
   ``sum_a (r_a - r_ref) outer (grad_sign * dvalue/dr_a)``.
5. **Dual Precision & Execution Targets**: Emits pure bare-pointer FP64 and
   mixed-precision ``fp32_accum_fp64`` kernels supporting:
   - Standalone C-ABI shared libraries (``compile_indexed_stencil_bundle``)
   - Dual C++17/CUDA headers (``emit_indexed_stencil_header``) providing CUDA
     ``launch_*`` (with optional device-side ``d_lattice_h12`` pointer for
     zero-recapture CUDA Graphs), host per-item ``step_*`` (for zero-atomic
     OpenMP thread-local buffers), and host batch ``eval_*``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from generative_compiler.common.cuda_target import (
    normalize_cuda_compile_architecture,
)
from generative_compiler.tensor._cuda_spatial_prelude import emit_spatial_prelude
from generative_compiler.tensor.ad_program import COTANGENT_PREFIX, transpose_program
from generative_compiler.tensor.ir import Node, constant, input_tensor
from generative_compiler.tensor.optimize import (
    optimize,
    prepare_for_backend,
    prune_ad_zero_branches,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.scalar_cpp import emit_scalar_cpp
from generative_compiler.tensor.types import TensorSpec

StencilGeometryKind = typing.Literal[
    "pair_distance", "triplet_bend", "quad_twist", "coord_graph"
]
StencilPrecision = typing.Literal["fp64", "fp32_accum_fp64", "fp32_to_fp64"]
StencilTarget = typing.Literal["cuda", "cpp"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INVARIANT_NAMES: dict[str, tuple[str, ...]] = {
    "pair_distance": ("r",),
    "triplet_bend": ("r1", "r2", "theta"),
    "quad_twist": ("phi",),
}
_ARITY: dict[str, int] = {
    "pair_distance": 2,
    "triplet_bend": 3,
    "quad_twist": 4,
}


def _stencil_invariants(geometry: StencilGeometryKind, arity: int) -> tuple[str, ...]:
    if geometry == "coord_graph":
        return tuple(
            f"d{axis}_{v}" for v in range(1, arity) for axis in ("x", "y", "z")
        )
    return _INVARIANT_NAMES[geometry]


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid {label}: {name!r}")
    return name


def _is_zero_constant(node: Node) -> bool:
    if node.op != "constant":
        return False
    vals = node.attrs["values"]
    return len(vals) == 1 and Fraction(*vals[0]) == 0


def _rebuild_with_replacements(
    program: Program, replacements: dict[Node, Node]
) -> Program:
    """Clone ``program`` substituting nodes present in ``replacements``."""
    memo: dict[Node, Node] = {}

    def clone(nd: Node) -> Node:
        if nd in replacements:
            return replacements[nd]
        if nd in memo:
            return memo[nd]
        new_inputs = tuple(clone(a) for a in nd.inputs)
        out = (
            nd
            if new_inputs == nd.inputs
            else Node(nd.op, new_inputs, nd.spec, nd.attributes)
        )
        memo[nd] = out
        return out

    return Program(
        {k: clone(v) for k, v in program.outputs.items()},
        provenance=program.provenance,
    )


@dataclass(frozen=True)
class IndexedStencilSpec:
    """Pure TensorIR specification of a fixed-arity sparse 3D geometric stencil.

    The ``objective_program`` must expose a single scalar output ``"value"``
    expressed purely in terms of the geometry's scalar invariants
    (``"r"`` for ``pair_distance``; ``"r1"``, ``"r2"``, ``"theta"`` for
    ``triplet_bend``; ``"phi"`` for ``quad_twist``; or relative periodic
    displacements ``"dx_1", "dy_1", "dz_1", ..., "dx_{K-1}", "dy_{K-1}",
    "dz_{K-1}"`` for ``coord_graph`` with ``coord_arity=K``), per-item
    ``param_names``, per-vertex attributes ``f"{attr}_{slot}"`` from
    ``vertex_attr_names``, and scalar launch ``uniform_names``.
    ``grad_sign`` controls the sign applied to the spatial gradient
    (``-1`` for negative gradient / steepest descent, ``+1`` for positive gradient).
    """

    name: str
    geometry: StencilGeometryKind
    param_names: tuple[str, ...]
    objective_program: Program
    grad_sign: typing.Literal[-1, 1] = -1
    coord_arity: int | None = None
    vertex_attr_names: tuple[str, ...] = ()
    uniform_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_ident(self.name, "stencil name")
        if self.geometry not in (*_INVARIANT_NAMES, "coord_graph"):
            raise ValueError(f"Unsupported geometry: {self.geometry!r}")
        if self.geometry == "coord_graph":
            if self.coord_arity is None or self.coord_arity < 2:
                raise ValueError(
                    "coord_graph geometry requires coord_arity >= 2"
                )
        elif self.coord_arity is not None and self.coord_arity != _ARITY[self.geometry]:
            raise ValueError(
                f"coord_arity={self.coord_arity} disagrees with {self.geometry} arity {_ARITY[self.geometry]}"
            )
        if self.grad_sign not in (-1, 1):
            raise ValueError(f"grad_sign must be -1 or 1, got {self.grad_sign!r}")
        for pname in self.param_names:
            _validate_ident(pname, "param_name")
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError(f"Duplicate param_names in {self.name!r}")
        for aname in self.vertex_attr_names:
            _validate_ident(aname, "vertex_attr_name")
        if len(set(self.vertex_attr_names)) != len(self.vertex_attr_names):
            raise ValueError(f"Duplicate vertex_attr_names in {self.name!r}")
        for uname in self.uniform_names:
            _validate_ident(uname, "uniform_name")
        if len(set(self.uniform_names)) != len(self.uniform_names):
            raise ValueError(f"Duplicate uniform_names in {self.name!r}")

        invariants = set(_stencil_invariants(self.geometry, self.arity))
        vattr_inputs = set(self.vertex_attr_input_names)
        param_set = set(self.param_names)
        uniform_set = set(self.uniform_names)
        groups = [
            ("invariants", invariants),
            ("param_names", param_set),
            ("vertex_attr_inputs", vattr_inputs),
            ("uniform_names", uniform_set),
        ]
        for idx_a, (label_a, set_a) in enumerate(groups):
            for label_b, set_b in groups[idx_a + 1 :]:
                overlap = set_a.intersection(set_b)
                if overlap:
                    raise ValueError(
                        f"{label_a} collide with {label_b}: {sorted(overlap)}"
                    )
        if "value" not in self.objective_program.outputs:
            raise ValueError("objective_program must expose scalar output 'value'")
        val_node = self.objective_program.outputs["value"]
        if val_node.spec.shape != ():
            raise ValueError(
                f"objective_program 'value' must be scalar (), got {val_node.spec.shape}"
            )
        allowed = invariants | param_set | vattr_inputs | uniform_set
        for nd in self.objective_program.live_nodes:
            if nd.op == "input":
                nm = str(nd.attrs["name"])
                if nm not in allowed:
                    raise ValueError(
                        f"objective_program references unknown input {nm!r}; allowed={sorted(allowed)}"
                    )
                if nd.spec.shape != () or nd.spec.dtype != "float64":
                    raise ValueError(
                        f"Input {nm!r} must be scalar float64, got {nd.spec}"
                    )

    @property
    def arity(self) -> int:
        """Number of vertex indices per stencil item."""
        if self.geometry == "coord_graph":
            assert self.coord_arity is not None
            return self.coord_arity
        return _ARITY[self.geometry]

    @property
    def invariant_names(self) -> tuple[str, ...]:
        """Ordered geometric invariant names differentiated by AD."""
        return _stencil_invariants(self.geometry, self.arity)

    @property
    def vertex_attr_input_names(self) -> tuple[str, ...]:
        """Ordered per-vertex attribute TensorIR input names ``<attr>_<slot>``."""
        return tuple(
            f"{attr}_{slot}"
            for attr in self.vertex_attr_names
            for slot in range(self.arity)
        )


@dataclass(frozen=True)
class DifferentiatedStencilIR:
    """Optimized joint ``(value, active invariant gradients)`` scalar TensorIR."""

    spec: IndexedStencilSpec
    joint_program: Program
    live_inputs: tuple[str, ...]
    active_grads: tuple[str, ...]


@dataclass(frozen=True)
class IndexedStencilArtifact:
    """Compiled standalone C-ABI shared library artifact for sparse stencils."""

    out_dir: Path
    source_path: Path
    so_path: Path
    target: StencilTarget
    precisions: tuple[StencilPrecision, ...]
    symbol_prefix: str
    differentiated: tuple[DifferentiatedStencilIR, ...]
    sincos_fused_count: int


def differentiate_stencil_ir(spec: IndexedStencilSpec) -> DifferentiatedStencilIR:
    """Run reverse-mode AD + dead-zero branch pruning + scalar IR optimization."""
    invariants = spec.invariant_names
    in_map = {
        str(nd.attrs["name"]): nd
        for nd in spec.objective_program.live_nodes
        if nd.op == "input"
    }

    diff_repl: dict[Node, Node] = {}
    live_invs: list[str] = []
    for inv in invariants:
        if inv in in_map:
            live_invs.append(inv)
            nd = in_map[inv]
            if not nd.spec.differentiable:
                diff_repl[nd] = input_tensor(inv, replace(nd.spec, differentiable=True))
    primal = (
        _rebuild_with_replacements(spec.objective_program, diff_repl)
        if diff_repl
        else spec.objective_program
    )

    out_map: dict[str, Node] = {"value": primal.outputs["value"]}
    scalar_f64 = TensorSpec((), dtype="float64", role="constant")
    if live_invs:
        vjp = transpose_program(
            primal,
            ("value",),
            inputs=tuple(live_invs),
            allow_comparison_where=True,
        )
        seed_name = f"{COTANGENT_PREFIX}value"
        one = constant(1, scalar_f64)
        seed_repl = {
            nd: one
            for nd in vjp.program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == seed_name
        }
        vjp_seeded = prune_ad_zero_branches(
            _rebuild_with_replacements(vjp.program, seed_repl)
        )
        for inv in live_invs:
            out_map[f"dval_d{inv}"] = vjp_seeded.outputs[f"{COTANGENT_PREFIX}{inv}"]

    zero_c = constant(0, scalar_f64)
    for inv in invariants:
        key = f"dval_d{inv}"
        if key not in out_map:
            out_map[key] = zero_c

    # Canonicalize input node specs (differentiable=False) before combining primal and
    # VJP graphs into a single joint Program (comparison-where VJP marks inputs
    # non-differentiable while primal keeps them differentiable).
    canon_inputs: dict[str, Node] = {}

    def _canon_clone(nd: Node, memo: dict[Node, Node]) -> Node:
        if nd in memo:
            return memo[nd]
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            if nm not in canon_inputs:
                canon_inputs[nm] = (
                    input_tensor(nm, replace(nd.spec, differentiable=False))
                    if nd.spec.differentiable
                    else nd
                )
            memo[nd] = canon_inputs[nm]
            return canon_inputs[nm]
        new_inputs = tuple(_canon_clone(a, memo) for a in nd.inputs)
        new_spec = (
            replace(nd.spec, differentiable=False)
            if nd.spec.differentiable
            else nd.spec
        )
        out = (
            nd
            if (new_inputs == nd.inputs and new_spec == nd.spec)
            else Node(nd.op, new_inputs, new_spec, nd.attributes)
        )
        memo[nd] = out
        return out

    canon_memo: dict[Node, Node] = {}
    canon_out_map = {k: _canon_clone(v, canon_memo) for k, v in out_map.items()}

    joint = prepare_for_backend(
        optimize(
            prune_ad_zero_branches(Program(canon_out_map, provenance=primal.provenance))
        ),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    active_grads = tuple(
        inv
        for inv in invariants
        if not _is_zero_constant(joint.outputs[f"dval_d{inv}"])
    )
    pruned_outputs = {"value": joint.outputs["value"]}
    for inv in active_grads:
        pruned_outputs[f"dval_d{inv}"] = joint.outputs[f"dval_d{inv}"]
    compact_joint = prepare_for_backend(
        Program(pruned_outputs, provenance=primal.provenance),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    live_in_set = {
        str(nd.attrs["name"]) for nd in compact_joint.live_nodes if nd.op == "input"
    }
    live_inputs = tuple(
        nm
        for nm in (
            *invariants,
            *spec.param_names,
            *spec.vertex_attr_input_names,
            *spec.uniform_names,
        )
        if nm in live_in_set
    )
    return DifferentiatedStencilIR(
        spec=spec,
        joint_program=compact_joint,
        live_inputs=live_inputs,
        active_grads=active_grads,
    )


def _emit_stencil_body(
    diff_ir: DifferentiatedStencilIR,
    *,
    target: StencilTarget,
    precision: StencilPrecision,
    eval_fn: str,
    detail_ns: str,
    idx_var: str,
    atomic_scatter: bool,
) -> str:
    """Emit the per-item geometry -> IR evaluation -> pullback -> scatter body."""
    spec = diff_ir.spec
    is_cuda = target == "cuda"
    is_f32_eval = precision in ("fp32_accum_fp64", "fp32_to_fp64")
    grad_is_f32 = precision == "fp32_accum_fp64"
    scalar_t = "float" if is_f32_eval else "double"
    sfx = "f" if is_f32_eval else ""
    ns = "" if is_cuda else "std::"
    fmax = f"{ns}fmax{sfx}" if is_cuda else "std::fmax"
    fmin = f"{ns}fmin{sfx}" if is_cuda else "std::fmin"
    sqrt_fn = f"{ns}sqrt{sfx}" if is_cuda else "std::sqrt"
    acos_fn = f"{ns}acos{sfx}" if is_cuda else "std::acos"
    atan2_fn = f"{ns}atan2{sfx}" if is_cuda else "std::atan2"
    eps_r2 = "1e-24f" if is_f32_eval else "1e-30"
    eps_sin = "1e-6f" if is_f32_eval else "1e-12"
    sign_prefix = "-" if spec.grad_sign == -1 else ""
    neg_sign_prefix = "" if spec.grad_sign == -1 else "-"

    def ldg_i(ptr: str, idx: str) -> str:
        return (
            f"__ldg({ptr} + {idx})"
            if (is_cuda and is_f32_eval)
            else f"{ptr}[{idx}]"
        )

    def ldg_x(idx: str) -> str:
        return (
            f"__ldg(coords + {idx})"
            if (is_cuda and is_f32_eval)
            else f"coords[{idx}]"
        )

    def ldg_real(ptr: str, idx: str) -> str:
        raw = (
            f"__ldg({ptr} + {idx})"
            if (is_cuda and is_f32_eval)
            else f"{ptr}[{idx}]"
        )
        return f"static_cast<float>({raw})" if is_f32_eval else raw

    def add_g(vertex_var: str, comp: int, val: str) -> str:
        cast_val = (
            f"static_cast<double>({val})"
            if (is_f32_eval and not grad_is_f32)
            else val
        )
        if atomic_scatter:
            return f"{detail_ns}::atomic_add_real(out_grad + 3 * {vertex_var} + {comp}, {cast_val});"
        return f"out_grad[3 * {vertex_var} + {comp}] += {cast_val};"

    vertex_vars = (
        tuple(f"v_{v}" for v in range(spec.arity))
        if spec.geometry == "coord_graph"
        else ("i", "j", "k", "l")[: spec.arity]
    )
    inv_set = set(spec.invariant_names)
    param_set = set(spec.param_names)
    vattr_set = set(spec.vertex_attr_input_names)
    uniform_set = set(spec.uniform_names)

    n_params = len(spec.param_names)
    param_idx = {nm: idx for idx, nm in enumerate(spec.param_names)}
    input_loads: list[str] = []
    for nm in spec.param_names:
        if nm in diff_ir.live_inputs:
            input_loads.append(
                f"    const {scalar_t} p_{nm} = {ldg_real('params', f'{n_params} * {idx_var} + {param_idx[nm]}')};"
            )
    for attr in spec.vertex_attr_names:
        for slot, vvar in enumerate(vertex_vars):
            in_nm = f"{attr}_{slot}"
            if in_nm in diff_ir.live_inputs:
                input_loads.append(
                    f"    const {scalar_t} va_{in_nm} = {ldg_real(f'attr_{attr}', vvar)};"
                )
    for uname in spec.uniform_names:
        if uname in diff_ir.live_inputs:
            cast_u = (
                f"static_cast<float>(u_arg_{uname})"
                if is_f32_eval
                else f"u_arg_{uname}"
            )
            input_loads.append(f"    const {scalar_t} u_{uname} = {cast_u};")

    call_in_args: list[str] = []
    for nm in diff_ir.live_inputs:
        if nm in inv_set:
            call_in_args.append(nm)
        elif nm in param_set:
            call_in_args.append(f"p_{nm}")
        elif nm in vattr_set:
            call_in_args.append(f"va_{nm}")
        elif nm in uniform_set:
            call_in_args.append(f"u_{nm}")
        else:
            raise AssertionError(f"Unclassified stencil input {nm!r}")

    out_decls = [f"    {scalar_t} v_out = 0.0{sfx};"]
    call_out_args = ["v_out"]
    for inv in diff_ir.active_grads:
        out_decls.append(f"    {scalar_t} dval_d{inv} = 0.0{sfx};")
        call_out_args.append(f"dval_d{inv}")
    ir_call = (
        "\n".join(input_loads + out_decls)
        + f"\n    {eval_fn}({', '.join([*call_in_args, *call_out_args])});\n"
        + "    val = v_out;"
    )

    if spec.geometry == "coord_graph":
        arity = spec.arity
        lines: list[str] = []
        for slot in range(arity):
            lines.append(
                f"    const int32_t v_{slot} = {ldg_i('indices', f'{arity} * {idx_var} + {slot}')};"
            )
        lines.append(
            f"    const double x_0 = {ldg_x('3 * v_0 + 0')}, y_0 = {ldg_x('3 * v_0 + 1')}, z_0 = {ldg_x('3 * v_0 + 2')};"
        )
        for slot in range(1, arity):
            lines.append(f"    {scalar_t} dx_{slot}, dy_{slot}, dz_{slot};")
            lines.append(
                f"    {detail_ns}::minimum_image_delta("
                f"x_0, y_0, z_0, "
                f"{ldg_x(f'3 * v_{slot} + 0')}, {ldg_x(f'3 * v_{slot} + 1')}, {ldg_x(f'3 * v_{slot} + 2')}, "
                f"lat, dx_{slot}, dy_{slot}, dz_{slot});"
            )
            lines.append(f"    (void)dx_{slot}; (void)dy_{slot}; (void)dz_{slot};")
        lines.append(ir_call)
        lines.append(
            f"    {scalar_t} g0x = 0.0{sfx}, g0y = 0.0{sfx}, g0z = 0.0{sfx};"
        )
        for slot in range(1, arity):
            gx_e = (
                f"{sign_prefix}dval_ddx_{slot}"
                if f"dx_{slot}" in diff_ir.active_grads
                else f"0.0{sfx}"
            )
            gy_e = (
                f"{sign_prefix}dval_ddy_{slot}"
                if f"dy_{slot}" in diff_ir.active_grads
                else f"0.0{sfx}"
            )
            gz_e = (
                f"{sign_prefix}dval_ddz_{slot}"
                if f"dz_{slot}" in diff_ir.active_grads
                else f"0.0{sfx}"
            )
            lines.append(
                f"    const {scalar_t} gx_{slot} = {gx_e}, gy_{slot} = {gy_e}, gz_{slot} = {gz_e};"
            )
            lines.append(
                f"    {add_g(f'v_{slot}', 0, f'gx_{slot}')} "
                f"{add_g(f'v_{slot}', 1, f'gy_{slot}')} "
                f"{add_g(f'v_{slot}', 2, f'gz_{slot}')}"
            )
            lines.append(
                f"    g0x -= gx_{slot}; g0y -= gy_{slot}; g0z -= gz_{slot};"
            )
        lines.append(
            f"    {add_g('v_0', 0, 'g0x')} {add_g('v_0', 1, 'g0y')} {add_g('v_0', 2, 'g0z')}"
        )
        lines.append("    if (sym6 != nullptr) {")
        for slot in range(1, arity):
            lines.append(
                f"      s0 += dx_{slot} * gx_{slot}; s1 += dy_{slot} * gy_{slot}; s2 += dz_{slot} * gz_{slot};"
            )
            lines.append(
                f"      s3 += dx_{slot} * gy_{slot}; s4 += dx_{slot} * gz_{slot}; s5 += dy_{slot} * gz_{slot};"
            )
        lines.append("    }")
        return "\n".join(lines)

    if spec.geometry == "pair_distance":
        inv_r_expr = (
            f"const float r2 = {fmax}(dx * dx + dy * dy + dz * dz, {eps_r2});\n"
            f"    const float inv_r = rsqrtf(r2);\n"
            f"    const float r = r2 * inv_r;"
            if (is_cuda and is_f32_eval)
            else f"const {scalar_t} r2 = {fmax}(dx * dx + dy * dy + dz * dz, {eps_r2});\n"
            f"    const {scalar_t} r = {sqrt_fn}(r2);\n"
            f"    const {scalar_t} inv_r = 1.0{sfx} / r;"
        )
        g_scale = (
            f"    const {scalar_t} g_over_r = {sign_prefix}dval_dr * inv_r;\n"
            if "r" in diff_ir.active_grads
            else f"    const {scalar_t} g_over_r = 0.0{sfx};\n"
        )
        return f"""    const int32_t i = {ldg_i("indices", f"2 * {idx_var} + 0")};
    const int32_t j = {ldg_i("indices", f"2 * {idx_var} + 1")};
    {scalar_t} dx, dy, dz;
    {detail_ns}::minimum_image_delta(
        {ldg_x("3 * i + 0")}, {ldg_x("3 * i + 1")}, {ldg_x("3 * i + 2")},
        {ldg_x("3 * j + 0")}, {ldg_x("3 * j + 1")}, {ldg_x("3 * j + 2")},
        lat, dx, dy, dz);
    {inv_r_expr}
    (void)r;
{ir_call}
{g_scale}    const {scalar_t} gjx = g_over_r * dx, gjy = g_over_r * dy, gjz = g_over_r * dz;
    {add_g("i", 0, "-gjx")} {add_g("i", 1, "-gjy")} {add_g("i", 2, "-gjz")}
    {add_g("j", 0, "gjx")} {add_g("j", 1, "gjy")} {add_g("j", 2, "gjz")}
    if (sym6 != nullptr) {{
      s0 = dx * gjx; s1 = dy * gjy; s2 = dz * gjz;
      s3 = dx * gjy; s4 = dx * gjz; s5 = dy * gjz;
    }}"""

    if spec.geometry == "triplet_bend":
        r_setup = (
            f"const float r1_sq = {fmax}(ux * ux + uy * uy + uz * uz, {eps_r2});\n"
            f"    const float r2_sq = {fmax}(wx * wx + wy * wy + wz * wz, {eps_r2});\n"
            f"    const float inv_r1 = rsqrtf(r1_sq), inv_r2 = rsqrtf(r2_sq);\n"
            f"    const float r1 = r1_sq * inv_r1, r2 = r2_sq * inv_r2;"
            if (is_cuda and is_f32_eval)
            else f"const {scalar_t} r1 = {sqrt_fn}({fmax}(ux * ux + uy * uy + uz * uz, {eps_r2}));\n"
            f"    const {scalar_t} r2 = {sqrt_fn}({fmax}(wx * wx + wy * wy + wz * wz, {eps_r2}));\n"
            f"    const {scalar_t} inv_r1 = 1.0{sfx} / r1, inv_r2 = 1.0{sfx} / r2;"
        )
        g_lines = [
            f"    {scalar_t} gix = 0.0{sfx}, giy = 0.0{sfx}, giz = 0.0{sfx};",
            f"    {scalar_t} gkx = 0.0{sfx}, gky = 0.0{sfx}, gkz = 0.0{sfx};",
        ]
        if "theta" in diff_ir.active_grads:
            # d(theta)/d(r_i) = -(what - c*uhat) / (r1 * sin(theta)); multiply by grad_sign
            g_lines.extend(
                [
                    f"    const {scalar_t} sin_t = {fmax}({sqrt_fn}({fmax}(0.0{sfx}, 1.0{sfx} - c * c)), {eps_sin});",
                    f"    const {scalar_t} pre = {neg_sign_prefix}dval_dtheta / sin_t;",
                    f"    const {scalar_t} pre_u = pre * inv_r1, pre_w = pre * inv_r2;",
                    "    gix += pre_u * (what_x - c * uhat_x); giy += pre_u * (what_y - c * uhat_y); giz += pre_u * (what_z - c * uhat_z);",
                    "    gkx += pre_w * (uhat_x - c * what_x); gky += pre_w * (uhat_y - c * what_y); gkz += pre_w * (uhat_z - c * what_z);",
                ]
            )
        if "r1" in diff_ir.active_grads:
            g_lines.append(
                f"    gix += ({sign_prefix}dval_dr1) * uhat_x; giy += ({sign_prefix}dval_dr1) * uhat_y; giz += ({sign_prefix}dval_dr1) * uhat_z;"
            )
        if "r2" in diff_ir.active_grads:
            g_lines.append(
                f"    gkx += ({sign_prefix}dval_dr2) * what_x; gky += ({sign_prefix}dval_dr2) * what_y; gkz += ({sign_prefix}dval_dr2) * what_z;"
            )
        return f"""    const int32_t i = {ldg_i("indices", f"3 * {idx_var} + 0")};
    const int32_t j = {ldg_i("indices", f"3 * {idx_var} + 1")};
    const int32_t k = {ldg_i("indices", f"3 * {idx_var} + 2")};
    const double xj = {ldg_x("3 * j + 0")}, yj = {ldg_x("3 * j + 1")}, zj = {ldg_x("3 * j + 2")};
    {scalar_t} ux, uy, uz, wx, wy, wz;
    {detail_ns}::minimum_image_delta(xj, yj, zj, {ldg_x("3 * i + 0")}, {ldg_x("3 * i + 1")}, {ldg_x("3 * i + 2")}, lat, ux, uy, uz);
    {detail_ns}::minimum_image_delta(xj, yj, zj, {ldg_x("3 * k + 0")}, {ldg_x("3 * k + 1")}, {ldg_x("3 * k + 2")}, lat, wx, wy, wz);
    {r_setup}
    const {scalar_t} uhat_x = ux * inv_r1, uhat_y = uy * inv_r1, uhat_z = uz * inv_r1;
    const {scalar_t} what_x = wx * inv_r2, what_y = wy * inv_r2, what_z = wz * inv_r2;
    const {scalar_t} c = {fmin}(1.0{sfx}, {fmax}(-1.0{sfx}, uhat_x * what_x + uhat_y * what_y + uhat_z * what_z));
    const {scalar_t} theta = {acos_fn}(c);
    (void)r1; (void)r2; (void)theta;
{ir_call}
{chr(10).join(g_lines)}
    {add_g("i", 0, "gix")} {add_g("i", 1, "giy")} {add_g("i", 2, "giz")}
    {add_g("k", 0, "gkx")} {add_g("k", 1, "gky")} {add_g("k", 2, "gkz")}
    {add_g("j", 0, "-(gix + gkx)")} {add_g("j", 1, "-(giy + gky)")} {add_g("j", 2, "-(giz + gkz)")}
    if (sym6 != nullptr) {{
      s0 = ux * gix + wx * gkx; s1 = uy * giy + wy * gky; s2 = uz * giz + wz * gkz;
      s3 = ux * giy + wx * gky; s4 = ux * giz + wx * gkz; s5 = uy * giz + wy * gkz;
    }}"""

    # quad_twist (singularity-free 4-vertex Blondel-Karplus twist angle pullback)
    scaled_dp = (
        f"{sign_prefix}dval_dphi" if "phi" in diff_ir.active_grads else f"0.0{sfx}"
    )
    return f"""    const int32_t i = {ldg_i("indices", f"4 * {idx_var} + 0")};
    const int32_t j = {ldg_i("indices", f"4 * {idx_var} + 1")};
    const int32_t k = {ldg_i("indices", f"4 * {idx_var} + 2")};
    const int32_t l = {ldg_i("indices", f"4 * {idx_var} + 3")};
    const double xi = {ldg_x("3 * i + 0")}, yi = {ldg_x("3 * i + 1")}, zi = {ldg_x("3 * i + 2")};
    const double xj = {ldg_x("3 * j + 0")}, yj = {ldg_x("3 * j + 1")}, zj = {ldg_x("3 * j + 2")};
    const double xk = {ldg_x("3 * k + 0")}, yk = {ldg_x("3 * k + 1")}, zk = {ldg_x("3 * k + 2")};
    const double xl = {ldg_x("3 * l + 0")}, yl = {ldg_x("3 * l + 1")}, zl = {ldg_x("3 * l + 2")};
    {scalar_t} b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    {detail_ns}::minimum_image_delta(xi, yi, zi, xj, yj, zj, lat, b1x, b1y, b1z);
    {detail_ns}::minimum_image_delta(xj, yj, zj, xk, yk, zk, lat, b2x, b2y, b2z);
    {detail_ns}::minimum_image_delta(xk, yk, zk, xl, yl, zl, lat, b3x, b3y, b3z);
    const {scalar_t} mx = b1y * b2z - b1z * b2y, my = b1z * b2x - b1x * b2z, mz = b1x * b2y - b1y * b2x;
    const {scalar_t} nx = b2y * b3z - b2z * b3y, ny = b2z * b3x - b2x * b3z, nz = b2x * b3y - b2y * b3x;
    const {scalar_t} b2_sq = {fmax}(b2x * b2x + b2y * b2y + b2z * b2z, {eps_r2});
    const {scalar_t} inv_b2_sq = 1.0{sfx} / b2_sq, b2_norm = {sqrt_fn}(b2_sq);
    const {scalar_t} m_sq = {fmax}(mx * mx + my * my + mz * mz, {eps_r2});
    const {scalar_t} n_sq = {fmax}(nx * nx + ny * ny + nz * nz, {eps_r2});
    const {scalar_t} phi = {atan2_fn}(b2_norm * (b1x * nx + b1y * ny + b1z * nz), mx * nx + my * ny + mz * nz);
{ir_call}
    const {scalar_t} s_dp = {scaled_dp};
    const {scalar_t} sm = -b2_norm / m_sq, sn = b2_norm / n_sq;
    const {scalar_t} dphix_i = sm * mx, dphiy_i = sm * my, dphiz_i = sm * mz;
    const {scalar_t} dphix_l = sn * nx, dphiy_l = sn * ny, dphiz_l = sn * nz;
    const {scalar_t} c12 = (b1x * b2x + b1y * b2y + b1z * b2z) * inv_b2_sq;
    const {scalar_t} c32 = (b3x * b2x + b3y * b2y + b3z * b2z) * inv_b2_sq;
    const {scalar_t} dphix_j = -(1.0{sfx} + c12) * dphix_i + c32 * dphix_l;
    const {scalar_t} dphiy_j = -(1.0{sfx} + c12) * dphiy_i + c32 * dphiy_l;
    const {scalar_t} dphiz_j = -(1.0{sfx} + c12) * dphiz_i + c32 * dphiz_l;
    const {scalar_t} dphix_k = -(dphix_i + dphix_j + dphix_l);
    const {scalar_t} dphiy_k = -(dphiy_i + dphiy_j + dphiy_l);
    const {scalar_t} dphiz_k = -(dphiz_i + dphiz_j + dphiz_l);
    const {scalar_t} gix = s_dp * dphix_i, giy = s_dp * dphiy_i, giz = s_dp * dphiz_i;
    const {scalar_t} gjx = s_dp * dphix_j, gjy = s_dp * dphiy_j, gjz = s_dp * dphiz_j;
    const {scalar_t} gkx = s_dp * dphix_k, gky = s_dp * dphiy_k, gkz = s_dp * dphiz_k;
    const {scalar_t} glx = s_dp * dphix_l, gly = s_dp * dphiy_l, glz = s_dp * dphiz_l;
    {add_g("i", 0, "gix")} {add_g("i", 1, "giy")} {add_g("i", 2, "giz")}
    {add_g("j", 0, "gjx")} {add_g("j", 1, "gjy")} {add_g("j", 2, "gjz")}
    {add_g("k", 0, "gkx")} {add_g("k", 1, "gky")} {add_g("k", 2, "gkz")}
    {add_g("l", 0, "glx")} {add_g("l", 1, "gly")} {add_g("l", 2, "glz")}
    if (sym6 != nullptr) {{
      const {scalar_t} rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
      s0 = (-b1x) * gix + b2x * gkx + rlx * glx;
      s1 = (-b1y) * giy + b2y * gky + rly * gly;
      s2 = (-b1z) * giz + b2z * gkz + rlz * glz;
      s3 = (-b1x) * giy + b2x * gky + rlx * gly;
      s4 = (-b1x) * giz + b2x * gkz + rlx * glz;
      s5 = (-b1y) * giz + b2y * gkz + rly * glz;
    }}"""


def _emit_stencil_kernel(
    diff_ir: DifferentiatedStencilIR,
    *,
    target: StencilTarget,
    precision: StencilPrecision,
    symbol_prefix: str,
    detail_ns: str = "gc_spatial_detail",
    block_threads: int = 128,
    header_mode: bool = False,
) -> tuple[str, int]:
    """Emit scalar IR evaluator + geometric pullback kernel + host/CUDA wrappers."""
    spec = diff_ir.spec
    is_cuda = target == "cuda"
    is_f32_eval = precision in ("fp32_accum_fp64", "fp32_to_fp64")
    grad_is_f32 = precision == "fp32_accum_fp64"
    scalar_t = "float" if is_f32_eval else "double"
    grad_t = "float" if grad_is_f32 else "double"
    sfx = "f" if is_f32_eval else ""

    eval_fn = f"{symbol_prefix}_{spec.name}_{precision}_eval_ir"
    out_order = ("value", *(f"dval_d{inv}" for inv in diff_ir.active_grads))
    scalar_src = emit_scalar_cpp(
        diff_ir.joint_program,
        function_name=eval_fn,
        input_order=diff_ir.live_inputs,
        output_order=out_order,
        scalar_type=scalar_t,
        target=target,
        schedule="min_register",
        fused_accumulation=True,
        caller_owned_checks=True,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
        rational_power_lowering=True,
        fuse_sincos=is_cuda,
        allow_where=True,
    )
    sincos_count = scalar_src.count("sincosf(") + scalar_src.count("sincos(")

    body_core = _emit_stencil_body(
        diff_ir,
        target=target,
        precision=precision,
        eval_fn=eval_fn,
        detail_ns=detail_ns,
        idx_var="tid",
        atomic_scatter=is_cuda,
    )

    extra_k_params = "".join(
        [f"const double* __restrict__ attr_{a}, " for a in spec.vertex_attr_names]
        + [f"double u_arg_{u}, " for u in spec.uniform_names]
    )
    extra_w_params = "".join(
        [f"const double* attr_{a}, " for a in spec.vertex_attr_names]
        + [f"double u_arg_{u}, " for u in spec.uniform_names]
    )
    extra_call_args = "".join(
        [f"attr_{a}, " for a in spec.vertex_attr_names]
        + [f"u_arg_{u}, " for u in spec.uniform_names]
    )
    unused_guards: list[str] = []
    if not any(nm in diff_ir.live_inputs for nm in spec.param_names):
        unused_guards.append("  (void)params;")
    for a in spec.vertex_attr_names:
        if not any(f"{a}_{slot}" in diff_ir.live_inputs for slot in range(spec.arity)):
            unused_guards.append(f"  (void)attr_{a};")
    for u in spec.uniform_names:
        if u not in diff_ir.live_inputs:
            unused_guards.append(f"  (void)u_arg_{u};")
    unused_block = ("\n".join(unused_guards) + "\n") if unused_guards else ""

    c_sym = f"{symbol_prefix}_{spec.name}_{precision}"
    if is_cuda:
        k_sym = f"{c_sym}_kernel"
        cast_d = (lambda x: f"static_cast<double>({x})") if is_f32_eval else (lambda x: x)
        k_qual = "static __global__" if header_mode else "__global__"
        wrapper = (
            f"""inline cudaError_t launch_{spec.name}_{precision}(
    int32_t n_items, const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* indices, const double* params, const double* coords,
    {extra_w_params}{grad_t}* out_grad, double* out_val, double* out_sym6,
    cudaStream_t stream = nullptr) {{
  if (n_items <= 0) return cudaSuccess;
  const {detail_ns}::Lattice3D lat = {detail_ns}::make_lattice(
      h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_items, lat, d_lattice_h12, indices, params, coords, {extra_call_args}out_grad, out_val, out_sym6);
  return cudaGetLastError();
}}"""
            if header_mode
            else f"""extern "C" int {c_sym}(
    int32_t n_items, const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    const int32_t* indices, const double* params, const double* coords,
    {extra_w_params}{grad_t}* out_grad, double* out_val, double* out_sym6, void* stream_ptr) {{
  if (n_items <= 0) return 0;
  const {detail_ns}::Lattice3D lat = {detail_ns}::make_lattice(
      h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_items + {block_threads - 1}) / {block_threads};
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_items, lat, d_lattice_h12, indices, params, coords, {extra_call_args}out_grad, out_val, out_sym6);
  return static_cast<int>(cudaGetLastError());
}}"""
        )
        kernel_src = f"""{k_qual} __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_items, {detail_ns}::Lattice3D lat,
    const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ indices, const double* __restrict__ params,
    const double* __restrict__ coords, {extra_k_params}{grad_t}* __restrict__ out_grad,
    double* __restrict__ out_val, double* __restrict__ sym6) {{
{unused_block}  {detail_ns}::apply_dev_lattice_h12(lat, d_lattice_h12);
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  {scalar_t} val = 0.0{sfx};
  {scalar_t} s0 = 0.0{sfx}, s1 = 0.0{sfx}, s2 = 0.0{sfx}, s3 = 0.0{sfx}, s4 = 0.0{sfx}, s5 = 0.0{sfx};
  if (tid < n_items) {{
{body_core}
  }}
  if (out_val != nullptr) {detail_ns}::reduce_scalar_warp({cast_d("val")}, out_val);
  if (sym6 != nullptr) {{
    {detail_ns}::reduce_sym_tensor6_cta(
        {cast_d("s0")}, {cast_d("s1")}, {cast_d("s2")},
        {cast_d("s3")}, {cast_d("s4")}, {cast_d("s5")}, sym6);
  }}
}}

{wrapper}"""
    elif header_mode:
        # Emit BOTH a per-item step helper (for zero-atomic OpenMP thread-local loops)
        # and a host batch evaluator.
        kernel_src = f"""inline void step_{spec.name}_{precision}(
    int32_t tid, const {detail_ns}::Lattice3D& lat,
    const int32_t* __restrict__ indices, const double* __restrict__ params,
    const double* __restrict__ coords, {extra_k_params}{grad_t}* __restrict__ out_grad,
    double& val_acc, double* __restrict__ sym6) noexcept {{
{unused_block}  {scalar_t} val = 0.0{sfx};
  {scalar_t} s0 = 0.0{sfx}, s1 = 0.0{sfx}, s2 = 0.0{sfx}, s3 = 0.0{sfx}, s4 = 0.0{sfx}, s5 = 0.0{sfx};
{body_core}
  val_acc += static_cast<double>(val);
  if (sym6 != nullptr) {{
    sym6[0] += static_cast<double>(s0); sym6[1] += static_cast<double>(s1); sym6[2] += static_cast<double>(s2);
    sym6[3] += static_cast<double>(s3); sym6[4] += static_cast<double>(s4); sym6[5] += static_cast<double>(s5);
  }}
}}

inline int eval_{spec.name}_{precision}(
    int32_t n_items, const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* lattice_h12,
    const int32_t* indices, const double* params, const double* coords,
    {extra_w_params}{grad_t}* out_grad, double* out_val, double* out_sym6) noexcept {{
  if (n_items <= 0) return 0;
  const {detail_ns}::Lattice3D lat = {detail_ns}::make_lattice_host(
      h6, hinv6, periodic_mask, lattice_h12);
  double val_acc = 0.0;
  double s_acc[6] = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  double* sym_ptr = (out_sym6 != nullptr) ? s_acc : nullptr;
  for (int32_t tid = 0; tid < n_items; ++tid) {{
    step_{spec.name}_{precision}(
        tid, lat, indices, params, coords, {extra_call_args}out_grad, val_acc, sym_ptr);
  }}
  if (out_val != nullptr) *out_val += val_acc;
  if (out_sym6 != nullptr) {{
    for (int c = 0; c < 6; ++c) out_sym6[c] += s_acc[c];
  }}
  return 0;
}}"""
    else:
        kernel_src = f"""extern "C" int {c_sym}(
    int32_t n_items, const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* lattice_h12,
    const int32_t* indices, const double* params, const double* coords,
    {extra_w_params}{grad_t}* out_grad, double* out_val, double* out_sym6, void* stream_ptr) {{
  (void)stream_ptr;
{unused_block}  if (n_items <= 0) return 0;
  const {detail_ns}::Lattice3D lat = {detail_ns}::make_lattice_host(
      h6, hinv6, periodic_mask, lattice_h12);
  double val_acc = 0.0;
  double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0, t5 = 0.0;
  for (int32_t tid = 0; tid < n_items; ++tid) {{
    {scalar_t} val = 0.0{sfx};
    {scalar_t} s0 = 0.0{sfx}, s1 = 0.0{sfx}, s2 = 0.0{sfx}, s3 = 0.0{sfx}, s4 = 0.0{sfx}, s5 = 0.0{sfx};
    double* sym6 = out_sym6;
{body_core}
    val_acc += static_cast<double>(val);
    if (out_sym6 != nullptr) {{
      t0 += static_cast<double>(s0); t1 += static_cast<double>(s1); t2 += static_cast<double>(s2);
      t3 += static_cast<double>(s3); t4 += static_cast<double>(s4); t5 += static_cast<double>(s5);
    }}
  }}
  if (out_val != nullptr) *out_val += val_acc;
  if (out_sym6 != nullptr) {{
    out_sym6[0] += t0; out_sym6[1] += t1; out_sym6[2] += t2;
    out_sym6[3] += t3; out_sym6[4] += t4; out_sym6[5] += t5;
  }}
  return 0;
}}"""
    return scalar_src + "\n" + kernel_src + "\n", sincos_count


def _validate_specs(
    specs: typing.Sequence[IndexedStencilSpec],
    precisions: typing.Sequence[StencilPrecision],
) -> tuple[tuple[DifferentiatedStencilIR, ...], tuple[StencilPrecision, ...]]:
    if not specs:
        raise ValueError("specs must be non-empty")
    seen_names: set[str] = set()
    for s in specs:
        if s.name in seen_names:
            raise ValueError(f"Duplicate IndexedStencilSpec name: {s.name!r}")
        seen_names.add(s.name)
    prec_tuple = tuple(dict.fromkeys(precisions))
    if not prec_tuple:
        raise ValueError("precisions must be non-empty")
    return tuple(differentiate_stencil_ir(s) for s in specs), prec_tuple


def emit_indexed_stencil_source(
    specs: typing.Sequence[IndexedStencilSpec],
    *,
    target: StencilTarget = "cuda",
    precisions: typing.Sequence[StencilPrecision] = ("fp64", "fp32_accum_fp64"),
    symbol_prefix: str = "gc_stencil",
    block_threads: int = 128,
) -> tuple[str, tuple[DifferentiatedStencilIR, ...], int]:
    """Compile sparse stencil IRs into standalone CUDA or C++17 C-ABI source."""
    _validate_ident(symbol_prefix, "symbol_prefix")
    diff_irs, prec_tuple = _validate_specs(specs, precisions)
    prelude = (
        "// AUTO-GENERATED BY generative-compiler (tensor.indexed_kernel)\n"
        "// Domain-agnostic bare-pointer C-ABI sparse stencil kernels from TensorIR + AD.\n"
        + emit_spatial_prelude(target=target, detail_namespace="gc_spatial_detail")
    )
    parts = [prelude]
    total_sincos = 0
    for d_ir in diff_irs:
        for prec in prec_tuple:
            code, n_sc = _emit_stencil_kernel(
                d_ir,
                target=target,
                precision=prec,
                symbol_prefix=symbol_prefix,
                block_threads=block_threads,
            )
            parts.append(code)
            total_sincos += n_sc
    return "\n".join(parts), diff_irs, total_sincos


def emit_indexed_stencil_header(
    specs: typing.Sequence[IndexedStencilSpec],
    *,
    namespace: str = "gc_stencil",
    precisions: typing.Sequence[StencilPrecision] = ("fp64", "fp32_accum_fp64"),
    host_precisions: typing.Sequence[StencilPrecision] = ("fp64",),
    symbol_prefix: str = "gc_stencil",
    block_threads: int = 128,
) -> tuple[str, tuple[DifferentiatedStencilIR, ...], int]:
    """Emit a self-contained dual C++17 / CUDA header for sparse stencils.

    Under ``nvcc`` (``__CUDACC__``), exposes CUDA ``launch_<name>_<prec>``
    launchers for every precision in ``precisions``. Always exposes host
    ``step_<name>_<prec>`` (zero-atomic per-item evaluator for OpenMP TLS loops)
    and ``eval_<name>_<prec>`` (batch evaluator) for ``host_precisions``.
    """
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")
    diff_irs, prec_tuple = _validate_specs(specs, precisions)
    host_prec_tuple = tuple(dict.fromkeys(host_precisions))

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))

    cuda_blocks: list[str] = []
    cpu_blocks: list[str] = []
    total_sincos = 0
    for d_ir in diff_irs:
        for prec in prec_tuple:
            cu_code, n_sc = _emit_stencil_kernel(
                d_ir,
                target="cuda",
                precision=prec,
                symbol_prefix=f"{symbol_prefix}_cu",
                block_threads=block_threads,
                header_mode=True,
            )
            cuda_blocks.append(cu_code)
            total_sincos += n_sc
        for prec in host_prec_tuple:
            cpu_code, _ = _emit_stencil_kernel(
                d_ir,
                target="cpp",
                precision=prec,
                symbol_prefix=f"{symbol_prefix}_cpu",
                block_threads=block_threads,
                header_mode=True,
            )
            cpu_blocks.append(cpu_code)

    prelude = emit_spatial_prelude(
        target="dual",
        detail_namespace="gc_spatial_detail",
        include_headers=False,
    )
    header = (
        "// AUTO-GENERATED BY generative-compiler (tensor.indexed_kernel)\n"
        "// Domain-agnostic C++17 / CUDA sparse stencil kernels lowered from TensorIR + AD.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#ifdef __CUDACC__\n"
        "#include <cuda_runtime.h>\n"
        "#endif\n\n"
        f"{ns_open}\n\n"
        f"{prelude}\n"
        "using Lattice3D = gc_spatial_detail::Lattice3D;\n"
        "using gc_spatial_detail::make_lattice;\n"
        "using gc_spatial_detail::make_lattice_host;\n\n"
        "#ifdef __CUDACC__\n"
        + "\n".join(cuda_blocks)
        + "\n#endif\n\n"
        + "\n".join(cpu_blocks)
        + f"\n\n{ns_close}\n"
    )
    return header, diff_irs, total_sincos


def _select_compiler_launcher() -> list[str]:
    """Select verified compiler cache launcher (sccache preferred, ccache fallback)."""
    for tool in ("sccache", "ccache"):
        resolved = shutil.which(tool)
        if resolved is None:
            continue
        probe = subprocess.run(
            [resolved, "--version"], capture_output=True, text=True, check=False
        )
        if probe.returncode == 0:
            return [resolved]
    return []


def compile_indexed_stencil_bundle(
    specs: typing.Sequence[IndexedStencilSpec],
    out_dir: str | Path,
    *,
    target: StencilTarget = "cuda",
    precisions: typing.Sequence[StencilPrecision] = ("fp64", "fp32_accum_fp64"),
    symbol_prefix: str = "gc_stencil",
    cuda_archs: typing.Sequence[str] = ("89", "90-virtual"),
    nvcc: str = "nvcc",
    cxx: str = "g++",
    block_threads: int = 128,
) -> IndexedStencilArtifact:
    """AOT-compile sparse stencil specs into a standalone C-ABI shared library."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    prec_tuple = tuple(dict.fromkeys(precisions))
    src, diff_irs, n_sc = emit_indexed_stencil_source(
        specs,
        target=target,
        precisions=prec_tuple,
        symbol_prefix=symbol_prefix,
        block_threads=block_threads,
    )
    ext = ".cu" if target == "cuda" else ".cpp"
    src_path = target_dir / f"{symbol_prefix}{ext}"
    so_path = target_dir / f"{symbol_prefix}.so"
    src_path.write_text(src, encoding="utf-8")

    launcher = _select_compiler_launcher()
    if target == "cuda":
        nvcc_bin = shutil.which(nvcc) or nvcc
        gencode_flags: list[str] = []
        for raw_arch in cuda_archs:
            if raw_arch.endswith("-virtual"):
                num = raw_arch.removesuffix("-virtual").removeprefix("sm_")
                gencode_flags.extend(
                    ["-gencode", f"arch=compute_{num},code=compute_{num}"]
                )
            else:
                norm = normalize_cuda_compile_architecture(raw_arch)
                num = norm.removesuffix("-real").removesuffix("-virtual")
                gencode_flags.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
        cmd = [
            *launcher,
            nvcc_bin,
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            *gencode_flags,
            "-o",
            str(so_path),
            str(src_path),
        ]
    else:
        cxx_bin = shutil.which(cxx) or cxx
        cmd = [
            *launcher,
            cxx_bin,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-o",
            str(so_path),
            str(src_path),
            "-lm",
        ]

    env = os.environ.copy()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{target} compilation failed for {src_path} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return IndexedStencilArtifact(
        out_dir=target_dir,
        source_path=src_path,
        so_path=so_path,
        target=target,
        precisions=prec_tuple,
        symbol_prefix=symbol_prefix,
        differentiated=diff_irs,
        sincos_fused_count=n_sc,
    )


__all__ = [
    "DifferentiatedStencilIR",
    "IndexedStencilArtifact",
    "IndexedStencilSpec",
    "StencilGeometryKind",
    "StencilPrecision",
    "StencilTarget",
    "compile_indexed_stencil_bundle",
    "differentiate_stencil_ir",
    "emit_indexed_stencil_header",
    "emit_indexed_stencil_source",
]
