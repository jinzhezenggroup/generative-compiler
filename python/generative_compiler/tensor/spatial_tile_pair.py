"""Domain-agnostic spatial tiled & CSR radial pair kernel compiler (TensorIR + AD -> CUDA / C++17).

Lowers arbitrary TensorIR radial pair laws ``u(r, tab0..tab3, w_prod, uniforms...)``
via symbolic reverse-mode AD + scalar optimization + optional ``[4/4]`` minimax
rational surrogates into high-throughput bare-pointer CUDA and C++17 kernels:

1. **``Tile8x8PairSpec`` (1x1 symmetric 4-subwarp warp-shuffle tiles)**:
   8-point x 8-point symmetric ring-shift tiles with 64-bit pair-exclusion
   bitfields, 4-channel pair-parameter tables ``tab4[T*T]``, per-site scalar
   weight ``w``, compile-time ``ev_mode in {0 (grad), 1 (grad+stress), 2 (full)}``
   and ``split in {1, 2, 4}`` warp-split load balancing.
2. **``Tile8x8Block3x3Spec`` (3x3 symmetric rigid 3-site block tiles)**:
   4-group x 8-lane warp-cooperative tiles over rigid 3-site blocks
   (anchor site 0 + two secondary sites 1, 2) with anchor-distance culling,
   canonical 27-shift triclinic periodic image encoding, and sequential
   site0 -> site1 -> site2 lifetime scheduling to stay under 64 regs/thread.
3. **``Tile8x8Block1x3Spec`` (1x3 heterogeneous block tiles)**:
   4-group x 8-lane warp-cooperative tiles pairing 1-site blocks against rigid
   3-site blocks with anchor culling, canonical 27-shift PBC, and sequential
   site lifetime scheduling.
4. **``CsrPairSpec`` (sub-warp cooperative CSR neighbor-list pairs)**:
   FP64 and mixed-precision ``fp32_accum_fp64`` CUDA kernels (plus host C++17
   ``step_*`` / ``eval_*`` evaluators for zero-atomic OpenMP loops) with sorted
   exclusion binary search and periodic nearest-image filtering.
"""

from __future__ import annotations

import re
import typing
from dataclasses import dataclass, replace
from fractions import Fraction

from generative_compiler.tensor._cuda_spatial_prelude import (
    DeviceGuardTarget,
    emit_gpu_header_includes,
    emit_spatial_prelude,
    gpu_guard_macro,
)
from generative_compiler.tensor.ad_program import COTANGENT_PREFIX, transpose_program
from generative_compiler.tensor.ir import Node, constant, input_tensor
from generative_compiler.tensor.optimize import (
    optimize,
    prepare_for_backend,
    prune_ad_zero_branches,
)
from generative_compiler.tensor.program import Program, rebuild_program
from generative_compiler.tensor.rational_surrogate import emit_rat44_cpp_prelude
from generative_compiler.tensor.scalar_cpp import emit_scalar_cpp
from generative_compiler.tensor.types import TensorSpec

CsrPrecision = typing.Literal["fp64", "fp32_accum_fp64"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FULL_BUILTINS = frozenset({"r", "tab0", "tab1", "tab2", "tab3", "w_prod"})
_FAST_BUILTINS = frozenset(
    {"r", "inv_r", "r2", "tab0", "tab1", "tab2", "tab3", "w_prod", "rat_val"}
)


def _unique_precisions(
    precisions: typing.Sequence[CsrPrecision],
) -> tuple[CsrPrecision, ...]:
    """Deduplicate precisions while preserving order and Literal typing."""
    out: list[CsrPrecision] = []
    for prec in precisions:
        if prec not in out:
            out.append(prec)
    return tuple(out)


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
    return rebuild_program(program, replacements)


def _canonicalize_non_diff(out_map: dict[str, Node], provenance: typing.Any) -> Program:
    canon_inputs: dict[str, Node] = {}
    memo: dict[Node, Node] = {}

    def clone(nd: Node) -> Node:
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
        new_inputs = tuple(clone(a) for a in nd.inputs)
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

    return Program({k: clone(v) for k, v in out_map.items()}, provenance=provenance)


@dataclass(frozen=True)
class RadialLawSpec:
    """Pure TensorIR radial pair objective ``u(r, tab0..tab3, w_prod, uniforms...)``.

    Differentiated automatically via reverse-mode AD to produce ``(value, dval_dr)``
    with radial force scalar ``g_over_r = -dval_dr / r`` (so ``grad_i = -g_over_r * (r_j - r_i)``
    and ``grad_j = +g_over_r * (r_j - r_i)``).

    Optionally supplies ``fast_grad_program`` (exposing scalar output ``"g_over_r"``
    in terms of ``r, inv_r, r2, tab0..tab3, w_prod, rat_val, uniforms...``) for
    surrogate-accelerated gradient-only / stress-only execution (``ev_mode in {0, 1}``).
    """

    name: str
    energy_program: Program
    uniform_names: tuple[str, ...] = ()
    fast_grad_program: Program | None = None

    def __post_init__(self) -> None:
        _validate_ident(self.name, "radial law name")
        for u in self.uniform_names:
            _validate_ident(u, "uniform_name")
        if len(set(self.uniform_names)) != len(self.uniform_names):
            raise ValueError(f"Duplicate uniform_names in {self.name!r}")
        if _FAST_BUILTINS.intersection(self.uniform_names):
            raise ValueError(
                f"uniform_names collide with builtins: {sorted(_FAST_BUILTINS.intersection(self.uniform_names))}"
            )
        if "value" not in self.energy_program.outputs:
            raise ValueError("energy_program must expose scalar output 'value'")
        if self.energy_program.outputs["value"].spec.shape != ():
            raise ValueError("energy_program 'value' must be scalar ()")
        allowed_full = _FULL_BUILTINS | set(self.uniform_names)
        for nd in self.energy_program.live_nodes:
            if nd.op == "input":
                nm = str(nd.attrs["name"])
                if nm not in allowed_full:
                    raise ValueError(
                        f"energy_program input {nm!r} not in {sorted(allowed_full)}"
                    )
        if self.fast_grad_program is not None:
            if "g_over_r" not in self.fast_grad_program.outputs:
                raise ValueError(
                    "fast_grad_program must expose scalar output 'g_over_r'"
                )
            if self.fast_grad_program.outputs["g_over_r"].spec.shape != ():
                raise ValueError("fast_grad_program 'g_over_r' must be scalar ()")
            allowed_fast = _FAST_BUILTINS | set(self.uniform_names)
            for nd in self.fast_grad_program.live_nodes:
                if nd.op == "input":
                    nm = str(nd.attrs["name"])
                    if nm not in allowed_fast:
                        raise ValueError(
                            f"fast_grad_program input {nm!r} not in {sorted(allowed_fast)}"
                        )


@dataclass(frozen=True)
class DifferentiatedRadialLaw:
    """Optimized scalar TensorIR programs for full (value + AD grad) and fast-grad."""

    spec: RadialLawSpec
    full_program: Program
    full_inputs: tuple[str, ...]
    has_active_grad: bool
    fast_program: Program | None
    fast_inputs: tuple[str, ...]

    @property
    def uses_rat44(self) -> bool:
        return "rat_val" in self.fast_inputs

    @property
    def uses_tab4(self) -> bool:
        all_ins = set(self.full_inputs) | set(self.fast_inputs)
        return any(f"tab{k}" in all_ins for k in range(4))

    @property
    def uses_w_prod(self) -> bool:
        return ("w_prod" in self.full_inputs) or ("w_prod" in self.fast_inputs)


def differentiate_radial_law(spec: RadialLawSpec) -> DifferentiatedRadialLaw:
    """Differentiate ``spec.energy_program`` w.r.t. ``r`` and optimize both IRs."""
    in_map = {
        str(nd.attrs["name"]): nd
        for nd in spec.energy_program.live_nodes
        if nd.op == "input"
    }
    primal = spec.energy_program
    if "r" in in_map and not in_map["r"].spec.differentiable:
        primal = _rebuild_with_replacements(
            primal,
            {
                in_map["r"]: input_tensor(
                    "r", replace(in_map["r"].spec, differentiable=True)
                )
            },
        )
    scalar_f64 = TensorSpec((), dtype="float64", role="constant")
    out_map: dict[str, Node] = {"value": primal.outputs["value"]}
    if "r" in in_map:
        vjp = transpose_program(
            primal, ("value",), inputs=("r",), allow_comparison_where=True
        )
        one = constant(1, scalar_f64)
        seed_nm = f"{COTANGENT_PREFIX}value"
        repl = {
            nd: one
            for nd in vjp.program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == seed_nm
        }
        vjp_s = prune_ad_zero_branches(_rebuild_with_replacements(vjp.program, repl))
        out_map["dval_dr"] = vjp_s.outputs[f"{COTANGENT_PREFIX}r"]
    else:
        out_map["dval_dr"] = constant(0, scalar_f64)

    canon = _canonicalize_non_diff(out_map, primal.provenance)
    joint = prepare_for_backend(
        optimize(prune_ad_zero_branches(canon)),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    has_grad = not _is_zero_constant(joint.outputs["dval_dr"])
    outs_final = (
        {"value": joint.outputs["value"], "dval_dr": joint.outputs["dval_dr"]}
        if has_grad
        else {"value": joint.outputs["value"]}
    )
    full_prog = prepare_for_backend(
        Program(outs_final, provenance=primal.provenance),
        "scalar",
        allow_scalar_boolean=True,
        allow_scalar_where=True,
    )
    full_in_set = {
        str(nd.attrs["name"]) for nd in full_prog.live_nodes if nd.op == "input"
    }
    ordered_full_pool = (
        "r",
        "tab0",
        "tab1",
        "tab2",
        "tab3",
        "w_prod",
        *spec.uniform_names,
    )
    full_inputs = tuple(nm for nm in ordered_full_pool if nm in full_in_set)

    fast_prog: Program | None = None
    fast_inputs: tuple[str, ...] = ()
    if spec.fast_grad_program is not None:
        fc = _canonicalize_non_diff(
            {"g_over_r": spec.fast_grad_program.outputs["g_over_r"]},
            spec.fast_grad_program.provenance,
        )
        fast_prog = prepare_for_backend(
            optimize(fc),
            "scalar",
            allow_scalar_boolean=True,
            allow_scalar_where=True,
        )
        fast_in_set = {
            str(nd.attrs["name"]) for nd in fast_prog.live_nodes if nd.op == "input"
        }
        ordered_fast_pool = (
            "r",
            "inv_r",
            "r2",
            "tab0",
            "tab1",
            "tab2",
            "tab3",
            "w_prod",
            "rat_val",
            *spec.uniform_names,
        )
        fast_inputs = tuple(nm for nm in ordered_fast_pool if nm in fast_in_set)

    return DifferentiatedRadialLaw(
        spec=spec,
        full_program=full_prog,
        full_inputs=full_inputs,
        has_active_grad=has_grad,
        fast_program=fast_prog,
        fast_inputs=fast_inputs,
    )


@dataclass(frozen=True)
class Tile8x8PairSpec:
    """Symmetric 8x8 warp-shuffle ring-shift tile pair kernel spec (1-site blocks)."""

    name: str
    law: RadialLawSpec
    splits: tuple[int, ...] = (1, 2, 4, 8)
    ev_modes: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
        _validate_ident(self.name, "Tile8x8PairSpec name")
        for sp in self.splits:
            if sp not in (1, 2, 4, 8):
                raise ValueError(f"Unsupported split={sp}; expected 1, 2, 4, or 8")
        for ev in self.ev_modes:
            if ev not in (0, 1, 2):
                raise ValueError(f"Unsupported ev_mode={ev}; expected 0, 1, or 2")


@dataclass(frozen=True)
class Tile8x8Block3x3Spec:
    """Symmetric 8x8 warp-cooperative rigid 3-site block tile pair kernel spec."""

    name: str
    anchor_law: RadialLawSpec
    cross_law: RadialLawSpec
    splits: tuple[int, ...] = (1, 2, 4, 8)
    ev_modes: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
        _validate_ident(self.name, "Tile8x8Block3x3Spec name")
        if self.anchor_law.uniform_names != self.cross_law.uniform_names:
            raise ValueError(
                "anchor_law and cross_law must share identical uniform_names"
            )
        for sp in self.splits:
            if sp not in (1, 2, 4, 8):
                raise ValueError(f"Unsupported split={sp}; expected 1, 2, 4, or 8")
        for ev in self.ev_modes:
            if ev not in (0, 1, 2):
                raise ValueError(f"Unsupported ev_mode={ev}; expected 0, 1, or 2")


@dataclass(frozen=True)
class Tile8x8Block1x3Spec:
    """Heterogeneous 8x8 warp-cooperative 1-site vs 3-site block tile pair kernel spec."""

    name: str
    anchor_law: RadialLawSpec
    cross_law: RadialLawSpec
    splits: tuple[int, ...] = (1, 2, 4, 8)
    ev_modes: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
        _validate_ident(self.name, "Tile8x8Block1x3Spec name")
        if self.anchor_law.uniform_names != self.cross_law.uniform_names:
            raise ValueError(
                "anchor_law and cross_law must share identical uniform_names"
            )
        for sp in self.splits:
            if sp not in (1, 2, 4, 8):
                raise ValueError(f"Unsupported split={sp}; expected 1, 2, 4, or 8")
        for ev in self.ev_modes:
            if ev not in (0, 1, 2):
                raise ValueError(f"Unsupported ev_mode={ev}; expected 0, 1, or 2")


@dataclass(frozen=True)
class CsrPairSpec:
    """Sub-warp cooperative CSR neighbor-list pair kernel spec (CUDA + host C++17)."""

    name: str
    law: RadialLawSpec
    precisions: tuple[CsrPrecision, ...] = ("fp64", "fp32_accum_fp64")
    sub_warp: int = 8

    def __post_init__(self) -> None:
        _validate_ident(self.name, "CsrPairSpec name")
        if self.sub_warp not in (1, 4, 8, 16):
            raise ValueError(f"sub_warp must be 1, 4, 8, or 16, got {self.sub_warp}")
        if not self.precisions:
            raise ValueError("precisions must be non-empty")


SpatialPairSpec = (
    Tile8x8PairSpec | Tile8x8Block3x3Spec | Tile8x8Block1x3Spec | CsrPairSpec
)


def _emit_law_evaluators(
    dlaw: DifferentiatedRadialLaw,
    *,
    fn_prefix: str,
    target: typing.Literal["cuda", "cpp"],
    scalar_type: typing.Literal["float", "double"],
) -> tuple[str, str, str | None]:
    """Emit scalar IR functions for full (value+AD) and optional fast-grad evaluation."""
    full_fn = f"{fn_prefix}_full_{scalar_type}"
    full_outs = ("value", "dval_dr") if dlaw.has_active_grad else ("value",)
    src_full = emit_scalar_cpp(
        dlaw.full_program,
        function_name=full_fn,
        input_order=dlaw.full_inputs,
        output_order=full_outs,
        scalar_type=scalar_type,
        target=target,
        schedule="min_register",
        fused_accumulation=True,
        caller_owned_checks=True,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
        rational_power_lowering=True,
        fuse_sincos=(target == "cuda"),
        allow_where=True,
    )
    fast_fn: str | None = None
    src_fast = ""
    if dlaw.fast_program is not None:
        fast_fn = f"{fn_prefix}_fast_{scalar_type}"
        src_fast = emit_scalar_cpp(
            dlaw.fast_program,
            function_name=fast_fn,
            input_order=dlaw.fast_inputs,
            output_order=("g_over_r",),
            scalar_type=scalar_type,
            target=target,
            schedule="min_register",
            fused_accumulation=True,
            caller_owned_checks=True,
            direct_scaled_bilinear=True,
            reciprocal_cse=True,
            inline_constants=True,
            prune_dead_locals=True,
            rational_power_lowering=True,
            fuse_sincos=(target == "cuda"),
            allow_where=True,
        )
    return src_full + "\n" + src_fast, full_fn, fast_fn


def _law_call_args(
    inputs: tuple[str, ...],
    *,
    r_expr: str,
    inv_r_expr: str,
    r2_expr: str,
    tab_exprs: tuple[str, str, str, str],
    w_prod_expr: str,
    rat_expr: str,
    uniform_prefix: str = "u_",
) -> list[str]:
    mapping = {
        "r": r_expr,
        "inv_r": inv_r_expr,
        "r2": r2_expr,
        "tab0": tab_exprs[0],
        "tab1": tab_exprs[1],
        "tab2": tab_exprs[2],
        "tab3": tab_exprs[3],
        "w_prod": w_prod_expr,
        "rat_val": rat_expr,
    }
    return [mapping.get(nm, f"{uniform_prefix}{nm}") for nm in inputs]


def _emit_eval_pair_expr_fp32(
    dlaw: DifferentiatedRadialLaw,
    *,
    full_fn: str,
    fast_fn: str | None,
    r2_var: str,
    inv_r_var: str,
    tab_exprs: tuple[str, str, str, str],
    w_prod_var: str,
    rat_var: str,
    out_u_var: str,
    out_g_var: str,
    need_val_cond: str,
    indent: str = "      ",
) -> str:
    """Emit inline CUDA FP32 evaluation choosing fast surrogate vs full AD."""
    full_args = _law_call_args(
        dlaw.full_inputs,
        r_expr="r_loc",
        inv_r_expr=inv_r_var,
        r2_expr=r2_var,
        tab_exprs=tab_exprs,
        w_prod_expr=w_prod_var,
        rat_expr="rat_loc",
    )
    if dlaw.has_active_grad:
        full_call = (
            f"{indent}  const float r_loc = {r2_var} * {inv_r_var};\n"
            f"{indent}  float dval_dr_loc = 0.0f;\n"
            f"{indent}  {full_fn}({', '.join([*full_args, out_u_var, 'dval_dr_loc'])});\n"
            f"{indent}  {out_g_var} = -dval_dr_loc * {inv_r_var};\n"
        )
    else:
        full_call = (
            f"{indent}  const float r_loc = {r2_var} * {inv_r_var};\n"
            f"{indent}  {full_fn}({', '.join([*full_args, out_u_var])});\n"
            f"{indent}  {out_g_var} = 0.0f;\n"
        )

    if fast_fn is None:
        return full_call

    fast_setup: list[str] = []
    if "r" in dlaw.fast_inputs:
        fast_setup.append(f"{indent}  const float r_loc = {r2_var} * {inv_r_var};")
    if dlaw.uses_rat44:
        fast_setup.append(
            f"{indent}  const float rat_loc = gc_rat44_detail::eval_rat44_fp32({rat_var}, {r2_var});"
        )
    fast_args = _law_call_args(
        dlaw.fast_inputs,
        r_expr="r_loc",
        inv_r_expr=inv_r_var,
        r2_expr=r2_var,
        tab_exprs=tab_exprs,
        w_prod_expr=w_prod_var,
        rat_expr="rat_loc",
    )
    fast_call = (
        "\n".join(fast_setup) + ("\n" if fast_setup else "")
    ) + f"{indent}  {fast_fn}({', '.join([*fast_args, out_g_var])});\n"
    return (
        f"{indent}if constexpr (!kDoVal) {{\n"
        f"{fast_call}"
        f"{indent}}} else if (!{need_val_cond}) {{\n"
        f"{fast_call}"
        f"{indent}}} else {{\n"
        f"{full_call}"
        f"{indent}}}\n"
    )


def _emit_tile8x8_1x1(spec: Tile8x8PairSpec, *, prefix: str) -> str:
    dlaw = differentiate_radial_law(spec.law)
    eval_src, full_fn, fast_fn = _emit_law_evaluators(
        dlaw, fn_prefix=f"{prefix}_{spec.name}_law", target="cuda", scalar_type="float"
    )
    u_decls = "".join(f", float u_{nm}" for nm in spec.law.uniform_names)
    u_args = "".join(f", u_{nm}" for nm in spec.law.uniform_names)
    u_voids = " ".join(f"(void)u_{nm};" for nm in spec.law.uniform_names)

    pair_eval_code = _emit_eval_pair_expr_fp32(
        dlaw,
        full_fn=full_fn,
        fast_fn=fast_fn,
        r2_var="r2",
        inv_r_var="inv_r",
        tab_exprs=("tab.x", "tab.y", "tab.z", "tab.w"),
        w_prod_var="w_prod",
        rat_var="rat44",
        out_u_var="u_pair",
        out_g_var="g_over_r",
        need_val_cond="need_val",
        indent="      ",
    )

    k_sym = f"{prefix}_{spec.name}_kernel"
    dispatch_cases: list[str] = []
    for ev in spec.ev_modes:
        for sp in spec.splits:
            dispatch_cases.append(
                f"  if (ev_mode == {ev} && split == {sp}) {{\n"
                f"    const int32_t grid = (n_ci * {sp} + 3) / 4;\n"
                f"    {k_sym}<{ev}, {sp}><<<grid, 128, 0, stream>>>(\n"
                f"        n_ci, n_types, d_tab4, rat44, rcut, w_scale{u_args},\n"
                f"        d_row_ptr, d_col_idx, d_mask64, d_c2a, d_cx4, d_ctype,\n"
                f"        d_grad_f32, d_grad_f64, d_val, d_sym6, d_row_end);\n"
                f"    return gc_spatial_detail::gpu_get_last_error();\n"
                f"  }}"
            )

    return f"""{eval_src}
template <int kEvMode, int kSplit>
static __global__ __launch_bounds__(128) void {k_sym}(
    int32_t n_ci, int32_t n_types,
    const float4* __restrict__ d_tab4,
    gc_rat44_detail::Rat44Coeffs rat44,
    float rcut, float w_scale{u_decls},
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const uint64_t* __restrict__ d_mask64,
    const int32_t* __restrict__ d_c2a,
    const float4* __restrict__ d_cx4,
    const int32_t* __restrict__ d_ctype,
    float* __restrict__ d_grad_f32,
    double* __restrict__ d_grad_f64,
    double* __restrict__ d_val,
    double* __restrict__ d_sym6,
    const int32_t* __restrict__ d_row_end) {{
  (void)rat44; {u_voids}
  const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int32_t ci = warp_id / kSplit;
  const int32_t sp = warp_id % kSplit;
  const int lane = threadIdx.x & 31;
  const int ti = lane & 7;
  const int s = lane >> 3;
  const unsigned submask = 0xFFu << (s * 8);
  const int next_lane = (ti + 1) & 7;

  constexpr bool kDoVal = (kEvMode == 2);
  constexpr bool kDoSym = (kEvMode >= 1);
  float val_acc = 0.0f;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
  const bool need_val = kDoVal && (d_val != nullptr);
  const bool need_sym = kDoSym && (d_sym6 != nullptr);

  if (ci < n_ci) {{
    const float4 xi_w = __ldg(d_cx4 + ci * 8 + ti);
    const float xi = xi_w.x, yi = xi_w.y, zi = xi_w.z;
    const float wi_pref = w_scale * xi_w.w;
    const int32_t ti_raw = __ldg(d_ctype + ci * 8 + ti);
    const int32_t ti_base = (ti_raw >= 0) ? (ti_raw * n_types) : -1;
    const float rcut2 = rcut * rcut;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;

    const int32_t beg = __ldg(d_row_ptr + ci);
    const int32_t end = (d_row_end != nullptr) ? __ldg(d_row_end + ci) : __ldg(d_row_ptr + ci + 1);

    for (int32_t e = beg + sp * 4 + s; e < end; e += kSplit * 4) {{
      const int32_t cj = __ldg(d_col_idx + e);
      const uint64_t emask = __ldg(d_mask64 + e);
      const uint32_t my_excl = static_cast<uint32_t>((emask >> (ti * 8)) & 0xFFu);

      const float4 xj_w = __ldg(d_cx4 + cj * 8 + ti);
      const int32_t tj_lane = __ldg(d_ctype + cj * 8 + ti);
      const bool is_half_sym = (cj < n_ci) && (cj != ci);
      const float ev_wt = is_half_sym ? 1.0f : 0.5f;

      float xj = xj_w.x, yj = xj_w.y, zj = xj_w.z, wj = xj_w.w;
      int32_t tj = tj_lane;
      float gjx = 0.0f, gjy = 0.0f, gjz = 0.0f;

#pragma unroll
      for (int k = 0; k < 8; ++k) {{
        const int j_bit = (ti + k) & 7;
        if ((my_excl & (1u << j_bit)) == 0u) {{
          const float dx = xj - xi, dy = yj - yi, dz = zj - zi;
          const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
          if (r2 < rcut2 && r2 > 1e-12f) {{
            const float w_prod = wi_pref * wj;
            const bool has_tab = (ti_base >= 0) && (tj >= 0);
            if (w_prod != 0.0f || has_tab) {{
              float4 tab = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
              if (has_tab) tab = __ldg(d_tab4 + (ti_base + tj));
              if (w_prod != 0.0f || tab.x != 0.0f || tab.y != 0.0f) {{
                const float inv_r = rsqrtf(r2);
                float u_pair = 0.0f;
                float g_over_r = 0.0f;
{pair_eval_code}
                const float gix = -g_over_r * dx;
                const float giy = -g_over_r * dy;
                const float giz = -g_over_r * dz;
                gx += gix; gy += giy; gz += giz;
                gjx -= gix; gjy -= giy; gjz -= giz;
                if constexpr (kDoSym) {{
                  if constexpr (kDoVal) {{
                    if (need_val) val_acc = fmaf(ev_wt, u_pair, val_acc);
                  }}
                  if (need_sym) {{
                    const float gw = ev_wt * g_over_r;
                    const float gwx = gw * dx, gwy = gw * dy, gwz = gw * dz;
                    s0 = fmaf(gwx, dx, s0); s1 = fmaf(gwy, dy, s1); s2 = fmaf(gwz, dz, s2);
                    s3 = fmaf(gwx, dy, s3); s4 = fmaf(gwx, dz, s4); s5 = fmaf(gwy, dz, s5);
                  }}
                }}
              }}
            }}
          }}
        }}
        gjx = gc_spatial_detail::shfl_sync_width(submask, gjx, next_lane, 8);
        gjy = gc_spatial_detail::shfl_sync_width(submask, gjy, next_lane, 8);
        gjz = gc_spatial_detail::shfl_sync_width(submask, gjz, next_lane, 8);
        if (k < 7) {{
          xj = gc_spatial_detail::shfl_sync_width(submask, xj, next_lane, 8);
          yj = gc_spatial_detail::shfl_sync_width(submask, yj, next_lane, 8);
          zj = gc_spatial_detail::shfl_sync_width(submask, zj, next_lane, 8);
          wj = gc_spatial_detail::shfl_sync_width(submask, wj, next_lane, 8);
          tj = gc_spatial_detail::shfl_sync_width(submask, tj, next_lane, 8);
        }}
      }}
      if (is_half_sym) {{
        const int32_t atom_j = __ldg(d_c2a + cj * 8 + ti);
        if (atom_j >= 0 && (gjx != 0.0f || gjy != 0.0f || gjz != 0.0f)) {{
          atomicAdd(d_grad_f32 + 3 * atom_j + 0, gjx);
          atomicAdd(d_grad_f32 + 3 * atom_j + 1, gjy);
          atomicAdd(d_grad_f32 + 3 * atom_j + 2, gjz);
        }}
      }}
    }}

    gx += gc_spatial_detail::shfl_xor_sync_width(0xffffffffu, gx, 16, 32);
    gx += gc_spatial_detail::shfl_xor_sync_width(0xffffffffu, gx, 8, 32);
    gy += gc_spatial_detail::shfl_xor_sync_width(0xffffffffu, gy, 16, 32);
    gy += gc_spatial_detail::shfl_xor_sync_width(0xffffffffu, gy, 8, 32);
    gz += gc_spatial_detail::shfl_xor_sync_width(0xffffffffu, gz, 16, 32);
    gz += gc_spatial_detail::shfl_xor_sync_width(0xffffffffu, gz, 8, 32);

    if (s == 0) {{
      const int32_t atom_i = __ldg(d_c2a + ci * 8 + ti);
      if (atom_i >= 0) {{
        if constexpr (kSplit == 1) {{
          d_grad_f64[3 * atom_i + 0] += static_cast<double>(gx);
          d_grad_f64[3 * atom_i + 1] += static_cast<double>(gy);
          d_grad_f64[3 * atom_i + 2] += static_cast<double>(gz);
        }} else if (gx != 0.0f || gy != 0.0f || gz != 0.0f) {{
          atomicAdd(d_grad_f32 + 3 * atom_i + 0, gx);
          atomicAdd(d_grad_f32 + 3 * atom_i + 1, gy);
          atomicAdd(d_grad_f32 + 3 * atom_i + 2, gz);
        }}
      }}
    }}
  }}

  if constexpr (kDoSym) {{
    if constexpr (kDoVal) {{
      if (need_val) gc_spatial_detail::reduce_scalar_warp(static_cast<double>(val_acc), d_val);
    }}
    if (need_sym) {{
      gc_spatial_detail::reduce_sym_tensor6_cta(
          static_cast<double>(s0), static_cast<double>(s1), static_cast<double>(s2),
          static_cast<double>(s3), static_cast<double>(s4), static_cast<double>(s5), d_sym6);
    }}
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_{spec.name}(
    int32_t n_ci, int32_t n_types,
    const float4* d_tab4, gc_rat44_detail::Rat44Coeffs rat44,
    float rcut, float w_scale{u_decls},
    const int32_t* d_row_ptr, const int32_t* d_col_idx, const uint64_t* d_mask64,
    const int32_t* d_c2a, const float4* d_cx4, const int32_t* d_ctype,
    float* d_grad_f32, double* d_grad_f64, double* d_val, double* d_sym6,
    const int32_t* d_row_end, int32_t ev_mode, int32_t split,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_ci <= 0) return gc_spatial_detail::kGpuSuccess;
{chr(10).join(dispatch_cases)}
  return gc_spatial_detail::kGpuInvalidValue;
}}
"""


def _emit_tile8x8_3x3(spec: Tile8x8Block3x3Spec, *, prefix: str) -> str:
    d_anchor = differentiate_radial_law(spec.anchor_law)
    d_cross = differentiate_radial_law(spec.cross_law)
    anc_src, anc_full, anc_fast = _emit_law_evaluators(
        d_anchor,
        fn_prefix=f"{prefix}_{spec.name}_anc",
        target="cuda",
        scalar_type="float",
    )
    crs_src, crs_full, crs_fast = _emit_law_evaluators(
        d_cross,
        fn_prefix=f"{prefix}_{spec.name}_crs",
        target="cuda",
        scalar_type="float",
    )
    u_decls = "".join(f", float u_{nm}" for nm in spec.anchor_law.uniform_names)
    u_args = "".join(f", u_{nm}" for nm in spec.anchor_law.uniform_names)
    u_voids = " ".join(f"(void)u_{nm};" for nm in spec.anchor_law.uniform_names)

    anc_eval = _emit_eval_pair_expr_fp32(
        d_anchor,
        full_fn=anc_full,
        fast_fn=anc_fast,
        r2_var="r2_00",
        inv_r_var="inv_r",
        tab_exprs=("tab_00.x", "tab_00.y", "tab_00.z", "tab_00.w"),
        w_prod_var="w_00",
        rat_var="rat44",
        out_u_var="u_pair",
        out_g_var="g_over_r",
        need_val_cond="need_val",
        indent="            ",
    )
    crs_eval = _emit_eval_pair_expr_fp32(
        d_cross,
        full_fn=crs_full,
        fast_fn=crs_fast,
        r2_var="r2",
        inv_r_var="inv_r",
        tab_exprs=("0.0f", "0.0f", "0.0f", "0.0f"),
        w_prod_var="wp",
        rat_var="rat44",
        out_u_var="u_pair",
        out_g_var="g_over_r",
        need_val_cond="need_val",
        indent="      ",
    )

    k_sym = f"{prefix}_{spec.name}_kernel"
    dispatch_cases: list[str] = []
    for ev in spec.ev_modes:
        for sp in spec.splits:
            dispatch_cases.append(
                f"  if (ev_mode == {ev} && split == {sp}) {{\n"
                f"    const int32_t grid = (n_bi * {sp} + 3) / 4;\n"
                f"    {k_sym}<{ev}, {sp}><<<grid, 128, 0, stream>>>(\n"
                f"        n_bi, tab_00, w_00, w_01, w_11, rat44, rcut, r2_cull{u_args},\n"
                f"        d_row_ptr, d_col_idx, d_bc2b, d_block_atoms,\n"
                f"        d_bx0, d_bx1, d_bx2, d_grad_f32, d_val, d_sym6,\n"
                f"        canon_pbc, h6_lat, d_lattice_h12, d_row_end);\n"
                f"    return gc_spatial_detail::gpu_get_last_error();\n"
                f"  }}"
            )

    return f"""{anc_src}
{crs_src}
template <int kEvMode, int kSplit>
static __global__ __launch_bounds__(128) void {k_sym}(
    int32_t n_bi,
    float4 tab_00, float w_00, float w_01, float w_11,
    gc_rat44_detail::Rat44Coeffs rat44,
    float rcut, float r2_cull{u_decls},
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const int32_t* __restrict__ d_bc2b,
    const int32_t* __restrict__ d_block_atoms,
    const float4* __restrict__ d_bx0,
    const float4* __restrict__ d_bx1,
    const float4* __restrict__ d_bx2,
    float* __restrict__ d_grad_f32,
    double* __restrict__ d_val,
    double* __restrict__ d_sym6,
    bool canon_pbc,
    gc_spatial_detail::Lattice3D h6_lat,
    const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ d_row_end) {{
  (void)rat44; {u_voids}
  __shared__ float s_h6[6];
  if (canon_pbc) {{
    if (threadIdx.x == 0) {{
      if (d_lattice_h12 != nullptr) {{
        s_h6[0] = static_cast<float>(d_lattice_h12[0]);
        s_h6[1] = static_cast<float>(d_lattice_h12[1]);
        s_h6[2] = static_cast<float>(d_lattice_h12[2]);
        s_h6[3] = static_cast<float>(d_lattice_h12[3]);
        s_h6[4] = static_cast<float>(d_lattice_h12[4]);
        s_h6[5] = static_cast<float>(d_lattice_h12[5]);
      }} else {{
        s_h6[0] = static_cast<float>(h6_lat.lx);
        s_h6[1] = static_cast<float>(h6_lat.ly);
        s_h6[2] = static_cast<float>(h6_lat.lz);
        s_h6[3] = static_cast<float>(h6_lat.xy);
        s_h6[4] = static_cast<float>(h6_lat.xz);
        s_h6[5] = static_cast<float>(h6_lat.yz);
      }}
    }}
    __syncthreads();
  }}

  const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int32_t bi = warp_id / kSplit;
  const int32_t sp = warp_id % kSplit;
  const int lane = threadIdx.x & 31;
  const int ti = lane & 7;
  const int g = lane >> 3;
  const unsigned submask = 0xFFu << (g * 8);

  constexpr bool kDoVal = (kEvMode == 2);
  constexpr bool kDoSym = (kEvMode >= 1);
  float val_acc = 0.0f;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
  const bool need_val = kDoVal && (d_val != nullptr);
  const bool need_sym = kDoSym && (d_sym6 != nullptr);

  if (bi < n_bi) {{
    const int32_t b_i = __ldg(d_bc2b + bi * 8 + ti);
    const float4 p0i = __ldg(d_bx0 + bi * 8 + ti);
    const float4 p1i = __ldg(d_bx1 + bi * 8 + ti);
    const float4 p2i = __ldg(d_bx2 + bi * 8 + ti);

    float g0ix = 0.0f, g0iy = 0.0f, g0iz = 0.0f;
    float g1ix = 0.0f, g1iy = 0.0f, g1iz = 0.0f;
    float g2ix = 0.0f, g2iy = 0.0f, g2iz = 0.0f;

    const float rcut2 = rcut * rcut;
    const bool has_tab_00 = (tab_00.x != 0.0f || tab_00.y != 0.0f);
    const int32_t beg = __ldg(d_row_ptr + bi);
    const int32_t end = (d_row_end != nullptr) ? __ldg(d_row_end + bi) : __ldg(d_row_ptr + bi + 1);

    auto add_cross = [&](float dx, float dy, float dz, float wp, float ev_wt,
                         float& gix, float& giy, float& giz,
                         float& gjx, float& gjy, float& gjz) {{
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 >= rcut2 || r2 <= 1e-12f) return;
      const float inv_r = rsqrtf(r2);
      float u_pair = 0.0f;
      float g_over_r = 0.0f;
{crs_eval}
      const float fx = -g_over_r * dx, fy = -g_over_r * dy, fz = -g_over_r * dz;
      gix += fx; giy += fy; giz += fz;
      gjx -= fx; gjy -= fy; gjz -= fz;
      if constexpr (kDoSym) {{
        if constexpr (kDoVal) {{
          if (need_val) val_acc = fmaf(ev_wt, u_pair, val_acc);
        }}
        if (need_sym) {{
          const float gw = ev_wt * g_over_r;
          const float gwx = gw * dx, gwy = gw * dy, gwz = gw * dz;
          s0 = fmaf(gwx, dx, s0); s1 = fmaf(gwy, dy, s1); s2 = fmaf(gwz, dz, s2);
          s3 = fmaf(gwx, dy, s3); s4 = fmaf(gwx, dz, s4); s5 = fmaf(gwy, dz, s5);
        }}
      }}
    }};

    for (int32_t e = beg + sp; e < end; e += kSplit) {{
      int32_t bj;
      bool is_half_sym;
      float shx = 0.0f, shy = 0.0f, shz = 0.0f;
      if (canon_pbc) {{
        const uint32_t packed = static_cast<uint32_t>(__ldg(d_col_idx + e));
        bj = static_cast<int32_t>(packed & 0x07FFFFFFu);
        const int32_t sc = static_cast<int32_t>(packed >> 27);
        is_half_sym = (sc != 13) || (bj != bi);
        if (sc != 13) {{
          const float sx = static_cast<float>(sc / 9 - 1);
          const float sy = static_cast<float>((sc / 3) % 3 - 1);
          const float sz = static_cast<float>(sc % 3 - 1);
          shx = fmaf(sx, s_h6[0], fmaf(sy, s_h6[3], sz * s_h6[4]));
          shy = fmaf(sy, s_h6[1], sz * s_h6[5]);
          shz = sz * s_h6[2];
        }}
      }} else {{
        bj = __ldg(d_col_idx + e);
        is_half_sym = (bj < n_bi) && (bj != bi);
      }}
      const float ev_wt = is_half_sym ? 1.0f : 0.5f;

#pragma unroll
      for (int sw = 0; sw < 2; ++sw) {{
        const int j_loc = g + sw * 4;
        const int32_t b_j = __ldg(d_bc2b + bj * 8 + j_loc);
        const float4 p0j = __ldg(d_bx0 + bj * 8 + j_loc);
        const float p0jx = p0j.x + shx, p0jy = p0j.y + shy, p0jz = p0j.z + shz;
        const float dx00 = p0jx - p0i.x, dy00 = p0jy - p0i.y, dz00 = p0jz - p0i.z;
        const float r2_00 = fmaf(dx00, dx00, fmaf(dy00, dy00, dz00 * dz00));
        const bool act = (b_i >= 0 && b_j >= 0 && r2_00 < r2_cull && r2_00 > 1e-12f);
        const unsigned gm = gc_spatial_detail::subwarp8_ballot(submask, lane, act);
        if (gm == 0u) continue;

        {{
          float g0jx = 0.0f, g0jy = 0.0f, g0jz = 0.0f;
          if (act) {{
            if (r2_00 < rcut2 && (has_tab_00 || w_00 != 0.0f)) {{
              const float inv_r = rsqrtf(r2_00);
              float u_pair = 0.0f;
              float g_over_r = 0.0f;
{anc_eval}
              const float fx = -g_over_r * dx00, fy = -g_over_r * dy00, fz = -g_over_r * dz00;
              g0ix += fx; g0iy += fy; g0iz += fz;
              g0jx -= fx; g0jy -= fy; g0jz -= fz;
              if constexpr (kDoSym) {{
                if constexpr (kDoVal) {{
                  if (need_val) val_acc = fmaf(ev_wt, u_pair, val_acc);
                }}
                if (need_sym) {{
                  const float gw = ev_wt * g_over_r;
                  const float gwx = gw * dx00, gwy = gw * dy00, gwz = gw * dz00;
                  s0 = fmaf(gwx, dx00, s0); s1 = fmaf(gwy, dy00, s1); s2 = fmaf(gwz, dz00, s2);
                  s3 = fmaf(gwx, dy00, s3); s4 = fmaf(gwx, dz00, s4); s5 = fmaf(gwy, dz00, s5);
                }}
              }}
            }}
            if (w_01 != 0.0f) {{
              add_cross(p0jx - p1i.x, p0jy - p1i.y, p0jz - p1i.z, w_01, ev_wt, g1ix, g1iy, g1iz, g0jx, g0jy, g0jz);
              add_cross(p0jx - p2i.x, p0jy - p2i.y, p0jz - p2i.z, w_01, ev_wt, g2ix, g2iy, g2iz, g0jx, g0jy, g0jz);
            }}
          }}
          if (is_half_sym) {{
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {{
              g0jx += gc_spatial_detail::shfl_down_sync_width(submask, g0jx, off, 8);
              g0jy += gc_spatial_detail::shfl_down_sync_width(submask, g0jy, off, 8);
              g0jz += gc_spatial_detail::shfl_down_sync_width(submask, g0jz, off, 8);
            }}
            if (ti == 0 && b_j >= 0 && (g0jx != 0.0f || g0jy != 0.0f || g0jz != 0.0f)) {{
              const int32_t j0 = __ldg(d_block_atoms + 3 * b_j + 0);
              atomicAdd(d_grad_f32 + 3 * j0 + 0, g0jx);
              atomicAdd(d_grad_f32 + 3 * j0 + 1, g0jy);
              atomicAdd(d_grad_f32 + 3 * j0 + 2, g0jz);
            }}
          }}
        }}

        if (w_01 != 0.0f || w_11 != 0.0f) {{
          {{
            const float4 p1j = __ldg(d_bx1 + bj * 8 + j_loc);
            const float p1jx = p1j.x + shx, p1jy = p1j.y + shy, p1jz = p1j.z + shz;
            float g1jx = 0.0f, g1jy = 0.0f, g1jz = 0.0f;
            if (act) {{
              if (w_01 != 0.0f) {{
                add_cross(p1jx - p0i.x, p1jy - p0i.y, p1jz - p0i.z, w_01, ev_wt, g0ix, g0iy, g0iz, g1jx, g1jy, g1jz);
              }}
              if (w_11 != 0.0f) {{
                add_cross(p1jx - p1i.x, p1jy - p1i.y, p1jz - p1i.z, w_11, ev_wt, g1ix, g1iy, g1iz, g1jx, g1jy, g1jz);
                add_cross(p1jx - p2i.x, p1jy - p2i.y, p1jz - p2i.z, w_11, ev_wt, g2ix, g2iy, g2iz, g1jx, g1jy, g1jz);
              }}
            }}
            if (is_half_sym) {{
#pragma unroll
              for (int off = 4; off >= 1; off >>= 1) {{
                g1jx += gc_spatial_detail::shfl_down_sync_width(submask, g1jx, off, 8);
                g1jy += gc_spatial_detail::shfl_down_sync_width(submask, g1jy, off, 8);
                g1jz += gc_spatial_detail::shfl_down_sync_width(submask, g1jz, off, 8);
              }}
              if (ti == 0 && b_j >= 0 && (g1jx != 0.0f || g1jy != 0.0f || g1jz != 0.0f)) {{
                const int32_t j1 = __ldg(d_block_atoms + 3 * b_j + 1);
                atomicAdd(d_grad_f32 + 3 * j1 + 0, g1jx);
                atomicAdd(d_grad_f32 + 3 * j1 + 1, g1jy);
                atomicAdd(d_grad_f32 + 3 * j1 + 2, g1jz);
              }}
            }}
          }}
          {{
            const float4 p2j = __ldg(d_bx2 + bj * 8 + j_loc);
            const float p2jx = p2j.x + shx, p2jy = p2j.y + shy, p2jz = p2j.z + shz;
            float g2jx = 0.0f, g2jy = 0.0f, g2jz = 0.0f;
            if (act) {{
              if (w_01 != 0.0f) {{
                add_cross(p2jx - p0i.x, p2jy - p0i.y, p2jz - p0i.z, w_01, ev_wt, g0ix, g0iy, g0iz, g2jx, g2jy, g2jz);
              }}
              if (w_11 != 0.0f) {{
                add_cross(p2jx - p1i.x, p2jy - p1i.y, p2jz - p1i.z, w_11, ev_wt, g1ix, g1iy, g1iz, g2jx, g2jy, g2jz);
                add_cross(p2jx - p2i.x, p2jy - p2i.y, p2jz - p2i.z, w_11, ev_wt, g2ix, g2iy, g2iz, g2jx, g2jy, g2jz);
              }}
            }}
            if (is_half_sym) {{
#pragma unroll
              for (int off = 4; off >= 1; off >>= 1) {{
                g2jx += gc_spatial_detail::shfl_down_sync_width(submask, g2jx, off, 8);
                g2jy += gc_spatial_detail::shfl_down_sync_width(submask, g2jy, off, 8);
                g2jz += gc_spatial_detail::shfl_down_sync_width(submask, g2jz, off, 8);
              }}
              if (ti == 0 && b_j >= 0 && (g2jx != 0.0f || g2jy != 0.0f || g2jz != 0.0f)) {{
                const int32_t j2 = __ldg(d_block_atoms + 3 * b_j + 2);
                atomicAdd(d_grad_f32 + 3 * j2 + 0, g2jx);
                atomicAdd(d_grad_f32 + 3 * j2 + 1, g2jy);
                atomicAdd(d_grad_f32 + 3 * j2 + 2, g2jz);
              }}
            }}
          }}
        }}
      }}
    }}

    g0ix += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g0ix, 16, 32); g0ix += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g0ix, 8, 32);
    g0iy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g0iy, 16, 32); g0iy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g0iy, 8, 32);
    g0iz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g0iz, 16, 32); g0iz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g0iz, 8, 32);
    g1ix += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g1ix, 16, 32); g1ix += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g1ix, 8, 32);
    g1iy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g1iy, 16, 32); g1iy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g1iy, 8, 32);
    g1iz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g1iz, 16, 32); g1iz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g1iz, 8, 32);
    g2ix += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g2ix, 16, 32); g2ix += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g2ix, 8, 32);
    g2iy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g2iy, 16, 32); g2iy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g2iy, 8, 32);
    g2iz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g2iz, 16, 32); g2iz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, g2iz, 8, 32);

    if (g == 0 && b_i >= 0) {{
      const int32_t i0 = __ldg(d_block_atoms + 3 * b_i + 0);
      const int32_t i1 = __ldg(d_block_atoms + 3 * b_i + 1);
      const int32_t i2 = __ldg(d_block_atoms + 3 * b_i + 2);
      if (g0ix != 0.0f || g0iy != 0.0f || g0iz != 0.0f) {{
        atomicAdd(d_grad_f32 + 3 * i0 + 0, g0ix);
        atomicAdd(d_grad_f32 + 3 * i0 + 1, g0iy);
        atomicAdd(d_grad_f32 + 3 * i0 + 2, g0iz);
      }}
      if (g1ix != 0.0f || g1iy != 0.0f || g1iz != 0.0f) {{
        atomicAdd(d_grad_f32 + 3 * i1 + 0, g1ix);
        atomicAdd(d_grad_f32 + 3 * i1 + 1, g1iy);
        atomicAdd(d_grad_f32 + 3 * i1 + 2, g1iz);
      }}
      if (g2ix != 0.0f || g2iy != 0.0f || g2iz != 0.0f) {{
        atomicAdd(d_grad_f32 + 3 * i2 + 0, g2ix);
        atomicAdd(d_grad_f32 + 3 * i2 + 1, g2iy);
        atomicAdd(d_grad_f32 + 3 * i2 + 2, g2iz);
      }}
    }}
  }}

  if constexpr (kDoSym) {{
    if constexpr (kDoVal) {{
      if (need_val) gc_spatial_detail::reduce_scalar_warp(static_cast<double>(val_acc), d_val);
    }}
    if (need_sym) {{
      gc_spatial_detail::reduce_sym_tensor6_cta(
          static_cast<double>(s0), static_cast<double>(s1), static_cast<double>(s2),
          static_cast<double>(s3), static_cast<double>(s4), static_cast<double>(s5), d_sym6);
    }}
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_{spec.name}(
    int32_t n_bi, float4 tab_00, float w_00, float w_01, float w_11,
    gc_rat44_detail::Rat44Coeffs rat44, float rcut, float r2_cull{u_decls},
    const int32_t* d_row_ptr, const int32_t* d_col_idx,
    const int32_t* d_bc2b, const int32_t* d_block_atoms,
    const float4* d_bx0, const float4* d_bx1, const float4* d_bx2,
    float* d_grad_f32, double* d_val, double* d_sym6,
    bool canon_pbc, const double* h6, const double* hinv6,
    const double* d_lattice_h12, const int32_t* d_row_end,
    int32_t ev_mode, int32_t split, gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_bi <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto h6_lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, d_lattice_h12 != nullptr);
{chr(10).join(dispatch_cases)}
  return gc_spatial_detail::kGpuInvalidValue;
}}
"""


def _emit_tile8x8_1x3(spec: Tile8x8Block1x3Spec, *, prefix: str) -> str:
    d_anchor = differentiate_radial_law(spec.anchor_law)
    d_cross = differentiate_radial_law(spec.cross_law)
    anc_src, anc_full, anc_fast = _emit_law_evaluators(
        d_anchor,
        fn_prefix=f"{prefix}_{spec.name}_anc",
        target="cuda",
        scalar_type="float",
    )
    crs_src, crs_full, crs_fast = _emit_law_evaluators(
        d_cross,
        fn_prefix=f"{prefix}_{spec.name}_crs",
        target="cuda",
        scalar_type="float",
    )
    u_decls = "".join(f", float u_{nm}" for nm in spec.anchor_law.uniform_names)
    u_args = "".join(f", u_{nm}" for nm in spec.anchor_law.uniform_names)
    u_voids = " ".join(f"(void)u_{nm};" for nm in spec.anchor_law.uniform_names)

    anc_eval = _emit_eval_pair_expr_fp32(
        d_anchor,
        full_fn=anc_full,
        fast_fn=anc_fast,
        r2_var="r2_s0",
        inv_r_var="inv_r",
        tab_exprs=("tab_s0.x", "tab_s0.y", "tab_s0.z", "tab_s0.w"),
        w_prod_var="w_s0",
        rat_var="rat44",
        out_u_var="u_pair",
        out_g_var="g_over_r",
        need_val_cond="need_val",
        indent="            ",
    )
    crs_eval = _emit_eval_pair_expr_fp32(
        d_cross,
        full_fn=crs_full,
        fast_fn=crs_fast,
        r2_var="r2",
        inv_r_var="inv_r",
        tab_exprs=("0.0f", "0.0f", "0.0f", "0.0f"),
        w_prod_var="w_s1",
        rat_var="rat44",
        out_u_var="u_pair",
        out_g_var="g_over_r",
        need_val_cond="need_val",
        indent="      ",
    )

    k_sym = f"{prefix}_{spec.name}_kernel"
    dispatch_cases: list[str] = []
    for ev in spec.ev_modes:
        for sp in spec.splits:
            dispatch_cases.append(
                f"  if (ev_mode == {ev} && split == {sp}) {{\n"
                f"    const int32_t grid = (n_si * {sp} + 3) / 4;\n"
                f"    {k_sym}<{ev}, {sp}><<<grid, 128, 0, stream>>>(\n"
                f"        n_si, n_types, anchor_type, w_b0, w_b1, w_scale, d_tab4,\n"
                f"        rat44, rcut, r2_cull{u_args},\n"
                f"        d_row_ptr, d_col_idx, d_sc2a, d_scx4, d_sctype,\n"
                f"        d_bc2b, d_block_atoms, d_bx0, d_bx1, d_bx2,\n"
                f"        d_grad_f32, d_val, d_sym6,\n"
                f"        canon_pbc, h6_lat, d_lattice_h12, d_row_end);\n"
                f"    return gc_spatial_detail::gpu_get_last_error();\n"
                f"  }}"
            )

    return f"""{anc_src}
{crs_src}
template <int kEvMode, int kSplit>
static __global__ __launch_bounds__(128) void {k_sym}(
    int32_t n_si, int32_t n_types, int32_t anchor_type,
    float w_b0, float w_b1, float w_scale,
    const float4* __restrict__ d_tab4,
    gc_rat44_detail::Rat44Coeffs rat44,
    float rcut, float r2_cull{u_decls},
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const int32_t* __restrict__ d_sc2a,
    const float4* __restrict__ d_scx4,
    const int32_t* __restrict__ d_sctype,
    const int32_t* __restrict__ d_bc2b,
    const int32_t* __restrict__ d_block_atoms,
    const float4* __restrict__ d_bx0,
    const float4* __restrict__ d_bx1,
    const float4* __restrict__ d_bx2,
    float* __restrict__ d_grad_f32,
    double* __restrict__ d_val,
    double* __restrict__ d_sym6,
    bool canon_pbc,
    gc_spatial_detail::Lattice3D h6_lat,
    const double* __restrict__ d_lattice_h12,
    const int32_t* __restrict__ d_row_end) {{
  (void)rat44; {u_voids}
  __shared__ float s_h6[6];
  if (canon_pbc) {{
    if (threadIdx.x == 0) {{
      if (d_lattice_h12 != nullptr) {{
        s_h6[0] = static_cast<float>(d_lattice_h12[0]);
        s_h6[1] = static_cast<float>(d_lattice_h12[1]);
        s_h6[2] = static_cast<float>(d_lattice_h12[2]);
        s_h6[3] = static_cast<float>(d_lattice_h12[3]);
        s_h6[4] = static_cast<float>(d_lattice_h12[4]);
        s_h6[5] = static_cast<float>(d_lattice_h12[5]);
      }} else {{
        s_h6[0] = static_cast<float>(h6_lat.lx);
        s_h6[1] = static_cast<float>(h6_lat.ly);
        s_h6[2] = static_cast<float>(h6_lat.lz);
        s_h6[3] = static_cast<float>(h6_lat.xy);
        s_h6[4] = static_cast<float>(h6_lat.xz);
        s_h6[5] = static_cast<float>(h6_lat.yz);
      }}
    }}
    __syncthreads();
  }}

  const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int32_t si = warp_id / kSplit;
  const int32_t sp = warp_id % kSplit;
  const int lane = threadIdx.x & 31;
  const int ti = lane & 7;
  const int g = lane >> 3;
  const unsigned submask = 0xFFu << (g * 8);

  constexpr bool kDoVal = (kEvMode == 2);
  constexpr bool kDoSym = (kEvMode >= 1);
  float val_acc = 0.0f;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
  const bool need_val = kDoVal && (d_val != nullptr);
  const bool need_sym = kDoSym && (d_sym6 != nullptr);

  if (si < n_si) {{
    const int32_t ai = __ldg(d_sc2a + si * 8 + ti);
    const float4 xi_w = __ldg(d_scx4 + si * 8 + ti);
    const float xi = xi_w.x, yi = xi_w.y, zi = xi_w.z;
    const float wi_pref = w_scale * xi_w.w;
    const float w_s0 = wi_pref * w_b0;
    const float w_s1 = wi_pref * w_b1;
    const int32_t ti_raw = __ldg(d_sctype + si * 8 + ti);
    float4 tab_s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (ti_raw >= 0 && anchor_type >= 0) {{
      tab_s0 = __ldg(d_tab4 + (ti_raw * n_types + anchor_type));
    }}
    const bool has_tab_s0 = (tab_s0.x != 0.0f || tab_s0.y != 0.0f);
    const float rcut2 = rcut * rcut;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;

    const int32_t beg = __ldg(d_row_ptr + si);
    const int32_t end = (d_row_end != nullptr) ? __ldg(d_row_end + si) : __ldg(d_row_ptr + si + 1);

    auto add_s_sec = [&](float dx, float dy, float dz, float& gjx, float& gjy, float& gjz) {{
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 >= rcut2 || r2 <= 1e-12f) return;
      const float inv_r = rsqrtf(r2);
      float u_pair = 0.0f;
      float g_over_r = 0.0f;
{crs_eval}
      const float fx = -g_over_r * dx, fy = -g_over_r * dy, fz = -g_over_r * dz;
      gx += fx; gy += fy; gz += fz;
      gjx -= fx; gjy -= fy; gjz -= fz;
      if constexpr (kDoSym) {{
        if constexpr (kDoVal) {{
          if (need_val) val_acc += u_pair;
        }}
        if (need_sym) {{
          const float gwx = g_over_r * dx, gwy = g_over_r * dy, gwz = g_over_r * dz;
          s0 = fmaf(gwx, dx, s0); s1 = fmaf(gwy, dy, s1); s2 = fmaf(gwz, dz, s2);
          s3 = fmaf(gwx, dy, s3); s4 = fmaf(gwx, dz, s4); s5 = fmaf(gwy, dz, s5);
        }}
      }}
    }};

    for (int32_t e = beg + sp; e < end; e += kSplit) {{
      int32_t bj;
      float shx = 0.0f, shy = 0.0f, shz = 0.0f;
      if (canon_pbc) {{
        const uint32_t packed = static_cast<uint32_t>(__ldg(d_col_idx + e));
        bj = static_cast<int32_t>(packed & 0x07FFFFFFu);
        const int32_t sc = static_cast<int32_t>(packed >> 27);
        if (sc != 13) {{
          const float sx = static_cast<float>(sc / 9 - 1);
          const float sy = static_cast<float>((sc / 3) % 3 - 1);
          const float sz = static_cast<float>(sc % 3 - 1);
          shx = fmaf(sx, s_h6[0], fmaf(sy, s_h6[3], sz * s_h6[4]));
          shy = fmaf(sy, s_h6[1], sz * s_h6[5]);
          shz = sz * s_h6[2];
        }}
      }} else {{
        bj = __ldg(d_col_idx + e);
      }}
      const float xi_s = xi - shx, yi_s = yi - shy, zi_s = zi - shz;

#pragma unroll
      for (int sw = 0; sw < 2; ++sw) {{
        const int j_loc = g + sw * 4;
        const int32_t b_j = __ldg(d_bc2b + bj * 8 + j_loc);
        const float4 p0j = __ldg(d_bx0 + bj * 8 + j_loc);
        const float dx = p0j.x - xi_s, dy = p0j.y - yi_s, dz = p0j.z - zi_s;
        const float r2_s0 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        const bool act = (ai >= 0 && b_j >= 0 && r2_s0 < r2_cull);
        const unsigned gm = gc_spatial_detail::subwarp8_ballot(submask, lane, act);
        if (gm == 0u) continue;

        {{
          float g0jx = 0.0f, g0jy = 0.0f, g0jz = 0.0f;
          if (act && r2_s0 < rcut2 && r2_s0 > 1e-12f && (has_tab_s0 || w_s0 != 0.0f)) {{
            const float inv_r = rsqrtf(r2_s0);
            float u_pair = 0.0f;
            float g_over_r = 0.0f;
{anc_eval}
            const float fx = -g_over_r * dx, fy = -g_over_r * dy, fz = -g_over_r * dz;
            gx += fx; gy += fy; gz += fz;
            g0jx = -fx; g0jy = -fy; g0jz = -fz;
            if constexpr (kDoSym) {{
              if constexpr (kDoVal) {{
                if (need_val) val_acc += u_pair;
              }}
              if (need_sym) {{
                const float gwx = g_over_r * dx, gwy = g_over_r * dy, gwz = g_over_r * dz;
                s0 = fmaf(gwx, dx, s0); s1 = fmaf(gwy, dy, s1); s2 = fmaf(gwz, dz, s2);
                s3 = fmaf(gwx, dy, s3); s4 = fmaf(gwx, dz, s4); s5 = fmaf(gwy, dz, s5);
              }}
            }}
          }}
#pragma unroll
          for (int off = 4; off >= 1; off >>= 1) {{
            g0jx += gc_spatial_detail::shfl_down_sync_width(submask, g0jx, off, 8);
            g0jy += gc_spatial_detail::shfl_down_sync_width(submask, g0jy, off, 8);
            g0jz += gc_spatial_detail::shfl_down_sync_width(submask, g0jz, off, 8);
          }}
          if (ti == 0 && b_j >= 0 && (g0jx != 0.0f || g0jy != 0.0f || g0jz != 0.0f)) {{
            const int32_t j0 = __ldg(d_block_atoms + 3 * b_j + 0);
            atomicAdd(d_grad_f32 + 3 * j0 + 0, g0jx);
            atomicAdd(d_grad_f32 + 3 * j0 + 1, g0jy);
            atomicAdd(d_grad_f32 + 3 * j0 + 2, g0jz);
          }}
        }}

        if (gc_spatial_detail::subwarp8_any(submask, lane, act && (w_s1 != 0.0f))) {{
          {{
            const float4 p1j = __ldg(d_bx1 + bj * 8 + j_loc);
            float g1jx = 0.0f, g1jy = 0.0f, g1jz = 0.0f;
            if (act && w_s1 != 0.0f) {{
              add_s_sec(p1j.x - xi_s, p1j.y - yi_s, p1j.z - zi_s, g1jx, g1jy, g1jz);
            }}
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {{
              g1jx += gc_spatial_detail::shfl_down_sync_width(submask, g1jx, off, 8);
              g1jy += gc_spatial_detail::shfl_down_sync_width(submask, g1jy, off, 8);
              g1jz += gc_spatial_detail::shfl_down_sync_width(submask, g1jz, off, 8);
            }}
            if (ti == 0 && b_j >= 0 && (g1jx != 0.0f || g1jy != 0.0f || g1jz != 0.0f)) {{
              const int32_t j1 = __ldg(d_block_atoms + 3 * b_j + 1);
              atomicAdd(d_grad_f32 + 3 * j1 + 0, g1jx);
              atomicAdd(d_grad_f32 + 3 * j1 + 1, g1jy);
              atomicAdd(d_grad_f32 + 3 * j1 + 2, g1jz);
            }}
          }}
          {{
            const float4 p2j = __ldg(d_bx2 + bj * 8 + j_loc);
            float g2jx = 0.0f, g2jy = 0.0f, g2jz = 0.0f;
            if (act && w_s1 != 0.0f) {{
              add_s_sec(p2j.x - xi_s, p2j.y - yi_s, p2j.z - zi_s, g2jx, g2jy, g2jz);
            }}
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {{
              g2jx += gc_spatial_detail::shfl_down_sync_width(submask, g2jx, off, 8);
              g2jy += gc_spatial_detail::shfl_down_sync_width(submask, g2jy, off, 8);
              g2jz += gc_spatial_detail::shfl_down_sync_width(submask, g2jz, off, 8);
            }}
            if (ti == 0 && b_j >= 0 && (g2jx != 0.0f || g2jy != 0.0f || g2jz != 0.0f)) {{
              const int32_t j2 = __ldg(d_block_atoms + 3 * b_j + 2);
              atomicAdd(d_grad_f32 + 3 * j2 + 0, g2jx);
              atomicAdd(d_grad_f32 + 3 * j2 + 1, g2jy);
              atomicAdd(d_grad_f32 + 3 * j2 + 2, g2jz);
            }}
          }}
        }}
      }}
    }}

    gx += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, gx, 16, 32); gx += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, gx, 8, 32);
    gy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, gy, 16, 32); gy += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, gy, 8, 32);
    gz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, gz, 16, 32); gz += gc_spatial_detail::shfl_down_sync_width(0xffffffffu, gz, 8, 32);

    if (g == 0 && ai >= 0 && (gx != 0.0f || gy != 0.0f || gz != 0.0f)) {{
      atomicAdd(d_grad_f32 + 3 * ai + 0, gx);
      atomicAdd(d_grad_f32 + 3 * ai + 1, gy);
      atomicAdd(d_grad_f32 + 3 * ai + 2, gz);
    }}
  }}

  if constexpr (kDoSym) {{
    if constexpr (kDoVal) {{
      if (need_val) gc_spatial_detail::reduce_scalar_warp(static_cast<double>(val_acc), d_val);
    }}
    if (need_sym) {{
      gc_spatial_detail::reduce_sym_tensor6_cta(
          static_cast<double>(s0), static_cast<double>(s1), static_cast<double>(s2),
          static_cast<double>(s3), static_cast<double>(s4), static_cast<double>(s5), d_sym6);
    }}
  }}
}}

inline gc_spatial_detail::gpu_error_t launch_{spec.name}(
    int32_t n_si, int32_t n_types, int32_t anchor_type,
    float w_b0, float w_b1, float w_scale,
    const float4* d_tab4, gc_rat44_detail::Rat44Coeffs rat44,
    float rcut, float r2_cull{u_decls},
    const int32_t* d_row_ptr, const int32_t* d_col_idx,
    const int32_t* d_sc2a, const float4* d_scx4, const int32_t* d_sctype,
    const int32_t* d_bc2b, const int32_t* d_block_atoms,
    const float4* d_bx0, const float4* d_bx1, const float4* d_bx2,
    float* d_grad_f32, double* d_val, double* d_sym6,
    bool canon_pbc, const double* h6, const double* hinv6,
    const double* d_lattice_h12, const int32_t* d_row_end,
    int32_t ev_mode, int32_t split, gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_si <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto h6_lat = gc_spatial_detail::make_lattice(h6, hinv6, 7, d_lattice_h12 != nullptr);
{chr(10).join(dispatch_cases)}
  return gc_spatial_detail::kGpuInvalidValue;
}}
"""


def _emit_csr_pair_cuda(spec: CsrPairSpec, *, prec: CsrPrecision, prefix: str) -> str:
    dlaw = differentiate_radial_law(spec.law)
    is_f32 = prec == "fp32_accum_fp64"
    real_t: typing.Literal["float", "double"] = "float" if is_f32 else "double"
    sfx = "f" if is_f32 else ""
    eval_src, full_fn, _ = _emit_law_evaluators(
        dlaw,
        fn_prefix=f"{prefix}_{spec.name}_{prec}_law",
        target="cuda",
        scalar_type=real_t,
    )
    u_decls = "".join(f", double u_arg_{nm}" for nm in spec.law.uniform_names)
    u_args = "".join(f", u_arg_{nm}" for nm in spec.law.uniform_names)
    u_casts = "\n".join(
        f"  const {real_t} u_{nm} = static_cast<{real_t}>(u_arg_{nm}); (void)u_{nm};"
        for nm in spec.law.uniform_names
    )
    full_args = _law_call_args(
        dlaw.full_inputs,
        r_expr="r",
        inv_r_expr="inv_r",
        r2_expr="r2",
        tab_exprs=("t0", "t1", "t2", "t3"),
        w_prod_expr="w_prod",
        rat_expr="0.0f",
    )
    if dlaw.has_active_grad:
        call_stmt = (
            f"      {real_t} u_pair = 0.0{sfx}, dval_dr = 0.0{sfx};\n"
            f"      {full_fn}({', '.join([*full_args, 'u_pair', 'dval_dr'])});\n"
            f"      const {real_t} g_over_r = -dval_dr * inv_r;"
        )
    else:
        call_stmt = (
            f"      {real_t} u_pair = 0.0{sfx};\n"
            f"      {full_fn}({', '.join([*full_args, 'u_pair'])});\n"
            f"      const {real_t} g_over_r = 0.0{sfx};"
        )
    rsqrt_fn = "rsqrtf" if is_f32 else "rsqrt"
    fma_fn = "fmaf" if is_f32 else "fma"
    eps_r2 = "1e-12f" if is_f32 else "1e-24"
    k_sym = f"{prefix}_{spec.name}_{prec}_kernel"
    sw = spec.sub_warp
    return f"""{eval_src}
static __global__ __launch_bounds__(128) void {k_sym}(
    int32_t n_local, int32_t n_types,
    gc_spatial_detail::Lattice3D lat, const double* __restrict__ d_lattice_h12,
    double rcut_d, double w_scale_d{u_decls},
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_excl_ptr,
    const int32_t* __restrict__ d_excl_idx,
    const int32_t* __restrict__ d_type,
    const double* __restrict__ d_tab4,
    const double* __restrict__ d_w,
    const double* __restrict__ d_x,
    double* __restrict__ d_grad,
    double* __restrict__ d_val,
    double* __restrict__ d_sym6) {{
  gc_spatial_detail::apply_dev_lattice_h12(lat, d_lattice_h12);
{u_casts}
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sublane = ({sw} == 1) ? 0 : (threadIdx.x & ({sw} - 1));
  const int32_t i = ({sw} == 1) ? tid : (tid / {sw});
  double val_acc = 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;

  if (i < n_local) {{
    const double xi = __ldg(d_x + 3 * i + 0);
    const double yi = __ldg(d_x + 3 * i + 1);
    const double zi = __ldg(d_x + 3 * i + 2);
    const int32_t owner_i = d_tag ? (__ldg(d_tag + i) - 1) : i;
    const {real_t} wi_pref = (d_w != nullptr) ? static_cast<{real_t}>(w_scale_d * __ldg(d_w + owner_i)) : 0.0{sfx};
    const int32_t ti = (n_types > 0 && d_type != nullptr) ? __ldg(d_type + owner_i) : -1;
    const int32_t ti_base = (ti >= 0) ? (ti * n_types) : -1;
    const {real_t} rcut = static_cast<{real_t}>(rcut_d);
    const {real_t} rcut2 = rcut * rcut;
    const int32_t ex_beg = d_excl_ptr ? __ldg(d_excl_ptr + owner_i) : 0;
    const int32_t ex_end = d_excl_ptr ? __ldg(d_excl_ptr + owner_i + 1) : 0;
    const int32_t beg = __ldg(d_row_ptr + i);
    const int32_t end = __ldg(d_row_ptr + i + 1);
    double gx = 0.0, gy = 0.0, gz = 0.0;

    for (int32_t e = beg + sublane; e < end; e += {sw}) {{
      const int32_t j = __ldg(d_col_idx + e);
      const double dx_d = __ldg(d_x + 3 * j + 0) - xi;
      const double dy_d = __ldg(d_x + 3 * j + 1) - yi;
      const double dz_d = __ldg(d_x + 3 * j + 2) - zi;
      const {real_t} dx = static_cast<{real_t}>(dx_d);
      const {real_t} dy = static_cast<{real_t}>(dy_d);
      const {real_t} dz = static_cast<{real_t}>(dz_d);
      const {real_t} r2 = {fma_fn}(dx, dx, {fma_fn}(dy, dy, dz * dz));
      if (r2 >= rcut2 || r2 <= {eps_r2}) continue;

      const int32_t owner_j = d_tag ? (__ldg(d_tag + j) - 1) : j;
      const {real_t} w_prod = (wi_pref != 0.0{sfx}) ? (wi_pref * static_cast<{real_t}>(__ldg(d_w + owner_j))) : 0.0{sfx};
      const int32_t tj = (ti_base >= 0) ? __ldg(d_type + owner_j) : -1;
      {real_t} t0 = 0.0{sfx}, t1 = 0.0{sfx}, t2 = 0.0{sfx}, t3 = 0.0{sfx};
      if (ti_base >= 0 && tj >= 0 && d_tab4 != nullptr) {{
        const int32_t idx4 = 4 * (ti_base + tj);
        t0 = static_cast<{real_t}>(__ldg(d_tab4 + idx4 + 0));
        t1 = static_cast<{real_t}>(__ldg(d_tab4 + idx4 + 1));
        t2 = static_cast<{real_t}>(__ldg(d_tab4 + idx4 + 2));
        t3 = static_cast<{real_t}>(__ldg(d_tab4 + idx4 + 3));
      }}
      if (w_prod == 0.0{sfx} && t0 == 0.0{sfx} && t1 == 0.0{sfx}) continue;

      if (ex_end > ex_beg) {{
        int32_t lo_k = ex_beg, hi_k = ex_end - 1;
        bool in_excl = false;
        while (lo_k <= hi_k) {{
          const int32_t mid = (lo_k + hi_k) >> 1;
          const int32_t ex_j = __ldg(d_excl_idx + mid);
          if (ex_j == owner_j) {{ in_excl = true; break; }}
          if (ex_j < owner_j) lo_k = mid + 1;
          else hi_k = mid - 1;
        }}
        if (in_excl) {{
          double mdx, mdy, mdz;
          gc_spatial_detail::minimum_image_delta(0.0, 0.0, 0.0, dx_d, dy_d, dz_d, lat, mdx, mdy, mdz);
          if (fabs(mdx - dx_d) + fabs(mdy - dy_d) + fabs(mdz - dz_d) < 1e-6) continue;
        }}
      }}

      const {real_t} inv_r = {rsqrt_fn}(r2);
      const {real_t} r = r2 * inv_r;
      (void)r; (void)t0; (void)t1; (void)t2; (void)t3; (void)w_prod;
{call_stmt}
      const double dfx = -static_cast<double>(g_over_r) * dx_d;
      const double dfy = -static_cast<double>(g_over_r) * dy_d;
      const double dfz = -static_cast<double>(g_over_r) * dz_d;
      gx += dfx; gy += dfy; gz += dfz;
      val_acc += 0.5 * static_cast<double>(u_pair);
      if (d_sym6 != nullptr) {{
        s0 += -0.5 * dx_d * dfx; s1 += -0.5 * dy_d * dfy; s2 += -0.5 * dz_d * dfz;
        s3 += -0.5 * dx_d * dfy; s4 += -0.5 * dx_d * dfz; s5 += -0.5 * dy_d * dfz;
      }}
    }}

    if constexpr ({sw} > 1) {{
      // Mask strictly to this sub-warp's active lanes so tail warps with
      // (n_local * sw) % 32 != 0 never deadlock waiting on inactive sibling sub-warps.
      const unsigned submask =
          ({sw} == 32) ? 0xFFFFFFFFu : (((1u << {sw}) - 1u) << ((threadIdx.x & 31) & ~({sw} - 1)));
#pragma unroll
      for (int off = {sw} >> 1; off > 0; off >>= 1) {{
        gx += gc_spatial_detail::shfl_down_sync_width(submask, gx, off, {sw});
        gy += gc_spatial_detail::shfl_down_sync_width(submask, gy, off, {sw});
        gz += gc_spatial_detail::shfl_down_sync_width(submask, gz, off, {sw});
      }}
    }}
    if (sublane == 0) {{
      d_grad[3 * i + 0] += gx;
      d_grad[3 * i + 1] += gy;
      d_grad[3 * i + 2] += gz;
    }}
  }}
  if (d_val != nullptr) gc_spatial_detail::reduce_scalar_warp(val_acc, d_val);
  if (d_sym6 != nullptr) gc_spatial_detail::reduce_sym_tensor6_cta(s0, s1, s2, s3, s4, s5, d_sym6);
}}

inline gc_spatial_detail::gpu_error_t launch_{spec.name}_{prec}(
    int32_t n_local, int32_t n_types,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    const double* d_lattice_h12,
    double rcut, double w_scale{u_decls},
    const int32_t* d_row_ptr, const int32_t* d_col_idx, const int32_t* d_tag,
    const int32_t* d_excl_ptr, const int32_t* d_excl_idx,
    const int32_t* d_type, const double* d_tab4, const double* d_w,
    const double* d_x, double* d_grad, double* d_val, double* d_sym6,
    gc_spatial_detail::gpu_stream_t stream = nullptr) {{
  if (n_local <= 0) return gc_spatial_detail::kGpuSuccess;
  const auto lat = gc_spatial_detail::make_lattice(h6, hinv6, periodic_mask, d_lattice_h12 != nullptr);
  const int32_t grid = (n_local * {sw} + 127) / 128;
  {k_sym}<<<grid, 128, 0, stream>>>(
      n_local, n_types, lat, d_lattice_h12, rcut, w_scale{u_args},
      d_row_ptr, d_col_idx, d_tag, d_excl_ptr, d_excl_idx,
      d_type, d_tab4, d_w, d_x, d_grad, d_val, d_sym6);
  return gc_spatial_detail::gpu_get_last_error();
}}
"""


def _emit_csr_pair_host(spec: CsrPairSpec, *, prefix: str) -> str:
    dlaw = differentiate_radial_law(spec.law)
    eval_src, full_fn, _ = _emit_law_evaluators(
        dlaw,
        fn_prefix=f"{prefix}_{spec.name}_cpu_law",
        target="cpp",
        scalar_type="double",
    )
    u_decls = "".join(f", double u_{nm}" for nm in spec.law.uniform_names)
    u_args = "".join(f", u_{nm}" for nm in spec.law.uniform_names)
    u_voids = " ".join(f"(void)u_{nm};" for nm in spec.law.uniform_names)
    full_args = _law_call_args(
        dlaw.full_inputs,
        r_expr="r",
        inv_r_expr="inv_r",
        r2_expr="r2",
        tab_exprs=("t0", "t1", "t2", "t3"),
        w_prod_expr="w_prod",
        rat_expr="0.0",
    )
    if dlaw.has_active_grad:
        call_stmt = (
            "    double u_pair = 0.0, dval_dr = 0.0;\n"
            f"    {full_fn}({', '.join([*full_args, 'u_pair', 'dval_dr'])});\n"
            "    const double g_over_r = -dval_dr * inv_r;"
        )
    else:
        call_stmt = (
            "    double u_pair = 0.0;\n"
            f"    {full_fn}({', '.join([*full_args, 'u_pair'])});\n"
            "    const double g_over_r = 0.0;"
        )
    return f"""{eval_src}
inline void step_pair_{spec.name}_fp64(
    double dx, double dy, double dz,
    double t0, double t1, double t2, double t3,
    double w_prod{u_decls},
    double& out_u, double& out_g_over_r) noexcept {{
  {u_voids} (void)t0; (void)t1; (void)t2; (void)t3; (void)w_prod;
  const double r2 = std::fmax(dx * dx + dy * dy + dz * dz, 1e-24);
  const double r = std::sqrt(r2);
  const double inv_r = 1.0 / r;
{call_stmt}
  out_u = u_pair;
  out_g_over_r = g_over_r;
}}

inline int eval_{spec.name}_fp64(
    int32_t n_local, int32_t n_types,
    const double* h6, const double* hinv6, int32_t periodic_mask,
    double rcut, double w_scale{u_decls},
    const int32_t* row_ptr, const int32_t* col_idx, const int32_t* tag,
    const int32_t* excl_ptr, const int32_t* excl_idx,
    const int32_t* type_arr, const double* tab4, const double* w_arr,
    const double* x, double* grad, double* val_out, double* sym6_out) noexcept {{
  if (n_local <= 0) return 0;
  const auto lat = gc_spatial_detail::make_lattice_host(h6, hinv6, periodic_mask, nullptr);
  const double rcut2 = rcut * rcut;
  double val_acc = 0.0;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:val_acc, s0, s1, s2, s3, s4, s5)
#endif
  for (int32_t i = 0; i < n_local; ++i) {{
    const double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
    const int32_t owner_i = tag ? (tag[i] - 1) : i;
    const double wi_pref = (w_arr != nullptr) ? (w_scale * w_arr[owner_i]) : 0.0;
    const int32_t ti = (n_types > 0 && type_arr != nullptr) ? type_arr[owner_i] : -1;
    const int32_t ti_base = (ti >= 0) ? (ti * n_types) : -1;
    const int32_t ex_beg = excl_ptr ? excl_ptr[owner_i] : 0;
    const int32_t ex_end = excl_ptr ? excl_ptr[owner_i + 1] : 0;
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {{
      const int32_t j = col_idx[e];
      const double dx = x[3 * j + 0] - xi, dy = x[3 * j + 1] - yi, dz = x[3 * j + 2] - zi;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= rcut2 || r2 <= 1e-24) continue;
      const int32_t owner_j = tag ? (tag[j] - 1) : j;
      const double w_prod = (wi_pref != 0.0) ? (wi_pref * w_arr[owner_j]) : 0.0;
      const int32_t tj = (ti_base >= 0) ? type_arr[owner_j] : -1;
      double t0 = 0.0, t1 = 0.0, t2 = 0.0, t3 = 0.0;
      if (ti_base >= 0 && tj >= 0 && tab4 != nullptr) {{
        const int32_t idx4 = 4 * (ti_base + tj);
        t0 = tab4[idx4 + 0]; t1 = tab4[idx4 + 1]; t2 = tab4[idx4 + 2]; t3 = tab4[idx4 + 3];
      }}
      if (w_prod == 0.0 && t0 == 0.0 && t1 == 0.0) continue;
      if (ex_end > ex_beg) {{
        int32_t lo_k = ex_beg, hi_k = ex_end - 1;
        bool in_excl = false;
        while (lo_k <= hi_k) {{
          const int32_t mid = (lo_k + hi_k) >> 1;
          const int32_t ex_j = excl_idx[mid];
          if (ex_j == owner_j) {{ in_excl = true; break; }}
          if (ex_j < owner_j) lo_k = mid + 1;
          else hi_k = mid - 1;
        }}
        if (in_excl) {{
          double mdx, mdy, mdz;
          gc_spatial_detail::minimum_image_delta(0.0, 0.0, 0.0, dx, dy, dz, lat, mdx, mdy, mdz);
          if (std::fabs(mdx - dx) + std::fabs(mdy - dy) + std::fabs(mdz - dz) < 1e-6) continue;
        }}
      }}
      double u_pair = 0.0, g_over_r = 0.0;
      step_pair_{spec.name}_fp64(dx, dy, dz, t0, t1, t2, t3, w_prod{u_args}, u_pair, g_over_r);
      const double dfx = -g_over_r * dx, dfy = -g_over_r * dy, dfz = -g_over_r * dz;
      gx += dfx; gy += dfy; gz += dfz;
      val_acc += 0.5 * u_pair;
      if (sym6_out != nullptr) {{
        s0 += -0.5 * dx * dfx; s1 += -0.5 * dy * dfy; s2 += -0.5 * dz * dfz;
        s3 += -0.5 * dx * dfy; s4 += -0.5 * dx * dfz; s5 += -0.5 * dy * dfz;
      }}
    }}
    grad[3 * i + 0] += gx;
    grad[3 * i + 1] += gy;
    grad[3 * i + 2] += gz;
  }}
  if (val_out != nullptr) *val_out += val_acc;
  if (sym6_out != nullptr) {{
    sym6_out[0] += s0; sym6_out[1] += s1; sym6_out[2] += s2;
    sym6_out[3] += s3; sym6_out[4] += s4; sym6_out[5] += s5;
  }}
  return 0;
}}
"""


def emit_spatial_tile_pair_header(
    specs: typing.Sequence[SpatialPairSpec],
    *,
    namespace: str = "gc_tile_pair",
    symbol_prefix: str = "gc_tp",
    device_target: DeviceGuardTarget = "dual_gpu",
) -> str:
    """Emit a self-contained dual C++17 / CUDA / HIP header for spatial tiled & CSR pair kernels."""
    if not specs:
        raise ValueError("specs must be non-empty")
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate SpatialPairSpec name: {sp.name!r}")
        seen.add(sp.name)

    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))

    spatial_prelude = emit_spatial_prelude(
        target="dual", detail_namespace="gc_spatial_detail", include_headers=False
    )
    rat44_prelude = emit_rat44_cpp_prelude(detail_namespace="gc_rat44_detail")

    cuda_blocks: list[str] = []
    cpu_blocks: list[str] = []
    for sp in specs:
        if isinstance(sp, Tile8x8PairSpec):
            cuda_blocks.append(_emit_tile8x8_1x1(sp, prefix=f"{symbol_prefix}_cu"))
        elif isinstance(sp, Tile8x8Block3x3Spec):
            cuda_blocks.append(_emit_tile8x8_3x3(sp, prefix=f"{symbol_prefix}_cu"))
        elif isinstance(sp, Tile8x8Block1x3Spec):
            cuda_blocks.append(_emit_tile8x8_1x3(sp, prefix=f"{symbol_prefix}_cu"))
        elif isinstance(sp, CsrPairSpec):
            for prec in _unique_precisions(sp.precisions):
                cuda_blocks.append(
                    _emit_csr_pair_cuda(sp, prec=prec, prefix=f"{symbol_prefix}_cu")
                )
            cpu_blocks.append(_emit_csr_pair_host(sp, prefix=f"{symbol_prefix}_cpu"))
        else:
            raise TypeError(f"Unsupported SpatialPairSpec: {type(sp)!r}")

    gpu_inc = emit_gpu_header_includes(device_target)
    gpu_guard = gpu_guard_macro(device_target)
    return (
        "// AUTO-GENERATED BY generative-compiler (tensor.spatial_tile_pair)\n"
        "// Domain-agnostic spatial tiled (8x8 1x1, 3x3, 1x3) & CSR radial pair kernels from TensorIR + AD.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        f"{gpu_inc}\n"
        f"{ns_open}\n\n"
        f"{spatial_prelude}\n"
        f"{rat44_prelude}\n"
        "using Rat44Coeffs = gc_rat44_detail::Rat44Coeffs;\n"
        "using gc_rat44_detail::fit_rat44_host;\n"
        "using gc_rat44_detail::eval_rat44_host_fp32;\n\n"
        f"{gpu_guard}\n"
        + "\n".join(cuda_blocks)
        + "\n#endif\n\n"
        + "\n".join(cpu_blocks)
        + f"\n\n{ns_close}\n"
    )


__all__ = [
    "CsrPairSpec",
    "CsrPrecision",
    "DifferentiatedRadialLaw",
    "RadialLawSpec",
    "SpatialPairSpec",
    "Tile8x8Block1x3Spec",
    "Tile8x8Block3x3Spec",
    "Tile8x8PairSpec",
    "differentiate_radial_law",
    "emit_spatial_tile_pair_header",
]
