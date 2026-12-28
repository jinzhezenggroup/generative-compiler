"""Graph-folding, auto-tabulation, and energy/force program builders for traced MLIPs."""

from __future__ import annotations

import builtins
import math
import typing
from dataclasses import replace
from fractions import Fraction

import numpy as np

from generative_compiler.array_api import namespace as ns
from generative_compiler.array_api.array import SymbolicArray
from generative_compiler.tensor import (
    Index,
    Program,
    TensorSpec,
    ad_program,
    execute,
    optimize,
    transpose_program,
)
from generative_compiler.tensor import ir as tensor_ir

from .array_api_trace import ArrayApiTracer, TracedMlipProgram


def build_energy_and_forces_program(
    energy_node: SymbolicArray,
    *,
    coords_name: str = "coords",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Apply TensorIR reverse-mode AD to derive conservative forces ``F = -dE/dR``."""
    primal = Program({"energy": energy_node.node})
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(coords_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == coords_name
    )
    seed_name = next(iter(reverse.input_map))
    grad_coords = rev_prog.outputs[grad_out_name]
    # Conservative force F = -dE/dR
    forces = tensor_ir.add(grad_coords, coefficients=(Fraction(-1),))
    # If the primal energy is linear in coords (e.g. mean(x) or sum(x)),
    # grad_coords is built purely from broadcasts/constants with no unreduced
    # symbolic axis binding. Anchor its shape to coords via an exact +0.0 term
    # so dynamic lowering binds forces to coords' dynamic axes without guessing
    # from trace extents.
    coords_node = rev_inputs.get(coords_name)
    if coords_node is not None and dynamic_axes.get(coords_name):

        def _is_broadcast_or_const_only(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(
                    _is_broadcast_or_const_only(ch) for ch in nd.inputs
                )
            return False

        if _is_broadcast_or_const_only(grad_coords):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=coords_node.spec.dtype, role="constant"),
                ),
                coords_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(coords_node), zero_c),
                zero_c,
            )
            forces = tensor_ir.add(forces, zero_anchor)
    combined = optimize(
        Program(
            {"energy": rebuilt_primal.outputs["energy"], "forces": forces},
            tuple(dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, forces))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in weight_feeds.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=tuple(symbol_order),
        seed_input_name=seed_name,
    )


def build_hvp_program(
    traced: TracedMlipProgram,
    *,
    coords_name: str = "coords",
    forces_name: str = "forces",
    hvp_output_name: str = "hvp",
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Derive an analytic Hessian-vector product ``H v = -dF/dR · v`` via forward-over-reverse AD.

    Linearizes the reverse-mode conservative forces program with respect to
    ``coords_name`` along tangent input ``d_<coords_name>`` (default ``d_coords``).
    The resulting program reuses the exact same model weight names as ``traced``
    so exported CPU/WASM and WebGPU HVP bundles share ``weights.bin`` with zero
    duplicate weight storage.
    """
    ef = traced.program
    if forces_name not in ef.outputs:
        raise ValueError(
            f"Traced MLIP program is missing required output {forces_name!r}"
        )
    forces_prog = Program({forces_name: ef.outputs[forces_name]}, ef.definitions)
    coords_replacements = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in forces_prog.nodes
        if nd.op == "input" and nd.attrs["name"] == coords_name
    }
    if not coords_replacements:
        raise ValueError(
            f"Traced MLIP program has no live {coords_name!r} input for HVP differentiation"
        )
    forces_prog = ad_program._rebuild(forces_prog, coords_replacements)
    jvp = ad_program.linearize(
        forces_prog,
        (coords_name,),
        outputs=(forces_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    d_forces_name = f"{ad_program.TANGENT_PREFIX}{forces_name}"
    tangent_name = f"{ad_program.TANGENT_PREFIX}{coords_name}"
    # Since F = -dE/dR, H·v = (d^2 E / dR^2)·v = -dF/dR·v = -d_forces.
    hvp_node = tensor_ir.add(
        jvp.program.outputs[d_forces_name], coefficients=(Fraction(-1),)
    )
    jvp_inputs = {nd.attrs["name"]: nd for nd in jvp.program.nodes if nd.op == "input"}
    tangent_node = jvp_inputs.get(tangent_name)
    if tangent_node is not None and traced.dynamic_axes.get(coords_name):

        def _is_broadcast_or_const_only(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(
                    _is_broadcast_or_const_only(ch) for ch in nd.inputs
                )
            return False

        if _is_broadcast_or_const_only(hvp_node):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=tangent_node.spec.dtype, role="constant"),
                ),
                tangent_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(tangent_node), zero_c),
                zero_c,
            )
            hvp_node = tensor_ir.add(hvp_node, zero_anchor)

    opt_hvp = optimize(
        Program(
            {hvp_output_name: hvp_node},
            tuple(dict.fromkeys((*jvp.program.nodes, hvp_node))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in opt_hvp.nodes if nd.op == "input"}
    hvp_feeds = {k: v for k, v in traced.weight_feeds.items() if k in live_inputs}
    hvp_dyn = {k: dict(v) for k, v in traced.dynamic_axes.items() if k in live_inputs}
    if tangent_name in live_inputs and coords_name in traced.dynamic_axes:
        hvp_dyn[tangent_name] = dict(traced.dynamic_axes[coords_name])
    return TracedMlipProgram(
        program=opt_hvp,
        weight_feeds=hvp_feeds,
        dynamic_axes=hvp_dyn,
        symbol_order=traced.symbol_order,
        seed_input_name=traced.seed_input_name,
    )


def tabulate_1d_subprogram(
    fn: typing.Callable[[ArrayApiTracer, SymbolicArray], SymbolicArray],
    *,
    lower: float,
    upper: float,
    step: float,
    dtype: str = "float32",
    lower_eval_eps: float = 0.0,
) -> tuple[np.ndarray, Fraction, Fraction]:
    """Tabulate a 1D Array-API function ``r -> y(r)`` into exact Cubic Hermite coefficients.

    Traces ``fn`` through :class:`ArrayApiTracer` over the ``M + 1`` knot grid
    ``r_k = lower + k * step`` and applies TensorIR forward-mode AD
    (:func:`ad_program.linearize`) to obtain machine-exact ``(y(r_k), dy/dr(r_k))``
    with zero external autodiff dependency and zero finite-difference noise.

    Returns
    -------
    coeffs
        Array of shape ``(M, W, 4)`` in ``dtype`` holding ``(a0, a1, a2, a3)``
        for each interval ``[r_m, r_{m+1}]`` with local coordinate ``dt in [0, 1]``.
    lower_frac
        Exact rational ``lower`` coordinate.
    inv_step_frac
        Exact rational ``1 / step``.
    """
    if step <= 0.0 or upper <= lower:
        raise ValueError(
            f"invalid 1D tabulation interval [{lower}, {upper}] step={step}"
        )
    n_intervals = round((upper - lower) / step)
    if n_intervals < 1:
        raise ValueError("tabulate_1d_subprogram requires at least 1 interval")
    # Use exact rational spacing so lower + M / inv_step == upper exactly.
    step_frac = Fraction(upper - lower).limit_denominator(10_000_000) / n_intervals
    lower_frac = Fraction(lower).limit_denominator(10_000_000)
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_intervals + 1
    knots = np.linspace(
        float(lower_frac),
        float(lower_frac) + n_intervals * h,
        n_knots,
        dtype=np.float64,
    )
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_frac) + float(lower_eval_eps))

    tracer = ArrayApiTracer(weight_min_elements=1)
    r_sym = tracer.register_input("r", (n_knots,), dtype=dtype, differentiable=True)
    with tracer.activate():
        y_sym = fn(tracer, r_sym)
    if y_sym.ndim != 2 or y_sym.shape[0] != n_knots:
        raise ValueError(
            f"tabulate_1d_subprogram expects output shape ({n_knots}, W), got {y_sym.shape}"
        )

    primal = optimize(Program({"y": y_sym.node}))
    jvp = ad_program.linearize(
        primal,
        ("r",),
        outputs=("y",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    d_r_name = f"{ad_program.TANGENT_PREFIX}r"
    d_y_name = f"{ad_program.TANGENT_PREFIX}y"
    np_dt = np.dtype(dtype)
    feeds: dict[str, np.ndarray] = {
        "r": knots.astype(np_dt),
        d_r_name: np.ones((n_knots,), dtype=np_dt),
    }
    live_inputs = {nd.attrs["name"] for nd in jvp.program.nodes if nd.op == "input"}
    for name, arr in tracer.weights.items():
        if name in live_inputs:
            feeds[name] = arr
    primal_feeds = {
        k: v
        for k, v in feeds.items()
        if k in {nd.attrs["name"] for nd in primal.nodes if nd.op == "input"}
    }
    y_vals = np.asarray(execute(primal, primal_feeds).outputs["y"], dtype=np.float64)
    dy_vals = np.asarray(
        execute(jvp.program, feeds).outputs[d_y_name], dtype=np.float64
    )

    # Exact Cubic Hermite coefficients on dt = (r - r_m) / h in [0, 1].
    y0 = y_vals[:-1]
    y1 = y_vals[1:]
    dy0 = dy_vals[:-1]
    dy1 = dy_vals[1:]
    a0 = y0
    a1 = h * dy0
    a2 = 3.0 * (y1 - y0) - h * (2.0 * dy0 + dy1)
    a3 = 2.0 * (y0 - y1) + h * (dy0 + dy1)
    coeffs = np.stack((a0, a1, a2, a3), axis=-1).astype(np_dt, copy=False)
    return np.ascontiguousarray(coeffs), lower_frac, inv_step_frac


def _prune_ad_zero_branches(program: Program) -> Program:
    """Eliminate dead forward-JVP branches anchored solely by AD ``_zero_like`` adds.

    ``ad_program._zero_like(x)`` represents a zero tensor as
    ``add(x, x, coefficients=(0, 0))``; because the general DFT optimizer keeps
    zero-coefficient add terms for domain checks, dead tangent subgraphs (such
    as duplicate JVP ``runtime_indexed_scatter_add`` and ``matmul`` chains)
    would otherwise stay live inside compiled MLIP programs.

    This pass originates zero-markers *exclusively* from ``add`` terms with
    exact ``(0, 1)`` coefficients (leaving intentional dynamic-axis anchors like
    ``x * 0.0`` untouched), drops zero-coefficient add terms, propagates those
    AD-zeros through linear/shape ops, and rebuilds the reachable DAG.
    """
    repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    is_ad_zero: set[tensor_ir.Node] = set()

    def _make_zero(spec: TensorSpec) -> tensor_ir.Node:
        sc = tensor_ir.constant(
            Fraction(0),
            TensorSpec(
                dtype=spec.dtype,
                representation=spec.representation,
                role="constant",
            ),
        )
        return sc if not spec.indices else tensor_ir.broadcast(sc, spec.indices, ())

    for node in program.nodes:
        new_in = tuple(repl[ch] for ch in node.inputs)
        op = node.op
        if op == "add":
            coeffs = node.attrs["coefficients"]
            kept_in: list[tensor_ir.Node] = []
            kept_cf: list[Fraction] = []
            for ch, cf in zip(new_in, coeffs, strict=True):
                if cf == (0, 1) or ch in is_ad_zero:
                    continue
                kept_in.append(ch)
                kept_cf.append(Fraction(*cf))
            if not kept_in:
                z = _make_zero(node.spec)
                repl[node] = z
                is_ad_zero.add(z)
                continue
            if len(kept_in) == 1 and kept_cf[0] == 1:
                repl[node] = kept_in[0]
                continue
            if len(kept_in) != len(new_in):
                updated = tensor_ir.add(*kept_in, coefficients=tuple(kept_cf))
                repl[node] = updated
                continue
        elif (
            op
            in (
                "reduce",
                "reshape",
                "broadcast",
                "transpose",
                "slice",
                "gather",
                "indexed_gather",
                "scatter_add",
                "stop_gradient",
                "cast",
                "runtime_indexed_select",
                "runtime_indexed_scatter_add",
            )
            and new_in
            and new_in[0] in is_ad_zero
        ) or (op in ("multiply", "einsum") and any(ch in is_ad_zero for ch in new_in)):
            z = _make_zero(node.spec)
            repl[node] = z
            is_ad_zero.add(z)
            continue

        if new_in == node.inputs:
            repl[node] = node
        else:
            spec = tensor_ir._infer(op, new_in, node.attrs, node.spec)
            repl[node] = tensor_ir.Node(op, new_in, spec, node.attributes)

    new_outs = {name: repl[nd] for name, nd in program.outputs.items()}
    return Program(new_outs)


def fold_static_weight_subgraphs(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
) -> tuple[Program, dict[str, np.ndarray]]:
    """Compile-time fold maximal subgraphs depending solely on static constants & weights.

    Eliminates runtime re-evaluation of static embedding/FiLM/type-pair tables
    (e.g. ``type_embedding``, ``pair_film``, stripped pair tables) across ALL
    models without any model-specific frontend precomputation.
    """
    feeds_out = dict(weight_feeds)
    weight_names = set(feeds_out.keys())

    static_nodes: set[tensor_ir.Node] = set()
    has_weight_ancestor: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if nd.op == "constant":
            static_nodes.add(nd)
        elif nd.op == "input":
            if nd.attrs["name"] in weight_names:
                static_nodes.add(nd)
                has_weight_ancestor.add(nd)
        elif nd.op == "broadcast":
            # Never fold broadcast into a static weight: downstream dynamic
            # shape propagation may upgrade a broadcast-created axis to N/E.
            continue
        elif nd.op in ("gather", "indexed_gather") and (
            (positions := nd.attrs.get("positions", ()))
            and len(positions) > 1
            and all(p == positions[0] for p in positions)
        ):
            # Never fold uniform-position gathers: dynamic shape propagation
            # promotes uniform-position gathers (e.g. taking index 0 N times)
            # to dynamically-sized broadcast axes.
            continue
        elif nd.inputs and all(ch in static_nodes for ch in nd.inputs):
            static_nodes.add(nd)
            if any(ch in has_weight_ancestor for ch in nd.inputs):
                has_weight_ancestor.add(nd)

    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in program.nodes
    }
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    out_set = set(program.outputs.values())

    boundaries: list[tensor_ir.Node] = []
    for nd in program.nodes:
        if (
            nd not in static_nodes
            or nd not in has_weight_ancestor
            or nd.op in ("input", "constant", "broadcast")
        ):
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if nd in out_set or any(c not in static_nodes for c in consumers[nd]):
            boundaries.append(nd)

    if not boundaries:
        return program, feeds_out

    sub_outs = {f"_sf_{i}": nd for i, nd in enumerate(boundaries)}
    sub_prog = Program(sub_outs)
    sub_in_names = {nd.attrs["name"] for nd in sub_prog.nodes if nd.op == "input"}
    sub_feeds = {k: feeds_out[k] for k in sub_in_names if k in feeds_out}
    eval_res = execute(sub_prog, sub_feeds).outputs

    repl_map: dict[tensor_ir.Node, tensor_ir.Node] = {}
    used_names = set(feeds_out.keys())
    next_id = 0
    for i, nd in enumerate(boundaries):
        arr = np.asarray(eval_res[f"_sf_{i}"], dtype=np.dtype(nd.spec.dtype))
        if arr.ndim > 0:
            arr = np.ascontiguousarray(arr)
        else:
            arr = arr.reshape(())
        while f"w_folded_{next_id}" in used_names:
            next_id += 1
        wname = f"w_folded_{next_id}"
        used_names.add(wname)
        next_id += 1
        feeds_out[wname] = arr
        new_spec = TensorSpec(
            nd.spec.indices,
            dtype=nd.spec.dtype,
            representation=nd.spec.representation,
            role="input",
            differentiable=False,
        )
        repl_map[nd] = tensor_ir.input_tensor(wname, new_spec)

    rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
    for nd in program.nodes:
        if nd in repl_map:
            rebuilt[nd] = repl_map[nd]
            continue
        new_in = tuple(rebuilt[ch] for ch in nd.inputs)
        if new_in == nd.inputs:
            rebuilt[nd] = nd
        else:
            spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
            rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)

    folded_prog = optimize(
        Program({name: rebuilt[nd] for name, nd in program.outputs.items()})
    )
    live_in = {nd.attrs["name"] for nd in folded_prog.nodes if nd.op == "input"}
    feeds_live = {k: v for k, v in feeds_out.items() if k in live_in}
    return folded_prog, feeds_live


def auto_tabulate_1d_radial_subgraphs(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    rcut: float,
    spline_step: float = 0.01,
    edge_vec_name: str = "edge_vec",
    lower_eval_eps: float = 1e-6,
) -> tuple[Program, dict[str, np.ndarray]]:
    """Model-agnostic TensorIR pass tabulating pure 1D radial trunks into ``cubic_spline_1d``.

    Detects the scalar distance node ``r = sqrt(sum(edge_vec^2) [+ eps])`` and
    its maximal pure-1D downstream subgraph (depending solely on ``r`` and
    static constants/weights), computes exact values and TensorIR forward-mode
    derivatives ``dy/dr`` on ``[0, rcut]`` with spacing ``spline_step``, and
    replaces all boundary outputs with slices of a single ``cubic_spline_1d``.
    """
    if rcut <= 0.0 or spline_step <= 0.0:
        return program, dict(weight_feeds)

    edge_vec_node = next(
        (
            nd
            for nd in program.nodes
            if nd.op == "input" and nd.attrs["name"] == edge_vec_name
        ),
        None,
    )
    if edge_vec_node is None or len(edge_vec_node.spec.indices) != 2:
        return program, dict(weight_feeds)
    e_space = edge_vec_node.spec.indices[0].space
    e_ext = int(edge_vec_node.spec.shape[0])

    r_node: tensor_ir.Node | None = None
    sq_nodes: set[tensor_ir.Node] = set()
    sum_sq_nodes: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if (
            nd.op == "multiply"
            and len(nd.inputs) == 2
            and nd.inputs[0] == edge_vec_node
            and nd.inputs[1] == edge_vec_node
        ) or (
            nd.op == "pow"
            and len(nd.inputs) == 1
            and nd.inputs[0] == edge_vec_node
            and nd.attrs.get("exponent") == (2, 1)
        ):
            sq_nodes.add(nd)
        elif (
            nd.op == "reduce"
            and nd.attrs.get("op", "sum") == "sum"
            and nd.inputs
            and nd.inputs[0] in sq_nodes
            and nd.spec.shape in ((e_ext,), (e_ext, 1))
        ) or (
            nd.op in ("add", "reshape", "maximum", "where", "cast")
            and nd.spec.shape in ((e_ext,), (e_ext, 1))
            and any(ch in sum_sq_nodes for ch in nd.inputs)
            and all(
                ch in sum_sq_nodes or ch.op in ("constant", "broadcast")
                for ch in nd.inputs
            )
        ):
            sum_sq_nodes.add(nd)
        elif (
            nd.op in ("sqrt", "pow")
            and nd.inputs
            and nd.inputs[0] in sum_sq_nodes
            and nd.spec.shape in ((e_ext,), (e_ext, 1))
            and (nd.op == "sqrt" or nd.attrs.get("exponent") == (1, 2))
        ):
            r_node = nd
            break

    if r_node is None or r_node.spec.dtype not in ("float32", "float64"):
        return program, dict(weight_feeds)

    r_dtype = r_node.spec.dtype
    weight_names = set(weight_feeds.keys())
    static_nodes: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if (
            nd.op == "constant"
            or (nd.op == "input" and nd.attrs["name"] in weight_names)
            or (nd.inputs and all(ch in static_nodes for ch in nd.inputs))
        ):
            static_nodes.add(nd)

    forbidden_ops = {
        "input",
        "constant",
        "scatter_add",
        "scatter_max",
        "runtime_take",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
        "cubic_spline_1d",
    }

    pure_1d: set[tensor_ir.Node] = {r_node}
    trivial_from_r: set[tensor_ir.Node] = {r_node}
    has_heavy_op: set[tensor_ir.Node] = set()
    heavy_ops = {"einsum", "exp", "sin", "cos", "tanh", "log", "pow"}

    for nd in program.nodes:
        if nd == r_node or nd.op in forbidden_ops or not nd.inputs:
            continue
        if not all(ch in pure_1d or ch in static_nodes for ch in nd.inputs):
            continue
        if not any(ch in pure_1d for ch in nd.inputs):
            continue
        if not nd.spec.indices or nd.spec.indices[0].space != e_space:
            continue
        if any(idx.space == e_space for idx in nd.spec.indices[1:]):
            continue
        pure_1d.add(nd)
        if nd.op in ("reshape", "broadcast", "slice", "cast", "stop_gradient") and all(
            ch in trivial_from_r or ch in static_nodes for ch in nd.inputs
        ):
            trivial_from_r.add(nd)
        if nd.op in heavy_ops or any(ch in has_heavy_op for ch in nd.inputs):
            has_heavy_op.add(nd)

    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in program.nodes
    }
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    out_set = set(program.outputs.values())

    boundaries: list[tensor_ir.Node] = []
    for nd in program.nodes:
        if nd not in pure_1d or nd in trivial_from_r or nd not in has_heavy_op:
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if nd in out_set or any(c not in pure_1d for c in consumers[nd]):
            boundaries.append(nd)

    if not boundaries:
        return program, dict(weight_feeds)

    n_int = max(1, math.ceil(rcut / spline_step)) + 1
    upper = n_int * spline_step
    step_frac = Fraction(upper).limit_denominator(10_000_000) / n_int
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_int + 1
    knots = np.linspace(0.0, n_int * h, n_knots, dtype=np.float64)
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_eval_eps))

    g_space = ns._generic_space(n_knots)
    r_grid_idx = Index(r_node.spec.indices[0].name, g_space)
    r_grid_spec = TensorSpec(
        (r_grid_idx, *r_node.spec.indices[1:]),
        dtype=r_dtype,
        role="parameter",
        differentiable=True,
    )
    r_grid_in = tensor_ir.input_tensor("_tab_r", r_grid_spec)

    def _remap_spec(sp: TensorSpec) -> TensorSpec:
        if sp.indices and sp.indices[0].space == e_space:
            new_idxs = (Index(sp.indices[0].name, g_space), *sp.indices[1:])
        else:
            new_idxs = sp.indices
        return TensorSpec(
            new_idxs,
            dtype=sp.dtype,
            representation=sp.representation,
            role=sp.role,
            differentiable=sp.differentiable,
        )

    def _clone_remapped(
        nd: tensor_ir.Node, new_in: tuple[tensor_ir.Node, ...]
    ) -> tensor_ir.Node:
        remapped_spec = _remap_spec(nd.spec)
        if nd.op == "constant":
            return tensor_ir.constant(nd.attrs["value"], remapped_spec)
        attrs = nd.attributes
        if nd.op == "slice":
            rngs = nd.attrs.get("ranges")
            if rngs and len(rngs) > 0 and rngs[0] == (0, e_ext):
                new_rngs = ((0, n_knots), *rngs[1:])
                attrs = tuple((k, new_rngs if k == "ranges" else v) for k, v in attrs)
        inferred = tensor_ir._infer(nd.op, new_in, dict(attrs), remapped_spec)
        return tensor_ir.Node(nd.op, new_in, inferred, attrs)

    clone_map: dict[tensor_ir.Node, tensor_ir.Node] = {r_node: r_grid_in}
    for nd in program.nodes:
        if nd == r_node:
            continue
        if nd in static_nodes:
            has_remapped_in = any(clone_map.get(ch, ch) is not ch for ch in nd.inputs)
            is_edge_bc = (
                nd.op in ("broadcast", "constant")
                and nd.spec.indices
                and nd.spec.indices[0].space == e_space
                and not any(
                    ch.spec.indices and ch.spec.indices[0].space == e_space
                    for ch in nd.inputs
                )
            )
            if has_remapped_in or is_edge_bc:
                new_in = tuple(clone_map[ch] for ch in nd.inputs)
                clone_map[nd] = _clone_remapped(nd, new_in)
            else:
                clone_map[nd] = nd
            continue
        if nd not in pure_1d:
            continue
        new_in = tuple(clone_map[ch] for ch in nd.inputs)
        clone_map[nd] = _clone_remapped(nd, new_in)

    flat_parts: list[tensor_ir.Node] = []
    part_widths: list[int] = []
    for bnd in boundaries:
        c_nd = clone_map[bnd]
        if c_nd.spec.dtype != r_dtype:
            c_nd = tensor_ir.cast(c_nd, r_dtype)
        width = math.prod(int(d) for d in bnd.spec.shape[1:])
        part_widths.append(width)
        flat_spec = TensorSpec(
            (Index("axis_0", g_space), Index("axis_1", ns._generic_space(width))),
            dtype=r_dtype,
            role=c_nd.spec.role,
            differentiable=c_nd.spec.differentiable,
        )
        flat_parts.append(
            c_nd
            if c_nd.spec.shape == (n_knots, width)
            else tensor_ir.reshape(c_nd, flat_spec.indices)
        )

    concat_out = (
        flat_parts[0]
        if len(flat_parts) == 1
        else tensor_ir.concat(
            tuple(flat_parts),
            axis=1,
            index=Index("axis_1", ns._generic_space(sum(part_widths))),
        )
    )
    sub_primal = optimize(Program({"y": concat_out}))
    try:
        jvp = ad_program.linearize(
            sub_primal,
            ("_tab_r",),
            outputs=("y",),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        d_r_name = f"{ad_program.TANGENT_PREFIX}_tab_r"
        d_y_name = f"{ad_program.TANGENT_PREFIX}y"
        np_dt = np.dtype(r_dtype)
        r_feed = knots.astype(np_dt).reshape(r_grid_spec.shape)
        dr_feed = np.ones(r_grid_spec.shape, dtype=np_dt)
        jvp_in = {nd.attrs["name"] for nd in jvp.program.nodes if nd.op == "input"}
        primal_in = {nd.attrs["name"] for nd in sub_primal.nodes if nd.op == "input"}
        feeds_jvp: dict[str, np.ndarray] = {"_tab_r": r_feed, d_r_name: dr_feed}
        feeds_p: dict[str, np.ndarray] = {"_tab_r": r_feed}
        for k, v in weight_feeds.items():
            if k in jvp_in:
                feeds_jvp[k] = v
            if k in primal_in:
                feeds_p[k] = v
        y_vals = np.asarray(execute(sub_primal, feeds_p).outputs["y"], dtype=np.float64)
        dy_vals = np.asarray(
            execute(jvp.program, feeds_jvp).outputs[d_y_name], dtype=np.float64
        )
    except (KeyError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return program, dict(weight_feeds)

    if not (np.all(np.isfinite(y_vals)) and np.all(np.isfinite(dy_vals))):
        return program, dict(weight_feeds)

    y0, y1 = y_vals[:-1], y_vals[1:]
    dy0, dy1 = dy_vals[:-1], dy_vals[1:]
    a0 = y0
    a1 = h * dy0
    a2 = 3.0 * (y1 - y0) - h * (2.0 * dy0 + dy1)
    a3 = 2.0 * (y0 - y1) + h * (dy0 + dy1)
    coeffs = np.ascontiguousarray(
        np.stack((a0, a1, a2, a3), axis=-1).astype(np.dtype(r_dtype), copy=False)
    )

    feeds_out = dict(weight_feeds)
    spl_name = "w_auto_rad_spline"
    idx_suffix = 0
    while spl_name in feeds_out:
        idx_suffix += 1
        spl_name = f"w_auto_rad_spline_{idx_suffix}"
    feeds_out[spl_name] = coeffs

    w_spl = tensor_ir.input_tensor(
        spl_name,
        TensorSpec(
            ns._generic_indices(tuple(int(d) for d in coeffs.shape)),
            dtype=r_dtype,
            role="input",
            differentiable=False,
        ),
    )
    r_1d = (
        r_node
        if len(r_node.spec.indices) == 1
        else tensor_ir.reshape(r_node, (r_node.spec.indices[0],))
    )
    spl_node = tensor_ir.cubic_spline_1d(
        r_1d, w_spl, Fraction(0), inv_step_frac, deriv=0
    )

    repl_bnd: dict[tensor_ir.Node, tensor_ir.Node] = {}
    off = 0
    for bnd, w_i in zip(boundaries, part_widths, strict=True):
        if len(boundaries) == 1:
            sl = spl_node
        else:
            sl = tensor_ir.slice_tensor(spl_node, ((0, e_ext), (off, off + w_i)))
        off += w_i
        if sl.spec.shape != bnd.spec.shape:
            sl = tensor_ir.reshape(sl, bnd.spec.indices)
        if sl.spec.dtype != bnd.spec.dtype:
            sl = tensor_ir.cast(sl, bnd.spec.dtype)
        repl_bnd[bnd] = sl

    rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
    for nd in program.nodes:
        if nd in repl_bnd:
            rebuilt[nd] = repl_bnd[nd]
            continue
        new_in = tuple(rebuilt[ch] for ch in nd.inputs)
        if new_in == nd.inputs:
            rebuilt[nd] = nd
        else:
            spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
            rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)

    tab_prog = optimize(
        Program({name: rebuilt[nd] for name, nd in program.outputs.items()})
    )
    live_in = {nd.attrs["name"] for nd in tab_prog.nodes if nd.op == "input"}
    feeds_live = {k: v for k, v in feeds_out.items() if k in live_in}
    return tab_prog, feeds_live


def build_edge_energy_and_grad_program(
    energy_node: SymbolicArray,
    *,
    atom_energy_node: SymbolicArray | None = None,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
    auto_tabulate_radial_rcut: float | None = None,
    auto_tabulate_spline_step: float = 0.01,
) -> TracedMlipProgram:
    """Apply TensorIR reverse-mode AD to derive exact ``dE/d(edge_vec)`` for periodic MD.

    For any local graph potential whose energy is a function of directed edge
    vectors ``r_ij = R_j - R_i``, ``edge_grad = dE/dr_ij`` directly yields:
    - conservative forces ``F_i += +edge_grad[e]`` (dst) and ``F_j -= edge_grad[e]`` (src);
    - exact periodic virial ``W_ab = -sum_e r_ij[e, a] * edge_grad[e, b]``.
    """
    primal_outs: dict[str, tensor_ir.Node] = {"energy": energy_node.node}
    if atom_energy_node is not None:
        primal_outs["atom_energy"] = atom_energy_node.node
    primal = Program(primal_outs)
    cur_weights: dict[str, np.ndarray] = dict(weight_feeds)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(primal, cur_weights)
    if auto_tabulate_radial_rcut is not None:
        primal, cur_weights = auto_tabulate_1d_radial_subgraphs(
            primal,
            cur_weights,
            rcut=float(auto_tabulate_radial_rcut),
            spline_step=float(auto_tabulate_spline_step),
            edge_vec_name=edge_vec_name,
        )
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(edge_vec_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == edge_vec_name
    )
    seed_name = next(iter(reverse.input_map))
    edge_grad = rev_prog.outputs[grad_out_name]
    # Anchor constant/broadcast-only edge gradients (e.g. linear energy = sum(edge_vec))
    # to the dynamic edge_vec input so symbolic shape propagation binds edge_grad to "E".
    edge_vec_node = rev_inputs.get(edge_vec_name)
    if edge_vec_node is not None and dynamic_axes.get(edge_vec_name):

        def _is_bc_or_const(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(_is_bc_or_const(ch) for ch in nd.inputs)
            return False

        if _is_bc_or_const(edge_grad):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=edge_vec_node.spec.dtype, role="constant"),
                ),
                edge_vec_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(edge_vec_node), zero_c),
                zero_c,
            )
            edge_grad = tensor_ir.add(edge_grad, zero_anchor)
    out_map: dict[str, tensor_ir.Node] = {
        "energy": rebuilt_primal.outputs["energy"],
        "edge_grad": edge_grad,
    }
    if atom_energy_node is not None:
        out_map["atom_energy"] = rebuilt_primal.outputs["atom_energy"]
    combined = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(
                    dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, edge_grad))
                ),
            )
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in cur_weights.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_inputs
    }
    live_syms: set[str] = set(idx_targets.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            live_syms.add(spec_sym if isinstance(spec_sym, str) else spec_sym[0])
    sym_order_live = tuple(s for s in symbol_order if s in live_syms)
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=sym_order_live,
        seed_input_name=seed_name,
        index_target_symbols=idx_targets,
    )


def build_dense_nlist_energy_and_grad_program(
    energy_node: SymbolicArray,
    *,
    atom_energy_node: SymbolicArray | None = None,
    coords_name: str = "extended_coord",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
) -> TracedMlipProgram:
    """Derive exact ``dE/d(extended_coord)`` for any dense-``nlist`` MLIP.

    Differentiating with respect to unwrapped local + periodic-ghost coordinates
    ``extended_coord[0..nall)`` yields both conservative forces ``F = -coord_grad``
    and the exact periodic virial ``W_ab = sum_{k < nall} x_{k,a} * F_{k,b}``.
    """
    primal_outs: dict[str, tensor_ir.Node] = {"energy": energy_node.node}
    if atom_energy_node is not None:
        primal_outs["atom_energy"] = atom_energy_node.node
    primal = Program(primal_outs)
    cur_weights: dict[str, np.ndarray] = dict(weight_feeds)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(primal, cur_weights)
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(coords_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == coords_name
    )
    seed_name = next(iter(reverse.input_map))
    coord_grad = rev_prog.outputs[grad_out_name]
    out_map: dict[str, tensor_ir.Node] = {
        "energy": rebuilt_primal.outputs["energy"],
        "coord_grad": coord_grad,
    }
    if atom_energy_node is not None:
        out_map["atom_energy"] = rebuilt_primal.outputs["atom_energy"]
    combined = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(
                    dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, coord_grad))
                ),
            )
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in cur_weights.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_inputs
    }
    live_syms: set[str] = set(idx_targets.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            live_syms.add(spec_sym if isinstance(spec_sym, str) else spec_sym[0])
    sym_order_live = tuple(s for s in symbol_order if s in live_syms)
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=sym_order_live,
        seed_input_name=seed_name,
        index_target_symbols=idx_targets,
    )
