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
    *,
    exclude_names: typing.Iterable[str] = (),
) -> tuple[Program, dict[str, np.ndarray]]:
    """Compile-time fold maximal subgraphs depending solely on static constants & weights.

    Eliminates runtime re-evaluation of static embedding/FiLM/type-pair tables
    (e.g. ``type_embedding``, ``pair_film``, stripped pair tables) across ALL
    models without any model-specific frontend precomputation.

    Inputs named in ``exclude_names`` or marked ``differentiable=True`` (and
    any subgraph that transitively depends on them) are treated as dynamic
    runtime inputs and are never folded.
    """
    feeds_out = dict(weight_feeds)
    excluded = frozenset(exclude_names)
    weight_names = set(feeds_out.keys()) - excluded

    static_nodes: set[tensor_ir.Node] = set()
    has_weight_ancestor: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if nd.op == "constant":
            static_nodes.add(nd)
        elif nd.op == "input":
            if nd.attrs["name"] in weight_names and not nd.spec.differentiable:
                static_nodes.add(nd)
                has_weight_ancestor.add(nd)
        elif nd.op == "broadcast":
            # Never fold broadcast into a static weight: downstream dynamic
            # shape propagation may upgrade a broadcast-created axis to N/E.
            continue
        elif nd.op in ("gather", "indexed_gather") and (
            (positions := nd.attrs.get("positions", ()))
            and (
                (len(positions) > 1 and all(p == positions[0] for p in positions))
                or (
                    len(positions) > len(set(positions))
                    and nd.spec.size * nd.spec.itemsize > 65536
                )
            )
        ):
            # Never fold uniform-position gathers (dynamic shape propagation
            # promotes them to broadcast axes) or large repeated-index gathers
            # (which would duplicate static weights by 4x-49x in weights.bin
            # instead of lowering via run-grouped cuBLAS GEMMs).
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
    retained_est = sum(
        n.spec.size * n.spec.itemsize for n in sub_prog.live_nodes
    ) + sum(n.spec.size * n.spec.itemsize for n in sub_prog.outputs.values())
    if retained_est <= 256 * 1024 * 1024:
        eval_res = execute(sub_prog, sub_feeds).outputs
    else:
        # Large multi-million-parameter models can exceed the default 256 MiB
        # single-pass retained-byte cap when all folded weights are held live
        # simultaneously. Evaluate each boundary independently so intermediate
        # buffers are released immediately between folded weight tensors.
        eval_res = {}
        for i, nd in enumerate(boundaries):
            one_prog = Program({"_sf": nd})
            one_in = {n.attrs["name"] for n in one_prog.nodes if n.op == "input"}
            one_feeds = {k: feeds_out[k] for k in one_in if k in feeds_out}
            one_bytes = sum(
                n.spec.size * n.spec.itemsize for n in one_prog.live_nodes
            ) + (nd.spec.size * nd.spec.itemsize)
            eval_res[f"_sf_{i}"] = execute(
                one_prog,
                one_feeds,
                max_bytes=max(256 * 1024 * 1024, int(one_bytes) + 1024),
            ).outputs["_sf"]

    repl_map: dict[tensor_ir.Node, tensor_ir.Node] = {}
    used_names = (
        set(feeds_out.keys())
        | excluded
        | {nd.attrs["name"] for nd in program.nodes if nd.op == "input"}
    )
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


def _extract_positive_constant_scalar(
    nd: tensor_ir.Node,
    weight_feeds: typing.Mapping[str, np.ndarray] | None = None,
    *,
    exclude_names: typing.Iterable[str] = (),
) -> float | None:
    """Return the positive float value of a scalar/broadcast constant node, if any."""
    excluded = frozenset(exclude_names)
    cur = nd
    while cur.op in ("broadcast", "reshape", "cast", "stop_gradient") and cur.inputs:
        cur = cur.inputs[0]
    if cur.op == "constant":
        vals = cur.attrs.get("values")
        val = (
            vals[0]
            if isinstance(vals, tuple) and len(vals) == 1
            else cur.attrs.get("value")
        )
        if val is not None:
            try:
                if isinstance(val, tuple):
                    if len(val) != 2:
                        return None
                    fval = float(val[0]) / float(val[1])
                else:
                    fval = float(val)
                if math.isfinite(fval) and fval > 0.0:
                    return fval
            except (TypeError, ValueError, ZeroDivisionError):
                return None
    if (
        cur.op == "input"
        and not cur.spec.differentiable
        and weight_feeds is not None
        and cur.attrs["name"] in weight_feeds
        and cur.attrs["name"] not in excluded
    ):
        arr = np.asarray(weight_feeds[cur.attrs["name"]])
        if arr.size == 1:
            try:
                fval = float(arr.reshape(()).item())
                if math.isfinite(fval) and fval > 0.0:
                    return fval
            except (TypeError, ValueError):
                return None
    return None


def _tabulate_single_1d_root(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    root_node: tensor_ir.Node,
    e_space: typing.Any,
    e_ext: int,
    upper_bound: float,
    spline_step: float,
    lower_eval_eps: float,
    require_einsum: builtins.bool = False,
    exclude_names: typing.Iterable[str] = (),
) -> tuple[Program, dict[str, np.ndarray], builtins.bool]:
    """Tabulate the maximal pure-1D subgraph rooted at bounded scalar ``root_node``."""
    r_dtype = root_node.spec.dtype
    if r_dtype not in ("float32", "float64"):
        return program, dict(weight_feeds), False

    excluded = frozenset(exclude_names)
    weight_names = set(weight_feeds.keys()) - excluded
    static_nodes: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if (
            nd.op == "constant"
            or (
                nd.op == "input"
                and nd.attrs["name"] in weight_names
                and not nd.spec.differentiable
            )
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

    pure_1d: set[tensor_ir.Node] = {root_node}
    trivial_from_r: set[tensor_ir.Node] = {root_node}
    has_heavy_op: set[tensor_ir.Node] = set()
    has_einsum_op: set[tensor_ir.Node] = set()
    heavy_ops = {"einsum", "exp", "sin", "cos", "tanh", "log", "pow"}

    for nd in program.nodes:
        if nd == root_node or nd.op in forbidden_ops or not nd.inputs:
            continue
        if not all(ch in pure_1d or ch in static_nodes for ch in nd.inputs):
            continue
        if not any(ch in pure_1d for ch in nd.inputs):
            continue
        if not nd.spec.indices or int(nd.spec.shape[0]) != e_ext:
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
        if nd.op == "einsum" or any(ch in has_einsum_op for ch in nd.inputs):
            has_einsum_op.add(nd)

    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in program.nodes
    }
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    out_set = set(program.outputs.values())

    qualifying = has_einsum_op if require_einsum else has_heavy_op
    boundaries: list[tensor_ir.Node] = []
    for nd in program.nodes:
        if nd not in pure_1d or nd in trivial_from_r or nd not in qualifying:
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if nd in out_set or any(c not in pure_1d for c in consumers[nd]):
            boundaries.append(nd)

    if not boundaries:
        return program, dict(weight_feeds), False

    n_int = max(1, math.ceil(upper_bound / spline_step)) + 1
    upper = n_int * spline_step
    step_frac = Fraction(upper).limit_denominator(10_000_000) / n_int
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_int + 1
    knots = np.linspace(0.0, n_int * h, n_knots, dtype=np.float64)
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_eval_eps))

    g_space = ns._generic_space(n_knots)
    r_grid_idx = Index(root_node.spec.indices[0].name, g_space)
    r_grid_spec = TensorSpec(
        (r_grid_idx, *root_node.spec.indices[1:]),
        dtype=r_dtype,
        role="parameter",
        differentiable=True,
    )
    r_grid_in = tensor_ir.input_tensor("_tab_r", r_grid_spec)

    def _remap_spec(sp: TensorSpec) -> TensorSpec:
        if sp.indices and (sp.indices[0].space == e_space or int(sp.shape[0]) == e_ext):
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

    clone_map: dict[tensor_ir.Node, tensor_ir.Node] = {root_node: r_grid_in}
    for nd in program.nodes:
        if nd == root_node:
            continue
        if nd in static_nodes:
            has_remapped_in = any(clone_map.get(ch, ch) is not ch for ch in nd.inputs)
            is_edge_bc = (
                nd.op in ("broadcast", "constant")
                and nd.spec.indices
                and (
                    nd.spec.indices[0].space == e_space
                    or int(nd.spec.shape[0]) == e_ext
                )
                and not any(
                    ch.spec.indices
                    and (
                        ch.spec.indices[0].space == e_space
                        or int(ch.spec.shape[0]) == e_ext
                    )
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
        return program, dict(weight_feeds), False

    if not (np.all(np.isfinite(y_vals)) and np.all(np.isfinite(dy_vals))):
        return program, dict(weight_feeds), False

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
    used_names = (
        set(feeds_out.keys())
        | excluded
        | {nd.attrs["name"] for nd in program.nodes if nd.op == "input"}
    )
    spl_name = "w_auto_rad_spline"
    idx_suffix = 0
    while spl_name in used_names:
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
        root_node
        if len(root_node.spec.indices) == 1
        else tensor_ir.reshape(root_node, (root_node.spec.indices[0],))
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
        if sl.spec.indices != bnd.spec.indices:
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
    return tab_prog, feeds_live, True


def auto_tabulate_1d_radial_subgraphs(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    rcut: float,
    spline_step: float = 0.01,
    edge_vec_name: str = "edge_vec",
    lower_eval_eps: float = 1e-6,
    exclude_names: typing.Iterable[str] = (),
) -> tuple[Program, dict[str, np.ndarray]]:
    """Model-agnostic TensorIR pass tabulating bounded 1D radial trunks into ``cubic_spline_1d``.

    Detects:
    1. The scalar distance ``r = sqrt(sum(edge_vec^2) [+ eps])`` on ``[0, rcut]``.
    2. Piecewise-clamped distance nodes derived from ``r`` (e.g. ``maximum(r, floor)``
       or ``where(r < floor, floor, r)`` with ``floor <= rcut``) feeding 1D MLPs
       on ``[0, rcut]``.
    3. Rational-compressed nonnegative edge coordinates ``s = u / (c + u)``
       (``c > 0``, strictly bounded in ``[0, 1]``) feeding 1D MLPs.

    Computes exact values and TensorIR forward-mode derivatives ``dy/dx`` on the
    uniform grid and replaces each pure-1D boundary with slices of a
    ``cubic_spline_1d`` node.

    Inputs named in ``exclude_names`` or marked ``differentiable=True`` (and
    any subgraph depending on them) are treated as dynamic runtime inputs and
    are never baked into static spline tables or constant scalar denominators.
    """
    if rcut <= 0.0 or spline_step <= 0.0:
        return program, dict(weight_feeds)

    def _find_edge_and_r(
        prog: Program,
    ) -> tuple[tensor_ir.Node | None, typing.Any, int, list[tensor_ir.Node]]:
        ev = next(
            (
                nd
                for nd in prog.nodes
                if nd.op == "input" and nd.attrs["name"] == edge_vec_name
            ),
            None,
        )
        if ev is None or len(ev.spec.indices) != 2:
            return None, None, 0, []
        es = ev.spec.indices[0].space
        ee = int(ev.spec.shape[0])
        r_nodes_found: list[tensor_ir.Node] = []
        sq: set[tensor_ir.Node] = set()
        ssq: set[tensor_ir.Node] = set()
        for nd in prog.nodes:
            if (
                nd.op == "multiply"
                and len(nd.inputs) == 2
                and nd.inputs[0] == ev
                and nd.inputs[1] == ev
            ) or (
                nd.op == "pow"
                and len(nd.inputs) == 1
                and nd.inputs[0] == ev
                and nd.attrs.get("exponent") == (2, 1)
            ):
                sq.add(nd)
            elif (
                nd.op == "reduce"
                and nd.attrs.get("op", "sum") == "sum"
                and nd.inputs
                and nd.inputs[0] in sq
                and nd.spec.shape in ((ee,), (ee, 1))
            ) or (
                nd.op in ("add", "reshape", "maximum", "where", "cast")
                and nd.spec.shape in ((ee,), (ee, 1))
                and any(ch in ssq for ch in nd.inputs)
                and all(
                    ch in ssq or ch.op in ("constant", "broadcast") for ch in nd.inputs
                )
            ):
                ssq.add(nd)
            elif (
                nd.op in ("sqrt", "pow")
                and nd.inputs
                and nd.inputs[0] in ssq
                and nd.spec.shape in ((ee,), (ee, 1))
                and (nd.op == "sqrt" or nd.attrs.get("exponent") == (1, 2))
            ):
                r_nodes_found.append(nd)
        return ev, es, ee, r_nodes_found

    cur_prog = program
    cur_feeds = dict(weight_feeds)
    excluded = frozenset(exclude_names)
    _, e_space, e_ext, r_nodes = _find_edge_and_r(cur_prog)
    if not r_nodes:
        return cur_prog, cur_feeds

    # 1. Primary distance roots r in [0, rcut].
    for r_idx in range(len(r_nodes)):
        _, e_space, e_ext, cur_rs = _find_edge_and_r(cur_prog)
        if r_idx >= len(cur_rs):
            break
        cur_prog, cur_feeds, _ = _tabulate_single_1d_root(
            cur_prog,
            cur_feeds,
            root_node=cur_rs[r_idx],
            e_space=e_space,
            e_ext=e_ext,
            upper_bound=float(rcut),
            spline_step=float(spline_step),
            lower_eval_eps=float(lower_eval_eps),
            require_einsum=False,
            exclude_names=excluded,
        )

    # 2. Bounded derived 1D scalar roots (clamped distance in [0, rcut], and
    #    rational-compressed coordinates s = u / (c + u) in [0, 1]) feeding MLPs.
    for _pass in range(4):
        _, e_space, e_ext, cur_rs = _find_edge_and_r(cur_prog)
        if not cur_rs:
            break
        r_views: set[tensor_ir.Node] = set(cur_rs)
        for nd in cur_prog.nodes:
            if (
                nd.op in ("reshape", "cast", "stop_gradient")
                and len(nd.inputs) == 1
                and nd.inputs[0] in r_views
                and nd.spec.shape in ((e_ext,), (e_ext, 1))
            ):
                r_views.add(nd)

        # Find candidate derived bounded roots.
        candidates: list[tuple[tensor_ir.Node, float, float]] = []
        for nd in cur_prog.nodes:
            if (
                nd.spec.dtype not in ("float32", "float64")
                or nd.spec.shape not in ((e_ext,), (e_ext, 1))
                or not nd.spec.indices
            ):
                continue
            # (a) Clamped distance: maximum(r, floor) or where(r >= floor, r, smooth_floor)
            #     bounded in [0, rcut].
            if nd.op in ("maximum", "where") and any(ch in r_views for ch in nd.inputs):
                candidates.append((nd, float(rcut), float(spline_step)))
            # (b) Rational-compressed coordinate: s = u / (c + u) in [0, 1]
            #     where c > 0 is a positive constant.
            elif nd.op == "divide" and len(nd.inputs) == 2:
                num_nd, den_nd = nd.inputs
                if den_nd.op == "add" and len(den_nd.inputs) == 2:
                    coeffs_a = den_nd.attrs.get("coefficients", ((1, 1), (1, 1)))
                    if all(
                        (c == (1, 1))
                        or (isinstance(c, (int, Fraction)) and Fraction(c) == 1)
                        for c in coeffs_a
                    ):
                        c_other: float | None = None
                        if den_nd.inputs[0] == num_nd:
                            c_other = _extract_positive_constant_scalar(
                                den_nd.inputs[1], cur_feeds, exclude_names=excluded
                            )
                        elif den_nd.inputs[1] == num_nd:
                            c_other = _extract_positive_constant_scalar(
                                den_nd.inputs[0], cur_feeds, exclude_names=excluded
                            )
                        if c_other is not None:
                            s_step = min(float(spline_step), 1.0 / 512.0)
                            candidates.append((nd, 1.0, s_step))

        changed = False
        for cand_nd, cand_upper, cand_step in candidates:
            cur_prog, cur_feeds, did_tab = _tabulate_single_1d_root(
                cur_prog,
                cur_feeds,
                root_node=cand_nd,
                e_space=e_space,
                e_ext=e_ext,
                upper_bound=cand_upper,
                spline_step=cand_step,
                lower_eval_eps=0.0 if cand_upper <= 1.0 else float(lower_eval_eps),
                require_einsum=True,
                exclude_names=excluded,
            )
            if did_tab:
                changed = True
                break
        if not changed:
            break

    return cur_prog, cur_feeds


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


def build_edge_training_program(
    energy_node: SymbolicArray,
    *,
    trainable_param_names: typing.Sequence[str],
    dst_idx_node: SymbolicArray,
    src_idx_node: SymbolicArray,
    e_ref_node: SymbolicArray,
    f_ref_node: SymbolicArray,
    inv_n_node: SymbolicArray,
    w_e_node: SymbolicArray,
    w_f_node: SymbolicArray,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
) -> tuple[TracedMlipProgram, dict[str, str]]:
    """Build a single joint AOT energy+force+parameter-gradient training TensorIR program.

    Applies two-stage reverse-mode AD with full cross-stage CSE:
    1. First-order AD derives conservative ``edge_grad = dE/d(edge_vec)`` and
       scatters forces ``F_i = sum_{e: dst=i} edge_grad[e] - sum_{e: src=i} edge_grad[e]``.
    2. Constructs the weighted MSE energy+force loss
       ``L = w_e * ((E - e_ref) * inv_n)^2 + w_f * mean((F - f_ref)^2)``.
    3. Second-order AD differentiates ``L`` with respect to all live
       ``trainable_param_names``, sharing forward and first-order intermediates
       in one jointly optimized dynamic ``Program`` whose outputs are
       ``("loss", "energy", "forces", *grad_output_names)``.

    Trainable parameters vs. static ``weight_feeds``:
    - ``weight_feeds`` supplies frozen, non-trainable weights (for example,
      ``tracer.weights`` from :class:`ArrayApiTracer`).
    - Every name in ``trainable_param_names`` (and every subgraph transitively
      depending on it) is excluded from :func:`fold_static_weight_subgraphs`
      even when that name also appears in ``weight_feeds`` (e.g., holding an
      initial parameter value), while subgraphs depending solely on
      non-trainable ``weight_feeds`` and constants still fold when
      ``fold_static_weights=True``.
    - Declared trainable parameter names are also omitted from the returned
      ``TracedMlipProgram.weight_feeds`` so downstream CPU/CUDA/WebGPU
      emitters (:func:`compile_dynamic_program`, :func:`compile_and_load`)
      expose them as runtime-supplied inputs (``manifest["dynamic_inputs"]``)
      instead of baking initial values into ``weights.bin``, static
      FP16/BF16 weight caches, or load-time hoisted transforms.
    - Keep trainable parameter initial values and optimizer state in the
      caller's training loop and supply them in the runtime feed dictionary
      on each step (``{**traced.weight_feeds, **params, **batch}`` for the
      interpreter, or ``{**params, **batch}`` for compiled runners).

    Returns ``(traced_program, param_to_grad_output_name)``.
    """
    primal = Program({"energy": energy_node.node})
    trainable_set = frozenset(trainable_param_names)
    # Strip trainable parameters before static folding and omit them from the
    # returned static weight_feeds so neither static folding nor downstream
    # weight packing/caching can freeze or retain stale parameter values.
    frozen_weights: dict[str, np.ndarray] = {
        k: v for k, v in weight_feeds.items() if k not in trainable_set
    }
    cur_weights: dict[str, np.ndarray] = dict(frozen_weights)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(
            primal, cur_weights, exclude_names=trainable_set
        )

    vjp1 = transpose_program(
        primal,
        ("energy",),
        inputs=(edge_vec_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev1 = vjp1.program
    rev1_inputs = {nd.attrs["name"]: nd for nd in rev1.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev1_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev1_inputs
        },
    )
    eg_name = next(
        gen for gen, orig in vjp1.output_map.items() if orig == edge_vec_name
    )
    seed1_name = next(iter(vjp1.input_map))
    edge_grad_nd = rev1.outputs[eg_name]

    dst_nd = rev1_inputs.get(dst_idx_node.node.attrs["name"], dst_idx_node.node)
    src_nd = rev1_inputs.get(src_idx_node.node.attrs["name"], src_idx_node.node)
    f_ref_nd = f_ref_node.node
    loss_dtype = f_ref_nd.spec.dtype
    f_dst = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, dst_nd),), f_ref_nd.spec.indices
    )
    f_src = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, src_nd),), f_ref_nd.spec.indices
    )
    forces_nd = tensor_ir.add(f_dst, f_src, coefficients=(Fraction(1), Fraction(-1)))
    if forces_nd.spec.dtype != loss_dtype:
        forces_nd = tensor_ir.cast(forces_nd, loss_dtype)

    e_nd = rebuilt_primal.outputs["energy"]
    if e_nd.spec.dtype != loss_dtype:
        e_nd = tensor_ir.cast(e_nd, loss_dtype)

    e_diff = tensor_ir.add(
        e_nd, e_ref_node.node, coefficients=(Fraction(1), Fraction(-1))
    )
    e_per = tensor_ir.multiply(e_diff, inv_n_node.node)
    loss_e = tensor_ir.multiply(e_per, e_per)
    f_diff = tensor_ir.add(
        forces_nd, f_ref_nd, coefficients=(Fraction(1), Fraction(-1))
    )
    f_sq = tensor_ir.multiply(f_diff, f_diff)
    f_sum = tensor_ir.reduce_sum(f_sq, (0, 1))
    inv_3n = tensor_ir.add(inv_n_node.node, coefficients=(Fraction(1, 3),))
    loss_f = tensor_ir.multiply(f_sum, inv_3n)
    loss_nd = tensor_ir.add(
        tensor_ir.multiply(w_e_node.node, loss_e),
        tensor_ir.multiply(w_f_node.node, loss_f),
    )

    ef_loss_prog = optimize(
        _prune_ad_zero_branches(
            Program(
                {"loss": loss_nd, "energy": e_nd, "forces": forces_nd},
                tuple(
                    dict.fromkeys(
                        (
                            *rebuilt_primal.nodes,
                            *rev1.nodes,
                            f_dst,
                            f_src,
                            forces_nd,
                            e_nd,
                            e_diff,
                            e_per,
                            loss_e,
                            f_diff,
                            f_sq,
                            f_sum,
                            inv_3n,
                            loss_f,
                            loss_nd,
                        )
                    )
                ),
            )
        )
    )

    live_ef_in = {nd.attrs["name"] for nd in ef_loss_prog.nodes if nd.op == "input"}
    live_params = tuple(
        dict.fromkeys(p for p in trainable_param_names if p in live_ef_in)
    )
    live_pset = set(live_params)
    diff_repl = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in ef_loss_prog.nodes
        if nd.op == "input"
        and nd.attrs["name"] in live_pset
        and not nd.spec.differentiable
    }
    diff_ef_prog = (
        ad_program._rebuild(ef_loss_prog, diff_repl) if diff_repl else ef_loss_prog
    )
    vjp2 = transpose_program(
        diff_ef_prog,
        ("loss",),
        inputs=live_params,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev2 = vjp2.program
    rev2_inputs = {nd.attrs["name"]: nd for nd in rev2.nodes if nd.op == "input"}
    rebuilt_ef = ad_program._rebuild(
        diff_ef_prog,
        {
            nd: rev2_inputs[nd.attrs["name"]]
            for nd in diff_ef_prog.nodes
            if nd.op == "input" and nd.attrs["name"] in rev2_inputs
        },
    )
    seed2_name = next(iter(vjp2.input_map))
    out_map: dict[str, tensor_ir.Node] = {
        "loss": rebuilt_ef.outputs["loss"],
        "energy": rebuilt_ef.outputs["energy"],
        "forces": rebuilt_ef.outputs["forces"],
    }
    grad_map: dict[str, str] = {}
    for gen, orig in vjp2.output_map.items():
        gkey = f"g_{orig}"
        out_map[gkey] = rev2.outputs[gen]
        grad_map[orig] = gkey

    joint = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(dict.fromkeys((*rebuilt_ef.nodes, *rev2.nodes))),
            )
        )
    )
    live_joint = {nd.attrs["name"] for nd in joint.nodes if nd.op == "input"}
    feeds = {
        k: v
        for k, v in cur_weights.items()
        if k in live_joint and k not in trainable_set
    }
    if seed1_name in live_joint:
        feeds[seed1_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    if seed2_name in live_joint:
        feeds[seed2_name] = np.array(1.0, dtype=np.dtype(loss_dtype))
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_joint}
    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_joint
    }
    live_syms: set[str] = set(idx_targets.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            live_syms.add(spec_sym if isinstance(spec_sym, str) else spec_sym[0])
    sym_order_live = tuple(s for s in symbol_order if s in live_syms)
    return (
        TracedMlipProgram(
            program=joint,
            weight_feeds=feeds,
            dynamic_axes=dyn_live,
            symbol_order=sym_order_live,
            seed_input_name=seed2_name,
            index_target_symbols=idx_targets,
        ),
        grad_map,
    )
