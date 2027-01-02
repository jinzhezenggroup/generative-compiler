"""Small scalar FP64 C++ lowering for compiler-owned runtime kernels.

This backend is intentionally shape-zero-dimensional: it lowers an ordinary
TensorIR Program whose live values are all scalar float64 values into one
inline C++ function. Runtime loops/topology stay outside the generated
scientific expression.
"""

from __future__ import annotations

import re
import struct
import typing
from fractions import Fraction
from math import isfinite

from ...ir.ir import (
    BINARY_TRANSCENDENTALS,
    COMPARISONS,
    LOGICAL_OPS,
    TRANSCENDENTALS,
    Node,
)
from ...ir.program import Program, _topological
from ...opt.optimize import prepare_for_backend
from ..rational_power import emit_rational_power_statements

SCALAR_CPP_PRIMITIVES = frozenset(
    {
        "input",
        "constant",
        "stop_gradient",
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        *TRANSCENDENTALS,
        *BINARY_TRANSCENDENTALS,
    }
)
SCALAR_CPP_WHERE_PRIMITIVES = frozenset(
    {*SCALAR_CPP_PRIMITIVES, *COMPARISONS, *LOGICAL_OPS, "where"}
)
_CPP_COMPARISON_OPS: dict[str, str] = {
    "equal": "==",
    "not_equal": "!=",
    "greater": ">",
    "greater_equal": ">=",
    "less": "<",
    "less_equal": "<=",
}


def _literal(pair: typing.Any, *, as_float32: bool = False) -> str:
    value = float(Fraction(*pair))
    if not isfinite(value):
        raise ValueError("scalar C++ literal is not finite FP64")
    if as_float32:
        value = float(struct.unpack("!f", struct.pack("!f", value))[0])
        if not isfinite(value):
            raise ValueError("scalar C++ literal is not finite FP32")
        return value.hex() + "f"
    return value.hex()


def _identifier(name: str, label: str) -> str:
    if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_]\w*", name) is None:
        raise ValueError(f"{label} must be a C++ identifier")
    return name


def _binary_expression(op: str, left: str, right: str) -> str:
    """Shared native spelling for an existing binary scalar IR operation."""
    operator = {"multiply": "*", "divide": "/", "add": "+", "subtract": "-"}[op]
    return f"{left} {operator} {right}"


def _sqrt_expression(value: str, namespace: str = "std::") -> str:
    return f"{namespace}sqrt({value})"


def native_scalar_read(value: str, *, accessors: tuple[str, ...] = ()) -> str:
    """Admit a closed name/member/index read, optionally a declared accessor.

    Index expressions contain only integer literals or names joined by +, - or
    *. Calls, commas, assignments, nested reads and arbitrary C++ expressions
    are excluded. A method may explicitly bind a known pure one-index accessor;
    its argument must be one identifier, never consumer-provided arithmetic.
    This validates physical spelling, not the implementation of that accessor.
    """
    if not isinstance(accessors, tuple) or len(set(accessors)) != len(accessors):
        raise ValueError("native read accessors must be unique declared names")
    for accessor in accessors:
        _identifier(accessor, "native read accessor")
    identifier = r"[A-Za-z_]\w*"
    name = rf"{identifier}(?:(?:\.|::){identifier})*"
    atom = rf"(?:{name}|(?:0|[1-9][0-9]*)(?:u|U|ul|UL|ull|ULL)?)"
    index = rf"{atom}(?:\s*[+*-]\s*{atom})*"
    pattern = rf"(?P<name>{name})(?:\((?P<argument>{identifier})\))?(?:\[{index}\])*"
    match = re.fullmatch(pattern, value) if isinstance(value, str) else None
    if match is None or (
        match["argument"] is not None and match["name"] not in accessors
    ):
        raise ValueError(
            "native scalar read requires a declared name/member/index/accessor"
        )
    return value


def emit_scalar_cpp_statement(
    program: Program,
    *,
    bindings: typing.Mapping[str, str],
    target: str,
    form: str = "=",
    math_namespace: str = "std::",
    read_accessors: tuple[str, ...] = (),
) -> str:
    """Render one closed FP64 graph as a native assignment without temporaries.

    This is the existing scalar algebra's caller-owned-checks and ordered-native-
    sums execution contract. It deliberately admits only single-output trees of
    input/constant, binary unit signed sums, multiply, divide and sqrt. It neither
    adds checks nor promises unfused arithmetic: the enclosing translation unit
    retains its compiler contraction policy. Compound assignment requires the
    exact first operand to be the target input. Read bindings must be pure C++
    names/member/index reads or explicitly declared one-index accessors, never
    arithmetic supplied by the consumer. Targets cannot be accessor calls.

    It is a spelling/scheduling mode, not a second scalar graph or evaluator.
    Existing emit_scalar_cpp's default helper output is unchanged.
    """
    if not isinstance(program, Program) or len(program.outputs) != 1:
        raise ValueError("scalar statement requires one TensorIR output")
    if form not in ("=", "+=", "-=", "/=") or math_namespace not in ("", "std::"):
        raise ValueError("unsupported native scalar statement spelling")
    program = prepare_for_backend(program, "scalar", preserve_reduction_order=True)
    nodes = program.live_nodes
    if any(n.spec.shape or n.spec.dtype != "float64" for n in nodes):
        raise ValueError("scalar statement requires scalar float64 values")
    inputs = {n.attrs["name"] for n in nodes if n.op == "input"}
    if set(bindings) != inputs:
        raise ValueError("scalar statement bindings must name every input exactly")

    bound = {
        name: native_scalar_read(value, accessors=read_accessors)
        for name, value in bindings.items()
    }
    target = native_scalar_read(target)

    def expression(node: Node) -> tuple[str, int]:
        if node.op == "input":
            return bound[node.attrs["name"]], 4
        if node.op == "constant":
            return _literal(node.attrs["values"][0]), 4
        if node.op == "sqrt":
            return _sqrt_expression(expression(node.inputs[0])[0], math_namespace), 4
        if node.op not in ("add", "multiply", "divide"):
            raise ValueError("unsupported native scalar statement primitive")
        op = node.op
        if op == "add":
            coefficients = node.attrs["coefficients"]
            if len(node.inputs) != 2 or coefficients not in (
                ((1, 1), (1, 1)),
                ((1, 1), (-1, 1)),
            ):
                raise ValueError("native statement requires binary unit signed sum")
            op = "add" if coefficients[1] == (1, 1) else "subtract"
        precedence = 1 if op in ("add", "subtract") else 2
        left, lp = expression(node.inputs[0])
        right, rp = expression(node.inputs[1])
        if lp < precedence:
            left = f"({left})"
        # Equal-precedence right subtrees must retain the original grouping.
        if rp <= precedence:
            right = f"({right})"
        return _binary_expression(op, left, right), precedence

    root = next(iter(program.outputs.values()))
    if form != "=":
        expected = {
            "+=": ("add", ((1, 1), (1, 1))),
            "-=": ("add", ((1, 1), (-1, 1))),
            "/=": ("divide", None),
        }[form]
        if (
            root.op != expected[0]
            or len(root.inputs) != 2
            or (expected[1] is not None and root.attrs["coefficients"] != expected[1])
            or root.inputs[0].op != "input"
            or bound[root.inputs[0].attrs["name"]] != target
        ):
            raise ValueError("compound assignment requires its exact target seed")
        # Validate the complete tree even when the seed is implicit in spelling.
        expression(root)
        code = expression(root.inputs[1])[0]
    else:
        code = expression(root)[0]
    return f"{target} {form} {code};"


def _round_target_float(value: Fraction, scalar_type: str) -> float | None:
    """Round an exact rational to target IEEE-754 precision; return None on overflow/NaN."""
    try:
        fv = float(value)
    except OverflowError:
        return None
    if not isfinite(fv):
        return None
    if scalar_type == "float":
        try:
            fv = struct.unpack("=f", struct.pack("=f", fv))[0]
        except OverflowError:
            return None
        if not isfinite(fv):
            return None
    return fv


def _scalar_constant(node: typing.Any) -> Fraction | None:
    if node.op != "constant":
        return None
    values = node.attrs["values"]
    return Fraction(*values[0]) if len(values) == 1 else None


def _scaled_bilinear_helper(function_name: str, *, target: str = "cpp") -> str:
    helper = f"{function_name}_scaled_bilinear"
    qualifier = "__device__ __forceinline__" if target == "cuda" else "inline"
    ns = "" if target == "cuda" else "std::"
    return f"""{qualifier} bool {helper}(
    double a, double b, double c, double d, double e, double f,
    double& out) noexcept {{
  if (e == 0.0 || f == 0.0) return false;
  int ea, eb, ec, ed, ee, ef;
  const double ma = {ns}frexp(a, &ea), mb = {ns}frexp(b, &eb);
  const double mc = {ns}frexp(c, &ec), md = {ns}frexp(d, &ed);
  const double me = {ns}frexp(e, &ee), mf = {ns}frexp(f, &ef);
  double p = ma * mb, q = mc * md;
  double pe = {ns}fma(ma, mb, -p), qe = {ns}fma(mc, md, -q);
  const int ep = ea + eb, eq = ec + ed;
  const int exponent = p == 0.0 ? eq : (q == 0.0 ? ep : (ep > eq ? ep : eq));
  constexpr int limit = 110;
  const int dp = ep - exponent, dq = eq - exponent;
  if (dp < -limit) {{ p = 0.0; pe = 0.0; }}
  else {{ p = {ns}scalbn(p, dp); pe = {ns}scalbn(pe, dp); }}
  if (dq < -limit) {{ q = 0.0; qe = 0.0; }}
  else {{ q = {ns}scalbn(q, dq); qe = {ns}scalbn(qe, dq); }}
  const double difference = p - q;
  const double tail = difference - p;
  const double residual = (p - (difference - tail)) - (q + tail);
  const double numerator = difference + ((pe - qe) + residual);
  out = {ns}scalbn(numerator / (me * mf), exponent - ee - ef);
  return {ns}isfinite(out);
}}"""


def _schedule_min_register(
    nodes: tuple[Node, ...],
    output_nodes: set[Node],
    fused_products: set[Node],
    *,
    inline_constants: bool,
    resolve_fn: typing.Callable[[Node], Node] | None = None,
) -> tuple[Node, ...]:
    """Order scalar DAG nodes to minimize peak live SSA variables (register pressure).

    Uses a deterministic Sethi-Ullman / greedy live-set list scheduler:
    - Fused multiply nodes are treated as part of their single ``add`` consumer
      so the scheduler accounts for their operands' actual lifetime.
    - Constants (when ``inline_constants=True``) and inputs do not count as
      schedulable intermediate temporaries occupying dynamic registers.
    - Among ready nodes, prefers the node that maximizes ``freed_temporaries``
      (immediately retiring live values), breaking ties by smallest Sethi-Ullman
      subtree demand, then original canonical order.
    """
    node_set = set(nodes)
    canon_pos = {nd: i for i, nd in enumerate(nodes)}
    _res = (lambda x: x) if resolve_fn is None else resolve_fn

    # Effective dependencies of each emitted node (resolving aliases and hoisting
    # fused-product operands directly onto their owning add node).
    eff_deps: dict[Node, tuple[Node, ...]] = {}
    for nd in nodes:
        if nd in fused_products:
            continue
        deps: list[Node] = []
        for raw_ch in nd.inputs:
            ch = _res(raw_ch)
            if ch in fused_products:
                for raw_sub in ch.inputs:
                    sub = _res(raw_sub)
                    if sub in node_set:
                        deps.append(sub)
            elif ch in node_set:
                deps.append(ch)
        eff_deps[nd] = tuple(dict.fromkeys(deps))

    emitted_nodes = [nd for nd in nodes if nd not in fused_products]
    is_temp = {
        nd: (
            nd.op != "input"
            and not (
                inline_constants and nd.op == "constant" and nd not in output_nodes
            )
        )
        for nd in emitted_nodes
    }

    # Build consumer adjacency & remaining-use counts for emitted nodes.
    consumers: dict[Node, list[Node]] = {nd: [] for nd in emitted_nodes}
    in_degree: dict[Node, int] = {}
    rem_uses: dict[Node, int] = {nd: 0 for nd in emitted_nodes}
    for nd in emitted_nodes:
        nd_deps = eff_deps[nd]
        in_degree[nd] = len(nd_deps)
        for dep in nd_deps:
            consumers[dep].append(nd)
            rem_uses[dep] += 1
    for out_nd in output_nodes:
        if out_nd in rem_uses:
            rem_uses[out_nd] += 1

    # Bottom-up Sethi-Ullman register demand estimate (tree approximation on DAG).
    su_need: dict[Node, int] = {}
    for nd in emitted_nodes:
        dep_needs = sorted(
            (su_need[d] for d in eff_deps[nd] if is_temp[d]), reverse=True
        )
        if not dep_needs:
            su_need[nd] = 1 if is_temp[nd] else 0
        else:
            su_need[nd] = max(val + rank for rank, val in enumerate(dep_needs))

    ready: list[Node] = [nd for nd in emitted_nodes if in_degree[nd] == 0]
    scheduled: list[Node] = []
    live_temps: set[Node] = set()

    def _priority(nd: Node) -> tuple[int, int, int, int]:
        # Emit inputs and non-temp constants first so they never block real work.
        if not is_temp[nd]:
            return (0, 0, 0, canon_pos[nd])
        # Count how many currently live temporaries this node is the LAST consumer of.
        freed = sum(1 for d in eff_deps[nd] if d in live_temps and rem_uses[d] == 1)
        # Net change in live temporaries (lower is better): +1 for nd minus freed.
        delta_live = 1 - freed
        return (1, delta_live, su_need[nd], canon_pos[nd])

    while ready:
        best_idx = min(range(len(ready)), key=lambda idx: _priority(ready[idx]))
        nd = ready.pop(best_idx)
        scheduled.append(nd)
        for dep in eff_deps[nd]:
            rem_uses[dep] -= 1
            if rem_uses[dep] == 0:
                live_temps.discard(dep)
        if is_temp[nd] and rem_uses[nd] > 0:
            live_temps.add(nd)
        for child in consumers[nd]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                ready.append(child)

    assert len(scheduled) == len(emitted_nodes)
    return tuple(scheduled)


def measure_peak_live_vars(
    nodes: typing.Sequence[Node],
    output_nodes: typing.Iterable[Node],
    *,
    fused_products: typing.AbstractSet[Node] = frozenset(),
    inline_constants: bool = False,
) -> int:
    """Return the peak number of simultaneously live non-input SSA temporaries."""
    outs = set(output_nodes)
    emitted = [nd for nd in nodes if nd not in fused_products]
    emitted_set = set(emitted)
    is_temp = {
        nd: (
            nd.op != "input"
            and not (inline_constants and nd.op == "constant" and nd not in outs)
        )
        for nd in emitted
    }
    rem_uses: dict[Node, int] = {nd: 0 for nd in emitted}
    eff_deps: dict[Node, tuple[Node, ...]] = {}
    for nd in emitted:
        deps: list[Node] = []
        for ch in nd.inputs:
            if ch in fused_products:
                for sub in ch.inputs:
                    if sub in emitted_set:
                        deps.append(sub)
            elif ch in emitted_set:
                deps.append(ch)
        uniq = tuple(dict.fromkeys(deps))
        eff_deps[nd] = uniq
        for d in uniq:
            rem_uses[d] += 1
    for out_nd in outs:
        if out_nd in rem_uses:
            rem_uses[out_nd] += 1

    live: set[Node] = set()
    peak = 0
    for nd in emitted:
        if is_temp[nd] and rem_uses[nd] > 0:
            live.add(nd)
            peak = max(peak, len(live))
        for d in eff_deps[nd]:
            rem_uses[d] -= 1
            if rem_uses[d] == 0:
                live.discard(d)
    return peak


def emit_scalar_cpp(
    program: Program,
    *,
    function_name: str,
    input_order: typing.Iterable[str] | None = None,
    output_order: typing.Iterable[str] | None = None,
    direct_scaled_bilinear: bool = False,
    check_intermediates: bool = True,
    fused_accumulation: bool = False,
    caller_owned_checks: bool = False,
    ordered_native_sums: bool = False,
    output_dependency_order: bool = False,
    scalar_type: str = "double",
    target: str = "cpp",
    schedule: str | None = None,
    deduplicate_checks: bool = False,
    reciprocal_cse: bool = False,
    inline_constants: bool = False,
    prune_dead_locals: bool = False,
    rational_power_lowering: bool | None = None,
    fuse_sincos: bool = False,
    allow_where: bool = False,
) -> str:
    """Lower a scalar Program to one inline C++ or CUDA device function.

    scalar_type selects the arithmetic and parameter type, not the mathematical
    IR. Float lowering rounds inputs and constants before any arithmetic; its
    caller owns numerical qualification and any strict fallback. The robust
    scaled-bilinear helper remains double-only.

    target selects ``"cpp"`` (``inline bool`` + ``std::`` math) or ``"cuda"``
    (``__device__ __forceinline__ bool`` + CUDA device math intrinsics).

    direct_scaled_bilinear is an explicit admission for callers that have
    already proved bounded nonzero denominator domains. check_intermediates
    may likewise be disabled only for a bounded domain; inputs and published
    outputs remain finite-checked. Defaults retain the conservative behavior.
    fused_accumulation explicitly contracts single-use product addends with
    coefficient +/-1 into ``std::fma``/``fma``, retaining the addend order and
    finite result checks. It is opt-in because fused rounding is part of the
    caller contract.

    caller_owned_checks transfers all runtime finite/domain checks to the caller.
    Exceptional arithmetic and outputs are preserved, including zero times
    infinity and zero divided by zero; the returned bool is always true. This
    mode requires direct_scaled_bilinear for that primitive, whose robust helper
    otherwise owns its own checks. ordered_native_sums starts each sum with its
    first term and spells unit coefficients as identity/unary minus. This is an
    explicit signed-zero lowering contract rather than TensorIR's initial +0
    accumulator for the sums remaining after normal production preparation;
    constant-only folds retain TensorIR semantics. Neither option enables
    reassociation or FMA contraction.

    schedule controls SSA emission order: ``"canonical"`` (default),
    ``"output_dependency"`` (equivalent to ``output_dependency_order=True``), or
    ``"min_register"`` (Sethi-Ullman greedy live-set scheduler minimizing peak
    live temporaries / GPU register pressure).

    deduplicate_checks eliminates redundant runtime domain guards (such as
    checking the same nonzero denominator or constant multiple times, or
    emitting ``e == 0.0 || e == 0.0`` when both denominators are identical).
    reciprocal_cse (opt-in, up to 1 ULP difference) replaces constant divisors
    and repeated runtime divisors (including ``d * d`` in ``scaled_bilinear``)
    with a shared precomputed reciprocal ``1.0 / d``. inline_constants inlines
    hex literals at use sites instead of emitting top-of-function constant
    locals. prune_dead_locals folds zero-only AD sums/products and eliminates
    any unreferenced SSA temporaries before emission (zero ``-Wunused-variable``
    warnings). rational_power_lowering overrides rational-power ``sqrt``/``cbrt``
    lowering (default ``None`` lowers when runtime checks are active and keeps
    ``pow`` under ``caller_owned_checks=True`` to preserve IEEE-754 ``-0.0`` /
    ``-inf`` / negative-base ``pow`` semantics; pass ``True`` to lower all
    supported ``q in {1, 2, 3, 4, 6}`` when bases are guaranteed positive).
    fuse_sincos (opt-in) pairs live ``sin(x)`` and ``cos(x)`` nodes sharing the
    same operand ``x`` into a single CUDA ``sincos``/``sincosf`` intrinsic call
    when ``target == "cuda"`` (halving transcendental range-reduction overhead).
    """

    if not isinstance(program, Program):
        raise TypeError("scalar C++ lowering requires a TensorIR Program")
    if scalar_type not in ("double", "float"):
        raise ValueError("scalar_type must be double or float")
    if target not in ("cpp", "cuda"):
        raise ValueError("target must be 'cpp' or 'cuda'")
    if schedule is not None and schedule not in (
        "canonical",
        "output_dependency",
        "min_register",
    ):
        raise ValueError(
            "schedule must be 'canonical', 'output_dependency', or 'min_register'"
        )
    eff_schedule = (
        schedule
        if schedule is not None
        else ("output_dependency" if output_dependency_order else "canonical")
    )

    program = prepare_for_backend(
        program,
        "scalar",
        allow_scalar_boolean=allow_where,
        allow_scalar_where=allow_where,
    )
    function_name = _identifier(function_name, "function_name")
    nodes = program.live_nodes
    allowed_dtypes = ("float64", "bool") if allow_where else ("float64",)
    if any(
        node.spec.shape != () or node.spec.dtype not in allowed_dtypes for node in nodes
    ):
        raise ValueError("scalar C++ lowering requires scalar float64 values")
    if any(
        node.spec.dtype != "float64"
        for node in (*program.outputs.values(), *(n for n in nodes if n.op == "input"))
    ):
        raise ValueError("scalar C++ inputs and outputs must be scalar float64 values")
    allowed_ops = SCALAR_CPP_WHERE_PRIMITIVES if allow_where else SCALAR_CPP_PRIMITIVES
    unsupported = sorted({node.op for node in nodes} - allowed_ops)
    if unsupported:
        raise ValueError(f"unsupported scalar C++ primitives: {unsupported}")
    if (
        scalar_type == "float"
        and not direct_scaled_bilinear
        and any(node.op == "scaled_bilinear" for node in nodes)
    ):
        raise ValueError("float scaled_bilinear requires explicit direct lowering")

    is_cuda = target == "cuda"
    is_float = scalar_type == "float"
    zero_lit = "0.0f" if is_float else "0.0"
    one_lit = "1.0f" if is_float else "1.0"
    neg_one_lit = "-1.0f" if is_float else "-1.0"

    def math_fn(name: str) -> str:
        if is_cuda:
            if name == "isfinite":
                return "isfinite"
            return f"{name}f" if is_float else name
        return f"std::{name}"

    def literal(value: typing.Any) -> str:
        return _literal(value, as_float32=is_float)

    def literal_from_fraction(frac: Fraction) -> str:
        return literal((frac.numerator, frac.denominator))

    if (
        caller_owned_checks
        and not direct_scaled_bilinear
        and any(node.op == "scaled_bilinear" for node in nodes)
    ):
        raise ValueError("caller_owned_checks requires direct_scaled_bilinear")
    check_runtime = not caller_owned_checks
    check_values = check_runtime and check_intermediates
    simplify_bounded = check_runtime and not check_intermediates
    do_prune_dead = prune_dead_locals

    inputs: dict[str, Node] = {}
    for node in nodes:
        if node.op == "input":
            name = _identifier(node.attrs["name"], "input name")
            inputs.setdefault(name, node)
    ordered_inputs = tuple(sorted(inputs) if input_order is None else input_order)
    if set(ordered_inputs) != set(inputs) or len(ordered_inputs) != len(inputs):
        raise ValueError("input_order must name every scalar input exactly once")

    ordered_outputs = tuple(
        sorted(program.outputs) if output_order is None else output_order
    )
    if set(ordered_outputs) != set(program.outputs) or len(ordered_outputs) != len(
        program.outputs
    ):
        raise ValueError("output_order must name every scalar output exactly once")
    for name in ordered_outputs:
        _identifier(name, "output name")

    # 1. Track known-zero and alias nodes when bounded simplification is active.
    known_zero: set[Node] = set()
    alias_of: dict[Node, Node] = {}
    if simplify_bounded:
        for node in nodes:
            if node.op == "constant" and _scalar_constant(node) == 0:
                known_zero.add(node)
            elif node.op == "add":
                kept = [
                    (alias_of.get(ch, ch), Fraction(*cf))
                    for ch, cf in zip(
                        node.inputs, node.attrs["coefficients"], strict=True
                    )
                    if Fraction(*cf) != 0
                    and _scalar_constant(alias_of.get(ch, ch)) != 0
                    and alias_of.get(ch, ch) not in known_zero
                ]
                if not kept:
                    known_zero.add(node)
                elif len(kept) == 1 and kept[0][1] == 1 and prune_dead_locals:
                    alias_of[node] = kept[0][0]
            elif node.op == "multiply":
                l_nd = alias_of.get(node.inputs[0], node.inputs[0])
                r_nd = alias_of.get(node.inputs[1], node.inputs[1])
                if (
                    l_nd in known_zero
                    or r_nd in known_zero
                    or _scalar_constant(l_nd) == 0
                    or _scalar_constant(r_nd) == 0
                ):
                    known_zero.add(node)
                elif prune_dead_locals and _scalar_constant(l_nd) == 1:
                    alias_of[node] = r_nd
                elif prune_dead_locals and _scalar_constant(r_nd) == 1:
                    alias_of[node] = l_nd
            elif node.op == "divide":
                num_nd = alias_of.get(node.inputs[0], node.inputs[0])
                den_nd = alias_of.get(node.inputs[1], node.inputs[1])
                if num_nd in known_zero or _scalar_constant(num_nd) == 0:
                    known_zero.add(node)
                elif prune_dead_locals and _scalar_constant(den_nd) == 1:
                    alias_of[node] = num_nd
            elif node.op == "scaled_bilinear" and direct_scaled_bilinear:
                a_n, b_n, c_n, d_n, _e_n, _f_n = (
                    alias_of.get(ch, ch) for ch in node.inputs
                )
                l_z = a_n in known_zero or b_n in known_zero
                r_z = c_n in known_zero or d_n in known_zero
                if l_z and r_z:
                    known_zero.add(node)

    def resolve(nd: Node) -> Node:
        return alias_of.get(nd, nd)

    def const_recip_literal(nd: Node) -> str | None:
        cval = _scalar_constant(resolve(nd))
        if cval is None or cval == 0:
            return None
        # Ensure both the divisor and its reciprocal are finite and nonzero in
        # the target scalar_type so FP32/FP64 subnormals never overflow or skip /0.
        den_f = _round_target_float(cval, scalar_type)
        if den_f is None or den_f == 0.0:
            return None
        inv_frac = Fraction(1) / cval
        inv_f = _round_target_float(inv_frac, scalar_type)
        if inv_f is None or inv_f == 0.0:
            return None
        return literal_from_fraction(inv_frac)

    # 2. Backward liveness pruning when dead-local pruning is active so zero-folded
    #    expressions leave zero unused SSA variables (0 -Wunused-variable warnings).
    output_node_set = {resolve(program.outputs[nm]) for nm in ordered_outputs}
    if do_prune_dead:
        live_set: set[Node] = set()
        stack: list[Node] = list(output_node_set)
        while stack:
            cur = resolve(stack.pop())
            if cur in live_set:
                continue
            live_set.add(cur)
            if cur in known_zero:
                # Even a zero divide/scaled_bilinear still validates its runtime
                # denominator when check_runtime is True.
                if check_runtime and cur.op == "divide":
                    stack.append(resolve(cur.inputs[1]))
                elif check_runtime and cur.op == "scaled_bilinear":
                    stack.append(resolve(cur.inputs[4]))
                    stack.append(resolve(cur.inputs[5]))
                continue
            if cur.op == "add" and simplify_bounded:
                for ch, cf in zip(cur.inputs, cur.attrs["coefficients"], strict=True):
                    r_ch = resolve(ch)
                    if Fraction(*cf) != 0 and r_ch not in known_zero:
                        stack.append(r_ch)
            elif (
                cur.op == "scaled_bilinear"
                and direct_scaled_bilinear
                and simplify_bounded
            ):
                a_n, b_n, c_n, d_n, e_n, f_n = (resolve(ch) for ch in cur.inputs)
                if not (a_n in known_zero or b_n in known_zero):
                    stack.extend((a_n, b_n))
                if not (c_n in known_zero or d_n in known_zero):
                    stack.extend((c_n, d_n))
                stack.extend((e_n, f_n))
            else:
                for ch in cur.inputs:
                    stack.append(resolve(ch))
        # Preserve input nodes only when referenced (input parameters are always in signature).
        nodes = tuple(nd for nd in nodes if nd in live_set)

    # 3. Identify single-use product addends eligible for FMA fusion.
    uses: dict[Node, list[tuple[Node, int]]] = {}
    for parent in nodes:
        if parent in known_zero:
            continue
        if parent.op == "add" and simplify_bounded:
            for slot, (child, cf) in enumerate(
                zip(parent.inputs, parent.attrs["coefficients"], strict=True)
            ):
                r_ch = resolve(child)
                if Fraction(*cf) != 0 and r_ch not in known_zero:
                    uses.setdefault(r_ch, []).append((parent, slot))
        else:
            for slot, child in enumerate(parent.inputs):
                uses.setdefault(resolve(child), []).append((parent, slot))

    fused_products: set[Node] = set()
    if fused_accumulation:
        for node in nodes:
            consumers = uses.get(node, [])
            if (
                node.op != "multiply"
                or node in known_zero
                or len(consumers) != 1
                or node in output_node_set
            ):
                continue
            parent, slot = consumers[0]
            if parent.op == "add" and Fraction(*parent.attrs["coefficients"][slot]) in (
                -1,
                1,
            ):
                fused_products.add(node)

    # 4. Schedule SSA nodes according to the requested schedule policy.
    if eff_schedule == "output_dependency":
        nodes_all = _topological(resolve(program.outputs[nm]) for nm in ordered_outputs)
        if do_prune_dead:
            kept_set = set(nodes)
            nodes = tuple(nd for nd in nodes_all if nd in kept_set)
        else:
            nodes = nodes_all
    elif eff_schedule == "min_register":
        nodes = _schedule_min_register(
            nodes,
            output_node_set,
            fused_products,
            inline_constants=inline_constants,
            resolve_fn=resolve,
        )

    # 5. Pre-analyze denominators for Reciprocal CSE (opt-in).
    denom_div_count: dict[Node, int] = {}
    denom_sq_needed: set[Node] = set()
    if reciprocal_cse:
        for node in nodes:
            if node in fused_products or node in known_zero:
                continue
            if node.op == "divide":
                den = resolve(node.inputs[1])
                if _scalar_constant(den) is None:
                    denom_div_count[den] = denom_div_count.get(den, 0) + 1
            elif node.op == "scaled_bilinear" and direct_scaled_bilinear:
                e_n = resolve(node.inputs[4])
                f_n = resolve(node.inputs[5])
                if e_n is f_n:
                    if _scalar_constant(e_n) is None:
                        denom_div_count[e_n] = denom_div_count.get(e_n, 0) + 1
                        denom_sq_needed.add(e_n)
                else:
                    if _scalar_constant(e_n) is None:
                        denom_div_count[e_n] = denom_div_count.get(e_n, 0) + 1
                    if _scalar_constant(f_n) is None:
                        denom_div_count[f_n] = denom_div_count.get(f_n, 0) + 1

    recip_targets: set[Node] = {nd for nd, cnt in denom_div_count.items() if cnt >= 2}
    emitted_recip: dict[Node, str] = {}
    emitted_recip2: dict[Node, str] = {}

    # When prune_dead_locals and reciprocal_cse are enabled without inline_constants,
    # drop any non-output constant node whose only references were elided by
    # reciprocal_cse (constant divisors / constant-1 numerators / constant-pair
    # scaled_bilinear denominators) using the exact final recip_targets.
    if do_prune_dead and reciprocal_cse and not inline_constants:
        referenced_consts: set[Node] = {
            nd for nd in output_node_set if nd.op == "constant"
        }

        def _mark_ref(nd_in: Node) -> None:
            r_in = resolve(nd_in)
            if r_in.op == "constant":
                referenced_consts.add(r_in)

        for nd in nodes:
            if nd in fused_products or nd.op in ("input", "constant"):
                continue
            if nd in known_zero:
                if check_runtime and nd.op == "divide":
                    _mark_ref(nd.inputs[1])
                elif check_runtime and nd.op == "scaled_bilinear":
                    _mark_ref(nd.inputs[4])
                    _mark_ref(nd.inputs[5])
                continue
            if nd.op == "add":
                for ch, cf in zip(nd.inputs, nd.attrs["coefficients"], strict=True):
                    r_ch = resolve(ch)
                    if simplify_bounded and (
                        Fraction(*cf) == 0
                        or _scalar_constant(r_ch) == 0
                        or r_ch in known_zero
                    ):
                        continue
                    if r_ch in fused_products:
                        _mark_ref(r_ch.inputs[0])
                        _mark_ref(r_ch.inputs[1])
                    else:
                        _mark_ref(r_ch)
            elif nd.op == "multiply":
                l_n, r_n = resolve(nd.inputs[0]), resolve(nd.inputs[1])
                if simplify_bounded and (
                    l_n in known_zero
                    or r_n in known_zero
                    or _scalar_constant(l_n) == 0
                    or _scalar_constant(r_n) == 0
                ):
                    continue
                if simplify_bounded and _scalar_constant(l_n) == 1:
                    _mark_ref(r_n)
                elif simplify_bounded and _scalar_constant(r_n) == 1:
                    _mark_ref(l_n)
                else:
                    _mark_ref(l_n)
                    _mark_ref(r_n)
            elif nd.op == "divide":
                num_n, den_n = resolve(nd.inputs[0]), resolve(nd.inputs[1])
                if simplify_bounded and _scalar_constant(den_n) == 1:
                    _mark_ref(num_n)
                elif const_recip_literal(den_n) is not None or den_n in recip_targets:
                    if _scalar_constant(num_n) != 1:
                        _mark_ref(num_n)
                else:
                    _mark_ref(num_n)
                    _mark_ref(den_n)
            elif nd.op == "scaled_bilinear" and direct_scaled_bilinear:
                a_n, b_n, c_n, d_n, e_n, f_n = (resolve(ch) for ch in nd.inputs)
                if not (simplify_bounded and (a_n in known_zero or b_n in known_zero)):
                    _mark_ref(a_n)
                    _mark_ref(b_n)
                if not (simplify_bounded and (c_n in known_zero or d_n in known_zero)):
                    _mark_ref(c_n)
                    _mark_ref(d_n)
                use_sq = e_n is f_n and e_n in recip_targets and e_n in denom_sq_needed
                use_pair = (
                    not use_sq
                    and (e_n in recip_targets or const_recip_literal(e_n) is not None)
                    and (f_n in recip_targets or const_recip_literal(f_n) is not None)
                )
                if not use_sq and not use_pair:
                    _mark_ref(e_n)
                    _mark_ref(f_n)
            else:
                for ch in nd.inputs:
                    _mark_ref(ch)
        nodes = tuple(
            nd for nd in nodes if nd.op != "constant" or nd in referenced_consts
        )

    index = {node: position for position, node in enumerate(nodes)}

    # Pair live sin(x) and cos(x) nodes sharing the same argument on CUDA into a
    # single hardware sincos/sincosf intrinsic when fuse_sincos=True.
    sincos_first: dict[Node, tuple[Node, Node]] = {}
    sincos_second: set[Node] = set()
    if fuse_sincos and target == "cuda":
        sin_by_arg: dict[Node, Node] = {}
        cos_by_arg: dict[Node, Node] = {}
        for nd in nodes:
            if nd in known_zero:
                continue
            if nd.op == "sin":
                arg_nd = resolve(nd.inputs[0])
                sin_by_arg.setdefault(arg_nd, nd)
            elif nd.op == "cos":
                arg_nd = resolve(nd.inputs[0])
                cos_by_arg.setdefault(arg_nd, nd)
        for arg_nd, sin_nd in sin_by_arg.items():
            cos_nd = cos_by_arg.get(arg_nd)
            if cos_nd is None:
                continue
            first_nd = sin_nd if index[sin_nd] < index[cos_nd] else cos_nd
            second_nd = cos_nd if first_nd is sin_nd else sin_nd
            sincos_first[first_nd] = (sin_nd, cos_nd)
            sincos_second.add(second_nd)

    # Inline scalar constants at use sites when inline_constants=True (unless the
    # constant is itself a direct output and needs a value, which ref() handles).
    inlined_const_nodes: set[Node] = set()
    if inline_constants:
        for nd in nodes:
            if nd.op == "constant" and nd.spec.dtype == "float64":
                inlined_const_nodes.add(nd)

    def ref(node: Node) -> str:
        nd = resolve(node)
        if nd in inlined_const_nodes:
            lit = literal(nd.attrs["values"][0])
            return f"({lit})" if lit.startswith("-") else lit
        if do_prune_dead and nd in known_zero and nd not in index:
            return zero_lit
        return f"v{index[nd]}"

    def neg_ref(node: Node) -> str:
        expr = ref(node)
        return f"(-{expr})" if expr.startswith("-") else f"-{expr}"

    # Keep user-visible TensorIR labels out of the generated local namespace.
    input_parameters = {
        name: f"tensor_input_{i}" for i, name in enumerate(ordered_inputs)
    }
    output_parameters = {
        name: f"tensor_output_{i}" for i, name in enumerate(ordered_outputs)
    }
    parameters = [f"{scalar_type} {input_parameters[name]}" for name in ordered_inputs]
    parameters += [
        f"{scalar_type}& {output_parameters[name]}" for name in ordered_outputs
    ]

    qualifier = "__device__ __forceinline__" if is_cuda else "inline"
    lines: list[str] = []
    if not direct_scaled_bilinear and any(
        node.op == "scaled_bilinear" for node in nodes
    ):
        lines.append(_scaled_bilinear_helper(function_name, target=target))
    lines.append(
        f"{qualifier} bool {function_name}({', '.join(parameters)}) noexcept {{"
    )
    if ordered_inputs and check_runtime:
        condition = " || ".join(
            f"!{math_fn('isfinite')}({input_parameters[name]})"
            for name in ordered_inputs
        )
        lines.append(f"  if ({condition}) return false;")

    # 6. Domain proof sets for IEEE-754 sound check deduplication.
    # Only target-precision-verified constants and already-executed runtime
    # checks populate these sets — never underflowable ops like exp/mul/div/pow.
    proved_nonzero: set[Node] = set()
    proved_positive: set[Node] = set()
    proved_nonnegative: set[Node] = set()
    proved_gt_neg1: set[Node] = set()
    if deduplicate_checks:
        for nd in nodes:
            cval = _scalar_constant(nd)
            if cval is not None:
                fv = _round_target_float(cval, scalar_type)
                if fv is not None:
                    if fv != 0.0:
                        proved_nonzero.add(nd)
                    if fv > 0.0:
                        proved_positive.add(nd)
                        proved_nonnegative.add(nd)
                    if fv >= 0.0:
                        proved_nonnegative.add(nd)
                    if fv > -1.0:
                        proved_gt_neg1.add(nd)

    def ensure_nonzero(nd: Node) -> None:
        r_nd = resolve(nd)
        if not check_runtime:
            return
        if deduplicate_checks and r_nd in proved_nonzero:
            return
        lines.append(f"  if ({ref(r_nd)} == {zero_lit}) return false;")
        if deduplicate_checks:
            proved_nonzero.add(r_nd)

    def ensure_recip(nd: Node) -> str:
        r_nd = resolve(nd)
        if r_nd not in emitted_recip:
            ensure_nonzero(r_nd)
            inv_name = f"v{index[r_nd]}_inv"
            lines.append(f"  const {scalar_type} {inv_name} = {one_lit} / {ref(r_nd)};")
            emitted_recip[r_nd] = inv_name
        return emitted_recip[r_nd]

    def ensure_recip2(nd: Node) -> str:
        r_nd = resolve(nd)
        if r_nd not in emitted_recip2:
            inv_name = ensure_recip(r_nd)
            inv2_name = f"v{index[r_nd]}_inv2"
            lines.append(
                f"  const {scalar_type} {inv2_name} = {inv_name} * {inv_name};"
            )
            emitted_recip2[r_nd] = inv2_name
        return emitted_recip2[r_nd]

    for node in nodes:
        if (
            node in fused_products
            or node in inlined_const_nodes
            or node in sincos_second
        ):
            continue
        if node in sincos_first:
            sin_nd, cos_nd = sincos_first[node]
            sin_name = ref(sin_nd)
            cos_name = ref(cos_nd)
            arg_expr = ref(sin_nd.inputs[0])
            sc_fn = "sincosf" if scalar_type == "float" else "sincos"
            lines.append(
                f"  {scalar_type} {sin_name} = {zero_lit}, {cos_name} = {zero_lit};"
            )
            lines.append(f"  {sc_fn}({arg_expr}, &{sin_name}, &{cos_name});")
            if check_values:
                lines.append(f"  if (!{math_fn('isfinite')}({sin_name})) return false;")
                lines.append(f"  if (!{math_fn('isfinite')}({cos_name})) return false;")
            continue
        name = ref(node)
        attrs = node.attrs
        if node.op == "input":
            lines.append(
                f"  const {scalar_type} {name} = {input_parameters[attrs['name']]};"
            )
            continue
        if node.op == "constant":
            values = attrs["values"]
            if len(values) != 1:
                raise ValueError("scalar constant must contain exactly one value")
            if node.spec.dtype == "bool":
                b_lit = "true" if bool(values[0]) else "false"
                lines.append(f"  const bool {name} = {b_lit};")
            else:
                lines.append(f"  const {scalar_type} {name} = {literal(values[0])};")
            continue
        if node.op == "stop_gradient":
            lines.append(f"  const {scalar_type} {name} = {ref(node.inputs[0])};")
            continue
        if node.op == "add":
            terms = list(zip(node.inputs, attrs["coefficients"], strict=True))
            if simplify_bounded:
                terms = [
                    (resolve(child), coefficient)
                    for child, coefficient in terms
                    if Fraction(*coefficient) != 0
                    and _scalar_constant(resolve(child)) != 0
                    and resolve(child) not in known_zero
                ]
            if not ordered_native_sums or not terms:
                lines.append(f"  {scalar_type} {name} = {zero_lit};")
            for term_index, (child, coefficient) in enumerate(terms):
                first_native_term = ordered_native_sums and term_index == 0
                factor = Fraction(*coefficient)
                if child in fused_products:
                    left, right = child.inputs
                    sign = "-" if factor == -1 else ""
                    left_expr = neg_ref(left) if sign else ref(left)
                    if first_native_term:
                        lines.append(
                            f"  {scalar_type} {name} = {left_expr} * {ref(right)};"
                        )
                    else:
                        lines.append(
                            f"  {name} = {math_fn('fma')}({left_expr}, {ref(right)}, {name});"
                        )
                    if check_values:
                        lines.append(
                            f"  if (!{math_fn('isfinite')}({name})) return false;"
                        )
                elif ordered_native_sums:
                    term = (
                        ref(child)
                        if factor == 1
                        else neg_ref(child)
                        if factor == -1
                        else f"{literal(coefficient)} * {ref(child)}"
                    )
                    if first_native_term:
                        lines.append(f"  {scalar_type} {name} = {term};")
                    elif factor == -1:
                        lines.append(f"  {name} -= {ref(child)};")
                    else:
                        lines.append(f"  {name} += {term};")
                else:
                    lines.append(f"  {name} += {literal(coefficient)} * {ref(child)};")
        elif node.op == "multiply":
            left, right = resolve(node.inputs[0]), resolve(node.inputs[1])
            if simplify_bounded and (
                left in known_zero
                or right in known_zero
                or _scalar_constant(left) == 0
                or _scalar_constant(right) == 0
            ):
                lines.append(f"  const {scalar_type} {name} = {zero_lit};")
            elif simplify_bounded and _scalar_constant(left) == 1:
                lines.append(f"  const {scalar_type} {name} = {ref(right)};")
            elif simplify_bounded and _scalar_constant(right) == 1:
                lines.append(f"  const {scalar_type} {name} = {ref(left)};")
            else:
                expression = _binary_expression("multiply", ref(left), ref(right))
                lines.append(f"  const {scalar_type} {name} = {expression};")
        elif node.op == "divide":
            numerator = resolve(node.inputs[0])
            denominator_node = resolve(node.inputs[1])
            if simplify_bounded and (
                numerator in known_zero or _scalar_constant(numerator) == 0
            ):
                ensure_nonzero(denominator_node)
                lines.append(f"  const {scalar_type} {name} = {zero_lit};")
            elif simplify_bounded and _scalar_constant(denominator_node) == 1:
                lines.append(f"  const {scalar_type} {name} = {ref(numerator)};")
            elif reciprocal_cse and const_recip_literal(denominator_node) is not None:
                inv_lit = const_recip_literal(denominator_node)
                assert inv_lit is not None
                inv_expr = f"({inv_lit})" if inv_lit.startswith("-") else inv_lit
                if _scalar_constant(numerator) == 1:
                    lines.append(f"  const {scalar_type} {name} = {inv_lit};")
                else:
                    lines.append(
                        f"  const {scalar_type} {name} = {ref(numerator)} * {inv_expr};"
                    )
            elif reciprocal_cse and denominator_node in recip_targets:
                inv_name = ensure_recip(denominator_node)
                if _scalar_constant(numerator) == 1:
                    lines.append(f"  const {scalar_type} {name} = {inv_name};")
                else:
                    lines.append(
                        f"  const {scalar_type} {name} = {ref(numerator)} * {inv_name};"
                    )
            else:
                ensure_nonzero(denominator_node)
                expression = _binary_expression(
                    "divide", ref(numerator), ref(denominator_node)
                )
                lines.append(f"  const {scalar_type} {name} = {expression};")
        elif node.op == "scaled_bilinear":
            if direct_scaled_bilinear:
                a_node, b_node, c_node, d_node, e_node, f_node = (
                    resolve(ch) for ch in node.inputs
                )
                left_zero = (
                    a_node in known_zero
                    or b_node in known_zero
                    or _scalar_constant(a_node) == 0
                    or _scalar_constant(b_node) == 0
                )
                right_zero = (
                    c_node in known_zero
                    or d_node in known_zero
                    or _scalar_constant(c_node) == 0
                    or _scalar_constant(d_node) == 0
                )
                a = "" if (simplify_bounded and left_zero) else ref(a_node)
                b = "" if (simplify_bounded and left_zero) else ref(b_node)
                c = "" if (simplify_bounded and right_zero) else ref(c_node)
                d = "" if (simplify_bounded and right_zero) else ref(d_node)
                use_recip_sq = (
                    reciprocal_cse
                    and e_node is f_node
                    and e_node in recip_targets
                    and e_node in denom_sq_needed
                )
                use_recip_pair = (
                    reciprocal_cse
                    and not use_recip_sq
                    and (
                        e_node in recip_targets
                        or const_recip_literal(e_node) is not None
                    )
                    and (
                        f_node in recip_targets
                        or const_recip_literal(f_node) is not None
                    )
                )
                if use_recip_sq:
                    inv2_expr = ensure_recip2(e_node)
                    if simplify_bounded and left_zero and right_zero:
                        expression = zero_lit
                    elif simplify_bounded and left_zero:
                        expression = f"-({c} * {d}) * {inv2_expr}"
                    elif simplify_bounded and right_zero:
                        expression = f"({a} * {b}) * {inv2_expr}"
                    else:
                        expression = f"({a} * {b} - {c} * {d}) * {inv2_expr}"
                elif use_recip_pair:
                    inv_e = (
                        ensure_recip(e_node)
                        if e_node in recip_targets
                        else const_recip_literal(e_node)
                    )
                    inv_f = (
                        ensure_recip(f_node)
                        if f_node in recip_targets
                        else const_recip_literal(f_node)
                    )
                    assert inv_e is not None and inv_f is not None
                    inv_e_s = f"({inv_e})" if inv_e.startswith("-") else inv_e
                    inv_f_s = f"({inv_f})" if inv_f.startswith("-") else inv_f
                    if simplify_bounded and left_zero and right_zero:
                        expression = zero_lit
                    elif simplify_bounded and left_zero:
                        expression = f"-({c} * {d}) * ({inv_e_s} * {inv_f_s})"
                    elif simplify_bounded and right_zero:
                        expression = f"({a} * {b}) * ({inv_e_s} * {inv_f_s})"
                    else:
                        expression = (
                            f"({a} * {b} - {c} * {d}) * ({inv_e_s} * {inv_f_s})"
                        )
                else:
                    e, f = ref(e_node), ref(f_node)
                    if check_runtime:
                        if deduplicate_checks:
                            needed_dens: list[Node] = []
                            for d_nd in (e_node, f_node):
                                if (
                                    d_nd not in proved_nonzero
                                    and d_nd not in needed_dens
                                ):
                                    needed_dens.append(d_nd)
                            if needed_dens:
                                cond = " || ".join(
                                    f"{ref(d_nd)} == {zero_lit}" for d_nd in needed_dens
                                )
                                lines.append(f"  if ({cond}) return false;")
                                proved_nonzero.update(needed_dens)
                        else:
                            lines.append(
                                f"  if ({e} == {zero_lit} || {f} == {zero_lit}) return false;"
                            )
                    if simplify_bounded and left_zero and right_zero:
                        expression = zero_lit
                    elif simplify_bounded and left_zero:
                        expression = f"-({c} * {d}) / ({e} * {f})"
                    elif simplify_bounded and right_zero:
                        expression = f"({a} * {b}) / ({e} * {f})"
                    else:
                        expression = f"({a} * {b} - {c} * {d}) / ({e} * {f})"
                lines.append(f"  const {scalar_type} {name} = {expression};")
            else:
                args = ", ".join(ref(child) for child in node.inputs)
                lines.append(f"  {scalar_type} {name} = {zero_lit};")
                lines.append(
                    f"  if (!{function_name}_scaled_bilinear({args}, {name})) return false;"
                )
        elif node.op in TRANSCENDENTALS:
            child_node = resolve(node.inputs[0])
            child = ref(child_node)
            if node.op == "sqrt":
                if check_runtime and not (
                    deduplicate_checks and child_node in proved_nonnegative
                ):
                    lines.append(f"  if ({child} < {zero_lit}) return false;")
                    if deduplicate_checks:
                        # `!(child < 0)` makes later `child < 0` checks redundant,
                        # but does NOT rule out NaN for `!(child > -1)` checks.
                        proved_nonnegative.add(child_node)
                expression = f"{math_fn('sqrt')}({child})"
                if deduplicate_checks:
                    proved_nonnegative.add(node)
                    # `sqrt` of a strictly positive IEEE-754 value cannot underflow to 0.
                    if child_node in proved_positive:
                        proved_positive.add(node)
                        proved_nonzero.add(node)
                        proved_gt_neg1.add(node)
            elif node.op == "log":
                if check_runtime and not (
                    deduplicate_checks and child_node in proved_positive
                ):
                    lines.append(f"  if (!({child} > {zero_lit})) return false;")
                    if deduplicate_checks:
                        proved_positive.add(child_node)
                        proved_nonnegative.add(child_node)
                        proved_nonzero.add(child_node)
                        proved_gt_neg1.add(child_node)
                expression = f"{math_fn('log')}({child})"
            elif node.op == "log1p":
                if check_runtime and not (
                    deduplicate_checks and child_node in proved_gt_neg1
                ):
                    lines.append(f"  if (!({child} > {neg_one_lit})) return false;")
                    if deduplicate_checks:
                        proved_gt_neg1.add(child_node)
                expression = f"{math_fn('log1p')}({child})"
            elif node.op == "exp":
                expression = f"{math_fn('exp')}({child})"
            elif node.op == "expm1":
                expression = f"{math_fn('expm1')}({child})"
            elif node.op == "power":
                if check_runtime and not (
                    deduplicate_checks and child_node in proved_positive
                ):
                    lines.append(f"  if (!({child} > {zero_lit})) return false;")
                    if deduplicate_checks:
                        proved_positive.add(child_node)
                        proved_nonnegative.add(child_node)
                        proved_nonzero.add(child_node)
                        proved_gt_neg1.add(child_node)
                lowered = None
                allow_rational = (
                    check_runtime
                    if rational_power_lowering is None
                    else bool(rational_power_lowering)
                )
                if allow_rational:
                    lowered = emit_rational_power_statements(
                        child,
                        attrs["exponent"],
                        ctype=scalar_type,
                        one_literal=one_lit,
                        mul=lambda lhs, rhs: f"({lhs} * {rhs})",
                        div=lambda lhs, rhs: f"({lhs} / {rhs})",
                        sqrt=lambda arg: f"{math_fn('sqrt')}({arg})",
                        cbrt=lambda arg: f"{math_fn('cbrt')}({arg})",
                        prefix=f"{name}_pw",
                    )
                if lowered is not None:
                    setup_lines, expression = lowered
                    for setup_line in setup_lines:
                        lines.append(f"  {setup_line}")
                else:
                    expression = (
                        f"{math_fn('pow')}({child}, {literal(attrs['exponent'])})"
                    )
            else:
                expression = f"{math_fn(node.op)}({child})"
            lines.append(f"  const {scalar_type} {name} = {expression};")
        elif node.op == "atan2":
            expression = (
                f"{math_fn('atan2')}({ref(node.inputs[0])}, {ref(node.inputs[1])})"
            )
            lines.append(f"  const {scalar_type} {name} = {expression};")
        elif node.op in _CPP_COMPARISON_OPS:
            cmp_op = _CPP_COMPARISON_OPS[node.op]
            lines.append(
                f"  const bool {name} = ({ref(node.inputs[0])} {cmp_op} {ref(node.inputs[1])});"
            )
            continue
        elif node.op == "logical_and":
            lines.append(
                f"  const bool {name} = ({ref(node.inputs[0])} && {ref(node.inputs[1])});"
            )
            continue
        elif node.op == "logical_or":
            lines.append(
                f"  const bool {name} = ({ref(node.inputs[0])} || {ref(node.inputs[1])});"
            )
            continue
        elif node.op == "logical_not":
            lines.append(f"  const bool {name} = (!{ref(node.inputs[0])});")
            continue
        elif node.op == "where":
            res_t = "bool" if node.spec.dtype == "bool" else scalar_type
            lines.append(
                f"  const {res_t} {name} = ({ref(node.inputs[0])} ? {ref(node.inputs[1])} : {ref(node.inputs[2])});"
            )
            if res_t == "bool":
                continue
        else:
            raise AssertionError(node.op)
        if check_values:
            lines.append(f"  if (!{math_fn('isfinite')}({name})) return false;")

    if check_runtime:
        for output_name in ordered_outputs:
            value = ref(program.outputs[output_name])
            lines.append(f"  if (!{math_fn('isfinite')}({value})) return false;")
    # The default validates all outputs transactionally; caller-owned checking
    # instead publishes the native exceptional values for the enclosing runtime.
    for output_name in ordered_outputs:
        value = ref(program.outputs[output_name])
        lines.append(f"  {output_parameters[output_name]} = {value};")
    lines.append("  return true;")
    lines.append("}")
    return "\n".join(lines) + "\n"


def emit_scalar_pointwise_kernel(
    program: Program,
    *,
    kernel_name: str,
    point_function_name: str | None = None,
    input_order: typing.Iterable[str] | None = None,
    output_order: typing.Iterable[str] | None = None,
    scalar_type: str = "double",
    target: str = "cpp",
    layout: str = "soa",
    openmp: bool = False,
    block_threads: int = 256,
    min_blocks_per_mp: int | None = None,
    poison_nan_on_failure: bool = True,
    **scalar_options: typing.Any,
) -> str:
    """Emit a standalone pointwise grid kernel (CPU or CUDA) wrapping ``emit_scalar_cpp``.

    Generates a specialized, zero-dependency batch evaluator over ``n_pts``
    grid points so downstream engines (such as DFT XC/MGGA grid evaluators) do
    not need to hand-write monolithic runtime-branched wrappers or regex-patch
    ``std::`` calls into CUDA device functions.

    Parameters
    ----------
    layout:
        - ``"soa"``: separate pointer per input/output array
          (``const T* in_0, ..., T* out_0, ...``).
        - ``"component_major"``: packed ``[n_in, n_pts]`` and ``[n_out, n_pts]``
          contiguous buffers (``const T* in_buf, T* out_buf``).
    openmp:
        When ``target == "cpp"``, emits ``#pragma omp parallel for schedule(static)``
        (guarded by ``#ifdef _OPENMP``) over the grid-point loop.
    min_blocks_per_mp:
        When ``target == "cuda"``, emits ``__launch_bounds__(block_threads, min_blocks)``
        to bound register usage and improve SM occupancy on heavy kernels (e.g. MGGA).
    """
    kernel_name = _identifier(kernel_name, "kernel_name")
    point_fn = (
        f"{kernel_name}_point"
        if point_function_name is None
        else _identifier(point_function_name, "point_function_name")
    )
    if target not in ("cpp", "cuda"):
        raise ValueError("target must be 'cpp' or 'cuda'")
    if layout not in ("soa", "component_major"):
        raise ValueError("layout must be 'soa' or 'component_major'")
    if scalar_type not in ("double", "float"):
        raise ValueError("scalar_type must be 'double' or 'float'")
    if block_threads <= 0:
        raise ValueError("block_threads must be positive")
    if min_blocks_per_mp is not None and min_blocks_per_mp <= 0:
        raise ValueError("min_blocks_per_mp must be positive")

    prepared = prepare_for_backend(program, "scalar")
    in_names = (
        tuple(
            sorted({nd.attrs["name"] for nd in prepared.live_nodes if nd.op == "input"})
        )
        if input_order is None
        else tuple(input_order)
    )
    out_names = (
        tuple(sorted(prepared.outputs)) if output_order is None else tuple(output_order)
    )
    n_in = len(in_names)
    n_out = len(out_names)

    point_src = emit_scalar_cpp(
        program,
        function_name=point_fn,
        input_order=in_names,
        output_order=out_names,
        scalar_type=scalar_type,
        target=target,
        **scalar_options,
    )

    nan_lit = "NAN" if target == "cuda" else f"static_cast<{scalar_type}>(NAN)"
    if layout == "soa":
        in_params = [f"const {scalar_type}* __restrict__ in_{i}" for i in range(n_in)]
        out_params = [f"{scalar_type}* __restrict__ out_{i}" for i in range(n_out)]
        in_args = [f"in_{i}[k]" for i in range(n_in)]
        out_writes = [f"out_{i}[k] = o_{i};" for i in range(n_out)]
        nan_writes = [f"out_{i}[k] = {nan_lit};" for i in range(n_out)]
    else:
        in_params = [f"const {scalar_type}* __restrict__ in_buf"] if n_in > 0 else []
        out_params = [f"{scalar_type}* __restrict__ out_buf"] if n_out > 0 else []
        in_args = [f"in_buf[{i} * n_pts + k]" for i in range(n_in)]
        out_writes = [f"out_buf[{i} * n_pts + k] = o_{i};" for i in range(n_out)]
        nan_writes = [f"out_buf[{i} * n_pts + k] = {nan_lit};" for i in range(n_out)]

    out_decls = [f"{scalar_type} o_{i} = 0;" for i in range(n_out)]
    call_args = ", ".join([*in_args, *(f"o_{i}" for i in range(n_out))])
    sig_params = ", ".join(["std::int64_t n_pts", *in_params, *out_params])

    if target == "cpp":
        omp_lines = (
            ["#ifdef _OPENMP", "  #pragma omp parallel for schedule(static)", "#endif"]
            if openmp
            else []
        )
        body = [
            f"inline void {kernel_name}({sig_params}) noexcept {{",
            *omp_lines,
            "  for (std::int64_t k = 0; k < n_pts; ++k) {",
            *(f"    {d}" for d in out_decls),
            f"    if ({point_fn}({call_args})) {{",
            *(f"      {w}" for w in out_writes),
            "    }"
            + (
                " else {\n" + "\n".join(f"      {w}" for w in nan_writes) + "\n    }"
                if poison_nan_on_failure
                else ""
            ),
            "  }",
            "}",
        ]
        return point_src + "\n" + "\n".join(body) + "\n"

    bounds = (
        f"__launch_bounds__({block_threads}, {min_blocks_per_mp}) "
        if min_blocks_per_mp is not None
        else f"__launch_bounds__({block_threads}) "
    )
    gpu_kernel = f"{kernel_name}_kernel"
    launch_params = ", ".join(
        ["std::int64_t n_pts", *in_params, *out_params, "cudaStream_t stream"]
    )
    forward_args = ", ".join(
        ["n_pts"]
        + (
            [*(f"in_{i}" for i in range(n_in)), *(f"out_{i}" for i in range(n_out))]
            if layout == "soa"
            else (
                [*(["in_buf"] if n_in > 0 else []), *(["out_buf"] if n_out > 0 else [])]
            )
        )
    )
    body = [
        f"__global__ {bounds}void {gpu_kernel}({sig_params}) {{",
        "  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;",
        "  for (std::int64_t k = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;",
        "       k < n_pts; k += stride) {",
        *(f"    {d}" for d in out_decls),
        f"    if ({point_fn}({call_args})) {{",
        *(f"      {w}" for w in out_writes),
        "    }"
        + (
            " else {\n" + "\n".join(f"      {w}" for w in nan_writes) + "\n    }"
            if poison_nan_on_failure
            else ""
        ),
        "  }",
        "}",
        "",
        f"inline cudaError_t {kernel_name}({launch_params}) noexcept {{",
        "  if (n_pts <= 0) return cudaSuccess;",
        f"  constexpr int kThreads = {block_threads};",
        "  const std::int64_t blocks = (n_pts - 1) / kThreads + 1;",
        "  const unsigned int grid = static_cast<unsigned int>(blocks > 2147483647LL ? 2147483647LL : blocks);",
        f"  {gpu_kernel}<<<grid, kThreads, 0, stream>>>({forward_args});",
        "  return cudaGetLastError();",
        "}",
    ]
    return point_src + "\n" + "\n".join(body) + "\n"
