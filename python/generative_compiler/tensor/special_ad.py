"""Automatic recognition and simplification of special derivatives on TensorIR.

Naive chain-rule differentiation of composite expressions can produce:

- numerical overflow or ``0 / 0`` NaNs (for example ``log(sum(exp(x)))``,
  ``log(1 + exp(x))``, ``sin(x) / x``, ``(exp(x) - 1) / x``, ``sqrt(sum(x^2))``);
- redundant expensive operations (for example re-evaluating ``exp(-x)`` and
  division inside ``sigmoid``/``silu`` gradients, dividing ``x / x`` in
  ``x * log(x)``, or computing both ``A @ x`` and ``A^T @ x`` for symmetric
  quadratic forms); or
- unnecessary zero higher-order DAGs for affine/linear subgraphs or response
  equations for variationally stationary states (Hellmann--Feynman theorem).

This module automatically recognizes these patterns on any immutable TensorIR
:class:`~generative_compiler.tensor.program.Program` (whether traced from
Array API 2025.12, PyTorch FX, or direct TensorIR) and provides exact,
composable JVP and VJP graph emitters used by
:func:`~generative_compiler.tensor.ad_program.linearize` and
:func:`~generative_compiler.tensor.ad_program.transpose_program`.
"""

from __future__ import annotations

import typing
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction

from .ir import (
    Node,
    add,
    broadcast,
    compare,
    constant,
    cos,
    divide,
    einsum,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    sin,
    where,
)
from .program import Program, node_hashes
from .types import TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np


@dataclass(frozen=True)
class SpecialDerivativeMatch:
    """One recognized special-derivative composite pattern in a TensorIR DAG.

    Attributes:
        rule_code: Rule identifier matching :mod:`generative_compiler.rules`
            (``"SAD001"`` .. ``"SAD010"`` and ``"SAD013"``).
        kind: Canonical pattern kind (for example ``"logsumexp"``, ``"sigmoid"``).
        root: Output :class:`Node` of the recognized composite pattern.
        inputs: Ordered logical input nodes of the composite pattern.
        absorbed: Internal nodes whose naive chain-rule derivatives are
            superseded when this match is active.
        requires_where: Whether emitting this special derivative introduces
            ``where`` / comparison guards (removable-singularity patterns).
        aux: Pattern-specific metadata used by JVP/VJP emitters.
    """

    rule_code: str
    kind: str
    root: Node
    inputs: tuple[Node, ...]
    absorbed: frozenset[Node]
    requires_where: bool = False
    aux: tuple[tuple[str, typing.Any], ...] = ()

    @property
    def aux_map(self) -> dict[str, typing.Any]:
        return dict(self.aux)


@dataclass(frozen=True)
class StationarityReport:
    """Result of checking variational stationarity ``dE/dc == 0`` at ``feeds``."""

    stationary: bool
    max_abs_gradient: float
    gradients: Mapping[str, float]
    atol: float


# ---------------------------------------------------------------------------
# Internal pattern-matching helpers
# ---------------------------------------------------------------------------


def _uniform_constant_value(node: Node) -> Fraction | None:
    """Return the exact rational value of a uniform scalar or broadcast constant."""
    cur = node
    if cur.op == "broadcast" and len(cur.inputs) == 1:
        cur = cur.inputs[0]
    if cur.op != "constant" or cur.attrs.get("structure") is not None:
        return None
    raw = cur.attrs["values"]
    if not raw:
        return None
    first = raw[0]
    if all(item == first for item in raw):
        return Fraction(*first)
    return None


def _scalar_const(dtype: str, value: int | Fraction) -> Node:
    return constant(value, TensorSpec(dtype=dtype, role="constant"))


def _broadcast_scalar(value: int | Fraction, target: Node) -> Node:
    c = _scalar_const(target.spec.dtype, value)
    if not target.spec.indices:
        return c
    return broadcast(c, target.spec.indices, ())


def _match_negation(node: Node) -> Node | None:
    """Return ``x`` if ``node`` represents ``-x``, else ``None``."""
    if node.op == "add" and len(node.inputs) == 1:
        if Fraction(*node.attrs["coefficients"][0]) == -1:
            return node.inputs[0]
    if node.op == "multiply" and len(node.inputs) == 2:
        left, right = node.inputs
        if _uniform_constant_value(left) == -1:
            return right
        if _uniform_constant_value(right) == -1:
            return left
    return None


def _match_add_with_const(
    node: Node, target_const: Fraction
) -> tuple[Node, Fraction] | None:
    """Match ``c_x * x + target_const`` inside an ``add`` node.

    Returns ``(x, c_x)`` if matched, else ``None``.
    """
    if node.op != "add" or len(node.inputs) != 2:
        return None
    (a, b) = node.inputs
    ca = Fraction(*node.attrs["coefficients"][0])
    cb = Fraction(*node.attrs["coefficients"][1])
    va = _uniform_constant_value(a)
    vb = _uniform_constant_value(b)
    if va is not None and ca * va == target_const and vb is None:
        return b, cb
    if vb is not None and cb * vb == target_const and va is None:
        return a, ca
    return None


def _match_one_plus_exp_neg(node: Node) -> tuple[Node, frozenset[Node]] | None:
    """Match ``1 + exp(-x)`` returning ``(x, internal_nodes)``."""
    matched = _match_add_with_const(node, Fraction(1))
    if matched is None:
        return None
    exp_node, coeff = matched
    if coeff != 1 or exp_node.op != "exp":
        return None
    neg_node = exp_node.inputs[0]
    x = _match_negation(neg_node)
    if x is None:
        return None
    return x, frozenset((node, exp_node, neg_node))


def _match_one_plus_exp(node: Node) -> tuple[Node, frozenset[Node]] | None:
    """Match ``1 + exp(x)`` returning ``(x, internal_nodes)``."""
    matched = _match_add_with_const(node, Fraction(1))
    if matched is None:
        return None
    exp_node, coeff = matched
    if coeff != 1 or exp_node.op != "exp":
        return None
    return exp_node.inputs[0], frozenset((node, exp_node))


def _match_sigmoid_node(node: Node) -> tuple[Node, frozenset[Node]] | None:
    """Match ``1 / (1 + exp(-x))`` returning ``(x, internal_nodes)``."""
    if node.op != "divide":
        return None
    num, den = node.inputs
    if _uniform_constant_value(num) != 1:
        return None
    den_match = _match_one_plus_exp_neg(den)
    if den_match is None:
        return None
    x, inner = den_match
    return x, inner | {node}


def _match_unshifted_logsumexp(
    log_node: Node,
) -> tuple[Node, tuple[int, ...], bool, frozenset[Node]] | None:
    """Match ``log(reduce_sum(exp(x), axes))`` (with optional keepdims reshape)."""
    if log_node.op != "log":
        return None
    cur = log_node.inputs[0]
    absorbed = {log_node}
    keepdims_reshaped = False
    if cur.op == "reshape" and cur.inputs[0].op == "reduce":
        absorbed.add(cur)
        cur = cur.inputs[0]
        keepdims_reshaped = True
    if cur.op != "reduce":
        return None
    axes = tuple(cur.attrs["axes"])
    exp_node = cur.inputs[0]
    if exp_node.op != "exp":
        return None
    absorbed.update((cur, exp_node))
    return exp_node.inputs[0], axes, keepdims_reshaped, frozenset(absorbed)


def _unwrap_broadcast_of(
    node: Node,
    target: Node,
    hashes: Mapping[Node, str] | None = None,
) -> bool:
    """Return True if ``node`` is ``target`` (or structurally identical) via reshape/broadcast."""
    target_hash = hashes.get(target) if hashes is not None else None
    cur = node
    seen: set[Node] = set()
    while cur not in seen:
        if cur is target:
            return True
        if target_hash is not None and hashes is not None and hashes.get(cur) == target_hash:
            return True
        seen.add(cur)
        if cur.op in ("broadcast", "reshape") and len(cur.inputs) == 1:
            cur = cur.inputs[0]
            continue
        break
    return False


def _match_shifted_diff(
    node: Node,
    shift_root: Node,
    hashes: Mapping[Node, str] | None = None,
) -> Node | None:
    """Return ``x`` if ``node`` equals ``x - broadcast(shift_root)``."""
    if node.op != "add" or len(node.inputs) != 2:
        return None
    a, b = node.inputs
    ca = Fraction(*node.attrs["coefficients"][0])
    cb = Fraction(*node.attrs["coefficients"][1])
    if ca == 1 and cb == -1 and _unwrap_broadcast_of(b, shift_root, hashes):
        return a
    if cb == 1 and ca == -1 and _unwrap_broadcast_of(a, shift_root, hashes):
        return b
    return None


def _is_symmetric_matrix(node: Node) -> bool:
    """Return True if ``node`` is a rank-2 tensor with declared transpose symmetry ``+1``."""
    if len(node.spec.indices) != 2:
        return False
    return any(
        s.permutation == (1, 0) and s.sign == 1 and not s.conjugate
        for s in node.spec.symmetries
    )


def _match_symmetric_quadratic(
    node: Node,
) -> tuple[Node, Node, Fraction, Node | None, frozenset[Node]] | None:
    """Match ``c * x^T A x`` for a symmetric matrix ``A``.

    Recognizes both:
    - 3-operand ``einsum('i,ij,j->', x, A, x)`` (any operand order)
    - 2-step ``einsum('i,i->', x, einsum('ij,j->i', A, x))``
    """
    if node.op != "einsum" or node.attrs["output"] != ():
        return None
    coeff = Fraction(*node.attrs["coefficient"])
    labels = node.attrs["labels"]
    inputs = node.inputs

    # Case 1: 3-operand einsum with two identical vector operands and a symmetric matrix
    if len(inputs) == 3:
        mat_positions = [i for i, inp in enumerate(inputs) if len(labels[i]) == 2]
        vec_positions = [i for i, inp in enumerate(inputs) if len(labels[i]) == 1]
        if len(mat_positions) == 1 and len(vec_positions) == 2:
            mi = mat_positions[0]
            v0, v1 = vec_positions
            A = inputs[mi]
            if (
                inputs[v0] is inputs[v1]
                and _is_symmetric_matrix(A)
                and set(labels[mi]) == {labels[v0][0], labels[v1][0]}
                and labels[mi][0] != labels[mi][1]
            ):
                return inputs[v0], A, coeff, None, frozenset((node,))

    # Case 2: 2-operand dot product einsum('i,i->', x, Ax) where Ax = einsum('ij,j->i', A, x)
    if len(inputs) == 2 and len(labels[0]) == 1 and labels[0] == labels[1]:
        for side in (0, 1):
            x = inputs[side]
            other = inputs[1 - side]
            if (
                other.op == "einsum"
                and len(other.inputs) == 2
                and len(other.attrs["output"]) == 1
            ):
                o_lbls = other.attrs["labels"]
                o_out = other.attrs["output"][0]
                for mat_side in (0, 1):
                    A = other.inputs[mat_side]
                    vec = other.inputs[1 - mat_side]
                    m_lbl = o_lbls[mat_side]
                    v_lbl = o_lbls[1 - mat_side]
                    if (
                        vec is x
                        and len(m_lbl) == 2
                        and len(v_lbl) == 1
                        and m_lbl[0] != m_lbl[1]
                        and _is_symmetric_matrix(A)
                        and set(m_lbl) == {o_out, v_lbl[0]}
                    ):
                        total_coeff = coeff * Fraction(*other.attrs["coefficient"])
                        return x, A, total_coeff, other, frozenset((node, other))
    return None


def _match_node(
    node: Node, hashes: Mapping[Node, str] | None = None
) -> SpecialDerivativeMatch | None:
    """Try matching one special-derivative pattern rooted at ``node``."""
    if node.spec.dtype not in ("float32", "float64"):
        return None

    # SAD001 (shifted) & SAD006 (shifted): m + log(sum(exp(x - m))) or m + log(exp(x - m) + exp(y - m))
    if node.op == "add" and len(node.inputs) == 2:
        ca = Fraction(*node.attrs["coefficients"][0])
        cb = Fraction(*node.attrs["coefficients"][1])
        if ca == 1 and cb == 1:
            for side in (0, 1):
                m_node = node.inputs[side]
                log_node = node.inputs[1 - side]
                if log_node.op != "log":
                    continue
                # Shifted LogSumExp: m + log(reduce_sum(exp(x - m), axes))
                lse = _match_unshifted_logsumexp(log_node)
                if lse is not None:
                    shifted_arg, axes, keepdims_reshaped, inner_abs = lse
                    x = _match_shifted_diff(shifted_arg, m_node, hashes)
                    if x is not None:
                        return SpecialDerivativeMatch(
                            rule_code="SAD001",
                            kind="logsumexp",
                            root=node,
                            inputs=(x,),
                            absorbed=inner_abs | {node, shifted_arg},
                            requires_where=False,
                            aux=(
                                ("axes", axes),
                                ("keepdims_reshaped", keepdims_reshaped),
                            ),
                        )
                # Shifted LogAddExp: m + log(exp(x - m) + exp(y - m))
                inner_add = log_node.inputs[0]
                if (
                    inner_add.op == "add"
                    and len(inner_add.inputs) == 2
                    and Fraction(*inner_add.attrs["coefficients"][0]) == 1
                    and Fraction(*inner_add.attrs["coefficients"][1]) == 1
                    and inner_add.inputs[0].op == "exp"
                    and inner_add.inputs[1].op == "exp"
                ):
                    dx_node = inner_add.inputs[0].inputs[0]
                    dy_node = inner_add.inputs[1].inputs[0]
                    x = _match_shifted_diff(dx_node, m_node, hashes)
                    y = _match_shifted_diff(dy_node, m_node, hashes)
                    if x is not None and y is not None and x is not y:
                        return SpecialDerivativeMatch(
                            rule_code="SAD006",
                            kind="logaddexp",
                            root=node,
                            inputs=(x, y),
                            absorbed=frozenset(
                                (
                                    node,
                                    log_node,
                                    inner_add,
                                    inner_add.inputs[0],
                                    inner_add.inputs[1],
                                    dx_node,
                                    dy_node,
                                )
                            ),
                            requires_where=False,
                        )

    # SAD001 (unshifted): log(reduce_sum(exp(x), axes))
    lse = _match_unshifted_logsumexp(node)
    if lse is not None:
        x, axes, keepdims_reshaped, inner_abs = lse
        return SpecialDerivativeMatch(
            rule_code="SAD001",
            kind="logsumexp",
            root=node,
            inputs=(x,),
            absorbed=inner_abs,
            requires_where=False,
            aux=(("axes", axes), ("keepdims_reshaped", keepdims_reshaped)),
        )

    # SAD002: Softplus log(1 + exp(x))
    if node.op == "log":
        sp = _match_one_plus_exp(node.inputs[0])
        if sp is not None:
            x, inner = sp
            return SpecialDerivativeMatch(
                rule_code="SAD002",
                kind="softplus",
                root=node,
                inputs=(x,),
                absorbed=inner | {node},
                requires_where=False,
            )
        # SAD006 (unshifted): log(exp(x) + exp(y))
        inner_add = node.inputs[0]
        if (
            inner_add.op == "add"
            and len(inner_add.inputs) == 2
            and Fraction(*inner_add.attrs["coefficients"][0]) == 1
            and Fraction(*inner_add.attrs["coefficients"][1]) == 1
            and inner_add.inputs[0].op == "exp"
            and inner_add.inputs[1].op == "exp"
        ):
            x = inner_add.inputs[0].inputs[0]
            y = inner_add.inputs[1].inputs[0]
            if x is not y:
                return SpecialDerivativeMatch(
                    rule_code="SAD006",
                    kind="logaddexp",
                    root=node,
                    inputs=(x, y),
                    absorbed=frozenset(
                        (node, inner_add, inner_add.inputs[0], inner_add.inputs[1])
                    ),
                    requires_where=False,
                )

    # SAD003: Sigmoid 1 / (1 + exp(-x))
    sig = _match_sigmoid_node(node)
    if sig is not None:
        x, inner = sig
        return SpecialDerivativeMatch(
            rule_code="SAD003",
            kind="sigmoid",
            root=node,
            inputs=(x,),
            absorbed=inner,
            requires_where=False,
        )

    # SAD004: SiLU / Swish: x / (1 + exp(-x)) or x * sigmoid(x)
    if node.op == "divide":
        num, den = node.inputs
        den_match = _match_one_plus_exp_neg(den)
        if den_match is not None and den_match[0] is num:
            return SpecialDerivativeMatch(
                rule_code="SAD004",
                kind="silu",
                root=node,
                inputs=(num,),
                absorbed=den_match[1] | {node},
                requires_where=False,
                aux=(("denom", den),),
            )
        # SAD007: Sinc sin(x) / x
        if num.op == "sin" and num.inputs[0] is den:
            return SpecialDerivativeMatch(
                rule_code="SAD007",
                kind="sinc",
                root=node,
                inputs=(den,),
                absorbed=frozenset((node, num)),
                requires_where=True,
            )
        # SAD008: (exp(x) - 1) / x
        expm1_match = _match_add_with_const(num, Fraction(-1))
        if expm1_match is not None:
            exp_node, coeff = expm1_match
            if coeff == 1 and exp_node.op == "exp" and exp_node.inputs[0] is den:
                return SpecialDerivativeMatch(
                    rule_code="SAD008",
                    kind="expm1_over_x",
                    root=node,
                    inputs=(den,),
                    absorbed=frozenset((node, num, exp_node)),
                    requires_where=True,
                )
        # SAD013: Partition-of-unity / normalized weights p / broadcast(sum(p, axes))
        cur_den = den
        den_chain: set[Node] = {node}
        bcast_node: Node | None = None
        if cur_den.op == "broadcast" and len(cur_den.inputs) == 1:
            bcast_node = cur_den
            den_chain.add(cur_den)
            cur_den = cur_den.inputs[0]
        bcast_input = cur_den
        # Unwrap any chain of singleton-only reshapes (for example Array API
        # keepdims=True followed by broadcast singleton-stripping) while
        # guaranteeing non-unit axes are never split, merged, or reordered.
        valid_reshapes = True
        while cur_den.op == "reshape" and len(cur_den.inputs) == 1:
            prev_den = cur_den.inputs[0]
            if tuple(d for d in cur_den.spec.shape if d > 1) != tuple(
                d for d in prev_den.spec.shape if d > 1
            ):
                valid_reshapes = False
                break
            den_chain.add(cur_den)
            cur_den = prev_den
        if valid_reshapes and cur_den.op == "reduce" and len(cur_den.inputs) == 1:
            red_axes = tuple(cur_den.attrs["axes"])
            red_arg = cur_den.inputs[0]
            same_num = red_arg is num or (
                hashes is not None and hashes.get(red_arg) == hashes.get(num)
            )
            if red_axes and same_num:
                num_shape = num.spec.shape
                non_unit_kept = tuple(
                    pos
                    for pos, ext in enumerate(num_shape)
                    if pos not in red_axes and ext > 1
                )
                if bcast_node is not None:
                    # Verify that the broadcast maps each kept non-unit axis
                    # back to its exact original axis position in ``num``.
                    bcast_axes = tuple(bcast_node.attrs["axes"])
                    mapped_non_unit = tuple(
                        bcast_axes[pos]
                        for pos, ext in enumerate(bcast_input.spec.shape)
                        if ext > 1
                    )
                    aligned = mapped_non_unit == non_unit_kept
                else:
                    # Without a broadcast, den already shares num's indices,
                    # which is only a valid normalization when every reduced
                    # axis has extent 1.
                    aligned = all(num_shape[pos] == 1 for pos in red_axes)
                if aligned:
                    den_chain.add(cur_den)
                    return SpecialDerivativeMatch(
                        rule_code="SAD013",
                        kind="normalized_weights",
                        root=node,
                        inputs=(num,),
                        absorbed=frozenset(den_chain),
                        requires_where=False,
                        aux=(
                            ("axes", red_axes),
                            ("sum_bcast", den),
                        ),
                    )

    if node.op == "multiply":
        left, right = node.inputs
        # SAD004: x * sigmoid(x) or sigmoid(x) * x
        for side in (0, 1):
            x_cand = node.inputs[side]
            s_cand = node.inputs[1 - side]
            s_match = _match_sigmoid_node(s_cand)
            if s_match is not None and s_match[0] is x_cand:
                return SpecialDerivativeMatch(
                    rule_code="SAD004",
                    kind="silu",
                    root=node,
                    inputs=(x_cand,),
                    absorbed=s_match[1] | {node},
                    requires_where=False,
                    aux=(("sigmoid_node", s_cand),),
                )
        # SAD009: x * log(x) or log(x) * x
        for side in (0, 1):
            x_cand = node.inputs[side]
            log_cand = node.inputs[1 - side]
            if log_cand.op == "log" and log_cand.inputs[0] is x_cand:
                return SpecialDerivativeMatch(
                    rule_code="SAD009",
                    kind="entropy_xlogx",
                    root=node,
                    inputs=(x_cand,),
                    absorbed=frozenset((node, log_cand)),
                    requires_where=False,
                    aux=(("log_node", log_cand),),
                )

    # SAD005: Safe Euclidean norm sqrt(reduce_sum(x * x, axes)) or sqrt(x * x)
    if node.op == "sqrt":
        inner = node.inputs[0]
        keepdims_reshaped = False
        absorbed_norm = {node}
        if inner.op == "reshape" and inner.inputs[0].op == "reduce":
            absorbed_norm.add(inner)
            inner = inner.inputs[0]
            keepdims_reshaped = True
        if inner.op == "reduce":
            sq = inner.inputs[0]
            if sq.op == "multiply" and sq.inputs[0] is sq.inputs[1]:
                return SpecialDerivativeMatch(
                    rule_code="SAD005",
                    kind="euclidean_norm",
                    root=node,
                    inputs=(sq.inputs[0],),
                    absorbed=frozenset(absorbed_norm | {inner, sq}),
                    requires_where=True,
                    aux=(
                        ("axes", tuple(inner.attrs["axes"])),
                        ("keepdims_reshaped", keepdims_reshaped),
                    ),
                )
        elif inner.op == "multiply" and inner.inputs[0] is inner.inputs[1]:
            return SpecialDerivativeMatch(
                rule_code="SAD005",
                kind="euclidean_norm",
                root=node,
                inputs=(inner.inputs[0],),
                absorbed=frozenset((node, inner)),
                requires_where=True,
                aux=(("axes", ()), ("keepdims_reshaped", False)),
            )

    # SAD010: Symmetric quadratic form c * x^T A x
    quad = _match_symmetric_quadratic(node)
    if quad is not None:
        x, A, total_coeff, ax_node, absorbed_q = quad
        return SpecialDerivativeMatch(
            rule_code="SAD010",
            kind="symmetric_quadratic",
            root=node,
            inputs=(x, A),
            absorbed=absorbed_q,
            requires_where=False,
            aux=(
                ("coefficient", (total_coeff.numerator, total_coeff.denominator)),
                ("ax_node", ax_node),
            ),
        )

    return None


def recognize_special_derivatives(
    program: Program,
    *,
    include_singularity_guards: bool = False,
) -> dict[Node, SpecialDerivativeMatch]:
    """Scan a TensorIR ``Program`` and return non-overlapping special-derivative matches.

    Matches are keyed by their root :class:`Node`. Larger composite patterns
    (such as shifted ``logsumexp`` or ``silu = x * sigmoid(x)``) take precedence
    over nested sub-patterns (such as the inner ``sigmoid``), and any internal
    node with external consumers outside the matched subgraph stays intact.
    """
    live = program.live_nodes
    consumers: dict[Node, set[Node]] = defaultdict(set)
    for node in live:
        for child in node.inputs:
            consumers[child].add(node)
    pinned = set(program.outputs.values())

    from .ir import _generic_spec

    hashes = node_hashes(live)
    candidates: dict[Node, SpecialDerivativeMatch] = {}
    for node in live:
        match = _match_node(node, hashes)
        if match is None:
            continue
        if match.requires_where and (
            not include_singularity_guards
            or not _generic_spec(node.spec)
            or any(not _generic_spec(inp.spec) for inp in match.inputs)
        ):
            continue
        candidates[node] = match

    # Prefer outer matches in reverse topological order so composite patterns
    # (e.g. silu = x * sigmoid(x) or shifted logsumexp) win over inner parts.
    selected: dict[Node, SpecialDerivativeMatch] = {}
    claimed_internal: set[Node] = set()
    for node in reversed(live):
        match = candidates.get(node)
        if match is None or node in claimed_internal:
            continue
        internal = match.absorbed - {node}
        if internal & claimed_internal:
            continue
        # Only claim internal nodes that are NOT pinned outputs and NOT needed
        # by any pinned/external node outside this match.
        protected: set[Node] = set()
        stack = [
            n
            for n in internal
            if n in pinned or not (consumers[n] <= match.absorbed)
        ]
        while stack:
            cur = stack.pop()
            if cur in protected:
                continue
            protected.add(cur)
            for ch in cur.inputs:
                if ch in internal:
                    stack.append(ch)
        exclusive_internal = frozenset(internal - protected)
        selected[node] = replace(
            match,
            absorbed=exclusive_internal | {node},
        )
        claimed_internal.update(exclusive_internal)
    return selected


# ---------------------------------------------------------------------------
# JVP / VJP graph emitters for recognized special derivatives
# ---------------------------------------------------------------------------


def _broadcast_reduced(
    reduced: Node,
    target: Node,
    axes: tuple[int, ...],
    keepdims_reshaped: bool,
) -> Node:
    """Broadcast a reduced node (with or without keepdims) back to ``target``'s shape."""
    if not axes:
        return reduced
    source = reduced
    if keepdims_reshaped:
        kept_indices = tuple(
            idx for pos, idx in enumerate(target.spec.indices) if pos not in axes
        )
        source = reshape(reduced, kept_indices)
    kept_positions = tuple(
        pos for pos in range(len(target.spec.indices)) if pos not in axes
    )
    return broadcast(source, target.spec.indices, kept_positions)


def _special_local_factor(match: SpecialDerivativeMatch) -> Node:
    """Build the local scalar/elementwise derivative factor for unary special patterns."""
    kind = match.kind
    root = match.root
    x = match.inputs[0]
    dtype = root.spec.dtype
    aux = match.aux_map

    if kind == "softplus":
        # d/dx log(1 + exp(x)) = 1 - exp(-y); overflow-free for all real x.
        one = _broadcast_scalar(1, root)
        neg_y = add(root, coefficients=(-1,))
        return add(one, exp(neg_y), coefficients=(1, -1))

    if kind == "sigmoid":
        # d/dx sigmoid(x) = y * (1 - y)
        one = _broadcast_scalar(1, root)
        return multiply(root, add(one, root, coefficients=(1, -1)))

    if kind == "silu":
        # d/dx (x * s) = s * (1 + x * (1 - s))
        s = aux.get("sigmoid_node")
        if s is None:
            s = divide(_broadcast_scalar(1, x), aux["denom"])
        one = _broadcast_scalar(1, x)
        return multiply(s, add(one, multiply(x, add(one, s, coefficients=(1, -1)))))

    if kind == "entropy_xlogx":
        # d/dx (x * log(x)) = log(x) + 1
        return add(aux["log_node"], _broadcast_scalar(1, x))

    if kind == "sinc":
        # Smooth removable-singularity derivative through x = 0:
        # Taylor: -x/3 + x^3/30 for |x| < eps; exact: (x cos(x) - sin(x)) / x^2
        eps_sq = Fraction(1, 10**8) if dtype == "float64" else Fraction(1, 10**4)
        x2 = multiply(x, x)
        small = compare("less", x2, _broadcast_scalar(eps_sq, x))
        safe_x = where(small, _broadcast_scalar(1, x), x)
        safe_x2 = multiply(safe_x, safe_x)
        taylor = add(
            x,
            multiply(x2, x),
            coefficients=(Fraction(-1, 3), Fraction(1, 30)),
        )
        exact = divide(
            add(multiply(safe_x, cos(safe_x)), sin(safe_x), coefficients=(1, -1)),
            safe_x2,
        )
        return where(small, taylor, exact)

    if kind == "expm1_over_x":
        # Smooth removable-singularity derivative of (exp(x) - 1) / x through x = 0:
        # Taylor: 1/2 + x/3 + x^2/8 + x^3/30; exact: ((x - 1) exp(x) + 1) / x^2
        eps_sq = Fraction(1, 10**8) if dtype == "float64" else Fraction(1, 10**4)
        x2 = multiply(x, x)
        x3 = multiply(x2, x)
        small = compare("less", x2, _broadcast_scalar(eps_sq, x))
        safe_x = where(small, _broadcast_scalar(1, x), x)
        safe_x2 = multiply(safe_x, safe_x)
        one = _broadcast_scalar(1, x)
        taylor = add(
            one,
            x,
            x2,
            x3,
            coefficients=(
                Fraction(1, 2),
                Fraction(1, 3),
                Fraction(1, 8),
                Fraction(1, 30),
            ),
        )
        exact = divide(
            add(
                multiply(add(safe_x, one, coefficients=(1, -1)), exp(safe_x)),
                one,
            ),
            safe_x2,
        )
        return where(small, taylor, exact)

    raise AssertionError(f"unexpected unary special derivative kind: {kind!r}")


def emit_special_jvp(
    match: SpecialDerivativeMatch,
    input_tangents: Sequence[Node | None],
) -> Node | None:
    """Emit the specialized forward-mode JVP graph for ``match``."""
    kind = match.kind
    root = match.root
    aux = match.aux_map

    if kind == "logsumexp":
        dx = input_tangents[0]
        if dx is None:
            return None
        x = match.inputs[0]
        axes = aux["axes"]
        keepdims = aux["keepdims_reshaped"]
        lse_bcast = _broadcast_reduced(root, x, axes, keepdims)
        prob = exp(add(x, lse_bcast, coefficients=(1, -1)))
        res = reduce_sum(multiply(prob, dx), axes)
        return reshape(res, root.spec.indices) if keepdims else res

    if kind == "logaddexp":
        dx, dy = input_tangents
        if dx is None and dy is None:
            return None
        x, y = match.inputs
        terms: list[Node] = []
        if dx is not None:
            wx = exp(add(x, root, coefficients=(1, -1)))
            terms.append(multiply(wx, dx))
        if dy is not None:
            wy = exp(add(y, root, coefficients=(1, -1)))
            terms.append(multiply(wy, dy))
        return terms[0] if len(terms) == 1 else add(*terms)

    if kind == "euclidean_norm":
        dx = input_tangents[0]
        if dx is None:
            return None
        x = match.inputs[0]
        axes = aux["axes"]
        keepdims = aux["keepdims_reshaped"]
        zero_r = _broadcast_scalar(0, root)
        one_r = _broadcast_scalar(1, root)
        pos = compare("greater", root, zero_r)
        safe_norm = where(pos, root, one_r)
        safe_norm_bcast = _broadcast_reduced(safe_norm, x, axes, keepdims)
        unit = divide(x, safe_norm_bcast)
        dot = (
            reduce_sum(multiply(unit, dx), axes) if axes else multiply(unit, dx)
        )
        if keepdims and axes:
            dot = reshape(dot, root.spec.indices)
        return where(pos, dot, zero_r)

    if kind == "symmetric_quadratic":
        dx, dA = input_tangents
        if dx is None and dA is None:
            return None
        x, A = match.inputs
        coeff = Fraction(*aux["coefficient"])
        ax_node = aux["ax_node"]
        terms = []
        if dx is not None:
            if ax_node is not None:
                # Re-use already computed A @ x and scale by 2 * outer_coeff!
                ax_coeff = Fraction(*ax_node.attrs["coefficient"])
                scale = (2 * coeff) / ax_coeff
                terms.append(einsum("i,i->", ax_node, dx, coefficient=scale))
            else:
                grad_vec = einsum("ij,j->i", A, x, coefficient=2 * coeff)
                terms.append(einsum("i,i->", grad_vec, dx))
        if dA is not None:
            terms.append(einsum("i,ij,j->", x, dA, x, coefficient=coeff))
        return terms[0] if len(terms) == 1 else add(*terms)

    if kind == "normalized_weights":
        dx = input_tangents[0]
        if dx is None:
            return None
        axes = aux["axes"]
        sum_bcast = aux["sum_bcast"]
        sum_dx = reduce_sum(dx, axes)
        sum_dx_bcast = _broadcast_reduced(sum_dx, root, axes, False)
        return divide(
            add(dx, multiply(root, sum_dx_bcast), coefficients=(1, -1)),
            sum_bcast,
        )

    # Unary elementwise special patterns: softplus, sigmoid, silu, entropy_xlogx, sinc, expm1_over_x
    dx = input_tangents[0]
    if dx is None:
        return None
    factor = _special_local_factor(match)
    return multiply(factor, dx)


def emit_special_vjp(
    match: SpecialDerivativeMatch,
    bar: Node,
    active: Sequence[bool],
) -> list[Node | None]:
    """Emit the specialized reverse-mode VJP cotangent contributions for ``match``."""
    kind = match.kind
    root = match.root
    aux = match.aux_map

    if kind == "logsumexp":
        if not active[0]:
            return [None]
        x = match.inputs[0]
        axes = aux["axes"]
        keepdims = aux["keepdims_reshaped"]
        lse_bcast = _broadcast_reduced(root, x, axes, keepdims)
        bar_bcast = _broadcast_reduced(bar, x, axes, keepdims)
        prob = exp(add(x, lse_bcast, coefficients=(1, -1)))
        return [multiply(bar_bcast, prob)]

    if kind == "logaddexp":
        x, y = match.inputs
        out: list[Node | None] = [None, None]
        if active[0]:
            wx = exp(add(x, root, coefficients=(1, -1)))
            out[0] = multiply(bar, wx)
        if active[1]:
            wy = exp(add(y, root, coefficients=(1, -1)))
            out[1] = multiply(bar, wy)
        return out

    if kind == "euclidean_norm":
        if not active[0]:
            return [None]
        x = match.inputs[0]
        axes = aux["axes"]
        keepdims = aux["keepdims_reshaped"]
        zero_r = _broadcast_scalar(0, root)
        one_r = _broadcast_scalar(1, root)
        pos = compare("greater", root, zero_r)
        safe_norm = where(pos, root, one_r)
        masked_bar = where(pos, divide(bar, safe_norm), zero_r)
        masked_bar_bcast = _broadcast_reduced(masked_bar, x, axes, keepdims)
        return [multiply(masked_bar_bcast, x)]

    if kind == "symmetric_quadratic":
        x, A = match.inputs
        coeff = Fraction(*aux["coefficient"])
        ax_node = aux["ax_node"]
        out_q: list[Node | None] = [None, None]
        if active[0]:
            if ax_node is not None:
                ax_coeff = Fraction(*ax_node.attrs["coefficient"])
                scale = (2 * coeff) / ax_coeff
                grad_vec = (
                    ax_node
                    if scale == 1
                    else add(ax_node, coefficients=(scale,))
                )
            else:
                grad_vec = einsum("ij,j->i", A, x, coefficient=2 * coeff)
            bar_bcast = broadcast(bar, x.spec.indices, ())
            out_q[0] = multiply(bar_bcast, grad_vec)
        if active[1]:
            outer_xx = einsum("i,j->ij", x, x, coefficient=coeff)
            bar_bcast_a = broadcast(bar, A.spec.indices, ())
            out_q[1] = multiply(bar_bcast_a, outer_xx)
        return out_q

    if kind == "normalized_weights":
        if not active[0]:
            return [None]
        axes = aux["axes"]
        sum_bcast = aux["sum_bcast"]
        dot_wb = reduce_sum(multiply(root, bar), axes)
        dot_bcast = _broadcast_reduced(dot_wb, root, axes, False)
        return [divide(add(bar, dot_bcast, coefficients=(1, -1)), sum_bcast)]

    # Unary elementwise special patterns
    if not active[0]:
        return [None]
    factor = _special_local_factor(match)
    return [multiply(bar, factor)]


# ---------------------------------------------------------------------------
# SAD011: Polynomial degree analysis (zero-Hessian affine short-circuit)
# ---------------------------------------------------------------------------

_LINEAR_PRESERVING_OPS = frozenset(
    (
        "add",
        "reduce",
        "transpose",
        "reshape",
        "slice",
        "concat",
        "gather",
        "indexed_gather",
        "scatter_add",
        "segment_sum",
        "broadcast",
        "cast",
        "conjugate",
        "real",
        "imag",
        "complex_compose",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
        "runtime_segment_sum",
        "runtime_segment_broadcast",
        "runtime_cartesian_select",
        "runtime_cartesian_scatter_add",
    )
)

_BILINEAR_OPS = frozenset(("multiply", "einsum", "grouped_einsum"))


def analyze_polynomial_degrees(
    program: Program,
    wrt_inputs: typing.AbstractSet[str],
) -> dict[Node, int | None]:
    """Compute an upper bound on polynomial degree of each node w.r.t. ``wrt_inputs``.

    Returns a mapping ``node -> degree`` where:
    - ``0`` proves the node is constant w.r.t. ``wrt_inputs`` (1st+ derivative is 0).
    - ``1`` proves the node is affine/linear in ``wrt_inputs`` (2nd+ derivative is 0).
    - ``k >= 2`` proves polynomial degree ``<= k`` (``(k+1)``-th derivative is 0).
    - ``None`` indicates non-polynomial or unknown degree.
    """
    degrees: dict[Node, int | None] = {}
    for node in program.nodes:
        op = node.op
        if op == "constant" or op == "stop_gradient":
            degrees[node] = 0
        elif op == "input":
            degrees[node] = 1 if node.attrs["name"] in wrt_inputs else 0
        elif op in _LINEAR_PRESERVING_OPS:
            # Index maps on runtime_* ops are int64 controls (degree 0).
            in_degs = [
                degrees[ch] for ch in node.inputs if ch.spec.dtype != "int64"
            ]
            if any(d is None for d in in_degs):
                degrees[node] = None
            else:
                degrees[node] = max((d for d in in_degs if d is not None), default=0)
        elif op in _BILINEAR_OPS:
            in_degs = [
                degrees[ch] for ch in node.inputs if ch.spec.dtype != "int64"
            ]
            if any(d is None for d in in_degs):
                degrees[node] = None
            else:
                degrees[node] = sum(d for d in in_degs if d is not None)
        elif op == "divide":
            num_d, den_d = degrees[node.inputs[0]], degrees[node.inputs[1]]
            degrees[node] = num_d if (den_d == 0 and num_d is not None) else None
        elif op == "power":
            base_d = degrees[node.inputs[0]]
            exp_val = Fraction(*node.attrs["exponent"])
            # Require exp >= 1 so power(x, 0) never short-circuits past its
            # strict x > 0 runtime domain check during AD.
            if base_d == 0 and exp_val >= 1:
                degrees[node] = 0
            elif base_d is not None and exp_val.denominator == 1 and exp_val >= 1:
                degrees[node] = base_d * exp_val.numerator
            else:
                degrees[node] = None
        else:
            in_degs = [
                degrees[ch]
                for ch in node.inputs
                if ch.spec.dtype not in ("int64", "bool")
            ]
            degrees[node] = 0 if all(d == 0 for d in in_degs) else None
    return degrees


# ---------------------------------------------------------------------------
# SAD012: Variational stationarity / Hellmann--Feynman derivative recognition
# ---------------------------------------------------------------------------


def detect_variational_stationarity(
    program: Program,
    *,
    energy_output: str,
    variational_inputs: Sequence[str],
    feeds: Mapping[str, np.ndarray],
    atol: float = 1e-10,
) -> StationarityReport:
    """Numerically verify ``dE/dc == 0`` for variational parameters ``variational_inputs``."""
    import numpy as np

    from .autodiff import vjp

    res = vjp(
        program,
        feeds,
        {energy_output: np.array(1.0, dtype=program.outputs[energy_output].spec.dtype)},
        inputs=tuple(variational_inputs),
    )
    norms = {
        name: float(np.max(np.abs(val))) if val.size else 0.0
        for name, val in res.input_cotangents.items()
    }
    max_grad = max(norms.values(), default=0.0)
    return StationarityReport(
        stationary=max_grad <= atol,
        max_abs_gradient=max_grad,
        gradients=norms,
        atol=atol,
    )


def hellmann_feynman_derivative(
    program: Program,
    *,
    energy_output: str,
    parameter_inputs: Sequence[str],
    variational_inputs: Sequence[str],
    verify_feeds: Mapping[str, np.ndarray] | None = None,
    atol: float = 1e-10,
) -> Program:
    """Emit the direct Hellmann--Feynman gradient ``dE/dtheta = partial E / partial theta``.

    When ``energy_output`` is variationally stationary with respect to
    ``variational_inputs`` (``dE/dc == 0``), the chain-rule response term
    ``(dE/dc) (dc*/dtheta)`` vanishes identically, avoiding linear-response
    solves. If ``verify_feeds`` is supplied, stationarity is checked fail-closed
    before emitting the reduced gradient program.
    """
    from .ad_program import _rebuild, transpose_program
    from .optimize import optimize

    if verify_feeds is not None:
        report = detect_variational_stationarity(
            program,
            energy_output=energy_output,
            variational_inputs=variational_inputs,
            feeds=verify_feeds,
            atol=atol,
        )
        if not report.stationary:
            raise ValueError(
                f"variational stationarity check failed: max |dE/dc| = "
                f"{report.max_abs_gradient:.3e} > atol={atol:.3e}"
            )

    var_set = set(variational_inputs)
    param_set = set(parameter_inputs)
    if var_set & param_set:
        raise ValueError("parameter_inputs and variational_inputs must be disjoint")

    repl = {}
    for nd in program.nodes:
        if nd.op == "input":
            name = nd.attrs["name"]
            if name in var_set and nd.spec.differentiable:
                repl[nd] = input_tensor(name, replace(nd.spec, differentiable=False))
            elif name in param_set and not nd.spec.differentiable:
                repl[nd] = input_tensor(name, replace(nd.spec, differentiable=True))
    frozen = _rebuild(program, repl) if repl else program
    vjp_prog = transpose_program(
        frozen,
        (energy_output,),
        inputs=tuple(parameter_inputs),
    ).program
    opt = optimize(vjp_prog)
    return Program(
        opt.outputs,
        definitions=opt.definitions,
        provenance={
            **opt.provenance,
            "variational_hellmann_feynman": {
                "energy_output": energy_output,
                "parameter_inputs": list(parameter_inputs),
                "variational_inputs": list(variational_inputs),
                "verified": verify_feeds is not None,
            },
        },
    )


__all__ = [
    "SpecialDerivativeMatch",
    "StationarityReport",
    "analyze_polynomial_degrees",
    "detect_variational_stationarity",
    "emit_special_jvp",
    "emit_special_vjp",
    "hellmann_feynman_derivative",
    "recognize_special_derivatives",
]
