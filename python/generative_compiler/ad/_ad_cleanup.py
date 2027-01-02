"""Layer-2 AD zero-branch pruning, rational-power factoring, and post-AD hook.

Lives in Layer 2 (``ad``) depending strictly on Layer 1 (``ir``), so AD
builders (``ad.ad_program``, ``ad.special_ad``) can prune dead AD zero branches
and factor AD-derived fractional powers without importing Layer 3 (``opt``).

When :mod:`generative_compiler.opt.optimize` is loaded, it registers its full
:func:`optimize` pass via :func:`register_post_ad_optimizer` so higher-order AD
entry points (``hessian_program``, ``hellmann_feynman_derivative``) apply the
full optimization pipeline without introducing an upward ``ad -> opt`` import.
"""

from __future__ import annotations

import math
import struct
import typing
from fractions import Fraction

from ..ir.ir import (
    Node,
    _infer,
    add,
    broadcast,
    constant,
    divide,
    multiply,
    power,
    sqrt,
)
from ..ir.program import Program
from ..ir.types import TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Callable

_POST_AD_OPTIMIZER: Callable[[Program], Program] | None = None


def register_post_ad_optimizer(fn: Callable[[Program], Program]) -> None:
    """Register the Layer-3 ``optimize`` callback invoked after AD construction."""
    global _POST_AD_OPTIMIZER
    _POST_AD_OPTIMIZER = fn


def _apply_post_ad_optimizer(program: Program) -> Program:
    """Apply the registered post-AD optimizer when available, else return ``program``."""
    if _POST_AD_OPTIMIZER is not None:
        return _POST_AD_OPTIMIZER(program)
    return program


def _round_fp(value: Fraction | float, dtype: str) -> float:
    """Round one scalar exactly at the declared TensorIR storage precision."""
    converted = float(value)
    if dtype == "float64":
        return converted
    if dtype == "float32":
        return struct.unpack("=f", struct.pack("=f", converted))[0]
    raise ValueError("constant folding supports floating TensorIR values only")


def prune_ad_zero_branches(program: Program) -> Program:
    """Eliminate dead AD zero branches anchored solely by ``_zero_like`` adds.

    ``ad_program._zero_like(x)`` represents a zero tensor as
    ``add(x, x, coefficients=(0, 0))`` so exact-mode passes can retain domain
    checks. When lowering general AD programs (including PyTorch FX, JAX Jaxpr,
    and Array API graphs) for native execution, dead tangent subgraphs anchored
    by those zero-coefficient sums would otherwise stay live.

    This pass originates zero markers *exclusively* from ``add`` terms with exact
    ``(0, 1)`` coefficients (leaving intentional dynamic-axis anchors such as
    ``x * 0.0`` untouched), drops zero-coefficient add terms, propagates those
    AD zeros through linear/shape/scatter/multiply/einsum ops, and rebuilds the
    reachable DAG.
    """
    repl: dict[Node, Node] = {}
    is_ad_zero: set[Node] = set()

    def _make_zero(spec: TensorSpec) -> Node:
        sc = constant(
            Fraction(0),
            TensorSpec(
                dtype=spec.dtype,
                representation=spec.representation,
                role="constant",
            ),
        )
        return sc if not spec.indices else broadcast(sc, spec.indices, ())

    for node in program.nodes:
        new_in = tuple(repl[ch] for ch in node.inputs)
        op = node.op
        if op == "add":
            coeffs = node.attrs["coefficients"]
            kept_in: list[Node] = []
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
                updated = add(*kept_in, coefficients=tuple(kept_cf))
                repl[node] = updated
                continue
        elif op == "scaled_bilinear":
            a_n, b_n, c_n, d_n, e_n, f_n = new_in
            left_z = a_n in is_ad_zero or b_n in is_ad_zero
            right_z = c_n in is_ad_zero or d_n in is_ad_zero
            if left_z and right_z:
                z = _make_zero(node.spec)
                repl[node] = z
                is_ad_zero.add(z)
                continue
            if left_z or right_z:
                z = _make_zero(node.spec)
                new_in = (
                    z if left_z else a_n,
                    z if left_z else b_n,
                    z if right_z else c_n,
                    z if right_z else d_n,
                    e_n,
                    f_n,
                )
        elif (
            op
            in (
                "divide",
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
            spec = _infer(op, new_in, node.attrs, node.spec)
            repl[node] = Node(op, new_in, spec, node.attributes)

    new_outs = {name: repl[nd] for name, nd in program.outputs.items()}
    return Program(new_outs)


def _int_power_chain(base: Node, exp_pos: int) -> Node:
    """Build a minimal-multiply binary exponentiation chain for ``exp_pos >= 1``."""
    acc: Node | None = None
    cur = base
    n = exp_pos
    while n > 0:
        if n & 1:
            acc = cur if acc is None else multiply(acc, cur)
        n >>= 1
        if n > 0:
            cur = multiply(cur, cur)
    assert acc is not None
    return acc


def _rewrite_rational_powers(
    program: Program,
    *,
    max_denominator: int = 12,
    max_numerator: int = 12,
) -> Program:
    """Rewrite rational ``power`` nodes into shared ``sqrt`` / ``cbrt`` factors."""
    mapping: dict[Node, Node] = {}
    for nd in program.live_nodes:
        if nd.op in ("input", "constant"):
            mapping[nd] = nd
            continue
        ins = tuple(mapping[ch] for ch in nd.inputs)
        if nd.op == "power" and nd.spec.dtype in ("float32", "float64"):
            raw = Fraction(*nd.attrs["exponent"])
            cand = raw.limit_denominator(max_denominator)
            f_raw = _round_fp(raw, nd.spec.dtype)
            f_cand = _round_fp(cand, nd.spec.dtype)
            # Allow up to 2 ULPs of target-dtype rounding so AD-derived exponents
            # like float(1/3) - 1.0 == -2/3 + 1 ULP still match while never
            # snapping distinct fractions or tiny exponents to zero.
            ulp_tol = (
                2.0 * math.ulp(f_cand)
                if nd.spec.dtype == "float64"
                else 2.0 * abs(f_cand) * (2.0**-23)
            )
            if (
                cand.numerator != 0
                and cand.denominator in (1, 2, 3, 4, 6)
                and abs(cand.numerator) <= max_numerator
                and abs(f_raw - f_cand) <= ulp_tol
            ):
                base = ins[0]
                p, q = cand.numerator, cand.denominator
                one_scalar = constant(
                    Fraction(1),
                    TensorSpec(
                        (),
                        dtype=nd.spec.dtype,
                        representation=nd.spec.representation,
                        role="constant",
                    ),
                )
                one = (
                    one_scalar
                    if not base.spec.indices
                    else broadcast(one_scalar, base.spec.indices, ())
                )
                neg = p < 0
                whole, rem = divmod(abs(p), q)
                factor: Node | None = None
                if whole > 0:
                    unit_base = divide(one, base) if neg else base
                    factor = _int_power_chain(unit_base, whole)
                if rem > 0:
                    if q == 2:
                        root = sqrt(base)
                    elif q == 3:
                        root = power(base, Fraction(1, 3))
                    elif q == 4:
                        root = sqrt(sqrt(base))
                    else:  # q == 6
                        root = sqrt(power(base, Fraction(1, 3)))
                    unit_root = divide(one, root) if neg else root
                    rem_node = _int_power_chain(unit_root, rem)
                    factor = rem_node if factor is None else multiply(factor, rem_node)
                assert factor is not None
                mapping[nd] = factor
                continue
        if ins == nd.inputs:
            mapping[nd] = nd
        else:
            spec = _infer(nd.op, ins, nd.attrs, nd.spec)
            mapping[nd] = Node(nd.op, ins, spec, nd.attributes)

    return Program(
        {name: mapping[out] for name, out in program.outputs.items()},
        definitions=program.definitions,
        provenance=program.provenance,
    )
