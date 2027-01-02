"""Demand-driven TensorIR derivative programs for #151 slice B.

The forward and reverse rules in :mod:`generative_compiler.tensor.autodiff` are
reference interpreters.  This module turns the same rules into immutable,
backend-independent :class:`~generative_compiler.tensor.program.Program` DAGs that
can be executed by the CPU interpreter or lowered by the existing
``cuda_plan``/``cuda_execute`` path.

Generation is demand driven: only requested output tangents/cotangents and
only primal nodes on a requested dependency path produce new nodes.  A
requested output with no active tangent becomes an explicit zero-like node,
so provenance never depends on Python control-flow state.

Slice B generates forward and reverse programs for every differentiable
primitive. Non-differentiable comparisons are rebuilt when preserving primal
definitions but reject if selected for AD. Gather/slice use exact incidence
matrices and repeated einsum labels use exact identity projections. Packed
parameters are expanded through an explicit unpack DAG, and their reverse
programs apply the weighted transpose; callers request this with the
``packed=`` mapping. Dense symmetry-constrained inputs
keep their dense storage: forward seeds obey the declared symmetry and reverse
results use a signed-permutation group projector under the dense inner product,
without constructing coordinate-incidence matrices.
"""

from __future__ import annotations

import hashlib
import json
import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from types import MappingProxyType

from ..ir._precision_info import derivative_precision_provenance
from ..ir.ir import (
    COMPARISONS,
    LOGICAL_OPS,
    TRANSCENDENTALS,
    Node,
    _execution_power_exponent,
    _generic_spec,
    add,
    atan2,
    broadcast,
    cast,
    cholesky,
    compare,
    complex_compose,
    concat,
    concat_ranges,
    conjugate,
    constant,
    conv_nd,
    conv_nd_transpose,
    cos,
    cubic_spline_1d,
    divide,
    eigh_values,
    eigh_vectors,
    einsum,
    erf,
    erfc,
    exp,
    expm1,
    external_call,
    external_call_out,
    fft,
    gather,
    get_external_call_vjp,
    grouped_einsum,
    ifft,
    imag_part,
    indexed_gather,
    input_tensor,
    log,
    log1p,
    logical_and,
    logical_not,
    logical_or,
    multiply,
    power,
    prng_normal,
    prng_uniform,
    real_part,
    reduce_sum,
    reshape,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    sampled_contract,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    sin,
    slice_tensor,
    solve,
    sqrt,
    stop_gradient,
    tanh,
    transpose,
    triangular_solve,
    where,
)
from ..ir.program import Program, rebuild_program
from ..ir.region import (
    RegionPolicy,
    region_body_program,
    region_call_multi,
    region_out,
    region_policy,
)
from ..ir.types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Mapping

    from ..tensor.packing import PackedLayout

GENERATION_SCHEMA = "generativeqc.tensor.ad_program"
GENERATION_VERSION = 3
TANGENT_PREFIX = "d_"
COTANGENT_PREFIX = "bar_"
DEFAULT_MAX_ELEMENTS = 1_000_000
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _input_groups(program: Program) -> dict[str, tuple[Node, ...]]:
    """Group declared input occurrences, including disconnected AD arguments."""
    groups: dict[str, list[Node]] = {}
    for node in program.nodes:
        if node.op == "input":
            groups.setdefault(node.attrs["name"], []).append(node)
    return {name: tuple(nodes) for name, nodes in groups.items()}


def _input_nodes(program: Program) -> dict[str, Node]:
    return {name: nodes[0] for name, nodes in _input_groups(program).items()}


def _inverse_permutation(order: typing.Iterable[int]) -> tuple[int, ...]:
    order = tuple(order)
    inverse = [0] * len(order)
    for position, axis in enumerate(order):
        inverse[axis] = position
    return tuple(inverse)


def _select_names(mapping: Mapping, names: typing.Any, label: str) -> dict:
    if names is None:
        return dict(mapping)
    if isinstance(names, str):
        raise TypeError(f"{label} names must be an iterable, not a string")
    selected = {}
    for name in names:
        if not isinstance(name, str) or name not in mapping:
            raise ValueError(f"unknown {label} name: {name!r}")
        if name in selected:
            raise ValueError(f"duplicate {label} name: {name}")
        selected[name] = mapping[name]
    if not selected:
        raise ValueError(f"at least one {label} name is required")
    return selected


def _coefficient(pair: typing.Any) -> Fraction:
    return Fraction(*pair)


def _scale(node: Node, pair: typing.Any) -> Node:
    """Exact scalar multiple through a one-operand add node, eliding exact 1."""
    coeff = _coefficient(pair)
    if coeff == 1:
        return node
    return add(node, coefficients=(coeff,))


def _try_collapse_disjoint_scatter_adds(
    operands: list[Node],
    coefficients: list[Fraction],
    *,
    unwrapped: set[Node] | None = None,
) -> tuple[list[Node], list[Fraction]]:
    """Collapse exact disjoint contiguous ``scatter_add`` partitions into ``concat``.

    Reverse-mode AD of slicing a tensor into disjoint contiguous pieces along
    axis ``ax`` emits one zero-padded ``scatter_add`` per slice and sums them.
    When unit-coefficient ``scatter_add`` terms form an exact contiguous
    partition of ``[0, extent)`` along the same axis, joining their sources via
    ``concat`` is mathematically identical and eliminates sparse zero-padded
    buffers and full-tensor additions.
    """
    from ..ir.ir import MAX_CONCAT_INPUTS

    # Group unit-coefficient contiguous scatter_add terms by axis.
    by_axis: dict[int, list[int]] = {}
    for pos, (op_node, coeff) in enumerate(zip(operands, coefficients, strict=True)):
        if (
            coeff != 1
            or op_node.op != "scatter_add"
            or op_node.spec.symmetries
            or op_node.inputs[0].spec.symmetries
        ):
            continue
        positions = op_node.attrs["positions"]
        if not positions:
            continue
        p0 = int(positions[0])
        if positions != tuple(range(p0, p0 + len(positions))):
            continue
        ax = int(op_node.attrs["axis"])
        if len(positions) != op_node.inputs[0].spec.shape[ax]:
            continue
        by_axis.setdefault(ax, []).append(pos)

    replaced_positions: set[int] = set()
    insertions: dict[int, Node] = {}
    for ax, indices in by_axis.items():
        if len(indices) < 2 or len(indices) > MAX_CONCAT_INPUTS:
            continue
        ref = operands[indices[0]]
        target_axis = ref.spec.indices[ax]
        target_extent = ref.spec.shape[ax]
        # `concat` requires a full positional result axis (no slice offset or selection).
        if (
            target_axis.space.size != target_extent
            or target_axis.start != 0
            or target_axis.selection is not None
        ):
            continue
        # Verify all terms share identical target spec and compatible non-axis source indices.
        ref_src = ref.inputs[0]
        ref_prefix = ref_src.spec.indices[:ax]
        ref_suffix = ref_src.spec.indices[ax + 1 :]
        if any(
            operands[p].spec.indices != ref.spec.indices
            or operands[p].spec.dtype != ref.spec.dtype
            or operands[p].inputs[0].spec.dtype != ref.spec.dtype
            or operands[p].inputs[0].spec.indices[:ax] != ref_prefix
            or operands[p].inputs[0].spec.indices[ax + 1 :] != ref_suffix
            for p in indices
        ):
            continue
        ordered = sorted(indices, key=lambda p: int(operands[p].attrs["positions"][0]))
        cursor = 0
        exact_partition = True
        for p in ordered:
            sa_positions = operands[p].attrs["positions"]
            if int(sa_positions[0]) != cursor:
                exact_partition = False
                break
            cursor += len(sa_positions)
        if not exact_partition or cursor != target_extent:
            continue
        concat_node = concat(
            tuple(operands[p].inputs[0] for p in ordered),
            ax,
            ref.spec.indices[ax],
        )
        if unwrapped is not None:
            for p in ordered:
                unwrapped.add(operands[p])
        first_pos = min(indices)
        replaced_positions.update(indices)
        insertions[first_pos] = concat_node

    if not replaced_positions:
        return operands, coefficients
    new_operands: list[Node] = []
    new_coeffs: list[Fraction] = []
    for pos, (op_node, coeff) in enumerate(zip(operands, coefficients, strict=True)):
        if pos in insertions:
            new_operands.append(insertions[pos])
            new_coeffs.append(Fraction(1))
        elif pos not in replaced_positions:
            new_operands.append(op_node)
            new_coeffs.append(coeff)
    return new_operands, new_coeffs


def _combine(terms: typing.Any, *, unwrapped: set[Node] | None = None) -> Node | None:
    """Exact ordered sum of non-None terms; None means identically zero.

    Folds single-operand scaled ``add`` terms directly into the multi-operand
    linear combination while preserving exact left-to-right summation order.
    When ``unwrapped`` is provided, folded single-operand ``add`` nodes are
    recorded so callers can prune them from non-live definition tables.
    """
    filtered = [term for term in terms if term is not None]
    if not filtered:
        return None
    if len(filtered) == 1:
        return filtered[0]
    operands: list[Node] = []
    coefficients: list[Fraction] = []
    for term in filtered:
        if term.op == "add" and len(term.inputs) == 1:
            if unwrapped is not None:
                unwrapped.add(term)
            operands.append(term.inputs[0])
            coefficients.append(_coefficient(term.attrs["coefficients"][0]))
        else:
            operands.append(term)
            coefficients.append(Fraction(1))
    operands, coefficients = _try_collapse_disjoint_scatter_adds(
        operands, coefficients, unwrapped=unwrapped
    )
    if len(operands) == 1 and coefficients[0] == 1:
        return operands[0]
    return add(*operands, coefficients=tuple(coefficients))


def _zero_like(node: Node) -> Node:
    """A zero tensor with the same logical type, retaining its primal node."""
    return add(node, node, coefficients=(0, 0))


def _scaled_partial(node: Node, weight: Node, index: int) -> Node:
    """A weighted partial of the fused primitive, reused by both AD modes."""
    a, b, c, d, e, f = node.inputs
    zero = _zero_like(weight)
    other = (b, a, d, c, node, node)[index]
    if index < 4:
        den1, den2 = e, f
    else:
        scalar = constant(
            1,
            TensorSpec(
                dtype=node.spec.dtype,
                representation=node.spec.representation,
                role="constant",
            ),
        )
        den1, den2 = node.inputs[index], broadcast(scalar, node.spec.indices, ())
    terms = (weight, other, zero, zero) if index < 2 else (zero, zero, weight, other)
    return scaled_bilinear(*terms, den1, den2)


def _equation(labels: typing.Any, output: typing.Any) -> str:
    """Reconstruct an alphabetic equation from canonical integer labels."""
    unique = []
    for operand_labels in labels:
        for label in operand_labels:
            if label not in unique:
                unique.append(label)
    for label in output:
        if label not in unique:
            unique.append(label)
    if len(unique) > len(ALPHABET):
        raise ValueError("einsum equation exceeds the single-character alphabet")
    mapping = {label: ALPHABET[index] for index, label in enumerate(unique)}
    left = ",".join(
        "".join(mapping[label] for label in operand_labels) for operand_labels in labels
    )
    right = "".join(mapping[label] for label in output)
    return f"{left}->{right}"


def derivative_input(node: Node, name: str) -> Node:
    """Create a read-only tangent/cotangent input with the primal logical type."""
    spec = replace(node.spec, role="input", differentiable=False)
    return input_tensor(name, spec)


# Backwards-compatible alias for legacy callers importing ``_derivative_input``.
_derivative_input = derivative_input


def _constant_ones_for_axes(
    operand: Node, axes: typing.Any, *, max_elements: int
) -> Node | None:
    """Create a minimal all-ones operand carrying only missing output labels."""
    axes = tuple(axes)
    if not axes:
        return None
    spec = TensorSpec(
        tuple(operand.spec.indices[axis] for axis in axes),
        dtype=operand.spec.dtype,
        representation=operand.spec.representation,
        role="constant",
    )
    if spec.size > max_elements:
        raise ValueError(
            "demand-driven VJP einsum needs an all-ones operand above the "
            "configured element budget; use the CPU interpreter reference"
        )
    return constant((1,) * spec.size, spec)


def _identity_constant(
    axis: Index, dtype: str, representation: str, *, max_elements: int
) -> Node:
    """Exact identity matrix on one repeated-label orbit."""
    size = axis.extent
    if size * size > max_elements:
        raise ValueError(
            "demand-driven VJP diagonal projection exceeds the configured "
            "element budget; use the CPU interpreter reference"
        )
    row = Index("identity_row", axis.space, axis.start, axis.stop, axis.selection)
    column = Index("identity_col", axis.space, axis.start, axis.stop, axis.selection)
    spec = TensorSpec(
        (row, column),
        dtype=dtype,
        representation=representation,
        role="constant",
    )
    values = tuple(1 if i == j else 0 for i in range(size) for j in range(size))
    return constant(values, spec, structure="identity")


def _transcendental_partial(node: Node, weight: Node) -> Node:
    """Generate weighted partials while retaining the original error boundary."""
    x = node.inputs[0]
    if node.op == "exp":
        return multiply(node, weight)
    if node.op == "expm1":
        # d/dx expm1(x) = exp(x); stays accurate even for large negative x where expm1(x) == -1.
        return multiply(exp(x), weight)
    if node.op == "sin":
        return multiply(cos(x), weight)
    if node.op == "cos":
        return add(multiply(sin(x), weight), coefficients=(-1,))
    if node.op == "tanh":
        scalar_one = constant(
            (1,),
            TensorSpec((), dtype=node.spec.dtype, role="constant"),
        )
        one = (
            scalar_one
            if not node.spec.indices
            else broadcast(scalar_one, node.spec.indices, ())
        )
        slope = add(one, multiply(node, node), coefficients=(1, -1))
        return multiply(slope, weight)
    if node.op in ("erf", "erfc"):
        # d/dx erf(x) = (2/sqrt(pi)) * exp(-x^2); d/dx erfc(x) = -(2/sqrt(pi)) * exp(-x^2)
        c_val = Fraction("1.12837916709551257390")
        if node.op == "erfc":
            c_val = -c_val
        scalar_c = constant(
            (c_val,),
            TensorSpec((), dtype=node.spec.dtype, role="constant"),
        )
        pref = (
            scalar_c
            if not node.spec.indices
            else broadcast(scalar_c, node.spec.indices, ())
        )
        neg_x2 = add(multiply(x, x), coefficients=(-1,))
        return multiply(multiply(pref, exp(neg_x2)), weight)
    if node.op == "sqrt":
        # Keeps sqrt's primal check and rejects the singular derivative at zero.
        return divide(weight, add(node, coefficients=(2,)))
    guard = _zero_like(node)
    if node.op == "log":
        return add(guard, divide(weight, x))
    if node.op == "log1p":
        scalar_one = constant(
            (1,),
            TensorSpec((), dtype=node.spec.dtype, role="constant"),
        )
        one = (
            scalar_one
            if not node.spec.indices
            else broadcast(scalar_one, node.spec.indices, ())
        )
        return add(guard, divide(weight, add(one, x)))
    p = _execution_power_exponent(node.attrs["exponent"], node.spec.dtype)
    if p == 0:
        return add(guard, _zero_like(weight))
    if p == 1:
        return add(guard, weight)
    # Retain the primal check even when its result is not needed by the slope.
    # x**(p-1), rather than x**p/x, preserves slopes after primal underflow.
    partial = add(multiply(weight, power(x, p - 1)), coefficients=(p,))
    return add(guard, partial)


def _grouped_einsum_equation(
    labels: tuple[tuple[int, ...], tuple[int, ...]],
    output: tuple[int, ...],
) -> str:
    """Reconstruct a canonical alphabetic equation string from grouped_einsum attrs."""
    all_labels = sorted({lbl for row in labels for lbl in row} | set(output))
    if len(all_labels) > len(ALPHABET):
        raise ValueError("grouped_einsum exceeds available alphabetic label budget")
    chars = {lbl: ALPHABET[i] for i, lbl in enumerate(all_labels)}
    lhs_str = "".join(chars[lbl] for lbl in labels[0])
    rhs_str = "".join(chars[lbl] for lbl in labels[1])
    out_str = "".join(chars[lbl] for lbl in output)
    return f"{lhs_str},{rhs_str}->{out_str}"


def _swap_last2(node: Node) -> Node:
    rank = len(node.spec.indices)
    perm = (*range(rank - 2), rank - 1, rank - 2)
    return transpose(node, perm)


def _sym_last2(node: Node) -> Node:
    return add(node, _swap_last2(node), coefficients=(Fraction(1, 2), Fraction(1, 2)))


def _batched_matmul(a: Node, b: Node) -> Node:
    """Emit batched matrix product (..., m, k) @ (..., k, n) or (..., m, k) @ (..., k)."""
    rank_a = len(a.spec.indices)
    rank_b = len(b.spec.indices)
    n_batch = rank_a - 2
    batch = ALPHABET[:n_batch]
    m, k, n = ALPHABET[n_batch], ALPHABET[n_batch + 1], ALPHABET[n_batch + 2]
    if rank_b == n_batch + 1:
        return einsum(f"{batch}{m}{k},{batch}{k}->{batch}{m}", a, b)
    return einsum(f"{batch}{m}{k},{batch}{k}{n}->{batch}{m}{n}", a, b)


def _tri_mask_node(
    spec: TensorSpec,
    *,
    lower: bool = True,
    half_diag: bool = False,
    strict: bool = False,
) -> Node:
    """Create a constant triangular mask matching ``spec``'s last two square axes."""
    n = spec.indices[-1].extent
    vals: list[int | Fraction] = []
    for r in range(n):
        for c in range(n):
            if r == c:
                if strict:
                    vals.append(0)
                elif half_diag:
                    vals.append(Fraction(1, 2))
                else:
                    vals.append(1)
            elif (r > c) if lower else (r < c):
                vals.append(1)
            else:
                vals.append(0)
    base_spec = TensorSpec(spec.indices[-2:], dtype=spec.dtype, role="constant")
    base = constant(tuple(vals), base_spec)
    rank = len(spec.indices)
    if rank == 2:
        return base
    return broadcast(base, spec.indices, (rank - 2, rank - 1))


def _eigh_reciprocal_gap(w: Node, mat_spec: TensorSpec) -> Node:
    """Build F[..., k, j] = 1 / (w[..., j] - w[..., k]) when k != j and w_j != w_k, else 0."""
    rank = len(mat_spec.indices)
    n = mat_spec.indices[-1].extent
    batch_axes = tuple(range(rank - 2))
    w_j = broadcast(w, mat_spec.indices, (*batch_axes, rank - 1))
    w_k = broadcast(w, mat_spec.indices, (*batch_axes, rank - 2))
    diff = add(w_j, w_k, coefficients=(1, -1))
    # `compare`/`where` require generic index domains; temporarily re-index
    # scientific domains to positional generic axes if needed.
    is_generic = _generic_spec(mat_spec)
    work_indices = (
        mat_spec.indices
        if is_generic
        else tuple(
            Index(
                f"_eigh_g{i}",
                IndexSpace(f"_array_extent_{idx.extent}", "matrix", idx.extent),
            )
            for i, idx in enumerate(mat_spec.indices)
        )
    )
    work_diff = diff if is_generic else reshape(diff, work_indices)
    zero_s = constant(0, TensorSpec(dtype=mat_spec.dtype, role="constant"))
    one_s = constant(1, TensorSpec(dtype=mat_spec.dtype, role="constant"))
    zero_m = broadcast(zero_s, work_indices, ())
    one_m = broadcast(one_s, work_indices, ())
    off_vals = tuple(0 if r == c else 1 for r in range(n) for c in range(n))
    base_spec = TensorSpec(work_indices[-2:], dtype=mat_spec.dtype, role="constant")
    off_2d = constant(off_vals, base_spec)
    off = off_2d if rank == 2 else broadcast(off_2d, work_indices, (rank - 2, rank - 1))
    # Guard both diagonal and degenerate off-diagonal pairs (diff == 0) from 0/0 or 1/0.
    zero_mask = compare("equal", work_diff, zero_m)
    safe_diff = where(zero_mask, one_m, work_diff)
    safe_num = where(zero_mask, zero_m, off)
    f_work = divide(safe_num, safe_diff)
    return f_work if is_generic else reshape(f_work, mat_spec.indices)


def _conv_nd_grad_weight_graph(
    x: Node,
    bar_y: Node,
    w_spec: TensorSpec,
    strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    dilations: tuple[int, ...],
) -> Node:
    rank = len(x.spec.indices)
    perm = (1, 0, *range(2, rank))
    x_t = transpose(x, perm)
    by_t = transpose(bar_y, perm)
    ranges: list[tuple[int, int]] = [
        (0, x_t.spec.indices[0].extent),
        (0, x_t.spec.indices[1].extent),
    ]
    need_slice = False
    adj_pad: list[tuple[int, int]] = []
    for d_sz, k_sz, o_sz, s, (pl, _ph), dil in zip(
        x.spec.shape[2:],
        w_spec.shape[2:],
        bar_y.spec.shape[2:],
        strides,
        padding,
        dilations,
        strict=True,
    ):
        i_max = (o_sz - 1) * s - pl + (k_sz - 1) * dil
        if i_max < 0:
            zero_s = constant(0, TensorSpec(dtype=w_spec.dtype, role="constant"))
            return broadcast(zero_s, w_spec.indices, ())
        if i_max < d_sz - 1:
            end = i_max + 1
            ranges.append((0, end))
            need_slice = True
            adj_pad.append((pl, 0))
        else:
            ranges.append((0, d_sz))
            adj_pad.append((pl, i_max - (d_sz - 1)))
    x_eff = slice_tensor(x_t, tuple(ranges)) if need_slice else x_t
    out_t_indices = (w_spec.indices[1], w_spec.indices[0], *w_spec.indices[2:])
    gw_t = conv_nd(
        x_eff,
        by_t,
        strides=dilations,
        padding=tuple(adj_pad),
        dilations=strides,
        out_indices=out_t_indices,
    )
    return transpose(gw_t, perm)


def _jvp_graph(node: Node, operand_tangents: typing.Any) -> Node | None:
    """Generate one forward tangent expression, or None for exact zero."""
    if node.op == "add":
        active_pairs = [
            (tangent, _coefficient(coefficient))
            for tangent, coefficient in zip(
                operand_tangents,
                node.attrs["coefficients"],
                strict=True,
            )
            if tangent is not None
        ]
        if not active_pairs:
            return None
        if len(active_pairs) == 1:
            tangent, coeff = active_pairs[0]
            return tangent if coeff == 1 else add(tangent, coefficients=(coeff,))
        return add(
            *(tangent for tangent, _ in active_pairs),
            coefficients=tuple(coeff for _, coeff in active_pairs),
        )
    if node.op == "multiply":
        left, right = node.inputs
        return _combine(
            [
                None
                if operand_tangents[0] is None
                else multiply(operand_tangents[0], right),
                None
                if operand_tangents[1] is None
                else multiply(left, operand_tangents[1]),
            ]
        )
    if node.op == "divide":
        numerator, denominator = node.inputs
        dx, dy = operand_tangents
        if dy is None:
            return None if dx is None else divide(dx, denominator)
        zero = _zero_like(dy)
        return scaled_bilinear(
            zero if dx is None else dx,
            denominator,
            numerator,
            dy,
            denominator,
            denominator,
        )
    if node.op == "cubic_spline_1d":
        tx = operand_tangents[0]
        if tx is None:
            return None
        deriv = int(node.attrs["deriv"])
        if deriv >= 3:
            return _zero_like(node)
        slope = cubic_spline_1d(
            node.inputs[0],
            node.inputs[1],
            Fraction(*node.attrs["lower"]),
            Fraction(*node.attrs["inv_step"]),
            deriv=deriv + 1,
        )
        tx_bcast = broadcast(
            tx,
            node.spec.indices,
            tuple(range(len(node.inputs[0].spec.indices))),
        )
        return multiply(tx_bcast, slope)
    if node.op in ("fft", "ifft"):
        tx = operand_tangents[0]
        if tx is None:
            return None
        fn = fft if node.op == "fft" else ifft
        return fn(tx, axes=node.attrs["axes"], norm=str(node.attrs["norm"]))
    if node.op == "cholesky":
        da = operand_tangents[0]
        if da is None:
            return None
        da_sym = _sym_last2(da)
        t1 = triangular_solve(
            node, da_sym, lower=True, transpose_a=False, unit_diagonal=False
        )
        s = _swap_last2(
            triangular_solve(
                node,
                _swap_last2(t1),
                lower=True,
                transpose_a=False,
                unit_diagonal=False,
            )
        )
        phi = _tri_mask_node(node.spec, lower=True, half_diag=True)
        return _batched_matmul(node, multiply(phi, s))
    if node.op == "triangular_solve":
        da, db = operand_tangents
        if da is None and db is None:
            return None
        lower = bool(node.attrs["lower"])
        trans_a = bool(node.attrs["transpose_a"])
        unit_diag = bool(node.attrs["unit_diagonal"])
        rhs: Node | None = db
        if da is not None:
            mask = _tri_mask_node(node.inputs[0].spec, lower=lower, strict=unit_diag)
            dt = multiply(mask, da)
            dt_op = _swap_last2(dt) if trans_a else dt
            prod_term = _batched_matmul(dt_op, node)
            rhs = (
                add(prod_term, coefficients=(-1,))
                if rhs is None
                else add(rhs, prod_term, coefficients=(1, -1))
            )
        assert rhs is not None
        return triangular_solve(
            node.inputs[0],
            rhs,
            lower=lower,
            transpose_a=trans_a,
            unit_diagonal=unit_diag,
        )
    if node.op == "solve":
        da, db = operand_tangents
        if da is None and db is None:
            return None
        rhs = db
        if da is not None:
            prod_term = _batched_matmul(da, node)
            rhs = (
                add(prod_term, coefficients=(-1,))
                if rhs is None
                else add(rhs, prod_term, coefficients=(1, -1))
            )
        assert rhs is not None
        return solve(node.inputs[0], rhs)
    if node.op == "eigh_values":
        da = operand_tangents[0]
        if da is None:
            return None
        v = eigh_vectors(node.inputs[0])
        da_sym = _sym_last2(da)
        n_batch = len(da.spec.indices) - 2
        b_lbl = ALPHABET[:n_batch]
        p, q, i_l = ALPHABET[n_batch], ALPHABET[n_batch + 1], ALPHABET[n_batch + 2]
        return einsum(
            f"{b_lbl}{p}{i_l},{b_lbl}{p}{q},{b_lbl}{q}{i_l}->{b_lbl}{i_l}", v, da_sym, v
        )
    if node.op == "eigh_vectors":
        da = operand_tangents[0]
        if da is None:
            return None
        w = eigh_values(node.inputs[0])
        da_sym = _sym_last2(da)
        f_mat = _eigh_reciprocal_gap(w, node.spec)
        vt_da_v = _batched_matmul(_batched_matmul(_swap_last2(node), da_sym), node)
        return _batched_matmul(node, multiply(f_mat, vt_da_v))
    if node.op in ("prng_uniform", "prng_normal"):
        return None
    if node.op == "external_call":
        if not any(t is not None for t in operand_tangents):
            return None
        raise ValueError(
            f"external_call {node.attrs['symbol']!r} does not define a forward-mode JVP rule"
        )
    if node.op == "external_call_out":
        if operand_tangents[0] is None:
            return None
        raise ValueError(
            f"external_call_out for {node.inputs[0].attrs['symbol']!r} does not define a forward-mode JVP rule"
        )
    if node.op == "conv_nd":
        dx, dw = operand_tangents
        if dx is None and dw is None:
            return None
        strides = node.attrs["strides"]
        padding = node.attrs["padding"]
        dilations = node.attrs["dilations"]
        out_indices = node.spec.indices
        terms = []
        if dx is not None:
            terms.append(
                conv_nd(
                    dx,
                    node.inputs[1],
                    strides=strides,
                    padding=padding,
                    dilations=dilations,
                    out_indices=out_indices,
                )
            )
        if dw is not None:
            terms.append(
                conv_nd(
                    node.inputs[0],
                    dw,
                    strides=strides,
                    padding=padding,
                    dilations=dilations,
                    out_indices=out_indices,
                )
            )
        return terms[0] if len(terms) == 1 else add(*terms)
    if node.op == "conv_nd_transpose":
        dy, dw = operand_tangents
        if dy is None and dw is None:
            return None
        output_spatial = node.attrs["output_spatial"]
        strides = node.attrs["strides"]
        padding = node.attrs["padding"]
        dilations = node.attrs["dilations"]
        out_indices = node.spec.indices
        terms = []
        if dy is not None:
            terms.append(
                conv_nd_transpose(
                    dy,
                    node.inputs[1],
                    output_spatial=output_spatial,
                    strides=strides,
                    padding=padding,
                    dilations=dilations,
                    out_indices=out_indices,
                )
            )
        if dw is not None:
            terms.append(
                conv_nd_transpose(
                    node.inputs[0],
                    dw,
                    output_spatial=output_spatial,
                    strides=strides,
                    padding=padding,
                    dilations=dilations,
                    out_indices=out_indices,
                )
            )
        return terms[0] if len(terms) == 1 else add(*terms)
    if node.op == "atan2":
        y, x = node.inputs
        dy, dx = operand_tangents
        if dy is None and dx is None:
            return None
        # Use theta = atan2(y, x) so r = x*cos(theta) + y*sin(theta) avoids
        # intermediate x^2 + y^2 overflow/underflow while still rejecting (0, 0).
        cos_t, sin_t = cos(node), sin(node)
        radius = add(multiply(x, cos_t), multiply(y, sin_t))
        one = broadcast(
            constant(
                1,
                TensorSpec(
                    dtype=node.spec.dtype,
                    representation=node.spec.representation,
                    role="constant",
                ),
            ),
            node.spec.indices,
            (),
        )
        zero = _zero_like(node)
        return scaled_bilinear(
            zero if dy is None else dy,
            cos_t,
            zero if dx is None else dx,
            sin_t,
            radius,
            one,
        )
    if node.op == "scaled_bilinear":
        return _combine(
            _scaled_partial(node, tangent, index)
            for index, tangent in enumerate(operand_tangents)
            if tangent is not None
        )
    if node.op == "einsum":
        equation = _equation(node.attrs["labels"], node.attrs["output"])
        terms = []
        for differentiated, tangent in enumerate(operand_tangents):
            if tangent is None:
                continue
            operands = [
                tangent if index == differentiated else operand
                for index, operand in enumerate(node.inputs)
            ]
            terms.append(
                einsum(
                    equation,
                    *operands,
                    coefficient=_coefficient(node.attrs["coefficient"]),
                )
            )
        return _combine(terms)
    if node.op == "concat":
        axis = node.attrs["axis"]
        return concat(
            tuple(
                tangent if tangent is not None else _zero_like(operand)
                for operand, tangent in zip(node.inputs, operand_tangents, strict=True)
            ),
            axis,
            node.spec.indices[axis],
        )
    if node.op == "grouped_einsum":
        lhs, rhs, offsets = node.inputs
        eq = _grouped_einsum_equation(node.attrs["labels"], node.attrs["output"])
        return _combine(
            [
                None
                if operand_tangents[0] is None
                else grouped_einsum(
                    eq,
                    operand_tangents[0],
                    rhs,
                    offsets,
                    node.spec.indices[0],
                    coefficient=Fraction(*node.attrs["coefficient"]),
                ),
                None
                if operand_tangents[1] is None
                else grouped_einsum(
                    eq,
                    lhs,
                    operand_tangents[1],
                    offsets,
                    node.spec.indices[0],
                    coefficient=Fraction(*node.attrs["coefficient"]),
                ),
            ]
        )
    if node.op == "runtime_indexed_max":
        init, source = node.inputs[0], node.inputs[1]
        d_init, d_source = operand_tangents[0], operand_tangents[1]
        if d_init is None and d_source is None:
            return None
        selections = tuple(zip(node.attrs["axes"], node.inputs[2:], strict=True))
        dtype = node.spec.dtype
        zero_out = broadcast(
            constant(0, TensorSpec(dtype=dtype, role="constant")),
            node.spec.indices,
            (),
        )
        one_out = broadcast(
            constant(1, TensorSpec(dtype=dtype, role="constant")),
            node.spec.indices,
            (),
        )
        zero_src = broadcast(
            constant(0, TensorSpec(dtype=dtype, role="constant")),
            source.spec.indices,
            (),
        )
        one_src = broadcast(
            constant(1, TensorSpec(dtype=dtype, role="constant")),
            source.spec.indices,
            (),
        )
        win_init = compare("equal", init, node)
        primal_sel = runtime_indexed_select(node, selections, source.spec.indices[0])
        win_src = compare("equal", source, primal_sel)
        count_init = where(win_init, one_out, zero_out)
        count_src = runtime_indexed_scatter_add(
            where(win_src, one_src, zero_src), selections, node.spec.indices
        )
        counts = add(count_init, count_src)
        terms: list[Node] = []
        if d_init is not None:
            terms.append(where(win_init, d_init, zero_out))
        if d_source is not None:
            terms.append(
                runtime_indexed_scatter_add(
                    where(win_src, d_source, zero_src), selections, node.spec.indices
                )
            )
        total = terms[0] if len(terms) == 1 else add(*terms)
        return divide(total, counts)
    tangent = operand_tangents[0]
    if tangent is None:
        return None
    if node.op == "cast":
        return cast(tangent, node.spec.dtype)
    if node.op in TRANSCENDENTALS:
        return _transcendental_partial(node, tangent)
    if node.op == "transpose":
        axes = node.attrs["axes"]
        if axes == tuple(range(len(axes))):
            return tangent
        return transpose(tangent, axes)
    if node.op == "reshape":
        if tangent.spec.indices == node.spec.indices:
            return tangent
        return reshape(tangent, node.spec.indices)
    if node.op == "slice":
        return slice_tensor(tangent, node.attrs["ranges"])
    if node.op == "gather":
        return gather(tangent, node.attrs["axis"], node.attrs["positions"])
    if node.op == "indexed_gather":
        axis = node.attrs["axis"]
        return indexed_gather(
            tangent, axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "scatter_add":
        axis = node.attrs["axis"]
        return scatter_add(
            tangent, axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "segment_sum":
        axis = node.attrs["axis"]
        return segment_sum(
            tangent, axis, node.attrs["offsets"], node.spec.indices[axis]
        )
    if node.op == "sampled_contract":
        dlhs, drhs = operand_tangents
        lhs, rhs = node.inputs
        rows = node.attrs["row_indices"]
        cols = node.attrs["col_indices"]
        coeff = _coefficient(node.attrs["coefficient"])
        out_idx = node.spec.indices[-1]
        terms: list[Node] = []
        if dlhs is not None:
            terms.append(
                sampled_contract(dlhs, rhs, rows, cols, out_idx, coefficient=coeff)
            )
        if drhs is not None:
            terms.append(
                sampled_contract(lhs, drhs, rows, cols, out_idx, coefficient=coeff)
            )
        return _combine(terms)
    if node.op == "runtime_segment_sum":
        axis = node.attrs["axis"]
        return runtime_segment_sum(
            tangent, node.inputs[1], axis, node.spec.indices[axis]
        )
    if node.op == "runtime_segment_broadcast":
        axis = node.attrs["axis"]
        return runtime_segment_broadcast(
            tangent, node.inputs[1], axis, node.spec.indices[axis]
        )
    if node.op == "runtime_indexed_select":
        return runtime_indexed_select(
            tangent,
            tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
            node.spec.indices[0],
        )
    if node.op == "runtime_indexed_scatter_add":
        return runtime_indexed_scatter_add(
            tangent,
            tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "runtime_cartesian_select":
        return runtime_cartesian_select(
            tangent,
            tuple(
                (axis, mapping, node.spec.indices[axis])
                for axis, mapping in zip(
                    node.attrs["axes"], node.inputs[1:], strict=True
                )
            ),
        )
    if node.op == "runtime_cartesian_scatter_add":
        return runtime_cartesian_scatter_add(
            tangent,
            tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "reduce":
        return reduce_sum(tangent, node.attrs["axes"])
    if node.op in ("stop_gradient", "floor", "round"):
        return None
    if node.op == "broadcast":
        return broadcast(tangent, node.spec.indices, node.attrs["axes"])
    raise ValueError(f"no demand-driven JVP rule for primitive: {node.op}")


def _vjp_einsum(
    node: Node,
    bar: Node,
    active: tuple[bool, ...],
    *,
    max_elements: int,
    primal_sparse_pairs: typing.Mapping[Node, tuple[tuple[int, ...], tuple[int, ...]]]
    | None = None,
) -> list[Node | None]:
    """Build only requested operand adjoints, including diagonal embeddings and structured sparse VJPs."""
    labels = node.attrs["labels"]
    output = node.attrs["output"]
    coefficient = _coefficient(node.attrs["coefficient"])
    all_labels = [
        label for operand_labels in labels for label in operand_labels
    ] + list(output)
    next_label = max(all_labels, default=-1) + 1
    contributions = []
    for differentiated, operand_labels in enumerate(labels):
        if not active[differentiated]:
            contributions.append(None)
            continue
        operand = node.inputs[differentiated]
        # Structured sparse VJP: when differentiating a binary batched matrix
        # contraction Y = A @ X (or A^T @ X) w.r.t. an operand A whose primal
        # StaticSupport proves <= 75% of entries are non-constant, emit a
        # compact ``sampled_contract`` over ONLY the live (row, col) pairs
        # instead of a dense (M, K) contraction.
        if (
            primal_sparse_pairs is not None
            and operand in primal_sparse_pairs
            and len(labels) == 2
            and len(operand_labels) >= 2
            and len(set(operand_labels)) == len(operand_labels)
            and operand.spec.dtype in ("float32", "float64")
            and not operand.spec.symmetries
        ):
            other_idx = 1 - differentiated
            other = node.inputs[other_idx]
            other_labels = labels[other_idx]
            op_batch = operand_labels[:-2]
            op_r, op_c = operand_labels[-2], operand_labels[-1]
            if (
                len(other_labels) == len(operand_labels)
                and len(output) == len(operand_labels)
                and other_labels[:-2] == op_batch
                and output[:-2] == op_batch
                and other_labels[-1] == output[-1]
                and other_labels[-1] not in operand_labels
                and bar.spec.shape[-1] >= 4
            ):
                nz_rows, nz_cols = primal_sparse_pairs[operand]
                m_op, n_op = operand.spec.shape[-2], operand.spec.shape[-1]
                if (output[-2] == op_r and other_labels[-2] == op_c) or (
                    output[-2] == op_c and other_labels[-2] == op_r
                ):
                    transposed_op = output[-2] == op_c
                    sc_rows = nz_cols if transposed_op else nz_rows
                    sc_cols = nz_rows if transposed_op else nz_cols
                    flat_positions = tuple(
                        r * n_op + c for r, c in zip(nz_rows, nz_cols, strict=True)
                    )
                    q_len = len(flat_positions)
                    q_index = Index(
                        f"_svjp_q_{q_len}",
                        IndexSpace(f"_svjp_dim_{q_len}", "auxiliary", q_len),
                    )
                    flat_index = Index(
                        f"_svjp_flat_{m_op * n_op}",
                        IndexSpace(
                            f"_svjp_dim_{m_op * n_op}", "auxiliary", m_op * n_op
                        ),
                    )
                    sc_node = sampled_contract(
                        bar,
                        other,
                        sc_rows,
                        sc_cols,
                        q_index,
                        coefficient=coefficient,
                    )
                    sc_axis = len(sc_node.spec.indices) - 1
                    flat_target = _safe_mapped_axis_index(sc_node, sc_axis, flat_index)
                    scattered = scatter_add(
                        sc_node, sc_axis, flat_positions, flat_target
                    )
                    contributions.append(reshape(scattered, operand.spec.indices))
                    continue
        occurrences = {}
        for axis, label in enumerate(operand_labels):
            occurrences.setdefault(label, []).append(axis)
        fresh = [0] * len(operand_labels)
        first = {}
        for label, axes in occurrences.items():
            if len(axes) == 1:
                fresh[axes[0]] = label
                first[label] = label
            else:
                for axis in axes:
                    fresh[axis] = next_label
                    next_label += 1
                first[label] = fresh[axes[0]]
        adjusted = {}
        for index, other_labels in enumerate(labels):
            if index != differentiated:
                adjusted[index] = tuple(
                    first.get(label, label) for label in other_labels
                )
        identity_nodes, identity_labels = [], []
        for axes in occurrences.values():
            for left_axis, right_axis in pairwise(axes):
                identity_nodes.append(
                    _identity_constant(
                        operand.spec.indices[left_axis],
                        operand.spec.dtype,
                        operand.spec.representation,
                        max_elements=max_elements,
                    )
                )
                identity_labels.append((fresh[left_axis], fresh[right_axis]))
        # A diagonal label can survive in the primal output. Its cotangent
        # axis must follow the same renaming as the other operand axes.
        bar_labels = tuple(first.get(label, label) for label in output)
        present = set(bar_labels)
        for other_labels in adjusted.values():
            present.update(other_labels)
        for pair in identity_labels:
            present.update(pair)
        missing = [label for label in fresh if label not in present]
        missing_axes = [axis for axis, label in enumerate(fresh) if label in missing]
        equation_labels = [bar_labels]
        operands = [bar]
        for index in range(len(labels)):
            if index != differentiated:
                equation_labels.append(adjusted[index])
                operands.append(node.inputs[index])
        for pair, identity in zip(identity_labels, identity_nodes, strict=True):
            equation_labels.append(pair)
            operands.append(identity)
        ones = _constant_ones_for_axes(operand, missing_axes, max_elements=max_elements)
        if ones is not None:
            equation_labels.append(tuple(missing))
            operands.append(ones)
        contributions.append(
            einsum(
                _equation(equation_labels, tuple(fresh)),
                *operands,
                coefficient=coefficient,
            )
        )
    return contributions


def _slice_vjp_node(node: Node, bar: Node, *, max_elements: int) -> Node:
    """Adjoint of a unit-step contiguous slice, skipping unsliced identity axes."""
    del max_elements  # scatter_add is structural and allocates no incidence matrix.
    result = bar
    target_indices = node.inputs[0].spec.indices
    for axis, (start, stop) in enumerate(node.attrs["ranges"]):
        if start == 0 and stop == target_indices[axis].extent:
            continue
        result = scatter_add(
            result,
            axis,
            tuple(range(start, stop)),
            target_indices[axis],
        )
    if result.spec.indices != target_indices:
        result = reshape(result, target_indices)
    return result


def _safe_mapped_axis_index(bar: Node, axis: int, target_index: Index) -> Index:
    """Return ``target_index`` or a uniquely named copy avoiding collisions with ``bar``'s other axes.

    Higher-order AD (``transpose_program`` of a VJP graph) can differentiate through
    ``scatter_add`` / ``indexed_gather`` / ``segment_sum`` where the original input axis
    name already appears on another axis of ``bar``. Renaming only the colliding axis
    preserves exact ``IndexSpace`` identity while upholding unique tensor axis names.
    """
    other_names = {idx.name for pos, idx in enumerate(bar.spec.indices) if pos != axis}
    if target_index.name not in other_names:
        return target_index
    suffix = 0
    while f"{target_index.name}_vjp{suffix}" in other_names:
        suffix += 1
    return replace(target_index, name=f"{target_index.name}_vjp{suffix}")


def _vjp_graph(
    node: Node,
    bar: Node,
    active: tuple[bool, ...],
    *,
    max_elements: int,
    primal_sparse_pairs: typing.Mapping[Node, tuple[tuple[int, ...], tuple[int, ...]]]
    | None = None,
) -> list[Node | None]:
    """Build active operand adjoints; prune before allocating any constants.

    Filtering afterward can exceed the element budget for an unrequested
    diagonal/scatter adjoint even when the requested derivative is scalar.
    """
    if not any(active):
        return [None] * len(node.inputs)
    if node.op == "cast":
        return [cast(bar, node.inputs[0].spec.dtype)]
    if node.op in TRANSCENDENTALS:
        return [_transcendental_partial(node, bar)]
    if node.op == "add":
        return [
            _scale(bar, coefficient) if needed else None
            for coefficient, needed in zip(
                node.attrs["coefficients"], active, strict=True
            )
        ]
    if node.op == "multiply":
        return [
            multiply(bar, node.inputs[1]) if active[0] else None,
            multiply(bar, node.inputs[0]) if active[1] else None,
        ]
    if node.op == "divide":
        numerator, denominator = node.inputs
        denominator_bar = None
        if active[1]:
            zero = _zero_like(bar)
            denominator_bar = scaled_bilinear(
                zero, zero, bar, numerator, denominator, denominator
            )
        return [
            divide(bar, denominator) if active[0] else None,
            denominator_bar,
        ]
    if node.op == "cubic_spline_1d":
        if active[1]:
            raise ValueError("cubic_spline_1d coeffs table is non-differentiable")
        if not active[0]:
            return [None, None]
        deriv = int(node.attrs["deriv"])
        if deriv >= 3:
            return [None, None]
        slope = cubic_spline_1d(
            node.inputs[0],
            node.inputs[1],
            Fraction(*node.attrs["lower"]),
            Fraction(*node.attrs["inv_step"]),
            deriv=deriv + 1,
        )
        prod_node = multiply(bar, slope)
        bar_x = reduce_sum(prod_node, (len(node.inputs[0].spec.indices),))
        return [bar_x, None]
    if node.op in ("fft", "ifft"):
        if not active[0]:
            return [None]
        dual_norm = {
            "backward": "forward",
            "ortho": "ortho",
            "forward": "backward",
        }[str(node.attrs["norm"])]
        adj_fn = ifft if node.op == "fft" else fft
        grad = adj_fn(bar, axes=node.attrs["axes"], norm=dual_norm)
        if not node.inputs[0].spec.is_complex:
            from ..ir.ir import real_part

            grad = real_part(grad)
        return [grad]
    if node.op == "cholesky":
        if not active[0]:
            return [None]
        phi = _tri_mask_node(node.spec, lower=True, half_diag=True)
        p = multiply(phi, _batched_matmul(_swap_last2(node), bar))
        t1 = triangular_solve(
            node, p, lower=True, transpose_a=True, unit_diagonal=False
        )
        g = _swap_last2(
            triangular_solve(
                node, _swap_last2(t1), lower=True, transpose_a=True, unit_diagonal=False
            )
        )
        return [_sym_last2(g)]
    if node.op == "triangular_solve":
        if not (active[0] or active[1]):
            return [None, None]
        lower = bool(node.attrs["lower"])
        trans_a = bool(node.attrs["transpose_a"])
        unit_diag = bool(node.attrs["unit_diagonal"])
        bar_b = triangular_solve(
            node.inputs[0],
            bar,
            lower=lower,
            transpose_a=(not trans_a),
            unit_diagonal=unit_diag,
        )
        bar_a: Node | None = None
        if active[0]:
            n_batch = len(node.inputs[0].spec.indices) - 2
            b_lbl = ALPHABET[:n_batch]
            i_l, j_l, k_l = (
                ALPHABET[n_batch],
                ALPHABET[n_batch + 1],
                ALPHABET[n_batch + 2],
            )
            is_vec = len(node.spec.indices) == n_batch + 1
            if is_vec:
                raw_a = (
                    einsum(
                        f"{b_lbl}{i_l},{b_lbl}{j_l}->{b_lbl}{i_l}{j_l}",
                        node,
                        bar_b,
                        coefficient=-1,
                    )
                    if trans_a
                    else einsum(
                        f"{b_lbl}{i_l},{b_lbl}{j_l}->{b_lbl}{i_l}{j_l}",
                        bar_b,
                        node,
                        coefficient=-1,
                    )
                )
            else:
                raw_a = (
                    einsum(
                        f"{b_lbl}{i_l}{k_l},{b_lbl}{j_l}{k_l}->{b_lbl}{i_l}{j_l}",
                        node,
                        bar_b,
                        coefficient=-1,
                    )
                    if trans_a
                    else einsum(
                        f"{b_lbl}{i_l}{k_l},{b_lbl}{j_l}{k_l}->{b_lbl}{i_l}{j_l}",
                        bar_b,
                        node,
                        coefficient=-1,
                    )
                )
            mask = _tri_mask_node(node.inputs[0].spec, lower=lower, strict=unit_diag)
            bar_a = multiply(mask, raw_a)
        return [bar_a, bar_b if active[1] else None]
    if node.op == "solve":
        if not (active[0] or active[1]):
            return [None, None]
        bar_b = solve(_swap_last2(node.inputs[0]), bar)
        bar_a = None
        if active[0]:
            n_batch = len(node.inputs[0].spec.indices) - 2
            b_lbl = ALPHABET[:n_batch]
            i_l, j_l, k_l = (
                ALPHABET[n_batch],
                ALPHABET[n_batch + 1],
                ALPHABET[n_batch + 2],
            )
            is_vec = len(node.spec.indices) == n_batch + 1
            if is_vec:
                bar_a = einsum(
                    f"{b_lbl}{i_l},{b_lbl}{j_l}->{b_lbl}{i_l}{j_l}",
                    bar_b,
                    node,
                    coefficient=-1,
                )
            else:
                bar_a = einsum(
                    f"{b_lbl}{i_l}{k_l},{b_lbl}{j_l}{k_l}->{b_lbl}{i_l}{j_l}",
                    bar_b,
                    node,
                    coefficient=-1,
                )
        return [bar_a, bar_b if active[1] else None]
    if node.op == "eigh_values":
        if not active[0]:
            return [None]
        v = eigh_vectors(node.inputs[0])
        n_batch = len(node.inputs[0].spec.indices) - 2
        b_lbl = ALPHABET[:n_batch]
        p, q, i_l = ALPHABET[n_batch], ALPHABET[n_batch + 1], ALPHABET[n_batch + 2]
        return [
            einsum(
                f"{b_lbl}{i_l},{b_lbl}{p}{i_l},{b_lbl}{q}{i_l}->{b_lbl}{p}{q}",
                bar,
                v,
                v,
            )
        ]
    if node.op == "eigh_vectors":
        if not active[0]:
            return [None]
        w = eigh_values(node.inputs[0])
        f_mat = _eigh_reciprocal_gap(w, node.spec)
        m_mat = multiply(f_mat, _batched_matmul(_swap_last2(node), bar))
        g = _batched_matmul(_batched_matmul(node, m_mat), _swap_last2(node))
        return [_sym_last2(g)]
    if node.op in ("prng_uniform", "prng_normal"):
        return [None]
    if node.op == "external_call":
        a = node.attrs
        vjp_sym = a.get("vjp_symbol")
        vjp_idxs = a.get("vjp_input_indices")
        if vjp_idxs is None:
            vjp_idxs = tuple(i for i, is_act in enumerate(active) if is_act)
        active_vjp = [idx for idx in vjp_idxs if active[idx]]
        if not active_vjp:
            return [None] * len(node.inputs)
        if vjp_sym is None:
            raise ValueError(
                f"external_call {a['symbol']!r} cannot be differentiated without vjp_symbol"
            )
        opaque = bytes.fromhex(a["opaque_hex"])
        out_grads: list[Node | None] = [None] * len(node.inputs)
        for pos, idx in enumerate(vjp_idxs):
            if not active[idx]:
                continue
            if isinstance(vjp_sym, tuple):
                sym_for_idx = vjp_sym[pos]
            elif len(vjp_idxs) == 1:
                sym_for_idx = vjp_sym
            else:
                sym_for_idx = f"{vjp_sym}_arg{idx}"
            inp = node.inputs[idx]
            out_grads[idx] = external_call(
                sym_for_idx,
                (*node.inputs, bar),
                output_indices=inp.spec.indices,
                output_dtype=inp.spec.dtype,
                opaque=opaque,
            )
        return out_grads
    if node.op == "conv_nd":
        x_nd, w_nd = node.inputs
        strides = node.attrs["strides"]
        padding = node.attrs["padding"]
        dilations = node.attrs["dilations"]
        bar_x = (
            conv_nd_transpose(
                bar,
                w_nd,
                output_spatial=x_nd.spec.shape[2:],
                strides=strides,
                padding=padding,
                dilations=dilations,
                out_indices=x_nd.spec.indices,
            )
            if active[0]
            else None
        )
        bar_w = (
            _conv_nd_grad_weight_graph(
                x_nd, bar, w_nd.spec, strides, padding, dilations
            )
            if active[1]
            else None
        )
        return [bar_x, bar_w]
    if node.op == "conv_nd_transpose":
        y_nd, w_nd = node.inputs
        strides = node.attrs["strides"]
        padding = node.attrs["padding"]
        dilations = node.attrs["dilations"]
        bar_y: Node | None = None
        if active[0]:
            ranges_b: list[tuple[int, int]] = [
                (0, bar.spec.indices[0].extent),
                (0, bar.spec.indices[1].extent),
            ]
            need_slice_b = False
            adj_pad_b: list[tuple[int, int]] = []
            zero_y_g = False
            for d_sz, k_sz, o_sz, s, (pl, _ph), dil in zip(
                bar.spec.shape[2:],
                w_nd.spec.shape[2:],
                y_nd.spec.shape[2:],
                strides,
                padding,
                dilations,
                strict=True,
            ):
                eff_k = (k_sz - 1) * dil + 1
                need_end = (o_sz - 1) * s - pl + eff_k
                if need_end <= 0:
                    zero_y_g = True
                    break
                if need_end < d_sz:
                    ranges_b.append((0, need_end))
                    need_slice_b = True
                    adj_pad_b.append((pl, 0))
                else:
                    ranges_b.append((0, d_sz))
                    adj_pad_b.append((pl, need_end - d_sz))
            if zero_y_g:
                zero_s = constant(0, TensorSpec(dtype=y_nd.spec.dtype, role="constant"))
                bar_y = broadcast(zero_s, y_nd.spec.indices, ())
            else:
                bar_eff = slice_tensor(bar, tuple(ranges_b)) if need_slice_b else bar
                bar_y = conv_nd(
                    bar_eff,
                    w_nd,
                    strides=strides,
                    padding=tuple(adj_pad_b),
                    dilations=dilations,
                    out_indices=y_nd.spec.indices,
                )
        bar_w = (
            _conv_nd_grad_weight_graph(
                bar, y_nd, w_nd.spec, strides, padding, dilations
            )
            if active[1]
            else None
        )
        return [bar_y, bar_w]
    if node.op == "atan2":
        y, x = node.inputs
        cos_t, sin_t = cos(node), sin(node)
        radius = add(multiply(x, cos_t), multiply(y, sin_t))
        one = broadcast(
            constant(
                1,
                TensorSpec(
                    dtype=node.spec.dtype,
                    representation=node.spec.representation,
                    role="constant",
                ),
            ),
            node.spec.indices,
            (),
        )
        zero = _zero_like(bar)
        return [
            scaled_bilinear(bar, cos_t, zero, zero, radius, one) if active[0] else None,
            scaled_bilinear(zero, zero, bar, sin_t, radius, one) if active[1] else None,
        ]
    if node.op == "scaled_bilinear":
        return [
            _scaled_partial(node, bar, index) if needed else None
            for index, needed in enumerate(active)
        ]
    if node.op == "einsum":
        return _vjp_einsum(
            node,
            bar,
            active,
            max_elements=max_elements,
            primal_sparse_pairs=primal_sparse_pairs,
        )
    if node.op == "transpose":
        inverse = _inverse_permutation(node.attrs["axes"])
        if inverse == tuple(range(len(inverse))):
            return [bar]
        return [transpose(bar, inverse)]
    if node.op == "reshape":
        target_indices = node.inputs[0].spec.indices
        if bar.spec.indices == target_indices:
            return [bar]
        return [reshape(bar, target_indices)]
    if node.op == "concat":
        results: list[Node | None] = []
        for child, ranges, needed in zip(
            node.inputs, concat_ranges(node), active, strict=True
        ):
            if not needed:
                results.append(None)
                continue
            sliced = slice_tensor(bar, ranges)
            results.append(
                sliced
                if sliced.spec.indices == child.spec.indices
                else reshape(sliced, child.spec.indices)
            )
        return results
    if node.op == "reduce":
        reduced = set(node.attrs["axes"])
        axes = [
            index
            for index, _ in enumerate(node.inputs[0].spec.indices)
            if index not in reduced
        ]
        return [broadcast(bar, node.inputs[0].spec.indices, tuple(axes))]
    if node.op in ("stop_gradient", "floor", "round"):
        return [None]
    if node.op == "broadcast":
        axes = node.attrs["axes"]
        kept = set(axes)
        reduced = tuple(
            axis for axis in range(len(node.spec.indices)) if axis not in kept
        )
        summed = bar if not reduced else reduce_sum(bar, reduced)
        order = tuple(sorted(range(len(axes)), key=lambda axis: axes[axis]))
        inverse = _inverse_permutation(order)
        if inverse == tuple(range(len(inverse))):
            return [summed]
        return [transpose(summed, inverse)]
    if node.op == "slice":
        return [_slice_vjp_node(node, bar, max_elements=max_elements)]
    if node.op in ("gather", "indexed_gather"):
        axis = node.attrs["axis"]
        positions = node.attrs["positions"]
        target_index = _safe_mapped_axis_index(
            bar, axis, node.inputs[0].spec.indices[axis]
        )
        if len(positions) > 1 and all(p == positions[0] for p in positions):
            # A uniform-position gather replicates one static slice along a
            # possibly dynamic axis. Its exact adjoint reduces that axis first
            # and places the single-slice sum into the static target position,
            # keeping symbolic dynamic axes valid in higher-order AD.
            reduced = reduce_sum(bar, (axis,))
            if target_index.extent == 1 and int(positions[0]) == 0:
                return [
                    reshape(
                        reduced,
                        (
                            *reduced.spec.indices[:axis],
                            target_index,
                            *reduced.spec.indices[axis:],
                        ),
                    )
                ]
            one_index = _safe_mapped_axis_index(
                bar,
                axis,
                Index("_u1", IndexSpace("_u1", "batch", 1), 0, 1),
            )
            return [
                scatter_add(
                    reshape(
                        reduced,
                        (
                            *reduced.spec.indices[:axis],
                            one_index,
                            *reduced.spec.indices[axis:],
                        ),
                    ),
                    axis,
                    (int(positions[0]),),
                    target_index,
                )
            ]
        return [
            scatter_add(
                bar,
                axis,
                positions,
                target_index,
            )
        ]
    if node.op == "scatter_add":
        axis = node.attrs["axis"]
        return [
            indexed_gather(
                bar,
                axis,
                node.attrs["positions"],
                _safe_mapped_axis_index(bar, axis, node.inputs[0].spec.indices[axis]),
            )
        ]
    if node.op == "segment_sum":
        axis = node.attrs["axis"]
        offsets = node.attrs["offsets"]
        positions = tuple(
            segment
            for segment, (start, stop) in enumerate(pairwise(offsets))
            for _ in range(start, stop)
        )
        return [
            indexed_gather(
                bar,
                axis,
                positions,
                _safe_mapped_axis_index(bar, axis, node.inputs[0].spec.indices[axis]),
            )
        ]
    if node.op == "sampled_contract":
        lhs, rhs = node.inputs
        rows = node.attrs["row_indices"]
        cols = node.attrs["col_indices"]
        coeff = _coefficient(node.attrs["coefficient"])
        bar_s = _scale(bar, node.attrs["coefficient"]) if coeff != 1 else bar
        batch_rank = len(lhs.spec.indices) - 2
        mat_axis = batch_rank
        q_idx = bar_s.spec.indices[-1]
        out_contribs: list[Node | None] = [None, None]
        if active[0]:
            rhs_sel = indexed_gather(
                rhs, mat_axis, cols, _safe_mapped_axis_index(rhs, mat_axis, q_idx)
            )
            b_exp = broadcast(bar_s, rhs_sel.spec.indices, tuple(range(batch_rank + 1)))
            prod_l = multiply(b_exp, rhs_sel)
            dl = scatter_add(
                prod_l,
                mat_axis,
                rows,
                _safe_mapped_axis_index(prod_l, mat_axis, lhs.spec.indices[mat_axis]),
            )
            if dl.spec.indices != lhs.spec.indices:
                dl = reshape(dl, lhs.spec.indices)
            out_contribs[0] = dl
        if active[1]:
            lhs_sel = indexed_gather(
                lhs, mat_axis, rows, _safe_mapped_axis_index(lhs, mat_axis, q_idx)
            )
            b_exp_r = broadcast(
                bar_s, lhs_sel.spec.indices, tuple(range(batch_rank + 1))
            )
            prod_r = multiply(b_exp_r, lhs_sel)
            dr = scatter_add(
                prod_r,
                mat_axis,
                cols,
                _safe_mapped_axis_index(prod_r, mat_axis, rhs.spec.indices[mat_axis]),
            )
            if dr.spec.indices != rhs.spec.indices:
                dr = reshape(dr, rhs.spec.indices)
            out_contribs[1] = dr
        return out_contribs
    if node.op == "runtime_segment_sum":
        axis = node.attrs["axis"]
        return [
            runtime_segment_broadcast(
                bar,
                node.inputs[1],
                axis,
                _safe_mapped_axis_index(bar, axis, node.inputs[0].spec.indices[axis]),
            )
            if active[0]
            else None,
            None,
        ]
    if node.op == "runtime_segment_broadcast":
        axis = node.attrs["axis"]
        return [
            runtime_segment_sum(
                bar,
                node.inputs[1],
                axis,
                _safe_mapped_axis_index(bar, axis, node.inputs[0].spec.indices[axis]),
            )
            if active[0]
            else None,
            None,
        ]
    if node.op == "grouped_einsum":
        lhs, rhs, offsets = node.inputs
        if not (active[0] or active[1]):
            return [None, None, None]
        b_out = runtime_segment_broadcast(bar, offsets, 0, lhs.spec.indices[0])
        labels = node.attrs["labels"]
        out_labels = node.attrs["output"]
        synth_spec = TensorSpec(
            (lhs.spec.indices[0], *node.spec.indices[1:]),
            dtype=node.spec.dtype,
            representation=node.spec.representation,
            role="intermediate",
            differentiable=node.spec.differentiable,
        )
        synth_node = Node(
            "einsum",
            (lhs, rhs),
            synth_spec,
            tuple(
                sorted(
                    {
                        "labels": (
                            (0, *(lbl + 1 for lbl in labels[0])),
                            (0, *(lbl + 1 for lbl in labels[1])),
                        ),
                        "output": (0, *(lbl + 1 for lbl in out_labels)),
                        "coefficient": node.attrs["coefficient"],
                    }.items()
                )
            ),
        )
        g_lhs, g_rhs = _vjp_einsum(
            synth_node, b_out, (active[0], active[1]), max_elements=max_elements
        )
        return [g_lhs, g_rhs, None]
    if node.op == "runtime_indexed_select":
        result = (
            runtime_indexed_scatter_add(
                bar,
                tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
                node.inputs[0].spec.indices,
            )
            if active[0]
            else None
        )
        return [result, *([None] * (len(node.inputs) - 1))]
    if node.op == "runtime_indexed_scatter_add":
        result = (
            runtime_indexed_select(
                bar,
                tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
                node.inputs[0].spec.indices[0],
            )
            if active[0]
            else None
        )
        return [result, *([None] * (len(node.inputs) - 1))]
    if node.op == "runtime_indexed_max":
        init, source = node.inputs[0], node.inputs[1]
        selections = tuple(zip(node.attrs["axes"], node.inputs[2:], strict=True))
        dtype = node.spec.dtype
        zero_out = broadcast(
            constant(0, TensorSpec(dtype=dtype, role="constant")),
            node.spec.indices,
            (),
        )
        one_out = broadcast(
            constant(1, TensorSpec(dtype=dtype, role="constant")),
            node.spec.indices,
            (),
        )
        zero_src = broadcast(
            constant(0, TensorSpec(dtype=dtype, role="constant")),
            source.spec.indices,
            (),
        )
        one_src = broadcast(
            constant(1, TensorSpec(dtype=dtype, role="constant")),
            source.spec.indices,
            (),
        )
        win_init = compare("equal", init, node)
        primal_sel = runtime_indexed_select(node, selections, source.spec.indices[0])
        win_src = compare("equal", source, primal_sel)
        count_init = where(win_init, one_out, zero_out)
        count_src = runtime_indexed_scatter_add(
            where(win_src, one_src, zero_src), selections, node.spec.indices
        )
        scaled_bar = divide(bar, add(count_init, count_src))
        bar_init = where(win_init, scaled_bar, zero_out) if active[0] else None
        bar_src = (
            where(
                win_src,
                runtime_indexed_select(scaled_bar, selections, source.spec.indices[0]),
                zero_src,
            )
            if active[1]
            else None
        )
        return [bar_init, bar_src, *([None] * (len(node.inputs) - 2))]
    if node.op in ("runtime_cartesian_select", "runtime_cartesian_scatter_add"):
        result = None
        if active[0]:
            if node.op == "runtime_cartesian_select":
                result = runtime_cartesian_scatter_add(
                    bar,
                    tuple(zip(node.attrs["axes"], node.inputs[1:], strict=True)),
                    node.inputs[0].spec.indices,
                )
            else:
                result = runtime_cartesian_select(
                    bar,
                    tuple(
                        (axis, mapping, node.inputs[0].spec.indices[axis])
                        for axis, mapping in zip(
                            node.attrs["axes"], node.inputs[1:], strict=True
                        )
                    ),
                )
        return [result, *([None] * (len(node.inputs) - 1))]
    raise ValueError(f"no demand-driven VJP rule for primitive: {node.op}")


@dataclass(frozen=True)
class JVPProgram:
    """Generated forward derivative DAG plus replay/provenance metadata."""

    program: Program
    primal_logical_hash: str
    tangent_inputs: tuple[str, ...]
    output_names: tuple[str, ...]
    input_map: Mapping[str, str]
    output_map: Mapping[str, str]
    generation_version: int = GENERATION_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "tangent_inputs", tuple(self.tangent_inputs))
        object.__setattr__(self, "output_names", tuple(self.output_names))
        object.__setattr__(self, "input_map", MappingProxyType(dict(self.input_map)))
        object.__setattr__(self, "output_map", MappingProxyType(dict(self.output_map)))

    @property
    def derivative_hash(self) -> str:
        """The generated equation identity is the derivative identity."""
        return self.program.logical_hash

    def provenance(self) -> dict:
        return {
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "jvp",
            "primal_logical_hash": self.primal_logical_hash,
            "derivative_logical_hash": self.derivative_hash,
            "tangent_inputs": list(self.tangent_inputs),
            "output_names": list(self.output_names),
            "input_map": dict(self.input_map),
            "output_map": dict(self.output_map),
        }


@dataclass(frozen=True)
class VJPProgram:
    """Generated reverse derivative DAG plus replay/provenance metadata."""

    program: Program
    primal_logical_hash: str
    cotangent_outputs: tuple[str, ...]
    input_names: tuple[str, ...]
    input_map: Mapping[str, str]
    output_map: Mapping[str, str]
    generation_version: int = GENERATION_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "cotangent_outputs", tuple(self.cotangent_outputs))
        object.__setattr__(self, "input_names", tuple(self.input_names))
        object.__setattr__(self, "input_map", MappingProxyType(dict(self.input_map)))
        object.__setattr__(self, "output_map", MappingProxyType(dict(self.output_map)))

    @property
    def derivative_hash(self) -> str:
        return self.program.logical_hash

    def provenance(self) -> dict:
        return {
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "vjp",
            "primal_logical_hash": self.primal_logical_hash,
            "derivative_logical_hash": self.derivative_hash,
            "cotangent_outputs": list(self.cotangent_outputs),
            "input_names": list(self.input_names),
            "input_map": dict(self.input_map),
            "output_map": dict(self.output_map),
        }


def _ancestors(roots: typing.Any) -> set[Node]:
    needed, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if node not in needed:
            needed.add(node)
            pending.extend(node.inputs)
    return needed


def _descendants_of(program: Program, roots: typing.Any) -> set[Node]:
    """Nodes that can reach one of ``roots`` through primal edges."""
    roots = set(roots)
    users = {}
    for node in program.nodes:
        if node.op in ("stop_gradient", "floor", "round"):
            continue
        for operand in node.inputs:
            users.setdefault(operand, set()).add(node)
    reachable, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if node not in reachable:
            reachable.add(node)
            pending.extend(users.get(node, ()))
    return reachable


def rebuild_node(node: Node, inputs: typing.Any) -> Node:
    """Recreate one primal primitive through its public constructor."""
    if node.op == "add":
        return add(
            *inputs,
            coefficients=(
                _coefficient(coefficient) for coefficient in node.attrs["coefficients"]
            ),
        )
    if node.op == "cast":
        return cast(inputs[0], node.spec.dtype)
    if node.op == "stop_gradient":
        return stop_gradient(inputs[0])
    if node.op == "floor":
        from ..ir.ir import floor as _floor

        return _floor(inputs[0])
    if node.op == "round":
        from ..ir.ir import round_nearest as _round_nearest

        return _round_nearest(inputs[0])
    if node.op in COMPARISONS:
        return compare(node.op, *inputs)
    if node.op in LOGICAL_OPS:
        return {
            "logical_and": logical_and,
            "logical_or": logical_or,
            "logical_not": logical_not,
        }[node.op](*inputs)
    if node.op == "where":
        return where(*inputs)
    if node.op == "multiply":
        return multiply(*inputs)
    if node.op == "divide":
        return divide(*inputs)
    if node.op in (
        "exp",
        "expm1",
        "log",
        "log1p",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "erf",
        "erfc",
    ):
        return {
            "exp": exp,
            "expm1": expm1,
            "log": log,
            "log1p": log1p,
            "sqrt": sqrt,
            "sin": sin,
            "cos": cos,
            "tanh": tanh,
            "erf": erf,
            "erfc": erfc,
        }[node.op](*inputs)
    if node.op == "atan2":
        return atan2(*inputs)
    if node.op in ("fft", "ifft"):
        fn = fft if node.op == "fft" else ifft
        return fn(inputs[0], axes=node.attrs["axes"], norm=str(node.attrs["norm"]))
    if node.op == "real":
        return real_part(inputs[0])
    if node.op == "imag":
        return imag_part(inputs[0])
    if node.op == "conjugate":
        return conjugate(inputs[0])
    if node.op == "complex_compose":
        return complex_compose(inputs[0], inputs[1])
    if node.op == "cholesky":
        return cholesky(inputs[0])
    if node.op == "triangular_solve":
        return triangular_solve(
            inputs[0],
            inputs[1],
            lower=bool(node.attrs["lower"]),
            transpose_a=bool(node.attrs["transpose_a"]),
            unit_diagonal=bool(node.attrs["unit_diagonal"]),
        )
    if node.op == "solve":
        return solve(inputs[0], inputs[1])
    if node.op == "eigh_values":
        return eigh_values(inputs[0])
    if node.op == "eigh_vectors":
        return eigh_vectors(inputs[0])
    if node.op == "prng_uniform":
        return prng_uniform(
            inputs[0],
            node.spec.indices,
            dtype=node.spec.dtype,
            counter=int(node.attrs["counter"]),
        )
    if node.op == "prng_normal":
        return prng_normal(
            inputs[0],
            node.spec.indices,
            dtype=node.spec.dtype,
            counter=int(node.attrs["counter"]),
        )
    if node.op == "external_call":
        a = node.attrs
        rebuilt = external_call(
            a["symbol"],
            inputs,
            output_indices=node.spec.indices,
            output_dtype=node.spec.dtype,
            output_sym_shape=a.get("output_sym_shape"),
            opaque=bytes.fromhex(a["opaque_hex"]),
            vjp_symbol=a.get("vjp_symbol"),
            vjp_input_indices=a.get("vjp_input_indices"),
            name=a.get("name"),
        )
        if "n_outputs" in a:
            return Node("external_call", tuple(inputs), rebuilt.spec, node.attributes)
        return rebuilt
    if node.op == "external_call_out":
        a = node.attrs
        return external_call_out(
            inputs[0],
            int(a["output_index"]),
            output_indices=node.spec.indices,
            output_dtype=node.spec.dtype,
            output_sym_shape=a.get("output_sym_shape"),
        )
    if node.op == "region_call":
        a = node.attrs
        return region_call_multi(
            region_body_program(node),
            inputs,
            input_names=a["input_names"],
            output_names=a["output_names"],
            policy=region_policy(node),
            name=a.get("name"),
            saved_stat_indices=a.get("saved_stat_indices"),
        )[0]
    if node.op == "region_out":
        return region_out(
            inputs[0],
            int(node.attrs["output_index"]),
            output_spec=node.spec,
        )
    if node.op == "conv_nd":
        return conv_nd(
            inputs[0],
            inputs[1],
            strides=node.attrs["strides"],
            padding=node.attrs["padding"],
            dilations=node.attrs["dilations"],
            out_indices=node.spec.indices,
        )
    if node.op == "conv_nd_transpose":
        return conv_nd_transpose(
            inputs[0],
            inputs[1],
            output_spatial=node.attrs["output_spatial"],
            strides=node.attrs["strides"],
            padding=node.attrs["padding"],
            dilations=node.attrs["dilations"],
            out_indices=node.spec.indices,
        )
    if node.op == "cubic_spline_1d":
        return cubic_spline_1d(
            inputs[0],
            inputs[1],
            Fraction(*node.attrs["lower"]),
            Fraction(*node.attrs["inv_step"]),
            deriv=int(node.attrs["deriv"]),
        )
    if node.op == "power":
        return power(inputs[0], _coefficient(node.attrs["exponent"]))
    if node.op == "scaled_bilinear":
        return scaled_bilinear(*inputs)
    if node.op == "einsum":
        return einsum(
            _equation(node.attrs["labels"], node.attrs["output"]),
            *inputs,
            coefficient=_coefficient(node.attrs["coefficient"]),
        )
    if node.op == "transpose":
        return transpose(inputs[0], node.attrs["axes"])
    if node.op == "reshape":
        return reshape(inputs[0], node.spec.indices)
    if node.op == "concat":
        axis = node.attrs["axis"]
        return concat(tuple(inputs), axis, node.spec.indices[axis])
    if node.op == "slice":
        return slice_tensor(inputs[0], node.attrs["ranges"])
    if node.op == "gather":
        return gather(inputs[0], node.attrs["axis"], node.attrs["positions"])
    if node.op == "indexed_gather":
        axis = node.attrs["axis"]
        return indexed_gather(
            inputs[0], axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "scatter_add":
        axis = node.attrs["axis"]
        return scatter_add(
            inputs[0], axis, node.attrs["positions"], node.spec.indices[axis]
        )
    if node.op == "segment_sum":
        axis = node.attrs["axis"]
        return segment_sum(
            inputs[0], axis, node.attrs["offsets"], node.spec.indices[axis]
        )
    if node.op == "sampled_contract":
        return sampled_contract(
            inputs[0],
            inputs[1],
            node.attrs["row_indices"],
            node.attrs["col_indices"],
            node.spec.indices[-1],
            coefficient=Fraction(*node.attrs["coefficient"]),
        )
    if node.op == "runtime_segment_sum":
        axis = node.attrs["axis"]
        return runtime_segment_sum(inputs[0], inputs[1], axis, node.spec.indices[axis])
    if node.op == "runtime_segment_broadcast":
        axis = node.attrs["axis"]
        return runtime_segment_broadcast(
            inputs[0], inputs[1], axis, node.spec.indices[axis]
        )
    if node.op == "grouped_einsum":
        eq = _grouped_einsum_equation(node.attrs["labels"], node.attrs["output"])
        return grouped_einsum(
            eq,
            inputs[0],
            inputs[1],
            inputs[2],
            node.spec.indices[0],
            coefficient=Fraction(*node.attrs["coefficient"]),
        )
    if node.op == "runtime_indexed_select":
        return runtime_indexed_select(
            inputs[0],
            tuple(zip(node.attrs["axes"], inputs[1:], strict=True)),
            node.spec.indices[0],
        )
    if node.op == "runtime_indexed_scatter_add":
        return runtime_indexed_scatter_add(
            inputs[0],
            tuple(zip(node.attrs["axes"], inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "runtime_indexed_max":
        return runtime_indexed_max(
            inputs[0],
            inputs[1],
            tuple(zip(node.attrs["axes"], inputs[2:], strict=True)),
        )
    if node.op == "runtime_cartesian_select":
        return runtime_cartesian_select(
            inputs[0],
            tuple(
                (axis, mapping, node.spec.indices[axis])
                for axis, mapping in zip(node.attrs["axes"], inputs[1:], strict=True)
            ),
        )
    if node.op == "runtime_cartesian_scatter_add":
        return runtime_cartesian_scatter_add(
            inputs[0],
            tuple(zip(node.attrs["axes"], inputs[1:], strict=True)),
            node.spec.indices,
        )
    if node.op == "reduce":
        return reduce_sum(inputs[0], node.attrs["axes"])
    if node.op == "broadcast":
        return broadcast(inputs[0], node.spec.indices, node.attrs["axes"])
    raise ValueError(f"cannot rebuild primitive: {node.op}")


# Backwards-compatible alias for legacy callers importing ``_rebuild_node``.
_rebuild_node = rebuild_node


def substitute_program(
    program: Program,
    replacements: Mapping[Node, Node],
    *,
    extra_definitions: typing.Any = (),
    provenance: typing.Any = None,
    share_nodes: typing.Iterable[Node] = (),
) -> Program:
    """Rebuild a primal DAG with selected input definitions substituted.

    Unlike :func:`generative_compiler.ir.rebuild_program`, each downstream node
    is reconstructed through TensorIR's smart constructors so result specs are
    re-inferred and validated against substituted inputs. When ``share_nodes``
    is supplied (for example, primal nodes already present inside a transposed
    reverse-mode program), structurally identical rebuilt nodes reuse existing
    instances instead of duplicating opaque calls such as ``external_call``.
    """
    shared_by_key: dict[tuple[typing.Any, ...], Node] = {}
    shared_consts: dict[tuple[typing.Any, ...], Node] = {}
    for existing in share_nodes:
        if existing.op == "constant":
            shared_consts.setdefault((existing.spec, existing.attributes), existing)
        elif existing.op != "input":
            shared_by_key.setdefault(
                (existing.op, existing.inputs, existing.spec, existing.attributes),
                existing,
            )
    mapping = {}
    for node in program.nodes:
        if node in replacements:
            mapping[node] = replacements[node]
        elif node.op == "input":
            mapping[node] = node
        elif node.op == "constant":
            mapping[node] = shared_consts.get((node.spec, node.attributes), node)
        else:
            rebuilt_inputs = tuple(mapping[operand] for operand in node.inputs)
            rebuilt = _rebuild_node(node, rebuilt_inputs)
            if shared_by_key:
                key = (rebuilt.op, rebuilt.inputs, rebuilt.spec, rebuilt.attributes)
                rebuilt = shared_by_key.get(key, rebuilt)
            mapping[node] = rebuilt
    definitions = tuple(dict.fromkeys([*mapping.values(), *extra_definitions]))
    return Program(
        {name: mapping[node] for name, node in program.outputs.items()},
        definitions,
        program.provenance if provenance is None else provenance,
    )


# Backwards-compatible alias for legacy callers importing ``_rebuild``.
_rebuild = substitute_program


def _layout_hash(layout: PackedLayout) -> str:
    encoded = json.dumps(layout.to_payload(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _unpack_dag(original: Node, layout: PackedLayout) -> typing.Any:
    """Create packed input -> dense unpack DAG and its definitions."""
    dense_size = original.spec.size
    packed_space = IndexSpace(f"packed_{original.attrs['name']}", "batch", layout.size)
    packed_spec = TensorSpec(
        (Index("packed", packed_space),),
        dtype=original.spec.dtype,
        role=original.spec.role,
        representation=original.spec.representation,
        differentiable=True,
    )
    packed_input = input_tensor(original.attrs["name"], packed_spec)
    constant_spec = replace(
        original.spec,
        role="constant",
        symmetries=(),
        differentiable=False,
    )
    if layout.size == 0:
        dense = constant((0,) * dense_size, constant_spec)
        return packed_input, dense, (packed_input, dense)
    positions = tuple(
        layout.dense_to_packed[coordinate] if layout.signs[coordinate] else 0
        for coordinate in range(dense_size)
    )
    gathered = gather(packed_input, 0, positions)
    reshaped = reshape(gathered, original.spec.indices)
    signs = constant(tuple(layout.signs), constant_spec)
    dense = multiply(reshaped, signs)
    return packed_input, dense, (packed_input, gathered, reshaped, signs, dense)


def _expand_packed_inputs(program: Program, packed: Mapping) -> tuple[Program, dict]:
    """Replace packed parameters with explicit dense unpack DAGs."""
    if not packed:
        return program, {}
    from ..tensor.packing import PackedLayout

    inputs = _input_nodes(program)
    replacements, extra_definitions, layouts = {}, [], {}
    for name, layout in packed.items():
        if not isinstance(name, str) or name not in inputs:
            raise ValueError(f"unknown packed input: {name!r}")
        if not isinstance(layout, PackedLayout):
            raise TypeError("packed layouts must be PackedLayout objects")
        original = inputs[name]
        if not original.spec.differentiable:
            raise ValueError(f"packed input {name} is not differentiable")
        if layout.spec != original.spec:
            raise ValueError(
                f"packed layout for {name} does not match the primal input spec"
            )
        _packed_input, dense, nodes = _unpack_dag(original, layout)
        # All SSA occurrences read the same packed feed. Replace retained
        # dead definitions too, or Program would see dense and packed specs
        # for the same public name after rebuilding.
        replacements.update(
            (node, dense)
            for node in program.nodes
            if node.op == "input" and node.attrs["name"] == name
        )
        extra_definitions.extend(nodes)
        layouts[name] = layout
    provenance = {
        **program.provenance,
        "packed_inputs": {
            name: _layout_hash(layout) for name, layout in sorted(layouts.items())
        },
    }
    return (
        _rebuild(
            program,
            replacements,
            extra_definitions=extra_definitions,
            provenance=provenance,
        ),
        layouts,
    )


def _inverse_weights_constant(node: Node, layout: PackedLayout) -> Node:
    """Exact diagonal inverse packed metric for the weighted adjoint."""
    values = tuple(Fraction(1, weight) for weight in layout.weights)
    return constant(
        values,
        TensorSpec(
            node.spec.indices,
            dtype=node.spec.dtype,
            representation=node.spec.representation,
            role="constant",
        ),
    )


def _dense_symmetry_adjoint(bar: Node, spec: TensorSpec) -> Node:
    """Orthogonally project a dense cotangent onto a signed symmetry space.

    Average the finite signed permutation group, not only its generators:
    generators may not commute. This is the dense equivalent of
    unpack(unpack_transpose(bar)) without a coordinate-sized incidence matrix.
    Opposite signs for one permutation describe a structural zero space.
    Bound symbolic group expansion independently of tensor dimensions.
    """
    identity = tuple(range(len(spec.indices)))
    group: set[tuple[tuple[int, ...], int]] = {(identity, 1)}
    pending: list[tuple[tuple[int, ...], int]] = [(identity, 1)]
    while pending:
        permutation, sign = pending.pop()
        for symmetry in spec.symmetries:
            item = (
                tuple(permutation[axis] for axis in symmetry.permutation),
                sign * symmetry.sign,
            )
            if item not in group:
                if len(group) >= 4096:
                    raise ValueError(
                        "dense symmetry projector exceeds 4096 signed permutations"
                    )
                group.add(item)
                pending.append(item)
    ordered = sorted(group)
    return add(
        *(bar if axes == identity else transpose(bar, axes) for axes, _ in ordered),
        coefficients=(Fraction(sign, len(group)) for _, sign in ordered),
    )


def _external_mask_validation(values: typing.Iterable[Node]) -> Node:
    """Retain eager domains without summing potentially huge finite values."""
    guards = []
    target_dtype: str | None = None
    for value in values:
        if target_dtype is None:
            target_dtype = value.spec.dtype
        zero = _zero_like(value)
        reduced = reduce_sum(zero, tuple(range(len(zero.spec.indices))))
        if reduced.spec.dtype != target_dtype:
            reduced = cast(reduced, target_dtype)
        guards.append(reduced)
    dtype = "float64" if target_dtype is None else target_dtype
    validation = _combine(
        [constant(1, TensorSpec(dtype=dtype, role="constant")), *guards]
    )
    assert validation is not None
    return validation


def _external_mask_zero_forward(program: Program) -> list[Node]:
    """Reuse forward rules with zero directions to check every live AD domain."""
    from .autodiff import _real_derivative_nodes

    needed = _real_derivative_nodes(program)
    tangents: dict[Node, Node] = {}
    for node in program.live_nodes:
        if node not in needed:
            continue
        if node.op in (
            "input",
            "constant",
            "stop_gradient",
            "floor",
            "round",
            "external_call",
            "external_call_out",
            "region_call",
            "region_out",
        ):
            tangent = _zero_like(node)
        elif node.op == "where":
            condition, left, right = node.inputs
            tangent = where(condition, tangents[left], tangents[right])
        else:
            tangent = _jvp_graph(
                node, [tangents.get(operand) for operand in node.inputs]
            )
            if tangent is None:
                raise ValueError(
                    "external-mask validation requires real forward values"
                )
        tangents[node] = tangent
    return [
        value for root in program.outputs.values() for value in (root, tangents[root])
    ]


def _validate_external_mask_inputs(
    program: Program,
    inputs: Mapping[str, Node],
    mode: str,
    *,
    allow_comparison_where: bool = False,
) -> None:
    """Qualify requested real inputs even when disconnected from primal outputs."""
    from .autodiff import _validate_reference_context

    if any(node.spec.dtype not in ("float32", "float64") for node in inputs.values()):
        raise ValueError(
            f"generated external-mask {mode} requires float32 or float64 real arrays"
        )
    _validate_reference_context(
        Program(
            {
                **{
                    f"primal_{i}": node
                    for i, node in enumerate(program.outputs.values())
                },
                **{f"input_{i}": node for i, node in enumerate(inputs.values())},
            },
            program.definitions,
        ),
        allow_comparison_where=allow_comparison_where,
    )


def _linearize_complex(
    program: Program,
    tangent_inputs: typing.Any,
    *,
    outputs: typing.Any,
    packed: typing.Any,
    max_elements: int,
    allow_external_mask_where: bool,
    allow_comparison_where: bool,
    allow_higher_order_where: bool,
    recognize_special_derivatives: bool,
    guard_singularities: bool,
) -> JVPProgram:
    """Differentiate a complex TensorIR program via exact R-linear real splitting.

    Returns a complex-I/O ``JVPProgram`` whose generated ``Program`` accepts
    original complex inputs ``z`` and complex tangents ``d_z`` and emits
    recombined complex output tangents ``d_y``, enabling arbitrary-order
    complex AD composition.
    """
    from ..tensor.complex_lowering import lower_complex_to_real

    primal_hash = program.logical_hash
    inputs = _input_nodes(program)
    selected_outputs = _select_names(program.outputs, outputs, "output")
    requested = _select_names(
        {name: node for name, node in inputs.items() if node.spec.differentiable},
        tangent_inputs,
        "tangent input",
    )
    real_program = lower_complex_to_real(program)
    real_tangent_names: list[str] = []
    for name, node in requested.items():
        if node.spec.is_complex:
            real_tangent_names.extend((f"{name}__re", f"{name}__im"))
        else:
            real_tangent_names.append(name)
    real_output_names: list[str] = []
    for name, node in selected_outputs.items():
        if node.spec.is_complex:
            real_output_names.extend((f"{name}__re", f"{name}__im"))
        else:
            real_output_names.append(name)

    real_jvp = linearize(
        real_program,
        tuple(real_tangent_names),
        outputs=tuple(real_output_names),
        packed=packed,
        max_elements=max_elements,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
        allow_higher_order_where=allow_higher_order_where,
        recognize_special_derivatives=recognize_special_derivatives,
        guard_singularities=guard_singularities,
    )

    # Wrap split real inputs (x__re, x__im, d_x__re, d_x__im) back to complex inputs
    repl: dict[Node, Node] = {}
    complex_primal_inputs: dict[str, Node] = {
        name: node for name, node in inputs.items() if node.spec.is_complex
    }
    complex_tangent_inputs: dict[str, Node] = {}
    for name, node in requested.items():
        if node.spec.is_complex:
            tname = f"{TANGENT_PREFIX}{name}"
            if tname in inputs or tname in program.outputs:
                raise ValueError(
                    f"generated tangent name collides with input/output: {tname}"
                )
            complex_tangent_inputs[name] = _derivative_input(node, tname)

    for nd in real_jvp.program.nodes:
        if nd.op != "input":
            continue
        nm = nd.attrs["name"]
        if nm.endswith("__re"):
            base = nm[:-4]
            if base in complex_primal_inputs:
                repl[nd] = real_part(complex_primal_inputs[base])
            elif (
                base.startswith(TANGENT_PREFIX)
                and base[len(TANGENT_PREFIX) :] in complex_tangent_inputs
            ):
                repl[nd] = real_part(
                    complex_tangent_inputs[base[len(TANGENT_PREFIX) :]]
                )
        elif nm.endswith("__im"):
            base = nm[:-4]
            if base in complex_primal_inputs:
                repl[nd] = imag_part(complex_primal_inputs[base])
            elif (
                base.startswith(TANGENT_PREFIX)
                and base[len(TANGENT_PREFIX) :] in complex_tangent_inputs
            ):
                repl[nd] = imag_part(
                    complex_tangent_inputs[base[len(TANGENT_PREFIX) :]]
                )

    wrapped = _rebuild(real_jvp.program, repl) if repl else real_jvp.program
    out_nodes: dict[str, Node] = {}
    out_map: dict[str, str] = {}
    for name, node in selected_outputs.items():
        dname = f"{TANGENT_PREFIX}{name}"
        if node.spec.is_complex:
            out_nodes[dname] = complex_compose(
                wrapped.outputs[f"{TANGENT_PREFIX}{name}__re"],
                wrapped.outputs[f"{TANGENT_PREFIX}{name}__im"],
            )
        else:
            out_nodes[dname] = wrapped.outputs[dname]
        out_map[dname] = name

    combined = Program(
        out_nodes,
        definitions=tuple(
            dict.fromkeys(
                (
                    *complex_primal_inputs.values(),
                    *complex_tangent_inputs.values(),
                    *wrapped.nodes,
                    *out_nodes.values(),
                )
            )
        ),
        provenance={
            **real_jvp.program.provenance,
            "primal_logical_hash": primal_hash,
            "tangent_inputs": sorted(requested),
            "output_names": sorted(selected_outputs),
            "complex_ad": "r-linear-wirtinger-split",
        },
    )
    return JVPProgram(
        combined,
        primal_hash,
        tuple(sorted(requested)),
        tuple(sorted(selected_outputs)),
        {f"{TANGENT_PREFIX}{name}": name for name in sorted(requested)},
        out_map,
    )


def _transpose_complex(
    program: Program,
    cotangent_outputs: typing.Any,
    *,
    inputs: typing.Any,
    packed: typing.Any,
    max_elements: int,
    allow_external_mask_where: bool,
    allow_comparison_where: bool,
    allow_higher_order_where: bool,
    recognize_special_derivatives: bool,
    guard_singularities: bool,
) -> VJPProgram:
    """Differentiate a complex TensorIR program in reverse mode via R-linear Wirtinger split."""
    from ..tensor.complex_lowering import lower_complex_to_real

    primal_hash = program.logical_hash
    in_nodes = _input_nodes(program)
    selected_outputs = _select_names(
        program.outputs, cotangent_outputs, "cotangent output"
    )
    differentiable = {
        name: node for name, node in in_nodes.items() if node.spec.differentiable
    }
    selected_inputs = _select_names(differentiable, inputs, "input")
    real_program = lower_complex_to_real(program)

    real_cot_names: list[str] = []
    for name, node in selected_outputs.items():
        if node.spec.is_complex:
            real_cot_names.extend((f"{name}__re", f"{name}__im"))
        else:
            real_cot_names.append(name)
    real_in_names: list[str] = []
    for name, node in selected_inputs.items():
        if node.spec.is_complex:
            real_in_names.extend((f"{name}__re", f"{name}__im"))
        else:
            real_in_names.append(name)

    real_vjp = transpose_program(
        real_program,
        tuple(real_cot_names),
        inputs=tuple(real_in_names),
        packed=packed,
        max_elements=max_elements,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
        allow_higher_order_where=allow_higher_order_where,
        recognize_special_derivatives=recognize_special_derivatives,
        guard_singularities=guard_singularities,
    )

    repl: dict[Node, Node] = {}
    complex_primal_inputs: dict[str, Node] = {
        name: node for name, node in in_nodes.items() if node.spec.is_complex
    }
    complex_cot_inputs: dict[str, Node] = {}
    for name, node in selected_outputs.items():
        if node.spec.is_complex:
            cname = f"{COTANGENT_PREFIX}{name}"
            if cname in in_nodes or cname in program.outputs:
                raise ValueError(
                    f"generated cotangent name collides with input/output: {cname}"
                )
            complex_cot_inputs[name] = _derivative_input(node, cname)

    for nd in real_vjp.program.nodes:
        if nd.op != "input":
            continue
        nm = nd.attrs["name"]
        if nm.endswith("__re"):
            base = nm[:-4]
            if base in complex_primal_inputs:
                repl[nd] = real_part(complex_primal_inputs[base])
            elif (
                base.startswith(COTANGENT_PREFIX)
                and base[len(COTANGENT_PREFIX) :] in complex_cot_inputs
            ):
                repl[nd] = real_part(complex_cot_inputs[base[len(COTANGENT_PREFIX) :]])
        elif nm.endswith("__im"):
            base = nm[:-4]
            if base in complex_primal_inputs:
                repl[nd] = imag_part(complex_primal_inputs[base])
            elif (
                base.startswith(COTANGENT_PREFIX)
                and base[len(COTANGENT_PREFIX) :] in complex_cot_inputs
            ):
                repl[nd] = imag_part(complex_cot_inputs[base[len(COTANGENT_PREFIX) :]])

    wrapped = _rebuild(real_vjp.program, repl) if repl else real_vjp.program
    out_nodes: dict[str, Node] = {}
    out_map: dict[str, str] = {}
    for name, node in selected_inputs.items():
        bname = f"{COTANGENT_PREFIX}{name}"
        if node.spec.is_complex:
            out_nodes[bname] = complex_compose(
                wrapped.outputs[f"{COTANGENT_PREFIX}{name}__re"],
                wrapped.outputs[f"{COTANGENT_PREFIX}{name}__im"],
            )
        else:
            out_nodes[bname] = wrapped.outputs[bname]
        out_map[bname] = name

    combined = Program(
        out_nodes,
        definitions=tuple(
            dict.fromkeys(
                (
                    *complex_primal_inputs.values(),
                    *complex_cot_inputs.values(),
                    *wrapped.nodes,
                    *out_nodes.values(),
                )
            )
        ),
        provenance={
            **real_vjp.program.provenance,
            "primal_logical_hash": primal_hash,
            "cotangent_outputs": sorted(selected_outputs),
            "input_names": sorted(selected_inputs),
            "complex_ad": "r-linear-wirtinger-split",
        },
    )
    return VJPProgram(
        combined,
        primal_hash,
        tuple(sorted(selected_outputs)),
        tuple(sorted(selected_inputs)),
        {f"{COTANGENT_PREFIX}{name}": name for name in sorted(selected_outputs)},
        out_map,
    )


def _is_uniform_zero_node(node: Node) -> bool:
    """Return True if ``node`` is a literal zero constant (or broadcast thereof)."""
    cur = node
    if cur.op == "broadcast" and len(cur.inputs) == 1:
        cur = cur.inputs[0]
    if cur.op != "constant" or cur.spec.dtype == "bool":
        return False
    return all(num == 0 for num, _den in cur.attrs["values"])


def _unwrap_index_node(node: Node) -> Node:
    """Strip zero-copy index views to recover the underlying index tensor node."""
    cur = node
    seen: set[Node] = set()
    while cur not in seen:
        seen.add(cur)
        if cur.op in ("reshape", "stop_gradient") and len(cur.inputs) == 1:
            cur = cur.inputs[0]
            continue
        break
    return cur


def _unique_identifier(base: str, used: set[str]) -> str:
    """Return a valid Python identifier starting with ``base`` not in ``used``."""
    cand = base
    suffix = 0
    while cand in used:
        suffix += 1
        cand = f"{base}_{suffix}"
    used.add(cand)
    return cand


def _align_region_body_differentiability(
    body_prog: Program,
    body_in_names: tuple[str, ...],
    active_flags: tuple[bool, ...],
) -> tuple[Program, dict[Node, Node]]:
    """Align body input ``differentiable`` flags with active outer call operands.

    Returns ``(aligned_body, orig_by_aligned)`` mapping each node of
    ``aligned_body`` back to its originating node in ``body_prog``.
    """
    desired = {
        nm: bool(flag) for nm, flag in zip(body_in_names, active_flags, strict=True)
    }
    needs_rebuild = False
    for nd in body_prog.nodes:
        if nd.op == "input":
            nm = nd.attrs["name"]
            want = desired.get(nm, False) and nd.spec.dtype in (
                "float32",
                "float64",
                "complex64",
                "complex128",
            )
            if nd.spec.differentiable != want:
                needs_rebuild = True
                break
    if not needs_rebuild:
        return body_prog, {nd: nd for nd in body_prog.nodes}

    memo: dict[Node, Node] = {}
    orig_by_aligned: dict[Node, Node] = {}

    def _clone(nd: Node) -> Node:
        if nd in memo:
            return memo[nd]
        if nd.op == "input":
            nm = nd.attrs["name"]
            want = desired.get(nm, False) and nd.spec.dtype in (
                "float32",
                "float64",
                "complex64",
                "complex128",
            )
            out = (
                nd
                if nd.spec.differentiable == want
                else input_tensor(nm, replace(nd.spec, differentiable=want))
            )
        elif nd.op == "constant":
            out = nd
        else:
            new_inputs = tuple(_clone(ch) for ch in nd.inputs)
            if nd.spec.dtype in ("bool", "int64") or nd.op in (
                "compare",
                "stop_gradient",
                "floor",
                "round",
            ):
                diff = False
            elif nd.op == "where":
                diff = (
                    new_inputs[1].spec.differentiable
                    or new_inputs[2].spec.differentiable
                )
            elif nd.op == "region_call":
                out_flags = nd.attrs["output_differentiable"]
                diff = bool(out_flags[0]) and any(
                    ch.spec.differentiable for ch in new_inputs
                )
            elif nd.op == "region_out":
                parent = new_inputs[0]
                out_idx = int(nd.attrs["output_index"])
                diff = bool(parent.attrs["output_differentiable"][out_idx]) and any(
                    ch.spec.differentiable for ch in parent.inputs
                )
            else:
                diff = any(ch.spec.differentiable for ch in new_inputs)
            new_spec = replace(nd.spec, differentiable=diff)
            out = (
                nd
                if new_inputs == nd.inputs and new_spec == nd.spec
                else Node(nd.op, new_inputs, new_spec, nd.attributes)
            )
        memo[nd] = out
        orig_by_aligned[out] = nd
        return out

    aligned_outputs = {k: _clone(v) for k, v in body_prog.outputs.items()}
    aligned_defs = tuple(_clone(nd) for nd in body_prog.nodes)
    aligned = Program(
        aligned_outputs,
        definitions=aligned_defs,
        provenance=body_prog.provenance,
    )
    return aligned, orig_by_aligned


def _find_compact_node_stats(
    body_prog: Program,
    body_in_names: tuple[str, ...],
    policy: RegionPolicy,
) -> list[Node]:
    """Identify compact ``O(N)`` reduction stats inside a region body (100% generic).

    Selects internal low-cardinality reduction outputs (``runtime_indexed_max``,
    ``runtime_indexed_scatter_add``, ``runtime_segment_sum``) along ``dst_idx``
    (or strictly smaller than their source tensor) that feed downstream ops
    inside ``body_prog`` (such as segmented softmax ``(m, l)`` or per-receiver
    normalization moments). Promoting these compact ``O(N)`` tensors to
    auxiliary forward outputs eliminates a redundant full forward reduction
    sweep in the paired VJP region while keeping all ``O(E)`` intermediates
    locally recomputed.
    """
    dst_idx_name = (
        body_in_names[policy.dst_idx_input]
        if policy.dst_idx_input is not None
        and 0 <= policy.dst_idx_input < len(body_in_names)
        else None
    )
    live = body_prog.live_nodes
    live_consumers: dict[Node, list[Node]] = {}
    for nd in live:
        for ch in nd.inputs:
            live_consumers.setdefault(ch, []).append(nd)
    body_output_nodes = set(body_prog.outputs.values())

    candidates: list[Node] = []
    for u in live:
        if u.op not in (
            "runtime_indexed_max",
            "runtime_indexed_scatter_add",
            "runtime_segment_sum",
        ):
            continue
        if u.spec.dtype not in ("float32", "float64"):
            continue
        # Must either feed downstream ops inside the body (internal stat) or
        # already be a region output (free reuse with zero extra output slots).
        if not live_consumers.get(u) and u not in body_output_nodes:
            continue
        src = u.inputs[1] if u.op == "runtime_indexed_max" else u.inputs[0]
        if dst_idx_name is not None and u.op in (
            "runtime_indexed_max",
            "runtime_indexed_scatter_add",
        ):
            maps = u.inputs[2:] if u.op == "runtime_indexed_max" else u.inputs[1:]
            if len(maps) != 1 or tuple(u.attrs.get("axes", ())) != (0,):
                continue
            idx_root = _unwrap_index_node(maps[0])
            if idx_root.op != "input" or idx_root.attrs["name"] != dst_idx_name:
                continue
            # Structural receiver-axis reduction on dst_idx: accept whenever
            # the output is not larger than the source (or has a distinct
            # leading domain, e.g. node_sym vs edge_sym even if trace E == N).
            distinct_leading = (
                bool(u.spec.indices)
                and bool(src.spec.indices)
                and u.spec.indices[0].domain != src.spec.indices[0].domain
            )
            if not (u.spec.size <= src.spec.size or distinct_leading):
                continue
        else:
            if not (u.spec.size < src.spec.size):
                continue
        candidates.append(u)
    return candidates


def _differentiate_region_call_jvp(
    node: Node,
    in_tangents: list[Node | None],
    *,
    max_elements: int,
    allow_external_mask_where: bool,
    allow_comparison_where: bool,
    allow_higher_order_where: bool,
    recognize_special_derivatives: bool,
    guard_singularities: bool,
) -> tuple[tuple[Node | None, ...], list[Node]]:
    """Recursively differentiate a ``region_call`` in forward-mode JVP."""
    n_out = int(node.attrs["n_outputs"])
    active_flags = tuple(
        t is not None
        and inp.spec.dtype in ("float32", "float64", "complex64", "complex128")
        for inp, t in zip(node.inputs, in_tangents, strict=True)
    )
    if not any(active_flags):
        return tuple([None] * n_out), []

    body_prog = region_body_program(node)
    policy = region_policy(node)
    body_in_names = tuple(node.attrs["input_names"])
    body_out_names = tuple(node.attrs["output_names"])
    body_diff, _ = _align_region_body_differentiability(
        body_prog, body_in_names, active_flags
    )

    active_in_indices = [i for i, fl in enumerate(active_flags) if fl]
    active_body_in_names = tuple(body_in_names[i] for i in active_in_indices)

    # Guard against tangent input name collisions (`d_<in_name>`) inside body.
    existing_names = {
        nd.attrs["name"] for nd in body_diff.nodes if nd.op == "input"
    } | set(body_diff.outputs)
    safe_body = body_diff
    safe_in_names = list(body_in_names)
    in_renames: dict[Node, Node] = {}
    used_safe = set(existing_names)
    for idx in active_in_indices:
        nm = body_in_names[idx]
        if f"{TANGENT_PREFIX}{nm}" in existing_names:
            fresh = _unique_identifier(f"p_{idx}", used_safe)
            safe_in_names[idx] = fresh
            for nd in body_diff.nodes:
                if nd.op == "input" and nd.attrs["name"] == nm:
                    in_renames[nd] = input_tensor(fresh, nd.spec)
    if in_renames:
        safe_body = rebuild_program(body_diff, in_renames)
        active_body_in_names = tuple(safe_in_names[i] for i in active_in_indices)

    jvp_res = linearize(
        safe_body,
        active_body_in_names,
        outputs=body_out_names,
        max_elements=max_elements,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
        allow_higher_order_where=allow_higher_order_where,
        recognize_special_derivatives=recognize_special_derivatives,
        guard_singularities=guard_singularities,
    )
    jvp_body = jvp_res.program

    kept_outs: list[tuple[int, Node]] = []
    for j, onm in enumerate(body_out_names):
        t_nd = jvp_body.outputs[f"{TANGENT_PREFIX}{onm}"]
        if not _is_uniform_zero_node(t_nd):
            kept_outs.append((j, t_nd))
    if not kept_outs:
        return tuple([None] * n_out), []

    raw_jvp_prog = Program({f"tan_{k}": t_nd for k, (_, t_nd) in enumerate(kept_outs)})
    live_in_names = {
        nd.attrs["name"] for nd in raw_jvp_prog.live_nodes if nd.op == "input"
    }

    jvp_outer_inputs: list[Node] = []
    jvp_in_names: list[str] = []
    used_jvp_names: set[str] = set()
    rename_map: dict[Node, Node] = {}
    new_dst_pos: int | None = None
    new_src_pos: int | None = None

    for k, (safe_nm, outer_nd) in enumerate(
        zip(safe_in_names, node.inputs, strict=True)
    ):
        if safe_nm not in live_in_names:
            continue
        pos = len(jvp_outer_inputs)
        if policy.dst_idx_input == k:
            new_dst_pos = pos
        if policy.src_idx_input == k:
            new_src_pos = pos
        clean_nm = _unique_identifier(f"in_{pos}", used_jvp_names)
        jvp_in_names.append(clean_nm)
        jvp_outer_inputs.append(outer_nd)
        for nd in raw_jvp_prog.live_nodes:
            if nd.op == "input" and nd.attrs["name"] == safe_nm:
                rename_map[nd] = input_tensor(clean_nm, nd.spec)

    for idx in active_in_indices:
        tan_nm = f"{TANGENT_PREFIX}{safe_in_names[idx]}"
        if tan_nm not in live_in_names:
            continue
        outer_tan = in_tangents[idx]
        assert outer_tan is not None
        clean_nm = _unique_identifier(f"tan_in_{idx}", used_jvp_names)
        jvp_in_names.append(clean_nm)
        jvp_outer_inputs.append(outer_tan)
        for nd in raw_jvp_prog.live_nodes:
            if nd.op == "input" and nd.attrs["name"] == tan_nm:
                rename_map[nd] = input_tensor(clean_nm, nd.spec)

    clean_jvp_prog = rebuild_program(raw_jvp_prog, rename_map)
    jvp_out_names = tuple(f"tan_{k}" for k in range(len(kept_outs)))
    jvp_policy = RegionPolicy(
        kind=policy.kind,
        edge_sym=policy.edge_sym,
        node_sym=policy.node_sym,
        dst_idx_input=new_dst_pos,
        src_idx_input=new_src_pos,
        save_node_stats=False,
        remat_edge_intermediates=policy.remat_edge_intermediates,
    )
    base_name = node.attrs.get("name", "region")
    emitted = region_call_multi(
        clean_jvp_prog,
        jvp_outer_inputs,
        input_names=jvp_in_names,
        output_names=jvp_out_names,
        policy=jvp_policy,
        name=f"{base_name}_jvp",
    )
    result: list[Node | None] = [None] * n_out
    for k, (orig_j, _) in enumerate(kept_outs):
        result[orig_j] = emitted[k]
    return tuple(result), list(emitted)


def _differentiate_region_call_vjp(
    node: Node,
    out_cotangents: tuple[Node | None, ...],
    active_flags: tuple[bool, ...],
    region_out_siblings: Mapping[int, Node],
    fwd_region_replacements: dict[Node, Node],
    *,
    max_elements: int,
    allow_external_mask_where: bool,
    allow_comparison_where: bool,
    allow_higher_order_where: bool,
    recognize_special_derivatives: bool,
    guard_singularities: bool,
) -> tuple[list[Node | None], list[Node]]:
    """Generic recursive local-recomputation VJP for a ``region_call`` node.

    1. Recursively runs ``transpose_program()`` on the deserialized body.
    2. Automatically promotes compact ``O(N)`` reduction stats (when enabled by
       ``policy.save_node_stats``) to auxiliary outputs of an augmented forward
       ``region_call``, rewriting references inside ``vjp_body`` to read those
       saved stats while keeping all ``O(E)`` intermediates locally recomputed.
    3. Emits a paired backward ``region_call`` with collision-free internal
       ports so arbitrary higher-order AD composes cleanly.
    """
    n_inputs = len(node.inputs)
    active_in_indices = [
        i
        for i, act in enumerate(active_flags)
        if act
        and node.inputs[i].spec.dtype
        in ("float32", "float64", "complex64", "complex128")
    ]
    if not active_in_indices:
        return [None] * n_inputs, []

    active_out_indices = [j for j, c in enumerate(out_cotangents) if c is not None]
    if not active_out_indices:
        return [None] * n_inputs, []

    body_prog = region_body_program(node)
    policy = region_policy(node)
    body_in_names = tuple(node.attrs["input_names"])
    body_out_names = tuple(node.attrs["output_names"])

    active_in_set = set(active_in_indices)
    aligned_flags = tuple(i in active_in_set for i in range(n_inputs))
    body_diff, orig_by_aligned = _align_region_body_differentiability(
        body_prog, body_in_names, aligned_flags
    )

    # Ensure cotangent input names (`bar_<out>`) cannot collide with existing
    # input or output names in `body_diff` (e.g. during higher-order AD).
    existing_body_names = {
        nd.attrs["name"] for nd in body_diff.nodes if nd.op == "input"
    } | set(body_diff.outputs)
    used_safe_out = set(existing_body_names)
    safe_out_map: dict[int, str] = {}
    safe_body_outputs = dict(body_diff.outputs)
    for j in active_out_indices:
        onm = body_out_names[j]
        if f"{COTANGENT_PREFIX}{onm}" in existing_body_names:
            fresh_out = _unique_identifier(f"r_out_{j}", used_safe_out)
            safe_body_outputs[fresh_out] = body_diff.outputs[onm]
            safe_out_map[j] = fresh_out
        else:
            safe_out_map[j] = onm

    body_for_ad = (
        Program(
            safe_body_outputs,
            definitions=body_diff.nodes,
            provenance=body_diff.provenance,
        )
        if any(safe_out_map[j] != body_out_names[j] for j in active_out_indices)
        else body_diff
    )
    active_out_names_safe = tuple(safe_out_map[j] for j in active_out_indices)
    active_body_in_names = tuple(body_in_names[i] for i in active_in_indices)

    vjp_res = transpose_program(
        body_for_ad,
        active_out_names_safe,
        inputs=active_body_in_names,
        max_elements=max_elements,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
        allow_higher_order_where=allow_higher_order_where,
        recognize_special_derivatives=recognize_special_derivatives,
        guard_singularities=guard_singularities,
    )
    vjp_body = vjp_res.program

    # Automatic compact O(N) stat promotion (100% generic, shape/op-driven).
    extra_generated: list[Node] = []
    stat_in_bindings: list[tuple[str, Node]] = []
    if policy.save_node_stats:
        vjp_live = vjp_body.live_nodes
        vjp_live_set = set(vjp_live)
        vjp_consumers: dict[Node, list[Node]] = {}
        for vnd in vjp_live:
            for ch in vnd.inputs:
                vjp_consumers.setdefault(ch, []).append(vnd)

        cand_stats = _find_compact_node_stats(body_diff, body_in_names, policy)
        promoted_stats: list[Node] = []
        seen_stats: set[Node] = set()
        for r in cand_stats:
            if r not in vjp_live_set:
                continue
            cons = vjp_consumers.get(r)
            # When a compact reduction (e.g. runtime_indexed_max) is only read
            # through stop_gradient(r), promote the stop_gradient node itself
            # so its non-differentiable contract is preserved across 2nd-order AD.
            if (
                cons is not None
                and len(cons) == 1
                and cons[0].op == "stop_gradient"
                and cons[0] in orig_by_aligned
            ):
                stat_nd = cons[0]
            else:
                stat_nd = r
            if stat_nd not in seen_stats:
                seen_stats.add(stat_nd)
                promoted_stats.append(stat_nd)

        if promoted_stats:
            existing_out_slot = {
                body_prog.outputs[onm]: j for j, onm in enumerate(body_out_names)
            }
            used_aug_outs = set(body_prog.outputs)
            aug_outputs = dict(body_prog.outputs)
            new_stat_out_names: list[str] = []
            stat_slots: list[int] = []

            for r_idx, stat_nd in enumerate(promoted_stats):
                orig_stat = orig_by_aligned[stat_nd]
                if orig_stat in existing_out_slot:
                    stat_slots.append(existing_out_slot[orig_stat])
                else:
                    out_nm = _unique_identifier(f"stat_{r_idx}", used_aug_outs)
                    aug_outputs[out_nm] = orig_stat
                    slot = len(body_out_names) + len(new_stat_out_names)
                    new_stat_out_names.append(out_nm)
                    stat_slots.append(slot)

            if new_stat_out_names:
                aug_out_names = (*body_out_names, *new_stat_out_names)
                aug_body = Program(aug_outputs, provenance=body_prog.provenance)
                prev_stat_idxs = tuple(node.attrs.get("saved_stat_indices", ()))
                all_stat_idxs = tuple(dict.fromkeys((*prev_stat_idxs, *stat_slots)))
                aug_fwd_nodes = region_call_multi(
                    aug_body,
                    node.inputs,
                    input_names=body_in_names,
                    output_names=aug_out_names,
                    policy=policy,
                    name=node.attrs.get("name"),
                    saved_stat_indices=all_stat_idxs,
                )
                fwd_region_replacements[node] = aug_fwd_nodes[0]
                for sib_idx, sib_node in region_out_siblings.items():
                    fwd_region_replacements[sib_node] = aug_fwd_nodes[sib_idx]
                outer_stat_nodes = [aug_fwd_nodes[slot] for slot in stat_slots]
                extra_generated.append(aug_fwd_nodes[0])
                for s_nd in outer_stat_nodes:
                    if s_nd is not aug_fwd_nodes[0]:
                        extra_generated.append(s_nd)
            else:
                outer_stat_nodes = []
                for slot in stat_slots:
                    if slot == 0:
                        outer_stat_nodes.append(node)
                    elif slot in region_out_siblings:
                        outer_stat_nodes.append(region_out_siblings[slot])
                    else:
                        ro = region_out(node, slot)
                        extra_generated.append(ro)
                        outer_stat_nodes.append(ro)

            used_vjp_in = {
                nd.attrs["name"] for nd in vjp_body.nodes if nd.op == "input"
            } | set(vjp_body.outputs)
            stat_replacements: dict[Node, Node] = {}
            for r_idx, (stat_nd, outer_s_nd) in enumerate(
                zip(promoted_stats, outer_stat_nodes, strict=True)
            ):
                stat_in_nm = _unique_identifier(f"saved_stat_{r_idx}", used_vjp_in)
                stat_in_spec = replace(
                    stat_nd.spec,
                    role="input",
                    differentiable=stat_nd.spec.differentiable,
                )
                stat_replacements[stat_nd] = input_tensor(stat_in_nm, stat_in_spec)
                stat_in_bindings.append((stat_in_nm, outer_s_nd))
            vjp_body = rebuild_program(vjp_body, stat_replacements)

    # Filter out provably zero gradients so dead/stop_gradient inputs emit None.
    kept_grads: list[tuple[int, Node]] = []
    for idx in active_in_indices:
        g_nd = vjp_body.outputs[f"{COTANGENT_PREFIX}{body_in_names[idx]}"]
        if not _is_uniform_zero_node(g_nd):
            kept_grads.append((idx, g_nd))
    if not kept_grads:
        return [None] * n_inputs, extra_generated

    raw_vjp_prog = Program(
        {f"grad_{g}": g_nd for g, (_, g_nd) in enumerate(kept_grads)}
    )
    live_vjp_inputs = {
        nd.attrs["name"] for nd in raw_vjp_prog.live_nodes if nd.op == "input"
    }

    # Package clean, collision-free input ports (`in_*`, `stat_*`, `cot_*`)
    # and output ports (`grad_*`) so higher-order AD can differentiate the
    # resulting csr_tile_vjp region arbitrarily many times without name clashes.
    vjp_outer_inputs: list[Node] = []
    vjp_in_names: list[str] = []
    used_clean_names: set[str] = set()
    rename_inputs: dict[Node, Node] = {}
    new_dst_pos: int | None = None
    new_src_pos: int | None = None

    for k, (in_nm, outer_inp) in enumerate(
        zip(body_in_names, node.inputs, strict=True)
    ):
        if in_nm not in live_vjp_inputs:
            continue
        pos = len(vjp_outer_inputs)
        if policy.dst_idx_input == k:
            new_dst_pos = pos
        if policy.src_idx_input == k:
            new_src_pos = pos
        clean_nm = _unique_identifier(f"in_{pos}", used_clean_names)
        vjp_in_names.append(clean_nm)
        vjp_outer_inputs.append(outer_inp)
        for nd in raw_vjp_prog.live_nodes:
            if nd.op == "input" and nd.attrs["name"] == in_nm:
                rename_inputs[nd] = input_tensor(clean_nm, nd.spec)

    for r_idx, (stat_in_nm, outer_s_nd) in enumerate(stat_in_bindings):
        if stat_in_nm not in live_vjp_inputs:
            continue
        clean_nm = _unique_identifier(f"stat_{r_idx}", used_clean_names)
        vjp_in_names.append(clean_nm)
        vjp_outer_inputs.append(outer_s_nd)
        for nd in raw_vjp_prog.live_nodes:
            if nd.op == "input" and nd.attrs["name"] == stat_in_nm:
                rename_inputs[nd] = input_tensor(clean_nm, nd.spec)

    for c_idx, j in enumerate(active_out_indices):
        cot_raw_nm = f"{COTANGENT_PREFIX}{safe_out_map[j]}"
        if cot_raw_nm not in live_vjp_inputs:
            continue
        outer_cot = out_cotangents[j]
        assert outer_cot is not None
        clean_nm = _unique_identifier(f"cot_{c_idx}", used_clean_names)
        vjp_in_names.append(clean_nm)
        vjp_outer_inputs.append(outer_cot)
        for nd in raw_vjp_prog.live_nodes:
            if nd.op == "input" and nd.attrs["name"] == cot_raw_nm:
                rename_inputs[nd] = input_tensor(clean_nm, nd.spec)

    clean_vjp_prog = rebuild_program(raw_vjp_prog, rename_inputs)
    vjp_out_names = tuple(f"grad_{g}" for g in range(len(kept_grads)))
    vjp_kind = (
        "csr_tile_vjp"
        if policy.kind in ("csr_tile_fwd", "csr_tile_vjp")
        else "checkpoint_tile"
    )
    vjp_policy = RegionPolicy(
        kind=vjp_kind,
        edge_sym=policy.edge_sym,
        node_sym=policy.node_sym,
        dst_idx_input=new_dst_pos,
        src_idx_input=new_src_pos,
        save_node_stats=False,
        remat_edge_intermediates=policy.remat_edge_intermediates,
    )
    base_name = node.attrs.get("name", "region")
    vjp_outs = region_call_multi(
        clean_vjp_prog,
        vjp_outer_inputs,
        input_names=vjp_in_names,
        output_names=vjp_out_names,
        policy=vjp_policy,
        name=f"{base_name}_vjp",
    )

    contribs: list[Node | None] = [None] * n_inputs
    for g, (orig_idx, _) in enumerate(kept_grads):
        contribs[orig_idx] = vjp_outs[g]
    return contribs, [*extra_generated, *vjp_outs]


def linearize(
    program: Program,
    tangent_inputs: typing.Any,
    *,
    outputs: typing.Any = None,
    packed: typing.Any = None,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    allow_external_mask_where: bool = False,
    allow_comparison_where: bool = False,
    allow_higher_order_where: bool = False,
    recognize_special_derivatives: bool = True,
    guard_singularities: bool | None = None,
    math_policy: typing.Any = None,
    math_domain: typing.Any = None,
) -> JVPProgram:
    """Generate a demand-driven forward derivative :class:`Program`.

    The generated program takes the original inputs plus ``d_<name>`` tangent
    inputs and returns ``d_<output>`` tangents.  Only requested tangent inputs
    and output tangents are generated.

    Supports both real (``float32``/``float64``) and complex
    (``complex64``/``complex128``, via exact R-linear / Wirtinger splitting)
    programs, composable to arbitrary order.

    ``recognize_special_derivatives`` (default ``True``) automatically detects
    composite special derivatives (such as LogSumExp, Softplus, Sigmoid, SiLU,
    LogAddExp, ``x * log(x)``, symmetric quadratic forms, and affine
    zero-second-derivative subgraphs) and emits overflow-free / simplified derivatives.
    ``guard_singularities`` controls removable-singularity guards for
    ``sqrt(sum(x^2))``, ``sin(x) / x``, and ``(exp(x) - 1) / x``; ``None``
    (default) enables them automatically whenever ``allow_comparison_where`` or
    ``allow_higher_order_where`` is ``True`` and leaves them off otherwise so
    higher-order smooth AD never unexpectedly encounters comparison-derived
    ``where`` nodes.
    ``allow_higher_order_where=True`` permits arbitrary-order differentiation
    through ``where`` selectors.
    """
    from .special_ad import (
        analyze_polynomial_degrees,
        emit_special_jvp,
    )
    from .special_ad import (
        recognize_special_derivatives as _recognize_special,
    )

    if not isinstance(program, Program):
        raise TypeError("linearize requires a Program")
    if type(max_elements) is not int or max_elements < 0:
        raise ValueError("max_elements must be a nonnegative integer")
    if type(allow_external_mask_where) is not bool:
        raise TypeError("allow_external_mask_where must be Boolean")
    if type(allow_comparison_where) is not bool:
        raise TypeError("allow_comparison_where must be Boolean")
    if type(allow_higher_order_where) is not bool:
        raise TypeError("allow_higher_order_where must be Boolean")
    if type(recognize_special_derivatives) is not bool:
        raise TypeError("recognize_special_derivatives must be Boolean")
    if guard_singularities is not None and type(guard_singularities) is not bool:
        raise TypeError("guard_singularities must be Boolean or None")
    pre_math_report = None
    if math_policy is not None:
        from ..tensor.math_ir import (
            MathDomain,
            MathOptimizationPolicy,
            optimize_tensor_math,
        )

        if not isinstance(math_policy, MathOptimizationPolicy):
            raise TypeError("math_policy must be a MathOptimizationPolicy or None")
        if math_domain is not None and not isinstance(math_domain, MathDomain):
            raise TypeError("math_domain must be a MathDomain or None")
        if math_policy.enabled and math_policy.pre_ad:
            program, pre_math_report = optimize_tensor_math(
                program,
                domain=math_domain,
                policy=math_policy,
                stage="pre_ad",
            )
    if allow_higher_order_where:
        allow_external_mask_where = True
        allow_comparison_where = True
    effective_guard_singularities = (
        allow_comparison_where if guard_singularities is None else guard_singularities
    )
    if any(node.spec.is_complex for node in program.live_nodes):
        jvp_complex = _linearize_complex(
            program,
            tangent_inputs,
            outputs=outputs,
            packed=packed,
            max_elements=max_elements,
            allow_external_mask_where=allow_external_mask_where,
            allow_comparison_where=allow_comparison_where,
            allow_higher_order_where=allow_higher_order_where,
            recognize_special_derivatives=recognize_special_derivatives,
            guard_singularities=effective_guard_singularities,
        )
        if math_policy is not None:
            from ..tensor.math_ir import (
                MATH_IR_SCHEMA,
                MathDomain,
                math_optimization_cache_identity,
            )

            eff_domain = MathDomain() if math_domain is None else math_domain
            prov = jvp_complex.program.provenance
            stages_cx: dict[str, typing.Any] = {}
            if pre_math_report is not None:
                stages_cx["pre_ad"] = pre_math_report.to_payload()
            if math_policy.enabled and math_policy.post_ad:
                stages_cx["post_ad"] = {
                    "schema": MATH_IR_SCHEMA,
                    "stage": "post_ad",
                    "changed": False,
                    "fallback_reason": "complex_ad_passthrough",
                }
            prov["math_optimization"] = {
                "schema": MATH_IR_SCHEMA,
                "cache_identity": math_optimization_cache_identity(
                    math_policy, eff_domain
                ),
                "policy": math_policy.to_payload(),
                "domain": eff_domain.to_payload(),
                "stages": stages_cx,
            }
            return replace(
                jvp_complex,
                program=Program(
                    jvp_complex.program.outputs,
                    definitions=jvp_complex.program.definitions,
                    provenance=prov,
                ),
            )
        return jvp_complex
    primal_hash = program.logical_hash
    program, _layouts = (
        _expand_packed_inputs(program, packed) if packed else (program, {})
    )
    selected_outputs = _select_names(program.outputs, outputs, "output")
    needed = _ancestors(selected_outputs.values())
    special_matches = (
        _recognize_special(
            program, include_singularity_guards=effective_guard_singularities
        )
        if recognize_special_derivatives
        else {}
    )
    # Collect nodes needed along *differentiable* edges (excluding cancelled
    # max-shift ancestors of smooth special patterns like shifted logaddexp/logsumexp).
    diff_ancestors: set[Node] = set()
    _stack = list(selected_outputs.values())
    while _stack:
        cur = _stack.pop()
        if cur in diff_ancestors:
            continue
        diff_ancestors.add(cur)
        m = special_matches.get(cur)
        if m is not None:
            _stack.extend(m.inputs)
        elif cur.op not in ("stop_gradient", "floor", "round"):
            _stack.extend(cur.inputs)
    external_where = (allow_external_mask_where or allow_comparison_where) and any(
        node.op == "where" for node in program.live_nodes
    )
    if external_where:
        # Reuse the reference domain proof, never widen AD_PRIMITIVES. Further
        # restrict this consumer to the actually qualified FP64 generation domain.
        from .autodiff import _validate_reference_context

        _validate_reference_context(
            program, allow_comparison_where=allow_comparison_where
        )
        if any(
            node.spec.dtype not in ("bool", "int64", "float32", "float64")
            for node in program.live_nodes
        ):
            raise ValueError(
                "generated external-mask JVP requires float32 or float64 real arrays"
            )
        if packed or any(key.startswith("precision_") for key in program.provenance):
            raise ValueError(
                "generated external-mask JVP does not admit packed or precision policies"
            )
        if not allow_higher_order_where and any(
            program.provenance.get(key)
            for key in (
                "external_mask_where_jvp",
                "external_mask_where_vjp",
                "comparison_where_jvp",
                "comparison_where_vjp",
            )
        ):
            raise ValueError("higher-order external-mask generation is unsupported")
        needed = set(program.live_nodes)
    elif any(node.spec.dtype == "bool" for node in diff_ancestors):
        raise ValueError("Boolean TensorIR data and comparisons are non-differentiable")
    inputs = _input_nodes(program)
    requested = _select_names(
        {name: node for name, node in inputs.items() if node.spec.differentiable},
        tangent_inputs,
        "tangent input",
    )
    if external_where and not requested:
        raise ValueError("external-mask JVP requires a declared differentiable input")
    if external_where:
        _validate_external_mask_inputs(
            program, requested, "JVP", allow_comparison_where=allow_comparison_where
        )
    tangent_nodes = {}
    for name, node in requested.items():
        generated = f"{TANGENT_PREFIX}{name}"
        if generated in inputs or generated in program.outputs:
            raise ValueError(
                f"generated tangent name collides with input/output: {generated}"
            )
        tangent_nodes[name] = _derivative_input(node, generated)
    if external_where:
        from .autodiff import _real_derivative_nodes

        derivative_nodes = _real_derivative_nodes(program)
    else:
        derivative_nodes = diff_ancestors
    poly_degrees = (
        analyze_polynomial_degrees(program, set(requested))
        if recognize_special_derivatives and not external_where
        else {}
    )
    tangents: dict[Node, Node | None] = {}
    region_jvp_outs: dict[Node, tuple[Node | None, ...]] = {}
    generated_nodes = []
    applied_special: list[dict[str, str]] = []
    for node in program.nodes:
        if node not in needed:
            continue
        if node not in derivative_nodes:
            continue
        if (
            recognize_special_derivatives
            and not external_where
            and poly_degrees.get(node) == 0
        ):
            tangents[node] = None
            continue
        special_match = special_matches.get(node)
        if special_match is not None:
            tangent = emit_special_jvp(
                special_match, [tangents.get(inp) for inp in special_match.inputs]
            )
            if tangent is not None:
                applied_special.append(
                    {"code": special_match.rule_code, "kind": special_match.kind}
                )
        elif node.op == "region_call":
            in_tans = [tangents.get(inp) for inp in node.inputs]
            out_tans, extra_jvp = _differentiate_region_call_jvp(
                node,
                in_tans,
                max_elements=max_elements,
                allow_external_mask_where=allow_external_mask_where,
                allow_comparison_where=allow_comparison_where,
                allow_higher_order_where=allow_higher_order_where,
                recognize_special_derivatives=recognize_special_derivatives,
                guard_singularities=effective_guard_singularities,
            )
            region_jvp_outs[node] = out_tans
            generated_nodes.extend(extra_jvp)
            tangent = out_tans[0]
            if external_where and tangent is None:
                tangent = _zero_like(node)
        elif node.op == "region_out":
            parent = node.inputs[0]
            out_idx = int(node.attrs["output_index"])
            parent_tans = region_jvp_outs.get(parent)
            tangent = parent_tans[out_idx] if parent_tans is not None else None
            if external_where and tangent is None:
                tangent = _zero_like(node)
        elif node.op == "input":
            tangent = tangent_nodes.get(node.attrs["name"])
            if external_where and tangent is None:
                tangent = _zero_like(node)
        elif node.op in ("constant", "stop_gradient", "floor", "round"):
            tangent = _zero_like(node) if external_where else None
        elif external_where and node.op == "where":
            condition, left, right = node.inputs
            left_tangent, right_tangent = tangents[left], tangents[right]
            if left_tangent is None or right_tangent is None:
                raise ValueError("external-mask JVP requires real branch tangents")
            tangent = where(condition, left_tangent, right_tangent)
        else:
            tangent = _jvp_graph(
                node, [tangents.get(operand) for operand in node.inputs]
            )
        tangents[node] = tangent
        if tangent is not None:
            generated_nodes.append(tangent)
    validation = None
    if external_where:
        # Zero BEFORE reduction: reducing the primal itself could overflow despite
        # every primal element being finite. Output edges retain eager validation
        # through serialization, CSE/DCE and empty requested-output shapes.
        validation_values = []
        for root in program.outputs.values():
            root_tangent = tangents[root]
            if root_tangent is None:
                raise ValueError("external-mask JVP requires live output tangents")
            validation_values.extend((root, root_tangent))
        # Attach validation with an exact +1 multiplier. Adding a zero guard
        # to the tangent would turn a selected -0.0 into +0.0; multiplication
        # preserves every finite FP64 value, including signed zero/subnormals.
        if allow_comparison_where:
            # Even predicate-only and disconnected requested directions must be
            # checked when replaying a serialized derivative without the facade.
            validation_values.extend(tangent_nodes.values())
        validation = _external_mask_validation(validation_values)
    derivative_outputs = {}
    output_map = {}
    for name, node in selected_outputs.items():
        tangent = tangents[node]
        if tangent is None:
            tangent = _zero_like(node)
            generated_nodes.append(tangent)
        if external_where:
            if validation is None:
                raise ValueError("external-mask JVP requires live-domain validation")
            scale = (
                validation
                if validation.spec.dtype == tangent.spec.dtype
                else cast(validation, tangent.spec.dtype)
            )
            tangent = multiply(tangent, broadcast(scale, tangent.spec.indices, ()))
            generated_nodes.append(tangent)
        derivative_name = f"{TANGENT_PREFIX}{name}"
        derivative_outputs[derivative_name] = tangent
        output_map[derivative_name] = name
    definitions = tuple(
        dict.fromkeys([*program.nodes, *tangent_nodes.values(), *generated_nodes])
    )
    generated_program = Program(
        derivative_outputs,
        definitions,
        provenance={
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "jvp",
            "primal_logical_hash": primal_hash,
            "tangent_inputs": sorted(requested),
            "output_names": sorted(selected_outputs),
            "packed_inputs": program.provenance.get("packed_inputs", {}),
            "generation": "demand-driven",
            **({"special_derivatives": applied_special} if applied_special else {}),
            **derivative_precision_provenance(program),
            **(
                {
                    (
                        "comparison_where_jvp"
                        if allow_comparison_where
                        else "external_mask_where_jvp"
                    ): {
                        "version": 1,
                        "domain": (
                            "primal-comparison-generic-finite-fp64"
                            if allow_comparison_where
                            else "fixed-external-mask-generic-finite-fp64"
                        ),
                        "native_qualification": "materializing-cpu-only",
                        "validation": "all-live-primal-and-forward-domains",
                    }
                }
                if external_where
                else {}
            ),
        },
    )
    if external_where and not allow_higher_order_where:
        # The result is a first-order execution artifact, not a new AD input
        # space. Keep this boundary in typed feeds so reconstruction without
        # descriptive provenance cannot turn it into an unqualified higher order.
        generated_program = _rebuild(
            generated_program,
            {
                node: input_tensor(
                    node.attrs["name"], replace(node.spec, differentiable=False)
                )
                for node in generated_program.nodes
                if node.op == "input" and node.spec.differentiable
            },
        )
    if math_policy is not None:
        from ..tensor.math_ir import (
            MATH_IR_SCHEMA,
            DomainAssumption,
            MathDomain,
            math_optimization_cache_identity,
            optimize_tensor_math,
        )

        eff_domain = MathDomain() if math_domain is None else math_domain
        # Generated AD tangent/cotangent inputs are finite-checked by TensorIR
        # execution; include finite=True assumptions for them unless the caller
        # explicitly supplied an assumption for that name.
        ad_gen_names = (
            *(f"{TANGENT_PREFIX}{name}" for name in sorted(requested)),
            *(
                f"{TANGENT_PREFIX}{name}"
                for name in program.provenance.get("tangent_inputs", ())
            ),
            *(
                f"{COTANGENT_PREFIX}{name}"
                for name in program.provenance.get("cotangent_outputs", ())
            ),
        )
        ad_extra = tuple(
            DomainAssumption(aname, finite=True)
            for aname in dict.fromkeys(ad_gen_names)
            if eff_domain.assumption_for(aname) is None
        )
        post_domain = (
            MathDomain(
                (*eff_domain.assumptions, *ad_extra),
                positive_sums=eff_domain.positive_sums,
                nonzero_sums=eff_domain.nonzero_sums,
            )
            if ad_extra
            else eff_domain
        )
        post_math_report = None
        if math_policy.enabled and math_policy.post_ad:
            generated_program, post_math_report = optimize_tensor_math(
                generated_program,
                domain=post_domain,
                policy=math_policy,
                stage="post_ad",
            )
        prov = generated_program.provenance
        stages: dict[str, typing.Any] = {}
        if pre_math_report is not None:
            stages["pre_ad"] = pre_math_report.to_payload()
        if post_math_report is not None:
            stages["post_ad"] = post_math_report.to_payload()
        prov["math_optimization"] = {
            "schema": MATH_IR_SCHEMA,
            "cache_identity": math_optimization_cache_identity(math_policy, eff_domain),
            "policy": math_policy.to_payload(),
            "domain": eff_domain.to_payload(),
            "stages": stages,
        }
        generated_program = Program(
            generated_program.outputs,
            definitions=generated_program.definitions,
            provenance=prov,
        )
    return JVPProgram(
        generated_program,
        primal_hash,
        tuple(sorted(requested)),
        tuple(sorted(selected_outputs)),
        {f"{TANGENT_PREFIX}{name}": name for name in sorted(requested)},
        output_map,
    )


def transpose_program(
    program: Program,
    cotangent_outputs: typing.Any,
    *,
    inputs: typing.Any = None,
    packed: typing.Any = None,
    max_elements: int = DEFAULT_MAX_ELEMENTS,
    allow_external_mask_where: bool = False,
    allow_comparison_where: bool = False,
    allow_higher_order_where: bool = False,
    recognize_special_derivatives: bool = True,
    guard_singularities: bool | None = None,
    math_policy: typing.Any = None,
    math_domain: typing.Any = None,
) -> VJPProgram:
    """Generate a demand-driven reverse derivative :class:`Program`.

    The generated program takes the original inputs plus ``bar_<output>``
    cotangent inputs and returns ``bar_<input>`` cotangents.  Reverse programs
    are generated only for primal nodes on a path from a requested input to a
    requested output.

    Supports both real (``float32``/``float64``) and complex
    (``complex64``/``complex128``, via exact R-linear / Wirtinger splitting)
    programs, composable to arbitrary order.

    ``recognize_special_derivatives`` (default ``True``) automatically detects
    composite special derivatives (LogSumExp, Softplus, Sigmoid, SiLU,
    LogAddExp, ``x * log(x)``, symmetric quadratic forms, and affine
    zero-second-derivative subgraphs). ``guard_singularities`` controls
    removable-singularity guards for ``sqrt(sum(x^2))``, ``sin(x) / x``, and
    ``(exp(x) - 1) / x``; ``None`` (default) enables them automatically
    whenever ``allow_comparison_where`` or ``allow_higher_order_where`` is
    ``True`` and leaves them off otherwise. ``allow_higher_order_where=True``
    permits arbitrary-order differentiation through ``where`` selectors.
    """
    from .special_ad import (
        emit_special_vjp,
    )
    from .special_ad import (
        recognize_special_derivatives as _recognize_special,
    )

    if not isinstance(program, Program):
        raise TypeError("transpose_program requires a Program")
    if type(max_elements) is not int or max_elements < 0:
        raise ValueError("max_elements must be a nonnegative integer")
    if type(allow_external_mask_where) is not bool:
        raise TypeError("allow_external_mask_where must be Boolean")
    if type(allow_comparison_where) is not bool:
        raise TypeError("allow_comparison_where must be Boolean")
    if type(allow_higher_order_where) is not bool:
        raise TypeError("allow_higher_order_where must be Boolean")
    if type(recognize_special_derivatives) is not bool:
        raise TypeError("recognize_special_derivatives must be Boolean")
    if guard_singularities is not None and type(guard_singularities) is not bool:
        raise TypeError("guard_singularities must be Boolean or None")
    pre_math_report = None
    if math_policy is not None:
        from ..tensor.math_ir import (
            MathDomain,
            MathOptimizationPolicy,
            optimize_tensor_math,
        )

        if not isinstance(math_policy, MathOptimizationPolicy):
            raise TypeError("math_policy must be a MathOptimizationPolicy or None")
        if math_domain is not None and not isinstance(math_domain, MathDomain):
            raise TypeError("math_domain must be a MathDomain or None")
        if math_policy.enabled and math_policy.pre_ad:
            program, pre_math_report = optimize_tensor_math(
                program,
                domain=math_domain,
                policy=math_policy,
                stage="pre_ad",
            )
    if allow_higher_order_where:
        allow_external_mask_where = True
        allow_comparison_where = True
    effective_guard_singularities = (
        allow_comparison_where if guard_singularities is None else guard_singularities
    )
    if any(node.spec.is_complex for node in program.live_nodes):
        vjp_complex = _transpose_complex(
            program,
            cotangent_outputs,
            inputs=inputs,
            packed=packed,
            max_elements=max_elements,
            allow_external_mask_where=allow_external_mask_where,
            allow_comparison_where=allow_comparison_where,
            allow_higher_order_where=allow_higher_order_where,
            recognize_special_derivatives=recognize_special_derivatives,
            guard_singularities=effective_guard_singularities,
        )
        if math_policy is not None:
            from ..tensor.math_ir import (
                MATH_IR_SCHEMA,
                MathDomain,
                math_optimization_cache_identity,
            )

            eff_domain = MathDomain() if math_domain is None else math_domain
            prov = vjp_complex.program.provenance
            stages_vcx: dict[str, typing.Any] = {}
            if pre_math_report is not None:
                stages_vcx["pre_ad"] = pre_math_report.to_payload()
            if math_policy.enabled and math_policy.post_ad:
                stages_vcx["post_ad"] = {
                    "schema": MATH_IR_SCHEMA,
                    "stage": "post_ad",
                    "changed": False,
                    "fallback_reason": "complex_ad_passthrough",
                }
            prov["math_optimization"] = {
                "schema": MATH_IR_SCHEMA,
                "cache_identity": math_optimization_cache_identity(
                    math_policy, eff_domain
                ),
                "policy": math_policy.to_payload(),
                "domain": eff_domain.to_payload(),
                "stages": stages_vcx,
            }
            return replace(
                vjp_complex,
                program=Program(
                    vjp_complex.program.outputs,
                    definitions=vjp_complex.program.definitions,
                    provenance=prov,
                ),
            )
        return vjp_complex
    primal_hash = program.logical_hash
    program, layouts = (
        _expand_packed_inputs(program, packed) if packed else (program, {})
    )
    selected_outputs = _select_names(
        program.outputs, cotangent_outputs, "cotangent output"
    )
    needed = _ancestors(selected_outputs.values())
    special_matches = (
        _recognize_special(
            program, include_singularity_guards=effective_guard_singularities
        )
        if recognize_special_derivatives
        else {}
    )
    diff_ancestors: set[Node] = set()
    _stack = list(selected_outputs.values())
    while _stack:
        cur = _stack.pop()
        if cur in diff_ancestors:
            continue
        diff_ancestors.add(cur)
        m = special_matches.get(cur)
        if m is not None:
            _stack.extend(m.inputs)
        elif cur.op not in ("stop_gradient", "floor", "round"):
            _stack.extend(cur.inputs)
    external_where = (allow_external_mask_where or allow_comparison_where) and any(
        node.op == "where" for node in program.live_nodes
    )
    if external_where:
        from .autodiff import _validate_reference_context

        _validate_reference_context(
            program, allow_comparison_where=allow_comparison_where
        )
        if any(
            node.spec.dtype not in ("bool", "int64", "float32", "float64")
            for node in program.live_nodes
        ):
            raise ValueError(
                "generated external-mask VJP requires float32 or float64 real arrays"
            )
        if packed or any(key.startswith("precision_") for key in program.provenance):
            raise ValueError(
                "generated external-mask VJP does not admit packed or precision policies"
            )
        if not allow_higher_order_where and any(
            program.provenance.get(key)
            for key in (
                "external_mask_where_jvp",
                "external_mask_where_vjp",
                "comparison_where_jvp",
                "comparison_where_vjp",
            )
        ):
            raise ValueError("higher-order external-mask generation is unsupported")
        needed = set(program.live_nodes)
    elif any(node.spec.dtype == "bool" for node in diff_ancestors):
        raise ValueError("Boolean TensorIR data and comparisons are non-differentiable")
    differentiable = {
        name: node
        for name, node in _input_nodes(program).items()
        if node.spec.differentiable
    }
    selected_inputs = _select_names(differentiable, inputs, "input")
    if external_where:
        _validate_external_mask_inputs(
            program,
            selected_inputs,
            "VJP",
            allow_comparison_where=allow_comparison_where,
        )
    groups = _input_groups(program)
    roots = (node for name in selected_inputs for node in groups[name])
    relevant = needed & _descendants_of(program, roots)
    bar_terms: dict[Node, list[Node]] = {}
    cotangent_nodes: list[Node] = []
    for name, node in selected_outputs.items():
        generated = f"{COTANGENT_PREFIX}{name}"
        if generated in _input_nodes(program) or generated in program.outputs:
            raise ValueError(
                f"generated cotangent name collides with input/output: {generated}"
            )
        cotangent = _derivative_input(node, generated)
        cotangent_nodes.append(cotangent)
        bar_terms.setdefault(node, []).append(cotangent)
    # Pre-AD StaticSupport analysis on primal einsum matrix operands so
    # ``_vjp_einsum`` emits structured ``sampled_contract`` VJPs directly
    # without constructing dense cotangents for sparse/block-diagonal matrices.
    primal_sparse_pairs: dict[Node, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    if any(n.op == "einsum" for n in relevant):
        from ..tensor.static_support import analyze_primal_sparse_matrix_pairs

        primal_sparse_pairs = analyze_primal_sparse_matrix_pairs(program, relevant)
    generated_nodes: list[Node] = list(cotangent_nodes)
    unwrapped_adds: set[Node] = set()
    applied_special: list[dict[str, str]] = []
    # Map each primary multi-output external_call node to its forward secondary
    # output nodes (including auxiliary outputs kept in program.nodes).
    ext_out_siblings: dict[Node, dict[int, Node]] = {}
    region_out_siblings: dict[Node, dict[int, Node]] = {}
    for nd_fwd in program.nodes:
        if nd_fwd.op == "external_call_out":
            ext_out_siblings.setdefault(nd_fwd.inputs[0], {})[
                int(nd_fwd.attrs["output_index"])
            ] = nd_fwd
        elif nd_fwd.op == "region_out":
            region_out_siblings.setdefault(nd_fwd.inputs[0], {})[
                int(nd_fwd.attrs["output_index"])
            ] = nd_fwd
    ext_collected_bars: dict[Node, dict[int, Node]] = {}
    region_collected_bars: dict[Node, dict[int, Node]] = {}
    fwd_region_replacements: dict[Node, Node] = {}
    for node in reversed(program.nodes):
        if node not in relevant or node.op in ("input", "constant"):
            continue
        if node.op == "region_out":
            terms_rsec = bar_terms.get(node)
            if terms_rsec:
                bar_rsec = _combine(terms_rsec, unwrapped=unwrapped_adds)
                assert bar_rsec is not None
                if len(terms_rsec) > 1:
                    generated_nodes.append(bar_rsec)
                region_collected_bars.setdefault(node.inputs[0], {})[
                    int(node.attrs["output_index"])
                ] = bar_rsec
            continue
        if node.op == "region_call":
            rsec_bars = region_collected_bars.get(node, {})
            terms_rpri = bar_terms.get(node)
            if not terms_rpri and not rsec_bars:
                continue
            rbar_0: Node | None = None
            if terms_rpri:
                rbar_0 = _combine(terms_rpri, unwrapped=unwrapped_adds)
                assert rbar_0 is not None
                if len(terms_rpri) > 1:
                    generated_nodes.append(rbar_0)
            n_rout = int(node.attrs["n_outputs"])
            rout_cotangents: tuple[Node | None, ...] = (
                rbar_0,
                *(rsec_bars.get(j) for j in range(1, n_rout)),
            )
            active_reg = tuple(operand in relevant for operand in node.inputs)
            reg_contribs, extra_reg_nodes = _differentiate_region_call_vjp(
                node,
                rout_cotangents,
                active_reg,
                region_out_siblings.get(node, {}),
                fwd_region_replacements,
                max_elements=max_elements,
                allow_external_mask_where=allow_external_mask_where,
                allow_comparison_where=allow_comparison_where,
                allow_higher_order_where=allow_higher_order_where,
                recognize_special_derivatives=recognize_special_derivatives,
                guard_singularities=effective_guard_singularities,
            )
            generated_nodes.extend(extra_reg_nodes)
            for operand, contribution in zip(node.inputs, reg_contribs, strict=True):
                if contribution is None:
                    continue
                generated_nodes.append(contribution)
                bar_terms.setdefault(operand, []).append(contribution)
            continue
        if node.op == "external_call_out":
            terms_sec = bar_terms.get(node)
            if terms_sec:
                bar_sec = _combine(terms_sec, unwrapped=unwrapped_adds)
                assert bar_sec is not None
                if len(terms_sec) > 1:
                    generated_nodes.append(bar_sec)
                ext_collected_bars.setdefault(node.inputs[0], {})[
                    int(node.attrs["output_index"])
                ] = bar_sec
            continue
        if node.op == "external_call":
            sec_bars = ext_collected_bars.get(node, {})
            terms_pri = bar_terms.get(node)
            if not terms_pri and not sec_bars:
                continue
            bar_0: Node | None = None
            if terms_pri:
                bar_0 = _combine(terms_pri, unwrapped=unwrapped_adds)
                assert bar_0 is not None
                if len(terms_pri) > 1:
                    generated_nodes.append(bar_0)
            n_out = int(node.attrs.get("n_outputs", 1))
            sibs = ext_out_siblings.get(node, {})
            fwd_outputs: tuple[Node | None, ...] = (
                node,
                *(sibs.get(j) for j in range(1, n_out)),
            )
            out_cotangents: tuple[Node | None, ...] = (
                bar_0,
                *(sec_bars.get(j) for j in range(1, n_out)),
            )
            active_ext = tuple(operand in relevant for operand in node.inputs)
            sym_ext = str(node.attrs["symbol"])
            vjp_rule = get_external_call_vjp(sym_ext)
            if vjp_rule is not None:
                opaque_ext = bytes.fromhex(node.attrs["opaque_hex"])
                raw_contribs = vjp_rule(
                    node.inputs, fwd_outputs, out_cotangents, opaque_ext
                )
                if len(raw_contribs) != len(node.inputs):
                    raise ValueError(
                        f"external_call VJP rule for {sym_ext!r} returned "
                        f"{len(raw_contribs)} contributions, expected {len(node.inputs)}"
                    )
                ext_contribs = [
                    c if is_act else None
                    for c, is_act in zip(raw_contribs, active_ext, strict=True)
                ]
            else:
                if any(c is not None for c in out_cotangents[1:]):
                    raise ValueError(
                        f"external_call {sym_ext!r} received a cotangent on a secondary "
                        "output without a registered VJP rule; register one via "
                        "register_external_call_vjp()"
                    )
                if bar_0 is None:
                    continue
                ext_contribs = _vjp_graph(
                    node,
                    bar_0,
                    active_ext,
                    max_elements=max_elements,
                    primal_sparse_pairs=primal_sparse_pairs,
                )
            for operand, contribution in zip(node.inputs, ext_contribs, strict=True):
                if contribution is None:
                    continue
                generated_nodes.append(contribution)
                bar_terms.setdefault(operand, []).append(contribution)
            continue
        terms = bar_terms.get(node)
        if not terms:
            continue
        bar = _combine(terms, unwrapped=unwrapped_adds)
        assert bar is not None
        if len(terms) > 1:
            generated_nodes.append(bar)
        special_match = special_matches.get(node)
        if special_match is not None:
            special_active = tuple(inp in relevant for inp in special_match.inputs)
            special_contribs = emit_special_vjp(special_match, bar, special_active)
            if any(c is not None for c in special_contribs):
                applied_special.append(
                    {"code": special_match.rule_code, "kind": special_match.kind}
                )
            for operand, contribution in zip(
                special_match.inputs, special_contribs, strict=True
            ):
                if contribution is None:
                    continue
                generated_nodes.append(contribution)
                bar_terms.setdefault(operand, []).append(contribution)
            continue
        active = tuple(operand in relevant for operand in node.inputs)
        if external_where and node.op == "where":
            condition = node.inputs[0]
            zero = broadcast(
                constant(0, TensorSpec(dtype=bar.spec.dtype, role="constant")),
                bar.spec.indices,
                (),
            )
            contributions = [
                None,
                where(condition, bar, zero) if active[1] else None,
                where(condition, zero, bar) if active[2] else None,
            ]
        else:
            contributions = _vjp_graph(
                node,
                bar,
                active,
                max_elements=max_elements,
                primal_sparse_pairs=primal_sparse_pairs,
            )
        for operand, contribution in zip(node.inputs, contributions, strict=True):
            if contribution is None:
                continue
            generated_nodes.append(contribution)
            bar_terms.setdefault(operand, []).append(contribution)
    validation = (
        _external_mask_validation(
            [*_external_mask_zero_forward(program), *cotangent_nodes]
        )
        if external_where
        else None
    )
    derivative_outputs = {}
    output_map = {}
    for name, node in selected_inputs.items():
        all_terms = [
            term for operand in groups[name] for term in bar_terms.get(operand, ())
        ]
        bar = _combine(all_terms, unwrapped=unwrapped_adds)
        if bar is None:
            bar = _zero_like(node)
            generated_nodes.append(bar)
        elif len(all_terms) > 1:
            generated_nodes.append(bar)
        if name in layouts:
            inverse = _inverse_weights_constant(node, layouts[name])
            bar = multiply(bar, inverse)
            generated_nodes.extend([inverse, bar])
        elif node.spec.symmetries:
            bar = _dense_symmetry_adjoint(bar, node.spec)
            generated_nodes.append(bar)
        if external_where:
            assert validation is not None
            scale = (
                validation
                if validation.spec.dtype == bar.spec.dtype
                else cast(validation, bar.spec.dtype)
            )
            bar = multiply(bar, broadcast(scale, bar.spec.indices, ()))
            generated_nodes.append(bar)
        derivative_name = f"{COTANGENT_PREFIX}{name}"
        derivative_outputs[derivative_name] = bar
        output_map[derivative_name] = name
    if unwrapped_adds:
        # Prune single-operand scaled adds that `_combine` folded directly into
        # multi-operand sums unless another kept node or output still uses them.
        referenced = set(derivative_outputs.values())
        for gnode in generated_nodes:
            if gnode not in unwrapped_adds:
                referenced.update(gnode.inputs)
        generated_nodes = [
            gnode
            for gnode in generated_nodes
            if gnode not in unwrapped_adds or gnode in referenced
        ]
    if fwd_region_replacements:
        # Unify augmented forward region_call nodes (with promoted compact O(N)
        # stats) recursively so an augmented hop whose inputs reference an
        # earlier augmented hop shares the exact same single forward region call.
        memo_fwd: dict[Node, Node] = {}

        def _remap_fwd(nd: Node) -> Node:
            if nd in memo_fwd:
                return memo_fwd[nd]
            target = fwd_region_replacements.get(nd, nd)
            if target is not nd:
                out = _remap_fwd(target)
                memo_fwd[nd] = out
                return out
            new_inps = tuple(_remap_fwd(ch) for ch in nd.inputs)
            out = (
                nd
                if new_inps == nd.inputs
                else Node(nd.op, new_inps, nd.spec, nd.attributes)
            )
            memo_fwd[nd] = out
            return out

        derivative_outputs = {k: _remap_fwd(v) for k, v in derivative_outputs.items()}
        remapped_prog = Program(derivative_outputs)
        generated_nodes = list(remapped_prog.live_nodes)
    definitions = tuple(dict.fromkeys([*program.nodes, *generated_nodes]))
    generated_program = Program(
        derivative_outputs,
        definitions,
        provenance={
            "schema": GENERATION_SCHEMA,
            "schema_version": GENERATION_VERSION,
            "mode": "vjp",
            "primal_logical_hash": primal_hash,
            "cotangent_outputs": sorted(selected_outputs),
            "input_names": sorted(selected_inputs),
            "packed_inputs": program.provenance.get("packed_inputs", {}),
            "generation": "demand-driven",
            **({"special_derivatives": applied_special} if applied_special else {}),
            **derivative_precision_provenance(program),
            **(
                {
                    (
                        "comparison_where_vjp"
                        if allow_comparison_where
                        else "external_mask_where_vjp"
                    ): {
                        "version": 1,
                        "domain": (
                            "primal-comparison-generic-finite-fp64"
                            if allow_comparison_where
                            else "fixed-external-mask-generic-finite-fp64"
                        ),
                        "native_qualification": "materializing-cpu-only",
                        "validation": "all-live-primal-and-forward-domains-and-cotangent-feeds",
                    }
                }
                if external_where
                else {}
            ),
        },
    )
    if external_where and not allow_higher_order_where:
        generated_program = _rebuild(
            generated_program,
            {
                node: input_tensor(
                    node.attrs["name"], replace(node.spec, differentiable=False)
                )
                for node in generated_program.nodes
                if node.op == "input" and node.spec.differentiable
            },
        )
    if math_policy is not None:
        from ..tensor.math_ir import (
            MATH_IR_SCHEMA,
            DomainAssumption,
            MathDomain,
            math_optimization_cache_identity,
            optimize_tensor_math,
        )

        eff_domain = MathDomain() if math_domain is None else math_domain
        # Generated AD cotangent/tangent inputs are finite-checked by TensorIR
        # execution; include finite=True assumptions unless the caller
        # explicitly supplied an assumption for that name.
        ad_gen_names_vjp = (
            *(f"{COTANGENT_PREFIX}{name}" for name in sorted(selected_outputs)),
            *(
                f"{TANGENT_PREFIX}{name}"
                for name in program.provenance.get("tangent_inputs", ())
            ),
            *(
                f"{COTANGENT_PREFIX}{name}"
                for name in program.provenance.get("cotangent_outputs", ())
            ),
        )
        ad_extra_vjp = tuple(
            DomainAssumption(aname, finite=True)
            for aname in dict.fromkeys(ad_gen_names_vjp)
            if eff_domain.assumption_for(aname) is None
        )
        post_domain_vjp = (
            MathDomain(
                (*eff_domain.assumptions, *ad_extra_vjp),
                positive_sums=eff_domain.positive_sums,
                nonzero_sums=eff_domain.nonzero_sums,
            )
            if ad_extra_vjp
            else eff_domain
        )
        post_math_report = None
        if math_policy.enabled and math_policy.post_ad:
            generated_program, post_math_report = optimize_tensor_math(
                generated_program,
                domain=post_domain_vjp,
                policy=math_policy,
                stage="post_ad",
            )
        prov = generated_program.provenance
        stages_vjp: dict[str, typing.Any] = {}
        if pre_math_report is not None:
            stages_vjp["pre_ad"] = pre_math_report.to_payload()
        if post_math_report is not None:
            stages_vjp["post_ad"] = post_math_report.to_payload()
        prov["math_optimization"] = {
            "schema": MATH_IR_SCHEMA,
            "cache_identity": math_optimization_cache_identity(math_policy, eff_domain),
            "policy": math_policy.to_payload(),
            "domain": eff_domain.to_payload(),
            "stages": stages_vjp,
        }
        generated_program = Program(
            generated_program.outputs,
            definitions=generated_program.definitions,
            provenance=prov,
        )
    return VJPProgram(
        generated_program,
        primal_hash,
        tuple(sorted(selected_outputs)),
        tuple(sorted(selected_inputs)),
        {f"{COTANGENT_PREFIX}{name}": name for name in sorted(selected_outputs)},
        {f"{COTANGENT_PREFIX}{name}": name for name in sorted(selected_inputs)},
    )


def hessian_program(
    primal: Program,
    output_name: str,
    diff_vars: typing.Sequence[str],
    *,
    include_primal: bool = True,
    include_gradient: bool = True,
    output_pairs: typing.Sequence[tuple[str, str]] | None = None,
    gradient_prefix: str = "v_",
    hessian_prefix: str = "v2_",
    prune_zeros: bool = True,
    canonicalize_powers: bool = True,
) -> Program:
    """Derive a fused scalar ``(primal, gradient, symmetric Hessian)`` Program.

    Automates 1st- and 2nd-order reverse-over-reverse AD for scalar objectives
    (such as DFT XC/MGGA energy densities or scalar potentials) without needing
    private IR rebuild helpers. Computes only the upper-triangular Hessian
    entries ``(i <= j)`` and optionally runs ``prune_ad_zero_branches`` and
    ``canonicalize_rational_powers`` so primal, gradient, and Hessian share a
    single deduplicated DAG.
    """
    if not isinstance(primal, Program):
        raise TypeError("hessian_program requires a TensorIR Program")
    if output_name not in primal.outputs:
        raise ValueError(f"output {output_name!r} not found in Program outputs")
    out_node = primal.outputs[output_name]
    if out_node.spec.shape != ():
        raise ValueError("hessian_program requires a scalar output")
    if out_node.spec.dtype not in ("float32", "float64"):
        raise ValueError(
            f"hessian_program requires float32 or float64 output, got {out_node.spec.dtype}"
        )
    var_tuple = tuple(diff_vars)
    if not var_tuple or len(set(var_tuple)) != len(var_tuple):
        raise ValueError("diff_vars must be a non-empty sequence of unique input names")
    input_nodes = {nd.attrs["name"]: nd for nd in primal.live_nodes if nd.op == "input"}
    for var in var_tuple:
        if var not in input_nodes:
            raise ValueError(f"differentiable input {var!r} not found in Program")
        if input_nodes[var].spec.shape != ():
            raise ValueError(
                f"hessian_program requires scalar inputs; {var!r} has shape {input_nodes[var].spec.shape}"
            )
        if input_nodes[var].spec.dtype not in ("float32", "float64"):
            raise ValueError(
                f"hessian_program requires float32 or float64 inputs; {var!r} has dtype {input_nodes[var].spec.dtype}"
            )

    dtype = out_node.spec.dtype
    one = constant(Fraction(1), TensorSpec((), dtype=dtype, role="constant"))

    # 1st-order reverse-mode AD seeded at bar_<output_name> = 1.
    vjp1 = transpose_program(primal, (output_name,), inputs=var_tuple)
    seed1 = f"{COTANGENT_PREFIX}{output_name}"
    repl1: dict[Node, Node] = {}
    for nd in vjp1.program.live_nodes:
        if nd.op == "input":
            nm = nd.attrs["name"]
            if nm == seed1:
                repl1[nd] = one
            elif nm in var_tuple:
                repl1[nd] = input_tensor(
                    nm, replace(input_nodes[nm].spec, differentiable=True)
                )
    v1_prog = _rebuild(vjp1.program, repl1)
    if prune_zeros:
        from ._ad_cleanup import prune_ad_zero_branches

        v1_prog = prune_ad_zero_branches(v1_prog)

    # 2nd-order reverse-mode AD over the upper triangle (i <= j).
    # If a 1st derivative is constant (or independent of some vj in sub_vars),
    # emit an exact scalar zero for the missing entries instead of failing in
    # transpose_program with "unknown input".
    v1_live_inputs = {nd.attrs["name"] for nd in v1_prog.live_nodes if nd.op == "input"}
    hess_pairs: dict[tuple[str, str], Node] = {}
    for i, vi in enumerate(var_tuple):
        sub_vars = var_tuple[i:]
        bar_vi = f"{COTANGENT_PREFIX}{vi}"
        live_sub_vars = tuple(vj for vj in sub_vars if vj in v1_live_inputs)
        if live_sub_vars:
            vjp2 = transpose_program(v1_prog, (bar_vi,), inputs=live_sub_vars)
            seed2 = f"{COTANGENT_PREFIX}{bar_vi}"
            bar_vi_dtype = v1_prog.outputs[bar_vi].spec.dtype
            one_vi = constant(
                Fraction(1), TensorSpec((), dtype=bar_vi_dtype, role="constant")
            )
            repl2 = {
                nd: one_vi
                for nd in vjp2.program.live_nodes
                if nd.op == "input" and nd.attrs["name"] == seed2
            }
            v2_i = _rebuild(vjp2.program, repl2)
            for vj in live_sub_vars:
                hess_pairs[(vi, vj)] = v2_i.outputs[f"{COTANGENT_PREFIX}{vj}"]
        for vj in sub_vars:
            if (vi, vj) not in hess_pairs:
                hess_pairs[(vi, vj)] = constant(
                    Fraction(0),
                    TensorSpec((), dtype=input_nodes[vj].spec.dtype, role="constant"),
                )

    if output_pairs is None:
        ordered_pairs = tuple(
            (var_tuple[i], var_tuple[j])
            for i in range(len(var_tuple))
            for j in range(i, len(var_tuple))
        )
    else:
        ordered_pairs = tuple(output_pairs)

    out_map: dict[str, Node] = {}

    def _register_output(out_key: str, nd_val: Node) -> None:
        if out_key in out_map:
            raise ValueError(
                f"hessian_program output name collision on {out_key!r}; "
                "adjust gradient_prefix or hessian_prefix"
            )
        out_map[out_key] = nd_val

    if include_primal:
        _register_output(output_name, out_node)
    if include_gradient:
        for var in var_tuple:
            _register_output(
                f"{gradient_prefix}{var}",
                v1_prog.outputs[f"{COTANGENT_PREFIX}{var}"],
            )
    for vi, vj in ordered_pairs:
        if (vi, vj) in hess_pairs:
            node_ij = hess_pairs[(vi, vj)]
        elif (vj, vi) in hess_pairs:
            node_ij = hess_pairs[(vj, vi)]
        else:
            raise ValueError(f"output_pairs entry {(vi, vj)!r} not in diff_vars")
        _register_output(f"{hessian_prefix}{vi}_{vj}", node_ij)

    fused = Program(out_map, provenance=primal.provenance)
    from ._ad_cleanup import (
        _apply_post_ad_optimizer,
        _rewrite_rational_powers,
        prune_ad_zero_branches,
    )

    if prune_zeros:
        fused = prune_ad_zero_branches(fused)
    if canonicalize_powers:
        fused = _rewrite_rational_powers(fused)
    return _apply_post_ad_optimizer(fused)
