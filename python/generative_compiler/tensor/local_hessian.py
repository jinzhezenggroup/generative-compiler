"""Displacement-block Hessian loss and parameter VJP lowering in TensorIR.

For a provably separable sum over pair displacements

.. math::

    d_e = B_e R = R_{\\mathrm{pos}[e]} - R_{\\mathrm{neg}[e]},
    \\qquad
    E(R, \\theta) = \\sum_e \\phi_\\theta(d_e),

the coordinate Hessian :math:`H_R = \\nabla_R^2 E` can be dense even though the
displacement Hessian is strictly block diagonal with :math:`3 \\times 3` blocks
:math:`A_e = \\nabla_{d_e}^2 \\phi_\\theta(d_e)`:

.. math::

    H_R = \\sum_e B_e^\\top A_e B_e.

Seeding each of the three Cartesian basis vectors :math:`e_0, e_1, e_2`
uniformly across all edges in a forward-over-reverse JVP of
:math:`\\nabla_{d_e} E` returns column :math:`k` of every :math:`3 \\times 3`
local block :math:`A_e` simultaneously in :math:`O(E)` work instead of
:math:`3N` coordinate HVP probes.

For a complete unordered pair graph (one edge per unordered pair
:math:`\\{i, j\\}`, in arbitrary edge order and orientation, with no self-edges
or duplicates):

- each diagonal block column is the sum of incident local blocks
  :math:`H[a, :, a, k] = \\sum_{e:\\,\\mathrm{pos}[e]=a} a_e^{(k)} + \\sum_{e:\\,\\mathrm{neg}[e]=a} a_e^{(k)}`
  accumulated **before** squaring residuals;
- both ordered off-diagonal blocks for edge :math:`e` equal :math:`-a_e^{(k)}`
  and are matched separately against ``target[pos[e], :, neg[e], k]`` and
  ``target[neg[e], :, pos[e], k]`` so nonsymmetric targets are preserved
  exactly.

Differentiating the resulting scalar loss once with respect to trainable
parameters yields exact Energy + Force + Hessian parameter gradients without
materializing a dense :math:`(N, 3, N, 3)` predicted Hessian.

Ineligible graphs (hidden direct coordinate paths, cross-edge mixing,
post-reduction nonlinearities, opaque ops, unsupported layouts, incomplete pair
graphs, or callers requesting ``strict_reduction_order=True``) fall back
cleanly to block-batched coordinate-space directional second-order AD.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from math import prod
from time import perf_counter
from types import MappingProxyType

from . import ad_program
from . import ir as tensor_ir
from .ad_program import linearize, transpose_program
from .ir import COMPARISONS, LOGICAL_OPS, PRIMITIVES, Node
from .materialization import materialization_footprint
from .optimize import optimize
from .program import Program
from .types import Index, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# Pure elementwise floating-point unary primitives that preserve edge-axis
# locality.  Non-linear primitives in this set are rejected once the edge axis
# has been reduced into an additive aggregate.
_EDGE_LOCAL_UNARY_NONLINEAR_OPS = frozenset(
    (
        "exp",
        "expm1",
        "log",
        "log1p",
        "sqrt",
        "power",
        "sin",
        "cos",
        "tanh",
        "floor",
        "round",
    )
)
_REAL_FLOAT_DTYPES = frozenset(("float32", "float64"))
_CARTESIAN_DIM = 3


@dataclass(frozen=True)
class DisplacementGatherSpec:
    """One endpoint gather of an affine pair-displacement map.

    Attributes
    ----------
    kind
        ``"runtime"`` for ``runtime_indexed_select`` or ``"static"`` for
        ``indexed_gather``.
    index_node
        Rank-1 ``int64`` TensorIR index node when ``kind == "runtime"`` (either
        a direct input or a pure int64 view such as a slice of a 2D
        ``edge_index`` input).
    input_name
        Direct input name when ``index_node`` is an ``"input"`` node, else
        ``None``.
    positions
        Static target positions tuple when ``kind == "static"``.
    """

    kind: str
    index_node: Node | None = None
    input_name: str | None = None
    positions: tuple[int, ...] = ()


@dataclass(frozen=True)
class DisplacementBlockAnalysis:
    """Result of frontend-independent displacement separability analysis.

    When ``eligible`` is ``True``, every path from ``coord_node`` to
    ``energy_output`` passes through the single affine displacement cut
    ``displacement_node = R[pos] - R[neg]``, and every downstream operation up
    to ``energy_output`` preserves edge independence up to additive
    aggregation.
    """

    eligible: bool
    reason: str
    energy_output: str
    coord_input: str | None = None
    coord_node: Node | None = None
    pos_gather: DisplacementGatherSpec | None = None
    neg_gather: DisplacementGatherSpec | None = None
    src_input: str | None = None
    dst_input: str | None = None
    atom_index: Index | None = None
    edge_index: Index | None = None
    cartesian_index: Index | None = None
    displacement_node: Node | None = None
    delta_input_name: str | None = None
    body_program: Program | None = None
    parameter_inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class LocalHessianMemoryAccounting:
    """Logical memory footprint comparison for a Hessian training plan.

    ``predicted_dense_hessian_bytes`` is always ``0`` because neither the
    displacement-block path nor the coordinate-block fallback materializes a
    dense ``(N, 3, N, 3)`` predicted Hessian tensor.
    """

    predicted_dense_hessian_bytes: int
    equivalent_dense_hessian_bytes: int
    local_block_bytes: int
    packed_label_bytes: int
    peak_temporary_bytes: int
    peak_live_bytes: int
    materialized_bytes: int
    input_bytes: int
    output_bytes: int


@dataclass(frozen=True)
class LocalHessianTrainingPlan:
    """Compiled TensorIR training program and execution metadata."""

    selected_path: str
    reason: str
    program: Program
    active_params: tuple[str, ...]
    coord_input: str
    dtype: str
    analysis: DisplacementBlockAnalysis
    memory: LocalHessianMemoryAccounting
    block_size: int
    input_map: Mapping[str, str]
    build_time_s: float


@dataclass(frozen=True)
class LocalHessianExecutionResult:
    """Loss, parameter gradients, and diagnostic metrics from one training step."""

    loss: float
    grads: dict[str, typing.Any]
    selected_path: str
    reason: str
    memory: LocalHessianMemoryAccounting
    compile_time_s: float
    pack_time_s: float
    exec_time_s: float
    n_calls: int


def _fresh_name(base: str, reserved: set[str]) -> str:
    """Allocate a deterministic identifier not colliding with ``reserved``."""
    candidate = base
    suffix = 0
    while candidate in reserved:
        suffix += 1
        candidate = f"{base}_{suffix}"
    reserved.add(candidate)
    return candidate


def _fresh_ad_input_name(base: str, reserved: set[str]) -> str:
    """Allocate an identifier whose primal, tangent (``d_*``), and cotangent (``bar_*``) names are all free."""
    candidate = base
    suffix = 0
    while (
        candidate in reserved
        or f"d_{candidate}" in reserved
        or f"bar_{candidate}" in reserved
    ):
        suffix += 1
        candidate = f"{base}_{suffix}"
    reserved.update((candidate, f"d_{candidate}", f"bar_{candidate}"))
    return candidate


def _fresh_vjp_output_name(
    base: str, existing_input_names: typing.AbstractSet[str]
) -> str:
    """Choose a VJP output name whose ``bar_<name>`` cotangent input does not collide with any existing input."""
    candidate = base
    suffix = 0
    while f"bar_{candidate}" in existing_input_names:
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


def _safe_axis_pair(first: Index, second: Index) -> tuple[Index, Index]:
    """Ensure two axes in a ``TensorSpec`` carry distinct dummy names."""
    if first.name != second.name:
        return first, second
    return replace(first, name=f"{first.name}_0"), replace(
        second, name=f"{second.name}_1"
    )


def _enable_differentiable_inputs(
    program: Program, diff_names: typing.AbstractSet[str]
) -> Program:
    """Rebuild ``program`` with ``differentiable=True`` on ``diff_names`` only."""
    repl: dict[Node, Node] = {}
    for nd in program.nodes:
        if nd.op == "input":
            is_diff = nd.attrs["name"] in diff_names
            if nd.spec.differentiable != is_diff:
                repl[nd] = tensor_ir.input_tensor(
                    nd.attrs["name"], replace(nd.spec, differentiable=is_diff)
                )
    rebuilt = ad_program._rebuild(program, repl) if repl else program
    return Program(rebuilt.outputs, rebuilt.nodes)


def _prune_ad_zero_branches(program: Program) -> Program:
    """Drop dead AD zero-coefficient branches produced by ``linearize``/``transpose_program``.

    Local copy of the pure-IR zero-branch pruner so ``generative_compiler.tensor``
    remains independent of ``generative_compiler.mlip`` and ``torch_fx``.
    """
    repl: dict[Node, Node] = {}
    is_ad_zero: set[Node] = set()

    def _make_zero(spec: TensorSpec) -> Node:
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
                repl[node] = tensor_ir.add(*kept_in, coefficients=tuple(kept_cf))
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
            repl[node] = Node(op, new_in, spec, node.attributes)

    return Program({name: repl[nd] for name, nd in program.outputs.items()})


def _substitute_inputs(program: Program, values: Mapping[str, Node]) -> Program:
    """Substitute named input nodes in ``program`` with replacement nodes."""
    repl = {
        nd: values[nd.attrs["name"]]
        for nd in program.live_nodes
        if nd.op == "input" and nd.attrs["name"] in values
    }
    return ad_program._rebuild(program, repl) if repl else program


def _is_supported_coord_input(node: Node) -> bool:
    """Return True when ``node`` is a valid 2D ``(N, 3)`` general real coordinate input."""
    return (
        node.op == "input"
        and node.spec.dtype in _REAL_FLOAT_DTYPES
        and node.spec.representation == "general"
        and not node.spec.symmetries
        and len(node.spec.indices) == 2
        and node.spec.shape[1] == _CARTESIAN_DIM
        and node.spec.indices[0].start == 0
        and node.spec.indices[0].selection is None
        and node.spec.indices[1].start == 0
        and node.spec.indices[1].selection is None
    )


def _match_coord_gather(node: Node) -> tuple[Node, DisplacementGatherSpec] | None:
    """Match a rank-2 ``(E, 3)`` gather along axis 0 of a ``(N, 3)`` coordinate input."""
    if (
        len(node.spec.indices) != 2
        or node.spec.shape[1] != _CARTESIAN_DIM
        or node.spec.dtype not in _REAL_FLOAT_DTYPES
        or node.spec.representation != "general"
        or node.spec.symmetries
    ):
        return None

    if node.op == "runtime_indexed_select":
        if node.attrs.get("axes") != (0,) or len(node.inputs) != 2:
            return None
        coord_nd, idx_nd = node.inputs
        if not _is_supported_coord_input(coord_nd):
            return None
        if (
            idx_nd.spec.dtype != "int64"
            or len(idx_nd.spec.indices) != 1
            or idx_nd.spec.representation != "general"
            or idx_nd.spec.symmetries
        ):
            return None
        return coord_nd, DisplacementGatherSpec(
            kind="runtime",
            index_node=idx_nd,
            input_name=idx_nd.attrs["name"] if idx_nd.op == "input" else None,
        )

    if node.op == "indexed_gather":
        if node.attrs.get("axis") != 0 or len(node.inputs) != 1:
            return None
        coord_nd = node.inputs[0]
        if not _is_supported_coord_input(coord_nd):
            return None
        positions = tuple(int(p) for p in node.attrs["positions"])
        return coord_nd, DisplacementGatherSpec(
            kind="static",
            positions=positions,
        )

    return None


def _unwrap_signed_branch(node: Node, coeff: Fraction) -> tuple[Node, Fraction]:
    """Peel unary negation ``add(x, coefficients=(-1,))`` from an add operand."""
    cur = node
    cur_coeff = coeff
    while (
        cur.op == "add"
        and len(cur.inputs) == 1
        and len(cur.attrs.get("coefficients", ())) == 1
    ):
        step = Fraction(*cur.attrs["coefficients"][0])
        if step not in (Fraction(1), Fraction(-1)):
            break
        cur_coeff *= step
        cur = cur.inputs[0]
    return cur, cur_coeff


def _match_displacement_cut(
    node: Node,
) -> tuple[Node, DisplacementGatherSpec, DisplacementGatherSpec] | None:
    """Match an affine displacement cut ``R[pos] - R[neg]`` (in either operand order)."""
    if node.op != "add" or len(node.inputs) != 2:
        return None
    if (
        len(node.spec.indices) != 2
        or node.spec.shape[1] != _CARTESIAN_DIM
        or node.spec.dtype not in _REAL_FLOAT_DTYPES
        or node.spec.representation != "general"
        or node.spec.symmetries
    ):
        return None

    coeffs = node.attrs["coefficients"]
    n0, c0 = _unwrap_signed_branch(node.inputs[0], Fraction(*coeffs[0]))
    n1, c1 = _unwrap_signed_branch(node.inputs[1], Fraction(*coeffs[1]))
    if {c0, c1} != {Fraction(1), Fraction(-1)}:
        return None

    pos_nd, neg_nd = (n0, n1) if c0 == Fraction(1) else (n1, n0)
    if pos_nd is neg_nd:
        return None

    pos_match = _match_coord_gather(pos_nd)
    neg_match = _match_coord_gather(neg_nd)
    if pos_match is None or neg_match is None:
        return None

    coord_pos, pos_spec = pos_match
    coord_neg, neg_spec = neg_match
    if coord_pos is not coord_neg:
        return None
    if pos_spec == neg_spec:
        return None
    if pos_nd.spec.indices[0].domain != neg_nd.spec.indices[0].domain:
        return None
    if pos_nd.spec.indices[1].domain != neg_nd.spec.indices[1].domain:
        return None

    return coord_pos, pos_spec, neg_spec


def _reshape_preserves_edge_axis(
    src_node: Node, dst_node: Node, src_edge_axis: int
) -> int | None:
    """Return the unique post-reshape edge axis if reshape neither splits nor merges it."""
    in_shape = src_node.spec.shape
    out_shape = dst_node.spec.shape
    in_edge_idx = src_node.spec.indices[src_edge_axis]
    pre = prod(in_shape[:src_edge_axis])
    e_dim = in_shape[src_edge_axis]
    post = prod(in_shape[src_edge_axis + 1 :])

    matches: list[int] = []
    for out_ax, dim in enumerate(out_shape):
        if (
            dim == e_dim
            and prod(out_shape[:out_ax]) == pre
            and prod(out_shape[out_ax + 1 :]) == post
        ):
            matches.append(out_ax)

    if len(matches) == 1:
        # In C-order row-major layout, matching (pre, e_dim, post) guarantees
        # a flat-index bijection with e' == e, even when a frontend re-wraps
        # extents under a fresh IndexSpace during view/squeeze/unsqueeze.
        return matches[0]

    # When e_dim == 1 (e.g. N = 2 atoms, E = 1 pair), squeeze/unsqueeze can
    # create multiple extent-1 positions with identical pre/post products; prefer
    # an exact domain match when unique.
    domain_matches = [
        ax for ax in matches if dst_node.spec.indices[ax].domain == in_edge_idx.domain
    ]
    if len(domain_matches) == 1:
        return domain_matches[0]
    if len(matches) > 1 and e_dim == 1:
        return matches[0]
    return None


def _propagate_edge_state(
    nd: Node,
    child_states: Sequence[tuple[str, int | None]],
) -> tuple[tuple[str, int | None] | None, str]:
    """Transfer function for the 3-state separability lattice on ``body_program``.

    States are:
    - ``("invariant", None)``: independent of displacement cut ``delta``.
    - ``("edge_local", axis)``: entry at ``[..., e, ...]`` along ``axis``
      depends only on ``delta[e, :]`` and invariant values.
    - ``("additive", None)``: entry is an affine combination
      ``c(inv) + sum_e L_e(inv, f_e(delta[e, :], inv))`` so its second
      derivative has zero cross-edge blocks ``d^2 / (d delta[e] d delta[e'])``.

    Any operation not proven sound under these invariants is rejected.
    """
    op = nd.op
    if op not in PRIMITIVES:
        return None, f"opaque_or_unsupported_op:{op}"

    # All-invariant subgraphs never depend on displacements.
    if all(st == "invariant" for st, _ in child_states):
        return ("invariant", None), ""

    # Reject complex dtypes, symmetries, or non-general representations along
    # the coordinate-dependent path.
    if (
        nd.spec.representation != "general"
        or nd.spec.symmetries
        or nd.spec.dtype in ("complex64", "complex128")
    ):
        return None, f"unsupported_layout_or_dtype_on_{op}:{nd.spec.dtype}"

    if op in _EDGE_LOCAL_UNARY_NONLINEAR_OPS:
        st, ax = child_states[0]
        if st == "edge_local":
            return ("edge_local", ax), ""
        if op == "power" and nd.attrs.get("exponent") == (1, 1):
            return ("additive", None), ""
        return None, f"nonlinear_op_after_edge_reduction:{op}"

    if op == "cubic_spline_1d":
        x_st, x_ax = child_states[0]
        coeff_st, _ = child_states[1]
        if coeff_st != "invariant":
            return None, "cubic_spline_1d_varying_coeffs"
        if x_st == "edge_local":
            return ("edge_local", x_ax), ""
        return None, "nonlinear_op_after_edge_reduction:cubic_spline_1d"

    if op in ("cast", "stop_gradient"):
        st, ax = child_states[0]
        if op == "cast" and nd.spec.dtype not in _REAL_FLOAT_DTYPES:
            return None, f"unsupported_cast_dtype_on_varying_path:{nd.spec.dtype}"
        return (st, ax), ""

    if op == "add":
        edge_axes = {ax for st, ax in child_states if st == "edge_local"}
        has_additive = any(st == "additive" for st, _ in child_states)
        if edge_axes:
            if has_additive:
                return None, "cross_edge_additive_broadcast_mix"
            if len(edge_axes) != 1:
                return None, "mismatched_edge_axes_in_add"
            return ("edge_local", next(iter(edge_axes))), ""
        return ("additive", None), ""

    if op == "multiply":
        edge_children = [(st, ax) for st, ax in child_states if st == "edge_local"]
        additive_children = [st for st, _ in child_states if st == "additive"]
        if edge_children:
            if additive_children:
                return None, "cross_edge_multiplicative_coupling"
            edge_axes = {ax for _, ax in edge_children}
            if len(edge_axes) != 1:
                return None, "mismatched_edge_axes_in_multiply"
            return ("edge_local", next(iter(edge_axes))), ""
        if len(additive_children) == 1:
            return ("additive", None), ""
        return None, "nonlinear_product_of_edge_aggregates"

    if op == "divide":
        num_st, num_ax = child_states[0]
        den_st, den_ax = child_states[1]
        if den_st == "additive":
            return None, "nonlinear_division_by_edge_aggregate"
        if num_st == "additive":
            if den_st == "invariant":
                return ("additive", None), ""
            return None, "cross_edge_division_coupling"
        # Neither is additive; at least one is edge_local.
        edge_axes = {
            ax for st, ax in ((num_st, num_ax), (den_st, den_ax)) if st == "edge_local"
        }
        if len(edge_axes) != 1:
            return None, "mismatched_edge_axes_in_divide"
        return ("edge_local", next(iter(edge_axes))), ""

    if op in ("atan2", *COMPARISONS, *LOGICAL_OPS):
        if any(st == "additive" for st, _ in child_states):
            return None, f"cross_edge_coupling_in_{op}"
        edge_axes = {ax for st, ax in child_states if st == "edge_local"}
        if len(edge_axes) != 1:
            return None, f"mismatched_edge_axes_in_{op}"
        return ("edge_local", next(iter(edge_axes))), ""

    if op == "where":
        cond_st, cond_ax = child_states[0]
        x_st, x_ax = child_states[1]
        y_st, y_ax = child_states[2]
        if cond_st == "additive":
            return None, "cross_edge_condition_in_where"
        if cond_st == "edge_local" or x_st == "edge_local" or y_st == "edge_local":
            if x_st == "additive" or y_st == "additive":
                return None, "cross_edge_mix_in_where"
            edge_axes = {
                ax
                for st, ax in ((cond_st, cond_ax), (x_st, x_ax), (y_st, y_ax))
                if st == "edge_local"
            }
            if len(edge_axes) != 1:
                return None, "mismatched_edge_axes_in_where"
            return ("edge_local", next(iter(edge_axes))), ""
        return ("additive", None), ""

    if op == "reduce":
        st, ax = child_states[0]
        red_axes = set(nd.attrs["axes"])
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        if ax in red_axes:
            return ("additive", None), ""
        new_ax = ax - sum(1 for r in red_axes if r < ax)
        return ("edge_local", new_ax), ""

    if op == "broadcast":
        st, ax = child_states[0]
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        axis_map = nd.attrs["axes"]
        return ("edge_local", int(axis_map[ax])), ""

    if op == "transpose":
        st, ax = child_states[0]
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        perm = nd.attrs["axes"]
        return ("edge_local", int(perm.index(ax))), ""

    if op == "reshape":
        st, ax = child_states[0]
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        new_ax = _reshape_preserves_edge_axis(nd.inputs[0], nd, ax)
        if new_ax is None:
            return None, "reshape_splits_or_merges_edge_axis"
        return ("edge_local", new_ax), ""

    if op == "slice":
        st, ax = child_states[0]
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        ranges = nd.attrs["ranges"]
        edge_extent = nd.inputs[0].spec.shape[ax]
        if tuple(ranges[ax]) != (0, edge_extent):
            return None, "slice_truncates_edge_axis"
        return ("edge_local", ax), ""

    if op == "concat":
        concat_ax = int(nd.attrs["axis"])
        edge_axes = {ax for st, ax in child_states if st == "edge_local"}
        has_additive = any(st == "additive" for st, _ in child_states)
        if edge_axes:
            if has_additive:
                return None, "cross_edge_mix_in_concat"
            if len(edge_axes) != 1:
                return None, "mismatched_edge_axes_in_concat"
            ax = next(iter(edge_axes))
            if concat_ax == ax:
                return None, "concat_along_edge_axis"
            return ("edge_local", ax), ""
        return ("additive", None), ""

    if op == "einsum":
        labels = nd.attrs["labels"]
        out_labels = nd.attrs["output"]
        additive_count = sum(1 for st, _ in child_states if st == "additive")
        edge_entries = [
            (op_lbls, ax)
            for op_lbls, (st, ax) in zip(labels, child_states, strict=True)
            if st == "edge_local"
        ]
        if additive_count > 0:
            if additive_count > 1 or edge_entries:
                return None, "cross_edge_contraction_with_additive_aggregate"
            return ("additive", None), ""

        # At least one operand is edge_local, none are additive.
        edge_label_ids: set[int] = set()
        for op_lbls, ax in edge_entries:
            assert ax is not None
            e_lbl = op_lbls[ax]
            if op_lbls.count(e_lbl) != 1:
                return None, "einsum_repeated_edge_label"
            edge_label_ids.add(e_lbl)
        if len(edge_label_ids) != 1:
            return None, "cross_edge_einsum_distinct_edge_labels"

        e_lbl = next(iter(edge_label_ids))
        if e_lbl in out_labels:
            if out_labels.count(e_lbl) != 1:
                return None, "einsum_repeated_output_edge_label"
            return ("edge_local", int(out_labels.index(e_lbl))), ""
        return ("additive", None), ""

    if op in ("gather", "indexed_gather"):
        st, ax = child_states[0]
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        if int(nd.attrs["axis"]) == ax:
            return None, f"{op}_reindexes_edge_axis"
        return ("edge_local", ax), ""

    if op == "scatter_add":
        st, ax = child_states[0]
        if st == "additive":
            return ("additive", None), ""
        assert ax is not None
        if int(nd.attrs["axis"]) == ax:
            # Summing edge-local values into atom/group slots produces an
            # additive aggregate; any subsequent nonlinearity is rejected.
            return ("additive", None), ""
        return ("edge_local", ax), ""

    if op == "runtime_indexed_scatter_add":
        val_st, val_ax = child_states[0]
        if any(st != "invariant" for st, _ in child_states[1:]):
            return None, "varying_index_in_runtime_indexed_scatter_add"
        if val_st == "additive":
            return ("additive", None), ""
        if val_st == "edge_local" and val_ax == 0:
            return ("additive", None), ""
        return None, "runtime_indexed_scatter_add_non_leading_edge_axis"

    if op in ("segment_sum", "runtime_segment_sum"):
        val_st, val_ax = child_states[0]
        if any(st != "invariant" for st, _ in child_states[1:]):
            return None, f"varying_offsets_in_{op}"
        if val_st == "additive":
            return ("additive", None), ""
        assert val_ax is not None
        if int(nd.attrs["axis"]) == val_ax:
            return ("additive", None), ""
        return ("edge_local", val_ax), ""

    return None, f"unsupported_op_on_displacement_path:{op}"


def analyze_local_displacement_structure(
    program: Program,
    *,
    energy_output: str = "energy",
    coord_input: str | None = None,
    strict_reduction_order: bool = False,
) -> DisplacementBlockAnalysis:
    """Prove whether ``program`` is a separable sum over affine pair displacements.

    This analysis is purely TensorIR-level and frontend-independent: it does
    not assume fixed input or parameter names, deriving the coordinate input,
    endpoint gathers, edge axis, displacement cut, and differentiable
    parameters directly from TensorIR axis semantics and DAG dataflow.

    Parameters
    ----------
    program
        Scalar-energy TensorIR ``Program`` to inspect.
    energy_output
        Name of the scalar energy output in ``program.outputs``.
    coord_input
        Optional coordinate input name constraint. When ``None``, the
        coordinate input is discovered from the unique affine displacement cut.
    strict_reduction_order
        When ``True``, decline displacement-block lowering so callers preserve
        the exact floating-point reduction order of the coordinate baseline.
    """
    if not isinstance(program, Program):
        raise TypeError("analyze_local_displacement_structure requires a Program")

    if strict_reduction_order:
        return DisplacementBlockAnalysis(
            eligible=False,
            reason="strict_reduction_order_required",
            energy_output=energy_output,
            coord_input=coord_input,
        )

    if energy_output not in program.outputs:
        return DisplacementBlockAnalysis(
            eligible=False,
            reason=f"missing_energy_output:{energy_output}",
            energy_output=energy_output,
            coord_input=coord_input,
        )

    energy_node = program.outputs[energy_output]
    if energy_node.spec.indices:
        return DisplacementBlockAnalysis(
            eligible=False,
            reason="energy_output_must_be_scalar",
            energy_output=energy_output,
            coord_input=coord_input,
        )
    if (
        energy_node.spec.dtype not in _REAL_FLOAT_DTYPES
        or energy_node.spec.representation != "general"
        or energy_node.spec.symmetries
    ):
        return DisplacementBlockAnalysis(
            eligible=False,
            reason=f"unsupported_energy_spec:{energy_node.spec.dtype}",
            energy_output=energy_output,
            coord_input=coord_input,
        )

    # Reject opaque / non-primitive ops BEFORE calling ad_program._rebuild,
    # which invokes tensor_ir._infer and would otherwise raise on unknown ops.
    energy_only = Program({energy_output: energy_node})
    for nd in energy_only.live_nodes:
        if nd.op not in ("input", "constant") and nd.op not in PRIMITIVES:
            return DisplacementBlockAnalysis(
                eligible=False,
                reason=f"opaque_or_unsupported_op:{nd.op}",
                energy_output=energy_output,
                coord_input=coord_input,
            )

    # Scan live nodes reachable from energy_output for affine displacement cuts.
    cuts: list[tuple[Node, Node, DisplacementGatherSpec, DisplacementGatherSpec]] = []
    for nd in energy_only.live_nodes:
        matched = _match_displacement_cut(nd)
        if matched is None:
            continue
        coord_nd, pos_spec, neg_spec = matched
        if coord_input is not None and coord_nd.attrs["name"] != coord_input:
            continue
        cuts.append((nd, coord_nd, pos_spec, neg_spec))

    if not cuts:
        return DisplacementBlockAnalysis(
            eligible=False,
            reason="no_affine_displacement_cut_found",
            energy_output=energy_output,
            coord_input=coord_input,
        )
    if len(cuts) > 1:
        return DisplacementBlockAnalysis(
            eligible=False,
            reason="multiple_displacement_cuts_found",
            energy_output=energy_output,
            coord_input=coord_input,
        )

    dr_node, coord_nd, pos_spec, neg_spec = cuts[0]
    detected_coord_name = str(coord_nd.attrs["name"])

    # Replace the single displacement cut with a fresh differentiable input
    # whose primal, tangent (d_*), and cotangent (bar_*) names do not collide
    # with any existing input, and verify no hidden coordinate path remains.
    existing_names = {
        str(nd.attrs["name"]) for nd in energy_only.live_nodes if nd.op == "input"
    }
    delta_name = _fresh_ad_input_name("delta", set(existing_names))
    delta_node = tensor_ir.input_tensor(
        delta_name,
        TensorSpec(
            indices=dr_node.spec.indices,
            dtype=dr_node.spec.dtype,
            representation="general",
            role="input",
            differentiable=True,
        ),
    )
    rebuilt_body = ad_program._rebuild(energy_only, {dr_node: delta_node})
    body_program = Program({energy_output: rebuilt_body.outputs[energy_output]})

    live_body = body_program.live_nodes
    if any(
        nd.op == "input" and nd.attrs["name"] == detected_coord_name for nd in live_body
    ):
        return DisplacementBlockAnalysis(
            eligible=False,
            reason=f"hidden_coordinate_path_bypassing_displacement_cut:{detected_coord_name}",
            energy_output=energy_output,
            coord_input=detected_coord_name,
            coord_node=coord_nd,
            pos_gather=pos_spec,
            neg_gather=neg_spec,
            src_input=neg_spec.input_name,
            dst_input=pos_spec.input_name,
            displacement_node=dr_node,
        )

    if delta_node not in live_body:
        return DisplacementBlockAnalysis(
            eligible=False,
            reason="energy_output_independent_of_displacement_cut",
            energy_output=energy_output,
            coord_input=detected_coord_name,
            coord_node=coord_nd,
            displacement_node=dr_node,
        )

    # Abstract-interpret edge-axis independence across every live node in body.
    state: dict[Node, tuple[str, int | None]] = {}
    for nd in live_body:
        if nd.op == "input":
            state[nd] = ("edge_local", 0) if nd is delta_node else ("invariant", None)
            continue
        if nd.op == "constant":
            state[nd] = ("invariant", None)
            continue
        child_states = tuple(state[ch] for ch in nd.inputs)
        next_st, err = _propagate_edge_state(nd, child_states)
        if next_st is None:
            return DisplacementBlockAnalysis(
                eligible=False,
                reason=err,
                energy_output=energy_output,
                coord_input=detected_coord_name,
                coord_node=coord_nd,
                pos_gather=pos_spec,
                neg_gather=neg_spec,
                src_input=neg_spec.input_name,
                dst_input=pos_spec.input_name,
                displacement_node=dr_node,
            )
        state[nd] = next_st

    final_st, _ = state[body_program.outputs[energy_output]]
    if final_st != "additive":
        return DisplacementBlockAnalysis(
            eligible=False,
            reason=f"energy_output_not_additive_aggregate:{final_st}",
            energy_output=energy_output,
            coord_input=detected_coord_name,
            coord_node=coord_nd,
            displacement_node=dr_node,
        )

    param_inputs = tuple(
        sorted(
            {
                str(nd.attrs["name"])
                for nd in live_body
                if nd.op == "input"
                and nd is not delta_node
                and nd.spec.differentiable
                and nd.spec.dtype in _REAL_FLOAT_DTYPES
            }
        )
    )

    return DisplacementBlockAnalysis(
        eligible=True,
        reason="provably_separable_pair_displacements",
        energy_output=energy_output,
        coord_input=detected_coord_name,
        coord_node=coord_nd,
        pos_gather=pos_spec,
        neg_gather=neg_spec,
        src_input=neg_spec.input_name,
        dst_input=pos_spec.input_name,
        atom_index=coord_nd.spec.indices[0],
        edge_index=dr_node.spec.indices[0],
        cartesian_index=coord_nd.spec.indices[1],
        displacement_node=dr_node,
        delta_input_name=delta_name,
        body_program=body_program,
        parameter_inputs=param_inputs,
    )


def _as_strict_int64_array(value: typing.Any, label: str) -> typing.Any:
    """Convert an integer-typed array-like to ``int64`` without truncating floats or bools."""
    import numpy as np  # noqa: TID251

    raw = np.asarray(value)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(
            f"{label} must have an integer dtype (not bool/float/object), got {raw.dtype}"
        )
    if (
        np.issubdtype(raw.dtype, np.unsignedinteger)
        and raw.size > 0
        and int(raw.max()) > int(np.iinfo(np.int64).max)
    ):
        raise ValueError(f"{label} contains unsigned values exceeding int64 range")
    return raw.astype(np.int64, copy=False)


def validate_complete_unordered_pair_graph(
    n_atoms: int,
    src: typing.Any,
    dst: typing.Any,
) -> None:
    """Validate one edge per unordered pair in a complete graph on ``n_atoms`` nodes.

    Accepts arbitrary edge ordering and arbitrary per-edge orientation
    (``(i, j)`` or ``(j, i)``).  Rejects non-integer dtypes, out-of-range
    indices, self-edges, duplicate unordered pairs (including both ``(i, j)``
    and ``(j, i)``), and missing pairs.
    """
    import numpy as np  # noqa: TID251

    if isinstance(n_atoms, bool) or not isinstance(n_atoms, int):
        raise TypeError(f"n_atoms must be an int, got {type(n_atoms).__name__}")
    if n_atoms < 2:
        raise ValueError(
            f"Complete unordered pair graph requires at least 2 atoms, got {n_atoms}"
        )
    src_arr = _as_strict_int64_array(src, "src")
    dst_arr = _as_strict_int64_array(dst, "dst")
    if src_arr.ndim != 1 or dst_arr.ndim != 1 or src_arr.shape != dst_arr.shape:
        raise ValueError(
            f"Expected 1D edge index arrays of matching length, got {src_arr.shape} and {dst_arr.shape}"
        )

    n_edges = int(src_arr.shape[0])
    if n_edges > 0 and (
        int(src_arr.min()) < 0
        or int(src_arr.max()) >= n_atoms
        or int(dst_arr.min()) < 0
        or int(dst_arr.max()) >= n_atoms
    ):
        raise ValueError(f"Edge indices out of valid atom range [0, {n_atoms})")

    if n_edges > 0 and bool(np.any(src_arr == dst_arr)):
        raise ValueError(
            "Self-edges (src == dst) are not supported by complete unordered pair displacement packing"
        )

    u = np.minimum(src_arr, dst_arr)
    v = np.maximum(src_arr, dst_arr)
    keys = u * np.int64(n_atoms) + v
    unique_count = int(np.unique(keys).shape[0])
    if unique_count != n_edges:
        raise ValueError(
            "Duplicate unordered pairs (including reversed (i, j) and (j, i)) are not supported"
        )

    expected = n_atoms * (n_atoms - 1) // 2
    if n_edges != expected:
        raise ValueError(
            f"Incomplete pair graph: got {n_edges} unique unordered pairs, "
            f"expected {expected} for {n_atoms} atoms"
        )


def _check_static_complete_pair_guard(
    analysis: DisplacementBlockAnalysis,
    *,
    allow_dynamic_edge_count: bool = False,
) -> str | None:
    """Return an error reason string if static IR metadata violates complete-graph invariants."""
    assert analysis.atom_index is not None
    assert analysis.edge_index is not None
    assert analysis.pos_gather is not None
    assert analysis.neg_gather is not None

    n_atoms = analysis.atom_index.extent
    n_edges = analysis.edge_index.extent
    if n_atoms < 2:
        return f"invalid_atom_count:{n_atoms}"
    expected_edges = n_atoms * (n_atoms - 1) // 2
    if not allow_dynamic_edge_count and n_edges != expected_edges:
        return (
            f"incomplete_or_non_complete_pair_graph:"
            f"edges={n_edges}_expected={expected_edges}_atoms={n_atoms}"
        )

    if analysis.pos_gather.kind == "static" and analysis.neg_gather.kind == "static":
        pos_p = analysis.pos_gather.positions
        neg_p = analysis.neg_gather.positions
        if len(pos_p) != len(neg_p):
            return "mismatched_static_edge_lengths"
        seen: set[tuple[int, int]] = set()
        for a, b in zip(neg_p, pos_p, strict=True):
            if not (0 <= a < n_atoms and 0 <= b < n_atoms):
                return "static_edge_index_out_of_range"
            if a == b:
                return "static_self_edge"
            key = (a, b) if a < b else (b, a)
            if key in seen:
                return "static_duplicate_unordered_edge"
            seen.add(key)
        if len(seen) != expected_edges:
            return (
                f"static_incomplete_pair_graph:"
                f"edges={len(seen)}_expected={expected_edges}_atoms={n_atoms}"
            )
    return None


def _sqerr(y: Node, ref: Node) -> Node:
    """Squared Euclidean residual ``sum((y - ref)^2)`` as a scalar TensorIR node."""
    diff = tensor_ir.add(y, ref, coefficients=(1, -1))
    sq = tensor_ir.multiply(diff, diff)
    return (
        tensor_ir.reduce_sum(sq, tuple(range(len(y.spec.indices))))
        if y.spec.indices
        else sq
    )


def _cast_if_needed(node: Node, dtype: str) -> Node:
    return node if node.spec.dtype == dtype else tensor_ir.cast(node, dtype)


def _build_ef_pair(
    prog_energy: Program,
    *,
    energy_output: str,
    coord_input: str,
) -> Program:
    """Pure-TensorIR ``(energy, grad_coord)`` builder with ``bar_<energy> = 1``."""
    existing_in = {
        str(nd.attrs["name"]) for nd in prog_energy.live_nodes if nd.op == "input"
    }
    internal_out = _fresh_vjp_output_name(energy_output, existing_in)
    prog_for_vjp = (
        prog_energy
        if internal_out == energy_output
        else Program({internal_out: prog_energy.outputs[energy_output]})
    )
    vjp = transpose_program(
        prog_for_vjp,
        (internal_out,),
        inputs=(coord_input,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    rev = vjp.program
    rev_ins = {str(nd.attrs["name"]): nd for nd in rev.nodes if nd.op == "input"}
    rebuilt_e = ad_program._rebuild(
        prog_for_vjp,
        {
            nd: rev_ins[str(nd.attrs["name"])]
            for nd in prog_for_vjp.nodes
            if nd.op == "input" and str(nd.attrs["name"]) in rev_ins
        },
    )
    bar_name = f"bar_{internal_out}"
    prog = Program(
        {
            "energy": rebuilt_e.outputs[internal_out],
            "grad_coord": rev.outputs[f"bar_{coord_input}"],
        },
        tuple(dict.fromkeys((*rebuilt_e.nodes, *rev.nodes))),
    )
    if bar_name in rev_ins:
        one_c = tensor_ir.constant(
            Fraction(1),
            TensorSpec(dtype=rev_ins[bar_name].spec.dtype, role="constant"),
        )
        prog = _substitute_inputs(prog, {bar_name: one_c})
    return optimize(_prune_ad_zero_branches(prog))


def _build_hvp_pair(
    prog_ef: Program,
    *,
    coord_input: str,
    theta_names: Sequence[str],
) -> Program:
    """Pure-TensorIR forward-over-reverse HVP builder ``(energy, grad_coord, d_grad_coord)``."""
    prog_diff = _enable_differentiable_inputs(prog_ef, {coord_input, *theta_names})
    jvp = linearize(
        prog_diff,
        (coord_input,),
        outputs=("grad_coord",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    jvp_prog = jvp.program
    jvp_ins = {nd.attrs["name"]: nd for nd in jvp_prog.nodes if nd.op == "input"}
    rebuilt = ad_program._rebuild(
        prog_diff,
        {
            nd: jvp_ins[nd.attrs["name"]]
            for nd in prog_diff.nodes
            if nd.op == "input" and nd.attrs["name"] in jvp_ins
        },
    )
    return optimize(
        _prune_ad_zero_branches(
            Program(
                {
                    "energy": rebuilt.outputs["energy"],
                    "grad_coord": rebuilt.outputs["grad_coord"],
                    "d_grad_coord": jvp_prog.outputs["d_grad_coord"],
                },
                tuple(dict.fromkeys((*rebuilt.nodes, *jvp_prog.nodes))),
            )
        )
    )


def _scatter_edge_to_atom(
    value: Node,
    gather_spec: DisplacementGatherSpec,
    atom_index: Index,
    rebuilt_idx_node: Node | None,
) -> Node:
    """Transpose an endpoint gather, scattering ``(E, 3)`` edge tensors onto ``(N, 3)`` atoms."""
    a_idx, c_idx = _safe_axis_pair(atom_index, value.spec.indices[1])
    if gather_spec.kind == "runtime":
        assert rebuilt_idx_node is not None
        return tensor_ir.runtime_indexed_scatter_add(
            value,
            ((0, rebuilt_idx_node),),
            (a_idx, c_idx),
        )
    return tensor_ir.scatter_add(value, 0, gather_spec.positions, a_idx)


def _validate_and_select_thetas(
    program: Program,
    theta_names: Sequence[str],
    *,
    coord_name: str,
) -> tuple[str, ...]:
    """Validate requested trainable parameters against live real-float inputs."""
    live_in = {
        str(nd.attrs["name"]): nd for nd in program.live_nodes if nd.op == "input"
    }
    selected: list[str] = []
    seen: set[str] = set()
    for name in theta_names:
        if name in seen:
            continue
        seen.add(name)
        if name == coord_name:
            raise ValueError(
                f"Coordinate input {coord_name!r} cannot also be passed in theta_names"
            )
        nd = live_in.get(name)
        if nd is None:
            continue
        if nd.spec.dtype not in _REAL_FLOAT_DTYPES:
            raise ValueError(
                f"Trainable parameter {name!r} must have real floating dtype, got {nd.spec.dtype!r}"
            )
        selected.append(name)
    return tuple(selected)


def _compute_memory_accounting(
    program: Program,
    *,
    n_atoms: int,
    n_edges: int,
    dtype: str,
    selected_path: str,
    block_size: int,
    atom_domain: tuple[typing.Any, ...] | None = None,
    cartesian_domain: tuple[typing.Any, ...] | None = None,
) -> LocalHessianMemoryAccounting:
    """Compute logical temporary footprint and verify zero dense Hessian materialization."""
    itemsize = 8 if dtype == "float64" else 4
    equiv_dense = (n_atoms * _CARTESIAN_DIM) * (n_atoms * _CARTESIAN_DIM) * itemsize

    if selected_path == "displacement_blocks":
        # Three Cartesian probes produce 3 * (E, 3) local Hessian blocks plus
        # 3 * (N, 3) summed diagonal blocks; packed labels cover all N^2 blocks.
        local_block_bytes = (
            _CARTESIAN_DIM * n_edges * _CARTESIAN_DIM * itemsize
            + _CARTESIAN_DIM * n_atoms * _CARTESIAN_DIM * itemsize
        )
        packed_label_bytes = (
            _CARTESIAN_DIM * (n_atoms + 2 * n_edges) * _CARTESIAN_DIM * itemsize
        )
        # Semantic guardrail: verify displacement-block lowering never
        # materializes a rank-4 (atom, xyz, atom, xyz) predicted Hessian tensor.
        # Checking semantic axis domains rather than raw 2D integer shapes avoids
        # false positives when E == 3*N and hidden == 3*N (e.g. N=7, hidden=21).
        if atom_domain is not None and cartesian_domain is not None:
            dense_hess_domains = (
                atom_domain,
                cartesian_domain,
                atom_domain,
                cartesian_domain,
            )
            for nd in program.live_nodes:
                if (
                    nd.op != "input"
                    and len(nd.spec.indices) == 4
                    and tuple(idx.domain for idx in nd.spec.indices)
                    == dense_hess_domains
                ):
                    raise RuntimeError(
                        f"Unexpected dense predicted Hessian materialization in {nd.op} with shape {nd.spec.shape}"
                    )
    else:
        local_block_bytes = 0
        packed_label_bytes = block_size * 2 * n_atoms * _CARTESIAN_DIM * itemsize

    fp = materialization_footprint(program)
    peak_temp = max(0, fp.peak_live_bytes - fp.input_bytes)
    return LocalHessianMemoryAccounting(
        predicted_dense_hessian_bytes=0,
        equivalent_dense_hessian_bytes=equiv_dense,
        local_block_bytes=local_block_bytes,
        packed_label_bytes=packed_label_bytes,
        peak_temporary_bytes=peak_temp,
        peak_live_bytes=fp.peak_live_bytes,
        materialized_bytes=fp.materialized_bytes,
        input_bytes=fp.input_bytes,
        output_bytes=fp.output_bytes,
    )


def build_local_displacement_hessian_training_program(
    program: Program,
    theta_names: Sequence[str] | None = None,
    *,
    energy_output: str = "energy",
    coord_input: str | None = None,
    dtype: str | None = None,
    strict_reduction_order: bool = False,
    allow_dynamic_edge_count: bool = False,
) -> LocalHessianTrainingPlan:
    """Lower a separable pair-displacement energy program to exact 3-probe E/F/H training IR.

    Uses existing TensorIR AD transforms (``transpose_program`` and
    ``linearize``) in displacement space, reconstructs forces and shared atom
    diagonals before squaring residuals, preserves both orientations of
    nonsymmetric Hessian targets, and differentiates the scalar loss once with
    respect to ``theta_names``.

    Raises ``ValueError`` if the program fails separability analysis or the
    complete-unordered-pair topology guard.
    """
    t0 = perf_counter()
    analysis = analyze_local_displacement_structure(
        program,
        energy_output=energy_output,
        coord_input=coord_input,
        strict_reduction_order=strict_reduction_order,
    )
    if not analysis.eligible:
        raise ValueError(
            f"Program is not eligible for local displacement Hessian lowering: {analysis.reason}"
        )

    guard_err = _check_static_complete_pair_guard(
        analysis, allow_dynamic_edge_count=allow_dynamic_edge_count
    )
    if guard_err is not None:
        raise ValueError(
            f"Program failed complete unordered pair topology guard: {guard_err}"
        )

    assert analysis.body_program is not None
    assert analysis.coord_input is not None
    assert analysis.coord_node is not None
    assert analysis.displacement_node is not None
    assert analysis.delta_input_name is not None
    assert analysis.atom_index is not None
    assert analysis.edge_index is not None
    assert analysis.cartesian_index is not None
    assert analysis.pos_gather is not None
    assert analysis.neg_gather is not None

    energy_dtype = analysis.body_program.outputs[energy_output].spec.dtype
    loss_dtype = energy_dtype if dtype is None else dtype
    if loss_dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Unsupported training dtype {loss_dtype!r}")

    delta_name = analysis.delta_input_name
    coord_name = analysis.coord_input
    requested_thetas = (
        tuple(analysis.parameter_inputs)
        if theta_names is None
        else _validate_and_select_thetas(program, theta_names, coord_name=coord_name)
    )

    # 1. Derive displacement-space (energy, grad_delta) and HVP (d_grad_delta).
    body_diff = _enable_differentiable_inputs(
        analysis.body_program, {delta_name, *requested_thetas}
    )
    prog_ef_delta = _build_ef_pair(
        body_diff, energy_output=energy_output, coord_input=delta_name
    )
    prog_hvp_delta = _build_hvp_pair(
        prog_ef_delta, coord_input=delta_name, theta_names=requested_thetas
    )

    # 2. Construct canonical input nodes shared across dr, endpoint scatters,
    #    primal E/F evaluation, and all 3 Cartesian HVP probes.
    #    Coordinates are non-differentiable in the outer parameter-VJP loss.
    canonical_inputs: dict[str, Node] = {}
    for nd in program.live_nodes:
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            is_diff = nm in requested_thetas and nd.spec.dtype in _REAL_FLOAT_DTYPES
            canonical_inputs[nm] = (
                nd
                if nd.spec.differentiable == is_diff
                else tensor_ir.input_tensor(
                    nm, replace(nd.spec, differentiable=is_diff)
                )
            )

    # Rebuild dr and runtime index expressions against canonical inputs.
    aux_outputs: dict[str, Node] = {"dr": analysis.displacement_node}
    if analysis.pos_gather.kind == "runtime":
        assert analysis.pos_gather.index_node is not None
        aux_outputs["pos_idx"] = analysis.pos_gather.index_node
    if analysis.neg_gather.kind == "runtime":
        assert analysis.neg_gather.index_node is not None
        aux_outputs["neg_idx"] = analysis.neg_gather.index_node
    rebuilt_aux = _substitute_inputs(Program(aux_outputs), canonical_inputs)
    dr_nd = rebuilt_aux.outputs["dr"]
    pos_idx_nd = rebuilt_aux.outputs.get("pos_idx")
    neg_idx_nd = rebuilt_aux.outputs.get("neg_idx")

    # 3. Substitute delta = dr into displacement-space E/F and assemble forces.
    ef_sub = _substitute_inputs(prog_ef_delta, {**canonical_inputs, delta_name: dr_nd})
    e_nd = _cast_if_needed(ef_sub.outputs["energy"], loss_dtype)
    g_delta = ef_sub.outputs["grad_coord"]
    # For d_e = R[pos_e] - R[neg_e]:
    #   dE/dR = scatter(g, pos) - scatter(g, neg)
    #   F = -dE/dR = scatter(g, neg) - scatter(g, pos).
    atom_idx = analysis.atom_index
    edge_idx = analysis.edge_index
    dr_xyz_idx = dr_nd.spec.indices[1]
    force_raw = tensor_ir.add(
        _scatter_edge_to_atom(g_delta, analysis.neg_gather, atom_idx, neg_idx_nd),
        _scatter_edge_to_atom(g_delta, analysis.pos_gather, atom_idx, pos_idx_nd),
        coefficients=(1, -1),
    )
    force_nd = _cast_if_needed(force_raw, loss_dtype)

    # Allocate collision-free auxiliary input names for targets and weights.
    reserved = set(canonical_inputs) | {delta_name, f"d_{delta_name}"}
    input_map: dict[str, str] = {}

    def _aux_input(role_key: str, indices: tuple[Index, ...], dt: str) -> Node:
        nm = _fresh_name(role_key, reserved)
        input_map[role_key] = nm
        return tensor_ir.input_tensor(
            nm,
            TensorSpec(indices=indices, dtype=dt, role="input", differentiable=False),
        )

    e_ref = _aux_input("e_ref", (), loss_dtype)
    f_ref = _aux_input("f_ref", force_nd.spec.indices, loss_dtype)
    w_e = _aux_input("w_e", (), loss_dtype)
    w_f = _aux_input("w_f", (), loss_dtype)
    w_h = _aux_input("w_h", (), loss_dtype)

    loss_e = tensor_ir.multiply(_sqerr(e_nd, e_ref), w_e)
    loss_f = tensor_ir.multiply(_sqerr(force_nd, f_ref), w_f)

    # 4. Three shared Cartesian probes in displacement space:
    #    a_k = (d^2 phi / d delta^2) @ e_k  has shape (E, 3).
    tangent_name = f"d_{delta_name}"
    edge_xyz_indices = _safe_axis_pair(edge_idx, dr_xyz_idx)
    hess_terms: list[Node] = []
    for k in range(_CARTESIAN_DIM):
        unit_k = tensor_ir.constant(
            tuple(1 if i == k else 0 for i in range(_CARTESIAN_DIM)),
            TensorSpec(
                indices=(edge_xyz_indices[1],),
                dtype=dr_nd.spec.dtype,
                role="constant",
            ),
        )
        seed_k = tensor_ir.broadcast(unit_k, edge_xyz_indices, (1,))
        hvp_k = _substitute_inputs(
            prog_hvp_delta,
            {**canonical_inputs, delta_name: dr_nd, tangent_name: seed_k},
        )
        a_k_raw = hvp_k.outputs["d_grad_coord"]
        a_k = _cast_if_needed(a_k_raw, loss_dtype)

        # Sum ALL incident edge contributions to each atom's diagonal block
        # BEFORE squaring residuals: H[a, :, a, k] = sum_{pos=a} a_k + sum_{neg=a} a_k.
        diag_k = tensor_ir.add(
            _scatter_edge_to_atom(a_k, analysis.pos_gather, atom_idx, pos_idx_nd),
            _scatter_edge_to_atom(a_k, analysis.neg_gather, atom_idx, neg_idx_nd),
        )
        # Off-diagonal blocks H[pos, :, neg, k] = H[neg, :, pos, k] = -a_k.
        off_k = tensor_ir.add(a_k, coefficients=(-1,))

        diag_ref_k = _aux_input(f"diag_{k}", diag_k.spec.indices, loss_dtype)
        off_pn_ref_k = _aux_input(f"off_pos_neg_{k}", off_k.spec.indices, loss_dtype)
        off_np_ref_k = _aux_input(f"off_neg_pos_{k}", off_k.spec.indices, loss_dtype)

        hess_terms.extend(
            (
                _sqerr(diag_k, diag_ref_k),
                _sqerr(off_k, off_pn_ref_k),
                _sqerr(off_k, off_np_ref_k),
            )
        )

    hess_sum = tensor_ir.add(*hess_terms)
    loss_h = tensor_ir.multiply(hess_sum, w_h)
    half_c = tensor_ir.constant(
        Fraction(1, 2), TensorSpec(dtype=loss_dtype, role="constant")
    )
    loss_nd = tensor_ir.multiply(tensor_ir.add(loss_e, loss_f, loss_h), half_c)

    prog_loss = optimize(_prune_ad_zero_branches(Program({"loss": loss_nd})))

    # 5. Single outer reverse-mode VJP for all trainable parameters.
    live_in_nodes = {
        str(nd.attrs["name"]): nd for nd in prog_loss.live_nodes if nd.op == "input"
    }
    active = tuple(
        t
        for t in requested_thetas
        if t in live_in_nodes
        and live_in_nodes[t].spec.differentiable
        and live_in_nodes[t].spec.dtype in _REAL_FLOAT_DTYPES
    )
    if active:
        loss_vjp_name = _fresh_vjp_output_name("loss", set(live_in_nodes))
        prog_for_vjp = (
            prog_loss
            if loss_vjp_name == "loss"
            else Program({loss_vjp_name: prog_loss.outputs["loss"]})
        )
        vjp = transpose_program(
            prog_for_vjp,
            (loss_vjp_name,),
            inputs=active,
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        rev = vjp.program
        rev_ins = {str(nd.attrs["name"]): nd for nd in rev.nodes if nd.op == "input"}
        rebuilt_loss = _substitute_inputs(prog_for_vjp, rev_ins)
        bar_loss_name = f"bar_{loss_vjp_name}"
        if bar_loss_name in rev_ins:
            input_map["bar_loss"] = bar_loss_name
        prog_train = optimize(
            _prune_ad_zero_branches(
                Program(
                    {"loss": rebuilt_loss.outputs[loss_vjp_name], **rev.outputs},
                    tuple(dict.fromkeys((*rebuilt_loss.nodes, *rev.nodes))),
                )
            )
        )
    else:
        prog_train = prog_loss

    memory = _compute_memory_accounting(
        prog_train,
        n_atoms=atom_idx.extent,
        n_edges=edge_idx.extent,
        dtype=loss_dtype,
        selected_path="displacement_blocks",
        block_size=_CARTESIAN_DIM,
        atom_domain=atom_idx.domain,
        cartesian_domain=analysis.cartesian_index.domain,
    )
    return LocalHessianTrainingPlan(
        selected_path="displacement_blocks",
        reason=analysis.reason,
        program=prog_train,
        active_params=active,
        coord_input=coord_name,
        dtype=loss_dtype,
        analysis=analysis,
        memory=memory,
        block_size=_CARTESIAN_DIM,
        input_map=MappingProxyType(input_map),
        build_time_s=perf_counter() - t0,
    )


def _infer_fallback_coord_input(
    program: Program,
    *,
    coord_input: str | None,
    analysis: DisplacementBlockAnalysis,
) -> Node:
    """Resolve the ``(N, 3)`` coordinate input node for coordinate-block fallback."""
    target_name = coord_input or analysis.coord_input
    inputs = {
        str(nd.attrs["name"]): nd for nd in program.live_nodes if nd.op == "input"
    }
    if target_name is not None:
        if target_name not in inputs:
            raise ValueError(
                f"Coordinate input {target_name!r} not found in live program inputs"
            )
        return inputs[target_name]
    if "coord" in inputs:
        return inputs["coord"]
    candidates = [
        nd
        for nd in inputs.values()
        if _is_supported_coord_input(nd) and nd.spec.differentiable
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        "Unable to infer coordinate input for fallback; pass coord_input explicitly"
    )


def _build_coordinate_block_fallback_plan(
    program: Program,
    theta_names: Sequence[str] | None,
    *,
    energy_output: str,
    coord_input: str | None,
    dtype: str | None,
    block_size: int,
    analysis: DisplacementBlockAnalysis,
    reason: str,
    t0: float,
) -> LocalHessianTrainingPlan:
    """Build the #35-equivalent block-batched coordinate-space directional fallback."""
    if not isinstance(program, Program):
        raise TypeError("plan_hessian_training_program requires a Program")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if energy_output not in program.outputs:
        raise ValueError(
            f"Energy output {energy_output!r} not found in program outputs "
            f"{tuple(program.outputs.keys())}"
        )
    energy_node = program.outputs[energy_output]
    if energy_node.spec.indices:
        raise ValueError(
            f"Energy output {energy_output!r} must be a scalar, got shape {energy_node.spec.shape}"
        )
    if (
        energy_node.spec.dtype not in _REAL_FLOAT_DTYPES
        or energy_node.spec.representation != "general"
        or energy_node.spec.symmetries
    ):
        raise ValueError(
            f"Energy output {energy_output!r} must be a general real floating scalar, "
            f"got dtype={energy_node.spec.dtype!r}, representation={energy_node.spec.representation!r}"
        )

    energy_only = Program({energy_output: energy_node})
    coord_nd = _infer_fallback_coord_input(
        energy_only, coord_input=coord_input, analysis=analysis
    )
    coord_name = str(coord_nd.attrs["name"])
    energy_dtype = energy_node.spec.dtype
    loss_dtype = energy_dtype if dtype is None else dtype
    if loss_dtype not in _REAL_FLOAT_DTYPES:
        raise ValueError(f"Unsupported training dtype {loss_dtype!r}")

    if theta_names is None:
        requested_thetas = tuple(
            sorted(
                {
                    str(nd.attrs["name"])
                    for nd in energy_only.live_nodes
                    if nd.op == "input"
                    and str(nd.attrs["name"]) != coord_name
                    and nd.spec.differentiable
                    and nd.spec.dtype in _REAL_FLOAT_DTYPES
                }
            )
        )
    else:
        requested_thetas = _validate_and_select_thetas(
            energy_only, theta_names, coord_name=coord_name
        )

    prog_e_diff = _enable_differentiable_inputs(
        energy_only, {coord_name, *requested_thetas}
    )
    prog_ef = _build_ef_pair(
        prog_e_diff, energy_output=energy_output, coord_input=coord_name
    )
    prog_ef_diff = _enable_differentiable_inputs(
        prog_ef, {coord_name, *requested_thetas}
    )
    # Guard against a user input named d_<coord_name> colliding with linearize().
    ef_in_names = {
        str(nd.attrs["name"]) for nd in prog_ef_diff.live_nodes if nd.op == "input"
    }
    if f"d_{coord_name}" in ef_in_names:
        lin_coord_name = _fresh_ad_input_name(coord_name, set(ef_in_names))
        orig_coord_nd = next(
            nd
            for nd in prog_ef_diff.live_nodes
            if nd.op == "input" and str(nd.attrs["name"]) == coord_name
        )
        lin_coord_nd = tensor_ir.input_tensor(lin_coord_name, orig_coord_nd.spec)
        prog_for_lin = _substitute_inputs(prog_ef_diff, {coord_name: lin_coord_nd})
    else:
        lin_coord_name = coord_name
        prog_for_lin = prog_ef_diff

    jvp = linearize(
        prog_for_lin,
        (lin_coord_name,),
        outputs=("grad_coord",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    jvp_prog = jvp.program
    if lin_coord_name != coord_name:
        orig_coord_nd = next(
            nd
            for nd in prog_ef_diff.live_nodes
            if nd.op == "input" and str(nd.attrs["name"]) == coord_name
        )
        jvp_prog = _substitute_inputs(jvp_prog, {lin_coord_name: orig_coord_nd})

    tangent_name = f"d_{lin_coord_name}"
    shared_ins: dict[str, Node] = {}
    tangent_in_nd: Node | None = None
    for nd in jvp_prog.nodes:
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            if nm == tangent_name:
                tangent_in_nd = nd
            else:
                shared_ins[nm] = nd

    rebuilt_base = _substitute_inputs(prog_ef_diff, shared_ins)
    e_nd = _cast_if_needed(rebuilt_base.outputs["energy"], loss_dtype)
    g_nd = _cast_if_needed(rebuilt_base.outputs["grad_coord"], loss_dtype)

    reserved = set(shared_ins) | {tangent_name}
    input_map: dict[str, str] = {}

    def _aux_input(role_key: str, indices: tuple[Index, ...], dt: str) -> Node:
        nm = _fresh_name(role_key, reserved)
        input_map[role_key] = nm
        return tensor_ir.input_tensor(
            nm,
            TensorSpec(indices=indices, dtype=dt, role="input", differentiable=False),
        )

    e_ref = _aux_input("e_ref", e_nd.spec.indices, loss_dtype)
    f_ref = _aux_input("f_ref", g_nd.spec.indices, loss_dtype)
    w_e = _aux_input("w_e", (), loss_dtype)
    w_f = _aux_input("w_f", (), loss_dtype)

    le = tensor_ir.multiply(_sqerr(e_nd, e_ref), w_e)
    # Force residual: g_nd = dE/dR = -F => g_nd + f_ref = -(F - f_ref).
    df = tensor_ir.add(g_nd, f_ref, coefficients=(1, 1))
    lf_sq = tensor_ir.reduce_sum(
        tensor_ir.multiply(df, df), tuple(range(len(g_nd.spec.indices)))
    )
    lf = tensor_ir.multiply(lf_sq, w_f)

    dir_terms: list[Node] = []
    for k in range(block_size):
        v_k = _aux_input(
            f"d_coord_{k}",
            coord_nd.spec.indices,
            coord_nd.spec.dtype,
        )
        repl_k: dict[Node, Node] = {
            nd: shared_ins[str(nd.attrs["name"])]
            for nd in jvp_prog.nodes
            if nd.op == "input" and str(nd.attrs["name"]) in shared_ins
        }
        if tangent_in_nd is not None:
            repl_k[tangent_in_nd] = v_k
        jvp_k = ad_program._rebuild(jvp_prog, repl_k)
        d_k = _cast_if_needed(jvp_k.outputs["d_grad_coord"], loss_dtype)
        t_k = _aux_input(f"target_col_{k}", d_k.spec.indices, loss_dtype)
        w_k = _aux_input(f"w_dir_{k}", (), loss_dtype)
        dir_terms.append(tensor_ir.multiply(_sqerr(d_k, t_k), w_k))

    l_dir = tensor_ir.add(*dir_terms) if len(dir_terms) > 1 else dir_terms[0]
    half_c = tensor_ir.constant(
        Fraction(1, 2), TensorSpec(dtype=loss_dtype, role="constant")
    )
    loss_nd = tensor_ir.multiply(tensor_ir.add(le, lf, l_dir), half_c)
    prog_loss = optimize(_prune_ad_zero_branches(Program({"loss": loss_nd})))

    live_in_nodes = {
        str(nd.attrs["name"]): nd for nd in prog_loss.live_nodes if nd.op == "input"
    }
    active = tuple(
        t
        for t in requested_thetas
        if t in live_in_nodes
        and live_in_nodes[t].spec.differentiable
        and live_in_nodes[t].spec.dtype in _REAL_FLOAT_DTYPES
    )
    if active:
        loss_vjp_name = _fresh_vjp_output_name("loss", set(live_in_nodes))
        prog_for_vjp = (
            prog_loss
            if loss_vjp_name == "loss"
            else Program({loss_vjp_name: prog_loss.outputs["loss"]})
        )
        vjp = transpose_program(
            prog_for_vjp,
            (loss_vjp_name,),
            inputs=active,
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        rev = vjp.program
        rev_ins = {str(nd.attrs["name"]): nd for nd in rev.nodes if nd.op == "input"}
        rebuilt_loss = _substitute_inputs(prog_for_vjp, rev_ins)
        bar_loss_name = f"bar_{loss_vjp_name}"
        if bar_loss_name in rev_ins:
            input_map["bar_loss"] = bar_loss_name
        prog_train = optimize(
            _prune_ad_zero_branches(
                Program(
                    {"loss": rebuilt_loss.outputs[loss_vjp_name], **rev.outputs},
                    tuple(dict.fromkeys((*rebuilt_loss.nodes, *rev.nodes))),
                )
            )
        )
    else:
        prog_train = prog_loss

    n_atoms = coord_nd.spec.shape[0]
    n_edges = analysis.edge_index.extent if analysis.edge_index is not None else 0
    memory = _compute_memory_accounting(
        prog_train,
        n_atoms=n_atoms,
        n_edges=n_edges,
        dtype=loss_dtype,
        selected_path="coordinate_blocks_fallback",
        block_size=block_size,
    )
    return LocalHessianTrainingPlan(
        selected_path="coordinate_blocks_fallback",
        reason=reason,
        program=prog_train,
        active_params=active,
        coord_input=coord_name,
        dtype=loss_dtype,
        analysis=analysis,
        memory=memory,
        block_size=block_size,
        input_map=MappingProxyType(input_map),
        build_time_s=perf_counter() - t0,
    )


def plan_hessian_training_program(
    program: Program,
    theta_names: Sequence[str] | None = None,
    *,
    energy_output: str = "energy",
    coord_input: str | None = None,
    dtype: str | None = None,
    block_size: int = 3,
    use_local_displacement: bool = True,
    strict_reduction_order: bool = False,
) -> LocalHessianTrainingPlan:
    """Opt-in planner dispatching between local displacement blocks and coordinate fallback.

    Selects ``"displacement_blocks"`` when ``use_local_displacement=True``,
    ``strict_reduction_order=False``, the TensorIR separability proof succeeds,
    and the static complete-unordered-pair guard passes.  Otherwise falls back
    cleanly to ``"coordinate_blocks_fallback"`` (block-batched coordinate-space
    directional second-order AD) and records the exact fallback ``reason``.
    """
    t0 = perf_counter()
    if not use_local_displacement:
        analysis = DisplacementBlockAnalysis(
            eligible=False,
            reason="local_displacement_disabled_by_caller",
            energy_output=energy_output,
            coord_input=coord_input,
        )
        return _build_coordinate_block_fallback_plan(
            program,
            theta_names,
            energy_output=energy_output,
            coord_input=coord_input,
            dtype=dtype,
            block_size=block_size,
            analysis=analysis,
            reason=analysis.reason,
            t0=t0,
        )

    analysis = analyze_local_displacement_structure(
        program,
        energy_output=energy_output,
        coord_input=coord_input,
        strict_reduction_order=strict_reduction_order,
    )
    if not analysis.eligible:
        return _build_coordinate_block_fallback_plan(
            program,
            theta_names,
            energy_output=energy_output,
            coord_input=coord_input,
            dtype=dtype,
            block_size=block_size,
            analysis=analysis,
            reason=analysis.reason,
            t0=t0,
        )

    guard_err = _check_static_complete_pair_guard(analysis)
    if guard_err is not None:
        return _build_coordinate_block_fallback_plan(
            program,
            theta_names,
            energy_output=energy_output,
            coord_input=coord_input,
            dtype=dtype,
            block_size=block_size,
            analysis=analysis,
            reason=guard_err,
            t0=t0,
        )

    return build_local_displacement_hessian_training_program(
        program,
        theta_names,
        energy_output=energy_output,
        coord_input=coord_input,
        dtype=dtype,
        strict_reduction_order=False,
    )


def _resolve_gather_indices(
    spec: DisplacementGatherSpec, base_feeds: Mapping[str, typing.Any]
) -> typing.Any:
    """Resolve concrete 1D ``int64`` edge endpoints from runtime feeds or static attrs."""
    if spec.kind == "static":
        return _as_strict_int64_array(spec.positions, "static edge positions")
    assert spec.index_node is not None
    if spec.index_node.op == "input":
        nm = str(spec.index_node.attrs["name"])
        if nm not in base_feeds:
            raise KeyError(f"Missing runtime edge index feed {nm!r}")
        return _as_strict_int64_array(base_feeds[nm], f"edge index feed {nm!r}")

    from .interpreter import execute

    idx_prog = Program({"idx": spec.index_node})
    live = {str(nd.attrs["name"]) for nd in idx_prog.live_nodes if nd.op == "input"}
    sub_feeds = {k: base_feeds[k] for k in live}
    return _as_strict_int64_array(
        execute(idx_prog, sub_feeds).outputs["idx"], "resolved edge indices"
    )


def pack_hessian_training_feeds(
    plan: LocalHessianTrainingPlan,
    base_feeds: Mapping[str, typing.Any],
    *,
    hessian_target: typing.Any,
    energy_target: typing.Any = None,
    force_target: typing.Any = None,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    hessian_weight: float = 1.0,
) -> tuple[list[dict[str, typing.Any]], float]:
    """Pack model inputs and E/F/H labels into per-call feed dictionaries.

    Parameters
    ----------
    plan
        Training plan from :func:`build_local_displacement_hessian_training_program`
        or :func:`plan_hessian_training_program`.
    base_feeds
        Model inputs (coordinates, graph indices, parameters, invariant weights).
    hessian_target
        Full coordinate Hessian target of shape ``(N, 3, N, 3)`` (need not be
        symmetric).
    energy_target
        Optional scalar target energy (defaults to ``0.0``).
    force_target
        Optional ``(N, 3)`` target force tensor (defaults to zeros).
    energy_weight, force_weight, hessian_weight
        Non-negative scalar loss weights applied inside
        ``0.5 * (w_e * |E - E_ref|^2 + w_f * ||F - F_ref||^2 + w_h * ||H - H_ref||^2)``.

    Returns
    -------
    tuple[list[dict[str, Any]], float]
        ``(call_feeds, pack_time_s)``.  ``len(call_feeds) == 1`` for
        ``"displacement_blocks"`` and ``ceil(3 * N / block_size)`` for
        ``"coordinate_blocks_fallback"``.
    """
    import numpy as np  # noqa: TID251

    t0 = perf_counter()
    np_dt = np.dtype(plan.dtype)
    if plan.coord_input not in base_feeds:
        raise KeyError(f"Missing coordinate feed {plan.coord_input!r}")
    coord_arr = np.asarray(base_feeds[plan.coord_input])
    if coord_arr.ndim != 2 or coord_arr.shape[1] != _CARTESIAN_DIM:
        raise ValueError(f"Expected coordinate shape (N, 3), got {coord_arr.shape}")
    n_atoms = int(coord_arr.shape[0])

    h_arr = np.asarray(hessian_target, dtype=np_dt)
    expected_h_shape = (n_atoms, _CARTESIAN_DIM, n_atoms, _CARTESIAN_DIM)
    if h_arr.shape != expected_h_shape:
        raise ValueError(
            f"Expected hessian_target shape {expected_h_shape}, got {h_arr.shape}"
        )

    e_ref = (
        np.array(0.0, dtype=np_dt)
        if energy_target is None
        else np.asarray(energy_target, dtype=np_dt).reshape(())
    )
    f_ref = (
        np.zeros((n_atoms, _CARTESIAN_DIM), dtype=np_dt)
        if force_target is None
        else np.asarray(force_target, dtype=np_dt)
    )
    if f_ref.shape != (n_atoms, _CARTESIAN_DIM):
        raise ValueError(
            f"Expected force_target shape {(n_atoms, _CARTESIAN_DIM)}, got {f_ref.shape}"
        )

    live_inputs = {
        str(nd.attrs["name"]) for nd in plan.program.live_nodes if nd.op == "input"
    }
    imap = plan.input_map

    def _put(feed: dict[str, typing.Any], role_key: str, value: typing.Any) -> None:
        nm = imap.get(role_key)
        if nm is not None and nm in live_inputs:
            feed[nm] = value

    if plan.selected_path == "displacement_blocks":
        assert plan.analysis.pos_gather is not None
        assert plan.analysis.neg_gather is not None
        pos_idx = _resolve_gather_indices(plan.analysis.pos_gather, base_feeds)
        neg_idx = _resolve_gather_indices(plan.analysis.neg_gather, base_feeds)
        validate_complete_unordered_pair_graph(n_atoms, neg_idx, pos_idx)

        feed: dict[str, typing.Any] = {
            k: v for k, v in base_feeds.items() if k in live_inputs
        }
        _put(feed, "e_ref", e_ref)
        _put(feed, "f_ref", f_ref)
        _put(feed, "w_e", np.array(energy_weight, dtype=np_dt))
        _put(feed, "w_f", np.array(force_weight, dtype=np_dt))
        _put(feed, "w_h", np.array(hessian_weight, dtype=np_dt))
        _put(feed, "bar_loss", np.array(1.0, dtype=np_dt))

        atom_diag = np.arange(n_atoms, dtype=np.int64)
        for k in range(_CARTESIAN_DIM):
            _put(
                feed,
                f"diag_{k}",
                np.ascontiguousarray(h_arr[atom_diag, :, atom_diag, k]),
            )
            _put(
                feed,
                f"off_pos_neg_{k}",
                np.ascontiguousarray(h_arr[pos_idx, :, neg_idx, k]),
            )
            _put(
                feed,
                f"off_neg_pos_{k}",
                np.ascontiguousarray(h_arr[neg_idx, :, pos_idx, k]),
            )
        return [feed], perf_counter() - t0

    # Coordinate-block fallback: pack ceil(3*N / block_size) directional blocks.
    n_dirs = n_atoms * _CARTESIAN_DIM
    block_size = plan.block_size
    coord_dt = np.dtype(coord_arr.dtype)
    zero_dir = np.zeros((n_atoms, _CARTESIAN_DIM), dtype=coord_dt)
    zero_col = np.zeros((n_atoms, _CARTESIAN_DIM), dtype=np_dt)
    zero_s = np.array(0.0, dtype=np_dt)
    w_h_s = np.array(hessian_weight, dtype=np_dt)
    w_e_s = np.array(energy_weight, dtype=np_dt)
    w_f_s = np.array(force_weight, dtype=np_dt)
    one_s = np.array(1.0, dtype=np_dt)

    calls: list[dict[str, typing.Any]] = []
    for block_idx, start in enumerate(range(0, n_dirs, block_size)):
        feed = {k: v for k, v in base_feeds.items() if k in live_inputs}
        _put(feed, "e_ref", e_ref)
        _put(feed, "f_ref", f_ref)
        _put(feed, "w_e", w_e_s if block_idx == 0 else zero_s)
        _put(feed, "w_f", w_f_s if block_idx == 0 else zero_s)
        _put(feed, "bar_loss", one_s)
        for k in range(block_size):
            col = start + k
            if col < n_dirs:
                v = np.zeros((n_atoms, _CARTESIAN_DIM), dtype=coord_dt)
                v[col // _CARTESIAN_DIM, col % _CARTESIAN_DIM] = 1.0
                _put(feed, f"d_coord_{k}", v)
                _put(
                    feed,
                    f"target_col_{k}",
                    np.ascontiguousarray(
                        h_arr[:, :, col // _CARTESIAN_DIM, col % _CARTESIAN_DIM]
                    ),
                )
                _put(feed, f"w_dir_{k}", w_h_s)
            else:
                _put(feed, f"d_coord_{k}", zero_dir)
                _put(feed, f"target_col_{k}", zero_col)
                _put(feed, f"w_dir_{k}", zero_s)
        calls.append(feed)

    return calls, perf_counter() - t0


def execute_hessian_training(
    plan: LocalHessianTrainingPlan,
    base_feeds: Mapping[str, typing.Any],
    *,
    hessian_target: typing.Any,
    energy_target: typing.Any = None,
    force_target: typing.Any = None,
    energy_weight: float = 1.0,
    force_weight: float = 1.0,
    hessian_weight: float = 1.0,
    runner: typing.Any = None,
    use_compiled: bool = False,
    backend: str = "cpu",
    cache_dir: str | None = None,
    sym_extents: Mapping[str, int] | None = None,
) -> LocalHessianExecutionResult:
    """Execute a Hessian training plan via the TensorIR interpreter or native JIT."""
    import numpy as np  # noqa: TID251

    calls, pack_time_s = pack_hessian_training_feeds(
        plan,
        base_feeds,
        hessian_target=hessian_target,
        energy_target=energy_target,
        force_target=force_target,
        energy_weight=energy_weight,
        force_weight=force_weight,
        hessian_weight=hessian_weight,
    )

    compile_time_s = 0.0
    owned_runner = None
    active_runner = runner
    if active_runner is None and use_compiled:
        from .native_jit import compile_and_load

        if backend == "cpu":
            resolved_backend: typing.Literal["cpu", "cuda"] = "cpu"
        elif backend == "cuda":
            resolved_backend = "cuda"
        else:
            raise ValueError(
                f"execute_hessian_training supports 'cpu' or 'cuda', got {backend!r}"
            )
        t_c = perf_counter()
        owned_runner = compile_and_load(
            plan.program,
            backend=resolved_backend,
            cache_dir=cache_dir,
        )
        compile_time_s = perf_counter() - t_c
        active_runner = owned_runner

    if active_runner is None:
        from .interpreter import execute as interp_execute
    else:
        interp_execute = None

    np_dt = np.dtype(plan.dtype)
    total_loss = 0.0
    grads: dict[str, typing.Any] = {}

    t_exec = perf_counter()
    try:
        for feed in calls:
            if active_runner is not None:
                out = active_runner.run(feed, sym_extents=sym_extents)
            else:
                assert interp_execute is not None
                out = interp_execute(plan.program, feed).outputs
            total_loss += float(np.asarray(out["loss"]).reshape(-1)[0])
            for nm in plan.active_params:
                g_val = np.asarray(out[f"bar_{nm}"], dtype=np_dt)
                if nm not in grads:
                    grads[nm] = np.array(g_val, copy=True)
                else:
                    grads[nm] = grads[nm] + g_val
    finally:
        if owned_runner is not None:
            owned_runner.close()
    exec_time_s = perf_counter() - t_exec

    return LocalHessianExecutionResult(
        loss=total_loss,
        grads=grads,
        selected_path=plan.selected_path,
        reason=plan.reason,
        memory=plan.memory,
        compile_time_s=compile_time_s,
        pack_time_s=pack_time_s,
        exec_time_s=exec_time_s,
        n_calls=len(calls),
    )


__all__ = [
    "DisplacementBlockAnalysis",
    "DisplacementGatherSpec",
    "LocalHessianExecutionResult",
    "LocalHessianMemoryAccounting",
    "LocalHessianTrainingPlan",
    "analyze_local_displacement_structure",
    "build_local_displacement_hessian_training_program",
    "execute_hessian_training",
    "pack_hessian_training_feeds",
    "plan_hessian_training_program",
    "validate_complete_unordered_pair_graph",
]
