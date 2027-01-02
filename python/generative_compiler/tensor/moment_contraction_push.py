"""Pre-AD post-aggregation bilinear moment contraction rewrite.

Identifies cardinality-reducing ``runtime_indexed_scatter_add`` reductions
(e.g. edge axis ``E`` -> node axis ``N``) preceded by a block-sparse or
structurally sparse per-item contraction ``R_e @ Y_e`` where ``Y_e`` is formed
from grouped / weight-shared static-weight linear maps (with optional identity
residual ``c_u * U_e + c_l * L_e``) and optional channel-invariant edge weights
``a_e`` and static per-row scales ``S``::

    Y_e[e, j, c_out] = c_u * U_e[e, j, c_out]
                     + c_l * sum_k U_g[e, b(j), k] * W_g[k, o(j), c_out]
    Z_e[e, i, c_out] = sum_j R_e[e, i, j] * Y_e[e, j, c_out]
    Out_n[n, i, c_out] = scatter_add(S[i] * a_e[e] * Z_e[e, i, c_out], dst_idx)

Using exact compile-time :class:`~generative_compiler.tensor.static_support.StaticSupport`
on ``R_e``, this pass discovers for every weight group ``g`` and output sub-slot
``o`` the exact active output row set ``I_{g,o}`` and combines all weight-shared
replicas ``b in 0..B_g-1`` *before* accumulation into compact receiver-side
moments on ``N``::

    R_w[e, i_loc, b] = a_e[e] * R_e[e, I_{g,o}[i_loc], j_{g,b,o}]
    T_{g,o}[e, i_loc, k] = einsum("eib,ebk->eik", R_w, U_g)
    M_{g,o}[n, i_loc, k] = runtime_indexed_scatter_add(T_{g,o}, dst_idx)
    P_{g,o}[n, i_loc, c_out] = einsum("nik,kc->nic", M_{g,o}, W_{g,o})
                             + c_u * M_{g,o}[n, i_loc, o*C:(o+1)*C]

Running this algebraically exact rewrite **before** reverse-mode AD
(:func:`~generative_compiler.tensor.ad_program.transpose_program`) moves both
the forward linear maps ``M_{g,o} @ W_{g,o}`` and their reverse-mode adjoints
``dP_{g,o} @ W_{g,o}^T`` from the high-cardinality ``E`` axis onto the compact
``N`` axis (eliminating ~50% of edge GEMM FLOPs on sparse multi-channel graphs)
while preserving exact identity residual semantics (without mutating weights)
and full trainability when weights are excluded from static folding.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

from ..opt.linear_map_push import (
    _build_consumers,
    _classify_frozen_static_nodes,
    _eval_frozen_node,
    _generic_index,
    _infer_symbolic_shapes,
    _is_cardinality_reducing_scatter,
    _make_static_weight_input,
    _match_linear_einsum,
    _match_spec,
    _rebuild_and_optimize,
    _unique_indices,
)
from . import ir as tensor_ir
from .dynamic_symbolic import SymDim
from .static_support import StaticSupport, _propagate_support_over_steps
from .types import TensorSpec

if typing.TYPE_CHECKING:
    from .ir import Node
    from .program import Program


@dataclass(frozen=True)
class MomentContractionStats:
    """Summary counts of post-aggregation bilinear moment rewrites."""

    rewritten_scatters: int = 0
    eliminated_edge_gemms: int = 0
    emitted_node_moments: int = 0
    max_eliminated_k: int = 0

    def __add__(self, other: MomentContractionStats) -> MomentContractionStats:
        return MomentContractionStats(
            rewritten_scatters=self.rewritten_scatters + other.rewritten_scatters,
            eliminated_edge_gemms=(
                self.eliminated_edge_gemms + other.eliminated_edge_gemms
            ),
            emitted_node_moments=(
                self.emitted_node_moments + other.emitted_node_moments
            ),
            max_eliminated_k=max(self.max_eliminated_k, other.max_eliminated_k),
        )


@dataclass(frozen=True)
class _LinearGroupSpec:
    """One contiguous slice-partitioned static-weight linear group feeding ``Y_e``."""

    lin_node: Node
    w_node: Node
    w_transposed: bool
    has_unit_batch_w: bool
    coef: Fraction
    u_base: Node
    u_base_rank: int
    u_e_axis: int
    u_j_axis: int
    u_c_axis: int
    j_in_lo: int
    j_in_hi: int
    j_out_lo: int
    j_out_hi: int
    b_rep: int
    r_in: int
    r_out: int
    k_dim: int
    c_in: int
    c_out: int


@dataclass(frozen=True)
class _TrailingScale:
    """Channel-invariant edge weight or E-independent static scale after ``Z_e``."""

    kind: str  # "edge_scalar", "edge_row", or "static"
    src: Node
    # For kind == "static": original broadcast axes onto (E, M, C_out), excluding E=0.
    static_axes: tuple[int, ...] = ()


def _non_unit_axes(shape: tuple[int, ...]) -> list[int]:
    return [ax for ax, ext in enumerate(shape) if ext != 1]


def _is_order_preserving_view(
    nd: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> bool:
    """Return True if ``nd`` is a reshape/transpose/stop_gradient preserving non-unit order."""
    if nd.op in ("reshape", "stop_gradient") and len(nd.inputs) == 1:
        return True
    if nd.op == "transpose" and len(nd.inputs) == 1:
        src = nd.inputs[0]
        src_sh = sym_shapes[src]
        axes = tuple(int(a) for a in nd.attrs["axes"])
        non_unit_in = [
            ax
            for ax, d in enumerate(src_sh)
            if not (d.is_static and int(d.factor) == 1)
        ]
        non_unit_out = [
            ax
            for ax in axes
            if not (src_sh[ax].is_static and int(src_sh[ax].factor) == 1)
        ]
        return non_unit_in == non_unit_out
    return False


def _has_sym(
    nd: Node, sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]], sym: str
) -> bool:
    return any(d.sym == sym for d in sym_shapes[nd])


def _extract_edge_weight_or_static_scale(
    other: Node,
    cur_shape: tuple[int, ...],
    cur_sym_shape: tuple[SymDim, ...],
    e_sym: str,
    m_ext: int,
    c_ext: int,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> _TrailingScale | None:
    """Classify multiplier ``other`` acting on a view of ``(E, M, C_out)``.

    Returns a :class:`_TrailingScale` if ``other`` is either:
      - an ``E``-independent static scale broadcast across axis 0 (``E``), or
      - a channel-invariant edge weight broadcast across ``C_out`` (either
        per-edge scalar ``(E,)`` or per-edge-row ``(E, M)``).
    """
    if other.op != "broadcast" or len(other.inputs) != 1:
        return None
    src = other.inputs[0]
    b_axes = tuple(int(a) for a in other.attrs["axes"])
    # Identify the (E, M, C) axis positions inside ``cur_sym_shape``.
    e_ax = -1
    m_ax = -1
    c_ax = -1
    for ax, d in enumerate(cur_sym_shape):
        if d.sym == e_sym and int(d.factor) == 1 and e_ax < 0:
            e_ax = ax
        elif d.is_static and int(d.factor) == m_ext and e_ax >= 0 and m_ax < 0:
            m_ax = ax
        elif d.is_static and int(d.factor) == c_ext and m_ax >= 0 and c_ax < 0:
            c_ax = ax
    if e_ax < 0 or m_ax < 0 or c_ax < 0:
        return None
    # Verify all other axes of cur_sym_shape are unit-1.
    for ax, d in enumerate(cur_sym_shape):
        if ax not in (e_ax, m_ax, c_ax) and not (d.is_static and int(d.factor) == 1):
            return None

    # Case 1: E-independent static factor (does not reference e_sym at all).
    if e_ax not in b_axes and not _has_sym(src, sym_shapes, e_sym):
        # Map src's kept axes into canonical (M=1, C=2) positions on (N, M, C).
        kept_src_axes: list[int] = []
        mapped_nmc_axes: list[int] = []
        for src_ax, out_ax in enumerate(b_axes):
            if out_ax == m_ax:
                kept_src_axes.append(src_ax)
                mapped_nmc_axes.append(1)
            elif out_ax == c_ax:
                kept_src_axes.append(src_ax)
                mapped_nmc_axes.append(2)
            elif cur_shape[out_ax] == 1:
                continue
            else:
                return None
        # Reshape src to drop unit axes so it cleanly aligns with mapped_nmc_axes.
        src_clean = src
        if len(kept_src_axes) != len(src.spec.indices):
            clean_idx = tuple(src.spec.indices[a] for a in kept_src_axes)
            src_clean = tensor_ir.reshape(src, _unique_indices(clean_idx))
        return _TrailingScale(
            kind="static",
            src=src_clean,
            static_axes=tuple(mapped_nmc_axes),
        )

    # Case 2: Channel-invariant edge weight (e_ax in b_axes, c_ax NOT in b_axes).
    if e_ax in b_axes and c_ax not in b_axes:
        src_sym = sym_shapes[src]
        src_e_ax = b_axes.index(e_ax)
        if src_sym[src_e_ax] != SymDim(e_sym, 1):
            return None
        if m_ax not in b_axes:
            # Pure scalar per edge (E, ...unit...).
            if all(
                ax == src_e_ax or (d.is_static and int(d.factor) == 1)
                for ax, d in enumerate(src_sym)
            ):
                e_idx = src.spec.indices[src_e_ax]
                a_1d = (
                    src
                    if len(src.spec.indices) == 1
                    else tensor_ir.reshape(src, (e_idx,))
                )
                return _TrailingScale(kind="edge_scalar", src=a_1d)
            return None
        # Per-edge-row weight (E, M).
        src_m_ax = b_axes.index(m_ax)
        if src_sym[src_m_ax] != SymDim(None, m_ext):
            return None
        if all(
            ax in (src_e_ax, src_m_ax) or (d.is_static and int(d.factor) == 1)
            for ax, d in enumerate(src_sym)
        ):
            if src_e_ax < src_m_ax:
                em_idx = _unique_indices(
                    (src.spec.indices[src_e_ax], src.spec.indices[src_m_ax])
                )
                a_2d = (
                    src
                    if len(src.spec.indices) == 2
                    else tensor_ir.reshape(src, em_idx)
                )
            else:
                me_idx = _unique_indices(
                    (src.spec.indices[src_m_ax], src.spec.indices[src_e_ax])
                )
                a_me = (
                    src
                    if len(src.spec.indices) == 2
                    else tensor_ir.reshape(src, me_idx)
                )
                a_2d = tensor_ir.transpose(a_me, (1, 0))
            return _TrailingScale(kind="edge_row", src=a_2d)

    return None


def _match_sparse_edge_matmul(
    nd: Node,
    e_sym: str,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> tuple[Node, Node, int, int, int, Fraction] | None:
    """Match ``Z_e[e, i, c] = sum_j R_e[e, i, j] * Y_e[e, j, c]`` on leading ``e_sym``."""
    if nd.op != "einsum" or len(nd.inputs) != 2 or nd.spec.dtype != "float32":
        return None
    out_sh = sym_shapes[nd]
    if (
        len(out_sh) != 3
        or out_sh[0] != SymDim(e_sym, 1)
        or not out_sh[1].is_static
        or not out_sh[2].is_static
    ):
        return None
    labels = tuple(tuple(l_op) for l_op in nd.attrs["labels"])
    out_lbls = tuple(nd.attrs["output"])
    if len(out_lbls) != 3 or len(labels[0]) != 3 or len(labels[1]) != 3:
        return None
    e_lbl, i_lbl, c_lbl = out_lbls
    a_nd, b_nd = nd.inputs
    a_lbls, b_lbls = labels[0], labels[1]
    coef = Fraction(*nd.attrs["coefficient"])

    # Try (R=a, Y=b) and (R=b, Y=a).
    for r_nd, r_l, y_nd, y_l in (
        (a_nd, a_lbls, b_nd, b_lbls),
        (b_nd, b_lbls, a_nd, a_lbls),
    ):
        if (
            r_l[0] == e_lbl
            and r_l[1] == i_lbl
            and y_l[0] == e_lbl
            and y_l[2] == c_lbl
            and r_l[2] == y_l[1]
            and r_l[2] not in out_lbls
        ):
            r_sh = sym_shapes[r_nd]
            y_sh = sym_shapes[y_nd]
            if (
                r_sh[0] == SymDim(e_sym, 1)
                and y_sh[0] == SymDim(e_sym, 1)
                and r_sh[1].is_static
                and r_sh[2].is_static
                and y_sh[1].is_static
                and y_sh[2].is_static
            ):
                m_ext = int(r_sh[1].factor)
                j_ext = int(r_sh[2].factor)
                c_ext = int(y_sh[2].factor)
                if m_ext >= 2 and j_ext >= 2 and c_ext >= 16:
                    return r_nd, y_nd, m_ext, j_ext, c_ext, coef
    return None


def _unwrap_to_ejc_view(
    nd: Node,
    e_sym: str,
    j_ext: int,
    c_ext: int,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    consumers: typing.Mapping[Node, list[Node]],
    out_set: set[Node],
) -> tuple[Node, int, int, int] | None:
    """Unwrap single-use order-preserving views on ``(E, J, C)`` to ``(root, e_ax, j_ax, c_ax)``.

    Allows leading unit-1 axes (e.g. ``(1, E, J, C)``) and intermediate
    unit-1 axes inserted by transpose/reshape.
    """
    cur = nd
    for _ in range(8):
        if cur.op in ("reshape", "transpose", "stop_gradient") and len(cur.inputs) == 1:
            if not _is_order_preserving_view(cur, sym_shapes):
                break
            src = cur.inputs[0]
            if src in out_set or len(consumers[src]) != 1:
                # Stop at multi-use node (e.g. residual add / concat), checking if it already has (E, J, C).
                cur = src
                break
            cur = src
            continue
        break

    sh = sym_shapes[cur]
    e_ax = -1
    j_ax = -1
    c_ax = -1
    for ax, d in enumerate(sh):
        if d.sym == e_sym and int(d.factor) == 1 and e_ax < 0:
            e_ax = ax
        elif d.is_static and int(d.factor) == j_ext and e_ax >= 0 and j_ax < 0:
            j_ax = ax
        elif d.is_static and int(d.factor) == c_ext and j_ax >= 0 and c_ax < 0:
            c_ax = ax
        elif d.is_static and int(d.factor) == 1:
            continue
        else:
            return None
    if e_ax < 0 or j_ax < 0 or c_ax < 0:
        return None
    return cur, e_ax, j_ax, c_ax


def _match_single_linear_group(
    grp_nd: Node,
    *,
    e_sym: str,
    e_ax: int,
    j_ax: int,
    c_ax: int,
    j_out_lo: int,
    j_out_hi: int,
    c_out: int,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    consumers: typing.Mapping[Node, list[Node]],
    out_set: set[Node],
) -> _LinearGroupSpec | None:
    """Match one group ``(..., E, J_g_out, C_out)`` produced by a static-weight linear einsum."""
    # Unwrap single-use reshape/transpose from group output to the linear einsum.
    cur = grp_nd
    for _ in range(4):
        if cur.op == "einsum":
            break
        if cur in out_set or len(consumers[cur]) != 1:
            return None
        if cur.op in ("reshape", "transpose", "stop_gradient") and len(cur.inputs) == 1:
            if not _is_order_preserving_view(cur, sym_shapes):
                return None
            cur = cur.inputs[0]
            continue
        return None
    if cur.op != "einsum" or cur in out_set or len(consumers[cur]) != 1:
        return None

    lin = _match_linear_einsum(cur, sym_shapes)
    if lin is None:
        return None
    if lin.has_batch and lin.batch_ext != 1:
        return None
    row_dim = sym_shapes[cur][lin.row_axis_out]
    if row_dim.sym != e_sym or int(row_dim.factor) < 1:
        return None
    b_rep = int(row_dim.factor)
    j_g_out = j_out_hi - j_out_lo
    if j_g_out <= 0 or (j_g_out % b_rep) != 0:
        return None
    r_out = j_g_out // b_rep
    if lin.c_ext != r_out * c_out:
        return None
    # Verify X axis ordering aligns row_axis_x before k_axis_x (standard row-major).
    if lin.row_axis_x > lin.k_axis_x:
        return None

    # Trace lin.x_node back through single-use reshape to a slice of U_base (or U_base directly).
    x_cur = lin.x_node
    for _ in range(4):
        if x_cur.op == "slice":
            break
        if x_cur.op in ("reshape", "stop_gradient") and len(x_cur.inputs) == 1:
            src = x_cur.inputs[0]
            if src.op == "slice":
                x_cur = src
                break
            if len(sym_shapes[src]) >= 3:
                x_cur = src
                break
            x_cur = src
            continue
        break

    if x_cur.op == "slice" and len(x_cur.inputs) == 1:
        u_base = x_cur.inputs[0]
        ranges = tuple((int(lo), int(hi)) for lo, hi in x_cur.attrs["ranges"])
        u_sh = sym_shapes[u_base]
        # Locate (e_ax_u, j_ax_u, c_ax_u) on u_base.
        e_ax_u = -1
        j_ax_u = -1
        c_ax_u = -1
        for ax, d in enumerate(u_sh):
            if d.sym == e_sym and int(d.factor) == 1 and e_ax_u < 0:
                e_ax_u = ax
            elif e_ax_u >= 0 and j_ax_u < 0 and d.is_static:
                if ax == len(u_sh) - 1:
                    return None
                if int(d.factor) == 1 and ranges[ax] == (0, 1):
                    continue
                j_ax_u = ax
            elif j_ax_u >= 0 and c_ax_u < 0 and d.is_static:
                c_ax_u = ax
            elif d.is_static and int(d.factor) == 1:
                continue
            else:
                return None
        if e_ax_u < 0 or j_ax_u < 0 or c_ax_u < 0:
            return None
        # Only j_ax_u may be non-trivially sliced.
        for ax, (lo, hi) in enumerate(ranges):
            full_ext = int(u_base.spec.shape[ax])
            if ax != j_ax_u and (lo != 0 or hi != full_ext):
                return None
        j_in_lo, j_in_hi = ranges[j_ax_u]
        j_g_in = j_in_hi - j_in_lo
        c_in = int(u_sh[c_ax_u].factor)
    else:
        u_base = x_cur
        u_sh = sym_shapes[u_base]
        e_ax_u = -1
        j_ax_u = -1
        c_ax_u = -1
        for ax, d in enumerate(u_sh):
            if d.sym == e_sym and int(d.factor) == 1 and e_ax_u < 0:
                e_ax_u = ax
            elif e_ax_u >= 0 and j_ax_u < 0 and d.is_static:
                if ax == len(u_sh) - 1:
                    return None
                if int(d.factor) == 1:
                    continue
                j_ax_u = ax
            elif j_ax_u >= 0 and c_ax_u < 0 and d.is_static:
                c_ax_u = ax
            elif d.is_static and int(d.factor) == 1:
                continue
            else:
                return None
        if e_ax_u < 0 or j_ax_u < 0 or c_ax_u < 0:
            return None
        j_in_lo = 0
        j_in_hi = int(u_sh[j_ax_u].factor)
        j_g_in = j_in_hi
        c_in = int(u_sh[c_ax_u].factor)

    if j_g_in <= 0 or (j_g_in % b_rep) != 0:
        return None
    r_in = j_g_in // b_rep
    if lin.k_ext != r_in * c_in:
        return None
    if lin.k_ext < 16 or c_in < 16:
        return None

    return _LinearGroupSpec(
        lin_node=cur,
        w_node=lin.w_node,
        w_transposed=lin.w_transposed,
        has_unit_batch_w=lin.has_batch,
        coef=lin.coef,
        u_base=u_base,
        u_base_rank=len(sym_shapes[u_base]),
        u_e_axis=e_ax_u,
        u_j_axis=j_ax_u,
        u_c_axis=c_ax_u,
        j_in_lo=j_in_lo,
        j_in_hi=j_in_hi,
        j_out_lo=j_out_lo,
        j_out_hi=j_out_hi,
        b_rep=b_rep,
        r_in=r_in,
        r_out=r_out,
        k_dim=lin.k_ext,
        c_in=c_in,
        c_out=c_out,
    )


def _match_grouped_linear_block(
    l_nd: Node,
    *,
    e_sym: str,
    e_ax: int,
    j_ax: int,
    c_ax: int,
    j_ext: int,
    c_out: int,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    consumers: typing.Mapping[Node, list[Node]],
    out_set: set[Node],
) -> list[_LinearGroupSpec] | None:
    """Match ``L_e: (..., E, J_out, C_out)`` as 1 or more concatenated linear groups."""
    if l_nd in out_set or len(consumers[l_nd]) != 1:
        return None

    if l_nd.op == "concat" and int(l_nd.attrs["axis"]) == j_ax:
        raw_parts = list(l_nd.inputs)
    else:
        raw_parts = [l_nd]

    groups: list[_LinearGroupSpec] = []
    j_cursor = 0
    for part in raw_parts:
        part_sh = sym_shapes[part]
        if len(part_sh) != len(sym_shapes[l_nd]) or not part_sh[j_ax].is_static:
            return None
        j_part = int(part_sh[j_ax].factor)
        g = _match_single_linear_group(
            part,
            e_sym=e_sym,
            e_ax=e_ax,
            j_ax=j_ax,
            c_ax=c_ax,
            j_out_lo=j_cursor,
            j_out_hi=j_cursor + j_part,
            c_out=c_out,
            sym_shapes=sym_shapes,
            consumers=consumers,
            out_set=out_set,
        )
        if g is None:
            return None
        groups.append(g)
        j_cursor += j_part

    if j_cursor != j_ext or not groups:
        return None
    # All groups must share the same U_base tensor and channel width.
    u0 = groups[0].u_base
    if any(g.u_base != u0 for g in groups):
        return None
    return groups


def _compute_program_support_map(
    program: Program,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    *,
    max_static_elems: int = 4096,
) -> dict[Node, StaticSupport]:
    """Run :func:`_propagate_support_over_steps` directly on a primal ``Program``."""
    nodes = program.nodes
    if not nodes:
        return {}
    node_to_id = {nd: i for i, nd in enumerate(nodes)}
    step_inputs = [tuple(node_to_id[c] for c in nd.inputs) for nd in nodes]
    sym_list = [sym_shapes[nd] for nd in nodes]
    dep_rt = [False] * len(nodes)
    for i, nd in enumerate(nodes):
        if nd.op == "input":
            dep_rt[i] = True
        else:
            dep_rt[i] = any(dep_rt[c] for c in step_inputs[i])
    raw_map, _, _ = _propagate_support_over_steps(
        nodes,
        step_inputs,
        sym_list,
        dep_rt,
        {},
        max_static_elems=max_static_elems,
    )
    return {nodes[i]: sup for i, sup in raw_map.items()}


def _build_weight_slice_2d(
    g: _LinearGroupSpec,
    o_slot: int,
    *,
    allow_weight_folding: bool,
    frozen_nodes: set[Node],
    weight_feeds: typing.Mapping[str, typing.Any],
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
    eval_cache: dict[Node, typing.Any],
) -> tuple[Node, bool]:
    """Return ``(W_go_2d, is_transposed)`` of shape ``(K_g, C_out)`` or ``(C_out, K_g)``."""
    c_lo = o_slot * g.c_out
    c_hi = c_lo + g.c_out
    dtype = g.w_node.spec.dtype

    if allow_weight_folding and g.w_node in frozen_nodes:
        import numpy as np  # noqa: TID251

        arr = _eval_frozen_node(g.w_node, weight_feeds, eval_cache)
        if g.has_unit_batch_w:
            arr = arr.reshape(arr.shape[1], arr.shape[2])
        if g.w_transposed:
            arr = arr.T
        sub = np.ascontiguousarray(arr[:, c_lo:c_hi])
        w_nd = _make_static_weight_input(
            sub,
            (_generic_index(g.k_dim, "k"), _generic_index(g.c_out, "c")),
            dtype,
            feeds_out,
            used_names,
            "w_mom",
        )
        return w_nd, False

    # Trainable / non-folded path: slice W_g directly in TensorIR (preserves parameter identity).
    w_2d = g.w_node
    if g.has_unit_batch_w:
        w_2d = tensor_ir.reshape(w_2d, _unique_indices(w_2d.spec.indices[1:]))
    if g.r_out == 1:
        return w_2d, g.w_transposed
    if g.w_transposed:
        w_sub = tensor_ir.slice_tensor(w_2d, ((c_lo, c_hi), (0, g.k_dim)))
    else:
        w_sub = tensor_ir.slice_tensor(w_2d, ((0, g.k_dim), (c_lo, c_hi)))
    return w_sub, g.w_transposed


def _assemble_output_rows(
    m_ext: int,
    n_idx: typing.Any,
    c_idx: typing.Any,
    dtype: str,
    contributions: list[tuple[tuple[int, ...], Node]],
) -> Node:
    """Assemble per-subblock ``(N, m_go, C_out)`` tensors onto ``(N, M, C_out)``."""
    # Map each output row i -> list of (contrib_idx, local_pos) pairs.
    row_terms: list[list[tuple[int, int]]] = [[] for _ in range(m_ext)]
    for c_i, (rows, _p_nd) in enumerate(contributions):
        for loc, r in enumerate(rows):
            row_terms[r].append((c_i, loc))

    # Group adjacent rows that come from identical contributors at contiguous local offsets.
    spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    r = 0
    while r < m_ext:
        sig0 = row_terms[r]
        r_end = r + 1
        while r_end < m_ext:
            sig_n = row_terms[r_end]
            if len(sig_n) != len(sig0):
                break
            if all(
                c_n == c_0 and loc_n == loc_0 + (r_end - r)
                for (c_0, loc_0), (c_n, loc_n) in zip(sig0, sig_n, strict=True)
            ):
                r_end += 1
            else:
                break
        spans.append((r, r_end, sig0))
        r = r_end

    n_ext = int(n_idx.extent)
    c_ext = int(c_idx.extent)
    span_nodes: list[Node] = []
    for r_lo, r_hi, sig0 in spans:
        span_len = r_hi - r_lo
        if not sig0:
            zero_c = tensor_ir.constant(
                Fraction(0), TensorSpec(dtype=dtype, role="constant")
            )
            span_idx = _unique_indices((n_idx, _generic_index(span_len, "m"), c_idx))
            span_nodes.append(tensor_ir.broadcast(zero_c, span_idx, ()))
            continue
        term_nodes: list[Node] = []
        for c_i, loc0 in sig0:
            rows_ci, p_nd = contributions[c_i]
            if loc0 == 0 and span_len == len(rows_ci):
                term_nodes.append(p_nd)
            else:
                sl = tensor_ir.slice_tensor(
                    p_nd, ((0, n_ext), (loc0, loc0 + span_len), (0, c_ext))
                )
                term_nodes.append(sl)
        acc = term_nodes[0]
        for extra in term_nodes[1:]:
            rhs = (
                tensor_ir.reshape(extra, acc.spec.indices)
                if extra.spec.indices != acc.spec.indices
                else extra
            )
            acc = tensor_ir.add(acc, rhs)
        span_nodes.append(acc)

    if len(span_nodes) == 1:
        return span_nodes[0]
    # Align N and C index domains across spans before concat on axis 1.
    aligned: list[Node] = []
    for sp in span_nodes:
        s_len = int(sp.spec.shape[1])
        tgt_idx = _unique_indices((n_idx, _generic_index(s_len, "m"), c_idx))
        sp_aligned = (
            tensor_ir.reshape(sp, tgt_idx) if sp.spec.indices != tgt_idx else sp
        )
        aligned.append(sp_aligned)
    return tensor_ir.concat(tuple(aligned), 1, _generic_index(m_ext, "m"))


def push_post_aggregation_moment_contractions(
    program: Program,
    weight_feeds: typing.Mapping[str, typing.Any],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]]
    | None = None,
    symbol_order: typing.Sequence[str] = (),
    index_target_symbols: typing.Mapping[str, str] | None = None,
    exclude_names: typing.Iterable[str] = (),
    allow_weight_folding: bool = True,
    max_moment_floats_per_node: int = 16384,
) -> tuple[Program, dict[str, typing.Any], MomentContractionStats]:
    """Push grouped static-weight linear maps past sparse ``R_e`` + ``scatter_add``.

    Rewrites cardinality-reducing ``scatter_add(a_e * R_e @ (c_u*U_e + c_l*L(U_e)))``
    into compact receiver moments ``M_{g,o}`` accumulated over active sparse rows
    of ``R_e`` followed by ``N``-axis linear maps ``M_{g,o} @ W_{g,o}`` (plus
    sliced identity residual when ``c_u != 0``).

    Returns ``(rewritten_program, updated_weight_feeds, stats)``.
    """
    sym_shapes, has_sym = _infer_symbolic_shapes(
        program, dynamic_axes, symbol_order, index_target_symbols
    )
    if not has_sym:
        return program, dict(weight_feeds), MomentContractionStats()

    cur_feeds: dict[str, typing.Any] = dict(weight_feeds)
    excluded = frozenset(exclude_names)
    consumers = _build_consumers(program)
    out_set = set(program.outputs.values())
    frozen_nodes = (
        _classify_frozen_static_nodes(program, cur_feeds, excluded, sym_shapes)
        if allow_weight_folding
        else set()
    )
    used_names = (
        set(cur_feeds.keys())
        | set(excluded)
        | {nd.attrs["name"] for nd in program.nodes if nd.op == "input"}
    )
    eval_cache: dict[Node, typing.Any] = {}

    # Quick pre-check: only run StaticSupport propagation if there is at least
    # one cardinality-reducing scatter_add on float32.
    cand_scatters = [
        nd
        for nd in program.nodes
        if nd.op == "runtime_indexed_scatter_add"
        and nd.spec.dtype == "float32"
        and _is_cardinality_reducing_scatter(
            nd, sym_shapes, has_sym, index_target_symbols
        )
    ]
    if not cand_scatters:
        return program, cur_feeds, MomentContractionStats()

    support_map = _compute_program_support_map(program, sym_shapes)
    repl: dict[Node, Node] = {}
    stats = MomentContractionStats()

    for sc in cand_scatters:
        payload = sc.inputs[0]
        dst_idx = sc.inputs[1]
        p_sh = sym_shapes[payload]
        if not p_sh or p_sh[0].sym is None or int(p_sh[0].factor) != 1:
            continue
        e_sym = p_sh[0].sym

        # Trace upstream from payload through single-use views and scales to Z_e = R_e @ Y_e.
        scales: list[_TrailingScale] = []
        cur = payload
        z_match: tuple[Node, Node, int, int, int, Fraction] | None = None
        # First locate the target Z_e by walking up single-use view/multiply chains.
        chain_nodes: list[Node] = []
        z_node: Node | None = None
        for _ in range(12):
            if cur in out_set or len(consumers[cur]) != 1:
                break
            m_cand = _match_sparse_edge_matmul(cur, e_sym, sym_shapes)
            if m_cand is not None:
                z_match = m_cand
                z_node = cur
                break
            if (
                cur.op in ("reshape", "transpose", "stop_gradient")
                and len(cur.inputs) == 1
            ):
                if not _is_order_preserving_view(cur, sym_shapes):
                    break
                chain_nodes.append(cur)
                cur = cur.inputs[0]
                continue
            if cur.op == "multiply" and len(cur.inputs) == 2:
                # Follow whichever operand carries the downstream Z_e (non-broadcast or has higher static product).
                a_in, b_in = cur.inputs
                if a_in == b_in:
                    break
                # Pick the non-broadcast operand as the main data trunk.
                if b_in.op == "broadcast" and a_in.op != "broadcast":
                    main_in, side_in = a_in, b_in
                elif a_in.op == "broadcast" and b_in.op != "broadcast":
                    main_in, side_in = b_in, a_in
                else:
                    break
                chain_nodes.append(cur)
                cur = main_in
                continue
            break

        if z_match is None or z_node is None:
            continue
        r_nd, y_nd, m_ext, j_out_ext, c_out, z_coef = z_match

        # Validate every multiply in chain_nodes now that (m_ext, c_out) are known.
        scales_ok = True
        for ch_nd in chain_nodes:
            if ch_nd.op != "multiply":
                continue
            a_in, b_in = ch_nd.inputs
            side_in = (
                b_in if b_in.op == "broadcast" and a_in.op != "broadcast" else a_in
            )
            ts = _extract_edge_weight_or_static_scale(
                side_in,
                tuple(int(d) for d in ch_nd.spec.shape),
                sym_shapes[ch_nd],
                e_sym,
                m_ext,
                c_out,
                sym_shapes,
            )
            if ts is None:
                scales_ok = False
                break
            scales.append(ts)
        if not scales_ok:
            continue

        # Check StaticSupport on R_e.
        r_sup = support_map.get(r_nd)
        if r_sup is None or len(r_sup.entries) != m_ext * j_out_ext:
            continue
        r_grid = r_sup.grid_2d(m_ext, j_out_ext)
        row_nnz = [
            sum(
                1
                for j in range(j_out_ext)
                if (e_ij := r_grid[i][j]) is None or not e_ij.is_zero
            )
            for i in range(m_ext)
        ]
        if max(row_nnz) >= j_out_ext or sum(row_nnz) == 0:
            continue

        # Unwrap Y_e to canonical (..., E, J_out, C_out).
        if y_nd in out_set or len(consumers[y_nd]) != 1:
            continue
        y_info = _unwrap_to_ejc_view(
            y_nd, e_sym, j_out_ext, c_out, sym_shapes, consumers, out_set
        )
        if y_info is None:
            continue
        y_root, y_e_ax, y_j_ax, y_c_ax = y_info

        # Match optional identity residual Y_root = c_u * U_raw + c_l * L_raw.
        groups: list[_LinearGroupSpec] | None = None
        c_u = Fraction(0)
        c_l = Fraction(1)
        if y_root.op == "add" and len(y_root.inputs) == 2:
            if y_root in out_set or len(consumers[y_root]) != 1:
                continue
            coefs = tuple(Fraction(*c) for c in y_root.attrs["coefficients"])
            for idx_u, idx_l in ((0, 1), (1, 0)):
                cand_u = y_root.inputs[idx_u]
                cand_l = y_root.inputs[idx_l]
                cand_groups = _match_grouped_linear_block(
                    cand_l,
                    e_sym=e_sym,
                    e_ax=y_e_ax,
                    j_ax=y_j_ax,
                    c_ax=y_c_ax,
                    j_ext=j_out_ext,
                    c_out=c_out,
                    sym_shapes=sym_shapes,
                    consumers=consumers,
                    out_set=out_set,
                )
                # Verify residual alignment: U_base slots map 1-to-1 to output slots.
                if (
                    cand_groups is not None
                    and cand_groups[0].u_base == cand_u
                    and all(
                        g.c_in == g.c_out
                        and g.r_in == g.r_out
                        and g.j_in_lo == g.j_out_lo
                        and g.j_in_hi == g.j_out_hi
                        for g in cand_groups
                    )
                ):
                    groups = cand_groups
                    c_u = coefs[idx_u]
                    c_l = coefs[idx_l]
                    break
        else:
            groups = _match_grouped_linear_block(
                y_root,
                e_sym=e_sym,
                e_ax=y_e_ax,
                j_ax=y_j_ax,
                c_ax=y_c_ax,
                j_ext=j_out_ext,
                c_out=c_out,
                sym_shapes=sym_shapes,
                consumers=consumers,
                out_set=out_set,
            )

        if not groups:
            continue

        # Compute per-(group, o_slot) active rows and check FLOP / moment budgets.
        subblocks: list[
            tuple[_LinearGroupSpec, int, tuple[int, ...], tuple[int, ...]]
        ] = []
        total_moment_floats = 0
        new_node_fmas = 0
        orig_edge_fmas = sum(g.b_rep * g.k_dim * g.r_out * g.c_out for g in groups)
        for g in groups:
            for o_slot in range(g.r_out):
                cols = tuple(g.j_out_lo + b * g.r_out + o_slot for b in range(g.b_rep))
                active_rows = tuple(
                    i
                    for i in range(m_ext)
                    if any(
                        (e_ij := r_grid[i][j]) is None or not e_ij.is_zero for j in cols
                    )
                )
                if not active_rows:
                    continue
                subblocks.append((g, o_slot, active_rows, cols))
                total_moment_floats += len(active_rows) * g.k_dim
                new_node_fmas += len(active_rows) * g.k_dim * g.c_out

        if not subblocks:
            continue
        if orig_edge_fmas < 1024:
            continue
        if total_moment_floats > max_moment_floats_per_node:
            continue
        if new_node_fmas > 8 * orig_edge_fmas:
            continue

        # Combine edge scalar/row weights into canonical edge_scalar (E,) and/or edge_row (E, M).
        edge_scalar: Node | None = None
        edge_row: Node | None = None
        static_scales: list[_TrailingScale] = []
        for ts in scales:
            if ts.kind == "edge_scalar":
                edge_scalar = (
                    ts.src
                    if edge_scalar is None
                    else tensor_ir.multiply(
                        edge_scalar, _match_spec(ts.src, edge_scalar.spec.indices)
                    )
                )
            elif ts.kind == "edge_row":
                edge_row = (
                    ts.src
                    if edge_row is None
                    else tensor_ir.multiply(
                        edge_row, _match_spec(ts.src, edge_row.spec.indices)
                    )
                )
            else:
                static_scales.append(ts)

        # Canonicalize U_base -> 3D (E, J_in_tot, C_in).
        u_base = groups[0].u_base
        u_e_ax = groups[0].u_e_axis
        u_j_ax = groups[0].u_j_axis
        u_c_ax = groups[0].u_c_axis
        u_3d_idx = _unique_indices(
            (
                u_base.spec.indices[u_e_ax],
                u_base.spec.indices[u_j_ax],
                u_base.spec.indices[u_c_ax],
            )
        )
        u_3d = (
            u_base
            if len(u_base.spec.indices) == 3
            else tensor_ir.reshape(u_base, u_3d_idx)
        )
        e_ext_val = int(u_3d.spec.shape[0])
        c_in_val = int(u_3d.spec.shape[2])

        # Build U_g: (E, B_g, K_g) per group.
        u_g_nodes: dict[int, Node] = {}
        for g_idx, g in enumerate(groups):
            if g.j_in_lo == 0 and g.j_in_hi == int(u_3d.spec.shape[1]):
                u_sl = u_3d
            else:
                u_sl = tensor_ir.slice_tensor(
                    u_3d, ((0, e_ext_val), (g.j_in_lo, g.j_in_hi), (0, c_in_val))
                )
            u_g_idx = _unique_indices(
                (
                    u_3d.spec.indices[0],
                    _generic_index(g.b_rep, "b"),
                    _generic_index(g.k_dim, "k"),
                )
            )
            u_g_nodes[g_idx] = tensor_ir.reshape(u_sl, u_g_idx)

        group_id_by_obj = {id(g): idx for idx, g in enumerate(groups)}
        n_idx = sc.spec.indices[0]
        n_ext_val = int(n_idx.extent)
        c_out_idx = _generic_index(c_out, "c")
        e_idx = r_nd.spec.indices[0]

        contributions: list[tuple[tuple[int, ...], Node]] = []
        # Group subblocks by their shared weight group g so each group emits ONE
        # packed (E, M_g_tot, B_g) weighting tensor, ONE (E, M_g_tot, K_g) moment
        # contraction, and ONE (N, M_g_tot, K_g) receiver scatter_add (preventing
        # downstream rematerialization from splitting sibling backward passes).
        subs_by_group: dict[
            int, list[tuple[int, tuple[int, ...], tuple[int, ...]]]
        ] = {}
        for g, o_slot, active_rows, cols in subblocks:
            subs_by_group.setdefault(group_id_by_obj[id(g)], []).append(
                (o_slot, active_rows, cols)
            )

        n_emitted_moments = 0
        for g_idx, g_subs in subs_by_group.items():
            g = groups[g_idx]
            u_g = u_g_nodes[g_idx]
            b_rep = g.b_rep
            b_sub_idx = _generic_index(b_rep, "b")

            r_w_parts: list[Node] = []
            m_g_tot = 0
            for _o_slot, active_rows, cols in g_subs:
                m_go = len(active_rows)
                m_g_tot += m_go
                i_sub_idx = _generic_index(m_go, "i")
                all_const_one = all(
                    (e_ij := r_grid[i][j]) is not None and e_ij.is_one
                    for i in active_rows
                    for j in cols
                )
                r_w_idx = _unique_indices((e_idx, i_sub_idx, b_sub_idx))
                if all_const_one and edge_row is None and edge_scalar is not None:
                    r_w = tensor_ir.broadcast(edge_scalar, r_w_idx, (0,))
                else:
                    if all_const_one:
                        one_c = tensor_ir.constant(
                            Fraction(1), TensorSpec(dtype="float32", role="constant")
                        )
                        r_go = tensor_ir.broadcast(one_c, r_w_idx, ())
                    else:
                        r_rows = tensor_ir.gather(r_nd, axis=1, positions=active_rows)
                        r_go = tensor_ir.gather(r_rows, axis=2, positions=cols)
                        if r_go.spec.indices != r_w_idx:
                            r_go = tensor_ir.reshape(r_go, r_w_idx)
                    r_w = r_go
                    if edge_scalar is not None:
                        es_b = tensor_ir.broadcast(edge_scalar, r_w.spec.indices, (0,))
                        r_w = tensor_ir.multiply(r_w, es_b)
                    if edge_row is not None:
                        er_rows = tensor_ir.gather(
                            edge_row, axis=1, positions=active_rows
                        )
                        er_b = tensor_ir.broadcast(er_rows, r_w.spec.indices, (0, 1))
                        r_w = tensor_ir.multiply(r_w, er_b)
                r_w_parts.append(r_w)

            if len(r_w_parts) == 1:
                r_w_g = r_w_parts[0]
            else:
                r_w_aligned: list[Node] = []
                for rp in r_w_parts:
                    rp_m = int(rp.spec.shape[1])
                    rp_idx = _unique_indices(
                        (e_idx, _generic_index(rp_m, "i"), b_sub_idx)
                    )
                    r_w_aligned.append(
                        tensor_ir.reshape(rp, rp_idx)
                        if rp.spec.indices != rp_idx
                        else rp
                    )
                r_w_g = tensor_ir.concat(
                    tuple(r_w_aligned), 1, _generic_index(m_g_tot, "i")
                )

            # Single packed bilinear moment T_g: (E, M_g_tot, K_g) -> M_g: (N, M_g_tot, K_g).
            t_g = tensor_ir.einsum("eib,ebk->eik", r_w_g, u_g)
            m_g_idx = _unique_indices((n_idx, t_g.spec.indices[1], t_g.spec.indices[2]))
            m_g_nd = tensor_ir.runtime_indexed_scatter_add(
                t_g, ((0, dst_idx),), m_g_idx
            )
            n_emitted_moments += 1

            row_cursor = 0
            for o_slot, active_rows, _cols in g_subs:
                m_go = len(active_rows)
                if len(g_subs) == 1:
                    m_go_nd = m_g_nd
                else:
                    m_go_nd = tensor_ir.slice_tensor(
                        m_g_nd,
                        (
                            (0, n_ext_val),
                            (row_cursor, row_cursor + m_go),
                            (0, g.k_dim),
                        ),
                    )
                row_cursor += m_go

                # Post-aggregation N-axis linear map: P_go = M_go @ W_go.
                w_go, w_go_t = _build_weight_slice_2d(
                    g,
                    o_slot,
                    allow_weight_folding=allow_weight_folding,
                    frozen_nodes=frozen_nodes,
                    weight_feeds=cur_feeds,
                    feeds_out=cur_feeds,
                    used_names=used_names,
                    eval_cache=eval_cache,
                )
                eff_coef = c_l * g.coef * z_coef
                eq = "nik,ck->nic" if w_go_t else "nik,kc->nic"
                p_go = tensor_ir.einsum(eq, m_go_nd, w_go, coefficient=eff_coef)

                # Exact sliced identity residual on N (no weight mutation, works for frozen & trainable).
                if c_u != 0:
                    res_sl = tensor_ir.slice_tensor(
                        m_go_nd,
                        (
                            (0, n_ext_val),
                            (0, m_go),
                            (o_slot * g.c_in, (o_slot + 1) * g.c_in),
                        ),
                    )
                    if res_sl.spec.indices != p_go.spec.indices:
                        res_sl = tensor_ir.reshape(res_sl, p_go.spec.indices)
                    p_go = tensor_ir.add(
                        p_go, res_sl, coefficients=(Fraction(1), c_u * z_coef)
                    )

                contributions.append((active_rows, p_go))

        out_nmc = _assemble_output_rows(
            m_ext, n_idx, c_out_idx, sc.spec.dtype, contributions
        )

        # Re-apply E-independent static scales on (N, M, C_out).
        for ts in static_scales:
            s_b = tensor_ir.broadcast(ts.src, out_nmc.spec.indices, ts.static_axes)
            out_nmc = tensor_ir.multiply(out_nmc, s_b)

        # Reshape/match back to exact scatter_add output TensorSpec.
        if math.prod(int(d) for d in out_nmc.spec.shape) != math.prod(
            int(d) for d in sc.spec.shape
        ):
            continue
        out_final = _match_spec(out_nmc, sc.spec.indices)
        repl[sc] = out_final
        stats = stats + MomentContractionStats(
            rewritten_scatters=1,
            eliminated_edge_gemms=len(groups),
            emitted_node_moments=n_emitted_moments,
            max_eliminated_k=max((g.k_dim for g in groups), default=0),
        )

    if not repl:
        return program, cur_feeds, stats

    new_prog, new_feeds = _rebuild_and_optimize(program, repl, cur_feeds, excluded)
    return new_prog, new_feeds, stats
