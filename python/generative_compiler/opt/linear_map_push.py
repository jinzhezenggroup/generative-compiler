"""Pre-AD TensorIR linear-map pushing and algebraic contraction rewrites.

This module implements a model-agnostic, algebraically exact set of pre-AD
TensorIR transformations that amortize static-weight linear maps across
many-to-one index reductions/gathers and eliminate redundant intermediate
linear projections before reverse-mode automatic differentiation:

1. **Scatter-linear push**: Pushes a static-weight linear map ``einsum``
   downstream across a single-use linear chain (shape-preserving views,
   orthogonal broadcasts, and channel-invariant dynamic scalings) and past
   ``runtime_indexed_scatter_add`` when the scatter reduces a higher-cardinality
   dynamic domain (e.g. edges ``E``) to a lower-cardinality domain (e.g. nodes
   ``N``). Preserves weight identity so trainable parameters work seamlessly.
2. **Gather-linear push**: Pulls a static-weight linear map ``einsum`` upstream
   across ``runtime_indexed_select`` from a higher-cardinality domain to a
   lower-cardinality domain whenever the FLOP amortization dominates gather
   bandwidth. Preserves weight identity for trainable parameters.
3. **Identity-residual static linear folding**: Folds frozen static square
   linear maps added to their own input — either directly (``a * X + b * (X @ W)``)
   or across a contiguous channel/slice partition (``a * X + b * concat_i(X_i @ W_i)``)
   — into ``W_eff = b * W + a * I``, eliminating full-tensor residual adds and
   shortening activation lifetimes.
4. **Static linear chain contraction**: Contracts chained frozen static-weight
   linear maps ``(X @ W1) -> views/slices -> @ W2`` into ``X @ (W1_sub @ W2)``
   for both 2D and batched contractions when strictly FLOP-reducing, fusing
   batched sibling projections horizontally and preserving repeated-group
   ``gather`` weight structure for run-grouped GEMM lowering.
5. **Batched linear slice shrinking**: Shrinks a batched linear map
   ``(B, D, K) @ (B, K, M)`` when all live downstream consumers access only a
   strict subset of the static batch axis ``B``.

Every transformation is guarded by explicit algebraic invariants and symbolic
cost models. Weight-folding rules (3–5) operate strictly on immutable frozen
static weights (never on trainable/excluded or differentiable inputs).
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, replace
from fractions import Fraction

from ..ir import ir as tensor_ir
from ..ir.dynamic_symbolic import (
    SymDim,
    _parse_dynamic_axis_spec,
    propagate_symbolic_shapes,
)
from ..ir.ir import Node
from ..ir.program import Program
from ..ir.types import Index, IndexSpace, TensorSpec
from .optimize import optimize


@dataclass(frozen=True)
class LinearMapPushStats:
    """Counts of algebraic linear-map rewrites applied during a pass run."""

    scatter_pushes: int = 0
    gather_pushes: int = 0
    identity_residual_folds: int = 0
    linear_chain_contractions: int = 0
    batched_linear_slice_shrinks: int = 0
    shared_weight_batch_flattens: int = 0
    linear_distributivity_rewrites: int = 0
    common_weight_factors: int = 0

    @property
    def total(self) -> int:
        return (
            self.scatter_pushes
            + self.gather_pushes
            + self.identity_residual_folds
            + self.linear_chain_contractions
            + self.batched_linear_slice_shrinks
            + self.shared_weight_batch_flattens
            + self.linear_distributivity_rewrites
            + self.common_weight_factors
        )

    def __add__(self, other: LinearMapPushStats) -> LinearMapPushStats:
        return LinearMapPushStats(
            scatter_pushes=self.scatter_pushes + other.scatter_pushes,
            gather_pushes=self.gather_pushes + other.gather_pushes,
            identity_residual_folds=(
                self.identity_residual_folds + other.identity_residual_folds
            ),
            linear_chain_contractions=(
                self.linear_chain_contractions + other.linear_chain_contractions
            ),
            batched_linear_slice_shrinks=(
                self.batched_linear_slice_shrinks + other.batched_linear_slice_shrinks
            ),
            shared_weight_batch_flattens=(
                self.shared_weight_batch_flattens + other.shared_weight_batch_flattens
            ),
            linear_distributivity_rewrites=(
                self.linear_distributivity_rewrites
                + other.linear_distributivity_rewrites
            ),
            common_weight_factors=(
                self.common_weight_factors + other.common_weight_factors
            ),
        )


# ---------------------------------------------------------------------------
# Internal helpers: symbolic shapes, static classification, weight materialization
# ---------------------------------------------------------------------------


class _StepProxy:
    __slots__ = ("inputs", "node")

    def __init__(self, node: Node, inputs: tuple[int, ...]) -> None:
        self.node = node
        self.inputs = inputs


class _PlanProxy:
    __slots__ = ("inputs", "steps")

    def __init__(self, steps: list[_StepProxy]) -> None:
        self.steps = steps
        self.inputs = tuple(i for i, st in enumerate(steps) if st.node.op == "input")


def _infer_symbolic_shapes(
    program: Program,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]]
    | None,
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
) -> tuple[dict[Node, tuple[SymDim, ...]], bool]:
    """Return ``(node -> SymDim tuple, has_symbolic_info)`` for ``program``."""
    if not dynamic_axes:
        return (
            {
                nd: tuple(SymDim(None, int(d)) for d in nd.spec.shape)
                for nd in program.nodes
            },
            False,
        )
    node_to_id = {nd: i for i, nd in enumerate(program.nodes)}
    steps = [
        _StepProxy(nd, tuple(node_to_id[ch] for ch in nd.inputs))
        for nd in program.nodes
    ]
    live_inputs = {nd.attrs["name"] for nd in program.nodes if nd.op == "input"}
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    idx_live = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_inputs
    }
    if not dyn_live:
        return (
            {
                nd: tuple(SymDim(None, int(d)) for d in nd.spec.shape)
                for nd in program.nodes
            },
            False,
        )
    live_syms: set[str] = set(idx_live.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            sym_nm, _ = _parse_dynamic_axis_spec(spec_sym)
            live_syms.add(sym_nm)
    sym_order_live = [s for s in symbol_order if s in live_syms]
    for s in sorted(live_syms):
        if s not in sym_order_live:
            sym_order_live.append(s)
    sym_list, _ = propagate_symbolic_shapes(
        _PlanProxy(steps),
        dyn_live,
        sym_order_live,
        index_target_symbols=idx_live,
    )
    return {nd: sym_list[i] for i, nd in enumerate(program.nodes)}, True


def _build_consumers(program: Program) -> dict[Node, list[Node]]:
    consumers: dict[Node, list[Node]] = {nd: [] for nd in program.nodes}
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    return consumers


def _classify_frozen_static_nodes(
    program: Program,
    weight_feeds: typing.Mapping[str, typing.Any],
    exclude_names: frozenset[str],
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> set[Node]:
    """Identify nodes depending solely on constants and immutable ``weight_feeds``."""
    weight_names = set(weight_feeds.keys()) - exclude_names
    frozen: set[Node] = set()
    for nd in program.nodes:
        if not all(d.is_static for d in sym_shapes[nd]):
            continue
        if nd.op == "constant":
            frozen.add(nd)
        elif nd.op == "input":
            if nd.attrs["name"] in weight_names and not nd.spec.differentiable:
                frozen.add(nd)
        elif nd.op == "broadcast":
            # Guard against broadcast nodes that may carry dynamic extents.
            if nd.inputs and nd.inputs[0] in frozen:
                frozen.add(nd)
        elif nd.inputs and all(ch in frozen for ch in nd.inputs):
            frozen.add(nd)
    return frozen


def _eval_frozen_node(
    node: Node,
    weight_feeds: typing.Mapping[str, typing.Any],
    cache: dict[Node, typing.Any],
) -> typing.Any:
    """Evaluate a frozen static TensorIR node into a ``float64`` NumPy ndarray."""
    import numpy as np  # noqa: TID251

    from ..ir.interpreter import execute

    if node in cache:
        return cache[node]
    if node.op == "input":
        arr = np.asarray(weight_feeds[node.attrs["name"]], dtype=np.float64)
        cache[node] = arr
        return arr
    sub_prog = Program({"_v": node})
    in_names = {nd.attrs["name"] for nd in sub_prog.nodes if nd.op == "input"}
    sub_feeds = {k: weight_feeds[k] for k in in_names if k in weight_feeds}
    out = execute(sub_prog, sub_feeds).outputs["_v"]
    arr = np.asarray(out, dtype=np.float64)
    cache[node] = arr
    return arr


def _generic_index(extent: int, name: str = "i") -> Index:
    return Index(name, IndexSpace(f"_array_extent_{extent}", "matrix", extent))


def _unique_indices(indices: typing.Sequence[Index]) -> tuple[Index, ...]:
    """Return ``indices`` with distinct ``Index.name`` values while preserving domains."""
    used: set[str] = set()
    out: list[Index] = []
    for i, raw_idx in enumerate(indices):
        cur_idx = raw_idx
        nm = cur_idx.name
        if nm in used:
            k = 0
            cand = f"{nm}_{i}"
            while cand in used:
                k += 1
                cand = f"{nm}_{i}_{k}"
            cur_idx = replace(cur_idx, name=cand)
            nm = cand
        used.add(nm)
        out.append(cur_idx)
    return tuple(out)


def _alloc_weight_name(used_names: set[str], prefix: str) -> str:
    idx = 0
    cand = f"{prefix}_{idx}"
    while cand in used_names:
        idx += 1
        cand = f"{prefix}_{idx}"
    used_names.add(cand)
    return cand


def _make_static_weight_input(
    arr: typing.Any,
    indices: tuple[Index, ...],
    dtype: str,
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
    prefix: str,
) -> Node:
    """Materialize a frozen static array as a fresh TensorIR input node."""
    import numpy as np  # noqa: TID251

    np_dt = np.dtype(dtype)
    mat = np.ascontiguousarray(np.asarray(arr, dtype=np_dt))
    wname = _alloc_weight_name(used_names, prefix)
    feeds_out[wname] = mat
    return tensor_ir.input_tensor(
        wname,
        TensorSpec(
            _unique_indices(indices),
            dtype=dtype,
            role="input",
            differentiable=False,
        ),
    )


def _make_batched_weight_node(
    arr_bkc: typing.Any,
    b_index: Index,
    k_index: Index,
    c_index: Index,
    dtype: str,
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
    prefix: str,
) -> Node:
    """Create a ``(B, K, C)`` static weight node, deduplicating repeated batch slices.

    When multiple batch slices hold identical matrices (for instance repeated
    harmonic/group blocks), emits ``gather(W_unique(U, K, C), axis=0, positions)``
    so storage stays compact and downstream CUDA lowering matches run-grouped
    batched GEMMs directly.
    """
    import numpy as np  # noqa: TID251

    np_dt = np.dtype(dtype)
    mat = np.ascontiguousarray(np.asarray(arr_bkc, dtype=np_dt))
    b_ext, _k_ext, _c_ext = mat.shape
    if b_ext > 1:
        unique_slices: list[typing.Any] = []
        positions: list[int] = []
        for b in range(b_ext):
            sl = mat[b]
            found = -1
            for u_idx, u_mat in enumerate(unique_slices):
                if np.array_equal(sl, u_mat):
                    found = u_idx
                    break
            if found < 0:
                found = len(unique_slices)
                unique_slices.append(sl)
            positions.append(found)
        if len(unique_slices) < b_ext:
            stacked = np.ascontiguousarray(np.stack(unique_slices, axis=0))
            u_ext = stacked.shape[0]
            u_idx_obj = _generic_index(u_ext, "u")
            w_unique = _make_static_weight_input(
                stacked,
                (u_idx_obj, k_index, c_index),
                dtype,
                feeds_out,
                used_names,
                prefix,
            )
            gathered = tensor_ir.gather(w_unique, 0, tuple(positions))
            target_w_idx = _unique_indices((b_index, k_index, c_index))
            if gathered.spec.indices != target_w_idx:
                gathered = tensor_ir.reshape(gathered, target_w_idx)
            return gathered
    return _make_static_weight_input(
        mat,
        (b_index, k_index, c_index),
        dtype,
        feeds_out,
        used_names,
        prefix,
    )


def _match_spec(node: Node, target_indices: tuple[Index, ...]) -> Node:
    """Wrap ``node`` in a zero-cost ``reshape`` iff its Index domains differ."""
    if tuple(i.domain for i in node.spec.indices) == tuple(
        i.domain for i in target_indices
    ):
        return node
    return tensor_ir.reshape(node, target_indices)


def _remap_subgraph(
    node: Node,
    rebuilt: dict[Node, Node],
    memo: dict[Node, Node],
) -> Node:
    """Remap any references to already-rebuilt original nodes inside a replacement subgraph."""
    if node in rebuilt:
        return rebuilt[node]
    if node in memo:
        return memo[node]
    new_in = tuple(_remap_subgraph(ch, rebuilt, memo) for ch in node.inputs)
    if new_in == node.inputs:
        res = node
    else:
        spec = tensor_ir._infer(node.op, new_in, node.attrs, node.spec)
        res = Node(node.op, new_in, spec, node.attributes)
    memo[node] = res
    return res


def _rebuild_and_optimize(
    program: Program,
    repl_map: typing.Mapping[Node, Node],
    feeds_out: dict[str, typing.Any],
    exclude_names: frozenset[str],
) -> tuple[Program, dict[str, typing.Any]]:
    """Apply ``repl_map``, run TensorIR ``optimize``, and prune dead static feeds."""
    rebuilt: dict[Node, Node] = {}
    remap_memo: dict[Node, Node] = {}
    for nd in program.nodes:
        if nd in repl_map:
            rebuilt[nd] = _remap_subgraph(repl_map[nd], rebuilt, remap_memo)
            continue
        new_in = tuple(rebuilt[ch] for ch in nd.inputs)
        if new_in == nd.inputs:
            rebuilt[nd] = nd
        else:
            spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
            rebuilt[nd] = Node(nd.op, new_in, spec, nd.attributes)
    opt_prog = optimize(
        Program({name: rebuilt[nd] for name, nd in program.outputs.items()})
    )
    live_in = {nd.attrs["name"] for nd in opt_prog.nodes if nd.op == "input"}
    feeds_live = {
        k: v for k, v in feeds_out.items() if k in live_in or k in exclude_names
    }
    # Never re-introduce excluded names that were not originally in feeds_out.
    feeds_live = {k: v for k, v in feeds_live.items() if k in live_in}
    return opt_prog, feeds_live


# ---------------------------------------------------------------------------
# Linear einsum matcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LinearEinsum:
    """Normalized view of a binary static-weight linear map ``einsum``."""

    node: Node
    x_node: Node
    w_node: Node
    w_side: int
    has_batch: bool
    batch_ext: int
    k_ext: int
    c_ext: int
    batch_axis_x: int | None
    row_axis_x: int
    k_axis_x: int
    batch_axis_w: int | None
    k_axis_w: int
    c_axis_w: int
    batch_axis_out: int | None
    row_axis_out: int
    c_axis_out: int
    w_transposed: bool
    coef: Fraction


def _match_linear_einsum(
    nd: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    *,
    allowed_weights: typing.AbstractSet[Node] | None = None,
) -> _LinearEinsum | None:
    """Match a 2D or 1-batch-axis 3D static-weight matrix multiplication ``einsum``.

    Supports both ``X @ W`` and ``W @ X`` operand orders as well as transposed
    weight layouts ``(K, C)`` / ``(C, K)`` (and batched ``(B, K, C)`` / ``(B, C, K)``).
    """
    if nd.op != "einsum" or len(nd.inputs) != 2:
        return None
    if nd.spec.dtype not in ("float32", "float64"):
        return None
    labels = tuple(tuple(int(v) for v in lbl) for lbl in nd.attrs["labels"])
    out_lbl = tuple(int(v) for v in nd.attrs["output"])
    if len(labels) != 2:
        return None
    # Reject intra-operand diagonals.
    if len(set(labels[0])) != len(labels[0]) or len(set(labels[1])) != len(labels[1]):
        return None

    in0, in1 = nd.inputs
    if allowed_weights is not None:
        ok0 = in0 in allowed_weights
        ok1 = in1 in allowed_weights
        dyn0 = not ok0
        dyn1 = not ok1
    else:
        st0 = all(d.is_static for d in sym_shapes[in0])
        st1 = all(d.is_static for d in sym_shapes[in1])
        ok0 = st0
        ok1 = st1
        dyn0 = not st0
        dyn1 = not st1

    # Exactly one operand must be the static weight and the other dynamic/activation.
    # (Static @ static is already folded by fold_static_weight_subgraphs.)
    if ok1 and dyn0:
        w_side, x_nd, w_nd = 1, in0, in1
        x_lbl, w_lbl = labels[0], labels[1]
    elif ok0 and dyn1:
        w_side, x_nd, w_nd = 0, in1, in0
        x_lbl, w_lbl = labels[1], labels[0]
    else:
        return None

    rank = len(out_lbl)
    if rank not in (2, 3) or len(x_lbl) != rank or len(w_lbl) != rank:
        return None

    x_set = set(x_lbl)
    w_set = set(w_lbl)
    out_set = set(out_lbl)

    contracted = (x_set & w_set) - out_set
    batch = x_set & w_set & out_set
    x_free = (x_set - w_set) & out_set
    w_free = (w_set - x_set) & out_set

    if len(contracted) != 1 or len(x_free) != 1 or len(w_free) != 1:
        return None
    if rank == 2 and len(batch) != 0:
        return None
    if rank == 3 and len(batch) != 1:
        return None

    k_sym = next(iter(contracted))
    r_sym = next(iter(x_free))
    c_sym = next(iter(w_free))
    b_sym = next(iter(batch)) if batch else None

    k_ax_x = x_lbl.index(k_sym)
    r_ax_x = x_lbl.index(r_sym)
    k_ax_w = w_lbl.index(k_sym)
    c_ax_w = w_lbl.index(c_sym)
    r_ax_out = out_lbl.index(r_sym)
    c_ax_out = out_lbl.index(c_sym)
    b_ax_x = x_lbl.index(b_sym) if b_sym is not None else None
    b_ax_w = w_lbl.index(b_sym) if b_sym is not None else None
    b_ax_out = out_lbl.index(b_sym) if b_sym is not None else None

    # Require static K, C, and B dimensions.
    if not sym_shapes[w_nd][k_ax_w].is_static or not sym_shapes[w_nd][c_ax_w].is_static:
        return None
    k_ext = int(w_nd.spec.shape[k_ax_w])
    c_ext = int(w_nd.spec.shape[c_ax_w])
    if b_ax_w is not None:
        if not sym_shapes[w_nd][b_ax_w].is_static:
            return None
        b_ext = int(w_nd.spec.shape[b_ax_w])
    else:
        b_ext = 1

    coef = Fraction(*nd.attrs.get("coefficient", (1, 1)))
    return _LinearEinsum(
        node=nd,
        x_node=x_nd,
        w_node=w_nd,
        w_side=w_side,
        has_batch=(b_sym is not None),
        batch_ext=b_ext,
        k_ext=k_ext,
        c_ext=c_ext,
        batch_axis_x=b_ax_x,
        row_axis_x=r_ax_x,
        k_axis_x=k_ax_x,
        batch_axis_w=b_ax_w,
        k_axis_w=k_ax_w,
        c_axis_w=c_ax_w,
        batch_axis_out=b_ax_out,
        row_axis_out=r_ax_out,
        c_axis_out=c_ax_out,
        w_transposed=(k_ax_w > c_ax_w),
        coef=coef,
    )


@dataclass(frozen=True)
class _SharedWeightLinear:
    """Normalized view of a rank-``>= 3`` dynamic tensor contracted with a 2D static weight."""

    node: Node
    x_node: Node
    w_node: Node
    w_side: int
    k_ext: int
    c_ext: int
    k_axis_x: int
    k_axis_w: int
    c_axis_w: int
    c_axis_out: int
    w_transposed: bool
    coef: Fraction
    x_lbl: tuple[int, ...]
    out_lbl: tuple[int, ...]
    # Permutation mapping X's axes to output's axis positions (replacing k_axis_x with c_axis_out).
    x_to_out_perm: tuple[int, ...]


def _match_shared_weight_high_rank_einsum(
    nd: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    *,
    allowed_weights: typing.AbstractSet[Node] | None = None,
) -> _SharedWeightLinear | None:
    """Match a rank-``>= 3`` dynamic tensor contracted with a 2D static weight ``W(K, C)``."""
    if nd.op != "einsum" or len(nd.inputs) != 2:
        return None
    if nd.spec.dtype not in ("float32", "float64"):
        return None
    labels = tuple(tuple(int(v) for v in lbl) for lbl in nd.attrs["labels"])
    out_lbl = tuple(int(v) for v in nd.attrs["output"])
    if len(labels) != 2:
        return None
    if len(set(labels[0])) != len(labels[0]) or len(set(labels[1])) != len(labels[1]):
        return None

    in0, in1 = nd.inputs
    if allowed_weights is not None:
        ok0, ok1 = in0 in allowed_weights, in1 in allowed_weights
        dyn0, dyn1 = not ok0, not ok1
    else:
        ok0 = all(d.is_static for d in sym_shapes[in0])
        ok1 = all(d.is_static for d in sym_shapes[in1])
        dyn0, dyn1 = not ok0, not ok1

    if ok1 and dyn0:
        w_side, x_nd, w_nd = 1, in0, in1
        x_lbl, w_lbl = labels[0], labels[1]
    elif ok0 and dyn1:
        w_side, x_nd, w_nd = 0, in1, in0
        x_lbl, w_lbl = labels[1], labels[0]
    else:
        return None

    if len(w_lbl) != 2 or len(x_lbl) < 3 or len(out_lbl) != len(x_lbl):
        return None
    x_set, w_set, out_set = set(x_lbl), set(w_lbl), set(out_lbl)
    contracted = (x_set & w_set) - out_set
    w_free = (w_set - x_set) & out_set
    if len(contracted) != 1 or len(w_free) != 1:
        return None
    if (x_set - contracted) != (out_set - w_free):
        return None

    k_sym = next(iter(contracted))
    c_sym = next(iter(w_free))
    k_ax_x = x_lbl.index(k_sym)
    k_ax_w = w_lbl.index(k_sym)
    c_ax_w = w_lbl.index(c_sym)
    c_ax_out = out_lbl.index(c_sym)
    if not sym_shapes[w_nd][k_ax_w].is_static or not sym_shapes[w_nd][c_ax_w].is_static:
        return None

    x_to_out = tuple(
        k_ax_x if sym_o == c_sym else x_lbl.index(sym_o) for sym_o in out_lbl
    )
    return _SharedWeightLinear(
        node=nd,
        x_node=x_nd,
        w_node=w_nd,
        w_side=w_side,
        k_ext=int(w_nd.spec.shape[k_ax_w]),
        c_ext=int(w_nd.spec.shape[c_ax_w]),
        k_axis_x=k_ax_x,
        k_axis_w=k_ax_w,
        c_axis_w=c_ax_w,
        c_axis_out=c_ax_out,
        w_transposed=(k_ax_w > c_ax_w),
        coef=Fraction(*nd.attrs.get("coefficient", (1, 1))),
        x_lbl=x_lbl,
        out_lbl=out_lbl,
        x_to_out_perm=x_to_out,
    )


def _eval_weight_as_bkc(
    lin: _LinearEinsum,
    weight_feeds: typing.Mapping[str, typing.Any],
    eval_cache: dict[Node, typing.Any],
) -> typing.Any:
    """Return ``lin.w_node`` evaluated in ``float64`` transposed to ``(B, K, C)``."""
    import numpy as np  # noqa: TID251

    arr = _eval_frozen_node(lin.w_node, weight_feeds, eval_cache)
    if lin.has_batch:
        assert lin.batch_axis_w is not None
        perm = (lin.batch_axis_w, lin.k_axis_w, lin.c_axis_w)
        return np.transpose(arr, perm)
    perm2 = (lin.k_axis_w, lin.c_axis_w)
    return np.transpose(arr, perm2)[None, :, :]


def _is_cardinality_reducing_scatter(
    sc: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    has_sym: bool,
    index_target_symbols: typing.Mapping[str, str] | None,
) -> bool:
    """Return True iff ``sc`` maps a higher-cardinality axis to a lower-cardinality one."""
    if sc.op != "runtime_indexed_scatter_add":
        return False
    if tuple(int(a) for a in sc.attrs["axes"]) != (0,):
        return False
    val_nd, idx_nd = sc.inputs[0], sc.inputs[1]
    if has_sym:
        src_d = sym_shapes[val_nd][0]
        dst_d = sym_shapes[sc][0]
        if src_d.sym is None or dst_d.sym is None or src_d.sym == dst_d.sym:
            return False
        if idx_nd.op == "input" and index_target_symbols:
            tgt = index_target_symbols.get(idx_nd.attrs["name"])
            if tgt is not None and tgt != dst_d.sym:
                return False
        return True
    return int(val_nd.spec.shape[0]) > int(sc.spec.shape[0])


def _is_cardinality_expanding_select(
    sel: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    has_sym: bool,
    index_target_symbols: typing.Mapping[str, str] | None,
    *,
    allow_small_static_src: bool = False,
) -> bool:
    """Return True iff ``sel`` gathers from a lower-cardinality axis to a higher one."""
    if sel.op != "runtime_indexed_select":
        return False
    if tuple(int(a) for a in sel.attrs["axes"]) != (0,):
        return False
    src_nd, idx_nd = sel.inputs[0], sel.inputs[1]
    if has_sym:
        src_d = sym_shapes[src_nd][0]
        out_d = sym_shapes[sel][0]
        if out_d.sym is None:
            return False
        if src_d.sym is not None:
            if src_d.sym == out_d.sym:
                return False
            if idx_nd.op == "input" and index_target_symbols:
                tgt = index_target_symbols.get(idx_nd.attrs["name"])
                if tgt is not None and tgt != src_d.sym:
                    return False
            return True
        return allow_small_static_src and src_d.factor <= 256
    return int(sel.spec.shape[0]) > int(src_nd.spec.shape[0])


# ---------------------------------------------------------------------------
# Sub-pass 1: Scatter-Linear Push
# ---------------------------------------------------------------------------


def _rebroadcast_c_invariant(
    node: Node,
    c_axis: int,
    target_indices: tuple[Index, ...],
) -> Node | None:
    """Rebuild ``node`` with axis ``c_axis`` replaced if ``node`` is constant along it."""
    if node.op == "broadcast":
        axes = tuple(int(a) for a in node.attrs["axes"])
        if c_axis not in axes:
            return tensor_ir.broadcast(node.inputs[0], target_indices, axes)
        return None
    if tensor_ir.is_uniform_constant(node):
        raw = tensor_ir.uniform_constant_raw(node)
        assert raw is not None
        scalar = tensor_ir.constant(
            Fraction(*raw), TensorSpec(dtype=node.spec.dtype, role="constant")
        )
        return tensor_ir.broadcast(scalar, target_indices, ())
    if node.op == "transpose" and len(node.inputs) == 1:
        axes = tuple(int(a) for a in node.attrs["axes"])
        src_c = axes[c_axis]
        src_target = [target_indices[0]] * len(axes)
        for out_ax, src_ax in enumerate(axes):
            src_target[src_ax] = target_indices[out_ax]
        rb = _rebroadcast_c_invariant(node.inputs[0], src_c, tuple(src_target))
        if rb is None:
            return None
        return tensor_ir.transpose(rb, axes)
    if node.op == "slice" and len(node.inputs) == 1:
        ranges = tuple(tuple(int(v) for v in r) for r in node.attrs["ranges"])
        src_nd = node.inputs[0]
        src_target_l = list(src_nd.spec.indices)
        src_target_l[c_axis] = target_indices[c_axis]
        rb = _rebroadcast_c_invariant(src_nd, c_axis, _unique_indices(src_target_l))
        if rb is None:
            return None
        new_ranges = list(ranges)
        new_ranges[c_axis] = (0, int(target_indices[c_axis].extent))
        sliced = tensor_ir.slice_tensor(rb, tuple(new_ranges))
        return _match_spec(sliced, target_indices)
    if node.op == "reshape" and len(node.inputs) == 1:
        src_nd = node.inputs[0]
        src_shape = tuple(int(d) for d in src_nd.spec.shape)
        dst_shape = tuple(int(d) for d in node.spec.shape)
        c_ext_old = dst_shape[c_axis]
        pre_c = math.prod(dst_shape[:c_axis]) if c_axis > 0 else 1
        post_c = (
            math.prod(dst_shape[c_axis + 1 :]) if c_axis + 1 < len(dst_shape) else 1
        )
        src_c_ax: int | None = None
        acc = 1
        for ax_i, d in enumerate(src_shape):
            if (
                acc == pre_c
                and d == c_ext_old
                and (
                    math.prod(src_shape[ax_i + 1 :]) if ax_i + 1 < len(src_shape) else 1
                )
                == post_c
            ):
                src_c_ax = ax_i
                break
            acc *= d
        if src_c_ax is not None:
            src_target_l = list(src_nd.spec.indices)
            src_target_l[src_c_ax] = target_indices[c_axis]
            rb = _rebroadcast_c_invariant(
                src_nd, src_c_ax, _unique_indices(src_target_l)
            )
            if rb is not None:
                return tensor_ir.reshape(rb, target_indices)
        return None
    if node.op in ("add", "multiply", "divide", "cast", "stop_gradient"):
        rebuilt_inputs: list[Node] = []
        for ch in node.inputs:
            if len(ch.spec.indices) != len(node.spec.indices):
                return None
            rb = _rebroadcast_c_invariant(ch, c_axis, target_indices)
            if rb is None:
                return None
            rebuilt_inputs.append(rb)
        if node.op == "add":
            coefs = tuple(Fraction(*c) for c in node.attrs["coefficients"])
            return tensor_ir.add(*rebuilt_inputs, coefficients=coefs)
        if node.op == "multiply":
            return tensor_ir.multiply(rebuilt_inputs[0], rebuilt_inputs[1])
        if node.op == "divide":
            return tensor_ir.divide(rebuilt_inputs[0], rebuilt_inputs[1])
        if node.op == "cast":
            return tensor_ir.cast(rebuilt_inputs[0], node.spec.dtype)
        return tensor_ir.stop_gradient(rebuilt_inputs[0])
    return None


def _build_einsum_along_axis(
    tensor_nd: Node,
    c_axis: int,
    w_nd: Node,
    w_transposed: bool,
    coef: Fraction,
    *,
    unit_batch_w: bool = False,
    b_axis: int | None = None,
    w_batch_axis: int | None = None,
    w_k_axis: int = 0,
    w_c_axis: int = 1,
) -> Node:
    """Contract ``tensor_nd`` along ``c_axis`` with static weight ``w_nd`` (2D or batched 3D)."""
    rank = len(tensor_nd.spec.indices)
    # Use lowercase letters a..z for up to 24 dims.
    if rank + 3 > 26:
        raise ValueError("Rank too high for einsum equation construction")
    in_chars = [chr(ord("a") + i) for i in range(rank)]
    c_out_char = chr(ord("a") + rank)
    k_char = in_chars[c_axis]
    out_chars = list(in_chars)
    out_chars[c_axis] = c_out_char
    if b_axis is not None and w_batch_axis is not None:
        b_char = in_chars[b_axis]
        w_chars_l = ["", "", ""]
        w_chars_l[w_batch_axis] = b_char
        w_chars_l[w_k_axis] = k_char
        w_chars_l[w_c_axis] = c_out_char
        eq = f"{''.join(in_chars)},{''.join(w_chars_l)}->{''.join(out_chars)}"
        return tensor_ir.einsum(eq, tensor_nd, w_nd, coefficient=coef)
    if unit_batch_w:
        # Squeeze the unit batch dimension of W by reshaping W to 2D.
        w_2d_indices = tuple(
            idx
            for ax, idx in enumerate(w_nd.spec.indices)
            if ax != (w_batch_axis if w_batch_axis is not None else 0)
        )
        w_2d = tensor_ir.reshape(w_nd, w_2d_indices)
        w_chars = f"{c_out_char}{k_char}" if w_transposed else f"{k_char}{c_out_char}"
        eq = f"{''.join(in_chars)},{w_chars}->{''.join(out_chars)}"
        return tensor_ir.einsum(eq, tensor_nd, w_2d, coefficient=coef)
    w_chars = f"{c_out_char}{k_char}" if w_transposed else f"{k_char}{c_out_char}"
    eq = f"{''.join(in_chars)},{w_chars}->{''.join(out_chars)}"
    return tensor_ir.einsum(eq, tensor_nd, w_nd, coefficient=coef)


def _pass_scatter_linear_push(
    program: Program,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    has_sym: bool,
    index_target_symbols: typing.Mapping[str, str] | None,
) -> tuple[dict[Node, Node], int]:
    """Push static-weight linear maps past single-use linear chains and scatter_add.

    Supports 2D ``(E, K) @ (K, C)``, unit-batch 3D ``(1, E, K) @ (1, K, C)``,
    batched 3D ``(E, H, K) @ (H, K, C)`` / ``(H, E, K) @ (H, K, C)``, and
    rank-``>= 3`` shared-weight ``(E, M..., K) @ (K, C)`` contractions.
    """
    consumers = _build_consumers(program)
    out_set = set(program.outputs.values())
    repl: dict[Node, Node] = {}
    claimed_scatters: set[Node] = set()
    count = 0

    for nd in program.nodes:
        if nd in out_set or len(consumers[nd]) != 1:
            continue
        lin = _match_linear_einsum(nd, sym_shapes)
        sw_lin = (
            None
            if lin is not None
            else _match_shared_weight_high_rank_einsum(nd, sym_shapes)
        )
        if lin is None and sw_lin is None:
            continue

        if lin is not None:
            k_ext, c_ext = lin.k_ext, lin.c_ext
            batch_ext = lin.batch_ext
            is_multi_batch = lin.has_batch and batch_ext > 1
            if batch_ext * k_ext * c_ext < 64 or k_ext > 2 * c_ext:
                continue
            w_node = lin.w_node
            w_transposed = lin.w_transposed
            w_coef = lin.coef
            w_unit_batch = lin.has_batch and batch_ext == 1
            w_b_ax = lin.batch_axis_w
            w_k_ax = lin.k_axis_w
            w_c_ax = lin.c_axis_w

            # Initialize shadow = X aligned to Y's axis order (except K at c_axis).
            shadow = lin.x_node
            if not lin.has_batch:
                if (lin.row_axis_x, lin.k_axis_x) != (lin.row_axis_out, lin.c_axis_out):
                    shadow = tensor_ir.transpose(shadow, (1, 0))
                e_axis = lin.row_axis_out
                c_axis = lin.c_axis_out
                b_axis: int | None = None
            else:
                assert lin.batch_axis_x is not None and lin.batch_axis_out is not None
                desired_from_x = [0, 0, 0]
                desired_from_x[lin.batch_axis_out] = lin.batch_axis_x
                desired_from_x[lin.row_axis_out] = lin.row_axis_x
                desired_from_x[lin.c_axis_out] = lin.k_axis_x
                if tuple(desired_from_x) != (0, 1, 2):
                    shadow = tensor_ir.transpose(shadow, tuple(desired_from_x))
                e_axis = lin.row_axis_out
                c_axis = lin.c_axis_out
                b_axis = lin.batch_axis_out if is_multi_batch else None
            m_factor = 1
        else:
            assert sw_lin is not None
            k_ext, c_ext = sw_lin.k_ext, sw_lin.c_ext
            batch_ext = 1
            is_multi_batch = False
            # Locate the single dynamic axis on output (or axis 0 when static).
            out_syms = sym_shapes[nd]
            if has_sym:
                dyn_axes_out = [
                    ax_i for ax_i, d in enumerate(out_syms) if not d.is_static
                ]
                if len(dyn_axes_out) != 1 or dyn_axes_out[0] == sw_lin.c_axis_out:
                    continue
                e_axis = dyn_axes_out[0]
            else:
                e_axis = 0
                if e_axis == sw_lin.c_axis_out:
                    continue
            c_axis = sw_lin.c_axis_out
            b_axis = None
            m_factor = math.prod(
                int(nd.spec.shape[ax_i])
                for ax_i in range(len(nd.spec.shape))
                if ax_i not in (e_axis, c_axis)
            )
            if m_factor > 8 or m_factor * k_ext * c_ext < 64 or k_ext > 2 * c_ext:
                continue
            w_node = sw_lin.w_node
            w_transposed = sw_lin.w_transposed
            w_coef = sw_lin.coef
            w_unit_batch = False
            w_b_ax = None
            w_k_ax = sw_lin.k_axis_w
            w_c_ax = sw_lin.c_axis_w
            shadow = sw_lin.x_node
            if sw_lin.x_to_out_perm != tuple(range(len(sw_lin.x_to_out_perm))):
                shadow = tensor_ir.transpose(shadow, sw_lin.x_to_out_perm)

        # Ensure shadow's K (and B if batched) axes match W's Index domains.
        k_index = w_node.spec.indices[w_k_ax]
        sh_idx = list(shadow.spec.indices)
        need_reidx = False
        if sh_idx[c_axis].domain != k_index.domain:
            sh_idx[c_axis] = k_index
            need_reidx = True
        if b_axis is not None and w_b_ax is not None:
            b_index = w_node.spec.indices[w_b_ax]
            if sh_idx[b_axis].domain != b_index.domain:
                sh_idx[b_axis] = b_index
                need_reidx = True
        if need_reidx:
            shadow = tensor_ir.reshape(shadow, _unique_indices(sh_idx))

        max_m_lim = 16 if is_multi_batch else 8
        max_k_lim = 512 if is_multi_batch else 256
        cur = nd
        max_steps = 12
        for _ in range(max_steps):
            if cur in out_set or len(consumers[cur]) != 1:
                break
            nxt = consumers[cur][0]
            op = nxt.op

            if op == "runtime_indexed_scatter_add":
                if (
                    nxt in claimed_scatters
                    or e_axis != 0
                    or c_axis <= 0
                    or (b_axis is not None and b_axis <= 0)
                    or m_factor * batch_ext > max_m_lim
                    or m_factor * batch_ext * k_ext
                    > max(m_factor * batch_ext * c_ext, max_k_lim)
                ):
                    break
                if not _is_cardinality_reducing_scatter(
                    nxt, sym_shapes, has_sym, index_target_symbols
                ):
                    break
                idx_map = nxt.inputs[1]
                out_indices_k = _unique_indices(
                    (nxt.spec.indices[0],) + shadow.spec.indices[1:]
                )
                agg = tensor_ir.runtime_indexed_scatter_add(
                    shadow, ((0, idx_map),), out_indices_k
                )
                pushed = _build_einsum_along_axis(
                    agg,
                    c_axis,
                    w_node,
                    w_transposed,
                    w_coef,
                    unit_batch_w=w_unit_batch,
                    b_axis=b_axis,
                    w_batch_axis=w_b_ax,
                    w_k_axis=w_k_ax,
                    w_c_axis=w_c_ax,
                )
                pushed = _match_spec(pushed, nxt.spec.indices)
                repl[nxt] = pushed
                claimed_scatters.add(nxt)
                count += 1
                break

            if op == "reshape":
                old_shape = tuple(int(d) for d in cur.spec.shape)
                new_shape = tuple(int(d) for d in nxt.spec.shape)
                # Case A: reshape merges trailing axes (M..., C) right before scatter_add!
                if (
                    e_axis == 0
                    and c_axis == len(old_shape) - 1
                    and (b_axis is None or b_axis > 0)
                    and len(new_shape) == 2
                    and new_shape[0] == old_shape[0]
                    and new_shape[1] == math.prod(old_shape[1:])
                    and nxt not in out_set
                    and len(consumers[nxt]) == 1
                    and consumers[nxt][0].op == "runtime_indexed_scatter_add"
                ):
                    sc = consumers[nxt][0]
                    if (
                        sc not in claimed_scatters
                        and m_factor * batch_ext <= max_m_lim
                        and m_factor * batch_ext * k_ext
                        <= max(m_factor * batch_ext * c_ext, max_k_lim)
                        and _is_cardinality_reducing_scatter(
                            sc, sym_shapes, has_sym, index_target_symbols
                        )
                    ):
                        idx_map = sc.inputs[1]
                        out_indices_k = _unique_indices(
                            (sc.spec.indices[0],) + shadow.spec.indices[1:]
                        )
                        agg = tensor_ir.runtime_indexed_scatter_add(
                            shadow, ((0, idx_map),), out_indices_k
                        )
                        pushed = _build_einsum_along_axis(
                            agg,
                            c_axis,
                            w_node,
                            w_transposed,
                            w_coef,
                            unit_batch_w=w_unit_batch,
                            b_axis=b_axis,
                            w_batch_axis=w_b_ax,
                            w_k_axis=w_k_ax,
                            w_c_axis=w_c_ax,
                        )
                        pushed = tensor_ir.reshape(pushed, sc.spec.indices)
                        repl[sc] = pushed
                        claimed_scatters.add(sc)
                        count += 1
                    break

                # Case B: reshape preserves c_axis, e_axis, and b_axis as unmerged axes.
                def _find_preserved_axis(
                    old_ax: int, forbidden: set[int]
                ) -> int | None:
                    pre_o = math.prod(old_shape[:old_ax]) if old_ax > 0 else 1
                    post_o = (
                        math.prod(old_shape[old_ax + 1 :])
                        if old_ax + 1 < len(old_shape)
                        else 1
                    )
                    ext_o = old_shape[old_ax]
                    acc_l = 1
                    for ax_i, d_v in enumerate(new_shape):
                        if (
                            ax_i not in forbidden
                            and acc_l == pre_o
                            and d_v == ext_o
                            and (
                                math.prod(new_shape[ax_i + 1 :])
                                if ax_i + 1 < len(new_shape)
                                else 1
                            )
                            == post_o
                        ):
                            return ax_i
                        acc_l *= d_v
                    return None

                new_c_axis = _find_preserved_axis(c_axis, set())
                if new_c_axis is None:
                    break
                new_e_axis = _find_preserved_axis(e_axis, {new_c_axis})
                if new_e_axis is None:
                    break
                new_b_axis: int | None = None
                if b_axis is not None:
                    new_b_axis = _find_preserved_axis(b_axis, {new_c_axis, new_e_axis})
                    if new_b_axis is None:
                        break
                new_indices_k = list(nxt.spec.indices)
                new_indices_k[new_c_axis] = shadow.spec.indices[c_axis]
                if new_b_axis is not None and b_axis is not None:
                    new_indices_k[new_b_axis] = shadow.spec.indices[b_axis]
                shadow = tensor_ir.reshape(shadow, _unique_indices(new_indices_k))
                c_axis = new_c_axis
                e_axis = new_e_axis
                b_axis = new_b_axis
                cur = nxt
                continue

            if op == "transpose":
                axes = tuple(int(a) for a in nxt.attrs["axes"])
                shadow = tensor_ir.transpose(shadow, axes)
                c_axis = axes.index(c_axis)
                e_axis = axes.index(e_axis)
                if b_axis is not None:
                    b_axis = axes.index(b_axis)
                cur = nxt
                continue

            if op == "broadcast":
                axes = tuple(int(a) for a in nxt.attrs["axes"])
                new_c_axis = axes[c_axis]
                new_e_axis = axes[e_axis]
                new_b_axis = axes[b_axis] if b_axis is not None else None
                added_m = 1
                for ax_i, d in enumerate(nxt.spec.shape):
                    if ax_i not in axes:
                        if not sym_shapes[nxt][ax_i].is_static:
                            added_m = -1
                            break
                        added_m *= int(d)
                if added_m < 0 or m_factor * batch_ext * added_m > max_m_lim:
                    break
                m_factor *= added_m
                target_k = list(nxt.spec.indices)
                target_k[new_c_axis] = shadow.spec.indices[c_axis]
                if new_b_axis is not None and b_axis is not None:
                    target_k[new_b_axis] = shadow.spec.indices[b_axis]
                shadow = tensor_ir.broadcast(shadow, _unique_indices(target_k), axes)
                c_axis = new_c_axis
                e_axis = new_e_axis
                b_axis = new_b_axis
                cur = nxt
                continue

            if op == "multiply" and len(nxt.inputs) == 2:
                other = nxt.inputs[1] if nxt.inputs[0] == cur else nxt.inputs[0]
                if other == cur:
                    # x * x is quadratic, not linear!
                    break
                other_k = _rebroadcast_c_invariant(other, c_axis, shadow.spec.indices)
                if other_k is None:
                    break
                shadow = tensor_ir.multiply(shadow, other_k)
                cur = nxt
                continue

            if op == "add" and len(nxt.inputs) == 1:
                coefs = tuple(Fraction(*c) for c in nxt.attrs["coefficients"])
                shadow = tensor_ir.add(shadow, coefficients=coefs)
                cur = nxt
                continue

            break

    return repl, count


# ---------------------------------------------------------------------------
# Sub-pass 2: Gather-Linear Push
# ---------------------------------------------------------------------------


def _trace_select_view_chain(
    nd: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> tuple[Node, int, list[tuple[str, typing.Any]]] | None:
    """Walk backward from ``nd`` through reshape/transpose/non-E slice views to a ``runtime_indexed_select``.

    Returns ``(select_node, e_axis_in_nd, forward_ops)`` if the selected axis
    remains an unmerged, unsliced axis all the way to ``nd``.
    """
    ops_rev: list[tuple[str, typing.Any, Node]] = []
    cur = nd
    visited: set[Node] = set()
    while cur.op in ("reshape", "transpose", "slice") and len(cur.inputs) == 1:
        if cur in visited:
            return None
        visited.add(cur)
        ops_rev.append((cur.op, cur.attrs, cur))
        cur = cur.inputs[0]
    if cur.op != "runtime_indexed_select" or tuple(
        int(a) for a in cur.attrs["axes"]
    ) != (0,):
        return None
    sel = cur
    e_axis = 0
    e_ext = int(sel.spec.shape[0])
    fwd_ops: list[tuple[str, typing.Any]] = []
    prev = sel
    for op, attrs, out_nd in reversed(ops_rev):
        if op == "transpose":
            axes = tuple(int(a) for a in attrs["axes"])
            e_axis = axes.index(e_axis)
            fwd_ops.append(("transpose", axes))
        elif op == "slice":
            ranges = tuple(tuple(int(v) for v in r) for r in attrs["ranges"])
            if len(ranges) != len(prev.spec.shape):
                return None
            # Require the selected dynamic axis to remain completely unsliced.
            if ranges[e_axis] != (0, e_ext):
                return None
            fwd_ops.append(("slice", (ranges, e_axis)))
        elif op == "reshape":
            old_shape = tuple(int(d) for d in prev.spec.shape)
            new_shape = tuple(int(d) for d in out_nd.spec.shape)
            pre_old = math.prod(old_shape[:e_axis]) if e_axis > 0 else 1
            post_old = (
                math.prod(old_shape[e_axis + 1 :]) if e_axis + 1 < len(old_shape) else 1
            )
            new_e: int | None = None
            acc = 1
            for ax_i, d in enumerate(new_shape):
                if (
                    acc == pre_old
                    and d == e_ext
                    and (
                        math.prod(new_shape[ax_i + 1 :])
                        if ax_i + 1 < len(new_shape)
                        else 1
                    )
                    == post_old
                ):
                    new_e = ax_i
                    break
                acc *= d
            if new_e is None:
                return None
            fwd_ops.append(("reshape", (out_nd.spec.indices, new_e)))
            e_axis = new_e
        prev = out_nd
    return sel, e_axis, fwd_ops


def _replay_select_view_chain_on_src(
    src_nd: Node,
    fwd_ops: list[tuple[str, typing.Any]],
) -> Node:
    """Replay view operations from ``_trace_select_view_chain`` on ``src_nd`` (leading N axis)."""
    n_index = src_nd.spec.indices[0]
    n_ext = int(src_nd.spec.shape[0])
    cur_n = src_nd
    for op, payload in fwd_ops:
        if op == "transpose":
            cur_n = tensor_ir.transpose(cur_n, payload)
        elif op == "slice":
            ranges, e_ax = payload
            n_ranges = list(ranges)
            n_ranges[e_ax] = (0, n_ext)
            cur_n = tensor_ir.slice_tensor(cur_n, tuple(n_ranges))
        elif op == "reshape":
            orig_indices, new_e = payload
            n_indices = list(orig_indices)
            n_indices[new_e] = n_index
            cur_n = tensor_ir.reshape(cur_n, _unique_indices(n_indices))
    return cur_n


def _gather_push_cost_ok(
    *,
    sel: Node,
    src_nd: Node,
    k_ext: int,
    c_ext: int,
    batch_or_m: int,
    single_use_sel: bool,
    is_small_frozen: bool,
    has_sym: bool,
) -> bool:
    """E/N-aware profitability guard for pulling a linear map upstream of ``select``."""
    if is_small_frozen:
        return c_ext <= 2 * k_ext
    if batch_or_m * k_ext * c_ext < 64:
        return False
    if c_ext > 2 * k_ext:
        return False
    if single_use_sel:
        return not (c_ext > k_ext and k_ext < 16)
    # Multi-use select: amortize extra gather bandwidth against O(E/N) GEMM FLOPs.
    card_ratio = (
        float(int(sel.spec.shape[0])) / float(max(1, int(src_nd.spec.shape[0])))
        if not has_sym
        else 8.0
    )
    if c_ext <= k_ext and k_ext >= 32:
        return True
    return c_ext <= 2 * k_ext and k_ext >= 32 and card_ratio >= 4.0


def _pass_gather_linear_push(
    program: Program,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    has_sym: bool,
    index_target_symbols: typing.Mapping[str, str] | None,
    frozen_nodes: typing.AbstractSet[Node],
) -> tuple[dict[Node, Node], int]:
    """Pull static-weight linear maps upstream across ``runtime_indexed_select``.

    Supports 2D, batched (``batch_ext >= 1``), and rank-``>= 3`` shared-weight
    ``einsum`` contractions.
    """
    consumers = _build_consumers(program)
    repl: dict[Node, Node] = {}
    count = 0

    for nd in program.nodes:
        lin = _match_linear_einsum(nd, sym_shapes)
        sw_lin = (
            None
            if lin is not None
            else _match_shared_weight_high_rank_einsum(nd, sym_shapes)
        )
        if lin is None and sw_lin is None:
            continue

        if lin is not None:
            x_node, w_node, w_side = lin.x_node, lin.w_node, lin.w_side
            k_ext, c_ext, coef = lin.k_ext, lin.c_ext, lin.coef
            batch_or_m = lin.batch_ext
            traced = _trace_select_view_chain(x_node, sym_shapes)
            if traced is None:
                continue
            sel, e_axis_x, fwd_ops = traced
            if e_axis_x != lin.row_axis_x:
                continue
            r_ax_out = lin.row_axis_out
        else:
            assert sw_lin is not None
            x_node, w_node, w_side = sw_lin.x_node, sw_lin.w_node, sw_lin.w_side
            k_ext, c_ext, coef = sw_lin.k_ext, sw_lin.c_ext, sw_lin.coef
            traced = _trace_select_view_chain(x_node, sym_shapes)
            if traced is None:
                continue
            sel, e_axis_x, fwd_ops = traced
            if e_axis_x == sw_lin.k_axis_x:
                continue
            e_sym_lbl = sw_lin.x_lbl[e_axis_x]
            r_ax_out = sw_lin.out_lbl.index(e_sym_lbl)
            batch_or_m = math.prod(
                int(x_node.spec.shape[ax_i])
                for ax_i in range(len(x_node.spec.shape))
                if ax_i not in (e_axis_x, sw_lin.k_axis_x)
            )

        src_nd, idx_map = sel.inputs[0], sel.inputs[1]
        is_small_frozen = src_nd in frozen_nodes and w_node in frozen_nodes
        if not _is_cardinality_expanding_select(
            sel,
            sym_shapes,
            has_sym,
            index_target_symbols,
            allow_small_static_src=is_small_frozen,
        ):
            continue

        single_use_sel = len(consumers[sel]) == 1
        if not _gather_push_cost_ok(
            sel=sel,
            src_nd=src_nd,
            k_ext=k_ext,
            c_ext=c_ext,
            batch_or_m=batch_or_m,
            single_use_sel=single_use_sel,
            is_small_frozen=is_small_frozen,
            has_sym=has_sym,
        ):
            continue

        # Replay view chain on src_nd (replacing E axis with src_nd's leading N axis).
        cur_n = _replay_select_view_chain_on_src(src_nd, fwd_ops)

        # Apply the exact same einsum equation on N!
        in_pair = (cur_n, w_node) if w_side == 1 else (w_node, cur_n)
        labels = nd.attrs["labels"]
        out_lbl = nd.attrs["output"]
        eq_lhs = ",".join("".join(chr(ord("a") + v) for v in lbl) for lbl in labels)
        eq_rhs = "".join(chr(ord("a") + v) for v in out_lbl)
        y_n = tensor_ir.einsum(f"{eq_lhs}->{eq_rhs}", *in_pair, coefficient=coef)

        # Move the N axis to axis 0 for runtime_indexed_select, then restore order.
        if r_ax_out != 0:
            perm_to_0 = (r_ax_out,) + tuple(
                i for i in range(len(y_n.spec.indices)) if i != r_ax_out
            )
            y_n_0 = tensor_ir.transpose(y_n, perm_to_0)
            y_e_0 = tensor_ir.runtime_indexed_select(
                y_n_0, ((0, idx_map),), sel.spec.indices[0]
            )
            inv_perm = [0] * len(perm_to_0)
            for new_i, old_i in enumerate(perm_to_0):
                inv_perm[old_i] = new_i
            y_e = tensor_ir.transpose(y_e_0, tuple(inv_perm))
        else:
            y_e = tensor_ir.runtime_indexed_select(
                y_n, ((0, idx_map),), sel.spec.indices[0]
            )

        repl[nd] = _match_spec(y_e, nd.spec.indices)
        count += 1

    return repl, count


# ---------------------------------------------------------------------------
# Sub-pass 0: Linear Distributivity across concat / add / slice & Factoring
# ---------------------------------------------------------------------------


def _slice_weight_along_k(
    w_nd: Node,
    k_ax_w: int,
    k_lo: int,
    k_hi: int,
    *,
    feeds: dict[str, typing.Any] | None = None,
    excluded: typing.AbstractSet[str] = frozenset(),
    used_names: set[str] | None = None,
    allow_weight_folding: bool = False,
) -> Node:
    """Slice static weight ``w_nd`` along ``k_ax_w`` to ``[k_lo, k_hi)``.

    Folds frozen weight slices directly into ``feeds`` as static inputs when
    ``allow_weight_folding`` is enabled (preserving downstream static-weight
    fusion and linear-chain contraction), and falls back to ``slice_tensor``
    for trainable or unfolded weights so gradients flow back to ``w_nd``.
    """
    if (
        allow_weight_folding
        and feeds is not None
        and used_names is not None
        and w_nd.op == "input"
        and not w_nd.spec.differentiable
    ):
        wname = w_nd.attrs["name"]
        if wname in feeds and wname not in excluded:
            import numpy as np  # noqa: TID251

            arr = np.asarray(feeds[wname])
            slc = tuple(
                slice(k_lo, k_hi) if ax_i == k_ax_w else slice(None)
                for ax_i in range(arr.ndim)
            )
            sub_arr = np.ascontiguousarray(arr[slc])
            new_indices = tuple(
                _generic_index(k_hi - k_lo, w_nd.spec.indices[ax_i].name)
                if ax_i == k_ax_w
                else w_nd.spec.indices[ax_i]
                for ax_i in range(len(w_nd.spec.indices))
            )
            return _make_static_weight_input(
                sub_arr,
                new_indices,
                w_nd.spec.dtype,
                feeds,
                used_names,
                f"{wname}_kslice",
            )
    ranges = tuple(
        (k_lo, k_hi) if ax_i == k_ax_w else (0, int(w_nd.spec.shape[ax_i]))
        for ax_i in range(len(w_nd.spec.shape))
    )
    return tensor_ir.slice_tensor(w_nd, ranges)


def _gather_weight_along_k(
    w_nd: Node,
    k_ax_w: int,
    k_ranges: typing.Sequence[tuple[int, int]],
    *,
    feeds: dict[str, typing.Any] | None = None,
    excluded: typing.AbstractSet[str] = frozenset(),
    used_names: set[str] | None = None,
    allow_weight_folding: bool = False,
) -> Node:
    """Extract contiguous or non-contiguous K slices from ``w_nd``."""
    if len(k_ranges) == 1:
        return _slice_weight_along_k(
            w_nd,
            k_ax_w,
            k_ranges[0][0],
            k_ranges[0][1],
            feeds=feeds,
            excluded=excluded,
            used_names=used_names,
            allow_weight_folding=allow_weight_folding,
        )
    positions: list[int] = []
    for lo, hi in k_ranges:
        positions.extend(range(lo, hi))
    if (
        allow_weight_folding
        and feeds is not None
        and used_names is not None
        and w_nd.op == "input"
        and not w_nd.spec.differentiable
    ):
        wname = w_nd.attrs["name"]
        if wname in feeds and wname not in excluded:
            import numpy as np  # noqa: TID251

            arr = np.asarray(feeds[wname])
            sub_arr = np.ascontiguousarray(np.take(arr, positions, axis=k_ax_w))
            new_indices = tuple(
                _generic_index(len(positions), w_nd.spec.indices[ax_i].name)
                if ax_i == k_ax_w
                else w_nd.spec.indices[ax_i]
                for ax_i in range(len(w_nd.spec.indices))
            )
            return _make_static_weight_input(
                sub_arr,
                new_indices,
                w_nd.spec.dtype,
                feeds,
                used_names,
                f"{wname}_kgather",
            )
    return tensor_ir.gather(w_nd, k_ax_w, tuple(positions))


def _is_gather_pushable_expr(
    expr: Node,
    *,
    e_axis_expected: int,
    c_ext: int,
    batch_or_m: int,
    w_node: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    has_sym: bool,
    index_target_symbols: typing.Mapping[str, str] | None,
    frozen_nodes: typing.AbstractSet[Node],
    consumers: typing.Mapping[Node, list[Node]],
    depth: int = 0,
) -> bool:
    """Return True if ``expr`` is a gather-pushable ``select`` chain or ``add`` thereof."""
    if depth > 4:
        return False
    traced = _trace_select_view_chain(expr, sym_shapes)
    if traced is not None:
        sel, e_ax, _ = traced
        if e_ax != e_axis_expected:
            return False
        src_nd = sel.inputs[0]
        is_small_frozen = src_nd in frozen_nodes and w_node in frozen_nodes
        if not _is_cardinality_expanding_select(
            sel,
            sym_shapes,
            has_sym,
            index_target_symbols,
            allow_small_static_src=is_small_frozen,
        ):
            return False
        k_part = int(expr.spec.shape[-1])
        return _gather_push_cost_ok(
            sel=sel,
            src_nd=src_nd,
            k_ext=k_part,
            c_ext=c_ext,
            batch_or_m=batch_or_m,
            single_use_sel=(len(consumers[sel]) == 1),
            is_small_frozen=is_small_frozen,
            has_sym=has_sym,
        )
    if expr.op == "add" and len(expr.inputs) >= 1:
        return all(
            _is_gather_pushable_expr(
                ch,
                e_axis_expected=e_axis_expected,
                c_ext=c_ext,
                batch_or_m=batch_or_m,
                w_node=w_node,
                sym_shapes=sym_shapes,
                has_sym=has_sym,
                index_target_symbols=index_target_symbols,
                frozen_nodes=frozen_nodes,
                consumers=consumers,
                depth=depth + 1,
            )
            for ch in expr.inputs
        )
    return False


def _emit_same_eq_einsum(
    orig_nd: Node,
    x_new: Node,
    w_new: Node,
    w_side: int,
    coef: Fraction,
) -> Node:
    """Emit an ``einsum`` with the same equation as ``orig_nd`` on ``(x_new, w_new)``."""
    labels = orig_nd.attrs["labels"]
    out_lbl = orig_nd.attrs["output"]
    eq_lhs = ",".join("".join(chr(ord("a") + v) for v in lbl) for lbl in labels)
    eq_rhs = "".join(chr(ord("a") + v) for v in out_lbl)
    in_pair = (x_new, w_new) if w_side == 1 else (w_new, x_new)
    return tensor_ir.einsum(f"{eq_lhs}->{eq_rhs}", *in_pair, coefficient=coef)


def _feeds_static_mlp_chain(
    nd: Node,
    consumers: typing.Mapping[Node, list[Node]],
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> bool:
    """Return True if ``nd`` feeds a short pointwise activation chain into another static-weight einsum.

    Splitting a partial ``concat @ W`` on the first layer of a static MLP chain
    inserts dynamic ``add(select(...))`` ops between the linear layers and breaks
    downstream vertical MLP chain fusion (``fused_static_chain``).
    """
    from collections import deque

    pointwise_ops = frozenset(
        {
            "add",
            "multiply",
            "divide",
            "tanh",
            "exp",
            "expm1",
            "log",
            "log1p",
            "erf",
            "erfc",
            "power",
            "sqrt",
            "less",
            "greater",
            "where",
            "reshape",
        }
    )
    visited: set[Node] = {nd}
    frontier: deque[tuple[Node, int]] = deque((c, 1) for c in consumers.get(nd, ()))
    while frontier:
        cur, depth = frontier.popleft()
        if cur in visited or depth > 6:
            continue
        visited.add(cur)
        if cur.op == "einsum" and _match_linear_einsum(cur, sym_shapes) is not None:
            return True
        if cur.op in pointwise_ops:
            for nxt in consumers.get(cur, ()):
                frontier.append((nxt, depth + 1))
    return False


def _pass_linear_distributivity(
    program: Program,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    has_sym: bool,
    index_target_symbols: typing.Mapping[str, str] | None,
    frozen_nodes: typing.AbstractSet[Node],
    *,
    feeds: dict[str, typing.Any] | None = None,
    excluded: typing.AbstractSet[str] = frozenset(),
    used_names: set[str] | None = None,
    allow_weight_folding: bool = False,
) -> tuple[dict[Node, Node], int, int]:
    """Apply linear distributivity across ``concat``/``add``/``scatter_add`` and common-weight factoring.

    Returns ``(repl_map, distributivity_count, common_weight_factor_count)``.
    """
    consumers = _build_consumers(program)
    out_set = set(program.outputs.values())
    repl: dict[Node, Node] = {}
    dist_count = 0
    factor_count = 0

    for nd in program.nodes:
        # Rule C: Common-weight factoring `add(X_1 @ W, X_2 @ W, ...) -> (c_1*X_1 + c_2*X_2) @ W`.
        if (
            nd.op == "add"
            and len(nd.inputs) >= 2
            and nd.spec.dtype in ("float32", "float64")
        ):
            coefs = tuple(Fraction(*c) for c in nd.attrs["coefficients"])
            groups: dict[typing.Any, list[tuple[int, _LinearEinsum, Fraction]]] = {}
            for idx_t, (term, c_t) in enumerate(zip(nd.inputs, coefs, strict=True)):
                if term in out_set or len(consumers[term]) != 1:
                    continue
                lin_t = _match_linear_einsum(term, sym_shapes)
                if lin_t is None:
                    continue
                # Never merge terms that can independently gather-push onto a
                # lower-cardinality domain (their projection is amortized/folded
                # on N or static tables!).
                if _is_gather_pushable_expr(
                    lin_t.x_node,
                    e_axis_expected=lin_t.row_axis_x,
                    c_ext=lin_t.c_ext,
                    batch_or_m=lin_t.batch_ext,
                    w_node=lin_t.w_node,
                    sym_shapes=sym_shapes,
                    has_sym=has_sym,
                    index_target_symbols=index_target_symbols,
                    frozen_nodes=frozen_nodes,
                    consumers=consumers,
                ):
                    continue
                key = (
                    lin_t.w_node,
                    lin_t.w_side,
                    tuple(tuple(int(v) for v in lbl) for lbl in term.attrs["labels"]),
                    tuple(int(v) for v in term.attrs["output"]),
                    tuple(int(d) for d in lin_t.x_node.spec.shape),
                    lin_t.x_node.spec.dtype,
                )
                groups.setdefault(key, []).append((idx_t, lin_t, c_t))

            factorable = [g for g in groups.values() if len(g) >= 2]
            if factorable:
                consumed_pos: set[int] = set()
                new_add_terms: list[Node] = []
                new_add_coefs: list[Fraction] = []
                for grp in factorable:
                    ref_lin = grp[0][1]
                    x_terms: list[Node] = []
                    x_coefs: list[Fraction] = []
                    for pos_i, lin_i, c_i in grp:
                        consumed_pos.add(pos_i)
                        x_terms.append(
                            _match_spec(lin_i.x_node, ref_lin.x_node.spec.indices)
                        )
                        x_coefs.append(c_i * lin_i.coef)
                    x_sum = tensor_ir.add(*x_terms, coefficients=tuple(x_coefs))
                    factored_y = _emit_same_eq_einsum(
                        ref_lin.node, x_sum, ref_lin.w_node, ref_lin.w_side, Fraction(1)
                    )
                    new_add_terms.append(_match_spec(factored_y, nd.spec.indices))
                    new_add_coefs.append(Fraction(1))
                    factor_count += len(grp) - 1
                for idx_t, (term, c_t) in enumerate(zip(nd.inputs, coefs, strict=True)):
                    if idx_t not in consumed_pos:
                        new_add_terms.append(term)
                        new_add_coefs.append(c_t)
                if len(new_add_terms) == 1 and new_add_coefs[0] == 1:
                    repl[nd] = _match_spec(new_add_terms[0], nd.spec.indices)
                else:
                    repl[nd] = _match_spec(
                        tensor_ir.add(
                            *new_add_terms, coefficients=tuple(new_add_coefs)
                        ),
                        nd.spec.indices,
                    )
                continue

        # Rule D: Scatter-add distributivity `scatter_add(add(X_1 @ W_1, X_2 @ W_2), dst)`.
        if (
            nd.op == "runtime_indexed_scatter_add"
            and _is_cardinality_reducing_scatter(
                nd, sym_shapes, has_sym, index_target_symbols
            )
            and nd.inputs[0].op == "add"
            and nd.inputs[0] not in out_set
            and len(consumers[nd.inputs[0]]) == 1
            and len(nd.inputs[0].inputs) >= 2
        ):
            add_nd = nd.inputs[0]
            add_coefs = tuple(Fraction(*c) for c in add_nd.attrs["coefficients"])
            idx_map = nd.inputs[1]
            c_out_ext = int(nd.spec.shape[-1])
            branch_specs: list[
                tuple[
                    Node,
                    int,
                    Node,
                    bool,
                    Fraction,
                    bool,
                    int | None,
                    int | None,
                    int,
                    int,
                    int,
                ]
            ] = []
            ok_sc_dist = True
            tot_k = 0
            for term in add_nd.inputs:
                if term in out_set or len(consumers[term]) != 1:
                    ok_sc_dist = False
                    break
                lin_t = _match_linear_einsum(term, sym_shapes)
                if lin_t is None or lin_t.row_axis_out != 0 or lin_t.c_axis_out <= 0:
                    ok_sc_dist = False
                    break
                if (
                    lin_t.batch_ext * lin_t.k_ext * lin_t.c_ext < 64
                    or lin_t.k_ext > 2 * lin_t.c_ext
                ):
                    ok_sc_dist = False
                    break
                tot_k += lin_t.batch_ext * lin_t.k_ext
                sh_t = lin_t.x_node
                if not lin_t.has_batch:
                    if (lin_t.row_axis_x, lin_t.k_axis_x) != (
                        lin_t.row_axis_out,
                        lin_t.c_axis_out,
                    ):
                        sh_t = tensor_ir.transpose(sh_t, (1, 0))
                    b_ax_t: int | None = None
                else:
                    assert (
                        lin_t.batch_axis_x is not None
                        and lin_t.batch_axis_out is not None
                    )
                    perm_x = [0, 0, 0]
                    perm_x[lin_t.batch_axis_out] = lin_t.batch_axis_x
                    perm_x[lin_t.row_axis_out] = lin_t.row_axis_x
                    perm_x[lin_t.c_axis_out] = lin_t.k_axis_x
                    if tuple(perm_x) != (0, 1, 2):
                        sh_t = tensor_ir.transpose(sh_t, tuple(perm_x))
                    b_ax_t = lin_t.batch_axis_out if lin_t.batch_ext > 1 else None
                branch_specs.append(
                    (
                        sh_t,
                        lin_t.c_axis_out,
                        lin_t.w_node,
                        lin_t.w_transposed,
                        lin_t.coef,
                        lin_t.has_batch and lin_t.batch_ext == 1,
                        b_ax_t,
                        lin_t.batch_axis_w,
                        lin_t.k_axis_w,
                        lin_t.c_axis_w,
                        lin_t.k_ext,
                    )
                )
            if ok_sc_dist and branch_specs and tot_k <= max(2 * c_out_ext, 256):
                pushed_terms: list[Node] = []
                for (
                    sh_t,
                    c_ax_t,
                    w_t,
                    w_tr_t,
                    coef_t,
                    ub_t,
                    b_ax_t,
                    wb_ax_t,
                    wk_ax_t,
                    wc_ax_t,
                    _,
                ) in branch_specs:
                    k_idx_t = w_t.spec.indices[wk_ax_t]
                    sh_idx_l = list(sh_t.spec.indices)
                    if sh_idx_l[c_ax_t].domain != k_idx_t.domain:
                        sh_idx_l[c_ax_t] = k_idx_t
                    if b_ax_t is not None and wb_ax_t is not None:
                        sh_idx_l[b_ax_t] = w_t.spec.indices[wb_ax_t]
                    sh_matched = _match_spec(sh_t, _unique_indices(sh_idx_l))
                    out_idx_k = _unique_indices(
                        (nd.spec.indices[0],) + sh_matched.spec.indices[1:]
                    )
                    agg_t = tensor_ir.runtime_indexed_scatter_add(
                        sh_matched, ((0, idx_map),), out_idx_k
                    )
                    y_t = _build_einsum_along_axis(
                        agg_t,
                        c_ax_t,
                        w_t,
                        w_tr_t,
                        coef_t,
                        unit_batch_w=ub_t,
                        b_axis=b_ax_t,
                        w_batch_axis=wb_ax_t,
                        w_k_axis=wk_ax_t,
                        w_c_axis=wc_ax_t,
                    )
                    pushed_terms.append(_match_spec(y_t, nd.spec.indices))
                repl[nd] = _match_spec(
                    tensor_ir.add(*pushed_terms, coefficients=add_coefs),
                    nd.spec.indices,
                )
                dist_count += 1
                continue

        # Rules A & B: Distribute `einsum(concat(...), W)` or `einsum(add(...), W)`
        # whenever at least one branch/term is gather-pushable to a smaller domain.
        lin = _match_linear_einsum(nd, sym_shapes)
        sw_lin = (
            None
            if lin is not None
            else _match_shared_weight_high_rank_einsum(nd, sym_shapes)
        )
        if lin is None and sw_lin is None:
            continue
        if lin is not None:
            if lin.has_batch and lin.batch_ext != 1:
                continue
            x_nd, w_nd, w_side = lin.x_node, lin.w_node, lin.w_side
            k_ax_x, k_ax_w = lin.k_axis_x, lin.k_axis_w
            c_ext, coef = lin.c_ext, lin.coef
            e_ax_x = lin.row_axis_x
            batch_or_m = lin.batch_ext
        else:
            assert sw_lin is not None
            x_nd, w_nd, w_side = sw_lin.x_node, sw_lin.w_node, sw_lin.w_side
            k_ax_x, k_ax_w = sw_lin.k_axis_x, sw_lin.k_axis_w
            c_ext, coef = sw_lin.c_ext, sw_lin.coef
            dyn_xs = [
                ax_i for ax_i, d in enumerate(sym_shapes[x_nd]) if not d.is_static
            ]
            if len(dyn_xs) != 1 or dyn_xs[0] == k_ax_x:
                continue
            e_ax_x = dyn_xs[0]
            batch_or_m = math.prod(
                int(x_nd.spec.shape[ax_i])
                for ax_i in range(len(x_nd.spec.shape))
                if ax_i not in (e_ax_x, k_ax_x)
            )

        # Unwrap zero-cost same-shape IndexSpace-aligning reshapes so Rule A/B
        # see `concat`/`add` directly even after a prior distributivity rewrite.
        x_unwrapped = x_nd
        while (
            x_unwrapped.op == "reshape"
            and len(x_unwrapped.inputs) == 1
            and x_unwrapped.inputs[0].spec.shape == x_unwrapped.spec.shape
        ):
            x_unwrapped = x_unwrapped.inputs[0]

        # Rule A: `einsum(concat([p0, p1, ...], axis=k_ax_x), W)`
        if (
            x_unwrapped.op == "concat"
            and int(x_unwrapped.attrs["axis"]) == k_ax_x
            and len(x_unwrapped.inputs) >= 2
        ):
            pushable_parts: list[tuple[Node, int, int]] = []
            stay_parts: list[tuple[Node, int, int]] = []
            k_cur = 0
            for part in x_unwrapped.inputs:
                k_p = int(part.spec.shape[k_ax_x])
                k_range = (k_cur, k_cur + k_p)
                k_cur += k_p
                if _is_gather_pushable_expr(
                    part,
                    e_axis_expected=e_ax_x,
                    c_ext=c_ext,
                    batch_or_m=batch_or_m,
                    w_node=w_nd,
                    sym_shapes=sym_shapes,
                    has_sym=has_sym,
                    index_target_symbols=index_target_symbols,
                    frozen_nodes=frozen_nodes,
                    consumers=consumers,
                ):
                    pushable_parts.append((part, k_range[0], k_range[1]))
                else:
                    stay_parts.append((part, k_range[0], k_range[1]))
            # When an unpushable dynamic branch stays on E, splitting `concat @ W`
            # keeps an E-axis GEMM and inserts `add(select(..., (E, C)))` after it.
            # Only split out a pushable branch when `k_p >= c_ext` (never widening
            # gather / backward-scatter bandwidth or live `(E, C)` tensors) and
            # when `nd` does not feed a vertical static MLP chain.
            if pushable_parts and stay_parts:
                if _feeds_static_mlp_chain(nd, consumers, sym_shapes):
                    pushable_parts = []
                else:
                    kept_push: list[tuple[Node, int, int]] = []
                    for p_nd, k_lo, k_hi in pushable_parts:
                        if (k_hi - k_lo) >= c_ext:
                            kept_push.append((p_nd, k_lo, k_hi))
                        else:
                            stay_parts.append((p_nd, k_lo, k_hi))
                    stay_parts.sort(key=lambda item: item[1])
                    pushable_parts = kept_push
            if pushable_parts:
                sum_terms: list[Node] = []
                if stay_parts:
                    if len(stay_parts) == 1:
                        st_x = stay_parts[0][0]
                        st_w = _slice_weight_along_k(
                            w_nd,
                            k_ax_w,
                            stay_parts[0][1],
                            stay_parts[0][2],
                            feeds=feeds,
                            excluded=excluded,
                            used_names=used_names,
                            allow_weight_folding=allow_weight_folding,
                        )
                    else:
                        tot_k_stay = sum(hi - lo for _, lo, hi in stay_parts)
                        cat_idx = _generic_index(tot_k_stay, "k_stay")
                        st_x = tensor_ir.concat(
                            tuple(p for p, _, _ in stay_parts), k_ax_x, cat_idx
                        )
                        st_w = _gather_weight_along_k(
                            w_nd,
                            k_ax_w,
                            [(lo, hi) for _, lo, hi in stay_parts],
                            feeds=feeds,
                            excluded=excluded,
                            used_names=used_names,
                            allow_weight_folding=allow_weight_folding,
                        )
                    # Ensure K Index domain matches between st_x and st_w.
                    st_x_idx = list(st_x.spec.indices)
                    st_x_idx[k_ax_x] = st_w.spec.indices[k_ax_w]
                    st_x = _match_spec(st_x, _unique_indices(st_x_idx))
                    y_st = _emit_same_eq_einsum(nd, st_x, st_w, w_side, coef)
                    sum_terms.append(_match_spec(y_st, nd.spec.indices))
                for p_nd, k_lo, k_hi in pushable_parts:
                    p_w = _slice_weight_along_k(
                        w_nd,
                        k_ax_w,
                        k_lo,
                        k_hi,
                        feeds=feeds,
                        excluded=excluded,
                        used_names=used_names,
                        allow_weight_folding=allow_weight_folding,
                    )
                    p_x_idx = list(p_nd.spec.indices)
                    p_x_idx[k_ax_x] = p_w.spec.indices[k_ax_w]
                    p_x = _match_spec(p_nd, _unique_indices(p_x_idx))
                    y_p = _emit_same_eq_einsum(nd, p_x, p_w, w_side, coef)
                    sum_terms.append(_match_spec(y_p, nd.spec.indices))
                if len(sum_terms) == 1:
                    repl[nd] = sum_terms[0]
                else:
                    repl[nd] = _match_spec(
                        tensor_ir.add(
                            *sum_terms,
                            coefficients=tuple(Fraction(1) for _ in sum_terms),
                        ),
                        nd.spec.indices,
                    )
                dist_count += 1
                continue

        # Rule B: `einsum(add(t_0, t_1, ...), W)`
        if x_unwrapped.op == "add" and len(x_unwrapped.inputs) >= 2:
            # Flatten nested `add` trees so `add(stay, add(sel1, sel2))` distributes
            # and combines same-index selects in a single step.
            flat_add_terms: list[tuple[Node, Fraction]] = []

            def _collect_add_terms(
                cur_a: Node, scale_a: Fraction, depth_a: int = 0
            ) -> None:
                if cur_a.op == "add" and depth_a < 4:
                    c_list = tuple(Fraction(*c) for c in cur_a.attrs["coefficients"])
                    for sub_t, sub_c in zip(cur_a.inputs, c_list, strict=True):
                        _collect_add_terms(sub_t, scale_a * sub_c, depth_a + 1)
                else:
                    flat_add_terms.append((cur_a, scale_a))

            _collect_add_terms(x_unwrapped, Fraction(1))
            push_terms: list[tuple[Node, Fraction]] = []
            stay_terms: list[tuple[Node, Fraction]] = []
            for t_nd, c_t in flat_add_terms:
                if _is_gather_pushable_expr(
                    t_nd,
                    e_axis_expected=e_ax_x,
                    c_ext=c_ext,
                    batch_or_m=batch_or_m,
                    w_node=w_nd,
                    sym_shapes=sym_shapes,
                    has_sym=has_sym,
                    index_target_symbols=index_target_symbols,
                    frozen_nodes=frozen_nodes,
                    consumers=consumers,
                ):
                    push_terms.append((t_nd, c_t))
                else:
                    stay_terms.append((t_nd, c_t))
            # Only distribute `add(...) @ W` when ALL terms are gather-pushable
            # so the full dynamic-axis GEMM is genuinely eliminated rather than
            # duplicated on an unpushable residual branch (which would add an
            # extra add and break downstream static-chain fusion).
            if push_terms and not stay_terms:
                # Merge direct select(src_i, same_idx) terms before multiplying by W!
                merged_push: list[tuple[Node, Fraction]] = []
                same_idx_groups: dict[
                    typing.Any, list[tuple[Node, Fraction, Node]]
                ] = {}
                for t_nd, c_t in push_terms:
                    tr = _trace_select_view_chain(t_nd, sym_shapes)
                    if tr is not None and not tr[2]:
                        sel_t, _, _ = tr
                        s_src, s_idx = sel_t.inputs[0], sel_t.inputs[1]
                        gk = (
                            s_idx,
                            tuple(int(d) for d in s_src.spec.shape),
                            s_src.spec.dtype,
                        )
                        same_idx_groups.setdefault(gk, []).append((s_src, c_t, sel_t))
                    else:
                        merged_push.append((t_nd, c_t))
                for grp in same_idx_groups.values():
                    if len(grp) == 1:
                        _, c_t, sel_t = grp[0]
                        merged_push.append((_match_spec(sel_t, x_nd.spec.indices), c_t))
                    else:
                        ref_src = grp[0][0]
                        ref_sel = grp[0][2]
                        src_sum = tensor_ir.add(
                            *(
                                _match_spec(s_i, ref_src.spec.indices)
                                for s_i, _, _ in grp
                            ),
                            coefficients=tuple(c_i for _, c_i, _ in grp),
                        )
                        sel_sum = tensor_ir.runtime_indexed_select(
                            src_sum, ((0, ref_sel.inputs[1]),), ref_sel.spec.indices[0]
                        )
                        merged_push.append(
                            (_match_spec(sel_sum, x_nd.spec.indices), Fraction(1))
                        )

                out_terms: list[Node] = []
                out_coefs: list[Fraction] = []
                if stay_terms:
                    if len(stay_terms) == 1:
                        st_x, st_c = stay_terms[0]
                        st_x = _match_spec(st_x, x_nd.spec.indices)
                    else:
                        st_x = tensor_ir.add(
                            *(_match_spec(t, x_nd.spec.indices) for t, _ in stay_terms),
                            coefficients=tuple(c for _, c in stay_terms),
                        )
                        st_c = Fraction(1)
                    y_st = _emit_same_eq_einsum(nd, st_x, w_nd, w_side, coef)
                    out_terms.append(_match_spec(y_st, nd.spec.indices))
                    out_coefs.append(st_c)
                for p_x, p_c in merged_push:
                    y_p = _emit_same_eq_einsum(nd, p_x, w_nd, w_side, coef)
                    out_terms.append(_match_spec(y_p, nd.spec.indices))
                    out_coefs.append(p_c)
                if len(out_terms) == 1 and out_coefs[0] == 1:
                    repl[nd] = out_terms[0]
                else:
                    repl[nd] = _match_spec(
                        tensor_ir.add(*out_terms, coefficients=tuple(out_coefs)),
                        nd.spec.indices,
                    )
                dist_count += 1

    return repl, dist_count, factor_count


# ---------------------------------------------------------------------------
# Sub-pass 3: Identity-Residual Static Linear Folding
# ---------------------------------------------------------------------------


def _match_square_linear_branch(
    branch: Node,
    base_target: Node,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    frozen_nodes: typing.AbstractSet[Node],
    consumers: typing.Mapping[Node, list[Node]],
    out_set: typing.AbstractSet[Node],
) -> tuple[_LinearEinsum, Node, list[tuple[Index, ...]]] | None:
    """Match ``reshape*(einsum(reshape*(base_target), W_square))`` with single use.

    Returns ``(lin_match, reshaped_in_node, post_reshape_indices)`` when the
    reshapes before and after the square ``einsum`` are exact row-major
    inverses mapping ``base_target.shape`` <-> ``einsum.shape``.
    """
    post_shapes: list[tuple[Index, ...]] = []
    cur = branch
    while cur.op == "reshape" and len(cur.inputs) == 1:
        if cur in out_set or len(consumers[cur]) != 1:
            return None
        post_shapes.append(cur.spec.indices)
        cur = cur.inputs[0]
    if cur in out_set or len(consumers[cur]) != 1:
        return None
    lin = _match_linear_einsum(cur, sym_shapes, allowed_weights=frozen_nodes)
    if lin is None or lin.k_ext != lin.c_ext:
        return None
    # Verify axis order of einsum output matches input so (X @ I) == X.
    if not lin.has_batch:
        if (lin.row_axis_x, lin.k_axis_x) != (lin.row_axis_out, lin.c_axis_out):
            return None
    else:
        if (lin.batch_axis_x, lin.row_axis_x, lin.k_axis_x) != (
            lin.batch_axis_out,
            lin.row_axis_out,
            lin.c_axis_out,
        ):
            return None
    # Walk back through single-use reshapes from lin.x_node to base_target.
    x_cur = lin.x_node
    while x_cur != base_target and x_cur.op == "reshape" and len(x_cur.inputs) == 1:
        x_cur = x_cur.inputs[0]
    if x_cur != base_target:
        return None
    # Row-major reshape from base_target -> lin.x_node and back -> branch is exact id
    # iff branch.spec.shape == base_target.spec.shape!
    if branch.spec.shape != base_target.spec.shape:
        return None
    return lin, lin.x_node, post_shapes


def _emit_folded_identity_branch(
    lin: _LinearEinsum,
    x_in: Node,
    post_shapes: list[tuple[Index, ...]],
    ca: Fraction,
    cb: Fraction,
    weight_feeds: typing.Mapping[str, typing.Any],
    eval_cache: dict[Node, typing.Any],
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
) -> Node | None:
    """Build ``reshape*(einsum(x_in, cb * coef * W + ca * I))``."""
    import numpy as np  # noqa: TID251

    w_bkc = _eval_weight_as_bkc(lin, weight_feeds, eval_cache)
    eye = np.eye(lin.k_ext, dtype=np.float64)[None, :, :]
    w_eff = (float(cb * lin.coef)) * w_bkc + float(ca) * eye
    if not np.all(np.isfinite(w_eff)):
        return None

    k_idx = x_in.spec.indices[lin.k_axis_x]
    c_idx = lin.node.spec.indices[lin.c_axis_out]
    if lin.has_batch:
        assert lin.batch_axis_x is not None
        b_idx = x_in.spec.indices[lin.batch_axis_x]
        w_new = _make_batched_weight_node(
            w_eff,
            b_idx,
            k_idx,
            c_idx,
            lin.node.spec.dtype,
            feeds_out,
            used_names,
            "w_idres",
        )
        # Emit canonical batched einsum matching x_in's layout.
        if (lin.batch_axis_x, lin.row_axis_x, lin.k_axis_x) == (0, 1, 2):
            y_new = tensor_ir.einsum("bnk,bkc->bnc", x_in, w_new)
        else:
            x_chars = ["", "", ""]
            x_chars[lin.batch_axis_x] = "b"
            x_chars[lin.row_axis_x] = "n"
            x_chars[lin.k_axis_x] = "k"
            out_chars = list(x_chars)
            out_chars[lin.k_axis_x] = "c"
            y_new = tensor_ir.einsum(
                f"{''.join(x_chars)},bkc->{''.join(out_chars)}", x_in, w_new
            )
    else:
        w_new = _make_static_weight_input(
            w_eff[0],
            (k_idx, c_idx),
            lin.node.spec.dtype,
            feeds_out,
            used_names,
            "w_idres",
        )
        if (lin.row_axis_x, lin.k_axis_x) == (0, 1):
            y_new = tensor_ir.einsum("nk,kc->nc", x_in, w_new)
        else:
            y_new = tensor_ir.einsum("kn,kc->cn", x_in, w_new)

    y_new = _match_spec(y_new, lin.node.spec.indices)
    cur = y_new
    for sh_indices in reversed(post_shapes):
        cur = tensor_ir.reshape(cur, sh_indices)
    return cur


def _pass_identity_residual_fold(
    program: Program,
    weight_feeds: typing.Mapping[str, typing.Any],
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    frozen_nodes: typing.AbstractSet[Node],
) -> tuple[dict[Node, Node], int]:
    """Fold ``a * X + b * (X @ W)`` and partitioned ``a * X + b * concat(X_i @ W_i)``."""
    consumers = _build_consumers(program)
    out_set = set(program.outputs.values())
    eval_cache: dict[Node, typing.Any] = {}
    repl: dict[Node, Node] = {}
    claimed_einsums: set[Node] = set()
    count = 0

    for nd in program.nodes:
        if nd.op != "add" or len(nd.inputs) != 2:
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        coefs = tuple(Fraction(*c) for c in nd.attrs["coefficients"])
        ca, cb = coefs[0], coefs[1]
        if ca == 0 or cb == 0:
            continue
        a_nd, b_nd = nd.inputs[0], nd.inputs[1]

        matched = False
        for base, branch, c_base, c_br in ((a_nd, b_nd, ca, cb), (b_nd, a_nd, cb, ca)):
            # Form 1: Direct residual add(X, reshape*(einsum(reshape*(X), W))).
            direct = _match_square_linear_branch(
                branch, base, sym_shapes, frozen_nodes, consumers, out_set
            )
            if direct is not None:
                lin, x_in, post_shapes = direct
                if lin.node in claimed_einsums:
                    continue
                folded = _emit_folded_identity_branch(
                    lin,
                    x_in,
                    post_shapes,
                    c_base,
                    c_br,
                    weight_feeds,
                    eval_cache,
                    feeds_out,
                    used_names,
                )
                if folded is not None:
                    repl[nd] = _match_spec(folded, nd.spec.indices)
                    claimed_einsums.add(lin.node)
                    count += 1
                    matched = True
                    break

            # Form 2: Partitioned concat residual add(X, concat_i(X_i @ W_i)).
            if (
                branch.op == "concat"
                and branch not in out_set
                and len(consumers[branch]) == 1
                and len(branch.inputs) >= 1
            ):
                cat_ax = int(branch.attrs["axis"])
                base_shape = tuple(int(d) for d in base.spec.shape)
                expected_start = 0
                part_specs: list[
                    tuple[_LinearEinsum, Node, list[tuple[Index, ...]]]
                ] = []
                ok_part = True
                seen_ein: set[Node] = set()
                for part in branch.inputs:
                    # Trace part back through reshape -> einsum -> reshape -> slice(base).
                    post_shapes_p: list[tuple[Index, ...]] = []
                    cur_p = part
                    while cur_p.op == "reshape" and len(cur_p.inputs) == 1:
                        if cur_p in out_set or len(consumers[cur_p]) != 1:
                            ok_part = False
                            break
                        post_shapes_p.append(cur_p.spec.indices)
                        cur_p = cur_p.inputs[0]
                    if not ok_part or cur_p in out_set or len(consumers[cur_p]) != 1:
                        ok_part = False
                        break
                    lin_p = _match_linear_einsum(
                        cur_p, sym_shapes, allowed_weights=frozen_nodes
                    )
                    if (
                        lin_p is None
                        or lin_p.k_ext != lin_p.c_ext
                        or lin_p.node in claimed_einsums
                        or lin_p.node in seen_ein
                    ):
                        ok_part = False
                        break
                    # Check einsum preserves axis order.
                    if not lin_p.has_batch:
                        if (lin_p.row_axis_x, lin_p.k_axis_x) != (
                            lin_p.row_axis_out,
                            lin_p.c_axis_out,
                        ):
                            ok_part = False
                            break
                    else:
                        if (lin_p.batch_axis_x, lin_p.row_axis_x, lin_p.k_axis_x) != (
                            lin_p.batch_axis_out,
                            lin_p.row_axis_out,
                            lin_p.c_axis_out,
                        ):
                            ok_part = False
                            break
                    # Walk lin_p.x_node back through reshapes to slice(base).
                    sl_nd = lin_p.x_node
                    while sl_nd.op == "reshape" and len(sl_nd.inputs) == 1:
                        sl_nd = sl_nd.inputs[0]
                    if sl_nd.op != "slice" or sl_nd.inputs[0] != base:
                        ok_part = False
                        break
                    if part.spec.shape != sl_nd.spec.shape:
                        ok_part = False
                        break
                    ranges = tuple(
                        tuple(int(v) for v in r) for r in sl_nd.attrs["ranges"]
                    )
                    if len(ranges) != len(base_shape):
                        ok_part = False
                        break
                    for ax_i, (lo, hi) in enumerate(ranges):
                        if ax_i == cat_ax:
                            if lo != expected_start or hi <= lo:
                                ok_part = False
                                break
                        else:
                            if lo != 0 or hi != base_shape[ax_i]:
                                ok_part = False
                                break
                    if not ok_part:
                        break
                    expected_start = ranges[cat_ax][1]
                    seen_ein.add(lin_p.node)
                    part_specs.append((lin_p, lin_p.x_node, post_shapes_p))

                if ok_part and expected_start == base_shape[cat_ax] and part_specs:
                    new_parts: list[Node] = []
                    for lin_p, x_in_p, post_shapes_p in part_specs:
                        f_part = _emit_folded_identity_branch(
                            lin_p,
                            x_in_p,
                            post_shapes_p,
                            c_base,
                            c_br,
                            weight_feeds,
                            eval_cache,
                            feeds_out,
                            used_names,
                        )
                        if f_part is None:
                            ok_part = False
                            break
                        new_parts.append(f_part)
                    if ok_part:
                        cat_idx = branch.spec.indices[cat_ax]
                        other_names = {
                            idx.name
                            for ax_i, idx in enumerate(new_parts[0].spec.indices)
                            if ax_i != cat_ax
                        }
                        if cat_idx.name in other_names:
                            suf = 0
                            cand = f"{cat_idx.name}_cat"
                            while cand in other_names:
                                suf += 1
                                cand = f"{cat_idx.name}_cat_{suf}"
                            cat_idx = replace(cat_idx, name=cand)
                        new_cat = tensor_ir.concat(tuple(new_parts), cat_ax, cat_idx)
                        repl[nd] = _match_spec(new_cat, nd.spec.indices)
                        claimed_einsums.update(seen_ein)
                        count += 1
                        matched = True
                        break
        if matched:
            continue

    return repl, count


# ---------------------------------------------------------------------------
# Sub-pass 4 & 5: Structured View Provenance, Linear Chain Contraction,
#                 and Batched Linear Slice Shrinking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AxisTag:
    """Provenance tag for one axis in a view tree rooted at ``Y(B, D, M)``.

    ``kind`` is one of:
    - ``"UNIT"``: extent-1 axis
    - ``"DYN"``: the untouched row/dynamic axis ``D``
    - ``"BATCH"``: axis derived from static batch ``B`` with ``positions``
    - ``"CHAN"``: axis derived from static channel ``M`` with ``positions``
    - ``"SPLIT_CHAN"``: factorized sub-axis of ``M`` (tracked via ``group_dims``,
      ``sub_idx``, and parent ``positions``)
    - ``"MERGED_DB"``: merged ``(D, B)`` or ``(B, D)`` axis with ``order`` and
      ``positions``
    """

    kind: str
    positions: tuple[int, ...] = ()
    order: tuple[str, str] = ("D", "B")
    split_dims: tuple[int, ...] = ()
    split_slot: int = 0


def _propagate_view_tags(
    tags: tuple[_AxisTag, ...],
    src_node: Node,
    dst_node: Node,
    d_ext: int,
) -> tuple[_AxisTag, ...] | None:
    """Propagate structured axis-provenance tags across a single view op."""
    op = dst_node.op
    if op == "transpose":
        axes = tuple(int(a) for a in dst_node.attrs["axes"])
        return tuple(tags[a] for a in axes)

    if op == "slice":
        ranges = tuple(tuple(int(v) for v in r) for r in dst_node.attrs["ranges"])
        out: list[_AxisTag] = []
        for ax_i, (tag, (lo, hi)) in enumerate(zip(tags, ranges, strict=True)):
            src_ext = int(src_node.spec.shape[ax_i])
            if lo == 0 and hi == src_ext:
                out.append(tag)
                continue
            if tag.kind == "CHAN":
                out.append(_AxisTag("CHAN", positions=tag.positions[lo:hi]))
            elif tag.kind == "BATCH":
                out.append(_AxisTag("BATCH", positions=tag.positions[lo:hi]))
            elif tag.kind == "SPLIT_CHAN":
                # Only allow slicing on the leading slot of a split channel.
                if tag.split_slot != 0:
                    return None
                stride = math.prod(tag.split_dims[1:])
                sub_pos = tag.positions[lo * stride : hi * stride]
                new_dims = (hi - lo,) + tag.split_dims[1:]
                out.append(
                    _AxisTag(
                        "SPLIT_CHAN",
                        positions=sub_pos,
                        split_dims=new_dims,
                        split_slot=0,
                    )
                )
            else:
                return None
        # If a SPLIT_CHAN was sliced on slot 0, update sibling slots' positions/dims.
        if any(t.kind == "SPLIT_CHAN" for t in out):
            # Verify sibling slots match updated positions/dims.
            slot0 = [t for t in out if t.kind == "SPLIT_CHAN" and t.split_slot == 0]
            if len(slot0) != 1:
                return None
            ref = slot0[0]
            out = [
                replace(t, positions=ref.positions, split_dims=ref.split_dims)
                if t.kind == "SPLIT_CHAN"
                else t
                for t in out
            ]
        return tuple(out)

    if op in ("gather", "indexed_gather"):
        g_ax = int(dst_node.attrs["axis"])
        g_pos = tuple(int(p) for p in dst_node.attrs["positions"])
        if not g_pos:
            return None
        tag = tags[g_ax]
        out = list(tags)
        if tag.kind == "CHAN":
            out[g_ax] = _AxisTag(
                "CHAN", positions=tuple(tag.positions[p] for p in g_pos)
            )
            return tuple(out)
        if tag.kind == "BATCH":
            out[g_ax] = _AxisTag(
                "BATCH", positions=tuple(tag.positions[p] for p in g_pos)
            )
            return tuple(out)
        if tag.kind == "SPLIT_CHAN":
            # Support gather on any single slot of a contiguous SPLIT_CHAN group!
            # Collect all axes belonging to this SPLIT_CHAN group.
            grp_axes = [i for i, t in enumerate(tags) if t.kind == "SPLIT_CHAN"]
            # Must be contiguous in order 0..len(split_dims)-1.
            if [tags[i].split_slot for i in grp_axes] != list(
                range(len(tag.split_dims))
            ):
                return None
            slot = tag.split_slot
            dims = tag.split_dims
            # Build exact flat index selection into tag.positions!
            pre = math.prod(dims[:slot]) if slot > 0 else 1
            post = math.prod(dims[slot + 1 :]) if slot + 1 < len(dims) else 1
            stride_pre = dims[slot] * post
            new_pos: list[int] = []
            for p_i in range(pre):
                for sel_k in g_pos:
                    base = p_i * stride_pre + sel_k * post
                    new_pos.extend(tag.positions[base : base + post])
            new_dims = dims[:slot] + (len(g_pos),) + dims[slot + 1 :]
            # If every dimension except one is 1, collapse back to UNIT + CHAN!
            non_unit = [s for s, d in enumerate(new_dims) if d > 1]
            if len(non_unit) <= 1:
                ch_slot = non_unit[0] if non_unit else len(new_dims) - 1
                for ax_i, s in zip(grp_axes, range(len(new_dims)), strict=True):
                    if s == ch_slot:
                        out[ax_i] = _AxisTag("CHAN", positions=tuple(new_pos))
                    else:
                        out[ax_i] = _AxisTag("UNIT")
            else:
                for ax_i, s in zip(grp_axes, range(len(new_dims)), strict=True):
                    out[ax_i] = _AxisTag(
                        "SPLIT_CHAN",
                        positions=tuple(new_pos),
                        split_dims=new_dims,
                        split_slot=s,
                    )
            return tuple(out)
        return None

    if op == "reshape":
        # Strip UNIT axes from source tags to get the non-trivial logical sequence,
        # merging any contiguous SPLIT_CHAN back to CHAN first!
        logical: list[tuple[_AxisTag, int]] = []
        i = 0
        src_shape = tuple(int(d) for d in src_node.spec.shape)
        while i < len(tags):
            t = tags[i]
            ext = src_shape[i]
            if t.kind == "UNIT" or (
                ext == 1 and t.kind not in ("DYN", "BATCH", "CHAN")
            ):
                i += 1
                continue
            if t.kind == "SPLIT_CHAN":
                if t.split_slot != 0:
                    return None
                n_slots = len(t.split_dims)
                if i + n_slots > len(tags):
                    return None
                if [tags[i + k].split_slot for k in range(n_slots)] != list(
                    range(n_slots)
                ):
                    return None
                logical.append(
                    (_AxisTag("CHAN", positions=t.positions), len(t.positions))
                )
                i += n_slots
                continue
            logical.append((t, ext))
            i += 1

        dst_shape = tuple(int(d) for d in dst_node.spec.shape)
        # Greedily align dst_shape against logical sequence (allowing UNIT insertion,
        # CHAN splitting, and adjacent DYN+BATCH merging).
        res: list[_AxisTag] = []
        li = 0
        di = 0
        while di < len(dst_shape):
            d_val = dst_shape[di]
            if li >= len(logical):
                if d_val == 1:
                    res.append(_AxisTag("UNIT"))
                    di += 1
                    continue
                return None
            lt, lext = logical[li]
            # Exact 1-to-1 match.
            if d_val == lext:
                # Special case: if d_val == 1 and logical[li] is BATCH((p,)) or CHAN((p,))
                # and remaining dst dims still need to consume it vs extra UNIT.
                res.append(lt)
                li += 1
                di += 1
                continue
            # Extra inserted UNIT axis in destination.
            if d_val == 1:
                res.append(_AxisTag("UNIT"))
                di += 1
                continue
            # Drop extent-1 BATCH/CHAN? Never drop BATCH((0,)) — handled above if matched,
            # or if next dim is bigger, skip extent-1 BATCH/CHAN only if merged into nothing?
            # Wait: extent-1 BATCH((0,)) can disappear into a neighbor dim (e.g. (N, 1, 512) -> (N, 512))!
            if lext == 1 and lt.kind == "BATCH":
                # Keep batch provenance only when dst has a unit slot or merge with DYN!
                # Check if next logical is DYN or previous res is DYN.
                if res and res[-1].kind == "DYN":
                    res[-1] = _AxisTag(
                        "MERGED_DB", positions=lt.positions, order=("D", "B")
                    )
                    li += 1
                    continue
                if li + 1 < len(logical) and logical[li + 1][0].kind == "DYN":
                    logical[li + 1] = (
                        _AxisTag("MERGED_DB", positions=lt.positions, order=("B", "D")),
                        logical[li + 1][1],
                    )
                    li += 1
                    continue
                return None
            # Adjacent DYN + BATCH (or BATCH + DYN) merged into single D*B axis!
            if li + 1 < len(logical):
                lt2, lext2 = logical[li + 1]
                if lt.kind == "DYN" and lt2.kind == "BATCH" and d_val == lext * lext2:
                    res.append(
                        _AxisTag("MERGED_DB", positions=lt2.positions, order=("D", "B"))
                    )
                    li += 2
                    di += 1
                    continue
                if lt.kind == "BATCH" and lt2.kind == "DYN" and d_val == lext * lext2:
                    res.append(
                        _AxisTag("MERGED_DB", positions=lt.positions, order=("B", "D"))
                    )
                    li += 2
                    di += 1
                    continue
            # Splitting CHAN into multiple static factors (e.g. 512 -> (2, 256) or 160 -> (5, 32)).
            if lt.kind == "CHAN" and lext % d_val == 0:
                prod = 1
                end_di = di
                sub_dims: list[int] = []
                while end_di < len(dst_shape) and prod < lext:
                    prod *= dst_shape[end_di]
                    sub_dims.append(dst_shape[end_di])
                    end_di += 1
                if prod == lext and len(sub_dims) >= 2:
                    s_tup = tuple(sub_dims)
                    for slot in range(len(s_tup)):
                        res.append(
                            _AxisTag(
                                "SPLIT_CHAN",
                                positions=lt.positions,
                                split_dims=s_tup,
                                split_slot=slot,
                            )
                        )
                    li += 1
                    di = end_di
                    continue
            # Unmerging MERGED_DB back into (D, B) or (B, D).
            if lt.kind == "MERGED_DB" and di + 1 < len(dst_shape):
                b_len = len(lt.positions)
                if (
                    lt.order == ("D", "B")
                    and dst_shape[di] == d_ext
                    and dst_shape[di + 1] == b_len
                ):
                    res.append(_AxisTag("DYN"))
                    res.append(_AxisTag("BATCH", positions=lt.positions))
                    li += 1
                    di += 2
                    continue
                if (
                    lt.order == ("B", "D")
                    and dst_shape[di] == b_len
                    and dst_shape[di + 1] == d_ext
                ):
                    res.append(_AxisTag("BATCH", positions=lt.positions))
                    res.append(_AxisTag("DYN"))
                    li += 1
                    di += 2
                    continue
            return None

        # Handle any trailing extent-1 BATCH in logical (e.g. (N, 1) -> (N,)).
        while li < len(logical):
            lt, lext = logical[li]
            if lext == 1 and lt.kind == "BATCH" and res:
                # Attach single-element batch tag to DYN if present.
                attached = False
                for idx_r, r_tag in enumerate(res):
                    if r_tag.kind == "DYN":
                        res[idx_r] = _AxisTag(
                            "MERGED_DB", positions=lt.positions, order=("D", "B")
                        )
                        attached = True
                        break
                if attached:
                    li += 1
                    continue
            return None

        return tuple(res)

    return None


@dataclass
class _ContractibleConsumer:
    """One downstream static-weight ``einsum`` consuming a view of ``Y = X @ W1``."""

    z_lin: _LinearEinsum
    b_positions: tuple[int, ...]
    m_positions: tuple[int, ...]
    db_order: tuple[str, str] | None  # None if unmerged (separate B and D)
    has_explicit_batch_out: bool


def _collect_view_tree_consumers(
    lin1: _LinearEinsum,
    consumers: typing.Mapping[Node, list[Node]],
    out_set: typing.AbstractSet[Node],
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    frozen_nodes: typing.AbstractSet[Node],
) -> tuple[
    list[_ContractibleConsumer],
    list[tuple[Node, tuple[_AxisTag, ...]]],
    bool,
]:
    """Trace all view descendants of ``lin1.node`` and partition leaf consumers.

    Returns ``(contractible_einsums, non_contractible_leaves, has_unknown_leaf)``.
    Each item in ``non_contractible_leaves`` is ``(view_node_feeding_leaf, tags)``.
    """
    y_nd = lin1.node
    d_ext = int(y_nd.spec.shape[lin1.row_axis_out])
    init_tags: list[_AxisTag] = [
        _AxisTag("UNIT") for _ in range(len(y_nd.spec.indices))
    ]
    if lin1.has_batch:
        assert lin1.batch_axis_out is not None
        init_tags[lin1.batch_axis_out] = _AxisTag(
            "BATCH", positions=tuple(range(lin1.batch_ext))
        )
    init_tags[lin1.row_axis_out] = _AxisTag("DYN")
    init_tags[lin1.c_axis_out] = _AxisTag("CHAN", positions=tuple(range(lin1.c_ext)))

    contractible: list[_ContractibleConsumer] = []
    non_contractible: list[tuple[Node, tuple[_AxisTag, ...]]] = []
    has_unknown = y_nd in out_set

    # BFS over view nodes derived from Y.
    queue: list[tuple[Node, tuple[_AxisTag, ...]]] = [(y_nd, tuple(init_tags))]
    visited: dict[Node, tuple[_AxisTag, ...]] = {y_nd: tuple(init_tags)}

    while queue:
        cur, tags = queue.pop(0)
        if cur != y_nd and cur in out_set:
            non_contractible.append((cur, tags))
            has_unknown = True
        for cons in consumers.get(cur, ()):
            if cons.op in ("reshape", "transpose", "slice", "gather", "indexed_gather"):
                nxt_tags = _propagate_view_tags(tags, cur, cons, d_ext)
                if nxt_tags is None:
                    non_contractible.append((cur, tags))
                    has_unknown = True
                    continue
                if cons not in visited:
                    visited[cons] = nxt_tags
                    queue.append((cons, nxt_tags))
                continue

            # Check if cons is a static-weight linear einsum consuming cur!
            z_lin = _match_linear_einsum(cons, sym_shapes, allowed_weights=frozen_nodes)
            if z_lin is not None and z_lin.x_node == cur:
                cc = _try_match_contractible_leaf(lin1, z_lin, tags)
                if cc is not None:
                    contractible.append(cc)
                    continue

            non_contractible.append((cur, tags))

    return contractible, non_contractible, has_unknown


def _try_match_contractible_leaf(
    lin1: _LinearEinsum,
    z_lin: _LinearEinsum,
    x2_tags: tuple[_AxisTag, ...],
) -> _ContractibleConsumer | None:
    """Verify whether ``z_lin`` contracts purely along ``lin1``'s channel axis."""
    k2_tag = x2_tags[z_lin.k_axis_x]
    if k2_tag.kind != "CHAN":
        return None
    r2_tag = x2_tags[z_lin.row_axis_x]

    if not z_lin.has_batch:
        if r2_tag.kind == "DYN":
            if lin1.has_batch and lin1.batch_ext != 1:
                return None
            return _ContractibleConsumer(
                z_lin=z_lin,
                b_positions=(0,),
                m_positions=k2_tag.positions,
                db_order=None,
                has_explicit_batch_out=False,
            )
        if r2_tag.kind == "MERGED_DB":
            return _ContractibleConsumer(
                z_lin=z_lin,
                b_positions=r2_tag.positions,
                m_positions=k2_tag.positions,
                db_order=r2_tag.order,
                has_explicit_batch_out=False,
            )
        return None

    # z_lin is batched (3D).
    assert z_lin.batch_axis_x is not None
    b2_tag = x2_tags[z_lin.batch_axis_x]
    if r2_tag.kind != "DYN":
        return None
    if b2_tag.kind == "BATCH":
        if len(b2_tag.positions) != z_lin.batch_ext:
            return None
        return _ContractibleConsumer(
            z_lin=z_lin,
            b_positions=b2_tag.positions,
            m_positions=k2_tag.positions,
            db_order=None,
            has_explicit_batch_out=True,
        )
    if b2_tag.kind == "UNIT" and z_lin.batch_ext == 1 and lin1.batch_ext == 1:
        return _ContractibleConsumer(
            z_lin=z_lin,
            b_positions=(0,),
            m_positions=k2_tag.positions,
            db_order=None,
            has_explicit_batch_out=True,
        )
    return None


def _get_canonical_x1_bnk(lin1: _LinearEinsum) -> Node:
    """Return ``lin1.x_node`` oriented as ``(B, D, K)`` (or ``(D, K)`` if unbatched)."""
    x1 = lin1.x_node
    if not lin1.has_batch:
        if (lin1.row_axis_x, lin1.k_axis_x) != (0, 1):
            x1 = tensor_ir.transpose(x1, (lin1.row_axis_x, lin1.k_axis_x))
        return x1
    assert lin1.batch_axis_x is not None
    perm = (lin1.batch_axis_x, lin1.row_axis_x, lin1.k_axis_x)
    if perm != (0, 1, 2):
        x1 = tensor_ir.transpose(x1, perm)
    return x1


def _pass_linear_chain_contractions(
    program: Program,
    weight_feeds: typing.Mapping[str, typing.Any],
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    frozen_nodes: typing.AbstractSet[Node],
) -> tuple[dict[Node, Node], int]:
    """Contract frozen static linear chains ``(X @ W1) -> views -> @ W2``."""
    import numpy as np  # noqa: TID251

    consumers = _build_consumers(program)
    out_set = set(program.outputs.values())
    eval_cache: dict[Node, typing.Any] = {}
    repl: dict[Node, Node] = {}
    claimed_producers: set[Node] = set()
    claimed_consumers: set[Node] = set()
    count = 0

    for nd in program.nodes:
        if nd in claimed_consumers or nd in claimed_producers:
            continue
        lin1 = _match_linear_einsum(nd, sym_shapes, allowed_weights=frozen_nodes)
        if lin1 is None:
            continue

        contractible, non_contractible, has_unknown = _collect_view_tree_consumers(
            lin1, consumers, out_set, sym_shapes, frozen_nodes
        )
        # Filter out already-claimed consumer einsums.
        contractible = [
            cc for cc in contractible if cc.z_lin.node not in claimed_consumers
        ]
        if not contractible:
            continue

        k1 = lin1.k_ext
        m1 = lin1.c_ext
        b1 = lin1.batch_ext

        # Decide which consumers to contract!
        all_contractible = (not non_contractible) and (not has_unknown)
        selected: list[_ContractibleConsumer] = []
        if all_contractible:
            old_flops = b1 * k1 * m1 + sum(
                len(cc.b_positions) * len(cc.m_positions) * cc.z_lin.c_ext
                for cc in contractible
            )
            new_flops = sum(
                len(cc.b_positions) * k1 * cc.z_lin.c_ext for cc in contractible
            )
            if new_flops < old_flops:
                selected = list(contractible)
        if not selected:
            # Even when Y has remaining non-linear consumers, contracting any
            # consumer with K1 < M_sub strictly reduces FLOPs for that consumer!
            for cc in contractible:
                if k1 < len(cc.m_positions):
                    selected.append(cc)

        if not selected:
            continue

        w1_bkc = _eval_weight_as_bkc(lin1, weight_feeds, eval_cache)  # (B1, K1, M1)
        x1_can = _get_canonical_x1_bnk(lin1)  # (B1, D, K1) or (D, K1)

        # Group batched merged-DB siblings that share identical (b_positions, db_order)
        # and have C >= 16 so they fuse into ONE horizontal run-grouped batched GEMM!
        fused_groups: dict[
            tuple[tuple[int, ...], tuple[str, str]], list[_ContractibleConsumer]
        ] = {}
        singles: list[_ContractibleConsumer] = []
        for cc in selected:
            if (
                lin1.has_batch
                and cc.db_order is not None
                and len(cc.b_positions) > 1
                and cc.z_lin.c_ext >= 16
            ):
                fused_groups.setdefault((cc.b_positions, cc.db_order), []).append(cc)
            else:
                singles.append(cc)

        # Emit horizontally fused batched sibling groups.
        for (b_pos, db_order), grp in fused_groups.items():
            if len(grp) == 1:
                singles.append(grp[0])
                continue
            w_eff_parts: list[typing.Any] = []
            c_offsets: list[tuple[int, int]] = []
            c_cur = 0
            ok_grp = True
            for cc in grp:
                w2_bkc = _eval_weight_as_bkc(cc.z_lin, weight_feeds, eval_cache)
                # w2_bkc has shape (1, M_sub, C2) for 2D shared W2.
                w1_sub = w1_bkc[list(b_pos)][:, :, list(cc.m_positions)]
                scale = float(lin1.coef * cc.z_lin.coef)
                w_eff = scale * np.einsum("bkm,mc->bkc", w1_sub, w2_bkc[0])
                if not np.all(np.isfinite(w_eff)):
                    ok_grp = False
                    break
                w_eff_parts.append(w_eff)
                c_offsets.append((c_cur, c_cur + cc.z_lin.c_ext))
                c_cur += cc.z_lin.c_ext
            if not ok_grp:
                singles.extend(grp)
                continue

            w_cat = np.concatenate(w_eff_parts, axis=2)  # (B_sel, K1, C_tot)
            x_sub = (
                x1_can
                if b_pos == tuple(range(b1))
                else tensor_ir.gather(x1_can, 0, b_pos)
            )
            b_idx, d_idx, k_idx = x_sub.spec.indices
            c_tot_idx = _generic_index(c_cur, "c")
            w_node = _make_batched_weight_node(
                w_cat,
                b_idx,
                k_idx,
                c_tot_idx,
                lin1.node.spec.dtype,
                feeds_out,
                used_names,
                "w_chain_fused",
            )
            y_fused = tensor_ir.einsum("bnk,bkc->bnc", x_sub, w_node)  # (B, D, C_tot)
            if db_order == ("D", "B"):
                y_ord = tensor_ir.transpose(y_fused, (1, 0, 2))  # (D, B, C_tot)
                d_s, b_s = int(d_idx.extent), len(b_pos)
            else:
                y_ord = y_fused  # (B, D, C_tot)
                d_s, b_s = len(b_pos), int(d_idx.extent)
            for cc, (c_lo, c_hi) in zip(grp, c_offsets, strict=True):
                sl = tensor_ir.slice_tensor(y_ord, ((0, d_s), (0, b_s), (c_lo, c_hi)))
                # Ensure output axis order matches z_lin (row_axis_out, c_axis_out).
                if (cc.z_lin.row_axis_out, cc.z_lin.c_axis_out) == (0, 1):
                    out_nd = tensor_ir.reshape(sl, cc.z_lin.node.spec.indices)
                else:
                    flat = tensor_ir.reshape(
                        sl,
                        (
                            _generic_index(d_s * b_s, "r"),
                            _generic_index(c_hi - c_lo, "c"),
                        ),
                    )
                    out_nd = _match_spec(
                        tensor_ir.transpose(flat, (1, 0)),
                        cc.z_lin.node.spec.indices,
                    )
                repl[cc.z_lin.node] = out_nd
                claimed_consumers.add(cc.z_lin.node)
                count += 1
            claimed_producers.add(nd)

        # Emit remaining individual contracted consumers.
        for cc in singles:
            z_lin = cc.z_lin
            w2_bkc = _eval_weight_as_bkc(z_lin, weight_feeds, eval_cache)
            w1_sub = w1_bkc[list(cc.b_positions)][:, :, list(cc.m_positions)]
            scale = float(lin1.coef * z_lin.coef)
            if w2_bkc.shape[0] == 1:
                w_eff = scale * np.einsum("bkm,mc->bkc", w1_sub, w2_bkc[0])
            else:
                w_eff = scale * np.einsum("bkm,bmc->bkc", w1_sub, w2_bkc)
            if not np.all(np.isfinite(w_eff)):
                continue

            if (
                len(cc.b_positions) == 1
                and not cc.has_explicit_batch_out
                and cc.db_order is None
            ):
                # Emit 2D einsum (D, K1) @ (K1, C2) -> (D, C2).
                if lin1.has_batch:
                    x_b = tensor_ir.gather(x1_can, 0, cc.b_positions)
                    x_2d = tensor_ir.reshape(
                        x_b, (x_b.spec.indices[1], x_b.spec.indices[2])
                    )
                else:
                    x_2d = x1_can
                k_idx = x_2d.spec.indices[1]
                c_idx = z_lin.node.spec.indices[z_lin.c_axis_out]
                w_node = _make_static_weight_input(
                    w_eff[0],
                    (k_idx, c_idx),
                    z_lin.node.spec.dtype,
                    feeds_out,
                    used_names,
                    "w_chain",
                )
                y_new = tensor_ir.einsum("nk,kc->nc", x_2d, w_node)
                if (z_lin.row_axis_out, z_lin.c_axis_out) != (0, 1):
                    y_new = tensor_ir.transpose(y_new, (1, 0))
                repl[z_lin.node] = _match_spec(y_new, z_lin.node.spec.indices)
            else:
                # Emit batched 3D einsum (B_sel, D, K1) @ (B_sel, K1, C2) -> (B_sel, D, C2).
                if lin1.has_batch:
                    x_sub = (
                        x1_can
                        if cc.b_positions == tuple(range(b1))
                        else tensor_ir.gather(x1_can, 0, cc.b_positions)
                    )
                else:
                    # Promote 2D (D, K1) -> (1, D, K1).
                    u1 = _generic_index(1, "b")
                    x_sub = tensor_ir.reshape(
                        x1_can,
                        _unique_indices(
                            (u1, x1_can.spec.indices[0], x1_can.spec.indices[1])
                        ),
                    )
                b_idx, d_idx, k_idx = x_sub.spec.indices
                c_idx = _generic_index(z_lin.c_ext, "c")
                w_node = _make_batched_weight_node(
                    w_eff,
                    b_idx,
                    k_idx,
                    c_idx,
                    z_lin.node.spec.dtype,
                    feeds_out,
                    used_names,
                    "w_chain",
                )
                y_b = tensor_ir.einsum("bnk,bkc->bnc", x_sub, w_node)
                if cc.db_order is not None:
                    y_ord = (
                        tensor_ir.transpose(y_b, (1, 0, 2))
                        if cc.db_order == ("D", "B")
                        else y_b
                    )
                    if (z_lin.row_axis_out, z_lin.c_axis_out) == (0, 1):
                        out_nd = tensor_ir.reshape(y_ord, z_lin.node.spec.indices)
                    else:
                        flat = tensor_ir.reshape(
                            y_ord,
                            (
                                _generic_index(
                                    int(d_idx.extent) * len(cc.b_positions), "r"
                                ),
                                c_idx,
                            ),
                        )
                        out_nd = _match_spec(
                            tensor_ir.transpose(flat, (1, 0)),
                            z_lin.node.spec.indices,
                        )
                    repl[z_lin.node] = out_nd
                else:
                    assert z_lin.batch_axis_out is not None
                    perm = [0, 0, 0]
                    perm[z_lin.batch_axis_out] = 0
                    perm[z_lin.row_axis_out] = 1
                    perm[z_lin.c_axis_out] = 2
                    y_ord = (
                        tensor_ir.transpose(y_b, tuple(perm))
                        if tuple(perm) != (0, 1, 2)
                        else y_b
                    )
                    repl[z_lin.node] = _match_spec(y_ord, z_lin.node.spec.indices)
            claimed_consumers.add(z_lin.node)
            claimed_producers.add(nd)
            count += 1

    return repl, count


def _pass_batched_linear_slice_shrink(
    program: Program,
    weight_feeds: typing.Mapping[str, typing.Any],
    feeds_out: dict[str, typing.Any],
    used_names: set[str],
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
    frozen_nodes: typing.AbstractSet[Node],
) -> tuple[dict[Node, Node], int]:
    """Shrink batched ``(B, D, K) @ (B, K, M)`` when all live consumers read ``B_sub < B``."""
    consumers = _build_consumers(program)
    out_set = set(program.outputs.values())
    eval_cache: dict[Node, typing.Any] = {}
    repl: dict[Node, Node] = {}
    count = 0

    for nd in program.nodes:
        lin1 = _match_linear_einsum(nd, sym_shapes, allowed_weights=frozen_nodes)
        if lin1 is None or not lin1.has_batch or lin1.batch_ext <= 1 or nd in out_set:
            continue

        # Walk downstream views until every branch either selects a strict batch
        # subset (via gather/slice on BATCH) or hits a non-view consumer.
        d_ext = int(nd.spec.shape[lin1.row_axis_out])
        init_tags: list[_AxisTag] = [
            _AxisTag("UNIT") for _ in range(len(nd.spec.indices))
        ]
        assert lin1.batch_axis_out is not None
        init_tags[lin1.batch_axis_out] = _AxisTag(
            "BATCH", positions=tuple(range(lin1.batch_ext))
        )
        init_tags[lin1.row_axis_out] = _AxisTag("DYN")
        init_tags[lin1.c_axis_out] = _AxisTag(
            "CHAN", positions=tuple(range(lin1.c_ext))
        )

        # Find the minimal cut of gather/slice nodes that strictly narrow BATCH!
        narrow_nodes: list[tuple[Node, tuple[_AxisTag, ...]]] = []
        queue: list[tuple[Node, tuple[_AxisTag, ...]]] = [(nd, tuple(init_tags))]
        visited: set[Node] = {nd}
        ok = True
        while queue and ok:
            cur, tags = queue.pop(0)
            if cur != nd and cur in out_set:
                ok = False
                break
            for cons in consumers.get(cur, ()):
                if cons.op in (
                    "reshape",
                    "transpose",
                    "slice",
                    "gather",
                    "indexed_gather",
                ):
                    nxt_tags = _propagate_view_tags(tags, cur, cons, d_ext)
                    if nxt_tags is None:
                        ok = False
                        break
                    # Check if batch positions narrowed strictly!
                    b_pos: tuple[int, ...] | None = None
                    for t in nxt_tags:
                        if t.kind in ("BATCH", "MERGED_DB"):
                            b_pos = t.positions
                            break
                    if b_pos is None:
                        ok = False
                        break
                    if len(set(b_pos)) < lin1.batch_ext:
                        narrow_nodes.append((cons, nxt_tags))
                    else:
                        if cons not in visited:
                            visited.add(cons)
                            queue.append((cons, nxt_tags))
                else:
                    # A non-view consumer uses all B slices -> cannot shrink!
                    ok = False
                    break

        if not ok or not narrow_nodes:
            continue

        # Collect union of used batch indices across all narrowed cut nodes.
        used_b_set: set[int] = set()
        for _, ntags in narrow_nodes:
            for t in ntags:
                if t.kind in ("BATCH", "MERGED_DB"):
                    used_b_set.update(t.positions)
        if not used_b_set or len(used_b_set) >= lin1.batch_ext:
            continue

        sorted_b = tuple(sorted(used_b_set))
        remap = {b: i for i, b in enumerate(sorted_b)}
        x1_can = _get_canonical_x1_bnk(lin1)  # (B, D, K)
        x_sub = tensor_ir.gather(x1_can, 0, sorted_b)  # (B_sub, D, K)
        w1_bkc = _eval_weight_as_bkc(lin1, weight_feeds, eval_cache)
        w_sub_arr = w1_bkc[list(sorted_b)]
        b_idx, _d_idx, k_idx = x_sub.spec.indices
        m_idx = _generic_index(lin1.c_ext, "m")
        w_sub_nd = _make_batched_weight_node(
            w_sub_arr,
            b_idx,
            k_idx,
            m_idx,
            nd.spec.dtype,
            feeds_out,
            used_names,
            "w_bshrink",
        )
        y_sub = tensor_ir.einsum(
            "bnk,bkm->bnm", x_sub, w_sub_nd, coefficient=lin1.coef
        )  # (B_sub, D, M)

        # Reconstruct each narrowed cut node directly from y_sub!
        local_repl: dict[Node, Node] = {}
        ok_emit = True
        for cut_nd, cut_tags in narrow_nodes:
            # Verify cut_tags only has UNIT, DYN, BATCH, CHAN (no split/merged yet).
            if any(t.kind not in ("UNIT", "DYN", "BATCH", "CHAN") for t in cut_tags):
                ok_emit = False
                break
            b_axes = [i for i, t in enumerate(cut_tags) if t.kind == "BATCH"]
            d_axes = [i for i, t in enumerate(cut_tags) if t.kind == "DYN"]
            c_axes = [i for i, t in enumerate(cut_tags) if t.kind == "CHAN"]
            if len(b_axes) != 1 or len(d_axes) != 1 or len(c_axes) != 1:
                ok_emit = False
                break
            b_ax, d_ax, c_ax = b_axes[0], d_axes[0], c_axes[0]
            b_sel = tuple(remap[b] for b in cut_tags[b_ax].positions)
            c_sel = cut_tags[c_ax].positions
            cur_v = y_sub
            if b_sel != tuple(range(len(sorted_b))):
                cur_v = tensor_ir.gather(cur_v, 0, b_sel)
            if c_sel != tuple(range(lin1.c_ext)):
                cur_v = tensor_ir.gather(cur_v, 2, c_sel)
            # Order (B, D, M) into the relative order of (b_ax, d_ax, c_ax).
            axis_order = sorted(
                ((b_ax, 0), (d_ax, 1), (c_ax, 2)), key=lambda item: item[0]
            )
            perm = tuple(src_i for _, src_i in axis_order)
            if perm != (0, 1, 2):
                cur_v = tensor_ir.transpose(cur_v, perm)
            local_repl[cut_nd] = tensor_ir.reshape(cur_v, cut_nd.spec.indices)

        if ok_emit:
            repl.update(local_repl)
            count += 1

    return repl, count


def _pass_shared_weight_batch_flatten(
    program: Program,
    sym_shapes: typing.Mapping[Node, tuple[SymDim, ...]],
) -> tuple[dict[Node, Node], int]:
    """Flatten shared-weight higher-rank linear maps ``(...k,kc->...c)`` to 2D GEMMs.

    When a static 2D weight ``W(K, C)`` (or ``(C, K)``) contracts with the last
    axis of a rank-``>= 3`` dynamic tensor ``X(*lead, K)`` whose leading axes
    contain at most one dynamic symbol (so ``X`` is row-major contiguous as
    ``(prod(lead), K)``), reshaping to 2D exposes a canonical unbatched GEMM
    for downstream fused tile-GEMM and cuBLAS/MMA lowering without changing
    floating-point semantics.
    """
    repl: dict[Node, Node] = {}
    count = 0

    for nd in program.nodes:
        if nd.op != "einsum" or len(nd.inputs) != 2:
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        labels = tuple(tuple(int(v) for v in lbl) for lbl in nd.attrs["labels"])
        out_lbl = tuple(int(v) for v in nd.attrs["output"])
        if len(labels) != 2:
            continue
        in0, in1 = nd.inputs
        st0 = all(d.is_static for d in sym_shapes[in0])
        st1 = all(d.is_static for d in sym_shapes[in1])
        if st1 and not st0:
            x_nd, w_nd = in0, in1
            x_lbl, w_lbl = labels[0], labels[1]
        elif st0 and not st1:
            x_nd, w_nd = in1, in0
            x_lbl, w_lbl = labels[1], labels[0]
        else:
            continue

        # Require rank(X) >= 3, rank(W) == 2 (shared across all leading axes of X),
        # matching leading labels between X and output, and last axis contraction.
        if (
            len(w_lbl) != 2
            or len(x_lbl) < 3
            or len(out_lbl) != len(x_lbl)
            or x_lbl[:-1] != out_lbl[:-1]
            or len(set(x_lbl)) != len(x_lbl)
            or len(set(w_lbl)) != 2
        ):
            continue
        k_sym = x_lbl[-1]
        c_sym = out_lbl[-1]
        if k_sym in out_lbl or c_sym in x_lbl[:-1]:
            continue
        if w_lbl == (k_sym, c_sym):
            w_transposed = False
        elif w_lbl == (c_sym, k_sym):
            w_transposed = True
        else:
            continue

        # Verify at most one dynamic symbol across leading axes of X (contiguous 2D M).
        lead_syms = [d for d in sym_shapes[x_nd][:-1] if not d.is_static]
        if len(lead_syms) != 1:
            continue
        # Skip trivial extent-1-only extra dims where a single dynamic dim already
        # dominates unless there is at least one non-unit static batch factor.
        lead_static = [d.factor for d in sym_shapes[x_nd][:-1] if d.is_static]
        if not any(f > 1 for f in lead_static):
            continue

        m_ext = math.prod(int(d) for d in x_nd.spec.shape[:-1])
        m_idx = _generic_index(m_ext, "m")
        k_idx = x_nd.spec.indices[-1]
        x_2d = tensor_ir.reshape(x_nd, _unique_indices((m_idx, k_idx)))
        w_eq = "ck" if w_transposed else "kc"
        coef = Fraction(*nd.attrs.get("coefficient", (1, 1)))
        y_2d = tensor_ir.einsum(f"mk,{w_eq}->mc", x_2d, w_nd, coefficient=coef)
        repl[nd] = tensor_ir.reshape(y_2d, nd.spec.indices)
        count += 1

    return repl, count


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def push_linear_maps(
    program: Program,
    weight_feeds: typing.Mapping[str, typing.Any],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]]
    | None = None,
    symbol_order: typing.Sequence[str] = (),
    index_target_symbols: typing.Mapping[str, str] | None = None,
    exclude_names: typing.Iterable[str] = (),
    allow_weight_folding: bool = True,
    allow_fp_reassociation: bool = False,
    max_rounds: int = 4,
) -> tuple[Program, dict[str, typing.Any], LinearMapPushStats]:
    """Run pre-AD linear-map pushing and algebraic contraction rewrites to fixpoint.

    Parameters
    ----------
    program
        Pre-AD TensorIR ``Program``.
    weight_feeds
        Frozen static weight values keyed by input name.
    dynamic_axes, symbol_order, index_target_symbols
        Optional dynamic-axis metadata used to determine exact symbolic
        cardinality relationships for scatter/gather pushing.
    exclude_names
        Input names (such as trainable parameters) that must never be folded
        or mutated. Scatter/gather pushing may still relocate linear maps
        using these inputs without altering their identities or gradients.
    allow_weight_folding
        Enable rules that materialize folded frozen weights (identity-residual
        folding, linear chain contraction, and batched slice shrinking).
    max_rounds
        Maximum fixed-point iterations.

    Returns
    -------
    ``(rewritten_program, updated_weight_feeds, stats)``
    """
    cur_prog = program
    cur_feeds: dict[str, typing.Any] = dict(weight_feeds)
    excluded = frozenset(exclude_names)
    total_stats = LinearMapPushStats()

    for _ in range(max(1, int(max_rounds))):
        round_changed = False
        used_names = (
            set(cur_feeds.keys())
            | set(excluded)
            | {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
        )

        # Phase 0: Linear distributivity across concat/add/scatter_add & common-weight factoring
        # (runs BEFORE scatter/gather push and batch flattening so split/factored maps amortize).
        sym_shapes, has_sym = _infer_symbolic_shapes(
            cur_prog, dynamic_axes, symbol_order, index_target_symbols
        )
        frozen_nodes = (
            _classify_frozen_static_nodes(cur_prog, cur_feeds, excluded, sym_shapes)
            if allow_weight_folding
            else set()
        )
        repl, n_dist, n_fac = _pass_linear_distributivity(
            cur_prog,
            sym_shapes,
            has_sym,
            index_target_symbols,
            frozen_nodes,
            feeds=cur_feeds,
            excluded=excluded,
            used_names=used_names,
            allow_weight_folding=allow_weight_folding,
        )
        if repl:
            cur_prog, cur_feeds = _rebuild_and_optimize(
                cur_prog, repl, cur_feeds, excluded
            )
            total_stats = total_stats + LinearMapPushStats(
                linear_distributivity_rewrites=n_dist,
                common_weight_factors=n_fac,
            )
            round_changed = True

        # Phase 1: Scatter-linear push (works for both frozen and trainable weights).
        sym_shapes, has_sym = _infer_symbolic_shapes(
            cur_prog, dynamic_axes, symbol_order, index_target_symbols
        )
        repl, n_sc = _pass_scatter_linear_push(
            cur_prog, sym_shapes, has_sym, index_target_symbols
        )
        if repl:
            cur_prog, cur_feeds = _rebuild_and_optimize(
                cur_prog, repl, cur_feeds, excluded
            )
            total_stats = total_stats + LinearMapPushStats(scatter_pushes=n_sc)
            round_changed = True

        # Phase 2: Gather-linear push (works for both frozen and trainable weights).
        sym_shapes, has_sym = _infer_symbolic_shapes(
            cur_prog, dynamic_axes, symbol_order, index_target_symbols
        )
        frozen_nodes = (
            _classify_frozen_static_nodes(cur_prog, cur_feeds, excluded, sym_shapes)
            if allow_weight_folding
            else set()
        )
        repl, n_ga = _pass_gather_linear_push(
            cur_prog, sym_shapes, has_sym, index_target_symbols, frozen_nodes
        )
        if repl:
            cur_prog, cur_feeds = _rebuild_and_optimize(
                cur_prog, repl, cur_feeds, excluded
            )
            total_stats = total_stats + LinearMapPushStats(gather_pushes=n_ga)
            round_changed = True

        # Phase 2b: Shared-weight batch flattening (preserves FP semantics & weights).
        sym_shapes, _ = _infer_symbolic_shapes(
            cur_prog, dynamic_axes, symbol_order, index_target_symbols
        )
        repl, n_fl = _pass_shared_weight_batch_flatten(cur_prog, sym_shapes)
        if repl:
            cur_prog, cur_feeds = _rebuild_and_optimize(
                cur_prog, repl, cur_feeds, excluded
            )
            total_stats = total_stats + LinearMapPushStats(
                shared_weight_batch_flattens=n_fl
            )
            round_changed = True

        if allow_weight_folding:
            # Phase 3: Identity-residual static linear folding (requires FP reassociation).
            if allow_fp_reassociation:
                sym_shapes, _ = _infer_symbolic_shapes(
                    cur_prog, dynamic_axes, symbol_order, index_target_symbols
                )
                frozen_nodes = _classify_frozen_static_nodes(
                    cur_prog, cur_feeds, excluded, sym_shapes
                )
                used_names = (
                    set(cur_feeds.keys())
                    | set(excluded)
                    | {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
                )
                repl, n_id = _pass_identity_residual_fold(
                    cur_prog, cur_feeds, cur_feeds, used_names, sym_shapes, frozen_nodes
                )
                if repl:
                    cur_prog, cur_feeds = _rebuild_and_optimize(
                        cur_prog, repl, cur_feeds, excluded
                    )
                    total_stats = total_stats + LinearMapPushStats(
                        identity_residual_folds=n_id
                    )
                    round_changed = True

            # Phase 4: Static linear chain contraction.
            sym_shapes, _ = _infer_symbolic_shapes(
                cur_prog, dynamic_axes, symbol_order, index_target_symbols
            )
            frozen_nodes = _classify_frozen_static_nodes(
                cur_prog, cur_feeds, excluded, sym_shapes
            )
            used_names = (
                set(cur_feeds.keys())
                | set(excluded)
                | {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
            )
            repl, n_ch = _pass_linear_chain_contractions(
                cur_prog, cur_feeds, cur_feeds, used_names, sym_shapes, frozen_nodes
            )
            if repl:
                cur_prog, cur_feeds = _rebuild_and_optimize(
                    cur_prog, repl, cur_feeds, excluded
                )
                total_stats = total_stats + LinearMapPushStats(
                    linear_chain_contractions=n_ch
                )
                round_changed = True

            # Phase 5: Batched linear slice shrinking.
            sym_shapes, _ = _infer_symbolic_shapes(
                cur_prog, dynamic_axes, symbol_order, index_target_symbols
            )
            frozen_nodes = _classify_frozen_static_nodes(
                cur_prog, cur_feeds, excluded, sym_shapes
            )
            used_names = (
                set(cur_feeds.keys())
                | set(excluded)
                | {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
            )
            repl, n_bs = _pass_batched_linear_slice_shrink(
                cur_prog, cur_feeds, cur_feeds, used_names, sym_shapes, frozen_nodes
            )
            if repl:
                cur_prog, cur_feeds = _rebuild_and_optimize(
                    cur_prog, repl, cur_feeds, excluded
                )
                total_stats = total_stats + LinearMapPushStats(
                    batched_linear_slice_shrinks=n_bs
                )
                round_changed = True

        if not round_changed:
            break

    return cur_prog, cur_feeds, total_stats
