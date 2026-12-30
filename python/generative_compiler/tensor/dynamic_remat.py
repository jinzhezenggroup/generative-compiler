"""Selective rematerialization of long-lived dynamic-extent intermediates.

In reverse-mode AD graphs with high-fanout dynamic axes (for example, an
edge-like symbol ``S_big`` fed by ``runtime_indexed_select`` from a much
smaller node-like symbol ``S_small``), forward-pass intermediates on ``S_big``
often stay live across thousands of steps until their backward consumers,
inflating peak dynamic arena memory by 2x-4x.

This pass operates on the post-CSE flat step list inside :func:`plan_cuda` so
downstream common-subexpression elimination never merges rematerialized clones
back into their forward producers. A long-lived ``S_big`` step ``u`` that spans
the peak-memory point is cloned immediately before its late consumer cluster
whenever ``u`` has a small pure recomputation cone whose leaves are either
static, on a smaller dynamic symbol, or already live through the late cluster.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from .dynamic_symbolic import (
    DynamicAxisSpec,
    SymDim,
    _sym_product,
    propagate_symbolic_shapes,
)
from .ir import COMPARISONS, LOGICAL_OPS, Node

# Pure, low-cost operators eligible for Tier-1 (zero-contraction) remat cones.
_CHEAP_REMAT_OPS = (
    frozenset(
        (
            "runtime_indexed_select",
            "gather",
            "slice",
            "reshape",
            "transpose",
            "broadcast",
            "concat",
            "add",
            "subtract",
            "multiply",
            "divide",
            "negate",
            "where",
            "cast",
            "stop_gradient",
            "tanh",
            "exp",
            "sqrt",
            "sin",
            "cos",
            "log",
            "power",
        )
    )
    | COMPARISONS
    | LOGICAL_OPS
)

# Cheap view ops whose virtualized outputs do not contribute standalone HBM.
_TRIVIAL_VIEW_OPS = frozenset(("reshape", "transpose", "broadcast", "slice", "stop_gradient"))


@dataclass(frozen=True)
class _StepProxy:
    node: Node
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class _PlanProxy:
    steps: tuple[_StepProxy, ...]
    inputs: tuple[int, ...]


def _infer_step_sym_shapes(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
) -> list[tuple[SymDim, ...]]:
    """Propagate symbolic shapes across a flat ``(Node, operand_indices)`` list."""
    proxy = _PlanProxy(tuple(_StepProxy(nd, ops) for nd, ops in nodes), inputs)
    sym_shapes, _ = propagate_symbolic_shapes(
        proxy,
        dynamic_axes,
        symbol_order,
        index_target_symbols=index_target_symbols,
    )
    return sym_shapes


def _pick_fanout_symbol(
    nodes: list[tuple[Node, tuple[int, ...]]],
    sym_shapes: list[tuple[SymDim, ...]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
) -> str | None:
    """Identify the dominant high-fanout dynamic symbol, if any.

    Prefers a dynamic symbol that indexes into a distinct target symbol via
    ``runtime_indexed_select`` (or ``index_target_symbols``), falling back to
    the dynamic symbol with the largest summed bytes-per-unit across steps.
    """
    if not symbol_order:
        return None
    fanout_syms: set[str] = set()
    if index_target_symbols:
        for i, (nd, _) in enumerate(nodes):
            if nd.op == "input":
                name = nd.attrs.get("name")
                tgt = index_target_symbols.get(name) if isinstance(name, str) else None
                if tgt is not None:
                    p = _sym_product(sym_shapes[i])
                    if p.sym is not None and p.sym != tgt:
                        fanout_syms.add(p.sym)
    for _i, (nd, ops) in enumerate(nodes):
        if nd.op == "runtime_indexed_select" and len(ops) >= 2:
            src_sym = _sym_product(sym_shapes[ops[0]]).sym
            idx_sym = _sym_product(sym_shapes[ops[1]]).sym
            if src_sym is not None and idx_sym is not None and idx_sym != src_sym:
                fanout_syms.add(idx_sym)
    candidates = fanout_syms if fanout_syms else set(symbol_order)
    totals: dict[str, int] = dict.fromkeys(candidates, 0)
    for i, (nd, _) in enumerate(nodes):
        p = _sym_product(sym_shapes[i])
        if p.sym in totals:
            totals[p.sym] += int(p.factor * nd.spec.itemsize)
    best_sym = max(totals, key=lambda s: totals[s])
    return best_sym if totals[best_sym] > 0 else None


def _is_small_per_unit_einsum(
    nd: Node,
    ops: tuple[int, ...],
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    big_sym: str,
    max_macs: int = 262144,
) -> bool:
    """Return True if ``nd`` is a small per-unit batched contraction on ``big_sym``."""
    if nd.op != "einsum" or len(ops) != 2:
        return False
    out_sh = sym_shapes[step_idx]
    if not out_sh or out_sh[0].sym != big_sym or out_sh[0].factor != 1:
        return False
    if not all(d.is_static for d in out_sh[1:]):
        return False
    out_lbls = tuple(nd.attrs["output"])
    in_lbls = tuple(tuple(lbls) for lbls in nd.attrs["labels"])
    if len(out_lbls) != len(out_sh):
        return False
    batch_lbl = out_lbls[0]
    dim_sizes: dict[int, int] = {}
    for ch, lbls in zip(ops, in_lbls, strict=True):
        csh = sym_shapes[ch]
        if len(csh) != len(lbls):
            return False
        for lbl, dim in zip(lbls, csh, strict=True):
            if lbl == batch_lbl:
                if dim.sym != big_sym or dim.factor != 1:
                    return False
            else:
                if not dim.is_static:
                    return False
                dim_sizes[lbl] = dim.factor
    macs = 1
    for ext in dim_sizes.values():
        macs *= ext
    return 0 < macs <= max_macs


def _run_remat_round(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
    big_sym: str,
    trigger_peak_bpu: int,
    allow_einsum: bool,
    min_bpu: int = 256,
    min_gap: int = 120,
    max_cone_nodes: int = 14,
    cluster_window: int = 80,
) -> tuple[list[tuple[Node, tuple[int, ...]]], tuple[int, ...], tuple[tuple[str, int], ...], int, bool]:
    """Execute one selective rematerialization round over the flat step list."""
    n_steps = len(nodes)
    sym_shapes = _infer_step_sym_shapes(
        nodes, inputs, dynamic_axes, symbol_order, index_target_symbols
    )
    step_sym: list[str | None] = []
    step_bpu: list[int] = []
    for i, (nd, _) in enumerate(nodes):
        p = _sym_product(sym_shapes[i])
        step_sym.append(p.sym)
        step_bpu.append(int(p.factor * nd.spec.itemsize) if p.sym == big_sym else 0)

    uses: list[list[int]] = [[] for _ in range(n_steps)]
    for i, (_, ops) in enumerate(nodes):
        for ch in ops:
            uses[ch].append(i)
    output_set = {idx for _, idx in outputs}
    for idx in output_set:
        uses[idx].append(n_steps)
    last_use = [max(u) if u else i for i, u in enumerate(uses)]

    # Compute exact live big_sym bytes-per-unit curve (excluding trivial zero-copy views
    # unless their operand is a non-contiguous transpose, which forces materialization).
    diff = [0] * (n_steps + 2)
    for i, (nd, ops) in enumerate(nodes):
        bpu = step_bpu[i]
        if bpu <= 0 or nd.op in ("input", "constant"):
            continue
        if nd.op in _TRIVIAL_VIEW_OPS and not (
            nd.op == "reshape" and ops and nodes[ops[0]][0].op == "transpose"
        ):
            continue
        diff[i] += bpu
        diff[min(last_use[i], n_steps) + 1] -= bpu

    peak_bpu = 0
    peak_t = 0
    cur = 0
    for t in range(n_steps):
        cur += diff[t]
        if cur > peak_bpu:
            peak_bpu = cur
            peak_t = t

    if peak_bpu < trigger_peak_bpu:
        return nodes, inputs, outputs, peak_bpu, False

    def _find_cone(
        root: int, cluster_last: int
    ) -> list[int] | None:
        """Build topological remat cone for ``root`` using only cheap/already-live leaves."""
        cone_set: set[int] = set()
        einsum_count = 0

        def _visit(idx: int) -> bool:
            nonlocal einsum_count
            if idx in cone_set:
                return True
            if len(cone_set) >= max_cone_nodes:
                return False
            nd, ops = nodes[idx]
            if nd.op in ("input", "constant"):
                return True
            # Stop at non-big_sym tensors (static or small symbol like N) — cheap to keep live.
            if idx != root and step_sym[idx] != big_sym:
                return True
            # Stop at big_sym tensors already live through cluster_last (0 extra live memory).
            if idx != root and last_use[idx] >= cluster_last:
                return True
            if nd.op in _CHEAP_REMAT_OPS:
                pass
            elif allow_einsum and _is_small_per_unit_einsum(
                nd, ops, idx, sym_shapes, big_sym
            ):
                einsum_count += 1
                if einsum_count > 1:
                    return False
            else:
                return False
            cone_set.add(idx)
            for ch in ops:
                if not _visit(ch):
                    return False
            return True

        if not _visit(root) or root not in cone_set:
            return None
        return sorted(cone_set)

    # Identify candidates spanning peak_t with a clean early/late use gap.
    # Process largest buffers first; maintain planned remat actions per late cluster.
    candidates: list[tuple[int, int]] = []
    for i, (nd, _) in enumerate(nodes):
        bpu = step_bpu[i]
        if (
            bpu < min_bpu
            or i in output_set
            or nd.op in ("input", "constant")
            or not (i < peak_t < last_use[i])
        ):
            continue
        candidates.append((bpu, i))
    candidates.sort(key=lambda x: (-x[0], x[1]))

    # Track which original steps are planned to be rematerialized before each target step.
    # Each insertion record: target_pos -> list of (orig_root, cone_steps, consumer_set)
    inserts_by_pos: dict[int, list[tuple[int, list[int], set[int]]]] = {}
    rewired_uses: dict[tuple[int, int], int] = {}  # (consumer_step, orig_step) -> target_pos
    chosen_roots: set[int] = set()

    for _, u in candidates:
        u_uses = sorted(set(uses[u]))
        if not u_uses or u_uses[-1] >= n_steps:
            continue
        # Partition uses around peak_t: all uses >= peak_t - 40 that are separated
        # from earlier uses by >= min_gap (or all uses if u has no early uses before peak_t).
        early = [p for p in u_uses if p < peak_t - 40]
        late = [p for p in u_uses if p >= peak_t - 40]
        if not late:
            continue
        if early and (late[0] - early[-1]) < min_gap:
            continue
        if not early and (late[0] - u) < min_gap:
            continue
        # Group late uses into tight clusters (usually 1 cluster per backward layer).
        clusters: list[list[int]] = []
        for p in late:
            if not clusters or (p - clusters[-1][-1]) > cluster_window:
                clusters.append([p])
            else:
                clusters[-1].append(p)
        # Validate cones for EVERY late cluster (otherwise u still lives past peak_t!).
        cluster_cones: list[tuple[int, list[int], set[int]]] = []
        all_ok = True
        for cl in clusters:
            cl_first, cl_last = cl[0], cl[-1]
            cone = _find_cone(u, cl_last)
            if cone is None:
                all_ok = False
                break
            cluster_cones.append((cl_first, cone, set(cl)))
        if not all_ok:
            continue
        # Commit all clusters for u.
        chosen_roots.add(u)
        for cl_first, cone, cl_set in cluster_cones:
            inserts_by_pos.setdefault(cl_first, []).append((u, cone, cl_set))
            for c_step in cl_set:
                rewired_uses[(c_step, u)] = cl_first

    if not chosen_roots:
        return nodes, inputs, outputs, peak_bpu, False

    # Rebuild the flat step list in a single exact topological pass, deduplicating
    # shared cloned cone nodes that land within `cluster_window` steps of each other.
    new_nodes: list[tuple[Node, tuple[int, ...]]] = []
    old_to_new: list[int] = [-1] * n_steps
    # Recent clones: orig_idx -> (new_cloned_idx, orig_target_pos)
    recent_clones: dict[int, tuple[int, int]] = {}
    # Active rewire map for consumer step c: (c, orig_u) -> new_cloned_idx
    consumer_override: dict[tuple[int, int], int] = {}

    for old_i in range(n_steps):
        if old_i in inserts_by_pos:
            for orig_u, cone, cl_set in inserts_by_pos[old_i]:
                local_map: dict[int, int] = {}
                for c_orig in cone:
                    prev = recent_clones.get(c_orig)
                    if prev is not None and (old_i - prev[1]) <= cluster_window:
                        local_map[c_orig] = prev[0]
                        continue
                    c_nd, c_ops = nodes[c_orig]
                    remapped_ops = tuple(
                        local_map[ch] if ch in local_map else old_to_new[ch]
                        for ch in c_ops
                    )
                    new_idx = len(new_nodes)
                    new_nodes.append((c_nd, remapped_ops))
                    local_map[c_orig] = new_idx
                    recent_clones[c_orig] = (new_idx, old_i)
                cloned_u = local_map[orig_u]
                for c_step in cl_set:
                    consumer_override[(c_step, orig_u)] = cloned_u

        nd, ops = nodes[old_i]
        remapped = tuple(
            consumer_override.get((old_i, ch), old_to_new[ch]) for ch in ops
        )
        old_to_new[old_i] = len(new_nodes)
        new_nodes.append((nd, remapped))

    new_inputs = tuple(old_to_new[i] for i in inputs)
    new_outputs = tuple((name, old_to_new[idx]) for name, idx in outputs)
    return new_nodes, new_inputs, new_outputs, peak_bpu, True


def rematerialize_long_lived_dynamic_steps(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    tier1_trigger_bpu: int = 16384,
    tier2_trigger_bpu: int = 24576,
) -> tuple[list[tuple[Node, tuple[int, ...]]], tuple[int, ...], tuple[tuple[str, int], ...]]:
    """Selectively rematerialize long-lived dynamic intermediates across peak memory.

    Runs up to two lightweight rounds:
    1. Tier 1 (pure gather/view/elementwise cones, zero contraction recomputation)
       when peak live bytes per fanout unit reaches ``tier1_trigger_bpu``.
    2. Tier 2 (allowing up to one small per-unit batched contraction per cone)
       when peak live bytes per fanout unit still exceeds ``tier2_trigger_bpu``
       after Tier 1.
    """
    if not dynamic_axes or not symbol_order or len(nodes) < 256:
        return nodes, inputs, outputs
    try:
        sym_shapes = _infer_step_sym_shapes(
            nodes, inputs, dynamic_axes, symbol_order, index_target_symbols
        )
    except ValueError:
        return nodes, inputs, outputs

    big_sym = _pick_fanout_symbol(
        nodes, sym_shapes, symbol_order, index_target_symbols
    )
    if big_sym is None:
        return nodes, inputs, outputs

    # Estimate initial peak live big_sym pressure to decide whether to run a single
    # unified Tier-1+Tier-2 pass (avoiding duplicate remat clones across separate
    # rounds in the same backward layer) or Tier-1 only.
    n_steps = len(nodes)
    uses_init: list[list[int]] = [[] for _ in range(n_steps)]
    for i, (_, ops) in enumerate(nodes):
        for ch in ops:
            uses_init[ch].append(i)
    for _, idx in outputs:
        uses_init[idx].append(n_steps)
    diff_init = [0] * (n_steps + 2)
    for i, (nd, ops) in enumerate(nodes):
        if nd.op in ("input", "constant"):
            continue
        p = _sym_product(sym_shapes[i])
        if p.sym != big_sym:
            continue
        if nd.op in _TRIVIAL_VIEW_OPS and not (
            nd.op == "reshape" and ops and nodes[ops[0]][0].op == "transpose"
        ):
            continue
        b = int(p.factor * nd.spec.itemsize)
        lu = max(uses_init[i]) if uses_init[i] else i
        diff_init[i] += b
        diff_init[min(lu, n_steps) + 1] -= b
    cur = init_peak = 0
    for d in diff_init:
        cur += d
        if cur > init_peak:
            init_peak = cur

    if init_peak < tier1_trigger_bpu:
        return nodes, inputs, outputs

    # Single unified pass with wide cluster_window=180 so all consumers in the
    # same backward layer share one cloned cone instead of recomputing it multiple times.
    allow_tier2 = init_peak >= tier2_trigger_bpu
    nodes, inputs, outputs, _, changed = _run_remat_round(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        big_sym=big_sym,
        trigger_peak_bpu=tier1_trigger_bpu,
        allow_einsum=allow_tier2,
        cluster_window=180,
    )
    if changed:
        nodes, inputs, outputs, _, _ = _run_remat_round(
            nodes,
            inputs,
            outputs,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            big_sym=big_sym,
            trigger_peak_bpu=tier2_trigger_bpu,
            allow_einsum=False,
            cluster_window=180,
        )
    return nodes, inputs, outputs
