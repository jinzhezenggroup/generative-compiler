"""Layer 3 automatic Pre-AD CSR region outliner (``outline_csr_regions``).

Leverages :func:`~generative_compiler.opt.graph_macro_tile.analyze_graph_message_macro_tiles`
to structurally identify maximal single-hop CSR message-passing regions (including
receiver-local segmented reductions such as ``runtime_indexed_max`` and
``runtime_indexed_scatter_add``) and outlines them into structured
:func:`~generative_compiler.ir.region.region_call` nodes BEFORE
``transpose_program()`` shatters the graph into flat SSA.

Strictly Layer 3: depends only on Layers 0–3 (``ir``, ``ad``, ``opt``) with
zero backend or framework imports.
"""

from __future__ import annotations

import typing
from collections import deque
from dataclasses import dataclass, replace

from ..ir.ir import Node, infer_node_spec, input_tensor
from ..ir.program import Program
from ..ir.region import RegionPolicy, region_call_multi
from .graph_macro_tile import (
    _program_to_flat_steps,
    _unwrap_index_root,
    analyze_graph_message_macro_tiles,
)

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ..ir.dynamic_symbolic import DynamicAxisSpec

__all__ = ["outline_csr_regions"]


@dataclass(frozen=True)
class _OutlinedTileSpec:
    tile_id: int
    step_set: frozenset[int]
    ext_inputs: tuple[int, ...]
    ext_outputs: tuple[int, ...]
    in_names: tuple[str, ...]
    out_names: tuple[str, ...]
    body_program: Program
    policy: RegionPolicy


def _make_convex_step_set(
    initial_steps: set[int],
    nodes: Sequence[tuple[Node, tuple[int, ...]]],
    consumers: Sequence[Sequence[int]],
    claimed: set[int],
) -> set[int] | None:
    """Expand ``initial_steps`` to its minimal convex closure in the DAG.

    Returns ``None`` if closing the set would absorb an ``input``/``constant``
    node or overlap any already-claimed tile step.
    """
    step_set = set(initial_steps)
    while True:
        # Forward reachability outside step_set from step_set.
        reach_fwd: set[int] = set()
        q: deque[int] = deque()
        for u in step_set:
            for c in consumers[u]:
                if c not in step_set and c not in reach_fwd:
                    reach_fwd.add(c)
                    q.append(c)
        while q:
            cur = q.popleft()
            for c in consumers[cur]:
                if c not in step_set and c not in reach_fwd:
                    reach_fwd.add(c)
                    q.append(c)

        # Backward reachability outside step_set from step_set.
        reach_bwd: set[int] = set()
        qb: deque[int] = deque()
        for u in step_set:
            for ch in nodes[u][1]:
                if ch not in step_set and ch not in reach_bwd:
                    reach_bwd.add(ch)
                    qb.append(ch)
        while qb:
            cur = qb.popleft()
            for ch in nodes[cur][1]:
                if ch not in step_set and ch not in reach_bwd:
                    reach_bwd.add(ch)
                    qb.append(ch)

        between = reach_fwd & reach_bwd
        if not between:
            return step_set
        for v in between:
            if v in claimed or nodes[v][0].op in ("input", "constant"):
                return None
        step_set |= between


def _find_secondary_index_root(
    step_set: set[int],
    nodes: Sequence[tuple[Node, tuple[int, ...]]],
    dst_root: int,
) -> int | None:
    """Find the primary non-receiver int64 index map (e.g. sender ``src_idx``)."""
    counts: dict[int, int] = {}
    for u in sorted(step_set):
        nd, ops = nodes[u]
        if nd.op in ("runtime_indexed_select", "runtime_indexed_scatter_add"):
            maps = ops[1:]
        elif nd.op == "runtime_indexed_max":
            maps = ops[2:]
        else:
            continue
        for m in maps:
            root = _unwrap_index_root(nodes, m)
            if root != dst_root and nodes[root][0].spec.dtype == "int64":
                counts[root] = counts.get(root, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]


def _locate_index_input_pos(
    ext_inputs: Sequence[int],
    nodes: Sequence[tuple[Node, tuple[int, ...]]],
    target_root: int,
) -> int | None:
    """Return the positional index in ``ext_inputs`` corresponding to ``target_root``."""
    for pos, ch in enumerate(ext_inputs):
        if ch == target_root or _unwrap_index_root(nodes, ch) == target_root:
            return pos
    return None


def _unique_name(base: str, used: set[str]) -> str:
    cand = base
    suffix = 0
    while cand in used:
        suffix += 1
        cand = f"{base}_{suffix}"
    used.add(cand)
    return cand


def outline_csr_regions(
    program: Program,
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]],
    symbol_order: Sequence[str],
    index_target_symbols: Mapping[str, str] | None = None,
    save_node_stats: bool = True,
    remat_edge_intermediates: bool = True,
    outline_backward_tiles: bool = False,
) -> Program:
    """Outline maximal single-hop CSR message-passing regions into ``region_call`` ops.

    Uses :func:`analyze_graph_message_macro_tiles` to discover single-hop
    ``(edge_sym, node_sym, dst_idx)`` tiles, verifies DAG convexity, and wraps
    each tile in a :func:`region_call_multi` node with
    ``RegionPolicy(kind="csr_tile_fwd", ...)`` prior to ``transpose_program()``.

    Returns ``program`` unchanged if no qualifying CSR message-passing tiles
    are detected.
    """
    if not isinstance(program, Program):
        raise TypeError("outline_csr_regions requires a TensorIR Program")
    if not dynamic_axes or not symbol_order:
        return program
    if any(nd.op == "region_call" for nd in program.live_nodes):
        return program

    edge_sym, node_sym, dst_idx_step, tiles = analyze_graph_message_macro_tiles(
        program,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
    )
    if (
        not tiles
        or edge_sym is None
        or node_sym is None
        or dst_idx_step is None
    ):
        return program

    nodes, _inputs, outputs = _program_to_flat_steps(program)
    n_steps = len(nodes)
    consumers: list[list[int]] = [[] for _ in range(n_steps)]
    for i, (_, ops) in enumerate(nodes):
        for ch in ops:
            consumers[ch].append(i)
    output_steps = {idx for _, idx in outputs}

    claimed: set[int] = set()
    outlined_specs: list[_OutlinedTileSpec] = []

    for tile in tiles:
        if tile.direction != "forward" and not outline_backward_tiles:
            continue
        if not tile.terminal_reductions and not tile.internal_reductions:
            continue
        initial_set = set(tile.step_indices)
        if not initial_set or (initial_set & claimed):
            continue
        convex_set = _make_convex_step_set(initial_set, nodes, consumers, claimed)
        if convex_set is None:
            continue

        ext_in_set: set[int] = set()
        for u in convex_set:
            for ch in nodes[u][1]:
                if ch not in convex_set and nodes[ch][0].op != "constant":
                    ext_in_set.add(ch)
        ext_inputs = tuple(sorted(ext_in_set))

        ext_outputs = tuple(
            u
            for u in sorted(convex_set)
            if u in output_steps or any(c not in convex_set for c in consumers[u])
        )
        if not ext_outputs:
            continue

        dst_root = _unwrap_index_root(nodes, tile.dst_index_step)
        dst_pos = _locate_index_input_pos(ext_inputs, nodes, dst_root)
        src_root = _find_secondary_index_root(convex_set, nodes, dst_root)
        src_pos = (
            _locate_index_input_pos(ext_inputs, nodes, src_root)
            if src_root is not None
            else None
        )

        # Build self-contained body Program for this tile.
        used_in_names: set[str] = set()
        in_names_list: list[str] = []
        body_map: dict[int, Node] = {}
        for pos, ch in enumerate(ext_inputs):
            orig_nd = nodes[ch][0]
            base_nm = (
                orig_nd.attrs["name"]
                if orig_nd.op == "input"
                else f"r_in_{pos}"
            )
            in_nm = _unique_name(base_nm, used_in_names)
            in_names_list.append(in_nm)
            body_map[ch] = input_tensor(in_nm, replace(orig_nd.spec, role="input"))

        for u in sorted(convex_set):
            nd, ops = nodes[u]
            new_ops_list: list[Node] = []
            for ch in ops:
                if ch in body_map:
                    new_ops_list.append(body_map[ch])
                elif nodes[ch][0].op == "constant":
                    new_ops_list.append(nodes[ch][0])
                else:
                    raise RuntimeError(
                        f"internal error: unresolved external operand step {ch} in CSR tile {tile.tile_id}"
                    )
            new_ops = tuple(new_ops_list)
            inferred = infer_node_spec(nd.op, new_ops, nd.attrs, nd.spec)
            if new_ops == nd.inputs and inferred == nd.spec:
                body_map[u] = nd
            else:
                body_map[u] = Node(nd.op, new_ops, inferred, nd.attributes)

        out_names = tuple(f"out_{j}" for j in range(len(ext_outputs)))
        body_prog = Program(
            {out_names[j]: body_map[u] for j, u in enumerate(ext_outputs)}
        )
        policy = RegionPolicy(
            kind="csr_tile_fwd" if tile.direction == "forward" else "csr_tile_vjp",
            edge_sym=tile.edge_sym,
            node_sym=tile.node_sym,
            dst_idx_input=dst_pos,
            src_idx_input=src_pos,
            save_node_stats=save_node_stats,
            remat_edge_intermediates=remat_edge_intermediates,
        )
        claimed |= convex_set
        outlined_specs.append(
            _OutlinedTileSpec(
                tile_id=tile.tile_id,
                step_set=frozenset(convex_set),
                ext_inputs=ext_inputs,
                ext_outputs=ext_outputs,
                in_names=tuple(in_names_list),
                out_names=out_names,
                body_program=body_prog,
                policy=policy,
            )
        )

    if not outlined_specs:
        return program

    # Emit the outlined Program in condensation-DAG topological order.
    # Each super-node is either ("step", i) for non-tile steps or ("tile", t_idx).
    step_to_tile: dict[int, int] = {}
    for t_idx, spec in enumerate(outlined_specs):
        for u in spec.step_set:
            step_to_tile[u] = t_idx

    SuperNode = tuple[str, int]
    super_nodes: list[SuperNode] = []
    for i in range(n_steps):
        if i not in step_to_tile:
            super_nodes.append(("step", i))
    for t_idx in range(len(outlined_specs)):
        super_nodes.append(("tile", t_idx))

    def _owner(st: int) -> SuperNode:
        return ("tile", step_to_tile[st]) if st in step_to_tile else ("step", st)

    succ: dict[SuperNode, set[SuperNode]] = {sn: set() for sn in super_nodes}
    indeg: dict[SuperNode, int] = {sn: 0 for sn in super_nodes}

    for i in range(n_steps):
        if i in step_to_tile:
            continue
        dst_sn: SuperNode = ("step", i)
        for ch in nodes[i][1]:
            src_sn = _owner(ch)
            if src_sn != dst_sn and dst_sn not in succ[src_sn]:
                succ[src_sn].add(dst_sn)
                indeg[dst_sn] += 1

    for t_idx, spec in enumerate(outlined_specs):
        dst_sn = ("tile", t_idx)
        for ch in spec.ext_inputs:
            src_sn = _owner(ch)
            if src_sn != dst_sn and dst_sn not in succ[src_sn]:
                succ[src_sn].add(dst_sn)
                indeg[dst_sn] += 1

    ready: deque[SuperNode] = deque(sn for sn in super_nodes if indeg[sn] == 0)
    topo_order: list[SuperNode] = []
    while ready:
        sn = ready.popleft()
        topo_order.append(sn)
        for nxt in sorted(succ[sn]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)

    if len(topo_order) != len(super_nodes):
        # Defensive guard: never emit a cyclic graph.
        return program

    outer_map: dict[int, Node] = {}
    for kind, idx in topo_order:
        if kind == "step":
            nd, ops = nodes[idx]
            if nd.op in ("input", "constant"):
                outer_map[idx] = nd
            else:
                new_ops = tuple(outer_map[ch] for ch in ops)
                inferred = infer_node_spec(nd.op, new_ops, nd.attrs, nd.spec)
                if new_ops == nd.inputs and inferred == nd.spec:
                    outer_map[idx] = nd
                else:
                    outer_map[idx] = Node(nd.op, new_ops, inferred, nd.attributes)
        else:
            spec = outlined_specs[idx]
            call_inputs = tuple(outer_map[ch] for ch in spec.ext_inputs)
            emitted = region_call_multi(
                spec.body_program,
                call_inputs,
                input_names=spec.in_names,
                output_names=spec.out_names,
                policy=spec.policy,
                name=f"csr_hop_{spec.tile_id}",
            )
            for j, u in enumerate(spec.ext_outputs):
                outer_map[u] = emitted[j]

    return Program(
        {name: outer_map[idx] for name, idx in outputs},
        provenance=program.provenance,
    )
