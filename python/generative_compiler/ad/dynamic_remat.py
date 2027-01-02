"""Symbolic Min-Cut Block Rematerialization for dynamic-extent TensorIR graphs.

In reverse-mode (first- or second-order) AD graphs with a high-cardinality
dynamic axis ``S_big`` (for example, an edge axis fed via
``runtime_indexed_select`` from a lower-cardinality node axis ``S_small``, or
any high-fanout dynamic axis separated by reduction barriers), intermediate
``S_big`` activations produced in earlier phases often remain live across
synchronizing barriers into late backward phases. Because their lifetimes cross
L2-chunked segment boundaries, those tensors cannot be capped to the L2 chunk
working set and must be materialized in HBM, inflating both VRAM and HBM
bandwidth by 2x-10x.

This pass operates on the post-CSE flat topological step list inside
:func:`~generative_compiler.tensor.cuda_plan.plan_cuda` so downstream CSE never
re-merges rematerialized clones into forward producers. It consists of three
general, model-agnostic stages:

1. **Monotonic Phase Grouping**: Assigns every step its exact barrier-crossing
   phase ``e_phase`` (count of ``S_big -> non-S_big -> S_big`` transitions) and
   sub-phase ``(setup, S_big compute, S_big->non-S_big reductions, non-S_big
   post-ops)``, which is provably monotonic along every DAG edge. Stably
   grouping by ``(e_phase, sub_phase)`` eliminates DFS phase interleaving so
   every phase aligns 1-to-1 with an L2-chunkable streaming segment.
2. **Exact s-t Min-Cut Block Checkpointing**: Processing late phases in reverse
   order, constructs a directed vertex-cut flow network over the backward
   ``S_big``-independent ancestor subgraph of each phase's cross-phase inputs.
   Each node balances its saved HBM bytes (write + read + VRAM when killed)
   against its hardware-roofline equivalent recomputation cost
   ``ceil(flops / ai_target) + per_node_overhead``, with non-``S_big``/input
   leaves at zero cost. Solving exact max-flow (Dinic) automatically discovers
   both cheap full ``O(S_small)`` recomputation cones and narrow residual
   ``S_big`` checkpoint cuts, inserting one shared remat block immediately
   before the consumer phase so it fuses into the consumer's L2 chunk loop.
3. **Exact Dead-Code Elimination**: Prunes original forward steps whose
   consumers were all rewired to rematerialized clones and asserts strict
   topological validity.
"""

from __future__ import annotations

import math
import typing
from collections import deque
from dataclasses import dataclass

from ..common.chain_budget import (
    CHAIN_POINTWISE_OPS,
    FusedStaticChainBudget,
)
from ..ir.dynamic_symbolic import (
    DynamicAxisSpec,
    SymDim,
    _sym_product,
    propagate_symbolic_shapes,
)
from ..ir.ir import (
    BINARY_TRANSCENDENTALS,
    COMPARISONS,
    LOGICAL_OPS,
    TRANSCENDENTALS,
    Node,
)

# Cheap view ops whose virtualized outputs do not contribute standalone HBM.
_TRIVIAL_VIEW_OPS = frozenset(
    ("reshape", "transpose", "broadcast", "slice", "stop_gradient")
)


def _emit_remat_cone_dfs(
    root: int,
    needed: set[int],
    local_map: dict[int, int],
    *,
    nodes: typing.Sequence[tuple[Node, tuple[int, ...]]],
    old_to_new: typing.Sequence[int],
    new_nodes: list[tuple[Node, tuple[int, ...]]],
) -> int:
    """Emit a phase-local rematerialized subgraph cone in iterative DFS post-order."""
    if root in local_map:
        return local_map[root]
    dfs_stack: list[tuple[int, bool]] = [(root, False)]
    while dfs_stack:
        u, expanded = dfs_stack.pop()
        if u in local_map:
            continue
        if expanded:
            c_nd, c_ops = nodes[u]
            remapped_ops = tuple(
                local_map[ch] if ch in local_map else old_to_new[ch] for ch in c_ops
            )
            local_map[u] = len(new_nodes)
            new_nodes.append((c_nd, remapped_ops))
        else:
            dfs_stack.append((u, True))
            for ch in reversed(nodes[u][1]):
                if ch in needed and ch not in local_map:
                    dfs_stack.append((ch, False))
    return local_map[root]


# Pure cheap ALU ops (~1 FLOP/element).
_CHEAP_ALU_OPS = (
    frozenset(
        (
            "add",
            "subtract",
            "multiply",
            "negate",
            "where",
            "cast",
            "floor",
            "round",
            "abs",
            "maximum",
            "minimum",
            "ceil",
            "sign",
            "square",
            "clip",
        )
    )
    | COMPARISONS
    | LOGICAL_OPS
)

# Higher-latency elementwise transcendental/division ops (~8 FLOPs/element).
_HIGH_COST_EW_OPS = (
    frozenset(
        (
            "divide",
            "reciprocal",
            "rsqrt",
            "expm1",
            "log1p",
            "sinh",
            "cosh",
            "erf",
            "hypot",
            "sigmoid",
            "silu",
            "gelu",
            "softplus",
        )
    )
    | TRANSCENDENTALS
    | BINARY_TRANSCENDENTALS
)

# Kept for backward compatibility with internal callers/tests.
_CHEAP_REMAT_OPS = (
    _TRIVIAL_VIEW_OPS
    | _CHEAP_ALU_OPS
    | _HIGH_COST_EW_OPS
    | frozenset(("runtime_indexed_select", "gather", "concat"))
)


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


def _per_unit_einsum_macs(
    nd: Node,
    ops: tuple[int, ...],
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    big_sym: str,
    max_macs: int = 262144,
) -> int | None:
    """Return per-unit MACs if ``nd`` is a batched per-unit contraction on ``big_sym``.

    Supports ``big_sym`` on any output axis (including unit-broadcast leading axes
    such as ``(1, E, M)`` or scaled batch factors such as ``(1, 2*E, M)``) while
    rejecting contractions that eliminate ``big_sym`` (e.g. weight-gradient GEMMs).
    """
    if nd.op != "einsum" or len(ops) != 2:
        return None
    out_sh = sym_shapes[step_idx]
    out_lbls = tuple(nd.attrs["output"])
    in_lbls = tuple(tuple(lbls) for lbls in nd.attrs["labels"])
    if len(out_lbls) != len(out_sh):
        return None

    batch_lbl: int | None = None
    batch_factor = 1
    for lbl, dim in zip(out_lbls, out_sh, strict=True):
        if dim.sym == big_sym:
            if batch_lbl is not None:
                return None  # multiple big_sym axes
            batch_lbl = lbl
            batch_factor = int(dim.factor)
        elif not dim.is_static:
            return None
    if batch_lbl is None or batch_factor <= 0:
        return None

    dim_sizes: dict[int, int] = {}
    saw_batch_in = False
    for ch, lbls in zip(ops, in_lbls, strict=True):
        csh = sym_shapes[ch]
        if len(csh) != len(lbls):
            return None
        for lbl, dim in zip(lbls, csh, strict=True):
            if lbl == batch_lbl:
                if dim.sym != big_sym or int(dim.factor) != batch_factor:
                    return None
                saw_batch_in = True
            else:
                if not dim.is_static:
                    return None
                dim_sizes[lbl] = int(dim.factor)
    if not saw_batch_in:
        return None

    macs = batch_factor
    for ext in dim_sizes.values():
        macs *= ext
        if macs > max_macs:
            return None
    return macs if macs > 0 else None


def _is_small_per_unit_einsum(
    nd: Node,
    ops: tuple[int, ...],
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    big_sym: str,
    max_macs: int = 262144,
) -> bool:
    """Return True if ``nd`` is a small per-unit batched contraction on ``big_sym``."""
    return (
        _per_unit_einsum_macs(nd, ops, step_idx, sym_shapes, big_sym, max_macs=max_macs)
        is not None
    )


AllowEinsumMode = bool | typing.Literal["fused_only"]


def _is_fused_einsum_remat_enabled() -> bool:
    """Return True unless ``GC_FUSED_EINSUM_REMAT`` (or legacy ``GQC_FUSED_EINSUM_REMAT``) disables it."""
    from generative_compiler.common.env import env_flag_enabled

    return env_flag_enabled(
        "GC_FUSED_EINSUM_REMAT", "GQC_FUSED_EINSUM_REMAT", default=True
    )


def _parse_static_weight_contraction_dims(
    nd: Node,
    ops: tuple[int, ...],
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    step_sym: list[str | None],
    big_sym: str,
    *,
    max_dim: int = 192,
    max_r: int = 2,
) -> tuple[int, int, int, int, int] | None:
    """Parse a per-unit static-weight contraction on ``big_sym`` -> ``(x_step, w_step, r, k, n)``."""
    if nd.op != "einsum" or len(ops) != 2 or nd.spec.dtype != "float32":
        return None
    in0, in1 = ops
    is_d0 = step_sym[in0] == big_sym
    is_d1 = step_sym[in1] == big_sym
    if is_d0 == is_d1:
        return None
    dyn_pos = 0 if is_d0 else 1
    wt_pos = 1 - dyn_pos
    x_step = ops[dyn_pos]
    w_step = ops[wt_pos]
    if step_sym[w_step] is not None:
        return None
    lbls = nd.attrs["labels"]
    dyn_lbls = tuple(lbls[dyn_pos])
    wt_lbls = tuple(lbls[wt_pos])
    out_lbls = tuple(nd.attrs["output"])
    sh_a = sym_shapes[x_step]
    sh_b = sym_shapes[w_step]
    sh_o = sym_shapes[step_idx]

    if len(dyn_lbls) == 3 and len(wt_lbls) == 3 and len(out_lbls) == 3:
        if not (
            dyn_lbls[0] == wt_lbls[0] == out_lbls[0]
            and sh_a[0].is_static
            and int(sh_a[0].factor) == 1
            and sh_b[0].is_static
            and int(sh_b[0].factor) == 1
            and sh_o[0].is_static
            and int(sh_o[0].factor) == 1
        ):
            return None
        dyn_lbls = dyn_lbls[1:]
        wt_lbls = wt_lbls[1:]
        out_lbls = out_lbls[1:]
        sh_a = sh_a[1:]
        sh_b = sh_b[1:]
        sh_o = sh_o[1:]

    if not (
        len(wt_lbls) == 2
        and len(sh_b) == 2
        and len(dyn_lbls) >= 2
        and len(dyn_lbls) == len(out_lbls)
        and len(sh_a) == len(dyn_lbls)
        and len(sh_o) == len(out_lbls)
        and dyn_lbls[:-1] == out_lbls[:-1]
        and sh_a[:-1] == sh_o[:-1]
    ):
        return None
    k_lbl = dyn_lbls[-1]
    n_lbl = out_lbls[-1]
    if k_lbl in out_lbls or n_lbl in dyn_lbls[:-1]:
        return None
    if wt_lbls not in ((k_lbl, n_lbl), (n_lbl, k_lbl)):
        return None
    lead_a = sh_a[:-1]
    if _sym_product(lead_a).sym != big_sym:
        return None
    if not (sh_a[-1].is_static and sh_o[-1].is_static):
        return None
    r_sub = int(_sym_product(lead_a).factor)
    k_dim = int(sh_a[-1].factor)
    n_dim = int(sh_o[-1].factor)
    if not (1 <= r_sub <= max_r and 4 <= k_dim <= max_dim and 4 <= n_dim <= max_dim):
        return None
    return x_step, w_step, r_sub, k_dim, n_dim


def _compute_fused_remat_roofline_ai(
    target: typing.Any | None,
    *,
    lowp_mode: bool,
    fallback_ai: float,
) -> float:
    """Compute hardware roofline FLOP/byte knee for in-register fused einsum remat."""
    if target is None:
        return max(fallback_ai, 64.0 if lowp_mode else 32.0)
    cc_major = int(getattr(target, "compute_capability_major", 8))
    hw_prof = getattr(target, "hardware_profile", None)
    bw_gbs = getattr(hw_prof, "memory_bandwidth_gb_s", None)
    if lowp_mode:
        base_ai = 128.0 if cc_major >= 8 else 48.0
    else:
        base_ai = 48.0 if cc_major >= 9 else 32.0
    if isinstance(bw_gbs, (int, float)) and bw_gbs > 0:
        # Scale smoothly with target HBM bandwidth relative to 1500 GB/s baseline.
        scale = max(0.75, min(1.5, 1500.0 / float(bw_gbs)))
        base_ai = base_ai * scale
    return max(fallback_ai, base_ai)


def _find_fusable_phase_remat_einsums(
    nodes: list[tuple[Node, tuple[int, ...]]],
    sym_shapes: list[tuple[SymDim, ...]],
    step_sym: list[str | None],
    big_sym: str,
    phase_map: list[int],
    consumer_phase: int,
    targets: set[int],
    *,
    users: list[list[int]],
    step_bpu: list[int],
    base_op_flops: list[int | None],
    pinned_after_phase: set[int],
    cross_use_phases: dict[int, set[int]],
    ai_target: float,
    lowp_mode: bool,
    target: typing.Any | None = None,
    excluded_einsums: frozenset[int] = frozenset(),
) -> dict[int, tuple[int, frozenset[int]]]:
    """Identify forward ``einsum`` ops guaranteed to fuse into backward ``FusedStaticChain``.

    Returns ``{z_step: (recompute_flops, matched_bwd_gemm_steps)}`` for every
    forward static-weight contraction ``Z = X @ op(W)`` reachable from ``targets``
    whose consumer cone inside ``consumer_phase`` routes exclusively through
    lane-private pointwise/VJP ops into matching backward static-weight
    contraction(s) ``dX = dZ @ W_bwd`` within ``FusedStaticChainBudget`` and
    below the ``CudaTargetInfo`` roofline knee.
    """
    if not _is_fused_einsum_remat_enabled():
        return {}
    budget = FusedStaticChainBudget.from_target(target)
    if (lowp_mode and not budget.supported_mma) or (
        not lowp_mode and not budget.supported_simt
    ):
        return {}
    ai_fused = _compute_fused_remat_roofline_ai(
        target, lowp_mode=lowp_mode, fallback_ai=ai_target
    )

    # Walk backward from `targets` across rematerializable non-einsum ops and
    # candidate static-weight einsums to discover candidate forward Z contractions.
    cand_sub: set[int] = set()
    cand_einsums: dict[int, tuple[int, int, int, int, int]] = {}
    stk = list(targets)
    while stk:
        v = stk.pop()
        if v in cand_sub:
            continue
        nd_v, ops_v = nodes[v]
        if nd_v.op in ("input", "constant") or step_sym[v] != big_sym:
            continue
        cand_sub.add(v)
        if base_op_flops[v] is not None:
            for ch in ops_v:
                if ch not in cand_sub:
                    stk.append(ch)
        elif nd_v.op == "einsum" and v not in excluded_einsums:
            parsed = _parse_static_weight_contraction_dims(
                nd_v,
                ops_v,
                v,
                sym_shapes,
                step_sym,
                big_sym,
                max_dim=budget.max_dim,
                max_r=budget.max_r,
            )
            if parsed is not None:
                cand_einsums[v] = parsed

    if not cand_einsums:
        return {}

    fusable: dict[int, tuple[int, frozenset[int]]] = {}
    for z_step, (x_step, _w_step, r_sub, k_dim, n_dim) in cand_einsums.items():
        # Input X must be narrower than Z, already live/pinned across hops, or
        # cheaply rematerializable (non-einsum) so killing Z saves net HBM traffic.
        x_pinned = (
            step_sym[x_step] != big_sym
            or nodes[x_step][0].op in ("input", "constant")
            or x_step in pinned_after_phase
            or bool(cross_use_phases.get(x_step))
        )
        x_cheap_remat = base_op_flops[x_step] is not None
        z_bpu = step_bpu[z_step]
        x_bpu = step_bpu[x_step]
        if z_bpu <= 0 or (not x_pinned and not x_cheap_remat and x_bpu >= z_bpu):
            continue

        # Trace forward from z_step through:
        # 1) forward ops inside `cand_sub` that feed `targets`, and
        # 2) lane-private pointwise/view ops inside `consumer_phase`.
        # Require EVERY path entering `consumer_phase` to terminate exclusively at
        # matching backward static-weight contractions `g_bwd` on `(big_sym, r_sub)`
        # with `k_bwd == n_dim` (exact in-register / tile-SMEM fusion match!).
        bwd_gemms: set[int] = set()
        saw_bad_consumer = False
        seen_fwd: set[int] = set()
        seen_bwd: set[int] = set()
        fwd_stk: list[int] = [z_step]
        bwd_stk: list[int] = []

        while fwd_stk:
            u = fwd_stk.pop()
            if u in seen_fwd:
                continue
            seen_fwd.add(u)
            if u in targets:
                for c in users[u]:
                    if phase_map[c] == consumer_phase:
                        bwd_stk.append(c)
            for c in users[u]:
                if c in cand_sub and phase_map[c] < consumer_phase:
                    nd_c = nodes[c][0]
                    if nd_c.op in CHAIN_POINTWISE_OPS and step_sym[c] == big_sym:
                        fwd_stk.append(c)
                    else:
                        # A non-pointwise forward op in cand_sub consumes z_step -> skip.
                        saw_bad_consumer = True
                        break
            if saw_bad_consumer:
                break

        if saw_bad_consumer or not bwd_stk:
            continue

        bwd_pw_count = 0
        escaping_pw_steps: set[int] = set()
        while bwd_stk:
            c = bwd_stk.pop()
            if c in seen_bwd:
                continue
            seen_bwd.add(c)
            nd_c, ops_c = nodes[c]
            if phase_map[c] != consumer_phase:
                saw_bad_consumer = True
                break
            if nd_c.op == "einsum":
                b_parsed = _parse_static_weight_contraction_dims(
                    nd_c,
                    ops_c,
                    c,
                    sym_shapes,
                    step_sym,
                    big_sym,
                    max_dim=budget.max_dim,
                    max_r=budget.max_r,
                )
                if b_parsed is None:
                    saw_bad_consumer = True
                    break
                _, _, br, bk, _bn = b_parsed
                if br != r_sub or bk != n_dim:
                    saw_bad_consumer = True
                    break
                bwd_gemms.add(c)
                continue
            if (
                nd_c.op in CHAIN_POINTWISE_OPS
                and step_sym[c] == big_sym
                and nd_c.spec.dtype in ("float32", "bool")
                and _sym_product(sym_shapes[c])
                in (SymDim(big_sym, r_sub * n_dim), SymDim(big_sym, r_sub))
            ):
                bwd_pw_count += 1
                if bwd_pw_count > budget.max_pointwise_ops:
                    saw_bad_consumer = True
                    break
                c_users = [u for u in users[c] if phase_map[u] == consumer_phase]
                earlier_users = [u for u in users[c] if phase_map[u] < consumer_phase]
                later_users = [u for u in users[c] if phase_map[u] > consumer_phase]
                if not c_users or earlier_users:
                    saw_bad_consumer = True
                    break
                if later_users:
                    escaping_pw_steps.add(c)
                    if len(escaping_pw_steps) > 1:
                        saw_bad_consumer = True
                        break
                bwd_stk.extend(c_users)
                continue
            saw_bad_consumer = True
            break

        if saw_bad_consumer or not (1 <= len(bwd_gemms) <= 2):
            continue

        bwd_n_dims: list[int] = []
        bwd_ok = True
        for g_bwd in sorted(bwd_gemms):
            b_info = _parse_static_weight_contraction_dims(
                nodes[g_bwd][0],
                nodes[g_bwd][1],
                g_bwd,
                sym_shapes,
                step_sym,
                big_sym,
                max_dim=budget.max_dim,
                max_r=budget.max_r,
            )
            if b_info is None:
                bwd_ok = False
                break
            bwd_n_dims.append(b_info[4])
        if not bwd_ok:
            continue
        n_bwd = max(bwd_n_dims)

        # Verify the 2-stage fused backward replay (K->N -> Phi_VJP -> N->N_bwd)
        # fits strictly inside CudaTargetInfo SMEM and register budgets.
        bn_est = 32 if max(n_dim, n_bwd) <= 32 else 64
        needs_pp = n_dim > bn_est
        p1 = k_dim if needs_pp else max(k_dim, n_dim)
        p2 = n_dim if needs_pp else 0
        hw_ok = (
            budget.select_mma_config(
                [(k_dim, n_dim), (n_dim, n_bwd)],
                needs_pingpong=needs_pp,
                max_act_primary=p1,
                max_act_secondary=p2,
            )
            if lowp_mode
            else budget.select_simt_config(
                [(k_dim, n_dim), (n_dim, n_bwd)],
                needs_pingpong=needs_pp,
                max_act_primary=p1,
                max_act_secondary=p2,
            )
        )
        if hw_ok is None:
            continue

        # Roofline cost check: compare in-register recompute FLOPs against net
        # eliminated full-E HBM bytes (write + read if killing Z, read if pinned).
        recompute_flops = 2 * r_sub * k_dim * n_dim
        z_saved = z_bpu if z_step in pinned_after_phase else (2 * z_bpu)
        if x_pinned:
            x_added = 0
        elif x_cheap_remat:
            x_fl = base_op_flops[x_step] or 0
            x_added = min(2 * x_bpu, math.ceil(x_fl / max(1.0, ai_target)))
        else:
            x_added = 2 * x_bpu
        net_saved_bytes = z_saved - x_added
        if net_saved_bytes <= 0:
            continue
        if (float(recompute_flops) / float(net_saved_bytes)) > ai_fused:
            continue
        fusable[z_step] = (recompute_flops, frozenset(bwd_gemms))

    return fusable


def _remat_op_flops(
    nd: Node,
    ops: tuple[int, ...],
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    step_sym: list[str | None],
    big_sym: str,
    *,
    allow_einsum: AllowEinsumMode,
    max_einsum_macs: int,
    elementwise_only: bool = False,
) -> int | None:
    """Return per-unit FLOPs for a pure ``big_sym``-independent op, or None if ineligible."""
    op = nd.op
    if op in ("external_call", "external_call_out"):
        return None
    if op in _TRIVIAL_VIEW_OPS:
        return 0
    out_prod = _sym_product(sym_shapes[step_idx])
    inner_elems = max(1, int(out_prod.factor))

    if op in _CHEAP_ALU_OPS:
        return inner_elems
    if op in _HIGH_COST_EW_OPS:
        return 8 * inner_elems
    if elementwise_only:
        return None
    if op == "concat":
        return inner_elems // 4
    if op in ("runtime_indexed_select", "gather"):
        if not ops:
            return None
        src = ops[0]
        if step_sym[src] != big_sym:
            # Gathering from a lower-cardinality symbol (e.g. N) or static table:
            # zero ALU work and hits L1/L2 cache with high locality.
            return max(1, inner_elems // 2)
        if op == "gather":
            axis = int(nd.attrs.get("axis", 0))
            src_sh = sym_shapes[src]
            if 0 <= axis < len(src_sh) and src_sh[axis].is_static:
                return inner_elems
        return None
    if op == "scatter_add":
        # Allow pure static-axis scatter (e.g., slice adjoint / zero-pad on an
        # inner static channel axis with compile-time positions tuple).
        if len(ops) == 1:
            axis = int(nd.attrs.get("axis", 0))
            out_sh = sym_shapes[step_idx]
            if 0 <= axis < len(out_sh) and out_sh[axis].is_static:
                return inner_elems
        return None
    if op == "reduce":
        # Only static-axis reductions (where big_sym is preserved in output).
        if ops and step_sym[step_idx] == big_sym:
            in_p = _sym_product(sym_shapes[ops[0]])
            if in_p.sym == big_sym:
                return 2 * max(1, int(in_p.factor))
        return None
    if op == "einsum" and allow_einsum is True:
        macs = _per_unit_einsum_macs(
            nd, ops, step_idx, sym_shapes, big_sym, max_macs=max_einsum_macs
        )
        if macs is not None:
            return 2 * macs
        return None
    return None


def _is_materialized_view(
    nd: Node,
    ops: tuple[int, ...],
    nodes: list[tuple[Node, tuple[int, ...]]],
) -> bool:
    """Return True if a view op forces physical materialization (transpose->reshape)."""
    return nd.op == "reshape" and bool(ops) and nodes[ops[0]][0].op == "transpose"


def _compute_step_bpu(
    nodes: typing.Sequence[tuple[Node, tuple[int, ...]]],
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    step_sym: typing.Sequence[str | None],
    big_sym: str,
    *,
    lowp_mode: bool,
) -> list[int]:
    """Return effective per-unit storage bytes on ``big_sym`` (0 for other symbols).

    Models 2-byte BF16/FP16 storage for wide (factor >= 8) ``float32``
    activations when ``lowp_mode`` is enabled.
    """
    step_bpu: list[int] = []
    for i, (nd, _) in enumerate(nodes):
        if step_sym[i] != big_sym:
            step_bpu.append(0)
            continue
        p = _sym_product(sym_shapes[i])
        factor = int(p.factor)
        item_b = (
            2
            if (lowp_mode and nd.spec.dtype == "float32" and factor >= 8)
            else int(nd.spec.itemsize)
        )
        step_bpu.append(factor * item_b)
    return step_bpu


def _compute_peak_bpu(
    nodes: list[tuple[Node, tuple[int, ...]]],
    outputs: tuple[tuple[str, int], ...],
    step_sym: list[str | None],
    step_bpu: list[int],
    big_sym: str,
) -> tuple[int, int]:
    """Compute exact peak live ``big_sym`` bytes/unit and peak step index."""
    n_steps = len(nodes)
    last_use = list(range(n_steps))
    for i, (_, ops) in enumerate(nodes):
        for ch in ops:
            last_use[ch] = max(last_use[ch], i)
    for _, idx in outputs:
        last_use[idx] = n_steps

    diff = [0] * (n_steps + 2)
    for i, (nd, ops) in enumerate(nodes):
        if step_sym[i] != big_sym or nd.op in ("input", "constant"):
            continue
        if nd.op in _TRIVIAL_VIEW_OPS and not _is_materialized_view(nd, ops, nodes):
            continue
        bpu = step_bpu[i]
        if bpu <= 0:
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
    return peak_bpu, peak_t


def _compute_phases(
    nodes: list[tuple[Node, tuple[int, ...]]],
    step_sym: list[str | None],
    big_sym: str,
    *,
    sym_shapes: list[tuple[SymDim, ...]] | None = None,
    gemm_barrier_macs: int = 0,
) -> tuple[list[int], list[bool], list[int]]:
    """Compute monotonic ``(e_phase, has_e_anc, sub_key)`` for every step.

    - ``e_phase[i]`` counts the maximum number of ``big_sym -> non-big_sym -> big_sym``
      synchronizing transitions (and, when ``gemm_barrier_macs > 0``, large
      ``big_sym`` library-GEMM contractions) on any path into step ``i``.
    - ``sub_key[i]`` partitions each phase ``p`` into:
        * ``-1``: pure non-``big_sym`` setup with ``has_e_anc == False`` (phase 0 only)
        * ``0``: ``big_sym`` compute ops of phase ``p``
        * ``1``: direct ``big_sym -> non-big_sym`` reductions (``scatter_add``/``dW``)
          whose inputs are all in ``sub_key <= 0`` (or earlier phases), keeping them
          immediately adjacent to phase ``p``'s ``big_sym`` compute for L2 chunking
        * ``2``: downstream ``non-big_sym`` ops reading ``sub_key >= 1`` of phase ``p``

    ``(e_phase[i], sub_key[i])`` is provably monotonically non-decreasing along
    every DAG edge, so stable sorting by it always yields a valid topological order.
    """
    n_steps = len(nodes)
    has_e_anc = [False] * n_steps
    e_phase = [0] * n_steps
    sub_key = [0] * n_steps
    is_gemm_barrier = [False] * n_steps
    if gemm_barrier_macs > 0 and sym_shapes is not None:
        for i, (nd, ops) in enumerate(nodes):
            if step_sym[i] == big_sym and nd.op == "einsum":
                macs = _per_unit_einsum_macs(
                    nd, ops, i, sym_shapes, big_sym, max_macs=1 << 30
                )
                if macs is not None and macs >= gemm_barrier_macs:
                    is_gemm_barrier[i] = True

    for i, (nd, ops) in enumerate(nodes):
        is_big = step_sym[i] == big_sym
        if nd.op in ("input", "constant"):
            has_e_anc[i] = is_big
            e_phase[i] = 0
            sub_key[i] = -2  # keep inputs/constants at the very front
            continue

        anc_big = is_big or any(has_e_anc[ch] for ch in ops)
        has_e_anc[i] = anc_big
        if not anc_big:
            e_phase[i] = 0
            sub_key[i] = -1
            continue

        if is_big:
            p = 0
            for ch in ops:
                cp = e_phase[ch] + (
                    1
                    if (
                        (step_sym[ch] != big_sym and has_e_anc[ch])
                        or (gemm_barrier_macs > 0 and is_gemm_barrier[ch])
                        or (
                            nodes[ch][0].op == "external_call"
                            and nd.op != "external_call_out"
                        )
                    )
                    else 0
                )
                p = max(p, cp)
            if nd.op == "external_call":
                p += 1
            e_phase[i] = p
            sub_key[i] = 0
        else:
            p = max((e_phase[ch] for ch in ops), default=0)
            e_phase[i] = p
            # Check if any operand is already a sub_key >= 1 non-big_sym op in phase p.
            reads_same_phase_post = any(
                e_phase[ch] == p and sub_key[ch] >= 1 for ch in ops
            )
            sub_key[i] = 2 if reads_same_phase_post else 1

    return e_phase, has_e_anc, sub_key


def _reorder_by_phase(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    e_phase: list[int],
    sub_key: list[int],
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
]:
    """Stably reorder steps by monotonic ``(e_phase, sub_key, orig_idx)``."""
    n_steps = len(nodes)
    order = sorted(range(n_steps), key=lambda i: (e_phase[i], sub_key[i], i))
    if order == list(range(n_steps)):
        return nodes, inputs, outputs
    old_to_new = [0] * n_steps
    for new_i, old_i in enumerate(order):
        old_to_new[old_i] = new_i
    new_nodes: list[tuple[Node, tuple[int, ...]]] = []
    for old_i in order:
        nd, ops = nodes[old_i]
        new_ops = tuple(old_to_new[ch] for ch in ops)
        new_nodes.append((nd, new_ops))
    new_inputs = tuple(old_to_new[i] for i in inputs)
    new_outputs = tuple((name, old_to_new[idx]) for name, idx in outputs)
    return new_nodes, new_inputs, new_outputs


def _dinic_min_cut(
    n_verts: int,
    src: int,
    snk: int,
    edges: list[tuple[int, int, int]],
) -> set[int]:
    """Exact s-t minimum cut via Dinic's max-flow; returns vertices reachable from ``src``."""
    adj: list[list[list[int]]] = [[] for _ in range(n_verts)]
    for u, v, cap in edges:
        if cap <= 0:
            continue
        fwd = [v, cap, len(adj[v])]
        rev = [u, 0, len(adj[u])]
        adj[u].append(fwd)
        adj[v].append(rev)

    inf = 1 << 60
    level = [-1] * n_verts

    def _bfs() -> bool:
        for i in range(n_verts):
            level[i] = -1
        level[src] = 0
        q: deque[int] = deque((src,))
        while q:
            u = q.popleft()
            nu = level[u] + 1
            for e in adj[u]:
                v = e[0]
                if e[1] > 0 and level[v] < 0:
                    level[v] = nu
                    if v == snk:
                        return True
                    q.append(v)
        return level[snk] >= 0

    def _dfs(u: int, pushed: int, it: list[int]) -> int:
        if u == snk or pushed == 0:
            return pushed
        au = adj[u]
        n_au = len(au)
        while it[u] < n_au:
            e = au[it[u]]
            v = e[0]
            cap = e[1]
            if cap > 0 and level[v] == level[u] + 1:
                tr = _dfs(v, min(cap, pushed), it)
                if tr > 0:
                    e[1] -= tr
                    adj[v][e[2]][1] += tr
                    return tr
            it[u] += 1
        return 0

    while _bfs():
        it = [0] * n_verts
        while _dfs(src, inf, it) > 0:
            pass

    # BFS in residual graph from src to recover the exact min-cut S-side.
    reachable: set[int] = {src}
    q2: deque[int] = deque((src,))
    while q2:
        u = q2.popleft()
        for e in adj[u]:
            if e[1] > 0 and e[0] not in reachable:
                reachable.add(e[0])
                q2.append(e[0])
    return reachable


def _dce_steps(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
]:
    """Prune unreachable non-input steps after rematerialization rewiring."""
    n_steps = len(nodes)
    live = [False] * n_steps
    for idx in inputs:
        live[idx] = True
    stack = [idx for _, idx in outputs]
    for idx in stack:
        live[idx] = True
    while stack:
        u = stack.pop()
        for ch in nodes[u][1]:
            if not live[ch]:
                live[ch] = True
                stack.append(ch)
    if all(live):
        return nodes, inputs, outputs
    old_to_new = [-1] * n_steps
    new_nodes: list[tuple[Node, tuple[int, ...]]] = []
    for old_i, keep in enumerate(live):
        if keep:
            nd, ops = nodes[old_i]
            old_to_new[old_i] = len(new_nodes)
            new_nodes.append((nd, tuple(old_to_new[ch] for ch in ops)))
    new_inputs = tuple(old_to_new[i] for i in inputs)
    new_outputs = tuple((name, old_to_new[idx]) for name, idx in outputs)
    return new_nodes, new_inputs, new_outputs


def _run_mincut_remat_core(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
    big_sym: str,
    ai_target: float,
    lowp_mode: bool,
    allow_einsum: AllowEinsumMode,
    max_einsum_macs: int = 262144,
    per_node_overhead_bytes: int = 12,
    min_cross_bpu: int = 1024,
    reorder_by_phase: bool = True,
    jit_emit_before_consumer: bool = False,
    gemm_barrier_macs: int = 0,
    pre_barrier_only: bool = False,
    elementwise_only: bool = False,
    target: typing.Any | None = None,
    phase_fn: typing.Callable[
        [
            list[tuple[Node, tuple[int, ...]]],
            list[tuple[SymDim, ...]],
            list[str | None],
        ],
        tuple[list[int], list[int]],
    ]
    | None = None,
    diag_label: str = "dynamic_remat",
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
    frozenset[int],
    frozenset[int],
    int,
    bool,
]:
    """Run exact s-t Min-Cut block rematerialization and report boundary statistics.

    Shared core engine used by both :func:`_run_mincut_remat` (flat barrier
    phases) and :func:`~generative_compiler.opt.graph_macro_tile._run_macro_tile_mincut_remat`
    (receiver-band macro-tile phases via ``phase_fn``).
    """
    n_steps = len(nodes)
    sym_shapes = _infer_step_sym_shapes(
        nodes, inputs, dynamic_axes, symbol_order, index_target_symbols
    )
    step_sym: list[str | None] = [
        _sym_product(sym_shapes[i]).sym for i in range(n_steps)
    ]

    # Step 1: Monotonic phase grouping eliminates DFS phase interleaving so every
    # phase p occupies a clean contiguous interval [lo_p, hi_p] aligned with L2 chunks.
    # For bandwidth-driven cheap elementwise remat (reorder_by_phase=False), keep
    # the original tight DFS intra-phase order so L2 chunk sizes stay maximal.
    if phase_fn is not None:
        e_phase, sub_key = phase_fn(nodes, sym_shapes, step_sym)
    else:
        e_phase, _has_e_anc, sub_key = _compute_phases(
            nodes,
            step_sym,
            big_sym,
            sym_shapes=sym_shapes,
            gemm_barrier_macs=gemm_barrier_macs,
        )
    max_phase = max(e_phase, default=0)
    if max_phase < 1:
        return nodes, inputs, outputs, frozenset(), frozenset(), 0, False

    if reorder_by_phase:
        nodes, inputs, outputs = _reorder_by_phase(
            nodes, inputs, outputs, e_phase, sub_key
        )
        sym_shapes = _infer_step_sym_shapes(
            nodes, inputs, dynamic_axes, symbol_order, index_target_symbols
        )
        step_sym = [_sym_product(sym_shapes[i]).sym for i in range(n_steps)]
        if phase_fn is not None:
            e_phase, sub_key = phase_fn(nodes, sym_shapes, step_sym)
        else:
            e_phase, _has_e_anc, sub_key = _compute_phases(
                nodes,
                step_sym,
                big_sym,
                sym_shapes=sym_shapes,
                gemm_barrier_macs=gemm_barrier_macs,
            )

    # Effective per-unit storage bytes (modeling 2-byte BF16/FP16 float32 activations).
    step_bpu = _compute_step_bpu(
        nodes, sym_shapes, step_sym, big_sym, lowp_mode=lowp_mode
    )

    output_set = {idx for _, idx in outputs}

    # Precompute remat FLOPs per big_sym step.
    op_flops: list[int | None] = [None] * n_steps
    for i, (nd, ops) in enumerate(nodes):
        if (
            step_sym[i] == big_sym
            and nd.op not in ("input", "constant")
            and (not pre_barrier_only or e_phase[i] == 0)
        ):
            op_flops[i] = _remat_op_flops(
                nd,
                ops,
                i,
                sym_shapes,
                step_sym,
                big_sym,
                allow_einsum=allow_einsum,
                max_einsum_macs=max_einsum_macs,
                elementwise_only=elementwise_only,
            )

    # Group phase consumers: for each phase p >= 1, collect all steps with
    # e_phase == p and sub_key in (0, 1) (big_sym compute + direct reductions).
    phase_consumers: dict[int, list[int]] = {}
    phase_insert_pos: dict[int, int] = {}
    for i in range(n_steps):
        p = e_phase[i]
        if p >= 1 and sub_key[i] in (0, 1):
            phase_consumers.setdefault(p, []).append(i)
            if p not in phase_insert_pos:
                phase_insert_pos[p] = i

    # When pre_barrier_only=True, restrict rematerialization to true forward
    # pre-barrier intermediates (steps in phase 0 that are also consumed inside
    # phase 0, e.g. feeding the forward GEMM stack) so backward-only seeds that
    # happen to have no forward GEMM ancestor (like constant dE @ w_out^T) are
    # never duplicated across consumer phases.
    used_in_phase0: set[int] = set()
    if pre_barrier_only:
        for i_u, (_, ops_u) in enumerate(nodes):
            if e_phase[i_u] == 0:
                for ch_u in ops_u:
                    used_in_phase0.add(ch_u)

    # Track remaining cross-phase uses per step u: map u -> set of consumer phases
    # (plus a sentinel phase 10**9 if u is a graph output).
    cross_use_phases: dict[int, set[int]] = {}
    phase_cross_targets: dict[int, set[int]] = {}
    for p, c_steps in phase_consumers.items():
        ins_pos = phase_insert_pos[p]
        targets_p: set[int] = set()
        for c in c_steps:
            for ch in nodes[c][1]:
                if (
                    step_sym[ch] == big_sym
                    and nodes[ch][0].op not in ("input", "constant")
                    and e_phase[ch] < p
                    and (
                        not pre_barrier_only
                        or (e_phase[ch] == 0 and ch in used_in_phase0)
                    )
                    and (jit_emit_before_consumer or ch < ins_pos)
                ):
                    targets_p.add(ch)
                    cross_use_phases.setdefault(ch, set()).add(p)
        if targets_p:
            phase_cross_targets[p] = targets_p
    for idx in output_set:
        if step_sym[idx] == big_sym:
            cross_use_phases.setdefault(idx, set()).add(10**9)

    if not phase_cross_targets:
        return nodes, inputs, outputs, frozenset(), frozenset(), 0, False

    total_cross_bpu = sum(
        step_bpu[u]
        for u in cross_use_phases
        if u not in output_set
        and not (
            nodes[u][0].op in _TRIVIAL_VIEW_OPS
            and not _is_materialized_view(nodes[u][0], nodes[u][1], nodes)
        )
    )
    if total_cross_bpu < min_cross_bpu:
        return nodes, inputs, outputs, frozenset(), frozenset(), 0, False

    # Process consumer phases in reverse order (latest phase first) so killing a
    # tensor's late uses drops its remaining-uses set before earlier phases run.
    users_by_step: list[list[int]] = [[] for _ in range(n_steps)]
    for u_i, (_, ops_u) in enumerate(nodes):
        for ch_u in ops_u:
            users_by_step[ch_u].append(u_i)

    INF = 1 << 50
    # Per-phase planned remat: phase -> (needed_remat_set, remat_targets_set)
    phase_remat_plan: dict[int, tuple[set[int], set[int]]] = {}
    pinned_after_phase: set[int] = set(output_set)
    all_recomputable_steps: set[int] = set()
    all_compact_boundary: set[int] = set()
    saved_bpu_est = 0
    any_remat = False

    for p in sorted(phase_cross_targets.keys(), reverse=True):
        targets = phase_cross_targets[p]

        # When allow_einsum == "fused_only", discover forward einsums in this
        # phase's backward cone that are guaranteed to fuse in-register into a
        # backward FusedStaticChain / TileCrossGemm consumer (zero extra launches).
        excluded_fused: set[int] = set()
        ai_fused_eff = (
            _compute_fused_remat_roofline_ai(
                target, lowp_mode=lowp_mode, fallback_ai=ai_target
            )
            if allow_einsum == "fused_only"
            else ai_target
        )
        needed_remat: set[int] = set()
        remat_targets: set[int] = set()
        kept_checkpoints: set[int] = set()

        for _retry in range(4):
            phase_fused_einsums = (
                _find_fusable_phase_remat_einsums(
                    nodes,
                    sym_shapes,
                    step_sym,
                    big_sym,
                    e_phase,
                    p,
                    targets,
                    users=users_by_step,
                    step_bpu=step_bpu,
                    base_op_flops=op_flops,
                    pinned_after_phase=pinned_after_phase,
                    cross_use_phases=cross_use_phases,
                    ai_target=ai_target,
                    lowp_mode=lowp_mode,
                    target=target,
                    excluded_einsums=frozenset(excluded_fused),
                )
                if allow_einsum == "fused_only"
                else {}
            )

            # Build backward-reachable big_sym subgraph G from targets, stopping at
            # free leaves (input, constant, non-big_sym).
            sub_nodes: set[int] = set()
            stack = list(targets)
            while stack:
                v = stack.pop()
                if v in sub_nodes:
                    continue
                nd_v, ops_v = nodes[v]
                if nd_v.op in ("input", "constant") or step_sym[v] != big_sym:
                    continue
                sub_nodes.add(v)
                if op_flops[v] is None and v not in phase_fused_einsums:
                    continue  # non-rematerializable: no need to explore its ancestors
                for ch in ops_v:
                    if ch not in sub_nodes:
                        stack.append(ch)

            if not sub_nodes:
                needed_remat = set()
                remat_targets = set()
                kept_checkpoints = set()
                break

            ordered_sub = sorted(sub_nodes)
            v_to_idx = {v: idx for idx, v in enumerate(ordered_sub)}
            m = len(ordered_sub)
            src_v = 0
            snk_v = 1
            n_verts = 2 + 2 * m
            flow_edges: list[tuple[int, int, int]] = []

            for idx, v in enumerate(ordered_sub):
                vin = 2 + 2 * idx
                vout = vin + 1
                nd_v, ops_v = nodes[v]
                is_free_view = (
                    nd_v.op in _TRIVIAL_VIEW_OPS
                    and not _is_materialized_view(nd_v, ops_v, nodes)
                )
                is_fused_ein = v in phase_fused_einsums
                flops_v = phase_fused_einsums[v][0] if is_fused_ein else op_flops[v]

                # 1. Rematerialize edge: SRC -> vin
                if flops_v is None:
                    flow_edges.append((src_v, vin, INF))
                elif is_free_view:
                    pass  # 0 cost to rematerialize a view
                elif is_fused_ein:
                    # Executes in-register inside backward FusedStaticChain (zero launch overhead).
                    remat_eq = math.ceil(flops_v / ai_fused_eff)
                    flow_edges.append((src_v, vin, max(1, remat_eq)))
                else:
                    remat_eq = math.ceil(flops_v / ai_target) + per_node_overhead_bytes
                    flow_edges.append((src_v, vin, max(1, remat_eq)))

                # 2. Checkpoint / save-in-HBM edge: vin -> vout
                if is_free_view:
                    flow_edges.append((vin, vout, INF))
                else:
                    bpu_v = max(1, step_bpu[v])
                    if v in pinned_after_phase:
                        save_cap = bpu_v
                    else:
                        rem_phases = cross_use_phases.get(v, set())
                        earlier_other = any(q < p for q in rem_phases)
                        save_cap = int(1.5 * bpu_v) if earlier_other else (2 * bpu_v)
                    flow_edges.append((vin, vout, max(1, save_cap)))

                # 3. Data-dependency edges: p_out -> vin (for non-free-leaf operands)
                if flops_v is not None:
                    for ch in ops_v:
                        ch_idx = v_to_idx.get(ch)
                        if ch_idx is not None:
                            ch_out = 2 + 2 * ch_idx + 1
                            flow_edges.append((ch_out, vin, INF))

                # 4. Target edges: u_out -> SNK
                if v in targets:
                    flow_edges.append((vout, snk_v, INF))

            s_reach = _dinic_min_cut(n_verts, src_v, snk_v, flow_edges)

            remat_set: set[int] = set()
            remat_targets = set()
            kept_checkpoints = set()
            for idx, v in enumerate(ordered_sub):
                vin = 2 + 2 * idx
                vout = vin + 1
                if vin not in s_reach:
                    remat_set.add(v)
                    if v in targets:
                        remat_targets.add(v)
                elif vout not in s_reach:
                    kept_checkpoints.add(v)

            needed_remat = set()
            if remat_targets:
                stk = list(remat_targets)
                while stk:
                    u = stk.pop()
                    if u in needed_remat or u not in remat_set:
                        continue
                    needed_remat.add(u)
                    for ch in nodes[u][1]:
                        if ch in remat_set and ch not in needed_remat:
                            stk.append(ch)

            # Post-min-cut guard for allow_einsum="fused_only": reject any cloned
            # einsum if an intermediate in its cloned cone is NOT exclusively
            # consumed by the verified backward FusedStaticChain contraction.
            if allow_einsum == "fused_only":
                bad_e = [
                    e_s
                    for e_s in needed_remat
                    if nodes[e_s][0].op == "einsum" and e_s not in phase_fused_einsums
                ]
                if bad_e:
                    excluded_fused.update(bad_e)
                    continue
            break

        if needed_remat and remat_targets:
            any_remat = True
            phase_remat_plan[p] = (needed_remat, remat_targets)
            all_recomputable_steps.update(remat_targets)
            # Update cross-phase use sets: rematerialized targets are no longer
            # read from HBM in phase p, while any newly exposed checkpoint leaves are.
            for u in remat_targets:
                if u in cross_use_phases:
                    cross_use_phases[u].discard(p)
                if u not in pinned_after_phase:
                    saved_bpu_est += step_bpu[u]
            # Mark kept targets & checkpoint leaves as pinned for earlier phases.
            for u in targets:
                if u not in remat_targets:
                    pinned_after_phase.add(u)
                    all_compact_boundary.add(u)
            for ck in kept_checkpoints:
                if e_phase[ck] < p:
                    cross_use_phases.setdefault(ck, set()).add(p)
                    pinned_after_phase.add(ck)
                    all_compact_boundary.add(ck)
        else:
            pinned_after_phase.update(targets)
            all_compact_boundary.update(targets)

    if not any_remat:
        return (
            nodes,
            inputs,
            outputs,
            frozenset(all_compact_boundary),
            frozenset(),
            0,
            False,
        )

    # Emit each phase's rematerialized cone at phase entry (phase_insert_pos[p]) using
    # iterative DFS post-order over targets sorted by their first consumer step.
    # Placing the cone at phase entry preserves intra-phase NodeLocal->fp16_scratch->GEMM
    # adjacency for L2 chunking, while DFS post-order keeps multi-layer sub-cones
    # serialized so peak live working set inside the cone stays minimal.
    new_nodes: list[tuple[Node, tuple[int, ...]]] = []
    old_to_new: list[int] = [-1] * n_steps
    phase_local_maps: dict[int, dict[int, int]] = {}
    insert_phase_at: dict[int, int] = {phase_insert_pos[p]: p for p in phase_remat_plan}

    def _emit_cone_dfs(root: int, needed: set[int], local_map: dict[int, int]) -> int:
        return _emit_remat_cone_dfs(
            root,
            needed,
            local_map,
            nodes=nodes,
            old_to_new=old_to_new,
            new_nodes=new_nodes,
        )

    for old_i in range(n_steps):
        if not jit_emit_before_consumer:
            p_ins = insert_phase_at.get(old_i)
            if p_ins is not None:
                needed_p, remat_t_p = phase_remat_plan[p_ins]
                local_map_p = phase_local_maps.setdefault(p_ins, {})
                # Order targets by their first use inside phase p_ins for tighter lifetimes.
                ordered_targets: list[int] = []
                seen_t: set[int] = set()
                for c_st in phase_consumers[p_ins]:
                    for ch in nodes[c_st][1]:
                        if ch in remat_t_p and ch not in seen_t:
                            seen_t.add(ch)
                            ordered_targets.append(ch)
                for t_u in ordered_targets:
                    _emit_cone_dfs(t_u, needed_p, local_map_p)

        nd, ops = nodes[old_i]
        p_cur = e_phase[old_i]
        if p_cur in phase_remat_plan and sub_key[old_i] in (0, 1):
            needed_p, remat_t_p = phase_remat_plan[p_cur]
            local_map_p = phase_local_maps.setdefault(p_cur, {})
            if jit_emit_before_consumer:
                for ch in ops:
                    if (
                        ch in remat_t_p
                        and ch not in local_map_p
                        and old_to_new[ch] >= 0
                    ):
                        _emit_cone_dfs(ch, needed_p, local_map_p)
            remapped = tuple(
                local_map_p[ch]
                if (ch in remat_t_p and ch in local_map_p)
                else old_to_new[ch]
                for ch in ops
            )
        else:
            remapped = tuple(old_to_new[ch] for ch in ops)
        old_to_new[old_i] = len(new_nodes)
        new_nodes.append((nd, remapped))

    new_inputs = tuple(old_to_new[i] for i in inputs)
    new_outputs = tuple((name, old_to_new[idx]) for name, idx in outputs)

    # Exact DCE removes forward steps whose uses were all rewired to clones.
    new_nodes, new_inputs, new_outputs = _dce_steps(new_nodes, new_inputs, new_outputs)

    # Fail-closed topological soundness verification.
    for idx_chk, (_, ops_chk) in enumerate(new_nodes):
        for ch_chk in ops_chk:
            if not (0 <= ch_chk < idx_chk):
                raise RuntimeError(
                    f"{diag_label} topological violation at step {idx_chk}: operand {ch_chk}"
                )

    return (
        new_nodes,
        new_inputs,
        new_outputs,
        frozenset(all_compact_boundary),
        frozenset(all_recomputable_steps),
        int(saved_bpu_est),
        True,
    )


def _run_mincut_remat(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
    big_sym: str,
    ai_target: float,
    lowp_mode: bool,
    allow_einsum: AllowEinsumMode,
    max_einsum_macs: int = 262144,
    per_node_overhead_bytes: int = 12,
    min_cross_bpu: int = 1024,
    reorder_by_phase: bool = True,
    jit_emit_before_consumer: bool = False,
    gemm_barrier_macs: int = 0,
    pre_barrier_only: bool = False,
    elementwise_only: bool = False,
    target: typing.Any | None = None,
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
    bool,
]:
    """Run exact s-t Min-Cut block rematerialization across all late phases."""
    new_nodes, new_inputs, new_outputs, _, _, _, applied = _run_mincut_remat_core(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        big_sym=big_sym,
        ai_target=ai_target,
        lowp_mode=lowp_mode,
        allow_einsum=allow_einsum,
        max_einsum_macs=max_einsum_macs,
        per_node_overhead_bytes=per_node_overhead_bytes,
        min_cross_bpu=min_cross_bpu,
        reorder_by_phase=reorder_by_phase,
        jit_emit_before_consumer=jit_emit_before_consumer,
        gemm_barrier_macs=gemm_barrier_macs,
        pre_barrier_only=pre_barrier_only,
        elementwise_only=elementwise_only,
        target=target,
    )
    return new_nodes, new_inputs, new_outputs, applied


def _derive_tier0_remat_budgets(
    target: typing.Any | None,
    *,
    lowp_mode: bool,
    explicit_tier0_bpu: int | None,
) -> tuple[int, float, int]:
    """Derive peak-aware Tier-0 trigger, roofline AI, and per-node overhead from ``CudaTargetInfo``."""
    hw_prof = getattr(target, "hardware_profile", None) if target is not None else None
    l2_bytes = getattr(hw_prof, "l2_cache_bytes", None)
    cc_major = (
        int(getattr(target, "compute_capability_major", 8)) if target is not None else 8
    )

    # Roofline-calibrated FLOP/byte threshold for pure elementwise remat:
    # sm_80+ low-precision paths enjoy a higher compute-to-HBM ratio, making
    # cheap activation derivative recomputation strictly faster than HBM round-trips.
    ai_ew = (24.0 if cc_major >= 8 else 16.0) if lowp_mode else 12.0
    overhead_b = 6 if lowp_mode else 12

    if explicit_tier0_bpu is not None:
        return int(explicit_tier0_bpu), ai_ew, overhead_b

    # Scale default Tier-0 trigger with L2 capacity so graphs whose working set
    # crowds the L2 chunk budget (>= ~1 KiB/unit in lowp, >= ~1.5 KiB/unit in
    # FP32 on <=96 MiB L2 targets) still engage peak-aware elementwise remat.
    if isinstance(l2_bytes, int) and l2_bytes > 0:
        # Target keeping a 64K-unit chunk comfortably inside L2: l2_bytes / 65536.
        l2_per_64k = max(512, min(2048, l2_bytes // 65536))
        default_t0 = max(512, (l2_per_64k * 2) // 3) if lowp_mode else l2_per_64k
    else:
        default_t0 = 1024 if lowp_mode else 1536
    return default_t0, ai_ew, overhead_b


def rematerialize_long_lived_dynamic_steps(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    tier0_trigger_bpu: int | None = None,
    tier1_trigger_bpu: int = 81920,
    tier2_trigger_bpu: int = 163840,
    gemm_precision: str = "fp32",
    target: typing.Any | None = None,
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
]:
    """Selectively rematerialize long-lived dynamic intermediates via symbolic Min-Cut.

    Automatically discovers optimal ``O(S_small)`` recomputation cones and narrow
    ``S_big`` checkpoint cuts across synchronizing barriers using exact s-t
    min-cut balanced by GPU roofline arithmetic intensity, then aligns cloned
    blocks directly into their consumer phases for L2-chunked streaming.
    """
    if not dynamic_axes or not symbol_order or len(nodes) < 64:
        return nodes, inputs, outputs
    try:
        sym_shapes = _infer_step_sym_shapes(
            nodes, inputs, dynamic_axes, symbol_order, index_target_symbols
        )
    except ValueError:
        return nodes, inputs, outputs

    big_sym = _pick_fanout_symbol(nodes, sym_shapes, symbol_order, index_target_symbols)
    if big_sym is None:
        return nodes, inputs, outputs

    n_steps = len(nodes)
    step_sym = [_sym_product(sym_shapes[i]).sym for i in range(n_steps)]
    prec = str(gemm_precision).lower()
    lowp_mode = prec in ("bf16", "fp16")
    eff_tier0_bpu, ai_ew_target, ew_overhead_b = _derive_tier0_remat_budgets(
        target,
        lowp_mode=lowp_mode,
        explicit_tier0_bpu=tier0_trigger_bpu,
    )
    step_bpu = _compute_step_bpu(
        nodes, sym_shapes, step_sym, big_sym, lowp_mode=lowp_mode
    )

    def _run_secondary_tier0(
        cur_nodes: list[tuple[Node, tuple[int, ...]]],
        cur_inputs: tuple[int, ...],
        cur_outputs: tuple[tuple[str, int], ...],
    ) -> tuple[
        list[tuple[Node, tuple[int, ...]]],
        tuple[int, ...],
        tuple[tuple[str, int], ...],
    ]:
        """Run bandwidth-driven Tier-0 elementwise JIT remat on secondary dynamic symbols."""
        sec_trigger = max(512, eff_tier0_bpu // 2)
        for other_sym in symbol_order:
            if other_sym == big_sym:
                continue
            try:
                sec_shapes = _infer_step_sym_shapes(
                    cur_nodes,
                    cur_inputs,
                    dynamic_axes,
                    symbol_order,
                    index_target_symbols,
                )
            except ValueError:
                continue
            sec_n = len(cur_nodes)
            sec_step_sym = [_sym_product(sec_shapes[i]).sym for i in range(sec_n)]
            sec_bpu = _compute_step_bpu(
                cur_nodes, sec_shapes, sec_step_sym, other_sym, lowp_mode=lowp_mode
            )
            sec_peak, _ = _compute_peak_bpu(
                cur_nodes, cur_outputs, sec_step_sym, sec_bpu, other_sym
            )
            if sec_peak < sec_trigger:
                continue
            cur_nodes, cur_inputs, cur_outputs, did_remat = _run_mincut_remat(
                cur_nodes,
                cur_inputs,
                cur_outputs,
                dynamic_axes=dynamic_axes,
                symbol_order=symbol_order,
                index_target_symbols=index_target_symbols,
                big_sym=other_sym,
                ai_target=24.0 if lowp_mode else 12.0,
                lowp_mode=lowp_mode,
                allow_einsum=False,
                max_einsum_macs=0,
                per_node_overhead_bytes=6 if lowp_mode else 12,
                min_cross_bpu=256 if lowp_mode else 512,
                reorder_by_phase=False,
                jit_emit_before_consumer=True,
            )
            if not did_remat:
                # When a secondary dynamic symbol (e.g. N) has no cross-symbol
                # phase transitions, large library-GEMM stacks (such as MLP
                # layers) still create forward->backward HBM checkpoints for
                # pre-GEMM NodeLocal intermediates. Rematerialize strictly
                # pre-GEMM (phase 0) cheap ops & tiny per-node contractions
                # directly before their post-GEMM consumers while leaving
                # internal GEMM-chain activations untouched for FusedMLP.
                cur_nodes, cur_inputs, cur_outputs, _ = _run_mincut_remat(
                    cur_nodes,
                    cur_inputs,
                    cur_outputs,
                    dynamic_axes=dynamic_axes,
                    symbol_order=symbol_order,
                    index_target_symbols=index_target_symbols,
                    big_sym=other_sym,
                    ai_target=64.0 if lowp_mode else 32.0,
                    lowp_mode=lowp_mode,
                    allow_einsum=True,
                    max_einsum_macs=2048,
                    per_node_overhead_bytes=6 if lowp_mode else 12,
                    min_cross_bpu=512 if lowp_mode else 1024,
                    reorder_by_phase=False,
                    jit_emit_before_consumer=True,
                    gemm_barrier_macs=4096,
                    pre_barrier_only=True,
                )
            cur_nodes, cur_inputs, cur_outputs = _run_intra_phase_gemm_barrier_remat(
                cur_nodes, cur_inputs, cur_outputs, target_sym=other_sym
            )
        return cur_nodes, cur_inputs, cur_outputs

    def _run_intra_phase_gemm_barrier_remat(
        cur_nodes: list[tuple[Node, tuple[int, ...]]],
        cur_inputs: tuple[int, ...],
        cur_outputs: tuple[tuple[str, int], ...],
        *,
        target_sym: str | None = None,
    ) -> tuple[
        list[tuple[Node, tuple[int, ...]]],
        tuple[int, ...],
        tuple[tuple[str, int], ...],
    ]:
        """Bandwidth- and peak-aware intra-phase consumer remat of pure elementwise
        ops across GEMM barriers.

        In second-order reverse-over-reverse AD, cheap activation derivatives
        (e.g., clamp masks, sigmoid/silu/gelu derivatives) computed before a
        dynamic contraction frequently stay live across that contraction into a
        post-GEMM pointwise consumer. Cloning only pure elementwise cones once
        per post-GEMM phase (never splitting a G1 -> Phi -> G2 stage and never
        duplicating across co-fusible sibling consumers) reduces cross-barrier
        HBM traffic, improves L2 chunk size, and collapses multi-output producer
        regions whenever ``post_peak <= pre_peak``.
        """
        sym_eff = big_sym if target_sym is None else target_sym
        try:
            cur_shapes = _infer_step_sym_shapes(
                cur_nodes, cur_inputs, dynamic_axes, symbol_order, index_target_symbols
            )
        except ValueError:
            return cur_nodes, cur_inputs, cur_outputs
        cur_sym = [_sym_product(cur_shapes[i]).sym for i in range(len(cur_nodes))]
        cur_bpu = _compute_step_bpu(
            cur_nodes, cur_shapes, cur_sym, sym_eff, lowp_mode=lowp_mode
        )
        pre_peak, _ = _compute_peak_bpu(
            cur_nodes, cur_outputs, cur_sym, cur_bpu, sym_eff
        )
        # Skip intra-phase GEMM-barrier cloning on single-symbol FP32 graphs
        # (such as standalone residual MLPs that fuse into zero-scratch
        # `fused_fp32_mlp` kernels downstream); engage on low-precision graphs
        # and multi-symbol graphs where dynamic stacks dominate scratch pressure.
        is_multi_sym = len(symbol_order) >= 2
        if not lowp_mode and not is_multi_sym:
            return cur_nodes, cur_inputs, cur_outputs
        hw_p = getattr(target, "hardware_profile", None) if target is not None else None
        l2_b = getattr(hw_p, "l2_cache_bytes", None)
        if tier0_trigger_bpu is None and isinstance(l2_b, int) and l2_b > 0:
            # On multi-symbol graphs engage intra-phase GEMM-barrier remat once
            # per-unit live footprint crowds an L2 chunk (~L2 / 49152, e.g. 2 KiB/unit
            # on 96 MiB L2); on single-symbol graphs (standalone residual MLPs that
            # fuse into zero-scratch fused-MLP kernels downstream) keep the stricter
            # L2 / 24576 threshold so fused-MLP matching is preserved.
            l2_div = 49152 if is_multi_sym else 24576
            intra_trigger = max(eff_tier0_bpu, l2_b // l2_div)
        else:
            intra_trigger = eff_tier0_bpu
        if pre_peak < intra_trigger:
            return cur_nodes, cur_inputs, cur_outputs
        cand_nodes, cand_inputs, cand_outputs, did_intra = _run_mincut_remat(
            cur_nodes,
            cur_inputs,
            cur_outputs,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            big_sym=sym_eff,
            ai_target=ai_ew_target,
            lowp_mode=lowp_mode,
            allow_einsum=False,
            max_einsum_macs=0,
            per_node_overhead_bytes=ew_overhead_b,
            min_cross_bpu=256 if lowp_mode else 512,
            reorder_by_phase=False,
            jit_emit_before_consumer=True,
            gemm_barrier_macs=256,
            elementwise_only=True,
        )
        if not did_intra:
            return cur_nodes, cur_inputs, cur_outputs
        post_shapes = _infer_step_sym_shapes(
            cand_nodes, cand_inputs, dynamic_axes, symbol_order, index_target_symbols
        )
        post_sym = [_sym_product(post_shapes[i]).sym for i in range(len(cand_nodes))]
        post_bpu = _compute_step_bpu(
            cand_nodes, post_shapes, post_sym, sym_eff, lowp_mode=lowp_mode
        )
        post_peak, _ = _compute_peak_bpu(
            cand_nodes, cand_outputs, post_sym, post_bpu, sym_eff
        )
        # On multi-symbol graphs accept bandwidth-saving intra-phase remat
        # (`did_intra` guarantees a roofline-profitable cross-barrier cut with
        # bpu > 0) whenever global peak live footprint does not regress
        # (`post_peak <= pre_peak`); on single-symbol graphs require a strict
        # peak reduction (`post_peak < pre_peak`) to avoid disrupting standalone
        # fused-MLP pattern matching.
        if (post_peak <= pre_peak) if is_multi_sym else (post_peak < pre_peak):
            return cand_nodes, cand_inputs, cand_outputs
        return cur_nodes, cur_inputs, cur_outputs

    init_peak, _ = _compute_peak_bpu(nodes, outputs, step_sym, step_bpu, big_sym)
    if init_peak < eff_tier0_bpu:
        return _run_secondary_tier0(nodes, inputs, outputs)

    # Tier 0 (bandwidth-driven cheap elementwise + fused-only einsum JIT remat):
    # When cross-phase dynamic footprint exceeds L2 cache (>= eff_tier0_bpu) but
    # does not need full GEMM block checkpointing (< tier1_trigger_bpu), run exact
    # s-t min-cut with allow_einsum="fused_only" (allowing forward einsum clones
    # strictly when they fuse in-register inside a backward FusedStaticChain /
    # TileCrossGemm consumer with zero extra launches) and emit cloned ops
    # just-in-time before their consumer without phase reordering.
    if init_peak < tier1_trigger_bpu:
        nodes, inputs, outputs, _ = _run_mincut_remat(
            nodes,
            inputs,
            outputs,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            big_sym=big_sym,
            ai_target=ai_ew_target,
            lowp_mode=lowp_mode,
            allow_einsum="fused_only",
            max_einsum_macs=0,
            per_node_overhead_bytes=ew_overhead_b,
            min_cross_bpu=256 if lowp_mode else 512,
            reorder_by_phase=False,
            jit_emit_before_consumer=True,
            target=target,
        )
        nodes, inputs, outputs = _run_intra_phase_gemm_barrier_remat(
            nodes, inputs, outputs
        )
        return _run_secondary_tier0(nodes, inputs, outputs)

    # Roofline-calibrated remat arithmetic intensity (FLOPs per saved HBM byte):
    # Only engage multi-kernel block rematerialization once actual per-unit
    # dynamic VRAM pressure reaches tier1_trigger_bpu (default 80 KiB/unit, i.e.
    # ~16 GB at 200K dynamic units), preserving peak L2 chunking and zero launch
    # overhead on graphs that already fit comfortably in GPU memory while
    # delivering 3x-5x VRAM compression on OOM-bound deep graphs.
    peak_ref = init_peak * 2 if lowp_mode else init_peak
    is_tc = prec in ("bf16", "fp16", "tf32")
    if peak_ref >= max(20480, tier2_trigger_bpu):
        ai_target = 96.0 if is_tc else 36.0
    elif peak_ref >= max(8192, tier1_trigger_bpu):
        ai_target = 64.0 if is_tc else 20.0
    else:
        ai_target = 40.0 if is_tc else 12.0

    allow_einsum = True
    nodes, inputs, outputs, _ = _run_mincut_remat(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        big_sym=big_sym,
        ai_target=ai_target,
        lowp_mode=lowp_mode,
        allow_einsum=allow_einsum,
        per_node_overhead_bytes=6 if lowp_mode else 12,
        min_cross_bpu=max(
            512, min(1024 if lowp_mode else 2048, tier1_trigger_bpu // 4)
        ),
    )
    return nodes, inputs, outputs
