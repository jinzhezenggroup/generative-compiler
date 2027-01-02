"""First-class ``GraphMessageMacroTile`` analysis and band-local remat planning.

In multi-hop sparse/graph message-passing programs (both forward and reverse-mode
AD), each interaction hop typically executes:

1. Edge-axis feature transforms and static-weight contractions over ``(E, ...)``,
2. Optional receiver-local segmented reductions such as ``runtime_indexed_max``
   and ``runtime_indexed_scatter_add`` along a common receiver index tensor
   (e.g. segmented softmax / per-receiver normalization) interleaved with pure
   pointwise receiver-axis ``(N, ...)`` operations and receiver-local
   ``runtime_indexed_select`` gathers,
3. Terminal ``runtime_indexed_scatter_add`` reductions into ``(N, ...)`` node
   states (or backward gradients into source/receiver nodes and edge inputs).

Flat barrier-based phase analysis treats every ``E -> N -> E`` transition as a
global synchronization barrier, fragmenting each hop across segmented-softmax
reductions and forcing wide ``(E, W)`` activations to materialize in full-extent
HBM both across intra-hop softmax barriers and across forward-to-backward hops.

This module provides a 100% general, model-agnostic IR analysis and structured
checkpoint/remat planner that:

- Automatically discovers ``(edge_sym, node_sym, dst_index_step)`` from symbolic
  shapes and ``runtime_indexed_{max,scatter_add,select}`` topology (no hardcoded
  symbol or tensor names),
- Groups maximal single-hop message-passing blocks into first-class
  :class:`GraphMessageMacroTile` records whose receiver-local ``dst_idx``
  reductions and pointwise ``node_sym`` chains stay strictly inside the tile,
- Computes hardware-roofline arithmetic intensity and L2 band budgets directly
  from :class:`~generative_compiler.common.cuda_target.CudaTargetInfo`, and
- Plans and applies exact s-t min-cut band-local backward recomputation
  (:class:`MacroTileRematPlan`) so wide forward ``(E, W)`` intermediates whose
  recomputation cost lies below the target's roofline knee are recomputed inside
  the consuming backward band rather than written to full-extent HBM.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

from ..ad.dynamic_remat import (
    _CHEAP_ALU_OPS,
    _HIGH_COST_EW_OPS,
    _TRIVIAL_VIEW_OPS,
    AllowEinsumMode,
    _compute_fused_remat_roofline_ai,
    _dce_steps,
    _dinic_min_cut,
    _emit_remat_cone_dfs,
    _find_fusable_phase_remat_einsums,
    _infer_step_sym_shapes,
    _is_materialized_view,
    _pick_fanout_symbol,
    _remat_op_flops,
)
from ..common.cuda_target import CudaTargetInfo, cuda_hardware_profile
from ..ir.dynamic_symbolic import DynamicAxisSpec, SymDim, _sym_product
from ..ir.program import Program

if typing.TYPE_CHECKING:
    from ..ir.ir import Node

__all__ = [
    "GraphMessageMacroTile",
    "MacroTileRematPlan",
    "ReceiverBandReduction",
    "analyze_graph_message_macro_tiles",
    "compute_macro_tile_phases",
    "compute_target_band_edge_cap",
    "compute_target_l2_bytes",
    "compute_target_roofline_ai",
    "is_macro_tile_enabled",
    "plan_and_apply_macro_tile_remat",
]

# Ops that are strictly elementwise/pointwise along a leading dynamic axis
# (zero cross-element dataflow along axis 0).
_PURE_POINTWISE_NODE_OPS = _TRIVIAL_VIEW_OPS | _CHEAP_ALU_OPS | _HIGH_COST_EW_OPS


@dataclass(frozen=True, slots=True)
class ReceiverBandReduction:
    """One receiver-indexed reduction inside a :class:`GraphMessageMacroTile`."""

    step: int
    op: str
    src_step: int
    index_step: int
    is_internal: bool


@dataclass(frozen=True, slots=True)
class GraphMessageMacroTile:
    """Maximal single-hop message-passing block on ``(node_sym, edge_sym)``."""

    tile_id: int
    edge_sym: str
    node_sym: str
    dst_index_step: int
    step_indices: tuple[int, ...]
    internal_reductions: tuple[ReceiverBandReduction, ...]
    terminal_reductions: tuple[int, ...]
    node_inputs: tuple[int, ...]
    edge_inputs: tuple[int, ...]
    edge_outputs: tuple[int, ...]
    direction: str
    peak_edge_bpu: int
    escaped_edge_bpu: int


@dataclass(frozen=True, slots=True)
class MacroTileRematPlan:
    """Structured checkpoint and band-local recomputation plan across hops."""

    edge_sym: str | None
    node_sym: str | None
    dst_index_step: int | None
    tiles: tuple[GraphMessageMacroTile, ...]
    compact_boundary_steps: frozenset[int]
    recomputable_edge_steps: frozenset[int]
    estimated_saved_bpu: int
    ai_target: float
    target_l2_bytes: int
    applied: bool


def is_macro_tile_enabled(override: bool | None = None) -> bool:
    """Return whether macro-tile analysis and receiver-band execution are enabled.

    Respects an explicit boolean ``override`` first, then the ``GC_MACRO_TILE``
    (or legacy ``GQC_MACRO_TILE``) environment variable (``0``/``false``/``off``/``no``
    disables), defaulting to ``True``.
    """
    if override is not None:
        return bool(override)
    from generative_compiler.common.env import env_flag_enabled

    return env_flag_enabled("GC_MACRO_TILE", "GQC_MACRO_TILE", default=True)


def compute_target_l2_bytes(target: CudaTargetInfo | str | None) -> int:
    """Derive L2 cache capacity in bytes strictly from ``CudaTargetInfo``.

    Uses :attr:`CudaHardwareProfile.l2_cache_bytes` whenever populated in the
    target catalog, falling back to a conservative architecture-scaled capacity
    derived from ``compute_capability_major`` only when the profile leaves L2
    unspecified.
    """
    if target is None:
        return 40 * 1024 * 1024
    prof = (
        target.hardware_profile
        if isinstance(target, CudaTargetInfo)
        else cuda_hardware_profile(target)
    )
    if isinstance(prof.l2_cache_bytes, int) and prof.l2_cache_bytes > 0:
        return int(prof.l2_cache_bytes)
    major = target.compute_capability_major if isinstance(target, CudaTargetInfo) else 8
    if major >= 10:
        return 96 * 1024 * 1024
    if major >= 9:
        return 48 * 1024 * 1024
    return 24 * 1024 * 1024


def compute_target_roofline_ai(
    target: CudaTargetInfo | str | None,
    gemm_precision: str = "fp32",
) -> float:
    """Derive the roofline rematerialization AI threshold (FLOPs per HBM byte).

    Balances extra band-local recomputation FLOPs against eliminated HBM write +
    read traffic. Stays strictly below the compute-bound ridge point derived
    from ``CudaTargetInfo`` so rematerialized tensors execute faster inside L2
    than round-tripping through DRAM while compute-heavy bottlenecks remain
    narrow checkpoints.
    """
    prec = str(gemm_precision).lower()
    is_lowp = prec in ("bf16", "fp16")
    is_tc = is_lowp or prec == "tf32"
    major = target.compute_capability_major if isinstance(target, CudaTargetInfo) else 8
    prof = (
        target.hardware_profile
        if isinstance(target, CudaTargetInfo)
        else (cuda_hardware_profile(target) if target is not None else None)
    )
    bw = prof.memory_bandwidth_gb_s if prof is not None else None

    # Estimate conservative effective roofline knee (FLOP/B) from architecture
    # generation and memory bandwidth, keeping AI strictly in the bandwidth-bound
    # regime so band-local recomputation eliminates wide rotations, gates,
    # elementwise activations, and narrow views without adding compute-bound
    # GEMM FLOPs.
    if is_lowp:
        if major >= 10:
            base_ai = 24.0
        elif major >= 9:
            base_ai = 20.0
        else:
            base_ai = 16.0
    elif is_tc:
        base_ai = 16.0 if major >= 10 else 12.0
    else:
        if major >= 10:
            base_ai = 10.0
        elif major >= 9:
            base_ai = 8.0
        else:
            base_ai = 8.0

    # Higher bandwidth lowers the hardware ridge point slightly; scale smoothly
    # only for very high-bandwidth HBM3 parts (> 2500 GB/s).
    if bw is not None and bw > 2500.0 and not is_lowp:
        base_ai *= 2000.0 / float(bw)
    return max(6.0, float(base_ai))


def compute_target_band_edge_cap(
    target: CudaTargetInfo | str | None,
    peak_bpu: int,
    ext_bpu: int,
    *,
    use_lowp_gemm: bool = False,
    has_static_accum: bool = False,
    total_chunk_ops: int = 0,
    l2_utilization: float = 0.95,
    is_receiver_band: bool = True,
) -> int:
    """Select the largest L2-resident receiver-band edge capacity from ``CudaTargetInfo``.

    For low-precision or static-accumulator receiver bands, enforces
    ``peak_bpu * E_band <= l2_utilization * l2_cache_bytes``. For strict FP32
    SIMT inference bands on wide-L2 architectures (``major >= 10``), uses a
    wave-occupancy-aware L2 budget (``1.25 * l2_cache_bytes`` for receiver
    bands, ``1.5 * l2_cache_bytes`` for standard segments) so SIMT SGEMM and
    receiver-band CSR reductions do not collapse below 32K rows and double
    kernel launch overhead.
    """
    l2_bytes = compute_target_l2_bytes(target)
    major = target.compute_capability_major if isinstance(target, CudaTargetInfo) else 8
    # Allow strict FP32 SIMT inference receiver bands on wide-L2 architectures
    # (major >= 10) to use the same wave-occupancy L2 budget (1.5 * l2_bytes)
    # as standard FP32 segments so wide hops stay at 24K/32K/64K instead of
    # collapsing to 16K and doubling kernel launch overhead.
    if is_receiver_band:
        if not use_lowp_gemm and not has_static_accum and major >= 10:
            budget = max(
                int(l2_bytes * l2_utilization),
                (l2_bytes * 3) // 2,
            )
        else:
            budget = max(4 * 1024 * 1024, int(l2_bytes * l2_utilization))
    elif not use_lowp_gemm and not has_static_accum and major >= 10:
        budget = (l2_bytes * 3) // 2
    else:
        budget = l2_bytes
    eff_bpu = max(1, int(peak_bpu) + (int(ext_bpu) // 2 if has_static_accum else 0))

    candidates = (131072, 98304, 65536, 49152, 32768, 24576, 16384, 12288, 8192)
    min_cap = 16384 if (not use_lowp_gemm and not has_static_accum) else 8192
    for cap in candidates:
        if cap < min_cap:
            break
        if cap > 65536 and not has_static_accum:
            continue
        if (
            cap >= 49152
            and not is_receiver_band
            and not has_static_accum
            and total_chunk_ops < 60
        ):
            continue
        if eff_bpu * cap <= budget:
            return cap
    return min_cap


def _unwrap_index_root(
    nodes: typing.Sequence[tuple[Node, tuple[int, ...]]],
    step: int,
) -> int:
    """Strip zero-copy view ops to recover the canonical index tensor step."""
    cur = step
    seen: set[int] = set()
    while cur not in seen:
        seen.add(cur)
        nd, ops = nodes[cur]
        if nd.op in ("reshape", "stop_gradient") and len(ops) == 1:
            cur = ops[0]
            continue
        break
    return cur


def _identify_message_passing_axes(
    nodes: typing.Sequence[tuple[Node, tuple[int, ...]]],
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
) -> tuple[str | None, str | None, int | None]:
    """Structurally infer ``(edge_sym, node_sym, dst_index_step)`` from the IR.

    Selects the primary high-cardinality ``edge_sym`` and identifies the
    canonical receiver index tensor ``dst_index_step`` as the index step with
    the highest number of axis-0 ``runtime_indexed_max`` /
    ``runtime_indexed_scatter_add`` reductions targeting a distinct lower-
    cardinality ``node_sym``.
    """
    edge_sym = _pick_fanout_symbol(
        list(nodes), list(sym_shapes), symbol_order, index_target_symbols
    )
    if edge_sym is None:
        return None, None, None

    # Tally (node_sym, canonical_idx_step) across axis-0 reductions from edge_sym.
    # Weight runtime_indexed_max higher because segmented max/softmax always
    # anchors on the receiver (CSR row) index rather than the sender index.
    scores: dict[tuple[str, int], int] = {}
    for i, (nd, ops) in enumerate(nodes):
        if nd.op not in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            continue
        is_max = nd.op == "runtime_indexed_max"
        src_st = ops[1] if is_max else ops[0]
        maps = ops[2:] if is_max else ops[1:]
        if len(maps) != 1 or tuple(nd.attrs.get("axes", ())) != (0,):
            continue
        src_sh = sym_shapes[src_st]
        dst_sh = sym_shapes[i]
        if not src_sh or not dst_sh:
            continue
        if src_sh[0] != SymDim(edge_sym, 1):
            continue
        if dst_sh[0].sym is None or dst_sh[0].factor != 1 or dst_sh[0].sym == edge_sym:
            continue
        node_sym_cand = dst_sh[0].sym
        idx_root = _unwrap_index_root(nodes, maps[0])
        key = (node_sym_cand, idx_root)
        scores[key] = scores.get(key, 0) + (16 if is_max else 1)

    if not scores:
        return edge_sym, None, None

    (node_sym, dst_idx_step), _ = max(scores.items(), key=lambda kv: (kv[1], -kv[0][1]))
    return edge_sym, node_sym, dst_idx_step


def compute_macro_tile_phases(
    nodes: typing.Sequence[tuple[Node, tuple[int, ...]]],
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    edge_sym: str,
    node_sym: str | None,
    dst_index_step: int | None,
) -> tuple[list[int], list[bool], list[int], set[int], set[int]]:
    """Compute receiver-band-aware monotonic ``(tile_phase, has_e_anc, sub_key)``.

    Unlike flat barrier phase numbering (which increments phase on *every*
    ``edge_sym -> node_sym -> edge_sym`` transition), this analysis recognizes
    that a receiver-indexed reduction (``runtime_indexed_max`` or
    ``runtime_indexed_scatter_add`` along ``dst_index_step``) followed by pure
    pointwise ``node_sym`` ops and ``runtime_indexed_select(..., dst_index_step)``
    stays strictly inside a single receiver band ``[n0, n1)`` with zero global
    barrier!

    Returns:
        ``(tile_phase, has_e_anc, sub_key, band_local_node_steps, internal_red_steps)``
        where ``band_local_node_steps`` marks ``node_sym`` steps whose value for
        receiver ``n`` depends exclusively on edges of receiver ``n`` within the
        same ``tile_phase`` (safe to execute inside that tile's receiver band).
    """
    n_steps = len(nodes)
    step_sym = [_sym_product(sym_shapes[i]).sym for i in range(n_steps)]
    has_e_anc = [False] * n_steps
    tile_phase = [0] * n_steps
    sub_key = [0] * n_steps

    # Track whether a node_sym step produced in phase p is strictly receiver-local
    # to phase p (i.e. produced by a dst_index_step reduction or a pure pointwise
    # chain over same-phase receiver-local node_sym steps and constants/earlier-
    # phase node_sym steps).
    # Maps step -> (phase, is_receiver_local_in_phase).
    node_recv_local_phase: dict[int, int] = {}
    is_dst_red = [False] * n_steps

    # Precompute node_sym steps consumed by any non-dst_idx edge op (e.g. src_idx
    # gather or cross-hop residual state): such tensors are cross-hop node states,
    # NOT receiver-band-internal scratch, so downstream dst_idx gathers on them
    # cleanly start the next hop's tile_phase.
    non_dst_node_consumers: set[int] = set()
    if node_sym is not None:
        for i, (nd, ops) in enumerate(nodes):
            if step_sym[i] == edge_sym:
                is_dst_sel = (
                    dst_index_step is not None
                    and nd.op == "runtime_indexed_select"
                    and len(ops) == 2
                    and tuple(nd.attrs.get("axes", ())) == (0,)
                    and _unwrap_index_root(nodes, ops[1]) == dst_index_step
                )
                for op_pos, ch in enumerate(ops):
                    if step_sym[ch] == node_sym and not (is_dst_sel and op_pos == 0):
                        non_dst_node_consumers.add(ch)

    def _is_leading_node_tensor(st_i: int) -> bool:
        if node_sym is None:
            return False
        sh = sym_shapes[st_i]
        return (
            bool(sh)
            and sh[0] == SymDim(node_sym, 1)
            and all(d.is_static for d in sh[1:])
        )

    def _is_row_local_node_op(st_i: int, nd_i: Node, ops_i: tuple[int, ...]) -> bool:
        """Return True iff ``nd_i`` computes each row ``n`` independently along axis 0."""
        if not _is_leading_node_tensor(st_i):
            return False
        op_nm = nd_i.op
        if op_nm in _PURE_POINTWISE_NODE_OPS:
            if op_nm == "transpose":
                axes = tuple(int(a) for a in nd_i.attrs.get("axes", ()))
                return bool(axes) and axes[0] == 0
            if op_nm == "slice":
                ranges = tuple(nd_i.attrs.get("ranges", ()))
                if not ranges or not ops_i:
                    return False
                lo0, hi0 = int(ranges[0][0]), int(ranges[0][1])
                return lo0 == 0 and hi0 == int(nodes[ops_i[0]][0].spec.shape[0])
            if op_nm == "broadcast":
                axes = tuple(int(a) for a in nd_i.attrs.get("axes", ()))
                return (
                    bool(ops_i)
                    and 0 in axes
                    and _is_leading_node_tensor(ops_i[0])
                    and axes[0] == 0
                )
            return True
        if op_nm == "concat":
            return int(nd_i.attrs.get("axis", 0)) != 0
        if op_nm in ("gather", "indexed_gather"):
            return int(nd_i.attrs.get("axis", 0)) != 0
        if op_nm == "reduce":
            red_axes = tuple(int(a) for a in nd_i.attrs.get("axes", ()))
            return (
                bool(ops_i) and 0 not in red_axes and _is_leading_node_tensor(ops_i[0])
            )
        if op_nm == "einsum" and len(ops_i) == 2:
            # Row-local static-weight contraction: one operand all-static, the
            # dynamic operand and output both keep node_sym uncontracted on axis 0.
            labels = tuple(tuple(int(v) for v in lbl) for lbl in nd_i.attrs["labels"])
            out_lbl = tuple(int(v) for v in nd_i.attrs["output"])
            if len(labels) != 2 or not out_lbl:
                return False
            st0 = all(d.is_static for d in sym_shapes[ops_i[0]])
            st1 = all(d.is_static for d in sym_shapes[ops_i[1]])
            if st0 == st1:
                return False
            dyn_pos = 1 if st0 else 0
            w_pos = 0 if st0 else 1
            x_lbl, w_lbl = labels[dyn_pos], labels[w_pos]
            return (
                _is_leading_node_tensor(ops_i[dyn_pos])
                and bool(x_lbl)
                and x_lbl[0] == out_lbl[0]
                and x_lbl[0] not in w_lbl
                and x_lbl.count(x_lbl[0]) == 1
                and out_lbl.count(out_lbl[0]) == 1
            )
        return False

    for i, (nd, ops) in enumerate(nodes):
        s_i = step_sym[i]
        is_big = s_i == edge_sym
        if nd.op in ("input", "constant"):
            has_e_anc[i] = is_big
            tile_phase[i] = 0
            sub_key[i] = -2
            continue

        anc_big = is_big or any(has_e_anc[ch] for ch in ops)
        has_e_anc[i] = anc_big
        if not anc_big:
            tile_phase[i] = 0
            sub_key[i] = -1
            continue

        if is_big:
            # Check if this step is a receiver-local gather on dst_index_step!
            is_dst_gather = (
                dst_index_step is not None
                and nd.op == "runtime_indexed_select"
                and len(ops) == 2
                and tuple(nd.attrs.get("axes", ())) == (0,)
                and _unwrap_index_root(nodes, ops[1]) == dst_index_step
            )
            p = 0
            for op_pos, ch in enumerate(ops):
                if step_sym[ch] != edge_sym and has_e_anc[ch]:
                    # A gather along dst_index_step from a receiver-local node_sym
                    # tensor produced in phase p_ch stays in phase p_ch (ZERO
                    # cross-band barrier!). Any other E<-N dependency (e.g.
                    # src_idx gather or cross-node MLP output) starts phase p_ch + 1.
                    if (
                        is_dst_gather
                        and op_pos == 0
                        and ch not in non_dst_node_consumers
                        and ch in node_recv_local_phase
                        and node_recv_local_phase[ch] == tile_phase[ch]
                    ):
                        cp = tile_phase[ch]
                    else:
                        cp = tile_phase[ch] + 1
                else:
                    cp = tile_phase[ch]
                p = max(p, cp)
            tile_phase[i] = p
            sub_key[i] = 0
        else:
            p = max((tile_phase[ch] for ch in ops), default=0)
            tile_phase[i] = p
            # Check if this is a receiver-local dst_index_step reduction from edge_sym.
            if (
                node_sym is not None
                and dst_index_step is not None
                and nd.op in ("runtime_indexed_scatter_add", "runtime_indexed_max")
                and tuple(nd.attrs.get("axes", ())) == (0,)
                and _is_leading_node_tensor(i)
            ):
                is_max = nd.op == "runtime_indexed_max"
                src_st = ops[1] if is_max else ops[0]
                maps = ops[2:] if is_max else ops[1:]
                if (
                    len(maps) == 1
                    and _unwrap_index_root(nodes, maps[0]) == dst_index_step
                    and sym_shapes[src_st]
                    and sym_shapes[src_st][0] == SymDim(edge_sym, 1)
                ):
                    is_dst_red[i] = True
                    node_recv_local_phase[i] = p
            elif (
                node_sym is not None
                and s_i == node_sym
                and _is_row_local_node_op(i, nd, ops)
            ):
                # Row-local op on leading-axis node_sym (pointwise, trailing-axis
                # reduce like RMSNorm/LayerNorm, or static-weight linear map):
                # receiver-local in phase p iff every same-phase has_e_anc operand
                # is itself receiver-local in phase p.
                all_local_ok = True
                for ch in ops:
                    if step_sym[ch] is None:
                        continue
                    if step_sym[ch] != node_sym or not _is_leading_node_tensor(ch):
                        all_local_ok = False
                        break
                    if (
                        has_e_anc[ch]
                        and tile_phase[ch] == p
                        and node_recv_local_phase.get(ch) != p
                    ):
                        all_local_ok = False
                        break
                if all_local_ok:
                    node_recv_local_phase[i] = p

            reads_same_phase_post = any(
                tile_phase[ch] == p and sub_key[ch] >= 1 for ch in ops
            )
            sub_key[i] = 2 if reads_same_phase_post else 1

    # Identify which dst_index_step reductions and pointwise node_sym steps are
    # ACTUALLY internal to a single receiver band: consumed by a dst_idx gather
    # in the same tile_phase AND never consumed by a non-dst_idx edge gather
    # (which marks a cross-hop node state boundary such as residual node updates).
    non_dst_node_consumers: set[int] = set()
    for i, (nd, ops) in enumerate(nodes):
        if step_sym[i] == edge_sym:
            is_dst_sel = (
                dst_index_step is not None
                and nd.op == "runtime_indexed_select"
                and len(ops) == 2
                and tuple(nd.attrs.get("axes", ())) == (0,)
                and _unwrap_index_root(nodes, ops[1]) == dst_index_step
            )
            for op_pos, ch in enumerate(ops):
                if step_sym[ch] == node_sym and not (is_dst_sel and op_pos == 0):
                    non_dst_node_consumers.add(ch)

    internal_consumers_by_phase: dict[int, set[int]] = {}
    for i, (nd, ops) in enumerate(nodes):
        if (
            step_sym[i] == edge_sym
            and dst_index_step is not None
            and nd.op == "runtime_indexed_select"
            and len(ops) == 2
            and tuple(nd.attrs.get("axes", ())) == (0,)
            and _unwrap_index_root(nodes, ops[1]) == dst_index_step
        ):
            ch0 = ops[0]
            p_i = tile_phase[i]
            if (
                ch0 not in non_dst_node_consumers
                and node_recv_local_phase.get(ch0) == p_i
            ):
                internal_consumers_by_phase.setdefault(p_i, set()).add(ch0)

    # Back-propagate within each phase along receiver-local node_sym edges to
    # collect the exact internal receiver-band node steps and reductions.
    band_local_node_steps: set[int] = set()
    internal_red_steps: set[int] = set()
    for p_i, roots in internal_consumers_by_phase.items():
        stack = list(roots)
        while stack:
            u = stack.pop()
            if u in band_local_node_steps:
                continue
            if node_recv_local_phase.get(u) != p_i:
                continue
            band_local_node_steps.add(u)
            if is_dst_red[u]:
                internal_red_steps.add(u)
                continue
            for ch in nodes[u][1]:
                if (
                    node_recv_local_phase.get(ch) == p_i
                    and ch not in band_local_node_steps
                ):
                    stack.append(ch)

    return tile_phase, has_e_anc, sub_key, band_local_node_steps, internal_red_steps


def _program_to_flat_steps(
    program: Program,
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
]:
    """Convert a TensorIR ``Program`` into flat ``(nodes, inputs, outputs)``."""
    node_to_idx: dict[Node, int] = {}
    nodes: list[tuple[Node, tuple[int, ...]]] = []
    inputs: list[int] = []
    for nd in program.nodes:
        idx = len(nodes)
        node_to_idx[nd] = idx
        ops = tuple(node_to_idx[ch] for ch in nd.inputs)
        nodes.append((nd, ops))
        if nd.op == "input":
            inputs.append(idx)
    outputs = tuple((name, node_to_idx[nd]) for name, nd in program.outputs.items())
    return nodes, tuple(inputs), outputs


def analyze_graph_message_macro_tiles(
    program_or_nodes: Program | list[tuple[Node, tuple[int, ...]]],
    *,
    inputs: tuple[int, ...] | None = None,
    outputs: tuple[tuple[str, int], ...] | None = None,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    gemm_precision: str = "fp32",
) -> tuple[
    str | None,
    str | None,
    int | None,
    tuple[GraphMessageMacroTile, ...],
]:
    """Detect maximal single-hop :class:`GraphMessageMacroTile` blocks in a graph.

    Accepts either a :class:`~generative_compiler.tensor.ir.Program` (pre-AD or
    post-AD) or a flattened ``(nodes, inputs, outputs)`` step list.
    """
    if isinstance(program_or_nodes, Program):
        nodes, inputs_t, outputs_t = _program_to_flat_steps(program_or_nodes)
    else:
        nodes = program_or_nodes
        if inputs is None or outputs is None:
            raise ValueError(
                "inputs and outputs are required when passing a flat step list"
            )
        inputs_t = inputs
        outputs_t = outputs

    if not dynamic_axes or not symbol_order or not nodes:
        return None, None, None, ()

    try:
        sym_shapes = _infer_step_sym_shapes(
            nodes, inputs_t, dynamic_axes, symbol_order, index_target_symbols
        )
    except ValueError:
        return None, None, None, ()

    edge_sym, node_sym, dst_idx_step = _identify_message_passing_axes(
        nodes, sym_shapes, symbol_order, index_target_symbols
    )
    if edge_sym is None or node_sym is None or dst_idx_step is None:
        return edge_sym, node_sym, dst_idx_step, ()

    n_steps = len(nodes)
    step_sym = [_sym_product(sym_shapes[i]).sym for i in range(n_steps)]
    lowp_mode = str(gemm_precision).lower() in ("bf16", "fp16")
    step_bpu = [
        int(_sym_product(sym_shapes[i]).factor)
        * (
            2
            if (
                lowp_mode
                and nodes[i][0].spec.dtype == "float32"
                and int(_sym_product(sym_shapes[i]).factor) >= 8
            )
            else int(nodes[i][0].spec.itemsize)
        )
        if step_sym[i] == edge_sym
        else 0
        for i in range(n_steps)
    ]

    tile_phase, _, _, band_local_node_steps, internal_red_steps = (
        compute_macro_tile_phases(nodes, sym_shapes, edge_sym, node_sym, dst_idx_step)
    )

    # Group steps belonging to each macro-tile phase: all edge_sym compute steps,
    # band-local internal node_sym steps, and direct edge_sym -> non-edge_sym
    # terminal reductions in that phase.
    phase_steps: dict[int, list[int]] = {}
    for i, (nd, ops) in enumerate(nodes):
        if nd.op in ("input", "constant"):
            continue
        p = tile_phase[i]
        if step_sym[i] == edge_sym or i in band_local_node_steps:
            phase_steps.setdefault(p, []).append(i)
        elif nd.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
            is_max = nd.op == "runtime_indexed_max"
            src_st = ops[1] if is_max else ops[0]
            if step_sym[src_st] == edge_sym:
                phase_steps.setdefault(p, []).append(i)

    # Build global consumer map to classify escaping edge_outputs and direction.
    consumers_of: list[list[int]] = [[] for _ in range(n_steps)]
    for i, (_, ops) in enumerate(nodes):
        for ch in ops:
            consumers_of[ch].append(i)
    output_steps = {idx for _, idx in outputs_t}

    tiles: list[GraphMessageMacroTile] = []
    seen_backward = False
    for p in sorted(phase_steps):
        st_list = sorted(phase_steps[p])
        if not any(step_sym[i] == edge_sym for i in st_list):
            continue
        st_set = set(st_list)

        internal_reds: list[ReceiverBandReduction] = []
        terminal_reds: list[int] = []
        node_in_set: set[int] = set()
        edge_in_set: set[int] = set()
        edge_out_set: set[int] = set()
        scatter_maps: set[int] = set()

        for i in st_list:
            nd, ops = nodes[i]
            if nd.op in ("runtime_indexed_scatter_add", "runtime_indexed_max"):
                is_max = nd.op == "runtime_indexed_max"
                src_st = ops[1] if is_max else ops[0]
                maps = ops[2:] if is_max else ops[1:]
                idx_root = _unwrap_index_root(nodes, maps[0]) if maps else -1
                if idx_root >= 0:
                    scatter_maps.add(idx_root)
                if i in internal_red_steps:
                    internal_reds.append(
                        ReceiverBandReduction(
                            step=i,
                            op=nd.op,
                            src_step=src_st,
                            index_step=idx_root,
                            is_internal=True,
                        )
                    )
                else:
                    terminal_reds.append(i)

            for ch in ops:
                if ch in st_set:
                    continue
                if step_sym[ch] == node_sym:
                    node_in_set.add(ch)
                elif step_sym[ch] == edge_sym:
                    edge_in_set.add(ch)

            if step_sym[i] == edge_sym and (
                i in output_steps or any(c not in st_set for c in consumers_of[i])
            ):
                edge_out_set.add(i)

        # A tile is structurally a backward message-passing block if it scatters
        # to multiple distinct node index maps (e.g. both src_idx and dst_idx),
        # writes a graph edge output (e.g. edge_grad), or follows an already-
        # entered reverse sweep.
        scatters_multiple_maps = len(scatter_maps) >= 2
        writes_edge_output = any(i in output_steps for i in edge_out_set)
        if seen_backward or writes_edge_output or scatters_multiple_maps:
            direction = "backward"
            seen_backward = True
        else:
            direction = "forward"

        # Compute peak live edge bytes/unit inside the tile.
        local_last: dict[int, int] = {}
        for pos, st in enumerate(st_list):
            for ch in nodes[st][1]:
                if ch in st_set:
                    local_last[ch] = pos
        diff = [0] * (len(st_list) + 2)
        for pos, st in enumerate(st_list):
            if step_sym[st] != edge_sym:
                continue
            nd, ops = nodes[st]
            if nd.op in _TRIVIAL_VIEW_OPS and not _is_materialized_view(nd, ops, nodes):
                continue
            b = step_bpu[st]
            if b <= 0:
                continue
            end_pos = len(st_list) if st in edge_out_set else local_last.get(st, pos)
            diff[pos] += b
            diff[min(end_pos, len(st_list)) + 1] -= b
        cur_b = peak_b = 0
        for d in diff:
            cur_b += d
            peak_b = max(peak_b, cur_b)

        esc_bpu = sum(
            step_bpu[st]
            for st in edge_out_set
            if not (
                nodes[st][0].op in _TRIVIAL_VIEW_OPS
                and not _is_materialized_view(nodes[st][0], nodes[st][1], nodes)
            )
        )

        tiles.append(
            GraphMessageMacroTile(
                tile_id=len(tiles),
                edge_sym=edge_sym,
                node_sym=node_sym,
                dst_index_step=dst_idx_step,
                step_indices=tuple(st_list),
                internal_reductions=tuple(internal_reds),
                terminal_reductions=tuple(terminal_reds),
                node_inputs=tuple(sorted(node_in_set)),
                edge_inputs=tuple(sorted(edge_in_set)),
                edge_outputs=tuple(sorted(edge_out_set)),
                direction=direction,
                peak_edge_bpu=int(peak_b),
                escaped_edge_bpu=int(esc_bpu),
            )
        )

    return edge_sym, node_sym, dst_idx_step, tuple(tiles)


def _run_macro_tile_mincut_remat(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None,
    edge_sym: str,
    node_sym: str,
    dst_idx_step: int,
    ai_target: float,
    lowp_mode: bool,
    allow_einsum: AllowEinsumMode = "fused_only",
    max_einsum_macs: int = 0,
    per_node_overhead_bytes: int = 12,
    min_cross_bpu: int = 1024,
    target: CudaTargetInfo | str | None = None,
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
    frozenset[int],
    frozenset[int],
    int,
    bool,
]:
    """Macro-tile-aware exact s-t Min-Cut band-local backward recomputation.

    Uses :func:`compute_macro_tile_phases` so receiver-local softmax /
    normalization round-trips stay inside the SAME tile phase (preventing
    redundant duplication across intra-hop softmax barriers), while running
    exact Dinic s-t min-cut on cross-hop forward-to-backward ``(E, W)``
    activations calibrated to the target's hardware roofline ``ai_target``.
    """
    n_steps = len(nodes)
    sym_shapes = _infer_step_sym_shapes(
        nodes, inputs, dynamic_axes, symbol_order, index_target_symbols
    )
    step_sym = [_sym_product(sym_shapes[i]).sym for i in range(n_steps)]
    tile_phase, _, sub_key, _, _ = compute_macro_tile_phases(
        nodes, sym_shapes, edge_sym, node_sym, dst_idx_step
    )
    max_phase = max(tile_phase, default=0)
    if max_phase < 1:
        return nodes, inputs, outputs, frozenset(), frozenset(), 0, False

    step_bpu: list[int] = []
    for i, (nd, _) in enumerate(nodes):
        if step_sym[i] != edge_sym:
            step_bpu.append(0)
            continue
        p = _sym_product(sym_shapes[i])
        item_b = (
            2
            if (lowp_mode and nd.spec.dtype == "float32" and int(p.factor) >= 8)
            else int(nd.spec.itemsize)
        )
        step_bpu.append(int(p.factor) * item_b)

    output_set = {idx for _, idx in outputs}

    op_flops: list[int | None] = [None] * n_steps
    for i, (nd, ops) in enumerate(nodes):
        if step_sym[i] == edge_sym and nd.op not in ("input", "constant"):
            op_flops[i] = _remat_op_flops(
                nd,
                ops,
                i,
                sym_shapes,
                step_sym,
                edge_sym,
                allow_einsum=allow_einsum,
                max_einsum_macs=max_einsum_macs,
            )

    # Group consumers per macro-tile phase (edge_sym compute + direct reductions).
    phase_consumers: dict[int, list[int]] = {}
    for i in range(n_steps):
        p = tile_phase[i]
        if p >= 1 and (step_sym[i] == edge_sym or sub_key[i] == 1):
            phase_consumers.setdefault(p, []).append(i)

    cross_use_phases: dict[int, set[int]] = {}
    phase_cross_targets: dict[int, set[int]] = {}
    for p, c_steps in phase_consumers.items():
        targets_p: set[int] = set()
        for c in c_steps:
            for ch in nodes[c][1]:
                if (
                    step_sym[ch] == edge_sym
                    and nodes[ch][0].op not in ("input", "constant")
                    and tile_phase[ch] < p
                ):
                    targets_p.add(ch)
                    cross_use_phases.setdefault(ch, set()).add(p)
        if targets_p:
            phase_cross_targets[p] = targets_p
    for idx in output_set:
        if step_sym[idx] == edge_sym:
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

    users_by_step: list[list[int]] = [[] for _ in range(n_steps)]
    for u_i, (_, ops_u) in enumerate(nodes):
        for ch_u in ops_u:
            users_by_step[ch_u].append(u_i)

    INF = 1 << 50
    phase_remat_plan: dict[int, tuple[set[int], set[int]]] = {}
    pinned_after_phase: set[int] = set(output_set)
    all_recomputable_steps: set[int] = set()
    all_compact_boundary: set[int] = set()
    saved_bpu_est = 0
    any_remat = False

    for p in sorted(phase_cross_targets.keys(), reverse=True):
        targets = phase_cross_targets[p]
        excluded_fused: set[int] = set()
        ai_fused_eff = (
            _compute_fused_remat_roofline_ai(
                target if isinstance(target, CudaTargetInfo) else None,
                lowp_mode=lowp_mode,
                fallback_ai=ai_target,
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
                    edge_sym,
                    tile_phase,
                    p,
                    targets,
                    users=users_by_step,
                    step_bpu=step_bpu,
                    base_op_flops=op_flops,
                    pinned_after_phase=pinned_after_phase,
                    cross_use_phases=cross_use_phases,
                    ai_target=ai_target,
                    lowp_mode=lowp_mode,
                    target=target if isinstance(target, CudaTargetInfo) else None,
                    excluded_einsums=frozenset(excluded_fused),
                )
                if allow_einsum == "fused_only"
                else {}
            )

            sub_nodes: set[int] = set()
            stack = list(targets)
            while stack:
                v = stack.pop()
                if v in sub_nodes:
                    continue
                nd_v, ops_v = nodes[v]
                if nd_v.op in ("input", "constant") or step_sym[v] != edge_sym:
                    continue
                sub_nodes.add(v)
                if op_flops[v] is None and v not in phase_fused_einsums:
                    continue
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

                if flops_v is None:
                    flow_edges.append((src_v, vin, INF))
                elif is_free_view:
                    pass
                elif is_fused_ein:
                    remat_eq = math.ceil(flops_v / ai_fused_eff)
                    flow_edges.append((src_v, vin, max(1, remat_eq)))
                else:
                    remat_eq = math.ceil(flops_v / ai_target) + per_node_overhead_bytes
                    flow_edges.append((src_v, vin, max(1, remat_eq)))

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

                if flops_v is not None:
                    for ch in ops_v:
                        ch_idx = v_to_idx.get(ch)
                        if ch_idx is not None:
                            ch_out = 2 + 2 * ch_idx + 1
                            flow_edges.append((ch_out, vin, INF))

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
            for u in remat_targets:
                if u in cross_use_phases:
                    cross_use_phases[u].discard(p)
                if u not in pinned_after_phase:
                    saved_bpu_est += step_bpu[u]
            for u in targets:
                if u not in remat_targets:
                    pinned_after_phase.add(u)
                    all_compact_boundary.add(u)
            for ck in kept_checkpoints:
                if tile_phase[ck] < p:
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

    # Emit each phase's rematerialized cone just-in-time right before its first
    # consumer inside the consuming macro-tile phase so cloned wide (E, W) ops
    # stay strictly band-local in L2 scratch and never escape to full-E HBM.
    new_nodes: list[tuple[Node, tuple[int, ...]]] = []
    old_to_new: list[int] = [-1] * n_steps
    phase_local_maps: dict[int, dict[int, int]] = {}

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
        nd, ops = nodes[old_i]
        p_cur = tile_phase[old_i]
        if p_cur in phase_remat_plan and (
            step_sym[old_i] == edge_sym or sub_key[old_i] == 1
        ):
            needed_p, remat_t_p = phase_remat_plan[p_cur]
            local_map_p = phase_local_maps.setdefault(p_cur, {})
            for ch in ops:
                if ch in remat_t_p and ch not in local_map_p and old_to_new[ch] >= 0:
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
    new_nodes, new_inputs, new_outputs = _dce_steps(new_nodes, new_inputs, new_outputs)

    # Fail-closed topological integrity check.
    for idx_chk, (_, ops_chk) in enumerate(new_nodes):
        for ch_chk in ops_chk:
            if not (0 <= ch_chk < idx_chk):
                raise RuntimeError(
                    f"graph_macro_tile topological violation at step {idx_chk}: operand {ch_chk}"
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


def plan_and_apply_macro_tile_remat(
    nodes: list[tuple[Node, tuple[int, ...]]],
    inputs: tuple[int, ...],
    outputs: tuple[tuple[str, int], ...],
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: CudaTargetInfo | str | None = None,
    gemm_precision: str = "fp32",
    min_cross_bpu: int | None = None,
    enabled: bool | None = None,
    allow_einsum: AllowEinsumMode = "fused_only",
) -> tuple[
    list[tuple[Node, tuple[int, ...]]],
    tuple[int, ...],
    tuple[tuple[str, int], ...],
    MacroTileRematPlan,
]:
    """Analyze multi-hop message-passing tiles and apply band-local backward remat.

    Runs only on multi-hop sparse/graph programs that actually contain
    ``GraphMessageMacroTile`` blocks with cross-hop escaped ``(E, W)`` traffic
    exceeding ``min_cross_bpu`` (default: ``1024 B/edge`` for FP32, ``512 B/edge``
    for BF16/FP16). Single-hop graphs and dense/static programs pass through
    untouched with zero overhead.
    """
    l2_bytes = compute_target_l2_bytes(target)
    ai_target = compute_target_roofline_ai(target, gemm_precision)
    if not is_macro_tile_enabled(enabled) or not dynamic_axes or not symbol_order:
        return (
            nodes,
            inputs,
            outputs,
            MacroTileRematPlan(
                edge_sym=None,
                node_sym=None,
                dst_index_step=None,
                tiles=(),
                compact_boundary_steps=frozenset(),
                recomputable_edge_steps=frozenset(),
                estimated_saved_bpu=0,
                ai_target=ai_target,
                target_l2_bytes=l2_bytes,
                applied=False,
            ),
        )

    edge_sym, node_sym, dst_idx_step, tiles = analyze_graph_message_macro_tiles(
        nodes,
        inputs=inputs,
        outputs=outputs,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        gemm_precision=gemm_precision,
    )
    if edge_sym is None or node_sym is None or dst_idx_step is None or len(tiles) < 2:
        return (
            nodes,
            inputs,
            outputs,
            MacroTileRematPlan(
                edge_sym=edge_sym,
                node_sym=node_sym,
                dst_index_step=dst_idx_step,
                tiles=tiles,
                compact_boundary_steps=frozenset(),
                recomputable_edge_steps=frozenset(),
                estimated_saved_bpu=0,
                ai_target=ai_target,
                target_l2_bytes=l2_bytes,
                applied=False,
            ),
        )

    lowp_mode = str(gemm_precision).lower() in ("bf16", "fp16")
    eff_min_cross = (
        int(min_cross_bpu)
        if min_cross_bpu is not None
        else (512 if lowp_mode else 1024)
    )
    # Only engage multi-hop band-local recomputation when forward tiles escape
    # non-trivial (E, W) traffic across hops (or when total cross-hop footprint
    # exceeds eff_min_cross).
    total_fwd_escaped = sum(
        t.escaped_edge_bpu for t in tiles if t.direction == "forward"
    )
    if total_fwd_escaped < eff_min_cross:
        return (
            nodes,
            inputs,
            outputs,
            MacroTileRematPlan(
                edge_sym=edge_sym,
                node_sym=node_sym,
                dst_index_step=dst_idx_step,
                tiles=tiles,
                compact_boundary_steps=frozenset(),
                recomputable_edge_steps=frozenset(),
                estimated_saved_bpu=0,
                ai_target=ai_target,
                target_l2_bytes=l2_bytes,
                applied=False,
            ),
        )

    (
        new_nodes,
        new_inputs,
        new_outputs,
        compact_boundary,
        recomp_steps,
        saved_bpu,
        applied,
    ) = _run_macro_tile_mincut_remat(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        edge_sym=edge_sym,
        node_sym=node_sym,
        dst_idx_step=dst_idx_step,
        ai_target=ai_target,
        lowp_mode=lowp_mode,
        # Recompute non-contraction edge transforms plus forward einsums
        # strictly when they fuse in-register inside a backward FusedStaticChain
        # / TileCrossGemm consumer (zero extra kernel launches or intermediate HBM).
        allow_einsum=allow_einsum,
        max_einsum_macs=0,
        per_node_overhead_bytes=6 if lowp_mode else 12,
        min_cross_bpu=eff_min_cross,
        target=target,
    )
    plan = MacroTileRematPlan(
        edge_sym=edge_sym,
        node_sym=node_sym,
        dst_index_step=dst_idx_step,
        tiles=tiles,
        compact_boundary_steps=compact_boundary,
        recomputable_edge_steps=recomp_steps,
        estimated_saved_bpu=saved_bpu,
        ai_target=ai_target,
        target_l2_bytes=l2_bytes,
        applied=applied,
    )
    return new_nodes, new_inputs, new_outputs, plan
