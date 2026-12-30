"""Shared multi-stream CUDA DAG scheduler for static (DFT) and dynamic (MLIP) emitters.

Assigns a sequence of kernel/cuBLAS operations to up to ``n_lanes`` CUDA streams
using exact RAW/WAR/WAW hazard detection, vector-clock transitive reduction, and
live-interval CUDA event slot allocation so CUDA Graph capture executes independent
branches as a hardware-parallel DAG.
"""

from __future__ import annotations

import heapq
import typing
from collections import deque
from dataclasses import dataclass

FP16_SCRATCH_RESOURCE = "__fp16_scratch__"


@dataclass(frozen=True)
class DagOp:
    """One schedulable GPU operation in program order.

    ``writes`` and ``reads`` track logical tensor buffers (dynamic slot IDs or
    ``("static_range", start, end)`` byte intervals) used for hazard tracking
    and chunk accumulation checks.

    Shared ephemeral FP16/BF16 scratch accesses and coalescing barriers are
    recorded explicitly on each operation rather than inferred from emitted C++
    text:

    - ``reads_scratch``: True when this operation consumes a value written to
      ``fp16_scratch`` by an earlier operation.
    - ``writes_scratch``: True when this operation writes into ``fp16_scratch``
      (either overwriting offset 0 or casting an operand into a disjoint upper
      slice). Simultaneous ``reads_scratch=True`` and ``writes_scratch=True``
      is supported (e.g., dynamic batched GEMM reusing ``a16`` from scratch
      while casting ``b16`` into an aligned slice).
    - ``scratch_producer_op``: Program-order op index of the upstream scratch
      producer consumed when ``reads_scratch=True`` (remapped across
      reordering by :func:`remap_reordered_dag_ops`).
    - ``coalescing_barrier``: True when the operation uses external/library
      scratch or side-channel state (e.g., cuSOLVER, CSR/BSS, fused MLP,
      im2col, or ``d_linalg_err``) and must not be crossed during symbolic
      coalescing.
    """

    op_id: int
    writes: tuple[typing.Any, ...]
    reads: tuple[typing.Any, ...]
    uses_cublas: bool = False
    cost: int = 1
    force_lane0: bool = False
    reads_scratch: bool = False
    writes_scratch: bool = False
    scratch_producer_op: int | None = None
    coalescing_barrier: bool = False


@dataclass(frozen=True)
class DagSchedule:
    """Result of multi-stream CUDA DAG scheduling."""

    has_parallel_lanes: bool
    lane_of: dict[int, int]
    waits_before: dict[int, tuple[int, ...]]
    event_slot: dict[int, int]
    step_clock: dict[int, tuple[int, ...]]
    ord_of: dict[int, int]
    max_live_events: int


def _resource_conflict(
    a_keys: tuple[typing.Any, ...], b_keys: tuple[typing.Any, ...]
) -> bool:
    """Return True if two resource-key tuples overlap (exact ID or byte-interval)."""
    if not a_keys or not b_keys:
        return False
    a_ranges: list[tuple[int, int]] = []
    a_exact: set[typing.Any] = set()
    for k in a_keys:
        if isinstance(k, tuple) and len(k) == 3 and k[0] == "static_range":
            a_ranges.append((k[1], k[2]))
        else:
            a_exact.add(k)
    for k in b_keys:
        if isinstance(k, tuple) and len(k) == 3 and k[0] == "static_range":
            s2, e2 = k[1], k[2]
            for s1, e1 in a_ranges:
                if s1 < e2 and s2 < e1:
                    return True
        elif k in a_exact:
            return True
    return False


def _default_hazard(a: DagOp, b: DagOp) -> bool:
    """Return True if two operations conflict on shared buffers, cuBLAS, or scratch."""
    if a.uses_cublas and b.uses_cublas:
        return True
    if (a.writes_scratch and (b.writes_scratch or b.reads_scratch)) or (
        b.writes_scratch and a.reads_scratch
    ):
        return True
    return (
        _resource_conflict(a.writes, b.writes)
        or _resource_conflict(a.writes, b.reads)
        or _resource_conflict(b.writes, a.reads)
    )


def effective_scratch_producer(ops: typing.Sequence[DagOp], idx: int) -> int | None:
    """Return the upstream producer op index for a scratch-reading op.

    Prefers the explicit ``scratch_producer_op`` recorded during lowering. If a
    caller constructs ``DagOp(..., reads_scratch=True)`` without an explicit
    producer index, falls back to the nearest preceding ``writes_scratch`` op.
    """
    op = ops[idx]
    if not op.reads_scratch:
        return None
    if op.scratch_producer_op is not None:
        return op.scratch_producer_op
    for prev_i in range(idx - 1, -1, -1):
        if ops[prev_i].writes_scratch:
            return prev_i
    return None


def prepare_coalesce_targets(
    ops: typing.Sequence[DagOp],
    op_syms: typing.Sequence[str | None],
    op_kinds: typing.Sequence[str],
) -> tuple[list[str | None], list[str]]:
    """Compute per-op coalescing symbols and kinds from structured scratch metadata.

    A scratch consumer participates in its chunk symbol cluster iff its
    effective scratch producer is a valid earlier op that itself remained
    eligible for that same chunk symbol (transitively demoting downstream
    consumers whose upstream producer chain was demoted).
    """
    coal_syms: list[str | None] = []
    coal_kinds: list[str] = []
    for idx, (op, cs, ck) in enumerate(zip(ops, op_syms, op_kinds, strict=True)):
        if op.reads_scratch:
            prod = effective_scratch_producer(ops, idx)
            if prod is None or prod < 0 or prod >= idx or coal_syms[prod] != cs:
                coal_syms.append(None)
                coal_kinds.append("none")
                continue
        coal_syms.append(cs)
        coal_kinds.append(ck)
    return coal_syms, coal_kinds


def remap_reordered_dag_ops(
    ops: typing.Sequence[DagOp],
    perm: typing.Sequence[int],
) -> list[DagOp]:
    """Apply ``perm`` to ``ops``, reindexing ``op_id`` and ``scratch_producer_op``.

    Keeps all structured resource, scratch, and barrier metadata attached to
    each operation across dependency-preserving reorderings.
    """
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(perm)}
    reordered: list[DagOp] = []
    for new_i, old_k in enumerate(perm):
        op = ops[old_k]
        new_prod: int | None = None
        if op.scratch_producer_op is not None:
            new_prod = old_to_new[op.scratch_producer_op]
            if new_prod >= new_i:
                raise ValueError(
                    "Reordering violated scratch producer dependency: "
                    f"producer {new_prod} >= consumer {new_i}"
                )
        reordered.append(
            DagOp(
                op_id=new_i,
                writes=op.writes,
                reads=op.reads,
                uses_cublas=op.uses_cublas,
                cost=op.cost,
                force_lane0=op.force_lane0,
                reads_scratch=op.reads_scratch,
                writes_scratch=op.writes_scratch,
                scratch_producer_op=new_prod,
                coalescing_barrier=op.coalescing_barrier,
            )
        )
    return reordered


def schedule_cuda_dag_lanes(
    ops: typing.Sequence[DagOp],
    *,
    n_lanes: int = 4,
    n_events: int = 256,
    min_ops: int = 16,
    hazard_fn: typing.Callable[[DagOp, DagOp], bool] | None = None,
) -> DagSchedule:
    """Schedule ``ops`` across up to ``n_lanes`` CUDA streams with exact hazard tracking.

    Events ``0 .. n_lanes - 1`` are reserved for fork/join synchronization at
    graph entry and exit; cross-lane dependency events are allocated from the
    pool ``[n_lanes, n_events)`` using exact live-interval recycling.
    """
    ord_of = {op.op_id: idx for idx, op in enumerate(ops)}
    empty = DagSchedule(
        has_parallel_lanes=False,
        lane_of={op.op_id: 0 for op in ops},
        waits_before={op.op_id: () for op in ops},
        event_slot={},
        step_clock={
            op.op_id: (idx,) + (-1,) * (n_lanes - 1) for idx, op in enumerate(ops)
        },
        ord_of=ord_of,
        max_live_events=0,
    )
    if len(ops) < min_ops or n_lanes < 2:
        return empty

    conflicts = hazard_fn if hazard_fn is not None else _default_hazard
    op_by_id = {op.op_id: op for op in ops}

    lane_of: dict[int, int] = {}
    lane_load = [0] * n_lanes
    step_finish: dict[int, int] = {}
    lane_clock: list[list[int]] = [[-1] * n_lanes for _ in range(n_lanes)]
    step_clock: dict[int, tuple[int, ...]] = {}
    waits_before: dict[int, tuple[int, ...]] = {}
    needs_event: set[int] = set()
    lane_ops: list[list[int]] = [[] for _ in range(n_lanes)]

    for idx, op in enumerate(ops):
        i = op.op_id
        # Find the latest conflicting predecessor on each lane.
        latest_on_lane = [-1] * n_lanes
        for lane in range(n_lanes):
            for j in reversed(lane_ops[lane]):
                if conflicts(op, op_by_id[j]):
                    latest_on_lane[lane] = j
                    break

        if op.uses_cublas or op.force_lane0:
            chosen = 0
        else:
            best_score = None
            chosen = 0
            for lane in range(n_lanes):
                parent_ready = max(
                    (
                        step_finish[j]
                        for src, j in enumerate(latest_on_lane)
                        if j >= 0 and src != lane
                    ),
                    default=0,
                )
                start_t = max(lane_load[lane], parent_ready)
                cross_cnt = sum(
                    1
                    for src, j in enumerate(latest_on_lane)
                    if j >= 0 and src != lane and ord_of[j] > lane_clock[lane][src]
                )
                score = (start_t, cross_cnt, lane_load[lane], lane)
                if best_score is None or score < best_score:
                    best_score = score
                    chosen = lane

        waits: list[int] = []
        clk = lane_clock[chosen]
        for src, j in enumerate(latest_on_lane):
            if j >= 0 and src != chosen and ord_of[j] > clk[src]:
                waits.append(j)
                needs_event.add(j)
                jclk = step_clock[j]
                for k in range(n_lanes):
                    clk[k] = max(clk[k], jclk[k])

        waits_before[i] = tuple(waits)
        lane_of[i] = chosen
        lane_ops[chosen].append(i)
        clk[chosen] = idx
        step_clock[i] = tuple(clk)
        start_t = max(
            [lane_load[chosen], *(step_finish[j] for j in latest_on_lane if j >= 0)]
        )
        lane_load[chosen] = start_t + op.cost
        step_finish[i] = start_t + op.cost

    if len(set(lane_of.values())) <= 1:
        return empty

    # Exact live-interval event-slot allocation: a slot is never reused until its
    # final cross-lane consumer has emitted cudaStreamWaitEvent.
    last_waiter: dict[int, int] = {}
    for idx, op in enumerate(ops):
        for j in waits_before[op.op_id]:
            last_waiter[j] = idx

    free_slots: deque[int] = deque(range(n_lanes, n_events))
    event_slot: dict[int, int] = {}
    max_live_events = 0
    for idx, op in enumerate(ops):
        i = op.op_id
        for j in waits_before[i]:
            if last_waiter[j] == idx:
                free_slots.append(event_slot[j])
        if i in needs_event:
            if not free_slots:
                return empty
            event_slot[i] = free_slots.popleft()
            live = (n_events - n_lanes) - len(free_slots)
            max_live_events = max(max_live_events, live)

    return DagSchedule(
        has_parallel_lanes=True,
        lane_of=lane_of,
        waits_before=waits_before,
        event_slot=event_slot,
        step_clock=step_clock,
        ord_of=ord_of,
        max_live_events=max_live_events,
    )


def coalesce_symbolic_dag_ops(
    ops: typing.Sequence[DagOp],
    op_syms: typing.Sequence[str | None],
    op_kinds: typing.Sequence[str],
    *,
    target_sym: str,
    barriers: typing.AbstractSet[int] = frozenset(),
    extra_rw: typing.Sequence[tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]]
    | None = None,
) -> list[int]:
    """Dependency-preserving list scheduler that clusters ``target_sym`` ops.

    Reorders ``ops`` within each barrier-delimited interval while strictly
    preserving every RAW/WAR/WAW hazard (on both exact resource IDs and
    overlapping ``("static_range", start, end)`` byte intervals) so that
    independent static or lower-cardinality ops do not fragment contiguous
    ``target_sym`` chunkable segments.
    """
    n = len(ops)
    if n <= 2 or not any(s == target_sym for s in op_syms):
        return list(range(n))

    # Partition [0, n) at full scheduling barriers (explicit barrier set,
    # op.coalescing_barrier, or opaque side-effecting ops with no tracked
    # buffer or scratch accesses) so no op ever crosses a barrier.
    effective_barriers = set(barriers)
    for idx, op in enumerate(ops):
        if op.coalescing_barrier or (
            not op.writes
            and not op.reads
            and not op.reads_scratch
            and not op.writes_scratch
        ):
            effective_barriers.add(idx)

    intervals: list[tuple[int, int]] = []
    cur_lo = 0
    for idx in range(n):
        if idx in effective_barriers:
            if cur_lo < idx:
                intervals.append((cur_lo, idx))
            intervals.append((idx, idx + 1))
            cur_lo = idx + 1
    if cur_lo < n:
        intervals.append((cur_lo, n))

    perm: list[int] = []
    for lo, hi in intervals:
        m = hi - lo
        if m <= 2 or not any(op_syms[k] == target_sym for k in range(lo, hi)):
            perm.extend(range(lo, hi))
            continue

        # Build exact RAW/WAR/WAW precedence DAG over [lo, hi).
        succs: list[set[int]] = [set() for _ in range(m)]
        indeg = [0] * m
        exact_last_w: dict[typing.Any, int] = {}
        exact_reads: dict[typing.Any, list[int]] = {}
        range_writes: list[tuple[int, int, int]] = []
        range_reads: list[tuple[int, int, int]] = []

        def _add_edge(u: int, v: int) -> None:
            if u != v and v not in succs[u]:
                succs[u].add(v)
                indeg[v] += 1

        for loc_i in range(m):
            gi = lo + loc_i
            op = ops[gi]
            scr_w = (FP16_SCRATCH_RESOURCE,) if op.writes_scratch else ()
            scr_r = (FP16_SCRATCH_RESOURCE,) if op.reads_scratch else ()
            w_keys = (
                op.writes + scr_w + (extra_rw[gi][0] if extra_rw is not None else ())
            )
            r_keys = (
                op.reads + scr_r + (extra_rw[gi][1] if extra_rw is not None else ())
            )

            # Explicit scratch producer dependency inside the same barrier interval.
            if (
                op.reads_scratch
                and op.scratch_producer_op is not None
                and lo <= op.scratch_producer_op < hi
            ):
                _add_edge(op.scratch_producer_op - lo, loc_i)

            # RAW edges from prior writers of each read key.
            for k in r_keys:
                if isinstance(k, tuple) and len(k) == 3 and k[0] == "static_range":
                    s2, e2 = k[1], k[2]
                    for s1, e1, u in range_writes:
                        if s1 < e2 and s2 < e1:
                            _add_edge(u, loc_i)
                else:
                    u = exact_last_w.get(k)
                    if u is not None:
                        _add_edge(u, loc_i)

            # WAW and WAR edges from prior writers/readers of each write key.
            for k in w_keys:
                if isinstance(k, tuple) and len(k) == 3 and k[0] == "static_range":
                    s2, e2 = k[1], k[2]
                    for s1, e1, u in range_writes:
                        if s1 < e2 and s2 < e1:
                            _add_edge(u, loc_i)
                    for s1, e1, u in range_reads:
                        if s1 < e2 and s2 < e1:
                            _add_edge(u, loc_i)
                else:
                    u = exact_last_w.get(k)
                    if u is not None:
                        _add_edge(u, loc_i)
                    for u_r in exact_reads.get(k, ()):
                        _add_edge(u_r, loc_i)

            # Record reads first, then writes (same-op read+write is handled cleanly).
            for k in r_keys:
                if isinstance(k, tuple) and len(k) == 3 and k[0] == "static_range":
                    range_reads.append((k[1], k[2], loc_i))
                else:
                    exact_reads.setdefault(k, []).append(loc_i)
            for k in w_keys:
                if isinstance(k, tuple) and len(k) == 3 and k[0] == "static_range":
                    range_writes.append((k[1], k[2], loc_i))
                else:
                    exact_last_w[k] = loc_i
                    exact_reads[k] = []

        # Priority Kahn topological sort: flush non-target_sym ops before entering
        # a target_sym cluster, then greedily drain all compatible target_sym ops.
        ready_sym: list[int] = []
        ready_other: list[int] = []
        for loc_i in range(m):
            if indeg[loc_i] == 0:
                gi = lo + loc_i
                if op_syms[gi] == target_sym:
                    heapq.heappush(ready_sym, loc_i)
                else:
                    heapq.heappush(ready_other, loc_i)

        in_cluster = False
        accum_targets: list[typing.Any] = []
        written_targets: list[typing.Any] = []

        def _cluster_compatible(loc_i: int) -> bool:
            gi = lo + loc_i
            op_k = ops[gi]
            ck = op_kinds[gi]
            acc_t = tuple(accum_targets)
            if acc_t and _resource_conflict(op_k.reads, acc_t):
                return False
            if ck == "accum":
                if _resource_conflict(
                    op_k.writes, tuple(accum_targets) + tuple(written_targets)
                ):
                    return False
            elif acc_t and _resource_conflict(op_k.writes, acc_t):
                return False
            return True

        def _emit(loc_i: int) -> None:
            perm.append(lo + loc_i)
            for v in succs[loc_i]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    gv = lo + v
                    if op_syms[gv] == target_sym:
                        heapq.heappush(ready_sym, v)
                    else:
                        heapq.heappush(ready_other, v)

        while ready_sym or ready_other:
            if in_cluster:
                chosen: int | None = None
                deferred: list[int] = []
                while ready_sym:
                    cand = heapq.heappop(ready_sym)
                    if _cluster_compatible(cand):
                        chosen = cand
                        break
                    deferred.append(cand)
                for d_i in deferred:
                    heapq.heappush(ready_sym, d_i)
                if chosen is not None:
                    gi = lo + chosen
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].writes)
                    written_targets.extend(ops[gi].writes)
                    _emit(chosen)
                    continue
                if ready_sym:
                    # Remaining ready target_sym ops conflict with the current cluster's
                    # accum targets: start a fresh target_sym cluster immediately rather
                    # than interleaving unrelated static/lower-cardinality ops.
                    accum_targets.clear()
                    written_targets.clear()
                    nxt = heapq.heappop(ready_sym)
                    gi = lo + nxt
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].writes)
                    written_targets.extend(ops[gi].writes)
                    _emit(nxt)
                else:
                    in_cluster = False
                    accum_targets.clear()
                    written_targets.clear()
                    _emit(heapq.heappop(ready_other))
            else:
                if ready_other:
                    _emit(heapq.heappop(ready_other))
                else:
                    in_cluster = True
                    accum_targets.clear()
                    written_targets.clear()
                    nxt = heapq.heappop(ready_sym)
                    gi = lo + nxt
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].writes)
                    written_targets.extend(ops[gi].writes)
                    _emit(nxt)

    assert len(perm) == n
    return perm


def select_chunked_segments(
    ops: typing.Sequence[DagOp],
    op_syms: typing.Sequence[str | None],
    op_kinds: typing.Sequence[str],
    *,
    target_sym: str,
    target_sid: int,
    dyn_slot_specs: typing.Sequence[tuple[int, int, int, int]],
    pinned_full_slots: typing.AbstractSet[int],
    slot_op_first: typing.Mapping[int, int],
    slot_op_last: typing.Mapping[int, int],
    min_seg_bpu: int,
) -> list[tuple[int, int, set[int], int]]:
    """Select maximal contiguous L2-chunkable segments for ``target_sym``.

    Operates exclusively on structured ``DagOp`` resource and scratch metadata
    (never inspecting emitted C++ statement strings) to guarantee:
    - A scratch consumer (``reads_scratch=True``, including mixed read+write
      ops) never starts a chunk and can only join a chunk that already contains
      its effective scratch producer.
    - No scratch producer inside ``[seg_lo, seg_hi]`` is separated from any
      downstream consumer ``c > seg_hi`` whose effective scratch producer lies
      inside ``[seg_lo, seg_hi]`` (trimmed to a fixed point).
    """
    n_ops = len(ops)
    producers = [effective_scratch_producer(ops, k) for k in range(n_ops)]
    segs: list[tuple[int, int, set[int], int]] = []
    idx_op = 0
    while idx_op < n_ops:
        if op_syms[idx_op] != target_sym or ops[idx_op].reads_scratch:
            idx_op += 1
            continue
        seg_lo = idx_op
        accum_targets: list[typing.Any] = []
        written_targets: list[typing.Any] = []
        while idx_op < n_ops:
            if op_syms[idx_op] != target_sym:
                break
            op_k = ops[idx_op]
            if op_k.reads_scratch:
                prod_k = producers[idx_op]
                if prod_k is None or prod_k < seg_lo or prod_k >= idx_op:
                    break
            ck_k = op_kinds[idx_op]
            acc_t = tuple(accum_targets)
            # Never read an accumulating target inside the same chunked segment,
            # and never write the same accumulating target twice in one segment.
            if acc_t and _resource_conflict(op_k.reads, acc_t):
                break
            if ck_k == "accum" and _resource_conflict(
                op_k.writes, acc_t + tuple(written_targets)
            ):
                break
            if ck_k != "accum" and acc_t and _resource_conflict(op_k.writes, acc_t):
                break
            if ck_k == "accum":
                accum_targets.extend(op_k.writes)
            written_targets.extend(op_k.writes)
            idx_op += 1

        seg_hi = idx_op - 1
        # Fixed-point trim: never leave a scratch producer inside [seg_lo, seg_hi]
        # when any later op c > seg_hi consumes scratch produced inside [seg_lo, seg_hi].
        while seg_hi >= seg_lo:
            escaped_prod: int | None = None
            for c_idx in range(seg_hi + 1, n_ops):
                if not ops[c_idx].reads_scratch:
                    continue
                prod_c = producers[c_idx]
                if prod_c is not None and seg_lo <= prod_c <= seg_hi:
                    if escaped_prod is None or prod_c < escaped_prod:
                        escaped_prod = prod_c
            if escaped_prod is None:
                break
            seg_hi = escaped_prod - 1

        if seg_hi < idx_op - 1:
            idx_op = max(seg_lo + 1, seg_hi + 1)

        if seg_hi > seg_lo:
            local_sl: set[int] = set()
            local_bpu = 0
            for sl_id_c, (sid_c, bpu_c, _, _) in enumerate(dyn_slot_specs):
                if (
                    sid_c == target_sid
                    and sl_id_c not in pinned_full_slots
                    and sl_id_c in slot_op_first
                    and seg_lo <= slot_op_first[sl_id_c]
                    and slot_op_last[sl_id_c] <= seg_hi
                ):
                    local_sl.add(sl_id_c)
                    local_bpu += bpu_c
            if local_bpu >= min_seg_bpu:
                segs.append((seg_lo, seg_hi, local_sl, local_bpu))
    return segs
