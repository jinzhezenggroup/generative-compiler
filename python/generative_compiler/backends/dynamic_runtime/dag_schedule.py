"""Backend-agnostic multi-lane DAG scheduler and symbolic segment coalescing.

Assigns a sequence of dynamic or static operations to up to ``n_lanes``
concurrent execution lanes (e.g. CUDA/HIP streams, Metal command queues, WebGPU
passes, or CPU worker queues) using exact RAW/WAR/WAW hazard detection,
vector-clock transitive reduction, live-interval event slot recycling,
dependency-preserving symbolic coalescing, and cache-chunkable segment
selection.

This module is pure stdlib + layer-0 :mod:`generative_compiler.common.dag_schedule`
with zero NumPy or vendor-backend dependencies.
"""

from __future__ import annotations

import heapq
import typing

from generative_compiler.common.dag_schedule import (
    DagOp,
    DagSchedule,
    _resource_conflict,
    schedule_cuda_dag_lanes,
)
from generative_compiler.common.dag_schedule import (
    _default_hazard as _default_hazard,  # noqa: PLC0414
)

# Canonical resource token representing ephemeral low-precision activation scratch.
FP16_SCRATCH_RESOURCE = "__fp16_scratch__"
LOWP_SCRATCH_RESOURCE = FP16_SCRATCH_RESOURCE

# Target-agnostic alias for multi-lane DAG scheduling.
schedule_dag_lanes = schedule_cuda_dag_lanes

__all__ = [
    "FP16_SCRATCH_RESOURCE",
    "LOWP_SCRATCH_RESOURCE",
    "DagOp",
    "DagSchedule",
    "coalesce_symbolic_dag_ops",
    "effective_scratch_producer",
    "prepare_coalesce_targets",
    "remap_reordered_dag_ops",
    "schedule_cuda_dag_lanes",
    "schedule_dag_lanes",
    "select_chunked_segments",
]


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
                preferred_lane=op.preferred_lane,
                accum_writes=op.accum_writes,
            )
        )
    return reordered


def coalesce_symbolic_dag_ops(
    ops: typing.Sequence[DagOp],
    op_syms: typing.Sequence[str | None],
    op_kinds: typing.Sequence[str],
    *,
    target_sym: str,
    barriers: typing.AbstractSet[int] = frozenset(),
    extra_rw: typing.Sequence[tuple[tuple[typing.Any, ...], tuple[typing.Any, ...]]]
    | None = None,
    slot_bytes: typing.Mapping[typing.Any, int] | None = None,
    pinned_slots: typing.AbstractSet[typing.Any] = frozenset(),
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

        # Compute exact ASAP/ALAP symbolic-phase numbers across phase boundaries
        # (non-target_sym -> target_sym transitions and accum -> target_sym reads)
        # so greedy clustering maximally coalesces same-phase target_sym ops
        # without hoisting late-phase or rematerialized producers into earlier
        # clusters (which would defeat min-cut peak-memory reduction).
        preds_cnt = list(indeg)
        topo_q = [i for i in range(m) if preds_cnt[i] == 0]
        topo_ord: list[int] = []
        q_head = 0
        while q_head < len(topo_q):
            u = topo_q[q_head]
            q_head += 1
            topo_ord.append(u)
            for v in succs[u]:
                preds_cnt[v] -= 1
                if preds_cnt[v] == 0:
                    topo_q.append(v)

        has_sym_anc = [op_syms[lo + u] == target_sym for u in range(m)]
        for u in topo_ord:
            if has_sym_anc[u]:
                for v in succs[u]:
                    has_sym_anc[v] = True

        def _phase_step(u: int, v: int) -> int:
            gu, gv = lo + u, lo + v
            if op_syms[gv] == target_sym and has_sym_anc[u]:
                if op_syms[gu] != target_sym:
                    return 1
                if op_kinds[gu] == "accum":
                    acc_u = ops[gu].accum_writes
                    if not acc_u or _resource_conflict(ops[gv].reads, acc_u):
                        return 1
            return 0

        asap_phase = [0] * m
        for u in topo_ord:
            pu = asap_phase[u]
            for v in succs[u]:
                cand_p = pu + _phase_step(u, v)
                asap_phase[v] = max(asap_phase[v], cand_p)

        need_phase = list(asap_phase)
        for u in reversed(topo_ord):
            if succs[u]:
                al = min(need_phase[v] - _phase_step(u, v) for v in succs[u])
                need_phase[u] = max(need_phase[u], al)

        # Narrowing-consumer ALAP guard: ALAP shifting prevents hoisting late
        # rematerialized producers into earlier clusters, but delaying a
        # target_sym op whose strictly-same-phase inputs are wider than its own
        # target_sym outputs (e.g. a sparse contraction or reduction feeding a
        # distant phase) prevents those wide inputs from being cache-chunk-capped
        # and forces them to spill to full-extent main memory. Pin such narrowing
        # consumers back to asap_phase whenever doing so unlocks chunk-capping
        # of strictly more bytes than the op writes, while keeping every
        # predecessor phase consistent (`asap_phase <= need_phase <= alap`).
        if slot_bytes:
            preds_of: list[list[int]] = [[] for _ in range(m)]
            for u in range(m):
                for v in succs[u]:
                    preds_of[v].append(u)
            slot_writers: dict[typing.Any, list[int]] = {}
            slot_readers: dict[typing.Any, list[int]] = {}
            for loc_i in range(m):
                op_i = ops[lo + loc_i]
                for k in op_i.writes:
                    if k in slot_bytes and k not in pinned_slots:
                        slot_writers.setdefault(k, []).append(loc_i)
                for k in op_i.reads:
                    if k in slot_bytes and k not in pinned_slots:
                        slot_readers.setdefault(k, []).append(loc_i)
            # Iterate in topological order until convergence (typically 1-2 sweeps)
            # so chaining narrowing consumers unlocks upstream wide intermediates too.
            for _ in range(4):
                pinned_any = False
                for u in topo_ord:
                    gu = lo + u
                    if op_syms[gu] != target_sym:
                        continue
                    p0 = asap_phase[u]
                    if need_phase[u] <= p0:
                        continue
                    op_u = ops[gu]
                    acc_w_u = set(op_u.accum_writes)
                    out_b = sum(
                        slot_bytes.get(w, 0) for w in op_u.writes if w not in acc_w_u
                    )
                    # Sum bytes of non-pinned target_sym inputs written at <= p0
                    # whose EVERY other reader already finishes at <= p0 (so
                    # pinning u to p0 makes the slot local to phase p0).
                    unlocked_in_b = 0
                    seen_in: set[typing.Any] = set()
                    for k in op_u.reads:
                        if k in seen_in or k in pinned_slots:
                            continue
                        seen_in.add(k)
                        bk = slot_bytes.get(k, 0)
                        if bk <= 0:
                            continue
                        ws = slot_writers.get(k)
                        if not ws or any(
                            op_syms[lo + w_i] != target_sym or need_phase[w_i] > p0
                            for w_i in ws
                        ):
                            continue
                        rs = slot_readers.get(k, ())
                        if all(r_i == u or need_phase[r_i] <= p0 for r_i in rs):
                            unlocked_in_b += bk
                    if unlocked_in_b > out_b:
                        need_phase[u] = p0
                        pinned_any = True
                        # Propagate tightened phase bound to predecessors.
                        q_stk = [u]
                        while q_stk:
                            cur = q_stk.pop()
                            nc = need_phase[cur]
                            for pr in preds_of[cur]:
                                lim = nc - _phase_step(pr, cur)
                                if lim < need_phase[pr]:
                                    need_phase[pr] = max(asap_phase[pr], lim)
                                    q_stk.append(pr)
                if not pinned_any:
                    break

        # Phase-aware Kahn topological sort: within each phase P, flush
        # non-target_sym ops needed at or before P, then greedily drain all
        # compatible target_sym ops belonging to phase P without hoisting
        # strictly later-phase ops.
        ready_sym: list[tuple[int, int]] = []
        ready_other: list[tuple[int, int]] = []
        for loc_i in range(m):
            if indeg[loc_i] == 0:
                gi = lo + loc_i
                item = (need_phase[loc_i], loc_i)
                if op_syms[gi] == target_sym:
                    heapq.heappush(ready_sym, item)
                else:
                    heapq.heappush(ready_other, item)

        in_cluster = False
        cluster_phase = 0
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
                acc_w = op_k.accum_writes or op_k.writes
                if _resource_conflict(
                    acc_w, tuple(accum_targets) + tuple(written_targets)
                ):
                    return False
                if acc_t and _resource_conflict(op_k.writes, acc_t):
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
                    item = (need_phase[v], v)
                    if op_syms[gv] == target_sym:
                        heapq.heappush(ready_sym, item)
                    else:
                        heapq.heappush(ready_other, item)

        while ready_sym or ready_other:
            if in_cluster:
                chosen: int | None = None
                deferred: list[tuple[int, int]] = []
                while ready_sym and ready_sym[0][0] <= cluster_phase:
                    p_c, cand = heapq.heappop(ready_sym)
                    if _cluster_compatible(cand):
                        chosen = cand
                        break
                    deferred.append((p_c, cand))
                for d_item in deferred:
                    heapq.heappush(ready_sym, d_item)
                if chosen is not None:
                    gi = lo + chosen
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].accum_writes or ops[gi].writes)
                    written_targets.extend(ops[gi].writes)
                    _emit(chosen)
                    continue
                if ready_sym and ready_sym[0][0] <= cluster_phase:
                    # Remaining same-phase target_sym ops conflict with the
                    # current cluster's accum targets: start a fresh cluster.
                    accum_targets.clear()
                    written_targets.clear()
                    _, nxt = heapq.heappop(ready_sym)
                    gi = lo + nxt
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].accum_writes or ops[gi].writes)
                    written_targets.extend(ops[gi].writes)
                    _emit(nxt)
                elif ready_other and (
                    not ready_sym or ready_other[0][0] <= ready_sym[0][0]
                ):
                    in_cluster = False
                    accum_targets.clear()
                    written_targets.clear()
                    _, nxt_o = heapq.heappop(ready_other)
                    _emit(nxt_o)
                else:
                    # Advance directly to the next ready target_sym phase.
                    cluster_phase = ready_sym[0][0]
                    accum_targets.clear()
                    written_targets.clear()
                    _, nxt = heapq.heappop(ready_sym)
                    gi = lo + nxt
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].accum_writes or ops[gi].writes)
                    written_targets.extend(ops[gi].writes)
                    _emit(nxt)
            else:
                if ready_other and (
                    not ready_sym or ready_other[0][0] <= ready_sym[0][0]
                ):
                    _, nxt_o = heapq.heappop(ready_other)
                    _emit(nxt_o)
                else:
                    in_cluster = True
                    cluster_phase = ready_sym[0][0]
                    accum_targets.clear()
                    written_targets.clear()
                    _, nxt = heapq.heappop(ready_sym)
                    gi = lo + nxt
                    if op_kinds[gi] == "accum":
                        accum_targets.extend(ops[gi].accum_writes or ops[gi].writes)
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
    """Select maximal contiguous cache-chunkable segments for ``target_sym``.

    Operates exclusively on structured ``DagOp`` resource and scratch metadata
    (never inspecting emitted target source text) to guarantee:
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
            if ck_k == "accum":
                acc_w = op_k.accum_writes or op_k.writes
                if _resource_conflict(acc_w, acc_t + tuple(written_targets)):
                    break
                if acc_t and _resource_conflict(op_k.writes, acc_t):
                    break
                accum_targets.extend(acc_w)
            elif acc_t and _resource_conflict(op_k.writes, acc_t):
                break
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
                if (
                    prod_c is not None
                    and seg_lo <= prod_c <= seg_hi
                    and (escaped_prod is None or prod_c < escaped_prod)
                ):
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
