"""Receiver-Band L2-Resident Schedule & CUDA Lowering for dynamic message passing.

Partitions destination CSR rows (``dst_idx``) into complete-receiver bands
``[n0, n1)`` whose contiguous edge span ``[e0, e1) = [row_ptr[n0], row_ptr[n1])``
fits within the target's L2 cache budget derived from ``CudaTargetInfo``.

Because every receiver ``n in [n0, n1)`` has **all** of its incoming edges
strictly inside ``[e0, e1)``:

1. Segmented receiver reductions (``runtime_indexed_max`` and
   ``runtime_indexed_scatter_add`` along ``dst_idx``) followed by pure
   pointwise receiver-axis ``(N, ...)`` operations (e.g. ``exp(-max)``,
   ``denom = eps + sum_exp + exp(-max)``) and receiver-local
   ``runtime_indexed_select(..., dst_idx)`` gathers execute **entirely inside
   a single receiver band** with zero global synchronization barrier.
2. All wide band-local ``(E_band, W)`` intermediates stay hot in L2 cache and
   are capped to ``band_edge_cap`` in ``cuda_prepare`` (never allocated or
   written to full-``E`` HBM).
3. All existing high-throughput kernels (SIMT SGEMM, Tensor Core MMA, cuBLAS,
   NodeLocal, TileCrossGemm, CSR reductions) execute unmodified at full tile
   width (e.g. ``BM=128``) inside every band.
4. Supports two exact runtime execution modes:
   - **Mode 1 (Direct Host-Partitioned Receiver Bands)**: Used on eager/direct
     execution and static-CSR CUDA Graphs. Zero staging copy, zero padding,
     exact ``e_len = e1 - e0``, with automatic safe fallback for unsorted
     ``dst_idx`` or single receivers exceeding ``band_edge_cap``.
   - **Mode 2 (Zero-Sync CUDA-Graph Staged Receiver Bands)**: Used inside
     captured CUDA Graphs when ``d_row_ptr`` is updated dynamically on GPU
     every step. Stages only compact uncapped ``E``-inputs into band-local
     arena slots and decodes ``[d_row_ptr[n0], d_row_ptr[n1])`` directly on GPU
     inside CSR reductions and non-CSR scatters, with exact overflow flagging.
"""

from __future__ import annotations

import heapq
import math
import typing
from dataclasses import dataclass

from ....common.cuda_target import CudaTargetInfo, cuda_hardware_profile
from ....opt.graph_macro_tile import (
    compute_target_band_edge_cap,
    compute_target_l2_bytes,
)
from ..cuda_dag_schedule import (
    FP16_SCRATCH_RESOURCE,
    DagOp,
    _resource_conflict,
    effective_scratch_producer,
    select_chunked_segments,
)

__all__ = [
    "ReceiverBandSegment",
    "coalesce_for_receiver_bands",
    "emit_receiver_band_runtime_helpers",
    "emit_receiver_band_segment_code",
    "partition_receiver_bands_py",
    "select_receiver_band_segments",
]


@dataclass(frozen=True, slots=True)
class ReceiverBandSegment:
    """One L2-resident chunked or receiver-band segment in ``eval_dag_ops``."""

    seg_lo: int
    seg_hi: int
    local_slots: frozenset[int]
    local_bpu: int
    peak_bpu: int
    ext_bpu: int
    band_edge_cap: int
    internal_dst_red_ops: frozenset[int]
    internal_node_ops: frozenset[int]
    ext_in_edge_slots: tuple[int, ...]
    ext_out_edge_slots: tuple[int, ...]
    has_static_accum: bool
    uses_receiver_bands: bool


def partition_receiver_bands_py(
    row_ptr: typing.Sequence[int],
    max_band_edges: int,
) -> tuple[list[tuple[int, int, int, int]], bool]:
    """Greedy complete-receiver CSR band partitioner (pure-Python reference).

    Partitions receiver rows ``[0, N)`` into contiguous bands
    ``(n0, n1, e0, e1)`` with ``e0 = row_ptr[n0]``, ``e1 = row_ptr[n1]``, and
    ``e1 - e0 <= max_band_edges``. Empty rows (``row_ptr[n] == row_ptr[n+1]``)
    are merged seamlessly into adjacent bands. Returns ``([], False)`` if
    ``row_ptr`` is invalid/non-monotonic or if any single receiver has degree
    exceeding ``max_band_edges``.
    """
    if max_band_edges <= 0 or len(row_ptr) < 1:
        return [], False
    n_nodes = len(row_ptr) - 1
    if n_nodes == 0:
        return [], True
    prev = int(row_ptr[0])
    if prev < 0:
        return [], False
    for r in range(1, n_nodes + 1):
        cur = int(row_ptr[r])
        if cur < prev:
            return [], False
        prev = cur

    bands: list[tuple[int, int, int, int]] = []
    n0 = 0
    while n0 < n_nodes:
        e0 = int(row_ptr[n0])
        n1 = n0
        while n1 < n_nodes and int(row_ptr[n1 + 1]) - e0 <= max_band_edges:
            n1 += 1
        if n1 == n0:
            # Single receiver row has degree > max_band_edges: trigger fallback.
            return [], False
        bands.append((n0, n1, e0, int(row_ptr[n1])))
        n0 = n1
    return bands, True


def coalesce_for_receiver_bands(
    ops: typing.Sequence[DagOp],
    op_syms: typing.Sequence[str | None],
    op_kinds: typing.Sequence[str],
    *,
    edge_sym: str,
    node_sym: str,
    is_dst_csr_red: typing.Sequence[bool],
    is_pointwise_node: typing.Sequence[bool],
    reads_dst_only_node: typing.Sequence[typing.AbstractSet[int]],
    reads_non_dst_node: typing.Sequence[typing.AbstractSet[int]],
    barriers: typing.AbstractSet[int] = frozenset(),
    slot_bytes: typing.Mapping[typing.Any, int] | None = None,
    pinned_slots: typing.AbstractSet[typing.Any] = frozenset(),
) -> list[int]:
    """Dependency-preserving list scheduler that coalesces single-hop receiver bands.

    Extends ``coalesce_symbolic_dag_ops`` so receiver-local ``dst_idx``
    reductions (``is_dst_csr_red``) and their dependent pure pointwise
    ``node_sym`` ops (``is_pointwise_node``) that feed downstream
    ``runtime_indexed_select(..., dst_idx)`` ops stay in the **same phase** as
    surrounding ``edge_sym`` ops, hoisting unrelated ``node_sym`` ops cleanly
    before or after the hop while strictly preserving every RAW/WAR/WAW hazard.
    """
    n = len(ops)
    if n <= 2 or not any(s == edge_sym for s in op_syms):
        return list(range(n))

    # Identify which pointwise node_sym ops are true receiver-band bridges:
    # (1) reachable forward from an is_dst_csr_red op through only
    #     is_pointwise_node ops, AND
    # (2) consumed downstream by an edge_sym op exclusively via dst_idx!
    dst_red_written_slots: set[int] = set()
    slot_writer_op: dict[int, int] = {}
    for idx, op in enumerate(ops):
        for w in op.writes:
            if isinstance(w, int):
                slot_writer_op[w] = idx
        if is_dst_csr_red[idx]:
            for w in op.accum_writes or op.writes:
                if isinstance(w, int):
                    dst_red_written_slots.add(w)

    # Forward reachability from dst_csr_red ops through pure pointwise node ops.
    recv_local_node_ops: set[int] = set()
    recv_local_slots: set[int] = set(dst_red_written_slots)
    for idx, op in enumerate(ops):
        if (
            op_syms[idx] == node_sym
            and is_pointwise_node[idx]
            and any(isinstance(r, int) and r in recv_local_slots for r in op.reads)
        ):
            # Ensure no operand comes from a non-dst-csr E->N accum op.
            bad_pred = False
            for r in op.reads:
                if isinstance(r, int):
                    wp = slot_writer_op.get(r)
                    if (
                        wp is not None
                        and op_syms[wp] == edge_sym
                        and op_kinds[wp] == "accum"
                        and not is_dst_csr_red[wp]
                    ):
                        bad_pred = True
                        break
            if not bad_pred:
                recv_local_node_ops.add(idx)
                for w in op.writes:
                    if isinstance(w, int):
                        recv_local_slots.add(w)

    # Backward prune recv_local_node_ops to those actually consumed by an
    # edge_sym op via dst_idx (never pull post-hop node MLPs into a band).
    needed_bridge_slots: set[int] = set()
    for idx, _op in enumerate(ops):
        if op_syms[idx] == edge_sym:
            for sl in reads_dst_only_node[idx]:
                if sl in recv_local_slots and sl not in reads_non_dst_node[idx]:
                    needed_bridge_slots.add(sl)

    bridge_node_ops: set[int] = set()
    changed = True
    while changed:
        changed = False
        for idx in sorted(recv_local_node_ops, reverse=True):
            if idx in bridge_node_ops:
                continue
            if any(
                isinstance(w, int) and w in needed_bridge_slots for w in ops[idx].writes
            ):
                bridge_node_ops.add(idx)
                for r in ops[idx].reads:
                    if isinstance(r, int) and r in recv_local_slots:
                        needed_bridge_slots.add(r)
                changed = True

    # Partition [0, n) at full scheduling barriers.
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

    def _is_band_member(gi: int) -> bool:
        return op_syms[gi] == edge_sym or gi in bridge_node_ops

    perm: list[int] = []
    for lo, hi in intervals:
        m = hi - lo
        if m <= 2 or not any(op_syms[k] == edge_sym for k in range(lo, hi)):
            perm.extend(range(lo, hi))
            continue

        # Exact RAW/WAR/WAW precedence DAG over [lo, hi).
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
            w_keys = op.writes + scr_w
            r_keys = op.reads + scr_r

            if (
                op.reads_scratch
                and op.scratch_producer_op is not None
                and lo <= op.scratch_producer_op < hi
            ):
                _add_edge(op.scratch_producer_op - lo, loc_i)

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

        has_sym_anc = [op_syms[lo + u] == edge_sym for u in range(m)]
        for u in topo_ord:
            if has_sym_anc[u]:
                for v in succs[u]:
                    has_sym_anc[v] = True

        def _is_band_safe_edge(gu: int, gv: int) -> bool:
            """Return True if dataflow gu -> gv stays inside one receiver band."""
            if is_dst_csr_red[gu]:
                if gv in bridge_node_ops:
                    return True
                if op_syms[gv] == edge_sym:
                    # Every shared node slot written by gu and read by gv must
                    # be read exclusively via dst_idx.
                    shared = {
                        w
                        for w in (ops[gu].accum_writes or ops[gu].writes)
                        if isinstance(w, int) and w in ops[gv].reads
                    }
                    if shared and all(
                        sl in reads_dst_only_node[gv]
                        and sl not in reads_non_dst_node[gv]
                        for sl in shared
                    ):
                        return True
            if gu in bridge_node_ops:
                if gv in bridge_node_ops:
                    return True
                if op_syms[gv] == edge_sym:
                    shared = {
                        w
                        for w in ops[gu].writes
                        if isinstance(w, int) and w in ops[gv].reads
                    }
                    if shared and all(
                        sl in reads_dst_only_node[gv]
                        and sl not in reads_non_dst_node[gv]
                        for sl in shared
                    ):
                        return True
            return False

        def _phase_step(u: int, v: int) -> int:
            gu, gv = lo + u, lo + v
            if _is_band_member(gv) and has_sym_anc[u]:
                if _is_band_safe_edge(gu, gv):
                    return 0
                if not _is_band_member(gu):
                    return 1
                if op_kinds[gu] == "accum":
                    acc_u = ops[gu].accum_writes or ops[gu].writes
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

        # Narrowing-consumer ALAP guard (identical to coalesce_symbolic_dag_ops).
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
            for _ in range(4):
                pinned_any = False
                for u in topo_ord:
                    gu = lo + u
                    if op_syms[gu] != edge_sym:
                        continue
                    p0 = asap_phase[u]
                    if need_phase[u] <= p0:
                        continue
                    op_u = ops[gu]
                    acc_w_u = set(op_u.accum_writes)
                    out_b = sum(
                        slot_bytes.get(w, 0) for w in op_u.writes if w not in acc_w_u
                    )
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
                            op_syms[lo + w_i] != edge_sym or need_phase[w_i] > p0
                            for w_i in ws
                        ):
                            continue
                        rs = slot_readers.get(k, ())
                        if all(r_i == u or need_phase[r_i] <= p0 for r_i in rs):
                            unlocked_in_b += bk
                    if unlocked_in_b > out_b:
                        need_phase[u] = p0
                        pinned_any = True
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

        ready_band: list[tuple[int, int]] = []
        ready_other: list[tuple[int, int]] = []
        for loc_i in range(m):
            if indeg[loc_i] == 0:
                gi = lo + loc_i
                item = (need_phase[loc_i], loc_i)
                if _is_band_member(gi):
                    heapq.heappush(ready_band, item)
                else:
                    heapq.heappush(ready_other, item)

        in_cluster = False
        cluster_phase = 0
        non_band_accum_targets: list[typing.Any] = []
        band_node_targets: set[int] = set()
        written_targets: list[typing.Any] = []

        def _cluster_compatible(loc_i: int) -> bool:
            gi = lo + loc_i
            op_k = ops[gi]
            ck = op_kinds[gi]
            nb_acc = tuple(non_band_accum_targets)
            if nb_acc and _resource_conflict(op_k.reads, nb_acc):
                return False
            if nb_acc and _resource_conflict(op_k.writes, nb_acc):
                return False
            if gi in bridge_node_ops:
                return not _resource_conflict(op_k.writes, tuple(written_targets))
            if ck == "accum":
                acc_w = op_k.accum_writes or op_k.writes
                if _resource_conflict(
                    acc_w, tuple(non_band_accum_targets) + tuple(written_targets)
                ):
                    return False
            # Any edge_sym op reading a band_node_target must read it via dst_idx only.
            if band_node_targets:
                for r in op_k.reads:
                    if (
                        isinstance(r, int)
                        and r in band_node_targets
                        and (
                            r not in reads_dst_only_node[gi]
                            or r in reads_non_dst_node[gi]
                        )
                    ):
                        return False
            return True

        def _record_in_cluster(gi: int) -> None:
            if gi in bridge_node_ops:
                for w in ops[gi].writes:
                    if isinstance(w, int):
                        band_node_targets.add(w)
            elif is_dst_csr_red[gi]:
                for w in ops[gi].accum_writes or ops[gi].writes:
                    if isinstance(w, int):
                        band_node_targets.add(w)
            elif op_kinds[gi] == "accum":
                non_band_accum_targets.extend(ops[gi].accum_writes or ops[gi].writes)
            written_targets.extend(ops[gi].writes)

        def _emit(loc_i: int) -> None:
            perm.append(lo + loc_i)
            for v in succs[loc_i]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    gv = lo + v
                    item = (need_phase[v], v)
                    if _is_band_member(gv):
                        heapq.heappush(ready_band, item)
                    else:
                        heapq.heappush(ready_other, item)

        while ready_band or ready_other:
            if in_cluster:
                chosen: int | None = None
                deferred: list[tuple[int, int]] = []
                while ready_band and ready_band[0][0] <= cluster_phase:
                    p_c, cand = heapq.heappop(ready_band)
                    if _cluster_compatible(cand):
                        chosen = cand
                        break
                    deferred.append((p_c, cand))
                for d_item in deferred:
                    heapq.heappush(ready_band, d_item)
                if chosen is not None:
                    _record_in_cluster(lo + chosen)
                    _emit(chosen)
                    continue
                if ready_band and ready_band[0][0] <= cluster_phase:
                    non_band_accum_targets.clear()
                    band_node_targets.clear()
                    written_targets.clear()
                    _, nxt = heapq.heappop(ready_band)
                    _record_in_cluster(lo + nxt)
                    _emit(nxt)
                elif ready_other and (
                    not ready_band or ready_other[0][0] <= ready_band[0][0]
                ):
                    in_cluster = False
                    non_band_accum_targets.clear()
                    band_node_targets.clear()
                    written_targets.clear()
                    _, nxt_o = heapq.heappop(ready_other)
                    _emit(nxt_o)
                else:
                    cluster_phase = ready_band[0][0]
                    non_band_accum_targets.clear()
                    band_node_targets.clear()
                    written_targets.clear()
                    _, nxt = heapq.heappop(ready_band)
                    _record_in_cluster(lo + nxt)
                    _emit(nxt)
            else:
                if ready_other and (
                    not ready_band or ready_other[0][0] <= ready_band[0][0]
                ):
                    _, nxt_o = heapq.heappop(ready_other)
                    _emit(nxt_o)
                else:
                    in_cluster = True
                    cluster_phase = ready_band[0][0]
                    non_band_accum_targets.clear()
                    band_node_targets.clear()
                    written_targets.clear()
                    _, nxt = heapq.heappop(ready_band)
                    _record_in_cluster(lo + nxt)
                    _emit(nxt)

    assert len(perm) == n
    return perm


def _is_receiver_band_profitable(
    *,
    target: CudaTargetInfo | str | None,
    local_bpu: int,
    peak_bpu: int,
    unlocked_bpu: int,
    stage_bpu: int,
    n_stage_in: int,
    n_stage_out: int,
    band_cap: int,
    std_cap: int,
    n_ops: int,
) -> bool:
    """Hardware-calibrated profitability gate for Receiver-Band execution.

    Compares L2-resident HBM traffic saved against Mode 2 staging copy bytes
    plus multi-band kernel launch, multi-stream event sync, and wave-tail
    quantization overhead derived strictly from ``CudaTargetInfo``:

    ``saved_hbm_bytes / bw > staging_copy_bytes / bw + (n_bands - 1) * launch_sync_overhead``

    Rejects segments where staging copies exceed saved bytes or where splitting
    into narrow bands (``band_cap < std_cap``) or staging heavy multi-batch
    external slot traffic is strictly slower than standard zero-staging chunking.
    """
    if unlocked_bpu < 256 or local_bpu <= stage_bpu:
        return False

    l2_bytes = compute_target_l2_bytes(target)
    prof = (
        target.hardware_profile
        if isinstance(target, CudaTargetInfo)
        else (cuda_hardware_profile(target) if target is not None else None)
    )
    bw_gb_s = (
        float(prof.memory_bandwidth_gb_s)
        if (prof is not None and prof.memory_bandwidth_gb_s)
        else 1000.0
    )
    bw_bytes_per_us = max(100.0, bw_gb_s) * 1e3
    sm_count = (
        max(1, int(target.sm_count))
        if (isinstance(target, CudaTargetInfo) and target.sm_count)
        else 80
    )

    # Scale reference edge count relative to the natural chunk size so
    # tiny-band splits (e.g. 24K/32K vs 64K) reflect their real band count
    # while small test-overridden caps (e.g. cap=128) stay proportional.
    ref_cap = max(band_cap, std_cap) if band_cap >= 4096 else band_cap
    e_ref = max(3 * ref_cap, 1)
    n_bands = max(2, math.ceil(e_ref / max(1, int(band_cap * 0.92))))
    n_std = max(1, math.ceil(e_ref / max(1, std_cap if band_cap >= 4096 else band_cap)))
    extra_waves = max(0, n_bands - n_std)

    n_stage_batches = ((n_stage_in + 7) // 8) + ((n_stage_out + 7) // 8)
    per_band_overhead_us = (
        8.0
        + float(n_ops) * (0.8 + 0.3 * (float(sm_count) / 80.0))
        + float(n_stage_batches) * 3.0
    )
    launch_sync_us = (
        float(n_bands - 1) * per_band_overhead_us + float(extra_waves * n_ops) * 1.5
    )

    # When Receiver-Band fragments into tiny bands (<= 32K) narrower than
    # standard chunking or stages >2 batches (>16 external E-slots, e.g.
    # backward segments reading dozens of saved forward tensors), short-lived
    # sequential intermediates already hit in L2 without banding, so DRAM
    # eviction savings are bounded by `min(unlocked_bpu, peak_bpu)` minus the
    # fraction that fits natively inside L2 at `e_ref`.
    heavy_staging_or_tiny_bands = n_stage_batches > 2 or (
        4096 <= band_cap <= 32768 and band_cap < std_cap
    )
    if heavy_staging_or_tiny_bands:
        l2_native_bpu = l2_bytes // max(1, 2 * e_ref) if band_cap >= 4096 else 0
        effective_saved_bpu = max(0, min(unlocked_bpu, peak_bpu) - l2_native_bpu)
    else:
        effective_saved_bpu = local_bpu
    if effective_saved_bpu <= stage_bpu:
        return False

    saved_hbm_us = (2.0 * float(effective_saved_bpu) * float(e_ref)) / bw_bytes_per_us
    staging_copy_us = (2.0 * float(stage_bpu) * float(e_ref)) / bw_bytes_per_us
    # Only enforce absolute microsecond launch overhead at real GPU capacities
    # (cap >= 4096); at tiny unit-test caps (cap < 4096) the byte-ratio gate
    # `effective_saved_bpu > stage_bpu` already governs profitability cleanly.
    if band_cap < 4096:
        return True
    return saved_hbm_us > (staging_copy_us + launch_sync_us)


def select_receiver_band_segments(
    ops: typing.Sequence[DagOp],
    op_syms: typing.Sequence[str | None],
    op_kinds: typing.Sequence[str],
    *,
    edge_sym: str,
    edge_sid: int,
    node_sym: str,
    is_dst_csr_red: typing.Sequence[bool],
    is_pointwise_node: typing.Sequence[bool],
    reads_dst_only_node: typing.Sequence[typing.AbstractSet[int]],
    reads_non_dst_node: typing.Sequence[typing.AbstractSet[int]],
    dyn_slot_specs: typing.Sequence[tuple[int, int, int, int]],
    pinned_full_slots: typing.AbstractSet[int],
    slot_op_first: typing.Mapping[int, int],
    slot_op_last: typing.Mapping[int, int],
    min_seg_bpu: int,
    target: CudaTargetInfo | str | None,
    use_lowp_gemm: bool,
) -> list[ReceiverBandSegment]:
    """Select maximal contiguous receiver-band / L2-chunkable segments for ``edge_sym``.

    Preserves all scratch producer/consumer and accumulator invariants from
    ``select_chunked_segments`` while allowing segments to span receiver-local
    ``dst_idx`` reductions (``runtime_indexed_max`` / ``runtime_indexed_scatter_add``)
    and dependent pure pointwise ``node_sym`` ops whenever all downstream
    ``edge_sym`` consumers inside the segment read those ``node_sym`` slots
    exclusively via ``runtime_indexed_select(..., dst_idx)``.
    """
    n_ops = len(ops)
    producers = [effective_scratch_producer(ops, k) for k in range(n_ops)]
    raw_segs: list[
        tuple[int, int, set[int], int, frozenset[int], frozenset[int], bool]
    ] = []

    idx_op = 0
    while idx_op < n_ops:
        if op_syms[idx_op] != edge_sym or ops[idx_op].reads_scratch:
            idx_op += 1
            continue
        seg_lo = idx_op
        non_band_accum: list[typing.Any] = []
        band_node_slots: set[int] = set()
        band_dst_red_ops: set[int] = set()
        band_node_ops: set[int] = set()
        written_targets: list[typing.Any] = []

        while idx_op < n_ops:
            op_k = ops[idx_op]
            sym_k = op_syms[idx_op]
            ck_k = op_kinds[idx_op]
            nb_acc = tuple(non_band_accum)

            if sym_k == edge_sym:
                if op_k.reads_scratch:
                    prod_k = producers[idx_op]
                    if prod_k is None or prod_k < seg_lo or prod_k >= idx_op:
                        break
                if nb_acc and _resource_conflict(op_k.reads, nb_acc):
                    break
                if nb_acc and _resource_conflict(op_k.writes, nb_acc):
                    break
                # Verify any band-internal node slot read by this edge op is
                # accessed exclusively via dst_idx.
                bad_node_read = False
                if band_node_slots:
                    for r in op_k.reads:
                        if (
                            isinstance(r, int)
                            and r in band_node_slots
                            and (
                                r not in reads_dst_only_node[idx_op]
                                or r in reads_non_dst_node[idx_op]
                            )
                        ):
                            bad_node_read = True
                            break
                if bad_node_read:
                    break

                if ck_k == "accum":
                    acc_w = op_k.accum_writes or op_k.writes
                    if _resource_conflict(acc_w, nb_acc + tuple(written_targets)):
                        break
                    if is_dst_csr_red[idx_op]:
                        band_dst_red_ops.add(idx_op)
                        for w in acc_w:
                            if isinstance(w, int) and dyn_slot_specs[w][0] != edge_sid:
                                band_node_slots.add(w)
                    else:
                        non_band_accum.extend(acc_w)
                written_targets.extend(op_k.writes)
                idx_op += 1
            elif (
                sym_k == node_sym
                and is_pointwise_node[idx_op]
                and band_node_slots
                and not op_k.reads_scratch
                and not op_k.writes_scratch
            ):
                if nb_acc and (
                    _resource_conflict(op_k.reads, nb_acc)
                    or _resource_conflict(op_k.writes, nb_acc)
                ):
                    break
                if _resource_conflict(op_k.writes, tuple(written_targets)):
                    break
                if not any(
                    isinstance(r, int) and r in band_node_slots for r in op_k.reads
                ):
                    break
                band_node_ops.add(idx_op)
                for w in op_k.writes:
                    if isinstance(w, int):
                        band_node_slots.add(w)
                written_targets.extend(op_k.writes)
                idx_op += 1
            else:
                break

        seg_hi = idx_op - 1
        # Trim trailing pointwise node ops (they belong outside the band if no
        # subsequent edge op inside [seg_lo, seg_hi] consumes them).
        while seg_hi >= seg_lo and seg_hi in band_node_ops:
            band_node_ops.discard(seg_hi)
            seg_hi -= 1

        # Fixed-point scratch producer escape trim (identical to select_chunked_segments).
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
            while seg_hi >= seg_lo and seg_hi in band_node_ops:
                band_node_ops.discard(seg_hi)
                seg_hi -= 1

        if seg_hi < idx_op - 1:
            idx_op = max(seg_lo + 1, seg_hi + 1)

        if seg_hi > seg_lo:
            # Re-verify which dst_csr_red ops and node ops actually lie inside
            # the trimmed [seg_lo, seg_hi] and whether any internal node slot
            # is consumed inside [seg_lo, seg_hi].
            eff_red_ops = frozenset(
                i for i in band_dst_red_ops if seg_lo <= i <= seg_hi
            )
            eff_node_ops = frozenset(i for i in band_node_ops if seg_lo <= i <= seg_hi)
            produced_n_slots: set[int] = set()
            uses_rb = False
            for oi in range(seg_lo, seg_hi + 1):
                if oi in eff_red_ops:
                    for w in ops[oi].accum_writes or ops[oi].writes:
                        if isinstance(w, int) and dyn_slot_specs[w][0] != edge_sid:
                            produced_n_slots.add(w)
                elif oi in eff_node_ops:
                    for w in ops[oi].writes:
                        if isinstance(w, int) and dyn_slot_specs[w][0] != edge_sid:
                            produced_n_slots.add(w)
                elif (
                    op_syms[oi] == edge_sym
                    and produced_n_slots
                    and any(
                        isinstance(r, int) and r in produced_n_slots
                        for r in ops[oi].reads
                    )
                ):
                    uses_rb = True
            if not uses_rb:
                eff_node_ops = frozenset()

            local_sl: set[int] = set()
            local_bpu = 0
            for sl_id_c, (sid_c, bpu_c, _, _) in enumerate(dyn_slot_specs):
                if (
                    sid_c == edge_sid
                    and sl_id_c not in pinned_full_slots
                    and sl_id_c in slot_op_first
                    and seg_lo <= slot_op_first[sl_id_c]
                    and slot_op_last[sl_id_c] <= seg_hi
                ):
                    local_sl.add(sl_id_c)
                    local_bpu += bpu_c

            # Profitability gate: only keep Receiver-Band merging when collapsing
            # the internal dst_idx reduction(s) actually unlocks substantial
            # cross-barrier edge bytes beyond what standard zero-overhead
            # select_chunked_segments already captures (avoids paying Mode 2
            # staging/padding overhead on segments with tiny 4 B/e softmax-dot
            # reductions that already chunk cleanly!).
            if uses_rb:
                sub_ops = ops[seg_lo : seg_hi + 1]
                sub_syms = op_syms[seg_lo : seg_hi + 1]
                sub_kinds = op_kinds[seg_lo : seg_hi + 1]
                sub_first = {
                    sl: f - seg_lo
                    for sl, f in slot_op_first.items()
                    if seg_lo <= f <= seg_hi
                    and seg_lo <= slot_op_last.get(sl, -1) <= seg_hi
                }
                sub_last = {sl: slot_op_last[sl] - seg_lo for sl in sub_first}
                std_sub = select_chunked_segments(
                    sub_ops,
                    sub_syms,
                    sub_kinds,
                    target_sym=edge_sym,
                    target_sid=edge_sid,
                    dyn_slot_specs=dyn_slot_specs,
                    pinned_full_slots=pinned_full_slots,
                    slot_op_first=sub_first,
                    slot_op_last=sub_last,
                    min_seg_bpu=min_seg_bpu,
                )
                std_local_bpu = sum(x[3] for x in std_sub)
                unlocked_bpu = local_bpu - std_local_bpu

                # Compute exact peak local BPU and external staging footprint
                # so the CudaTargetInfo profitability gate rejects segments
                # whose staging copies or extra narrow bands outweigh L2 gains.
                ev_chk: list[tuple[int, int]] = []
                for sl_c in local_sl:
                    bpu_i = int(dyn_slot_specs[sl_c][1])
                    ev_chk.append((slot_op_first[sl_c], bpu_i))
                    ev_chk.append((slot_op_last[sl_c] + 1, -bpu_i))
                ev_chk.sort()
                cur_c = peak_c = 0
                for _, db in ev_chk:
                    cur_c += db
                    peak_c = max(peak_c, cur_c)

                ext_in_c: set[int] = set()
                ext_out_c: set[int] = set()
                has_st_c = False
                for oi in range(seg_lo, seg_hi + 1):
                    op_s = ops[oi]
                    if op_kinds[oi] == "accum" and any(
                        not isinstance(w_k, int) for w_k in op_s.writes
                    ):
                        has_st_c = True
                    for sl_r in op_s.reads:
                        if (
                            isinstance(sl_r, int)
                            and sl_r not in local_sl
                            and dyn_slot_specs[sl_r][0] == edge_sid
                            and (
                                sl_r in pinned_full_slots
                                or slot_op_first.get(sl_r, seg_lo) < seg_lo
                            )
                        ):
                            ext_in_c.add(sl_r)
                    for sl_w in op_s.writes:
                        if (
                            isinstance(sl_w, int)
                            and sl_w not in local_sl
                            and dyn_slot_specs[sl_w][0] == edge_sid
                        ):
                            ext_out_c.add(sl_w)
                ext_bpu_c = sum(
                    int(dyn_slot_specs[sl_x][1]) for sl_x in (ext_in_c | ext_out_c)
                )
                stage_bpu_c = sum(
                    int(dyn_slot_specs[sl_x][1]) for sl_x in ext_in_c
                ) + sum(int(dyn_slot_specs[sl_x][1]) for sl_x in ext_out_c)
                band_cap_c = compute_target_band_edge_cap(
                    target,
                    peak_c,
                    ext_bpu_c,
                    use_lowp_gemm=use_lowp_gemm,
                    has_static_accum=has_st_c,
                    total_chunk_ops=max(60, seg_hi - seg_lo + 1),
                    is_receiver_band=True,
                )
                if std_sub:
                    std_peaks: list[int] = []
                    for _s_lo_i, _s_hi_i, s_lsl_i, _ in std_sub:
                        ev_sp: list[tuple[int, int]] = []
                        for sl_sc in s_lsl_i:
                            bpu_sc = int(dyn_slot_specs[sl_sc][1])
                            ev_sp.append((sub_first[sl_sc], bpu_sc))
                            ev_sp.append((sub_last[sl_sc] + 1, -bpu_sc))
                        ev_sp.sort()
                        cs_c = pk_c = 0
                        for _, db_sc in ev_sp:
                            cs_c += db_sc
                            pk_c = max(pk_c, cs_c)
                        std_peaks.append(pk_c)
                    std_cap_c = min(
                        compute_target_band_edge_cap(
                            target,
                            pk_s,
                            ext_bpu_c,
                            use_lowp_gemm=use_lowp_gemm,
                            has_static_accum=has_st_c,
                            total_chunk_ops=max(60, seg_hi - seg_lo + 1),
                            is_receiver_band=False,
                        )
                        for pk_s in std_peaks
                    )
                else:
                    std_cap_c = compute_target_band_edge_cap(
                        target,
                        max(1, peak_c // 2),
                        ext_bpu_c,
                        use_lowp_gemm=use_lowp_gemm,
                        has_static_accum=has_st_c,
                        total_chunk_ops=max(60, seg_hi - seg_lo + 1),
                        is_receiver_band=False,
                    )

                if not _is_receiver_band_profitable(
                    target=target,
                    local_bpu=local_bpu,
                    peak_bpu=peak_c,
                    unlocked_bpu=unlocked_bpu,
                    stage_bpu=stage_bpu_c,
                    n_stage_in=len(ext_in_c),
                    n_stage_out=len(ext_out_c),
                    band_cap=band_cap_c,
                    std_cap=std_cap_c,
                    n_ops=seg_hi - seg_lo + 1,
                ):
                    for s_lo, s_hi, s_lsl, s_lbpu in std_sub:
                        raw_segs.append(
                            (
                                seg_lo + s_lo,
                                seg_lo + s_hi,
                                set(s_lsl),
                                s_lbpu,
                                frozenset(),
                                frozenset(),
                                False,
                            )
                        )
                    continue

            if local_bpu >= min_seg_bpu or (uses_rb and local_bpu > 0):
                raw_segs.append(
                    (
                        seg_lo,
                        seg_hi,
                        local_sl,
                        local_bpu,
                        eff_red_ops,
                        eff_node_ops,
                        uses_rb,
                    )
                )

    total_chunk_ops = sum(s[1] - s[0] + 1 for s in raw_segs)
    result: list[ReceiverBandSegment] = []
    for seg_lo, seg_hi, local_sl, local_bpu, eff_red, eff_node, uses_rb in raw_segs:
        # Exact peak simultaneously live local edge bytes/unit inside the segment.
        ev_bpu: list[tuple[int, int]] = []
        for sl_c in local_sl:
            bpu_i = int(dyn_slot_specs[sl_c][1])
            ev_bpu.append((slot_op_first[sl_c], bpu_i))
            ev_bpu.append((slot_op_last[sl_c] + 1, -bpu_i))
        ev_bpu.sort()
        cur_bpu = peak_bpu = 0
        for _, db in ev_bpu:
            cur_bpu += db
            peak_bpu = max(peak_bpu, cur_bpu)

        ext_in_e: set[int] = set()
        ext_out_e: set[int] = set()
        has_st_acc = False
        for oi in range(seg_lo, seg_hi + 1):
            op_s = ops[oi]
            if op_kinds[oi] == "accum" and any(
                not isinstance(w_k, int) for w_k in op_s.writes
            ):
                has_st_acc = True
            for sl_r in op_s.reads:
                if (
                    isinstance(sl_r, int)
                    and sl_r not in local_sl
                    and dyn_slot_specs[sl_r][0] == edge_sid
                    # Only stage-in external edge tensors that already exist
                    # BEFORE this segment begins (or are pinned public inputs).
                    # Slots first produced inside [seg_lo, seg_hi] and then read
                    # both inside and after the segment are written directly into
                    # their band staging slot and only need stage-out!
                    and (
                        sl_r in pinned_full_slots
                        or slot_op_first.get(sl_r, seg_lo) < seg_lo
                    )
                ):
                    ext_in_e.add(sl_r)
            for sl_w in op_s.writes:
                if (
                    isinstance(sl_w, int)
                    and sl_w not in local_sl
                    and dyn_slot_specs[sl_w][0] == edge_sid
                ):
                    ext_out_e.add(sl_w)
        ext_all_e = ext_in_e | ext_out_e
        ext_bpu = sum(int(dyn_slot_specs[sl_x][1]) for sl_x in ext_all_e)
        band_cap = compute_target_band_edge_cap(
            target,
            peak_bpu,
            ext_bpu,
            use_lowp_gemm=use_lowp_gemm,
            has_static_accum=has_st_acc,
            total_chunk_ops=total_chunk_ops,
            is_receiver_band=uses_rb,
        )
        result.append(
            ReceiverBandSegment(
                seg_lo=seg_lo,
                seg_hi=seg_hi,
                local_slots=frozenset(local_sl),
                local_bpu=local_bpu,
                peak_bpu=peak_bpu,
                ext_bpu=ext_bpu,
                band_edge_cap=band_cap,
                internal_dst_red_ops=eff_red,
                internal_node_ops=eff_node,
                ext_in_edge_slots=tuple(sorted(ext_in_e)),
                ext_out_edge_slots=tuple(sorted(ext_out_e)),
                has_static_accum=has_st_acc,
                uses_receiver_bands=uses_rb,
            )
        )
    return result


def emit_receiver_band_runtime_helpers(
    *,
    prefix: str,
    edge_sid: int,
    node_sid: int,
    dyn_slot_specs: typing.Sequence[tuple[int, int, int, int]],
    chunk_slot_caps: typing.Mapping[int, int],
) -> str:
    """Emit standalone CUDA/C++ helpers for Receiver-Band partitioning and staging."""
    shift_bpus = [
        int(bpu_s) if (int(sid_s) == edge_sid and sl_i not in chunk_slot_caps) else 0
        for sl_i, (sid_s, bpu_s, _, _) in enumerate(dyn_slot_specs)
    ]
    n_slots_c = max(1, len(shift_bpus))
    shift_init = ", ".join(f"{b}u" for b in (shift_bpus or [0]))
    return f"""
struct {prefix}ReceiverBand {{
  int32_t n0;
  int32_t n1;
  int32_t e0;
  int32_t e1;
}};

__device__ __constant__ uint32_t {prefix}kBandShiftBpu[{n_slots_c}] = {{{shift_init}}};

__global__ void __launch_bounds__(256) {prefix}fill_band_dyn_offsets(
    const size_t* __restrict__ base_offs,
    size_t* __restrict__ out_offs,
    int32_t num_slots,
    size_t e0) {{
  const int sl = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (sl < num_slots) {{
    out_offs[sl] = base_offs[sl] + e0 * static_cast<size_t>({prefix}kBandShiftBpu[sl]);
  }}
}}

static bool {prefix}group_aligned_bands(
    const int32_t* h_band_n0,
    const int32_t* h_band_e0,
    int32_t num_aligned,
    int64_t seg_cap,
    std::vector<{prefix}ReceiverBand>& out_bands) {{
  out_bands.clear();
  if (!h_band_n0 || !h_band_e0 || num_aligned <= 0 || seg_cap <= 0) return false;
  int32_t b0 = 0;
  while (b0 < num_aligned) {{
    const int32_t e0 = h_band_e0[b0];
    int32_t b1 = b0;
    while (b1 < num_aligned && static_cast<int64_t>(h_band_e0[b1 + 1] - e0) <= seg_cap) {{
      ++b1;
    }}
    if (b1 == b0) {{
      out_bands.clear();
      return false;
    }}
    out_bands.push_back({{h_band_n0[b0], h_band_n0[b1], e0, h_band_e0[b1]}});
    b0 = b1;
  }}
  return true;
}}

static bool {prefix}partition_receiver_bands(
    const int32_t* row_ptr,
    int32_t n_nodes,
    int64_t max_band_edges,
    std::vector<{prefix}ReceiverBand>& out_bands) {{
  out_bands.clear();
  if (!row_ptr || n_nodes < 0 || max_band_edges <= 0) return false;
  if (n_nodes == 0) return true;
  int32_t prev = row_ptr[0];
  if (prev < 0) return false;
  for (int32_t r = 1; r <= n_nodes; ++r) {{
    const int32_t cur = row_ptr[r];
    if (cur < prev) return false;
    prev = cur;
  }}
  int32_t n0 = 0;
  while (n0 < n_nodes) {{
    const int32_t e0 = row_ptr[n0];
    int32_t n1 = n0;
    while (n1 < n_nodes && static_cast<int64_t>(row_ptr[n1 + 1] - e0) <= max_band_edges) {{
      ++n1;
    }}
    if (n1 == n0) {{
      out_bands.clear();
      return false;
    }}
    out_bands.push_back({{n0, n1, e0, row_ptr[n1]}});
    n0 = n1;
  }}
  return true;
}}

struct {prefix}BandStageDesc {{
  size_t full_off;
  size_t stage_off;
  size_t bpu;
}};

struct {prefix}BandStageBatch8 {{
  int count;
  {prefix}BandStageDesc slots[8];
}};

__global__ void __launch_bounds__(256) {prefix}band_stage_batch_in(
    uint8_t* __restrict__ dyn_arena,
    {prefix}BandStageBatch8 batch,
    int64_t band_cap,
    const int32_t* __restrict__ d_row_ptr,
    int32_t n0,
    int32_t n1,
    int32_t* __restrict__ d_overflow) {{
  const int slot_k = static_cast<int>(blockIdx.y);
  if (slot_k >= batch.count) return;
  const int32_t e0 = __ldg(d_row_ptr + n0);
  const int32_t e1 = __ldg(d_row_ptr + n1);
  int64_t e_len = static_cast<int64_t>(e1 - e0);
  if (e_len < 0LL) e_len = 0LL;
  if (e_len > band_cap) {{
    if (d_overflow != nullptr && slot_k == 0 && blockIdx.x == 0 && threadIdx.x == 0) *d_overflow = 1;
    e_len = band_cap;
  }}
  const size_t bpu = batch.slots[slot_k].bpu;
  const size_t active_bytes = static_cast<size_t>(e_len) * bpu;
  const size_t total_bytes = static_cast<size_t>(band_cap) * bpu;
  const uint8_t* __restrict__ s_ptr = dyn_arena + batch.slots[slot_k].full_off + static_cast<size_t>(e0) * bpu;
  uint8_t* __restrict__ d_ptr = dyn_arena + batch.slots[slot_k].stage_off;
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256ULL;
  if (((bpu & 15ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(s_ptr) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(d_ptr) & 15ULL) == 0ULL)) {{
    const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(s_ptr);
    uint4* __restrict__ d16 = reinterpret_cast<uint4*>(d_ptr);
    const size_t act16 = active_bytes >> 4;
    const size_t tot16 = total_bytes >> 4;
    const uint4 z16 = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = tid; i < tot16; i += stride) {{
      d16[i] = (i < act16) ? s16[i] : z16;
    }}
  }} else if (((bpu & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(s_ptr) & 3ULL) == 0ULL) &&
             ((reinterpret_cast<uintptr_t>(d_ptr) & 3ULL) == 0ULL)) {{
    const uint32_t* __restrict__ s4 = reinterpret_cast<const uint32_t*>(s_ptr);
    uint32_t* __restrict__ d4 = reinterpret_cast<uint32_t*>(d_ptr);
    const size_t act4 = active_bytes >> 2;
    const size_t tot4 = total_bytes >> 2;
    for (size_t i = tid; i < tot4; i += stride) {{
      d4[i] = (i < act4) ? s4[i] : 0u;
    }}
  }} else {{
    for (size_t i = tid; i < total_bytes; i += stride) {{
      d_ptr[i] = (i < active_bytes) ? s_ptr[i] : static_cast<uint8_t>(0);
    }}
  }}
}}

__global__ void __launch_bounds__(256) {prefix}band_stage_batch_out(
    uint8_t* __restrict__ dyn_arena,
    {prefix}BandStageBatch8 batch,
    int64_t band_cap,
    const int32_t* __restrict__ d_row_ptr,
    int32_t n0,
    int32_t n1) {{
  const int slot_k = static_cast<int>(blockIdx.y);
  if (slot_k >= batch.count) return;
  const int32_t e0 = __ldg(d_row_ptr + n0);
  const int32_t e1 = __ldg(d_row_ptr + n1);
  int64_t e_len = static_cast<int64_t>(e1 - e0);
  if (e_len <= 0LL) return;
  if (e_len > band_cap) e_len = band_cap;
  const size_t bpu = batch.slots[slot_k].bpu;
  const size_t active_bytes = static_cast<size_t>(e_len) * bpu;
  const uint8_t* __restrict__ s_ptr = dyn_arena + batch.slots[slot_k].stage_off;
  uint8_t* __restrict__ d_ptr = dyn_arena + batch.slots[slot_k].full_off + static_cast<size_t>(e0) * bpu;
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256ULL + static_cast<size_t>(threadIdx.x);
  const size_t stride = static_cast<size_t>(gridDim.x) * 256ULL;
  if (((bpu & 15ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(s_ptr) & 15ULL) == 0ULL) &&
      ((reinterpret_cast<uintptr_t>(d_ptr) & 15ULL) == 0ULL)) {{
    const uint4* __restrict__ s16 = reinterpret_cast<const uint4*>(s_ptr);
    uint4* __restrict__ d16 = reinterpret_cast<uint4*>(d_ptr);
    const size_t act16 = active_bytes >> 4;
    for (size_t i = tid; i < act16; i += stride) {{
      d16[i] = s16[i];
    }}
  }} else if (((bpu & 3ULL) == 0ULL) && ((reinterpret_cast<uintptr_t>(s_ptr) & 3ULL) == 0ULL) &&
             ((reinterpret_cast<uintptr_t>(d_ptr) & 3ULL) == 0ULL)) {{
    const uint32_t* __restrict__ s4 = reinterpret_cast<const uint32_t*>(s_ptr);
    uint32_t* __restrict__ d4 = reinterpret_cast<uint32_t*>(d_ptr);
    const size_t act4 = active_bytes >> 2;
    for (size_t i = tid; i < act4; i += stride) {{
      d4[i] = s4[i];
    }}
  }} else {{
    for (size_t i = tid; i < active_bytes; i += stride) {{
      d_ptr[i] = s_ptr[i];
    }}
  }}
}}
"""


def _wrap_pointwise_node_op_for_band(
    stmt: str,
    *,
    op: DagOp,
    node_sid: int,
    dyn_slot_specs: typing.Sequence[tuple[int, int, int, int]],
    indent: str,
) -> str:
    """Wrap a pure pointwise ``node_sym`` op so it runs strictly on ``[_n0, _n1)``."""
    touched_n_slots = sorted(
        {
            sl
            for sl in (*op.reads, *op.writes)
            if isinstance(sl, int) and dyn_slot_specs[sl][0] == node_sid
        }
    )
    shift_lines = [
        f"{indent}      const size_t _sv_n_{sl} = ctx->dyn_offsets[{sl}]; "
        f"ctx->dyn_offsets[{sl}] = _saved_offs[{sl}] + static_cast<size_t>(_n0) * {int(dyn_slot_specs[sl][1])}ULL;"
        for sl in touched_n_slots
    ]
    restore_lines = [
        f"{indent}      ctx->dyn_offsets[{sl}] = _sv_n_{sl};" for sl in touched_n_slots
    ]
    return "\n".join(
        [
            f"{indent}    if (_n1 > _n0) {{",
            f"{indent}      const int64_t _saved_N_op = ctx->sym_extents[{node_sid}];",
            f"{indent}      ctx->sym_extents[{node_sid}] = static_cast<int64_t>(_n1 - _n0);",
            *shift_lines,
            f"{indent}      {stmt}",
            *restore_lines,
            f"{indent}      ctx->sym_extents[{node_sid}] = _saved_N_op;",
            f"{indent}    }}",
        ]
    )


def emit_receiver_band_segment_code(
    *,
    seg_idx: int,
    seg: ReceiverBandSegment,
    prefix: str,
    edge_sid: int,
    node_sid: int,
    num_dyn_slots: int,
    dyn_slot_specs: typing.Sequence[tuple[int, int, int, int]],
    eval_dag_ops: typing.Sequence[DagOp],
    eval_stmts: typing.Sequence[str],
    eval_chunk_info: typing.Sequence[typing.Any],
    fast_lines: typing.Sequence[str],
    mode1_band_lines: typing.Sequence[str],
    mode2_staged_lines: typing.Sequence[str],
    stage_slot_offsets: typing.Mapping[int | str, int],
    has_eval_rptr_cache: bool = False,
) -> str:
    """Emit complete C++ code for one Receiver-Band L2-Resident segment.

    Generates:
    1. Fast unbanded path when ``E <= band_edge_cap``,
    2. **Mode 1** exact host-partitioned receiver-band loop when executing
       eagerly or with static host ``row_ptr`` (with safe on-demand full-``E``
       fallback for unsorted ``dst_idx`` or single receivers with degree
       exceeding ``band_edge_cap``),
    3. **Mode 2** zero-sync CUDA-Graph staged receiver-band loop when capturing
       a CUDA Graph over dynamic GPU ``d_row_ptr``.
    """
    seg_idxs = list(range(seg.seg_lo, seg.seg_hi + 1))
    cap = int(seg.band_edge_cap)
    pre_zeros_m1 = [
        f"      {eval_chunk_info[gi].pre_zero_stmt}"
        for gi in seg_idxs
        if eval_chunk_info[gi].pre_zero_stmt
        and not getattr(eval_chunk_info[gi], "mode1_skips_pre_zero", False)
    ]
    pre_zero_block_m1 = ("\n".join(pre_zeros_m1) + "\n") if pre_zeros_m1 else ""
    pre_zeros_m2 = [
        f"      {eval_chunk_info[gi].pre_zero_stmt}"
        for gi in seg_idxs
        if eval_chunk_info[gi].pre_zero_stmt
    ]
    pre_zero_block_m2 = ("\n".join(pre_zeros_m2) + "\n") if pre_zeros_m2 else ""

    # Band-local capped slots for this segment (used for Mode 1 fallback remap
    # and Mode 1 offset table construction).
    local_sl_set = set(seg.local_slots)
    local_sl_sorted = sorted(local_sl_set)

    # Mode 1 fallback: if unsorted dst_idx or deg(n) > cap, allocate a one-shot
    # full-E fallback buffer ONLY for local_sl_sorted (0 bytes on sorted graphs)
    # and run the unbanded fast_lines safely!
    fallback_alloc_lines: list[str] = []
    if local_sl_sorted:
        fallback_alloc_lines.append("      size_t _fb_total = 0ULL;")
        fallback_alloc_lines.append(f"      size_t _fb_rel[{len(local_sl_sorted)}];")
        for k_fb, sl_fb in enumerate(local_sl_sorted):
            bpu_fb = int(dyn_slot_specs[sl_fb][1])
            fallback_alloc_lines.append(
                f"      _fb_rel[{k_fb}] = _fb_total; "
                f"_fb_total += (static_cast<size_t>(_orig_S) * {bpu_fb}ULL + 255ULL) & ~255ULL;"
            )
        fallback_alloc_lines.extend(
            [
                "      uint8_t* _fb_mem = nullptr;",
                "      if (_fb_total > 0ULL && cudaMalloc(&_fb_mem, _fb_total) == cudaSuccess) {",
                "        uint8_t* const _saved_arena_fb = ctx->dynamic_arena;",
                "        // Allocate unified temporary full-extent arena containing existing dynamic_arena + expanded local slots.",
                "        uint8_t* _fb_full = nullptr;",
                "        const size_t _base_sz = (ctx->dynamic_workspace_bytes + 255ULL) & ~255ULL;",
                "        if (cudaMalloc(&_fb_full, _base_sz + _fb_total) == cudaSuccess) {",
                "          if (_base_sz > 0ULL) cudaMemcpyAsync(_fb_full, _saved_arena_fb, _base_sz, cudaMemcpyDeviceToDevice, stream);",
                "          ctx->dynamic_arena = _fb_full;",
            ]
        )
        for k_fb, sl_fb in enumerate(local_sl_sorted):
            fallback_alloc_lines.append(
                f"          ctx->dyn_offsets[{sl_fb}] = _base_sz + _fb_rel[{k_fb}];"
            )
        fallback_alloc_lines.extend(
            [
                "          cudaMemcpyAsync(ctx->d_dyn_offsets, ctx->dyn_offsets, sizeof(_saved_offs), cudaMemcpyHostToDevice, stream);",
                *[f"        {ln}" for ln in fast_lines],
                "          if (_base_sz > 0ULL) cudaMemcpyAsync(_saved_arena_fb, _fb_full, _base_sz, cudaMemcpyDeviceToDevice, stream);",
                "          cudaStreamSynchronize(stream);",
                "          ctx->dynamic_arena = _saved_arena_fb;",
                "          std::memcpy(ctx->dyn_offsets, _saved_offs, sizeof(_saved_offs));",
                "          cudaMemcpyAsync(ctx->d_dyn_offsets, _saved_offs, sizeof(_saved_offs), cudaMemcpyHostToDevice, stream);",
                "          cudaFree(_fb_full);",
                "        }",
                "        cudaFree(_fb_mem);",
                "      }",
            ]
        )
    else:
        fallback_alloc_lines.extend([f"      {ln}" for ln in fast_lines])

    # Mode 2 batched vectorized staging prologue / epilogue lines (up to 8 slots
    # per single 2D kernel launch, using tight per-band _b_cap <= cap).
    stage_in_lines: list[str] = []
    for grp_i in range(0, len(seg.ext_in_edge_slots), 8):
        grp = seg.ext_in_edge_slots[grp_i : grp_i + 8]
        max_bpu_g = max(int(dyn_slot_specs[sl][1]) for sl in grp)
        inits = ", ".join(
            f"{{{f'_saved_offs[{sl}]'}, ctx->band_staging_offset + {int(stage_slot_offsets[sl])}ULL, {int(dyn_slot_specs[sl][1])}ULL}}"
            for sl in grp
        )
        stage_in_lines.append(
            f"        {{\n"
            f"          const {prefix}BandStageBatch8 _b_in = {{{len(grp)}, {{{inits}}}}};\n"
            f"          const int _st_blks = std::min<int>(static_cast<int>((static_cast<size_t>(_b_cap) * {max_bpu_g}ULL + 4095ULL) / 4096ULL), std::max(32, ctx->sm_count * 2));\n"
            f"          {prefix}band_stage_batch_in<<<dim3(std::max(1, _st_blks), {len(grp)}), 256, 0, stream>>>(\n"
            f"              ctx->dynamic_arena, _b_in, _b_cap, _d_rptr_rb, _n0, _n1, ctx->csr.d_band_overflow);\n"
            f"        }}"
        )
    stage_out_lines: list[str] = []
    for grp_i in range(0, len(seg.ext_out_edge_slots), 8):
        grp = seg.ext_out_edge_slots[grp_i : grp_i + 8]
        max_bpu_g = max(int(dyn_slot_specs[sl][1]) for sl in grp)
        inits = ", ".join(
            f"{{{f'_saved_offs[{sl}]'}, ctx->band_staging_offset + {int(stage_slot_offsets[sl])}ULL, {int(dyn_slot_specs[sl][1])}ULL}}"
            for sl in grp
        )
        stage_out_lines.append(
            f"        {{\n"
            f"          const {prefix}BandStageBatch8 _b_out = {{{len(grp)}, {{{inits}}}}};\n"
            f"          const int _st_blks = std::min<int>(static_cast<int>((static_cast<size_t>(_b_cap) * {max_bpu_g}ULL + 4095ULL) / 4096ULL), std::max(32, ctx->sm_count * 2));\n"
            f"          {prefix}band_stage_batch_out<<<dim3(std::max(1, _st_blks), {len(grp)}), 256, 0, stream>>>(\n"
            f"              ctx->dynamic_arena, _b_out, _b_cap, _d_rptr_rb, _n0, _n1);\n"
            f"        }}"
        )

    stage_offset_setup = [
        f"      ctx->dyn_offsets[{sl_st}] = ctx->band_staging_offset + {int(stage_slot_offsets[sl_st])}ULL;"
        for sl_st in sorted(set(seg.ext_in_edge_slots) | set(seg.ext_out_edge_slots))
    ]
    staged_d_offs_rel = int(stage_slot_offsets["__d_offs__"])

    # Mode 1 per-band offset update expression: shift uncapped E-slots by +_s0 * bpu.
    m1_slot_loop = (
        f"        for (int _sl = 0; _sl < {prefix}kNumDynSlots; ++_sl) {{\n"
        f"          const auto& _sp = {prefix}kDynSpecs[_sl];\n"
        f"          const size_t _shift = (_sp.sym_id == {edge_sid} && _sp.max_extent_cap == 0) ? (static_cast<size_t>(_s0) * _sp.bytes_per_unit) : 0ULL;\n"
        f"          ctx->dyn_offsets[_sl] = _saved_offs[_sl] + _shift;\n"
        f"        }}"
    )
    m1_needs_dev_offs = any("d_dyn_offsets" in ln for ln in mode1_band_lines)
    m1_upload_block = (
        f"""        // Pre-upload per-band offset table for kernels using d_dyn_offsets.
        const size_t _tbl_elems = _nb * static_cast<size_t>({prefix}kNumDynSlots);
        ctx->host_band_offsets.resize(_tbl_elems);
        for (size_t _bi = 0; _bi < _nb; ++_bi) {{
          const size_t _e0_b = static_cast<size_t>(_bands[_bi].e0);
          for (int _sl = 0; _sl < {prefix}kNumDynSlots; ++_sl) {{
            const auto& _sp = {prefix}kDynSpecs[_sl];
            const size_t _sh = (_sp.sym_id == {edge_sid} && _sp.max_extent_cap == 0) ? (_e0_b * _sp.bytes_per_unit) : 0ULL;
            ctx->host_band_offsets[_bi * static_cast<size_t>({prefix}kNumDynSlots) + static_cast<size_t>(_sl)] = _saved_offs[_sl] + _sh;
          }}
        }}
        const size_t _tbl_bytes = _tbl_elems * sizeof(size_t);
        if (_tbl_bytes > ctx->band_offsets_capacity) {{
          if (ctx->band_offsets_dev) cudaFree(ctx->band_offsets_dev);
          ctx->band_offsets_dev = nullptr;
          ctx->band_offsets_capacity = 0;
          if (cudaMalloc(&ctx->band_offsets_dev, _tbl_bytes) == cudaSuccess) {{
            ctx->band_offsets_capacity = _tbl_bytes;
          }}
        }}
        if (ctx->band_offsets_dev && _tbl_bytes > 0) {{
          cudaMemcpyAsync(ctx->band_offsets_dev, ctx->host_band_offsets.data(), _tbl_bytes, cudaMemcpyHostToDevice, stream);
        }}\n"""
        if m1_needs_dev_offs
        else ""
    )
    m1_set_dev_offs_line = (
        f"""          ctx->d_dyn_offsets = (ctx->band_offsets_dev != nullptr)
              ? (ctx->band_offsets_dev + _b * static_cast<size_t>({prefix}kNumDynSlots))
              : _orig_d_offs;\n"""
        if m1_needs_dev_offs
        else ""
    )

    m1_auto_csr_fetch = (
        """          if (_eval_auto_rptr_state == -1) {
            int32_t _h_valid = 1;
            if (!_has_ext_csr_rb) {
              if (cudaMemcpyAsync(&_h_valid, reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset), sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                _h_valid = 0;
              }
            }
            if (_h_valid != 0) {
              _eval_auto_rptr_cache.resize(static_cast<size_t>(_orig_N_rb) + 1ULL);
              if (cudaMemcpyAsync(_eval_auto_rptr_cache.data(), _d_rptr_rb, (static_cast<size_t>(_orig_N_rb) + 1ULL) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                  cudaStreamSynchronize(stream) != cudaSuccess) {
                _eval_auto_rptr_state = 0;
              } else if (_h_valid == 0) {
                _eval_auto_rptr_state = 0;
              } else {
                _eval_auto_rptr_state = 1;
              }
            } else {
              _eval_auto_rptr_state = 0;
            }
          }
          if (_eval_auto_rptr_state == 1 && static_cast<int32_t>(_eval_auto_rptr_cache.size()) == _orig_N_rb + 1) {
            _h_rptr_ptr = _eval_auto_rptr_cache.data();
          } else {
            _rb_ok = false;
          }"""
        if has_eval_rptr_cache
        else """          int32_t _h_valid = 1;
          if (!_has_ext_csr_rb) {
            if (cudaMemcpyAsync(&_h_valid, reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset), sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
              _rb_ok = false;
            }
          }
          if (_rb_ok) {
            _h_rptr_local.resize(static_cast<size_t>(_orig_N_rb) + 1ULL);
            if (cudaMemcpyAsync(_h_rptr_local.data(), _d_rptr_rb, (static_cast<size_t>(_orig_N_rb) + 1ULL) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
              _rb_ok = false;
            } else if (_h_valid == 0) {
              _rb_ok = false;
            } else {
              _h_rptr_ptr = _h_rptr_local.data();
            }
          }"""
    )

    return f"""  // Receiver-Band L2-Resident Macro-Tile Segment {seg_idx} (ops {seg.seg_lo}..{seg.seg_hi}, cap={cap}, peak_bpu={seg.peak_bpu})
  if (ctx->sym_extents[{edge_sid}] <= {cap}LL) {{
{chr(10).join(fast_lines)}
  }} else {{
    const int64_t _orig_S = ctx->sym_extents[{edge_sid}];
    const int32_t _orig_N_rb = static_cast<int32_t>(ctx->sym_extents[{node_sid}]);
    size_t* const _orig_d_offs = ctx->d_dyn_offsets;
    size_t _saved_offs[{max(1, num_dyn_slots)}];
    std::memcpy(_saved_offs, ctx->dyn_offsets, sizeof(_saved_offs));
    cudaStreamCaptureStatus _cap_st = cudaStreamCaptureStatusNone;
    const bool _is_capturing = (cudaStreamIsCapturing(stream, &_cap_st) == cudaSuccess && _cap_st != cudaStreamCaptureStatusNone);
    const bool _has_ext_csr_rb = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == _orig_N_rb);
    const int32_t* _d_rptr_rb = _has_ext_csr_rb
        ? ctx->csr.d_row_ptr
        : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
    const bool _has_aligned_bands = (
        _has_ext_csr_rb &&
        ctx->csr.num_aligned_bands > 0 &&
        ctx->csr.h_band_n0 != nullptr &&
        ctx->csr.h_band_e0 != nullptr &&
        ctx->csr.aligned_band_cap > 0 &&
        static_cast<int64_t>(ctx->csr.aligned_band_cap) <= {cap}LL);
    const bool _has_static_capture_bands = (
        _is_capturing &&
        _has_ext_csr_rb &&
        ctx->csr.h_row_ptr != nullptr &&
        ctx->csr.row_ptr_is_dynamic == 0 &&
        _orig_N_rb > 0);
    if (_has_aligned_bands || _has_static_capture_bands) {{
      // Zero-Copy Complete-Receiver Bands (capture-safe for BOTH band-aligned
      // dynamic Verlet CSR and static-CSR CUDA Graphs): fixed host-known
      // (n0, n1, e0, e1) slices with zero staging copies and zero padding!
      std::vector<{prefix}ReceiverBand> _abands;
      const bool _ab_ok = _has_aligned_bands
          ? {prefix}group_aligned_bands(ctx->csr.h_band_n0, ctx->csr.h_band_e0, ctx->csr.num_aligned_bands, {cap}LL, _abands)
          : {prefix}partition_receiver_bands(ctx->csr.h_row_ptr, _orig_N_rb, {cap}LL, _abands);
      if (_ab_ok && !_abands.empty()) {{
{pre_zero_block_m1}        size_t* const _band_d_offs = reinterpret_cast<size_t*>(ctx->dynamic_arena + ctx->band_staging_offset + {staged_d_offs_rel}ULL);
        const int _off_blks = ({prefix}kNumDynSlots + 255) / 256;
        for (size_t _b = 0; _b < _abands.size(); ++_b) {{
          const int32_t _n0 = _abands[_b].n0;
          const int32_t _n1 = _abands[_b].n1;
          const int64_t _s0 = static_cast<int64_t>(_abands[_b].e0);
          const int64_t _s_len = static_cast<int64_t>(_abands[_b].e1 - _abands[_b].e0);
          if (_s_len <= 0LL && _n1 <= _n0) continue;
          ctx->sym_extents[{edge_sid}] = _s_len;
{m1_slot_loop}
          {prefix}fill_band_dyn_offsets<<<_off_blks, 256, 0, stream>>>(_orig_d_offs, _band_d_offs, {prefix}kNumDynSlots, static_cast<size_t>(_s0));
          ctx->d_dyn_offsets = _band_d_offs;
{chr(10).join(mode1_band_lines)}
        }}
      }}
    }} else if (!_is_capturing) {{
      // Mode 1: Exact host-partitioned complete-receiver bands (zero staging, zero padding).
      bool _rb_ok = (_orig_N_rb > 0);
      std::vector<int32_t> _h_rptr_local;
      const int32_t* _h_rptr_ptr = nullptr;
      if (_rb_ok) {{
        if (_has_ext_csr_rb && ctx->csr.h_row_ptr != nullptr && ctx->csr.row_ptr_is_dynamic == 0) {{
          _h_rptr_ptr = ctx->csr.h_row_ptr;
        }} else {{
{m1_auto_csr_fetch}
        }}
      }}
      std::vector<{prefix}ReceiverBand> _bands;
      if (_rb_ok) {{
        _rb_ok = {prefix}partition_receiver_bands(_h_rptr_ptr, _orig_N_rb, {cap}LL, _bands);
      }}
      if (_rb_ok && !_bands.empty()) {{
        const size_t _nb = _bands.size();
{m1_upload_block}{pre_zero_block_m1}        for (size_t _b = 0; _b < _nb; ++_b) {{
          const int32_t _n0 = _bands[_b].n0;
          const int32_t _n1 = _bands[_b].n1;
          const int64_t _s0 = static_cast<int64_t>(_bands[_b].e0);
          const int64_t _s_len = static_cast<int64_t>(_bands[_b].e1 - _bands[_b].e0);
          if (_s_len <= 0LL && _n1 <= _n0) continue;
          ctx->sym_extents[{edge_sid}] = _s_len;
{m1_slot_loop}
{m1_set_dev_offs_line}{chr(10).join(mode1_band_lines)}
        }}
      }} else {{
        // Safe fallback for unsorted dst_idx or single receiver with degree > band_edge_cap.
{chr(10).join(fallback_alloc_lines)}
      }}
    }} else {{
      // Mode 2: Zero-sync CUDA-Graph staged receiver bands (zero cudaMalloc / zero host-to-device memcpy during capture).
      std::vector<{prefix}ReceiverBand> _bands;
      const int64_t _m2_target = std::max<int64_t>(1LL, ({cap}LL * 96LL) / 100LL);
      bool _m2_ok = false;
      if (ctx->csr.h_row_ptr != nullptr && _orig_N_rb > 0) {{
        _m2_ok = {prefix}partition_receiver_bands(ctx->csr.h_row_ptr, _orig_N_rb, _m2_target, _bands);
      }}
      if (!_m2_ok && _orig_N_rb > 0) {{
        const int32_t _n_band = std::max<int32_t>(1, static_cast<int32_t>((_m2_target * static_cast<int64_t>(_orig_N_rb)) / std::max<int64_t>(1LL, _orig_S)));
        _bands.clear();
        for (int32_t _n0_u = 0; _n0_u < _orig_N_rb; _n0_u += _n_band) {{
          const int32_t _n1_u = (_n0_u + _n_band < _orig_N_rb) ? (_n0_u + _n_band) : _orig_N_rb;
          _bands.push_back({{_n0_u, _n1_u, 0, 0}});
        }}
      }}
{pre_zero_block_m2}{chr(10).join(stage_offset_setup)}
      ctx->d_dyn_offsets = reinterpret_cast<size_t*>(ctx->dynamic_arena + ctx->band_staging_offset + {staged_d_offs_rel}ULL);
      for (size_t _b = 0; _b < _bands.size(); ++_b) {{
        const int32_t _n0 = _bands[_b].n0;
        const int32_t _n1 = _bands[_b].n1;
        const int64_t _est_len = _m2_ok ? static_cast<int64_t>(_bands[_b].e1 - _bands[_b].e0) : {cap}LL;
        const int64_t _headroom = std::max<int64_t>(128LL, _est_len >> 5);
        const int64_t _b_cap = std::min<int64_t>({cap}LL, std::max<int64_t>(128LL, ((_est_len + _headroom) + 127LL) & ~127LL));
        ctx->sym_extents[{edge_sid}] = _b_cap;
        const int64_t _s0 = static_cast<int64_t>(-1 - _n0);
        const int64_t _s_len = static_cast<int64_t>(_n1) - _s0;
{chr(10).join(stage_in_lines)}
{chr(10).join(mode2_staged_lines)}
{chr(10).join(stage_out_lines)}
      }}
    }}
    ctx->sym_extents[{edge_sid}] = _orig_S;
    ctx->d_dyn_offsets = _orig_d_offs;
    std::memcpy(ctx->dyn_offsets, _saved_offs, sizeof(_saved_offs));
  }}"""
