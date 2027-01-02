"""Symbolic-axis DAG coalescing, L2 chunking, receiver-band tiling, and multi-lane scheduling.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` so
post-lowering eval scheduling (Pass 7a-0 coalescing, Pass 7a L2 chunking,
Pass 7a-RB receiver-band macro-tiling, and Pass 7b multi-stream DAG lanes)
lives in an isolated, testable module.
"""

from __future__ import annotations

import dataclasses
import math
import typing

from ....opt.graph_macro_tile import is_macro_tile_enabled
from ..cuda_dag_schedule import (
    DagOp,
    prepare_coalesce_targets,
    remap_reordered_dag_ops,
    schedule_cuda_dag_lanes,
)
from ..cuda_plan import ALIGNMENT
from .macro_tile_band import (
    ReceiverBandSegment,
    _wrap_pointwise_node_op_for_band,
    coalesce_for_receiver_bands,
    emit_receiver_band_runtime_helpers,
    emit_receiver_band_segment_code,
)

if typing.TYPE_CHECKING:
    from ..cuda_resident_dynamic_emit import EvalChunkInfo


@dataclasses.dataclass
class DagChunkEmitContext:
    """Explicit inputs for :func:`run_dag_coalesce_and_chunk`."""

    _rb_node_sid: typing.Any
    _rb_node_sym: typing.Any
    auto_csr_dst_idx_slot: typing.Any
    dyn_slot_id: typing.Any
    dyn_slot_specs: typing.Any
    edge_demat_match: typing.Any
    enable_macro_tile: typing.Any
    eval_chunk_info: typing.Any
    eval_dag_ops: typing.Any
    eval_step_ranges: typing.Any
    eval_stmts: typing.Any
    index_target_symbols: typing.Any
    kernel_defs: typing.Any
    plan: typing.Any
    prefix: typing.Any
    public_slots: typing.Any
    row_sym: typing.Any
    sym_ids: typing.Any
    sym_order: typing.Any
    target_sm_major: typing.Any
    topo_invariant_steps: typing.Any
    trace_extents: typing.Any
    use_lowp_gemm: typing.Any
    uses_auto_csr: typing.Any
    coalesce_symbolic_dag_ops: typing.Any
    select_chunked_segments: typing.Any
    select_receiver_band_segments: typing.Any


@dataclasses.dataclass
class DagChunkEmitResult:
    """Outputs produced by :func:`run_dag_coalesce_and_chunk`."""

    _macro_tile_on: typing.Any
    band_staging_min_cap: typing.Any
    band_staging_slot_maps: typing.Any
    band_staging_total_bytes: typing.Any
    best_chunk_segs: typing.Any
    chunk_size: typing.Any
    chunk_slot_caps: typing.Any
    chunk_sym_id: typing.Any
    dag_create_code: typing.Any
    dag_ctx_fields: typing.Any
    dag_destroy_code: typing.Any
    dyn_slot_specs: typing.Any
    final_eval_stmts: typing.Any
    has_dag_lanes: typing.Any
    macro_tile_band_capped_slots: typing.Any
    macro_tile_collapsed_reds: typing.Any
    macro_tile_rb_count: typing.Any
    max_dag_lanes: typing.Any
    pinned_full_slots: typing.Any
    public_dyn_slots: typing.Any
    topo_dyn_slots: typing.Any


def run_dag_coalesce_and_chunk(ctx: DagChunkEmitContext) -> DagChunkEmitResult:
    """Coalesce symbolic ops, form L2 chunks / receiver bands, and emit multi-lane DAG blocks."""
    _rb_node_sid = ctx._rb_node_sid
    _rb_node_sym = ctx._rb_node_sym
    auto_csr_dst_idx_slot = ctx.auto_csr_dst_idx_slot
    dyn_slot_id = ctx.dyn_slot_id
    dyn_slot_specs = ctx.dyn_slot_specs
    edge_demat_match = ctx.edge_demat_match
    enable_macro_tile = ctx.enable_macro_tile
    eval_chunk_info = ctx.eval_chunk_info
    eval_dag_ops = ctx.eval_dag_ops
    eval_step_ranges = ctx.eval_step_ranges
    eval_stmts = ctx.eval_stmts
    index_target_symbols = ctx.index_target_symbols
    kernel_defs = ctx.kernel_defs
    plan = ctx.plan
    prefix = ctx.prefix
    public_slots = ctx.public_slots
    row_sym = ctx.row_sym
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    target_sm_major = ctx.target_sm_major
    topo_invariant_steps = ctx.topo_invariant_steps
    trace_extents = ctx.trace_extents
    use_lowp_gemm = ctx.use_lowp_gemm
    uses_auto_csr = ctx.uses_auto_csr
    coalesce_symbolic_dag_ops = ctx.coalesce_symbolic_dag_ops
    select_chunked_segments = ctx.select_chunked_segments
    select_receiver_band_segments = ctx.select_receiver_band_segments
    public_dyn_slots: set[int] = {int(val) for is_d, val, _ in public_slots if is_d}
    topo_dyn_slots: set[int] = {
        dyn_slot_id[s_t] for s_t in topo_invariant_steps if s_t in dyn_slot_id
    }
    pinned_full_slots: set[int] = public_dyn_slots | topo_dyn_slots
    if auto_csr_dst_idx_slot is not None:
        pinned_full_slots.add(auto_csr_dst_idx_slot)

    _idx_target_syms = set((index_target_symbols or {}).values())
    raw_chunk_syms = [cinfo.chunk_sym for cinfo in eval_chunk_info]
    raw_chunk_kinds = [cinfo.chunk_kind for cinfo in eval_chunk_info]
    coal_syms, coal_kinds = prepare_coalesce_targets(
        eval_dag_ops, raw_chunk_syms, raw_chunk_kinds
    )
    coalesce_sym: str | None = None
    best_coal_score = 0
    for cand_sym in sym_order:
        cand_cnt = sum(1 for cs in coal_syms if cs == cand_sym)
        if cand_cnt < 2:
            continue
        w_sym = max(1, int(trace_extents.get(cand_sym, 1))) * (
            1 if cand_sym in _idx_target_syms else 64
        )
        score = cand_cnt * w_sym
        if score > best_coal_score:
            best_coal_score = score
            coalesce_sym = cand_sym

    _macro_tile_on = is_macro_tile_enabled(enable_macro_tile)
    _rb_dst_red_slots: set[int] = {
        w
        for op_i, cinfo in enumerate(eval_chunk_info)
        if cinfo.is_dst_csr_reduction
        for w in (eval_dag_ops[op_i].accum_writes or eval_dag_ops[op_i].writes)
        if isinstance(w, int) and dyn_slot_specs[w][0] == _rb_node_sid
    }
    _rb_has_internal_barrier = False
    if _rb_dst_red_slots and _rb_node_sym is not None:
        _rb_reach = set(_rb_dst_red_slots)
        for op_i, cinfo in enumerate(eval_chunk_info):
            if cinfo.is_pointwise_node_op and any(
                isinstance(r, int) and r in _rb_reach for r in eval_dag_ops[op_i].reads
            ):
                for w in eval_dag_ops[op_i].writes:
                    if isinstance(w, int):
                        _rb_reach.add(w)
        _rb_has_internal_barrier = any(
            bool(cinfo.reads_dst_only_node_slots & _rb_reach)
            for cinfo in eval_chunk_info
        )
    _rb_eligible = bool(
        _macro_tile_on
        and uses_auto_csr
        and auto_csr_dst_idx_slot is not None
        and _rb_node_sym is not None
        and _rb_node_sid >= 0
        and _rb_has_internal_barrier
    )
    _can_rb_coalesce = (
        coalesce_sym is not None
        and len(eval_dag_ops) > 2
        and _rb_eligible
        and _rb_node_sym is not None
        and coalesce_sym != _rb_node_sym
        and coalesce_symbolic_dag_ops.__module__
        in {
            "generative_compiler.backends.dynamic_runtime.dag_schedule",
            "generative_compiler.backends.cuda.cuda_dag_schedule",
            "generative_compiler.tensor.cuda_dag_schedule",
        }
    )
    _orig_eval_stmts = list(eval_stmts)
    _orig_eval_chunk_info = list(eval_chunk_info)
    _orig_eval_dag_ops = list(eval_dag_ops)
    _orig_dyn_slot_specs = list(dyn_slot_specs)
    _min_seg_bpu = 256 if use_lowp_gemm else 512

    def _run_coalesce_and_chunk(
        use_rb_coalesce: bool,
    ) -> tuple[
        list[str],
        list[EvalChunkInfo],
        list[DagOp],
        list[tuple[int, int, int, int]],
        list[tuple[int, int]],
        dict[int, int],
        dict[int, int],
        str | None,
        list[tuple[int, int, set[int], int]],
        list[str | None],
        list[str],
    ]:
        cur_stmts = list(_orig_eval_stmts)
        cur_cinfo = list(_orig_eval_chunk_info)
        cur_ops = list(_orig_eval_dag_ops)
        cur_specs = list(_orig_dyn_slot_specs)
        cur_ranges = list(eval_step_ranges)
        if coalesce_sym is not None and len(cur_ops) > 2:
            _coal_sym_str: str = coalesce_sym
            _coal_sid = sym_ids[_coal_sym_str]
            _coal_slot_bytes = {
                sl_i: int(bpu_s)
                for sl_i, (sid_s, bpu_s, _, _) in enumerate(cur_specs)
                if sid_s == _coal_sid and int(bpu_s) > 0
            }
            if use_rb_coalesce and _rb_node_sym is not None:
                perm = coalesce_for_receiver_bands(
                    cur_ops,
                    coal_syms,
                    coal_kinds,
                    edge_sym=_coal_sym_str,
                    node_sym=_rb_node_sym,
                    is_dst_csr_red=[cinfo.is_dst_csr_reduction for cinfo in cur_cinfo],
                    is_pointwise_node=[
                        cinfo.is_pointwise_node_op for cinfo in cur_cinfo
                    ],
                    reads_dst_only_node=[
                        cinfo.reads_dst_only_node_slots for cinfo in cur_cinfo
                    ],
                    reads_non_dst_node=[
                        cinfo.reads_non_dst_node_slots for cinfo in cur_cinfo
                    ],
                    slot_bytes=_coal_slot_bytes,
                    pinned_slots=pinned_full_slots,
                )
            else:
                perm = coalesce_symbolic_dag_ops(
                    cur_ops,
                    coal_syms,
                    coal_kinds,
                    target_sym=_coal_sym_str,
                    slot_bytes=_coal_slot_bytes,
                    pinned_slots=pinned_full_slots,
                )
            if perm != list(range(len(cur_ops))):
                cur_stmts = [cur_stmts[k] for k in perm]
                cur_cinfo = [cur_cinfo[k] for k in perm]
                cur_ops = remap_reordered_dag_ops(cur_ops, perm)

        # Record [first_op, last_op] span of every dynamic slot across cur_ops
        # and normalize eval_step_ranges + dyn_slot_specs to op-index coordinates.
        s_first: dict[int, int] = {}
        s_last: dict[int, int] = {}
        for op_i, op_item in enumerate(cur_ops):
            for sl in (*op_item.reads, *op_item.writes):
                if isinstance(sl, int):
                    if sl not in s_first:
                        s_first[sl] = op_i
                    s_last[sl] = op_i
        if cur_ops:
            n_ops_norm = len(cur_ops)
            cur_ranges = [(op_i, op_i) for op_i in range(n_ops_norm)]
            for sl_i, (sid_s, bpu_s, _, _) in enumerate(cur_specs):
                if sl_i in pinned_full_slots:
                    cur_specs[sl_i] = (sid_s, bpu_s, 0, n_ops_norm)
                elif sl_i not in s_first:
                    cur_specs[sl_i] = (sid_s, 0, 0, 0)
                else:
                    cur_specs[sl_i] = (sid_s, bpu_s, s_first[sl_i], s_last[sl_i])

        b_sym: str | None = None
        b_segs: list[tuple[int, int, set[int], int]] = []
        b_total_bpu = 0
        p_syms = [cinfo.chunk_sym for cinfo in cur_cinfo]
        p_kinds = [cinfo.chunk_kind for cinfo in cur_cinfo]
        for cand_sym in sym_order:
            cand_sid = sym_ids[cand_sym]
            segs_c = select_chunked_segments(
                cur_ops,
                p_syms,
                p_kinds,
                target_sym=cand_sym,
                target_sid=cand_sid,
                dyn_slot_specs=cur_specs,
                pinned_full_slots=pinned_full_slots,
                slot_op_first=s_first,
                slot_op_last=s_last,
                min_seg_bpu=_min_seg_bpu,
            )
            sym_card_weight = max(1, int(trace_extents.get(cand_sym, 1))) * (
                1 if cand_sym in _idx_target_syms else 64
            )
            tot_bpu_c = sum(x[3] for x in segs_c) * sym_card_weight
            if tot_bpu_c > b_total_bpu:
                b_total_bpu = tot_bpu_c
                b_sym = cand_sym
                b_segs = segs_c
        return (
            cur_stmts,
            cur_cinfo,
            cur_ops,
            cur_specs,
            cur_ranges,
            s_first,
            s_last,
            b_sym,
            b_segs,
            p_syms,
            p_kinds,
        )

    (
        eval_stmts,
        eval_chunk_info,
        eval_dag_ops,
        dyn_slot_specs,
        eval_step_ranges,
        slot_op_first,
        slot_op_last,
        best_chunk_sym,
        best_chunk_segs,
        post_chunk_syms,
        post_chunk_kinds,
    ) = _run_coalesce_and_chunk(use_rb_coalesce=_can_rb_coalesce)

    # Upgrade to Receiver-Band L2-Resident segments whenever CSR-backed dst_idx
    # reductions are present, macro-tile is enabled, and the target profitability
    # gate accepts at least one receiver-band segment. If no receiver-band segment
    # is selected after receiver-band coalescing, revert to standard symbolic DAG
    # coalescing so standard E-chunking never pays a rejected reordering penalty.
    receiver_band_segs: list[ReceiverBandSegment] | None = None
    _rb_candidate_sym = (
        best_chunk_sym
        if (best_chunk_sym is not None and best_chunk_sym != _rb_node_sym)
        else (
            coalesce_sym
            if (
                coalesce_sym is not None
                and coalesce_sym != _rb_node_sym
                and not best_chunk_segs
                and select_chunked_segments.__module__
                in {
                    "generative_compiler.backends.dynamic_runtime.dag_schedule",
                    "generative_compiler.backends.cuda.cuda_dag_schedule",
                    "generative_compiler.tensor.cuda_dag_schedule",
                }
            )
            else None
        )
    )
    if _rb_eligible and _rb_candidate_sym is not None:
        rb_cand = select_receiver_band_segments(
            eval_dag_ops,
            post_chunk_syms,
            post_chunk_kinds,
            edge_sym=_rb_candidate_sym,
            edge_sid=sym_ids[_rb_candidate_sym],
            node_sym=_rb_node_sym,
            is_dst_csr_red=[cinfo.is_dst_csr_reduction for cinfo in eval_chunk_info],
            is_pointwise_node=[cinfo.is_pointwise_node_op for cinfo in eval_chunk_info],
            reads_dst_only_node=[
                cinfo.reads_dst_only_node_slots for cinfo in eval_chunk_info
            ],
            reads_non_dst_node=[
                cinfo.reads_non_dst_node_slots for cinfo in eval_chunk_info
            ],
            dyn_slot_specs=dyn_slot_specs,
            pinned_full_slots=pinned_full_slots,
            slot_op_first=slot_op_first,
            slot_op_last=slot_op_last,
            min_seg_bpu=_min_seg_bpu,
            target=plan.target,
            use_lowp_gemm=use_lowp_gemm,
        )
        if any(s.uses_receiver_bands for s in rb_cand):
            receiver_band_segs = rb_cand
            best_chunk_sym = _rb_candidate_sym
            best_chunk_segs = [
                (s.seg_lo, s.seg_hi, set(s.local_slots), s.local_bpu) for s in rb_cand
            ]
    if _can_rb_coalesce and receiver_band_segs is None:
        (
            eval_stmts,
            eval_chunk_info,
            eval_dag_ops,
            dyn_slot_specs,
            eval_step_ranges,
            slot_op_first,
            slot_op_last,
            best_chunk_sym,
            best_chunk_segs,
            post_chunk_syms,
            post_chunk_kinds,
        ) = _run_coalesce_and_chunk(use_rb_coalesce=False)

    chunk_slot_caps: dict[int, int] = {}
    chunk_size = 0
    chunk_sym_id = -1
    seg_chunk_sizes: list[int] = []
    if best_chunk_sym is not None and best_chunk_segs:
        chunk_sym_id = sym_ids[best_chunk_sym]
        # Compute exact peak simultaneously live local scratch bytes/unit per
        # segment (`seg_peak_bpus`), cross-segment streaming same-symbol working
        # set (`seg_ext_bpus`), and whether each segment contains static-output
        # accumulators (e.g., dynamic-K weight-gradient GEMMs with high L2 reuse
        # and no CSR scan overhead) so each segment selects its largest L2-fit
        # power-of-2 chunk size derived directly from `CudaTargetInfo`.
        seg_peak_bpus: list[int] = []
        seg_ext_bpus: list[int] = []
        seg_has_static_accum: list[bool] = []
        total_chunk_ops = 0
        for seg_s, seg_e, local_sl, _ in best_chunk_segs:
            total_chunk_ops += seg_e - seg_s + 1
            ev_bpu: list[tuple[int, int]] = []
            for sl_c in local_sl:
                bpu_i = int(dyn_slot_specs[sl_c][1])
                ev_bpu.append((slot_op_first[sl_c], bpu_i))
                ev_bpu.append((slot_op_last[sl_c] + 1, -bpu_i))
            ev_bpu.sort()
            cur_bpu = 0
            seg_peak_bpu = 0
            for _, db in ev_bpu:
                cur_bpu += db
                seg_peak_bpu = max(seg_peak_bpu, cur_bpu)
            seg_peak_bpus.append(seg_peak_bpu)
            ext_sl: set[int] = set()
            has_st_acc = False
            for oi_s in range(seg_s, seg_e + 1):
                op_s = eval_dag_ops[oi_s]
                if post_chunk_kinds[oi_s] == "accum" and any(
                    not isinstance(w_k, int) for w_k in op_s.writes
                ):
                    has_st_acc = True
                for sl_x in (*op_s.reads, *op_s.writes):
                    if (
                        isinstance(sl_x, int)
                        and sl_x not in local_sl
                        and dyn_slot_specs[sl_x][0] == chunk_sym_id
                    ):
                        ext_sl.add(sl_x)
            seg_ext_bpus.append(sum(int(dyn_slot_specs[sl_x][1]) for sl_x in ext_sl))
            seg_has_static_accum.append(has_st_acc)
        # Derive L2 chunking budgets from CudaTargetInfo's hardware profile
        # instead of hardcoded SM-major constants.
        _n_only_demat = (
            edge_demat_match is not None
            and row_sym is not None
            and best_chunk_sym == row_sym
        )
        _hw_prof = getattr(plan.target, "hardware_profile", None)
        _prof_l2 = getattr(_hw_prof, "l2_cache_bytes", None)
        if isinstance(_prof_l2, int) and _prof_l2 > 0:
            _full_l2 = _prof_l2
        else:
            _full_l2 = (
                96 * 1024 * 1024
                if target_sm_major >= 10
                else (48 * 1024 * 1024 if target_sm_major >= 9 else 24 * 1024 * 1024)
            )
        _half_l2 = max(8 * 1024 * 1024, (_full_l2 * 46) // 100)
        _target_l2_bytes = max(64 * 1024 * 1024, (_full_l2 * 8) // 3)

        any_static_accum = any(seg_has_static_accum)

        def _pick_seg_chunk_size(peak_bpu: int, ext_bpu: int) -> int:
            # Programs with static-output accumulators (dynamic-K weight-gradient
            # GEMMs) amortize per-chunk split-K atomic epilogues across larger
            # chunks as long as local + 0.5x cross-segment working set fits
            # within L2 (allowing 64K/128K chunks on large-L2 targets while
            # keeping wider FP32 segments at 32K to prevent L2 thrashing).
            # Inference graphs with CSR scatters keep local peak within full L2
            # to amortize per-chunk launch/CSR overhead.
            eff_bpu = peak_bpu + (ext_bpu // 2)
            if _n_only_demat:
                if target_sm_major >= 10 and peak_bpu * 262144 <= _target_l2_bytes:
                    return 262144
                if target_sm_major >= 10 and peak_bpu * 131072 <= _target_l2_bytes:
                    return 131072
                if target_sm_major >= 10 and peak_bpu * 65536 <= _target_l2_bytes:
                    return 65536
                if peak_bpu * 32768 <= _target_l2_bytes:
                    return 32768
                if peak_bpu * 16384 <= _target_l2_bytes:
                    return 16384
                return 8192
            # In strict FP32 inference (no lowp Tensor Cores, no static-output
            # accumulators), SIMT SGEMM loses ~35-55% throughput below 32K rows
            # due to wave quantization and per-chunk launch overhead; allow a
            # 1.5x L2 budget on wide targets so FP32 segments stay at 32K/64K
            # instead of collapsing to 16K/8K chunks.
            _seg_l2 = (
                (_full_l2 * 3) // 2
                if (
                    not use_lowp_gemm and not any_static_accum and target_sm_major >= 10
                )
                else _full_l2
            )
            if (
                not any_static_accum
                and target_sm_major >= 10
                and total_chunk_ops >= 60
                and peak_bpu * 65536 <= _seg_l2
            ):
                return 65536
            if (
                not any_static_accum
                and target_sm_major >= 10
                and total_chunk_ops >= 60
                and peak_bpu * 49152 <= _seg_l2
            ):
                return 49152
            if (
                any_static_accum
                and target_sm_major >= 10
                and eff_bpu * 131072 <= _full_l2
            ):
                return 131072
            if (
                any_static_accum
                and target_sm_major >= 10
                and eff_bpu * 98304 <= _full_l2
            ):
                return 98304
            if target_sm_major >= 10 and eff_bpu * 65536 <= (
                _full_l2 if any_static_accum else _half_l2
            ):
                return 65536
            if (eff_bpu if any_static_accum else peak_bpu) * 49152 <= _seg_l2:
                return 49152
            if peak_bpu * 32768 <= _seg_l2:
                return 32768
            if peak_bpu * 24576 <= _seg_l2:
                return 24576
            if peak_bpu * 16384 <= _seg_l2:
                return 16384
            if peak_bpu * 12288 <= _seg_l2:
                return 12288
            return 8192

        if receiver_band_segs is not None:
            seg_chunk_sizes = [int(s.band_edge_cap) for s in receiver_band_segs]
            std_caps = [
                int(s.band_edge_cap)
                for s in receiver_band_segs
                if not s.uses_receiver_bands
            ]
            chunk_size = math.gcd(*std_caps) if std_caps else 0
        else:
            seg_chunk_sizes = [
                _pick_seg_chunk_size(p, e)
                for p, e in zip(seg_peak_bpus, seg_ext_bpus, strict=True)
            ]
            # Base chunk-offset table stride is the GCD of all segment chunk sizes
            # so every segment with seg_stride = seg_cs // chunk_size indexes exact
            # precomputed offset rows at `_c * seg_stride` (including 1.5x steps
            # like 49152 / 24576 / 98304) with zero extra scratch tables.
            chunk_size = math.gcd(*seg_chunk_sizes)
        for (_, _, local_sl, _), seg_cs in zip(
            best_chunk_segs, seg_chunk_sizes, strict=True
        ):
            for sl_c in local_sl:
                chunk_slot_caps[sl_c] = seg_cs

    # 7b. Shared DFT+MLIP 4-Stream Parallel CUDA DAG scheduling (cuda_dag_schedule.py):
    #     Fans out hazard-free dynamic ops onto 4 CUDA streams with exact RAW/WAR/WAW
    #     event synchronization so both direct execution and CUDA Graph capture run as
    #     a hardware-parallel DAG. Extends dynamic_arena lifetimes across concurrent
    #     cross-lane ops so first-fit lifetime packing is 100% alias-free.
    def _emit_dag_block(
        op_indices: list[int],
        stmts_src: list[str],
        *,
        min_ops_dag: int,
        extend_lifetimes: bool,
        indent: str = "",
    ) -> tuple[list[str], bool, int]:
        gi_to_local = {gi: local_i for local_i, gi in enumerate(op_indices)}
        sub_ops = [
            DagOp(
                op_id=local_i,
                writes=eval_dag_ops[gi].writes,
                reads=eval_dag_ops[gi].reads,
                uses_cublas=eval_dag_ops[gi].uses_cublas,
                cost=eval_dag_ops[gi].cost,
                force_lane0=eval_dag_ops[gi].force_lane0,
                reads_scratch=eval_dag_ops[gi].reads_scratch,
                writes_scratch=eval_dag_ops[gi].writes_scratch,
                scratch_producer_op=(
                    gi_to_local.get(prod_op)
                    if (prod_op := eval_dag_ops[gi].scratch_producer_op) is not None
                    else None
                ),
                coalescing_barrier=eval_dag_ops[gi].coalescing_barrier,
            )
            for local_i, gi in enumerate(op_indices)
        ]
        sched = schedule_cuda_dag_lanes(
            sub_ops, n_lanes=4, n_events=256, min_ops=min_ops_dag
        )
        if not sched.has_parallel_lanes:
            return [f"{indent}{stmts_src[gi]}" for gi in op_indices], False, 1
        if extend_lifetimes:
            lane_hist: list[list[int]] = [[] for _ in range(4)]
            for local_i, _op_it in enumerate(sub_ops):
                lb = sched.lane_of[local_i]
                clk = sched.step_clock[local_i]
                b_end = eval_step_ranges[op_indices[local_i]][1]
                for la in range(4):
                    if la == lb:
                        continue
                    sync_ord = clk[la]
                    for prev_l in reversed(lane_hist[la]):
                        if sched.ord_of[prev_l] <= sync_ord:
                            break
                        prev_op = sub_ops[prev_l]
                        for sl in (*prev_op.reads, *prev_op.writes):
                            if isinstance(sl, int):
                                sid_s, bpu_s, f_s, l_s = dyn_slot_specs[sl]
                                if b_end > l_s:
                                    dyn_slot_specs[sl] = (sid_s, bpu_s, f_s, b_end)
                lane_hist[lb].append(local_i)
        used_aux_lanes = sorted(l for l in set(sched.lane_of.values()) if l > 0)
        first_op_on_lane: dict[int, int] = {}
        last_op_on_lane: dict[int, int] = {}
        for local_i in range(len(op_indices)):
            ln_i = sched.lane_of[local_i]
            if ln_i not in first_op_on_lane:
                first_op_on_lane[ln_i] = local_i
            last_op_on_lane[ln_i] = local_i
        # Only fork lanes[s] from block entry when its first op has no incoming
        # cross-lane wait inside this block (any op that already waits on an
        # earlier op in this block transitively happens-after block entry on
        # lane 0 by induction over topological order).
        entry_fork_lanes = [
            s
            for s in used_aux_lanes
            if sched.step_clock[first_op_on_lane[s]][0] < 0
            and not sched.waits_before[first_op_on_lane[s]]
        ]
        out_lines: list[str] = []
        if entry_fork_lanes:
            out_lines.append(
                f"{indent}  cudaEventRecord(ctx->dag_events[0], lanes[0]);"
            )
            for s in entry_fork_lanes:
                out_lines.append(
                    f"{indent}  cudaStreamWaitEvent(lanes[{s}], ctx->dag_events[0], 0);"
                )
        for local_i, gi in enumerate(op_indices):
            lane = sched.lane_of[local_i]
            for pred_l in sched.waits_before[local_i]:
                ev_idx = sched.event_slot[pred_l]
                out_lines.append(
                    f"{indent}  cudaStreamWaitEvent(lanes[{lane}], ctx->dag_events[{ev_idx}], 0);"
                )
            st_e = stmts_src[gi]
            if lane > 0:
                st_e = st_e.replace(", stream>>>", f", lanes[{lane}]>>>").replace(
                    ", stream);", f", lanes[{lane}]);"
                )
            out_lines.append(f"{indent}{st_e}")
            if local_i in sched.event_slot:
                ev_idx = sched.event_slot[local_i]
                out_lines.append(
                    f"{indent}  cudaEventRecord(ctx->dag_events[{ev_idx}], lanes[{lane}]);"
                )
        # Only join lanes[s] back to lane 0 when lane 0 has not already observed
        # lanes[s]'s final op via an explicit cross-lane wait inside this block.
        last_lane0 = last_op_on_lane.get(0)
        final_clk0 = (
            sched.step_clock[last_lane0] if last_lane0 is not None else (-1, -1, -1, -1)
        )
        exit_join_lanes = [
            s
            for s in used_aux_lanes
            if final_clk0[s] < sched.ord_of[last_op_on_lane[s]]
        ]
        for s in exit_join_lanes:
            out_lines.append(
                f"{indent}  cudaEventRecord(ctx->dag_events[{s}], lanes[{s}]);"
            )
            out_lines.append(
                f"{indent}  cudaStreamWaitEvent(lanes[0], ctx->dag_events[{s}], 0);"
            )
        return out_lines, True, len(set(sched.lane_of.values()))

    has_dag_lanes = False
    max_dag_lanes = 1
    band_staging_min_cap = 0
    band_staging_total_bytes = 0
    band_staging_slot_maps: list[tuple[int, dict[typing.Any, int]]] = []
    macro_tile_rb_count = 0
    macro_tile_collapsed_reds = 0
    macro_tile_band_capped_slots = 0
    if not best_chunk_segs:
        blk_lines, used_dag, n_lanes_used = _emit_dag_block(
            list(range(len(eval_stmts))),
            eval_stmts,
            min_ops_dag=128,
            extend_lifetimes=True,
        )
        has_dag_lanes = used_dag
        max_dag_lanes = n_lanes_used
        if has_dag_lanes:
            final_eval_stmts = [
                "  cudaStream_t lanes[4] = {stream, ctx->dag_streams[0], ctx->dag_streams[1], ctx->dag_streams[2]};",
                *blk_lines,
            ]
        else:
            final_eval_stmts = blk_lines
    else:
        chunk_stmts_all = [info.chunk_stmt for info in eval_chunk_info]
        mode1_band_stmts_all = [info.mode1_band_stmt for info in eval_chunk_info]
        mode2_stmts_all = [info.mode2_chunk_stmt for info in eval_chunk_info]
        # Precompute Mode 2 staging buffer offsets for all uses_receiver_bands segments
        # (d_offs tables at the front, followed by aliased per-segment staging slots).
        rb_seg_stage_offsets: dict[int, dict[typing.Any, int]] = {}
        if receiver_band_segs is not None:
            _rb_segs_list = receiver_band_segs
            active_rb_indices = [
                idx_rb
                for idx_rb, s_rb in enumerate(_rb_segs_list)
                if s_rb.uses_receiver_bands
            ]
            if active_rb_indices:
                macro_tile_rb_count = len(active_rb_indices)
                macro_tile_collapsed_reds = sum(
                    len(_rb_segs_list[idx_rb].internal_dst_red_ops)
                    for idx_rb in active_rb_indices
                )
                macro_tile_band_capped_slots = sum(
                    len(_rb_segs_list[idx_rb].local_slots)
                    for idx_rb in active_rb_indices
                )
                kernel_defs.append(
                    emit_receiver_band_runtime_helpers(
                        prefix=prefix,
                        edge_sid=chunk_sym_id,
                        node_sid=_rb_node_sid,
                        dyn_slot_specs=dyn_slot_specs,
                        chunk_slot_caps=chunk_slot_caps,
                    )
                )
                d_offs_row_bytes = (
                    max(1, len(dyn_slot_specs)) * 8 + (ALIGNMENT - 1)
                ) & ~(ALIGNMENT - 1)
                d_offs_table_total = len(active_rb_indices) * d_offs_row_bytes
                max_stage_payload = 0
                band_staging_min_cap = min(
                    _rb_segs_list[idx_rb].band_edge_cap for idx_rb in active_rb_indices
                )
                for rb_ord, idx_rb in enumerate(active_rb_indices):
                    s_rb = _rb_segs_list[idx_rb]
                    smap: dict[typing.Any, int] = {
                        "__d_offs__": rb_ord * d_offs_row_bytes
                    }
                    cur_rel = d_offs_table_total
                    for sl_st in sorted(
                        set(s_rb.ext_in_edge_slots) | set(s_rb.ext_out_edge_slots)
                    ):
                        smap[sl_st] = cur_rel
                        bpu_st = int(dyn_slot_specs[sl_st][1])
                        sz_st = (
                            int(s_rb.band_edge_cap) * bpu_st + (ALIGNMENT - 1)
                        ) & ~(ALIGNMENT - 1)
                        cur_rel += sz_st
                    max_stage_payload = max(
                        max_stage_payload, cur_rel - d_offs_table_total
                    )
                    rb_seg_stage_offsets[idx_rb] = smap
                    band_staging_slot_maps.append((rb_ord, smap))
                band_staging_total_bytes = d_offs_table_total + max_stage_payload

        seg_body_stmts: list[str] = []
        if macro_tile_rb_count > 0:
            seg_body_stmts.append(
                "  std::vector<int32_t> _eval_auto_rptr_cache;\n"
                "  int32_t _eval_auto_rptr_state = -1;"
            )
        cursor_op = 0
        for seg_idx, ((seg_lo, seg_hi, _, _), seg_cs) in enumerate(
            zip(best_chunk_segs, seg_chunk_sizes, strict=True)
        ):
            rb_seg = (
                receiver_band_segs[seg_idx] if receiver_band_segs is not None else None
            )
            if cursor_op < seg_lo:
                pre_idxs = list(range(cursor_op, seg_lo))
                pre_lines, u_d, n_l = _emit_dag_block(
                    pre_idxs,
                    eval_stmts,
                    min_ops_dag=4,
                    extend_lifetimes=True,
                )
                has_dag_lanes = has_dag_lanes or u_d
                max_dag_lanes = max(max_dag_lanes, n_l)
                seg_body_stmts.extend(pre_lines)
            seg_idxs = list(range(seg_lo, seg_hi + 1))
            fast_lines, u_df, n_lf = _emit_dag_block(
                seg_idxs,
                eval_stmts,
                min_ops_dag=4,
                extend_lifetimes=True,
                indent="  ",
            )
            if rb_seg is not None and rb_seg.uses_receiver_bands:
                # Wrap internal pointwise node_sym ops so they execute strictly
                # over [_n0, _n1) inside every receiver band.
                m1_src = list(mode1_band_stmts_all)
                m2_src = list(mode2_stmts_all)
                for n_op_i in rb_seg.internal_node_ops:
                    wrapped_n = _wrap_pointwise_node_op_for_band(
                        eval_stmts[n_op_i],
                        op=eval_dag_ops[n_op_i],
                        node_sid=_rb_node_sid,
                        dyn_slot_specs=dyn_slot_specs,
                        indent="      ",
                    )
                    m1_src[n_op_i] = wrapped_n
                    m2_src[n_op_i] = wrapped_n
                m1_lines, u_dm1, n_lm1 = _emit_dag_block(
                    seg_idxs,
                    m1_src,
                    min_ops_dag=4,
                    extend_lifetimes=False,
                    indent="        ",
                )
                m2_lines, u_dm2, n_lm2 = _emit_dag_block(
                    seg_idxs,
                    m2_src,
                    min_ops_dag=4,
                    extend_lifetimes=False,
                    indent="      ",
                )
                has_dag_lanes = has_dag_lanes or u_df or u_dm1 or u_dm2
                max_dag_lanes = max(max_dag_lanes, n_lf, n_lm1, n_lm2)
                seg_body_stmts.append(
                    emit_receiver_band_segment_code(
                        seg_idx=seg_idx,
                        seg=rb_seg,
                        prefix=prefix,
                        edge_sid=chunk_sym_id,
                        node_sid=_rb_node_sid,
                        num_dyn_slots=len(dyn_slot_specs),
                        dyn_slot_specs=dyn_slot_specs,
                        eval_dag_ops=eval_dag_ops,
                        eval_stmts=eval_stmts,
                        eval_chunk_info=eval_chunk_info,
                        fast_lines=fast_lines,
                        mode1_band_lines=m1_lines,
                        mode2_staged_lines=m2_lines,
                        stage_slot_offsets=rb_seg_stage_offsets[seg_idx],
                        has_eval_rptr_cache=True,
                    )
                )
            else:
                seg_stride = seg_cs // chunk_size
                row_idx_expr = (
                    "static_cast<size_t>(_c)"
                    if seg_stride == 1
                    else f"(static_cast<size_t>(_c) * {seg_stride}ULL)"
                )
                chunk_lines, u_dc, n_lc = _emit_dag_block(
                    seg_idxs,
                    chunk_stmts_all,
                    min_ops_dag=4,
                    extend_lifetimes=False,
                    indent="    ",
                )
                has_dag_lanes = has_dag_lanes or u_df or u_dc
                max_dag_lanes = max(max_dag_lanes, n_lf, n_lc)
                pre_zeros = [
                    f"    {eval_chunk_info[gi].pre_zero_stmt}"
                    for gi in seg_idxs
                    if eval_chunk_info[gi].pre_zero_stmt
                ]
                seg_body_stmts.append(
                    f"  if (ctx->sym_extents[{chunk_sym_id}] <= {seg_cs}LL) {{\n"
                    + "\n".join(fast_lines)
                    + "\n  } else {\n"
                    + ("\n".join(pre_zeros) + "\n" if pre_zeros else "")
                    + f"    const int64_t _orig_S = ctx->sym_extents[{chunk_sym_id}];\n"
                    + "    size_t* const _orig_d_offs = ctx->d_dyn_offsets;\n"
                    + f"    size_t _saved_offs[{max(1, len(dyn_slot_specs))}];\n"
                    + "    std::memcpy(_saved_offs, ctx->dyn_offsets, sizeof(_saved_offs));\n"
                    + f"    const int _n_chunks = static_cast<int>((_orig_S + {seg_cs - 1}LL) / {seg_cs}LL);\n"
                    + "    for (int _c = 0; _c < _n_chunks; ++_c) {\n"
                    + f"      const int64_t _s0 = static_cast<int64_t>(_c) * {seg_cs}LL;\n"
                    + f"      const int64_t _s_len = (_orig_S - _s0 < {seg_cs}LL) ? (_orig_S - _s0) : {seg_cs}LL;\n"
                    + f"      ctx->sym_extents[{chunk_sym_id}] = _s_len;\n"
                    + f"      std::memcpy(ctx->dyn_offsets, ctx->host_chunk_offsets.data() + {row_idx_expr} * {prefix}kNumDynSlots, sizeof(_saved_offs));\n"
                    + f"      ctx->d_dyn_offsets = ctx->chunk_offsets_dev + {row_idx_expr} * {prefix}kNumDynSlots;\n"
                    + "\n".join(chunk_lines)
                    + "\n    }\n"
                    + f"    ctx->sym_extents[{chunk_sym_id}] = _orig_S;\n"
                    + "    ctx->d_dyn_offsets = _orig_d_offs;\n"
                    + "    std::memcpy(ctx->dyn_offsets, _saved_offs, sizeof(_saved_offs));\n"
                    + "  }"
                )
            cursor_op = seg_hi + 1
        if cursor_op < len(eval_stmts):
            tail_idxs = list(range(cursor_op, len(eval_stmts)))
            tail_lines, u_dt, n_lt = _emit_dag_block(
                tail_idxs,
                eval_stmts,
                min_ops_dag=4,
                extend_lifetimes=True,
            )
            has_dag_lanes = has_dag_lanes or u_dt
            max_dag_lanes = max(max_dag_lanes, n_lt)
            seg_body_stmts.extend(tail_lines)
        # Cross-chunk liveness safety: every non-capped slot intersecting a chunked
        # segment [seg_lo, seg_hi] must remain live across the ENTIRE segment so
        # chunk iteration _c > 0 cannot overwrite earlier chunks' data or clobber
        # still-needed inputs for later chunks.
        for seg_lo, seg_hi, local_sl, _ in best_chunk_segs:
            for sl_i, (sid_s, bpu_s, f_s, l_s) in enumerate(dyn_slot_specs):
                if sl_i not in local_sl and f_s <= seg_hi and l_s >= seg_lo:
                    dyn_slot_specs[sl_i] = (
                        sid_s,
                        bpu_s,
                        min(f_s, seg_lo),
                        max(l_s, seg_hi),
                    )
        if has_dag_lanes:
            final_eval_stmts = [
                "  cudaStream_t lanes[4] = {stream, ctx->dag_streams[0], ctx->dag_streams[1], ctx->dag_streams[2]};",
                *seg_body_stmts,
            ]
        else:
            final_eval_stmts = seg_body_stmts

    dag_ctx_fields = (
        "  cudaStream_t dag_streams[3] = {nullptr, nullptr, nullptr};\n"
        "  cudaEvent_t dag_events[256] = {};\n"
        if has_dag_lanes
        else ""
    )
    dag_create_code = (
        "  for (int _s = 0; _s < 3; ++_s) {\n"
        "    if (cudaStreamCreateWithFlags(&ctx->dag_streams[_s], cudaStreamNonBlocking) != cudaSuccess) {\n"
        f"      {prefix}cuda_destroy(ctx);\n"
        "      return nullptr;\n"
        "    }\n"
        "  }\n"
        "  for (int _e = 0; _e < 256; ++_e) {\n"
        "    if (cudaEventCreateWithFlags(&ctx->dag_events[_e], cudaEventDisableTiming) != cudaSuccess) {\n"
        f"      {prefix}cuda_destroy(ctx);\n"
        "      return nullptr;\n"
        "    }\n"
        "  }\n"
        if has_dag_lanes
        else ""
    )
    dag_destroy_code = (
        "  for (int _e = 0; _e < 256; ++_e) {\n"
        "    if (ctx->dag_events[_e]) cudaEventDestroy(ctx->dag_events[_e]);\n"
        "  }\n"
        "  for (int _s = 0; _s < 3; ++_s) {\n"
        "    if (ctx->dag_streams[_s]) cudaStreamDestroy(ctx->dag_streams[_s]);\n"
        "  }\n"
        if has_dag_lanes
        else ""
    )

    return DagChunkEmitResult(
        _macro_tile_on=_macro_tile_on,
        band_staging_min_cap=band_staging_min_cap,
        band_staging_slot_maps=band_staging_slot_maps,
        band_staging_total_bytes=band_staging_total_bytes,
        best_chunk_segs=best_chunk_segs,
        chunk_size=chunk_size,
        chunk_slot_caps=chunk_slot_caps,
        chunk_sym_id=chunk_sym_id,
        dag_create_code=dag_create_code,
        dag_ctx_fields=dag_ctx_fields,
        dag_destroy_code=dag_destroy_code,
        dyn_slot_specs=dyn_slot_specs,
        final_eval_stmts=final_eval_stmts,
        has_dag_lanes=has_dag_lanes,
        macro_tile_band_capped_slots=macro_tile_band_capped_slots,
        macro_tile_collapsed_reds=macro_tile_collapsed_reds,
        macro_tile_rb_count=macro_tile_rb_count,
        max_dag_lanes=max_dag_lanes,
        pinned_full_slots=pinned_full_slots,
        public_dyn_slots=public_dyn_slots,
        topo_dyn_slots=topo_dyn_slots,
    )
