"""Receiver-centric CSR and edge-tile execution for scatter-epilogue NodeLocal kernels.

When a ``NodeLocal`` region on a dynamic edge axis (e.g. ``E``) terminates in
one or more fused ``runtime_indexed_scatter_add`` epilogues targeting a
receiver axis (e.g. ``N`` via ``dst_idx``), standard edge-parallel execution
incurs three structural overheads:

1. Block-wide ``__syncthreads()`` and shared-memory reduction (``sm_sc_red``)
   for every 32-channel scatter sub-block, stalling warps across the CTA.
2. Frequent global ``atomicAdd`` contention on receiver rows (at least once per
   CTA of 8 edges when sorted, and once per edge at boundaries or when
   unsorted).
3. Redundant reloads of receiver-indexed tensors ``runtime_indexed_select(X,
   dst_idx)`` for every incident edge of the same receiver node.

This module replaces the edge-parallel wrapper for eligible ``NodeLocal``
regions with a single templated receiver-centric kernel offering two
target-calibrated execution modes derived strictly from :class:`CudaTargetInfo`:

* **Exact zero-atomic CSR mode** (``kExactCsr = true``): used on unchunked
  launches when CSR row pointers are valid (external ``ctx->csr.d_row_ptr`` or
  ``auto_csr``) and receiver concurrency saturates the GPU. Each warp owns one
  receiver row ``n``, loads receiver-invariant gathers once, loops over
  ``row_ptr[n]..row_ptr[n+1]``, accumulates primary scatter outputs strictly in
  registers with zero ``__syncthreads()`` and zero ``atomicAdd``, and writes
  each primary output once with a plain coalesced store (also zero-filling
  empty rows without a prior ``cudaMemsetAsync``).
* **Edge-tile receiver-run mode** (``kExactCsr = false``): used on chunked
  launches, unsorted index maps (runtime fallback when ``*csr_valid == 0``),
  small receiver counts, or skewed high-degree workloads. Each warp owns a
  contiguous tile of ``kTileE`` edges, detects uniform receiver tiles via a
  single coalesced warp load + ``__all_sync``, hoists receiver-invariant
  gathers, accumulates primary scatter outputs in registers across each
  receiver run with zero ``__syncthreads()`` and zero ``sm_sc_red``, and
  flushes with one ``atomicAdd`` per run (16x fewer atomics on uniform tiles
  with 100% load balance across arbitrarily skewed degrees).
"""

from __future__ import annotations

import dataclasses
import typing

from ....ir.dynamic_symbolic import SymDim, _sym_product

if typing.TYPE_CHECKING:
    from ....common.cuda_target import CudaTargetInfo

_POINTWISE_LANE_PRES_OPS = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "safe_divide",
        "neg",
        "abs",
        "square",
        "sqrt",
        "rsqrt",
        "exp",
        "log",
        "tanh",
        "sigmoid",
        "silu",
        "where",
        "maximum",
        "minimum",
        "reshape",
        "cast",
        "stop_gradient",
    }
)


@dataclasses.dataclass(frozen=True)
class ReceiverCsrBudget:
    """Target-derived register, tile, and occupancy limits for receiver-centric CSR."""

    sm_count: int
    max_acc_regs: int
    max_hoist_regs: int
    tile_e: int
    min_exact_csr_nodes: int
    min_exact_csr_nodes_mixed: int
    max_exact_csr_avg_deg: int
    smem_per_sm: int
    smem_per_block: int
    registers_per_sm: int
    max_blocks_per_sm: int

    @classmethod
    def from_target(cls, target: CudaTargetInfo) -> ReceiverCsrBudget:
        """Derive receiver-centric CSR execution budgets from ``CudaTargetInfo``."""
        raw_sm = getattr(target, "sm_count", None)
        sm_count = max(1, int(raw_sm)) if raw_sm is not None else 80
        smem_sm = int(getattr(target, "shared_memory_per_sm", None) or 102400)
        smem_blk = int(getattr(target, "shared_memory_per_block", None) or 49152)
        regs_sm = int(getattr(target, "registers_per_sm", None) or 65536)
        max_blk_sm = max(1, int(getattr(target, "maximum_blocks_per_sm", None) or 16))
        # Keep >= 32 resident warps/SM (1024 threads/SM, 64 regs/thread on
        # sm_80+) so per-lane scatter accumulators never spill to local memory
        # or drop CTA occupancy below 4 CTAs/SM.
        regs_per_thread_at_32w = regs_sm // (32 * 32)
        max_acc_regs = min(12, max(4, regs_per_thread_at_32w - 52))
        max_hoist_regs = min(4, max(2, max_acc_regs // 3))
        # Exact 1-warp-per-row CSR needs >= 2 warps/SM for pure primary-map
        # sinks, and >= 16 warps/SM for mixed-map sinks whose secondary maps
        # issue unsorted global atomicAdd calls needing high warp concurrency
        # to hide L2/HBM atomic latency.
        min_exact_csr_nodes = max(128, 2 * sm_count)
        min_exact_csr_nodes_mixed = max(min_exact_csr_nodes, 16 * sm_count)
        return cls(
            sm_count=sm_count,
            max_acc_regs=max_acc_regs,
            max_hoist_regs=max_hoist_regs,
            tile_e=16,
            min_exact_csr_nodes=min_exact_csr_nodes,
            min_exact_csr_nodes_mixed=min_exact_csr_nodes_mixed,
            max_exact_csr_avg_deg=128,
            smem_per_sm=smem_sm,
            smem_per_block=smem_blk,
            registers_per_sm=regs_sm,
            max_blocks_per_sm=max_blk_sm,
        )

    def choose_warps_per_blk(self, smem_f: int) -> int:
        """Select warps per CTA (2, 4, or 8) fitting target SMEM occupancy limits."""
        target_smem_blk = min(self.smem_per_block, self.smem_per_sm // 4)
        if smem_f <= 0 or smem_f * 8 * 4 <= target_smem_blk:
            return 8
        if smem_f * 4 * 4 <= self.smem_per_block:
            return 4
        return 2

    def min_ctas_per_sm(
        self,
        smem_f: int,
        warps_per_blk: int,
        *,
        reg_pressure_floats: int = 0,
    ) -> int:
        """Derive ``__launch_bounds__`` minBlocksPerMultiprocessor from target limits.

        When promoted per-lane arrays plus scatter accumulators exceed the
        16-float baseline register headroom, relax the per-thread register
        ceiling proportionally (up to 96 regs/thread) so ``ptxas`` avoids
        local-memory stack spills.
        """
        threads = warps_per_blk * 32
        smem_blk_b = max(1, warps_per_blk * smem_f * 4)
        ctas_smem = self.smem_per_sm // smem_blk_b
        extra_regs = (
            0
            if reg_pressure_floats <= 16
            else min(32, ((reg_pressure_floats - 16 + 7) // 8) * 8)
        )
        target_regs = 64 + extra_regs
        ctas_reg = self.registers_per_sm // (target_regs * threads)
        min_floor = 2 if extra_regs == 0 else 1
        return max(min_floor, min(self.max_blocks_per_sm, ctas_smem, ctas_reg))


@dataclasses.dataclass(frozen=True)
class ReceiverScatterAccum:
    """One primary-map scatter output accumulated in per-lane registers."""

    u_step: int
    sc_step: int
    dst_slot: int
    w_sc: int
    acc_idx: int

    @property
    def n_regs(self) -> int:
        return self.w_sc // 32


@dataclasses.dataclass(frozen=True)
class HoistedReceiverGather:
    """One receiver-invariant ``runtime_indexed_select(src, primary_map)`` gather."""

    sel_step: int
    src_step: int
    src_slot: int
    width: int
    is_lowp: bool
    var_name: str


@dataclasses.dataclass(frozen=True)
class ReceiverCsrSpec:
    """Matched receiver-centric CSR / edge-tile lowering plan for a NodeLocal region."""

    primary_map_step: int
    primary_map_slot: int
    primary_map_dtype: str
    primary_dst_sid: int
    primary_dst_sym: str
    primary_scatters: tuple[ReceiverScatterAccum, ...]
    secondary_scatters: tuple[tuple[int, int, int, int, int], ...]
    hoisted_gathers: tuple[HoistedReceiverGather, ...]
    can_use_auto_csr: bool
    enables_new_auto_csr: bool
    tile_e: int
    warps_per_blk: int
    min_ctas: int
    has_non_scatter_edge_outputs: bool = False

    @property
    def primary_by_sc_step(self) -> dict[int, ReceiverScatterAccum]:
        return {p.sc_step: p for p in self.primary_scatters}


def _unwrap_flat_view(plan: typing.Any, step_i: int) -> int:
    """Unwrap virtual reshape / stop_gradient wrappers preserving flat layout."""
    cur = step_i
    while (
        plan.steps[cur].virtual
        and plan.steps[cur].node.op in ("reshape", "stop_gradient")
        and len(plan.steps[cur].inputs) == 1
    ):
        cur = plan.steps[cur].inputs[0]
    return cur


def _find_hoisted_receiver_gathers(
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    active_eval_steps: typing.Sequence[int],
    all_eval_set: set[int] | frozenset[int],
    smem_inlines: typing.Collection[int],
    smem_aliases: typing.Collection[int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: frozenset[int] | set[int],
    zero_ins: frozenset[int] | set[int],
    primary_map_step: int,
    primary_dst_sym: str,
    max_hoist_regs: int,
) -> tuple[HoistedReceiverGather, ...]:
    """Find receiver-invariant gathers safe to hoist outside the per-edge loop.

    Matches ``runtime_indexed_select(src, primary_map_step)`` with ``axes=(0,)``
    where ``src`` is a materialized dynamic FP32/BF16/FP16 tensor on
    ``primary_dst_sym`` with static inner width ``1 <= W <= 32`` and every
    consuming path inside ``active_eval_steps`` preserves lane alignment
    (``j == l_lane`` for ``W > 1``, or any op when ``W == 1``).
    """
    if max_hoist_regs <= 0:
        return ()

    sel_uses: dict[int, set[int]] = {}
    sel_ok: dict[int, bool] = {}
    sel_info: dict[int, tuple[int, int]] = {}

    for u_s in active_eval_steps:
        u_nd = plan.steps[u_s].node
        u_w = int(_sym_product(sym_shapes[u_s]).factor)
        u_pres = u_nd.op in _POINTWISE_LANE_PRES_OPS
        stk: list[tuple[int, bool, int]] = [(u_s, u_pres, u_w)]
        vis: set[int] = set()
        while stk:
            cur_s, ok_cur, cons_w = stk.pop()
            if cur_s in vis:
                continue
            vis.add(cur_s)
            for ch in plan.steps[cur_s].inputs:
                ch_st = plan.steps[ch]
                ch_nd = ch_st.node
                if (
                    ch_nd.op == "runtime_indexed_select"
                    and (ch_st.virtual or ch in smem_inlines)
                    and len(ch_st.inputs) == 2
                    and tuple(ch_nd.attrs.get("axes", ())) == (0,)
                    and ch_nd.spec.dtype == "float32"
                ):
                    src_s, map_s = ch_st.inputs
                    if _unwrap_flat_view(plan, map_s) == primary_map_step:
                        src_st = plan.steps[src_s]
                        src_sh = sym_shapes[src_s]
                        if (
                            not src_st.virtual
                            and src_s in dyn_slot_id
                            and src_s not in all_eval_set
                            and src_s not in zero_ins
                            and src_st.node.spec.dtype == "float32"
                            and src_sh
                            and src_sh[0] == SymDim(primary_dst_sym, 1)
                            and all(d.is_static for d in src_sh[1:])
                        ):
                            w_g = int(_sym_product(src_sh).factor)
                            if 1 <= w_g <= 32:
                                sel_uses.setdefault(ch, set()).add(u_s)
                                sel_info[ch] = (src_s, w_g)
                                # Width-1 receiver scalars broadcast identically
                                # to every lane; vector gathers require lane-
                                # preserving pointwise consumers of width w_g.
                                lane_ok = (w_g == 1) or (ok_cur and cons_w == w_g)
                                sel_ok[ch] = sel_ok.get(ch, True) and lane_ok
                                continue
                if ch_st.virtual or ch in smem_inlines or ch in smem_aliases:
                    ch_ok = ok_cur and (ch_nd.op in _POINTWISE_LANE_PRES_OPS)
                    ch_w = int(_sym_product(sym_shapes[ch]).factor)
                    stk.append((ch, ch_ok, ch_w if ch_ok else cons_w))

    # Deduplicate by (src_step, width) so identical gathers share one register,
    # keeping each matching sel_step bound to its hoisted variable.
    hoisted: list[HoistedReceiverGather] = []
    for sel_s in sorted(sel_uses):
        if len(hoisted) >= max_hoist_regs:
            break
        if not sel_ok.get(sel_s, False):
            continue
        src_s, w_g = sel_info[sel_s]
        hoisted.append(
            HoistedReceiverGather(
                sel_step=sel_s,
                src_step=src_s,
                src_slot=dyn_slot_id[src_s],
                width=w_g,
                is_lowp=(src_s in fp16_dyn_steps),
                var_name=f"rc_hg_{len(hoisted)}",
            )
        )
    return tuple(hoisted)


def match_receiver_csr_region(
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_order: typing.Sequence[str],
    reg_sym: str,
    reg_scatters: typing.Sequence[tuple[int, int, int, int, int]],
    active_eval_steps: typing.Sequence[int],
    all_eval_set: set[int] | frozenset[int],
    smem_inlines: typing.Collection[int],
    smem_aliases: typing.Collection[int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: frozenset[int] | set[int],
    zero_ins: frozenset[int] | set[int],
    node_w: int,
    smem_f: int,
    has_inline_mma: bool,
    has_non_scatter_edge_outputs: bool = False,
    auto_csr_dst_idx_slot: int | None,
    preferred_csr_map_slot: int | None = None,
    existing_reg_floats: int = 0,
    budget: ReceiverCsrBudget,
    row_sym: str = "N",
    edge_sym: str = "E",
) -> ReceiverCsrSpec | None:
    """Match a scatter-epilogue ``NodeLocal`` region for receiver-centric lowering.

    Supports single-map and mixed-map scatter epilogues (selecting the
    CSR-eligible receiver map as ``primary_map`` while emitting direct
    zero-sync ``atomicAdd`` on secondary maps) as well as regions that also
    emit edge-local external outputs (written directly at ``node_i`` inside the
    unified edge loop, which visits every edge in ``[0, E)`` exactly once).

    Returns ``None`` if the region does not qualify (e.g. non-warp-wide,
    inline-MMA, no CSR-eligible primary map, or primary accumulator count
    exceeding ``budget.max_acc_regs``).
    """
    if has_inline_mma or node_w != 32 or not reg_scatters:
        return None

    # Group scatter entries by (map_step, dst_sid).
    by_map: dict[tuple[int, int], list[tuple[int, int, int, int, int]]] = {}
    for entry in reg_scatters:
        _u_s, _sc_s, map_s, dst_sid, w_sc = entry
        if w_sc < 32 or (w_sc % 32) != 0:
            continue
        if map_s not in dyn_slot_id or _sc_s not in dyn_slot_id:
            continue
        by_map.setdefault((map_s, dst_sid), []).append(entry)
    if not by_map:
        return None

    # Select the CSR-eligible primary receiver map. Prefer the active
    # auto_csr_dst_idx_slot (or canonical receiver map slot) so mixed-map
    # regions (e.g. sorted dst_idx + unsorted src_idx) accumulate the sorted
    # primary map in warp registers with zero __syncthreads() while secondary
    # maps emit direct atomicAdd. Never misclassify a single-map scatter
    # targeting a known non-CSR secondary map as a receiver-CSR sink.
    eff_csr_slot = (
        auto_csr_dst_idx_slot
        if auto_csr_dst_idx_slot is not None
        else preferred_csr_map_slot
    )
    if len(by_map) == 1:
        cand_key = next(iter(by_map))
        if eff_csr_slot is not None and dyn_slot_id[cand_key[0]] != eff_csr_slot:
            return None
        primary_key = cand_key
    else:
        if eff_csr_slot is None:
            return None
        matched_keys = [k for k in by_map if dyn_slot_id[k[0]] == eff_csr_slot]
        if len(matched_keys) != 1:
            return None
        primary_key = matched_keys[0]

    primary_map_step, primary_dst_sid = primary_key
    primary_map_slot = dyn_slot_id[primary_map_step]
    primary_dst_sym = sym_order[primary_dst_sid]
    primary_map_dtype = plan.steps[primary_map_step].node.spec.dtype
    if primary_map_dtype not in ("int64", "int32"):
        return None

    primary_entries = by_map[primary_key]
    total_acc_regs = sum(e[4] // 32 for e in primary_entries)
    if total_acc_regs < 1 or total_acc_regs > budget.max_acc_regs:
        return None

    primary_scatters = tuple(
        ReceiverScatterAccum(
            u_step=u_s,
            sc_step=sc_s,
            dst_slot=dyn_slot_id[sc_s],
            w_sc=w_sc,
            acc_idx=idx,
        )
        for idx, (u_s, sc_s, _ms, _ds, w_sc) in enumerate(primary_entries)
    )
    primary_sc_set = {p.sc_step for p in primary_scatters}
    secondary_scatters = tuple(e for e in reg_scatters if e[1] not in primary_sc_set)
    # Mixed-map regions (unsorted secondary atomics) only win in receiver-centric
    # edge-tile mode when primary accumulators + existing promoted registers fit
    # comfortably within the 64-reg/thread full-occupancy budget (<= 2 acc regs,
    # <= 12 total floats); wider mixed-map regions stay edge-parallel to preserve
    # 4-CTA/SM occupancy and high warp concurrency for unsorted secondary atomics.
    if secondary_scatters and (
        total_acc_regs > 2 or (existing_reg_floats + total_acc_regs) > 12
    ):
        return None
    # Pure primary-map regions with edge-local side outputs avoid unsorted
    # secondary atomics, so they qualify whenever total register pressure stays
    # within the 3-CTA/SM no-spill headroom (<= 28 floats).
    if (
        not secondary_scatters
        and has_non_scatter_edge_outputs
        and (existing_reg_floats + total_acc_regs) > 28
    ):
        return None

    # Reserve register headroom so hoisted gathers + scatter accumulators stay
    # comfortably within budget.max_acc_regs + budget.max_hoist_regs.
    hoist_cap = min(
        budget.max_hoist_regs,
        max(0, (budget.max_acc_regs + budget.max_hoist_regs) - total_acc_regs),
    )
    hoisted_gathers = _find_hoisted_receiver_gathers(
        plan=plan,
        sym_shapes=sym_shapes,
        active_eval_steps=active_eval_steps,
        all_eval_set=all_eval_set,
        smem_inlines=smem_inlines,
        smem_aliases=smem_aliases,
        dyn_slot_id=dyn_slot_id,
        fp16_dyn_steps=fp16_dyn_steps,
        zero_ins=zero_ins,
        primary_map_step=primary_map_step,
        primary_dst_sym=primary_dst_sym,
        max_hoist_regs=hoist_cap,
    )

    m_st = plan.steps[primary_map_step]
    enables_new_auto_csr = (
        auto_csr_dst_idx_slot is None
        and reg_sym == edge_sym
        and primary_dst_sym == row_sym
        and m_st.node.op == "input"
        and primary_map_dtype == "int64"
    )
    can_use_auto_csr = (
        reg_sym == edge_sym
        and primary_dst_sym == row_sym
        and primary_map_dtype == "int64"
        and (
            enables_new_auto_csr
            or (
                auto_csr_dst_idx_slot is not None
                and primary_map_slot == auto_csr_dst_idx_slot
            )
        )
    )
    warps_per_blk = budget.choose_warps_per_blk(smem_f)
    min_ctas = budget.min_ctas_per_sm(
        smem_f,
        warps_per_blk,
        reg_pressure_floats=(
            existing_reg_floats + total_acc_regs + len(hoisted_gathers)
        ),
    )
    return ReceiverCsrSpec(
        primary_map_step=primary_map_step,
        primary_map_slot=primary_map_slot,
        primary_map_dtype=primary_map_dtype,
        primary_dst_sid=primary_dst_sid,
        primary_dst_sym=primary_dst_sym,
        primary_scatters=primary_scatters,
        secondary_scatters=secondary_scatters,
        hoisted_gathers=hoisted_gathers,
        can_use_auto_csr=can_use_auto_csr,
        enables_new_auto_csr=enables_new_auto_csr,
        tile_e=budget.tile_e,
        warps_per_blk=warps_per_blk,
        min_ctas=min_ctas,
        has_non_scatter_edge_outputs=bool(has_non_scatter_edge_outputs),
    )


def emit_receiver_csr_scatter_stmt(
    spec: ReceiverCsrSpec,
    *,
    sc_step: int,
    map_step: int,
    dst_sid: int,
    w_sc: int,
    elem_off_expr: str,
    can_blk_red: bool,
    dyn_slot_id: typing.Mapping[int, int],
    eff_use_offs_ptr: bool,
    map_dtype: str,
    used_direct_atomic_flag: list[bool],
) -> str:
    """Emit the per-edge scatter update inside a receiver-centric NodeLocal loop.

    Primary-map lane-aligned scatters accumulate directly into thread-private
    registers ``sc_acc_<idx>`` with zero atomics and zero ``__syncthreads()``.
    Secondary-map scatters (e.g. unsorted source indices) emit direct coalesced
    ``atomicAdd`` without block-wide synchronization.
    """
    primary_map = spec.primary_by_sc_step
    if sc_step in primary_map and can_blk_red:
        p = primary_map[sc_step]
        if p.n_regs == 1:
            return f"if (valid_cur_d) {{ sc_acc_{p.acc_idx} += val_s; }}"
        return f"if (valid_cur_d) {{ sc_acc_{p.acc_idx}[({elem_off_expr}) >> 5u] += val_s; }}"

    # Fallback / secondary-map scatter: direct per-edge atomicAdd (no CTA sync).
    if sc_step in primary_map:
        used_direct_atomic_flag[0] = True
    dst_sl = dyn_slot_id[sc_step]
    dst_off = f"__ldg(dyn_offs + {dst_sl})" if eff_use_offs_ptr else f"dyn_off_{dst_sl}"
    if (map_step, dst_sid) == (spec.primary_map_step, spec.primary_dst_sid):
        d_expr = "cur_d"
    else:
        m_sl = dyn_slot_id[map_step]
        m_off = f"__ldg(dyn_offs + {m_sl})" if eff_use_offs_ptr else f"dyn_off_{m_sl}"
        m_cty = "std::int64_t" if map_dtype == "int64" else "std::int32_t"
        d_expr = (
            f"static_cast<int64_t>(__ldg(reinterpret_cast<const {m_cty}*>(dyn_arena + {m_off})"
            f" + static_cast<size_t>(node_i)))"
        )
    return (
        f"{{ const int64_t _sc_d = {d_expr}; "
        f"if (_sc_d >= 0LL && _sc_d < sym{dst_sid}) {{ "
        f"atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off})"
        f" + static_cast<size_t>(_sc_d) * {w_sc}ULL + ({elem_off_expr}), val_s); }} }}"
    )


def emit_receiver_csr_kernel_and_launches(
    spec: ReceiverCsrSpec,
    *,
    kname: str,
    prefix: str,
    reg_sid: int,
    smem_f: int,
    smem_slot_params: str,
    smem_slot_args: str,
    sym_params: str,
    sym_args: str,
    hoisted_offs: str,
    nl_reg_decls: typing.Sequence[str],
    body_lines: typing.Sequence[str],
    dyn_slot_id: typing.Mapping[int, int],
    eff_use_offs_ptr: bool,
    lowp_ty: str,
    lowp_1_to_f: str,
    budget: ReceiverCsrBudget,
    used_direct_atomic_on_primary: bool,
) -> tuple[str, str, str, str, str, str, bool]:
    """Assemble the receiver-centric CUDA kernel and host launch blocks.

    Returns ``(ksrc, full_launch_stmt, chunk_pre_zero_stmt, chunk_launch_stmt,
    mode1_band_launch_stmt, mode2_chunk_launch_stmt, mode1_skips_pre_zero)``.
    """

    def _slot_off(slot_id: int) -> str:
        return (
            f"__ldg(dyn_offs + {slot_id})" if eff_use_offs_ptr else f"dyn_off_{slot_id}"
        )

    def _acc_decl_lines(indent: str) -> list[str]:
        out: list[str] = []
        for p in spec.primary_scatters:
            if p.n_regs == 1:
                out.append(f"{indent}float sc_acc_{p.acc_idx} = 0.0f;")
            else:
                out.append(f"{indent}float sc_acc_{p.acc_idx}[{p.n_regs}] = {{}};")
        return out

    def _acc_zero_lines(indent: str) -> list[str]:
        out: list[str] = []
        for p in spec.primary_scatters:
            if p.n_regs == 1:
                out.append(f"{indent}sc_acc_{p.acc_idx} = 0.0f;")
            else:
                out.append(
                    f"{indent}#pragma unroll\n"
                    f"{indent}for (unsigned int _r = 0u; _r < {p.n_regs}u; ++_r) "
                    f"sc_acc_{p.acc_idx}[_r] = 0.0f;"
                )
        return out

    def _acc_flush_lines(indent: str, *, plain_store: bool) -> list[str]:
        out: list[str] = []
        for p in spec.primary_scatters:
            off_e = _slot_off(p.dst_slot)
            base_ptr = (
                f"reinterpret_cast<float*>(dyn_arena + {off_e})"
                f" + static_cast<size_t>(cur_d) * {p.w_sc}ULL"
            )
            if p.n_regs == 1:
                if plain_store:
                    out.append(f"{indent}({base_ptr})[l_lane] = sc_acc_{p.acc_idx};")
                else:
                    out.append(
                        f"{indent}atomicAdd(({base_ptr}) + l_lane, sc_acc_{p.acc_idx});"
                    )
            else:
                if plain_store:
                    out.append(
                        f"{indent}#pragma unroll\n"
                        f"{indent}for (unsigned int _r = 0u; _r < {p.n_regs}u; ++_r) {{\n"
                        f"{indent}  ({base_ptr})[(_r << 5u) + static_cast<unsigned int>(l_lane)] = sc_acc_{p.acc_idx}[_r];\n"
                        f"{indent}}}"
                    )
                else:
                    out.append(
                        f"{indent}#pragma unroll\n"
                        f"{indent}for (unsigned int _r = 0u; _r < {p.n_regs}u; ++_r) {{\n"
                        f"{indent}  atomicAdd(({base_ptr}) + (_r << 5u) + static_cast<unsigned int>(l_lane), sc_acc_{p.acc_idx}[_r]);\n"
                        f"{indent}}}"
                    )
        return out

    def _hoist_decl_lines(indent: str) -> list[str]:
        return [f"{indent}float {hg.var_name} = 0.0f;" for hg in spec.hoisted_gathers]

    def _hoist_load_lines(indent: str) -> list[str]:
        out: list[str] = []
        for hg in spec.hoisted_gathers:
            off_g = _slot_off(hg.src_slot)
            if hg.width == 1:
                idx_e = "static_cast<size_t>(cur_d)"
            else:
                idx_e = (
                    f"static_cast<size_t>(cur_d) * {hg.width}ULL"
                    f" + static_cast<unsigned int>(l_lane)"
                )
            if hg.is_lowp:
                ld_e = (
                    f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_g})"
                    f" + {idx_e}))"
                )
            else:
                ld_e = (
                    f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_g})"
                    f" + {idx_e})"
                )
            if hg.width in (1, 32):
                out.append(f"{indent}{hg.var_name} = {ld_e};")
            else:
                out.append(
                    f"{indent}{hg.var_name} = (l_lane < {hg.width}) ? {ld_e} : 0.0f;"
                )
        return out

    smem_decl = (
        f"  __shared__ float sm_all[kWarpsPerBlk][{smem_f}];\n" if smem_f > 0 else ""
    )
    smem_ptr = (
        "  float* __restrict__ sm_node = sm_all[warp_in_blk];\n" if smem_f > 0 else ""
    )
    map_off = _slot_off(spec.primary_map_slot)
    map_cty = "std::int64_t" if spec.primary_map_dtype == "int64" else "std::int32_t"

    # Indent per-edge declarations and body inside the unified edge loop.
    loop_reg_decls = "\n".join("    " + ln.lstrip() for ln in nl_reg_decls)
    loop_body = "\n".join("    " + ln for ln in body_lines)
    acc_decls = "\n".join(_acc_decl_lines("  "))
    hoist_decls = "\n".join(_hoist_decl_lines("  "))
    hoist_loads_init = "\n".join(_hoist_load_lines("      "))
    hoist_loads_step = "\n".join(_hoist_load_lines("          "))
    flush_atomic_step = "\n".join(_acc_flush_lines("          ", plain_store=False))
    zero_acc_step = "\n".join(_acc_zero_lines("          "))
    flush_plain_end = "\n".join(_acc_flush_lines("    ", plain_store=True))
    flush_atomic_end = "\n".join(_acc_flush_lines("      ", plain_store=False))

    hoist_init_block = (
        f"    if (valid_cur_d && e_beg < e_end) {{\n{hoist_loads_init}\n    }}\n"
        if spec.hoisted_gathers
        else ""
    )
    hoist_reload_block = (
        f"        if (valid_cur_d) {{\n{hoist_loads_step}\n        }}\n"
        if spec.hoisted_gathers
        else ""
    )

    ksrc = f"""
template <bool kExactCsr, int kTileE, int kWarpsPerBlk>
__global__ void __launch_bounds__(32 * kWarpsPerBlk, {spec.min_ctas}) {kname}(
    int64_t n_nodes,
    const int32_t* __restrict__ csr_row_ptr,
    const int32_t* __restrict__ csr_valid,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params},
    int32_t band_n0 = 0,
    int32_t band_n1 = 0,
    int32_t band_e0 = 0) {{
{smem_decl}  constexpr int kNodeW = 32;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int l_lane = threadIdx.x & 31;
  const unsigned node_mask = 0xffffffffu;
  const int64_t warp_gid = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
{hoisted_offs}{smem_ptr}  int64_t e_beg = 0LL;
  int64_t e_end = 0LL;
  int64_t cur_d = -1LL;
  bool valid_cur_d = false;
  bool all_same = true;
  int64_t d_lane = -1LL;
  if constexpr (kExactCsr) {{
    if (csr_valid != nullptr && *csr_valid == 0) return;
    const int64_t _rc_n0 = (band_n1 > band_n0) ? static_cast<int64_t>(band_n0) : 0LL;
    const int64_t _rc_ncnt = (band_n1 > band_n0) ? static_cast<int64_t>(band_n1 - band_n0) : sym{spec.primary_dst_sid};
    if (warp_gid >= _rc_ncnt) return;
    cur_d = _rc_n0 + warp_gid;
    valid_cur_d = true;
    e_beg = static_cast<int64_t>(__ldg(csr_row_ptr + cur_d)) - static_cast<int64_t>(band_e0);
    e_end = static_cast<int64_t>(__ldg(csr_row_ptr + cur_d + 1)) - static_cast<int64_t>(band_e0);
  }} else {{
    if (csr_valid != nullptr && *csr_valid != 0) return;
    if (csr_row_ptr != nullptr && band_n1 > band_n0) {{
      const int64_t _be = static_cast<int64_t>(__ldg(csr_row_ptr + band_n1) - __ldg(csr_row_ptr + band_n0));
      if (_be < n_nodes) n_nodes = (_be > 0LL ? _be : 0LL);
    }}
    e_beg = warp_gid * static_cast<int64_t>(kTileE);
    if (e_beg >= n_nodes) return;
    e_end = e_beg + static_cast<int64_t>(kTileE);
    if (e_end > n_nodes) e_end = n_nodes;
    const int tile_len = static_cast<int>(e_end - e_beg);
    const {map_cty}* __restrict__ map_p = reinterpret_cast<const {map_cty}*>(dyn_arena + {map_off});
    d_lane = (l_lane < tile_len) ? static_cast<int64_t>(__ldg(map_p + static_cast<size_t>(e_beg + l_lane))) : -1LL;
    const int64_t d_first = __shfl_sync(0xffffffffu, d_lane, 0);
    all_same = (__all_sync(0xffffffffu, l_lane >= tile_len || d_lane == d_first))
        && (d_first >= 0LL && d_first < sym{spec.primary_dst_sid});
    if (all_same) {{
      cur_d = d_first;
      valid_cur_d = true;
    }}
  }}
{acc_decls}
{hoist_decls}
  if (all_same) {{
{hoist_init_block}  }}
  for (int64_t node_i = e_beg; node_i < e_end; ++node_i) {{
    if constexpr (!kExactCsr) {{
      if (!all_same) {{
        const int _t_idx = static_cast<int>(node_i - e_beg);
        const int64_t d_next = __shfl_sync(0xffffffffu, d_lane, _t_idx);
        if (d_next != cur_d) {{
          if (valid_cur_d) {{
{flush_atomic_step}
{zero_acc_step}
          }}
          cur_d = d_next;
          valid_cur_d = (cur_d >= 0LL && cur_d < sym{spec.primary_dst_sid});
{hoist_reload_block}        }}
      }}
    }}
{loop_reg_decls}
{loop_body}
  }}
  if constexpr (kExactCsr) {{
{flush_plain_end}
  }} else {{
    if (valid_cur_d) {{
{flush_atomic_end}
    }}
  }}
}}
"""

    def _zero_stmt_for(sc_entries: typing.Sequence[tuple[int, int, int]]) -> str:
        parts: list[str] = []
        for sc_slot, dst_sid, w_sc in sc_entries:
            parts.append(
                f"  {{\n"
                f"    const int64_t dst_cnt = ({w_sc}LL * ctx->sym_extents[{dst_sid}]);\n"
                f"    if (dst_cnt > 0) {{\n"
                f"      cudaMemsetAsync(reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{sc_slot}]), 0, static_cast<size_t>(dst_cnt) * sizeof(float), stream);\n"
                f"    }}\n"
                f"  }}"
            )
        return "\n".join(parts)

    prim_zero_entries = [
        (p.dst_slot, spec.primary_dst_sid, p.w_sc) for p in spec.primary_scatters
    ]
    sec_zero_entries = [
        (dyn_slot_id[sc_s], dst_sid, w_sc)
        for _, sc_s, _, dst_sid, w_sc in spec.secondary_scatters
        if sc_s in dyn_slot_id
    ]
    all_zero_stmt = _zero_stmt_for([*prim_zero_entries, *sec_zero_entries])
    sec_zero_stmt = _zero_stmt_for(sec_zero_entries)
    prim_zero_stmt = _zero_stmt_for(prim_zero_entries)

    tile_e = spec.tile_e
    wpb = spec.warps_per_blk
    threads = wpb * 32

    def _tile_dispatch_code(
        csr_valid_expr: str,
        ind: str,
        *,
        rptr_expr: str = "nullptr",
        band_tail: str = "",
    ) -> str:
        """Emit saturation-aware kTileE dispatch for wide GPUs.

        When ``secondary_scatters`` is non-empty, each edge still issues
        unsorted global ``atomicAdd`` calls on secondary maps, so cap ``kTileE``
        at 4 to preserve 4x higher warp concurrency for atomic latency hiding
        while still achieving 4x register-accumulated atomic reduction on the
        primary map with zero ``__syncthreads()``.
        """
        tpb16 = 16 * wpb
        tpb8 = 8 * wpb
        tpb4 = 4 * wpb
        if spec.secondary_scatters:
            return (
                f"{ind}const int blocks = static_cast<int>((n_nodes + {tpb4 - 1}LL) / {tpb4}LL);\n"
                f"{ind}{kname}<false, 4, {wpb}><<<blocks, {threads}, 0, stream>>>("
                f"n_nodes, {rptr_expr}, {csr_valid_expr}, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args}{band_tail});"
            )
        return (
            f"{ind}const int64_t _rc_tw = static_cast<int64_t>(ctx->sm_count) * 16LL;\n"
            f"{ind}if (n_nodes >= _rc_tw * 16LL) {{\n"
            f"{ind}  const int blocks = static_cast<int>((n_nodes + {tpb16 - 1}LL) / {tpb16}LL);\n"
            f"{ind}  {kname}<false, 16, {wpb}><<<blocks, {threads}, 0, stream>>>("
            f"n_nodes, {rptr_expr}, {csr_valid_expr}, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args}{band_tail});\n"
            f"{ind}}} else if (n_nodes >= _rc_tw * 8LL) {{\n"
            f"{ind}  const int blocks = static_cast<int>((n_nodes + {tpb8 - 1}LL) / {tpb8}LL);\n"
            f"{ind}  {kname}<false, 8, {wpb}><<<blocks, {threads}, 0, stream>>>("
            f"n_nodes, {rptr_expr}, {csr_valid_expr}, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args}{band_tail});\n"
            f"{ind}}} else {{\n"
            f"{ind}  const int blocks = static_cast<int>((n_nodes + {tpb4 - 1}LL) / {tpb4}LL);\n"
            f"{ind}  {kname}<false, 4, {wpb}><<<blocks, {threads}, 0, stream>>>("
            f"n_nodes, {rptr_expr}, {csr_valid_expr}, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args}{band_tail});\n"
            f"{ind}}}"
        )

    tile_launch_core = _tile_dispatch_code("nullptr", "      ")
    mode2_tile_core = _tile_dispatch_code(
        "nullptr", "      ", rptr_expr="_d_rptr_rb", band_tail=", _n0, _n1, 0"
    )

    chunk_launch_stmt = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
{tile_launch_core}
    }}
  }}"""
    mode2_chunk_launch_stmt = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
{mode2_tile_core}
    }}
  }}"""

    allow_exact_csr = spec.can_use_auto_csr and (not used_direct_atomic_on_primary)
    if allow_exact_csr:
        auto_zero_prim_lines = [
            f"        {{\n"
            f"          const int64_t dst_cnt = ({p.w_sc}LL * ctx->sym_extents[{spec.primary_dst_sid}]);\n"
            f"          if (dst_cnt > 0) {{\n"
            f"            {prefix}auto_csr_zero_if_invalid_f32<<<std::min<int>(static_cast<int>((dst_cnt + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)), 256, 0, stream>>>("
            f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{p.dst_slot}]), dst_cnt, d_rval_csr);\n"
            f"          }}\n"
            f"        }}"
            for p in spec.primary_scatters
        ]
        auto_zero_prim_code = "\n".join(auto_zero_prim_lines)
        fb_dispatch = _tile_dispatch_code("d_rval_csr", "        ")
        min_exact_nodes_cond = (
            f"std::max<int64_t>({budget.min_exact_csr_nodes_mixed}LL, "
            f"static_cast<int64_t>(ctx->sm_count) * 16LL)"
            if spec.secondary_scatters
            else f"std::max<int64_t>({budget.min_exact_csr_nodes}LL, "
            f"static_cast<int64_t>(ctx->sm_count) * 2LL)"
        )
        # External CSR bindings with dynamic active-edge filtering or aligned
        # band gaps do not cover padded trailing/gap edges in ``[0, n_nodes)``.
        # When the region also writes edge-axis outputs, skipping those padded
        # indices leaves stale/aliased dynamic_arena bytes (including NaN bit
        # patterns from prior evaluations) for downstream edge consumers.
        # Scatter-only regions still fall back when ``d_row_counts != nullptr``
        # because ``kExactCsr`` scans ``[row_ptr[r], row_ptr[r+1])`` without
        # per-row counts.
        ext_csr_incomplete_cond = (
            "(ctx->csr.row_ptr_is_dynamic != 0 || ctx->csr.d_row_counts != nullptr)"
            if spec.has_non_scatter_edge_outputs
            else "(ctx->csr.d_row_counts != nullptr)"
        )
        full_launch_stmt = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    const int64_t n_dst = ctx->sym_extents[{spec.primary_dst_sid}];
    const int32_t n_csr_nodes = static_cast<int32_t>(n_dst);
    const bool has_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_csr_nodes);
    const bool ext_csr_incomplete = has_ext_csr && {ext_csr_incomplete_cond};
    if (n_nodes <= 0) {{
{all_zero_stmt}
    }} else if (n_dst >= {min_exact_nodes_cond} && n_nodes <= n_dst * {budget.max_exact_csr_avg_deg}LL && !ext_csr_incomplete) {{
{sec_zero_stmt}
      const int32_t* d_rptr_csr = has_ext_csr
          ? ctx->csr.d_row_ptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
      const int32_t* d_rval_csr = has_ext_csr
          ? nullptr
          : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
      const int csr_blks = static_cast<int>((n_dst + {wpb - 1}LL) / {wpb}LL);
      {kname}<true, {tile_e}, {wpb}><<<csr_blks, {threads}, 0, stream>>>(n_nodes, d_rptr_csr, d_rval_csr, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      if (!has_ext_csr) {{
{auto_zero_prim_code}
{fb_dispatch}
      }}
    }} else {{
{prim_zero_stmt}
{sec_zero_stmt}
{tile_launch_core}
    }}
  }}"""
    else:
        full_launch_stmt = f"""  {{
{all_zero_stmt}
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
{tile_launch_core}
    }}
  }}"""

    mode1_skips_pre_zero = bool(allow_exact_csr and not spec.secondary_scatters)
    if mode1_skips_pre_zero:
        band_prim_zero_parts = [
            f"        {{\n"
            f"          const int64_t _bz_cnt = static_cast<int64_t>(_n1 - _n0) * {p.w_sc}LL;\n"
            f"          if (_bz_cnt > 0) {{\n"
            f"            cudaMemsetAsync(reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{p.dst_slot}]) + static_cast<size_t>(_n0) * {p.w_sc}ULL, 0, static_cast<size_t>(_bz_cnt) * sizeof(float), stream);\n"
            f"          }}\n"
            f"        }}"
            for p in spec.primary_scatters
        ]
        band_prim_zero_code = "\n".join(band_prim_zero_parts)
        mode1_band_launch_stmt = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    const int64_t n_band_dst = static_cast<int64_t>(_n1 - _n0);
    const bool ext_csr_incomplete = _has_ext_csr_rb && {ext_csr_incomplete_cond};
    if (n_band_dst > 0 && !ext_csr_incomplete) {{
      const int csr_blks = static_cast<int>((n_band_dst + {wpb - 1}LL) / {wpb}LL);
      {kname}<true, {tile_e}, {wpb}><<<csr_blks, {threads}, 0, stream>>>(n_nodes, _d_rptr_rb, nullptr, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args}, _n0, _n1, static_cast<int32_t>(_s0));
    }} else {{
{band_prim_zero_code}
      if (n_nodes > 0) {{
{tile_launch_core}
      }}
    }}
  }}"""
    else:
        mode1_band_launch_stmt = chunk_launch_stmt

    return (
        ksrc,
        full_launch_stmt,
        all_zero_stmt,
        chunk_launch_stmt,
        mode1_band_launch_stmt,
        mode2_chunk_launch_stmt,
        mode1_skips_pre_zero,
    )
