"""NodeLocal SMEM liveness relief, occupancy budgeting, batched warp reductions,
and coalesced multi-row CTA scatter lowering for dynamic CUDA kernels.

This module provides model-agnostic, target-derived optimizations for fused
``NodeLocal`` kernels:

1. **Target-derived occupancy & staging budgets** (:class:`NodeLocalOccupancyBudget`):
   Computes achievable resident warps/SM directly from :class:`CudaTargetInfo`
   and chooses ``nodes_per_blk`` and operand-staging limits so staging never
   pushes a kernel across a CTA occupancy cliff.
2. **Live-pressure-aware step scheduling** (:func:`schedule_nodelocal_steps`):
   Reorders independent intra-region DAG steps (strictly respecting data
   dependencies, inline-GEMM barriers, and scatter epilogues) so consumers that
   kill live wide buffers run before producers that allocate new ones.
3. **Zero-SMEM row-load virtualization** (:func:`plan_nodelocal_virtual_rows`):
   - *Broadcast-scale virtualization*: eliminates materialized
     ``multiply(broadcast(Y), W_static)`` expansions by hoisting the compact
     per-lane static weights into 2–4 registers and evaluating ``Y * W`` lazily
     at consumption sites.
   - *Occupancy-driven wide gather-add rematerialization*: eliminates wide
     ``(R, 32)`` ``gather`` / ``add(gather, gather)`` SMEM staging buffers when
     they have zero SMEM reuse (single consumer) or when dropping them strictly
     increases achievable SM warp occupancy.
4. **16-way warp-batch butterfly & coalesced stores**
   (:func:`emit_opt_warp_sampled_contract`, :func:`emit_batched_nt_einsum_k32`):
   Packs up to 16 inner-K dot products into a single warp butterfly reduction
   (``~1.0`` shuffle per output) and emits coalesced 16/32-lane stores (via
   register coalescing or dead-SMEM staging) instead of divergent single-lane
   stores.
5. **Batched multi-row CTA scatter reduction**
   (:func:`emit_batched_direct_sparse_scatter`):
   Groups output rows of direct-sparse scatter-epilogue contractions into
   register chunks and reduces all rows of a chunk across the CTA in parallel
   with a single ``__syncthreads()`` pair instead of serializing one row at a
   time on warp 0.
"""

from __future__ import annotations

import dataclasses
import typing

from ....ir.dynamic_symbolic import SymDim, _sym_product

if typing.TYPE_CHECKING:
    from ....common.cuda_target import CudaTargetInfo


@dataclasses.dataclass(frozen=True)
class NodeLocalOccupancyBudget:
    """Target-derived SMEM, register, and warp-occupancy model for NodeLocal CTAs."""

    smem_per_sm: int
    max_static_smem: int
    regs_per_sm: int
    max_blocks_per_sm: int
    max_threads_per_sm: int
    warp_size: int
    compute_capability: tuple[int, int]

    @classmethod
    def from_target(cls, target: CudaTargetInfo) -> NodeLocalOccupancyBudget:
        """Build occupancy limits directly from :class:`CudaTargetInfo`."""
        smem_sm = max(16384, int(getattr(target, "shared_memory_per_sm", 102400)))
        smem_blk = min(
            48128, max(16384, int(getattr(target, "shared_memory_per_block", 49152)))
        )
        regs_sm = max(16384, int(getattr(target, "registers_per_sm", 65536)))
        max_blk = max(1, int(getattr(target, "maximum_blocks_per_sm", 16)))
        max_thr = max(256, int(getattr(target, "maximum_threads_per_sm", 1536)))
        warp_sz = max(32, int(getattr(target, "warp_size", 32)))
        cc = (
            int(getattr(target, "compute_capability_major", 8)),
            int(getattr(target, "compute_capability_minor", 0)),
        )
        return cls(
            smem_per_sm=smem_sm,
            max_static_smem=smem_blk,
            regs_per_sm=regs_sm,
            max_blocks_per_sm=max_blk,
            max_threads_per_sm=max_thr,
            warp_size=warp_sz,
            compute_capability=cc,
        )

    def ctas_per_sm(
        self,
        smem_floats: int,
        nodes_per_blk: int,
        *,
        node_w: int = 32,
        extra_smem_per_node: int = 0,
        extra_smem_fixed: int = 0,
        est_regs_per_thread: int = 64,
        cta_smem_overhead: int = 1024,
    ) -> int:
        """Return resident CTAs/SM for the given SMEM and block geometry.

        Accounts for driver/compiler static SMEM reservation and 256-byte
        allocation granularity via ``cta_smem_overhead`` so staging decisions
        do not accidentally cross a CTA occupancy cliff.
        """
        threads_blk = nodes_per_blk * node_w
        raw_smem = (
            nodes_per_blk * (max(0, smem_floats) * 4 + extra_smem_per_node)
            + extra_smem_fixed
        )
        cta_smem = ((raw_smem + cta_smem_overhead + 255) & ~255) if raw_smem > 0 else 0
        if cta_smem > self.max_static_smem or threads_blk <= 0:
            return 0
        by_smem = (
            self.smem_per_sm // max(1, cta_smem)
            if cta_smem > 0
            else self.max_blocks_per_sm
        )
        by_reg = self.regs_per_sm // max(1, est_regs_per_thread * threads_blk)
        by_thr = self.max_threads_per_sm // threads_blk
        return max(0, min(self.max_blocks_per_sm, by_smem, by_reg, by_thr))

    def warps_per_sm(
        self,
        smem_floats: int,
        nodes_per_blk: int,
        *,
        node_w: int = 32,
        extra_smem_per_node: int = 0,
        extra_smem_fixed: int = 0,
        est_regs_per_thread: int = 64,
    ) -> int:
        """Return achievable resident warps/SM."""
        ctas = self.ctas_per_sm(
            smem_floats,
            nodes_per_blk,
            node_w=node_w,
            extra_smem_per_node=extra_smem_per_node,
            extra_smem_fixed=extra_smem_fixed,
            est_regs_per_thread=est_regs_per_thread,
        )
        warps_blk = (nodes_per_blk * node_w + self.warp_size - 1) // self.warp_size
        return ctas * warps_blk

    def best_w32_nodes_per_blk(
        self,
        smem_floats: int,
        *,
        extra_smem_per_node: int = 0,
        extra_smem_fixed: int = 0,
        est_regs_per_thread: int = 64,
    ) -> tuple[int, int]:
        """Select ``(nodes_per_blk, warps_per_sm)`` maximizing SM occupancy for ``kNodeW=32``.

        Evaluates ``nodes_per_blk in (8, 4)`` first (preferring ``8`` on ties to
        amortize CTA scatter reductions and keep CTA count moderate). Only drops
        to ``2`` warps/CTA when ``4`` warps/CTA cannot fit in ``max_static_smem``
        or achieves fewer than 12 resident warps/SM.
        """
        w8 = self.warps_per_sm(
            smem_floats,
            8,
            node_w=32,
            extra_smem_per_node=extra_smem_per_node,
            extra_smem_fixed=extra_smem_fixed,
            est_regs_per_thread=est_regs_per_thread,
        )
        w4 = self.warps_per_sm(
            smem_floats,
            4,
            node_w=32,
            extra_smem_per_node=extra_smem_per_node,
            extra_smem_fixed=extra_smem_fixed,
            est_regs_per_thread=est_regs_per_thread,
        )
        if w8 >= w4 and w8 > 0:
            best_npb, best_warps = 8, w8
        elif w4 > 0:
            best_npb, best_warps = 4, w4
        else:
            best_npb, best_warps = 2, 0
        if best_warps < 12:
            w2 = self.warps_per_sm(
                smem_floats,
                2,
                node_w=32,
                extra_smem_per_node=extra_smem_per_node,
                extra_smem_fixed=extra_smem_fixed,
                est_regs_per_thread=est_regs_per_thread,
            )
            if w2 > best_warps:
                best_npb, best_warps = 2, w2
        return best_npb, max(0, best_warps)

    def occupancy_preserving_stage_limit(
        self,
        smem_floats: int,
        nodes_per_blk: int,
        *,
        node_w: int = 32,
        extra_smem_per_node: int = 0,
        extra_smem_fixed: int = 0,
        est_regs_per_thread: int = 64,
        cta_smem_overhead: int = 1024,
    ) -> int:
        """Maximum ``nodes_per_blk * smem_f * 4`` bytes allowed for operand staging
        without dropping a single resident CTA/SM below the pre-staging tier."""
        cur_ctas = self.ctas_per_sm(
            smem_floats,
            nodes_per_blk,
            node_w=node_w,
            extra_smem_per_node=extra_smem_per_node,
            extra_smem_fixed=extra_smem_fixed,
            est_regs_per_thread=est_regs_per_thread,
            cta_smem_overhead=cta_smem_overhead,
        )
        if cur_ctas <= 0:
            return max(0, nodes_per_blk * smem_floats * 4)
        cta_cap = min(self.max_static_smem, self.smem_per_sm // cur_ctas)
        avail = (
            cta_cap
            - cta_smem_overhead
            - 256
            - extra_smem_fixed
            - nodes_per_blk * extra_smem_per_node
        )
        return max(nodes_per_blk * smem_floats * 4, avail)


def schedule_nodelocal_steps(
    active_eval_steps: typing.Sequence[int],
    *,
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    smem_offsets: typing.Mapping[int, int],
    smem_inlines: typing.AbstractSet[int],
    smem_aliases: typing.AbstractSet[int],
    alias_target_map: typing.Mapping[int, int],
    step_dep_overrides: typing.Mapping[int, tuple[int, ...]],
    barrier_steps: typing.AbstractSet[int],
) -> list[int]:
    """Live-pressure-aware topological scheduler for a NodeLocal region.

    Reorders independent DAG steps between ``barrier_steps`` (such as inline
    GEMM steps or scatter-epilogue sinks) so consumers that free live wide
    intermediates execute before producers that allocate new wide buffers.
    Always produces a valid topological order preserving all data dependencies.
    """
    n = len(active_eval_steps)
    if n <= 2:
        return list(active_eval_steps)

    orig_pos = {s: idx for idx, s in enumerate(active_eval_steps)}
    step_set = set(active_eval_steps)

    # Collect direct active-step dependencies (transitively through virtuals,
    # inlined steps, and SMEM aliases).
    deps: dict[int, set[int]] = {s: set() for s in active_eval_steps}
    users: dict[int, set[int]] = {s: set() for s in active_eval_steps}
    for s in active_eval_steps:
        stack: list[int] = [s]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            raw_chs = (
                (alias_target_map[cur],)
                if cur in alias_target_map
                else step_dep_overrides.get(cur, plan.steps[cur].inputs)
            )
            for ch in raw_chs:
                if ch in step_set and ch != s:
                    deps[s].add(ch)
                    users[ch].add(s)
                elif plan.steps[ch].virtual or ch in smem_inlines or ch in smem_aliases:
                    stack.append(ch)

    # Partition into segments separated by barrier steps so inline GEMM and
    # scatter-epilogue positions never move relative to surrounding work.
    bar_positions = [
        idx for idx, s in enumerate(active_eval_steps) if s in barrier_steps
    ]
    # Enforce segment ordering by adding synthetic barrier dependencies.
    if bar_positions:
        prev_cut = 0
        for b_idx in bar_positions:
            b_step = active_eval_steps[b_idx]
            for j in range(prev_cut, b_idx):
                sj = active_eval_steps[j]
                if sj not in deps[b_step]:
                    deps[b_step].add(sj)
                    users[sj].add(b_step)
            for j in range(b_idx + 1, n):
                sj = active_eval_steps[j]
                if b_step not in deps[sj]:
                    deps[sj].add(b_step)
                    users[b_step].add(sj)
            prev_cut = b_idx + 1

    # Width in floats for steps that occupy SMEM/register live state.
    alloc_w: dict[int, int] = {}
    for s in active_eval_steps:
        if s in smem_offsets:
            alloc_w[s] = int(_sym_product(sym_shapes[s]).factor)
        else:
            alloc_w[s] = 0

    indeg = {s: len(deps[s]) for s in active_eval_steps}
    rem_users = {s: len(users[s]) for s in active_eval_steps}
    ready = [s for s in active_eval_steps if indeg[s] == 0]
    scheduled: list[int] = []

    while ready:
        # Score each ready step by (net_freed_floats, prefers_zero_alloc, -orig_pos).
        best_s = ready[0]
        best_key: tuple[int, int, int] | None = None
        for cand in ready:
            freed = sum(
                alloc_w[d] for d in deps[cand] if rem_users[d] == 1 and alloc_w[d] > 0
            )
            net_freed = freed - alloc_w[cand]
            zero_alloc_bonus = 1 if alloc_w[cand] == 0 else 0
            key = (net_freed, zero_alloc_bonus, -orig_pos[cand])
            if best_key is None or key > best_key:
                best_key = key
                best_s = cand
        ready.remove(best_s)
        scheduled.append(best_s)
        for d in deps[best_s]:
            rem_users[d] -= 1
        for u in users[best_s]:
            indeg[u] -= 1
            if indeg[u] == 0:
                ready.append(u)

    if len(scheduled) != n:
        return list(active_eval_steps)
    return scheduled


@dataclasses.dataclass(frozen=True)
class BroadcastScaleVirtual:
    """Zero-SMEM virtualization of ``Z = multiply(broadcast(Y), W_static)``.

    Represents an internal ``(S, R_out, 32)`` tensor formed by repeating each
    row of ``Y`` (shape ``(S, R_y, 32)``) ``k_rep`` times and scaling by a
    static ``(k_rep, 32)`` (or ``(1, 32)``) weight table.
    """

    step: int
    src_y_step: int
    w_static_step: int
    r_out: int
    r_y: int
    k_rep: int
    interleaved: bool  # True: row_y = r // k_rep, kw = r % k_rep; False: row_y = r % r_y, kw = r // r_y
    w_single_row: bool  # True if W has width 32 (broadcast across k_rep)
    var_prefix: str


@dataclasses.dataclass(frozen=True)
class GatherAddVirtual:
    """Zero-SMEM rematerialization of wide ``(S, R, 32)`` gather or gather+gather."""

    step: int
    r_rows: int
    # Each term is (table_step, idx_step, table_axis0_is_row, n_rows_table, sym_id_for_table)
    terms: tuple[tuple[int, int, bool, int, int], ...]
    consumed_inline_steps: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class WeightedFoldConsumer:
    """Zero-SMEM epilogue fusion of ``reduce_sum(multiply(X, W_static))`` into a
    single-use direct-sparse ``einsum`` producer ``X`` of shape ``(S, R_out*K, 32)``.

    Represents the forward dual of :class:`BroadcastScaleVirtual`: folds ``K``
    consecutive output rows of ``X`` directly in registers with hoisted static
    weights ``W_static`` of shape ``(K, 32)`` (or ``(1, 32)``), eliminating the
    entire intermediate ``(R_out * K, 32)`` SMEM buffer and ``__syncwarp``.
    """

    fold_step: int
    src_einsum_step: int
    w_static_step: int
    r_out: int
    k_fold: int
    w_single_row: bool
    var_prefix: str


def match_weighted_fold_consumer(
    *,
    fold_step: int,
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    reg_sym: str,
    active_set: typing.AbstractSet[int],
    static_offsets: typing.Mapping[int, int],
    mutable_static_steps: typing.AbstractSet[int],
    smem_inlines: typing.AbstractSet[int],
) -> WeightedFoldConsumer | None:
    """Match ``fold_step = reduce_sum(multiply(reshape(X, (..., R_out, K, 32)), W_static), axis=K)``.

    Only matches when ``X`` is an active ``einsum`` step of shape ``(reg_sym, R_out * K, 32)``
    with ``K in (2, 3, 4)`` and ``W_static`` is a read-only static float32 table of width
    ``32`` or ``K * 32``.
    """
    st_f = plan.steps[fold_step]
    if st_f.node.op != "reduce" or len(st_f.inputs) != 1:
        return None
    if st_f.node.attrs.get("kind", "sum") != "sum":
        return None
    if st_f.node.spec.dtype != "float32":
        return None
    red_axes = tuple(int(a) for a in st_f.node.attrs.get("axes", ()))
    if len(red_axes) != 1:
        return None
    sh_f = sym_shapes[fold_step]
    f_dyn_ax = _leading_unit_sym_axis(sh_f, reg_sym)
    if (
        f_dyn_ax is None
        or not all(d.is_static for d in sh_f[f_dyn_ax + 1 :])
        or not sh_f[-1].is_static
        or int(sh_f[-1].factor) != 32
    ):
        return None
    w_out = int(_sym_product(sh_f).factor)
    if w_out < 64 or (w_out % 32) != 0:
        return None
    r_out = w_out // 32

    mul_s = st_f.inputs[0]
    if not (plan.steps[mul_s].virtual or mul_s in smem_inlines):
        return None
    st_m = plan.steps[mul_s]
    if st_m.node.op != "multiply" or len(st_m.inputs) != 2:
        return None
    sh_m = sym_shapes[mul_s]
    m_dyn_ax = _leading_unit_sym_axis(sh_m, reg_sym)
    red_ax = red_axes[0]
    if (
        m_dyn_ax is None
        or red_ax <= m_dyn_ax
        or red_ax >= len(sh_m) - 1
        or not all(d.is_static for d in sh_m[m_dyn_ax + 1 :])
        or not sh_m[-1].is_static
        or int(sh_m[-1].factor) != 32
    ):
        return None
    k_fold = int(sh_m[red_ax].factor)
    if k_fold not in (2, 3, 4):
        return None
    # Require `red_ax` to be immediately before the trailing 32-channel axis
    # (ignoring unit-1 axes) so each output row `r_o` folds contiguous source rows
    # `[r_o * k_fold + 0, ..., r_o * k_fold + k_fold - 1]`.
    if any(int(sh_m[ax].factor) != 1 for ax in range(red_ax + 1, len(sh_m) - 1)):
        return None
    if int(_sym_product(sh_m).factor) != r_out * k_fold * 32:
        return None

    for x_cand, w_cand in (
        (st_m.inputs[0], st_m.inputs[1]),
        (st_m.inputs[1], st_m.inputs[0]),
    ):
        x_root, _ = _unwrap_pure_view(plan, x_cand, sym_shapes)
        w_root, w_chain = _unwrap_pure_view(plan, w_cand, sym_shapes)
        if x_root not in active_set:
            continue
        if plan.steps[x_root].node.op != "einsum":
            continue
        if plan.steps[x_root].node.spec.dtype != "float32":
            continue
        sh_x = sym_shapes[x_root]
        if not (
            len(sh_x) == 3
            and sh_x[0] == SymDim(reg_sym, 1)
            and sh_x[1].is_static
            and int(sh_x[1].factor) == r_out * k_fold
            and sh_x[2].is_static
            and int(sh_x[2].factor) == 32
        ):
            continue
        # Ensure x_cand does not broadcast (only reshape/stop_gradient/order-preserving transpose).
        x_cur = x_cand
        x_ok = True
        while x_cur != x_root:
            if plan.steps[x_cur].node.op == "broadcast":
                x_ok = False
                break
            x_cur = plan.steps[x_cur].inputs[0]
        if not x_ok:
            continue
        if w_root not in static_offsets or w_root in mutable_static_steps:
            continue
        if plan.steps[w_root].node.spec.dtype != "float32":
            continue
        sh_w = sym_shapes[w_root]
        if not all(d.is_static for d in sh_w):
            continue
        w_elems = int(_sym_product(sh_w).factor)
        if w_elems not in (32, k_fold * 32):
            continue
        w_single = w_elems == 32
        # Verify the weight broadcast maps its k_fold axis onto `red_ax` and
        # preserves the trailing 32-channel lane alignment.
        w_bcasts = [c for c in w_chain if plan.steps[c].node.op == "broadcast"]
        if not w_bcasts:
            continue
        wb_st = plan.steps[w_bcasts[0]]
        wb_in_sh = sym_shapes[wb_st.inputs[0]]
        wb_out_sh = sym_shapes[w_bcasts[0]]
        wb_axes = tuple(int(a) for a in wb_st.node.attrs.get("axes", ()))
        if (
            len(wb_in_sh) != len(wb_axes)
            or list(wb_axes) != sorted(wb_axes)
            or wb_axes[-1] != len(wb_out_sh) - 1
            or not wb_out_sh[-1].is_static
            or int(wb_out_sh[-1].factor) != 32
            or not wb_in_sh[-1].is_static
            or int(wb_in_sh[-1].factor) != 32
        ):
            continue
        if not w_single:
            wb_nu = [
                wb_axes[i]
                for i in range(len(wb_axes) - 1)
                if wb_in_sh[i].is_static and int(wb_in_sh[i].factor) > 1
            ]
            if not wb_nu:
                continue
            wk_prod = 1
            for ax in wb_nu:
                wk_prod *= int(wb_out_sh[ax].factor)
            if wk_prod != k_fold:
                continue
            if any(
                int(wb_out_sh[ax].factor) != 1
                for ax in range(max(wb_nu) + 1, len(wb_out_sh) - 1)
            ):
                continue
        return WeightedFoldConsumer(
            fold_step=fold_step,
            src_einsum_step=x_root,
            w_static_step=w_root,
            r_out=r_out,
            k_fold=k_fold,
            w_single_row=w_single,
            var_prefix=f"nl_wfold_s{fold_step}",
        )
    return None


def _leading_unit_sym_axis(shape: tuple[SymDim, ...], reg_sym: str) -> int | None:
    """Return the index of ``SymDim(reg_sym, 1)`` if preceded only by static-1 dims."""
    for ax, dim in enumerate(shape):
        if dim == SymDim(reg_sym, 1):
            return ax
        if not (dim.is_static and int(dim.factor) == 1):
            return None
    return None


def _is_order_preserving_tr(in_sh: tuple[SymDim, ...], axes: tuple[int, ...]) -> bool:
    """Return True if transpose ``axes`` preserves the relative order of all non-unit dims."""
    if len(axes) != len(in_sh):
        return False
    non_unit_out = [
        ax for ax in axes if not (in_sh[ax].is_static and int(in_sh[ax].factor) == 1)
    ]
    return non_unit_out == sorted(non_unit_out)


def _unwrap_pure_view(
    plan: typing.Any,
    step_i: int,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
) -> tuple[int, list[int]]:
    """Walk single-input ``reshape`` / ``stop_gradient`` / ``broadcast`` / order-preserving ``transpose`` chain.

    Returns ``(root_step, chain_from_step_to_root_excluding_root)``.
    """
    cur = step_i
    chain: list[int] = []
    while True:
        st = plan.steps[cur]
        op = st.node.op
        if op in ("reshape", "stop_gradient", "broadcast") and len(st.inputs) == 1:
            chain.append(cur)
            cur = st.inputs[0]
            continue
        if op == "transpose" and len(st.inputs) == 1:
            axes = tuple(int(a) for a in st.node.attrs.get("axes", ()))
            if _is_order_preserving_tr(sym_shapes[st.inputs[0]], axes):
                chain.append(cur)
                cur = st.inputs[0]
                continue
        break
    return cur, chain


def _match_broadcast_scale_mapping(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    reg_sym: str,
    y_in: int,
    w_in: int,
    out_step: int,
    active_set: typing.AbstractSet[int],
    static_offsets: typing.Mapping[int, int],
    mutable_static_steps: typing.AbstractSet[int],
) -> BroadcastScaleVirtual | None:
    """Check if ``out_step = multiply(y_in, w_in)`` is a static-weight broadcast scale."""
    sh_out = sym_shapes[out_step]
    out_dyn_ax = _leading_unit_sym_axis(sh_out, reg_sym)
    if out_dyn_ax is None or not all(d.is_static for d in sh_out[out_dyn_ax + 1 :]):
        return None
    w_out = int(_sym_product(sh_out).factor)
    if w_out < 256 or (w_out % 32) != 0:
        return None
    r_out = w_out // 32

    y_root, y_chain = _unwrap_pure_view(plan, y_in, sym_shapes)
    w_root, w_chain = _unwrap_pure_view(plan, w_in, sym_shapes)
    if y_root not in active_set:
        return None
    if plan.steps[y_root].node.spec.dtype != "float32":
        return None
    if w_root not in static_offsets or w_root in mutable_static_steps:
        return None
    if plan.steps[w_root].node.spec.dtype != "float32":
        return None

    sh_y = sym_shapes[y_root]
    y_dyn_ax = _leading_unit_sym_axis(sh_y, reg_sym)
    if y_dyn_ax is None or not all(d.is_static for d in sh_y[y_dyn_ax + 1 :]):
        return None
    w_y = int(_sym_product(sh_y).factor)
    if w_y < 32 or (w_y % 32) != 0:
        return None
    r_y = w_y // 32
    if r_out <= r_y or (r_out % r_y) != 0:
        return None
    k_rep = r_out // r_y
    if k_rep not in (2, 3, 4):
        return None

    # Verify static weight shape: must be width 32 (single row) or k_rep * 32.
    sh_w = sym_shapes[w_root]
    if not all(d.is_static for d in sh_w):
        return None
    w_static_elems = int(_sym_product(sh_w).factor)
    if w_static_elems not in (32, k_rep * 32):
        return None
    w_single = w_static_elems == 32

    if not sh_out[-1].is_static or int(sh_out[-1].factor) != 32:
        return None

    # Find the broadcast step in y_chain and confirm trailing inner-32 alignment
    # is preserved and `k_rep` sits either directly between `r_y` and `32`
    # (interleaved: `(..., S, r_y, k_rep, 32)`) or before `r_y` (tiled: `(..., S, k_rep, r_y, 32)`).
    y_bcast_steps = [c for c in y_chain if plan.steps[c].node.op == "broadcast"]
    if len(y_bcast_steps) != 1:
        return None
    yb_step = y_bcast_steps[0]
    yb_in = plan.steps[yb_step].inputs[0]
    yb_in_sh = sym_shapes[yb_in]
    yb_out_sh = sym_shapes[yb_step]
    yb_axes = tuple(int(a) for a in plan.steps[yb_step].node.attrs.get("axes", ()))
    if len(yb_in_sh) != len(yb_axes):
        return None
    yb_dyn_ax = _leading_unit_sym_axis(yb_out_sh, reg_sym)
    if (
        yb_dyn_ax is None
        or not yb_out_sh[-1].is_static
        or int(yb_out_sh[-1].factor) != 32
    ):
        return None
    if int(_sym_product(yb_out_sh).factor) != w_out:
        return None
    if (
        list(yb_axes) != sorted(yb_axes)
        or yb_dyn_ax not in yb_axes
        or yb_axes[-1] != len(yb_out_sh) - 1
    ):
        return None
    yb_ax_set = set(yb_axes)
    # Collect non-unit static axes in yb_out_sh[yb_dyn_ax+1:-1] categorized as Y-axis vs broadcast-axis.
    mid_tags: list[tuple[str, int]] = []
    for ax in range(yb_dyn_ax + 1, len(yb_out_sh) - 1):
        ext = int(yb_out_sh[ax].factor)
        if ext == 1:
            continue
        if ax in yb_ax_set:
            in_ax = yb_axes.index(ax)
            in_ext = int(yb_in_sh[in_ax].factor)
            if in_ext == ext:
                mid_tags.append(("Y", ext))
            elif in_ext == 1:
                mid_tags.append(("B", ext))
            else:
                return None
        else:
            mid_tags.append(("B", ext))
    # Collapse adjacent identical tags.
    collapsed: list[tuple[str, int]] = []
    for tag, ext in mid_tags:
        if collapsed and collapsed[-1][0] == tag:
            collapsed[-1] = (tag, collapsed[-1][1] * ext)
        else:
            collapsed.append((tag, ext))
    if collapsed == [("Y", r_y), ("B", k_rep)]:
        interleaved = True
    elif collapsed == [("B", k_rep), ("Y", r_y)]:
        interleaved = False
    else:
        return None

    # Confirm the weight broadcast places its k_rep axis on the exact same "B"
    # position (when not w_single) and keeps inner-32 aligned!
    w_bcast_steps = [c for c in w_chain if plan.steps[c].node.op == "broadcast"]
    if not w_bcast_steps:
        return None
    wb_step = w_bcast_steps[0]
    wb_in = plan.steps[wb_step].inputs[0]
    wb_in_sh = sym_shapes[wb_in]
    wb_out_sh = sym_shapes[wb_step]
    wb_axes = tuple(int(a) for a in plan.steps[wb_step].node.attrs.get("axes", ()))
    if len(wb_in_sh) != len(wb_axes):
        return None
    if list(wb_axes) != sorted(wb_axes) or wb_axes[-1] != len(wb_out_sh) - 1:
        return None
    if not wb_out_sh[-1].is_static or int(wb_out_sh[-1].factor) != 32:
        return None
    if not wb_in_sh[-1].is_static or int(wb_in_sh[-1].factor) != 32:
        return None
    if not w_single:
        # Verify the k_rep dimension in W aligns with the exact broadcast axis of Y!
        wb_nonunit_out_axes = [
            wb_axes[i]
            for i in range(len(wb_axes) - 1)
            if wb_in_sh[i].is_static and int(wb_in_sh[i].factor) > 1
        ]
        # Verify product before/after the weight's k_rep axis matches Y's broadcast layout.
        if not wb_nonunit_out_axes:
            return None
        w_k_prod = 1
        for ax in wb_nonunit_out_axes:
            w_k_prod *= int(wb_out_sh[ax].factor)
        if w_k_prod != k_rep:
            return None
        # Check stride after the weight's k_rep axes (in rows of 32).
        max_w_ax = max(wb_nonunit_out_axes)
        min_w_ax = min(wb_nonunit_out_axes)
        # Ensure weight's k_rep axes are contiguous in non-unit axes.
        for ax in range(min_w_ax, max_w_ax + 1):
            if ax not in wb_nonunit_out_axes and int(wb_out_sh[ax].factor) != 1:
                return None
        rows_after_w = 1
        for ax in range(max_w_ax + 1, len(wb_out_sh) - 1):
            rows_after_w *= int(wb_out_sh[ax].factor)
        if interleaved and rows_after_w != 1:
            return None
        if (not interleaved) and rows_after_w != r_y:
            return None

    return BroadcastScaleVirtual(
        step=out_step,
        src_y_step=y_root,
        w_static_step=w_root,
        r_out=r_out,
        r_y=r_y,
        k_rep=k_rep,
        interleaved=interleaved,
        w_single_row=w_single,
        var_prefix=f"nl_bsc_s{out_step}",
    )


def _match_gather_term(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    reg_sym: str,
    step_i: int,
    dyn_slot_id: typing.Mapping[int, int],
    expected_rows: int,
) -> tuple[int, int, bool, int, int] | None:
    """Match a ``runtime_indexed_select`` gathering ``(reg_sym, R, 32)`` from a
    dynamic table ``(R, sym_target, 32)`` or ``(sym_target, R, 32)``.

    Returns ``(table_step, idx_step, axis0_is_row, r_rows, target_sym_id)``.
    """
    cur = step_i
    # Allow wrapping transpose/reshape only if it maps (R, reg_sym, 32) -> (reg_sym, R, 32)
    transposed_lead = False
    while plan.steps[cur].virtual or plan.steps[cur].node.op in (
        "reshape",
        "stop_gradient",
        "transpose",
    ):
        st = plan.steps[cur]
        op = st.node.op
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            cur = st.inputs[0]
            continue
        if op == "transpose" and len(st.inputs) == 1:
            axes = tuple(int(a) for a in st.node.attrs.get("axes", ()))
            src_sh = sym_shapes[st.inputs[0]]
            if (
                len(axes) == 3
                and axes == (1, 0, 2)
                and len(src_sh) == 3
                and src_sh[0].is_static
                and int(src_sh[0].factor) == expected_rows
                and src_sh[1] == SymDim(reg_sym, 1)
                and src_sh[2].is_static
                and int(src_sh[2].factor) == 32
                and not transposed_lead
            ):
                transposed_lead = True
                cur = st.inputs[0]
                continue
            return None
        break

    st = plan.steps[cur]
    if st.node.op != "runtime_indexed_select" or len(st.inputs) != 2:
        return None
    if st.node.spec.dtype != "float32":
        return None
    tbl_s, idx_s = st.inputs[0], st.inputs[1]
    if plan.steps[idx_s].virtual or idx_s not in dyn_slot_id:
        return None
    idx_sh = sym_shapes[idx_s]
    if len(idx_sh) != 1 or idx_sh[0] != SymDim(reg_sym, 1):
        return None
    if plan.steps[idx_s].node.spec.dtype not in ("int64", "int32"):
        return None

    _raw_axes = st.node.attrs.get("axes")
    if _raw_axes is not None:
        _axes_sel = tuple(int(a) for a in _raw_axes)
        if len(_axes_sel) != 1:
            return None
        ax_sel = _axes_sel[0]
    else:
        ax_sel = int(st.node.attrs.get("axis", 0))

    # Unwrap virtual view chains (reshape / stop_gradient / transpose) on the
    # gathered table, tracking which axis corresponds to `ax_sel` and keeping
    # the `(R, sym_target, 32)` vs `(sym_target, R, 32)` layout exact.
    if transposed_lead:
        return None
    tbl_cur = tbl_s
    cur_ax_sel = ax_sel
    while plan.steps[tbl_cur].virtual and tbl_cur not in dyn_slot_id:
        t_st = plan.steps[tbl_cur]
        t_op = t_st.node.op
        if len(t_st.inputs) != 1:
            return None
        parent_t = t_st.inputs[0]
        if t_op == "stop_gradient":
            tbl_cur = parent_t
            continue
        if t_op == "transpose":
            perm = tuple(int(p) for p in t_st.node.attrs.get("axes", ()))
            if len(perm) != len(sym_shapes[tbl_cur]):
                return None
            # Reject transposes that move the trailing 32-channel lane axis.
            if perm[-1] != len(perm) - 1:
                return None
            cur_ax_sel = perm[cur_ax_sel]
            tbl_cur = parent_t
            continue
        if t_op == "reshape":
            out_sh = sym_shapes[tbl_cur]
            in_sh = sym_shapes[parent_t]
            out_nu = [
                (ax, d)
                for ax, d in enumerate(out_sh)
                if not (d.is_static and int(d.factor) == 1)
            ]
            in_nu = [
                (ax, d)
                for ax, d in enumerate(in_sh)
                if not (d.is_static and int(d.factor) == 1)
            ]
            if len(out_nu) != len(in_nu) or not all(
                od == id_ for (_, od), (_, id_) in zip(out_nu, in_nu, strict=True)
            ):
                return None
            mapped_ax = None
            for (oa, _), (ia, _) in zip(out_nu, in_nu, strict=True):
                if oa == cur_ax_sel:
                    mapped_ax = ia
                    break
            if mapped_ax is None:
                return None
            cur_ax_sel = mapped_ax
            tbl_cur = parent_t
            continue
        return None

    if plan.steps[tbl_cur].virtual or tbl_cur not in dyn_slot_id:
        return None
    if plan.steps[tbl_cur].node.spec.dtype != "float32":
        return None
    tbl_sh = sym_shapes[tbl_cur]
    # Strip any unit-1 static axes from the backing table shape while preserving
    # the exact non-unit axis layout `(R, sym_target, 32)` or `(sym_target, R, 32)`.
    tbl_nu = [
        (ax, d)
        for ax, d in enumerate(tbl_sh)
        if not (d.is_static and int(d.factor) == 1)
    ]
    if len(tbl_nu) != 3:
        return None
    nu_axes = [ax for ax, _ in tbl_nu]
    if cur_ax_sel not in nu_axes:
        return None
    nu_sel = nu_axes.index(cur_ax_sel)
    d0, d1, d2 = tbl_nu[0][1], tbl_nu[1][1], tbl_nu[2][1]
    if not (d2.is_static and int(d2.factor) == 32):
        return None
    # Case 1: backing table is (..., R, ..., sym_target, ..., 32), selected on sym_target.
    if (
        nu_sel == 1
        and d0.is_static
        and int(d0.factor) == expected_rows
        and d1.sym is not None
        and d1.factor == 1
        and d1.sym in sym_ids
    ):
        return (tbl_cur, idx_s, True, expected_rows, sym_ids[d1.sym])

    # Case 2: backing table is (..., sym_target, ..., R, ..., 32), selected on sym_target.
    if (
        nu_sel == 0
        and d0.sym is not None
        and d0.factor == 1
        and d0.sym in sym_ids
        and d1.is_static
        and int(d1.factor) == expected_rows
    ):
        return (tbl_cur, idx_s, False, expected_rows, sym_ids[d0.sym])

    return None


def match_wide_gather_add_step(
    *,
    step_i: int,
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    reg_sym: str,
    dyn_slot_id: typing.Mapping[int, int],
    min_rows: int = 12,
) -> GatherAddVirtual | None:
    """Match a wide ``(reg_sym, R, 32)`` ``gather`` or ``add(gather_1, gather_2)`` step."""
    st = plan.steps[step_i]
    if st.node.spec.dtype != "float32":
        return None
    sh = sym_shapes[step_i]
    if not sh or sh[0] != SymDim(reg_sym, 1) or not all(d.is_static for d in sh[1:]):
        return None
    w = int(_sym_product(sh).factor)
    if (w % 32) != 0 or (w // 32) < min_rows:
        return None
    r_rows = w // 32

    if st.node.op == "runtime_indexed_select":
        t0 = _match_gather_term(
            plan, sym_shapes, sym_ids, reg_sym, step_i, dyn_slot_id, r_rows
        )
        if t0 is not None:
            return GatherAddVirtual(
                step=step_i, r_rows=r_rows, terms=(t0,), consumed_inline_steps=()
            )
        return None

    if st.node.op == "add" and len(st.inputs) == 2:
        t0 = _match_gather_term(
            plan, sym_shapes, sym_ids, reg_sym, st.inputs[0], dyn_slot_id, r_rows
        )
        t1 = _match_gather_term(
            plan, sym_shapes, sym_ids, reg_sym, st.inputs[1], dyn_slot_id, r_rows
        )
        if t0 is not None and t1 is not None:
            return GatherAddVirtual(
                step=step_i,
                r_rows=r_rows,
                terms=(t0, t1),
                consumed_inline_steps=tuple(st.inputs),
            )
    return None


def make_broadcast_scale_row_loader(
    spec: BroadcastScaleVirtual,
    *,
    y_smem_off: int | None,
    y_reg_var: str | None,
) -> typing.Callable[[str, str], str] | None:
    """Return a ``(row_expr, col_expr) -> cuda_expr`` loader for a virtualized
    broadcast-scale tensor, supporting both constant and dynamic ``row_expr``."""
    if y_smem_off is None and y_reg_var is None:
        return None

    def _load(r_expr: str, c_expr: str) -> str:
        # Try compile-time integer parsing of r_expr (e.g. "5u" or "5").
        r_clean = r_expr.strip().rstrip("uU")
        if r_clean.isdigit():
            rv = int(r_clean)
            if spec.interleaved:
                ry = rv // spec.k_rep
                kw = 0 if spec.w_single_row else (rv % spec.k_rep)
            else:
                ry = rv % spec.r_y
                kw = 0 if spec.w_single_row else (rv // spec.r_y)
            y_val = (
                f"{y_reg_var}[{ry}]"
                if y_reg_var is not None
                else f"sm_node[{y_smem_off}u + {ry * 32}u + ({c_expr})]"
            )
            return f"({y_val} * {spec.var_prefix}_{kw})"

        # Dynamic row expression fallback.
        if spec.interleaved:
            if spec.k_rep == 2:
                ry_e = f"(({r_expr}) >> 1u)"
                kw_e = f"(({r_expr}) & 1u)"
            elif spec.k_rep == 4:
                ry_e = f"(({r_expr}) >> 2u)"
                kw_e = f"(({r_expr}) & 3u)"
            else:
                ry_e = f"(({r_expr}) / {spec.k_rep}u)"
                kw_e = f"(({r_expr}) % {spec.k_rep}u)"
        else:
            ry_e = f"(({r_expr}) % {spec.r_y}u)"
            kw_e = f"(({r_expr}) / {spec.r_y}u)"
        y_val = (
            f"{y_reg_var}[{ry_e}]"
            if y_reg_var is not None
            else f"sm_node[{y_smem_off}u + ({ry_e}) * 32u + ({c_expr})]"
        )
        if spec.w_single_row:
            return f"({y_val} * {spec.var_prefix}_0)"
        if spec.k_rep == 2:
            w_val = f"(({kw_e}) ? {spec.var_prefix}_1 : {spec.var_prefix}_0)"
        else:
            w_val = f"{spec.var_prefix}_arr[{kw_e}]"
        return f"({y_val} * {w_val})"

    return _load


def make_gather_add_row_loader(
    spec: GatherAddVirtual,
    *,
    plan: typing.Any,
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: typing.AbstractSet[int],
    eff_use_offs_ptr: bool,
    lowp_ty: str,
    lowp_1_to_f: str,
    nl_local_vars: typing.Mapping[int, str],
) -> typing.Callable[[str, str], str]:
    """Return a ``(row_expr, col_expr) -> cuda_expr`` loader that rematerializes
    a wide ``(S, R, 32)`` gather or gather+gather directly via ``__ldg``."""

    def _term_expr(
        term: tuple[int, int, bool, int, int], r_expr: str, c_expr: str
    ) -> str:
        tbl_s, idx_s, axis0_is_row, r_rows, tgt_sid = term
        sl_t = dyn_slot_id[tbl_s]
        off_t = f"__ldg(dyn_offs + {sl_t})" if eff_use_offs_ptr else f"dyn_off_{sl_t}"
        if idx_s in nl_local_vars:
            idx_e = f"static_cast<int64_t>({nl_local_vars[idx_s]})"
        else:
            sl_i = dyn_slot_id[idx_s]
            off_i = (
                f"__ldg(dyn_offs + {sl_i})" if eff_use_offs_ptr else f"dyn_off_{sl_i}"
            )
            idx_cty = (
                "std::int64_t"
                if plan.steps[idx_s].node.spec.dtype == "int64"
                else "std::int32_t"
            )
            idx_e = f"static_cast<int64_t>(__ldg(reinterpret_cast<const {idx_cty}*>(dyn_arena + {off_i}) + static_cast<size_t>(node_i)))"
        if axis0_is_row:
            flat_e = (
                f"(static_cast<int64_t>({r_expr}) * (32LL * sym{tgt_sid}) "
                f"+ ({idx_e}) * 32LL + static_cast<int64_t>({c_expr}))"
            )
        else:
            flat_e = (
                f"(({idx_e}) * {r_rows * 32}LL "
                f"+ static_cast<int64_t>({r_expr}) * 32LL + static_cast<int64_t>({c_expr}))"
            )
        if tbl_s in fp16_dyn_steps:
            return f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_t}) + ({flat_e})))"
        return (
            f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_t}) + ({flat_e}))"
        )

    def _load(r_expr: str, c_expr: str) -> str:
        parts = [_term_expr(t, r_expr, c_expr) for t in spec.terms]
        if len(parts) == 1:
            return parts[0]
        return f"(({parts[0]}) + ({parts[1]}))"

    return _load


def emit_butterfly_reduce_upto16(
    acc_vars: list[str],
    *,
    var_prefix: str = "scb",
) -> tuple[list[str], str]:
    """Emit a warp-cooperative butterfly sum reduction for ``1..16`` lane-parallel
    dot products in a 32-lane warp.

    Accepts either variable names or inline product expressions (e.g.
    ``"av_0 * bv_0"``). Evaluating products just-in-time inside stage 0 avoids
    holding all 16 partial products live simultaneously (~14 fewer registers).

    After reduction, lane ``m`` (``0 <= m < len(acc_vars)``) holds the full
    32-lane sum of ``acc_vars[m]``. For ``N = 16`` this uses exactly ``16``
    ``__shfl_xor_sync`` instructions (``1.0`` shuffle/output vs ``5.0`` scalar).
    """
    n_a = len(acc_vars)
    assert 1 <= n_a <= 16
    if n_a == 1:
        v0 = acc_vars[0]
        if v0.isidentifier():
            return (
                [
                    f"        {v0} += __shfl_xor_sync(node_mask, {v0}, {sh}, 32);"
                    for sh in (16, 8, 4, 2, 1)
                ],
                v0,
            )
        vn0 = f"{var_prefix}_0"
        return (
            [f"        float {vn0} = ({v0});"]
            + [
                f"        {vn0} += __shfl_xor_sync(node_mask, {vn0}, {sh}, 32);"
                for sh in (16, 8, 4, 2, 1)
            ],
            vn0,
        )
    p2 = 1 << (n_a - 1).bit_length()
    cur: list[str | None] = list(acc_vars) + [None] * (p2 - n_a)
    out_l: list[str] = []
    st_i = 0
    bit = 1
    while len(cur) > 1:
        nxt: list[str | None] = []
        for k_i in range(0, len(cur), 2):
            lo_v, hi_v = cur[k_i], cur[k_i + 1]
            if lo_v is None and hi_v is None:
                nxt.append(None)
                continue
            vn = f"{var_prefix}_{st_i}_{k_i // 2}"
            # On stage 0, evaluate inline product expressions just-in-time into
            # narrow-scope temporaries so at most 2 products are live at once.
            if st_i == 0 and (
                (lo_v is not None and not lo_v.isidentifier())
                or (hi_v is not None and not hi_v.isidentifier())
            ):
                lo_e = f"_p0_{k_i // 2}" if lo_v is not None else "0.0f"
                hi_e = f"_p1_{k_i // 2}" if hi_v is not None else "0.0f"
                out_l.append(f"        float {vn};")
                out_l.append("        {")
                if lo_v is not None:
                    out_l.append(f"          const float {lo_e} = ({lo_v});")
                if hi_v is not None:
                    out_l.append(f"          const float {hi_e} = ({hi_v});")
                out_l.append(f"          {vn} = ((l_lane & {bit}) ? {lo_e} : {hi_e});")
                out_l.append(
                    f"          {vn} = ((l_lane & {bit}) ? {hi_e} : {lo_e}) + __shfl_xor_sync(node_mask, {vn}, {bit}, 32);"
                )
                out_l.append("        }")
            else:
                lo_e = lo_v if lo_v is not None else "0.0f"
                hi_e = hi_v if hi_v is not None else "0.0f"
                out_l.append(
                    f"        float {vn} = ((l_lane & {bit}) ? ({lo_e}) : ({hi_e}));"
                )
                out_l.append(
                    f"        {vn} = ((l_lane & {bit}) ? ({hi_e}) : ({lo_e})) + __shfl_xor_sync(node_mask, {vn}, {bit}, 32);"
                )
            nxt.append(vn)
        cur = nxt
        bit <<= 1
        st_i += 1
    rs_v = cur[0]
    assert rs_v is not None
    sh_off = p2
    while sh_off <= 16:
        out_l.append(
            f"        {rs_v} += __shfl_xor_sync(node_mask, {rs_v}, {sh_off}, 32);"
        )
        sh_off <<= 1
    return out_l, rs_v


def _is_contiguous_range(vals: typing.Sequence[int]) -> tuple[bool, int]:
    """Return ``(True, start)`` if ``vals == [start, start+1, ...]``."""
    if not vals:
        return False, 0
    q0 = vals[0]
    return all(v == q0 + i for i, v in enumerate(vals)), q0


def _is_constant_stride(vals: typing.Sequence[int]) -> tuple[bool, int, int]:
    """Return ``(True, start, stride)`` if ``vals`` is arithmetic with positive stride."""
    if len(vals) < 2:
        return (len(vals) == 1), (vals[0] if vals else 0), 1
    q0 = vals[0]
    stride = vals[1] - q0
    if stride <= 0:
        return False, 0, 0
    return all(v == q0 + i * stride for i, v in enumerate(vals)), q0, stride


def emit_opt_warp_sampled_contract(
    *,
    s: int,
    st_s: typing.Any,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    reg: typing.Any,
    reg_sym: str,
    eff_smem_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: typing.AbstractSet[int],
    eff_use_offs_ptr: bool,
    fp16_step: int | None,
    fp16_skip_f32: bool,
    lowp_ty: str,
    lowp_f_to_1: str,
    lowp_1_to_f: str,
    cuda_lit_fn: typing.Callable[[str, tuple[int, int]], str],
    nl_reg_promoted: typing.Mapping[int, int] | None = None,
    nl_reg_var_names: typing.Mapping[int, str] | None = None,
    nl_virtual_row_loads: typing.Mapping[int, typing.Callable[[str, str], str]]
    | None = None,
    smem_stage_off: int | None = None,
) -> str | None:
    """Emit an optimized 16-way butterfly + coalesced-store ``sampled_contract`` kernel block.

    Improvements over the baseline 8-way emitter:
    - Accepts virtualized ``(R, 32)`` operands via ``nl_virtual_row_loads``.
    - Packs up to **16** dot products into a single warp butterfly reduction
      (``1.0`` shuffle/output instead of ``1.6–2.0`` on 3/5/6-element chunks).
    - Eliminates divergent single-lane global stores:
      - ``q_len <= 64``: register-coalesced HBM write (including BF16/FP16 &
        ``fp16_step``) with zero-shuffle identity and constant-shift fast paths.
      - ``q_len > 64`` with ``smem_stage_off is not None``: single-instruction
        SMEM scatter per butterfly followed by 32-lane coalesced HBM write.
      - ``q_len > 64`` without SMEM staging: coalesced ``if (l_lane < N)``
        predicated store for contiguous output batches.
    """
    sh_o = sym_shapes[s]
    if len(sh_o) != 2 or sh_o[0] != SymDim(reg_sym, 1) or not sh_o[1].is_static:
        return None
    q_len = int(sh_o[1].factor)
    if q_len <= 0 or q_len > 1024:
        return None
    in0, in1 = st_s.inputs[0], st_s.inputs[1]
    sh0, sh1 = sym_shapes[in0], sym_shapes[in1]
    if (
        len(sh0) != 3
        or len(sh1) != 3
        or sh0[0] != SymDim(reg_sym, 1)
        or sh1[0] != SymDim(reg_sym, 1)
        or not (
            sh0[1].is_static
            and sh0[2].is_static
            and sh1[1].is_static
            and sh1[2].is_static
        )
    ):
        return None
    k_sc = int(sh0[2].factor)
    if k_sc > 32 or k_sc != int(sh1[2].factor):
        return None
    m_sc = int(sh0[1].factor)
    n_sc = int(sh1[1].factor)

    def _unwrap_mat(src: int) -> int | None:
        cur = src
        while plan.steps[cur].virtual:
            nd_c = plan.steps[cur].node
            if (
                nd_c.op in ("reshape", "stop_gradient")
                and len(plan.steps[cur].inputs) == 1
            ):
                cur = plan.steps[cur].inputs[0]
                continue
            return None
        return cur if plan.steps[cur].node.spec.dtype == "float32" else None

    a_src = _unwrap_mat(in0)
    b_src = _unwrap_mat(in1)
    if a_src is None or b_src is None:
        return None

    def _load_2d(src: int, r_idx: int, rows_dim: int) -> str | None:
        if nl_virtual_row_loads and src in nl_virtual_row_loads:
            if k_sc == 32:
                return nl_virtual_row_loads[src](
                    f"{r_idx}u", "static_cast<unsigned int>(l_lane)"
                )
            return None
        if nl_reg_promoted and src in nl_reg_promoted:
            if nl_reg_promoted[src] == rows_dim * 32:
                v_reg = (
                    nl_reg_var_names.get(src, f"reg_s{src}")
                    if nl_reg_var_names
                    else f"reg_s{src}"
                )
                return f"{v_reg}[{r_idx}]"
            return None
        if src in eff_smem_offsets:
            return f"sm_node[{eff_smem_offsets[src]}u + {r_idx * k_sc}u + static_cast<unsigned int>(l_lane)]"
        if src in dyn_slot_id:
            sl = dyn_slot_id[src]
            off_e = f"__ldg(dyn_offs + {sl})" if eff_use_offs_ptr else f"dyn_off_{sl}"
            flat_e = f"static_cast<size_t>(node_i) * {rows_dim * k_sc}ULL + {r_idx * k_sc}u + static_cast<unsigned int>(l_lane)"
            if src in fp16_dyn_steps:
                return f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_e}) + ({flat_e})))"
            return f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_e}) + ({flat_e}))"
        return None

    if _load_2d(a_src, 0, m_sc) is None or _load_2d(b_src, 0, n_sc) is None:
        return None

    rows = tuple(int(r) for r in st_s.node.attrs["row_indices"])
    cols = tuple(int(c) for c in st_s.node.attrs["col_indices"])
    _raw_coeff = st_s.node.attrs["coefficient"]
    coeff: tuple[int, int] = (int(_raw_coeff[0]), int(_raw_coeff[1]))

    # Orient so the outer row grouping has fewer distinct RHS columns loaded per group
    # (and prefer keeping a virtualized gather-add operand on the outer A side so each
    # row is loaded only once per group).
    a_is_virt = bool(nl_virtual_row_loads and a_src in nl_virtual_row_loads)
    b_is_virt = bool(nl_virtual_row_loads and b_src in nl_virtual_row_loads)
    n_u_rows, n_u_cols = len(set(rows)), len(set(cols))
    if (n_u_cols > n_u_rows) or (b_is_virt and not a_is_virt and n_u_cols == n_u_rows):
        a_src, b_src = b_src, a_src
        m_sc, n_sc = n_sc, m_sc
        rows, cols = cols, rows

    by_row: dict[int, list[tuple[int, int]]] = {}
    for q_i, (r_i, c_i) in enumerate(zip(rows, cols, strict=True)):
        by_row.setdefault(r_i, []).append((c_i, q_i))
    by_col_sig: dict[tuple[int, ...], list[tuple[int, tuple[int, ...]]]] = {}
    for r_i, pairs_r in sorted(by_row.items()):
        pairs_sorted = sorted(pairs_r, key=lambda x: x[0])
        c_sig = tuple(c_i for c_i, _ in pairs_sorted)
        q_sig = tuple(q_i for _, q_i in pairs_sorted)
        by_col_sig.setdefault(c_sig, []).append((r_i, q_sig))

    internal_smem = s not in reg.external_outputs and s in eff_smem_offsets
    need_smem_w = s in eff_smem_offsets
    need_hbm_w = (
        (s in reg.external_outputs)
        and (s in dyn_slot_id)
        and (not (fp16_skip_f32 and s == fp16_step))
    )
    need_fp16_w = (s == fp16_step) and (s in dyn_slot_id)

    # Choose coalesced output write mode:
    # 1. Register-coalesced for q_len <= 64 (always <= 2 regs), OR q_len <= 128
    #    (<= 4 regs) when every output batch is contiguous (zero LUT shuffles,
    #    zero SMEM, 100% coalesced 32-lane HBM writes).
    # 2. SMEM-staged coalesced for HBM outputs when SMEM staging is provided.
    # 3. Direct coalesced predicated writes for contiguous batches otherwise.
    _all_batches_contig = True
    if q_len > 64 and q_len <= 128:
        for _csf, _rent in by_col_sig.items():
            for _c0 in range(0, len(_csf), 8):
                _cc = _csf[_c0 : _c0 + 8]
                _mrb = max(1, min(len(_rent), 16 // max(1, len(_cc))))
                for _rb0 in range(0, len(_rent), _mrb):
                    _qm = [
                        q_out
                        for _, _qsf in _rent[_rb0 : _rb0 + _mrb]
                        for q_out in _qsf[_c0 : _c0 + 8]
                    ]
                    if not _is_contiguous_range(_qm)[0]:
                        _all_batches_contig = False
                        break
                if not _all_batches_contig:
                    break
            if not _all_batches_contig:
                break
    reg_coal_hbm = (
        (not internal_smem)
        and (s in reg.external_outputs)
        and (s in dyn_slot_id)
        and (not need_smem_w)
        and (q_len <= 64 or (q_len <= 128 and _all_batches_contig))
    )
    use_smem_stage = (
        (not reg_coal_hbm)
        and (not need_smem_w)
        and (need_hbm_w or need_fp16_w)
        and (smem_stage_off is not None)
    )

    lines: list[str] = ["  {"]
    if reg_coal_hbm:
        n_slots = (q_len + 31) // 32
        for sk_i in range(n_slots):
            lines.append(f"    float sc_out_{sk_i} = 0.0f;")

    def _hbm_store_stmt(q_expr: str, val_expr: str) -> list[str]:
        st_l: list[str] = []
        if need_smem_w:
            st_l.append(f"sm_node[{eff_smem_offsets[s]}u + ({q_expr})] = {val_expr};")
        if need_hbm_w:
            sl_h = dyn_slot_id[s]
            off_h = (
                f"__ldg(dyn_offs + {sl_h})" if eff_use_offs_ptr else f"dyn_off_{sl_h}"
            )
            if s in fp16_dyn_steps:
                st_l.append(
                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_h})[static_cast<size_t>(node_i) * {q_len}ULL + ({q_expr})] = {lowp_f_to_1}({val_expr});"
                )
            else:
                st_l.append(
                    f"reinterpret_cast<float*>(dyn_arena + {off_h})[static_cast<size_t>(node_i) * {q_len}ULL + ({q_expr})] = {val_expr};"
                )
        if need_fp16_w:
            st_l.append(
                f"fp16_out[static_cast<size_t>(node_i) * {q_len}ULL + ({q_expr})] = {lowp_f_to_1}({val_expr});"
            )
        return st_l

    def _emit_batch_scatter(rs_v: str, q_metas: list[int], batch_uid: int) -> list[str]:
        out_s: list[str] = []
        n_m = len(q_metas)
        v_scaled = (
            rs_v if coeff == (1, 1) else f"({cuda_lit_fn('float32', coeff)} * {rs_v})"
        )
        if reg_coal_hbm:
            if n_m == 1:
                q0 = q_metas[0]
                out_s.append(
                    f"        if (l_lane == {q0 % 32}) sc_out_{q0 // 32} = {v_scaled};"
                )
                return out_s
            by_sk: dict[int, list[tuple[int, int]]] = {}
            for m_i, q_out in enumerate(q_metas):
                by_sk.setdefault(q_out // 32, []).append((q_out % 32, m_i))
            for sk_i, items in sorted(by_sk.items()):
                items.sort(key=lambda x: x[0])
                # Fast path 1: identity lane match (ow_l == m_i) -> ZERO shuffles!
                if all(ow_l == m_i for ow_l, m_i in items):
                    ow_list = [ow_l for ow_l, _ in items]
                    is_c, c0 = _is_contiguous_range(ow_list)
                    if is_c and c0 == 0:
                        out_s.append(
                            f"        if (l_lane < {len(ow_list)}) sc_out_{sk_i} = {v_scaled};"
                        )
                    elif is_c:
                        out_s.append(
                            f"        if (l_lane >= {c0} && l_lane < {c0 + len(ow_list)}) sc_out_{sk_i} = {v_scaled};"
                        )
                    else:
                        mask_u = 0
                        for ow_l in ow_list:
                            mask_u |= 1 << ow_l
                        out_s.append(
                            f"        if ((1u << l_lane) & {mask_u}u) sc_out_{sk_i} = {v_scaled};"
                        )
                    continue
                # Fast path 2: constant lane shift (ow_l - m_i == delta) -> 1 shuffle, 0 branch chain!
                deltas = {ow_l - m_i for ow_l, m_i in items}
                ow_list = [ow_l for ow_l, _ in items]
                is_c, c0 = _is_contiguous_range(ow_list)
                if len(deltas) == 1 and is_c:
                    delta = next(iter(deltas))
                    src_expr = (
                        f"(l_lane - {delta})" if delta > 0 else f"(l_lane + {-delta})"
                    )
                    vr_s = (
                        "vr"
                        if coeff == (1, 1)
                        else f"({cuda_lit_fn('float32', coeff)} * vr)"
                    )
                    out_s.append("        {")
                    out_s.append(
                        f"          const float vr = __shfl_sync(node_mask, {rs_v}, {src_expr}, 32);"
                    )
                    out_s.append(
                        f"          if (l_lane >= {c0} && l_lane < {c0 + len(ow_list)}) sc_out_{sk_i} = {vr_s};"
                    )
                    out_s.append("        }")
                    continue
                # General path: compact bitmask guard + 32-entry constant LUT for src_l.
                lut = [0] * 32
                mask_u = 0
                for ow_l, m_i in items:
                    lut[ow_l] = m_i
                    mask_u |= 1 << ow_l
                lut_s = ", ".join(str(x) for x in lut)
                vr_s = (
                    "vr"
                    if coeff == (1, 1)
                    else f"({cuda_lit_fn('float32', coeff)} * vr)"
                )
                out_s.append("        {")
                out_s.append(
                    f"          static constexpr uint8_t kSrc_{batch_uid}_{sk_i}[32] = {{{lut_s}}};"
                )
                out_s.append(
                    f"          const float vr = __shfl_sync(node_mask, {rs_v}, static_cast<int>(kSrc_{batch_uid}_{sk_i}[l_lane]), 32);"
                )
                out_s.append(
                    f"          if ((1u << l_lane) & {mask_u}u) sc_out_{sk_i} = {vr_s};"
                )
                out_s.append("        }")
            return out_s

        if use_smem_stage:
            assert smem_stage_off is not None
            is_c, q0 = _is_contiguous_range(q_metas)
            if is_c:
                out_s.append(
                    f"        if (l_lane < {n_m}) sm_node[{smem_stage_off}u + {q0}u + static_cast<unsigned int>(l_lane)] = {v_scaled};"
                )
                return out_s
            is_str, s0, stride = _is_constant_stride(q_metas)
            if is_str:
                out_s.append(
                    f"        if (l_lane < {n_m}) sm_node[{smem_stage_off}u + {s0}u + static_cast<unsigned int>(l_lane) * {stride}u] = {v_scaled};"
                )
                return out_s
            lut_q = ", ".join(str(x) for x in q_metas)
            out_s.append(
                f"        if (l_lane < {n_m}) {{ static constexpr uint16_t kQ_{batch_uid}[{n_m}] = {{{lut_q}}}; sm_node[{smem_stage_off}u + static_cast<unsigned int>(kQ_{batch_uid}[l_lane])] = {v_scaled}; }}"
            )
            return out_s

        # Direct output (e.g. internal SMEM output or fallback without SMEM stage):
        # Coalesce contiguous or strided batches into ONE predicated store!
        is_c, q0 = _is_contiguous_range(q_metas)
        if is_c:
            sts = _hbm_store_stmt(
                f"{q0}u + static_cast<unsigned int>(l_lane)", v_scaled
            )
            out_s.append(f"        if (l_lane < {n_m}) {{ {' '.join(sts)} }}")
            return out_s
        is_str, s0, stride = _is_constant_stride(q_metas)
        if is_str:
            sts = _hbm_store_stmt(
                f"{s0}u + static_cast<unsigned int>(l_lane) * {stride}u", v_scaled
            )
            out_s.append(f"        if (l_lane < {n_m}) {{ {' '.join(sts)} }}")
            return out_s
        lut_q = ", ".join(str(x) for x in q_metas)
        sts = _hbm_store_stmt(
            f"static_cast<unsigned int>(kQ_{batch_uid}[l_lane])", v_scaled
        )
        out_s.append(
            f"        if (l_lane < {n_m}) {{ static constexpr uint16_t kQ_{batch_uid}[{n_m}] = {{{lut_q}}}; {' '.join(sts)} }}"
        )
        return out_s

    batch_uid = 0
    for c_sig_full, r_entries in by_col_sig.items():
        # Slice wide column sets into <=8-col chunks so RHS register count stays <=8
        # while packing up to 16 outputs per warp butterfly (e.g. 3x5=15, 4x4=16, 5x3=15).
        for c0 in range(0, len(c_sig_full), 8):
            c_chunk = c_sig_full[c0 : c0 + 8]
            lines.append("    {")
            for ci, c_val in enumerate(c_chunk):
                b_rd = _load_2d(b_src, c_val, n_sc)
                assert b_rd is not None
                b_expr = (
                    b_rd if k_sc == 32 else f"((l_lane < {k_sc}) ? ({b_rd}) : 0.0f)"
                )
                lines.append(f"      const float bv_{ci} = {b_expr};")
            # Pack up to 16 dot products per butterfly!
            max_rb = max(1, min(len(r_entries), 16 // max(1, len(c_chunk))))
            for rb0 in range(0, len(r_entries), max_rb):
                r_batch = r_entries[rb0 : rb0 + max_rb]
                lines.append("      {")
                acc_exprs: list[str] = []
                q_metas: list[int] = []
                for bi, (r_val, q_sig_full) in enumerate(r_batch):
                    q_chunk = q_sig_full[c0 : c0 + 8]
                    a_rd = _load_2d(a_src, r_val, m_sc)
                    assert a_rd is not None
                    a_expr = (
                        a_rd if k_sc == 32 else f"((l_lane < {k_sc}) ? ({a_rd}) : 0.0f)"
                    )
                    lines.append(f"        const float av_{bi} = {a_expr};")
                    for ci, q_out in enumerate(q_chunk):
                        acc_exprs.append(f"av_{bi} * bv_{ci}")
                        q_metas.append(q_out)
                bfly_lines, rs_v = emit_butterfly_reduce_upto16(acc_exprs)
                lines.extend(bfly_lines)
                lines.extend(_emit_batch_scatter(rs_v, q_metas, batch_uid))
                batch_uid += 1
                lines.append("      }")
            lines.append("    }")

    if reg_coal_hbm:
        sl_sc = dyn_slot_id[s]
        off_sc = (
            f"__ldg(dyn_offs + {sl_sc})" if eff_use_offs_ptr else f"dyn_off_{sl_sc}"
        )
        n_slots = (q_len + 31) // 32
        for sk_i in range(n_slots):
            base_q = sk_i * 32
            rem_q = q_len - base_q
            st_parts: list[str] = []
            if need_hbm_w:
                if s in fp16_dyn_steps:
                    st_parts.append(
                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_sc})"
                        f"[static_cast<size_t>(node_i) * {q_len}ULL + {base_q}u + static_cast<unsigned int>(l_lane)]"
                        f" = {lowp_f_to_1}(sc_out_{sk_i});"
                    )
                else:
                    st_parts.append(
                        f"reinterpret_cast<float*>(dyn_arena + {off_sc})"
                        f"[static_cast<size_t>(node_i) * {q_len}ULL + {base_q}u + static_cast<unsigned int>(l_lane)]"
                        f" = sc_out_{sk_i};"
                    )
            if need_fp16_w:
                st_parts.append(
                    f"fp16_out[static_cast<size_t>(node_i) * {q_len}ULL + {base_q}u + static_cast<unsigned int>(l_lane)]"
                    f" = {lowp_f_to_1}(sc_out_{sk_i});"
                )
            st_q = " ".join(st_parts)
            if rem_q >= 32:
                lines.append(f"    {st_q}")
            else:
                lines.append(f"    if (l_lane < {rem_q}) {{ {st_q} }}")
    elif use_smem_stage:
        assert smem_stage_off is not None
        lines.append("    __syncwarp(node_mask);")
        st_parts = []
        if need_hbm_w:
            sl_sc = dyn_slot_id[s]
            off_sc = (
                f"__ldg(dyn_offs + {sl_sc})" if eff_use_offs_ptr else f"dyn_off_{sl_sc}"
            )
            if s in fp16_dyn_steps:
                st_parts.append(
                    f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_sc})"
                    f"[static_cast<size_t>(node_i) * {q_len}ULL + j]"
                    f" = {lowp_f_to_1}(sm_node[{smem_stage_off}u + j]);"
                )
            else:
                st_parts.append(
                    f"reinterpret_cast<float*>(dyn_arena + {off_sc})"
                    f"[static_cast<size_t>(node_i) * {q_len}ULL + j]"
                    f" = sm_node[{smem_stage_off}u + j];"
                )
        if need_fp16_w:
            st_parts.append(
                f"fp16_out[static_cast<size_t>(node_i) * {q_len}ULL + j]"
                f" = {lowp_f_to_1}(sm_node[{smem_stage_off}u + j]);"
            )
        lines.append(
            f"    for (unsigned int j = static_cast<unsigned int>(l_lane); j < {q_len}u; j += 32u) {{\n"
            f"      {' '.join(st_parts)}\n"
            f"    }}"
        )
    lines.append("  }")
    return "\n".join(lines)


def emit_batched_scatter_epilogue_chunk(
    *,
    row_ids: typing.Sequence[int],
    val_vars: typing.Sequence[str],
    scs_u: typing.Sequence[tuple[int, int, int, int]],
    sc_map_idx: typing.Mapping[tuple[int, int], int],
    dyn_slot_id: typing.Mapping[int, int],
    eff_use_offs_ptr: bool,
    smem_tile_base: int | None,
    sm_sc_red_rows: int,
    is_final_chunk_of_kernel: bool = False,
    blk_red_maps: typing.AbstractSet[int] | None = None,
) -> list[str]:
    """Emit batched multi-row CTA scatter reduction for ``B = len(row_ids)`` rows.

    When multiple scatter targets share the same source values (e.g., dual
    ``dst`` + ``src`` backward scatters), stages ``val_vars`` into SMEM ONCE,
    executes ONE ``__syncthreads()``, computes each row's CTA sum ONCE across
    all warps in parallel (``_r = node_in_blk; _r < B; _r += kNodesPerBlk``),
    and dispatches ``atomicAdd`` to every target with ``blk_single_{mi}``,
    halving CTA barriers, SMEM writes, and reduction work.
    """
    b_rows = len(row_ids)
    assert b_rows >= 1 and b_rows == len(val_vars)
    if not scs_u:
        return []
    lines: list[str] = []
    row_lits = ", ".join(str(r) for r in row_ids)

    # Precompute target metadata and direct-atomic strings.
    tgt_infos: list[tuple[int, str, int, int, str]] = []
    for sc_step_u, map_u, dst_sid_u, w_sc_u in scs_u:
        mi_u = sc_map_idx[(map_u, dst_sid_u)]
        dst_sl_u = dyn_slot_id[sc_step_u]
        dst_off_u = (
            f"__ldg(dyn_offs + {dst_sl_u})"
            if eff_use_offs_ptr
            else f"dyn_off_{dst_sl_u}"
        )
        direct_atomics = " ".join(
            f"atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sc_d_{mi_u}) * {w_sc_u}ULL + ({r_i}u * 32u + col), {v_i});"
            for r_i, v_i in zip(row_ids, val_vars, strict=True)
        )
        tgt_infos.append((mi_u, dst_off_u, dst_sid_u, w_sc_u, direct_atomics))

    red_tgts = [t for t in tgt_infos if (blk_red_maps is None or t[0] in blk_red_maps)]
    direct_only_tgts = [
        t for t in tgt_infos if (blk_red_maps is not None and t[0] not in blk_red_maps)
    ]
    if not red_tgts:
        direct_all = "\n".join(
            f"          if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
            for mi_u, _, dst_sid_u, _, da in tgt_infos
        )
        lines.append(direct_all)
        return lines

    any_single_cond = " || ".join(f"blk_single_{mi_u}" for mi_u, *_ in red_tgts)
    tail_sync = "" if is_final_chunk_of_kernel else " __syncthreads();"

    if b_rows == 1:
        r0, v0 = row_ids[0], val_vars[0]
        if smem_tile_base is not None:
            st_sm = f"sm_all[node_in_blk][{smem_tile_base}u + l_lane] = {v0};"
            rd_sm = f"sm_all[_k][{smem_tile_base}u + l_lane]"
        elif sm_sc_red_rows > 1:
            st_sm = f"sm_sc_red[node_in_blk][0][l_lane] = {v0};"
            rd_sm = "sm_sc_red[_k][0][l_lane]"
        else:
            st_sm = f"sm_sc_red[node_in_blk][l_lane] = {v0};"
            rd_sm = "sm_sc_red[_k][l_lane]"
        single_atomics = " ".join(
            f"if (blk_single_{mi_u}) atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sm_sc_d_{mi_u}[0]) * {w_sc_u}ULL + ({r0}u * 32u + col), _sc_sum);"
            for mi_u, dst_off_u, _, w_sc_u, _ in red_tgts
        )
        fallback_else = " ".join(
            [
                f"if (!blk_single_{mi_u} && sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
                for mi_u, _, dst_sid_u, _, da in red_tgts
            ]
            + [
                f"if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
                for mi_u, _, dst_sid_u, _, da in direct_only_tgts
            ]
        )
        direct_1blk = " ".join(
            f"if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
            for mi_u, _, dst_sid_u, _, da in tgt_infos
        )
        lines.append(
            f"          if constexpr (kNodesPerBlk > 1) {{\n"
            f"            if ({any_single_cond}) {{\n"
            f"              {st_sm}\n"
            f"              __syncthreads();\n"
            f"              if (node_in_blk == 0) {{\n"
            f"                float _sc_sum = 0.0f;\n"
            f"#pragma unroll\n"
            f"                for (int _k = 0; _k < kNodesPerBlk; ++_k) _sc_sum += {rd_sm};\n"
            f"                {single_atomics}\n"
            f"              }}{tail_sync}\n"
            f"            }}\n"
            f"            {fallback_else}\n"
            f"          }} else {{\n"
            f"            {direct_1blk}\n"
            f"          }}"
        )
        return lines

    if smem_tile_base is not None:
        st_sm_all = " ".join(
            f"sm_all[node_in_blk][{smem_tile_base + ri * 32}u + l_lane] = {v_i};"
            for ri, v_i in enumerate(val_vars)
        )
        rd_sm_r = f"sm_all[_k][{smem_tile_base}u + _r * 32u + l_lane]"
    else:
        st_sm_all = " ".join(
            f"sm_sc_red[node_in_blk][{ri}][l_lane] = {v_i};"
            for ri, v_i in enumerate(val_vars)
        )
        rd_sm_r = "sm_sc_red[_k][_r][l_lane]"
    single_atomics_b = " ".join(
        f"if (blk_single_{mi_u}) atomicAdd(reinterpret_cast<float*>(dyn_arena + {dst_off_u}) + static_cast<size_t>(sm_sc_d_{mi_u}[0]) * {w_sc_u}ULL + (static_cast<unsigned int>(kScRows[_r]) * 32u + col), _sc_sum);"
        for mi_u, dst_off_u, _, w_sc_u, _ in red_tgts
    )
    fallback_else_b = "\n".join(
        [
            f"            if (!blk_single_{mi_u} && sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
            for mi_u, _, dst_sid_u, _, da in red_tgts
        ]
        + [
            f"            if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
            for mi_u, _, dst_sid_u, _, da in direct_only_tgts
        ]
    )
    direct_1blk_b = "\n".join(
        f"            if (sc_d_{mi_u} >= 0LL && sc_d_{mi_u} < sym{dst_sid_u}) {{ {da} }}"
        for mi_u, _, dst_sid_u, _, da in tgt_infos
    )
    lines.append(
        f"          if constexpr (kNodesPerBlk > 1) {{\n"
        f"            if ({any_single_cond}) {{\n"
        f"              {st_sm_all}\n"
        f"              __syncthreads();\n"
        f"              static constexpr uint16_t kScRows[{b_rows}] = {{{row_lits}}};\n"
        f"              for (int _r = node_in_blk; _r < {b_rows}; _r += kNodesPerBlk) {{\n"
        f"                float _sc_sum = 0.0f;\n"
        f"#pragma unroll\n"
        f"                for (int _k = 0; _k < kNodesPerBlk; ++_k) _sc_sum += {rd_sm_r};\n"
        f"                {single_atomics_b}\n"
        f"              }}{tail_sync}\n"
        f"            }}\n"
        f"{fallback_else_b}\n"
        f"          }} else {{\n"
        f"{direct_1blk_b}\n"
        f"          }}"
    )
    return lines


def emit_warp_coalesced_inner32_reduce(
    *,
    inner: int,
    red_end: int,
    eval_contrib_fn: typing.Callable[[str, str], tuple[list[str], str]],
    stores_fn: typing.Callable[[str, str], list[str]],
) -> str:
    """Emit a warp-coalesced butterfly reduction for ``reduce_sum`` over a trailing
    ``32``-aligned reduction axis (``17 <= inner <= 64``, ``red_end % 32 == 0``).

    Replaces strided per-lane serial loops (where adjacent warp lanes read 128B+
    apart across ``inner`` outputs) with contiguous 32-lane warp loads along
    ``red_r = l_lane`` and 8/16-way butterfly reductions across output batches.
    """
    n_k_strips = red_end // 32
    lines: list[str] = ["  {"]
    batch_sz = 16 if inner <= 32 else 8
    for o0 in range(0, inner, batch_sz):
        o_cnt = min(batch_sz, inner - o0)
        lines.append("    {")
        acc_vars: list[str] = []
        for bi in range(o_cnt):
            j_val = o0 + bi
            if n_k_strips == 1:
                sub_pre, contrib = eval_contrib_fn(
                    f"{j_val}u", "static_cast<unsigned int>(l_lane)"
                )
                if sub_pre:
                    lines.append(f"      float r_{bi};")
                    lines.append("      {")
                    for sp_ln in sub_pre:
                        lines.append(f"        {sp_ln}")
                    lines.append(f"        r_{bi} = ({contrib});")
                    lines.append("      }")
                else:
                    lines.append(f"      float r_{bi} = ({contrib});")
            else:
                sub_pre, contrib = eval_contrib_fn(f"{j_val}u", "red_r")
                lines.append(f"      float r_{bi} = 0.0f;")
                lines.append("#pragma unroll")
                lines.append(
                    f"      for (unsigned int _ks = 0u; _ks < {n_k_strips}u; ++_ks) {{"
                )
                lines.append(
                    "        const unsigned int red_r = (_ks << 5u) + static_cast<unsigned int>(l_lane);"
                )
                for sp_ln in sub_pre:
                    lines.append(f"        {sp_ln}")
                lines.append(f"        r_{bi} += ({contrib});")
                lines.append("      }")
            acc_vars.append(f"r_{bi}")
        bfly_lines, rs_v = emit_butterfly_reduce_upto16(acc_vars, var_prefix="rb")
        lines.extend(bfly_lines)
        out_j_expr = f"({o0}u + static_cast<unsigned int>(l_lane))"
        sts = stores_fn(out_j_expr, rs_v)
        lines.append(
            f"      if (l_lane < {o_cnt}) {{ const float val_s = {rs_v}; {' '.join(sts)} }}"
        )
        lines.append("    }")
    lines.append("  }")
    return "\n".join(lines)


def emit_batched_nt_matmul_k32(
    *,
    m_mm: int,
    n_mm: int,
    a_load_fn: typing.Callable[[str], str],
    b_load_fn: typing.Callable[[str], str],
    stores_fn: typing.Callable[[str, str], list[str]],
    coeff: tuple[int, int],
    cuda_lit_fn: typing.Callable[[str, tuple[int, int]], str],
    b_is_fast: bool,
) -> str:
    """Emit a 4/8-way warp-batched butterfly NT matmul ``(M, 32) @ (N, 32)^T -> (M, N)``.

    Replaces the 1-output-at-a-time 5-shuffle scalar inner loop with 8-way (or
    4-way) warp butterfly reductions across ``bn`` tiles, cutting ``__shfl_xor_sync``
    instructions by 3.5x–4.5x while staying strictly under 64 regs/thread.
    """
    blk_n = 8 if (n_mm >= 8 and b_is_fast) else min(4, n_mm)
    lines: list[str] = ["  {"]
    for bn0 in range(0, n_mm, blk_n):
        bn_cnt = min(blk_n, n_mm - bn0)
        lines.append("    {")
        for bi in range(bn_cnt):
            lines.append(f"      const float bv_{bi} = {b_load_fn(f'{bn0 + bi}u')};")
        # Pair 2 A-rows when bn_cnt <= 4 to saturate an 8-way butterfly!
        row_step = 2 if (bn_cnt <= 4 and m_mm >= 2) else 1
        for am0 in range(0, m_mm, row_step):
            am_cnt = min(row_step, m_mm - am0)
            lines.append("      {")
            acc_exprs: list[str] = []
            for ri in range(am_cnt):
                lines.append(
                    f"        const float av_{ri} = {a_load_fn(f'{am0 + ri}u')};"
                )
                for bi in range(bn_cnt):
                    acc_exprs.append(f"av_{ri} * bv_{bi}")
            bfly_lines, rs_v = emit_butterfly_reduce_upto16(acc_exprs, var_prefix="ntb")
            lines.extend(bfly_lines)
            for ri in range(am_cnt):
                am_i = am0 + ri
                lo_l = ri * bn_cnt
                hi_l = lo_l + bn_cnt
                col_expr = (
                    f"({bn0}u + static_cast<unsigned int>(l_lane))"
                    if lo_l == 0
                    else f"({bn0}u + static_cast<unsigned int>(l_lane - {lo_l}))"
                )
                v_sc = (
                    rs_v
                    if coeff == (1, 1)
                    else f"({cuda_lit_fn('float32', coeff)} * {rs_v})"
                )
                sts = stores_fn(f"{am_i}u", col_expr)
                cond = (
                    f"l_lane < {hi_l}"
                    if lo_l == 0
                    else f"l_lane >= {lo_l} && l_lane < {hi_l}"
                )
                lines.append(
                    f"        if ({cond}) {{ const float val_s = {v_sc}; {' '.join(sts)} }}"
                )
            lines.append("      }")
        lines.append("    }")
    lines.append("  }")
    return "\n".join(lines)
