"""Receiver-centric CSR lowering for bilinear edge-to-node moment contractions.

Detects dynamic bilinear edge-to-node moment scatter regions produced either
directly by user graphs or by :mod:`generative_compiler.tensor.moment_contraction_push`::

    # Forward (grouped by shared dst_idx and U_base slice):
    T_p[e, i, k] = einsum("eib,ebk->eik", R_p, U_g)       # (E, m_p, K)
    M_p[n, i, k] = runtime_indexed_scatter_add(T_p, dst)  # (N, m_p, K)

    # Reverse-mode AD (grouped by shared dst_idx and U_base slice):
    dT_p[e, i, k] = runtime_indexed_select(dM_p, dst)     # (E, m_p, K)
    dU_p[e, b, k] = einsum("eik,eib->ebk", dT_p, R_p)     # (E, B, K) -> optional sum tree dU_g
    dR_p[e, i, b] = einsum("eik,ebk->eib", dT_p, U_g)     # (E, m_p, B)

Without fused receiver-centric lowering, materializing ``T_p`` and ``dT_p`` of
shape ``(E, m_p, K)`` in global memory incurs ``O(E * M * K)`` HBM traffic and
massive edge-parallel ``atomicAdd`` contention.

This module replaces both forward and reverse-mode groups with zero-spill,
``CudaTargetInfo``-calibrated, L2-chunkable receiver-centric CSR kernels:

* **Zero-copy ``U`` unwrapping**: traces ``U_g = reshape(slice(U_base))`` back
  to the contiguous base tensor ``(U_base, u_col_lo, u_src_w)`` and dead-code
  elides single-use slice/reshape copies in both forward and backward passes.
* **L2-chunkable execution (`<kExactCsr, kChunked>`)**: seamlessly participates
  in Pass 7a L2-resident ``E``-chunking so upstream/downstream edge tensors
  stay hot in L2 cache without breaking chunked segments. Inside a chunk
  ``[e_base, e_lim)``, receivers fully contained in the chunk use plain
  zero-atomic stores while at most two chunk-boundary receivers use ``atomicAdd``.
* **Forward (`kExactCsr=true`)**: partitions output rows into tiles of at most
  ``budget.max_fwd_acc_regs`` rows and ``K`` into 32-lane warp chunks. Each
  warp owns ``(n, row_tile, k_chunk)``, loops over ``e in r_beg..r_end``,
  loads ``U_base[e_loc, col_lo + b*K + k]`` once across all sibling moments,
  accumulates strictly in warp registers with zero SMEM and zero
  ``__syncthreads()``, and writes ``M_p[n]`` once.
* **Backward (`kExactCsr=true`)**: partitions each receiver's edge interval
  into **contiguous** per-warp slices ``[e_lo, e_hi)`` (eliminating false
  sharing on ``R`` and ``dR``) with a two-phase inner loop (all FMAs first,
  then coalesced ``dU`` stores and batched ``dR`` warp reductions):
  - *Register-cached mode* (``total_rows * (K / 32) <= budget.max_bwd_reg_floats``):
    loads ``dM_p[n]`` once into warp registers with zero SMEM and zero sync.
  - *SMEM-cached mode* (wider ``total_rows * K`` fitting ``budget.max_bwd_smem_bytes``):
    launches one 8-warp CTA per receiver ``n``, stages ``dM_p[n]`` once into
    ``__shared__`` memory, and streams 8 contiguous warp slices concurrently.
* **Unsorted runtime fallback (`kExactCsr=false`)**: automatically selected when
  neither external ``ctx->csr.d_row_ptr`` nor sorted ``auto_csr`` is valid,
  still eliminating all ``(E, m_p, K)`` HBM intermediate allocations.
"""

from __future__ import annotations

import dataclasses
import math
import typing
from fractions import Fraction

from ....ir.dynamic_symbolic import SymDim

if typing.TYPE_CHECKING:
    from ....common.cuda_target import CudaTargetInfo


@dataclasses.dataclass(frozen=True)
class ReceiverMomentBudget:
    """Hardware budgets for receiver-centric bilinear moment kernels."""

    sm_count: int
    max_fwd_acc_regs: int
    max_bwd_reg_floats: int
    max_bwd_smem_bytes: int
    smem_per_block: int
    smem_per_sm: int
    registers_per_sm: int
    max_blocks_per_sm: int
    max_threads_per_sm: int

    @classmethod
    def from_target(cls, target: CudaTargetInfo) -> ReceiverMomentBudget:
        """Derive register, SMEM, and occupancy limits from ``CudaTargetInfo``."""
        raw_sm = getattr(target, "sm_count", None)
        sm_count = max(1, int(raw_sm)) if raw_sm is not None else 80
        smem_blk = min(
            48128, int(getattr(target, "shared_memory_per_block", None) or 49152)
        )
        smem_sm = int(getattr(target, "shared_memory_per_sm", None) or 102400)
        regs_sm = int(getattr(target, "registers_per_sm", None) or 65536)
        max_blk_sm = max(1, int(getattr(target, "maximum_blocks_per_sm", None) or 16))
        max_thr_sm = max(
            256, int(getattr(target, "maximum_threads_per_sm", None) or 1536)
        )

        # Target >= 32 resident warps/SM (<= 64 regs/thread on 64K-reg SMs) with STACK: 0.
        regs_at_32w = regs_sm // (32 * 32)
        max_fwd_acc_regs = min(12, max(8, regs_at_32w - 48))
        max_bwd_reg_floats = min(28, max(12, regs_at_32w - 36))
        # Target >= 4 CTAs/SM in SMEM-cached backward mode.
        max_bwd_smem_bytes = min(smem_blk - 512, smem_sm // 4)
        return cls(
            sm_count=sm_count,
            max_fwd_acc_regs=max_fwd_acc_regs,
            max_bwd_reg_floats=max_bwd_reg_floats,
            max_bwd_smem_bytes=max_bwd_smem_bytes,
            smem_per_block=smem_blk,
            smem_per_sm=smem_sm,
            registers_per_sm=regs_sm,
            max_blocks_per_sm=max_blk_sm,
            max_threads_per_sm=max_thr_sm,
        )


@dataclasses.dataclass(frozen=True)
class BilinearMomentFwdItem:
    """One matched forward ``scatter_add(einsum('eib,ebk->eik', R, U), dst)``."""

    m_step: int
    t_step: int
    r_step: int
    u_step: int
    u_base_step: int
    u_col_lo: int
    u_src_w: int
    u_chain_steps: tuple[int, ...]
    dst_idx_step: int
    m_rows: int
    b_rep: int
    k_dim: int
    alpha: float
    e_sym: str
    n_sym: str


@dataclasses.dataclass(frozen=True)
class BilinearMomentFwdGroup:
    """Causally valid group of sibling forward moments sharing ``(dst_idx, U_base, col_lo)``."""

    group_id: int
    anchor_step: int
    u_base_step: int
    u_col_lo: int
    u_src_w: int
    dst_idx_step: int
    dst_idx_dtype: str
    e_sym: str
    n_sym: str
    b_rep: int
    k_dim: int
    items: tuple[BilinearMomentFwdItem, ...]
    absorbed_steps: frozenset[int]

    @property
    def total_rows(self) -> int:
        return sum(it.m_rows for it in self.items)


@dataclasses.dataclass(frozen=True)
class BilinearMomentBwdItem:
    """One matched backward ``select(dM, dst) -> (dU_part, dR)``."""

    dt_step: int
    dm_step: int
    r_step: int | None
    u_step: int | None
    u_base_step: int | None
    u_col_lo: int
    u_src_w: int
    u_chain_steps: tuple[int, ...]
    dst_idx_step: int
    du_step: int | None
    dr_step: int | None
    m_rows: int
    b_rep: int
    k_dim: int
    alpha_u: float
    alpha_r: float
    e_sym: str
    n_sym: str


@dataclasses.dataclass(frozen=True)
class BilinearMomentBwdGroup:
    """Causally valid group of sibling backward moments sharing ``(dst_idx, U_base, col_lo)``."""

    group_id: int
    anchor_step: int
    u_base_step: int | None
    u_col_lo: int
    u_src_w: int
    dst_idx_step: int
    dst_idx_dtype: str
    e_sym: str
    n_sym: str
    b_rep: int
    k_dim: int
    items: tuple[BilinearMomentBwdItem, ...]
    du_out_step: int | None
    du_merged: bool
    use_smem: bool
    absorbed_steps: frozenset[int]

    @property
    def total_rows(self) -> int:
        return sum(it.m_rows for it in self.items)


@dataclasses.dataclass(frozen=True)
class ReceiverMomentMatchResult:
    """All matched forward and backward receiver-centric bilinear moment groups."""

    fwd_groups: tuple[BilinearMomentFwdGroup, ...]
    bwd_groups: tuple[BilinearMomentBwdGroup, ...]
    absorbed_steps: frozenset[int]
    hbm_keep: frozenset[int]
    lowp_eligible: frozenset[int]
    force_materialize: frozenset[int]
    barriers: frozenset[int]
    auto_csr_dst_idx_step: int | None


def _unwrap_u_slice(
    plan: typing.Any,
    u_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    e_sym: str,
    expected_w: int,
    output_step_set: set[int] | frozenset[int],
    already_absorbed: frozenset[int],
) -> tuple[int, int, int, tuple[int, ...]]:
    """Unwrap ``reshape`` / ``stop_gradient`` / contiguous ``slice`` chains on ``u_step``.

    Returns ``(u_base_step, u_col_lo, u_src_w, chain_steps)`` so kernels can
    read directly from ``U_base[e_loc * u_src_w + u_col_lo + ...]`` without
    materializing intermediate slice copies.
    """
    cur = u_step
    col_lo = 0
    chain: list[int] = []

    for _ in range(6):
        if cur in output_step_set or cur in already_absorbed:
            break
        st = plan.steps[cur]
        nd = st.node
        op = nd.op
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            src = st.inputs[0]
            src_sh = sym_shapes[src]
            # Require leading e_sym (allowing leading unit-1 axes) and static tail.
            dyn_ax = -1
            ok = True
            for ax, d in enumerate(src_sh):
                if d.sym == e_sym and int(d.factor) == 1 and dyn_ax < 0:
                    dyn_ax = ax
                elif (dyn_ax < 0 and d.is_static and int(d.factor) == 1) or (
                    dyn_ax >= 0 and d.is_static
                ):
                    continue
                else:
                    ok = False
                    break
            if (
                ok
                and dyn_ax >= 0
                and plan.steps[src].node.spec.dtype == "float32"
                and src not in already_absorbed
            ):
                chain.append(cur)
                cur = src
                continue
            break

        if op == "slice" and len(st.inputs) == 1:
            src = st.inputs[0]
            src_sh = sym_shapes[src]
            ranges = tuple((int(lo), int(hi)) for lo, hi in nd.attrs["ranges"])
            if (
                len(ranges) != len(src_sh)
                or plan.steps[src].node.spec.dtype != "float32"
            ):
                break
            dyn_ax = -1
            ok = True
            for ax, d in enumerate(src_sh):
                if d.sym == e_sym and int(d.factor) == 1 and dyn_ax < 0:
                    dyn_ax = ax
                elif (dyn_ax < 0 and d.is_static and int(d.factor) == 1) or (
                    dyn_ax >= 0 and d.is_static
                ):
                    continue
                else:
                    ok = False
                    break
            if not ok or dyn_ax < 0 or src in already_absorbed:
                break
            # Leading axes up to dyn_ax must not be sliced.
            if any(
                ranges[ax] != (0, int(plan.steps[src].node.spec.shape[ax]))
                for ax in range(dyn_ax + 1)
            ):
                break
            # Allow at most one non-trivially sliced static axis after dyn_ax,
            # with all preceding static axes unit-1 or full and all trailing axes full.
            sl_ax = -1
            valid_sl = True
            for ax in range(dyn_ax + 1, len(src_sh)):
                full_ext = int(plan.steps[src].node.spec.shape[ax])
                lo, hi = ranges[ax]
                if lo != 0 or hi != full_ext:
                    if sl_ax >= 0:
                        valid_sl = False
                        break
                    # Any static axis between dyn_ax and sl_ax must have extent 1
                    # so the slice stays contiguous within each edge row.
                    if any(
                        int(plan.steps[src].node.spec.shape[p]) != 1
                        for p in range(dyn_ax + 1, ax)
                    ):
                        valid_sl = False
                        break
                    sl_ax = ax
            if not valid_sl:
                break
            if sl_ax >= 0:
                trailing = math.prod(
                    int(plan.steps[src].node.spec.shape[a])
                    for a in range(sl_ax + 1, len(src_sh))
                )
                col_lo += ranges[sl_ax][0] * trailing
            chain.append(cur)
            cur = src
            continue

        break

    base_sh = sym_shapes[cur]
    dyn_ax_b = next(
        (ax for ax, d in enumerate(base_sh) if d.sym == e_sym and int(d.factor) == 1),
        -1,
    )
    if dyn_ax_b < 0 or any(not d.is_static for d in base_sh[dyn_ax_b + 1 :]):
        return u_step, 0, expected_w, ()
    src_w = math.prod(int(d.factor) for d in base_sh[dyn_ax_b + 1 :])
    if col_lo + expected_w > src_w:
        return u_step, 0, expected_w, ()
    return cur, col_lo, src_w, tuple(chain)


def _match_eib_ebk_einsum(
    plan: typing.Any,
    t_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    e_sym: str,
) -> tuple[int, int, int, int, int, float] | None:
    """Match ``T = einsum('eib,ebk->eik', R:(E,m,B), U:(E,B,K))`` (either operand order)."""
    st = plan.steps[t_step]
    nd = st.node
    if nd.op != "einsum" or len(st.inputs) != 2 or nd.spec.dtype != "float32":
        return None
    out_sh = sym_shapes[t_step]
    if (
        len(out_sh) != 3
        or out_sh[0] != SymDim(e_sym, 1)
        or not out_sh[1].is_static
        or not out_sh[2].is_static
    ):
        return None
    m_rows = int(out_sh[1].factor)
    k_dim = int(out_sh[2].factor)
    if m_rows < 1 or k_dim < 32 or (k_dim % 32) != 0:
        return None
    labels = tuple(tuple(op_l) for op_l in nd.attrs["labels"])
    out_lbls = tuple(nd.attrs["output"])
    if len(out_lbls) != 3 or len(labels[0]) != 3 or len(labels[1]) != 3:
        return None
    e_l, i_l, k_l = out_lbls
    a_s, b_s = st.inputs
    a_l, b_l = labels[0], labels[1]
    alpha = float(Fraction(*nd.attrs["coefficient"]))

    for r_s, r_l, u_s, u_l in ((a_s, a_l, b_s, b_l), (b_s, b_l, a_s, a_l)):
        if (
            r_l[0] == e_l
            and r_l[1] == i_l
            and u_l[0] == e_l
            and u_l[2] == k_l
            and r_l[2] == u_l[1]
            and r_l[2] not in out_lbls
        ):
            r_sh = sym_shapes[r_s]
            u_sh = sym_shapes[u_s]
            if (
                len(r_sh) == 3
                and len(u_sh) == 3
                and r_sh[0] == SymDim(e_sym, 1)
                and u_sh[0] == SymDim(e_sym, 1)
                and r_sh[1] == SymDim(None, m_rows)
                and r_sh[2].is_static
                and u_sh[1] == r_sh[2]
                and u_sh[2] == SymDim(None, k_dim)
                and plan.steps[r_s].node.spec.dtype == "float32"
                and plan.steps[u_s].node.spec.dtype == "float32"
            ):
                b_rep = int(r_sh[2].factor)
                if 1 <= b_rep <= 4:
                    return r_s, u_s, m_rows, b_rep, k_dim, alpha
    return None


def _match_bwd_du_einsum(
    plan: typing.Any,
    c_step: int,
    dt_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    e_sym: str,
    m_rows: int,
    k_dim: int,
) -> tuple[int, int, float] | None:
    """Match ``dU = einsum('eik,eib->ebk', dT:(E,m,K), R:(E,m,B))`` -> ``(r_step, b_rep, alpha)``."""
    st = plan.steps[c_step]
    nd = st.node
    if nd.op != "einsum" or len(st.inputs) != 2 or nd.spec.dtype != "float32":
        return None
    out_sh = sym_shapes[c_step]
    if (
        len(out_sh) != 3
        or out_sh[0] != SymDim(e_sym, 1)
        or not out_sh[1].is_static
        or out_sh[2] != SymDim(None, k_dim)
    ):
        return None
    b_rep = int(out_sh[1].factor)
    if not (1 <= b_rep <= 4):
        return None
    labels = tuple(tuple(op_l) for op_l in nd.attrs["labels"])
    out_lbls = tuple(nd.attrs["output"])
    if len(out_lbls) != 3 or len(labels[0]) != 3 or len(labels[1]) != 3:
        return None
    e_l, b_l, k_l = out_lbls
    a_s, b_s = st.inputs
    a_l, b_l_op = labels[0], labels[1]
    alpha = float(Fraction(*nd.attrs["coefficient"]))

    if a_s == dt_step and b_s != dt_step:
        dt_l, r_s, r_l = a_l, b_s, b_l_op
    elif b_s == dt_step and a_s != dt_step:
        dt_l, r_s, r_l = b_l_op, a_s, a_l
    else:
        return None

    if (
        dt_l[0] == e_l
        and dt_l[2] == k_l
        and r_l[0] == e_l
        and r_l[2] == b_l
        and dt_l[1] == r_l[1]
        and dt_l[1] not in out_lbls
    ):
        r_sh = sym_shapes[r_s]
        if (
            len(r_sh) == 3
            and r_sh[0] == SymDim(e_sym, 1)
            and r_sh[1] == SymDim(None, m_rows)
            and r_sh[2] == SymDim(None, b_rep)
            and plan.steps[r_s].node.spec.dtype == "float32"
        ):
            return r_s, b_rep, alpha
    return None


def _match_bwd_dr_einsum(
    plan: typing.Any,
    c_step: int,
    dt_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    e_sym: str,
    m_rows: int,
    k_dim: int,
) -> tuple[int, int, float] | None:
    """Match ``dR = einsum('eik,ebk->eib', dT:(E,m,K), U:(E,B,K))`` -> ``(u_step, b_rep, alpha)``."""
    st = plan.steps[c_step]
    nd = st.node
    if nd.op != "einsum" or len(st.inputs) != 2 or nd.spec.dtype != "float32":
        return None
    out_sh = sym_shapes[c_step]
    if (
        len(out_sh) != 3
        or out_sh[0] != SymDim(e_sym, 1)
        or out_sh[1] != SymDim(None, m_rows)
        or not out_sh[2].is_static
    ):
        return None
    b_rep = int(out_sh[2].factor)
    if not (1 <= b_rep <= 4):
        return None
    labels = tuple(tuple(op_l) for op_l in nd.attrs["labels"])
    out_lbls = tuple(nd.attrs["output"])
    if len(out_lbls) != 3 or len(labels[0]) != 3 or len(labels[1]) != 3:
        return None
    e_l, i_l, b_l = out_lbls
    a_s, b_s = st.inputs
    a_l, b_l_op = labels[0], labels[1]
    alpha = float(Fraction(*nd.attrs["coefficient"]))

    if a_s == dt_step and b_s != dt_step:
        dt_l, u_s, u_l = a_l, b_s, b_l_op
    elif b_s == dt_step and a_s != dt_step:
        dt_l, u_s, u_l = b_l_op, a_s, a_l
    else:
        return None

    if (
        dt_l[0] == e_l
        and dt_l[1] == i_l
        and u_l[0] == e_l
        and u_l[1] == b_l
        and dt_l[2] == u_l[2]
        and dt_l[2] not in out_lbls
    ):
        u_sh = sym_shapes[u_s]
        if (
            len(u_sh) == 3
            and u_sh[0] == SymDim(e_sym, 1)
            and u_sh[1] == SymDim(None, b_rep)
            and u_sh[2] == SymDim(None, k_dim)
            and plan.steps[u_s].node.spec.dtype == "float32"
        ):
            return u_s, b_rep, alpha
    return None


def _find_merged_du_sum(
    plan: typing.Any,
    du_steps: list[int],
    consumers: dict[int, list[int]],
    output_step_set: set[int] | frozenset[int],
    already_absorbed: set[int] | frozenset[int],
) -> tuple[int, set[int]] | None:
    """Check if ``du_steps`` are summed exclusively by a unit-coefficient ``add`` tree."""
    if len(du_steps) == 1:
        return du_steps[0], set()
    du_set = set(du_steps)
    if any(
        s in output_step_set or s in already_absorbed or len(consumers[s]) != 1
        for s in du_steps
    ):
        return None

    covered = set(du_set)
    internal: set[int] = set()
    frontier = {consumers[s][0] for s in du_steps}
    while len(frontier) > 1 or (
        len(frontier) == 1 and next(iter(frontier)) not in covered
    ):
        progressed = False
        next_frontier: set[int] = set()
        for cand in sorted(frontier):
            if cand in covered:
                continue
            st = plan.steps[cand]
            nd = st.node
            if (
                nd.op == "add"
                and not st.virtual
                and cand not in already_absorbed
                and all(ch in covered for ch in st.inputs)
                and all(Fraction(*c) == Fraction(1) for c in nd.attrs["coefficients"])
            ):
                covered.add(cand)
                internal.add(cand)
                progressed = True
                if cand not in output_step_set and len(consumers[cand]) == 1:
                    next_frontier.add(consumers[cand][0])
            else:
                next_frontier.add(cand)
        if not progressed:
            break
        active_roots = [
            s for s in covered if not any(c in covered for c in consumers[s])
        ]
        if len(active_roots) == 1:
            root = active_roots[0]
            return root, (covered - {root})
        frontier = next_frontier

    active_roots = [s for s in covered if not any(c in covered for c in consumers[s])]
    if len(active_roots) == 1 and active_roots[0] in internal:
        root = active_roots[0]
        return root, (covered - {root})
    return None


def _first_external_consumer(
    step_i: int,
    consumers: dict[int, list[int]],
    excluded_consumers: set[int],
    n_steps: int,
) -> int:
    ext = [c for c in consumers[step_i] if c not in excluded_consumers]
    return min(ext) if ext else n_steps


def match_receiver_moment_csr(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    output_step_set: set[int] | frozenset[int],
    already_absorbed: frozenset[int],
    budget: ReceiverMomentBudget,
    *,
    row_sym: str = "N",
    edge_sym: str = "E",
) -> ReceiverMomentMatchResult:
    """Match forward and backward bilinear receiver-CSR moment groups in ``plan``."""
    n_steps = len(plan.steps)
    consumers: dict[int, list[int]] = {i: [] for i in range(n_steps)}
    for i, st in enumerate(plan.steps):
        for ch in st.inputs:
            consumers[ch].append(i)

    # 1. Collect individual forward bilinear moment candidates.
    fwd_cands: list[BilinearMomentFwdItem] = []
    for i, st in enumerate(plan.steps):
        if st.virtual or i in already_absorbed:
            continue
        nd = st.node
        if (
            nd.op != "runtime_indexed_scatter_add"
            or nd.spec.dtype != "float32"
            or tuple(nd.attrs.get("axes", ())) != (0,)
            or len(st.inputs) != 2
        ):
            continue
        t_step, dst_step = st.inputs
        if t_step in already_absorbed or t_step in output_step_set:
            continue
        if len(consumers[t_step]) != 1:
            continue
        out_sh = sym_shapes[i]
        in_sh = sym_shapes[t_step]
        if (
            len(out_sh) != 3
            or len(in_sh) != 3
            or out_sh[0].sym is None
            or in_sh[0].sym is None
            or out_sh[0].sym == in_sh[0].sym
            or int(out_sh[0].factor) != 1
            or int(in_sh[0].factor) != 1
        ):
            continue
        e_sym = in_sh[0].sym
        n_sym = out_sh[0].sym
        dst_dt = plan.steps[dst_step].node.spec.dtype
        if dst_dt not in ("int64", "int32"):
            continue
        m_info = _match_eib_ebk_einsum(plan, t_step, sym_shapes, e_sym)
        if m_info is None:
            continue
        r_step, u_step, m_rows, b_rep, k_dim, alpha = m_info
        u_base, u_col_lo, u_src_w, u_chain = _unwrap_u_slice(
            plan,
            u_step,
            sym_shapes,
            e_sym,
            b_rep * k_dim,
            output_step_set,
            already_absorbed,
        )
        fwd_cands.append(
            BilinearMomentFwdItem(
                m_step=i,
                t_step=t_step,
                r_step=r_step,
                u_step=u_step,
                u_base_step=u_base,
                u_col_lo=u_col_lo,
                u_src_w=u_src_w,
                u_chain_steps=u_chain,
                dst_idx_step=dst_step,
                m_rows=m_rows,
                b_rep=b_rep,
                k_dim=k_dim,
                alpha=alpha,
                e_sym=e_sym,
                n_sym=n_sym,
            )
        )

    # Group forward candidates by (dst_idx, u_base, u_col_lo, e_sym, n_sym, b_rep, k_dim).
    fwd_by_key: dict[
        tuple[int, int, int, str, str, int, int], list[BilinearMomentFwdItem]
    ] = {}
    for it in fwd_cands:
        key = (
            it.dst_idx_step,
            it.u_base_step,
            it.u_col_lo,
            it.e_sym,
            it.n_sym,
            it.b_rep,
            it.k_dim,
        )
        fwd_by_key.setdefault(key, []).append(it)

    fwd_groups: list[BilinearMomentFwdGroup] = []
    next_gid = 0
    for key in sorted(fwd_by_key):
        fwd_dst_s, fwd_ub_s, fwd_col_lo, fwd_e_sym, fwd_n_sym, fwd_b_rep, fwd_k_dim = (
            key
        )
        items_all = sorted(fwd_by_key[key], key=lambda x: x.m_step)
        fwd_dst_dt = plan.steps[fwd_dst_s].node.spec.dtype
        fwd_src_w = items_all[0].u_src_w

        def _try_build_fwd_group(
            sub: list[BilinearMomentFwdItem],
        ) -> BilinearMomentFwdGroup | None:
            in_steps = [fwd_ub_s, fwd_dst_s, *(x.r_step for x in sub)]
            earliest = max(in_steps)
            out_m = {x.m_step for x in sub}
            latest = min(
                _first_external_consumer(x.m_step, consumers, set(), n_steps)
                for x in sub
            )
            valid_anchors = [s for s in sorted(out_m) if earliest < s < latest]
            if not valid_anchors:
                return None
            anchor = valid_anchors[-1]
            abs_set = frozenset({*(x.t_step for x in sub), *(out_m - {anchor})})
            return BilinearMomentFwdGroup(
                group_id=-1,
                anchor_step=anchor,
                u_base_step=fwd_ub_s,
                u_col_lo=fwd_col_lo,
                u_src_w=fwd_src_w,
                dst_idx_step=fwd_dst_s,
                dst_idx_dtype=fwd_dst_dt,
                e_sym=fwd_e_sym,
                n_sym=fwd_n_sym,
                b_rep=fwd_b_rep,
                k_dim=fwd_k_dim,
                items=tuple(sub),
                absorbed_steps=abs_set,
            )

        grp = _try_build_fwd_group(items_all)
        if grp is not None:
            fwd_groups.append(dataclasses.replace(grp, group_id=next_gid))
            next_gid += 1
        else:
            for single in items_all:
                g1 = _try_build_fwd_group([single])
                if g1 is not None:
                    fwd_groups.append(dataclasses.replace(g1, group_id=next_gid))
                    next_gid += 1

    # 2. Collect individual backward bilinear moment candidates.
    fwd_abs_union = frozenset().union(*(g.absorbed_steps for g in fwd_groups))
    bwd_cands: list[BilinearMomentBwdItem] = []
    for i, st in enumerate(plan.steps):
        if i in already_absorbed or i in fwd_abs_union or i in output_step_set:
            continue
        nd = st.node
        if (
            nd.op != "runtime_indexed_select"
            or nd.spec.dtype != "float32"
            or tuple(nd.attrs.get("axes", ())) != (0,)
            or len(st.inputs) != 2
        ):
            continue
        dm_step, dst_step = st.inputs
        out_sh = sym_shapes[i]
        dm_sh = sym_shapes[dm_step]
        if (
            len(out_sh) != 3
            or len(dm_sh) != 3
            or out_sh[0].sym is None
            or dm_sh[0].sym is None
            or out_sh[0].sym == dm_sh[0].sym
            or int(out_sh[0].factor) != 1
            or int(dm_sh[0].factor) != 1
            or not out_sh[1].is_static
            or not out_sh[2].is_static
        ):
            continue
        e_sym = out_sh[0].sym
        n_sym = dm_sh[0].sym
        m_rows = int(out_sh[1].factor)
        k_dim = int(out_sh[2].factor)
        if m_rows < 1 or k_dim < 32 or (k_dim % 32) != 0:
            continue
        dst_dt = plan.steps[dst_step].node.spec.dtype
        if dst_dt not in ("int64", "int32"):
            continue
        cons = consumers[i]
        if not (1 <= len(cons) <= 2):
            continue

        du_step: int | None = None
        dr_step: int | None = None
        r_step: int | None = None
        u_step: int | None = None
        b_rep_u: int | None = None
        b_rep_r: int | None = None
        alpha_u = 1.0
        alpha_r = 1.0
        ok = True
        for c in cons:
            if c in already_absorbed or c in fwd_abs_union or plan.steps[c].virtual:
                ok = False
                break
            m_u = _match_bwd_du_einsum(plan, c, i, sym_shapes, e_sym, m_rows, k_dim)
            if m_u is not None and du_step is None:
                du_step = c
                r_step, b_rep_u, alpha_u = m_u
                continue
            m_r = _match_bwd_dr_einsum(plan, c, i, sym_shapes, e_sym, m_rows, k_dim)
            if m_r is not None and dr_step is None:
                dr_step = c
                u_step, b_rep_r, alpha_r = m_r
                continue
            ok = False
            break
        if not ok or (du_step is None and dr_step is None):
            continue
        if b_rep_u is not None and b_rep_r is not None and b_rep_u != b_rep_r:
            continue
        b_rep = b_rep_u if b_rep_u is not None else b_rep_r
        assert b_rep is not None
        if u_step is not None:
            u_base, u_col_lo, u_src_w, u_chain = _unwrap_u_slice(
                plan,
                u_step,
                sym_shapes,
                e_sym,
                b_rep * k_dim,
                output_step_set,
                already_absorbed | fwd_abs_union,
            )
        else:
            u_base, u_col_lo, u_src_w, u_chain = None, 0, b_rep * k_dim, ()
        bwd_cands.append(
            BilinearMomentBwdItem(
                dt_step=i,
                dm_step=dm_step,
                r_step=r_step,
                u_step=u_step,
                u_base_step=u_base,
                u_col_lo=u_col_lo,
                u_src_w=u_src_w,
                u_chain_steps=u_chain,
                dst_idx_step=dst_step,
                du_step=du_step,
                dr_step=dr_step,
                m_rows=m_rows,
                b_rep=b_rep,
                k_dim=k_dim,
                alpha_u=alpha_u,
                alpha_r=alpha_r,
                e_sym=e_sym,
                n_sym=n_sym,
            )
        )

    # Group backward candidates by (dst_idx, u_base, u_col_lo, e_sym, n_sym, b_rep, k_dim).
    bwd_by_key: dict[
        tuple[int, int | None, int, str, str, int, int], list[BilinearMomentBwdItem]
    ] = {}
    for it in bwd_cands:
        key = (
            it.dst_idx_step,
            it.u_base_step,
            it.u_col_lo,
            it.e_sym,
            it.n_sym,
            it.b_rep,
            it.k_dim,
        )
        bwd_by_key.setdefault(key, []).append(it)

    bwd_groups: list[BilinearMomentBwdGroup] = []
    next_bgid = 0
    for key in sorted(
        bwd_by_key,
        key=lambda t: (
            t[0],
            -1 if t[1] is None else t[1],
            t[2],
            t[3],
            t[4],
            t[5],
            t[6],
        ),
    ):
        dst_s, ub_s, col_lo, e_sym, n_sym, b_rep, k_dim = key
        items_all = sorted(bwd_by_key[key], key=lambda x: x.dt_step)
        dst_dt = plan.steps[dst_s].node.spec.dtype
        src_w = items_all[0].u_src_w

        def _try_build_bwd_group(
            sub: list[BilinearMomentBwdItem],
        ) -> BilinearMomentBwdGroup | None:
            tot_rows = sum(x.m_rows for x in sub)
            k_chunks = k_dim // 32
            use_smem = (tot_rows * k_chunks) > budget.max_bwd_reg_floats
            if use_smem and (tot_rows * k_dim * 4) > budget.max_bwd_smem_bytes:
                return None

            du_leaves = [x.du_step for x in sub if x.du_step is not None]
            du_out: int | None = None
            du_merged = False
            du_tree_absorbed: set[int] = set()
            if len(du_leaves) == len(sub) and len(du_leaves) > 0:
                merged = _find_merged_du_sum(
                    plan,
                    du_leaves,
                    consumers,
                    output_step_set,
                    already_absorbed | fwd_abs_union,
                )
                if merged is not None:
                    du_out, du_tree_absorbed = merged
                    du_merged = True

            in_steps: list[int] = [dst_s]
            if ub_s is not None:
                in_steps.append(ub_s)
            for x in sub:
                in_steps.append(x.dm_step)
                if x.r_step is not None:
                    in_steps.append(x.r_step)
            earliest = max(in_steps)

            out_steps: list[int] = []
            if du_merged and du_out is not None:
                out_steps.append(du_out)
            else:
                for x in sub:
                    if x.du_step is not None:
                        out_steps.append(x.du_step)
            for x in sub:
                if x.dr_step is not None:
                    out_steps.append(x.dr_step)
            if not out_steps:
                return None

            internal_cons = set(du_tree_absorbed) | {x.dt_step for x in sub}
            if du_merged and du_out is not None:
                internal_cons.add(du_out)
            latest = min(
                _first_external_consumer(s, consumers, internal_cons, n_steps)
                for s in out_steps
            )
            valid_anchors = [s for s in sorted(set(out_steps)) if earliest < s < latest]
            if not valid_anchors:
                return None
            anchor = valid_anchors[-1]
            abs_set = frozenset(
                {
                    *(x.dt_step for x in sub),
                    *du_tree_absorbed,
                    *(set(out_steps) - {anchor}),
                }
            )
            return BilinearMomentBwdGroup(
                group_id=-1,
                anchor_step=anchor,
                u_base_step=ub_s,
                u_col_lo=col_lo,
                u_src_w=src_w,
                dst_idx_step=dst_s,
                dst_idx_dtype=dst_dt,
                e_sym=e_sym,
                n_sym=n_sym,
                b_rep=b_rep,
                k_dim=k_dim,
                items=tuple(sub),
                du_out_step=du_out if du_merged else None,
                du_merged=du_merged,
                use_smem=use_smem,
                absorbed_steps=abs_set,
            )

        grp = _try_build_bwd_group(items_all)
        if grp is not None:
            bwd_groups.append(dataclasses.replace(grp, group_id=next_bgid))
            next_bgid += 1
        else:
            for single in items_all:
                g1 = _try_build_bwd_group([single])
                if g1 is not None:
                    bwd_groups.append(dataclasses.replace(g1, group_id=next_bgid))
                    next_bgid += 1

    # Aggregate absorbed steps (including dead-code-elided U slice/reshape chains!).
    absorbed: set[int] = set()
    for fg in fwd_groups:
        absorbed.update(fg.absorbed_steps)
    for bg in bwd_groups:
        absorbed.update(bg.absorbed_steps)
    # Any intermediate slice/reshape in u_chain_steps whose ONLY consumers are
    # absorbed steps (or other dead u_chain steps) is safely dead-code elided!
    all_u_chain_cands: list[int] = []
    for fg in fwd_groups:
        for it in fg.items:
            all_u_chain_cands.extend(it.u_chain_steps)
    for bg in bwd_groups:
        for it in bg.items:
            all_u_chain_cands.extend(it.u_chain_steps)
    # Process in reverse topological order so reshape -> slice both elide cleanly.
    dead_u_chains: set[int] = set()
    all_abs_or_anchor = (
        absorbed
        | {fg.anchor_step for fg in fwd_groups}
        | {bg.anchor_step for bg in bwd_groups}
    )
    for s_c in sorted(set(all_u_chain_cands), reverse=True):
        if s_c in output_step_set or s_c in already_absorbed:
            continue
        if all(c in all_abs_or_anchor or c in dead_u_chains for c in consumers[s_c]):
            dead_u_chains.add(s_c)
    absorbed.update(dead_u_chains)

    hbm_keep: set[int] = set()
    lowp_eligible: set[int] = set()
    force_mat: set[int] = set()
    barriers: set[int] = set()
    auto_csr_dst_step: int | None = None

    for fg in fwd_groups:
        barriers.add(fg.anchor_step)
        hbm_keep.add(fg.u_base_step)
        lowp_eligible.add(fg.u_base_step)
        hbm_keep.add(fg.dst_idx_step)
        if plan.steps[fg.u_base_step].virtual:
            force_mat.add(fg.u_base_step)
        for it in fg.items:
            hbm_keep.add(it.m_step)
            hbm_keep.add(it.r_step)
            if plan.steps[it.r_step].virtual:
                force_mat.add(it.r_step)
        if (
            auto_csr_dst_step is None
            and fg.e_sym == edge_sym
            and fg.n_sym == row_sym
            and fg.dst_idx_dtype == "int64"
            and plan.steps[fg.dst_idx_step].node.op == "input"
        ):
            auto_csr_dst_step = fg.dst_idx_step

    for bg in bwd_groups:
        barriers.add(bg.anchor_step)
        hbm_keep.add(bg.dst_idx_step)
        if bg.u_base_step is not None:
            hbm_keep.add(bg.u_base_step)
            lowp_eligible.add(bg.u_base_step)
            if plan.steps[bg.u_base_step].virtual:
                force_mat.add(bg.u_base_step)
        if bg.du_merged and bg.du_out_step is not None:
            hbm_keep.add(bg.du_out_step)
            lowp_eligible.add(bg.du_out_step)
        for it in bg.items:
            hbm_keep.add(it.dm_step)
            if plan.steps[it.dm_step].virtual:
                force_mat.add(it.dm_step)
            if it.r_step is not None:
                hbm_keep.add(it.r_step)
                if plan.steps[it.r_step].virtual:
                    force_mat.add(it.r_step)
            if not bg.du_merged and it.du_step is not None:
                hbm_keep.add(it.du_step)
                lowp_eligible.add(it.du_step)
            if it.dr_step is not None:
                hbm_keep.add(it.dr_step)
        if (
            auto_csr_dst_step is None
            and bg.e_sym == edge_sym
            and bg.n_sym == row_sym
            and bg.dst_idx_dtype == "int64"
            and plan.steps[bg.dst_idx_step].node.op == "input"
        ):
            auto_csr_dst_step = bg.dst_idx_step

    # Never mark moment outputs/gradients or R/dR tensors lowp-eligible.
    for fg in fwd_groups:
        lowp_eligible.discard(fg.dst_idx_step)
        for it in fg.items:
            lowp_eligible.discard(it.m_step)
            lowp_eligible.discard(it.r_step)
    for bg in bwd_groups:
        lowp_eligible.discard(bg.dst_idx_step)
        for it in bg.items:
            lowp_eligible.discard(it.dm_step)
            if it.r_step is not None:
                lowp_eligible.discard(it.r_step)
            if it.dr_step is not None:
                lowp_eligible.discard(it.dr_step)

    return ReceiverMomentMatchResult(
        fwd_groups=tuple(fwd_groups),
        bwd_groups=tuple(bwd_groups),
        absorbed_steps=frozenset(absorbed),
        hbm_keep=frozenset(hbm_keep),
        lowp_eligible=frozenset(lowp_eligible),
        force_materialize=frozenset(force_mat),
        barriers=frozenset(barriers),
        auto_csr_dst_idx_step=auto_csr_dst_step,
    )


# ---------------------------------------------------------------------------
# CUDA kernel and host launch emission (full + L2-chunked!)
# ---------------------------------------------------------------------------


def _f32_lit(val: float) -> str:
    return f"{val:.9g}f"


def _csr_ptr_setup_code(
    *,
    can_use_auto_csr: bool,
    e_sym: str,
    n_sym: str,
    verified_csr: bool = False,
) -> list[str]:
    """Host snippet selecting external ``ctx->csr.d_row_ptr`` or GPU ``auto_csr``."""
    del e_sym, n_sym
    if can_use_auto_csr:
        d_rval_expr = (
            "nullptr"
            if verified_csr
            else (
                "use_ext_csr ? nullptr"
                " : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset)"
            )
        )
        return [
            "    const bool use_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_nodes);",
            (
                "    const int32_t* d_rptr = use_ext_csr ? ctx->csr.d_row_ptr"
                " : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);"
            ),
            f"    const int32_t* d_rval = {d_rval_expr};",
            "    const int32_t* d_rcnt = use_ext_csr ? ctx->csr.d_row_counts : nullptr;",
            "    const bool csr_ready = (use_ext_csr || ctx->auto_csr_offset != 0ULL);",
        ]
    return [
        "    const int32_t* d_rptr = nullptr;",
        "    const int32_t* d_rval = nullptr;",
        "    const int32_t* d_rcnt = nullptr;",
        "    const bool csr_ready = false;",
    ]


def _emit_warp_transpose_reduce_dr(
    dr_vars: list[str],
    *,
    alpha_r: float,
    store_fn: typing.Callable[[str, str], str],
    tag: str,
    ind: str,
) -> list[str]:
    """Emit warp-parallel transpose-reduce over ``dr_vars`` with coalesced stores.

    Reduces ``M <= 32`` lane-distributed dot products across all 32 lanes into
    lanes ``0..M-1`` using ``ceil(log2(P))`` pairwise lane-pack shuffles plus
    ``5 - log2(P)`` butterfly shuffles (e.g. 16 shuffles for ``M=16`` instead
    of 80 serialized shuffles) and stores all ``M`` results coalesced in one
    transaction with zero shared memory and zero register spills.
    """
    m_cnt = len(dr_vars)
    if m_cnt == 0:
        return []
    if m_cnt == 1:
        dv = dr_vars[0]
        val_dr = dv if alpha_r == 1.0 else f"({dv} * {_f32_lit(alpha_r)})"
        return [
            (
                f"{ind}{dv} += __shfl_xor_sync(0xffffffffu, {dv}, 16);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 8);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 4);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 2);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 1);"
            ),
            f"{ind}if (lane == 0) {{ {store_fn('0', val_dr)} }}",
        ]
    lines: list[str] = []
    # Process in slices of at most 32 outputs per coalesced warp store.
    for base_off in range(0, m_cnt, 32):
        chunk = dr_vars[base_off : base_off + 32]
        c_len = len(chunk)
        ctag = f"{tag}_{base_off}" if base_off > 0 else tag
        if c_len == 1:
            dv = chunk[0]
            val_dr = dv if alpha_r == 1.0 else f"({dv} * {_f32_lit(alpha_r)})"
            lines.append(
                f"{ind}{dv} += __shfl_xor_sync(0xffffffffu, {dv}, 16);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 8);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 4);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 2);"
                f" {dv} += __shfl_xor_sync(0xffffffffu, {dv}, 1);"
            )
            lines.append(f"{ind}if (lane == 0) {{ {store_fn(str(base_off), val_dr)} }}")
            continue
        p_pow = 1 << (c_len - 1).bit_length()
        k_pack = p_pow.bit_length() - 1
        cur: list[str | None] = list(chunk) + [None] * (p_pow - c_len)
        for s_idx in range(k_pack):
            mask = 1 << s_idx
            nxt: list[str | None] = []
            for j in range(0, len(cur), 2):
                a_v, b_v = cur[j], cur[j + 1]
                if a_v is None and b_v is None:
                    nxt.append(None)
                    continue
                a_e = a_v if a_v is not None else "0.0f"
                b_e = b_v if b_v is not None else "0.0f"
                v_nm = f"_drp_{ctag}_{s_idx}_{j // 2}"
                lines.append(
                    f"{ind}const float {v_nm} = ((lane & {mask}) ? {b_e} : {a_e})"
                    f" + __shfl_xor_sync(0xffffffffu, (lane & {mask}) ? {a_e} : {b_e}, {mask});"
                )
                nxt.append(v_nm)
            cur = nxt
        assert cur[0] is not None
        w_nm = f"_drw_{ctag}"
        lines.append(f"{ind}float {w_nm} = {cur[0]};")
        d_xor = p_pow
        while d_xor < 32:
            lines.append(
                f"{ind}{w_nm} += __shfl_xor_sync(0xffffffffu, {w_nm}, {d_xor});"
            )
            d_xor <<= 1
        val_w = w_nm if alpha_r == 1.0 else f"({w_nm} * {_f32_lit(alpha_r)})"
        idx_expr = "lane" if base_off == 0 else f"({base_off} + lane)"
        lines.append(f"{ind}if (lane < {c_len}) {{ {store_fn(idx_expr, val_w)} }}")
    return lines


def emit_receiver_moment_fwd_kernel_and_launch(
    grp: BilinearMomentFwdGroup,
    *,
    prefix: str,
    sym_e_id: int,
    sym_n_id: int,
    u_base_slot: int,
    dst_slot: int,
    r_slots: tuple[int, ...],
    m_slots: tuple[int, ...],
    can_use_auto_csr: bool,
    budget: ReceiverMomentBudget,
    u_is_lowp: bool = False,
    lowp_ty: str = "__nv_bfloat16",
    lowp_1_to_f: str = "__bfloat162float",
) -> tuple[str, str, str, str, str, str]:
    """Emit forward receiver-CSR bilinear moment kernel + (full, chunk, band_m1, band_m2, pre_zero) launches."""
    kname = f"{prefix}rc_moment_fwd_g{grp.group_id}"
    n_items = len(grp.items)
    b_rep = grp.b_rep
    k_dim = grp.k_dim
    k_chunks = k_dim // 32
    u_src_w = grp.u_src_w
    u_col_lo = grp.u_col_lo
    idx_cty = "std::int64_t" if grp.dst_idx_dtype == "int64" else "std::int32_t"
    u_cty = lowp_ty if u_is_lowp else "float"

    def _load_u(off_expr: str) -> str:
        if u_is_lowp:
            return f"{lowp_1_to_f}(gqc_ldg_lowp(U + {off_expr}))"
        return f"__ldg(U + {off_expr})"

    all_rows: list[tuple[int, int]] = []
    for it_i, it in enumerate(grp.items):
        for r_loc in range(it.m_rows):
            all_rows.append((it_i, r_loc))
    tile_cap = max(1, budget.max_fwd_acc_regs)
    row_tiles: list[list[tuple[int, int]]] = [
        all_rows[p : p + tile_cap] for p in range(0, len(all_rows), tile_cap)
    ]
    n_rtiles = len(row_tiles)
    # Use 4 warps/CTA (128 threads, 8 CTAs/SM) when each receiver spawns <= 2
    # warps so moderate node counts (~2k) saturate large-SM GPUs with minimal
    # wave-tail quantization while staying 100% deterministic (zero atomics).
    warps_per_blk = 4 if (n_rtiles * k_chunks) <= 2 else 8
    threads_per_blk = warps_per_blk * 32
    fwd_min_ctas = 8 if warps_per_blk == 4 else 4

    r_params = ", ".join(f"const float* __restrict__ R_{j}" for j in range(n_items))
    m_params = ", ".join(f"float* __restrict__ M_{j}" for j in range(n_items))

    tile_cases: list[str] = []
    for t_i, rows_t in enumerate(row_tiles):
        t_len = len(rows_t)
        cond = f"if (rtile == {t_i})" if n_rtiles > 1 else ""
        lines_t: list[str] = []
        if cond:
            lines_t.append(f"    {cond} {{")
        ind = "      " if cond else "    "
        lines_t.append(f"{ind}float acc[{t_len}];")
        lines_t.append(f"{ind}#pragma unroll")
        lines_t.append(f"{ind}for (int _t = 0; _t < {t_len}; ++_t) acc[_t] = 0.0f;")
        lines_t.append(f"{ind}for (std::int32_t e = r_beg; e < r_end; ++e) {{")
        lines_t.append(
            f"{ind}  const std::int64_t e_loc = static_cast<std::int64_t>(e - eff_e_base);"
        )
        lines_t.append(
            f"{ind}  const std::int64_t u_base_off = e_loc * {u_src_w}LL + {u_col_lo}LL + k_col;"
        )
        for b in range(b_rep):
            lines_t.append(
                f"{ind}  const float u_{b} = {_load_u(f'u_base_off + {b * k_dim}LL')};"
            )
        for loc_t, (it_i, r_loc) in enumerate(rows_t):
            it = grp.items[it_i]
            r_stride = it.m_rows * b_rep
            r_off_base = r_loc * b_rep
            for b in range(b_rep):
                lines_t.append(
                    f"{ind}  acc[{loc_t}] = fmaf(__ldg(R_{it_i} + e_loc * {r_stride}LL + {r_off_base + b}LL), u_{b}, acc[{loc_t}]);"
                )
        lines_t.append(f"{ind}}}")
        for loc_t, (it_i, r_loc) in enumerate(rows_t):
            it = grp.items[it_i]
            m_stride = it.m_rows * k_dim
            m_off = r_loc * k_dim
            val_expr = (
                f"acc[{loc_t}]"
                if it.alpha == 1.0
                else f"(acc[{loc_t}] * {_f32_lit(it.alpha)})"
            )
            lines_t.append(
                f"{ind}if constexpr (kChunked) {{"
                f" if (r_beg == orig_beg && r_end == orig_end) M_{it_i}[n * {m_stride}LL + {m_off}LL + k_col] = {val_expr};"
                f" else atomicAdd(M_{it_i} + n * {m_stride}LL + {m_off}LL + k_col, {val_expr});"
                f" }} else {{ M_{it_i}[n * {m_stride}LL + {m_off}LL + k_col] = {val_expr}; }}"
            )
        if cond:
            lines_t.append("    }")
        tile_cases.append("\n".join(lines_t))

    fb_lines: list[str] = [
        f"    const std::int64_t total_fb_warps = n_edges * {k_chunks}LL;",
        f"    const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.x) * {warps_per_blk}LL;",
        "    for (std::int64_t wg = warp_global; wg < total_fb_warps; wg += warp_stride) {",
        f"      const std::int64_t e = wg / {k_chunks}LL;",
        f"      const int kc = static_cast<int>(wg % {k_chunks}LL);",
        "      const int k_col = kc * 32 + lane;",
        "      const std::int64_t n = static_cast<std::int64_t>(dst_idx[e]);",
        "      if (n < 0 || n >= n_nodes) continue;",
        f"      const std::int64_t u_base_off = e * {u_src_w}LL + {u_col_lo}LL + k_col;",
    ]
    for b in range(b_rep):
        fb_lines.append(
            f"      const float u_{b} = {_load_u(f'u_base_off + {b * k_dim}LL')};"
        )
    for it_i, it in enumerate(grp.items):
        r_stride = it.m_rows * b_rep
        m_stride = it.m_rows * k_dim
        for r_loc in range(it.m_rows):
            acc_expr = "0.0f"
            for b in range(b_rep):
                r_load = f"__ldg(R_{it_i} + e * {r_stride}LL + {r_loc * b_rep + b}LL)"
                acc_expr = (
                    f"({r_load} * u_{b})"
                    if b == 0
                    else f"fmaf({r_load}, u_{b}, {acc_expr})"
                )
            if it.alpha != 1.0:
                acc_expr = f"({acc_expr} * {_f32_lit(it.alpha)})"
            fb_lines.append(
                f"      atomicAdd(M_{it_i} + n * {m_stride}LL + {r_loc * k_dim}LL + k_col, {acc_expr});"
            )
    fb_lines.append("    }")

    rtile_decl = f"    const int rtile = rem / {k_chunks};\n" if n_rtiles > 1 else ""
    ksrc = f"""template <bool kExactCsr, bool kChunked>
__global__ __launch_bounds__({threads_per_blk}, {fwd_min_ctas})
void {kname}(
    std::int64_t n_nodes,
    std::int64_t n_edges,
    std::int64_t n_lo,
    std::int64_t n_hi,
    std::int32_t e_base,
    std::int32_t e_lim,
    const std::int32_t* __restrict__ row_ptr,
    const std::int32_t* __restrict__ csr_valid,
    const std::int32_t* __restrict__ d_row_counts,
    const {idx_cty}* __restrict__ dst_idx,
    const {u_cty}* __restrict__ U,
    {r_params},
    {m_params}) {{
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::int64_t warp_global =
      static_cast<std::int64_t>(blockIdx.x) * {warps_per_blk}LL +
      static_cast<std::int64_t>(threadIdx.x >> 5);
  if constexpr (kExactCsr) {{
    if (csr_valid != nullptr && *csr_valid == 0) return;
    const std::int64_t band_nodes = n_hi - n_lo;
    if (band_nodes <= 0) return;
    const std::int64_t total_warps = band_nodes * {n_rtiles * k_chunks}LL;
    if (warp_global >= total_warps) return;
    const std::int64_t n = n_lo + warp_global / {n_rtiles * k_chunks}LL;
    const int rem = static_cast<int>(warp_global % {n_rtiles * k_chunks}LL);
{rtile_decl}    const int kc = rem % {k_chunks};
    const int k_col = kc * 32 + lane;
    std::int32_t eff_e_base = e_base;
    std::int32_t eff_e_lim = e_lim;
    if constexpr (kChunked) {{
      if (eff_e_base < 0) {{
        const std::int32_t _bn0 = -1 - eff_e_base;
        const std::int32_t _bn1 = eff_e_lim;
        eff_e_base = __ldg(row_ptr + _bn0);
        eff_e_lim = __ldg(row_ptr + _bn1);
        if (eff_e_lim - eff_e_base > static_cast<std::int32_t>(n_edges)) {{
          eff_e_lim = eff_e_base + static_cast<std::int32_t>(n_edges);
        }}
      }}
    }}
    const std::int32_t orig_beg = __ldg(row_ptr + n);
    const std::int32_t orig_end = (d_row_counts != nullptr)
        ? (orig_beg + __ldg(d_row_counts + n))
        : __ldg(row_ptr + n + 1);
    const std::int32_t r_beg = kChunked ? ((orig_beg > eff_e_base) ? orig_beg : eff_e_base) : orig_beg;
    const std::int32_t r_end = kChunked ? ((orig_end < eff_e_lim) ? orig_end : eff_e_lim) : orig_end;
    if constexpr (kChunked) {{
      if (r_beg >= r_end) return;
    }}
{chr(10).join(tile_cases)}
  }} else {{
    if (csr_valid != nullptr && *csr_valid != 0) return;
{chr(10).join(fb_lines)}
  }}
}}"""

    r_args = ", ".join(
        f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{sl}])"
        for sl in r_slots
    )
    m_args = ", ".join(
        f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{sl}])"
        for sl in m_slots
    )
    zero_if_invalid_lines: list[str] = []
    zero_uncond_lines: list[str] = []
    pre_zero_lines: list[str] = []
    for it, sl in zip(grp.items, m_slots, strict=True):
        elems_expr = f"n_nodes * {it.m_rows * k_dim}LL"
        memset_stmt = (
            f"        cudaMemsetAsync(ctx->dynamic_arena + ctx->dyn_offsets[{sl}], 0, "
            f"static_cast<size_t>({elems_expr}) * sizeof(float), stream);"
        )
        pre_zero_lines.append(
            f"      cudaMemsetAsync(ctx->dynamic_arena + ctx->dyn_offsets[{sl}], 0, "
            f"static_cast<size_t>({elems_expr}) * sizeof(float), stream);"
        )
        zero_uncond_lines.append(memset_stmt)
        if can_use_auto_csr:
            zero_if_invalid_lines.append(
                f"          {{ const int zb = std::min<int>(static_cast<int>((({elems_expr}) + 255LL) / 256LL), std::max(256, ctx->sm_count * 4)); "
                f"{prefix}auto_csr_zero_if_invalid_f32<<<zb, 256, 0, stream>>>("
                f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{sl}]), "
                f"{elems_expr}, d_rval); }}"
            )
        else:
            zero_if_invalid_lines.append(memset_stmt)
    csr_setup = _csr_ptr_setup_code(
        can_use_auto_csr=can_use_auto_csr, e_sym=grp.e_sym, n_sym=grp.n_sym
    )
    csr_setup_verified = _csr_ptr_setup_code(
        can_use_auto_csr=can_use_auto_csr,
        e_sym=grp.e_sym,
        n_sym=grp.n_sym,
        verified_csr=True,
    )
    launch_full = f"""  {{
    const std::int64_t n_nodes = ctx->sym_extents[{sym_n_id}];
    const std::int64_t n_edges = ctx->sym_extents[{sym_e_id}];
    if (n_nodes > 0) {{
      const {idx_cty}* d_dst = reinterpret_cast<const {idx_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_slot}]);
      const {u_cty}* d_u = reinterpret_cast<const {u_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{u_base_slot}]);
{chr(10).join(csr_setup)}
      if (csr_ready) {{
        const std::int64_t tw = n_nodes * {n_rtiles * k_chunks}LL;
        const int blks = static_cast<int>((tw + {warps_per_blk - 1}LL) / {warps_per_blk}LL);
        {kname}<true, false><<<blks, {threads_per_blk}, 0, stream>>>(n_nodes, n_edges, 0, n_nodes, 0, 2147483647, d_rptr, d_rval, d_rcnt, d_dst, d_u, {r_args}, {m_args});
        if (d_rval != nullptr) {{
{chr(10).join(zero_if_invalid_lines)}
          if (n_edges > 0) {{
            const std::int64_t fb_w = n_edges * {k_chunks}LL;
            const int fb_blks = std::min<int>(static_cast<int>((fb_w + {warps_per_blk - 1}LL) / {warps_per_blk}LL), std::max(256, ctx->sm_count * 4));
            {kname}<false, false><<<fb_blks, {threads_per_blk}, 0, stream>>>(n_nodes, n_edges, 0, n_nodes, 0, 2147483647, d_rptr, d_rval, d_rcnt, d_dst, d_u, {r_args}, {m_args});
          }}
        }}
      }} else {{
{chr(10).join(zero_uncond_lines)}
        if (n_edges > 0) {{
          const std::int64_t fb_w = n_edges * {k_chunks}LL;
          const int fb_blks = std::min<int>(static_cast<int>((fb_w + {warps_per_blk - 1}LL) / {warps_per_blk}LL), std::max(256, ctx->sm_count * 4));
          {kname}<false, false><<<fb_blks, {threads_per_blk}, 0, stream>>>(n_nodes, n_edges, 0, n_nodes, 0, 2147483647, nullptr, nullptr, nullptr, d_dst, d_u, {r_args}, {m_args});
        }}
      }}
    }}
  }}"""

    pre_zero_stmt = f"""  {{
    const std::int64_t n_nodes = ctx->sym_extents[{sym_n_id}];
    if (n_nodes > 0) {{
{chr(10).join(pre_zero_lines)}
    }}
  }}"""

    def _build_fwd_chunk(*, band_mode: bool, verified_csr: bool) -> str:
        setup = csr_setup_verified if verified_csr else csr_setup
        n_range_lines = (
            [
                "      const std::int64_t n_lo = static_cast<std::int64_t>(_n0);",
                "      const std::int64_t n_hi = static_cast<std::int64_t>(_n1);",
                "      const std::int64_t band_nodes = n_hi - n_lo;",
            ]
            if band_mode
            else [
                "      const std::int64_t n_lo = 0;",
                "      const std::int64_t n_hi = n_nodes;",
                "      const std::int64_t band_nodes = n_nodes;",
            ]
        )
        fb_guard = (
            ""
            if verified_csr
            else f"""
        if (d_rval != nullptr) {{
          const std::int64_t fb_w = n_edges * {k_chunks}LL;
          const int fb_blks = std::min<int>(static_cast<int>((fb_w + {warps_per_blk - 1}LL) / {warps_per_blk}LL), std::max(256, ctx->sm_count * 4));
          {kname}<false, true><<<fb_blks, {threads_per_blk}, 0, stream>>>(n_nodes, n_edges, n_lo, n_hi, e_base, e_lim, d_rptr, d_rval, d_rcnt, d_dst, d_u, {r_args}, {m_args});
        }}"""
        )
        return f"""  {{
    const std::int64_t n_nodes = ctx->sym_extents[{sym_n_id}];
    const std::int64_t n_edges = ctx->sym_extents[{sym_e_id}];
    if (n_nodes > 0 && n_edges > 0) {{
      const std::int32_t e_base = static_cast<std::int32_t>(_s0);
      const std::int32_t e_lim = static_cast<std::int32_t>(_s0 + _s_len);
{chr(10).join(n_range_lines)}
      const {idx_cty}* d_dst = reinterpret_cast<const {idx_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_slot}]);
      const {u_cty}* d_u = reinterpret_cast<const {u_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{u_base_slot}]);
{chr(10).join(setup)}
      if (csr_ready) {{
        if (band_nodes > 0) {{
          const std::int64_t tw = band_nodes * {n_rtiles * k_chunks}LL;
          const int blks = static_cast<int>((tw + {warps_per_blk - 1}LL) / {warps_per_blk}LL);
          {kname}<true, true><<<blks, {threads_per_blk}, 0, stream>>>(n_nodes, n_edges, n_lo, n_hi, e_base, e_lim, d_rptr, d_rval, d_rcnt, d_dst, d_u, {r_args}, {m_args});
        }}{fb_guard}
      }} else {{
        const std::int64_t fb_w = n_edges * {k_chunks}LL;
        const int fb_blks = std::min<int>(static_cast<int>((fb_w + {warps_per_blk - 1}LL) / {warps_per_blk}LL), std::max(256, ctx->sm_count * 4));
        {kname}<false, true><<<fb_blks, {threads_per_blk}, 0, stream>>>(n_nodes, n_edges, n_lo, n_hi, e_base, e_lim, nullptr, nullptr, nullptr, d_dst, d_u, {r_args}, {m_args});
      }}
    }}
  }}"""

    launch_chunk = _build_fwd_chunk(band_mode=False, verified_csr=False)
    launch_band_m1 = _build_fwd_chunk(band_mode=True, verified_csr=True)
    launch_band_m2 = _build_fwd_chunk(band_mode=True, verified_csr=False)
    return (
        ksrc,
        launch_full,
        launch_chunk,
        launch_band_m1,
        launch_band_m2,
        pre_zero_stmt,
    )


def emit_receiver_moment_bwd_kernel_and_launch(
    grp: BilinearMomentBwdGroup,
    *,
    prefix: str,
    sym_e_id: int,
    sym_n_id: int,
    u_base_slot: int | None,
    dst_slot: int,
    dm_slots: tuple[int, ...],
    r_slots: tuple[int | None, ...],
    du_out_slot: int | None,
    du_item_slots: tuple[int | None, ...],
    dr_slots: tuple[int | None, ...],
    can_use_auto_csr: bool,
    budget: ReceiverMomentBudget,
    u_is_lowp: bool = False,
    du_out_is_lowp: bool = False,
    du_item_is_lowp: tuple[bool, ...] = (),
    lowp_ty: str = "__nv_bfloat16",
    lowp_1_to_f: str = "__bfloat162float",
    lowp_f_to_1: str = "__float2bfloat16",
) -> tuple[str, str, str, str, str]:
    """Emit backward receiver-CSR bilinear moment kernel + (full, chunk, band_m1, band_m2) launches."""
    kname = f"{prefix}rc_moment_bwd_g{grp.group_id}"
    n_items = len(grp.items)
    b_rep = grp.b_rep
    k_dim = grp.k_dim
    k_chunks = k_dim // 32
    tot_rows = grp.total_rows
    u_src_w = grp.u_src_w
    u_col_lo = grp.u_col_lo
    idx_cty = "std::int64_t" if grp.dst_idx_dtype == "int64" else "std::int32_t"
    u_cty = lowp_ty if u_is_lowp else "float"
    du_out_cty = lowp_ty if du_out_is_lowp else "float"
    du_item_lowp_flags = (
        du_item_is_lowp if len(du_item_is_lowp) == n_items else (False,) * n_items
    )

    any_dr = any(sl is not None for sl in dr_slots)

    param_decls: list[str] = [
        "std::int64_t n_nodes",
        "std::int64_t n_edges",
        "std::int64_t n_lo",
        "std::int64_t n_hi",
        "std::int32_t e_base",
        "std::int32_t e_lim",
        "int split_w",
        "const std::int32_t* __restrict__ row_ptr",
        "const std::int32_t* __restrict__ csr_valid",
        "const std::int32_t* __restrict__ d_row_counts",
        f"const {idx_cty}* __restrict__ dst_idx",
    ]
    call_args_full: list[str] = [
        "n_nodes",
        "n_edges",
        "0",
        "n_nodes",
        "0",
        "2147483647",
        "split_w",
        "d_rptr",
        "d_rval",
        "d_rcnt",
        "d_dst",
    ]
    call_args_chunk: list[str] = [
        "n_nodes",
        "n_edges",
        "n_lo",
        "n_hi",
        "e_base",
        "e_lim",
        "split_w",
        "d_rptr",
        "d_rval",
        "d_rcnt",
        "d_dst",
    ]
    if u_base_slot is not None and any_dr:
        param_decls.append(f"const {u_cty}* __restrict__ U")
        u_arg = f"reinterpret_cast<const {u_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{u_base_slot}])"
        call_args_full.append(u_arg)
        call_args_chunk.append(u_arg)
    for j in range(n_items):
        param_decls.append(f"const float* __restrict__ dM_{j}")
        dm_arg = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dm_slots[j]}])"
        call_args_full.append(dm_arg)
        call_args_chunk.append(dm_arg)
    for j in range(n_items):
        if r_slots[j] is not None and (grp.du_merged or du_item_slots[j] is not None):
            param_decls.append(f"const float* __restrict__ R_{j}")
            r_arg = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{r_slots[j]}])"
            call_args_full.append(r_arg)
            call_args_chunk.append(r_arg)
    if grp.du_merged and du_out_slot is not None:
        param_decls.append(f"{du_out_cty}* __restrict__ dU_out")
        du_arg = f"reinterpret_cast<{du_out_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{du_out_slot}])"
        call_args_full.append(du_arg)
        call_args_chunk.append(du_arg)
    else:
        for j in range(n_items):
            if du_item_slots[j] is not None:
                item_cty = lowp_ty if du_item_lowp_flags[j] else "float"
                param_decls.append(f"{item_cty}* __restrict__ dU_{j}")
                du_j_arg = f"reinterpret_cast<{item_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{du_item_slots[j]}])"
                call_args_full.append(du_j_arg)
                call_args_chunk.append(du_j_arg)
    for j in range(n_items):
        if dr_slots[j] is not None:
            param_decls.append(f"float* __restrict__ dR_{j}")
            dr_arg = f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dr_slots[j]}])"
            call_args_full.append(dr_arg)
            call_args_chunk.append(dr_arg)

    # Batch all dR reductions after FMAs when register pressure stays <= 16 extra regs.
    can_batch_dr = (tot_rows * b_rep) <= 16
    warps_per_blk = 8
    threads_per_blk = 256
    smem_elems = tot_rows * k_dim
    # In SMEM row-loop mode (not can_batch_dr), stage per-row dR outputs in a tiny
    # 8x32 warp SMEM strip (1024 B) so each item flushes dR in one coalesced burst.
    max_dr_item_stride = max(
        (
            it.m_rows * b_rep
            for it_i, it in enumerate(grp.items)
            if dr_slots[it_i] is not None and u_base_slot is not None
        ),
        default=0,
    )
    use_smem_dr_strip = (
        grp.use_smem
        and (not can_batch_dr)
        and any_dr
        and (0 < max_dr_item_stride <= 32)
        and (
            (smem_elems * 4 + warps_per_blk * max_dr_item_stride * 4)
            <= budget.smem_per_block
        )
    )

    def _emit_edge_body(
        dm_expr_fn: typing.Callable[[int, int, int, int], str],
        dm_dyn_expr_fn: typing.Callable[[int, str, int, int], str] | None,
        e_loc_expr: str,
        ind: str,
        *,
        batch_dr_after_du: bool,
        use_dr_smem: bool = False,
    ) -> list[str]:
        """Emit two-phase per-edge contraction (all FMAs first, then coalesced stores)."""
        lines: list[str] = [f"{ind}const std::int64_t e_loc = {e_loc_expr};"]
        if any_dr and u_base_slot is not None:
            lines.append(
                f"{ind}const std::int64_t u_eb = e_loc * {u_src_w}LL + {u_col_lo}LL;"
            )
            for b in range(b_rep):
                for kc in range(k_chunks):
                    if u_is_lowp:
                        u_ld = f"{lowp_1_to_f}(gqc_ldg_lowp(U + u_eb + {b * k_dim + kc * 32}LL + lane))"
                    else:
                        u_ld = f"__ldg(U + u_eb + {b * k_dim + kc * 32}LL + lane)"
                    lines.append(f"{ind}const float u_{b}_{kc} = {u_ld};")
        if grp.du_merged and du_out_slot is not None:
            for b in range(b_rep):
                for kc in range(k_chunks):
                    lines.append(f"{ind}float du_{b}_{kc} = 0.0f;")

        # Phase 1: Pure FMA compute (zero shuffles / zero global stores inside row loop
        # when batch_dr_after_du is True; when tot_rows * b_rep is large in SMEM mode,
        # emit a #pragma unroll 2 row loop so ptxas cannot hoist all rows' loads into
        # registers and keeps STACK: 0 at high occupancy).
        pending_dr_by_item: dict[int, list[str]] = {}
        flat_row = 0
        for it_i, it in enumerate(grp.items):
            item_has_du = (
                (grp.du_merged and du_out_slot is not None)
                or (du_item_slots[it_i] is not None)
            ) and (r_slots[it_i] is not None)
            item_has_dr = (dr_slots[it_i] is not None) and (u_base_slot is not None)
            r_stride = it.m_rows * b_rep
            if not grp.du_merged and item_has_du:
                for b in range(b_rep):
                    for kc in range(k_chunks):
                        lines.append(f"{ind}float du_{it_i}_{b}_{kc} = 0.0f;")
            if dm_dyn_expr_fn is not None and not batch_dr_after_du and it.m_rows >= 3:
                row_off_i = flat_row
                stage_item_smem = (
                    use_dr_smem and item_has_dr and (r_stride <= max_dr_item_stride)
                )
                lines.append(f"{ind}#pragma unroll 2")
                lines.append(
                    f"{ind}for (int r_loc = 0; r_loc < {it.m_rows}; ++r_loc) {{"
                )
                li = ind + "  "
                if item_has_du:
                    for b in range(b_rep):
                        r_load = (
                            f"__ldg(R_{it_i} + e_loc * {r_stride}LL"
                            f" + static_cast<std::int64_t>(r_loc) * {b_rep}LL + {b}LL)"
                        )
                        if it.alpha_u != 1.0:
                            r_load = f"({r_load} * {_f32_lit(it.alpha_u)})"
                        lines.append(f"{li}const float rv_{b} = {r_load};")
                if item_has_dr:
                    for b in range(b_rep):
                        lines.append(f"{li}float dr_{b} = 0.0f;")
                for kc in range(k_chunks):
                    dm_v = dm_dyn_expr_fn(it_i, "r_loc", row_off_i, kc)
                    if item_has_du or item_has_dr:
                        lines.append(f"{li}const float dmv_{kc} = {dm_v};")
                    if item_has_du:
                        du_pfx = "du" if grp.du_merged else f"du_{it_i}"
                        for b in range(b_rep):
                            lines.append(
                                f"{li}{du_pfx}_{b}_{kc} = fmaf(rv_{b}, dmv_{kc}, {du_pfx}_{b}_{kc});"
                            )
                    if item_has_dr:
                        for b in range(b_rep):
                            lines.append(
                                f"{li}dr_{b} = fmaf(dmv_{kc}, u_{b}_{kc}, dr_{b});"
                            )
                if item_has_dr:
                    row_dr_vars = [f"dr_{b}" for b in range(b_rep)]
                    if stage_item_smem:
                        lines.extend(
                            _emit_warp_transpose_reduce_dr(
                                row_dr_vars,
                                alpha_r=it.alpha_r,
                                store_fn=lambda l_e, v_e: (
                                    f"sm_dr[w_id][r_loc * {b_rep} + {l_e}] = {v_e};"
                                ),
                                tag=f"rl_{it_i}",
                                ind=li,
                            )
                        )
                    else:
                        lines.extend(
                            _emit_warp_transpose_reduce_dr(
                                row_dr_vars,
                                alpha_r=it.alpha_r,
                                store_fn=lambda l_e, v_e, _it=it_i, _rs=r_stride: (
                                    f"dR_{_it}[e_loc * {_rs}LL + static_cast<std::int64_t>(r_loc) * {b_rep}LL + {l_e}] = {v_e};"
                                ),
                                tag=f"rl_{it_i}",
                                ind=li,
                            )
                        )
                lines.append(f"{ind}}}")
                if stage_item_smem:
                    lines.append(f"{ind}__syncwarp();")
                    lines.append(
                        f"{ind}if (lane < {r_stride}) dR_{it_i}[e_loc * {r_stride}LL + lane] = sm_dr[w_id][lane];"
                    )
                    lines.append(f"{ind}__syncwarp();")
                flat_row += it.m_rows
            else:
                for r_loc in range(it.m_rows):
                    if item_has_du:
                        for b in range(b_rep):
                            r_load = f"__ldg(R_{it_i} + e_loc * {r_stride}LL + {r_loc * b_rep + b}LL)"
                            if it.alpha_u != 1.0:
                                r_load = f"({r_load} * {_f32_lit(it.alpha_u)})"
                            lines.append(
                                f"{ind}const float rv_{flat_row}_{b} = {r_load};"
                            )
                    if item_has_dr:
                        for b in range(b_rep):
                            lines.append(f"{ind}float dr_{flat_row}_{b} = 0.0f;")
                    for kc in range(k_chunks):
                        dm_v = dm_expr_fn(it_i, r_loc, flat_row, kc)
                        if item_has_du or item_has_dr:
                            lines.append(
                                f"{ind}const float dmv_{flat_row}_{kc} = {dm_v};"
                            )
                        if item_has_du:
                            du_pfx = "du" if grp.du_merged else f"du_{it_i}"
                            for b in range(b_rep):
                                lines.append(
                                    f"{ind}{du_pfx}_{b}_{kc} = fmaf(rv_{flat_row}_{b}, dmv_{flat_row}_{kc}, {du_pfx}_{b}_{kc});"
                                )
                        if item_has_dr:
                            for b in range(b_rep):
                                lines.append(
                                    f"{ind}dr_{flat_row}_{b} = fmaf(dmv_{flat_row}_{kc}, u_{b}_{kc}, dr_{flat_row}_{b});"
                                )
                    if item_has_dr:
                        if batch_dr_after_du:
                            pending_dr_by_item.setdefault(it_i, []).extend(
                                f"dr_{flat_row}_{b}" for b in range(b_rep)
                            )
                        else:
                            lines.extend(
                                _emit_warp_transpose_reduce_dr(
                                    [f"dr_{flat_row}_{b}" for b in range(b_rep)],
                                    alpha_r=it.alpha_r,
                                    store_fn=lambda l_e, v_e, _it=it_i, _rs=r_stride, _ro=r_loc * b_rep: (
                                        f"dR_{_it}[e_loc * {_rs}LL + {_ro}LL + {l_e}] = {v_e};"
                                    ),
                                    tag=f"u_{flat_row}",
                                    ind=ind,
                                )
                            )
                    flat_row += 1
            if not grp.du_merged and item_has_du:
                lines.append(
                    f"{ind}const std::int64_t du_eb_{it_i} = e_loc * {b_rep * k_dim}LL;"
                )
                for b in range(b_rep):
                    for kc in range(k_chunks):
                        v_du = f"du_{it_i}_{b}_{kc}"
                        if du_item_lowp_flags[it_i]:
                            v_du = f"{lowp_f_to_1}({v_du})"
                        lines.append(
                            f"{ind}dU_{it_i}[du_eb_{it_i} + {b * k_dim + kc * 32}LL + lane] = {v_du};"
                        )
        # Phase 2: Coalesced dU stores first, then coalesced warp transpose-reduce dR stores.
        if grp.du_merged and du_out_slot is not None:
            lines.append(f"{ind}const std::int64_t du_eb = e_loc * {b_rep * k_dim}LL;")
            for b in range(b_rep):
                for kc in range(k_chunks):
                    v_du = f"du_{b}_{kc}"
                    if du_out_is_lowp:
                        v_du = f"{lowp_f_to_1}({v_du})"
                    lines.append(
                        f"{ind}dU_out[du_eb + {b * k_dim + kc * 32}LL + lane] = {v_du};"
                    )
        for it_i, dr_list in pending_dr_by_item.items():
            it = grp.items[it_i]
            r_stride = it.m_rows * b_rep
            lines.extend(
                _emit_warp_transpose_reduce_dr(
                    dr_list,
                    alpha_r=it.alpha_r,
                    store_fn=lambda l_e, v_e, _it=it_i, _rs=r_stride: (
                        f"dR_{_it}[e_loc * {_rs}LL + {l_e}] = {v_e};"
                    ),
                    tag=f"b_{it_i}",
                    ind=ind,
                )
            )
        return lines

    if grp.use_smem:
        smem_load_lines: list[str] = []
        row_off = 0
        for it_i, it in enumerate(grp.items):
            n_el = it.m_rows * k_dim
            smem_load_lines.append(
                f"    for (int _idx = static_cast<int>(threadIdx.x); _idx < {n_el}; _idx += {threads_per_blk}) {{"
                f" sm_dm[{row_off * k_dim} + _idx] = __ldg(dM_{it_i} + n * {n_el}LL + _idx); }}"
            )
            row_off += it.m_rows

        sm_dr_decl = (
            [f"    __shared__ float sm_dr[{warps_per_blk}][{max_dr_item_stride}];"]
            if use_smem_dr_strip
            else []
        )
        csr_body_lines = [
            f"    __shared__ float sm_dm[{smem_elems}];",
            *sm_dr_decl,
            "    if (csr_valid != nullptr && *csr_valid == 0) return;",
            "    const std::int64_t n = n_lo + static_cast<std::int64_t>(blockIdx.x);",
            "    if (n >= n_hi) return;",
            "    std::int32_t eff_e_base = e_base;",
            "    std::int32_t eff_e_lim = e_lim;",
            "    if constexpr (kChunked) {",
            "      if (eff_e_base < 0) {",
            "        const std::int32_t _bn0 = -1 - eff_e_base;",
            "        const std::int32_t _bn1 = eff_e_lim;",
            "        eff_e_base = __ldg(row_ptr + _bn0);",
            "        eff_e_lim = __ldg(row_ptr + _bn1);",
            "        if (eff_e_lim - eff_e_base > static_cast<std::int32_t>(n_edges)) {",
            "          eff_e_lim = eff_e_base + static_cast<std::int32_t>(n_edges);",
            "        }",
            "      }",
            "    }",
            "    const std::int32_t orig_beg = __ldg(row_ptr + n);",
            "    const std::int32_t orig_end = (d_row_counts != nullptr) ? (orig_beg + __ldg(d_row_counts + n)) : __ldg(row_ptr + n + 1);",
            "    const std::int32_t r_beg = kChunked ? ((orig_beg > eff_e_base) ? orig_beg : eff_e_base) : orig_beg;",
            "    const std::int32_t r_end = kChunked ? ((orig_end < eff_e_lim) ? orig_end : eff_e_lim) : orig_end;",
            "    const std::int32_t deg = r_end - r_beg;",
            "    if (deg <= 0) return;",
            *smem_load_lines,
            "    __syncthreads();",
            "    const int w_id = static_cast<int>(threadIdx.x >> 5);",
            f"    const std::int32_t per_w = (deg + {warps_per_blk - 1}) / {warps_per_blk};",
            "    const std::int32_t e_lo = r_beg + w_id * per_w;",
            "    const std::int32_t e_hi = (e_lo + per_w < r_end) ? (e_lo + per_w) : r_end;",
            "    for (std::int32_t e = e_lo; e < e_hi; ++e) {",
            *_emit_edge_body(
                lambda _it, _rl, fr, kc: f"sm_dm[{fr * k_dim + kc * 32} + lane]",
                lambda _it, rv, ro, kc: (
                    f"sm_dm[({ro} + {rv}) * {k_dim} + {kc * 32} + lane]"
                ),
                "static_cast<std::int64_t>(e - eff_e_base)",
                "      ",
                batch_dr_after_du=can_batch_dr,
                use_dr_smem=use_smem_dr_strip,
            ),
            "    }",
        ]
    else:
        reg_load_lines: list[str] = []
        fr = 0
        for it_i, it in enumerate(grp.items):
            m_stride = it.m_rows * k_dim
            for r_loc in range(it.m_rows):
                for kc in range(k_chunks):
                    reg_load_lines.append(
                        f"    const float dm_r_{fr}_{kc} = __ldg(dM_{it_i} + n * {m_stride}LL + {r_loc * k_dim + kc * 32}LL + lane);"
                    )
                fr += 1
        csr_body_lines = [
            "    if (csr_valid != nullptr && *csr_valid == 0) return;",
            "    const std::int64_t band_nodes = n_hi - n_lo;",
            "    if (band_nodes <= 0) return;",
            f"    const std::int64_t warp_global = static_cast<std::int64_t>(blockIdx.x) * {warps_per_blk}LL + static_cast<std::int64_t>(threadIdx.x >> 5);",
            "    const std::int64_t total_warps = band_nodes * static_cast<std::int64_t>(split_w);",
            "    if (warp_global >= total_warps) return;",
            "    const std::int64_t n = n_lo + warp_global / static_cast<std::int64_t>(split_w);",
            "    const int s_id = static_cast<int>(warp_global % static_cast<std::int64_t>(split_w));",
            "    std::int32_t eff_e_base = e_base;",
            "    std::int32_t eff_e_lim = e_lim;",
            "    if constexpr (kChunked) {",
            "      if (eff_e_base < 0) {",
            "        const std::int32_t _bn0 = -1 - eff_e_base;",
            "        const std::int32_t _bn1 = eff_e_lim;",
            "        eff_e_base = __ldg(row_ptr + _bn0);",
            "        eff_e_lim = __ldg(row_ptr + _bn1);",
            "        if (eff_e_lim - eff_e_base > static_cast<std::int32_t>(n_edges)) {",
            "          eff_e_lim = eff_e_base + static_cast<std::int32_t>(n_edges);",
            "        }",
            "      }",
            "    }",
            "    const std::int32_t orig_beg = __ldg(row_ptr + n);",
            "    const std::int32_t orig_end = (d_row_counts != nullptr) ? (orig_beg + __ldg(d_row_counts + n)) : __ldg(row_ptr + n + 1);",
            "    const std::int32_t r_beg = kChunked ? ((orig_beg > eff_e_base) ? orig_beg : eff_e_base) : orig_beg;",
            "    const std::int32_t r_end = kChunked ? ((orig_end < eff_e_lim) ? orig_end : eff_e_lim) : orig_end;",
            "    const std::int32_t deg = r_end - r_beg;",
            "    if (deg <= 0) return;",
            "    const std::int32_t per_w = (deg + split_w - 1) / split_w;",
            "    const std::int32_t e_lo = r_beg + s_id * per_w;",
            "    const std::int32_t e_hi = (e_lo + per_w < r_end) ? (e_lo + per_w) : r_end;",
            "    if (e_lo >= e_hi) return;",
            *reg_load_lines,
            "    for (std::int32_t e = e_lo; e < e_hi; ++e) {",
            *_emit_edge_body(
                lambda _it, _rl, flat_r, kc: f"dm_r_{flat_r}_{kc}",
                None,
                "static_cast<std::int64_t>(e - eff_e_base)",
                "      ",
                batch_dr_after_du=can_batch_dr,
                use_dr_smem=False,
            ),
            "    }",
        ]

    fb_body_lines = [
        "    if (csr_valid != nullptr && *csr_valid != 0) return;",
        f"    const std::int64_t warp_start = static_cast<std::int64_t>(blockIdx.x) * {warps_per_blk}LL + static_cast<std::int64_t>(threadIdx.x >> 5);",
        f"    const std::int64_t warp_stride = static_cast<std::int64_t>(gridDim.x) * {warps_per_blk}LL;",
        "    for (std::int64_t e = warp_start; e < n_edges; e += warp_stride) {",
        "      const std::int64_t n = static_cast<std::int64_t>(dst_idx[e]);",
        "      if (n < 0 || n >= n_nodes) continue;",
        *_emit_edge_body(
            lambda it_i, r_loc, _fr, kc: (
                f"__ldg(dM_{it_i} + n * {grp.items[it_i].m_rows * k_dim}LL + {r_loc * k_dim + kc * 32}LL + lane)"
            ),
            lambda it_i, rv, _ro, kc: (
                f"__ldg(dM_{it_i} + n * {grp.items[it_i].m_rows * k_dim}LL"
                f" + static_cast<std::int64_t>({rv}) * {k_dim}LL + {kc * 32}LL + lane)"
            ),
            "e",
            "      ",
            batch_dr_after_du=can_batch_dr,
            use_dr_smem=False,
        ),
        "    }",
    ]

    max_ctas_by_thr = max(1, budget.max_threads_per_sm // threads_per_blk)
    # In SMEM mode, allow 4 CTAs/SM for narrower K (<= 3 chunks) where
    # #pragma unroll 2 stays <= 64 regs/thread, and cap at 3 CTAs/SM for
    # wider K (>= 4 chunks) so ptxas retains ~80 regs/thread headroom (STACK: 0).
    smem_cta_cap = (3 if k_chunks >= 4 else 4) if grp.use_smem else 4
    smem_bytes_total = tot_rows * k_dim * 4 + (
        warps_per_blk * max_dr_item_stride * 4 if use_smem_dr_strip else 0
    )
    min_ctas = (
        max(
            2,
            min(
                smem_cta_cap,
                max_ctas_by_thr,
                budget.max_blocks_per_sm,
                budget.smem_per_sm // max(1, smem_bytes_total),
            ),
        )
        if grp.use_smem
        else min(4, max_ctas_by_thr)
    )
    ksrc = f"""template <bool kExactCsr, bool kChunked>
__global__ __launch_bounds__({threads_per_blk}, {min_ctas})
void {kname}(
    {("," + chr(10) + "    ").join(param_decls)}) {{
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if constexpr (kExactCsr) {{
{chr(10).join(csr_body_lines)}
  }} else {{
{chr(10).join(fb_body_lines)}
  }}
}}"""

    csr_setup = _csr_ptr_setup_code(
        can_use_auto_csr=can_use_auto_csr, e_sym=grp.e_sym, n_sym=grp.n_sym
    )
    csr_setup_verified = _csr_ptr_setup_code(
        can_use_auto_csr=can_use_auto_csr,
        e_sym=grp.e_sym,
        n_sym=grp.n_sym,
        verified_csr=True,
    )
    args_f = ", ".join(call_args_full)
    args_c = ", ".join(call_args_chunk)

    def _build_bwd_launch(
        *, chunked: bool, band_mode: bool = False, verified_csr: bool = False
    ) -> str:
        kch = "true" if chunked else "false"
        args = args_c if chunked else args_f
        setup = csr_setup_verified if verified_csr else csr_setup
        eb_lines: list[str] = []
        if chunked:
            eb_lines.extend(
                [
                    "      const std::int32_t e_base = static_cast<std::int32_t>(_s0);",
                    "      const std::int32_t e_lim = static_cast<std::int32_t>(_s0 + _s_len);",
                ]
            )
            if band_mode:
                eb_lines.extend(
                    [
                        "      const std::int64_t n_lo = static_cast<std::int64_t>(_n0);",
                        "      const std::int64_t n_hi = static_cast<std::int64_t>(_n1);",
                        "      const std::int64_t band_nodes = n_hi - n_lo;",
                    ]
                )
            else:
                eb_lines.extend(
                    [
                        "      const std::int64_t n_lo = 0;",
                        "      const std::int64_t n_hi = n_nodes;",
                        "      const std::int64_t band_nodes = n_nodes;",
                    ]
                )
        else:
            eb_lines.append("      const std::int64_t band_nodes = n_nodes;")
        if grp.use_smem:
            exact_lines = [
                "        if (band_nodes > 0) {",
                "          const int split_w = 1;",
                f"          {kname}<true, {kch}><<<static_cast<int>(band_nodes), {threads_per_blk}, 0, stream>>>({args});",
                "        }",
            ]
        else:
            split_expr = (
                "((band_nodes < static_cast<std::int64_t>(ctx->sm_count) * 16LL) ? 8 : ((band_nodes < static_cast<std::int64_t>(ctx->sm_count) * 32LL) ? 4 : 2))"
                if (band_mode or not chunked)
                else "((band_nodes < static_cast<std::int64_t>(ctx->sm_count) * 16LL) ? 4 : 2)"
            )
            exact_lines = [
                "        if (band_nodes > 0) {",
                f"          const int split_w = {split_expr};",
                "          const std::int64_t tw = band_nodes * static_cast<std::int64_t>(split_w);",
                f"          const int blks = static_cast<int>((tw + {warps_per_blk - 1}LL) / {warps_per_blk}LL);",
                f"          {kname}<true, {kch}><<<blks, {threads_per_blk}, 0, stream>>>({args});",
                "        }",
            ]
        fb_guard = (
            ""
            if verified_csr
            else f"""
        if (d_rval != nullptr) {{
          const int split_w = 1;
          const int fb_blks = std::min<int>(static_cast<int>((n_edges + {warps_per_blk - 1}LL) / {warps_per_blk}LL), std::max(256, ctx->sm_count * 4));
          {kname}<false, {kch}><<<fb_blks, {threads_per_blk}, 0, stream>>>({args});
        }}"""
        )
        return f"""  {{
    const std::int64_t n_nodes = ctx->sym_extents[{sym_n_id}];
    const std::int64_t n_edges = ctx->sym_extents[{sym_e_id}];
    if (n_nodes > 0 && n_edges > 0) {{
{chr(10).join(eb_lines)}
      const {idx_cty}* d_dst = reinterpret_cast<const {idx_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_slot}]);
{chr(10).join(setup)}
      if (csr_ready) {{
{chr(10).join(exact_lines)}{fb_guard}
      }} else {{
        const int split_w = 1;
        const int fb_blks = std::min<int>(static_cast<int>((n_edges + {warps_per_blk - 1}LL) / {warps_per_blk}LL), std::max(256, ctx->sm_count * 4));
        {kname}<false, {kch}><<<fb_blks, {threads_per_blk}, 0, stream>>>({args});
      }}
    }}
  }}"""

    return (
        ksrc,
        _build_bwd_launch(chunked=False, band_mode=False, verified_csr=False),
        _build_bwd_launch(chunked=True, band_mode=False, verified_csr=False),
        _build_bwd_launch(chunked=True, band_mode=True, verified_csr=True),
        _build_bwd_launch(chunked=True, band_mode=True, verified_csr=False),
    )
