"""Channel-parallel subwarp register lowering for general E-axis CSR dematerialization.

When a fused ``GeneralEdgeDematMatch`` has wide per-edge channel dimensions
(e.g. ``W > 32``), assigning one thread per edge forces each thread to execute
all ``W`` channels sequentially and maintain ``W`` float accumulators in shared
memory (often 24--48 KiB/block, collapsing SM occupancy to 4--8 warps/SM and
spilling backward registers).

This module implements a general, model-agnostic **channel-sharded subwarp**
lowering where ``EW`` consecutive lanes (``EW in {4, 8}`` selected from output
width and ``CudaTargetInfo``) cooperate in lockstep on the **same active edge**:

1. **Zero Verlet-skin divergence**: all ``EW`` lanes inspect the same neighbor
   index and evaluate the exact same cutoff test ``r2 < rcut_sq`` in lockstep.
2. **Phase-tracked channel sharding** (:class:`LanePlacement`):
   - ``Replicated``: small/geometry/angular tensors held identically by all
     ``EW`` lanes with zero communication.
   - ``Sharded(axis, phase)``: wide channel tensors distributed across lanes so
     lane ``l_ch`` owns indices ``c = ((l_ch - phase) & (EW - 1)) + t * EW``
     (``t = 0 .. ceil(C / EW) - 1``). Wide splines, table selects, elementwise
     chains, outer products, aligned slices/concats, and non-sharded-axis
     reductions run in 100% lockstep with ``EW``x fewer instructions, ``EW``x
     fewer registers, and coalesced memory loads.
   - ``PartialSum`` (reverse-AD linearity): any backward reduction collapsing
     the sharded axis (e.g. angular or radial derivatives) stays distributed
     as a lane-partial sum across linear backward ops, deferring the subwarp
     shuffle all the way to a single 3-float reduction on ``edge_grad (gx, gy, gz)``.
3. **Zero SMEM accumulators & coalesced I/O**:
   - Forward accumulates each lane's ``ceil(W / EW)`` channels strictly in
     registers (0 bytes SMEM) and stores directly to ``d_Out`` with coalesced
     writes (zero end-of-row shuffles).
   - Backward loads each lane's ``ceil(W / EW)`` adjoints directly into
     registers (0 bytes SMEM) and issues coalesced 3-lane force ``atomicAdd``.

If any step in the matched subgraph violates the sharding invariants or exceeds
the register budget, analysis returns ``None`` and the caller falls back
transparently to the scalar per-edge CSR emitter.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from .cuda_dynamic_bss_inline_edge import (
    _f32_lit,
    _f64_lit,
    _is_static_step,
    _ravel,
    _resolve_static_offset,
    _resolve_static_view_root,
    _scalar_step_shape_1,
    _uniform_val_to_float,
    _unravel,
)

if typing.TYPE_CHECKING:
    from .cuda_dynamic_edge_demat import GeneralEdgeDematMatch
    from .cuda_resident_dynamic_plan import SymDim


@dataclass(frozen=True)
class LanePlacement:
    """Lane placement for one per-edge tensor across an ``EW``-lane subwarp."""

    kind: str  # "replicated", "sharded", or "partial_sum"
    axis: int = -1  # 1-based axis into (1, *tail) when kind == "sharded"
    phase: int = 0  # lane = (phase + c) % EW when kind == "sharded"


@dataclass(frozen=True)
class ScatterPiece:
    """One unflattened sub-piece of a wide scatter payload (or bwd gather)."""

    scatter_idx: int
    offset: int  # flat offset within d_Out_{scatter_idx}[i, ...]
    step_id: int  # unflattened step id (before final reshape/concat)
    outer_size: int  # product of axes before sharded axis (1 if 1D)
    chan_extent: int  # extent along sharded axis (or total width if replicated)
    placement: LanePlacement
    dtype: str


@dataclass(frozen=True)
class BwdGatherPiece:
    """One unflattened slice/reshape consumer of a wide backward gather."""

    gather_idx: int
    offset: int
    consumer_step: int  # step id directly fed by loaded register array
    outer_size: int
    chan_extent: int
    placement: LanePlacement
    dtype: str


@dataclass(frozen=True)
class SubwarpDematPlan:
    """Verified channel-sharded subwarp lowering plan for forward + backward."""

    ew: int
    fwd_pieces: tuple[ScatterPiece, ...]
    bwd_pieces: tuple[BwdGatherPiece, ...]
    fwd_placements: dict[int, LanePlacement]
    bwd_placements: dict[int, LanePlacement]
    fwd_topo: tuple[int, ...]
    bwd_topo: tuple[int, ...]
    max_fwd_acc_regs: int
    max_bwd_dout_regs: int


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _peel_scatter_pieces(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    payload_step: int,
    scatter_idx: int,
    base_offset: int,
    dtype: str,
    fwd_set: set[int],
) -> list[tuple[int, int, int, tuple[int, ...], str]]:
    """Recursively peel top-level ``concat`` and flattening ``reshape`` from a scatter payload.

    Returns list of ``(scatter_idx, flat_offset, step_id, shape_1, dtype)`` where
    ``shape_1`` is ``(1, *tail)``.
    """
    st = plan.steps[payload_step]
    sh1 = _scalar_step_shape_1(sym_shapes, payload_step)
    if st.node.op == "stop_gradient" and st.inputs[0] in fwd_set:
        return _peel_scatter_pieces(
            plan, sym_shapes, st.inputs[0], scatter_idx, base_offset, dtype, fwd_set
        )
    if (
        st.node.op == "concat"
        and len(sh1) == 2
        and int(st.node.attrs.get("axis", -1)) == 1
        and all(ch in fwd_set for ch in st.inputs)
    ):
        out: list[tuple[int, int, int, tuple[int, ...], str]] = []
        cursor = base_offset
        for ch in st.inputs:
            ch_sh1 = _scalar_step_shape_1(sym_shapes, ch)
            out.extend(
                _peel_scatter_pieces(
                    plan, sym_shapes, ch, scatter_idx, cursor, dtype, fwd_set
                )
            )
            cursor += int(prod(ch_sh1))
        return out
    if st.node.op == "reshape" and st.inputs[0] in fwd_set:
        in_s = st.inputs[0]
        in_sh1 = _scalar_step_shape_1(sym_shapes, in_s)
        # Preserve multi-axis outer-product shapes like (1, M, C) -> (1, M*C)
        # as well as (1,) -> (1, 1).
        if len(in_sh1) >= len(sh1) or (len(in_sh1) == 1 and int(prod(sh1)) == 1):
            return [(scatter_idx, base_offset, in_s, in_sh1, dtype)]
    return [(scatter_idx, base_offset, payload_step, sh1, dtype)]


def _analyze_subwarp_plan(
    m: GeneralEdgeDematMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    ew: int,
    max_acc_regs_per_lane: int = 40,
    fwd_only: bool = False,
) -> SubwarpDematPlan | None:
    """Infer verified forward + backward channel-sharded placements for subwarp width ``ew``."""
    assert ew in (2, 4, 8)
    fwd_set = set(m.fwd_edge_steps)
    ext_fwd = {
        x
        for x in (m.edge_vec_step, m.dst_type_e_step, m.src_type_e_step)
        if x is not None
    }

    # 1. Peel scatter payloads into natural (outer, chan) pieces.
    raw_fwd_pieces: list[tuple[int, int, int, tuple[int, ...], str]] = []
    for sc_i, sc in enumerate(m.fwd_scatters):
        if sc.dtype == "float32" and sc.width > 16:
            raw_fwd_pieces.extend(
                _peel_scatter_pieces(
                    plan, sym_shapes, sc.payload_step, sc_i, 0, sc.dtype, fwd_set
                )
            )
        else:
            sh1 = _scalar_step_shape_1(sym_shapes, sc.payload_step)
            raw_fwd_pieces.append((sc_i, 0, sc.payload_step, sh1, sc.dtype))

    # Assign target placement for each scatter piece: trailing dim >= 2 on f32
    # scatters becomes Sharded(last_axis, phase=0) if at least one piece has C >= ew.
    has_wide_piece = any(
        dt == "float32" and len(sh1) >= 2 and sh1[-1] >= ew
        for (_, _, _, sh1, dt) in raw_fwd_pieces
    )
    if not has_wide_piece:
        return None

    fwd_pieces_list: list[ScatterPiece] = []
    piece_steps_needed: set[int] = set()
    fwd_demand: dict[int, LanePlacement] = {}
    max_fwd_acc_regs = 0
    for sc_i, off, sid, sh1, dt in raw_fwd_pieces:
        piece_steps_needed.add(sid)
        if dt == "float32" and len(sh1) >= 2 and sh1[-1] >= 2:
            c_ext = int(sh1[-1])
            outer = int(prod(sh1[:-1]))
            pl = LanePlacement("sharded", axis=len(sh1) - 1, phase=0)
            max_fwd_acc_regs += outer * _ceil_div(c_ext, ew)
        else:
            c_ext = int(prod(sh1))
            outer = 1
            pl = LanePlacement("replicated")
            max_fwd_acc_regs += c_ext * (2 if dt == "float64" else 1)
        fwd_pieces_list.append(
            ScatterPiece(
                scatter_idx=sc_i,
                offset=off,
                step_id=sid,
                outer_size=outer,
                chan_extent=c_ext,
                placement=pl,
                dtype=dt,
            )
        )
        prev = fwd_demand.get(sid)
        if prev is not None and prev != pl:
            return None
        fwd_demand[sid] = pl

    if max_fwd_acc_regs > max_acc_regs_per_lane:
        return None

    # 2. Collect live forward steps feeding the peeled scatter pieces.
    live_fwd: set[int] = set()
    stk = list(piece_steps_needed)
    while stk:
        cur = stk.pop()
        if cur in live_fwd or cur not in fwd_set:
            continue
        live_fwd.add(cur)
        if cur in ext_fwd:
            continue
        for ch in plan.steps[cur].inputs:
            if ch in fwd_set:
                stk.append(ch)
    fwd_topo = tuple(sorted(live_fwd))

    # 3. Propagate Sharded demand backward through forward DAG.
    def _request_fwd(s: int, pl: LanePlacement) -> bool:
        if s not in live_fwd:
            return True
        if s in ext_fwd:
            return pl.kind == "replicated"
        prev = fwd_demand.get(s)
        if prev is None:
            fwd_demand[s] = pl
            return True
        if prev == pl:
            return True
        # Replicated can always satisfy a broadcast/sharded demand if small,
        # whereas conflicting sharded axes/phases reject cleanly.
        if prev.kind == "sharded" and pl.kind == "sharded":
            return False
        # Upgrade to replicated if both replicated and sharded consumers exist
        # and the tensor is small enough to replicate.
        w_s = int(prod(_scalar_step_shape_1(sym_shapes, s)))
        if w_s <= 32:
            fwd_demand[s] = LanePlacement("replicated")
            return True
        return False

    for s in reversed(fwd_topo):
        if s in ext_fwd:
            continue
        pl = fwd_demand.get(s, LanePlacement("replicated"))
        fwd_demand[s] = pl
        st = plan.steps[s]
        op = st.node.op
        a = st.node.attrs
        sh1 = _scalar_step_shape_1(sym_shapes, s)

        if pl.kind == "replicated":
            if op == "slice" and int(prod(sh1)) <= 8:
                # A tiny replicated slice of a wider tensor (e.g. extracting
                # scalar gates from a 32/40-channel radial spline) does not
                # force its input to replicated; if wider consumers shard the
                # input, the slice broadcasts via __shfl_sync, otherwise the
                # input defaults to replicated.
                ch = st.inputs[0]
                if (
                    ch in live_fwd
                    and int(prod(_scalar_step_shape_1(sym_shapes, ch))) > 8
                ):
                    continue
            for ch in st.inputs:
                if ch in live_fwd and not _request_fwd(ch, LanePlacement("replicated")):
                    return None
            continue

        # pl.kind == "sharded"
        ax = pl.axis
        ph = pl.phase
        if op in ("stop_gradient",):
            if not _request_fwd(st.inputs[0], pl):
                return None
        elif op == "reshape":
            ch = st.inputs[0]
            ch_sh1 = _scalar_step_shape_1(sym_shapes, ch)
            # Only preserve sharding if trailing axis extent matches.
            if ax == len(sh1) - 1 and len(ch_sh1) >= 2 and ch_sh1[-1] == sh1[-1]:
                if not _request_fwd(ch, LanePlacement("sharded", len(ch_sh1) - 1, ph)):
                    return None
            else:
                return None
        elif op == "broadcast":
            ch = st.inputs[0]
            b_axes = tuple(int(x) for x in a["axes"])
            if ax in b_axes:
                src_ax = b_axes.index(ax)
                if not _request_fwd(ch, LanePlacement("sharded", src_ax, ph)):
                    return None
            else:
                # Broadcast creates the sharded axis from a replicated tensor!
                if not _request_fwd(ch, LanePlacement("replicated")):
                    return None
        elif op == "transpose":
            ch = st.inputs[0]
            perm = tuple(int(x) for x in a["axes"])
            src_ax = perm[ax]
            if not _request_fwd(ch, LanePlacement("sharded", src_ax, ph)):
                return None
        elif op == "slice":
            ch = st.inputs[0]
            ranges = a["ranges"]
            start_ax = int(ranges[ax][0])
            # Aligned slices keep zero-shuffle direct lane indexing; unaligned
            # slices (start_ax % ew != 0) keep ch at phase=0 and use 2-cycle
            # convergent __shfl_sync in the emitter, avoiding phase conflicts
            # when a shared spline/embedding is sliced at multiple offsets.
            if start_ax % ew == 0:
                src_ph = (ph - start_ax) % ew
            elif ph == 0:
                src_ph = 0
            else:
                return None
            if not _request_fwd(ch, LanePlacement("sharded", ax, src_ph)):
                return None
        elif op == "concat":
            ax_c = int(a["axis"])
            if ax_c == ax:
                off_c = 0
                for _ci, ch in enumerate(st.inputs):
                    ch_sh1 = _scalar_step_shape_1(sym_shapes, ch)
                    ext_c = int(ch_sh1[ax_c])
                    if off_c % ew != 0:
                        return None
                    if not _request_fwd(
                        ch, LanePlacement("sharded", ax, (ph + off_c) % ew)
                    ):
                        return None
                    off_c += ext_c
            else:
                for ch in st.inputs:
                    if not _request_fwd(ch, pl):
                        return None
        elif op == "cubic_spline_1d":
            if ax != 1 or ph != 0:
                return None
            if not _request_fwd(st.inputs[0], LanePlacement("replicated")):
                return None
        elif op == "runtime_indexed_select":
            if ax < 1 or ph != 0:
                return None
            for ix in st.inputs[1:]:
                if not _request_fwd(ix, LanePlacement("replicated")):
                    return None
        elif op == "einsum":
            if ax != 1 or ph != 0:
                return None
            in0_s, in1_s = st.inputs
            e_in_s = in0_s if not _is_static_step(sym_shapes[in0_s]) else in1_s
            k_dim = int(prod(_scalar_step_shape_1(sym_shapes, e_in_s)))
            # Request sharded input when K >= ew and K <= 64, else replicated.
            if k_dim >= ew and k_dim <= 64:
                if not _request_fwd(e_in_s, LanePlacement("sharded", 1, 0)):
                    return None
            elif k_dim <= 32:
                if not _request_fwd(e_in_s, LanePlacement("replicated")):
                    return None
            else:
                return None
        elif op == "reduce":
            ch = st.inputs[0]
            ch_sh1 = _scalar_step_shape_1(sym_shapes, ch)
            red_axes = {int(x) for x in a["axes"]}
            kept_axes = [i_ax for i_ax in range(len(ch_sh1)) if i_ax not in red_axes]
            if ax < len(kept_axes):
                src_ax = kept_axes[ax]
                if not _request_fwd(ch, LanePlacement("sharded", src_ax, ph)):
                    return None
            else:
                return None
        elif op in (
            "add",
            "multiply",
            "divide",
            "where",
            "maximum",
            "minimum",
            "sqrt",
            "power",
            "tanh",
            "exp",
            "expm1",
            "log",
            "log1p",
            "sin",
            "cos",
            "abs",
            "clip",
            "cast",
            "compare",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
            "logical_and",
            "logical_or",
            "logical_not",
        ):
            for ch in st.inputs:
                if ch not in live_fwd:
                    continue
                ch_sh1 = _scalar_step_shape_1(sym_shapes, ch)
                if len(ch_sh1) == len(sh1) and ch_sh1[ax] == sh1[ax]:
                    # Keep broadcast-from-replicated inputs replicated!
                    ch_st = plan.steps[ch]
                    if ch_st.node.op == "broadcast" and ax not in tuple(
                        int(x) for x in ch_st.node.attrs["axes"]
                    ):
                        if not _request_fwd(ch, LanePlacement("replicated")):
                            return None
                    else:
                        if not _request_fwd(ch, pl):
                            return None
                else:
                    return None
        else:
            return None

    # 4. Forward-pass verification & adjustment of forward placements.
    fwd_placements: dict[int, LanePlacement] = {}
    for s in fwd_topo:
        if s in ext_fwd:
            fwd_placements[s] = LanePlacement("replicated")
            continue
        st = plan.steps[s]
        op = st.node.op
        sh1 = _scalar_step_shape_1(sym_shapes, s)
        pl = fwd_demand[s]
        if pl.kind == "sharded":
            # Verify inputs support this sharded op cleanly.
            if op == "broadcast":
                ch = st.inputs[0]
                b_axes = tuple(int(x) for x in st.node.attrs["axes"])
                if pl.axis not in b_axes:
                    # Broadcast of replicated tensor along sharded axis -> keep replicated!
                    fwd_placements[s] = LanePlacement("replicated")
                    continue
                if (
                    fwd_placements.get(ch, LanePlacement("replicated")).kind
                    != "sharded"
                ):
                    fwd_placements[s] = LanePlacement("replicated")
                    continue
            elif op in ("add", "multiply", "divide", "where", "maximum", "minimum"):
                e_ins = [ch for ch in st.inputs if ch in live_fwd]
                if not any(fwd_placements[ch].kind == "sharded" for ch in e_ins):
                    fwd_placements[s] = LanePlacement("replicated")
                    continue
                for ch in e_ins:
                    cpl = fwd_placements[ch]
                    if cpl.kind == "sharded" and cpl != pl:
                        return None
            elif op == "concat":
                ax_c = int(st.node.attrs["axis"])
                if ax_c == pl.axis:
                    off_c = 0
                    for ch in st.inputs:
                        if ch in live_fwd:
                            cpl = fwd_placements[ch]
                            if cpl != LanePlacement(
                                "sharded", pl.axis, (pl.phase + off_c) % ew
                            ):
                                return None
                        off_c += int(_scalar_step_shape_1(sym_shapes, ch)[ax_c])
            elif op == "slice":
                ch = st.inputs[0]
                if ch in live_fwd:
                    cpl = fwd_placements[ch]
                    if cpl.kind != "sharded" or cpl.axis != pl.axis:
                        return None
            elif op == "reshape":
                ch = st.inputs[0]
                if ch in live_fwd:
                    cpl = fwd_placements[ch]
                    if cpl.kind != "sharded":
                        return None
            elif op == "reduce":
                ch = st.inputs[0]
                if ch in live_fwd:
                    cpl = fwd_placements[ch]
                    red_axes = {int(x) for x in st.node.attrs["axes"]}
                    if cpl.kind != "sharded" or cpl.axis in red_axes:
                        return None
            elif op == "einsum":
                in0_s, in1_s = st.inputs
                e_in_s = in0_s if not _is_static_step(sym_shapes[in0_s]) else in1_s
                k_dim = int(prod(_scalar_step_shape_1(sym_shapes, e_in_s)))
                if k_dim > 64:
                    return None
        else:
            # Replicated op must not consume a sharded input unless op == reduce
            # collapsing that axis or a small replicated slice (broadcast via __shfl_sync).
            for ch in st.inputs:
                if ch in live_fwd and fwd_placements[ch].kind == "sharded":
                    if op == "reduce":
                        red_axes = {int(x) for x in st.node.attrs["axes"]}
                        if fwd_placements[ch].axis not in red_axes:
                            return None
                    elif (
                        op == "slice"
                        and int(prod(sh1)) <= 8
                        and fwd_placements[ch].phase == 0
                    ):
                        pass
                    else:
                        return None
        fwd_placements[s] = pl

    # Re-check that every sharded scatter piece actually stayed sharded.
    final_fwd_pieces: list[ScatterPiece] = []
    for sp in fwd_pieces_list:
        actual_pl = fwd_placements[sp.step_id]
        if sp.placement.kind == "sharded" and actual_pl != sp.placement:
            return None
        final_fwd_pieces.append(sp)

    if fwd_only:
        return SubwarpDematPlan(
            ew=ew,
            fwd_pieces=tuple(final_fwd_pieces),
            bwd_pieces=(),
            fwd_placements=fwd_placements,
            bwd_placements={},
            fwd_topo=tuple(fwd_topo),
            bwd_topo=(),
            max_fwd_acc_regs=max_fwd_acc_regs,
            max_bwd_dout_regs=0,
        )

    # 5. Analyze backward graph: peel wide bwd_gathers into slice -> reshape pieces.
    bwd_gather_map = {g.gather_step: (g_i, g) for g_i, g in enumerate(m.bwd_gathers)}
    pool = set(m.fwd_edge_steps) | set(m.bwd_edge_steps)
    live_bwd: set[int] = set()
    stk = [m.edge_grad_step]
    while stk:
        cur = stk.pop()
        if cur in live_bwd or cur in bwd_gather_map or cur not in pool:
            continue
        live_bwd.add(cur)
        for ch in plan.steps[cur].inputs:
            stk.append(ch)
    bwd_topo_all = tuple(sorted(live_bwd))

    # Map consumers of each wide bwd_gather (slice -> optional reshape) directly
    # to register-loaded BwdGatherPieces so zero SMEM is needed for dOut!
    bwd_consumers: dict[int, list[int]] = {s: [] for s in bwd_topo_all}
    for g_s in bwd_gather_map:
        bwd_consumers[g_s] = []
    for s in bwd_topo_all:
        for ch in plan.steps[s].inputs:
            if ch in bwd_consumers:
                bwd_consumers[ch].append(s)

    bwd_pieces_list: list[BwdGatherPiece] = []
    bwd_piece_steps: set[int] = set()
    peeled_bwd_view_steps: set[int] = set()
    max_bwd_dout_regs = 0

    for g_i, g in enumerate(m.bwd_gathers):
        gs = g.gather_step
        if gs not in bwd_consumers or not bwd_consumers[gs]:
            continue
        if g.d_out_uniform_const is not None or g.dtype == "float64" or g.width <= 16:
            # Scalar / narrow backward gather -> PartialSum (loaded on l_ch == 0 only!).
            bwd_pieces_list.append(
                BwdGatherPiece(
                    gather_idx=g_i,
                    offset=0,
                    consumer_step=gs,
                    outer_size=1,
                    chan_extent=g.width,
                    placement=LanePlacement("partial_sum"),
                    dtype=g.dtype,
                )
            )
            bwd_piece_steps.add(gs)
            max_bwd_dout_regs += g.width * (2 if g.dtype == "float64" else 1)
            continue

        # Wide float32 bwd gather: every consumer must be a 1D slice along axis 1.
        for c_sl in bwd_consumers[gs]:
            cst = plan.steps[c_sl]
            if cst.node.op != "slice":
                return None
            ranges = cst.node.attrs["ranges"]
            if len(ranges) != 2:
                return None
            sl_start, sl_end = int(ranges[1][0]), int(ranges[1][1])
            sl_w = sl_end - sl_start
            # Follow single reshape consumer (e.g. (E, 48) -> (E, 3, 16)) if present.
            c_after = bwd_consumers.get(c_sl, [])
            if len(c_after) == 1 and plan.steps[c_after[0]].node.op == "reshape":
                r_step = c_after[0]
                r_sh1 = _scalar_step_shape_1(sym_shapes, r_step)
                peeled_bwd_view_steps.add(c_sl)
                target_step = r_step
                target_sh1 = r_sh1
            else:
                target_step = c_sl
                target_sh1 = _scalar_step_shape_1(sym_shapes, c_sl)

            if len(target_sh1) >= 2 and target_sh1[-1] >= 2:
                c_ext = int(target_sh1[-1])
                outer = int(prod(target_sh1[:-1]))
                if outer * c_ext != sl_w:
                    return None
                pl = LanePlacement("sharded", axis=len(target_sh1) - 1, phase=0)
                max_bwd_dout_regs += outer * _ceil_div(c_ext, ew)
            else:
                c_ext = sl_w
                outer = 1
                pl = LanePlacement("partial_sum")
                max_bwd_dout_regs += c_ext
            bwd_pieces_list.append(
                BwdGatherPiece(
                    gather_idx=g_i,
                    offset=sl_start,
                    consumer_step=target_step,
                    outer_size=outer,
                    chan_extent=c_ext,
                    placement=pl,
                    dtype=g.dtype,
                )
            )
            bwd_piece_steps.add(target_step)

    if max_bwd_dout_regs > max_acc_regs_per_lane:
        return None

    # 6. Infer backward placements in topological order.
    bwd_placements: dict[int, LanePlacement] = {}
    for bp in bwd_pieces_list:
        bwd_placements[bp.consumer_step] = bp.placement

    # Filter peeled view steps from bwd_topo.
    bwd_topo = tuple(
        s
        for s in bwd_topo_all
        if s not in peeled_bwd_view_steps and s not in bwd_piece_steps
    )
    # Include all forward steps needed by bwd_topo (keep their exact fwd placement!).
    for s in bwd_topo:
        if s in ext_fwd:
            bwd_placements[s] = LanePlacement("replicated")
            continue
        if s in fwd_placements:
            bwd_placements[s] = fwd_placements[s]
            continue

        st = plan.steps[s]
        op = st.node.op
        a = st.node.attrs
        sh1 = _scalar_step_shape_1(sym_shapes, s)
        # Forward-only steps needed only in backward (e.g. cubic_spline_1d deriv=1!)
        # check if inputs are replicated and op is spline/select.
        e_ins = [ch for ch in st.inputs if ch in bwd_placements]
        in_pls = [bwd_placements[ch] for ch in e_ins]

        if op == "cubic_spline_1d":
            c_ext = int(sh1[1])
            if c_ext >= ew and in_pls == [LanePlacement("replicated")]:
                bwd_placements[s] = LanePlacement("sharded", 1, 0)
                continue
            elif all(p.kind == "replicated" for p in in_pls):
                bwd_placements[s] = LanePlacement("replicated")
                continue
            return None

        if op == "runtime_indexed_select":
            c_ext = int(sh1[-1]) if len(sh1) >= 2 else 1
            if c_ext >= ew and all(p.kind == "replicated" for p in in_pls):
                bwd_placements[s] = LanePlacement("sharded", len(sh1) - 1, 0)
                continue
            if all(p.kind == "replicated" for p in in_pls):
                bwd_placements[s] = LanePlacement("replicated")
                continue
            return None

        if all(p.kind == "replicated" for p in in_pls):
            bwd_placements[s] = LanePlacement("replicated")
            continue

        # Any sharded or partial_sum input:
        if op in ("stop_gradient", "cast"):
            bwd_placements[s] = in_pls[0]
            continue

        if op == "reshape":
            p0 = in_pls[0]
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            if p0.kind == "sharded":
                in_sh1 = _scalar_step_shape_1(sym_shapes, e_ins[0])
                if (
                    p0.axis == len(in_sh1) - 1
                    and len(sh1) >= 2
                    and sh1[-1] == in_sh1[-1]
                ):
                    bwd_placements[s] = LanePlacement("sharded", len(sh1) - 1, p0.phase)
                    continue
            return None

        if op == "broadcast":
            p0 = in_pls[0]
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            if p0.kind == "sharded":
                b_axes = tuple(int(x) for x in a["axes"])
                bwd_placements[s] = LanePlacement("sharded", b_axes[p0.axis], p0.phase)
                continue
            return None

        if op == "transpose":
            p0 = in_pls[0]
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            if p0.kind == "sharded":
                perm = tuple(int(x) for x in a["axes"])
                bwd_placements[s] = LanePlacement(
                    "sharded", perm.index(p0.axis), p0.phase
                )
                continue
            return None

        if op == "slice":
            p0 = in_pls[0]
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            if p0.kind == "sharded":
                start_ax = int(a["ranges"][p0.axis][0])
                if start_ax % ew != 0:
                    return None
                bwd_placements[s] = LanePlacement(
                    "sharded", p0.axis, (p0.phase + start_ax) % ew
                )
                continue
            return None

        if op in ("gather", "indexed_gather"):
            p0 = in_pls[0]
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            return None

        if op == "concat":
            ax_c = int(a["axis"])
            if all(p.kind in ("partial_sum", "replicated") for p in in_pls):
                bwd_placements[s] = LanePlacement("partial_sum")
                continue
            if all(p.kind == "sharded" for p in in_pls):
                ax0 = in_pls[0].axis
                if ax_c == ax0:
                    off_c = 0
                    ph0 = in_pls[0].phase
                    for ch in st.inputs:
                        if ch in bwd_placements and (
                            off_c % ew != 0
                            or bwd_placements[ch]
                            != LanePlacement("sharded", ax0, (ph0 + off_c) % ew)
                        ):
                            return None
                        off_c += int(_scalar_step_shape_1(sym_shapes, ch)[ax_c])
                    bwd_placements[s] = LanePlacement("sharded", ax0, ph0)
                    continue
                elif all(p == in_pls[0] for p in in_pls):
                    bwd_placements[s] = in_pls[0]
                    continue
            return None

        if op == "scatter_add":
            p0 = in_pls[0]
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            if p0.kind == "sharded":
                ax_s = int(a["axis"])
                pos = tuple(int(x) for x in a["positions"])
                if ax_s == p0.axis and pos:
                    start_p = pos[0]
                    if (
                        start_p % ew == 0
                        and all(pos[k] == start_p + k for k in range(len(pos)))
                        and p0.phase == 0
                    ):
                        bwd_placements[s] = LanePlacement("sharded", ax_s, 0)
                        continue
            return None

        if op == "reduce":
            p0 = in_pls[0]
            red_axes = {int(x) for x in a["axes"]}
            if p0.kind == "partial_sum":
                bwd_placements[s] = p0
                continue
            if p0.kind == "sharded":
                if p0.axis in red_axes:
                    # Collapsing the sharded axis yields a zero-shuffle PartialSum!
                    bwd_placements[s] = LanePlacement("partial_sum")
                    continue
                new_ax = sum(1 for x in range(p0.axis) if x not in red_axes)
                bwd_placements[s] = LanePlacement("sharded", new_ax, p0.phase)
                continue
            return None

        if op == "einsum":
            in0_s, in1_s = st.inputs
            e_in_s = in0_s if not _is_static_step(sym_shapes[in0_s]) else in1_s
            p_in = bwd_placements[e_in_s]
            m_dim = int(prod(sh1))
            if (
                p_in.kind == "sharded"
                and p_in.axis == 1
                and m_dim >= ew
                and m_dim <= 64
            ):
                bwd_placements[s] = LanePlacement("sharded", 1, 0)
                continue
            if p_in.kind == "partial_sum" and m_dim <= 64:
                bwd_placements[s] = LanePlacement("partial_sum")
                continue
            return None

        if op == "add":
            sharded_pls = {p for p in in_pls if p.kind == "sharded"}
            if sharded_pls:
                if len(sharded_pls) != 1 or any(
                    p.kind == "partial_sum" for p in in_pls
                ):
                    return None
                # Replicated inputs in add with Sharded are only safe if 0 or broadcast.
                bwd_placements[s] = next(iter(sharded_pls))
                continue
            # All inputs are partial_sum or replicated (replicated nonzero terms
            # are only added on lane 0 in the emitter!).
            bwd_placements[s] = LanePlacement("partial_sum")
            continue

        if op == "multiply":
            p0 = bwd_placements.get(st.inputs[0], LanePlacement("replicated"))
            p1 = bwd_placements.get(st.inputs[1], LanePlacement("replicated"))
            kinds = {p0.kind, p1.kind}
            if kinds == {"sharded"}:
                if p0 != p1:
                    return None
                bwd_placements[s] = p0
                continue
            if kinds == {"sharded", "replicated"}:
                bwd_placements[s] = p0 if p0.kind == "sharded" else p1
                continue
            if kinds == {"partial_sum", "replicated"}:
                bwd_placements[s] = LanePlacement("partial_sum")
                continue
            if kinds == {"partial_sum", "sharded"}:
                # Materialize partial_sum -> replicated via subwarp_allsum before
                # multiplying by a sharded primal!
                bwd_placements[s] = p0 if p0.kind == "sharded" else p1
                continue
            return None

        if op == "divide":
            p0 = bwd_placements.get(st.inputs[0], LanePlacement("replicated"))
            p1 = bwd_placements.get(st.inputs[1], LanePlacement("replicated"))
            if p1.kind != "replicated":
                return None
            if p0.kind in ("sharded", "partial_sum"):
                bwd_placements[s] = p0
                continue
            return None

        if op == "where":
            pc = bwd_placements.get(st.inputs[0], LanePlacement("replicated"))
            p1 = bwd_placements.get(st.inputs[1], LanePlacement("replicated"))
            p2 = bwd_placements.get(st.inputs[2], LanePlacement("replicated"))
            if pc.kind == "partial_sum":
                return None
            if pc.kind == "sharded":
                if (p1.kind == "sharded" and p1 != pc) or (
                    p2.kind == "sharded" and p2 != pc
                ):
                    return None
                if p1.kind == "partial_sum" or p2.kind == "partial_sum":
                    return None
                bwd_placements[s] = pc
                continue
            # pc is replicated
            if p1.kind == "sharded" or p2.kind == "sharded":
                sh_p = p1 if p1.kind == "sharded" else p2
                if (p1.kind == "sharded" and p1 != sh_p) or (
                    p2.kind == "sharded" and p2 != sh_p
                ):
                    return None
                if p1.kind == "partial_sum" or p2.kind == "partial_sum":
                    return None
                bwd_placements[s] = sh_p
                continue
            bwd_placements[s] = LanePlacement("partial_sum")
            continue

        if op == "scaled_bilinear":
            # (a * b - c * d) / (e * f): denominators e, f must be replicated;
            # each numerator product (a, b) and (c, d) may contain at most one
            # partial_sum (or sharded) factor and must be linear in it.
            p_all = [
                bwd_placements.get(ch, LanePlacement("replicated")) for ch in st.inputs
            ]
            if (
                len(p_all) != 6
                or p_all[4].kind != "replicated"
                or p_all[5].kind != "replicated"
            ):
                return None
            sharded_set = {p for p in p_all[:4] if p.kind == "sharded"}
            if sharded_set:
                if len(sharded_set) != 1 or any(
                    p.kind == "partial_sum" for p in p_all[:4]
                ):
                    return None
                bwd_placements[s] = next(iter(sharded_set))
                continue
            if (p_all[0].kind == "partial_sum" and p_all[1].kind == "partial_sum") or (
                p_all[2].kind == "partial_sum" and p_all[3].kind == "partial_sum"
            ):
                return None
            bwd_placements[s] = LanePlacement("partial_sum")
            continue

        # Any other non-linear op on sharded/partial_sum fails closed.
        return None

    eg_pl = bwd_placements.get(m.edge_grad_step)
    if eg_pl is None or eg_pl.kind not in ("partial_sum", "replicated"):
        return None

    return SubwarpDematPlan(
        ew=ew,
        fwd_pieces=tuple(final_fwd_pieces),
        bwd_pieces=tuple(bwd_pieces_list),
        fwd_placements=fwd_placements,
        bwd_placements=bwd_placements,
        fwd_topo=fwd_topo,
        bwd_topo=bwd_topo,
        max_fwd_acc_regs=max_fwd_acc_regs,
        max_bwd_dout_regs=max_bwd_dout_regs,
    )


def _emit_sharded_subgraph(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    topo: tuple[int, ...],
    placements: typing.Mapping[int, LanePlacement],
    *,
    ew: int,
    edge_vec_step: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    extra_exprs: typing.Mapping[int, list[str]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    var_prefix: str,
) -> tuple[list[str], dict[int, list[str]]]:
    """Emit lockstep channel-sharded SSA C++ statements for one subwarp of ``ew`` lanes.

    Storage convention in ``exprs[s]``:
    - ``Replicated`` / ``PartialSum``: ``exprs[s]`` has length ``prod(sh1)`` (full tensor).
    - ``Sharded(axis, phase)``: ``exprs[s]`` has length ``prod(sh1_local)`` where
      ``sh1_local[axis] = ceil(sh1[axis] / ew)`` and ``sh1_local[a] = sh1[a]`` for
      ``a != axis``. Slot ``t`` along ``axis`` holds element
      ``c = ((l_ch - phase) & (ew - 1)) + t * ew`` (0.0f when ``c >= C``).
    """
    stmts: list[str] = []
    exprs: dict[int, list[str]] = {edge_vec_step: ["dx", "dy", "dz"]}
    if dst_type_e_step is not None:
        exprs[dst_type_e_step] = ["ti"]
    if src_type_e_step is not None:
        exprs[src_type_e_step] = ["tj"]
    for k_s, v_l in extra_exprs.items():
        exprs[k_s] = list(v_l)

    spline_lookup_cache: dict[
        tuple[str, int, int, str, str, int], tuple[str, str, str]
    ] = {}
    replicated_cache: dict[int, list[str]] = {}

    def _local_shape(s: int) -> tuple[int, ...]:
        sh1 = _scalar_step_shape_1(sym_shapes, s)
        pl = placements.get(s, LanePlacement("replicated"))
        if pl.kind != "sharded":
            return sh1
        lst = list(sh1)
        lst[pl.axis] = _ceil_div(lst[pl.axis], ew)
        return tuple(lst)

    def _l_eff(phase: int) -> str:
        return "l_ch" if phase == 0 else f"((l_ch - {phase}) & {ew - 1})"

    def _c_expr(phase: int, t: int) -> str:
        le = _l_eff(phase)
        return le if t == 0 else f"({le} + {t * ew})"

    def _get_exprs(s: int) -> list[str]:
        if s in exprs:
            return exprs[s]
        sh = sym_shapes[s]
        assert _is_static_step(sh), f"unresolved dynamic step {s}"
        size = int(prod(d.factor for d in sh))
        st = plan.steps[s]
        dt = st.node.spec.dtype
        if s in uniform_constants:
            fv = _uniform_val_to_float(uniform_constants[s])
            lit = (
                f"{int(fv)}LL"
                if dt == "int64"
                else (
                    ("1" if fv != 0.0 else "0")
                    if dt == "bool"
                    else (_f64_lit(fv) if dt == "float64" else _f32_lit(fv))
                )
            )
            exprs[s] = [lit] * size
            return exprs[s]
        if st.node.op == "constant":
            vals = st.node.attrs.get("values", ())
            out_l: list[str] = []
            for v in vals:
                fv = float(Fraction(*v))
                if dt == "int64":
                    out_l.append(f"{int(fv)}LL")
                elif dt == "float64":
                    out_l.append(_f64_lit(fv))
                else:
                    out_l.append(_f32_lit(fv))
            exprs[s] = out_l
            return out_l
        off = _resolve_static_offset(plan, static_offsets, s)
        if off is None:
            raise KeyError(f"missing static offset for step {s}")
        ctype = (
            "int64_t"
            if dt == "int64"
            else (
                "double" if dt == "float64" else ("bool" if dt == "bool" else "float")
            )
        )
        out_s = [
            f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {k})"
            for k in range(size)
        ]
        exprs[s] = out_s
        return out_s

    def _materialize_replicated(s: int) -> list[str]:
        """Materialize a PartialSum step to Replicated via subwarp_allsum."""
        if s in replicated_cache:
            return replicated_cache[s]
        raw = _get_exprs(s)
        dt = plan.steps[s].node.spec.dtype
        ctype = "double" if dt == "float64" else "float"
        res: list[str] = []
        for k, e in enumerate(raw):
            vn = f"{var_prefix}_rsum_{s}_{k}"
            stmts.append(f"{ctype} {vn} = ({e});")
            stmts.append(
                f"#pragma unroll\nfor (int _o = {ew // 2}; _o >= 1; _o >>= 1) "
                f"{vn} += __shfl_xor_sync(ew_mask, {vn}, _o, {ew});"
            )
            res.append(vn)
        replicated_cache[s] = res
        return res

    def _read_for_sharded_elem(
        ch: int,
        oc_local: list[int],
        out_sh1: tuple[int, ...],
        out_pl: LanePlacement,
    ) -> str:
        """Read element of input ``ch`` matching local coordinate ``oc_local`` of a Sharded op."""
        ch_pl = placements.get(ch, LanePlacement("replicated"))
        ch_e = _get_exprs(ch)
        ch_lsh = _local_shape(ch)
        if ch_pl.kind == "sharded":
            return ch_e[_ravel(oc_local, ch_lsh)]
        if ch_pl.kind == "partial_sum":
            ch_e = _materialize_replicated(ch)
        # Replicated input: either broadcast along out_pl.axis (extent 1 or full static)
        ch_sh1 = (
            _scalar_step_shape_1(sym_shapes, ch)
            if not _is_static_step(sym_shapes[ch])
            else tuple(int(d.factor) for d in sym_shapes[ch])
        )
        # Static constant / scalar broadcast
        if len(ch_e) == 1:
            return ch_e[0]
        if ch_sh1 == out_sh1:
            # Broadcasted replicated tensor of full shape (e.g. from broadcast(x, axes))
            # Map non-sharded coords; check if all elements along out_pl.axis are identical!
            ax = out_pl.axis
            c_ext = out_sh1[ax]
            vals_along = [
                ch_e[
                    _ravel(
                        [c if a == ax else oc_local[a] for a in range(len(out_sh1))],
                        out_sh1,
                    )
                ]
                for c in range(c_ext)
            ]
            if len(set(vals_along)) == 1:
                return vals_along[0]
            # Static table / non-uniform replicated tensor indexed by dynamic c_expr
            t_idx = oc_local[ax]
            c_ex = _c_expr(out_pl.phase, t_idx)
            # Small lookup via static array in registers/const
            arr_n = f"{var_prefix}_lu_{ch}_{'_'.join(str(x) for x in oc_local)}"
            stmts.append(f"const float {arr_n}[{c_ext}] = {{{', '.join(vals_along)}}};")
            return f"(({c_ex} < {c_ext}) ? {arr_n}[{c_ex}] : 0.0f)"
        return ch_e[0]

    for s in topo:
        if s in exprs:
            continue
        st = plan.steps[s]
        node = st.node
        op = node.op
        a = node.attrs
        sh1 = _scalar_step_shape_1(sym_shapes, s)
        pl = placements.get(s, LanePlacement("replicated"))
        lsh = _local_shape(s)
        local_w = int(prod(lsh))
        dt = node.spec.dtype
        ctype = (
            "int64_t"
            if dt == "int64"
            else (
                "double" if dt == "float64" else ("bool" if dt == "bool" else "float")
            )
        )
        zero_lit = "0.0" if dt == "float64" else ("0LL" if dt == "int64" else "0.0f")

        if op in ("reshape", "stop_gradient"):
            exprs[s] = list(_get_exprs(st.inputs[0]))
            continue

        if op == "broadcast":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_lsh = _local_shape(ch)
            b_axes = tuple(int(x) for x in a["axes"])
            res: list[str] = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                cc = [oc[ax] for ax in b_axes]
                res.append(ch_e[_ravel(cc, ch_lsh)])
            exprs[s] = res
            continue

        if op == "transpose":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_lsh = _local_shape(ch)
            perm = tuple(int(x) for x in a["axes"])
            inv = [0] * len(perm)
            for out_ax, src_ax in enumerate(perm):
                inv[src_ax] = out_ax
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                cc = [oc[inv[sa]] for sa in range(len(ch_lsh))]
                res.append(ch_e[_ravel(cc, ch_lsh)])
            exprs[s] = res
            continue

        if op == "slice":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_pl = placements.get(ch, LanePlacement("replicated"))
            ch_lsh = _local_shape(ch)
            ranges = a["ranges"]
            res = []
            unaligned_sharded = (
                pl.kind == "sharded"
                and ch_pl.kind == "sharded"
                and pl.phase == 0
                and ch_pl.phase == 0
                and (int(ranges[pl.axis][0]) % ew) != 0
            )
            if unaligned_sharded:
                s_ax = pl.axis
                start_s = int(ranges[s_ax][0])
                rem = start_s % ew
                c_ext = int(sh1[s_ax])
                for k in range(local_w):
                    oc = _unravel(k, lsh)
                    base_t = oc[s_ax] + start_s // ew
                    cc_lo: list[int] = []
                    cc_hi: list[int] = []
                    for ax_i in range(len(ch_lsh)):
                        if ax_i == s_ax:
                            cc_lo.append(base_t)
                            cc_hi.append(base_t + 1)
                        else:
                            cc_lo.append(oc[ax_i] + int(ranges[ax_i][0]))
                            cc_hi.append(oc[ax_i] + int(ranges[ax_i][0]))
                    v_lo_v = f"{var_prefix}_{s}_{k}_lo"
                    stmts.append(
                        f"const {ctype} {v_lo_v} = __shfl_sync(ew_mask, ({ch_e[_ravel(cc_lo, ch_lsh)]}), (l_ch + {rem}) & {ew - 1}, {ew});"
                    )
                    if base_t + 1 < ch_lsh[s_ax]:
                        v_hi_v = f"{var_prefix}_{s}_{k}_hi"
                        stmts.append(
                            f"const {ctype} {v_hi_v} = __shfl_sync(ew_mask, ({ch_e[_ravel(cc_hi, ch_lsh)]}), (l_ch + {rem}) & {ew - 1}, {ew});"
                        )
                    else:
                        v_hi_v = zero_lit
                    v_e = f"((l_ch < {ew - rem}) ? {v_lo_v} : {v_hi_v})"
                    t_i = oc[s_ax]
                    if (t_i + 1) * ew > c_ext:
                        c_ex = _c_expr(pl.phase, t_i)
                        v_e = f"(({c_ex} < {c_ext}) ? ({v_e}) : {zero_lit})"
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = {v_e};")
                    res.append(vn)
            elif (
                pl.kind == "replicated" and ch_pl.kind == "sharded" and ch_pl.phase == 0
            ):
                s_ax = ch_pl.axis
                for k in range(local_w):
                    oc = _unravel(k, lsh)
                    g_c = oc[s_ax] + int(ranges[s_ax][0])
                    src_l = g_c % ew
                    src_t = g_c // ew
                    cc_s: list[int] = []
                    for ax_i in range(len(ch_lsh)):
                        if ax_i == s_ax:
                            cc_s.append(src_t)
                        else:
                            cc_s.append(oc[ax_i] + int(ranges[ax_i][0]))
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const {ctype} {vn} = __shfl_sync(ew_mask, ({ch_e[_ravel(cc_s, ch_lsh)]}), {src_l}, {ew});"
                    )
                    res.append(vn)
            else:
                for k in range(local_w):
                    oc = _unravel(k, lsh)
                    cc: list[int] = []
                    for ax_i in range(len(ch_lsh)):
                        start_i = int(ranges[ax_i][0])
                        if pl.kind == "sharded" and ax_i == pl.axis:
                            cc.append(oc[ax_i] + start_i // ew)
                        else:
                            cc.append(oc[ax_i] + start_i)
                    v_e = ch_e[_ravel(cc, ch_lsh)]
                    if pl.kind == "sharded":
                        c_ext = int(sh1[pl.axis])
                        t_i = oc[pl.axis]
                        if (t_i + 1) * ew > c_ext:
                            c_ex = _c_expr(pl.phase, t_i)
                            v_e = f"(({c_ex} < {c_ext}) ? ({v_e}) : {zero_lit})"
                    res.append(v_e)
            exprs[s] = res
            continue

        if op == "concat":
            ax_c = int(a["axis"])
            ch_list = st.inputs
            ch_lshapes = [_local_shape(c) for c in ch_list]
            ch_exprs = [_get_exprs(c) for c in ch_list]
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                pos = oc[ax_c]
                cursor = 0
                chosen = zero_lit
                for c_id, clsh, ce in zip(ch_list, ch_lshapes, ch_exprs, strict=True):
                    ext = clsh[ax_c]
                    if pos < cursor + ext:
                        cc = list(oc)
                        cc[ax_c] = pos - cursor
                        v_e = ce[_ravel(cc, clsh)]
                        # If concat mixes partial_sum and replicated, only add replicated on lane 0.
                        if (
                            pl.kind == "partial_sum"
                            and placements.get(c_id, LanePlacement("replicated")).kind
                            == "replicated"
                            and v_e not in ("0.0f", "0.0")
                        ):
                            v_e = f"((l_ch == 0) ? ({v_e}) : {zero_lit})"
                        chosen = v_e
                        break
                    cursor += ext
                res.append(chosen)
            exprs[s] = res
            continue

        if op in ("gather", "indexed_gather"):
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_lsh = _local_shape(ch)
            ax_g = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                cc = list(oc)
                cc[ax_g] = positions[oc[ax_g]] if positions else 0
                res.append(ch_e[_ravel(cc, ch_lsh)])
            exprs[s] = res
            continue

        if op == "scatter_add":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_lsh = _local_shape(ch)
            ax_s = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            if pl.kind == "sharded" and ax_s == pl.axis:
                start_p = positions[0]
                t_start = start_p // ew
                len_in = len(positions)
                res = []
                for k in range(local_w):
                    oc = _unravel(k, lsh)
                    t_out = oc[ax_s]
                    t_in = t_out - t_start
                    if t_in < 0 or t_in >= ch_lsh[ax_s]:
                        res.append(zero_lit)
                    else:
                        cc = list(oc)
                        cc[ax_s] = t_in
                        v_e = ch_e[_ravel(cc, ch_lsh)]
                        if (t_in + 1) * ew > len_in:
                            c_ex = _c_expr(0, t_in)
                            v_e = f"(({c_ex} < {len_in}) ? ({v_e}) : {zero_lit})"
                        res.append(v_e)
                exprs[s] = res
                continue
            buckets: list[list[str]] = [[] for _ in range(local_w)]
            ch_w = int(prod(ch_lsh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_lsh)
                dst_p = positions[cc[ax_s]]
                oc = list(cc)
                oc[ax_s] = dst_p
                ok = _ravel(oc, lsh)
                v_e = ch_e[ck]
                if v_e not in ("0.0f", "0.0"):
                    buckets[ok].append(v_e)
            res = []
            for k, terms in enumerate(buckets):
                if not terms:
                    res.append(zero_lit)
                elif len(terms) == 1:
                    res.append(terms[0])
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "runtime_indexed_select":
            tab_s = st.inputs[0]
            idx_steps = st.inputs[1:]
            if tab_s in uniform_constants:
                fv = _uniform_val_to_float(uniform_constants[tab_s])
                lit = _f64_lit(fv) if dt == "float64" else _f32_lit(fv)
                exprs[s] = [lit] * local_w
                continue
            tab_sh = tuple(int(d.factor) for d in sym_shapes[tab_s])
            off = _resolve_static_offset(plan, static_offsets, tab_s)
            full_w = int(prod(sh1))
            if off is not None:
                row_expr = f"({_get_exprs(idx_steps[0])[0]})"
                for ax_i in range(1, len(idx_steps)):
                    row_expr = f"({row_expr} * {int(tab_sh[ax_i])}LL + ({_get_exprs(idx_steps[ax_i])[0]}))"
                row_var = f"{var_prefix}_{s}_row"
                stmts.append(f"const int64_t {row_var} = ({row_expr}) * {full_w}LL;")
                res = []
                if pl.kind == "sharded":
                    s_ax = pl.axis
                    c_ext = int(sh1[s_ax])
                    tail_st = int(prod(sh1[s_ax + 1 :]))
                    for k in range(local_w):
                        oc = _unravel(k, lsh)
                        pre_k = _ravel(oc[:s_ax], sh1[:s_ax]) if s_ax > 1 else 0
                        t_i = oc[s_ax]
                        post_k = (
                            _ravel(oc[s_ax + 1 :], sh1[s_ax + 1 :])
                            if s_ax + 1 < len(sh1)
                            else 0
                        )
                        c_ex = _c_expr(pl.phase, t_i)
                        if tail_st == 1:
                            off_e = f"{pre_k * c_ext}LL + static_cast<int64_t>({c_ex})"
                        else:
                            off_e = f"({pre_k * c_ext}LL + static_cast<int64_t>({c_ex})) * {tail_st}LL + {post_k}LL"
                        ld_e = f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {row_var} + {off_e})"
                        if (t_i + 1) * ew > c_ext:
                            ld_e = f"(({c_ex} < {c_ext}) ? ({ld_e}) : {zero_lit})"
                        vn = f"{var_prefix}_{s}_{k}"
                        stmts.append(f"const {ctype} {vn} = {ld_e};")
                        res.append(vn)
                else:
                    for k in range(local_w):
                        vn = f"{var_prefix}_{s}_{k}"
                        stmts.append(
                            f"const {ctype} {vn} = __ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {row_var} + {k}LL);"
                        )
                        res.append(vn)
                exprs[s] = res
                continue
            # Non-contiguous static view (e.g. sliced/transposed table): works for
            # both replicated and sharded placements by passing dynamic c_ex!
            root_s = _resolve_static_view_root(plan, static_offsets, tab_s)
            assert root_s is not None
            r_off = static_offsets[root_s]
            from .cuda_dynamic_bss_inline_edge import _resolve_static_view_flat_index

            idx_e = [f"({_get_exprs(ix)[0]})" for ix in idx_steps]
            res = []
            if pl.kind == "sharded":
                s_ax = pl.axis
                c_ext = int(sh1[s_ax])
                for k in range(local_w):
                    oc = _unravel(k, lsh)
                    t_i = oc[s_ax]
                    c_ex = _c_expr(pl.phase, t_i)
                    tail_c = [
                        f"static_cast<int64_t>({c_ex})"
                        if ax_i == s_ax
                        else str(oc[ax_i])
                        for ax_i in range(1, len(sh1))
                    ]
                    full_c = list(idx_e) + tail_c
                    r_off, fidx = _resolve_static_view_flat_index(
                        plan, sym_shapes, static_offsets, tab_s, full_c
                    )
                    ld_e = f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {r_off}ULL) + ({fidx}))"
                    if (t_i + 1) * ew > c_ext:
                        ld_e = f"(({c_ex} < {c_ext}) ? ({ld_e}) : {zero_lit})"
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = {ld_e};")
                    res.append(vn)
            else:
                for k in range(local_w):
                    tail_c = _unravel(k, sh1[1:]) if len(sh1) > 1 else []
                    full_c = list(idx_e) + [str(c) for c in tail_c]
                    r_off, fidx = _resolve_static_view_flat_index(
                        plan, sym_shapes, static_offsets, tab_s, full_c
                    )
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const {ctype} {vn} = __ldg(reinterpret_cast<const {ctype}*>(static_arena + {r_off}ULL) + ({fidx}));"
                    )
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "cubic_spline_1d":
            x_s, c_s = st.inputs
            x_e = _get_exprs(x_s)[0]
            c_sh = sym_shapes[c_s]
            n_bins = int(c_sh[0].factor)
            c_ext = int(c_sh[1].factor)
            c_off = _resolve_static_offset(plan, static_offsets, c_s)
            assert c_off is not None
            deriv = int(a.get("deriv", 0))
            lower_f = _f32_lit(float(Fraction(*a["lower"])))
            inv_step_f = _f32_lit(float(Fraction(*a["inv_step"])))
            cache_key = (x_e, n_bins, c_ext, lower_f, inv_step_f, c_off)
            if cache_key in spline_lookup_cache:
                inb_v, bin_v, dt_v = spline_lookup_cache[cache_key]
            else:
                xu_v = f"{var_prefix}_{s}_u"
                inb_v = f"{var_prefix}_{s}_inb"
                bin_v = f"{var_prefix}_{s}_bin"
                dt_v = f"{var_prefix}_{s}_dt"
                stmts.append(
                    f"const float {xu_v} = (({x_e}) - {lower_f}) * {inv_step_f};"
                )
                stmts.append(
                    f"const bool {inb_v} = ({xu_v} >= 0.0f) && ({xu_v} < {float(n_bins):.1f}f);"
                )
                stmts.append(
                    f"const int {bin_v} = {inb_v} ? min(static_cast<int>({xu_v}), {n_bins - 1}) : 0;"
                )
                stmts.append(
                    f"const float {dt_v} = {xu_v} - static_cast<float>({bin_v});"
                )
                spline_lookup_cache[cache_key] = (inb_v, bin_v, dt_v)
            cptr_v = f"{var_prefix}_{s}_cp"
            stmts.append(
                f"const float4* {cptr_v} = reinterpret_cast<const float4*>(static_arena + {c_off}ULL) + static_cast<size_t>({bin_v}) * {c_ext}ULL;"
            )
            res = []
            for k in range(local_w):
                if pl.kind == "sharded":
                    c_ex = _c_expr(pl.phase, k)
                    need_guard = (k + 1) * ew > c_ext
                    cv = f"{var_prefix}_{s}_c{k}"
                    vn = f"{var_prefix}_{s}_{k}"
                    if need_guard:
                        stmts.append(
                            f"const float4 {cv} = ({c_ex} < {c_ext}) ? __ldg({cptr_v} + {c_ex}) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);"
                        )
                    else:
                        stmts.append(f"const float4 {cv} = __ldg({cptr_v} + {c_ex});")
                else:
                    cv = f"{var_prefix}_{s}_c{k}"
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float4 {cv} = __ldg({cptr_v} + {k});")
                if deriv == 0:
                    stmts.append(
                        f"const float {vn} = ({inb_v} ? fmaf({dt_v}, fmaf({dt_v}, fmaf({cv}.w, {dt_v}, {cv}.z), {cv}.y), {cv}.x) : 0.0f);"
                    )
                else:
                    stmts.append(
                        f"const float {vn} = ({inb_v} ? fmaf({dt_v}, fmaf(3.0f * {cv}.w, {dt_v}, 2.0f * {cv}.z), {cv}.y) * {inv_step_f} : 0.0f);"
                    )
                res.append(vn)
            exprs[s] = res
            continue

        if op == "einsum":
            labels = tuple(tuple(int(x) for x in lbl) for lbl in a["labels"])
            out_lbl = tuple(int(x) for x in a["output"])
            coef_f = float(Fraction(*a.get("coefficient", (1, 1))))
            in0_s, in1_s = st.inputs
            if (not _is_static_step(sym_shapes[in0_s])) and _is_static_step(
                sym_shapes[in1_s]
            ):
                e_in_s, w_in_s = in0_s, in1_s
                e_lbl, w_lbl = labels[0], labels[1]
            else:
                e_in_s, w_in_s = in1_s, in0_s
                e_lbl, w_lbl = labels[1], labels[0]
            w_off = _resolve_static_offset(plan, static_offsets, w_in_s)
            assert w_off is not None
            w_is_km = w_lbl[0] == e_lbl[1] and w_lbl[1] == out_lbl[1]
            w_ptr = f"{var_prefix}_{s}_w"
            stmts.append(
                f"const float* {w_ptr} = reinterpret_cast<const float*>(static_arena + {w_off}ULL);"
            )
            e_pl = placements.get(e_in_s, LanePlacement("replicated"))
            e_exprs = _get_exprs(e_in_s)
            k_dim = int(prod(_scalar_step_shape_1(sym_shapes, e_in_s)))
            m_dim = int(prod(sh1))

            if pl.kind == "sharded":
                if e_pl.kind == "sharded" and k_dim > m_dim:
                    # Shrinking sharded einsum (e.g. backward 32 -> 16):
                    # Each lane accumulates partial dot over its local K/EW elements
                    # (coalesced W[mm, kk] loads!), then reduces across EW lanes.
                    out_vars = [f"{var_prefix}_{s}_{tm}" for tm in range(local_w)]
                    for ov in out_vars:
                        stmts.append(f"float {ov} = 0.0f;")
                    k_local = len(e_exprs)
                    for mm in range(m_dim):
                        acc_v = f"{var_prefix}_{s}_a{mm}"
                        stmts.append(f"float {acc_v} = 0.0f;")
                        for tk in range(k_local):
                            kk_ex = _c_expr(e_pl.phase, tk)
                            w_idx = (
                                f"({kk_ex}) * {m_dim} + {mm}"
                                if w_is_km
                                else f"{mm} * {k_dim} + ({kk_ex})"
                            )
                            if (tk + 1) * ew > k_dim:
                                stmts.append(
                                    f"if ({kk_ex} < {k_dim}) {acc_v} = fmaf(({e_exprs[tk]}), __ldg({w_ptr} + {w_idx}), {acc_v});"
                                )
                            else:
                                stmts.append(
                                    f"{acc_v} = fmaf(({e_exprs[tk]}), __ldg({w_ptr} + {w_idx}), {acc_v});"
                                )
                        stmts.append(
                            f"#pragma unroll\nfor (int _o = {ew // 2}; _o >= 1; _o >>= 1) "
                            f"{acc_v} += __shfl_xor_sync(ew_mask, {acc_v}, _o, {ew});"
                        )
                        dst_lane = (pl.phase + mm) % ew
                        tm = mm // ew
                        val_ex = (
                            f"({acc_v} * {_f32_lit(coef_f)})"
                            if coef_f != 1.0
                            else acc_v
                        )
                        stmts.append(
                            f"if (l_ch == {dst_lane}) {out_vars[tm]} = {val_ex};"
                        )
                    exprs[s] = out_vars
                else:
                    # Expanding / square sharded einsum (e.g. forward 16 -> 32):
                    # Gather K inputs via 1-cycle register shuffles (or direct if replicated),
                    # each lane computes ONLY its M/EW output columns with coalesced W loads!
                    out_vars = [f"{var_prefix}_{s}_{tm}" for tm in range(local_w)]
                    for ov in out_vars:
                        stmts.append(f"float {ov} = 0.0f;")
                    for kk in range(k_dim):
                        if e_pl.kind == "sharded":
                            src_l = (e_pl.phase + kk) % ew
                            tk = kk // ew
                            ek_v = f"{var_prefix}_{s}_ek{kk}"
                            stmts.append(
                                f"const float {ek_v} = __shfl_sync(ew_mask, ({e_exprs[tk]}), {src_l}, {ew});"
                            )
                        else:
                            ek_v = e_exprs[kk]
                        for tm in range(local_w):
                            mm_ex = _c_expr(pl.phase, tm)
                            w_idx = (
                                f"{kk} * {m_dim} + ({mm_ex})"
                                if w_is_km
                                else f"({mm_ex}) * {k_dim} + {kk}"
                            )
                            if (tm + 1) * ew > m_dim:
                                stmts.append(
                                    f"if ({mm_ex} < {m_dim}) {out_vars[tm]} = fmaf(({ek_v}), __ldg({w_ptr} + {w_idx}), {out_vars[tm]});"
                                )
                            else:
                                stmts.append(
                                    f"{out_vars[tm]} = fmaf(({ek_v}), __ldg({w_ptr} + {w_idx}), {out_vars[tm]});"
                                )
                    if coef_f != 1.0:
                        for ov in out_vars:
                            stmts.append(f"{ov} *= {_f32_lit(coef_f)};")
                    exprs[s] = out_vars
            else:
                # Replicated or PartialSum small einsum
                out_vars = []
                for mm in range(m_dim):
                    vn = f"{var_prefix}_{s}_{mm}"
                    stmts.append(f"float {vn} = 0.0f;")
                    for kk in range(k_dim):
                        w_idx = kk * m_dim + mm if w_is_km else mm * k_dim + kk
                        stmts.append(
                            f"{vn} = fmaf(({e_exprs[kk]}), __ldg({w_ptr} + {w_idx}), {vn});"
                        )
                    if coef_f != 1.0:
                        stmts.append(f"{vn} *= {_f32_lit(coef_f)};")
                    out_vars.append(vn)
                exprs[s] = out_vars
            continue

        if op == "reduce":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_pl = placements.get(ch, LanePlacement("replicated"))
            ch_lsh = _local_shape(ch)
            red_axes = {int(x) for x in a["axes"]}
            collapses_sharded = ch_pl.kind == "sharded" and ch_pl.axis in red_axes
            buckets = [[] for _ in range(local_w)]
            ch_w = int(prod(ch_lsh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_lsh)
                oc = [cc[ax_i] for ax_i in range(len(ch_lsh)) if ax_i not in red_axes]
                ok = _ravel(oc, lsh)
                v_e = ch_e[ck]
                if v_e not in ("0.0f", "0.0"):
                    if collapses_sharded:
                        c_ext = int(_scalar_step_shape_1(sym_shapes, ch)[ch_pl.axis])
                        t_i = cc[ch_pl.axis]
                        if (t_i + 1) * ew > c_ext:
                            c_ex = _c_expr(ch_pl.phase, t_i)
                            v_e = f"(({c_ex} < {c_ext}) ? ({v_e}) : {zero_lit})"
                    buckets[ok].append(v_e)
            res = []
            for k, terms in enumerate(buckets):
                vn = f"{var_prefix}_{s}_{k}"
                if not terms:
                    if collapses_sharded and pl.kind == "replicated":
                        res.append(zero_lit)
                    else:
                        res.append(zero_lit)
                elif len(terms) == 1 and not (
                    collapses_sharded and pl.kind == "replicated"
                ):
                    res.append(terms[0])
                else:
                    if len(terms) > 8:
                        stmts.append(f"{ctype} {vn} = {zero_lit};")
                        for t_e in terms:
                            stmts.append(f"{vn} += ({t_e});")
                    else:
                        stmts.append(f"{ctype} {vn} = {' + '.join(terms)};")
                    if collapses_sharded and pl.kind == "replicated":
                        stmts.append(
                            f"#pragma unroll\nfor (int _o = {ew // 2}; _o >= 1; _o >>= 1) "
                            f"{vn} += __shfl_xor_sync(ew_mask, {vn}, _o, {ew});"
                        )
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "add":
            coeffs = a["coefficients"]
            lit_fn = _f64_lit if dt == "float64" else _f32_lit
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                terms_k: list[str] = []
                for c_id, cf in zip(st.inputs, coeffs, strict=True):
                    if cf == (0, 1):
                        continue
                    if pl.kind == "sharded":
                        val_k = _read_for_sharded_elem(c_id, oc, sh1, pl)
                    else:
                        val_k = _get_exprs(c_id)[k]
                        if (
                            pl.kind == "partial_sum"
                            and placements.get(c_id, LanePlacement("replicated")).kind
                            == "replicated"
                            and val_k not in ("0.0f", "0.0")
                        ):
                            val_k = f"((l_ch == 0) ? ({val_k}) : {zero_lit})"
                    if val_k in ("0.0f", "0.0"):
                        continue
                    if cf == (1, 1):
                        terms_k.append(f"({val_k})")
                    elif cf == (-1, 1):
                        terms_k.append(f"(-({val_k}))")
                    else:
                        terms_k.append(f"({lit_fn(float(Fraction(*cf)))} * ({val_k}))")
                if not terms_k:
                    res.append(zero_lit)
                elif (
                    len(terms_k) == 1
                    and terms_k[0].startswith("(")
                    and not terms_k[0].startswith("(-")
                ):
                    res.append(terms_k[0][1:-1])
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = {' + '.join(terms_k)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "multiply":
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                if pl.kind == "sharded":
                    a_k = _read_for_sharded_elem(st.inputs[0], oc, sh1, pl)
                    b_k = _read_for_sharded_elem(st.inputs[1], oc, sh1, pl)
                else:
                    a_k = _get_exprs(st.inputs[0])[k]
                    b_k = _get_exprs(st.inputs[1])[k]
                if a_k in ("0.0f", "0.0") or b_k in ("0.0f", "0.0"):
                    res.append(zero_lit)
                elif a_k in ("1.0f", "1.0"):
                    res.append(b_k)
                elif b_k in ("1.0f", "1.0"):
                    res.append(a_k)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = ({a_k}) * ({b_k});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "divide":
            in1_s = st.inputs[1]
            in1_st = plan.steps[in1_s]
            sqrt_arg_e = None
            if (
                pl.kind != "sharded"
                and in1_st.node.op == "sqrt"
                and len(in1_st.inputs) == 1
                and (
                    in1_st.inputs[0] in exprs
                    or in1_st.inputs[0] in uniform_constants
                    or in1_st.inputs[0] in static_offsets
                )
            ):
                sqrt_arg_e = _get_exprs(in1_st.inputs[0])
            denom_const_f: float | None = None
            if in1_s in uniform_constants:
                fv_d = _uniform_val_to_float(uniform_constants[in1_s])
                if fv_d != 0.0:
                    denom_const_f = fv_d
            elif in1_st.node.op == "constant":
                cvals = in1_st.node.attrs.get("values", ())
                if cvals:
                    f0 = float(Fraction(*cvals[0]))
                    if f0 != 0.0 and all(float(Fraction(*v)) == f0 for v in cvals):
                        denom_const_f = f0
            e1_full = _get_exprs(in1_s) if pl.kind != "sharded" else []
            shared_inv_var: str | None = None
            if (
                pl.kind != "sharded"
                and denom_const_f is None
                and dt == "float32"
                and local_w >= 2
                and len(set(e1_full)) == 1
            ):
                shared_inv_var = f"{var_prefix}_{s}_inv"
                if sqrt_arg_e is not None and len(set(sqrt_arg_e)) == 1:
                    stmts.append(
                        f"const float {shared_inv_var} = (({sqrt_arg_e[0]}) > 0.0f) ? rsqrtf({sqrt_arg_e[0]}) : 0.0f;"
                    )
                else:
                    stmts.append(
                        f"const float {shared_inv_var} = gqc_safe_div(1.0f, {e1_full[0]});"
                    )
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                if pl.kind == "sharded":
                    a_k = _read_for_sharded_elem(st.inputs[0], oc, sh1, pl)
                    b_k = _read_for_sharded_elem(in1_s, oc, sh1, pl)
                else:
                    a_k = _get_exprs(st.inputs[0])[k]
                    b_k = e1_full[k]
                if a_k in ("0.0f", "0.0"):
                    res.append(zero_lit)
                elif denom_const_f is not None:
                    vn = f"{var_prefix}_{s}_{k}"
                    if dt == "float32":
                        stmts.append(
                            f"const float {vn} = ({a_k}) * ({_f32_lit(1.0 / denom_const_f)});"
                        )
                    else:
                        stmts.append(f"const {ctype} {vn} = ({a_k}) / ({b_k});")
                    res.append(vn)
                elif shared_inv_var is not None:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = ({a_k}) * {shared_inv_var};")
                    res.append(vn)
                elif a_k == "1.0f" and sqrt_arg_e is not None:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const float {vn} = (({sqrt_arg_e[k]}) > 0.0f) ? rsqrtf({sqrt_arg_e[k]}) : 0.0f;"
                    )
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = gqc_safe_div({a_k}, {b_k});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "sqrt":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(local_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "power":
            e0 = _get_exprs(st.inputs[0])
            exp_val = float(Fraction(*a["exponent"]))
            res = []
            for k in range(local_w):
                if exp_val == 0.0:
                    res.append("1.0f")
                elif exp_val == 1.0:
                    res.append(e0[k])
                elif exp_val == 2.0:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = ({e0[k]}) * ({e0[k]});")
                    res.append(vn)
                elif exp_val == -1.0:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = gqc_safe_div(1.0f, {e0[k]});")
                    res.append(vn)
                elif exp_val == 0.5:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const float {vn} = powf({e0[k]}, {_f32_lit(exp_val)});"
                    )
                    res.append(vn)
            exprs[s] = res
            continue

        if op in ("tanh", "exp", "expm1", "log", "log1p", "sin", "cos", "abs"):
            fn_map = {
                "tanh": "tanhf",
                "exp": "__expf",
                "expm1": "expm1f",
                "log": "logf",
                "log1p": "log1pf",
                "sin": "sinf",
                "cos": "cosf",
                "abs": "fabsf",
            }
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(local_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn_map[op]}({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "clip":
            e0 = _get_exprs(st.inputs[0])
            lo = _f32_lit(float(Fraction(*a["lower"])))
            hi = _f32_lit(float(Fraction(*a["upper"])))
            res = []
            for k in range(local_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = fminf(fmaxf({e0[k]}, {lo}), {hi});")
                res.append(vn)
            exprs[s] = res
            continue

        if op in ("maximum", "minimum"):
            fn = "fmaxf" if op == "maximum" else "fminf"
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                if pl.kind == "sharded":
                    a_k = _read_for_sharded_elem(st.inputs[0], oc, sh1, pl)
                    b_k = _read_for_sharded_elem(st.inputs[1], oc, sh1, pl)
                else:
                    a_k = _get_exprs(st.inputs[0])[k]
                    b_k = _get_exprs(st.inputs[1])[k]
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn}({a_k}, {b_k});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "where":
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                if pl.kind == "sharded":
                    c_k = _read_for_sharded_elem(st.inputs[0], oc, sh1, pl)
                    a_k = _read_for_sharded_elem(st.inputs[1], oc, sh1, pl)
                    b_k = _read_for_sharded_elem(st.inputs[2], oc, sh1, pl)
                else:
                    c_k = _get_exprs(st.inputs[0])[k]
                    a_k = _get_exprs(st.inputs[1])[k]
                    b_k = _get_exprs(st.inputs[2])[k]
                    if pl.kind == "partial_sum":
                        if placements.get(
                            st.inputs[1], LanePlacement("replicated")
                        ).kind == "replicated" and a_k not in ("0.0f", "0.0"):
                            a_k = f"((l_ch == 0) ? ({a_k}) : {zero_lit})"
                        if placements.get(
                            st.inputs[2], LanePlacement("replicated")
                        ).kind == "replicated" and b_k not in ("0.0f", "0.0"):
                            b_k = f"((l_ch == 0) ? ({b_k}) : {zero_lit})"
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = ({c_k}) ? ({a_k}) : ({b_k});")
                res.append(vn)
            exprs[s] = res
            continue

        if op in (
            "compare",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
        ):
            cmp_map = {
                "eq": "==",
                "equal": "==",
                "ne": "!=",
                "not_equal": "!=",
                "lt": "<",
                "less": "<",
                "le": "<=",
                "less_equal": "<=",
                "gt": ">",
                "greater": ">",
                "ge": ">=",
                "greater_equal": ">=",
            }
            sym = cmp_map[a["operator"]] if op == "compare" else cmp_map[op]
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                if pl.kind == "sharded":
                    a_k = _read_for_sharded_elem(st.inputs[0], oc, sh1, pl)
                    b_k = _read_for_sharded_elem(st.inputs[1], oc, sh1, pl)
                else:
                    a_k = _get_exprs(st.inputs[0])[k]
                    b_k = _get_exprs(st.inputs[1])[k]
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = ({a_k}) {sym} ({b_k});")
                res.append(vn)
            exprs[s] = res
            continue

        if op in ("logical_and", "logical_or", "logical_not"):
            e0 = _get_exprs(st.inputs[0])
            res = []
            if op == "logical_not":
                for k in range(local_w):
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const bool {vn} = !({e0[k]});")
                    res.append(vn)
            else:
                e1 = _get_exprs(st.inputs[1])
                sym = "&&" if op == "logical_and" else "||"
                for k in range(local_w):
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const bool {vn} = ({e0[k]}) {sym} ({e1[k]});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "cast":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(local_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = static_cast<{ctype}>({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "scaled_bilinear":
            res = []
            for k in range(local_w):
                oc = _unravel(k, lsh)
                if pl.kind == "sharded":
                    args_k = [
                        _read_for_sharded_elem(ch, oc, sh1, pl) for ch in st.inputs
                    ]
                else:
                    args_k = [_get_exprs(ch)[k] for ch in st.inputs]
                    if pl.kind == "partial_sum":
                        p_in = [
                            placements.get(ch, LanePlacement("replicated")).kind
                            for ch in st.inputs
                        ]
                        if (
                            p_in[0] == "replicated"
                            and p_in[1] == "replicated"
                            and args_k[0] not in ("0.0f", "0.0")
                            and args_k[1] not in ("0.0f", "0.0")
                        ):
                            args_k[0] = f"((l_ch == 0) ? ({args_k[0]}) : {zero_lit})"
                        if (
                            p_in[2] == "replicated"
                            and p_in[3] == "replicated"
                            and args_k[2] not in ("0.0f", "0.0")
                            and args_k[3] not in ("0.0f", "0.0")
                        ):
                            args_k[2] = f"((l_ch == 0) ? ({args_k[2]}) : {zero_lit})"
                z01 = args_k[0] in ("0.0f", "0.0") or args_k[1] in ("0.0f", "0.0")
                z23 = args_k[2] in ("0.0f", "0.0") or args_k[3] in ("0.0f", "0.0")
                if z01 and z23:
                    res.append(zero_lit)
                elif z01:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const {ctype} {vn} = -gqc_sb_half({args_k[2]}, {args_k[3]}, {args_k[4]}, {args_k[5]});"
                    )
                    res.append(vn)
                elif z23:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const {ctype} {vn} = gqc_sb_half({args_k[0]}, {args_k[1]}, {args_k[4]}, {args_k[5]});"
                    )
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const {ctype} {vn} = gqc_scaled_bilinear({', '.join(args_k)});"
                    )
                    res.append(vn)
            exprs[s] = res
            continue

        raise ValueError(f"unsupported op {op!r} in subwarp sharded emitter (step {s})")

    return stmts, exprs


def try_emit_subwarp_edge_demat_kernels(
    m: GeneralEdgeDematMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    fwd_out_dyn_slots: typing.Sequence[int],
    bwd_in_dyn_slots: typing.Sequence[int | None],
    target: typing.Any | None = None,
    fwd_only: bool = False,
) -> tuple[str, str, str, str] | None:
    """Attempt zero-SMEM channel-parallel subwarp CSR emission; returns ``None`` if ineligible."""
    total_f32_w = sum(
        sc.width for sc in m.fwd_scatters if sc.dtype == "float32" and sc.width > 16
    )
    if total_f32_w <= 32:
        return None

    # Derive subwarp channel-split width EW from output width & target register budget:
    # Target <= 36 accumulator floats per lane so total register count stays <= 96--128
    # with ZERO SMEM and high SM occupancy.
    sm_count = int(getattr(target, "multiprocessor_count", 128))
    regs_per_sm = int(getattr(target, "registers_per_sm", 65536))
    max_blk_sm = int(getattr(target, "maximum_blocks_per_sm", 16))

    # Prefer EW=4 (only 4x replicated geometry vs 8x!) when per-lane accumulators
    # fit comfortably in registers (<= 64 floats) with zero SMEM, falling back to
    # EW=8 for ultra-wide graphs (W > 224).
    ew_candidates = (4, 8) if total_f32_w <= 224 else (8, 4)
    sw_plan: SubwarpDematPlan | None = None
    for cand_ew in ew_candidates:
        sw_plan = _analyze_subwarp_plan(
            m,
            plan=plan,
            sym_shapes=sym_shapes,
            ew=cand_ew,
            max_acc_regs_per_lane=64,
            fwd_only=fwd_only,
        )
        if sw_plan is not None:
            break
    if sw_plan is None:
        return None

    ew = sw_plan.ew
    # Zero static SMEM allows 128 threads/block (32 subwarps for EW=4, 16 for EW=8)
    # targeting <= 128 regs/thread -> 4 blocks/SM (16 warps/SM) on RTX 5090!
    block_threads = 128
    sw_per_blk = block_threads // ew
    fwd_reg_target = 96 if sw_plan.max_fwd_acc_regs <= 24 else 128
    bwd_reg_target = 96 if sw_plan.max_bwd_dout_regs <= 24 else 128
    fwd_min_blks = min(
        max_blk_sm, max(1, regs_per_sm // (block_threads * fwd_reg_target))
    )
    bwd_min_blks = min(
        max_blk_sm, max(1, regs_per_sm // (block_threads * bwd_reg_target))
    )
    fwd_lb = (
        f"{block_threads}, {fwd_min_blks}" if fwd_min_blks >= 2 else f"{block_threads}"
    )
    bwd_lb = (
        f"{block_threads}, {bwd_min_blks}" if bwd_min_blks >= 2 else f"{block_threads}"
    )

    # --- 1. Emit Forward Subwarp Kernel ---
    fwd_stmts, fwd_exprs = _emit_sharded_subgraph(
        plan,
        sym_shapes,
        sw_plan.fwd_topo,
        sw_plan.fwd_placements,
        ew=ew,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        extra_exprs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="sf",
    )

    fwd_acc_decls: list[str] = []
    fwd_acc_updates: list[str] = []
    fwd_stores: list[str] = []
    for p_i, sp in enumerate(sw_plan.fwd_pieces):
        ct = "double" if sp.dtype == "float64" else "float"
        zl = "0.0" if sp.dtype == "float64" else "0.0f"
        p_exprs = fwd_exprs[sp.step_id]
        if sp.placement.kind == "sharded":
            t_cnt = _ceil_div(sp.chan_extent, ew)
            n_loc = sp.outer_size * t_cnt
            fwd_acc_decls.append(f"  float acc_p{p_i}[{n_loc}] = {{}};")
            for loc_k in range(n_loc):
                fwd_acc_updates.append(
                    f"      acc_p{p_i}[{loc_k}] += ({p_exprs[loc_k]});"
                )
            lines_s = [
                f"  {{\n    float* out_p = d_Out_{sp.scatter_idx} + static_cast<int64_t>(i) * {m.fwd_scatters[sp.scatter_idx].width}LL + {sp.offset}LL;"
            ]
            for om in range(sp.outer_size):
                for tk in range(t_cnt):
                    loc_k = om * t_cnt + tk
                    c_ex = "l_ch" if tk == 0 else f"(l_ch + {tk * ew})"
                    idx_ex = f"{om * sp.chan_extent} + {c_ex}" if om > 0 else c_ex
                    store_stmt = (
                        f"if constexpr (kSplit == 1) out_p[{idx_ex}] = acc_p{p_i}[{loc_k}]; "
                        f"else atomicAdd(out_p + ({idx_ex}), acc_p{p_i}[{loc_k}]);"
                    )
                    if (tk + 1) * ew > sp.chan_extent:
                        lines_s.append(
                            f"    if ({c_ex} < {sp.chan_extent}) {{ {store_stmt} }}"
                        )
                    else:
                        lines_s.append(f"    {store_stmt}")
            lines_s.append("  }")
            fwd_stores.append("\n".join(lines_s))
        else:
            n_loc = sp.chan_extent
            fwd_acc_decls.append(f"  {ct} acc_p{p_i}[{n_loc}] = {{}};")
            for loc_k in range(n_loc):
                fwd_acc_updates.append(
                    f"      acc_p{p_i}[{loc_k}] += ({p_exprs[loc_k]});"
                )
            lines_s = [
                (
                    f"  if (l_ch == 0) {{\n"
                    f"    {ct}* out_p = d_Out_{sp.scatter_idx} + static_cast<int64_t>(i) * {m.fwd_scatters[sp.scatter_idx].width}LL + {sp.offset}LL;"
                )
            ]
            for loc_k in range(n_loc):
                lines_s.append(
                    f"    if constexpr (kSplit == 1) out_p[{loc_k}] = acc_p{p_i}[{loc_k}]; "
                    f"else atomicAdd(out_p + {loc_k}, acc_p{p_i}[{loc_k}]);"
                )
            lines_s.append("  }")
            fwd_stores.append("\n".join(lines_s))

    fwd_out_params = ",\n    ".join(
        f"{'double' if sc.dtype == 'float64' else 'float'}* __restrict__ d_Out_{sc_i}"
        for sc_i, sc in enumerate(m.fwd_scatters)
    )
    fwd_body_code = "\n".join(f"      {s}" for s in fwd_stmts)
    fwd_kernel = f"""template <int kSplit>
__global__ void __launch_bounds__({fwd_lb}) {prefix}edge_demat_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    {fwd_out_params}) {{
  constexpr int kEW = {ew};
  constexpr int kSwPerBlk = {sw_per_blk};

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sw_id = tid / kEW;
  const int l_ch = tid & (kEW - 1);
  const unsigned ew_mask = ((1u << kEW) - 1u) << ((lane / kEW) * kEW);
  (void)ew_mask;

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

{chr(10).join(fwd_acc_decls)}
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));
  (void)ti; (void)static_arena;

  int32_t e = beg + s;
  while (true) {{
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    int64_t tj = 0;
    bool found = false;
    while (e < end) {{
      const int32_t j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      dx = xj4.x - xi4.x;
      dy = xj4.y - xi4.y;
      dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      e += kSplit;
      if (r2 > 1e-12f && r2 < rcut_sq) {{
        tj = static_cast<int64_t>(__float_as_int(xj4.w));
        found = true;
        break;
      }}
    }}
    if (!found) break;
    {{
      (void)tj;
{fwd_body_code}
{chr(10).join(fwd_acc_updates)}
    }}
  }}
{chr(10).join(fwd_stores)}
}}"""

    # --- 1b. Forward Host Launch Snippet (kSplit thresholds derived from CudaTargetInfo.sm_count) ---
    # Target >= 3 blocks/SM to hide latency on small/medium N, switching to kSplit=1
    # (zero forward atomics) once n_nodes fills >= 2 blocks/SM.
    thresh_1 = max(2048, 2 * sm_count * sw_per_blk)
    thresh_2 = max(1024, thresh_1 // 2)
    thresh_4 = max(384, thresh_1 // 4)
    thresh_8 = max(192, thresh_1 // 8)

    fwd_buf_decls = "\n".join(
        f"    {'double' if sc.dtype == 'float64' else 'float'}* out_buf_{sc_i} = "
        f"reinterpret_cast<{'double' if sc.dtype == 'float64' else 'float'}*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slots[sc_i]}]);"
        for sc_i, sc in enumerate(m.fwd_scatters)
    )
    fwd_memsets = "\n".join(
        f"        cudaMemsetAsync(out_buf_{sc_i}, 0, static_cast<size_t>(n_nodes) * {sc.width}ULL * sizeof({'double' if sc.dtype == 'float64' else 'float'}), stream);"
        for sc_i, sc in enumerate(m.fwd_scatters)
    )
    fwd_out_args = ", ".join(f"out_buf_{sc_i}" for sc_i in range(len(m.fwd_scatters)))

    def _fwd_call(split_k: int) -> str:
        args = f"n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, {fwd_out_args}"
        n_sw_expr = f"n_nodes * {split_k}" if split_k > 1 else "n_nodes"
        return (
            f"        const int blocks = ({n_sw_expr} + {sw_per_blk - 1}) / {sw_per_blk};\n"
            f"        {prefix}edge_demat::{prefix}edge_demat_fwd_csr<{split_k}><<<blocks, {block_threads}, 0, stream>>>({args});"
        )

    fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
{fwd_buf_decls}
    if (n_nodes > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr) return -4;
      if (ctx->csr.n_edges > 0 && ctx->csr.d_col_idx == nullptr) return -4;
      if (ctx->csr.n_edges == 0) {{
{fwd_memsets}
      }} else if (n_nodes <= {thresh_8}) {{
{fwd_memsets}
{_fwd_call(16)}
      }} else if (n_nodes <= {thresh_4}) {{
{fwd_memsets}
{_fwd_call(8)}
      }} else if (n_nodes <= {thresh_2}) {{
{fwd_memsets}
{_fwd_call(4)}
      }} else if (n_nodes <= {thresh_1}) {{
{fwd_memsets}
{_fwd_call(2)}
      }} else {{
{_fwd_call(1)}
      }}
    }}
  }}"""

    if fwd_only:
        return fwd_kernel, fwd_launch, "", ""

    # --- 2. Emit Backward Subwarp Kernel ---
    bwd_extra_exprs: dict[int, list[str]] = {}
    bwd_load_decls: list[str] = []
    for p_i, bp in enumerate(sw_plan.bwd_pieces):
        g = m.bwd_gathers[bp.gather_idx]
        ct = "double" if bp.dtype == "float64" else "float"
        zl = "0.0" if bp.dtype == "float64" else "0.0f"
        if g.d_out_uniform_const is not None:
            lit = (
                _f64_lit(g.d_out_uniform_const)
                if bp.dtype == "float64"
                else _f32_lit(g.d_out_uniform_const)
            )
            bwd_extra_exprs[bp.consumer_step] = [
                f"((l_ch == 0) ? {lit} : {zl})" for _ in range(bp.chan_extent)
            ]
        elif bp.placement.kind == "sharded":
            t_cnt = _ceil_div(bp.chan_extent, ew)
            n_loc = bp.outer_size * t_cnt
            bwd_load_decls.append(f"  float dout_p{p_i}[{n_loc}];")
            lines_l = [
                f"  {{\n    const float* in_p = d_dOut_{bp.gather_idx} + static_cast<int64_t>(i) * {g.width}LL + {bp.offset}LL;"
            ]
            for om in range(bp.outer_size):
                for tk in range(t_cnt):
                    loc_k = om * t_cnt + tk
                    c_ex = "l_ch" if tk == 0 else f"(l_ch + {tk * ew})"
                    idx_ex = f"{om * bp.chan_extent} + {c_ex}" if om > 0 else c_ex
                    if (tk + 1) * ew > bp.chan_extent:
                        lines_l.append(
                            f"    dout_p{p_i}[{loc_k}] = ({c_ex} < {bp.chan_extent}) ? __ldg(in_p + ({idx_ex})) : 0.0f;"
                        )
                    else:
                        lines_l.append(
                            f"    dout_p{p_i}[{loc_k}] = __ldg(in_p + ({idx_ex}));"
                        )
            lines_l.append("  }")
            bwd_load_decls.append("\n".join(lines_l))
            bwd_extra_exprs[bp.consumer_step] = [
                f"dout_p{p_i}[{k}]" for k in range(n_loc)
            ]
        else:
            n_loc = bp.chan_extent
            bwd_load_decls.append(f"  {ct} dout_p{p_i}[{n_loc}];")
            lines_l = [
                f"  {{\n    const {ct}* in_p = d_dOut_{bp.gather_idx} + static_cast<int64_t>(i) * {g.width}LL + {bp.offset}LL;"
            ]
            for loc_k in range(n_loc):
                lines_l.append(
                    f"    dout_p{p_i}[{loc_k}] = (l_ch == 0) ? __ldg(in_p + {loc_k}) : {zl};"
                )
            lines_l.append("  }")
            bwd_load_decls.append("\n".join(lines_l))
            bwd_extra_exprs[bp.consumer_step] = [
                f"dout_p{p_i}[{k}]" for k in range(n_loc)
            ]

    bwd_stmts, bwd_exprs = _emit_sharded_subgraph(
        plan,
        sym_shapes,
        sw_plan.bwd_topo,
        sw_plan.bwd_placements,
        ew=ew,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        extra_exprs=bwd_extra_exprs,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="sb",
    )
    eg_exprs = bwd_exprs[m.edge_grad_step]
    eg_needs_reduce = sw_plan.bwd_placements[m.edge_grad_step].kind == "partial_sum"
    eg_reduce_code = (
        "      #pragma unroll\n"
        "      for (int _o = kEW / 2; _o >= 1; _o >>= 1) {\n"
        "        gx += __shfl_xor_sync(ew_mask, gx, _o, kEW);\n"
        "        gy += __shfl_xor_sync(ew_mask, gy, _o, kEW);\n"
        "        gz += __shfl_xor_sync(ew_mask, gz, _o, kEW);\n"
        "      }\n"
        if eg_needs_reduce
        else ""
    )

    dyn_bwd_gathers = [
        (g_i, g) for g_i, g in enumerate(m.bwd_gathers) if g.d_out_step is not None
    ]
    bwd_in_params = "".join(
        f",\n    const {'double' if g.dtype == 'float64' else 'float'}* __restrict__ d_dOut_{g_i}"
        for g_i, g in dyn_bwd_gathers
    )
    bwd_body_code = "\n".join(f"      {s}" for s in bwd_stmts)
    bwd_kernel = f"""template <int kSplit, bool kVirial, bool kAtomVirial>
__global__ void __launch_bounds__({bwd_lb}) {prefix}edge_demat_bwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq{bwd_in_params},
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6,
    double* __restrict__ d_atom_virial6) {{
  constexpr int kEW = {ew};
  constexpr int kSwPerBlk = {sw_per_blk};

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sw_id = tid / kEW;
  const int l_ch = tid & (kEW - 1);
  const unsigned ew_mask = ((1u << kEW) - 1u) << ((lane / kEW) * kEW);
  (void)ew_mask;

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;

  double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
  if (i < n_nodes) {{
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));
  (void)ti; (void)static_arena;

{chr(10).join(bwd_load_decls)}
  float fi_c = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int32_t e = beg + s; e < end; e += kSplit) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < rcut_sq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      (void)tj;
{bwd_body_code}
      float gx = {eg_exprs[0]};
      float gy = {eg_exprs[1]};
      float gz = {eg_exprs[2]};
{eg_reduce_code}      if (l_ch < 3) {{
        const float gc = (l_ch == 0) ? gx : ((l_ch == 1) ? gy : gz);
        fi_c += gc;
        atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + static_cast<size_t>(l_ch), -gc);
      }}
      if constexpr (kVirial || kAtomVirial) {{
        if (l_ch == 0) {{
          const float w0 = -dx * gx;
          const float w1 = -dy * gy;
          const float w2 = -dz * gz;
          const float w3 = -0.5f * fmaf(dx, gy, dy * gx);
          const float w4 = -0.5f * fmaf(dx, gz, dz * gx);
          const float w5 = -0.5f * fmaf(dy, gz, dz * gy);
          v0 += w0; v1 += w1; v2 += w2;
          v3 += w3; v4 += w4; v5 += w5;
          if constexpr (kAtomVirial) {{
            atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 0ULL, 0.5 * static_cast<double>(w0));
            atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 1ULL, 0.5 * static_cast<double>(w1));
            atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 2ULL, 0.5 * static_cast<double>(w2));
            atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 3ULL, 0.5 * static_cast<double>(w3));
            atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 4ULL, 0.5 * static_cast<double>(w4));
            atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 5ULL, 0.5 * static_cast<double>(w5));
          }}
        }}
      }}
    }}
  }}
  if (l_ch < 3) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + static_cast<size_t>(l_ch), fi_c);
  }}
  if constexpr (kVirial || kAtomVirial) {{
    if (l_ch == 0) {{
      if constexpr (kVirial) {{
        cv0 = static_cast<double>(v0); cv1 = static_cast<double>(v1); cv2 = static_cast<double>(v2);
        cv3 = static_cast<double>(v3); cv4 = static_cast<double>(v4); cv5 = static_cast<double>(v5);
      }}
      if constexpr (kAtomVirial) {{
        atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 0ULL, 0.5 * static_cast<double>(v0));
        atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 1ULL, 0.5 * static_cast<double>(v1));
        atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 2ULL, 0.5 * static_cast<double>(v2));
        atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 3ULL, 0.5 * static_cast<double>(v3));
        atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 4ULL, 0.5 * static_cast<double>(v4));
        atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 5ULL, 0.5 * static_cast<double>(v5));
      }}
    }}
  }}
  }}
  if constexpr (kVirial) {{
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {{
      cv0 += __shfl_down_sync(0xffffffffu, cv0, off);
      cv1 += __shfl_down_sync(0xffffffffu, cv1, off);
      cv2 += __shfl_down_sync(0xffffffffu, cv2, off);
      cv3 += __shfl_down_sync(0xffffffffu, cv3, off);
      cv4 += __shfl_down_sync(0xffffffffu, cv4, off);
      cv5 += __shfl_down_sync(0xffffffffu, cv5, off);
    }}
    constexpr int kNumWarps = ({block_threads} + 31) / 32;
    __shared__ double s_vir[kNumWarps][6];
    const int wid = tid >> 5;
    if (lane == 0) {{
      s_vir[wid][0] = cv0; s_vir[wid][1] = cv1; s_vir[wid][2] = cv2;
      s_vir[wid][3] = cv3; s_vir[wid][4] = cv4; s_vir[wid][5] = cv5;
    }}
    __syncthreads();
    if (tid < 6) {{
      double tot = 0.0;
      #pragma unroll
      for (int w = 0; w < kNumWarps; ++w) tot += s_vir[w][tid];
      if (tot != 0.0) atomicAdd(d_virial6 + tid, tot);
    }}
  }}
}}"""

    code = f"""
namespace {prefix}edge_demat {{

{fwd_kernel}
{bwd_kernel}

}} // namespace {prefix}edge_demat
"""

    bwd_in_decls = "\n".join(
        f"    const {'double' if g.dtype == 'float64' else 'float'}* in_dout_{g_i} = "
        f"reinterpret_cast<const {'double' if g.dtype == 'float64' else 'float'}*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slots[g_i]}]);"
        for g_i, g in dyn_bwd_gathers
    )
    bwd_in_args = "".join(f", in_dout_{g_i}" for g_i, _ in dyn_bwd_gathers)

    def _bwd_dispatch(split_k: int) -> str:
        args = f"n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq{bwd_in_args}, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.d_atom_virial6"
        return (
            f"        if (cav) {{\n"
            f"          if (cv) {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, true, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"          else {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, false, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"        }} else if (cv) {{\n"
            f"          {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, true, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"        }} else {{\n"
            f"          {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, false, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"        }}"
        )

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
{bwd_in_decls}
    if (n_nodes > 0 && ctx->csr.n_edges > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr || ctx->csr.d_col_idx == nullptr || ctx->csr.d_f_f32 == nullptr) return -4;
      const bool cv = (ctx->csr.compute_virial != 0) && (ctx->csr.d_virial6 != nullptr);
      const bool cav = (ctx->csr.compute_atom_virial != 0) && (ctx->csr.d_atom_virial6 != nullptr);
      if (n_nodes <= {thresh_8}) {{
        const int blocks = (n_nodes * 16 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(16)}
      }} else if (n_nodes <= {thresh_4}) {{
        const int blocks = (n_nodes * 8 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(8)}
      }} else if (n_nodes <= {thresh_2}) {{
        const int blocks = (n_nodes * 4 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(4)}
      }} else if (n_nodes <= {thresh_1}) {{
        const int blocks = (n_nodes * 2 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(2)}
      }} else {{
        const int blocks = (n_nodes + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(1)}
      }}
    }}
  }}"""

    return code, fwd_launch, bwd_launch, ""


def try_emit_subwarp_edge_demat_fwd(
    m: GeneralEdgeDematMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    fwd_out_dyn_slots: typing.Sequence[int],
    target: typing.Any | None = None,
) -> tuple[str, str] | None:
    """Emit zero-SMEM channel-parallel subwarp forward CSR kernel when per-lane SMEM constrains occupancy.

    Triggered strictly by ``CudaTargetInfo``: activates when per-lane static SMEM
    for 128 threads/block (``total_f32_w * 128 * 4``) exceeds
    ``target.shared_memory_per_block``, which would otherwise force 64-thread
    blocks (4 warps/SM) or dynamic-SMEM fallback. Backward remains per-edge to
    avoid replicating scalar/angular Jacobian work across subwarp lanes.
    """
    smem_per_blk = int(getattr(target, "shared_memory_per_block", 49152))
    total_f32_w = sum(
        sc.width for sc in m.fwd_scatters if sc.dtype == "float32" and sc.width > 16
    )
    if total_f32_w * 128 * 4 <= smem_per_blk:
        return None
    # Reuse the shared forward analysis/codegen path without running backward analysis.
    res = try_emit_subwarp_edge_demat_kernels(
        m,
        plan=plan,
        sym_shapes=sym_shapes,
        prefix=prefix,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        fwd_out_dyn_slots=fwd_out_dyn_slots,
        bwd_in_dyn_slots=(),
        target=target,
        fwd_only=True,
    )
    if res is None:
        return None
    fwd_only_kernel, fwd_launch, _, _ = res
    return fwd_only_kernel, fwd_launch


__all__ = [
    "BwdGatherPiece",
    "LanePlacement",
    "ScatterPiece",
    "SubwarpDematPlan",
    "try_emit_subwarp_edge_demat_fwd",
    "try_emit_subwarp_edge_demat_kernels",
]
