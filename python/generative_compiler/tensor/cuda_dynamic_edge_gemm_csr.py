"""Fused small per-edge GEMM + pointwise epilogue + CSR reduction & coordinate VJP.

Implements Issue #78: when a dynamic ``(N, E)`` TensorIR program evaluates one
or more small static-weight per-edge feature projections (e.g.
``einsum("ec,ch->eh", x, W)`` or ``einsum("ec,hc->eh", x, W)``) combined with
biases and pointwise nonlinearities (``tanh``, ``silu``, ``exp``, ``sqrt``,
etc.) feeding a single CSR destination reduction
(``runtime_indexed_scatter_add`` on ``dst_idx``), this pass fuses the entire
forward edge-MLP + CSR reduction and (when present) its reverse-mode coordinate
VJP into portable tiled SIMT + ``__shared__``-memory CUDA kernels.

Key properties
--------------
- **Zero intermediate ``(E, H)`` HBM buffers and zero cuBLAS launches** for the
  fused per-edge projections: static weights ``W_0, W_1, ...`` are loaded
  cooperatively into ``__shared__`` memory once per threadblock and broadcast
  with zero bank conflicts across SIMT edge lanes while hidden vectors remain
  in per-thread registers.
- **Supports both forward-only inference and inference + coordinate VJP**:
  reverse-mode kernels recompute small hidden vectors in registers, apply
  activation derivatives and transposed weight products ``W^T`` from shared
  memory, and write forces/virial (MLIP CSR bridge mode) or ``edge_grad``
  (direct dynamic execution mode) directly without materializing forward hidden
  tensors.
- **Dual execution mode**:
  1. *MLIP CSR bridge mode* (``ctx->csr.d_x4 != nullptr``): consumes CSR
     ``(d_row_ptr, d_col_idx, d_x4)`` directly with cutoff filtering and writes
     conservative forces + total/per-atom virial into ``ctx->csr``.
  2. *Direct dynamic CUDA mode* (``ctx->csr.d_x4 == nullptr``): uses GPU
     ``auto_csr`` for sorted ``dst_idx`` (zero-contention CSR row tiling) and a
     shared-weight edge-parallel fallback for unsorted ``dst_idx``, writing
     ``edge_grad`` coalesced with zero atomics.
- **Fail-closed with explicit diagnostics**: preserves the incumbent unfused
  path and records a structured ``rejection_reason`` whenever external edge
  consumers, mutable/trainable weights, unsupported dtypes/ops/layouts,
  register/SMEM/occupancy caps, or a linear final projection better hoisted
  after ``scatter_add`` apply.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from .cuda_dynamic_bss_inline_edge import (
    _PURE_EDGE_OPS,
    _f32_lit,
    _is_e_step,
    _is_static_step,
    _ravel,
    _tail_shape,
    _uniform_val_to_float,
    _unravel,
)
from .cuda_dynamic_edge_demat import (
    EdgeDematCostDecision,
    _is_n_step,
    _validate_demat_edge_step,
    evaluate_edge_demat_cost,
)
from .cuda_resident_dynamic_plan import SymDim

# Supported per-edge pointwise/structural ops (shared with Pass 3 scalar demat)
# plus small static-weight ``einsum`` feature projections.
_EDGE_GEMM_CSR_OPS = _PURE_EDGE_OPS | frozenset(("einsum",))


@dataclass(frozen=True)
class EdgeGemmProjection:
    """Single static-weight per-edge ``einsum`` projection inside a fused region."""

    step: int
    input_step: int
    weight_step: int
    in_width: int
    out_width: int
    weight_transposed: bool  # False: W[k, m] (K, M); True: W[m, k] (M, K)
    coeff: float


@dataclass(frozen=True)
class EdgeGemmWeightSlot:
    """Block-shared-memory layout entry for one unique static weight tensor."""

    weight_step: int
    n_elems: int
    smem_offset: int  # Float element offset inside block ``smem_w`` (4-float aligned)
    static_arena_offset: int | None
    uniform_const: float | None
    const_values: tuple[float, ...] | None


@dataclass(frozen=True)
class EdgeGemmCsrMatch:
    """Verified fused small per-edge GEMM + CSR reduction (+ optional VJP) region."""

    edge_vec_step: int
    edge_vec_dim: int
    dst_idx_step: int
    dst_type_e_step: int | None
    src_type_e_step: int | None
    payload_step: int
    fwd_scatter_step: int
    out_width: int
    d_out_step: int | None
    d_out_uniform_const: float | None
    bwd_gather_step: int | None
    edge_grad_step: int | None
    fwd_edge_steps: tuple[int, ...]
    bwd_edge_steps: tuple[int, ...]
    fwd_projections: tuple[EdgeGemmProjection, ...]
    bwd_projections: tuple[EdgeGemmProjection, ...]
    weight_slots: tuple[EdgeGemmWeightSlot, ...]
    weight_smem_floats: int
    all_absorbed_e_steps: frozenset[int]
    supports_csr_x4_bridge: bool
    cost: EdgeDematCostDecision
    row_sym: str = "N"
    edge_sym: str = "E"


@dataclass(frozen=True)
class EdgeGemmCsrDiagnostic:
    """Diagnostic record emitted into manifest even when fusion is rejected."""

    matched: bool
    candidate_seen: bool
    rejection_reason: str | None
    rejection_detail: str
    cost: EdgeDematCostDecision | None = None


def _unwrap_static_view(
    plan: typing.Any,
    s: int,
) -> tuple[int, bool]:
    """Unwrap pure static ``reshape``/``stop_gradient``/2D ``transpose`` views.

    Returns ``(root_step, transposed_2d)`` where ``transposed_2d`` tracks whether
    an odd number of 2D axis swaps ``(1, 0)`` were unwrapped.

    Never unwraps a shape-changing ``reshape`` across a ``transpose`` (in either
    direction), because reinterpreting linear element order after a 2D transpose
    changes element layout and cannot be represented by a simple ``(r, c) <-> (c, r)``
    swap on the root buffer.
    """
    cur = s
    transposed = False
    shape_changed_by_reshape = False
    while True:
        st = plan.steps[cur]
        op = st.node.op
        if op == "stop_gradient" and len(st.inputs) == 1:
            cur = st.inputs[0]
            continue
        if op == "reshape" and len(st.inputs) == 1:
            in_s = st.inputs[0]
            changes_shape = st.node.spec.shape != plan.steps[in_s].node.spec.shape
            if transposed and changes_shape:
                break
            if changes_shape:
                shape_changed_by_reshape = True
            cur = in_s
            continue
        if (
            op == "transpose"
            and len(st.inputs) == 1
            and tuple(int(ax) for ax in st.node.attrs.get("axes", ())) == (1, 0)
        ):
            if shape_changed_by_reshape:
                break
            transposed = not transposed
            cur = st.inputs[0]
            continue
        break
    return cur, transposed


def _is_frozen_static_step(
    plan: typing.Any,
    s: int,
    *,
    static_names: frozenset[str],
    mutable_static_steps: frozenset[int],
) -> bool:
    """Return True if static step ``s`` is immutable across runtime evaluations."""
    root, _ = _unwrap_static_view(plan, s)
    st = plan.steps[root]
    op = st.node.op
    if op == "constant":
        return True
    if op == "input":
        return st.node.attrs.get("name") in static_names
    return root not in mutable_static_steps and s not in mutable_static_steps


def _match_static_edge_einsum(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    s: int,
    *,
    static_names: frozenset[str],
    mutable_static_steps: frozenset[int],
    static_offsets: typing.Mapping[int, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    edge_sym: str = "E",
) -> tuple[EdgeGemmProjection | None, str | None]:
    """Validate a per-edge ``einsum`` against a frozen static weight tensor.

    Supports ``ec,ch->eh``, ``ec,hc->eh``, ``ch,ec->eh``, ``hc,ec->eh``,
    ``ec,c->e``, and ``c,ec->e`` in ``float32``.
    """
    st = plan.steps[s]
    if st.node.op != "einsum" or len(st.inputs) != 2:
        return None, "unsupported_einsum_layout"

    in0, in1 = st.inputs
    sh0, sh1 = sym_shapes[in0], sym_shapes[in1]
    sh_out = sym_shapes[s]
    if not _is_e_step(sh_out, edge_sym):
        return None, "unsupported_einsum_layout"

    labels = tuple(
        tuple(int(x) for x in grp) for grp in st.node.attrs.get("labels", ())
    )
    out_lbl = tuple(int(x) for x in st.node.attrs.get("output", ()))
    if len(labels) != 2:
        return None, "unsupported_einsum_layout"

    if _is_e_step(sh0, edge_sym) and _is_static_step(sh1):
        x_s, w_s = in0, in1
        lx, lw = labels[0], labels[1]
    elif _is_e_step(sh1, edge_sym) and _is_static_step(sh0):
        x_s, w_s = in1, in0
        lx, lw = labels[1], labels[0]
    else:
        return None, "non_static_weight"

    if (
        st.node.spec.dtype != "float32"
        or plan.steps[x_s].node.spec.dtype != "float32"
        or plan.steps[w_s].node.spec.dtype != "float32"
    ):
        return None, "unsupported_dtype"

    if not _is_frozen_static_step(
        plan,
        w_s,
        static_names=static_names,
        mutable_static_steps=mutable_static_steps,
    ):
        return None, "mutable_weight"

    # Unwrap virtual static 2D transpose/reshape (e.g. ``h @ W.T``) directly onto the
    # underlying frozen weight matrix so we never materialize a transposed copy.
    w_root, w_view_transposed = _unwrap_static_view(plan, w_s)
    w_node = plan.steps[w_root].node
    if (
        w_root not in static_offsets
        and w_root not in uniform_constants
        and w_node.op != "constant"
    ):
        return None, "unsupported_weight_storage"

    x_sh = sym_shapes[x_s]
    w_sh = sym_shapes[w_s]
    w_root_sh = sym_shapes[w_root]
    if (
        len(lx) != 2
        or len(x_sh) != 2
        or x_sh[0] != SymDim(edge_sym, 1)
        or x_sh[1].sym is not None
    ):
        return None, "unsupported_einsum_layout"

    e_lbl, k_lbl = lx
    if e_lbl == k_lbl:
        return None, "unsupported_einsum_layout"
    in_w = int(x_sh[1].factor)

    coeff_raw = st.node.attrs.get("coefficient", (1, 1))
    coeff = float(Fraction(*coeff_raw))

    # Rank-2 output: (E, K) @ (K, M) -> (E, M) or (E, K) @ (M, K) -> (E, M).
    if len(out_lbl) == 2 and len(lw) == 2 and len(w_sh) == 2 and len(sh_out) == 2:
        if out_lbl[0] != e_lbl:
            return None, "unsupported_einsum_layout"
        m_lbl = out_lbl[1]
        if m_lbl in (e_lbl, k_lbl):
            return None, "unsupported_einsum_layout"
        if sh_out[0] != SymDim(edge_sym, 1) or sh_out[1].sym is not None:
            return None, "unsupported_einsum_layout"
        out_w = int(sh_out[1].factor)
        if lw == (k_lbl, m_lbl):
            if int(w_sh[0].factor) != in_w or int(w_sh[1].factor) != out_w:
                return None, "unsupported_einsum_layout"
            eff_trans = w_view_transposed
            if len(w_root_sh) != 2:
                return None, "unsupported_einsum_layout"
            exp_r, exp_c = (out_w, in_w) if eff_trans else (in_w, out_w)
            if int(w_root_sh[0].factor) != exp_r or int(w_root_sh[1].factor) != exp_c:
                return None, "unsupported_einsum_layout"
            return (
                EdgeGemmProjection(
                    step=s,
                    input_step=x_s,
                    weight_step=w_root,
                    in_width=in_w,
                    out_width=out_w,
                    weight_transposed=eff_trans,
                    coeff=coeff,
                ),
                None,
            )
        if lw == (m_lbl, k_lbl):
            if int(w_sh[0].factor) != out_w or int(w_sh[1].factor) != in_w:
                return None, "unsupported_einsum_layout"
            eff_trans = not w_view_transposed
            if len(w_root_sh) != 2:
                return None, "unsupported_einsum_layout"
            exp_r, exp_c = (out_w, in_w) if eff_trans else (in_w, out_w)
            if int(w_root_sh[0].factor) != exp_r or int(w_root_sh[1].factor) != exp_c:
                return None, "unsupported_einsum_layout"
            return (
                EdgeGemmProjection(
                    step=s,
                    input_step=x_s,
                    weight_step=w_root,
                    in_width=in_w,
                    out_width=out_w,
                    weight_transposed=eff_trans,
                    coeff=coeff,
                ),
                None,
            )
        return None, "unsupported_einsum_layout"

    # Rank-1 output: (E, K) @ (K,) -> (E,).
    if len(out_lbl) == 1 and len(lw) == 1 and len(w_sh) == 1 and len(sh_out) == 1:
        if out_lbl[0] != e_lbl or lw[0] != k_lbl or w_view_transposed:
            return None, "unsupported_einsum_layout"
        if sh_out[0] != SymDim(edge_sym, 1) or int(w_sh[0].factor) != in_w:
            return None, "unsupported_einsum_layout"
        return (
            EdgeGemmProjection(
                step=s,
                input_step=x_s,
                weight_step=w_root,
                in_width=in_w,
                out_width=1,
                weight_transposed=False,
                coeff=coeff,
            ),
            None,
        )

    return None, "unsupported_einsum_layout"


def _is_static_broadcast_scalar(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    s: int,
    uniform_constants: typing.Mapping[int, typing.Any],
) -> bool:
    """Return True if step ``s`` is a uniform scalar broadcast onto E-axis."""
    if s in uniform_constants:
        return True
    st = plan.steps[s]
    if (
        _is_static_step(sym_shapes[s])
        and prod(int(d.factor) for d in sym_shapes[s]) == 1
    ):
        return True
    if st.node.op == "broadcast" and len(st.inputs) == 1:
        ch = st.inputs[0]
        if (
            _is_static_step(sym_shapes[ch])
            and prod(int(d.factor) for d in sym_shapes[ch]) == 1
        ):
            return True
    return False


def _detect_linear_final_projection(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    payload_step: int,
    fwd_proj_by_step: typing.Mapping[int, EdgeGemmProjection],
    uniform_constants: typing.Mapping[int, typing.Any],
) -> tuple[bool, int]:
    """Detect if ``payload_step`` is linear in a final static projection ``W_last``.

    When there is no outer nonlinearity or edge-dependent modulation between the
    final per-edge matmul ``x_e @ W_last`` and ``runtime_indexed_scatter_add``,
    ``sum_{e in N(i)} (x_e @ W_last) == (sum_{e in N(i)} x_e) @ W_last`` can be
    reassociated and hoisted onto the N-axis to save O(degree) FLOPs.
    """
    cur = payload_step
    visited: set[int] = set()
    while cur not in visited:
        visited.add(cur)
        if cur in fwd_proj_by_step:
            proj = fwd_proj_by_step[cur]
            return True, proj.in_width
        st = plan.steps[cur]
        op = st.node.op
        if op in ("reshape", "stop_gradient", "transpose"):
            cur = st.inputs[0]
            continue
        if op == "add":
            # Unwrap single-term linear scaling or addition with exact zero terms.
            nz_terms: list[int] = []
            for ch, cf in zip(st.inputs, st.node.attrs["coefficients"], strict=True):
                if cf == (0, 1):
                    continue
                if (
                    ch in uniform_constants
                    and _uniform_val_to_float(uniform_constants[ch]) == 0.0
                ):
                    continue
                nz_terms.append(ch)
            if len(nz_terms) == 1:
                cur = nz_terms[0]
                continue
            return False, 0
        if op == "multiply" and len(st.inputs) == 2:
            a0, a1 = st.inputs
            if _is_static_broadcast_scalar(plan, sym_shapes, a0, uniform_constants):
                cur = a1
                continue
            if _is_static_broadcast_scalar(plan, sym_shapes, a1, uniform_constants):
                cur = a0
                continue
            return False, 0
        return False, 0
    return False, 0


def _schedule_min_live_topo(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    steps_set: set[int],
    *,
    external_roots: set[int],
) -> tuple[int, ...]:
    """Produce a topological schedule that greedily minimizes peak live float registers.

    Among ready steps (all in-set dependencies scheduled), prefers steps that
    retire live tensors immediately and smaller-width steps before wider ones.
    """
    if not steps_set:
        return ()
    in_deg: dict[int, int] = {}
    users: dict[int, list[int]] = {s: [] for s in steps_set}
    for s in steps_set:
        deps = [ch for ch in plan.steps[s].inputs if ch in steps_set]
        uniq_deps = set(deps)
        in_deg[s] = len(uniq_deps)
        for ch in uniq_deps:
            users[ch].append(s)

    rem_uses: dict[int, int] = {s: len(users[s]) for s in steps_set}
    widths: dict[int, int] = {
        s: (
            int(prod(_tail_shape(sym_shapes[s])))
            if (not _is_static_step(sym_shapes[s])) and len(sym_shapes[s]) > 1
            else 1
        )
        for s in steps_set
    }
    ready = [s for s in steps_set if in_deg[s] == 0]
    order: list[int] = []
    while ready:
        # Score each ready step:
        # 1. Prefer steps that immediately shrink the live register set (added - freed < 0).
        # 2. Prefer non-einsum steps that consume an already-live wide tensor so open
        #    elementwise chains (e.g. silu derivative) finish and retire their operands
        #    before launching the next einsum projection.
        # 3. Prefer smaller-width steps, then original topological order.
        def _priority(s: int) -> tuple[int, int, int, int]:
            st = plan.steps[s]
            is_view = st.node.op in (
                "reshape",
                "broadcast",
                "transpose",
                "slice",
                "concat",
                "gather",
                "indexed_gather",
                "stop_gradient",
            )
            freed = 0
            for ch in set(st.inputs):
                if ch in steps_set and rem_uses[ch] == 1:
                    freed += widths[ch]
            added = 0 if is_view else widths[s]
            delta = added - freed
            # Defer starting a new einsum while non-einsum ops can retire open chains.
            is_einsum = 1 if st.node.op == "einsum" else 0
            return (0 if delta < 0 else (1 if delta == 0 else 2), is_einsum, delta, s)

        ready.sort(key=_priority)
        cur = ready.pop(0)
        order.append(cur)
        for ch in set(plan.steps[cur].inputs):
            if ch in steps_set:
                rem_uses[ch] -= 1
        for u in users[cur]:
            in_deg[u] -= 1
            if in_deg[u] == 0:
                ready.append(u)
    return tuple(order)


def _estimate_peak_live_floats(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    topo: tuple[int, ...],
    *,
    sink_step: int,
) -> int:
    """Compute realistic peak simultaneously-live per-edge float registers for ``topo``.

    Steps that cross a cross-lane boundary (``einsum``, ``reduce``, ``concat``,
    ``gather``, ``scatter_add``, or the sink output) must keep their full width ``W``
    live in registers. Pure elementwise intermediates (such as the multi-op expansion
    of ``silu(z) = z / (1 + exp(-z))`` and its derivative) whose consumers are all
    same-width elementwise ops execute element-by-element inside unrolled loops and
    only require O(1) scalar temporaries rather than separate full ``float[W]`` arrays.
    """
    if not topo:
        return 0
    _view_ops = frozenset(
        (
            "reshape",
            "broadcast",
            "transpose",
            "slice",
            "concat",
            "gather",
            "indexed_gather",
            "stop_gradient",
        )
    )
    _elemwise_ops = frozenset(
        (
            "add",
            "multiply",
            "divide",
            "sqrt",
            "power",
            "tanh",
            "exp",
            "log",
            "sin",
            "cos",
            "abs",
            "clip",
            "maximum",
            "minimum",
            "where",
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
            "cast",
        )
    )
    topo_set = set(topo)
    pos = {s: idx for idx, s in enumerate(topo)}
    last_use: dict[int, int] = {s: pos[s] for s in topo}
    users: dict[int, list[int]] = {s: [] for s in topo}
    for idx, s in enumerate(topo):
        for ch in plan.steps[s].inputs:
            if ch in last_use:
                last_use[ch] = max(last_use[ch], idx)
                users[ch].append(s)
    if sink_step in last_use:
        last_use[sink_step] = len(topo)

    raw_w: dict[int, int] = {}
    for s in topo:
        sh = sym_shapes[s]
        raw_w[s] = (
            int(prod(_tail_shape(sh)))
            if (not _is_static_step(sh)) and len(sh) > 1
            else 1
        )

    # Determine whether each step needs a full-width register array or only O(1)
    # scalar temporaries within a fused same-width pointwise loop.
    widths: dict[int, int] = {}
    for s in topo:
        op = plan.steps[s].node.op
        if op in _view_ops:
            widths[s] = 0
        elif (
            op in _elemwise_ops
            and s != sink_step
            and raw_w[s] >= 4
            and users[s]
            and all(
                u in topo_set
                and plan.steps[u].node.op in _elemwise_ops
                and raw_w[u] == raw_w[s]
                for u in users[s]
            )
        ):
            # Pure intra-chain pointwise intermediate (scalarized across loop lanes).
            widths[s] = 2
        else:
            widths[s] = raw_w[s]

    live: set[int] = set()
    peak = 0
    for idx, s in enumerate(topo):
        if widths[s] > 0:
            live.add(s)
        cur_live = sum(widths[u] for u in live)
        peak = max(peak, cur_live)
        # Retire tensors whose last consumer was this step.
        live = {u for u in live if last_use[u] > idx}
    return peak


def _plan_weight_smem_slots(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    projections: typing.Sequence[EdgeGemmProjection],
    *,
    static_offsets: typing.Mapping[int, int],
    uniform_constants: typing.Mapping[int, typing.Any],
) -> tuple[tuple[EdgeGemmWeightSlot, ...], int]:
    """Deduplicate static weight matrices and lay out 16B-aligned SMEM offsets."""
    slots: list[EdgeGemmWeightSlot] = []
    seen: set[int] = set()
    cursor = 0
    for proj in projections:
        ws = proj.weight_step
        if ws in seen:
            continue
        seen.add(ws)
        sh = sym_shapes[ws]
        n_elems = int(prod(int(d.factor) for d in sh))
        # 4-float (16-byte) alignment for clean coalesced block loads.
        cursor = (cursor + 3) & ~3
        u_const: float | None = None
        c_vals: tuple[float, ...] | None = None
        s_off: int | None = None
        if ws in uniform_constants:
            u_const = _uniform_val_to_float(uniform_constants[ws])
        elif ws in static_offsets:
            s_off = int(static_offsets[ws])
        elif plan.steps[ws].node.op == "constant":
            raw_vals = plan.steps[ws].node.attrs.get("values", ())
            c_vals = tuple(float(Fraction(*v)) for v in raw_vals)
        slots.append(
            EdgeGemmWeightSlot(
                weight_step=ws,
                n_elems=n_elems,
                smem_offset=cursor,
                static_arena_offset=s_off,
                uniform_const=u_const,
                const_values=c_vals,
            )
        )
        cursor += n_elems
    total_floats = (cursor + 3) & ~3
    return tuple(slots), total_floats


def match_edge_gemm_csr(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    excluded_steps: frozenset[int] = frozenset(),
    static_names: frozenset[str] = frozenset(),
    uniform_constants: typing.Mapping[int, typing.Any] | None = None,
    static_offsets: typing.Mapping[int, int] | None = None,
    mutable_static_steps: frozenset[int] = frozenset(),
    trace_extents: typing.Mapping[str, int] | None = None,
    max_width: int = 64,
    max_edge_ops: int = 240,
    max_weight_smem_bytes: int = 24576,
    max_regs_per_thread: int = 160,
    min_occupancy: float = 0.25,
    row_sym: str = "N",
    edge_sym: str = "E",
    canonical_dst_idx_step: int | None = None,
) -> tuple[EdgeGemmCsrMatch | None, EdgeGemmCsrDiagnostic]:
    """Match small static-weight per-edge projections + epilogue + single CSR reduction.

    Returns ``(match_or_none, diagnostic)``. When the program contains per-edge
    ``einsum`` ops feeding a CSR destination reduction but cannot be fused,
    ``diagnostic.rejection_reason`` records the exact fail-closed reason.
    """
    u_consts = uniform_constants or {}
    s_offs = static_offsets or {}

    # Quick screen: only evaluate programs that actually have an edge-axis einsum
    # and a runtime_indexed_scatter_add on axis 0.
    has_e_einsum = any(
        i not in excluded_steps
        and st.node.op == "einsum"
        and _is_e_step(sym_shapes[i], edge_sym)
        for i, st in enumerate(plan.steps)
    )
    if not has_e_einsum:
        return None, EdgeGemmCsrDiagnostic(
            matched=False,
            candidate_seen=False,
            rejection_reason=None,
            rejection_detail="No per-edge einsum steps present.",
        )

    def _reject(
        reason: str,
        detail: str,
        cost: EdgeDematCostDecision | None = None,
    ) -> tuple[None, EdgeGemmCsrDiagnostic]:
        return None, EdgeGemmCsrDiagnostic(
            matched=False,
            candidate_seen=True,
            rejection_reason=reason,
            rejection_detail=detail,
            cost=cost,
        )

    # 1. Identify E-axis runtime inputs.
    edge_vec_step: int | None = None
    edge_vec_dim: int = 0
    dst_idx_step: int | None = None
    dst_type_e_step: int | None = None
    src_type_e_step: int | None = None
    allowed_e_inputs: set[int] = set()

    for inp_i in plan.inputs:
        if not _is_e_step(sym_shapes[inp_i], edge_sym):
            continue
        sh = sym_shapes[inp_i]
        dt = plan.steps[inp_i].node.spec.dtype
        name = plan.steps[inp_i].node.attrs.get("name")
        if (canonical_dst_idx_step is not None and inp_i == canonical_dst_idx_step) or (
            canonical_dst_idx_step is None and name == "dst_idx"
        ):
            if sh != (SymDim(edge_sym, 1),) or dt != "int64":
                return _reject(
                    "unsupported_dtype",
                    f"dst_idx must be int64 ({edge_sym},), got {dt} {sh}.",
                )
            dst_idx_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_type_e":
            if sh != (SymDim(edge_sym, 1),) or dt != "int64":
                return _reject(
                    "unsupported_dtype",
                    f"dst_type_e must be int64 ({edge_sym},), got {dt} {sh}.",
                )
            dst_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "src_type_e":
            if sh != (SymDim(edge_sym, 1),) or dt != "int64":
                return _reject(
                    "unsupported_dtype",
                    f"src_type_e must be int64 ({edge_sym},), got {dt} {sh}.",
                )
            src_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif edge_vec_step is None and (
            name == "edge_vec"
            or (len(sh) == 2 and sh[0] == SymDim(edge_sym, 1) and sh[1].sym is None)
        ):
            if dt != "float32":
                return _reject(
                    "unsupported_dtype",
                    f"Edge input {name!r} has unsupported dtype {dt} (requires float32).",
                )
            if len(sh) != 2 or sh[0] != SymDim(edge_sym, 1) or sh[1].sym is not None:
                return _reject(
                    "unsupported_edge_input",
                    f"Edge input {name!r} has unsupported shape {sh}.",
                )
            dim_in = int(sh[1].factor)
            if dim_in < 1 or dim_in > max_width:
                return _reject(
                    "width_exceeds_cap",
                    f"Edge input {name!r} width {dim_in} exceeds cap {max_width}.",
                )
            edge_vec_step = inp_i
            edge_vec_dim = dim_in
            allowed_e_inputs.add(inp_i)
        else:
            return _reject(
                "unsupported_edge_input",
                f"Unsupported E-axis input {name!r} ({dt}, {sh}).",
            )

    if edge_vec_step is None or dst_idx_step is None:
        return None, EdgeGemmCsrDiagnostic(
            matched=False,
            candidate_seen=False,
            rejection_reason=None,
            rejection_detail="Missing edge_vec or dst_idx E-axis input.",
        )

    # 2. Locate the single CSR destination scatter_add(payload_e, dst_idx).
    scatter_candidates: list[tuple[int, int]] = []
    for i, st in enumerate(plan.steps):
        if i in excluded_steps or st.node.op != "runtime_indexed_scatter_add":
            continue
        if len(st.inputs) != 2 or tuple(st.node.attrs.get("axes", ())) != (0,):
            continue
        pay_s, idx_s = st.inputs
        if idx_s != dst_idx_step:
            continue
        if not _is_n_step(sym_shapes[i], row_sym) or not _is_e_step(
            sym_shapes[pay_s], edge_sym
        ):
            continue
        scatter_candidates.append((i, pay_s))

    if len(scatter_candidates) == 0:
        return None, EdgeGemmCsrDiagnostic(
            matched=False,
            candidate_seen=False,
            rejection_reason=None,
            rejection_detail="No CSR destination scatter_add on dst_idx.",
        )
    if len(scatter_candidates) > 1:
        return _reject(
            "multiple_scatter_reductions",
            f"Found {len(scatter_candidates)} CSR scatter_add reductions (only 1 supported).",
        )

    fwd_scatter_step, payload_step = scatter_candidates[0]
    if fwd_scatter_step in u_consts:
        return _reject(
            "uniform_constant_scatter",
            f"Scatter output step {fwd_scatter_step} is folded into uniform_constants.",
        )
    if (
        plan.steps[fwd_scatter_step].node.spec.dtype != "float32"
        or plan.steps[payload_step].node.spec.dtype != "float32"
    ):
        return _reject(
            "unsupported_dtype",
            f"Scatter payload/output must be float32, got "
            f"{plan.steps[payload_step].node.spec.dtype} -> {plan.steps[fwd_scatter_step].node.spec.dtype}.",
        )

    out_tail = _tail_shape(sym_shapes[fwd_scatter_step])
    out_width = int(prod(out_tail)) if out_tail else 1
    if out_width < 1 or out_width > max_width:
        return _reject(
            "width_exceeds_cap",
            f"Scatter output width W={out_width} outside supported [1, {max_width}].",
        )

    # 3. Check outputs: support BOTH forward-only (no edge_grad) AND forward + coordinate VJP!
    outputs_map = dict(plan.outputs)
    edge_grad_step: int | None = outputs_map.get("edge_grad")
    # Also accept ``grad_<name>`` or ``bar_<name>`` produced directly by transpose_program.
    if edge_grad_step is None:
        edge_vec_name = plan.steps[edge_vec_step].node.attrs.get("name", "edge_vec")
        edge_grad_step = outputs_map.get(f"grad_{edge_vec_name}")
        if edge_grad_step is None:
            edge_grad_step = outputs_map.get(f"bar_{edge_vec_name}")

    for out_name, out_s in outputs_map.items():
        if out_s == edge_grad_step:
            continue
        if _is_e_step(sym_shapes[out_s], edge_sym):
            return _reject(
                "extra_edge_output",
                f"Program has extra {edge_sym}-axis output {out_name!r} (step {out_s}).",
            )

    if edge_grad_step is not None:
        if edge_grad_step in excluded_steps:
            return _reject("excluded_step", "edge_grad step is excluded.")
        if edge_grad_step in u_consts:
            return _reject(
                "uniform_constant_edge_grad",
                f"edge_grad step {edge_grad_step} is folded into uniform_constants.",
            )
        if (
            sym_shapes[edge_grad_step]
            != (SymDim(edge_sym, 1), SymDim(None, edge_vec_dim))
            or plan.steps[edge_grad_step].node.spec.dtype != "float32"
        ):
            return _reject(
                "unsupported_dtype",
                f"edge_grad shape/dtype {sym_shapes[edge_grad_step]} / "
                f"{plan.steps[edge_grad_step].node.spec.dtype} incompatible with edge_vec.",
            )
        if not (fwd_scatter_step < edge_grad_step):
            return _reject(
                "unsupported_schedule_order",
                "edge_grad step does not follow forward scatter_add.",
            )

    # 4. Collect and validate all forward E-axis ancestors of payload_step.
    fwd_set: set[int] = set()
    fwd_proj_by_step: dict[int, EdgeGemmProjection] = {}
    stack = [payload_step]
    while stack:
        s = stack.pop()
        if s in fwd_set or s in allowed_e_inputs:
            continue
        if _is_static_step(sym_shapes[s]):
            continue
        if not _is_e_step(sym_shapes[s], edge_sym) or s in excluded_steps:
            return _reject(
                "unsupported_edge_dependency",
                f"Forward {edge_sym}-axis step {s} depends on unsupported non-edge step.",
            )
        st = plan.steps[s]
        if st.node.op == "einsum":
            proj, err = _match_static_edge_einsum(
                plan,
                sym_shapes,
                s,
                static_names=static_names,
                mutable_static_steps=mutable_static_steps,
                static_offsets=s_offs,
                uniform_constants=u_consts,
                edge_sym=edge_sym,
            )
            if proj is None:
                return _reject(
                    err or "unsupported_einsum_layout",
                    f"Forward einsum step {s} rejected ({err}).",
                )
            if proj.in_width > max_width or proj.out_width > max_width:
                return _reject(
                    "width_exceeds_cap",
                    f"Forward einsum step {s} width ({proj.in_width}->{proj.out_width}) "
                    f"exceeds cap {max_width}.",
                )
            fwd_proj_by_step[s] = proj
        else:
            if st.node.op not in _PURE_EDGE_OPS:
                return _reject(
                    "unsupported_edge_op",
                    f"Forward op {st.node.op!r} (step {s}) is not supported.",
                )
            if not _validate_demat_edge_step(
                plan,
                sym_shapes,
                s,
                max_width=max_width,
                dst_type_e_step=dst_type_e_step,
                src_type_e_step=src_type_e_step,
                static_offsets=s_offs,
                uniform_constants=u_consts,
                edge_sym=edge_sym,
            ):
                sh_s = sym_shapes[s]
                w_s = int(prod(_tail_shape(sh_s))) if len(sh_s) > 1 else 1
                if w_s > max_width:
                    return _reject(
                        "width_exceeds_cap",
                        f"Forward step {s} width {w_s} exceeds cap {max_width}.",
                    )
                if st.node.spec.dtype != "float32":
                    return _reject(
                        "unsupported_dtype",
                        f"Forward step {s} has unsupported dtype {st.node.spec.dtype}.",
                    )
                return _reject(
                    "unsupported_edge_op",
                    f"Forward step {s} ({st.node.op}) failed scalar/vector validation.",
                )
        fwd_set.add(s)
        stack.extend(st.inputs)

    if not fwd_proj_by_step:
        return None, EdgeGemmCsrDiagnostic(
            matched=False,
            candidate_seen=False,
            rejection_reason=None,
            rejection_detail="No forward per-edge static-weight einsum found.",
        )

    # 5. Collect and validate optional backward E-axis ancestors of edge_grad_step.
    bwd_set: set[int] = set()
    bwd_proj_by_step: dict[int, EdgeGemmProjection] = {}
    bwd_gather_step: int | None = None
    d_out_step: int | None = None
    d_out_uniform_const: float | None = None

    if edge_grad_step is not None:
        stack = [edge_grad_step]
        while stack:
            s = stack.pop()
            if s in bwd_set or s in fwd_set or s in allowed_e_inputs:
                continue
            if _is_static_step(sym_shapes[s]):
                continue
            if not _is_e_step(sym_shapes[s], edge_sym) or s in excluded_steps:
                return _reject(
                    "unsupported_edge_dependency",
                    f"Backward step {s} crosses out of {edge_sym}-axis via unsupported op.",
                )
            st = plan.steps[s]
            if (
                st.node.op == "runtime_indexed_select"
                and len(st.inputs) == 2
                and tuple(st.node.attrs.get("axes", ())) == (0,)
                and st.inputs[1] == dst_idx_step
                and _is_n_step(sym_shapes[st.inputs[0]], row_sym)
            ):
                cand_dout = st.inputs[0]
                dout_tail = _tail_shape(sym_shapes[cand_dout])
                dout_w = int(prod(dout_tail)) if dout_tail else 1
                if (
                    dout_w != out_width
                    or plan.steps[cand_dout].node.spec.dtype != "float32"
                ):
                    return _reject(
                        "unsupported_dtype",
                        f"Backward d_out width/dtype mismatch ({dout_w}, "
                        f"{plan.steps[cand_dout].node.spec.dtype}).",
                    )
                if cand_dout in u_consts:
                    cand_uconst: float | None = _uniform_val_to_float(
                        u_consts[cand_dout]
                    )
                    cand_dout_slot: int | None = None
                else:
                    if not (cand_dout < edge_grad_step):
                        return _reject(
                            "unsupported_schedule_order",
                            "Backward d_out does not precede edge_grad.",
                        )
                    cand_uconst = None
                    cand_dout_slot = cand_dout
                if bwd_gather_step is not None and (
                    bwd_gather_step != s
                    or d_out_step != cand_dout_slot
                    or d_out_uniform_const != cand_uconst
                ):
                    return _reject(
                        "multiple_bwd_gathers",
                        "Multiple distinct N->E gathers in backward subgraph.",
                    )
                bwd_gather_step = s
                d_out_step = cand_dout_slot
                d_out_uniform_const = cand_uconst
                bwd_set.add(s)
                continue

            if st.node.op == "einsum":
                proj, err = _match_static_edge_einsum(
                    plan,
                    sym_shapes,
                    s,
                    static_names=static_names,
                    mutable_static_steps=mutable_static_steps,
                    static_offsets=s_offs,
                    uniform_constants=u_consts,
                    edge_sym=edge_sym,
                )
                if proj is None:
                    return _reject(
                        err or "unsupported_einsum_layout",
                        f"Backward einsum step {s} rejected ({err}).",
                    )
                if proj.in_width > max_width or proj.out_width > max_width:
                    return _reject(
                        "width_exceeds_cap",
                        f"Backward einsum step {s} width ({proj.in_width}->{proj.out_width}) "
                        f"exceeds cap {max_width}.",
                    )
                bwd_proj_by_step[s] = proj
            else:
                if st.node.op not in _PURE_EDGE_OPS:
                    return _reject(
                        "unsupported_edge_op",
                        f"Backward op {st.node.op!r} (step {s}) is not supported.",
                    )
                if not _validate_demat_edge_step(
                    plan,
                    sym_shapes,
                    s,
                    max_width=max_width,
                    dst_type_e_step=dst_type_e_step,
                    src_type_e_step=src_type_e_step,
                    static_offsets=s_offs,
                    uniform_constants=u_consts,
                    edge_sym=edge_sym,
                ):
                    sh_s = sym_shapes[s]
                    w_s = int(prod(_tail_shape(sh_s))) if len(sh_s) > 1 else 1
                    if w_s > max_width:
                        return _reject(
                            "width_exceeds_cap",
                            f"Backward step {s} width {w_s} exceeds cap {max_width}.",
                        )
                    if st.node.spec.dtype != "float32":
                        return _reject(
                            "unsupported_dtype",
                            f"Backward step {s} has unsupported dtype {st.node.spec.dtype}.",
                        )
                    return _reject(
                        "unsupported_edge_op",
                        f"Backward step {s} ({st.node.op}) failed scalar/vector validation.",
                    )
            bwd_set.add(s)
            for ch in st.inputs:
                stack.append(ch)

    # 6. Verify no external consumer (including parameter VJP contractions!) reads
    #    any intermediate E-axis tensor outside the matched forward + backward chain.
    absorbed_all = fwd_set | bwd_set
    extra_virt_e: set[int] = set()
    for i, st in enumerate(plan.steps):
        if i in allowed_e_inputs or i in absorbed_all or i in excluded_steps:
            continue
        if (
            _is_e_step(sym_shapes[i], edge_sym)
            and st.virtual
            and all(
                (
                    ch in allowed_e_inputs
                    or ch in absorbed_all
                    or _is_static_step(sym_shapes[ch])
                )
                for ch in st.inputs
            )
        ):
            extra_virt_e.add(i)

    # Collect names of static weights used in matched projections so parameter-VJP
    # outputs (e.g. ``bar_w_A`` / ``grad_w_A``) are diagnosed explicitly.
    proj_weight_names: set[str] = set()
    for p in (*fwd_proj_by_step.values(), *bwd_proj_by_step.values()):
        w_nm = plan.steps[p.weight_step].node.attrs.get("name")
        if isinstance(w_nm, str):
            proj_weight_names.add(w_nm)
    for w_nm in proj_weight_names:
        if f"bar_{w_nm}" in outputs_map or f"grad_{w_nm}" in outputs_map:
            return _reject(
                "weight_requires_param_vjp",
                f"Static projection weight {w_nm!r} has a parameter-VJP output in program outputs.",
            )

    # Check external consumers FIRST so parameter-VJP / external-consumer reasons
    # are reported accurately before generic unabsorbed checks.
    for i, st in enumerate(plan.steps):
        if i in absorbed_all or i in extra_virt_e or i == fwd_scatter_step:
            continue
        if any(ch in absorbed_all or ch in extra_virt_e for ch in st.inputs):
            # Detect non-scalar parameter VJP reductions over E (e.g. dW = einsum("ec,eh->ch", x, dz)
            # or db = reduce_sum(dz, axis=0) where output shape is non-scalar static).
            if (
                _is_static_step(sym_shapes[i])
                and len(sym_shapes[i]) >= 1
                and st.node.op in ("einsum", "reduce")
            ):
                return _reject(
                    "weight_requires_param_vjp",
                    f"Step {i} ({st.node.op}) computes a parameter gradient over E "
                    f"from matched edge intermediates.",
                )
            return _reject(
                "external_edge_consumer",
                f"External consumer step {i} ({st.node.op}) reads an intermediate "
                f"edge tensor outside the fused CSR chain.",
            )

    # Also verify no other unabsorbed E-axis steps exist in the program.
    for i, st in enumerate(plan.steps):
        if (
            i in allowed_e_inputs
            or i in absorbed_all
            or i in extra_virt_e
            or i in excluded_steps
        ):
            continue
        if _is_e_step(sym_shapes[i], edge_sym):
            return _reject(
                "unabsorbed_edge_steps",
                f"Unabsorbed {edge_sym}-axis step {i} ({st.node.op}) remains outside matched chain.",
            )

    # Verify all static inputs referenced by fwd/bwd are immutable and float32/int64.
    for s in absorbed_all:
        for ch in plan.steps[s].inputs:
            if not _is_static_step(sym_shapes[ch]):
                continue
            ch_root, _ = _unwrap_static_view(plan, ch)
            if not _is_frozen_static_step(
                plan,
                ch_root,
                static_names=static_names,
                mutable_static_steps=mutable_static_steps,
            ):
                return _reject(
                    "mutable_weight",
                    f"Static tensor step {ch_root} used inside per-edge chain is mutable.",
                )
            if (
                ch_root not in u_consts
                and ch_root not in s_offs
                and plan.steps[ch_root].node.op != "constant"
            ):
                return _reject(
                    "unsupported_weight_storage",
                    f"Static tensor step {ch_root} has no static_arena offset or constant value.",
                )
            if (
                ch_root in s_offs
                and ch_root not in u_consts
                and plan.steps[ch_root].node.spec.dtype not in ("float32", "int64")
            ):
                return _reject(
                    "unsupported_dtype",
                    f"Static tensor step {ch_root} has unsupported dtype {plan.steps[ch_root].node.spec.dtype}.",
                )

    # 7. Plan shared-memory layout for all unique static projection weights.
    all_projs = tuple(fwd_proj_by_step[s] for s in sorted(fwd_proj_by_step)) + tuple(
        bwd_proj_by_step[s] for s in sorted(bwd_proj_by_step)
    )
    weight_slots, weight_smem_floats = _plan_weight_smem_slots(
        plan,
        sym_shapes,
        all_projs,
        static_offsets=s_offs,
        uniform_constants=u_consts,
    )
    weight_smem_bytes = weight_smem_floats * 4

    # 8. Schedule fwd & live-bwd topological orders and compute exact register/FLOP/linear-hoist costs.
    fwd_topo = _schedule_min_live_topo(
        plan, sym_shapes, fwd_set, external_roots=allowed_e_inputs
    )
    fwd_peak_live = _estimate_peak_live_floats(
        plan, sym_shapes, fwd_topo, sink_step=payload_step
    )

    bwd_live_topo: tuple[int, ...] = ()
    bwd_peak_live = 0
    if edge_grad_step is not None:
        live_bwd: set[int] = set()
        stk = [edge_grad_step]
        pool = fwd_set | bwd_set
        while stk:
            cur = stk.pop()
            if cur in live_bwd or cur == bwd_gather_step or cur not in pool:
                continue
            live_bwd.add(cur)
            stk.extend(plan.steps[cur].inputs)
        bwd_live_topo = _schedule_min_live_topo(
            plan,
            sym_shapes,
            live_bwd,
            external_roots=allowed_e_inputs
            | ({bwd_gather_step} if bwd_gather_step is not None else set()),
        )
        bwd_peak_live = _estimate_peak_live_floats(
            plan, sym_shapes, bwd_live_topo, sink_step=edge_grad_step
        )

    peak_live_floats = max(fwd_peak_live, bwd_peak_live)

    fwd_gemm_flops = sum(
        2 * p.in_width * p.out_width for p in fwd_proj_by_step.values()
    )
    bwd_gemm_flops = sum(
        2 * p.in_width * p.out_width for p in bwd_proj_by_step.values()
    )
    # Count non-projection forward elementwise ops that must be recomputed in backward.
    remat_fwd_steps = set(bwd_live_topo) & fwd_set
    recompute_gemm_flops = sum(
        2 * fwd_proj_by_step[s].in_width * fwd_proj_by_step[s].out_width
        for s in remat_fwd_steps
        if s in fwd_proj_by_step
    )
    recompute_elem_flops = sum(
        4 * (int(prod(_tail_shape(sym_shapes[s]))) if len(sym_shapes[s]) > 1 else 1)
        for s in remat_fwd_steps
        if s not in fwd_proj_by_step
        and not plan.steps[s].virtual
        and plan.steps[s].node.op
        not in (
            "reshape",
            "broadcast",
            "transpose",
            "slice",
            "concat",
            "gather",
            "stop_gradient",
        )
    )
    recompute_flops_per_edge = (
        recompute_gemm_flops + recompute_elem_flops if edge_grad_step is not None else 0
    )

    linear_final, linear_in_w = _detect_linear_final_projection(
        plan, sym_shapes, payload_step, fwd_proj_by_step, u_consts
    )

    avg_deg_hint: float | None = None
    if trace_extents and row_sym in trace_extents and edge_sym in trace_extents:
        n_tr = int(trace_extents[row_sym])
        e_tr = int(trace_extents[edge_sym])
        if n_tr > 0 and e_tr > 0:
            # Trace extents are typically small (e.g. 6 atoms, 24 edges -> deg=4);
            # treat trace degree as a lower bound on physical graph degree for
            # linear-reassociation & CSR imbalance modeling.
            avg_deg_hint = max(4.0, float(e_tr) / float(n_tr))

    # Exclude edge_grad_step itself from demat_saved_bytes because in direct
    # mode edge_grad is a public output (12 B/edge); only hidden intermediates
    # count as avoided HBM traffic.
    cost_allowed = set(allowed_e_inputs)
    if edge_grad_step is not None:
        cost_allowed.add(edge_grad_step)

    cost = evaluate_edge_demat_cost(
        plan,
        sym_shapes,
        fwd_steps=fwd_set,
        bwd_steps=bwd_set,
        allowed_inputs=cost_allowed,
        out_width=out_width,
        max_edge_ops=max_edge_ops,
        max_width=max_width,
        weight_smem_bytes=weight_smem_bytes,
        max_weight_smem_bytes=max_weight_smem_bytes,
        recompute_flops_per_edge=recompute_flops_per_edge,
        total_gemm_flops_per_edge=fwd_gemm_flops + bwd_gemm_flops,
        peak_live_floats=peak_live_floats,
        fwd_peak_live_floats=fwd_peak_live,
        bwd_peak_live_floats=bwd_peak_live,
        max_regs_per_thread=max_regs_per_thread,
        min_occupancy=min_occupancy,
        fwd_smem_acc_threshold=32,
        bwd_smem_dout_threshold=16,
        avg_degree_hint=avg_deg_hint,
        linear_final_projection=linear_final,
        linear_final_in_width=linear_in_w,
        edge_sym=edge_sym,
    )
    if not cost.profitable:
        return _reject(
            cost.rejection_reason or "cost_model_rejected",
            cost.rationale,
            cost=cost,
        )

    all_absorbed = frozenset((absorbed_all | extra_virt_e) - allowed_e_inputs)
    supports_x4 = (
        edge_vec_dim == 3
        and plan.steps[edge_vec_step].node.attrs.get("name") == "edge_vec"
    )
    match = EdgeGemmCsrMatch(
        edge_vec_step=edge_vec_step,
        edge_vec_dim=edge_vec_dim,
        dst_idx_step=dst_idx_step,
        dst_type_e_step=dst_type_e_step,
        src_type_e_step=src_type_e_step,
        payload_step=payload_step,
        fwd_scatter_step=fwd_scatter_step,
        out_width=out_width,
        d_out_step=d_out_step,
        d_out_uniform_const=d_out_uniform_const,
        bwd_gather_step=bwd_gather_step,
        edge_grad_step=edge_grad_step,
        fwd_edge_steps=fwd_topo,
        bwd_edge_steps=bwd_live_topo,
        fwd_projections=tuple(fwd_proj_by_step[s] for s in sorted(fwd_proj_by_step)),
        bwd_projections=tuple(bwd_proj_by_step[s] for s in sorted(bwd_proj_by_step)),
        weight_slots=weight_slots,
        weight_smem_floats=weight_smem_floats,
        all_absorbed_e_steps=all_absorbed,
        supports_csr_x4_bridge=supports_x4,
        cost=cost,
        row_sym=row_sym,
        edge_sym=edge_sym,
    )
    diag = EdgeGemmCsrDiagnostic(
        matched=True,
        candidate_seen=True,
        rejection_reason=None,
        rejection_detail=cost.rationale,
        cost=cost,
    )
    return match, diag


def _emit_edge_gemm_subgraph(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    steps_topo: tuple[int, ...],
    *,
    edge_vec_step: int,
    edge_vec_dim: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    projections_by_step: typing.Mapping[int, EdgeGemmProjection],
    weight_smem_offset: typing.Mapping[int, int],
    extra_array_inputs: typing.Mapping[int, tuple[str, int]],
    extra_expr_inputs: typing.Mapping[int, list[str]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    var_prefix: str,
) -> tuple[list[str], dict[int, list[str]], dict[int, str]]:
    """Emit compact register-array + scalar SSA C++ for a per-edge GEMM+epilogue DAG.

    ``einsum`` projections emit ``#pragma unroll`` FMA loops over block-shared
    ``smem_w`` weights, while float32 vector elementwise ops (``W >= 4``) emit
    compact ``#pragma unroll`` loops into local register arrays ``float v_s[W]``
    to keep generated CUDA C++ compact, fast to compile, and register-efficient.
    """
    stmts: list[str] = []
    # Sequential counter keeps generated C++ variable names invariant across trace extents.
    var_seq = [0]

    def _next_var(tag: str) -> str:
        idx = var_seq[0]
        var_seq[0] = idx + 1
        return f"{var_prefix}_{tag}{idx}"

    # Count in-subgraph uses of each step so single-use elementwise intermediates
    # can be fused inline inside their consumer's ``_k`` loop (avoiding extra
    # ``float[W]`` local arrays and register spills).
    _fuseable_ew_ops = frozenset(
        (
            "add",
            "multiply",
            "divide",
            "sqrt",
            "power",
            "tanh",
            "exp",
            "log",
            "sin",
            "cos",
            "abs",
            "clip",
            "maximum",
            "minimum",
        )
    )
    use_counts: dict[int, int] = {s: 0 for s in steps_topo}
    distinct_users: dict[int, set[int]] = {s: set() for s in steps_topo}
    single_user: dict[int, int] = {}
    for s in steps_topo:
        for ch in plan.steps[s].inputs:
            if ch in use_counts:
                use_counts[ch] += 1
                distinct_users[ch].add(s)
                single_user[ch] = s
    # Keep the final sink step materialized as a named variable/array.
    sink_step_local = steps_topo[-1] if steps_topo else -1
    if sink_step_local >= 0:
        use_counts[sink_step_local] += 1

    # Map step -> inline float32 C++ expression parameterized by ``{IDX}`` placeholder
    # (for single-use vector elementwise intermediates fused into their consumer loop).
    inline_idx_exprs: dict[int, str] = {}
    # Map step -> local C++ array identifier (for steps stored as ``float arr[W]``)
    arr_vars: dict[int, str] = {edge_vec_step: "ev"}
    exprs: dict[int, list[str]] = {
        edge_vec_step: [f"ev[{d}]" for d in range(edge_vec_dim)],
    }
    if dst_type_e_step is not None:
        exprs[dst_type_e_step] = ["ti"]
    if src_type_e_step is not None:
        exprs[src_type_e_step] = ["tj"]
    for k_s, (arr_name, width_k) in extra_array_inputs.items():
        arr_vars[k_s] = arr_name
        exprs[k_s] = [f"{arr_name}[{idx}]" for idx in range(width_k)]
    for k_s, v_exprs in extra_expr_inputs.items():
        exprs[k_s] = list(v_exprs)

    def _full_shape_1(s: int) -> tuple[int, ...]:
        sh = sym_shapes[s]
        if not _is_static_step(sh):
            return (1, *_tail_shape(sh))
        return tuple(int(d.factor) for d in sh)

    def _get_exprs(s: int) -> list[str]:
        if s in exprs:
            return exprs[s]
        sh = sym_shapes[s]
        assert _is_static_step(sh), f"unexpected unresolved dynamic step {s}"
        size = int(prod(d.factor for d in sh))
        s_root, s_trans = _unwrap_static_view(plan, s)
        st = plan.steps[s_root]
        dt = st.node.spec.dtype
        if s_root in uniform_constants:
            fv = _uniform_val_to_float(uniform_constants[s_root])
            if dt == "int64":
                lit = f"{int(fv)}LL"
            elif dt == "bool":
                lit = "true" if fv != 0.0 else "false"
            else:
                lit = _f32_lit(fv)
            exprs[s] = [lit] * size
            return exprs[s]
        if st.node.op == "constant":
            vals = st.node.attrs.get("values", ())
            raw_l: list[str] = []
            for v in vals:
                if dt == "bool":
                    raw_l.append("true" if bool(v) else "false")
                elif dt == "int64":
                    iv = int(Fraction(*v)) if isinstance(v, tuple) else int(v)
                    raw_l.append(f"{iv}LL")
                else:
                    fv = float(Fraction(*v)) if isinstance(v, tuple) else float(v)
                    raw_l.append(_f32_lit(fv))
            if s_trans and len(sh) == 2:
                r_d, c_d = int(sh[0].factor), int(sh[1].factor)
                raw_l = [raw_l[c * r_d + r] for r in range(r_d) for c in range(c_d)]
            exprs[s] = raw_l
            return raw_l
        off = static_offsets[s_root]
        ctype = "int64_t" if dt == "int64" else "float"
        if s_trans and len(sh) == 2:
            r_d, c_d = int(sh[0].factor), int(sh[1].factor)
            out_s = [
                f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {c * r_d + r})"
                for r in range(r_d)
                for c in range(c_d)
            ]
        else:
            out_s = [
                f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {k})"
                for k in range(size)
            ]
        exprs[s] = out_s
        return out_s

    def _indexed_f32_expr(s: int, out_w: int, idx_var: str) -> str | None:
        """Return a loop-indexable C++ float expression ``expr(idx_var)`` if available."""
        if s in inline_idx_exprs:
            return inline_idx_exprs[s].replace("{IDX}", idx_var)
        if s in arr_vars:
            return f"{arr_vars[s]}[{idx_var}]"
        if s in uniform_constants:
            return _f32_lit(_uniform_val_to_float(uniform_constants[s]))
        st = plan.steps[s]
        if st.node.op == "broadcast" and len(st.inputs) == 1:
            ch = st.inputs[0]
            ch_sh = sym_shapes[ch]
            if _is_static_step(ch_sh):
                ch_sz = int(prod(int(d.factor) for d in ch_sh))
                if ch_sz == 1:
                    return _get_exprs(ch)[0]
                ch_root, ch_trans = _unwrap_static_view(plan, ch)
                b_axes = tuple(int(ax) for ax in st.node.attrs["axes"])
                non_unit_src_axes = tuple(
                    ax
                    for ax, dim in zip(b_axes, ch_sh, strict=True)
                    if int(dim.factor) > 1
                )
                non_unit_dst_axes = tuple(
                    ax
                    for ax in range(1, len(sym_shapes[s]))
                    if int(sym_shapes[s][ax].factor) > 1
                )
                # Direct contiguous static load is valid only for float32 static tensors
                # with non-transposed root and strictly monotonic non-unit axis alignment.
                if (
                    not ch_trans
                    and ch_sz == out_w
                    and plan.steps[ch_root].node.spec.dtype == "float32"
                    and non_unit_src_axes == non_unit_dst_axes
                ):
                    if ch_root in uniform_constants:
                        return _f32_lit(
                            _uniform_val_to_float(uniform_constants[ch_root])
                        )
                    if ch_root in static_offsets:
                        off = static_offsets[ch_root]
                        return f"__ldg(reinterpret_cast<const float*>(static_arena + {off}ULL) + {idx_var})"
            elif not _is_static_step(ch_sh):
                ch_w = int(prod(_tail_shape(ch_sh))) if len(ch_sh) > 1 else 1
                if ch_w == 1:
                    return _get_exprs(ch)[0]
        if st.node.op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            return _indexed_f32_expr(st.inputs[0], out_w, idx_var)
        # Check if all expressions in exprs[s] are identical (uniform scalar).
        if s in exprs and exprs[s] and all(e == exprs[s][0] for e in exprs[s]):
            return exprs[s][0]
        return None

    def _ensure_array(s: int, width: int) -> str:
        """Ensure step ``s`` is available as a local register array ``float name[width]``."""
        if s in arr_vars:
            return arr_vars[s]
        e_list = _get_exprs(s)
        aname = _next_var("a")
        init_vals = ", ".join(e_list)
        stmts.append(f"float {aname}[{width}] = {{{init_vals}}};")
        arr_vars[s] = aname
        exprs[s] = [f"{aname}[{k}]" for k in range(width)]
        return aname

    def _eval_vec_elem_op(
        u_step: int,
        out_w_u: int,
        idx_var: str,
        override: tuple[int, str] | None = None,
    ) -> str | None:
        """Build a scalar C++ expression for a float32 elementwise step at ``idx_var``."""
        u_st = plan.steps[u_step]
        u_op = u_st.node.op
        u_a = u_st.node.attrs

        def _arg(ch_i: int) -> str | None:
            if override is not None and ch_i == override[0]:
                return override[1]
            return _indexed_f32_expr(ch_i, out_w_u, idx_var)

        if u_op in ("tanh", "exp", "log", "sin", "cos", "abs", "sqrt"):
            fn_map = {
                "tanh": "tanhf",
                "exp": "expf",
                "log": "logf",
                "sin": "sinf",
                "cos": "cosf",
                "abs": "fabsf",
                "sqrt": "sqrtf",
            }
            ix0 = _arg(u_st.inputs[0])
            return f"{fn_map[u_op]}({ix0})" if ix0 is not None else None
        if u_op == "add":
            ix_list = [_arg(c) for c in u_st.inputs]
            if not all(ix is not None for ix in ix_list):
                return None
            terms_u: list[str] = []
            for ix, cf in zip(ix_list, u_a["coefficients"], strict=True):
                assert ix is not None
                if cf == (0, 1) or ix == "0.0f":
                    continue
                if cf == (1, 1):
                    terms_u.append(f"({ix})")
                elif cf == (-1, 1):
                    terms_u.append(f"(-({ix}))")
                else:
                    terms_u.append(f"({_f32_lit(float(Fraction(*cf)))} * ({ix}))")
            return " + ".join(terms_u) if terms_u else "0.0f"
        if u_op in ("multiply", "divide", "maximum", "minimum"):
            ix0 = _arg(u_st.inputs[0])
            ix1 = _arg(u_st.inputs[1])
            if ix0 is None or ix1 is None:
                return None
            if u_op == "multiply":
                return f"({ix0}) * ({ix1})"
            if u_op == "divide":
                return f"gqc_safe_div({ix0}, {ix1})"
            if u_op == "maximum":
                return f"fmaxf({ix0}, {ix1})"
            return f"fminf({ix0}, {ix1})"
        if u_op == "power":
            ix0 = _arg(u_st.inputs[0])
            if ix0 is None:
                return None
            exp_val = float(Fraction(*u_a["exponent"]))
            if exp_val == 2.0:
                return f"({ix0}) * ({ix0})"
            if exp_val == 0.5:
                return f"sqrtf({ix0})"
            if exp_val == -1.0:
                return f"gqc_safe_div(1.0f, {ix0})"
            return f"powf({ix0}, {_f32_lit(exp_val)})"
        if u_op == "clip":
            ix0 = _arg(u_st.inputs[0])
            if ix0 is None:
                return None
            lo = _f32_lit(float(Fraction(*u_a["lower"])))
            hi = _f32_lit(float(Fraction(*u_a["upper"])))
            return f"fminf(fmaxf({ix0}, {lo}), {hi})"
        return None

    for s in steps_topo:
        if s in exprs:
            continue
        st = plan.steps[s]
        node = st.node
        op = node.op
        a = node.attrs
        out_sh = _full_shape_1(s)
        out_w = int(prod(out_sh))
        dt = node.spec.dtype
        ctype = "int64_t" if dt == "int64" else ("bool" if dt == "bool" else "float")

        # 1. Static-weight per-edge einsum -> tiled FMA loop over block-shared smem_w,
        #    with automatic fusion of single-consumer pointwise epilogues (e.g. bias,
        #    tanh, derivative, multiply by dOut) directly inside the ``_m`` loop!
        if op == "einsum":
            proj = projections_by_step[s]
            in_arr = _ensure_array(proj.input_step, proj.in_width)
            w_off = weight_smem_offset[proj.weight_step]
            out_arr = _next_var("v")
            k_dim = proj.in_width
            m_dim = proj.out_width
            if proj.weight_transposed:
                w_idx_expr = f"{w_off} + _m * {k_dim} + _k"
            else:
                w_idx_expr = f"{w_off} + _k * {m_dim} + _m"
            cur_val_expr = (
                f"({_f32_lit(proj.coeff)} * _acc)" if proj.coeff != 1.0 else "_acc"
            )
            epi_lines: list[str] = []
            cur_s = s
            epi_idx = 0
            while (
                m_dim >= 4
                and cur_s != sink_step_local
                and len(distinct_users.get(cur_s, set())) == 1
            ):
                u_s = next(iter(distinct_users[cur_s]))
                if u_s in exprs or u_s not in distinct_users:
                    break
                u_st = plan.steps[u_s]
                if (
                    u_st.node.op not in _fuseable_ew_ops
                    or u_st.node.spec.dtype != "float32"
                    or int(prod(_full_shape_1(u_s))) != m_dim
                ):
                    break
                # Verify all other inputs of u_s are already resolved before fusing.
                other_ok = True
                for ch_u in u_st.inputs:
                    if ch_u == cur_s:
                        continue
                    if (
                        ch_u in distinct_users
                        and ch_u not in exprs
                        and ch_u not in inline_idx_exprs
                    ):
                        other_ok = False
                        break
                if not other_ok:
                    break
                t_var = f"_e{epi_idx}"
                next_expr = _eval_vec_elem_op(u_s, m_dim, "_m", override=(cur_s, t_var))
                if next_expr is None:
                    break
                epi_lines.append(f"    const float {t_var} = {cur_val_expr};")
                # Mark cur_s as consumed inside this fused loop.
                exprs[cur_s] = [f"{out_arr}[{k}]" for k in range(m_dim)]
                cur_val_expr = next_expr
                cur_s = u_s
                epi_idx += 1

            epi_block = ("\n".join(epi_lines) + "\n") if epi_lines else ""
            stmts.append(
                f"float {out_arr}[{m_dim}];\n"
                f"  #pragma unroll\n"
                f"  for (int _m = 0; _m < {m_dim}; ++_m) {{\n"
                f"    float _acc = 0.0f;\n"
                f"    #pragma unroll\n"
                f"    for (int _k = 0; _k < {k_dim}; ++_k) {{\n"
                f"      _acc = fmaf({in_arr}[_k], smem_w[{w_idx_expr}], _acc);\n"
                f"    }}\n"
                f"{epi_block}"
                f"    {out_arr}[_m] = {cur_val_expr};\n"
                f"  }}"
            )
            arr_vars[cur_s] = out_arr
            exprs[cur_s] = [f"{out_arr}[{k}]" for k in range(m_dim)]
            continue

        # 2. Pure view ops (zero emitted code).
        if op in ("reshape", "stop_gradient"):
            ch = st.inputs[0]
            if ch in arr_vars:
                arr_vars[s] = arr_vars[ch]
            exprs[s] = list(_get_exprs(ch))
            continue

        if op == "broadcast":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            b_axes = tuple(int(ax) for ax in a["axes"])
            res: list[str] = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = [oc[ax] for ax in b_axes]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "transpose":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            perm = tuple(int(ax) for ax in a["axes"])
            inv = [0] * len(perm)
            for out_ax, src_ax in enumerate(perm):
                inv[src_ax] = out_ax
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = [oc[inv[src_ax]] for src_ax in range(len(ch_sh))]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "slice":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ranges = a["ranges"]
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "concat":
            ax_c = int(a["axis"])
            ch_list = st.inputs
            ch_exprs = [_get_exprs(c) for c in ch_list]
            ch_shapes = [_full_shape_1(c) for c in ch_list]
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                pos = oc[ax_c]
                cursor = 0
                chosen = "0.0f"
                for ce, csh in zip(ch_exprs, ch_shapes, strict=True):
                    ext = csh[ax_c]
                    if pos < cursor + ext:
                        cc = list(oc)
                        cc[ax_c] = pos - cursor
                        chosen = ce[_ravel(cc, csh)]
                        break
                    cursor += ext
                res.append(chosen)
            exprs[s] = res
            continue

        if op in ("gather", "indexed_gather"):
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ax_g = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            res = []
            for k in range(out_w):
                oc = _unravel(k, out_sh)
                cc = list(oc)
                cc[ax_g] = positions[oc[ax_g]] if positions else 0
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        # 3. Compact register-array loop emission for float32 vector elementwise ops (W >= 4),
        #    with inline fusion of single-use elementwise intermediates to prevent spills.
        if dt == "float32" and out_w >= 4:
            can_inline = (
                use_counts.get(s, 0) == 1
                and s in single_user
                and plan.steps[single_user[s]].node.op in _fuseable_ew_ops
                and plan.steps[single_user[s]].node.spec.dtype == "float32"
                and int(prod(_full_shape_1(single_user[s]))) == out_w
            )

            def _emit_or_inline_vec(body_expr: str) -> None:
                if can_inline:
                    inline_idx_exprs[s] = f"({body_expr.replace('_k', '{IDX}')})"
                    exprs[s] = [
                        f"({body_expr.replace('_k', str(k))})" for k in range(out_w)
                    ]
                    return
                out_arr = _next_var("v")
                stmts.append(
                    f"float {out_arr}[{out_w}];\n"
                    f"  #pragma unroll {out_w}\n"
                    f"  for (int _k = 0; _k < {out_w}; ++_k) {{ {out_arr}[_k] = {body_expr}; }}"
                )
                arr_vars[s] = out_arr
                exprs[s] = [f"{out_arr}[{k}]" for k in range(out_w)]

            if op in ("tanh", "exp", "log", "sin", "cos", "abs", "sqrt"):
                fn_map = {
                    "tanh": "tanhf",
                    "exp": "expf",
                    "log": "logf",
                    "sin": "sinf",
                    "cos": "cosf",
                    "abs": "fabsf",
                    "sqrt": "sqrtf",
                }
                ix0 = _indexed_f32_expr(st.inputs[0], out_w, "_k")
                if ix0 is not None:
                    _emit_or_inline_vec(f"{fn_map[op]}({ix0})")
                    continue

            if op == "add":
                ix_list = [_indexed_f32_expr(c, out_w, "_k") for c in st.inputs]
                if all(ix is not None for ix in ix_list):
                    terms: list[str] = []
                    for ix, cf in zip(ix_list, a["coefficients"], strict=True):
                        assert ix is not None
                        if cf == (0, 1) or ix == "0.0f":
                            continue
                        if cf == (1, 1):
                            terms.append(f"({ix})")
                        elif cf == (-1, 1):
                            terms.append(f"(-({ix}))")
                        else:
                            terms.append(f"({_f32_lit(float(Fraction(*cf)))} * ({ix}))")
                    rhs = " + ".join(terms) if terms else "0.0f"
                    _emit_or_inline_vec(rhs)
                    continue

            if op in ("multiply", "divide", "maximum", "minimum"):
                ix0 = _indexed_f32_expr(st.inputs[0], out_w, "_k")
                ix1 = _indexed_f32_expr(st.inputs[1], out_w, "_k")
                if ix0 is not None and ix1 is not None:
                    if op == "multiply":
                        body = f"({ix0}) * ({ix1})"
                    elif op == "divide":
                        body = f"gqc_safe_div({ix0}, {ix1})"
                    elif op == "maximum":
                        body = f"fmaxf({ix0}, {ix1})"
                    else:
                        body = f"fminf({ix0}, {ix1})"
                    _emit_or_inline_vec(body)
                    continue

            if op == "power":
                ix0 = _indexed_f32_expr(st.inputs[0], out_w, "_k")
                if ix0 is not None:
                    exp_val = float(Fraction(*a["exponent"]))
                    if exp_val == 2.0:
                        body = f"({ix0}) * ({ix0})"
                    elif exp_val == 0.5:
                        body = f"sqrtf({ix0})"
                    elif exp_val == -1.0:
                        body = f"gqc_safe_div(1.0f, {ix0})"
                    else:
                        body = f"powf({ix0}, {_f32_lit(exp_val)})"
                    _emit_or_inline_vec(body)
                    continue

            if op == "clip":
                ix0 = _indexed_f32_expr(st.inputs[0], out_w, "_k")
                if ix0 is not None:
                    lo = _f32_lit(float(Fraction(*a["lower"])))
                    hi = _f32_lit(float(Fraction(*a["upper"])))
                    _emit_or_inline_vec(f"fminf(fmaxf({ix0}, {lo}), {hi})")
                    continue

        # 4. General scalar/per-element SSA fallback (covers all remaining _PURE_EDGE_OPS).
        if op == "scatter_add":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ax_s = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            buckets: list[list[str]] = [[] for _ in range(out_w)]
            for ck in range(int(prod(ch_sh))):
                cc = _unravel(ck, ch_sh)
                oc = list(cc)
                oc[ax_s] = positions[cc[ax_s]]
                if ch_e[ck] != "0.0f":
                    buckets[_ravel(oc, out_sh)].append(ch_e[ck])
            res = []
            for terms in buckets:
                if not terms:
                    res.append("0.0f")
                elif len(terms) == 1:
                    res.append(terms[0])
                else:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "runtime_indexed_select":
            tab_s, idx_s = st.inputs
            idx_e = _get_exprs(idx_s)[0]
            if tab_s in uniform_constants:
                fv = _uniform_val_to_float(uniform_constants[tab_s])
                if dt == "int64":
                    lit = f"{int(fv)}LL"
                elif dt == "bool":
                    lit = "true" if fv != 0.0 else "false"
                else:
                    lit = _f32_lit(fv)
                exprs[s] = [lit] * out_w
                continue
            off = static_offsets[tab_s]
            res = []
            for k in range(out_w):
                vn = _next_var("s")
                stmts.append(
                    f"const {ctype} {vn} = __ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + ({idx_e}) * {out_w}LL + {k}LL);"
                )
                res.append(vn)
            exprs[s] = res
            continue

        if op == "reduce":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            red_axes = {int(ax) for ax in a["axes"]}
            buckets = [[] for _ in range(out_w)]
            for ck in range(int(prod(ch_sh))):
                cc = _unravel(ck, ch_sh)
                oc = [cc[ax] for ax in range(len(ch_sh)) if ax not in red_axes]
                if ch_e[ck] != "0.0f":
                    buckets[_ravel(oc, out_sh)].append(ch_e[ck])
            res = []
            for terms in buckets:
                if not terms:
                    res.append("0.0f")
                elif len(terms) == 1:
                    res.append(terms[0])
                else:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "add":
            ch_exprs = [_get_exprs(c) for c in st.inputs]
            coeffs = a["coefficients"]
            res = []
            for k in range(out_w):
                terms_k: list[str] = []
                for ce, cf in zip(ch_exprs, coeffs, strict=True):
                    if cf == (0, 1) or ce[k] == "0.0f":
                        continue
                    if cf == (1, 1):
                        terms_k.append(f"({ce[k]})")
                    elif cf == (-1, 1):
                        terms_k.append(f"(-({ce[k]}))")
                    else:
                        terms_k.append(
                            f"({_f32_lit(float(Fraction(*cf)))} * ({ce[k]}))"
                        )
                if not terms_k:
                    res.append("0.0f")
                elif (
                    len(terms_k) == 1
                    and terms_k[0].startswith("(")
                    and not terms_k[0].startswith("(-")
                ):
                    res.append(terms_k[0][1:-1])
                else:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = {' + '.join(terms_k)};")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "multiply":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            res = []
            for k in range(out_w):
                if e0[k] == "0.0f" or e1[k] == "0.0f":
                    res.append("0.0f")
                elif e0[k] == "1.0f":
                    res.append(e1[k])
                elif e1[k] == "1.0f":
                    res.append(e0[k])
                else:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = ({e0[k]}) * ({e1[k]});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "divide":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            res = []
            for k in range(out_w):
                if e0[k] == "0.0f":
                    res.append("0.0f")
                else:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = gqc_safe_div({e0[k]}, {e1[k]});")
                    res.append(vn)
            exprs[s] = res
            continue

        if op == "sqrt":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "power":
            e0 = _get_exprs(st.inputs[0])
            exp_val = float(Fraction(*a["exponent"]))
            res = []
            for k in range(out_w):
                if exp_val == 0.0:
                    res.append("1.0f")
                elif exp_val == 1.0:
                    res.append(e0[k])
                elif exp_val == 2.0:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = ({e0[k]}) * ({e0[k]});")
                    res.append(vn)
                elif exp_val == -1.0:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = gqc_safe_div(1.0f, {e0[k]});")
                    res.append(vn)
                elif exp_val == 0.5:
                    vn = _next_var("s")
                    stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                    res.append(vn)
                else:
                    vn = _next_var("s")
                    stmts.append(
                        f"const float {vn} = powf({e0[k]}, {_f32_lit(exp_val)});"
                    )
                    res.append(vn)
            exprs[s] = res
            continue

        if op in ("tanh", "exp", "log", "sin", "cos", "abs"):
            fn_map = {
                "tanh": "tanhf",
                "exp": "expf",
                "log": "logf",
                "sin": "sinf",
                "cos": "cosf",
                "abs": "fabsf",
            }
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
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
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = fminf(fmaxf({e0[k]}, {lo}), {hi});")
                res.append(vn)
            exprs[s] = res
            continue

        if op in ("maximum", "minimum"):
            fn = "fmaxf" if op == "maximum" else "fminf"
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn}({e0[k]}, {e1[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "where":
            ec, e1, e2 = (
                _get_exprs(st.inputs[0]),
                _get_exprs(st.inputs[1]),
                _get_exprs(st.inputs[2]),
            )
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = ({ec[k]}) ? ({e1[k]}) : ({e2[k]});")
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
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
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
            sym_op = cmp_map[str(a["kind"]) if op == "compare" else op]
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (({e0[k]}) {sym_op} ({e1[k]}));")
                res.append(vn)
            exprs[s] = res
            continue

        if op in ("logical_and", "logical_or"):
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            lop = "&&" if op == "logical_and" else "||"
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (({e0[k]}) {lop} ({e1[k]}));")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "logical_not":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (!({e0[k]}));")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "cast":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = static_cast<{ctype}>({e0[k]});")
                res.append(vn)
            exprs[s] = res
            continue

        if op == "scaled_bilinear":
            ce = [_get_exprs(c) for c in st.inputs]
            res = []
            for k in range(out_w):
                vn = f"{var_prefix}_{s}_{k}"
                args_k = ", ".join(c_l[k] for c_l in ce)
                stmts.append(f"const float {vn} = gqc_scaled_bilinear({args_k});")
                res.append(vn)
            exprs[s] = res
            continue

        raise ValueError(f"unsupported edge-GEMM-CSR op: {op}")

    return stmts, exprs, arr_vars


def _emit_weight_smem_loader(
    m: EdgeGemmCsrMatch,
    *,
    prefix: str,
) -> tuple[str, str]:
    """Emit constant-table helpers (if any) and cooperative block SMEM weight load."""
    const_decls: list[str] = []
    load_lines: list[str] = []
    for idx_w, ws in enumerate(m.weight_slots):
        if ws.uniform_const is not None:
            lit = _f32_lit(ws.uniform_const)
            load_lines.append(
                f"  for (int _wi = threadIdx.x; _wi < {ws.n_elems}; _wi += blockDim.x) {{\n"
                f"    smem_w[{ws.smem_offset} + _wi] = {lit};\n"
                f"  }}"
            )
        elif ws.static_arena_offset is not None:
            load_lines.append(
                f"  {{\n"
                f"    const float* __restrict__ _wg = reinterpret_cast<const float*>(static_arena + {ws.static_arena_offset}ULL);\n"
                f"    for (int _wi = threadIdx.x; _wi < {ws.n_elems}; _wi += blockDim.x) {{\n"
                f"      smem_w[{ws.smem_offset} + _wi] = __ldg(_wg + _wi);\n"
                f"    }}\n"
                f"  }}"
            )
        elif ws.const_values is not None:
            cname = f"{prefix}edge_gemm_const_w{idx_w}"
            vals_c = ", ".join(_f32_lit(v) for v in ws.const_values)
            const_decls.append(
                f"__device__ __constant__ float {cname}[{ws.n_elems}] = {{{vals_c}}};"
            )
            load_lines.append(
                f"  for (int _wi = threadIdx.x; _wi < {ws.n_elems}; _wi += blockDim.x) {{\n"
                f"    smem_w[{ws.smem_offset} + _wi] = {cname}[_wi];\n"
                f"  }}"
            )
    return "\n".join(const_decls), "\n".join(load_lines)


def emit_edge_gemm_csr_kernels(
    m: EdgeGemmCsrMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    sym_n_id: int,
    sym_e_id: int,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    edge_vec_dyn_slot: int,
    dst_idx_dyn_slot: int,
    dst_type_e_dyn_slot: int | None,
    src_type_e_dyn_slot: int | None,
    fwd_out_dyn_slot: int,
    bwd_in_dyn_slot: int | None,
    edge_grad_dyn_slot: int | None,
) -> tuple[str, str, str | None]:
    """Emit portable SIMT+SMEM fused forward/backward edge-GEMM-CSR CUDA kernels.

    Supports both MLIP CSR bridge mode (``ctx->csr.d_x4 != nullptr``) and direct
    dynamic execution mode (``ctx->csr.d_x4 == nullptr``, using ``auto_csr`` for
    sorted ``dst_idx`` and an atomic shared-weight fallback for unsorted edges).
    """
    w = m.out_width
    d_in = m.edge_vec_dim
    sub_w = 8
    block_threads = 128
    sw_per_blk = block_threads // sub_w  # 16 sub-warps per block
    # Keep forward row accumulators in registers up to W <= 32 so warp-shuffle
    # reduction happens ONCE after the CSR edge loop instead of per edge!
    use_smem_acc = w > 32
    smem_w_floats = max(1, m.weight_smem_floats)

    proj_by_step: dict[int, EdgeGemmProjection] = {
        p.step: p for p in (*m.fwd_projections, *m.bwd_projections)
    }
    w_smem_off = {ws.weight_step: ws.smem_offset for ws in m.weight_slots}

    fwd_stmts, fwd_exprs, fwd_arrs = _emit_edge_gemm_subgraph(
        plan,
        sym_shapes,
        m.fwd_edge_steps,
        edge_vec_step=m.edge_vec_step,
        edge_vec_dim=d_in,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        projections_by_step=proj_by_step,
        weight_smem_offset=w_smem_off,
        extra_array_inputs={},
        extra_expr_inputs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="egf",
    )
    if m.payload_step in fwd_arrs:
        pay_arr = fwd_arrs[m.payload_step]
        fwd_assign = (
            f"  #pragma unroll\n"
            f"  for (int _k = 0; _k < {w}; ++_k) out_w[_k] = {pay_arr}[_k];"
        )
    else:
        pay_exprs = fwd_exprs[m.payload_step]
        fwd_assign = "\n".join(f"  out_w[{k}] = {pay_exprs[k]};" for k in range(w))
    fwd_body = "\n".join(f"  {s}" for s in fwd_stmts)

    const_decls, weight_load_code = _emit_weight_smem_loader(m, prefix=prefix)

    # Emit forward CSR kernel (dual-mode: kFromX4=true for MLIP CSR bridge,
    # kFromX4=false for direct dynamic mode with auto_csr sorted dst_idx).
    if use_smem_acc:
        smem_stride = w + 1
        smem_acc_decl = f"  __shared__ float smem_acc[kSwPerBlk][{smem_stride}];"
        smem_acc_init = (
            "  float* sa = smem_acc[sw_id];\n"
            "  #pragma unroll\n"
            "  for (int k = l_sub; k < kW; k += kSubW) sa[k] = 0.0f;"
        )
        fwd_loop_and_store = f"""  for (int32_t e_base = beg + s * kSubW; e_base < end; e_base += kSplit * kSubW) {{
    const int32_t e = e_base + l_sub;
    float out_w[kW];
    #pragma unroll
    for (int k = 0; k < kW; ++k) out_w[k] = 0.0f;
    if (e < end) {{
      if constexpr (kFromX4) {{
        const int32_t j = __ldg(d_col_idx + e);
        const float4 xj4 = __ldg(d_x4 + j);
        const float dx = xj4.x - xi4.x;
        const float dy = xj4.y - xi4.y;
        const float dz = xj4.z - xi4.z;
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (r2 > 1e-12f && r2 < rcut_sq) {{
          const float ev_local[{d_in}] = {{dx, dy, dz}};
          const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
          {prefix}edge_gemm_fwd_step(ev_local, ti, tj, static_arena, smem_w, out_w);
        }}
      }} else {{
        float ev_local[{d_in}];
        const float* ev_p = d_edge_vec + static_cast<int64_t>(e) * {d_in}LL;
        #pragma unroll
        for (int _d = 0; _d < {d_in}; ++_d) ev_local[_d] = __ldg(ev_p + _d);
        const int64_t ti_e = (d_dst_type_e != nullptr) ? __ldg(d_dst_type_e + e) : 0LL;
        const int64_t tj_e = (d_src_type_e != nullptr) ? __ldg(d_src_type_e + e) : 0LL;
        {prefix}edge_gemm_fwd_step(ev_local, ti_e, tj_e, static_arena, smem_w, out_w);
      }}
    }}
    // Zero-atomic warp-shuffle reduction across the sub-warp into private SMEM row.
    #pragma unroll
    for (int k = 0; k < kW; ++k) {{
      float v = out_w[k];
      #pragma unroll
      for (int off = kSubW / 2; off >= 1; off >>= 1) {{
        v += __shfl_down_sync(sub_mask, v, off, kSubW);
      }}
      if (l_sub == 0) sa[k] += v;
    }}
  }}
  __syncwarp(sub_mask);

  float* out_i = d_Out + static_cast<int64_t>(i) * kW;
  #pragma unroll
  for (int k = l_sub; k < kW; k += kSubW) {{
    if constexpr (kSplit == 1) {{
      out_i[k] = sa[k];
    }} else {{
      atomicAdd(out_i + k, sa[k]);
    }}
  }}"""
    else:
        smem_acc_decl = ""
        smem_acc_init = ""
        fwd_loop_and_store = f"""  float acc[kW];
  #pragma unroll
  for (int k = 0; k < kW; ++k) acc[k] = 0.0f;

  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    if constexpr (kFromX4) {{
      const int32_t j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      const float dx = xj4.x - xi4.x;
      const float dy = xj4.y - xi4.y;
      const float dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 1e-12f && r2 < rcut_sq) {{
        const float ev_local[{d_in}] = {{dx, dy, dz}};
        const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
        float out_w[kW];
        {prefix}edge_gemm_fwd_step(ev_local, ti, tj, static_arena, smem_w, out_w);
        #pragma unroll
        for (int k = 0; k < kW; ++k) acc[k] += out_w[k];
      }}
    }} else {{
      float ev_local[{d_in}];
      const float* ev_p = d_edge_vec + static_cast<int64_t>(e) * {d_in}LL;
      #pragma unroll
      for (int _d = 0; _d < {d_in}; ++_d) ev_local[_d] = __ldg(ev_p + _d);
      const int64_t ti_e = (d_dst_type_e != nullptr) ? __ldg(d_dst_type_e + e) : 0LL;
      const int64_t tj_e = (d_src_type_e != nullptr) ? __ldg(d_src_type_e + e) : 0LL;
      float out_w[kW];
      {prefix}edge_gemm_fwd_step(ev_local, ti_e, tj_e, static_arena, smem_w, out_w);
      #pragma unroll
      for (int k = 0; k < kW; ++k) acc[k] += out_w[k];
    }}
  }}

  #pragma unroll
  for (int k = 0; k < kW; ++k) {{
    #pragma unroll
    for (int off = kSubW / 2; off >= 1; off >>= 1) {{
      acc[k] += __shfl_down_sync(sub_mask, acc[k], off, kSubW);
    }}
  }}
  if (l_sub == 0) {{
    float* out_i = d_Out + static_cast<int64_t>(i) * kW;
    #pragma unroll
    for (int k = 0; k < kW; ++k) {{
      if constexpr (kSplit == 1) {{
        out_i[k] = acc[k];
      }} else {{
        atomicAdd(out_i + k, acc[k]);
      }}
    }}
  }}"""

    # Always declare xi4/ti so both branches of ``if constexpr (kFromX4)`` are
    # syntactically valid for arbitrary edge_vec_dim (dead when kFromX4=false).
    x4_head_code = """  float4 xi4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  int64_t ti = 0LL;
  if constexpr (kFromX4) {
    xi4 = __ldg(d_x4 + i);
    ti = static_cast<int64_t>(__float_as_int(xi4.w));
  }"""

    if not m.supports_csr_x4_bridge:
        # Remove the kFromX4 branch reference to {dx, dy, dz} when d_in != 3.
        fwd_loop_and_store = fwd_loop_and_store.replace(
            f"const float ev_local[{d_in}] = {{dx, dy, dz}};",
            f"float ev_local[{d_in}] = {{0.0f}}; (void)dx; (void)dy; (void)dz;",
        )

    fwd_csr_kernel = f"""template <int kSplit, bool kFromX4>
__global__ void __launch_bounds__({block_threads}) {prefix}edge_gemm_csr_fwd(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_valid,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const float* __restrict__ d_edge_vec,
    const int64_t* __restrict__ d_dst_type_e,
    const int64_t* __restrict__ d_src_type_e,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    float* __restrict__ d_Out) {{
  constexpr int kW = {w};
  constexpr int kSubW = {sub_w};
  constexpr int kSwPerBlk = {sw_per_blk};

  __shared__ float smem_w[{smem_w_floats}];
{smem_acc_decl}

  // Cooperative static-weight load into shared memory BEFORE any early return
  // so every thread in the block participates in __syncthreads().
{weight_load_code}
  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = 0xFFu << ((lane / kSubW) * kSubW);
{smem_acc_init}
  __syncthreads();

  if constexpr (!kFromX4) {{
    if (d_valid != nullptr && *d_valid == 0) return;
  }}

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
{x4_head_code}

{fwd_loop_and_store}
}}"""

    fwd_unsorted_kernel = f"""__global__ void __launch_bounds__({block_threads}) {prefix}edge_gemm_csr_fwd_unsorted(
    int64_t n_edges,
    int32_t n_nodes,
    const int32_t* __restrict__ d_valid,
    const float* __restrict__ d_edge_vec,
    const int64_t* __restrict__ d_dst_idx,
    const int64_t* __restrict__ d_dst_type_e,
    const int64_t* __restrict__ d_src_type_e,
    const uint8_t* __restrict__ static_arena,
    float* __restrict__ d_Out) {{
  constexpr int kW = {w};
  __shared__ float smem_w[{smem_w_floats}];
{weight_load_code}
  __syncthreads();

  if (d_valid != nullptr && *d_valid != 0) return;
  const int64_t e = static_cast<int64_t>(blockIdx.x) * {block_threads}LL + threadIdx.x;
  if (e >= n_edges) return;
  const int64_t dst = __ldg(d_dst_idx + e);
  if (dst < 0LL || dst >= static_cast<int64_t>(n_nodes)) return;

  float ev_local[{d_in}];
  const float* ev_p = d_edge_vec + e * {d_in}LL;
  #pragma unroll
  for (int _d = 0; _d < {d_in}; ++_d) ev_local[_d] = __ldg(ev_p + _d);
  const int64_t ti_e = (d_dst_type_e != nullptr) ? __ldg(d_dst_type_e + e) : 0LL;
  const int64_t tj_e = (d_src_type_e != nullptr) ? __ldg(d_src_type_e + e) : 0LL;

  float out_w[kW];
  {prefix}edge_gemm_fwd_step(ev_local, ti_e, tj_e, static_arena, smem_w, out_w);
  float* out_dst = d_Out + dst * static_cast<int64_t>(kW);
  #pragma unroll
  for (int k = 0; k < kW; ++k) {{
    atomicAdd(out_dst + k, out_w[k]);
  }}
}}"""

    # Backward kernels (only emitted when coordinate VJP / edge_grad is present).
    bwd_code = ""
    bwd_launch: str | None = None
    if m.edge_grad_step is not None:
        bwd_extra_arr: dict[int, tuple[str, int]] = {}
        bwd_extra_expr: dict[int, list[str]] = {}
        if m.bwd_gather_step is not None:
            if m.d_out_uniform_const is not None:
                lit = _f32_lit(m.d_out_uniform_const)
                bwd_extra_expr[m.bwd_gather_step] = [lit for _ in range(w)]
            else:
                bwd_extra_arr[m.bwd_gather_step] = ("dout_w", w)

        bwd_stmts, bwd_exprs, bwd_arrs = _emit_edge_gemm_subgraph(
            plan,
            sym_shapes,
            m.bwd_edge_steps,
            edge_vec_step=m.edge_vec_step,
            edge_vec_dim=d_in,
            dst_type_e_step=m.dst_type_e_step,
            src_type_e_step=m.src_type_e_step,
            projections_by_step=proj_by_step,
            weight_smem_offset=w_smem_off,
            extra_array_inputs=bwd_extra_arr,
            extra_expr_inputs=bwd_extra_expr,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            var_prefix="egb",
        )
        if m.edge_grad_step in bwd_arrs:
            eg_arr = bwd_arrs[m.edge_grad_step]
            eg_assign = (
                f"  #pragma unroll\n"
                f"  for (int _d = 0; _d < {d_in}; ++_d) out_g[_d] = {eg_arr}[_d];"
            )
        else:
            eg_exprs = bwd_exprs[m.edge_grad_step]
            eg_assign = "\n".join(f"  out_g[{d}] = {eg_exprs[d]};" for d in range(d_in))
        bwd_body = "\n".join(f"  {s}" for s in bwd_stmts)

        has_dout = m.bwd_gather_step is not None and m.d_out_uniform_const is None
        use_smem_dout = has_dout and w > 16

        if use_smem_dout:
            dout_smem_decl = f"  __shared__ float smem_dout[kSwPerBlk][{w + 1}];"
            dout_load_csr = """  float* dout_w = smem_dout[sw_id];
  const float* in_i = d_dOut + static_cast<int64_t>(i) * kW;
  #pragma unroll
  for (int k = l_sub; k < kW; k += kSubW) dout_w[k] = __ldg(in_i + k);
  __syncwarp(sub_mask);"""
        elif has_dout:
            dout_smem_decl = ""
            dout_load_csr = """  float dout_w[kW];
  const float* in_i = d_dOut + static_cast<int64_t>(i) * kW;
  #pragma unroll
  for (int k = 0; k < kW; ++k) dout_w[k] = __ldg(in_i + k);"""
        else:
            dout_smem_decl = ""
            dout_load_csr = "  (void)d_dOut;\n  const float* dout_w = nullptr;"

        bwd_csr_kernel = ""
        if m.supports_csr_x4_bridge:
            bwd_csr_kernel = f"""template <int kSplit, bool kVirial, bool kAtomVirial>
__global__ void __launch_bounds__({block_threads}) {prefix}edge_gemm_csr_bwd(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    const float* __restrict__ d_dOut,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6,
    double* __restrict__ d_atom_virial6) {{
  constexpr int kW = {w};
  constexpr int kSubW = {sub_w};
  constexpr int kSwPerBlk = {sw_per_blk};

  __shared__ float smem_w[{smem_w_floats}];
{dout_smem_decl}
{weight_load_code}
  __syncthreads();

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = 0xFFu << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;

  double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
  if (i < n_nodes) {{
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

{dout_load_csr}

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < rcut_sq) {{
      const float ev_local[3] = {{dx, dy, dz}};
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      float out_g[3];
      {prefix}edge_gemm_bwd_step(ev_local, ti, tj, static_arena, smem_w, dout_w, out_g);
      const float gx = out_g[0], gy = out_g[1], gz = out_g[2];
      fx_i += gx;
      fy_i += gy;
      fz_i += gz;
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);
      if constexpr (kVirial || kAtomVirial) {{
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

  #pragma unroll
  for (int off = kSubW / 2; off >= 1; off >>= 1) {{
    fx_i += __shfl_down_sync(sub_mask, fx_i, off, kSubW);
    fy_i += __shfl_down_sync(sub_mask, fy_i, off, kSubW);
    fz_i += __shfl_down_sync(sub_mask, fz_i, off, kSubW);
  }}
  if constexpr (kVirial || kAtomVirial) {{
    #pragma unroll
    for (int off = kSubW / 2; off >= 1; off >>= 1) {{
      v0 += __shfl_down_sync(sub_mask, v0, off, kSubW);
      v1 += __shfl_down_sync(sub_mask, v1, off, kSubW);
      v2 += __shfl_down_sync(sub_mask, v2, off, kSubW);
      v3 += __shfl_down_sync(sub_mask, v3, off, kSubW);
      v4 += __shfl_down_sync(sub_mask, v4, off, kSubW);
      v5 += __shfl_down_sync(sub_mask, v5, off, kSubW);
    }}
  }}
  if (l_sub == 0) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_i);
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
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {{
      s_vir[wid][0] = cv0; s_vir[wid][1] = cv1; s_vir[wid][2] = cv2;
      s_vir[wid][3] = cv3; s_vir[wid][4] = cv4; s_vir[wid][5] = cv5;
    }}
    __syncthreads();
    if (threadIdx.x < 6) {{
      double tot = 0.0;
      #pragma unroll
      for (int w = 0; w < kNumWarps; ++w) tot += s_vir[w][threadIdx.x];
      if (tot != 0.0) atomicAdd(d_virial6 + threadIdx.x, tot);
    }}
  }}
}}"""

        dout_direct_setup = (
            """  const int64_t dst = __ldg(d_dst_idx + e);
  if (dst < 0LL || dst >= static_cast<int64_t>(n_nodes)) {
    float* g_dst = d_edge_grad + e * static_cast<int64_t>(kDIn);
    #pragma unroll
    for (int _d = 0; _d < kDIn; ++_d) g_dst[_d] = 0.0f;
    return;
  }
  const float* __restrict__ dout_w = d_dOut + dst * static_cast<int64_t>(kW);"""
            if has_dout
            else "  (void)d_dst_idx; (void)d_dOut; (void)n_nodes;\n  const float* dout_w = nullptr;"
        )

        bwd_direct_kernel = f"""__global__ void __launch_bounds__({block_threads}) {prefix}edge_gemm_csr_bwd_direct(
    int64_t n_edges,
    int32_t n_nodes,
    const float* __restrict__ d_edge_vec,
    const int64_t* __restrict__ d_dst_idx,
    const int64_t* __restrict__ d_dst_type_e,
    const int64_t* __restrict__ d_src_type_e,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ d_dOut,
    float* __restrict__ d_edge_grad) {{
  constexpr int kW = {w};
  constexpr int kDIn = {d_in};
  __shared__ float smem_w[{smem_w_floats}];
{weight_load_code}
  __syncthreads();

  const int64_t e = static_cast<int64_t>(blockIdx.x) * {block_threads}LL + threadIdx.x;
  if (e >= n_edges) return;
{dout_direct_setup}

  float ev_local[kDIn];
  const float* ev_p = d_edge_vec + e * static_cast<int64_t>(kDIn);
  #pragma unroll
  for (int _d = 0; _d < kDIn; ++_d) ev_local[_d] = __ldg(ev_p + _d);
  const int64_t ti_e = (d_dst_type_e != nullptr) ? __ldg(d_dst_type_e + e) : 0LL;
  const int64_t tj_e = (d_src_type_e != nullptr) ? __ldg(d_src_type_e + e) : 0LL;

  float out_g[kDIn];
  {prefix}edge_gemm_bwd_step(ev_local, ti_e, tj_e, static_arena, smem_w, dout_w, out_g);
  float* g_dst = d_edge_grad + e * static_cast<int64_t>(kDIn);
  #pragma unroll
  for (int _d = 0; _d < kDIn; ++_d) g_dst[_d] = out_g[_d];
}}"""

        bwd_code = f"""
__device__ __forceinline__ void {prefix}edge_gemm_bwd_step(
    const float* __restrict__ ev, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ smem_w,
    const float* __restrict__ dout_w,
    float* __restrict__ out_g) {{
  (void)ti; (void)tj; (void)static_arena; (void)smem_w; (void)dout_w;
{bwd_body}
{eg_assign}
}}

{bwd_csr_kernel}
{bwd_direct_kernel}"""

        in_dout_decl = (
            f"const float* in_dout = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);"
            if bwd_in_dyn_slot is not None
            else "const float* in_dout = nullptr;"
        )
        ev_ptr_bwd = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{edge_vec_dyn_slot}])"
        di_ptr_bwd = f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_idx_dyn_slot}])"
        dt_ptr_bwd = (
            f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_type_e_dyn_slot}])"
            if dst_type_e_dyn_slot is not None
            else "nullptr"
        )
        st_ptr_bwd = (
            f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{src_type_e_dyn_slot}])"
            if src_type_e_dyn_slot is not None
            else "nullptr"
        )
        eg_ptr_bwd = (
            f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{edge_grad_dyn_slot}])"
            if edge_grad_dyn_slot is not None
            else "nullptr"
        )

        def _bwd_csr_dispatch(split_k: int) -> str:
            args = (
                "n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, "
                "ctx->static_arena, ctx->csr.rcut_sq, in_dout, ctx->csr.d_f_f32, "
                "ctx->csr.d_virial6, ctx->csr.d_atom_virial6"
            )
            return (
                f"        if (cav) {{\n"
                f"          if (cv) {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_bwd<{split_k}, true, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
                f"          else {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_bwd<{split_k}, false, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
                f"        }} else if (cv) {{\n"
                f"          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_bwd<{split_k}, true, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
                f"        }} else {{\n"
                f"          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_bwd<{split_k}, false, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
                f"        }}"
            )

        x4_bwd_branch = (
            f"""    if (ctx->csr.d_x4 != nullptr) {{
      const int32_t n_nodes = ctx->csr.n_nodes;
      const int32_t n_edges_c = ctx->csr.n_edges;
      if (n_nodes > 0 && n_edges_c > 0) {{
        if (ctx->csr.d_row_ptr == nullptr || ctx->csr.d_col_idx == nullptr || ctx->csr.d_f_f32 == nullptr) return -4;
        const bool cv = (ctx->csr.compute_virial != 0) && (ctx->csr.d_virial6 != nullptr);
        const bool cav = (ctx->csr.compute_atom_virial != 0) && (ctx->csr.d_atom_virial6 != nullptr);
        if (n_nodes <= 256 && static_cast<int64_t>(n_edges_c) >= static_cast<int64_t>(n_nodes) * 64LL) {{
          const int blocks = (n_nodes * 16 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_csr_dispatch(16)}
        }} else if (n_nodes <= 384) {{
          const int blocks = (n_nodes * 8 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_csr_dispatch(8)}
        }} else if (n_nodes <= 1024) {{
          const int blocks = (n_nodes * 4 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_csr_dispatch(4)}
        }} else if (n_nodes <= 4096) {{
          const int blocks = (n_nodes * 2 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_csr_dispatch(2)}
        }} else {{
          const int blocks = (n_nodes + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_csr_dispatch(1)}
        }}
      }}
    }} else """
            if m.supports_csr_x4_bridge
            else "    "
        )

        bwd_launch = f"""  {{
    {in_dout_decl}
{x4_bwd_branch}{{
      const int64_t n_edges_d = ctx->sym_extents[{sym_e_id}];
      const int32_t n_nodes_d = static_cast<int32_t>(ctx->sym_extents[{sym_n_id}]);
      float* out_eg = {eg_ptr_bwd};
      if (n_edges_d > 0 && out_eg != nullptr) {{
        const int blocks = static_cast<int>((n_edges_d + {block_threads - 1}LL) / {block_threads}LL);
        {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_bwd_direct<<<blocks, {block_threads}, 0, stream>>>(
            n_edges_d, n_nodes_d, {ev_ptr_bwd}, {di_ptr_bwd}, {dt_ptr_bwd}, {st_ptr_bwd},
            ctx->static_arena, in_dout, out_eg);
      }}
    }}
  }}"""

    code = f"""
namespace {prefix}edge_gemm_csr {{

{const_decls}

__device__ __forceinline__ void {prefix}edge_gemm_fwd_step(
    const float* __restrict__ ev, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ smem_w,
    float* __restrict__ out_w) {{
  (void)ti; (void)tj; (void)static_arena; (void)smem_w;
{fwd_body}
{fwd_assign}
}}

{fwd_csr_kernel}
{fwd_unsorted_kernel}
{bwd_code}

}} // namespace {prefix}edge_gemm_csr
"""

    ev_ptr_fwd = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{edge_vec_dyn_slot}])"
    di_ptr_fwd = f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_idx_dyn_slot}])"
    dt_ptr_fwd = (
        f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_type_e_dyn_slot}])"
        if dst_type_e_dyn_slot is not None
        else "nullptr"
    )
    st_ptr_fwd = (
        f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{src_type_e_dyn_slot}])"
        if src_type_e_dyn_slot is not None
        else "nullptr"
    )

    x4_fwd_branch = (
        f"""    if (ctx->csr.d_x4 != nullptr) {{
      const int32_t n_nodes = ctx->csr.n_nodes;
      const int32_t n_edges_c = ctx->csr.n_edges;
      if (n_nodes > 0) {{
        if (ctx->csr.d_row_ptr == nullptr) return -4;
        if (n_edges_c > 0 && ctx->csr.d_col_idx == nullptr) return -4;
        if (n_edges_c == 0) {{
          if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
        }} else if (n_nodes <= 256 && static_cast<int64_t>(n_edges_c) >= static_cast<int64_t>(n_nodes) * 64LL) {{
          if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
          const int blocks = (n_nodes * 16 + {sw_per_blk - 1}) / {sw_per_blk};
          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<16, true><<<blocks, {block_threads}, 0, stream>>>(
              n_nodes, ctx->csr.d_row_ptr, nullptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
              nullptr, nullptr, nullptr, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
        }} else if (n_nodes <= 384) {{
          if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
          const int blocks = (n_nodes * 8 + {sw_per_blk - 1}) / {sw_per_blk};
          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<8, true><<<blocks, {block_threads}, 0, stream>>>(
              n_nodes, ctx->csr.d_row_ptr, nullptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
              nullptr, nullptr, nullptr, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
        }} else if (n_nodes <= 1024) {{
          if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
          const int blocks = (n_nodes * 4 + {sw_per_blk - 1}) / {sw_per_blk};
          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<4, true><<<blocks, {block_threads}, 0, stream>>>(
              n_nodes, ctx->csr.d_row_ptr, nullptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
              nullptr, nullptr, nullptr, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
        }} else if (n_nodes <= 4096) {{
          if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
          const int blocks = (n_nodes * 2 + {sw_per_blk - 1}) / {sw_per_blk};
          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<2, true><<<blocks, {block_threads}, 0, stream>>>(
              n_nodes, ctx->csr.d_row_ptr, nullptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
              nullptr, nullptr, nullptr, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
        }} else {{
          const int blocks = (n_nodes + {sw_per_blk - 1}) / {sw_per_blk};
          {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<1, true><<<blocks, {block_threads}, 0, stream>>>(
              n_nodes, ctx->csr.d_row_ptr, nullptr, ctx->csr.d_col_idx, ctx->csr.d_x4,
              nullptr, nullptr, nullptr, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
        }}
      }}
    }} else """
        if m.supports_csr_x4_bridge
        else "    "
    )

    fwd_launch = f"""  {{
    float* out_buf = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);
{x4_fwd_branch}{{
      const int32_t n_nodes_d = static_cast<int32_t>(ctx->sym_extents[{sym_n_id}]);
      const int64_t n_edges_d = ctx->sym_extents[{sym_e_id}];
      if (n_nodes_d > 0) {{
        if (n_edges_d <= 0) {{
          if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes_d) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
        }} else {{
          const bool has_ext_rptr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_nodes_d);
          const int32_t* d_rptr = has_ext_rptr
              ? ctx->csr.d_row_ptr
              : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);
          const int32_t* d_rval = has_ext_rptr
              ? nullptr
              : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);
          bool pre_zeroed = false;
          if (n_nodes_d <= 256 && n_edges_d >= static_cast<int64_t>(n_nodes_d) * 64LL) {{
            if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes_d) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
            pre_zeroed = true;
            const int blocks = (n_nodes_d * 16 + {sw_per_blk - 1}) / {sw_per_blk};
            {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<16, false><<<blocks, {block_threads}, 0, stream>>>(
                n_nodes_d, d_rptr, d_rval, nullptr, nullptr,
                {ev_ptr_fwd}, {dt_ptr_fwd}, {st_ptr_fwd}, ctx->static_arena, 0.0f, out_buf);
          }} else if (n_nodes_d <= 384) {{
            if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes_d) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
            pre_zeroed = true;
            const int blocks = (n_nodes_d * 8 + {sw_per_blk - 1}) / {sw_per_blk};
            {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<8, false><<<blocks, {block_threads}, 0, stream>>>(
                n_nodes_d, d_rptr, d_rval, nullptr, nullptr,
                {ev_ptr_fwd}, {dt_ptr_fwd}, {st_ptr_fwd}, ctx->static_arena, 0.0f, out_buf);
          }} else if (n_nodes_d <= 1024) {{
            if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes_d) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
            pre_zeroed = true;
            const int blocks = (n_nodes_d * 4 + {sw_per_blk - 1}) / {sw_per_blk};
            {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<4, false><<<blocks, {block_threads}, 0, stream>>>(
                n_nodes_d, d_rptr, d_rval, nullptr, nullptr,
                {ev_ptr_fwd}, {dt_ptr_fwd}, {st_ptr_fwd}, ctx->static_arena, 0.0f, out_buf);
          }} else if (n_nodes_d <= 4096) {{
            if (cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes_d) * {w}ULL * sizeof(float), stream) != cudaSuccess) return -4;
            pre_zeroed = true;
            const int blocks = (n_nodes_d * 2 + {sw_per_blk - 1}) / {sw_per_blk};
            {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<2, false><<<blocks, {block_threads}, 0, stream>>>(
                n_nodes_d, d_rptr, d_rval, nullptr, nullptr,
                {ev_ptr_fwd}, {dt_ptr_fwd}, {st_ptr_fwd}, ctx->static_arena, 0.0f, out_buf);
          }} else {{
            const int blocks = (n_nodes_d + {sw_per_blk - 1}) / {sw_per_blk};
            {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd<1, false><<<blocks, {block_threads}, 0, stream>>>(
                n_nodes_d, d_rptr, d_rval, nullptr, nullptr,
                {ev_ptr_fwd}, {dt_ptr_fwd}, {st_ptr_fwd}, ctx->static_arena, 0.0f, out_buf);
          }}
          if (!has_ext_rptr) {{
            if (!pre_zeroed) {{
              const int64_t dst_cnt = static_cast<int64_t>(n_nodes_d) * {w}LL;
              {prefix}auto_csr_zero_if_invalid_f32<<<static_cast<int>((dst_cnt + 255LL) / 256LL), 256, 0, stream>>>(out_buf, dst_cnt, d_rval);
            }}
            const int u_blocks = static_cast<int>((n_edges_d + {block_threads - 1}LL) / {block_threads}LL);
            {prefix}edge_gemm_csr::{prefix}edge_gemm_csr_fwd_unsorted<<<u_blocks, {block_threads}, 0, stream>>>(
                n_edges_d, n_nodes_d, d_rval, {ev_ptr_fwd}, {di_ptr_fwd}, {dt_ptr_fwd}, {st_ptr_fwd},
                ctx->static_arena, out_buf);
          }}
        }}
      }}
    }}
  }}"""

    return code, fwd_launch, bwd_launch


__all__ = [
    "EdgeGemmCsrDiagnostic",
    "EdgeGemmCsrMatch",
    "EdgeGemmProjection",
    "EdgeGemmWeightSlot",
    "emit_edge_gemm_csr_kernels",
    "match_edge_gemm_csr",
]
