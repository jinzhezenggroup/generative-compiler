"""Pattern matcher and verified ``low_ir`` CUDA emitter for ``csr_tile_loop``.

Matches single-hop destination-centric CSR message-passing regions in dynamic
``TensorPlan`` graphs:

    g[e, k] = runtime_indexed_select(src_feat, src_idx, axes=(0,))
    m[e, c] = optional_linear_or_gate(g, W[, b][, act])
    [optional edge_w[e] scaling or segmented softmax(m, logits, dst_idx)]
    out[n, c] = runtime_indexed_scatter_add(m, dst_idx, axes=(0,), reduce="sum")

Emits verified, optimized ``low_ir`` CUDA kernels via
:func:`~generative_compiler.low_ir.csr_tile.build_csr_tile_kernel` and
:func:`~generative_compiler.low_ir.emit_cuda.emit_cuda_kernel`, together with
safe runtime ``csr_valid == 0`` fallback kernels for unsorted edge arrays.

Strictly stdlib-only (no NumPy, PyTorch, JAX, or runtime CUDA imports).
"""

from __future__ import annotations

import dataclasses
import typing
from fractions import Fraction

from ....ir.dynamic_symbolic import SymDim
from ....low_ir import (
    Assign,
    AtomicAdd,
    BinaryOp,
    BufferParam,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    MathCall,
    ReturnStmt,
    ScalarParam,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    emit_cuda_kernel,
    optimize_kernel,
    verify_kernel,
)
from ....low_ir.csr_tile import (
    CsrTileLoopSpec,
    CsrTileSchedule,
    LinearGateStage,
    OnlineSoftmaxStage,
    build_csr_tile_kernel,
    enumerate_csr_tile_schedules,
)
from ....low_ir.schedule import TargetProfile, _apply_activation


@dataclasses.dataclass(frozen=True)
class CsrTileMatch:
    """One matched single-hop CSR message-passing region lowered via ``CsrTileLoop``."""

    match_id: int
    anchor_step: int
    scatter_step: int
    gather_step: int
    src_feat_step: int
    src_idx_step: int
    dst_idx_step: int
    in_dim: int
    out_dim: int
    row_sym: str
    edge_sym: str
    # Optional static linear / gated linear projection
    weight_step: int | None = None
    bias_step: int | None = None
    activation: str | None = None
    gated: bool = False
    # Optional scalar edge weight buffer (E,)
    edge_weight_step: int | None = None
    # Optional segmented softmax stage
    logit_step: int | None = None
    num_heads: int = 1
    softmax_eps: float = 0.0
    # Steps claimed by this region (including anchor_step and all internal ops)
    absorbed_steps: frozenset[int] = frozenset()
    # Dynamic input steps read by the emitted kernel (must remain materialized)
    input_steps: tuple[int, ...] = ()


@dataclasses.dataclass(frozen=True)
class CsrTileMatchResult:
    """Collection of all matched ``CsrTileMatch`` regions in a plan."""

    matches: tuple[CsrTileMatch, ...] = ()
    absorbed_steps: frozenset[int] = frozenset()
    hbm_keep: frozenset[int] = frozenset()
    auto_csr_dst_idx_step: int | None = None


def _is_1d_sym(shape: tuple[SymDim, ...], sym: str) -> bool:
    return len(shape) == 1 and shape[0].sym == sym and shape[0].factor == 1


def _is_2d_sym_static(shape: tuple[SymDim, ...], sym: str) -> int | None:
    if (
        len(shape) == 2
        and shape[0].sym == sym
        and shape[0].factor == 1
        and shape[1].is_static
        and shape[1].factor >= 1
    ):
        return int(shape[1].factor)
    return None


def _unwrap_single_view(plan: typing.Any, step_idx: int) -> tuple[int, set[int]]:
    """Follow pure shape-preserving/broadcast views backward, collecting visited steps."""
    visited: set[int] = set()
    cur = step_idx
    while True:
        st = plan.steps[cur]
        if (
            st.node.op in ("reshape", "broadcast", "stop_gradient")
            and len(st.inputs) == 1
        ):
            visited.add(cur)
            cur = st.inputs[0]
            continue
        break
    return cur, visited


def _extract_const_float(
    plan: typing.Any,
    step_idx: int,
    uniform_constants: typing.Mapping[int, typing.Any],
) -> float | None:
    if step_idx in uniform_constants:
        val = uniform_constants[step_idx]
        if isinstance(val, tuple) and len(val) == 2:
            num, den = int(val[0]), int(val[1])
            return None if den == 0 else float(Fraction(num, den))
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    st = plan.steps[step_idx]
    if st.node.op == "constant":
        vals = st.node.attrs.get("values", ())
        if len(vals) == 1:
            v0 = vals[0]
            if isinstance(v0, tuple) and len(v0) == 2 and int(v0[1]) != 0:
                return float(Fraction(int(v0[0]), int(v0[1])))
            if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                return float(v0)
    return None


def _build_consumer_map(plan: typing.Any) -> dict[int, set[int]]:
    consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        for inp in st.inputs:
            if 0 <= inp < len(plan.steps):
                consumers[inp].add(i)
    return consumers


def _match_activation(
    plan: typing.Any,
    step_idx: int,
) -> tuple[int, str | None, set[int]]:
    """Unwrap an optional trailing activation (silu/relu/tanh/sigmoid/gelu)."""
    st = plan.steps[step_idx]
    op = st.node.op
    if op in ("tanh", "relu", "sigmoid", "silu", "gelu") and len(st.inputs) == 1:
        return st.inputs[0], op, {step_idx}
    # Recognise decomposed silu: multiply(z, sigmoid(z)) or multiply(sigmoid(z), z).
    if op == "multiply" and len(st.inputs) == 2:
        a, b = st.inputs
        if plan.steps[b].node.op == "sigmoid" and plan.steps[b].inputs == (a,):
            return a, "silu", {step_idx, b}
        if plan.steps[a].node.op == "sigmoid" and plan.steps[a].inputs == (b,):
            return b, "silu", {step_idx, a}
    return step_idx, None, set()


def _match_linear_2d(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    step_idx: int,
    *,
    edge_sym: str,
    is_immutable_static: typing.Callable[[int], bool],
    static_offsets: typing.Mapping[int, int],
) -> tuple[int, int, int | None, int, int, set[int]] | None:
    """Match ``einsum('ek,kc->ec', x, W) [+ bias]`` returning ``(x, w, bias, in_d, out_d, steps)``."""
    cur = step_idx
    extra: set[int] = set()
    bias_step: int | None = None

    st = plan.steps[cur]
    if st.node.op == "add" and len(st.inputs) == 2:
        a, b = st.inputs
        a_base, a_views = _unwrap_single_view(plan, a)
        b_base, b_views = _unwrap_single_view(plan, b)
        out_w = _is_2d_sym_static(sym_shapes[cur], edge_sym)
        if out_w is not None:
            if (
                is_immutable_static(b_base)
                and b_base in static_offsets
                and sym_shapes[b_base] == (SymDim(None, out_w),)
                and _is_2d_sym_static(sym_shapes[a], edge_sym) == out_w
            ):
                bias_step = b_base
                extra.add(cur)
                extra.update(b_views)
                cur = a
            elif (
                is_immutable_static(a_base)
                and a_base in static_offsets
                and sym_shapes[a_base] == (SymDim(None, out_w),)
                and _is_2d_sym_static(sym_shapes[b], edge_sym) == out_w
            ):
                bias_step = a_base
                extra.add(cur)
                extra.update(a_views)
                cur = b

    st_m = plan.steps[cur]
    if st_m.node.op not in ("einsum", "matmul") or len(st_m.inputs) != 2:
        return None
    x_s, w_s = st_m.inputs
    if st_m.node.op == "einsum":
        labels = st_m.node.attrs.get("labels")
        out_lbls = st_m.node.attrs.get("output")
        if labels is not None and out_lbls is not None:
            if (
                len(labels) != 2
                or len(labels[0]) != 2
                or len(labels[1]) != 2
                or len(out_lbls) != 2
            ):
                return None
            t0, t1 = labels[0], labels[1]
            # Standard (E, K) @ (K, C) -> (E, C) contraction (coefficient == 1).
            coeff = st_m.node.attrs.get("coefficient", (1, 1))
            if isinstance(coeff, tuple) and coeff != (1, 1):
                return None
            if not (t0[0] == out_lbls[0] and t0[1] == t1[0] and t1[1] == out_lbls[1]):
                return None
        else:
            sub = str(st_m.node.attrs.get("subscripts", "")).replace(" ", "")
            if "->" not in sub:
                return None
            lhs_part, rhs_part = sub.split("->", 1)
            lhs_terms = lhs_part.split(",")
            if len(lhs_terms) != 2 or len(rhs_part) != 2:
                return None
            t0, t1 = lhs_terms
            if len(t0) != 2 or len(t1) != 2:
                return None
            if not (t0[0] == rhs_part[0] and t0[1] == t1[0] and t1[1] == rhs_part[1]):
                return None

    in_d = _is_2d_sym_static(sym_shapes[x_s], edge_sym)
    out_d = _is_2d_sym_static(sym_shapes[cur], edge_sym)
    if in_d is None or out_d is None:
        return None
    w_sh = sym_shapes[w_s]
    if (
        len(w_sh) != 2
        or not w_sh[0].is_static
        or not w_sh[1].is_static
        or int(w_sh[0].factor) != in_d
        or int(w_sh[1].factor) != out_d
    ):
        return None
    if not is_immutable_static(w_s) or w_s not in static_offsets:
        return None
    if plan.steps[cur].node.spec.dtype != "float32":
        return None
    extra.add(cur)
    return x_s, w_s, bias_step, in_d, out_d, extra


def _match_gated_linear_2d(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    step_idx: int,
    *,
    edge_sym: str,
    is_immutable_static: typing.Callable[[int], bool],
    static_offsets: typing.Mapping[int, int],
) -> tuple[int, int, int | None, str | None, int, int, set[int]] | None:
    """Match ``act(slice_0(x @ W_uv)) * slice_1(x @ W_uv)`` gated projection."""
    st = plan.steps[step_idx]
    if st.node.op != "multiply" or len(st.inputs) != 2:
        return None
    out_d = _is_2d_sym_static(sym_shapes[step_idx], edge_sym)
    if out_d is None:
        return None

    for u_cand, v_cand in ((st.inputs[0], st.inputs[1]), (st.inputs[1], st.inputs[0])):
        u_pre, act_name, act_steps = _match_activation(plan, u_cand)
        if act_name is None:
            continue
        u_slice_s, u_views = _unwrap_single_view(plan, u_pre)
        v_slice_s, v_views = _unwrap_single_view(plan, v_cand)
        u_st = plan.steps[u_slice_s]
        v_st = plan.steps[v_slice_s]
        if u_st.node.op != "slice" or v_st.node.op != "slice":
            continue
        if len(u_st.inputs) != 1 or len(v_st.inputs) != 1:
            continue
        if u_st.inputs[0] != v_st.inputs[0]:
            continue
        u_ranges = tuple(u_st.node.attrs.get("ranges", ()))
        v_ranges = tuple(v_st.node.attrs.get("ranges", ()))
        if not (
            len(u_ranges) == 2
            and len(v_ranges) == 2
            and u_ranges[1] == (0, out_d)
            and v_ranges[1] == (out_d, 2 * out_d)
        ):
            continue
        proj_step = u_st.inputs[0]
        lin = _match_linear_2d(
            plan,
            sym_shapes,
            proj_step,
            edge_sym=edge_sym,
            is_immutable_static=is_immutable_static,
            static_offsets=static_offsets,
        )
        if lin is None:
            continue
        x_s, w_s, b_s, in_d, proj_out_d, lin_steps = lin
        if proj_out_d != 2 * out_d:
            continue
        steps = (
            {step_idx, u_slice_s, v_slice_s} | u_views | v_views | act_steps | lin_steps
        )
        return x_s, w_s, b_s, act_name, in_d, out_d, steps
    return None


def _match_softmax_weights(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    w_step: int,
    dst_idx_step: int,
    *,
    row_sym: str,
    edge_sym: str,
    out_dim: int,
) -> tuple[int, int, set[int]] | None:
    """Match ``exp(logits - select(max(logits, dst_idx), dst_idx))`` returning ``(logit_step, num_heads, steps)``."""
    base, view_steps = _unwrap_single_view(plan, w_step)
    st = plan.steps[base]
    if st.node.op != "exp" or len(st.inputs) != 1:
        return None
    sub_s = st.inputs[0]
    sub_st = plan.steps[sub_s]
    if sub_st.node.op == "subtract" and len(sub_st.inputs) == 2:
        logit_s, max_sel_s = sub_st.inputs
    elif sub_st.node.op == "add" and len(sub_st.inputs) == 2:
        coeffs = sub_st.node.attrs.get("coefficients", (1, 1))
        c0 = (
            float(Fraction(coeffs[0][0], coeffs[0][1]))
            if isinstance(coeffs[0], tuple)
            else float(coeffs[0])
        )
        c1 = (
            float(Fraction(coeffs[1][0], coeffs[1][1]))
            if isinstance(coeffs[1], tuple)
            else float(coeffs[1])
        )
        if c0 == 1.0 and c1 == -1.0:
            logit_s, max_sel_s = sub_st.inputs
        elif c0 == -1.0 and c1 == 1.0:
            max_sel_s, logit_s = sub_st.inputs
        else:
            return None
    else:
        return None
    max_sel_base, sel_views = _unwrap_single_view(plan, max_sel_s)
    sel_st = plan.steps[max_sel_base]
    if (
        sel_st.node.op != "runtime_indexed_select"
        or len(sel_st.inputs) != 2
        or sel_st.inputs[1] != dst_idx_step
        or tuple(sel_st.node.attrs.get("axes", ())) != (0,)
    ):
        return None
    max_dst_s = sel_st.inputs[0]
    max_st = plan.steps[max_dst_s]
    extra_init: set[int] = set()
    is_seg_max = False
    if (
        max_st.node.op == "runtime_indexed_max"
        and len(max_st.inputs) == 3
        and max_st.inputs[1] == logit_s
        and max_st.inputs[2] == dst_idx_step
    ):
        is_seg_max = True
        init_s = max_st.inputs[0]
        if plan.steps[init_s].node.op in ("broadcast", "constant", "reshape"):
            init_b, init_v = _unwrap_single_view(plan, init_s)
            extra_init.update(init_v)
            if plan.steps[init_b].node.op == "constant":
                extra_init.add(init_b)
    elif (
        max_st.node.op == "runtime_indexed_scatter_add"
        and len(max_st.inputs) == 2
        and max_st.inputs[0] == logit_s
        and max_st.inputs[1] == dst_idx_step
        and max_st.node.attrs.get("reduce") == "max"
    ):
        is_seg_max = True
    if not is_seg_max:
        return None

    l_sh = sym_shapes[logit_s]
    if _is_1d_sym(l_sh, edge_sym):
        num_heads = 1
    else:
        h_dim = _is_2d_sym_static(l_sh, edge_sym)
        if h_dim is None or out_dim % h_dim != 0:
            return None
        num_heads = h_dim
    # Verify max_dst shape matches (N,) or (N, H).
    m_sh = sym_shapes[max_dst_s]
    if num_heads == 1:
        if not (_is_1d_sym(m_sh, row_sym) or _is_2d_sym_static(m_sh, row_sym) == 1):
            return None
    else:
        if _is_2d_sym_static(m_sh, row_sym) != num_heads:
            return None

    steps = {base, sub_s, max_sel_base, max_dst_s} | view_steps | sel_views | extra_init
    return logit_s, num_heads, steps


def _match_gather(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    step_idx: int,
    *,
    row_sym: str,
    edge_sym: str,
) -> tuple[int, int, int, int] | None:
    """Match ``runtime_indexed_select(src_feat, src_idx, axes=(0,))`` -> ``(gather, src_feat, src_idx, in_dim)``."""
    st = plan.steps[step_idx]
    if (
        st.node.op != "runtime_indexed_select"
        or len(st.inputs) != 2
        or tuple(st.node.attrs.get("axes", ())) != (0,)
    ):
        return None
    src_feat_s, src_idx_s = st.inputs
    in_d = _is_2d_sym_static(sym_shapes[src_feat_s], row_sym)
    if in_d is None:
        return None
    if not _is_1d_sym(sym_shapes[src_idx_s], edge_sym):
        return None
    if plan.steps[src_idx_s].node.spec.dtype != "int64":
        return None
    if plan.steps[src_feat_s].node.spec.dtype != "float32":
        return None
    return step_idx, src_feat_s, src_idx_s, in_d


def match_csr_tile_loops(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    *,
    row_sym: str,
    edge_sym: str,
    excluded_steps: frozenset[int],
    output_step_set: typing.AbstractSet[int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    is_immutable_static: typing.Callable[[int], bool],
) -> CsrTileMatchResult:
    """Scan ``plan`` for single-hop CSR message-passing regions lowerable via ``CsrTileLoop``."""
    consumers = _build_consumer_map(plan)
    matches: list[CsrTileMatch] = []
    claimed: set[int] = set(excluded_steps)
    all_absorbed: set[int] = set()
    hbm_keep: set[int] = set()
    auto_csr_dst: int | None = None

    for sc_idx, sc_st in enumerate(plan.steps):
        if sc_idx in claimed or sc_st.virtual:
            continue
        if (
            sc_st.node.op != "runtime_indexed_scatter_add"
            or len(sc_st.inputs) != 2
            or tuple(sc_st.node.attrs.get("axes", ())) != (0,)
            or sc_st.node.attrs.get("reduce", "sum") != "sum"
        ):
            continue
        if sc_st.node.spec.dtype != "float32":
            continue
        out_dim = _is_2d_sym_static(sym_shapes[sc_idx], row_sym)
        if out_dim is None:
            continue

        msg_s, dst_idx_s = sc_st.inputs
        if not _is_1d_sym(sym_shapes[dst_idx_s], edge_sym):
            continue
        if plan.steps[dst_idx_s].node.spec.dtype != "int64":
            continue

        anchor_step = sc_idx
        region_steps: set[int] = {sc_idx}
        logit_step: int | None = None
        num_heads = 1
        softmax_eps = 0.0
        edge_weight_step: int | None = None

        # Check for post-scatter softmax normalization: divide(sc_idx, l_dst [+ eps]).
        sc_cons = [c for c in consumers[sc_idx] if c not in claimed]
        denom_scatter_step: int | None = None
        if len(sc_cons) == 1 and sc_idx not in output_step_set:
            div_idx = sc_cons[0]
            div_st = plan.steps[div_idx]
            if (
                div_st.node.op == "divide"
                and len(div_st.inputs) == 2
                and div_st.inputs[0] == sc_idx
            ):
                denom_s = div_st.inputs[1]
                denom_base, denom_views = _unwrap_single_view(plan, denom_s)
                denom_extra = set(denom_views)
                eps_val = 0.0
                if (
                    plan.steps[denom_base].node.op == "add"
                    and len(plan.steps[denom_base].inputs) == 2
                ):
                    da, db = plan.steps[denom_base].inputs
                    da_base, da_v = _unwrap_single_view(plan, da)
                    db_base, db_v = _unwrap_single_view(plan, db)
                    ea = _extract_const_float(plan, da, uniform_constants)
                    if ea is None:
                        ea = _extract_const_float(plan, da_base, uniform_constants)
                    eb = _extract_const_float(plan, db, uniform_constants)
                    if eb is None:
                        eb = _extract_const_float(plan, db_base, uniform_constants)
                    if eb is not None and eb >= 0.0:
                        eps_val = eb
                        denom_extra.add(denom_base)
                        denom_extra.update(db_v)
                        if plan.steps[db_base].node.op == "constant":
                            denom_extra.add(db_base)
                        denom_base, v2 = _unwrap_single_view(plan, da)
                        denom_extra.update(v2)
                    elif ea is not None and ea >= 0.0:
                        eps_val = ea
                        denom_extra.add(denom_base)
                        denom_extra.update(da_v)
                        if plan.steps[da_base].node.op == "constant":
                            denom_extra.add(da_base)
                        denom_base, v2 = _unwrap_single_view(plan, db)
                        denom_extra.update(v2)
                d_st = plan.steps[denom_base]
                if (
                    d_st.node.op == "runtime_indexed_scatter_add"
                    and len(d_st.inputs) == 2
                    and d_st.inputs[1] == dst_idx_s
                    and d_st.node.attrs.get("reduce", "sum") == "sum"
                ):
                    w_unnorm_s = d_st.inputs[0]
                    sm_info = _match_softmax_weights(
                        plan,
                        sym_shapes,
                        w_unnorm_s,
                        dst_idx_s,
                        row_sym=row_sym,
                        edge_sym=edge_sym,
                        out_dim=out_dim,
                    )
                    msg_st = plan.steps[msg_s]
                    if (
                        sm_info is not None
                        and msg_st.node.op == "multiply"
                        and len(msg_st.inputs) == 2
                    ):
                        ma, mb = msg_st.inputs
                        ma_base, ma_v = _unwrap_single_view(plan, ma)
                        mb_base, mb_v = _unwrap_single_view(plan, mb)
                        if mb_base == w_unnorm_s or ma_base == w_unnorm_s:
                            val_cand = ma if mb_base == w_unnorm_s else mb
                            w_v = mb_v if mb_base == w_unnorm_s else ma_v
                            logit_step, num_heads, sm_steps = sm_info
                            softmax_eps = eps_val
                            anchor_step = div_idx
                            denom_scatter_step = denom_base
                            region_steps.add(div_idx)
                            region_steps.add(denom_base)
                            region_steps.add(msg_s)
                            region_steps.update(denom_extra)
                            region_steps.update(sm_steps)
                            region_steps.update(w_v)
                            msg_s = val_cand

        # Check optional scalar edge weight multiply (when not softmax).
        if logit_step is None and plan.steps[msg_s].node.op == "multiply":
            m_st = plan.steps[msg_s]
            if len(m_st.inputs) == 2:
                ma, mb = m_st.inputs
                ma_base, ma_v = _unwrap_single_view(plan, ma)
                mb_base, mb_v = _unwrap_single_view(plan, mb)
                if (
                    _is_1d_sym(sym_shapes[mb_base], edge_sym)
                    and _is_2d_sym_static(sym_shapes[ma], edge_sym) == out_dim
                ):
                    edge_weight_step = mb_base
                    region_steps.add(msg_s)
                    region_steps.update(mb_v)
                    msg_s = ma
                elif (
                    _is_1d_sym(sym_shapes[ma_base], edge_sym)
                    and _is_2d_sym_static(sym_shapes[mb], edge_sym) == out_dim
                ):
                    edge_weight_step = ma_base
                    region_steps.add(msg_s)
                    region_steps.update(ma_v)
                    msg_s = mb

        # Trace gated linear, dense linear (+ bias + act), or direct gather (+ act).
        weight_step: int | None = None
        bias_step: int | None = None
        activation: str | None = None
        gated = False
        gather_cand = msg_s

        gated_match = _match_gated_linear_2d(
            plan,
            sym_shapes,
            msg_s,
            edge_sym=edge_sym,
            is_immutable_static=is_immutable_static,
            static_offsets=static_offsets,
        )
        if gated_match is not None:
            (
                gather_cand,
                weight_step,
                bias_step,
                activation,
                _in_d,
                _out_d,
                g_steps,
            ) = gated_match
            gated = True
            region_steps.update(g_steps)
        else:
            pre_act, act_name, act_steps = _match_activation(plan, msg_s)
            lin_match = _match_linear_2d(
                plan,
                sym_shapes,
                pre_act,
                edge_sym=edge_sym,
                is_immutable_static=is_immutable_static,
                static_offsets=static_offsets,
            )
            if lin_match is not None:
                gather_cand, weight_step, bias_step, _in_d, _out_d, l_steps = lin_match
                activation = act_name
                region_steps.update(act_steps)
                region_steps.update(l_steps)
            else:
                gather_cand = pre_act
                activation = act_name
                region_steps.update(act_steps)

        g_info = _match_gather(
            plan,
            sym_shapes,
            gather_cand,
            row_sym=row_sym,
            edge_sym=edge_sym,
        )
        if g_info is None:
            continue
        gather_step, src_feat_step, src_idx_step, in_dim = g_info
        # Receiver-invariant gathers (src_idx == dst_idx) do not vary per edge
        # inside a destination-centric loop; leave them to receiver-CSR hoisting
        # so they are hoisted completely outside the edge loop.
        if src_idx_step == dst_idx_s:
            continue
        region_steps.add(gather_step)

        # Require either a linear/gate stage, softmax, edge weight, or activation
        # (or direct gather->scatter) with all internal steps strictly private.
        if region_steps & claimed:
            continue
        internal_steps = region_steps - {anchor_step}
        if internal_steps & set(output_step_set):
            continue
        # Ensure no external step outside region_steps consumes any internal step.
        has_ext_use = False
        for s_int in internal_steps:
            for c in consumers[s_int]:
                if c not in region_steps:
                    has_ext_use = True
                    break
            if has_ext_use:
                break
        if has_ext_use:
            continue

        # Ensure input steps are not in region_steps (no cycle).
        dyn_inputs: list[int] = [src_feat_step, src_idx_step, dst_idx_s]
        if edge_weight_step is not None:
            dyn_inputs.append(edge_weight_step)
        if logit_step is not None:
            dyn_inputs.append(logit_step)
        if any(inp in region_steps for inp in dyn_inputs):
            continue
        if any(
            plan.steps[inp].virtual or is_immutable_static(inp) for inp in dyn_inputs
        ):
            continue
        if denom_scatter_step is not None and denom_scatter_step in output_step_set:
            continue

        match = CsrTileMatch(
            match_id=len(matches),
            anchor_step=anchor_step,
            scatter_step=sc_idx,
            gather_step=gather_step,
            src_feat_step=src_feat_step,
            src_idx_step=src_idx_step,
            dst_idx_step=dst_idx_s,
            in_dim=in_dim,
            out_dim=out_dim,
            row_sym=row_sym,
            edge_sym=edge_sym,
            weight_step=weight_step,
            bias_step=bias_step,
            activation=activation,
            gated=gated,
            edge_weight_step=edge_weight_step,
            logit_step=logit_step,
            num_heads=num_heads,
            softmax_eps=softmax_eps,
            absorbed_steps=frozenset(region_steps),
            input_steps=tuple(dict.fromkeys(dyn_inputs)),
        )
        matches.append(match)
        claimed.update(region_steps)
        all_absorbed.update(region_steps)
        hbm_keep.add(anchor_step)
        hbm_keep.update(dyn_inputs)
        if auto_csr_dst is None:
            auto_csr_dst = dst_idx_s

    return CsrTileMatchResult(
        matches=tuple(matches),
        absorbed_steps=frozenset(all_absorbed),
        hbm_keep=frozenset(hbm_keep),
        auto_csr_dst_idx_step=auto_csr_dst,
    )


def build_csr_tile_spec_from_match(
    match: CsrTileMatch,
    *,
    kernel_name: str,
) -> CsrTileLoopSpec:
    """Translate a matched :class:`CsrTileMatch` into a generic :class:`CsrTileLoopSpec`."""
    lg: LinearGateStage | None = None
    if match.weight_step is not None:
        lg = LinearGateStage(
            weight_buf="weight",
            bias_buf="bias" if match.bias_step is not None else None,
            in_dim=match.in_dim,
            out_dim=match.out_dim,
            activation=match.activation,
            gated=match.gated,
        )
    sm: OnlineSoftmaxStage | None = None
    if match.logit_step is not None:
        sm = OnlineSoftmaxStage(
            num_heads=match.num_heads,
            logit_expr=None,
            eps=match.softmax_eps,
        )
    return CsrTileLoopSpec(
        name=kernel_name,
        dtype="f32",
        in_dim=match.in_dim,
        out_dim=match.out_dim,
        n_nodes_sym="n_nodes",
        n_edges_sym="n_edges",
        idx_dtype="i64",
        row_ptr_dtype="i32",
        linear_gate_stage=lg,
        online_softmax_stage=sm,
        edge_weight_buf="edge_w" if match.edge_weight_step is not None else None,
        csr_valid_buf="csr_valid",
        activation=match.activation if lg is None else None,
        use_readonly_cache=True,
        doc=(
            f"CsrTileLoop match {match.match_id}: in={match.in_dim} out={match.out_dim} "
            f"gated={match.gated} softmax={match.logit_step is not None}"
        ),
    )


def _build_unsorted_fallback_kernel(
    match: CsrTileMatch,
    *,
    kernel_name: str,
) -> KernelFunc:
    """Build a verified ``low_ir`` unsorted fallback kernel triggered when ``*csr_valid == 0``."""
    dt = "f32"
    zero_f = Const(0.0, dt)
    params: list[KernelParam] = [
        BufferParam("out", dt, readonly=False),
        BufferParam("src_feat", dt, readonly=True),
        BufferParam("src_idx", "i64", readonly=True),
        BufferParam("dst_idx", "i64", readonly=True),
    ]
    if match.weight_step is not None:
        params.append(BufferParam("weight", dt, readonly=True))
        if match.bias_step is not None:
            params.append(BufferParam("bias", dt, readonly=True))
    if match.edge_weight_step is not None:
        params.append(BufferParam("edge_w", dt, readonly=True))
    if match.logit_step is not None:
        params.append(BufferParam("edge_logit", dt, readonly=True))
    params.append(BufferParam("csr_valid", "i32", readonly=True))
    params.append(ScalarParam("n_nodes", "i64"))
    params.append(ScalarParam("n_edges", "i64"))

    # Guard: run only when csr_valid == nullptr (caller forced fallback) or *csr_valid == 0.
    guard = IfStmt(
        cond=BinaryOp(
            "&&",
            UnaryOp("not", IsNull("csr_valid"), "bool"),
            BinaryOp(
                "!=", Load("csr_valid", Const(0, "i32"), "i32"), Const(0, "i32"), "bool"
            ),
            "bool",
        ),
        then_body=(ReturnStmt(),),
        uniform=True,
    )

    def _edge_channel_msg(e_v: Var, u_v: Var, c_v: Var) -> tuple[list[Stmt], Expr]:
        stmts: list[Stmt] = []
        if match.weight_step is not None:
            stmts.append(DeclVar("_fb_u", dt, zero_f))
            if match.gated:
                stmts.append(DeclVar("_fb_v", dt, zero_f))
            k_v = Var("_fb_k", "i64")
            w_stride = match.out_dim * (2 if match.gated else 1)
            x_e = Load(
                "src_feat",
                BinaryOp(
                    "+",
                    BinaryOp("*", u_v, Const(match.in_dim, "i64"), "i64"),
                    k_v,
                    "i64",
                ),
                dt,
                readonly_cache=True,
            )
            wu_e = Load(
                "weight",
                BinaryOp(
                    "+",
                    BinaryOp("*", k_v, Const(w_stride, "i64"), "i64"),
                    c_v,
                    "i64",
                ),
                dt,
                readonly_cache=True,
            )
            loop_body: list[Stmt] = [
                Let("_fb_x", dt, x_e),
                Assign(
                    "_fb_u",
                    BinaryOp(
                        "+",
                        BinaryOp("*", Var("_fb_x", dt), wu_e, dt),
                        Var("_fb_u", dt),
                        dt,
                    ),
                    "=",
                ),
            ]
            if match.gated:
                wv_e = Load(
                    "weight",
                    BinaryOp(
                        "+",
                        BinaryOp("*", k_v, Const(w_stride, "i64"), "i64"),
                        BinaryOp("+", Const(match.out_dim, "i64"), c_v, "i64"),
                        "i64",
                    ),
                    dt,
                    readonly_cache=True,
                )
                loop_body.append(
                    Assign(
                        "_fb_v",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("_fb_x", dt), wv_e, dt),
                            Var("_fb_v", dt),
                            dt,
                        ),
                        "=",
                    )
                )
            stmts.append(
                ForLoop(
                    var="_fb_k",
                    start=Const(0, "i64"),
                    stop=Const(match.in_dim, "i64"),
                    step=Const(1, "i64"),
                    var_dtype="i64",
                    body=tuple(loop_body),
                )
            )
            u_val: Expr = Var("_fb_u", dt)
            if match.bias_step is not None:
                u_val = BinaryOp(
                    "+", u_val, Load("bias", c_v, dt, readonly_cache=True), dt
                )
            if match.activation is not None and match.activation != "none":
                stmts.append(Let("_fb_up", dt, u_val))
                u_val = _apply_activation(Var("_fb_up", dt), match.activation, dt)
            if match.gated:
                v_val: Expr = Var("_fb_v", dt)
                if match.bias_step is not None:
                    v_val = BinaryOp(
                        "+",
                        v_val,
                        Load(
                            "bias",
                            BinaryOp("+", Const(match.out_dim, "i64"), c_v, "i64"),
                            dt,
                            readonly_cache=True,
                        ),
                        dt,
                    )
                msg_e: Expr = BinaryOp("*", u_val, v_val, dt)
            else:
                msg_e = u_val
        else:
            raw_e: Expr = Load(
                "src_feat",
                BinaryOp(
                    "+",
                    BinaryOp("*", u_v, Const(match.in_dim, "i64"), "i64"),
                    c_v,
                    "i64",
                ),
                dt,
                readonly_cache=True,
            )
            if match.activation is not None and match.activation != "none":
                stmts.append(Let("_fb_raw", dt, raw_e))
                msg_e = _apply_activation(Var("_fb_raw", dt), match.activation, dt)
            else:
                msg_e = raw_e

        if match.edge_weight_step is not None:
            msg_e = BinaryOp(
                "*", msg_e, Load("edge_w", e_v, dt, readonly_cache=True), dt
            )
        return stmts, msg_e

    if match.logit_step is None:
        # Edge-parallel atomicAdd fallback (caller pre-zeros out when *csr_valid == 0).
        gid_v = Var("_gid", "i64")
        e_v = Var("_e", "i64")
        c_v = Var("_c", "i64")
        u_v = Var("_u", "i64")
        d_v = Var("_d", "i64")
        msg_stmts, msg_e = _edge_channel_msg(e_v, u_v, c_v)
        body: tuple[Stmt, ...] = (
            guard,
            Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
            Let(
                "_total",
                "i64",
                BinaryOp(
                    "*", Var("n_edges", "i64"), Const(match.out_dim, "i64"), "i64"
                ),
            ),
            IfStmt(
                cond=BinaryOp("<", gid_v, Var("_total", "i64"), "bool"),
                then_body=(
                    Let(
                        "_e",
                        "i64",
                        BinaryOp("/", gid_v, Const(match.out_dim, "i64"), "i64"),
                    ),
                    Let(
                        "_c",
                        "i64",
                        BinaryOp("%", gid_v, Const(match.out_dim, "i64"), "i64"),
                    ),
                    Let("_u", "i64", Load("src_idx", e_v, "i64", readonly_cache=True)),
                    Let("_d", "i64", Load("dst_idx", e_v, "i64", readonly_cache=True)),
                    *msg_stmts,
                    AtomicAdd(
                        "out",
                        BinaryOp(
                            "+",
                            BinaryOp("*", d_v, Const(match.out_dim, "i64"), "i64"),
                            c_v,
                            "i64",
                        ),
                        msg_e,
                    ),
                ),
            ),
        )
    else:
        # Destination-parallel unsorted online softmax fallback (zero extra scratch).
        gid_v = Var("_gid", "i64")
        dst_v = Var("_dst", "i64")
        c_v = Var("_c", "i64")
        e_v = Var("_e", "i64")
        u_v = Var("_u", "i64")
        head_dim = match.out_dim // match.num_heads
        msg_stmts, msg_e = _edge_channel_msg(e_v, u_v, c_v)
        logit_e = (
            Load("edge_logit", e_v, dt, readonly_cache=True)
            if match.num_heads == 1
            else Load(
                "edge_logit",
                BinaryOp(
                    "+",
                    BinaryOp("*", e_v, Const(match.num_heads, "i64"), "i64"),
                    BinaryOp("/", c_v, Const(head_dim, "i64"), "i64"),
                    "i64",
                ),
                dt,
                readonly_cache=True,
            )
        )
        m_v = Var("_m", dt)
        l_v = Var("_l", dt)
        o_v = Var("_o", dt)
        m_new_v = Var("_mn", dt)
        a_v = Var("_a", dt)
        b_v = Var("_b", dt)
        body = (
            guard,
            Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
            Let(
                "_total",
                "i64",
                BinaryOp(
                    "*", Var("n_nodes", "i64"), Const(match.out_dim, "i64"), "i64"
                ),
            ),
            IfStmt(
                cond=BinaryOp("<", gid_v, Var("_total", "i64"), "bool"),
                then_body=(
                    Let(
                        "_dst",
                        "i64",
                        BinaryOp("/", gid_v, Const(match.out_dim, "i64"), "i64"),
                    ),
                    Let(
                        "_c",
                        "i64",
                        BinaryOp("%", gid_v, Const(match.out_dim, "i64"), "i64"),
                    ),
                    DeclVar("_m", dt, Const(-1e30, dt)),
                    DeclVar("_l", dt, zero_f),
                    DeclVar("_o", dt, zero_f),
                    ForLoop(
                        var="_e",
                        start=Const(0, "i64"),
                        stop=Var("n_edges", "i64"),
                        step=Const(1, "i64"),
                        var_dtype="i64",
                        body=(
                            IfStmt(
                                cond=BinaryOp(
                                    "==",
                                    Load("dst_idx", e_v, "i64", readonly_cache=True),
                                    dst_v,
                                    "bool",
                                ),
                                then_body=(
                                    Let(
                                        "_u",
                                        "i64",
                                        Load(
                                            "src_idx", e_v, "i64", readonly_cache=True
                                        ),
                                    ),
                                    *msg_stmts,
                                    Let("_s", dt, logit_e),
                                    Let(
                                        "_mn",
                                        dt,
                                        MathCall("max", (m_v, Var("_s", dt)), dt),
                                    ),
                                    Let(
                                        "_a",
                                        dt,
                                        SelectOp(
                                            BinaryOp(">", l_v, zero_f, "bool"),
                                            MathCall(
                                                "exp",
                                                (BinaryOp("-", m_v, m_new_v, dt),),
                                                dt,
                                            ),
                                            zero_f,
                                            dt,
                                        ),
                                    ),
                                    Let(
                                        "_b",
                                        dt,
                                        MathCall(
                                            "exp",
                                            (
                                                BinaryOp(
                                                    "-", Var("_s", dt), m_new_v, dt
                                                ),
                                            ),
                                            dt,
                                        ),
                                    ),
                                    Assign(
                                        "_l",
                                        BinaryOp(
                                            "+", BinaryOp("*", l_v, a_v, dt), b_v, dt
                                        ),
                                    ),
                                    Assign(
                                        "_o",
                                        BinaryOp(
                                            "+",
                                            BinaryOp("*", o_v, a_v, dt),
                                            BinaryOp("*", b_v, msg_e, dt),
                                            dt,
                                        ),
                                    ),
                                    Assign("_m", m_new_v),
                                ),
                            ),
                        ),
                    ),
                    Store(
                        "out",
                        gid_v,
                        SelectOp(
                            BinaryOp(">", l_v, zero_f, "bool"),
                            BinaryOp(
                                "/",
                                o_v,
                                BinaryOp("+", l_v, Const(match.softmax_eps, dt), dt),
                                dt,
                            ),
                            zero_f,
                            dt,
                        ),
                    ),
                ),
            ),
        )

    kern = KernelFunc(
        name=kernel_name,
        params=tuple(params),
        body=body,
        launch_bounds=(256, 2),
        workgroup_size=(256, 1, 1),
        doc=f"Unsorted csr_valid==0 fallback for CsrTileLoop match {match.match_id}",
    )
    verify_kernel(kern)
    kern, _ = optimize_kernel(kern)
    verify_kernel(kern)
    return kern


def _build_guarded_zero_kernel(
    *,
    kernel_name: str,
) -> KernelFunc:
    """Zero ``out[0..total)`` only when ``csr_valid == nullptr || *csr_valid == 0``."""
    gid_v = Var("_gid", "i64")
    kern = KernelFunc(
        name=kernel_name,
        params=(
            BufferParam("out", "f32", readonly=False),
            BufferParam("csr_valid", "i32", readonly=True),
            ScalarParam("total", "i64"),
        ),
        body=(
            IfStmt(
                cond=BinaryOp(
                    "&&",
                    UnaryOp("not", IsNull("csr_valid"), "bool"),
                    BinaryOp(
                        "!=",
                        Load("csr_valid", Const(0, "i32"), "i32"),
                        Const(0, "i32"),
                        "bool",
                    ),
                    "bool",
                ),
                then_body=(ReturnStmt(),),
                uniform=True,
            ),
            Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
            IfStmt(
                cond=BinaryOp("<", gid_v, Var("total", "i64"), "bool"),
                then_body=(Store("out", gid_v, Const(0.0, "f32")),),
            ),
        ),
        launch_bounds=(256, 2),
        workgroup_size=(256, 1, 1),
        doc="Guarded zero-init for unsorted csr_valid==0 atomic fallback.",
    )
    verify_kernel(kern)
    kern, _ = optimize_kernel(kern)
    verify_kernel(kern)
    return kern


def emit_csr_tile_kernel_and_launch(
    match: CsrTileMatch,
    *,
    prefix: str,
    sym_n_id: int,
    sym_e_id: int,
    out_slot: int,
    src_feat_slot: int,
    src_idx_slot: int,
    dst_idx_slot: int,
    weight_static_off: int | None,
    bias_static_off: int | None,
    edge_weight_slot: int | None,
    logit_slot: int | None,
    can_use_auto_csr: bool,
    target_sm_major: int = 12,
    target_sm_minor: int = 0,
) -> tuple[str, str, CsrTileSchedule, str]:
    """Emit verified ``low_ir`` CUDA kernels + host launch snippet for ``match``.

    Returns ``(kernel_defs_src, launch_stmt_src, chosen_schedule, fast_kernel_name)``.
    """
    target = TargetProfile.from_name(f"sm_{target_sm_major}{target_sm_minor}")
    fast_kname = f"{prefix}csr_tile_m{match.match_id}"
    fb_kname = f"{prefix}csr_tile_fb_m{match.match_id}"
    zero_kname = f"{prefix}csr_tile_zero_m{match.match_id}"
    spec = build_csr_tile_spec_from_match(match, kernel_name=fast_kname)
    sched = enumerate_csr_tile_schedules(spec, target)[0][0]
    fast_kernel = build_csr_tile_kernel(
        spec, sched, target=target, verify=True, optimize=True
    )
    fb_kernel = _build_unsorted_fallback_kernel(match, kernel_name=fb_kname)

    kdef_parts = [
        emit_cuda_kernel(fast_kernel, static_linkage=True),
        emit_cuda_kernel(fb_kernel, static_linkage=True),
    ]
    if match.logit_step is None:
        zero_kernel = _build_guarded_zero_kernel(kernel_name=zero_kname)
        kdef_parts.append(emit_cuda_kernel(zero_kernel, static_linkage=True))
    kdefs = "\n\n".join(kdef_parts)

    # Assemble typed kernel argument expressions matching exact param order.
    fast_args: list[str] = [
        f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}])",
        f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{src_feat_slot}])",
        "d_rptr",
        f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{src_idx_slot}])",
    ]
    fb_args: list[str] = [
        f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}])",
        f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{src_feat_slot}])",
        f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{src_idx_slot}])",
        f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dst_idx_slot}])",
    ]
    if weight_static_off is not None:
        w_arg = f"reinterpret_cast<const float*>(ctx->static_arena + {weight_static_off}ULL)"
        fast_args.append(w_arg)
        fb_args.append(w_arg)
        if bias_static_off is not None:
            b_arg = f"reinterpret_cast<const float*>(ctx->static_arena + {bias_static_off}ULL)"
            fast_args.append(b_arg)
            fb_args.append(b_arg)
    if edge_weight_slot is not None:
        ew_arg = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{edge_weight_slot}])"
        fast_args.append(ew_arg)
        fb_args.append(ew_arg)
    if logit_slot is not None:
        lg_arg = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{logit_slot}])"
        fast_args.append(lg_arg)
        fb_args.append(lg_arg)
    fast_args.extend(["d_rval", "n_nodes", "n_edges"])
    fb_args.extend(["d_rval", "n_nodes", "n_edges"])

    threads = sched.threads_per_block
    fb_total_expr = (
        f"n_edges * {match.out_dim}LL"
        if match.logit_step is None
        else f"n_nodes * {match.out_dim}LL"
    )
    pre_zero_fb = (
        f"      cudaMemsetAsync(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}], 0, "
        f"static_cast<size_t>(n_nodes) * {match.out_dim}ULL * sizeof(float), stream);\n"
        if match.logit_step is None
        else ""
    )

    if can_use_auto_csr:
        csr_sel = (
            "    const bool use_ext_csr = (ctx->csr.d_row_ptr != nullptr && ctx->csr.n_nodes == n_nodes);\n"
            "    const int32_t* d_rptr = use_ext_csr ? ctx->csr.d_row_ptr"
            " : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset + 256ULL);\n"
            "    const int32_t* d_rval = use_ext_csr ? nullptr"
            " : reinterpret_cast<const int32_t*>(ctx->dynamic_arena + ctx->auto_csr_offset);\n"
            "    const bool csr_ready = (use_ext_csr || ctx->auto_csr_offset != 0ULL);\n"
        )
    else:
        csr_sel = (
            "    const int32_t* d_rptr = nullptr;\n"
            "    const int32_t* d_rval = nullptr;\n"
            "    const bool csr_ready = false;\n"
        )

    guarded_zero_stmt = (
        f"        const int64_t _z_tot = n_nodes * {match.out_dim}LL;\n"
        f"        if (_z_tot > 0) {{\n"
        f"          {zero_kname}<<<static_cast<unsigned int>((_z_tot + 255LL) / 256LL), 256u, 0, stream>>>("
        f"reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}]), d_rval, _z_tot);\n"
        f"        }}"
        if match.logit_step is None
        else "        // softmax fallback overwrites all out elements"
    )

    launch_lines = [
        "  {",
        f"    const int64_t n_nodes = ctx->sym_extents[{sym_n_id}];",
        f"    const int64_t n_edges = ctx->sym_extents[{sym_e_id}];",
        csr_sel.rstrip("\n"),
        "    if (csr_ready && n_nodes > 0) {",
        f"      const dim3 _grid(static_cast<unsigned int>((n_nodes + {sched.warps - 1}LL) / {sched.warps}LL), {sched.split_out_blocks}u, 1u);",
        f"      {fast_kname}<<<_grid, {threads}u, 0, stream>>>({', '.join(fast_args)});",
        "      if (d_rval != nullptr) {",
        guarded_zero_stmt,
        f"        const int64_t _fb_tot = {fb_total_expr};",
        "        if (_fb_tot > 0) {",
        f"          {fb_kname}<<<static_cast<unsigned int>((_fb_tot + 255LL) / 256LL), 256u, 0, stream>>>({', '.join(fb_args)});",
        "        }",
        "      }",
        "    } else if (n_nodes > 0) {",
        pre_zero_fb.rstrip("\n")
        if pre_zero_fb
        else "      // softmax fallback overwrites all out elements",
        f"      const int64_t _fb_tot = {fb_total_expr};",
        "      if (_fb_tot > 0) {",
        f"        {fb_kname}<<<static_cast<unsigned int>((_fb_tot + 255LL) / 256LL), 256u, 0, stream>>>({', '.join(fb_args)});",
        "      }",
        "    }",
        "  }",
    ]
    return kdefs, "\n".join(launch_lines), sched, fast_kname


__all__ = [
    "CsrTileMatch",
    "CsrTileMatchResult",
    "build_csr_tile_spec_from_match",
    "emit_csr_tile_kernel_and_launch",
    "match_csr_tile_loops",
]
