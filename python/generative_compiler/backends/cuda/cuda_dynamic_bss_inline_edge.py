"""Zero-edge-HBM inline-edge fusion for generic ``BilinearSplineScatter`` (BSS) regions.

When a single-hop MLIP (such as GPUMD NEP4/NEP89, classic DeePMD SeA, or any
custom Array-API descriptor potential) has a single ``BilinearSplineScatter``
region whose forward inputs ``(x[e], B[e, M])`` and backward consumer
``(dx[e], dB[e, M]) -> edge_grad[e, 3]`` consist exclusively of pure per-edge
scalar TensorIR operations over ``(edge_vec, dst_type_e, src_type_e)``, this
pass absorbs the *entire* ``E``-axis forward and backward subgraph directly
into two sub-warp edge-batched CSR kernels:

1. ``bss_0_inline_fwd_csr``: loads ``d_x4[i]`` and coalesced ``d_col_idx[e]``
   / ``d_x4[j]``, evaluates ``(x, B[0..M-1])`` in registers across ``kSubW``
   parallel edges, performs L2-cached coalesced ``float4`` cubic-spline loads,
   and accumulates ``Acc[i, M, C]`` directly in registers with zero ``E``-axis
   HBM buffers.
2. ``bss_0_inline_bwd_csr``: loads ``dAcc[i, M, C]`` once into registers,
   computes ``(dx, dB[0..M-1])`` via sub-warp shuffle reductions, runs the
   inlined TensorIR reverse-mode AD ``edge_bwd`` across ``kSubW`` parallel
   edges, and scatters forces ``F_i / F_j`` and virial directly into
   ``ctx->csr.d_f_f32`` / ``ctx->csr.d_virial6``.

Because zero ``E``-axis dynamic slots remain, the host bridge activates
``csr_edge_fused = True`` (zero ``fill_generic_edges`` / ``scatter_edge_grad``,
topology reuse on ``ago > 0``, and persistent whole-step CUDA Graph replay).
In addition, compile-time inspection of the spline table automatically detects
per-degree cutoff radii (e.g., ``rc_angular = 5 Å < rc_radial = 6 Å`` in
NEP89) and zero-padded channels so radial-only edges skip angular basis and
backward derivative computation automatically without model-specific code.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from ...ir.dynamic_symbolic import SymDim
from ._edge_demat_common import (
    _PURE_EDGE_OPS,
    _SCALAR_VIEW_OPS,
    _STATIC_VIEW_OPS,  # noqa: F401
    _UNARY_MATH_FN_MAP,
    _dtype_to_ctype,
    _dtype_zero_lit,
    _f32_lit,
    _f64_lit,
    _is_e_step,
    _is_static_step,
    _ravel,
    _resolve_static_offset,
    _resolve_static_step_exprs,
    _resolve_static_view_flat_index,
    _resolve_static_view_root,  # noqa: F401
    _scalar_step_shape_1,
    _tail_shape,  # noqa: F401
    _uniform_val_to_float,
    _unravel,
    build_static_select_row_expr,
    emit_binary_cmp_or_minmax_op,
    emit_bucket_sum_terms,
    emit_bwd_host_launch,
    emit_bwd_subwarp_force_virial_epilogue,
    emit_divide_op,
    emit_edge_force_and_virial_accum,
    emit_fwd_host_launch,
    emit_mul_elem,
    emit_unary_elem_op,
    emit_view_remap,
    find_csr_edge_inputs,
    find_unique_edge_grad_output,
    format_add_term,
    parse_static_weight_einsum,
    trace_view_elem_source,
    validate_edge_axis_structural_op,
)

if typing.TYPE_CHECKING:
    import numpy as np  # noqa: TID251

    from .cuda_dynamic_bilinear_scatter import BilinearSplineScatterMatch


@dataclass(frozen=True)
class BssInlineEdgeMatch:
    """Zero-edge-HBM inline-edge fusion plan wrapping a single BSS region."""

    bss: BilinearSplineScatterMatch
    edge_vec_step: int
    dst_type_e_step: int | None
    src_type_e_step: int | None
    edge_grad_step: int
    fwd_edge_steps: tuple[int, ...]
    bwd_edge_steps: tuple[int, ...]
    all_absorbed_e_steps: frozenset[int]
    active_c_by_l: tuple[int, ...]
    r_cut_max: float
    r_cut_ang: float
    b0_is_one: bool
    x_is_r_plus_const: bool
    x_eps: float


def _is_n_step(sh: tuple[SymDim, ...], row_sym: str = "N") -> bool:
    return any(d.sym == row_sym for d in sh)


def _extract_static_array(
    plan: typing.Any,
    step_idx: int,
    weight_feeds: typing.Mapping[str, typing.Any],
) -> np.ndarray | None:
    try:
        import numpy as np  # noqa: TID251
    except ImportError:
        return None

    node = plan.steps[step_idx].node
    if node.op == "constant":
        vals = node.attrs.get("values")
        if vals is None:
            return None
        arr = np.array([float(Fraction(*v)) for v in vals], dtype=np.float64)
        return arr.reshape(node.spec.shape)
    if node.op == "input":
        name = node.attrs.get("name")
        if name in weight_feeds:
            return np.asarray(weight_feeds[name], dtype=np.float64)
    return None


def _analyze_x_and_spline_cutoffs(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    bss: BilinearSplineScatterMatch,
    *,
    edge_vec_step: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    weight_feeds: typing.Mapping[str, typing.Any],
) -> tuple[tuple[int, ...], float, float, bool, float]:
    """Inspect spline weights and ``x_step`` to find active channels and per-degree cutoffs.

    Returns ``(active_c_by_l, r_cut_max, r_cut_ang, x_is_r_plus_const, x_eps)``.
    """
    try:
        import numpy as np  # noqa: TID251
    except ImportError:
        return (tuple([bss.n_c] * bss.n_l), 1e6, 1e6, False, 1e-12)

    n_l, n_c = bss.n_l, bss.n_c
    coeffs = _extract_static_array(plan, bss.coeffs_step, weight_feeds)
    active_c = [n_c] * n_l
    if coeffs is not None and coeffs.shape == (bss.n_intervals, n_l * n_c, 4):
        for l_i in range(n_l):
            c_blk = coeffs[:, l_i * n_c : (l_i + 1) * n_c, :]
            nz_c = [c for c in range(n_c) if bool(np.any(c_blk[:, c, :] != 0.0))]
            active_c[l_i] = (max(nz_c) + 1) if nz_c else 0

    # Check if x_step is strictly sqrt(sum(edge_vec^2) + eps) + sum(static_table[ti/tj]).
    x_is_r_plus_const = False
    x_eps = 1e-12
    offset_tables: list[np.ndarray] = []

    def _unwrap_scalar(s: int) -> int:
        while plan.steps[s].node.op in ("reshape", "broadcast"):
            if len(plan.steps[s].inputs) != 1:
                break
            s = plan.steps[s].inputs[0]
        return s

    def _match_r_expr(s: int) -> tuple[bool, float]:
        s = _unwrap_scalar(s)
        st = plan.steps[s]
        if st.node.op != "sqrt" or len(st.inputs) != 1:
            return False, 0.0
        arg = _unwrap_scalar(st.inputs[0])
        arg_st = plan.steps[arg]
        eps_val = 0.0
        r2_s = arg
        if arg_st.node.op == "add" and len(arg_st.inputs) == 2:
            c0, c1 = arg_st.node.attrs["coefficients"]
            if c0 == (1, 1) and c1 == (1, 1):
                a0, a1 = (
                    _unwrap_scalar(arg_st.inputs[0]),
                    _unwrap_scalar(arg_st.inputs[1]),
                )
                arr0 = _extract_static_array(plan, a0, weight_feeds)
                arr1 = _extract_static_array(plan, a1, weight_feeds)
                if arr0 is not None and arr0.size == 1:
                    eps_val = float(arr0.reshape(-1)[0])
                    r2_s = a1
                elif arr1 is not None and arr1.size == 1:
                    eps_val = float(arr1.reshape(-1)[0])
                    r2_s = a0
        if eps_val < 0.0:
            return False, 0.0
        r2_st = plan.steps[r2_s]
        if r2_st.node.op != "reduce" or len(r2_st.inputs) != 1:
            return False, 0.0
        mul_s = _unwrap_scalar(r2_st.inputs[0])
        mul_st = plan.steps[mul_s]
        if (
            mul_st.node.op == "multiply"
            and len(mul_st.inputs) == 2
            and _unwrap_scalar(mul_st.inputs[0]) == edge_vec_step
            and _unwrap_scalar(mul_st.inputs[1]) == edge_vec_step
        ):
            return True, eps_val
        return False, 0.0

    # Flatten additive terms of x_step.
    add_terms: list[int] = []
    stack_x = [bss.x_step]
    add_ok = True
    while stack_x:
        cur = _unwrap_scalar(stack_x.pop())
        st = plan.steps[cur]
        if st.node.op == "add":
            if not all(cf == (1, 1) for cf in st.node.attrs["coefficients"]):
                add_ok = False
                break
            stack_x.extend(st.inputs)
        else:
            add_terms.append(cur)

    if add_ok and add_terms:
        r_matches = 0
        other_ok = True
        for term in add_terms:
            ok_r, eps_v = _match_r_expr(term)
            if ok_r:
                r_matches += 1
                x_eps = eps_v
                continue
            st_t = plan.steps[term]
            if (
                st_t.node.op == "runtime_indexed_select"
                and tuple(st_t.node.attrs.get("axes", ())) == (0,)
                and len(st_t.inputs) == 2
                and st_t.inputs[1] in (dst_type_e_step, src_type_e_step)
            ):
                tab = _extract_static_array(plan, st_t.inputs[0], weight_feeds)
                if tab is not None and tab.ndim == 1:
                    offset_tables.append(tab)
                    continue
            other_ok = False
            break
        if r_matches == 1 and other_ok:
            x_is_r_plus_const = True

    # Default cutoffs: huge unless proven tighter from the spline table.
    r_cut_max = 1e6
    r_cut_ang = 1e6
    if (
        x_is_r_plus_const
        and coeffs is not None
        and coeffs.shape == (bss.n_intervals, n_l * n_c, 4)
    ):
        base_vals: list[float] = [0.0]
        for tab in offset_tables:
            base_vals = [b + float(v) for b in base_vals for v in tab]
        base_indices = sorted(
            {round((bv - bss.lower) * bss.inv_step) for bv in base_vals}
        )
        if base_indices and base_indices[0] >= 0:
            max_local_l = [-1] * n_l
            unbounded_l = [False] * n_l
            for k_bi, bi in enumerate(base_indices):
                hi = (
                    base_indices[k_bi + 1]
                    if k_bi + 1 < len(base_indices)
                    else bss.n_intervals
                )
                hi = min(bss.n_intervals, hi)
                if hi <= bi:
                    unbounded_l = [True] * n_l
                    break
                for l_i in range(n_l):
                    blk = coeffs[bi:hi, l_i * n_c : (l_i + 1) * n_c, :]
                    # Verify right-boundary clamped value eval_cubic(coeffs[-1], dt=1.0) vanishes.
                    end_vals = blk[-1].sum(axis=-1)
                    if bool(np.any(end_vals != 0.0)):
                        unbounded_l[l_i] = True
                        continue
                    nz_rows = np.flatnonzero(np.any(blk != 0.0, axis=(1, 2)))
                    if nz_rows.size > 0:
                        max_local_l[l_i] = max(max_local_l[l_i], int(nz_rows[-1]))
            step_h = 1.0 / bss.inv_step
            # Add +1 spline interval safety margin so boundary derivatives are exact.
            cut_l = [
                1e6
                if unbounded_l[l_i]
                else (
                    ((max_local_l[l_i] + 2) * step_h) if max_local_l[l_i] >= 0 else 0.0
                )
                for l_i in range(n_l)
            ]
            if max(cut_l) > 0.0:
                r_cut_max = max(cut_l)
                r_cut_ang = max(cut_l[1:]) if n_l > 1 else r_cut_max

    return (
        tuple(active_c),
        float(r_cut_max),
        float(r_cut_ang),
        x_is_r_plus_const,
        float(x_eps),
    )


def match_bss_inline_edge_csr(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    bss: BilinearSplineScatterMatch,
    *,
    weight_feeds: typing.Mapping[str, typing.Any],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    edge_sym: str = "E",
) -> BssInlineEdgeMatch | None:
    """Check whether a single BSS region can absorb the entire ``E``-axis graph."""
    if (
        bss.dtype != "float32"
        or bss.dacc_layout != "contiguous"
        or bss.h_table_step is not None
        or not bss.dst_idx_is_csr_input
        or bss.dx_step is None
        or bss.db_step is None
    ):
        return None

    # Locate E-axis inputs and verify no unexpected E-axis inputs exist.
    found_inputs = find_csr_edge_inputs(
        plan,
        sym_shapes,
        edge_sym=edge_sym,
        canonical_dst_idx_step=bss.dst_idx_step,
        require_dst_idx=False,
    )
    if found_inputs is None:
        return None
    edge_vec_step, _dst_idx_s, dst_type_e_step, src_type_e_step, allowed_e_inputs = (
        found_inputs
    )

    # Locate the unique E-axis output: edge_grad of shape (E, 3) float32.
    edge_grad_step = find_unique_edge_grad_output(plan, sym_shapes, edge_sym=edge_sym)
    if edge_grad_step is None:
        return None

    # Build consumer map.
    consumers: list[set[int]] = [set() for _ in range(len(plan.steps))]
    for idx, st in enumerate(plan.steps):
        for ch in st.inputs:
            consumers[ch].add(idx)

    # Validate every E-axis step outside the BSS internal core.
    bss_core = set(bss.absorbed_steps) | {bss.dx_step, bss.db_step}
    max_edge_width = (
        max(32, bss.n_m) if (bss.n_m <= 256 and bss.n_m * bss.n_c <= 512) else 32
    )

    def _validate_edge_step(s: int) -> bool:
        sh = sym_shapes[s]
        if (
            not sh
            or sh[0] != SymDim(edge_sym, 1)
            or any(d.sym is not None for d in sh[1:])
        ):
            return False
        if prod(int(d.factor) for d in sh[1:]) > max_edge_width:
            return False
        st = plan.steps[s]
        op = st.node.op
        if op not in _PURE_EDGE_OPS:
            return False
        if st.node.spec.dtype != "float32":
            return False
        if op == "runtime_indexed_select":
            if tuple(st.node.attrs.get("axes", ())) != (0,) or len(st.inputs) != 2:
                return False
            tab_s, idx_s = st.inputs
            if not _is_static_step(sym_shapes[tab_s]):
                return False
            if tab_s not in static_offsets and tab_s not in uniform_constants:
                return False
            if idx_s not in (dst_type_e_step, src_type_e_step):
                return False
        return validate_edge_axis_structural_op(plan, st)

    # Walk forward edge subgraph from {bss.x_step, bss.b_step}.
    fwd_set: set[int] = set()
    stack = [bss.x_step, bss.b_step]
    while stack:
        cur = stack.pop()
        if (
            cur in fwd_set
            or cur in allowed_e_inputs
            or _is_static_step(sym_shapes[cur])
        ):
            continue
        if not _validate_edge_step(cur):
            return None
        fwd_set.add(cur)
        for ch in plan.steps[cur].inputs:
            if _is_n_step(sym_shapes[ch]):
                return None
            stack.append(ch)

    # Walk backward edge subgraph from edge_grad_step (stopping at dx_step, db_step, inputs, statics).
    bwd_set: set[int] = set()
    stack = [edge_grad_step]
    bwd_stops = allowed_e_inputs | {bss.dx_step, bss.db_step}
    while stack:
        cur = stack.pop()
        if cur in bwd_set or cur in bwd_stops or _is_static_step(sym_shapes[cur]):
            continue
        if not _validate_edge_step(cur):
            return None
        bwd_set.add(cur)
        for ch in plan.steps[cur].inputs:
            if _is_n_step(sym_shapes[ch]):
                return None
            stack.append(ch)

    # Global E-axis closure: EVERY non-virtual E-axis step in plan must belong to
    # allowed_e_inputs | bss_core | fwd_set | bwd_set (and any remaining virtual
    # E-axis views such as broadcast(B) must only be consumed inside that set),
    # and ONLY bss.fwd_scatter_step (and edge_grad_step as output) may bridge out!
    all_e_accounted = allowed_e_inputs | bss_core | fwd_set | bwd_set
    # Fixed-point collect any virtual E-axis views consumed strictly inside the set.
    extra_virt_e: set[int] = set()
    changed = True
    while changed:
        changed = False
        for s, sh in enumerate(sym_shapes):
            if (
                _is_e_step(sh, edge_sym)
                and s not in all_e_accounted
                and s not in extra_virt_e
                and plan.steps[s].virtual
                and consumers[s].issubset(all_e_accounted | extra_virt_e)
            ):
                extra_virt_e.add(s)
                changed = True
    all_e_accounted |= extra_virt_e

    for s, sh in enumerate(sym_shapes):
        if not _is_e_step(sh, edge_sym):
            continue
        if s not in all_e_accounted:
            return None
        for c_s in consumers[s]:
            if c_s == bss.fwd_scatter_step:
                continue
            if c_s not in all_e_accounted:
                return None

    # Topological safety: edge_grad_step must come after bss.dacc_step.
    if bss.dacc_step >= edge_grad_step:
        return None

    # Check if B[0] is literally constant 1.0 (e.g. pow(..., 0) or 0*x + 1).
    b0_is_one = False
    try:
        _chk_stmts, exprs_chk = _emit_scalar_edge_subgraph(
            plan,
            sym_shapes,
            tuple(sorted(fwd_set)),
            edge_vec_step=edge_vec_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            extra_inputs={},
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            var_prefix="chk",
        )
        # Dry-run backward edge emission so any unsupported static/op fails closed here.
        _emit_scalar_edge_subgraph(
            plan,
            sym_shapes,
            tuple(sorted(bwd_set)),
            edge_vec_step=edge_vec_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            extra_inputs={
                bss.dx_step: ["g_x_in"],
                bss.db_step: [f"g_b_in[{k}]" for k in range(bss.n_m)],
            },
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            var_prefix="chkb",
        )
        b0_e = exprs_chk[bss.b_step][0]
        if b0_e == "1.0f":
            b0_is_one = True
        else:
            # Also detect constant-1 via TensorIR step definition (e.g. 0 * x + 1).
            b0_s = bss.b_step
            if plan.steps[b0_s].node.op == "concat" and plan.steps[b0_s].inputs:
                c0 = plan.steps[b0_s].inputs[0]
                while plan.steps[c0].node.op in ("reshape", "broadcast"):
                    c0 = plan.steps[c0].inputs[0]
                st0 = plan.steps[c0]
                if st0.node.op == "power" and st0.node.attrs.get("exponent") == (0, 1):
                    b0_is_one = True
                elif st0.node.op == "add" and len(st0.inputs) == 2:
                    # e.g. x * 0 + 1 (require +1 coefficient on the constant-1 operand)
                    add_coeffs = st0.node.attrs.get("coefficients", ())
                    arrs = [
                        _extract_static_array(plan, ch, weight_feeds)
                        for ch in st0.inputs
                    ]
                    for ch_i, arr in enumerate(arrs):
                        other = st0.inputs[1 - ch_i]
                        if (
                            len(add_coeffs) == 2
                            and add_coeffs[ch_i] == (1, 1)
                            and arr is not None
                            and bool((arr == 1.0).all())
                            and other in uniform_constants
                            and _uniform_val_to_float(uniform_constants[other]) == 0.0
                        ):
                            b0_is_one = True
                elif (
                    c0 in uniform_constants
                    and _uniform_val_to_float(uniform_constants[c0]) == 1.0
                ):
                    b0_is_one = True
    except (KeyError, ValueError, TypeError, IndexError):
        return None

    active_c_by_l, r_cut_max, r_cut_ang, x_is_r_plus_const, x_eps = (
        _analyze_x_and_spline_cutoffs(
            plan,
            sym_shapes,
            bss,
            edge_vec_step=edge_vec_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            weight_feeds=weight_feeds,
        )
    )

    all_absorbed = frozenset(
        (fwd_set | bwd_set | bss_core | extra_virt_e) - allowed_e_inputs
    )
    return BssInlineEdgeMatch(
        bss=bss,
        edge_vec_step=edge_vec_step,
        dst_type_e_step=dst_type_e_step,
        src_type_e_step=src_type_e_step,
        edge_grad_step=edge_grad_step,
        fwd_edge_steps=tuple(sorted(fwd_set)),
        bwd_edge_steps=tuple(sorted(bwd_set)),
        all_absorbed_e_steps=all_absorbed,
        active_c_by_l=active_c_by_l,
        r_cut_max=r_cut_max,
        r_cut_ang=r_cut_ang,
        b0_is_one=b0_is_one,
        x_is_r_plus_const=x_is_r_plus_const,
        x_eps=x_eps,
    )


def _compute_scalar_live_elements(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    steps_topo: tuple[int, ...],
    required_steps: typing.Sequence[int],
    external_steps: frozenset[int],
) -> tuple[dict[int, set[int]], dict[tuple[int, int], int]]:
    """Compute exact backward element-level liveness and per-element use counts.

    Returns ``(live_elems, elem_uses)`` where ``live_elems[s]`` is the set of
    flat element indices of step ``s`` that contribute to ``required_steps``,
    and ``elem_uses[(s, k)]`` counts how many live consumer elements read
    ``(s, k)`` (transparently accounting for view-op forwarding and multi-output
    contractions).
    """
    topo_set = set(steps_topo)
    live_elems: dict[int, set[int]] = {}
    elem_uses: dict[tuple[int, int], int] = {}

    def _mark(step_id: int, idx: int, weight: int = 1) -> None:
        if step_id not in topo_set or step_id in external_steps:
            return
        s_set = live_elems.get(step_id)
        if s_set is None:
            s_set = set()
            live_elems[step_id] = s_set
        s_set.add(idx)
        key = (step_id, idx)
        elem_uses[key] = elem_uses.get(key, 0) + weight

    for r in required_steps:
        r_w = int(prod(_scalar_step_shape_1(sym_shapes, r)))
        for k in range(r_w):
            _mark(r, k, 1)

    for s in reversed(steps_topo):
        if s in external_steps:
            continue
        needed = live_elems.get(s)
        if not needed:
            continue
        st = plan.steps[s]
        node = st.node
        op = node.op
        a = node.attrs
        out_sh = _scalar_step_shape_1(sym_shapes, s)

        if op in _SCALAR_VIEW_OPS:
            for k in needed:
                src = trace_view_elem_source(plan, sym_shapes, s, k)
                if src is not None:
                    _mark(src[0], src[1], elem_uses.get((s, k), 1))
        elif op == "scatter_add":
            ch = st.inputs[0]
            ch_sh = _scalar_step_shape_1(sym_shapes, ch)
            ax_s = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            ch_w = int(prod(ch_sh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_sh)
                oc = list(cc)
                oc[ax_s] = positions[cc[ax_s]]
                ok = _ravel(oc, out_sh)
                if ok in needed:
                    _mark(ch, ck, 1)
        elif op == "reduce":
            ch = st.inputs[0]
            ch_sh = _scalar_step_shape_1(sym_shapes, ch)
            red_axes = {int(ax) for ax in a["axes"]}
            ch_w = int(prod(ch_sh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_sh)
                oc = [cc[ax] for ax in range(len(ch_sh)) if ax not in red_axes]
                ok = _ravel(oc, out_sh)
                if ok in needed:
                    _mark(ch, ck, 1)
        elif op == "einsum":
            in0_s, in1_s = st.inputs
            e_in_s = in0_s if not _is_static_step(sym_shapes[in0_s]) else in1_s
            k_dim = int(prod(_scalar_step_shape_1(sym_shapes, e_in_s)))
            m_dim = int(prod(out_sh))
            # If this einsum can be outer-k streamed (m_dim <= 16 < k_dim), each
            # input element is read once; otherwise each input feeds len(needed)
            # outputs so keep input elements materialized.
            in_weight = 1 if (m_dim <= 16 < k_dim) else max(2, len(needed))
            for kk in range(k_dim):
                _mark(e_in_s, kk, in_weight)
        elif op == "runtime_indexed_select":
            for ix in st.inputs[1:]:
                _mark(ix, 0, len(needed))
        elif op == "cubic_spline_1d":
            _mark(st.inputs[0], 0, len(needed))
        else:
            # Elementwise ops (add, multiply, divide, unary, compare, where, cast, etc.).
            for ch in st.inputs:
                for k in needed:
                    _mark(ch, k, 1)

    return live_elems, elem_uses


def _schedule_scalar_edge_topo(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    steps_topo: tuple[int, ...],
    *,
    live_elems: typing.Mapping[int, set[int]] | None,
    inline_steps: frozenset[int],
    inline_elems: typing.Mapping[int, frozenset[int]] | None,
    external_steps: frozenset[int],
    immediate_sink_steps: frozenset[int] = frozenset(),
) -> tuple[int, ...]:
    """Reorder a scalar edge SSA subgraph to minimize peak live register width.

    Uses a general min-live-width greedy topological scheduler:
    - Zero-register view ops and fully-inlined ops emit as soon as ready.
    - Active chains that reduce or hold live scalar count (``delta <= 0``) finish
      greedily so independent narrow subgraphs collapse to scalars before wider
      subgraphs allocate registers.
    - Wide multi-element producers (``cubic_spline_1d``, ``einsum``,
      ``runtime_indexed_select`` with >= 8 live scalars) are deferred until their
      consumers' other dependencies are already scheduled, eliminating long live
      ranges for derivative tables and projections.
    """
    active = [
        s
        for s in steps_topo
        if s not in external_steps
        and (live_elems is None or len(live_elems.get(s, ())) > 0)
    ]
    if len(active) <= 2:
        return tuple(active)
    active_set = set(active)
    pos_in_topo = {s: idx for idx, s in enumerate(active)}

    deps: dict[int, set[int]] = {s: set() for s in active}
    users: dict[int, set[int]] = {s: set() for s in active}
    for s in active:
        for ch in plan.steps[s].inputs:
            if ch in active_set:
                deps[s].add(ch)
                users[ch].add(s)

    def _mat_width(s: int) -> int:
        op = plan.steps[s].node.op
        if op in _SCALAR_VIEW_OPS or s in inline_steps:
            return 0
        if live_elems is not None:
            lset = live_elems.get(s, set())
            if inline_elems and s in inline_elems:
                return len(lset - inline_elems[s])
            return len(lset)
        return int(prod(_scalar_step_shape_1(sym_shapes, s)))

    mat_w = {s: _mat_width(s) for s in active}

    # For wide producers (cubic_spline_1d / einsum / runtime_indexed_select),
    # find their effective non-view consumers so we can defer emitting them until
    # all other dependencies of those consumers are already scheduled.
    wide_defer_ops = frozenset(("cubic_spline_1d", "einsum", "runtime_indexed_select"))
    eff_consumers: dict[int, set[int]] = {}
    for s in active:
        if plan.steps[s].node.op in wide_defer_ops and mat_w[s] >= 8:
            seen_c: set[int] = set()
            real_c: set[int] = set()
            stk = list(users[s])
            while stk:
                u = stk.pop()
                if u in seen_c:
                    continue
                seen_c.add(u)
                if plan.steps[u].node.op in _SCALAR_VIEW_OPS or u in inline_steps:
                    stk.extend(users[u])
                else:
                    real_c.add(u)
            if real_c:
                eff_consumers[s] = real_c

    unmet = {s: len(deps[s]) for s in active}
    rem_users = {
        s: len(users[s])
        - (1 if s in immediate_sink_steps and len(users[s]) == 0 else 0)
        for s in active
    }
    scheduled: set[int] = set()
    ready = [s for s in active if unmet[s] == 0]
    order: list[int] = []

    while ready:
        best_idx = 0
        best_key: tuple[int, int, int, int] | None = None
        for idx, s in enumerate(ready):
            op = plan.steps[s].node.op
            w_s = mat_w[s]
            if op in _SCALAR_VIEW_OPS:
                key = (-20000, 0, 0, pos_in_topo[s])
            elif w_s == 0:
                key = (-15000, 0, 0, pos_in_topo[s])
            else:
                freed = sum(mat_w[d] for d in deps[s] if rem_users[d] == 1)
                # Steps feeding ONLY immediate sinks are flushed right after
                # emission, so their output registers die immediately.
                eff_out = (
                    0 if (s in immediate_sink_steps and len(users[s]) == 0) else w_s
                )
                delta = eff_out - freed
                defer = 0
                if s in eff_consumers:
                    # Check if any consumer still has other unscheduled deps.
                    for c in eff_consumers[s]:
                        if any(
                            cd != s and cd not in scheduled and cd in active_set
                            for cd in deps[c]
                        ):
                            defer = 2
                            break
                if defer == 0 and delta > 0:
                    defer = 1
                key = (defer, delta, w_s, pos_in_topo[s])
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        chosen = ready.pop(best_idx)
        scheduled.add(chosen)
        order.append(chosen)
        for d in deps[chosen]:
            rem_users[d] -= 1
        for u in users[chosen]:
            unmet[u] -= 1
            if unmet[u] == 0:
                ready.append(u)

    return tuple(order)


def _emit_scalar_edge_subgraph(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    steps_topo: tuple[int, ...],
    *,
    edge_vec_step: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    extra_inputs: typing.Mapping[int, list[str]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    var_prefix: str,
    inline_steps: frozenset[int] = frozenset(),
    required_steps: typing.Sequence[int] | None = None,
    inline_elems: typing.Mapping[int, frozenset[int]] | None = None,
    live_elems_override: typing.Mapping[int, set[int]] | None = None,
    incremental_sinks: typing.Sequence[tuple[int, int, str]] | None = None,
) -> tuple[list[str], dict[int, list[str]]]:
    """Emit SSA FP32 scalar C++ statements for a pure per-edge TensorIR subgraph.

    View ops (``reshape``, ``broadcast``, ``transpose``, ``slice``, ``concat``,
    ``gather``, ``stop_gradient``) resolve purely at compile time with zero
    emitted statements or register copies.

    When ``required_steps`` (or ``live_elems_override``) is provided, performs
    exact element-level dead-code pruning and register-pressure-minimizing
    topological scheduling. When ``incremental_sinks`` is provided, flushes
    each ``(payload_step, elem_idx, stmt_template)`` accumulation statement as
    soon as its last materialized producer step is emitted.
    """
    stmts: list[str] = []
    exprs: dict[int, list[str]] = {
        edge_vec_step: ["dx", "dy", "dz"],
    }
    if dst_type_e_step is not None:
        exprs[dst_type_e_step] = ["ti"]
    if src_type_e_step is not None:
        exprs[src_type_e_step] = ["tj"]
    for k_s, v_exprs in extra_inputs.items():
        exprs[k_s] = list(v_exprs)
    external_steps = frozenset(exprs.keys())
    spline_lookup_cache: dict[
        tuple[str, int, int, str, str, int], tuple[str, str, str]
    ] = {}

    live_elems: dict[int, set[int]] | None = None
    if live_elems_override is not None:
        live_elems = {k: set(v) for k, v in live_elems_override.items()}
    elif required_steps is not None:
        live_elems, _ = _compute_scalar_live_elements(
            plan, sym_shapes, steps_topo, required_steps, external_steps
        )

    def _is_elem_inline(s: int, k: int) -> bool:
        if s in inline_steps:
            return True
        if inline_elems is not None:
            iset = inline_elems.get(s)
            if iset is not None and k in iset:
                return True
        return False

    # Trace materialized producer dependencies for incremental scatter sinks so
    # each scatter channel flushes as soon as its own producers complete.
    sink_mat_deps: list[set[int]] = []
    sink_trigger_map: dict[int, list[int]] = {}
    sink_emitted: list[bool] = []
    immediate_sink_steps: set[int] = set()
    topo_set_orig = set(steps_topo)
    if incremental_sinks:
        mat_dep_cache: dict[tuple[int, int], frozenset[int]] = {}

        def _get_mat_deps(step_id: int, elem_k: int) -> frozenset[int]:
            key = (step_id, elem_k)
            cached = mat_dep_cache.get(key)
            if cached is not None:
                return cached
            if step_id not in topo_set_orig or step_id in external_steps:
                res_d: frozenset[int] = frozenset()
                mat_dep_cache[key] = res_d
                return res_d
            st = plan.steps[step_id]
            op = st.node.op
            if op in _SCALAR_VIEW_OPS:
                src = trace_view_elem_source(plan, sym_shapes, step_id, elem_k)
                res_d = (
                    _get_mat_deps(src[0], src[1]) if src is not None else frozenset()
                )
            elif _is_elem_inline(step_id, elem_k):
                if op == "einsum":
                    in0_s, in1_s = st.inputs
                    e_in_s = in0_s if not _is_static_step(sym_shapes[in0_s]) else in1_s
                    k_dim = int(prod(_scalar_step_shape_1(sym_shapes, e_in_s)))
                    u_deps: set[int] = set()
                    for kk in range(k_dim):
                        u_deps.update(_get_mat_deps(e_in_s, kk))
                    res_d = frozenset(u_deps)
                elif op == "runtime_indexed_select":
                    u_deps = set()
                    for ix in st.inputs[1:]:
                        u_deps.update(_get_mat_deps(ix, 0))
                    res_d = frozenset(u_deps)
                elif op == "cubic_spline_1d":
                    res_d = _get_mat_deps(st.inputs[0], 0)
                else:
                    u_deps = set()
                    for ch in st.inputs:
                        u_deps.update(_get_mat_deps(ch, elem_k))
                    res_d = frozenset(u_deps)
            else:
                res_d = frozenset((step_id,))
            mat_dep_cache[key] = res_d
            return res_d

        for s_idx, (p_step, p_k, _tmpl) in enumerate(incremental_sinks):
            d_set = set(_get_mat_deps(p_step, p_k))
            sink_mat_deps.append(d_set)
            sink_emitted.append(False)
            for ds in d_set:
                sink_trigger_map.setdefault(ds, []).append(s_idx)
                immediate_sink_steps.add(ds)

    if live_elems is not None:
        ordered_topo = _schedule_scalar_edge_topo(
            plan,
            sym_shapes,
            steps_topo,
            live_elems=live_elems,
            inline_steps=inline_steps,
            inline_elems=inline_elems,
            external_steps=external_steps,
            immediate_sink_steps=frozenset(immediate_sink_steps),
        )
    else:
        ordered_topo = steps_topo

    emitted_real: set[int] = set()
    emitted_inline_setup: set[int] = set()

    def _get_exprs(s: int) -> list[str]:
        return _resolve_static_step_exprs(
            s,
            plan=plan,
            sym_shapes=sym_shapes,
            static_offsets=static_offsets,
            uniform_constants=uniform_constants,
            exprs=exprs,
        )

    def _full_shape_1(s: int) -> tuple[int, ...]:
        return _scalar_step_shape_1(sym_shapes, s)

    def _resolve_elem_expr(step_id: int, elem_k: int) -> str:
        """Lazily resolve a single element expression through views and inlined ops."""
        if step_id in exprs:
            return exprs[step_id][elem_k]
        if _is_static_step(sym_shapes[step_id]):
            return _get_exprs(step_id)[elem_k]
        st = plan.steps[step_id]
        op = st.node.op
        a = st.node.attrs
        out_sh = _full_shape_1(step_id)
        dt = st.node.spec.dtype
        zero_lit = _dtype_zero_lit(dt)
        if op in _SCALAR_VIEW_OPS:
            src = trace_view_elem_source(plan, sym_shapes, step_id, elem_k)
            return _resolve_elem_expr(src[0], src[1]) if src is not None else zero_lit
        if op == "multiply":
            return emit_mul_elem(
                _resolve_elem_expr(st.inputs[0], elem_k),
                _resolve_elem_expr(st.inputs[1], elem_k),
                s=step_id,
                k=elem_k,
                var_prefix=var_prefix,
                ctype="",
                zero_lit=zero_lit,
                inline=True,
                stmts=stmts,
            )
        if op == "add":
            terms_k = [
                t
                for ch, cf in zip(st.inputs, a["coefficients"], strict=True)
                if (t := format_add_term(_resolve_elem_expr(ch, elem_k), cf, dt=dt))
                is not None
            ]
            if not terms_k:
                return zero_lit
            if (
                len(terms_k) == 1
                and terms_k[0].startswith("(")
                and not terms_k[0].startswith("(-")
            ):
                return terms_k[0][1:-1]
            return f"({' + '.join(terms_k)})"
        if op == "runtime_indexed_select":
            tab_s = st.inputs[0]
            idx_steps = st.inputs[1:]
            if tab_s in uniform_constants:
                fv = _uniform_val_to_float(uniform_constants[tab_s])
                return _f64_lit(fv) if dt == "float64" else _f32_lit(fv)
            tab_sh = tuple(int(d.factor) for d in sym_shapes[tab_s])
            ctype = _dtype_to_ctype(dt)
            off = _resolve_static_offset(plan, static_offsets, tab_s)
            if off is not None:
                row_expr = build_static_select_row_expr(
                    idx_steps, tab_sh, lambda ix: _resolve_elem_expr(ix, 0)
                )
                out_w_sel = int(prod(out_sh))
                return f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + ({row_expr}) * {out_w_sel}LL + {elem_k}LL)"
            tail_sh = tab_sh[len(idx_steps) :]
            lead_exprs = [f"({_resolve_elem_expr(ix, 0)})" for ix in idx_steps]
            tail_c = [f"{c}LL" for c in _unravel(elem_k, tail_sh)] if tail_sh else []
            root_off, flat_idx = _resolve_static_view_flat_index(
                plan, sym_shapes, static_offsets, tab_s, lead_exprs + tail_c
            )
            return f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {root_off}ULL) + ({flat_idx}))"
        if op == "einsum":
            e_in_s, _w_in_s, w_off, w_is_km, coef_f = parse_static_weight_einsum(
                plan, sym_shapes, step_id, st, static_offsets=static_offsets
            )
            k_dim = int(prod(_full_shape_1(e_in_s)))
            m_dim = int(prod(out_sh))
            w_ptr = f"{var_prefix}_{step_id}_w"
            if step_id not in emitted_inline_setup:
                emitted_inline_setup.add(step_id)
                stmts.append(
                    f"const float* {w_ptr} = reinterpret_cast<const float*>(static_arena + {w_off}ULL);"
                )
            acc_e = "0.0f"
            for kk in range(k_dim):
                ek = _resolve_elem_expr(e_in_s, kk)
                w_idx_k = kk * m_dim + elem_k if w_is_km else elem_k * k_dim + kk
                acc_e = f"fmaf(({ek}), __ldg({w_ptr} + {w_idx_k}), {acc_e})"
            if coef_f != 1.0:
                acc_e = f"(({acc_e}) * {_f32_lit(coef_f)})"
            return acc_e
        raise KeyError(f"cannot lazily resolve non-inlined step {step_id} ({op})")

    def _flush_ready_sinks(just_emitted: int | None) -> None:
        if not incremental_sinks:
            return
        cand_indices = (
            range(len(incremental_sinks))
            if just_emitted is None
            else sink_trigger_map.get(just_emitted, ())
        )
        for s_idx in cand_indices:
            if sink_emitted[s_idx]:
                continue
            if sink_mat_deps[s_idx].issubset(emitted_real):
                sink_emitted[s_idx] = True
                p_step, p_k, tmpl = incremental_sinks[s_idx]
                e_str = _resolve_elem_expr(p_step, p_k)
                stmts.append(tmpl.format(expr=e_str))

    _flush_ready_sinks(None)

    for s in ordered_topo:
        if s in exprs:
            continue
        needed = live_elems.get(s) if live_elems is not None else None
        if live_elems is not None and not needed:
            continue
        st = plan.steps[s]
        node = st.node
        op = node.op
        a = node.attrs
        out_sh = _full_shape_1(s)
        out_w = int(prod(out_sh))
        dt = node.spec.dtype
        ctype = _dtype_to_ctype(dt)
        zero_lit = _dtype_zero_lit(dt)

        if op in ("reshape", "stop_gradient"):
            exprs[s] = list(_get_exprs(st.inputs[0]))
            continue

        if op in ("broadcast", "transpose", "gather", "indexed_gather"):
            ch = st.inputs[0]
            exprs[s] = emit_view_remap(
                op,
                a,
                out_sh,
                _full_shape_1(ch),
                _get_exprs(ch),
                needed=needed,
                zero_lit=zero_lit,
            )
            continue

        if op == "slice":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ranges = a["ranges"]
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                oc = _unravel(k, out_sh)
                cc = [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))]
                res.append(ch_e[_ravel(cc, ch_sh)])
            exprs[s] = res
            continue

        if op == "concat":
            ax_c = int(a["axis"])
            ch_list = st.inputs
            ch_shapes = [_full_shape_1(c) for c in ch_list]
            ch_exprs: list[list[str] | None] = [None] * len(ch_list)
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                oc = _unravel(k, out_sh)
                pos = oc[ax_c]
                cursor = 0
                chosen = "0.0f"
                for ci, (c_id, csh) in enumerate(zip(ch_list, ch_shapes, strict=True)):
                    ext = csh[ax_c]
                    if pos < cursor + ext:
                        ce = ch_exprs[ci]
                        if ce is None:
                            ce = _get_exprs(c_id)
                            ch_exprs[ci] = ce
                        cc = list(oc)
                        cc[ax_c] = pos - cursor
                        chosen = ce[_ravel(cc, csh)]
                        break
                    cursor += ext
                res.append(chosen)
            exprs[s] = res
            continue

        if op == "scatter_add":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ax_s = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            buckets: list[list[str]] = [[] for _ in range(out_w)]
            ch_w = int(prod(ch_sh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_sh)
                dst_p = positions[cc[ax_s]]
                oc = list(cc)
                oc[ax_s] = dst_p
                ok = _ravel(oc, out_sh)
                if needed is not None and ok not in needed:
                    continue
                v_e = ch_e[ck]
                if v_e != "0.0f":
                    buckets[ok].append(v_e)
            exprs[s] = emit_bucket_sum_terms(
                buckets,
                s=s,
                var_prefix=var_prefix,
                ctype="float",
                zero_lit="0.0f",
                stmts=stmts,
                needed=needed,
            )
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "runtime_indexed_select":
            tab_s = st.inputs[0]
            idx_steps = st.inputs[1:]
            if tab_s in uniform_constants:
                fv = _uniform_val_to_float(uniform_constants[tab_s])
                lit = _f64_lit(fv) if dt == "float64" else _f32_lit(fv)
                exprs[s] = [lit] * out_w
                emitted_real.add(s)
                _flush_ready_sinks(s)
                continue
            tab_sh = tuple(int(d.factor) for d in sym_shapes[tab_s])
            sel_axes = tuple(int(ax) for ax in a.get("axes", (0,)))
            assert sel_axes == tuple(range(len(idx_steps))), (
                f"unsupported select axes {sel_axes}"
            )
            off = _resolve_static_offset(plan, static_offsets, tab_s)
            if off is not None:
                # Contiguous static table: single linear row offset across leading axes.
                row_expr = build_static_select_row_expr(
                    idx_steps, tab_sh, lambda ix: _get_exprs(ix)[0]
                )
                row_var = f"{var_prefix}_{s}_row"
                stmts.append(f"const int64_t {row_var} = ({row_expr}) * {out_w}LL;")
                res = []
                for k in range(out_w):
                    if needed is not None and k not in needed:
                        res.append(zero_lit)
                        continue
                    ld_expr = f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {off}ULL) + {row_var} + {k}LL)"
                    if _is_elem_inline(s, k):
                        res.append(ld_expr)
                    else:
                        vn = f"{var_prefix}_{s}_{k}"
                        stmts.append(f"const {ctype} {vn} = {ld_expr};")
                        res.append(vn)
            else:
                # Virtual static view chain (e.g. gather/slice/reshape over a larger table).
                tail_sh = tab_sh[len(idx_steps) :]
                lead_exprs = [f"({_get_exprs(ix)[0]})" for ix in idx_steps]
                res = []
                for k in range(out_w):
                    if needed is not None and k not in needed:
                        res.append(zero_lit)
                        continue
                    tail_c = [f"{c}LL" for c in _unravel(k, tail_sh)] if tail_sh else []
                    root_off, flat_idx = _resolve_static_view_flat_index(
                        plan, sym_shapes, static_offsets, tab_s, lead_exprs + tail_c
                    )
                    ld_expr = f"__ldg(reinterpret_cast<const {ctype}*>(static_arena + {root_off}ULL) + ({flat_idx}))"
                    if _is_elem_inline(s, k):
                        res.append(ld_expr)
                    else:
                        vn = f"{var_prefix}_{s}_{k}"
                        stmts.append(f"const {ctype} {vn} = {ld_expr};")
                        res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "cubic_spline_1d":
            x_s, coeffs_s = st.inputs
            x_e = _get_exprs(x_s)[0]
            c_off = _resolve_static_offset(plan, static_offsets, coeffs_s)
            if c_off is None:
                raise KeyError(
                    f"missing static offset for spline coeffs step {coeffs_s}"
                )
            c_sh = sym_shapes[coeffs_s]
            n_int = int(c_sh[0].factor)
            lower_f = _f32_lit(float(Fraction(*a["lower"])))
            inv_step_f = _f32_lit(float(Fraction(*a["inv_step"])))
            deriv = int(a.get("deriv", 0))
            # Share interval index/offset calculation across value (deriv=0) and
            # derivative (deriv=1) evaluations on the same spline table & coordinate,
            # keeping only (u, dt, base_ptr) live to avoid inflating register pressure.
            sp_key = (x_e, c_off, n_int, lower_f, inv_step_f, out_w)
            cached_sp = spline_lookup_cache.get(sp_key)
            if cached_sp is None:
                u_v = f"{var_prefix}_{s}_u"
                uc_v = f"{var_prefix}_{s}_uc"
                i_v = f"{var_prefix}_{s}_i"
                dt_v = f"{var_prefix}_{s}_dt"
                base_v = f"{var_prefix}_{s}_base"
                stmts.append(
                    f"const float {u_v} = (({x_e}) - {lower_f}) * {inv_step_f};"
                )
                stmts.append(
                    f"const float {uc_v} = fminf(fmaxf({u_v}, 0.0f), {float(n_int):.1f}f);"
                )
                stmts.append(
                    f"int {i_v} = static_cast<int>(floorf({uc_v})); "
                    f"if ({i_v} >= {n_int}) {i_v} = {n_int - 1}; "
                    f"if ({i_v} < 0) {i_v} = 0;"
                )
                stmts.append(
                    f"const float {dt_v} = {uc_v} - static_cast<float>({i_v});"
                )
                stmts.append(
                    f"const float4* {base_v} = reinterpret_cast<const float4*>(static_arena + {c_off}ULL) + static_cast<int64_t>({i_v}) * {out_w}LL;"
                )
                spline_lookup_cache[sp_key] = (u_v, dt_v, base_v)
            else:
                u_v, dt_v, base_v = cached_sp
            inb_v = ""
            if deriv == 1:
                inb_v = f"{var_prefix}_{s}_inb"
                stmts.append(
                    f"const bool {inb_v} = ({u_v} >= 0.0f && {u_v} < {float(n_int):.1f}f);"
                )
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                if _is_elem_inline(s, k):
                    if deriv == 0:
                        res.append(
                            f"([&]() {{ const float4 _c = __ldg({base_v} + {k}LL); "
                            f"return fmaf({dt_v}, fmaf({dt_v}, fmaf({dt_v}, _c.w, _c.z), _c.y), _c.x); }}())"
                        )
                    else:
                        res.append(
                            f"([&]() {{ const float4 _c = __ldg({base_v} + {k}LL); "
                            f"return ({inb_v} ? fmaf({dt_v}, fmaf(3.0f * _c.w, {dt_v}, 2.0f * _c.z), _c.y) * {inv_step_f} : 0.0f); }}())"
                        )
                else:
                    cv = f"{var_prefix}_{s}_c{k}"
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float4 {cv} = __ldg({base_v} + {k}LL);")
                    if deriv == 0:
                        stmts.append(
                            f"const float {vn} = fmaf({dt_v}, fmaf({dt_v}, fmaf({dt_v}, {cv}.w, {cv}.z), {cv}.y), {cv}.x);"
                        )
                    else:
                        stmts.append(
                            f"const float {vn} = ({inb_v} ? fmaf({dt_v}, fmaf(3.0f * {cv}.w, {dt_v}, 2.0f * {cv}.z), {cv}.y) * {inv_step_f} : 0.0f);"
                        )
                    res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "einsum":
            # Support small static-weight per-edge linear contractions:
            #   (E, K) @ (K, M) -> (E, M) or (E, K) @ (M, K) -> (E, M).
            e_in_s, _w_in_s, w_off, w_is_km, coef_f = parse_static_weight_einsum(
                plan, sym_shapes, s, st, static_offsets=static_offsets
            )
            e_exprs = _get_exprs(e_in_s)
            k_dim = len(e_exprs)
            m_dim = out_w
            w_ptr = f"{var_prefix}_{s}_w"
            if s in inline_steps and k_dim <= 32:
                # Single-use elementwise streaming: compute each live output m
                # on demand directly at its consumer with zero output array and
                # zero local-memory stack frame.
                if s not in emitted_inline_setup:
                    emitted_inline_setup.add(s)
                    stmts.append(
                        f"const float* {w_ptr} = reinterpret_cast<const float*>(static_arena + {w_off}ULL);"
                    )
                res = []
                for mm in range(m_dim):
                    if needed is not None and mm not in needed:
                        res.append(zero_lit)
                        continue
                    acc_e = "0.0f"
                    for kk in range(k_dim):
                        w_idx_k = kk * m_dim + mm if w_is_km else mm * k_dim + kk
                        acc_e = f"fmaf(({e_exprs[kk]}), __ldg({w_ptr} + {w_idx_k}), {acc_e})"
                    if coef_f != 1.0:
                        acc_e = f"(({acc_e}) * {_f32_lit(coef_f)})"
                    res.append(acc_e)
                exprs[s] = res
            elif m_dim <= 16 < k_dim:
                # Outer-k streaming accumulation: evaluates each input expression
                # once in a single register and updates the compact register
                # accumulator array out_arr[m_dim], eliminating wide input
                # arrays and local-memory stack frames.
                out_arr = f"{var_prefix}_{s}_out"
                stmts.append(
                    f"const float* {w_ptr} = reinterpret_cast<const float*>(static_arena + {w_off}ULL);"
                )
                stmts.append(f"float {out_arr}[{m_dim}] = {{}};")
                for kk in range(k_dim):
                    w_idx_kk = (
                        f"{kk} * {m_dim} + _m" if w_is_km else f"_m * {k_dim} + {kk}"
                    )
                    stmts.append(
                        f"{{ const float _ek = ({e_exprs[kk]}); "
                        f"for (int _m = 0; _m < {m_dim}; ++_m) "
                        f"{out_arr}[_m] = fmaf(_ek, __ldg({w_ptr} + {w_idx_kk}), {out_arr}[_m]); }}"
                    )
                if coef_f != 1.0:
                    stmts.append(
                        f"#pragma unroll\n  for (int _m = 0; _m < {m_dim}; ++_m) {out_arr}[_m] *= {_f32_lit(coef_f)};"
                    )
                exprs[s] = [f"{out_arr}[{k}]" for k in range(m_dim)]
            else:
                in_arr = f"{var_prefix}_{s}_in"
                out_arr = f"{var_prefix}_{s}_out"
                in_init = ", ".join(e_exprs)
                stmts.append(f"const float {in_arr}[{k_dim}] = {{{in_init}}};")
                stmts.append(
                    f"const float* {w_ptr} = reinterpret_cast<const float*>(static_arena + {w_off}ULL);"
                )
                stmts.append(f"float {out_arr}[{m_dim}];")
                w_idx = f"kk * {m_dim} + mm" if w_is_km else f"mm * {k_dim} + kk"
                scale_expr = f"acc * {_f32_lit(coef_f)}" if coef_f != 1.0 else "acc"
                # Fully unroll small outer loops (always for m_dim <= 16, and in
                # forward kernels up to m_dim <= 32) so nvcc promotes out_arr[m_dim]
                # into registers instead of spilling to a local-memory stack frame.
                outer_unroll = (
                    "#pragma unroll\n  "
                    if (m_dim <= 16 or (var_prefix == "df" and m_dim <= 32))
                    else ""
                )
                stmts.append(
                    f"{outer_unroll}for (int mm = 0; mm < {m_dim}; ++mm) {{\n"
                    f"    float acc = 0.0f;\n"
                    f"    #pragma unroll\n"
                    f"    for (int kk = 0; kk < {k_dim}; ++kk) acc = fmaf({in_arr}[kk], __ldg({w_ptr} + {w_idx}), acc);\n"
                    f"    {out_arr}[mm] = {scale_expr};\n"
                    f"  }}"
                )
                exprs[s] = [f"{out_arr}[{k}]" for k in range(m_dim)]
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "reduce":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            red_axes = {int(ax) for ax in a["axes"]}
            buckets = [[] for _ in range(out_w)]
            ch_w = int(prod(ch_sh))
            for ck in range(ch_w):
                cc = _unravel(ck, ch_sh)
                oc = [cc[ax] for ax in range(len(ch_sh)) if ax not in red_axes]
                ok = _ravel(oc, out_sh)
                if needed is not None and ok not in needed:
                    continue
                v_e = ch_e[ck]
                if v_e != "0.0f":
                    buckets[ok].append(v_e)
            exprs[s] = emit_bucket_sum_terms(
                buckets,
                s=s,
                var_prefix=var_prefix,
                ctype="float",
                zero_lit="0.0f",
                stmts=stmts,
                needed=needed,
                sequential_threshold=8,
            )
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "add":
            coeffs = a["coefficients"]
            ch_exprs = [
                (_get_exprs(c) if cf != (0, 1) else [])
                for c, cf in zip(st.inputs, coeffs, strict=True)
            ]
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                terms_k = [
                    t
                    for ce, cf in zip(ch_exprs, coeffs, strict=True)
                    if ce and (t := format_add_term(ce[k], cf, dt=dt)) is not None
                ]
                if not terms_k:
                    res.append(zero_lit)
                elif (
                    len(terms_k) == 1
                    and terms_k[0].startswith("(")
                    and not terms_k[0].startswith("(-")
                ):
                    res.append(terms_k[0][1:-1])
                elif _is_elem_inline(s, k):
                    res.append(f"({' + '.join(terms_k)})")
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = {' + '.join(terms_k)};")
                    res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "multiply":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            exprs[s] = [
                zero_lit
                if (needed is not None and k not in needed)
                else emit_mul_elem(
                    e0[k],
                    e1[k],
                    s=s,
                    k=k,
                    var_prefix=var_prefix,
                    ctype=ctype,
                    zero_lit=zero_lit,
                    inline=_is_elem_inline(s, k),
                    stmts=stmts,
                )
                for k in range(out_w)
            ]
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "divide":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            op_stmts, exprs[s] = emit_divide_op(
                plan,
                s,
                st,
                out_w,
                var_prefix=var_prefix,
                dt=dt,
                ctype=ctype,
                zero_lit=zero_lit,
                exprs=exprs,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                get_exprs=_get_exprs,
                read_pair=lambda k, _e0=e0, _e1=e1: (_e0[k], _e1[k]),
                allow_shared_opt=True,
                needed=needed,
            )
            stmts.extend(op_stmts)
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if (
            op in ("sqrt", "power", "clip", "logical_not", "cast")
            or op in _UNARY_MATH_FN_MAP
        ):
            op_stmts, exprs[s] = emit_unary_elem_op(
                op,
                a,
                s,
                _get_exprs(st.inputs[0]),
                out_w,
                var_prefix=var_prefix,
                ctype=ctype,
                zero_lit=zero_lit,
                needed=needed,
            )
            stmts.extend(op_stmts)
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op in (
            "maximum",
            "minimum",
            "compare",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
            "logical_and",
            "logical_or",
        ):
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            op_stmts, exprs[s] = emit_binary_cmp_or_minmax_op(
                op,
                a,
                s,
                out_w,
                var_prefix=var_prefix,
                zero_lit=zero_lit,
                read_pair=lambda k, _e0=e0, _e1=e1: (_e0[k], _e1[k]),
                needed=needed,
            )
            stmts.extend(op_stmts)
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "where":
            ec, e1, e2 = (
                _get_exprs(st.inputs[0]),
                _get_exprs(st.inputs[1]),
                _get_exprs(st.inputs[2]),
            )
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = ({ec[k]}) ? ({e1[k]}) : ({e2[k]});")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "scaled_bilinear":
            ce = [_get_exprs(c) for c in st.inputs]
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                args_k = ", ".join(c_l[k] for c_l in ce)
                stmts.append(f"const float {vn} = gqc_scaled_bilinear({args_k});")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        raise ValueError(f"unsupported scalar inline-edge op: {op}")

    return stmts, exprs


def emit_bss_inline_edge_kernels(
    im: BssInlineEdgeMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    coeffs_static_off: int,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    fwd_out_dyn_slot: int,
    bwd_in_dyn_slot: int,
) -> tuple[str, str, str]:
    """Emit zero-edge-HBM sub-warp edge-batched CSR forward/backward kernels and launches."""
    m = im.bss
    n_l, n_m, n_c = m.n_l, m.n_m, m.n_c

    # Choose sub-warp width so every lane holds <= 25..50 accumulators (high occupancy)
    # while eliminating idle lanes for compact channel widths (NEP89 C=6, Si C=11).
    if n_c <= 8:
        sub_w = 8
    elif n_c <= 16:
        sub_w = 16
    else:
        sub_w = 32
    c_iters = (n_c + sub_w - 1) // sub_w
    block_threads = 128 if (128 * n_m * 4 <= 32768) else 64
    sw_per_blk = block_threads // sub_w

    # Emit pure scalar edge_fwd(dx, dy, dz, ti, tj) -> (x_val, B[0..M-1])
    # and optional fast radial-only x_only(dx, dy, dz, ti, tj) -> x_val.
    fwd_stmts, fwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        im.fwd_edge_steps,
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="ef",
    )
    x_expr_fwd = fwd_exprs[m.x_step][0]
    b_exprs_fwd = fwd_exprs[m.b_step]

    # Separate radial-only x_step subgraph for skipping angular harmonics when r >= r_cut_ang.
    x_only_set: set[int] = set()
    stk = [m.x_step]
    stops_x = {im.edge_vec_step, im.dst_type_e_step, im.src_type_e_step}
    while stk:
        cur = stk.pop()
        if cur in x_only_set or cur in stops_x or _is_static_step(sym_shapes[cur]):
            continue
        x_only_set.add(cur)
        stk.extend(plan.steps[cur].inputs)
    xonly_stmts, xonly_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        tuple(sorted(x_only_set)),
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="ex",
    )
    x_expr_only = xonly_exprs[m.x_step][0]

    # Emit pure scalar edge_bwd(dx, dy, dz, ti, tj, g_x_in, g_b_in[M]) -> (gx, gy, gz)
    assert m.dx_step is not None and m.db_step is not None
    bwd_stmts, bwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        im.bwd_edge_steps,
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={
            m.dx_step: ["g_x_in"],
            m.db_step: [f"g_b_in[{k}]" for k in range(n_m)],
        },
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="eb",
    )
    eg_exprs = bwd_exprs[im.edge_grad_step]

    # Compiler-derived radial-only edge backward (g_b_in == 0): constant-zero
    # propagation automatically folds out all angular ops while preserving exact AD
    # semantics (including stop_gradient, scaling, or arbitrary x_step transforms).
    bwd_xonly_stmts, bwd_xonly_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        im.bwd_edge_steps,
        edge_vec_step=im.edge_vec_step,
        dst_type_e_step=im.dst_type_e_step,
        src_type_e_step=im.src_type_e_step,
        extra_inputs={
            m.dx_step: ["g_x_in"],
            m.db_step: ["0.0f"] * n_m,
        },
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="ebx",
    )
    eg_xonly_exprs = bwd_xonly_exprs[im.edge_grad_step]

    can_ang_skip = (
        n_l > 1
        and im.r_cut_ang < im.r_cut_max - 1e-3
        and im.b0_is_one
        and m.l_map[0] == 0
        and all(l_i >= 1 for l_i in m.l_map[1:])
    )
    r_cut_sq = float(im.r_cut_max * im.r_cut_max) if im.r_cut_max < 1e5 else 1e30
    r_ang_sq = float(im.r_cut_ang * im.r_cut_ang) if can_ang_skip else r_cut_sq
    l_groups: list[list[int]] = [[] for _ in range(n_l)]
    for m_i, l_i in enumerate(m.l_map):
        l_groups[l_i].append(m_i)

    # Unrolled forward accumulation for each channel slice ci in 0..c_iters-1.
    def _emit_fwd_accum(ci: int, ang_enabled: bool) -> str:
        lines = []
        for m_i, l_i in enumerate(m.l_map):
            if not ang_enabled and l_i >= 1:
                continue
            if ang_enabled and l_i == 0:
                continue
            b_val = (
                "1.0f" if (m_i == 0 and im.b0_is_one) else f"smem_b[sw_id][k][{m_i}]"
            )
            lines.append(
                f"          acc[{ci}][{m_i}] = fmaf(R_l[{l_i}], {b_val}, acc[{ci}][{m_i}]);"
            )
        return "\n".join(lines)

    # Emit spline evaluation for one l_i and channel c.
    def _emit_l_spline(l_i: int, *, with_deriv: bool) -> str:
        ac = im.active_c_by_l[l_i]
        d_in = (
            f"\n            dR_l[{l_i}] = sp_in ? (fmaf(sp_dt, fmaf(3.0f * sc.w, sp_dt, 2.0f * sc.z), sc.y) * static_cast<float>({float(m.inv_step)!r})) : 0.0f;"
            if with_deriv
            else ""
        )
        d_out = f"\n            dR_l[{l_i}] = 0.0f;" if with_deriv else ""
        return (
            f"          if (c < {ac}) {{\n"
            f"            const float4 sc = __ldg(sp_base + {l_i * n_c} + c);\n"
            f"            R_l[{l_i}] = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);{d_in}\n"
            f"          }} else {{\n"
            f"            R_l[{l_i}] = 0.0f;{d_out}\n"
            f"          }}"
        )

    fwd_l0_spl = _emit_l_spline(0, with_deriv=False)
    fwd_lang_spl = "\n".join(
        _emit_l_spline(l_i, with_deriv=False) for l_i in range(1, n_l)
    )
    bwd_l0_spl = _emit_l_spline(0, with_deriv=True)
    bwd_lang_spl = "\n".join(
        _emit_l_spline(l_i, with_deriv=True) for l_i in range(1, n_l)
    )

    fwd_body_ci = []
    for ci in range(c_iters):
        c_expr = f"l_sub + {ci * sub_w}" if ci > 0 else "l_sub"
        acc_l0 = _emit_fwd_accum(ci, False)
        acc_lang = _emit_fwd_accum(ci, True)
        fwd_body_ci.append(f"""      {{
        const int c = {c_expr};
        if (c < kC) {{
          float R_l[{n_l}];
{fwd_l0_spl}
{acc_l0}
          if (do_ang) {{
{fwd_lang_spl}
{acc_lang}
          }}
        }}
      }}""")
    fwd_body_str = "\n".join(fwd_body_ci)

    # Backward per-channel accumulation of dx_v and db_v[0..M-1] across c_iters.
    bwd_dot_l0_terms = [
        f"dacc[ci][{m_i}] * {'1.0f' if (m_i == 0 and im.b0_is_one) else f'smem_b[sw_id][k][{m_i}]'}"
        for m_i in l_groups[0]
    ]
    bwd_dot_l0_expr = " + ".join(bwd_dot_l0_terms) if bwd_dot_l0_terms else "0.0f"

    bwd_ang_dot_lines = []
    for l_i in range(1, n_l):
        terms = [f"dacc[ci][{m_i}] * smem_b[sw_id][k][{m_i}]" for m_i in l_groups[l_i]]
        expr = " + ".join(terms) if terms else "0.0f"
        bwd_ang_dot_lines.append(
            f"            dx_v = fmaf(({expr}), dR_l[{l_i}], dx_v);"
        )
    bwd_ang_dot_str = "\n".join(bwd_ang_dot_lines)

    bwd_db_l0_lines = []
    for m_i in l_groups[0]:
        if m_i == 0 and im.b0_is_one:
            continue
        bwd_db_l0_lines.append(
            f"          db_v[{m_i}] = fmaf(dacc[ci][{m_i}], R_l[0], db_v[{m_i}]);"
        )
    bwd_db_l0_str = "\n".join(bwd_db_l0_lines)

    bwd_db_ang_lines = []
    for l_i in range(1, n_l):
        for m_i in l_groups[l_i]:
            bwd_db_ang_lines.append(
                f"            db_v[{m_i}] = fmaf(dacc[ci][{m_i}], R_l[{l_i}], db_v[{m_i}]);"
            )
    bwd_db_ang_str = "\n".join(bwd_db_ang_lines)

    # Sub-warp reduction for dx_v and active db_v[m].
    def _shfl_subw_var(var: str, indent: str) -> str:
        return (
            f"{indent}#pragma unroll\n"
            f"{indent}for (int off = {sub_w // 2}; off >= 1; off >>= 1) "
            f"{var} += __shfl_down_sync(sub_mask, {var}, off, {sub_w});"
        )

    shfl_dx = _shfl_subw_var("dx_v", "      ")
    shfl_db_l0_str = "\n".join(
        _shfl_subw_var(f"db_v[{m_i}]", "      ")
        for m_i in l_groups[0]
        if not (m_i == 0 and im.b0_is_one)
    )
    shfl_db_ang_str = "\n".join(
        _shfl_subw_var(f"db_v[{m_i}]", "        ")
        for m_i in range(n_m)
        if m.l_map[m_i] != 0
    )

    store_db_l0_lines = [
        (
            f"        smem_b[sw_id][k][{m_i}] = 0.0f;"
            if (m_i == 0 and im.b0_is_one)
            else f"        smem_b[sw_id][k][{m_i}] = db_v[{m_i}];"
        )
        for m_i in l_groups[0]
    ]
    store_db_ang_lines = [
        f"          smem_b[sw_id][k][{m_i}] = db_v[{m_i}];"
        for m_i in range(n_m)
        if m.l_map[m_i] >= 1
    ]

    b_out_assign = "\n".join(f"  out_b[{k}] = {b_exprs_fwd[k]};" for k in range(n_m))
    rad_only_bwd_fast = (
        f"        {prefix}bss_inline_edge_bwd_x_only("
        f"dx, dy, dz, ti, tj, static_arena, g_x_e, gx, gy, gz);"
    )

    # Use pure FP32 spline coordinate arithmetic when n_intervals <= 16384 and lower == 0
    # so consumer GPUs (1/64 FP64 throughput) avoid FP64 pipeline stalls with zero
    # lower-offset cancellation error.
    use_f32_idx = m.n_intervals <= 16384 and float(m.lower) == 0.0

    def _emit_bss_spline_idx(*, to_smem: bool, with_deriv: bool) -> str:
        ind = "        " if to_smem else "      "
        if use_f32_idx:
            lines = [
                f"{ind}const float sp_u = xv * {_f32_lit(float(m.inv_step))};",
                f"{ind}const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);",
                f"{ind}int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));",
                f"{ind}if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};",
                f"{ind}if (sp_i < 0) sp_i = 0;",
            ]
            dt_rhs = "sp_uc - static_cast<float>(sp_i)"
            inb_cond = f"(sp_u >= 0.0f && sp_u < {float(m.n_intervals):.1f}f)"
        else:
            lines = [
                f"{ind}const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};",
                f"{ind}const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});",
                f"{ind}int32_t sp_i = static_cast<int32_t>(floor(sp_uc));",
                f"{ind}if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};",
                f"{ind}if (sp_i < 0) sp_i = 0;",
            ]
            dt_rhs = "static_cast<float>(sp_uc - static_cast<double>(sp_i))"
            inb_cond = f"(sp_u >= 0.0 && sp_u < {float(m.n_intervals):.1f})"
        if to_smem:
            if with_deriv:
                lines.append(f"{ind}const bool sp_in = {inb_cond};")
            lines.append(f"{ind}smem_spi[sw_id][l_sub] = sp_i;")
            lines.append(f"{ind}smem_spdt[sw_id][l_sub] = {dt_rhs};")
            if with_deriv:
                lines.append(f"{ind}if (sp_in) flg |= 4u;")
        else:
            lines.append(f"{ind}const float sp_dt = {dt_rhs};")
            if with_deriv:
                lines.append(
                    f"{ind}const float inv_step_eff = {inb_cond} ? {_f32_lit(float(m.inv_step))} : 0.0f;"
                )
        return "\n".join(lines)

    spl_idx_fwd = _emit_bss_spline_idx(to_smem=True, with_deriv=False)
    spl_idx_bwd = _emit_bss_spline_idx(to_smem=True, with_deriv=True)

    sub_mask_expr = (
        "0xffffffffu"
        if sub_w == 32
        else f"(((1u << {sub_w}) - 1u) << (lane & ~({sub_w} - 1)))"
    )

    # Choose SMEM-dAcc 1-thread-per-edge backward when atom dAcc fits cleanly in SMEM
    # (eliminates all per-edge warp shuffles, idle channel lanes, and register spills).
    use_smem_dacc_bwd = n_m * n_c <= 512
    # For wide-M high-lmax potentials (M > 32, M * C <= 512, e.g. Vashishta-3B M=170 C=1),
    # register acc[c_iters][M] and smem_b[sw][sub_w][M] would overflow registers/SMEM;
    # use the symmetric 1-thread-per-edge SMEM-accumulator forward kernel instead!
    use_smem_acc_fwd = n_m > 32 and n_m * n_c <= 512
    bwd_atom_stride = n_m * n_c + (1 if (n_m * n_c) % 4 == 0 else 0)
    if use_smem_dacc_bwd:
        bwd_block_threads = 128
        if 16 * bwd_atom_stride * 4 <= 20480:
            bwd_sub_w = 8
        elif 8 * bwd_atom_stride * 4 <= 24576:
            bwd_sub_w = 16
        else:
            bwd_sub_w = 32
        bwd_sw_per_blk = bwd_block_threads // bwd_sub_w
    else:
        bwd_block_threads = block_threads
        bwd_sub_w = sub_w
        bwd_sw_per_blk = sw_per_blk

    if use_smem_acc_fwd:
        fwd_block_threads = bwd_block_threads
        fwd_sub_w = bwd_sub_w
        fwd_sw_per_blk = bwd_sw_per_blk
    else:
        fwd_block_threads = block_threads
        fwd_sub_w = sub_w
        fwd_sw_per_blk = sw_per_blk

    bwd_sub_mask_expr = (
        "0xffffffffu"
        if bwd_sub_w == 32
        else f"(((1u << {bwd_sub_w}) - 1u) << (lane & ~({bwd_sub_w} - 1)))"
    )
    edge_fv_accum = emit_edge_force_and_virial_accum(indent="      ")
    smem_do_ang_expr = "(r2 < kAngCutSq)" if can_ang_skip else "true"
    sp_base_decl = (
        f"const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) "
        f"+ static_cast<int64_t>(sp_i) * {n_l * n_c}LL;"
    )

    def _emit_bss_smem_edge_prelude(spl_idx_code: str) -> str:
        return (
            f"      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));\n"
            f"      const bool do_ang = {smem_do_ang_expr};\n"
            f"      float xv = 0.0f;\n"
            f"      float b_loc[kM];\n"
            f"      if (do_ang) {{\n"
            f"        {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, b_loc);\n"
            f"      }} else {{\n"
            f"        {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);\n"
            f"        b_loc[0] = 1.0f;\n"
            f"      }}\n"
            f"{spl_idx_code}\n"
            f"      {sp_base_decl}"
        )

    def _emit_bss_batched_edge_eval(spl_idx_code: str, *, declare_locals: bool) -> str:
        p = "const " if declare_locals else ""
        t_j = "const int32_t " if declare_locals else ""
        t_f = "const float " if declare_locals else ""
        t_i = "const int64_t " if declare_locals else ""
        return (
            f"    if (e < end) {{\n"
            f"      {t_j}j = __ldg(d_col_idx + e);\n"
            f"      const float4 xj4 = __ldg(d_x4 + j);\n"
            f"      {t_f}dx = xj4.x - xi4.x;\n"
            f"      {t_f}dy = xj4.y - xi4.y;\n"
            f"      {t_f}dz = xj4.z - xi4.z;\n"
            f"      {t_f}r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));\n"
            f"      if (r2 > 1e-12f && r2 < kRcutSq) {{\n"
            f"        {t_i}tj = static_cast<int64_t>(__float_as_int(xj4.w));\n"
            f"        {p}bool do_ang = (r2 < kAngCutSq);\n"
            f"        float xv = 0.0f;\n"
            f"        if (do_ang) {{\n"
            f"          {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, &smem_b[sw_id][l_sub][0]);\n"
            f"          flg = 3u;\n"
            f"        }} else {{\n"
            f"          {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);\n"
            f"          smem_b[sw_id][l_sub][0] = 1.0f;\n"
            f"          flg = 1u;\n"
            f"        }}\n"
            f"{spl_idx_code}\n"
            f"      }}\n"
            f"    }}"
        )

    if use_smem_dacc_bwd:
        # Build per-l_i loops for 1-thread-per-edge SMEM-dAcc backward.
        def _emit_smem_dacc_l_loop(l_i: int) -> str:
            ac = im.active_c_by_l[l_i]
            grp = l_groups[l_i]
            if ac <= 0 or not grp:
                return ""
            need_r = any(not (m_i == 0 and im.b0_is_one) for m_i in grp)
            unroll_dir = "#pragma unroll" if ac <= 12 else "#pragma unroll 4"
            dot_terms = [
                f"sd[{m_i * n_c} + c] * {'1.0f' if (m_i == 0 and im.b0_is_one) else f'b_loc[{m_i}]'}"
                for m_i in grp
            ]
            dot_expr = " + ".join(dot_terms)
            gb_lines = "\n".join(
                f"        g_b[{m_i}] = fmaf(sd[{m_i * n_c} + c], R_l, g_b[{m_i}]);"
                for m_i in grp
                if not (m_i == 0 and im.b0_is_one)
            )
            indent = "      " if l_i == 0 else "        "
            lines = [
                f"{indent}{unroll_dir}",
                f"{indent}for (int c = 0; c < {ac}; ++c) {{",
                f"{indent}  const float4 sc = __ldg(sp_base + {l_i * n_c} + c);",
            ]
            if need_r:
                lines.append(
                    f"{indent}  const float R_l = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);"
                )
            lines.append(
                f"{indent}  const float dR_l = fmaf(sp_dt, fmaf(3.0f * sc.w, sp_dt, 2.0f * sc.z), sc.y) * inv_step_eff;"
            )
            lines.append(f"{indent}  g_x_e = fmaf(({dot_expr}), dR_l, g_x_e);")
            if gb_lines:
                for gl in gb_lines.splitlines():
                    lines.append(f"{indent}  {gl.strip()}")
            lines.append(f"{indent}}}")
            return "\n".join(lines)

        smem_l0_loop = _emit_smem_dacc_l_loop(0)
        smem_lang_loops = "\n".join(
            s for l_i in range(1, n_l) if (s := _emit_smem_dacc_l_loop(l_i))
        )
        smem_spl_idx_fwd = _emit_bss_spline_idx(to_smem=False, with_deriv=False)
        smem_spl_idx = _emit_bss_spline_idx(to_smem=False, with_deriv=True)
        bwd_extra_consts = f"  constexpr int kAtomStride = {bwd_atom_stride};\n"
        bwd_shared_decls = "  __shared__ float smem_dacc[kSwPerBlk][kAtomStride];\n"
        bwd_load_and_loop = f"""  float* sd = &smem_dacc[sw_id][0];
  const float* in_i = d_dAcc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kSubW) {{
    sd[idx] = __ldg(in_i + idx);
  }}
  __syncwarp(sub_mask);

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  // 1-thread-per-edge loop: zero per-edge warp shuffles and zero inner-loop syncs.
  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < kRcutSq) {{
{_emit_bss_smem_edge_prelude(smem_spl_idx)}
      float g_x_e = 0.0f;
      float g_b[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) g_b[m] = 0.0f;
{smem_l0_loop}
      if (do_ang) {{
{smem_lang_loops}
      }}
      float gx = 0.0f, gy = 0.0f, gz = 0.0f;
      if (do_ang) {{
        {prefix}bss_inline_edge_bwd(dx, dy, dz, ti, tj, static_arena, g_x_e, g_b, gx, gy, gz);
      }} else {{
{rad_only_bwd_fast}
      }}
{edge_fv_accum}
    }}
  }}"""
    else:
        smem_spl_idx_fwd = ""
        bwd_extra_consts = f"  constexpr int kCIters = {c_iters};\n"
        bwd_shared_decls = (
            "  __shared__ float smem_b[kSwPerBlk][kSubW][kM];\n"
            "  __shared__ int32_t smem_spi[kSwPerBlk][kSubW];\n"
            "  __shared__ float smem_spdt[kSwPerBlk][kSubW];\n"
            "  __shared__ float smem_dx[kSwPerBlk][kSubW];\n"
            "  __shared__ uint8_t smem_flg[kSwPerBlk][kSubW];\n"
        )
        bwd_load_and_loop = f"""  float dacc[kCIters][kM];
  const float* in_i = d_dAcc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int ci = 0; ci < kCIters; ++ci) {{
    const int c = l_sub + ci * kSubW;
    if (c < kC) {{
      #pragma unroll
      for (int m = 0; m < kM; ++m) dacc[ci][m] = __ldg(in_i + m * kC + c);
    }} else {{
      #pragma unroll
      for (int m = 0; m < kM; ++m) dacc[ci][m] = 0.0f;
    }}
  }}

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int32_t e_base = beg + s * kSubW; e_base < end; e_base += kSplit * kSubW) {{
    const int32_t e = e_base + l_sub;
    uint8_t flg = 0u;
    int32_t j = 0;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f, r2 = 0.0f;
    int64_t tj = 0;
{_emit_bss_batched_edge_eval(spl_idx_bwd, declare_locals=False)}
    smem_flg[sw_id][l_sub] = flg;
    __syncwarp(sub_mask);
    if (!__any_sync(sub_mask, flg != 0u)) continue;

    for (int k = 0; k < kSubW; ++k) {{
      const uint8_t fk = smem_flg[sw_id][k];
      if (!fk) continue;
      const bool do_ang = (fk & 2u) != 0u;
      const bool sp_in = (fk & 4u) != 0u;
      const int32_t sp_i = smem_spi[sw_id][k];
      const float sp_dt = smem_spdt[sw_id][k];
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
      float dx_v = 0.0f;
      float db_v[kM];
      #pragma unroll
      for (int m = 0; m < kM; ++m) db_v[m] = 0.0f;
      #pragma unroll
      for (int ci = 0; ci < kCIters; ++ci) {{
        const int c = l_sub + ci * kSubW;
        if (c < kC) {{
          float R_l[{n_l}], dR_l[{n_l}];
{bwd_l0_spl}
          dx_v = fmaf(({bwd_dot_l0_expr}), dR_l[0], dx_v);
{bwd_db_l0_str}
          if (do_ang) {{
{bwd_lang_spl}
{bwd_ang_dot_str}
{bwd_db_ang_str}
          }}
        }}
      }}
{shfl_dx}
{shfl_db_l0_str}
      if (do_ang) {{
{shfl_db_ang_str}
      }}
      if (l_sub == 0) {{
        smem_dx[sw_id][k] = dx_v;
{chr(10).join(store_db_l0_lines)}
        if (do_ang) {{
{chr(10).join(store_db_ang_lines)}
        }}
      }}
    }}
    __syncwarp(sub_mask);

    if (flg != 0u) {{
      const float g_x_e = smem_dx[sw_id][l_sub];
      float gx = 0.0f, gy = 0.0f, gz = 0.0f;
      if ((flg & 2u) != 0u) {{
        {prefix}bss_inline_edge_bwd(
            dx, dy, dz, ti, tj, static_arena, g_x_e, &smem_b[sw_id][l_sub][0], gx, gy, gz);
      }} else {{
{rad_only_bwd_fast}
      }}
{edge_fv_accum}
    }}
    __syncwarp(sub_mask);
  }}"""

    bwd_epilogue = emit_bwd_subwarp_force_virial_epilogue(
        sub_w_expr="kSubW", block_threads=bwd_block_threads
    )
    bwd_kernel_code = f"""
template <int kSplit, bool kVirial, bool kAtomVirial>
__global__ void __launch_bounds__({bwd_block_threads}) {prefix}bss_inline_bwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ d_dAcc,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6,
    double* __restrict__ d_atom_virial6) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  constexpr int kSubW = {bwd_sub_w};
  constexpr int kSwPerBlk = {bwd_sw_per_blk};
{bwd_extra_consts}  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = {bwd_sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;

{bwd_shared_decls}  double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
  if (i < n_nodes) {{
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

{bwd_load_and_loop}

{bwd_epilogue}
}}"""

    if use_smem_acc_fwd:

        def _emit_smem_acc_fwd_l_loop(l_i: int) -> str:
            ac = im.active_c_by_l[l_i]
            grp = l_groups[l_i]
            if ac <= 0 or not grp:
                return ""
            unroll_dir = "#pragma unroll" if ac <= 8 else "#pragma unroll 4"
            indent = "      " if l_i == 0 else "        "
            lines = [
                f"{indent}{unroll_dir}",
                f"{indent}for (int c = 0; c < {ac}; ++c) {{",
                f"{indent}  const float4 sc = __ldg(sp_base + {l_i * n_c} + c);",
                f"{indent}  const float R_l = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);",
            ]
            for m_i in grp:
                b_val = "1.0f" if (m_i == 0 and im.b0_is_one) else f"b_loc[{m_i}]"
                lines.append(
                    f"{indent}  atomicAdd(sa + {m_i * n_c} + c, R_l * {b_val});"
                )
            lines.append(f"{indent}}}")
            return "\n".join(lines)

        smem_fwd_l0_loop = _emit_smem_acc_fwd_l_loop(0)
        smem_fwd_lang_loops = "\n".join(
            s for l_i in range(1, n_l) if (s := _emit_smem_acc_fwd_l_loop(l_i))
        )
        fwd_extra_consts = f"  constexpr int kAtomStride = {bwd_atom_stride};\n"
        fwd_mask_expr = bwd_sub_mask_expr
        fwd_body_and_store = f"""  __shared__ float smem_acc[kSwPerBlk][kAtomStride];
  float* sa = &smem_acc[sw_id][0];
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kSubW) {{
    sa[idx] = 0.0f;
  }}
  __syncwarp(sub_mask);

  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < kRcutSq) {{
{_emit_bss_smem_edge_prelude(smem_spl_idx_fwd)}
{smem_fwd_l0_loop}
      if (do_ang) {{
{smem_fwd_lang_loops}
      }}
    }}
  }}
  __syncwarp(sub_mask);

  float* out_i = d_Acc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kSubW) {{
    if constexpr (kSplit == 1) {{
      out_i[idx] = sa[idx];
    }} else {{
      atomicAdd(out_i + idx, sa[idx]);
    }}
  }}"""
    else:
        fwd_extra_consts = f"  constexpr int kCIters = {c_iters};\n"
        fwd_mask_expr = sub_mask_expr
        fwd_body_and_store = f"""  float acc[kCIters][kM];
  #pragma unroll
  for (int ci = 0; ci < kCIters; ++ci) {{
    #pragma unroll
    for (int m = 0; m < kM; ++m) acc[ci][m] = 0.0f;
  }}

  __shared__ float smem_b[kSwPerBlk][kSubW][kM];
  __shared__ int32_t smem_spi[kSwPerBlk][kSubW];
  __shared__ float smem_spdt[kSwPerBlk][kSubW];
  __shared__ uint8_t smem_flg[kSwPerBlk][kSubW];

  for (int32_t e_base = beg + s * kSubW; e_base < end; e_base += kSplit * kSubW) {{
    const int32_t e = e_base + l_sub;
    uint8_t flg = 0u;
{_emit_bss_batched_edge_eval(spl_idx_fwd, declare_locals=True)}
    smem_flg[sw_id][l_sub] = flg;
    __syncwarp(sub_mask);
    if (!__any_sync(sub_mask, flg != 0u)) continue;

    for (int k = 0; k < kSubW; ++k) {{
      const uint8_t fk = smem_flg[sw_id][k];
      if (!fk) continue;
      const bool do_ang = (fk & 2u) != 0u;
      const int32_t sp_i = smem_spi[sw_id][k];
      const float sp_dt = smem_spdt[sw_id][k];
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
{fwd_body_str}
    }}
    __syncwarp(sub_mask);
  }}

  float* out_i = d_Acc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int ci = 0; ci < kCIters; ++ci) {{
    const int c = l_sub + ci * kSubW;
    if (c < kC) {{
      if constexpr (kSplit == 1) {{
        #pragma unroll
        for (int m = 0; m < kM; ++m) out_i[m * kC + c] = acc[ci][m];
      }} else {{
        #pragma unroll
        for (int m = 0; m < kM; ++m) atomicAdd(out_i + m * kC + c, acc[ci][m]);
      }}
    }}
  }}"""

    fwd_kernel_code = f"""template <int kSplit>
__global__ void __launch_bounds__({fwd_block_threads}) {prefix}bss_inline_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float* __restrict__ d_Acc) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  constexpr int kSubW = {fwd_sub_w};
  constexpr int kSwPerBlk = {fwd_sw_per_blk};
{fwd_extra_consts}  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = {fwd_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

{fwd_body_and_store}
}}"""

    code = f"""
namespace {prefix}bss_inline {{

__device__ __forceinline__ void {prefix}bss_inline_edge_x_only(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float& out_x) {{
  {chr(10).join("  " + s for s in xonly_stmts)}
  out_x = {x_expr_only};
}}

__device__ __forceinline__ void {prefix}bss_inline_edge_fwd(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float& out_x, float* out_b) {{
  {chr(10).join("  " + s for s in fwd_stmts)}
  out_x = {x_expr_fwd};
{b_out_assign}
}}

__device__ __forceinline__ void {prefix}bss_inline_edge_bwd(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float g_x_in, const float* g_b_in,
    float& out_gx, float& out_gy, float& out_gz) {{
  {chr(10).join("  " + s for s in bwd_stmts)}
  out_gx = {eg_exprs[0]};
  out_gy = {eg_exprs[1]};
  out_gz = {eg_exprs[2]};
}}

__device__ __forceinline__ void {prefix}bss_inline_edge_bwd_x_only(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float g_x_in,
    float& out_gx, float& out_gy, float& out_gz) {{
  {chr(10).join("  " + s for s in bwd_xonly_stmts)}
  out_gx = {eg_xonly_exprs[0]};
  out_gy = {eg_xonly_exprs[1]};
  out_gz = {eg_xonly_exprs[2]};
}}

{fwd_kernel_code}
{bwd_kernel_code}

}} // namespace {prefix}bss_inline
"""

    split_schedule = ((384, 8), (1024, 4), (4096, 2), (None, 1))
    fwd_launch = emit_fwd_host_launch(
        buf_decls=f"    float* out_acc = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);",
        memsets=f"        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);",
        check_col_idx=False,
        thresholds_splits=split_schedule,
        call_fn=lambda split_k: (
            f"        const int blocks = ({'n_nodes * ' + str(split_k) if split_k > 1 else 'n_nodes'} + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};\n"
            f"        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<{split_k}><<<blocks, {fwd_block_threads}, 0, stream>>>(\n"
            f"            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);"
        ),
    )

    bwd_launch = emit_bwd_host_launch(
        kernel_qual=f"{prefix}bss_inline::{prefix}bss_inline_bwd_csr",
        in_decls=f"    const float* in_dacc = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);",
        check_col_idx=False,
        guard_virial_ptrs=False,
        thresholds_splits=split_schedule,
        sw_per_blk=bwd_sw_per_blk,
        block_threads=bwd_block_threads,
        args="n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.d_atom_virial6",
    )

    return code, fwd_launch, bwd_launch
