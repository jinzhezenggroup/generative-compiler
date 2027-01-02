"""Device read-expression and per-step CUDA statement emitters for dynamic TensorIR.

Consumes planning/index helpers from
:mod:`generative_compiler.tensor.cuda_resident_dynamic_plan` and feeds
:mod:`generative_compiler.tensor.cuda_resident_dynamic_emit`.
"""

from __future__ import annotations

import math
import re
import typing

from ...backends.cpu.cpu_resident_emit import (
    _accumulation_dtype,
    _ctype,
    _zero,
)
from ...ir.dynamic_symbolic import (
    SymDim,
    _sym_product,
)
from ...ir.ir import BINARY_TRANSCENDENTALS, COMPARISONS, TRANSCENDENTALS
from .cuda_resident_dynamic_plan import (
    _cuda_cast,
    _cuda_div_nonneg,
    _cuda_lit,
    _cuda_mod_nonneg,
    _cuda_sym_coord,
    _cuda_sym_expr,
    _cuda_sym_flat,
    _emit_cuda_rational_power,
    _hbm_node_offset_expr,
    _leading_sym_axis,
    _local_eff_shape,
    _nonlead_sym_layout,
)


def _const_numeric_val(v: typing.Any) -> float | None:
    """Return finite float value for a uniform constant entry, or None."""
    if isinstance(v, tuple) and len(v) == 2:
        num, den = v
        if den == 0:
            return None
        return float(num) / float(den)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def _is_strictly_positive_step(
    step_idx: int,
    plan: typing.Any,
    uniform_constants: typing.Mapping[int, typing.Any],
) -> bool:
    """Return True if ``step_idx`` is statically proven strictly positive (> 0).

    Detects sums of non-negative terms (e.g. ``1.0 + exp(y)`` in sigmoid/SiLU/
    softmax or ``eps + x*x`` in RMSNorm/distance) where at least one constant
    term is strictly positive and all remaining terms are provably >= 0.
    """
    if step_idx in uniform_constants:
        c = _const_numeric_val(uniform_constants[step_idx])
        return c is not None and c > 0.0
    st = plan.steps[step_idx]
    nd = st.node
    if nd.op == "add":
        has_pos_const = False
        for ch, cf in zip(st.inputs, nd.attrs["coefficients"], strict=True):
            cf_v = _const_numeric_val(cf)
            if cf_v is None or cf_v == 0.0:
                continue
            if ch in uniform_constants:
                c_v = _const_numeric_val(uniform_constants[ch])
                if c_v is None:
                    return False
                prod = cf_v * c_v
                if prod < 0.0:
                    return False
                if prod > 0.0:
                    has_pos_const = True
                continue
            if cf_v < 0.0:
                return False
            ch_st = plan.steps[ch]
            ch_op = ch_st.node.op
            if ch_op in ("exp", "square", "abs"):
                continue
            if (
                ch_op == "multiply"
                and len(ch_st.inputs) == 2
                and ch_st.inputs[0] == ch_st.inputs[1]
            ):
                continue
            return False
        return has_pos_const
    return False


def _emit_cuda_divide(
    num_step: int,
    den_step: int,
    idx_expr: str,
    *,
    dtype: str,
    plan: typing.Any,
    uniform_constants: typing.Mapping[int, typing.Any],
    rd_fn: typing.Callable[[int, str], str],
) -> str:
    """Emit fast exact CUDA division using algebraic denominator analysis."""
    if den_step in uniform_constants:
        c = _const_numeric_val(uniform_constants[den_step])
        if c is not None and c != 0.0:
            if dtype == "float32":
                return (
                    f"(({rd_fn(num_step, idx_expr)}) * ({_cuda_lit(dtype, 1.0 / c)}))"
                )
            return f"(({rd_fn(num_step, idx_expr)}) / ({_cuda_lit(dtype, c)}))"
    if _is_strictly_positive_step(den_step, plan, uniform_constants):
        if dtype == "float32":
            return (
                f"__fdividef({rd_fn(num_step, idx_expr)}, {rd_fn(den_step, idx_expr)})"
            )
        return f"(({rd_fn(num_step, idx_expr)}) / ({rd_fn(den_step, idx_expr)}))"
    return f"gqc_safe_div({rd_fn(num_step, idx_expr)}, {rd_fn(den_step, idx_expr)})"


def _cse_ldg_expr(
    expr: str,
    preamble: list[str],
    tmp_counter: list[int],
) -> str:
    """Hoist repeated in-bounds ``__ldg(...)`` subexpressions into local registers.

    Many activation backward formulas (e.g. clamped SiLU/SwiGLU) reference the
    same dynamic element multiple times across ternary branches; hoisting
    identical ``node_i``/``row_i``-indexed ``__ldg(...)`` reads once per loop
    body eliminates redundant texture/L1 instructions and prevents NVCC from
    re-issuing duplicate global loads across predicated branches.
    """
    if expr.count("__ldg(") < 2:
        return expr
    cur = expr
    for _ in range(16):
        counts: dict[str, int] = {}
        order: list[str] = []
        pos = 0
        n = len(cur)
        while pos < n:
            idx = cur.find("__ldg(", pos)
            if idx < 0:
                break
            depth = 0
            end = idx + 5
            while end < n:
                ch = cur[end]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end += 1
                        break
                end += 1
            if depth == 0:
                sub = cur[idx:end]
                if (
                    "?" not in sub
                    and "rm_" not in sub
                    and (
                        "static_cast<size_t>(node_i)" in sub
                        or "static_cast<size_t>(row_i)" in sub
                        or sub.startswith("__ldg(dyn_offs +")
                    )
                ):
                    if sub not in counts:
                        order.append(sub)
                    counts[sub] = counts.get(sub, 0) + 1
            pos = idx + 6
        dups = [s for s in order if counts[s] >= 2]
        if not dups:
            break
        target = min(dups, key=lambda s: len(s))
        tid = tmp_counter[0]
        tmp_counter[0] += 1
        vname = f"_ld_{tid}"
        preamble.append(f"const auto {vname} = {target};")
        cur = cur.replace(target, vname)
    return cur


def _collapse_nodelocal_view_chain(
    step_idx: int,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    node_sym: str,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    smem_offsets: typing.Mapping[int, int] | None,
    local_vars: typing.Mapping[int, str] | None,
    smem_inlines: typing.AbstractSet[int] | None,
) -> tuple[int, tuple[int, ...] | None] | None:
    """Detect virtual transpose/reshape chains inside NodeLocal that collapse to identity or static perm.

    When a virtual chain like ``(N, D, C) -> transpose(1,0,2) -> reshape(D, N*C) ->
    reshape(D, N, C) -> transpose(1,0,2)`` appears inside a per-row NodeLocal kernel,
    naive per-op coordinate reconstruction introduces 64-bit divisions and modulos by
    ``sym_N`` inside inner unrolled loops. By verifying row-invariance and exact index
    equivalence across two distinct symbolic extents (``N=7`` and ``N=13``) and two
    distinct rows (``r=0`` and ``r=1``), we prove mathematically that the chain maps
    ``(row, j) -> (row, j_map[j])`` independently of ``N``, collapsing identity chains
    to direct ``leaf[j]`` reads and static intra-row permutations to 32-bit math.
    """
    top_sh = sym_shapes[step_idx]
    if (
        not top_sh
        or top_sh[0] != SymDim(node_sym, 1)
        or not all(d.is_static for d in top_sh[1:])
    ):
        return None
    w_top = 1
    for d in top_sh[1:]:
        w_top *= int(d.factor)
    if w_top <= 0 or w_top > 1024:
        return None

    chain: list[int] = []
    cur = step_idx
    has_transpose = False
    while True:
        if cur in uniform_constants or cur in table_offsets:
            return None
        if local_vars is not None and cur in local_vars:
            break
        if smem_offsets is not None and cur in smem_offsets:
            break
        st = plan.steps[cur]
        is_mat = (
            not st.virtual
            and (smem_inlines is None or cur not in smem_inlines)
            and (cur in dyn_slot_id or cur in static_offsets)
        )
        if is_mat:
            break
        op = st.node.op
        if op not in ("transpose", "reshape", "stop_gradient") or len(st.inputs) != 1:
            return None
        if op == "transpose":
            has_transpose = True
        chain.append(cur)
        cur = st.inputs[0]
        if len(chain) > 16:
            return None

    if not has_transpose or len(chain) < 2:
        return None
    leaf = cur
    leaf_sh = sym_shapes[leaf]
    if (
        not leaf_sh
        or leaf_sh[0] != SymDim(node_sym, 1)
        or not all(d.is_static for d in leaf_sh[1:])
    ):
        return None
    w_leaf = 1
    for d in leaf_sh[1:]:
        w_leaf *= int(d.factor)
    if w_leaf != w_top:
        return None

    # Pre-check that every step in the chain only involves static dims or node_sym.
    chain_steps_info: list[
        tuple[str, tuple[SymDim, ...], tuple[SymDim, ...], tuple[int, ...] | None]
    ] = []
    for s in chain:
        sh_s = sym_shapes[s]
        ch_s = plan.steps[s].inputs[0]
        sh_ch = sym_shapes[ch_s]
        if any(not d.is_static and d.sym != node_sym for d in sh_s):
            return None
        if any(not d.is_static and d.sym != node_sym for d in sh_ch):
            return None
        op_s = plan.steps[s].node.op
        inv_perm: tuple[int, ...] | None = None
        if op_s == "transpose":
            axes = tuple(int(ax) for ax in plan.steps[s].node.attrs["axes"])
            inv = [0] * len(axes)
            for out_ax, in_ax in enumerate(axes):
                inv[in_ax] = out_ax
            inv_perm = tuple(inv)
        chain_steps_info.append((op_s, sh_s, sh_ch, inv_perm))

    def _concrete_shape(sh: tuple[SymDim, ...], n_val: int) -> tuple[int, ...]:
        return tuple(
            int(d.factor) if d.is_static else int(d.factor) * n_val for d in sh
        )

    def _eval_chain(row_val: int, j_val: int, n_val: int) -> tuple[int, int]:
        idx = row_val * w_top + j_val
        for op_s, sh_s, sh_ch, inv_perm in chain_steps_info:
            if op_s == "transpose" and inv_perm is not None:
                c_sh = _concrete_shape(sh_s, n_val)
                coords = [0] * len(c_sh)
                rem = idx
                for ax in range(len(c_sh) - 1, -1, -1):
                    coords[ax] = rem % c_sh[ax]
                    rem //= c_sh[ax]
                ch_sh = _concrete_shape(sh_ch, n_val)
                idx = 0
                for pos, dim_v in zip(inv_perm, ch_sh, strict=True):
                    idx = idx * dim_v + coords[pos]
        return idx // w_leaf, idx % w_leaf

    j_map: list[int] = []
    is_identity = True
    for j_v in range(w_top):
        r0_7, j0_7 = _eval_chain(0, j_v, 7)
        if r0_7 != 0:
            return None
        r1_7, j1_7 = _eval_chain(1, j_v, 7)
        if r1_7 != 1 or j1_7 != j0_7:
            return None
        r0_13, j0_13 = _eval_chain(0, j_v, 13)
        if r0_13 != 0 or j0_13 != j0_7:
            return None
        r1_13, j1_13 = _eval_chain(1, j_v, 13)
        if r1_13 != 1 or j1_13 != j0_7:
            return None
        j_map.append(j0_7)
        if j0_7 != j_v:
            is_identity = False

    if is_identity:
        return leaf, None
    return leaf, tuple(j_map)


_SIMPLE_IDX_RE = re.compile(r"^[A-Za-z_]\w*$|^\d+[uUL]*$")


def _is_simple_idx_expr(expr: str) -> bool:
    """Return True if ``expr`` is a bare identifier or integer literal."""
    return bool(_SIMPLE_IDX_RE.fullmatch(expr.strip()))


def _hoist_coord_exprs(
    coords: list[str],
    *,
    idx_ty: str,
    preamble: list[str],
    tmp_counter: list[int],
    skip_axes: typing.AbstractSet[int] = frozenset(),
) -> list[str]:
    """Hoist non-trivial coordinate expressions into local ``const`` temporaries.

    Prevents repeated runtime integer divisions/modulos inside ``scatter_add``,
    ``reduce``, and multi-branch ``concat`` bodies.
    """
    out: list[str] = []
    for ax, ce in enumerate(coords):
        if ax in skip_axes or _is_simple_idx_expr(ce):
            out.append(ce)
            continue
        if "/" in ce or "%" in ce or "*" in ce:
            cid = tmp_counter[0]
            tmp_counter[0] += 1
            cv = f"hc_{cid}"
            preamble.append(f"const {idx_ty} {cv} = static_cast<{idx_ty}>({ce});")
            out.append(cv)
        else:
            out.append(ce)
    return out


def _decompose_linear_coords(
    linear: str,
    eff_shape: tuple[SymDim, ...],
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool,
    preamble: list[str],
    tmp_counter: list[int],
) -> list[str]:
    """Decompose ``linear`` into per-axis coordinates with shared div/rem reuse.

    When ``eff_shape`` contains a symbolic stride (e.g. ``(K, E)`` or ``(B, K, E)``),
    emits a single ``q = rem / stride`` followed by ``rem = rem - q * stride`` so
    runtime symbolic modulo never emits a second software integer division.
    """
    rank = len(eff_shape)
    if rank == 0:
        return []
    has_sym_stride = any(
        not _sym_product(eff_shape[ax + 1 :]).is_static for ax in range(rank - 1)
    )
    if not has_sym_stride:
        return [
            _cuda_sym_coord(linear, eff_shape, ax, sym_ids, use_i32=use_i32)
            for ax in range(rank)
        ]
    idx_ty = "unsigned int" if use_i32 else "int64_t"
    zero_lit = "0u" if use_i32 else "0LL"
    coords: list[str] = [zero_lit] * rank
    rem_var = linear
    for ax in range(rank):
        ext = eff_shape[ax]
        if ext.is_static and ext.factor == 1:
            coords[ax] = zero_lit
            continue
        stride = _sym_product(eff_shape[ax + 1 :])
        if stride.is_static and stride.factor == 1:
            coords[ax] = rem_var
            break
        q_expr = _cuda_div_nonneg(rem_var, stride, sym_ids, use_i32=use_i32)
        qid = tmp_counter[0]
        tmp_counter[0] += 1
        q_var = f"dc_{qid}"
        preamble.append(f"const {idx_ty} {q_var} = static_cast<{idx_ty}>({q_expr});")
        coords[ax] = q_var
        has_later_nonunit = any(
            not (eff_shape[k].is_static and eff_shape[k].factor == 1)
            for k in range(ax + 1, rank)
        )
        if has_later_nonunit:
            rid = tmp_counter[0]
            tmp_counter[0] += 1
            r_var = f"dr_{rid}"
            st_e = _cuda_sym_expr(stride, sym_ids, use_i32=use_i32)
            preamble.append(
                f"const {idx_ty} {r_var} = static_cast<{idx_ty}>(({rem_var}) - ({q_var}) * ({st_e}));"
            )
            rem_var = r_var
    return coords


def _reshape_coords_hint(
    in_shape: tuple[SymDim, ...],
    in_coords: tuple[str, ...],
    out_shape: tuple[SymDim, ...],
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool,
) -> tuple[tuple[SymDim, ...], tuple[str, ...]] | None:
    """Propagate unpacked coordinates across a ``reshape`` when symbolic axes match.

    Strips identical leading and trailing dimensions (preserving symbolic
    coordinates untouched) and re-factors only static middle dimensions using
    compile-time constant arithmetic.
    """
    if in_shape == out_shape:
        return out_shape, in_coords
    n_in = len(in_shape)
    n_out = len(out_shape)
    pref = 0
    while pref < n_in and pref < n_out and in_shape[pref] == out_shape[pref]:
        pref += 1
    suff = 0
    while (
        suff < (n_in - pref)
        and suff < (n_out - pref)
        and in_shape[n_in - 1 - suff] == out_shape[n_out - 1 - suff]
    ):
        suff += 1
    in_mid_sh = in_shape[pref : n_in - suff]
    out_mid_sh = out_shape[pref : n_out - suff]
    if not all(d.is_static for d in in_mid_sh) or not all(
        d.is_static for d in out_mid_sh
    ):
        return None
    in_mid_c = list(in_coords[pref : n_in - suff])
    if not out_mid_sh:
        out_mid_c: list[str] = []
    elif len(in_mid_sh) == 1 and len(out_mid_sh) == 1:
        out_mid_c = in_mid_c
    else:
        mid_flat = _cuda_sym_flat(in_mid_c, in_mid_sh, sym_ids, use_i32=use_i32)
        out_mid_c = [
            _cuda_sym_coord(mid_flat, out_mid_sh, ax, sym_ids, use_i32=use_i32)
            for ax in range(len(out_mid_sh))
        ]
    pref_c = list(in_coords[:pref])
    suff_c = list(in_coords[n_in - suff :]) if suff > 0 else []
    return out_shape, (*pref_c, *out_mid_c, *suff_c)


def _emit_device_read_expr(
    step_idx: int,
    flat_expr: str,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    smem_offsets: typing.Mapping[int, int] | None,
    node_var: str | None,
    node_sym: str | None,
    local_vars: typing.Mapping[int, str] | None = None,
    node_invariant_widths: typing.Mapping[int, int] | None = None,
    use_dyn_offs_ptr: bool = False,
    smem_inlines: frozenset[int] = frozenset(),
    fp16_dyn_steps: frozenset[int] = frozenset(),
    lowp_is_bf16: bool = False,
    allow_ldg: bool = True,
    mutable_static_steps: frozenset[int] = frozenset(),
    force_i32: bool = False,
    coords_hint: tuple[tuple[SymDim, ...], tuple[str, ...]] | None = None,
    transposed_ns_slots: typing.Mapping[int, tuple[int, SymDim]] | None = None,
    tmp_counter: list[int],
    preamble: list[str],
) -> str:
    """Recursively emit a CUDA expression reading element ``flat_expr`` of ``step_idx``."""
    step = plan.steps[step_idx]
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)

    if local_vars is not None and step_idx in local_vars:
        lv = local_vars[step_idx]
        return lv.replace("{z}", flat_expr) if "{z}" in lv else lv

    if step_idx in uniform_constants:
        return _cuda_lit(dtype, uniform_constants[step_idx])

    if not step.virtual and step_idx not in smem_inlines:
        if smem_offsets is not None and step_idx in smem_offsets:
            # In NodeLocal SMEM mode, flat_expr is local index inside node `node_var`.
            if dtype == "bool":
                return f"(sm_node[{smem_offsets[step_idx]} + ({flat_expr})] != 0.0f)"
            return f"sm_node[{smem_offsets[step_idx]} + ({flat_expr})]"
        if step_idx in dyn_slot_id:
            slot = dyn_slot_id[step_idx]
            off_e = (
                f"__ldg(dyn_offs + {slot})" if use_dyn_offs_ptr else f"dyn_off_{slot}"
            )
            if transposed_ns_slots is not None and step_idx in transposed_ns_slots:
                n_tr_ext, s_tr_dim = transposed_ns_slots[step_idx]
                _, eff_tr = _local_eff_shape(
                    sym_shapes[step_idx], node_sym if node_var is not None else None
                )
                tr_i32 = force_i32
                s_tr_e = _cuda_sym_expr(s_tr_dim, sym_ids, use_i32=tr_i32)
                if (
                    node_var is not None
                    and node_sym is not None
                    and s_tr_dim.sym == node_sym
                ):
                    phys_off = f"(static_cast<size_t>({flat_expr}) * static_cast<size_t>({_cuda_sym_expr(s_tr_dim, sym_ids, use_i32=False)}) + static_cast<size_t>({node_var}))"
                elif (
                    coords_hint is not None
                    and coords_hint[0] == eff_tr
                    and len(eff_tr) == 2
                ):
                    s_c_tr, n_c_tr = coords_hint[1]
                    phys_off = f"((({n_c_tr}) * ({s_tr_e})) + ({s_c_tr}))"
                else:
                    n_dim_tr = SymDim(None, n_tr_ext)
                    n_c_tr = _cuda_mod_nonneg(
                        flat_expr, n_dim_tr, sym_ids, use_i32=tr_i32
                    )
                    s_c_tr = _cuda_div_nonneg(
                        flat_expr, n_dim_tr, sym_ids, use_i32=tr_i32
                    )
                    phys_off = f"((({n_c_tr}) * ({s_tr_e})) + ({s_c_tr}))"
                if step_idx in fp16_dyn_steps and dtype == "float32":
                    lp_ty = "__nv_bfloat16" if lowp_is_bf16 else "__half"
                    lp_fn = "__bfloat162float" if lowp_is_bf16 else "__half2float"
                    if allow_ldg:
                        return f"{lp_fn}(gqc_ldg_lowp(reinterpret_cast<const {lp_ty}*>(dyn_arena + {off_e}) + ({phys_off})))"
                    return f"{lp_fn}(reinterpret_cast<const {lp_ty}*>(dyn_arena + {off_e})[{phys_off}])"
                if allow_ldg and dtype in ("float32", "float64", "int64"):
                    return f"__ldg(reinterpret_cast<const {ty}*>(dyn_arena + {off_e}) + ({phys_off}))"
                return f"reinterpret_cast<const {ty}*>(dyn_arena + {off_e})[{phys_off}]"
            if (
                node_var is not None
                and node_sym is not None
                and _sym_product(sym_shapes[step_idx]).sym == node_sym
            ):
                nl_lay = _nonlead_sym_layout(sym_shapes[step_idx], node_sym)
                eff_flat = flat_expr
                if (
                    nl_lay is not None
                    and nl_lay[1] > 1
                    and not re.fullmatch(r"[A-Za-z_]\w*|\d+[uUL]*", flat_expr.strip())
                ):
                    nl_tid = tmp_counter[0]
                    tmp_counter[0] += 1
                    eff_flat = f"nl_f_{nl_tid}"
                    preamble.append(
                        f"const size_t {eff_flat} = static_cast<size_t>({flat_expr});"
                    )
                hbm_off = _hbm_node_offset_expr(
                    node_var, eff_flat, sym_shapes[step_idx], node_sym, sym_ids
                )
                if step_idx in fp16_dyn_steps and dtype == "float32":
                    lp_ty = "__nv_bfloat16" if lowp_is_bf16 else "__half"
                    lp_fn = "__bfloat162float" if lowp_is_bf16 else "__half2float"
                    if allow_ldg:
                        return f"{lp_fn}(gqc_ldg_lowp(reinterpret_cast<const {lp_ty}*>(dyn_arena + {off_e}) + ({hbm_off})))"
                    return f"{lp_fn}(reinterpret_cast<const {lp_ty}*>(dyn_arena + {off_e})[{hbm_off}])"
                if allow_ldg and dtype in ("float32", "float64", "int64"):
                    return f"__ldg(reinterpret_cast<const {ty}*>(dyn_arena + {off_e}) + ({hbm_off}))"
                return f"reinterpret_cast<const {ty}*>(dyn_arena + {off_e})[{hbm_off}]"
            if step_idx in fp16_dyn_steps and dtype == "float32":
                lp_ty = "__nv_bfloat16" if lowp_is_bf16 else "__half"
                lp_fn = "__bfloat162float" if lowp_is_bf16 else "__half2float"
                if allow_ldg:
                    return f"{lp_fn}(gqc_ldg_lowp(reinterpret_cast<const {lp_ty}*>(dyn_arena + {off_e}) + ({flat_expr})))"
                return f"{lp_fn}(reinterpret_cast<const {lp_ty}*>(dyn_arena + {off_e})[{flat_expr}])"
            if allow_ldg and dtype in ("float32", "float64", "int64"):
                return f"__ldg(reinterpret_cast<const {ty}*>(dyn_arena + {off_e}) + ({flat_expr}))"
            return f"reinterpret_cast<const {ty}*>(dyn_arena + {off_e})[{flat_expr}]"
        off = static_offsets[step_idx]
        idx_e = flat_expr
        if (
            node_invariant_widths is not None
            and step_idx in node_invariant_widths
            and node_var is None
        ):
            idx_e = f"(({flat_expr}) % {node_invariant_widths[step_idx]}LL)"
        if dtype in ("float32", "float64", "int64") and (
            step_idx not in mutable_static_steps
        ):
            return f"__ldg(reinterpret_cast<const {ty}*>(static_arena + {off}ULL) + ({idx_e}))"
        return f"reinterpret_cast<const {ty}*>(static_arena + {off}ULL)[{idx_e}]"

    # Virtual or SMEM-inlined step: inline evaluation by reconstructing coordinates from flat_expr.
    args = step.inputs
    a = node.attrs
    if (
        node_var is not None
        and node_sym is not None
        and node.op in ("transpose", "reshape", "stop_gradient")
    ):
        collapsed = _collapse_nodelocal_view_chain(
            step_idx,
            plan=plan,
            sym_shapes=sym_shapes,
            node_sym=node_sym,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            local_vars=local_vars,
            smem_inlines=smem_inlines,
        )
        if collapsed is not None:
            leaf_idx, j_perm = collapsed
            if j_perm is None:
                return _emit_device_read_expr(
                    leaf_idx,
                    flat_expr,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    lowp_is_bf16=lowp_is_bf16,
                    allow_ldg=allow_ldg,
                    force_i32=force_i32,
                    transposed_ns_slots=transposed_ns_slots,
                    tmp_counter=tmp_counter,
                    preamble=preamble,
                )
    if node.op in ("reshape", "stop_gradient"):
        ch_hint: tuple[tuple[SymDim, ...], tuple[str, ...]] | None = None
        if coords_hint is not None:
            loc_r, eff_r = _local_eff_shape(
                sym_shapes[step_idx], node_sym if node_var is not None else None
            )
            if coords_hint[0] == eff_r:
                if node.op == "stop_gradient":
                    ch_hint = coords_hint
                else:
                    _, eff_cr = _local_eff_shape(
                        sym_shapes[args[0]],
                        node_sym if node_var is not None else None,
                    )
                    r_i32 = force_i32 or (loc_r and all(d.is_static for d in eff_r))
                    ch_hint = _reshape_coords_hint(
                        eff_r, coords_hint[1], eff_cr, sym_ids, use_i32=r_i32
                    )
        return _emit_device_read_expr(
            args[0],
            flat_expr,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            allow_ldg=allow_ldg,
            force_i32=force_i32,
            coords_hint=ch_hint,
            transposed_ns_slots=transposed_ns_slots,
            tmp_counter=tmp_counter,
            preamble=preamble,
        )
    shape = sym_shapes[step_idx]
    local_mode, eff_shape = _local_eff_shape(
        shape, node_sym if node_var is not None else None
    )
    use_i32 = force_i32 or (local_mode and all(d.is_static for d in eff_shape))
    idx_ty = "unsigned int" if use_i32 else "int64_t"
    has_coords = coords_hint is not None and coords_hint[0] == eff_shape

    def _coord(ax: int, lin_var: str) -> str:
        if has_coords:
            assert coords_hint is not None
            return coords_hint[1][ax]
        return _cuda_sym_coord(lin_var, eff_shape, ax, sym_ids, use_i32=use_i32)

    def _all_coords(lin_var: str) -> list[str]:
        if has_coords:
            assert coords_hint is not None
            return list(coords_hint[1])
        return _decompose_linear_coords(
            lin_var,
            eff_shape,
            sym_ids,
            use_i32=use_i32,
            preamble=preamble,
            tmp_counter=tmp_counter,
        )

    def _child_flat(coords: list[str], ch_idx: int) -> str:
        _, eff_ch = _local_eff_shape(
            sym_shapes[ch_idx], node_sym if node_var is not None else None
        )
        ch_i32 = force_i32 or (use_i32 and all(d.is_static for d in eff_ch))
        return _cuda_sym_flat(coords, eff_ch, sym_ids, use_i32=ch_i32)

    # Pure elementwise virtual ops (and ops already provided with unpacked
    # `coords_hint`, or slice/broadcast/transpose with an already-simple index
    # identifier of exact type `idx_ty`) bypass emitting `z_k = flat_expr`.
    tid = tmp_counter[0]
    if (
        has_coords
        or node.op
        in (
            "cast",
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "where",
            "logical_and",
            "logical_or",
            "logical_not",
            "floor",
            "round",
            *TRANSCENDENTALS,
            *BINARY_TRANSCENDENTALS,
            *COMPARISONS,
        )
        or (
            node.op in ("slice", "broadcast", "transpose")
            and (
                (use_i32 and flat_expr in ("j", "uidx", "0u"))
                or (not use_i32 and flat_expr in ("idx", "0LL"))
            )
        )
    ):
        z_var = flat_expr
        if node.op in (
            "gather",
            "indexed_gather",
            "concat",
            "scatter_add",
            "runtime_indexed_select",
        ):
            tmp_counter[0] += 1
    else:
        tmp_counter[0] += 1
        z_var = f"z_{tid}"
        preamble.append(f"const {idx_ty} {z_var} = static_cast<{idx_ty}>({flat_expr});")

    def _rd(
        ch: int,
        f_expr: str,
        ch_coords: typing.Sequence[str] | None = None,
    ) -> str:
        eff_hint: tuple[tuple[SymDim, ...], tuple[str, ...]] | None = None
        if ch_coords is not None:
            _, eff_ch = _local_eff_shape(
                sym_shapes[ch], node_sym if node_var is not None else None
            )
            if len(ch_coords) == len(eff_ch):
                eff_hint = (eff_ch, tuple(ch_coords))
        elif has_coords:
            _, eff_ch = _local_eff_shape(
                sym_shapes[ch], node_sym if node_var is not None else None
            )
            if eff_ch == eff_shape:
                eff_hint = coords_hint
        return _emit_device_read_expr(
            ch,
            f_expr,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            allow_ldg=allow_ldg,
            force_i32=force_i32,
            coords_hint=eff_hint,
            transposed_ns_slots=transposed_ns_slots,
            tmp_counter=tmp_counter,
            preamble=preamble,
        )

    if node.op in ("reshape", "stop_gradient"):
        return _rd(args[0], z_var)
    if node.op == "cast":
        return _cuda_cast(
            _rd(args[0], z_var), plan.steps[args[0]].node.spec.dtype, dtype
        )
    if node.op == "transpose":
        c = _all_coords(z_var)
        inv = [0] * len(a["axes"])
        for out_ax, in_ax in enumerate(a["axes"]):
            inv[in_ax] = out_ax
        tr_c = [c[pos] for pos in inv]
        return _rd(args[0], _child_flat(tr_c, args[0]), ch_coords=tr_c)
    if node.op == "slice":
        ranges_s = a["ranges"]
        src_nd_shape = plan.steps[args[0]].node.spec.shape
        _, eff_src_s = _local_eff_shape(
            sym_shapes[args[0]], node_sym if node_var is not None else None
        )
        suf = "" if use_i32 else "LL"
        # Fast path: `slice(runtime_indexed_select(concat(...)))` along a
        # non-selected static concat axis — prune provably dead concat branches
        # outside `[lo, hi)`, turning 4-way divergent gather chains into a
        # single branchless read when the slice falls within one concat child.
        sel_st = plan.steps[args[0]]
        if (
            sel_st.virtual
            and sel_st.node.op == "runtime_indexed_select"
            and args[0] not in (smem_offsets or ())
            and args[0] not in dyn_slot_id
        ):
            sel_child, sel_maps = sel_st.inputs[0], sel_st.inputs[1:]
            cc_st = plan.steps[sel_child]
            sel_axes = set(sel_st.node.attrs["axes"])
            if (
                cc_st.virtual
                and cc_st.node.op == "concat"
                and sel_child not in (smem_offsets or ())
                and sel_child not in dyn_slot_id
                and int(cc_st.node.attrs["axis"]) not in sel_axes
                and all(
                    sym_shapes[sub_ch][int(cc_st.node.attrs["axis"])].is_static
                    for sub_ch in cc_st.inputs
                )
            ):
                ax_c = int(cc_st.node.attrs["axis"])
                src_s_cc = sym_shapes[sel_child]
                out_ax_of_c = -1
                _oa = 1
                for _ax_s in range(len(src_s_cc)):
                    if _ax_s not in sel_axes:
                        if _ax_s == ax_c:
                            out_ax_of_c = _oa
                            break
                        _oa += 1
                if 0 <= out_ax_of_c < len(ranges_s):
                    sl_lo, sl_hi = (
                        int(ranges_s[out_ax_of_c][0]),
                        int(ranges_s[out_ax_of_c][1]),
                    )
                    live_cc: list[tuple[int, int, int]] = []
                    _cur_cc = 0
                    for _sub_ch in cc_st.inputs:
                        _ext = int(sym_shapes[_sub_ch][ax_c].factor)
                        if _ext == 0 and sym_shapes[_sub_ch][ax_c].sym is None:
                            continue
                        if _cur_cc + _ext > sl_lo and _cur_cc < sl_hi:
                            live_cc.append((_sub_ch, _cur_cc, _ext))
                        _cur_cc += _ext
                    if len(live_cc) < len(cc_st.inputs) and live_cc:
                        c_sl = [_coord(ax, z_var) for ax in range(len(eff_shape))]
                        sel_c = [
                            (
                                f"{int(start)}{suf}"
                                if c_sl[ax] in ("0", "0LL")
                                else f"(({c_sl[ax]}) + {int(start)}{suf})"
                            )
                            for ax, (start, _) in enumerate(ranges_s)
                        ]
                        selected_sl: dict[int, str] = {}
                        rm_sl_id = tmp_counter[0]
                        tmp_counter[0] += 1
                        for ord_i, (ax_s, m_step) in enumerate(
                            zip(sel_st.node.attrs["axes"], sel_maps, strict=True)
                        ):
                            mv = f"rm_{rm_sl_id}_{ord_i}"
                            m_flat = "0LL" if local_mode else sel_c[0]
                            preamble.append(
                                f"const int64_t {mv} = {_rd(m_step, m_flat)};"
                            )
                            selected_sl[ax_s] = mv
                        src_c_sl: list[str] = []
                        _oa2 = 1
                        for _ax_s in range(len(src_s_cc)):
                            if _ax_s in selected_sl:
                                src_c_sl.append(selected_sl[_ax_s])
                            else:
                                src_c_sl.append(
                                    sel_c[_oa2] if _oa2 < len(sel_c) else "0LL"
                                )
                                _oa2 += 1
                        col_expr = src_c_sl[ax_c]
                        if len(live_cc) == 1:
                            sub_ch, cur_c, _ = live_cc[0]
                            sub_coords = list(src_c_sl)
                            sub_coords[ax_c] = (
                                f"(({col_expr}) - {cur_c}LL)" if cur_c else col_expr
                            )
                            return _emit_device_read_expr(
                                sub_ch,
                                _cuda_sym_flat(
                                    sub_coords,
                                    sym_shapes[sub_ch],
                                    sym_ids,
                                    use_i32=False,
                                ),
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                mutable_static_steps=mutable_static_steps,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=smem_offsets,
                                node_var=node_var,
                                node_sym=node_sym,
                                local_vars=local_vars,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=use_dyn_offs_ptr,
                                smem_inlines=smem_inlines,
                                fp16_dyn_steps=fp16_dyn_steps,
                                lowp_is_bf16=lowp_is_bf16,
                                allow_ldg=allow_ldg,
                                tmp_counter=tmp_counter,
                                preamble=preamble,
                            )
                        out_v = f"cc_sel_{tmp_counter[0]}"
                        tmp_counter[0] += 1
                        preamble.append(f"{ty} {out_v} = {_zero(dtype)};")
                        for idx_lc, (sub_ch, cur_c, ext_c) in enumerate(live_cc):
                            kw = "if" if idx_lc == 0 else "else if"
                            sub_pre_c: list[str] = []
                            sub_coords = list(src_c_sl)
                            sub_coords[ax_c] = (
                                f"(({col_expr}) - {cur_c}LL)" if cur_c else col_expr
                            )
                            val_e = _emit_device_read_expr(
                                sub_ch,
                                _cuda_sym_flat(
                                    sub_coords,
                                    sym_shapes[sub_ch],
                                    sym_ids,
                                    use_i32=False,
                                ),
                                plan=plan,
                                sym_shapes=sym_shapes,
                                sym_ids=sym_ids,
                                uniform_constants=uniform_constants,
                                static_offsets=static_offsets,
                                table_offsets=table_offsets,
                                mutable_static_steps=mutable_static_steps,
                                dyn_slot_id=dyn_slot_id,
                                smem_offsets=smem_offsets,
                                node_var=node_var,
                                node_sym=node_sym,
                                local_vars=local_vars,
                                node_invariant_widths=node_invariant_widths,
                                use_dyn_offs_ptr=use_dyn_offs_ptr,
                                smem_inlines=smem_inlines,
                                fp16_dyn_steps=fp16_dyn_steps,
                                lowp_is_bf16=lowp_is_bf16,
                                allow_ldg=allow_ldg,
                                tmp_counter=tmp_counter,
                                preamble=sub_pre_c,
                            )
                            body_c = "\n  ".join([*sub_pre_c, f"{out_v} = {val_e};"])
                            preamble.append(
                                f"{kw} (static_cast<int64_t>({col_expr}) < {cur_c + ext_c}LL) {{\n  {body_c}\n}}"
                            )
                        return out_v
        lead_ax = 1 if local_mode else 0
        slice_fast_lead_ok = (not local_mode) or (
            node_sym is not None
            and _leading_sym_axis(shape, node_sym) == 0
            and _leading_sym_axis(sym_shapes[args[0]], node_sym) == 0
        )
        if (
            not has_coords
            and slice_fast_lead_ok
            and len(ranges_s) > lead_ax
            and (not local_mode or ranges_s[0] == (0, src_nd_shape[0]))
            and all(
                ranges_s[k] == (0, src_nd_shape[k]) and eff_shape[k] == eff_src_s[k]
                for k in range(lead_ax + 1, len(ranges_s))
            )
        ):
            start_l = int(ranges_s[lead_ax][0])
            if start_l == 0:
                return _rd(args[0], z_var)
            tail_s = _sym_product(eff_src_s[lead_ax + 1 :])
            ch_i32 = force_i32 or (use_i32 and all(d.is_static for d in eff_src_s))
            ch_suf = "u" if ch_i32 else "LL"
            tail_e = _cuda_sym_expr(tail_s, sym_ids, use_i32=ch_i32)
            return _rd(args[0], f"(({start_l}{ch_suf} * ({tail_e})) + ({z_var}))")
        c = _all_coords(z_var)
        src_c = [
            (
                c[ax]
                if int(start) == 0
                else (
                    f"{int(start)}{suf}"
                    if c[ax] in ("0", "0u", "0LL")
                    else f"(({c[ax]}) + {int(start)}{suf})"
                )
            )
            for ax, (start, _) in enumerate(ranges_s)
        ]
        return _rd(args[0], _child_flat(src_c, args[0]), ch_coords=src_c)
    if node.op == "broadcast":
        c = _all_coords(z_var)
        src_c = [c[ax] for ax in a["axes"]]
        return _rd(args[0], _child_flat(src_c, args[0]), ch_coords=src_c)
    if node.op in ("gather", "indexed_gather"):
        c = _all_coords(z_var)
        ax_g = a["axis"]
        positions = a.get("positions", ())
        src_c = list(c)
        if not positions:
            src_c[ax_g] = "0" if use_i32 else "0LL"
        elif all(p == positions[0] for p in positions):
            src_c[ax_g] = f"{positions[0]}" if use_i32 else f"{positions[0]}LL"
        else:
            t_off = table_offsets[step_idx]
            pos_v = f"gp_{tid}"
            preamble.append(
                f"const {idx_ty} {pos_v} = static_cast<{idx_ty}>(__ldg(reinterpret_cast<const int64_t*>(static_arena + {t_off}ULL) + ({c[ax_g]})));"
            )
            src_c[ax_g] = pos_v
        return _rd(args[0], _child_flat(src_c, args[0]), ch_coords=src_c)
    if node.op == "concat":
        c = _hoist_coord_exprs(
            _all_coords(z_var),
            idx_ty=idx_ty,
            preamble=preamble,
            tmp_counter=tmp_counter,
        )
        ax_c = a["axis"]
        out_v = f"cc_{tid}"
        preamble.append(f"{ty} {out_v} = {_zero(dtype)};")
        suf = "" if use_i32 else "LL"
        if all(sym_shapes[ch][ax_c].is_static for ch in args):
            cursor_c = 0
            emitted_ch = 0
            for ch in args:
                ext = int(sym_shapes[ch][ax_c].factor)
                if ext == 0 and sym_shapes[ch][ax_c].sym is None:
                    continue
                kw = "if" if emitted_ch == 0 else "else if"
                emitted_ch += 1
                sub_pre: list[str] = []
                src_c = list(c)
                src_c[ax_c] = (
                    f"(({c[ax_c]}) - {cursor_c}{suf})" if cursor_c else c[ax_c]
                )
                _, eff_ch_cc = _local_eff_shape(
                    sym_shapes[ch], node_sym if node_var is not None else None
                )
                val_e = _emit_device_read_expr(
                    ch,
                    _child_flat(src_c, ch),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    lowp_is_bf16=lowp_is_bf16,
                    allow_ldg=False,
                    force_i32=force_i32,
                    coords_hint=(eff_ch_cc, tuple(src_c)),
                    transposed_ns_slots=transposed_ns_slots,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre,
                )
                body = "\n  ".join([*sub_pre, f"{out_v} = {val_e};"])
                preamble.append(
                    f"{kw} (({c[ax_c]}) < {cursor_c + ext}{suf}) {{\n  {body}\n}}"
                )
                cursor_c += ext
        else:
            # Symbolic concat axis: accumulate runtime extents rather than static factors.
            cur_v = f"cc_cur_{tid}"
            done_v = f"cc_done_{tid}"
            preamble.append(f"{idx_ty} {cur_v} = 0{suf};")
            preamble.append(f"bool {done_v} = false;")
            for idx_ch, ch in enumerate(args):
                ext_v = f"cc_ext_{tid}_{idx_ch}"
                ext_e = _cuda_sym_expr(sym_shapes[ch][ax_c], sym_ids, use_i32=use_i32)
                preamble.append(f"const {idx_ty} {ext_v} = ({ext_e});")
                sub_pre = []
                src_c = list(c)
                src_c[ax_c] = f"(({c[ax_c]}) - {cur_v})"
                _, eff_ch_cc = _local_eff_shape(
                    sym_shapes[ch], node_sym if node_var is not None else None
                )
                val_e = _emit_device_read_expr(
                    ch,
                    _child_flat(src_c, ch),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    lowp_is_bf16=lowp_is_bf16,
                    allow_ldg=False,
                    force_i32=force_i32,
                    coords_hint=(eff_ch_cc, tuple(src_c)),
                    transposed_ns_slots=transposed_ns_slots,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre,
                )
                body = "\n  ".join(
                    [*sub_pre, f"{out_v} = {val_e};", f"{done_v} = true;"]
                )
                preamble.append(
                    f"if (!{done_v} && ({c[ax_c]}) < ({cur_v} + {ext_v})) {{\n  {body}\n}}"
                )
                preamble.append(f"{cur_v} += {ext_v};")
        return out_v
    if node.op == "scatter_add":
        ax_s = a["axis"]
        positions = a["positions"]
        if not positions:
            return _zero(dtype)
        start, stop = int(positions[0]), int(positions[0] + len(positions))
        c = _all_coords(z_var)
        suf = "" if use_i32 else "LL"
        sc_t_v = f"sct_{tid}"
        sc_v = f"scv_{tid}"
        src_c = list(c)
        src_c[ax_s] = f"({sc_t_v} - {start}{suf})" if start else sc_t_v
        sub_pre = []
        _, eff_ch_sc = _local_eff_shape(
            sym_shapes[args[0]], node_sym if node_var is not None else None
        )
        val_e = _emit_device_read_expr(
            args[0],
            _child_flat(src_c, args[0]),
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            allow_ldg=False,
            force_i32=force_i32,
            coords_hint=(eff_ch_sc, tuple(src_c)),
            transposed_ns_slots=transposed_ns_slots,
            tmp_counter=tmp_counter,
            preamble=sub_pre,
        )
        preamble.append(f"const {idx_ty} {sc_t_v} = {c[ax_s]};")
        preamble.append(f"{ty} {sc_v} = {_zero(dtype)};")
        body = "\n  ".join([*sub_pre, f"{sc_v} = {val_e};"])
        preamble.append(
            f"if ({sc_t_v} >= {start}{suf} && {sc_t_v} < {stop}{suf}) {{\n  {body}\n}}"
        )
        return sc_v
    if node.op == "add":
        terms = []
        for ch, cf in zip(args, a["coefficients"], strict=True):
            if cf == (0, 1):
                continue
            v = _rd(ch, z_var)
            if cf == (1, 1):
                terms.append(f"({v})")
            elif cf == (-1, 1):
                terms.append(f"(-({v}))")
            else:
                terms.append(f"({_cuda_lit(dtype, cf)} * ({v}))")
        return "(" + " + ".join(terms) + ")" if terms else _zero(dtype)
    if node.op == "multiply":
        return f"(({_rd(args[0], z_var)}) * ({_rd(args[1], z_var)}))"
    if node.op == "divide":
        return _emit_cuda_divide(
            args[0],
            args[1],
            z_var,
            dtype=dtype,
            plan=plan,
            uniform_constants=uniform_constants,
            rd_fn=_rd,
        )
    if node.op == "scaled_bilinear":

        def _is_zero_sb(ch: int) -> bool:
            uv = uniform_constants.get(ch)
            return uv == (0, 1) or uv == 0 or uv == 0.0

        # When either product in (a*b - c*d)/(e*f) is identically zero, there is
        # zero cancellation; use overflow-guarded single-product helper.
        z01 = _is_zero_sb(args[0]) or _is_zero_sb(args[1])
        z23 = _is_zero_sb(args[2]) or _is_zero_sb(args[3])
        if z01 and z23:
            return _zero(dtype)
        if z01:
            return f"(-gqc_sb_half({_rd(args[2], z_var)}, {_rd(args[3], z_var)}, {_rd(args[4], z_var)}, {_rd(args[5], z_var)}))"
        if z23:
            return f"gqc_sb_half({_rd(args[0], z_var)}, {_rd(args[1], z_var)}, {_rd(args[4], z_var)}, {_rd(args[5], z_var)})"
        ops = ", ".join(_rd(ch, z_var) for ch in args)
        return f"gqc_scaled_bilinear({ops})"
    if node.op in ("floor", "round"):
        v = _rd(args[0], z_var)
        fn = (
            ("floorf" if dtype == "float32" else "floor")
            if node.op == "floor"
            else ("rintf" if dtype == "float32" else "rint")
        )
        return f"{fn}({v})"
    if node.op in TRANSCENDENTALS:
        v = _rd(args[0], z_var)
        if node.op == "power":
            return _emit_cuda_rational_power(
                v,
                a["exponent"],
                dtype=dtype,
                ty=ty,
                preamble=preamble,
                tmp_counter=tmp_counter,
            )
        fn = {
            "exp": "__expf" if dtype == "float32" else "exp",
            "expm1": "expm1f" if dtype == "float32" else "expm1",
            "log": "logf" if dtype == "float32" else "log",
            "log1p": "log1pf" if dtype == "float32" else "log1p",
            "sqrt": "sqrtf" if dtype == "float32" else "sqrt",
            "sin": "sinf" if dtype == "float32" else "sin",
            "cos": "cosf" if dtype == "float32" else "cos",
            "tanh": "tanhf" if dtype == "float32" else "tanh",
        }[node.op]
        return f"{fn}({v})"
    if node.op in BINARY_TRANSCENDENTALS:
        fn = "atan2f" if dtype == "float32" else "atan2"
        return f"{fn}({_rd(args[0], z_var)}, {_rd(args[1], z_var)})"
    if node.op in COMPARISONS:
        op_sym = {
            "equal": "==",
            "not_equal": "!=",
            "less": "<",
            "less_equal": "<=",
            "greater": ">",
            "greater_equal": ">=",
        }[node.op]
        return f"(({_rd(args[0], z_var)}) {op_sym} ({_rd(args[1], z_var)}))"
    if node.op == "logical_and":
        return f"(({_rd(args[0], z_var)}) && ({_rd(args[1], z_var)}))"
    if node.op == "logical_or":
        return f"(({_rd(args[0], z_var)}) || ({_rd(args[1], z_var)}))"
    if node.op == "logical_not":
        return f"(!({_rd(args[0], z_var)}))"
    if node.op == "where":
        return f"(({_rd(args[0], z_var)}) ? ({_rd(args[1], z_var)}) : ({_rd(args[2], z_var)}))"
    if node.op == "runtime_indexed_select":
        c = [_coord(ax, z_var) for ax in range(len(eff_shape))]
        child, maps = args[0], args[1:]
        src_s = sym_shapes[child]
        selected: dict[int, str] = {}
        for ord_i, (ax_s, m_step) in enumerate(zip(a["axes"], maps, strict=True)):
            mv = f"rm_{tid}_{ord_i}"
            # In NodeLocal mode, map index is 1D (N,) -> local index is 0.
            m_flat = "0LL" if local_mode else c[0]
            preamble.append(f"const int64_t {mv} = {_rd(m_step, m_flat)};")
            selected[ax_s] = mv
        src_c: list[str] = []
        # In local_mode, eff_shape retains the leading unit domain axis at c[0],
        # so non-selected output coordinates always start at c[1].
        out_ax = 1
        for ax_s in range(len(src_s)):
            if ax_s in selected:
                src_c.append(selected[ax_s])
            else:
                src_c.append(c[out_ax] if out_ax < len(c) else "0LL")
                out_ax += 1
        ch_st = plan.steps[child]
        if (
            ch_st.virtual
            and ch_st.node.op == "concat"
            and int(ch_st.node.attrs["axis"]) not in selected
            and all(
                sym_shapes[sub_ch][int(ch_st.node.attrs["axis"])].is_static
                for sub_ch in ch_st.inputs
            )
        ):
            ax_c = int(ch_st.node.attrs["axis"])
            out_v = f"cc_sel_{tmp_counter[0]}"
            tmp_counter[0] += 1
            preamble.append(f"{ty} {out_v} = {_zero(dtype)};")
            col_expr = src_c[ax_c]
            cursor_c = 0
            emitted_ch = 0
            for sub_ch in ch_st.inputs:
                ext = int(sym_shapes[sub_ch][ax_c].factor)
                if ext == 0 and sym_shapes[sub_ch][ax_c].sym is None:
                    continue
                kw = "if" if emitted_ch == 0 else "else if"
                emitted_ch += 1
                sub_pre_c: list[str] = []
                sub_coords = list(src_c)
                sub_coords[ax_c] = (
                    f"(({col_expr}) - {cursor_c}LL)" if cursor_c else col_expr
                )
                val_e = _emit_device_read_expr(
                    sub_ch,
                    _cuda_sym_flat(
                        sub_coords, sym_shapes[sub_ch], sym_ids, use_i32=False
                    ),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    lowp_is_bf16=lowp_is_bf16,
                    allow_ldg=allow_ldg,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre_c,
                )
                body_c = "\n  ".join([*sub_pre_c, f"{out_v} = {val_e};"])
                preamble.append(
                    f"{kw} (static_cast<int64_t>({col_expr}) < {cursor_c + ext}LL) {{\n  {body_c}\n}}"
                )
                cursor_c += ext
            return out_v
        # Propagate unpacked coordinates directly through virtual transpose /
        # unit-dim reshape / stop_gradient chains instead of packing into a
        # 64-bit flat index and re-unpacking with slow 64-bit integer div/mod.
        cur_ch = child
        cur_c = src_c
        while (
            plan.steps[cur_ch].virtual
            and len(plan.steps[cur_ch].inputs) == 1
            and cur_ch not in (smem_offsets or ())
            and cur_ch not in dyn_slot_id
        ):
            c_st = plan.steps[cur_ch]
            c_op = c_st.node.op
            parent_ch = c_st.inputs[0]
            if c_op == "stop_gradient":
                cur_ch = parent_ch
                continue
            if c_op == "transpose":
                perm = tuple(int(p) for p in c_st.node.attrs["axes"])
                if len(perm) == len(cur_c):
                    inv_c = ["0LL"] * len(perm)
                    for out_a, in_a in enumerate(perm):
                        inv_c[in_a] = cur_c[out_a]
                    cur_ch = parent_ch
                    cur_c = inv_c
                    continue
            if c_op == "slice":
                ranges_sl = c_st.node.attrs["ranges"]
                if len(ranges_sl) == len(cur_c):
                    next_c = [
                        (
                            f"{int(start)}LL"
                            if cur_c[ax] in ("0", "0LL")
                            else (
                                cur_c[ax]
                                if int(start) == 0
                                else f"(({cur_c[ax]}) + {int(start)}LL)"
                            )
                        )
                        for ax, (start, _) in enumerate(ranges_sl)
                    ]
                    cur_ch = parent_ch
                    cur_c = next_c
                    continue
            if c_op == "reshape":
                out_sh = sym_shapes[cur_ch]
                in_sh = sym_shapes[parent_ch]
                out_nu = [
                    (ax, d)
                    for ax, d in enumerate(out_sh)
                    if not (d.is_static and d.factor == 1)
                ]
                in_nu = [
                    (ax, d)
                    for ax, d in enumerate(in_sh)
                    if not (d.is_static and d.factor == 1)
                ]
                if len(out_nu) == len(in_nu) and all(
                    od == id_ for (_, od), (_, id_) in zip(out_nu, in_nu, strict=True)
                ):
                    next_c = ["0LL"] * len(in_sh)
                    for (oa, _), (ia, _) in zip(out_nu, in_nu, strict=True):
                        next_c[ia] = cur_c[oa]
                    cur_ch = parent_ch
                    cur_c = next_c
                    continue
            break
        return _rd(cur_ch, _child_flat(cur_c, cur_ch))
    raise ValueError(f"unsupported virtual CUDA expression op: {node.op}")


def _emit_step_compute_stmt(
    step_idx: int,
    local_idx_var: str,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    smem_offsets: typing.Mapping[int, int] | None,
    node_var: str | None,
    node_sym: str | None,
    local_vars: typing.Mapping[int, str] | None = None,
    node_invariant_widths: typing.Mapping[int, int] | None = None,
    use_dyn_offs_ptr: bool = False,
    smem_inlines: frozenset[int] = frozenset(),
    fp16_dyn_steps: frozenset[int] = frozenset(),
    lowp_is_bf16: bool = False,
    mutable_static_steps: frozenset[int] = frozenset(),
    force_i32: bool = False,
    coords_hint: tuple[tuple[SymDim, ...], tuple[str, ...]] | None = None,
    transposed_ns_slots: typing.Mapping[int, tuple[int, SymDim]] | None = None,
    tmp_counter: list[int] | None = None,
) -> tuple[list[str], str]:
    """Emit statements + value expression for a single materialized step at ``local_idx_var``."""
    step = plan.steps[step_idx]
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    shape = sym_shapes[step_idx]
    local_mode, eff_shape = _local_eff_shape(
        shape, node_sym if node_var is not None else None
    )
    use_i32 = force_i32 or (local_mode and all(d.is_static for d in eff_shape))
    idx_ty = "unsigned int" if use_i32 else "int64_t"
    suf = "u" if use_i32 else "LL"
    a = node.attrs
    args = step.inputs
    preamble: list[str] = []
    if tmp_counter is None:
        tmp_counter = [0]
    has_root_coords = coords_hint is not None and coords_hint[0] == eff_shape

    def _rd(
        ch: int,
        f_expr: str,
        ch_coords: typing.Sequence[str] | None = None,
    ) -> str:
        eff_hint: tuple[tuple[SymDim, ...], tuple[str, ...]] | None = None
        if ch_coords is not None:
            _, eff_ch = _local_eff_shape(
                sym_shapes[ch], node_sym if node_var is not None else None
            )
            if len(ch_coords) == len(eff_ch):
                eff_hint = (eff_ch, tuple(ch_coords))
        elif has_root_coords:
            _, eff_ch = _local_eff_shape(
                sym_shapes[ch], node_sym if node_var is not None else None
            )
            if eff_ch == eff_shape:
                eff_hint = coords_hint
        return _emit_device_read_expr(
            ch,
            f_expr,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            force_i32=force_i32,
            coords_hint=eff_hint,
            transposed_ns_slots=transposed_ns_slots,
            tmp_counter=tmp_counter,
            preamble=preamble,
        )

    def _child_flat(coords: list[str], ch_idx: int) -> str:
        _, eff_ch = _local_eff_shape(
            sym_shapes[ch_idx], node_sym if node_var is not None else None
        )
        ch_i32 = force_i32 or (use_i32 and all(d.is_static for d in eff_ch))
        return _cuda_sym_flat(coords, eff_ch, sym_ids, use_i32=ch_i32)

    def _root_coords() -> list[str]:
        if has_root_coords:
            assert coords_hint is not None
            return list(coords_hint[1])
        return _decompose_linear_coords(
            local_idx_var,
            eff_shape,
            sym_ids,
            use_i32=use_i32,
            preamble=preamble,
            tmp_counter=tmp_counter,
        )

    if node.op in (
        "reshape",
        "stop_gradient",
        "cast",
        "transpose",
        "slice",
        "broadcast",
        "gather",
        "indexed_gather",
        "concat",
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "where",
        "logical_and",
        "logical_or",
        "logical_not",
        "runtime_indexed_select",
        *TRANSCENDENTALS,
        *BINARY_TRANSCENDENTALS,
        *COMPARISONS,
    ):
        # Reuse the exact expression emitter by temporarily treating this step as inline.
        # Build expression directly for non-virtual root:
        if node.op in ("reshape", "stop_gradient"):
            ch_c_rs: tuple[str, ...] | None = None
            if has_root_coords and node.op == "reshape":
                assert coords_hint is not None
                _, eff_cr = _local_eff_shape(
                    sym_shapes[args[0]],
                    node_sym if node_var is not None else None,
                )
                rs_h = _reshape_coords_hint(
                    eff_shape, coords_hint[1], eff_cr, sym_ids, use_i32=use_i32
                )
                if rs_h is not None:
                    ch_c_rs = rs_h[1]
            val = _rd(args[0], local_idx_var, ch_coords=ch_c_rs)
        elif node.op == "cast":
            val = _cuda_cast(
                _rd(args[0], local_idx_var), plan.steps[args[0]].node.spec.dtype, dtype
            )
        elif node.op == "transpose":
            c = _root_coords()
            inv = [0] * len(a["axes"])
            for out_ax, in_ax in enumerate(a["axes"]):
                inv[in_ax] = out_ax
            tr_c = [c[pos] for pos in inv]
            val = _rd(args[0], _child_flat(tr_c, args[0]), ch_coords=tr_c)
        elif node.op == "slice":
            ranges_s = a["ranges"]
            src_nd_shape = plan.steps[args[0]].node.spec.shape
            _, eff_src_s = _local_eff_shape(
                sym_shapes[args[0]], node_sym if node_var is not None else None
            )
            lead_ax = 1 if local_mode else 0
            slice_fast_lead_ok = (not local_mode) or (
                node_sym is not None
                and _leading_sym_axis(shape, node_sym) == 0
                and _leading_sym_axis(sym_shapes[args[0]], node_sym) == 0
            )
            if (
                not has_root_coords
                and slice_fast_lead_ok
                and len(ranges_s) > lead_ax
                and (not local_mode or ranges_s[0] == (0, src_nd_shape[0]))
                and all(
                    ranges_s[k] == (0, src_nd_shape[k]) and eff_shape[k] == eff_src_s[k]
                    for k in range(lead_ax + 1, len(ranges_s))
                )
            ):
                start_l = int(ranges_s[lead_ax][0])
                if start_l == 0:
                    val = _rd(args[0], local_idx_var)
                else:
                    tail_s = _sym_product(eff_src_s[lead_ax + 1 :])
                    ch_i32 = force_i32 or (
                        use_i32 and all(d.is_static for d in eff_src_s)
                    )
                    ch_suf = "u" if ch_i32 else "LL"
                    tail_e = _cuda_sym_expr(tail_s, sym_ids, use_i32=ch_i32)
                    val = _rd(
                        args[0],
                        f"(({start_l}{ch_suf} * ({tail_e})) + ({local_idx_var}))",
                    )
            else:
                c = _root_coords()
                src_c = [
                    (
                        c[ax]
                        if int(start) == 0
                        else (
                            f"{int(start)}{suf}"
                            if c[ax] in ("0", "0u", "0LL")
                            else f"(({c[ax]}) + {int(start)}{suf})"
                        )
                    )
                    for ax, (start, _) in enumerate(ranges_s)
                ]
                val = _rd(args[0], _child_flat(src_c, args[0]), ch_coords=src_c)
        elif node.op == "broadcast":
            c = _root_coords()
            bc_c = [c[ax] for ax in a["axes"]]
            val = _rd(args[0], _child_flat(bc_c, args[0]), ch_coords=bc_c)
        elif node.op in ("gather", "indexed_gather"):
            c = _root_coords()
            ax_g = a["axis"]
            positions = a.get("positions", ())
            src_c = list(c)
            if not positions:
                src_c[ax_g] = "0" if use_i32 else "0LL"
            elif all(p == positions[0] for p in positions):
                src_c[ax_g] = f"{positions[0]}" if use_i32 else f"{positions[0]}LL"
            else:
                t_off = table_offsets[step_idx]
                gp_var = f"gp_root_{tmp_counter[0]}"
                tmp_counter[0] += 1
                preamble.append(
                    f"const {idx_ty} {gp_var} = static_cast<{idx_ty}>(__ldg(reinterpret_cast<const int64_t*>(static_arena + {t_off}ULL) + ({c[ax_g]})));"
                )
                src_c[ax_g] = gp_var
            val = _rd(args[0], _child_flat(src_c, args[0]), ch_coords=src_c)
        elif node.op == "concat":
            c = _hoist_coord_exprs(
                _root_coords(),
                idx_ty=idx_ty,
                preamble=preamble,
                tmp_counter=tmp_counter,
            )
            ax_c = a["axis"]
            cc_tid = tmp_counter[0]
            tmp_counter[0] += 1
            cc_var = f"cc_root_{cc_tid}"
            preamble.append(f"{ty} {cc_var} = {_zero(dtype)};")
            if all(sym_shapes[ch][ax_c].is_static for ch in args):
                cursor_c = 0
                emitted_ch = 0
                for ch in args:
                    ext = int(sym_shapes[ch][ax_c].factor)
                    if ext == 0 and sym_shapes[ch][ax_c].sym is None:
                        continue
                    kw = "if" if emitted_ch == 0 else "else if"
                    emitted_ch += 1
                    sub_pre: list[str] = []
                    src_c = list(c)
                    src_c[ax_c] = (
                        f"(({c[ax_c]}) - {cursor_c}{suf})" if cursor_c else c[ax_c]
                    )
                    _, eff_ch_cc = _local_eff_shape(
                        sym_shapes[ch], node_sym if node_var is not None else None
                    )
                    ve = _emit_device_read_expr(
                        ch,
                        _child_flat(src_c, ch),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=smem_offsets,
                        node_var=node_var,
                        node_sym=node_sym,
                        local_vars=local_vars,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=use_dyn_offs_ptr,
                        smem_inlines=smem_inlines,
                        fp16_dyn_steps=fp16_dyn_steps,
                        lowp_is_bf16=lowp_is_bf16,
                        force_i32=force_i32,
                        coords_hint=(eff_ch_cc, tuple(src_c)),
                        transposed_ns_slots=transposed_ns_slots,
                        tmp_counter=tmp_counter,
                        preamble=sub_pre,
                    )
                    body = "\n  ".join([*sub_pre, f"{cc_var} = {ve};"])
                    preamble.append(
                        f"{kw} (({c[ax_c]}) < {cursor_c + ext}{suf}) {{\n  {body}\n}}"
                    )
                    cursor_c += ext
            else:
                cc_cur = f"cc_cur_{cc_tid}"
                cc_done = f"cc_done_{cc_tid}"
                preamble.append(f"{idx_ty} {cc_cur} = 0{suf};")
                preamble.append(f"bool {cc_done} = false;")
                for idx_ch, ch in enumerate(args):
                    ext_v = f"cc_ext_{cc_tid}_{idx_ch}"
                    ext_e = _cuda_sym_expr(
                        sym_shapes[ch][ax_c], sym_ids, use_i32=use_i32
                    )
                    preamble.append(f"const {idx_ty} {ext_v} = ({ext_e});")
                    sub_pre = []
                    src_c = list(c)
                    src_c[ax_c] = f"(({c[ax_c]}) - {cc_cur})"
                    _, eff_ch_cc = _local_eff_shape(
                        sym_shapes[ch], node_sym if node_var is not None else None
                    )
                    ve = _emit_device_read_expr(
                        ch,
                        _child_flat(src_c, ch),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=smem_offsets,
                        node_var=node_var,
                        node_sym=node_sym,
                        local_vars=local_vars,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=use_dyn_offs_ptr,
                        smem_inlines=smem_inlines,
                        fp16_dyn_steps=fp16_dyn_steps,
                        lowp_is_bf16=lowp_is_bf16,
                        force_i32=force_i32,
                        coords_hint=(eff_ch_cc, tuple(src_c)),
                        transposed_ns_slots=transposed_ns_slots,
                        tmp_counter=tmp_counter,
                        preamble=sub_pre,
                    )
                    body = "\n  ".join(
                        [*sub_pre, f"{cc_var} = {ve};", f"{cc_done} = true;"]
                    )
                    preamble.append(
                        f"if (!{cc_done} && ({c[ax_c]}) < ({cc_cur} + {ext_v})) {{\n  {body}\n}}"
                    )
                    preamble.append(f"{cc_cur} += {ext_v};")
            val = cc_var
        elif node.op == "add":
            terms = []
            for ch, cf in zip(args, a["coefficients"], strict=True):
                if cf == (0, 1):
                    continue
                v = _rd(ch, local_idx_var)
                if cf == (1, 1):
                    terms.append(f"({v})")
                elif cf == (-1, 1):
                    terms.append(f"(-({v}))")
                else:
                    terms.append(f"({_cuda_lit(dtype, cf)} * ({v}))")
            val = "(" + " + ".join(terms) + ")" if terms else _zero(dtype)
        elif node.op == "multiply":
            val = f"(({_rd(args[0], local_idx_var)}) * ({_rd(args[1], local_idx_var)}))"
        elif node.op == "divide":
            val = _emit_cuda_divide(
                args[0],
                args[1],
                local_idx_var,
                dtype=dtype,
                plan=plan,
                uniform_constants=uniform_constants,
                rd_fn=_rd,
            )
        elif node.op == "scaled_bilinear":

            def _is_zero_sb_c(ch: int) -> bool:
                uv = uniform_constants.get(ch)
                return uv == (0, 1) or uv == 0 or uv == 0.0

            z01 = _is_zero_sb_c(args[0]) or _is_zero_sb_c(args[1])
            z23 = _is_zero_sb_c(args[2]) or _is_zero_sb_c(args[3])
            if z01 and z23:
                val = _zero(dtype)
            elif z01:
                val = f"(-gqc_sb_half({_rd(args[2], local_idx_var)}, {_rd(args[3], local_idx_var)}, {_rd(args[4], local_idx_var)}, {_rd(args[5], local_idx_var)}))"
            elif z23:
                val = f"gqc_sb_half({_rd(args[0], local_idx_var)}, {_rd(args[1], local_idx_var)}, {_rd(args[4], local_idx_var)}, {_rd(args[5], local_idx_var)})"
            else:
                ops = ", ".join(_rd(ch, local_idx_var) for ch in args)
                val = f"gqc_scaled_bilinear({ops})"
        elif node.op in ("floor", "round"):
            v = _rd(args[0], local_idx_var)
            fn = (
                ("floorf" if dtype == "float32" else "floor")
                if node.op == "floor"
                else ("rintf" if dtype == "float32" else "rint")
            )
            val = f"{fn}({v})"
        elif node.op in TRANSCENDENTALS:
            v = _rd(args[0], local_idx_var)
            if node.op == "power":
                val = _emit_cuda_rational_power(
                    v,
                    a["exponent"],
                    dtype=dtype,
                    ty=ty,
                    preamble=preamble,
                    tmp_counter=tmp_counter,
                )
            else:
                fn = {
                    "exp": "__expf" if dtype == "float32" else "exp",
                    "expm1": "expm1f" if dtype == "float32" else "expm1",
                    "log": "logf" if dtype == "float32" else "log",
                    "log1p": "log1pf" if dtype == "float32" else "log1p",
                    "sqrt": "sqrtf" if dtype == "float32" else "sqrt",
                    "sin": "sinf" if dtype == "float32" else "sin",
                    "cos": "cosf" if dtype == "float32" else "cos",
                    "tanh": "tanhf" if dtype == "float32" else "tanh",
                }[node.op]
                val = f"{fn}({v})"
        elif node.op in BINARY_TRANSCENDENTALS:
            fn = "atan2f" if dtype == "float32" else "atan2"
            val = f"{fn}({_rd(args[0], local_idx_var)}, {_rd(args[1], local_idx_var)})"
        elif node.op in COMPARISONS:
            op_sym = {
                "equal": "==",
                "not_equal": "!=",
                "less": "<",
                "less_equal": "<=",
                "greater": ">",
                "greater_equal": ">=",
            }[node.op]
            val = f"(({_rd(args[0], local_idx_var)}) {op_sym} ({_rd(args[1], local_idx_var)}))"
        elif node.op == "logical_and":
            val = (
                f"(({_rd(args[0], local_idx_var)}) && ({_rd(args[1], local_idx_var)}))"
            )
        elif node.op == "logical_or":
            val = (
                f"(({_rd(args[0], local_idx_var)}) || ({_rd(args[1], local_idx_var)}))"
            )
        elif node.op == "logical_not":
            val = f"(!({_rd(args[0], local_idx_var)}))"
        elif node.op == "where":
            val = f"(({_rd(args[0], local_idx_var)}) ? ({_rd(args[1], local_idx_var)}) : ({_rd(args[2], local_idx_var)}))"
        else:  # runtime_indexed_select
            c = _root_coords()
            child, maps = args[0], args[1:]
            src_s = sym_shapes[child]
            selected: dict[int, str] = {}
            rm_tid = tmp_counter[0]
            tmp_counter[0] += 1
            for ord_i, (ax_s, m_step) in enumerate(zip(a["axes"], maps, strict=True)):
                mv = f"rm_r_{rm_tid}_{ord_i}"
                m_flat = "0LL" if local_mode else c[0]
                preamble.append(f"const int64_t {mv} = {_rd(m_step, m_flat)};")
                selected[ax_s] = mv
            src_c = []
            # In local_mode, eff_shape retains the leading unit domain axis at c[0],
            # so non-selected output coordinates always start at c[1].
            out_ax = 1
            for ax_s in range(len(src_s)):
                if ax_s in selected:
                    src_c.append(selected[ax_s])
                else:
                    src_c.append(c[out_ax] if out_ax < len(c) else "0LL")
                    out_ax += 1
            # Fast path: when gathering along a selected axis from a virtual `concat`
            # on a non-selected static axis, dispatch directly on the unflattened
            # coordinate `src_c[ax_c]` instead of multiplying into a 64-bit linear
            # index and dividing/modding back out inside every branch.
            ch_st = plan.steps[child]
            if (
                ch_st.virtual
                and ch_st.node.op == "concat"
                and int(ch_st.node.attrs["axis"]) not in selected
                and all(
                    sym_shapes[sub_ch][int(ch_st.node.attrs["axis"])].is_static
                    for sub_ch in ch_st.inputs
                )
            ):
                ax_c = int(ch_st.node.attrs["axis"])
                out_v = f"cc_sel_{tmp_counter[0]}"
                tmp_counter[0] += 1
                preamble.append(f"{ty} {out_v} = {_zero(dtype)};")
                col_expr = src_c[ax_c]
                cursor_c = 0
                emitted_ch = 0
                for sub_ch in ch_st.inputs:
                    ext = int(sym_shapes[sub_ch][ax_c].factor)
                    if ext == 0 and sym_shapes[sub_ch][ax_c].sym is None:
                        continue
                    kw = "if" if emitted_ch == 0 else "else if"
                    emitted_ch += 1
                    sub_pre_c: list[str] = []
                    sub_coords = list(src_c)
                    sub_coords[ax_c] = (
                        f"(({col_expr}) - {cursor_c}LL)" if cursor_c else col_expr
                    )
                    val_e = _emit_device_read_expr(
                        sub_ch,
                        _cuda_sym_flat(
                            sub_coords, sym_shapes[sub_ch], sym_ids, use_i32=False
                        ),
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        smem_offsets=smem_offsets,
                        node_var=node_var,
                        node_sym=node_sym,
                        local_vars=local_vars,
                        node_invariant_widths=node_invariant_widths,
                        use_dyn_offs_ptr=use_dyn_offs_ptr,
                        smem_inlines=smem_inlines,
                        fp16_dyn_steps=fp16_dyn_steps,
                        lowp_is_bf16=lowp_is_bf16,
                        tmp_counter=tmp_counter,
                        preamble=sub_pre_c,
                    )
                    body_c = "\n  ".join([*sub_pre_c, f"{out_v} = {val_e};"])
                    preamble.append(
                        f"{kw} (static_cast<int64_t>({col_expr}) < {cursor_c + ext}LL) {{\n  {body_c}\n}}"
                    )
                    cursor_c += ext
                val = out_v
            else:
                val = _rd(child, _child_flat(src_c, child))
        val = _cse_ldg_expr(val, preamble, tmp_counter)
        return preamble, val

    c = _root_coords()

    if node.op == "cubic_spline_1d":
        x_step, c_step = args[0], args[1]
        m_int = int(sym_shapes[c_step][0].factor)
        width = int(sym_shapes[c_step][1].factor)
        deriv = int(a["deriv"])
        x_flat = _child_flat(c[:-1], x_step)
        x_val = _rd(x_step, x_flat)
        # Compute normalized spline coordinate in the spline's own precision:
        # float32 splines avoid 1/64-rate FP64 floor/fmin/fmax stalls on consumer GPUs
        # (RTX 3090/4090/5090), while float64 splines preserve bit-exact double math.
        preamble.append(f"const {ty} sp_x = {x_val};")
        if dtype == "float32":
            lower_f = _cuda_lit("float32", a["lower"])
            inv_h_f = _cuda_lit("float32", a["inv_step"])
            m_int_f = f"{float(m_int):.1f}f"
            preamble.append(f"const float sp_u = (sp_x - {lower_f}) * {inv_h_f};")
            preamble.append(f"const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {m_int_f});")
            preamble.append(
                f"int sp_i = static_cast<int>(floorf(sp_uc)); if (sp_i >= {m_int}) sp_i = {m_int - 1}; if (sp_i < 0) sp_i = 0;"
            )
            preamble.append("const float sp_dt = sp_uc - static_cast<float>(sp_i);")
        else:
            lower_d = _cuda_lit("float64", a["lower"])
            inv_h_d = _cuda_lit("float64", a["inv_step"])
            preamble.append(
                f"const double sp_u = (static_cast<double>(sp_x) - {lower_d}) * {inv_h_d};"
            )
            preamble.append(
                f"const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m_int):.1f});"
            )
            preamble.append(
                f"int64_t sp_i = static_cast<int64_t>(floor(sp_uc)); if (sp_i >= {m_int}LL) sp_i = {m_int - 1}LL; if (sp_i < 0LL) sp_i = 0LL;"
            )
            preamble.append(
                f"const {ty} sp_dt = static_cast<{ty}>(sp_uc - static_cast<double>(sp_i));"
            )
        inv_h_l = _cuda_lit(dtype, a["inv_step"])
        if c_step in uniform_constants:
            u_lit = _cuda_lit(dtype, uniform_constants[c_step])
            if dtype == "float32":
                preamble.append(
                    f"const float4 sp_c = make_float4({u_lit}, {u_lit}, {u_lit}, {u_lit});"
                )
            else:
                preamble.append(
                    f"const double sp_p[4] = {{{u_lit}, {u_lit}, {u_lit}, {u_lit}}};"
                )
        elif c_step in static_offsets:
            c_off = static_offsets[c_step]
            if dtype == "float32":
                preamble.append(
                    f"const float4 sp_c = __ldg(reinterpret_cast<const float4*>(static_arena + {c_off}ULL) + (sp_i * {width}LL + ({c[-1]})));"
                )
            else:
                preamble.append(
                    f"const double* sp_p = reinterpret_cast<const double*>(static_arena + {c_off}ULL) + ((sp_i * {width}LL + ({c[-1]})) * 4LL);"
                )
        else:
            # Virtual (e.g. slice_tensor view) or dynamic coeffs table:
            # read the four cubic coefficients via the general device reader.
            c_vals = [
                _rd(c_step, _child_flat(["sp_i", c[-1], f"{k}LL"], c_step))
                for k in range(4)
            ]
            if dtype == "float32":
                preamble.append(
                    f"const float4 sp_c = make_float4({c_vals[0]}, {c_vals[1]}, {c_vals[2]}, {c_vals[3]});"
                )
            else:
                preamble.append(
                    f"const double sp_p[4] = {{{c_vals[0]}, {c_vals[1]}, {c_vals[2]}, {c_vals[3]}}};"
                )
        if dtype == "float32":
            m_int_f = f"{float(m_int):.1f}f"
            if deriv == 0:
                val = "fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sp_c.w, sp_c.z), sp_c.y), sp_c.x)"
            elif deriv == 1:
                val = f"((sp_u >= 0.0f && sp_u < {m_int_f}) ? fmaf(sp_dt, fmaf(3.0f * sp_c.w, sp_dt, 2.0f * sp_c.z), sp_c.y) * {inv_h_l} : 0.0f)"
            elif deriv == 2:
                val = f"((sp_u >= 0.0f && sp_u < {m_int_f}) ? fmaf(6.0f * sp_c.w, sp_dt, 2.0f * sp_c.z) * ({inv_h_l} * {inv_h_l}) : 0.0f)"
            else:
                val = f"((sp_u >= 0.0f && sp_u < {m_int_f}) ? (6.0f * sp_c.w) * ({inv_h_l} * {inv_h_l} * {inv_h_l}) : 0.0f)"
        else:
            if deriv == 0:
                val = "(sp_p[0] + sp_dt * (sp_p[1] + sp_dt * (sp_p[2] + sp_dt * sp_p[3])))"
            elif deriv == 1:
                val = f"((sp_u >= 0.0 && sp_u < {float(m_int):.1f}) ? (sp_p[1] + sp_dt * (2.0 * sp_p[2] + 3.0 * sp_p[3] * sp_dt)) * {inv_h_l} : 0.0)"
            elif deriv == 2:
                val = f"((sp_u >= 0.0 && sp_u < {float(m_int):.1f}) ? (2.0 * sp_p[2] + 6.0 * sp_p[3] * sp_dt) * ({inv_h_l} * {inv_h_l}) : 0.0)"
            else:
                val = f"((sp_u >= 0.0 && sp_u < {float(m_int):.1f}) ? (6.0 * sp_p[3]) * ({inv_h_l} * {inv_h_l} * {inv_h_l}) : 0.0)"
        return preamble, val

    if node.op == "scatter_add":
        child = args[0]
        ax_s = a["axis"]
        positions = a["positions"]
        if not positions:
            return preamble, _zero(dtype)
        c = _hoist_coord_exprs(
            c,
            idx_ty=idx_ty,
            preamble=preamble,
            tmp_counter=tmp_counter,
            skip_axes=frozenset((ax_s,)),
        )
        _, eff_ch_sc = _local_eff_shape(
            sym_shapes[child], node_sym if node_var is not None else None
        )
        if positions == tuple(range(positions[0], positions[0] + len(positions))):
            start, stop = int(positions[0]), int(positions[0] + len(positions))
            src_c = list(c)
            src_c[ax_s] = f"(sc_t - {start}{suf})" if start else "sc_t"
            sub_pre: list[str] = []
            contrib = _emit_device_read_expr(
                child,
                _child_flat(src_c, child),
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=smem_offsets,
                node_var=node_var,
                node_sym=node_sym,
                local_vars=local_vars,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=use_dyn_offs_ptr,
                smem_inlines=smem_inlines,
                fp16_dyn_steps=fp16_dyn_steps,
                lowp_is_bf16=lowp_is_bf16,
                force_i32=force_i32,
                coords_hint=(eff_ch_sc, tuple(src_c)),
                transposed_ns_slots=transposed_ns_slots,
                tmp_counter=tmp_counter,
                preamble=sub_pre,
            )
            preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
            preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
            body = "\n  ".join([*sub_pre, f"sc_acc = {contrib};"])
            preamble.append(
                f"if (sc_t >= {start}{suf} && sc_t < {stop}{suf}) {{\n  {body}\n}}"
            )
            return preamble, "sc_acc"
        target_ext = int(node.spec.shape[ax_s])
        if (
            target_ext <= 512
            and len(positions) <= 512
            and len(set(positions)) == len(positions)
        ):
            # Injective static scatter_add (at most 1 source per target index):
            # emit a compact constant-memory int16 direct lookup with zero CSR loop.
            inv_map = [-1] * target_ext
            for src_pos, tgt_pos in enumerate(positions):
                t_i = int(tgt_pos)
                if 0 <= t_i < target_ext:
                    inv_map[t_i] = src_pos
            src_c = list(c)
            src_c[ax_s] = "sc_r"
            sub_pre: list[str] = []
            contrib = _emit_device_read_expr(
                child,
                _child_flat(src_c, child),
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=smem_offsets,
                node_var=node_var,
                node_sym=node_sym,
                local_vars=local_vars,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=use_dyn_offs_ptr,
                smem_inlines=smem_inlines,
                fp16_dyn_steps=fp16_dyn_steps,
                lowp_is_bf16=lowp_is_bf16,
                force_i32=force_i32,
                coords_hint=(eff_ch_sc, tuple(src_c)),
                transposed_ns_slots=transposed_ns_slots,
                tmp_counter=tmp_counter,
                preamble=sub_pre,
            )
            map_init = ", ".join(str(v) for v in inv_map)
            preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
            preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
            preamble.append(
                f"static constexpr int16_t sc_map[{target_ext}] = {{{map_init}}};"
            )
            preamble.append("const int sc_r_i = static_cast<int>(sc_map[sc_t]);")
            body = "\n  ".join([*sub_pre, f"sc_acc = {contrib};"])
            preamble.append(
                f"if (sc_r_i >= 0) {{\n  const {idx_ty} sc_r = static_cast<{idx_ty}>(sc_r_i);\n  {body}\n}}"
            )
            return preamble, "sc_acc"
        if target_ext <= 128 and len(positions) <= 256:
            # Small multi-hit static scatter_add: emit compact constant-memory
            # int16 CSR tables instead of 64-bit HBM table __ldg indirection.
            buckets: list[list[int]] = [[] for _ in range(target_ext)]
            for src_pos, tgt_pos in enumerate(positions):
                t_i = int(tgt_pos)
                if 0 <= t_i < target_ext:
                    buckets[t_i].append(src_pos)
            sc_ptr: list[int] = [0]
            sc_idx: list[int] = []
            for b in buckets:
                sc_idx.extend(b)
                sc_ptr.append(len(sc_idx))
            src_c = list(c)
            src_c[ax_s] = "sc_r"
            sub_pre = []
            contrib = _emit_device_read_expr(
                child,
                _child_flat(src_c, child),
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=smem_offsets,
                node_var=node_var,
                node_sym=node_sym,
                local_vars=local_vars,
                node_invariant_widths=node_invariant_widths,
                use_dyn_offs_ptr=use_dyn_offs_ptr,
                smem_inlines=smem_inlines,
                fp16_dyn_steps=fp16_dyn_steps,
                lowp_is_bf16=lowp_is_bf16,
                force_i32=force_i32,
                coords_hint=(eff_ch_sc, tuple(src_c)),
                transposed_ns_slots=transposed_ns_slots,
                tmp_counter=tmp_counter,
                preamble=sub_pre,
            )
            sc_uid = tmp_counter[0]
            tmp_counter[0] += 1
            ptr_init = ", ".join(str(v) for v in sc_ptr)
            idx_init = ", ".join(str(v) for v in (sc_idx if sc_idx else [0]))
            preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
            preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
            preamble.append(
                f"static constexpr int16_t sc_ptr_{sc_uid}[{target_ext + 1}] = {{{ptr_init}}};"
            )
            preamble.append(
                f"static constexpr int16_t sc_idx_{sc_uid}[{max(1, len(sc_idx))}] = {{{idx_init}}};"
            )
            preamble.append(
                f"const int sc_beg_{sc_uid} = static_cast<int>(sc_ptr_{sc_uid}[sc_t]);"
            )
            preamble.append(
                f"const int sc_end_{sc_uid} = static_cast<int>(sc_ptr_{sc_uid}[sc_t + 1]);"
            )
            body = "\n  ".join([*sub_pre, f"sc_acc += {contrib};"])
            preamble.append(
                f"for (int sc_q = sc_beg_{sc_uid}; sc_q < sc_end_{sc_uid}; ++sc_q) {{\n"
                f"  const {idx_ty} sc_r = static_cast<{idx_ty}>(sc_idx_{sc_uid}[sc_q]);\n"
                f"  {body}\n"
                "}"
            )
            return preamble, "sc_acc"
        t_off = table_offsets[step_idx]
        src_c = list(c)
        src_c[ax_s] = "sc_r"
        sub_pre: list[str] = []
        contrib = _emit_device_read_expr(
            child,
            _child_flat(src_c, child),
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            force_i32=force_i32,
            coords_hint=(eff_ch_sc, tuple(src_c)),
            transposed_ns_slots=transposed_ns_slots,
            tmp_counter=tmp_counter,
            preamble=sub_pre,
        )
        preamble.append(f"{ty} sc_acc = {_zero(dtype)};")
        preamble.append(f"const {idx_ty} sc_t = {c[ax_s]};")
        preamble.append(
            f"const int64_t* sc_tbl = reinterpret_cast<const int64_t*>(static_arena + {t_off}ULL);"
        )
        preamble.append(
            f"const {idx_ty} sc_beg = static_cast<{idx_ty}>(__ldg(sc_tbl + sc_t));"
        )
        preamble.append(
            f"const {idx_ty} sc_end = static_cast<{idx_ty}>(__ldg(sc_tbl + sc_t + 1));"
        )
        body = "\n  ".join([*sub_pre, f"sc_acc += {contrib};"])
        preamble.append(
            f"for ({idx_ty} sc_q = sc_beg; sc_q < sc_end; ++sc_q) {{\n"
            f"  const {idx_ty} sc_r = static_cast<{idx_ty}>(__ldg(sc_tbl + {target_ext + 1} + sc_q));\n"
            f"  {body}\n"
            "}"
        )
        return preamble, "sc_acc"

    if node.op == "reduce":
        child = args[0]
        src_s = sym_shapes[child]
        _, eff_src = _local_eff_shape(src_s, node_sym if node_var is not None else None)
        red_axes = tuple(a["axes"])
        red_set = set(red_axes)
        red_shape = tuple(eff_src[ax] for ax in red_axes)
        red_dim = _sym_product(red_shape)
        c = _hoist_coord_exprs(
            c, idx_ty=idx_ty, preamble=preamble, tmp_counter=tmp_counter
        )
        red_coords = [
            _cuda_sym_coord("red_r", red_shape, ax, sym_ids, use_i32=use_i32)
            for ax in range(len(red_shape))
        ]
        src_c = []
        d_pos = r_pos = 0
        for ax in range(len(eff_src)):
            if ax in red_set:
                src_c.append(red_coords[r_pos])
                r_pos += 1
            else:
                src_c.append(c[d_pos])
                d_pos += 1
        sub_pre = []
        contrib = _emit_device_read_expr(
            child,
            _child_flat(src_c, child),
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            force_i32=force_i32,
            coords_hint=(eff_src, tuple(src_c)),
            transposed_ns_slots=transposed_ns_slots,
            tmp_counter=tmp_counter,
            preamble=sub_pre,
        )
        acc_dt = _accumulation_dtype(plan, step_idx)
        acc_ty = _ctype(acc_dt)
        preamble.append(f"{acc_ty} red_acc = {_zero(acc_dt)};")
        preamble.append(
            f"const {idx_ty} red_end = {_cuda_sym_expr(red_dim, sym_ids, use_i32=use_i32)};"
        )
        body = "\n  ".join(
            [*sub_pre, f"red_acc += {_cuda_cast(contrib, dtype, acc_dt)};"]
        )
        unroll = (
            "#pragma unroll\n" if (red_dim.is_static and red_dim.factor <= 16) else ""
        )
        preamble.append(
            f"{unroll}for ({idx_ty} red_r = 0; red_r < red_end; ++red_r) {{\n  {body}\n}}"
        )
        return preamble, _cuda_cast("red_acc", acc_dt, dtype)

    if node.op == "sampled_contract":
        lhs_s, rhs_s = args[0], args[1]
        lhs_sym = sym_shapes[lhs_s]
        q_cnt = int(sym_shapes[step_idx][-1].factor)
        k_ext = int(lhs_sym[-1].factor)
        table = table_offsets[step_idx]
        acc_dt = _accumulation_dtype(plan, step_idx)
        q_coord = c[-1]
        batch_coords = c[:-1]
        lhs_flat = _child_flat([*batch_coords, "sc_r", "sc_k"], lhs_s)
        rhs_flat = _child_flat([*batch_coords, "sc_c", "sc_k"], rhs_s)
        sub_pre_sc: list[str] = []
        lhs_rd = _emit_device_read_expr(
            lhs_s,
            lhs_flat,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            force_i32=force_i32,
            tmp_counter=tmp_counter,
            preamble=sub_pre_sc,
        )
        rhs_rd = _emit_device_read_expr(
            rhs_s,
            rhs_flat,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=smem_offsets,
            node_var=node_var,
            node_sym=node_sym,
            local_vars=local_vars,
            node_invariant_widths=node_invariant_widths,
            use_dyn_offs_ptr=use_dyn_offs_ptr,
            smem_inlines=smem_inlines,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=lowp_is_bf16,
            force_i32=force_i32,
            tmp_counter=tmp_counter,
            preamble=sub_pre_sc,
        )
        acc_ty_sc = "double" if acc_dt == "float64" else "float"
        preamble.append(f"const {idx_ty} sc_q = static_cast<{idx_ty}>({q_coord});")
        preamble.append(
            f"const {idx_ty} sc_r = static_cast<{idx_ty}>(__ldg(reinterpret_cast<const std::int64_t*>(static_arena + {table}ULL) + static_cast<size_t>(sc_q)));"
        )
        preamble.append(
            f"const {idx_ty} sc_c = static_cast<{idx_ty}>(__ldg(reinterpret_cast<const std::int64_t*>(static_arena + {table}ULL) + static_cast<size_t>(sc_q + {q_cnt})));"
        )
        preamble.append(f"{acc_ty_sc} sc_acc = static_cast<{acc_ty_sc}>(0);")
        preamble.append(
            f"for ({idx_ty} sc_k = 0; sc_k < static_cast<{idx_ty}>({k_ext}); ++sc_k) {{"
        )
        for sp_ln in sub_pre_sc:
            preamble.append(f"  {sp_ln}")
        preamble.append(
            f"  sc_acc += {_cuda_cast(lhs_rd, plan.steps[lhs_s].node.spec.dtype, acc_dt)} * {_cuda_cast(rhs_rd, plan.steps[rhs_s].node.spec.dtype, acc_dt)};"
        )
        preamble.append("}")
        coeff_pair = a["coefficient"]
        if coeff_pair != (1, 1):
            preamble.append(f"sc_acc *= {_cuda_lit(acc_dt, coeff_pair)};")
        return preamble, _cuda_cast("sc_acc", acc_dt, dtype)

    if node.op == "einsum":
        # Map every label to its domain SymDim (using local factor on leading node_sym in local_mode).
        domains: dict[int, SymDim] = {}
        for ch, lbls in zip(args, a["labels"], strict=True):
            cs = sym_shapes[ch]
            _, eff_c = _local_eff_shape(cs, node_sym if node_var is not None else None)
            for lbl, dim in zip(lbls, eff_c, strict=True):
                domains[lbl] = dim
        out_lbls = tuple(a["output"])
        # Hoist output coordinate expressions out of the inner contraction loop so
        # non-power-of-2 integer divisions/modulos are evaluated once per output element!
        out_map: dict[int, str] = {}
        for ax, lbl in enumerate(out_lbls):
            ce = c[ax]
            if "/" in ce or "%" in ce:
                oc_var = f"oc_{ax}"
                preamble.append(
                    f"const {idx_ty} {oc_var} = static_cast<{idx_ty}>({ce});"
                )
                out_map[lbl] = oc_var
            else:
                out_map[lbl] = ce
        red_lbls = sorted(lbl for lbl in domains if lbl not in out_map)
        red_shape = tuple(domains[lbl] for lbl in red_lbls)
        red_dim = _sym_product(red_shape)
        red_map = {
            lbl: _cuda_sym_coord("ein_r", red_shape, ax, sym_ids, use_i32=use_i32)
            for ax, lbl in enumerate(red_lbls)
        }
        all_map = {**out_map, **red_map}
        sub_pre = []
        factors: list[str] = []
        for ch, lbls in zip(args, a["labels"], strict=True):
            coords_ch = [all_map[lbl] for lbl in lbls]
            factors.append(
                _emit_device_read_expr(
                    ch,
                    _child_flat(coords_ch, ch),
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=smem_offsets,
                    node_var=node_var,
                    node_sym=node_sym,
                    local_vars=local_vars,
                    node_invariant_widths=node_invariant_widths,
                    use_dyn_offs_ptr=use_dyn_offs_ptr,
                    smem_inlines=smem_inlines,
                    fp16_dyn_steps=fp16_dyn_steps,
                    lowp_is_bf16=lowp_is_bf16,
                    force_i32=force_i32,
                    tmp_counter=tmp_counter,
                    preamble=sub_pre,
                )
            )
        prod_expr = " * ".join(f"({f})" for f in factors) or _cuda_lit(dtype, (1, 1))
        acc_dt = _accumulation_dtype(plan, step_idx)
        acc_ty = _ctype(acc_dt)
        coeff = a["coefficient"]
        if red_dim.is_static and red_dim.factor == 1:
            preamble.append(f"const {idx_ty} ein_r = 0;")
            preamble.extend(sub_pre)
            preamble.append(
                f"const {acc_ty} ein_acc = {_cuda_cast(prod_expr, dtype, acc_dt)};"
            )
        else:
            preamble.append(f"{acc_ty} ein_acc = {_zero(acc_dt)};")
            preamble.append(
                f"const {idx_ty} ein_end = {_cuda_sym_expr(red_dim, sym_ids, use_i32=use_i32)};"
            )
            body = "\n  ".join(
                [*sub_pre, f"ein_acc += {_cuda_cast(prod_expr, dtype, acc_dt)};"]
            )
            unroll = (
                "#pragma unroll\n"
                if (red_dim.is_static and red_dim.factor <= 16)
                else ""
            )
            preamble.append(
                f"{unroll}for ({idx_ty} ein_r = 0; ein_r < ein_end; ++ein_r) {{\n  {body}\n}}"
            )
        narrowed = _cuda_cast("ein_acc", acc_dt, dtype)
        if coeff == (1, 1):
            return preamble, narrowed
        return preamble, f"({narrowed} * {_cuda_lit(dtype, coeff)})"

    raise ValueError(f"unsupported dynamic CUDA primitive: {node.op}")
