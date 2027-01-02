"""Shared pure-Python helpers for CUDA E-axis dematerialization and inline-edge lowering.

Contains model-agnostic graph-pattern matchers, static view/constant resolution,
SSA per-edge TensorIR op emission helpers, and reusable CUDA device/host snippet
builders shared across ``cuda_dynamic_bss_inline_edge``,
``cuda_dynamic_edge_demat``, and ``cuda_dynamic_edge_demat_subwarp``.

This module is strictly stdlib-only (no NumPy imports) and emits only reusable
device/host fragments — never kernel declarations.
"""

from __future__ import annotations

import struct
import typing
from fractions import Fraction
from math import prod

from ...ir.dynamic_symbolic import SymDim

_PURE_EDGE_OPS = frozenset(
    (
        "input",
        "constant",
        "add",
        "multiply",
        "divide",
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
        "stop_gradient",
        "reshape",
        "broadcast",
        "transpose",
        "slice",
        "concat",
        "gather",
        "indexed_gather",
        "scatter_add",
        "reduce",
        "scaled_bilinear",
        "runtime_indexed_select",
        "cubic_spline_1d",
        "einsum",
    )
)

_STATIC_VIEW_OPS = frozenset(
    (
        "reshape",
        "stop_gradient",
        "gather",
        "indexed_gather",
        "slice",
        "transpose",
        "broadcast",
    )
)

_SCALAR_VIEW_OPS = frozenset(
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

_UNARY_MATH_FN_MAP: dict[str, str] = {
    "tanh": "tanhf",
    "exp": "__expf",
    "expm1": "expm1f",
    "log": "logf",
    "log1p": "log1pf",
    "sin": "sinf",
    "cos": "cosf",
    "abs": "fabsf",
}

_CMP_OP_MAP: dict[str, str] = {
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

_ELEMENTWISE_SHARDABLE_OPS = (
    _PURE_EDGE_OPS
    - _SCALAR_VIEW_OPS
    - frozenset(
        (
            "input",
            "constant",
            "scatter_add",
            "reduce",
            "scaled_bilinear",
            "runtime_indexed_select",
            "cubic_spline_1d",
            "einsum",
        )
    )
)


def _dtype_to_ctype(dt: str) -> str:
    """Return the CUDA C++ scalar type name for a TensorIR dtype."""
    if dt == "int64":
        return "int64_t"
    if dt == "float64":
        return "double"
    if dt == "bool":
        return "bool"
    return "float"


def _dtype_zero_lit(dt: str, *, int_zero: str = "0.0f") -> str:
    """Return the CUDA C++ zero literal for a TensorIR dtype."""
    if dt == "float64":
        return "0.0"
    if dt == "int64":
        return int_zero
    return "0.0f"


def _uniform_val_to_float(val: typing.Any) -> float:
    if not isinstance(val, tuple):
        return float(val)
    if len(val) == 2 and isinstance(val[0], int) and isinstance(val[1], int):
        return float(Fraction(val[0], val[1]))
    if len(val) >= 1:
        return _uniform_val_to_float(val[0])
    raise ValueError("empty tuple uniform constant")


def _f32_lit(val: float) -> str:
    if val == 0.0:
        return "0.0f"
    if val == 1.0:
        return "1.0f"
    if val == -1.0:
        return "-1.0f"
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    return f"({f32:.9e}f)"


def _f64_lit(val: float) -> str:
    if val == 0.0:
        return "0.0"
    if val == 1.0:
        return "1.0"
    if val == -1.0:
        return "-1.0"
    return f"({float(val):.17e})"


def _tail_shape(sh: tuple[SymDim, ...]) -> tuple[int, ...]:
    """Return static trailing shape after axis 0 (``SymDim('E', 1)``)."""
    return tuple(int(d.factor) for d in sh[1:])


def _unravel(flat: int, shape: tuple[int, ...]) -> list[int]:
    coords = [0] * len(shape)
    rem = flat
    for ax in range(len(shape) - 1, -1, -1):
        dim = shape[ax]
        coords[ax] = rem % dim if dim > 0 else 0
        rem //= dim if dim > 0 else 1
    return coords


def _ravel(coords: typing.Sequence[int], shape: tuple[int, ...]) -> int:
    flat = 0
    for c, dim in zip(coords, shape, strict=True):
        flat = flat * dim + c
    return flat


def _is_e_step(sh: tuple[SymDim, ...], edge_sym: str = "E") -> bool:
    return any(d.sym == edge_sym for d in sh)


def _is_static_step(sh: tuple[SymDim, ...]) -> bool:
    return all(d.sym is None for d in sh)


def _scalar_step_shape_1(
    sym_shapes: list[tuple[SymDim, ...]], s: int, edge_sym: str | None = None
) -> tuple[int, ...]:
    sh = sym_shapes[s]
    is_dyn_lead = (
        _is_e_step(sh, edge_sym)
        if edge_sym is not None
        else (
            bool(sh)
            and sh[0].sym is not None
            and sh[0].factor == 1
            and all(d.sym is None for d in sh[1:])
        )
    )
    if is_dyn_lead:
        return (1, *_tail_shape(sh))
    return tuple(int(d.factor) for d in sh)


def _resolve_static_view_root(
    plan: typing.Any,
    static_offsets: typing.Mapping[int, int],
    s: int,
) -> int | None:
    """Resolve the materialized ``static_arena`` producer step through static view ops."""
    cur = s
    seen: set[int] = set()
    while cur not in seen:
        if cur in static_offsets:
            return cur
        seen.add(cur)
        st = plan.steps[cur]
        if st.node.op in _STATIC_VIEW_OPS and len(st.inputs) == 1:
            if st.node.op in ("gather", "indexed_gather"):
                pos = tuple(int(p) for p in st.node.attrs.get("positions", ()))
                if not pos or (
                    pos != tuple(range(pos[0], pos[0] + len(pos))) and len(pos) > 16
                ):
                    return None
            cur = st.inputs[0]
            continue
        break
    return None


def _resolve_static_offset(
    plan: typing.Any,
    static_offsets: typing.Mapping[int, int],
    s: int,
) -> int | None:
    """Resolve static_arena byte offset for a static step, unwrapping layout-preserving views."""
    cur = s
    seen: set[int] = set()
    while cur not in seen:
        if cur in static_offsets:
            return static_offsets[cur]
        seen.add(cur)
        st = plan.steps[cur]
        if st.node.op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            cur = st.inputs[0]
            continue
        break
    return None


def _resolve_static_step_exprs(
    s: int,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: typing.Mapping[int, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    exprs: dict[int, list[str]],
    bool_literals: tuple[str, str] = ("1", "0"),
    unwrap_view: typing.Callable[[typing.Any, int], tuple[int, bool]] | None = None,
    support_fp64: bool = True,
) -> list[str]:
    """Return cached scalar C++ literal/``__ldg`` expressions for a static step ``s``."""
    if s in exprs:
        return exprs[s]
    sh = sym_shapes[s]
    assert _is_static_step(sh), f"unexpected unresolved dynamic step {s}"
    size = int(prod(d.factor for d in sh))
    if unwrap_view is not None:
        s_root, s_trans = unwrap_view(plan, s)
    else:
        s_root, s_trans = s, False
    st = plan.steps[s_root]
    dt = st.node.spec.dtype
    true_lit, false_lit = bool_literals
    if s_root in uniform_constants:
        fv = _uniform_val_to_float(uniform_constants[s_root])
        if dt == "int64":
            lit = f"{int(fv)}LL"
        elif dt == "bool":
            lit = true_lit if fv != 0.0 else false_lit
        elif support_fp64 and dt == "float64":
            lit = _f64_lit(fv)
        else:
            lit = _f32_lit(fv)
        exprs[s] = [lit] * size
        return exprs[s]
    if st.node.op == "constant":
        vals = st.node.attrs.get("values", ())
        out_l: list[str] = []
        for v in vals:
            if dt == "bool":
                out_l.append(true_lit if bool(v) else false_lit)
            elif dt == "int64":
                iv = int(Fraction(*v)) if isinstance(v, tuple) else int(v)
                out_l.append(f"{iv}LL")
            else:
                fv = float(Fraction(*v)) if isinstance(v, tuple) else float(v)
                out_l.append(
                    _f64_lit(fv) if (support_fp64 and dt == "float64") else _f32_lit(fv)
                )
        if s_trans and len(sh) == 2:
            r_d, c_d = int(sh[0].factor), int(sh[1].factor)
            out_l = [out_l[c * r_d + r] for r in range(r_d) for c in range(c_d)]
        exprs[s] = out_l
        return out_l
    if unwrap_view is not None:
        off = static_offsets[s_root]
        ctype = "int64_t" if dt == "int64" else "float"
    else:
        off_opt = _resolve_static_offset(plan, static_offsets, s_root)
        if off_opt is None:
            raise KeyError(f"missing static offset for step {s}")
        off = off_opt
        ctype = _dtype_to_ctype(dt)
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


def _resolve_static_view_flat_index(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: typing.Mapping[int, int],
    s: int,
    coords: list[str],
) -> tuple[int, str]:
    """Map multi-dim index expressions ``coords`` on static step ``s`` to ``(root_off, flat_idx_expr)``."""
    cur = s
    cur_coords = list(coords)
    while cur not in static_offsets:
        st = plan.steps[cur]
        op = st.node.op
        a = st.node.attrs
        cur_sh = tuple(int(d.factor) for d in sym_shapes[cur])
        in_s = st.inputs[0]
        in_sh = tuple(int(d.factor) for d in sym_shapes[in_s])
        if op in ("reshape", "stop_gradient"):
            if cur_sh != in_sh:
                flat = cur_coords[0] if cur_coords else "0LL"
                for ax_i in range(1, len(cur_sh)):
                    flat = f"({flat} * {cur_sh[ax_i]}LL + ({cur_coords[ax_i]}))"
                if in_s in static_offsets:
                    return static_offsets[in_s], flat
                new_coords: list[str] = []
                stride = 1
                strides = [1] * len(in_sh)
                for ax_i in range(len(in_sh) - 1, -1, -1):
                    strides[ax_i] = stride
                    stride *= in_sh[ax_i]
                for ax_i, dim_v in enumerate(in_sh):
                    s_v = strides[ax_i]
                    q = flat if s_v == 1 else f"(({flat}) / {s_v}LL)"
                    c_e = q if ax_i == 0 else f"({q} % {dim_v}LL)"
                    new_coords.append(c_e)
                cur_coords = new_coords
        elif op in ("gather", "indexed_gather"):
            ax = int(a["axis"])
            pos = tuple(int(p) for p in a["positions"])
            c_old = cur_coords[ax]
            if pos == tuple(range(pos[0], pos[0] + len(pos))):
                if pos[0] != 0:
                    cur_coords[ax] = f"(({c_old}) + {pos[0]}LL)"
            else:
                chain_e = f"{pos[-1]}LL"
                for pi in range(len(pos) - 2, -1, -1):
                    chain_e = f"(({c_old}) == {pi}LL ? {pos[pi]}LL : {chain_e})"
                cur_coords[ax] = chain_e
        elif op == "slice":
            for ax_i, (lo, _) in enumerate(a["ranges"]):
                lo_i = int(lo)
                if lo_i != 0:
                    cur_coords[ax_i] = f"(({cur_coords[ax_i]}) + {lo_i}LL)"
        elif op == "transpose":
            perm = tuple(int(p) for p in a["axes"])
            inv = [0] * len(perm)
            for out_ax, src_ax in enumerate(perm):
                inv[src_ax] = out_ax
            cur_coords = [cur_coords[inv[src_ax]] for src_ax in range(len(in_sh))]
        elif op == "broadcast":
            b_axes = tuple(int(ax) for ax in a["axes"])
            cur_coords = [cur_coords[ax] for ax in b_axes]
        else:
            raise KeyError(f"unsupported static view op {op} at step {cur}")
        cur = in_s

    root_sh = tuple(int(d.factor) for d in sym_shapes[cur])
    flat = cur_coords[0] if cur_coords else "0LL"
    for ax_i in range(1, len(root_sh)):
        flat = f"({flat} * {root_sh[ax_i]}LL + ({cur_coords[ax_i]}))"
    return static_offsets[cur], flat


# ---------------------------------------------------------------------------
# Shared CSR edge-graph matching & structural validation helpers
# ---------------------------------------------------------------------------


def find_csr_edge_inputs(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    edge_sym: str = "E",
    canonical_dst_idx_step: int | None = None,
    require_dst_idx: bool = True,
) -> tuple[int, int | None, int | None, int | None, set[int]] | None:
    """Locate and validate CSR E-axis runtime inputs (edge_vec, dst_idx, dst/src types).

    Rejects any unexpected E-axis input (e.g. ``src_idx``, ``edge_mask``).
    When ``require_dst_idx`` is False (BSS matcher), ``canonical_dst_idx_step`` is
    seeded into ``allowed_e_inputs`` and any ``dst_idx`` input must match it.
    """
    edge_vec_step: int | None = None
    dst_idx_step: int | None = None
    dst_type_e_step: int | None = None
    src_type_e_step: int | None = None
    allowed_e_inputs: set[int] = set()
    if not require_dst_idx and canonical_dst_idx_step is not None:
        allowed_e_inputs.add(canonical_dst_idx_step)

    for inp_i in plan.inputs:
        if not _is_e_step(sym_shapes[inp_i], edge_sym):
            continue
        name = plan.steps[inp_i].node.attrs.get("name")
        is_e_i64 = (
            sym_shapes[inp_i] == (SymDim(edge_sym, 1),)
            and plan.steps[inp_i].node.spec.dtype == "int64"
        )
        if name == "edge_vec":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1), SymDim(None, 3))
                or plan.steps[inp_i].node.spec.dtype != "float32"
            ):
                return None
            edge_vec_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif require_dst_idx and (
            (canonical_dst_idx_step is not None and inp_i == canonical_dst_idx_step)
            or (canonical_dst_idx_step is None and name == "dst_idx")
        ):
            if not is_e_i64:
                return None
            dst_idx_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif not require_dst_idx and name == "dst_idx":
            if inp_i != canonical_dst_idx_step:
                return None
            dst_idx_step = inp_i
        elif name == "dst_type_e":
            if not is_e_i64:
                return None
            dst_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "src_type_e":
            if not is_e_i64:
                return None
            src_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        else:
            return None

    if edge_vec_step is None or (require_dst_idx and dst_idx_step is None):
        return None
    return (
        edge_vec_step,
        dst_idx_step,
        dst_type_e_step,
        src_type_e_step,
        allowed_e_inputs,
    )


def find_unique_edge_grad_output(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    edge_sym: str = "E",
    excluded_steps: frozenset[int] = frozenset(),
    uniform_constants: typing.Mapping[int, typing.Any] | None = None,
) -> int | None:
    """Verify ``edge_grad (E, 3) float32`` is present and is the only E-axis output."""
    u_consts = uniform_constants or {}
    edge_grad_step: int | None = None
    for out_name, step_idx in plan.outputs:
        if not _is_e_step(sym_shapes[step_idx], edge_sym):
            continue
        if (
            out_name != "edge_grad"
            or step_idx in excluded_steps
            or step_idx in u_consts
            or sym_shapes[step_idx] != (SymDim(edge_sym, 1), SymDim(None, 3))
            or plan.steps[step_idx].node.spec.dtype != "float32"
        ):
            return None
        edge_grad_step = step_idx
    return edge_grad_step


def validate_edge_axis_structural_op(
    plan: typing.Any,
    st: typing.Any,
    *,
    require_sum_reduce: bool = False,
) -> bool:
    """Validate that structural ops never cross or alter axis 0 (the edge axis)."""
    op = st.node.op
    if op == "reduce":
        if 0 in st.node.attrs.get("axes", ()):
            return False
        if require_sum_reduce and st.node.attrs.get("operation", "sum") != "sum":
            return False
    if (
        op in ("concat", "gather", "indexed_gather", "scatter_add")
        and int(st.node.attrs.get("axis", -1)) == 0
    ):
        return False
    if op == "transpose" and int(st.node.attrs["axes"][0]) != 0:
        return False
    return not (
        op == "slice"
        and st.node.attrs["ranges"][0]
        != (
            0,
            st.inputs and plan.steps[st.inputs[0]].node.spec.shape[0],
        )
    )


# ---------------------------------------------------------------------------
# Shared SSA view tracing & pointwise op emission helpers
# ---------------------------------------------------------------------------


def trace_view_elem_source(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    step_id: int,
    elem_k: int,
) -> tuple[int, int] | None:
    """Map flat element ``elem_k`` of a pure view step to ``(input_step, input_elem_k)``.

    Returns ``None`` when ``step_id`` is not one of the 1-to-1 view ops
    (``reshape``, ``stop_gradient``, ``broadcast``, ``transpose``, ``slice``,
    ``concat``, ``gather``, ``indexed_gather``) or if ``concat`` index falls
    out of range.
    """
    st = plan.steps[step_id]
    op = st.node.op
    a = st.node.attrs
    if op in ("reshape", "stop_gradient"):
        return st.inputs[0], elem_k
    out_sh = _scalar_step_shape_1(sym_shapes, step_id)
    if op == "broadcast":
        ch = st.inputs[0]
        ch_sh = _scalar_step_shape_1(sym_shapes, ch)
        b_axes = tuple(int(ax) for ax in a["axes"])
        oc = _unravel(elem_k, out_sh)
        return ch, _ravel([oc[ax] for ax in b_axes], ch_sh)
    if op == "transpose":
        ch = st.inputs[0]
        ch_sh = _scalar_step_shape_1(sym_shapes, ch)
        perm = tuple(int(ax) for ax in a["axes"])
        inv = [0] * len(perm)
        for out_ax, src_ax in enumerate(perm):
            inv[src_ax] = out_ax
        oc = _unravel(elem_k, out_sh)
        return ch, _ravel([oc[inv[sa]] for sa in range(len(ch_sh))], ch_sh)
    if op == "slice":
        ch = st.inputs[0]
        ch_sh = _scalar_step_shape_1(sym_shapes, ch)
        ranges = a["ranges"]
        oc = _unravel(elem_k, out_sh)
        return ch, _ravel(
            [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))], ch_sh
        )
    if op == "concat":
        ax_c = int(a["axis"])
        oc = _unravel(elem_k, out_sh)
        pos = oc[ax_c]
        cursor = 0
        for ch in st.inputs:
            csh = _scalar_step_shape_1(sym_shapes, ch)
            ext = csh[ax_c]
            if pos < cursor + ext:
                cc = list(oc)
                cc[ax_c] = pos - cursor
                return ch, _ravel(cc, csh)
            cursor += ext
        return None
    if op in ("gather", "indexed_gather"):
        ch = st.inputs[0]
        ch_sh = _scalar_step_shape_1(sym_shapes, ch)
        ax_g = int(a["axis"])
        positions = tuple(int(p) for p in a["positions"])
        oc = _unravel(elem_k, out_sh)
        cc = list(oc)
        cc[ax_g] = positions[oc[ax_g]] if positions else 0
        return ch, _ravel(cc, ch_sh)
    return None


def emit_view_remap(
    op: str,
    a: typing.Mapping[str, typing.Any],
    out_sh: tuple[int, ...],
    ch_sh: tuple[int, ...],
    ch_e: typing.Sequence[str],
    *,
    needed: set[int] | None = None,
    zero_lit: str = "0.0f",
) -> list[str]:
    """Emit zero-copy element-expression remapping for ``broadcast``/``transpose``/``gather``."""
    out_w = int(prod(out_sh))
    res: list[str] = []
    if op == "broadcast":
        b_axes = tuple(int(ax) for ax in a["axes"])
        for k in range(out_w):
            if needed is not None and k not in needed:
                res.append(zero_lit)
                continue
            oc = _unravel(k, out_sh)
            res.append(ch_e[_ravel([oc[ax] for ax in b_axes], ch_sh)])
    elif op == "transpose":
        perm = tuple(int(ax) for ax in a["axes"])
        inv = [0] * len(perm)
        for out_ax, src_ax in enumerate(perm):
            inv[src_ax] = out_ax
        for k in range(out_w):
            if needed is not None and k not in needed:
                res.append(zero_lit)
                continue
            oc = _unravel(k, out_sh)
            res.append(ch_e[_ravel([oc[inv[sa]] for sa in range(len(ch_sh))], ch_sh)])
    elif op in ("gather", "indexed_gather"):
        ax_g = int(a["axis"])
        positions = tuple(int(p) for p in a["positions"])
        for k in range(out_w):
            if needed is not None and k not in needed:
                res.append(zero_lit)
                continue
            oc = _unravel(k, out_sh)
            cc = list(oc)
            cc[ax_g] = positions[oc[ax_g]] if positions else 0
            res.append(ch_e[_ravel(cc, ch_sh)])
    else:
        raise ValueError(f"unsupported view remap op: {op}")
    return res


def parse_static_weight_einsum(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    s: int,
    st: typing.Any,
    *,
    static_offsets: typing.Mapping[int, int],
) -> tuple[int, int, int, bool, float]:
    """Parse a per-edge static-weight 2D ``einsum`` into ``(e_in_s, w_in_s, w_off, w_is_km, coef_f)``."""
    a = st.node.attrs
    labels = tuple(tuple(int(x) for x in lbl) for lbl in a["labels"])
    out_lbl = tuple(int(x) for x in a["output"])
    coef_f = float(Fraction(*a.get("coefficient", (1, 1))))
    in0_s, in1_s = st.inputs
    if (not _is_static_step(sym_shapes[in0_s])) and _is_static_step(sym_shapes[in1_s]):
        e_in_s, w_in_s = in0_s, in1_s
        e_lbl, w_lbl = labels[0], labels[1]
    elif (not _is_static_step(sym_shapes[in1_s])) and _is_static_step(
        sym_shapes[in0_s]
    ):
        e_in_s, w_in_s = in1_s, in0_s
        e_lbl, w_lbl = labels[1], labels[0]
    else:
        raise ValueError(f"unsupported einsum operands in edge subgraph: step {s}")
    w_off = _resolve_static_offset(plan, static_offsets, w_in_s)
    if w_off is None:
        raise KeyError(f"missing static offset for einsum weight step {w_in_s}")
    w_is_km = w_lbl[0] == e_lbl[1] and w_lbl[1] == out_lbl[1]
    assert w_is_km or (w_lbl[0] == out_lbl[1] and w_lbl[1] == e_lbl[1]), (
        f"unsupported einsum labels {labels} -> {out_lbl}"
    )
    return e_in_s, w_in_s, w_off, w_is_km, coef_f


def build_static_select_row_expr(
    idx_steps: typing.Sequence[int],
    tab_sh: tuple[int, ...],
    get_idx_expr: typing.Callable[[int], str],
) -> str:
    """Build flattened multi-axis leading row-index expression for ``runtime_indexed_select``."""
    row_expr = f"({get_idx_expr(idx_steps[0])})"
    for ax_i in range(1, len(idx_steps)):
        row_expr = (
            f"({row_expr} * {int(tab_sh[ax_i])}LL + ({get_idx_expr(idx_steps[ax_i])}))"
        )
    return row_expr


def emit_unary_elem_op(
    op: str,
    a: typing.Mapping[str, typing.Any],
    s: int,
    e0: typing.Sequence[str],
    out_w: int,
    *,
    var_prefix: str,
    ctype: str,
    zero_lit: str,
    needed: set[int] | None = None,
) -> tuple[list[str], list[str]]:
    """Emit SSA C++ statements for unary elementwise ops (sqrt, power, math, clip, cast, logical_not)."""
    stmts: list[str] = []
    res: list[str] = []
    if op == "power":
        exp_val = float(Fraction(*a["exponent"]))
        exp_lit = _f32_lit(exp_val)
        for k in range(out_w):
            if needed is not None and k not in needed:
                res.append(zero_lit)
            elif exp_val == 0.0:
                res.append("1.0f")
            elif exp_val == 1.0:
                res.append(e0[k])
            else:
                vn = f"{var_prefix}_{s}_{k}"
                if exp_val == 2.0:
                    rhs = f"({e0[k]}) * ({e0[k]})"
                elif exp_val == -1.0:
                    rhs = f"gqc_safe_div(1.0f, {e0[k]})"
                elif exp_val == 0.5:
                    rhs = f"sqrtf({e0[k]})"
                else:
                    rhs = f"powf({e0[k]}, {exp_lit})"
                stmts.append(f"const float {vn} = {rhs};")
                res.append(vn)
        return stmts, res

    if op == "sqrt":
        out_ct, dead_lit = "float", zero_lit

        def _mk_rhs(x: str) -> str:
            return f"sqrtf({x})"
    elif op in _UNARY_MATH_FN_MAP:
        fn = _UNARY_MATH_FN_MAP[op]
        out_ct, dead_lit = "float", zero_lit

        def _mk_rhs(x: str) -> str:
            return f"{fn}({x})"
    elif op == "clip":
        lo = _f32_lit(float(Fraction(*a["lower"])))
        hi = _f32_lit(float(Fraction(*a["upper"])))
        out_ct, dead_lit = "float", zero_lit

        def _mk_rhs(x: str) -> str:
            return f"fminf(fmaxf({x}, {lo}), {hi})"
    elif op == "logical_not":
        out_ct, dead_lit = "bool", "false"

        def _mk_rhs(x: str) -> str:
            return f"!({x})"
    elif op == "cast":
        out_ct, dead_lit = ctype, zero_lit

        def _mk_rhs(x: str) -> str:
            return f"static_cast<{ctype}>({x})"
    else:
        raise ValueError(f"unsupported unary op: {op}")

    for k in range(out_w):
        if needed is not None and k not in needed:
            res.append(dead_lit)
            continue
        vn = f"{var_prefix}_{s}_{k}"
        stmts.append(f"const {out_ct} {vn} = {_mk_rhs(e0[k])};")
        res.append(vn)
    return stmts, res


def emit_divide_op(
    plan: typing.Any,
    s: int,
    st: typing.Any,
    out_w: int,
    *,
    var_prefix: str,
    dt: str,
    ctype: str,
    zero_lit: str,
    exprs: typing.Mapping[int, list[str]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    get_exprs: typing.Callable[[int], list[str]],
    read_pair: typing.Callable[[int], tuple[str, str]],
    allow_shared_opt: bool = True,
    needed: set[int] | None = None,
) -> tuple[list[str], list[str]]:
    """Emit algebraically simplified elementwise ``divide`` (reciprocal/``rsqrtf``/``gqc_safe_div``)."""
    stmts: list[str] = []
    in1_s = st.inputs[1]
    in1_st = plan.steps[in1_s]
    sqrt_arg_e: list[str] | None = None
    if (
        allow_shared_opt
        and in1_st.node.op == "sqrt"
        and len(in1_st.inputs) == 1
        and (
            in1_st.inputs[0] in exprs
            or in1_st.inputs[0] in uniform_constants
            or in1_st.inputs[0] in static_offsets
        )
    ):
        sqrt_arg_e = get_exprs(in1_st.inputs[0])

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

    shared_inv_var: str | None = None
    if allow_shared_opt and denom_const_f is None and dt == "float32" and out_w >= 2:
        e1_full = get_exprs(in1_s)
        if len(set(e1_full)) == 1:
            shared_inv_var = f"{var_prefix}_{s}_inv"
            if sqrt_arg_e is not None and len(set(sqrt_arg_e)) == 1:
                stmts.append(
                    f"const float {shared_inv_var} = (({sqrt_arg_e[0]}) > 0.0f) ? rsqrtf({sqrt_arg_e[0]}) : 0.0f;"
                )
            else:
                stmts.append(
                    f"const float {shared_inv_var} = gqc_safe_div(1.0f, {e1_full[0]});"
                )

    res: list[str] = []
    for k in range(out_w):
        if needed is not None and k not in needed:
            res.append(zero_lit)
            continue
        a_k, b_k = read_pair(k)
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
    return stmts, res


def emit_binary_cmp_or_minmax_op(
    op: str,
    a: typing.Mapping[str, typing.Any],
    s: int,
    out_w: int,
    *,
    var_prefix: str,
    zero_lit: str,
    read_pair: typing.Callable[[int], tuple[str, str]],
    needed: set[int] | None = None,
) -> tuple[list[str], list[str]]:
    """Emit SSA C++ statements for ``maximum``/``minimum``/comparisons/``logical_and``/``logical_or``."""
    stmts: list[str] = []
    res: list[str] = []
    if op in ("maximum", "minimum"):
        fn = "fmaxf" if op == "maximum" else "fminf"
        out_ct, dead_lit = "float", zero_lit

        def _mk_rhs(x: str, y: str) -> str:
            return f"{fn}({x}, {y})"
    else:
        if op in ("logical_and", "logical_or"):
            sym_op = "&&" if op == "logical_and" else "||"
        else:
            cmp_key = (
                str(a.get("kind", a.get("operator", ""))) if op == "compare" else op
            )
            sym_op = _CMP_OP_MAP[cmp_key]
        out_ct, dead_lit = "bool", "false"

        def _mk_rhs(x: str, y: str) -> str:
            return f"(({x}) {sym_op} ({y}))"

    for k in range(out_w):
        if needed is not None and k not in needed:
            res.append(dead_lit)
            continue
        a_k, b_k = read_pair(k)
        vn = f"{var_prefix}_{s}_{k}"
        stmts.append(f"const {out_ct} {vn} = {_mk_rhs(a_k, b_k)};")
        res.append(vn)
    return stmts, res


def emit_mul_elem(
    a_k: str,
    b_k: str,
    *,
    s: int,
    k: int,
    var_prefix: str,
    ctype: str,
    zero_lit: str,
    inline: bool,
    stmts: list[str],
) -> str:
    """Emit one algebraically simplified elementwise ``multiply`` expression."""
    if a_k in ("0.0f", "0.0") or b_k in ("0.0f", "0.0"):
        return zero_lit
    if a_k in ("1.0f", "1.0"):
        return b_k
    if b_k in ("1.0f", "1.0"):
        return a_k
    if inline:
        return f"(({a_k}) * ({b_k}))"
    vn = f"{var_prefix}_{s}_{k}"
    stmts.append(f"const {ctype} {vn} = ({a_k}) * ({b_k});")
    return vn


def emit_bucket_sum_terms(
    buckets: typing.Sequence[typing.Sequence[str]],
    *,
    s: int,
    var_prefix: str,
    ctype: str,
    zero_lit: str,
    stmts: list[str],
    needed: set[int] | None = None,
    sequential_threshold: int | None = None,
    post_reduce_stmt: typing.Callable[[str], str] | None = None,
) -> list[str]:
    """Emit summed SSA expressions for each bucket in ``scatter_add`` or ``reduce``."""
    res: list[str] = []
    for k, terms in enumerate(buckets):
        if (needed is not None and k not in needed) or not terms:
            res.append(zero_lit)
        elif len(terms) == 1 and post_reduce_stmt is None:
            res.append(terms[0])
        else:
            vn = f"{var_prefix}_{s}_{k}"
            if sequential_threshold is not None and len(terms) > sequential_threshold:
                stmts.append(f"{ctype} {vn} = {zero_lit};")
                for t_e in terms:
                    stmts.append(f"{vn} += ({t_e});")
            else:
                qual = "" if post_reduce_stmt is not None else "const "
                stmts.append(f"{qual}{ctype} {vn} = {' + '.join(terms)};")
            if post_reduce_stmt is not None:
                stmts.append(post_reduce_stmt(vn))
            res.append(vn)
    return res


def format_add_term(val: str, cf: tuple[int, int], *, dt: str) -> str | None:
    """Format one weighted ``add`` operand term, or ``None`` when algebraically zero."""
    if cf == (0, 1) or val in ("0.0f", "0.0"):
        return None
    if cf == (1, 1):
        return f"({val})"
    if cf == (-1, 1):
        return f"(-({val}))"
    lit_fn = _f64_lit if dt == "float64" else _f32_lit
    return f"({lit_fn(float(Fraction(*cf)))} * ({val}))"


# ---------------------------------------------------------------------------
# Shared CUDA device-body & host-launch snippet builders
# ---------------------------------------------------------------------------


def emit_skip_ahead_neighbor_loop(
    *,
    init_e: str,
    step_e: str,
    body: str,
    need_j: bool = False,
    rcut_expr: str = "rcut_sq",
    void_silencers: str = "(void)tj;",
) -> str:
    """Emit active-edge skip-ahead CSR neighbor loop eliminating Verlet-skin divergence."""
    j_decl = "    int32_t j = 0;\n" if need_j else ""
    j_load = (
        "      j = __ldg(d_col_idx + e);\n"
        if need_j
        else "      const int32_t j = __ldg(d_col_idx + e);\n"
    )
    return (
        f"  int32_t e = {init_e};\n"
        f"  while (true) {{\n"
        f"{j_decl}"
        f"    float dx = 0.0f, dy = 0.0f, dz = 0.0f;\n"
        f"    int64_t tj = 0;\n"
        f"    bool found = false;\n"
        f"    while (e < end) {{\n"
        f"{j_load}"
        f"      const float4 xj4 = __ldg(d_x4 + j);\n"
        f"      dx = xj4.x - xi4.x;\n"
        f"      dy = xj4.y - xi4.y;\n"
        f"      dz = xj4.z - xi4.z;\n"
        f"      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));\n"
        f"      e += {step_e};\n"
        f"      if (r2 > 1e-12f && r2 < {rcut_expr}) {{\n"
        f"        tj = static_cast<int64_t>(__float_as_int(xj4.w));\n"
        f"        found = true;\n"
        f"        break;\n"
        f"      }}\n"
        f"    }}\n"
        f"    if (!found) break;\n"
        f"    {{\n"
        f"      {void_silencers}\n"
        f"{body}\n"
        f"    }}\n"
        f"  }}"
    )


def emit_atom_virial_atomic_adds(
    *,
    atom_expr: str,
    val_prefix: str,
    indent: str,
) -> str:
    """Emit the 6 symmetric half-virial ``atomicAdd`` calls into ``d_atom_virial6``."""
    return "\n".join(
        f"{indent}atomicAdd(d_atom_virial6 + static_cast<size_t>({atom_expr}) * 6ULL + {k}ULL, "
        f"0.5 * static_cast<double>({val_prefix}{k}));"
        for k in range(6)
    )


def emit_edge_virial_accum(
    *,
    indent: str = "      ",
    guard_expr: str | None = None,
) -> str:
    """Emit per-edge symmetric 6-component virial accumulation and ``j``-atom virial scatter."""
    inner_ind = indent + ("    " if guard_expr else "  ")
    atom_adds = emit_atom_virial_atomic_adds(
        atom_expr="j", val_prefix="w", indent=inner_ind + "  "
    )
    body = (
        f"{inner_ind}const float w0 = -dx * gx;\n"
        f"{inner_ind}const float w1 = -dy * gy;\n"
        f"{inner_ind}const float w2 = -dz * gz;\n"
        f"{inner_ind}const float w3 = -0.5f * fmaf(dx, gy, dy * gx);\n"
        f"{inner_ind}const float w4 = -0.5f * fmaf(dx, gz, dz * gx);\n"
        f"{inner_ind}const float w5 = -0.5f * fmaf(dy, gz, dz * gy);\n"
        f"{inner_ind}v0 += w0; v1 += w1; v2 += w2;\n"
        f"{inner_ind}v3 += w3; v4 += w4; v5 += w5;\n"
        f"{inner_ind}if constexpr (kAtomVirial) {{\n"
        f"{atom_adds}\n"
        f"{inner_ind}}}"
    )
    if guard_expr:
        body = f"{indent}  if ({guard_expr}) {{\n{body}\n{indent}  }}"
    return f"{indent}if constexpr (kVirial || kAtomVirial) {{\n{body}\n{indent}}}"


def emit_edge_force_and_virial_accum(*, indent: str = "      ") -> str:
    """Emit per-edge receiver force accumulation, neighbor ``j`` force atomicAdd, and virial block."""
    vir = emit_edge_virial_accum(indent=indent)
    return (
        f"{indent}fx_i += gx;\n"
        f"{indent}fy_i += gy;\n"
        f"{indent}fz_i += gz;\n"
        f"{indent}atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);\n"
        f"{indent}atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);\n"
        f"{indent}atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);\n"
        f"{vir}"
    )


def _emit_shfl_down_loop(
    var_names: typing.Sequence[str],
    *,
    mask_expr: str,
    start_off: str,
    width_arg: str | None,
    indent: str,
) -> str:
    """Emit an unrolled butterfly ``__shfl_down_sync`` reduction loop over scalar registers."""
    w_tail = f", {width_arg}" if width_arg is not None else ""
    body = "\n".join(
        f"{indent}  {v} += __shfl_down_sync({mask_expr}, {v}, off{w_tail});"
        for v in var_names
    )
    return (
        f"{indent}#pragma unroll\n"
        f"{indent}for (int off = {start_off}; off >= 1; off >>= 1) {{\n"
        f"{body}\n"
        f"{indent}}}"
    )


def emit_bwd_block_virial_reduce(
    *,
    block_threads: int,
    tid_expr: str = "threadIdx.x",
) -> str:
    """Emit block-wide warp-shuffle + SMEM reduction of ``cv0..cv5`` into ``d_virial6``."""
    warp_red = _emit_shfl_down_loop(
        tuple(f"cv{k}" for k in range(6)),
        mask_expr="0xffffffffu",
        start_off="16",
        width_arg=None,
        indent="    ",
    )
    return (
        f"  if constexpr (kVirial) {{\n"
        f"{warp_red}\n"
        f"    constexpr int kNumWarps = ({block_threads} + 31) / 32;\n"
        f"    __shared__ double s_vir[kNumWarps][6];\n"
        f"    const int wid = {tid_expr} >> 5;\n"
        f"    if (lane == 0) {{\n"
        f"      s_vir[wid][0] = cv0; s_vir[wid][1] = cv1; s_vir[wid][2] = cv2;\n"
        f"      s_vir[wid][3] = cv3; s_vir[wid][4] = cv4; s_vir[wid][5] = cv5;\n"
        f"    }}\n"
        f"    __syncthreads();\n"
        f"    if ({tid_expr} < 6) {{\n"
        f"      double tot = 0.0;\n"
        f"      #pragma unroll\n"
        f"      for (int w = 0; w < kNumWarps; ++w) tot += s_vir[w][{tid_expr}];\n"
        f"      if (tot != 0.0) atomicAdd(d_virial6 + {tid_expr}, tot);\n"
        f"    }}\n"
        f"  }}"
    )


def emit_bwd_subwarp_force_virial_epilogue(
    *,
    sub_w_expr: str,
    block_threads: int,
    tid_expr: str = "threadIdx.x",
) -> str:
    """Emit subwarp force/virial shuffle reduction, ``i``-atom scatter, and block virial reduction."""
    f_red = _emit_shfl_down_loop(
        ("fx_i", "fy_i", "fz_i"),
        mask_expr="sub_mask",
        start_off=f"{sub_w_expr} / 2",
        width_arg=sub_w_expr,
        indent="  ",
    )
    v_red = _emit_shfl_down_loop(
        tuple(f"v{k}" for k in range(6)),
        mask_expr="sub_mask",
        start_off=f"{sub_w_expr} / 2",
        width_arg=sub_w_expr,
        indent="    ",
    )
    atom_i_adds = emit_atom_virial_atomic_adds(
        atom_expr="i", val_prefix="v", indent="      "
    )
    blk_vir = emit_bwd_block_virial_reduce(
        block_threads=block_threads, tid_expr=tid_expr
    )
    return (
        f"{f_red}\n"
        f"  if constexpr (kVirial || kAtomVirial) {{\n"
        f"{v_red}\n"
        f"  }}\n"
        f"  if (l_sub == 0) {{\n"
        f"    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_i);\n"
        f"    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_i);\n"
        f"    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_i);\n"
        f"    if constexpr (kVirial) {{\n"
        f"      cv0 = static_cast<double>(v0); cv1 = static_cast<double>(v1); cv2 = static_cast<double>(v2);\n"
        f"      cv3 = static_cast<double>(v3); cv4 = static_cast<double>(v4); cv5 = static_cast<double>(v5);\n"
        f"    }}\n"
        f"    if constexpr (kAtomVirial) {{\n"
        f"{atom_i_adds}\n"
        f"    }}\n"
        f"  }}\n"
        f"  }}\n"
        f"{blk_vir}"
    )


def emit_scatter_io_decls(
    fwd_scatters: typing.Sequence[typing.Any],
    fwd_out_dyn_slots: typing.Sequence[int],
) -> tuple[str, str, str, str]:
    """Build ``(fwd_out_params, fwd_buf_decls, fwd_memsets, fwd_out_args)`` for multi-scatter kernels."""
    fwd_out_params = ",\n    ".join(
        f"{'double' if sc.dtype == 'float64' else 'float'}* __restrict__ d_Out_{sc_i}"
        for sc_i, sc in enumerate(fwd_scatters)
    )
    fwd_buf_decls = "\n".join(
        f"    {'double' if sc.dtype == 'float64' else 'float'}* out_buf_{sc_i} = "
        f"reinterpret_cast<{'double' if sc.dtype == 'float64' else 'float'}*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slots[sc_i]}]);"
        for sc_i, sc in enumerate(fwd_scatters)
    )
    fwd_memsets = "\n".join(
        f"        cudaMemsetAsync(out_buf_{sc_i}, 0, static_cast<size_t>(n_nodes) * {sc.width}ULL * sizeof({'double' if sc.dtype == 'float64' else 'float'}), stream);"
        for sc_i, sc in enumerate(fwd_scatters)
    )
    fwd_out_args = ", ".join(f"out_buf_{sc_i}" for sc_i in range(len(fwd_scatters)))
    return fwd_out_params, fwd_buf_decls, fwd_memsets, fwd_out_args


def emit_bwd_gather_io_decls(
    dyn_bwd_gathers: typing.Sequence[tuple[int, typing.Any]],
    bwd_in_dyn_slots: typing.Sequence[int | None],
) -> tuple[str, str, str]:
    """Build ``(bwd_in_params, bwd_in_decls, bwd_in_args)`` for dynamic backward gather inputs."""
    bwd_in_params = "".join(
        f",\n    const {'double' if g.dtype == 'float64' else 'float'}* __restrict__ d_dOut_{g_i}"
        for g_i, g in dyn_bwd_gathers
    )
    bwd_in_decls = "\n".join(
        f"    const {'double' if g.dtype == 'float64' else 'float'}* in_dout_{g_i} = "
        f"reinterpret_cast<const {'double' if g.dtype == 'float64' else 'float'}*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slots[g_i]}]);"
        for g_i, g in dyn_bwd_gathers
    )
    bwd_in_args = "".join(f", in_dout_{g_i}" for g_i, _ in dyn_bwd_gathers)
    return bwd_in_params, bwd_in_decls, bwd_in_args


def emit_bwd_virial_dispatch(
    kernel_qual: str,
    split_k: int,
    block_threads: int,
    args: str,
) -> str:
    """Emit 4-way ``(compute_atom_virial, compute_virial)`` backward CSR kernel launch dispatch."""
    return (
        f"        if (cav) {{\n"
        f"          if (cv) {kernel_qual}<{split_k}, true, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
        f"          else {kernel_qual}<{split_k}, false, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
        f"        }} else if (cv) {{\n"
        f"          {kernel_qual}<{split_k}, true, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
        f"        }} else {{\n"
        f"          {kernel_qual}<{split_k}, false, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
        f"        }}"
    )


def emit_fwd_host_launch(
    *,
    buf_decls: str,
    memsets: str,
    check_col_idx: bool,
    thresholds_splits: typing.Sequence[tuple[int | None, int]],
    call_fn: typing.Callable[[int], str],
) -> str:
    """Emit multi-threshold ``kSplit`` CSR forward host launch block."""
    col_check = (
        "      if (ctx->csr.n_edges > 0 && ctx->csr.d_col_idx == nullptr) return -4;\n"
        if check_col_idx
        else ""
    )
    branches = [f"      if (ctx->csr.n_edges == 0) {{\n{memsets}"]
    for thresh, split_k in thresholds_splits:
        call_code = call_fn(split_k)
        if thresh is not None:
            branches.append(
                f"      }} else if (n_nodes <= {thresh}) {{\n{memsets}\n{call_code}"
            )
        else:
            branches.append(f"      }} else {{\n{call_code}")
    branches_str = "\n".join(branches) + "\n      }"
    return (
        f"  {{\n"
        f"    const int32_t n_nodes = ctx->csr.n_nodes;\n"
        f"{buf_decls}\n"
        f"    if (n_nodes > 0) {{\n"
        f"      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr) return -4;\n"
        f"{col_check}"
        f"{branches_str}\n"
        f"    }}\n"
        f"  }}"
    )


def emit_bwd_host_launch(
    *,
    kernel_qual: str,
    in_decls: str,
    check_col_idx: bool,
    guard_virial_ptrs: bool,
    thresholds_splits: typing.Sequence[tuple[int | None, int]],
    sw_per_blk: int,
    block_threads: int,
    args: str,
) -> str:
    """Emit multi-threshold ``kSplit`` + virial-mode CSR backward host launch block."""
    col_part = " || ctx->csr.d_col_idx == nullptr" if check_col_idx else ""
    cv_expr = (
        "(ctx->csr.compute_virial != 0) && (ctx->csr.d_virial6 != nullptr)"
        if guard_virial_ptrs
        else "(ctx->csr.compute_virial != 0)"
    )
    cav_expr = (
        "(ctx->csr.compute_atom_virial != 0) && (ctx->csr.d_atom_virial6 != nullptr)"
        if guard_virial_ptrs
        else "(ctx->csr.compute_atom_virial != 0)"
    )
    branches: list[str] = []
    for idx, (thresh, split_k) in enumerate(thresholds_splits):
        n_sw_expr = f"n_nodes * {split_k}" if split_k > 1 else "n_nodes"
        blk_line = f"        const int blocks = ({n_sw_expr} + {sw_per_blk - 1}) / {sw_per_blk};"
        disp = emit_bwd_virial_dispatch(kernel_qual, split_k, block_threads, args)
        if idx == 0 and thresh is not None:
            branches.append(f"      if (n_nodes <= {thresh}) {{\n{blk_line}\n{disp}")
        elif thresh is not None:
            branches.append(
                f"      }} else if (n_nodes <= {thresh}) {{\n{blk_line}\n{disp}"
            )
        else:
            branches.append(f"      }} else {{\n{blk_line}\n{disp}")
    branches_str = "\n".join(branches) + "\n      }"
    return (
        f"  {{\n"
        f"    const int32_t n_nodes = ctx->csr.n_nodes;\n"
        f"{in_decls}\n"
        f"    if (n_nodes > 0 && ctx->csr.n_edges > 0) {{\n"
        f"      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr{col_part} || ctx->csr.d_f_f32 == nullptr) return -4;\n"
        f"      const bool cv = {cv_expr};\n"
        f"      const bool cav = {cav_expr};\n"
        f"{branches_str}\n"
        f"    }}\n"
        f"  }}"
    )
