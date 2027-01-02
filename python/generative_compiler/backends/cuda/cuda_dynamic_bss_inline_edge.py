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

import struct
import typing
from dataclasses import dataclass
from fractions import Fraction
from math import prod

from ...ir.dynamic_symbolic import SymDim

if typing.TYPE_CHECKING:
    import numpy as np  # noqa: TID251

    from .cuda_dynamic_bilinear_scatter import BilinearSplineScatterMatch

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


def _uniform_val_to_float(val: typing.Any) -> float:
    if isinstance(val, tuple):
        if len(val) == 2 and isinstance(val[0], int) and isinstance(val[1], int):
            return float(Fraction(val[0], val[1]))
        if len(val) >= 1:
            return _uniform_val_to_float(val[0])
    return float(val)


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
        ctype = (
            "int64_t"
            if dt == "int64"
            else (
                "double" if dt == "float64" else ("bool" if dt == "bool" else "float")
            )
        )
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
                # Unravel flat index into in_sh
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


def _is_n_step(sh: tuple[SymDim, ...], row_sym: str = "N") -> bool:
    return any(d.sym == row_sym for d in sh)


def _is_static_step(sh: tuple[SymDim, ...]) -> bool:
    return all(d.sym is None for d in sh)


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
    edge_vec_step: int | None = None
    dst_type_e_step: int | None = None
    src_type_e_step: int | None = None
    allowed_e_inputs: set[int] = {bss.dst_idx_step}
    for inp_i in plan.inputs:
        if not _is_e_step(sym_shapes[inp_i], edge_sym):
            continue
        name = plan.steps[inp_i].node.attrs.get("name")
        if name == "edge_vec":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1), SymDim(None, 3))
                or plan.steps[inp_i].node.spec.dtype != "float32"
            ):
                return None
            edge_vec_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_type_e":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            dst_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "src_type_e":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            src_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_idx":
            if inp_i != bss.dst_idx_step:
                return None
        else:
            return None

    if edge_vec_step is None:
        return None

    # Locate the unique E-axis output: edge_grad of shape (E, 3) float32.
    edge_grad_step: int | None = None
    for out_name, step_idx in plan.outputs:
        if _is_e_step(sym_shapes[step_idx], edge_sym):
            if (
                out_name != "edge_grad"
                or sym_shapes[step_idx] != (SymDim(edge_sym, 1), SymDim(None, 3))
                or plan.steps[step_idx].node.spec.dtype != "float32"
            ):
                return None
            edge_grad_step = step_idx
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
        if op == "reduce" and 0 in st.node.attrs.get("axes", ()):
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

        if op in ("reshape", "stop_gradient"):
            ch = st.inputs[0]
            for k in needed:
                _mark(ch, k, elem_uses.get((s, k), 1))
        elif op == "broadcast":
            ch = st.inputs[0]
            ch_sh = _scalar_step_shape_1(sym_shapes, ch)
            b_axes = tuple(int(ax) for ax in a["axes"])
            for k in needed:
                oc = _unravel(k, out_sh)
                cc = [oc[ax] for ax in b_axes]
                _mark(ch, _ravel(cc, ch_sh), elem_uses.get((s, k), 1))
        elif op == "transpose":
            ch = st.inputs[0]
            ch_sh = _scalar_step_shape_1(sym_shapes, ch)
            perm = tuple(int(ax) for ax in a["axes"])
            inv = [0] * len(perm)
            for out_ax, src_ax in enumerate(perm):
                inv[src_ax] = out_ax
            for k in needed:
                oc = _unravel(k, out_sh)
                cc = [oc[inv[src_ax]] for src_ax in range(len(ch_sh))]
                _mark(ch, _ravel(cc, ch_sh), elem_uses.get((s, k), 1))
        elif op == "slice":
            ch = st.inputs[0]
            ch_sh = _scalar_step_shape_1(sym_shapes, ch)
            ranges = a["ranges"]
            for k in needed:
                oc = _unravel(k, out_sh)
                cc = [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))]
                _mark(ch, _ravel(cc, ch_sh), elem_uses.get((s, k), 1))
        elif op == "concat":
            ax_c = int(a["axis"])
            ch_list = st.inputs
            ch_shapes = [_scalar_step_shape_1(sym_shapes, c) for c in ch_list]
            for k in needed:
                oc = _unravel(k, out_sh)
                pos = oc[ax_c]
                cursor = 0
                for ch, csh in zip(ch_list, ch_shapes, strict=True):
                    ext = csh[ax_c]
                    if pos < cursor + ext:
                        cc = list(oc)
                        cc[ax_c] = pos - cursor
                        _mark(ch, _ravel(cc, csh), elem_uses.get((s, k), 1))
                        break
                    cursor += ext
        elif op in ("gather", "indexed_gather"):
            ch = st.inputs[0]
            ch_sh = _scalar_step_shape_1(sym_shapes, ch)
            ax_g = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            for k in needed:
                oc = _unravel(k, out_sh)
                cc = list(oc)
                cc[ax_g] = positions[oc[ax_g]] if positions else 0
                _mark(ch, _ravel(cc, ch_sh), elem_uses.get((s, k), 1))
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
            a = st.node.attrs
            out_sh = _scalar_step_shape_1(sym_shapes, step_id)
            if op in ("reshape", "stop_gradient"):
                res_d = _get_mat_deps(st.inputs[0], elem_k)
            elif op == "broadcast":
                ch = st.inputs[0]
                ch_sh = _scalar_step_shape_1(sym_shapes, ch)
                b_axes = tuple(int(ax) for ax in a["axes"])
                oc = _unravel(elem_k, out_sh)
                res_d = _get_mat_deps(ch, _ravel([oc[ax] for ax in b_axes], ch_sh))
            elif op == "transpose":
                ch = st.inputs[0]
                ch_sh = _scalar_step_shape_1(sym_shapes, ch)
                perm = tuple(int(ax) for ax in a["axes"])
                inv = [0] * len(perm)
                for out_ax, src_ax in enumerate(perm):
                    inv[src_ax] = out_ax
                oc = _unravel(elem_k, out_sh)
                res_d = _get_mat_deps(
                    ch, _ravel([oc[inv[sa]] for sa in range(len(ch_sh))], ch_sh)
                )
            elif op == "slice":
                ch = st.inputs[0]
                ch_sh = _scalar_step_shape_1(sym_shapes, ch)
                ranges = a["ranges"]
                oc = _unravel(elem_k, out_sh)
                res_d = _get_mat_deps(
                    ch,
                    _ravel(
                        [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))],
                        ch_sh,
                    ),
                )
            elif op == "concat":
                ax_c = int(a["axis"])
                oc = _unravel(elem_k, out_sh)
                pos = oc[ax_c]
                cursor = 0
                res_d = frozenset()
                for ch in st.inputs:
                    csh = _scalar_step_shape_1(sym_shapes, ch)
                    ext = csh[ax_c]
                    if pos < cursor + ext:
                        cc = list(oc)
                        cc[ax_c] = pos - cursor
                        res_d = _get_mat_deps(ch, _ravel(cc, csh))
                        break
                    cursor += ext
            elif op in ("gather", "indexed_gather"):
                ch = st.inputs[0]
                ch_sh = _scalar_step_shape_1(sym_shapes, ch)
                ax_g = int(a["axis"])
                positions = tuple(int(p) for p in a["positions"])
                oc = _unravel(elem_k, out_sh)
                cc = list(oc)
                cc[ax_g] = positions[oc[ax_g]] if positions else 0
                res_d = _get_mat_deps(ch, _ravel(cc, ch_sh))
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
        zero_lit = "0.0" if dt == "float64" else "0.0f"
        if op in ("reshape", "stop_gradient"):
            return _resolve_elem_expr(st.inputs[0], elem_k)
        if op == "broadcast":
            ch = st.inputs[0]
            ch_sh = _full_shape_1(ch)
            b_axes = tuple(int(ax) for ax in a["axes"])
            oc = _unravel(elem_k, out_sh)
            return _resolve_elem_expr(ch, _ravel([oc[ax] for ax in b_axes], ch_sh))
        if op == "transpose":
            ch = st.inputs[0]
            ch_sh = _full_shape_1(ch)
            perm = tuple(int(ax) for ax in a["axes"])
            inv = [0] * len(perm)
            for out_ax, src_ax in enumerate(perm):
                inv[src_ax] = out_ax
            oc = _unravel(elem_k, out_sh)
            return _resolve_elem_expr(
                ch, _ravel([oc[inv[sa]] for sa in range(len(ch_sh))], ch_sh)
            )
        if op == "slice":
            ch = st.inputs[0]
            ch_sh = _full_shape_1(ch)
            ranges = a["ranges"]
            oc = _unravel(elem_k, out_sh)
            return _resolve_elem_expr(
                ch,
                _ravel(
                    [oc[ax] + int(ranges[ax][0]) for ax in range(len(ch_sh))], ch_sh
                ),
            )
        if op == "concat":
            ax_c = int(a["axis"])
            oc = _unravel(elem_k, out_sh)
            pos = oc[ax_c]
            cursor = 0
            for ch in st.inputs:
                csh = _full_shape_1(ch)
                ext = csh[ax_c]
                if pos < cursor + ext:
                    cc = list(oc)
                    cc[ax_c] = pos - cursor
                    return _resolve_elem_expr(ch, _ravel(cc, csh))
                cursor += ext
            return zero_lit
        if op in ("gather", "indexed_gather"):
            ch = st.inputs[0]
            ch_sh = _full_shape_1(ch)
            ax_g = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            oc = _unravel(elem_k, out_sh)
            cc = list(oc)
            cc[ax_g] = positions[oc[ax_g]] if positions else 0
            return _resolve_elem_expr(ch, _ravel(cc, ch_sh))
        if op == "multiply":
            a_k = _resolve_elem_expr(st.inputs[0], elem_k)
            b_k = _resolve_elem_expr(st.inputs[1], elem_k)
            if a_k in ("0.0f", "0.0") or b_k in ("0.0f", "0.0"):
                return zero_lit
            if a_k in ("1.0f", "1.0"):
                return b_k
            if b_k in ("1.0f", "1.0"):
                return a_k
            return f"(({a_k}) * ({b_k}))"
        if op == "add":
            coeffs = a["coefficients"]
            lit_fn = _f64_lit if dt == "float64" else _f32_lit
            terms_k: list[str] = []
            for ch, cf in zip(st.inputs, coeffs, strict=True):
                ck_e = _resolve_elem_expr(ch, elem_k)
                if cf == (0, 1) or ck_e in ("0.0f", "0.0"):
                    continue
                if cf == (1, 1):
                    terms_k.append(f"({ck_e})")
                elif cf == (-1, 1):
                    terms_k.append(f"(-({ck_e}))")
                else:
                    terms_k.append(f"({lit_fn(float(Fraction(*cf)))} * ({ck_e}))")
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
            ctype = (
                "int64_t"
                if dt == "int64"
                else (
                    "double"
                    if dt == "float64"
                    else ("bool" if dt == "bool" else "float")
                )
            )
            off = _resolve_static_offset(plan, static_offsets, tab_s)
            if off is not None:
                row_expr = f"({_resolve_elem_expr(idx_steps[0], 0)})"
                for ax_i in range(1, len(idx_steps)):
                    dim_k = int(tab_sh[ax_i])
                    row_expr = f"({row_expr} * {dim_k}LL + ({_resolve_elem_expr(idx_steps[ax_i], 0)}))"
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
            labels = tuple(tuple(int(x) for x in lbl) for lbl in a["labels"])
            out_lbl = tuple(int(x) for x in a["output"])
            coef = a.get("coefficient", (1, 1))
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
            k_dim = int(prod(_full_shape_1(e_in_s)))
            m_dim = int(prod(out_sh))
            w_is_km = w_lbl[0] == e_lbl[1] and w_lbl[1] == out_lbl[1]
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
            coef_f = float(Fraction(*coef))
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
        ctype = (
            "int64_t"
            if dt == "int64"
            else (
                "double" if dt == "float64" else ("bool" if dt == "bool" else "float")
            )
        )
        zero_lit = "0.0" if dt == "float64" else "0.0f"

        if op in ("reshape", "stop_gradient"):
            exprs[s] = list(_get_exprs(st.inputs[0]))
            continue

        if op == "broadcast":
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            b_axes = tuple(int(ax) for ax in a["axes"])
            res: list[str] = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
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
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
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

        if op in ("gather", "indexed_gather"):
            ch = st.inputs[0]
            ch_e = _get_exprs(ch)
            ch_sh = _full_shape_1(ch)
            ax_g = int(a["axis"])
            positions = tuple(int(p) for p in a["positions"])
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                oc = _unravel(k, out_sh)
                cc = list(oc)
                cc[ax_g] = positions[oc[ax_g]] if positions else 0
                res.append(ch_e[_ravel(cc, ch_sh)])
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
            res = []
            for k, terms in enumerate(buckets):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                elif not terms:
                    res.append("0.0f")
                elif len(terms) == 1:
                    res.append(terms[0])
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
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
                row_expr = f"({_get_exprs(idx_steps[0])[0]})"
                for ax_i in range(1, len(idx_steps)):
                    dim_k = int(tab_sh[ax_i])
                    row_expr = (
                        f"({row_expr} * {dim_k}LL + ({_get_exprs(idx_steps[ax_i])[0]}))"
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
            #   (E, K) @ (K, M) -> (E, M)  [labels ((0,1),(1,2))->(0,2)]
            #   (E, K) @ (M, K) -> (E, M)  [labels ((0,1),(2,1))->(0,2)]
            #   (and symmetric operand orders).
            labels = tuple(tuple(int(x) for x in lbl) for lbl in a["labels"])
            out_lbl = tuple(int(x) for x in a["output"])
            coef = a.get("coefficient", (1, 1))
            in0_s, in1_s = st.inputs
            if (not _is_static_step(sym_shapes[in0_s])) and _is_static_step(
                sym_shapes[in1_s]
            ):
                e_in_s, w_in_s = in0_s, in1_s
                e_lbl, w_lbl = labels[0], labels[1]
            elif (not _is_static_step(sym_shapes[in1_s])) and _is_static_step(
                sym_shapes[in0_s]
            ):
                e_in_s, w_in_s = in1_s, in0_s
                e_lbl, w_lbl = labels[1], labels[0]
            else:
                raise ValueError(
                    f"unsupported einsum operands in scalar edge subgraph: step {s}"
                )
            w_off = _resolve_static_offset(plan, static_offsets, w_in_s)
            if w_off is None:
                raise KeyError(f"missing static offset for einsum weight step {w_in_s}")
            e_exprs = _get_exprs(e_in_s)
            k_dim = len(e_exprs)
            m_dim = out_w
            # Determine whether weight is (K, M) or (M, K)
            w_is_km = w_lbl[0] == e_lbl[1] and w_lbl[1] == out_lbl[1]
            assert w_is_km or (w_lbl[0] == out_lbl[1] and w_lbl[1] == e_lbl[1]), (
                f"unsupported einsum labels {labels} -> {out_lbl}"
            )
            w_ptr = f"{var_prefix}_{s}_w"
            coef_f = float(Fraction(*coef))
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
            res = []
            for k, terms in enumerate(buckets):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                elif not terms:
                    res.append("0.0f")
                elif len(terms) == 1:
                    res.append(terms[0])
                elif len(terms) > 8:
                    # Emit sequential accumulation statements for wide reductions
                    # so nvcc evaluates inlined producer terms one at a time and
                    # reuses a single temporary register across the reduction.
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"float {vn} = 0.0f;")
                    for t_e in terms:
                        stmts.append(f"{vn} += ({t_e});")
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = {' + '.join(terms)};")
                    res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "add":
            coeffs = a["coefficients"]
            ch_exprs = [
                (_get_exprs(c) if cf != (0, 1) else [])
                for c, cf in zip(st.inputs, coeffs, strict=True)
            ]
            lit_fn = _f64_lit if dt == "float64" else _f32_lit
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                terms_k: list[str] = []
                for ce, cf in zip(ch_exprs, coeffs, strict=True):
                    if cf == (0, 1) or ce[k] in ("0.0f", "0.0"):
                        continue
                    if cf == (1, 1):
                        terms_k.append(f"({ce[k]})")
                    elif cf == (-1, 1):
                        terms_k.append(f"(-({ce[k]}))")
                    else:
                        terms_k.append(f"({lit_fn(float(Fraction(*cf)))} * ({ce[k]}))")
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
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                a_k, b_k = e0[k], e1[k]
                if a_k in ("0.0f", "0.0") or b_k in ("0.0f", "0.0"):
                    res.append(zero_lit)
                elif a_k in ("1.0f", "1.0"):
                    res.append(b_k)
                elif b_k in ("1.0f", "1.0"):
                    res.append(a_k)
                elif _is_elem_inline(s, k):
                    res.append(f"(({a_k}) * ({b_k}))")
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const {ctype} {vn} = ({a_k}) * ({b_k});")
                    res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "divide":
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            in1_s = st.inputs[1]
            in1_st = plan.steps[in1_s]
            sqrt_arg_e = None
            if (
                in1_st.node.op == "sqrt"
                and len(in1_st.inputs) == 1
                and (
                    in1_st.inputs[0] in exprs
                    or in1_st.inputs[0] in uniform_constants
                    or in1_st.inputs[0] in static_offsets
                )
            ):
                sqrt_arg_e = _get_exprs(in1_st.inputs[0])
            # Algebraic simplification 1: division by nonzero uniform constant ->
            # multiply by reciprocal in float32 (unguarded divide in float64).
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
            # Algebraic simplification 2: shared scalar denominator across >=2 lanes
            # (e.g. dx/r, dy/r, dz/r) -> single reciprocal + vector multiply.
            shared_inv_var: str | None = None
            if (
                denom_const_f is None
                and dt == "float32"
                and out_w >= 2
                and len(set(e1)) == 1
            ):
                shared_inv_var = f"{var_prefix}_{s}_inv"
                if sqrt_arg_e is not None and len(set(sqrt_arg_e)) == 1:
                    stmts.append(
                        f"const float {shared_inv_var} = (({sqrt_arg_e[0]}) > 0.0f) ? rsqrtf({sqrt_arg_e[0]}) : 0.0f;"
                    )
                else:
                    stmts.append(
                        f"const float {shared_inv_var} = gqc_safe_div(1.0f, {e1[0]});"
                    )
            res = []
            for k in range(out_w):
                if (needed is not None and k not in needed) or e0[k] in ("0.0f", "0.0"):
                    res.append(zero_lit)
                elif denom_const_f is not None:
                    vn = f"{var_prefix}_{s}_{k}"
                    if dt == "float32":
                        stmts.append(
                            f"const float {vn} = ({e0[k]}) * ({_f32_lit(1.0 / denom_const_f)});"
                        )
                    else:
                        stmts.append(f"const {ctype} {vn} = ({e0[k]}) / ({e1[k]});")
                    res.append(vn)
                elif shared_inv_var is not None:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = ({e0[k]}) * {shared_inv_var};")
                    res.append(vn)
                elif e0[k] == "1.0f" and sqrt_arg_e is not None:
                    # Fuse 1 / sqrt(x) -> (x > 0) ? rsqrtf(x) : 0 (matches gqc_safe_div at 0).
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(
                        f"const float {vn} = (({sqrt_arg_e[k]}) > 0.0f) ? rsqrtf({sqrt_arg_e[k]}) : 0.0f;"
                    )
                    res.append(vn)
                else:
                    vn = f"{var_prefix}_{s}_{k}"
                    stmts.append(f"const float {vn} = gqc_safe_div({e0[k]}, {e1[k]});")
                    res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "sqrt":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = sqrtf({e0[k]});")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "power":
            e0 = _get_exprs(st.inputs[0])
            exp_val = float(Fraction(*a["exponent"]))
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                elif exp_val == 0.0:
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
            emitted_real.add(s)
            _flush_ready_sinks(s)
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
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn_map[op]}({e0[k]});")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "clip":
            e0 = _get_exprs(st.inputs[0])
            lo = _f32_lit(float(Fraction(*a["lower"])))
            hi = _f32_lit(float(Fraction(*a["upper"])))
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = fminf(fmaxf({e0[k]}, {lo}), {hi});")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op in ("maximum", "minimum"):
            fn = "fmaxf" if op == "maximum" else "fminf"
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const float {vn} = {fn}({e0[k]}, {e1[k]});")
                res.append(vn)
            exprs[s] = res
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
                if needed is not None and k not in needed:
                    res.append("false")
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (({e0[k]}) {sym_op} ({e1[k]}));")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op in ("logical_and", "logical_or"):
            e0, e1 = _get_exprs(st.inputs[0]), _get_exprs(st.inputs[1])
            lop = "&&" if op == "logical_and" else "||"
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append("false")
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (({e0[k]}) {lop} ({e1[k]}));")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "logical_not":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append("false")
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const bool {vn} = (!({e0[k]}));")
                res.append(vn)
            exprs[s] = res
            emitted_real.add(s)
            _flush_ready_sinks(s)
            continue

        if op == "cast":
            e0 = _get_exprs(st.inputs[0])
            res = []
            for k in range(out_w):
                if needed is not None and k not in needed:
                    res.append(zero_lit)
                    continue
                vn = f"{var_prefix}_{s}_{k}"
                stmts.append(f"const {ctype} {vn} = static_cast<{ctype}>({e0[k]});")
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
    def _emit_l_spline_fwd(l_i: int) -> str:
        ac = im.active_c_by_l[l_i]
        return f"""          if (c < {ac}) {{
            const float4 sc = __ldg(sp_base + {l_i * n_c} + c);
            R_l[{l_i}] = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);
          }} else {{
            R_l[{l_i}] = 0.0f;
          }}"""

    def _emit_l_spline_bwd(l_i: int) -> str:
        ac = im.active_c_by_l[l_i]
        return f"""          if (c < {ac}) {{
            const float4 sc = __ldg(sp_base + {l_i * n_c} + c);
            R_l[{l_i}] = fmaf(sp_dt, fmaf(sp_dt, fmaf(sp_dt, sc.w, sc.z), sc.y), sc.x);
            dR_l[{l_i}] = sp_in ? (fmaf(sp_dt, fmaf(3.0f * sc.w, sp_dt, 2.0f * sc.z), sc.y) * static_cast<float>({float(m.inv_step)!r})) : 0.0f;
          }} else {{
            R_l[{l_i}] = 0.0f;
            dR_l[{l_i}] = 0.0f;
          }}"""

    fwd_l0_spl = _emit_l_spline_fwd(0)
    fwd_lang_spl = "\n".join(_emit_l_spline_fwd(l_i) for l_i in range(1, n_l))
    bwd_l0_spl = _emit_l_spline_bwd(0)
    bwd_lang_spl = "\n".join(_emit_l_spline_bwd(l_i) for l_i in range(1, n_l))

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
    shfl_dx = (
        f"      #pragma unroll\n"
        f"      for (int off = {sub_w // 2}; off >= 1; off >>= 1) dx_v += __shfl_down_sync(sub_mask, dx_v, off, {sub_w});"
    )
    shfl_db_l0_lines = []
    for m_i in l_groups[0]:
        if m_i == 0 and im.b0_is_one:
            continue
        shfl_db_l0_lines.append(
            f"      #pragma unroll\n      for (int off = {sub_w // 2}; off >= 1; off >>= 1) db_v[{m_i}] += __shfl_down_sync(sub_mask, db_v[{m_i}], off, {sub_w});"
        )
    shfl_db_l0_str = "\n".join(shfl_db_l0_lines)

    shfl_db_ang_lines = []
    for m_i in range(n_m):
        if m.l_map[m_i] == 0:
            continue
        shfl_db_ang_lines.append(
            f"        #pragma unroll\n        for (int off = {sub_w // 2}; off >= 1; off >>= 1) db_v[{m_i}] += __shfl_down_sync(sub_mask, db_v[{m_i}], off, {sub_w});"
        )
    shfl_db_ang_str = "\n".join(shfl_db_ang_lines)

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
    if use_f32_idx:
        spl_idx_fwd = f"""        const float sp_u = xv * {_f32_lit(float(m.inv_step))};
        const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);
        int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = sp_uc - static_cast<float>(sp_i);"""
        spl_idx_bwd = f"""        const float sp_u = xv * {_f32_lit(float(m.inv_step))};
        const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);
        int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        const bool sp_in = (sp_u >= 0.0f && sp_u < {float(m.n_intervals):.1f}f);
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = sp_uc - static_cast<float>(sp_i);
        if (sp_in) flg |= 4u;"""
    else:
        spl_idx_fwd = f"""        const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};
        const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});
        int32_t sp_i = static_cast<int32_t>(floor(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = static_cast<float>(sp_uc - static_cast<double>(sp_i));"""
        spl_idx_bwd = f"""        const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};
        const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});
        int32_t sp_i = static_cast<int32_t>(floor(sp_uc));
        if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
        if (sp_i < 0) sp_i = 0;
        const bool sp_in = (sp_u >= 0.0 && sp_u < {float(m.n_intervals):.1f});
        smem_spi[sw_id][l_sub] = sp_i;
        smem_spdt[sw_id][l_sub] = static_cast<float>(sp_uc - static_cast<double>(sp_i));
        if (sp_in) flg |= 4u;"""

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
        if use_f32_idx:
            smem_spl_idx_fwd = f"""      const float sp_u = xv * {_f32_lit(float(m.inv_step))};
      const float sp_uc = fminf(fmaxf(sp_u, 0.0f), {float(m.n_intervals):.1f}f);
      int32_t sp_i = static_cast<int32_t>(floorf(sp_uc));
      if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
      if (sp_i < 0) sp_i = 0;
      const float sp_dt = sp_uc - static_cast<float>(sp_i);"""
            smem_spl_idx = (
                smem_spl_idx_fwd
                + f"\n      const float inv_step_eff = (sp_u >= 0.0f && sp_u < {float(m.n_intervals):.1f}f) ? {_f32_lit(float(m.inv_step))} : 0.0f;"
            )
        else:
            smem_spl_idx_fwd = f"""      const double sp_u = (static_cast<double>(xv) - {m.lower!r}) * {m.inv_step!r};
      const double sp_uc = fmin(fmax(sp_u, 0.0), {float(m.n_intervals):.1f});
      int32_t sp_i = static_cast<int32_t>(floor(sp_uc));
      if (sp_i >= {m.n_intervals}) sp_i = {m.n_intervals - 1};
      if (sp_i < 0) sp_i = 0;
      const float sp_dt = static_cast<float>(sp_uc - static_cast<double>(sp_i));"""
            smem_spl_idx = (
                smem_spl_idx_fwd
                + f"\n      const float inv_step_eff = (sp_u >= 0.0 && sp_u < {float(m.n_intervals):.1f}) ? {_f32_lit(float(m.inv_step))} : 0.0f;"
            )

        do_ang_expr = "(r2 < kAngCutSq)" if can_ang_skip else "true"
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
  constexpr int kBwdSubW = {bwd_sub_w};
  constexpr int kBwdSwPerBlk = {bwd_sw_per_blk};
  constexpr int kAtomStride = {bwd_atom_stride};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kBwdSubW;
  const int l_sub = threadIdx.x & (kBwdSubW - 1);
  const unsigned sub_mask = {bwd_sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kBwdSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;

  __shared__ float smem_dacc[kBwdSwPerBlk][kAtomStride];
  double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
  if (i < n_nodes) {{
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  float* sd = &smem_dacc[sw_id][0];
  const float* in_i = d_dAcc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kBwdSubW) {{
    sd[idx] = __ldg(in_i + idx);
  }}
  __syncwarp(sub_mask);

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  // 1-thread-per-edge loop: zero per-edge warp shuffles and zero inner-loop syncs.
  for (int32_t e = beg + s * kBwdSubW + l_sub; e < end; e += kSplit * kBwdSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < kRcutSq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      const bool do_ang = {do_ang_expr};
      float xv = 0.0f;
      float b_loc[kM];
      if (do_ang) {{
        {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, b_loc);
      }} else {{
        {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
        b_loc[0] = 1.0f;
      }}
{smem_spl_idx}
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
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
  for (int off = kBwdSubW / 2; off >= 1; off >>= 1) {{
    fx_i += __shfl_down_sync(sub_mask, fx_i, off, kBwdSubW);
    fy_i += __shfl_down_sync(sub_mask, fy_i, off, kBwdSubW);
    fz_i += __shfl_down_sync(sub_mask, fz_i, off, kBwdSubW);
  }}
  if constexpr (kVirial || kAtomVirial) {{
    #pragma unroll
    for (int off = kBwdSubW / 2; off >= 1; off >>= 1) {{
      v0 += __shfl_down_sync(sub_mask, v0, off, kBwdSubW);
      v1 += __shfl_down_sync(sub_mask, v1, off, kBwdSubW);
      v2 += __shfl_down_sync(sub_mask, v2, off, kBwdSubW);
      v3 += __shfl_down_sync(sub_mask, v3, off, kBwdSubW);
      v4 += __shfl_down_sync(sub_mask, v4, off, kBwdSubW);
      v5 += __shfl_down_sync(sub_mask, v5, off, kBwdSubW);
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
    constexpr int kNumWarps = ({bwd_block_threads} + 31) / 32;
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
    else:
        bwd_kernel_code = f"""
template <int kSplit, bool kVirial, bool kAtomVirial>
__global__ void __launch_bounds__({block_threads}) {prefix}bss_inline_bwd_csr(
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
  constexpr int kSubW = {sub_w};
  constexpr int kCIters = {c_iters};
  constexpr int kSwPerBlk = {sw_per_blk};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = {sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;

  __shared__ float smem_b[kSwPerBlk][kSubW][kM];
  __shared__ int32_t smem_spi[kSwPerBlk][kSubW];
  __shared__ float smem_spdt[kSwPerBlk][kSubW];
  __shared__ float smem_dx[kSwPerBlk][kSubW];
  __shared__ uint8_t smem_flg[kSwPerBlk][kSubW];
  double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
  if (i < n_nodes) {{
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  float dacc[kCIters][kM];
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
    if (e < end) {{
      j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      dx = xj4.x - xi4.x;
      dy = xj4.y - xi4.y;
      dz = xj4.z - xi4.z;
      r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 1e-12f && r2 < kRcutSq) {{
        tj = static_cast<int64_t>(__float_as_int(xj4.w));
        const bool do_ang = (r2 < kAngCutSq);
        float xv = 0.0f;
        if (do_ang) {{
          {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, &smem_b[sw_id][l_sub][0]);
          flg = 3u;
        }} else {{
          {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
          smem_b[sw_id][l_sub][0] = 1.0f;
          flg = 1u;
        }}
{spl_idx_bwd}
      }}
    }}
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
    __syncwarp(sub_mask);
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
        fwd_do_ang_expr = "(r2 < kAngCutSq)" if can_ang_skip else "true"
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
  constexpr int kFwdSubW = {fwd_sub_w};
  constexpr int kFwdSwPerBlk = {fwd_sw_per_blk};
  constexpr int kAtomStride = {bwd_atom_stride};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kFwdSubW;
  const int l_sub = threadIdx.x & (kFwdSubW - 1);
  const unsigned sub_mask = {bwd_sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kFwdSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  __shared__ float smem_acc[kFwdSwPerBlk][kAtomStride];
  float* sa = &smem_acc[sw_id][0];
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kFwdSubW) {{
    sa[idx] = 0.0f;
  }}
  __syncwarp(sub_mask);

  for (int32_t e = beg + s * kFwdSubW + l_sub; e < end; e += kSplit * kFwdSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < kRcutSq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      const bool do_ang = {fwd_do_ang_expr};
      float xv = 0.0f;
      float b_loc[kM];
      if (do_ang) {{
        {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, b_loc);
      }} else {{
        {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
        b_loc[0] = 1.0f;
      }}
{smem_spl_idx_fwd}
      const float4* sp_base = reinterpret_cast<const float4*>(static_arena + {coeffs_static_off}ULL) + static_cast<int64_t>(sp_i) * {n_l * n_c}LL;
{smem_fwd_l0_loop}
      if (do_ang) {{
{smem_fwd_lang_loops}
      }}
    }}
  }}
  __syncwarp(sub_mask);

  float* out_i = d_Acc + static_cast<int64_t>(i) * (kM * kC);
  #pragma unroll
  for (int idx = l_sub; idx < kM * kC; idx += kFwdSubW) {{
    if constexpr (kSplit == 1) {{
      out_i[idx] = sa[idx];
    }} else {{
      atomicAdd(out_i + idx, sa[idx]);
    }}
  }}
}}"""
    else:
        fwd_kernel_code = f"""template <int kSplit>
__global__ void __launch_bounds__({block_threads}) {prefix}bss_inline_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float* __restrict__ d_Acc) {{
  constexpr int kM = {n_m};
  constexpr int kC = {n_c};
  constexpr int kSubW = {sub_w};
  constexpr int kCIters = {c_iters};
  constexpr int kSwPerBlk = {sw_per_blk};
  constexpr float kRcutSq = {_f32_lit(r_cut_sq)};
  constexpr float kAngCutSq = {_f32_lit(r_ang_sq)};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = {sub_mask_expr};

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  float acc[kCIters][kM];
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
    if (e < end) {{
      const int32_t j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      const float dx = xj4.x - xi4.x;
      const float dy = xj4.y - xi4.y;
      const float dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 > 1e-12f && r2 < kRcutSq) {{
        const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
        const bool do_ang = (r2 < kAngCutSq);
        float xv = 0.0f;
        if (do_ang) {{
          {prefix}bss_inline_edge_fwd(dx, dy, dz, ti, tj, static_arena, xv, &smem_b[sw_id][l_sub][0]);
          flg = 3u;
        }} else {{
          {prefix}bss_inline_edge_x_only(dx, dy, dz, ti, tj, static_arena, xv);
          smem_b[sw_id][l_sub][0] = 1.0f;
          flg = 1u;
        }}
{spl_idx_fwd}
      }}
    }}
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
  }}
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

    fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    float* out_acc = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);
    if (n_nodes > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr) return -4;
      if (ctx->csr.n_edges == 0) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
      }} else if (n_nodes <= 384) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 8 + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<8><<<blocks, {fwd_block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }} else if (n_nodes <= 1024) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 4 + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<4><<<blocks, {fwd_block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }} else if (n_nodes <= 4096) {{
        cudaMemsetAsync(out_acc, 0, static_cast<size_t>(n_nodes) * {n_m * n_c}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 2 + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<2><<<blocks, {fwd_block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }} else {{
        const int blocks = (n_nodes + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};
        {prefix}bss_inline::{prefix}bss_inline_fwd_csr<1><<<blocks, {fwd_block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, out_acc);
      }}
    }}
  }}"""

    def _bss_bwd_dispatch(split_k: int) -> str:
        args = "n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, in_dacc, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.d_atom_virial6"
        return (
            f"        if (cav) {{\n"
            f"          if (cv) {prefix}bss_inline::{prefix}bss_inline_bwd_csr<{split_k}, true, true><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"          else {prefix}bss_inline::{prefix}bss_inline_bwd_csr<{split_k}, false, true><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"        }} else if (cv) {{\n"
            f"          {prefix}bss_inline::{prefix}bss_inline_bwd_csr<{split_k}, true, false><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"        }} else {{\n"
            f"          {prefix}bss_inline::{prefix}bss_inline_bwd_csr<{split_k}, false, false><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"        }}"
        )

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    const float* in_dacc = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);
    if (n_nodes > 0 && ctx->csr.n_edges > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr || ctx->csr.d_f_f32 == nullptr) return -4;
      const bool cv = (ctx->csr.compute_virial != 0);
      const bool cav = (ctx->csr.compute_atom_virial != 0);
      if (n_nodes <= 384) {{
        const int blocks = (n_nodes * 8 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bss_bwd_dispatch(8)}
      }} else if (n_nodes <= 1024) {{
        const int blocks = (n_nodes * 4 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bss_bwd_dispatch(4)}
      }} else if (n_nodes <= 4096) {{
        const int blocks = (n_nodes * 2 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bss_bwd_dispatch(2)}
      }} else {{
        const int blocks = (n_nodes + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bss_bwd_dispatch(1)}
      }}
    }}
  }}"""

    return code, fwd_launch, bwd_launch
