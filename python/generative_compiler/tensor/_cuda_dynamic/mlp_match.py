"""Pattern matching and activation codegen helpers for fused residual-MLP chains in TensorIR.

Supports per-layer general elementwise activations (``silu``, ``tanh``,
``sigmoid``, ``relu``, ``relu_ge``) across both forward and exact Reverse-AD
backward chains without assuming a single hardcoded activation family.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction

from ..cuda_gemm import gemm_contract
from ..dynamic_symbolic import SymDim, _sym_product

SUPPORTED_MLP_ACTIVATIONS: tuple[str, ...] = (
    "silu",
    "tanh",
    "sigmoid",
    "relu",
    "relu_ge",
)

# Integer discriminators passed as compile-time CUDA template arguments
# (``int ACT_KIND``) so generic templated kernels emit zero-overhead ``if constexpr``
# activation branches.
ACTIVATION_KIND_IDS: dict[str, int] = {
    "silu": 0,
    "tanh": 1,
    "sigmoid": 2,
    "relu": 3,
    "relu_ge": 4,
}


def emit_mlp_act_cuda_expr(
    activation: str,
    z_var: str,
    y_var: str,
    d_var: str,
    *,
    indent: str = "        ",
    fast_rcp: bool = False,
) -> str:
    """Emit inline CUDA FP32 statements computing ``(y_var, d_var) = (act(z), dact/dz(z))``.

    Parameters
    ----------
    activation:
        One of ``"silu"``, ``"tanh"``, ``"sigmoid"``, ``"relu"``, or ``"relu_ge"``.
    z_var, y_var, d_var:
        CUDA variable names for pre-activation input, post-activation output,
        and pointwise derivative ``dy/dz``.
    indent:
        Leading whitespace prefix for every emitted line.
    fast_rcp:
        When True (used by FP8 low-precision Tensor Core path), use ``__frcp_rn``
        instead of ``__fdividef`` for sigmoid denominator inversion.
    """
    inv_expr = (
        f"__frcp_rn(1.0f + __expf(-{z_var}))"
        if fast_rcp
        else f"__fdividef(1.0f, 1.0f + __expf(-{z_var}))"
    )
    if activation == "silu":
        s_var = f"_sg_{y_var}"
        return (
            f"{indent}const float {s_var} = {inv_expr};\n"
            f"{indent}const float {y_var} = {z_var} * {s_var};\n"
            f"{indent}const float {d_var} = fmaf({y_var}, 1.0f - {s_var}, {s_var});\n"
        )
    if activation == "tanh":
        return (
            f"{indent}const float {y_var} = tanhf({z_var});\n"
            f"{indent}const float {d_var} = fmaf(-{y_var}, {y_var}, 1.0f);\n"
        )
    if activation == "sigmoid":
        return (
            f"{indent}const float {y_var} = {inv_expr};\n"
            f"{indent}const float {d_var} = {y_var} * (1.0f - {y_var});\n"
        )
    if activation == "relu":
        return (
            f"{indent}const float {y_var} = ({z_var} > 0.0f) ? {z_var} : 0.0f;\n"
            f"{indent}const float {d_var} = ({z_var} > 0.0f) ? 1.0f : 0.0f;\n"
        )
    if activation == "relu_ge":
        return (
            f"{indent}const float {y_var} = ({z_var} >= 0.0f) ? {z_var} : 0.0f;\n"
            f"{indent}const float {d_var} = ({z_var} >= 0.0f) ? 1.0f : 0.0f;\n"
        )
    raise ValueError(f"Unsupported fused MLP activation: {activation!r}")


@dataclass(frozen=True)
class FusedMlpLayer:
    """One forward+backward layer inside a matched FP32 residual MLP chain."""

    fwd_gemm_step: int
    bwd_gemm_step: int
    weight_step: int
    bias_step: int
    in_width: int
    out_width: int
    has_residual: bool
    activation: str = "silu"


@dataclass(frozen=True)
class FusedFp32MlpMatch:
    """Complete matched forward+backward FP32 residual MLP chain."""

    x_step: int
    dx_step: int
    d_in: int
    hidden_width: int
    layers: tuple[FusedMlpLayer, ...]
    w_out_step: int
    w_out_bwd_step: int
    w_out_alpha: float
    b_out_step: int | None
    e_bias_step: int | None
    atom_energy_step: int | None
    atom_energy_dtype: str | None
    total_energy_step: int | None
    first_step: int
    anchor_step: int
    absorbed_steps: frozenset[int]
    hbm_keep_steps: frozenset[int]


def _unwrap_identity_add(plan: typing.Any, idx: int) -> int:
    """Follow single-input unit-coefficient ``add`` pass-throughs."""
    cur = idx
    while True:
        st = plan.steps[cur]
        if (
            st.node.op == "add"
            and len(st.inputs) == 1
            and tuple(st.node.attrs["coefficients"]) == ((1, 1),)
        ):
            cur = st.inputs[0]
            continue
        return cur


def _unwrap_static_1d(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    idx: int,
    expected_len: int,
) -> int | None:
    """Unwrap broadcast/reshape/unit-add to a static float32 tensor of ``expected_len`` elements."""
    cur = _unwrap_identity_add(plan, idx)
    for _ in range(6):
        st = plan.steps[cur]
        if (
            not st.virtual
            and cur in static_offsets
            and st.node.spec.dtype == "float32"
            and _sym_product(sym_shapes[cur]) == SymDim(None, expected_len)
        ):
            return cur
        if st.node.op in ("broadcast", "reshape") and len(st.inputs) == 1:
            cur = _unwrap_identity_add(plan, st.inputs[0])
            continue
        break
    return None


def _get_uniform_float(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    idx: int,
) -> float | None:
    """Return the scalar float value of a uniform constant (through reshape/broadcast), or None."""
    cur = idx
    for _ in range(6):
        if cur in uniform_constants:
            v = uniform_constants[cur]
            if isinstance(v, tuple) and len(v) == 2:
                return float(Fraction(v[0], v[1]))
            return float(v)
        st = plan.steps[cur]
        if st.node.op in ("broadcast", "reshape") and len(st.inputs) == 1:
            cur = st.inputs[0]
            continue
        break
    return None


def _is_uniform_value(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    idx: int,
    target: float,
) -> bool:
    val = _get_uniform_float(plan, uniform_constants, idx)
    return val is not None and val == target


def _find_clip_candidates(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    z_step: int,
    consumers_all: dict[int, set[int]],
) -> list[tuple[int, set[int]]]:
    """Return ``(z_eff, clip_steps)`` pairs for unclipped ``z`` and large-bound ``clip(z, lo, hi)``.

    Matches overflow-guard clamps emitted by ``_stable_tracer_sigmoid`` (e.g. ``[-80, 80]``),
    where ``lo <= -40.0`` and ``hi >= 40.0`` make ``sigmoid(clip(z, lo, hi))`` bit-identical
    to FP32 ``sigmoid(z)`` while preventing ``exp(large)`` overflow during AD.
    """
    out: list[tuple[int, set[int]]] = [(z_step, set())]

    def _step_one_clamp(src: int) -> list[tuple[int, set[int]]]:
        found: list[tuple[int, set[int]]] = []
        for c_cmp in sorted(consumers_all[src]):
            st_cmp = plan.steps[c_cmp]
            if st_cmp.node.op not in ("less", "greater") or len(st_cmp.inputs) != 2:
                continue
            if st_cmp.inputs[0] != src:
                continue
            bound_step = st_cmp.inputs[1]
            bval = _get_uniform_float(plan, uniform_constants, bound_step)
            if bval is None:
                continue
            if st_cmp.node.op == "less" and bval > -40.0:
                continue
            if st_cmp.node.op == "greater" and bval < 40.0:
                continue
            for c_w in sorted(consumers_all[c_cmp]):
                st_w = plan.steps[c_w]
                if (
                    st_w.node.op == "where"
                    and len(st_w.inputs) == 3
                    and st_w.inputs[0] == c_cmp
                    and st_w.inputs[1] == bound_step
                    and st_w.inputs[2] == src
                ):
                    found.append((c_w, {c_cmp, c_w}))
        return found

    first = _step_one_clamp(z_step)
    for w1, s1 in first:
        out.append((w1, s1))
        for w2, s2 in _step_one_clamp(w1):
            out.append((w2, s1 | s2))
    return out


def _unwrap_neg(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    step_idx: int,
) -> int | None:
    """If ``step_idx`` is ``-x`` via unary ``add(-1)`` or ``multiply(x, -1)``, return ``x``."""
    st = plan.steps[step_idx]
    if (
        st.node.op == "add"
        and len(st.inputs) == 1
        and tuple(st.node.attrs["coefficients"]) == ((-1, 1),)
    ):
        return st.inputs[0]
    if st.node.op == "multiply" and len(st.inputs) == 2:
        i0, i1 = st.inputs
        if _is_uniform_value(plan, uniform_constants, i0, -1.0):
            return i1
        if _is_uniform_value(plan, uniform_constants, i1, -1.0):
            return i0
    return None


def _match_silu_forward(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
) -> tuple[int, int, int, int, int, int, set[int]] | None:
    """Match ``z = g + b; e = exp(-z); den = 1 + e; s = 1 / den; y = z * s``."""
    z_step: int | None = None
    bias_step: int | None = None
    for c in sorted(consumers_all[gemm_step]):
        st = plan.steps[c]
        if (
            st.node.op == "add"
            and len(st.inputs) == 2
            and tuple(st.node.attrs["coefficients"]) == ((1, 1), (1, 1))
        ):
            other = st.inputs[1] if st.inputs[0] == gemm_step else st.inputs[0]
            b_s = _unwrap_static_1d(plan, sym_shapes, static_offsets, other, h_width)
            if b_s is not None:
                z_step = c
                bias_step = b_s
                break
    if z_step is None or bias_step is None:
        return None

    neg_step: int | None = None
    exp_step: int | None = None
    clip_steps: set[int] = set()
    for z_eff, c_steps in _find_clip_candidates(
        plan, uniform_constants, z_step, consumers_all
    ):
        for c in sorted(consumers_all[z_eff]):
            if _unwrap_neg(plan, uniform_constants, c) == z_eff:
                for c2 in sorted(consumers_all[c]):
                    if plan.steps[c2].node.op == "exp":
                        neg_step = c
                        exp_step = c2
                        clip_steps = set(c_steps)
                        break
                if exp_step is not None:
                    break
        if exp_step is not None:
            break
    if neg_step is None or exp_step is None:
        return None

    den_step: int | None = None
    for c in sorted(consumers_all[exp_step]):
        st = plan.steps[c]
        if (
            st.node.op == "add"
            and len(st.inputs) == 2
            and tuple(st.node.attrs["coefficients"]) == ((1, 1), (1, 1))
        ):
            other = st.inputs[1] if st.inputs[0] == exp_step else st.inputs[0]
            if _is_uniform_value(plan, uniform_constants, other, 1.0):
                den_step = c
                break
    if den_step is None:
        return None

    sig_step: int | None = None
    for c in sorted(consumers_all[den_step]):
        st = plan.steps[c]
        if (
            st.node.op == "divide"
            and len(st.inputs) == 2
            and st.inputs[1] == den_step
            and _is_uniform_value(plan, uniform_constants, st.inputs[0], 1.0)
        ):
            sig_step = c
            break
    if sig_step is None:
        return None

    y_step: int | None = None
    for c in sorted(consumers_all[sig_step]):
        st = plan.steps[c]
        if st.node.op == "multiply" and set(st.inputs) == {z_step, sig_step}:
            y_step = c
            break
    if y_step is None:
        return None

    steps_set = {gemm_step, z_step, neg_step, exp_step, den_step, sig_step, y_step} | clip_steps
    for inp in plan.steps[z_step].inputs:
        if inp != gemm_step and plan.steps[inp].virtual:
            steps_set.add(inp)
    return bias_step, z_step, exp_step, den_step, sig_step, y_step, steps_set


def _match_gemm_bias(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
) -> tuple[int, int, set[int]] | None:
    """Match ``z = gemm + static_bias`` and return ``(bias_step, z_step, virtual_steps)``."""
    for c in sorted(consumers_all[gemm_step]):
        st = plan.steps[c]
        if (
            st.node.op == "add"
            and len(st.inputs) == 2
            and tuple(st.node.attrs["coefficients"]) == ((1, 1), (1, 1))
        ):
            other = st.inputs[1] if st.inputs[0] == gemm_step else st.inputs[0]
            b_s = _unwrap_static_1d(plan, sym_shapes, static_offsets, other, h_width)
            if b_s is not None:
                vsteps: set[int] = set()
                if plan.steps[other].virtual:
                    vsteps.add(other)
                return b_s, c, vsteps
    return None


def _match_tanh_forward(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
) -> tuple[int, int, int, set[int]] | None:
    """Match ``z = gemm + b; y = tanh(z)``."""
    gb = _match_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    )
    if gb is None:
        return None
    bias_step, z_step, vsteps = gb
    for c in sorted(consumers_all[z_step]):
        st = plan.steps[c]
        if st.node.op == "tanh" and st.inputs == (z_step,):
            return bias_step, z_step, c, {gemm_step, z_step, c} | vsteps
    return None


def _match_tanh_backward(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    dz_step: int,
    y_step: int,
) -> tuple[int, set[int]] | None:
    """Verify ``dz_step`` is ``dh * (1 - y * y)`` (or ``dh * (1 - y^2)``)."""
    cur = _unwrap_identity_add(plan, dz_step)
    st = plan.steps[cur]
    steps_set = {dz_step, cur}
    walk = dz_step
    while walk != cur:
        steps_set.add(walk)
        walk = plan.steps[walk].inputs[0]
    if st.node.op != "multiply" or len(st.inputs) != 2:
        return None
    for cand_dh, cand_slope in (
        (st.inputs[0], st.inputs[1]),
        (st.inputs[1], st.inputs[0]),
    ):
        sl_step = _unwrap_identity_add(plan, cand_slope)
        st_sl = plan.steps[sl_step]
        if st_sl.node.op != "add" or len(st_sl.inputs) != 2:
            continue
        coeffs = tuple(st_sl.node.attrs["coefficients"])
        pair: tuple[int, int] | None = None
        if coeffs == ((1, 1), (-1, 1)):
            pair = (st_sl.inputs[0], st_sl.inputs[1])
        elif coeffs == ((-1, 1), (1, 1)):
            pair = (st_sl.inputs[1], st_sl.inputs[0])
        if pair is None:
            continue
        one_s, sq_s = pair
        if not _is_uniform_value(plan, uniform_constants, one_s, 1.0):
            continue
        st_sq = plan.steps[sq_s]
        is_ysq = (
            st_sq.node.op == "multiply" and st_sq.inputs == (y_step, y_step)
        ) or (
            st_sq.node.op == "power"
            and st_sq.inputs == (y_step,)
            and tuple(st_sq.node.attrs.get("exponent", ())) == (2, 1)
        )
        if is_ysq:
            steps_set.update({cand_slope, sl_step, one_s, sq_s})
            return cand_dh, steps_set
    return None


def _match_sigmoid_forward(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
) -> tuple[int, int, int, int, int, set[int]] | None:
    """Match ``z = gemm + b; y = 1 / (1 + exp(-z))`` (with optional clamp or folded ``-gemm - b``)."""
    # Path 1: unfused z = gemm + b followed by -clip?(z) -> exp -> 1 + exp -> 1 / den.
    gb = _match_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    )
    bias_step: int | None = None
    z_step: int | None = None
    neg_step: int | None = None
    exp_step: int | None = None
    extra_steps: set[int] = set()

    if gb is not None:
        bias_step, z_step, vsteps = gb
        extra_steps.update(vsteps)
        for z_eff, c_steps in _find_clip_candidates(
            plan, uniform_constants, z_step, consumers_all
        ):
            for c in sorted(consumers_all[z_eff]):
                if _unwrap_neg(plan, uniform_constants, c) == z_eff:
                    for c2 in sorted(consumers_all[c]):
                        if plan.steps[c2].node.op == "exp":
                            neg_step = c
                            exp_step = c2
                            extra_steps.update(c_steps)
                            break
                    if exp_step is not None:
                        break
            if exp_step is not None:
                break

    # Path 2: ALG003 folds -(gemm + bias) directly into add(gemm, bias, ((-1, 1), (-1, 1))).
    if exp_step is None:
        for c in sorted(consumers_all[gemm_step]):
            st = plan.steps[c]
            if (
                st.node.op == "add"
                and len(st.inputs) == 2
                and tuple(st.node.attrs["coefficients"]) == ((-1, 1), (-1, 1))
            ):
                other = st.inputs[1] if st.inputs[0] == gemm_step else st.inputs[0]
                b_s = _unwrap_static_1d(plan, sym_shapes, static_offsets, other, h_width)
                if b_s is None:
                    continue
                vsteps2: set[int] = {other} if plan.steps[other].virtual else set()
                for neg_eff, c_steps in _find_clip_candidates(
                    plan, uniform_constants, c, consumers_all
                ):
                    for c2 in sorted(consumers_all[neg_eff]):
                        if plan.steps[c2].node.op == "exp":
                            bias_step = b_s
                            z_step = c
                            neg_step = c
                            exp_step = c2
                            extra_steps = vsteps2 | set(c_steps)
                            break
                    if exp_step is not None:
                        break
                if exp_step is not None:
                    break

    if bias_step is None or z_step is None or neg_step is None or exp_step is None:
        return None

    den_step: int | None = None
    for c in sorted(consumers_all[exp_step]):
        st = plan.steps[c]
        if (
            st.node.op == "add"
            and len(st.inputs) == 2
            and tuple(st.node.attrs["coefficients"]) == ((1, 1), (1, 1))
        ):
            other = st.inputs[1] if st.inputs[0] == exp_step else st.inputs[0]
            if _is_uniform_value(plan, uniform_constants, other, 1.0):
                den_step = c
                break
    if den_step is None:
        return None

    sig_step: int | None = None
    for c in sorted(consumers_all[den_step]):
        st = plan.steps[c]
        if (
            st.node.op == "divide"
            and len(st.inputs) == 2
            and st.inputs[1] == den_step
            and _is_uniform_value(plan, uniform_constants, st.inputs[0], 1.0)
        ):
            sig_step = c
            break
    if sig_step is None:
        return None

    steps_set = {gemm_step, z_step, neg_step, exp_step, den_step, sig_step} | extra_steps
    return bias_step, z_step, exp_step, den_step, sig_step, steps_set


def _match_sigmoid_backward(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    dz_step: int,
    z_step: int,
    exp_step: int,
    den_step: int,
    sig_step: int,
) -> tuple[int, set[int]] | None:
    """Verify ``dz_step`` is Reverse-AD ``dh * sigmoid'(z)`` (SAD003 or chain-rule)."""
    cur = _unwrap_identity_add(plan, dz_step)
    steps_set = {dz_step, cur}
    walk = dz_step
    while walk != cur:
        steps_set.add(walk)
        walk = plan.steps[walk].inputs[0]

    # Unwrap 0..2 overflow-clamp zero-gating where wrappers if present.
    def _is_z_or_z_clip(node_idx: int) -> bool:
        if node_idx == z_step:
            return True
        st_n = plan.steps[node_idx]
        return (
            st_n.node.op == "where"
            and len(st_n.inputs) == 3
            and st_n.inputs[2] == z_step
        )

    inner = cur
    for _ in range(2):
        st_w = plan.steps[inner]
        if st_w.node.op != "where" or len(st_w.inputs) != 3:
            break
        cond_s, t_br, f_br = st_w.inputs
        st_cond = plan.steps[cond_s]
        if (
            st_cond.node.op in ("less", "greater")
            and len(st_cond.inputs) == 2
            and _is_z_or_z_clip(st_cond.inputs[0])
            and _is_uniform_value(plan, uniform_constants, t_br, 0.0)
        ):
            bval = _get_uniform_float(plan, uniform_constants, st_cond.inputs[1])
            if bval is not None and (
                (st_cond.node.op == "less" and bval <= -40.0)
                or (st_cond.node.op == "greater" and bval >= 40.0)
            ):
                steps_set.update({inner, t_br})
                inner = _unwrap_identity_add(plan, f_br)
                steps_set.add(inner)
                continue
        break

    st = plan.steps[inner]
    # Form A (SAD003): dz = dh * (s * (1 - s))
    if st.node.op == "multiply" and len(st.inputs) == 2:
        for cand_dh, cand_ds in (
            (st.inputs[0], st.inputs[1]),
            (st.inputs[1], st.inputs[0]),
        ):
            ds_step = _unwrap_identity_add(plan, cand_ds)
            st_ds = plan.steps[ds_step]
            if st_ds.node.op != "multiply" or sig_step not in st_ds.inputs:
                continue
            oms = st_ds.inputs[1] if st_ds.inputs[0] == sig_step else st_ds.inputs[0]
            st_oms = plan.steps[oms]
            if st_oms.node.op != "add" or len(st_oms.inputs) != 2:
                continue
            coeffs = tuple(st_oms.node.attrs["coefficients"])
            ok_oms = (
                coeffs == ((1, 1), (-1, 1))
                and _is_uniform_value(plan, uniform_constants, st_oms.inputs[0], 1.0)
                and st_oms.inputs[1] == sig_step
            ) or (
                coeffs == ((-1, 1), (1, 1))
                and _is_uniform_value(plan, uniform_constants, st_oms.inputs[1], 1.0)
                and st_oms.inputs[0] == sig_step
            )
            if ok_oms:
                steps_set.update({cand_ds, ds_step, oms, st_oms.inputs[0], st_oms.inputs[1]})
                steps_set.discard(sig_step)
                return cand_dh, steps_set

    # Form B (chain rule): dz = -exp(-z) * scaled_bilinear(0, 0, dh, 1, den, den)
    mul_e = _unwrap_neg(plan, uniform_constants, inner)
    if mul_e is not None:
        st_me = plan.steps[mul_e]
        if st_me.node.op == "multiply" and exp_step in st_me.inputs:
            sb_wrap = st_me.inputs[1] if st_me.inputs[0] == exp_step else st_me.inputs[0]
            sb_step = _unwrap_identity_add(plan, sb_wrap)
            st_sb = plan.steps[sb_step]
            if st_sb.node.op == "scaled_bilinear" and len(st_sb.inputs) == 6:
                a_in, b_in, c_in, d_in, e_in, f_in = st_sb.inputs
                if (
                    _is_uniform_value(plan, uniform_constants, a_in, 0.0)
                    and _is_uniform_value(plan, uniform_constants, b_in, 0.0)
                    and _is_uniform_value(plan, uniform_constants, d_in, 1.0)
                    and e_in == den_step
                    and f_in == den_step
                ):
                    steps_set.update({mul_e, sb_wrap, sb_step, a_in, b_in})
                    w2 = sb_wrap
                    while w2 != sb_step:
                        steps_set.add(w2)
                        w2 = plan.steps[w2].inputs[0]
                    return c_in, steps_set
    return None


def _match_relu_forward(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
) -> tuple[int, int, int, int, bool, str, set[int]] | None:
    """Match ``z = gemm + b; y = max(z, 0)`` in any canonical ``where(cmp, ...)`` form.

    Returns ``(bias_step, z_step, cond_step, y_step, z_on_true, act_kind, steps_set)``
    where ``act_kind`` is ``"relu"`` (strict ``z > 0``) or ``"relu_ge"`` (``z >= 0``),
    preserving the exact subgradient tie policy at ``z == 0``.
    """
    gb = _match_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    )
    if gb is None:
        return None
    bias_step, z_step, vsteps = gb

    for c_cmp in sorted(consumers_all[z_step]):
        st_cmp = plan.steps[c_cmp]
        cmp_op = st_cmp.node.op
        if (
            cmp_op not in ("greater", "greater_equal", "less", "less_equal")
            or len(st_cmp.inputs) != 2
        ):
            continue
        i0, i1 = st_cmp.inputs
        # Normalize predicate into canonical relation between z and 0:
        # 'gt' (z > 0), 'ge' (z >= 0), 'lt' (z < 0), 'le' (z <= 0).
        if i0 == z_step and _is_uniform_value(plan, uniform_constants, i1, 0.0):
            rel = {
                "greater": "gt",
                "greater_equal": "ge",
                "less": "lt",
                "less_equal": "le",
            }[cmp_op]
        elif i1 == z_step and _is_uniform_value(plan, uniform_constants, i0, 0.0):
            rel = {
                "greater": "lt",
                "greater_equal": "le",
                "less": "gt",
                "less_equal": "ge",
            }[cmp_op]
        else:
            continue

        for c_w in sorted(consumers_all[c_cmp]):
            st_w = plan.steps[c_w]
            if st_w.node.op != "where" or len(st_w.inputs) != 3 or st_w.inputs[0] != c_cmp:
                continue
            t_br, f_br = st_w.inputs[1], st_w.inputs[2]
            if t_br == z_step and _is_uniform_value(plan, uniform_constants, f_br, 0.0):
                if rel == "gt":
                    return (
                        bias_step,
                        z_step,
                        c_cmp,
                        c_w,
                        True,
                        "relu",
                        {gemm_step, z_step, c_cmp, c_w} | vsteps,
                    )
                if rel == "ge":
                    return (
                        bias_step,
                        z_step,
                        c_cmp,
                        c_w,
                        True,
                        "relu_ge",
                        {gemm_step, z_step, c_cmp, c_w} | vsteps,
                    )
            elif f_br == z_step and _is_uniform_value(plan, uniform_constants, t_br, 0.0):
                if rel == "lt":
                    return (
                        bias_step,
                        z_step,
                        c_cmp,
                        c_w,
                        False,
                        "relu_ge",
                        {gemm_step, z_step, c_cmp, c_w} | vsteps,
                    )
                if rel == "le":
                    return (
                        bias_step,
                        z_step,
                        c_cmp,
                        c_w,
                        False,
                        "relu",
                        {gemm_step, z_step, c_cmp, c_w} | vsteps,
                    )
    return None


def _match_relu_backward(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    dz_step: int,
    cond_step: int,
    z_on_true: bool,
) -> tuple[int, set[int]] | None:
    """Verify ``dz_step`` is ``where(cond, dh, 0)`` (or ``where(cond, 0, dh)``)."""
    cur = _unwrap_identity_add(plan, dz_step)
    st = plan.steps[cur]
    steps_set = {dz_step, cur}
    walk = dz_step
    while walk != cur:
        steps_set.add(walk)
        walk = plan.steps[walk].inputs[0]
    if st.node.op != "where" or len(st.inputs) != 3 or st.inputs[0] != cond_step:
        return None
    t_br, f_br = st.inputs[1], st.inputs[2]
    if z_on_true and _is_uniform_value(plan, uniform_constants, f_br, 0.0):
        steps_set.add(f_br)
        return t_br, steps_set
    if not z_on_true and _is_uniform_value(plan, uniform_constants, t_br, 0.0):
        steps_set.add(t_br)
        return f_br, steps_set
    return None


def _match_silu_backward(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    dz_step: int,
    z_step: int,
    exp_step: int,
    den_step: int,
    sig_step: int,
) -> tuple[int, set[int]] | None:
    """Verify ``dz_step`` is the exact Reverse-AD ``dh * dsilu(z)`` and return ``(dh_step, steps_set)``."""
    cur = _unwrap_identity_add(plan, dz_step)
    st = plan.steps[cur]
    steps_set = {dz_step, cur}
    walk = dz_step
    while walk != cur:
        steps_set.add(walk)
        walk = plan.steps[walk].inputs[0]

    # Form A (SAD004 primal-reusing SiLU derivative):
    #   dz = dh * (sig * (1 + z * (1 - sig)))
    if st.node.op == "multiply" and len(st.inputs) == 2:
        for cand_dh, cand_dsilu in (
            (st.inputs[0], st.inputs[1]),
            (st.inputs[1], st.inputs[0]),
        ):
            ds_step = _unwrap_identity_add(plan, cand_dsilu)
            st_ds = plan.steps[ds_step]
            if st_ds.node.op != "multiply" or sig_step not in st_ds.inputs:
                continue
            inner_sum = (
                st_ds.inputs[1] if st_ds.inputs[0] == sig_step else st_ds.inputs[0]
            )
            st_is = plan.steps[inner_sum]
            if (
                st_is.node.op != "add"
                or len(st_is.inputs) != 2
                or tuple(st_is.node.attrs["coefficients"]) != ((1, 1), (1, 1))
            ):
                continue
            for one_cand, z_mul_cand in (
                (st_is.inputs[0], st_is.inputs[1]),
                (st_is.inputs[1], st_is.inputs[0]),
            ):
                if not _is_uniform_value(plan, uniform_constants, one_cand, 1.0):
                    continue
                st_zm = plan.steps[z_mul_cand]
                if st_zm.node.op != "multiply" or z_step not in st_zm.inputs:
                    continue
                one_minus_s = (
                    st_zm.inputs[1]
                    if st_zm.inputs[0] == z_step
                    else st_zm.inputs[0]
                )
                st_oms = plan.steps[one_minus_s]
                if (
                    st_oms.node.op == "add"
                    and len(st_oms.inputs) == 2
                    and tuple(st_oms.node.attrs["coefficients"]) == ((1, 1), (-1, 1))
                    and _is_uniform_value(plan, uniform_constants, st_oms.inputs[0], 1.0)
                    and st_oms.inputs[1] == sig_step
                ):
                    steps_set.update(
                        {
                            cand_dsilu,
                            ds_step,
                            inner_sum,
                            one_cand,
                            z_mul_cand,
                            one_minus_s,
                            st_oms.inputs[0],
                        }
                    )
                    return cand_dh, steps_set
        return None

    # Form B (chain-rule SiLU backward):
    #   dz = dh * sig + (-exp(-z) * scaled_bilinear(0, 0, dh * z, 1, den, den))
    if (
        st.node.op != "add"
        or len(st.inputs) != 2
        or tuple(st.node.attrs["coefficients"]) != ((1, 1), (1, 1))
    ):
        return None

    t0, t1 = st.inputs

    for cand_a, cand_b in ((t0, t1), (t1, t0)):
        st_a = plan.steps[cand_a]
        if st_a.node.op != "multiply" or sig_step not in st_a.inputs:
            continue
        dh_raw = st_a.inputs[1] if st_a.inputs[0] == sig_step else st_a.inputs[0]

        # Form C (clamped / explicit sigmoid-derivative SiLU backward):
        #   dz = dh * sig + where(lt, 0, where(gt, 0, (dh * z) * (sig * (1 - sig))))
        # Unwrap 0..2 zero-gating ``where(cond, 0.0, inner)`` wrappers from ``clip(z, -80, 80)``.
        def _is_z_or_z_clip(node_idx: int) -> bool:
            if node_idx == z_step:
                return True
            st_n = plan.steps[node_idx]
            return (
                st_n.node.op == "where"
                and len(st_n.inputs) == 3
                and st_n.inputs[2] == z_step
            )

        b_cur = _unwrap_identity_add(plan, cand_b)
        where_steps: set[int] = {cand_b, b_cur}
        ok_where = True
        for _ in range(2):
            st_w = plan.steps[b_cur]
            if st_w.node.op != "where" or len(st_w.inputs) != 3:
                break
            cond_s, t_branch, f_branch = st_w.inputs
            st_cond = plan.steps[cond_s]
            if (
                st_cond.node.op in ("less", "greater")
                and len(st_cond.inputs) == 2
                and _is_z_or_z_clip(st_cond.inputs[0])
                and _is_uniform_value(plan, uniform_constants, t_branch, 0.0)
            ):
                bval = _get_uniform_float(plan, uniform_constants, st_cond.inputs[1])
                if bval is not None and (
                    (st_cond.node.op == "less" and bval <= -40.0)
                    or (st_cond.node.op == "greater" and bval >= 40.0)
                ):
                    where_steps.add(b_cur)
                    where_steps.add(t_branch)
                    b_cur = _unwrap_identity_add(plan, f_branch)
                    where_steps.add(b_cur)
                    continue
            ok_where = False
            break
        if ok_where:
            st_prod = plan.steps[b_cur]
            if st_prod.node.op == "multiply" and len(st_prod.inputs) == 2:
                for p0, p1 in (
                    (st_prod.inputs[0], st_prod.inputs[1]),
                    (st_prod.inputs[1], st_prod.inputs[0]),
                ):
                    st_p0 = plan.steps[p0]
                    st_p1 = plan.steps[p1]
                    if (
                        st_p0.node.op == "multiply"
                        and set(st_p0.inputs) == {dh_raw, z_step}
                        and st_p1.node.op == "multiply"
                        and sig_step in st_p1.inputs
                    ):
                        oms_cand = (
                            st_p1.inputs[1]
                            if st_p1.inputs[0] == sig_step
                            else st_p1.inputs[0]
                        )
                        st_oms = plan.steps[oms_cand]
                        if (
                            st_oms.node.op == "add"
                            and len(st_oms.inputs) == 2
                            and tuple(st_oms.node.attrs["coefficients"])
                            == ((1, 1), (-1, 1))
                            and _is_uniform_value(
                                plan, uniform_constants, st_oms.inputs[0], 1.0
                            )
                            and st_oms.inputs[1] == sig_step
                        ):
                            steps_set.update(
                                {cand_a, p0, p1, oms_cand, st_oms.inputs[0]}
                            )
                            steps_set.update(where_steps)
                            return dh_raw, steps_set

        # Form B (chain-rule SiLU backward):
        mul_e = _unwrap_neg(plan, uniform_constants, cand_b)
        if mul_e is None:
            continue
        st_me = plan.steps[mul_e]
        if st_me.node.op != "multiply" or exp_step not in st_me.inputs:
            continue
        sb_wrap = st_me.inputs[1] if st_me.inputs[0] == exp_step else st_me.inputs[0]
        sb_step = _unwrap_identity_add(plan, sb_wrap)
        st_sb = plan.steps[sb_step]
        if st_sb.node.op != "scaled_bilinear" or len(st_sb.inputs) != 6:
            continue
        a_in, b_in, c_in, d_in, e_in, f_in = st_sb.inputs
        if not (
            _is_uniform_value(plan, uniform_constants, a_in, 0.0)
            and _is_uniform_value(plan, uniform_constants, b_in, 0.0)
            and _is_uniform_value(plan, uniform_constants, d_in, 1.0)
            and e_in == den_step
            and f_in == den_step
        ):
            continue
        st_c = plan.steps[c_in]
        if st_c.node.op != "multiply" or set(st_c.inputs) != {dh_raw, z_step}:
            continue
        steps_set.update({cand_a, cand_b, mul_e, sb_wrap, sb_step, c_in, a_in, b_in})
        w2 = sb_wrap
        while w2 != sb_step:
            steps_set.add(w2)
            w2 = plan.steps[w2].inputs[0]
        return dh_raw, steps_set
    return None


def match_fused_fp32_mlp_chain(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    gemm_steps: frozenset[int],
    row_dot_info: dict[int, tuple[int, int, int, float]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    output_step_set: set[int],
    csr_absorbed: frozenset[int],
    *,
    max_hidden: int = 256,
    max_d_in: int = 512,
    max_layers: int = 4,
) -> FusedFp32MlpMatch | None:
    """Match a complete per-node FP32 SiLU residual-MLP forward + scalar head + Reverse-AD chain."""
    if not gemm_steps or not row_dot_info:
        return None

    consumers_all: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if i in csr_absorbed:
            continue
        for ch in st.inputs:
            consumers_all[ch].add(i)

    def _parse_gemm(g_step: int) -> tuple[int, int, bool, int, int] | None:
        if g_step not in gemm_steps:
            return None
        st = plan.steps[g_step]
        if st.node.spec.dtype != "float32":
            return None
        if Fraction(*st.node.attrs["coefficient"]) != Fraction(1, 1):
            return None
        kind = str(st.gemm)
        if kind.startswith("direct-swap-") or kind not in ("direct-NN", "direct-NT"):
            return None
        if gemm_contract(st.node) is None:
            return None
        a_s, w_s = st.inputs[0], st.inputs[1]
        if w_s not in static_offsets or plan.steps[w_s].node.spec.dtype != "float32":
            return None
        if plan.steps[a_s].node.spec.dtype != "float32":
            return None
        a_sh = sym_shapes[a_s]
        c_sh = sym_shapes[g_step]
        if (
            len(a_sh) != 2
            or len(c_sh) != 2
            or a_sh[0] != SymDim("N", 1)
            or c_sh[0] != SymDim("N", 1)
            or not a_sh[1].is_static
            or not c_sh[1].is_static
        ):
            return None
        return a_s, w_s, (kind == "direct-NT"), int(a_sh[1].factor), int(c_sh[1].factor)

    def _find_gemm_for_act_output(y_cand: int) -> int | None:
        """Locate the feeding GEMM step for any supported activation output op."""
        st_y = plan.steps[y_cand]
        op = st_y.node.op

        def _gemm_from_bias_add(z_cand: int) -> int | None:
            st_cz = plan.steps[z_cand]
            if st_cz.node.op == "add" and len(st_cz.inputs) == 2:
                for ch in st_cz.inputs:
                    if ch in gemm_steps:
                        return ch
            return None

        if op == "multiply" and len(st_y.inputs) == 2:
            for cand_z in st_y.inputs:
                g = _gemm_from_bias_add(cand_z)
                if g is not None:
                    return g
            return None
        if op == "tanh" and len(st_y.inputs) == 1:
            return _gemm_from_bias_add(st_y.inputs[0])
        if op == "where" and len(st_y.inputs) == 3:
            for branch in (st_y.inputs[1], st_y.inputs[2]):
                g = _gemm_from_bias_add(branch)
                if g is not None:
                    return g
            return None
        if op == "divide" and len(st_y.inputs) == 2:
            # Sigmoid: 1 / (1 + exp(-clip?(z))) or 1 / (1 + exp(add(gemm, bias, (-1, -1))))
            den_st = plan.steps[st_y.inputs[1]]
            if den_st.node.op == "add" and len(den_st.inputs) == 2:
                for ch in den_st.inputs:
                    if plan.steps[ch].node.op == "exp" and len(plan.steps[ch].inputs) == 1:
                        neg_s = plan.steps[ch].inputs[0]
                        # Direct folded -gemm - bias form (after ALG003)
                        cur_neg = neg_s
                        for _ in range(3):
                            g = _gemm_from_bias_add(cur_neg)
                            if g is not None:
                                return g
                            st_cn = plan.steps[cur_neg]
                            if st_cn.node.op == "where" and len(st_cn.inputs) == 3:
                                cur_neg = st_cn.inputs[2]
                                continue
                            break
                        z_eff = _unwrap_neg(plan, uniform_constants, neg_s)
                        if z_eff is None:
                            continue
                        cur_z = z_eff
                        for _ in range(3):
                            g = _gemm_from_bias_add(cur_z)
                            if g is not None:
                                return g
                            st_c = plan.steps[cur_z]
                            if st_c.node.op == "where" and len(st_c.inputs) == 3:
                                cur_z = st_c.inputs[2]
                                continue
                            break
        return None

    _ACT_OUTPUT_OPS = frozenset(("multiply", "tanh", "divide", "where"))

    for dot_step, (last_h_step, w_out_step, h_width, w_out_alpha) in sorted(
        row_dot_info.items()
    ):
        # Allow any hidden width in [1, max_hidden]; backend emitters enforce their own
        # tiling invariants (strict FP32 requires H % 64 == 0, while FP16/BF16 Tensor
        # Core MMA pads H to H_PAD = ((H + 63) // 64) * 64 with strict zero masking).
        if h_width < 1 or h_width > max_hidden:
            continue
        if w_out_step not in static_offsets or w_out_alpha != 1.0:
            continue

        fwd_layers_rev: list[dict[str, typing.Any]] = []
        cur_h = last_h_step
        ok = True
        while len(fwd_layers_rev) < max_layers:
            st_h = plan.steps[cur_h]
            # When cur_h = add(h_prev, y_cur), try both operand orders when both
            # operands are candidate activation ops to identify y_cur = act(gemm(h_prev, W) + b).
            cand_pairs: list[tuple[bool, int, int | None]] = []
            if (
                st_h.node.op == "add"
                and len(st_h.inputs) == 2
                and tuple(st_h.node.attrs["coefficients"]) == ((1, 1), (1, 1))
            ):
                i0, i1 = st_h.inputs
                if plan.steps[i1].node.op in _ACT_OUTPUT_OPS:
                    cand_pairs.append((True, i1, i0))
                if plan.steps[i0].node.op in _ACT_OUTPUT_OPS:
                    cand_pairs.append((True, i0, i1))
            else:
                cand_pairs.append((False, cur_h, None))

            matched_layer: dict[str, typing.Any] | None = None
            for has_res, y_cand, res_src in cand_pairs:
                y_op = plan.steps[y_cand].node.op
                if y_op not in _ACT_OUTPUT_OPS:
                    continue
                g_found = _find_gemm_for_act_output(y_cand)
                if g_found is None:
                    continue
                gp = _parse_gemm(g_found)
                if gp is None:
                    continue
                a_s, w_s, is_nt, k_in, n_out = gp
                if is_nt or n_out != h_width:
                    continue
                if has_res and res_src != a_s:
                    continue

                if y_op == "multiply":
                    silu_m = _match_silu_forward(
                        plan,
                        sym_shapes,
                        static_offsets,
                        uniform_constants,
                        g_found,
                        h_width,
                        consumers_all,
                    )
                    if silu_m is None:
                        continue
                    bias_s, z_s, exp_s, den_s, sig_s, y_s, f_steps = silu_m
                    if y_s != y_cand:
                        continue
                    if has_res:
                        f_steps.add(cur_h)
                    matched_layer = {
                        "activation": "silu",
                        "a_step": a_s,
                        "h_step": cur_h,
                        "fwd_gemm": g_found,
                        "weight_step": w_s,
                        "bias_step": bias_s,
                        "z_step": z_s,
                        "exp_step": exp_s,
                        "den_step": den_s,
                        "sig_step": sig_s,
                        "in_width": k_in,
                        "out_width": n_out,
                        "has_residual": has_res,
                        "steps": f_steps,
                    }
                    break
                if y_op == "tanh":
                    tanh_m = _match_tanh_forward(
                        plan,
                        sym_shapes,
                        static_offsets,
                        g_found,
                        h_width,
                        consumers_all,
                    )
                    if tanh_m is None:
                        continue
                    bias_s, z_s, y_s, f_steps = tanh_m
                    if y_s != y_cand:
                        continue
                    if has_res:
                        f_steps.add(cur_h)
                    matched_layer = {
                        "activation": "tanh",
                        "a_step": a_s,
                        "h_step": cur_h,
                        "fwd_gemm": g_found,
                        "weight_step": w_s,
                        "bias_step": bias_s,
                        "z_step": z_s,
                        "y_step": y_s,
                        "in_width": k_in,
                        "out_width": n_out,
                        "has_residual": has_res,
                        "steps": f_steps,
                    }
                    break
                if y_op == "divide":
                    sig_m = _match_sigmoid_forward(
                        plan,
                        sym_shapes,
                        static_offsets,
                        uniform_constants,
                        g_found,
                        h_width,
                        consumers_all,
                    )
                    if sig_m is None:
                        continue
                    bias_s, z_s, exp_s, den_s, sig_s, f_steps = sig_m
                    if sig_s != y_cand:
                        continue
                    if has_res:
                        f_steps.add(cur_h)
                    matched_layer = {
                        "activation": "sigmoid",
                        "a_step": a_s,
                        "h_step": cur_h,
                        "fwd_gemm": g_found,
                        "weight_step": w_s,
                        "bias_step": bias_s,
                        "z_step": z_s,
                        "exp_step": exp_s,
                        "den_step": den_s,
                        "sig_step": sig_s,
                        "in_width": k_in,
                        "out_width": n_out,
                        "has_residual": has_res,
                        "steps": f_steps,
                    }
                    break
                if y_op == "where":
                    relu_m = _match_relu_forward(
                        plan,
                        sym_shapes,
                        static_offsets,
                        uniform_constants,
                        g_found,
                        h_width,
                        consumers_all,
                    )
                    if relu_m is None:
                        continue
                    bias_s, z_s, cond_s, y_s, z_on_true, act_kind, f_steps = relu_m
                    if y_s != y_cand:
                        continue
                    if has_res:
                        f_steps.add(cur_h)
                    matched_layer = {
                        "activation": act_kind,
                        "a_step": a_s,
                        "h_step": cur_h,
                        "fwd_gemm": g_found,
                        "weight_step": w_s,
                        "bias_step": bias_s,
                        "z_step": z_s,
                        "cond_step": cond_s,
                        "z_on_true": z_on_true,
                        "in_width": k_in,
                        "out_width": n_out,
                        "has_residual": has_res,
                        "steps": f_steps,
                    }
                    break
            if matched_layer is None:
                break
            fwd_layers_rev.append(matched_layer)
            cur_h = matched_layer["a_step"]

        if not ok or len(fwd_layers_rev) < 2:
            continue

        fwd_layers = list(reversed(fwd_layers_rev))
        if fwd_layers[0]["has_residual"]:
            continue
        x_step = fwd_layers[0]["a_step"]
        d_in = int(fwd_layers[0]["in_width"])
        # Accept rectangular wide inputs (D_IN_PAD > H) up to max_d_in; strict FP32
        # checks D_IN_PAD <= H in can_emit_fused_fp32_mlp while FP16/BF16 TC MMA handles
        # wide inputs via ACT_STRIDE = max(H_PAD, D_IN_SWZ) and chunked layer-0 backward.
        if d_in <= 0 or d_in > max_d_in:
            continue
        if any(ly["in_width"] != h_width for ly in fwd_layers[1:]):
            continue

        epilogue_steps: set[int] = {dot_step}
        b_out_step: int | None = None
        e_bias_step: int | None = None
        atom_energy_step: int | None = None
        atom_energy_dtype: str | None = None
        total_energy_step: int | None = None

        cur_e = dot_step
        for _ in range(6):
            if cur_e in output_step_set:
                atom_energy_step = cur_e
                atom_energy_dtype = plan.steps[cur_e].node.spec.dtype
                break
            cons_e = [
                c
                for c in sorted(consumers_all[cur_e])
                if not (plan.steps[c].node.op == "reduce" and not sym_shapes[c])
            ]
            if len(cons_e) != 1:
                break
            nxt = cons_e[0]
            st_n = plan.steps[nxt]
            if st_n.node.op in ("reshape", "cast") and len(st_n.inputs) == 1:
                epilogue_steps.add(nxt)
                cur_e = nxt
                continue
            if (
                st_n.node.op == "add"
                and len(st_n.inputs) == 2
                and tuple(st_n.node.attrs["coefficients"]) == ((1, 1), (1, 1))
            ):
                other = st_n.inputs[1] if st_n.inputs[0] == cur_e else st_n.inputs[0]
                b1 = _unwrap_static_1d(plan, sym_shapes, static_offsets, other, 1)
                if (
                    b1 is not None
                    and b_out_step is None
                    and st_n.node.spec.dtype == "float32"
                ):
                    b_out_step = b1
                    epilogue_steps.add(nxt)
                    if plan.steps[other].virtual:
                        epilogue_steps.add(other)
                    cur_e = nxt
                    continue
                if (
                    e_bias_step is None
                    and not plan.steps[other].virtual
                    and other not in static_offsets
                    and _sym_product(sym_shapes[other]) == SymDim("N", 1)
                    and plan.steps[other].node.spec.dtype == st_n.node.spec.dtype
                ):
                    e_bias_step = other
                    epilogue_steps.add(nxt)
                    cur_e = nxt
                    continue
            break

        if atom_energy_step is None:
            if cur_e in output_step_set:
                atom_energy_step = cur_e
                atom_energy_dtype = plan.steps[cur_e].node.spec.dtype
            else:
                # Also match programs where only total energy = sum(e_atom) is an output.
                for c in sorted(consumers_all[cur_e]):
                    st_c = plan.steps[c]
                    if (
                        not st_c.virtual
                        and c in static_offsets
                        and st_c.node.op == "reduce"
                        and not sym_shapes[c]
                        and st_c.inputs == (cur_e,)
                        and st_c.node.spec.dtype in ("float32", "float64")
                    ):
                        total_energy_step = c
                        atom_energy_dtype = st_c.node.spec.dtype
                        epilogue_steps.add(c)
                        break
                if total_energy_step is None:
                    continue
        if atom_energy_dtype not in ("float32", "float64"):
            continue
        # Ensure any fused per-atom energy bias has the exact same dtype as the
        # emitted atom energy (reject mixed-dtype epilogues like float64(head + bias_f32)).
        if (
            e_bias_step is not None
            and plan.steps[e_bias_step].node.spec.dtype != atom_energy_dtype
        ):
            continue

        if total_energy_step is None and atom_energy_step is not None:
            for c in sorted(consumers_all[atom_energy_step]):
                st_c = plan.steps[c]
                if (
                    not st_c.virtual
                    and c in static_offsets
                    and st_c.node.op == "reduce"
                    and not sym_shapes[c]
                    and st_c.inputs == (atom_energy_step,)
                    and st_c.node.spec.dtype == atom_energy_dtype
                ):
                    total_energy_step = c
                    epilogue_steps.add(c)
                    break

        bwd_layers: list[FusedMlpLayer] = []
        bwd_steps: set[int] = set()
        expected_dh_step: int | None = None
        w_out_bwd_step: int | None = None
        bwd_ok = True

        for l_idx in range(len(fwd_layers) - 1, -1, -1):
            fl = fwd_layers[l_idx]
            w_s = fl["weight_step"]
            b_gemm: int | None = None
            for g_c in sorted(gemm_steps):
                if g_c <= fl["fwd_gemm"]:
                    continue
                gp = _parse_gemm(g_c)
                if gp is None:
                    continue
                _dz_cand, gw_s, is_nt, gk, gn = gp
                if (
                    is_nt
                    and gw_s == w_s
                    and gk == fl["out_width"]
                    and gn == fl["in_width"]
                ):
                    b_gemm = g_c
                    break
            if b_gemm is None:
                bwd_ok = False
                break
            dz_step = plan.steps[b_gemm].inputs[0]
            act_kind = str(fl["activation"])
            if act_kind == "silu":
                dact_m = _match_silu_backward(
                    plan,
                    uniform_constants,
                    dz_step,
                    fl["z_step"],
                    fl["exp_step"],
                    fl["den_step"],
                    fl["sig_step"],
                )
            elif act_kind == "tanh":
                dact_m = _match_tanh_backward(
                    plan,
                    uniform_constants,
                    dz_step,
                    fl["y_step"],
                )
            elif act_kind == "sigmoid":
                dact_m = _match_sigmoid_backward(
                    plan,
                    uniform_constants,
                    dz_step,
                    fl["z_step"],
                    fl["exp_step"],
                    fl["den_step"],
                    fl["sig_step"],
                )
            elif act_kind in ("relu", "relu_ge"):
                dact_m = _match_relu_backward(
                    plan,
                    uniform_constants,
                    dz_step,
                    fl["cond_step"],
                    bool(fl["z_on_true"]),
                )
            else:
                dact_m = None
            if dact_m is None:
                bwd_ok = False
                break
            dh_raw, ds_steps = dact_m
            bwd_steps.add(b_gemm)
            bwd_steps.update(ds_steps)

            if l_idx == len(fwd_layers) - 1:
                w_bwd_static = _unwrap_identity_add(plan, dh_raw)
                if w_bwd_static not in static_offsets or _sym_product(
                    sym_shapes[w_bwd_static]
                ) != SymDim("N", h_width):
                    bwd_ok = False
                    break
                w_out_bwd_step = w_bwd_static
            else:
                if _unwrap_identity_add(plan, dh_raw) != expected_dh_step:
                    bwd_ok = False
                    break
                w_cur = dh_raw
                while w_cur != expected_dh_step:
                    bwd_steps.add(w_cur)
                    w_cur = plan.steps[w_cur].inputs[0]

            if l_idx > 0:
                if fl["has_residual"]:
                    dh_next: int | None = None
                    for c in sorted(consumers_all[b_gemm]):
                        st_c = plan.steps[c]
                        if (
                            st_c.node.op == "add"
                            and len(st_c.inputs) == 2
                            and tuple(st_c.node.attrs["coefficients"])
                            == ((1, 1), (1, 1))
                            and set(st_c.inputs) == {dh_raw, b_gemm}
                        ):
                            dh_next = c
                            break
                    if dh_next is None:
                        bwd_ok = False
                        break
                    bwd_steps.add(dh_next)
                    expected_dh_step = dh_next
                else:
                    expected_dh_step = b_gemm

            bwd_layers.append(
                FusedMlpLayer(
                    fwd_gemm_step=fl["fwd_gemm"],
                    bwd_gemm_step=b_gemm,
                    weight_step=w_s,
                    bias_step=fl["bias_step"],
                    in_width=fl["in_width"],
                    out_width=fl["out_width"],
                    has_residual=fl["has_residual"],
                    activation=act_kind,
                )
            )

        if not bwd_ok or w_out_bwd_step is None or len(bwd_layers) != len(fwd_layers):
            continue

        layers_fwd_order = tuple(reversed(bwd_layers))
        dx_step = layers_fwd_order[0].bwd_gemm_step
        absorbed: set[int] = set(epilogue_steps) | set(bwd_steps)
        for fl in fwd_layers:
            absorbed.update(fl["steps"])
        absorbed.discard(x_step)
        if e_bias_step is not None:
            absorbed.discard(e_bias_step)
        for s_keep in (w_out_step, w_out_bwd_step, b_out_step):
            if s_keep is not None:
                absorbed.discard(s_keep)
        for ly in layers_fwd_order:
            absorbed.discard(ly.weight_step)
            absorbed.discard(ly.bias_step)
        absorbed -= set(uniform_constants.keys())

        hbm_keep = {dx_step}
        if atom_energy_step is not None:
            hbm_keep.add(atom_energy_step)
        if total_energy_step is not None:
            hbm_keep.add(total_energy_step)

        internal_only = absorbed - hbm_keep
        if any(s in output_step_set for s in internal_only):
            continue
        escaped = False
        for s in internal_only:
            if any(
                c not in absorbed and c not in uniform_constants
                for c in consumers_all[s]
            ):
                escaped = True
                break
        if escaped:
            continue

        return FusedFp32MlpMatch(
            x_step=x_step,
            dx_step=dx_step,
            d_in=d_in,
            hidden_width=h_width,
            layers=layers_fwd_order,
            w_out_step=w_out_step,
            w_out_bwd_step=w_out_bwd_step,
            w_out_alpha=w_out_alpha,
            b_out_step=b_out_step,
            e_bias_step=e_bias_step,
            atom_energy_step=atom_energy_step,
            atom_energy_dtype=atom_energy_dtype,
            total_energy_step=total_energy_step,
            first_step=min(absorbed),
            anchor_step=dx_step,
            absorbed_steps=frozenset(absorbed),
            hbm_keep_steps=frozenset(hbm_keep),
        )

    return None
