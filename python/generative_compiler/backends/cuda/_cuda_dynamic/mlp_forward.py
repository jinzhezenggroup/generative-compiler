"""General pure-forward fused FP32 MLP compiler pass for dynamic TensorIR CUDA.

Extends ``FUS008`` (``fused-residual-mlp-chain``) beyond forward+backward scalar
MLIP chains to support arbitrary pure-forward inference MLPs on any dynamic row
symbol (``B``, ``N``, ``T``, ...):

    h_0   = act_0(X @ W_0 [+ b_0])                           # (row_sym, d_in) -> (row_sym, H_0)
    h_l   = act_l(h_{l-1} @ W_l [+ b_l]) [+ h_{l-1}]         # l = 1 .. L-1 (residual optional)
    out   = [float64](h_{L-1} @ W_out [+ b_out])             # optional linear head, arbitrary d_out >= 1

Key properties:
- Does NOT require a Reverse-AD backward chain (works on pure inference graphs).
- Supports arbitrary output width ``d_out >= 1`` (scalar ``row_dot`` head,
  multi-output GEMM head, or direct activated hidden output with no separate head).
- Supports arbitrary per-layer hidden widths ``H_l <= 512`` (including
  non-uniform bottleneck/pyramid MLPs) and optional biases.
- Supports ``silu``, ``tanh``, ``sigmoid``, ``relu``, ``relu_ge``, and
  ``softplus`` activations, plus ``linear`` for an optional output projection.
- Emits a single-launch ping-pong SMEM CUDA kernel with coalesced weight loads,
  register weight reuse across rows, zero intermediate HBM traffic, and zero
  extra weight-transpose or scratch-buffer allocations.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction

from ....ir.dynamic_symbolic import SymDim, _sym_product
from ..cuda_gemm import gemm_contract
from .mlp_match import (
    _find_clip_candidates,
    _get_uniform_float,
    _is_uniform_value,
    _unwrap_identity_add,
    _unwrap_neg,
)

SUPPORTED_FORWARD_MLP_ACTIVATIONS: tuple[str, ...] = (
    "silu",
    "tanh",
    "sigmoid",
    "relu",
    "relu_ge",
    "softplus",
    "linear",
)


@dataclass(frozen=True)
class FusedForwardMlpLayer:
    """One layer inside a matched pure-forward FP32 MLP chain."""

    gemm_step: int
    weight_step: int
    bias_step: int | None
    in_width: int
    out_width: int
    has_residual: bool
    activation: str = "silu"
    is_row_dot: bool = False


@dataclass(frozen=True)
class FusedFp32ForwardMlpMatch:
    """Complete matched pure-forward FP32 MLP chain with arbitrary ``d_out >= 1``."""

    x_step: int
    out_step: int
    out_dtype: str
    d_in: int
    d_out: int
    layers: tuple[FusedForwardMlpLayer, ...]
    first_step: int
    anchor_step: int
    absorbed_steps: frozenset[int]
    hbm_keep_steps: frozenset[int]
    compute_dtype: str = "float32"


def _unwrap_static_1d_dtype(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    idx: int,
    expected_len: int,
    expected_dtype: str,
) -> int | None:
    """Unwrap broadcast/reshape/unit-add to a static tensor of ``expected_len`` and ``expected_dtype``."""
    cur = _unwrap_identity_add(plan, idx)
    for _ in range(6):
        st = plan.steps[cur]
        if (
            not st.virtual
            and cur in static_offsets
            and st.node.spec.dtype == expected_dtype
            and _sym_product(sym_shapes[cur]) == SymDim(None, expected_len)
        ):
            return cur
        if st.node.op in ("broadcast", "reshape") and len(st.inputs) == 1:
            cur = _unwrap_identity_add(plan, st.inputs[0])
            continue
        break
    return None


def _match_optional_gemm_bias(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    gemm_step: int,
    width: int,
    consumers_all: dict[int, set[int]],
) -> list[tuple[int | None, int, set[int]]]:
    """Return candidate ``(bias_step | None, z_step, extra_steps)`` for ``gemm [+ bias]``.

    Tries biased ``add(reshape?(gemm), static_bias)`` candidates first, then
    bias-free ``reshape?(gemm)`` candidates so both biased and bias-free layers
    match cleanly.
    """
    gemm_dtype = plan.steps[gemm_step].node.spec.dtype
    out: list[tuple[int | None, int, set[int]]] = []
    cand_g_views: list[tuple[int, set[int]]] = [(gemm_step, set())]
    for c_r in sorted(consumers_all[gemm_step]):
        if plan.steps[c_r].node.op == "reshape" and len(plan.steps[c_r].inputs) == 1:
            cand_g_views.append((c_r, {c_r}))

    for g_v, g_v_steps in cand_g_views:
        for c in sorted(consumers_all[g_v]):
            st = plan.steps[c]
            if (
                st.node.op == "add"
                and len(st.inputs) == 2
                and tuple(st.node.attrs["coefficients"]) == ((1, 1), (1, 1))
            ):
                other = st.inputs[1] if st.inputs[0] == g_v else st.inputs[0]
                b_s = _unwrap_static_1d_dtype(
                    plan, sym_shapes, static_offsets, other, width, gemm_dtype
                )
                if b_s is not None:
                    vsteps: set[int] = set(g_v_steps) | {c}
                    if plan.steps[other].virtual:
                        vsteps.add(other)
                    out.append((b_s, c, vsteps))

    for g_v, g_v_steps in cand_g_views:
        out.append((None, g_v, set(g_v_steps)))
    return out


def _match_fwd_silu(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
    target_y: int,
) -> tuple[int | None, set[int]] | None:
    """Match ``z = gemm [+ b]; y = z * (1 / (1 + exp(-clip?(z))))`` ending at ``target_y``."""
    for bias_step, z_step, z_extra in _match_optional_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    ):
        for z_eff, c_steps in _find_clip_candidates(
            plan, uniform_constants, z_step, consumers_all
        ):
            for c_neg in sorted(consumers_all[z_eff]):
                if _unwrap_neg(plan, uniform_constants, c_neg) != z_eff:
                    continue
                for c_exp in sorted(consumers_all[c_neg]):
                    if plan.steps[c_exp].node.op != "exp":
                        continue
                    for c_den in sorted(consumers_all[c_exp]):
                        st_den = plan.steps[c_den]
                        if not (
                            st_den.node.op == "add"
                            and len(st_den.inputs) == 2
                            and tuple(st_den.node.attrs["coefficients"])
                            == ((1, 1), (1, 1))
                        ):
                            continue
                        other = (
                            st_den.inputs[1]
                            if st_den.inputs[0] == c_exp
                            else st_den.inputs[0]
                        )
                        if not _is_uniform_value(plan, uniform_constants, other, 1.0):
                            continue
                        for c_sig in sorted(consumers_all[c_den]):
                            st_sig = plan.steps[c_sig]
                            if not (
                                st_sig.node.op == "divide"
                                and len(st_sig.inputs) == 2
                                and st_sig.inputs[1] == c_den
                                and _is_uniform_value(
                                    plan, uniform_constants, st_sig.inputs[0], 1.0
                                )
                            ):
                                continue
                            if target_y in consumers_all[c_sig]:
                                st_y = plan.steps[target_y]
                                if st_y.node.op == "multiply" and set(st_y.inputs) == {
                                    z_step,
                                    c_sig,
                                }:
                                    steps_set = (
                                        {
                                            gemm_step,
                                            z_step,
                                            c_neg,
                                            c_exp,
                                            c_den,
                                            c_sig,
                                            target_y,
                                        }
                                        | z_extra
                                        | c_steps
                                    )
                                    return bias_step, steps_set
    return None


def _match_fwd_tanh(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
    target_y: int,
) -> tuple[int | None, set[int]] | None:
    """Match ``z = gemm [+ b]; y = tanh(z)`` ending at ``target_y``."""
    st_y = plan.steps[target_y]
    if st_y.node.op != "tanh" or len(st_y.inputs) != 1:
        return None
    for bias_step, z_step, z_extra in _match_optional_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    ):
        if st_y.inputs[0] == z_step:
            return bias_step, {gemm_step, z_step, target_y} | z_extra
    return None


def _match_fwd_sigmoid(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
    target_y: int,
) -> tuple[int | None, set[int]] | None:
    """Match ``z = gemm [+ b]; y = 1 / (1 + exp(-clip?(z)))`` (including folded ``-g - b``)."""
    # Path 1: standard z = gemm [+ b] -> -clip?(z) -> exp -> 1 + exp -> 1 / den.
    for bias_step, z_step, z_extra in _match_optional_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    ):
        for z_eff, c_steps in _find_clip_candidates(
            plan, uniform_constants, z_step, consumers_all
        ):
            for c_neg in sorted(consumers_all[z_eff]):
                if _unwrap_neg(plan, uniform_constants, c_neg) != z_eff:
                    continue
                for c_exp in sorted(consumers_all[c_neg]):
                    if plan.steps[c_exp].node.op != "exp":
                        continue
                    for c_den in sorted(consumers_all[c_exp]):
                        st_den = plan.steps[c_den]
                        if not (
                            st_den.node.op == "add"
                            and len(st_den.inputs) == 2
                            and tuple(st_den.node.attrs["coefficients"])
                            == ((1, 1), (1, 1))
                        ):
                            continue
                        other = (
                            st_den.inputs[1]
                            if st_den.inputs[0] == c_exp
                            else st_den.inputs[0]
                        )
                        if not _is_uniform_value(plan, uniform_constants, other, 1.0):
                            continue
                        if target_y in consumers_all[c_den]:
                            st_y = plan.steps[target_y]
                            if (
                                st_y.node.op == "divide"
                                and len(st_y.inputs) == 2
                                and st_y.inputs[1] == c_den
                                and _is_uniform_value(
                                    plan, uniform_constants, st_y.inputs[0], 1.0
                                )
                            ):
                                return (
                                    bias_step,
                                    {
                                        gemm_step,
                                        z_step,
                                        c_neg,
                                        c_exp,
                                        c_den,
                                        target_y,
                                    }
                                    | z_extra
                                    | c_steps,
                                )

    # Path 2: ALG003 folded -(gemm + b) -> add(g_v, b, ((-1, 1), (-1, 1))).
    cand_g_views: list[tuple[int, set[int]]] = [(gemm_step, set())]
    for c_r in sorted(consumers_all[gemm_step]):
        if plan.steps[c_r].node.op == "reshape" and len(plan.steps[c_r].inputs) == 1:
            cand_g_views.append((c_r, {c_r}))
    for g_v, g_v_steps in cand_g_views:
        for c_neg in sorted(consumers_all[g_v]):
            st_n = plan.steps[c_neg]
            if not (
                st_n.node.op == "add"
                and len(st_n.inputs) == 2
                and tuple(st_n.node.attrs["coefficients"]) == ((-1, 1), (-1, 1))
            ):
                continue
            other = st_n.inputs[1] if st_n.inputs[0] == g_v else st_n.inputs[0]
            b_s = _unwrap_static_1d_dtype(
                plan,
                sym_shapes,
                static_offsets,
                other,
                h_width,
                plan.steps[gemm_step].node.spec.dtype,
            )
            if b_s is None:
                continue
            extra = set(g_v_steps) | {c_neg}
            if plan.steps[other].virtual:
                extra.add(other)
            for neg_eff, c_steps in _find_clip_candidates(
                plan, uniform_constants, c_neg, consumers_all
            ):
                for c_exp in sorted(consumers_all[neg_eff]):
                    if plan.steps[c_exp].node.op != "exp":
                        continue
                    for c_den in sorted(consumers_all[c_exp]):
                        st_den = plan.steps[c_den]
                        if not (
                            st_den.node.op == "add"
                            and len(st_den.inputs) == 2
                            and tuple(st_den.node.attrs["coefficients"])
                            == ((1, 1), (1, 1))
                        ):
                            continue
                        oth_d = (
                            st_den.inputs[1]
                            if st_den.inputs[0] == c_exp
                            else st_den.inputs[0]
                        )
                        if not _is_uniform_value(plan, uniform_constants, oth_d, 1.0):
                            continue
                        if target_y in consumers_all[c_den]:
                            st_y = plan.steps[target_y]
                            if (
                                st_y.node.op == "divide"
                                and len(st_y.inputs) == 2
                                and st_y.inputs[1] == c_den
                                and _is_uniform_value(
                                    plan, uniform_constants, st_y.inputs[0], 1.0
                                )
                            ):
                                return (
                                    b_s,
                                    {gemm_step, c_neg, c_exp, c_den, target_y}
                                    | extra
                                    | c_steps,
                                )
    return None


def _match_fwd_relu(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
    target_y: int,
) -> tuple[int | None, str, set[int]] | None:
    """Match ``z = gemm [+ b]; y = max(z, 0)`` in canonical ``where(cmp, ...)`` form."""
    st_w = plan.steps[target_y]
    if st_w.node.op != "where" or len(st_w.inputs) != 3:
        return None
    c_cmp, t_br, f_br = st_w.inputs
    st_cmp = plan.steps[c_cmp]
    cmp_op = st_cmp.node.op
    if (
        cmp_op not in ("greater", "greater_equal", "less", "less_equal")
        or len(st_cmp.inputs) != 2
    ):
        return None

    for bias_step, z_step, z_extra in _match_optional_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    ):
        i0, i1 = st_cmp.inputs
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

        if t_br == z_step and _is_uniform_value(plan, uniform_constants, f_br, 0.0):
            if rel == "gt":
                return (
                    bias_step,
                    "relu",
                    {gemm_step, z_step, c_cmp, target_y} | z_extra,
                )
            if rel == "ge":
                return (
                    bias_step,
                    "relu_ge",
                    {gemm_step, z_step, c_cmp, target_y} | z_extra,
                )
        elif f_br == z_step and _is_uniform_value(plan, uniform_constants, t_br, 0.0):
            if rel == "lt":
                return (
                    bias_step,
                    "relu_ge",
                    {gemm_step, z_step, c_cmp, target_y} | z_extra,
                )
            if rel == "le":
                return (
                    bias_step,
                    "relu",
                    {gemm_step, z_step, c_cmp, target_y} | z_extra,
                )
    return None


def _match_softplus_core(
    plan: typing.Any,
    uniform_constants: dict[int, typing.Any],
    z_step: int,
    cand_log: int,
) -> set[int] | None:
    """Verify ``cand_log`` is ``log1p(exp(z))`` or ``log(1 + exp(z))``."""
    st_l = plan.steps[cand_log]
    if st_l.node.op == "log1p" and len(st_l.inputs) == 1:
        exp_s = st_l.inputs[0]
        if plan.steps[exp_s].node.op == "exp" and plan.steps[exp_s].inputs == (z_step,):
            return {exp_s, cand_log}
        return None
    if st_l.node.op == "log" and len(st_l.inputs) == 1:
        add_s = st_l.inputs[0]
        st_a = plan.steps[add_s]
        if (
            st_a.node.op == "add"
            and len(st_a.inputs) == 2
            and tuple(st_a.node.attrs["coefficients"]) == ((1, 1), (1, 1))
        ):
            for e_cand, one_cand in (
                (st_a.inputs[0], st_a.inputs[1]),
                (st_a.inputs[1], st_a.inputs[0]),
            ):
                if (
                    _is_uniform_value(plan, uniform_constants, one_cand, 1.0)
                    and plan.steps[e_cand].node.op == "exp"
                    and plan.steps[e_cand].inputs == (z_step,)
                ):
                    return {e_cand, add_s, cand_log}
    return None


def _match_fwd_softplus(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    gemm_step: int,
    h_width: int,
    consumers_all: dict[int, set[int]],
    target_y: int,
) -> tuple[int | None, set[int]] | None:
    """Match ``softplus(z)`` as ``log(1+exp(z))``, ``log1p(exp(z))``, or threshold-clamped ``where``."""
    st_y = plan.steps[target_y]
    for bias_step, z_step, z_extra in _match_optional_gemm_bias(
        plan, sym_shapes, static_offsets, gemm_step, h_width, consumers_all
    ):
        # Unclamped softplus: log1p(exp(z)) or log(1 + exp(z))
        core = _match_softplus_core(plan, uniform_constants, z_step, target_y)
        if core is not None:
            return bias_step, {gemm_step, z_step} | z_extra | core

        # Threshold-clamped softplus: where(z > thr, z, log(1+exp(z))) for thr >= 15.0
        if st_y.node.op == "where" and len(st_y.inputs) == 3:
            c_cmp, t_br, f_br = st_y.inputs
            st_cmp = plan.steps[c_cmp]
            cmp_op = st_cmp.node.op
            if (
                cmp_op not in ("greater", "greater_equal", "less", "less_equal")
                or len(st_cmp.inputs) != 2
            ):
                continue
            i0, i1 = st_cmp.inputs
            thr: float | None = None
            is_gt = False
            if i0 == z_step:
                thr = _get_uniform_float(plan, uniform_constants, i1)
                is_gt = cmp_op in ("greater", "greater_equal")
            elif i1 == z_step:
                thr = _get_uniform_float(plan, uniform_constants, i0)
                is_gt = cmp_op in ("less", "less_equal")
            if thr is None or thr < 15.0:
                continue
            if is_gt and t_br == z_step:
                core_f = _match_softplus_core(plan, uniform_constants, z_step, f_br)
                if core_f is not None:
                    return (
                        bias_step,
                        {gemm_step, z_step, c_cmp, target_y} | z_extra | core_f,
                    )
            elif (not is_gt) and f_br == z_step:
                core_t = _match_softplus_core(plan, uniform_constants, z_step, t_br)
                if core_t is not None:
                    return (
                        bias_step,
                        {gemm_step, z_step, c_cmp, target_y} | z_extra | core_t,
                    )
    return None


def match_fused_fp32_forward_mlp_chain(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    gemm_steps: frozenset[int],
    row_dot_info: dict[int, tuple[int, int, int, float]],
    static_offsets: dict[int, int],
    uniform_constants: dict[int, typing.Any],
    output_step_set: set[int],
    csr_absorbed: frozenset[int],
    is_dynamic_step: list[bool],
    *,
    row_sym: str = "N",
    max_hidden: int = 512,
    max_d_in: int = 512,
    max_layers: int = 6,
) -> FusedFp32ForwardMlpMatch | None:
    """Match a pure-forward FP32 MLP chain (>= 2 activated hidden layers) with arbitrary ``d_out >= 1``.

    Intentionally requires at least 2 activated hidden layers so single-hidden-layer
    2-GEMM blocks (``X @ W1 -> act -> @ W2``) continue to route to the 2-GEMM
    Tensor Core / SIMT TileCrossGemm pass.
    """
    # Include every unabsorbed FP32/FP64 direct-NN static-weight einsum on row_sym,
    # even below the cuBLAS MAC threshold (e.g. 32x10 heads or 20x48 layers),
    # so small/pyramid pure-forward MLPs fuse completely into one SMEM kernel.
    cand_gemm_steps: set[int] = set(gemm_steps)
    for idx_g, st_g in enumerate(plan.steps):
        if (
            idx_g not in csr_absorbed
            and not st_g.virtual
            and st_g.node.op == "einsum"
            and str(st_g.gemm) == "direct-NN"
            and st_g.node.spec.dtype in ("float32", "float64")
        ):
            cand_gemm_steps.add(idx_g)
    if len(cand_gemm_steps) < 2:
        return None

    consumers_all: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if i in csr_absorbed:
            continue
        for ch in st.inputs:
            consumers_all[ch].add(i)

    def _squeeze_to_2d(sh: tuple[SymDim, ...]) -> tuple[SymDim, SymDim] | None:
        if len(sh) == 2:
            return sh[0], sh[1]
        nu = tuple(d for d in sh if not (d.is_static and d.factor == 1))
        if len(nu) == 2:
            return nu[0], nu[1]
        # Handle 3D singleton-width outputs such as (row_sym, 1, 1) -> (row_sym, 1).
        if (
            len(nu) == 1
            and nu[0] == SymDim(row_sym, 1)
            and len(sh) >= 2
            and all(d.is_static and d.factor == 1 for d in sh[1:])
        ):
            return sh[0], SymDim(None, 1)
        return None

    def _parse_fwd_gemm(g_step: int) -> tuple[int, int, int, int] | None:
        if g_step not in cand_gemm_steps:
            return None
        st = plan.steps[g_step]
        dt = st.node.spec.dtype
        if dt not in ("float32", "float64"):
            return None
        if Fraction(*st.node.attrs["coefficient"]) != Fraction(1, 1):
            return None
        if str(st.gemm) != "direct-NN":
            return None
        if gemm_contract(st.node) is None:
            return None
        a_s, w_s = st.inputs[0], st.inputs[1]
        if w_s not in static_offsets or plan.steps[w_s].node.spec.dtype != dt:
            return None
        if plan.steps[a_s].node.spec.dtype != dt:
            return None
        a_2d = _squeeze_to_2d(sym_shapes[a_s])
        c_2d = _squeeze_to_2d(sym_shapes[g_step])
        if (
            a_2d is None
            or c_2d is None
            or a_2d[0] != SymDim(row_sym, 1)
            or c_2d[0] != SymDim(row_sym, 1)
            or not a_2d[1].is_static
            or not c_2d[1].is_static
        ):
            return None
        return a_s, w_s, int(a_2d[1].factor), int(c_2d[1].factor)

    def _gemm_from_z(z_cand: int) -> int | None:
        u = _unwrap_identity_add(plan, z_cand)
        if u in cand_gemm_steps:
            return u
        st_cz = plan.steps[z_cand]
        if st_cz.node.op == "add" and len(st_cz.inputs) == 2:
            for ch in st_cz.inputs:
                ch_u = _unwrap_identity_add(plan, ch)
                if ch_u in cand_gemm_steps:
                    return ch_u
        return None

    def _find_gemm_for_fwd_act(y_cand: int) -> int | None:
        st_y = plan.steps[y_cand]
        op = st_y.node.op
        if op == "multiply" and len(st_y.inputs) == 2:
            for cand_z in st_y.inputs:
                g = _gemm_from_z(cand_z)
                if g is not None:
                    return g
            return None
        if op == "tanh" and len(st_y.inputs) == 1:
            return _gemm_from_z(st_y.inputs[0])
        if op == "log1p" and len(st_y.inputs) == 1:
            st_e = plan.steps[st_y.inputs[0]]
            if st_e.node.op == "exp" and len(st_e.inputs) == 1:
                return _gemm_from_z(st_e.inputs[0])
            return None
        if op == "log" and len(st_y.inputs) == 1:
            st_a = plan.steps[st_y.inputs[0]]
            if st_a.node.op == "add" and len(st_a.inputs) == 2:
                for ch in st_a.inputs:
                    st_e = plan.steps[ch]
                    if st_e.node.op == "exp" and len(st_e.inputs) == 1:
                        g = _gemm_from_z(st_e.inputs[0])
                        if g is not None:
                            return g
            return None
        if op == "where" and len(st_y.inputs) == 3:
            for branch in (st_y.inputs[1], st_y.inputs[2]):
                g = _gemm_from_z(branch)
                if g is not None:
                    return g
            return None
        if op == "divide" and len(st_y.inputs) == 2:
            den_st = plan.steps[st_y.inputs[1]]
            if den_st.node.op == "add" and len(den_st.inputs) == 2:
                for ch in den_st.inputs:
                    if (
                        plan.steps[ch].node.op == "exp"
                        and len(plan.steps[ch].inputs) == 1
                    ):
                        neg_s = plan.steps[ch].inputs[0]
                        cur_neg = neg_s
                        for _ in range(3):
                            g = _gemm_from_z(cur_neg)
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
                            g = _gemm_from_z(cur_z)
                            if g is not None:
                                return g
                            st_c = plan.steps[cur_z]
                            if st_c.node.op == "where" and len(st_c.inputs) == 3:
                                cur_z = st_c.inputs[2]
                                continue
                            break
        return None

    _FWD_ACT_OPS = frozenset(("multiply", "tanh", "divide", "where", "log", "log1p"))

    def _match_one_hidden_layer(
        cur_h: int,
    ) -> tuple[FusedForwardMlpLayer, int, set[int]] | None:
        cur_extra: set[int] = set()
        h_node = cur_h
        while (
            plan.steps[h_node].node.op == "reshape"
            and len(plan.steps[h_node].inputs) == 1
        ):
            cur_extra.add(h_node)
            h_node = plan.steps[h_node].inputs[0]
        st_h = plan.steps[h_node]

        cand_pairs: list[tuple[bool, int, int | None]] = []
        if (
            st_h.node.op == "add"
            and len(st_h.inputs) == 2
            and tuple(st_h.node.attrs["coefficients"]) == ((1, 1), (1, 1))
        ):
            i0, i1 = st_h.inputs
            if plan.steps[i1].node.op in _FWD_ACT_OPS:
                cand_pairs.append((True, i1, i0))
            if plan.steps[i0].node.op in _FWD_ACT_OPS:
                cand_pairs.append((True, i0, i1))
        else:
            cand_pairs.append((False, h_node, None))

        for has_res, y_cand, res_src in cand_pairs:
            y_op = plan.steps[y_cand].node.op
            if y_op not in _FWD_ACT_OPS:
                continue
            g_found = _find_gemm_for_fwd_act(y_cand)
            if g_found is None:
                continue
            gp = _parse_fwd_gemm(g_found)
            if gp is None:
                continue
            a_s, w_s, k_in, n_out = gp
            if has_res:
                if k_in != n_out or res_src is None:
                    continue
                if _unwrap_identity_add(plan, res_src) != _unwrap_identity_add(
                    plan, a_s
                ):
                    continue

            bias_s: int | None = None
            act_name: str | None = None
            f_steps: set[int] | None = None

            if y_op == "multiply":
                m = _match_fwd_silu(
                    plan,
                    sym_shapes,
                    static_offsets,
                    uniform_constants,
                    g_found,
                    n_out,
                    consumers_all,
                    y_cand,
                )
                if m is not None:
                    bias_s, f_steps = m
                    act_name = "silu"
            elif y_op == "tanh":
                m = _match_fwd_tanh(
                    plan,
                    sym_shapes,
                    static_offsets,
                    g_found,
                    n_out,
                    consumers_all,
                    y_cand,
                )
                if m is not None:
                    bias_s, f_steps = m
                    act_name = "tanh"
            elif y_op == "divide":
                m = _match_fwd_sigmoid(
                    plan,
                    sym_shapes,
                    static_offsets,
                    uniform_constants,
                    g_found,
                    n_out,
                    consumers_all,
                    y_cand,
                )
                if m is not None:
                    bias_s, f_steps = m
                    act_name = "sigmoid"
            elif y_op in ("log", "log1p"):
                m = _match_fwd_softplus(
                    plan,
                    sym_shapes,
                    static_offsets,
                    uniform_constants,
                    g_found,
                    n_out,
                    consumers_all,
                    y_cand,
                )
                if m is not None:
                    bias_s, f_steps = m
                    act_name = "softplus"
            elif y_op == "where":
                m_sp = _match_fwd_softplus(
                    plan,
                    sym_shapes,
                    static_offsets,
                    uniform_constants,
                    g_found,
                    n_out,
                    consumers_all,
                    y_cand,
                )
                if m_sp is not None:
                    bias_s, f_steps = m_sp
                    act_name = "softplus"
                else:
                    m_rl = _match_fwd_relu(
                        plan,
                        sym_shapes,
                        static_offsets,
                        uniform_constants,
                        g_found,
                        n_out,
                        consumers_all,
                        y_cand,
                    )
                    if m_rl is not None:
                        bias_s, act_name, f_steps = m_rl

            if act_name is not None and f_steps is not None:
                all_s = set(f_steps) | cur_extra
                if has_res:
                    all_s.add(h_node)
                layer = FusedForwardMlpLayer(
                    gemm_step=g_found,
                    weight_step=w_s,
                    bias_step=bias_s,
                    in_width=k_in,
                    out_width=n_out,
                    has_residual=has_res,
                    activation=act_name,
                )
                return layer, a_s, all_s
        return None

    def _walk_hidden_chain(
        start_h: int,
    ) -> tuple[list[FusedForwardMlpLayer], int, set[int]]:
        layers_rev: list[FusedForwardMlpLayer] = []
        steps_acc: set[int] = set()
        cur = start_h
        while len(layers_rev) < max_layers:
            matched = _match_one_hidden_layer(cur)
            if matched is None:
                break
            layer, prev_h, l_steps = matched
            layers_rev.append(layer)
            steps_acc.update(l_steps)
            cur = prev_h
        return list(reversed(layers_rev)), cur, steps_acc

    def _walk_linear_epilogue(
        start_step: int, width: int
    ) -> tuple[int, int | None, set[int]]:
        """Walk optional trailing ``+ static_bias`` and ``cast(float64)`` from a head step."""
        cur = start_step
        b_step: int | None = None
        ep_steps: set[int] = {start_step}
        last_mat = (start_step, None, {start_step})
        for _ in range(4):
            if cur in output_step_set:
                return cur, b_step, ep_steps
            cons = sorted(consumers_all[cur])
            if len(cons) != 1:
                break
            nxt = cons[0]
            st_n = plan.steps[nxt]
            if (
                b_step is None
                and st_n.node.op == "add"
                and len(st_n.inputs) == 2
                and tuple(st_n.node.attrs["coefficients"]) == ((1, 1), (1, 1))
                and st_n.node.spec.dtype == plan.steps[cur].node.spec.dtype
                and cur in st_n.inputs
            ):
                other = st_n.inputs[1] if st_n.inputs[0] == cur else st_n.inputs[0]
                b_cand = _unwrap_static_1d_dtype(
                    plan,
                    sym_shapes,
                    static_offsets,
                    other,
                    width,
                    st_n.node.spec.dtype,
                )
                if b_cand is not None:
                    b_step = b_cand
                    ep_steps.add(nxt)
                    if plan.steps[other].virtual:
                        ep_steps.add(other)
                    cur = nxt
                    if not st_n.virtual and is_dynamic_step[cur]:
                        last_mat = (cur, b_step, set(ep_steps))
                    continue
            if (
                st_n.node.op == "reshape"
                and len(st_n.inputs) == 1
                and _sym_product(sym_shapes[nxt]) == SymDim(row_sym, width)
            ):
                ep_steps.add(nxt)
                cur = nxt
                if not st_n.virtual and is_dynamic_step[cur]:
                    last_mat = (cur, b_step, set(ep_steps))
                continue
            if (
                st_n.node.op == "cast"
                and len(st_n.inputs) == 1
                and st_n.node.spec.dtype in ("float32", "float64")
            ):
                ep_steps.add(nxt)
                cur = nxt
                if not st_n.virtual and is_dynamic_step[cur]:
                    last_mat = (cur, b_step, set(ep_steps))
                continue
            break
        if not plan.steps[cur].virtual and is_dynamic_step[cur]:
            return cur, b_step, ep_steps
        return last_mat

    def _finalize_candidate(
        layers: list[FusedForwardMlpLayer],
        raw_x_step: int,
        out_step: int,
        raw_absorbed: set[int],
    ) -> FusedFp32ForwardMlpMatch | None:
        if len(layers) < 2 or layers[0].has_residual:
            return None

        # Unwrap virtual reshape/stop_gradient views on X to its non-virtual dynamic buffer.
        x_step = raw_x_step
        x_view_steps: set[int] = set()
        while plan.steps[x_step].virtual:
            st_x = plan.steps[x_step]
            if st_x.node.op in ("reshape", "stop_gradient") and len(st_x.inputs) == 1:
                x_view_steps.add(x_step)
                x_step = st_x.inputs[0]
            else:
                return None

        d_in = layers[0].in_width
        d_out = layers[-1].out_width
        compute_dtype = plan.steps[layers[0].weight_step].node.spec.dtype
        if compute_dtype not in ("float32", "float64"):
            return None
        if any(
            plan.steps[ly.weight_step].node.spec.dtype != compute_dtype for ly in layers
        ):
            return None
        eff_max_hidden = (
            min(max_hidden, 256) if compute_dtype == "float64" else max_hidden
        )
        eff_max_d_in = min(max_d_in, 256) if compute_dtype == "float64" else max_d_in
        if not (1 <= d_in <= eff_max_d_in and d_out >= 1):
            return None
        if any(not (1 <= ly.out_width <= eff_max_hidden) for ly in layers[:-1]):
            return None
        if not (
            not plan.steps[x_step].virtual
            and is_dynamic_step[x_step]
            and plan.steps[x_step].node.spec.dtype == compute_dtype
            and _sym_product(sym_shapes[x_step]) == SymDim(row_sym, d_in)
        ):
            return None

        out_dtype = plan.steps[out_step].node.spec.dtype
        if not (
            not plan.steps[out_step].virtual
            and is_dynamic_step[out_step]
            and out_dtype in ("float32", "float64")
            and _sym_product(sym_shapes[out_step]) == SymDim(row_sym, d_out)
        ):
            return None

        # Only absorb virtual X view steps if no external consumer uses them.
        absorbed = {
            s
            for s in raw_absorbed
            if s != x_step and s not in static_offsets and s not in uniform_constants
        }
        for vx in x_view_steps:
            if consumers_all[vx].issubset(absorbed):
                absorbed.add(vx)

        if x_step in absorbed or out_step not in absorbed:
            return None

        # Soundness: no absorbed step may overlap CSR, and no internal step
        # (other than out_step) may leak to graph outputs or external consumers.
        for s in absorbed:
            if s in csr_absorbed:
                return None
            if s == out_step:
                continue
            if s in output_step_set:
                return None
            if not consumers_all[s].issubset(absorbed):
                return None

        first_step = min(absorbed)
        anchor_step = out_step
        if x_step >= first_step or anchor_step != max(absorbed):
            return None

        return FusedFp32ForwardMlpMatch(
            x_step=x_step,
            out_step=out_step,
            out_dtype=out_dtype,
            d_in=d_in,
            d_out=d_out,
            layers=tuple(layers),
            first_step=first_step,
            anchor_step=anchor_step,
            absorbed_steps=frozenset(absorbed),
            hbm_keep_steps=frozenset((x_step, out_step)),
            compute_dtype=compute_dtype,
        )

    candidates: list[FusedFp32ForwardMlpMatch] = []

    # 1. Multi-output linear GEMM head: h_{L-1} @ W_out [+ b_out] (arbitrary d_out >= 1).
    for g_head in sorted(cand_gemm_steps):
        gp = _parse_fwd_gemm(g_head)
        if gp is None:
            continue
        last_h, w_out, k_head, d_out = gp
        hidden_layers, raw_x, hidden_steps = _walk_hidden_chain(last_h)
        if len(hidden_layers) < 2:
            continue
        if hidden_layers[-1].out_width != k_head:
            continue
        out_s, b_out, ep_steps = _walk_linear_epilogue(g_head, d_out)
        head_layer = FusedForwardMlpLayer(
            gemm_step=g_head,
            weight_step=w_out,
            bias_step=b_out,
            in_width=k_head,
            out_width=d_out,
            has_residual=False,
            activation="linear",
        )
        cand = _finalize_candidate(
            [*hidden_layers, head_layer], raw_x, out_s, hidden_steps | ep_steps
        )
        if cand is not None:
            candidates.append(cand)

    # 2. Scalar row_dot head: (row_sym, H) @ (H,) [+ b_out] (d_out == 1).
    for dot_step, (last_h, w_out, h_width, alpha) in sorted(row_dot_info.items()):
        if w_out not in static_offsets or alpha != 1.0:
            continue
        if plan.steps[w_out].node.spec.dtype not in ("float32", "float64"):
            continue
        hidden_layers, raw_x, hidden_steps = _walk_hidden_chain(last_h)
        if len(hidden_layers) < 2:
            continue
        if hidden_layers[-1].out_width != h_width:
            continue
        out_s, b_out, ep_steps = _walk_linear_epilogue(dot_step, 1)
        head_layer = FusedForwardMlpLayer(
            gemm_step=dot_step,
            weight_step=w_out,
            bias_step=b_out,
            in_width=h_width,
            out_width=1,
            has_residual=False,
            activation="linear",
            is_row_dot=True,
        )
        cand = _finalize_candidate(
            [*hidden_layers, head_layer], raw_x, out_s, hidden_steps | ep_steps
        )
        if cand is not None:
            candidates.append(cand)

    # 3. Direct activated-tail MLP (no separate linear head, >= 2 activated layers).
    for idx in range(len(plan.steps)):
        st = plan.steps[idx]
        if st.virtual or not is_dynamic_step[idx]:
            continue
        if idx in csr_absorbed or st.node.spec.dtype not in ("float32", "float64"):
            continue
        tail_steps: set[int] = set()
        act_root = idx
        if st.node.op == "cast" and len(st.inputs) == 1:
            tail_steps.add(idx)
            act_root = st.inputs[0]
        if plan.steps[act_root].node.op not in _FWD_ACT_OPS | {"add", "reshape"}:
            continue
        hidden_layers, raw_x, hidden_steps = _walk_hidden_chain(act_root)
        if len(hidden_layers) < 2:
            continue
        cand = _finalize_candidate(hidden_layers, raw_x, idx, hidden_steps | tail_steps)
        if cand is not None:
            candidates.append(cand)

    if not candidates:
        return None
    # Prefer the most comprehensive match (deepest chain / most absorbed steps).
    return max(candidates, key=lambda c: (len(c.absorbed_steps), len(c.layers)))


def _emit_fwd_act_expr(
    activation: str,
    z_var: str,
    y_var: str,
    indent: str,
    *,
    compute_dtype: str = "float32",
) -> str:
    """Emit inline CUDA FP32/FP64 activation expression ``y_var = act(z_var)``."""
    is_f64 = compute_dtype == "float64"
    ct = "double" if is_f64 else "float"
    zero = "0.0" if is_f64 else "0.0f"
    if activation == "linear":
        return f"{indent}{ct} {y_var} = {z_var};\n"
    if activation == "silu":
        sig_expr = (
            f"1.0 / (1.0 + exp(-{z_var}))"
            if is_f64
            else f"__fdividef(1.0f, 1.0f + __expf(-{z_var}))"
        )
        return (
            f"{indent}const {ct} _sig_{y_var} = {sig_expr};\n"
            f"{indent}{ct} {y_var} = {z_var} * _sig_{y_var};\n"
        )
    if activation == "tanh":
        fn = "tanh" if is_f64 else "tanhf"
        return f"{indent}{ct} {y_var} = {fn}({z_var});\n"
    if activation == "sigmoid":
        sig_expr = (
            f"1.0 / (1.0 + exp(-{z_var}))"
            if is_f64
            else f"__fdividef(1.0f, 1.0f + __expf(-{z_var}))"
        )
        return f"{indent}{ct} {y_var} = {sig_expr};\n"
    if activation == "relu":
        return f"{indent}{ct} {y_var} = ({z_var} > {zero}) ? {z_var} : {zero};\n"
    if activation == "relu_ge":
        return f"{indent}{ct} {y_var} = ({z_var} >= {zero}) ? {z_var} : {zero};\n"
    if activation == "softplus":
        if is_f64:
            # For z > 40.0, log1p(exp(z)) == z to full IEEE FP64 precision.
            return f"{indent}double {y_var} = ({z_var} > 40.0) ? {z_var} : log1p(exp({z_var}));\n"
        # For z > 20.0f, log1p(exp(z)) == z to full IEEE FP32 precision.
        return f"{indent}float {y_var} = ({z_var} > 20.0f) ? {z_var} : log1pf(__expf({z_var}));\n"
    raise ValueError(f"Unsupported pure-forward fused MLP activation: {activation!r}")


def emit_fused_fp32_forward_mlp_kernels(
    match: FusedFp32ForwardMlpMatch,
    *,
    prefix: str,
    static_offsets: dict[int, int],
    dyn_slot_id: dict[int, int],
    n_sym_id: int,
    x_is_lowp: bool = False,
    use_bf16: bool = False,
) -> tuple[str, str]:
    """Emit a single-launch ping-pong SMEM FP32/FP64 pure-forward fused MLP CUDA kernel.

    Returns ``(kernel_def, eval_launch_stmt)``. Requires zero load-time weight
    transposes and zero dynamic scratch buffers.
    """
    is_f64 = match.compute_dtype == "float64"
    ct = "double" if is_f64 else "float"
    fma_fn = "fma" if is_f64 else "fmaf"
    zero_lit = "0.0" if is_f64 else "0.0f"
    elem_bytes = 8 if is_f64 else 4

    d_in = match.d_in
    out_ctype = "double" if match.out_dtype == "float64" else "float"
    kname = f"{prefix}fused_fwd_mlp_{'fp64' if is_f64 else 'fp32'}"

    # Intermediate activations stay in ping-pong SMEM; the final layer writes
    # directly to HBM, so d_out is completely unconstrained by SMEM capacity!
    smem_w = max([d_in] + [ly.out_width for ly in match.layers[:-1]])
    stride = ((smem_w + 3) // 4) * 4 + 1  # Odd stride avoids SMEM bank conflicts.
    # Choose largest TILE_M in (32, 16, 8) whose ping-pong buffers fit <= 40 KiB
    # (safely under the 48 KiB default static SMEM limit on every CUDA arch).
    tile_m = 8
    for cand_m in (32, 16, 8):
        if 2 * cand_m * stride * elem_bytes <= 40960:
            tile_m = cand_m
            break

    if x_is_lowp and not is_f64:
        x_ctype = "__nv_bfloat16" if use_bf16 else "__half"
        x_read = (
            "__bfloat162float(__ldg(x_ptr + (row0 + m) * D_IN + k))"
            if use_bf16
            else "__half2float(__ldg(x_ptr + (row0 + m) * D_IN + k))"
        )
    else:
        x_ctype = ct
        x_read = "__ldg(x_ptr + (row0 + m) * D_IN + k)"

    layer_blocks: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        in_buf = "sm_buf0" if (l_idx % 2 == 0) else "sm_buf1"
        out_buf = "sm_buf1" if (l_idx % 2 == 0) else "sm_buf0"
        is_last = l_idx == len(match.layers) - 1
        k_in = ly.in_width
        n_out = ly.out_width
        w_off = static_offsets[ly.weight_step]
        w_decl = (
            f"    const {ct}* __restrict__ w{l_idx} = "
            f"reinterpret_cast<const {ct}*>(static_arena + {w_off}ULL);"
        )
        b_decl = (
            f"    const {ct}* __restrict__ b{l_idx} = "
            f"reinterpret_cast<const {ct}*>(static_arena + {static_offsets[ly.bias_step]}ULL);"
            if ly.bias_step is not None
            else ""
        )

        if is_last and n_out == 1:
            # Warp-parallel dot reduction across K for scalar-output heads (8 rows/block in parallel).
            b_add = f" + __ldg(b{l_idx})" if ly.bias_step is not None else ""
            act_code = _emit_fwd_act_expr(
                ly.activation, "z", "y", "        ", compute_dtype=match.compute_dtype
            )
            res_code = (
                f"        y += {in_buf}[m * STRIDE];\n" if ly.has_residual else ""
            )
            layer_blocks.append(
                f"  {{ // Layer {l_idx}: ({k_in} -> 1, {ly.activation}, scalar warp-reduce)\n"
                f"{w_decl}\n"
                f"{b_decl}\n"
                f"    const int warp_id = tid >> 5;\n"
                f"    const int lane = tid & 31;\n"
                f"    for (int m = warp_id; m < n_valid; m += 8) {{\n"
                f"      {ct} acc = {zero_lit};\n"
                f"      for (int k = lane; k < {k_in}; k += 32) {{\n"
                f"        acc = {fma_fn}({in_buf}[m * STRIDE + k], __ldg(w{l_idx} + k), acc);\n"
                f"      }}\n"
                f"      #pragma unroll\n"
                f"      for (int off = 16; off > 0; off >>= 1) {{\n"
                f"        acc += __shfl_down_sync(0xffffffffu, acc, off);\n"
                f"      }}\n"
                f"      if (lane == 0) {{\n"
                f"        const {ct} z = acc{b_add};\n"
                f"{act_code}"
                f"{res_code}"
                f"        out_ptr[row0 + m] = static_cast<{out_ctype}>(y);\n"
                f"      }}\n"
                f"    }}\n"
                f"  }}"
            )
            continue

        # Coalesced multi-column tile: consecutive threads read contiguous W[k, col]
        # and reuse each loaded weight across RPT = TILE_M / RG_COUNT rows.
        if n_out <= 32:
            c_lanes = 32
        elif n_out <= 64:
            c_lanes = 64
        elif n_out <= 128:
            c_lanes = 128
        else:
            c_lanes = 256
        rg_count = 256 // c_lanes
        rpt = tile_m // rg_count
        b_init = f"__ldg(b{l_idx} + col)" if ly.bias_step is not None else zero_lit
        act_code = _emit_fwd_act_expr(
            ly.activation, "z", "y", "          ", compute_dtype=match.compute_dtype
        )
        res_code = (
            f"          y += {in_buf}[m * STRIDE + col];\n" if ly.has_residual else ""
        )
        store_code = (
            f"          if (m < n_valid) {{\n"
            f"            out_ptr[(row0 + m) * {n_out}LL + col] = static_cast<{out_ctype}>(y);\n"
            f"          }}\n"
            if is_last
            else f"          {out_buf}[m * STRIDE + col] = y;\n"
        )
        sync_code = "" if is_last else "    __syncthreads();\n"
        layer_blocks.append(
            f"  {{ // Layer {l_idx}: ({k_in} -> {n_out}, {ly.activation}, res={ly.has_residual})\n"
            f"{w_decl}\n"
            f"{b_decl}\n"
            f"    const int rg = tid / {c_lanes};\n"
            f"    const int lane_c = tid & {c_lanes - 1};\n"
            f"    for (int c_base = 0; c_base < {n_out}; c_base += {c_lanes}) {{\n"
            f"      const int col = c_base + lane_c;\n"
            f"      if (col < {n_out}) {{\n"
            f"        const {ct} b_val = {b_init};\n"
            f"        {ct} acc[{rpt}];\n"
            f"        #pragma unroll\n"
            f"        for (int ri = 0; ri < {rpt}; ++ri) acc[ri] = b_val;\n"
            f"        for (int k = 0; k < {k_in}; ++k) {{\n"
            f"          const {ct} w_val = __ldg(w{l_idx} + static_cast<size_t>(k) * {n_out}ULL + col);\n"
            f"          #pragma unroll\n"
            f"          for (int ri = 0; ri < {rpt}; ++ri) {{\n"
            f"            acc[ri] = {fma_fn}({in_buf}[(rg + ri * {rg_count}) * STRIDE + k], w_val, acc[ri]);\n"
            f"          }}\n"
            f"        }}\n"
            f"        #pragma unroll\n"
            f"        for (int ri = 0; ri < {rpt}; ++ri) {{\n"
            f"          const int m = rg + ri * {rg_count};\n"
            f"          const {ct} z = acc[ri];\n"
            f"{act_code}"
            f"{res_code}"
            f"{store_code}"
            f"        }}\n"
            f"      }}\n"
            f"    }}\n"
            f"{sync_code}"
            f"  }}"
        )

    layers_body = "\n".join(layer_blocks)
    kernel_def = f"""
__global__ void __launch_bounds__(256) {kname}(
    const {x_ctype}* __restrict__ x_ptr,
    const uint8_t* __restrict__ static_arena,
    {out_ctype}* __restrict__ out_ptr,
    int64_t n_rows) {{
  constexpr int TILE_M = {tile_m};
  constexpr int D_IN = {d_in};
  constexpr int STRIDE = {stride};
  const int64_t row0 = static_cast<int64_t>(blockIdx.x) * TILE_M;
  const int n_valid = (row0 + TILE_M <= n_rows) ? TILE_M : static_cast<int>(n_rows - row0);
  if (n_valid <= 0) return;
  const int tid = threadIdx.x;
  __shared__ {ct} sm_buf0[TILE_M * STRIDE];
  __shared__ {ct} sm_buf1[TILE_M * STRIDE];
  for (int idx = tid; idx < TILE_M * D_IN; idx += 256) {{
    const int m = idx / D_IN;
    const int k = idx - m * D_IN;
    sm_buf0[m * STRIDE + k] = (m < n_valid) ? ({x_read}) : {zero_lit};
  }}
  __syncthreads();
{layers_body}
}}
"""

    x_slot = dyn_slot_id[match.x_step]
    out_slot = dyn_slot_id[match.out_step]
    eval_launch = f"""  {{
    const int64_t n_rows = ctx->sym_extents[{n_sym_id}];
    if (n_rows > 0) {{
      const int grid_x = static_cast<int>((n_rows + {tile_m - 1}LL) / {tile_m}LL);
      {kname}<<<grid_x, 256, 0, stream>>>(
          reinterpret_cast<const {x_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{x_slot}]),
          ctx->static_arena,
          reinterpret_cast<{out_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}]),
          n_rows);
    }}
  }}"""
    return kernel_def, eval_launch


__all__ = [
    "SUPPORTED_FORWARD_MLP_ACTIVATIONS",
    "FusedForwardMlpLayer",
    "FusedFp32ForwardMlpMatch",
    "emit_fused_fp32_forward_mlp_kernels",
    "match_fused_fp32_forward_mlp_chain",
]
