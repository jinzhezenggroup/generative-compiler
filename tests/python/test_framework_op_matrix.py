"""L1 Systematic Frontend Differential Op-Matrix Test Suite.

Drives declarative ``OpCase`` specifications across:
- ``generative_compiler.array_api`` (``namespace.py`` + ``standard_2025.py``)
- ``generative_compiler.mlip.array_api_trace.ArrayApiTracer``
- ``generative_compiler.torch_fx`` (``lower_fx_to_tensor_ir`` + ``torch.compile``)
- ``generative_compiler.jax_jaxpr`` (``lower_jaxpr_to_tensor_ir`` + ``compile_jax_function``)
"""

from __future__ import annotations

import math
import typing

import numpy as np
import pytest
from framework import (
    InputSpec,
    OpCase,
    assert_ad_parity,
    run_array_api_case,
    run_jax_jaxpr_case,
    run_torch_fx_case,
)
from generative_compiler.array_api.array import SymbolicArray
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program, execute, optimize

# ---------------------------------------------------------------------------
# 1. Array API & ArrayApiTracer Differential Matrix
# ---------------------------------------------------------------------------

ARRAY_API_CASES: tuple[OpCase, ...] = (
    OpCase(
        name="roll_scalar_axis",
        inputs=(InputSpec("x", (3, 4)),),
        np_ref=lambda x: np.roll(x, 2, axis=1),
        array_api_fn=lambda ns, x: ns.roll(x, 2, axis=1),
    ),
    OpCase(
        name="roll_multi_axis",
        inputs=(InputSpec("x", (3, 4)),),
        np_ref=lambda x: np.roll(x, (-1, 2), axis=(0, 1)),
        array_api_fn=lambda ns, x: ns.roll(x, (-1, 2), axis=(0, 1)),
    ),
    OpCase(
        name="roll_flat",
        inputs=(InputSpec("x", (2, 3)),),
        np_ref=lambda x: np.roll(x, -2),
        array_api_fn=lambda ns, x: ns.roll(x, -2),
    ),
    OpCase(
        name="prod_axis_and_keepdims",
        inputs=(InputSpec("x", (2, 3, 4), kind="positive", low=0.5, high=1.5),),
        np_ref=lambda x: (np.prod(x, axis=1), np.prod(x, axis=(0, 2), keepdims=True)),
        array_api_fn=lambda ns, x: (
            ns.prod(x, axis=1),
            ns.prod(x, axis=(0, 2), keepdims=True),
        ),
    ),
    OpCase(
        name="prod_full",
        inputs=(InputSpec("x", (2, 3), kind="positive", low=0.6, high=1.4),),
        np_ref=lambda x: np.prod(x),
        array_api_fn=lambda ns, x: ns.prod(x),
    ),
    OpCase(
        name="tile_2d",
        inputs=(InputSpec("x", (2, 3)),),
        np_ref=lambda x: np.tile(x, (2, 3)),
        array_api_fn=lambda ns, x: ns.tile(x, (2, 3)),
        tracer_fn=lambda tr, x: tr.tile(x, (2, 3)),
    ),
    OpCase(
        name="tile_expand_rank",
        inputs=(InputSpec("x", (3,)),),
        np_ref=lambda x: np.tile(x, (2, 2)),
        array_api_fn=lambda ns, x: ns.tile(x, (2, 2)),
        tracer_fn=lambda tr, x: tr.tile(x, (2, 2)),
    ),
    OpCase(
        name="repeat_axis",
        inputs=(InputSpec("x", (2, 3)),),
        np_ref=lambda x: np.repeat(x, 2, axis=1),
        array_api_fn=lambda ns, x: ns.repeat(x, 2, axis=1),
    ),
    OpCase(
        name="repeat_flat",
        inputs=(InputSpec("x", (2, 2)),),
        np_ref=lambda x: np.repeat(x, 3),
        array_api_fn=lambda ns, x: ns.repeat(x, 3),
    ),
    OpCase(
        name="eye_and_arange",
        inputs=(InputSpec("x", (3, 4)),),
        np_ref=lambda x: (
            x
            + np.eye(3, 4, k=1, dtype=x.dtype)
            + np.arange(0.0, 4.0, 1.0, dtype=x.dtype)
        ),
        array_api_fn=lambda ns, x: (
            x
            + ns.eye(3, 4, k=1, dtype=x.dtype)
            + ns.arange(0.0, 4.0, 1.0, dtype=x.dtype)
        ),
    ),
    OpCase(
        name="vecdot_and_outer",
        inputs=(
            InputSpec("a", (2, 4)),
            InputSpec("b", (2, 4)),
            InputSpec("u", (3,)),
            InputSpec("v", (4,)),
        ),
        np_ref=lambda a, b, u, v: (np.sum(a * b, axis=-1), np.outer(u, v)),
        array_api_fn=lambda ns, a, b, u, v: (ns.vecdot(a, b, axis=-1), ns.outer(u, v)),
    ),
    OpCase(
        name="diagonal_offsets",
        inputs=(InputSpec("x", (2, 3, 4)),),
        np_ref=lambda x: (
            np.diagonal(x, offset=0, axis1=-2, axis2=-1),
            np.diagonal(x, offset=1, axis1=-2, axis2=-1),
            np.diagonal(x, offset=-1, axis1=-2, axis2=-1),
        ),
        array_api_fn=lambda ns, x: (
            ns.diagonal(x, offset=0),
            ns.diagonal(x, offset=1),
            ns.diagonal(x, offset=-1),
        ),
    ),
    OpCase(
        name="var_std_corrections",
        inputs=(InputSpec("x", (3, 5)),),
        np_ref=lambda x: (
            np.var(x, axis=1, ddof=0),
            np.var(x, axis=1, ddof=1, keepdims=True),
            np.std(x, axis=0, ddof=1),
        ),
        array_api_fn=lambda ns, x: (
            ns.var(x, axis=1, correction=0.0),
            ns.var(x, axis=1, correction=1.0, keepdims=True),
            ns.std(x, axis=0, correction=1.0),
        ),
        tracer_fn=lambda tr, x: (
            tr.var(x, axis=1, correction=0.0),
            tr.var(x, axis=1, correction=1.0, keepdims=True),
            tr.std(x, axis=0, correction=1.0),
        ),
    ),
    OpCase(
        name="clip_min_max_where",
        inputs=(InputSpec("a", (3, 4)), InputSpec("b", (3, 4))),
        np_ref=lambda a, b: (
            np.clip(a, -0.5, 0.75),
            np.minimum(a, b),
            np.maximum(a, b),
            np.where(a > b, a * 2.0, b - 1.0),
        ),
        array_api_fn=lambda ns, a, b: (
            ns.clip(a, -0.5, 0.75),
            ns.minimum(a, b),
            ns.maximum(a, b),
            ns.where(ns.greater(a, b), a * 2.0, b - 1.0),
        ),
        tracer_fn=lambda tr, a, b: (
            tr.clip(a, -0.5, 0.75),
            tr.minimum(a, b),
            tr.maximum(a, b),
            tr.where(tr.greater(a, b), a * 2.0, b - 1.0),
        ),
    ),
    OpCase(
        name="comparisons_and_logic",
        inputs=(InputSpec("a", (3, 4)), InputSpec("b", (3, 4))),
        np_ref=lambda a, b: (
            np.logical_and(a > 0, b <= 0.5),
            np.logical_or(a == b, a < -0.5),
            np.logical_not(a >= b),
            np.logical_xor(a > 0, b > 0),
        ),
        array_api_fn=lambda ns, a, b: (
            ns.logical_and(ns.greater(a, 0.0), ns.less_equal(b, 0.5)),
            ns.logical_or(ns.equal(a, b), ns.less(a, -0.5)),
            ns.logical_not(ns.greater_equal(a, b)),
            ns.logical_xor(ns.greater(a, 0.0), ns.greater(b, 0.0)),
        ),
    ),
    OpCase(
        name="tensordot_matmul_moveaxis_flip",
        inputs=(InputSpec("a", (2, 3, 4)), InputSpec("b", (4, 3, 2))),
        np_ref=lambda a, b: (
            np.tensordot(a, b, axes=([1, 2], [1, 0])),
            np.moveaxis(np.flip(a, axis=2), 0, -1),
        ),
        array_api_fn=lambda ns, a, b: (
            ns.tensordot(a, b, axes=([1, 2], [1, 0])),
            ns.moveaxis(ns.flip(a, axis=2), 0, -1),
        ),
    ),
    OpCase(
        name="transcendentals_and_rounding",
        inputs=(
            InputSpec("x", (3, 4), kind="positive", low=0.25, high=2.5),
            InputSpec("y", (3, 4)),
        ),
        np_ref=lambda x, y: (
            np.arctan2(y, x),
            np.floor(y),
            np.rint(y),
            np.abs(y),
            np.exp(np.tanh(y) * 0.5) + np.log(x) + np.sqrt(x),
        ),
        array_api_fn=lambda ns, x, y: (
            ns.atan2(y, x),
            ns.floor(y),
            ns.round(y),
            ns.abs(y),
            ns.exp(ns.tanh(y) * 0.5) + ns.log(x) + ns.sqrt(x),
        ),
    ),
    OpCase(
        name="tracer_cumsum_pow_mean_astype",
        inputs=(InputSpec("x", (3, 4), kind="positive", low=0.4, high=2.0),),
        np_ref=lambda x: (
            np.cumsum(x, axis=1),
            np.cumsum(x, axis=0, dtype=x.dtype),
            x**2 + x**3 + x**0.5 + x**-1 + x**1.25,
            np.mean(x, axis=1, keepdims=True),
        ),
        tracer_fn=lambda tr, x: (
            tr.cumulative_sum(x, axis=1),
            tr.cumulative_sum(x, axis=0),
            tr.pow(x, 2)
            + tr.pow(x, 3)
            + tr.pow(x, 0.5)
            + tr.pow(x, -1)
            + tr.pow(x, 1.25),
            tr.mean(x, axis=1, keepdims=True),
        ),
    ),
    OpCase(
        name="tracer_take_along_axis_static_and_where_bool",
        inputs=(
            InputSpec("x", (3, 4)),
            InputSpec("m1", (3, 4), kind="bool"),
            InputSpec("m2", (3, 4), kind="bool"),
        ),
        np_ref=lambda x, m1, m2: (
            np.take_along_axis(x, np.array([[2, 0], [3, 1], [1, 2]]), axis=1),
            np.where(m1, m2, np.logical_not(m2)),
        ),
        tracer_fn=lambda tr, x, m1, m2: (
            tr.take_along_axis(
                x, np.array([[2, 0], [3, 1], [1, 2]], dtype=np.int64), axis=1
            ),
            tr.where(m1, m2, tr.logical_not(m2)),
        ),
    ),
)


@pytest.mark.differential
@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("case", ARRAY_API_CASES, ids=lambda c: c.name)
def test_array_api_and_tracer_op_matrix(case: OpCase, dtype: str) -> None:
    if case.array_api_fn is not None:
        run_array_api_case(case, float_dtype=dtype, use_tracer=False)
    if case.tracer_fn is not None:
        run_array_api_case(case, float_dtype=dtype, use_tracer=True)


@pytest.mark.differential
def test_array_api_tracer_deferred_int_and_scatter_max() -> None:
    """Exercise ArrayApiTracer deferred int64 tile/mask/compare/pair-index/scatter_max paths."""
    rng = np.random.default_rng(17)
    tr = ArrayApiTracer()
    tbl = tr.register_input("tbl", (6, 4), dtype="float64")
    pair_tbl = tr.register_input("pair_tbl", (9, 3), dtype="float64")
    idx = tr.register_input("idx", (5,), dtype="int64", value_bound=3)
    idx2 = tr.register_input("idx2", (5,), dtype="int64", value_bound=3)
    vals = tr.register_input("vals", (5, 4), dtype="float64")
    init = tr.register_input("init", (3, 4), dtype="float64")

    with tr.activate():
        # Deferred int64 tile -> take commutes cleanly
        tiled_idx = tr.tile(idx, (2, 1))
        g_tiled = tr.take(tbl, tiled_idx, axis=0)
        # Deferred int64 mask (where(cond, idx, -1) & where(cond, idx, 0)) + _int_compare
        cond_valid = tr.less(idx, 2)
        masked = tr.where(cond_valid, idx, -1)
        is_valid = tr.not_equal(masked, -1)
        is_eq1 = tr.equal(idx, 1)
        clamped = tr.where(is_valid, masked, 0)
        g_clamped = (
            tr.take(tbl, clamped, axis=0) * tr.astype(is_valid, "float64")[:, None]
        )
        # Deferred pair index (idx * 3 + idx2) -> O(E) indexed_select
        pair_idx = idx * 3 + idx2
        g_pair = tr.take(pair_tbl, pair_idx, axis=0)
        # scatter_max
        s_max = tr.scatter_max(init, idx, vals, axis=0)
        # astype float64 <-> float32 & bool
        f32_rt = tr.astype(tr.astype(g_clamped, "float32"), "float64")

    prog = optimize(
        Program(
            {
                "g_tiled": g_tiled.node,
                "g_clamped": g_clamped.node,
                "is_eq1": is_eq1.node,
                "g_pair": g_pair.node,
                "s_max": s_max.node,
                "f32_rt": f32_rt.node,
            }
        )
    )
    tbl_v = rng.normal(size=(6, 4))
    pt_v = rng.normal(size=(9, 3))
    idx_v = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    idx2_v = np.array([2, 0, 1, 2, 1], dtype=np.int64)
    vals_v = rng.normal(size=(5, 4))
    init_v = np.full((3, 4), -10.0, dtype=np.float64)

    res = execute(
        prog,
        {
            **tr.weights,
            "tbl": tbl_v,
            "pair_tbl": pt_v,
            "idx": idx_v,
            "idx2": idx2_v,
            "vals": vals_v,
            "init": init_v,
        },
    )
    np.testing.assert_allclose(res.outputs["g_tiled"], tbl_v[np.tile(idx_v, (2, 1))])
    mask_ref = idx_v < 2
    np.testing.assert_allclose(
        res.outputs["g_clamped"], tbl_v[idx_v] * mask_ref[:, None]
    )
    np.testing.assert_array_equal(res.outputs["is_eq1"], idx_v == 1)
    np.testing.assert_allclose(res.outputs["g_pair"], pt_v[idx_v * 3 + idx2_v])
    ref_smax = init_v.copy()
    for e_i, dst_i in enumerate(idx_v):
        ref_smax[dst_i] = np.maximum(ref_smax[dst_i], vals_v[e_i])
    np.testing.assert_allclose(res.outputs["s_max"], ref_smax)
    np.testing.assert_allclose(
        res.outputs["f32_rt"], tbl_v[idx_v] * mask_ref[:, None], rtol=1e-6, atol=1e-6
    )


# ---------------------------------------------------------------------------
# 2. PyTorch FX Differential Matrix (lower_fx_to_tensor_ir + torch.compile)
# ---------------------------------------------------------------------------


def _torch_cases() -> tuple[OpCase, ...]:
    import torch
    import torch.nn.functional as F

    return (
        OpCase(
            name="torch_activations",
            inputs=(InputSpec("x", (3, 4)),),
            np_ref=lambda x: x,
            torch_fn=lambda x: (
                F.relu(x) + F.silu(x) + torch.sigmoid(x) + torch.tanh(x) + F.softplus(x)
            ),
            check_grad=True,
        ),
        OpCase(
            name="torch_math_and_clamp",
            inputs=(
                InputSpec("x", (3, 4), kind="positive", low=0.3, high=2.5),
                InputSpec("y", (3, 4)),
            ),
            np_ref=lambda x, y: x,
            torch_fn=lambda x, y: (
                torch.rsqrt(x)
                + torch.sqrt(x)
                + torch.log(x)
                + torch.exp(torch.tanh(y) * 0.5)
                + torch.sin(y)
                + torch.cos(y)
                + torch.atan2(y, x)
                + torch.clamp(y, -0.5, 0.75)
                + torch.abs(y)
                + 1.3 * torch.sinh(y * 0.5)
                + 0.7 * torch.cosh(x * 0.5)
                + 1.7 * torch.erf(y * 0.5)
                + 0.6 * torch.erfc(x * 0.5)
            ),
            check_grad=True,
            rtol=1e-5,
            atol=1e-5,
        ),
        OpCase(
            name="torch_floor_round_minmax_where",
            inputs=(InputSpec("a", (3, 4)), InputSpec("b", (3, 4))),
            np_ref=lambda a, b: a,
            torch_fn=lambda a, b: (
                torch.floor(a),
                torch.round(b),
                torch.maximum(a, b),
                torch.minimum(a, b),
                torch.where((a > b) & ~(a < -1.0), a + 1.0, b - 1.0),
            ),
            check_grad=False,
        ),
        OpCase(
            name="torch_reductions_norms_cumsum",
            inputs=(InputSpec("x", (3, 5)), InputSpec("w", (5,)), InputSpec("b", (5,))),
            np_ref=lambda x, w, b: x,
            torch_fn=lambda x, w, b: (
                (
                    (x - x.mean(dim=-1, keepdim=True))
                    * torch.rsqrt(
                        ((x - x.mean(dim=-1, keepdim=True)) ** 2).mean(
                            dim=-1, keepdim=True
                        )
                        + 1e-5
                    )
                )
                * w
                + b
                + torch.cumsum(x, dim=-1) * 0.1
                + torch.log1p(torch.abs(x))
                + torch.asinh(x)
                + torch.logaddexp(x, b)
            ),
            check_grad=True,
        ),
        OpCase(
            name="torch_vector_norm_remainder_tan_pow",
            inputs=(
                InputSpec("x", (3, 4), kind="positive", low=0.4, high=2.0),
                InputSpec("y", (3, 4), kind="unit"),
            ),
            np_ref=lambda x, y: x,
            torch_fn=lambda x, y: (
                torch.linalg.vector_norm(y, ord=2, dim=-1),
                torch.remainder(x, 0.75),
                torch.tan(y * 0.5) + torch.pow(x, 1.5),
            ),
            check_grad=False,
        ),
        OpCase(
            name="torch_views_cat_stack_split_pad_scatter",
            inputs=(InputSpec("x", (2, 4)), InputSpec("y", (2, 4))),
            np_ref=lambda x, y: x,
            torch_fn=lambda x, y: (
                torch.cat([x.reshape(4, -1), y.t().reshape(4, -1)], dim=1),
                torch.stack([x.unsqueeze(0).squeeze(0), y.repeat(2, 1)[:2]], dim=0),
                F.pad(x, (1, 2, 0, 1), value=0.5),
                torch.split(x, 2, dim=1)[0] + torch.split(y, [1, 3], dim=1)[1][:, :2],
            ),
            check_grad=False,
        ),
        OpCase(
            name="torch_linalg_mm_bmm_addmm_linear",
            inputs=(
                InputSpec("a", (3, 4)),
                InputSpec("b", (4, 5)),
                InputSpec("bias", (5,)),
                InputSpec("ba", (2, 3, 4)),
                InputSpec("bb", (2, 4, 2)),
            ),
            np_ref=lambda *args: args[0],
            torch_fn=lambda a, b, bias, ba, bb: (
                torch.addmm(bias, a, b, beta=0.5, alpha=1.5).sum()
                + torch.bmm(ba, bb).sum()
                + F.linear(a, b.t(), bias).sum()
            ),
            check_grad=True,
        ),
        OpCase(
            name="torch_indexing_embedding_gather_scatter",
            inputs=(
                InputSpec("w", (5, 3)),
                InputSpec("x", (6, 3)),
                InputSpec("idx", (6,), kind="int", low=0, high=5, differentiable=False),
            ),
            np_ref=lambda *args: args[0],
            torch_fn=lambda w, x, idx: (
                (
                    F.embedding(idx, w)
                    + torch.index_select(w, 0, idx)
                    + torch.gather(
                        w.unsqueeze(0), 1, idx.view(1, 6, 1).expand(1, 6, 3)
                    ).squeeze(0)
                ).sum()
                + torch.zeros(5, 3, dtype=x.dtype).index_add(0, idx, x).sum()
            ),
            check_grad=True,
        ),
        OpCase(
            name="torch_scatter_reduce_amax_and_index_put",
            inputs=(
                InputSpec("x", (6, 3)),
                InputSpec("idx", (6,), kind="int", low=0, high=4, differentiable=False),
            ),
            np_ref=lambda *args: args[0],
            torch_fn=lambda x, idx: (
                torch.full((4, 3), -10.0, dtype=x.dtype).scatter_reduce(
                    0,
                    idx.unsqueeze(-1).expand_as(x),
                    x,
                    reduce="amax",
                    include_self=True,
                ),
                torch.zeros((4, 3), dtype=x.dtype).index_put(
                    (idx,), x, accumulate=True
                ),
            ),
            check_grad=False,
        ),
        OpCase(
            name="torch_complex_ops",
            inputs=(InputSpec("re", (3, 4)), InputSpec("im", (3, 4))),
            np_ref=lambda re, im: re,
            torch_fn=lambda re, im: (
                torch.view_as_real(
                    torch.complex(re, im).conj() * torch.complex(im, -re)
                ),
                torch.view_as_complex(torch.stack([re, im], dim=-1)).real,
            ),
            check_grad=False,
        ),
    )


@pytest.mark.differential
@pytest.mark.frontend
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_torch_fx_op_matrix(dtype: str) -> None:
    pytest.importorskip("torch")
    for case in _torch_cases():
        run_torch_fx_case(case, float_dtype=dtype, mode="lower_fx")
        if dtype == "float64" and case.check_grad:
            run_torch_fx_case(case, float_dtype=dtype, mode="torch_compile")


# ---------------------------------------------------------------------------
# 3. JAX Jaxpr Differential Matrix (lower_jaxpr_to_tensor_ir + compile_jax_function)
# ---------------------------------------------------------------------------


def _jax_cases() -> tuple[OpCase, ...]:
    import jax
    import jax.numpy as jnp

    return (
        OpCase(
            name="jax_unary_transcendentals",
            inputs=(
                InputSpec("x", (3, 4), kind="positive", low=0.25, high=2.0),
                InputSpec("y", (3, 4), kind="unit"),
            ),
            np_ref=lambda x, y: x,
            jax_fn=lambda x, y: (
                jnp.expm1(y * 0.5)
                + jnp.log1p(x)
                + jnp.tan(y * 0.5)
                + 1.3 * jnp.sinh(y * 0.5)
                + 0.7 * jnp.cosh(x * 0.5)
                + jnp.tanh(y)
                + jax.nn.sigmoid(y)
                + 1.7 * jax.scipy.special.erf(y)
                + 0.6 * jax.scipy.special.erfc(x * 0.5)
                + jnp.cbrt(y)
                + jnp.exp2(y * 0.5)
                + jax.lax.rsqrt(x)
            ),
            rtol=1e-5,
            atol=1e-5,
        ),
        OpCase(
            name="jax_rounding_rem_sign_integer_pow",
            inputs=(
                InputSpec("x", (3, 4), kind="nonzero", low=0.4, high=2.5),
                InputSpec("y", (3, 4), kind="positive", low=0.6, high=2.0),
            ),
            np_ref=lambda x, y: x,
            jax_fn=lambda x, y: (
                jnp.floor(x),
                jnp.round(x),
                jax.lax.rem(x, y),
                jnp.sign(x),
                jnp.isfinite(x),
                jax.lax.integer_pow(y, -2)
                + jax.lax.integer_pow(y, -1)
                + jax.lax.integer_pow(y, 0)
                + jax.lax.integer_pow(y, 2)
                + jax.lax.integer_pow(y, 3),
            ),
        ),
        OpCase(
            name="jax_logic_where_and_one_hot",
            inputs=(
                InputSpec("a", (4, 3)),
                InputSpec("b", (4, 3)),
                InputSpec("c", (4, 3)),
            ),
            np_ref=lambda *args: args[0],
            jax_fn=lambda a, b, c: (
                jnp.logical_and(a > 0, jnp.logical_not(b < -0.5)),
                jnp.logical_or(a < b, jnp.logical_xor(a > 0, c > 0)),
                jnp.where(a > b, a + c, b - c),
            ),
        ),
        OpCase(
            name="jax_reductions_split_flip_pad",
            inputs=(InputSpec("x", (2, 4), kind="positive", low=0.5, high=1.5),),
            np_ref=lambda x: x,
            jax_fn=lambda x: (
                jnp.max(x, axis=1),
                jnp.min(x, axis=0),
                jnp.prod(x, axis=1),
                jnp.flip(x, axis=1),
                jnp.pad(x, ((1, 0), (0, 2)), constant_values=0.25),
                jnp.split(x, 2, axis=1)[1],
            ),
        ),
        OpCase(
            name="jax_dot_general_broadcast_stop_grad_remat",
            inputs=(InputSpec("a", (2, 3, 4)), InputSpec("b", (2, 4, 5))),
            np_ref=lambda a, b: a,
            jax_fn=lambda a, b: (
                jax.lax.dot_general(
                    a, b, dimension_numbers=(((2,), (1,)), ((0,), (0,)))
                )
                + jax.lax.stop_gradient(
                    jax.lax.broadcast_in_dim(
                        a[:, 0, 0], (2, 3, 5), broadcast_dimensions=(0,)
                    )
                )
                + jax.checkpoint(lambda u: jnp.tanh(u).sum())(a)
            ),
        ),
        OpCase(
            name="jax_complex_and_atan2_minmax",
            inputs=(
                InputSpec("a", (3, 4), kind="positive", low=0.3, high=2.0),
                InputSpec("b", (3, 4)),
            ),
            np_ref=lambda a, b: a,
            jax_fn=lambda a, b: (
                jnp.arctan2(b, a) + jnp.maximum(a, b) + jnp.minimum(a, b),
                jnp.real(jnp.conj(a + 1j * b) * (b + 1j * a)),
                jnp.imag(jnp.conj(a + 1j * b) * (b + 1j * a)),
            ),
        ),
    )


@pytest.mark.differential
@pytest.mark.frontend
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_jax_jaxpr_op_matrix(dtype: str) -> None:
    pytest.importorskip("jax")
    for case in _jax_cases():
        run_jax_jaxpr_case(case, float_dtype=dtype, compile_native=False)
    # Also exercise full native CPU compilation on representative cases.
    native_cases = _jax_cases()[:2]
    for case in native_cases:
        if dtype == "float64":
            run_jax_jaxpr_case(case, float_dtype=dtype, compile_native=True)


@pytest.mark.differential
@pytest.mark.frontend
def test_jax_int_array_compare_one_hot_and_multiway_select_n() -> None:
    """Cover JaxprLowerer._lower_int_array_compare (jax.nn.one_hot) and multi-way select_n."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import lower_jaxpr_to_tensor_ir

    def fn(
        a: typing.Any, b: typing.Any, c: typing.Any, k: typing.Any
    ) -> tuple[typing.Any, typing.Any]:
        oh = jax.nn.one_hot(k, 3, dtype=a.dtype)
        sel = jax.lax.select_n(k, a, b, c)
        return oh, sel

    a_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b_np = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    c_np = np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float32)
    k_np = np.array([0, 2, 1, 0], dtype=np.int32)

    tr = ArrayApiTracer()
    sa = tr.register_input("a", (4,), dtype="float32")
    sb = tr.register_input("b", (4,), dtype="float32")
    sc = tr.register_input("c", (4,), dtype="float32")
    sk = tr.register_input("k", (4,), dtype="int64", value_bound=3)
    tr, outs = lower_jaxpr_to_tensor_ir(
        fn,
        (jnp.asarray(a_np), jnp.asarray(b_np), jnp.asarray(c_np), jnp.asarray(k_np)),
        tracer=tr,
        sym_inputs=(sa, sb, sc, sk),
        default_float_dtype="float32",
        nonneg_indices=(sk,),
    )
    prog = optimize(Program({"oh": outs[0].node, "sel": outs[1].node}))
    res = execute(
        prog,
        {**tr.weights, "a": a_np, "b": b_np, "c": c_np, "k": k_np.astype(np.int64)},
    )
    ref_oh, ref_sel = fn(
        jnp.asarray(a_np), jnp.asarray(b_np), jnp.asarray(c_np), jnp.asarray(k_np)
    )
    np.testing.assert_allclose(
        res.outputs["oh"], np.asarray(ref_oh), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        res.outputs["sel"], np.asarray(ref_sel), rtol=1e-5, atol=1e-5
    )


@pytest.mark.differential
def test_array_api_tracer_take_along_axis_and_dtype_conversions() -> None:
    """Cover ArrayApiTracer.take_along_axis (dynamic axis=0/1 & static), asarray, astype."""
    rng = np.random.default_rng(77)
    tr = ArrayApiTracer()
    arr2 = tr.register_input("arr2", (5, 4), dtype="float64")
    arr3 = tr.register_input("arr3", (1, 5, 3), dtype="float64")
    idx0 = tr.register_input("idx0", (4,), dtype="int64", value_bound=5)
    idx1 = tr.register_input("idx1", (1, 3), dtype="int64", value_bound=5)
    nt = tr.register_input("nt", (1, 5), dtype="int64", value_bound=2)
    emb = tr.register_input("emb", (2, 3), dtype="float64")

    with tr.activate():
        # Dynamic axis=0 take_along_axis with tiled trailing dim
        idx0_2d = tr.tile(tr.reshape(idx0, (4, 1)), (1, 4))
        g0 = tr.take_along_axis(arr2, idx0_2d, axis=0)
        assert isinstance(g0, SymbolicArray)
        # Dynamic axis=1 take_along_axis with batch=1 and tiled trailing dim
        idx1_3d = tr.tile(tr.reshape(idx1, (1, 3, 1)), (1, 1, 3))
        g1 = tr.take_along_axis(arr3, idx1_3d, axis=1)
        assert isinstance(g1, SymbolicArray)
        # Dynamic axis=1 take_along_axis on int64 array -> _DeferredIntGather -> emb lookup
        nt_g = tr.take_along_axis(nt, idx1, axis=1)
        emb_g = tr.take(emb, nt_g, axis=0)
        # asarray for complex scalar / array & astype complex/bool/int
        c_scalar = tr.asarray(1.5 - 0.5j, dtype="complex128")
        c_re: typing.Any = tr.real(c_scalar) + tr.imag(c_scalar)
        b_arr: typing.Any = tr.asarray(True, dtype="float64") + tr.asarray(
            False, dtype="float64"
        )

    prog = optimize(
        Program(
            {
                "g0": g0.node,
                "g1": g1.node,
                "emb_g": emb_g.node,
                "c_re": c_re.node,
                "b_arr": b_arr.node,
            }
        )
    )
    arr2_v = rng.normal(size=(5, 4))
    arr3_v = rng.normal(size=(1, 5, 3))
    idx0_v = np.array([2, 0, 4, 1], dtype=np.int64)
    idx1_v = np.array([[1, 3, 0]], dtype=np.int64)
    nt_v = np.array([[0, 1, 0, 1, 0]], dtype=np.int64)
    emb_v = rng.normal(size=(2, 3))
    res = execute(
        prog,
        {
            **tr.weights,
            "arr2": arr2_v,
            "arr3": arr3_v,
            "idx0": idx0_v,
            "idx1": idx1_v,
            "nt": nt_v,
            "emb": emb_v,
        },
    )
    np.testing.assert_allclose(res.outputs["g0"], arr2_v[idx0_v])
    np.testing.assert_allclose(res.outputs["g1"], arr3_v[:, idx1_v[0], :])
    np.testing.assert_allclose(res.outputs["emb_g"], emb_v[nt_v[0][idx1_v]])
    np.testing.assert_allclose(res.outputs["c_re"], 1.0)
    np.testing.assert_allclose(res.outputs["b_arr"], 1.0)


@pytest.mark.differential
@pytest.mark.parametrize("dtype", ("float32", "float64"))
def test_array_api_tracer_erf_and_erfc_accuracy_tails_and_ad(dtype: str) -> None:
    """Directly verify ArrayApiTracer.erf and erfc accuracy, tail non-cancellation, and AD."""
    np_dt = np.float32 if dtype == "float32" else np.float64
    xs = np.array([-5.0, -1.5, -0.25, 0.0, 0.25, 1.5, 5.0, 8.0], dtype=np_dt)
    erf_ref = np.array([math.erf(float(v)) for v in xs], dtype=np_dt)
    erfc_ref = np.array([math.erfc(float(v)) for v in xs], dtype=np_dt)

    tr = ArrayApiTracer()
    sx = tr.register_input("x", xs.shape, dtype=dtype, differentiable=True)
    with tr.activate():
        y_erf = tr.erf(sx)
        y_erfc = tr.erfc(sx)
        loss = tr.sum(tr.add(tr.multiply(1.7, y_erf), tr.multiply(0.6, y_erfc)))

    prog = optimize(
        Program({"erf": y_erf.node, "erfc": y_erfc.node, "loss": loss.node})
    )
    out = execute(prog, {**tr.weights, "x": xs}).outputs
    np.testing.assert_allclose(out["erf"], erf_ref, rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(out["erfc"], erfc_ref, rtol=1e-5, atol=2e-6)
    # Direct positive-tail evaluation avoids catastrophic 1 - erf(x) cancellation.
    if dtype == "float64":
        assert float(out["erfc"][-1]) > 0.0
        np.testing.assert_allclose(out["erfc"][-1], erfc_ref[-1], rtol=0.1, atol=0.0)

        # Verify 1st-order VJP/JVP and 2nd-order HVP (away from x=0 kink) via oracle.
        ad_xs = np.array([-1.4, -0.4, 0.4, 1.4], dtype=np.float64)
        tr_ad = ArrayApiTracer()
        sx_ad = tr_ad.register_input(
            "x", ad_xs.shape, dtype="float64", differentiable=True
        )
        with tr_ad.activate():
            l_ad = tr_ad.sum(
                tr_ad.add(
                    tr_ad.multiply(1.7, tr_ad.erf(sx_ad)),
                    tr_ad.multiply(0.6, tr_ad.erfc(tr_ad.multiply(0.5, sx_ad))),
                )
            )
        prog_ad = optimize(Program({"out": l_ad.node}))
        assert_ad_parity(
            prog_ad,
            {**tr_ad.weights, "x": ad_xs},
            output_name="out",
            diff_inputs=("x",),
            check_vjp=True,
            check_jvp=True,
            check_hvp=True,
            rtol=1e-4,
            atol=1e-5,
        )
