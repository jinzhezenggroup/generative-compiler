"""Hypothesis strategies generating well-typed, finite TensorIR DAGs for compiler fuzzing."""

from __future__ import annotations

import typing
from dataclasses import dataclass

import numpy as np
from generative_compiler.array_api import namespace as xp
from generative_compiler.tensor import Program
from hypothesis import strategies as st

from .oracles import make_generic_input


@dataclass(frozen=True)
class GeneratedProgram:
    """A randomly generated TensorIR program paired with safe finite input feeds."""

    program: Program
    feeds: dict[str, np.ndarray]
    diff_inputs: tuple[str, ...]
    dtype: str
    description: str


@st.composite
def _tensorir_dag_composite(
    draw: st.DrawFn,
    *,
    dtypes: tuple[str, ...] = ("float64",),
    min_ops: int = 2,
    max_ops: int = 6,
    allow_where: bool = False,
    scalar_output: bool = False,
) -> GeneratedProgram:
    """Generate a random bounded, finite, differentiable TensorIR expression DAG.

    All generated operations preserve strict finiteness and smoothness (no division
    by zero, no log/sqrt of non-positive values) so optimizer, backend, and
    finite-difference AD checks never suffer domain singularities.
    """
    dtype = draw(st.sampled_from(dtypes))
    np_dt = np.float32 if dtype == "float32" else np.float64

    d0 = draw(st.integers(min_value=2, max_value=4))
    d1 = draw(st.integers(min_value=2, max_value=4))
    shape = (d0, d1)
    seed = draw(st.integers(min_value=0, max_value=100_000))
    rng = np.random.default_rng(seed)

    x = make_generic_input("x", shape, dtype=dtype, differentiable=True)
    y = make_generic_input("y", shape, dtype=dtype, differentiable=True)
    w = make_generic_input("w", (d1, d1), dtype=dtype, differentiable=True)
    feeds = {
        "x": rng.uniform(0.3, 1.4, size=shape).astype(np_dt),
        "y": rng.uniform(0.3, 1.4, size=shape).astype(np_dt),
        "w": rng.uniform(-0.6, 0.6, size=(d1, d1)).astype(np_dt),
    }

    pool: list[tuple[str, typing.Any]] = [("x", x), ("y", y)]
    ops_desc: list[str] = []
    n_ops = draw(st.integers(min_value=min_ops, max_value=max_ops))

    op_choices = [
        "add",
        "sub",
        "mul",
        "div_safe",
        "sin",
        "cos",
        "tanh",
        "exp_scaled",
        "log_safe",
        "sqrt_safe",
        "pow2",
        "matmul_w",
        "transpose_roundtrip",
        "slice_concat",
        "broadcast_reduce",
    ]
    if allow_where:
        op_choices.append("where_mask")

    for step in range(n_ops):
        op = draw(st.sampled_from(op_choices))
        aname, a = draw(st.sampled_from(pool))
        bname, b = draw(st.sampled_from(pool))
        if op == "add":
            res = a + b
        elif op == "sub":
            res = a - b
        elif op == "mul":
            res = a * b
        elif op == "div_safe":
            # Smooth strictly positive denominator >= 1.0 avoids pole singularities.
            res = a / (b * b + 1.0)
        elif op == "sin":
            res = xp.sin(a)
        elif op == "cos":
            res = xp.cos(a)
        elif op == "tanh":
            res = xp.tanh(a)
        elif op == "exp_scaled":
            res = xp.exp(xp.tanh(a) * 0.5)
        elif op == "log_safe":
            res = xp.log(a * a + 0.5)
        elif op == "sqrt_safe":
            res = xp.sqrt(a * a + 0.25)
        elif op == "pow2":
            # Bound input via tanh so chained powers stay finite for any DAG depth.
            ta = xp.tanh(a)
            res = xp.pow(ta * ta + 0.5, 1.5)
        elif op == "matmul_w":
            res = xp.matmul(a, w)
        elif op == "transpose_roundtrip":
            res = xp.permute_dims(xp.permute_dims(a, (1, 0)), (1, 0))
        elif op == "slice_concat":
            split = d1 // 2
            left = xp.slice(a, ((0, d0), (0, split)))
            right = xp.slice(b, ((0, d0), (split, d1)))
            res = xp.concat((left, right), axis=1)
        elif op == "broadcast_reduce":
            row_mean = xp.mean(a, axis=1, keepdims=True)
            res = a - row_mean
        elif op == "where_mask":
            # Continuous across a == b so tiny FP rounding differences never flip a jump discontinuity.
            cond = xp.greater(a, b)
            res = xp.where(cond, 2.0 * a - b, b)
        else:
            res = a + b
        name = f"v{step}"
        pool.append((name, res))
        ops_desc.append(f"{name}={op}({aname},{bname})")

    final_arr = pool[-1][1]
    if scalar_output:
        final_arr = xp.sum(final_arr)
        ops_desc.append("out=sum")

    prog = Program({"out": final_arr.node})
    return GeneratedProgram(
        program=prog,
        feeds=feeds,
        diff_inputs=("x", "y", "w"),
        dtype=dtype,
        description=f"{dtype}{shape}: " + "; ".join(ops_desc),
    )


def tensorir_dag_strategy(
    *,
    dtypes: tuple[str, ...] = ("float64",),
    min_ops: int = 2,
    max_ops: int = 6,
    allow_where: bool = False,
    scalar_output: bool = False,
) -> st.SearchStrategy[GeneratedProgram]:
    """Generate a random bounded, finite, differentiable TensorIR expression DAG."""
    return typing.cast("typing.Any", _tensorir_dag_composite)(
        dtypes=dtypes,
        min_ops=min_ops,
        max_ops=max_ops,
        allow_where=allow_where,
        scalar_output=scalar_output,
    )
