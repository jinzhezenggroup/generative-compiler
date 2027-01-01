"""Tests for Tier 2 zero-host-overhead C++17 and CUDA Graph resident Scan/While loops."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    ScanProgram,
    TensorSpec,
    WhileLoopProgram,
    add,
    broadcast,
    compare,
    compile_resident_scan,
    compile_resident_while,
    constant,
    divide,
    execute_scan,
    input_tensor,
    multiply,
    reduce_sum,
    sin,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_tier2_cpu_resident_scan_multi_carry_swap_and_xs_ys(tmp_path: Path) -> None:
    """Verify native C++ resident scan handles simultaneous multi-carry swaps, xs, ys, and params."""
    d = Index("d", IndexSpace("dim", "matrix", 4))
    c0 = input_tensor("c0", TensorSpec((d,), "float64", role="input"))
    c1 = input_tensor("c1", TensorSpec((d,), "float64", role="input"))
    x = input_tensor("x", TensorSpec((d,), "float64", role="input"))
    alpha = input_tensor("alpha", TensorSpec((), "float64", role="input"))

    # Swap carries simultaneously: c0_next = c1 + alpha * sin(x), c1_next = 0.9 * c0
    c0_next = add(c1, multiply(broadcast(alpha, (d,), ()), sin(x)))
    c1_next = add(
        broadcast(constant(0, TensorSpec(dtype="float64", role="constant")), (d,), ()),
        c0,
        coefficients=(0, Fraction(9, 10)),
    )
    obs = reduce_sum(multiply(c0_next, c1_next), (0,))
    scan = ScanProgram(
        body=Program({"c0_next": c0_next, "c1_next": c1_next, "obs": obs}),
        carry_inputs=("c0", "c1"),
        carry_outputs=("c0_next", "c1_next"),
        xs_inputs=("x",),
        ys_outputs=("obs",),
        param_inputs=("alpha",),
    )

    rng = np.random.default_rng(42)
    init_c = {"c0": rng.normal(size=(4,)), "c1": rng.normal(size=(4,))}
    xs_val = {"x": rng.normal(size=(40, 4))}
    params = {"alpha": np.array(0.3)}
    ref = execute_scan(scan, init_c, xs_val, params)

    runner = compile_resident_scan(scan, backend="cpu", cache_dir=str(tmp_path))
    try:
        out = runner(init_c, xs_val, params)
        assert out.steps == 40
        np.testing.assert_allclose(
            out.final_carry["c0"], ref.final_carry["c0"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            out.final_carry["c1"], ref.final_carry["c1"], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(out.ys["obs"], ref.ys["obs"], rtol=1e-12, atol=1e-12)
    finally:
        runner.close()


def test_tier2_cpu_resident_while_convergence_and_max_steps(tmp_path: Path) -> None:
    """Verify native C++ resident while loop converges accurately and respects max_steps."""
    x = input_tensor("x", TensorSpec((), "float64", role="input"))
    a = input_tensor("a", TensorSpec((), "float64", role="input"))
    diff = add(multiply(x, x), a, coefficients=(1, -1))
    res2 = multiply(diff, diff)
    tol = constant(Fraction(1, 10**18), TensorSpec((), "float64", role="constant"))
    cond = compare("greater", res2, tol)
    x_next = add(x, divide(a, x), coefficients=(Fraction(1, 2), Fraction(1, 2)))

    loop = WhileLoopProgram(
        cond=Program({"cond": cond}),
        body=Program({"x_next": x_next}),
        carry_inputs=("x",),
        carry_outputs=("x_next",),
        param_inputs=("a",),
        max_steps=32,
    )
    runner = compile_resident_while(loop, backend="cpu", cache_dir=str(tmp_path))
    try:
        out = runner({"x": np.array(1.0)}, {"a": np.array(17.0)})
        assert out.converged and 3 <= out.steps <= 12
        np.testing.assert_allclose(out.final_carry["x"], np.sqrt(17.0), atol=1e-12)

        # Verify max_steps cap stops cleanly with converged=False
        out_cap = runner({"x": np.array(1.0)}, {"a": np.array(17.0)}, max_steps=2)
        assert not out_cap.converged and out_cap.steps == 2
    finally:
        runner.close()
