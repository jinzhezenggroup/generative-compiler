"""Tests for stateless Philox PRNG primitives and checkpointed Scan/While control flow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.array_api import namespace as xp
from generative_compiler.array_api import trace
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
    compile_and_load,
    compile_scan,
    constant,
    divide,
    dot_test,
    execute,
    execute_scan,
    execute_while,
    exp,
    input_tensor,
    jvp_scan,
    multiply,
    prng_normal,
    prng_uniform,
    reduce_sum,
    sin,
    transpose_program,
    vjp_scan,
    vjp_while,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_philox_prng_cross_backend_parity_and_mc_aad(tmp_path: Path) -> None:
    """Verify bit-reproducible Philox PRNG across interpreter, native CPU, Array API, and MC AAD."""
    k_idx = Index("k", IndexSpace("key", "matrix", 2))
    n_idx = Index("n", IndexSpace("samples", "batch", 256))
    key = input_tensor("key", TensorSpec((k_idx,), dtype="int64", role="input"))
    mu = input_tensor(
        "mu", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )
    sigma = input_tensor(
        "sigma", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )

    u = prng_uniform(key, (n_idx,), dtype="float64", counter=0)
    z = prng_normal(key, (n_idx,), dtype="float64", counter=100)
    # Geometric Brownian Motion terminal value S_T = exp(mu + sigma * z) (Monte Carlo AAD!)
    mu_b = broadcast(mu, (n_idx,), ())
    sig_b = broadcast(sigma, (n_idx,), ())
    s_t = exp(add(mu_b, multiply(sig_b, z)))
    from fractions import Fraction

    payoff_mean = add(reduce_sum(s_t, (0,)), coefficients=(Fraction(1, 256),))

    prog = Program({"u": u, "z": z, "payoff": payoff_mean})
    assert Program.from_payload(prog.to_payload()).logical_hash == prog.logical_hash

    feeds = {
        "key": np.array([12345, 67890], dtype=np.int64),
        "mu": np.array(0.05, dtype=np.float64),
        "sigma": np.array(0.20, dtype=np.float64),
    }
    ref = execute(prog, feeds).outputs
    assert np.all((ref["u"] > 0.0) & (ref["u"] < 1.0))
    assert abs(float(np.mean(ref["z"]))) < 0.25
    assert abs(float(np.std(ref["z"])) - 1.0) < 0.25

    # Native CPU must match interpreter to machine precision!
    runner = compile_and_load(prog, backend="cpu", cache_dir=tmp_path)
    try:
        nat = runner.run(feeds)
        np.testing.assert_allclose(nat["u"], ref["u"], atol=1e-15, rtol=1e-15)
        np.testing.assert_allclose(nat["z"], ref["z"], atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(nat["payoff"], ref["payoff"], atol=1e-13, rtol=1e-13)
    finally:
        runner.close()

    # Reparameterized Monte Carlo AAD (Greeks wrt mu and sigma)
    payoff_prog = Program({"payoff": payoff_mean})
    dt = dot_test(
        payoff_prog,
        feeds,
        tangents={"mu": np.array(1.0), "sigma": np.array(0.5)},
        cotangents={"payoff": np.array(1.0)},
        atol=1e-11,
        rtol=1e-11,
    )
    assert dt.passed, dt

    vjp_p = transpose_program(payoff_prog, ("payoff",), inputs=("mu", "sigma"))
    s_name = next(iter(vjp_p.input_map))
    g_mu_nm = next(k for k, v in vjp_p.output_map.items() if v == "mu")
    g_sig_nm = next(k for k, v in vjp_p.output_map.items() if v == "sigma")
    grads = execute(vjp_p.program, {**feeds, s_name: np.array(1.0)}).outputs
    # Exact analytical pathwise derivatives: d/dmu = mean(S_T), d/dsigma = mean(S_T * z)
    s_vals = np.exp(feeds["mu"] + feeds["sigma"] * ref["z"])
    np.testing.assert_allclose(grads[g_mu_nm], np.mean(s_vals), atol=1e-12)
    np.testing.assert_allclose(grads[g_sig_nm], np.mean(s_vals * ref["z"]), atol=1e-12)

    # Array API xp.random extension
    xp_prog = trace(
        lambda k: {
            "u": xp.random.philox_uniform(k, (16,), dtype="float64", counter=0),
            "z": xp.random.philox_normal(k, (16,), dtype="float64", counter=100),
        },
        {"k": TensorSpec((k_idx,), dtype="int64", role="input")},
    )
    xp_out = execute(xp_prog, {"k": feeds["key"]}).outputs
    np.testing.assert_allclose(xp_out["u"], ref["u"][:16], atol=1e-15)
    np.testing.assert_allclose(xp_out["z"], ref["z"][:16], atol=1e-14)


def test_scan_program_native_cpu_and_sqrt_t_checkpointed_vjp(tmp_path: Path) -> None:
    """Verify ScanProgram forward, native CPU execution, JVP, and √T checkpointed VJP."""
    from fractions import Fraction

    d = Index("d", IndexSpace("dim", "matrix", 3))
    c_in = input_tensor(
        "state",
        TensorSpec((d,), dtype="float64", role="parameter", differentiable=True),
    )
    x_in = input_tensor(
        "drive",
        TensorSpec((d,), dtype="float64", role="parameter", differentiable=True),
    )
    alpha = input_tensor(
        "alpha", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )

    # Nonlinear recurrence: state_{t+1} = 0.8 * state_t + alpha * sin(state_t + drive_t)
    alpha_b = broadcast(alpha, (d,), ())
    nl = multiply(alpha_b, sin(add(c_in, x_in)))
    c_next = add(c_in, nl, coefficients=(Fraction(4, 5), 1))
    obs = reduce_sum(multiply(c_next, c_next), (0,))

    body = Program({"state_next": c_next, "obs": obs})
    scan = ScanProgram(
        body=body,
        carry_inputs=("state",),
        carry_outputs=("state_next",),
        xs_inputs=("drive",),
        ys_outputs=("obs",),
        param_inputs=("alpha",),
    )

    T = 25
    rng = np.random.default_rng(2026)
    init_s = rng.normal(size=(3,))
    xs_drive = rng.normal(size=(T, 3))
    alpha_val = np.array(0.35, dtype=np.float64)

    # 1. Interpreter vs native compiled CPU scan
    res_ref = execute_scan(
        scan, {"state": init_s}, {"drive": xs_drive}, {"alpha": alpha_val}
    )
    comp_scan = compile_scan(scan, backend="cpu", cache_dir=str(tmp_path))
    try:
        res_nat = comp_scan(
            {"state": init_s}, {"drive": xs_drive}, {"alpha": alpha_val}
        )
        np.testing.assert_allclose(
            res_nat.final_carry["state"], res_ref.final_carry["state"], atol=1e-12
        )
        np.testing.assert_allclose(res_nat.ys["obs"], res_ref.ys["obs"], atol=1e-12)
    finally:
        comp_scan.close()

    # 2. √T checkpointed VJP vs full-tape VJP vs JVP inner product!
    cot_final = {"state": rng.normal(size=(3,))}
    cot_ys = {"obs": rng.normal(size=(T,))}
    vjp_ckpt = vjp_scan(
        scan,
        {"state": init_s},
        cotangents_final_carry=cot_final,
        xs={"drive": xs_drive},
        cotangents_ys=cot_ys,
        params={"alpha": alpha_val},
        checkpoint_every=None,  # defaults to sqrt(25) = 5 -> only 5 checkpoints!
    )
    vjp_full = vjp_scan(
        scan,
        {"state": init_s},
        cotangents_final_carry=cot_final,
        xs={"drive": xs_drive},
        cotangents_ys=cot_ys,
        params={"alpha": alpha_val},
        checkpoint_every=1,
    )
    vjp_cpu = vjp_scan(
        scan,
        {"state": init_s},
        cotangents_final_carry=cot_final,
        xs={"drive": xs_drive},
        cotangents_ys=cot_ys,
        params={"alpha": alpha_val},
        checkpoint_every=5,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    assert vjp_ckpt.checkpoints_stored == 5
    assert vjp_ckpt.recomputed_steps == 20
    assert vjp_full.checkpoints_stored == 25
    assert vjp_full.recomputed_steps == 0

    for other in (vjp_full, vjp_cpu):
        np.testing.assert_allclose(
            vjp_ckpt.grad_init_carry["state"],
            other.grad_init_carry["state"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            vjp_ckpt.grad_xs["drive"], other.grad_xs["drive"], atol=1e-12
        )
        np.testing.assert_allclose(
            vjp_ckpt.grad_params["alpha"], other.grad_params["alpha"], atol=1e-12
        )

    # 3. Verify adjoint identity <cot, JVP(tan)> == <VJP(cot), tan>
    d_init = rng.normal(size=(3,))
    d_xs = rng.normal(size=(T, 3))
    d_alpha = np.array(0.7, dtype=np.float64)
    _, d_final, d_ys = jvp_scan(
        scan,
        {"state": init_s},
        {"state": d_init},
        {"drive": xs_drive},
        {"drive": d_xs},
        {"alpha": alpha_val},
        {"alpha": d_alpha},
    )
    lhs = float(
        np.sum(cot_final["state"] * d_final["state"])
        + np.sum(cot_ys["obs"] * d_ys["obs"])
    )
    rhs = float(
        np.sum(vjp_ckpt.grad_init_carry["state"] * d_init)
        + np.sum(vjp_ckpt.grad_xs["drive"] * d_xs)
        + np.sum(vjp_ckpt.grad_params["alpha"] * d_alpha)
    )
    np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)


def test_while_loop_program_newton_sqrt_and_vjp(tmp_path: Path) -> None:
    """Verify WhileLoopProgram executes Newton sqrt and differentiates through executed steps."""
    from fractions import Fraction

    x = input_tensor(
        "x", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )
    a = input_tensor(
        "a", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )

    # Condition: (x*x - a)^2 > 1e-24
    diff = add(multiply(x, x), a, coefficients=(1, -1))
    res2 = multiply(diff, diff)
    tol = constant(
        Fraction(1, 10**24), TensorSpec((), dtype="float64", role="constant")
    )
    cond_node = compare("greater", res2, tol)

    # Body: x_next = 0.5 * (x + a / x)
    x_next = add(x, divide(a, x), coefficients=(Fraction(1, 2), Fraction(1, 2)))

    loop = WhileLoopProgram(
        cond=Program({"cond": cond_node}),
        body=Program({"x_next": x_next}),
        carry_inputs=("x",),
        carry_outputs=("x_next",),
        param_inputs=("a",),
        max_steps=32,
    )

    a_val = np.array(7.0, dtype=np.float64)
    x0 = np.array(1.0, dtype=np.float64)
    fwd_cpu = execute_while(
        loop, {"x": x0}, {"a": a_val}, backend="cpu", cache_dir=str(tmp_path)
    )
    assert fwd_cpu.converged
    assert 3 <= fwd_cpu.steps <= 12
    np.testing.assert_allclose(fwd_cpu.final_carry["x"], np.sqrt(7.0), atol=1e-12)

    fwd, vjp_res = vjp_while(
        loop,
        {"x": x0},
        {"x": np.array(1.0, dtype=np.float64)},
        {"a": a_val},
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    assert fwd.converged
    # Exact analytical derivative d(sqrt(a))/da = 1 / (2 * sqrt(a))
    np.testing.assert_allclose(
        vjp_res.grad_params["a"], 1.0 / (2.0 * np.sqrt(7.0)), atol=1e-11
    )
    # Initial guess sensitivity vanishes at the converged fixed point!
    assert abs(float(vjp_res.grad_init_carry["x"])) < 1e-10


def test_scan_shared_output_non_diff_output_and_prng_bounds() -> None:
    """Verify shared carry/ys cotangent accumulation, non-diff scan outputs, and PRNG bounds."""
    import pytest
    from generative_compiler.tensor.prng import philox_uniform

    # 1. ScanProgram where carry_outputs and ys_outputs share an output name + bool output
    c_in = input_tensor(
        "c", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )
    x_in = input_tensor(
        "x", TensorSpec((), dtype="float64", role="parameter", differentiable=True)
    )
    c_next = add(c_in, x_in)
    flag = compare(
        "greater", c_next, constant(0, TensorSpec((), dtype="float64", role="constant"))
    )
    scan = ScanProgram(
        body=Program({"s": c_next, "pos": flag}),
        carry_inputs=("c",),
        carry_outputs=("s",),
        xs_inputs=("x",),
        ys_outputs=("s", "pos"),
    )
    xs_val = np.array([1.0, 2.0, -0.5], dtype=np.float64)
    c0 = np.array(0.5, dtype=np.float64)
    # Loss = final_carry("s") + sum(ys["s"]); dLoss/dc0 = 1 (final) + 3 (all 3 steps) = 4
    vjp_res = vjp_scan(
        scan,
        {"c": c0},
        {"c": np.array(1.0, dtype=np.float64)},
        xs={"x": xs_val},
        cotangents_ys={"s": np.ones(3, dtype=np.float64)},
    )
    np.testing.assert_allclose(vjp_res.grad_init_carry["c"], 4.0, atol=1e-12)
    np.testing.assert_allclose(vjp_res.grad_xs["x"], [4.0, 3.0, 2.0], atol=1e-12)

    fwd_jvp, d_final, d_ys = jvp_scan(
        scan,
        {"c": c0},
        {"c": np.array(1.0, dtype=np.float64)},
        xs={"x": xs_val},
        tangents_xs={"x": np.zeros(3, dtype=np.float64)},
    )
    assert fwd_jvp.ys["pos"].dtype == np.bool_
    np.testing.assert_allclose(d_final["c"], 1.0, atol=1e-12)
    np.testing.assert_allclose(d_ys["s"], [1.0, 1.0, 1.0], atol=1e-12)

    # 2. float32 philox_uniform strictly < 1.0f & counter >= 2**64 rejected
    u32 = philox_uniform(
        np.array([0, 0], dtype=np.int64), (1024,), dtype="float32", counter_offset=0
    )
    assert u32.dtype == np.float32
    assert np.all((u32 >= 0.0) & (u32 < 1.0))
    k_ax = Index("k", IndexSpace("key", "matrix", 2))
    k_in = input_tensor("k", TensorSpec((k_ax,), dtype="int64", role="input"))
    with pytest.raises(ValueError, match="counter"):
        prng_uniform(k_in, (k_ax,), counter=1 << 64)
