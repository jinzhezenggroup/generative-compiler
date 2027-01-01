"""Tests for TensorIR Woodbury projected linear solvers and conditional CUDA GMRES."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    execute,
    input_tensor,
    linearize,
    transpose_program,
)
from generative_compiler.tensor.cuda_gmres import emit_cuda_gmres
from generative_compiler.tensor.implicit_ad import (
    CoupledImplicitSpec,
    compile_implicit_second_order,
    evaluate_implicit_second_order,
)
from generative_compiler.tensor.native_jit import compile_and_load
from generative_compiler.tensor.woodbury import (
    build_woodbury_apply_program,
    build_woodbury_factor_program,
    build_woodbury_solve_program,
    factor_woodbury_operator,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_woodbury_spd_solve_and_factor_apply_parity() -> None:
    rng = np.random.default_rng(101)
    n, r, k = 48, 6, 9
    d = rng.uniform(0.5, 4.0, size=(n,))
    u = rng.standard_normal((n, r)) * 0.4
    b = rng.standard_normal((n, k))

    dense_a = np.diag(d) + u @ u.T
    expected = np.linalg.solve(dense_a, b)

    prog = build_woodbury_solve_program(n, r, k, symmetric_unit_coupling=True)
    actual = execute(prog, {"D": d, "U": u, "B": b}).outputs["X"]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    # Split factor + apply must match end-to-end solve across distinct RHS batches.
    fac_prog = build_woodbury_factor_program(n, r, symmetric_unit_coupling=True)
    app_prog = build_woodbury_apply_program(n, r, k, symmetric_unit_coupling=True)
    fac_out = execute(fac_prog, {"D": d, "U": u}).outputs
    actual_split = execute(
        app_prog,
        {"D": d, "U": u, "L": fac_out["L"], "d_inv_U": fac_out["d_inv_U"], "B": b},
    ).outputs["X"]
    np.testing.assert_allclose(actual_split, expected, atol=1e-12, rtol=1e-12)


def test_woodbury_general_indefinite_singular_m_and_transpose() -> None:
    """General Woodbury never inverts M, handling non-symmetric and singular M."""
    rng = np.random.default_rng(202)
    n, r, k = 40, 5, 4
    d = rng.uniform(1.0, 5.0, size=(n,)) * rng.choice([-1.0, 1.0], size=(n,))
    u = rng.standard_normal((n, r)) * 0.3
    v = rng.standard_normal((n, r)) * 0.3
    # Rank-2 singular indefinite M (det(M) == 0, non-symmetric).
    m = rng.standard_normal((r, 2)) @ rng.standard_normal((2, r))
    b = rng.standard_normal((n, k))

    dense_a = np.diag(d) + u @ m @ v.T
    expected = np.linalg.solve(dense_a, b)
    expected_t = np.linalg.solve(dense_a.T, b)

    prog = build_woodbury_solve_program(n, r, k, symmetric_unit_coupling=False)
    actual = execute(prog, {"D": d, "U": u, "V": v, "M": m, "B": b}).outputs["X"]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    solver = factor_woodbury_operator(d, u, v, m, transpose=False)
    solver_t = factor_woodbury_operator(d, u, v, m, transpose=True)
    np.testing.assert_allclose(solver.solve_batch(b), expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(solver.solve_batch(b[:, 0]), expected[:, 0], atol=1e-12)
    np.testing.assert_allclose(
        solver_t.solve_batch(b), expected_t, atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize("symmetric_unit", (True, False))
def test_woodbury_solve_jvp_and_vjp_against_finite_differences(
    symmetric_unit: bool,
) -> None:
    rng = np.random.default_rng(303)
    n, r, k = 12, 3, 2
    d = rng.uniform(1.0, 3.0, size=(n,))
    u = rng.standard_normal((n, r)) * 0.25
    b = rng.standard_normal((n, k))
    feeds: dict[str, np.ndarray] = {"D": d, "U": u, "B": b}
    if not symmetric_unit:
        feeds["V"] = rng.standard_normal((n, r)) * 0.25
        feeds["M"] = rng.standard_normal((r, r)) * 0.25

    prog = build_woodbury_solve_program(n, r, k, symmetric_unit_coupling=symmetric_unit)
    keys = list(feeds)
    tangents = {f"d_{name}": rng.standard_normal(feeds[name].shape) for name in keys}
    jvp_prog = linearize(prog, keys).program
    dx_ad = execute(jvp_prog, {**feeds, **tangents}).outputs["d_X"]

    eps = 1e-6
    plus = {name: feeds[name] + eps * tangents[f"d_{name}"] for name in keys}
    minus = {name: feeds[name] - eps * tangents[f"d_{name}"] for name in keys}
    dx_fd = (execute(prog, plus).outputs["X"] - execute(prog, minus).outputs["X"]) / (
        2.0 * eps
    )
    np.testing.assert_allclose(dx_ad, dx_fd, atol=1e-7, rtol=1e-7)

    # Reverse-mode VJP must satisfy <bar_X, d_X> == sum_i <bar_i, d_i>.
    bar_x = rng.standard_normal((n, k))
    vjp_prog = transpose_program(prog, ["X"], inputs=keys).program
    vjp_out = execute(vjp_prog, {**feeds, "bar_X": bar_x}).outputs
    lhs = float(np.sum(bar_x * dx_ad))
    rhs = sum(
        float(np.sum(vjp_out[f"bar_{name}"] * tangents[f"d_{name}"])) for name in keys
    )
    np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)


def test_woodbury_solver_integrates_with_implicit_ad_zero_matvecs() -> None:
    """Woodbury solver solves coupled implicit HVP with zero Krylov iterations."""
    rng = np.random.default_rng(404)
    n, r, m = 24, 4, 5
    n_idx = Index("n", IndexSpace("n24", "matrix", n))
    r_idx = Index("r", IndexSpace("r4", "matrix", r))
    m_idx = Index("m", IndexSpace("m5", "matrix", m))

    x_in = input_tensor(
        "x", TensorSpec((n_idx,), dtype="float64", role="input", differentiable=True)
    )
    q_in = input_tensor(
        "q", TensorSpec((m_idx,), dtype="float64", role="input", differentiable=True)
    )
    d_in = input_tensor(
        "D", TensorSpec((n_idx,), dtype="float64", role="input", differentiable=False)
    )
    u_in = input_tensor(
        "U",
        TensorSpec((n_idx, r_idx), dtype="float64", role="input", differentiable=False),
    )
    w_in = input_tensor(
        "W",
        TensorSpec((n_idx, m_idx), dtype="float64", role="input", differentiable=False),
    )
    # E(x, q) = 0.5 * x^T (D + U U^T) x - x^T W q  =>  R(x, q) = (D + U U^T) x - W q = 0
    ux = einsum("nr,n->r", u_in, x_in)
    dx = einsum("n,n->n", d_in, x_in)
    uux = einsum("nr,r->n", u_in, ux)
    ax = add(dx, uux)
    wq = einsum("nm,m->n", w_in, q_in)
    residual = add(ax, wq, coefficients=(1, -1))
    quad = einsum("n,n->", x_in, ax)
    lin = einsum("n,n->", x_in, wq)
    energy = add(quad, lin, coefficients=("1/2", -1))

    spec = CoupledImplicitSpec(
        energy_program=Program({"energy": energy}),
        residual_program=Program({"res": residual}),
        state_names=("x",),
        residual_names=("res",),
        parameter_names=("q",),
    )
    plan2 = compile_implicit_second_order(spec)

    d_val = rng.uniform(1.0, 3.0, size=(n,))
    u_val = rng.standard_normal((n, r)) * 0.4
    w_val = rng.standard_normal((n, m))
    q_val = rng.standard_normal((m,))
    dq_val = rng.standard_normal((m,))
    a_dense = np.diag(d_val) + u_val @ u_val.T
    x_star = np.linalg.solve(a_dense, w_val @ q_val)

    # Analytic total Hessian of E*(q) = -0.5 q^T W^T A^{-1} W q is -W^T A^{-1} W.
    expected_hvp = -(w_val.T @ np.linalg.solve(a_dense, w_val @ dq_val))

    wb = factor_woodbury_operator(d_val, u_val)
    matvec_calls = 0

    def _counting_solver(
        matvec: Callable[[np.ndarray], np.ndarray], rhs: np.ndarray
    ) -> np.ndarray:
        nonlocal matvec_calls

        def _counted(v: np.ndarray) -> np.ndarray:
            nonlocal matvec_calls
            matvec_calls += 1
            return matvec(v)

        return wb.as_implicit_solver(verify_tol=None)(_counted, rhs)

    hvps, _, _ = evaluate_implicit_second_order(
        plan2,
        {"x": x_star},
        {"q": q_val, "D": d_val, "U": u_val, "W": w_val},
        {"q": dq_val},
        solve_forward=_counting_solver,
        solve_adjoint=_counting_solver,
    )
    assert matvec_calls == 0
    np.testing.assert_allclose(hvps["q"], expected_hvp, atol=1e-11, rtol=1e-11)


def test_woodbury_validation_and_native_cpu_jit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        build_woodbury_solve_program(0, 2, 1)
    with pytest.raises(ValueError, match="strictly positive"):
        factor_woodbury_operator(np.array([1.0, -1.0]), np.ones((2, 1)))

    rng = np.random.default_rng(505)
    n, r, k = 32, 6, 4
    d = rng.uniform(0.5, 4.0, size=(n,))
    u = rng.standard_normal((n, r)) * 0.3
    b = rng.standard_normal((n, k))
    expected = np.linalg.solve(np.diag(d) + u @ u.T, b)

    prog = build_woodbury_solve_program(n, r, k, symmetric_unit_coupling=True)
    runner = compile_and_load(prog, backend="cpu", cache_dir=str(tmp_path))
    try:
        actual = runner.run({"D": d, "U": u, "B": b})["X"]
    finally:
        runner.close()
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)


def test_conditional_cuda_gmres_emission_and_state_machine(tmp_path: Path) -> None:
    source = emit_cuda_gmres()
    assert "int verify_residual;" in source
    assert "decide_verification(" in source
    assert "complete_iteration_gated(" in source
    assert "complete_iteration(" in source

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None

    # Compile and test the exact projected-residual gating and restart state machine.
    def _extract(marker: str) -> str:
        start = source.index(marker)
        depth = 0
        for idx in range(start, len(source)):
            if source[idx] == "{":
                depth += 1
            elif source[idx] == "}":
                depth -= 1
                if depth == 0:
                    return source[start : idx + 1]
        raise AssertionError(f"unterminated {marker}")

    decide = _extract("__global__ void decide_verification(").replace("__global__ ", "")
    complete = _extract("__global__ void complete_iteration_gated(").replace(
        "__global__ ", ""
    )
    probe = tmp_path / "gmres_gate_probe.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <cmath>
#include <cstddef>
using std::fabs;
using std::isfinite;
enum class Status { running = 0, converged = 1, breakdown = 2, iteration_limit = 3, numerical_failure = 4 };
struct State {
  int code = 0;
  std::size_t iterations = 0;
  std::size_t restarts = 0;
  double residual_norm = 0.0;
  double tolerance = 1e-8;
  int breakdown = 0;
  int verify_residual = 0;
  std::size_t column = 0;
};
void fail(State* s, Status st) { if (!s->code) s->code = static_cast<int>(st); }
using cudaGraphConditionalHandle = int*;
void cudaGraphSetConditional(cudaGraphConditionalHandle h, int v) { *h = v; }
"""
        + decide
        + "\n"
        + complete
        + r"""
int main() {
  // 1. Interior step with large projected residual -> skip verification, advance column.
  State s{};
  s.tolerance = 1e-6;
  double target[5] = {1.0, 1e-2, 1e-4, 1e-7, 0.0};
  int verify_cond = -1, loop_cond = -1;
  decide_verification(target, 4, 20, &s, &verify_cond);
  assert(verify_cond == 0 && s.verify_residual == 0);
  complete_iteration_gated(&s, 4, 20, &loop_cond);
  assert(loop_cond == 1 && s.iterations == 1 && s.column == 1 && s.restarts == 0);

  // 2. Interior step with optimistic small projected residual, but true residual > tol -> restart.
  s.column = 2;
  decide_verification(target, 4, 20, &s, &verify_cond);
  assert(verify_cond == 1 && s.verify_residual == 1);
  s.residual_norm = 5e-5;
  complete_iteration_gated(&s, 4, 20, &loop_cond);
  assert(loop_cond == 1 && s.column == 0 && s.restarts == 1 && s.code == 0);

  // 3. Verified true residual <= tol -> converge and stop loop.
  s.column = 2;
  decide_verification(target, 4, 20, &s, &verify_cond);
  assert(verify_cond == 1);
  s.residual_norm = 1e-9;
  complete_iteration_gated(&s, 4, 20, &loop_cond);
  assert(loop_cond == 0 && s.code == static_cast<int>(Status::converged));

  // 4. Cycle-end restart triggers verification even if projected residual > tol.
  State s2{};
  s2.tolerance = 1e-6;
  s2.column = 3;
  double target2[5] = {1.0, 1.0, 1.0, 1.0, 0.5};
  decide_verification(target2, 4, 20, &s2, &verify_cond);
  assert(verify_cond == 1 && s2.verify_residual == 1);
  s2.residual_norm = 0.5;
  complete_iteration_gated(&s2, 4, 20, &loop_cond);
  assert(loop_cond == 1 && s2.column == 0 && s2.restarts == 1);

  // 5. Breakdown triggers verification and terminates with breakdown if true residual > tol.
  State s3{};
  s3.tolerance = 1e-6;
  s3.breakdown = 1;
  decide_verification(target2, 4, 20, &s3, &verify_cond);
  assert(verify_cond == 1);
  s3.residual_norm = 1e-2;
  complete_iteration_gated(&s3, 4, 20, &loop_cond);
  assert(loop_cond == 0 && s3.code == static_cast<int>(Status::breakdown));
  return 0;
}
"""
    )
    exe = tmp_path / "gmres_gate_probe"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O0",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic-errors",
            str(probe),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(exe)], check=True, timeout=15)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") != "1",
    reason="requires explicit allocated-GPU opt-in",
)
def test_woodbury_spd_cuda_execution_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    n, r, k = 128, 16, 12
    d = rng.uniform(0.5, 4.0, size=(n,))
    u = rng.standard_normal((n, r)) * 0.3
    b = rng.standard_normal((n, k))
    expected = np.linalg.solve(np.diag(d) + u @ u.T, b)

    prog = build_woodbury_solve_program(n, r, k, symmetric_unit_coupling=True)
    runner = compile_and_load(prog, backend="cuda", cache_dir=str(tmp_path))
    try:
        actual = runner.run({"D": d, "U": u, "B": b})["X"]
    finally:
        runner.close()
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
