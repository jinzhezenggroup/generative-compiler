"""Tests for opt-in domain-aware MathIR optimization before and after AD (#68)."""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cpp_adapter import CppCompilerAdapter
from generative_compiler.common.schedule_cache import ScheduleCacheKey
from generative_compiler.tensor import (
    DomainAssumption,
    Index,
    IndexSpace,
    MathBudget,
    MathDomain,
    MathOptimizationPolicy,
    MathProgram,
    Program,
    TensorSpec,
    add,
    broadcast,
    compare,
    constant,
    differentiate_with_math_opt,
    divide,
    execute,
    exp,
    input_tensor,
    linearize,
    math_exp,
    math_optimization_cache_identity,
    math_symbol,
    multiply,
    optimize,
    optimize_math_program,
    optimize_tensor_math,
    power,
    reduce_sum,
    stop_gradient,
    transpose_program,
    where,
)
from generative_compiler.tensor.cpu import (
    NativeTensorProgram,
    _cpu_codegen_policy,
    describe_cpu_compilation,
)


def _scalar_input(name: str, *, dtype: str = "float64", differentiable: bool = True):
    return input_tensor(
        name, TensorSpec((), dtype=dtype, role="input", differentiable=differentiable)
    )


def _scan_spin_fraction_program(*, indices: tuple[Index, ...] = ()) -> Program:
    """Build the motivating SCAN spin-fraction formula ``f = 1 - (a - b) / (a + b)``."""
    spec = TensorSpec(indices, dtype="float64", role="input", differentiable=True)
    a = input_tensor("a", spec)
    b = input_tensor("b", spec)
    one = constant(1, TensorSpec(dtype="float64", role="constant"))
    if indices:
        one = broadcast(one, indices, ())
    diff = add(a, b, coefficients=(1, -1))
    s = add(a, b)
    ratio = divide(diff, s)
    f = add(one, ratio, coefficients=(1, -1))
    return Program({"f": f})


def _scan_257_grid() -> list[tuple[float, float]]:
    small = [10.0 ** (-i / 8.0) for i in range(1, 129)]
    return [(1.0, 1.0)] + [(1.0, t) for t in small] + [(t, 1.0) for t in small]


def _scan_exact_reference(a_val: float, b_val: float) -> dict[str, Fraction]:
    """Exact rational values for ``(f, df/da, df/db, d^2f/da^2, d^2f/dadb, d^2f/db^2)``."""
    fa = Fraction.from_float(a_val)
    fb = Fraction.from_float(b_val)
    s = fa + fb
    s2 = s * s
    s3 = s2 * s
    return {
        "f": (2 * fb) / s,
        "d_f_d_a": (-2 * fb) / s2,
        "d_f_d_b": (2 * fa) / s2,
        "d2_f_d_a_d_a": (4 * fb) / s3,
        "d2_f_d_a_d_b": (2 * (fb - fa)) / s3,
        "d2_f_d_b_d_b": (-4 * fa) / s3,
    }


def _relative_or_abs_error(actual: float, expected: Fraction) -> float:
    exp_f = float(expected)
    err = abs(actual - exp_f)
    scale = abs(exp_f)
    return err / scale if scale > 0.0 else err


# ---------------------------------------------------------------------------
# 1. Direct MathIR Construction, Round-Trip, and Zero SymPy Dependency
# ---------------------------------------------------------------------------


def test_math_ir_direct_construction_roundtrip_and_no_sympy() -> None:
    a = math_symbol("a")
    b = math_symbol("b")
    f = 1 - (a - b) / (a + b)
    g = math_exp(1 - (a - b) / (a + b))
    mp = MathProgram({"f": f, "g": g}, domain=MathDomain.positive("a", "b"))

    opt_mp, report = optimize_math_program(mp, policy=MathOptimizationPolicy.pre_ad_only())
    assert report.changed is True
    assert report.fallback_reason is None
    assert report.cost_after.cancellation_risk < report.cost_before.cancellation_risk
    assert any(r.rule == "rational_cancellation_elimination" for r in report.applied_rules)

    # Lower to TensorIR, evaluate at (1.0, 1e-16), and round-trip back to MathProgram.
    prog = opt_mp.to_tensor_program()
    out = execute(prog, {"a": np.array(1.0), "b": np.array(1e-16)}).outputs
    assert float(out["f"]) == pytest.approx(2e-16, rel=1e-14)
    assert float(out["g"]) == pytest.approx(math.exp(2e-16), rel=1e-14)

    rt = MathProgram.from_tensor_program(prog, domain=mp.domain)
    assert set(rt.outputs) == {"f", "g"}
    assert "sympy" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Standalone 257-Point CPU Regression Across All 4 Configurations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ad_mode", ["vjp", "jvp"])
def test_scan_spin_fraction_257_point_cpu_regression_four_configs(
    ad_mode: str, tmp_path: Path
) -> None:
    primal = _scan_spin_fraction_program()
    domain = MathDomain.positive("a", "b")
    grid = _scan_257_grid()
    assert len(grid) == 257
    refs = [_scan_exact_reference(a_v, b_v) for a_v, b_v in grid]

    configs = {
        "neither": MathOptimizationPolicy.disabled(),
        "pre_ad_only": MathOptimizationPolicy.pre_ad_only(),
        "post_ad_only": MathOptimizationPolicy.post_ad_only(),
        "pre_and_post_ad": MathOptimizationPolicy.pre_and_post_ad(),
    }

    stats: dict[str, dict[str, float | int]] = {}
    programs: dict[str, Program] = {}
    for label, policy in configs.items():
        joint_prog, reports = differentiate_with_math_opt(
            primal,
            output="f",
            wrt=("a", "b"),
            order=2,
            mode=ad_mode,
            domain=domain,
            policy=policy,
            include_primal=True,
        )
        programs[label] = joint_prog
        fail_points = 0
        max_err = 0.0
        for (a_v, b_v), ref in zip(grid, refs, strict=True):
            out = execute(
                joint_prog,
                {"a": np.array(a_v, dtype=np.float64), "b": np.array(b_v, dtype=np.float64)},
            ).outputs
            point_err = max(
                _relative_or_abs_error(float(out[k]), ref[k]) for k in ref
            )
            if point_err > max_err:
                max_err = point_err
            if point_err > 1e-12:
                fail_points += 1
        div_count = sum(1 for n in joint_prog.live_nodes if n.op == "divide")
        stats[label] = {
            "fail_points": fail_points,
            "max_err": max_err,
            "live_nodes": len(joint_prog.live_nodes),
            "raw_nodes": joint_prog.provenance["math_optimization"][
                "pre_post_ad_raw_live_nodes"
            ],
            "divisions": div_count,
            "compile_time": (
                reports["pre_ad"].compile_time_seconds
                + reports["post_ad"].compile_time_seconds
            ),
        }

    # Verify the exact progression across all 4 configurations.
    assert stats["neither"]["fail_points"] > 80
    assert 30 < stats["pre_ad_only"]["fail_points"] < stats["neither"]["fail_points"]
    assert stats["post_ad_only"]["fail_points"] == 0
    assert stats["pre_and_post_ad"]["fail_points"] == 0
    assert stats["post_ad_only"]["max_err"] < 1e-14
    assert stats["pre_and_post_ad"]["max_err"] < 1e-14

    # Pre-AD reduces the intermediate AD graph size before post-AD runs.
    assert stats["pre_and_post_ad"]["raw_nodes"] < stats["post_ad_only"]["raw_nodes"]
    # Post-AD shares a single reciprocal 1 / (a + b) across all 6 outputs!
    assert stats["pre_and_post_ad"]["divisions"] == 1
    assert stats["post_ad_only"]["divisions"] == 1

    # Verify the specific motivating cancellation point (a, b) = (1e-16, 1.0):
    # pre_ad_only cancels df/db to 0.0, while pre_and_post_ad returns exact ~2e-16.
    pre_only_out = execute(
        programs["pre_ad_only"], {"a": np.array(1e-16), "b": np.array(1.0)}
    ).outputs
    both_out = execute(
        programs["pre_and_post_ad"], {"a": np.array(1e-16), "b": np.array(1.0)}
    ).outputs
    assert float(pre_only_out["d_f_d_b"]) == 0.0
    assert float(both_out["d_f_d_b"]) == pytest.approx(2e-16, rel=1e-14)

    # Also verify compiled native CPU execution on the post-AD optimized program!
    if ad_mode == "vjp":
        native = NativeTensorProgram(
            programs["pre_and_post_ad"],
            compiler=CppCompilerAdapter(Path("c++")),
            cache=tmp_path / "cpu_cache",
        )
        for (a_v, b_v), ref in zip(grid, refs, strict=True):
            native_out = native.execute(
                {"a": np.array(a_v, dtype=np.float64), "b": np.array(b_v, dtype=np.float64)}
            )
            for k, exact_val in ref.items():
                assert _relative_or_abs_error(float(native_out[k]), exact_val) < 1e-14


# ---------------------------------------------------------------------------
# 3. Direct linearize() and transpose_program() Math Policy Hooks
# ---------------------------------------------------------------------------


def test_linearize_and_transpose_program_direct_math_policy() -> None:
    primal = _scan_spin_fraction_program()
    domain = MathDomain.positive("a", "b")
    policy = MathOptimizationPolicy.pre_and_post_ad()

    # JVP with symbolic tangents (d_a, d_b).
    jvp_prog = linearize(
        primal, ("a", "b"), outputs=("f",), math_policy=policy, math_domain=domain
    ).program
    out_jvp_b = execute(
        jvp_prog,
        {
            "a": np.array(1e-16),
            "b": np.array(1.0),
            "d_a": np.array(0.0),
            "d_b": np.array(1.0),
        },
    ).outputs["d_f"]
    assert float(out_jvp_b) == pytest.approx(2e-16, rel=1e-14)

    # VJP with symbolic cotangent bar_f.
    vjp_prog = transpose_program(
        primal, ("f",), inputs=("a", "b"), math_policy=policy, math_domain=domain
    ).program
    out_vjp = execute(
        vjp_prog,
        {"a": np.array(1e-16), "b": np.array(1.0), "bar_f": np.array(1.0)},
    ).outputs
    assert float(out_vjp["bar_b"]) == pytest.approx(2e-16, rel=1e-14)
    assert float(out_vjp["bar_a"]) == pytest.approx(-2.0, rel=1e-14)

    # Second derivative directly via linearize(vjp_prog, ...).
    hvp_prog = linearize(
        vjp_prog,
        ("b",),
        outputs=("bar_b",),
        math_policy=policy,
        math_domain=domain,
    ).program
    out_hvp = execute(
        hvp_prog,
        {
            "a": np.array(1e-16),
            "b": np.array(1.0),
            "bar_f": np.array(1.0),
            "d_b": np.array(1.0),
        },
    ).outputs["d_bar_b"]
    assert float(out_hvp) == pytest.approx(-4e-16, rel=1e-14)


# ---------------------------------------------------------------------------
# 4. Elementwise Non-Scalar Tensor Programs (1D & 2D)
# ---------------------------------------------------------------------------


def test_elementwise_vector_and_matrix_tensor_programs() -> None:
    grid = _scan_257_grid()
    a_arr = np.array([p[0] for p in grid], dtype=np.float64)
    b_arr = np.array([p[1] for p in grid], dtype=np.float64)
    idx_n = (Index("i", IndexSpace("N", "batch", len(grid))),)

    vec_primal = _scan_spin_fraction_program(indices=idx_n)
    joint_vec, reports = differentiate_with_math_opt(
        vec_primal,
        output="f",
        wrt=("a", "b"),
        order=2,
        mode="vjp",
        domain=MathDomain.positive("a", "b"),
        policy=MathOptimizationPolicy.pre_and_post_ad(),
    )
    assert reports["pre_ad"].changed is True
    assert reports["post_ad"].changed is True
    assert sum(1 for n in joint_vec.live_nodes if n.op == "divide") == 1

    vec_out = execute(joint_vec, {"a": a_arr, "b": b_arr}).outputs
    for i, (a_v, b_v) in enumerate(grid):
        ref = _scan_exact_reference(a_v, b_v)
        for k, exact_val in ref.items():
            assert _relative_or_abs_error(float(vec_out[k][i]), exact_val) < 1e-14

    # 2D elementwise check.
    idx_2d = (
        Index("r", IndexSpace("R", "batch", 2)),
        Index("c", IndexSpace("C", "component", 2)),
    )
    mat_primal = _scan_spin_fraction_program(indices=idx_2d)
    mat_opt, mat_rep = optimize_tensor_math(
        mat_primal,
        domain=MathDomain.positive("a", "b"),
        policy=MathOptimizationPolicy.pre_ad_only(),
    )
    assert mat_rep.changed is True
    a_mat = np.array([[1.0, 1e-16], [1.0, 2.0]], dtype=np.float64)
    b_mat = np.array([[1e-16, 1.0], [1.0, 3.0]], dtype=np.float64)
    mat_out = execute(mat_opt, {"a": a_mat, "b": b_mat}).outputs["f"]
    assert float(mat_out[0, 0]) == pytest.approx(2e-16, rel=1e-14)
    assert float(mat_out[0, 1]) == pytest.approx(2.0, rel=1e-14)


# ---------------------------------------------------------------------------
# 5. Default Strict FP Preservation, Unproven Assumptions, Zero Denominators
# ---------------------------------------------------------------------------


def test_strict_fp_default_and_allow_real_algebra_gate() -> None:
    prog = _scan_spin_fraction_program()
    domain = MathDomain.positive("a", "b")

    # Disabled policy (default) leaves graph completely untouched.
    out_default, rep_default = optimize_tensor_math(prog, domain=domain)
    assert rep_default.changed is False
    assert rep_default.fallback_reason == "policy_disabled"
    assert out_default.logical_hash == prog.logical_hash

    # Enabled but allow_real_algebra=False preserves strict FP semantics.
    strict_policy = MathOptimizationPolicy(
        enabled=True, pre_ad=True, post_ad=True, allow_real_algebra=False
    )
    out_strict, rep_strict = optimize_tensor_math(
        prog, domain=domain, policy=strict_policy
    )
    assert rep_strict.changed is False
    assert rep_strict.fallback_reason == "real_algebra_disabled"
    assert out_strict.logical_hash == prog.logical_hash


def test_unproven_domain_assumptions_and_zero_denominators() -> None:
    a = _scalar_input("a")
    b = _scalar_input("b")
    s = add(a, b)
    scan_prog = _scan_spin_fraction_program()
    cancel_s_prog = Program({"q": divide(s, s)})
    diff = add(a, b, coefficients=(1, -1))
    cancel_diff_prog = Program({"q": divide(diff, diff)})
    policy = MathOptimizationPolicy.pre_ad_only()

    # 1. Empty domain: refuses both SCAN rewrite and s/s cancellation.
    opt_empty, rep_empty = optimize_tensor_math(
        scan_prog, domain=MathDomain(), policy=policy
    )
    assert rep_empty.changed is False
    assert opt_empty.logical_hash == scan_prog.logical_hash
    assert any("unproven_nonzero" in r for r in rep_empty.rejected_reasons)

    # 2. Nonnegative a >= 0, b >= 0 WITHOUT a + b > 0: MUST refuse to assume s != 0!
    nonneg = MathDomain.nonnegative("a", "b")
    opt_nn, rep_nn = optimize_tensor_math(scan_prog, domain=nonneg, policy=policy)
    assert rep_nn.changed is False
    assert opt_nn.logical_hash == scan_prog.logical_hash
    assert any("unproven_nonzero" in r for r in rep_nn.rejected_reasons)

    opt_cancel_nn, rep_cancel_nn = optimize_tensor_math(
        cancel_s_prog, domain=nonneg, policy=policy
    )
    assert rep_cancel_nn.changed is False
    assert opt_cancel_nn.logical_hash == cancel_s_prog.logical_hash
    # Zero denominator MUST still fail at runtime (never silently rewritten to 1!).
    with pytest.raises(ValueError):
        execute(opt_cancel_nn, {"a": np.array(0.0), "b": np.array(0.0)})

    # 3. Nonnegative WITH explicit positive_sums=(("a", "b"),): s > 0 IS proved!
    nonneg_pos_sum = MathDomain.nonnegative("a", "b", positive_sums=(("a", "b"),))
    opt_ps, rep_ps = optimize_tensor_math(
        scan_prog, domain=nonneg_pos_sum, policy=policy
    )
    assert rep_ps.changed is True
    out_ps = execute(opt_ps, {"a": np.array(1.0), "b": np.array(1e-16)}).outputs["f"]
    assert float(out_ps) == pytest.approx(2e-16, rel=1e-14)

    # 4. Positive a > 0, b > 0 STILL refuses (a - b) / (a - b) because a - b can vanish!
    pos = MathDomain.positive("a", "b")
    opt_diff, rep_diff = optimize_tensor_math(
        cancel_diff_prog, domain=pos, policy=policy
    )
    assert rep_diff.changed is False
    assert opt_diff.logical_hash == cancel_diff_prog.logical_hash
    with pytest.raises(ValueError):
        execute(opt_diff, {"a": np.array(1.0), "b": np.array(1.0)})

    # 5. finite=False refuses x - x -> 0 cancellation.
    x = _scalar_input("x")
    zero_prog = Program({"z": add(x, x, coefficients=(1, -1))})
    unbounded = MathDomain((DomainAssumption("x", finite=False),))
    opt_ub, rep_ub = optimize_tensor_math(zero_prog, domain=unbounded, policy=policy)
    assert rep_ub.changed is False
    assert any("unproven_finite_operand" in r for r in rep_ub.rejected_reasons)

    # 6. Interval bounds prove a + b > 0 even if b can be slightly negative.
    bounded_dom = MathDomain(
        (
            DomainAssumption("a", lower_bound=Fraction(1, 2)),
            DomainAssumption("b", lower_bound=Fraction(-1, 4)),
        )
    )
    opt_bnd, rep_bnd = optimize_tensor_math(
        cancel_s_prog, domain=bounded_dom, policy=policy
    )
    assert rep_bnd.changed is True
    assert float(
        execute(opt_bnd, {"a": np.array(0.5), "b": np.array(-0.25)}).outputs["q"]
    ) == 1.0


# ---------------------------------------------------------------------------
# 6. Extreme Scales (Overflow / Underflow Guards)
# ---------------------------------------------------------------------------


def test_extreme_scales_underflow_and_overflow_guards() -> None:
    domain = MathDomain.positive("a", "b")
    primal = _scan_spin_fraction_program()

    # 1. Joint 6-output jet at 1e120 and 1e-120:
    #    naive s^3 overflows at 1e120 (8e360) and underflows at 1e-120 (8e-360),
    #    while scale-safe sequential inv_s lowering stays finite and exact!
    joint_opt, _ = differentiate_with_math_opt(
        primal,
        output="f",
        wrt=("a", "b"),
        order=2,
        mode="vjp",
        domain=domain,
        policy=MathOptimizationPolicy.pre_and_post_ad(),
    )
    for scale in (1e120, 1e-120):
        out = execute(
            joint_opt, {"a": np.array(scale), "b": np.array(scale)}
        ).outputs
        ref = _scan_exact_reference(scale, scale)
        for k, exact_val in ref.items():
            assert _relative_or_abs_error(float(out[k]), exact_val) < 1e-14

    # 2. Single-output f = 1 - (a - b)/(a + b) -> 2*b/(a + b) at subnormal 1e-315:
    #    emits direct divide(2*b, s) instead of 1/s so 1/s never overflows!
    opt_single, rep_single = optimize_tensor_math(
        primal, domain=domain, policy=MathOptimizationPolicy.pre_ad_only()
    )
    assert rep_single.changed is True
    sub_out = execute(
        opt_single, {"a": np.array(1e-315), "b": np.array(1e-315)}
    ).outputs["f"]
    assert float(sub_out) == pytest.approx(1.0, rel=1e-12)

    # 3. Factor-interleaved numerator/denominator at 1e160:
    #    a / s - a^2 / s^2 == (a * b) / s^2; naive (a * b) or s^2 overflows 1e320,
    #    while (a * inv_s) * (b * inv_s) == 0.25 stays completely finite!
    a = _scalar_input("a")
    b = _scalar_input("b")
    s = add(a, b)
    s2 = multiply(s, s)
    expr_prog = Program(
        {"y": add(divide(a, s), divide(multiply(a, a), s2), coefficients=(1, -1))}
    )
    opt_ab, rep_ab = optimize_tensor_math(
        expr_prog, domain=domain, policy=MathOptimizationPolicy.pre_ad_only()
    )
    assert rep_ab.changed is True
    out_ab = execute(opt_ab, {"a": np.array(1e160), "b": np.array(1e160)}).outputs["y"]
    assert float(out_ab) == pytest.approx(0.25, rel=1e-14)


# ---------------------------------------------------------------------------
# 7. Boundary Preservation (stop_gradient, where, power, reduce_sum)
# ---------------------------------------------------------------------------


def test_stop_gradient_where_power_and_hybrid_boundaries() -> None:
    policy = MathOptimizationPolicy.pre_ad_only()
    domain = MathDomain.positive("a", "b")

    a = _scalar_input("a")
    b = _scalar_input("b")
    s = add(a, b)

    # 1. stop_gradient(a) - a MUST NOT cancel to 0 and MUST preserve AD gradient = 1.
    sg_diff = Program({"y": add(a, stop_gradient(a), coefficients=(1, -1))})
    opt_sg, rep_sg = optimize_tensor_math(sg_diff, domain=domain, policy=policy)
    assert rep_sg.changed is False
    assert any(n.op == "stop_gradient" for n in opt_sg.live_nodes)
    jvp_sg = linearize(opt_sg, ("a",), outputs=("y",)).program
    assert float(
        execute(jvp_sg, {"a": np.array(2.0), "d_a": np.array(1.0)}).outputs["d_y"]
    ) == 1.0

    # 2. stop_gradient wrapping an entire expression is never dropped.
    sg_wrap = Program({"y": stop_gradient(add(constant(1), divide(add(a, b, coefficients=(1, -1)), s), coefficients=(1, -1)))})
    opt_sgw, rep_sgw = optimize_tensor_math(sg_wrap, domain=domain, policy=policy)
    assert rep_sgw.changed is False
    assert any(n.op == "stop_gradient" for n in opt_sgw.live_nodes)

    # 3. where boundary is never crossed, while pure math outside where optimizes cleanly!
    cond = compare("greater", a, b)
    w = where(cond, a, b)
    where_no_cross = Program({"y": add(w, a, coefficients=(1, -1))})
    opt_wnc, rep_wnc = optimize_tensor_math(where_no_cross, domain=domain, policy=policy)
    assert rep_wnc.changed is False
    assert any(n.op == "where" for n in opt_wnc.live_nodes)

    # w * (2/s - 2*b/s^2) -> 2 * a * w / s^2 while preserving `where` intact!
    s2 = multiply(s, s)
    two_over_s = divide(constant(2), s)
    two_b_over_s2 = divide(add(b, coefficients=(2,)), s2)
    outer_where = Program(
        {"y": multiply(w, add(two_over_s, two_b_over_s2, coefficients=(1, -1)))}
    )
    opt_ow, rep_ow = optimize_tensor_math(outer_where, domain=domain, policy=policy)
    assert rep_ow.changed is True
    assert any(n.op == "where" for n in opt_ow.live_nodes)
    # At (a, b) = (1e-16, 1.0), w == b == 1.0, y == 2 * 1e-16 * 1.0 / (1+1e-16)^2 == 2e-16.
    out_ow = execute(opt_ow, {"a": np.array(1e-16), "b": np.array(1.0)}).outputs["y"]
    assert float(out_ow) == pytest.approx(2e-16, rel=1e-14)

    # 4. power(x, 2) without positive assumption preserves TensorIR's strict x > 0 check.
    x = _scalar_input("x")
    pow_prog = Program({"y": add(power(x, 2), multiply(x, x), coefficients=(1, -1))})
    opt_pow_no_dom, rep_pow_no_dom = optimize_tensor_math(
        pow_prog, domain=MathDomain(), policy=policy
    )
    assert rep_pow_no_dom.changed is False
    assert any(n.op == "power" for n in opt_pow_no_dom.live_nodes)
    with pytest.raises(ValueError):
        execute(opt_pow_no_dom, {"x": np.array(-2.0)})

    # 5. Hybrid program with reduce_sum boundary + outer rational simplification.
    idx = (Index("i", IndexSpace("N", "batch", 4)),)
    v = input_tensor("v", TensorSpec(idx, dtype="float64", role="input"))
    r = reduce_sum(exp(v), (0,))
    hybrid = Program(
        {"y": multiply(r, add(two_over_s, two_b_over_s2, coefficients=(1, -1)))}
    )
    opt_hyb, rep_hyb = optimize_tensor_math(hybrid, domain=domain, policy=policy)
    assert rep_hyb.changed is True
    assert any(n.op == "reduce" for n in opt_hyb.live_nodes)
    out_hyb = execute(
        opt_hyb,
        {
            "a": np.array(1e-16),
            "b": np.array(1.0),
            "v": np.zeros(4, dtype=np.float64),
        },
    ).outputs["y"]
    assert float(out_hyb) == pytest.approx(8e-16, rel=1e-14)


# ---------------------------------------------------------------------------
# 8. Compile-Work Budgets, Fallback, and No Harmful Polynomial Expansion
# ---------------------------------------------------------------------------


def test_compile_work_budgets_fallback_and_no_harmful_expansion() -> None:
    a = _scalar_input("a")
    b = _scalar_input("b")
    c = _scalar_input("c")
    d = _scalar_input("d")
    domain = MathDomain.positive("a", "b", "c", "d")

    # 1. Adversarial high-degree polynomial hits max_poly_degree budget cleanly.
    s4 = add(a, b, c, d)
    p2 = multiply(s4, s4)
    p4 = multiply(p2, p2)
    p8 = multiply(p4, p4)
    adv_prog = Program({"y": divide(p8, add(a, b))})
    tight_budget = MathBudget(
        max_region_nodes=64, max_poly_degree=3, max_poly_terms=16, max_rewrite_steps=64
    )
    opt_adv, rep_adv = optimize_tensor_math(
        adv_prog,
        domain=domain,
        policy=MathOptimizationPolicy.pre_ad_only(budget=tight_budget),
    )
    assert rep_adv.changed is False
    assert rep_adv.fallback_reason is not None
    assert "max_poly_degree" in rep_adv.fallback_reason or "max_poly_terms" in rep_adv.fallback_reason
    assert opt_adv.logical_hash == adv_prog.logical_hash

    # 2. Region node budget triggers immediate fallback without doing polynomial work.
    tiny_node_budget = MathBudget(max_region_nodes=2)
    scan_prog = _scan_spin_fraction_program()
    opt_nb, rep_nb = optimize_tensor_math(
        scan_prog,
        domain=domain,
        policy=MathOptimizationPolicy.pre_ad_only(budget=tiny_node_budget),
    )
    assert rep_nb.changed is False
    assert rep_nb.fallback_reason == "exceeded max_region_nodes (2)"
    assert opt_nb.logical_hash == scan_prog.logical_hash

    # 3. Already-factored (a + b) * (c + d) must NOT be expanded into 4 terms!
    factored_prog = Program({"y": multiply(add(a, b), add(c, d))})
    opt_fac, rep_fac = optimize_tensor_math(
        factored_prog, domain=domain, policy=MathOptimizationPolicy.pre_ad_only()
    )
    assert rep_fac.changed is False
    assert opt_fac.logical_hash == factored_prog.logical_hash
    assert any("no_cost_or_stability_improvement" in r for r in rep_fac.rejected_reasons)


# ---------------------------------------------------------------------------
# 9. Provenance and Cache Identity Distinction
# ---------------------------------------------------------------------------


def test_provenance_and_cache_identity_distinction() -> None:
    a = _scalar_input("a")
    b = _scalar_input("b")
    # Program whose arithmetic DAG is identical under all policies (already minimal).
    simple = Program({"s": add(a, b)})

    dom_empty = MathDomain()
    dom_a = MathDomain.positive("a")
    dom_ab = MathDomain.positive("a", "b")

    pol_off = MathOptimizationPolicy.disabled()
    pol_pre = MathOptimizationPolicy.pre_ad_only()
    pol_post = MathOptimizationPolicy.post_ad_only()
    pol_both = MathOptimizationPolicy.pre_and_post_ad()

    # Cache identities must distinguish both policy changes and domain changes.
    ids = {
        math_optimization_cache_identity(pol_off, dom_empty),
        math_optimization_cache_identity(pol_pre, dom_empty),
        math_optimization_cache_identity(pol_pre, dom_a),
        math_optimization_cache_identity(pol_pre, dom_ab),
        math_optimization_cache_identity(pol_post, dom_ab),
        math_optimization_cache_identity(pol_both, dom_ab),
    }
    assert len(ids) == 6

    # CPU codegen policy & describe_cpu_compilation identities must NOT alias
    # across different math optimization policies/domains even for identical DAGs!
    p1 = optimize(simple, math_policy=pol_off, math_domain=dom_ab)
    p2 = optimize(simple, math_policy=pol_pre, math_domain=dom_a)
    p3 = optimize(simple, math_policy=pol_pre, math_domain=dom_ab)
    p4 = optimize(simple, math_policy=pol_both, math_domain=dom_ab)

    assert p1.logical_hash == p2.logical_hash == p3.logical_hash == p4.logical_hash
    cpu_policies = {
        _cpu_codegen_policy(p1),
        _cpu_codegen_policy(p2),
        _cpu_codegen_policy(p3),
        _cpu_codegen_policy(p4),
    }
    assert len(cpu_policies) == 4

    cpu_comp_ids = {
        describe_cpu_compilation(p)[3] for p in (p1, p2, p3, p4)
    }
    assert len(cpu_comp_ids) == 4

    # ScheduleCacheKey must distinguish math_policy_identity while staying
    # backwards-compatible when omitted.
    k_none = ScheduleCacheKey(
        scientific_hash="b" * 64,
        semantic_identity="a" * 64,
        backend="cpu",
        target_identity="c" * 64,
        shape_bucket="default",
        expected_replays=1,
        precision_signature="d" * 64,
        provider_versions=(("cpu_default", "1"),),
    )
    k_off = ScheduleCacheKey(
        scientific_hash="b" * 64,
        semantic_identity="a" * 64,
        backend="cpu",
        target_identity="c" * 64,
        shape_bucket="default",
        expected_replays=1,
        precision_signature="d" * 64,
        provider_versions=(("cpu_default", "1"),),
        math_policy_identity=math_optimization_cache_identity(pol_off, dom_ab),
    )
    k_both = ScheduleCacheKey(
        scientific_hash="b" * 64,
        semantic_identity="a" * 64,
        backend="cpu",
        target_identity="c" * 64,
        shape_bucket="default",
        expected_replays=1,
        precision_signature="d" * 64,
        provider_versions=(("cpu_default", "1"),),
        math_policy_identity=math_optimization_cache_identity(pol_both, dom_ab),
    )
    assert "math_policy_identity" not in k_none.to_payload()
    assert len({k_none.digest, k_off.digest, k_both.digest}) == 3

    # Report payload JSON round-trip check on a real rewrite.
    scan = _scan_spin_fraction_program()
    _, rep = optimize_tensor_math(scan, domain=dom_ab, policy=pol_pre)
    payload = rep.to_payload()
    assert payload["changed"] is True
    assert payload["cache_identity"] == math_optimization_cache_identity(pol_pre, dom_ab)
    assert len(payload["verified_assumptions"]) >= 1
    assert len(payload["applied_rules"]) >= 1
    assert payload["cost_after"]["cancellation_risk"] < payload["cost_before"]["cancellation_risk"]
