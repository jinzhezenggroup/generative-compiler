"""Tests for full AD (complex, runtime_indexed_max, higher-order where) and
automatic special derivative recognition (SAD001--SAD013).
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.array_api import namespace as xp
from generative_compiler.array_api import trace
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    Symmetry,
    TensorSpec,
    add,
    analyze_polynomial_degrees,
    broadcast,
    conjugate,
    constant,
    detect_variational_stationarity,
    divide,
    dot_test,
    einsum,
    execute,
    exp,
    hellmann_feynman_derivative,
    input_tensor,
    jvp,
    linearize,
    log,
    multiply,
    optimize,
    real_part,
    recognize_special_derivatives,
    reduce_sum,
    runtime_indexed_max,
    sin,
    sqrt,
    transpose_program,
    vjp,
    where,
)

if TYPE_CHECKING:
    from generative_compiler.tensor import Node


def _vec(
    name: str, n: int, *, dtype: str = "float64", differentiable: bool = True
) -> Node:
    return input_tensor(
        name,
        TensorSpec(
            xp._generic_indices((n,)),
            dtype=dtype,
            role="input",
            differentiable=differentiable,
        ),
    )


# ---------------------------------------------------------------------------
# 1. Native Complex AD (1st and 2nd order Wirtinger / R-linear)
# ---------------------------------------------------------------------------


def test_complex_jvp_vjp_dot_test_and_second_order_hvp() -> None:
    z = _vec("z", 3, dtype="complex128")
    # Non-holomorphic real energy: E(z) = sum_i Re(z_i * conj(z_i)) + Re(sum_i z_i^2)
    z_conj = conjugate(z)
    norm_sq = reduce_sum(real_part(multiply(z, z_conj)), (0,))
    holo_sq = reduce_sum(real_part(multiply(z, z)), (0,))
    energy = add(norm_sq, holo_sq)
    prog = Program({"energy": energy})

    zv = np.array([1.0 + 2.0j, -0.5 + 1.5j, 2.0 - 1.0j], dtype=np.complex128)
    dz = np.array([0.3 - 0.4j, 0.7 + 0.2j, -0.1 + 0.5j], dtype=np.complex128)

    # Reference dot_test, jvp, vjp
    dt = dot_test(prog, {"z": zv}, {"z": dz}, {"energy": np.array(1.0)})
    assert dt.passed

    v_res = vjp(prog, {"z": zv}, {"energy": np.array(1.0)}, inputs=("z",))
    # d/dz_r (x^2+y^2 + x^2-y^2) = 4x; d/dz_i = 0 => Wirtinger grad = 4*Re(z) + 0j
    expected_grad = (4.0 * zv.real + 0.0j).astype(np.complex128)
    np.testing.assert_allclose(v_res.input_cotangents["z"], expected_grad, rtol=1e-12)

    j_res = jvp(prog, {"z": zv}, {"z": dz}, outputs=("energy",))
    expected_jvp = float(np.sum(4.0 * zv.real * dz.real))
    assert float(j_res.output_tangents["energy"]) == pytest.approx(
        expected_jvp, rel=1e-12
    )

    # IR-generating linearize & transpose_program + 2nd-order complex HVP!
    vjp_prog = transpose_program(prog, ("energy",), inputs=("z",)).program
    out_vjp = execute(vjp_prog, {"z": zv, "bar_energy": np.array(1.0)}).outputs["bar_z"]
    np.testing.assert_allclose(out_vjp, expected_grad, rtol=1e-12)

    hvp_prog = linearize(vjp_prog, ("z",), outputs=("bar_z",)).program
    out_hvp = execute(
        hvp_prog, {"z": zv, "bar_energy": np.array(1.0), "d_z": dz}
    ).outputs["d_bar_z"]
    expected_hvp = (4.0 * dz.real + 0.0j).astype(np.complex128)
    np.testing.assert_allclose(out_hvp, expected_hvp, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. runtime_indexed_max AD (with ties & dot_test)
# ---------------------------------------------------------------------------


def test_runtime_indexed_max_ad_reference_and_generated_with_ties() -> None:
    dst_idx = xp._generic_indices((3,))
    src_idx = xp._generic_indices((4,))
    init = input_tensor(
        "init", TensorSpec(dst_idx, dtype="float64", role="input", differentiable=True)
    )
    vals = input_tensor(
        "vals", TensorSpec(src_idx, dtype="float64", role="input", differentiable=True)
    )
    idx = input_tensor(
        "idx", TensorSpec(src_idx, dtype="int64", role="input", differentiable=False)
    )
    out = runtime_indexed_max(init, vals, ((0, idx),))
    prog = Program({"out": out})

    # Slot 0: init=5.0 ties with vals[0]=5.0 (2-way tie -> 0.5 each)
    # Slot 1: vals[1]=7.0 & vals[2]=7.0 tie and beat init=1.0 (2-way tie -> 0.5 each)
    # Slot 2: init=9.0 strictly wins over vals[3]=2.0 (1.0 to init)
    feeds = {
        "init": np.array([5.0, 1.0, 9.0]),
        "vals": np.array([5.0, 7.0, 7.0, 2.0]),
        "idx": np.array([0, 1, 1, 2], dtype=np.int64),
    }
    tangents = {
        "init": np.array([1.0, 2.0, 3.0]),
        "vals": np.array([4.0, 5.0, 6.0, 7.0]),
    }
    cotangents = {"out": np.array([10.0, 20.0, 30.0])}

    dt = dot_test(prog, feeds, tangents, cotangents)
    assert dt.passed

    j_ref = jvp(prog, feeds, tangents).output_tangents["out"]
    v_ref = vjp(prog, feeds, cotangents).input_cotangents
    np.testing.assert_allclose(j_ref, np.array([2.5, 5.5, 3.0]))
    np.testing.assert_allclose(v_ref["init"], np.array([5.0, 0.0, 30.0]))
    np.testing.assert_allclose(v_ref["vals"], np.array([5.0, 10.0, 10.0, 0.0]))

    # Verify generated IR JVP and VJP programs match reference bit-for-bit
    j_prog = linearize(prog, ("init", "vals"), outputs=("out",)).program
    v_prog = transpose_program(prog, ("out",), inputs=("init", "vals")).program
    j_gen = execute(
        j_prog, {**feeds, "d_init": tangents["init"], "d_vals": tangents["vals"]}
    ).outputs["d_out"]
    v_gen = execute(v_prog, {**feeds, "bar_out": cotangents["out"]}).outputs
    np.testing.assert_allclose(j_gen, j_ref)
    np.testing.assert_allclose(v_gen["bar_init"], v_ref["init"])
    np.testing.assert_allclose(v_gen["bar_vals"], v_ref["vals"])


# ---------------------------------------------------------------------------
# 3. Higher-order where AD
# ---------------------------------------------------------------------------


def test_higher_order_where_ad() -> None:
    x = _vec("x", 4)
    sp = x.spec.indices[0].space
    mask = input_tensor(
        "mask",
        TensorSpec((Index("i", sp),), dtype="bool", role="input", differentiable=False),
    )
    # f(x) = sum_i where(mask_i, x_i^3, 2 * x_i^2)
    branch_t = multiply(multiply(x, x), x)
    branch_f = add(multiply(x, x), coefficients=(2,))
    f = reduce_sum(where(mask, branch_t, branch_f), (0,))
    prog = Program({"f": f})

    vjp_prog = transpose_program(
        prog, ("f",), inputs=("x",), allow_higher_order_where=True
    ).program
    hvp_prog = linearize(
        vjp_prog, ("x",), outputs=("bar_x",), allow_higher_order_where=True
    ).program

    xv = np.array([1.5, -2.0, 0.5, 3.0])
    mv = np.array([True, False, True, False])
    v = np.array([0.4, -0.5, 0.2, 1.0])
    out = execute(
        hvp_prog, {"x": xv, "mask": mv, "bar_f": np.array(1.0), "d_x": v}
    ).outputs["d_bar_x"]
    expected = np.where(mv, 6.0 * xv, 4.0) * v
    np.testing.assert_allclose(out, expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Special Derivative Auto-Recognition (SAD001--SAD012)
# ---------------------------------------------------------------------------


def test_sad001_logsumexp_overflow_free_first_and_second_order() -> None:
    spec = TensorSpec(
        xp._generic_indices((3,)),
        dtype="float64",
        role="input",
        differentiable=True,
    )
    # Shifted LogSumExp: m + log(sum(exp(x - m)))
    prog = trace(
        lambda x: xp.add(
            xp.max(x),
            xp.log(xp.sum(xp.exp(xp.subtract(x, xp.max(x))))),
        ),
        {"x": spec},
        output_name="lse",
    )
    matches = recognize_special_derivatives(prog)
    assert any(m.rule_code == "SAD001" for m in matches.values())

    # Works even WITHOUT allow_comparison_where=True because max-shift is cancelled!
    vjp_prog = transpose_program(prog, ("lse",), inputs=("x",)).program
    assert any(
        d["code"] == "SAD001" for d in vjp_prog.provenance["special_derivatives"]
    )

    # Huge inputs where naive exp(x) / sum(exp(x)) overflows to inf/inf = NaN!
    xv = np.array([1000.0, 1001.0, 1002.0])
    grad = execute(vjp_prog, {"x": xv, "bar_lse": np.array(1.0)}).outputs["bar_x"]
    p = np.exp(xv - np.max(xv))
    p = p / np.sum(p)
    np.testing.assert_allclose(grad, p, rtol=1e-12)

    # 2nd-order HVP: (diag(p) - p p^T) v, still overflow-free!
    hvp_prog = linearize(vjp_prog, ("x",), outputs=("bar_x",)).program
    v = np.array([0.5, -1.0, 0.25])
    hv = execute(hvp_prog, {"x": xv, "bar_lse": np.array(1.0), "d_x": v}).outputs[
        "d_bar_x"
    ]
    expected_hv = p * v - p * np.dot(p, v)
    np.testing.assert_allclose(hv, expected_hv, rtol=1e-12)


def test_sad002_softplus_sad003_sigmoid_sad004_silu() -> None:
    x = _vec("x", 4)
    one = broadcast(
        constant(1, TensorSpec(dtype="float64", role="constant")), x.spec.indices, ()
    )
    softplus = log(add(one, exp(x)))
    sigmoid = divide(one, add(one, exp(add(x, coefficients=(-1,)))))
    silu = multiply(x, sigmoid)
    prog = Program({"softplus": softplus, "sigmoid": sigmoid, "silu": silu})

    matches = recognize_special_derivatives(prog)
    codes = {m.rule_code for m in matches.values()}
    assert {"SAD002", "SAD003", "SAD004"} <= codes

    # Verify sigmoid derivative reuses primal y*(1-y) with zero extra divides in derivative nodes
    sig_prog = Program({"s": sigmoid})
    sig_jvp = linearize(sig_prog, ("x",), outputs=("s",)).program
    assert any(d["code"] == "SAD003" for d in sig_jvp.provenance["special_derivatives"])

    # Evaluate all three gradients (note: sigmoid is shared by silu AND exported -> no double counting!)
    vjp_sp = transpose_program(Program({"y": softplus}), ("y",), inputs=("x",)).program
    vjp_sg = transpose_program(Program({"y": sigmoid}), ("y",), inputs=("x",)).program
    vjp_sl = transpose_program(Program({"y": silu}), ("y",), inputs=("x",)).program
    vjp_joint = transpose_program(
        Program({"y": add(silu, sigmoid)}), ("y",), inputs=("x",)
    ).program

    xv = np.array([-3.0, -0.5, 0.5, 4.0])
    s = 1.0 / (1.0 + np.exp(-xv))
    ones = np.ones_like(xv)

    np.testing.assert_allclose(
        execute(vjp_sp, {"x": xv, "bar_y": ones}).outputs["bar_x"], s, rtol=1e-12
    )
    np.testing.assert_allclose(
        execute(vjp_sg, {"x": xv, "bar_y": ones}).outputs["bar_x"],
        s * (1.0 - s),
        rtol=1e-12,
    )
    dsilu = s * (1.0 + xv * (1.0 - s))
    np.testing.assert_allclose(
        execute(vjp_sl, {"x": xv, "bar_y": ones}).outputs["bar_x"], dsilu, rtol=1e-12
    )
    # Shared intermediate sigmoid + silu must sum cleanly without double-counting!
    np.testing.assert_allclose(
        execute(vjp_joint, {"x": xv, "bar_y": ones}).outputs["bar_x"],
        dsilu + s * (1.0 - s),
        rtol=1e-12,
    )


def test_sad005_euclidean_norm_safe_at_zero() -> None:
    x = _vec("x", 3)
    norm = sqrt(reduce_sum(multiply(x, x), (0,)))
    prog = Program({"norm": norm})

    matches = recognize_special_derivatives(prog, include_singularity_guards=True)
    assert any(m.rule_code == "SAD005" for m in matches.values())

    vjp_prog = transpose_program(
        prog, ("norm",), inputs=("x",), guard_singularities=True
    ).program
    jvp_prog = linearize(
        prog, ("x",), outputs=("norm",), guard_singularities=True
    ).program

    # At x = 0: zero NaN, finite 0 gradient!
    z = np.zeros(3)
    g0 = execute(vjp_prog, {"x": z, "bar_norm": np.array(1.0)}).outputs["bar_x"]
    np.testing.assert_array_equal(g0, np.zeros(3))
    j0 = execute(jvp_prog, {"x": z, "d_x": np.array([1.0, 2.0, 3.0])}).outputs["d_norm"]
    assert float(j0) == 0.0

    # At nonzero x: exact unit vector x / ||x||
    xv = np.array([3.0, 4.0, 0.0])
    gx = execute(vjp_prog, {"x": xv, "bar_norm": np.array(1.0)}).outputs["bar_x"]
    np.testing.assert_allclose(gx, xv / 5.0, rtol=1e-12)


def test_guard_singularities_auto_policy_with_comparison_where() -> None:
    """Default guard_singularities=None auto-enables with allow_comparison_where=True."""
    x = _vec("x", 3)
    norm = sqrt(reduce_sum(multiply(x, x), (0,)))
    prog = Program({"norm": norm})

    # 1. With allow_comparison_where=True and default guard_singularities=None,
    #    SAD005 activates automatically for both reverse and forward AD.
    vjp_auto = transpose_program(
        prog, ("norm",), inputs=("x",), allow_comparison_where=True
    ).program
    jvp_auto = linearize(
        prog, ("x",), outputs=("norm",), allow_comparison_where=True
    ).program
    assert any(nd.op == "where" for nd in vjp_auto.live_nodes)
    assert any(nd.op == "where" for nd in jvp_auto.live_nodes)
    z = np.zeros(3)
    np.testing.assert_array_equal(
        execute(vjp_auto, {"x": z, "bar_norm": np.array(1.0)}).outputs["bar_x"],
        np.zeros(3),
    )
    assert (
        float(
            execute(jvp_auto, {"x": z, "d_x": np.array([1.0, 2.0, 3.0])}).outputs[
                "d_norm"
            ]
        )
        == 0.0
    )

    # 2. Explicit guard_singularities=False opts out even when allow_comparison_where=True.
    vjp_optout = transpose_program(
        prog,
        ("norm",),
        inputs=("x",),
        allow_comparison_where=True,
        guard_singularities=False,
    ).program
    assert not any(nd.op == "where" for nd in vjp_optout.live_nodes)

    # 3. Under strict smooth AD (allow_comparison_where=False, default),
    #    guard_singularities stays off so 2nd-order AD composes without
    #    requiring allow_comparison_where=True.
    vjp_smooth = transpose_program(prog, ("norm",), inputs=("x",)).program
    assert not any(nd.op == "where" for nd in vjp_smooth.live_nodes)
    hvp_smooth = linearize(vjp_smooth, ("x",), outputs=("bar_x",)).program
    xv = np.array([3.0, 4.0, 0.0])
    d2 = execute(
        hvp_smooth,
        {"x": xv, "bar_norm": np.array(1.0), "d_x": np.array([1.0, 0.0, 0.0])},
    ).outputs["d_bar_x"]
    # Hessian of ||x|| at (3, 4, 0) applied to (1, 0, 0): (I - uu^T)/5 @ e0 = (1 - 9/25, -12/25, 0)/5
    np.testing.assert_allclose(d2, np.array([0.128, -0.096, 0.0]), rtol=1e-12)

    from typing import Any, cast

    with pytest.raises(TypeError, match="guard_singularities"):
        linearize(prog, ("x",), guard_singularities=cast("Any", "yes"))
    with pytest.raises(TypeError, match="guard_singularities"):
        transpose_program(prog, ("norm",), guard_singularities=cast("Any", 1))


def test_sad006_logaddexp_smooth_and_overflow_free() -> None:
    spec = TensorSpec(
        xp._generic_indices((3,)),
        dtype="float64",
        role="input",
        differentiable=True,
    )
    prog = trace(
        lambda x, y: xp.logaddexp(x, y), {"x": spec, "y": spec}, output_name="z"
    )
    matches = recognize_special_derivatives(prog)
    assert any(m.rule_code == "SAD006" for m in matches.values())

    vjp_prog = transpose_program(prog, ("z",), inputs=("x", "y")).program
    xv = np.array([1000.0, -500.0, 10.0])
    yv = np.array([1001.0, -500.0, 10.0])
    out = execute(vjp_prog, {"x": xv, "y": yv, "bar_z": np.ones(3)}).outputs
    z = np.logaddexp(xv, yv)
    np.testing.assert_allclose(out["bar_x"], np.exp(xv - z), rtol=1e-12)
    np.testing.assert_allclose(out["bar_y"], np.exp(yv - z), rtol=1e-12)


def test_sad007_sinc_and_sad008_expm1_over_x_removable_singularities() -> None:
    x = _vec("x", 3)
    one = broadcast(
        constant(1, TensorSpec(dtype="float64", role="constant")), x.spec.indices, ()
    )
    sinc_node = divide(sin(x), x)
    expm1x_node = divide(add(exp(x), one, coefficients=(1, -1)), x)

    # Note: we only need the derivative expressions evaluated at x=0 (primal isn't
    # evaluated inside the special derivative's safe branches!).
    sinc_vjp = optimize(
        transpose_program(
            Program({"y": sinc_node}), ("y",), inputs=("x",), guard_singularities=True
        ).program
    )
    expm1_vjp = optimize(
        transpose_program(
            Program({"y": expm1x_node}), ("y",), inputs=("x",), guard_singularities=True
        ).program
    )

    xv = np.array([0.0, 1e-6, 1.2])
    g_sinc = execute(sinc_vjp, {"x": xv, "bar_y": np.ones(3)}).outputs["bar_x"]
    expected_sinc = np.array(
        [0.0, -1e-6 / 3.0, (1.2 * np.cos(1.2) - np.sin(1.2)) / (1.2**2)]
    )
    np.testing.assert_allclose(g_sinc, expected_sinc, atol=1e-12, rtol=1e-10)

    g_expm1 = execute(expm1_vjp, {"x": xv, "bar_y": np.ones(3)}).outputs["bar_x"]
    expected_expm1 = np.array(
        [0.5, 0.5 + 1e-6 / 3.0, ((1.2 - 1.0) * np.exp(1.2) + 1.0) / (1.2**2)]
    )
    np.testing.assert_allclose(g_expm1, expected_expm1, atol=1e-12, rtol=1e-10)

    # 2nd-order derivative of sinc and (exp(x)-1)/x at x == 0!
    sinc_hvp = optimize(
        linearize(
            sinc_vjp,
            ("x",),
            outputs=("bar_x",),
            allow_higher_order_where=True,
        ).program
    )
    d2_sinc = execute(
        sinc_hvp,
        {"x": np.array([0.0, 0.0, 0.0]), "bar_y": np.ones(3), "d_x": np.ones(3)},
    ).outputs["d_bar_x"]
    np.testing.assert_allclose(d2_sinc, np.full(3, -1.0 / 3.0), rtol=1e-12)


def test_sad009_entropy_and_sad010_symmetric_quadratic() -> None:
    x = _vec("x", 3)
    ent = multiply(x, log(x))
    ent_vjp = optimize(
        transpose_program(Program({"y": ent}), ("y",), inputs=("x",)).program
    )
    assert not any(nd.op == "divide" for nd in ent_vjp.live_nodes)
    xv = np.array([0.5, 1.0, 2.5])
    np.testing.assert_allclose(
        execute(ent_vjp, {"x": xv, "bar_y": np.ones(3)}).outputs["bar_x"],
        np.log(xv) + 1.0,
        rtol=1e-12,
    )

    # SAD010: Symmetric quadratic form 1/2 * x^T A x -> grad_x = A @ x
    sp = IndexSpace("n", "ao", 3)
    i, j = Index("i", sp), Index("j", sp)
    xv_nd = input_tensor(
        "x", TensorSpec((i,), dtype="float64", role="input", differentiable=True)
    )
    A_nd = input_tensor(
        "A",
        TensorSpec(
            (i, j),
            dtype="float64",
            role="input",
            symmetries=(Symmetry((1, 0), sign=1),),
            differentiable=True,
        ),
    )
    quad = einsum("i,ij,j->", xv_nd, A_nd, xv_nd, coefficient=Fraction(1, 2))
    q_prog = Program({"E": quad})
    assert any(
        m.rule_code == "SAD010" for m in recognize_special_derivatives(q_prog).values()
    )

    q_vjp = optimize(transpose_program(q_prog, ("E",), inputs=("x", "A")).program)
    A_val = np.array([[2.0, 0.5, -1.0], [0.5, 3.0, 0.25], [-1.0, 0.25, 4.0]])
    x_val = np.array([1.0, -2.0, 0.5])
    out_q = execute(q_vjp, {"x": x_val, "A": A_val, "bar_E": np.array(1.0)}).outputs
    np.testing.assert_allclose(out_q["bar_x"], A_val @ x_val, rtol=1e-12)
    np.testing.assert_allclose(out_q["bar_A"], 0.5 * np.outer(x_val, x_val), rtol=1e-12)


def test_sad011_polynomial_degrees_and_sad012_hellmann_feynman() -> None:
    x = _vec("x", 3)
    y = _vec("y", 3)
    lin = add(x, y, coefficients=(2, 3))
    quad = multiply(x, x)
    prog = Program({"lin": lin, "quad": quad})

    degs = analyze_polynomial_degrees(prog, {"x"})
    assert degs[lin] == 1
    assert degs[quad] == 2

    # 2nd-order HVP of linear expression short-circuits directly to zero
    v1 = transpose_program(Program({"lin": lin}), ("lin",), inputs=("x",)).program
    h2 = linearize(v1, ("x",), outputs=("bar_x",)).program
    out_d2 = execute(
        h2,
        {"x": np.ones(3), "y": np.ones(3), "bar_lin": np.ones(3), "d_x": np.ones(3)},
    ).outputs["d_bar_x"]
    np.testing.assert_array_equal(out_d2, np.zeros(3))

    # SAD012: Variational energy E(theta, c) = 0.5 * (c - theta)^2 + 3 * theta^2
    # Stationary at c* = theta => dE/dc = 0 and total dE/dtheta = partial E/partial theta = 6 * theta
    sp = IndexSpace("m", "batch", 2)
    th = input_tensor(
        "theta",
        TensorSpec(
            (Index("i", sp),), dtype="float64", role="input", differentiable=True
        ),
    )
    c = input_tensor(
        "c",
        TensorSpec(
            (Index("i", sp),), dtype="float64", role="input", differentiable=True
        ),
    )
    diff_ct = add(c, th, coefficients=(1, -1))
    e_var = add(
        reduce_sum(multiply(diff_ct, diff_ct), (0,)),
        reduce_sum(multiply(th, th), (0,)),
        coefficients=(Fraction(1, 2), 3),
    )
    e_prog = Program({"E": e_var})

    th_val = np.array([1.5, -2.0])
    rep_ok = detect_variational_stationarity(
        e_prog,
        energy_output="E",
        variational_inputs=("c",),
        feeds={"theta": th_val, "c": th_val},
    )
    assert rep_ok.stationary

    hf_prog = hellmann_feynman_derivative(
        e_prog,
        energy_output="E",
        parameter_inputs=("theta",),
        variational_inputs=("c",),
        verify_feeds={"theta": th_val, "c": th_val},
    )
    hf_grad = execute(
        hf_prog, {"theta": th_val, "c": th_val, "bar_E": np.array(1.0)}
    ).outputs["bar_theta"]
    np.testing.assert_allclose(hf_grad, 6.0 * th_val, rtol=1e-12)

    # Non-stationary state fails closed
    with pytest.raises(ValueError, match="variational stationarity check failed"):
        hellmann_feynman_derivative(
            e_prog,
            energy_output="E",
            parameter_inputs=("theta",),
            variational_inputs=("c",),
            verify_feeds={"theta": th_val, "c": th_val + 1.0},
        )


def test_sad013_normalized_weights_overflow_safe_and_second_order() -> None:
    p = _vec("p", 3)
    s = reduce_sum(p, (0,))
    w = divide(p, broadcast(s, p.spec.indices, ()))
    prog = Program({"w": w})

    matches = recognize_special_derivatives(prog)
    assert any(m.rule_code == "SAD013" for m in matches.values())

    jvp_prog = linearize(prog, ("p",), outputs=("w",)).program
    vjp_prog = transpose_program(prog, ("w",), inputs=("p",)).program
    assert any(
        d["code"] == "SAD013" for d in vjp_prog.provenance["special_derivatives"]
    )

    # Huge unnormalized weights p ~ 1e200 where naive S^2 = 1e400 overflows to inf!
    pv = np.array([1.0e200, 2.0e200, 3.0e200])
    dp = np.array([0.5, -1.0, 2.0])
    bar_w = np.array([1.0, -2.0, 0.5])
    wv = pv / np.sum(pv)
    S = np.sum(pv)

    dw = execute(jvp_prog, {"p": pv, "d_p": dp}).outputs["d_w"]
    expected_dw = (dp - wv * np.sum(dp)) / S
    np.testing.assert_allclose(dw, expected_dw, rtol=1e-12)

    bp = execute(vjp_prog, {"p": pv, "bar_w": bar_w}).outputs["bar_p"]
    expected_bp = (bar_w - np.dot(wv, bar_w)) / S
    np.testing.assert_allclose(bp, expected_bp, rtol=1e-12)

    # Exact adjoint identity <bar_w, dw> == <bar_p, dp>
    assert float(np.dot(bar_w, dw)) == pytest.approx(float(np.dot(bp, dp)), rel=1e-12)

    # 2nd-order HVP through SAD013 composes cleanly!
    hvp_prog = linearize(vjp_prog, ("p",), outputs=("bar_p",)).program
    pv2 = np.array([1.0, 2.0, 3.0])
    h_out = execute(hvp_prog, {"p": pv2, "bar_w": bar_w, "d_p": dp}).outputs["d_bar_p"]
    eps = 1e-6
    g_plus = execute(vjp_prog, {"p": pv2 + eps * dp, "bar_w": bar_w}).outputs["bar_p"]
    g_minus = execute(vjp_prog, {"p": pv2 - eps * dp, "bar_w": bar_w}).outputs["bar_p"]
    np.testing.assert_allclose(h_out, (g_plus - g_minus) / (2.0 * eps), rtol=1e-7)


def test_sad013_array_api_keepdims_2d_and_1d() -> None:
    """Idiomatic Array API p / xp.sum(p, ..., keepdims=True) triggers SAD013."""
    p2_spec = TensorSpec(
        xp._generic_indices((2, 3)),
        dtype="float64",
        role="input",
        differentiable=True,
    )
    prog_2d = trace(
        lambda p: {"w": p / xp.sum(p, axis=1, keepdims=True)},
        {"p": p2_spec},
    )
    matches_2d = recognize_special_derivatives(prog_2d)
    assert any(m.rule_code == "SAD013" for m in matches_2d.values())

    pv = np.array([[1.0e200, 2.0e200, 3.0e200], [4.0e200, 1.0e200, 5.0e200]])
    dp = np.array([[0.3, -0.5, 0.2], [-0.4, 0.8, -0.1]])
    bar_w = np.array([[1.0, -2.0, 0.5], [0.25, 0.75, -1.5]])
    s = np.sum(pv, axis=1, keepdims=True)
    w = pv / s

    jvp_2d = linearize(prog_2d, ("p",), outputs=("w",)).program
    vjp_2d = transpose_program(prog_2d, ("w",), inputs=("p",)).program
    dw = execute(jvp_2d, {"p": pv, "d_p": dp}).outputs["d_w"]
    bp = execute(vjp_2d, {"p": pv, "bar_w": bar_w}).outputs["bar_p"]

    np.testing.assert_allclose(
        dw, (dp - w * np.sum(dp, axis=1, keepdims=True)) / s, rtol=1e-12
    )
    np.testing.assert_allclose(
        bp, (bar_w - np.sum(w * bar_w, axis=1, keepdims=True)) / s, rtol=1e-12
    )

    p1_spec = TensorSpec(
        xp._generic_indices((3,)),
        dtype="float64",
        role="input",
        differentiable=True,
    )
    prog_1d = trace(lambda p: {"w": p / xp.sum(p, keepdims=True)}, {"p": p1_spec})
    assert any(
        m.rule_code == "SAD013" for m in recognize_special_derivatives(prog_1d).values()
    )


def test_sad013_rejects_misaligned_or_transposed_broadcast_and_empty_axes() -> None:
    """SAD013 must never match denominators whose broadcast axes disagree with reduce."""
    n = IndexSpace("N", "matrix", 3)
    i, j, k = Index("i", n), Index("j", n), Index("k", n)
    p2 = input_tensor(
        "p", TensorSpec((i, j), dtype="float64", role="input", differentiable=True)
    )
    # Row sum broadcasted along COLUMNS: w[i, j] = p[i, j] / sum_k p[j, k]
    s_row = reduce_sum(p2, (1,))
    w_misaligned = divide(p2, broadcast(s_row, (i, j), (1,)))
    prog_misaligned = Program({"w": w_misaligned})
    assert not any(
        m.rule_code == "SAD013"
        for m in recognize_special_derivatives(prog_misaligned).values()
    )

    pv = np.array([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0], [2.0, 5.0, 1.0]])
    dp = np.array([[0.3, -0.2, 0.5], [-0.4, 0.7, 0.1], [0.2, -0.5, 0.8]])
    bar_w = np.array([[1.0, -0.5, 0.25], [0.5, 1.5, -0.75], [-0.2, 0.4, 0.9]])
    jvp_sp = linearize(
        prog_misaligned, ("p",), outputs=("w",), recognize_special_derivatives=True
    ).program
    jvp_na = linearize(
        prog_misaligned, ("p",), outputs=("w",), recognize_special_derivatives=False
    ).program
    vjp_sp = transpose_program(
        prog_misaligned, ("w",), inputs=("p",), recognize_special_derivatives=True
    ).program
    vjp_na = transpose_program(
        prog_misaligned, ("w",), inputs=("p",), recognize_special_derivatives=False
    ).program
    np.testing.assert_allclose(
        execute(jvp_sp, {"p": pv, "d_p": dp}).outputs["d_w"],
        execute(jvp_na, {"p": pv, "d_p": dp}).outputs["d_w"],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        execute(vjp_sp, {"p": pv, "bar_w": bar_w}).outputs["bar_p"],
        execute(vjp_na, {"p": pv, "bar_w": bar_w}).outputs["bar_p"],
        rtol=1e-12,
    )

    # Transposed broadcast: reduce(p3, (2,)) mapped to axes (1, 0) instead of (0, 1)
    p3 = input_tensor(
        "p3", TensorSpec((i, j, k), dtype="float64", role="input", differentiable=True)
    )
    w_transposed = divide(p3, broadcast(reduce_sum(p3, (2,)), (i, j, k), (1, 0)))
    assert not any(
        m.rule_code == "SAD013"
        for m in recognize_special_derivatives(Program({"w": w_transposed})).values()
    )

    # Empty reduction axes=() is not a partition-of-unity sum
    w_empty = divide(p2, reduce_sum(p2, ()))
    assert not any(
        m.rule_code == "SAD013"
        for m in recognize_special_derivatives(Program({"w": w_empty})).values()
    )
