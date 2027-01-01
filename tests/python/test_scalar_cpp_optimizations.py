"""Tests for scalar C++/CUDA codegen optimizations, expm1/log1p, rational-power CSE, and hessian_program."""

from __future__ import annotations

import ctypes as ct
import math
import re
import shutil
import subprocess
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.array_api import SymbolicArray, trace
from generative_compiler.array_api import namespace as xp
from generative_compiler.tensor import (
    Program,
    TensorSpec,
    add,
    canonicalize_rational_powers,
    constant,
    divide,
    emit_scalar_cpp,
    emit_scalar_pointwise_kernel,
    execute,
    expm1,
    hessian_program,
    input_tensor,
    jvp,
    log1p,
    multiply,
    power,
    prune_ad_zero_branches,
    scaled_bilinear,
    vjp,
)
from generative_compiler.tensor.scalar_cpp import measure_peak_live_vars

if TYPE_CHECKING:
    from pathlib import Path


def _compile_so(
    tmp_path: Path, name: str, source: str, extra_flags: list[str] | None = None
) -> Path:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    assert compiler is not None
    cpp_path = tmp_path / f"{name}.cpp"
    so_path = tmp_path / f"{name}.so"
    cpp_path.write_text(source)
    cmd = [
        compiler,
        "-std=c++20",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-shared",
        "-fPIC",
        *(extra_flags or []),
        str(cpp_path),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    return so_path


def test_expm1_and_log1p_native_ir_accuracy_and_ad() -> None:
    """Native expm1/log1p avoid cancellation near zero and differentiate accurately."""
    sp = TensorSpec((), role="parameter", differentiable=True)
    prog = trace(
        lambda x: {"e": xp.expm1(x), "l": xp.log1p(x)},
        {"x": sp},
    )
    ops = {nd.op for nd in prog.live_nodes}
    assert "expm1" in ops
    assert "log1p" in ops

    # Tiny x where naive exp(x) - 1 and log(1 + x) lose 14+ digits.
    tiny = np.array(1.0e-14, dtype=np.float64)
    res = execute(prog, {"x": tiny}).outputs
    np.testing.assert_allclose(res["e"], np.expm1(tiny), rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(res["l"], np.log1p(tiny), rtol=1e-15, atol=0.0)

    # Domain check on log1p(x <= -1).
    with pytest.raises(ValueError, match="log1p"):
        execute(prog, {"x": np.array(-1.0, dtype=np.float64)})

    # JVP / VJP / symbolic reverse-mode AD parity.
    x_val = np.array(0.35, dtype=np.float64)
    dx_val = np.array(1.7, dtype=np.float64)
    jvp_out = jvp(prog, {"x": x_val}, {"x": dx_val}).output_tangents
    np.testing.assert_allclose(jvp_out["e"], math.exp(0.35) * 1.7, rtol=1e-14)
    np.testing.assert_allclose(jvp_out["l"], 1.7 / 1.35, rtol=1e-14)

    vjp_out = vjp(
        prog, {"x": x_val}, {"e": np.array(2.0), "l": np.array(3.0)}
    ).input_cotangents
    np.testing.assert_allclose(
        vjp_out["x"], 2.0 * math.exp(0.35) + 3.0 / 1.35, rtol=1e-14
    )

    # 2nd-order Hessian via hessian_program.
    obj = Program(
        {"f": add(expm1(input_tensor("x", sp)), log1p(input_tensor("x", sp)))}
    )
    hess = hessian_program(obj, "f", ("x",))
    h_out = execute(hess, {"x": x_val}).outputs
    np.testing.assert_allclose(
        h_out["f"], math.expm1(0.35) + math.log1p(0.35), rtol=1e-14
    )
    np.testing.assert_allclose(h_out["v_x"], math.exp(0.35) + 1.0 / 1.35, rtol=1e-14)
    np.testing.assert_allclose(
        h_out["v2_x_x"], math.exp(0.35) - 1.0 / (1.35 * 1.35), rtol=1e-14
    )


def test_canonicalize_rational_powers_and_prune_scaled_bilinear() -> None:
    """AD-derived fractional powers share a single cbrt/sqrt and AD zeros fold cleanly."""
    sp = TensorSpec((), role="parameter", differentiable=True)
    x = input_tensor("x", sp)
    y = input_tensor("y", sp)
    # Mix of x^(4/3), x^(-2/3), y^(3/2), and division creating scaled_bilinear in VJP.
    expr = add(
        divide(power(x, Fraction(4, 3)), add(constant(1), power(y, Fraction(3, 2)))),
        multiply(power(x, Fraction(-2, 3)), power(y, Fraction(-1, 4))),
    )
    hess = hessian_program(Program({"f": expr}), "f", ("x", "y"))

    # All power nodes remaining after canonicalization must be elementary cbrt (1/3).
    rem_powers = [nd for nd in hess.live_nodes if nd.op == "power"]
    for nd in rem_powers:
        assert Fraction(*nd.attrs["exponent"]) == Fraction(1, 3)

    # Also test canonicalize_rational_powers directly on q=6 exponent.
    p6 = canonicalize_rational_powers(Program({"out": power(x, Fraction(-5, 6))}))
    val = execute(p6, {"x": np.array(2.3)}).outputs["out"]
    np.testing.assert_allclose(val, 2.3 ** (-5.0 / 6.0), rtol=1e-14)

    # Verify scaled_bilinear AD-zero pruning drops dead zero-add nodes.
    zero_like = add(x, x, coefficients=(0, 0))
    sb_prog = Program(
        {
            "half": scaled_bilinear(zero_like, zero_like, x, y, y, y),
            "full_zero": scaled_bilinear(zero_like, x, y, zero_like, y, y),
        }
    )
    pruned = prune_ad_zero_branches(sb_prog)
    assert pruned.outputs["full_zero"].op == "constant"
    assert pruned.outputs["half"].inputs[0].op == "constant"

    # Numerical check of hessian_program against central finite differences.
    xv, yv = 1.7, 0.9
    h = 1.0e-5
    got = execute(hess, {"x": np.array(xv), "y": np.array(yv)}).outputs
    primal_p = Program({"f": expr})

    def _eval(a: float, b: float) -> float:
        return float(
            execute(primal_p, {"x": np.array(a), "y": np.array(b)}).outputs["f"]
        )

    fd_x = (_eval(xv + h, yv) - _eval(xv - h, yv)) / (2 * h)
    fd_y = (_eval(xv, yv + h) - _eval(xv, yv - h)) / (2 * h)
    fd_xx = (_eval(xv + h, yv) - 2 * _eval(xv, yv) + _eval(xv - h, yv)) / (h * h)
    fd_xy = (
        _eval(xv + h, yv + h)
        - _eval(xv + h, yv - h)
        - _eval(xv - h, yv + h)
        + _eval(xv - h, yv - h)
    ) / (4 * h * h)
    np.testing.assert_allclose(got["v_x"], fd_x, rtol=1e-7)
    np.testing.assert_allclose(got["v_y"], fd_y, rtol=1e-7)
    np.testing.assert_allclose(got["v2_x_x"], fd_xx, rtol=1e-5)
    np.testing.assert_allclose(got["v2_x_y"], fd_xy, rtol=1e-5)


def _trace_pbe_like_xc() -> Program:
    """Realistic PBE-like XC functional exercising cbrt, sqrt, expm1, log1p, and AD divisions."""
    sp = TensorSpec((), dtype="float64", role="parameter", differentiable=True)

    def fn(n: SymbolicArray, sigma: SymbolicArray) -> SymbolicArray:
        n_pos = Fraction(1, 2) * (n + xp.sqrt(n * n + Fraction(1, 10**16))) + Fraction(
            1, 10**20
        )
        n2 = n_pos * n_pos
        n6 = n2 * (n2 * n2)
        w = n6 / (n6 + Fraction(1, 10**26))
        rs = xp.pow(Fraction(3, 12) / n_pos, Fraction(1, 3))
        rtrs = xp.sqrt(rs)
        q1 = (
            Fraction(2, 10)
            * rtrs
            * (Fraction(75, 10) + rtrs * (Fraction(35, 10) + rtrs))
        )
        ec0 = -Fraction(2, 10) * (1 + Fraction(2, 10) * rs) * xp.log1p(1 / q1)
        s2 = w * (sigma * (rs / n_pos) * (rs / n_pos))
        fx = 1 + (Fraction(22, 100) * s2) / (1 + Fraction(27, 100) * s2)
        ex = w * n_pos * (-Fraction(74, 100) / rs) * fx
        y = (-ec0) / Fraction(31, 1000)
        a_pbe = Fraction(66, 1000) / (Fraction(31, 1000) * xp.expm1(y))
        t2 = w * (sigma * rs) / (n_pos * n_pos)
        at2 = a_pbe * t2
        denom = 1 + at2 + at2 * at2
        h_pbe = Fraction(31, 1000) * xp.log1p(
            (Fraction(66, 1000) * t2 * (1 + at2)) / (Fraction(31, 1000) * denom)
        )
        return ex + w * n_pos * (ec0 + h_pbe)

    primal = trace(fn, {"n": sp, "sigma": sp}, output_name="e_xc")
    return hessian_program(primal, "e_xc", ("n", "sigma"))


def test_scalar_cpp_optimizations_zero_warnings_and_numerical_parity(
    tmp_path: Path,
) -> None:
    """Verify check dedup, reciprocal CSE, inline constants, dead-local pruning, and min_register."""
    prog = _trace_pbe_like_xc()
    inputs = ("n", "sigma")
    outputs = ("e_xc", "v_n", "v_sigma", "v2_n_n", "v2_n_sigma", "v2_sigma_sigma")

    baseline_src = emit_scalar_cpp(
        prog,
        function_name="xc_base",
        input_order=inputs,
        output_order=outputs,
        direct_scaled_bilinear=True,
        check_intermediates=False,
        ordered_native_sums=True,
        fused_accumulation=True,
    )
    opt_src = emit_scalar_cpp(
        prog,
        function_name="xc_opt",
        input_order=inputs,
        output_order=outputs,
        direct_scaled_bilinear=True,
        check_intermediates=False,
        ordered_native_sums=True,
        fused_accumulation=True,
        deduplicate_checks=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
        schedule="min_register",
    )
    simd_src = emit_scalar_cpp(
        prog,
        function_name="xc_simd",
        input_order=inputs,
        output_order=outputs,
        direct_scaled_bilinear=True,
        check_intermediates=False,
        caller_owned_checks=True,
        ordered_native_sums=True,
        fused_accumulation=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
        rational_power_lowering=True,
        schedule="min_register",
    )

    # 1. Check deduplication eliminates redundant `== 0.0 || == 0.0` and reduces guard count.
    assert "||" not in "\n".join(
        line for line in opt_src.splitlines() if "== 0.0" in line
    )
    assert opt_src.count("return false;") < baseline_src.count("return false;")

    # 2. Reciprocal CSE strictly reduces division count.
    assert opt_src.count(" / ") < baseline_src.count(" / ")

    # 3. Inline constants removes standalone `const double vN = 0x...;` declarations.
    const_decls_opt = re.findall(r"const double v\d+ = -?0x[0-9a-fp+\-.]+;", opt_src)
    assert len(const_decls_opt) == 0

    # 4. Caller-owned SIMD mode has zero early return-false branches and zero std::pow calls.
    assert "return false;" not in simd_src
    assert "std::pow(" not in simd_src
    assert "std::cbrt(" in simd_src
    assert "std::expm1(" in simd_src
    assert "std::log1p(" in simd_src

    # 5. min_register scheduling lowers peak live temporaries vs canonical order.
    from generative_compiler.tensor.optimize import prepare_for_backend
    from generative_compiler.tensor.scalar_cpp import _schedule_min_register

    prep = prepare_for_backend(prog, "scalar")
    out_set = set(prep.outputs.values())
    peak_canon = measure_peak_live_vars(prep.live_nodes, out_set, inline_constants=True)
    sched_min = _schedule_min_register(
        prep.live_nodes, out_set, set(), inline_constants=True
    )
    peak_min = measure_peak_live_vars(sched_min, out_set, inline_constants=True)
    assert peak_min <= peak_canon

    # 6. Compile optimized variants strictly under -Wall -Wextra -Wpedantic -Werror
    #    (0 unused-variable warnings!), and baseline separately (without prune_dead_locals).
    base_so = _compile_so(
        tmp_path,
        "pbe_base",
        "#include <cmath>\n"
        + baseline_src
        + '\nextern "C" int run_base(double n, double s, double* o) { return xc_base(n, s, o[0], o[1], o[2], o[3], o[4], o[5]); }\n',
        extra_flags=["-Wno-unused-variable", "-Wno-unused-but-set-variable"],
    )
    opt_so = _compile_so(
        tmp_path,
        "pbe_opt_parity",
        "#include <cmath>\n"
        + opt_src
        + "\n"
        + simd_src
        + """
extern "C" {
int run_opt(double n, double s, double* o) {
  return xc_opt(n, s, o[0], o[1], o[2], o[3], o[4], o[5]);
}
int run_simd(double n, double s, double* o) {
  return xc_simd(n, s, o[0], o[1], o[2], o[3], o[4], o[5]);
}
}
""",
    )
    lib_base = ct.CDLL(str(base_so))
    lib_opt = ct.CDLL(str(opt_so))
    lib_base.run_base.argtypes = [ct.c_double, ct.c_double, ct.POINTER(ct.c_double)]
    lib_base.run_base.restype = ct.c_int
    for fn_name in ("run_opt", "run_simd"):
        fn = getattr(lib_opt, fn_name)
        fn.argtypes = [ct.c_double, ct.c_double, ct.POINTER(ct.c_double)]
        fn.restype = ct.c_int

    for n_val, s_val in [(0.05, 1e-4), (0.5, 0.2), (3.2, 4.5), (1e-5, 1e-9)]:
        o_base = (ct.c_double * 6)()
        o_opt = (ct.c_double * 6)()
        o_simd = (ct.c_double * 6)()
        assert lib_base.run_base(n_val, s_val, o_base) == 1
        assert lib_opt.run_opt(n_val, s_val, o_opt) == 1
        assert lib_opt.run_simd(n_val, s_val, o_simd) == 1
        np.testing.assert_allclose(list(o_opt), list(o_base), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(list(o_simd), list(o_base), rtol=1e-12, atol=1e-14)


def test_caller_owned_checks_rational_power_lowering_flag(
    tmp_path: Path,
) -> None:
    """Under caller_owned_checks=True, default preserves pow semantics while rational_power_lowering=True uses sqrt/cbrt."""
    x = input_tensor("x", TensorSpec((), role="input"))
    prog = Program({"p32": power(x, Fraction(3, 2)), "p13": power(x, Fraction(1, 3))})
    default_caller = emit_scalar_cpp(
        prog,
        function_name="f_def",
        output_order=("p32", "p13"),
        caller_owned_checks=True,
    )
    assert "std::pow(" in default_caller
    assert "std::cbrt(" not in default_caller

    pos_caller = emit_scalar_cpp(
        prog,
        function_name="f_pos",
        output_order=("p32", "p13"),
        caller_owned_checks=True,
        rational_power_lowering=True,
    )
    assert "std::sqrt(" in pos_caller
    assert "std::cbrt(" in pos_caller
    assert "std::pow(" not in pos_caller

    harness = (
        "#include <cmath>\n"
        + default_caller
        + "\n"
        + pos_caller
        + '\nextern "C" void run_def(double x, double* a, double* b) { f_def(x, *a, *b); }\n'
        + 'extern "C" void run_pos(double x, double* a, double* b) { f_pos(x, *a, *b); }\n'
    )
    so = _compile_so(tmp_path, "even_pow", harness)
    lib = ct.CDLL(str(so))
    for fn_name in ("run_def", "run_pos"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ct.c_double, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)]
    a, b = ct.c_double(), ct.c_double()
    lib.run_def(-1.0, ct.byref(a), ct.byref(b))
    assert math.isnan(a.value) and math.isnan(b.value)
    lib.run_pos(8.0, ct.byref(a), ct.byref(b))
    np.testing.assert_allclose(a.value, 8.0**1.5, rtol=1e-14)
    np.testing.assert_allclose(b.value, 2.0, rtol=1e-14)


def test_review_edge_cases_underflow_linear_hessian_subnormals_and_const_kernel(
    tmp_path: Path,
) -> None:
    """Cover IEEE-754 underflow, linear Hessian variables, subnormal reciprocals, and 0-input kernels."""
    from generative_compiler.tensor import exp, log

    sp = TensorSpec((), role="parameter", differentiable=True)
    x = input_tensor("x", sp)
    y = input_tensor("y", sp)

    # 1. Underflow soundness: exp(-1000.0) underflows to 0.0 -> log(exp(-1000.0)) must fail!
    prog_uf = Program({"out": exp(log(exp(x)))})
    uf_src = emit_scalar_cpp(
        prog_uf,
        function_name="uf_check",
        check_intermediates=False,
        deduplicate_checks=True,
    )
    so_uf = _compile_so(
        tmp_path,
        "uf_check",
        "#include <cmath>\n"
        + uf_src
        + '\nextern "C" int run(double x, double* o) { return uf_check(x, *o); }\n',
    )
    run_uf = ct.CDLL(str(so_uf)).run
    run_uf.argtypes = [ct.c_double, ct.POINTER(ct.c_double)]
    run_uf.restype = ct.c_int
    out_v = ct.c_double(-9.0)
    assert run_uf(-1000.0, ct.byref(out_v)) == 0
    assert out_v.value == -9.0

    # 2. Linear/constant 1st-derivative variables in hessian_program do not crash.
    lin_prog = Program({"f": add(multiply(x, x), add(y, coefficients=(2,)))})
    lin_hess = hessian_program(lin_prog, "f", ("x", "y"))
    h_vals = execute(lin_hess, {"x": np.array(3.0), "y": np.array(5.0)}).outputs
    assert float(h_vals["v_x"]) == 6.0
    assert float(h_vals["v_y"]) == 2.0
    assert float(h_vals["v2_x_x"]) == 2.0
    assert float(h_vals["v2_x_y"]) == 0.0
    assert float(h_vals["v2_y_y"]) == 0.0

    # 3. Output-name collision in hessian_program raises ValueError.
    with pytest.raises(ValueError, match="collision"):
        hessian_program(Program({"v_x": multiply(x, x)}), "v_x", ("x",))

    # 4. FP64/FP32 subnormal divisors in reciprocal_cse do not crash or overflow to inf.
    sub_f64 = Program({"out": divide(x, constant(Fraction(1, 10**310)))})
    s64 = emit_scalar_cpp(sub_f64, function_name="sub64", reciprocal_cse=True)
    assert " / " in s64  # fell back cleanly without OverflowError
    sub_f32 = Program({"out": divide(x, constant(Fraction(1, 10**40)))})
    s32 = emit_scalar_cpp(
        sub_f32, function_name="sub32", scalar_type="float", reciprocal_cse=True
    )
    assert " / " in s32  # did not overflow FP32 reciprocal to +inf

    # 5. reciprocal_cse + prune_dead_locals + inline_constants=False compiles with 0 -Werror warnings,
    #    including dead-branch denominator count shifts and scaled_bilinear with constant denominators.
    dead_div = multiply(divide(x, y), constant(0))
    rc_prog = Program(
        {
            "a": divide(x, constant(3)),
            "b": add(dead_div, divide(constant(1), y)),
            "c": scaled_bilinear(
                x, y, constant(0), constant(0), constant(3), constant(3)
            ),
        }
    )
    rc_src = emit_scalar_cpp(
        rc_prog,
        function_name="rc_no_inline",
        check_intermediates=False,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        prune_dead_locals=True,
        inline_constants=False,
    )
    _compile_so(tmp_path, "rc_no_inline", "#include <cmath>\n" + rc_src)

    # 6. canonicalize_rational_powers does not snap tiny exponents to 0 and avoids neg-exp overflow.
    tiny_exp = canonicalize_rational_powers(
        Program({"out": power(x, Fraction(1, 10**15))})
    )
    assert tiny_exp.outputs["out"].op == "power"
    neg_big = canonicalize_rational_powers(Program({"out": power(x, Fraction(-2, 1))}))
    big_val = execute(neg_big, {"x": np.array(1e160)}).outputs["out"]
    assert math.isfinite(float(big_val)) and float(big_val) > 0.0

    # 7. Constant-only (n_in == 0) pointwise kernel compiles cleanly with -Werror.
    const_k = emit_scalar_pointwise_kernel(
        Program({"c": constant(Fraction(3, 2))}),
        kernel_name="const_grid",
        layout="component_major",
    )
    _compile_so(
        tmp_path, "const_grid", "#include <cmath>\n#include <cstdint>\n" + const_k
    )


@pytest.mark.parametrize("layout", ("soa", "component_major"))
def test_emit_scalar_pointwise_kernel_cpu_and_cuda_syntax(
    tmp_path: Path, layout: str
) -> None:
    """emit_scalar_pointwise_kernel generates warning-free CPU kernels and valid CUDA code."""
    sp = TensorSpec((), role="parameter", differentiable=True)
    x = input_tensor("x", sp)
    y = input_tensor("y", sp)
    prog = Program({"s": add(expm1(x), log1p(y)), "p": multiply(x, y)})

    cpu_src = emit_scalar_pointwise_kernel(
        prog,
        kernel_name="eval_cpu",
        input_order=("x", "y"),
        output_order=("s", "p"),
        target="cpp",
        layout=layout,
        openmp=True,
        deduplicate_checks=True,
        inline_constants=True,
        prune_dead_locals=True,
    )
    assert "#pragma omp parallel for schedule(static)" in cpu_src

    cuda_src = emit_scalar_pointwise_kernel(
        prog,
        kernel_name="eval_cuda",
        input_order=("x", "y"),
        output_order=("s", "p"),
        target="cuda",
        layout=layout,
        block_threads=128,
        min_blocks_per_mp=2,
        deduplicate_checks=True,
        inline_constants=True,
        prune_dead_locals=True,
    )
    assert "__device__ __forceinline__ bool eval_cuda_point(" in cuda_src
    assert "__global__ __launch_bounds__(128, 2) void eval_cuda_kernel(" in cuda_src
    assert (
        "std::"
        not in cuda_src.split("eval_cuda_point(")[1].split("eval_cuda_kernel")[0]
    )

    # Compile and run the CPU grid kernel with -Wall -Wextra -Wpedantic -Werror.
    if layout == "soa":
        wrapper = """
extern "C" void run_grid(std::int64_t n, const double* x, const double* y, double* s, double* p) {
  eval_cpu(n, x, y, s, p);
}
"""
    else:
        wrapper = """
extern "C" void run_grid(std::int64_t n, const double* in_buf, double* out_buf) {
  eval_cpu(n, in_buf, out_buf);
}
"""
    so = _compile_so(
        tmp_path,
        f"pw_cpu_{layout}",
        "#include <cmath>\n#include <cstdint>\n" + cpu_src + wrapper,
    )
    lib = ct.CDLL(str(so))
    xs = np.array([0.1, 1e-12, 0.5, 0.2], dtype=np.float64)
    ys = np.array(
        [0.2, 1e-12, -2.0, 0.4], dtype=np.float64
    )  # index 2 violates log1p domain
    n = len(xs)
    if layout == "soa":
        lib.run_grid.argtypes = [
            ct.c_int64,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        s_out = np.zeros(n, dtype=np.float64)
        p_out = np.zeros(n, dtype=np.float64)
        lib.run_grid(
            n,
            xs.ctypes.data_as(ct.POINTER(ct.c_double)),
            ys.ctypes.data_as(ct.POINTER(ct.c_double)),
            s_out.ctypes.data_as(ct.POINTER(ct.c_double)),
            p_out.ctypes.data_as(ct.POINTER(ct.c_double)),
        )
    else:
        lib.run_grid.argtypes = [
            ct.c_int64,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        in_buf = np.ascontiguousarray(np.vstack([xs, ys]))
        out_buf = np.zeros((2, n), dtype=np.float64)
        lib.run_grid(
            n,
            in_buf.ctypes.data_as(ct.POINTER(ct.c_double)),
            out_buf.ctypes.data_as(ct.POINTER(ct.c_double)),
        )
        s_out, p_out = out_buf[0], out_buf[1]

    for idx in (0, 1, 3):
        np.testing.assert_allclose(
            s_out[idx], math.expm1(xs[idx]) + math.log1p(ys[idx]), rtol=1e-14
        )
        np.testing.assert_allclose(p_out[idx], xs[idx] * ys[idx], rtol=1e-14)
    assert math.isnan(s_out[2]) and math.isnan(p_out[2])
