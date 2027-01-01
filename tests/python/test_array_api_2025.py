"""Tests for Array API 2025.12 protocol, extended operations, and AD lowering."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pytest
from generative_compiler.array_api import namespace as xp
from generative_compiler.array_api import trace
from generative_compiler.tensor import (
    TensorSpec,
    execute,
    linearize,
    optimize,
    transpose_program,
)


def _vec_spec(
    n: int, dtype: str = "float64", *, differentiable: bool = True
) -> TensorSpec:
    return TensorSpec(
        xp._generic_indices((n,)),
        dtype=dtype,
        role="input",
        differentiable=differentiable,
    )


def _mat_spec(
    m: int, n: int, dtype: str = "float64", *, differentiable: bool = True
) -> TensorSpec:
    return TensorSpec(
        xp._generic_indices((m, n)),
        dtype=dtype,
        role="input",
        differentiable=differentiable,
    )


def test_array_api_2025_12_protocol_and_metadata() -> None:
    assert xp.__array_api_version__ == "2025.12"
    info = xp.__array_namespace_info__()
    assert info.default_device() == "cpu"
    assert info.devices() == ["cpu"]
    assert info.default_dtypes()["real floating"] == "float64"
    assert "complex128" in info.dtypes(kind="complex floating")
    assert info.capabilities()["max dimensions"] == 52

    assert xp.isdtype("float64", "real floating")
    assert xp.isdtype("complex128", ("real floating", "complex floating"))
    assert not xp.isdtype("bool", "numeric")
    assert xp.result_type("float32", "float64") == "float64"
    assert xp.result_type("float32", "complex64") == "complex64"
    assert xp.can_cast("float32", "float64")
    assert not xp.can_cast("float64", "float32")
    assert xp.finfo("float64").bits == 64
    assert xp.finfo("float32").bits == 32


def test_extended_real_elementwise_functions_match_numpy() -> None:
    spec = _vec_spec(5)
    prog = trace(
        lambda x, y: {
            "abs": xp.abs(x),
            "dunder_abs": abs(x),
            "sign": xp.sign(x),
            "signbit": xp.signbit(x),
            "copysign": xp.copysign(x, y),
            "tan": xp.tan(x),
            "sinh": xp.sinh(x),
            "cosh": xp.cosh(x),
            "asin": xp.asin(x),
            "acos": xp.acos(x),
            "atan": xp.atan(x),
            "asinh": xp.asinh(x),
            "acosh": xp.acosh(xp.add(xp.abs(x), 1.5)),
            "atanh": xp.atanh(x),
            "expm1": xp.expm1(x),
            "log1p": xp.log1p(xp.abs(x)),
            "log2": xp.log2(xp.add(xp.abs(x), 0.5)),
            "log10": xp.log10(xp.add(xp.abs(x), 0.5)),
            "logaddexp": xp.logaddexp(x, y),
            "hypot": xp.hypot(x, y),
            "cbrt": xp.cbrt(x),
            "rsqrt": xp.rsqrt(xp.add(xp.abs(x), 0.5)),
            "isfinite": xp.isfinite(x),
            "isnan": xp.isnan(x),
            "isinf": xp.isinf(x),
        },
        {"x": spec, "y": spec},
    )
    xv = np.array([-0.7, -0.2, 0.0, 0.35, 0.8])
    yv = np.array([0.4, -0.5, 0.1, -0.9, 0.25])
    out = execute(optimize(prog), {"x": xv, "y": yv}).outputs

    np.testing.assert_allclose(out["abs"], np.abs(xv))
    np.testing.assert_allclose(out["dunder_abs"], np.abs(xv))
    np.testing.assert_allclose(out["sign"], np.sign(xv))
    np.testing.assert_array_equal(out["signbit"], xv < 0)
    np.testing.assert_allclose(out["copysign"], np.copysign(xv, yv))
    np.testing.assert_allclose(out["tan"], np.tan(xv))
    np.testing.assert_allclose(out["sinh"], np.sinh(xv))
    np.testing.assert_allclose(out["cosh"], np.cosh(xv))
    np.testing.assert_allclose(out["asin"], np.arcsin(xv))
    np.testing.assert_allclose(out["acos"], np.arccos(xv))
    np.testing.assert_allclose(out["atan"], np.arctan(xv))
    np.testing.assert_allclose(out["asinh"], np.arcsinh(xv))
    np.testing.assert_allclose(out["acosh"], np.arccosh(np.abs(xv) + 1.5))
    np.testing.assert_allclose(out["atanh"], np.arctanh(xv))
    np.testing.assert_allclose(out["expm1"], np.expm1(xv))
    np.testing.assert_allclose(out["log1p"], np.log1p(np.abs(xv)))
    np.testing.assert_allclose(out["log2"], np.log2(np.abs(xv) + 0.5))
    np.testing.assert_allclose(out["log10"], np.log10(np.abs(xv) + 0.5))
    np.testing.assert_allclose(out["logaddexp"], np.logaddexp(xv, yv))
    np.testing.assert_allclose(out["hypot"], np.hypot(xv, yv))
    np.testing.assert_allclose(out["cbrt"], np.cbrt(xv))
    np.testing.assert_allclose(out["rsqrt"], 1.0 / np.sqrt(np.abs(xv) + 0.5))
    np.testing.assert_array_equal(out["isfinite"], np.isfinite(xv))
    np.testing.assert_array_equal(out["isnan"], np.isnan(xv))
    np.testing.assert_array_equal(out["isinf"], np.isinf(xv))


def test_complex_array_api_operations() -> None:
    spec = _vec_spec(3, dtype="complex128")
    prog = trace(
        lambda z: {
            "real": xp.real(z),
            "imag": xp.imag(z),
            "conj": xp.conj(z),
            "abs": xp.abs(z),
            "angle": xp.angle(z),
        },
        {"z": spec},
    )
    zv = np.array([3.0 + 4.0j, -1.0 + 2.0j, 0.0 - 5.0j], dtype=np.complex128)
    out = execute(prog, {"z": zv}).outputs
    np.testing.assert_allclose(out["real"], zv.real)
    np.testing.assert_allclose(out["imag"], zv.imag)
    np.testing.assert_allclose(out["conj"], np.conj(zv))
    np.testing.assert_allclose(out["abs"], np.abs(zv))
    np.testing.assert_allclose(out["angle"], np.angle(zv))


def test_reductions_cumulative_diff_creation_and_linalg() -> None:
    vspec = _vec_spec(5)
    mspec = _mat_spec(3, 3)
    bspec = _vec_spec(4, dtype="bool", differentiable=False)
    c3 = _vec_spec(3)

    prog = trace(
        lambda v, m, b1, b2, a3, b3: {
            "std": xp.std(v, correction=1.0),
            "all_true": xp.all(b1),
            "any_true": xp.any(b2),
            "xor": xp.logical_xor(b1, b2),
            "count_nz": xp.count_nonzero(v),
            "cumsum": xp.cumulative_sum(v, axis=0),
            "cumsum_init": xp.cumulative_sum(v, axis=0, include_initial=True),
            "cumprod": xp.cumulative_prod(v, axis=0),
            "diff1": xp.diff(v, axis=0, n=1),
            "diff2": xp.diff(v, axis=0, n=2),
            "lin": xp.linspace(0.0, 1.0, 5),
            "tril": xp.tril(m, k=0),
            "triu": xp.triu(m, k=1),
            "cross": xp.linalg.cross(a3, b3),
            "vnorm2": xp.linalg.vector_norm(v, ord=2),
            "vnorm1": xp.linalg.vector_norm(v, ord=1),
            "vnorm_inf": xp.linalg.vector_norm(v, ord=xp.inf),
            "mnorm_fro": xp.linalg.matrix_norm(m, ord="fro"),
            "mnorm_1": xp.linalg.matrix_norm(m, ord=1),
            "mnorm_inf": xp.linalg.matrix_norm(m, ord=xp.inf),
        },
        {"v": vspec, "m": mspec, "b1": bspec, "b2": bspec, "a3": c3, "b3": c3},
    )
    vv = np.array([1.0, 0.0, -2.0, 3.0, 4.0])
    mv = np.arange(1.0, 10.0).reshape(3, 3)
    b1v = np.array([True, True, False, True])
    b2v = np.array([False, True, False, False])
    a3v = np.array([1.0, 2.0, 3.0])
    b3v = np.array([4.0, 5.0, 6.0])

    out = execute(
        prog, {"v": vv, "m": mv, "b1": b1v, "b2": b2v, "a3": a3v, "b3": b3v}
    ).outputs
    np.testing.assert_allclose(out["std"], np.std(vv, ddof=1))
    assert out["all_true"] == np.all(b1v)
    assert out["any_true"] == np.any(b2v)
    np.testing.assert_array_equal(out["xor"], np.logical_xor(b1v, b2v))
    np.testing.assert_allclose(out["count_nz"], np.count_nonzero(vv))
    np.testing.assert_allclose(out["cumsum"], np.cumsum(vv))
    np.testing.assert_allclose(
        out["cumsum_init"], np.concatenate(([0.0], np.cumsum(vv)))
    )
    np.testing.assert_allclose(out["cumprod"], np.cumprod(vv))
    np.testing.assert_allclose(out["diff1"], np.diff(vv, n=1))
    np.testing.assert_allclose(out["diff2"], np.diff(vv, n=2))
    np.testing.assert_allclose(out["lin"], np.linspace(0.0, 1.0, 5))
    np.testing.assert_allclose(out["tril"], np.tril(mv, k=0))
    np.testing.assert_allclose(out["triu"], np.triu(mv, k=1))
    np.testing.assert_allclose(out["cross"], np.cross(a3v, b3v))
    np.testing.assert_allclose(out["vnorm2"], np.linalg.norm(vv, ord=2))
    np.testing.assert_allclose(out["vnorm1"], np.linalg.norm(vv, ord=1))
    np.testing.assert_allclose(out["vnorm_inf"], np.linalg.norm(vv, ord=np.inf))
    np.testing.assert_allclose(out["mnorm_fro"], np.linalg.norm(mv, ord="fro"))
    np.testing.assert_allclose(out["mnorm_1"], np.linalg.norm(mv, ord=1))
    np.testing.assert_allclose(out["mnorm_inf"], np.linalg.norm(mv, ord=np.inf))


def test_unstack_and_meshgrid() -> None:
    m_spec = _mat_spec(2, 3)
    prog_u = trace(
        lambda m: {"r0": xp.unstack(m, axis=0)[0], "r1": xp.unstack(m, axis=0)[1]},
        {"m": m_spec},
    )
    mv = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out_u = execute(prog_u, {"m": mv}).outputs
    np.testing.assert_allclose(out_u["r0"], mv[0])
    np.testing.assert_allclose(out_u["r1"], mv[1])

    x_spec = _vec_spec(2)
    y_spec = _vec_spec(3)
    prog_mg = trace(
        lambda x, y: {
            "gx": xp.meshgrid(x, y, indexing="xy")[0],
            "gy": xp.meshgrid(x, y, indexing="xy")[1],
        },
        {"x": x_spec, "y": y_spec},
    )
    xv, yv = np.array([1.0, 2.0]), np.array([10.0, 20.0, 30.0])
    out_mg = execute(prog_mg, {"x": xv, "y": yv}).outputs
    ex, ey = np.meshgrid(xv, yv, indexing="xy")
    np.testing.assert_allclose(out_mg["gx"], ex)
    np.testing.assert_allclose(out_mg["gy"], ey)


def test_ad_through_new_array_api_2025_12_ops() -> None:
    spec = _vec_spec(4)
    prog = trace(
        lambda x: xp.sum(xp.add(xp.asin(x), xp.cumulative_sum(x, axis=0))),
        {"x": spec},
        output_name="loss",
    )
    vjp_prog = optimize(transpose_program(prog, ("loss",), inputs=("x",)).program)
    jvp_prog = optimize(linearize(prog, ("x",), outputs=("loss",)).program)
    xv = np.array([-0.5, -0.1, 0.2, 0.6])
    dx = np.array([0.3, -0.4, 0.5, -0.2])

    grad = execute(vjp_prog, {"x": xv, "bar_loss": np.array(1.0)}).outputs["bar_x"]
    expected_grad = 1.0 / np.sqrt(1.0 - xv**2) + np.array([4.0, 3.0, 2.0, 1.0])
    np.testing.assert_allclose(grad, expected_grad, rtol=1e-12)

    dloss = execute(jvp_prog, {"x": xv, "d_x": dx}).outputs["d_loss"]
    assert float(dloss) == pytest.approx(float(np.dot(expected_grad, dx)), rel=1e-12)


def test_capabilities_operation_matrix_matches_supported_functions() -> None:
    """Keep static SUPPORTED_FUNCTIONS in sync with _OPERATION_GROUPS."""
    from generative_compiler.array_api.capabilities import (
        SUPPORTED_FUNCTIONS,
        capabilities,
    )

    report = capabilities()
    matrix = report["operation_matrix"]
    functions = report["functions"]
    assert isinstance(matrix, Iterable)
    assert isinstance(functions, Iterable)
    assert set(matrix) == SUPPORTED_FUNCTIONS == set(functions)
