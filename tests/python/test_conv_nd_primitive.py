"""Tests for differentiable 1D/2D/3D conv_nd & conv_nd_transpose primitives across IR, AD, frontends, and native CPU/CUDA."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from generative_compiler.array_api import namespace as xp
from generative_compiler.array_api import trace
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    compile_and_load,
    conv_nd,
    conv_nd_transpose,
    dot_test,
    execute,
    input_tensor,
    linearize,
    multiply,
    reduce_sum,
    transpose_program,
)

if TYPE_CHECKING:
    from pathlib import Path


def _idx(name: str, n: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{n}", "matrix", n))


@pytest.mark.parametrize(
    ("spatial", "k_sp", "strides", "padding", "dilations"),
    [
        ((9,), (3,), (2,), ((1, 1),), (1,)),
        ((7, 8), (3, 3), (2, 1), ((1, 2), (1, 1)), (1, 2)),
        ((4, 5, 4), (3, 3, 3), (1, 1, 1), ((1, 1), (1, 1), (1, 1)), (1, 1, 1)),
    ],
)
def test_conv_nd_and_transpose_ad_and_native_cpu(
    tmp_path: Path,
    spatial: tuple[int, ...],
    k_sp: tuple[int, ...],
    strides: tuple[int, ...],
    padding: tuple[tuple[int, int], ...],
    dilations: tuple[int, ...],
) -> None:
    """Verify 1D/2D/3D conv_nd & conv_nd_transpose forward, dot_test, VJP/JVP, FD, and native CPU."""
    rng = np.random.default_rng(101 + len(spatial))
    n_idx = _idx("N", 2)
    ci_idx = _idx("Ci", 2)
    co_idx = _idx("Co", 3)
    x_sp_idx = tuple(_idx(f"d{i}", d) for i, d in enumerate(spatial))
    k_sp_idx = tuple(_idx(f"k{i}", k) for i, k in enumerate(k_sp))

    x = input_tensor(
        "x",
        TensorSpec(
            (n_idx, ci_idx, *x_sp_idx),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    w = input_tensor(
        "w",
        TensorSpec(
            (co_idx, ci_idx, *k_sp_idx),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )

    y = conv_nd(x, w, strides=strides, padding=padding, dilations=dilations)
    # Chain conv_nd_transpose back to input spatial shape (U-Net / adjoint stencil pattern!)
    x_rec = conv_nd_transpose(
        y,
        w,
        output_spatial=spatial,
        strides=strides,
        padding=padding,
        dilations=dilations,
    )
    loss = reduce_sum(multiply(x_rec, x_rec), tuple(range(len(x_rec.spec.indices))))

    prog = Program({"y": y, "x_rec": x_rec, "loss": loss})
    assert Program.from_payload(prog.to_payload()).logical_hash == prog.logical_hash

    x_val = rng.normal(size=(2, 2, *spatial))
    w_val = rng.normal(size=(3, 2, *k_sp))
    dx_val = rng.normal(size=x_val.shape)
    dw_val = rng.normal(size=w_val.shape)
    feeds = {"x": x_val, "w": w_val}

    # 1. Interpreter + dot_test
    loss_prog = Program({"loss": loss})
    dt = dot_test(
        loss_prog,
        feeds,
        tangents={"x": dx_val, "w": dw_val},
        cotangents={"loss": np.array(1.0)},
        atol=1e-9,
        rtol=1e-9,
    )
    assert dt.passed, dt

    # 2. Pure IR-to-IR transpose_program & linearize + finite difference
    vjp_p = transpose_program(loss_prog, ("loss",), inputs=("x", "w"))
    jvp_p = linearize(loss_prog, ("x", "w"), outputs=("loss",))
    s_name = next(iter(vjp_p.input_map))
    vjp_outs = execute(vjp_p.program, {**feeds, s_name: np.array(1.0)}).outputs
    dloss = float(
        execute(jvp_p.program, {**feeds, "d_x": dx_val, "d_w": dw_val}).outputs[
            "d_loss"
        ]
    )
    gx_nm = next(k for k, v in vjp_p.output_map.items() if v == "x")
    gw_nm = next(k for k, v in vjp_p.output_map.items() if v == "w")
    inner = float(np.sum(vjp_outs[gx_nm] * dx_val) + np.sum(vjp_outs[gw_nm] * dw_val))
    np.testing.assert_allclose(inner, dloss, atol=1e-9, rtol=1e-9)

    eps = 1e-6
    fd = (
        float(
            execute(
                loss_prog, {"x": x_val + eps * dx_val, "w": w_val + eps * dw_val}
            ).outputs["loss"]
        )
        - float(
            execute(
                loss_prog, {"x": x_val - eps * dx_val, "w": w_val - eps * dw_val}
            ).outputs["loss"]
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(dloss, fd, atol=1e-6, rtol=1e-6)

    # 3. Native CPU dynamic batch compilation (runtime N=1 and N=4 != trace N=2)
    runner = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_val},
        cache_dir=tmp_path,
    )
    try:
        for n_rt in (1, 4):
            x_rt = rng.normal(size=(n_rt, 2, *spatial))
            nat = runner.run({"x": x_rt})
            # Compare against interpreter built for n_rt
            n_r = _idx("N", n_rt)
            x_r = input_tensor(
                "x", TensorSpec((n_r, ci_idx, *x_sp_idx), dtype="float64", role="input")
            )
            w_r = input_tensor(
                "w",
                TensorSpec((co_idx, ci_idx, *k_sp_idx), dtype="float64", role="input"),
            )
            y_r = conv_nd(
                x_r, w_r, strides=strides, padding=padding, dilations=dilations
            )
            xr_r = conv_nd_transpose(
                y_r,
                w_r,
                output_spatial=spatial,
                strides=strides,
                padding=padding,
                dilations=dilations,
            )
            ref = execute(
                Program({"y": y_r, "x_rec": xr_r}), {"x": x_rt, "w": w_val}
            ).outputs
            np.testing.assert_allclose(nat["y"], ref["y"], atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(
                nat["x_rec"], ref["x_rec"], atol=1e-11, rtol=1e-11
            )
    finally:
        runner.close()


def test_conv_frontends_torch_compile_jax_and_array_api(tmp_path: Path) -> None:
    """Verify PyTorch Conv2d+ConvTranspose2d (torch.compile native CPU + backward), JAX, and Array API."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)

    # 1. PyTorch nn.Sequential CNN + ConvTranspose2d with native CPU forward & backward!
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 5, kernel_size=3, stride=2, padding=1),
        torch.nn.SiLU(),
        torch.nn.ConvTranspose2d(
            5, 2, kernel_size=3, stride=2, padding=1, output_padding=1
        ),
    ).double()

    compiled_net = torch.compile(
        net,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": "native_cpu",
            "enable_autograd": True,
            "cache_dir": str(tmp_path),
        },
    )
    x_e = torch.randn(2, 3, 6, 6, dtype=torch.float64, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)
    y_e = net(x_e)
    y_c = compiled_net(x_c)
    torch.testing.assert_close(y_c, y_e, atol=1e-11, rtol=1e-11)
    (y_e * y_e).sum().backward()
    (y_c * y_c).sum().backward()
    torch.testing.assert_close(x_c.grad, x_e.grad, atol=1e-11, rtol=1e-11)

    # 2. JAX conv_general_dilated compiled natively to CPU!
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import compile_jax_function

    def jax_conv_fn(x: Any, w: Any) -> Any:
        return jax.lax.conv_general_dilated(x, w, window_strides=(1, 2), padding="SAME")

    rng = np.random.default_rng(19)
    xj = jnp.asarray(rng.normal(size=(2, 3, 5, 6)).astype(np.float32))
    wj = jnp.asarray(rng.normal(size=(4, 3, 3, 3)).astype(np.float32))
    comp_jax = compile_jax_function(
        jax_conv_fn, (xj, wj), backend="cpu", cache_dir=str(tmp_path)
    )
    y_nat = comp_jax(np.asarray(xj), np.asarray(wj))
    y_ref = np.asarray(jax_conv_fn(xj, wj))
    np.testing.assert_allclose(y_nat, y_ref, atol=1e-5, rtol=1e-5)
    cast("Any", comp_jax)._generative_compiler_runner.close()

    # 3. Array API xp.nn.conv_nd
    prog_xp = trace(
        lambda a, b: {"y": xp.nn.conv_nd(a, b, strides=1, padding=1)},
        {
            "a": TensorSpec(
                (_idx("n", 1), _idx("ci", 2), _idx("h", 4), _idx("w", 4)),
                dtype="float64",
                role="input",
            ),
            "b": TensorSpec(
                (_idx("co", 3), _idx("ci", 2), _idx("kh", 3), _idx("kw", 3)),
                dtype="float64",
                role="input",
            ),
        },
    )
    a_np = rng.normal(size=(1, 2, 4, 4))
    b_np = rng.normal(size=(3, 2, 3, 3))
    out_xp = execute(prog_xp, {"a": a_np, "b": b_np}).outputs["y"]
    ref_pt = torch.nn.functional.conv2d(
        torch.tensor(a_np), torch.tensor(b_np), padding=1
    ).numpy()
    np.testing.assert_allclose(out_xp, ref_pt, atol=1e-12)


def test_conv_review_regressions(tmp_path: Path) -> None:
    """Verify conv_nd i_max<0 weight grad, asymmetric conv_nd_transpose VJP, and uniform const weight."""
    from fractions import Fraction

    from generative_compiler.tensor import (
        constant,
        dot_test,
        multiply,
        reduce_sum,
        transpose_program,
    )
    from generative_compiler.tensor.native_jit import compile_and_load

    rng = np.random.default_rng(31)

    # 1. conv_nd_transpose VJP with asymmetric padding and non-default output_spatial
    x_t = input_tensor(
        "x",
        TensorSpec(
            (_idx("n", 2), _idx("ci", 2), _idx("h", 4)),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    w_t = input_tensor(
        "w",
        TensorSpec(
            (_idx("ci2", 2), _idx("co", 3), _idx("kh", 3)),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    y_t = conv_nd_transpose(
        x_t, w_t, strides=(2,), padding=((1, 2),), dilations=(1,), output_spatial=(7,)
    )
    loss_t = reduce_sum(multiply(y_t, y_t), (0, 1, 2))
    prog_t = Program({"loss": loss_t})
    feeds_t = {"x": rng.normal(size=(2, 2, 4)), "w": rng.normal(size=(2, 3, 3))}
    tans_t = {"x": rng.normal(size=(2, 2, 4)), "w": rng.normal(size=(2, 3, 3))}
    dt_t = dot_test(
        prog_t,
        feeds_t,
        tangents=tans_t,
        cotangents={"loss": np.array(1.0)},
        atol=1e-9,
        rtol=1e-9,
    )
    assert dt_t.passed, f"asymmetric conv_nd_transpose dot_test failed: {dt_t}"
    vjp_t = transpose_program(prog_t, ("loss",), inputs=("x", "w"))
    s_name = next(iter(vjp_t.input_map))
    vjp_outs = execute(vjp_t.program, {**feeds_t, s_name: np.array(1.0)}).outputs
    inner = sum(
        float(np.sum(vjp_outs[g] * tans_t[orig]))
        for g, orig in vjp_t.output_map.items()
    )
    eps = 1e-6
    fd = (
        float(
            execute(prog_t, {k: feeds_t[k] + eps * tans_t[k] for k in feeds_t}).outputs[
                "loss"
            ]
        )
        - float(
            execute(prog_t, {k: feeds_t[k] - eps * tans_t[k] for k in feeds_t}).outputs[
                "loss"
            ]
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(inner, fd, atol=1e-6, rtol=1e-6)

    # 2. conv_nd weight gradient when padding exceeds spatial extent (i_max < 0 edge case)
    x_e = input_tensor(
        "x",
        TensorSpec(
            (_idx("n", 1), _idx("ci", 1), _idx("h", 1)),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    w_e = input_tensor(
        "w",
        TensorSpec(
            (_idx("co", 1), _idx("ci2", 1), _idx("kh", 3)),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    y_e = conv_nd(x_e, w_e, strides=(1,), padding=((2, 0),), dilations=(1,))
    prog_e = Program({"loss": reduce_sum(multiply(y_e, y_e), (0, 1, 2))})
    feeds_e = {"x": rng.normal(size=(1, 1, 1)), "w": rng.normal(size=(1, 1, 3))}
    tans_e = {"x": rng.normal(size=(1, 1, 1)), "w": rng.normal(size=(1, 1, 3))}
    dt_e = dot_test(
        prog_e,
        feeds_e,
        tangents=tans_e,
        cotangents={"loss": np.array(1.0)},
        atol=1e-9,
        rtol=1e-9,
    )
    assert dt_e.passed, f"conv_nd i_max<0 dot_test failed: {dt_e}"

    # 3. Uniform constant weight passed to conv_nd on CPU native JIT
    x_c = input_tensor(
        "x",
        TensorSpec(
            (_idx("n", 2), _idx("ci", 2), _idx("h", 4)), dtype="float64", role="input"
        ),
    )
    w_c = constant(
        (Fraction(1, 4),) * (3 * 2 * 3),
        TensorSpec(
            (_idx("co", 3), _idx("ci", 2), _idx("kh", 3)),
            dtype="float64",
            role="constant",
        ),
    )
    prog_c = Program({"y": conv_nd(x_c, w_c, strides=(1,), padding=((1, 1),))})
    exe = compile_and_load(prog_c, backend="cpu", cache_dir=str(tmp_path))
    try:
        xv = rng.normal(size=(2, 2, 4))
        out_nat = exe.run({"x": xv})["y"]
        out_ref = execute(prog_c, {"x": xv}).outputs["y"]
        np.testing.assert_allclose(out_nat, out_ref, atol=1e-12)
    finally:
        exe.close()
