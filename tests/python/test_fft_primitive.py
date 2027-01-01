"""Tests for first-class differentiable fft / ifft primitives across IR, AD, frontends, and native AOT."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest
from generative_compiler.array_api import namespace as xp
from generative_compiler.array_api import trace
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    combine_complex_outputs,
    compile_and_load,
    conjugate,
    dot_test,
    execute,
    fft,
    ifft,
    input_tensor,
    linearize,
    lower_complex_to_real,
    multiply,
    real_part,
    reduce_sum,
    split_complex_feeds,
    transpose_program,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize("is_complex", [False, True])
def test_fft_ifft_2d_batched_value_ad_and_native_cpu(
    tmp_path: Path, norm: Literal["backward", "ortho", "forward"], is_complex: bool
) -> None:
    """Verify batched 2D FFT/IFFT parity, dot_test, VJP/JVP, complex lowering, and native CPU execution."""
    b = Index("b", IndexSpace("batch", "batch", 2))
    nx = Index("x", IndexSpace("gx", "matrix", 4))
    ny = Index("y", IndexSpace("gy", "matrix", 5))
    dtype = "complex128" if is_complex else "float64"

    u = input_tensor(
        "u", TensorSpec((b, nx, ny), dtype=dtype, role="parameter", differentiable=True)
    )
    k_filter = input_tensor(
        "k_filter",
        TensorSpec((nx, ny), dtype="complex128", role="input", differentiable=False),
    )

    # Spectral convolution / Poisson-like operator: y = ifft2(fft2(u) * k_filter)
    u_hat = fft(u, axes=(1, 2), norm=norm)
    from generative_compiler.tensor import broadcast

    kf_b = broadcast(k_filter, (b, nx, ny), (1, 2))
    y_hat = multiply(u_hat, kf_b)
    y = ifft(y_hat, axes=(1, 2), norm=norm)
    # Scalar real loss L = sum |y|^2 = sum real(conj(y) * y)
    loss = reduce_sum(real_part(multiply(conjugate(y), y)), (0, 1, 2))

    prog = Program({"u_hat": u_hat, "y": y, "loss": loss})
    # JSON round-trip check
    assert Program.from_payload(prog.to_payload()).logical_hash == prog.logical_hash

    rng = np.random.default_rng(123)
    if is_complex:
        u_val = rng.normal(size=(2, 4, 5)) + 1j * rng.normal(size=(2, 4, 5))
        du_val = rng.normal(size=(2, 4, 5)) + 1j * rng.normal(size=(2, 4, 5))
    else:
        u_val = rng.normal(size=(2, 4, 5))
        du_val = rng.normal(size=(2, 4, 5))
    kf_val = rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))
    feeds = {"u": u_val, "k_filter": kf_val}

    # 1. Direct interpreter vs NumPy
    res = execute(prog, feeds).outputs
    ref_uhat = np.fft.fftn(u_val, axes=(1, 2), norm=norm)
    ref_y = np.fft.ifftn(ref_uhat * kf_val[None, :, :], axes=(1, 2), norm=norm)
    ref_loss = float(np.sum(np.real(np.conj(ref_y) * ref_y)))
    np.testing.assert_allclose(res["u_hat"], ref_uhat, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res["y"], ref_y, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(res["loss"], ref_loss, atol=1e-12, rtol=1e-12)

    # 2. Complex-to-real lowering + native CPU execution!
    real_prog = lower_complex_to_real(prog)
    real_feeds = split_complex_feeds(prog, feeds)
    runner = compile_and_load(real_prog, backend="cpu", cache_dir=tmp_path)
    try:
        nat_out = combine_complex_outputs(prog, runner.run(real_feeds))
        np.testing.assert_allclose(nat_out["u_hat"], ref_uhat, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(nat_out["y"], ref_y, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(nat_out["loss"], ref_loss, atol=1e-11, rtol=1e-11)
    finally:
        runner.close()

    # 3. Wirtinger AD dot_test + program-level VJP & JVP
    loss_prog = Program({"loss": loss})
    dt = dot_test(
        loss_prog,
        feeds,
        tangents={"u": du_val},
        cotangents={"loss": np.array(1.0)},
        atol=1e-10,
        rtol=1e-10,
    )
    assert dt.passed, dt

    vjp_p = transpose_program(loss_prog, ("loss",), inputs=("u",))
    jvp_p = linearize(loss_prog, ("u",), outputs=("loss",))
    g_name = next(k for k, v in vjp_p.output_map.items() if v == "u")
    s_name = next(iter(vjp_p.input_map))
    grad_u = execute(vjp_p.program, {**feeds, s_name: np.array(1.0)}).outputs[g_name]
    dloss = execute(jvp_p.program, {**feeds, "d_u": du_val}).outputs["d_loss"]
    inner = float(np.real(np.sum(np.conj(grad_u) * du_val)))
    np.testing.assert_allclose(inner, float(dloss), atol=1e-10, rtol=1e-10)


def test_array_api_fft_extension() -> None:
    """Verify xp.fft.{fft,ifft,fftn,ifftn,rfft,irfft} through Array API 2025.12 tracing."""
    n = Index("n", IndexSpace("n", "matrix", 8))
    b = Index("b", IndexSpace("b", "batch", 2))
    spec = TensorSpec((b, n), dtype="float64", role="input")

    def fn(x: SymbolicArray) -> dict[str, SymbolicArray]:
        f1 = xp.fft.fft(x, axis=-1)
        b1 = xp.real(xp.fft.ifft(f1, axis=-1))
        rf = xp.fft.rfft(x, axis=-1)
        irf = xp.fft.irfft(rf, n=8, axis=-1)
        return {"b1": b1, "rf": rf, "irf": irf}

    prog = trace(fn, {"x": spec})
    x_val = np.random.default_rng(5).normal(size=(2, 8))
    out = execute(prog, {"x": x_val}).outputs
    np.testing.assert_allclose(out["b1"], x_val, atol=1e-12)
    np.testing.assert_allclose(out["rf"], np.fft.rfft(x_val, axis=-1), atol=1e-12)
    np.testing.assert_allclose(out["irf"], x_val, atol=1e-12)


def test_torch_fx_and_jax_fft_lowering() -> None:
    """Verify PyTorch FX and JAX Jaxpr lower fft/ifft/rfft/irfft into TensorIR accurately."""
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    def torch_fno_block(
        x: torch.Tensor, w_re: torch.Tensor, w_im: torch.Tensor
    ) -> torch.Tensor:
        xf = torch.fft.rfft(x, dim=-1)
        wf = torch.complex(w_re, w_im)
        return torch.fft.irfft(xf * wf, n=8, dim=-1)

    x_t = torch.randn(3, 8, dtype=torch.float64)
    wr_t = torch.randn(5, dtype=torch.float64)
    wi_t = torch.randn(5, dtype=torch.float64)
    prog_t, _ = lower_fx_to_tensor_ir(
        torch_fno_block,
        (x_t, wr_t, wi_t),
        input_names=("x", "wr", "wi"),
        default_float_dtype="float64",
    )
    out_t = execute(
        prog_t, {"x": x_t.numpy(), "wr": wr_t.numpy(), "wi": wi_t.numpy()}
    ).outputs["out"]
    ref_t = torch_fno_block(x_t, wr_t, wi_t).numpy()
    np.testing.assert_allclose(out_t, ref_t, atol=1e-12, rtol=1e-12)

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import lower_jaxpr_to_tensor_ir

    def jax_spectral(x: Any) -> Any:
        return jnp.real(jnp.fft.ifft(jnp.fft.fft(x, axis=-1) * 2.0, axis=-1))

    x_j = jnp.asarray(np.random.default_rng(11).normal(size=(2, 6)).astype(np.float32))
    _, sym_out = lower_jaxpr_to_tensor_ir(jax_spectral, (x_j,))
    out_j = execute(Program({"out": sym_out.node}), {"arg_0": np.asarray(x_j)}).outputs[
        "out"
    ]
    np.testing.assert_allclose(
        out_j, np.asarray(jax_spectral(x_j)), atol=1e-5, rtol=1e-5
    )
    assert jax is not None


def test_fft_review_regressions(tmp_path: Path) -> None:
    """Verify 2D irfft2, view_as_complex, arbitrary irfft n, and JAX native complex compile."""
    # 1. Array API irfft with truncated n, padded n, and real input
    n_half = Index("nh", IndexSpace("nh", "matrix", 5))
    spec_c = TensorSpec((n_half,), dtype="complex128", role="input")
    spec_r = TensorSpec((n_half,), dtype="float64", role="input")
    prog_irfft = trace(
        lambda z, r: {
            "trunc": xp.fft.irfft(z, n=6, axis=-1),
            "pad": xp.fft.irfft(z, n=12, axis=-1),
            "from_real": xp.fft.irfft(r, n=8, axis=-1),
        },
        {"z": spec_c, "r": spec_r},
    )
    rng = np.random.default_rng(77)
    z_val = rng.normal(size=(5,)) + 1j * rng.normal(size=(5,))
    r_val = rng.normal(size=(5,))
    outs = execute(prog_irfft, {"z": z_val, "r": r_val}).outputs
    np.testing.assert_allclose(
        outs["trunc"], np.fft.irfft(z_val, n=6, axis=-1), atol=1e-12
    )
    np.testing.assert_allclose(
        outs["pad"], np.fft.irfft(z_val, n=12, axis=-1), atol=1e-12
    )
    np.testing.assert_allclose(
        outs["from_real"], np.fft.irfft(r_val, n=8, axis=-1), atol=1e-12
    )

    # 2. PyTorch 2D irfft2 + view_as_complex + complex-real promotion
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    def torch_irfft2_fn(x: torch.Tensor, z_ri: torch.Tensor) -> torch.Tensor:
        xf = torch.fft.rfft2(x)
        z = torch.view_as_complex(z_ri) + 0.5
        return torch.fft.irfft2(xf * z, s=(6, 8))

    x_t = torch.randn(2, 6, 8, dtype=torch.float64)
    z_ri = torch.randn(6, 5, 2, dtype=torch.float64)
    prog_pt, _ = lower_fx_to_tensor_ir(
        torch_irfft2_fn,
        (x_t, z_ri),
        input_names=("x", "z_ri"),
        default_float_dtype="float64",
    )
    out_pt = execute(prog_pt, {"x": x_t.numpy(), "z_ri": z_ri.numpy()}).outputs["out"]
    np.testing.assert_allclose(
        out_pt, torch_irfft2_fn(x_t, z_ri).numpy(), atol=1e-11, rtol=1e-11
    )

    # 3. JAX 2D irfft2 + compile_jax_function on complex/FFT graph
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import compile_jax_function

    def jax_irfft2_fn(x: Any) -> Any:
        return jnp.fft.irfft2(jnp.fft.rfft2(x) * 1.5, s=(4, 6))

    x_j = jnp.asarray(rng.normal(size=(2, 4, 6)).astype(np.float32))
    comp_jax = compile_jax_function(
        jax_irfft2_fn, (x_j,), backend="cpu", cache_dir=str(tmp_path)
    )
    try:
        out_j = comp_jax(np.asarray(x_j))
        np.testing.assert_allclose(
            out_j, np.asarray(jax_irfft2_fn(x_j)), atol=1e-4, rtol=1e-4
        )
    finally:
        cast("Any", comp_jax)._generative_compiler_runner.close()
    assert jax is not None
