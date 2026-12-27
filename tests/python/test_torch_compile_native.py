"""End-to-end tests for native CPU JIT execution in torch.compile and JAX frontends."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    compile_and_load,
    einsum,
    execute,
    input_tensor,
    multiply,
    reduce_sum,
    sin,
)

torch = pytest.importorskip("torch")


def test_compile_and_load_cpu_dynamic_shapes_and_cache(tmp_path: Path) -> None:
    """compile_and_load builds, caches, and executes dynamic-extent TensorIR natively."""
    n = Index("n", IndexSpace("_array_extent_5", "matrix", 5))
    d = Index("d", IndexSpace("_array_extent_4", "matrix", 4))
    w_d = Index("k", IndexSpace("_array_extent_3", "matrix", 3))

    x = input_tensor("x", TensorSpec((n, d), dtype="float64", role="input"))
    w = input_tensor("w", TensorSpec((d, w_d), dtype="float64", role="input"))
    y = sin(einsum("nd,dk->nk", x, w))
    s = reduce_sum(multiply(y, y), (0, 1))
    prog = Program({"y": y, "s": s})

    rng = np.random.default_rng(17)
    w_val = rng.normal(size=(4, 3))

    runner1 = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_val},
        cache_dir=tmp_path,
    )
    runner2 = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_val},
        cache_dir=tmp_path,
    )
    try:
        # Second compilation reuses the exact cached shared library.
        assert runner1.so_path == runner2.so_path
        assert runner1.so_path.is_file()

        for n_rt in (2, 5, 11):
            x_rt = rng.normal(size=(n_rt, 4))
            out = runner1.run({"x": x_rt})
            y_ref = np.sin(x_rt @ w_val)
            s_ref = float(np.sum(y_ref * y_ref))
            np.testing.assert_allclose(out["y"], y_ref, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(out["s"], s_ref, atol=1e-12, rtol=1e-12)
    finally:
        runner1.close()
        runner2.close()


def test_torch_compile_native_cpu_forward_and_backward(tmp_path: Path) -> None:
    """torch.compile(..., backend='generative_compiler') executes natively and supports backward()."""
    torch.manual_seed(42)
    model = torch.nn.Sequential(
        torch.nn.Linear(6, 12),
        torch.nn.SiLU(),
        torch.nn.Linear(12, 4),
    ).double()

    compiled = torch.compile(
        model,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": "native_cpu",
            "enable_autograd": True,
            "cache_dir": str(tmp_path),
        },
    )

    x_eager = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = model(x_eager)
    y_comp = compiled(x_comp)
    torch.testing.assert_close(y_comp, y_eager, atol=1e-11, rtol=1e-11)

    # Verify compiled reverse-mode VJP autograd bridge matches eager backward!
    loss_eager = (y_eager * y_eager).sum()
    loss_comp = (y_comp * y_comp).sum()
    loss_eager.backward()
    loss_comp.backward()
    assert x_comp.grad is not None and x_eager.grad is not None
    torch.testing.assert_close(x_comp.grad, x_eager.grad, atol=1e-11, rtol=1e-11)

    # Repeated calls reuse the compiled shared library cleanly.
    x2 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    y2 = compiled(x2)
    torch.testing.assert_close(y2, model(x2.detach()), atol=1e-11, rtol=1e-11)
    y2.sum().backward()
    assert x2.grad is not None


def test_torch_compile_native_cpu_multi_output_and_modes(tmp_path: Path) -> None:
    """Verify multi-output functions and auto/interpreter/native_cpu execution options."""

    def fn(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.sin(a @ b)
        return z, (z * z).sum(dim=-1)

    a = torch.randn(4, 5, dtype=torch.float32, requires_grad=True)
    b = torch.randn(5, 3, dtype=torch.float32, requires_grad=True)

    ref_z, ref_s = fn(a.detach(), b.detach())
    for mode in ("auto", "native_cpu", "interpreter"):
        comp = torch.compile(
            fn,
            backend="generative_compiler",
            options={"execution": mode, "cache_dir": str(tmp_path)},
        )
        a_c = a.detach().clone().requires_grad_(True)
        b_c = b.detach().clone().requires_grad_(True)
        z, s = comp(a_c, b_c)
        torch.testing.assert_close(z, ref_z, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s, ref_s, atol=1e-5, rtol=1e-5)
        (z.sum() + 0.5 * s.sum()).backward()

        a_e = a.detach().clone().requires_grad_(True)
        b_e = b.detach().clone().requires_grad_(True)
        ze, se = fn(a_e, b_e)
        (ze.sum() + 0.5 * se.sum()).backward()
        torch.testing.assert_close(a_c.grad, a_e.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b_c.grad, b_e.grad, atol=1e-5, rtol=1e-5)


def test_compile_jax_function_native_cpu(tmp_path: Path) -> None:
    """compile_jax_function lowers and runs a pure JAX function natively without XLA."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import compile_jax_function

    def jax_fn(x, w):
        h = jnp.tanh(x @ w)
        return h, jnp.sum(h * h, axis=-1)

    rng = np.random.default_rng(99)
    x0 = jnp.asarray(rng.normal(size=(6, 4)).astype(np.float32))
    w0 = jnp.asarray(rng.normal(size=(4, 5)).astype(np.float32))

    compiled = compile_jax_function(
        jax_fn, (x0, w0), backend="cpu", cache_dir=str(tmp_path)
    )
    x1 = rng.normal(size=(6, 4)).astype(np.float32)
    w1 = rng.normal(size=(4, 5)).astype(np.float32)
    h_nat, s_nat = compiled(x1, w1)
    h_ref, s_ref = jax_fn(jnp.asarray(x1), jnp.asarray(w1))
    np.testing.assert_allclose(h_nat, np.asarray(h_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(s_nat, np.asarray(s_ref), atol=1e-5, rtol=1e-5)
    compiled._generative_compiler_runner.close()
    assert jax is not None


def test_execute_parity_smoke() -> None:
    """Quick smoke check that pure TensorIR execute remains intact."""
    i = Index("i", IndexSpace("n", "batch", 3))
    x = input_tensor("x", TensorSpec((i,), dtype="float64", role="input"))
    res = execute(Program({"y": add(x, x)}), {"x": np.array([1.0, 2.0, 3.0])})
    np.testing.assert_allclose(res.outputs["y"], [2.0, 4.0, 6.0])
