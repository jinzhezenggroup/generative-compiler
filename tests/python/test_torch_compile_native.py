"""End-to-end tests for native CPU JIT execution in torch.compile and JAX frontends."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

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

if TYPE_CHECKING:
    from pathlib import Path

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

    from generative_compiler.torch_fx import get_last_torch_compile_execution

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

        exec_meta = get_last_torch_compile_execution()
        if mode in ("auto", "native_cpu"):
            assert exec_meta["forward"]["selected_backend"] == "native_cpu"
            assert exec_meta["forward"]["fallback_reason"] is None
            assert exec_meta["backward"]["selected_backend"] == "native_cpu"
            assert exec_meta["backward"]["fallback_reason"] is None
        else:
            assert exec_meta["forward"]["selected_backend"] == "interpreter"
            assert exec_meta["forward"]["fallback_reason"] == "requested_interpreter"
            assert exec_meta["backward"]["selected_backend"] == "interpreter"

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

    def jax_fn(x: Any, w: Any) -> tuple[Any, Any]:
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
    cast("Any", compiled)._generative_compiler_runner.close()
    assert jax is not None


def test_execute_parity_smoke() -> None:
    """Quick smoke check that pure TensorIR execute remains intact."""
    i = Index("i", IndexSpace("n", "batch", 3))
    x = input_tensor("x", TensorSpec((i,), dtype="float64", role="input"))
    res = execute(Program({"y": add(x, x)}), {"x": np.array([1.0, 2.0, 3.0])})
    np.testing.assert_allclose(res.outputs["y"], [2.0, 4.0, 6.0])


def test_native_jit_dynamic_factor_and_static_shape_validation(tmp_path: Path) -> None:
    """Verify (symbol, factor) dynamic axes and static shape/rank validation in native_jit."""
    from generative_compiler.tensor.native_jit import compile_and_load

    ax_2n = Index("n2", IndexSpace("two_n", "batch", 6))
    ax_k = Index("k", IndexSpace("feat", "matrix", 3))
    x = input_tensor("x", TensorSpec((ax_2n, ax_k), dtype="float64", role="input"))
    prog = Program({"y": add(x, x)})

    exe = compile_and_load(
        prog,
        backend="cpu",
        symbol_order=("N",),
        dynamic_axes={"x": {0: ("N", 2)}},
        cache_dir=str(tmp_path),
    )
    try:
        arr = np.arange(30, dtype=np.float64).reshape(10, 3)  # N=5 -> 2*N=10
        out = exe.run({"x": arr})["y"]
        np.testing.assert_allclose(out, 2.0 * arr)
        with pytest.raises(ValueError, match="static axis"):
            exe.run({"x": np.zeros((10, 4), dtype=np.float64)})
        with pytest.raises(ValueError, match="rank mismatch"):
            exe.run({"x": np.zeros((10,), dtype=np.float64)})
    finally:
        exe.close()


def test_torch_compile_pruned_grad_fft_backward_and_fp16_fallback(
    tmp_path: Path,
) -> None:
    """Verify pruned requires_grad inputs, complex/FFT backward, and fp16 interpreter fallback."""
    torch = pytest.importorskip("torch")

    # 1. Unused requires_grad input must receive None gradient (not crash)
    def fn_pruned(x: torch.Tensor, unused: torch.Tensor) -> torch.Tensor:
        return (x * x).sum()

    compiled_pruned = torch.compile(
        fn_pruned,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": "native_cpu",
            "enable_autograd": True,
            "cache_dir": str(tmp_path),
        },
    )
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    unused = torch.tensor([4.0, 5.0], dtype=torch.float64, requires_grad=True)
    compiled_pruned(x, unused).backward()
    torch.testing.assert_close(x.grad, 2.0 * x.detach())
    assert unused.grad is None

    # 2. Backward through torch.fft.rfft / complex arithmetic (exercises _rebuild_node)
    def fn_fft(a: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        af = torch.fft.rfft(a, dim=-1)
        wf = torch.complex(wr, wi)
        y = torch.fft.irfft(af * wf, n=8, dim=-1)
        return (y * y).sum()

    compiled_fft = torch.compile(
        fn_fft,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": "interpreter",
            "enable_autograd": True,
        },
    )
    a1 = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    wr1 = torch.randn(5, dtype=torch.float64, requires_grad=True)
    wi1 = torch.randn(5, dtype=torch.float64, requires_grad=True)
    a2 = a1.detach().clone().requires_grad_(True)
    wr2 = wr1.detach().clone().requires_grad_(True)
    wi2 = wi1.detach().clone().requires_grad_(True)
    compiled_fft(a1, wr1, wi1).backward()
    fn_fft(a2, wr2, wi2).backward()
    torch.testing.assert_close(a1.grad, a2.grad, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(wr1.grad, wr2.grad, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(wi1.grad, wi2.grad, atol=1e-10, rtol=1e-10)

    # 3. float16 input in interpreter fallback must cast cleanly instead of failing dtype check
    compiled_fp16 = torch.compile(
        lambda t: t * 2.0 + 1.0,
        backend="generative_compiler",
        options={"default_float_dtype": "float32", "execution": "interpreter"},
    )
    t16 = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float16)
    y16 = compiled_fp16(t16)
    torch.testing.assert_close(
        y16.float(), t16.float() * 2.0 + 1.0, atol=1e-3, rtol=1e-3
    )


@pytest.mark.parametrize("execution", ["interpreter", "native_cpu"])
def test_detach_blocks_only_the_detached_branch(execution: str, tmp_path: Path) -> None:
    def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (x * x.detach()).sum(), (x * x.clone()).sum()

    x = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    compiled = torch.compile(
        fn,
        backend="generative_compiler",
        fullgraph=True,
        dynamic=False,
        options={"execution": execution, "cache_dir": str(tmp_path)},
    )
    detached, cloned = compiled(x)
    torch.testing.assert_close((detached, cloned), fn(x))
    (g1,) = torch.autograd.grad(detached, x, retain_graph=True)
    (g2,) = torch.autograd.grad(cloned, x)
    torch.testing.assert_close(g1, x.detach())
    torch.testing.assert_close(g2, 2 * x.detach())


@pytest.mark.parametrize("dynamic", [None, True])
def test_torch_compile_symint_dynamic_shapes_and_grad(
    dynamic: bool | None, tmp_path: Path
) -> None:
    """Issue #31: torch.compile handles SymInt dynamic batch sizes, gradients, and MLIP (N, E)."""
    compile_calls = [0]
    from generative_compiler.torch_fx.backend import make_torch_compile_backend

    inner_backend = make_torch_compile_backend(
        execution="native_cpu",
        cache_dir=str(tmp_path),
    )

    def counting_backend(gm: Any, example_inputs: Any) -> Any:
        compile_calls[0] += 1
        return inner_backend(gm, example_inputs)

    def f(x: torch.Tensor) -> torch.Tensor:
        return x.sin().sum()

    compiled = torch.compile(
        f, backend=counting_backend, fullgraph=True, dynamic=dynamic
    )
    for n in (4, 7, 5, 7, 11):
        x_ref = torch.arange(1, n + 1, dtype=torch.float32, requires_grad=True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        y_ref = f(x_ref)
        y_cmp = compiled(x_cmp)
        torch.testing.assert_close(y_cmp, y_ref, atol=1e-5, rtol=1e-5)
        y_ref.backward()
        y_cmp.backward()
        torch.testing.assert_close(x_cmp.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

    # dynamic=True compiles strictly once across all 5 varying shapes!
    if dynamic is True:
        assert compile_calls[0] == 1
    else:
        assert compile_calls[0] <= 2

    # Varying (N, E) edge-scatter graph with independent node & edge symbolic extents.
    def edge_mlip(
        edge_vec: torch.Tensor, dst_idx: torch.Tensor, atom_bias: torch.Tensor
    ) -> torch.Tensor:
        r2 = (edge_vec * edge_vec).sum(dim=-1)
        e_ij = torch.exp(-0.25 * r2)
        atom_e = atom_bias.index_add(0, dst_idx, e_ij)
        return atom_e.sum()

    c_mlip = torch.compile(
        edge_mlip,
        backend="generative_compiler",
        fullgraph=True,
        options={"execution": "native_cpu", "cache_dir": str(tmp_path)},
    )
    rng = np.random.default_rng(11)
    for n_at, n_ed in ((5, 13), (9, 24), (6, 17)):
        ev = torch.tensor(
            rng.normal(size=(n_ed, 3)), dtype=torch.float32, requires_grad=True
        )
        di = torch.tensor(rng.integers(0, n_at, size=(n_ed,)), dtype=torch.int64)
        ab = torch.tensor(
            rng.normal(size=(n_at,)), dtype=torch.float32, requires_grad=True
        )
        ev_c = ev.detach().clone().requires_grad_(True)
        ab_c = ab.detach().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(ev_c, 0)
        torch._dynamo.mark_dynamic(di, 0)
        torch._dynamo.mark_dynamic(ab_c, 0)
        er = edge_mlip(ev, di, ab)
        ec = c_mlip(ev_c, di, ab_c)
        torch.testing.assert_close(ec, er, atol=1e-5, rtol=1e-5)
        er.backward()
        ec.backward()
        torch.testing.assert_close(ev_c.grad, ev.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ab_c.grad, ab.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("execution", ["native_cpu", "interpreter"])
def test_torch_compile_double_backward_gradgradcheck_and_force_loss(
    execution: str, tmp_path: Path
) -> None:
    """Issue #32: create_graph=True preserves the derivative graph for double backward,
    passing gradcheck/gradgradcheck and edge-model force-loss parameter gradients."""

    def cubic(x: torch.Tensor) -> torch.Tensor:
        return (x * x * x).sum()

    compiled = torch.compile(
        cubic,
        fullgraph=True,
        dynamic=False,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": execution,
            "cache_dir": str(tmp_path),
        },
    )
    x = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(compiled(x), x, create_graph=True)
    assert g.requires_grad is True
    torch.testing.assert_close(g, torch.tensor([12.0, 27.0], dtype=torch.float64))
    (hv,) = torch.autograd.grad(g.sum(), x)
    torch.testing.assert_close(hv, torch.tensor([12.0, 18.0], dtype=torch.float64))

    # Full float64 gradcheck & gradgradcheck on smooth multi-output function with nontrivial seeds.
    def smooth_multi(
        a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.sin(a * b) + 0.5 * a * a
        return z.sum(), (z * b).sum(dim=-1)

    c_multi = torch.compile(
        smooth_multi,
        fullgraph=True,
        dynamic=False,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": execution,
            "cache_dir": str(tmp_path),
        },
    )
    a0 = torch.tensor(
        [[0.4, -0.7], [1.1, 0.3]], dtype=torch.float64, requires_grad=True
    )
    b0 = torch.tensor(
        [[0.6, 0.9], [-0.5, 0.8]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(c_multi, (a0, b0), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradgradcheck(c_multi, (a0, b0), eps=1e-6, atol=1e-5)

    # Edge-model force-loss parameter gradient parity vs eager PyTorch!
    def edge_energy(edge_vec: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        r2 = (edge_vec * edge_vec).sum(dim=-1, keepdim=True)
        h = torch.tanh(r2 * w[None, :])
        return (h * h).sum()

    c_edge = torch.compile(
        edge_energy,
        fullgraph=True,
        dynamic=False,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": execution,
            "cache_dir": str(tmp_path),
        },
    )
    ev = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
    w_ref = torch.randn(4, dtype=torch.float64, requires_grad=True)
    w_cmp = w_ref.detach().clone().requires_grad_(True)
    ev_c = ev.detach().clone().requires_grad_(True)

    (f_ref,) = torch.autograd.grad(edge_energy(ev, w_ref), ev, create_graph=True)
    (gw_ref,) = torch.autograd.grad((f_ref * f_ref).sum(), w_ref)

    (f_cmp,) = torch.autograd.grad(c_edge(ev_c, w_cmp), ev_c, create_graph=True)
    (gw_cmp,) = torch.autograd.grad((f_cmp * f_cmp).sum(), w_cmp)
    torch.testing.assert_close(gw_cmp, gw_ref, atol=1e-9, rtol=1e-9)
