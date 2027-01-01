"""L3 Hypothesis Property-Based Compiler Fuzzing Suite.

Continuously verifies fundamental compiler invariants on randomly generated
TensorIR and PyTorch expression DAGs:

1. Optimizer semantic equivalence: ``execute(prog) == execute(optimize(prog))``
2. Backend soundness: ``NativeTensorProgram`` parity + ``emit_cuda`` validity
3. Higher-order AD soundness: symbolic VJP, JVP, and 2nd-order HVP vs central
   finite differences
4. PyTorch FX & JAX Jaxpr frontend soundness: ``lower_fx_to_tensor_ir`` and
   ``lower_jaxpr_to_tensor_ir`` + VJP vs eager PyTorch / JAX
"""

from __future__ import annotations

import importlib.util
import typing

import numpy as np
import pytest
from framework import (
    GeneratedProgram,
    assert_ad_parity,
    assert_allclose_typed,
    assert_program_parity,
    tensorir_dag_strategy,
)
from generative_compiler.tensor import Program, execute, optimize, transpose_program
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

if typing.TYPE_CHECKING:
    from pathlib import Path

_FUZZ_SETTINGS = settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    derandomize=True,
)


@pytest.mark.property
@_FUZZ_SETTINGS
@given(
    gen=tensorir_dag_strategy(
        dtypes=("float32", "float64"),
        min_ops=2,
        max_ops=6,
        allow_where=True,
        scalar_output=False,
    )
)
def test_property_optimizer_preserves_semantics(gen: GeneratedProgram) -> None:
    """Property: ``optimize(prog)`` must match ``prog`` identically on random DAGs."""
    raw = execute(gen.program, gen.feeds).outputs["out"]
    opt_prog = optimize(gen.program)
    live_in = {nd.attrs["name"] for nd in opt_prog.live_nodes if nd.op == "input"}
    opt = execute(
        opt_prog, {k: v for k, v in gen.feeds.items() if k in live_in}
    ).outputs["out"]
    tol = 1e-4 if gen.dtype == "float32" else 1e-11
    assert_allclose_typed(opt, raw, rtol=tol, atol=tol, err_msg=gen.description)


@pytest.mark.property
@settings(
    max_examples=8,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    derandomize=True,
)
@given(
    gen=tensorir_dag_strategy(
        dtypes=("float64",),
        min_ops=2,
        max_ops=5,
        allow_where=True,
        scalar_output=False,
    )
)
def test_property_native_cpu_and_cuda_emit_parity(
    tmp_path: Path, gen: GeneratedProgram
) -> None:
    """Property: random float64 DAGs match NativeTensorProgram and emit valid CUDA."""
    assert_program_parity(
        gen.program,
        gen.feeds,
        backends=("interpreter", "optimize", "native_cpu", "cuda_emit"),
        tmp_path=tmp_path,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.property
@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    derandomize=True,
)
@given(
    gen=tensorir_dag_strategy(
        dtypes=("float64",),
        min_ops=2,
        max_ops=5,
        allow_where=False,
        scalar_output=True,
    )
)
def test_property_vjp_jvp_and_hvp_match_finite_differences(
    gen: GeneratedProgram,
) -> None:
    """Property: symbolic 1st-order VJP/JVP and 2nd-order HVP match finite differences."""
    live_inputs = {
        nd.attrs["name"] for nd in gen.program.live_nodes if nd.op == "input"
    }
    active_diff = tuple(nm for nm in gen.diff_inputs if nm in live_inputs)
    if not active_diff:
        return
    assert_ad_parity(
        gen.program,
        gen.feeds,
        output_name="out",
        diff_inputs=active_diff,
        eps=1e-6,
        check_vjp=True,
        check_jvp=True,
        check_hvp=True,
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.property
@pytest.mark.frontend
@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="PyTorch is not installed",
)
@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)
@given(
    ops=st.lists(
        st.sampled_from(
            (
                "add",
                "sub",
                "mul",
                "sin",
                "cos",
                "tanh",
                "silu",
                "matmul",
                "transpose",
                "mean_sub",
            )
        ),
        min_size=2,
        max_size=5,
    ),
    d0=st.integers(min_value=2, max_value=4),
    d1=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=0, max_value=50_000),
)
def test_property_torch_fx_random_dag_forward_and_grad_parity(
    ops: list[str], d0: int, d1: int, seed: int
) -> None:
    """Property: random PyTorch expression graphs lower via ``lower_fx_to_tensor_ir``
    and match eager PyTorch in both primal value and reverse-mode gradients.
    """
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    rng = np.random.default_rng(seed)
    x_np = rng.uniform(-1.0, 1.0, size=(d0, d1)).astype(np.float64)
    y_np = rng.uniform(-1.0, 1.0, size=(d0, d1)).astype(np.float64)
    w_np = rng.uniform(-0.5, 0.5, size=(d1, d1)).astype(np.float64)

    def fn(x: typing.Any, y: typing.Any, w: typing.Any) -> typing.Any:
        cur = x
        for idx, op in enumerate(ops):
            other = y if idx % 2 == 0 else cur
            if op == "add":
                cur = cur + other
            elif op == "sub":
                cur = cur - 0.5 * other
            elif op == "mul":
                cur = cur * (0.5 * other + 0.5)
            elif op == "sin":
                cur = torch.sin(cur)
            elif op == "cos":
                cur = torch.cos(cur)
            elif op == "tanh":
                cur = torch.tanh(cur)
            elif op == "silu":
                cur = F.silu(cur)
            elif op == "matmul":
                cur = cur @ w
            elif op == "transpose":
                cur = cur.t().t()
            elif op == "mean_sub":
                cur = cur - cur.mean(dim=-1, keepdim=True)
        return cur.sum()

    xt = torch.as_tensor(x_np).requires_grad_(True)
    yt = torch.as_tensor(y_np).requires_grad_(True)
    wt = torch.as_tensor(w_np).requires_grad_(True)
    e_ref = fn(xt, yt, wt)
    g_ref = torch.autograd.grad(e_ref, (xt, yt, wt), allow_unused=True)

    prog, tr = lower_fx_to_tensor_ir(
        fn,
        (xt.detach(), yt.detach(), wt.detach()),
        input_names=("x", "y", "w"),
        differentiable_inputs={"x", "y", "w"},
        default_float_dtype="float64",
    )
    feeds = {**tr.weights, "x": x_np, "y": y_np, "w": w_np}
    live_in = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    got_e = execute(prog, {k: v for k, v in feeds.items() if k in live_in}).outputs[
        "out"
    ]
    np.testing.assert_allclose(got_e, e_ref.detach().numpy(), rtol=1e-11, atol=1e-11)

    active = tuple(nm for nm in ("x", "y", "w") if nm in live_in)
    if active:
        vjp = transpose_program(
            Program({"out": prog.outputs["out"]}, prog.nodes),
            ("out",),
            inputs=active,
        )
        vjp_feeds = {**feeds, "bar_out": np.array(1.0, dtype=np.float64)}
        vjp_in = {nd.attrs["name"] for nd in vjp.program.live_nodes if nd.op == "input"}
        vjp_out = execute(
            vjp.program, {k: v for k, v in vjp_feeds.items() if k in vjp_in}
        ).outputs
        ref_map: dict[str, typing.Any] = dict(zip(("x", "y", "w"), g_ref, strict=True))
        for nm in active:
            if ref_map[nm] is not None:
                np.testing.assert_allclose(
                    vjp_out[f"bar_{nm}"],
                    ref_map[nm].detach().numpy(),
                    rtol=1e-10,
                    atol=1e-10,
                )


@pytest.mark.property
@settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)
@given(
    gen=tensorir_dag_strategy(
        min_ops=2, max_ops=6, dtypes=("float32",), allow_where=True
    )
)
def test_property_optimizer_and_backend_equivalence_fp32(gen: GeneratedProgram) -> None:
    """Property: random float32 TensorIR DAGs preserve semantics across optimize and CUDA emit."""
    assert_program_parity(
        gen.program,
        gen.feeds,
        backends=("interpreter", "optimize", "cuda_emit"),
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.property
@pytest.mark.frontend
@pytest.mark.skipif(
    importlib.util.find_spec("jax") is None,
    reason="JAX is not installed",
)
@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)
@given(
    ops=st.lists(
        st.sampled_from(
            (
                "add",
                "sub",
                "mul",
                "sin",
                "cos",
                "tanh",
                "sigmoid",
                "matmul",
                "transpose",
                "mean_sub",
                "erf",
                "erfc",
            )
        ),
        min_size=2,
        max_size=5,
    ),
    d0=st.integers(min_value=2, max_value=4),
    d1=st.integers(min_value=2, max_value=4),
    seed=st.integers(min_value=0, max_value=50_000),
)
def test_property_jax_jaxpr_random_dag_forward_and_grad_parity(
    ops: list[str], d0: int, d1: int, seed: int
) -> None:
    """Property: random JAX DAGs lower via lower_jaxpr_to_tensor_ir and match eager JAX + jax.grad."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import lower_jaxpr_to_tensor_ir

    prev_x64 = bool(getattr(jax.config, "x64_enabled", False))
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(seed)
        x_np = rng.uniform(0.25, 1.0, size=(d0, d1)).astype(np.float64)
        y_np = rng.uniform(0.25, 1.0, size=(d0, d1)).astype(np.float64)
        w_np = rng.uniform(-0.5, 0.5, size=(d1, d1)).astype(np.float64)

        def fn(x: typing.Any, y: typing.Any, w: typing.Any) -> typing.Any:
            cur = x
            for idx, op in enumerate(ops):
                other = y if idx % 2 == 0 else cur
                if op == "add":
                    cur = cur + other
                elif op == "sub":
                    cur = cur - 0.5 * other
                elif op == "mul":
                    cur = cur * (0.5 * other + 0.5)
                elif op == "sin":
                    cur = jnp.sin(cur)
                elif op == "cos":
                    cur = jnp.cos(cur)
                elif op == "tanh":
                    cur = jnp.tanh(cur)
                elif op == "sigmoid":
                    cur = jax.nn.sigmoid(cur)
                elif op == "matmul":
                    cur = cur @ w
                elif op == "transpose":
                    cur = jnp.swapaxes(jnp.swapaxes(cur, 0, 1), 0, 1)
                elif op == "mean_sub":
                    cur = cur - jnp.mean(cur, axis=-1, keepdims=True)
                elif op == "erf":
                    cur = jax.scipy.special.erf(cur * 0.5)
                elif op == "erfc":
                    cur = jax.scipy.special.erfc(cur * 0.5)
            return jnp.sum(cur)

        xj, yj, wj = jnp.asarray(x_np), jnp.asarray(y_np), jnp.asarray(w_np)
        e_ref = np.asarray(fn(xj, yj, wj), dtype=np.float64)
        g_ref = jax.grad(fn, argnums=(0, 1, 2))(xj, yj, wj)

        from generative_compiler.mlip.array_api_trace import ArrayApiTracer

        tr = ArrayApiTracer()
        sx = tr.register_input("x", x_np.shape, dtype="float64", differentiable=True)
        sy = tr.register_input("y", y_np.shape, dtype="float64", differentiable=True)
        sw = tr.register_input("w", w_np.shape, dtype="float64", differentiable=True)
        tr, out = lower_jaxpr_to_tensor_ir(
            fn,
            (xj, yj, wj),
            tracer=tr,
            sym_inputs=(sx, sy, sw),
            default_float_dtype="float64",
        )
        prog = optimize(Program({"out": out.node}))
        feeds = {**tr.weights, "x": x_np, "y": y_np, "w": w_np}
        live_in = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
        got_e = execute(prog, {k: v for k, v in feeds.items() if k in live_in}).outputs[
            "out"
        ]
        has_erf = "erf" in ops or "erfc" in ops
        tol = 1e-4 if has_erf else 1e-10
        np.testing.assert_allclose(got_e, e_ref, rtol=tol, atol=tol)

        active = tuple(nm for nm in ("x", "y", "w") if nm in live_in)
        if active:
            vjp = transpose_program(
                prog,
                ("out",),
                inputs=active,
                allow_external_mask_where=True,
                allow_comparison_where=True,
            )
            vjp_feeds = {**feeds, "bar_out": np.array(1.0, dtype=np.float64)}
            vjp_in = {
                nd.attrs["name"] for nd in vjp.program.live_nodes if nd.op == "input"
            }
            vjp_out = execute(
                vjp.program, {k: v for k, v in vjp_feeds.items() if k in vjp_in}
            ).outputs
            ref_map = {
                "x": np.asarray(g_ref[0], dtype=np.float64),
                "y": np.asarray(g_ref[1], dtype=np.float64),
                "w": np.asarray(g_ref[2], dtype=np.float64),
            }
            for nm in active:
                np.testing.assert_allclose(
                    vjp_out[f"bar_{nm}"], ref_map[nm], rtol=tol, atol=tol
                )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
