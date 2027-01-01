"""Tests for differentiable dense linear algebra primitives across IR, AD, frontends, and native CPU/CUDA."""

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
    cholesky,
    compile_and_load,
    dot_test,
    eigh,
    eigh_values,
    eigh_vectors,
    einsum,
    execute,
    input_tensor,
    linearize,
    multiply,
    optimize,
    reduce_sum,
    solve,
    transpose_program,
    triangular_solve,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray


def _spd_batch(rng: np.random.Generator, batch: int, n: int) -> np.ndarray:
    m = rng.normal(size=(batch, n, n))
    return np.einsum("bij,bkj->bik", m, m) + 2.0 * np.eye(n)[None, :, :]


def test_cholesky_solve_trsm_eigh_ad_and_hvp() -> None:
    """Verify value, dot_test, program JVP/VJP, and 2nd-order HVP for all 5 linalg ops."""
    rng = np.random.default_rng(2026)
    b_idx = Index("b", IndexSpace("batch", "batch", 2))
    r_idx = Index("r", IndexSpace("n", "matrix", 4))
    c_idx = Index("c", IndexSpace("n", "matrix", 4))
    k_idx = Index("k", IndexSpace("k", "matrix", 3))

    a_nd = input_tensor(
        "a",
        TensorSpec(
            (b_idx, r_idx, c_idx),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    rhs_m = input_tensor(
        "rhs_m",
        TensorSpec(
            (b_idx, r_idx, k_idx),
            dtype="float64",
            role="parameter",
            differentiable=True,
        ),
    )
    rhs_v = input_tensor(
        "rhs_v",
        TensorSpec(
            (b_idx, r_idx), dtype="float64", role="parameter", differentiable=True
        ),
    )

    l_nd = cholesky(a_nd)
    x_trsm_m = triangular_solve(
        l_nd, rhs_m, lower=True, transpose_a=False, unit_diagonal=False
    )
    x_trsm_t = triangular_solve(
        l_nd, rhs_v, lower=True, transpose_a=True, unit_diagonal=False
    )
    x_sol_m = solve(a_nd, rhs_m)
    x_sol_v = solve(a_nd, rhs_v)
    w_nd, v_nd = eigh(a_nd)

    # Composite scalar loss exercising all 5 primitives together
    loss = reduce_sum(multiply(l_nd, l_nd), (0, 1, 2))
    loss_trsm = reduce_sum(multiply(x_trsm_m, x_trsm_m), (0, 1, 2))
    loss_trsm_v = reduce_sum(multiply(x_trsm_t, x_trsm_t), (0, 1))
    loss_sol = reduce_sum(multiply(x_sol_m, x_sol_m), (0, 1, 2))
    loss_sol_v = reduce_sum(multiply(x_sol_v, x_sol_v), (0, 1))
    loss_w = reduce_sum(multiply(w_nd, w_nd), (0, 1))
    # Weight eigenvectors asymmetrically so non-trivial eigenvector derivative is exercised
    v_weight = input_tensor(
        "vw", TensorSpec((b_idx, r_idx, c_idx), dtype="float64", role="input")
    )
    loss_v = reduce_sum(multiply(v_nd, v_weight), (0, 1, 2))

    # Build a well-separated SPD batch (distinct eigenvalues)
    a_val = _spd_batch(rng, 2, 4) + np.diag([0.0, 1.5, 4.0, 8.0])[None, :, :]
    feeds = {
        "a": a_val,
        "rhs_m": rng.normal(size=(2, 4, 3)),
        "rhs_v": rng.normal(size=(2, 4)),
        "vw": rng.normal(size=(2, 4, 4)),
    }
    tangents = {
        "a": rng.normal(size=(2, 4, 4)),  # intentionally non-symmetric!
        "rhs_m": rng.normal(size=(2, 4, 3)),
        "rhs_v": rng.normal(size=(2, 4)),
    }

    for name, out_node, active_ins in (
        ("chol", loss, ("a",)),
        ("trsm_m", loss_trsm, ("a", "rhs_m")),
        ("trsm_v", loss_trsm_v, ("a", "rhs_v")),
        ("sol_m", loss_sol, ("a", "rhs_m")),
        ("sol_v", loss_sol_v, ("a", "rhs_v")),
        ("eigh_w", loss_w, ("a",)),
        ("eigh_v", loss_v, ("a",)),
    ):
        prog = Program({"loss": out_node})
        # JSON round-trip check
        assert Program.from_payload(prog.to_payload()).logical_hash == prog.logical_hash

        # 1. dot_test on reference AD
        dt = dot_test(
            prog,
            feeds,
            tangents={k: tangents[k] for k in active_ins},
            cotangents={"loss": np.array(1.0)},
            atol=1e-9,
            rtol=1e-9,
        )
        assert dt.passed, f"{name} dot_test failed: {dt}"

        # 2. Pure IR-to-IR transpose_program & linearize parity
        vjp_p = transpose_program(prog, ("loss",), inputs=active_ins)
        jvp_p = linearize(prog, active_ins, outputs=("loss",))
        s_name = next(iter(vjp_p.input_map))
        vjp_outs = execute(vjp_p.program, {**feeds, s_name: np.array(1.0)}).outputs
        jvp_feeds = {**feeds, **{f"d_{k}": tangents[k] for k in active_ins}}
        dloss = float(execute(jvp_p.program, jvp_feeds).outputs["d_loss"])
        inner = 0.0
        for g_name, orig in vjp_p.output_map.items():
            inner += float(np.sum(vjp_outs[g_name] * tangents[orig]))
        np.testing.assert_allclose(inner, dloss, atol=1e-9, rtol=1e-9, err_msg=name)

        # 3. Finite-difference verification of gradient
        eps = 1e-6
        feeds_p = {**feeds}
        feeds_m = {**feeds}
        for k in active_ins:
            feeds_p[k] = feeds[k] + eps * tangents[k]
            feeds_m[k] = feeds[k] - eps * tangents[k]
        fd = (
            float(execute(prog, feeds_p).outputs["loss"])
            - float(execute(prog, feeds_m).outputs["loss"])
        ) / (2.0 * eps)
        np.testing.assert_allclose(
            dloss, fd, atol=1e-6, rtol=1e-6, err_msg=f"{name} FD"
        )

    # 4. 2nd-order HVP through solve (FEM stiffness Hessian-vector product!)
    sol_prog = Program({"loss": loss_sol_v})
    vjp_sol = transpose_program(sol_prog, ("loss",), inputs=("a",))
    g_name = next(k for k, v in vjp_sol.output_map.items() if v == "a")
    s_name = next(iter(vjp_sol.input_map))
    grad_prog = Program(
        {"g": vjp_sol.program.outputs[g_name]}, vjp_sol.program.definitions
    )
    from generative_compiler.tensor import ad_program as _adp

    grad_prog = _adp._rebuild(
        grad_prog,
        {
            nd: input_tensor(
                nd.attrs["name"],
                TensorSpec(
                    nd.spec.indices,
                    dtype=nd.spec.dtype,
                    role="parameter",
                    differentiable=True,
                ),
            )
            for nd in grad_prog.nodes
            if nd.op == "input" and nd.attrs["name"] == "a"
        },
    )
    hvp_p = linearize(grad_prog, ("a",), outputs=("g",))
    hvp_out = execute(
        hvp_p.program,
        {**feeds, s_name: np.array(1.0), "d_a": tangents["a"]},
    ).outputs["d_g"]
    eps = 1e-6
    gp = execute(
        vjp_sol.program,
        {**feeds, "a": a_val + eps * tangents["a"], s_name: np.array(1.0)},
    ).outputs[g_name]
    gm = execute(
        vjp_sol.program,
        {**feeds, "a": a_val - eps * tangents["a"], s_name: np.array(1.0)},
    ).outputs[g_name]
    np.testing.assert_allclose(hvp_out, (gp - gm) / (2.0 * eps), atol=1e-5, rtol=1e-5)


def test_linalg_native_cpu_dynamic_batch(tmp_path: Path) -> None:
    """Compile cholesky + triangular_solve + solve + eigh to native CPU with dynamic batch B."""
    b_idx = Index("b", IndexSpace("_array_extent_3", "matrix", 3))
    r_idx = Index("r", IndexSpace("_array_extent_4", "matrix", 4))
    c_idx = Index("c", IndexSpace("_array_extent_4", "matrix", 4))
    k_idx = Index("k", IndexSpace("_array_extent_2", "matrix", 2))

    a_nd = input_tensor(
        "a", TensorSpec((b_idx, r_idx, c_idx), dtype="float64", role="input")
    )
    b_nd = input_tensor(
        "b", TensorSpec((b_idx, r_idx, k_idx), dtype="float64", role="input")
    )
    l_nd = cholesky(a_nd)
    x_tri = triangular_solve(
        l_nd, b_nd, lower=True, transpose_a=False, unit_diagonal=False
    )
    x_sol = solve(a_nd, b_nd)
    w_nd = eigh_values(a_nd)
    v_nd = eigh_vectors(a_nd)
    prog = optimize(
        Program({"l": l_nd, "x_tri": x_tri, "x_sol": x_sol, "w": w_nd, "v": v_nd})
    )

    runner = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"a": {0: "B"}, "b": {0: "B"}},
        symbol_order=("B",),
        cache_dir=tmp_path,
    )
    rng = np.random.default_rng(77)
    try:
        for b_rt in (1, 5):
            a_rt = _spd_batch(rng, b_rt, 4) + np.diag([0.0, 1.0, 3.0, 7.0])[None, :, :]
            b_rt_val = rng.normal(size=(b_rt, 4, 2))
            out = runner.run({"a": a_rt, "b": b_rt_val})

            l_ref = np.linalg.cholesky(0.5 * (a_rt + np.swapaxes(a_rt, -1, -2)))
            x_sol_ref = np.linalg.solve(a_rt, b_rt_val)
            w_ref, v_ref = np.linalg.eigh(0.5 * (a_rt + np.swapaxes(a_rt, -1, -2)))
            np.testing.assert_allclose(out["l"], l_ref, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(out["x_sol"], x_sol_ref, atol=1e-11, rtol=1e-11)
            np.testing.assert_allclose(
                out["l"] @ out["x_tri"], b_rt_val, atol=1e-11, rtol=1e-11
            )
            np.testing.assert_allclose(out["w"], w_ref, atol=1e-11, rtol=1e-11)
            # Reconstruct A_sym = V diag(w) V^T
            recon = np.einsum("bik,bk,bjk->bij", out["v"], out["w"], out["v"])
            np.testing.assert_allclose(
                recon, 0.5 * (a_rt + np.swapaxes(a_rt, -1, -2)), atol=1e-11, rtol=1e-11
            )
            assert v_ref.shape == out["v"].shape
    finally:
        runner.close()


def test_linalg_frontends_array_api_torch_and_jax(tmp_path: Path) -> None:
    """Verify Array API, PyTorch torch.compile (native CPU + backward), and JAX compile_jax_function."""
    rng = np.random.default_rng(314)
    a_np = _spd_batch(rng, 2, 4) + np.diag([0.0, 1.0, 3.0, 6.0])[None, :, :]
    b_np = rng.normal(size=(2, 4, 2))

    # 1. Array API
    b_i = Index("b", IndexSpace("b", "batch", 2))
    r_i = Index("r", IndexSpace("n", "matrix", 4))
    c_i = Index("c", IndexSpace("n", "matrix", 4))
    k_i = Index("k", IndexSpace("k", "matrix", 2))

    def xp_fn(a: SymbolicArray, b: SymbolicArray) -> dict[str, SymbolicArray]:
        L = xp.linalg.cholesky(a)
        x = xp.linalg.solve(a, b)
        w, v = xp.linalg.eigh(a)
        inv_a = xp.linalg.inv(a)
        return {"L": L, "x": x, "w": w, "v": v, "inv": inv_a}

    prog_xp = trace(
        xp_fn,
        {
            "a": TensorSpec((b_i, r_i, c_i), dtype="float64", role="input"),
            "b": TensorSpec((b_i, r_i, k_i), dtype="float64", role="input"),
        },
    )
    out_xp = execute(prog_xp, {"a": a_np, "b": b_np}).outputs
    np.testing.assert_allclose(out_xp["x"], np.linalg.solve(a_np, b_np), atol=1e-12)
    np.testing.assert_allclose(
        out_xp["inv"] @ a_np, np.broadcast_to(np.eye(4), (2, 4, 4)), atol=1e-11
    )

    # 2. PyTorch torch.compile native CPU + backward!
    torch = pytest.importorskip("torch")

    def torch_gp_loss(a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        L = torch.linalg.cholesky(a)
        alpha = torch.linalg.solve(a, y)
        w, _ = torch.linalg.eigh(a)
        return (L * L).sum() + (y * alpha).sum() + (w * w).sum()

    compiled_pt = torch.compile(
        torch_gp_loss,
        backend="generative_compiler",
        options={
            "default_float_dtype": "float64",
            "execution": "native_cpu",
            "enable_autograd": True,
            "cache_dir": str(tmp_path),
        },
    )
    a_t = torch.tensor(a_np, dtype=torch.float64, requires_grad=True)
    y_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    a_ref = a_t.detach().clone().requires_grad_(True)
    y_ref = y_t.detach().clone().requires_grad_(True)

    out_pt = compiled_pt(a_t, y_t)
    out_ref = torch_gp_loss(a_ref, y_ref)
    torch.testing.assert_close(out_pt, out_ref, atol=1e-10, rtol=1e-10)
    out_pt.backward()
    out_ref.backward()
    # Compare symmetrized gradient wrt symmetric input A and exact gradient wrt y
    assert a_t.grad is not None
    assert a_ref.grad is not None
    g_pt_sym = 0.5 * (a_t.grad + a_t.grad.transpose(-1, -2))
    g_ref_sym = 0.5 * (a_ref.grad + a_ref.grad.transpose(-1, -2))
    torch.testing.assert_close(g_pt_sym, g_ref_sym, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(y_t.grad, y_ref.grad, atol=1e-9, rtol=1e-9)

    # 3. JAX compile_jax_function native CPU!
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import compile_jax_function

    def jax_linalg_fn(a: Any, b: Any) -> tuple[Any, Any, Any]:
        L = jnp.linalg.cholesky(a)
        x = jnp.linalg.solve(a, b)
        w, _ = jnp.linalg.eigh(a)
        return L, x, w

    a_j = jnp.asarray(a_np.astype(np.float32))
    b_j = jnp.asarray(b_np.astype(np.float32))
    comp_jax = compile_jax_function(
        jax_linalg_fn, (a_j, b_j), backend="cpu", cache_dir=str(tmp_path)
    )
    L_j, x_j, w_j = comp_jax(a_np.astype(np.float32), b_np.astype(np.float32))
    L_r, x_r, w_r = jax_linalg_fn(a_j, b_j)
    np.testing.assert_allclose(L_j, np.asarray(L_r), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(x_j, np.asarray(x_r), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(w_j, np.asarray(w_r), atol=1e-4, rtol=1e-4)
    cast("Any", comp_jax)._generative_compiler_runner.close()
    assert jax is not None and einsum is not None


def test_linalg_review_regressions(tmp_path: Path) -> None:
    """Verify degenerate eigh AD, scale-invariant Jacobi, UPLO/lower, uniform const, and JAX solve name."""
    from fractions import Fraction

    from generative_compiler.tensor import constant
    from generative_compiler.tensor import solve as ir_solve
    from generative_compiler.tensor.native_jit import compile_and_load

    # 1. Degenerate eigenvalues in eigh_vectors JVP/VJP must remain finite (no 1/0 NaN)
    r_idx = Index("r", IndexSpace("n", "matrix", 3))
    c_idx = Index("c", IndexSpace("n", "matrix", 3))
    a_nd = input_tensor(
        "a",
        TensorSpec(
            (r_idx, c_idx), dtype="float64", role="parameter", differentiable=True
        ),
    )
    v_nd = eigh_vectors(a_nd)
    loss_v = reduce_sum(multiply(v_nd, v_nd), (0, 1))
    prog_deg = Program({"loss": loss_v})
    a_deg = np.diag([1.0, 1.0, 5.0])
    vjp_deg = transpose_program(prog_deg, ("loss",), inputs=("a",))
    s_name = next(iter(vjp_deg.input_map))
    g_name = next(iter(vjp_deg.output_map))
    grad_a = execute(vjp_deg.program, {"a": a_deg, s_name: np.array(1.0)}).outputs[
        g_name
    ]
    assert np.all(np.isfinite(grad_a))

    # 2. Scale-invariant Jacobi on tiny 1e-16 SPD matrix + uniform constant operand to solve
    a_tiny = 1e-16 * np.array(
        [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]], dtype=np.float64
    )
    rhs_c = constant(
        (Fraction(1, 2),) * 3, TensorSpec((r_idx,), dtype="float64", role="constant")
    )
    a_in = input_tensor("a", TensorSpec((r_idx, c_idx), dtype="float64", role="input"))
    prog_nat = Program(
        {"w": eigh_values(a_in), "v": eigh_vectors(a_in), "x": ir_solve(a_in, rhs_c)}
    )
    exe = compile_and_load(prog_nat, backend="cpu", cache_dir=str(tmp_path))
    try:
        out = exe.run({"a": a_tiny})
        np.testing.assert_allclose(
            out["w"], np.linalg.eigvalsh(a_tiny), rtol=1e-10, atol=1e-26
        )
        V = out["v"]
        np.testing.assert_allclose(
            V @ np.diag(out["w"]) @ V.T, a_tiny, rtol=1e-10, atol=1e-26
        )
        np.testing.assert_allclose(
            out["x"], np.linalg.solve(a_tiny, np.full(3, 0.5)), rtol=1e-10
        )
    finally:
        exe.close()

    # 3. UPLO="U" in PyTorch eigh & lower=False in JAX eigh on non-symmetric input
    asym = np.array(
        [[4.0, 2.0, -1.0], [99.0, 5.0, 0.5], [-50.0, 30.0, 6.0]], dtype=np.float64
    )
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    prog_u, _ = lower_fx_to_tensor_ir(
        lambda m: torch.linalg.eigh(m, UPLO="U")[0],
        (torch.tensor(asym),),
        input_names=("m",),
        default_float_dtype="float64",
    )
    w_u = execute(prog_u, {"m": asym}).outputs["out"]
    np.testing.assert_allclose(
        w_u, torch.linalg.eigh(torch.tensor(asym), UPLO="U")[0].numpy(), atol=1e-12
    )

    # 4. User @jax.jit function named `solve` must NOT be hijacked + JAX eigh(UPLO="U")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from generative_compiler.jax_jaxpr import lower_jaxpr_to_tensor_ir

    asym32 = asym.astype(np.float32)
    _, sym_eigh_u = lower_jaxpr_to_tensor_ir(
        lambda m: jnp.linalg.eigh(m, UPLO="U")[0], (asym32,)
    )
    w_ju = execute(Program({"out": sym_eigh_u.node}), {"arg_0": asym32}).outputs["out"]
    np.testing.assert_allclose(
        w_ju,
        np.asarray(jnp.linalg.eigh(jnp.asarray(asym32), UPLO="U")[0]),
        atol=1e-4,
        rtol=1e-4,
    )

    @jax.jit
    def solve(a: Any, b: Any) -> Any:
        return a + b

    a32 = np.eye(3, dtype=np.float32)
    b32 = np.ones((3, 3), dtype=np.float32) * 2.0
    _, sym_add = lower_jaxpr_to_tensor_ir(lambda x, y: solve(x, y), (a32, b32))
    out_add = execute(
        Program({"out": sym_add.node}), {"arg_0": a32, "arg_1": b32}
    ).outputs["out"]
    np.testing.assert_allclose(out_add, a32 + b32, atol=1e-6)
