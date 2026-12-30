"""Tests for general higher-order AD, Array API 2024+, torch_fx, and dynamic CUDA fusion improvements."""

from __future__ import annotations

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    compile_dynamic_program,
    einsum,
    execute,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    reshape,
    runtime_indexed_select,
    slice_tensor,
    transpose,
    transpose_program,
)


def test_higher_order_ad_slice_scatter_axis_collision() -> None:
    """Verify 2nd-order AD through slice/chunk (e.g. SwiGLU) avoids axis-name collision and matches FD."""
    rng = np.random.default_rng(7)
    n, d_in, h = 6, 4, 3
    n_i = Index("n", IndexSpace(f"_array_extent_{n}", "matrix", n))
    d_i = Index("d", IndexSpace(f"_array_extent_{d_in}", "matrix", d_in))
    c_i = Index("c", IndexSpace(f"_array_extent_{2 * h}", "matrix", 2 * h))

    x = input_tensor("x", TensorSpec((n_i, d_i), dtype="float64", role="parameter", differentiable=True))
    w = input_tensor("w", TensorSpec((d_i, c_i), dtype="float64", role="parameter", differentiable=True))
    h_pre = einsum("nd,dc->nc", x, w)
    a = slice_tensor(h_pre, ((0, n), (0, h)))
    g = reshape(slice_tensor(h_pre, ((0, n), (h, 2 * h))), a.spec.indices)
    out = reduce_sum(multiply(a, g), (0, 1))
    prog = optimize(Program({"e": out}))

    # 1st-order AD wrt x (produces scatter_add on sliced axis)
    vjp1 = transpose_program(prog, ("e",), inputs=("x",))
    seed1 = next(iter(vjp1.input_map))
    gx_name = next(g_nm for g_nm, orig in vjp1.output_map.items() if orig == "x")
    gx_node = vjp1.program.outputs[gx_name]

    # 2nd-order AD: d(sum(gx^2)) / dw
    loss_prog = optimize(Program({"loss": reduce_sum(multiply(gx_node, gx_node), (0, 1))}))
    vjp2 = transpose_program(loss_prog, ("loss",), inputs=("w",))
    seed2 = next(iter(vjp2.input_map))
    gw_name = next(g_nm for g_nm, orig in vjp2.output_map.items() if orig == "w")

    x_np = rng.normal(size=(n, d_in))
    w_np = rng.normal(size=(d_in, 2 * h))
    feeds = {"x": x_np, "w": w_np, seed1: np.array(1.0), seed2: np.array(1.0)}
    gw_ad = execute(vjp2.program, feeds).outputs[gw_name]

    # Finite-difference check on loss(w)
    eps = 1e-6
    gw_fd = np.zeros_like(w_np)
    for i in range(d_in):
        for j in range(2 * h):
            wp = w_np.copy()
            wp[i, j] += eps
            wm = w_np.copy()
            wm[i, j] -= eps
            lp = float(execute(loss_prog, {"x": x_np, "w": wp, seed1: np.array(1.0)}).outputs["loss"])
            lm = float(execute(loss_prog, {"x": x_np, "w": wm, seed1: np.array(1.0)}).outputs["loss"])
            gw_fd[i, j] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(gw_ad, gw_fd, atol=1e-6, rtol=1e-5)


def test_array_api_tracer_logaddexp_asinh_cumsum_and_bounded_int64() -> None:
    """Verify ArrayApiTracer supports logaddexp, asinh/arcsinh, cumulative_sum, and bounded int64 clip/maximum."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (5,), dtype="float64", differentiable=True)
    y = tr.register_input("y", (5,), dtype="float64", differentiable=True)
    idx = tr.register_input("idx", (5,), dtype="int64", value_bound=4)
    with tr.activate():
        lae = tr.logaddexp(x, y)
        ash = tr.asinh(x)
        ash_alias = tr.arcsinh(y)
        cs = tr.cumulative_sum(x, axis=0)
        cs_const = tr.cumulative_sum(np.array([2, 3, 5], dtype=np.int64), axis=0)
        idx_clipped = tr.clip(idx, 0, 3)
        idx_maxed = tr.maximum(idx_clipped, tr.zeros_like(idx_clipped))
        tbl = tr.asarray(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), dtype="float64")
        gathered = tr.take(tbl, idx_maxed, axis=0)

    prog = optimize(
        Program(
            {
                "lae": lae.node,
                "ash": ash.node,
                "ash2": ash_alias.node,
                "cs": cs.node,
                "cs_const": cs_const.node,
                "gathered": gathered.node,
            }
        )
    )
    x_np = np.array([-3.0, -0.5, 0.0, 0.7, 4.0], dtype=np.float64)
    y_np = np.array([2.0, -1.5, 0.0, -0.2, -5.0], dtype=np.float64)
    idx_np = np.array([0, 3, 1, 2, 0], dtype=np.int64)
    out = execute(prog, {**tr.weights, "x": x_np, "y": y_np, "idx": idx_np}).outputs

    np.testing.assert_allclose(out["lae"], np.logaddexp(x_np, y_np), atol=1e-12)
    np.testing.assert_allclose(out["ash"], np.arcsinh(x_np), atol=1e-12)
    np.testing.assert_allclose(out["ash2"], np.arcsinh(y_np), atol=1e-12)
    np.testing.assert_allclose(out["cs"], np.cumsum(x_np), atol=1e-12)
    np.testing.assert_array_equal(out["cs_const"], np.array([2, 5, 10], dtype=np.int64))
    np.testing.assert_allclose(out["gathered"], np.array([1.0, 4.0, 2.0, 3.0, 1.0]), atol=1e-12)


def test_dynamic_cuda_virtual_gather_fusion_and_row_decomp_codegen() -> None:
    """Verify virtual-view runtime_indexed_select fuses into EdgeLocal SMEM and avoids redundant HBM tensors."""
    n_t, e_t = 17, 29
    n_i = Index("n", IndexSpace(f"_array_extent_{n_t}", "matrix", n_t))
    e_i = Index("e", IndexSpace(f"_array_extent_{e_t}", "matrix", e_t))
    k_i = Index("k", IndexSpace("_array_extent_4", "matrix", 4))
    c_i = Index("c", IndexSpace("_array_extent_32", "matrix", 32))
    m_i = Index("m", IndexSpace("_array_extent_4", "matrix", 4))

    h_node = input_tensor("h_node", TensorSpec((k_i, n_i, c_i), dtype="float32", role="input"))
    src_idx = input_tensor("src_idx", TensorSpec((e_i,), dtype="int64", role="input"))
    dst_idx = input_tensor("dst_idx", TensorSpec((e_i,), dtype="int64", role="input"))
    rot = input_tensor("rot", TensorSpec((e_i, m_i, k_i), dtype="float32", role="input"))

    # Virtual transpose (K, N, C) -> (N, K, C), gathered by src & dst, summed, then contracted by edge matrix.
    h_nkc = transpose(h_node, (1, 0, 2))
    h_src = runtime_indexed_select(h_nkc, ((0, src_idx),), e_i)
    h_dst = runtime_indexed_select(h_nkc, ((0, dst_idx),), e_i)
    h_sum = add(h_src, h_dst)
    out = einsum("emk,ekc->emc", rot, h_sum)
    prog = optimize(Program({"out": out}))

    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={
            "h_node": {1: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
            "rot": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"src_idx": "N", "dst_idx": "N"},
        target="sm_120",
    )
    # Virtual-view gathers + add + einsum fuse into a single EdgeLocal region with zero standalone _gen kernels!
    assert bundle.manifest["node_local_region_count"] >= 1
    assert "_gen(" not in bundle.cuda_source
    assert "__ldg(" in bundle.cuda_source


def test_torch_fx_cumsum_asinh_logaddexp_and_gemm_precision_option() -> None:
    """Verify CoreAtenFxLowerer handles cumsum/asinh/logaddexp and accepts gemm_precision option."""
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import make_torch_compile_backend

    def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(torch.asinh(x) + torch.logaddexp(x, y), dim=0)

    compiled = torch.compile(
        fn,
        backend=make_torch_compile_backend(
            execution="interpreter", gemm_precision="bf16", enable_autograd=True
        ),
        dynamic=False,
    )
    x = torch.tensor([-1.5, 0.0, 0.75, 2.0], dtype=torch.float32, requires_grad=True)
    y = torch.tensor([0.5, -0.5, 1.25, -1.0], dtype=torch.float32, requires_grad=True)
    out = compiled(x, y)
    ref = fn(x, y)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
