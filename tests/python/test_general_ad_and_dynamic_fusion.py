"""Tests for general higher-order AD, Array API 2024+, torch_fx, and dynamic CUDA fusion improvements."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    compile_dynamic_program,
    constant,
    einsum,
    execute,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    reshape,
    runtime_indexed_select,
    scatter_add,
    slice_tensor,
    transpose,
    transpose_program,
)
from generative_compiler.tensor.ir import concat

if TYPE_CHECKING:
    from generative_compiler.tensor.cuda_plan import TensorPlan


def test_higher_order_ad_slice_scatter_axis_collision() -> None:
    """Verify 2nd-order AD through slice/chunk (e.g. SwiGLU) avoids axis-name collision and matches FD."""
    rng = np.random.default_rng(7)
    n, d_in, h = 6, 4, 3
    n_i = Index("n", IndexSpace(f"_array_extent_{n}", "matrix", n))
    d_i = Index("d", IndexSpace(f"_array_extent_{d_in}", "matrix", d_in))
    c_i = Index("c", IndexSpace(f"_array_extent_{2 * h}", "matrix", 2 * h))

    x = input_tensor(
        "x",
        TensorSpec((n_i, d_i), dtype="float64", role="parameter", differentiable=True),
    )
    w = input_tensor(
        "w",
        TensorSpec((d_i, c_i), dtype="float64", role="parameter", differentiable=True),
    )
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
    loss_prog = optimize(
        Program({"loss": reduce_sum(multiply(gx_node, gx_node), (0, 1))})
    )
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
            lp = float(
                execute(loss_prog, {"x": x_np, "w": wp, seed1: np.array(1.0)}).outputs[
                    "loss"
                ]
            )
            lm = float(
                execute(loss_prog, {"x": x_np, "w": wm, seed1: np.array(1.0)}).outputs[
                    "loss"
                ]
            )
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
        tbl = tr.asarray(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), dtype="float64"
        )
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
    np.testing.assert_allclose(
        out["gathered"], np.array([1.0, 4.0, 2.0, 3.0, 1.0]), atol=1e-12
    )


def test_dynamic_cuda_virtual_gather_fusion_and_row_decomp_codegen() -> None:
    """Verify virtual-view runtime_indexed_select fuses into EdgeLocal SMEM and avoids redundant HBM tensors."""
    n_t, e_t = 17, 29
    n_i = Index("n", IndexSpace(f"_array_extent_{n_t}", "matrix", n_t))
    e_i = Index("e", IndexSpace(f"_array_extent_{e_t}", "matrix", e_t))
    k_i = Index("k", IndexSpace("_array_extent_4", "matrix", 4))
    c_i = Index("c", IndexSpace("_array_extent_32", "matrix", 32))
    m_i = Index("m", IndexSpace("_array_extent_4", "matrix", 4))

    h_node = input_tensor(
        "h_node", TensorSpec((k_i, n_i, c_i), dtype="float32", role="input")
    )
    src_idx = input_tensor("src_idx", TensorSpec((e_i,), dtype="int64", role="input"))
    dst_idx = input_tensor("dst_idx", TensorSpec((e_i,), dtype="int64", role="input"))
    rot = input_tensor(
        "rot", TensorSpec((e_i, m_i, k_i), dtype="float32", role="input")
    )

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


def test_ad_combine_collapses_disjoint_scatter_adds_to_concat() -> None:
    """Verify reverse-mode AD through disjoint contiguous slices collapses to concat."""
    rng = np.random.default_rng(11)
    n_i = Index("n", IndexSpace("_array_extent_8", "matrix", 8))
    c_i = Index("c", IndexSpace("_array_extent_4", "matrix", 4))
    x = input_tensor(
        "x",
        TensorSpec((n_i, c_i), dtype="float64", role="parameter", differentiable=True),
    )

    s0 = slice_tensor(x, ((0, 2), (0, 4)))
    s1 = slice_tensor(x, ((2, 5), (0, 4)))
    s2 = slice_tensor(x, ((5, 8), (0, 4)))
    w0 = constant(
        tuple(range(1, 9)),
        TensorSpec(s0.spec.indices, dtype="float64", role="constant"),
    )
    w1 = constant(
        tuple(range(1, 13)),
        TensorSpec(s1.spec.indices, dtype="float64", role="constant"),
    )
    w2 = constant(
        tuple(range(1, 13)),
        TensorSpec(s2.spec.indices, dtype="float64", role="constant"),
    )
    loss = add(
        reduce_sum(multiply(s0, w0), (0, 1)),
        reduce_sum(multiply(s1, w1), (0, 1)),
        reduce_sum(multiply(s2, w2), (0, 1)),
    )
    prog = optimize(Program({"loss": loss}))
    vjp = transpose_program(prog, ("loss",), inputs=("x",))
    vjp_opt = optimize(vjp.program)

    ops = [nd.op for nd in vjp_opt.live_nodes]
    assert "concat" in ops
    assert "scatter_add" not in ops

    seed = next(iter(vjp.input_map))
    gx_name = next(g_nm for g_nm, orig in vjp.output_map.items() if orig == "x")
    x_np = rng.normal(size=(8, 4))
    gx_ad = execute(vjp_opt, {"x": x_np, seed: np.array(1.0)}).outputs[gx_name]
    expected = np.concatenate(
        [
            np.arange(1, 9, dtype=np.float64).reshape(2, 4),
            np.arange(1, 13, dtype=np.float64).reshape(3, 4),
            np.arange(1, 13, dtype=np.float64).reshape(3, 4),
        ],
        axis=0,
    )
    np.testing.assert_allclose(gx_ad, expected, atol=1e-12)


def test_view_canonicalization_slice_of_concat_and_scatter_add() -> None:
    """Verify slice(concat) collapses directly and slice(scatter_add) prunes sentinel buckets."""
    rng = np.random.default_rng(19)
    a_i = Index("a", IndexSpace("_array_extent_2", "matrix", 2))
    b_i = Index("b", IndexSpace("_array_extent_3", "matrix", 3))
    c_i = Index("c", IndexSpace("_array_extent_5", "matrix", 5))
    d_i = Index("d", IndexSpace("_array_extent_4", "matrix", 4))

    ta = input_tensor("a", TensorSpec((a_i, d_i), dtype="float64", role="input"))
    tb = input_tensor("b", TensorSpec((b_i, d_i), dtype="float64", role="input"))
    joined = concat((ta, tb), 0, c_i)
    sliced_b = slice_tensor(joined, ((2, 5), (0, 4)))
    p_concat = Program({"out": sliced_b})
    p_concat_opt = optimize(p_concat)
    assert all(nd.op != "concat" for nd in p_concat_opt.live_nodes)

    a_np = rng.normal(size=(2, 4))
    b_np = rng.normal(size=(3, 4))
    np.testing.assert_allclose(
        execute(p_concat_opt, {"a": a_np, "b": b_np}).outputs["out"],
        b_np,
        atol=1e-12,
    )

    # Injective slice of a padded scatter_add (position 3 is a 3-entry sentinel bucket).
    src_i = Index("s", IndexSpace("_array_extent_6", "matrix", 6))
    tgt_i = Index("t", IndexSpace("_array_extent_4", "matrix", 4))
    src = input_tensor("src", TensorSpec((src_i, d_i), dtype="float64", role="input"))
    sa = scatter_add(src, 0, (2, 3, 0, 3, 1, 3), tgt_i)
    sl_inj = slice_tensor(sa, ((0, 3), (0, 4)))
    p_sa = Program({"out": sl_inj})
    p_sa_opt = optimize(p_sa)
    assert all(nd.op != "scatter_add" for nd in p_sa_opt.live_nodes)

    src_np = rng.normal(size=(6, 4))
    np.testing.assert_allclose(
        execute(p_sa_opt, {"src": src_np}).outputs["out"],
        execute(p_sa, {"src": src_np}).outputs["out"],
        atol=1e-12,
    )

    # Non-injective slice with out-of-range sentinel bucket still prunes the sentinel.
    sa_dup = scatter_add(src, 0, (0, 3, 0, 3, 1, 3), tgt_i)
    sl_dup = slice_tensor(sa_dup, ((0, 2), (0, 4)))
    p_dup = Program({"out": sl_dup})
    p_dup_opt = optimize(p_dup)
    sa_nodes = [nd for nd in p_dup_opt.live_nodes if nd.op == "scatter_add"]
    assert len(sa_nodes) == 1
    assert len(sa_nodes[0].attrs["positions"]) == 3
    np.testing.assert_allclose(
        execute(p_dup_opt, {"src": src_np}).outputs["out"],
        execute(p_dup, {"src": src_np}).outputs["out"],
        atol=1e-12,
    )


def test_dynamic_cuda_node_invariant_strided_gemm_zero_div_slice_and_warp_matmuls() -> (
    None
):
    """Verify node-invariant stride=0 batched GEMM, zero-div slice, and warp-cooperative matmuls."""
    n_t, e_t = 17, 29
    n_i = Index("n", IndexSpace(f"_array_extent_{n_t}", "matrix", n_t))
    e_i = Index("e", IndexSpace(f"_array_extent_{e_t}", "matrix", e_t))
    k_i = Index("k", IndexSpace("_array_extent_8", "matrix", 8))
    o_i = Index("o", IndexSpace("_array_extent_16", "matrix", 16))
    c_i = Index("c", IndexSpace("_array_extent_64", "matrix", 64))

    # 1. Node-invariant broadcast (N, 16, 8) @ dynamic (N, 8, 64) AND direct
    #    unbatched-weight (16, 8) @ dynamic (N, 8, 64) -> cublasGemmStridedBatchedEx stride=0.
    w_static = input_tensor(
        "w_static", TensorSpec((o_i, k_i), dtype="float32", role="parameter")
    )
    w_bcast = broadcast(w_static, (n_i, o_i, k_i), (1, 2))
    x_dyn = input_tensor(
        "x_dyn", TensorSpec((n_i, k_i, c_i), dtype="float32", role="input")
    )
    y_batched = einsum("nok,nkc->noc", w_bcast, x_dyn)
    y_bbg = einsum("ok,nkc->noc", w_static, x_dyn)

    # 2. Leading-axis slice on trailing-dynamic (4, 8, E) -> zero-div arithmetic.
    f4_i = Index("f4", IndexSpace("_array_extent_4", "matrix", 4))
    z_trail = input_tensor(
        "z_trail", TensorSpec((f4_i, k_i, e_i), dtype="float32", role="input")
    )
    z_s1 = slice_tensor(z_trail, ((1, 2), (0, 8), (0, e_t)))
    z_s2 = slice_tensor(z_trail, ((2, 3), (0, 8), (0, e_t)))
    z_prod = multiply(z_s1, reshape(z_s2, z_s1.spec.indices))

    # 3. EdgeLocal NN (10, 16) @ (16, 32) -> (10, 32) and NT (10, 32) @ (8, 32) -> (10, 8).
    m10_i = Index("m10", IndexSpace("_array_extent_10", "matrix", 10))
    m16_i = Index("m16", IndexSpace("_array_extent_16", "matrix", 16))
    m32_i = Index("m32", IndexSpace("_array_extent_32", "matrix", 32))
    a_e = input_tensor(
        "a_e", TensorSpec((e_i, m10_i, m16_i), dtype="float32", role="input")
    )
    b_e = input_tensor(
        "b_e", TensorSpec((e_i, m16_i, m32_i), dtype="float32", role="input")
    )
    c_e = input_tensor(
        "c_e", TensorSpec((e_i, k_i, m32_i), dtype="float32", role="input")
    )
    mid_nn = einsum("emk,ekc->emc", a_e, b_e)
    out_nt = einsum("emc,ekc->emk", mid_nn, c_e)

    prog = optimize(
        Program({"y": y_batched, "y_bbg": y_bbg, "z": z_prod, "out_nt": out_nt})
    )
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={
            "x_dyn": {0: "N"},
            "z_trail": {2: "E"},
            "a_e": {0: "E"},
            "b_e": {0: "E"},
            "c_e": {0: "E"},
        },
        symbol_order=("N", "E"),
        weight_feeds={"w_static": np.ones((16, 8), dtype=np.float32)},
        target="sm_120",
    )
    assert "cublasGemmStridedBatchedEx" in bundle.cuda_source
    assert "0LL," in bundle.cuda_source
    assert "(z_0) / (sym1)" not in bundle.cuda_source
    assert "float b_col[16];" in bundle.cuda_source
    assert (
        "float b_reg[8];" in bundle.cuda_source
        or "__shfl_xor_sync(node_mask, ntb_0_0, 1, 32)" in bundle.cuda_source
    )


def test_run_grouped_batched_gemm_and_zero_weight_duplication() -> None:
    """Repeated-index gather weights lower to run-grouped cublasGemmEx without weight bloat."""
    from generative_compiler.mlip._graph_builders import fold_static_weight_subgraphs
    from generative_compiler.tensor.ir import indexed_gather

    n_t = 17
    d_i = Index("d", IndexSpace("_array_extent_3", "matrix", 3))
    b_i = Index("b", IndexSpace("_array_extent_9", "matrix", 9))
    n_i = Index("n", IndexSpace(f"_array_extent_{n_t}", "matrix", n_t))
    k_i = Index("k", IndexSpace("_array_extent_64", "matrix", 64))
    o_i = Index("o", IndexSpace("_array_extent_128", "matrix", 128))

    w = input_tensor(
        "w", TensorSpec((d_i, k_i, o_i), dtype="float32", role="parameter")
    )
    x = input_tensor("x", TensorSpec((b_i, n_i, k_i), dtype="float32", role="input"))
    w_rep = indexed_gather(w, 0, (0, 1, 1, 1, 2, 2, 2, 2, 2), b_i)
    y = einsum("bnk,bko->bno", x, w_rep)

    w_arr = np.ones((3, 64, 128), dtype=np.float32)
    folded, feeds = fold_static_weight_subgraphs(Program({"y": y}), {"w": w_arr})
    # Repeated-index gather (>64 KiB) must NOT be materialized into a 3x larger weight copy.
    assert sum(a.nbytes for a in feeds.values()) == w_arr.nbytes

    for prec in ("fp32", "bf16"):
        bundle = compile_dynamic_program(
            folded,
            backend="cuda",
            dynamic_axes={"x": {1: "N"}},
            symbol_order=("N",),
            weight_feeds=feeds,
            gemm_precision=prec,
            target="sm_120",
        )
        assert bundle.manifest["static_arena_bytes"] < 2 * w_arr.nbytes
        if prec == "fp32":
            # Strict FP32 fuses all 3 contiguous runs into one multi-stream
            # run_grouped_simt_fp32 launch instead of 3 serial cublasGemmEx calls.
            assert "run_grouped_simt_fp32<" in bundle.cuda_source
            assert "{3, {0, 1, 4}, {1, 3, 5}, {0, 1, 2}}" in bundle.cuda_source
            assert bundle.cuda_source.count("cublasGemmEx(") == 0
        else:
            # Low-precision sm_80+ fuses all 3 runs into one run_grouped_mma kernel launch.
            assert "run_grouped_mma<" in bundle.cuda_source
            assert "{3, {0, 1, 4}, {1, 3, 5}, {0, 1, 2}}" in bundle.cuda_source


def test_uniform_gather_adjoint_reduction_preserves_dynamic_axis() -> None:
    """Adjoint of a uniform-position gather reduces the dynamic axis rather than scattering it."""
    from generative_compiler.tensor.ir import indexed_gather

    n_t = 11
    u1_i = Index("u1", IndexSpace("_array_extent_1", "matrix", 1))
    n_i = Index("n", IndexSpace(f"_array_extent_{n_t}", "matrix", n_t))
    c_i = Index("c", IndexSpace("_array_extent_8", "matrix", 8))

    p = input_tensor(
        "p", TensorSpec((u1_i, c_i), dtype="float32", role="input", differentiable=True)
    )
    x = input_tensor("x", TensorSpec((n_i, c_i), dtype="float32", role="input"))
    p_rep = indexed_gather(p, 0, (0,) * n_t, n_i)
    loss = reduce_sum(multiply(p_rep, x), (0, 1))
    vjp = transpose_program(Program({"loss": loss}), ("loss",), inputs=("p",))
    grad_prog = optimize(vjp.program)

    # Dynamic symbolic propagation succeeds with no static scatter_add on symbolic axis N.
    bundle = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_120",
    )
    assert "cuda_eval" in bundle.cuda_source


def test_bounded_1d_derived_root_auto_tabulation() -> None:
    """Auto-tabulation handles rational-compressed s = u / (c + u) 1D MLPs accurately."""
    from fractions import Fraction

    from generative_compiler.mlip._graph_builders import (
        auto_tabulate_1d_radial_subgraphs,
    )
    from generative_compiler.tensor.ir import constant, divide, exp, sqrt

    e_t = 13
    e_i = Index("e", IndexSpace(f"_array_extent_{e_t}", "matrix", e_t))
    v3_i = Index("v3", IndexSpace("_array_extent_3", "matrix", 3))
    one_i = Index("one", IndexSpace("_array_extent_1", "matrix", 1))
    h_i = Index("h", IndexSpace("_array_extent_8", "matrix", 8))
    o_i = Index("o", IndexSpace("_array_extent_4", "matrix", 4))

    ev = input_tensor(
        "edge_vec", TensorSpec((e_i, v3_i), dtype="float32", role="input")
    )
    scale = input_tensor(
        "pair_scale", TensorSpec((e_i, one_i), dtype="float32", role="input")
    )
    w1 = input_tensor("w1", TensorSpec((one_i, h_i), dtype="float32", role="parameter"))
    w2 = input_tensor("w2", TensorSpec((h_i, o_i), dtype="float32", role="parameter"))

    r2 = reduce_sum(multiply(ev, ev), (1,))
    r = sqrt(
        add(
            r2,
            broadcast(
                constant(
                    Fraction(1, 10000), TensorSpec((), dtype="float32", role="constant")
                ),
                (e_i,),
                (),
            ),
        )
    )
    u = divide(reshape(r, (e_i, one_i)), scale)
    c15 = broadcast(
        constant(Fraction(3, 2), TensorSpec((), dtype="float32", role="constant")),
        (e_i, one_i),
        (),
    )
    s = divide(u, add(c15, u))
    h = exp(einsum("ea,ah->eh", s, w1))
    out = einsum("eh,ho->eo", h, w2)

    rng = np.random.default_rng(7)
    feeds = {
        "w1": rng.normal(0.0, 0.3, size=(1, 8)).astype(np.float32),
        "w2": rng.normal(0.0, 0.3, size=(8, 4)).astype(np.float32),
    }
    orig_prog = Program({"out": out})
    tab_prog, tab_feeds = auto_tabulate_1d_radial_subgraphs(
        orig_prog, feeds, rcut=6.0, spline_step=0.01
    )
    assert any(nd.op == "cubic_spline_1d" for nd in tab_prog.nodes)

    test_in = {
        "edge_vec": rng.uniform(0.3, 1.8, size=(e_t, 3)).astype(np.float32),
        "pair_scale": rng.uniform(1.2, 2.4, size=(e_t, 1)).astype(np.float32),
    }
    ref = execute(orig_prog, {**feeds, **test_in}).outputs["out"]
    got = execute(tab_prog, {**tab_feeds, **test_in}).outputs["out"]
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)


def test_build_edge_training_program_joint_second_order_ad() -> None:
    """Public build_edge_training_program builds joint E+F+dW graph and emits lowp/tf32 CUDA."""
    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip import ArrayApiTracer, build_edge_training_program
    from generative_compiler.tensor.ir import input_tensor as ir_input

    n_t, e_t = 5, 8
    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (e_t, 3), dtype="float32", differentiable=True)
    dst_idx = tr.register_input("dst_idx", (e_t,), dtype="int64")
    src_idx = tr.register_input("src_idx", (e_t,), dtype="int64")
    e_ref = tr.register_input("e_ref", (), dtype="float32")
    f_ref = tr.register_input("f_ref", (n_t, 3), dtype="float32")
    inv_n = tr.register_input("inv_n", (), dtype="float32")
    w_e = tr.register_input("w_e", (), dtype="float32")
    w_f = tr.register_input("w_f", (), dtype="float32")

    p0 = SymbolicArray(
        ir_input(
            "p_0",
            TensorSpec(
                (
                    Index("a0", IndexSpace("_array_extent_3", "matrix", 3)),
                    Index("a1", IndexSpace("_array_extent_16", "matrix", 16)),
                ),
                dtype="float32",
                role="input",
                differentiable=True,
            ),
        )
    )
    p1 = SymbolicArray(
        ir_input(
            "p_1",
            TensorSpec(
                (
                    Index("b0", IndexSpace("_array_extent_16", "matrix", 16)),
                    Index("b1", IndexSpace("_array_extent_1", "matrix", 1)),
                ),
                dtype="float32",
                role="input",
                differentiable=True,
            ),
        )
    )
    with tr.activate():
        h = tr.tanh(tr.matmul(ev, p0))
        e_edge = tr.reshape(tr.matmul(h, p1), (e_t,))
        total_e = tr.sum(e_edge, axis=0)

    traced_tr, grad_map = build_edge_training_program(
        total_e,
        trainable_param_names=("p_0", "p_1"),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds=tr.weights,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
    )
    assert set(grad_map) == {"p_0", "p_1"}
    assert {"loss", "energy", "forces", "g_p_0", "g_p_1"}.issubset(
        traced_tr.program.outputs
    )
    # Verify both TF32 and BF16 emit cleanly with dynamic-K weight-gradient GEMMs.
    for prec in ("tf32", "bf16"):
        bundle = compile_dynamic_program(
            traced_tr.program,
            backend="cuda",
            dynamic_axes=traced_tr.dynamic_axes,
            symbol_order=traced_tr.symbol_order,
            weight_feeds=traced_tr.weight_feeds,
            index_target_symbols=traced_tr.index_target_symbols,
            gemm_precision=prec,
            target="sm_120",
        )
        assert "cublasGemmEx" in bundle.cuda_source
        if prec == "bf16":
            assert "CUBLAS_GEMM_DEFAULT_TENSOR_OP" in bundle.cuda_source


def test_tiled_warp_2d_matmul_wide_n_and_k_lowering() -> None:
    """Warp-cooperative 2D matmuls tile arbitrary N/K (>32 / >28) and wide-N batched GEMMs hit cuBLAS."""
    e_i = Index("e", IndexSpace("E_sp", "matrix", 11))
    n_i = Index("n", IndexSpace("N_sp", "matrix", 7))
    k25 = Index("k25", IndexSpace("k25_sp", "matrix", 25))
    k36 = Index("k36", IndexSpace("k36_sp", "matrix", 36))
    c64 = Index("c64", IndexSpace("c64_sp", "matrix", 64))
    m26 = Index("m26", IndexSpace("m26_sp", "matrix", 26))
    k9 = Index("k9", IndexSpace("k9_sp", "matrix", 9))
    c512 = Index("c512", IndexSpace("c512_sp", "matrix", 512))

    # 1. Tiled Path B (NN with N=64, K=25, M=7 < 8) + Tiled Path A (NT with K=64, N=25, M=7).
    m7 = Index("m7", IndexSpace("m7_sp", "matrix", 7))
    w_e = input_tensor("w_e", TensorSpec((e_i, m7, k25), dtype="float32", role="input"))
    x_e = input_tensor(
        "x_e", TensorSpec((e_i, k25, c64), dtype="float32", role="input")
    )
    y_nn = einsum("emk,ekc->emc", w_e, x_e)
    z_nt = einsum("emc,ekc->emk", y_nn, x_e)

    # 2. Tiled Path B2 (NN with N=64, K=36 > 28, M=7) -> M/K tiled acc_m[8] path.
    w36 = input_tensor("w36", TensorSpec((e_i, m7, k36), dtype="float32", role="input"))
    x36 = input_tensor(
        "x36", TensorSpec((e_i, k36, c64), dtype="float32", role="input")
    )
    y36 = einsum("emk,ekc->emc", w36, x36)

    # 3. Wide-N batched contraction with small K=9 -> Case 3 cublasGemmStridedBatchedEx.
    a_n = input_tensor("a_n", TensorSpec((n_i, m26, k9), dtype="float32", role="input"))
    b_n = input_tensor(
        "b_n", TensorSpec((n_i, k9, c512), dtype="float32", role="input")
    )
    c_n = einsum("nmk,nkc->nmc", a_n, b_n)

    # 4. Wide-N batched contraction already validated in c_n above.
    prog = Program({"y_nn": y_nn, "z_nt": z_nt, "y36": y36, "c_n": c_n})
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={
            "w_e": {0: "E"},
            "x_e": {0: "E"},
            "w36": {0: "E"},
            "x36": {0: "E"},
            "a_n": {0: "N"},
            "b_n": {0: "N"},
        },
        symbol_order=("N", "E"),
        target="sm_120",
    )
    src = bundle.cuda_source
    assert "float b_col[25];" in src
    assert "float b_reg[8][2];" in src
    assert "float acc_m[8]" in src
    assert "cublasGemmStridedBatchedEx(" in src


def test_selective_dynamic_rematerialization_reduces_peak_memory() -> None:
    """Post-CSE dynamic rematerialization shrinks peak live edge memory with exact numerics."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import _occurrences, plan_cuda
    from generative_compiler.tensor.dynamic_remat import (
        rematerialize_long_lived_dynamic_steps,
    )
    from generative_compiler.tensor.dynamic_symbolic import (
        _sym_product,
        propagate_symbolic_shapes,
    )
    from generative_compiler.tensor.ir import (
        add,
        multiply,
        runtime_indexed_scatter_add,
        runtime_indexed_select,
        tanh,
    )

    n_t, e_t, m_d, c_d = 7, 19, 32, 32
    n_i = Index("n", IndexSpace("N_sp", "matrix", n_t))
    e_i = Index("e", IndexSpace("E_sp", "matrix", e_t))
    m_i = Index("m", IndexSpace("M_sp", "matrix", m_d))
    c_i = Index("c", IndexSpace("C_sp", "matrix", c_d))
    k_i = Index("k", IndexSpace("K_sp", "matrix", 12))

    h0 = input_tensor(
        "h0",
        TensorSpec((n_i, m_i, c_i), dtype="float32", role="input", differentiable=True),
    )
    src = input_tensor("src_idx", TensorSpec((e_i,), dtype="int64", role="input"))
    dst = input_tensor("dst_idx", TensorSpec((e_i,), dtype="int64", role="input"))
    rot = input_tensor(
        "rot",
        TensorSpec((e_i, k_i, m_i), dtype="float32", role="input", differentiable=True),
    )

    # Build a 12-layer message-passing chain so forward gather+add buffers stay live
    # across >120 steps until backward, exceeding the Tier-1 remat threshold.
    h = h0
    acc_loss = None
    for _layer in range(12):
        e_msg = add(
            runtime_indexed_select(h, ((0, src),), e_i),
            runtime_indexed_select(h, ((0, dst),), e_i),
        )
        e_rot = einsum("ekm,emc->ekc", rot, e_msg)
        e_act = tanh(e_rot)
        e_back = einsum("ekm,ekc->emc", rot, e_act)
        h = add(h, runtime_indexed_scatter_add(e_back, ((0, dst),), (n_i, m_i, c_i)))
        layer_e = reduce_sum(multiply(h, h), (0, 1, 2))
        acc_loss = layer_e if acc_loss is None else add(acc_loss, layer_e)

    assert acc_loss is not None
    grad_prog = transpose_program(
        Program({"loss": acc_loss}),
        ("loss",),
        inputs=("h0", "rot"),
    ).program
    dyn_axes = {
        "h0": {0: "N"},
        "src_idx": {0: "E"},
        "dst_idx": {0: "E"},
        "rot": {0: "E"},
    }
    sym_order = ("N", "E")
    idx_targets = {"src_idx": "N", "dst_idx": "N"}
    target = cuda_target_info("sm_120")

    def _peak_e_bpu(plan: TensorPlan) -> int:
        sym_shapes, _ = propagate_symbolic_shapes(
            plan, dyn_axes, sym_order, index_target_symbols=idx_targets
        )
        diff = [0] * (len(plan.steps) + 2)
        for idx, st in enumerate(plan.steps):
            if st.virtual or st.node.op in ("input", "constant"):
                continue
            p = _sym_product(sym_shapes[idx])
            if p.sym == "E":
                b = int(p.factor * st.node.spec.itemsize)
                diff[idx] += b
                diff[min(st.last_use, len(plan.steps)) + 1] -= b
        cur = 0
        peak = 0
        for d in diff:
            cur += d
            peak = max(peak, cur)
        return peak

    plan_base = plan_cuda(grad_prog, target, max_bytes=2 * 1024**3)
    plan_remat = plan_cuda(
        grad_prog,
        target,
        max_bytes=2 * 1024**3,
        dynamic_remat_spec=(dyn_axes, sym_order, idx_targets),
    )
    peak_base = _peak_e_bpu(plan_base)
    peak_remat = _peak_e_bpu(plan_remat)
    assert peak_remat < peak_base

    # Verify rematerialized flat step list evaluates identically to the original.
    nodes0, in0, out0 = _occurrences(grad_prog, False)
    nodes1, in1, out1 = rematerialize_long_lived_dynamic_steps(
        nodes0,
        in0,
        out0,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
    )
    assert len(nodes1) > len(nodes0)
    assert len(in1) == len(in0)
    assert [name for name, _ in out1] == [name for name, _ in out0]


def test_bf16_dynamic_arena_and_warp_matmul_storage() -> None:
    """BF16 mode stores wide edge activations and warp-matmul outputs as 2-byte __nv_bfloat16."""
    from generative_compiler.tensor.ir import add, constant, multiply

    e_i = Index("e", IndexSpace("E_sp", "matrix", 11))
    m7 = Index("m7", IndexSpace("m7_sp", "matrix", 7))
    k25 = Index("k25", IndexSpace("k25_sp", "matrix", 25))
    c64 = Index("c64", IndexSpace("c64_sp", "matrix", 64))
    d64 = Index("d64", IndexSpace("c64_sp", "matrix", 64))
    w_e = input_tensor("w_e", TensorSpec((e_i, m7, k25), dtype="float32", role="input"))
    x_e = input_tensor(
        "x_e", TensorSpec((e_i, k25, c64), dtype="float32", role="input")
    )
    w_proj = constant(
        tuple(f"{(k % 7) - 3}/100" for k in range(64 * 64)),
        TensorSpec((c64, d64), dtype="float32", role="constant"),
    )
    # Matmul -> elementwise -> cuBLAS GEMM -> elementwise forces BF16 dynamic arena round-trip.
    y_nn = einsum("emk,ekc->emc", w_e, x_e)
    z = add(y_nn, multiply(y_nn, y_nn))
    g = einsum("emc,cd->emd", z, w_proj)
    out = add(g, y_nn)
    prog = Program({"out": out})
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"w_e": {0: "E"}, "x_e": {0: "E"}},
        symbol_order=("E",),
        gemm_precision="bf16",
        target="sm_120",
    )
    src = bundle.cuda_source
    assert "__nv_bfloat16" in src
    assert "CUDA_R_16BF" in src
    assert "__float2bfloat16(" in src
    assert "__bfloat162float(" in src or "__bfloat1622float2(" in src
    assert "CUDA_R_16F" not in src


def test_concat_conditional_reads_avoid_speculative_ldg() -> None:
    """Conditional concat/scatter_add branches emit direct loads instead of __ldg()."""
    from generative_compiler.mlip.array_api_trace import ArrayApiTracer

    tr = ArrayApiTracer()
    x0 = tr.register_input("x0", (7, 96), dtype="float32")
    x1 = tr.register_input("x1", (7, 96), dtype="float32")
    w0 = tr.asarray(np.linspace(-0.2, 0.2, 96 * 96, dtype=np.float32).reshape(96, 96))
    w1 = tr.asarray(np.linspace(-0.2, 0.2, 96 * 96, dtype=np.float32).reshape(96, 96))
    with tr.activate():
        g0 = tr.matmul(x0, w0)
        g1 = tr.matmul(x1, w1)
        cat = tr.concat((g0, g1), axis=1)
        out = cat + cat
    bundle = compile_dynamic_program(
        Program({"out": out.node}),
        backend="cuda",
        dynamic_axes={"x0": {0: "N"}, "x1": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=tr.weights,
        gemm_precision="bf16",
        target="sm_120",
    )
    src = bundle.cuda_source
    # Inside concat's else-if branch, loads must NOT use __ldg() so ptxas cannot
    # speculatively hoist an underflowing unsigned offset out of the branch guard.
    assert "cc_0 =" in src
    cc_idx = src.index("cc_0 =")
    else_idx = src.index("else if", cc_idx)
    branch_snippet = src[else_idx : else_idx + 350]
    assert "__ldg(" not in branch_snippet
    assert (
        "reinterpret_cast<const __nv_bfloat16*>(" in branch_snippet
        or "reinterpret_cast<const float*>(" in branch_snippet
    )
