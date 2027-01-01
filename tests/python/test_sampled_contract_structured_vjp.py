"""Tests for first-class ``sampled_contract`` primitive and structured sparse VJP."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    indexed_gather,
    input_tensor,
    linearize,
    reduce_sum,
    reshape,
    sampled_contract,
    scatter_add,
    transpose_program,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.interpreter import execute
from generative_compiler.tensor.static_support import compact_static_linear_chains


def test_sampled_contract_forward_jvp_and_higher_order_vjp() -> None:
    """Verify forward, JVP, 1st-order VJP, and 2nd-order VJP against dense einsum."""
    rng = np.random.default_rng(17)
    b_ext, m_ext, n_ext, k_ext = 4, 7, 9, 16
    b_i = Index("b", IndexSpace("B", "batch", b_ext))
    m_i = Index("m", IndexSpace("M", "auxiliary", m_ext))
    n_i = Index("n", IndexSpace("N", "auxiliary", n_ext))
    k_i = Index("k", IndexSpace("K", "auxiliary", k_ext))

    lhs = input_tensor(
        "lhs",
        TensorSpec((b_i, m_i, k_i), dtype="float64", role="input", differentiable=True),
    )
    rhs = input_tensor(
        "rhs",
        TensorSpec((b_i, n_i, k_i), dtype="float64", role="input", differentiable=True),
    )
    # Include repeated rows, repeated cols, and a duplicate (row, col) pair.
    rows = (0, 1, 1, 2, 4, 6, 3, 5, 1)
    cols = (0, 2, 5, 3, 8, 1, 4, 7, 2)
    q_i = Index("q", IndexSpace("Q", "auxiliary", len(rows)))

    sc = sampled_contract(lhs, rhs, rows, cols, q_i, coefficient=Fraction(3, 2))
    dense = einsum("bmk,bnk->bmn", lhs, rhs, coefficient=Fraction(3, 2))
    prog_sc = Program({"out": sc})
    prog_dn = Program({"out": dense})

    feeds = {
        "lhs": rng.standard_normal((b_ext, m_ext, k_ext)),
        "rhs": rng.standard_normal((b_ext, n_ext, k_ext)),
    }
    o_sc = execute(prog_sc, feeds).outputs["out"]
    o_dn = execute(prog_dn, feeds).outputs["out"]
    o_ref = np.stack([o_dn[:, r, c] for r, c in zip(rows, cols, strict=True)], axis=-1)
    np.testing.assert_allclose(o_sc, o_ref, atol=1e-12, rtol=1e-12)

    # JVP parity
    dlhs = rng.standard_normal((b_ext, m_ext, k_ext))
    drhs = rng.standard_normal((b_ext, n_ext, k_ext))
    jvp_sc = linearize(prog_sc, ("lhs", "rhs"))
    jvp_dn = linearize(prog_dn, ("lhs", "rhs"))
    j_sc = execute(jvp_sc.program, {**feeds, "d_lhs": dlhs, "d_rhs": drhs}).outputs[
        "d_out"
    ]
    j_dn = execute(jvp_dn.program, {**feeds, "d_lhs": dlhs, "d_rhs": drhs}).outputs[
        "d_out"
    ]
    j_ref = np.stack([j_dn[:, r, c] for r, c in zip(rows, cols, strict=True)], axis=-1)
    np.testing.assert_allclose(j_sc, j_ref, atol=1e-12, rtol=1e-12)

    # 1st-order VJP parity
    bar_out = rng.standard_normal((b_ext, len(rows)))
    bar_dn = np.zeros((b_ext, m_ext, n_ext), dtype=np.float64)
    for q_idx, (r, c) in enumerate(zip(rows, cols, strict=True)):
        bar_dn[:, r, c] += bar_out[:, q_idx]
    vjp_sc = transpose_program(prog_sc, ("out",), inputs=("lhs", "rhs"))
    vjp_dn = transpose_program(prog_dn, ("out",), inputs=("lhs", "rhs"))
    v_sc = execute(vjp_sc.program, {**feeds, "bar_out": bar_out}).outputs
    v_dn = execute(vjp_dn.program, {**feeds, "bar_out": bar_dn}).outputs
    np.testing.assert_allclose(v_sc["bar_lhs"], v_dn["bar_lhs"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(v_sc["bar_rhs"], v_dn["bar_rhs"], atol=1e-12, rtol=1e-12)

    # 2nd-order VJP parity
    vjp2_sc = transpose_program(vjp_sc.program, ("bar_lhs",), inputs=("lhs", "rhs"))
    vjp2_dn = transpose_program(vjp_dn.program, ("bar_lhs",), inputs=("lhs", "rhs"))
    bar_bl = rng.standard_normal((b_ext, m_ext, k_ext))
    v2_sc = execute(
        vjp2_sc.program, {**feeds, "bar_out": bar_out, "bar_bar_lhs": bar_bl}
    ).outputs
    v2_dn = execute(
        vjp2_dn.program, {**feeds, "bar_out": bar_dn, "bar_bar_lhs": bar_bl}
    ).outputs
    np.testing.assert_allclose(
        v2_sc["bar_lhs"], v2_dn["bar_lhs"], atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        v2_sc["bar_rhs"], v2_dn["bar_rhs"], atol=1e-12, rtol=1e-12
    )


def test_ad_structured_sparse_vjp_emits_sampled_contract() -> None:
    """Verify transpose_program emits sampled_contract for sparse A(v) @ X without dense cotangent."""
    rng = np.random.default_rng(23)
    b_ext, m_ext, n_ext, k_ext = 5, 7, 9, 12
    rows = (0, 1, 1, 2, 4, 6, 3, 5, 2, 5)
    cols = (0, 2, 5, 3, 8, 1, 4, 7, 6, 0)
    q_len = len(rows)

    b_i = Index("b", IndexSpace("B", "batch", b_ext))
    v_i = Index("v", IndexSpace("V", "auxiliary", q_len))
    m_i = Index("m", IndexSpace("M", "auxiliary", m_ext))
    n_i = Index("n", IndexSpace("N", "auxiliary", n_ext))
    k_i = Index("k", IndexSpace("K", "auxiliary", k_ext))
    fl_i = Index("fl", IndexSpace("FL", "auxiliary", m_ext * n_ext))

    v_in = input_tensor(
        "v", TensorSpec((b_i, v_i), dtype="float64", role="input", differentiable=True)
    )
    x_in = input_tensor(
        "x",
        TensorSpec((b_i, n_i, k_i), dtype="float64", role="input", differentiable=True),
    )
    flat_pos = tuple(r * n_ext + c for r, c in zip(rows, cols, strict=True))
    a_mat = reshape(scatter_add(v_in, 1, flat_pos, fl_i), (b_i, m_i, n_i))
    y_out = einsum("bmn,bnk->bmk", a_mat, x_in)
    loss = reduce_sum(y_out, (0, 1, 2))
    prog = Program({"loss": loss})

    vjp = transpose_program(prog, ("loss",), inputs=("v", "x"))
    sc_nodes = [nd for nd in vjp.program.nodes if nd.op == "sampled_contract"]
    assert len(sc_nodes) == 1
    assert sc_nodes[0].spec.shape == (b_ext, q_len)

    feeds = {
        "v": rng.standard_normal((b_ext, q_len)),
        "x": rng.standard_normal((b_ext, n_ext, k_ext)),
        "bar_loss": np.array(1.0),
    }
    grads = execute(vjp.program, feeds).outputs
    eps = 1e-6
    gv_fd = np.zeros_like(feeds["v"])
    for bi in range(b_ext):
        for qi in range(q_len):
            fp = dict(feeds)
            fp["v"] = feeds["v"].copy()
            fp["v"][bi, qi] += eps
            fm = dict(feeds)
            fm["v"] = feeds["v"].copy()
            fm["v"][bi, qi] -= eps
            gv_fd[bi, qi] = (
                execute(prog, fp).outputs["loss"] - execute(prog, fm).outputs["loss"]
            ) / (2 * eps)
    np.testing.assert_allclose(grads["bar_v"], gv_fd, atol=1e-7, rtol=1e-6)


def test_demand_driven_compaction_and_cuda_cpu_emission() -> None:
    """Verify compact_static_linear_chains rewrites dense NT + gather to sampled_contract and emits CUDA/CPU."""
    b_ext, m_ext, n_ext, k_ext = 6, 9, 7, 32
    rows = (0, 1, 2, 2, 4, 5, 7, 8, 3, 6)
    cols = (0, 1, 2, 4, 3, 5, 6, 1, 2, 4)
    flat_pos = tuple(r * n_ext + c for r, c in zip(rows, cols, strict=True))

    b_i = Index("b", IndexSpace("B", "batch", b_ext))
    m_i = Index("m", IndexSpace("M", "auxiliary", m_ext))
    n_i = Index("n", IndexSpace("N", "auxiliary", n_ext))
    k_i = Index("k", IndexSpace("K", "auxiliary", k_ext))
    fl_i = Index("fl", IndexSpace("FL", "auxiliary", m_ext * n_ext))
    q_i = Index("q", IndexSpace("Q", "auxiliary", len(flat_pos)))

    a_in = input_tensor("a", TensorSpec((b_i, m_i, k_i), dtype="float32", role="input"))
    b_in = input_tensor("b", TensorSpec((b_i, n_i, k_i), dtype="float32", role="input"))
    c_in = input_tensor("c", TensorSpec((b_i, m_i, k_i), dtype="float32", role="input"))
    # Sum of two dense NT contractions whose only consumer gathers 10 / 63 entries.
    e1 = einsum("bmk,bnk->bmn", a_in, b_in)
    e2 = einsum("bmk,bnk->bmn", c_in, b_in)
    summed = add(e1, e2)
    flat = reshape(summed, (b_i, fl_i))
    out = indexed_gather(flat, 1, flat_pos, q_i)
    prog = Program({"out": out})

    dyn_axes = {"a": {0: "E"}, "b": {0: "E"}, "c": {0: "E"}}
    compacted = compact_static_linear_chains(prog, dynamic_axes=dyn_axes)
    sc_nodes = [nd for nd in compacted.nodes if nd.op == "sampled_contract"]
    ein_nodes = [nd for nd in compacted.nodes if nd.op == "einsum"]
    assert len(sc_nodes) == 2
    assert len(ein_nodes) == 0

    # Verify numerical equivalence after compaction
    rng = np.random.default_rng(99)
    feeds = {
        "a": rng.standard_normal((b_ext, m_ext, k_ext)).astype(np.float32),
        "b": rng.standard_normal((b_ext, n_ext, k_ext)).astype(np.float32),
        "c": rng.standard_normal((b_ext, m_ext, k_ext)).astype(np.float32),
    }
    np.testing.assert_allclose(
        execute(compacted, feeds).outputs["out"],
        execute(prog, feeds).outputs["out"],
        atol=1e-5,
        rtol=1e-5,
    )

    # Verify both CUDA (warp-cooperative butterfly) and CPU C++17 bundles emit cleanly.
    cuda_bundle = compile_dynamic_program(
        compacted,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="fp32",
    )
    assert "scb_0_0" in cuda_bundle.cuda_source or "sc_out_0" in cuda_bundle.cuda_source
    cpu_bundle = compile_dynamic_program(
        compacted,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
    )
    assert "sc_acc" in cpu_bundle.cpp_source


def test_sampled_contract_validation_errors() -> None:
    """Reject out-of-range row/col indices or mismatched contraction dims."""
    b_i = Index("b", IndexSpace("B", "batch", 2))
    m_i = Index("m", IndexSpace("M", "auxiliary", 3))
    n_i = Index("n", IndexSpace("N", "auxiliary", 4))
    k_i = Index("k", IndexSpace("K", "auxiliary", 8))
    q_i = Index("q", IndexSpace("Q", "auxiliary", 2))
    lhs = input_tensor(
        "lhs", TensorSpec((b_i, m_i, k_i), dtype="float32", role="input")
    )
    rhs = input_tensor(
        "rhs", TensorSpec((b_i, n_i, k_i), dtype="float32", role="input")
    )
    with pytest.raises(ValueError, match="row index"):
        sampled_contract(lhs, rhs, (0, 3), (0, 1), q_i)
    with pytest.raises(ValueError, match="col index"):
        sampled_contract(lhs, rhs, (0, 1), (0, 4), q_i)
