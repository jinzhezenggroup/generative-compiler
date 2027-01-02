"""Unit tests for pre-AD TensorIR linear-map pushing and algebraic contraction rewrites."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    einsum,
    execute,
    gather,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    slice_tensor,
    transpose,
    transpose_program,
)
from generative_compiler.tensor.ir import Node, concat
from generative_compiler.tensor.linear_map_push import (
    LinearMapPushStats,
    push_linear_maps,
)


def _idx(name: str, extent: int, space_name: str | None = None) -> Index:
    sname = space_name or f"_array_extent_{extent}"
    return Index(name, IndexSpace(sname, "matrix", extent))


def _inp(
    name: str,
    indices: tuple[Index, ...],
    *,
    dtype: str = "float64",
    differentiable: bool = False,
) -> Node:
    role = "parameter" if differentiable else "input"
    return input_tensor(
        name,
        TensorSpec(indices, dtype=dtype, role=role, differentiable=differentiable),
    )


def _vjp_grad(
    program: Program,
    output_name: str,
    input_name: str,
    feeds: dict[str, np.ndarray],
) -> np.ndarray:
    vjp = transpose_program(
        program,
        (output_name,),
        inputs=(input_name,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    seed_name = next(iter(vjp.input_map))
    grad_name = next(k for k, v in vjp.output_map.items() if v == input_name)
    out_dt = np.dtype(program.outputs[output_name].spec.dtype)
    full_feeds = {**feeds, seed_name: np.array(1.0, dtype=out_dt)}
    return np.asarray(execute(vjp.program, full_feeds).outputs[grad_name])


def test_scatter_linear_push_broadcast_scaled_forward_and_ad() -> None:
    """Push X @ W across broadcast * U -> reshape -> scatter_add with exact AD parity."""
    rng = np.random.default_rng(7)
    n_nodes, n_edges, k_dim, c_dim, m_dim = 5, 19, 64, 32, 4
    e_i = _idx("e", n_edges, "edges")
    n_i = _idx("n", n_nodes, "nodes")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)
    m_i = _idx("m", m_dim)
    mc_i = _idx("mc", m_dim * c_dim)

    x_in = _inp("x", (e_i, k_i), differentiable=True)
    u_in = _inp("u", (e_i, m_i), differentiable=True)
    w_in = _inp("w", (k_i, c_i), differentiable=True)
    dst_in = _inp("dst", (e_i,), dtype="int64")

    y = einsum("ek,kc->ec", x_in, w_in, coefficient=Fraction(3, 2))
    y_b = broadcast(y, (e_i, m_i, c_i), (0, 2))
    u_b = broadcast(u_in, (e_i, m_i, c_i), (0, 1))
    prod = multiply(u_b, y_b)
    flat = reshape(prod, (e_i, mc_i))
    sc = runtime_indexed_scatter_add(flat, ((0, dst_in),), (n_i, mc_i))
    loss = reduce_sum(multiply(sc, sc), (0, 1))

    prog = Program({"loss": loss})
    dyn = {"x": {0: "E"}, "u": {0: "E"}, "dst": {0: "E"}}
    idx_targets = {"dst": "N"}
    feeds = {
        "x": rng.normal(size=(n_edges, k_dim)),
        "u": rng.normal(size=(n_edges, m_dim)),
        "w": rng.normal(size=(k_dim, c_dim)),
        "dst": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
    }

    # w is excluded (trainable): scatter push must still fire without folding w!
    # The resulting (N, M, K) @ (K, C) also flattens into a canonical 2D GEMM.
    pushed, pushed_w, stats = push_linear_maps(
        prog,
        {},
        dynamic_axes=dyn,
        symbol_order=("E", "N"),
        index_target_symbols=idx_targets,
        exclude_names=("w",),
        allow_weight_folding=True,
    )
    assert stats == LinearMapPushStats(scatter_pushes=1, shared_weight_batch_flattens=1)
    assert pushed_w == {}

    # Confirm the remaining einsum runs on N*M (5*4=20), not E (19) with K=64 on E.
    einsums = [nd for nd in pushed.nodes if nd.op == "einsum"]
    assert len(einsums) == 1
    assert einsums[0].spec.shape == (n_nodes * m_dim, c_dim)

    ref_loss = float(execute(prog, feeds).outputs["loss"])
    new_loss = float(execute(pushed, feeds).outputs["loss"])
    np.testing.assert_allclose(new_loss, ref_loss, rtol=1e-12, atol=1e-12)

    # First-order AD w.r.t. x, u, and trainable w!
    for param in ("x", "u", "w"):
        g_ref = _vjp_grad(prog, "loss", param, feeds)
        g_new = _vjp_grad(pushed, "loss", param, feeds)
        np.testing.assert_allclose(g_new, g_ref, rtol=1e-11, atol=1e-11)

    # Second-order AD: d/dw of ||d(loss)/dx||^2 (mirrors force-loss training).
    def _second_order_w_grad(p: Program) -> np.ndarray:
        vjp1 = transpose_program(
            p, ("loss",), inputs=("x",), allow_external_mask_where=True
        )
        g_x_name = next(k for k, v in vjp1.output_map.items() if v == "x")
        seed1_name = next(iter(vjp1.input_map))
        gx = vjp1.program.outputs[g_x_name]
        meta_loss = reduce_sum(multiply(gx, gx), (0, 1))
        meta_prog = Program({"meta": meta_loss})
        return _vjp_grad(
            meta_prog,
            "meta",
            "w",
            {**feeds, seed1_name: np.array(1.0, dtype=np.float64)},
        )

    np.testing.assert_allclose(
        _second_order_w_grad(pushed),
        _second_order_w_grad(prog),
        rtol=1e-10,
        atol=1e-10,
    )


def test_scatter_linear_push_guards_multi_consumer_cardinality_and_cost() -> None:
    """Verify multi-consumer, same-symbol cardinality, and scatter-width cost guards."""
    n_nodes, n_edges = 5, 19
    e_i = _idx("e", n_edges, "edges")
    n_i = _idx("n", n_nodes, "nodes")
    k_i = _idx("k", 32)
    c_i = _idx("c", 32)

    # 1. Multi-consumer on Y = X @ W: must NOT push.
    x = _inp("x", (e_i, k_i), dtype="float32")
    w = _inp("w", (k_i, c_i), dtype="float32")
    dst = _inp("dst", (e_i,), dtype="int64")
    y = einsum("ek,kc->ec", x, w)
    sc = runtime_indexed_scatter_add(y, ((0, dst),), (n_i, c_i))
    out = add(reduce_sum(sc, (0, 1)), reduce_sum(y, (0, 1)))
    _, _, st_mc = push_linear_maps(
        Program({"o": out}),
        {"w": np.ones((32, 32), dtype=np.float32)},
        dynamic_axes={"x": {0: "E"}, "dst": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"dst": "N"},
    )
    assert st_mc.scatter_pushes == 0

    # 2. Same-symbol scatter (N -> N permutation): must NOT push.
    x_n = _inp("xn", (n_i, k_i), dtype="float32")
    perm = _inp("perm", (n_i,), dtype="int64")
    y_n = einsum("nk,kc->nc", x_n, w)
    sc_n = runtime_indexed_scatter_add(y_n, ((0, perm),), (n_i, c_i))
    _, _, st_same = push_linear_maps(
        Program({"o": sc_n}),
        {"w": np.ones((32, 32), dtype=np.float32)},
        dynamic_axes={"xn": {0: "N"}, "perm": {0: "N"}},
        symbol_order=("N",),
        index_target_symbols={"perm": "N"},
    )
    assert st_same.scatter_pushes == 0

    # 3. Cost-model rejection: wide K=128 -> C=32 (K > 2*C and M*K > 256).
    k_wide = _idx("kw", 128)
    m_i = _idx("m", 4)
    x_w = _inp("xw", (e_i, k_wide), dtype="float32")
    w_w = _inp("ww", (k_wide, c_i), dtype="float32")
    y_w = einsum("ek,kc->ec", x_w, w_w)
    y_wb = broadcast(y_w, (e_i, m_i, c_i), (0, 2))
    sc_w = runtime_indexed_scatter_add(y_wb, ((0, dst),), (n_i, m_i, c_i))
    _, _, st_cost = push_linear_maps(
        Program({"o": sc_w}),
        {"ww": np.ones((128, 32), dtype=np.float32)},
        dynamic_axes={"xw": {0: "E"}, "dst": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"dst": "N"},
    )
    assert st_cost.scatter_pushes == 0


def test_gather_linear_push_forward_ad_and_cost_guard() -> None:
    """Pull X_n[idx] @ W across runtime_indexed_select and verify AD & cost rejection."""
    rng = np.random.default_rng(11)
    n_nodes, n_edges, k_dim, c_dim = 6, 23, 32, 24
    n_i = _idx("n", n_nodes, "nodes")
    e_i = _idx("e", n_edges, "edges")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)

    x_n = _inp("xn", (n_i, k_i), differentiable=True)
    idx = _inp("idx", (e_i,), dtype="int64")
    w = _inp("w", (k_i, c_i), differentiable=True)
    gathered = runtime_indexed_select(x_n, ((0, idx),), e_i)
    y = einsum("ek,kc->ec", gathered, w, coefficient=Fraction(-2, 3))
    loss = reduce_sum(multiply(y, y), (0, 1))

    prog = Program({"loss": loss})
    dyn = {"xn": {0: "N"}, "idx": {0: "E"}}
    idx_targets = {"idx": "N"}
    feeds = {
        "xn": rng.normal(size=(n_nodes, k_dim)),
        "idx": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "w": rng.normal(size=(k_dim, c_dim)),
    }

    pushed, _, stats = push_linear_maps(
        prog,
        {},
        dynamic_axes=dyn,
        symbol_order=("E", "N"),
        index_target_symbols=idx_targets,
        exclude_names=("w",),
    )
    assert stats.gather_pushes == 1
    einsums = [nd for nd in pushed.nodes if nd.op == "einsum"]
    assert len(einsums) == 1
    assert einsums[0].spec.shape == (n_nodes, c_dim)

    np.testing.assert_allclose(
        float(execute(pushed, feeds).outputs["loss"]),
        float(execute(prog, feeds).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    for param in ("xn", "w"):
        np.testing.assert_allclose(
            _vjp_grad(pushed, "loss", param, feeds),
            _vjp_grad(prog, "loss", param, feeds),
            rtol=1e-11,
            atol=1e-11,
        )

    # Cost-model rejection: excessive expansion C = 96 > 2 * K = 64.
    c_big = _idx("cb", 96)
    w_big = _inp("wb", (k_i, c_big))
    y_big = einsum("ek,kc->ec", gathered, w_big)
    _, _, st_rej = push_linear_maps(
        Program({"o": y_big}),
        {"wb": rng.normal(size=(k_dim, 96))},
        dynamic_axes=dyn,
        symbol_order=("E", "N"),
        index_target_symbols=idx_targets,
    )
    assert st_rej.gather_pushes == 0


def test_identity_residual_folding_direct_partitioned_and_guards() -> None:
    """Fold X + X@W and partitioned X + concat(X_i@W_i) only when FP reassociation & frozen."""
    rng = np.random.default_rng(19)
    n_edges = 13
    b1 = _idx("b1", 1)
    e_i = _idx("e", n_edges)
    m7 = _idx("m7", 7)
    m3 = _idx("m3", 3)
    m4 = _idx("m4", 4)
    c8 = _idx("c8", 8)
    k24 = _idx("k24", 24)
    k16 = _idx("k16", 16)
    e2 = _idx("e2", n_edges * 2)

    x = _inp("x", (b1, e_i, m7, c8), differentiable=True)
    w0 = _inp("w0", (b1, k24, _idx("o24", 24)))
    w1 = _inp("w1", (b1, k16, _idx("o16", 16)))

    s0 = slice_tensor(x, ((0, 1), (0, n_edges), (0, 3), (0, 8)))
    s1 = slice_tensor(x, ((0, 1), (0, n_edges), (3, 7), (0, 8)))
    y0 = reshape(
        einsum("bnk,bkc->bnc", reshape(s0, (b1, e_i, k24)), w0), (b1, e_i, m3, c8)
    )
    y1 = reshape(
        einsum("bnk,bkc->bnc", reshape(s1, (b1, e2, k16)), w1), (b1, e_i, m4, c8)
    )
    cat = concat((y0, y1), 2, m7)
    out = add(x, cat, coefficients=(Fraction(1, 2), Fraction(3, 2)))
    loss = reduce_sum(multiply(out, out), (0, 1, 2, 3))

    prog = Program({"loss": loss})
    w_feeds = {
        "w0": rng.normal(size=(1, 24, 24)),
        "w1": rng.normal(size=(1, 16, 16)),
    }
    x_feed = {"x": rng.normal(size=(1, n_edges, 7, 8))}

    # Strict IEEE mode (allow_fp_reassociation=False): must NOT fold.
    _, _, st_strict = push_linear_maps(
        prog, w_feeds, allow_weight_folding=True, allow_fp_reassociation=False
    )
    assert st_strict.identity_residual_folds == 0

    # Trainable / excluded weight: must NOT fold even with allow_fp_reassociation=True.
    _, _, st_train = push_linear_maps(
        prog,
        w_feeds,
        exclude_names=("w0",),
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_train.identity_residual_folds == 0

    # Frozen + allow_fp_reassociation=True: folds cleanly and preserves forward & AD!
    folded, folded_w, st_fold = push_linear_maps(
        prog, w_feeds, allow_weight_folding=True, allow_fp_reassociation=True
    )
    assert st_fold.identity_residual_folds == 1
    assert not any(nd.op == "add" for nd in folded.nodes)

    np.testing.assert_allclose(
        float(execute(folded, {**folded_w, **x_feed}).outputs["loss"]),
        float(execute(prog, {**w_feeds, **x_feed}).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _vjp_grad(folded, "loss", "x", {**folded_w, **x_feed}),
        _vjp_grad(prog, "loss", "x", {**w_feeds, **x_feed}),
        rtol=1e-11,
        atol=1e-11,
    )


def test_linear_chain_contraction_and_batched_slice_shrink() -> None:
    """Contract batched X@W1 -> split -> shared W_a, W_b and shrink remaining b=0 slice."""
    rng = np.random.default_rng(29)
    n_atoms, b_ext, u_ext, k_dim, h_dim = 7, 4, 2, 16, 32
    pos = (0, 1, 1, 1)

    b_i = _idx("b", b_ext)
    u_i = _idx("u", u_ext)
    n_i = _idx("n", n_atoms)
    k_i = _idx("k", k_dim)
    m_i = _idx("m", 2 * h_dim)
    h_i = _idx("h", h_dim)
    two_i = _idx("two", 2)
    nb_i = _idx("nb", n_atoms * b_ext)
    o_i = _idx("o", h_dim)

    x_in = _inp("x", (b_i, n_i, k_i), differentiable=True)
    w1_u = _inp("w1_u", (u_i, k_i, m_i))
    w_a = _inp("w_a", (h_i, o_i))
    w_b = _inp("w_b", (h_i, _idx("ob", h_dim)))

    w1 = reshape(gather(w1_u, 0, pos), (b_i, k_i, m_i))
    y = einsum("bnk,bkm->bnm", x_in, w1)  # (4, N, 64)
    y_t = transpose(y, (1, 0, 2))  # (N, 4, 64)
    y_split = reshape(y_t, (n_i, b_i, two_i, h_i))
    y0 = reshape(gather(y_split, 2, (0,)), (nb_i, h_i))
    y1 = reshape(gather(y_split, 2, (1,)), (nb_i, h_i))
    za = einsum("rk,kc->rc", y0, w_a)  # (N*4, 32)
    zb = einsum("rk,kc->rc", y1, w_b)  # (N*4, 32)
    # Non-linear consumer on batch slice b=0 only!
    y_b0 = gather(y_t, 1, (0,))  # (N, 1, 64)
    s_b0 = reduce_sum(multiply(y_b0, y_b0), (0, 1, 2))
    loss = add(
        reduce_sum(multiply(za, zb), (0, 1)),
        s_b0,
    )

    prog = Program({"loss": loss})
    w_feeds = {
        "w1_u": rng.normal(size=(u_ext, k_dim, 2 * h_dim)),
        "w_a": rng.normal(size=(h_dim, h_dim)),
        "w_b": rng.normal(size=(h_dim, h_dim)),
    }
    x_feed = {"x": rng.normal(size=(b_ext, n_atoms, k_dim))}
    dyn = {"x": {1: "N"}}

    # Trainable w_a must NOT be contracted!
    _, _, st_excl = push_linear_maps(
        prog,
        {"w1_u": w_feeds["w1_u"], "w_b": w_feeds["w_b"]},
        dynamic_axes=dyn,
        symbol_order=("N",),
        exclude_names=("w_a",),
    )
    # w_b contracts (1), w_a does not, so b_slice cannot shrink yet.
    assert st_excl.linear_chain_contractions == 1
    assert st_excl.batched_linear_slice_shrinks == 0

    # All weights frozen: contracts both za & zb into one horizontally fused batched GEMM
    # (preserving gather deduplication!) and shrinks y from B=4 to B=1!
    opt_p, opt_w, stats = push_linear_maps(
        prog, w_feeds, dynamic_axes=dyn, symbol_order=("N",)
    )
    assert stats.linear_chain_contractions == 2
    assert stats.batched_linear_slice_shrinks == 1

    # Verify the two (N*4, 32) @ (32, 32) GEMMs are completely gone and only
    # the fused (4, N, 16) @ (4, 16, 64) + shrunken (1, N, 16) @ (1, 16, 64) remain.
    einsums = [nd for nd in opt_p.nodes if nd.op == "einsum"]
    assert len(einsums) == 2
    shapes = sorted(nd.spec.shape for nd in einsums)
    assert shapes == [(1, n_atoms, 2 * h_dim), (b_ext, n_atoms, 2 * h_dim)]

    np.testing.assert_allclose(
        float(execute(opt_p, {**opt_w, **x_feed}).outputs["loss"]),
        float(execute(prog, {**w_feeds, **x_feed}).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _vjp_grad(opt_p, "loss", "x", {**opt_w, **x_feed}),
        _vjp_grad(prog, "loss", "x", {**w_feeds, **x_feed}),
        rtol=1e-11,
        atol=1e-11,
    )


def test_shared_weight_batch_flatten_forward_and_ad() -> None:
    """Flatten rank-3 shared-weight einsum (B_static, E, K) @ (K, C) to 2D GEMM."""
    rng = np.random.default_rng(37)
    b_ext, n_edges, k_dim, c_dim = 2, 11, 16, 24
    b_i = _idx("b", b_ext)
    e_i = _idx("e", n_edges, "edges")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)

    x_in = _inp("x", (b_i, e_i, k_i), differentiable=True)
    w_in = _inp("w", (k_i, c_i), differentiable=True)
    y = einsum("bek,kc->bec", x_in, w_in)
    loss = reduce_sum(multiply(y, y), (0, 1, 2))

    prog = Program({"loss": loss})
    feeds = {
        "x": rng.normal(size=(b_ext, n_edges, k_dim)),
        "w": rng.normal(size=(k_dim, c_dim)),
    }
    flat_p, _, stats = push_linear_maps(
        prog,
        {},
        dynamic_axes={"x": {1: "E"}},
        symbol_order=("E",),
        exclude_names=("w",),
    )
    assert stats.shared_weight_batch_flattens == 1
    einsums = [nd for nd in flat_p.nodes if nd.op == "einsum"]
    assert len(einsums) == 1
    assert einsums[0].spec.shape == (b_ext * n_edges, c_dim)

    np.testing.assert_allclose(
        float(execute(flat_p, feeds).outputs["loss"]),
        float(execute(prog, feeds).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    for param in ("x", "w"):
        np.testing.assert_allclose(
            _vjp_grad(flat_p, "loss", param, feeds),
            _vjp_grad(prog, "loss", param, feeds),
            rtol=1e-11,
            atol=1e-11,
        )


def test_linear_chain_cost_guard_rejects_expanding_when_mid_live() -> None:
    """Do not contract X(E, 64)@W1(64, 32) into @W2(32, 48) when mid has another use."""
    n_edges = 9
    e_i = _idx("e", n_edges, "edges")
    k64 = _idx("k64", 64)
    m32 = _idx("m32", 32)
    c48 = _idx("c48", 48)
    x = _inp("x", (e_i, k64), dtype="float32")
    w1 = _inp("w1", (k64, m32), dtype="float32")
    w2 = _inp("w2", (m32, c48), dtype="float32")
    mid = einsum("ek,km->em", x, w1)
    z = einsum("em,mc->ec", mid, w2)
    out = add(reduce_sum(z, (0, 1)), reduce_sum(multiply(mid, mid), (0, 1)))
    _, _, st = push_linear_maps(
        Program({"o": out}),
        {
            "w1": np.ones((64, 32), dtype=np.float32),
            "w2": np.ones((32, 48), dtype=np.float32),
        },
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
    )
    assert st.linear_chain_contractions == 0


def test_canonical_opt_import_and_shim_identity() -> None:
    """Verify opt.linear_map_push is canonical and tensor.linear_map_push re-exports it."""
    import generative_compiler.opt as opt_pkg
    import generative_compiler.opt.linear_map_push as opt_lmp
    import generative_compiler.tensor.linear_map_push as tensor_lmp

    assert tensor_lmp is opt_lmp
    assert opt_pkg.push_linear_maps is opt_lmp.push_linear_maps
    assert opt_pkg.LinearMapPushStats is opt_lmp.LinearMapPushStats


def test_batched_and_high_rank_gather_and_scatter_linear_push() -> None:
    """Batched (E, H, K)@(H, K, C) and rank-3 shared-weight (E, M, K)@(K, C) gather/scatter push."""
    rng = np.random.default_rng(101)
    n_nodes, n_edges, n_heads, k_dim, c_dim = 5, 23, 4, 16, 16
    n_i = _idx("n", n_nodes, "nodes")
    e_i = _idx("e", n_edges, "edges")
    h_i = _idx("h", n_heads)
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)
    c2_i = _idx("c2", c_dim)

    # 1. Batched gather-push: select(X_n(N, H, K), src) -> (E, H, K) @ W_g(H, K, C)
    #    followed by per-head scaling * alpha(E, H, 1) -> batched scatter-push @ W_s(H, C, C2) -> scatter_add!
    x_n = _inp("xn", (n_i, h_i, k_i), differentiable=True)
    src = _inp("src", (e_i,), dtype="int64")
    dst = _inp("dst", (e_i,), dtype="int64")
    alpha = _inp("alpha", (e_i, h_i), differentiable=True)
    w_g = _inp("w_g", (h_i, k_i, c_i), differentiable=True)
    w_s = _inp("w_s", (h_i, c_i, c2_i), differentiable=True)

    sel_x = runtime_indexed_select(x_n, ((0, src),), e_i)
    proj = einsum("ehk,hkc->ehc", sel_x, w_g)
    # Per-head scaling (varies along H, constant along C) -> linear in C!
    alpha_b = broadcast(alpha, (e_i, h_i, c2_i), (0, 1))
    proj2 = einsum("ehc,hcd->ehd", proj, w_s)
    scaled = multiply(proj2, alpha_b)
    agg = runtime_indexed_scatter_add(scaled, ((0, dst),), (n_i, h_i, c2_i))
    loss = reduce_sum(multiply(agg, agg), (0, 1, 2))

    prog = Program({"loss": loss})
    dyn = {"xn": {0: "N"}, "src": {0: "E"}, "dst": {0: "E"}, "alpha": {0: "E"}}
    idx_targets = {"src": "N", "dst": "N"}
    feeds = {
        "xn": rng.normal(size=(n_nodes, n_heads, k_dim)),
        "src": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "dst": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "alpha": rng.normal(size=(n_edges, n_heads)),
        "w_g": rng.normal(size=(n_heads, k_dim, c_dim)),
        "w_s": rng.normal(size=(n_heads, c_dim, c_dim)),
    }

    pushed, _, stats = push_linear_maps(
        prog,
        {},
        dynamic_axes=dyn,
        symbol_order=("E", "N"),
        index_target_symbols=idx_targets,
        exclude_names=("w_g", "w_s"),
    )
    assert stats.gather_pushes >= 1
    assert stats.scatter_pushes >= 1
    # Both batched einsums now run on N (shape 5), not E (shape 23)!
    einsums = [nd for nd in pushed.nodes if nd.op == "einsum"]
    assert len(einsums) == 2
    assert all(n_edges not in nd.spec.shape for nd in einsums)

    np.testing.assert_allclose(
        float(execute(pushed, feeds).outputs["loss"]),
        float(execute(prog, feeds).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    for param in ("xn", "alpha", "w_g", "w_s"):
        np.testing.assert_allclose(
            _vjp_grad(pushed, "loss", param, feeds),
            _vjp_grad(prog, "loss", param, feeds),
            rtol=1e-11,
            atol=1e-11,
        )

    # 2. Rank-3 shared-weight (E, H, K) @ (K, C) gather-push runs BEFORE batch flatten!
    w_sh = _inp("w_sh", (k_i, c_i), differentiable=True)
    y_sh = einsum("ehk,kc->ehc", sel_x, w_sh)
    loss_sh = reduce_sum(multiply(y_sh, y_sh), (0, 1, 2))
    prog_sh = Program({"loss": loss_sh})
    feeds_sh = {
        "xn": feeds["xn"],
        "src": feeds["src"],
        "w_sh": rng.normal(size=(k_dim, c_dim)),
    }
    pushed_sh, _, st_sh = push_linear_maps(
        prog_sh,
        {},
        dynamic_axes={"xn": {0: "N"}, "src": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"src": "N"},
        exclude_names=("w_sh",),
    )
    assert st_sh.gather_pushes == 1
    ein_sh = [nd for nd in pushed_sh.nodes if nd.op == "einsum"]
    assert len(ein_sh) == 1
    assert n_edges not in ein_sh[0].spec.shape
    np.testing.assert_allclose(
        float(execute(pushed_sh, feeds_sh).outputs["loss"]),
        float(execute(prog_sh, feeds_sh).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_linear_distributivity_concat_add_slice_and_common_weight_factoring() -> None:
    """Distribute einsum across concat([select, select, e_feat]), add, scatter_add, and factor shared W."""
    rng = np.random.default_rng(203)
    n_nodes, n_edges, k_dim, c_dim = 6, 25, 16, 16
    n_i = _idx("n", n_nodes)
    e_i = _idx("e", n_edges)
    k_i = _idx("k", k_dim)
    k3_i = _idx("k3", 3 * k_dim)
    c_i = _idx("c", c_dim)

    h_a = _inp("h_a", (n_i, _idx("ka", 2 * k_dim)), differentiable=True)
    h_b = _inp("h_b", (n_i, k_i), differentiable=True)
    e_feat = _inp("e_feat", (e_i, k_i), differentiable=True)
    dst = _inp("dst", (e_i,), dtype="int64")
    src = _inp("src", (e_i,), dtype="int64")
    w_cat = _inp("w_cat", (k3_i, c_i), differentiable=True)

    # Non-E slice on selected node tensor + concat with select + e_feat -> trainable W_cat!
    sel_a = runtime_indexed_select(h_a, ((0, dst),), e_i)
    sel_a_sl = slice_tensor(sel_a, ((0, n_edges), (0, k_dim)))
    sel_b = runtime_indexed_select(h_b, ((0, src),), e_i)
    cat_in = concat((sel_a_sl, sel_b, e_feat), 1, k3_i)
    out = einsum("ek,kc->ec", cat_in, w_cat)
    loss = reduce_sum(multiply(out, out), (0, 1))

    prog = Program({"loss": loss})
    dyn = {
        "h_a": {0: "N"},
        "h_b": {0: "N"},
        "e_feat": {0: "E"},
        "dst": {0: "E"},
        "src": {0: "E"},
    }
    idx_targets = {"dst": "N", "src": "N"}
    feeds = {
        "h_a": rng.normal(size=(n_nodes, 2 * k_dim)),
        "h_b": rng.normal(size=(n_nodes, k_dim)),
        "e_feat": rng.normal(size=(n_edges, k_dim)),
        "dst": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "src": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "w_cat": rng.normal(size=(3 * k_dim, c_dim)),
    }

    pushed, _, stats = push_linear_maps(
        prog,
        {},
        dynamic_axes=dyn,
        symbol_order=("E", "N"),
        index_target_symbols=idx_targets,
        exclude_names=("w_cat",),
    )
    assert stats.linear_distributivity_rewrites >= 1
    assert stats.gather_pushes >= 2
    # Only the e_feat branch (K=16 instead of 48) stays on E!
    e_einsums = [
        nd for nd in pushed.nodes if nd.op == "einsum" and n_edges in nd.spec.shape
    ]
    assert len(e_einsums) == 1
    assert e_einsums[0].inputs[0].spec.shape == (n_edges, k_dim)

    np.testing.assert_allclose(
        float(execute(pushed, feeds).outputs["loss"]),
        float(execute(prog, feeds).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    for param in ("h_a", "h_b", "e_feat", "w_cat"):
        np.testing.assert_allclose(
            _vjp_grad(pushed, "loss", param, feeds),
            _vjp_grad(prog, "loss", param, feeds),
            rtol=1e-11,
            atol=1e-11,
        )

    # Common-weight factoring: add(X1 @ W, X2 @ W) -> (X1 + X2) @ W.
    x1 = _inp("x1", (e_i, k_i), differentiable=True)
    x2 = _inp("x2", (e_i, k_i), differentiable=True)
    w_sh = _inp("w_sh", (k_i, c_i), differentiable=True)
    y_fac = add(
        einsum("ek,kc->ec", x1, w_sh),
        einsum("ek,kc->ec", x2, w_sh),
        coefficients=(Fraction(2, 1), Fraction(-1, 2)),
    )
    prog_fac = Program({"loss": reduce_sum(multiply(y_fac, y_fac), (0, 1))})
    feeds_fac = {
        "x1": rng.normal(size=(n_edges, k_dim)),
        "x2": rng.normal(size=(n_edges, k_dim)),
        "w_sh": rng.normal(size=(k_dim, c_dim)),
    }
    p_fac, _, st_fac = push_linear_maps(
        prog_fac,
        {},
        dynamic_axes={"x1": {0: "E"}, "x2": {0: "E"}},
        symbol_order=("E",),
        exclude_names=("w_sh",),
    )
    assert st_fac.common_weight_factors == 1
    assert len([nd for nd in p_fac.nodes if nd.op == "einsum"]) == 1
    np.testing.assert_allclose(
        float(execute(p_fac, feeds_fac).outputs["loss"]),
        float(execute(prog_fac, feeds_fac).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )

    # Scatter-add distributivity: scatter_add(add(X1 @ W1, X2 @ W2), dst).
    w1 = _inp("w1", (k_i, c_i), differentiable=True)
    w2 = _inp("w2", (k_i, c_i), differentiable=True)
    sc_in = add(einsum("ek,kc->ec", x1, w1), einsum("ek,kc->ec", x2, w2))
    sc_out = runtime_indexed_scatter_add(sc_in, ((0, dst),), (n_i, c_i))
    prog_sc = Program({"loss": reduce_sum(multiply(sc_out, sc_out), (0, 1))})
    feeds_sc = {
        "x1": feeds_fac["x1"],
        "x2": feeds_fac["x2"],
        "dst": feeds["dst"],
        "w1": rng.normal(size=(k_dim, c_dim)),
        "w2": rng.normal(size=(k_dim, c_dim)),
    }
    p_sc, _, st_sc = push_linear_maps(
        prog_sc,
        {},
        dynamic_axes={"x1": {0: "E"}, "x2": {0: "E"}, "dst": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"dst": "N"},
        exclude_names=("w1", "w2"),
    )
    assert st_sc.linear_distributivity_rewrites >= 1
    assert all(n_edges not in nd.spec.shape for nd in p_sc.nodes if nd.op == "einsum")
    np.testing.assert_allclose(
        float(execute(p_sc, feeds_sc).outputs["loss"]),
        float(execute(prog_sc, feeds_sc).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_scatter_push_rebroadcast_across_transpose_slice_reshape_and_multiuse_gather() -> (
    None
):
    """Rebroadcast C-invariant scaling across transpose/slice/reshape and multi-use gather-push."""
    rng = np.random.default_rng(307)
    n_nodes, n_edges, k_dim, c_dim = 5, 29, 32, 32
    n_i = _idx("n", n_nodes, "nodes")
    e_i = _idx("e", n_edges, "edges")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)
    two_i = _idx("two", 2)

    # Multi-use gather-push: sel is used by BOTH an einsum AND a residual add.
    x_n = _inp("xn", (n_i, k_i), differentiable=True)
    idx = _inp("idx", (e_i,), dtype="int64")
    w = _inp("w", (k_i, c_i), differentiable=True)
    sel = runtime_indexed_select(x_n, ((0, idx),), e_i)
    y = add(einsum("ek,kc->ec", sel, w), sel)
    prog_mu = Program({"loss": reduce_sum(multiply(y, y), (0, 1))})
    feeds_mu = {
        "xn": rng.normal(size=(n_nodes, k_dim)),
        "idx": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "w": rng.normal(size=(k_dim, c_dim)),
    }
    p_mu, _, st_mu = push_linear_maps(
        prog_mu,
        {},
        dynamic_axes={"xn": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
        exclude_names=("w",),
    )
    assert st_mu.gather_pushes == 1
    np.testing.assert_allclose(
        float(execute(p_mu, feeds_mu).outputs["loss"]),
        float(execute(prog_mu, feeds_mu).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )

    # Scatter-push with transposed + sliced C-invariant scaling factor.
    x_e = _inp("xe", (e_i, k_i), differentiable=True)
    s_raw = _inp("s_raw", (two_i, e_i), differentiable=True)
    dst = _inp("dst", (e_i,), dtype="int64")
    s_b = broadcast(s_raw, (two_i, e_i, c_i), (0, 1))
    s_t = transpose(s_b, (1, 0, 2))  # (E, 2, C)
    s_sl = slice_tensor(s_t, ((0, n_edges), (0, 1), (0, c_dim)))  # (E, 1, C)
    s_2d = reshape(s_sl, (e_i, c_i))
    ye = einsum("ek,kc->ec", x_e, w)
    sc = runtime_indexed_scatter_add(multiply(ye, s_2d), ((0, dst),), (n_i, c_i))
    prog_rb = Program({"loss": reduce_sum(multiply(sc, sc), (0, 1))})
    feeds_rb = {
        "xe": rng.normal(size=(n_edges, k_dim)),
        "s_raw": rng.normal(size=(2, n_edges)),
        "dst": feeds_mu["idx"],
        "w": feeds_mu["w"],
    }
    p_rb, _, st_rb = push_linear_maps(
        prog_rb,
        {},
        dynamic_axes={"xe": {0: "E"}, "s_raw": {1: "E"}, "dst": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"dst": "N"},
        exclude_names=("w",),
    )
    assert st_rb.scatter_pushes == 1
    np.testing.assert_allclose(
        float(execute(p_rb, feeds_rb).outputs["loss"]),
        float(execute(prog_rb, feeds_rb).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
