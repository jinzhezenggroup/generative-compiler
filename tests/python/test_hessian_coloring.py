"""Tests for Issue #75: Hessian structural support inference, graph coloring, and exact compressed training."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from generative_compiler.tensor import (
    HessianColoringCache,
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    accumulate_compressed_hessian_training_gradients,
    add,
    clear_default_hessian_coloring_cache,
    color_column_intersection_graph,
    einsum,
    infer_hessian_support,
    input_tensor,
    multiply,
    pack_hessian_targets,
    plan_hessian_coloring,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    tanh,
    validate_explicit_hessian_support,
    verify_support_coloring,
)


def _chain_edges(n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """Bidirectional nearest-neighbor edges for an open 1D chain of length ``n_atoms``."""
    src = np.concatenate([np.arange(n_atoms - 1), np.arange(1, n_atoms)]).astype(
        np.int64
    )
    dst = np.concatenate([np.arange(1, n_atoms), np.arange(n_atoms - 1)]).astype(
        np.int64
    )
    return src, dst


def _build_pure_ir_chain_energy(n_atoms: int, n_edges: int) -> Program:
    """Build E = sum_i w_i * (sum_{j in N(i)} |R_j - R_i|^2)^2 directly in TensorIR."""
    atom_i = Index("a", IndexSpace("N", "atom", n_atoms))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    edge_i = Index("e", IndexSpace("E", "pair", n_edges))

    coord = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    w = input_tensor(
        "w", TensorSpec((atom_i,), "float64", role="input", differentiable=True)
    )
    src = input_tensor(
        "src", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    dst = input_tensor(
        "dst", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )

    r_dst = runtime_indexed_select(coord, ((0, dst),), edge_i)
    r_src = runtime_indexed_select(coord, ((0, src),), edge_i)
    dr = add(r_dst, r_src, coefficients=(1, -1))
    dr2 = multiply(dr, dr)
    edge_r2 = reduce_sum(dr2, (1,))
    s = runtime_indexed_scatter_add(edge_r2, ((0, dst),), (atom_i,))
    s2 = multiply(s, s)
    ws2 = multiply(w, s2)
    energy = reduce_sum(ws2, (0,))
    return Program({"energy": energy})


def test_issue_75_chain_32_exact_parity_compression_and_one_hop_failure() -> None:
    """Issue #75 motivating reproducer: 32-site 1D chain nonlinear node model.

    Verifies:
    - Inferred structural support is exact 2-hop (|i - j| <= 2).
    - Column-intersection coloring compresses 96 directions -> 15 (5 atom colors x 3 axes),
      reducing block_size=4 execution from 24 blocks to 4 blocks.
    - Exact E/F/H loss and ALL 32 parameter gradients match the full 96-direction
      baseline within rtol=1e-12, atol=1e-12 even with dense nonzero out-of-support labels.
    - Naive T @ S (without masking out-of-support labels) and under-approximated 1-hop
      support both fail significantly, proving why conservative 2-hop + masked packing matters.
    """
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    clear_default_hessian_coloring_cache()
    n_atoms = 32
    src, dst = _chain_edges(n_atoms)
    n_edges = int(src.shape[0])
    d = n_atoms * 3  # 96

    prog_e = _build_pure_ir_chain_energy(n_atoms, n_edges)
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )

    rng = np.random.default_rng(75)
    coord = rng.normal(0.0, 0.7, (n_atoms, 3)).astype(np.float64)
    w = rng.normal(0.0, 0.5, (n_atoms,)).astype(np.float64)
    e_ref = np.array(1.25, dtype=np.float64)
    f_ref = rng.normal(0.0, 0.3, (n_atoms, 3)).astype(np.float64)
    # Dense target with substantial nonzero entries OUTSIDE 2-hop support!
    t_raw = rng.normal(0.0, 0.4, (d, d)).astype(np.float64)
    t_sym = 0.5 * (t_raw + t_raw.T)

    base_feeds = {
        "coord": coord,
        "w": w,
        "src": src,
        "dst": dst,
        "e_ref": e_ref,
        "f_ref": f_ref,
        "bar_energy": np.array(1.0, dtype=np.float64),
    }

    # 1. Verify exact 2-hop support inference and 5x3 = 15 coloring.
    support = infer_hessian_support(prog_e, base_feeds, coord_input="coord")
    expected_2hop = (
        np.abs(np.arange(n_atoms)[:, None] - np.arange(n_atoms)[None, :]) <= 2
    )
    assert support.eligible is True
    assert support.granularity == "atom"
    np.testing.assert_array_equal(support.adjacency, expected_2hop)

    cache = HessianColoringCache()
    plan = plan_hessian_coloring(prog_e, base_feeds, coord_input="coord", cache=cache)
    assert plan.used_coloring is True
    assert plan.fallback_reason is None
    assert plan.cache_hit is False
    assert plan.num_atom_colors == 5
    assert plan.num_colors == 15
    assert plan.full_directions == 96
    assert np.isclose(plan.compression_ratio, 96.0 / 15.0)
    verify_support_coloring(plan.support, plan.colors)

    # 2. Full 96-direction baseline with block_size=4 (24 blocks).
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )
    assert active == ("w",)
    full_dirs = np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3)
    full_tgts = t_sym.T.reshape(d, n_atoms, 3)
    loss_full, grads_full, mem_full = accumulate_directional_training_gradients(
        prog_blk,
        active,
        base_feeds,
        directions=full_dirs,
        target_columns=full_tgts,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert mem_full["n_blocks"] == 24

    # 3. Compressed 15-direction run (4 blocks of size 4, tail slot masked!).
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        base_feeds,
        hessian_target=t_sym,
        energy_program=prog_e,
        coord_input="coord",
        block_size=4,
        dtype="float64",
        cache=cache,
    )
    assert res.cache_hit is True  # reused plan from cache!
    assert res.used_coloring is True
    assert res.num_colors == 15
    assert res.full_directions == 96
    assert res.n_blocks == 4
    assert res.predicted_matrix_bytes == 0
    assert res.label_storage_bytes == 15 * d * 8
    assert res.full_label_storage_bytes == 96 * d * 8
    assert res.out_of_support_loss > 0.0
    assert np.isclose(res.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12)

    # 4. Also verify non-unit hessian_weight preserves exact loss & gradient parity.
    w_h = 0.25
    res_weighted = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        base_feeds,
        hessian_target=t_sym,
        plan=plan,
        coord_input="coord",
        hessian_weight=w_h,
        block_size=4,
        dtype="float64",
    )
    scale = np.sqrt(w_h)
    loss_w_full, grads_w_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        base_feeds,
        directions=full_dirs * scale,
        target_columns=full_tgts * scale,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert np.isclose(res_weighted.loss, loss_w_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_weighted.grads["w"], grads_w_full["w"], rtol=1e-12, atol=1e-12
    )

    # 5. Also verify asymmetric target in #35 column layout (D, N, 3) matches exactly!
    t_asym_cols = rng.normal(0.0, 0.3, (d, n_atoms, 3)).astype(np.float64)
    loss_asym_full, grads_asym_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        base_feeds,
        directions=full_dirs,
        target_columns=t_asym_cols,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res_asym = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        base_feeds,
        hessian_target=t_asym_cols,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert np.isclose(res_asym.loss, loss_asym_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_asym.grads["w"], grads_asym_full["w"], rtol=1e-12, atol=1e-12
    )

    # 6. Prove naive T @ S (aliasing out-of-support labels) FAILS on both loss and gradients!
    dirs_15 = plan.build_directions(dtype="float64")
    s_mat = dirs_15.reshape(15, d).T  # (96, 15)
    naive_targets = (t_sym @ s_mat).T.reshape(15, n_atoms, 3)
    loss_naive, grads_naive, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        base_feeds,
        directions=dirs_15,
        target_columns=naive_targets,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert abs(loss_naive - loss_full) > 1.0
    assert np.max(np.abs(grads_naive["w"] - grads_full["w"])) > 1.0

    # 7. Prove under-approximated 1-hop support FAILS while inferred 2-hop gets 0 error!
    adj_1hop = np.abs(np.arange(n_atoms)[:, None] - np.arange(n_atoms)[None, :]) <= 1
    plan_1hop = plan_hessian_coloring(
        coord_shape=(n_atoms, 3),
        explicit_support=adj_1hop,
        use_cache=False,
    )
    assert plan_1hop.num_atom_colors == 3
    assert plan_1hop.num_colors == 9
    res_1hop = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        base_feeds,
        hessian_target=t_sym,
        plan=plan_1hop,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert abs(res_1hop.loss - loss_full) > 1.0
    assert np.max(np.abs(res_1hop.grads["w"] - grads_full["w"])) > 1.0

    # 8. Compiled native CPU path parity on the 32-site chain.
    res_compiled = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        base_feeds,
        hessian_target=t_sym,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
        use_compiled=True,
        backend="cpu",
    )
    assert res_compiled.n_blocks == 4
    assert np.isclose(res_compiled.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_compiled.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12
    )


def test_disconnected_graph_components_and_isolated_atoms() -> None:
    """Disconnected components share color indices; isolated zero-Hessian atoms need 0 probes."""
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    # Component A: atoms 0..6 (chain of 7), Component B: atoms 7..12 (chain of 6),
    # Isolated atoms 13, 14 (no edges at all -> zero Hessian columns!).
    n_atoms = 15
    src_a, dst_a = _chain_edges(7)
    src_b, dst_b = _chain_edges(6)
    src = np.concatenate([src_a, src_b + 7]).astype(np.int64)
    dst = np.concatenate([dst_a, dst_b + 7]).astype(np.int64)

    prog_e = _build_pure_ir_chain_energy(n_atoms, int(src.shape[0]))
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )

    rng = np.random.default_rng(101)
    d = n_atoms * 3
    feeds = {
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "w": rng.normal(0.0, 0.5, (n_atoms,)).astype(np.float64),
        "src": src,
        "dst": dst,
        "e_ref": np.array(0.2, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    t_mat = rng.normal(0.0, 0.3, (d, d)).astype(np.float64)

    plan = plan_hessian_coloring(prog_e, feeds, coord_input="coord", use_cache=False)
    assert plan.used_coloring is True
    # Both chains reuse the same 5 atom colors; isolated atoms 13 & 14 get color -1.
    assert plan.num_atom_colors == 5
    assert plan.num_colors == 15
    assert plan.colors[13] == -1
    assert plan.colors[14] == -1
    assert not np.any(plan.support.adjacency[0:7, 7:13])

    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_mat.T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_mat,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert np.isclose(res.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12)


def test_periodic_duplicate_edges_with_shifts() -> None:
    """Periodic duplicate (src, dst) edges across multiple images preserve exact support and parity."""
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    n_atoms = 12
    # Ring with TWO periodic image edges per adjacent pair (duplicate (src, dst) entries!).
    base_src = np.concatenate([np.arange(n_atoms), np.arange(n_atoms)])
    base_dst = np.concatenate(
        [(np.arange(n_atoms) + 1) % n_atoms, (np.arange(n_atoms) - 1) % n_atoms]
    )
    src = np.concatenate([base_src, base_src]).astype(np.int64)
    dst = np.concatenate([base_dst, base_dst]).astype(np.int64)
    n_edges = int(src.shape[0])

    atom_i = Index("a", IndexSpace("N", "atom", n_atoms))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    edge_i = Index("e", IndexSpace("E", "pair", n_edges))

    coord = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    w = input_tensor(
        "w", TensorSpec((atom_i,), "float64", role="input", differentiable=True)
    )
    shift = input_tensor(
        "shift",
        TensorSpec((edge_i, xyz_i), "float64", role="input", differentiable=False),
    )
    src_nd = input_tensor(
        "src", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    dst_nd = input_tensor(
        "dst", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )

    r_dst = runtime_indexed_select(coord, ((0, dst_nd),), edge_i)
    r_src = runtime_indexed_select(coord, ((0, src_nd),), edge_i)
    dr = add(r_dst, r_src, shift, coefficients=(1, -1, 1))
    edge_r2 = reduce_sum(multiply(dr, dr), (1,))
    s = runtime_indexed_scatter_add(edge_r2, ((0, dst_nd),), (atom_i,))
    energy = reduce_sum(multiply(w, multiply(s, s)), (0,))
    prog_e = Program({"energy": energy})
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )

    rng = np.random.default_rng(202)
    d = n_atoms * 3
    shifts = rng.normal(0.0, 1.5, (n_edges, 3)).astype(np.float64)
    feeds = {
        "coord": rng.normal(0.0, 0.4, (n_atoms, 3)).astype(np.float64),
        "w": rng.normal(0.0, 0.5, (n_atoms,)).astype(np.float64),
        "shift": shifts,
        "src": src,
        "dst": dst,
        "e_ref": np.array(-0.5, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    t_mat = rng.normal(0.0, 0.2, (d, d)).astype(np.float64)

    plan = plan_hessian_coloring(prog_e, feeds, coord_input="coord", use_cache=False)
    assert plan.used_coloring is True
    assert (
        plan.num_colors < d
    )  # ring of 12 with 2-hop -> 4-hop conflict -> 6 atom colors = 18 < 36!

    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_mat.T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_mat,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert np.isclose(res.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12)


def test_cache_invalidation_on_changed_edge_at_fixed_edge_count() -> None:
    """Changing a single edge at fixed (N, E) invalidates cache and recomputes exact coloring."""
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    n_atoms = 16
    src1, dst1 = _chain_edges(n_atoms)
    n_edges = int(src1.shape[0])
    d = n_atoms * 3

    prog_e = _build_pure_ir_chain_energy(n_atoms, n_edges)
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )

    rng = np.random.default_rng(303)
    feeds1 = {
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "w": rng.normal(0.0, 0.5, (n_atoms,)).astype(np.float64),
        "src": src1,
        "dst": dst1,
        "e_ref": np.array(0.1, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }

    cache = HessianColoringCache()
    plan1 = plan_hessian_coloring(prog_e, feeds1, coord_input="coord", cache=cache)
    assert plan1.cache_hit is False
    assert plan1.num_atom_colors == 5

    # Updating only float coordinates/weights MUST hit the cache!
    feeds1_new_floats = {
        **feeds1,
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "w": rng.normal(0.0, 0.5, (n_atoms,)).astype(np.float64),
    }
    plan1_hit = plan_hessian_coloring(
        prog_e, feeds1_new_floats, coord_input="coord", cache=cache
    )
    assert plan1_hit.cache_hit is True
    assert plan1_hit.topology_signature == plan1.topology_signature

    # Rewire ONE edge at FIXED edge count: redirect edge (0 -> 1) to long-range chord (0 -> 10)!
    src2 = src1.copy()
    dst2 = dst1.copy()
    assert src2[0] == 0 and dst2[0] == 1
    dst2[0] = 10
    assert src2.shape == src1.shape and dst2.shape == dst1.shape

    feeds2 = {**feeds1, "src": src2, "dst": dst2}
    plan2 = plan_hessian_coloring(prog_e, feeds2, coord_input="coord", cache=cache)
    assert plan2.cache_hit is False  # MUST invalidate even at identical (N, E)!
    assert plan2.topology_signature != plan1.topology_signature
    assert plan2.support.adjacency[0, 10] is np.bool_(True)
    assert plan2.support.adjacency[0, 9] is np.bool_(True)  # 2-hop via atom 10!
    assert plan1.support.adjacency[0, 10] is np.bool_(False)

    # Verify exact parity with the rewired graph.
    t_mat = rng.normal(0.0, 0.25, (d, d)).astype(np.float64)
    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds2,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_mat.T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res2 = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds2,
        hessian_target=t_mat,
        plan=plan2,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert np.isclose(res2.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res2.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12)

    # Verify explicit superset reuse when allow_superset_cache=True.
    sub_adj = plan1.support.adjacency.copy()
    sub_adj[0, 2] = False
    sub_adj[2, 0] = False
    plan_sub = plan_hessian_coloring(
        coord_shape=(n_atoms, 3),
        explicit_support=sub_adj,
        cache=cache,
        allow_superset_cache=True,
    )
    assert plan_sub.cache_hit is True
    assert plan_sub.covers_support(
        validate_explicit_hessian_support(sub_adj, (n_atoms, 3))
    )


def test_dense_coupling_and_unsupported_op_fallback() -> None:
    """Global nonlinear coupling (sum_i s_i)^2 and unsupported ops fall back cleanly to full blocks."""
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    n_atoms = 8
    src, dst = _chain_edges(n_atoms)
    n_edges = int(src.shape[0])
    d = n_atoms * 3

    atom_i = Index("a", IndexSpace("N", "atom", n_atoms))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    edge_i = Index("e", IndexSpace("E", "pair", n_edges))

    coord = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    w = input_tensor("w", TensorSpec((), "float64", role="input", differentiable=True))
    src_nd = input_tensor(
        "src", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    dst_nd = input_tensor(
        "dst", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )

    r_dst = runtime_indexed_select(coord, ((0, dst_nd),), edge_i)
    r_src = runtime_indexed_select(coord, ((0, src_nd),), edge_i)
    dr = add(r_dst, r_src, coefficients=(1, -1))
    edge_r2 = reduce_sum(multiply(dr, dr), (1,))
    s = runtime_indexed_scatter_add(edge_r2, ((0, dst_nd),), (atom_i,))
    global_sum = reduce_sum(s, (0,))
    # Global nonlinearity couples EVERY atom with EVERY other atom!
    energy = multiply(w, multiply(global_sum, global_sum))
    prog_dense = Program({"energy": energy})
    prog_ef = build_energy_force_program(
        prog_dense, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )

    rng = np.random.default_rng(404)
    feeds = {
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "w": np.array(0.75, dtype=np.float64),
        "src": src,
        "dst": dst,
        "e_ref": np.array(0.4, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    t_mat = rng.normal(0.0, 0.3, (d, d)).astype(np.float64)

    plan = plan_hessian_coloring(
        prog_dense, feeds, coord_input="coord", use_cache=False
    )
    assert plan.support.eligible is False
    assert plan.used_coloring is False
    assert plan.fallback_reason == "dense_coupling"
    assert plan.num_colors == d
    assert plan.full_directions == d

    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_mat.T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_mat,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert res.used_coloring is False
    assert res.out_of_support_loss == 0.0
    assert np.isclose(res.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12)

    # Unsupported op (eigh_values on a coord-dependent Gram matrix) -> conservative fallback!
    from generative_compiler.tensor import eigh_values

    gram = einsum("ac,bc->ab", coord, coord)
    e_eig = reduce_sum(eigh_values(gram), (0,))
    prog_eig = Program({"energy": e_eig})
    sup_eig = infer_hessian_support(
        prog_eig, {"coord": feeds["coord"]}, coord_input="coord"
    )
    assert sup_eig.eligible is False
    assert sup_eig.fallback_reason == "unsupported_op:eigh_values"
    plan_eig = plan_hessian_coloring(
        prog_eig, {"coord": feeds["coord"]}, coord_input="coord", use_cache=False
    )
    assert plan_eig.used_coloring is False
    assert plan_eig.fallback_reason == "unsupported_op:eigh_values"


def test_multilayer_gnn_wider_four_hop_support_and_exact_gradients() -> None:
    """2-layer message passing accumulates 4-hop Hessian support and recovers exact gradients."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
        lower_fx_to_tensor_ir,
    )

    torch.manual_seed(505)
    n_atoms = 24
    hidden = 4
    src_np, dst_np = _chain_edges(n_atoms)
    src_t = torch.tensor(src_np, dtype=torch.int64)
    dst_t = torch.tensor(dst_np, dtype=torch.int64)
    coord_t = torch.randn(n_atoms, 3, dtype=torch.float64)
    w1_t = torch.randn(1, hidden, dtype=torch.float64) * 0.4
    w2_t = torch.randn(hidden, hidden, dtype=torch.float64) * 0.4
    w3_t = torch.randn(hidden, 1, dtype=torch.float64) * 0.4

    def gnn2_softplus_energy(
        r: torch.Tensor,
        s_idx: torch.Tensor,
        d_idx: torch.Tensor,
        w1_: torch.Tensor,
        w2_: torch.Tensor,
        w3_: torch.Tensor,
    ) -> torch.Tensor:
        dr = r[d_idx] - r[s_idx]
        r2 = (dr * dr).sum(dim=-1, keepdim=True)
        m1 = F.silu(r2 @ w1_)
        h1 = torch.zeros(n_atoms, hidden, dtype=r.dtype).index_add(0, d_idx, m1)
        h1 = torch.tanh(h1)
        m2 = F.softplus((h1[s_idx] + h1[d_idx]) @ w2_)
        h2 = torch.zeros(n_atoms, hidden, dtype=r.dtype).index_add(0, d_idx, m2)
        return (torch.sigmoid(h2) @ w3_).sum()

    def gnn2_energy(
        r: torch.Tensor,
        s_idx: torch.Tensor,
        d_idx: torch.Tensor,
        w1_: torch.Tensor,
        w2_: torch.Tensor,
        w3_: torch.Tensor,
    ) -> torch.Tensor:
        dr = r[d_idx] - r[s_idx]
        r2 = (dr * dr).sum(dim=-1, keepdim=True)
        m1 = F.silu(r2 @ w1_)
        h1 = torch.zeros(n_atoms, hidden, dtype=r.dtype).index_add(0, d_idx, m1)
        h1 = torch.tanh(h1)
        m2 = torch.tanh((h1[s_idx] + h1[d_idx]) @ w2_)
        h2 = torch.zeros(n_atoms, hidden, dtype=r.dtype).index_add(0, d_idx, m2)
        return (torch.sigmoid(h2) @ w3_).sum()

    # Verify softplus (which lowers via comparison-based `where`) infers exact 4-hop support.
    prog_sp_raw, tr_sp = lower_fx_to_tensor_ir(
        gnn2_softplus_energy,
        (coord_t, src_t, dst_t, w1_t, w2_t, w3_t),
        input_names=("coord", "src", "dst", "w1", "w2", "w3"),
        differentiable_inputs={"coord", "w1", "w2", "w3"},
        default_float_dtype="float64",
    )
    prog_sp = Program({"energy": prog_sp_raw.outputs["out"]}, prog_sp_raw.nodes)
    expected_4hop = (
        np.abs(np.arange(n_atoms)[:, None] - np.arange(n_atoms)[None, :]) <= 4
    )
    sup_sp = infer_hessian_support(
        prog_sp,
        {
            **tr_sp.weights,
            "coord": coord_t.numpy(),
            "src": src_np,
            "dst": dst_np,
            "w1": w1_t.numpy(),
            "w2": w2_t.numpy(),
            "w3": w3_t.numpy(),
        },
        coord_input="coord",
    )
    assert sup_sp.eligible is True
    np.testing.assert_array_equal(sup_sp.adjacency, expected_4hop)

    prog_raw, tr = lower_fx_to_tensor_ir(
        gnn2_energy,
        (coord_t, src_t, dst_t, w1_t, w2_t, w3_t),
        input_names=("coord", "src", "dst", "w1", "w2", "w3"),
        differentiable_inputs={"coord", "w1", "w2", "w3"},
        default_float_dtype="float64",
    )
    prog_e = Program({"energy": prog_raw.outputs["out"]}, prog_raw.nodes)
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w1", "w2", "w3"), coord_input="coord", block_size=4, dtype="float64"
    )

    rng = np.random.default_rng(505)
    d = n_atoms * 3  # 72
    feeds = {
        **tr.weights,
        "coord": coord_t.numpy(),
        "src": src_np,
        "dst": dst_np,
        "w1": w1_t.numpy(),
        "w2": w2_t.numpy(),
        "w3": w3_t.numpy(),
        "e_ref": np.array(0.3, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }

    # Verify 4-hop support (|i - j| <= 4) -> 9 atom colors x 3 = 27 directions vs 72 full!
    plan = plan_hessian_coloring(prog_e, feeds, coord_input="coord", use_cache=False)
    np.testing.assert_array_equal(plan.support.adjacency, expected_4hop)
    assert plan.used_coloring is True
    assert plan.num_atom_colors == 9
    assert plan.num_colors == 27
    assert plan.full_directions == 72

    t_mat = rng.normal(0.0, 0.25, (d, d)).astype(np.float64)
    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_mat.T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_mat,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert np.isclose(res.loss, loss_full, rtol=1e-12, atol=1e-12)
    for nm in ("w1", "w2", "w3"):
        np.testing.assert_allclose(
            res.grads[nm], grads_full[nm], rtol=1e-12, atol=1e-12
        )


def test_zero_weights_and_numeric_cancellation_preserve_structural_support() -> None:
    """Zero numeric weights and cancelling terms still preserve full structural Hessian support."""
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    n_atoms = 16
    src, dst = _chain_edges(n_atoms)
    n_edges = int(src.shape[0])
    d = n_atoms * 3

    prog_e = _build_pure_ir_chain_energy(n_atoms, n_edges)
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )

    rng = np.random.default_rng(606)
    # All-zero parameter weights! Even though H(R; w=0) == 0 numerically right now,
    # d/dw ||H(R; w) - T||^2 is NONZERO at w=0 because dH/dw != 0 on the 2-hop support!
    feeds = {
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "w": np.zeros((n_atoms,), dtype=np.float64),
        "src": src,
        "dst": dst,
        "e_ref": np.array(0.5, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    t_mat = rng.normal(0.0, 0.4, (d, d)).astype(np.float64)

    plan = plan_hessian_coloring(prog_e, feeds, coord_input="coord", use_cache=False)
    expected_2hop = (
        np.abs(np.arange(n_atoms)[:, None] - np.arange(n_atoms)[None, :]) <= 2
    )
    np.testing.assert_array_equal(plan.support.adjacency, expected_2hop)

    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_mat.T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_mat,
        plan=plan,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    # Gradients wrt w at w=0 must be nonzero AND match full baseline exactly!
    assert float(np.linalg.norm(grads_full["w"])) > 1.0
    assert np.isclose(res.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12)

    # Also test cancelling terms E = sum_i (w1_i * tanh(s_i) - w2_i * tanh(s_i)) with w1 == w2.
    atom_i = Index("a", IndexSpace("N", "atom", n_atoms))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    edge_i = Index("e", IndexSpace("E", "pair", n_edges))
    c_nd = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    w1_nd = input_tensor(
        "w1", TensorSpec((atom_i,), "float64", role="input", differentiable=True)
    )
    w2_nd = input_tensor(
        "w2", TensorSpec((atom_i,), "float64", role="input", differentiable=True)
    )
    s_nd = input_tensor(
        "src", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    d_nd = input_tensor(
        "dst", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    dr = add(
        runtime_indexed_select(c_nd, ((0, d_nd),), edge_i),
        runtime_indexed_select(c_nd, ((0, s_nd),), edge_i),
        coefficients=(1, -1),
    )
    s_agg = runtime_indexed_scatter_add(
        reduce_sum(multiply(dr, dr), (1,)), ((0, d_nd),), (atom_i,)
    )
    act = tanh(s_agg)
    e_cancel = reduce_sum(
        add(multiply(w1_nd, act), multiply(w2_nd, act), coefficients=(1, -1)), (0,)
    )
    prog_cancel = Program({"energy": e_cancel})
    sup_cancel = infer_hessian_support(
        prog_cancel,
        {
            "coord": feeds["coord"],
            "w1": np.ones(n_atoms),
            "w2": np.ones(n_atoms),
            "src": src,
            "dst": dst,
        },
        coord_input="coord",
    )
    np.testing.assert_array_equal(sup_cancel.adjacency, expected_2hop)


def test_explicit_support_formats_coord_coloring_and_invalid_coloring_rejection() -> (
    None
):
    """Validate explicit support formats, coordinate-level coloring, and collision rejection."""
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    n_atoms = 10
    d = n_atoms * 3
    adj_atom = np.abs(np.arange(n_atoms)[:, None] - np.arange(n_atoms)[None, :]) <= 1

    # 1. All explicit support representations normalize to identical support.
    sup_dense = validate_explicit_hessian_support(adj_atom, (n_atoms, 3))
    rows, cols = np.nonzero(adj_atom)
    sup_pairs_tuple = validate_explicit_hessian_support((rows, cols), (n_atoms, 3))
    sup_pairs_list = validate_explicit_hessian_support(
        list(zip(rows.tolist(), cols.tolist(), strict=True)), (n_atoms, 3)
    )
    indptr = np.zeros(n_atoms + 1, dtype=np.int64)
    for r in range(n_atoms):
        indptr[r + 1] = indptr[r] + int(np.count_nonzero(adj_atom[r]))
    sup_csr = validate_explicit_hessian_support(
        {"indptr": indptr, "indices": cols}, (n_atoms, 3)
    )
    for sup in (sup_pairs_tuple, sup_pairs_list, sup_csr):
        np.testing.assert_array_equal(sup.adjacency, sup_dense.adjacency)
        assert sup.topology_signature == sup_dense.topology_signature

    # 2. Coordinate-level coloring on a diagonal decoupled potential:
    #    E = sum_{i, c} w_i * R_{i, c}^4 -> diagonal (D, D) Hessian -> ONLY 1 COLOR!
    atom_i = Index("a", IndexSpace("N", "atom", n_atoms))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    c_nd = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    w_nd = input_tensor(
        "w", TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True)
    )
    r2 = multiply(c_nd, c_nd)
    e_diag = reduce_sum(multiply(w_nd, multiply(r2, r2)), (0, 1))
    prog_diag = Program({"energy": e_diag})
    prog_ef = build_energy_force_program(
        prog_diag, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=2, dtype="float64"
    )

    plan_coord = plan_hessian_coloring(
        coord_shape=(n_atoms, 3),
        explicit_support=np.eye(d, dtype=np.bool_),
        granularity="coord",
        use_cache=False,
    )
    assert plan_coord.granularity == "coord"
    assert plan_coord.num_colors == 1
    assert plan_coord.compression_ratio == float(d)

    rng = np.random.default_rng(707)
    feeds = {
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "w": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "e_ref": np.array(0.2, dtype=np.float64),
        "f_ref": rng.normal(0.0, 0.2, (n_atoms, 3)).astype(np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    t_4d = rng.normal(0.0, 0.3, (n_atoms, 3, n_atoms, 3)).astype(np.float64)
    loss_full, grads_full, _ = accumulate_directional_training_gradients(
        prog_blk,
        active,
        feeds,
        directions=np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3),
        target_columns=t_4d.reshape(d, d).T.reshape(d, n_atoms, 3),
        coord_input="coord",
        block_size=2,
        dtype="float64",
    )
    res_coord = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_4d,
        plan=plan_coord,
        coord_input="coord",
        block_size=2,
        dtype="float64",
    )
    assert res_coord.num_colors == 1
    assert res_coord.n_blocks == 1
    assert np.isclose(res_coord.loss, loss_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_coord.grads["w"], grads_full["w"], rtol=1e-12, atol=1e-12
    )

    # 3. Invalid coloring MUST be rejected by verify_support_coloring!
    colors_ok, k_ok = color_column_intersection_graph(sup_dense, verify=True)
    assert k_ok == 3
    bad_colors = colors_ok.copy()
    # Force atoms 0 and 1 (both supported in row 0) to collide on the same color!
    bad_colors[1] = bad_colors[0]
    with pytest.raises(ValueError, match="coloring collision at row"):
        verify_support_coloring(sup_dense, bad_colors)

    bad_neg = colors_ok.copy()
    bad_neg[0] = -1
    with pytest.raises(ValueError, match="invalid color -1"):
        verify_support_coloring(sup_dense, bad_neg)

    # 4. Invalid explicit support structures are rejected cleanly.
    asym = np.zeros((n_atoms, n_atoms), dtype=np.bool_)
    asym[0, 1] = True
    with pytest.raises(ValueError, match="symmetric"):
        validate_explicit_hessian_support(asym, (n_atoms, 3), require_symmetric=True)
    with pytest.raises(ValueError, match="out of bounds"):
        validate_explicit_hessian_support(
            (np.array([0, 99]), np.array([1, 2])), (n_atoms, 3)
        )
    with pytest.raises(ValueError, match="monotonically"):
        validate_explicit_hessian_support(
            {
                "indptr": np.array([0, 2, 1] + [2] * (n_atoms - 2)),
                "indices": np.array([0, 1]),
            },
            (n_atoms, 3),
        )

    # 5. Direct pack_hessian_targets unit check: zero support -> 0 colors, full constant loss.
    zero_plan = plan_hessian_coloring(
        coord_shape=(4, 3),
        explicit_support=np.zeros((4, 4), dtype=np.bool_),
        use_cache=False,
    )
    assert zero_plan.used_coloring is True
    assert zero_plan.num_colors == 0
    t_small = rng.normal(0.0, 1.0, (12, 12)).astype(np.float64)
    packed_z, const_z = pack_hessian_targets(t_small, zero_plan, dtype="float64")
    assert packed_z.shape == (0, 4, 3)
    assert np.isclose(
        const_z, 0.5 * float(np.sum(t_small * t_small)), rtol=1e-13, atol=1e-13
    )


def test_no_compression_saving_fallback_and_torch_fx_chain_parity() -> None:
    """Verify automatic fallback when num_colors >= D and exact parity on FX-traced chain model."""
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx.backend import (
        build_batched_directional_training_program,
        build_energy_force_program,
        lower_fx_to_tensor_ir,
    )

    # 1. 5-atom chain: 2-hop adjacency is NOT all-True ((0, 4) is False!),
    #    yet row 2 sees all 5 columns -> 5 atom colors -> 15 == full_directions -> fallback!
    n_small = 5
    src_s, dst_s = _chain_edges(n_small)
    prog_s = _build_pure_ir_chain_energy(n_small, int(src_s.shape[0]))
    feeds_s = {
        "coord": np.zeros((n_small, 3), dtype=np.float64),
        "w": np.ones((n_small,), dtype=np.float64),
        "src": src_s,
        "dst": dst_s,
    }
    plan_s = plan_hessian_coloring(
        prog_s, feeds_s, coord_input="coord", use_cache=False
    )
    assert plan_s.support.eligible is True
    assert plan_s.support.adjacency[0, 4] is np.bool_(False)
    assert plan_s.used_coloring is False
    assert plan_s.fallback_reason == "no_compression_saving"
    assert plan_s.num_colors == n_small * 3

    # 2. End-to-end PyTorch FX-traced Issue #75 chain (n=16) vs exact PyTorch autograd Hessian!
    torch.manual_seed(750)
    n_atoms = 16
    d = n_atoms * 3
    src_np, dst_np = _chain_edges(n_atoms)
    src_t = torch.tensor(src_np, dtype=torch.int64)
    dst_t = torch.tensor(dst_np, dtype=torch.int64)
    coord_t = torch.randn(n_atoms, 3, dtype=torch.float64, requires_grad=True)
    w_t = torch.randn(n_atoms, dtype=torch.float64, requires_grad=True)

    def chain_energy(
        r: torch.Tensor, s_idx: torch.Tensor, d_idx: torch.Tensor, w_: torch.Tensor
    ) -> torch.Tensor:
        dr = r[d_idx] - r[s_idx]
        r2 = (dr * dr).sum(dim=-1)
        s = torch.zeros(n_atoms, dtype=r.dtype).index_add(0, d_idx, r2)
        return (w_ * (s * s)).sum()

    rng = np.random.default_rng(750)
    e_ref = torch.tensor(0.6, dtype=torch.float64)
    f_ref = torch.tensor(rng.normal(0.0, 0.2, (n_atoms, 3)), dtype=torch.float64)
    t_ref = torch.tensor(rng.normal(0.0, 0.3, (d, d)), dtype=torch.float64)

    e_pt = chain_energy(coord_t, src_t, dst_t, w_t)
    (g_pt,) = torch.autograd.grad(e_pt, coord_t, create_graph=True)
    basis = torch.eye(d, dtype=torch.float64).reshape(d, n_atoms, 3)
    loss_h_pt = torch.tensor(0.0, dtype=torch.float64)
    for j in range(d):
        (col_j,) = torch.autograd.grad(
            (g_pt * basis[j]).sum(), coord_t, create_graph=True
        )
        loss_h_pt = loss_h_pt + ((col_j.reshape(-1) - t_ref[:, j]) ** 2).sum()
    loss_pt = 0.5 * ((e_pt - e_ref) ** 2 + ((g_pt + f_ref) ** 2).sum() + loss_h_pt)
    (grad_w_pt,) = torch.autograd.grad(loss_pt, (w_t,))

    prog_raw, tr = lower_fx_to_tensor_ir(
        chain_energy,
        (coord_t.detach(), src_t, dst_t, w_t.detach()),
        input_names=("coord", "src", "dst", "w"),
        differentiable_inputs={"coord", "w"},
        default_float_dtype="float64",
    )
    prog_e = Program({"energy": prog_raw.outputs["out"]}, prog_raw.nodes)
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=4, dtype="float64"
    )
    feeds = {
        **tr.weights,
        "coord": coord_t.detach().numpy(),
        "src": src_np,
        "dst": dst_np,
        "w": w_t.detach().numpy(),
        "e_ref": e_ref.numpy(),
        "f_ref": f_ref.numpy(),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    res = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_ref.numpy(),
        energy_program=prog_e,
        coord_input="coord",
        block_size=4,
        dtype="float64",
        use_cache=False,
    )
    assert res.used_coloring is True
    assert res.num_colors == 15
    assert res.n_blocks == 4
    assert np.isclose(res.loss, float(loss_pt.item()), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res.grads["w"], grad_w_pt.detach().numpy(), rtol=1e-12, atol=1e-12
    )


def test_tensor_ir_op_whitelist_soundness_divide_einsum_segment_reshape() -> None:
    """Verify divide, bilinear einsum, runtime_segment_sum, and reshape preserve sound support."""
    from generative_compiler.tensor import (
        constant,
        divide,
        execute,
        reshape,
        runtime_segment_sum,
    )
    from generative_compiler.torch_fx.backend import (
        build_energy_force_program,
        build_hvp_program,
    )

    n_atoms = 10
    src, dst = _chain_edges(n_atoms)
    # Sort edges by dst so CSR offsets represent exact neighbor segments per atom!
    order = np.argsort(dst, kind="stable")
    src = src[order]
    dst = dst[order]
    offsets = np.zeros(n_atoms + 1, dtype=np.int64)
    for d_i in dst:
        offsets[int(d_i) + 1] += 1
    offsets = np.cumsum(offsets)
    n_edges = int(src.shape[0])

    atom_i = Index("a", IndexSpace("N", "atom", n_atoms))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    edge_i = Index("e", IndexSpace("E", "pair", n_edges))
    off_i = Index("o", IndexSpace("O", "batch", n_atoms + 1))
    one_i = Index("u", IndexSpace("U", "component", 1))

    coord = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    src_nd = input_tensor(
        "src", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    dst_nd = input_tensor(
        "dst", TensorSpec((edge_i,), "int64", role="input", differentiable=False)
    )
    off_nd = input_tensor(
        "offsets", TensorSpec((off_i,), "int64", role="input", differentiable=False)
    )
    one_c = constant([1] * n_atoms, TensorSpec((atom_i,), "float64", role="constant"))

    r_dst = runtime_indexed_select(coord, ((0, dst_nd),), edge_i)
    r_src = runtime_indexed_select(coord, ((0, src_nd),), edge_i)
    dr = add(r_dst, r_src, coefficients=(1, -1))
    # Bilinear einsum dot product on each edge:
    edge_r2 = einsum("ec,ec->e", dr, dr)
    # CSR runtime_segment_sum to atom neighborhoods:
    s = runtime_segment_sum(edge_r2, off_nd, 0, atom_i)
    # Nonlinear division 1 / (1 + s):
    inv_term = divide(one_c, add(one_c, s))
    # Reshape (N,) -> (N, 1) -> reduce:
    inv_2d = reshape(inv_term, (atom_i, one_i))
    energy = reduce_sum(inv_2d, (0, 1))
    prog_e = Program({"energy": energy})

    rng = np.random.default_rng(808)
    feeds = {
        "coord": rng.normal(0.0, 0.5, (n_atoms, 3)).astype(np.float64),
        "src": src,
        "dst": dst,
        "offsets": offsets,
    }
    sup = infer_hessian_support(prog_e, feeds, coord_input="coord")
    expected_2hop = (
        np.abs(np.arange(n_atoms)[:, None] - np.arange(n_atoms)[None, :]) <= 2
    )
    assert sup.eligible is True
    np.testing.assert_array_equal(sup.adjacency, expected_2hop)

    # Numerically compute full exact Hessian via HVP and verify ZERO entries outside inferred support!
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_hvp = build_hvp_program(prog_ef, coord_input="coord")
    d = n_atoms * 3
    h_full = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        v = np.zeros(d, dtype=np.float64)
        v[j] = 1.0
        out = execute(
            prog_hvp,
            {
                **feeds,
                "bar_energy": np.array(1.0, dtype=np.float64),
                "d_coord": v.reshape(n_atoms, 3),
            },
        ).outputs
        h_full[:, j] = np.asarray(out["d_grad_coord"]).reshape(-1)
    coord_mask = sup.to_coord_mask()
    assert float(np.max(np.abs(h_full[~coord_mask]))) == 0.0
    assert float(np.max(np.abs(h_full[coord_mask]))) > 1e-3


def test_review_regressions_support_validation_tuples_cache_zero_axes_and_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression tests covering all 5 adversarial review findings."""
    from generative_compiler.tensor import (
        HessianSupport,
        broadcast,
        gather,
        reshape,
        slice_tensor,
    )

    # --- Finding 1: HessianSupport shape/rank validation, symmetry, & non-None signature ---
    with pytest.raises(ValueError, match="adjacency must have shape"):
        HessianSupport(
            coord_shape=(4, 3),
            granularity="atom",
            adjacency=np.ones((3, 3), dtype=np.bool_),
        )
    with pytest.raises(ValueError, match="adjacency must have shape"):
        HessianSupport(
            coord_shape=(4, 3),
            granularity="atom",
            adjacency=np.ones((4,), dtype=np.bool_),
        )

    adj_a = np.eye(6, dtype=np.bool_)
    adj_b = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]) <= 1
    sup_a = HessianSupport(coord_shape=(6, 3), granularity="atom", adjacency=adj_a)
    sup_b = HessianSupport(coord_shape=(6, 3), granularity="atom", adjacency=adj_b)
    assert sup_a.topology_signature is not None
    assert sup_b.topology_signature is not None
    assert sup_a.topology_signature != sup_b.topology_signature

    cache_sig = HessianColoringCache()
    plan_a = plan_hessian_coloring(
        explicit_support=sup_a, coord_shape=(6, 3), cache=cache_sig
    )
    plan_b = plan_hessian_coloring(
        explicit_support=sup_b, coord_shape=(6, 3), cache=cache_sig
    )
    assert plan_a.cache_hit is False
    assert plan_b.cache_hit is False
    assert plan_a.num_colors != plan_b.num_colors

    # HessianSupport passed to validate_explicit_hessian_support enforces symmetry & canonical sig.
    asym_adj = np.zeros((6, 6), dtype=np.bool_)
    asym_adj[0, 1] = True
    sup_asym = HessianSupport(
        coord_shape=(6, 3), granularity="atom", adjacency=asym_adj
    )
    with pytest.raises(ValueError, match="symmetric"):
        validate_explicit_hessian_support(sup_asym, (6, 3), require_symmetric=True)
    sup_sym = validate_explicit_hessian_support(sup_asym, (6, 3), symmetrize=True)
    assert bool(sup_sym.adjacency[1, 0]) is True
    sup_lifted = validate_explicit_hessian_support(sup_a, (6, 3), granularity="coord")
    sup_direct_coord = validate_explicit_hessian_support(
        sup_a.to_coord_mask(), (6, 3), granularity="coord"
    )
    assert sup_lifted.topology_signature == sup_direct_coord.topology_signature

    # --- Finding 2: Unambiguous 2-tuple parsing (no untagged CSR; ((r0,c0),(r1,c1)) as pairs) ---
    indptr = np.array([0, 1, 2, 2, 2, 2, 2], dtype=np.int64)
    indices = np.array([1, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="CSR"):
        validate_explicit_hessian_support((indptr, indices), (6, 3))
    sup_tagged_csr = validate_explicit_hessian_support(("csr", indptr, indices), (6, 3))
    assert (
        bool(sup_tagged_csr.adjacency[0, 1]) is True
        and bool(sup_tagged_csr.adjacency[1, 0]) is True
    )

    # Tuple of 2 edge pairs ((0, 1), (2, 3)) must NOT be transposed to (0, 2) & (1, 3)!
    sup_two_pairs = validate_explicit_hessian_support(((0, 1), (2, 3)), (6, 3))
    assert bool(sup_two_pairs.adjacency[0, 1]) is True
    assert bool(sup_two_pairs.adjacency[2, 3]) is True
    assert bool(sup_two_pairs.adjacency[0, 2]) is False
    assert bool(sup_two_pairs.adjacency[1, 3]) is False

    # Pair of equal-length 1D ndarrays (rows, cols) still parses as (rows, cols).
    sup_arr_pair = validate_explicit_hessian_support(
        (np.array([0, 2], dtype=np.int64), np.array([1, 3], dtype=np.int64)), (6, 3)
    )
    np.testing.assert_array_equal(sup_arr_pair.adjacency, sup_two_pairs.adjacency)

    # --- Finding 3: Cache key includes max_tracked_cells & granularity; superset LRU & gran ---
    n_atoms = 16
    src, dst = _chain_edges(n_atoms)
    prog_e = _build_pure_ir_chain_energy(n_atoms, int(src.shape[0]))
    feeds = {
        "coord": np.zeros((n_atoms, 3), dtype=np.float64),
        "w": np.ones((n_atoms,), dtype=np.float64),
        "src": src,
        "dst": dst,
    }
    cache_inferred = HessianColoringCache()
    plan_tight_budget = plan_hessian_coloring(
        prog_e, feeds, coord_input="coord", max_tracked_cells=4, cache=cache_inferred
    )
    assert plan_tight_budget.used_coloring is False
    plan_normal_budget = plan_hessian_coloring(
        prog_e,
        feeds,
        coord_input="coord",
        max_tracked_cells=65536,
        cache=cache_inferred,
    )
    assert plan_normal_budget.cache_hit is False
    assert plan_normal_budget.used_coloring is True
    assert plan_normal_budget.granularity == "atom"

    # Inferred path honors granularity="coord" explicitly and caches separately.
    plan_inferred_coord = plan_hessian_coloring(
        prog_e, feeds, coord_input="coord", granularity="coord", cache=cache_inferred
    )
    assert plan_inferred_coord.cache_hit is False
    assert plan_inferred_coord.used_coloring is True
    assert plan_inferred_coord.granularity == "coord"
    assert plan_inferred_coord.support.granularity == "coord"
    assert plan_inferred_coord.num_colors == 15

    # find_covering_superset matches granularity and refreshes LRU recency on hit!
    lru_cache = HessianColoringCache(max_entries=2)
    adj_sup1 = np.abs(np.arange(12)[:, None] - np.arange(12)[None, :]) <= 2
    adj_sup2 = np.abs(np.arange(12)[:, None] - np.arange(12)[None, :]) <= 1
    p_sup1 = plan_hessian_coloring(
        coord_shape=(12, 3),
        explicit_support=adj_sup1,
        granularity="atom",
        cache=lru_cache,
    )
    adj_sup2_coord = np.kron(adj_sup2, np.ones((3, 3), dtype=np.bool_))
    _p_sup2 = plan_hessian_coloring(
        coord_shape=(12, 3),
        explicit_support=adj_sup2_coord,
        granularity="coord",
        cache=lru_cache,
    )
    assert lru_cache.size == 2
    # Searching for an atom-level subset hits p_sup1 (NOT _p_sup2 which is coord-level)
    # and moves p_sup1 to MRU, so inserting a 3rd entry evicts _p_sup2 rather than p_sup1!
    sub_atom = validate_explicit_hessian_support(
        np.eye(12, dtype=np.bool_), (12, 3), granularity="atom"
    )
    hit = lru_cache.find_covering_superset(sub_atom)
    assert hit is not None
    assert hit is p_sup1
    assert hit.granularity == "atom"
    # Inserting a 3rd distinct plan evicts LRU (_p_sup2), keeping p_sup1 in cache!
    _p_sup3 = plan_hessian_coloring(
        coord_shape=(12, 3),
        explicit_support=np.eye(36, dtype=np.bool_),
        granularity="coord",
        cache=lru_cache,
    )
    assert lru_cache.find_covering_superset(sub_atom) is p_sup1

    # --- Finding 4: Zero-extent reshape & partial reduce_sum, plus static gather budget ---
    atom_i = Index("a", IndexSpace("N", "atom", 6))
    xyz_i = Index("c", IndexSpace("C", "cartesian", 3))
    zero_i = Index("z", IndexSpace("Z", "batch", 0))
    c_nd = input_tensor(
        "coord",
        TensorSpec((atom_i, xyz_i), "float64", role="input", differentiable=True),
    )
    # Zero-extent slice -> reshape -> partial reduce_sum -> final scalar sum:
    empty_sl = slice_tensor(c_nd, ((0, 0), (0, 3)))
    empty_2d = reshape(empty_sl, (zero_i, xyz_i))
    # Broadcast empty along another tracked dim to exercise partial reduce_sum with n_kept == 0:
    empty_3d = broadcast(empty_2d, (zero_i, atom_i, xyz_i), (0, 2))
    empty_red = reduce_sum(empty_3d, (1, 2))
    e_zero = add(reduce_sum(empty_red, (0,)), reduce_sum(multiply(c_nd, c_nd), (0, 1)))
    prog_zero = Program({"energy": e_zero})
    sup_zero = infer_hessian_support(
        prog_zero, {"coord": np.zeros((6, 3), dtype=np.float64)}, coord_input="coord"
    )
    assert sup_zero.eligible is True
    np.testing.assert_array_equal(sup_zero.adjacency, np.eye(6, dtype=np.bool_))

    # Static gather enforces max_tracked_cells budget!
    big_gather = gather(c_nd, 0, tuple(i % 6 for i in range(20)))
    prog_gather = Program(
        {"energy": reduce_sum(multiply(big_gather, big_gather), (0, 1))}
    )
    sup_gather_fb = infer_hessian_support(
        prog_gather,
        {"coord": np.zeros((6, 3), dtype=np.float64)},
        coord_input="coord",
        max_tracked_cells=10,
    )
    assert sup_gather_fb.eligible is False
    assert sup_gather_fb.fallback_reason == "gather_cell_budget_exceeded"

    # --- Finding 5: target_layout validation & int64 feed dtype / eval-error handling ---
    with pytest.raises(ValueError, match="unsupported target_layout"):
        pack_hessian_targets(
            np.zeros((18, 18), dtype=np.float64),
            plan_a,
            target_layout=cast("Any", "bogus"),
        )

    # Non-integer float feed for int64 index input must raise ValueError (never silently truncate!).
    with pytest.raises(ValueError, match="requires integer dtype"):
        infer_hessian_support(
            prog_e,
            {**feeds, "src": src.astype(np.float64) + 0.5},
            coord_input="coord",
        )

    # Derived int64 subgraph that raises ValueError in _eval_ir_node falls back safely to dense.
    import generative_compiler.tensor.hessian_coloring as hc_mod

    e4_i = Index("e", IndexSpace("E", "pair", 4))
    idx_tbl = input_tensor(
        "idx_tbl", TensorSpec((atom_i,), "int64", role="input", differentiable=False)
    )
    derived_idx = reshape(slice_tensor(idx_tbl, ((0, 4),)), (e4_i,))
    picked = runtime_indexed_select(c_nd, ((0, derived_idx),), e4_i)
    prog_derived = Program({"energy": reduce_sum(multiply(picked, picked), (0, 1))})
    derived_feeds = {
        "coord": np.zeros((6, 3), dtype=np.float64),
        "idx_tbl": np.arange(6, dtype=np.int64),
    }
    # Normal derived int64 evaluation succeeds and picks atoms 0..3.
    sup_derived_ok = infer_hessian_support(
        prog_derived, derived_feeds, coord_input="coord"
    )
    assert sup_derived_ok.eligible is True
    expected_ok = np.diag([True, True, True, True, False, False])
    np.testing.assert_array_equal(sup_derived_ok.adjacency, expected_ok)

    # Simulated ValueError inside _eval_ir_node triggers conservative dense fallback!
    def _boom(*_args: object, **_kwargs: object) -> np.ndarray:
        raise ValueError("simulated int64 eval error")

    monkeypatch.setattr(hc_mod, "_eval_ir_node", _boom)
    sup_bad_idx = infer_hessian_support(
        prog_derived, derived_feeds, coord_input="coord"
    )
    assert sup_bad_idx.eligible is False
    assert sup_bad_idx.fallback_reason == "index_eval_error:slice"
