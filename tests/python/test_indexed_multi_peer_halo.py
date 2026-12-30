"""Tests for indexed multi-peer halo descriptors, forward/adjoint VJP parity,
split-phase overlap lowering & DAG scheduling, and async vs blocking transports.
"""

from __future__ import annotations

import copy
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common import indexed_halo as ih
from generative_compiler.common import spmd, spmd_lowering
from generative_compiler.common.indexed_halo import (
    INDEXED_HALO_SCHEMA,
    AsyncIndexedHaloTransport,
    BlockingIndexedHaloTransport,
    IndexedHaloExchangeDescriptor,
    IndexedHaloLayerCallbacks,
    IndexedHaloTopologyCache,
    PeerExchangeSlice,
    RankHaloPlan,
    RankRowPartition,
    assemble_global_rows,
    execute_indexed_halo_layers,
    lower_indexed_halo_program,
    partition_owned_rows,
    scatter_global_rows,
    simulate_indexed_halo_adjoint,
    simulate_indexed_halo_forward,
    verify_indexed_halo_lowered_program,
)
from generative_compiler.common.program_arena import verify_program_arena
from generative_compiler.tensor.cuda_dag_schedule import DagOp, DagSchedule

if TYPE_CHECKING:
    from collections.abc import Sequence


def _motivating_three_rank_descriptor() -> IndexedHaloExchangeDescriptor:
    """Issue #81 motivating 3-rank acceptance fixture.

    - Rank 0 owns [0, 1], requests remote [2, 4]
    - Rank 1 owns [2, 3], requests remote [4]
    - Rank 2 owns [4, 5], requests [] (send-only)
    """
    return IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 1), (2, 3), (4, 5)),
        ghost_requests_by_rank=((2, 4), (4,), ()),
        feature_shape=(),
        dtype="float64",
    )


def test_three_rank_motivating_fixture_forward_adjoint_and_dot_identity() -> None:
    """Verify exact 3-rank forward gather, reverse scatter-add accumulation, and <Gx, g> == <x, G^T g> == 136."""
    # Re-exports from common.spmd and common.spmd_lowering must expose the same symbols.
    assert spmd.IndexedHaloExchangeDescriptor is IndexedHaloExchangeDescriptor
    assert spmd_lowering.IndexedHaloExchangeDescriptor is IndexedHaloExchangeDescriptor
    assert spmd_lowering.simulate_indexed_halo_forward is simulate_indexed_halo_forward
    assert spmd_lowering.simulate_indexed_halo_adjoint is simulate_indexed_halo_adjoint
    assert spmd.lower_indexed_halo_program is lower_indexed_halo_program

    desc = _motivating_three_rank_descriptor()
    assert desc.schema == INDEXED_HALO_SCHEMA
    assert desc.num_ranks == 3
    assert desc.num_global_rows == 6
    assert desc.rank_plan(0).recv_peers == (1, 2)
    assert desc.rank_plan(0).send_peers == ()
    assert desc.rank_plan(1).send_peers == (0,)
    assert desc.rank_plan(1).recv_peers == (2,)
    assert desc.rank_plan(2).send_peers == (0, 1)
    assert desc.rank_plan(2).recv_peers == ()
    assert desc.rank_plan(2).total_recv_rows == 0
    assert desc.total_bytes_exchanged == 3 * 8

    x_global = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float64)
    owned = scatter_global_rows(desc, x_global)
    ghosts = simulate_indexed_halo_forward(desc, owned)

    np.testing.assert_array_equal(ghosts[0], np.array([12.0, 14.0]))
    np.testing.assert_array_equal(ghosts[1], np.array([14.0]))
    np.testing.assert_array_equal(ghosts[2], np.array([], dtype=np.float64))
    assert ghosts[2].shape == (0,)

    # Adjoint scatter-add: row 4 receives contributions from BOTH rank 0 (3) and rank 1 (5) -> 8!
    ghost_adjoints = (
        np.array([2.0, 3.0], dtype=np.float64),
        np.array([5.0], dtype=np.float64),
        np.array([], dtype=np.float64),
    )
    owner_adjoints = simulate_indexed_halo_adjoint(desc, ghost_adjoints)
    global_grad = assemble_global_rows(desc, owner_adjoints)
    np.testing.assert_array_equal(global_grad, np.array([0.0, 0.0, 2.0, 0.0, 8.0, 0.0]))

    # Exact dot-product adjoint identity: <gather(x), g> == <x, gather^T(g)> == 136!
    lhs = sum(
        float(np.dot(gx, g)) for gx, g in zip(ghosts, ghost_adjoints, strict=True)
    )
    rhs = float(np.dot(x_global, global_grad))
    assert lhs == pytest.approx(136.0, rel=0.0, abs=0.0)
    assert rhs == pytest.approx(136.0, rel=0.0, abs=0.0)

    # Existing local owner adjoints MUST be preserved and accumulated (never overwritten or mutated).
    local_seeds = (
        np.array([1.0, 2.0], dtype=np.float64),
        np.array([3.0, 4.0], dtype=np.float64),
        np.array([5.0, 6.0], dtype=np.float64),
    )
    seeds_snapshot = tuple(arr.copy() for arr in local_seeds)
    accumulated = simulate_indexed_halo_adjoint(
        desc, ghost_adjoints, local_owner_adjoints_by_rank=local_seeds
    )
    np.testing.assert_array_equal(
        assemble_global_rows(desc, accumulated),
        np.array([1.0, 2.0, 5.0, 4.0, 13.0, 6.0]),
    )
    for orig, snap in zip(local_seeds, seeds_snapshot, strict=True):
        np.testing.assert_array_equal(orig, snap)


def test_descriptor_schema_validation_and_fail_closed_contracts() -> None:
    """Validate strict schema round-trip, peer agreement, bounds, duplicates, self-requests, and periodic ghosts."""
    desc = _motivating_three_rank_descriptor()
    payload = copy.deepcopy(desc.to_payload())
    replayed = IndexedHaloExchangeDescriptor.from_payload(payload)
    assert replayed == desc
    assert replayed.topology_id == desc.topology_id

    # Detached payload mutation must not affect original descriptor.
    payload["ranks"][0]["ghost_rows"] = [3, 4]
    assert desc.rank_plan(0).ghost_rows == (2, 4)

    # Tampered schema / extra keys rejected.
    bad_schema = copy.deepcopy(desc.to_payload())
    bad_schema["schema"] = "generative_compiler.spmd.indexed_halo.v999"
    with pytest.raises(ValueError, match="schema"):
        IndexedHaloExchangeDescriptor.from_payload(bad_schema)

    bad_fields = copy.deepcopy(desc.to_payload())
    bad_fields["extra"] = 1
    with pytest.raises(ValueError, match="fields"):
        IndexedHaloExchangeDescriptor.from_payload(bad_fields)

    # Peer send/recv disagreement across ranks must fail closed.
    bad_peer = copy.deepcopy(desc.to_payload())
    # Rank 1 sends row 3 instead of row 2 to rank 0, while rank 0 still expects row 2.
    bad_peer["ranks"][1]["sends"][0]["global_rows"] = [3]
    bad_peer["ranks"][1]["sends"][0]["local_indices"] = [1]
    with pytest.raises(ValueError, match="disagreement"):
        IndexedHaloExchangeDescriptor.from_payload(bad_peer)

    # Duplicate owned row (intra-rank and inter-rank) rejected.
    with pytest.raises(ValueError, match="duplicate owner"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0, 0), (1,)), ((), ())
        )
    with pytest.raises(ValueError, match="duplicate owner"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0, 1), (1, 2)), ((), ())
        )

    # Incomplete ownership partition rejected.
    with pytest.raises(ValueError, match="partition"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0, 2), (3,)), ((), ()), num_global_rows=4
        )

    # Row out of bounds rejected.
    with pytest.raises(ValueError, match="out of bounds"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0, 1), (2, 3)), ((9,), ())
        )

    # Self-request rejected.
    with pytest.raises(ValueError, match="locally owned row"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0, 1), (2, 3)), ((0, 2), ())
        )

    # Self-peer slice rejected on direct construction.
    with pytest.raises(ValueError, match="self-peer"):
        IndexedHaloExchangeDescriptor(
            num_ranks=2,
            num_global_rows=2,
            feature_shape=(),
            dtype="float64",
            itemsize=8,
            ranks=(
                RankHaloPlan(
                    rank=0,
                    owned_rows=(0,),
                    ghost_rows=(),
                    sends=(PeerExchangeSlice(0, (0,), (0,), 0, 1, 8),),
                    recvs=(),
                    total_send_rows=1,
                    total_recv_rows=0,
                    send_bytes=8,
                    recv_bytes=0,
                ),
                RankHaloPlan(1, (1,), (), (), (), 0, 0, 0, 0),
            ),
        )

    # Feature layout errors rejected.
    with pytest.raises(ValueError, match="unsupported indexed halo dtype"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0,), (1,)), ((), ()), dtype="float128"
        )
    with pytest.raises(ValueError, match="feature_shape"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            ((0,), (1,)), ((), ()), feature_shape=(0, 3)
        )

    # Repeated periodic ghosts: supported by default with unbuffered scatter-add; rejected if disallowed.
    periodic_desc = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 1), (2, 3)),
        ghost_requests_by_rank=((2, 3, 2), (0, 0)),
        feature_shape=(2,),
        dtype="float64",
        allow_repeated_ghosts=True,
    )
    assert periodic_desc.has_repeated_ghosts
    x_p = np.arange(8, dtype=np.float64).reshape(4, 2)
    g_p = simulate_indexed_halo_forward(
        periodic_desc, scatter_global_rows(periodic_desc, x_p)
    )
    np.testing.assert_array_equal(
        g_p[0], np.array([[4.0, 5.0], [6.0, 7.0], [4.0, 5.0]])
    )
    np.testing.assert_array_equal(g_p[1], np.array([[0.0, 1.0], [0.0, 1.0]]))

    adj_in = (
        np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]], dtype=np.float64),
        np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64),
    )
    adj_out = assemble_global_rows(
        periodic_desc, simulate_indexed_halo_adjoint(periodic_desc, adj_in)
    )
    # Row 0 gets [5, 6] + [7, 8] = [12, 14]; row 2 gets [1, 2] + [10, 20] = [11, 22]!
    np.testing.assert_array_equal(
        adj_out,
        np.array([[12.0, 14.0], [0.0, 0.0], [11.0, 22.0], [3.0, 4.0]]),
    )
    with pytest.raises(ValueError, match="repeated ghost"):
        IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
            owner_rows_by_rank=((0, 1), (2, 3)),
            ghost_requests_by_rank=((2, 3, 2), ()),
            allow_repeated_ghosts=False,
        )

    # Zero-count / isolated / empty-owned ranks work cleanly.
    empty_rank_desc = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 1), (), (2,)),
        ghost_requests_by_rank=((2,), (), ()),
        feature_shape=(3,),
        dtype="float32",
    )
    x_e = np.arange(9, dtype=np.float32).reshape(3, 3)
    g_e = simulate_indexed_halo_forward(
        empty_rank_desc, scatter_global_rows(empty_rank_desc, x_e)
    )
    assert g_e[0].shape == (1, 3) and g_e[1].shape == (0, 3) and g_e[2].shape == (0, 3)
    np.testing.assert_array_equal(g_e[0], x_e[[2]])


def test_topology_id_changes_at_fixed_counts_and_triggers_rebuild() -> None:
    """Changing a peer row index at identical per-peer counts must change topology_id and trigger rebuild."""
    desc_a = _motivating_three_rank_descriptor()
    # Rank 0 switches request from [2, 4] -> [3, 4]: EVERY per-peer send/recv count is unchanged!
    desc_b = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 1), (2, 3), (4, 5)),
        ghost_requests_by_rank=((3, 4), (4,), ()),
        feature_shape=(),
        dtype="float64",
    )
    for r in range(3):
        assert (
            desc_a.rank_plan(r).total_send_rows == desc_b.rank_plan(r).total_send_rows
        )
        assert (
            desc_a.rank_plan(r).total_recv_rows == desc_b.rank_plan(r).total_recv_rows
        )
        assert [(s.peer_rank, s.count) for s in desc_a.rank_plan(r).sends] == [
            (s.peer_rank, s.count) for s in desc_b.rank_plan(r).sends
        ]
        assert [(rc.peer_rank, rc.count) for rc in desc_a.rank_plan(r).recvs] == [
            (rc.peer_rank, rc.count) for rc in desc_b.rank_plan(r).recvs
        ]
    assert desc_a.total_bytes_exchanged == desc_b.total_bytes_exchanged
    assert desc_a.topology_id != desc_b.topology_id
    assert desc_b.needs_rebuild(desc_a.topology_id)
    assert not desc_a.needs_rebuild(desc_a.topology_id)

    cache: IndexedHaloTopologyCache[ih.LoweredIndexedHaloProgram] = (
        IndexedHaloTopologyCache()
    )
    plan_a1 = cache.get_or_build(
        desc_a, lambda d: lower_indexed_halo_program(d, rank=0)
    )
    plan_a2 = cache.get_or_build(
        desc_a, lambda d: lower_indexed_halo_program(d, rank=0)
    )
    plan_b = cache.get_or_build(desc_b, lambda d: lower_indexed_halo_program(d, rank=0))
    plan_b2 = cache.get_or_build(
        desc_b, lambda d: lower_indexed_halo_program(d, rank=0)
    )

    assert plan_a1 is plan_a2
    assert plan_b is plan_b2
    assert plan_a1.identity != plan_b.identity
    assert cache.builds == 2
    assert cache.hits == 2

    # Confirm updated exchange actually delivers row 3 (value 13) instead of row 2 (value 12).
    x_global = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float64)
    ghosts_b = simulate_indexed_halo_forward(
        desc_b, scatter_global_rows(desc_b, x_global)
    )
    np.testing.assert_array_equal(ghosts_b[0], np.array([13.0, 14.0]))


def test_unequal_shard_widths_and_noncontiguous_multidim_features() -> None:
    """Verify unequal shard counts, non-contiguous row maps, and 2D features satisfy adjoint identity."""
    desc = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 3, 6, 8), (1, 4, 7), (2, 5)),
        ghost_requests_by_rank=((1, 5, 7, 1), (0, 2, 8), (3, 6, 4)),
        feature_shape=(2, 3),
        dtype="float64",
    )
    rng = np.random.default_rng(2026)
    x_global = rng.normal(size=(9, 2, 3))
    owned = scatter_global_rows(desc, x_global)
    ghosts = simulate_indexed_halo_forward(desc, owned)

    for r in range(3):
        expected = x_global[list(desc.rank_plan(r).ghost_rows)]
        np.testing.assert_array_equal(ghosts[r], expected)

    ghost_grads = tuple(rng.normal(size=g.shape) for g in ghosts)
    owner_grads = simulate_indexed_halo_adjoint(desc, ghost_grads)
    global_grad = assemble_global_rows(desc, owner_grads)

    lhs = sum(float(np.sum(gx * g)) for gx, g in zip(ghosts, ghost_grads, strict=True))
    rhs = float(np.sum(x_global * global_grad))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)


def test_two_layer_message_passing_graph_forward_and_full_vjp_parity() -> None:
    """Verify 2-layer message-passing graph (forward + full VJP + periodic ghosts) vs exact 1-rank reference."""
    # Unequal 3-rank partition over 9 graph nodes:
    # Rank 0 owns [0, 1, 2, 3] (nodes 0, 2 are interior; nodes 1, 3 are boundary)
    # Rank 1 owns [4, 5, 6]    (node 5 is interior; nodes 4, 6 are boundary)
    # Rank 2 owns [7, 8]       (node 7 is interior; node 8 is boundary)
    owner_rows = ((0, 1, 2, 3), (4, 5, 6), (7, 8))
    n_nodes, d = 9, 3

    # Directed edges (src -> dst, w1, w2), including:
    # - pure local interior edges
    # - cross-rank multi-peer edges
    # - repeated periodic ghost edges: node 1 receives TWO distinct periodic images from node 7!
    edges: tuple[tuple[int, int, float, float], ...] = (
        # Local edges on rank 0
        (0, 0, 0.4, -0.2),
        (1, 0, 0.3, 0.5),
        (0, 2, -0.6, 0.7),
        (2, 1, 0.25, -0.35),
        (3, 3, 0.5, 0.1),
        # Cross-rank + repeated periodic edges into rank 0 (from rank 1 & rank 2)
        (4, 1, 0.8, -0.4),
        (7, 1, 0.55, 0.2),  # periodic image #1 of node 7 -> node 1
        (7, 1, -0.15, 0.9),  # periodic image #2 of node 7 -> node 1
        (6, 3, 0.7, -0.5),
        (8, 3, -0.3, 0.6),
        # Local edges on rank 1
        (4, 5, 0.6, 0.3),
        (6, 5, -0.2, 0.4),
        (5, 4, 0.35, -0.25),
        # Cross-rank edges into rank 1 (from rank 0 & rank 2)
        (2, 4, 0.9, -0.1),
        (7, 4, 0.45, 0.8),
        (0, 6, -0.5, 0.25),
        (8, 6, 0.3, -0.6),
        # Local edges on rank 2
        (8, 7, 0.5, -0.3),
        (7, 8, -0.4, 0.7),
        # Cross-rank edge into rank 2 (from rank 0)
        (3, 8, 0.65, 0.45),
    )

    owner_of = {
        g: (r, i) for r, rows in enumerate(owner_rows) for i, g in enumerate(rows)
    }
    # Build per-rank ghost request lists (preserving repeated periodic edges explicitly!)
    # and per-rank local vs ghost edge lists.
    ghost_requests_lists: list[list[int]] = [[] for _ in range(3)]
    local_edges_by_rank: list[list[tuple[int, int, float, float]]] = [
        [] for _ in range(3)
    ]
    ghost_edges_by_rank: list[list[tuple[int, int, float, float]]] = [
        [] for _ in range(3)
    ]
    boundary_rows_by_rank: list[set[int]] = [set() for _ in range(3)]

    for src, dst, w1, w2 in edges:
        dst_rank, dst_loc = owner_of[dst]
        src_rank, src_loc = owner_of[src]
        if src_rank == dst_rank:
            local_edges_by_rank[dst_rank].append((src_loc, dst_loc, w1, w2))
        else:
            ghost_slot = len(ghost_requests_lists[dst_rank])
            ghost_requests_lists[dst_rank].append(src)
            ghost_edges_by_rank[dst_rank].append((ghost_slot, dst_loc, w1, w2))
            boundary_rows_by_rank[dst_rank].add(dst_loc)

    desc = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=owner_rows,
        ghost_requests_by_rank=tuple(tuple(g) for g in ghost_requests_lists),
        feature_shape=(d,),
        dtype="float64",
        allow_repeated_ghosts=True,
    )
    assert desc.has_repeated_ghosts
    partitions = tuple(
        partition_owned_rows(len(owner_rows[r]), boundary_rows_by_rank[r], rank=r)
        for r in range(3)
    )
    # Confirm every rank has BOTH non-empty interior and non-empty boundary rows.
    for part in partitions:
        assert len(part.interior_local_rows) > 0
        assert len(part.boundary_local_rows) > 0

    rng = np.random.default_rng(777)
    x0 = rng.normal(size=(n_nodes, d))
    w1_self = rng.normal(scale=0.5, size=(d, d))
    w1_msg = rng.normal(scale=0.5, size=(d, d))
    b1 = rng.normal(scale=0.2, size=(d,))
    w2_self = rng.normal(scale=0.5, size=(d, d))
    w2_msg = rng.normal(scale=0.5, size=(d, d))
    b2 = rng.normal(scale=0.2, size=(d,))
    loss_weights = rng.normal(size=(n_nodes, d))

    # --- Exact 1-rank reference (forward + full analytical VJP) ---
    def _ref_forward(
        x: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        m1 = np.zeros_like(x)
        for src, dst, w1, _ in edges:
            m1[dst] += w1 * x[src]
        z1 = x @ w1_self + m1 @ w1_msg + b1
        h1 = np.tanh(z1)
        m2 = np.zeros_like(h1)
        for src, dst, _, w2 in edges:
            m2[dst] += w2 * h1[src]
        h2 = h1 @ w2_self + m2 @ w2_msg + b2
        loss = 0.5 * float(np.sum((h2 * loss_weights) ** 2))
        return m1, h1, m2, h2, loss

    m1_ref, h1_ref, m2_ref, h2_ref, loss_ref = _ref_forward(x0)

    # Analytical 1-rank VJP:
    dh2_ref = h2_ref * (loss_weights**2)
    dw2_self_ref = h1_ref.T @ dh2_ref
    dw2_msg_ref = m2_ref.T @ dh2_ref
    dm2_ref = dh2_ref @ w2_msg.T
    dh1_ref = dh2_ref @ w2_self.T
    for src, dst, _, w2 in edges:
        dh1_ref[src] += w2 * dm2_ref[dst]

    dz1_ref = dh1_ref * (1.0 - h1_ref**2)
    dw1_self_ref = x0.T @ dz1_ref
    dw1_msg_ref = m1_ref.T @ dz1_ref
    dm1_ref = dz1_ref @ w1_msg.T
    dx_ref = dz1_ref @ w1_self.T
    for src, dst, w1, _ in edges:
        dx_ref[src] += w1 * dm1_ref[dst]

    # Cross-check 1-rank analytical VJP against central finite differences!
    eps = 1e-6
    fd_dx = np.zeros_like(x0)
    for idx in np.ndindex(x0.shape):
        x_p = x0.copy()
        x_m = x0.copy()
        x_p[idx] += eps
        x_m[idx] -= eps
        fd_dx[idx] = (_ref_forward(x_p)[4] - _ref_forward(x_m)[4]) / (2.0 * eps)
    np.testing.assert_allclose(dx_ref, fd_dx, rtol=1e-7, atol=1e-7)

    # --- Multi-rank distributed forward (split-phase) + full distributed VJP ---
    def _make_layer_callbacks(
        w_idx: int,
        w_self: np.ndarray,
        w_msg: np.ndarray,
        bias: np.ndarray,
        apply_tanh: bool,
        msg_cache: list[np.ndarray],
    ) -> IndexedHaloLayerCallbacks:
        def _interior(
            r: int, owned_in: np.ndarray, part: RankRowPartition
        ) -> np.ndarray:
            int_map = {loc: k for k, loc in enumerate(part.interior_local_rows)}
            m_int = np.zeros((len(part.interior_local_rows), d), dtype=np.float64)
            for src_loc, dst_loc, w1, w2 in local_edges_by_rank[r]:
                if dst_loc in int_map:
                    w = w1 if w_idx == 1 else w2
                    m_int[int_map[dst_loc]] += w * owned_in[src_loc]
            msg_cache[r][list(part.interior_local_rows)] = m_int
            z = owned_in[list(part.interior_local_rows)] @ w_self + m_int @ w_msg + bias
            return np.tanh(z) if apply_tanh else z

        def _boundary(
            r: int, owned_in: np.ndarray, ghosts: np.ndarray, part: RankRowPartition
        ) -> np.ndarray:
            bnd_map = {loc: k for k, loc in enumerate(part.boundary_local_rows)}
            m_bnd = np.zeros((len(part.boundary_local_rows), d), dtype=np.float64)
            for src_loc, dst_loc, w1, w2 in local_edges_by_rank[r]:
                if dst_loc in bnd_map:
                    w = w1 if w_idx == 1 else w2
                    m_bnd[bnd_map[dst_loc]] += w * owned_in[src_loc]
            for ghost_slot, dst_loc, w1, w2 in ghost_edges_by_rank[r]:
                w = w1 if w_idx == 1 else w2
                m_bnd[bnd_map[dst_loc]] += w * ghosts[ghost_slot]
            msg_cache[r][list(part.boundary_local_rows)] = m_bnd
            z = owned_in[list(part.boundary_local_rows)] @ w_self + m_bnd @ w_msg + bias
            return np.tanh(z) if apply_tanh else z

        return IndexedHaloLayerCallbacks(interior_fn=_interior, boundary_fn=_boundary)

    transports = [
        ("blocking", BlockingIndexedHaloTransport(), False),
        (
            "async_delayed",
            AsyncIndexedHaloTransport(
                peer_latencies_s={(2, 0): 0.005, (1, 0): 0.002, (0, 2): 0.004}
            ),
            True,
        ),
    ]
    x_owned = scatter_global_rows(desc, x0)
    lw_owned = scatter_global_rows(desc, loss_weights)

    for _label, transport, use_overlap in transports:
        try:
            m1_owned = [np.zeros_like(arr) for arr in x_owned]
            m2_owned = [np.zeros_like(arr) for arr in x_owned]
            cb1 = _make_layer_callbacks(1, w1_self, w1_msg, b1, True, m1_owned)
            cb2 = _make_layer_callbacks(2, w2_self, w2_msg, b2, False, m2_owned)

            # Layer 1 forward
            h1_owned, _ = execute_indexed_halo_layers(
                (desc,),
                (partitions,),
                (cb1,),
                x_owned,
                transport=transport,
                overlap=use_overlap,
            )
            # Layer 2 forward
            h2_owned, _ = execute_indexed_halo_layers(
                (desc,),
                (partitions,),
                (cb2,),
                h1_owned,
                transport=transport,
                overlap=use_overlap,
            )

            h1_dist = assemble_global_rows(desc, h1_owned)
            h2_dist = assemble_global_rows(desc, h2_owned)
            loss_dist = 0.5 * sum(
                float(np.sum((h2_owned[r] * lw_owned[r]) ** 2)) for r in range(3)
            )
            np.testing.assert_allclose(h1_dist, h1_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(h2_dist, h2_ref, rtol=1e-13, atol=1e-13)
            assert loss_dist == pytest.approx(loss_ref, rel=1e-13, abs=1e-13)

            # Distributed Backward Layer 2: local owner grads + remote ghost adjoint scatter-add!
            dh2_owned = tuple(h2_owned[r] * (lw_owned[r] ** 2) for r in range(3))
            dw2_self_dist = sum(h1_owned[r].T @ dh2_owned[r] for r in range(3))
            dw2_msg_dist = sum(m2_owned[r].T @ dh2_owned[r] for r in range(3))
            dm2_owned = tuple(dh2_owned[r] @ w2_msg.T for r in range(3))

            dh1_local = []
            dh1_ghost = []
            for r in range(3):
                loc_g = dh2_owned[r] @ w2_self.T
                for src_loc, dst_loc, _, w2 in local_edges_by_rank[r]:
                    loc_g[src_loc] += w2 * dm2_owned[r][dst_loc]
                gh_g = np.zeros((desc.rank_plan(r).ghost_count, d), dtype=np.float64)
                for ghost_slot, dst_loc, _, w2 in ghost_edges_by_rank[r]:
                    gh_g[ghost_slot] += w2 * dm2_owned[r][dst_loc]
                dh1_local.append(loc_g)
                dh1_ghost.append(gh_g)

            dh1_owned = simulate_indexed_halo_adjoint(
                desc,
                dh1_ghost,
                local_owner_adjoints_by_rank=dh1_local,
                transport=transport,
                layer_id=1,
            )

            # Distributed Backward Layer 1: local owner grads + remote ghost adjoint scatter-add!
            dz1_owned = tuple(dh1_owned[r] * (1.0 - h1_owned[r] ** 2) for r in range(3))
            dw1_self_dist = sum(x_owned[r].T @ dz1_owned[r] for r in range(3))
            dw1_msg_dist = sum(m1_owned[r].T @ dz1_owned[r] for r in range(3))
            dm1_owned = tuple(dz1_owned[r] @ w1_msg.T for r in range(3))

            dx_local = []
            dx_ghost = []
            for r in range(3):
                loc_g = dz1_owned[r] @ w1_self.T
                for src_loc, dst_loc, w1, _ in local_edges_by_rank[r]:
                    loc_g[src_loc] += w1 * dm1_owned[r][dst_loc]
                gh_g = np.zeros((desc.rank_plan(r).ghost_count, d), dtype=np.float64)
                for ghost_slot, dst_loc, w1, _ in ghost_edges_by_rank[r]:
                    gh_g[ghost_slot] += w1 * dm1_owned[r][dst_loc]
                dx_local.append(loc_g)
                dx_ghost.append(gh_g)

            dx_owned = simulate_indexed_halo_adjoint(
                desc,
                dx_ghost,
                local_owner_adjoints_by_rank=dx_local,
                transport=transport,
                layer_id=0,
            )

            dx_dist = assemble_global_rows(desc, dx_owned)
            np.testing.assert_allclose(dx_dist, dx_ref, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                dw2_self_dist, dw2_self_ref, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                dw2_msg_dist, dw2_msg_ref, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                dw1_self_dist, dw1_self_ref, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                dw1_msg_dist, dw1_msg_ref, rtol=1e-12, atol=1e-12
            )
        finally:
            if isinstance(transport, AsyncIndexedHaloTransport):
                transport.close()


def test_split_phase_overlap_lowering_buffer_lifetimes_arena_and_dag_schedule() -> None:
    """Verify split-phase ProgramIR lowering, arena buffer lifetime safety, and multi-lane DAG scheduling."""
    desc = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 1, 2, 3), (4, 5, 6), (7, 8)),
        ghost_requests_by_rank=((4, 7), (7,), ()),
        feature_shape=(4,),
        dtype="float64",
    )
    fwd_parts = (
        partition_owned_rows(4, (2, 3), rank=0),
        partition_owned_rows(3, (2,), rank=1),
        partition_owned_rows(2, (), rank=2),  # send-only rank with 0 ghost rows!
    )
    # In adjoint mode, exported owned rows receive incoming remote ghost adjoints
    # and must belong to boundary_local_rows:
    # - Rank 0 exports none ()
    # - Rank 1 exports global row 4 (local index 0) to Rank 0
    # - Rank 2 exports global row 7 (local index 0) to Ranks 0 and 1
    adj_parts = (
        partition_owned_rows(4, (), rank=0),
        partition_owned_rows(3, (0,), rank=1),
        partition_owned_rows(2, (0,), rank=2),
    )

    for rank in range(3):
        for direction, parts in (("forward", fwd_parts), ("adjoint", adj_parts)):
            for donate in (True, False):
                lowered = lower_indexed_halo_program(
                    (desc, desc),
                    rank=rank,
                    partitions=(parts[rank], parts[rank]),
                    direction=direction,
                    donate_recv_on_wait=donate,
                )
                verify_indexed_halo_lowered_program(lowered)
                verify_program_arena(lowered.storage_plan, lowered.arena_plan)

                # Must directly reuse the shared DagOp / DagSchedule types.
                assert all(isinstance(op, DagOp) for op in lowered.dag_ops)
                assert isinstance(lowered.dag_schedule, DagSchedule)
                assert lowered.dag_schedule.has_parallel_lanes

                for layer_i in range(2):
                    pack = lowered.stage(layer_i, "halo_pack")
                    start = lowered.stage(layer_i, "halo_start")
                    interior = lowered.stage(layer_i, "interior_compute")
                    wait = lowered.stage(layer_i, "halo_wait")
                    unpack = lowered.stage(layer_i, "halo_unpack")
                    boundary = lowered.stage(layer_i, "boundary_compute")
                    merge = lowered.stage(layer_i, "halo_merge")

                    assert pack.lane == lowered.compute_lane == 0
                    assert interior.lane == lowered.compute_lane == 0
                    assert unpack.lane == lowered.compute_lane == 0
                    assert boundary.lane == lowered.compute_lane == 0
                    assert merge.lane == lowered.compute_lane == 0
                    assert start.lane == lowered.comm_lane == 1
                    assert wait.lane == lowered.comm_lane == 1

                    sched = lowered.dag_schedule
                    assert pack.op_id in sched.waits_before[start.op_id]
                    assert sched.waits_before[interior.op_id] == ()
                    assert wait.op_id in sched.waits_before[unpack.op_id]
                    assert (
                        sched.step_clock[boundary.op_id][lowered.comm_lane]
                        >= sched.ord_of[wait.op_id]
                    )

                    # When recv buffer is non-empty and donate_recv_on_wait=True,
                    # recv_ready safely reuses recv_inflight's arena offset AT halo_wait.
                    recv_inflight = start.writes[1]
                    recv_ready = wait.writes[0]
                    r_alloc = lowered.arena_plan.allocation_of(recv_ready)
                    if donate and r_alloc.size_bytes > 0:
                        assert r_alloc.donated_from == recv_inflight
                        assert (
                            r_alloc.offset_bytes
                            == lowered.arena_plan.allocation_of(
                                recv_inflight
                            ).offset_bytes
                        )

    # Negative safety test: tampered schedule where interior_compute blocks on comm fails verification.
    valid_r0 = lower_indexed_halo_program(desc, rank=0, partitions=fwd_parts[0])
    bad_waits = dict(valid_r0.dag_schedule.waits_before)
    bad_waits[valid_r0.stage(0, "interior_compute").op_id] = (
        valid_r0.stage(0, "halo_start").op_id,
    )
    tampered_sched = DagSchedule(
        has_parallel_lanes=valid_r0.dag_schedule.has_parallel_lanes,
        lane_of=valid_r0.dag_schedule.lane_of,
        waits_before=bad_waits,
        event_slot=valid_r0.dag_schedule.event_slot,
        step_clock=valid_r0.dag_schedule.step_clock,
        ord_of=valid_r0.dag_schedule.ord_of,
        max_live_events=valid_r0.dag_schedule.max_live_events,
    )
    tampered = ih.LoweredIndexedHaloProgram(
        schema=valid_r0.schema,
        rank=valid_r0.rank,
        direction=valid_r0.direction,
        topology_ids=valid_r0.topology_ids,
        partitions=valid_r0.partitions,
        program=valid_r0.program,
        storage_plan=valid_r0.storage_plan,
        arena_plan=valid_r0.arena_plan,
        dag_ops=valid_r0.dag_ops,
        dag_schedule=tampered_sched,
        stage_ops=valid_r0.stage_ops,
        compute_lane=valid_r0.compute_lane,
        comm_lane=valid_r0.comm_lane,
        identity=valid_r0.identity,
    )
    with pytest.raises(ValueError, match="interior_compute must not block"):
        verify_indexed_halo_lowered_program(tampered)


def test_async_vs_blocking_transport_parity_delayed_peers_consecutive_layers_and_overlap_metrics() -> (
    None
):
    """Compare overlapped async vs blocking fallback over identical payloads across 2 delayed-peer layers."""
    # 3 ranks with 20 rows each (60 rows total), feature_shape=(16,) -> 128 B/row.
    # Only 2 boundary rows per rank request remote ghosts (tiny indexed payload vs whole-shard ring shift!).
    owner_rows = (
        tuple(range(0, 20)),
        tuple(range(20, 40)),
        tuple(range(40, 60)),
    )
    # Layer 0 requests; Layer 1 switches ghost rows at the same counts (testing topology_id change too!)
    desc_l0 = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=owner_rows,
        ghost_requests_by_rank=((20, 40), (41,), (0, 21)),
        feature_shape=(16,),
        dtype="float64",
    )
    desc_l1 = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=owner_rows,
        ghost_requests_by_rank=((22, 42), (43,), (1, 23)),
        feature_shape=(16,),
        dtype="float64",
    )
    assert desc_l0.topology_id != desc_l1.topology_id

    # Verify payload-size separation vs whole-shard ring-shift baseline:
    whole_shard_ring_bytes = 3 * 20 * 16 * 8  # every rank sends its full 20-row shard
    assert desc_l0.total_bytes_exchanged == 5 * 16 * 8
    assert desc_l0.total_bytes_exchanged < whole_shard_ring_bytes

    parts = (
        partition_owned_rows(20, (18, 19), rank=0),
        partition_owned_rows(20, (19,), rank=1),
        partition_owned_rows(20, (18, 19), rank=2),
    )

    # Asymmetric delayed-peer latencies across 2 consecutive layers:
    # Layer 0: peer (2 -> 0) is delayed (30ms); Layer 1: peer (1 -> 2) is delayed (30ms).
    layer_peer_latencies: dict[tuple[int, int, int], float] = {
        (0, 2, 0): 0.030,
        (0, 1, 0): 0.005,
        (0, 2, 1): 0.010,
        (0, 0, 2): 0.008,
        (0, 1, 2): 0.006,
        (1, 2, 0): 0.006,
        (1, 1, 0): 0.008,
        (1, 2, 1): 0.005,
        (1, 0, 2): 0.010,
        (1, 1, 2): 0.030,
    }

    # Simulated interior compute (~27ms total across the 3 ranks per layer) that overlaps
    # with the 30ms delayed peer transfer while producing exact deterministic numerical output.
    def _make_callbacks(
        scale: float, interior_work_s: float
    ) -> IndexedHaloLayerCallbacks:
        per_rank_sleep = interior_work_s / 3.0

        def _interior(
            _r: int, owned_in: np.ndarray, part: RankRowPartition
        ) -> np.ndarray:
            time.sleep(per_rank_sleep)
            return owned_in[list(part.interior_local_rows)] * scale + 0.5

        def _boundary(
            _r: int, owned_in: np.ndarray, ghosts: np.ndarray, part: RankRowPartition
        ) -> np.ndarray:
            ghost_mean = np.mean(ghosts, axis=0, keepdims=True)
            return owned_in[list(part.boundary_local_rows)] * scale + 0.25 * ghost_mean

        return IndexedHaloLayerCallbacks(interior_fn=_interior, boundary_fn=_boundary)

    rng = np.random.default_rng(4242)
    x_global = rng.normal(size=(60, 16))
    x_owned = scatter_global_rows(desc_l0, x_global)

    cbs = (_make_callbacks(1.25, 0.027), _make_callbacks(0.75, 0.027))
    blocking_transport = BlockingIndexedHaloTransport(
        layer_peer_latencies_s=layer_peer_latencies
    )

    out_blocking, m_block = execute_indexed_halo_layers(
        (desc_l0, desc_l1),
        (parts, parts),
        cbs,
        x_owned,
        transport=blocking_transport,
        overlap=False,
    )

    with AsyncIndexedHaloTransport(
        max_workers=6, layer_peer_latencies_s=layer_peer_latencies
    ) as async_transport:
        out_async, m_async = execute_indexed_halo_layers(
            (desc_l0, desc_l1),
            (parts, parts),
            cbs,
            x_owned,
            transport=async_transport,
            overlap=True,
        )

    # 1. Bit-exact output parity across all ranks after 2 consecutive delayed-peer layers!
    for r in range(3):
        np.testing.assert_array_equal(out_async[r], out_blocking[r])

    # 2. Identical payloads & separate metric reporting:
    assert m_async.overlapped is True
    assert m_block.overlapped is False
    assert m_async.bytes_exchanged == m_block.bytes_exchanged == 2 * 5 * 16 * 8
    assert len(m_async.layers) == len(m_block.layers) == 2
    assert m_async.topology_ids == (desc_l0.topology_id, desc_l1.topology_id)
    assert m_async.pack_time_s >= 0.0
    assert m_block.pack_time_s >= 0.0

    # 3. Overlap hides delayed-peer latency behind interior compute:
    # Blocking exposes ~60ms wait across 2 layers (~30ms each); async hides ~54ms behind interior compute!
    assert m_block.exposed_wait_s >= 0.050
    assert m_async.exposed_wait_s < m_block.exposed_wait_s * 0.5
    assert m_async.total_step_time_s < m_block.total_step_time_s * 0.75


def test_spmd_plan_indexed_halo_exchange_lowering_and_cpp_dispatch() -> None:
    """Verify unequal-shard SpmdPlan with indexed_halo_exchange lowers and emits C++ dispatch entries."""
    from generative_compiler.common.layout import DenseLayout
    from generative_compiler.common.program import PlanCall, ProgramBuffer, ProgramIR
    from generative_compiler.common.spmd import (
        BufferPlacement,
        CollectiveSpec,
        DeviceMesh,
        SpmdPlan,
    )
    from generative_compiler.common.spmd_lowering import (
        emit_spmd_dispatch_cpp,
        lower_spmd_program,
    )

    prog = ProgramIR(
        "uneven_indexed_halo",
        (
            ProgramBuffer("x", 5 * 2 * 8, "device:0", DenseLayout((5, 2)), 8),
            ProgramBuffer("y", 5 * 2 * 8, "device:0", DenseLayout((5, 2)), 8),
        ),
        ("x",),
        (PlanCall("work", "tensor.op", "v1", ("x",), ("y",)),),
        ("y",),
    )
    plan = SpmdPlan.lower(
        prog,
        DeviceMesh((("p", 2),)),
        (
            BufferPlacement("x", "sharded", "p", 0),
            BufferPlacement("y", "sharded", "p", 0),
        ),
        (
            CollectiveSpec(
                "idx_halo", "indexed_halo_exchange", "y", "p", "work", tensor_axis=0
            ),
        ),
    )
    r0 = lower_spmd_program(plan, rank=0)
    r1 = lower_spmd_program(plan, rank=1)
    assert r0.collectives[0].local_input_bytes == 3 * 2 * 8
    assert r1.collectives[0].local_input_bytes == 2 * 2 * 8
    mpi_hdr = emit_spmd_dispatch_cpp(r0, transport="mpi", namespace="idx_mpi")
    dev_hdr = emit_spmd_dispatch_cpp(
        r0, transport="device_collective", namespace="idx_dev"
    )
    assert "gqc_mpi_indexed_halo_exchange" in mpi_hdr
    assert "gqc_device_indexed_halo_exchange" in dev_hdr


def test_adjoint_lowering_rank2_send_only_defaults_and_rejects_exported_in_interior() -> (
    None
):
    """Adjoint lowering must route exported owned rows through boundary_compute (even on send-only Rank 2)."""
    desc = _motivating_three_rank_descriptor()
    # Rank 2 owns [4, 5], requests [], and exports row 4 (local index 0) to Ranks 0 & 1.
    lowered_r2 = lower_indexed_halo_program(desc, rank=2, direction="adjoint")
    assert lowered_r2.partitions[0].boundary_local_rows == (0,)
    assert lowered_r2.partitions[0].interior_local_rows == (1,)
    bnd_buf = next(b for b in lowered_r2.program.buffers if b.name == "l0_boundary_out")
    assert bnd_buf.bytes == desc.row_bytes > 0
    assert bnd_buf.layout is not None and bnd_buf.layout.shape == (1,)

    # Explicit adjoint partition that puts exported local row 0 in interior_local_rows must be rejected.
    bad_part = partition_owned_rows(2, (), rank=2)
    with pytest.raises(ValueError, match="exported owned rows"):
        lower_indexed_halo_program(
            desc, rank=2, partitions=bad_part, direction="adjoint"
        )


def test_async_transport_exception_drains_futures_and_thread_safe_close() -> None:
    """Verify full future draining on worker/interior errors, partial submit cleanup, and close locking."""
    from concurrent.futures import ThreadPoolExecutor

    # 1. _AsyncHaloRequest.wait() drains ALL futures before propagating the first error
    # and re-raises on subsequent wait() calls instead of returning partial buffers.
    slow_finished = False
    with ThreadPoolExecutor(max_workers=2) as pool:

        def _fail_fast() -> None:
            raise RuntimeError("peer transfer failed")

        def _slow_peer() -> None:
            nonlocal slow_finished
            time.sleep(0.03)
            slow_finished = True

        f1 = pool.submit(_fail_fast)
        f2 = pool.submit(_slow_peer)
        req = ih._AsyncHaloRequest([f1, f2], [np.zeros(1)])
        with pytest.raises(RuntimeError, match="peer transfer failed"):
            req.wait()
        assert slow_finished and f1.done() and f2.done()
        with pytest.raises(RuntimeError, match="peer transfer failed"):
            req.wait()

    # 2. execute_indexed_halo_layers() always drains req.wait() even when interior_fn raises.
    desc = _motivating_three_rank_descriptor()
    parts = tuple(
        partition_owned_rows(2, (0,) if r < 2 else (), rank=r) for r in range(3)
    )
    owned = scatter_global_rows(
        desc, np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float64)
    )

    wait_called = False

    class _SpyAsyncTransport:
        name = "spy_async"
        is_async = True

        def __init__(self, inner: AsyncIndexedHaloTransport) -> None:
            self._inner = inner

        def start_exchange(
            self,
            descriptor: IndexedHaloExchangeDescriptor,
            packed_sends_by_rank: Sequence[np.ndarray],
            *,
            direction: ih.ExchangeDirection = "forward",
            layer_id: int = 0,
        ) -> ih.IndexedHaloRequest:
            inner_req = self._inner.start_exchange(
                descriptor, packed_sends_by_rank, direction=direction, layer_id=layer_id
            )

            class _SpyReq:
                def wait(self) -> tuple[np.ndarray, ...]:
                    nonlocal wait_called
                    res = inner_req.wait()
                    wait_called = True
                    return res

            return _SpyReq()

    def _boom_interior(
        _r: int, _owned_in: np.ndarray, _part: RankRowPartition
    ) -> np.ndarray:
        raise ValueError("interior failure")

    def _noop_boundary(
        _r: int, owned_in: np.ndarray, _ghosts: np.ndarray, part: RankRowPartition
    ) -> np.ndarray:
        return owned_in[list(part.boundary_local_rows)].copy()

    with AsyncIndexedHaloTransport(default_peer_latency_s=0.015) as inner_async:
        spy = _SpyAsyncTransport(inner_async)
        with pytest.raises(ValueError, match="interior failure"):
            execute_indexed_halo_layers(
                (desc,),
                (parts,),
                (IndexedHaloLayerCallbacks(_boom_interior, _noop_boundary),),
                owned,
                transport=spy,
                overlap=True,
            )
    assert wait_called

    # 3. Closed transport fails closed even on zero-transfer descriptors, and partial
    # submit failures drain already-submitted futures cleanly.
    zero_desc = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        ((0,), (1,)), ((), ())
    )
    t_closed = AsyncIndexedHaloTransport()
    t_closed.close()
    t_closed.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        t_closed.start_exchange(
            zero_desc,
            ih.pack_indexed_halo_sends(zero_desc, (np.zeros(1), np.zeros(1))),
        )

    with AsyncIndexedHaloTransport(max_workers=2) as t_partial:
        orig_submit = t_partial._pool.submit
        submitted_futs: list[object] = []

        def _flaky_submit(*args: object, **kwargs: object) -> object:
            if len(submitted_futs) == 1:
                raise RuntimeError("submit boom")
            fut = orig_submit(*args, **kwargs)  # type: ignore[arg-type]
            submitted_futs.append(fut)
            return fut

        t_partial._pool.submit = _flaky_submit  # type: ignore[method-assign]
        packed = ih.pack_indexed_halo_sends(desc, owned)
        with pytest.raises(RuntimeError, match="submit boom"):
            t_partial.start_exchange(desc, packed)
        assert len(submitted_futs) == 1
        assert submitted_futs[0].done()  # type: ignore[attr-defined]


def test_verifier_cross_checks_stage_ops_comm_handle_and_arena_spaces() -> None:
    """Verify verify_indexed_halo_lowered_program catches stage_op mismatches and missing comm_handle pins."""
    desc = _motivating_three_rank_descriptor()
    valid = lower_indexed_halo_program(desc, rank=0)

    # 1. Tampering a stage_op's reads so it disagrees with ProgramIR PlanCall fails closed.
    bad_stages = list(valid.stage_ops)
    wait_idx = next(i for i, st in enumerate(bad_stages) if st.stage == "halo_wait")
    wait_st = bad_stages[wait_idx]
    bad_stages[wait_idx] = ih.IndexedHaloStageOp(
        layer=wait_st.layer,
        stage=wait_st.stage,
        call_name=wait_st.call_name,
        op_id=wait_st.op_id,
        lane_role=wait_st.lane_role,
        lane=wait_st.lane,
        reads=tuple(r for r in wait_st.reads if "comm_handle" not in r),
        writes=wait_st.writes,
    )
    tampered_stage = ih.LoweredIndexedHaloProgram(
        schema=valid.schema,
        rank=valid.rank,
        direction=valid.direction,
        topology_ids=valid.topology_ids,
        partitions=valid.partitions,
        program=valid.program,
        storage_plan=valid.storage_plan,
        arena_plan=valid.arena_plan,
        dag_ops=valid.dag_ops,
        dag_schedule=valid.dag_schedule,
        stage_ops=tuple(bad_stages),
        compute_lane=valid.compute_lane,
        comm_lane=valid.comm_lane,
        identity=valid.identity,
    )
    with pytest.raises(ValueError, match="disagree with ProgramIR call"):
        verify_indexed_halo_lowered_program(tampered_stage)

    # 2. Tampering BOTH ProgramIR call, DagOp, and stage_op to drop comm_handle from halo_wait
    # fails closed on comm_handle pinning check.
    from generative_compiler.common.program import PlanCall, ProgramIR
    from generative_compiler.common.program_arena import plan_program_arena
    from generative_compiler.common.program_storage import ProgramStoragePlan

    new_calls = tuple(
        PlanCall(
            c.name,
            c.provider,
            c.identity,
            tuple(r for r in c.reads if "comm_handle" not in r),
            c.writes,
        )
        if c.name == wait_st.call_name
        else c
        for c in valid.program.calls
    )
    prog_no_handle_pin = ProgramIR(
        valid.program.name,
        valid.program.buffers,
        valid.program.inputs,
        new_calls,
        valid.program.outputs,
    )
    sp_no_handle = ProgramStoragePlan(prog_no_handle_pin)
    ap_no_handle = plan_program_arena(sp_no_handle)
    new_dags = tuple(
        DagOp(
            op.op_id,
            op.writes,
            tuple(r for r in op.reads if "comm_handle" not in r),
            cost=op.cost,
            preferred_lane=op.preferred_lane,
        )
        if op.op_id == wait_st.op_id
        else op
        for op in valid.dag_ops
    )
    tampered_unpinned = ih.LoweredIndexedHaloProgram(
        schema=valid.schema,
        rank=valid.rank,
        direction=valid.direction,
        topology_ids=valid.topology_ids,
        partitions=valid.partitions,
        program=prog_no_handle_pin,
        storage_plan=sp_no_handle,
        arena_plan=ap_no_handle,
        dag_ops=new_dags,
        dag_schedule=valid.dag_schedule,
        stage_ops=tuple(bad_stages),
        compute_lane=valid.compute_lane,
        comm_lane=valid.comm_lane,
        identity=valid.identity,
    )
    with pytest.raises(ValueError, match="comm_handle"):
        verify_indexed_halo_lowered_program(tampered_unpinned)


def test_execute_indexed_halo_layers_validates_partitions_and_cache_failure_state() -> (
    None
):
    """Validate per-rank partition rank/owned_count checks and failed cache builder isolation."""
    desc = _motivating_three_rank_descriptor()
    owned = scatter_global_rows(
        desc, np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float64)
    )
    cbs = IndexedHaloLayerCallbacks(
        interior_fn=lambda _r, x, p: x[list(p.interior_local_rows)].copy(),
        boundary_fn=lambda _r, x, _g, p: x[list(p.boundary_local_rows)].copy(),
    )
    transport = BlockingIndexedHaloTransport()

    # Swapped rank IDs in partitions must fail closed.
    bad_rank_parts = (
        partition_owned_rows(2, (0,), rank=1),
        partition_owned_rows(2, (0,), rank=0),
        partition_owned_rows(2, (), rank=2),
    )
    with pytest.raises(ValueError, match="does not match descriptor rank"):
        execute_indexed_halo_layers(
            (desc,), (bad_rank_parts,), (cbs,), owned, transport=transport
        )

    # Wrong owned_count in partition must fail closed.
    bad_count_parts = (
        partition_owned_rows(3, (0,), rank=0),
        partition_owned_rows(2, (0,), rank=1),
        partition_owned_rows(2, (), rank=2),
    )
    with pytest.raises(ValueError, match="does not match descriptor rank"):
        execute_indexed_halo_layers(
            (desc,), (bad_count_parts,), (cbs,), owned, transport=transport
        )

    # Topology cache must NOT update last_topology_id when builder raises.
    desc_b = IndexedHaloExchangeDescriptor.from_owner_and_ghost_maps(
        owner_rows_by_rank=((0, 1), (2, 3), (4, 5)),
        ghost_requests_by_rank=((3, 4), (4,), ()),
        feature_shape=(),
        dtype="float64",
    )
    cache: IndexedHaloTopologyCache[str] = IndexedHaloTopologyCache()
    assert cache.get_or_build(desc, lambda d: d.topology_id) == desc.topology_id
    assert cache.last_topology_id == desc.topology_id

    def _failing_builder(_d: IndexedHaloExchangeDescriptor) -> str:
        raise RuntimeError("build failed")

    with pytest.raises(RuntimeError, match="build failed"):
        cache.get_or_build(desc_b, _failing_builder)
    assert cache.last_topology_id == desc.topology_id
    assert cache.builds == 1
