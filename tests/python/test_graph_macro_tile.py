"""Unit tests for GraphMessageMacroTile analysis, band-local remat, and receiver-band execution."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    execute,
    input_tensor,
    reduce_sum,
    reshape,
)
from generative_compiler.tensor._cuda_dynamic.macro_tile_band import (
    coalesce_for_receiver_bands,
    partition_receiver_bands_py,
    select_receiver_band_segments,
)
from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.cuda_dag_schedule import DagOp
from generative_compiler.tensor.cuda_plan import _occurrences
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.dynamic_remat import (
    _compute_peak_bpu,
    _infer_step_sym_shapes,
)
from generative_compiler.tensor.dynamic_symbolic import _sym_product
from generative_compiler.tensor.graph_macro_tile import (
    analyze_graph_message_macro_tiles,
    compute_macro_tile_phases,
    compute_target_band_edge_cap,
    compute_target_l2_bytes,
    compute_target_roofline_ai,
    is_macro_tile_enabled,
    plan_and_apply_macro_tile_remat,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    constant,
    divide,
    exp,
    multiply,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    stop_gradient,
    tanh,
)
from generative_compiler.tensor.native_jit import compile_and_load


def _sp(name: str, extent: int) -> IndexSpace:
    return IndexSpace(name, "ao", extent)


def _eval_flat_steps(
    nodes: list[tuple[Node, tuple[int, ...]]],
    outputs: tuple[tuple[str, int], ...],
    feeds: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Reconstruct a Program from flat ``(Node, operand_indices)`` and execute via IR interpreter."""
    rebuilt: list[Node] = []
    for nd, ops in nodes:
        if nd.op in ("input", "constant"):
            rebuilt.append(nd)
        else:
            rebuilt.append(
                Node(
                    nd.op,
                    tuple(rebuilt[ch] for ch in ops),
                    nd.spec,
                    nd.attributes,
                )
            )
    out_map = {name: rebuilt[idx] for name, idx in outputs}
    prog = Program(out_map, tuple(dict.fromkeys(rebuilt)))
    return execute(prog, feeds).outputs


def _build_multihop_softmax_graph(
    *,
    n_nodes: int = 7,
    n_edges: int = 23,
    n_hops: int = 2,
    width: int = 64,
    edge_width: int = 16,
) -> tuple[
    Program,
    dict[str, dict[int, str]],
    tuple[str, ...],
    dict[str, str],
    dict[str, np.ndarray],
]:
    """Build a model-agnostic multi-hop message-passing graph with segmented softmax + reverse AD."""
    n_sp = _sp("n", n_nodes)
    e_sp = _sp("e", n_edges)
    c_sp = _sp("c", width)
    w_sp = _sp("w", edge_width)
    u_sp = _sp("u", 1)

    h0 = input_tensor(
        "h0",
        TensorSpec(
            (Index("n", n_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    e_in = input_tensor(
        "e_in",
        TensorSpec(
            (Index("e", e_sp), Index("w", w_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    dst_idx = input_tensor(
        "dst_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )
    src_idx = input_tensor(
        "src_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )

    rng = np.random.default_rng(123)
    weights: dict[str, np.ndarray] = {}
    w_edge_n = input_tensor(
        "w_edge",
        TensorSpec((Index("w", w_sp), Index("c", c_sp)), dtype="float32", role="input"),
    )
    weights["w_edge"] = rng.normal(0.0, 0.2, size=(edge_width, width)).astype(
        np.float32
    )
    e_feat = einsum("ew,wc->ec", e_in, w_edge_n)

    neg_inf = broadcast(
        constant((-1000000000,), TensorSpec((), dtype="float32", role="constant")),
        (Index("n", n_sp), Index("u", u_sp)),
        (),
    )
    zero_n = broadcast(
        constant((0,), TensorSpec((), dtype="float32", role="constant")),
        (Index("n", n_sp), Index("u", u_sp)),
        (),
    )
    eps = broadcast(
        constant(("1/1000000",), TensorSpec((), dtype="float32", role="constant")),
        (Index("n", n_sp), Index("u", u_sp)),
        (),
    )

    h = h0
    loss_acc = None
    for hop in range(n_hops):
        wm_n = input_tensor(
            f"w_msg_{hop}",
            TensorSpec(
                (Index("c", c_sp), Index("d", c_sp)), dtype="float32", role="input"
            ),
        )
        ws_n = input_tensor(
            f"w_score_{hop}",
            TensorSpec(
                (Index("c", c_sp), Index("u", u_sp)), dtype="float32", role="input"
            ),
        )
        weights[f"w_msg_{hop}"] = rng.normal(0.0, 0.15, size=(width, width)).astype(
            np.float32
        )
        weights[f"w_score_{hop}"] = rng.normal(0.0, 0.15, size=(width, 1)).astype(
            np.float32
        )

        hi = runtime_indexed_select(h, ((0, dst_idx),), Index("e", e_sp))
        hj = runtime_indexed_select(h, ((0, src_idx),), Index("e", e_sp))
        pre = tanh(add(add(hi, hj), e_feat))
        gate = tanh(multiply(pre, add(hi, hj)))
        msg = multiply(einsum("ec,cd->ed", pre, wm_n), gate)
        score = einsum("ec,cu->eu", pre, ws_n)

        # Segmented receiver softmax: rmax -> pointwise N -> gather -> exp -> scatter_add -> pointwise N -> gather
        mx = stop_gradient(runtime_indexed_max(neg_inf, score, ((0, dst_idx),)))
        exp_neg_mx = exp(add(zero_n, mx, coefficients=(1, -1)))
        mx_e = runtime_indexed_select(mx, ((0, dst_idx),), Index("e", e_sp))
        ex = exp(add(score, mx_e, coefficients=(1, -1)))
        sum_ex = runtime_indexed_scatter_add(
            ex, ((0, dst_idx),), (Index("n", n_sp), Index("u", u_sp))
        )
        denom = add(add(sum_ex, exp_neg_mx), eps)
        denom_e = runtime_indexed_select(denom, ((0, dst_idx),), Index("e", e_sp))
        attn = divide(ex, denom_e)
        attn_1d = reshape(attn, (Index("e", e_sp),))
        attn_b = broadcast(attn_1d, (Index("e", e_sp), Index("c", c_sp)), (0,))
        w_msg = multiply(msg, attn_b)
        agg = runtime_indexed_scatter_add(
            w_msg, ((0, dst_idx),), (Index("n", n_sp), Index("c", c_sp))
        )
        h = add(h, agg)
        l_h = reduce_sum(multiply(h, h), (0, 1))
        loss_acc = l_h if loss_acc is None else add(loss_acc, l_h)

    assert loss_acc is not None
    grad_prog = transpose_program(
        Program({"loss": loss_acc}),
        ("loss",),
        inputs=("h0", "e_in"),
    ).program
    dyn_axes = {
        "h0": {0: "N"},
        "e_in": {0: "E"},
        "dst_idx": {0: "E"},
        "src_idx": {0: "E"},
    }
    sym_order = ("N", "E")
    idx_targets = {"dst_idx": "N", "src_idx": "N"}
    return grad_prog, dyn_axes, sym_order, idx_targets, weights


def test_receiver_band_partitioning_complete_rows_empty_and_high_degree() -> None:
    """Greedy complete-receiver CSR partitioning handles empty rows, skewed degrees, and fallback."""
    # Empty rows at start (0, 1), middle (3), and end (6, 7) with non-uniform degrees.
    row_ptr = [0, 0, 0, 5, 5, 9, 14, 14, 14]
    bands, ok = partition_receiver_bands_py(row_ptr, max_band_edges=10)
    assert ok is True
    # Band 0 absorbs empty rows 0, 1 + row 2 (5) + empty row 3 (0) + row 4 (4) = 9 <= 10.
    # Band 1 takes row 5 (5) + trailing empty rows 6, 7 = 5 <= 10.
    assert bands == [(0, 5, 0, 9), (5, 8, 9, 14)]
    # Verify exact full partition of [0, N) and [0, E) with zero gaps or overlaps.
    assert bands[0][0] == 0
    assert bands[-1][1] == len(row_ptr) - 1
    for prev, nxt in itertools.pairwise(bands):
        assert prev[1] == nxt[0]
        assert prev[3] == nxt[2]
    for n0, n1, e0, e1 in bands:
        assert e0 == row_ptr[n0]
        assert e1 == row_ptr[n1]
        assert e1 - e0 <= 10

    # High-degree single receiver exceeding max_band_edges triggers clean fallback.
    hi_deg_row_ptr = [0, 3, 20, 22]
    bands_hi, ok_hi = partition_receiver_bands_py(hi_deg_row_ptr, max_band_edges=10)
    assert ok_hi is False
    assert bands_hi == []

    # Non-monotonic / unsorted row_ptr triggers clean fallback.
    bad_row_ptr = [0, 5, 3, 8]
    bands_bad, ok_bad = partition_receiver_bands_py(bad_row_ptr, max_band_edges=10)
    assert ok_bad is False
    assert bands_bad == []

    # Zero-edge graph with N > 0 produces a single clean band.
    zero_row_ptr = [0, 0, 0, 0]
    bands_z, ok_z = partition_receiver_bands_py(zero_row_ptr, max_band_edges=8)
    assert ok_z is True
    assert bands_z == [(0, 3, 0, 0)]


def test_cuda_target_info_derived_band_and_roofline_sizing() -> None:
    """L2 band capacities and roofline AI thresholds derive strictly from CudaTargetInfo."""
    sm86 = cuda_target_info("sm_86")  # 6 MiB L2
    sm80 = cuda_target_info("sm_80")  # 40 MiB L2
    sm90 = cuda_target_info("sm_90")  # 50 MiB L2
    sm120 = cuda_target_info("sm_120")  # 96 MiB L2

    assert compute_target_l2_bytes(sm86) == 6 * 1024 * 1024
    assert compute_target_l2_bytes(sm80) == 40 * 1024 * 1024
    assert compute_target_l2_bytes(sm90) == 50 * 1024 * 1024
    assert compute_target_l2_bytes(sm120) == 96 * 1024 * 1024

    # Larger L2 targets strictly admit >= band edge capacity for the same peak BPU.
    cap_86 = compute_target_band_edge_cap(
        sm86, peak_bpu=2048, ext_bpu=512, use_lowp_gemm=True
    )
    cap_80 = compute_target_band_edge_cap(
        sm80, peak_bpu=2048, ext_bpu=512, use_lowp_gemm=True
    )
    cap_120 = compute_target_band_edge_cap(
        sm120, peak_bpu=2048, ext_bpu=512, use_lowp_gemm=True
    )
    assert cap_86 <= cap_80 <= cap_120
    # On 96 MiB L2 with 0.75 utilization (72 MiB budget) and 2048 B/edge -> 32768 fits (64 MiB <= 72 MiB).
    assert cap_120 == 32768
    assert cap_120 * 2048 <= int(compute_target_l2_bytes(sm120) * 0.75)
    # FP32 SIMT bands on SM100+ sustain wave occupancy up to 1.5x L2 budget.
    cap_120_fp32 = compute_target_band_edge_cap(
        sm120, peak_bpu=2048, ext_bpu=512, use_lowp_gemm=False
    )
    assert cap_120_fp32 >= cap_120

    # BF16 Tensor Core roofline AI strictly exceeds strict FP32 SIMT AI.
    ai_fp32 = compute_target_roofline_ai(sm120, "fp32")
    ai_bf16 = compute_target_roofline_ai(sm120, "bf16")
    assert 6.0 <= ai_fp32 < ai_bf16 <= 128.0


def test_macro_tile_analysis_collapses_softmax_into_single_hop_tiles() -> None:
    """GraphMessageMacroTile collapses rmax + sum_exp softmax inside one hop tile."""
    grad_prog, dyn_axes, sym_order, idx_targets, _ = _build_multihop_softmax_graph(
        n_hops=3, width=64, edge_width=16
    )
    edge_sym, node_sym, dst_step, tiles = analyze_graph_message_macro_tiles(
        grad_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        gemm_precision="fp32",
    )
    assert edge_sym == "E"
    assert node_sym == "N"
    assert dst_step is not None
    # Each forward hop collapses BOTH rmax and sum_exp inside a single tile.
    fwd_tiles = [t for t in tiles if t.direction == "forward"]
    bwd_tiles = [t for t in tiles if t.direction == "backward"]
    assert len(fwd_tiles) >= 2
    assert len(bwd_tiles) >= 2
    assert any(len(t.internal_reductions) >= 2 for t in fwd_tiles)
    # Receiver-band-aware phase count is strictly lower than flat barrier phase count
    # because softmax rmax -> sum_exp -> weighted scatter stays in one phase.
    nodes, ins, _ = _occurrences(grad_prog, False)
    sym_shapes = _infer_step_sym_shapes(nodes, ins, dyn_axes, sym_order, idx_targets)
    tile_phase, _, _, band_local_nodes, internal_reds = compute_macro_tile_phases(
        nodes, sym_shapes, edge_sym, node_sym, dst_step
    )
    assert len(internal_reds) >= 4
    assert len(band_local_nodes) > len(internal_reds)
    assert max(tile_phase) <= 8


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_macro_tile_band_local_backward_recompute_exact_gradients(
    precision: str,
) -> None:
    """Band-local backward recomputation cuts peak full-E HBM while preserving exact gradients."""
    grad_prog, dyn_axes, sym_order, idx_targets, weights = (
        _build_multihop_softmax_graph(
            n_nodes=7, n_edges=23, n_hops=3, width=64, edge_width=16
        )
    )
    nodes0, in0, out0 = _occurrences(grad_prog, False)
    tgt = cuda_target_info("sm_120")

    nodes1, in1, out1, remat_plan = plan_and_apply_macro_tile_remat(
        nodes0,
        in0,
        out0,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target=tgt,
        gemm_precision=precision,
        min_cross_bpu=256,
        enabled=True,
    )
    assert remat_plan.applied is True
    assert remat_plan.estimated_saved_bpu > 0
    assert len(remat_plan.recomputable_edge_steps) > 0

    # Strict topological validity check.
    for idx_s, (_, ops_s) in enumerate(nodes1):
        assert all(0 <= ch < idx_s for ch in ops_s)

    # Verify peak live E bytes/edge dropped after band-local remat.
    lowp = precision == "bf16"

    def _peak_e(
        nds: list[tuple[Node, tuple[int, ...]]],
        ins_t: tuple[int, ...],
        outs_t: tuple[tuple[str, int], ...],
    ) -> int:
        ss = _infer_step_sym_shapes(nds, ins_t, dyn_axes, sym_order, idx_targets)
        syms = [_sym_product(s).sym for s in ss]
        bpus = [
            int(_sym_product(s).factor)
            * (
                2
                if (
                    lowp
                    and nds[k][0].spec.dtype == "float32"
                    and int(_sym_product(s).factor) >= 8
                )
                else int(nds[k][0].spec.itemsize)
            )
            if syms[k] == "E"
            else 0
            for k, s in enumerate(ss)
        ]
        pk, _ = _compute_peak_bpu(nds, outs_t, syms, bpus, "E")
        return pk

    assert _peak_e(nodes1, in1, out1) < _peak_e(nodes0, in0, out0)

    # Verify exact numerical parity of loss and all gradients (h0, e_in) via IR interpreter.
    rng = np.random.default_rng(77)
    dst_arr = np.sort(rng.integers(0, 7, size=(23,), dtype=np.int64))
    src_arr = rng.integers(0, 7, size=(23,), dtype=np.int64)
    feeds = {
        "h0": rng.normal(0.0, 0.5, size=(7, 64)).astype(np.float32),
        "e_in": rng.normal(0.0, 0.5, size=(23, 16)).astype(np.float32),
        "dst_idx": dst_arr,
        "src_idx": src_arr,
        "bar_loss": np.array(1.0, dtype=np.float32),
        **weights,
    }
    ref_out = _eval_flat_steps(nodes0, out0, feeds)
    remat_out = _eval_flat_steps(nodes1, out1, feeds)
    for key in ref_out:
        np.testing.assert_allclose(remat_out[key], ref_out[key], rtol=1e-5, atol=1e-5)


def test_receiver_band_coalescing_and_codegen_emits_unified_band_loops() -> None:
    """Receiver-band schedule collapses intra-hop softmax reductions into unified CUDA band loops."""
    grad_prog, dyn_axes, sym_order, idx_targets, weights = (
        _build_multihop_softmax_graph(
            n_nodes=7, n_edges=23, n_hops=3, width=128, edge_width=16
        )
    )
    bundle_off = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        target="sm_120",
        gemm_precision="fp32",
        enable_macro_tile=False,
    )
    bundle_on = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        target="sm_120",
        gemm_precision="fp32",
        enable_macro_tile=True,
    )

    assert isinstance(bundle_off, CudaResidentDynamicBundle)
    assert isinstance(bundle_on, CudaResidentDynamicBundle)
    m_off = bundle_off.manifest
    m_on = bundle_on.manifest
    assert m_off["macro_tile_enabled"] is False
    assert m_off["macro_tile_receiver_band_segments"] == 0
    assert m_on["macro_tile_enabled"] is True
    assert m_on["macro_tile_receiver_band_segments"] >= 2
    assert m_on["macro_tile_collapsed_reductions"] >= 2
    assert "partition_receiver_bands" in bundle_on.cuda_source
    assert "group_aligned_bands" in bundle_on.cuda_source
    assert "band_stage_batch_in" in bundle_on.cuda_source
    assert "Receiver-Band L2-Resident Macro-Tile Segment" in bundle_on.cuda_source

    # Verify uncapped non-IO E-slot footprint drops sharply with macro-tile ON.
    def _uncapped_peak_e(manifest: dict) -> int:
        wl = manifest["workspace_layout"]
        evs: list[tuple[int, int]] = []
        for s in wl["dyn_slots"]:
            if (
                s["sym"] == "E"
                and s["bytes_per_unit"] > 0
                and s["max_extent_cap"] == 0
                and not s["is_public_io"]
            ):
                evs.append((s["first_step"], s["bytes_per_unit"]))
                evs.append((s["last_step"] + 1, -s["bytes_per_unit"]))
        evs.sort()
        cur = pk = 0
        for _, d in evs:
            cur += d
            pk = max(pk, cur)
        return pk

    assert _uncapped_peak_e(m_on) < _uncapped_peak_e(m_off)


def test_receiver_band_scheduler_rejects_non_dst_node_reads_inside_band() -> None:
    """select_receiver_band_segments never merges an E-op reading a band-local N-slot via src_idx."""
    # op 0: E normal writes slot 0 (1024 B/e)
    # op 1: E accum dst_csr_red reads 0, writes N-slot 1
    # op 2: E normal reads 0 and N-slot 1 via NON-dst (src_idx!) -> MUST break band!
    ops = [
        DagOp(op_id=0, writes=(0,), reads=()),
        DagOp(op_id=1, writes=(1,), reads=(0,), accum_writes=(1,)),
        DagOp(op_id=2, writes=(2,), reads=(0, 1)),
    ]
    op_syms = ["E", "E", "E"]
    op_kinds = ["normal", "accum", "normal"]
    dyn_slot_specs = [
        (1, 1024, 0, 2),  # slot 0: E
        (0, 4, 1, 2),  # slot 1: N
        (1, 1024, 2, 2),  # slot 2: E
    ]
    segs = select_receiver_band_segments(
        ops,
        op_syms,
        op_kinds,
        edge_sym="E",
        edge_sid=1,
        node_sym="N",
        is_dst_csr_red=[False, True, False],
        is_pointwise_node=[False, False, False],
        reads_dst_only_node=[frozenset(), frozenset(), frozenset()],
        reads_non_dst_node=[frozenset(), frozenset(), frozenset({1})],
        dyn_slot_specs=dyn_slot_specs,
        pinned_full_slots=frozenset(),
        slot_op_first={0: 0, 1: 1, 2: 2},
        slot_op_last={0: 2, 1: 2, 2: 2},
        min_seg_bpu=256,
        target="sm_120",
        use_lowp_gemm=False,
    )
    # Op 2 cannot join [0, 1] because it reads N-slot 1 via non-dst index.
    assert all(not s.uses_receiver_bands for s in segs)

    # Now flip op 2 to read N-slot 1 exclusively via dst_idx -> merges into 1 receiver band!
    segs_ok = select_receiver_band_segments(
        ops,
        op_syms,
        op_kinds,
        edge_sym="E",
        edge_sid=1,
        node_sym="N",
        is_dst_csr_red=[False, True, False],
        is_pointwise_node=[False, False, False],
        reads_dst_only_node=[frozenset(), frozenset(), frozenset({1})],
        reads_non_dst_node=[frozenset(), frozenset(), frozenset()],
        dyn_slot_specs=dyn_slot_specs,
        pinned_full_slots=frozenset(),
        slot_op_first={0: 0, 1: 1, 2: 2},
        slot_op_last={0: 2, 1: 2, 2: 2},
        min_seg_bpu=256,
        target="sm_120",
        use_lowp_gemm=False,
    )
    assert len(segs_ok) == 1
    assert segs_ok[0].uses_receiver_bands is True
    assert segs_ok[0].seg_lo == 0 and segs_ok[0].seg_hi == 2
    assert 0 in segs_ok[0].local_slots


def test_coalesce_for_receiver_bands_hoists_independent_node_ops() -> None:
    """Unrelated N-axis ops between rmax and post-softmax E-ops are hoisted out of the band."""
    # op 0: E writes slot 0
    # op 1: E dst_csr_red reads 0, writes N-slot 1
    # op 2: N independent (reads pinned N-slot 10, writes N-slot 11) -> hoist out!
    # op 3: N pointwise bridge reads 1, writes N-slot 2
    # op 4: E reads 0 and N-slot 2 (via dst_idx), writes E-slot 3
    ops = [
        DagOp(op_id=0, writes=(0,), reads=()),
        DagOp(op_id=1, writes=(1,), reads=(0,), accum_writes=(1,)),
        DagOp(op_id=2, writes=(11,), reads=(10,)),
        DagOp(op_id=3, writes=(2,), reads=(1,)),
        DagOp(op_id=4, writes=(3,), reads=(0, 2)),
    ]
    perm = coalesce_for_receiver_bands(
        ops,
        ["E", "E", "N", "N", "E"],
        ["normal", "accum", "normal", "normal", "normal"],
        edge_sym="E",
        node_sym="N",
        is_dst_csr_red=[False, True, False, False, False],
        is_pointwise_node=[False, False, True, True, False],
        reads_dst_only_node=[
            frozenset(),
            frozenset(),
            frozenset(),
            frozenset(),
            frozenset({2}),
        ],
        reads_non_dst_node=[frozenset()] * 5,
    )
    # Op 2 must be placed outside the contiguous [0, 1, 3, 4] receiver-band cluster.
    pos = {op_i: p for p, op_i in enumerate(perm)}
    band_positions = sorted(pos[k] for k in (0, 1, 3, 4))
    assert band_positions == list(range(band_positions[0], band_positions[-1] + 1))


def test_macro_tile_env_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """GQC_MACRO_TILE env var and explicit override cleanly toggle macro-tile."""
    monkeypatch.setenv("GQC_MACRO_TILE", "0")
    assert is_macro_tile_enabled() is False
    assert is_macro_tile_enabled(True) is True
    monkeypatch.setenv("GQC_MACRO_TILE", "1")
    assert is_macro_tile_enabled() is True
    assert is_macro_tile_enabled(False) is False


def test_receiver_band_profitability_gate_rejects_excessive_staging() -> None:
    """select_receiver_band_segments rejects RB merging when Mode 2 staging exceeds saved local bytes."""
    # op 0: E normal reads 20 external pinned E-slots (total 3200 B/e), writes local E-slot 20 (1024 B/e)
    # op 1: E dst_csr_red reads slot 20, writes N-slot 21
    # op 2: E normal reads slot 20 and N-slot 21 (dst_idx only), writes external E-slot 22 (1024 B/e)
    ext_in_slots = tuple(range(20))
    ops = [
        DagOp(op_id=0, writes=(20,), reads=ext_in_slots),
        DagOp(op_id=1, writes=(21,), reads=(20,), accum_writes=(21,)),
        DagOp(op_id=2, writes=(22,), reads=(20, 21)),
    ]
    op_syms = ["E", "E", "E"]
    op_kinds = ["normal", "accum", "normal"]
    dyn_slot_specs = [
        *[(1, 160, 0, 2) for _ in ext_in_slots],  # 20 x 160 = 3200 B/e external staged
        (1, 1024, 0, 2),  # slot 20: local E-slot (1024 B/e)
        (0, 4, 1, 2),  # slot 21: N-slot
        (1, 1024, 2, 2),  # slot 22: external output E-slot (1024 B/e)
    ]
    pinned = frozenset(ext_in_slots) | frozenset({22})
    slot_first = {**{s: 0 for s in ext_in_slots}, 20: 0, 21: 1, 22: 2}
    slot_last = {**{s: 2 for s in ext_in_slots}, 20: 2, 21: 2, 22: 2}

    segs_heavy = select_receiver_band_segments(
        ops,
        op_syms,
        op_kinds,
        edge_sym="E",
        edge_sid=1,
        node_sym="N",
        is_dst_csr_red=[False, True, False],
        is_pointwise_node=[False, False, False],
        reads_dst_only_node=[frozenset(), frozenset(), frozenset({21})],
        reads_non_dst_node=[frozenset(), frozenset(), frozenset()],
        dyn_slot_specs=dyn_slot_specs,
        pinned_full_slots=pinned,
        slot_op_first=slot_first,
        slot_op_last=slot_last,
        min_seg_bpu=256,
        target="sm_120",
        use_lowp_gemm=False,
    )
    # Stage traffic (4224 B/e) far exceeds local savings (1024 B/e) -> must reject RB!
    assert all(not s.uses_receiver_bands for s in segs_heavy)

    # Contrast: tiny external input (16 B/e) with wide local E-slot (2048 B/e) -> profitable RB!
    ops_light = [
        DagOp(op_id=0, writes=(1,), reads=(0,)),
        DagOp(op_id=1, writes=(2,), reads=(1,), accum_writes=(2,)),
        DagOp(op_id=2, writes=(3,), reads=(1, 2)),
    ]
    specs_light = [
        (1, 16, 0, 2),
        (1, 2048, 0, 2),
        (0, 4, 1, 2),
        (1, 16, 2, 2),
    ]
    segs_light = select_receiver_band_segments(
        ops_light,
        op_syms,
        op_kinds,
        edge_sym="E",
        edge_sid=1,
        node_sym="N",
        is_dst_csr_red=[False, True, False],
        is_pointwise_node=[False, False, False],
        reads_dst_only_node=[frozenset(), frozenset(), frozenset({2})],
        reads_non_dst_node=[frozenset(), frozenset(), frozenset()],
        dyn_slot_specs=specs_light,
        pinned_full_slots=frozenset({0, 3}),
        slot_op_first={0: 0, 1: 0, 2: 1, 3: 2},
        slot_op_last={0: 2, 1: 2, 2: 2, 3: 2},
        min_seg_bpu=256,
        target="sm_120",
        use_lowp_gemm=False,
    )
    assert len(segs_light) == 1 and segs_light[0].uses_receiver_bands is True


@pytest.mark.gpu
@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_receiver_band_gpu_execution_sorted_unsorted_and_fallback(
    gemm_precision: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    """Real GPU parity for multi-hop receiver-band execution across sorted, unsorted, and high-degree inputs."""
    import shutil
    import subprocess
    from pathlib import Path

    if shutil.which("nvcc") is None:
        pytest.skip("nvcc unavailable")
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=compute_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        pytest.skip("CUDA GPU unavailable")
    cc_parts = proc.stdout.strip().splitlines()[0].strip().split(".")
    major, minor = int(cc_parts[0]), int(cc_parts[1])
    if gemm_precision == "bf16" and (major, minor) < (8, 0):
        pytest.skip("BF16 requires sm_80+")
    cuda_target = f"sm_{major}{minor}"

    import generative_compiler.tensor._cuda_dynamic.macro_tile_band as mtb

    # Force a compact band_edge_cap (128 edges) so E=512 exercises multiple
    # receiver bands, empty rows, skewed degrees, unsorted fallback, and
    # single-receiver high-degree fallback in milliseconds on GPU.
    monkeypatch.setattr(mtb, "compute_target_band_edge_cap", lambda *a, **k: 128)

    grad_prog, dyn_axes, sym_order, idx_targets, weights = (
        _build_multihop_softmax_graph(
            n_nodes=7, n_edges=23, n_hops=2, width=128, edge_width=16
        )
    )
    cache_root = Path(str(tmp_path))
    monkeypatch.setenv("GQC_MACRO_TILE", "0")
    ref_mod = compile_and_load(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision=gemm_precision,
        target=cuda_target,
        prefix=f"mt_ref_{gemm_precision}_",
        cache_dir=cache_root / "ref",
    )
    monkeypatch.setenv("GQC_MACRO_TILE", "1")
    mt_mod = compile_and_load(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision=gemm_precision,
        target=cuda_target,
        prefix=f"mt_on_{gemm_precision}_",
        cache_dir=cache_root / "mt",
    )
    try:
        assert mt_mod.manifest["macro_tile_enabled"] is True
        assert mt_mod.manifest["macro_tile_receiver_band_segments"] >= 2
        assert mt_mod.manifest["macro_tile_collapsed_reductions"] >= 2

        rng = np.random.default_rng(2027)
        n_nodes = 37
        n_edges = 512
        h0_arr = rng.normal(0.0, 0.3, size=(n_nodes, 128)).astype(np.float32)
        e_arr = rng.normal(0.0, 0.3, size=(n_edges, 16)).astype(np.float32)
        src_arr = rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64)
        bar_loss = np.array(1.0, dtype=np.float32)

        # Case 1: Sorted CSR dst_idx with empty rows (0, 1, 15, 35, 36) & skewed degrees -> Receiver-Band loop!
        active_nodes = np.array(
            [n for n in range(n_nodes) if n not in (0, 1, 15, 35, 36)], dtype=np.int64
        )
        dst_sorted = np.sort(rng.choice(active_nodes, size=(n_edges,)))
        # Case 2: Unsorted dst_idx -> clean fallback path!
        dst_unsorted = rng.permutation(dst_sorted)
        # Case 3: Single high-degree receiver (> band_edge_cap=128 edges on node 5) -> clean fallback path!
        dst_high_deg = np.sort(
            np.concatenate(
                [
                    np.full((160,), 5, dtype=np.int64),
                    rng.choice(active_nodes, size=(n_edges - 160,)),
                ]
            )
        )

        atol = 1e-4 if gemm_precision == "fp32" else 3e-2
        rtol = 1e-4 if gemm_precision == "fp32" else 3e-2
        syms = {"N": n_nodes, "E": n_edges}
        for dst_case in (dst_sorted, dst_unsorted, dst_high_deg):
            feeds = {
                "h0": h0_arr,
                "e_in": e_arr,
                "dst_idx": dst_case,
                "src_idx": src_arr,
                "bar_loss": bar_loss,
            }
            out_ref = ref_mod.run(feeds, sym_extents=syms)
            out_mt = mt_mod.run(feeds, sym_extents=syms)
            for k in out_ref:
                np.testing.assert_allclose(out_mt[k], out_ref[k], rtol=rtol, atol=atol)
    finally:
        ref_mod.close()
        mt_mod.close()


def test_rejected_receiver_bands_fallback_to_standard_coalescing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When select_receiver_band_segments rejects all segments, emitter reverts to standard coalescing."""
    import generative_compiler.tensor.cuda_resident_dynamic_emit as dyn_emit

    prog, dyn_axes, sym_order, idx_targets, weights = _build_multihop_softmax_graph()
    # Baseline with macro_tile disabled (standard symbolic DAG coalescing).
    b_off = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision="bf16",
        target="sm_120",
        enable_macro_tile=False,
    )
    # Macro-tile enabled, but profitability gate rejects all receiver bands.
    monkeypatch.setattr(dyn_emit, "select_receiver_band_segments", lambda *a, **kw: [])
    b_rej = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision="bf16",
        target="sm_120",
        enable_macro_tile=True,
    )
    assert b_rej.manifest["macro_tile_receiver_band_segments"] == 0
    assert b_rej.manifest["chunked_segments"] == b_off.manifest["chunked_segments"]
    assert (
        b_rej.manifest["chunked_capped_slots"] == b_off.manifest["chunked_capped_slots"]
    )
    assert b_rej.manifest["chunk_size"] == b_off.manifest["chunk_size"]


def test_receiver_band_row_local_node_bridges_and_band_scoped_csr() -> None:
    """Row-local node reduce (RMSNorm) and static-weight einsum stay inside receiver bands."""
    from fractions import Fraction

    from generative_compiler.tensor.ir import power

    n_nodes, n_edges, width = 7, 23, 64
    n_sp = _sp("n", n_nodes)
    e_sp = _sp("e", n_edges)
    c_sp = _sp("c", width)

    e_in = input_tensor(
        "e_in",
        TensorSpec(
            (Index("e", e_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    dst_idx = input_tensor(
        "dst_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )
    rng = np.random.default_rng(99)
    w_node = input_tensor(
        "w_node",
        TensorSpec((Index("c", c_sp), Index("d", c_sp)), dtype="float32", role="input"),
    )
    w_edge = input_tensor(
        "w_edge",
        TensorSpec(
            (Index("c", c_sp), Index("d2", c_sp)), dtype="float32", role="input"
        ),
    )
    weights = {
        "w_node": rng.normal(0.0, 0.2, size=(width, width)).astype(np.float32),
        "w_edge": rng.normal(0.0, 0.2, size=(width, width)).astype(np.float32),
    }

    # Edge transform -> dst_idx scatter -> row-local RMSNorm reduce + static-weight N GEMM
    # -> dst_idx gather back to E -> edge transform -> final dst_idx scatter.
    e_mid = tanh(einsum("ec,cd->ed", e_in, w_edge))
    agg0 = runtime_indexed_scatter_add(
        e_mid, ((0, dst_idx),), (Index("n", n_sp), Index("c", c_sp))
    )
    sq_sum = reduce_sum(multiply(agg0, agg0), (1,))
    eps = broadcast(
        constant(("1/1000000",), TensorSpec((), dtype="float32", role="constant")),
        (Index("n", n_sp),),
        (),
    )
    inv_rms = power(add(sq_sum, eps), Fraction(-1, 2))
    inv_rms_b = broadcast(inv_rms, (Index("n", n_sp), Index("c", c_sp)), (0,))
    normed = multiply(agg0, inv_rms_b)
    proj_n = einsum("nc,cd->nd", normed, w_node)
    gathered_n = runtime_indexed_select(proj_n, ((0, dst_idx),), Index("e", e_sp))
    e_out = multiply(e_mid, gathered_n)
    agg1 = runtime_indexed_scatter_add(
        e_out, ((0, dst_idx),), (Index("n", n_sp), Index("c", c_sp))
    )
    loss = reduce_sum(multiply(agg1, agg1), (0, 1))
    prog = Program({"loss": loss})

    dyn_axes = {"e_in": {0: "E"}, "dst_idx": {0: "E"}}
    sym_order = ("N", "E")
    idx_targets = {"dst_idx": "N"}

    nodes, ins, _ = _occurrences(prog, False)
    sym_shapes = _infer_step_sym_shapes(nodes, ins, dyn_axes, sym_order, idx_targets)
    _, _, dst_step, _ = analyze_graph_message_macro_tiles(
        prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
    )
    assert dst_step is not None
    tile_phase, _, _, band_local_nodes, internal_reds = compute_macro_tile_phases(
        nodes, sym_shapes, "E", "N", dst_step
    )
    # Entire single-hop bridge (agg0 -> reduce -> rsqrt -> normed -> proj_n -> gathered_n)
    # stays in ONE receiver-band tile phase!
    assert max(tile_phase) == 0
    assert len(internal_reds) >= 1
    assert len(band_local_nodes) >= 4

    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        target="sm_120",
        gemm_precision="fp32",
        enable_macro_tile=True,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    assert bundle.manifest["macro_tile_receiver_band_segments"] >= 1
    # Verify band-scoped CSR kernel parameter `int32_t row_off = 0` is emitted!
    assert "int32_t row_off = 0" in bundle.cuda_source


def _gsp(size: int) -> IndexSpace:
    return IndexSpace(f"_array_extent_{size}", "matrix", size)


def test_conditional_concat_lowp_uses_safe_volatile_ldg() -> None:
    """Verify BF16/FP16 dynamic loads inside conditional concat branches use gqc_ldg_lowp.

    Regression guard against CUDA 12.x `<cuda_bf16.hpp>` / `<cuda_fp16.hpp>`
    non-volatile `asm` `__ldg` overloads being speculatively hoisted by NVVM LICM
    above `if`/`else if` concat branches where unsigned index subtraction underflows.
    """
    from generative_compiler.tensor.ir import concat

    e_sp = _gsp(23)
    k_sp = _gsp(16)
    c6 = _gsp(6)
    c10 = _gsp(10)
    c14 = _gsp(14)
    c18 = _gsp(18)
    c48 = _gsp(48)

    x_in = input_tensor(
        "x_in",
        TensorSpec((Index("e", e_sp), Index("k", k_sp)), dtype="float32", role="input"),
    )
    scale = input_tensor(
        "scale",
        TensorSpec(
            (Index("e", e_sp), Index("u", _gsp(1))), dtype="float32", role="input"
        ),
    )
    rng = np.random.default_rng(7)
    w_a = input_tensor(
        "w_a",
        TensorSpec((Index("k", k_sp), Index("a", c6)), dtype="float32", role="input"),
    )
    w_b = input_tensor(
        "w_b",
        TensorSpec((Index("k", k_sp), Index("b", c10)), dtype="float32", role="input"),
    )
    w_c = input_tensor(
        "w_c",
        TensorSpec((Index("k", k_sp), Index("c", c14)), dtype="float32", role="input"),
    )
    w_d = input_tensor(
        "w_d",
        TensorSpec((Index("k", k_sp), Index("d", c18)), dtype="float32", role="input"),
    )
    weights = {
        "w_a": rng.normal(0.0, 0.2, size=(16, 6)).astype(np.float32),
        "w_b": rng.normal(0.0, 0.2, size=(16, 10)).astype(np.float32),
        "w_c": rng.normal(0.0, 0.2, size=(16, 14)).astype(np.float32),
        "w_d": rng.normal(0.0, 0.2, size=(16, 18)).astype(np.float32),
    }

    a = einsum("ek,ka->ea", x_in, w_a)
    b = einsum("ek,kb->eb", x_in, w_b)
    c = einsum("ek,kc->ec", x_in, w_c)
    d = einsum("ek,kd->ed", x_in, w_d)
    cat = concat((a, b, c, d), 1, Index("c48", c48))
    out = multiply(
        cat, broadcast(reshape(scale, (Index("e", e_sp),)), cat.spec.indices, (0,))
    )
    prog = Program({"out": out})

    for prec in ("bf16", "fp16"):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"x_in": {0: "E"}, "scale": {0: "E"}},
            symbol_order=("E",),
            weight_feeds=weights,
            target="sm_120",
            gemm_precision=prec,
        )
        src = bundle.cuda_source
        assert "gqc_ldg_lowp(" in src
        assert "__ldg(reinterpret_cast<const __nv_bfloat16*" not in src
        assert "__ldg(reinterpret_cast<const __half*" not in src


@pytest.mark.gpu
@pytest.mark.parametrize("gemm_precision", ["bf16", "fp16"])
def test_conditional_concat_lowp_gpu_no_speculative_ima(
    gemm_precision: str,
    tmp_path: object,
) -> None:
    """Real GPU execution of mixed-branch BF16/FP16 concat with zero illegal memory access."""
    import shutil
    import subprocess
    from pathlib import Path

    from generative_compiler.tensor.ir import concat

    if shutil.which("nvcc") is None:
        pytest.skip("nvcc unavailable")
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        pytest.skip("CUDA GPU unavailable")
    cc_parts = proc.stdout.strip().splitlines()[0].strip().split(".")
    major, minor = int(cc_parts[0]), int(cc_parts[1])
    if gemm_precision == "bf16" and (major, minor) < (8, 0):
        pytest.skip("BF16 requires sm_80+")
    cuda_target = f"sm_{major}{minor}"

    e_sp = _gsp(23)
    k_sp = _gsp(16)
    c6, c10, c14, c18, c48 = _gsp(6), _gsp(10), _gsp(14), _gsp(18), _gsp(48)
    x_in = input_tensor(
        "x_in",
        TensorSpec((Index("e", e_sp), Index("k", k_sp)), dtype="float32", role="input"),
    )
    scale = input_tensor(
        "scale",
        TensorSpec(
            (Index("e", e_sp), Index("u", _gsp(1))), dtype="float32", role="input"
        ),
    )
    rng = np.random.default_rng(17)
    w_a = input_tensor(
        "w_a",
        TensorSpec((Index("k", k_sp), Index("a", c6)), dtype="float32", role="input"),
    )
    w_b = input_tensor(
        "w_b",
        TensorSpec((Index("k", k_sp), Index("b", c10)), dtype="float32", role="input"),
    )
    w_c = input_tensor(
        "w_c",
        TensorSpec((Index("k", k_sp), Index("c", c14)), dtype="float32", role="input"),
    )
    w_d = input_tensor(
        "w_d",
        TensorSpec((Index("k", k_sp), Index("d", c18)), dtype="float32", role="input"),
    )
    weights = {
        "w_a": rng.normal(0.0, 0.2, size=(16, 6)).astype(np.float32),
        "w_b": rng.normal(0.0, 0.2, size=(16, 10)).astype(np.float32),
        "w_c": rng.normal(0.0, 0.2, size=(16, 14)).astype(np.float32),
        "w_d": rng.normal(0.0, 0.2, size=(16, 18)).astype(np.float32),
    }
    cat = concat(
        (
            einsum("ek,ka->ea", x_in, w_a),
            einsum("ek,kb->eb", x_in, w_b),
            einsum("ek,kc->ec", x_in, w_c),
            einsum("ek,kd->ed", x_in, w_d),
        ),
        1,
        Index("c48", c48),
    )
    out = multiply(
        cat, broadcast(reshape(scale, (Index("e", e_sp),)), cat.spec.indices, (0,))
    )
    prog = Program({"out": out})

    mod = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes={"x_in": {0: "E"}, "scale": {0: "E"}},
        symbol_order=("E",),
        weight_feeds=weights,
        gemm_precision=gemm_precision,
        target=cuda_target,
        prefix=f"cat_ldg_{gemm_precision}_",
        cache_dir=Path(str(tmp_path)) / gemm_precision,
    )
    try:
        n_e = 4096
        xv = rng.normal(0.0, 0.5, size=(n_e, 16)).astype(np.float32)
        sv = rng.normal(0.0, 0.5, size=(n_e, 1)).astype(np.float32)
        res = mod.run({"x_in": xv, "scale": sv}, sym_extents={"E": n_e})["out"]
        ref = (
            np.concatenate(
                [xv @ weights[k] for k in ("w_a", "w_b", "w_c", "w_d")], axis=1
            )
            * sv
        )
        np.testing.assert_allclose(res, ref, rtol=2e-2, atol=2e-2)
    finally:
        mod.close()


@pytest.mark.gpu
@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_receiver_band_row_local_node_bridges_gpu_parity(
    gemm_precision: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    """Real GPU parity for row-local RMSNorm + static-weight node GEMM inside receiver bands."""
    import shutil
    import subprocess
    from fractions import Fraction
    from pathlib import Path

    from generative_compiler.tensor.ir import power

    if shutil.which("nvcc") is None:
        pytest.skip("nvcc unavailable")
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        pytest.skip("CUDA GPU unavailable")
    cc_parts = proc.stdout.strip().splitlines()[0].strip().split(".")
    major, minor = int(cc_parts[0]), int(cc_parts[1])
    if gemm_precision == "bf16" and (major, minor) < (8, 0):
        pytest.skip("BF16 requires sm_80+")
    cuda_target = f"sm_{major}{minor}"

    import generative_compiler.tensor._cuda_dynamic.macro_tile_band as mtb

    monkeypatch.setattr(mtb, "compute_target_band_edge_cap", lambda *a, **k: 128)

    n_nodes, n_edges, width = 7, 23, 64
    n_sp, e_sp, c_sp = _sp("n", n_nodes), _sp("e", n_edges), _sp("c", width)
    e_in = input_tensor(
        "e_in",
        TensorSpec(
            (Index("e", e_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    dst_idx = input_tensor(
        "dst_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )
    rng = np.random.default_rng(109)
    w_node = input_tensor(
        "w_node",
        TensorSpec((Index("c", c_sp), Index("d", c_sp)), dtype="float32", role="input"),
    )
    w_edge = input_tensor(
        "w_edge",
        TensorSpec(
            (Index("c", c_sp), Index("d2", c_sp)), dtype="float32", role="input"
        ),
    )
    weights = {
        "w_node": rng.normal(0.0, 0.2, size=(width, width)).astype(np.float32),
        "w_edge": rng.normal(0.0, 0.2, size=(width, width)).astype(np.float32),
    }

    e_mid = tanh(einsum("ec,cd->ed", e_in, w_edge))
    agg0 = runtime_indexed_scatter_add(
        e_mid, ((0, dst_idx),), (Index("n", n_sp), Index("c", c_sp))
    )
    sq_sum = reduce_sum(multiply(agg0, agg0), (1,))
    eps = broadcast(
        constant(("1/1000000",), TensorSpec((), dtype="float32", role="constant")),
        (Index("n", n_sp),),
        (),
    )
    inv_rms = power(add(sq_sum, eps), Fraction(-1, 2))
    normed = multiply(
        agg0, broadcast(inv_rms, (Index("n", n_sp), Index("c", c_sp)), (0,))
    )
    proj_n = einsum("nc,cd->nd", normed, w_node)
    gathered_n = runtime_indexed_select(proj_n, ((0, dst_idx),), Index("e", e_sp))
    agg1 = runtime_indexed_scatter_add(
        multiply(e_mid, gathered_n),
        ((0, dst_idx),),
        (Index("n", n_sp), Index("c", c_sp)),
    )
    loss = reduce_sum(multiply(agg1, agg1), (0, 1))
    grad_prog = transpose_program(
        Program({"loss": loss}),
        ("loss",),
        inputs=("e_in",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    ).program
    dyn_axes = {"e_in": {0: "E"}, "dst_idx": {0: "E"}}
    sym_order = ("N", "E")
    idx_targets = {"dst_idx": "N"}
    cache_root = Path(str(tmp_path))

    monkeypatch.setenv("GQC_MACRO_TILE", "0")
    ref_mod = compile_and_load(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision=gemm_precision,
        target=cuda_target,
        prefix=f"rb_bridge_ref_{gemm_precision}_",
        cache_dir=cache_root / "ref",
    )
    monkeypatch.setenv("GQC_MACRO_TILE", "1")
    mt_mod = compile_and_load(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision=gemm_precision,
        target=cuda_target,
        prefix=f"rb_bridge_mt_{gemm_precision}_",
        cache_dir=cache_root / "mt",
    )
    try:
        assert mt_mod.manifest["macro_tile_receiver_band_segments"] >= 1
        n_n, n_e = 37, 512
        e_arr = rng.normal(0.0, 0.3, size=(n_e, width)).astype(np.float32)
        bar_loss = np.array(1.0, dtype=np.float32)
        active = np.array(
            [n for n in range(n_n) if n not in (0, 2, 17, 36)], dtype=np.int64
        )
        dst_sorted = np.sort(rng.choice(active, size=(n_e,)))
        dst_unsorted = rng.permutation(dst_sorted)
        atol = 1e-4 if gemm_precision == "fp32" else 3e-2
        rtol = 1e-4 if gemm_precision == "fp32" else 3e-2
        for dst_case in (dst_sorted, dst_unsorted):
            feeds = {"e_in": e_arr, "dst_idx": dst_case, "bar_loss": bar_loss}
            out_ref = ref_mod.run(feeds, sym_extents={"N": n_n, "E": n_e})
            out_mt = mt_mod.run(feeds, sym_extents={"N": n_n, "E": n_e})
            for k in out_ref:
                np.testing.assert_allclose(out_mt[k], out_ref[k], rtol=rtol, atol=atol)
    finally:
        ref_mod.close()
        mt_mod.close()
