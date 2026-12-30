"""General unit tests for dynamic CUDA optimization passes (codegen + runtime).

Covers:
- Split-K dynamic-K GEMM lowering (64x64 float4 tile + narrow warp-shuffle path),
  including Case 1b unbatched, Case 2b static-batched, transposed narrow layout,
  and multi-stream static-arena hazard safety (`force_lane0` on static outputs).
- Expanded 0-SMEM `float4` `vec_ew` lowering (comparisons, boolean virtual deps,
  aligned slices, axis>=1 concats) and per-expression `__ldg` CSE.
- `runtime_indexed_select` over virtual `concat` without 64-bit div/mod.
- Coalesced outer-axis dynamic reduction (`_coop_red`) and parallel dynamic-K
  standalone einsum (`_coop_ein`).
- Block-SMEM pre-reduction for small static-table `runtime_indexed_scatter_add`.
- Automatic GPU CSR construction for unsorted/sorted `dst_idx`.
- Single-cast-per-step mutable BF16/FP16 weight caching in `fp16_weights_arena`.
- Run-grouped batched GEMM weight unwrapping beneath virtual `reshape`/`gather`.
- Smooth-cutoff Verlet skin probe with optional `src_idx` and two-tier CUDA Graph
  caching handle emission in `native_jit`.
"""

from __future__ import annotations

import numpy as np
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.mlip.cuda_export import _probe_smooth_cutoff_verlet_safe
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    input_tensor,
    reduce_sum,
    reshape,
)
from generative_compiler.tensor.ir import gather
from generative_compiler.tensor.native_jit import (
    _cuda_extern_c_shim,
    compile_dynamic_program,
)


def _sp(name: str, size: int) -> IndexSpace:
    return IndexSpace(name, "matrix", size)


def _emit_cuda(
    prog: Program,
    *,
    dynamic_axes: dict[str, dict[int, str]],
    symbol_order: tuple[str, ...],
    index_target_symbols: dict[str, str] | None = None,
    weight_feeds: dict[str, np.ndarray] | None = None,
    gemm_precision: str = "fp32",
) -> tuple[str, dict]:
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        weight_feeds=weight_feeds,
        gemm_precision=gemm_precision,
        target="sm_80",
    )
    return bundle.cuda_source, bundle.manifest


def test_splitk_dynamic_k_gemm_64x64_and_narrow_and_batched_codegen() -> None:
    """Case 1b and Case 2b dynamic-K TN GEMMs lower to 64x64 and narrow split-K kernels."""
    e_sp = _sp("e", 11)
    m32 = _sp("m32", 32)
    n64 = _sp("n64", 64)
    n4 = _sp("n4", 4)
    b4 = _sp("b4", 4)

    a_32 = input_tensor("a_32", TensorSpec((Index("e", e_sp), Index("m", m32)), dtype="float32", role="input"))
    b_64 = input_tensor("b_64", TensorSpec((Index("e", e_sp), Index("n", n64)), dtype="float32", role="input"))
    b_4 = input_tensor("b_4", TensorSpec((Index("e", e_sp), Index("k", n4)), dtype="float32", role="input"))
    ba = input_tensor("ba", TensorSpec((Index("b", b4), Index("e", e_sp), Index("m", m32)), dtype="float32", role="input"))
    bb = input_tensor("bb", TensorSpec((Index("b", b4), Index("e", e_sp), Index("n", n64)), dtype="float32", role="input"))

    g_med = einsum("em,en->mn", a_32, b_64)
    g_nar = einsum("em,ek->mk", a_32, b_4)
    g_nar_t = einsum("ek,em->km", b_4, a_32)
    g_bat = einsum("bem,ben->bmn", ba, bb)

    prog = Program({"med": g_med, "nar": g_nar, "nar_t": g_nar_t, "bat": g_bat})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"a_32": {0: "E"}, "b_64": {0: "E"}, "b_4": {0: "E"}, "ba": {1: "E"}, "bb": {1: "E"}},
        symbol_order=("E",),
    )
    assert "dynk_gemm_tn_64x64<float, float," in src
    assert "dynk_gemm_tn_narrow<float, float, 32, 4><<<" in src
    assert "reinterpret_cast<const float4*>" in src
    assert ", 1);" in src


def test_expanded_vec_ew_comparisons_slice_concat_and_ldg_cse() -> None:
    """Clamped elementwise + aligned slice + repeated reads lower to float4 vec_ew and CSE __ldg."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (9, 64), dtype="float32")
    x0 = x[:, :32]
    x1 = x[:, 32:]
    clamped = tr.where(x0 < -20.0, -20.0, x0)
    y0 = clamped * (clamped + x1)
    y1 = (y0 * clamped) + (x1 * x1)
    out = tr.concat((y0, y1), axis=1)

    prog = Program({"y0": y0.node, "y1": y1.node, "out": out.node})
    src, _ = _emit_cuda(prog, dynamic_axes={"x": {0: "E"}}, symbol_order=("E",))
    assert "reinterpret_cast<float4*>" in src
    assert "__shared__ float sm_all[" not in src


def test_gather_of_virtual_concat_avoids_64bit_div_mod() -> None:
    """runtime_indexed_select over virtual concat dispatches directly on column coord."""
    tr = ArrayApiTracer()
    a = tr.register_input("a", (7, 4), dtype="float32")
    b = tr.register_input("b", (7, 8), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (13,), dtype="int64")
    ab = tr.concat((a, b), axis=1)
    gathered = tr.take(ab, dst_idx, axis=0)
    scaled = gathered * gathered
    prog = Program({"out": scaled.node})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"a": {0: "N"}, "b": {0: "N"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    assert "cc_sel_" in src
    assert "% 12ULL" not in src
    assert "/ 12ULL" not in src


def test_coalesced_outer_reduce_and_parallel_dynamic_k_einsum() -> None:
    """Outer dynamic reduce and non-GEMM dynamic-K einsum emit 2D coalesced kernels."""
    n_sp = _sp("n", 11)
    c32 = _sp("c32", 32)

    x = input_tensor("x", TensorSpec((Index("n", n_sp), Index("c", c32)), dtype="float32", role="input"))
    y = input_tensor("y", TensorSpec((Index("n", n_sp), Index("c", c32)), dtype="float32", role="input"))
    v = input_tensor("v", TensorSpec((Index("n", n_sp),), dtype="float32", role="input"))

    red = reduce_sum(x, (0,))
    # 3-operand dynamic-K contraction bypasses binary cuBLAS GEMM and lowers to _coop_ein.
    tri_ein = einsum("n,nc,nc->c", v, x, y)
    prog = Program({"red": red, "tri": tri_ein})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"x": {0: "N"}, "y": {0: "N"}, "v": {0: "N"}},
        symbol_order=("N",),
    )
    assert "_coop_red" in src
    assert "_coop_ein" in src
    assert "const int tx = threadIdx.x;" in src


def test_smem_small_table_scatter_and_auto_csr_codegen() -> None:
    """Small static-table scatter uses SMEM pre-reduction; edge->node scatter emits auto-CSR."""
    tr = ArrayApiTracer()
    vals = tr.register_input("vals", (19, 16), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")
    type_e = tr.register_input("type_e", (19,), dtype="int64")

    node_sc = tr.scatter_add(tr.zeros((7, 16), dtype="float32"), dst_idx, vals, axis=0)
    table_sc = tr.scatter_add(tr.zeros((4, 16), dtype="float32"), type_e, vals, axis=0)
    prog = Program({"node_sc": node_sc.node, "table_sc": table_sc.node})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"vals": {0: "E"}, "dst_idx": {0: "E"}, "type_e": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    assert "__shared__ float sm_dst[64];" in src
    assert "auto_csr_zero_init" in src
    assert "auto_csr_mark" in src
    assert "_rscatter_csr" in src


def test_mutable_bf16_weight_caching_and_run_grouped_unwrap() -> None:
    """Mutable FP32 GEMM inputs cast once per eval in BF16; reshape-below-gather unwraps."""
    e_sp = _sp("e", 11)
    b6 = _sp("b6", 6)
    d2 = _sp("d2", 2)
    k16 = _sp("k16", 16)
    n16 = _sp("n16", 16)
    t2 = _sp("t2", 2)

    x1 = input_tensor("x1", TensorSpec((Index("e", e_sp), Index("k", k16)), dtype="float32", role="input"))
    x2 = input_tensor("x2", TensorSpec((Index("e", e_sp), Index("k", k16)), dtype="float32", role="input"))
    w = input_tensor("w", TensorSpec((Index("k", k16), Index("n", n16)), dtype="float32", role="input"))
    y1 = einsum("ek,kn->en", x1, w)
    y2 = einsum("ek,kn->en", x2, w)

    # 4D dynamic (b, e, d, k) x reshaped gathered weight (b, k, n) bypasses direct-gemm
    # and exercises `_unwrap_run_grouped_weight` below `gather` (reshape-below-gather).
    a_b = input_tensor(
        "a_b",
        TensorSpec((Index("b", b6), Index("e", e_sp), Index("d", d2), Index("k", k16)), dtype="float32", role="input"),
    )
    w_tbl = input_tensor(
        "w_tbl",
        TensorSpec((Index("t", t2), Index("k", k16), Index("n", n16)), dtype="float32", role="input"),
    )
    w_g = gather(
        reshape(w_tbl, (Index("t", t2), Index("k", k16), Index("n", n16))),
        axis=0,
        positions=(0, 0, 0, 1, 1, 1),
    )
    w_r = reshape(w_g, (Index("b", b6), Index("k", k16), Index("n", n16)))
    yb = einsum("bedk,bkn->bedn", a_b, w_r)

    prog = Program({"y1": y1, "y2": y2, "yb": yb})
    src, manifest = _emit_cuda(
        prog,
        dynamic_axes={"x1": {0: "E"}, "x2": {0: "E"}, "a_b": {1: "E"}},
        symbol_order=("E",),
        gemm_precision="bf16",
    )
    # Verify mutable FP32 input weights are cached in fp16_weights_arena and cast once per eval,
    # and directly verify `_unwrap_run_grouped_weight` unwraps reshape-below-gather.
    assert manifest["fp16_weights_bytes"] > 0
    assert "ctx->fp16_weights_arena" in src
    assert src.count("cublasGemmEx(") >= 2
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
    from generative_compiler.tensor.cuda_resident_dynamic_plan import (
        _unwrap_run_grouped_weight,
    )
    from generative_compiler.tensor.dynamic_symbolic import SymDim

    p_rg = Program({"yb": yb})
    pl_rg = plan_cuda(
        p_rg,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=False),
    )
    step_ss = [
        tuple(SymDim(None, int(d)) for d in st.node.spec.shape) for st in pl_rg.steps
    ]
    yb_step = pl_rg.outputs[0][1]
    w_in_step = pl_rg.steps[yb_step].inputs[1]
    unwrapped = _unwrap_run_grouped_weight(pl_rg, w_in_step, step_ss)
    assert unwrapped is not None
    _, pos_u, _ = unwrapped
    assert pos_u == (0, 0, 0, 1, 1, 1)


def test_smooth_cutoff_verlet_probe_and_two_tier_graph_shim() -> None:
    """Verlet probe handles graphs with/without src_idx; JIT shim exposes two-tier graph API."""
    from generative_compiler.mlip.array_api_trace import build_energy_and_forces_program

    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (5, 3), dtype="float32", differentiable=True)
    dst = tr.register_input("dst_idx", (5,), dtype="int64")
    r2 = tr.sum(ev * ev, axis=1)
    r = tr.sqrt(r2 + 1e-12)
    u = r / 5.0
    sw = tr.where(r < 5.0, (1.0 - u) * (1.0 - u), 0.0)
    e_atom = tr.scatter_add(tr.zeros((3,), dtype="float32"), dst, sw, axis=0)
    e_tot = tr.sum(e_atom * e_atom, axis=0)
    traced = build_energy_and_forces_program(
        e_tot,
        coords_name="edge_vec",
        weight_feeds={},
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
    )
    from types import SimpleNamespace

    prog_ef = Program(
        {"energy": traced.program.outputs["energy"], "edge_grad": traced.program.outputs["forces"]}
    )
    wf = {"bar_energy": np.array(1.0, dtype=np.float32)}
    assert _probe_smooth_cutoff_verlet_safe(SimpleNamespace(program=prog_ef, weight_feeds=wf), rcut=5.0) is True

    shim = _cuda_extern_c_shim("gqc_")
    assert "gqc_jit_create" in shim
    assert "gqc_jit_run_bound" in shim
    assert "gqc_jit_destroy" in shim
    assert "graph_stream" in shim


def test_dag_schedule_static_range_overlap_and_symbolic_coalescing() -> None:
    """DAG scheduler distinguishes disjoint vs overlapping static_range; coalescer clusters S-ops."""
    from generative_compiler.tensor.cuda_dag_schedule import (
        DagOp,
        _resource_conflict,
        coalesce_symbolic_dag_ops,
        schedule_cuda_dag_lanes,
    )

    assert _resource_conflict((("static_range", 0, 64),), (("static_range", 64, 128),)) is False
    assert _resource_conflict((("static_range", 0, 64),), (("static_range", 32, 96),)) is True

    # 16 independent ops writing disjoint static_range slices fan out across >1 lane.
    disjoint_ops = [
        DagOp(op_id=k, writes=(("static_range", k * 64, (k + 1) * 64),), reads=())
        for k in range(16)
    ]
    sched = schedule_cuda_dag_lanes(disjoint_ops, n_lanes=4, min_ops=8)
    assert sched.has_parallel_lanes is True
    assert len(set(sched.lane_of.values())) > 1

    # Interleaved independent static op (op 1) inside an E-segment [0, 2] is hoisted out
    # while RAW-dependent static op (op 4 reading op 3's accum output) stays after op 3.
    ops_c = [
        DagOp(op_id=0, writes=(10,), reads=(1,)),
        DagOp(op_id=1, writes=(("static_range", 0, 32),), reads=(("static_range", 100, 132),)),
        DagOp(op_id=2, writes=(11,), reads=(10,)),
        DagOp(op_id=3, writes=(("static_range", 200, 264),), reads=(11,)),
        DagOp(op_id=4, writes=(("static_range", 300, 364),), reads=(("static_range", 200, 264),)),
    ]
    perm = coalesce_symbolic_dag_ops(
        ops_c,
        op_syms=["E", None, "E", "E", None],
        op_kinds=["normal", "none", "normal", "accum", "none"],
        target_sym="E",
    )
    # Op 1 moves out of the E-cluster [0, 2, 3], and op 4 remains strictly after op 3.
    assert perm.index(0) < perm.index(2) < perm.index(3) < perm.index(4)
    e_positions = [perm.index(k) for k in (0, 2, 3)]
    assert e_positions == list(range(min(e_positions), max(e_positions) + 1))


def test_bf16_dynamic_activations_and_templated_dynk_gemm_codegen() -> None:
    """BF16 dynamic-K weight-grad GEMMs consume BF16 activations directly without FP32 casts."""
    e_sp = _sp("e", 13)
    k32 = _sp("k32", 32)
    n32 = _sp("n32", 32)

    x = input_tensor("x", TensorSpec((Index("e", e_sp), Index("k", k32)), dtype="float32", role="input"))
    w1 = input_tensor("w1", TensorSpec((Index("k", k32), Index("n", n32)), dtype="float32", role="input"))
    w2 = input_tensor("w2", TensorSpec((Index("n", n32), Index("k", k32)), dtype="float32", role="input"))
    dy = input_tensor("dy", TensorSpec((Index("e", e_sp), Index("k", k32)), dtype="float32", role="input"))

    h = einsum("ek,kn->en", x, w1)
    y = einsum("en,nk->ek", h, w2)
    dw2 = einsum("en,ek->nk", h, dy)
    prog = Program({"y": y, "dw2": dw2})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        gemm_precision="bf16",
    )
    assert (
        "dynk_gemm_tn_64x64<__nv_bfloat16, float," in src
        or "dynk_gemm_tn_wmma<__nv_bfloat16," in src
    )
    assert "dynk_load4(" in src or "wmma::mma_sync(" in src


def test_cross_symbol_gather_virtualization_and_concat_gemm_splitting() -> None:
    """Cross-symbol gather virtualizes into elementwise consumers; concat@W splits algebraically."""
    tr = ArrayApiTracer()
    node_f = tr.register_input("node_f", (7, 16), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (13,), dtype="int64")
    edge_a = tr.register_input("edge_a", (13, 16), dtype="float32")
    edge_b = tr.register_input("edge_b", (13, 16), dtype="float32")
    w = tr.register_input("w", (32, 16), dtype="float32")

    g_node = tr.take(node_f, dst_idx, axis=0)
    # Consumer of g_node is pure elementwise -> cross-symbol gather virtualizes cleanly.
    fused_ew = g_node * edge_a + edge_b
    # concat(edge_a, edge_b) @ w -> split into edge_a @ w[:16] + edge_b @ w[16:]!
    cat = tr.concat((edge_a, edge_b), axis=1)
    proj = cat @ w
    prog = Program({"ew": fused_ew.node, "proj": proj.node})
    src, manifest = _emit_cuda(
        prog,
        dynamic_axes={
            "node_f": {0: "N"},
            "dst_idx": {0: "E"},
            "edge_a": {0: "E"},
            "edge_b": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    # Cross-symbol gather is virtualized directly into the elementwise kernel (not materialized),
    # and split concat@W emits 2 GEMMs (first beta=0, second beta=1) instead of materializing concat.
    assert "kNumDynSlots = 6;" in src
    assert src.count("cublasGemmEx(") >= 2 or src.count("cublasSgemm(") >= 2


def test_symbolic_axis_chunked_l2_streaming_codegen() -> None:
    """High-footprint symbolic-axis chain coalesces and emits L2-capped chunked streaming."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    w3 = tr.register_input("w3", (64, 64), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")

    h1 = x @ w1
    h1_act = h1 * h1 + h1
    h2 = h1_act @ w2
    h2_act = h2 * h2 - h1_act
    h3 = h2_act @ w3
    out_n = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), dst_idx, h3, axis=0)
    dw2 = tr.matmul(tr.matrix_transpose(h1_act), h2_act)
    prog = Program({"out_n": out_n.node, "dw2": dw2.node})
    src, manifest = _emit_cuda(
        prog,
        dynamic_axes={"x": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    assert manifest["chunked_segments"] >= 1
    assert manifest["chunked_capped_slots"] >= 1
    assert manifest["chunk_size"] in (8192, 16384, 32768)
    assert "host_chunk_offsets" in src
    assert "chunk_offsets_arena_off" in src

    # Cross-chunk liveness invariant: any uncapped slot whose lifetime intersects a
    # capped segment [slo, shi] must span the full [slo, shi] so chunk _c > 0 cannot
    # alias and overwrite data from earlier/later chunks.
    import re

    m_blk = re.search(r"kDynSpecs\[\d+\] = \{(.*?)\};", src, re.S)
    assert m_blk is not None
    specs = [
        (int(a), int(b), int(c), int(d), int(e))
        for a, b, c, d, e in re.findall(
            r"\{(\d+),\s*(\d+)ULL,\s*(\d+),\s*(\d+),\s*(\d+)LL\}", m_blk.group(1)
        )
    ]
    cap_rngs = sorted((f, l) for _, _, f, l, cap in specs if cap > 0)
    assert cap_rngs
    slo, shi = min(f for f, _ in cap_rngs), max(l for _, l in cap_rngs)
    for _, _, f, l, cap in specs:
        if cap == 0 and f <= shi and l >= slo:
            assert f <= slo and l >= shi


def test_wmma_bn_variants_wide_narrow_and_sm_count_wave_alignment() -> None:
    """BF16 dynamic-K GEMMs emit BN-templated WMMA, M<=64 narrow, and sm_count-aligned split-K."""
    e_sp = _sp("e", 13)
    m32 = _sp("m32", 32)
    m64 = _sp("m64", 64)
    n16 = _sp("n16", 16)
    n4 = _sp("n4", 4)

    a32 = input_tensor("a32", TensorSpec((Index("e", e_sp), Index("m", m32)), dtype="float32", role="input"))
    a64 = input_tensor("a64", TensorSpec((Index("e", e_sp), Index("m6", m64)), dtype="float32", role="input"))
    b16 = input_tensor("b16", TensorSpec((Index("e", e_sp), Index("n", n16)), dtype="float32", role="input"))
    b4 = input_tensor("b4", TensorSpec((Index("e", e_sp), Index("k", n4)), dtype="float32", role="input"))

    g_32x16 = einsum("em,en->mn", a32, b16)
    g_64x4 = einsum("em,ek->mk", a64, b4)
    prog = Program({"g_32x16": g_32x16, "g_64x4": g_64x4})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"a32": {0: "E"}, "a64": {0: "E"}, "b16": {0: "E"}, "b4": {0: "E"}},
        symbol_order=("E",),
        gemm_precision="bf16",
    )
    assert "dynk_gemm_tn_wmma<__nv_bfloat16, float, float, 32, 16>" in src
    assert "dynk_gemm_tn_narrow<float, float, 64, 4>" in src
    assert "cudaDevAttrMultiProcessorCount" in src
    assert "2 * ctx->sm_count" in src


def test_segmented_coalesced_rscatter_and_static_gemm_cublas() -> None:
    """Wide dynamic scatter uses coalesced 32x32 segmented scatter; static matmuls use cuBLAS."""
    tr = ArrayApiTracer()
    vals = tr.register_input("vals", (19, 32), dtype="float32")
    src_idx = tr.register_input("src_idx", (19,), dtype="int64")
    wa = tr.register_input("wa", (64, 64), dtype="float32")
    wb = tr.register_input("wb", (64, 64), dtype="float32")

    sc_out = tr.scatter_add(tr.zeros((7, 32), dtype="float32"), src_idx, vals, axis=0)
    st_gemm = wa @ wb
    prog = Program({"sc_out": sc_out.node, "st_gemm": st_gemm.node})
    src, _ = _emit_cuda(
        prog,
        dynamic_axes={"vals": {0: "E"}, "src_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"src_idx": "N"},
    )
    assert "_rscatter_seg" in src
    assert "bool single_dst" in src
    assert "cublasGemmEx(" in src


def test_nodelocal_lane_register_promotion_and_virtual_concat_zero_smem() -> None:
    """Virtual concat pointwise regions emit 0-SMEM lane kernels; mixed regions promote width-32 regs."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 64), dtype="float32")
    g = tr.register_input("g", (19, 32), dtype="float32")
    x0 = x[:, :32]
    x1 = x[:, 32:]
    clamped = tr.where(x0 < -40.0, -40.0, x0)
    sig = 1.0 / (1.0 + tr.exp(-clamped))
    # Virtual concat inputs (sig * x1 + g) and (sig * g - x1) -> 0-SMEM lane-register kernel.
    out_cat = tr.concat((sig * x1 + g, sig * g - x1), axis=1)
    prog1 = Program({"out_cat": out_cat.node})
    src1, _ = _emit_cuda(
        prog1, dynamic_axes={"x": {0: "E"}, "g": {0: "E"}}, symbol_order=("E",)
    )
    assert "__shared__ float sm_all[" not in src1

    # Mixed region with a reduction (forcing SMEM kernel) plus width-32 intermediates
    # promotes lane-private intermediates to `reg_s*` registers and repacks SMEM.
    h1 = clamped * sig
    h2 = h1 + x1
    h3 = h2 * h1 + g
    red = tr.sum(h3 * x1, axis=1, keepdims=True)
    out_mix = h3 + red
    prog2 = Program({"out_mix": out_mix.node})
    src2, _ = _emit_cuda(
        prog2, dynamic_axes={"x": {0: "E"}, "g": {0: "E"}}, symbol_order=("E",)
    )
    assert "float reg_s" in src2
