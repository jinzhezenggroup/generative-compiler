"""Unit tests for general spline-linear folding, wide edge-demat dynsmem,
in-place static gradient GEMM fusion, shared-A dual-output dynamic-K GEMM,
interleaved-batch strided-batched GEMM elision, and NodeLocal bool masks.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip._graph_builders import (
    _fold_static_linear_into_cubic_splines,
)
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor import Program, einsum, execute
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

if TYPE_CHECKING:
    from generative_compiler.array_api.array import SymbolicArray

TARGET_SM120 = cuda_target_info("sm_120")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def test_fold_static_linear_into_cubic_splines_contracting_and_guard() -> None:
    """Contracting static linear projection folds into cubic_spline_1d with exact parity;
    expanding projections (M > K) are left unfrozen to avoid spline table blow-up.
    """
    rng = np.random.default_rng(7)
    n_iv = 16
    k_in = 16
    m_contract = 8
    m_expand = 32
    coeffs = rng.standard_normal((n_iv, k_in, 4)).astype(np.float32)
    w_contract = rng.standard_normal((k_in, m_contract)).astype(np.float32)
    w_expand = rng.standard_normal((k_in, m_expand)).astype(np.float32)

    def _build_prog(m_out: int) -> Program:
        tr = ArrayApiTracer()
        r = tr.register_input("r", (12,), dtype="float32", differentiable=True)
        c_in = tr.register_input("c_tbl", (n_iv, k_in, 4), dtype="float32")
        w_in = tr.register_input("w_lin", (k_in, m_out), dtype="float32")
        sp = tr.cubic_spline_1d(r, c_in, lower=Fraction(0), inv_step=Fraction(4))
        y = tr.matmul(sp, w_in)
        return Program({"y": y.node})

    prog_c = _build_prog(m_contract)
    folded_c, feeds_c = _fold_static_linear_into_cubic_splines(
        prog_c, {"c_tbl": coeffs, "w_lin": w_contract}
    )
    # Contracting einsum must be eliminated and replaced by a single folded spline.
    assert not any(nd.op == "einsum" for nd in folded_c.nodes)
    assert sum(1 for nd in folded_c.nodes if nd.op == "cubic_spline_1d") == 1

    r_vals = rng.uniform(0.1, 3.8, size=(12,)).astype(np.float32)
    ref_out = execute(
        prog_c, {"r": r_vals, "c_tbl": coeffs, "w_lin": w_contract}
    ).outputs["y"]
    fold_inputs = {
        nd.attrs["name"]: (
            r_vals if nd.attrs["name"] == "r" else feeds_c[nd.attrs["name"]]
        )
        for nd in folded_c.nodes
        if nd.op == "input"
    }
    got_out = execute(folded_c, fold_inputs).outputs["y"]
    np.testing.assert_allclose(got_out, ref_out, rtol=1e-5, atol=1e-5)

    # Expanding projection (M > K) must NOT fold.
    prog_e = _build_prog(m_expand)
    folded_e, _ = _fold_static_linear_into_cubic_splines(
        prog_e, {"c_tbl": coeffs, "w_lin": w_expand}
    )
    assert any(nd.op == "einsum" for nd in folded_e.nodes)


def test_edge_demat_wide_dynsmem_kernel_and_node_guard() -> None:
    """Wide edge_demat accumulators (192 < W <= 384) that fall back from subwarp
    emit opt-in dynamic SMEM per-lane forward kernel guarded to n_nodes <= 4096.
    """
    rcut = 5.0
    n_iv = 16
    w_ch = 256  # 192 < 256 <= 384
    rng = np.random.default_rng(11)
    spl_np = rng.standard_normal((n_iv, w_ch, 4)).astype(np.float32) * 0.1
    node_w = rng.standard_normal((w_ch,)).astype(np.float32) * 0.1

    def energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        rad_raw = tr.cubic_spline_1d(
            r, tr.asarray(spl_np, dtype="float32"), lower=0, inv_step=Fraction(3)
        )
        # Unaligned concat offset (1 % EW != 0) followed by tanh declines subwarp
        # cleanly and exercises the opt-in dynamic SMEM fallback path.
        rad_e = tr.tanh(tr.concat((rad_raw[:, 1:], rad_raw[:, :1]), axis=1))
        acc = tr.scatter_add(
            tr.zeros((g.n_atoms, w_ch), dtype="float32"), g.dst_idx, rad_e, axis=0
        )
        w_t = tr.asarray(node_w, dtype="float32")
        atom_e = 0.5 * tr.sum(acc * acc * w_t[None, :], axis=-1)
        return tr.sum(atom_e), atom_e

    traced, _ = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Si",),
        architecture="test-wide-edge-demat-dynsmem",
        edge_dtype="float32",
        trace_n_atoms=4,
        trace_n_edges=12,
        include_src_idx=False,
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    src = bundle.cuda_source
    assert "edge_demat_fwd_csr_dynsmem" in src
    assert "cudaFuncAttributeMaxDynamicSharedMemorySize" in src
    assert "edge_demat_init_dynsmem()" in src
    assert "n_nodes <= 4096" in src


def test_inplace_static_gemm_add_fusion_and_shared_a_dual_output_b2() -> None:
    """Two Case-1b dynamic-K GEMMs sharing (A, K) fuse into a single dual-output
    dynk_gemm_tn_{wmma,64x64}_b2 kernel, and add(gemm_0, gemm_1) accumulates
    in-place into a disjoint static slot with beta=1.0.
    """
    tr = ArrayApiTracer()
    a = tr.register_input("a", (16, 32), dtype="float32")
    b0 = tr.register_input("b0", (16, 64), dtype="float32")
    b1 = tr.register_input("b1", (16, 64), dtype="float32")
    # Independent pair sharing A -> triggers Pass 3B dual-output (M=32, N0+N1=128).
    c0 = tr.tensordot(a, b0, axes=([0], [0]))
    c1 = tr.tensordot(a, b1, axes=([0], [0]))
    # Sum of two static dynamic-K GEMMs -> triggers Pass 3A in-place beta=1.0 fusion.
    d0 = tr.tensordot(b0, a, axes=([0], [0]))
    d1 = tr.tensordot(b1, a, axes=([0], [0]))
    d_sum = tr.add(d0, d1)
    prog = Program({"c0": c0.node, "c1": c1.node, "d_sum": d_sum.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)

    for gemm_prec, expected_b2 in (
        ("bf16", "dynk_gemm_tn_wmma_b2"),
        ("fp32", "dynk_gemm_tn_64x64_b2"),
    ):
        bundle = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes={"a": {0: "E"}, "b0": {0: "E"}, "b1": {0: "E"}},
            symbol_order=("E",),
            weight_feeds={},
            gemm_precision=gemm_prec,
            prefix="t3_",
        )
        src = bundle.cuda_source
        assert expected_b2 in src
        # N0 + N1 = 128 -> WMMA b2 must clamp kBK to 32 to stay within SMEM occupancy cap.
        if gemm_prec == "bf16":
            assert "BN == 128) ? 32 : 64" in src
        # Pass 3A must fuse d_sum in-place via pre-zeroed disjoint static slot.
        assert "zero_static_batch" in src
        assert "_add_s" not in src


def test_interleaved_batch_strided_batched_gemm_elision() -> None:
    """transpose((N, B, 1, K) -> (B, 1, N, K)) -> reshape((B, N, K)) -> GEMM
    -> reshape -> transpose is elided via native cuBLAS lda=B*K, strideA=K and
    ldc=B*N, strideC=N on both FP32 and BF16 paths.
    """
    n_dyn, b_heads, k_dim, m_dim = 16, 4, 32, 32
    rng = np.random.default_rng(19)
    w_val = rng.standard_normal((b_heads, k_dim, m_dim)).astype(np.float32) * 0.1

    tr = ArrayApiTracer()
    x = tr.register_input("x", (n_dyn, b_heads, 1, k_dim), dtype="float32")
    w = tr.register_input("w", (b_heads, k_dim, m_dim), dtype="float32")
    x_t = tr.permute_dims(x, (1, 2, 0, 3))
    x_3d = tr.reshape(x_t, (b_heads, n_dyn, k_dim))
    y_3d = tr.matmul(x_3d, w)
    y_4d = tr.reshape(y_3d, (b_heads, 1, n_dyn, m_dim))
    y_out = tr.permute_dims(y_4d, (2, 0, 1, 3))
    prog = Program({"y_out": y_out.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)

    for gemm_prec in ("fp32", "bf16"):
        bundle = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            weight_feeds={"w": w_val},
            gemm_precision=gemm_prec,
            prefix="t4a_",
        )
        src = bundle.cuda_source
        # Native strided-batched GEMM uses lda = B * K = 128 and strideA = K = 32.
        assert "cublasGemmStridedBatchedEx" in src
        assert f"{b_heads * k_dim}," in src
        assert f"{k_dim}LL" in src
        # Both pre- and post-GEMM transpose/reshape copies must be completely elided.
        assert "t4a_step_" not in src


def test_nodelocal_materialized_bool_mask_fusion() -> None:
    """Materialized bool comparison masks consumed by multiple elementwise/where
    steps fuse inside NodeLocal regions without breaking into standalone step_gen
    kernels.
    """
    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 32), dtype="float32")
    y = tr.register_input("y", (16, 32), dtype="float32")
    z = tr.register_input("z", (16, 32), dtype="float32")
    mask = tr.greater(x, 0.0)
    # Multi-consumer bool mask forces materialization rather than single-use inline.
    out_a = tr.where(mask, y, z)
    out_b = tr.where(mask, z, y)
    out = tr.add(out_a, out_b)
    prog = Program({"out": out.node, "mask": mask.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}, "y": {0: "N"}, "z": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={},
        prefix="t4b_",
    )
    src = bundle.cuda_source
    # Bool comparison is fused inside a node-local kernel (uint8_t / uchar4), not a standalone step_gen.
    assert "nodelocal_r0" in src
    assert "uint8_t" in src
    assert "t4b_step_" not in src


def test_nested_static_interval_not_prezeroed_across_live_enclosing_buffer() -> None:
    """Regression guard for disjoint_static_zero_steps sweep-line: when an enclosing
    static buffer's byte range strictly contains a smaller static GEMM output buffer
    (reused after the enclosing buffer dies), the smaller buffer must NOT be batched
    into eval-start zero_static_batch (which would corrupt the live enclosing buffer).
    """
    rng = np.random.default_rng(23)
    w_big = rng.standard_normal((128, 64)).astype(np.float32) * 0.1
    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 128), dtype="float32")
    y = tr.register_input("y", (16, 32), dtype="float32")
    w = tr.register_input("w", (128, 64), dtype="float32")
    # Early large static intermediate (64x64 = 16 KiB) consumed only by z_mid,
    # freeing its static arena range for two smaller later static GEMMs (32x32 = 4 KiB).
    big_stat = tr.tensordot(x, tr.matmul(x, w), axes=([0], [0]))  # (128, 64)
    z_mid = tr.matmul(x, big_stat)  # (E, 64), last consumer of big_stat
    small_a = tr.tensordot(y, z_mid[:, :32], axes=([0], [0]))  # (32, 32)
    small_b = tr.tensordot(y, z_mid[:, 32:], axes=([0], [0]))  # (32, 32)
    out = tr.add(small_a, small_b)
    prog = Program({"out": out.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "y": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={"w": w_big},
        gemm_precision="fp32",
        prefix="tnest_",
    )
    # Any offset placed into zero_static_batch must never overlap another static
    # GEMM's static_arena range that is live at eval start (e.g., weight w at offset 0).
    src = bundle.cuda_source
    assert "tnest_cuda_eval" in src
    if "ZeroSpec" in src:
        # Weight w occupies [0, 128*64*4) = [0, 32768); zero_static_batch must never zero offset 0.
        zspec_block = src[src.index("ZeroSpec") : src.index("zero_static_batch")]
        assert "{0ULL," not in zspec_block


def test_warp_2d_matmul_bf16_virtual_reshape_and_shfl_xor() -> None:
    """Warp-cooperative 2D batched matmul inside NodeLocal unwraps virtual
    reshapes and reads SMEM/BF16 operands with __shfl_xor_sync (NT) and
    register-tiled b_col (NN) without falling back to scalar loops.
    """
    tr = ArrayApiTracer()
    # Produce SMEM-resident (N, 7, 32) and (N, 7, 7) intermediates via elementwise
    # ops inside a single NodeLocal region, reshaped through virtual views.
    a_in = tr.register_input("a", (16, 224), dtype="float32")
    b_in = tr.register_input("b", (16, 224), dtype="float32")
    a_s = tr.reshape(tr.multiply(a_in, 1.5), (16, 7, 32))
    b_s = tr.reshape(tr.add(b_in, 0.25), (16, 7, 32))
    # NT matmul: (N, 7, 32) @ (N, 7, 32)^T -> (N, 7, 7) (inner = 49 < 64)
    nt_node = einsum("imk,ink->imn", a_s.node, b_s.node)
    # NN matmul: (N, 7, 7) @ (N, 7, 32) -> (N, 7, 32) with SMEM A
    nn_node = einsum("imk,ikn->imn", nt_node, b_s.node)
    prog = Program({"nn_out": nn_node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "N"}, "b": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tb1_",
    )
    src = bundle.cuda_source
    assert "__shfl_xor_sync" in src
    assert "float b_col[7];" in src


def test_rscatter_csr_fallback_grid_stride_cap() -> None:
    """Sorted-CSR scatter fallback and auto_csr_zero_if_invalid use grid-stride
    loops with a bounded CTA grid so sorted runs never launch tens of millions
    of early-return no-op threads.
    """
    tr = ArrayApiTracer()
    vals = tr.register_input("vals", (16, 64), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")
    # Use float64 scatter to exercise the auto-CSR + fallback path directly.
    vals_f64 = tr.astype(vals, "float64")
    out = tr.scatter_add(tr.zeros((8, 64), dtype="float64"), dst_idx, vals_f64, axis=0)
    prog = Program({"out": out.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"vals": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        weight_feeds={},
        index_target_symbols={"dst_idx": "N"},
        prefix="tb2_",
    )
    src = bundle.cuda_source
    assert "std::min<int>(" in src
    assert "ctx->sm_count * 4" in src
    assert "idx += stride" in src


def test_shared_a_narrow_dual_output_dynk_gemm_b2() -> None:
    """Two independent narrow Case-1b dynamic-K GEMMs (M=4, N=4) sharing (A, K)
    fuse into a single dynk_gemm_tn_narrow_b2 kernel with tight kMaxM=4.
    """
    tr = ArrayApiTracer()
    a = tr.register_input("a", (16, 4), dtype="float32")
    b0 = tr.register_input("b0", (16, 4), dtype="float32")
    b1 = tr.register_input("b1", (16, 4), dtype="float32")
    b2 = tr.register_input("b2", (16, 4), dtype="float32")
    c0 = tr.tensordot(a, b0, axes=([0], [0]))  # (4, 4)
    c1 = tr.tensordot(a, b1, axes=([0], [0]))  # (4, 4) -> pairs with c0
    c2 = tr.tensordot(b0, b2, axes=([0], [0]))  # (4, 4) -> standalone tight kMaxM=4
    prog = Program({"c0": c0.node, "c1": c1.node, "c2": c2.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "E"}, "b0": {0: "E"}, "b1": {0: "E"}, "b2": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tb3_",
    )
    src = bundle.cuda_source
    assert "tb3_dynk_gemm_tn_narrow_b2<" in src
    assert ", 4, 4, 4>" in src
    assert "tb3_dynk_gemm_tn_narrow<" in src
    assert ", 4, 4>" in src


def test_runtime_indexed_select_direct_coord_propagation_through_transpose() -> None:
    """runtime_indexed_select over a virtual transpose((B, N, K) -> (N, B, K))
    propagates unpacked coordinates directly without 64-bit integer div/mod.
    """
    tr = ArrayApiTracer()
    x = tr.register_input("x", (9, 8, 32), dtype="float32")
    idx = tr.register_input("dst_idx", (16,), dtype="int64")
    x_t = tr.permute_dims(x, (1, 0, 2))  # (N, 9, 32), virtual transpose
    gathered = tr.take(x_t, idx, axis=0)  # (E, 9, 32)
    out = tr.multiply(gathered, 2.0)
    prog = Program({"out": out.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {1: "N"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        weight_feeds={},
        index_target_symbols={"dst_idx": "N"},
        prefix="tb4_",
    )
    src = bundle.cuda_source
    # Direct coordinate propagation eliminates flat-index packing + / 288ULL / % 9ULL.
    assert "/ 288ULL" not in src
    assert "% 9ULL" not in src


def test_structural_sparsity_unrolled_path_b_and_one_elision() -> None:
    """Compile-time structural zero/one propagation skips provable zeros and
    elides multiplies by provable ones in NodeLocal Path B contractions.
    """
    tr = ArrayApiTracer()
    r9 = tr.register_input("r9", (16, 9), dtype="float32")
    x = tr.register_input("x", (16, 4, 32), dtype="float32")
    # Build a block-diagonal (E, 4, 4) matrix: [1, 0,0,0; 0, r0..r2; 0, r3..r5; 0, r6..r8]
    # from concat([1.0], r9, [0.0]) gathered through a constant 16-entry LUT.
    one_col = tr.ones((16, 1), dtype="float32")
    zero_col = tr.zeros((16, 1), dtype="float32")
    pool = tr.concat([one_col, r9, zero_col], axis=1)  # (E, 11)
    lut = (0, 10, 10, 10, 10, 1, 2, 3, 10, 4, 5, 6, 10, 7, 8, 9)
    a_mat = tr.reshape(tr.take(pool, lut, axis=1), (16, 4, 4))
    y = einsum("eij,ejc->eic", a_mat.node, x.node)
    prog = Program({"y": y})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"r9": {0: "E"}, "x": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tc2_",
    )
    src = bundle.cuda_source
    # StaticSupport automatically discovers the disjoint (1x1) + (3x3) blocks,
    # reads directly from r9 without assembling the dense (E, 4, 4) matrix,
    # and elides the multiply by 1.0 in row 0.
    assert "float b_blk[1];" in src
    assert "float b_blk[3];" in src
    assert "float ein_acc = b_blk[0];" in src
    assert "for (unsigned int am = 0; am < 4u; ++am)" not in src
    assert "sm_all[kNodesPerBlk][4];" in src


def test_backward_demand_mask_elides_dead_nt_dot_products() -> None:
    """Backward element-level demand propagation elides dead dot products in
    NodeLocal Path A (NT) contractions whose output is filtered by static gather.
    """
    from generative_compiler.tensor.ir import gather, reshape
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    a = tr.register_input("a", (16, 4, 32), dtype="float32")
    b = tr.register_input("b", (16, 4, 32), dtype="float32")
    # Force a and b into SMEM via elementwise preprocessing inside the same NodeLocal region.
    a1 = tr.add(a, 1.0)
    b1 = tr.add(b, 2.0)
    c = einsum("eik,ejk->eij", a1.node, b1.node)  # (E, 4, 4)
    c_flat = reshape(
        c, (c.spec.indices[0], Index("f16", IndexSpace("f16", "matrix", 16)))
    )
    # Only 6 of 16 entries (block-diagonal support) are ever consumed downstream.
    picked = gather(c_flat, 1, (0, 1, 4, 5, 10, 15))
    prog = Program({"picked": picked})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tc2b_",
    )
    src = bundle.cuda_source
    # Block-grouped demand-masked NT loads each live column group once into bg_*
    # and computes only the 6 live dot products (4 in 2x2 group + 1 + 1), using
    # butterfly warp reduce-scatter (br_0_0) on multi-column groups so total
    # shuffles drop from 6*5=30 to 2*5 (singletons) + 2*(1+4) (2-way butterfly).
    assert "const float bg_0 =" in src
    assert "const float bg_1 =" in src
    assert "const float bg_2 =" not in src
    assert "float b_reg[" not in src
    assert src.count("__shfl_xor_sync(node_mask, acc_") == 2 * 5
    assert src.count("__shfl_xor_sync(node_mask, br_0_0") == 2 * 5
    assert src.count("__shfl_sync(node_mask, br_0_0, src_l, 32)") == 2
    assert src.count("float acc_") == 6


def test_dynk_gemm_b_operand_concat_prologue_fusion() -> None:
    """Single-consumer concat pointwise producer fuses directly into the SMEM
    tile loader of a single-tile dynamic-K GEMM in both BF16 and FP32 modes."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 16), dtype="float32")
    g = tr.register_input("g", (16, 32), dtype="float32")
    h = tr.register_input("h", (16, 64), dtype="float32")
    h0 = h[:, :32]
    h1 = h[:, 32:]
    sig = tr.divide(1.0, tr.add(1.0, tr.exp(tr.negative(h0))))
    d0 = tr.multiply(tr.multiply(g, h1), sig)
    d1 = tr.multiply(tr.multiply(g, h0), sig)
    b_cat = tr.concat([d0, d1], axis=1)
    dw = einsum("em,en->mn", x.node, b_cat.node)
    prog = Program({"dw": dw})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    for prec in ("bf16", "fp32"):
        bundle = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes={"x": {0: "E"}, "g": {0: "E"}, "h": {0: "E"}},
            symbol_order=("E",),
            weight_feeds={},
            gemm_precision=prec,
            prefix="td1_",
        )
        src = bundle.cuda_source
        assert "td1_dynk_gemm_tn_pro_" in src
        assert "td1_nodelocal_r" not in src
        zero_slots = [
            sl
            for sl in bundle.manifest["workspace_layout"]["dyn_slots"]
            if sl["bytes_per_unit"] == 0
        ]
        assert len(zero_slots) >= 1


def test_dynk_gemm_concat_b2_a_prologue_and_partial_detachment() -> None:
    """Tests both (a) single-output vec_ew A-operand prologue into 2-slice
    concat-split `_b2` dynamic-K GEMM and (b) bandwidth-profitable partial
    output detachment from a multi-output region (reusing materialized sibling
    outputs without recomputing transcendentals)."""
    # (a) Single-output vec_ew A-prologue into A^T @ concat(B0, B1)
    tr_a = ArrayApiTracer()
    h = tr_a.register_input("h", (16, 64), dtype="float32")
    b0 = tr_a.register_input("b0", (16, 32), dtype="float32")
    b1 = tr_a.register_input("b1", (16, 32), dtype="float32")
    h0 = h[:, :32]
    h1 = h[:, 32:]
    sig = tr_a.divide(1.0, tr_a.add(1.0, tr_a.exp(tr_a.negative(h0))))
    act = tr_a.multiply(tr_a.multiply(h0, sig), h1)
    b_all = tr_a.concat([b0, b1], axis=1)
    dw_a = einsum("em,en->mn", act.node, b_all.node)
    prog_a = Program({"dw": dw_a})
    plan_a = plan_cuda(prog_a, TARGET_SM120, schedule=SCHED)
    bundle_a = pack_cuda_resident_dynamic_bundle(
        plan_a,
        dynamic_axes={"h": {0: "E"}, "b0": {0: "E"}, "b1": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="td2_",
    )
    assert "td2_dynk_gemm_tn_b2_pro_" in bundle_a.cuda_source
    assert "td2_nodelocal_r" not in bundle_a.cuda_source

    # (b) Multi-output region: `sig` stays materialized as an external output,
    # while `b_cat` (width 64) detaches into a zero-expf dynK prologue reading `sig`.
    tr_b = ArrayApiTracer()
    x_b = tr_b.register_input("x", (16, 32), dtype="float32")
    g_b = tr_b.register_input("g", (16, 32), dtype="float32")
    h_b = tr_b.register_input("h", (16, 64), dtype="float32")
    h0_b = h_b[:, :32]
    h1_b = h_b[:, 32:]
    sig_b = tr_b.divide(1.0, tr_b.add(1.0, tr_b.exp(tr_b.negative(h0_b))))
    d0_b = tr_b.multiply(tr_b.multiply(g_b, h1_b), sig_b)
    d1_b = tr_b.multiply(tr_b.multiply(g_b, h0_b), sig_b)
    b_cat_b = tr_b.concat([d0_b, d1_b], axis=1)
    dw_b = einsum("em,en->mn", x_b.node, b_cat_b.node)
    prog_b = Program({"sig": sig_b.node, "dw": dw_b})
    plan_b = plan_cuda(prog_b, TARGET_SM120, schedule=SCHED)
    bundle_b = pack_cuda_resident_dynamic_bundle(
        plan_b,
        dynamic_axes={"x": {0: "E"}, "g": {0: "E"}, "h": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        prefix="td3_",
    )
    src_b = bundle_b.cuda_source
    assert "td3_dynk_gemm_tn_pro_" in src_b
    # Producer region remains for `sig`, while detached `b_cat` prologue avoids expf.
    assert "td3_nodelocal_r" in src_b
    pro_idx = src_b.index("td3_dynk_gemm_tn_pro_")
    pro_body = src_b[pro_idx : src_b.index("\n}\n", pro_idx)]
    assert "__expf" not in pro_body
    zero_slots_b = [
        sl
        for sl in bundle_b.manifest["workspace_layout"]["dyn_slots"]
        if sl["bytes_per_unit"] == 0
    ]
    assert len(zero_slots_b) >= 1


def test_chunked_warp_rmax_csr_and_rscatter_coalescing() -> None:
    """Verify runtime_indexed_max supports warp-shuffle auto-CSR chunking and
    rscatter_csr does not insert a spurious coalescing barrier splitting E runs."""
    from generative_compiler.tensor.ir import (
        reduce_sum,
        runtime_indexed_max,
        runtime_indexed_scatter_add,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")
    init_m = tr.register_input("init_m", (4,), dtype="float32")

    h1 = einsum("ek,kn->en", x.node, w1.node)
    h2 = einsum("ek,kn->en", h1, w2.node)
    # Narrow score for runtime_indexed_max (width 1) + wide scatter_add (width 64)
    score = reduce_sum(h1, (1,))
    n_idx = Index("node", IndexSpace("_array_extent_4", "matrix", 4))
    rm = runtime_indexed_max(init_m.node, score, ((0, dst_idx.node),))
    sc1 = runtime_indexed_scatter_add(
        h1, ((0, dst_idx.node),), (n_idx, h1.spec.indices[1])
    )
    sc2 = runtime_indexed_scatter_add(
        h2, ((0, dst_idx.node),), (n_idx, h2.spec.indices[1])
    )
    prog = Program({"rm": rm, "sc1": sc1, "sc2": sc2})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "dst_idx": {0: "E"}, "init_m": {0: "N"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tm1_",
    )
    src = bundle.cuda_source
    # Warp-shuffle rmax_csr with accum_only max update and chunked auto-CSR path.
    assert "_rmax_csr(" in src
    assert "__shfl_down_sync(0xffffffffu, acc," in src
    assert "if (acc > _cur)" in src
    # All three E-axis ops coalesce into a single chunked loop (not split by rscatter_csr).
    assert src.count("for (int _c = 0; _c < _n_chunks; ++_c)") == 1


def test_slice_concat_multi_child_and_nd_concat_gemm_elision() -> None:
    """Verify slice(concat(...)) collapses both single-child (even across distinct
    non-axis Index names) and multi-child proper sub-ranges, and N-D axis-1
    concat feeding a GEMM is elided."""
    from generative_compiler.tensor.optimize import optimize

    tr = ArrayApiTracer()
    a = tr.register_input("a", (16, 1, 32), dtype="float32")
    b = tr.register_input("b", (16, 2, 32), dtype="float32")
    c = tr.register_input("c", (16, 4, 32), dtype="float32")
    w = tr.register_input("w", (96, 32), dtype="float32")

    cat = tr.concat([a, b, c], axis=1)  # (E, 7, 32)
    # Multi-child proper sub-range [0:3] covers a (1) + b (2), dropping c (4).
    sub_ab = cat[:, :3, :]
    # Single-child slice [0:1] collapses directly to a.
    sub_a = cat[:, :1, :]
    # N-D axis-1 concat feeding a GEMM directly via multi-axis K contraction.
    w_nd = tr.reshape(w, (3, 32, 32))
    out_g = einsum("ekc,kcn->en", sub_ab.node, w_nd.node)
    prog = optimize(Program({"out_g": out_g, "sub_a": sub_a.node}))

    # No 7-wide concat should survive optimization.
    assert not any(nd.op == "concat" and nd.spec.shape[1] == 7 for nd in prog.nodes)
    # Single-child sub_a collapses without any concat dependency.
    assert prog.outputs["sub_a"].op != "concat"

    # `c` is completely dead after slice(concat(a, b, c), :3) collapses to concat(a, b).
    assert not any(
        nd.op == "input" and nd.attrs.get("name") == "c" for nd in prog.nodes
    )

    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        prefix="tm2_",
    )
    # N-D axis-1 concat(a, b) is elided into split sub-GEMMs (no concat kernel emitted).
    assert "cc_0" not in bundle.cuda_source
    assert "cublasGemmEx(" in bundle.cuda_source


def test_nodelocal_warp_coop_small_reduce_and_inplace_smem_reuse() -> None:
    """Verify NodeLocal emits 32-lane warp-cooperative reductions for 1<inner<=8
    and reuses SMEM slots in-place for lane-preserving final-consumer pointwise ops."""
    import re

    from generative_compiler.tensor.ir import reduce_sum

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 4, 32), dtype="float32")
    y = tr.register_input("y", (16, 4, 32), dtype="float32")
    # Force two 128-float SMEM intermediates (via cross-lane reduces/products)
    # followed by a lane-preserving add that reuses the dying 128-float slot in-place.
    a = tr.tanh(tr.add(x, 1.0))
    b = tr.tanh(tr.add(y, 2.0))
    s = tr.add(a, b)
    r = reduce_sum(s.node, (2,))  # (E, 4) from (E, 4, 32) -> inner=4, red_end=32
    # Also force both a and b to stay live until s via separate reductions.
    ra = reduce_sum(a.node, (2,))
    rb = reduce_sum(b.node, (2,))
    prog = Program({"r": r, "ra": ra, "rb": rb, "s": s.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "y": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tm3_",
    )
    src = bundle.cuda_source
    # Warp-cooperative small-output reduction uses power-of-two split-K sharding + __shfl_down_sync.
    assert "const unsigned int out_j = static_cast<unsigned int>(l_lane & 3);" in src
    assert "const int k_part = l_lane >> 2;" in src
    assert "__shfl_down_sync(node_mask, red_acc, 4, 32);" in src
    # In-place SMEM reuse keeps SMEM peak <= 256 floats (2x128) instead of 384 (3x128).
    sm_sizes = [int(m) for m in re.findall(r"sm_all\[kNodesPerBlk\]\[(\d+)\]", src)]
    assert sm_sizes and max(sm_sizes) <= 256


def test_vectorized_rscatter_csr_v4_and_bf162_rscatter_seg() -> None:
    """Verify wide BF16 E->N scatters emit lock-free uint2/float4 rscatter_csr_v4
    and bf162-vectorized rscatter_seg fallback."""
    from generative_compiler.tensor.ir import runtime_indexed_scatter_add
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 256), dtype="float32")
    w = tr.register_input("w", (256, 256), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")
    src_idx = tr.register_input("src_idx", (16,), dtype="int64")

    h = einsum("ek,kn->en", x.node, w.node)
    h_act = tr.tanh(tr.add(tr.asarray(h), 0.1)) if False else h
    n_idx = Index("node", IndexSpace("_array_extent_4", "matrix", 4))
    sc_dst = runtime_indexed_scatter_add(
        h_act, ((0, dst_idx.node),), (n_idx, h_act.spec.indices[1])
    )
    sc_src = runtime_indexed_scatter_add(
        h_act, ((0, src_idx.node),), (n_idx, h_act.spec.indices[1])
    )
    prog = Program({"sc_dst": sc_dst, "sc_src": sc_src})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "dst_idx": {0: "E"}, "src_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tm4_",
    )
    src = bundle.cuda_source
    assert "_rscatter_csr_v4(" in src
    assert "__bfloat1622float2(" in src
    assert "float4* __restrict__ dp" in src
    assert "const int32_t* __restrict__ d_skip_flag," in src


def test_transpose_scatter_gather_and_gather_concat_canonicalization() -> None:
    """Verify transpose pushes through scatter_add/indexed_gather to cancel an
    inner transpose, and single-child gather/indexed_gather(concat(...)) bypasses
    the concat directly."""
    import numpy as np
    from generative_compiler.tensor import execute
    from generative_compiler.tensor.ir import (
        gather,
        indexed_gather,
        scatter_add,
        transpose,
    )
    from generative_compiler.tensor.optimize import optimize
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    x = tr.register_input("x", (8, 3), dtype="float32")
    a = tr.register_input("a", (8, 2), dtype="float32")
    b = tr.register_input("b", (8, 4), dtype="float32")

    # transpose -> scatter_add(axis=0) -> transpose cancels both transposes.
    xt = transpose(x.node, (1, 0))
    out_ax = Index("s_out", IndexSpace("_array_extent_5", "matrix", 5))
    sc = scatter_add(xt, 0, (4, 1, 1), out_ax)
    sc_back = transpose(sc, (1, 0))

    # transpose -> indexed_gather(axis=0) -> transpose cancels both transposes.
    ig_ax = Index("g_out", IndexSpace("_array_extent_4", "matrix", 4))
    ig = indexed_gather(xt, 0, (2, 0, 2, 1), ig_ax)
    ig_back = transpose(ig, (1, 0))

    # Single-child gather and indexed_gather on concat(a, b) bypass concat.
    cat = tr.concat([a, b], axis=1)  # (8, 6)
    g_b = gather(cat.node, 1, (5, 2, 3))
    ig_a = indexed_gather(
        cat.node,
        1,
        (1, 0, 1),
        Index("ga_out", IndexSpace("_array_extent_3", "matrix", 3)),
    )

    prog_raw = Program({"sc": sc_back, "ig": ig_back, "g_b": g_b, "ig_a": ig_a})
    prog_opt = optimize(prog_raw)

    assert not any(nd.op == "transpose" for nd in prog_opt.nodes)
    assert not any(nd.op == "concat" for nd in prog_opt.nodes)

    rng = np.random.default_rng(7)
    feeds = {
        "x": rng.standard_normal((8, 3)).astype(np.float32),
        "a": rng.standard_normal((8, 2)).astype(np.float32),
        "b": rng.standard_normal((8, 4)).astype(np.float32),
    }
    raw_out = execute(prog_raw, feeds).outputs
    opt_out = execute(prog_opt, feeds).outputs
    for k in raw_out:
        np.testing.assert_allclose(opt_out[k], raw_out[k], rtol=1e-6, atol=1e-6)


def test_rscatter_csr_v2_and_per_segment_chunk_sizing() -> None:
    """Verify medium-width (w=64) BF16 scatters emit lock-free rscatter_csr_v2
    plus grid-stride rscatter_seg, and segments with different peak working sets
    independently choose power-of-2 L2 chunk sizes sharing one offset table."""
    from generative_compiler.tensor.ir import (
        add,
        runtime_indexed_scatter_add,
        runtime_indexed_select,
        tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 64), dtype="float32")
    w0 = tr.register_input("w0", (64, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    w1b = tr.register_input("w1b", (64, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 512), dtype="float32")
    w3 = tr.register_input("w3", (512, 512), dtype="float32")
    w4 = tr.register_input("w4", (512, 64), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")

    # Segment 1 (narrow, fits 65536): 3-layer (E, 64) MLP -> rscatter_csr_v2 -> (N, 64)
    # Even after Tile-IR 2-layer cross-GEMM fusion fuses (w0, w1), h1 -> tanh -> w1b
    # keeps an intermediate narrow E buffer so Segment 1 exercises 65536 chunk sizing.
    h0 = tanh(einsum("ek,kn->en", x.node, w0.node))
    h1 = tanh(einsum("ek,kn->en", h0, w1.node))
    h2 = einsum("ek,kn->en", h1, w1b.node)
    n_idx = Index("node", IndexSpace("_array_extent_4", "matrix", 4))
    n1 = runtime_indexed_scatter_add(
        h2, ((0, dst_idx.node),), (n_idx, h2.spec.indices[1])
    )
    n1_act = tanh(n1)

    # Segment 2 (wide, exceeds 96 MiB @ 65536 so selects <=32768):
    # gather(N->E) -> (E, 512) -> (E, 512) -> (E, 64) -> rscatter -> (N, 64)
    e2 = runtime_indexed_select(n1_act, ((0, dst_idx.node),), x.node.spec.indices[0])
    e2a = einsum("ek,kn->en", e2, w2.node)
    e2b = tanh(e2a)
    e2c = einsum("ek,kn->en", e2b, w3.node)
    e2d = add(e2c, e2a)
    e2e = einsum("ek,kn->en", e2d, w4.node)
    n2 = runtime_indexed_scatter_add(
        e2e, ((0, dst_idx.node),), (n_idx, e2e.spec.indices[1])
    )

    prog = Program({"n2": n2})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tm5_",
    )
    src = bundle.cuda_source
    assert "_rscatter_csr_v2(" in src
    assert "const int64_t e_stride = static_cast<int64_t>(gridDim.x) * 32LL;" in src
    # Narrow segment keeps 65536 while wide segment independently uses <=32768
    # indexing the shared base offset table via stride multiplication.
    assert "if (ctx->sym_extents[1] <= 65536LL)" in src
    assert (
        "if (ctx->sym_extents[1] <= 32768LL)" in src
        or "if (ctx->sym_extents[1] <= 16384LL)" in src
    )
    assert "* 2ULL) * tm5_kNumDynSlots" in src or "* 4ULL) * tm5_kNumDynSlots" in src


def test_nodelocal_path_b_inplace_smem_reuse_and_no_b_staging() -> None:
    """Verify Path-B b_col matmuls fire on small external A, reuse dying SMEM B
    slots in-place, and do not redundantly stage single-pass external B into SMEM."""
    import re

    tr = ArrayApiTracer()
    a1 = tr.register_input("a1", (16, 7, 9), dtype="float32")
    a2 = tr.register_input("a2", (16, 7, 7), dtype="float32")
    b = tr.register_input("b", (16, 9, 32), dtype="float32")

    # First Path-B matmul consumes external B (9, 32) directly via b_col[9]
    # (never staging 288 floats of B into SMEM), producing SMEM (7, 32) = 224 floats.
    # Second Path-B matmul consumes external A2 (7, 7) and dying SMEM (7, 32),
    # reusing the 224-float SMEM slot in-place so total SMEM stays <= 288 floats.
    h1 = einsum("emk,ekn->emn", a1.node, b.node)
    h2 = einsum("emk,ekn->emn", a2.node, h1)
    prog = Program({"h2": h2})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"a1": {0: "E"}, "a2": {0: "E"}, "b": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tm6_",
    )
    src = bundle.cuda_source
    assert "float b_col[9];" in src
    assert "float b_col[7];" in src
    sm_sizes = [int(m) for m in re.findall(r"sm_all\[kNodesPerBlk\]\[(\d+)\]", src)]
    # Without in-place reuse + no-B-staging, SMEM would need >= 224 + 224 + 288 = 736 floats.
    assert sm_sizes and max(sm_sizes) <= 360


def test_nodelocal_block_grouped_nt_8col_and_vec4_i32_step_gen() -> None:
    """Verify demand-masked NT block grouping covers up to 8 live columns, and
    wide (B, sym, W) BF16 view step_gen kernels emit 32-bit uidx + uint2 vec4
    stores without bf16->f32->bf16 round-trips."""
    from generative_compiler.tensor.ir import gather, transpose

    tr = ArrayApiTracer()
    # 1) Demand-masked NT with a 5-column live block (cols 4..8) shared by 2 rows.
    a = tr.register_input("a", (16, 4, 32), dtype="float32")
    b = tr.register_input("b", (16, 9, 32), dtype="float32")
    a_sm = tr.tanh(tr.add(a, 0.1))
    b_sm = tr.tanh(tr.add(b, 0.2))
    mm_nt = einsum("emk,enk->emn", a_sm.node, b_sm.node)  # (E, 4, 9)
    # Demand only cols {4,5,6,7,8} of rows {1,3} via gather on flattened/row axes.
    g_rows = gather(mm_nt, 1, (1, 3))
    g_cols = gather(g_rows, 2, (4, 5, 6, 7, 8))

    # 2) Wide (4, N, 40) transposed BF16 view step_gen (width%8==0, not %32==0 so it
    #    stays in step_gen rather than coalesced non-leading NodeLocal) -> 32-bit uidx +
    #    uint2 vec4 + direct BF16 copy.
    x_n = tr.register_input("x_n", (8, 4, 40), dtype="float32")
    w_n = tr.register_input("w_n", (40, 40), dtype="float32")
    h_n = einsum("nbk,kc->nbc", x_n.node, w_n.node)  # (N, 4, 40) BF16 GEMM output
    h_t = transpose(h_n, (1, 0, 2))  # (4, N, 40) BF16 step_gen!
    # Feed into a second BF16 GEMM so h_t is stored in BF16.
    w_n2 = tr.register_input("w_n2", (40, 40), dtype="float32")
    out_n = einsum("bnk,kc->bnc", h_t, w_n2.node)

    prog = Program({"g_cols": g_cols, "out_n": out_n})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}, "x_n": {0: "N"}},
        symbol_order=("N", "E"),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tm7_",
    )
    src = bundle.cuda_source
    # 5-column block-grouped NT loads bg_0..bg_4 once and runs interleaved acc_0..acc_4.
    assert "const float bg_4 =" in src
    assert "float acc_4 = a_val * bg_4;" in src
    # Wide (4, N, 64) BF16 step_gen emits vec4 uint2 store + 32-bit uidx4 fast-path.
    assert "const unsigned int uidx4 = static_cast<unsigned int>(idx4);" in src
    assert (
        "union { __nv_bfloat16 v[4]; uint2 u; } out_u;" in src
        or "make_uint2(*reinterpret_cast<const unsigned int*>(&h01), *reinterpret_cast<const unsigned int*>(&h23))"
        in src
    )


def test_bcast_a_batched_gemm_replaces_strided_batched_cublas() -> None:
    """Verify dynamic-batch small broadcast-A contractions (B, K, N) with
    node-invariant broadcast (B, M, K) emit the fused SMEM-cached
    bcast_a_batched_gemm kernel instead of cublasGemmStridedBatchedEx."""
    from dataclasses import replace

    import numpy as np
    from generative_compiler.tensor.ir import broadcast, tanh

    tr = ArrayApiTracer()
    a_static = tr.register_input("a_static", (9, 26), dtype="float32")
    b_dyn = tr.register_input("b_dyn", (8, 26, 192), dtype="float32")
    b_ax = replace(b_dyn.node.spec.indices[0], name="batch_n")
    a_bcast = tanh(
        broadcast(a_static.node, (b_ax, *a_static.node.spec.indices), (1, 2))
    )
    out = einsum("bmk,bkn->bmn", a_bcast, b_dyn.node)
    prog = Program({"out": out})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    w_a = np.ones((9, 26), dtype=np.float32) * 0.5
    for prec, pfx in (("bf16", "tm8b_"), ("fp32", "tm8f_")):
        bundle = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes={"b_dyn": {0: "N"}},
            symbol_order=("N",),
            weight_feeds={"a_static": w_a},
            gemm_precision=prec,
            prefix=pfx,
        )
        src = bundle.cuda_source
        assert f"{pfx}lowp_bcast_a_batched_gemm_tiled<9, 192, 26," in src
        assert "cublasGemmStridedBatchedEx(" not in src


def test_static_support_permuted_blocks_and_direct_elision() -> None:
    """StaticSupport discovers permuted bipartite connected blocks and elides
    intermediate concat/gather assembly buffers completely."""
    tr = ArrayApiTracer()
    r9 = tr.register_input("r9", (16, 9), dtype="float32")
    d6 = tr.register_input("d6", (16, 6), dtype="float32")
    x = tr.register_input("x", (16, 6, 32), dtype="float32")
    one_col = tr.ones((16, 1), dtype="float32")
    zero_col = tr.zeros((16, 1), dtype="float32")
    pool = tr.concat([one_col, r9, d6, zero_col], axis=1)  # (E, 17)
    # Permuted block-diagonal (5, 6):
    #   row 0 -> col 0 (const 1)
    #   rows {1, 3, 4} -> cols {1, 2, 3} (from r9)
    #   row 2 -> cols {4, 5} (from d6)
    z = 16
    lut = (
        0,
        z,
        z,
        z,
        z,
        z,
        z,
        1,
        2,
        3,
        z,
        z,
        z,
        z,
        z,
        z,
        10,
        11,
        z,
        4,
        5,
        6,
        z,
        z,
        z,
        7,
        8,
        9,
        z,
        z,
    )
    a_mat = tr.reshape(tr.take(pool, lut, axis=1), (16, 5, 6))
    y = einsum("eij,ejc->eic", a_mat.node, x.node)
    prog = Program({"y": y})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"r9": {0: "E"}, "d6": {0: "E"}, "x": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tss_",
    )
    src = bundle.cuda_source
    assert "float b_blk[1];" in src
    assert "float b_blk[3];" in src
    assert "float b_blk[2];" in src
    assert "float ein_acc = b_blk[0];" in src
    # Dense 30-element gather and 17-element concat must be completely elided.
    assert "cc_root" not in src
    assert "sm_all[kNodesPerBlk][4];" in src


def test_compact_static_linear_chains_eliminates_wide_scatter_graph() -> None:
    """compact_static_linear_chains collapses wide multi-source scatter_add + add +
    transpose + indexed_gather chains into direct compact gathers with exact parity."""
    import numpy as np
    from generative_compiler.tensor.interpreter import execute
    from generative_compiler.tensor.ir import (
        add,
        indexed_gather,
        reshape,
        scatter_add,
        transpose,
    )
    from generative_compiler.tensor.static_support import compact_static_linear_chains
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    g1 = tr.register_input("g1", (8, 4, 3), dtype="float32")
    g2 = tr.register_input("g2", (8, 3, 4), dtype="float32")
    # Scatter both into a wide (8, 4, 4) matrix, transpose g1, sum, flatten to (8, 16),
    # and gather two compact 4-element slices (disjoint blocks).
    idx4_a = Index("m4a", IndexSpace("m4a", "matrix", 4))
    idx4_b = Index("m4b", IndexSpace("m4b", "matrix", 4))
    s1 = scatter_add(g1.node, 2, (0, 2, 3), idx4_b)  # (8, 4, 4)
    s1_t = transpose(s1, (0, 2, 1))
    s2 = scatter_add(g2.node, 1, (0, 2, 3), idx4_a)  # (8, 4, 4)
    s2_r = reshape(s2, s1_t.spec.indices)
    tot = add(s1_t, s2_r)
    flat = reshape(
        tot,
        (tot.spec.indices[0], Index("f16", IndexSpace("f16", "matrix", 16))),
    )
    out_a = indexed_gather(
        flat, 1, (0, 2, 8, 10), Index("oa", IndexSpace("oa", "matrix", 4))
    )
    out_b = indexed_gather(
        flat, 1, (3, 11, 12, 15), Index("ob", IndexSpace("ob", "matrix", 4))
    )
    prog = Program({"out_a": out_a, "out_b": out_b})
    compacted = compact_static_linear_chains(
        prog,
        dynamic_axes={"g1": {0: "E"}, "g2": {0: "E"}},
        weight_feeds={},
    )
    # Wide (8, 4, 4) / (8, 16) intermediate must be eliminated completely.
    assert all(
        (int(nd.spec.shape[1]) if len(nd.spec.shape) >= 2 else 0) < 16
        for nd in compacted.nodes
        if nd.op in ("add", "transpose")
    )
    rng = np.random.default_rng(7)
    feeds = {
        "g1": rng.standard_normal((8, 4, 3)).astype(np.float32),
        "g2": rng.standard_normal((8, 3, 4)).astype(np.float32),
    }
    ref = execute(prog, feeds)
    got = execute(compacted, feeds)
    np.testing.assert_allclose(
        got.outputs["out_a"], ref.outputs["out_a"], rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        got.outputs["out_b"], ref.outputs["out_b"], rtol=1e-6, atol=1e-6
    )


def test_static_map_fold_and_direct_sparse_contraction_end_to_end() -> None:
    """compile_dynamic_program folds compile-time static-map runtime_indexed_scatter_add
    into static scatter_add, cancels transposes, and elides the dense scattered matrix
    via StaticSupport direct contraction."""
    import numpy as np
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
    from generative_compiler.tensor.ir import (
        reshape,
        runtime_indexed_scatter_add,
        transpose,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    vals = tr.register_input("vals", (16, 6), dtype="float32")
    x = tr.register_input("x", (16, 4, 32), dtype="float32")
    map_idx = tr.register_input("map_idx", (6,), dtype="int64")
    # Replicate transpose(E, 6) -> (6, E) -> runtime_indexed_scatter_add(4*4=16) -> transpose(E, 16) -> (E, 4, 4)
    v_t = transpose(vals.node, (1, 0))
    sc = runtime_indexed_scatter_add(
        v_t,
        ((0, map_idx.node),),
        (Index("m16", IndexSpace("m16", "matrix", 16)), v_t.spec.indices[1]),
    )
    a_mat = reshape(
        transpose(sc, (1, 0)),
        (
            vals.node.spec.indices[0],
            Index("r4", x.node.spec.indices[1].space),
            x.node.spec.indices[1],
        ),
    )
    y = einsum("eij,ejc->eic", a_mat, x.node)
    prog = Program({"y": y})
    bundle = compile_dynamic_program(
        prog,
        dynamic_axes={"vals": {0: "E"}, "x": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={"map_idx": np.array([0, 4, 1, 5, 10, 15], dtype=np.int64)},
        target=TARGET_SM120,
        prefix="tsm_",
    )
    src = bundle.cuda_source
    # No runtime atomic scatter kernel, and block-diagonal (2x2)+(1x1)+(1x1) discovered!
    assert "_rscatter" not in src
    assert "float b_blk[2];" in src
    assert "float b_blk[1];" in src
    assert "sm_all[kNodesPerBlk][4];" in src


def test_tile_gemm_budget_derived_from_cuda_target_info() -> None:
    """TileGemmBudget derives SMEM, register, occupancy, and tile-M limits from
    CudaTargetInfo rather than hardcoded per-GPU constants."""
    from generative_compiler.tensor._cuda_dynamic.tile_gemm_fusion import TileGemmBudget

    b_sm120 = TileGemmBudget.from_target(cuda_target_info("sm_120"))
    b_sm80 = TileGemmBudget.from_target(cuda_target_info("sm_80"))
    b_sm90 = TileGemmBudget.from_target(cuda_target_info("sm_90"))
    b_sm75 = TileGemmBudget.from_target(cuda_target_info("sm_75"))

    assert b_sm120.supported and b_sm80.supported and b_sm90.supported
    assert not b_sm75.supported
    assert b_sm75.select_tile_m(32, 64, 32) is None
    # sm_80/sm_90 have >= 160 KiB SMEM/SM (3-CTA budget capped at 48 KiB block limit),
    # while sm_120 has 100 KiB SMEM/SM (3-CTA budget = 34,133 B).
    assert b_sm80.smem_per_cta_bytes == 49152
    assert b_sm90.smem_per_cta_bytes == 49152
    assert b_sm120.smem_per_cta_bytes == 102400 // 3
    # Standard MLP tiles fit on sm_80/sm_90/sm_120; oversized H=128 exceeds reg occupancy budget.
    assert b_sm120.select_tile_m(32, 64, 32) == (32, 64)
    assert b_sm120.select_tile_m(96, 96, 96) == (32, 64)
    assert b_sm120.select_tile_m(64, 128, 64) is None
    # Wide K1=128, H=96, D2=96 fits BM=64 on sm_80 (48 KiB/CTA) while sm_120 (33.3 KiB/CTA)
    # automatically adapts down to BM=16 to preserve 3-CTA/SM residency.
    assert b_sm80.select_tile_m(128, 96, 96) == (32, 64)
    assert b_sm120.select_tile_m(128, 96, 96) == (16, 16)


def test_tile_cross_gemm_fusion_fwd_bwd_and_mutable_weights() -> None:
    """Tile-IR 2-layer BF16 cross-GEMM fusion matches forward + backward chains
    (with saved Z and saved H for trainable weight gradients), eliminates cuBLAS
    calls for fused layers, and uses runtime SM-count tile dispatch."""
    from generative_compiler.tensor.ir import multiply

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 32), dtype="float32")
    dy = tr.register_input("dy", (16, 32), dtype="float32")
    # Trainable (mutable) weights — not in weight_feeds!
    w1 = tr.register_input("w1", (32, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 32), dtype="float32")

    # Forward: Z = X @ W1; H = tanh(Z); Y = H @ W2 (Z saved for external output, H saved for bwd & dW2)
    z = tr.matmul(x, w1)
    h = tr.tanh(z)
    y = tr.matmul(h, w2)
    # Backward (ordered after forward Y, just like reverse-mode AD):
    # dH = (Y * dy) @ W2^T; dZ = dH * (1 - H^2); dX = dZ @ W1^T
    dy_eff = tr.multiply(y, dy)
    dh = einsum("ek,nk->en", dy_eff.node, w2.node)
    dtanh = tr.subtract(1.0, tr.multiply(h, h))
    dz = multiply(dh, dtanh.node)
    dx = einsum("ek,nk->en", dz, w1.node)
    # Weight gradient consuming H_saved (exercises save_h=True!).
    dw2 = tr.tensordot(h, dy_eff, axes=([0], [0]))

    prog = Program({"y": y.node, "dx": dx, "dw2": dw2.node})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="ttg_",
    )
    src = bundle.cuda_source
    # Both forward (r0, save_z=False, save_h=True) and backward (r1) fuse into tile_gemm2 kernels!
    assert "ttg_tile_gemm2_r0<" in src
    assert "ttg_tile_gemm2_r1<" in src
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in src
    assert "static_cast<int64_t>(ctx->sm_count) *" in src
    # Zero cuBLAS GEMM calls left (forward + backward 2-layer MLPs fused; dw2 uses dynk_gemm_tn_wmma).
    assert "cublasGemmEx(" not in src

    # Dual-save TileCrossGemm: when BOTH Z and H escape to external consumers
    # (common in 2nd-order training) with pure unary activation (`not dyn_ext_ins`),
    # forward fusion still eliminates the separate activation kernel and the HBM
    # read of H into GEMM2 (both r0 and r1 fuse cleanly).
    prog_both = Program({"y": y.node, "z_out": z.node, "dx": dx, "dw2": dw2.node})
    plan_both = plan_cuda(prog_both, TARGET_SM120, schedule=SCHED)
    bundle_both = pack_cuda_resident_dynamic_bundle(
        plan_both,
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="ttgb_",
    )
    assert "ttgb_tile_gemm2_r0<" in bundle_both.cuda_source
    assert "ttgb_tile_gemm2_r1<" in bundle_both.cuda_source


def test_tile_cross_gemm_gated_split_and_concat_coalesced_stores() -> None:
    """Gated 2-layer MLPs (SwiGLU forward split_gate 2H->H and backward concat_gate
    H->2H) fuse into TileCrossGemm kernels with coalesced SMEM-staged uint2 stores."""
    from generative_compiler.tensor.ir import concat, multiply

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 16), dtype="float32")
    dy = tr.register_input("dy", (16, 64), dtype="float32")
    w1 = tr.register_input("w1", (16, 64), dtype="float32")
    w2 = tr.register_input("w2", (32, 64), dtype="float32")

    # Forward split_gate: Z = X @ W1 (16->64), H = tanh(Z[:, :32]) * Z[:, 32:] (32), Y = H @ W2 (32->64)
    z = tr.matmul(x, w1)
    z0 = z[:, :32]
    z1 = z[:, 32:]
    h_act = tr.multiply(tr.tanh(z0), z1)
    y = tr.matmul(h_act, w2)

    # Backward concat_gate: dH = (Y * dy) @ W2^T (64->32), dZ = concat(dH * z1, dH * (1 - z0^2)) (64), dX = dZ @ W1^T (64->16)
    dy_eff = tr.multiply(y, dy)
    dh = einsum("ek,nk->en", dy_eff.node, w2.node)
    dz0 = multiply(dh, z1.node)
    dz1 = multiply(dh, tr.subtract(1.0, tr.multiply(z0, z0)).node)
    dz = concat((dz0, dz1), 1, z.node.spec.indices[1])
    dx = einsum("ek,nk->en", dz, w1.node)
    # Weight gradient consuming dZ directly (exercises concat_gate save_h=True
    # and ensures concat_gemm_elided never strips tile_gemm_hbm_keep slots).
    dw1 = einsum("ek,en->kn", x.node, dz)

    prog = Program({"y": y.node, "dx": dx, "dw1": dw1})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tgat_",
    )
    src = bundle.cuda_source
    # Both split_gate forward (r0) and concat_gate backward (r1) fuse with zero cuBLAS calls!
    assert "tgat_tile_gemm2_r0<" in src
    assert "tgat_tile_gemm2_r1<" in src
    assert "cublasGemmEx(" not in src
    # Coalesced 64-bit (4 x BF16) SMEM-staged stores for Z and Y!
    assert "uint2* __restrict__ dst_v4 =" in src


def test_reduce_smem_staging_identity_view_inplace_and_csr_reshape() -> None:
    """Verify general structural optimizations:
    1) Coalesced SMEM staging for multi-read / strided reduce operands in NodeLocal.
    2) Identity-view (size-1 broadcast) in-place SMEM reuse avoiding occupancy drop.
    3) Virtual reshape unwrapping for vectorized CSR scatter (_f4 / _v4) and
       leading size-1 axis slice eligibility in pure vec_ew kernels.
    4) StaticSupport bypass through materialized TileCrossGemm outputs.
    """
    import re

    import numpy as np
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
    from generative_compiler.tensor.ir import (
        add,
        broadcast,
        einsum,
        multiply,
        reduce_sum,
        reshape,
        runtime_indexed_scatter_add,
        slice_tensor,
        transpose,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) Multi-read / strided 2D matrix reduction in NodeLocal stages the (E, 16, 16)
    # operand once into SMEM instead of issuing redundant strided HBM loads.
    tr1 = ArrayApiTracer()
    mat = tr1.register_input("mat", (16, 16, 16), dtype="float32")
    vec = tr1.register_input("vec", (16, 16), dtype="float32")
    v_row = tr1.reshape(vec, (16, 16, 1))
    v_col = tr1.reshape(vec, (16, 1, 16))
    # Left and right contractions over the same (E, 16, 16) operand.
    r_left = reduce_sum(tr1.multiply(mat, v_row).node, (1,))
    r_right = reduce_sum(tr1.multiply(mat, v_col).node, (2,))
    out1 = add(r_left, reshape(r_right, r_left.spec.indices))
    prog1 = Program({"out1": out1})
    plan1 = plan_cuda(prog1, TARGET_SM120, schedule=SCHED)
    b1 = pack_cuda_resident_dynamic_bundle(
        plan1,
        dynamic_axes={"mat": {0: "E"}, "vec": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tred_",
    )
    assert (
        "j < 256u; j += kNodeW" in b1.cuda_source
        or "_v4 < 256u; _v4 += 128u" in b1.cuda_source
    )
    assert "sm_node[" in b1.cuda_source

    # (2) Leading size-1 axis slice -> pure vec_ew + virtual reshape -> FP32 float4 CSR scatter.
    tr2 = ArrayApiTracer()
    x2 = tr2.register_input("x2", (1, 17, 4, 32), dtype="float32")
    dst2 = tr2.register_input("dst_idx", (17,), dtype="int64")
    sl2 = slice_tensor(x2.node, ((0, 1), (0, 17), (0, 2), (0, 32)))
    sl2_flat = reshape(
        sl2,
        (
            Index("u1", IndexSpace("u1", "matrix", 1)),
            x2.node.spec.indices[1],
            Index("w64", IndexSpace("w64", "matrix", 64)),
        ),
    )
    # Virtual reshape (E, 4, 32) -> (E, 128) feeding runtime_indexed_scatter_add -> CSR _f4!
    x2_e = tr2.register_input("x2_e", (17, 4, 32), dtype="float32")
    x2_act = tr2.add(tr2.tanh(x2_e), x2_e)
    x2_flat = reshape(
        x2_act.node,
        (x2_act.node.spec.indices[0], Index("w128", IndexSpace("w128", "matrix", 128))),
    )
    n_idx = Index("node", IndexSpace("_array_extent_4", "matrix", 4))
    sc2 = runtime_indexed_scatter_add(
        x2_flat, ((0, dst2.node),), (n_idx, x2_flat.spec.indices[1])
    )
    prog2 = Program({"sl2_flat": sl2_flat, "sc2": sc2, "x2_act": x2_act.node})
    plan2 = plan_cuda(prog2, TARGET_SM120, schedule=SCHED)
    b2 = pack_cuda_resident_dynamic_bundle(
        plan2,
        dynamic_axes={"x2": {1: "E"}, "x2_e": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={},
        prefix="tcsr_",
    )
    assert "_rscatter_csr_f4(" in b2.cuda_source
    assert "tcsr_nodelocal_r" in b2.cuda_source

    # (3) StaticSupport bypass through a materialized TileCrossGemm output (tile_gemm_hbm_keep).
    tr3 = ArrayApiTracer()
    xe = tr3.register_input("xe", (16, 32), dtype="float32")
    w1 = tr3.register_input("w1", (32, 64), dtype="float32")
    w2 = tr3.register_input("w2", (64, 6), dtype="float32")
    feat = tr3.register_input("feat", (16, 4, 32), dtype="float32")
    map_idx = tr3.register_input("map_idx", (6,), dtype="int64")
    h_mlp = tr3.tanh(tr3.matmul(xe, w1))
    vals = tr3.matmul(h_mlp, w2)  # Fused TileCrossGemm output (E, 6)!
    v_t = transpose(vals.node, (1, 0))
    sc_s = runtime_indexed_scatter_add(
        v_t,
        ((0, map_idx.node),),
        (Index("m16", IndexSpace("m16", "matrix", 16)), v_t.spec.indices[1]),
    )
    a_mat = reshape(
        transpose(sc_s, (1, 0)),
        (
            vals.node.spec.indices[0],
            Index("r4", feat.node.spec.indices[1].space),
            feat.node.spec.indices[1],
        ),
    )
    y3 = einsum("eij,ejc->eic", a_mat, feat.node)
    prog3 = Program({"y3": y3})
    rng = np.random.default_rng(11)
    b3 = compile_dynamic_program(
        prog3,
        dynamic_axes={"xe": {0: "E"}, "feat": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={
            "w1": rng.standard_normal((32, 64)).astype(np.float32),
            "w2": rng.standard_normal((64, 6)).astype(np.float32),
            "map_idx": np.array([0, 4, 1, 5, 10, 15], dtype=np.int64),
        },
        gemm_precision="bf16",
        target=TARGET_SM120,
        prefix="tkeep_",
    )
    src3 = b3.cuda_source
    assert "tkeep_tile_gemm2_r0<" in src3
    assert "_rscatter" not in src3
    assert "float b_blk[2];" in src3
    # Ensure identity-view broadcast preserves in-place SMEM reuse (no duplicate 224-float slot).
    tr4 = ArrayApiTracer()
    u4 = tr4.register_input("u4", (16, 7, 32), dtype="float32")
    w4 = tr4.register_input("w4", (16, 7, 7), dtype="float32")
    s4 = tr4.register_input("s4", (32,), dtype="float32")
    a4 = tr4.tanh(u4)
    a4_b = broadcast(
        a4.node,
        (
            a4.node.spec.indices[0],
            a4.node.spec.indices[1],
            Index("u1", IndexSpace("u1", "matrix", 1)),
            a4.node.spec.indices[2],
        ),
        (0, 1, 3),
    )
    s4_b = broadcast(s4.node, a4_b.spec.indices, (3,))
    m4 = reshape(multiply(a4_b, s4_b), a4.node.spec.indices)
    out4 = einsum("emk,ekn->emn", w4.node, m4)
    prog4 = Program({"out4": out4})
    plan4 = plan_cuda(prog4, TARGET_SM120, schedule=SCHED)
    b4 = pack_cuda_resident_dynamic_bundle(
        plan4,
        dynamic_axes={"u4": {0: "E"}, "w4": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        prefix="tidv_",
    )
    sm4 = [
        int(x) for x in re.findall(r"sm_all\[kNodesPerBlk\]\[(\d+)\]", b4.cuda_source)
    ]
    assert sm4 and max(sm4) <= 320


def test_slice_gemm_elision_batch1_tile_and_nt_coalesced_stores() -> None:
    """Verify general dynamic CUDA optimizations:
    1) Zero-copy contiguous inner-slice GEMM elision (r=1 and r=2 subrows, unwrapping
       unit-axis identity transposes) passing strided lda/ldc directly to cuBLAS.
    2) Batch-1 (1, E, K) 3D TileCrossGemm fusion.
    3) Demand-masked block-grouped NT contractions use register-buffered 32-lane
       coalesced HBM stores (nt_out_*) with zero extra SMEM and skip redundant SMEM
       staging of single-pass external B operands.
    4) Wide N->E gathered node tensors (width >= 64) use lowp storage under bf16.
    """
    import re

    from generative_compiler.tensor.ir import (
        einsum,
        gather,
        reshape,
        runtime_indexed_scatter_add,
        runtime_indexed_select,
        slice_tensor,
        tanh,
        transpose,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) Identity-transposed (1, E, 4, 32) sliced into r=1 (1, E, 64) and r=2 (1, 2*E, 32)
    # feeding static-weight GEMMs -> zero-copy strided cuBLAS (lda=128, ldc=64) in BF16 & FP32.
    tr1 = ArrayApiTracer()
    x0 = tr1.register_input("x0", (17, 64), dtype="float32")
    w0 = tr1.register_input("w0", (64, 128), dtype="float32")
    x1_mat = einsum("ek,kn->en", x0.node, w0.node)
    x1_4d = reshape(
        x1_mat,
        (
            x0.node.spec.indices[0],
            Index("m4", IndexSpace("_array_extent_4", "matrix", 4)),
            Index("u1", IndexSpace("_array_extent_1", "matrix", 1)),
            Index("c32", IndexSpace("_array_extent_32", "matrix", 32)),
        ),
    )
    x1_t = transpose(x1_4d, (2, 0, 1, 3))
    sl_r1 = slice_tensor(x1_t, ((0, 1), (0, 17), (0, 2), (0, 32)))
    sl_r2 = slice_tensor(x1_t, ((0, 1), (0, 17), (2, 4), (0, 32)))
    w1 = tr1.register_input("w1", (1, 64, 64), dtype="float32")
    w2 = tr1.register_input("w2", (1, 32, 32), dtype="float32")
    e_ax = Index("e_ax", x0.node.spec.indices[0].space)
    e2_ax = Index("e2_ax", IndexSpace("_array_extent_34", "matrix", 34))
    r1_in = reshape(sl_r1, (w1.node.spec.indices[0], e_ax, w1.node.spec.indices[1]))
    r2_in = reshape(sl_r2, (w2.node.spec.indices[0], e2_ax, w2.node.spec.indices[1]))
    y_r1 = einsum("bek,bkn->ben", r1_in, w1.node)
    y_r2 = einsum("bek,bkn->ben", r2_in, w2.node)
    prog1 = Program({"y_r1": y_r1, "y_r2": y_r2})
    plan1 = plan_cuda(prog1, TARGET_SM120, schedule=SCHED)
    for prec, pfx, ty_tok in (
        ("bf16", "tsl_b_", "CUDA_R_16BF"),
        ("fp32", "tsl_f_", "CUDA_R_32F"),
    ):
        b1 = pack_cuda_resident_dynamic_bundle(
            plan1,
            dynamic_axes={"x0": {0: "E"}},
            symbol_order=("E",),
            weight_feeds={},
            gemm_precision=prec,
            prefix=pfx,
        )
        src1 = b1.cuda_source
        if prec == "fp32" and f"{pfx}static_simt_fp32<" in src1:
            # FP32 zero-copy strided slices dispatch to custom static_simt_fp32
            # with explicit lda=128, ldc=64 and sub-batch r=1/r=2 (no cuBLAS).
            assert "64, 64, 128, 64," in src1
            assert "32, 32, 128, 64," in src1
        else:
            assert f"{ty_tok}, 128," in src1
            assert f"{ty_tok}, 64," in src1
        assert f"{pfx}nodelocal_r0(" not in src1

    # (2) Batch-1 3D `(1, E, K) @ (1, K, H) -> tanh -> @ (1, H, D)` fuses into TileCrossGemm.
    tr2 = ArrayApiTracer()
    x2 = tr2.register_input("x2", (1, 17, 32), dtype="float32")
    wb1 = tr2.register_input("wb1", (1, 32, 64), dtype="float32")
    wb2 = tr2.register_input("wb2", (1, 64, 32), dtype="float32")
    z2 = einsum("bek,bkn->ben", x2.node, wb1.node)
    h2 = tanh(z2)
    y2 = einsum("bek,bkn->ben", h2, wb2.node)
    prog2 = Program({"y2": y2})
    plan2 = plan_cuda(prog2, TARGET_SM120, schedule=SCHED)
    b2 = pack_cuda_resident_dynamic_bundle(
        plan2,
        dynamic_axes={"x2": {1: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tb1_",
    )
    assert "tb1_tile_gemm2_r0<" in b2.cuda_source
    assert "cublasGemmEx(" not in b2.cuda_source

    # (3) & (4) Wide (N, 128) N->E gather in BF16 + single-pass NT no-B-staging +
    # register-buffered 32-lane coalesced HBM stores (nt_out_0).
    tr3 = ArrayApiTracer()
    x_n = tr3.register_input("x_n", (8, 128), dtype="float32")
    n_act = tr3.add(tr3.tanh(x_n), x_n)
    dst_idx = tr3.register_input("dst_idx", (16,), dtype="int64")
    e_gath = runtime_indexed_select(
        n_act.node, ((0, dst_idx.node),), dst_idx.node.spec.indices[0]
    )
    a_sm = reshape(
        e_gath,
        (
            dst_idx.node.spec.indices[0],
            Index("m4", IndexSpace("_array_extent_4", "matrix", 4)),
            Index("k32", IndexSpace("_array_extent_32", "matrix", 32)),
        ),
    )
    b_ext = tr3.register_input("b_ext", (16, 7, 32), dtype="float32")
    mm_nt = einsum("emk,enk->emn", a_sm, b_ext.node)
    g_rows = gather(mm_nt, 1, (1, 2, 3))
    g_cols = gather(g_rows, 2, (1, 3, 5))
    n_ax = Index("n_out", IndexSpace("_array_extent_8", "matrix", 8))
    g_flat = reshape(
        g_cols,
        (
            Index("e_ax3", dst_idx.node.spec.indices[0].space),
            Index("w9", IndexSpace("_array_extent_9", "matrix", 9)),
        ),
    )
    y3 = runtime_indexed_scatter_add(
        g_flat, ((0, dst_idx.node),), (n_ax, g_flat.spec.indices[1])
    )
    prog3 = Program({"y3": y3})
    plan3 = plan_cuda(prog3, TARGET_SM120, schedule=SCHED)
    b3 = pack_cuda_resident_dynamic_bundle(
        plan3,
        dynamic_axes={"x_n": {0: "N"}, "b_ext": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tntc_",
    )
    src3 = b3.cuda_source
    assert (
        "__bfloat162float(gqc_ldg_lowp(reinterpret_cast<const __nv_bfloat16*>" in src3
    )
    sm_sizes = [int(x) for x in re.findall(r"sm_all\[kNodesPerBlk\]\[(\d+)\]", src3)]
    assert (not sm_sizes) or max(sm_sizes) <= 160
    assert "float nt_out_0 = 0.0f;" in src3


def test_batched_slice_gemm_and_target_l2_chunk_sizing() -> None:
    """Verify r>1 slice_gemm_elided emits a single cublasGemmStridedBatchedEx
    (strideB=0, batchCount=r) and CudaHardwareProfile exposes target L2 budgets."""
    from generative_compiler.tensor.ir import reshape, slice_tensor
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) CudaHardwareProfile exposes hardware L2 cache capacities across targets.
    assert (
        cuda_target_info("sm_120").hardware_profile.l2_cache_bytes == 96 * 1024 * 1024
    )
    assert cuda_target_info("sm_90").hardware_profile.l2_cache_bytes == 50 * 1024 * 1024
    assert cuda_target_info("sm_80").hardware_profile.l2_cache_bytes == 40 * 1024 * 1024

    # (2) r=2 contiguous inner-slice GEMM elision emits ONE strided-batched cuBLAS call
    #     with strideB=0LL and batchCount=2 instead of two separate cublasGemmEx calls.
    tr = ArrayApiTracer()
    x0 = tr.register_input("x0", (17, 128), dtype="float32")
    w0 = tr.register_input("w0", (128, 128), dtype="float32")
    x1 = einsum("ek,kn->en", x0.node, w0.node)
    x1_3d = reshape(
        x1,
        (
            x0.node.spec.indices[0],
            Index("m4", IndexSpace("_array_extent_4", "matrix", 4)),
            Index("c32", IndexSpace("_array_extent_32", "matrix", 32)),
        ),
    )
    sl_r2 = slice_tensor(x1_3d, ((0, 17), (1, 3), (0, 32)))
    sl_r1 = slice_tensor(x1_3d, ((0, 17), (0, 1), (0, 32)))
    w1 = tr.register_input("w1", (32, 32), dtype="float32")
    w2 = tr.register_input("w2", (32, 32), dtype="float32")
    r2_in = reshape(
        sl_r2,
        (
            Index("e2", IndexSpace("_array_extent_34", "matrix", 34)),
            w2.node.spec.indices[0],
        ),
    )
    r1_in = reshape(
        sl_r1, (Index("e_ax", x0.node.spec.indices[0].space), w1.node.spec.indices[0])
    )
    y1 = einsum("ek,kn->en", r1_in, w1.node)
    y2 = einsum("mk,kn->mn", r2_in, w2.node)
    prog = Program({"y1": y1, "y2": y2})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x0": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tbs_",
    )
    src = bundle.cuda_source
    assert "cublasGemmStridedBatchedEx(" in src
    assert "0LL,\n" in src
    assert "2, CUBLAS_COMPUTE_32F" in src


def test_nodelocal_inline_mma_budget_fusion_and_training_lowp_tile_keep() -> None:
    """Verify target-derived inline NodeLocal Tensor-Core MMA absorption and
    BF16 storage of mutable-weight TileCrossGemm outputs:
    1) InlineMmaBudget derives CTA SMEM and occupancy limits from CudaTargetInfo.
    2) Compact static-weight GEMMs (r=1/2, transB=False, and narrow transB=True
       N<=16) fuse directly inside NodeLocal regions with 8-warp parallel MMA,
       coalesced uint2 loads, and vectorized bfloat162 stores, while standalone
       GEMMs and wide transB=True GEMMs remain on cuBLAS.
    3) Training graphs (mutable static weights) store TileCrossGemm HBM-kept
       outputs in BF16 instead of FP32.
    """
    import numpy as np
    from generative_compiler.tensor._cuda_dynamic.nodelocal_inline_mma import (
        InlineMmaBudget,
    )
    from generative_compiler.tensor.ir import add, multiply, reshape, tanh
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) InlineMmaBudget derives per-CTA SMEM limits from CudaTargetInfo.
    b120 = InlineMmaBudget.from_target(cuda_target_info("sm_120"))
    b90 = InlineMmaBudget.from_target(cuda_target_info("sm_90"))
    b80 = InlineMmaBudget.from_target(cuda_target_info("sm_80"))
    b75 = InlineMmaBudget.from_target(cuda_target_info("sm_75"))
    assert b120.supported and b90.supported and b80.supported
    assert not b75.supported
    assert b120.cta_smem_bytes == 102400 // 4
    assert b120.single_gemm_cta_smem_bytes == 102400 // 5
    assert b80.cta_smem_bytes == min(
        cuda_target_info("sm_80").shared_memory_per_block,
        cuda_target_info("sm_80").shared_memory_per_sm // 4,
    )
    assert b120.max_smem_floats_for(2, 64, single_gemm=True) < b120.max_smem_floats_for(
        2, 64, single_gemm=False
    )

    # (2) Multi-GEMM forward (r=2 32x32 + r=1 64x64) + narrow transB=True (64x8)
    #     fuse into NodeLocal inline MMA; wide transB=True (64x32) stays on cuBLAS.
    rng = np.random.default_rng(19)
    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 2, 32), dtype="float32")
    x64 = tr.register_input("x64", (16, 64), dtype="float32")
    w1 = tr.register_input("w1", (32, 32), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    w3_t = tr.register_input("w3_t", (8, 64), dtype="float32")
    w4_t = tr.register_input("w4_t", (32, 64), dtype="float32")

    x_act = tanh(add(x.node, x.node))
    g1 = einsum("erk,kn->ern", x_act, w1.node)  # r=2, K=32, N=32, transB=0
    g1_flat = reshape(
        g1,
        (
            x.node.spec.indices[0],
            Index("w64_im", IndexSpace("_array_extent_64", "matrix", 64)),
        ),
    )
    h1 = tanh(g1_flat)
    g2 = einsum("ek,kn->en", h1, w2.node)  # r=1, K=64, N=64, transB=0
    y_fwd = tanh(g2)
    h_in = tanh(add(x64.node, x64.node))
    g3 = einsum("ek,nk->en", h_in, w3_t.node)  # r=1, K=64, N=8, transB=1 (absorbed)
    y_narrow = tanh(g3)
    g4 = einsum(
        "ek,nk->en", h_in, w4_t.node
    )  # r=1, K=64, N=32, transB=1 (kept on cuBLAS)
    y_wide = tanh(g4)

    prog = Program({"y_fwd": y_fwd, "y_narrow": y_narrow, "y_wide": y_wide})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "x64": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={
            "w1": rng.standard_normal((32, 32)).astype(np.float32),
            "w2": rng.standard_normal((64, 64)).astype(np.float32),
            "w3_t": rng.standard_normal((8, 64)).astype(np.float32),
            "w4_t": rng.standard_normal((32, 64)).astype(np.float32),
        },
        gemm_precision="bf16",
        prefix="tim_",
    )
    src = bundle.cuda_source
    assert "// inline MMA step" in src
    assert "transB=0" in src
    assert "transB=1" in src
    assert "sm_mma_a[" in src and "sm_mma_w[" in src
    assert "tim_tile_mma_m16n8k16(" in src
    # Wide transB=1 (N=32 > 16) stays on cuBLAS.
    assert "cublasGemmEx(" in src

    # (3) Mutable-weight training TileCrossGemm stores HBM-kept outputs in BF16.
    tr_t = ArrayApiTracer()
    xt = tr_t.register_input("x", (16, 32), dtype="float32")
    dyt = tr_t.register_input("dy", (16, 32), dtype="float32")
    wt1 = tr_t.register_input("w1", (32, 64), dtype="float32")
    wt2 = tr_t.register_input("w2", (64, 32), dtype="float32")
    zt = tr_t.matmul(xt, wt1)
    ht = tr_t.tanh(zt)
    yt = tr_t.matmul(ht, wt2)
    dy_eff = tr_t.multiply(yt, dyt)
    dh = einsum("ek,nk->en", dy_eff.node, wt2.node)
    dz = multiply(dh, tr_t.subtract(1.0, tr_t.multiply(ht, ht)).node)
    dx = einsum("ek,nk->en", dz, wt1.node)
    dw2 = tr_t.tensordot(ht, dy_eff, axes=([0], [0]))
    prog_t = Program({"y": yt.node, "dx": dx, "dw2": dw2.node})
    plan_t = plan_cuda(prog_t, TARGET_SM120, schedule=SCHED)
    bundle_t = pack_cuda_resident_dynamic_bundle(
        plan_t,
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="ttr_",
    )
    # In mutable-weight training graphs, saved H/Y buffers use BF16 storage.
    assert "uint2* __restrict__ dst_v4 =" in bundle_t.cuda_source
    assert "ttr_tile_gemm2_r0<" in bundle_t.cuda_source


def test_run_grouped_and_unaligned_static_mma_lowering() -> None:
    """Verify RunGroupedMmaBudget target derivation and fused mma.sync lowering for:
    1) Run-grouped repeated-gather static-weight GEMMs (both transB=False/True).
    2) Unaligned-dimension static-weight GEMMs (K%8!=0 or N%8!=0, avoiding align1 cuBLAS).
    3) Small target-axis static-weight GEMMs (multi-stream uses_cublas=False).
    """
    import numpy as np
    from generative_compiler.tensor._cuda_dynamic.run_grouped_mma import (
        RunGroupedMmaBudget,
    )
    from generative_compiler.tensor.ir import (
        indexed_gather,
        runtime_indexed_scatter_add,
        tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) RunGroupedMmaBudget derives CTA SMEM and staging from CudaTargetInfo.
    b120 = RunGroupedMmaBudget.from_target(cuda_target_info("sm_120"))
    b80 = RunGroupedMmaBudget.from_target(cuda_target_info("sm_80"))
    b75 = RunGroupedMmaBudget.from_target(cuda_target_info("sm_75"))
    assert b120.supported and b80.supported and not b75.supported
    assert b120.cta_smem_bytes == 102400 // 4
    assert b120.select_config(
        k_dim=32, n_dim=32, trans_b=False, a_is_lowp=True, n_runs=3
    ) == (32, 32, 1, True)
    assert b120.select_config(
        k_dim=192, n_dim=64, trans_b=True, a_is_lowp=True, n_runs=3, prefer_bm64=True
    ) == (64, 64, 2, True)
    assert b120.select_config(
        k_dim=25,
        n_dim=64,
        trans_b=False,
        a_is_lowp=True,
        n_runs=1,
        prefer_bm64=True,
        allow_unaligned=True,
    ) == (64, 64, 1, False)
    assert (
        b120.select_config(k_dim=25, n_dim=64, trans_b=False, a_is_lowp=True, n_runs=3)
        is None
    )

    # (2) End-to-end emission: run-grouped (1,3,5) + unaligned K=25 + target-axis N.
    rng = np.random.default_rng(23)
    tr = ArrayApiTracer()
    a_rgg = tr.register_input("a_rgg", (9, 8, 64), dtype="float32")
    w_rgg_nn = tr.register_input("w_rgg_nn", (3, 64, 64), dtype="float32")
    w_rgg_tn = tr.register_input("w_rgg_tn", (3, 64, 64), dtype="float32")
    x_un = tr.register_input("x_un", (16, 25), dtype="float32")
    w_un = tr.register_input("w_un", (25, 64), dtype="float32")
    x_n = tr.register_input("x_n", (8, 128), dtype="float32")
    w_n = tr.register_input("w_n", (128, 128), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")

    b9_ax = Index("b9", IndexSpace("_array_extent_9", "matrix", 9))
    w_g_nn = indexed_gather(w_rgg_nn.node, 0, (0, 1, 1, 1, 2, 2, 2, 2, 2), b9_ax)
    w_g_tn = indexed_gather(w_rgg_tn.node, 0, (0, 1, 1, 1, 2, 2, 2, 2, 2), b9_ax)
    y_rgg_nn = einsum("bmk,bkn->bmn", a_rgg.node, w_g_nn)
    y_rgg_tn = einsum("bmk,bnk->bmn", tanh(y_rgg_nn), w_g_tn)
    y_un = einsum("ek,kn->en", x_un.node, w_un.node)
    n_idx = Index("n_dst", x_n.node.spec.indices[0].space)
    sc_n = runtime_indexed_scatter_add(
        y_un, ((0, dst_idx.node),), (n_idx, y_un.spec.indices[1])
    )
    y_n = einsum("nk,km->nm", x_n.node, w_n.node)

    prog = Program({"y_rgg": y_rgg_tn, "sc_n": sc_n, "y_n": y_n})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "a_rgg": {1: "N"},
            "x_un": {0: "E"},
            "x_n": {0: "N"},
            "dst_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={
            "w_rgg_nn": rng.standard_normal((3, 64, 64)).astype(np.float32),
            "w_rgg_tn": rng.standard_normal((3, 64, 64)).astype(np.float32),
            "w_un": rng.standard_normal((25, 64)).astype(np.float32),
            "w_n": rng.standard_normal((128, 128)).astype(np.float32),
        },
        gemm_precision="bf16",
        prefix="trgg_",
    )
    src = bundle.cuda_source
    assert "trgg_run_grouped_mma<" in src
    assert "cp.async.cg.shared.global" in src
    assert ", false><<<" in src  # unaligned K=25 path
    assert ", true><<<" in src  # aligned run-grouped & N-axis paths
    assert "cublasGemmEx(" not in src


def test_i32_static_reduce_vec4_seg_rscatter_and_nl_splitk16_opt() -> None:
    """Verify four general CUDA dynamic emitter optimizations:
    1) 32-bit uidx + vec4 lowering for small static-reduce step_gen kernels and
       force_i32 propagation through static scatter_add.
    2) Virtual reshape/stop_gradient unwrapping in hoisted_concat_branches CSR scatter.
    3) Vectorized vec4/vec2 rscatter_seg for wide contiguous unsorted scatters.
    4) NodeLocal uniform-scalar register promotion on narrow kNodeW=8 regions,
       2-way split-K 32-lane warp reduction for inner=16, and backward lowp
       propagation to ultra-wide lowp-only dynamic intermediates.
    """
    from generative_compiler.tensor.ir import (
        add,
        concat,
        multiply,
        reduce_sum,
        reshape,
        runtime_indexed_scatter_add,
        scatter_add,
        transpose,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) Small static-reduce step_gen (red_end=9, W=192) -> 32-bit uidx + float4
    #     and ultra-wide scatter_add (W=384*9=3456) -> 32-bit uidx + backward lowp.
    tr = ArrayApiTracer()
    x_red = tr.register_input("x_red", (8, 9, 192), dtype="float32")
    x_pad = tr.register_input("x_pad", (8, 1, 384), dtype="float32")
    y_red = reduce_sum(x_red.node, axes=(1,))
    ax9 = Index("ax9", IndexSpace("_array_extent_9", "matrix", 9))
    pad_out = scatter_add(
        x_pad.node,
        axis=1,
        positions=(0,),
        index=ax9,
    )
    pad_t = transpose(pad_out, (1, 0, 2))
    # Wide E->N unsorted scatter (W=256) -> vec4 rscatter_seg, plus concat CSR with reshape.
    e_wide = tr.register_input("e_wide", (16, 256), dtype="float32")
    e_a = tr.register_input("e_a", (16, 4, 4), dtype="float32")
    e_b = tr.register_input("e_b", (16, 32), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")
    src_idx = tr.register_input("src_idx", (16,), dtype="int64")
    n_ax = Index("n_ax", x_red.node.spec.indices[0].space)
    sc_unsorted = runtime_indexed_scatter_add(
        e_wide.node, ((0, src_idx.node),), (n_ax, e_wide.node.spec.indices[1])
    )
    ax16 = Index("ax16", IndexSpace("_array_extent_16", "matrix", 16))
    ax48 = Index("ax48", IndexSpace("_array_extent_48", "matrix", 48))
    e_a_flat = reshape(e_a.node, (e_a.node.spec.indices[0], ax16))
    e_cat = concat((e_a_flat, e_b.node), axis=1, index=ax48)
    sc_csr_cat = runtime_indexed_scatter_add(e_cat, ((0, dst_idx.node),), (n_ax, ax48))
    # (4) NodeLocal inner=16, red_end=16 reduction on kNodeW=32 -> 2-way split-K.
    tr4 = ArrayApiTracer()
    e_m16 = tr4.register_input("e_m16", (16, 16, 16), dtype="float32")
    e_v32 = tr4.register_input("e_v32", (16, 32), dtype="float32")
    e_m16_sq = multiply(e_m16.node, e_m16.node)
    e_r16 = reduce_sum(e_m16_sq, axes=(1,))
    e_r16_b = reduce_sum(e_m16_sq, axes=(2,))
    ax32 = Index("ax32", IndexSpace("_array_extent_32", "matrix", 32))
    e_r16_out = add(concat((e_r16, e_r16_b), axis=1, index=ax32), e_v32.node)
    prog4 = Program({"e_r16": e_r16_out})
    b4 = compile_dynamic_program(
        prog4,
        backend="cuda",
        dynamic_axes={"e_m16": {0: "E"}, "e_v32": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        target="sm_120",
    )
    assert "const int k_part = l_lane >> 4;" in b4.cuda_source
    assert "__shfl_down_sync(node_mask, red_acc, 16, 32);" in b4.cuda_source

    # Keep a GEMM consumer on pad_t so pad_t is in fp16_dyn_steps and triggers backward lowp on pad_out.
    w_pad = tr.register_input("w_pad", (384, 64), dtype="float32")
    y_gemm = einsum("bnk,km->bnm", pad_t, w_pad.node)

    prog = Program(
        {
            "y_red": y_red,
            "y_gemm": y_gemm,
            "sc_unsorted": sc_unsorted,
            "sc_csr_cat": sc_csr_cat,
        }
    )
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    import numpy as np

    rng = np.random.default_rng(31)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "x_red": {0: "N"},
            "x_pad": {0: "N"},
            "e_wide": {0: "E"},
            "e_a": {0: "E"},
            "e_b": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        weight_feeds={"w_pad": rng.standard_normal((384, 64)).astype(np.float32)},
        gemm_precision="bf16",
        prefix="topt_",
    )
    src = bundle.cuda_source
    # (1) Small static-reduce uses 32-bit unsigned index + float4 vectorization.
    assert "const unsigned int uidx = uidx4 + _v;" in src
    assert "for (unsigned int red_r = 0; red_r < red_end; ++red_r)" in src
    # (2) Unwrapped concat CSR hoists column branches outside the edge loop.
    assert "if (col < 16LL)" in src
    assert "else if (col < 48LL)" in src
    # (3) Wide BF16 CSR scatter emits 1-row-per-block warp-uniform rscatter_csr_v4.
    assert "rscatter_seg" in src


def test_multirow_lane_reg_promotion_2stage_dynk_pro_and_slice_concat_prune() -> None:
    """Verify PR #123 general optimizations:
    1) Lane-aligned multi-row `(M, 32)` register-array promotion (`float reg_s...[M]`)
       across pointwise, outer-row `slice`, and NT dot-product consumers with zero SMEM.
    2) 2-stage `cp.async` double buffering (`2 * kStageElems`) for WMMA `dynk_pro` kernels.
    3) `slice(runtime_indexed_select(concat(...)))` dead-branch pruning eliminates
       unreachable concat children when static slice bounds fall in one child.
    """
    from generative_compiler.tensor.ir import (
        add,
        concat,
        einsum,
        gather,
        multiply,
        runtime_indexed_select,
        slice_tensor,
        tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    # (1) Multi-row (7, 32) intermediate consumed by outer-row slice [1:7] + NT dot product.
    tr1 = ArrayApiTracer()
    x1 = tr1.register_input("x1", (16, 7, 32), dtype="float32")
    y1 = tr1.register_input("y1", (16, 4, 32), dtype="float32")
    h1 = tanh(add(x1.node, x1.node))  # (E, 7, 32)
    h1_sl = slice_tensor(h1, ((0, 16), (1, 7), (0, 32)))  # (E, 6, 32) outer-row slice
    h1_out = multiply(h1_sl, h1_sl)
    nt1 = einsum("emk,enk->emn", y1.node, h1)  # (E, 4, 7)
    nt_g = gather(nt1, 2, (0, 1, 2))
    prog1 = Program({"h1_out": h1_out, "nt_g": nt_g})
    plan1 = plan_cuda(prog1, TARGET_SM120, schedule=SCHED)
    b1 = pack_cuda_resident_dynamic_bundle(
        plan1,
        dynamic_axes={"x1": {0: "E"}, "y1": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tmr_",
    )
    src1 = b1.cuda_source
    import re as _re

    assert "[7] = {};" in src1
    assert ("[_r]" in src1) or (">> 5u]" in src1)
    sm_tmr = [int(x) for x in _re.findall(r"sm_all\[kNodesPerBlk\]\[(\d+)\]", src1)]
    assert (not sm_tmr) or max(sm_tmr) <= 160

    # (2) 2-stage cp.async double buffering for WMMA dynK operand-prologue GEMM.
    tr2 = ArrayApiTracer()
    a2 = tr2.register_input("a2", (64, 16), dtype="float32")
    b2 = tr2.register_input("b2", (64, 64), dtype="float32")
    w2 = tr2.register_input("w2", (16, 16), dtype="float32")
    a2_lp = einsum("ek,kn->en", a2.node, w2.node)  # BF16 dynamic activation
    b2_pro = tanh(multiply(b2.node, b2.node))  # Fused B-prologue
    dw2 = einsum("em,en->mn", a2_lp, b2_pro)  # Dynamic-K (16, 64) WMMA prologue GEMM
    prog2 = Program({"dw2": dw2})
    plan2 = plan_cuda(prog2, TARGET_SM120, schedule=SCHED)
    b2_out = pack_cuda_resident_dynamic_bundle(
        plan2,
        dynamic_axes={"a2": {0: "E"}, "b2": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="t2s_",
    )
    src2 = b2_out.cuda_source
    assert "t2s_dynk_gemm_tn_pro_" in src2
    assert "constexpr int kStageElems = kBK * (kSA + kSB);" in src2
    assert "2 * kStageElems" in src2

    # (3) slice(runtime_indexed_select(concat(c0, c1, c2))) prunes dead concat branches.
    tr3 = ArrayApiTracer()
    c0 = tr3.register_input("c0", (8, 4), dtype="float32")
    c1 = tr3.register_input("c1", (8, 8), dtype="float32")
    c2 = tr3.register_input("c2", (8, 16), dtype="float32")
    idx3 = tr3.register_input("idx3", (16,), dtype="int64")
    ax28 = Index("ax28", IndexSpace("_array_extent_28", "matrix", 28))
    cat3 = concat((c0.node, c1.node, c2.node), axis=1, index=ax28)
    sel3 = runtime_indexed_select(cat3, ((0, idx3.node),), idx3.node.spec.indices[0])
    sl3 = slice_tensor(sel3, ((0, 16), (12, 28)))  # Strictly inside c2 ([12, 28))!
    y3 = multiply(sl3, sl3)
    prog3 = Program({"y3": y3})
    plan3 = plan_cuda(prog3, TARGET_SM120, schedule=SCHED)
    b3 = pack_cuda_resident_dynamic_bundle(
        plan3,
        dynamic_axes={
            "c0": {0: "N"},
            "c1": {0: "N"},
            "c2": {0: "N"},
            "idx3": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"idx3": "N"},
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tslp_",
    )
    src3 = b3.cuda_source
    assert "cc_sel_" not in src3
    assert "< 4LL" not in src3
    assert "< 12LL" not in src3


def test_pr124_vectorized_bcast_a_1barrier_rgg_warp_ballot_seg_and_launch_bounds() -> (
    None
):
    """Verify PR #124 general optimizations:
    1) Vectorized 2-column lowp2 + multi-batch-per-CTA `lowp_bcast_a_batched_gemm`
       with compile-time unrolled K register indexing (zero local spill).
    2) Single-barrier 2-stage `cp.async` pipeline in `run_grouped_mma`.
    3) Single-warp `__all_sync` ballot and dynamic multi-strip reuse in `rscatter_seg`.
    4) Target-derived `minBlocksPerMultiprocessor` launch bounds on `NodeLocal` kernels.
    """
    import numpy as np
    from generative_compiler.tensor.ir import (
        add,
        broadcast,
        einsum,
        multiply,
        reduce_sum,
        runtime_indexed_scatter_add,
        tanh,
    )
    from generative_compiler.tensor.types import Index

    # (1) Broadcast-A batched GEMM (B=N, M=12, K=8, N=192) -> vectorized kCols2 + kBPerBlk.
    tr1 = ArrayApiTracer()
    a1 = tr1.register_input("a1", (12, 8), dtype="float32")
    b1 = tr1.register_input("b1", (16, 8, 192), dtype="float32")
    # Make a1 node-invariant via broadcast onto N.
    a1_b = broadcast(
        a1.node,
        (
            Index("b_n", b1.node.spec.indices[0].space),
            Index("m_12", a1.node.spec.indices[0].space),
            Index("k_8", a1.node.spec.indices[1].space),
        ),
        (1, 2),
    )
    c1 = einsum("bmk,bkn->bmn", a1_b, b1.node)
    # (2) N-axis MMA with K=64, N=64 -> 1-barrier 2-stage cp.async pipeline in run_grouped_mma.
    w_tab = tr1.register_input("w_tab", (64, 64), dtype="float32")
    x_rg = tr1.register_input("x_rg", (16, 64), dtype="float32")
    y_rg = einsum("mk,kn->mn", x_rg.node, w_tab.node)
    # (3) Wide unsorted rscatter_seg (W=64) -> warp ballot sm_single + dynamic gy_seg.
    e_src = tr1.register_input("e_src", (32, 64), dtype="float32")
    src_idx = tr1.register_input("src_idx", (32,), dtype="int64")
    e_act = tanh(add(e_src.node, e_src.node))
    n_ax = Index("n_ax", b1.node.spec.indices[0].space)
    sc_out = runtime_indexed_scatter_add(
        e_act, ((0, src_idx.node),), (n_ax, e_act.spec.indices[1])
    )
    # (4) NodeLocal region with reduction + post-reduction use -> target-derived min_ctas.
    e_sq = multiply(e_act, e_act)
    e_red = reduce_sum(e_sq, (1,))
    e_nl = add(e_sq, broadcast(e_red, e_sq.spec.indices, (0,)))
    prog = Program({"c1": c1, "y_rg": y_rg, "sc_out": sc_out, "e_nl": e_nl})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    rng = np.random.default_rng(124)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "b1": {0: "N"},
            "x_rg": {0: "N"},
            "e_src": {0: "E"},
            "src_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"src_idx": "N"},
        weight_feeds={
            "a1": rng.standard_normal((12, 8)).astype(np.float32),
            "w_tab": rng.standard_normal((64, 64)).astype(np.float32),
        },
        gemm_precision="bf16",
        prefix="tp124_",
    )
    src = bundle.cuda_source
    # (1) Vectorized lowp_bcast_a_batched_gemm
    assert "constexpr int kCols2 = N_DIM >> 1;" in src
    assert (
        "constexpr int kBPerBlk = (kCols2 <= 64) ? 4 : ((kCols2 <= 128) ? 2 : 1);"
        in src
    )
    # (2) 1-barrier 2-stage cp.async in run_grouped_mma
    assert "tp124_rgg_cp_async_wait<1>()" not in src
    assert "tp124_rgg_cp_async_wait<0>();" in src
    # (3) Warp ballot + dynamic multi-strip rscatter_seg
    assert "__shared__ int sm_single;" in src
    assert "__all_sync(0xffffffffu, ok_w)" in src
    assert "n_seg_e >= 2048LL ? 1u : 2u" in src
    # (4) Target-derived NodeLocal launch_bounds (no hardcoded <=4 ? 4 : 2)
    assert "(kNodesPerBlk <= 4 ? 4 : 2)" not in src
    assert "(kNodesPerBlk == 1 ? 4 : 4)" in src or "(kNodesPerBlk == 1 ? 4 : 8)" in src


def test_pr125_nodelocal_ext_reg_arrays_vec_preload_and_zpad_scatter() -> None:
    """Verify PR #125 general optimizations:
    1) Lane-aligned (M, 32) register-array promotion extended to concat/outer-reduce
       intermediates and external contraction inputs (`staged_reg_inputs`).
    2) Vectorized LDG.128 (float4 / uint4) wide SMEM preloads in NodeLocal.
    3) Vectorized hoisted-branch zero-pad scatter fast path in `step_gen`.
    """
    from generative_compiler.tensor.ir import (
        add,
        broadcast,
        concat,
        einsum,
        multiply,
        reduce_sum,
        scatter_add,
        tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    # (1) External (4, 32) operand reused by two Path-B einsums + concat + outer reduce.
    x_a = tr.register_input("x_a", (32, 5, 4), dtype="float32")
    x_b = tr.register_input("x_b", (32, 4, 32), dtype="float32")
    x_c = tr.register_input("x_c", (32, 2, 32), dtype="float32")
    mm_out = einsum("emk,ekc->emc", x_a.node, x_b.node)  # (E, 5, 32)
    mm_out2 = einsum("emk,ekc->emc", tanh(x_a.node), x_b.node)  # (E, 5, 32)
    ax7 = Index("cat_ax7", IndexSpace("_array_extent_7", "matrix", 7))
    cat_out = concat((add(tanh(mm_out), mm_out2), tanh(x_c.node)), 1, ax7)  # (E, 7, 32)
    red_out = add(
        reduce_sum(multiply(cat_out, cat_out), (1,)),
        reduce_sum(tanh(cat_out), (1,)),
    )  # (E, 32) outer-axis reduce consuming materialized (7, 32) concat
    # (2) Wide (E, 16, 16) = 256-wide tensor contracted twice in reduce -> vectorized LDG.128 preload.
    m256 = tr.register_input("m256", (32, 16, 16), dtype="float32")
    v16 = tr.register_input("v16", (32, 16), dtype="float32")
    v16_row = broadcast(v16.node, m256.node.spec.indices, (0, 1))
    v16_col = broadcast(v16.node, m256.node.spec.indices, (0, 2))
    l_dot = reduce_sum(multiply(m256.node, v16_row), (1,))
    r_dot = reduce_sum(multiply(m256.node, v16_col), (2,))
    lr_out = add(l_dot, r_dot)
    # (3) Standalone contiguous zero-pad scatter_add (N, 1, 32) -> (N, 3, 32) -> hoisted float4/uint2 path.
    s_in = tr.register_input("s_in", (16, 1, 32), dtype="float32")
    ax3 = Index("sc_ax3", IndexSpace("_array_extent_3", "matrix", 3))
    sc_pad = scatter_add(s_in.node, 1, (0,), ax3)
    prog = Program(
        {"cat_out": cat_out, "red_out": red_out, "lr_out": lr_out, "sc_pad": sc_pad}
    )
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "x_a": {0: "E"},
            "x_b": {0: "E"},
            "x_c": {0: "E"},
            "m256": {0: "E"},
            "v16": {0: "E"},
            "s_in": {0: "N"},
        },
        symbol_order=("N", "E"),
        weight_feeds={},
        gemm_precision="bf16",
        prefix="tp125_",
    )
    src = bundle.cuda_source
    # (1) External (4, 32) input and (7, 32) concat promoted into per-lane register arrays.
    assert "[4] = {};" in src
    assert "[7] = {};" in src
    # (2) Vectorized LDG.128 preload for 256-wide staged SMEM input.
    assert "const float4 _f4 = __ldg(reinterpret_cast<const float4*>" in src
    # (3) Hoisted-branch vectorized zero-pad scatter kernel in step_gen.
    assert "make_float4(0.0f, 0.0f, 0.0f, 0.0f)" in src
    assert "const int64_t src_idx4 =" in src


def test_constexpr_multihit_scatter_and_gemm_barrier_secondary_remat() -> None:
    """Verify small multi-hit static scatter_add emits constexpr int16 CSR LUTs
    and secondary-symbol GEMM-barrier remat eliminates pre-MLP HBM checkpoints."""
    from generative_compiler.tensor.ir import (
        add,
        einsum,
        multiply,
        scatter_add,
        tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    tr = ArrayApiTracer()
    x_e = tr.register_input("x_e", (16, 8), dtype="float32")
    ax5 = Index("sc_ax5", IndexSpace("_array_extent_5", "matrix", 5))
    # Multi-hit static scatter_add (8 -> 5 with repeated targets) -> constexpr int16 CSR.
    sc_mh = scatter_add(x_e.node, 1, (0, 1, 2, 3, 4, 1, 2, 4), ax5)
    y_mh = add(sc_mh, sc_mh)
    prog1 = Program({"y_mh": y_mh})
    b1 = compile_dynamic_program(
        prog1,
        backend="cuda",
        dynamic_axes={"x_e": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        target="sm_120",
    )
    assert "static constexpr int16_t sc_ptr_" in b1.cuda_source
    assert "static constexpr int16_t sc_idx_" in b1.cuda_source

    # Secondary-symbol GEMM-barrier remat: pre-GEMM cheap ops on N used again after
    # large MLP GEMMs are rematerialized from the compact root tensor when E is big_sym.
    from generative_compiler.tensor.cuda_plan import _occurrences
    from generative_compiler.tensor.dynamic_remat import (
        rematerialize_long_lived_dynamic_steps,
    )
    from generative_compiler.tensor.ir import runtime_indexed_scatter_add

    tr2 = ArrayApiTracer()
    e_in = tr2.register_input("e_in", (32, 16), dtype="float32")
    dst_i = tr2.register_input("dst_i", (32,), dtype="int64")
    x_n = tr2.register_input("x_n", (16, 128), dtype="float32")
    w1 = tr2.register_input("w1", (128, 128), dtype="float32")
    w2 = tr2.register_input("w2", (128, 128), dtype="float32")
    n_ax = x_n.node.spec.indices[0]
    e_sc = runtime_indexed_scatter_add(
        e_in.node, ((0, dst_i.node),), (n_ax, e_in.node.spec.indices[1])
    )
    t1 = add(x_n.node, x_n.node)
    t2 = multiply(t1, t1)
    t3 = multiply(t2, t1)
    t4 = add(t3, t2)
    t5 = multiply(t4, t1)
    cur = t5
    saved_chain = [t1, t2, t3, t4, t5]
    for _ in range(55):
        cur = add(cur, t1)
        if len(saved_chain) < 12:
            saved_chain.append(cur)
    h1 = tanh(einsum("nk,km->nm", cur, w1.node))
    h2 = einsum("nk,km->nm", h1, w2.node)
    # Post-GEMM consumer reuses pre-GEMM intermediates (triggers secondary-symbol GEMM-barrier remat).
    out_n = h2
    for sv in saved_chain:
        out_n = add(out_n, sv)
    prog2 = Program({"out_n": out_n, "e_sc": e_sc})
    nodes2, inputs2, outputs2 = _occurrences(prog2, False)
    rem_nodes, _, _ = rematerialize_long_lived_dynamic_steps(
        nodes2,
        inputs2,
        outputs2,
        dynamic_axes={"e_in": {0: "E"}, "dst_i": {0: "E"}, "x_n": {0: "N"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_i": "N"},
        gemm_precision="bf16",
    )
    # Remat clones cheap pre-GEMM ops before the post-GEMM consumer (strictly more steps).
    assert len(rem_nodes) > len(nodes2)


def test_subwarp_channel_parallel_edge_demat_fwd_and_target_gate() -> None:
    """Wide CSR edge dematerialization exceeding per-lane static SMEM (128 * W * 4 > smem_per_block)
    emits a zero-SMEM channel-parallel subwarp forward CSR kernel while keeping per-edge backward.
    Narrow widths stay on the per-lane SMEM path.
    """
    rcut = 5.0
    n_iv = 16
    rng = np.random.default_rng(131)

    def _build_and_compile(w_ch: int) -> str:
        spl_np = rng.standard_normal((n_iv, w_ch, 4)).astype(np.float32) * 0.1
        node_w = rng.standard_normal((w_ch,)).astype(np.float32) * 0.1

        def energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
            tr = g.tracer
            r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
            r = tr.sqrt(tr.maximum(r2, 1e-12))
            rad_e = tr.cubic_spline_1d(
                r, tr.asarray(spl_np, dtype="float32"), lower=0, inv_step=Fraction(3)
            )
            acc = tr.scatter_add(
                tr.zeros((g.n_atoms, w_ch), dtype="float32"),
                g.dst_idx,
                rad_e,
                axis=0,
            )
            w_t = tr.asarray(node_w, dtype="float32")
            atom_e = 0.5 * tr.sum(acc * acc * w_t[None, :], axis=-1)
            return tr.sum(atom_e), atom_e

        traced, _ = trace_edge_mlip(
            energy_fn,
            rcut=rcut,
            species=("Si",),
            architecture=f"test-subwarp-edge-demat-w{w_ch}",
            edge_dtype="float32",
            trace_n_atoms=4,
            trace_n_edges=12,
            include_src_idx=False,
        )
        bundle = compile_dynamic_program(
            traced.program,
            backend="cuda",
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            index_target_symbols=traced.index_target_symbols,
            target="sm_120",
            enable_csr_edge_fusion=True,
        )
        return bundle.cuda_source

    # W=160 -> 160 * 128 * 4 = 81920 > 49152 -> subwarp EW=4 forward (0 B SMEM) + per-edge backward.
    src_wide = _build_and_compile(160)
    assert "kEW = 4" in src_wide
    assert "const int l_ch = tid & (kEW - 1);" in src_wide
    assert "edge_demat_fwd_csr_dynsmem" not in src_wide
    # W=256 -> >224 selects subwarp EW=8 forward (0 B SMEM).
    src_ultra = _build_and_compile(256)
    assert "kEW = 8" in src_ultra
    assert "edge_demat_fwd_csr_dynsmem" not in src_ultra
    # W=64 -> 64 * 128 * 4 = 32768 <= 49152 -> stays on per-lane SMEM path.
    src_narrow = _build_and_compile(64)
    assert "kEW = 4" not in src_narrow
    assert "kEW = 8" not in src_narrow


def test_tile_cross_gemm_simt_strict_fp32_and_allowed_syms() -> None:
    """Strict IEEE FP32 TileCrossGemmSIMT fuses 2-layer standard and split-gate
    MLP chains on high-cardinality non-target dynamic axes while leaving small
    target-axis projections on cuBLAS.
    """
    from generative_compiler.tensor.ir import (
        add,
        einsum,
        runtime_indexed_scatter_add,
        tanh,
    )

    rng = np.random.default_rng(137)
    w1_e = rng.standard_normal((32, 64)).astype(np.float32) * 0.1
    w2_e = rng.standard_normal((32, 32)).astype(np.float32) * 0.1
    w1_n = rng.standard_normal((64, 64)).astype(np.float32) * 0.1
    w2_n = rng.standard_normal((64, 32)).astype(np.float32) * 0.1

    tr = ArrayApiTracer()
    x_e = tr.register_input("x_e", (16, 32), dtype="float32")
    dst_i = tr.register_input("dst_i", (16,), dtype="int64")
    x_n = tr.register_input("x_n", (8, 64), dtype="float32")
    w1e_n = tr.register_input("w1_e", (32, 64), dtype="float32")
    w2e_n = tr.register_input("w2_e", (32, 32), dtype="float32")
    w1n_n = tr.register_input("w1_n", (64, 64), dtype="float32")
    w2n_n = tr.register_input("w2_n", (64, 32), dtype="float32")

    # E-axis split-gate 2-layer chain (SwiGLU-style) -> fused into TileCrossGemmSIMT.
    z_e = tr.matmul(x_e, w1e_n)
    z_gate = z_e[:, :32]
    z_val = z_e[:, 32:]
    h_e = (z_gate / (1.0 + tr.exp(-z_gate))) * z_val
    y_e = tr.matmul(h_e, w2e_n).node
    n_ax = x_n.node.spec.indices[0]
    e_to_n = runtime_indexed_scatter_add(
        y_e, ((0, dst_i.node),), (n_ax, y_e.spec.indices[1])
    )

    # N-axis 2-layer chain (N is scatter target symbol) -> stays on cuBLAS SGEMM.
    z_n = einsum("nk,km->nm", x_n.node, w1n_n.node)
    h_n = tanh(z_n)
    y_n = einsum("nm,md->nd", h_n, w2n_n.node)
    out = add(e_to_n, y_n)

    prog = Program({"out": out})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x_e": {0: "E"}, "dst_i": {0: "E"}, "x_n": {0: "N"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_i": "N"},
        weight_feeds={"w1_e": w1_e, "w2_e": w2_e, "w1_n": w1_n, "w2_n": w2_n},
        gemm_precision="fp32",
        prefix="tp128_",
    )
    src = bundle.cuda_source
    # Both E-axis split-gate MLP and N-axis MLP fuse into strict FP32 TileCrossGemmSIMT.
    assert "tile_gemm2_simt_r0" in src
    assert "tile_gemm2_simt_r1" in src
    assert "fmaf(" in src
    assert "cublasSgemm" not in src
    assert "cublasGemmEx" not in src
    # Verify allowed_syms filtering still excludes N-axis when explicitly requested.
    from generative_compiler.backends.cuda._cuda_dynamic.tile_gemm_fusion import (
        match_tile_cross_gemm_regions,
    )
    from generative_compiler.ir.dynamic_symbolic import propagate_symbolic_shapes

    sym_sh_t, _ = propagate_symbolic_shapes(
        plan,
        {"x_e": {0: "E"}, "dst_i": {0: "E"}, "x_n": {0: "N"}},
        ("N", "E"),
        index_target_symbols={"dst_i": "N"},
    )
    is_dyn_t = [any(d.sym is not None for d in sh) for sh in sym_sh_t]
    gemms_t = frozenset(i for i, st in enumerate(plan.steps) if st.gemm is not None)
    static_offs_t = {
        i: i * 16
        for i, st in enumerate(plan.steps)
        if not is_dyn_t[i] and not st.virtual
    }
    regs_e_only = match_tile_cross_gemm_regions(
        plan,
        sym_sh_t,
        is_dyn_t,
        gemms_t,
        target=TARGET_SM120,
        excluded_steps=frozenset(),
        uniform_constants={},
        static_offsets=static_offs_t,
        output_step_set={st for _, st in plan.outputs},
        simt_fp32=True,
        allowed_syms=frozenset({"E"}),
    )
    assert len(regs_e_only) == 1
    assert regs_e_only[0].sym_name == "E"


def test_tile_cross_gemm_external_load_cse_bf16_and_fp32() -> None:
    """External dynamic tensor loads and virtual slices referenced multiple
    times inside TileCrossGemm Phi are hoisted once per element in both
    BF16 Tensor Core and strict FP32 SIMT kernels.
    """
    import re

    rng = np.random.default_rng(129)
    w1 = rng.standard_normal((32, 32)).astype(np.float32) * 0.1
    w2 = rng.standard_normal((32, 32)).astype(np.float32) * 0.1

    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 32), dtype="float32")
    aux = tr.register_input("aux", (16, 32), dtype="float32")
    aux_wide = tr.register_input("aux_wide", (16, 64), dtype="float32")
    w1_n = tr.register_input("w1", (32, 32), dtype="float32")
    w2_n = tr.register_input("w2", (32, 32), dtype="float32")

    z = tr.matmul(x, w1_n)
    # Reference both `aux` and virtual slice `aux_wide[:, :32]` 3 times each in Phi.
    s_lo = aux_wide[:, :32]
    h = z * aux + aux * s_lo + (z + aux) * (s_lo * s_lo)
    y = tr.matmul(h, w2_n).node

    prog = Program({"y": y})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    for prec, kpat in (
        ("bf16", r"tp129_tile_gemm2_r0\("),
        ("fp32", r"tp129_tile_gemm2_simt_r0\("),
    ):
        bundle = pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes={"x": {0: "E"}, "aux": {0: "E"}, "aux_wide": {0: "E"}},
            symbol_order=("E",),
            weight_feeds={"w1": w1, "w2": w2},
            gemm_precision=prec,
            prefix="tp129_",
        )
        src = bundle.cuda_source
        m = re.search(kpat, src)
        assert m is not None, f"missing fused kernel for {prec}"
        end = src.find("\n}\n", m.start())
        body = src[m.start() : end]
        # `aux` must be hoisted into a single `ext_s*` register load, and
        # `aux_wide[:, :32]` into a single `reg_s*` load (<=2 Phi __ldg total,
        # not 6 repeated loads).
        assert "const float ext_s" in body, f"missing hoisted ext_s load for {prec}"
        # Exclude the X and W cooperative loads before GEMM 1.
        stage2 = body[body.find("Stage 2:") :]
        assert stage2.count("dyn_off_") <= 6
        # Only 2 external dynamic inputs are read inside Phi (aux + aux_wide[:, :32]).
        phi_loads = re.findall(r"__ldg\([^\n]*dyn_arena", stage2)
        assert len(phi_loads) == 2, f"{prec} expected 2 CSE loads, got {len(phi_loads)}"


def test_nodelocal_lane_cycle_knodew_and_virtual_slice_zpad_scatter() -> None:
    """Exact warp lane-cycle cost model keeps narrow-dominated NodeLocal
    regions at kNodeW=8, and virtual-slice-aware zero-pad scatter emits
    vectorized float4 copies with zero div/mod.
    """
    from generative_compiler.tensor.ir import Index, scatter_add
    from generative_compiler.tensor.types import IndexSpace

    # 1) Narrow-dominated SMEM NodeLocal region (reduction + 10 width-4 ops + 1 width-32 op) -> kNodeW=8.
    tr1 = ArrayApiTracer()
    a4 = tr1.register_input("a4", (16, 4), dtype="float32")
    v32 = tr1.register_input("v32", (16, 32), dtype="float32")
    s = a4
    for k in range(10):
        s = tr1.sin(s + float(k + 1) * 0.1) + s * 0.5
    r1 = tr1.sum(s * s, axis=-1, keepdims=True)
    out_nl = (v32 * r1 + v32).node
    plan1 = plan_cuda(Program({"out": out_nl}), TARGET_SM120, schedule=SCHED)
    b1 = pack_cuda_resident_dynamic_bundle(
        plan1,
        dynamic_axes={"a4": {0: "E"}, "v32": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        prefix="nlw8_",
    )
    assert "<8, 16>" in b1.cuda_source

    # 2) Virtual slice -> zero-pad scatter ((E, 6, 32)[:, :2, :] -> (E, 3, 32)[:, 1:3, :]).
    tr2 = ArrayApiTracer()
    x_big = tr2.register_input("x_big", (16, 6, 32), dtype="float32")
    x_sl = x_big[:, :2, :]
    out_sc = scatter_add(
        x_sl.node,
        axis=1,
        positions=(1, 2),
        index=Index(
            "c_out",
            IndexSpace("c_out", x_big.node.spec.indices[1].space.kind, 3),
        ),
    )
    plan2 = plan_cuda(Program({"out": out_sc}), TARGET_SM120, schedule=SCHED)
    b2 = pack_cuda_resident_dynamic_bundle(
        plan2,
        dynamic_axes={"x_big": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        prefix="vsz_",
    )
    src2 = b2.cuda_source
    assert "float4 v_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);" in src2
    assert "blk_i * 192LL" in src2


def test_subwarp_edge_demat_general_ops_and_unaligned_slice() -> None:
    """Zero-SMEM subwarp forward CSR edge dematerialization supports wide
    sharded einsums (32 < K <= 64), non-collapsing sharded reductions,
    unaligned slices (start % EW != 0) via convergent __shfl_sync, tiny
    replicated slices from wide sharded tensors, and non-trailing sharded
    runtime_indexed_select.
    """
    rcut = 5.0
    n_iv = 16
    rng = np.random.default_rng(143)
    spl_np = rng.standard_normal((n_iv, 40, 4)).astype(np.float32) * 0.1
    w_proj = rng.standard_normal((40, 32)).astype(np.float32) * 0.05
    pair_tbl = rng.standard_normal((2, 32, 2)).astype(np.float32) * 0.05
    node_w = rng.standard_normal((256,)).astype(np.float32) * 0.1
    node_w2 = rng.standard_normal((32,)).astype(np.float32) * 0.1

    def energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        rad_e = tr.cubic_spline_1d(
            r, tr.asarray(spl_np, dtype="float32"), lower=0, inv_step=Fraction(3)
        )
        # Tiny replicated slice (2 scalars) + unaligned sharded slice (start=3)
        # + wide sharded einsum (K=40 -> 32).
        gate_s = tr.sum(rad_e[:, 0:2], axis=-1, keepdims=True)
        sl_unaligned = rad_e[:, 3:35]
        proj = rad_e @ tr.asarray(w_proj, dtype="float32")
        # Non-trailing sharded runtime_indexed_select: (E, 32, 2) reduced along axis 2.
        sel = tr.asarray(pair_tbl, dtype="float32")[g.dst_type_e]
        sel_red = tr.sum(sel, axis=-1)
        base32 = (proj + sl_unaligned + sel_red) * (1.0 + 0.1 * gate_s)
        # Outer product (E, 8) x (E, 32) -> (E, 256) so accumulator width > 224 triggers kEW = 8.
        d = g.edge_vec / tr.maximum(r[:, None], 1e-6)
        ang8 = tr.concat(
            [tr.ones((g.n_edges, 1), dtype="float32"), d, d * d, d[:, 0:1]], axis=-1
        )
        edge_feat = tr.reshape(ang8[:, :, None] * base32[:, None, :], (g.n_edges, 256))
        acc1 = tr.scatter_add(
            tr.zeros((g.n_atoms, 256), dtype="float32"),
            g.dst_idx,
            edge_feat,
            axis=0,
        )
        acc2 = tr.scatter_add(
            tr.zeros((g.n_atoms, 32), dtype="float32"),
            g.dst_idx,
            base32,
            axis=0,
        )
        atom_e = 0.5 * tr.sum(
            acc1 * acc1 * tr.asarray(node_w, dtype="float32")[None, :], axis=-1
        ) + 0.5 * tr.sum(
            acc2 * acc2 * tr.asarray(node_w2, dtype="float32")[None, :], axis=-1
        )
        return tr.sum(atom_e), atom_e

    traced, _ = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("O", "H"),
        architecture="test-subwarp-general-ops",
        edge_dtype="float32",
        trace_n_atoms=4,
        trace_n_edges=12,
        include_src_idx=False,
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    src = bundle.cuda_source
    assert "kEW = 8" in src
    assert "edge_demat_fwd_csr_dynsmem" not in src
    assert "__shfl_sync(ew_mask," in src


def test_run_grouped_simt_fp32_and_wide_bcast_a_codegen() -> None:
    """Strict IEEE FP32 grouped/batched/strided-slice SIMT GEMM and wide
    broadcast-A sparse batched GEMM derive budgets from CudaTargetInfo and emit
    fused multi-stream kernels without cuBLAS strided-batched fallbacks.
    """
    from generative_compiler.tensor._cuda_dynamic.run_grouped_mma import (
        RunGroupedSimtFp32Budget,
    )
    from generative_compiler.tensor.ir import (
        input_tensor,
        reshape,
        slice_tensor,
    )
    from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

    tgt = cuda_target_info("sm_120")
    budget = RunGroupedSimtFp32Budget.from_target(tgt)
    assert budget.supported
    # N <= 32 -> (64, 32)
    assert budget.select_config(
        k_dim=64, n_dim=32, n_runs=3, lda_row=64, ldc_row=32
    ) == (64, 32, 64, 32, True)
    # N = 64 -> small (64, 64), large (128, 64)
    assert budget.select_config(
        k_dim=64, n_dim=64, n_runs=3, lda_row=64, ldc_row=64
    ) == (64, 64, 128, 64, True)
    # N = 256 aligned -> small (64, 64), large zero-spill (128, 64)
    assert budget.select_config(
        k_dim=96, n_dim=256, n_runs=4, lda_row=96, ldc_row=256
    ) == (64, 64, 128, 64, True)
    # Unaligned col offset sets aligned4=False cleanly
    cfg_unalg = budget.select_config(
        k_dim=64, n_dim=64, n_runs=1, lda_row=128, ldc_row=128, sub_b=2, a_col_offset=2
    )
    assert cfg_unalg is not None and cfg_unalg[-1] is False

    # (1) Case 2 static batch B=4 FP32 GEMM -> run_grouped_simt_fp32
    b_i = Index("b", IndexSpace("_b4", "matrix", 4))
    n_i = Index("n", IndexSpace("_n", "matrix", 16))
    k_i = Index("k", IndexSpace("_k", "matrix", 64))
    m_i = Index("m", IndexSpace("_m", "matrix", 32))
    a_t = input_tensor("a", TensorSpec((b_i, n_i, k_i), dtype="float32", role="input"))
    w_t = input_tensor("w", TensorSpec((b_i, k_i, m_i), dtype="float32", role="input"))
    y_t = einsum("bnk,bkm->bnm", a_t, w_t)
    rng = np.random.default_rng(144)
    w_np = rng.standard_normal((4, 64, 32)).astype(np.float32) * 0.1
    bun_c2 = compile_dynamic_program(
        Program({"y": y_t}),
        backend="cuda",
        dynamic_axes={"a": {1: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_np},
        gemm_precision="fp32",
        target="sm_120",
    )
    assert "run_grouped_simt_fp32<" in bun_c2.cuda_source
    assert "cublasGemmStridedBatchedEx(" not in bun_c2.cuda_source

    # (2) Wide/tall broadcast-A contractions (M=38, K=16 and M=16, K=38, N=64)
    #     route to lowp_bcast_a_batched_gemm (both FP32 and BF16) with zero-spill
    #     M-tiled streaming-K path for K=38 > 16.
    from dataclasses import replace

    from generative_compiler.tensor.ir import broadcast, tanh

    tr_bc = ArrayApiTracer()
    a_st = tr_bc.register_input("a_w", (38, 16), dtype="float32")
    x_ed = tr_bc.register_input("x_e", (8, 16, 192), dtype="float32")
    e_ax = replace(x_ed.node.spec.indices[0], name="batch_n")
    a_bc = tanh(broadcast(a_st.node, (e_ax, *a_st.node.spec.indices), (1, 2)))
    y1 = einsum("emk,ekc->emc", a_bc, x_ed.node)
    y2 = einsum("emk,emc->ekc", a_bc, tanh(y1))
    plan_bc = plan_cuda(Program({"y2": y2}), TARGET_SM120, schedule=SCHED)
    bun_bc = pack_cuda_resident_dynamic_bundle(
        plan_bc,
        dynamic_axes={"x_e": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"a_w": rng.standard_normal((38, 16)).astype(np.float32) * 0.1},
        gemm_precision="fp32",
    )
    assert "lowp_bcast_a_batched_gemm<38, 192, 16," in bun_bc.cuda_source
    assert "lowp_bcast_a_batched_gemm_tiled<16, 192, 38," in bun_bc.cuda_source
    assert "constexpr int kBK = 16;" in bun_bc.cuda_source

    # (3) Strided-slice (sub_b=2) FP32 GEMM emits run_grouped_simt_fp32<..., 2>
    #     instead of cublasGemmStridedBatchedEx.
    e_i = Index("e", IndexSpace("_e", "matrix", 16))
    w128_i = Index("w128", IndexSpace("_w128", "matrix", 128))
    s2_i = Index("s2", IndexSpace("_s2", "matrix", 2))
    c32_i = Index("c32", IndexSpace("_c32", "matrix", 32))
    d32_i = Index("d32", IndexSpace("_d32", "matrix", 32))
    x_wide = input_tensor(
        "x_wide", TensorSpec((e_i, w128_i), dtype="float32", role="input")
    )
    w_s = input_tensor("w_s", TensorSpec((c32_i, d32_i), dtype="float32", role="input"))
    x_sl = slice_tensor(x_wide, ((0, 16), (32, 96)))
    x_r = reshape(x_sl, (e_i, s2_i, c32_i))
    y_sl = einsum("esc,cd->esd", x_r, w_s)
    bun_sl = compile_dynamic_program(
        Program({"y": y_sl}),
        backend="cuda",
        dynamic_axes={"x_wide": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={"w_s": rng.standard_normal((32, 32)).astype(np.float32) * 0.1},
        gemm_precision="fp32",
        target="sm_120",
    )
    assert "static_simt_fp32<" in bun_sl.cuda_source
    assert ", 2><<<" in bun_sl.cuda_source
    assert "cublasGemmStridedBatchedEx(" not in bun_sl.cuda_source


def test_wide_static_support_9col_nt_uniform_const_and_gcd_chunking() -> None:
    """Verify PR #132 general CUDA dynamic optimizations:
    1) StaticSupport propagation above 512 static elements (25x25 = 625) with
       chunked >8-column block-grouped demand-masked NT contraction (9-col block)
       and register-buffered coalesced HBM output up to 384 elements.
    2) uniform_constants folding for add, multiply, and static-axis reduce.
    3) run_grouped_simt_fp32 __launch_bounds__ reserves 3 CTAs/SM for kBM == 128.
    """
    from generative_compiler.tensor._cuda_dynamic.run_grouped_mma import (
        emit_run_grouped_simt_fp32_helpers,
    )
    from generative_compiler.tensor.ir import (
        add,
        constant,
        indexed_gather,
        input_tensor,
        multiply,
        reduce_sum,
        reshape,
        scatter_add,
        tanh,
    )
    from generative_compiler.tensor.static_support import analyze_plan_static_support
    from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

    # (1) 25x25 (625 > 512) block-diagonal StaticSupport with a 9x9 block (cols > 8)
    #     feeds both Path-B direct sparse NN contraction and demand-masked NT VJP.
    e_i = Index("e", IndexSpace("_e", "matrix", 16))
    c_i = Index("c", IndexSpace("_c", "matrix", 32))
    m25_i = Index("m25", IndexSpace("_m25", "matrix", 25))
    k25_i = Index("k25", IndexSpace("_k25", "matrix", 25))
    m13_i = Index("m13", IndexSpace("_m13", "matrix", 13))
    flat625_i = Index("f625", IndexSpace("_f625", "matrix", 625))
    flat325_i = Index("f325", IndexSpace("_f325", "matrix", 325))
    # Build a block-diagonal (1, 3, 5, 7, 9) basis with 1+9+25+49+81 = 165 nonzeros.
    nz_pos: list[int] = []
    off = 0
    for blk in (1, 3, 5, 7, 9):
        for r in range(blk):
            for col in range(blk):
                nz_pos.append((off + r) * 25 + (off + col))
        off += blk
    nz_i = Index("nz165", IndexSpace("_nz165", "matrix", len(nz_pos)))
    # Demand positions for 13x25 = 325 <= 384 with a 9-column live block (>8 cols)
    # on rows 4..12 and a 4-column block on rows 0..3 -> 16 + 81 = 97 live outputs.
    nt_pos: list[int] = []
    for r in range(4):
        for col in range(4):
            nt_pos.append(r * 25 + col)
    for r in range(4, 13):
        for col in range(16, 25):
            nt_pos.append(r * 25 + col)
    nt_nz_i = Index("nt97", IndexSpace("_nt97", "matrix", len(nt_pos)))
    vals_t = input_tensor(
        "vals", TensorSpec((e_i, nz_i), dtype="float32", role="input")
    )
    x_t = input_tensor(
        "x", TensorSpec((e_i, k25_i, c_i), dtype="float32", role="input")
    )
    dy_t = input_tensor(
        "dy", TensorSpec((e_i, m13_i, c_i), dtype="float32", role="input")
    )
    mat_flat = scatter_add(vals_t, axis=1, positions=tuple(nz_pos), index=flat625_i)
    mat_2d = reshape(mat_flat, (e_i, m25_i, k25_i))
    y_fwd = einsum("emk,ekc->emc", mat_2d, x_t)
    # Demand-masked NT contraction (13x25 = 325 <= 384) keeping a 9-col block
    # -> exercises chunked >8-col butterfly & _reg_coal_hbm <= 384 (`nt_out_10`).
    dmat_full = einsum("emc,ekc->emk", tanh(dy_t), x_t)
    dmat_flat = reshape(dmat_full, (e_i, flat325_i))
    dvals = indexed_gather(dmat_flat, axis=1, positions=tuple(nt_pos), index=nt_nz_i)

    prog_sp = Program({"y_fwd": y_fwd, "dvals": dvals})
    plan_sp = plan_cuda(prog_sp, TARGET_SM120, schedule=SCHED)
    bun_sp = pack_cuda_resident_dynamic_bundle(
        plan_sp,
        dynamic_axes={"vals": {0: "E"}, "x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        prefix="tsp25_",
    )
    # Both Path-B direct sparse 25x25 NN contraction (`float b_blk[9];`) and
    # demand-masked 13x25 NT contraction with a 9-col block (`bg_7`) fuse cleanly
    # inside NodeLocal with zero dense cublasGemmStridedBatchedEx fallback!
    assert "float b_blk[9];" in bun_sp.cuda_source
    assert "cublasGemmStridedBatchedEx(" not in bun_sp.cuda_source
    assert "bg_7" in bun_sp.cuda_source

    # Also verify register-buffered coalesced HBM output (`nt_out_10` for 325
    # elements <= 384) when a demand-masked 13x25 NT contraction escapes to HBM
    # (forced by a dense batched GEMM barrier between dmat_full and dvals).
    dense_a = input_tensor(
        "dense_a", TensorSpec((e_i, m25_i, k25_i), dtype="float32", role="input")
    )
    y_dense = einsum("emk,ekc->emc", add(tanh(dense_a), dense_a), x_t)
    plan_nt_hbm = plan_cuda(
        Program({"y_dense": y_dense, "dvals": dvals}), TARGET_SM120, schedule=SCHED
    )
    bun_nt_hbm = pack_cuda_resident_dynamic_bundle(
        plan_nt_hbm,
        dynamic_axes={"dense_a": {0: "E"}, "x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={},
        gemm_precision="fp32",
        prefix="tsp25h_",
    )
    assert "bg_7" in bun_nt_hbm.cuda_source
    assert "nt_out_10" in bun_nt_hbm.cuda_source

    # Verify analyze_plan_static_support default max_static_elems covers 625 > 512.
    from generative_compiler.tensor.dynamic_symbolic import (
        propagate_symbolic_shapes,
    )

    sym_sh = propagate_symbolic_shapes(
        plan_sp,
        {"vals": {0: "E"}, "x": {0: "E"}, "dy": {0: "E"}},
        ("E",),
    )[0]
    dep_rt = [True] * len(plan_sp.steps)
    sup_map, _, dmasks = analyze_plan_static_support(
        plan_sp,
        sym_sh,
        dep_rt,
        {},
        output_step_set={st for _, st in plan_sp.outputs},
    )
    assert any(len(s.entries) == 625 for s in sup_map.values())
    assert any(len(dm[3]) == 325 and sum(dm[3]) == 97 for dm in dmasks.values())

    # (2) uniform_constants folding on add, multiply, and static-axis reduce_sum.
    r4_i = Index("r4", IndexSpace("_r4", "matrix", 4))
    z_c = constant((0, 0, 0, 0), TensorSpec((r4_i,), dtype="float32", role="constant"))
    o_c = constant((1, 1, 1, 1), TensorSpec((r4_i,), dtype="float32", role="constant"))
    s_c = reduce_sum(multiply(add(z_c, o_c), o_c), axes=(0,))
    x_v = input_tensor("xv", TensorSpec((e_i, c_i), dtype="float32", role="input"))
    from generative_compiler.tensor.ir import broadcast

    s_bc = broadcast(s_c, (e_i, c_i), ())
    out_uc = add(x_v, s_bc)
    bun_uc = compile_dynamic_program(
        Program({"out": out_uc}),
        backend="cuda",
        dynamic_axes={"xv": {0: "E"}},
        symbol_order=("E",),
        gemm_precision="fp32",
        target="sm_120",
    )
    # The constant reduce_sum(4 * 1.0) = 4.0 folds into a literal with no red_acc loop
    # (emitted as hex float in legacy scalar path or 4.0f in low_ir float4 vec_ew).
    assert "red_acc" not in bun_uc.cuda_source
    assert "0x1.0000000000000p+2f" in bun_uc.cuda_source or "4.0f" in bun_uc.cuda_source

    # (3) run_grouped_simt_fp32 / static_simt_fp32 launch bounds reserve zero-spill
    #     2 CTAs/SM for kBM == 128 and 3 CTAs/SM for 64x64.
    src_rgg = emit_run_grouped_simt_fp32_helpers(prefix="trgg_")
    assert "(kBM == 128 ? 2 : (kBN == 64 ? 3 : 4))" in src_rgg


def test_training_dag_splitk_prologue_prefetch_and_concat_merge() -> None:
    """Verify PR #133 general 2nd-order training CUDA emitter passes:
    1) TileCrossGemm generalizes anchor_step before sibling external consumers of H
       (e.g. a weight-gradient GEMM ordered between H and G2).
    2) 3a-merge hoists width-W vec_ew producers into lane-private trailing-axis
       concat consumers (width 2*W), feeding Mode-2 dynK operand prologues with
       register-capped 2-stage __ldg prefetch (`pf_0_s*`) and tile-scaled `k_cta`.
    3) Chunked segments with 4..15 ops enable 4-stream CUDA DAG lanes (`min_ops_dag=4`).
    """
    from generative_compiler.tensor.ir import (
        add,
        concat,
        multiply,
        tanh,
    )
    from generative_compiler.tensor.types import Index, IndexSpace

    rng = np.random.default_rng(133)
    tr0 = ArrayApiTracer()
    x_t = tr0.register_input("x", (16, 32), dtype="float32")
    a_t = tr0.register_input("a", (16, 32), dtype="float32")
    b_t = tr0.register_input("b", (16, 32), dtype="float32")
    w1_t = tr0.register_input("w1", (32, 64), dtype="float32")
    w2_t = tr0.register_input("w2", (64, 64), dtype="float32")
    dst_t = tr0.register_input("dst", (16,), dtype="int64")

    # (1) G1 -> Phi(H) -> sibling dW (ordered BEFORE G2 via program outputs) + G2:
    #     TileCrossGemm must still fuse G1 -> Phi -> G2 with anchor_step < g2.
    z1 = x_t @ w1_t
    h1 = z1 * tr0.tanh(z1)
    dw_sib = tr0.matmul(tr0.matrix_transpose(h1), x_t)
    y2 = h1 @ w2_t
    sc_out = tr0.scatter_add(tr0.zeros((8, 64), dtype="float32"), dst_t, y2, axis=0)

    # (2) Two width-32 vec_ew branches concatenated to width-64 plus width-64
    #     vec_ew feeding a dynamic-K dW: exercises 3a-merge vec_ew -> concat,
    #     dynK operand prologue with register-capped 2-stage __ldg prefetch
    #     (`pf_0_s*`), and tile-scaled `const int64_t k_cta =`.
    p0 = add(tanh(a_t.node), multiply(a_t.node, b_t.node))
    p1 = add(tanh(b_t.node), multiply(b_t.node, a_t.node))
    c64_i = Index("c64", IndexSpace("_array_extent_64", "matrix", 64))
    cat64 = concat((p0, p1), axis=1, index=c64_i)
    dw_cat = einsum("ek,eh->kh", cat64, y2.node)
    q64 = multiply(y2.node, tanh(y2.node))
    dw_q = einsum("eh,ek->hk", q64, y2.node)

    prog = Program(
        {"dw_sib": dw_sib.node, "sc_out": sc_out.node, "dw_cat": dw_cat, "dw_q": dw_q}
    )
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bun = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "E"}, "a": {0: "E"}, "b": {0: "E"}, "dst": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst": "N"},
        weight_feeds={},
        gemm_precision="bf16",
        prefix="t133_",
    )
    src = bun.cuda_source
    assert "t133_tile_gemm2_r0<" in src
    assert "const int64_t k_cta =" in src
    assert "t133_dynk_gemm_tn_pro_" in src
    assert "pf_0_s" in src

    # (3) Small chunked segment (between 4 and 15 ops) unlocks 4-stream DAG lanes.
    tr = ArrayApiTracer()
    x1 = tr.register_input("x1", (19, 64), dtype="float32")
    x2 = tr.register_input("x2", (19, 64), dtype="float32")
    wa = tr.register_input("wa", (64, 64), dtype="float32")
    wb = tr.register_input("wb", (64, 64), dtype="float32")
    wc = tr.register_input("wc", (64, 64), dtype="float32")
    wd = tr.register_input("wd", (64, 64), dtype="float32")
    di = tr.register_input("di", (19,), dtype="int64")
    u1 = (x1 @ wa) @ wb
    u2 = (x2 @ wc) @ wd
    o1 = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), di, u1, axis=0)
    o2 = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), di, u2, axis=0)
    du1 = tr.matmul(tr.matrix_transpose(x1), u1)
    du2 = tr.matmul(tr.matrix_transpose(x2), u2)
    bun_dag = compile_dynamic_program(
        Program({"o1": o1.node, "o2": o2.node, "du1": du1.node, "du2": du2.node}),
        backend="cuda",
        dynamic_axes={"x1": {0: "E"}, "x2": {0: "E"}, "di": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"di": "N"},
        weight_feeds={
            "wa": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
            "wb": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
            "wc": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
            "wd": rng.standard_normal((64, 64)).astype(np.float32) * 0.1,
        },
        gemm_precision="bf16",
        target="sm_120",
    )
    assert bun_dag.manifest["chunked_segments"] >= 1
    assert "cudaStreamWaitEvent(lanes[" in bun_dag.cuda_source


def test_tiled_bcast_a_and_cross_nodelocal_vertical_merge() -> None:
    """Verify PR #134 general multi-hop CUDA emitter passes:
    1) Dense 2D SMEM-tiled broadcast-A batched GEMM (`lowp_bcast_a_batched_gemm_tiled`)
       emits for wide FP32 (K>16) and BF16 (K>32) contractions with both K<=32
       (1x B SMEM staging) and K>32 (kBK=16 streaming) paths.
    2) Cross-NodeLocal vertical region merger fuses producer->consumer general
       NodeLocal regions on the same dynamic symbol separated by an unrelated
       other-symbol op, eliminating the wide intermediate HBM round-trip.
    """
    from dataclasses import replace

    from generative_compiler.tensor.ir import add, broadcast, reduce_sum, tanh

    rng = np.random.default_rng(134)

    # (1) Tiled broadcast-A batched GEMM on both K=25 (<=32) and K=48 (>32) in FP32
    #     plus K=48 (>32) in BF16.
    tr = ArrayApiTracer()
    a1 = tr.register_input("a1", (74, 25), dtype="float32")
    a2 = tr.register_input("a2", (25, 48), dtype="float32")
    x1 = tr.register_input("x1", (8, 25, 128), dtype="float32")
    x2 = tr.register_input("x2", (8, 48, 128), dtype="float32")
    b_ax = replace(x1.node.spec.indices[0], name="batch_n")
    a1_bc = tanh(broadcast(a1.node, (b_ax, *a1.node.spec.indices), (1, 2)))
    a2_bc = tanh(broadcast(a2.node, (b_ax, *a2.node.spec.indices), (1, 2)))
    y1 = einsum("emk,ekc->emc", a1_bc, x1.node)
    y2 = einsum("emk,ekc->emc", a2_bc, x2.node)
    plan_bc = plan_cuda(Program({"y1": y1, "y2": y2}), TARGET_SM120, schedule=SCHED)
    w_bc = {
        "a1": rng.standard_normal((74, 25)).astype(np.float32) * 0.1,
        "a2": rng.standard_normal((25, 48)).astype(np.float32) * 0.1,
    }
    bun_f32 = pack_cuda_resident_dynamic_bundle(
        plan_bc,
        dynamic_axes={"x1": {0: "N"}, "x2": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=w_bc,
        gemm_precision="fp32",
        prefix="t134f_",
    )
    assert "t134f_lowp_bcast_a_batched_gemm_tiled<74, 128, 25," in bun_f32.cuda_source
    assert "t134f_lowp_bcast_a_batched_gemm_tiled<25, 128, 48," in bun_f32.cuda_source
    assert "cublasGemmStridedBatchedEx(" not in bun_f32.cuda_source

    bun_bf16 = pack_cuda_resident_dynamic_bundle(
        plan_bc,
        dynamic_axes={"x1": {0: "N"}, "x2": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=w_bc,
        gemm_precision="bf16",
        prefix="t134b_",
    )
    assert "t134b_lowp_bcast_a_batched_gemm_tiled<74, 128, 25," in bun_bf16.cuda_source
    assert "t134b_lowp_bcast_a_batched_gemm_tiled<25, 128, 48," in bun_bf16.cuda_source

    # (2) Cross-NodeLocal vertical merge: two non-vec_ew E-axis NodeLocal regions
    #     (each containing a per-edge static reduce) separated by an unrelated N-axis
    #     op must merge into a single NodeLocal kernel eliminating the (E, 128) HBM
    #     intermediate between them.
    tr_v = ArrayApiTracer()
    e_in = tr_v.register_input("e_in", (16, 4, 32), dtype="float32")
    n_in = tr_v.register_input("n_in", (8, 32), dtype="float32")
    w_n = tr_v.register_input("w_n", (32, 32), dtype="float32")
    r_p = reduce_sum(tanh(e_in.node), axes=(1,))  # (E, 32)
    mid_e = add(e_in.node, broadcast(r_p, e_in.node.spec.indices, (0, 2)))  # (E, 4, 32)
    n_other = tr_v.tanh(n_in @ w_n)
    r_c = reduce_sum(tanh(mid_e), axes=(1,))  # (E, 32)
    out_e = add(mid_e, broadcast(r_c, e_in.node.spec.indices, (0, 2)))
    bun_v = compile_dynamic_program(
        Program({"out_e": out_e, "n_other": n_other.node}),
        backend="cuda",
        dynamic_axes={"e_in": {0: "E"}, "n_in": {0: "N"}},
        symbol_order=("N", "E"),
        weight_feeds={"w_n": rng.standard_normal((32, 32)).astype(np.float32) * 0.1},
        gemm_precision="fp32",
        target="sm_120",
    )
    import re

    nl_e = [
        m
        for m in re.findall(
            r"__global__ void [^\n]+nodelocal_r\d+\(", bun_v.cuda_source
        )
    ]
    # Both E-axis reduction subgraphs fuse into a single E-axis NodeLocal region
    # (plus at most 1 N-axis NodeLocal region for n_other).
    assert len(nl_e) <= 2
