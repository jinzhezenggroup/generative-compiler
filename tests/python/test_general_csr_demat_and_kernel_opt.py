"""Unit tests for general spline-linear folding, wide edge-demat dynsmem,
in-place static gradient GEMM fusion, shared-A dual-output dynamic-K GEMM,
interleaved-batch strided-batched GEMM elision, and NodeLocal bool masks.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip._graph_builders import (
    _fold_static_linear_into_cubic_splines,
)
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor import Program, execute
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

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
    """Wide edge_demat accumulators (192 < W <= 384) emit opt-in dynamic SMEM
    per-lane forward kernel guarded to n_nodes <= 4096.
    """
    rcut = 5.0
    n_iv = 16
    w_ch = 256  # 192 < 256 <= 384
    rng = np.random.default_rng(11)
    spl_np = rng.standard_normal((n_iv, w_ch, 4)).astype(np.float32) * 0.1
    node_w = rng.standard_normal((w_ch,)).astype(np.float32) * 0.1

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        rad_e = tr.cubic_spline_1d(
            r, tr.asarray(spl_np, dtype="float32"), lower=0, inv_step=Fraction(3)
        )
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
