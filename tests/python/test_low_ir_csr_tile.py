"""Tests for Stage 2A ``low_ir`` ``CsrTileLoop`` IR, guardrails, autotuner, and pipeline."""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.low_ir import (
    AMD_MI300X_CAPABILITIES,
    APPLE_M3_CAPABILITIES,
    APPLE_M3_DF64_CAPABILITIES,
    CPU_CPP_CAPABILITIES,
    CUDA_SM120_CAPABILITIES,
    MAX_CSR_TILE_REGS_PER_THREAD,
    WEBGPU_CAPABILITIES,
    BinaryOp,
    BlockSparseContractStage,
    BufferParam,
    CastOp,
    Const,
    CsrTileLoopSpec,
    CsrTileSchedule,
    DeclArray,
    DeclVar,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    KernelFunc,
    Let,
    LinearGateStage,
    Load,
    LowIrModule,
    LowIrVerificationError,
    OnlineSoftmaxStage,
    ScalarParam,
    Store,
    TargetProfile,
    Var,
    VectorStore,
    WarpShuffle,
    autotune_csr_tile_schedule,
    build_csr_tile_kernel,
    compile_low_ir_for_target,
    emit_cuda_module,
    enumerate_csr_tile_schedules,
    estimate_csr_tile_resources,
    legalize_kernel_for_capabilities,
    optimize_kernel,
    parse_ptxas_verbose,
    verify_kernel,
)
from generative_compiler.low_ir.autotune import _cuda_gencode_flag, _find_nvcc
from generative_compiler.tensor._cuda_dynamic.fusion_pipeline import FusionPassConfig
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generative_compiler.tensor.ir import (
    add,
    broadcast,
    constant,
    divide,
    einsum,
    exp,
    input_tensor,
    multiply,
    reshape,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    slice_tensor,
    tanh,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

# ---------------------------------------------------------------------------
# 1. DeclArray, WarpShuffle, VectorStore & Static Register Estimator (CPU)
# ---------------------------------------------------------------------------


def test_decl_array_static_index_verification_and_reg_estimator() -> None:
    """DeclArray accepts Const / unrolled ForLoop indices and rejects dynamic indices."""
    k_ok = KernelFunc(
        name="decl_array_ok",
        params=(
            BufferParam("x", "f32", readonly=True),
            BufferParam("y", "f32", readonly=False),
            ScalarParam("n", "i32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            DeclArray("acc", "f32", 4, init=Const(0.0, "f32")),
            ForLoop(
                "t",
                Const(0, "i32"),
                Const(4, "i32"),
                (
                    Store(
                        "acc",
                        Var("t", "i32"),
                        Load(
                            "x",
                            BinaryOp("+", Var("tid", "i32"), Var("t", "i32"), "i32"),
                            "f32",
                        ),
                        memspace="local",
                    ),
                ),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
            ),
            VectorStore(
                "y",
                BinaryOp("*", Var("tid", "i32"), Const(4, "i32"), "i32"),
                (
                    Load("acc", Const(0, "i32"), "f32", memspace="local"),
                    Load("acc", Const(1, "i32"), "f32", memspace="local"),
                    Load("acc", Const(2, "i32"), "f32", memspace="local"),
                    Load("acc", Const(3, "i32"), "f32", memspace="local"),
                ),
                "f32",
            ),
        ),
        workgroup_size=(128, 1, 1),
    )
    stats_small = verify_kernel(k_ok)
    assert stats_small.est_regs_per_thread >= 12

    # Larger DeclArray increases static register estimate proportionally.
    k_big = KernelFunc(
        name="decl_array_big",
        params=(BufferParam("y", "f32", readonly=False),),
        body=(
            DeclArray("acc", "f32", 16, init=Const(0.0, "f32")),
            Store(
                "y",
                Const(0, "i32"),
                Load("acc", Const(0, "i32"), "f32", memspace="local"),
            ),
        ),
    )
    stats_big = verify_kernel(k_big)
    assert stats_big.est_regs_per_thread >= stats_small.est_regs_per_thread + 10

    # Reject dynamic thread_id index into DeclArray (would cause local stack spill).
    k_bad_tid = KernelFunc(
        name="decl_array_bad_tid",
        params=(BufferParam("y", "f32", readonly=False),),
        body=(
            Let("tid", "i32", IntrinsicIdx("thread_id", 0, "i32")),
            DeclArray("acc", "f32", 4, init=Const(0.0, "f32")),
            Store(
                "y",
                Const(0, "i32"),
                Load("acc", Var("tid", "i32"), "f32", memspace="local"),
            ),
        ),
    )
    with pytest.raises(
        LowIrVerificationError, match="compile-time Const or unrolled ForLoop"
    ):
        verify_kernel(k_bad_tid)

    # Reject non-unrolled ForLoop var index into DeclArray.
    k_bad_loop = KernelFunc(
        name="decl_array_bad_loop",
        params=(BufferParam("y", "f32", readonly=False),),
        body=(
            DeclArray("acc", "f32", 4, init=Const(0.0, "f32")),
            ForLoop(
                "t",
                Const(0, "i32"),
                Const(4, "i32"),
                (Store("acc", Var("t", "i32"), Const(1.0, "f32"), memspace="local"),),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=False,
            ),
            Store(
                "y",
                Const(0, "i32"),
                Load("acc", Const(0, "i32"), "f32", memspace="local"),
            ),
        ),
    )
    with pytest.raises(
        LowIrVerificationError, match="compile-time Const or unrolled ForLoop"
    ):
        verify_kernel(k_bad_loop)

    # Reject dynamic-stop ForLoop even if unroll=True.
    k_bad_dyn = KernelFunc(
        name="decl_array_bad_dyn",
        params=(BufferParam("y", "f32", readonly=False), ScalarParam("n", "i32")),
        body=(
            DeclArray("acc", "f32", 4, init=Const(0.0, "f32")),
            ForLoop(
                "t",
                Const(0, "i32"),
                Var("n", "i32"),
                (Store("acc", Var("t", "i32"), Const(1.0, "f32"), memspace="local"),),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
            ),
            Store(
                "y",
                Const(0, "i32"),
                Load("acc", Const(0, "i32"), "f32", memspace="local"),
            ),
        ),
    )
    with pytest.raises(
        LowIrVerificationError, match="compile-time Const or unrolled ForLoop"
    ):
        verify_kernel(k_bad_dyn)

    # Reject out-of-bounds constant index.
    k_bad_oob = KernelFunc(
        name="decl_array_oob",
        params=(BufferParam("y", "f32", readonly=False),),
        body=(
            DeclArray("acc", "f32", 4, init=Const(0.0, "f32")),
            Store(
                "y",
                Const(0, "i32"),
                Load("acc", Const(4, "i32"), "f32", memspace="local"),
            ),
        ),
    )
    with pytest.raises(LowIrVerificationError, match="out of bounds"):
        verify_kernel(k_bad_oob)


def test_primitives_emit_and_legalize_across_all_five_targets() -> None:
    """DeclArray + WarpShuffle + VectorStore verify, legalize, and emit on all 5 backends."""
    kern = KernelFunc(
        name="shfl_vec_store_demo",
        params=(
            BufferParam("src", "f32", readonly=True),
            BufferParam("dst", "f32", readonly=False),
            ScalarParam("n", "i32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            DeclArray("buf", "f32", 4, init=Const(0.0, "f32")),
            DeclVar("bcast", "f32", Const(0.0, "f32")),
            Let("v", "f32", Load("src", Var("tid", "i32"), "f32")),
            WarpShuffle(
                "idx", "bcast", Var("v", "f32"), Const(0, "i32"), width=32, dtype="f32"
            ),
            ForLoop(
                "k",
                Const(0, "i32"),
                Const(4, "i32"),
                (
                    Store(
                        "buf",
                        Var("k", "i32"),
                        BinaryOp(
                            "+",
                            Var("bcast", "f32"),
                            CastOp(Var("k", "i32"), "f32"),
                            "f32",
                        ),
                        memspace="local",
                    ),
                ),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
            ),
            IfStmt(
                BinaryOp("<", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (
                    VectorStore(
                        "dst",
                        BinaryOp("*", Var("tid", "i32"), Const(4, "i32"), "i32"),
                        (
                            Load("buf", Const(0, "i32"), "f32", memspace="local"),
                            Load("buf", Const(1, "i32"), "f32", memspace="local"),
                            Load("buf", Const(2, "i32"), "f32", memspace="local"),
                            Load("buf", Const(3, "i32"), "f32", memspace="local"),
                        ),
                        "f32",
                    ),
                ),
            ),
        ),
        workgroup_size=(128, 1, 1),
    )
    opt_k, _ = optimize_kernel(kern)
    verify_kernel(opt_k)
    mod = LowIrModule(kernels=(opt_k,))

    cuda_art = compile_low_ir_for_target(
        mod, "cuda", capabilities=CUDA_SM120_CAPABILITIES
    )
    assert "float buf[4];" in cuda_art.source
    assert "__shfl_sync(" in cuda_art.source
    assert "make_float4(" in cuda_art.source

    hip_art = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_MI300X_CAPABILITIES
    )
    assert "__shfl(" in hip_art.source
    assert "make_float4(" in hip_art.source

    metal_art = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_CAPABILITIES
    )
    assert "simd_shuffle(" in metal_art.source
    assert "float4(" in metal_art.source

    wgsl_art = compile_low_ir_for_target(mod, "wgsl", capabilities=WEBGPU_CAPABILITIES)
    assert "array<f32, 4>" in wgsl_art.source
    assert "_lws_smem_f32" in wgsl_art.source  # WarpShuffle legalized to shared memory!

    cpp_art = compile_low_ir_for_target(mod, "cpp", capabilities=CPU_CPP_CAPABILITIES)
    assert "float buf[_gc_spmd_nt][4];" in cpp_art.source
    assert "make_float4" not in cpp_art.source  # Scalarized cleanly for CPU!

    # Verify Dekker df64 legalization with f64 DeclArray + VectorStore.
    k_f64 = KernelFunc(
        name="df64_decl_vec",
        params=(BufferParam("out", "f64", readonly=False),),
        body=(
            DeclArray("tmp", "f64", 2, init=Const(1.25, "f64")),
            VectorStore(
                "out",
                Const(0, "i32"),
                (
                    Load("tmp", Const(0, "i32"), "f64", memspace="local"),
                    Load("tmp", Const(1, "i32"), "f64", memspace="local"),
                ),
                "f64",
            ),
        ),
        workgroup_size=(64, 1, 1),
    )
    leg_df64, rep = legalize_kernel_for_capabilities(k_f64, APPLE_M3_DF64_CAPABILITIES)
    assert rep.fp64_dekker_lowered > 0
    verify_kernel(leg_df64)


# ---------------------------------------------------------------------------
# 2. CsrTileLoop Resource Guardrails & Multi-Target Emission (CPU)
# ---------------------------------------------------------------------------


def test_csr_tile_resource_guardrails_and_split_out_blocks() -> None:
    """sm_120 guardrails reject >64-reg schedules and auto-split wide C_out."""
    target = TargetProfile.cuda_sm120()
    spec_wide = CsrTileLoopSpec(
        name="wide_gated_softmax",
        dtype="f32",
        in_dim=64,
        out_dim=512,
        linear_gate_stage=LinearGateStage(
            weight_buf="w_uv",
            bias_buf="b_uv",
            in_dim=64,
            out_dim=512,
            activation="silu",
            gated=True,
        ),
        online_softmax_stage=OnlineSoftmaxStage(num_heads=8, eps=1e-6),
    )

    # Naive unsplit schedule (tm=16, split_out_blocks=1) must violate alloc_regs <= 64!
    bad_sched = CsrTileSchedule(
        tm=16, pk=32, warps=4, occ=4, stages=1, split_out_blocks=1
    )
    bad_est = estimate_csr_tile_resources(spec_wide, bad_sched, target)
    assert not bad_est.feasible
    assert bad_est.alloc_regs > MAX_CSR_TILE_REGS_PER_THREAD

    # Enumerator automatically splits output channels so alloc_regs <= 64 and SMEM fits!
    ranked = enumerate_csr_tile_schedules(spec_wide, target)
    feasible = [(sc, est) for sc, est in ranked if est.feasible]
    assert feasible, (
        "expected at least one feasible split_out_blocks schedule for C_out=512"
    )
    best_sc, best_est = feasible[0]
    assert best_est.alloc_regs <= MAX_CSR_TILE_REGS_PER_THREAD
    assert best_sc.split_out_blocks >= math.ceil(512 / (32 * best_sc.tm))
    assert best_sc.split_out_blocks > 1

    # Verify the generated kernel AST has zero RawStmt and passes verification.
    kern = build_csr_tile_kernel(spec_wide, best_sc, target=target)
    stats = verify_kernel(kern, max_shared_bytes=target.max_shared_bytes)
    assert stats.num_raw_stmts == 0
    assert stats.num_atomics == 0
    assert stats.shared_bytes <= target.max_shared_bytes


def test_csr_tile_kernel_all_stages_five_targets() -> None:
    """CsrTileLoop AST (basis + block-sparse + linear-gate + online softmax) emits on all 5 targets."""
    spec = CsrTileLoopSpec(
        name="csr_tile_full_stack",
        dtype="f32",
        in_dim=32,
        out_dim=32,
        idx_dtype="i32",
        basis_stmts=(
            Let(
                "_edge_scale",
                "f32",
                Load("edge_s", Var("_e", "i64"), "f32", readonly_cache=True),
            ),
        ),
        extra_params=(BufferParam("edge_s", "f32", readonly=True),),
        block_sparse_stage=BlockSparseContractStage(
            weight_buf="w_bs",
            in_dim=32,
            out_dim=32,
            blocks=((0, 16, 0, 16), (16, 16, 16, 16)),
        ),
        linear_gate_stage=LinearGateStage(
            weight_buf="w_lg",
            bias_buf="b_lg",
            in_dim=32,
            out_dim=32,
            activation="silu",
            gated=True,
        ),
        online_softmax_stage=OnlineSoftmaxStage(
            num_heads=2,
            logit_expr=Var("_edge_scale", "f32"),
            eps=1e-6,
        ),
    )
    sched = CsrTileSchedule(tm=1, pk=32, warps=2, occ=2, stages=2, split_out_blocks=1)
    kern = build_csr_tile_kernel(spec, sched, target=TargetProfile.cuda_sm120())
    stats = verify_kernel(kern)
    assert stats.num_raw_stmts == 0
    assert stats.num_atomics == 0

    mod = LowIrModule(kernels=(kern,))
    for tgt_name, caps in (
        ("cuda", CUDA_SM120_CAPABILITIES),
        ("hip", AMD_MI300X_CAPABILITIES),
        ("metal", APPLE_M3_CAPABILITIES),
        ("wgsl", WEBGPU_CAPABILITIES),
        ("cpp", CPU_CPP_CAPABILITIES),
    ):
        art = compile_low_ir_for_target(mod, tgt_name, capabilities=caps)
        assert len(art.source) > 200
        if tgt_name == "cuda":
            assert "cp.async.cg.shared.global" in art.source
            assert "__shfl_sync(" in art.source
        else:
            assert "cp.async" not in art.source


# ---------------------------------------------------------------------------
# 3. Autotuner ptxas Parser, Guardrail Audit & Atomic Cache (CPU)
# ---------------------------------------------------------------------------


def test_ptxas_parser_and_autotuner_guardrail_audit(tmp_path: Path) -> None:
    """ptxas parser handles mangled names and autotuner enforces reg<=64 & stack==0."""
    sample_stderr = (
        "ptxas info    : 0 bytes gmem\n"
        "ptxas info    : Compiling entry function '_Z12_gc_at_csr_0PfPKfPKlS2_ll' for 'sm_120'\n"
        "ptxas info    : Function properties for _Z12_gc_at_csr_0PfPKfPKlS2_ll\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 42 registers, used 1 barriers\n"
        "ptxas info    : Compiling entry function '_Z12_gc_at_csr_1PfPKfPKlS2_ll' for 'sm_120'\n"
        "ptxas info    : Function properties for _Z12_gc_at_csr_1PfPKfPKlS2_ll\n"
        "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
        "ptxas info    : Used 72 registers, used 1 barriers\n"
    )
    parsed = parse_ptxas_verbose(sample_stderr)
    assert parsed["_gc_at_csr_0"]["regs"] == 42
    assert parsed["_gc_at_csr_0"]["stack_bytes"] == 0
    assert parsed["_gc_at_csr_0"]["spill_bytes"] == 0
    assert parsed["_gc_at_csr_1"]["regs"] == 72
    assert parsed["_gc_at_csr_1"]["stack_bytes"] == 32
    assert parsed["_gc_at_csr_1"]["spill_bytes"] == 32

    assert (
        _cuda_gencode_flag(TargetProfile.cuda_sm120())
        == "-gencode=arch=compute_120,code=sm_120"
    )
    assert (
        _cuda_gencode_flag(TargetProfile.cuda_sm80())
        == "-gencode=arch=compute_80,code=sm_80"
    )

    spec = CsrTileLoopSpec(
        name="at_audit_test",
        dtype="f32",
        in_dim=32,
        out_dim=64,
        linear_gate_stage=LinearGateStage("w", None, 32, 64, "silu", gated=False),
    )

    call_idx = 0

    def _fake_bench(sc: CsrTileSchedule) -> tuple[float, int, int]:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            # Fastest, but spills stack -> MUST be rejected!
            return (0.10, 48, 16)
        if call_idx == 2:
            # Second fastest, but regs=72 > 64 -> MUST be rejected!
            return (0.20, 72, 0)
        # Clean <=64 regs, 0 stack -> MUST win!
        return (0.35 + 0.05 * call_idx, 48, 0)

    res1 = autotune_csr_tile_schedule(
        spec,
        TargetProfile.cuda_sm120(),
        cache_dir=tmp_path,
        max_candidates=4,
        bench_fn=_fake_bench,
    )
    assert not res1.cache_hit
    assert not res1.fallback_to_cost_model
    assert res1.best_ptxas_regs == 48
    assert res1.best_ptxas_stack_bytes == 0
    assert res1.best_time_ms is not None and res1.best_time_ms >= 0.35
    # Verify rejected candidates record audit errors.
    assert not res1.candidates[0].valid and "stack_bytes" in res1.candidates[0].error
    assert not res1.candidates[1].valid and "reg audit" in res1.candidates[1].error

    # Second call hits persistent JSON cache without calling bench_fn.
    res2 = autotune_csr_tile_schedule(
        spec,
        TargetProfile.cuda_sm120(),
        cache_dir=tmp_path,
        max_candidates=4,
        bench_fn=lambda _sc: pytest.fail("should hit cache"),
    )
    assert res2.cache_hit
    assert res2.best_schedule == res1.best_schedule
    assert res2.best_ptxas_regs == 48


# ---------------------------------------------------------------------------
# 4. DynamicFusionPipeline Integration: Match, Claim, Disable, Bisect (CPU)
# ---------------------------------------------------------------------------


def _build_dynamic_csr_softmax_plan() -> tuple[object, dict[str, np.ndarray]]:
    """Build a dynamic TensorIR CSR gather -> gated linear -> segmented softmax -> scatter plan."""
    n_sp = IndexSpace("N", "batch", 16)
    e_sp = IndexSpace("E", "auxiliary", 64)
    k_sp = IndexSpace("K", "component", 32)
    c2_sp = IndexSpace("C2", "component", 64)
    c_sp = IndexSpace("C", "component", 32)

    n_i = Index("n", n_sp)
    e_i = Index("e", e_sp)
    k_i = Index("k", k_sp)
    c2_i = Index("c2", c2_sp)
    c_i = Index("c", c_sp)

    src_feat = input_tensor("src_feat", TensorSpec((n_i, k_i), "float32", role="input"))
    src_idx = input_tensor("src_idx", TensorSpec((e_i,), "int64", role="input"))
    dst_idx = input_tensor("dst_idx", TensorSpec((e_i,), "int64", role="input"))
    logits = input_tensor("logits", TensorSpec((e_i,), "float32", role="input"))
    w_uv = input_tensor("w_uv", TensorSpec((k_i, c2_i), "float32", role="input"))

    g = runtime_indexed_select(src_feat, ((0, src_idx),), e_i)
    proj = einsum("ek,kd->ed", g, w_uv)
    u = reshape(slice_tensor(proj, ((0, 64), (0, 32))), (e_i, c_i))
    v = reshape(slice_tensor(proj, ((0, 64), (32, 64))), (e_i, c_i))
    msg = multiply(tanh(u), v)

    neg_inf = broadcast(
        constant("-1000000000", TensorSpec((), "float32", role="constant")),
        (n_i,),
        axes=(),
    )
    m_dst = runtime_indexed_max(neg_inf, logits, ((0, dst_idx),))
    m_e = runtime_indexed_select(m_dst, ((0, dst_idx),), e_i)
    w_un = exp(add(logits, m_e, coefficients=(1, -1)))
    l_dst = runtime_indexed_scatter_add(w_un, ((0, dst_idx),), (n_i,))
    w_b = broadcast(w_un, (e_i, c_i), axes=(0,))
    num = runtime_indexed_scatter_add(multiply(msg, w_b), ((0, dst_idx),), (n_i, c_i))
    eps = broadcast(
        constant("1/1000000", TensorSpec((), "float32", role="constant")),
        (n_i,),
        axes=(),
    )
    denom = broadcast(add(l_dst, eps), (n_i, c_i), axes=(0,))
    out = divide(num, denom)

    prog = Program(outputs={"out": out})
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_120"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
    )
    rng = np.random.default_rng(7)
    weights = {"w_uv": rng.standard_normal((32, 64)).astype(np.float32) * 0.2}
    return plan, weights


def test_dynamic_fusion_pipeline_csr_tile_loop_claim_and_disable() -> None:
    """csr_tile_loop pass matches, claims via RegionClaimTable, and disables cleanly."""
    plan, _weights = _build_dynamic_csr_softmax_plan()
    dyn_axes = {
        "src_feat": {0: "N"},
        "src_idx": {0: "E"},
        "dst_idx": {0: "E"},
        "logits": {0: "E"},
    }

    src_on, man_on = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        static_input_names=("w_uv",),
        gemm_precision="fp32",
    )
    assert man_on["csr_tile_loop_count"] == 1
    fp_on = man_on["fusion_pipeline"]
    assert "csr_tile_loop" in fp_on["matched_passes"]
    by_id = {d["pass_id"]: d for d in fp_on["decisions"]}
    assert by_id["csr_tile_loop"]["priority"] == 15
    assert by_id["csr_tile_loop"]["role"] == "primary"
    assert by_id["csr_tile_loop"]["status"] == "matched"
    assert by_id["csr_tile_loop"]["claimed_count"] > 0
    assert "csr_tile_m0" in src_on
    assert "csr_tile_fb_m0" in src_on
    assert "__shfl_sync(" in src_on

    # Verify FusionPassConfig(disabled_passes=frozenset({"csr_tile_loop"})) disables cleanly.
    cfg = FusionPassConfig(disabled_passes=frozenset({"csr_tile_loop"}))
    src_off, man_off = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        static_input_names=("w_uv",),
        gemm_precision="fp32",
        disabled_fusion_passes=cfg.disabled_passes,
    )
    assert man_off["csr_tile_loop_count"] == 0
    assert "csr_tile_m0" not in src_off
    by_id_off = {d["pass_id"]: d for d in man_off["fusion_pipeline"]["decisions"]}
    assert by_id_off["csr_tile_loop"]["status"] == "disabled"
    assert not by_id_off["csr_tile_loop"]["matched"]

    # Verify prefix bisection (max_fusion_passes=1 skips priority=15 csr_tile_loop).
    _, man_bi = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        static_input_names=("w_uv",),
        gemm_precision="fp32",
        max_fusion_passes=1,
    )
    by_id_bi = {d["pass_id"]: d for d in man_bi["fusion_pipeline"]["decisions"]}
    assert by_id_bi["csr_tile_loop"]["status"] == "bisected_out"
    assert man_bi["csr_tile_loop_count"] == 0


# ---------------------------------------------------------------------------
# 5. Real RTX 5090 (sm_120) GPU Parity, ptxas Audit & Speedup Tests
# ---------------------------------------------------------------------------


def _require_cuda_gpu() -> None:
    """Skip GPU tests cleanly on CPU-only hosts without nvcc or a visible CUDA device."""
    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")
    assert nvcc is not None
    candidates = ["libcudart.so"]
    nvcc_lib = Path(nvcc).resolve().parent.parent / "lib64" / "libcudart.so"
    if nvcc_lib.is_file():
        candidates.append(str(nvcc_lib))
    for lib_name in candidates:
        try:
            libcudart = ctypes.CDLL(lib_name)
            count = ctypes.c_int(0)
            if (
                libcudart.cudaGetDeviceCount(ctypes.byref(count)) == 0
                and count.value > 0
            ):
                return
        except (OSError, AttributeError):
            continue
    pytest.skip("no visible CUDA GPU device")


def _compile_sm120_with_ptxas(
    cu_src: str, cu_path: Path, so_path: Path
) -> tuple[ctypes.CDLL, dict[str, dict[str, int]]]:
    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")
    assert nvcc is not None
    cu_path.write_text(cu_src, encoding="utf-8")
    proc = subprocess.run(
        [
            nvcc,
            "-O3",
            "-gencode=arch=compute_120,code=sm_120",
            "-Xptxas=-v",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_path),
            "-o",
            str(so_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvcc failed:\n{proc.stderr}\n{proc.stdout}")
    ptxas = parse_ptxas_verbose(proc.stderr + "\n" + proc.stdout)
    return ctypes.CDLL(str(so_path)), ptxas


def _make_uneven_csr_graph(
    n_nodes: int, avg_deg: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic CSR graph with empty rows (deg=0), deg=1, and hubs."""
    rng = np.random.default_rng(seed)
    degs = rng.integers(0, 2 * avg_deg + 1, size=n_nodes, dtype=np.int64)
    # Force explicit empty rows and single-edge rows for edge-case coverage.
    degs[0] = 0
    if n_nodes > 5:
        degs[3] = 0
        degs[4] = 1
        degs[-1] = 0
    row_ptr = np.zeros(n_nodes + 1, dtype=np.int64)
    np.cumsum(degs, out=row_ptr[1:])
    n_edges = int(row_ptr[-1])
    src_idx = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
    dst_idx = np.repeat(np.arange(n_nodes, dtype=np.int64), degs)
    return row_ptr, src_idx, dst_idx


def _ref_csr_tile(
    src_feat: np.ndarray,
    row_ptr: np.ndarray,
    src_idx: np.ndarray,
    *,
    bs_blocks: tuple[tuple[int, int, int, int], ...] | None = None,
    w_bs: np.ndarray | None = None,
    w_lg: np.ndarray | None = None,
    b_lg: np.ndarray | None = None,
    activation: str | None = None,
    gated: bool = False,
    edge_logit: np.ndarray | None = None,
    num_heads: int = 1,
    eps: float = 1e-6,
) -> np.ndarray:
    """High-precision FP64 reference for CsrTileLoop."""
    n_nodes = len(row_ptr) - 1
    x = src_feat[src_idx].astype(np.float64)
    if bs_blocks is not None and w_bs is not None:
        bs_out_dim = max(os_ + ol for _, _, os_, ol in bs_blocks)
        mid = np.zeros((len(src_idx), bs_out_dim), dtype=np.float64)
        off = 0
        for in_s, in_l, out_s, out_l in bs_blocks:
            wb = w_bs[off : off + in_l * out_l].reshape(in_l, out_l).astype(np.float64)
            mid[:, out_s : out_s + out_l] += x[:, in_s : in_s + in_l] @ wb
            off += in_l * out_l
        x = mid

    if w_lg is not None:
        proj = x @ w_lg.astype(np.float64)
        if b_lg is not None:
            proj = proj + b_lg.astype(np.float64)
        if gated:
            half = proj.shape[1] // 2
            u, v = proj[:, :half], proj[:, half:]
            if activation == "silu":
                u = u / (1.0 + np.exp(-u))
            elif activation == "tanh":
                u = np.tanh(u)
            msg = u * v
        else:
            if activation == "silu":
                msg = proj / (1.0 + np.exp(-proj))
            elif activation == "tanh":
                msg = np.tanh(proj)
            else:
                msg = proj
    else:
        msg = np.tanh(x) if activation == "tanh" else x

    out_dim = msg.shape[1]
    out = np.zeros((n_nodes, out_dim), dtype=np.float64)
    if edge_logit is None:
        for dst in range(n_nodes):
            s, e = int(row_ptr[dst]), int(row_ptr[dst + 1])
            if s < e:
                out[dst] = msg[s:e].sum(axis=0)
    else:
        hdim = out_dim // num_heads
        logits = edge_logit.astype(np.float64).reshape(len(src_idx), num_heads)
        for dst in range(n_nodes):
            s, e = int(row_ptr[dst]), int(row_ptr[dst + 1])
            if s == e:
                continue
            for h in range(num_heads):
                lh = logits[s:e, h]
                w = np.exp(lh - float(np.max(lh)))
                out[dst, h * hdim : (h + 1) * hdim] = np.sum(
                    w[:, None] * msg[s:e, h * hdim : (h + 1) * hdim], axis=0
                ) / (float(np.sum(w)) + eps)
    return out.astype(np.float32)


@pytest.mark.gpu
def test_gpu_csr_tile_parity_and_ptxas_sm120(tmp_path: Path) -> None:
    """Verify exact FP32 parity (<=1e-5) + <=64 regs + 0 stack bytes on RTX 5090."""
    _require_cuda_gpu()
    target = TargetProfile.cuda_sm120()
    n_nodes = 256
    row_ptr, src_idx, _ = _make_uneven_csr_graph(n_nodes, avg_deg=24, seed=101)
    n_edges = len(src_idx)
    rng = np.random.default_rng(202)
    src_feat = (rng.standard_normal((n_nodes, 64)) * 0.3).astype(np.float32)

    # Variant A: stages=2 cp.async.cg hoisted Linear(64->64, silu) + bias
    spec_a = CsrTileLoopSpec(
        name="k_lin_async",
        dtype="f32",
        in_dim=64,
        out_dim=64,
        linear_gate_stage=LinearGateStage("w", "b", 64, 64, "silu", gated=False),
    )
    sched_a = CsrTileSchedule(tm=2, pk=32, warps=4, occ=4, stages=2, split_out_blocks=1)
    kern_a = build_csr_tile_kernel(spec_a, sched_a, target=target)

    # Variant B: Gated SwiGLU Linear(64->64) + OnlineSoftmax(4 heads)
    spec_b = CsrTileLoopSpec(
        name="k_gated_softmax",
        dtype="f32",
        in_dim=64,
        out_dim=64,
        linear_gate_stage=LinearGateStage("w", "b", 64, 64, "silu", gated=True),
        online_softmax_stage=OnlineSoftmaxStage(num_heads=4, eps=1e-6),
    )
    sched_b = CsrTileSchedule(tm=2, pk=32, warps=4, occ=2, stages=2, split_out_blocks=1)
    kern_b = build_csr_tile_kernel(spec_b, sched_b, target=target)

    # Variant C: BlockSparse(64->32) -> Linear(32->64, tanh) + OnlineSoftmax(2 heads)
    bs_blocks = ((0, 32, 0, 16), (32, 32, 16, 16))
    spec_c = CsrTileLoopSpec(
        name="k_bs_lin_softmax",
        dtype="f32",
        in_dim=64,
        out_dim=64,
        block_sparse_stage=BlockSparseContractStage("w_bs", 64, 32, bs_blocks),
        linear_gate_stage=LinearGateStage("w", None, 32, 64, "tanh", gated=False),
        online_softmax_stage=OnlineSoftmaxStage(num_heads=2, eps=1e-6),
    )
    sched_c = CsrTileSchedule(tm=2, pk=32, warps=4, occ=4, stages=1, split_out_blocks=1)
    kern_c = build_csr_tile_kernel(spec_c, sched_c, target=target)

    mod = LowIrModule(kernels=(kern_a, kern_b, kern_c))
    cu_body = emit_cuda_module(mod, standalone=True, emit_launch_wrappers=True)
    cu_helpers = """
extern "C" int _dev_cnt() { int c = 0; return cudaGetDeviceCount(&c) == cudaSuccess ? c : 0; }
extern "C" void* _dalloc(size_t nb) { void* p = nullptr; return cudaMalloc(&p, nb) == cudaSuccess ? p : nullptr; }
extern "C" void _dfree(void* p) { if (p) cudaFree(p); }
extern "C" int _h2d(void* d, const void* h, size_t nb) { return (int)cudaMemcpy(d, h, nb, cudaMemcpyHostToDevice); }
extern "C" int _d2h(void* h, const void* d, size_t nb) { return (int)cudaMemcpy(h, d, nb, cudaMemcpyDeviceToHost); }
extern "C" int _sync() { return (int)cudaDeviceSynchronize(); }
"""
    lib, ptxas = _compile_sm120_with_ptxas(
        cu_body + "\n" + cu_helpers, tmp_path / "parity.cu", tmp_path / "libparity.so"
    )
    lib._dev_cnt.restype = ctypes.c_int
    if lib._dev_cnt() < 1:
        pytest.skip("no visible CUDA GPU")

    # Verify strict sm_120 ptxas register & stack-frame guardrails!
    for kn in ("k_lin_async", "k_gated_softmax", "k_bs_lin_softmax"):
        assert kn in ptxas, f"missing ptxas stats for {kn}"
        assert ptxas[kn]["regs"] <= 64, f"{kn} used {ptxas[kn]['regs']} regs > 64"
        assert ptxas[kn]["stack_bytes"] == 0, (
            f"{kn} spilled {ptxas[kn]['stack_bytes']}B stack"
        )
        assert ptxas[kn]["spill_bytes"] == 0, (
            f"{kn} spilled {ptxas[kn]['spill_bytes']}B"
        )

    lib._dalloc.argtypes = [ctypes.c_size_t]
    lib._dalloc.restype = ctypes.c_void_p
    lib._dfree.argtypes = [ctypes.c_void_p]
    lib._h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib._d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]

    def _to_dev(arr: np.ndarray) -> ctypes.c_void_p:
        arr_c = np.ascontiguousarray(arr)
        p = lib._dalloc(arr_c.nbytes)
        assert p
        assert lib._h2d(p, arr_c.ctypes.data, arr_c.nbytes) == 0
        return p

    d_x = _to_dev(src_feat)
    d_rp = _to_dev(row_ptr)
    d_si = _to_dev(src_idx)
    d_out = lib._dalloc(n_nodes * 64 * 4)

    try:
        # Check Variant A
        w_a = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
        b_a = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
        d_wa, d_ba = _to_dev(w_a), _to_dev(b_a)
        lib.launch_k_lin_async.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 2
        assert (
            lib.launch_k_lin_async(d_out, d_x, d_rp, d_si, d_wa, d_ba, n_nodes, n_edges)
            == 0
        )
        assert lib._sync() == 0
        out_a = np.empty((n_nodes, 64), dtype=np.float32)
        assert lib._d2h(out_a.ctypes.data, d_out, out_a.nbytes) == 0
        ref_a = _ref_csr_tile(
            src_feat, row_ptr, src_idx, w_lg=w_a, b_lg=b_a, activation="silu"
        )
        err_a = float(np.max(np.abs(out_a - ref_a)))
        assert err_a <= 1e-5, f"Variant A max_abs_err={err_a}"
        assert np.all(out_a[0] == 0.0) and np.all(out_a[-1] == 0.0)
        lib._dfree(d_wa)
        lib._dfree(d_ba)

        # Check Variant B (Gated SwiGLU + 4-head Online Softmax)
        w_b = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
        b_b = (rng.standard_normal((128,)) * 0.1).astype(np.float32)
        logits_b = (rng.standard_normal((n_edges, 4)) * 1.5).astype(np.float32)
        d_wb, d_bb, d_lb = _to_dev(w_b), _to_dev(b_b), _to_dev(logits_b)
        lib.launch_k_gated_softmax.argtypes = [ctypes.c_void_p] * 7 + [
            ctypes.c_int64
        ] * 2
        assert (
            lib.launch_k_gated_softmax(
                d_out, d_x, d_rp, d_si, d_wb, d_bb, d_lb, n_nodes, n_edges
            )
            == 0
        )
        assert lib._sync() == 0
        out_b = np.empty((n_nodes, 64), dtype=np.float32)
        assert lib._d2h(out_b.ctypes.data, d_out, out_b.nbytes) == 0
        ref_b = _ref_csr_tile(
            src_feat,
            row_ptr,
            src_idx,
            w_lg=w_b,
            b_lg=b_b,
            activation="silu",
            gated=True,
            edge_logit=logits_b,
            num_heads=4,
            eps=1e-6,
        )
        err_b = float(np.max(np.abs(out_b - ref_b)))
        assert err_b <= 1e-5, f"Variant B max_abs_err={err_b}"
        assert np.all(out_b[0] == 0.0) and np.all(out_b[-1] == 0.0)
        lib._dfree(d_wb)
        lib._dfree(d_bb)
        lib._dfree(d_lb)

        # Check Variant C (BlockSparse + Linear + 2-head Online Softmax)
        w_bs = (rng.standard_normal((32 * 16 + 32 * 16,)) * 0.25).astype(np.float32)
        w_c = (rng.standard_normal((32, 64)) * 0.2).astype(np.float32)
        logits_c = (rng.standard_normal((n_edges, 2)) * 1.2).astype(np.float32)
        d_wbs, d_wc, d_lc = _to_dev(w_bs), _to_dev(w_c), _to_dev(logits_c)
        lib.launch_k_bs_lin_softmax.argtypes = [ctypes.c_void_p] * 7 + [
            ctypes.c_int64
        ] * 2
        assert (
            lib.launch_k_bs_lin_softmax(
                d_out, d_x, d_rp, d_si, d_wbs, d_wc, d_lc, n_nodes, n_edges
            )
            == 0
        )
        assert lib._sync() == 0
        out_c = np.empty((n_nodes, 64), dtype=np.float32)
        assert lib._d2h(out_c.ctypes.data, d_out, out_c.nbytes) == 0
        ref_c = _ref_csr_tile(
            src_feat,
            row_ptr,
            src_idx,
            bs_blocks=bs_blocks,
            w_bs=w_bs,
            w_lg=w_c,
            activation="tanh",
            edge_logit=logits_c,
            num_heads=2,
            eps=1e-6,
        )
        err_c = float(np.max(np.abs(out_c - ref_c)))
        assert err_c <= 1e-5, f"Variant C max_abs_err={err_c}"
        lib._dfree(d_wbs)
        lib._dfree(d_wc)
        lib._dfree(d_lc)
    finally:
        lib._dfree(d_x)
        lib._dfree(d_rp)
        lib._dfree(d_si)
        lib._dfree(d_out)


@pytest.mark.gpu
def test_gpu_autotune_and_rtx5090_speedup_benchmark(tmp_path: Path) -> None:
    """Autotune on sm_120 and verify real speedup of csr_tile_loop vs unfused on N=4096, E=256K."""
    _require_cuda_gpu()
    target = TargetProfile.cuda_sm120()
    spec = CsrTileLoopSpec(
        name="bench_csr_tile_gated_sm",
        dtype="f32",
        in_dim=64,
        out_dim=64,
        linear_gate_stage=LinearGateStage("w", "b", 64, 64, "silu", gated=True),
        online_softmax_stage=OnlineSoftmaxStage(num_heads=4, eps=1e-6),
    )

    # 1. Real hardware-in-the-loop autotuning with -Xptxas=-v audit
    at_res = autotune_csr_tile_schedule(
        spec,
        target,
        cache_dir=tmp_path / "at_cache",
        n_nodes=4096,
        avg_degree=64,
        max_candidates=4,
        warmup=2,
        repeats=5,
    )
    assert not at_res.fallback_to_cost_model
    assert at_res.best_time_ms is not None and at_res.best_time_ms > 0.0
    assert at_res.best_ptxas_regs is not None and at_res.best_ptxas_regs <= 64
    assert at_res.best_ptxas_stack_bytes == 0

    at_res_cached = autotune_csr_tile_schedule(
        spec,
        target,
        cache_dir=tmp_path / "at_cache",
        n_nodes=4096,
        avg_degree=64,
        max_candidates=4,
    )
    assert at_res_cached.cache_hit
    assert at_res_cached.best_schedule == at_res.best_schedule

    # 2. Benchmark fused CsrTileLoop vs unfused HBM-materializing baselines (N=4096, E=262144):
    #    (a) CSR message passing + activation + 4-head online softmax (memory-bound)
    #    (b) CSR fused SwiGLU (64->128->64) + 4-head online softmax (compute+memory fused)
    n_nodes = 4096
    avg_deg = 64
    n_edges = n_nodes * avg_deg  # 262,144 edges
    best_kern = build_csr_tile_kernel(spec, at_res.best_schedule, target=target)

    mp_spec = CsrTileLoopSpec(
        name="bench_csr_tile_mp_sm",
        dtype="f32",
        in_dim=64,
        out_dim=64,
        activation="silu",
        online_softmax_stage=OnlineSoftmaxStage(num_heads=4, eps=1e-6),
    )
    mp_sched = enumerate_csr_tile_schedules(mp_spec, target)[0][0]
    mp_kern = build_csr_tile_kernel(mp_spec, mp_sched, target=target)

    fused_cu = emit_cuda_module(
        LowIrModule(kernels=(best_kern, mp_kern)),
        standalone=True,
        emit_launch_wrappers=False,
    )

    bench_cu = (
        fused_cu
        + f"""
__global__ void unfused_gather(const float* __restrict__ x, const int64_t* __restrict__ src_idx, float* __restrict__ g, int64_t E) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < E * 64LL) {{
    const int64_t e = idx / 64LL;
    const int64_t k = idx % 64LL;
    g[idx] = x[src_idx[e] * 64LL + k];
  }}
}}

__global__ void unfused_edge_silu(const float* __restrict__ g, float* __restrict__ msg, int64_t E) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < E * 64LL) {{
    const float v = g[idx];
    msg[idx] = v / (1.0f + expf(-v));
  }}
}}

__global__ void unfused_edge_swiglu(
    const float* __restrict__ g, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ msg, int64_t E) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < E * 64LL) {{
    const int64_t e = idx / 64LL;
    const int64_t c = idx % 64LL;
    float u = b[c];
    float v = b[64 + c];
    for (int k = 0; k < 64; ++k) {{
      const float xk = g[e * 64LL + k];
      u += xk * w[k * 128 + c];
      v += xk * w[k * 128 + 64 + c];
    }}
    const float su = u / (1.0f + expf(-u));
    msg[idx] = su * v;
  }}
}}

__global__ void unfused_seg_softmax_atomic_scatter(
    const float* __restrict__ msg, const float* __restrict__ logits,
    const int64_t* __restrict__ row_ptr, const int64_t* __restrict__ dst_idx,
    float* __restrict__ m_buf, float* __restrict__ l_buf,
    float* __restrict__ out, int64_t N, int64_t E) {{
  // Pass 1: per-dst max (stored in m_buf[N, 4])
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < N * 4LL) {{
    const int64_t dst = idx / 4LL;
    const int64_t h = idx % 4LL;
    const int64_t es = row_ptr[dst];
    const int64_t ee = row_ptr[dst + 1];
    float m = -1e30f;
    for (int64_t e = es; e < ee; ++e) m = fmaxf(m, logits[e * 4LL + h]);
    m_buf[idx] = m;
    l_buf[idx] = 0.0f;
  }}
}}

__global__ void unfused_exp_atomic_accum(
    const float* __restrict__ msg, const float* __restrict__ logits,
    const int64_t* __restrict__ dst_idx, const float* __restrict__ m_buf,
    float* __restrict__ l_buf, float* __restrict__ out, int64_t E) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < E * 64LL) {{
    const int64_t e = idx / 64LL;
    const int64_t c = idx % 64LL;
    const int64_t h = c / 16LL;
    const int64_t dst = dst_idx[e];
    const float w = expf(logits[e * 4LL + h] - m_buf[dst * 4LL + h]);
    if ((c & 15LL) == 0LL) atomicAdd(&l_buf[dst * 4LL + h], w);
    atomicAdd(&out[dst * 64LL + c], w * msg[idx]);
  }}
}}

__global__ void unfused_norm_div(
    const float* __restrict__ l_buf, float* __restrict__ out, int64_t N) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < N * 64LL) {{
    const int64_t dst = idx / 64LL;
    const int64_t h = (idx % 64LL) / 16LL;
    const float l = l_buf[dst * 4LL + h];
    out[idx] = (l > 0.0f) ? (out[idx] / (l + 1e-6f)) : 0.0f;
  }}
}}

extern "C" int run_bench_n4096_e256k(
    const float* h_x, const int64_t* h_rp, const int64_t* h_si,
    const int64_t* h_di,
    const float* h_w, const float* h_b, const float* h_logits,
    float* h_out_fused, float* h_out_unfused,
    float* h_mp_fused, float* h_mp_unfused,
    float* out_fused_ms, float* out_unfused_ms,
    float* out_mp_fused_ms, float* out_mp_unfused_ms) {{
  const int64_t N = {n_nodes}LL;
  const int64_t E = {n_edges}LL;
  float *dx, *dw, *db, *dl, *dout_f, *dout_u, *dg, *dmsg, *dmb, *dlb;
  int64_t *drp, *dsi, *ddi;
  cudaMalloc(&dx, N * 64 * sizeof(float));
  cudaMalloc(&dw, 64 * 128 * sizeof(float));
  cudaMalloc(&db, 128 * sizeof(float));
  cudaMalloc(&dl, E * 4 * sizeof(float));
  cudaMalloc(&drp, (N + 1) * sizeof(int64_t));
  cudaMalloc(&dsi, E * sizeof(int64_t));
  cudaMalloc(&ddi, E * sizeof(int64_t));
  cudaMalloc(&dout_f, N * 64 * sizeof(float));
  cudaMalloc(&dout_u, N * 64 * sizeof(float));
  cudaMalloc(&dg, E * 64 * sizeof(float));
  cudaMalloc(&dmsg, E * 64 * sizeof(float));
  cudaMalloc(&dmb, N * 4 * sizeof(float));
  cudaMalloc(&dlb, N * 4 * sizeof(float));
  cudaMemcpy(dx, h_x, N * 64 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dw, h_w, 64 * 128 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(db, h_b, 128 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(dl, h_logits, E * 4 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(drp, h_rp, (N + 1) * sizeof(int64_t), cudaMemcpyHostToDevice);
  cudaMemcpy(dsi, h_si, E * sizeof(int64_t), cudaMemcpyHostToDevice);
  cudaMemcpy(ddi, h_di, E * sizeof(int64_t), cudaMemcpyHostToDevice);

  const dim3 f_grid(static_cast<unsigned int>((N + {at_res.best_schedule.warps - 1}LL) / {at_res.best_schedule.warps}LL), {at_res.best_schedule.split_out_blocks}u, 1u);
  const dim3 f_blk({at_res.best_schedule.threads_per_block}u, 1u, 1u);
  const dim3 mp_grid(static_cast<unsigned int>((N + {mp_sched.warps - 1}LL) / {mp_sched.warps}LL), {mp_sched.split_out_blocks}u, 1u);
  const dim3 mp_blk({mp_sched.threads_per_block}u, 1u, 1u);
  const unsigned int e_grid = static_cast<unsigned int>((E * 64LL + 255LL) / 256LL);
  const unsigned int n_grid = static_cast<unsigned int>((N * 64LL + 255LL) / 256LL);
  const unsigned int nh_grid = static_cast<unsigned int>((N * 4LL + 255LL) / 256LL);

  for (int w = 0; w < 5; ++w) {{
    bench_csr_tile_mp_sm<<<mp_grid, mp_blk>>>(dout_f, dx, drp, dsi, dl, N, E);
    cudaMemsetAsync(dout_u, 0, N * 64 * sizeof(float));
    unfused_gather<<<e_grid, 256u>>>(dx, dsi, dg, E);
    unfused_edge_silu<<<e_grid, 256u>>>(dg, dmsg, E);
    unfused_seg_softmax_atomic_scatter<<<nh_grid, 256u>>>(dmsg, dl, drp, ddi, dmb, dlb, dout_u, N, E);
    unfused_exp_atomic_accum<<<e_grid, 256u>>>(dmsg, dl, ddi, dmb, dlb, dout_u, E);
    unfused_norm_div<<<n_grid, 256u>>>(dlb, dout_u, N);
  }}
  cudaDeviceSynchronize();

  cudaEvent_t s, e;
  cudaEventCreate(&s);
  cudaEventCreate(&e);

  // Workload 1: CSR gather + silu + 4-head online softmax
  cudaEventRecord(s);
  for (int r = 0; r < 20; ++r) {{
    bench_csr_tile_mp_sm<<<mp_grid, mp_blk>>>(dout_f, dx, drp, dsi, dl, N, E);
  }}
  cudaEventRecord(e);
  cudaEventSynchronize(e);
  float mp_f_tot = 0.0f;
  cudaEventElapsedTime(&mp_f_tot, s, e);
  *out_mp_fused_ms = mp_f_tot / 20.0f;

  cudaEventRecord(s);
  for (int r = 0; r < 20; ++r) {{
    cudaMemsetAsync(dout_u, 0, N * 64 * sizeof(float));
    unfused_gather<<<e_grid, 256u>>>(dx, dsi, dg, E);
    unfused_edge_silu<<<e_grid, 256u>>>(dg, dmsg, E);
    unfused_seg_softmax_atomic_scatter<<<nh_grid, 256u>>>(dmsg, dl, drp, ddi, dmb, dlb, dout_u, N, E);
    unfused_exp_atomic_accum<<<e_grid, 256u>>>(dmsg, dl, ddi, dmb, dlb, dout_u, E);
    unfused_norm_div<<<n_grid, 256u>>>(dlb, dout_u, N);
  }}
  cudaEventRecord(e);
  cudaEventSynchronize(e);
  float mp_u_tot = 0.0f;
  cudaEventElapsedTime(&mp_u_tot, s, e);
  *out_mp_unfused_ms = mp_u_tot / 20.0f;
  cudaMemcpy(h_mp_fused, dout_f, N * 64 * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_mp_unfused, dout_u, N * 64 * sizeof(float), cudaMemcpyDeviceToHost);

  // Workload 2: CSR gather + SwiGLU (64->128->64) + 4-head online softmax
  for (int w = 0; w < 5; ++w) {{
    bench_csr_tile_gated_sm<<<f_grid, f_blk>>>(dout_f, dx, drp, dsi, dw, db, dl, N, E);
    cudaMemsetAsync(dout_u, 0, N * 64 * sizeof(float));
    unfused_gather<<<e_grid, 256u>>>(dx, dsi, dg, E);
    unfused_edge_swiglu<<<e_grid, 256u>>>(dg, dw, db, dmsg, E);
    unfused_seg_softmax_atomic_scatter<<<nh_grid, 256u>>>(dmsg, dl, drp, ddi, dmb, dlb, dout_u, N, E);
    unfused_exp_atomic_accum<<<e_grid, 256u>>>(dmsg, dl, ddi, dmb, dlb, dout_u, E);
    unfused_norm_div<<<n_grid, 256u>>>(dlb, dout_u, N);
  }}
  cudaDeviceSynchronize();

  cudaEventRecord(s);
  for (int r = 0; r < 20; ++r) {{
    bench_csr_tile_gated_sm<<<f_grid, f_blk>>>(dout_f, dx, drp, dsi, dw, db, dl, N, E);
  }}
  cudaEventRecord(e);
  cudaEventSynchronize(e);
  float f_tot = 0.0f;
  cudaEventElapsedTime(&f_tot, s, e);
  *out_fused_ms = f_tot / 20.0f;

  cudaEventRecord(s);
  for (int r = 0; r < 20; ++r) {{
    cudaMemsetAsync(dout_u, 0, N * 64 * sizeof(float));
    unfused_gather<<<e_grid, 256u>>>(dx, dsi, dg, E);
    unfused_edge_swiglu<<<e_grid, 256u>>>(dg, dw, db, dmsg, E);
    unfused_seg_softmax_atomic_scatter<<<nh_grid, 256u>>>(dmsg, dl, drp, ddi, dmb, dlb, dout_u, N, E);
    unfused_exp_atomic_accum<<<e_grid, 256u>>>(dmsg, dl, ddi, dmb, dlb, dout_u, E);
    unfused_norm_div<<<n_grid, 256u>>>(dlb, dout_u, N);
  }}
  cudaEventRecord(e);
  cudaEventSynchronize(e);
  float u_tot = 0.0f;
  cudaEventElapsedTime(&u_tot, s, e);
  *out_unfused_ms = u_tot / 20.0f;

  cudaEventDestroy(s);
  cudaEventDestroy(e);
  cudaMemcpy(h_out_fused, dout_f, N * 64 * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_out_unfused, dout_u, N * 64 * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(dx); cudaFree(dw); cudaFree(db); cudaFree(dl);
  cudaFree(drp); cudaFree(dsi); cudaFree(ddi); cudaFree(dout_f); cudaFree(dout_u);
  cudaFree(dg); cudaFree(dmsg); cudaFree(dmb); cudaFree(dlb);
  return 0;
}}
"""
    )
    lib, ptxas = _compile_sm120_with_ptxas(
        bench_cu, tmp_path / "bench_e2e.cu", tmp_path / "libbench_e2e.so"
    )
    for kn in ("bench_csr_tile_gated_sm", "bench_csr_tile_mp_sm"):
        assert ptxas[kn]["regs"] <= 64
        assert ptxas[kn]["stack_bytes"] == 0

    rng = np.random.default_rng(303)
    h_x = (rng.standard_normal((n_nodes, 64)) * 0.25).astype(np.float32)
    h_rp = np.arange(0, (n_nodes + 1) * avg_deg, avg_deg, dtype=np.int64)
    h_si = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
    h_di = np.repeat(np.arange(n_nodes, dtype=np.int64), avg_deg)
    h_w = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    h_b = (rng.standard_normal((128,)) * 0.1).astype(np.float32)
    h_logits = (rng.standard_normal((n_edges, 4)) * 1.2).astype(np.float32)
    h_out_f = np.empty((n_nodes, 64), dtype=np.float32)
    h_out_u = np.empty((n_nodes, 64), dtype=np.float32)
    h_mp_f = np.empty((n_nodes, 64), dtype=np.float32)
    h_mp_u = np.empty((n_nodes, 64), dtype=np.float32)
    f_ms = ctypes.c_float(0.0)
    u_ms = ctypes.c_float(0.0)
    mp_f_ms = ctypes.c_float(0.0)
    mp_u_ms = ctypes.c_float(0.0)

    lib.run_bench_n4096_e256k.argtypes = [ctypes.c_void_p] * 11 + [
        ctypes.POINTER(ctypes.c_float),
    ] * 4
    lib.run_bench_n4096_e256k.restype = ctypes.c_int
    rc = lib.run_bench_n4096_e256k(
        h_x.ctypes.data,
        h_rp.ctypes.data,
        h_si.ctypes.data,
        h_di.ctypes.data,
        h_w.ctypes.data,
        h_b.ctypes.data,
        h_logits.ctypes.data,
        h_out_f.ctypes.data,
        h_out_u.ctypes.data,
        h_mp_f.ctypes.data,
        h_mp_u.ctypes.data,
        ctypes.byref(f_ms),
        ctypes.byref(u_ms),
        ctypes.byref(mp_f_ms),
        ctypes.byref(mp_u_ms),
    )
    assert rc == 0
    max_err_mp = float(np.max(np.abs(h_mp_f - h_mp_u)))
    speedup_mp = float(mp_u_ms.value / mp_f_ms.value)
    max_err = float(np.max(np.abs(h_out_f - h_out_u)))
    speedup = float(u_ms.value / f_ms.value)
    print(
        f"\n[RTX 5090 Benchmark N={n_nodes}, E={n_edges}]\n"
        f"  MP+SiLU+Softmax(4H): fused={mp_f_ms.value:.3f} ms, unfused={mp_u_ms.value:.3f} ms, "
        f"speedup={speedup_mp:.2f}x, max_abs_err={max_err_mp:.2e}, "
        f"regs={ptxas['bench_csr_tile_mp_sm']['regs']}, stack={ptxas['bench_csr_tile_mp_sm']['stack_bytes']}B\n"
        f"  SwiGLU(64->64)+Softmax(4H): fused={f_ms.value:.3f} ms, unfused={u_ms.value:.3f} ms, "
        f"speedup={speedup:.2f}x, max_abs_err={max_err:.2e}, "
        f"regs={ptxas['bench_csr_tile_gated_sm']['regs']}, stack={ptxas['bench_csr_tile_gated_sm']['stack_bytes']}B, "
        f"sched={at_res.best_schedule}"
    )
    assert max_err_mp <= 1e-5, f"MP+softmax parity mismatch: {max_err_mp}"
    assert max_err <= 1e-5, f"SwiGLU+softmax parity mismatch: {max_err}"
    assert speedup_mp > 2.0, (
        f"expected >2.0x speedup on MP+softmax, got {speedup_mp:.2f}x"
    )
    assert speedup > 1.1, (
        f"expected >1.1x speedup on SwiGLU+softmax, got {speedup:.2f}x"
    )
