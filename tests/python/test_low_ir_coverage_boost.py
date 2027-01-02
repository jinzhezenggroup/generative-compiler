"""Comprehensive branch-coverage tests for ``low_ir`` and ``_runtime_aot_lowir``."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import TYPE_CHECKING

import pytest
from generative_compiler.low_ir import (
    APPLE_M3_CAPABILITIES,
    APPLE_M3_DF64_CAPABILITIES,
    WEBGPU_DF64_CAPABILITIES,
    Assign,
    AsyncCopy,
    AtomicAdd,
    AtomicOp,
    AutotuneCache,
    AutotuneCandidateResult,
    AutotuneResult,
    Barrier,
    BinaryOp,
    BitCastOp,
    BreakStmt,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    FmaOp,
    ForLoop,
    GemmSchedule,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    LowIrVerificationError,
    MathCall,
    RawStmt,
    ReturnStmt,
    ScalarParam,
    SelectOp,
    SharedBuffer,
    Store,
    TargetCapabilities,
    UnaryOp,
    Var,
    VectorLoad,
    WarpBallot,
    WarpReduce,
    WarpScan,
    WarpShuffle,
    WarpVote,
    WhileLoop,
    compile_low_ir_for_target,
    emit_cpp_kernel,
    emit_cuda_kernel,
    emit_hip_kernel,
    emit_low_ir_dual_header,
    emit_metal_module,
    emit_wgsl_module,
    get_target_backend,
    legalize_kernel_for_capabilities,
    legalize_module_for_capabilities,
    lower_async_copy_to_sync,
    lower_fp64_to_dekker_df64,
    lower_fp64_to_fp32,
    lower_warp_reduce_to_shared,
    make_autotune_key,
    optimize_kernel,
    prefers_destination_centric_csr,
    register_target_backend,
    scalarize_vector_loads,
    split_f64_to_df64_pair,
    unregister_target_backend,
    verify_kernel,
)
from generative_compiler.tensor._runtime_aot_lowir import (
    _parse_u64_dim_expr,
    _scalar_dtype,
    emit_elementwise_add_cuda_kernel,
    emit_elementwise_binary_cuda_kernel,
    emit_elementwise_unary_math_cuda_kernel,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_dekker_df64_comprehensive_lowering_and_diagnostics() -> None:
    """Exercise every f64 and non-f64 lowering path in lower_fp64_to_dekker_df64."""
    # split_f64_to_df64_pair edge cases
    assert split_f64_to_df64_pair(0.0) == (0.0, 0.0)
    hi_nan, lo_nan = split_f64_to_df64_pair(float("nan"))
    assert math.isnan(hi_nan) and lo_nan == 0.0
    hi_inf, lo_inf = split_f64_to_df64_pair(float("inf"))
    assert hi_inf == float("inf") and lo_inf == 0.0
    hi_pi, lo_pi = split_f64_to_df64_pair(3.141592653589793)
    assert abs((hi_pi + lo_pi) - 3.141592653589793) < 1e-13

    k = KernelFunc(
        name="dekker_full",
        params=(
            ScalarParam("n", "i32"),
            ScalarParam("alpha", "f64"),
            BufferParam("a", "f64", readonly=True),
            BufferParam("b", "f64", readonly=True),
            BufferParam("out", "f64"),
            BufferParam("out_f32", "f32"),
            BufferParam("out_i32", "i32"),
            BufferParam("flags", "i32"),
            BufferParam("f32_buf", "f32"),
        ),
        shared_buffers=(
            SharedBuffer("smem_d", "f64", 16),
            SharedBuffer("smem_f", "f32", 8),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            IfStmt(
                BinaryOp(">=", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (ReturnStmt(),),
            ),
            AsyncCopy("smem_d", Const(0, "i32"), "a", Var("tid", "i32"), 8),
            AsyncCopy("smem_f", Const(0, "i32"), "f32_buf", Var("tid", "i32"), 4),
            Let("va", "f64", Load("a", Var("tid", "i32"), "f64")),
            Let("vb", "f64", Load("b", Var("tid", "i32"), "f64")),
            Let("c_f64", "f64", CastOp(Var("tid", "i32"), "f64")),
            Let("c_id", "f64", CastOp(Var("va", "f64"), "f64")),
            Let("u_neg", "f64", UnaryOp("neg", Var("va", "f64"), "f64")),
            Let("u_abs", "f64", UnaryOp("abs", Var("u_neg", "f64"), "f64")),
            Let(
                "d_sub",
                "f64",
                BinaryOp("-", Var("u_abs", "f64"), Var("vb", "f64"), "f64"),
            ),
            Let(
                "d_mul",
                "f64",
                BinaryOp("*", Var("d_sub", "f64"), Var("alpha", "f64"), "f64"),
            ),
            Let(
                "d_div",
                "f64",
                BinaryOp("/", Var("d_mul", "f64"), Const(2.5, "f64"), "f64"),
            ),
            Let(
                "d_fma",
                "f64",
                FmaOp(Var("va", "f64"), Var("vb", "f64"), Var("d_div", "f64"), "f64"),
            ),
            Let("d_sq", "f64", MathCall("sqrt", (Var("u_abs", "f64"),), "f64")),
            Let("d_rsq", "f64", MathCall("rsqrt", (Var("u_abs", "f64"),), "f64")),
            Let(
                "d_mn",
                "f64",
                MathCall("min", (Var("d_sq", "f64"), Var("d_rsq", "f64")), "f64"),
            ),
            Let(
                "d_mx",
                "f64",
                MathCall("max", (Var("d_mn", "f64"), Var("d_fma", "f64")), "f64"),
            ),
            Let(
                "d_cs",
                "f64",
                MathCall("copysign", (Var("d_mx", "f64"), Var("vb", "f64")), "f64"),
            ),
            Let("d_exp", "f64", MathCall("exp", (Var("d_cs", "f64"),), "f64")),
            Let("fin", "bool", MathCall("isfinite", (Var("d_exp", "f64"),), "bool")),
            Let(
                "cmp_lt",
                "bool",
                BinaryOp("<", Var("va", "f64"), Var("vb", "f64"), "bool"),
            ),
            Let(
                "cmp_le",
                "bool",
                BinaryOp("<=", Var("va", "f64"), Var("vb", "f64"), "bool"),
            ),
            Let(
                "cmp_gt",
                "bool",
                BinaryOp(">", Var("va", "f64"), Var("vb", "f64"), "bool"),
            ),
            Let(
                "cmp_ge",
                "bool",
                BinaryOp(">=", Var("va", "f64"), Var("vb", "f64"), "bool"),
            ),
            Let(
                "cmp_eq",
                "bool",
                BinaryOp("==", Var("va", "f64"), Var("vb", "f64"), "bool"),
            ),
            Let(
                "cmp_ne",
                "bool",
                BinaryOp("!=", Var("va", "f64"), Var("vb", "f64"), "bool"),
            ),
            Let(
                "sel_d",
                "f64",
                SelectOp(
                    Var("fin", "bool"), Var("d_exp", "f64"), Var("c_f64", "f64"), "f64"
                ),
            ),
            DeclVar("acc", "f64", Const(0.0, "f64")),
            DeclVar("uninit_d", "f64", None),
            Assign("uninit_d", Var("c_id", "f64")),
            Assign("acc", Var("sel_d", "f64"), "+="),
            ForLoop(
                "i",
                Const(0, "i32"),
                Const(2, "i32"),
                (
                    Assign(
                        "acc",
                        BinaryOp("+", Var("acc", "f64"), Const(0.25, "f64"), "f64"),
                    ),
                    IfStmt(
                        BinaryOp("==", Var("i", "i32"), Const(1, "i32"), "bool"),
                        (BreakStmt(),),
                    ),
                ),
                step=Const(1, "i32"),
                var_dtype="i32",
            ),
            # WhileLoop with f64 condition (forces cond_prelude re-evaluation)
            DeclVar("wval", "f64", Const(1.0, "f64")),
            WhileLoop(
                BinaryOp(">", Var("wval", "f64"), Const(0.5, "f64"), "bool"),
                (Assign("wval", Const(0.0, "f64")),),
            ),
            # Non-f64 atomics and warp ops inside df64 kernel
            AtomicAdd("f32_buf", Const(0, "i32"), Const(1.0, "f32")),
            AtomicOp(
                "cas",
                "flags",
                Const(0, "i32"),
                Const(1, "i32"),
                dtype="i32",
                compare=Const(0, "i32"),
            ),
            DeclVar("bm", "u32", Const(0, "u32")),
            WarpBallot("bm", Var("cmp_lt", "bool"), width=32),
            DeclVar("wv", "bool", Const(False, "bool")),
            WarpVote("any", "wv", Var("cmp_le", "bool"), width=32),
            DeclVar("ws_in", "i32", Const(1, "i32")),
            DeclVar("ws_out", "i32", Const(0, "i32")),
            WarpScan("inclusive_sum", "ws_in", "ws_out", width=32, dtype="i32"),
            DeclVar("shfl_d", "f64", Const(0.0, "f64")),
            WarpShuffle(
                "xor",
                "shfl_d",
                Var("acc", "f64"),
                Const(1, "i32"),
                width=8,
                dtype="f64",
            ),
            DeclVar("shfl_i", "i32", Const(0, "i32")),
            WarpShuffle(
                "down",
                "shfl_i",
                Var("ws_out", "i32"),
                Const(1, "i32"),
                width=8,
                dtype="i32",
            ),
            Store("out", Var("tid", "i32"), Var("shfl_d", "f64")),
            Store("out_f32", Var("tid", "i32"), CastOp(Var("acc", "f64"), "f32")),
            Store(
                "out_i32",
                Var("tid", "i32"),
                BinaryOp(
                    "+",
                    CastOp(Var("acc", "f64"), "i32"),
                    SelectOp(
                        BinaryOp(
                            "&&",
                            Var("cmp_gt", "bool"),
                            BinaryOp(
                                "||",
                                Var("cmp_ge", "bool"),
                                BinaryOp(
                                    "&&",
                                    Var("cmp_eq", "bool"),
                                    Var("cmp_ne", "bool"),
                                    "bool",
                                ),
                                "bool",
                            ),
                            "bool",
                        ),
                        Var("shfl_i", "i32"),
                        Const(0, "i32"),
                        "i32",
                    ),
                    "i32",
                ),
            ),
            Comment("df64 complete"),
        ),
        workgroup_size=(32, 1, 1),
    )
    df_k, cnt = lower_fp64_to_dekker_df64(k)
    assert cnt > 0
    verify_kernel(df_k)

    # Full module legalization under Metal DF64 and WebGPU DF64
    mod_df, reports = legalize_module_for_capabilities(
        LowIrModule(kernels=(k,)), APPLE_M3_DF64_CAPABILITIES
    )
    assert len(mod_df.kernels) == 1 and reports[0].fp64_dekker_lowered > 0
    msl = emit_metal_module(mod_df)
    assert "kernel void dekker_full" in msl

    wgsl_art = compile_low_ir_for_target(
        LowIrModule(kernels=(k,)), "wgsl", capabilities=WEBGPU_DF64_CAPABILITIES
    )
    assert "fn dekker_full" in wgsl_art.source

    # Diagnostic rejections under dekker_df64
    with pytest.raises(LowIrVerificationError, match="AtomicAdd on f64"):
        lower_fp64_to_dekker_df64(
            KernelFunc(
                "bad_add",
                (BufferParam("b", "f64"),),
                (AtomicAdd("b", Const(0, "i32"), Const(1.0, "f64")),),
            )
        )
    with pytest.raises(LowIrVerificationError, match="AtomicOp on f64"):
        lower_fp64_to_dekker_df64(
            KernelFunc(
                "bad_op",
                (BufferParam("b", "f64"),),
                (
                    AtomicOp(
                        "exch", "b", Const(0, "i32"), Const(1.0, "f64"), dtype="f64"
                    ),
                ),
            )
        )
    with pytest.raises(LowIrVerificationError, match="f64 WarpScan"):
        lower_fp64_to_dekker_df64(
            KernelFunc(
                "bad_scan",
                (),
                (
                    DeclVar("s", "f64", Const(1.0, "f64")),
                    DeclVar("d", "f64", Const(0.0, "f64")),
                    WarpScan("inclusive_sum", "s", "d", width=32, dtype="f64"),
                ),
            )
        )


def test_legalize_capabilities_warp_reduce_vector_and_async_copy() -> None:
    """Exercise TargetCapabilities validation, prefers_destination_centric_csr, and lowering helpers."""
    with pytest.raises(ValueError, match="max_shared_bytes"):
        TargetCapabilities(max_shared_bytes=-1)
    with pytest.raises(ValueError, match="subgroup_size"):
        TargetCapabilities(subgroup_size=0)
    with pytest.raises(ValueError, match="max_workgroup_size"):
        TargetCapabilities(max_workgroup_size=0)
    with pytest.raises(ValueError, match="max_vec_width"):
        TargetCapabilities(max_vec_width=0)
    with pytest.raises(ValueError, match="fp64_policy"):
        TargetCapabilities(fp64_policy="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="supports_fp64=True"):
        TargetCapabilities(supports_fp64=False, fp64_policy="native")

    assert prefers_destination_centric_csr(APPLE_M3_DF64_CAPABILITIES, "f64") is True
    assert prefers_destination_centric_csr(APPLE_M3_CAPABILITIES, "f32") is False
    assert prefers_destination_centric_csr(WEBGPU_DF64_CAPABILITIES, "f32") is True
    assert prefers_destination_centric_csr(APPLE_M3_CAPABILITIES, "i32") is False

    # WarpReduce max/min/sum lowering to shared memory + VectorLoad scalarization + AsyncCopy sync
    k = KernelFunc(
        name="reduce_vec_async",
        params=(BufferParam("src", "f32", readonly=True), BufferParam("dst", "f32")),
        shared_buffers=(SharedBuffer("sm", "f32", 32),),
        body=(
            AsyncCopy(
                "sm",
                IntrinsicIdx("thread_id", 0, "i32"),
                "src",
                IntrinsicIdx("thread_id", 0, "i32"),
                4,
            ),
            Barrier("cp_async_commit"),
            Barrier("cp_async_wait", wait_groups=0),
            Let(
                "v",
                "f32",
                VectorLoad("src", IntrinsicIdx("thread_id", 0, "i32"), "f32", lanes=4),
            ),
            DeclVar("r_sum", "f32", Const(0.0, "f32")),
            DeclVar("r_max", "f32", Const(0.0, "f32")),
            DeclVar("r_min", "f32", Const(0.0, "f32")),
            WarpReduce("sum", "v", "r_sum", width=8, dtype="f32"),
            WarpReduce("max", "v", "r_max", width=8, dtype="f32"),
            WarpReduce("min", "v", "r_min", width=8, dtype="f32"),
            Store(
                "dst",
                Const(0, "i32"),
                BinaryOp(
                    "+",
                    Var("r_sum", "f32"),
                    BinaryOp("+", Var("r_max", "f32"), Var("r_min", "f32"), "f32"),
                    "f32",
                ),
            ),
        ),
        workgroup_size=(32, 1, 1),
    )
    k1, n_ac = lower_async_copy_to_sync(k)
    assert n_ac >= 1
    k2, n_wr = lower_warp_reduce_to_shared(k1, subgroup_size=32)
    assert n_wr == 3
    k3, n_vl = scalarize_vector_loads(k2, max_vec_width=1)
    assert n_vl == 1
    verify_kernel(k3)

    # Capabilities without shared memory reject shared buffers
    no_smem = TargetCapabilities(
        supports_shared_memory=False, supports_async_copy=False
    )
    with pytest.raises(LowIrVerificationError, match="does not support shared memory"):
        legalize_kernel_for_capabilities(k, no_smem)


def test_verify_kernel_all_error_diagnostics() -> None:
    """Trigger every structural error branch in low_ir.verify."""
    cases: list[tuple[KernelFunc, str]] = [
        (KernelFunc("", (), ()), "non-empty"),
        (
            KernelFunc("dup_p", (ScalarParam("x", "i32"), ScalarParam("x", "i32")), ()),
            "duplicate parameter",
        ),
        (
            KernelFunc(
                "dup_s",
                (ScalarParam("s", "i32"),),
                (),
                shared_buffers=(SharedBuffer("s", "f32", 4),),
            ),
            "duplicate shared buffer",
        ),
        (
            KernelFunc("neg_s", (), (), shared_buffers=(SharedBuffer("s", "f32", 0),)),
            "non-positive size",
        ),
        (
            KernelFunc("unk_b", (), (Store("nope", Const(0, "i32"), Const(1, "i32")),)),
            "unknown buffer",
        ),
        (
            KernelFunc(
                "unk_sb",
                (),
                (Store("nope", Const(0, "i32"), Const(1, "i32"), memspace="shared"),),
            ),
            "unknown shared buffer",
        ),
        (
            KernelFunc(
                "ro_b",
                (BufferParam("r", "f32", readonly=True),),
                (Store("r", Const(0, "i32"), Const(1.0, "f32")),),
            ),
            "readonly buffer",
        ),
        (
            KernelFunc("undec_v", (), (Let("a", "i32", Var("missing", "i32")),)),
            "undeclared variable",
        ),
        (
            KernelFunc(
                "bad_ax", (), (Let("a", "i32", IntrinsicIdx("thread_id", 3, "i32")),)
            ),
            "invalid intrinsic axis",
        ),  # type: ignore[arg-type]
        (
            KernelFunc("bad_null", (), (Let("a", "bool", IsNull("missing")),)),
            "IsNull references unknown",
        ),
        (
            KernelFunc(
                "bad_vl",
                (BufferParam("b", "f32"),),
                (Let("a", "f32", VectorLoad("b", Const(0, "i32"), "f32", lanes=8)),),
            ),
            "VectorLoad lanes",
        ),  # type: ignore[arg-type]
        (
            KernelFunc(
                "dup_let",
                (),
                (Let("a", "i32", Const(1, "i32")), Let("a", "i32", Const(2, "i32"))),
            ),
            "duplicate Let",
        ),
        (
            KernelFunc("dup_decl", (), (DeclVar("a", "i32"), DeclVar("a", "i32"))),
            "duplicate DeclVar",
        ),
        (
            KernelFunc("undec_as", (), (Assign("a", Const(1, "i32")),)),
            "undeclared variable",
        ),
        (
            KernelFunc(
                "imm_as",
                (),
                (Let("a", "i32", Const(1, "i32")), Assign("a", Const(2, "i32"))),
            ),
            "immutable variable",
        ),
        (
            KernelFunc(
                "bad_adst",
                (BufferParam("b", "i32"),),
                (
                    Let("d", "i32", Const(0, "i32")),
                    AtomicOp(
                        "add",
                        "b",
                        Const(0, "i32"),
                        Const(1, "i32"),
                        dst="d",
                        dtype="i32",
                    ),
                ),
            ),
            "AtomicOp dst",
        ),
        (
            KernelFunc(
                "bad_bal_w",
                (),
                (DeclVar("d", "u32"), WarpBallot("d", Const(True, "bool"), width=4)),
            ),
            "invalid WarpBallot width",
        ),
        (
            KernelFunc(
                "bad_bal_d",
                (),
                (
                    Let("d", "u32", Const(0, "u32")),
                    WarpBallot("d", Const(True, "bool"), width=32),
                ),
            ),
            "WarpBallot dst",
        ),
        (
            KernelFunc(
                "bad_sh_w",
                (),
                (
                    DeclVar("d", "i32"),
                    WarpShuffle(
                        "idx",
                        "d",
                        Const(1, "i32"),
                        Const(0, "i32"),
                        width=3,
                        dtype="i32",
                    ),
                ),
            ),
            "invalid WarpShuffle width",
        ),
        (
            KernelFunc(
                "bad_sh_d",
                (),
                (
                    Let("d", "i32", Const(0, "i32")),
                    WarpShuffle(
                        "idx",
                        "d",
                        Const(1, "i32"),
                        Const(0, "i32"),
                        width=8,
                        dtype="i32",
                    ),
                ),
            ),
            "WarpShuffle dst",
        ),
        (
            KernelFunc(
                "bad_vt_d",
                (),
                (
                    Let("d", "bool", Const(False, "bool")),
                    WarpVote("any", "d", Const(True, "bool"), width=32),
                ),
            ),
            "WarpVote dst",
        ),
        (
            KernelFunc(
                "bad_sc_w",
                (),
                (
                    DeclVar("s", "i32", Const(1, "i32")),
                    DeclVar("d", "i32"),
                    WarpScan("inclusive_sum", "s", "d", width=3, dtype="i32"),
                ),
            ),
            "invalid WarpScan width",
        ),
        (
            KernelFunc(
                "bad_sc_d",
                (),
                (
                    DeclVar("s", "i32", Const(1, "i32")),
                    Let("d", "i32", Const(0, "i32")),
                    WarpScan("inclusive_sum", "s", "d", width=32, dtype="i32"),
                ),
            ),
            "WarpScan dst",
        ),
        (KernelFunc("bad_brk", (), (BreakStmt(),)), "BreakStmt outside"),
        (
            KernelFunc(
                "bad_bar",
                (ScalarParam("c", "bool"),),
                (IfStmt(Var("c", "bool"), (Barrier("block_sync"),)),),
            ),
            "non-uniform branch",
        ),
        (
            KernelFunc(
                "bad_wr_w",
                (),
                (
                    DeclVar("s", "f32", Const(1.0, "f32")),
                    DeclVar("d", "f32"),
                    WarpReduce("sum", "s", "d", width=3, dtype="f32"),
                ),
            ),
            "invalid WarpReduce width",
        ),
        (
            KernelFunc(
                "bad_wr_s",
                (),
                (
                    DeclVar("d", "f32"),
                    WarpReduce("sum", "missing", "d", width=32, dtype="f32"),
                ),
            ),
            "WarpReduce source",
        ),
        (
            KernelFunc(
                "bad_wr_d",
                (),
                (
                    DeclVar("s", "f32", Const(1.0, "f32")),
                    Let("d", "f32", Const(0.0, "f32")),
                    WarpReduce("sum", "s", "d", width=32, dtype="f32"),
                ),
            ),
            "WarpReduce dst",
        ),
        (
            KernelFunc(
                "bad_ac",
                (BufferParam("g", "f32", readonly=True),),
                (AsyncCopy("s", Const(0, "i32"), "g", Const(0, "i32"), 12),),
                shared_buffers=(SharedBuffer("s", "f32", 4),),
            ),
            "AsyncCopy num_bytes",
        ),
    ]
    for k, msg in cases:
        with pytest.raises(LowIrVerificationError, match=msg):
            verify_kernel(k)

    # Exceeding max_shared_bytes
    k_big_smem = KernelFunc(
        "big_s", (), (), shared_buffers=(SharedBuffer("s", "f64", 100),)
    )
    with pytest.raises(LowIrVerificationError, match="exceeds budget"):
        verify_kernel(k_big_smem, max_shared_bytes=64)


def test_all_emitters_edge_cases_and_scalar_cpu_paths() -> None:
    """Exercise remaining emitter branches across CUDA, HIP, Metal, WGSL, and scalar/SPMD CPU."""
    # 1. Non-SPMD scalar CPU kernel (no IntrinsicIdx) covering scalar AtomicOp/Warp/BitCast/Const/Math
    k_scalar = KernelFunc(
        name="scalar_cpu_edge",
        params=(
            BufferParam("ibuf", "i32"),
            BufferParam("ubuf", "u32"),
            BufferParam("fbuf", "f64"),
            BufferParam("u8buf", "u8", readonly=True),
            ScalarParam("n", "i64"),
        ),
        body=(
            Let("z_null", "bool", IsNull("u8buf")),
            Let("c_nan", "f64", Const(float("nan"), "f64")),
            Let("c_inf", "f64", Const(float("inf"), "f64")),
            Let("c_ninf", "f64", Const(float("-inf"), "f64")),
            Let("c_u8", "u8", Const(7, "u8")),
            Let("c_u64", "u64", Const(9, "u64")),
            Let("b64", "u64", BitCastOp(Var("c_inf", "f64"), "u64")),
            Let("rs", "f64", MathCall("rsqrt", (Const(4.0, "f64"),), "f64")),
            Let(
                "mn_i",
                "i32",
                MathCall("min", (Const(3, "i32"), Const(5, "i32")), "i32"),
            ),
            Let(
                "mx_i",
                "i32",
                MathCall("max", (Const(3, "i32"), Const(5, "i32")), "i32"),
            ),
            Let("e_val", "f64", MathCall("erf", (Var("rs", "f64"),), "f64")),
            DeclVar("a_old", "i32", Const(0, "i32")),
            AtomicOp(
                "add",
                "ibuf",
                Const(0, "i32"),
                Var("mn_i", "i32"),
                dst="a_old",
                dtype="i32",
            ),
            AtomicOp("or", "ibuf", Const(0, "i32"), Var("mx_i", "i32"), dtype="i32"),
            AtomicOp("and", "ubuf", Const(0, "i32"), Const(0xFF, "u32"), dtype="u32"),
            AtomicOp("max", "ibuf", Const(0, "i32"), Const(4, "i32"), dtype="i32"),
            AtomicOp("min", "ibuf", Const(0, "i32"), Const(2, "i32"), dtype="i32"),
            AtomicOp("exch", "ibuf", Const(0, "i32"), Const(9, "i32"), dtype="i32"),
            AtomicOp(
                "cas",
                "ibuf",
                Const(0, "i32"),
                Const(10, "i32"),
                dst="a_old",
                dtype="i32",
                compare=Const(9, "i32"),
            ),
            AtomicOp("exch", "fbuf", Const(0, "i32"), Var("e_val", "f64"), dtype="f64"),
            AtomicOp(
                "cas",
                "fbuf",
                Const(0, "i32"),
                Var("c_ninf", "f64"),
                dtype="f64",
                compare=Var("c_nan", "f64"),
            ),
            DeclVar("bm", "u32", Const(0, "u32")),
            WarpBallot("bm", Var("z_null", "bool"), width=32),
            DeclVar("wv", "bool", Const(False, "bool")),
            WarpVote("any", "wv", Var("z_null", "bool"), width=32),
            DeclVar("sh", "i32", Const(0, "i32")),
            WarpShuffle(
                "idx", "sh", Var("a_old", "i32"), Const(0, "i32"), width=8, dtype="i32"
            ),
            DeclVar("si", "i32", Const(0, "i32")),
            DeclVar("se", "i32", Const(0, "i32")),
            WarpScan("inclusive_sum", "sh", "si", width=32, dtype="i32"),
            WarpScan("exclusive_sum", "sh", "se", width=32, dtype="i32"),
            Store(
                "fbuf",
                Const(0, "i32"),
                BinaryOp(
                    "+",
                    BitCastOp(Var("b64", "u64"), "f64"),
                    CastOp(Var("c_u8", "u8"), "f64"),
                    "f64",
                ),
            ),
            Store(
                "ibuf",
                Const(1, "i32"),
                CastOp(
                    BinaryOp(
                        "+", Var("c_u64", "u64"), CastOp(Var("n", "i64"), "u64"), "u64"
                    ),
                    "i32",
                ),
            ),
            RawStmt("/* noop */", targets=("cpp", "cuda", "hip", "metal")),
        ),
        workgroup_size=(1, 1, 1),
    )
    verify_kernel(k_scalar)
    cpp_src = emit_cpp_kernel(k_scalar)
    assert "if (ibuf[0] == (9)) ibuf[0] = (10);" in cpp_src
    assert "std::erf(" in cpp_src
    assert "static_cast<uint8_t>(7u)" in cpp_src

    # Also test a truly non-SPMD scalar kernel (no warp/sync intrinsics) with AtomicOp + BitCastOp
    k_pure_scalar = KernelFunc(
        name="pure_scalar_cpu",
        params=(BufferParam("ibuf", "i32"), BufferParam("fbuf", "f64")),
        body=(
            DeclVar("old", "i32", Const(0, "i32")),
            AtomicOp(
                "add", "ibuf", Const(0, "i32"), Const(1, "i32"), dst="old", dtype="i32"
            ),
            AtomicOp(
                "cas",
                "ibuf",
                Const(0, "i32"),
                Const(2, "i32"),
                dtype="i32",
                compare=Const(1, "i32"),
            ),
            Store(
                "fbuf",
                Const(0, "i32"),
                BitCastOp(BitCastOp(Const(1.5, "f64"), "u64"), "f64"),
            ),
        ),
        workgroup_size=(1, 1, 1),
    )
    verify_kernel(k_pure_scalar)
    cpp_pure = emit_cpp_kernel(k_pure_scalar)
    assert "_gc_spmd_tid" not in cpp_pure
    assert "if (ibuf[0] == (1)) ibuf[0] = (2);" in cpp_pure

    # 2. CUDA & HIP rn rounding on all 4 ops (-, /, *, +), f32 & f64, casts, launch wrappers, static_linkage
    k_rn = KernelFunc(
        name="rn_all_ops",
        params=(
            BufferParam("a", "f64", readonly=True),
            BufferParam("b", "f64", readonly=True),
            BufferParam("fa", "f32", readonly=True),
            BufferParam("fb", "f32", readonly=True),
            BufferParam("out_d", "f64"),
            BufferParam("out_f", "f32"),
            BufferParam("out_h", "f16"),
            BufferParam("f_at", "f32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            Let("da", "f64", Load("a", Var("tid", "i32"), "f64")),
            Let("db", "f64", Load("b", Var("tid", "i32"), "f64")),
            Let(
                "dsub",
                "f64",
                BinaryOp("-", Var("da", "f64"), Var("db", "f64"), "f64", rounding="rn"),
            ),
            Let(
                "ddiv",
                "f64",
                BinaryOp(
                    "/", Var("dsub", "f64"), Var("db", "f64"), "f64", rounding="rn"
                ),
            ),
            Store("out_d", Var("tid", "i32"), Var("ddiv", "f64")),
            Let("s1", "f32", Load("fa", Var("tid", "i32"), "f32")),
            Let("s2", "f32", Load("fb", Var("tid", "i32"), "f32")),
            Let(
                "fsub",
                "f32",
                BinaryOp("-", Var("s1", "f32"), Var("s2", "f32"), "f32", rounding="rn"),
            ),
            Let(
                "fdiv",
                "f32",
                BinaryOp(
                    "/", Var("fsub", "f32"), Var("s2", "f32"), "f32", rounding="rn"
                ),
            ),
            Let(
                "ffma",
                "f32",
                FmaOp(
                    Var("s1", "f32"),
                    Var("s2", "f32"),
                    Var("fdiv", "f32"),
                    "f32",
                    rounding="rn",
                ),
            ),
            Let("h1", "f16", CastOp(Var("ffma", "f32"), "f16", rounding="rn")),
            Let("f_back", "f32", CastOp(Var("h1", "f16"), "f32", rounding="rn")),
            Store("out_h", Var("tid", "i32"), Var("h1", "f16")),
            Store("out_f", Var("tid", "i32"), Var("f_back", "f32")),
            # Exercise Metal f32 atomic fallback + erf in AtomicOp/WhileLoop
            AtomicOp(
                "exch",
                "f_at",
                Const(0, "i32"),
                MathCall("erf", (Var("s1", "f32"),), "f32"),
                dtype="f32",
            ),
            AtomicOp(
                "cas",
                "f_at",
                Const(0, "i32"),
                Var("s2", "f32"),
                dtype="f32",
                compare=Var("s1", "f32"),
            ),
            AtomicOp("add", "f_at", Const(0, "i32"), Var("s2", "f32"), dtype="f32"),
            DeclVar("s_idx", "f32", Const(0.0, "f32")),
            DeclVar("s_dn", "f32", Const(0.0, "f32")),
            DeclVar("s_xr", "f32", Const(0.0, "f32")),
            WarpShuffle(
                "idx", "s_idx", Var("s1", "f32"), Const(0, "i32"), width=8, dtype="f32"
            ),
            WarpShuffle(
                "down", "s_dn", Var("s1", "f32"), Const(1, "i32"), width=8, dtype="f32"
            ),
            WarpShuffle(
                "xor", "s_xr", Var("s1", "f32"), Const(1, "i32"), width=8, dtype="f32"
            ),
            DeclVar("w_max", "f32", Const(0.0, "f32")),
            DeclVar("w_min", "f32", Const(0.0, "f32")),
            WarpReduce("max", "s_idx", "w_max", width=8, dtype="f32"),
            WarpReduce("min", "s_dn", "w_min", width=8, dtype="f32"),
            WhileLoop(
                Const(False, "bool"),
                (
                    Store(
                        "out_f",
                        Const(0, "i32"),
                        MathCall("erfc", (Var("w_max", "f32"),), "f32"),
                    ),
                ),
            ),
        ),
        launch_bounds=(128, 2),
        workgroup_size=(128, 1, 1),
    )
    verify_kernel(k_rn)
    cu = emit_cuda_kernel(k_rn, emit_launch_wrapper=True, static_linkage=True)
    assert "static __global__" in cu and "__dsub_rn(" in cu and "__ddiv_rn(" in cu
    assert "__fsub_rn(" in cu and "__fdiv_rn(" in cu and "__fmaf_rn(" in cu
    assert "__float2half_rn(" in cu and "__half2float(" in cu

    hip = emit_hip_kernel(
        k_rn, wavefront_size=64, emit_launch_wrapper=True, static_linkage=True
    )
    assert "static __global__" in hip and "__dsub_rn(" in hip and "__fdiv_rn(" in hip
    with pytest.raises(ValueError, match="wavefront_size"):
        emit_hip_kernel(k_rn, wavefront_size=16)

    # SPMD CPU covers WarpShuffle idx/down/xor and WarpReduce max/min
    cpp_spmd = emit_cpp_kernel(k_rn)
    assert (
        "_gc_sbuf" in cpp_spmd and "std::fmax" in cpp_spmd and "std::fmin" in cpp_spmd
    )

    # Metal & WGSL modules cover erf/erfc helper detection + f32 atomic fallback
    k_rn_f32, _ = lower_fp64_to_fp32(k_rn)
    msl = emit_metal_module(LowIrModule(kernels=(k_rn_f32,)))
    assert "_gc_erf(" in msl and "_gc_erfc(" in msl
    wgsl = emit_wgsl_module(LowIrModule(kernels=(k_rn_f32,)))
    assert "_gc_erfc(" in wgsl["rn_all_ops"]


def test_passes_target_backend_autotune_and_runtime_aot_lowir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover algebraic folding, target registry, dual header errors, autotune cache, and _runtime_aot_lowir."""
    # Passes: algebraic identities + DCE/CSE
    k_alg = KernelFunc(
        name="alg_fold",
        params=(BufferParam("a", "f64", readonly=True), BufferParam("out", "f64")),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            Let("x", "f64", Load("a", Var("tid", "i32"), "f64")),
            Let("p0", "f64", BinaryOp("+", Var("x", "f64"), Const(0.0, "f64"), "f64")),
            Let("p1", "f64", BinaryOp("+", Const(0.0, "f64"), Var("p0", "f64"), "f64")),
            Let("m1", "f64", BinaryOp("*", Var("p1", "f64"), Const(1.0, "f64"), "f64")),
            Let("m2", "f64", BinaryOp("*", Const(1.0, "f64"), Var("m1", "f64"), "f64")),
            Let("s0", "f64", BinaryOp("-", Var("m2", "f64"), Const(0.0, "f64"), "f64")),
            Let("d1", "f64", BinaryOp("/", Var("s0", "f64"), Const(1.0, "f64"), "f64")),
            Let(
                "dead", "f64", BinaryOp("*", Var("x", "f64"), Const(0.0, "f64"), "f64")
            ),
            Store("out", Var("tid", "i32"), Var("d1", "f64")),
        ),
        workgroup_size=(64, 1, 1),
    )
    opt_k, rep = optimize_kernel(k_alg)
    assert rep.simplified_exprs >= 5
    verify_kernel(opt_k)

    # TargetBackend dual header & registry error paths
    mod = LowIrModule(kernels=(opt_k,))
    cu_only = emit_low_ir_dual_header(mod, namespace="ns_cu", device_target="cuda")
    assert (
        "#include <cuda_runtime.h>" in cu_only
        and "#include <hip/hip_runtime.h>" not in cu_only
    )
    with pytest.raises(ValueError, match="Unsupported device_target"):
        emit_low_ir_dual_header(mod, device_target="metal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid C\\+\\+ namespace"):
        emit_low_ir_dual_header(mod, namespace="::")
    with pytest.raises(KeyError):
        get_target_backend("nonexistent_hw_xyz")
    with pytest.raises(KeyError):
        unregister_target_backend("nonexistent_hw_xyz")
    # Re-registering existing backend requires overwrite=True; invalid type raises TypeError
    cuda_be = get_target_backend("cuda")
    with pytest.raises(ValueError, match="already registered"):
        register_target_backend(cuda_be)
    register_target_backend(cuda_be, overwrite=True)
    with pytest.raises(TypeError, match="TargetBackend protocol"):
        register_target_backend("not_a_backend")  # type: ignore[arg-type]

    # AutotuneCache + key + result serialization
    k_str = make_autotune_key("cpu", "gemm", "64x64x64", "f32")
    k_seq = make_autotune_key("cpu", "gemm", (64, 64, 64), "f32")
    assert k_str == k_seq

    monkeypatch.setenv(
        "GENERATIVE_COMPILER_AUTOTUNE_CACHE", str(tmp_path / "env_cache")
    )
    env_cache = AutotuneCache()
    assert env_cache.cache_dir == tmp_path / "env_cache"
    assert env_cache.clear() == 0

    cache = AutotuneCache(tmp_path / "at_cache")
    assert cache.get(k_str) is None
    p = cache.put(k_str, {"best": 1})
    assert cache.get(k_str) == {"best": 1}
    # Key mismatch & corrupt JSON & non-dict JSON
    p.write_text('{"key_json": "wrong", "payload": {"a": 1}}', encoding="utf-8")
    assert cache.get(k_str) is None
    p.write_text("[]", encoding="utf-8")
    assert cache.get(k_str) is None
    p.write_text("{bad-json", encoding="utf-8")
    assert cache.get(k_str) is None
    assert cache.clear() == 1

    sched = GemmSchedule()
    cand = AutotuneCandidateResult(schedule=sched, time_ms=1.25, valid=True)
    assert AutotuneCandidateResult.from_dict(cand.to_dict()) == cand
    res = AutotuneResult(
        best_schedule=sched,
        best_time_ms=1.25,
        candidates=(cand,),
        cache_hit=False,
        target_name="cpu",
        fallback_to_cost_model=False,
    )
    assert res.to_dict()["best_time_ms"] == 1.25

    # _runtime_aot_lowir edge cases
    e = _parse_u64_dim_expr("((a + b) - (c * 2)) / 3 % 4", frozenset({"a", "b", "c"}))
    assert isinstance(e, BinaryOp) and e.op == "%"
    with pytest.raises(ValueError, match="unknown symbolic dimension"):
        _parse_u64_dim_expr("z + 1", frozenset({"a"}))
    with pytest.raises(ValueError, match="unsupported operator"):
        _parse_u64_dim_expr("a ** 2", frozenset({"a"}))
    with pytest.raises(ValueError, match="unsupported dimension expression"):
        _parse_u64_dim_expr("f(a)", frozenset({"a"}))
    with pytest.raises(ValueError, match="unsupported CUDA AOT scalar_type"):
        _scalar_dtype("half")

    # int64 input in elementwise add + unsupported op errors
    src_i64 = emit_elementwise_add_cuda_kernel(
        "k_add_i64", [Fraction(1, 2)], [True], "double"
    )
    assert "const int64_t* a0" in src_i64 and "static_cast<double>(" in src_i64
    with pytest.raises(ValueError, match="unsupported binary AOT op"):
        emit_elementwise_binary_cuda_kernel("k_bad", "pow", "double")
    with pytest.raises(ValueError, match="unsupported unary AOT math op"):
        emit_elementwise_unary_math_cuda_kernel("k_bad", "sin", "double")
