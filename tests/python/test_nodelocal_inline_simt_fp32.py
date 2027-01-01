"""Unit and real-GPU parity tests for NodeLocal inline strict IEEE FP32 SIMT GEMM
and custom 16B-aligned strict IEEE FP32 SIMT SGEMM routing.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program, einsum
from generative_compiler.tensor._cuda_dynamic.nodelocal_inline_simt import (
    InlineSimtBudget,
)
from generative_compiler.tensor._cuda_dynamic.run_grouped_mma import (
    RunGroupedSimtFp32Budget,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.ir import add, multiply, reshape, tanh
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load
from generative_compiler.tensor.types import Index, IndexSpace

if TYPE_CHECKING:
    from pathlib import Path

TARGET_SM120 = cuda_target_info("sm_120")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _detect_gpu_target() -> str | None:
    """Return active Slurm/CUDA target architecture or ``None`` when no GPU is allocated."""
    if not any(
        os.environ.get(v)
        for v in (
            "SLURM_JOB_GPUS",
            "SLURM_STEP_GPUS",
            "GPU_DEVICE_ORDINAL",
            "GENERATIVEQC_TENSOR_CUDA_TEST",
        )
    ):
        return None
    if _find_nvcc() is None:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        cc = out.splitlines()[0].strip().replace(".", "")
        return f"sm_{cc}"
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None


def test_inline_simt_and_grouped_simt_budgets_from_target() -> None:
    """Verify InlineSimtBudget and RunGroupedSimtFp32Budget derive limits from CudaTargetInfo."""
    for arch in ("sm_120", "sm_90", "sm_80", "sm_75"):
        t = cuda_target_info(arch)
        b = InlineSimtBudget.from_target(t)
        assert b.supported
        assert b.bm == 16
        assert b.threads == 256
        assert b.bk == 16
        assert b.max_rkn == 2048
        assert b.target_ctas >= 2
        assert b.cta_smem_bytes == min(
            t.shared_memory_per_block, t.shared_memory_per_sm // b.target_ctas
        )
        assert b.single_gemm_cta_smem_bytes <= b.cta_smem_bytes
        assert b.max_smem_floats_for(1, 64, needs_a_smem=False) <= 384
        assert b.max_smem_floats_for(
            1, 64, needs_a_smem=False
        ) >= b.max_smem_floats_for(1, 64, needs_a_smem=True)
        assert b.max_smem_floats_for(1, 64, single_gemm=True) <= b.max_smem_floats_for(
            1, 64, single_gemm=False
        )

        rb = RunGroupedSimtFp32Budget.from_target(t)
        assert rb.supported
        cfg_big = rb.select_config(
            k_dim=128,
            n_dim=256,
            n_runs=1,
            lda_row=128,
            ldc_row=256,
            prefer_bm128=True,
        )
        if cfg_big is not None:
            # Zero-spill cap: never select 128x128 tile.
            assert cfg_big[3] <= 64

    b120 = InlineSimtBudget.from_target(TARGET_SM120)
    assert b120.max_smem_floats_for(
        1, 64, needs_a_smem=False
    ) > b120.max_smem_floats_for(1, 64, needs_a_smem=True)

    # Alignment and anti-bank-conflict stride invariants.
    for n in (4, 8, 13, 16, 25, 32, 64):
        ws = InlineSimtBudget.w_stride_for(n)
        assert ws >= n
        assert (ws % 4) == 0
        assert (ws % 8) != 0
    for sf in (4, 32, 64, 96, 128, 256):
        sp = InlineSimtBudget.sm_all_stride_for(sf)
        assert sp >= sf
        assert (sp % 4) == 0
        assert (sp % 32) != 0

    # Synthetic tiny-SMEM target cleanly disables inline SIMT and grouped SIMT.
    tiny_target = dataclasses.replace(
        TARGET_SM120,
        shared_memory_per_block=8192,
        shared_memory_per_sm=16384,
    )
    assert not InlineSimtBudget.from_target(tiny_target).supported
    assert not RunGroupedSimtFp32Budget.from_target(tiny_target).supported


def test_inline_simt_codegen_fusion_and_high_intensity_simt_sgemm_routing() -> None:
    """Verify tiny FP32 GEMMs (r*K*N <= 2048) fuse into NodeLocal inline SIMT,
    while high-intensity 16B-aligned GEMMs (e.g. 64x64, 96x96) route to the
    zero-spill cp.async + float4 LDS.128 run_grouped_simt_fp32 kernel (no cuBLAS).
    """
    rng = np.random.default_rng(23)
    tr = ArrayApiTracer()
    x_r2 = tr.register_input("x_r2", (16, 2, 32), dtype="float32")
    x64 = tr.register_input("x64", (16, 64), dtype="float32")
    x_sl = tr.register_input("x_sl", (16, 2, 64), dtype="float32")
    x_odd = tr.register_input("x_odd", (16, 13), dtype="float32")
    x_96 = tr.register_input("x_96", (16, 96), dtype="float32")
    x_unaligned = tr.register_input("x_unaligned", (16, 25), dtype="float32")
    w1 = tr.register_input("w1", (32, 32), dtype="float32")
    w2 = tr.register_input("w2", (64, 32), dtype="float32")
    w3_t = tr.register_input("w3_t", (32, 64), dtype="float32")
    w_sl_t = tr.register_input("w_sl_t", (32, 32), dtype="float32")
    w_odd = tr.register_input("w_odd", (25, 13), dtype="float32")
    w_96 = tr.register_input("w_96", (96, 96), dtype="float32")
    w_unaligned = tr.register_input("w_unaligned", (25, 25), dtype="float32")

    # Chain 1: r=2 (32->32, rKN=2048, transB=0) -> reshape(64) -> tanh -> r=1 (64->32, rKN=2048)
    x_act = tanh(add(x_r2.node, x_r2.node))
    g1 = einsum("erk,kn->ern", x_act, w1.node)
    g1_flat = reshape(
        g1,
        (
            x_r2.node.spec.indices[0],
            Index("w64_is", IndexSpace("_array_extent_64", "matrix", 64)),
        ),
    )
    h1 = tanh(g1_flat)
    g2 = einsum("ek,kn->en", h1, w2.node)
    y_chain = tanh(g2)

    # Chain 1b: transB=1 (64->32, rKN=2048) fused with elementwise ops.
    h64 = tanh(add(x64.node, x64.node))
    g3 = einsum("ek,nk->en", h64, w3_t.node)
    y_transb = tanh(g3)

    # Chain 2: strided inner slice r=2 (E, 2, 64)[:, :, 32:64] @ W(32, 32)^T -> tanh
    x_sl_hi = tr.tanh(x_sl)[:, :, 32:64].node
    g_sl = einsum("erk,nk->ern", x_sl_hi, w_sl_t.node)
    y_sl = tanh(g_sl)

    # Chain 3: non-multiple-of-16 K=13, N=25 with transB=1 and external A
    g_odd = einsum("ek,nk->en", x_odd.node, w_odd.node)
    y_odd = multiply(tanh(g_odd), g_odd)

    # High-intensity 16B-aligned GEMM (96x96, rKN=9216 > 2048): must NOT fuse
    # into BM=16 NodeLocal; routes to zero-spill run_grouped_simt_fp32 instead!
    y_96 = tanh(einsum("ek,kn->en", tanh(x_96.node), w_96.node))

    # Standalone unaligned GEMM (25x25) stays on cuBLAS.
    y_unaligned = einsum("ek,kn->en", x_unaligned.node, w_unaligned.node)

    prog = Program(
        {
            "y_chain": y_chain,
            "y_transb": y_transb,
            "y_sl": y_sl,
            "y_odd": y_odd,
            "y_96": y_96,
            "y_unaligned": y_unaligned,
        }
    )
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={
            "x_r2": {0: "E"},
            "x64": {0: "E"},
            "x_sl": {0: "E"},
            "x_odd": {0: "E"},
            "x_96": {0: "E"},
            "x_unaligned": {0: "E"},
        },
        symbol_order=("E",),
        weight_feeds={
            "w1": rng.standard_normal((32, 32)).astype(np.float32),
            "w2": rng.standard_normal((64, 32)).astype(np.float32),
            "w3_t": rng.standard_normal((32, 64)).astype(np.float32),
            "w_sl_t": rng.standard_normal((32, 32)).astype(np.float32),
            "w_odd": rng.standard_normal((25, 13)).astype(np.float32),
            "w_96": rng.standard_normal((96, 96)).astype(np.float32),
            "w_unaligned": rng.standard_normal((25, 25)).astype(np.float32),
        },
        gemm_precision="fp32",
        prefix="tis_",
    )
    # Separate compact program for non-16 external-A (K=13, N=25, transB=1)
    tr_odd = ArrayApiTracer()
    x_odd_s = tr_odd.register_input("x_odd", (16, 13), dtype="float32")
    w_odd_s = tr_odd.register_input("w_odd", (25, 13), dtype="float32")
    g_odd_s = einsum("ek,nk->en", x_odd_s.node, w_odd_s.node)
    y_odd_s = multiply(tanh(g_odd_s), g_odd_s)
    plan_odd = plan_cuda(Program({"y_odd": y_odd_s}), TARGET_SM120, schedule=SCHED)
    bundle_odd = pack_cuda_resident_dynamic_bundle(
        plan_odd,
        dynamic_axes={"x_odd": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={"w_odd": rng.standard_normal((25, 13)).astype(np.float32)},
        gemm_precision="fp32",
        prefix="tiso_",
    )
    assert "r=1, K=13, N=25, transB=1" in bundle_odd.cuda_source
    assert "sm_simt_a[" in bundle_odd.cuda_source
    assert "cublasGemmEx(" not in bundle_odd.cuda_source

    src = bundle.cuda_source
    assert "// inline SIMT FP32 step" in src
    assert "r=2, K=32, N=32, transB=0" in src
    assert "r=1, K=64, N=32, transB=0" in src
    assert "r=1, K=64, N=32, transB=1" in src
    assert "r=2, K=32, N=32, transB=1" in src
    assert "r=1, K=96, N=96" not in src
    assert "tis_static_simt_fp32<128, 64," in src
    assert "tis_rgg_simt_cp_async_16(" in src
    assert "sm_simt_w[" in src
    assert "fmaf(" in src
    assert "mma.sync" not in src
    assert "sm_mma_a[" not in src
    # Standalone unaligned 25x25 stays on cuBLAS.
    assert "cublasGemmEx(" in src


def test_inline_simt_guarded_from_wide_sibling_merge_smem_overflow() -> None:
    """Verify sibling/stranded NodeLocal merges never fold wide regions into an
    inline-SIMT (BM=16) region and overflow ``shared_memory_per_block``.
    """
    import re

    rng = np.random.default_rng(77)
    tr = ArrayApiTracer()
    x_shared = tr.register_input("x_shared", (16, 32), dtype="float32")
    x_wide = tr.register_input("x_wide", (16, 512), dtype="float32")
    w_small = tr.register_input("w_small", (32, 32), dtype="float32")

    # Region A: small FP32 GEMM (32x32, rKN=1024) fused into BM=16 inline SIMT.
    h_shared = tanh(add(x_shared.node, x_shared.node))
    y_simt = tanh(einsum("ek,kn->en", h_shared, w_small.node))

    # Region B: sibling wide NodeLocal region sharing x_shared + a 512-wide
    # tensor so sibling merge would attempt to merge A and B if unguarded.
    x_wide_h = tanh(add(x_wide.node, x_wide.node))
    x_wide_r = tr.concat([x_shared] * 16, axis=1)
    y_wide = multiply(x_wide_h, tanh(x_wide_r.node))

    prog = Program({"y_simt": y_simt, "y_wide": y_wide})
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x_shared": {0: "E"}, "x_wide": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={"w_small": rng.standard_normal((32, 32)).astype(np.float32)},
        gemm_precision="fp32",
        prefix="tism_",
    )
    src = bundle.cuda_source
    assert "// inline SIMT FP32 step" in src

    # Inspect every kernel that uses inline SIMT shared memory and verify total
    # static SMEM stays strictly within ``TARGET_SM120.shared_memory_per_block``.
    kernels = src.split("__global__ void ")
    simt_kernels = [k for k in kernels[1:] if "sm_simt_w[" in k]
    assert simt_kernels
    for k_src in simt_kernels:
        sm_bytes = 0
        for m in re.finditer(r"__shared__\s+float\s+sm_all\[(\d+)\]\[(\d+)\]", k_src):
            sm_bytes += int(m.group(1)) * int(m.group(2)) * 4
        for m in re.finditer(r"__shared__\s+float\s+sm_simt_[wa]\[(\d+)\]", k_src):
            sm_bytes += int(m.group(1)) * 4
        assert sm_bytes <= TARGET_SM120.shared_memory_per_block, (
            f"inline SIMT kernel exceeded static SMEM limit: {sm_bytes} > "
            f"{TARGET_SM120.shared_memory_per_block}"
        )


@pytest.mark.gpu
def test_inline_simt_and_grouped_simt_gpu_strict_fp32_parity(tmp_path: Path) -> None:
    """Compile and execute strict IEEE FP32 inline SIMT + cp.async SIMT SGEMM on real GPU."""
    target = _detect_gpu_target()
    if target is None:
        pytest.skip("No Slurm/CUDA GPU allocation or nvcc available")

    rng = np.random.default_rng(101)
    tr = ArrayApiTracer()
    x_r2 = tr.register_input("x_r2", (16, 2, 32), dtype="float32")
    x64 = tr.register_input("x64", (16, 64), dtype="float32")
    x_sl = tr.register_input("x_sl", (16, 2, 64), dtype="float32")
    x_odd = tr.register_input("x_odd", (16, 13), dtype="float32")
    x_96 = tr.register_input("x_96", (16, 96), dtype="float32")
    res_96 = tr.register_input("res_96", (16, 96), dtype="float32")
    w1 = tr.register_input("w1", (32, 32), dtype="float32")
    w2 = tr.register_input("w2", (64, 32), dtype="float32")
    w3_t = tr.register_input("w3_t", (32, 64), dtype="float32")
    w_sl_t = tr.register_input("w_sl_t", (32, 32), dtype="float32")
    w_odd = tr.register_input("w_odd", (25, 13), dtype="float32")
    w_96 = tr.register_input("w_96", (96, 96), dtype="float32")
    w_96_t = tr.register_input("w_96_t", (96, 96), dtype="float32")

    # 1) Inline SIMT multi-GEMM chain: r=2 (32->32) -> r=1 (64->32), SMEM A
    x_act = tanh(add(x_r2.node, x_r2.node))
    g1 = einsum("erk,kn->ern", x_act, w1.node)
    g1_flat = reshape(
        g1,
        (
            x_r2.node.spec.indices[0],
            Index("w64_gpu", IndexSpace("_array_extent_64", "matrix", 64)),
        ),
    )
    h1 = tanh(g1_flat)
    g2 = einsum("ek,kn->en", h1, w2.node)
    y_chain = tanh(g2)

    # 2) Inline SIMT transB=1 (64->32)
    h64 = tanh(add(x64.node, x64.node))
    g3 = einsum("ek,nk->en", h64, w3_t.node)
    y_transb = tanh(g3)

    # 3) Inline SIMT strided slice r=2 (E, 2, 64)[:, :, 32:64] -> transB=1
    x_sl_hi = tr.tanh(x_sl)[:, :, 32:64].node
    g_sl = einsum("erk,nk->ern", x_sl_hi, w_sl_t.node)
    y_sl = tanh(g_sl)

    # 4) Inline SIMT non-multiple-of-16 K=13, N=25 (external A, transB=1)
    g_odd = einsum("ek,nk->en", x_odd.node, w_odd.node)
    y_odd = multiply(tanh(g_odd), g_odd)

    # 5) High-intensity 16B-aligned SIMT SGEMM (96x96 transB=0 + transB=1 + beta=1 residual)
    h_96 = tanh(x_96.node)
    y_96a = add(einsum("ek,kn->en", h_96, w_96.node), res_96.node)
    y_96b = tanh(einsum("ek,nk->en", h_96, w_96_t.node))

    prog = Program(
        {
            "y_chain": y_chain,
            "y_transb": y_transb,
            "y_sl": y_sl,
            "y_odd": y_odd,
            "y_96a": y_96a,
            "y_96b": y_96b,
        }
    )
    w_feeds = {
        "w1": (rng.standard_normal((32, 32)) * 0.2).astype(np.float32),
        "w2": (rng.standard_normal((64, 32)) * 0.15).astype(np.float32),
        "w3_t": (rng.standard_normal((32, 64)) * 0.15).astype(np.float32),
        "w_sl_t": (rng.standard_normal((32, 32)) * 0.2).astype(np.float32),
        "w_odd": (rng.standard_normal((25, 13)) * 0.25).astype(np.float32),
        "w_96": (rng.standard_normal((96, 96)) * 0.12).astype(np.float32),
        "w_96_t": (rng.standard_normal((96, 96)) * 0.12).astype(np.float32),
    }

    assert target is not None
    runner = compile_and_load(
        prog,
        backend="cuda",
        target=target,
        dynamic_axes={
            "x_r2": {0: "E"},
            "x64": {0: "E"},
            "x_sl": {0: "E"},
            "x_odd": {0: "E"},
            "x_96": {0: "E"},
            "res_96": {0: "E"},
        },
        symbol_order=("E",),
        weight_feeds=w_feeds,
        gemm_precision="fp32",
        cache_dir=str(tmp_path / "inline_simt_gpu"),
    )

    # Test small tails, wave-split boundary, and large M to exercise both 64x64 and 128x64!
    for e_rt in (1, 15, 16, 37, 131, 4096):
        xr2_v = rng.standard_normal((e_rt, 2, 32)).astype(np.float32)
        x64_v = rng.standard_normal((e_rt, 64)).astype(np.float32)
        xsl_v = rng.standard_normal((e_rt, 2, 64)).astype(np.float32)
        xodd_v = rng.standard_normal((e_rt, 13)).astype(np.float32)
        x96_v = rng.standard_normal((e_rt, 96)).astype(np.float32)
        r96_v = rng.standard_normal((e_rt, 96)).astype(np.float32)

        got = runner.run(
            {
                "x_r2": xr2_v,
                "x64": x64_v,
                "x_sl": xsl_v,
                "x_odd": xodd_v,
                "x_96": x96_v,
                "res_96": r96_v,
            }
        )

        xa_r = np.tanh(xr2_v.astype(np.float64) * 2.0)
        g1_r = np.einsum("erk,kn->ern", xa_r, w_feeds["w1"].astype(np.float64))
        h1_r = np.tanh(g1_r.reshape(e_rt, 64))
        y_chain_ref = np.tanh(h1_r @ w_feeds["w2"].astype(np.float64)).astype(
            np.float32
        )
        y_transb_ref = np.tanh(
            np.tanh(x64_v.astype(np.float64) * 2.0)
            @ w_feeds["w3_t"].astype(np.float64).T
        ).astype(np.float32)

        xsl_hi_r = np.tanh(xsl_v.astype(np.float64))[:, :, 32:64]
        y_sl_ref = np.tanh(
            np.einsum("erk,nk->ern", xsl_hi_r, w_feeds["w_sl_t"].astype(np.float64))
        ).astype(np.float32)

        g_odd_r = xodd_v.astype(np.float64) @ w_feeds["w_odd"].astype(np.float64).T
        y_odd_ref = (np.tanh(g_odd_r) * g_odd_r).astype(np.float32)

        h96_r = np.tanh(x96_v.astype(np.float64))
        y_96a_ref = (
            h96_r @ w_feeds["w_96"].astype(np.float64) + r96_v.astype(np.float64)
        ).astype(np.float32)
        y_96b_ref = np.tanh(h96_r @ w_feeds["w_96_t"].astype(np.float64).T).astype(
            np.float32
        )

        np.testing.assert_allclose(got["y_chain"], y_chain_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["y_transb"], y_transb_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["y_sl"], y_sl_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["y_odd"], y_odd_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["y_96a"], y_96a_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["y_96b"], y_96b_ref, rtol=1e-5, atol=1e-5)
