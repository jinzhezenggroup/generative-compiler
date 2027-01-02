"""Schedule space, cost model, AST kernel builders, and dynamic bridge tests for ``low_ir``."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.low_ir import (
    ElementwiseSchedule,
    GemmSchedule,
    LowIrModule,
    LowIrVerificationError,
    ReductionSchedule,
    TargetProfile,
    build_dynk_gemm_kernel,
    build_tiled_gemm_kernel,
    build_warp_reduction_kernel,
    emit_cpp_module,
    emit_cuda_module,
    emit_wgsl_kernel,
    enumerate_gemm_schedules,
    select_best_gemm_schedule,
    verify_kernel,
)
from generative_compiler.tensor.cpu_resident_emit import CpuResidentBundle
from generative_compiler.tensor.cuda_resident_dynamic_plan import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.ir import (
    add,
    broadcast,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
    tanh,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec
from generative_compiler.tensor.webgpu_emit import WebGpuDynamicBundle

if TYPE_CHECKING:
    from generative_compiler.low_ir.ir import ScalarType


_CUDA_RT_HELPERS = """
extern "C" int _gc_sched_device_count() {
  int cnt = 0;
  return (cudaGetDeviceCount(&cnt) == cudaSuccess) ? cnt : 0;
}
extern "C" void* _gc_sched_malloc(int64_t nbytes) {
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, static_cast<size_t>(nbytes > 0 ? nbytes : 1)) != cudaSuccess) {
    return nullptr;
  }
  return ptr;
}
extern "C" void _gc_sched_free(void* ptr) {
  if (ptr) cudaFree(ptr);
}
extern "C" int _gc_sched_h2d(void* dst, const void* src, int64_t nbytes) {
  if (nbytes <= 0) return 0;
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyHostToDevice));
}
extern "C" int _gc_sched_d2h(void* dst, const void* src, int64_t nbytes) {
  if (nbytes <= 0) return 0;
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyDeviceToHost));
}
"""


def _np_activation(x: np.ndarray, activation: str | None) -> np.ndarray:
    if activation is None or activation == "none":
        return x
    if activation == "relu":
        return np.maximum(x, 0.0)
    if activation == "tanh":
        return np.tanh(x)
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if activation == "silu":
        return x / (1.0 + np.exp(-x))
    if activation == "gelu":
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))
    raise ValueError(activation)


def _build_weighted_mlp_program(
    dtype: str = "float32",
) -> tuple[Program, dict[str, dict[int, str]], dict[str, np.ndarray]]:
    """Build a dynamic (N, 12) -> GEMM(12->19) + bias + tanh -> GEMM(19->7) + reduce_sum program."""
    n_sp = IndexSpace("N", "batch", 5)
    d_in = IndexSpace("D_in", "component", 12)
    d_hid = IndexSpace("D_hid", "component", 19)
    d_out = IndexSpace("D_out", "component", 7)
    i = Index("i", n_sp)
    j = Index("j", d_in)
    h_idx = Index("h", d_hid)
    o = Index("o", d_out)

    x = input_tensor("x", TensorSpec((i, j), dtype, role="input"))
    w1 = input_tensor("w1", TensorSpec((j, h_idx), dtype, role="input"))
    b1 = input_tensor("b1", TensorSpec((h_idx,), dtype, role="input"))
    w2 = input_tensor("w2", TensorSpec((h_idx, o), dtype, role="input"))

    h1 = einsum("ij,jh->ih", x, w1)
    h1_b = add(h1, broadcast(b1, (i, h_idx), (1,)))
    h1_act = tanh(h1_b)
    out = einsum("ih,ho->io", h1_act, w2)
    row_sum = reduce_sum(multiply(out, out), (1,))

    prog = Program(outputs={"out": out, "row_sum": row_sum})
    rng = np.random.default_rng(2027)
    np_dt = np.float32 if dtype == "float32" else np.float64
    weights = {
        "w1": np.ascontiguousarray(rng.normal(0.0, 0.25, size=(12, 19)), dtype=np_dt),
        "b1": np.ascontiguousarray(rng.normal(0.0, 0.15, size=(19,)), dtype=np_dt),
        "w2": np.ascontiguousarray(rng.normal(0.0, 0.25, size=(19, 7)), dtype=np_dt),
    }
    return prog, {"x": {0: "N"}}, weights


# ---------------------------------------------------------------------------
# 1. TargetProfile, Cost Model & Schedule Selection Tests
# ---------------------------------------------------------------------------


def test_target_profiles_and_cost_model_enforcement() -> None:
    """TargetProfile presets and analytical GEMM cost model enforce SMEM & thread limits."""
    profiles = [
        TargetProfile.cuda_sm80(),
        TargetProfile.cuda_sm89(),
        TargetProfile.cuda_sm90(),
        TargetProfile.cuda_sm120(),
        TargetProfile.cpu_avx2(),
        TargetProfile.cpu_avx512(),
        TargetProfile.webgpu_default(),
    ]
    for p in profiles:
        assert TargetProfile.from_name(p.name) == p
        sel_f32 = select_best_gemm_schedule(256, 256, 256, "f32", p)
        assert sel_f32.best.feasible
        assert sel_f32.best.shared_bytes <= p.max_shared_bytes
        assert sel_f32.best.num_threads <= p.max_threads_per_block
        assert sel_f32.best.score > 0.0
        assert sel_f32.best.arithmetic_intensity > 0.0
        assert sel_f32.best.estimated_occupancy > 0.0

        # Tight targets (webgpu_default: 16 KiB SMEM & 256 threads; CUDA f64: 48 KiB SMEM)
        # must actively reject over-budget candidates with clear diagnostics.
        sel_f64 = select_best_gemm_schedule(256, 256, 256, "f64", p)
        assert sel_f64.best.shared_bytes <= p.max_shared_bytes
        assert len(sel_f64.rejected) >= 1
        assert all(
            not r.feasible and r.rejection_reason is not None for r in sel_f64.rejected
        )

    # Alias resolution and custom sm_86 support.
    assert TargetProfile.from_name("cuda_sm120") == TargetProfile.cuda_sm120()
    assert TargetProfile.from_name("wgsl") == TargetProfile.webgpu_default()
    assert TargetProfile.from_name("avx512") == TargetProfile.cpu_avx512()
    sm86 = TargetProfile.from_name("sm_86")
    assert (sm86.sm_major, sm86.sm_minor) == (8, 6)
    with pytest.raises(ValueError, match="unknown"):
        TargetProfile.from_name("nonexistent_gpu_xyz")

    # WebGPU strictly rejects >16 KiB and >256-thread schedules.
    wgpu = TargetProfile.webgpu_default()
    cands = enumerate_gemm_schedules(256, 256, 256, "f32", wgpu)
    assert any(
        (not c.feasible) and "shared memory" in (c.rejection_reason or "")
        for c in cands
    )
    assert any(
        (not c.feasible) and "threads per block" in (c.rejection_reason or "")
        for c in cands
    )

    # Schedule diversity across shapes on sm_120: tiny vs large vs tall/wide rectangular.
    sm120 = TargetProfile.cuda_sm120()
    sel_tiny = select_best_gemm_schedule(12, 12, 16, "f32", sm120)
    sel_large = select_best_gemm_schedule(512, 512, 512, "f32", sm120)
    sel_wide = select_best_gemm_schedule(16, 256, 64, "f32", sm120)
    sel_tall = select_best_gemm_schedule(256, 16, 64, "f32", sm120)
    assert (sel_tiny.schedule.bm * sel_tiny.schedule.bn) < (
        sel_large.schedule.bm * sel_large.schedule.bn
    )
    assert sel_wide.schedule.bn > sel_wide.schedule.bm
    assert sel_tall.schedule.bm > sel_tall.schedule.bn

    # ElementwiseSchedule / ReductionSchedule validation.
    assert ElementwiseSchedule(block_size=128, vec_width=4, unroll=2).vec_width == 4
    assert ReductionSchedule(block_size=64, warp_reduce=True, unroll=2).block_size == 64

    # Verifier enforces tight TargetProfile.max_shared_bytes on built kernels.
    tiny_target = TargetProfile(
        name="tiny_smem",
        backend="cuda",
        sm_major=8,
        sm_minor=0,
        max_shared_bytes=256,
        max_threads_per_block=1024,
        warp_size=32,
        simd_width=32,
        l2_bytes=1024,
    )
    with pytest.raises(LowIrVerificationError, match="exceeds budget"):
        build_tiled_gemm_kernel(
            "too_big_smem",
            "f32",
            n_val=32,
            k_val=32,
            schedule=GemmSchedule(bm=32, bn=32, bk=16, tm=4, tn=4),
            target=tiny_target,
        )


# ---------------------------------------------------------------------------
# 2. Compiled C++17 CPU Parity Tests for All AST Schedule Builders
# ---------------------------------------------------------------------------


def test_tiled_gemm_and_dynk_and_warp_reduce_cpu_parity(tmp_path: Path) -> None:
    """Compile and execute low_ir AST schedule kernels on CPU and verify exact NumPy parity."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    sched_small = GemmSchedule(
        bm=16, bn=16, bk=16, tm=2, tn=2, smem_pad=1, double_buffer=False
    )
    sched_med_db = GemmSchedule(
        bm=32, bn=32, bk=16, tm=4, tn=4, smem_pad=1, double_buffer=True
    )

    k_nn_f32 = build_tiled_gemm_kernel(
        "gemm_nn_f32",
        "f32",
        n_val=29,
        k_val=35,
        schedule=sched_small,
        trans_b=False,
        bias=True,
        activation="tanh",
    )
    k_nt_db_f32 = build_tiled_gemm_kernel(
        "gemm_nt_db_f32",
        "f32",
        n_val=29,
        k_val=35,
        schedule=sched_med_db,
        trans_b=True,
        bias=True,
        activation="silu",
    )
    k_nn_f64 = build_tiled_gemm_kernel(
        "gemm_nn_f64",
        "f64",
        n_val=23,
        k_val=37,
        schedule=sched_small,
        trans_b=False,
        bias=True,
        activation="gelu",
    )
    k_dynk_f32 = build_dynk_gemm_kernel(
        "dynk_f32", "f32", m_val=19, n_val=23, k_sym="K", schedule=sched_small
    )
    k_dynk_db_f64 = build_dynk_gemm_kernel(
        "dynk_db_f64", "f64", m_val=19, n_val=23, k_sym="K", schedule=sched_med_db
    )
    k_wred_sum = build_warp_reduction_kernel(
        "wred_sum_f32",
        "f32",
        n_sym="N",
        reduce_dim=137,
        schedule=ReductionSchedule(block_size=128, warp_reduce=True),
        op="sum",
    )
    k_wred_max = build_warp_reduction_kernel(
        "wred_max_f64",
        "f64",
        n_sym="N",
        reduce_dim=137,
        schedule=ReductionSchedule(block_size=64, warp_reduce=True),
        op="max",
    )
    k_wred_min_smem = build_warp_reduction_kernel(
        "wred_min_smem_f32",
        "f32",
        n_sym="N",
        reduce_dim=137,
        schedule=ReductionSchedule(block_size=64, warp_reduce=False),
        op="min",
    )

    all_kernels = (
        k_nn_f32,
        k_nt_db_f32,
        k_nn_f64,
        k_dynk_f32,
        k_dynk_db_f64,
        k_wred_sum,
        k_wred_max,
        k_wred_min_smem,
    )
    for k in all_kernels:
        st = verify_kernel(k)
        assert st.num_raw_stmts == 0
        wgsl = emit_wgsl_kernel(k)
        assert "@compute @workgroup_size(" in wgsl
        assert "workgroupBarrier()" in wgsl

    mod = LowIrModule(kernels=all_kernels)
    cpp_src = emit_cpp_module(mod, standalone=True, extern_c=True, enable_openmp=False)
    assert "std::fma(" in cpp_src
    cpp_file = tmp_path / "sched_cpu.cpp"
    so_file = tmp_path / "libsched_cpu.so"
    cpp_file.write_text(cpp_src, encoding="utf-8")
    subprocess.run(
        [
            gxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(cpp_file),
            "-o",
            str(so_file),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_file))

    f32_p = ctypes.POINTER(ctypes.c_float)
    f64_p = ctypes.POINTER(ctypes.c_double)
    rng = np.random.default_rng(77)

    # Tiled GEMM FP32 (NN + bias + tanh) & (NT + double_buffer + bias + silu).
    lib.gemm_nn_f32.argtypes = [f32_p, f32_p, f32_p, f32_p, ctypes.c_int64]
    lib.gemm_nt_db_f32.argtypes = [f32_p, f32_p, f32_p, f32_p, ctypes.c_int64]
    for m_val in (0, 1, 37):
        a = np.ascontiguousarray(
            rng.normal(0.0, 0.3, size=(m_val, 35)), dtype=np.float32
        )
        b_nn = np.ascontiguousarray(
            rng.normal(0.0, 0.3, size=(35, 29)), dtype=np.float32
        )
        b_nt = np.ascontiguousarray(b_nn.T, dtype=np.float32)
        bias = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(29,)), dtype=np.float32)
        c1 = np.zeros((m_val, 29), dtype=np.float32)
        c2 = np.zeros((m_val, 29), dtype=np.float32)
        lib.gemm_nn_f32(
            c1.ctypes.data_as(f32_p),
            a.ctypes.data_as(f32_p),
            b_nn.ctypes.data_as(f32_p),
            bias.ctypes.data_as(f32_p),
            ctypes.c_int64(m_val),
        )
        lib.gemm_nt_db_f32(
            c2.ctypes.data_as(f32_p),
            a.ctypes.data_as(f32_p),
            b_nt.ctypes.data_as(f32_p),
            bias.ctypes.data_as(f32_p),
            ctypes.c_int64(m_val),
        )
        ref_base = a @ b_nn + bias[None, :]
        np.testing.assert_allclose(
            c1, _np_activation(ref_base, "tanh"), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            c2, _np_activation(ref_base, "silu"), rtol=1e-5, atol=1e-5
        )

    # Tiled GEMM FP64 + bias + gelu.
    lib.gemm_nn_f64.argtypes = [f64_p, f64_p, f64_p, f64_p, ctypes.c_int64]
    a64 = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(37, 37)), dtype=np.float64)
    b64 = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(37, 23)), dtype=np.float64)
    bias64 = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(23,)), dtype=np.float64)
    c64 = np.zeros((37, 23), dtype=np.float64)
    lib.gemm_nn_f64(
        c64.ctypes.data_as(f64_p),
        a64.ctypes.data_as(f64_p),
        b64.ctypes.data_as(f64_p),
        bias64.ctypes.data_as(f64_p),
        ctypes.c_int64(37),
    )
    np.testing.assert_allclose(
        c64, _np_activation(a64 @ b64 + bias64[None, :], "gelu"), rtol=1e-12, atol=1e-12
    )

    # Dynamic-K TN GEMM across K = 0, 17, 131, 513 (FP32 single-buf & FP64 double-buf).
    lib.dynk_f32.argtypes = [f32_p, f32_p, f32_p, ctypes.c_int64]
    lib.dynk_db_f64.argtypes = [f64_p, f64_p, f64_p, ctypes.c_int64]
    for k_val in (0, 17, 131, 513):
        a_k32 = np.ascontiguousarray(
            rng.normal(0.0, 0.2, size=(k_val, 19)), dtype=np.float32
        )
        b_k32 = np.ascontiguousarray(
            rng.normal(0.0, 0.2, size=(k_val, 23)), dtype=np.float32
        )
        c_k32 = np.full((19, 23), -99.0, dtype=np.float32)
        lib.dynk_f32(
            c_k32.ctypes.data_as(f32_p),
            a_k32.ctypes.data_as(f32_p),
            b_k32.ctypes.data_as(f32_p),
            ctypes.c_int64(k_val),
        )
        np.testing.assert_allclose(c_k32, a_k32.T @ b_k32, rtol=1e-4, atol=1e-4)

        a_k64 = np.ascontiguousarray(
            rng.normal(0.0, 0.2, size=(k_val, 19)), dtype=np.float64
        )
        b_k64 = np.ascontiguousarray(
            rng.normal(0.0, 0.2, size=(k_val, 23)), dtype=np.float64
        )
        c_k64 = np.full((19, 23), -99.0, dtype=np.float64)
        lib.dynk_db_f64(
            c_k64.ctypes.data_as(f64_p),
            a_k64.ctypes.data_as(f64_p),
            b_k64.ctypes.data_as(f64_p),
            ctypes.c_int64(k_val),
        )
        np.testing.assert_allclose(c_k64, a_k64.T @ b_k64, rtol=1e-11, atol=1e-11)

    # Warp / shared-memory row reductions.
    lib.wred_sum_f32.argtypes = [f32_p, f32_p, ctypes.c_int64]
    lib.wred_max_f64.argtypes = [f64_p, f64_p, ctypes.c_int64]
    lib.wred_min_smem_f32.argtypes = [f32_p, f32_p, ctypes.c_int64]
    for n_rows in (1, 7, 33):
        x32 = np.ascontiguousarray(
            rng.normal(0.0, 1.0, size=(n_rows, 137)), dtype=np.float32
        )
        out_sum = np.zeros((n_rows,), dtype=np.float32)
        out_min = np.zeros((n_rows,), dtype=np.float32)
        lib.wred_sum_f32(
            out_sum.ctypes.data_as(f32_p),
            x32.ctypes.data_as(f32_p),
            ctypes.c_int64(n_rows),
        )
        lib.wred_min_smem_f32(
            out_min.ctypes.data_as(f32_p),
            x32.ctypes.data_as(f32_p),
            ctypes.c_int64(n_rows),
        )
        np.testing.assert_allclose(out_sum, np.sum(x32, axis=1), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out_min, np.min(x32, axis=1), rtol=1e-6, atol=1e-6)

        x64 = np.ascontiguousarray(
            rng.normal(0.0, 1.0, size=(n_rows, 137)), dtype=np.float64
        )
        out_max = np.zeros((n_rows,), dtype=np.float64)
        lib.wred_max_f64(
            out_max.ctypes.data_as(f64_p),
            x64.ctypes.data_as(f64_p),
            ctypes.c_int64(n_rows),
        )
        np.testing.assert_allclose(out_max, np.max(x64, axis=1), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Production compile_dynamic_program(..., use_low_ir=True) Bridge Tests
# ---------------------------------------------------------------------------


def test_compile_dynamic_program_cpu_use_low_ir_parity(tmp_path: Path) -> None:
    """Compile a weighted dynamic MLP via compile_dynamic_program(backend='cpu', use_low_ir=True)."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    prog, dyn_axes, weights = _build_weighted_mlp_program("float32")
    out_dir = tmp_path / "cpu_lowir_out"
    bundle = compile_dynamic_program(
        prog,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
        prefix="lir_cpu_",
        out_dir=out_dir,
        use_low_ir=True,
    )
    assert isinstance(bundle, CpuResidentBundle)
    assert (out_dir / "model.cpp").is_file()
    assert (out_dir / "weights.bin").is_file()
    assert (out_dir / "manifest.json").is_file()

    # Check manifest["low_ir"] metadata: kernel stats, pass reports, and 2 GEMM schedules!
    low_ir_meta = bundle.manifest["low_ir"]
    assert low_ir_meta["backend"] == "cpu"
    assert low_ir_meta["num_kernels"] >= 3
    assert len(low_ir_meta["schedules"]) == 2
    assert len(low_ir_meta["kernels"]) == low_ir_meta["num_kernels"]
    assert len(low_ir_meta["pass_reports"]) == low_ir_meta["num_kernels"]
    assert any(
        rep["fmas_contracted"] > 0 for rep in low_ir_meta["pass_reports"].values()
    )
    assert len(bundle.weights_blob) == bundle.manifest["weights_bin"]["nbytes"]
    assert len(bundle.weights_blob) > 0

    so_file = tmp_path / "libcpu_lowir.so"
    subprocess.run(
        [
            gxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(out_dir / "model.cpp"),
            "-o",
            str(so_file),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_file))
    lib.lir_cpu_model_create.restype = ctypes.c_void_p
    lib.lir_cpu_model_destroy.argtypes = [ctypes.c_void_p]
    lib.lir_cpu_model_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lir_cpu_model_load_weights.restype = ctypes.c_int
    lib.lir_cpu_model_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lir_cpu_model_prepare.restype = ctypes.c_int
    lib.lir_cpu_model_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.lir_cpu_model_slot_ptr.restype = ctypes.c_void_p
    lib.lir_cpu_model_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.lir_cpu_model_slot_bytes.restype = ctypes.c_size_t
    lib.lir_cpu_model_run.argtypes = [ctypes.c_void_p]
    lib.lir_cpu_model_run.restype = ctypes.c_int

    ctx = lib.lir_cpu_model_create()
    assert ctx
    try:
        blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
            bundle.weights_blob
        )
        assert (
            lib.lir_cpu_model_load_weights(ctx, blob_buf, len(bundle.weights_blob)) == 0
        )

        x_slot = bundle.manifest["dynamic_inputs"]["x"]["slot"]
        out_slot = bundle.manifest["outputs"]["out"]["slot"]
        rs_slot = bundle.manifest["outputs"]["row_sum"]["slot"]
        rng = np.random.default_rng(99)

        for n_rt in (3, 29, 67):
            syms = (ctypes.c_int32 * 1)(n_rt)
            assert lib.lir_cpu_model_prepare(ctx, syms, 1) == 0
            x_arr = np.ascontiguousarray(
                rng.normal(0.0, 0.4, size=(n_rt, 12)), dtype=np.float32
            )
            assert lib.lir_cpu_model_slot_bytes(ctx, x_slot) == x_arr.nbytes
            ctypes.memmove(
                lib.lir_cpu_model_slot_ptr(ctx, x_slot), x_arr.ctypes.data, x_arr.nbytes
            )
            assert lib.lir_cpu_model_run(ctx) == 0

            out_got = (
                np.ctypeslib.as_array(
                    (ctypes.c_float * (n_rt * 7)).from_address(
                        lib.lir_cpu_model_slot_ptr(ctx, out_slot)
                    )
                )
                .reshape(n_rt, 7)
                .copy()
            )
            rs_got = (
                np.ctypeslib.as_array(
                    (ctypes.c_float * n_rt).from_address(
                        lib.lir_cpu_model_slot_ptr(ctx, rs_slot)
                    )
                )
                .reshape(n_rt)
                .copy()
            )

            h_ref = np.tanh(x_arr @ weights["w1"] + weights["b1"][None, :])
            out_ref = h_ref @ weights["w2"]
            rs_ref = np.sum(out_ref * out_ref, axis=1)
            np.testing.assert_allclose(out_got, out_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(rs_got, rs_ref, rtol=1e-4, atol=1e-4)
    finally:
        lib.lir_cpu_model_destroy(ctx)


def test_compile_dynamic_program_webgpu_use_low_ir_validation(tmp_path: Path) -> None:
    """Validate WGSL syntax, workgroup memory budget, and plan_json['low_ir'] metadata."""
    prog, dyn_axes, weights = _build_weighted_mlp_program("float32")
    out_dir = tmp_path / "wgpu_lowir_out"
    bundle = compile_dynamic_program(
        prog,
        backend="webgpu",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
        prefix="lir_wg_",
        out_dir=out_dir,
        use_low_ir=True,
    )
    assert isinstance(bundle, WebGpuDynamicBundle)
    assert (out_dir / "kernels.wgsl").is_file()
    assert (out_dir / "webgpu_plan.json").is_file()

    wgsl = bundle.wgsl_source
    assert "@compute @workgroup_size(" in wgsl
    assert "var<workgroup> sA:" in wgsl
    assert "var<workgroup> sB:" in wgsl
    assert "workgroupBarrier();" in wgsl
    assert "fma(" in wgsl
    assert bundle.wgsl_source.count("{") == bundle.wgsl_source.count("}")

    pj = bundle.plan_json
    assert pj["format"] == "gqc-webgpu-lowir-v1"
    assert pj["max_workgroup_bytes"] <= TargetProfile.webgpu_default().max_shared_bytes
    assert pj["gemm_dispatches"] == 2
    assert len(pj["low_ir"]["schedules"]) == 2
    assert pj["low_ir"]["target"] == "webgpu_default"
    assert len(bundle.wgsl_sha256) == 64
    assert len(bundle.plan_sha256) == 64


def test_numpy_free_aot_schedule_and_bridge() -> None:
    """Verify schedule selection, AST builders, and use_low_ir AOT codegen need zero NumPy."""
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from generative_compiler.ir import Index, IndexSpace, Program, TensorSpec, einsum, input_tensor, tanh\n"
        "from generative_compiler.low_ir import (\n"
        "    TargetProfile, build_tiled_gemm_kernel, build_dynk_gemm_kernel,\n"
        "    build_warp_reduction_kernel, ReductionSchedule, select_best_gemm_schedule,\n"
        "    lower_tensor_program, emit_cuda_kernel, emit_cpp_kernel, emit_wgsl_kernel,\n"
        ")\n"
        "from generative_compiler.tensor.dynamic_compile import compile_dynamic_program\n"
        "for name in ('sm_80', 'sm_89', 'sm_90', 'sm_120', 'cpu_avx512', 'webgpu_default'):\n"
        "    t = TargetProfile.from_name(name)\n"
        "    sel = select_best_gemm_schedule(64, 32, 32, 'f32', t)\n"
        "    k1 = build_tiled_gemm_kernel('g', 'f32', n_val=32, k_val=32, schedule=sel.schedule, target=t)\n"
        "    k2 = build_dynk_gemm_kernel('dk', 'f32', m_val=32, n_val=32, schedule=sel.schedule, target=t)\n"
        "    k3 = build_warp_reduction_kernel('wr', 'f32', reduce_dim=64, schedule=ReductionSchedule(64), target=t)\n"
        "    assert len(emit_cuda_kernel(k1)) > 100 and len(emit_cpp_kernel(k2)) > 100 and len(emit_wgsl_kernel(k3)) > 100\n"
        "i = Index('i', IndexSpace('N', 'batch', 8))\n"
        "j = Index('j', IndexSpace('K', 'component', 16))\n"
        "k = Index('k', IndexSpace('M', 'component', 12))\n"
        "x = input_tensor('x', TensorSpec((i, j), 'float32', role='input'))\n"
        "w = input_tensor('w', TensorSpec((j, k), 'float32', role='input'))\n"
        "y = tanh(einsum('ij,jk->ik', x, w))\n"
        "prog = Program(outputs={'y': y})\n"
        "dyn = {'x': {0: 'N'}}\n"
        "cpu_b = compile_dynamic_program(prog, backend='cpu', dynamic_axes=dyn, symbol_order=('N',), use_low_ir=True)\n"
        "cuda_b = compile_dynamic_program(prog, backend='cuda', dynamic_axes=dyn, symbol_order=('N',), target='sm_120', use_low_ir=True)\n"
        "wg_b = compile_dynamic_program(prog, backend='webgpu', dynamic_axes=dyn, symbol_order=('N',), use_low_ir=True)\n"
        "assert len(cpu_b.manifest['low_ir']['schedules']) == 1\n"
        "assert len(cuda_b.manifest['low_ir']['schedules']) == 1\n"
        "assert len(wg_b.plan_json['low_ir']['schedules']) == 1\n"
    )
    env = os.environ.copy()
    py_root = str(root / "python")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{py_root}{os.pathsep}{existing}" if existing else py_root
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"NumPy-free AOT check failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 4. Real RTX 5090 CUDA GPU Parity Tests (@pytest.mark.gpu)
# ---------------------------------------------------------------------------


def _compile_cuda_so(cu_src: str, cu_path: Path, so_path: Path) -> ctypes.CDLL:
    from generative_compiler.tensor.native_jit import _find_nvcc

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")
    cu_path.write_text(cu_src, encoding="utf-8")
    subprocess.run(
        [
            nvcc,
            "-O3",
            "-gencode=arch=compute_80,code=compute_80",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_path),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return ctypes.CDLL(str(so_path))


def _bind_cuda_rt_helpers(lib: ctypes.CDLL) -> None:
    lib._gc_sched_device_count.restype = ctypes.c_int
    if lib._gc_sched_device_count() < 1:
        pytest.skip("no visible CUDA GPU device")
    lib._gc_sched_malloc.argtypes = [ctypes.c_int64]
    lib._gc_sched_malloc.restype = ctypes.c_void_p
    lib._gc_sched_free.argtypes = [ctypes.c_void_p]
    lib._gc_sched_free.restype = None
    lib._gc_sched_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib._gc_sched_h2d.restype = ctypes.c_int
    lib._gc_sched_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib._gc_sched_d2h.restype = ctypes.c_int


@pytest.mark.gpu
def test_gpu_tiled_gemm_kernel_schedules_parity(tmp_path: Path) -> None:
    """Real GPU test: compile & execute low_ir tiled GEMM across schedules, dtypes, and epilogues."""
    target = TargetProfile.cuda_sm120()
    sched_16 = GemmSchedule(
        bm=16, bn=16, bk=16, tm=2, tn=2, smem_pad=1, double_buffer=False
    )
    sched_32 = GemmSchedule(
        bm=32, bn=32, bk=16, tm=4, tn=4, smem_pad=1, double_buffer=False
    )
    sched_32_db = GemmSchedule(
        bm=32, bn=32, bk=16, tm=4, tn=4, smem_pad=1, double_buffer=True
    )

    m_val, n_val, k_val = 37, 29, 35
    configs: list[tuple[str, ScalarType, GemmSchedule, bool, str | None]] = [
        ("tiled_16_f32_tanh", "f32", sched_16, False, "tanh"),
        ("tiled_32_f32_silu", "f32", sched_32, False, "silu"),
        ("tiled_32db_f32_nt_tanh", "f32", sched_32_db, True, "tanh"),
        ("tiled_16_f64_silu", "f64", sched_16, False, "silu"),
        ("tiled_32_f64_nt_none", "f64", sched_32, True, None),
    ]
    kernels = tuple(
        build_tiled_gemm_kernel(
            kname,
            dt,
            m_sym="M",
            n_val=n_val,
            k_val=k_val,
            schedule=sc,
            trans_b=tb,
            bias=True,
            activation=act,
            target=target,
        )
        for kname, dt, sc, tb, act in configs
    )
    cu_src = (
        emit_cuda_module(
            LowIrModule(kernels=kernels), standalone=True, emit_launch_wrappers=True
        )
        + "\n"
        + _CUDA_RT_HELPERS
    )
    lib = _compile_cuda_so(
        cu_src, tmp_path / "gpu_tiled_gemm.cu", tmp_path / "libgpu_tiled_gemm.so"
    )
    _bind_cuda_rt_helpers(lib)

    rng = np.random.default_rng(314)
    for kname, dt, _sc, tb, act in configs:
        np_dt = np.float32 if dt == "f32" else np.float64
        rtol = 1e-4 if dt == "f32" else 1e-11
        a = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(m_val, k_val)), dtype=np_dt)
        b_nn = np.ascontiguousarray(
            rng.normal(0.0, 0.3, size=(k_val, n_val)), dtype=np_dt
        )
        b_in = np.ascontiguousarray(b_nn.T if tb else b_nn, dtype=np_dt)
        bias = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(n_val,)), dtype=np_dt)
        c_out = np.zeros((m_val, n_val), dtype=np_dt)

        d_c = lib._gc_sched_malloc(c_out.nbytes)
        d_a = lib._gc_sched_malloc(a.nbytes)
        d_b = lib._gc_sched_malloc(b_in.nbytes)
        d_bias = lib._gc_sched_malloc(bias.nbytes)
        try:
            assert lib._gc_sched_h2d(d_a, a.ctypes.data, a.nbytes) == 0
            assert lib._gc_sched_h2d(d_b, b_in.ctypes.data, b_in.nbytes) == 0
            assert lib._gc_sched_h2d(d_bias, bias.ctypes.data, bias.nbytes) == 0

            launch_fn = getattr(lib, f"launch_{kname}")
            launch_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
            ]
            launch_fn.restype = ctypes.c_int
            rc = launch_fn(d_c, d_a, d_b, d_bias, ctypes.c_int64(m_val))
            assert rc == 0, f"{kname} launch failed with CUDA error {rc}"
            assert lib._gc_sched_d2h(c_out.ctypes.data, d_c, c_out.nbytes) == 0
        finally:
            for ptr in (d_c, d_a, d_b, d_bias):
                lib._gc_sched_free(ptr)

        ref = _np_activation(a @ b_nn + bias[None, :], act)
        np.testing.assert_allclose(c_out, ref, rtol=rtol, atol=rtol)


@pytest.mark.gpu
def test_gpu_dynk_gemm_and_warp_reduction_parity(tmp_path: Path) -> None:
    """Real GPU test: dynamic-K TN GEMM (K=17, 131, 513) and warp-shuffle reductions."""
    target = TargetProfile.cuda_sm120()
    sc_single = GemmSchedule(
        bm=16, bn=16, bk=16, tm=2, tn=2, smem_pad=1, double_buffer=False
    )
    sc_double = GemmSchedule(
        bm=32, bn=32, bk=16, tm=4, tn=4, smem_pad=1, double_buffer=True
    )

    k_dk32 = build_dynk_gemm_kernel(
        "gpu_dynk_f32",
        "f32",
        m_val=19,
        n_val=23,
        k_sym="K",
        schedule=sc_single,
        target=target,
    )
    k_dk64 = build_dynk_gemm_kernel(
        "gpu_dynk_db_f64",
        "f64",
        m_val=19,
        n_val=23,
        k_sym="K",
        schedule=sc_double,
        target=target,
    )
    k_wr_sum = build_warp_reduction_kernel(
        "gpu_wred_sum_f32",
        "f32",
        n_sym="N",
        reduce_dim=137,
        schedule=ReductionSchedule(block_size=128, warp_reduce=True),
        op="sum",
        target=target,
    )
    k_wr_max = build_warp_reduction_kernel(
        "gpu_wred_max_f64",
        "f64",
        n_sym="N",
        reduce_dim=137,
        schedule=ReductionSchedule(block_size=64, warp_reduce=True),
        op="max",
        target=target,
    )

    cu_src = (
        emit_cuda_module(
            LowIrModule(kernels=(k_dk32, k_dk64, k_wr_sum, k_wr_max)),
            standalone=True,
            emit_launch_wrappers=True,
        )
        + "\n"
        + _CUDA_RT_HELPERS
    )
    lib = _compile_cuda_so(
        cu_src, tmp_path / "gpu_dynk_wred.cu", tmp_path / "libgpu_dynk_wred.so"
    )
    _bind_cuda_rt_helpers(lib)

    rng = np.random.default_rng(2718)
    for kname, np_dt, rtol in (
        ("gpu_dynk_f32", np.float32, 1e-4),
        ("gpu_dynk_db_f64", np.float64, 1e-11),
    ):
        launch_fn = getattr(lib, f"launch_{kname}")
        launch_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        launch_fn.restype = ctypes.c_int
        for k_val in (17, 131, 513):
            a = np.ascontiguousarray(
                rng.normal(0.0, 0.2, size=(k_val, 19)), dtype=np_dt
            )
            b = np.ascontiguousarray(
                rng.normal(0.0, 0.2, size=(k_val, 23)), dtype=np_dt
            )
            c = np.zeros((19, 23), dtype=np_dt)
            d_c = lib._gc_sched_malloc(c.nbytes)
            d_a = lib._gc_sched_malloc(a.nbytes)
            d_b = lib._gc_sched_malloc(b.nbytes)
            try:
                assert lib._gc_sched_h2d(d_a, a.ctypes.data, a.nbytes) == 0
                assert lib._gc_sched_h2d(d_b, b.ctypes.data, b.nbytes) == 0
                assert launch_fn(d_c, d_a, d_b, ctypes.c_int64(k_val)) == 0
                assert lib._gc_sched_d2h(c.ctypes.data, d_c, c.nbytes) == 0
            finally:
                for ptr in (d_c, d_a, d_b):
                    lib._gc_sched_free(ptr)
            np.testing.assert_allclose(c, a.T @ b, rtol=rtol, atol=rtol)

    for kname, np_dt, fn_ref, rtol in (
        ("gpu_wred_sum_f32", np.float32, lambda x: np.sum(x, axis=1), 1e-4),
        ("gpu_wred_max_f64", np.float64, lambda x: np.max(x, axis=1), 1e-12),
    ):
        launch_fn = getattr(lib, f"launch_{kname}")
        launch_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        launch_fn.restype = ctypes.c_int
        for n_rows in (1, 17, 65):
            x = np.ascontiguousarray(
                rng.normal(0.0, 1.0, size=(n_rows, 137)), dtype=np_dt
            )
            out = np.zeros((n_rows,), dtype=np_dt)
            d_out = lib._gc_sched_malloc(out.nbytes)
            d_x = lib._gc_sched_malloc(x.nbytes)
            try:
                assert lib._gc_sched_h2d(d_x, x.ctypes.data, x.nbytes) == 0
                assert launch_fn(d_out, d_x, ctypes.c_int64(n_rows)) == 0
                assert lib._gc_sched_d2h(out.ctypes.data, d_out, out.nbytes) == 0
            finally:
                lib._gc_sched_free(d_out)
                lib._gc_sched_free(d_x)
            np.testing.assert_allclose(out, fn_ref(x), rtol=rtol, atol=rtol)


@pytest.mark.gpu
def test_gpu_compile_dynamic_program_cuda_use_low_ir_parity(tmp_path: Path) -> None:
    """Real GPU test: compile_dynamic_program(backend='cuda', use_low_ir=True) end-to-end."""
    prog, dyn_axes, weights = _build_weighted_mlp_program("float32")
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
        target="sm_120",
        prefix="lir_cu_",
        use_low_ir=True,
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)
    low_ir_meta = bundle.manifest["low_ir"]
    assert low_ir_meta["backend"] == "cuda"
    assert low_ir_meta["target"] == "sm_120"
    assert len(low_ir_meta["schedules"]) == 2
    assert len(bundle.weights_blob) == bundle.manifest["weights_bin"]["nbytes"]

    lib = _compile_cuda_so(
        bundle.cuda_source + "\n" + _CUDA_RT_HELPERS,
        tmp_path / "lowir_dynamic_cuda.cu",
        tmp_path / "liblowir_dynamic_cuda.so",
    )
    _bind_cuda_rt_helpers(lib)
    lib.lir_cu_create.restype = ctypes.c_void_p
    lib.lir_cu_destroy.argtypes = [ctypes.c_void_p]
    lib.lir_cu_load_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lir_cu_load_weights.restype = ctypes.c_int
    lib.lir_cu_prepare.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lir_cu_prepare.restype = ctypes.c_int
    lib.lir_cu_copy_input.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lir_cu_copy_input.restype = ctypes.c_int
    lib.lir_cu_copy_output.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.lir_cu_copy_output.restype = ctypes.c_int
    lib.lir_cu_eval.argtypes = [ctypes.c_void_p]
    lib.lir_cu_eval.restype = ctypes.c_int

    ctx = lib.lir_cu_create()
    assert ctx
    try:
        blob_buf = (ctypes.c_ubyte * len(bundle.weights_blob)).from_buffer_copy(
            bundle.weights_blob
        )
        assert lib.lir_cu_load_weights(ctx, blob_buf, len(bundle.weights_blob)) == 0

        x_slot = bundle.manifest["dynamic_inputs"]["x"]["slot"]
        out_slot = bundle.manifest["outputs"]["out"]["slot"]
        rs_slot = bundle.manifest["outputs"]["row_sum"]["slot"]
        rng = np.random.default_rng(5090)

        for n_rt in (5, 37, 129):
            syms = (ctypes.c_int64 * 1)(n_rt)
            assert lib.lir_cu_prepare(ctx, syms, 1) == 0
            x_arr = np.ascontiguousarray(
                rng.normal(0.0, 0.4, size=(n_rt, 12)), dtype=np.float32
            )
            out_got = np.zeros((n_rt, 7), dtype=np.float32)
            rs_got = np.zeros((n_rt,), dtype=np.float32)
            assert (
                lib.lir_cu_copy_input(ctx, x_slot, x_arr.ctypes.data, x_arr.nbytes) == 0
            )
            assert lib.lir_cu_eval(ctx) == 0
            assert (
                lib.lir_cu_copy_output(
                    ctx, out_slot, out_got.ctypes.data, out_got.nbytes
                )
                == 0
            )
            assert (
                lib.lir_cu_copy_output(ctx, rs_slot, rs_got.ctypes.data, rs_got.nbytes)
                == 0
            )

            h_ref = np.tanh(x_arr @ weights["w1"] + weights["b1"][None, :])
            out_ref = h_ref @ weights["w2"]
            rs_ref = np.sum(out_ref * out_ref, axis=1)
            np.testing.assert_allclose(out_got, out_ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(rs_got, rs_ref, rtol=1e-4, atol=1e-4)
    finally:
        lib.lir_cu_destroy(ctx)
