"""Tests for pluggable ``low_ir`` hardware backends, legalization, MMA, HIP, and Metal."""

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
    AsyncCopy,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    FmaOp,
    GemmSchedule,
    IfStmt,
    IntrinsicIdx,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    LowIrVerificationError,
    ScalarParam,
    SelectOp,
    SharedBuffer,
    Store,
    Var,
    VectorLoad,
    WarpReduce,
    build_tiled_gemm_kernel,
    lower_tensor_program,
    verify_kernel,
)
from generative_compiler.low_ir.emit_hip import (
    AMD_MI300X_CAPABILITIES,
    AMD_RDNA3_CAPABILITIES,
    emit_hip_kernel,
    emit_hip_module,
)
from generative_compiler.low_ir.emit_metal import (
    APPLE_M3_CAPABILITIES,
    emit_metal_kernel,
    emit_metal_module,
)
from generative_compiler.low_ir.legalize import (
    LegalizationReport,
    TargetCapabilities,
    legalize_kernel_for_capabilities,
    legalize_module_for_capabilities,
    lower_async_copy_to_sync,
    lower_fp64_to_fp32,
    lower_warp_reduce_to_shared,
    scalarize_vector_loads,
)
from generative_compiler.low_ir.mma import (
    MMA_CUDA_SM80_BF16,
    MMA_CUDA_SM80_F16,
    MMA_CUDA_SM80_TF32,
    MMA_HIP_CDNA_F16,
    MMA_METAL_SIMDGROUP_F16,
    MMA_METAL_SIMDGROUP_F32,
    MmaShape,
    TileMmaSpec,
    build_tile_mma_kernel,
    lower_tile_mma_to_fma_stmts,
)
from generative_compiler.low_ir.target_backend import (
    CPU_CPP_CAPABILITIES,
    CUDA_SM80_CAPABILITIES,
    WEBGPU_CAPABILITIES,
    TargetBackend,
    compile_low_ir_for_target,
    get_target_backend,
    list_target_backends,
    register_target_backend,
    unregister_target_backend,
)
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

if TYPE_CHECKING:
    from collections.abc import Sequence

_ALL_BUILTIN_TARGETS: tuple[str, ...] = ("cpp", "cuda", "hip", "metal", "wgsl")


def _compile_cpp_shared_lib(source: str, tmp_path: Path, stem: str) -> ctypes.CDLL:
    """Compile a generated C++17 source file into a loadable shared library."""
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++17 compiler (g++/clang++) available")
    src_path = tmp_path / f"{stem}.cpp"
    lib_path = tmp_path / f"lib{stem}.so"
    src_path.write_text(source, encoding="utf-8")
    proc = subprocess.run(
        [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(lib_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C++ compilation failed:\n{proc.stderr}\n{source}"
    return ctypes.CDLL(str(lib_path))


def _build_tensor_program() -> tuple[Program, dict[str, dict[int, str]]]:
    """Build a representative dynamic TensorIR program (GEMM + bias + tanh + reduce)."""
    n_sp = IndexSpace("N", "batch", 8)
    d_in = IndexSpace("D_in", "component", 8)
    d_out = IndexSpace("D_out", "component", 4)
    i = Index("i", n_sp)
    j = Index("j", d_in)
    o = Index("o", d_out)

    x = input_tensor("x", TensorSpec((i, j), "float32", role="input"))
    w = input_tensor("w", TensorSpec((j, o), "float32", role="input"))
    b = input_tensor("b", TensorSpec((o,), "float32", role="input"))

    h = tanh(add(einsum("ij,jo->io", x, w), broadcast(b, (i, o), (1,))))
    row_energy = reduce_sum(multiply(h, h), (1,))
    return Program(outputs={"h": h, "row_energy": row_energy}), {"x": {0: "N"}}


def _build_async_warp_f64_kernel(*, width: int = 32) -> KernelFunc:
    """Build an SPMD kernel combining f64, AsyncCopy, cp_async barriers, and WarpReduce."""
    tid = Let("tid", "i32", IntrinsicIdx("thread_id", 0, "i32"))
    tid_i64 = Let("tid_i64", "i64", CastOp(Var("tid", "i32"), "i64"))
    tid_ref = Var("tid", "i32")
    tid64_ref = Var("tid_i64", "i64")
    in_bounds = BinaryOp("<", tid64_ref, Var("n", "i64"), "bool")

    body = (
        tid,
        tid_i64,
        Store("sm", tid64_ref, Const(0.0, "f64"), memspace="shared"),
        IfStmt(
            cond=in_bounds,
            then_body=(
                AsyncCopy("sm", tid64_ref, "x", tid64_ref, num_bytes=8),
                Barrier("cp_async_commit"),
                Barrier("cp_async_wait", wait_groups=0),
            ),
            uniform=False,
        ),
        Barrier("block_sync"),
        Let(
            "loaded",
            "f64",
            Load("sm", tid64_ref, "f64", memspace="shared"),
        ),
        Let(
            "scaled",
            "f64",
            FmaOp(
                Var("loaded", "f64"),
                Var("alpha", "f64"),
                Const(0.5, "f64"),
                "f64",
            ),
        ),
        Let(
            "clamped",
            "f64",
            SelectOp(in_bounds, Var("scaled", "f64"), Const(0.0, "f64"), "f64"),
        ),
        DeclVar("red_sum", "f64", Const(0.0, "f64")),
        WarpReduce("sum", "clamped", "red_sum", width=width, dtype="f64"),
        IfStmt(
            cond=BinaryOp("==", tid_ref, Const(0, "i32"), "bool"),
            then_body=(Store("out", Const(0, "i64"), Var("red_sum", "f64")),),
            uniform=False,
        ),
    )
    k = KernelFunc(
        name="async_warp_f64_sum",
        params=(
            BufferParam("x", "f64", readonly=True),
            BufferParam("out", "f64", readonly=False),
            ScalarParam("n", "i64"),
            ScalarParam("alpha", "f64"),
        ),
        shared_buffers=(SharedBuffer("sm", "f64", width),),
        workgroup_size=(width, 1, 1),
        grid_dims=(Const(1, "i64"), Const(1, "i64"), Const(1, "i64")),
        body=body,
        doc="F64 AsyncCopy + FMA + WarpReduce test kernel",
    )
    verify_kernel(k)
    return k


# ---------------------------------------------------------------------------
# 1. Registry & All 5 Built-In Targets on Lowered TensorIR + Tiled GEMM
# ---------------------------------------------------------------------------


def test_builtin_registry_and_five_targets_on_same_tensor_program() -> None:
    """All 5 built-in targets compile the exact same lowered TensorIR module."""
    assert list_target_backends() == _ALL_BUILTIN_TARGETS
    for name in _ALL_BUILTIN_TARGETS:
        backend = get_target_backend(name)
        assert isinstance(backend, TargetBackend)
        assert backend.name == name

    prog, dyn = _build_tensor_program()
    lowered = lower_tensor_program(prog, dynamic_axes=dyn, symbol_order=("N",))

    expected_ext = {
        "cuda": ".cu",
        "cpp": ".cpp",
        "wgsl": ".wgsl",
        "hip": ".hip",
        "metal": ".metal",
    }
    expected_tokens = {
        "cuda": ("#include <cuda_runtime.h>", "__global__", "cudaDeviceSynchronize"),
        "cpp": ("#include <cmath>", 'extern "C" void '),
        "wgsl": ("@compute @workgroup_size", "@group(0) @binding(0)"),
        "hip": (
            "#include <hip/hip_runtime.h>",
            "__global__",
            "hipLaunchKernelGGL",
            "hipDeviceSynchronize",
        ),
        "metal": (
            "#include <metal_stdlib>",
            "using namespace metal;",
            "kernel void ",
            "[[buffer(0)]]",
        ),
    }

    for target in _ALL_BUILTIN_TARGETS:
        art = compile_low_ir_for_target(
            lowered.module,
            target,
            emit_launch_wrappers=True,
        )
        assert art.target_name == target
        assert art.file_extension == expected_ext[target]
        assert len(art.legalization_reports) == len(lowered.module.kernels)
        assert set(art.kernel_stats) == {k.name for k in lowered.module.kernels}
        for tok in expected_tokens[target]:
            assert tok in art.source, f"missing {tok!r} in {target} output"


def test_five_targets_compile_tiled_gemm_and_cpp_matches_numpy(
    tmp_path: Path,
) -> None:
    """A single build_tiled_gemm_kernel compiles across all 5 targets and runs on C++."""
    sched = GemmSchedule(
        bm=16,
        bn=16,
        bk=8,
        tm=2,
        tn=2,
        smem_pad=1,
        unroll_k=True,
    )
    gemm_k = build_tiled_gemm_kernel(
        "tiled_gemm_multi",
        "f32",
        n_val=16,
        k_val=16,
        schedule=sched,
    )
    mod = LowIrModule(kernels=(gemm_k,))

    for target in _ALL_BUILTIN_TARGETS:
        art = compile_low_ir_for_target(mod, target, emit_launch_wrappers=True)
        assert "tiled_gemm_multi" in art.source
        if target == "hip":
            assert "#include <hip/hip_runtime.h>" in art.source
            assert "fmaf(" in art.source
            assert "__syncthreads();" in art.source
            assert "hipDeviceSynchronize()" in art.source
        elif target == "metal":
            assert "#include <metal_stdlib>" in art.source
            assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in art.source
            assert "fma(" in art.source
            assert "[[buffer(0)]]" in art.source
            assert "threadgroup float " in art.source

    cpp_art = compile_low_ir_for_target(mod, "cpp")
    lib = _compile_cpp_shared_lib(cpp_art.source, tmp_path, "tiled_gemm_multi")
    fn = lib.tiled_gemm_multi
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    fn.restype = None

    rng = np.random.default_rng(42)
    m_val = 23
    a = np.ascontiguousarray(rng.normal(size=(m_val, 16)), dtype=np.float32)
    b = np.ascontiguousarray(rng.normal(size=(16, 16)), dtype=np.float32)
    c = np.zeros((m_val, 16), dtype=np.float32)
    fn(c.ctypes.data, a.ctypes.data, b.ctypes.data, ctypes.c_int64(m_val))
    np.testing.assert_allclose(c, a @ b, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Capability-Driven Legalization: AsyncCopy, WarpReduce, FP64, VectorLoad
# ---------------------------------------------------------------------------


def test_async_warp_f64_kernel_across_all_five_targets() -> None:
    """Legalization adapts AsyncCopy + WarpReduce + f64 cleanly for each target."""
    k = _build_async_warp_f64_kernel(width=32)
    mod = LowIrModule(kernels=(k,))

    # CUDA (sm_80): keeps fp64, cp.async, and native __shfl_down_sync.
    cuda_art = compile_low_ir_for_target(mod, "cuda", emit_launch_wrappers=True)
    cuda_rep = cuda_art.legalization_reports[0]
    assert cuda_rep.fp64_demoted == 0
    assert cuda_rep.async_copies_lowered == 0
    assert cuda_rep.warp_reduces_lowered == 0
    assert "cp.async.cg.shared.global" in cuda_art.source
    assert "__shfl_down_sync" in cuda_art.source
    assert "double" in cuda_art.source

    # HIP (MI300X): keeps fp64 and native __shfl_down (no mask arg), lowers AsyncCopy.
    hip_art = compile_low_ir_for_target(mod, "hip", emit_launch_wrappers=True)
    hip_rep = hip_art.legalization_reports[0]
    assert hip_rep.fp64_demoted == 0
    assert hip_rep.async_copies_lowered == 1
    assert hip_rep.warp_reduces_lowered == 0
    assert "#include <hip/hip_runtime.h>" in hip_art.source
    assert "__shfl_down(red_sum, _w_off, 32)" in hip_art.source
    assert "__shfl_down_sync" not in hip_art.source
    assert "fma(" in hip_art.source
    assert "hipDeviceSynchronize()" in hip_art.source
    assert "cp.async" not in hip_art.source

    # Metal (Apple M3): demotes f64 -> f32, lowers AsyncCopy -> sync, keeps simd_sum.
    metal_art = compile_low_ir_for_target(mod, "metal")
    metal_rep = metal_art.legalization_reports[0]
    assert metal_rep.fp64_demoted > 0
    assert metal_rep.async_copies_lowered == 1
    assert metal_rep.warp_reduces_lowered == 0
    assert "#include <metal_stdlib>" in metal_art.source
    assert "using namespace metal;" in metal_art.source
    assert "struct async_warp_f64_sum_Params" in metal_art.source
    assert (
        "constant async_warp_f64_sum_Params& _params [[buffer(2)]]" in metal_art.source
    )
    assert "threadgroup_barrier(mem_flags::mem_threadgroup);" in metal_art.source
    assert "simd_sum(clamped)" in metal_art.source
    assert "fma(" in metal_art.source
    assert "select(0.0f, scaled," in metal_art.source
    assert "double" not in metal_art.source

    # WGSL (WebGPU 1.0): demotes f64 -> f32, lowers AsyncCopy AND lowers WarpReduce -> shared.
    wgsl_art = compile_low_ir_for_target(mod, "wgsl")
    wgsl_rep = wgsl_art.legalization_reports[0]
    assert wgsl_rep.fp64_demoted > 0
    assert wgsl_rep.async_copies_lowered == 1
    assert wgsl_rep.warp_reduces_lowered == 1
    assert "_lwr_smem_f32" in wgsl_art.source
    assert "workgroupBarrier();" in wgsl_art.source
    assert "fma(" in wgsl_art.source

    # CPU C++17: keeps fp64, lowers AsyncCopy -> sync AND lowers WarpReduce -> shared.
    cpp_art = compile_low_ir_for_target(mod, "cpp")
    cpp_rep = cpp_art.legalization_reports[0]
    assert cpp_rep.fp64_demoted == 0
    assert cpp_rep.async_copies_lowered == 1
    assert cpp_rep.warp_reduces_lowered == 1
    assert "_lwr_smem_f64" in cpp_art.source


def test_cpp_execution_parity_after_async_copy_and_warp_reduce_legalization(
    tmp_path: Path,
) -> None:
    """Legalized AsyncCopy + WarpReduce (sum/max/min) runs via g++ with exact NumPy parity."""
    width = 32
    tid = Let("tid", "i32", IntrinsicIdx("thread_id", 0, "i32"))
    tid_i64 = Let("tid_i64", "i64", CastOp(Var("tid", "i32"), "i64"))
    tid_ref = Var("tid", "i32")
    tid64_ref = Var("tid_i64", "i64")
    in_bounds = BinaryOp("<", tid64_ref, Var("n", "i64"), "bool")

    k = KernelFunc(
        name="legalized_reduce_all",
        params=(
            BufferParam("x", "f32", readonly=True),
            BufferParam("out_stats", "f32", readonly=False),
            ScalarParam("n", "i64"),
        ),
        shared_buffers=(SharedBuffer("sm_x", "f32", width),),
        workgroup_size=(width, 1, 1),
        grid_dims=(Const(1, "i64"), Const(1, "i64"), Const(1, "i64")),
        body=(
            tid,
            tid_i64,
            Store("sm_x", tid64_ref, Const(0.0, "f32"), memspace="shared"),
            IfStmt(
                cond=in_bounds,
                then_body=(
                    AsyncCopy("sm_x", tid64_ref, "x", tid64_ref, num_bytes=4),
                    Barrier("cp_async_commit"),
                    Barrier("cp_async_wait", wait_groups=0),
                ),
                uniform=False,
            ),
            Barrier("block_sync"),
            Let("val", "f32", Load("sm_x", tid64_ref, "f32", memspace="shared")),
            Let(
                "val_sum",
                "f32",
                SelectOp(in_bounds, Var("val", "f32"), Const(0.0, "f32"), "f32"),
            ),
            Let(
                "val_max",
                "f32",
                SelectOp(in_bounds, Var("val", "f32"), Const(-1.0e30, "f32"), "f32"),
            ),
            Let(
                "val_min",
                "f32",
                SelectOp(in_bounds, Var("val", "f32"), Const(1.0e30, "f32"), "f32"),
            ),
            DeclVar("r_sum", "f32", Const(0.0, "f32")),
            DeclVar("r_max", "f32", Const(0.0, "f32")),
            DeclVar("r_min", "f32", Const(0.0, "f32")),
            WarpReduce("sum", "val_sum", "r_sum", width=width, dtype="f32"),
            WarpReduce("max", "val_max", "r_max", width=width, dtype="f32"),
            WarpReduce("min", "val_min", "r_min", width=width, dtype="f32"),
            IfStmt(
                cond=BinaryOp("==", tid_ref, Const(0, "i32"), "bool"),
                then_body=(
                    Store("out_stats", Const(0, "i64"), Var("r_sum", "f32")),
                    Store("out_stats", Const(1, "i64"), Var("r_max", "f32")),
                    Store("out_stats", Const(2, "i64"), Var("r_min", "f32")),
                ),
                uniform=False,
            ),
        ),
    )

    art = compile_low_ir_for_target(LowIrModule(kernels=(k,)), "cpp")
    rep = art.legalization_reports[0]
    assert rep.async_copies_lowered == 1
    assert rep.warp_reduces_lowered == 3
    assert rep.barriers_checked > 0

    lib = _compile_cpp_shared_lib(art.source, tmp_path, "legalized_reduce_all")
    fn = lib.legalized_reduce_all
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None

    rng = np.random.default_rng(7)
    for n_elems in (1, 13, 32):
        x = np.ascontiguousarray(
            rng.normal(0.5, 2.0, size=(n_elems,)), dtype=np.float32
        )
        out = np.zeros(3, dtype=np.float32)
        fn(x.ctypes.data, out.ctypes.data, ctypes.c_int64(n_elems))
        np.testing.assert_allclose(out[0], float(np.sum(x)), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out[1], float(np.max(x)), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out[2], float(np.min(x)), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Cross-Architecture TileMMA Primitives & C++ Execution Parity
# ---------------------------------------------------------------------------


def test_mma_presets_lowering_and_cpp_execution_parity(tmp_path: Path) -> None:
    """MmaShape presets, lower_tile_mma_to_fma_stmts, and build_tile_mma_kernel execute accurately."""
    presets = (
        MMA_CUDA_SM80_F16,
        MMA_CUDA_SM80_BF16,
        MMA_CUDA_SM80_TF32,
        MMA_HIP_CDNA_F16,
        MMA_METAL_SIMDGROUP_F16,
        MMA_METAL_SIMDGROUP_F32,
    )
    assert all(p.m > 0 and p.n > 0 and p.k > 0 for p in presets)
    with pytest.raises(ValueError, match="positive"):
        MmaShape(0, 8, 8, "f32", "f32", "f32")

    # 1) Direct tile MMA kernel (8x8x8 f32) with native hint comment.
    spec_8x8 = TileMmaSpec(
        a_buf="A",
        b_buf="B",
        c_buf="C",
        shape=MMA_METAL_SIMDGROUP_F32,
    )
    stmts = lower_tile_mma_to_fma_stmts(spec_8x8)
    assert len(stmts) == 1
    k_8x8 = build_tile_mma_kernel(
        "tile_mma_8x8x8",
        spec_8x8,
        use_native_mma_hint=True,
    )

    # 2) Sub-tile MMA inside larger strided matrices with dynamic tile offsets & lds.
    rect_shape = MmaShape(m=4, n=6, k=5, a_dtype="f32", b_dtype="f32", acc_dtype="f32")
    spec_sub = TileMmaSpec(
        a_buf="A",
        b_buf="B",
        c_buf="C",
        shape=rect_shape,
        lda=Var("lda", "i64"),
        ldb=Var("ldb", "i64"),
        ldc=Var("ldc", "i64"),
        tile_m=Var("tm", "i64"),
        tile_n=Var("tn", "i64"),
        tile_k=Var("tk", "i64"),
    )
    k_sub = build_tile_mma_kernel("tile_mma_sub", spec_sub)

    mod = LowIrModule(kernels=(k_8x8, k_sub))
    # Verify emission across all 5 backends.
    for target in _ALL_BUILTIN_TARGETS:
        art = compile_low_ir_for_target(mod, target)
        assert "tile_mma_8x8x8" in art.source
        assert "tile_mma_sub" in art.source
        if target in ("hip", "cuda"):
            assert "fmaf(" in art.source
        elif target in ("metal", "wgsl"):
            assert "fma(" in art.source

    # Compile and execute on host C++17 and verify exact numerical parity.
    cpp_art = compile_low_ir_for_target(mod, "cpp")
    lib = _compile_cpp_shared_lib(cpp_art.source, tmp_path, "tile_mma_parity")

    fn8 = lib.tile_mma_8x8x8
    fn8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn8.restype = None

    rng = np.random.default_rng(123)
    a8 = np.ascontiguousarray(rng.normal(size=(8, 8)), dtype=np.float32)
    b8 = np.ascontiguousarray(rng.normal(size=(8, 8)), dtype=np.float32)
    c8_init = np.ascontiguousarray(rng.normal(size=(8, 8)), dtype=np.float32)
    c8 = c8_init.copy()
    fn8(a8.ctypes.data, b8.ctypes.data, c8.ctypes.data)
    np.testing.assert_allclose(c8, c8_init + a8 @ b8, rtol=1e-5, atol=1e-5)

    fn_sub = lib.tile_mma_sub
    fn_sub.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    fn_sub.restype = None

    big_a = np.ascontiguousarray(rng.normal(size=(10, 12)), dtype=np.float32)
    big_b = np.ascontiguousarray(rng.normal(size=(12, 14)), dtype=np.float32)
    big_c_init = np.ascontiguousarray(rng.normal(size=(10, 14)), dtype=np.float32)
    big_c = big_c_init.copy()
    tm, tn, tk = 3, 5, 4
    fn_sub(
        big_a.ctypes.data,
        big_b.ctypes.data,
        big_c.ctypes.data,
        ctypes.c_int64(12),
        ctypes.c_int64(14),
        ctypes.c_int64(14),
        ctypes.c_int64(tm),
        ctypes.c_int64(tn),
        ctypes.c_int64(tk),
    )
    expected = big_c_init.copy()
    expected[tm : tm + 4, tn : tn + 6] += (
        big_a[tm : tm + 4, tk : tk + 5] @ big_b[tk : tk + 5, tn : tn + 6]
    )
    np.testing.assert_allclose(big_c, expected, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. HIP (CDNA3 vs RDNA3), Metal, and Legalizer Edge-Case Unit Tests
# ---------------------------------------------------------------------------


def test_hip_wavefront_64_vs_32_and_metal_simd_variants() -> None:
    """HIP supports 64-lane CDNA and 32-lane RDNA3; Metal emits simd_max/min/shuffle."""
    k = KernelFunc(
        name="wave_ops",
        params=(
            BufferParam("x", "f32", readonly=True),
            BufferParam("out", "f32", readonly=False),
        ),
        workgroup_size=(64, 1, 1),
        body=(
            Let("lane", "i32", IntrinsicIdx("lane_id", 0, "i32")),
            Let("wid", "i32", IntrinsicIdx("warp_id", 0, "i32")),
            Let(
                "v",
                "f32",
                Load(
                    "x",
                    BinaryOp(
                        "+",
                        BinaryOp("*", Var("wid", "i32"), Const(32, "i32"), "i32"),
                        Var("lane", "i32"),
                        "i32",
                    ),
                    "f32",
                    readonly_cache=True,
                ),
            ),
            DeclVar("r_max", "f32", Const(0.0, "f32")),
            DeclVar("r_min", "f32", Const(0.0, "f32")),
            DeclVar("r_sub", "f32", Const(0.0, "f32")),
            WarpReduce("max", "v", "r_max", width=32, dtype="f32"),
            WarpReduce("min", "v", "r_min", width=32, dtype="f32"),
            WarpReduce("sum", "v", "r_sub", width=16, dtype="f32"),
            Store(
                "out",
                Const(0, "i64"),
                FmaOp(
                    Var("r_max", "f32"), Var("r_min", "f32"), Var("r_sub", "f32"), "f32"
                ),
            ),
        ),
    )
    verify_kernel(k)

    hip_cdna = emit_hip_kernel(k, wavefront_size=64, emit_launch_wrapper=True)
    assert "(threadIdx.x & 63)" in hip_cdna
    assert "(threadIdx.x >> 6)" in hip_cdna
    assert "__shfl_down(r_max, _w_off, 32)" in hip_cdna
    assert "fmaf(" in hip_cdna
    assert "hipDeviceSynchronize()" in hip_cdna
    assert AMD_MI300X_CAPABILITIES.subgroup_size == 64

    hip_rdna = emit_hip_module(
        LowIrModule(kernels=(k,)),
        wavefront_size=32,
        emit_launch_wrappers=False,
    )
    assert "(threadIdx.x & 31)" in hip_rdna
    assert "(threadIdx.x >> 5)" in hip_rdna
    assert AMD_RDNA3_CAPABILITIES.subgroup_size == 32

    with pytest.raises(ValueError, match="wavefront_size"):
        emit_hip_kernel(k, wavefront_size=16)

    metal_single = emit_metal_kernel(k)
    assert "kernel void wave_ops(" in metal_single
    metal_src = emit_metal_module(LowIrModule(kernels=(k,)))
    assert "simd_max(v)" in metal_src
    assert "simd_min(v)" in metal_src
    assert "simd_shuffle_down(r_sub, _w_off)" in metal_src
    assert "fma(" in metal_src
    assert APPLE_M3_CAPABILITIES.supports_fp64 is False
    assert APPLE_M3_CAPABILITIES.max_shared_bytes == 32768
    assert MMA_METAL_SIMDGROUP_F16 in APPLE_M3_CAPABILITIES.mma_shapes


def test_legalizer_vector_scalarization_and_budget_enforcement() -> None:
    """Legalizer scalarizes over-wide VectorLoads and rejects out-of-budget kernels."""
    k_vec = KernelFunc(
        name="vec_load_k",
        params=(
            BufferParam("x", "f64", readonly=True),
            BufferParam("y", "f64", readonly=False),
        ),
        shared_buffers=(SharedBuffer("buf", "f64", 64),),
        workgroup_size=(64, 1, 1),
        body=(
            Let("v", "f64", VectorLoad("x", Const(0, "i64"), "f64", lanes=4)),
            Store("y", Const(0, "i64"), Var("v", "f64")),
        ),
    )
    verify_kernel(k_vec)

    k_scal, n_scal = scalarize_vector_loads(k_vec, max_vec_width=2)
    assert n_scal == 1
    assert isinstance(k_scal.body[0], Let)
    assert isinstance(k_scal.body[0].value, Load)

    k_f32, n_f64 = lower_fp64_to_fp32(k_vec)
    assert n_f64 > 0
    assert k_f32.shared_buffers[0].dtype == "f32"
    assert k_f32.shared_buffers[0].nbytes == 256  # halved from 512 B

    # After f64 -> f32 demotion, 256 B fits inside a 256 B shared-memory budget!
    tight_caps = TargetCapabilities(
        supports_fp64=False,
        max_shared_bytes=256,
        max_vec_width=1,
    )
    leg_mod, reports = legalize_module_for_capabilities(
        LowIrModule(kernels=(k_vec,)), tight_caps
    )
    assert len(leg_mod.kernels) == 1
    assert reports[0].fp64_demoted > 0
    assert reports[0].vector_loads_scalarized == 1

    # Exceeding shared-memory budget raises LowIrVerificationError.
    too_small = TargetCapabilities(supports_fp64=True, max_shared_bytes=128)
    with pytest.raises(LowIrVerificationError, match="exceeds budget"):
        legalize_kernel_for_capabilities(k_vec, too_small)

    # Disabling shared memory rejects kernels declaring SharedBuffer.
    no_smem = TargetCapabilities(supports_shared_memory=False)
    with pytest.raises(LowIrVerificationError, match="does not support shared memory"):
        legalize_kernel_for_capabilities(k_vec, no_smem)

    # Exceeding max_workgroup_size raises LowIrVerificationError.
    small_wg = TargetCapabilities(max_workgroup_size=32)
    with pytest.raises(LowIrVerificationError, match="workgroup size"):
        legalize_kernel_for_capabilities(k_vec, small_wg)

    # Sanity-check direct pass helpers on no-op kernel.
    noop = KernelFunc(name="noop", params=(), body=())
    assert lower_async_copy_to_sync(noop) == (noop, 0)
    assert lower_warp_reduce_to_shared(noop, 32) == (noop, 0)
    assert lower_fp64_to_fp32(noop) == (noop, 0)
    assert CPU_CPP_CAPABILITIES.supports_subgroup_reduce is False
    assert CUDA_SM80_CAPABILITIES.supports_async_copy is True
    assert WEBGPU_CAPABILITIES.supports_fp64 is False


# ---------------------------------------------------------------------------
# 5. Plug-in Extensibility: Custom 25-Line "mock_npu" TargetBackend
# ---------------------------------------------------------------------------


def test_custom_mock_npu_backend_plugin_registration_and_compilation() -> None:
    """A ~25-line custom TargetBackend plugs seamlessly into compile_low_ir_for_target."""

    class MockNpuBackend:
        name: str = "mock_npu"
        file_extension: str = ".npu"

        def default_capabilities(self) -> TargetCapabilities:
            return TargetCapabilities(
                supports_fp64=False,
                supports_fp16=True,
                supports_bf16=True,
                max_shared_bytes=32768,
                supports_subgroup_reduce=False,
                subgroup_size=16,
                supports_async_copy=False,
                max_vec_width=2,
            )

        def legalize_kernel(
            self, kernel: KernelFunc, caps: TargetCapabilities
        ) -> tuple[KernelFunc, LegalizationReport]:
            return legalize_kernel_for_capabilities(kernel, caps)

        def emit_kernel(
            self, kernel: KernelFunc, *, emit_launch_wrapper: bool = False
        ) -> str:
            del emit_launch_wrapper
            param_names = ", ".join(p.name for p in kernel.params)
            return (
                f"NPU_KERNEL {kernel.name}({param_names}) // stmts={len(kernel.body)}\n"
            )

        def emit_module(
            self,
            module: LowIrModule,
            *,
            standalone: bool = True,
            emit_launch_wrappers: bool = False,
        ) -> str:
            header = "// MOCK_NPU_ISA v1\n" if standalone else ""
            body = "".join(
                self.emit_kernel(k, emit_launch_wrapper=emit_launch_wrappers)
                for k in module.kernels
            )
            return header + body

    npu = MockNpuBackend()
    assert isinstance(npu, TargetBackend)

    register_target_backend(npu)
    try:
        assert "mock_npu" in list_target_backends()
        assert get_target_backend("mock_npu") is npu

        with pytest.raises(ValueError, match="already registered"):
            register_target_backend(npu)
        register_target_backend(npu, overwrite=True)

        # Compile a lowered TensorIR program on the custom NPU backend.
        prog, dyn = _build_tensor_program()
        lowered = lower_tensor_program(prog, dynamic_axes=dyn, symbol_order=("N",))
        art = compile_low_ir_for_target(lowered.module, "mock_npu")
        assert art.target_name == "mock_npu"
        assert art.file_extension == ".npu"
        assert art.source.startswith("// MOCK_NPU_ISA v1\n")
        assert "NPU_KERNEL " in art.source
        assert set(art.kernel_stats) == {k.name for k in lowered.module.kernels}

        # Verify the custom backend automatically gets full fp64 + AsyncCopy + WarpReduce legalization.
        f64_k = _build_async_warp_f64_kernel(width=32)
        f64_art = compile_low_ir_for_target(LowIrModule(kernels=(f64_k,)), "mock_npu")
        rep = f64_art.legalization_reports[0]
        assert rep.fp64_demoted > 0
        assert rep.async_copies_lowered == 1
        assert rep.warp_reduces_lowered == 1
        assert "NPU_KERNEL async_warp_f64_sum(" in f64_art.source
    finally:
        unregister_target_backend("mock_npu")

    assert "mock_npu" not in list_target_backends()
    with pytest.raises(KeyError, match="unknown target backend"):
        get_target_backend("mock_npu")


# ---------------------------------------------------------------------------
# 6. NumPy-Free Import & 5-Backend Codegen Guarantee
# ---------------------------------------------------------------------------


def test_numpy_free_import_and_five_backend_codegen() -> None:
    """All 5 pluggable target backends, legalizer, and MMA lowerer run with NumPy blocked."""
    repo_root = Path(__file__).resolve().parents[2]
    python_root = repo_root / "python"
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from generative_compiler.ir import Index, IndexSpace, Program, TensorSpec, input_tensor, multiply, reduce_sum\n"
        "from generative_compiler.low_ir import LowIrModule, lower_tensor_program\n"
        "from generative_compiler.low_ir.mma import MMA_METAL_SIMDGROUP_F32, TileMmaSpec, build_tile_mma_kernel\n"
        "from generative_compiler.low_ir.target_backend import compile_low_ir_for_target, list_target_backends\n"
        "assert list_target_backends() == ('cpp', 'cuda', 'hip', 'metal', 'wgsl')\n"
        "i = Index('i', IndexSpace('N', 'batch', 4))\n"
        "x = input_tensor('x', TensorSpec((i,), 'float32', role='input'))\n"
        "prog = Program(outputs={'s': reduce_sum(multiply(x, x), (0,))})\n"
        "low = lower_tensor_program(prog, dynamic_axes={'x': {0: 'N'}}, symbol_order=('N',))\n"
        "mma_k = build_tile_mma_kernel('mma_k', TileMmaSpec('A', 'B', 'C', MMA_METAL_SIMDGROUP_F32))\n"
        "mma_mod = LowIrModule(kernels=(mma_k,))\n"
        "for target in ('cuda', 'cpp', 'wgsl', 'hip', 'metal'):\n"
        "    a1 = compile_low_ir_for_target(low.module, target, emit_launch_wrappers=True)\n"
        "    a2 = compile_low_ir_for_target(mma_mod, target)\n"
        "    assert len(a1.source) > 50 and len(a2.source) > 50\n"
    )
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{python_root}{os.pathsep}{existing_pp}" if existing_pp else str(python_root)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"NumPy-free check failed:\n{proc.stderr}"
    # Keep Sequence referenced only if needed by type annotations.
    _unused: Sequence[str] = _ALL_BUILTIN_TARGETS
    assert len(_unused) == 5
