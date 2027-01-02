"""Tests for Dekker df64 FP64 legalization, Metal Unified Memory launcher, and Apple Silicon CI."""

from __future__ import annotations

import ctypes
import mmap
import shutil
import subprocess
import sys
import typing
from dataclasses import replace

import numpy as np
import pytest
from generative_compiler.low_ir import (
    AMD_MI300X_CAPABILITIES,
    AMD_RDNA3_CAPABILITIES,
    APPLE_M3_CAPABILITIES,
    APPLE_M3_DF64_CAPABILITIES,
    CPU_CPP_CAPABILITIES,
    CUDA_SM80_CAPABILITIES,
    MMA_METAL_SIMDGROUP_F32,
    WEBGPU_CAPABILITIES,
    WEBGPU_DF64_CAPABILITIES,
    AtomicAdd,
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
    MathCall,
    MetalTargetBackend,
    ScalarParam,
    SelectOp,
    Store,
    TargetCapabilities,
    TileMmaSpec,
    UnaryOp,
    Var,
    WarpReduce,
    build_csr_edge_aggregate_kernel,
    build_tile_mma_kernel,
    build_tiled_gemm_kernel,
    compile_low_ir_for_target,
    compile_metal_source_to_metallib,
    emit_metal_host_launcher,
    legalize_kernel_for_capabilities,
    lower_fp64_to_dekker_df64,
    lower_tensor_program,
    prefers_destination_centric_csr,
    split_f64_to_df64_pair,
    verify_kernel,
)
from generative_compiler.tensor.ir import (
    add,
    broadcast,
    einsum,
    erf,
    erfc,
    input_tensor,
    multiply,
    reduce_sum,
    tanh,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from pathlib import Path


def _f64_to_df64_array(arr: np.ndarray) -> np.ndarray:
    """Pack a float64 NumPy array into interleaved float32 (hi, lo) Dekker pairs."""
    flat = np.asarray(arr, dtype=np.float64).ravel()
    hi = flat.astype(np.float32)
    lo = (flat - hi.astype(np.float64)).astype(np.float32)
    packed = np.empty(flat.size * 2, dtype=np.float32)
    packed[0::2] = hi
    packed[1::2] = lo
    return np.ascontiguousarray(packed)


def _df64_array_to_f64(packed: np.ndarray) -> np.ndarray:
    """Unpack interleaved float32 (hi, lo) Dekker pairs back to float64."""
    arr = np.asarray(packed, dtype=np.float32).ravel()
    assert arr.size % 2 == 0
    return arr[0::2].astype(np.float64) + arr[1::2].astype(np.float64)


def _compile_cpp_shared_lib(source: str, tmp_path: Path, stem: str) -> ctypes.CDLL:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++17 compiler (g++/clang++) available")
    assert cxx is not None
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


def _build_df64_precision_kernel() -> KernelFunc:
    """Build an f64 kernel testing cancellation, FMA, division, sqrt, abs, and comparisons.

    For each index ``i < n``:
    - ``out_cancel[i] = (a[i] + b[i]) - a[i]`` (catastrophic cancellation test)
    - ``out_math[i] = sqrt(abs(fma(a[i], scale, b[i]) / (b[i] + 3.0)))``
    """
    gid = Let("i", "i64", IntrinsicIdx("global_id", 0, "i64"))
    i_ref = Var("i", "i64")
    in_bounds = BinaryOp("<", i_ref, Var("n", "i64"), "bool")

    a_v = Let("av", "f64", Load("a", i_ref, "f64", readonly_cache=True))
    b_v = Let("bv", "f64", Load("b", i_ref, "f64", readonly_cache=True))
    cancel_e = BinaryOp(
        "-",
        BinaryOp("+", Var("av", "f64"), Var("bv", "f64"), "f64"),
        Var("av", "f64"),
        "f64",
    )
    fma_e = FmaOp(Var("av", "f64"), Var("scale", "f64"), Var("bv", "f64"), "f64")
    denom_e = BinaryOp("+", Var("bv", "f64"), Const(3.0, "f64"), "f64")
    quot_e = BinaryOp("/", fma_e, denom_e, "f64")
    abs_e = UnaryOp("abs", quot_e, "f64")
    sqrt_e = MathCall("sqrt", (abs_e,), "f64")
    # Exercise f64 comparison + select (clamp tiny values to >= 0.0)
    clamped_e = SelectOp(
        BinaryOp(">", sqrt_e, Const(0.0, "f64"), "bool"),
        sqrt_e,
        Const(0.0, "f64"),
        "f64",
    )

    k = KernelFunc(
        name="df64_precision_ops",
        params=(
            BufferParam("a", "f64", readonly=True),
            BufferParam("b", "f64", readonly=True),
            BufferParam("out_cancel", "f64", readonly=False),
            BufferParam("out_math", "f64", readonly=False),
            ScalarParam("n", "i64"),
            ScalarParam("scale", "f64"),
        ),
        workgroup_size=(32, 1, 1),
        grid_dims=(
            BinaryOp(
                "/",
                BinaryOp("+", Var("n", "i64"), Const(31, "i64"), "i64"),
                Const(32, "i64"),
                "i64",
            ),
            Const(1, "i64"),
            Const(1, "i64"),
        ),
        body=(
            gid,
            IfStmt(
                cond=in_bounds,
                then_body=(
                    a_v,
                    b_v,
                    Store("out_cancel", i_ref, cancel_e),
                    Store("out_math", i_ref, clamped_e),
                ),
                uniform=False,
            ),
        ),
        doc="F64 catastrophic cancellation, FMA, division, and sqrt precision kernel",
    )
    verify_kernel(k)
    return k


def _build_df64_warp_sum_kernel(width: int = 32) -> KernelFunc:
    """Build an f64 WarpReduce sum kernel to verify ~48-bit reduction accuracy."""
    tid = Let("tid", "i32", IntrinsicIdx("thread_id", 0, "i32"))
    tid64 = Let("tid64", "i64", CastOp(Var("tid", "i32"), "i64"))
    in_b = BinaryOp("<", Var("tid64", "i64"), Var("n", "i64"), "bool")
    val_e = SelectOp(
        in_b,
        Load("x", Var("tid64", "i64"), "f64", readonly_cache=True),
        Const(0.0, "f64"),
        "f64",
    )
    k = KernelFunc(
        name="df64_warp_sum",
        params=(
            BufferParam("x", "f64", readonly=True),
            BufferParam("out", "f64", readonly=False),
            ScalarParam("n", "i64"),
        ),
        workgroup_size=(width, 1, 1),
        grid_dims=(Const(1, "i64"), Const(1, "i64"), Const(1, "i64")),
        body=(
            tid,
            tid64,
            Let("v", "f64", val_e),
            DeclVar("acc", "f64", Const(0.0, "f64")),
            WarpReduce("sum", "v", "acc", width=width, dtype="f64"),
            IfStmt(
                cond=BinaryOp("==", Var("tid", "i32"), Const(0, "i32"), "bool"),
                then_body=(Store("out", Const(0, "i64"), Var("acc", "f64")),),
                uniform=False,
            ),
        ),
    )
    verify_kernel(k)
    return k


# ---------------------------------------------------------------------------
# 1. Cross-Platform Dekker df64 Precision, Capability Policy & Launcher Tests
# ---------------------------------------------------------------------------


def test_dekker_df64_catastrophic_cancellation_and_math_cpp_parity(
    tmp_path: Path,
) -> None:
    """dekker_df64 preserves ~48-bit precision where demote_f32 suffers 100% loss."""
    hi, lo = split_f64_to_df64_pair(1.0 + 1.0e-12)
    assert abs((hi + lo) - (1.0 + 1.0e-12)) < 1e-14

    k_ops = _build_df64_precision_kernel()
    k_red = _build_df64_warp_sum_kernel(width=32)
    mod = LowIrModule(kernels=(k_ops, k_red))

    df64_cpu_caps = replace(CPU_CPP_CAPABILITIES, fp64_policy="dekker_df64")
    art = compile_low_ir_for_target(mod, "cpp", capabilities=df64_cpu_caps)
    assert "double" not in art.source
    assert art.legalization_reports[0].fp64_dekker_lowered > 0
    assert art.legalization_reports[1].fp64_dekker_lowered > 0
    assert art.legalization_reports[1].warp_reduces_lowered == 1

    lib = _compile_cpp_shared_lib(art.source, tmp_path, "df64_precision_cpp")

    # 1) Catastrophic cancellation (1e7 + 1e-6) - 1e7 + FMA/div/sqrt parity.
    a64 = np.array(
        [1.0e7, 1.0e6, -5.0e6, 3.141592653589793, 123456.789012345], dtype=np.float64
    )
    b64 = np.array(
        [1.0e-6, 2.5e-7, 7.5e-6, 1.234567890123456e-5, -4.321e-6], dtype=np.float64
    )
    scale64 = 0.371234567890123
    scale_hi, scale_lo = split_f64_to_df64_pair(scale64)

    # Confirm plain f32 completely loses the small term on index 0.
    a32 = a64[:1].astype(np.float32)
    b32 = b64[:1].astype(np.float32)
    f32_cancel = (a32 + b32) - a32
    assert float(f32_cancel[0]) == 0.0

    a_df = _f64_to_df64_array(a64)
    b_df = _f64_to_df64_array(b64)
    out_cancel_df = np.zeros(a64.size * 2, dtype=np.float32)
    out_math_df = np.zeros(a64.size * 2, dtype=np.float32)

    fn_ops = lib.df64_precision_ops
    fn_ops.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_float,
    ]
    fn_ops.restype = None
    fn_ops(
        a_df.ctypes.data,
        b_df.ctypes.data,
        out_cancel_df.ctypes.data,
        out_math_df.ctypes.data,
        ctypes.c_int64(a64.size),
        ctypes.c_float(scale_hi),
        ctypes.c_float(scale_lo),
    )

    got_cancel = _df64_array_to_f64(out_cancel_df)
    got_math = _df64_array_to_f64(out_math_df)
    exp_math = np.sqrt(np.abs((a64 * scale64 + b64) / (b64 + 3.0)))

    # On (1e7 + 1e-6) - 1e7, plain f32 yields 0.0 (100% loss), while dekker_df64
    # preserves b64 across the 43-bit gap with ~48-bit total dynamic range.
    np.testing.assert_allclose(got_cancel, b64, rtol=1e-6, atol=1e-14)
    np.testing.assert_allclose(got_math, exp_math, rtol=1e-12, atol=1e-14)

    # 2) Dekker f64 WarpReduce sum with extreme cancellation across lanes.
    vals64 = np.zeros(32, dtype=np.float64)
    vals64[0] = 1.0e7
    vals64[1:31] = 1.0e-6
    vals64[31] = -1.0e7
    vals_df = _f64_to_df64_array(vals64)
    out_sum_df = np.zeros(2, dtype=np.float32)

    fn_red = lib.df64_warp_sum
    fn_red.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn_red.restype = None
    fn_red(vals_df.ctypes.data, out_sum_df.ctypes.data, ctypes.c_int64(32))

    got_sum = _df64_array_to_f64(out_sum_df)[0]
    # Plain f32 WarpReduce loses all thirty 1e-6 terms to 0.0; dekker_df64
    # preserves 30e-6 down to ~7e-13 absolute error across the 1e7 cancellation.
    np.testing.assert_allclose(got_sum, 30.0e-6, rtol=1e-6, atol=1e-12)


def test_dekker_df64_metal_wgsl_codegen_and_atomic_free_csr_policy() -> None:
    """Metal/WebGPU df64 presets, unified_memory flags, and CSR atomic-free policy."""
    assert APPLE_M3_CAPABILITIES.unified_memory is True
    assert APPLE_M3_DF64_CAPABILITIES.unified_memory is True
    assert APPLE_M3_DF64_CAPABILITIES.effective_fp64_policy() == "dekker_df64"
    assert CPU_CPP_CAPABILITIES.unified_memory is True
    assert CUDA_SM80_CAPABILITIES.unified_memory is False
    assert AMD_MI300X_CAPABILITIES.unified_memory is False
    assert WEBGPU_DF64_CAPABILITIES.effective_fp64_policy() == "dekker_df64"

    # Capability-driven atomic-free CSR policy: Metal, WebGPU, and RDNA3 prefer CSR for f64.
    assert prefers_destination_centric_csr(APPLE_M3_CAPABILITIES, "f64") is True
    assert prefers_destination_centric_csr(APPLE_M3_CAPABILITIES, "f32") is False
    assert prefers_destination_centric_csr(WEBGPU_CAPABILITIES, "f64") is True
    assert prefers_destination_centric_csr(WEBGPU_CAPABILITIES, "f32") is True
    assert prefers_destination_centric_csr(AMD_RDNA3_CAPABILITIES, "f64") is True
    assert prefers_destination_centric_csr(CUDA_SM80_CAPABILITIES, "f64") is False
    assert prefers_destination_centric_csr(AMD_MI300X_CAPABILITIES, "f64") is False

    # Invalid capability combination rejected early.
    with pytest.raises(ValueError, match="requires supports_fp64=True"):
        TargetCapabilities(supports_fp64=False, fp64_policy="native")

    # Both Metal and WGSL cleanly compile an f64 kernel under dekker_df64.
    k = _build_df64_precision_kernel()
    mod = LowIrModule(kernels=(k,))
    metal_art = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_DF64_CAPABILITIES
    )
    assert metal_art.legalization_reports[0].fp64_dekker_lowered > 0
    assert "double" not in metal_art.source
    assert "float scale_hi;" in metal_art.source
    assert "float scale_lo;" in metal_art.source
    assert "fma(" in metal_art.source

    wgsl_art = compile_low_ir_for_target(
        mod, "wgsl", capabilities=WEBGPU_DF64_CAPABILITIES
    )
    assert wgsl_art.legalization_reports[0].fp64_dekker_lowered > 0
    assert "scale_hi: f32," in wgsl_art.source
    assert "scale_lo: f32," in wgsl_art.source

    # AtomicAdd on f64 under dekker_df64 raises an actionable error pointing to CSR.
    k_atomic = KernelFunc(
        name="bad_f64_atomic",
        params=(BufferParam("out", "f64", readonly=False),),
        body=(AtomicAdd("out", Const(0, "i64"), Const(1.0, "f64")),),
    )
    verify_kernel(k_atomic)
    with pytest.raises(LowIrVerificationError, match="destination-centric CSR"):
        lower_fp64_to_dekker_df64(k_atomic)


def test_emit_metal_host_launcher_unified_memory_structure() -> None:
    """emit_metal_host_launcher emits clean Unified Memory ObjC++ wrappers."""
    k = _build_df64_precision_kernel()
    leg_k, _ = legalize_kernel_for_capabilities(k, APPLE_M3_DF64_CAPABILITIES)
    mod = LowIrModule(kernels=(leg_k,))

    backend = MetalTargetBackend(APPLE_M3_DF64_CAPABILITIES)
    mm_src = backend.emit_host_launcher(mod)
    assert "#import <Metal/Metal.h>" in mm_src
    assert "MTLCreateSystemDefaultDevice()" in mm_src
    assert "MTLResourceStorageModeShared" in mm_src
    assert "newBufferWithBytesNoCopy" in mm_src
    assert "kGcMetalFastMath = false;" in mm_src
    assert "MTLMathModeSafe" in mm_src
    assert "df64_precision_ops_metal_launch(" in mm_src
    assert 'extern "C" int gc_metal_is_available(void)' in mm_src
    assert 'extern "C" const char* gc_metal_device_name(void)' in mm_src

    # Fast-math defaults to true for standard f32 Metal backend.
    mm_fast = emit_metal_host_launcher(mod, fast_math=True)
    assert "kGcMetalFastMath = true;" in mm_fast


# ---------------------------------------------------------------------------
# 2. Real Apple Silicon Tests (xcrun metal AOT + Live Metal GPU Execution)
# ---------------------------------------------------------------------------


def _build_tensor_program_with_erf() -> tuple[Program, dict[str, dict[int, str]]]:
    n_sp = IndexSpace("N", "batch", 8)
    d_in = IndexSpace("D_in", "component", 8)
    d_out = IndexSpace("D_out", "component", 4)
    i = Index("i", n_sp)
    j = Index("j", d_in)
    o = Index("o", d_out)

    x = input_tensor("x", TensorSpec((i, j), "float32", role="input"))
    w = input_tensor("w", TensorSpec((j, o), "float32", role="input"))
    b = input_tensor("b", TensorSpec((o,), "float32", role="input"))
    z = add(einsum("ij,jo->io", x, w), broadcast(b, (i, o), (1,)))
    h = add(tanh(z), erf(z))
    y = reduce_sum(multiply(h, erfc(h)), (1,))
    return Program(outputs={"y": y}), {"x": {0: "N"}}


def _compile_metal_launcher_dylib(
    mm_source: str, tmp_path: Path, stem: str
) -> ctypes.CDLL:
    """Compile an Objective-C++ Metal host launcher into a macOS .dylib."""
    clangxx = shutil.which("clang++")
    if clangxx is None:
        pytest.skip("clang++ unavailable on macOS")
    assert clangxx is not None
    src_path = tmp_path / f"{stem}.mm"
    lib_path = tmp_path / f"lib{stem}.dylib"
    src_path.write_text(mm_source, encoding="utf-8")
    proc = subprocess.run(
        [
            clangxx,
            "-ObjC++",
            "-std=c++17",
            "-fobjc-arc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(src_path),
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(lib_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"clang++ -ObjC++ failed:\n{proc.stderr}\n{mm_source}"
    return ctypes.CDLL(str(lib_path))


def _bind_metal_launch_fn(lib: ctypes.CDLL, kernel_name: str) -> typing.Any:
    fn = getattr(lib, f"{kernel_name}_metal_launch")
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    fn.restype = ctypes.c_int
    return fn


def _call_metal_launch(
    fn: typing.Any,
    buf_ptrs: list[int],
    buf_nbytes: list[int],
    params_obj: ctypes.Structure | ctypes._SimpleCData | None,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
) -> None:
    n = len(buf_ptrs)
    ptrs_arr = (ctypes.c_void_p * n)(*buf_ptrs)
    sizes_arr = (ctypes.c_uint64 * n)(*buf_nbytes)
    if params_obj is None:
        params_ptr = ctypes.c_void_p(0)
        params_sz = 0
    else:
        params_ptr = ctypes.cast(ctypes.byref(params_obj), ctypes.c_void_p)
        params_sz = ctypes.sizeof(params_obj)
    rc = fn(
        ptrs_arr,
        sizes_arr,
        params_ptr,
        ctypes.c_uint64(params_sz),
        ctypes.c_uint32(grid[0]),
        ctypes.c_uint32(grid[1]),
        ctypes.c_uint32(grid[2]),
        ctypes.c_uint32(block[0]),
        ctypes.c_uint32(block[1]),
        ctypes.c_uint32(block[2]),
    )
    assert rc == 0, f"Metal kernel launch failed with rc={rc}"


@pytest.mark.skipif(
    sys.platform != "darwin", reason="Apple Metal toolchain requires macOS"
)
def test_macos_xcrun_metal_aot_metallib_compilation(tmp_path: Path) -> None:
    """Real Apple xcrun metal + metallib AOT compiles every low_ir Metal workload."""
    probe = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"xcrun metal compiler unavailable: {probe.stderr.strip()}")

    # 1) Lowered TensorIR program with erf/erfc + GEMM + reduce.
    prog, dyn = _build_tensor_program_with_erf()
    lowered = lower_tensor_program(prog, dynamic_axes=dyn, symbol_order=("N",))
    art_tensor = compile_low_ir_for_target(lowered.module, "metal")
    mlib_tensor = compile_metal_source_to_metallib(
        art_tensor.source, tmp_path / "tensor_prog.metallib", fast_math=True
    )
    assert mlib_tensor.is_file() and mlib_tensor.stat().st_size > 0

    # 2) Tiled GEMM + CSR edge aggregate + TileMMA + WarpReduce (f32).
    k_gemm = build_tiled_gemm_kernel(
        "metal_tiled_gemm",
        "f32",
        n_val=16,
        k_val=16,
        schedule=GemmSchedule(bm=16, bn=16, bk=8, tm=2, tn=2, smem_pad=1),
    )
    k_csr = build_csr_edge_aggregate_kernel(
        "metal_csr_agg", "f32", feature_dim=8, scale_by_edge_weight=True
    )
    k_mma = build_tile_mma_kernel(
        "metal_tile_mma",
        TileMmaSpec("A", "B", "C", MMA_METAL_SIMDGROUP_F32),
        use_native_mma_hint=True,
    )
    art_f32 = compile_low_ir_for_target(
        LowIrModule(kernels=(k_gemm, k_csr, k_mma)), "metal"
    )
    mlib_f32 = compile_metal_source_to_metallib(
        art_f32.source, tmp_path / "f32_kernels.metallib", fast_math=True
    )
    assert mlib_f32.is_file() and mlib_f32.stat().st_size > 0

    # 3) Dekker df64 FP64 kernels (compiled with -fno-fast-math).
    k_df_ops = _build_df64_precision_kernel()
    k_df_csr = build_csr_edge_aggregate_kernel(
        "metal_csr_df64", "f64", feature_dim=4, scale_by_edge_weight=True
    )
    art_df64 = compile_low_ir_for_target(
        LowIrModule(kernels=(k_df_ops, k_df_csr)),
        "metal",
        capabilities=APPLE_M3_DF64_CAPABILITIES,
    )
    mlib_df64 = compile_metal_source_to_metallib(
        art_df64.source, tmp_path / "df64_kernels.metallib", fast_math=False
    )
    assert mlib_df64.is_file() and mlib_df64.stat().st_size > 0


@pytest.mark.skipif(
    sys.platform != "darwin", reason="Apple Metal execution requires macOS"
)
def test_macos_metal_gpu_live_execution_parity(tmp_path: Path) -> None:
    """Compile Objective-C++ Unified Memory launcher & run kernels on real Apple GPU."""
    # --- Part A: Fast-math FP32 workloads (Tiled GEMM, atomic-free CSR, simd_sum) ---
    sched = GemmSchedule(bm=16, bn=16, bk=8, tm=2, tn=2, smem_pad=1)
    k_gemm = build_tiled_gemm_kernel(
        "metal_tiled_gemm", "f32", n_val=16, k_val=16, schedule=sched
    )
    k_csr = build_csr_edge_aggregate_kernel(
        "metal_csr_agg", "f32", feature_dim=4, scale_by_edge_weight=True
    )
    # 32-lane simd_sum kernel
    tid = Let("tid", "i32", IntrinsicIdx("thread_id", 0, "i32"))
    tid64 = Let("tid64", "i64", CastOp(Var("tid", "i32"), "i64"))
    k_simd = KernelFunc(
        name="metal_simd_sum",
        params=(
            BufferParam("x", "f32", readonly=True),
            BufferParam("out", "f32", readonly=False),
        ),
        workgroup_size=(32, 1, 1),
        grid_dims=(Const(1, "i64"), Const(1, "i64"), Const(1, "i64")),
        body=(
            tid,
            tid64,
            Let("v", "f32", Load("x", Var("tid64", "i64"), "f32", readonly_cache=True)),
            DeclVar("s", "f32", Const(0.0, "f32")),
            WarpReduce("sum", "v", "s", width=32, dtype="f32"),
            IfStmt(
                cond=BinaryOp("==", Var("tid", "i32"), Const(0, "i32"), "bool"),
                then_body=(Store("out", Const(0, "i64"), Var("s", "f32")),),
                uniform=False,
            ),
        ),
    )
    verify_kernel(k_simd)

    f32_mod = LowIrModule(kernels=(k_gemm, k_csr, k_simd))
    f32_art = compile_low_ir_for_target(f32_mod, "metal")
    mm_f32 = emit_metal_host_launcher(
        f32_mod, fast_math=True, embed_msl_source=f32_art.source
    )
    lib_f32 = _compile_metal_launcher_dylib(mm_f32, tmp_path, "metal_f32_live")

    lib_f32.gc_metal_is_available.restype = ctypes.c_int
    lib_f32.gc_metal_device_name.restype = ctypes.c_char_p
    if lib_f32.gc_metal_is_available() == 0:
        pytest.skip(
            "MTLCreateSystemDefaultDevice() unavailable in this macOS environment"
        )
    dev_name = lib_f32.gc_metal_device_name().decode("utf-8", errors="replace")
    assert len(dev_name) > 0

    rng = np.random.default_rng(2027)

    # 1) Tiled GEMM on Apple GPU (M=23, N=16, K=16)
    m_val = 23
    a = np.ascontiguousarray(rng.normal(size=(m_val, 16)), dtype=np.float32)
    b = np.ascontiguousarray(rng.normal(size=(16, 16)), dtype=np.float32)
    c = np.zeros((m_val, 16), dtype=np.float32)
    fn_gemm = _bind_metal_launch_fn(lib_f32, "metal_tiled_gemm")
    _call_metal_launch(
        fn_gemm,
        [c.ctypes.data, a.ctypes.data, b.ctypes.data],
        [c.nbytes, a.nbytes, b.nbytes],
        ctypes.c_int64(m_val),
        grid=(1, (m_val + 15) // 16, 1),
        block=(8, 8, 1),
    )
    np.testing.assert_allclose(c, a @ b, rtol=1e-4, atol=1e-4)

    # 2) Atomic-free destination-centric CSR edge aggregation on Apple GPU
    n_nodes, n_src, feat_dim = 6, 8, 4
    row_ptr = np.array([0, 2, 3, 6, 6, 9, 11], dtype=np.int64)
    src_idx = np.array([0, 3, 2, 1, 4, 7, 0, 5, 6, 2, 3], dtype=np.int64)
    src_feat = np.ascontiguousarray(
        rng.normal(size=(n_src, feat_dim)), dtype=np.float32
    )
    edge_w = np.ascontiguousarray(rng.normal(size=(src_idx.size,)), dtype=np.float32)
    csr_out = np.zeros((n_nodes, feat_dim), dtype=np.float32)

    fn_csr = _bind_metal_launch_fn(lib_f32, "metal_csr_agg")
    block_sz = k_csr.workgroup_size[0]
    grid_x = (n_nodes * feat_dim + block_sz - 1) // block_sz
    _call_metal_launch(
        fn_csr,
        [
            csr_out.ctypes.data,
            src_feat.ctypes.data,
            row_ptr.ctypes.data,
            src_idx.ctypes.data,
            edge_w.ctypes.data,
        ],
        [
            csr_out.nbytes,
            src_feat.nbytes,
            row_ptr.nbytes,
            src_idx.nbytes,
            edge_w.nbytes,
        ],
        ctypes.c_int64(n_nodes),
        grid=(grid_x, 1, 1),
        block=(block_sz, 1, 1),
    )
    expected_csr = np.zeros((n_nodes, feat_dim), dtype=np.float32)
    for dst in range(n_nodes):
        for e in range(int(row_ptr[dst]), int(row_ptr[dst + 1])):
            expected_csr[dst] += src_feat[int(src_idx[e])] * edge_w[e]
    np.testing.assert_allclose(csr_out, expected_csr, rtol=1e-5, atol=1e-5)

    # 3) simd_sum WarpReduce on Apple GPU (also tests page-aligned zero-copy Shared buffer!)
    page_sz = mmap.PAGESIZE
    mm_x = mmap.mmap(-1, page_sz)
    mm_out = mmap.mmap(-1, page_sz)
    try:
        x_aligned = np.frombuffer(mm_x, dtype=np.float32, count=32)
        out_aligned = np.frombuffer(mm_out, dtype=np.float32, count=1)
        x_aligned[:] = rng.normal(size=32).astype(np.float32)
        out_aligned[:] = 0.0
        fn_simd = _bind_metal_launch_fn(lib_f32, "metal_simd_sum")
        _call_metal_launch(
            fn_simd,
            [x_aligned.ctypes.data, out_aligned.ctypes.data],
            [page_sz, page_sz],
            None,
            grid=(1, 1, 1),
            block=(32, 1, 1),
        )
        np.testing.assert_allclose(
            float(out_aligned[0]), float(np.sum(x_aligned)), rtol=1e-5, atol=1e-5
        )
    finally:
        del x_aligned, out_aligned
        mm_x.close()
        mm_out.close()

    # --- Part B: Dekker df64 (~48-bit FP64) live execution on Apple GPU ---
    k_df = _build_df64_precision_kernel()
    df_leg_k, _ = legalize_kernel_for_capabilities(k_df, APPLE_M3_DF64_CAPABILITIES)
    df_mod = LowIrModule(kernels=(df_leg_k,))
    mm_df64 = emit_metal_host_launcher(df_mod, fast_math=False)
    lib_df64 = _compile_metal_launcher_dylib(mm_df64, tmp_path, "metal_df64_live")

    class Df64Params(ctypes.Structure):
        _fields_ = [
            ("n", ctypes.c_int64),
            ("scale_hi", ctypes.c_float),
            ("scale_lo", ctypes.c_float),
        ]

    a64 = np.array([1.0e7, 1.0e6, -5.0e6, 3.141592653589793], dtype=np.float64)
    b64 = np.array([1.0e-6, 2.5e-7, 7.5e-6, 1.234567890123456e-5], dtype=np.float64)
    scale64 = 0.371234567890123
    scale_hi, scale_lo = split_f64_to_df64_pair(scale64)

    a_df = _f64_to_df64_array(a64)
    b_df = _f64_to_df64_array(b64)
    out_cancel_df = np.zeros(a64.size * 2, dtype=np.float32)
    out_math_df = np.zeros(a64.size * 2, dtype=np.float32)

    fn_df = _bind_metal_launch_fn(lib_df64, "df64_precision_ops")
    _call_metal_launch(
        fn_df,
        [
            a_df.ctypes.data,
            b_df.ctypes.data,
            out_cancel_df.ctypes.data,
            out_math_df.ctypes.data,
        ],
        [a_df.nbytes, b_df.nbytes, out_cancel_df.nbytes, out_math_df.nbytes],
        Df64Params(a64.size, scale_hi, scale_lo),
        grid=(1, 1, 1),
        block=(32, 1, 1),
    )

    got_cancel = _df64_array_to_f64(out_cancel_df)
    got_math = _df64_array_to_f64(out_math_df)
    exp_math = np.sqrt(np.abs((a64 * scale64 + b64) / (b64 + 3.0)))

    # On (1e7 + 1e-6) - 1e7, plain f32 yields 0.0 (100% loss), while dekker_df64
    # preserves b64 across the 43-bit gap with ~48-bit total dynamic range.
    np.testing.assert_allclose(got_cancel, b64, rtol=1e-6, atol=1e-14)
    np.testing.assert_allclose(got_math, exp_math, rtol=1e-12, atol=1e-14)
