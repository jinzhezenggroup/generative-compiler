"""Tests for Track 1 legacy kernel migration, full TensorIR ``low_ir`` op lowering,
and ``backends.fused_loop`` ``low_ir`` migration (CPU C++17 + real CUDA GPU parity).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from generative_compiler.backends.fused_loop import (
    BufferBinding,
    CounterRngSpec,
    LoopStageSpec,
    ReductionSpec,
    ScalarBinding,
    can_lower_fused_loop_to_low_ir,
    compile_fused_loop_bundle,
    emit_fused_loop_source,
    fuse_loop_stages,
    lower_fused_loop_to_low_ir,
)
from generative_compiler.low_ir import (
    LowIrModule,
    build_batched_axis_reduction_kernel,
    build_cubic_spline_1d_kernel,
    build_segmented_gather_scatter_kernel,
    build_tiled_transpose_kernel,
    emit_cpp_module,
    emit_cuda_module,
    emit_wgsl_kernel,
    estimate_grid_elements,
    lower_tensor_program,
    supports_low_ir_lowering,
    verify_kernel,
)
from generative_compiler.tensor.interpreter import execute
from generative_compiler.tensor.ir import (
    Node,
    add,
    atan2,
    broadcast,
    cast,
    compare,
    concat,
    constant,
    cos,
    cubic_spline_1d,
    divide,
    erf,
    erfc,
    exp,
    expm1,
    floor,
    gather,
    indexed_gather,
    input_tensor,
    log,
    log1p,
    logical_and,
    logical_not,
    logical_or,
    multiply,
    power,
    round_nearest,
    runtime_indexed_max,
    runtime_segment_broadcast,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    sin,
    sqrt,
    stop_gradient,
    tanh,
    where,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

_CUDA_RT_HELPERS = """
extern "C" int _gc_mig_device_count() {
  int cnt = 0;
  return (cudaGetDeviceCount(&cnt) == cudaSuccess) ? cnt : 0;
}
extern "C" void* _gc_mig_malloc(int64_t nbytes) {
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, static_cast<size_t>(nbytes > 0 ? nbytes : 1)) != cudaSuccess) {
    return nullptr;
  }
  return ptr;
}
extern "C" void _gc_mig_free(void* ptr) {
  if (ptr) cudaFree(ptr);
}
extern "C" int _gc_mig_memset(void* ptr, int val, int64_t nbytes) {
  return static_cast<int>(cudaMemset(ptr, val, static_cast<size_t>(nbytes)));
}
extern "C" int _gc_mig_h2d(void* dst, const void* src, int64_t nbytes) {
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyHostToDevice));
}
extern "C" int _gc_mig_d2h(void* dst, const void* src, int64_t nbytes) {
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyDeviceToHost));
}
"""


def _compile_cpp_so(tmp_path: Path, stem: str, cpp_src: str) -> ctypes.CDLL:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    cpp_file = tmp_path / f"{stem}.cpp"
    so_file = tmp_path / f"lib{stem}.so"
    cpp_file.write_text(cpp_src, encoding="utf-8")
    proc = subprocess.run(
        [
            gxx,
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-shared",
            "-fPIC",
            str(cpp_file),
            "-o",
            str(so_file),
            "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"g++ failed:\n{proc.stderr}\n{cpp_src}"
    return ctypes.CDLL(str(so_file))


def _load_cudart_fast() -> ctypes.CDLL | None:
    candidates: list[str] = []
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    candidates.extend(
        [
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-12.4/lib64/libcudart.so",
        ]
    )
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cudaGetDeviceCount.restype = ctypes.c_int
        return lib
    return None


def _require_nvcc_and_gpu() -> str:
    """Return ``nvcc`` path or cleanly ``pytest.skip`` when CUDA GPU/nvcc is absent."""
    from generative_compiler.tensor.native_jit import _find_nvcc

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")
    cudart = _load_cudart_fast()
    if cudart is not None:
        cnt = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(cnt))
        if rc != 0 or cnt.value < 1:
            pytest.skip("no visible CUDA GPU device")
    return nvcc


def _compile_cuda_so(tmp_path: Path, stem: str, cu_src: str, nvcc: str) -> ctypes.CDLL:
    cu_file = tmp_path / f"{stem}.cu"
    so_file = tmp_path / f"lib{stem}.so"
    cu_file.write_text(cu_src + "\n" + _CUDA_RT_HELPERS, encoding="utf-8")
    proc = subprocess.run(
        [
            nvcc,
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_80,code=compute_80",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(cu_file),
            "-o",
            str(so_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"nvcc failed:\n{proc.stderr}\n{cu_src}"
    lib = ctypes.CDLL(str(so_file))
    lib._gc_mig_device_count.restype = ctypes.c_int
    if lib._gc_mig_device_count() < 1:
        pytest.skip("no visible CUDA GPU device")
    lib._gc_mig_malloc.argtypes = [ctypes.c_int64]
    lib._gc_mig_malloc.restype = ctypes.c_void_p
    lib._gc_mig_free.argtypes = [ctypes.c_void_p]
    lib._gc_mig_free.restype = None
    lib._gc_mig_memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int64]
    lib._gc_mig_memset.restype = ctypes.c_int
    lib._gc_mig_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib._gc_mig_h2d.restype = ctypes.c_int
    lib._gc_mig_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib._gc_mig_d2h.restype = ctypes.c_int
    return lib


_CTYPES_PTR_MAP: dict[str, Any] = {
    "f32": ctypes.POINTER(ctypes.c_float),
    "f64": ctypes.POINTER(ctypes.c_double),
    "i32": ctypes.POINTER(ctypes.c_int32),
    "i64": ctypes.POINTER(ctypes.c_int64),
    "u32": ctypes.POINTER(ctypes.c_uint32),
    "u64": ctypes.POINTER(ctypes.c_uint64),
    "bool": ctypes.POINTER(ctypes.c_bool),
}

_NP_DTYPE_MAP: dict[str, Any] = {
    "f32": np.float32,
    "f64": np.float64,
    "i32": np.int32,
    "i64": np.int64,
    "u32": np.uint32,
    "u64": np.uint64,
    "bool": np.bool_,
}


def _populate_static_constant(
    dtype: str, values: tuple[Any, ...], shape: tuple[int, ...]
) -> np.ndarray:
    np_dt = _NP_DTYPE_MAP[dtype]
    if dtype == "bool":
        arr = np.array([bool(v) for v in values], dtype=np_dt)
    elif dtype in ("i32", "i64", "u32", "u64"):
        arr = np.array([int(v) for v in values], dtype=np_dt)
    else:
        arr = np.array(
            [float(Fraction(*v)) if isinstance(v, tuple) else float(v) for v in values],
            dtype=np_dt,
        )
    return np.ascontiguousarray(arr.reshape(shape))


def _run_lowered_program_cpu(
    tmp_path: Path,
    stem: str,
    prog: Program,
    inputs: dict[str, np.ndarray],
    *,
    dynamic_axes: dict[str, dict[int, str]] | None = None,
    symbol_order: tuple[str, ...] = (),
    index_target_symbols: dict[str, str] | None = None,
    sym_vals: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Lower ``prog`` to ``low_ir``, verify CUDA/CPU/WGSL emission, compile C++17, and execute."""
    assert supports_low_ir_lowering(prog)
    lowered = lower_tensor_program(
        prog,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
    )
    # Verify all three backends emit cleanly without errors.
    cuda_src = lowered.emit_cuda(emit_launch_wrappers=True)
    cpp_src = lowered.emit_cpp(enable_openmp=False)
    wgsl_map = lowered.emit_wgsl()
    assert "__global__" in cuda_src
    assert len(wgsl_map) == len(lowered.calls)
    for wgsl in wgsl_map.values():
        assert "@compute @workgroup_size(" in wgsl

    lib = _compile_cpp_so(tmp_path, stem, cpp_src)
    svals = sym_vals or {}
    bufs: dict[str, np.ndarray] = {
        k: np.ascontiguousarray(v) for k, v in inputs.items()
    }
    for bs in lowered.buffers:
        if bs.name in bufs:
            continue
        if bs.name in lowered.static_constants:
            cdt, cvals = lowered.static_constants[bs.name]
            bufs[bs.name] = _populate_static_constant(cdt, cvals, bs.shape)
            continue
        dyn_by_ax = dict(bs.dynamic_axes)
        shape = tuple(
            svals[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
            for ax, ext in enumerate(bs.shape)
        )
        bufs[bs.name] = np.zeros(shape, dtype=_NP_DTYPE_MAP[bs.dtype])

    dt_by_name = {bs.name: bs.dtype for bs in lowered.buffers}
    for call in lowered.calls:
        fn = getattr(lib, call.kernel_name)
        fn.argtypes = [
            *(_CTYPES_PTR_MAP[dt_by_name[bn]] for bn in call.buffer_args),
            *(ctypes.c_int64 for _ in call.scalar_args),
        ]
        fn.restype = None
        fn(
            *(
                bufs[bn].ctypes.data_as(_CTYPES_PTR_MAP[dt_by_name[bn]])
                for bn in call.buffer_args
            ),
            *(ctypes.c_int64(svals[sn]) for sn in call.scalar_args),
        )
        assert estimate_grid_elements(call, svals) >= 0

    return {
        out_name: bufs[buf_name]
        for out_name, buf_name in lowered.output_aliases.items()
    }


# ---------------------------------------------------------------------------
# 1. Pure-AST Legacy Kernel Builders: Structural, NumPy-free & CPU Parity
# ---------------------------------------------------------------------------


def test_legacy_kernels_pure_ast_multi_target_and_numpy_free() -> None:
    """All 4 legacy kernel builders produce zero-RawStmt ASTs, emit CUDA/C++/WGSL, and need no NumPy."""
    k_tr = build_tiled_transpose_kernel(
        "tr_f32", "f32", cols_val=37, tile_dim=16, smem_pad=1
    )
    k_red = build_batched_axis_reduction_kernel(
        "red_sum", "f32", reduce_dim=13, inner_dim=19, op="sum", block_size=128
    )
    k_spl = build_cubic_spline_1d_kernel(
        "spl_f32", "f32", channels=4, n_knots=8, grid_min=-1.0, grid_inv_h=2.0
    )
    k_gat = build_segmented_gather_scatter_kernel(
        "seg_gat", "f32", kind="gather", feature_dim=8
    )
    k_sca = build_segmented_gather_scatter_kernel(
        "seg_sca", "f32", kind="scatter_add", feature_dim=8
    )
    k_bcast = build_segmented_gather_scatter_kernel(
        "seg_bcast", "f32", kind="segment_broadcast", feature_dim=8
    )

    for k in (k_tr, k_red, k_spl, k_gat, k_sca, k_bcast):
        stats = verify_kernel(k)
        assert stats.num_raw_stmts == 0
        wgsl = emit_wgsl_kernel(k)
        assert "@compute @workgroup_size(" in wgsl

    assert "__shared__" in emit_cuda_module(LowIrModule((k_tr,)))
    assert "__syncthreads();" in emit_cuda_module(LowIrModule((k_tr,)))
    assert "fmaf(" in emit_cuda_module(LowIrModule((k_spl,)))
    assert "atomicAdd(" in emit_cuda_module(LowIrModule((k_sca,)))

    # Pure stdlib / zero NumPy import check.
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from generative_compiler.low_ir import (\n"
        "    build_tiled_transpose_kernel,\n"
        "    build_batched_axis_reduction_kernel,\n"
        "    build_cubic_spline_1d_kernel,\n"
        "    build_segmented_gather_scatter_kernel,\n"
        "    emit_cuda_kernel, emit_cpp_kernel, emit_wgsl_kernel,\n"
        ")\n"
        "k = build_tiled_transpose_kernel('t', 'f32', cols_val=19)\n"
        "assert emit_cuda_kernel(k) and emit_cpp_kernel(k) and emit_wgsl_kernel(k)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env={"PYTHONPATH": str(repo_root / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_legacy_tiled_transpose_cpu_parity_non_multiple(tmp_path: Path) -> None:
    """Compiled C++17 parity for ``build_tiled_transpose_kernel`` across non-multiple shapes."""
    for dtype, np_dt, c_ptr in (
        ("f32", np.float32, ctypes.POINTER(ctypes.c_float)),
        ("f64", np.float64, ctypes.POINTER(ctypes.c_double)),
    ):
        cols = 37
        k = build_tiled_transpose_kernel(
            f"tiled_tr_{dtype}",
            dtype,
            rows_sym="M",
            cols_val=cols,
            tile_dim=16,
            smem_pad=1,
        )
        lib = _compile_cpp_so(
            tmp_path,
            f"tiled_tr_{dtype}",
            emit_cpp_module(LowIrModule((k,)), enable_openmp=False),
        )
        fn = getattr(lib, k.name)
        fn.argtypes = [c_ptr, c_ptr, ctypes.c_int64]
        fn.restype = None

        rng = np.random.default_rng(101)
        for m_val in (1, 15, 16, 17, 53):
            x = np.ascontiguousarray(rng.normal(size=(m_val, cols)), dtype=np_dt)
            out = np.zeros((cols, m_val), dtype=np_dt)
            fn(
                out.ctypes.data_as(c_ptr),
                x.ctypes.data_as(c_ptr),
                ctypes.c_int64(m_val),
            )
            np.testing.assert_array_equal(out, x.T)


def test_legacy_batched_axis_reduction_cpu_parity(tmp_path: Path) -> None:
    """Compiled C++17 parity for ``build_batched_axis_reduction_kernel`` (sum/max/min)."""
    reduce_dim = 13
    inner_dim = 19
    kernels = []
    for dtype in ("f32", "f64"):
        for op in ("sum", "max", "min"):
            kernels.append(
                build_batched_axis_reduction_kernel(
                    f"batched_{op}_{dtype}",
                    dtype,
                    outer_sym="N",
                    reduce_dim=reduce_dim,
                    inner_dim=inner_dim,
                    op=op,
                    block_size=128,
                )
            )
    lib = _compile_cpp_so(
        tmp_path,
        "batched_red",
        emit_cpp_module(LowIrModule(tuple(kernels)), enable_openmp=False),
    )
    rng = np.random.default_rng(202)
    for dtype, np_dt, c_ptr, rtol in (
        ("f32", np.float32, ctypes.POINTER(ctypes.c_float), 1e-5),
        ("f64", np.float64, ctypes.POINTER(ctypes.c_double), 1e-12),
    ):
        for outer in (1, 7, 33):
            x = np.ascontiguousarray(
                rng.normal(size=(outer, reduce_dim, inner_dim)), dtype=np_dt
            )
            for op, np_fn in (("sum", np.sum), ("max", np.max), ("min", np.min)):
                fn = getattr(lib, f"batched_{op}_{dtype}")
                fn.argtypes = [c_ptr, c_ptr, ctypes.c_int64]
                fn.restype = None
                out = np.zeros((outer, inner_dim), dtype=np_dt)
                fn(
                    out.ctypes.data_as(c_ptr),
                    x.ctypes.data_as(c_ptr),
                    ctypes.c_int64(outer),
                )
                ref = np_fn(x, axis=1)
                np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol)


def test_legacy_cubic_spline_1d_cpu_parity(tmp_path: Path) -> None:
    """Compiled C++17 parity for ``build_cubic_spline_1d_kernel`` (FP32 & FP64, clamped)."""
    channels = 5
    n_knots = 8
    grid_min = -1.5
    grid_inv_h = 2.0
    kernels = [
        build_cubic_spline_1d_kernel(
            f"spline_{dtype}",
            dtype,
            n_sym="N",
            channels=channels,
            n_knots=n_knots,
            grid_min=grid_min,
            grid_inv_h=grid_inv_h,
            block_size=128,
        )
        for dtype in ("f32", "f64")
    ]
    lib = _compile_cpp_so(
        tmp_path,
        "legacy_spline",
        emit_cpp_module(LowIrModule(tuple(kernels)), enable_openmp=False),
    )
    rng = np.random.default_rng(303)
    for dtype, np_dt, c_ptr, rtol in (
        ("f32", np.float32, ctypes.POINTER(ctypes.c_float), 1e-5),
        ("f64", np.float64, ctypes.POINTER(ctypes.c_double), 1e-12),
    ):
        # Include out-of-range low, exact knots, interior, and out-of-range high queries.
        x = np.ascontiguousarray(
            np.concatenate(
                [
                    np.array([-5.0, -1.5, -1.0, 0.0, 2.5, 4.0], dtype=np_dt),
                    rng.uniform(-2.0, 3.5, size=51).astype(np_dt),
                ]
            )
        )
        coeffs = np.ascontiguousarray(
            rng.normal(0.0, 0.5, size=(n_knots, channels, 4)), dtype=np_dt
        )
        out = np.zeros((len(x), channels), dtype=np_dt)
        fn = getattr(lib, f"spline_{dtype}")
        fn.argtypes = [c_ptr, c_ptr, c_ptr, ctypes.c_int64]
        fn.restype = None
        fn(
            out.ctypes.data_as(c_ptr),
            x.ctypes.data_as(c_ptr),
            coeffs.ctypes.data_as(c_ptr),
            ctypes.c_int64(len(x)),
        )

        # Reference Horner evaluation.
        u_raw = (x.astype(np.float64) - grid_min) * grid_inv_h
        u = np.clip(u_raw, 0.0, float(n_knots))
        k_idx = np.minimum(np.floor(u).astype(np.int64), n_knots - 1)
        dt = (u - k_idx).astype(np_dt)[:, None]
        c = coeffs[k_idx]
        ref = ((c[:, :, 3] * dt + c[:, :, 2]) * dt + c[:, :, 1]) * dt + c[:, :, 0]
        np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol)


def test_legacy_segmented_gather_scatter_cpu_parity(tmp_path: Path) -> None:
    """Compiled C++17 parity for ``build_segmented_gather_scatter_kernel`` (all 3 kinds)."""
    fdim = 6
    kernels = [
        build_segmented_gather_scatter_kernel(
            f"seg_{kind}_{dtype}",
            dtype,
            kind=kind,
            n_elems_sym="E",
            feature_dim=fdim,
            block_size=128,
        )
        for dtype in ("f32", "f64")
        for kind in ("gather", "scatter_add", "segment_broadcast")
    ]
    lib = _compile_cpp_so(
        tmp_path,
        "legacy_seg",
        emit_cpp_module(LowIrModule(tuple(kernels)), enable_openmp=False),
    )
    rng = np.random.default_rng(404)
    n_nodes = 11
    n_elems = 39
    idx = np.ascontiguousarray(rng.integers(0, n_nodes, size=n_elems, dtype=np.int64))
    i64_ptr = ctypes.POINTER(ctypes.c_int64)

    for dtype, np_dt, c_ptr, rtol in (
        ("f32", np.float32, ctypes.POINTER(ctypes.c_float), 1e-5),
        ("f64", np.float64, ctypes.POINTER(ctypes.c_double), 1e-12),
    ):
        table = np.ascontiguousarray(rng.normal(size=(n_nodes, fdim)), dtype=np_dt)
        src = np.ascontiguousarray(rng.normal(size=(n_elems, fdim)), dtype=np_dt)

        # gather
        out_g = np.zeros((n_elems, fdim), dtype=np_dt)
        fn_g = getattr(lib, f"seg_gather_{dtype}")
        fn_g.argtypes = [c_ptr, c_ptr, i64_ptr, ctypes.c_int64]
        fn_g(
            out_g.ctypes.data_as(c_ptr),
            table.ctypes.data_as(c_ptr),
            idx.ctypes.data_as(i64_ptr),
            ctypes.c_int64(n_elems),
        )
        np.testing.assert_array_equal(out_g, table[idx])

        # segment_broadcast
        out_b = np.zeros((n_elems, fdim), dtype=np_dt)
        fn_b = getattr(lib, f"seg_segment_broadcast_{dtype}")
        fn_b.argtypes = [c_ptr, c_ptr, i64_ptr, ctypes.c_int64]
        fn_b(
            out_b.ctypes.data_as(c_ptr),
            table.ctypes.data_as(c_ptr),
            idx.ctypes.data_as(i64_ptr),
            ctypes.c_int64(n_elems),
        )
        np.testing.assert_array_equal(out_b, table[idx])

        # scatter_add
        out_s = np.zeros((n_nodes, fdim), dtype=np_dt)
        fn_s = getattr(lib, f"seg_scatter_add_{dtype}")
        fn_s.argtypes = [c_ptr, c_ptr, i64_ptr, ctypes.c_int64]
        fn_s(
            out_s.ctypes.data_as(c_ptr),
            src.ctypes.data_as(c_ptr),
            idx.ctypes.data_as(i64_ptr),
            ctypes.c_int64(n_elems),
        )
        ref_s = np.zeros((n_nodes, fdim), dtype=np_dt)
        np.add.at(ref_s, idx, src)
        np.testing.assert_allclose(out_s, ref_s, rtol=rtol, atol=rtol)


# ---------------------------------------------------------------------------
# 2. Full TensorIR Op Coverage in lower_tensor_program (CPU Parity + Multi-Target)
# ---------------------------------------------------------------------------


def _arr_idx(name: str, size: int) -> Index:
    """Create a generic anonymous-extent TensorIR index compatible with ``where`` / ``concat``."""
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def test_lower_tensor_program_pointwise_math_logic_cast_bilinear_cpu_parity(
    tmp_path: Path,
) -> None:
    """Verify divide, power, cast, floor, round_nearest, compare, logical, where, atan2,
    scaled_bilinear, stop_gradient, and all transcendentals lower cleanly to CUDA/C++/WGSL.
    """
    i = _arr_idx("i", 12)
    x = input_tensor("x", TensorSpec((i,), "float64", role="input"))
    y = input_tensor("y", TensorSpec((i,), "float64", role="input"))
    pos = input_tensor("pos", TensorSpec((i,), "float64", role="input"))

    # Comparisons + logical ops + where
    s_const_f64 = TensorSpec((), "float64", role="constant")
    half_vec = broadcast(constant(Fraction(1, 2), s_const_f64), (i,), ())
    zero_vec = broadcast(constant(Fraction(0), s_const_f64), (i,), ())
    one_vec = broadcast(constant(Fraction(1), s_const_f64), (i,), ())
    c_lt = compare("less", x, y)
    c_ge = compare("greater_equal", pos, half_vec)
    c_ne = compare("not_equal", y, zero_vec)
    mask = logical_or(logical_and(c_lt, c_ge), logical_not(c_ne))
    selected = where(mask, divide(x, pos), atan2(y, x))

    # Power variants + cast + floor + round_nearest + stop_gradient + scaled_bilinear
    p_comb = add(
        power(pos, 2),
        power(pos, 3),
        power(pos, Fraction(1, 2)),
        power(pos, Fraction(-1, 2)),
        power(pos, Fraction(3, 2)),
        power(pos, -1),
        power(pos, Fraction(2, 3)),
    )
    cast_rt = cast(cast(add(x, y), "float32"), "float64")
    quant = add(floor(x), round_nearest(y), stop_gradient(x))
    sbil = scaled_bilinear(x, y, pos, x, pos, add(pos, one_vec))

    # All transcendentals: sin, cos, tanh, exp, expm1, log, log1p, sqrt, erf, erfc
    trans = add(
        sin(x),
        cos(y),
        tanh(x),
        exp(x),
        expm1(x),
        log(pos),
        log1p(pos),
        sqrt(pos),
        erf(x),
        erfc(y),
    )

    prog = Program(
        outputs={
            "selected": selected,
            "p_comb": p_comb,
            "cast_rt": cast_rt,
            "quant": quant,
            "sbil": sbil,
            "trans": trans,
        }
    )
    rng = np.random.default_rng(505)
    inputs = {
        "x": rng.uniform(-1.2, 1.2, size=12).astype(np.float64),
        "y": rng.uniform(-1.2, 1.2, size=12).astype(np.float64),
        "pos": rng.uniform(0.3, 2.5, size=12).astype(np.float64),
    }
    ref = execute(prog, inputs).outputs
    got = _run_lowered_program_cpu(
        tmp_path,
        "pointwise_full",
        prog,
        inputs,
        dynamic_axes={"x": {0: "N"}, "y": {0: "N"}, "pos": {0: "N"}},
        symbol_order=("N",),
        sym_vals={"N": 12},
    )
    for key in ref:
        np.testing.assert_allclose(
            got[key], ref[key], rtol=1e-11, atol=1e-11, err_msg=f"mismatch on {key}"
        )


def test_lower_tensor_program_structural_indexing_and_spline_cpu_parity(
    tmp_path: Path,
) -> None:
    """Verify concat, gather, indexed_gather, scatter_add, segment_sum,
    runtime_segment_broadcast, runtime_indexed_max, and cubic_spline_1d on CPU vs interpreter.
    """
    g_sp = IndexSpace("G", "auxiliary", 4)
    g_off_sp = IndexSpace("GO", "auxiliary", 5)
    e_sp = IndexSpace("E", "pair", 9)
    t_sp = IndexSpace("T", "atom", 4)
    m_sp = IndexSpace("M", "component", 6)
    w_sp = IndexSpace("W", "component", 3)
    k4_sp = IndexSpace("K4", "component", 4)

    b_i = _arr_idx("b", 5)
    c1_i = _arr_idx("c1", 3)
    c2_i = _arr_idx("c2", 4)
    c_cat_i = _arr_idx("cc", 7)
    g_i = Index("g", g_sp)
    e_i = Index("e", e_sp)
    t_i = Index("t", t_sp)

    a_in = input_tensor("a", TensorSpec((b_i, c1_i), "float64", role="input"))
    b_in = input_tensor("b", TensorSpec((b_i, c2_i), "float64", role="input"))
    seg_vals = input_tensor(
        "seg_vals", TensorSpec((g_i, c1_i), "float64", role="input")
    )
    offsets = input_tensor(
        "offsets", TensorSpec((Index("go", g_off_sp),), "int64", role="input")
    )
    init_max = input_tensor(
        "init_max", TensorSpec((t_i, c1_i), "float64", role="input")
    )
    src_max = input_tensor("src_max", TensorSpec((e_i, c1_i), "float64", role="input"))
    dst_idx = input_tensor("dst_idx", TensorSpec((e_i,), "int64", role="input"))
    xq = input_tensor("xq", TensorSpec((b_i,), "float64", role="input"))
    coeffs = input_tensor(
        "coeffs",
        TensorSpec(
            (Index("m", m_sp), Index("w", w_sp), Index("k4", k4_sp)),
            "float64",
            role="input",
        ),
    )

    cat_out = concat((a_in, b_in), axis=1, index=c_cat_i)
    gat_out = gather(cat_out, axis=1, positions=(6, 0, 3, 2, 0))
    igat_out = indexed_gather(
        cat_out,
        axis=1,
        positions=(5, 1, 4, 2),
        index=Index("ig", IndexSpace("IG", "component", 4)),
    )
    scat_out = scatter_add(
        igat_out,
        axis=1,
        positions=(0, 2, 0, 1),
        index=Index("sc", IndexSpace("SC", "component", 3)),
    )
    ssum_out = segment_sum(
        cat_out,
        axis=1,
        offsets=(0, 2, 2, 5, 7),
        index=Index("ss", IndexSpace("SS", "component", 4)),
    )
    rsb_out = runtime_segment_broadcast(seg_vals, offsets, axis=0, index=e_i)
    rmax_out = runtime_indexed_max(init_max, src_max, ((0, dst_idx),))
    spl0_out = cubic_spline_1d(xq, coeffs, Fraction(-1, 2), Fraction(2, 1), deriv=0)
    spl1_out = cubic_spline_1d(xq, coeffs, Fraction(-1, 2), Fraction(2, 1), deriv=1)
    spl2_out = cubic_spline_1d(xq, coeffs, Fraction(-1, 2), Fraction(2, 1), deriv=2)
    spl3_out = cubic_spline_1d(xq, coeffs, Fraction(-1, 2), Fraction(2, 1), deriv=3)

    prog = Program(
        outputs={
            "cat": cat_out,
            "gat": gat_out,
            "igat": igat_out,
            "scat": scat_out,
            "ssum": ssum_out,
            "rsb": rsb_out,
            "rmax": rmax_out,
            "spl0": spl0_out,
            "spl1": spl1_out,
            "spl2": spl2_out,
            "spl3": spl3_out,
        }
    )

    rng = np.random.default_rng(606)
    # offsets has an empty segment [3, 3) and trailing uncovered element 8 (must be 0.0!).
    offsets_arr = np.array([1, 3, 3, 6, 8], dtype=np.int64)
    dst_idx_arr = np.array(
        [0, 2, 0, 3, 2, 0, 3, 2, 0], dtype=np.int64
    )  # target 1 untouched!
    inputs = {
        "a": rng.normal(size=(5, 3)).astype(np.float64),
        "b": rng.normal(size=(5, 4)).astype(np.float64),
        "seg_vals": rng.normal(size=(4, 3)).astype(np.float64),
        "offsets": offsets_arr,
        "init_max": rng.normal(size=(4, 3)).astype(np.float64),
        "src_max": rng.normal(size=(9, 3)).astype(np.float64),
        "dst_idx": dst_idx_arr,
        "xq": np.array([-2.0, -0.5, 0.35, 2.49, 4.0], dtype=np.float64),
        "coeffs": rng.normal(size=(6, 3, 4)).astype(np.float64),
    }
    ref = execute(prog, inputs).outputs
    got = _run_lowered_program_cpu(tmp_path, "structural_full", prog, inputs)
    for key in ref:
        np.testing.assert_allclose(
            got[key], ref[key], rtol=1e-12, atol=1e-12, err_msg=f"mismatch on {key}"
        )
    # Explicitly verify out-of-range zero-fill in runtime_segment_broadcast.
    np.testing.assert_array_equal(got["rsb"][0], np.zeros(3))
    np.testing.assert_array_equal(got["rsb"][8], np.zeros(3))
    # Explicitly verify untouched row 1 retains init_max.
    np.testing.assert_array_equal(got["rmax"][1], inputs["init_max"][1])


# ---------------------------------------------------------------------------
# 3. backends/fused_loop.py Migration to low_ir
# ---------------------------------------------------------------------------


def _build_eligible_fused_loop_spec() -> Any:
    s_in = TensorSpec((), dtype="float64", role="input")
    s_const = TensorSpec((), dtype="float64", role="constant")

    def _in(name: str) -> Node:
        return input_tensor(name, s_in)

    st1 = LoopStageSpec(
        name="merge_f32",
        program=Program(
            {
                f"y_{c}": add(add(_in(f"y_{c}"), _in(f"a_{c}")), _in(f"b_{c}"))
                for c in range(3)
            }
        ),
        buffers=(
            BufferBinding("a", dtype="float32", components=3, access="readonly"),
            BufferBinding("b", dtype="float32", components=3, access="readonly"),
            BufferBinding("y", dtype="float64", components=3, access="readwrite"),
        ),
    )
    step = multiply(_in("alpha"), _in("w"))
    st2 = LoopStageSpec(
        name="axpy",
        program=Program(
            {
                f"u_{c}": add(_in(f"u_{c}"), multiply(step, _in(f"y_{c}")))
                for c in range(3)
            }
        ),
        buffers=(
            BufferBinding(
                "w", dtype="float64", components=1, access="readonly", use_ldg=True
            ),
            BufferBinding("y", dtype="float64", components=3, access="readonly"),
            BufferBinding("u", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(ScalarBinding("alpha", dtype="float64"),),
    )
    m_s = multiply(_in("q_scale"), _in("m"))
    u0, u1, u2 = _in("u_0"), _in("u_1"), _in("u_2")
    t0 = multiply(m_s, multiply(u0, u0))
    t1 = multiply(m_s, multiply(u1, u1))
    t2 = multiply(m_s, multiply(u2, u2))
    t3 = multiply(m_s, multiply(u0, u1))
    t4 = multiply(m_s, multiply(u0, u2))
    t5 = multiply(m_s, multiply(u1, u2))
    q_tot = multiply(constant(Fraction(1, 2), s_const), add(t0, t1, t2))
    st3 = LoopStageSpec(
        name="quad_red",
        program=Program(
            {"q_tot": q_tot, "t0": t0, "t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5}
        ),
        buffers=(
            BufferBinding("m", dtype="float64", components=1, access="readonly"),
            BufferBinding("u", dtype="float64", components=3, access="readonly"),
        ),
        scalars=(ScalarBinding("q_scale", dtype="float64"),),
        reductions=(
            ReductionSpec("out_q", kind="sum", input_vars=("q_tot",)),
            ReductionSpec(
                "out_t6", kind="sum", input_vars=("t0", "t1", "t2", "t3", "t4", "t5")
            ),
        ),
    )
    return fuse_loop_stages("fused_3stage", (st1, st2, st3))


def test_fused_loop_low_ir_lowering_and_cpu_parity(tmp_path: Path) -> None:
    """Verify ``lower_fused_loop_to_low_ir`` and ``emit_fused_loop_source(..., use_low_ir=True)``
    match legacy ``emit_fused_loop_source`` on CPU C++17 with zero warnings.
    """
    spec = _build_eligible_fused_loop_spec()
    assert can_lower_fused_loop_to_low_ir(spec)

    mod = lower_fused_loop_to_low_ir(spec, symbol_prefix="fl")
    assert len(mod.kernels) == 1
    stats = verify_kernel(mod.kernels[0])
    assert stats.num_raw_stmts == 0
    assert stats.num_atomics == 7  # 1-scalar + 6-vector sum reductions
    assert "@compute @workgroup_size(" in emit_wgsl_kernel(mod.kernels[0])

    # Ineligible spec (CounterRngSpec) fails closed on use_low_ir=True, falls back on "auto".
    s_in = TensorSpec((), dtype="float64", role="input")
    rng_spec = fuse_loop_stages(
        "with_rng",
        (
            LoopStageSpec(
                name="rng_st",
                program=Program(
                    {"x": add(input_tensor("x", s_in), input_tensor("rng_g0", s_in))}
                ),
                buffers=(
                    BufferBinding(
                        "x", dtype="float64", components=1, access="readwrite"
                    ),
                ),
                rng=CounterRngSpec(num_normals=1),
            ),
        ),
    )
    assert not can_lower_fused_loop_to_low_ir(rng_spec)
    with pytest.raises(ValueError, match="CounterRngSpec"):
        lower_fused_loop_to_low_ir(rng_spec)
    with pytest.raises(ValueError, match="CounterRngSpec"):
        emit_fused_loop_source((rng_spec,), target="cpp", use_low_ir=True)
    auto_src, _ = emit_fused_loop_source(
        (spec, rng_spec), target="cpp", use_low_ir="auto"
    )
    assert "_lowir_kernel" in auto_src
    assert "gc_loop_rng" in auto_src

    if shutil.which("g++") is None:
        pytest.skip("g++ not available")

    legacy_art = compile_fused_loop_bundle(
        (spec,),
        tmp_path / "legacy_cpp",
        target="cpp",
        symbol_prefix="fl_leg",
        use_low_ir=False,
    )
    lowir_art = compile_fused_loop_bundle(
        (spec,),
        tmp_path / "lowir_cpp",
        target="cpp",
        symbol_prefix="fl_li",
        use_low_ir=True,
    )
    leg_lib = ctypes.CDLL(str(legacy_art.so_path))
    li_lib = ctypes.CDLL(str(lowir_art.so_path))

    rng = np.random.default_rng(707)
    n = 257
    a = rng.normal(size=(n, 3)).astype(np.float32)
    b = rng.normal(size=(n, 3)).astype(np.float32)
    y0 = rng.normal(size=(n, 3)).astype(np.float64)
    u0 = rng.normal(size=(n, 3)).astype(np.float64)
    m = rng.uniform(1.0, 12.0, size=n).astype(np.float64)
    w = (1.0 / m).astype(np.float64)
    alpha, q_scale = 0.004, 0.25

    argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    results = []
    for lib_obj, sym_name in (
        (leg_lib, "fl_leg_fused_3stage"),
        (li_lib, "fl_li_fused_3stage"),
    ):
        y = y0.copy()
        u = u0.copy()
        q = np.zeros(1, dtype=np.float64)
        t6 = np.zeros(6, dtype=np.float64)
        fn = getattr(lib_obj, sym_name)
        fn.argtypes = argtypes
        fn.restype = ctypes.c_int
        rc = fn(
            n,
            alpha,
            q_scale,
            a.ctypes.data,
            b.ctypes.data,
            y.ctypes.data,
            w.ctypes.data,
            u.ctypes.data,
            m.ctypes.data,
            q.ctypes.data,
            t6.ctypes.data,
            None,
        )
        assert rc == 0
        results.append((y, u, q, t6))

    (y_leg, u_leg, q_leg, t6_leg), (y_li, u_li, q_li, t6_li) = results
    np.testing.assert_allclose(y_li, y_leg, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(u_li, u_leg, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(q_li, q_leg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t6_li, t6_leg, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Real RTX 5090 CUDA GPU Parity Tests (CI-safe skip when GPU/nvcc absent)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_legacy_kernels_cuda_gpu_parity(tmp_path: Path) -> None:
    """Compile & execute tiled transpose, batched reduction, cubic spline, and
    segmented gather/scatter kernels on a real CUDA GPU.
    """
    nvcc = _require_nvcc_and_gpu()

    cols = 37
    red_dim = 13
    inner_dim = 19
    spl_ch = 5
    spl_knots = 8
    grid_min = -1.5
    grid_inv_h = 2.0
    fdim = 6

    kernels = (
        build_tiled_transpose_kernel(
            "gpu_tr_f32", "f32", rows_sym="M", cols_val=cols, tile_dim=16, smem_pad=1
        ),
        build_tiled_transpose_kernel(
            "gpu_tr_f64", "f64", rows_sym="M", cols_val=cols, tile_dim=16, smem_pad=1
        ),
        build_batched_axis_reduction_kernel(
            "gpu_red_sum_f32",
            "f32",
            outer_sym="N",
            reduce_dim=red_dim,
            inner_dim=inner_dim,
            op="sum",
        ),
        build_batched_axis_reduction_kernel(
            "gpu_red_max_f64",
            "f64",
            outer_sym="N",
            reduce_dim=red_dim,
            inner_dim=inner_dim,
            op="max",
        ),
        build_batched_axis_reduction_kernel(
            "gpu_red_min_f32",
            "f32",
            outer_sym="N",
            reduce_dim=red_dim,
            inner_dim=inner_dim,
            op="min",
        ),
        build_cubic_spline_1d_kernel(
            "gpu_spl_f32",
            "f32",
            n_sym="N",
            channels=spl_ch,
            n_knots=spl_knots,
            grid_min=grid_min,
            grid_inv_h=grid_inv_h,
        ),
        build_cubic_spline_1d_kernel(
            "gpu_spl_f64",
            "f64",
            n_sym="N",
            channels=spl_ch,
            n_knots=spl_knots,
            grid_min=grid_min,
            grid_inv_h=grid_inv_h,
        ),
        build_segmented_gather_scatter_kernel(
            "gpu_scat_f64", "f64", kind="scatter_add", n_elems_sym="E", feature_dim=fdim
        ),
    )
    cu_src = emit_cuda_module(
        LowIrModule(kernels), standalone=True, emit_launch_wrappers=True
    )
    lib = _compile_cuda_so(tmp_path, "legacy_gpu", cu_src, nvcc)

    rng = np.random.default_rng(808)

    def _d_alloc(nbytes: int) -> int:
        p = lib._gc_mig_malloc(nbytes)
        assert p
        return int(p)

    def _d_upload(arr: np.ndarray) -> int:
        a = np.ascontiguousarray(arr)
        p = _d_alloc(a.nbytes)
        assert lib._gc_mig_h2d(ctypes.c_void_p(p), a.ctypes.data, a.nbytes) == 0
        return p

    def _d_download(ptr: int, out: np.ndarray) -> np.ndarray:
        assert lib._gc_mig_d2h(out.ctypes.data, ctypes.c_void_p(ptr), out.nbytes) == 0
        return out

    # 1) Tiled transpose on non-multiple shapes (FP32 & FP64)
    for dt_name, np_dt in (("f32", np.float32), ("f64", np.float64)):
        fn = getattr(lib, f"launch_gpu_tr_{dt_name}")
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = ctypes.c_int
        for m_val in (17, 53):
            x = rng.normal(size=(m_val, cols)).astype(np_dt)
            d_x = _d_upload(x)
            d_out = _d_alloc(x.nbytes)
            try:
                assert (
                    fn(
                        ctypes.c_void_p(d_out),
                        ctypes.c_void_p(d_x),
                        ctypes.c_int64(m_val),
                    )
                    == 0
                )
                got = _d_download(d_out, np.empty((cols, m_val), dtype=np_dt))
                np.testing.assert_array_equal(got, x.T)
            finally:
                lib._gc_mig_free(ctypes.c_void_p(d_x))
                lib._gc_mig_free(ctypes.c_void_p(d_out))

    # 2) Batched axis reductions (sum/max/min)
    for kname, np_dt, np_fn, rtol in (
        ("launch_gpu_red_sum_f32", np.float32, np.sum, 1e-5),
        ("launch_gpu_red_max_f64", np.float64, np.max, 1e-12),
        ("launch_gpu_red_min_f32", np.float32, np.min, 1e-5),
    ):
        fn = getattr(lib, kname)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        fn.restype = ctypes.c_int
        outer = 41
        x = rng.normal(size=(outer, red_dim, inner_dim)).astype(np_dt)
        d_x = _d_upload(x)
        d_out = _d_alloc(outer * inner_dim * np.dtype(np_dt).itemsize)
        try:
            assert (
                fn(ctypes.c_void_p(d_out), ctypes.c_void_p(d_x), ctypes.c_int64(outer))
                == 0
            )
            got = _d_download(d_out, np.empty((outer, inner_dim), dtype=np_dt))
            np.testing.assert_allclose(got, np_fn(x, axis=1), rtol=rtol, atol=rtol)
        finally:
            lib._gc_mig_free(ctypes.c_void_p(d_x))
            lib._gc_mig_free(ctypes.c_void_p(d_out))

    # 3) Cubic spline 1D (FP32 & FP64, clamped boundaries)
    for dt_name, np_dt, rtol in (("f32", np.float32, 1e-5), ("f64", np.float64, 1e-12)):
        fn = getattr(lib, f"launch_gpu_spl_{dt_name}")
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        fn.restype = ctypes.c_int
        x = np.concatenate(
            [
                np.array([-3.0, -1.5, 2.5, 5.0], dtype=np_dt),
                rng.uniform(-2.0, 3.5, size=129).astype(np_dt),
            ]
        )
        coeffs = rng.normal(0.0, 0.5, size=(spl_knots, spl_ch, 4)).astype(np_dt)
        d_x = _d_upload(x)
        d_c = _d_upload(coeffs)
        d_out = _d_alloc(len(x) * spl_ch * np.dtype(np_dt).itemsize)
        try:
            assert (
                fn(
                    ctypes.c_void_p(d_out),
                    ctypes.c_void_p(d_x),
                    ctypes.c_void_p(d_c),
                    ctypes.c_int64(len(x)),
                )
                == 0
            )
            got = _d_download(d_out, np.empty((len(x), spl_ch), dtype=np_dt))
            u = np.clip(
                (x.astype(np.float64) - grid_min) * grid_inv_h, 0.0, float(spl_knots)
            )
            k_idx = np.minimum(np.floor(u).astype(np.int64), spl_knots - 1)
            dt = (u - k_idx).astype(np_dt)[:, None]
            c = coeffs[k_idx]
            ref = ((c[:, :, 3] * dt + c[:, :, 2]) * dt + c[:, :, 1]) * dt + c[:, :, 0]
            np.testing.assert_allclose(got, ref, rtol=rtol, atol=rtol)
        finally:
            lib._gc_mig_free(ctypes.c_void_p(d_x))
            lib._gc_mig_free(ctypes.c_void_p(d_c))
            lib._gc_mig_free(ctypes.c_void_p(d_out))

    # 4) Segmented scatter_add (atomic FP64 on GPU)
    n_nodes, n_elems = 13, 197
    src = rng.normal(size=(n_elems, fdim)).astype(np.float64)
    idx = rng.integers(0, n_nodes, size=n_elems, dtype=np.int64)
    d_src = _d_upload(src)
    d_idx = _d_upload(idx)
    d_out = _d_alloc(n_nodes * fdim * 8)
    try:
        assert lib._gc_mig_memset(ctypes.c_void_p(d_out), 0, n_nodes * fdim * 8) == 0
        fn_sc = lib.launch_gpu_scat_f64
        fn_sc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        fn_sc.restype = ctypes.c_int
        assert (
            fn_sc(
                ctypes.c_void_p(d_out),
                ctypes.c_void_p(d_src),
                ctypes.c_void_p(d_idx),
                ctypes.c_int64(n_elems),
            )
            == 0
        )
        got_s = _d_download(d_out, np.empty((n_nodes, fdim), dtype=np.float64))
        ref_s = np.zeros((n_nodes, fdim), dtype=np.float64)
        np.add.at(ref_s, idx, src)
        np.testing.assert_allclose(got_s, ref_s, rtol=1e-12, atol=1e-12)
    finally:
        lib._gc_mig_free(ctypes.c_void_p(d_src))
        lib._gc_mig_free(ctypes.c_void_p(d_idx))
        lib._gc_mig_free(ctypes.c_void_p(d_out))


@pytest.mark.gpu
def test_lower_tensor_program_concat_where_spline_cuda_gpu_parity(
    tmp_path: Path,
) -> None:
    """Compile & execute ``lower_tensor_program`` with ``concat`` + ``where`` +
    ``compare`` + ``cubic_spline_1d`` on a real CUDA GPU and verify exact parity.
    """
    nvcc = _require_nvcc_and_gpu()

    n_i = _arr_idx("n", 16)
    w_i = _arr_idx("w", 3)
    m_i = _arr_idx("m", 8)
    k4_i = _arr_idx("k4", 4)

    x = input_tensor("x", TensorSpec((n_i,), "float32", role="input"))
    coeffs = input_tensor(
        "coeffs",
        TensorSpec((m_i, w_i, k4_i), "float32", role="input"),
    )
    bias = input_tensor("bias", TensorSpec((n_i, w_i), "float32", role="input"))

    spl = cubic_spline_1d(x, coeffs, Fraction(-1, 1), Fraction(2, 1), deriv=0)
    cond = compare("greater", spl, bias)
    picked = where(cond, spl, bias)
    out = concat((picked, add(spl, bias)), axis=1, index=_arr_idx("w2", 6))
    prog = Program(outputs={"out": out})

    assert supports_low_ir_lowering(prog)
    lowered = lower_tensor_program(
        prog,
        dynamic_axes={"x": {0: "N"}, "bias": {0: "N"}},
        symbol_order=("N",),
    )
    cu_src = lowered.emit_cuda(standalone=True, emit_launch_wrappers=True)
    lib = _compile_cuda_so(tmp_path, "lowir_concat_where_spline_gpu", cu_src, nvcc)

    rng = np.random.default_rng(909)
    n_val = 73
    x_arr = rng.uniform(-1.5, 3.8, size=(n_val,)).astype(np.float32)
    coeffs_arr = rng.normal(0.0, 0.5, size=(8, 3, 4)).astype(np.float32)
    bias_arr = rng.normal(0.0, 0.4, size=(n_val, 3)).astype(np.float32)

    host_bufs: dict[str, np.ndarray] = {
        "x": np.ascontiguousarray(x_arr),
        "coeffs": np.ascontiguousarray(coeffs_arr),
        "bias": np.ascontiguousarray(bias_arr),
    }
    sym_vals = {"N": n_val}
    for bs in lowered.buffers:
        if bs.name in host_bufs:
            continue
        dyn_by_ax = dict(bs.dynamic_axes)
        shape = tuple(
            sym_vals[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
            for ax, ext in enumerate(bs.shape)
        )
        host_bufs[bs.name] = np.zeros(shape, dtype=_NP_DTYPE_MAP[bs.dtype])

    dev_ptrs: dict[str, int] = {}
    try:
        for name, arr in host_bufs.items():
            ptr = lib._gc_mig_malloc(arr.nbytes)
            assert ptr
            dev_ptrs[name] = int(ptr)
            if name in ("x", "coeffs", "bias"):
                assert (
                    lib._gc_mig_h2d(ctypes.c_void_p(ptr), arr.ctypes.data, arr.nbytes)
                    == 0
                )

        for call in lowered.calls:
            fn = getattr(lib, f"launch_{call.kernel_name}")
            fn.argtypes = [
                *(ctypes.c_void_p for _ in call.buffer_args),
                *(ctypes.c_int64 for _ in call.scalar_args),
                ctypes.c_int64,
            ]
            fn.restype = ctypes.c_int
            grid_n = estimate_grid_elements(call, sym_vals)
            rc = fn(
                *(ctypes.c_void_p(dev_ptrs[bn]) for bn in call.buffer_args),
                *(ctypes.c_int64(sym_vals[sn]) for sn in call.scalar_args),
                ctypes.c_int64(grid_n),
            )
            assert rc == 0

        out_arr = host_bufs["out"]
        assert (
            lib._gc_mig_d2h(
                out_arr.ctypes.data, ctypes.c_void_p(dev_ptrs["out"]), out_arr.nbytes
            )
            == 0
        )
    finally:
        for ptr in dev_ptrs.values():
            lib._gc_mig_free(ctypes.c_void_p(ptr))

    # NumPy oracle for dynamic N = 73.
    u = np.clip((x_arr.astype(np.float64) - (-1.0)) * 2.0, 0.0, 8.0)
    k_idx = np.minimum(np.floor(u).astype(np.int64), 7)
    dt = (u - k_idx).astype(np.float32)[:, None]
    c = coeffs_arr[k_idx]
    spl_ref = ((c[:, :, 3] * dt + c[:, :, 2]) * dt + c[:, :, 1]) * dt + c[:, :, 0]
    picked_ref = np.where(spl_ref > bias_arr, spl_ref, bias_arr)
    out_ref = np.concatenate([picked_ref, spl_ref + bias_arr], axis=1)
    np.testing.assert_allclose(host_bufs["out"], out_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_fused_loop_low_ir_cuda_gpu_parity(tmp_path: Path) -> None:
    """Compile ``emit_fused_loop_source(..., use_low_ir=True)`` on real CUDA GPU and match legacy."""
    nvcc = _require_nvcc_and_gpu()
    cudart = _load_cudart_fast()
    if cudart is None:
        pytest.skip("libcudart not available")
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    cudart.cudaMemset.restype = ctypes.c_int
    cudart.cudaDeviceSynchronize.argtypes = []
    cudart.cudaDeviceSynchronize.restype = ctypes.c_int

    spec = _build_eligible_fused_loop_spec()
    leg_art = compile_fused_loop_bundle(
        (spec,),
        tmp_path / "leg_cu",
        target="cuda",
        symbol_prefix="fg_leg",
        cuda_archs=("80-virtual",),
        nvcc=nvcc,
        use_low_ir=False,
    )
    li_art = compile_fused_loop_bundle(
        (spec,),
        tmp_path / "li_cu",
        target="cuda",
        symbol_prefix="fg_li",
        cuda_archs=("80-virtual",),
        nvcc=nvcc,
        use_low_ir=True,
    )
    leg_lib = ctypes.CDLL(str(leg_art.so_path))
    li_lib = ctypes.CDLL(str(li_art.so_path))

    rng = np.random.default_rng(1001)
    n = 513
    a = np.ascontiguousarray(rng.normal(size=(n, 3)), dtype=np.float32)
    b = np.ascontiguousarray(rng.normal(size=(n, 3)), dtype=np.float32)
    y0 = np.ascontiguousarray(rng.normal(size=(n, 3)), dtype=np.float64)
    u0 = np.ascontiguousarray(rng.normal(size=(n, 3)), dtype=np.float64)
    m = np.ascontiguousarray(rng.uniform(1.0, 12.0, size=n), dtype=np.float64)
    w = np.ascontiguousarray(1.0 / m, dtype=np.float64)
    alpha, q_scale = 0.004, 0.25

    def _d_alloc(nbytes: int) -> ctypes.c_void_p:
        p = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(p), nbytes) == 0
        return p

    def _d_upload(arr: np.ndarray) -> ctypes.c_void_p:
        p = _d_alloc(arr.nbytes)
        assert cudart.cudaMemcpy(p, arr.ctypes.data, arr.nbytes, 1) == 0
        return p

    def _d_download(ptr: ctypes.c_void_p, out: np.ndarray) -> np.ndarray:
        assert cudart.cudaMemcpy(out.ctypes.data, ptr, out.nbytes, 2) == 0
        return out

    argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    outs = []
    for lib_obj, sym_name in (
        (leg_lib, "fg_leg_fused_3stage"),
        (li_lib, "fg_li_fused_3stage"),
    ):
        d_a, d_b, d_y = _d_upload(a), _d_upload(b), _d_upload(y0)
        d_w, d_u, d_m = _d_upload(w), _d_upload(u0), _d_upload(m)
        d_q, d_t6 = _d_alloc(8), _d_alloc(48)
        try:
            assert cudart.cudaMemset(d_q, 0, 8) == 0
            assert cudart.cudaMemset(d_t6, 0, 48) == 0
            fn = getattr(lib_obj, sym_name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
            rc = fn(n, alpha, q_scale, d_a, d_b, d_y, d_w, d_u, d_m, d_q, d_t6, None)
            assert rc == 0
            assert cudart.cudaDeviceSynchronize() == 0
            outs.append(
                (
                    _d_download(d_y, np.empty_like(y0)),
                    _d_download(d_u, np.empty_like(u0)),
                    _d_download(d_q, np.empty(1, dtype=np.float64)),
                    _d_download(d_t6, np.empty(6, dtype=np.float64)),
                )
            )
        finally:
            for p in (d_a, d_b, d_y, d_w, d_u, d_m, d_q, d_t6):
                cudart.cudaFree(p)

    (y_leg, u_leg, q_leg, t6_leg), (y_li, u_li, q_li, t6_li) = outs
    np.testing.assert_allclose(y_li, y_leg, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(u_li, u_leg, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(q_li, q_leg, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t6_li, t6_leg, rtol=1e-12, atol=1e-12)
