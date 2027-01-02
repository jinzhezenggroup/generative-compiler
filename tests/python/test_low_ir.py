"""Unit, optimization, multi-target codegen, CPU execution, and CUDA GPU tests for ``low_ir``."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.low_ir import (
    Assign,
    Barrier,
    BinaryOp,
    BufferParam,
    Const,
    DeclVar,
    FmaOp,
    ForLoop,
    IfStmt,
    KernelFunc,
    Let,
    Load,
    LowIrVerificationError,
    ScalarParam,
    SharedBuffer,
    Store,
    Var,
    VectorLoad,
    WarpReduce,
    emit_cpp_kernel,
    emit_cuda_kernel,
    emit_wgsl_kernel,
    estimate_grid_elements,
    lower_tensor_program,
    optimize_kernel,
    simplify_expr,
    verify_kernel,
)
from generative_compiler.tensor.interpreter import execute
from generative_compiler.tensor.ir import (
    add,
    broadcast,
    einsum,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    runtime_indexed_select,
    tanh,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

if TYPE_CHECKING:
    from pathlib import Path


def test_verifier_catches_readonly_write_and_divergent_barrier() -> None:
    """Verifier rejects writes to readonly buffers and barriers inside non-uniform branches."""
    bad_ro = KernelFunc(
        name="bad_ro",
        params=(BufferParam("x", "f32", readonly=True),),
        body=(Store("x", Const(0, "i64"), Const(1.0, "f32")),),
    )
    with pytest.raises(LowIrVerificationError, match="readonly buffer"):
        verify_kernel(bad_ro)

    bad_bar = KernelFunc(
        name="bad_bar",
        params=(ScalarParam("n", "i64"),),
        body=(
            IfStmt(
                cond=BinaryOp("<", Var("n", "i64"), Const(10, "i64"), "bool"),
                then_body=(Barrier("block_sync"),),
                uniform=False,
            ),
        ),
    )
    with pytest.raises(LowIrVerificationError, match="non-uniform branch"):
        verify_kernel(bad_bar)

    # Uniform branch barrier is allowed.
    ok_bar = KernelFunc(
        name="ok_bar",
        params=(ScalarParam("n", "i64"),),
        shared_buffers=(SharedBuffer("sm", "f32", 64),),
        body=(
            IfStmt(
                cond=BinaryOp(">", Var("n", "i64"), Const(0, "i64"), "bool"),
                then_body=(Barrier("block_sync"),),
                uniform=True,
            ),
        ),
    )
    stats = verify_kernel(ok_bar, max_shared_bytes=1024)
    assert stats.shared_bytes == 256
    assert stats.num_barriers == 1

    with pytest.raises(LowIrVerificationError, match="exceeds budget"):
        verify_kernel(ok_bar, max_shared_bytes=128)

    bad_vec = KernelFunc(
        name="bad_vec",
        params=(BufferParam("x", "f32", readonly=True),),
        body=(Let("v", "f32", VectorLoad("x", Const(0, "i64"), "f32", lanes=3)),),
    )
    with pytest.raises(LowIrVerificationError, match="lanes must be 2 or 4"):
        verify_kernel(bad_vec)

    bad_warp = KernelFunc(
        name="bad_warp",
        params=(),
        body=(
            DeclVar("acc", "f32", Const(0.0, "f32")),
            WarpReduce("sum", "acc", "acc", width=6, dtype="f32"),
        ),
    )
    with pytest.raises(LowIrVerificationError, match="invalid WarpReduce width"):
        verify_kernel(bad_warp)


def test_optimization_passes_fma_licm_cse_dce() -> None:
    """Composable low_ir passes contract FMA, hoist invariants, deduplicate CSE, and fold DCE."""
    a = Var("a", "f32")
    b = Var("b", "f32")
    c = Var("c", "f32")
    expr = BinaryOp(
        "+",
        BinaryOp("*", BinaryOp("*", a, Const(1.0, "f32"), "f32"), b, "f32"),
        BinaryOp("+", c, Const(0.0, "f32"), "f32"),
        "f32",
    )
    simp = simplify_expr(expr)
    assert simp == FmaOp(a, b, c, "f32")

    k = KernelFunc(
        name="opt_demo",
        params=(
            BufferParam("out", "f32", readonly=False),
            BufferParam("x", "f32", readonly=True),
            ScalarParam("n", "i64"),
            ScalarParam("scale", "f32"),
        ),
        body=(
            DeclVar("acc", "f32", Const(0.0, "f32")),
            ForLoop(
                var="i",
                start=Const(0, "i64"),
                stop=Var("n", "i64"),
                body=(
                    # Loop-invariant binding: should be hoisted out of ForLoop.
                    Let(
                        "s2",
                        "f32",
                        BinaryOp("*", Var("scale", "f32"), Const(2.0, "f32"), "f32"),
                    ),
                    # Duplicate expression: should be eliminated by CSE.
                    Let(
                        "v1",
                        "f32",
                        Load("x", Var("i", "i64"), "f32", readonly_cache=True),
                    ),
                    Let(
                        "v2",
                        "f32",
                        Load("x", Var("i", "i64"), "f32", readonly_cache=True),
                    ),
                    # Dead binding: should be eliminated by DCE.
                    Let(
                        "unused",
                        "f32",
                        BinaryOp("+", Var("v1", "f32"), Const(9.0, "f32"), "f32"),
                    ),
                    # Constant false branch: should be folded away.
                    IfStmt(
                        cond=Const(False, "bool"),
                        then_body=(Store("out", Const(0, "i64"), Const(99.0, "f32")),),
                    ),
                    Assign(
                        "acc",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("v2", "f32"), Var("s2", "f32"), "f32"),
                            Var("acc", "f32"),
                            "f32",
                        ),
                    ),
                ),
            ),
            Store("out", Const(0, "i64"), Var("acc", "f32")),
        ),
    )
    verify_kernel(k)
    opt_k, rep = optimize_kernel(k)
    verify_kernel(opt_k)
    assert rep.fmas_contracted >= 1
    assert rep.hoisted_lets >= 1
    assert rep.cse_eliminated >= 1
    assert rep.dce_eliminated >= 2

    cuda_src = emit_cuda_kernel(opt_k)
    cpp_src = emit_cpp_kernel(opt_k)
    wgsl_src = emit_wgsl_kernel(opt_k)
    assert "fmaf(" in cuda_src
    assert "std::fma(" in cpp_src
    assert "fma(" in wgsl_src
    assert "unused" not in cuda_src
    assert "99.0" not in cuda_src
    # s2 hoisted before the for loop.
    assert cuda_src.index("s2 =") < cuda_src.index("for (int64_t i")


def _build_dynamic_fusion_and_reduction_program(
    dtype: str = "float32",
) -> tuple[Program, dict[str, dict[int, str]]]:
    """Build a representative dynamic (N, D) -> fused pointwise + reduce_sum + einsum program."""
    n_sp = IndexSpace("N", "batch", 5)
    d_sp = IndexSpace("D", "component", 4)
    m_sp = IndexSpace("M", "auxiliary", 3)
    i = Index("i", n_sp)
    j = Index("j", d_sp)
    k = Index("k", m_sp)

    x = input_tensor("x", TensorSpec((i, j), dtype, role="input"))
    w = input_tensor("w", TensorSpec((j, k), dtype, role="input"))
    b = input_tensor("b", TensorSpec((k,), dtype, role="input"))

    # Fused pointwise activation -> matmul -> broadcast bias -> row reduction.
    h = tanh(add(multiply(x, x), x, coefficients=(Fraction(1, 2), Fraction(1))))
    proj = einsum("ij,jk->ik", h, w)
    biased = add(proj, broadcast(b, (i, k), (1,)))
    act = add(biased, multiply(biased, biased))
    row_sum = reduce_sum(act, (1,))
    prog = Program(outputs={"row_sum": row_sum, "biased": biased})
    return prog, {"x": {0: "N"}}


def test_lower_tensor_program_multi_target_cpu_execution_parity(tmp_path: Path) -> None:
    """Lower TensorIR -> low_ir -> compile & execute C++17 on CPU across dynamic shapes."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    for dtype, np_dt, c_ptr_t, rtol in (
        ("float32", np.float32, ctypes.POINTER(ctypes.c_float), 1e-5),
        ("float64", np.float64, ctypes.POINTER(ctypes.c_double), 1e-12),
    ):
        prog, dyn = _build_dynamic_fusion_and_reduction_program(dtype)
        lowered = lower_tensor_program(prog, dynamic_axes=dyn, symbol_order=("N",))
        cpp_src = lowered.emit_cpp(enable_openmp=False)
        wgsl_shaders = lowered.emit_wgsl()
        cuda_src = lowered.emit_cuda(emit_launch_wrappers=True)

        assert len(wgsl_shaders) == len(lowered.calls)
        for wgsl in wgsl_shaders.values():
            assert "@compute @workgroup_size(" in wgsl
        assert "__global__" in cuda_src

        cpp_file = tmp_path / f"lowir_{dtype}.cpp"
        so_file = tmp_path / f"liblowir_{dtype}.so"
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

        rng = np.random.default_rng(42)
        for n_val in (3, 19, 65):
            x_arr = rng.normal(0.0, 0.3, size=(n_val, 4)).astype(np_dt)
            w_arr = rng.normal(0.0, 0.3, size=(4, 3)).astype(np_dt)
            b_arr = rng.normal(0.0, 0.2, size=(3,)).astype(np_dt)

            # Allocate buffers matching lowered.buffers.
            bufs: dict[str, np.ndarray] = {"x": x_arr, "w": w_arr, "b": b_arr}
            sym_vals = {"N": n_val}
            for bs in lowered.buffers:
                if bs.name in bufs:
                    continue
                dyn_by_ax = dict(bs.dynamic_axes)
                shape = tuple(
                    sym_vals[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
                    for ax, ext in enumerate(bs.shape)
                )
                bufs[bs.name] = np.zeros(shape, dtype=np_dt)

            for call in lowered.calls:
                fn = getattr(lib, call.kernel_name)
                fn.argtypes = [
                    *(c_ptr_t for _ in call.buffer_args),
                    *(ctypes.c_int64 for _ in call.scalar_args),
                ]
                fn.restype = None
                args = [
                    *(bufs[bn].ctypes.data_as(c_ptr_t) for bn in call.buffer_args),
                    *(ctypes.c_int64(sym_vals[sn]) for sn in call.scalar_args),
                ]
                fn(*args)
                assert estimate_grid_elements(call, sym_vals) > 0

            # Compare against NumPy oracle matching the exact TensorIR equations.
            h_ref = np.tanh(0.5 * x_arr * x_arr + x_arr)
            biased_ref = h_ref @ w_arr + b_arr[None, :]
            act_ref = biased_ref + biased_ref * biased_ref
            row_sum_ref = np.sum(act_ref, axis=1)

            np.testing.assert_allclose(bufs["biased"], biased_ref, rtol=rtol, atol=rtol)
            np.testing.assert_allclose(
                bufs["row_sum"], row_sum_ref, rtol=rtol, atol=rtol
            )

        # Also cross-check trace-shape N=5 against TensorIR interpreter directly.
        x5 = rng.normal(0.0, 0.3, size=(5, 4)).astype(np_dt)
        w5 = rng.normal(0.0, 0.3, size=(4, 3)).astype(np_dt)
        b5 = rng.normal(0.0, 0.2, size=(3,)).astype(np_dt)
        ref = execute(prog, {"x": x5, "w": w5, "b": b5}).outputs
        bufs5: dict[str, np.ndarray] = {"x": x5, "w": w5, "b": b5}
        for bs in lowered.buffers:
            if bs.name not in bufs5:
                bufs5[bs.name] = np.zeros(bs.shape, dtype=np_dt)
        for call in lowered.calls:
            fn = getattr(lib, call.kernel_name)
            fn(
                *(bufs5[bn].ctypes.data_as(c_ptr_t) for bn in call.buffer_args),
                *(ctypes.c_int64(5) for _ in call.scalar_args),
            )
        for out_k in ("biased", "row_sum"):
            np.testing.assert_allclose(bufs5[out_k], ref[out_k], rtol=rtol, atol=rtol)


def test_lower_tensor_program_select_and_exp_cpu_parity(tmp_path: Path) -> None:
    """Verify ``runtime_indexed_select`` + transcendental ``exp`` lowering via ``low_ir``."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    t_sp = IndexSpace("T", "atom", 6)
    e_sp = IndexSpace("E", "pair", 4)
    c_sp = IndexSpace("C", "component", 3)
    e_idx = Index("e", e_sp)
    table = input_tensor(
        "table",
        TensorSpec((Index("t", t_sp), Index("c", c_sp)), "float32", role="input"),
    )
    idx = input_tensor("idx", TensorSpec((e_idx,), "int64", role="input"))
    gathered = runtime_indexed_select(table, ((0, idx),), e_idx)
    out = exp(gathered)
    prog = Program(outputs={"out": out})

    lowered = lower_tensor_program(
        prog, dynamic_axes={"idx": {0: "E"}}, symbol_order=("E",)
    )
    cpp_file = tmp_path / "take_exp.cpp"
    so_file = tmp_path / "libtake_exp.so"
    cpp_file.write_text(lowered.emit_cpp(enable_openmp=False), encoding="utf-8")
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

    rng = np.random.default_rng(7)
    tbl = rng.normal(0.0, 0.4, size=(6, 3)).astype(np.float32)
    idx_arr = np.array([0, 5, 2, 1, 4, 3, 2, 0, 5], dtype=np.int64)
    out_arr = np.zeros((len(idx_arr), 3), dtype=np.float32)
    ws = np.zeros((len(idx_arr), 3), dtype=np.float32)
    bufs: dict[str, np.ndarray] = {"table": tbl, "idx": idx_arr, "out": out_arr}
    for bs in lowered.buffers:
        if bs.name not in bufs:
            bufs[bs.name] = ws

    ptr_map = {
        "f32": ctypes.POINTER(ctypes.c_float),
        "i64": ctypes.POINTER(ctypes.c_int64),
    }
    dtype_by_name = {bs.name: bs.dtype for bs in lowered.buffers}
    for call in lowered.calls:
        fn = getattr(lib, call.kernel_name)
        fn.argtypes = [
            *(ptr_map[dtype_by_name[bn]] for bn in call.buffer_args),
            *(ctypes.c_int64 for _ in call.scalar_args),
        ]
        fn.restype = None
        fn(
            *(
                bufs[bn].ctypes.data_as(ptr_map[dtype_by_name[bn]])
                for bn in call.buffer_args
            ),
            *(ctypes.c_int64(len(idx_arr)) for _ in call.scalar_args),
        )
    np.testing.assert_allclose(bufs["out"], np.exp(tbl[idx_arr]), rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
def test_lower_tensor_program_cuda_gpu_execution_parity(tmp_path: Path) -> None:
    """Compile low_ir-emitted CUDA kernels with nvcc and verify real GPU execution parity."""
    from generative_compiler.tensor.native_jit import _find_nvcc

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")

    cuda_rt_helpers = """
extern "C" int _gc_lowir_device_count() {
  int cnt = 0;
  return (cudaGetDeviceCount(&cnt) == cudaSuccess) ? cnt : 0;
}
extern "C" void* _gc_lowir_malloc(int64_t nbytes) {
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, static_cast<size_t>(nbytes > 0 ? nbytes : 1)) != cudaSuccess) {
    return nullptr;
  }
  return ptr;
}
extern "C" void _gc_lowir_free(void* ptr) {
  if (ptr) cudaFree(ptr);
}
extern "C" int _gc_lowir_h2d(void* dst, const void* src, int64_t nbytes) {
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyHostToDevice));
}
extern "C" int _gc_lowir_d2h(void* dst, const void* src, int64_t nbytes) {
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyDeviceToHost));
}
"""

    for dtype, np_dt, rtol in (
        ("float32", np.float32, 1e-5),
        ("float64", np.float64, 1e-12),
    ):
        prog, dyn = _build_dynamic_fusion_and_reduction_program(dtype)
        lowered = lower_tensor_program(prog, dynamic_axes=dyn, symbol_order=("N",))
        cu_src = lowered.emit_cuda(emit_launch_wrappers=True) + "\n" + cuda_rt_helpers
        cu_file = tmp_path / f"lowir_gpu_{dtype}.cu"
        so_file = tmp_path / f"liblowir_gpu_{dtype}.so"
        cu_file.write_text(cu_src, encoding="utf-8")

        subprocess.run(
            [
                nvcc,
                "-O3",
                "-gencode=arch=compute_80,code=compute_80",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(cu_file),
                "-o",
                str(so_file),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_file))
        lib._gc_lowir_device_count.restype = ctypes.c_int
        if lib._gc_lowir_device_count() < 1:
            pytest.skip("no visible CUDA GPU device")

        lib._gc_lowir_malloc.argtypes = [ctypes.c_int64]
        lib._gc_lowir_malloc.restype = ctypes.c_void_p
        lib._gc_lowir_free.argtypes = [ctypes.c_void_p]
        lib._gc_lowir_free.restype = None
        lib._gc_lowir_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib._gc_lowir_h2d.restype = ctypes.c_int
        lib._gc_lowir_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib._gc_lowir_d2h.restype = ctypes.c_int

        rng = np.random.default_rng(123)
        for n_val in (3, 37, 257):
            x_arr = np.ascontiguousarray(
                rng.normal(0.0, 0.3, size=(n_val, 4)), dtype=np_dt
            )
            w_arr = np.ascontiguousarray(rng.normal(0.0, 0.3, size=(4, 3)), dtype=np_dt)
            b_arr = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(3,)), dtype=np_dt)
            host_bufs: dict[str, np.ndarray] = {"x": x_arr, "w": w_arr, "b": b_arr}
            sym_vals = {"N": n_val}
            for bs in lowered.buffers:
                if bs.name not in host_bufs:
                    dyn_by_ax = dict(bs.dynamic_axes)
                    shape = tuple(
                        sym_vals[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
                        for ax, ext in enumerate(bs.shape)
                    )
                    host_bufs[bs.name] = np.zeros(shape, dtype=np_dt)

            dev_ptrs: dict[str, int] = {}
            try:
                for name, arr in host_bufs.items():
                    ptr = lib._gc_lowir_malloc(arr.nbytes)
                    assert ptr, f"cudaMalloc failed for {name}"
                    dev_ptrs[name] = ptr
                    if name in ("x", "w", "b"):
                        rc = lib._gc_lowir_h2d(ptr, arr.ctypes.data, arr.nbytes)
                        assert rc == 0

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
                    assert rc == 0, f"CUDA kernel {call.kernel_name} failed: {rc}"

                for out_name in ("biased", "row_sum"):
                    arr = host_bufs[out_name]
                    rc = lib._gc_lowir_d2h(
                        arr.ctypes.data, dev_ptrs[out_name], arr.nbytes
                    )
                    assert rc == 0
            finally:
                for ptr in dev_ptrs.values():
                    lib._gc_lowir_free(ptr)

            h_ref = np.tanh(0.5 * x_arr * x_arr + x_arr)
            biased_ref = h_ref @ w_arr + b_arr[None, :]
            act_ref = biased_ref + biased_ref * biased_ref
            row_sum_ref = np.sum(act_ref, axis=1)

            np.testing.assert_allclose(
                host_bufs["biased"], biased_ref, rtol=rtol, atol=rtol
            )
            np.testing.assert_allclose(
                host_bufs["row_sum"], row_sum_ref, rtol=rtol, atol=rtol
            )
