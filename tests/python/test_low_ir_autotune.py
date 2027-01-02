"""Tests for sparse/CSR & NodeLocal MLP builders, persistent autotuner, and ``use_low_ir='auto'``."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.low_ir import (
    AUTOTUNE_SCHEMA_VERSION,
    AutotuneCache,
    CsrEdgeSchedule,
    GemmSchedule,
    LowIrModule,
    NodeLocalMlpSchedule,
    TargetProfile,
    autotune_gemm_schedule,
    build_csr_edge_aggregate_kernel,
    build_nodelocal_fused_mlp_kernel,
    emit_cpp_module,
    emit_cuda_module,
    emit_wgsl_kernel,
    enumerate_gemm_schedules,
    estimate_grid_elements,
    lower_tensor_program,
    make_autotune_key,
    supports_low_ir_lowering,
    verify_kernel,
)
from generative_compiler.tensor.cpu_resident_emit import CpuResidentBundle
from generative_compiler.tensor.cuda_resident_dynamic_plan import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.ir import (
    cubic_spline_1d,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_segment_sum,
    tanh,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec
from generative_compiler.tensor.webgpu_emit import WebGpuDynamicBundle

if TYPE_CHECKING:
    from generative_compiler.low_ir.ir import ScalarType


_CUDA_RT_HELPERS = """
extern "C" int _gc_at_test_device_count() {
  int cnt = 0;
  return (cudaGetDeviceCount(&cnt) == cudaSuccess) ? cnt : 0;
}
extern "C" void* _gc_at_test_malloc(int64_t nbytes) {
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, static_cast<size_t>(nbytes > 0 ? nbytes : 1)) != cudaSuccess) {
    return nullptr;
  }
  return ptr;
}
extern "C" void _gc_at_test_free(void* ptr) {
  if (ptr) cudaFree(ptr);
}
extern "C" int _gc_at_test_h2d(void* dst, const void* src, int64_t nbytes) {
  if (nbytes <= 0) return 0;
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyHostToDevice));
}
extern "C" int _gc_at_test_d2h(void* dst, const void* src, int64_t nbytes) {
  if (nbytes <= 0) return 0;
  return static_cast<int>(
      cudaMemcpy(dst, src, static_cast<size_t>(nbytes), cudaMemcpyDeviceToHost));
}
"""


def _np_act(x: np.ndarray, act: str | None) -> np.ndarray:
    if act is None or act == "none":
        return x
    if act == "tanh":
        return np.tanh(x)
    if act == "silu":
        return x / (1.0 + np.exp(-x))
    if act == "relu":
        return np.maximum(x, 0.0)
    raise ValueError(act)


def _make_sample_csr(
    rng: np.random.Generator,
    n_nodes: int,
    n_src: int,
    feat_dim: int,
    np_dt: type[np.float32 | np.float64],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct CSR graph with varying node degrees including isolated 0-degree nodes."""
    degrees: list[int] = []
    for v in range(n_nodes):
        if v % 4 == 1:
            degrees.append(0)  # isolated node
        elif v % 4 == 2:
            degrees.append(1)
        else:
            degrees.append(int(rng.integers(2, 7)))
    row_ptr = np.zeros((n_nodes + 1,), dtype=np.int64)
    if n_nodes > 0:
        row_ptr[1:] = np.cumsum(degrees, dtype=np.int64)
    n_edges = int(row_ptr[-1])
    src_idx = rng.integers(0, n_src, size=(n_edges,), dtype=np.int64)
    src_feat = np.ascontiguousarray(
        rng.normal(0.0, 0.4, size=(n_src, feat_dim)), dtype=np_dt
    )
    edge_w = np.ascontiguousarray(rng.normal(0.0, 0.5, size=(n_edges,)), dtype=np_dt)
    return src_feat, row_ptr, src_idx, edge_w


def _csr_ref(
    src_feat: np.ndarray,
    row_ptr: np.ndarray,
    src_idx: np.ndarray,
    edge_w: np.ndarray | None,
    activation: str | None,
) -> np.ndarray:
    n_nodes = len(row_ptr) - 1
    feat_dim = src_feat.shape[1]
    out = np.zeros((n_nodes, feat_dim), dtype=src_feat.dtype)
    for v in range(n_nodes):
        s, e = int(row_ptr[v]), int(row_ptr[v + 1])
        if e > s:
            gathered = _np_act(src_feat[src_idx[s:e]], activation)
            if edge_w is not None:
                gathered = gathered * edge_w[s:e, None]
            out[v] = np.sum(gathered, axis=0, dtype=src_feat.dtype)
    return out


# ---------------------------------------------------------------------------
# 1. Pure-AST CSR Edge Aggregate & Fused NodeLocal MLP CPU Parity Tests
# ---------------------------------------------------------------------------


def test_csr_edge_aggregate_cpu_parity_fp32_fp64(tmp_path: Path) -> None:
    """Verify destination-centric CSR edge aggregate across FP32/FP64, 0-degree nodes, & activations."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    feat_dim = 11
    k_w_f32 = build_csr_edge_aggregate_kernel(
        "csr_weighted_silu_f32",
        "f32",
        feature_dim=feat_dim,
        schedule=CsrEdgeSchedule(block_size=64, unroll=2),
        activation="silu",
        scale_by_edge_weight=True,
    )
    k_unw_f32 = build_csr_edge_aggregate_kernel(
        "csr_unweighted_tanh_f32",
        "f32",
        feature_dim=feat_dim,
        schedule=CsrEdgeSchedule(block_size=64, unroll=1),
        activation="tanh",
        scale_by_edge_weight=False,
    )
    k_w_f64 = build_csr_edge_aggregate_kernel(
        "csr_weighted_none_f64",
        "f64",
        feature_dim=feat_dim,
        schedule=CsrEdgeSchedule(block_size=128, unroll=1),
        activation=None,
        scale_by_edge_weight=True,
    )

    for k in (k_w_f32, k_unw_f32, k_w_f64):
        st = verify_kernel(k)
        assert st.num_atomics == 0
        assert st.num_raw_stmts == 0
        wgsl = emit_wgsl_kernel(k)
        assert "@compute @workgroup_size(" in wgsl
        cuda = emit_cuda_module(LowIrModule(kernels=(k,)), emit_launch_wrappers=True)
        assert "__global__" in cuda and "atomicAdd" not in cuda

    cpp_src = emit_cpp_module(
        LowIrModule(kernels=(k_w_f32, k_unw_f32, k_w_f64)),
        standalone=True,
        extern_c=True,
        enable_openmp=False,
    )
    assert "std::fma(" in cpp_src
    cpp_file = tmp_path / "csr_cpu.cpp"
    so_file = tmp_path / "libcsr_cpu.so"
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
    i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.csr_weighted_silu_f32.argtypes = [
        f32_p,
        f32_p,
        i64_p,
        i64_p,
        f32_p,
        ctypes.c_int64,
    ]
    lib.csr_unweighted_tanh_f32.argtypes = [f32_p, f32_p, i64_p, i64_p, ctypes.c_int64]
    lib.csr_weighted_none_f64.argtypes = [
        f64_p,
        f64_p,
        i64_p,
        i64_p,
        f64_p,
        ctypes.c_int64,
    ]

    rng = np.random.default_rng(101)
    for n_nodes in (0, 1, 17, 43):
        sf32, rp, si, ew32 = _make_sample_csr(rng, n_nodes, 19, feat_dim, np.float32)
        out_w = np.full((n_nodes, feat_dim), -7.0, dtype=np.float32)
        out_u = np.full((n_nodes, feat_dim), -7.0, dtype=np.float32)
        lib.csr_weighted_silu_f32(
            out_w.ctypes.data_as(f32_p),
            sf32.ctypes.data_as(f32_p),
            rp.ctypes.data_as(i64_p),
            si.ctypes.data_as(i64_p),
            ew32.ctypes.data_as(f32_p),
            ctypes.c_int64(n_nodes),
        )
        lib.csr_unweighted_tanh_f32(
            out_u.ctypes.data_as(f32_p),
            sf32.ctypes.data_as(f32_p),
            rp.ctypes.data_as(i64_p),
            si.ctypes.data_as(i64_p),
            ctypes.c_int64(n_nodes),
        )
        np.testing.assert_allclose(
            out_w, _csr_ref(sf32, rp, si, ew32, "silu"), rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            out_u, _csr_ref(sf32, rp, si, None, "tanh"), rtol=1e-5, atol=1e-5
        )

        sf64, rp64, si64, ew64 = _make_sample_csr(
            rng, n_nodes, 19, feat_dim, np.float64
        )
        out64 = np.full((n_nodes, feat_dim), -7.0, dtype=np.float64)
        lib.csr_weighted_none_f64(
            out64.ctypes.data_as(f64_p),
            sf64.ctypes.data_as(f64_p),
            rp64.ctypes.data_as(i64_p),
            si64.ctypes.data_as(i64_p),
            ew64.ctypes.data_as(f64_p),
            ctypes.c_int64(n_nodes),
        )
        np.testing.assert_allclose(
            out64, _csr_ref(sf64, rp64, si64, ew64, None), rtol=1e-12, atol=1e-12
        )


def test_nodelocal_fused_mlp_cpu_parity(tmp_path: Path) -> None:
    """Verify shared-memory fused 2-layer NodeLocal MLP across tanh/silu & residual modes."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    with pytest.raises(ValueError, match="residual=True requires in_dim == out_dim"):
        build_nodelocal_fused_mlp_kernel(
            "bad_res", "f32", in_dim=8, hidden_dim=16, out_dim=4, residual=True
        )

    k_tanh = build_nodelocal_fused_mlp_kernel(
        "mlp_tanh_f32",
        "f32",
        in_dim=13,
        hidden_dim=29,
        out_dim=17,
        activation="tanh",
        residual=False,
        schedule=NodeLocalMlpSchedule(block_size=32, smem_pad=1, unroll=2),
    )
    k_silu_res = build_nodelocal_fused_mlp_kernel(
        "mlp_silu_res_f32",
        "f32",
        in_dim=19,
        hidden_dim=35,
        out_dim=19,
        activation="silu",
        residual=True,
        schedule=NodeLocalMlpSchedule(block_size=32, smem_pad=1, unroll=1),
    )
    k_tanh_res_f64 = build_nodelocal_fused_mlp_kernel(
        "mlp_tanh_res_f64",
        "f64",
        in_dim=11,
        hidden_dim=23,
        out_dim=11,
        activation="tanh",
        residual=True,
        schedule=NodeLocalMlpSchedule(block_size=16, smem_pad=1, unroll=1),
    )

    for k in (k_tanh, k_silu_res, k_tanh_res_f64):
        st = verify_kernel(k)
        assert st.num_raw_stmts == 0
        assert st.num_barriers == 2
        assert st.shared_bytes > 0
        assert len(k.shared_buffers) == 2
        # Verify zero HBM hidden buffer in parameter list (only out, x, w1, b1, w2, b2, n_nodes).
        assert [p.name for p in k.params] == [
            "out",
            "x",
            "w1",
            "b1",
            "w2",
            "b2",
            "n_nodes",
        ]
        wgsl = emit_wgsl_kernel(k)
        assert "var<workgroup> s_x:" in wgsl
        assert "var<workgroup> s_h:" in wgsl
        assert "workgroupBarrier();" in wgsl

    cpp_src = emit_cpp_module(
        LowIrModule(kernels=(k_tanh, k_silu_res, k_tanh_res_f64)),
        standalone=True,
        extern_c=True,
        enable_openmp=False,
    )
    assert "std::fma(" in cpp_src
    cpp_file = tmp_path / "mlp_cpu.cpp"
    so_file = tmp_path / "libmlp_cpu.so"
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
    for nm, p_t in (
        ("mlp_tanh_f32", f32_p),
        ("mlp_silu_res_f32", f32_p),
        ("mlp_tanh_res_f64", f64_p),
    ):
        getattr(lib, nm).argtypes = [p_t, p_t, p_t, p_t, p_t, p_t, ctypes.c_int64]

    rng = np.random.default_rng(202)
    for n_nodes in (0, 1, 19):
        # Case 1: tanh, non-residual (13 -> 29 -> 17), f32
        x = np.ascontiguousarray(rng.normal(0.0, 0.3, (n_nodes, 13)), dtype=np.float32)
        w1 = np.ascontiguousarray(rng.normal(0.0, 0.25, (13, 29)), dtype=np.float32)
        b1 = np.ascontiguousarray(rng.normal(0.0, 0.1, (29,)), dtype=np.float32)
        w2 = np.ascontiguousarray(rng.normal(0.0, 0.25, (29, 17)), dtype=np.float32)
        b2 = np.ascontiguousarray(rng.normal(0.0, 0.1, (17,)), dtype=np.float32)
        out = np.zeros((n_nodes, 17), dtype=np.float32)
        lib.mlp_tanh_f32(
            out.ctypes.data_as(f32_p),
            x.ctypes.data_as(f32_p),
            w1.ctypes.data_as(f32_p),
            b1.ctypes.data_as(f32_p),
            w2.ctypes.data_as(f32_p),
            b2.ctypes.data_as(f32_p),
            ctypes.c_int64(n_nodes),
        )
        ref = np.tanh(x @ w1 + b1[None, :]) @ w2 + b2[None, :]
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

        # Case 2: silu + residual (19 -> 35 -> 19), f32
        xr = np.ascontiguousarray(rng.normal(0.0, 0.3, (n_nodes, 19)), dtype=np.float32)
        w1r = np.ascontiguousarray(rng.normal(0.0, 0.25, (19, 35)), dtype=np.float32)
        b1r = np.ascontiguousarray(rng.normal(0.0, 0.1, (35,)), dtype=np.float32)
        w2r = np.ascontiguousarray(rng.normal(0.0, 0.25, (35, 19)), dtype=np.float32)
        b2r = np.ascontiguousarray(rng.normal(0.0, 0.1, (19,)), dtype=np.float32)
        outr = np.zeros((n_nodes, 19), dtype=np.float32)
        lib.mlp_silu_res_f32(
            outr.ctypes.data_as(f32_p),
            xr.ctypes.data_as(f32_p),
            w1r.ctypes.data_as(f32_p),
            b1r.ctypes.data_as(f32_p),
            w2r.ctypes.data_as(f32_p),
            b2r.ctypes.data_as(f32_p),
            ctypes.c_int64(n_nodes),
        )
        h_r = _np_act(xr @ w1r + b1r[None, :], "silu")
        ref_r = h_r @ w2r + b2r[None, :] + xr
        np.testing.assert_allclose(outr, ref_r, rtol=1e-5, atol=1e-5)

        # Case 3: tanh + residual (11 -> 23 -> 11), f64
        x64 = np.ascontiguousarray(
            rng.normal(0.0, 0.3, (n_nodes, 11)), dtype=np.float64
        )
        w1_64 = np.ascontiguousarray(rng.normal(0.0, 0.25, (11, 23)), dtype=np.float64)
        b1_64 = np.ascontiguousarray(rng.normal(0.0, 0.1, (23,)), dtype=np.float64)
        w2_64 = np.ascontiguousarray(rng.normal(0.0, 0.25, (23, 11)), dtype=np.float64)
        b2_64 = np.ascontiguousarray(rng.normal(0.0, 0.1, (11,)), dtype=np.float64)
        out64 = np.zeros((n_nodes, 11), dtype=np.float64)
        lib.mlp_tanh_res_f64(
            out64.ctypes.data_as(f64_p),
            x64.ctypes.data_as(f64_p),
            w1_64.ctypes.data_as(f64_p),
            b1_64.ctypes.data_as(f64_p),
            w2_64.ctypes.data_as(f64_p),
            b2_64.ctypes.data_as(f64_p),
            ctypes.c_int64(n_nodes),
        )
        ref64 = np.tanh(x64 @ w1_64 + b1_64[None, :]) @ w2_64 + b2_64[None, :] + x64
        np.testing.assert_allclose(out64, ref64, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. lower_tensor_program: runtime_indexed_scatter_add & runtime_segment_sum
# ---------------------------------------------------------------------------


def test_lower_tensor_scatter_add_and_segment_sum_cpu_parity(tmp_path: Path) -> None:
    """Verify ``runtime_indexed_scatter_add`` and ``runtime_segment_sum`` lowering & CPU parity."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    e_sp = IndexSpace("E", "pair", 6)
    n_sp = IndexSpace("N", "atom", 5)
    c_sp = IndexSpace("C", "component", 4)
    g_sp = IndexSpace("G", "batch", 4)
    gp1_sp = IndexSpace("Gp1", "auxiliary", 5)

    e_idx = Index("e", e_sp)
    n_idx = Index("n", n_sp)
    c_idx = Index("c", c_sp)
    g_idx = Index("g", g_sp)
    gp1_idx = Index("gp1", gp1_sp)

    for dtype, np_dt, c_ptr_t, rtol in (
        ("float32", np.float32, ctypes.POINTER(ctypes.c_float), 1e-5),
        ("float64", np.float64, ctypes.POINTER(ctypes.c_double), 1e-12),
    ):
        vals = input_tensor("vals", TensorSpec((e_idx, c_idx), dtype, role="input"))
        dst_idx = input_tensor("dst_idx", TensorSpec((e_idx,), "int64", role="input"))
        offsets = input_tensor("offsets", TensorSpec((gp1_idx,), "int64", role="input"))

        scaled = multiply(vals, vals)
        scattered = runtime_indexed_scatter_add(scaled, ((0, dst_idx),), (n_idx, c_idx))
        seg_sum = runtime_segment_sum(vals, offsets, 0, g_idx)
        prog = Program(outputs={"scattered": scattered, "seg_sum": seg_sum})
        assert supports_low_ir_lowering(prog)

        lowered = lower_tensor_program(
            prog,
            dynamic_axes={"vals": {0: "E"}, "dst_idx": {0: "E"}},
            symbol_order=("E",),
        )
        assert any(st.num_atomics >= 1 for st in lowered.stats.values())

        cuda_src = lowered.emit_cuda(emit_launch_wrappers=True)
        assert "atomicAdd(&" in cuda_src
        cpp_src = lowered.emit_cpp(enable_openmp=True)
        assert "#pragma omp atomic update" in cpp_src
        wgsl = lowered.emit_wgsl()
        assert len(wgsl) == len(lowered.calls)

        cpp_file = tmp_path / f"scatter_seg_{dtype}.cpp"
        so_file = tmp_path / f"libscatter_seg_{dtype}.so"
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

        rng = np.random.default_rng(303)
        n_edges = 15
        vals_arr = np.ascontiguousarray(rng.normal(0.0, 0.5, (n_edges, 4)), dtype=np_dt)
        # Intentionally omit target node 2 (isolated) and collide heavily on 0, 4.
        dst_arr = np.array(
            [0, 4, 0, 1, 3, 4, 0, 4, 1, 0, 3, 4, 4, 1, 0], dtype=np.int64
        )
        # Segments: [0..4), [4..4) empty!, [4..11), [11..15)
        off_arr = np.array([0, 4, 4, 11, 15], dtype=np.int64)

        bufs: dict[str, np.ndarray] = {
            "vals": vals_arr,
            "dst_idx": dst_arr,
            "offsets": off_arr,
        }
        sym_vals = {"E": n_edges}
        for bs in lowered.buffers:
            if bs.name in bufs:
                continue
            dyn_by_ax = dict(bs.dynamic_axes)
            shape = tuple(
                sym_vals[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
                for ax, ext in enumerate(bs.shape)
            )
            # Pre-fill with sentinel to verify the zero-init kernel runs properly!
            bufs[bs.name] = np.full(shape, -999.0, dtype=np_dt)

        ptr_map = {
            "f32": c_ptr_t,
            "f64": c_ptr_t,
            "i64": ctypes.POINTER(ctypes.c_int64),
        }
        dt_map = {bs.name: bs.dtype for bs in lowered.buffers}
        for call in lowered.calls:
            fn = getattr(lib, call.kernel_name)
            fn.argtypes = [
                *(ptr_map[dt_map[bn]] for bn in call.buffer_args),
                *(ctypes.c_int64 for _ in call.scalar_args),
            ]
            fn.restype = None
            fn(
                *(
                    bufs[bn].ctypes.data_as(ptr_map[dt_map[bn]])
                    for bn in call.buffer_args
                ),
                *(ctypes.c_int64(sym_vals[sn]) for sn in call.scalar_args),
            )
            assert estimate_grid_elements(call, sym_vals) > 0

        sc_ref = np.zeros((5, 4), dtype=np_dt)
        np.add.at(sc_ref, dst_arr, vals_arr * vals_arr)
        np.testing.assert_allclose(bufs["scattered"], sc_ref, rtol=rtol, atol=rtol)

        seg_ref = np.zeros((4, 4), dtype=np_dt)
        for g in range(4):
            seg_ref[g] = np.sum(
                vals_arr[off_arr[g] : off_arr[g + 1]], axis=0, dtype=np_dt
            )
        np.testing.assert_allclose(bufs["seg_sum"], seg_ref, rtol=rtol, atol=rtol)


# ---------------------------------------------------------------------------
# 3. AutotuneCache & Hardware-in-the-Loop Autotuner Tests
# ---------------------------------------------------------------------------


def test_autotune_cache_and_mock_bench_ranking(tmp_path: Path) -> None:
    """Verify AutotuneCache persistence, deterministic key, mock ranking, and force_retune."""
    cache = AutotuneCache(tmp_path / "cache")
    target = TargetProfile.cuda_sm120()
    k1 = make_autotune_key(target, "gemm", (64, 64, 64), "f32")
    assert k1 == ("sm_120", "gemm", "64x64x64", "f32", AUTOTUNE_SCHEMA_VERSION)
    assert cache.get(k1) is None

    saved_path = cache.put(k1, {"hello": "world"})
    assert saved_path.is_file()
    assert cache.get(k1) == {"hello": "world"}

    # Corrupt JSON returns None cleanly instead of raising.
    saved_path.write_text("{corrupt", encoding="utf-8")
    assert cache.get(k1) is None
    assert cache.clear() == 1

    # Mock bench_fn: prefer the 3rd ranked feasible candidate so we verify autotune
    # picks by measured latency rather than static analytical rank!
    feasible = [
        c.schedule
        for c in enumerate_gemm_schedules(64, 64, 64, "f32", target)
        if c.feasible
    ][:4]
    preferred = feasible[2]
    calls: list[GemmSchedule] = []

    def mock_bench(s: GemmSchedule) -> float:
        calls.append(s)
        if s == preferred:
            return 0.12
        return 1.5 + 0.1 * len(calls)

    at_dir = tmp_path / "mock_at"
    res1 = autotune_gemm_schedule(
        64,
        64,
        64,
        "f32",
        target,
        cache_dir=at_dir,
        max_candidates=4,
        bench_fn=mock_bench,
    )
    assert not res1.cache_hit
    assert not res1.fallback_to_cost_model
    assert res1.best_schedule == preferred
    assert res1.best_time_ms == pytest.approx(0.12)
    assert len(res1.candidates) == 4
    assert len(calls) == 4

    # Second call is an instant cache hit with zero bench_fn calls.
    calls.clear()
    res2 = autotune_gemm_schedule(
        64,
        64,
        64,
        "f32",
        target,
        cache_dir=at_dir,
        max_candidates=4,
        bench_fn=mock_bench,
    )
    assert res2.cache_hit
    assert res2.best_schedule == preferred
    assert res2.best_time_ms == pytest.approx(0.12)
    assert len(calls) == 0

    # force_retune=True re-invokes bench_fn.
    res3 = autotune_gemm_schedule(
        64,
        64,
        64,
        "f32",
        target,
        cache_dir=at_dir,
        max_candidates=4,
        bench_fn=mock_bench,
        force_retune=True,
    )
    assert not res3.cache_hit
    assert len(calls) == 4

    # Target without local microbenchmark runner (webgpu_default) falls back cleanly.
    res_wg = autotune_gemm_schedule(
        32, 32, 32, "f32", TargetProfile.webgpu_default(), cache_dir=at_dir
    )
    assert res_wg.fallback_to_cost_model
    assert res_wg.best_time_ms is None
    assert not res_wg.cache_hit


def test_real_cpu_autotune_cache_miss_to_hit(tmp_path: Path) -> None:
    """Run real g++ C++17 microbenchmark autotuning on CPU and verify cache-hit speedup."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")

    at_dir = tmp_path / "cpu_at"
    t0 = time.perf_counter()
    res1 = autotune_gemm_schedule(
        32,
        32,
        32,
        "f32",
        TargetProfile.cpu_avx2(),
        cache_dir=at_dir,
        max_candidates=3,
        warmup=1,
        repeats=3,
    )
    t_miss = time.perf_counter() - t0
    assert not res1.cache_hit
    assert not res1.fallback_to_cost_model
    assert res1.best_time_ms is not None and res1.best_time_ms >= 0.0
    assert len(res1.candidates) == 3
    assert all(c.valid and c.time_ms is not None for c in res1.candidates)

    t1 = time.perf_counter()
    res2 = autotune_gemm_schedule(
        32,
        32,
        32,
        "f32",
        TargetProfile.cpu_avx2(),
        cache_dir=at_dir,
        max_candidates=3,
        warmup=1,
        repeats=3,
    )
    t_hit = time.perf_counter() - t1
    assert res2.cache_hit
    assert not res2.fallback_to_cost_model
    assert res2.best_schedule == res1.best_schedule
    assert res2.best_time_ms == pytest.approx(res1.best_time_ms)
    assert t_hit < t_miss


# ---------------------------------------------------------------------------
# 4. compile_dynamic_program(..., use_low_ir="auto", autotune_cache_dir=...)
# ---------------------------------------------------------------------------


def test_compile_dynamic_program_use_low_ir_auto_and_fallback(tmp_path: Path) -> None:
    """Verify ``use_low_ir='auto'`` promotes supported programs and transparently falls back."""
    n_sp = IndexSpace("N", "batch", 16)
    k_sp = IndexSpace("K", "component", 16)
    m_sp = IndexSpace("M", "component", 16)
    i, j, k = Index("i", n_sp), Index("j", k_sp), Index("k", m_sp)
    x = input_tensor("x", TensorSpec((i, j), "float32", role="input"))
    w = input_tensor("w", TensorSpec((j, k), "float32", role="input"))
    y = tanh(einsum("ij,jk->ik", x, w))
    s = reduce_sum(multiply(y, y), (1,))
    supported_prog = Program(outputs={"y": y, "s": s})
    assert supports_low_ir_lowering(supported_prog)

    # Seed autotune_cache_dir with a specific legal schedule and verify auto-routing uses it!
    at_dir = tmp_path / "auto_at_cache"
    chosen = GemmSchedule(
        bm=16,
        bn=16,
        bk=8,
        tm=2,
        tn=2,
        smem_pad=0,
        double_buffer=False,
        use_readonly_cache=False,
    )
    AutotuneCache(at_dir).put(
        make_autotune_key(TargetProfile.cpu_avx2(), "gemm", (16, 16, 16), "f32"),
        {
            "best_schedule": chosen.to_dict(),
            "best_time_ms": 0.05,
            "candidates": [],
            "target_name": "cpu_avx2",
            "fallback_to_cost_model": False,
        },
    )

    rng = np.random.default_rng(404)
    w_arr = np.ascontiguousarray(rng.normal(0.0, 0.2, (16, 16)), dtype=np.float32)

    cpu_b = compile_dynamic_program(
        supported_prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_arr},
        use_low_ir="auto",
        autotune_cache_dir=at_dir,
    )
    assert isinstance(cpu_b, CpuResidentBundle)
    assert "low_ir" in cpu_b.manifest
    sched_entries = list(cpu_b.manifest["low_ir"]["schedules"].values())
    assert len(sched_entries) == 1
    assert sched_entries[0]["selected"]["bk"] == 8

    cuda_b = compile_dynamic_program(
        supported_prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_arr},
        target="sm_120",
        use_low_ir="auto",
    )
    assert isinstance(cuda_b, CudaResidentDynamicBundle)
    assert "low_ir" in cuda_b.manifest

    wg_b = compile_dynamic_program(
        supported_prog,
        backend="webgpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_arr},
        use_low_ir="auto",
    )
    assert isinstance(wg_b, WebGpuDynamicBundle)
    assert "low_ir" in wg_b.plan_json

    # Default use_low_ir=False stays on the legacy specialized backend.
    legacy_b = compile_dynamic_program(
        supported_prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w": w_arr},
    )
    assert "low_ir" not in legacy_b.manifest

    # Unsupported op (cubic_spline_1d): supports_low_ir_lowering is False, and
    # use_low_ir="auto" falls back cleanly to legacy backend without raising!
    m_spl = Index("m_spl", IndexSpace("M_spl", "component", 8))
    w_spl = Index("w_spl", IndexSpace("W_spl", "component", 1))
    c4_spl = Index("c4_spl", IndexSpace("C4_spl", "component", 4))
    xq = input_tensor("xq", TensorSpec((i,), "float32", role="input"))
    coeffs = input_tensor(
        "coeffs", TensorSpec((m_spl, w_spl, c4_spl), "float32", role="input")
    )
    spl_out = cubic_spline_1d(xq, coeffs, 0, 1)
    unsupported_prog = Program(outputs={"spl": spl_out})
    assert not supports_low_ir_lowering(unsupported_prog)

    c_arr = np.zeros((8, 1, 4), dtype=np.float32)
    fb_bundle = compile_dynamic_program(
        unsupported_prog,
        backend="cpu",
        dynamic_axes={"xq": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"coeffs": c_arr},
        use_low_ir="auto",
    )
    assert isinstance(fb_bundle, CpuResidentBundle)
    assert "low_ir" not in fb_bundle.manifest

    # Invalid use_low_ir value raises clearly.
    bad_mode: Any = "invalid"
    with pytest.raises(ValueError, match="use_low_ir"):
        compile_dynamic_program(
            supported_prog,
            backend="cpu",
            use_low_ir=bad_mode,
        )


def test_sparse_and_autotune_numpy_free_import() -> None:
    """Verify ``sparse_kernels`` and ``autotune`` require zero NumPy at import/codegen time."""
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "import tempfile\n"
        "from generative_compiler.low_ir import (\n"
        "    AutotuneCache, CsrEdgeSchedule, NodeLocalMlpSchedule, TargetProfile,\n"
        "    autotune_gemm_schedule, build_csr_edge_aggregate_kernel,\n"
        "    build_nodelocal_fused_mlp_kernel, emit_cpp_kernel, emit_cuda_kernel,\n"
        "    emit_wgsl_kernel,\n"
        ")\n"
        "k1 = build_csr_edge_aggregate_kernel('csr', 'f32', feature_dim=8, activation='silu')\n"
        "k2 = build_nodelocal_fused_mlp_kernel('mlp', 'f32', in_dim=8, hidden_dim=16, out_dim=8, residual=True)\n"
        "assert len(emit_cuda_kernel(k1)) > 50 and len(emit_cpp_kernel(k2)) > 50 and len(emit_wgsl_kernel(k2)) > 50\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    res = autotune_gemm_schedule(16, 16, 16, 'f32', TargetProfile.cuda_sm120(), cache_dir=td, max_candidates=2, bench_fn=lambda s: 0.5)\n"
        "    assert not res.cache_hit and res.best_time_ms == 0.5\n"
        "    res2 = autotune_gemm_schedule(16, 16, 16, 'f32', TargetProfile.cuda_sm120(), cache_dir=td, max_candidates=2)\n"
        "    assert res2.cache_hit\n"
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
    assert proc.returncode == 0, f"NumPy-free check failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 5. Real RTX 5090 CUDA GPU Tests (@pytest.mark.gpu)
# ---------------------------------------------------------------------------


def _compile_cuda_so(cu_src: str, cu_path: Path, so_path: Path) -> ctypes.CDLL:
    from generative_compiler.low_ir.autotune import _find_nvcc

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
    lib._gc_at_test_device_count.restype = ctypes.c_int
    if lib._gc_at_test_device_count() < 1:
        pytest.skip("no visible CUDA GPU device")
    lib._gc_at_test_malloc.argtypes = [ctypes.c_int64]
    lib._gc_at_test_malloc.restype = ctypes.c_void_p
    lib._gc_at_test_free.argtypes = [ctypes.c_void_p]
    lib._gc_at_test_free.restype = None
    lib._gc_at_test_h2d.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib._gc_at_test_h2d.restype = ctypes.c_int
    lib._gc_at_test_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib._gc_at_test_d2h.restype = ctypes.c_int


@pytest.mark.gpu
def test_gpu_csr_edge_aggregate_parity(tmp_path: Path) -> None:
    """Real GPU test: compile & run CSR edge aggregate on RTX 5090 matching NumPy."""
    target = TargetProfile.cuda_sm120()
    feat_dim = 17
    k_f32 = build_csr_edge_aggregate_kernel(
        "gpu_csr_silu_f32",
        "f32",
        feature_dim=feat_dim,
        schedule=CsrEdgeSchedule(block_size=128, unroll=2),
        activation="silu",
        scale_by_edge_weight=True,
        target=target,
    )
    k_f64 = build_csr_edge_aggregate_kernel(
        "gpu_csr_tanh_f64",
        "f64",
        feature_dim=feat_dim,
        schedule=CsrEdgeSchedule(block_size=128, unroll=1),
        activation="tanh",
        scale_by_edge_weight=True,
        target=target,
    )
    cu_src = (
        emit_cuda_module(
            LowIrModule(kernels=(k_f32, k_f64)),
            standalone=True,
            emit_launch_wrappers=True,
        )
        + "\n"
        + _CUDA_RT_HELPERS
    )
    lib = _compile_cuda_so(cu_src, tmp_path / "gpu_csr.cu", tmp_path / "libgpu_csr.so")
    _bind_cuda_rt_helpers(lib)

    rng = np.random.default_rng(5090)
    for kname, np_dt, act, rtol in (
        ("launch_gpu_csr_silu_f32", np.float32, "silu", 1e-4),
        ("launch_gpu_csr_tanh_f64", np.float64, "tanh", 1e-12),
    ):
        fn = getattr(lib, kname)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        fn.restype = ctypes.c_int

        n_nodes = 53
        sf, rp, si, ew = _make_sample_csr(rng, n_nodes, 31, feat_dim, np_dt)
        out = np.zeros((n_nodes, feat_dim), dtype=np_dt)
        d_out = lib._gc_at_test_malloc(out.nbytes)
        d_sf = lib._gc_at_test_malloc(sf.nbytes)
        d_rp = lib._gc_at_test_malloc(rp.nbytes)
        d_si = lib._gc_at_test_malloc(si.nbytes)
        d_ew = lib._gc_at_test_malloc(ew.nbytes)
        try:
            assert lib._gc_at_test_h2d(d_sf, sf.ctypes.data, sf.nbytes) == 0
            assert lib._gc_at_test_h2d(d_rp, rp.ctypes.data, rp.nbytes) == 0
            assert lib._gc_at_test_h2d(d_si, si.ctypes.data, si.nbytes) == 0
            assert lib._gc_at_test_h2d(d_ew, ew.ctypes.data, ew.nbytes) == 0
            rc = fn(
                ctypes.c_void_p(d_out),
                ctypes.c_void_p(d_sf),
                ctypes.c_void_p(d_rp),
                ctypes.c_void_p(d_si),
                ctypes.c_void_p(d_ew),
                ctypes.c_int64(n_nodes),
            )
            assert rc == 0
            assert lib._gc_at_test_d2h(out.ctypes.data, d_out, out.nbytes) == 0
        finally:
            for p in (d_out, d_sf, d_rp, d_si, d_ew):
                lib._gc_at_test_free(p)
        ref = _csr_ref(sf, rp, si, ew, act)
        np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol)


@pytest.mark.gpu
def test_gpu_nodelocal_fused_mlp_parity(tmp_path: Path) -> None:
    """Real GPU test: compile & run fused NodeLocal MLP on RTX 5090 matching NumPy."""
    target = TargetProfile.cuda_sm120()
    configs: list[tuple[str, ScalarType, int, int, int, str, bool]] = [
        ("gpu_mlp_tanh_f32", "f32", 17, 37, 13, "tanh", False),
        ("gpu_mlp_silu_res_f32", "f32", 23, 45, 23, "silu", True),
        ("gpu_mlp_tanh_res_f64", "f64", 15, 31, 15, "tanh", True),
    ]
    kernels = tuple(
        build_nodelocal_fused_mlp_kernel(
            nm,
            dt,
            in_dim=d_in,
            hidden_dim=d_hid,
            out_dim=d_out,
            activation=act,
            residual=res,
            schedule=NodeLocalMlpSchedule(block_size=64, smem_pad=1, unroll=2),
            target=target,
        )
        for nm, dt, d_in, d_hid, d_out, act, res in configs
    )
    cu_src = (
        emit_cuda_module(
            LowIrModule(kernels=kernels), standalone=True, emit_launch_wrappers=True
        )
        + "\n"
        + _CUDA_RT_HELPERS
    )
    lib = _compile_cuda_so(cu_src, tmp_path / "gpu_mlp.cu", tmp_path / "libgpu_mlp.so")
    _bind_cuda_rt_helpers(lib)

    rng = np.random.default_rng(5091)
    n_nodes = 41
    for nm, dt, d_in, d_hid, d_out, act, res in configs:
        np_dt = np.float32 if dt == "f32" else np.float64
        rtol = 1e-4 if dt == "f32" else 1e-11
        x = np.ascontiguousarray(rng.normal(0.0, 0.3, (n_nodes, d_in)), dtype=np_dt)
        w1 = np.ascontiguousarray(rng.normal(0.0, 0.25, (d_in, d_hid)), dtype=np_dt)
        b1 = np.ascontiguousarray(rng.normal(0.0, 0.1, (d_hid,)), dtype=np_dt)
        w2 = np.ascontiguousarray(rng.normal(0.0, 0.25, (d_hid, d_out)), dtype=np_dt)
        b2 = np.ascontiguousarray(rng.normal(0.0, 0.1, (d_out,)), dtype=np_dt)
        out = np.zeros((n_nodes, d_out), dtype=np_dt)

        d_out_p = lib._gc_at_test_malloc(out.nbytes)
        d_x = lib._gc_at_test_malloc(x.nbytes)
        d_w1 = lib._gc_at_test_malloc(w1.nbytes)
        d_b1 = lib._gc_at_test_malloc(b1.nbytes)
        d_w2 = lib._gc_at_test_malloc(w2.nbytes)
        d_b2 = lib._gc_at_test_malloc(b2.nbytes)
        try:
            for dp, arr in ((d_x, x), (d_w1, w1), (d_b1, b1), (d_w2, w2), (d_b2, b2)):
                assert lib._gc_at_test_h2d(dp, arr.ctypes.data, arr.nbytes) == 0
            fn = getattr(lib, f"launch_{nm}")
            fn.argtypes = [*(ctypes.c_void_p for _ in range(6)), ctypes.c_int64]
            fn.restype = ctypes.c_int
            rc = fn(
                ctypes.c_void_p(d_out_p),
                ctypes.c_void_p(d_x),
                ctypes.c_void_p(d_w1),
                ctypes.c_void_p(d_b1),
                ctypes.c_void_p(d_w2),
                ctypes.c_void_p(d_b2),
                ctypes.c_int64(n_nodes),
            )
            assert rc == 0
            assert lib._gc_at_test_d2h(out.ctypes.data, d_out_p, out.nbytes) == 0
        finally:
            for p in (d_out_p, d_x, d_w1, d_b1, d_w2, d_b2):
                lib._gc_at_test_free(p)

        h = _np_act(x @ w1 + b1[None, :], act)
        ref = h @ w2 + b2[None, :] + (x if res else 0)
        np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol)


@pytest.mark.gpu
def test_gpu_autotune_gemm_schedule_rtx5090_and_cache_hit(tmp_path: Path) -> None:
    """Real GPU test: CUDA-event-timed autotuner on RTX 5090 with persistent cache hit."""
    probe_lib = _compile_cuda_so(
        "#include <cuda_runtime.h>\n" + _CUDA_RT_HELPERS,
        tmp_path / "probe_gpu.cu",
        tmp_path / "libprobe_gpu.so",
    )
    _bind_cuda_rt_helpers(probe_lib)

    at_dir = tmp_path / "rtx5090_autotune"
    res1 = autotune_gemm_schedule(
        128,
        128,
        128,
        "f32",
        target=TargetProfile.cuda_sm120(),
        cache_dir=at_dir,
        max_candidates=3,
        warmup=2,
        repeats=5,
    )
    assert not res1.cache_hit
    assert not res1.fallback_to_cost_model
    assert res1.target_name == "sm_120"
    assert res1.best_time_ms is not None and res1.best_time_ms > 0.0
    assert len(res1.candidates) == 3
    assert all(
        c.valid and c.time_ms is not None and c.time_ms > 0.0 for c in res1.candidates
    )

    # Second call returns instant cache hit matching persisted RTX 5090 winner.
    res2 = autotune_gemm_schedule(
        128,
        128,
        128,
        "f32",
        target=TargetProfile.cuda_sm120(),
        cache_dir=at_dir,
        max_candidates=3,
        warmup=2,
        repeats=5,
    )
    assert res2.cache_hit
    assert not res2.fallback_to_cost_model
    assert res2.best_schedule == res1.best_schedule
    assert res2.best_time_ms == pytest.approx(res1.best_time_ms)


@pytest.mark.gpu
def test_gpu_scatter_add_and_segment_sum_parity(tmp_path: Path) -> None:
    """Real GPU test: CUDA atomicAdd scatter-add & segment-sum parity on RTX 5090."""
    e_sp = IndexSpace("E", "pair", 6)
    n_sp = IndexSpace("N", "atom", 5)
    c_sp = IndexSpace("C", "component", 4)
    g_sp = IndexSpace("G", "batch", 4)
    gp1_sp = IndexSpace("Gp1", "auxiliary", 5)
    e_idx, n_idx, c_idx = Index("e", e_sp), Index("n", n_sp), Index("c", c_sp)
    g_idx, gp1_idx = Index("g", g_sp), Index("gp1", gp1_sp)

    for dtype, np_dt, rtol in (
        ("float32", np.float32, 1e-4),
        ("float64", np.float64, 1e-11),
    ):
        vals = input_tensor("vals", TensorSpec((e_idx, c_idx), dtype, role="input"))
        dst_idx = input_tensor("dst_idx", TensorSpec((e_idx,), "int64", role="input"))
        offsets = input_tensor("offsets", TensorSpec((gp1_idx,), "int64", role="input"))
        scattered = runtime_indexed_scatter_add(
            multiply(vals, vals), ((0, dst_idx),), (n_idx, c_idx)
        )
        seg_sum = runtime_segment_sum(vals, offsets, 0, g_idx)
        prog = Program(outputs={"scattered": scattered, "seg_sum": seg_sum})
        lowered = lower_tensor_program(
            prog,
            dynamic_axes={"vals": {0: "E"}, "dst_idx": {0: "E"}},
            symbol_order=("E",),
        )
        cu_src = lowered.emit_cuda(emit_launch_wrappers=True) + "\n" + _CUDA_RT_HELPERS
        lib = _compile_cuda_so(
            cu_src,
            tmp_path / f"gpu_sc_{dtype}.cu",
            tmp_path / f"libgpu_sc_{dtype}.so",
        )
        _bind_cuda_rt_helpers(lib)

        rng = np.random.default_rng(5092)
        n_edges = 25
        vals_arr = np.ascontiguousarray(rng.normal(0.0, 0.5, (n_edges, 4)), dtype=np_dt)
        dst_arr = rng.integers(0, 5, size=(n_edges,), dtype=np.int64)
        dst_arr[dst_arr == 2] = 0  # keep node 2 isolated
        off_arr = np.array([0, 7, 7, 19, 25], dtype=np.int64)

        host_bufs: dict[str, np.ndarray] = {
            "vals": vals_arr,
            "dst_idx": dst_arr,
            "offsets": off_arr,
        }
        sym_vals = {"E": n_edges}
        for bs in lowered.buffers:
            if bs.name in host_bufs:
                continue
            dyn_by_ax = dict(bs.dynamic_axes)
            shape = tuple(
                sym_vals[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
                for ax, ext in enumerate(bs.shape)
            )
            host_bufs[bs.name] = np.full(shape, -123.0, dtype=np_dt)

        dev_ptrs: dict[str, int] = {}
        try:
            for nm, arr in host_bufs.items():
                ptr = lib._gc_at_test_malloc(arr.nbytes)
                assert ptr
                dev_ptrs[nm] = ptr
                assert lib._gc_at_test_h2d(ptr, arr.ctypes.data, arr.nbytes) == 0

            for call in lowered.calls:
                fn = getattr(lib, f"launch_{call.kernel_name}")
                fn.argtypes = [
                    *(ctypes.c_void_p for _ in call.buffer_args),
                    *(ctypes.c_int64 for _ in call.scalar_args),
                    ctypes.c_int64,
                ]
                fn.restype = ctypes.c_int
                rc = fn(
                    *(ctypes.c_void_p(dev_ptrs[bn]) for bn in call.buffer_args),
                    *(ctypes.c_int64(sym_vals[sn]) for sn in call.scalar_args),
                    ctypes.c_int64(estimate_grid_elements(call, sym_vals)),
                )
                assert rc == 0

            for out_nm in ("scattered", "seg_sum"):
                arr = host_bufs[out_nm]
                assert (
                    lib._gc_at_test_d2h(arr.ctypes.data, dev_ptrs[out_nm], arr.nbytes)
                    == 0
                )
        finally:
            for ptr in dev_ptrs.values():
                lib._gc_at_test_free(ptr)

        sc_ref = np.zeros((5, 4), dtype=np_dt)
        np.add.at(sc_ref, dst_arr, vals_arr * vals_arr)
        np.testing.assert_allclose(host_bufs["scattered"], sc_ref, rtol=rtol, atol=rtol)

        seg_ref = np.zeros((4, 4), dtype=np_dt)
        for g in range(4):
            seg_ref[g] = np.sum(
                vals_arr[off_arr[g] : off_arr[g + 1]], axis=0, dtype=np_dt
            )
        np.testing.assert_allclose(host_bufs["seg_sum"], seg_ref, rtol=rtol, atol=rtol)
