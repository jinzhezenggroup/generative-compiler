"""Unit and GPU parity tests for receiver-centric CSR & edge-tile NodeLocal execution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import compile_and_load, compile_dynamic_program
from generative_compiler.tensor._cuda_dynamic.nodelocal_receiver_csr import (
    ReceiverCsrBudget,
)
from generative_compiler.tensor.ir import Node, runtime_indexed_scatter_add
from generative_compiler.tensor.native_jit import _find_nvcc
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace

if TYPE_CHECKING:
    from pathlib import Path


def _detect_cuda_arch() -> str | None:
    """Return active GPU sm_XY string if nvcc and a CUDA device are available."""
    if _find_nvcc() is None:
        return None
    try:
        import ctypes

        libcudart = ctypes.CDLL("libcudart.so")
        count = ctypes.c_int(0)
        if libcudart.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value <= 0:
            return None
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        # cudaDevAttrComputeCapabilityMajor = 75, Minor = 76
        if libcudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0) != 0:
            return None
        if libcudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0) != 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except (OSError, AttributeError, RuntimeError):
        return None


def _build_receiver_scatter_program(
    *,
    n_blocks32: int = 3,
    dual_map: bool = True,
    with_side_output: bool = True,
    with_receiver_gather: bool = True,
    second_primary_scatter: bool = False,
) -> tuple[Program, dict[str, dict[int, str]], tuple[str, ...], dict[str, str]]:
    """Construct a general E->N NodeLocal+scatter_epilogue program for testing."""
    tr = ArrayApiTracer()
    e_tr = 19
    n_tr = 7
    x = tr.register_input("x", (e_tr, n_blocks32, 32), dtype="float32")
    s = tr.register_input("s", (e_tr, n_blocks32, 1), dtype="float32")
    center = tr.register_input("center", (n_tr, 32), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (e_tr,), dtype="int64")
    src_idx = tr.register_input("src_idx", (e_tr,), dtype="int64")

    n_ax = Index("n_out", IndexSpace("_array_extent_7", "matrix", n_tr))
    b_ax = x.node.spec.indices[1]
    x32_ax = x.node.spec.indices[2]
    c32_ax = center.node.spec.indices[1]

    # Multi-step NodeLocal transform on E (broadcast over inner axis -> non-vec_ew).
    t_arr = tr.tanh(x * 0.5 + 0.1)
    h_arr = t_arr * s
    h = h_arr.node
    outputs: dict[str, Node] = {}

    if with_receiver_gather:
        c_e = tr.take(center, dst_idx, axis=0)
        s0 = tr.sum(s, axis=(1, 2))
        s0_b = tr.reshape(s0, (e_tr, 1))
        msg_g = (tr.tanh(c_e) * s0_b).node
        outputs["out_g"] = runtime_indexed_scatter_add(
            msg_g, ((0, dst_idx.node),), (n_ax, c32_ax)
        )

    outputs["out_dst"] = runtime_indexed_scatter_add(
        h, ((0, dst_idx.node),), (n_ax, b_ax, x32_ax)
    )
    if second_primary_scatter:
        h2 = (t_arr * (s * 0.25)).node
        outputs["out_dst2"] = runtime_indexed_scatter_add(
            h2, ((0, dst_idx.node),), (n_ax, b_ax, x32_ax)
        )
    if dual_map:
        outputs["out_src"] = runtime_indexed_scatter_add(
            h, ((0, src_idx.node),), (n_ax, b_ax, x32_ax)
        )
    if with_side_output:
        outputs["side_e"] = (t_arr + s).node

    dyn_axes: dict[str, dict[int, str]] = {
        "x": {0: "E"},
        "s": {0: "E"},
        "dst_idx": {0: "E"},
    }
    idx_targets: dict[str, str] = {"dst_idx": "N"}
    if with_receiver_gather:
        dyn_axes["center"] = {0: "N"}
    if dual_map:
        dyn_axes["src_idx"] = {0: "E"}
        idx_targets["src_idx"] = "N"
    return Program(outputs), dyn_axes, ("N", "E"), idx_targets


def _numpy_reference(
    feeds: dict[str, np.ndarray],
    *,
    dual_map: bool,
    with_side_output: bool,
    with_receiver_gather: bool,
    second_primary_scatter: bool,
) -> dict[str, np.ndarray]:
    x = feeds["x"].astype(np.float32)
    s = feeds["s"].astype(np.float32)
    center = feeds["center"].astype(np.float32)
    dst_idx = feeds["dst_idx"].astype(np.int64)
    src_idx = feeds["src_idx"].astype(np.int64)
    n_nodes = center.shape[0]
    n_blocks32 = x.shape[1]

    t = np.tanh(x * np.float32(0.5) + np.float32(0.1))
    h = t * s
    out: dict[str, np.ndarray] = {}

    out_dst = np.zeros((n_nodes, n_blocks32, 32), dtype=np.float32)
    if len(dst_idx) > 0:
        np.add.at(out_dst, dst_idx, h)
    out["out_dst"] = out_dst

    if with_receiver_gather:
        out_g = np.zeros((n_nodes, 32), dtype=np.float32)
        if len(dst_idx) > 0:
            s0 = np.sum(s, axis=(1, 2), keepdims=False)[:, None]
            msg_g = np.tanh(center[dst_idx]) * s0
            np.add.at(out_g, dst_idx, msg_g)
        out["out_g"] = out_g

    if second_primary_scatter:
        out_dst2 = np.zeros((n_nodes, n_blocks32, 32), dtype=np.float32)
        if len(dst_idx) > 0:
            np.add.at(out_dst2, dst_idx, t * (s * np.float32(0.25)))
        out["out_dst2"] = out_dst2

    if dual_map:
        out_src = np.zeros((n_nodes, n_blocks32, 32), dtype=np.float32)
        if len(src_idx) > 0:
            np.add.at(out_src, src_idx, h)
        out["out_src"] = out_src

    if with_side_output:
        out["side_e"] = t + s

    return out


def test_receiver_csr_budget_from_target() -> None:
    """Verify ReceiverCsrBudget derives limits strictly from CudaTargetInfo."""
    for arch in ("sm_80", "sm_90", "sm_120"):
        tgt = cuda_target_info(arch)
        b = ReceiverCsrBudget.from_target(tgt)
        assert b.sm_count == (tgt.sm_count if tgt.sm_count is not None else 80)
        assert b.min_exact_csr_nodes == max(128, 2 * b.sm_count)
        assert b.min_exact_csr_nodes_mixed == max(
            b.min_exact_csr_nodes, 16 * b.sm_count
        )
        assert 4 <= b.max_acc_regs <= 12
        assert 2 <= b.max_hoist_regs <= 4
        assert b.tile_e == 16
        assert b.choose_warps_per_blk(0) == 8
        assert b.choose_warps_per_blk(64) == 8
        assert b.min_ctas_per_sm(64, 8) >= 2
        assert b.min_ctas_per_sm(64, 8, reg_pressure_floats=24) <= b.min_ctas_per_sm(
            64, 8, reg_pressure_floats=8
        )


def test_receiver_csr_codegen_structure_and_gather_hoisting() -> None:
    """Verify receiver-centric CSR kernel structure, zero __syncthreads, and gather hoisting."""
    prog, dyn_axes, sym_order, idx_targets = _build_receiver_scatter_program(
        n_blocks32=3,
        dual_map=False,
        with_side_output=False,
        with_receiver_gather=True,
        second_primary_scatter=True,
    )
    res = compile_dynamic_program(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        gemm_precision="bf16",
        target="sm_120",
        prefix="rc_cg_",
    )
    cu = res.cuda_source
    # Receiver-centric templated kernel replaces sm_sc_red CTA reductions.
    assert "template <bool kExactCsr, int kTileE, int kWarpsPerBlk>" in cu
    assert "sm_sc_red[" not in cu
    assert "_rscatter(" not in cu
    # Exact CSR (kExactCsr=true) and dynamic saturation-aware Edge-Tile (4/8/16) emitted.
    assert "<true, 16," in cu
    assert "<false, 16," in cu
    assert "<false, 8," in cu
    assert "<false, 4," in cu
    # auto_csr infrastructure activated automatically for the E->N map.
    assert "rc_cg_auto_csr_mark(" in cu
    assert "rc_cg_auto_csr_zero_if_invalid_f32<<<" in cu
    # Receiver-invariant gather hoisted outside edge loop into rc_hg_0.
    assert "float rc_hg_0 = 0.0f;" in cu
    # Wide (96-float) primary scatter uses multi-register accumulator array + #pragma unroll.
    assert "float sc_acc_" in cu and "[3] = {};" in cu
    # Zero __syncthreads inside the receiver-centric nodelocal kernel.
    nl_start = cu.index("template <bool kExactCsr, int kTileE, int kWarpsPerBlk>")
    nl_end = cu.index("\n}\n", nl_start)
    nl_body = cu[nl_start:nl_end]
    assert "__syncthreads(" not in nl_body
    # Pure scatter-only region guards kExactCsr only on band-gap d_row_counts,
    # allowing compact tail-padded CSRs to stay on the atomics-free path.
    prog_pure, da_p, so_p, it_p = _build_receiver_scatter_program(
        n_blocks32=2,
        dual_map=False,
        with_side_output=False,
        with_receiver_gather=False,
        second_primary_scatter=False,
    )
    res_pure = compile_dynamic_program(
        prog_pure,
        dynamic_axes=da_p,
        backend="cuda",
        symbol_order=so_p,
        index_target_symbols=it_p,
        gemm_precision="fp32",
        target="sm_120",
        prefix="rc_pure_",
    )
    assert "ctx->csr.d_row_counts != nullptr" in res_pure.cuda_source
    assert "ctx->csr.row_ptr_is_dynamic != 0" not in res_pure.cuda_source

    # Narrow dual-map scatter sinks (dst+src, <= 2 primary acc regs) and
    # single-map regions with external (E, W) side outputs lower to
    # receiver-centric CSR with zero sm_sc_red and zero __syncthreads().
    prog_dual_narrow, da_dn, so_dn, it_dn = _build_receiver_scatter_program(
        n_blocks32=2,
        dual_map=True,
        with_side_output=True,
        with_receiver_gather=False,
        second_primary_scatter=False,
    )
    res_dual_narrow = compile_dynamic_program(
        prog_dual_narrow,
        dynamic_axes=da_dn,
        backend="cuda",
        symbol_order=so_dn,
        index_target_symbols=it_dn,
        gemm_precision="fp32",
        target="sm_120",
        prefix="rc_dual1_",
    )
    cu_dn = res_dual_narrow.cuda_source
    assert "template <bool kExactCsr, int kTileE, int kWarpsPerBlk>" in cu_dn
    assert "<false, 4," in cu_dn
    assert "sm_sc_red[" not in cu_dn
    assert "_rscatter(" not in cu_dn
    dn_start = cu_dn.index("template <bool kExactCsr, int kTileE, int kWarpsPerBlk>")
    dn_end = cu_dn.index("\n}\n", dn_start)
    assert "__syncthreads(" not in cu_dn[dn_start:dn_end]
    # Regions with edge-axis side outputs must bypass kExactCsr when an
    # external CSR skips padded trailing/gap edges, preventing stale arena
    # bytes (e.g. NaN bit patterns from reused slots) on padded edges.
    assert (
        "ctx->csr.row_ptr_is_dynamic != 0 || ctx->csr.d_row_counts != nullptr" in cu_dn
    )

    prog_side, da_s, so_s, it_s = _build_receiver_scatter_program(
        n_blocks32=3,
        dual_map=False,
        with_side_output=True,
        with_receiver_gather=False,
        second_primary_scatter=False,
    )
    res_side = compile_dynamic_program(
        prog_side,
        dynamic_axes=da_s,
        backend="cuda",
        symbol_order=so_s,
        index_target_symbols=it_s,
        gemm_precision="bf16",
        target="sm_120",
        prefix="rc_side_",
    )
    cu_side = res_side.cuda_source
    assert "template <bool kExactCsr, int kTileE, int kWarpsPerBlk>" in cu_side
    assert "sm_sc_red[" not in cu_side
    assert "_rscatter(" not in cu_side
    sd_start = cu_side.index("template <bool kExactCsr, int kTileE, int kWarpsPerBlk>")
    sd_end = cu_side.index("\n}\n", sd_start)
    assert "__syncthreads(" not in cu_side[sd_start:sd_end]

    # Wider dual-map scatters (> 2 acc regs) stay edge-parallel: preserve
    # sm_sc_red CTA block reduction only for the sorted primary map (map 0)
    # and emit direct atomicAdd with zero sm_sc_d_1 / sm_sc_single_1 / barriers
    # for the unsorted secondary map (map 1).
    prog_dual_wide, da_dw, so_dw, it_dw = _build_receiver_scatter_program(
        n_blocks32=4,
        dual_map=True,
        with_side_output=False,
        with_receiver_gather=False,
        second_primary_scatter=False,
    )
    res_dual_wide = compile_dynamic_program(
        prog_dual_wide,
        dynamic_axes=da_dw,
        backend="cuda",
        symbol_order=so_dw,
        index_target_symbols=it_dw,
        gemm_precision="fp32",
        target="sm_120",
        prefix="rc_dual4_",
    )
    cu_dw = res_dual_wide.cuda_source
    assert "sm_sc_red[kNodesPerBlk][33]" in cu_dw
    assert "sm_sc_single_0" in cu_dw
    assert "sm_sc_single_1" not in cu_dw
    assert "sm_sc_d_1" not in cu_dw
    assert "_rscatter(" not in cu_dw

    # Over-budget single-map sorted scatters (> max_acc_regs) stay edge-parallel
    # and preserve sm_sc_red CTA block reduction for the single sorted map.
    prog_wide1, da_w1, so_w1, it_w1 = _build_receiver_scatter_program(
        n_blocks32=16,
        dual_map=False,
        with_side_output=False,
        with_receiver_gather=False,
        second_primary_scatter=False,
    )
    res_wide1 = compile_dynamic_program(
        prog_wide1,
        dynamic_axes=da_w1,
        backend="cuda",
        symbol_order=so_w1,
        index_target_symbols=it_w1,
        gemm_precision="fp32",
        target="sm_120",
        prefix="rc_wide1_",
    )
    assert "sm_sc_red[kNodesPerBlk][33]" in res_wide1.cuda_source


@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_receiver_csr_gpu_parity_sorted_unsorted_empty_high_degree(
    tmp_path: Path, gemm_precision: str
) -> None:
    """Verify exact GPU parity across sorted CSR, unsorted fallback, empty rows,
    high-degree skewed rows, E=0, multiple scatter outputs, and hoisted gathers."""
    cuda_arch = _detect_cuda_arch()
    if cuda_arch is None:
        pytest.skip("CUDA device / nvcc not available")
    assert cuda_arch is not None
    if gemm_precision == "bf16" and int(cuda_arch[3:]) < 80:
        pytest.skip(f"bf16 requires sm_80+, got {cuda_arch}")

    prog, dyn_axes, sym_order, idx_targets = _build_receiver_scatter_program(
        n_blocks32=3,
        dual_map=False,
        with_side_output=False,
        with_receiver_gather=True,
        second_primary_scatter=True,
    )
    compiled = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target=cuda_arch,
        gemm_precision=gemm_precision,
        prefix=f"rc_run_{gemm_precision}_",
        cache_dir=tmp_path / f"cache_{gemm_precision}",
    )

    rng = np.random.default_rng(2026)

    def _check_case(n_nodes: int, dst_idx: np.ndarray, label: str) -> None:
        n_edges = len(dst_idx)
        feeds = {
            "x": rng.standard_normal((n_edges, 3, 32)).astype(np.float32) * 0.5,
            "s": rng.standard_normal((n_edges, 3, 1)).astype(np.float32) * 0.5,
            "center": rng.standard_normal((n_nodes, 32)).astype(np.float32) * 0.5,
            "dst_idx": dst_idx.astype(np.int64),
        }
        ref = _numpy_reference(
            {**feeds, "src_idx": dst_idx.astype(np.int64)},
            dual_map=False,
            with_side_output=False,
            with_receiver_gather=True,
            second_primary_scatter=True,
        )
        got = compiled.run(feeds)
        for key, exp in ref.items():
            assert key in got, f"{label}: missing output {key}"
            assert got[key].shape == exp.shape, f"{label}/{key}: shape mismatch"
            np.testing.assert_allclose(
                got[key],
                exp,
                rtol=1e-4,
                atol=2e-4,
                err_msg=f"{label}/{key} ({gemm_precision}) mismatch",
            )

    # 1. Sorted dst_idx with large N (>= min_exact_csr_nodes) and empty rows -> Exact CSR mode.
    n_large = 512
    e_large = 4096
    # Leave every 7th node completely empty (degree 0).
    active_nodes = np.array([i for i in range(n_large) if (i % 7) != 0], dtype=np.int64)
    dst_sorted = np.sort(rng.choice(active_nodes, size=e_large, replace=True))
    _check_case(n_large, dst_sorted, "sorted_large_exact_csr_with_empty_rows")

    # 2. Unsorted dst_idx on the EXACT SAME large N -> auto_csr invalid -> Edge-Tile fallback.
    dst_unsorted = rng.permutation(dst_sorted)
    _check_case(n_large, dst_unsorted, "unsorted_large_edge_tile_fallback")

    # 3. High-degree skewed rows (node 3 has 512 edges, many empty rows, small N) -> Edge-Tile mode.
    n_skew = 40
    dst_skew = np.sort(
        np.concatenate(
            [
                np.full(512, 3, dtype=np.int64),
                np.full(137, 19, dtype=np.int64),
                np.array([0, 0, 5, 39], dtype=np.int64),
            ]
        )
    )
    _check_case(n_skew, dst_skew, "skewed_high_degree_edge_tile")

    # 4. Empty edge graph (E = 0, N = 64) -> scatter destinations must be exact zero.
    _check_case(64, np.empty((0,), dtype=np.int64), "empty_edges")


@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_receiver_csr_gpu_parity_mixed_map_and_side_output(
    tmp_path: Path, gemm_precision: str
) -> None:
    """Verify exact GPU parity for mixed-map (dst+src) + side-output Receiver-CSR
    and direct-atomic wide dual-map edge-parallel lowering across sorted,
    unsorted fallback, high-degree skewed, and empty-edge inputs."""
    cuda_arch = _detect_cuda_arch()
    if cuda_arch is None:
        pytest.skip("CUDA device / nvcc not available")
    assert cuda_arch is not None
    if gemm_precision == "bf16" and int(cuda_arch[3:]) < 80:
        pytest.skip(f"bf16 requires sm_80+, got {cuda_arch}")

    rng = np.random.default_rng(2027)
    for n_blocks32, with_gather, tag in (
        (2, False, "rcsr_mixed"),
        (4, True, "edge_direct_mixed"),
    ):
        prog, dyn_axes, sym_order, idx_targets = _build_receiver_scatter_program(
            n_blocks32=n_blocks32,
            dual_map=True,
            with_side_output=True,
            with_receiver_gather=with_gather,
            second_primary_scatter=False,
        )
        compiled = compile_and_load(
            prog,
            backend="cuda",
            dynamic_axes=dyn_axes,
            symbol_order=sym_order,
            index_target_symbols=idx_targets,
            target=cuda_arch,
            gemm_precision=gemm_precision,
            prefix=f"rc_{tag}_{gemm_precision}_",
            cache_dir=tmp_path / f"cache_{tag}_{gemm_precision}",
        )

        n_large = 512
        e_large = 4096
        active = np.array([i for i in range(n_large) if (i % 5) != 0], dtype=np.int64)
        dst_sorted = np.sort(rng.choice(active, size=e_large, replace=True))
        src_unsorted = rng.integers(0, n_large, size=e_large, dtype=np.int64)
        dst_skew = np.sort(
            np.concatenate(
                [np.full(256, 2, dtype=np.int64), np.full(128, 17, dtype=np.int64)]
            )
        )
        src_skew = rng.integers(0, 32, size=len(dst_skew), dtype=np.int64)
        cases = [
            (n_large, dst_sorted, src_unsorted, "sorted_dst_unsorted_src"),
            (n_large, rng.permutation(dst_sorted), src_unsorted, "unsorted_fallback"),
            (32, dst_skew, src_skew, "skewed"),
            (
                64,
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
                "empty_edges",
            ),
        ]
        for n_nodes, dst_idx, src_idx, label in cases:
            n_edges = len(dst_idx)
            feeds: dict[str, np.ndarray] = {
                "x": rng.standard_normal((n_edges, n_blocks32, 32)).astype(np.float32)
                * 0.5,
                "s": rng.standard_normal((n_edges, n_blocks32, 1)).astype(np.float32)
                * 0.5,
                "dst_idx": dst_idx.astype(np.int64),
                "src_idx": src_idx.astype(np.int64),
            }
            ref_feeds = dict(feeds)
            if with_gather:
                feeds["center"] = (
                    rng.standard_normal((n_nodes, 32)).astype(np.float32) * 0.5
                )
                ref_feeds["center"] = feeds["center"]
            else:
                ref_feeds["center"] = np.zeros((n_nodes, 32), dtype=np.float32)
            ref = _numpy_reference(
                ref_feeds,
                dual_map=True,
                with_side_output=True,
                with_receiver_gather=with_gather,
                second_primary_scatter=False,
            )
            got = compiled.run(feeds, sym_extents={"N": n_nodes, "E": n_edges})
            for key, exp in ref.items():
                assert key in got, f"{tag}/{label}: missing output {key}"
                assert got[key].shape == exp.shape, (
                    f"{tag}/{label}/{key}: shape mismatch"
                )
                np.testing.assert_allclose(
                    got[key],
                    exp,
                    rtol=1e-4,
                    atol=2e-4,
                    err_msg=f"{tag}/{label}/{key} ({gemm_precision}) mismatch",
                )
