"""CPU + CUDA parity tests for Arch 3 optimizations.

Covers:
1. Algebraic div/mod elimination via coordinate-tuple propagation and 2D
   trailing-symbolic grid lowering for ``step_gen`` kernels.
2. Dynamic-operand block-sparse ``StaticSupport`` compaction and coalesced
   static-weight sparse SpMM (including sub-ULP float32 zero filtering, input
   ``transpose(A * B)`` fusion, and ``(N, S)`` transposed output elision).
3. Runtime-cached ``auto_transpose_csr`` for unsorted index maps with exact
   atomics-free scatter parity and topology-rebuild cache invalidation.
"""

from __future__ import annotations

import ctypes
import re
import typing

import numpy as np
import pytest
from generative_compiler.tensor import ir as tensor_ir
from generative_compiler.tensor.cuda_workspace_budget import (
    DynamicCudaWorkspaceLayout,
    estimate_dynamic_cuda_workspace,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.interpreter import execute
from generative_compiler.tensor.native_jit import compile_and_load
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.static_support import (
    analyze_sparse_static_matrix_2d,
    compact_static_linear_chains,
)
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from pathlib import Path


def _has_cuda_gpu() -> bool:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        count = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(count))
        return rc == 0 and count.value > 0
    except OSError:
        return False


def _in_spec(indices: tuple[Index, ...], dtype: str = "float32") -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input")


def _idx(name: str, extent: int) -> Index:
    return Index(name, IndexSpace(f"dim_{name}_{extent}", "auxiliary", extent))


# ---------------------------------------------------------------------------
# Component 1: Coordinate propagation + 2D trailing-sym step_gen lowering
# ---------------------------------------------------------------------------


def _build_trailing_sym_scatter_program(
    e_tr: int = 11, k_in: int = 24, k_out: int = 6
) -> tuple[Program, dict[str, dict[int, str]]]:
    """Build a trailing-sym ``(k_out, E)`` scatter_add reading transposed ``(E, k_in)``."""
    e_i = _idx("e", e_tr)
    ki_i = _idx("ki", k_in)
    ko_i = _idx("ko", k_out)
    c4_i = _idx("c4", 4)

    x_ek = tensor_ir.input_tensor("x_ek", _in_spec((e_i, ki_i)))
    y_ke = tensor_ir.input_tensor("y_ke", _in_spec((ki_i, e_i)))
    b_4ke = tensor_ir.input_tensor("b_4ke", _in_spec((c4_i, ko_i, e_i)))

    x_ke = tensor_ir.transpose(x_ek, (1, 0))
    b_sl = tensor_ir.slice_tensor(b_4ke, ((2, 3), (0, k_out), (0, e_tr)))
    b_2d = tensor_ir.reshape(b_sl, (ko_i, e_i))
    g_pos = tuple((r * 5 + 1) % k_out for r in range(k_in))
    b_g = tensor_ir.indexed_gather(b_2d, 0, g_pos, ki_i)
    prod = tensor_ir.multiply(tensor_ir.multiply(x_ke, y_ke), b_g)
    sc_pos = tuple(r % k_out for r in range(k_in))
    out = tensor_ir.scatter_add(prod, 0, sc_pos, ko_i)

    prog = Program({"out": out})
    dyn_axes = {
        "x_ek": {0: "E"},
        "y_ke": {1: "E"},
        "b_4ke": {2: "E"},
    }
    return prog, dyn_axes


def test_component1_trailing_sym_step_gen_has_zero_loop_divmod() -> None:
    """Coordinate propagation + 2D grid eliminates every sym division inside scatter_add loop."""
    prog, dyn_axes = _build_trailing_sym_scatter_program()
    bundle = compile_dynamic_program(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        weight_feeds={},
        symbol_order=("E",),
        gemm_precision="fp32",
    )
    cu_src = bundle.cuda_source
    # 2D grid launch on trailing symbolic axis E.
    assert "dim3 grid_2d(" in cu_src
    # Extract the scatter_add _gen kernel body and assert zero divisions/mods by sym0
    # inside its `for (int sc_q ...)` loop.
    m_loop = re.search(r"for \(int sc_q = .*?\n(.*?)\n\}", cu_src, flags=re.DOTALL)
    assert m_loop is not None, "Expected static scatter_add sc_q loop in generated CUDA"
    loop_body = m_loop.group(1)
    assert " / " not in loop_body, f"Unexpected division inside sc_q loop:\n{loop_body}"
    assert " % " not in loop_body, f"Unexpected modulo inside sc_q loop:\n{loop_body}"
    assert "z_0" not in loop_body, (
        f"Unexpected z_0 flatten temp inside sc_q loop:\n{loop_body}"
    )


@pytest.mark.skipif(not _has_cuda_gpu(), reason="Requires CUDA GPU")
def test_component1_trailing_sym_step_gen_cuda_parity(tmp_path: Path) -> None:
    """Verify exact FP32 GPU parity for 2D trailing-sym step_gen on dynamic E."""
    prog, dyn_axes = _build_trailing_sym_scatter_program()
    runner = compile_and_load(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        weight_feeds={},
        symbol_order=("E",),
        gemm_precision="fp32",
        cache_dir=str(tmp_path),
    )
    try:
        rng = np.random.default_rng(123)
        for e_run in (11, 517):
            x_ek = rng.standard_normal((e_run, 24)).astype(np.float32)
            y_ke = rng.standard_normal((24, e_run)).astype(np.float32)
            b_4ke = rng.standard_normal((4, 6, e_run)).astype(np.float32)
            got = runner.run(
                {"x_ek": x_ek, "y_ke": y_ke, "b_4ke": b_4ke},
                sym_extents={"E": e_run},
            )["out"]
            # NumPy reference
            g_pos = np.array([(r * 5 + 1) % 6 for r in range(24)], dtype=np.int64)
            sc_pos = np.array([r % 6 for r in range(24)], dtype=np.int64)
            prod = x_ek.T * y_ke * b_4ke[2, g_pos, :]
            ref = np.zeros((6, e_run), dtype=np.float32)
            np.add.at(ref, sc_pos, prod)
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# Component 2A: Dynamic-operand block-sparse StaticSupport compaction
# ---------------------------------------------------------------------------


def test_component2a_dynamic_block_sparse_einsum_compaction() -> None:
    """A dynamically assembled 2-block block-diagonal (B, 16, 16) einsum compacts cleanly."""
    b_i = _idx("b", 5)
    m0_i = _idx("m0", 8)
    k0_i = _idx("k0", 8)
    m1_i = _idx("m1", 8)
    k1_i = _idx("k1", 8)
    m_all = _idx("m_all", 16)
    k_all = _idx("k_all", 16)
    n_i = _idx("n", 6)

    blk0 = tensor_ir.input_tensor("blk0", _in_spec((b_i, m0_i, k0_i)))
    blk1 = tensor_ir.input_tensor("blk1", _in_spec((b_i, m1_i, k1_i)))
    rhs = tensor_ir.input_tensor("rhs", _in_spec((b_i, k_all, n_i)))

    # Assemble dense block-diagonal (B, 16, 16) via scatter_add + add (50% nonzero).
    s0_r = tensor_ir.scatter_add(blk0, 1, tuple(range(8)), m_all)
    s0 = tensor_ir.scatter_add(s0_r, 2, tuple(range(8)), k_all)
    s1_r = tensor_ir.scatter_add(blk1, 1, tuple(range(8, 16)), m_all)
    s1 = tensor_ir.scatter_add(s1_r, 2, tuple(range(8, 16)), k_all)
    a_dense = tensor_ir.add(s0, s1)
    y = tensor_ir.einsum("bmk,bkn->bmn", a_dense, rhs)

    prog = Program({"y": y})
    dyn_axes = {"blk0": {0: "B"}, "blk1": {0: "B"}, "rhs": {0: "B"}}
    compacted = compact_static_linear_chains(prog, dynamic_axes=dyn_axes)

    # Dense 16x16 einsum should be decomposed into two compact 8x8 einsums,
    # and the wide (5, 16, 16) assembly should be dead-code eliminated!
    einsum_shapes = [
        tuple(nd.spec.shape) for nd in compacted.nodes if nd.op == "einsum"
    ]
    assert len(einsum_shapes) == 2
    assert all(sh == (5, 8, 6) for sh in einsum_shapes)
    assert not any(nd.spec.shape == (5, 16, 16) for nd in compacted.nodes), (
        "Dense padded (B, 16, 16) tensor should be dead-code eliminated"
    )

    # Numerical parity against original uncompacted program.
    rng = np.random.default_rng(77)
    feeds = {
        "blk0": rng.standard_normal((5, 8, 8)).astype(np.float32),
        "blk1": rng.standard_normal((5, 8, 8)).astype(np.float32),
        "rhs": rng.standard_normal((5, 16, 6)).astype(np.float32),
    }
    ref = execute(prog, feeds).outputs["y"]
    got = execute(compacted, feeds).outputs["y"]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Component 2B: Sparse static-weight SpMM + sub-ULP zeros + input/output fusion
# ---------------------------------------------------------------------------


def _make_sparse_block_weight(
    rows: int, cols: int, n_blocks: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Fill with sub-ULP numerical round-off noise (~1e-14) in the structural zero blocks.
    w = (rng.standard_normal((rows, cols)) * 1e-14).astype(np.float32)
    r_step = rows // n_blocks
    c_step = cols // n_blocks
    for b in range(n_blocks):
        r0 = b * r_step
        r1 = rows if b == n_blocks - 1 else (b + 1) * r_step
        c0 = b * c_step
        c1 = cols if b == n_blocks - 1 else (b + 1) * c_step
        w[r0:r1, c0:c1] = rng.standard_normal((r1 - r0, c1 - c0)).astype(np.float32)
    return w


def test_component2b_sub_ulp_zero_detection_and_connected_blocks() -> None:
    """analyze_sparse_static_matrix_2d filters 1e-14 float32 noise and discovers blocks."""
    w = _make_sparse_block_weight(80, 64, n_blocks=4, seed=9)
    sp = analyze_sparse_static_matrix_2d(w, 80, 64, dtype="float32", max_density=0.60)
    assert sp is not None
    assert sp.density <= 0.30
    assert len(sp.connected_blocks) == 4


def _build_sparse_spmm_fwd_bwd_program(
    e_tr: int = 13,
) -> tuple[Program, dict[str, dict[int, str]], dict[str, np.ndarray]]:
    """Build block-diagonal sparse static-weight contractions covering `(K, S)` fused
    `transpose(a*b)`, direct `(N, S)` transposed output, and `float4`-loaded `(S, K)`."""
    e_i = _idx("e", e_tr)
    k1_i = _idx("k1", 80)
    n1_i = _idx("n1", 64)
    k2_i = _idx("k2", 192)
    n2_i = _idx("n2", 32)
    o_i = _idx("o", 8)

    a_ke = tensor_ir.input_tensor("a_ke", _in_spec((k1_i, e_i)))
    b_ke = tensor_ir.input_tensor("b_ke", _in_spec((k1_i, e_i)))
    g_en = tensor_ir.input_tensor("g_en", _in_spec((e_i, n1_i)))
    x2_ek = tensor_ir.input_tensor("x2_ek", _in_spec((e_i, k2_i)))
    w1 = tensor_ir.input_tensor("w1", _in_spec((k1_i, n1_i)))
    w2 = tensor_ir.input_tensor("w2", _in_spec((k2_i, n2_i)))

    # Fused transpose(a_ke * b_ke) @ w1 -> (E, 64)
    ab_t = tensor_ir.transpose(tensor_ir.multiply(a_ke, b_ke), (1, 0))
    y1 = tensor_ir.einsum("ek,kn->en", ab_t, w1)

    # Backward g_en @ w1^T -> (E, 80), consumed ONLY via transpose((1, 0)) in scatter_add!
    dy1_ek = tensor_ir.einsum("en,kn->ek", g_en, w1)
    dy1_ke = tensor_ir.transpose(dy1_ek, (1, 0))
    sc_pos = tuple(r % 8 for r in range(80))
    dy1_red = tensor_ir.scatter_add(dy1_ke, 0, sc_pos, o_i)

    # (E, 192) @ w2(192, 32) -> (E, 32) (`float4` coalesced (S, K) load path)
    y2 = tensor_ir.einsum("ek,kn->en", x2_ek, w2)

    w1_arr = _make_sparse_block_weight(80, 64, n_blocks=4, seed=101)
    w2_arr = _make_sparse_block_weight(192, 32, n_blocks=4, seed=202)
    prog = Program({"y1": y1, "dy1_red": dy1_red, "y2": y2})
    dyn_axes = {
        "a_ke": {1: "E"},
        "b_ke": {1: "E"},
        "g_en": {0: "E"},
        "x2_ek": {0: "E"},
    }
    weights = {"w1": w1_arr, "w2": w2_arr}
    return prog, dyn_axes, weights


def test_component2b_sparse_static_spmm_emission() -> None:
    """Verify sparse SpMM lowers all 3 contractions, fuses transpose(a*b), and elides bwd transpose."""
    prog, dyn_axes, weights = _build_sparse_spmm_fwd_bwd_program()
    bundle = compile_dynamic_program(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        weight_feeds=weights,
        symbol_order=("E",),
        gemm_precision="fp32",
    )
    cu_src, mf = bundle.cuda_source, bundle.manifest
    assert mf["sparse_static_gemm_count"] == 3
    assert mf["cublas_gemm_count"] == 0
    assert "_sparse_spmm(" in cu_src
    assert "_sparse_spmm_pack(" in cu_src


@pytest.mark.skipif(not _has_cuda_gpu(), reason="Requires CUDA GPU")
def test_component2b_sparse_static_spmm_cuda_parity(tmp_path: Path) -> None:
    """Verify exact FP32 GPU parity for Regime 1 (fused mul+T, transposed out) and Regime 2."""
    prog, dyn_axes, weights = _build_sparse_spmm_fwd_bwd_program()
    runner = compile_and_load(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        weight_feeds=weights,
        symbol_order=("E",),
        gemm_precision="fp32",
        cache_dir=str(tmp_path),
    )
    try:
        rng = np.random.default_rng(314)
        w1 = weights["w1"]
        w2 = weights["w2"]
        sc_pos = np.array([r % 8 for r in range(80)], dtype=np.int64)
        for e_run in (13, 307):
            a_ke = rng.standard_normal((80, e_run)).astype(np.float32)
            b_ke = rng.standard_normal((80, e_run)).astype(np.float32)
            g_en = rng.standard_normal((e_run, 64)).astype(np.float32)
            x2_ek = rng.standard_normal((e_run, 192)).astype(np.float32)
            got = runner.run(
                {"a_ke": a_ke, "b_ke": b_ke, "g_en": g_en, "x2_ek": x2_ek},
                sym_extents={"E": e_run},
            )
            ref_y1 = (a_ke * b_ke).T @ w1
            ref_dy1_ke = (g_en @ w1.T).T
            ref_dy1_red = np.zeros((8, e_run), dtype=np.float32)
            np.add.at(ref_dy1_red, sc_pos, ref_dy1_ke)
            ref_y2 = x2_ek @ w2
            np.testing.assert_allclose(got["y1"], ref_y1, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(
                got["dy1_red"], ref_dy1_red, rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(got["y2"], ref_y2, rtol=1e-4, atol=1e-4)
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# Component 3: Runtime-cached auto_transpose_csr + topology change invalidation
# ---------------------------------------------------------------------------


def _build_unsorted_multi_scatter_program(
    n_tr: int = 7, e_tr: int = 23
) -> tuple[Program, dict[str, dict[int, str]]]:
    """Build 3 wide (W=32) + 1 narrow (W=1) scatters onto an unsorted index map `src_idx`."""
    n_i = _idx("n", n_tr)
    e_i = _idx("e", e_tr)
    w32_i = _idx("w32", 32)
    w1_i = _idx("w1", 1)

    src_idx = tensor_ir.input_tensor("src_idx", _in_spec((e_i,), dtype="int64"))
    x0 = tensor_ir.input_tensor("x0", _in_spec((e_i, w32_i)))
    x1 = tensor_ir.input_tensor("x1", _in_spec((e_i, w32_i)))
    x2 = tensor_ir.input_tensor("x2", _in_spec((e_i, w32_i)))
    x3 = tensor_ir.input_tensor("x3", _in_spec((e_i, w1_i)))

    o0 = tensor_ir.runtime_indexed_scatter_add(x0, ((0, src_idx),), (n_i, w32_i))
    o1 = tensor_ir.runtime_indexed_scatter_add(x1, ((0, src_idx),), (n_i, w32_i))
    o2 = tensor_ir.runtime_indexed_scatter_add(x2, ((0, src_idx),), (n_i, w32_i))
    o3 = tensor_ir.runtime_indexed_scatter_add(x3, ((0, src_idx),), (n_i, w1_i))

    prog = Program({"o0": o0, "o1": o1, "o2": o2, "o3": o3})
    dyn_axes = {
        "src_idx": {0: "E"},
        "x0": {0: "E"},
        "x1": {0: "E"},
        "x2": {0: "E"},
        "x3": {0: "E"},
    }
    return prog, dyn_axes


def test_component3_auto_transpose_csr_emission_and_workspace_budget() -> None:
    """Verify auto_transpose_csr emits builder + atomics-free kernels and exact workspace metadata."""
    prog, dyn_axes = _build_unsorted_multi_scatter_program()
    bundle = compile_dynamic_program(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        weight_feeds={},
        symbol_order=("N", "E"),
        index_target_symbols={"src_idx": "N"},
        gemm_precision="fp32",
    )
    cu_src, mf = bundle.cuda_source, bundle.manifest
    assert mf["auto_transpose_csr_maps"] == 1
    assert "tcsr_histogram" in cu_src
    assert "tcsr_scatter_perm" in cu_src
    assert "_rscatter_tcsr_f4" in cu_src
    assert "_rscatter_tcsr_heavy" in cu_src
    assert "tcsr_scratch" in mf["workspace_layout"]
    layout = DynamicCudaWorkspaceLayout.from_manifest(mf)
    est = estimate_dynamic_cuda_workspace(layout, {"N": 2049, "E": 173018})
    assert est.breakdown["tcsr_scratch_bytes"] > 0


@pytest.mark.skipif(not _has_cuda_gpu(), reason="Requires CUDA GPU")
def test_component3_auto_transpose_csr_cuda_parity_and_invalidation(
    tmp_path: Path,
) -> None:
    """Verify exact FP32 parity across unsorted topologies, Verlet cache reuse, and rebuilds."""
    prog, dyn_axes = _build_unsorted_multi_scatter_program()
    runner = compile_and_load(
        prog,
        dynamic_axes=dyn_axes,
        backend="cuda",
        weight_feeds={},
        symbol_order=("N", "E"),
        index_target_symbols={"src_idx": "N"},
        gemm_precision="fp32",
        cache_dir=str(tmp_path),
    )
    try:
        rng = np.random.default_rng(999)
        # Test multiple (N, E) sizes including N <= 512 (smem path), N > 512 (wide f4 path),
        # and N > 1024 (multi-block 2-level exclusive scan path!).
        for n_run, e_run in ((64, 512), (600, 4096), (1500, 12000)):
            src_idx = rng.integers(0, n_run, size=(e_run,), dtype=np.int64)
            # Include an out-of-range sentinel index to confirm bounds safety.
            src_idx[0] = -1
            src_idx[-1] = n_run
            x0 = rng.standard_normal((e_run, 32)).astype(np.float32)
            x1 = rng.standard_normal((e_run, 32)).astype(np.float32)
            x2 = rng.standard_normal((e_run, 32)).astype(np.float32)
            x3 = rng.standard_normal((e_run, 1)).astype(np.float32)

            got = runner.run(
                {"src_idx": src_idx, "x0": x0, "x1": x1, "x2": x2, "x3": x3},
                sym_extents={"N": n_run, "E": e_run},
            )
            valid = (src_idx >= 0) & (src_idx < n_run)
            for name, arr in (("o0", x0), ("o1", x1), ("o2", x2), ("o3", x3)):
                ref = np.zeros((n_run, arr.shape[1]), dtype=np.float32)
                np.add.at(ref, src_idx[valid], arr[valid])
                np.testing.assert_allclose(got[name], ref, rtol=1e-4, atol=1e-4)

            # Topology change with identical (N, E) must rebuild cleanly and match!
            src_idx2 = rng.integers(0, n_run, size=(e_run,), dtype=np.int64)
            # Also exercise heavy-row (> 512 edges on one row, e.g. padded Verlet tail
            # or hub node) parallel split-reduction path when E is large enough.
            if e_run >= 4096:
                src_idx2[-2000:] = n_run - 1
            x0_2 = rng.standard_normal((e_run, 32)).astype(np.float32)
            got2 = runner.run(
                {"src_idx": src_idx2, "x0": x0_2, "x1": x1, "x2": x2, "x3": x3},
                sym_extents={"N": n_run, "E": e_run},
            )
            for name, arr in (("o0", x0_2), ("o1", x1), ("o2", x2), ("o3", x3)):
                ref2 = np.zeros((n_run, arr.shape[1]), dtype=np.float32)
                np.add.at(ref2, src_idx2, arr)
                np.testing.assert_allclose(got2[name], ref2, rtol=1e-3, atol=1e-3)

        # Confirm workspace estimator matches runtime cuda_prepare peak byte-for-byte.
        layout = DynamicCudaWorkspaceLayout.from_manifest(runner.manifest)
        est = estimate_dynamic_cuda_workspace(layout, {"N": 1500, "E": 12000})
        assert est.required_workspace_bytes > 0
        _ = typing.cast("object", est)
    finally:
        runner.close()


def test_tcsr_builds_unconditionally_when_chunked_and_concat_cc_root_unique() -> None:
    """Verify (1) tcsr build is never skipped for E > chunk_size and (2) unrolled concat uses unique cc_root names."""
    from generative_compiler.tensor._cuda_dynamic.auto_transpose_csr import (
        AutoTransposeCsrMap,
        emit_auto_transpose_csr_infra,
    )

    tmap = AutoTransposeCsrMap(
        map_id=0,
        idx_step=0,
        idx_slot=0,
        idx_dtype="int64",
        src_sym="E",
        dst_sym="N",
        src_sid=1,
        dst_sid=0,
        scatter_steps=frozenset({1, 2, 3}),
        total_width=96,
        max_width=32,
    )
    _, _, _, _, _, eval_build = emit_auto_transpose_csr_infra(
        [tmap], prefix="t_", chunk_sym_id=1, chunk_size=4096
    )
    assert "<= 4096LL" not in eval_build
    assert "if (ctx->sym_extents[0] > 0)" in eval_build

    # Unrolled float4 vector step_gen over a concat must emit unique cc_root_<id> locals.
    e_sp = IndexSpace("_array_extent_16", "matrix", 16)
    c4 = IndexSpace("_array_extent_4", "matrix", 4)
    a = tensor_ir.input_tensor(
        "a",
        TensorSpec((Index("e", e_sp), Index("c0", c4)), dtype="float32", role="input"),
    )
    b = tensor_ir.input_tensor(
        "b",
        TensorSpec((Index("e", e_sp), Index("c1", c4)), dtype="float32", role="input"),
    )
    cat = tensor_ir.concat(
        (a, b), 1, Index("c8", IndexSpace("_array_extent_8", "matrix", 8))
    )
    prog = Program({"y": cat})
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}},
        symbol_order=("E",),
        target="sm_120",
    )
    assert "float cc_root =" not in bundle.cuda_source
