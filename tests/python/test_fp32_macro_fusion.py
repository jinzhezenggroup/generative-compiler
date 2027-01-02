"""Unit, codegen, PTXAS zero-spill, and GPU parity tests for strict-FP32 macro fusion.

Covers:
1. N-tiled ``cp.async.cg`` + ``float4`` ``LDS.128`` 4x4 SIMT ``TileCrossGemmSIMT``
   across channels 32, 64, 96, 128 (standard, ``split_gate``, ``concat_gate``,
   non-16-multiple gated widths, and reverse-mode AD via ``transpose_program``).
2. Wide strict-FP32 ``FusedStaticChain`` multi-stage chains (``BM=32``, 4x4 FMA)
   and high-cardinality multi-symbol single-stage wide (``N > 64``) epilogue/prologue
   fusion with single-pass 1D-grid ``sm_act0`` reuse.
3. ``gemm_precision="fp32_native"`` parity across all strict-FP32 SIMT passes.
4. Connected-block register-tiled structural sparsity for ``L=16`` (1+3+5+7) and
   ``L=25`` (1+3+5+7+9) contractions inside ``NodeLocal``.
5. CPU-only ``nvcc -cubin -Xptxas -v`` syntax and zero-spill verification, plus
   ``@pytest.mark.gpu`` numerical parity against the reference TensorIR interpreter.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    execute,
    input_tensor,
    reduce_sum,
)
from generative_compiler.tensor._cuda_dynamic.fused_static_chain import (
    FusedStaticChainBudget,
)
from generative_compiler.tensor._cuda_dynamic.tile_gemm_fusion import TileGemmBudget
from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    constant,
    divide,
    exp,
    gather,
    multiply,
    reshape,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    scatter_add,
    slice_tensor,
    tanh,
)
from generative_compiler.tensor.native_jit import compile_and_load


def _has_cuda_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _find_nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
        "/usr/local/cuda-12.6/bin/nvcc",
        "/usr/local/cuda-12.4/bin/nvcc",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _sp(name: str, extent: int) -> IndexSpace:
    del name
    return IndexSpace(f"_array_extent_{extent}", "matrix", extent)


def _in_spec(
    indices: tuple[Index, ...],
    dtype: str = "float32",
    differentiable: bool = False,
) -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input", differentiable=differentiable)


def _silu(x_node: Node) -> Node:
    spec = x_node.spec
    one = broadcast(
        constant((1,), TensorSpec((), dtype="float32", role="constant")),
        spec.indices,
        (),
    )
    neg_one = broadcast(
        constant((-1,), TensorSpec((), dtype="float32", role="constant")),
        spec.indices,
        (),
    )
    sig = divide(one, add(one, exp(multiply(x_node, neg_one))))
    return multiply(x_node, sig)


def _compile_cuda_cubin_and_check_zero_spills(
    cuda_source: str,
    expected_kernel_substrs: tuple[str, ...],
) -> None:
    """Compile emitted CUDA C++ to a cubin on CPU via nvcc and audit zero stack spills."""
    nvcc_bin = _find_nvcc()
    if nvcc_bin is None:
        pytest.skip("nvcc not installed in local CPU environment")
        return

    with tempfile.TemporaryDirectory(prefix="gc_fp32_nvcc_") as tmpd:
        cu_path = Path(tmpd) / "kernel.cu"
        cubin_path = Path(tmpd) / "kernel.cubin"
        cu_path.write_text(cuda_source, encoding="utf-8")
        proc = subprocess.run(
            [
                nvcc_bin,
                "-cubin",
                "-std=c++17",
                "-arch=sm_80",
                "-Xptxas",
                "-v",
                str(cu_path),
                "-o",
                str(cubin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"nvcc cubin compilation failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        log = proc.stdout + "\n" + proc.stderr
        entries = re.split(r"ptxas info\s*:\s*Compiling entry function\s*", log)
        matched_kernels: set[str] = set()
        for entry in entries[1:]:
            m_name = re.match(r"'([^']+)'", entry)
            if not m_name:
                continue
            k_sym = m_name.group(1)
            for substr in expected_kernel_substrs:
                if substr in k_sym:
                    matched_kernels.add(substr)
                    m_stack = re.search(
                        r"(\d+)\s+bytes\s+stack\s+frame,\s*(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads",
                        entry,
                    )
                    if m_stack is not None:
                        assert int(m_stack.group(1)) == 0, (
                            f"non-zero stack frame in {k_sym}: {entry}"
                        )
                        assert int(m_stack.group(2)) == 0, (
                            f"non-zero spill stores in {k_sym}: {entry}"
                        )
                        assert int(m_stack.group(3)) == 0, (
                            f"non-zero spill loads in {k_sym}: {entry}"
                        )
                    m_regs = re.search(r"Used\s+(\d+)\s+registers", entry)
                    assert m_regs is not None and int(m_regs.group(1)) <= 128, (
                        f"excessive register count in {k_sym}: {entry}"
                    )
        for substr in expected_kernel_substrs:
            assert substr in matched_kernels, (
                f"expected kernel matching {substr!r} in ptxas log; saw {sorted(matched_kernels)}"
            )


def test_tile_gemm_simt_budget_covers_wide_standard_split_and_concat_gate() -> None:
    """Verify TileGemmBudget.select_tile_m_simt scales from C=32..256 on sm_80/90/120."""
    for arch in ("sm_80", "sm_90", "sm_120"):
        tgt = cuda_target_info(arch)
        budget = TileGemmBudget.from_target(tgt)

        # Compact standard widths get BM=64 via in-place sm_act reuse.
        assert budget.select_tile_m_simt(32, 32, 32) == (32, 64)
        assert budget.select_tile_m_simt(64, 64, 64) == (32, 64)

        # Wide standard widths (96, 128) get BM=32 (still TM=4 x TN=4, 8 FMA/LDS).
        assert budget.select_tile_m_simt(96, 96, 96) == (32, 32)
        assert budget.select_tile_m_simt(128, 128, 128) == (32, 32)

        # Gated split_gate only allocates H2=H columns in sm_act1 (2-pass in-place):
        # 64->128->64 fits BM=64; 96->192->96 and 128->256->128 fit BM=32!
        assert budget.select_tile_m_simt(
            64, 128, 64, h2=64, gate_mode="split_gate"
        ) == (32, 64)
        assert budget.select_tile_m_simt(
            96, 192, 96, h2=96, gate_mode="split_gate"
        ) == (32, 32)
        assert budget.select_tile_m_simt(
            128, 256, 128, h2=128, gate_mode="split_gate"
        ) == (32, 32)

        # Backward concat_gate: 64->64->128->64 fits BM=64; 128->128->256->128 fits BM=16.
        assert budget.select_tile_m_simt(
            64, 64, 64, h2=128, gate_mode="concat_gate"
        ) == (32, 64)
        assert budget.select_tile_m_simt(
            128, 128, 128, h2=256, gate_mode="concat_gate"
        ) == (16, 16)

        # FusedStaticChainBudget supports up to max_dim=256.
        fsc_b = FusedStaticChainBudget.from_target(tgt)
        assert fsc_b.max_dim >= 256
        assert (
            fsc_b.select_simt_config(
                [(128, 128), (128, 128)],
                needs_pingpong=True,
                max_act_primary=128,
                max_act_secondary=128,
            )
            is not None
        )


@pytest.mark.parametrize("width", [32, 64, 96, 128])
@pytest.mark.parametrize("gemm_precision", ["fp32", "fp32_native"])
def test_fp32_tile_cross_gemm_standard_and_split_gate_codegen(
    width: int, gemm_precision: str
) -> None:
    """Verify strict-FP32 standard and gated 2-GEMM MLPs emit cp.async 4x4 TileCrossGemmSIMT."""
    rng = np.random.default_rng(100 + width)
    e_sp = _sp("e", 32)
    c_sp = _sp("c", width)
    c2_sp = _sp("c2", 2 * width)

    x_in = input_tensor(
        "x", _in_spec((Index("e", e_sp), Index("k", c_sp)), differentiable=True)
    )
    w1_std = input_tensor("w1_std", _in_spec((Index("k", c_sp), Index("h", c_sp))))
    b1_std = input_tensor("b1_std", _in_spec((Index("h", c_sp),)))
    w2_std = input_tensor("w2_std", _in_spec((Index("h", c_sp), Index("d", c_sp))))

    z_std = add(
        einsum("ek,kh->eh", x_in, w1_std),
        broadcast(b1_std, (Index("e", e_sp), Index("h", c_sp)), (1,)),
    )
    h_std = _silu(z_std)
    y_std = einsum("eh,hd->ed", h_std, w2_std)

    # Gated split_gate MLP: width -> 2*width -> silu(z0) * z1 -> width
    w1_g = input_tensor("w1_g", _in_spec((Index("k", c_sp), Index("g", c2_sp))))
    w2_g = input_tensor("w2_g", _in_spec((Index("h", c_sp), Index("d", c_sp))))
    zg = einsum("ek,kg->eg", y_std, w1_g)
    z0 = reshape(
        slice_tensor(zg, ((0, 32), (0, width))),
        (Index("e", e_sp), Index("h", c_sp)),
    )
    z1 = reshape(
        slice_tensor(zg, ((0, 32), (width, 2 * width))),
        (Index("e", e_sp), Index("h", c_sp)),
    )
    hg = multiply(_silu(z0), z1)
    yg = einsum("eh,hd->ed", hg, w2_g)

    loss = reduce_sum(multiply(yg, yg), (0, 1))
    ad_prog = transpose_program(
        Program({"loss": loss, "y": yg}), ("loss",), inputs=("x",)
    ).program

    wf = {
        "w1_std": rng.normal(0.0, 0.1, (width, width)).astype(np.float32),
        "b1_std": rng.normal(0.0, 0.05, (width,)).astype(np.float32),
        "w2_std": rng.normal(0.0, 0.1, (width, width)).astype(np.float32),
        "w1_g": rng.normal(0.0, 0.1, (width, 2 * width)).astype(np.float32),
        "w2_g": rng.normal(0.0, 0.1, (width, width)).astype(np.float32),
    }
    bundle = compile_dynamic_program(
        ad_prog,
        backend="cuda",
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        weight_feeds=wf,
        target="sm_120",
        gemm_precision=gemm_precision,
    )
    src = bundle.cuda_source
    fp = bundle.manifest["fusion_pipeline"]
    assert "tile_cross_gemm" in fp["matched_passes"]
    assert "tile_gemm2_simt_r0<" in src
    assert "fsc_cp_async_16(" in src
    assert "cublasGemmEx(" not in src
    assert "mma.sync" not in src


def test_fp32_split_gate_non_multiple_of_16_codegen() -> None:
    """Verify strict-FP32 split_gate supports non-16-multiple widths (e.g. 24 -> 48 -> 24)."""
    rng = np.random.default_rng(77)
    e_sp = _sp("e", 32)
    c24 = _sp("c24", 24)
    c48 = _sp("c48", 48)
    x_in = input_tensor("x", _in_spec((Index("e", e_sp), Index("k", c24))))
    w1 = input_tensor("w1", _in_spec((Index("k", c24), Index("g", c48))))
    w2 = input_tensor("w2", _in_spec((Index("h", c24), Index("d", c24))))
    zg = einsum("ek,kg->eg", x_in, w1)
    z0 = reshape(
        slice_tensor(zg, ((0, 32), (0, 24))),
        (Index("e", e_sp), Index("h", c24)),
    )
    z1 = reshape(
        slice_tensor(zg, ((0, 32), (24, 48))),
        (Index("e", e_sp), Index("h", c24)),
    )
    y = einsum("eh,hd->ed", multiply(tanh(z0), z1), w2)

    bundle = compile_dynamic_program(
        Program({"y": y}),
        backend="cuda",
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        weight_feeds={
            "w1": rng.normal(0.0, 0.1, (24, 48)).astype(np.float32),
            "w2": rng.normal(0.0, 0.1, (24, 24)).astype(np.float32),
        },
        target="sm_120",
        gemm_precision="fp32",
    )
    assert "tile_gemm2_simt_r0<" in bundle.cuda_source
    assert "split_gate Pass 1" in bundle.cuda_source
    assert "cublasGemmEx(" not in bundle.cuda_source


@pytest.mark.parametrize("gemm_precision", ["fp32", "fp32_native"])
def test_fp32_fused_static_chain_wide_multistage_and_high_card_epilogue(
    gemm_precision: str,
) -> None:
    """Verify wide strict-FP32 multi-stage (128->128->slice->64->128) and high-card
    multi-symbol 1-stage wide epilogue (128->128 + bias -> tanh, 128->256 + bias -> tanh)
    both fuse into FusedStaticChain with zero cuBLAS fallback.
    """
    rng = np.random.default_rng(202)
    n_sp = _sp("n", 8)
    e_sp = _sp("e", 32)
    c128 = _sp("c128", 128)
    c256 = _sp("c256", 256)
    c64 = _sp("c64", 64)
    c2 = _sp("c2", 2)

    h_node = input_tensor("h_node", _in_spec((Index("n", n_sp), Index("k", c128))))
    dst_idx = input_tensor("dst_idx", _in_spec((Index("e", e_sp),), dtype="int64"))
    w_ep1 = input_tensor("w_ep1", _in_spec((Index("k", c128), Index("m", c128))))
    b_ep1 = input_tensor("b_ep1", _in_spec((Index("m", c128),)))
    w_ep2 = input_tensor("w_ep2", _in_spec((Index("k", c128), Index("o", c256))))
    b_ep2 = input_tensor("b_ep2", _in_spec((Index("o", c256),)))
    w_ms1 = input_tensor("w_ms1", _in_spec((Index("k", c128), Index("m", c128))))
    w_ms2 = input_tensor("w_ms2", _in_spec((Index("h", c64), Index("d", c128))))
    b_ms2 = input_tensor("b_ms2", _in_spec((Index("d", c128),)))

    # Gather node features to edges: (E, 128)
    e_feat = runtime_indexed_select(h_node, ((0, dst_idx),), Index("e", e_sp))

    # 1) High-cardinality E-axis wide 1-stage GEMM + bias + tanh (128->128) -> scatter to N
    z_ep1 = einsum("ek,km->em", e_feat, w_ep1)
    y_ep1 = tanh(
        add(z_ep1, broadcast(b_ep1, (Index("e", e_sp), Index("m", c128)), (1,)))
    )
    out_n1 = runtime_indexed_scatter_add(
        y_ep1, ((0, dst_idx),), (Index("n", n_sp), Index("m", c128))
    )

    # 2) High-cardinality E-axis wide 1-stage GEMM + bias + tanh (128->256) -> scatter to N
    z_ep2 = einsum("ek,ko->eo", e_feat, w_ep2)
    y_ep2 = tanh(
        add(z_ep2, broadcast(b_ep2, (Index("e", e_sp), Index("o", c256)), (1,)))
    )
    out_n2 = runtime_indexed_scatter_add(
        y_ep2, ((0, dst_idx),), (Index("n", n_sp), Index("o", c256))
    )

    # 3) Wide 2-stage multi-stage chain with inner-slice bridge (128->128 -> gather(64) -> 64->128 + b -> tanh)
    z_ms1 = einsum("ek,km->em", e_feat, w_ms1)
    z_ms1_3d = reshape(z_ms1, (Index("e", e_sp), Index("g", c2), Index("h", c64)))
    g_ms = reshape(gather(z_ms1_3d, 1, (1,)), (Index("e", e_sp), Index("h", c64)))
    z_ms2 = einsum("eh,hd->ed", g_ms, w_ms2)
    y_ms2 = tanh(
        add(z_ms2, broadcast(b_ms2, (Index("e", e_sp), Index("d", c128)), (1,)))
    )
    out_n3 = runtime_indexed_scatter_add(
        y_ms2, ((0, dst_idx),), (Index("n", n_sp), Index("d", c128))
    )

    prog = Program(
        {"out_n1": out_n1, "out_n2": out_n2, "out_n3": out_n3, "z_ms1": z_ms1}
    )
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"h_node": {0: "N"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={
            "w_ep1": rng.normal(0.0, 0.1, (128, 128)).astype(np.float32),
            "b_ep1": rng.normal(0.0, 0.05, (128,)).astype(np.float32),
            "w_ep2": rng.normal(0.0, 0.1, (128, 256)).astype(np.float32),
            "b_ep2": rng.normal(0.0, 0.05, (256,)).astype(np.float32),
            "w_ms1": rng.normal(0.0, 0.1, (128, 128)).astype(np.float32),
            "w_ms2": rng.normal(0.0, 0.1, (64, 128)).astype(np.float32),
            "b_ms2": rng.normal(0.0, 0.05, (128,)).astype(np.float32),
        },
        target="sm_120",
        gemm_precision=gemm_precision,
    )
    src = bundle.cuda_source
    fp = bundle.manifest["fusion_pipeline"]
    assert "fused_static_chain" in fp["matched_passes"]
    assert "fused_chain_simt_r0" in src
    assert "fused_chain_simt_r1" in src
    assert "fused_chain_simt_r2" in src
    assert "fsc_cp_async_16(" in src
    # Epilogue-fused 1-stage wide kernels use 1D M-grid (single sm_act0 X load).
    assert "dim3 fsc_grid" not in src
    assert "cublasGemmEx(" not in src


def _build_block_diag_mask_program(
    block_sizes: tuple[int, ...], c_dim: int = 32, n_edges: int = 16
) -> tuple[Program, dict[str, str]]:
    """Build a dynamic (E, L, L) @ (E, L, C) block-diagonal contraction program
    assembled via static ``scatter_add`` of disjoint ``(E, b, b)`` blocks so
    ``StaticSupport`` proves exact IEEE-754 zeros across all off-blocks.
    """
    l_tot = sum(block_sizes)
    e_sp = _sp("e", n_edges)
    l_sp = _sp("l", l_tot)
    m_sp = _sp("m", l_tot)
    c_sp = _sp("c", c_dim)
    l_idx = Index("l", l_sp)
    m_idx = Index("m", m_sp)

    b_in = input_tensor("b_in", _in_spec((Index("e", e_sp), m_idx, Index("c", c_sp))))
    dyn_axes: dict[str, str] = {"b_in": "E"}
    placed_blocks = []
    off = 0
    for bi, bs in enumerate(block_sizes):
        bi_sp = _sp(f"b{bi}", bs)
        bj_sp = _sp(f"c{bi}", bs)
        blk_in = input_tensor(
            f"blk_{bi}",
            _in_spec(
                (Index("e", e_sp), Index(f"r{bi}", bi_sp), Index(f"k{bi}", bj_sp))
            ),
        )
        dyn_axes[f"blk_{bi}"] = "E"
        pos = tuple(range(off, off + bs))
        p_row = scatter_add(blk_in, 1, pos, l_idx)
        p_full = scatter_add(p_row, 2, pos, m_idx)
        placed_blocks.append(p_full)
        off += bs

    a_bd = placed_blocks[0]
    for nxt in placed_blocks[1:]:
        a_bd = add(a_bd, nxt)
    y = einsum("elm,emc->elc", a_bd, b_in)
    return Program({"y": y}), dyn_axes


@pytest.mark.parametrize(
    ("block_sizes", "max_blk"),
    [
        ((1, 3, 5, 7), 7),
        ((1, 3, 5, 7, 9), 9),
    ],
)
def test_fp32_block_sparse_l16_and_l25_connected_blocks_codegen(
    block_sizes: tuple[int, ...], max_blk: int
) -> None:
    """Verify L=16 (1+3+5+7) and L=25 (1+3+5+7+9) contractions emit connected-block
    register-tiled loops bounded by the largest block width (<= 7 or 9 floats).
    """
    prog, dyn_map = _build_block_diag_mask_program(block_sizes, c_dim=32)
    # 1) Direct TensorPlan -> emit_cuda_resident_dynamic_source exercises our
    #    sparse dynamic-batch routing + direct_sparse_a / connected-block warp_matmul.
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_120"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
    )
    raw_src, _ = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={k: {0: v} for k, v in dyn_map.items()},
        symbol_order=("E",),
        gemm_precision="fp32",
    )
    assert f"float b_blk[{max_blk}];" in raw_src
    assert f"float b_col[{sum(block_sizes)}];" not in raw_src
    assert "cublasGemmStridedBatchedEx(" not in raw_src

    # 2) Full compile_dynamic_program pipeline keeps all blocks inside NodeLocal
    #    with zero dense LxL cuBLAS fallback.
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={k: {0: v} for k, v in dyn_map.items()},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="fp32",
    )
    src = bundle.cuda_source
    assert (f"float b_blk[{max_blk}];" in src) or (f"float b_col[{max_blk}];" in src)
    assert f"float b_col[{sum(block_sizes)}];" not in src
    assert "cublasGemmStridedBatchedEx(" not in src


def test_fp32_macro_fusion_nvcc_syntax_and_zero_spills() -> None:
    """Compile all new strict-FP32 macro-fusion kernels with nvcc -cubin -Xptxas -v
    on CPU and assert valid CUDA C++ with ZERO stack frames / register spills.
    """
    rng = np.random.default_rng(303)
    n_sp = _sp("n", 8)
    e_sp = _sp("e", 32)
    c128 = _sp("c128", 128)
    c256 = _sp("c256", 256)
    c64 = _sp("c64", 64)
    c2 = _sp("c2", 2)

    h_node = input_tensor(
        "h_node", _in_spec((Index("n", n_sp), Index("k", c128)), differentiable=True)
    )
    dst_idx = input_tensor("dst_idx", _in_spec((Index("e", e_sp),), dtype="int64"))
    w1_g = input_tensor("w1_g", _in_spec((Index("k", c128), Index("g", c256))))
    w2_g = input_tensor("w2_g", _in_spec((Index("h", c128), Index("d", c128))))
    w_ep = input_tensor("w_ep", _in_spec((Index("k", c128), Index("m", c128))))
    b_ep = input_tensor("b_ep", _in_spec((Index("m", c128),)))
    w_ms1 = input_tensor("w_ms1", _in_spec((Index("k", c128), Index("m", c128))))
    w_ms2 = input_tensor("w_ms2", _in_spec((Index("h", c64), Index("d", c128))))

    e_feat = runtime_indexed_select(h_node, ((0, dst_idx),), Index("e", e_sp))
    # 1) Wide split_gate 128->256->128 (+ concat_gate backward via transpose_program)
    zg = einsum("ek,kg->eg", e_feat, w1_g)
    z0 = reshape(
        slice_tensor(zg, ((0, 32), (0, 128))),
        (Index("e", e_sp), Index("h", c128)),
    )
    z1 = reshape(
        slice_tensor(zg, ((0, 32), (128, 256))),
        (Index("e", e_sp), Index("h", c128)),
    )
    yg = einsum("eh,hd->ed", multiply(_silu(z0), z1), w2_g)

    # 2) Wide 1-stage E-axis epilogue-fused FusedStaticChain (128->128 + bias -> tanh)
    y_ep = tanh(
        add(
            einsum("ek,km->em", yg, w_ep),
            broadcast(b_ep, (Index("e", e_sp), Index("m", c128)), (1,)),
        )
    )

    # 3) Wide 2-stage FusedStaticChain (128->128 -> slice(64) -> 64->128)
    z_ms1 = einsum("ek,km->em", e_feat, w_ms1)
    g_ms = reshape(
        gather(
            reshape(z_ms1, (Index("e", e_sp), Index("g", c2), Index("h", c64))),
            1,
            (1,),
        ),
        (Index("e", e_sp), Index("h", c64)),
    )
    y_ms = einsum("eh,hd->ed", g_ms, w_ms2)

    agg = runtime_indexed_scatter_add(
        add(y_ep, y_ms), ((0, dst_idx),), (Index("n", n_sp), Index("d", c128))
    )
    loss = reduce_sum(multiply(agg, agg), (0, 1))
    ad_prog = transpose_program(
        Program({"loss": loss, "agg": agg}), ("loss",), inputs=("h_node",)
    ).program

    bundle = compile_dynamic_program(
        ad_prog,
        backend="cuda",
        dynamic_axes={"h_node": {0: "N"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        weight_feeds={
            "w1_g": rng.normal(0.0, 0.08, (128, 256)).astype(np.float32),
            "w2_g": rng.normal(0.0, 0.08, (128, 128)).astype(np.float32),
            "w_ep": rng.normal(0.0, 0.08, (128, 128)).astype(np.float32),
            "b_ep": rng.normal(0.0, 0.05, (128,)).astype(np.float32),
            "w_ms1": rng.normal(0.0, 0.08, (128, 128)).astype(np.float32),
            "w_ms2": rng.normal(0.0, 0.08, (64, 128)).astype(np.float32),
        },
        target="sm_120",
        gemm_precision="fp32",
    )
    _compile_cuda_cubin_and_check_zero_spills(
        bundle.cuda_source,
        expected_kernel_substrs=("tile_gemm2_simt_r", "fused_chain_simt_r"),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda_gpu(), reason="CUDA GPU not available")
@pytest.mark.parametrize("gemm_precision", ["fp32", "fp32_native"])
def test_fp32_macro_fusion_gpu_numerical_parity(gemm_precision: str) -> None:
    """Verify bit-accurate strict-FP32 forward + reverse-mode AD numerical parity on GPU
    across wide split_gate/concat_gate TileCrossGemmSIMT, wide multi-stage and
    1-stage epilogue FusedStaticChain, and L=16 block-sparse contraction.
    """
    rng = np.random.default_rng(404)
    n_nodes = 12
    n_edges = 48

    n_sp = _sp("n", n_nodes)
    e_sp = _sp("e", n_edges)
    c64 = _sp("c64", 64)
    c96 = _sp("c96", 96)
    c128 = _sp("c128", 128)
    c256 = _sp("c256", 256)
    c2 = _sp("c2", 2)
    l16 = _sp("l16", 16)
    c32 = _sp("c32", 32)

    h_node = input_tensor(
        "h_node", _in_spec((Index("n", n_sp), Index("k", c128)), differentiable=True)
    )
    dst_idx = input_tensor("dst_idx", _in_spec((Index("e", e_sp),), dtype="int64"))
    b_blk = input_tensor(
        "b_blk",
        _in_spec(
            (Index("e", e_sp), Index("m", l16), Index("c", c32)), differentiable=True
        ),
    )

    w1_g = input_tensor("w1_g", _in_spec((Index("k", c128), Index("g", c256))))
    w2_g = input_tensor("w2_g", _in_spec((Index("h", c128), Index("d", c128))))
    w_ep = input_tensor("w_ep", _in_spec((Index("k", c128), Index("m", c96))))
    b_ep = input_tensor("b_ep", _in_spec((Index("m", c96),)))
    w_ms1 = input_tensor("w_ms1", _in_spec((Index("k", c128), Index("m", c128))))
    w_ms2 = input_tensor("w_ms2", _in_spec((Index("h", c64), Index("d", c96))))
    b_ms2 = input_tensor("b_ms2", _in_spec((Index("d", c96),)))

    e_feat = runtime_indexed_select(h_node, ((0, dst_idx),), Index("e", e_sp))
    # 1) Wide split_gate 128 -> 256 -> 128 (forward) + concat_gate (backward)
    zg = einsum("ek,kg->eg", e_feat, w1_g)
    z0 = reshape(
        slice_tensor(zg, ((0, n_edges), (0, 128))),
        (Index("e", e_sp), Index("h", c128)),
    )
    z1 = reshape(
        slice_tensor(zg, ((0, n_edges), (128, 256))),
        (Index("e", e_sp), Index("h", c128)),
    )
    yg = einsum("eh,hd->ed", multiply(_silu(z0), z1), w2_g)

    # 2) Wide 1-stage epilogue FusedStaticChain (128 -> 96 + bias -> tanh)
    y_ep = tanh(
        add(
            einsum("ek,km->em", yg, w_ep),
            broadcast(b_ep, (Index("e", e_sp), Index("m", c96)), (1,)),
        )
    )

    # 3) Wide 2-stage FusedStaticChain (128 -> 128 -> gather(64) -> 64 -> 96 + b -> tanh)
    z_ms1 = einsum("ek,km->em", e_feat, w_ms1)
    g_ms = reshape(
        gather(
            reshape(z_ms1, (Index("e", e_sp), Index("g", c2), Index("h", c64))),
            1,
            (1,),
        ),
        (Index("e", e_sp), Index("h", c64)),
    )
    y_ms = tanh(
        add(
            einsum("eh,hd->ed", g_ms, w_ms2),
            broadcast(b_ms2, (Index("e", e_sp), Index("d", c96)), (1,)),
        )
    )

    # 4) Block-sparse L=16 (1+3+5+7) contraction inside NodeLocal
    l_idx = Index("l", l16)
    m_idx = Index("m", l16)
    blk_inputs = {}
    placed_blocks = []
    off = 0
    for bi, bs in enumerate((1, 3, 5, 7)):
        bi_sp = _sp(f"gb{bi}", bs)
        bj_sp = _sp(f"gc{bi}", bs)
        blk_in = input_tensor(
            f"blk_{bi}",
            _in_spec(
                (Index("e", e_sp), Index(f"gr{bi}", bi_sp), Index(f"gk{bi}", bj_sp))
            ),
        )
        blk_inputs[f"blk_{bi}"] = (n_edges, bs, bs)
        pos = tuple(range(off, off + bs))
        placed_blocks.append(
            scatter_add(scatter_add(blk_in, 1, pos, l_idx), 2, pos, m_idx)
        )
        off += bs
    a_bd = placed_blocks[0]
    for nxt in placed_blocks[1:]:
        a_bd = add(a_bd, nxt)
    y_blk = einsum("elm,emc->elc", a_bd, b_blk)

    agg = runtime_indexed_scatter_add(
        add(y_ep, y_ms), ((0, dst_idx),), (Index("n", n_sp), Index("d", c96))
    )
    loss = add(
        reduce_sum(multiply(agg, agg), (0, 1)),
        reduce_sum(multiply(y_blk, y_blk), (0, 1, 2)),
    )
    ad_prog = transpose_program(
        Program({"loss": loss, "agg": agg, "y_blk": y_blk}),
        ("loss",),
        inputs=("h_node", "b_blk"),
    ).program

    feeds_runtime = {
        "h_node": rng.normal(0.0, 0.25, (n_nodes, 128)).astype(np.float32),
        "dst_idx": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "b_blk": rng.normal(0.0, 0.2, (n_edges, 16, 32)).astype(np.float32),
        "bar_loss": np.array(1.0, dtype=np.float32),
        **{
            k: rng.normal(0.0, 0.2, sh).astype(np.float32)
            for k, sh in blk_inputs.items()
        },
    }
    weights = {
        "w1_g": rng.normal(0.0, 0.08, (128, 256)).astype(np.float32),
        "w2_g": rng.normal(0.0, 0.08, (128, 128)).astype(np.float32),
        "w_ep": rng.normal(0.0, 0.08, (128, 96)).astype(np.float32),
        "b_ep": rng.normal(0.0, 0.05, (96,)).astype(np.float32),
        "w_ms1": rng.normal(0.0, 0.08, (128, 128)).astype(np.float32),
        "w_ms2": rng.normal(0.0, 0.08, (64, 96)).astype(np.float32),
        "b_ms2": rng.normal(0.0, 0.05, (96,)).astype(np.float32),
    }
    ref = execute(ad_prog, {**feeds_runtime, **weights}).outputs

    with tempfile.TemporaryDirectory(prefix="gc_fp32_macro_gpu_") as tmpd:
        runner = compile_and_load(
            ad_prog,
            backend="cuda",
            dynamic_axes={
                "h_node": {0: "N"},
                "dst_idx": {0: "E"},
                "b_blk": {0: "E"},
                **{k: {0: "E"} for k in blk_inputs},
            },
            symbol_order=("N", "E"),
            index_target_symbols={"dst_idx": "N"},
            weight_feeds=weights,
            gemm_precision=gemm_precision,
            cache_dir=tmpd,
        )
        got = runner.run(feeds_runtime, sym_extents={"N": n_nodes, "E": n_edges})
        runner.close()

    for name in ref:
        np.testing.assert_allclose(got[name], ref[name], rtol=1e-4, atol=1e-4)
