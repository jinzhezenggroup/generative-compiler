"""Tests for Tile IR N/K-tiled wide-H MMA, sym_factor > 1 fusion, and L2-safe vertical merge."""

from __future__ import annotations

from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import Program, einsum
from generative_compiler.tensor._cuda_dynamic.tile_gemm_fusion import (
    TileGemmBudget,
)
from generative_compiler.tensor.dynamic_compile import (
    compile_dynamic_program,
    cuda_target_info,
)
from generative_compiler.tensor.ir import concat, multiply


def test_nk_tiled_budget_unlocks_wide_hidden_dims() -> None:
    """Verify TileGemmBudget.select_tile_m_nk_tiled accepts H=128..256 within target limits."""
    target = cuda_target_info("sm_120")
    budget = TileGemmBudget.from_target(target)
    # Single-pass rejects H=128/192/256 because acc_regs exceeds register budget.
    assert budget.select_tile_m(128, 128, 128) is None
    assert budget.select_tile_m(192, 192, 192) is None
    assert budget.select_tile_m(256, 256, 256) is None
    # N/K-tiled bounds acc_regs <= 32 and weight SMEM to ~9 KiB, unlocking wide dims.
    assert budget.select_tile_m_nk_tiled(96, 96, 96) is not None
    assert budget.select_tile_m_nk_tiled(128, 128, 128) is not None
    assert budget.select_tile_m_nk_tiled(192, 192, 192) is not None
    assert budget.select_tile_m_nk_tiled(256, 256, 256) is not None
    # Split-gate 256 -> 512 -> 256 -> 256 fits with h2=256.
    assert budget.select_tile_m_nk_tiled(256, 512, 256, h2=256) is not None


def test_nk_tiled_bf16_emission_standard_split_and_concat_gate() -> None:
    """Verify wide-H=128 standard, split-gate (256->128), and concat-gate (128->256) emit N/K-tiled MMA."""
    # 1) Standard wide 128 -> 128 -> 128
    tr = ArrayApiTracer()
    x = tr.register_input("x", (32, 128), dtype="float32")
    w1 = tr.register_input("w1", (128, 128), dtype="float32")
    w2 = tr.register_input("w2", (128, 128), dtype="float32")
    z = tr.matmul(x, w1)
    act = tr.multiply(z, tr.tanh(z))
    y = tr.matmul(act, w2)
    bundle = compile_dynamic_program(
        Program({"y": y.node}),
        backend="cuda",
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    assert "tile_gemm2_r0<" in bundle.cuda_source
    assert "sm_x[BM *" in bundle.cuda_source
    assert "sm_h[BM *" in bundle.cuda_source
    assert "cublasGemmEx(" not in bundle.cuda_source

    # 2) Wide split-gate forward (128 -> 256 -> 128 -> 128) + concat-gate backward (128 -> 128 -> 256 -> 128)
    tr2 = ArrayApiTracer()
    xg = tr2.register_input("x", (32, 128), dtype="float32")
    dy = tr2.register_input("dy", (32, 128), dtype="float32")
    w1g = tr2.register_input("w1", (128, 256), dtype="float32")
    w2g = tr2.register_input("w2", (128, 128), dtype="float32")
    zg = tr2.matmul(xg, w1g)
    z0 = zg[:, :128]
    z1 = zg[:, 128:]
    hg = tr2.multiply(tr2.tanh(z0), z1)
    yg = tr2.matmul(hg, w2g)
    dh = einsum("ek,nk->en", tr2.multiply(yg, dy).node, w2g.node)
    dz0 = multiply(dh, z1.node)
    dz1 = multiply(dh, tr2.subtract(1.0, tr2.multiply(z0, z0)).node)
    dz = concat((dz0, dz1), 1, zg.node.spec.indices[1])
    dx = einsum("ek,nk->en", dz, w1g.node)
    bundle_g = compile_dynamic_program(
        Program({"y": yg.node, "dx": dx}),
        backend="cuda",
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    assert "tile_gemm2_r0<" in bundle_g.cuda_source
    assert "tile_gemm2_r1<" in bundle_g.cuda_source
    assert bundle_g.cuda_source.count("sm_x[BM *") >= 2
    assert "cublasGemmEx(" not in bundle_g.cuda_source


def test_sym_factor_gt1_fusion_bf16_and_simt_fp32() -> None:
    """Verify (E, 2, 64) reshaped to (E*2, 64) 2-GEMM chain fuses for both BF16 and FP32 SIMT."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 2, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    b1 = tr.register_input("b1", (64,), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    x2 = tr.reshape(x, (32, 64))
    z = tr.add(tr.matmul(x2, w1), b1)
    act = tr.multiply(z, tr.tanh(z))
    y = tr.matmul(act, w2)
    prog = Program({"y": y.node})

    for prec, expected_tok in (
        ("bf16", "tile_gemm2_r0<"),
        ("fp32", "tile_gemm2_simt_r0<"),
    ):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"x": {0: "E"}},
            symbol_order=("E",),
            target="sm_120",
            gemm_precision=prec,
        )
        assert expected_tok in bundle.cuda_source
        assert "ctx->sym_extents[0] * 2LL" in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source
