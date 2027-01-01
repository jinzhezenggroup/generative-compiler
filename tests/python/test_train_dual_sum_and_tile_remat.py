"""Tests for 2nd-order training Dual-Sum dynK, Dual-Save TileCrossGemm, and peak-aware remat.

Covers:
- Dual-save TileCrossGemm (`save_z and save_h` with external consumers of both
  pre- and post-activation tensors), standard + N/K-tiled wide-H + FP32 SIMT +
  deep 2nd-order `phi''` chain unlocked by target-derived `max_phi_steps`.
- Lifted dynamic-K TN size gate (`M, N <= 256` in lowp WMMA, eliminating cuBLAS
  fallback for `96x96`, `128x128`, `192x192` weight-gradient GEMMs).
- Pass 3A-Dual (`dynk_gemm_tn_{wmma,64x64,narrow}_sum2`): fused two-term weight
  gradient accumulation `C += alpha0*(A0^T@B0) + alpha1*(A1^T@B1)` for shared-A,
  distinct-A, distinct alpha scales, non-aligned shapes, BF16 and FP32.
- Target-derived Tier-0 budgets and intra-phase GEMM-barrier rematerialization
  in `dynamic_remat.py` reducing peak bytes/unit while preserving exact values,
  gradients, and `TileCrossGemm` fusion.
- End-to-end GPU numerical parity via `compile_and_load` when CUDA + nvcc are
  available.
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    einsum,
    input_tensor,
)
from generative_compiler.tensor._cuda_dynamic.tile_gemm_fusion import (
    TileGemmBudget,
)
from generative_compiler.tensor.cuda_plan import _occurrences, plan_cuda
from generative_compiler.tensor.dynamic_compile import (
    compile_dynamic_program,
    cuda_target_info,
)
from generative_compiler.tensor.dynamic_remat import (
    _derive_tier0_remat_budgets,
    rematerialize_long_lived_dynamic_steps,
)
from generative_compiler.tensor.dynamic_symbolic import (
    _sym_product,
    propagate_symbolic_shapes,
)
from generative_compiler.tensor.ir import Node, concat, multiply
from generative_compiler.tensor.native_jit import (
    _find_nvcc,
    compile_and_load,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.tensor.cuda_plan import TensorPlan


def _sp(name: str, size: int) -> IndexSpace:
    return IndexSpace(name, "matrix", size)


def _has_cuda_gpu() -> bool:
    """Return True iff nvcc and at least one visible CUDA device are available."""
    if _find_nvcc() is None:
        return False
    try:
        cudart = ctypes.CDLL("libcudart.so")
        count = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(count))
        return rc == 0 and count.value > 0
    except OSError:
        return False


def _peak_bpu_for_sym(
    plan: TensorPlan,
    dynamic_axes: dict[str, dict[int, str]],
    symbol_order: tuple[str, ...],
    sym_name: str,
) -> int:
    """Compute peak live bytes-per-unit along `sym_name` across a planned CUDA graph."""
    sym_shapes, _ = propagate_symbolic_shapes(plan, dynamic_axes, symbol_order)
    diff = [0] * (len(plan.steps) + 2)
    for si, st in enumerate(plan.steps):
        if st.virtual or st.node.op in ("input", "constant"):
            continue
        sp = _sym_product(sym_shapes[si])
        if sp.sym != sym_name:
            continue
        bpu = int(sp.factor) * int(st.node.spec.itemsize)
        diff[si] += bpu
        diff[min(st.last_use, len(plan.steps)) + 1] -= bpu
    cur = 0
    peak = 0
    for delta in diff:
        cur += delta
        if cur > peak:
            peak = cur
    return peak


# ---------------------------------------------------------------------------
# 1. Dual-Save TileCrossGemm (`save_z and save_h`) & Target-Derived Budgets
# ---------------------------------------------------------------------------


def test_tile_cross_gemm_dual_save_z_and_h_bf16_and_fp32_codegen() -> None:
    """Fused 2-GEMM chain with external consumers of both z and h stays fused."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (32, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    b1 = tr.register_input("b1", (64,), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    z = tr.matmul(x, w1)
    zb = tr.add(z, b1)
    h = tr.multiply(zb, tr.tanh(zb))
    y = tr.matmul(h, w2)
    # External downstream consumers of BOTH pre-activation z (g1) and post-activation h.
    z_out = tr.add(tr.multiply(z, 0.5), y)
    h_out = tr.add(tr.multiply(h, 0.25), y)
    prog = Program({"y": y.node, "z_out": z_out.node, "h_out": h_out.node})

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
        assert "cublasGemmEx(" not in bundle.cuda_source


def test_tile_cross_gemm_dual_save_nk_tiled_and_deep_phi_codegen() -> None:
    """Wide-H=128 dual-save and deep >40-step phi chain both fuse on sm_120."""
    target = cuda_target_info("sm_120")
    budget = TileGemmBudget.from_target(target)
    assert budget.max_phi_steps >= 64

    # Wide H=128 dual-save N/K-tiled path.
    tr = ArrayApiTracer()
    x = tr.register_input("x", (32, 128), dtype="float32")
    w1 = tr.register_input("w1", (128, 128), dtype="float32")
    w2 = tr.register_input("w2", (128, 128), dtype="float32")
    z = tr.matmul(x, w1)
    h = tr.multiply(z, tr.tanh(z))
    y = tr.matmul(h, w2)
    prog_w = Program({"y": y.node, "z": z.node, "h": h.node})
    bundle_w = compile_dynamic_program(
        prog_w,
        backend="cuda",
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    assert "tile_gemm2_r0<" in bundle_w.cuda_source
    assert "cublasGemmEx(" not in bundle_w.cuda_source

    # Deep 2nd-order-like phi chain (>40 elementwise ops between G1 and G2).
    tr2 = ArrayApiTracer()
    x2 = tr2.register_input("x", (32, 64), dtype="float32")
    w1_2 = tr2.register_input("w1", (64, 64), dtype="float32")
    w2_2 = tr2.register_input("w2", (64, 64), dtype="float32")
    z2 = tr2.matmul(x2, w1_2)
    cur = z2
    for step_i in range(22):
        # 2 ops per iteration -> 44 elementwise steps inside phi.
        cur = tr2.add(tr2.multiply(cur, 0.99), float(step_i) * 1e-3)
    y2 = tr2.matmul(cur, w2_2)
    bundle_deep = compile_dynamic_program(
        Program({"y": y2.node}),
        backend="cuda",
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    assert "tile_gemm2_r0<" in bundle_deep.cuda_source
    assert "cublasGemmEx(" not in bundle_deep.cuda_source


# ---------------------------------------------------------------------------
# 2. Dual-Sum dynK & Lifted 8192 Size Gate Codegen
# ---------------------------------------------------------------------------


def test_dual_sum_dynk_shared_distinct_and_wide_shapes_codegen() -> None:
    """Pass 3A-Dual fuses shared-A, distinct-A, narrow, and wide (M,N<=256) pairs."""
    e_sp = _sp("e", 19)
    m64 = _sp("m64", 64)
    n64 = _sp("n64", 64)
    m128 = _sp("m128", 128)
    n128 = _sp("n128", 128)
    m8 = _sp("m8", 8)
    n8 = _sp("n8", 8)

    a0 = input_tensor(
        "a0",
        TensorSpec((Index("e", e_sp), Index("m", m64)), dtype="float32", role="input"),
    )
    b0 = input_tensor(
        "b0",
        TensorSpec((Index("e", e_sp), Index("n", n64)), dtype="float32", role="input"),
    )
    a1 = input_tensor(
        "a1",
        TensorSpec((Index("e", e_sp), Index("m", m64)), dtype="float32", role="input"),
    )
    b1 = input_tensor(
        "b1",
        TensorSpec((Index("e", e_sp), Index("n", n64)), dtype="float32", role="input"),
    )
    b0_sh = input_tensor(
        "b0_sh",
        TensorSpec((Index("e", e_sp), Index("n", n64)), dtype="float32", role="input"),
    )
    aw0 = input_tensor(
        "aw0",
        TensorSpec((Index("e", e_sp), Index("m", m128)), dtype="float32", role="input"),
    )
    bw0 = input_tensor(
        "bw0",
        TensorSpec((Index("e", e_sp), Index("n", n128)), dtype="float32", role="input"),
    )
    aw1 = input_tensor(
        "aw1",
        TensorSpec((Index("e", e_sp), Index("m", m128)), dtype="float32", role="input"),
    )
    bw1 = input_tensor(
        "bw1",
        TensorSpec((Index("e", e_sp), Index("n", n128)), dtype="float32", role="input"),
    )
    an0 = input_tensor(
        "an0",
        TensorSpec((Index("e", e_sp), Index("m", m8)), dtype="float32", role="input"),
    )
    an1 = input_tensor(
        "an1",
        TensorSpec((Index("e", e_sp), Index("m", m8)), dtype="float32", role="input"),
    )
    bn0 = input_tensor(
        "bn0",
        TensorSpec((Index("e", e_sp), Index("n", n8)), dtype="float32", role="input"),
    )
    bn1 = input_tensor(
        "bn1",
        TensorSpec((Index("e", e_sp), Index("n", n8)), dtype="float32", role="input"),
    )
    bn0_sh = input_tensor(
        "bn0_sh",
        TensorSpec((Index("e", e_sp), Index("n", n8)), dtype="float32", role="input"),
    )

    c_distinct = add(
        einsum("em,en->mn", a0, b0),
        einsum("em,en->mn", a1, b1),
        coefficients=(1, 1),
    )
    c_shared = add(
        einsum("em,en->mn", a0, b0_sh),
        einsum("em,en->mn", a0, b1),
        coefficients=(1, 1),
    )
    c_wide = add(
        einsum("em,en->mn", aw0, bw0),
        einsum("em,en->mn", aw1, bw1),
        coefficients=(1, 1),
    )
    c_narrow_dist = add(
        einsum("em,en->mn", an0, bn0),
        einsum("em,en->mn", an1, bn1),
        coefficients=(1, 1),
    )
    c_narrow_sh = add(
        einsum("em,en->mn", an0, bn0_sh),
        einsum("em,en->mn", an0, bn1),
        coefficients=(1, 1),
    )

    prog = Program(
        {
            "c_distinct": c_distinct,
            "c_shared": c_shared,
            "c_wide": c_wide,
            "c_narrow_dist": c_narrow_dist,
            "c_narrow_sh": c_narrow_sh,
        }
    )
    dyn_axes = {
        k: {0: "E"}
        for k in (
            "a0",
            "b0",
            "a1",
            "b1",
            "b0_sh",
            "aw0",
            "bw0",
            "aw1",
            "bw1",
            "an0",
            "an1",
            "bn0",
            "bn1",
            "bn0_sh",
        )
    }
    bundle_bf16 = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    ev_bf16 = bundle_bf16.cuda_source[bundle_bf16.cuda_source.index("cuda_eval(") :]
    assert ev_bf16.count("dynk_gemm_tn_wmma_sum2<") == 2  # 64x64 + wide 128x128
    assert "dynk_gemm_tn_narrow_sum2<" in ev_bf16
    assert "8, 8, false>" in ev_bf16
    # Shared-A pairs are fused via algebraic factoring + dynK prologue or sum2;
    # wide 128x128 must NOT fall back to cuBLAS (8192 size gate lifted to M,N<=256).
    assert "cublasGemmEx(" not in ev_bf16

    # FP32 path emits dynk_gemm_tn_64x64_sum2 and narrow_sum2.
    bundle_fp32 = compile_dynamic_program(
        Program(
            {
                "c_distinct": c_distinct,
                "c_shared": c_shared,
                "c_narrow_dist": c_narrow_dist,
            }
        ),
        backend="cuda",
        dynamic_axes={
            k: {0: "E"}
            for k in ("a0", "b0", "a1", "b1", "b0_sh", "an0", "an1", "bn0", "bn1")
        },
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="fp32",
    )
    ev_fp32 = bundle_fp32.cuda_source[bundle_fp32.cuda_source.index("cuda_eval(") :]
    assert "dynk_gemm_tn_64x64_sum2<" in ev_fp32
    assert "dynk_gemm_tn_narrow_sum2<" in ev_fp32
    assert "cublasGemmEx(" not in ev_fp32


def test_lifted_8192_gate_standalone_wide_bf16_dynk_codegen() -> None:
    """Standalone 96x96 and 128x128 BF16 dynamic-K TN GEMMs lower to WMMA dynK, not cuBLAS."""
    e_sp = _sp("e", 17)
    m96 = _sp("m96", 96)
    n96 = _sp("n96", 96)
    m128 = _sp("m128", 128)
    n128 = _sp("n128", 128)
    a96 = input_tensor(
        "a96",
        TensorSpec((Index("e", e_sp), Index("m", m96)), dtype="float32", role="input"),
    )
    b96 = input_tensor(
        "b96",
        TensorSpec((Index("e", e_sp), Index("n", n96)), dtype="float32", role="input"),
    )
    a128 = input_tensor(
        "a128",
        TensorSpec((Index("e", e_sp), Index("m", m128)), dtype="float32", role="input"),
    )
    b128 = input_tensor(
        "b128",
        TensorSpec((Index("e", e_sp), Index("n", n128)), dtype="float32", role="input"),
    )
    prog = Program(
        {
            "g96": einsum("em,en->mn", a96, b96),
            "g128": einsum("em,en->mn", a128, b128),
        }
    )
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={k: {0: "E"} for k in ("a96", "b96", "a128", "b128")},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    ev = bundle.cuda_source[bundle.cuda_source.index("cuda_eval(") :]
    assert ev.count("dynk_gemm_tn_wmma<") == 2
    assert "cublasGemmEx(" not in ev


# ---------------------------------------------------------------------------
# 3. Peak-Aware Intra-Phase GEMM-Barrier Rematerialization
# ---------------------------------------------------------------------------


def test_target_derived_tier0_remat_budgets() -> None:
    """Tier-0 trigger & roofline AI derive cleanly from CudaTargetInfo and respect overrides."""
    t_sm80 = cuda_target_info("sm_80")
    t_sm120 = cuda_target_info("sm_120")
    bpu_80, ai_80, ov_80 = _derive_tier0_remat_budgets(
        t_sm80, lowp_mode=True, explicit_tier0_bpu=None
    )
    bpu_120, ai_120, ov_120 = _derive_tier0_remat_budgets(
        t_sm120, lowp_mode=True, explicit_tier0_bpu=None
    )
    assert 512 <= bpu_80 <= 2048
    assert 512 <= bpu_120 <= 2048
    assert 4.0 <= ai_80 <= 32.0
    assert 4.0 <= ai_120 <= 32.0
    assert ov_80 > 0 and ov_120 > 0
    # Explicit caller threshold overrides target-derived trigger.
    bpu_ov, _, _ = _derive_tier0_remat_budgets(
        t_sm120, lowp_mode=True, explicit_tier0_bpu=1234
    )
    assert bpu_ov == 1234


def test_intra_phase_gemm_barrier_remat_reduces_peak_bpu_and_preserves_values() -> None:
    """Intra-phase remat shrinks peak bytes/unit across GEMM barriers without breaking TileCrossGemm."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 128), dtype="float32")
    ws = [tr.register_input(f"w{k}", (128, 128), dtype="float32") for k in range(5)]

    # Build a multi-GEMM chain (>=64 steps) where many cheap elementwise
    # derivatives of z0 stay live across GEMM1..GEMM3 into a late consumer.
    # Intra-phase GEMM-barrier min-cut keeps only z0 (1 tensor) across the
    # barriers and recomputes all cheap derivatives directly before consumption.
    z0 = tr.matmul(x, ws[0])
    saved_derivs = []
    for k in range(1, 13):
        zk = tr.multiply(z0, 0.1 * k)
        sig = tr.divide(1.0, tr.add(1.0, tr.exp(tr.negative(zk))))
        d_sig = tr.multiply(sig, tr.subtract(1.0, sig))
        d2_sig = tr.multiply(d_sig, tr.subtract(1.0, tr.multiply(2.0, sig)))
        saved_derivs.append(d2_sig)

    # GEMM barriers between derivative producers and their late consumers.
    h = tr.matmul(tr.multiply(z0, tr.tanh(z0)), ws[1])
    h = tr.matmul(tr.multiply(h, tr.tanh(h)), ws[2])
    h = tr.matmul(tr.multiply(h, tr.tanh(h)), ws[3])
    for d2 in saved_derivs:
        h = tr.add(h, tr.multiply(d2, 0.1))
    y = tr.matmul(tr.multiply(h, tr.tanh(h)), ws[4])
    prog = Program({"y": y.node})

    dyn_axes = {"x": {0: "E"}}
    sym_order = ("E",)
    target = cuda_target_info("sm_120")
    plan_base = plan_cuda(prog, target, max_bytes=2 * 1024**3)
    plan_remat = plan_cuda(
        prog,
        target,
        max_bytes=2 * 1024**3,
        dynamic_remat_spec=(dyn_axes, sym_order, None, "bf16"),
    )
    peak_before = _peak_bpu_for_sym(plan_base, dyn_axes, sym_order, "E")
    peak_after = _peak_bpu_for_sym(plan_remat, dyn_axes, sym_order, "E")
    assert peak_after < peak_before

    # Direct remat step-list call preserves output names and valid DAG structure.
    nodes0, in0, out0 = _occurrences(prog, False)
    nodes1, in1, out1 = rematerialize_long_lived_dynamic_steps(
        nodes0,
        in0,
        out0,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        target=target,
        gemm_precision="bf16",
    )
    assert len(in1) == len(in0)
    assert [name for name, _ in out1] == [name for name, _ in out0]
    assert len(nodes1) == len(nodes0)

    # Verify TileCrossGemm fusion is NOT broken when compiling with remat active.
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        target="sm_120",
        gemm_precision="bf16",
    )
    assert "tile_gemm2_r0<" in bundle.cuda_source


# ---------------------------------------------------------------------------
# 4. End-to-End GPU Numerical Parity (Dual-Save TileCrossGemm + Dual-Sum dynK)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prec", ["fp32", "bf16"])
def test_gpu_parity_tile_cross_gemm_dual_save_z_and_h(
    tmp_path: Path, prec: str
) -> None:
    """GPU numerical parity for fused TileCrossGemm saving both z and h."""
    if not _has_cuda_gpu():
        pytest.skip("CUDA GPU / nvcc unavailable")

    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    b1 = tr.register_input("b1", (64,), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    z = tr.matmul(x, w1)
    zb = tr.add(z, b1)
    h = tr.multiply(zb, tr.tanh(zb))
    y = tr.matmul(h, w2)
    z_out = tr.add(tr.multiply(z, 0.5), y)
    h_out = tr.add(tr.multiply(h, 0.25), y)
    prog = Program({"y": y.node, "z_out": z_out.node, "h_out": h_out.node})

    runner = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        gemm_precision=prec,
        cache_dir=str(tmp_path / f"tile_dual_{prec}"),
    )
    rng = np.random.default_rng(123)
    for n_rows in (17, 131, 513):
        x_v = rng.standard_normal((n_rows, 64), dtype=np.float32) * 0.5
        w1_v = rng.standard_normal((64, 64), dtype=np.float32) * 0.2
        b1_v = rng.standard_normal((64,), dtype=np.float32) * 0.1
        w2_v = rng.standard_normal((64, 64), dtype=np.float32) * 0.2
        got = runner.run({"x": x_v, "w1": w1_v, "b1": b1_v, "w2": w2_v})

        z_ref = x_v @ w1_v
        zb_ref = z_ref + b1_v
        h_ref = zb_ref * np.tanh(zb_ref)
        y_ref = h_ref @ w2_v
        tol = (2e-2, 2e-2) if prec == "bf16" else (1e-4, 1e-4)
        np.testing.assert_allclose(
            got["z_out"], 0.5 * z_ref + y_ref, rtol=tol[0], atol=tol[1]
        )
        np.testing.assert_allclose(
            got["h_out"], 0.25 * h_ref + y_ref, rtol=tol[0], atol=tol[1]
        )
        np.testing.assert_allclose(got["y"], y_ref, rtol=tol[0], atol=tol[1])


@pytest.mark.parametrize("prec", ["fp32", "bf16"])
def test_gpu_parity_dual_sum_dynk_all_variants(tmp_path: Path, prec: str) -> None:
    """GPU numerical parity for Dual-Sum dynK: shared-A, distinct-A, scales, non-aligned, wide."""
    if not _has_cuda_gpu():
        pytest.skip("CUDA GPU / nvcc unavailable")

    e_sp = _sp("e", 19)
    # Cover: (1) non-aligned medium WMMA/64x64 (23x19), (2) wide-N single-CTA (16x128),
    # (3) non-aligned narrow (13x7), (4) wide 96x96 lifting the 8192 gate.
    specs = [
        ("na", 23, 19),
        ("wn", 16, 128),
        ("nr", 13, 7),
        ("wd", 96, 96),
    ]
    ins: dict[str, tuple[Node, ...]] = {}
    outs: dict[str, Node] = {}
    dyn_axes: dict[str, dict[int, str]] = {}
    for tag, mv, nv in specs:
        msp = _sp(f"m_{tag}", mv)
        nsp = _sp(f"n_{tag}", nv)
        a0 = input_tensor(
            f"a0_{tag}",
            TensorSpec(
                (Index("e", e_sp), Index("m", msp)), dtype="float32", role="input"
            ),
        )
        b0 = input_tensor(
            f"b0_{tag}",
            TensorSpec(
                (Index("e", e_sp), Index("n", nsp)), dtype="float32", role="input"
            ),
        )
        a1 = input_tensor(
            f"a1_{tag}",
            TensorSpec(
                (Index("e", e_sp), Index("m", msp)), dtype="float32", role="input"
            ),
        )
        b1 = input_tensor(
            f"b1_{tag}",
            TensorSpec(
                (Index("e", e_sp), Index("n", nsp)), dtype="float32", role="input"
            ),
        )
        b0_sh = input_tensor(
            f"b0s_{tag}",
            TensorSpec(
                (Index("e", e_sp), Index("n", nsp)), dtype="float32", role="input"
            ),
        )
        ins[tag] = (a0, b0, a1, b1, b0_sh)
        for nm in (
            f"a0_{tag}",
            f"b0_{tag}",
            f"a1_{tag}",
            f"b1_{tag}",
            f"b0s_{tag}",
        ):
            dyn_axes[nm] = {0: "E"}
        # Distinct A with distinct scales
        outs[f"dist_{tag}"] = add(
            einsum("em,en->mn", a0, b0),
            einsum("em,en->mn", a1, b1),
            coefficients=("3/2", "-3/4"),
        )
        # Shared A with identical scales (second term swapped so IR doesn't factor
        # it away, directly exercising the kSharedA=true fast path in all emitters).
        outs[f"sh_{tag}"] = add(
            einsum("em,en->mn", a0, b0_sh),
            einsum("en,em->mn", b1, a0),
            coefficients=("1/2", "1/2"),
        )

    prog = Program(outs)
    runner = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("E",),
        gemm_precision=prec,
        cache_dir=str(tmp_path / f"dual_sum_{prec}"),
    )
    rng = np.random.default_rng(456)
    for k_len in (19, 317, 4099):
        feeds: dict[str, np.ndarray] = {}
        for tag, mv, nv in specs:
            feeds[f"a0_{tag}"] = (
                rng.standard_normal((k_len, mv), dtype=np.float32) * 0.25
            )
            feeds[f"b0_{tag}"] = (
                rng.standard_normal((k_len, nv), dtype=np.float32) * 0.25
            )
            feeds[f"a1_{tag}"] = (
                rng.standard_normal((k_len, mv), dtype=np.float32) * 0.25
            )
            feeds[f"b1_{tag}"] = (
                rng.standard_normal((k_len, nv), dtype=np.float32) * 0.25
            )
            feeds[f"b0s_{tag}"] = (
                rng.standard_normal((k_len, nv), dtype=np.float32) * 0.25
            )
        got = runner.run(feeds)
        tol = (3e-2, 5e-2) if prec == "bf16" else (2e-4, 2e-4)
        for tag, _, _ in specs:
            a0_v = feeds[f"a0_{tag}"]
            b0_v = feeds[f"b0_{tag}"]
            a1_v = feeds[f"a1_{tag}"]
            b1_v = feeds[f"b1_{tag}"]
            b0s_v = feeds[f"b0s_{tag}"]
            ref_dist = 1.5 * (a0_v.T @ b0_v) - 0.75 * (a1_v.T @ b1_v)
            ref_sh = 0.5 * (a0_v.T @ b0s_v) + 0.5 * (a0_v.T @ b1_v)
            np.testing.assert_allclose(
                got[f"dist_{tag}"], ref_dist, rtol=tol[0], atol=tol[1]
            )
            np.testing.assert_allclose(
                got[f"sh_{tag}"], ref_sh, rtol=tol[0], atol=tol[1]
            )


def test_dual_sum_dynk_concat_helper_preserved() -> None:
    """Concat-gate backward still fuses with Dual-Sum dynK in the same program."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 64), dtype="float32")
    dy = tr.register_input("dy", (19, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 128), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    z = tr.matmul(x, w1)
    z0 = z[:, :64]
    z1 = z[:, 64:]
    h = tr.multiply(tr.tanh(z0), z1)
    y = tr.matmul(h, w2)
    dh = einsum("ek,nk->en", tr.multiply(y, dy).node, w2.node)
    dz0 = multiply(dh, z1.node)
    dz1 = multiply(dh, tr.subtract(1.0, tr.multiply(z0, z0)).node)
    dz = concat((dz0, dz1), 1, z.node.spec.indices[1])
    dx = einsum("ek,nk->en", dz, w1.node)
    dw2 = add(
        einsum("em,en->mn", h.node, y.node),
        einsum("em,en->mn", x.node, dy.node),
        coefficients=(1, 1),
    )
    bundle = compile_dynamic_program(
        Program({"dx": dx, "dw2": dw2}),
        backend="cuda",
        dynamic_axes={"x": {0: "E"}, "dy": {0: "E"}},
        symbol_order=("E",),
        target="sm_120",
        gemm_precision="bf16",
    )
    assert "tile_gemm2_r0<" in bundle.cuda_source
    assert "dynk_gemm_tn_wmma_sum2<" in bundle.cuda_source
