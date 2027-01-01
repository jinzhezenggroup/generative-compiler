"""Tests for separated CUDA fused MLP decision logic and native FP32 vs 3xFP16 TC policy (Issues #33, #36)."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.tensor.cuda_dynamic_mlp_fusion import (
    FusedFp32MlpMatch,
    FusedMlpLayer,
    required_smem_fused_fp32_tc_mlp,
    select_fused_mlp_implementation,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

if TYPE_CHECKING:
    import pytest


def _dummy_mlp_match(
    *,
    d_in: int = 128,
    hidden_width: int = 240,
    n_layers: int = 3,
    has_first_residual: bool = False,
) -> FusedFp32MlpMatch:
    layers = tuple(
        FusedMlpLayer(
            fwd_gemm_step=i,
            bwd_gemm_step=200 + i,
            weight_step=100 + i,
            bias_step=150 + i,
            in_width=d_in if i == 0 else hidden_width,
            out_width=hidden_width,
            has_residual=(has_first_residual if i == 0 else True),
        )
        for i in range(n_layers)
    )
    return FusedFp32MlpMatch(
        x_step=0,
        dx_step=1,
        d_in=d_in,
        hidden_width=hidden_width,
        layers=layers,
        w_out_step=300,
        w_out_bwd_step=301,
        w_out_alpha=1.0,
        b_out_step=None,
        e_bias_step=None,
        atom_energy_step=302,
        atom_energy_dtype="float32",
        total_energy_step=303,
        first_step=0,
        anchor_step=303,
        absorbed_steps=frozenset(),
        hbm_keep_steps=frozenset(),
    )


def test_select_fused_mlp_policy_boundaries_and_native_fp32() -> None:
    """Issue #33 & #36: verify pure MLP selection across H=240/256, wide D_IN, SM targets, SMEM limits, and fp32_native."""
    m240 = _dummy_mlp_match(d_in=128, hidden_width=240, n_layers=3)
    m256 = _dummy_mlp_match(d_in=256, hidden_width=256, n_layers=3)
    m_wide = _dummy_mlp_match(d_in=512, hidden_width=240, n_layers=3)
    m_too_wide = _dummy_mlp_match(d_in=576, hidden_width=240, n_layers=3)

    # 1. sm_120 with gemm_precision="fp32" and auto policy prefers 3xFP16 compensated TC for H=240.
    dec_auto = select_fused_mlp_implementation(
        m240,
        gemm_precision="fp32",
        target_sm_major=12,
        target_sm_minor=0,
        fp32_tc_policy="auto",
    )
    assert dec_auto.selected == "fp32_3xfp16_compensated_tc"
    assert dec_auto.operand_precision == "fp32_3xfp16_compensated"
    assert dec_auto.accum_precision == "fp32"
    assert dec_auto.required_smem_bytes == required_smem_fused_fp32_tc_mlp(m240)

    # 2. gemm_precision="fp32_native" NEVER selects 3xFP16 compensated TC, even if policy="1"!
    dec_native = select_fused_mlp_implementation(
        m240,
        gemm_precision="fp32_native",
        target_sm_major=12,
        target_sm_minor=0,
        fp32_tc_policy="1",
    )
    assert dec_native.selected == "fp32_simt"
    assert dec_native.operand_precision == "fp32_native"
    assert any(
        c == "fp32_3xfp16_compensated_tc" for c, _ in dec_native.declined_candidates
    )

    # 3. GQC_FP32_TC_MLP=0 (fp32_tc_policy="0") disables 3xFP16 TC and selects native SIMT.
    dec_off = select_fused_mlp_implementation(
        m256,
        gemm_precision="fp32",
        target_sm_major=12,
        target_sm_minor=0,
        fp32_tc_policy="0",
    )
    assert dec_off.selected == "fp32_simt"
    assert dec_off.operand_precision == "fp32_native"

    # 4. sm_80 with auto policy prefers native SIMT (when admissible).
    dec_sm80 = select_fused_mlp_implementation(
        m240,
        gemm_precision="fp32",
        target_sm_major=8,
        target_sm_minor=0,
        fp32_tc_policy="auto",
    )
    assert dec_sm80.selected == "fp32_simt"
    assert dec_sm80.operand_precision == "fp32_native"

    # 5. Low SMEM ceiling rejects 3xFP16 TC cleanly and records exact reason in declined_candidates.
    dec_low_smem = select_fused_mlp_implementation(
        m_wide,
        gemm_precision="fp32",
        target_sm_major=12,
        target_sm_minor=0,
        max_smem_per_block=32768,
        fp32_tc_policy="1",
    )
    assert dec_low_smem.selected != "fp32_3xfp16_compensated_tc"
    assert any(
        "req_smem" in reason
        for cand, reason in dec_low_smem.declined_candidates
        if cand == "fp32_3xfp16_compensated_tc"
    )

    # 6. D_IN=576 (> 512) is declined cleanly for 3xFP16 TC.
    dec_tw = select_fused_mlp_implementation(
        m_too_wide,
        gemm_precision="fp32",
        target_sm_major=12,
        target_sm_minor=0,
        fp32_tc_policy="1",
    )
    assert dec_tw.selected != "fp32_3xfp16_compensated_tc"

    # 7. FP8 on sm_80 declines fp8_tc (< sm_89) and falls back to bf16_tc.
    dec_fp8_sm80 = select_fused_mlp_implementation(
        m256, gemm_precision="fp8", target_sm_major=8, target_sm_minor=0
    )
    assert dec_fp8_sm80.selected == "bf16_tc"
    assert any(c == "fp8_tc" for c, _ in dec_fp8_sm80.declined_candidates)


def test_3xfp16_compensated_vs_native_fp32_numerical_contract() -> None:
    """Issue #33: verify the 2-slice 3xFP16 compensated product contract on scalar ULP,
    cancellation, and wide dynamic ranges."""

    def _three_fp16_prod(a: np.float32, b: np.float32) -> np.float32:
        # Power-of-2 dynamic scaling into [128, 256) matching emit_fused_fp32_tc_mlp_kernels.
        ea = int(np.floor(np.log2(max(abs(float(a)), 1e-30))))
        eb = int(np.floor(np.log2(max(abs(float(b)), 1e-30))))
        sa = np.float32(2.0 ** (7 - ea))
        sb = np.float32(2.0 ** (7 - eb))
        sa_a = np.float32(np.multiply(sa, a))
        a_hi = np.float32(np.float16(sa_a))
        a_lo = np.float32(
            np.float16(np.multiply(np.subtract(sa_a, a_hi), np.float32(2048.0)))
        )
        sb_b = np.float32(np.multiply(sb, b))
        b_hi = np.float32(np.float16(sb_b))
        b_lo = np.float32(
            np.float16(np.multiply(np.subtract(sb_b, b_hi), np.float32(2048.0)))
        )
        cross = np.add(np.multiply(a_hi, b_lo), np.multiply(a_lo, b_hi))
        acc = np.add(np.multiply(a_hi, b_hi), np.divide(cross, np.float32(2048.0)))
        return np.float32(np.divide(acc, np.multiply(sa, sb)))

    # Scalar ULP check (exact Issue #33 example: x = 1 + 2^-11)
    x = np.float32(1.0 + 2.0**-11)
    native = np.float32(np.multiply(x, x))
    comp = _three_fp16_prod(x, x)
    diff = abs(float(native) - float(comp))
    assert diff > 0.0  # Explicitly differs from native FP32 by ~2 ULPs!
    assert diff <= 4.0 * float(np.spacing(native))

    # Wide dynamic range check (1e-18 to 1e18 without subnormal/overflow loss)
    for mag in (1e-15, 1e-6, 1.0, 1e6, 1e15):
        a = np.float32(mag * 1.234567)
        b = np.float32(mag * -0.876543)
        ref = np.float64(a) * np.float64(b)
        got = float(_three_fp16_prod(a, b))
        assert abs(got - ref) / max(abs(ref), 1e-30) < 1e-6


def test_cuda_manifest_records_mlp_precision_and_separates_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #33 & #36: verify manifest records effective MLP implementation/operand precision
    and generated CUDA sources differ cleanly between fp32 (3xFP16 TC) and fp32_native."""
    from generative_compiler.mlip.array_api_trace import (
        ArrayApiTracer,
        build_edge_energy_and_grad_program,
    )

    rng = np.random.default_rng(7)
    d_in, h_width, n_trace = 128, 240, 16
    tr = ArrayApiTracer(weight_min_elements=1)
    x = tr.register_input("x", (n_trace, d_in), dtype="float32", differentiable=True)
    with tr.activate():
        h = x
        for l_idx in range(3):
            k_in = d_in if l_idx == 0 else h_width
            w_np = (rng.normal(size=(k_in, h_width)) * (0.5 / np.sqrt(k_in))).astype(
                np.float32
            )
            b_np = (rng.normal(size=(h_width,)) * 0.05).astype(np.float32)
            z = tr.add(
                tr.matmul(h, tr.asarray(w_np, dtype="float32")),
                tr.asarray(b_np, dtype="float32"),
            )
            sig = tr.divide(1.0, tr.add(1.0, tr.exp(tr.multiply(z, -1.0))))
            y = tr.multiply(z, sig)
            h = tr.add(h, y) if l_idx > 0 else y
        w_out = (rng.normal(size=(h_width, 1)) * (0.5 / np.sqrt(h_width))).astype(
            np.float32
        )
        b_out = np.array([0.125], dtype=np.float32)
        e_atom = tr.astype(
            tr.reshape(
                tr.add(
                    tr.matmul(h, tr.asarray(w_out, dtype="float32")),
                    tr.asarray(b_out, dtype="float32"),
                ),
                (n_trace,),
            ),
            "float64",
        )
        e_tot = tr.sum(e_atom, axis=0)
    traced = build_edge_energy_and_grad_program(
        e_tot,
        atom_energy_node=e_atom,
        edge_vec_name="x",
        weight_feeds=tr.weights,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )

    monkeypatch.setenv("GQC_FP32_TC_MLP", "auto")
    b_tc = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        target="sm_120",
        gemm_precision="fp32",
    )
    b_nat = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        target="sm_120",
        gemm_precision="fp32_native",
    )
    assert b_tc.manifest["fused_mlp_implementation"] == "fp32_3xfp16_compensated_tc"
    assert b_tc.manifest["fused_mlp_operand_precision"] == "fp32_3xfp16_compensated"
    assert b_tc.manifest["fused_mlp_accum_precision"] == "fp32"
    assert b_nat.manifest["fused_mlp_implementation"] == "fp32_simt"
    assert b_nat.manifest["fused_mlp_operand_precision"] == "fp32_native"
    assert b_nat.manifest["fused_mlp_accum_precision"] == "fp32"
    assert any(
        c == "fp32_3xfp16_compensated_tc"
        for c, _ in b_nat.manifest["fused_mlp_declined_candidates"]
    )
    # Generated CUDA source hashes MUST differ so native_jit cache keys never collide!
    assert (
        hashlib.sha256(b_tc.cuda_source.encode()).hexdigest()
        != hashlib.sha256(b_nat.cuda_source.encode()).hexdigest()
    )
