"""Regression tests for Pass 2 mixed-precision planning and MLIP auto-compression.

Covers GitHub issues #70 (operand screening & end-to-end mixed-precision
calibration validation) and #71 (assembled atomic force certification &
calibration topology retention).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.mlip import synthesize_mixed_precision_plan
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    broadcast,
    constant,
    einsum,
    execute,
    input_tensor,
    multiply,
    reduce_sum,
)
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load


def _detect_cuda_target() -> str | None:
    """Return assigned GPU compute capability (e.g. ``sm_120``) or ``None``."""
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_vis is not None and cuda_vis.strip() in ("", "-1", "NoDevFiles"):
        return None
    has_gpu_alloc = os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") == "1" or any(
        bool(os.environ.get(var, "").strip())
        for var in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "GPU_DEVICE_ORDINAL")
    )
    if not has_gpu_alloc:
        return None
    nvcc = None
    for env_var in ("GENERATIVEQC_NVCC", "NVCC"):
        val = os.environ.get(env_var)
        if val and Path(val).is_file():
            nvcc = val
            break
    if nvcc is None:
        nvcc = _find_nvcc()
    if nvcc is None or shutil.which("nvidia-smi") is None:
        return None
    cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    if cuda_vis:
        first_dev = cuda_vis.split(",")[0].strip()
        if first_dev:
            cmd.extend(["-i", first_dev])
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5).strip()
        if not out:
            return None
        parts = out.splitlines()[0].strip().split(".")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            return None
        return f"sm_{parts[0]}{parts[1]}"
    except Exception:
        return None


def _build_scaled_gemm_energy_program(
    m: int = 16,
    k: int = 16,
    n: int = 16,
    *,
    scale_num: int = 1,
    scale_den: int = 256,
    dtype: str = "float32",
    include_force_output: bool = False,
) -> Program:
    """Build ``y = einsum('ik,kj->ij', x, w)``, ``energy = (scale_num/scale_den) * sum(y)``."""
    i_sp = Index("i", IndexSpace(f"_mp_i_{m}", "matrix", m))
    k_sp = Index("k", IndexSpace(f"_mp_k_{k}", "matrix", k))
    j_sp = Index("j", IndexSpace(f"_mp_j_{n}", "matrix", n))
    x_in = input_tensor("x", TensorSpec((i_sp, k_sp), dtype=dtype, role="input"))
    w_in = input_tensor("w", TensorSpec((k_sp, j_sp), dtype=dtype, role="input"))
    y = einsum("ik,kj->ij", x_in, w_in)
    scale = constant(
        (Fraction(scale_num, scale_den),),
        TensorSpec((), dtype=dtype, role="constant"),
    )
    energy = multiply(reduce_sum(y, axes=(0, 1)), scale)
    outputs = {"energy": energy}
    if include_force_output:
        outputs["forces"] = y
    return Program(outputs)


def test_issue70_fp16_cancellation_and_overflow_both_operand_orders() -> None:
    """Planner must reject FP16/BF16 for cancelling and overflowing GEMM operands
    regardless of whether the bad operand is the LHS (X @ W) or RHS (W @ X)."""
    prog = _build_scaled_gemm_energy_program(16, 16, 16, scale_num=1, scale_den=256)

    # 1. Exact issue #70 cancellation reproducer: (2049, -2048) -> FP32 = 1.0, FP16/BF16 = 0.0
    x_cancel = np.zeros((16, 16), dtype=np.float32)
    x_cancel[:, 0] = 2049.0
    x_cancel[:, 1] = -2048.0
    w_ones = np.zeros((16, 16), dtype=np.float32)
    w_ones[:2, :] = 1.0

    ref_cancel = float(
        np.asarray(execute(prog, {"x": x_cancel, "w": w_ones}).outputs["energy"])
    )
    assert abs(ref_cancel - 1.0) < 1e-6

    plan_cancel = synthesize_mixed_precision_plan(
        prog,
        {"x": x_cancel, "w": w_ones},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_cancel.recommended_gemm_precision == "fp32"
    assert plan_cancel.validated is True
    assert plan_cancel.calibration_passed is True
    assert plan_cancel.measured_energy_error is not None
    assert plan_cancel.measured_energy_error <= 1e-2
    assert all(
        a.recommended_tier not in ("fp16_tc", "bf16_tc")
        for a in plan_cancel.op_assignments
        if a.op == "einsum"
    )

    # 1b. Transposed equivalent (W @ X): bad operand is RHS!
    plan_cancel_t = synthesize_mixed_precision_plan(
        prog,
        {"x": w_ones.T.copy(), "w": x_cancel.T.copy()},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_cancel_t.recommended_gemm_precision == "fp32"
    assert plan_cancel_t.validated is True
    assert plan_cancel_t.calibration_passed is True
    assert plan_cancel_t.measured_energy_error is not None
    assert plan_cancel_t.measured_energy_error <= 1e-2

    # 2. Exact issue #70 overflow reproducer: (100000, -99999) -> FP16 = inf - inf = NaN
    x_ovf = np.zeros((16, 16), dtype=np.float32)
    x_ovf[:, 0] = 100000.0
    x_ovf[:, 1] = -99999.0

    ref_ovf = float(
        np.asarray(execute(prog, {"x": x_ovf, "w": w_ones}).outputs["energy"])
    )
    assert abs(ref_ovf - 1.0) < 1e-6

    plan_ovf = synthesize_mixed_precision_plan(
        prog,
        {"x": x_ovf, "w": w_ones},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_ovf.recommended_gemm_precision not in ("fp16", "bf16")
    assert plan_ovf.validated is True
    assert plan_ovf.calibration_passed is True
    assert plan_ovf.measured_energy_error is not None
    assert plan_ovf.measured_energy_error <= 1e-2

    # 2b. Transposed equivalent (W @ X): overflowing operand is RHS!
    plan_ovf_t = synthesize_mixed_precision_plan(
        prog,
        {"x": w_ones.T.copy(), "w": x_ovf.T.copy()},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_ovf_t.recommended_gemm_precision not in ("fp16", "bf16")
    assert plan_ovf_t.validated is True
    assert plan_ovf_t.calibration_passed is True
    assert plan_ovf_t.measured_energy_error is not None
    assert plan_ovf_t.measured_energy_error <= 1e-2


def test_issue70_bf16_cancellation_subnormal_and_end_to_end_escalation() -> None:
    """Verify BF16 cancellation rejection, FP16 subnormal/underflow screening,
    and end-to-end policy escalation when downstream ops amplify GEMM error."""
    prog = _build_scaled_gemm_energy_program(16, 16, 16, scale_num=1, scale_den=256)

    # 1a. BF16 cancellation (257, -256): BF16 rounds 257 -> 256 so sum cancels to 0.0.
    x_bf16 = np.zeros((16, 16), dtype=np.float32)
    x_bf16[:, 0] = 257.0
    x_bf16[:, 1] = -256.0
    w_ones = np.zeros((16, 16), dtype=np.float32)
    w_ones[:2, :] = 1.0

    plan_bf16_cancel = synthesize_mixed_precision_plan(
        prog,
        {"x": x_bf16, "w": w_ones},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_bf16_cancel.recommended_gemm_precision == "fp32"
    assert plan_bf16_cancel.validated is True
    assert plan_bf16_cancel.calibration_passed is True

    # 1b. Force FP16 out via an out-of-range value (65536.0 * 0.0) while (257, -256)
    # cancels in BF16 even with loose tolerance 0.5 -> must escalate past BF16 to FP32.
    x_bf16_only = x_bf16.copy()
    x_bf16_only[:, 2] = 65536.0
    plan_bf16_esc = synthesize_mixed_precision_plan(
        prog,
        {"x": x_bf16_only, "w": w_ones},
        target="sm_120",
        target_energy_tol=0.5,
        target_force_tol=0.5,
    )
    assert plan_bf16_esc.recommended_gemm_precision == "fp32"
    assert plan_bf16_esc.validated is True
    assert plan_bf16_esc.calibration_passed is True
    assert plan_bf16_esc.measured_energy_error is not None
    assert plan_bf16_esc.measured_energy_error <= 0.5

    # 2. Subnormal/underflow precision loss in FP16: operands are in-range (< 65504)
    # yet 1e-8 completely underflows to 0.0 in FP16 -> must reject FP16!
    x_sub = np.full((16, 16), 1.0e-8, dtype=np.float32)
    w_big = np.full((16, 16), 1.0e4, dtype=np.float32)
    prog_sub = _build_scaled_gemm_energy_program(16, 16, 16, scale_num=1, scale_den=1)
    plan_sub = synthesize_mixed_precision_plan(
        prog_sub,
        {"x": x_sub, "w": w_big},
        target="sm_120",
        target_energy_tol=1e-4,
        target_force_tol=1e-4,
    )
    assert plan_sub.recommended_gemm_precision != "fp16"
    assert plan_sub.validated is True
    assert plan_sub.calibration_passed is True

    # 3. End-to-end combined error escalation across all observables:
    # Each GEMM looks well-conditioned locally, but a downstream amplification on
    # a second output ("forces") pushes FP16 error past target_force_tol!
    i_sp = Index("i", IndexSpace("_mp_amp_i", "matrix", 16))
    k_sp = Index("k", IndexSpace("_mp_amp_k", "matrix", 16))
    j_sp = Index("j", IndexSpace("_mp_amp_j", "matrix", 16))
    x_in = input_tensor("x", TensorSpec((i_sp, k_sp), dtype="float32", role="input"))
    w_in = input_tensor("w", TensorSpec((k_sp, j_sp), dtype="float32", role="input"))
    y = einsum("ik,kj->ij", x_in, w_in)
    gain = broadcast(
        constant((Fraction(100, 1),), TensorSpec((), dtype="float32", role="constant")),
        (i_sp, j_sp),
        (),
    )
    forces = multiply(y, gain)
    energy = multiply(
        reduce_sum(y, axes=(0, 1)),
        constant((Fraction(1, 256),), TensorSpec((), dtype="float32", role="constant")),
    )
    prog_amp = Program({"energy": energy, "forces": forces})
    rng = np.random.default_rng(70)
    x_good = rng.uniform(0.5, 1.5, size=(16, 16)).astype(np.float32)
    w_good = rng.uniform(0.05, 0.15, size=(16, 16)).astype(np.float32)
    plan_amp = synthesize_mixed_precision_plan(
        prog_amp,
        {"x": x_good, "w": w_good},
        target="sm_120",
        target_energy_tol=1.0,
        target_force_tol=1e-2,
    )
    assert plan_amp.recommended_gemm_precision not in ("fp16", "bf16")
    assert plan_amp.validated is True
    assert plan_amp.calibration_passed is True
    assert plan_amp.measured_force_error is not None
    assert plan_amp.measured_force_error <= 1e-2


def test_issue70_well_conditioned_positive_controls_allow_fp16_and_bf16() -> None:
    """Well-conditioned GEMMs must still qualify for FP16 or BF16 Tensor Cores."""
    prog = _build_scaled_gemm_energy_program(16, 16, 16, scale_num=1, scale_den=256)
    rng = np.random.default_rng(2026)

    # 1. FP16 positive control: positive well-conditioned operands in [0.5, 1.5].
    x_fp16 = rng.uniform(0.5, 1.5, size=(16, 16)).astype(np.float32)
    w_fp16 = rng.uniform(0.05, 0.15, size=(16, 16)).astype(np.float32)
    plan_fp16 = synthesize_mixed_precision_plan(
        prog,
        {"x": x_fp16, "w": w_fp16},
        target="sm_120",
        target_energy_tol=5e-2,
        target_force_tol=5e-2,
    )
    assert plan_fp16.recommended_gemm_precision == "fp16"
    assert plan_fp16.validated is True
    assert plan_fp16.calibration_passed is True
    assert plan_fp16.measured_energy_error is not None
    assert plan_fp16.measured_energy_error <= 5e-2

    # 2. BF16 positive control: operand exceeds FP16 max (65504) but is well-conditioned
    # in BF16 range -> FP16 rejected for overflow, BF16 validated and selected.
    x_bf16 = rng.uniform(66000.0, 72000.0, size=(16, 16)).astype(np.float32)
    w_bf16 = np.full((16, 16), 1.0 / (16.0 * 68000.0), dtype=np.float32)
    plan_bf16 = synthesize_mixed_precision_plan(
        prog,
        {"x": x_bf16, "w": w_bf16},
        target="sm_120",
        target_energy_tol=5e-2,
        target_force_tol=5e-2,
    )
    assert plan_bf16.recommended_gemm_precision == "bf16"
    assert plan_bf16.validated is True
    assert plan_bf16.calibration_passed is True
    assert plan_bf16.measured_energy_error is not None
    assert plan_bf16.measured_energy_error <= 5e-2


@pytest.mark.gpu
def test_issue70_cuda_backend_verifies_recommended_precision(tmp_path: Path) -> None:
    """Independently compile and execute recommended vs rejected GEMM precisions
    on a real CUDA GPU and verify agreement against the CPU reference."""
    target = _detect_cuda_target()
    if target is None:
        pytest.skip("Real CUDA GPU / nvcc unavailable on this host")

    # Use 64x64 with a dynamic M axis so the CUDA backend lowers to real cuBLAS
    # Tensor Core GEMMs (CUDA_R_16F / CUDA_R_16BF / CUDA_R_32F).
    sz = 64
    prog = _build_scaled_gemm_energy_program(
        sz, sz, sz, scale_num=1, scale_den=sz * sz
    )
    dyn_axes = {"x": {0: "M"}}
    sym_order = ("M",)
    w_ones = np.zeros((sz, sz), dtype=np.float32)
    w_ones[:2, :] = 1.0

    # 1. Cancellation case (2049, -2048): FP16 fails on real GPU, recommended precision passes!
    x_cancel = np.zeros((sz, sz), dtype=np.float32)
    x_cancel[:, 0] = 2049.0
    x_cancel[:, 1] = -2048.0
    ref_cancel = float(
        np.asarray(execute(prog, {"x": x_cancel, "w": w_ones}).outputs["energy"])
    )
    plan_cancel = synthesize_mixed_precision_plan(
        prog,
        {"x": x_cancel, "w": w_ones},
        target=target,
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_cancel.recommended_gemm_precision not in ("fp16", "bf16")

    gpu_fp16 = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        target=target,
        gemm_precision="fp16",
        cache_dir=tmp_path / "cancel_fp16",
        prefix="mp70_fp16_",
    )
    e_gpu_fp16 = float(
        np.asarray(
            gpu_fp16.run({"x": x_cancel, "w": w_ones}, sym_extents={"M": sz})["energy"]
        )
    )
    assert abs(e_gpu_fp16 - ref_cancel) > 0.5  # real GPU FP16 cancels to 0.0!

    gpu_rec_cancel = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        target=target,
        gemm_precision=plan_cancel.recommended_gemm_precision,
        cache_dir=tmp_path / "cancel_rec",
        prefix="mp70_rec_",
    )
    e_gpu_rec_cancel = float(
        np.asarray(
            gpu_rec_cancel.run({"x": x_cancel, "w": w_ones}, sym_extents={"M": sz})[
                "energy"
            ]
        )
    )
    assert np.isfinite(e_gpu_rec_cancel)
    assert abs(e_gpu_rec_cancel - ref_cancel) <= 1e-2

    # 2. Overflow case (100000, -99999): FP16 produces NaN on real GPU, recommended precision passes!
    x_ovf = np.zeros((sz, sz), dtype=np.float32)
    x_ovf[:, 0] = 100000.0
    x_ovf[:, 1] = -99999.0
    ref_ovf = float(
        np.asarray(execute(prog, {"x": x_ovf, "w": w_ones}).outputs["energy"])
    )
    plan_ovf = synthesize_mixed_precision_plan(
        prog,
        {"x": x_ovf, "w": w_ones},
        target=target,
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_ovf.recommended_gemm_precision not in ("fp16", "bf16")

    e_gpu_ovf_fp16 = float(
        np.asarray(
            gpu_fp16.run({"x": x_ovf, "w": w_ones}, sym_extents={"M": sz})["energy"]
        )
    )
    assert (not np.isfinite(e_gpu_ovf_fp16)) or abs(e_gpu_ovf_fp16 - ref_ovf) > 0.5

    gpu_rec_ovf = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        target=target,
        gemm_precision=plan_ovf.recommended_gemm_precision,
        cache_dir=tmp_path / "ovf_rec",
        prefix="mp70_ovf_",
    )
    e_gpu_rec_ovf = float(
        np.asarray(
            gpu_rec_ovf.run({"x": x_ovf, "w": w_ones}, sym_extents={"M": sz})["energy"]
        )
    )
    assert np.isfinite(e_gpu_rec_ovf)
    assert abs(e_gpu_rec_ovf - ref_ovf) <= 1e-2

    # 3. BF16 cancellation case: BF16 fails on real GPU, recommended precision passes!
    x_bf16 = np.zeros((sz, sz), dtype=np.float32)
    x_bf16[:, 0] = 257.0
    x_bf16[:, 1] = -256.0
    x_bf16[:, 2] = 65536.0
    ref_bf16 = float(
        np.asarray(execute(prog, {"x": x_bf16, "w": w_ones}).outputs["energy"])
    )
    plan_bf16 = synthesize_mixed_precision_plan(
        prog,
        {"x": x_bf16, "w": w_ones},
        target=target,
        target_energy_tol=0.5,
        target_force_tol=0.5,
    )
    assert plan_bf16.recommended_gemm_precision == "fp32"

    gpu_bf16 = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        target=target,
        gemm_precision="bf16",
        cache_dir=tmp_path / "bf16_cancel",
        prefix="mp70_bf16_",
    )
    e_gpu_bf16 = float(
        np.asarray(
            gpu_bf16.run({"x": x_bf16, "w": w_ones}, sym_extents={"M": sz})["energy"]
        )
    )
    assert abs(e_gpu_bf16 - ref_bf16) > 0.5  # real GPU BF16 cancels to 0.0!

    e_gpu_rec_bf16 = float(
        np.asarray(
            gpu_rec_cancel.run({"x": x_bf16, "w": w_ones}, sym_extents={"M": sz})[
                "energy"
            ]
        )
    )
    assert abs(e_gpu_rec_bf16 - ref_bf16) <= 1e-2

    # 4. Positive control: planner recommends FP16, and real GPU FP16 matches reference!
    rng = np.random.default_rng(2026)
    x_good = rng.uniform(0.5, 1.5, size=(sz, sz)).astype(np.float32)
    w_good = rng.uniform(0.01, 0.03, size=(sz, sz)).astype(np.float32)
    ref_good = float(
        np.asarray(execute(prog, {"x": x_good, "w": w_good}).outputs["energy"])
    )
    plan_good = synthesize_mixed_precision_plan(
        prog,
        {"x": x_good, "w": w_good},
        target=target,
        target_energy_tol=5e-2,
        target_force_tol=5e-2,
    )
    assert plan_good.recommended_gemm_precision == "fp16"
    e_gpu_good = float(
        np.asarray(
            gpu_fp16.run({"x": x_good, "w": w_good}, sym_extents={"M": sz})["energy"]
        )
    )
    assert np.isfinite(e_gpu_good)
    assert abs(e_gpu_good - ref_good) <= 5e-2
