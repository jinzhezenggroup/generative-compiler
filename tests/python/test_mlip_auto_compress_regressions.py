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
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip import (
    auto_compress_edge_mlip,
    synthesize_mixed_precision_plan,
)
from generative_compiler.mlip.auto_compress import (
    _assemble_atomic_forces,
    _eval_energy_and_grad,
    _eval_program_precision,
    _make_calibration_sample,
)
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    einsum,
    execute,
    input_tensor,
    multiply,
    reduce_sum,
)
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load

if TYPE_CHECKING:
    from collections.abc import Callable

    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.tensor import Node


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
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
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
    assert target is not None

    # Use 64x64 with a dynamic M axis so the CUDA backend lowers to real cuBLAS
    # Tensor Core GEMMs (CUDA_R_16F / CUDA_R_16BF / CUDA_R_32F).
    sz = 64
    prog = _build_scaled_gemm_energy_program(sz, sz, sz, scale_num=1, scale_den=sz * sz)
    dyn_axes = {"x": {0: "M"}}
    sym_order = ("M",)
    w_ones = np.zeros((sz, sz), dtype=np.float32)
    w_ones[:2, :] = 1.0
    supports_bf16 = cuda_target_info(target).compute_capability_major >= 8
    runners = []

    try:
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
        runners.append(gpu_fp16)
        e_gpu_fp16 = float(
            np.asarray(
                gpu_fp16.run({"x": x_cancel, "w": w_ones}, sym_extents={"M": sz})[
                    "energy"
                ]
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
        runners.append(gpu_rec_cancel)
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
        runners.append(gpu_rec_ovf)
        e_gpu_rec_ovf = float(
            np.asarray(
                gpu_rec_ovf.run({"x": x_ovf, "w": w_ones}, sym_extents={"M": sz})[
                    "energy"
                ]
            )
        )
        assert np.isfinite(e_gpu_rec_ovf)
        assert abs(e_gpu_rec_ovf - ref_ovf) <= 1e-2

        # 3. BF16 cancellation case (Ampere+ sm_80 only): BF16 fails on real GPU, recommended passes!
        if supports_bf16:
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
            runners.append(gpu_bf16)
            e_gpu_bf16 = float(
                np.asarray(
                    gpu_bf16.run({"x": x_bf16, "w": w_ones}, sym_extents={"M": sz})[
                        "energy"
                    ]
                )
            )
            assert abs(e_gpu_bf16 - ref_bf16) > 0.5  # real GPU BF16 cancels to 0.0!

            e_gpu_rec_bf16 = float(
                np.asarray(
                    gpu_rec_cancel.run(
                        {"x": x_bf16, "w": w_ones}, sym_extents={"M": sz}
                    )["energy"]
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
                gpu_fp16.run({"x": x_good, "w": w_good}, sym_extents={"M": sz})[
                    "energy"
                ]
            )
        )
        assert np.isfinite(e_gpu_good)
        assert abs(e_gpu_good - ref_good) <= 5e-2
    finally:
        for runner in runners:
            runner.close()


def _make_issue71_radial_mlp(
    scale: float = 2.3, *, use_src_idx: bool = False
) -> tuple[Callable[[EdgeGraphInputs], tuple[SymbolicArray, SymbolicArray]], float]:
    """Build a smooth 1D radial MLP MLIP that intentionally ignores ``dst_type``."""
    rcut = 5.0
    w1 = np.array([[0.8, -0.6, 0.5, -0.4]], dtype=np.float32)
    w2 = np.array([[0.3], [-0.25], [0.2], [-0.15]], dtype=np.float32) * np.float32(
        scale
    )

    def _energy_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        x = r / rcut
        env = (1.0 - x) * (1.0 - x) * (1.0 + 2.0 * x)
        h = tr.tanh(r[:, None] @ tr.asarray(w1, dtype="float32"))
        e_ij = (h @ tr.asarray(w2, dtype="float32"))[:, 0] * env
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, e_ij, axis=0
        )
        if use_src_idx and g.src_idx is not None:
            atom_e = atom_e + tr.scatter_add(
                tr.zeros((g.n_atoms,), dtype="float32"), g.src_idx, 0.25 * e_ij, axis=0
            )
        return tr.sum(atom_e), atom_e

    return _energy_fn, rcut


def test_issue71_rejects_table_exceeding_assembled_atomic_force_tol_and_selects_finer() -> (
    None
):
    """Reject a 32-interval table whose edge_grad max passes (<7e-5) while
    assembled atomic force max fails (>7e-5), and pick 64 intervals when available."""
    energy_fn, rcut = _make_issue71_radial_mlp(scale=2.3)

    # 1. Exact issue #71 reproducer: candidate_intervals=(32,) with target_force_tol=7e-5
    rep_32 = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=11,
        trace_n_edges=37,
        target_energy_tol=1e-2,
        target_force_tol=7e-5,
        candidate_intervals=(32,),
    )
    assert rep_32.compressed is False
    assert rep_32.n_intervals is None
    assert rep_32.table_bytes == 0
    assert rep_32.best_rejected_edge_grad_max is not None
    assert rep_32.best_rejected_force_max is not None
    # Edge gradient error alone would have falsely passed, while assembled atomic force fails!
    assert rep_32.best_rejected_edge_grad_max < 7e-5
    assert rep_32.best_rejected_force_max > 7e-5
    assert "F_atom_max=" in rep_32.reason
    assert "unseen" in rep_32.reason.lower()
    assert rep_32.calibration_n_atoms == 11
    assert rep_32.calibration_n_edges == 37

    # 2. Finer candidate selection: (32, 64, 128) skips 32 and accepts 64!
    rep_fine = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=11,
        trace_n_edges=37,
        target_energy_tol=1e-2,
        target_force_tol=7e-5,
        candidate_intervals=(32, 64, 128),
    )
    assert rep_fine.compressed is True
    assert rep_fine.n_intervals == 64
    assert rep_fine.certified_force_max <= 7e-5
    assert rep_fine.edge_grad_max > 0.0
    assert rep_fine.edge_grad_rmse > 0.0
    assert "F_atom_max=" in rep_fine.reason
    assert "unseen" in rep_fine.reason.lower()

    # 3. Positive control: looser force tolerance still accepts 32 intervals.
    rep_pos = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=11,
        trace_n_edges=37,
        target_energy_tol=1e-2,
        target_force_tol=5e-4,
        candidate_intervals=(32, 64),
    )
    assert rep_pos.compressed is True
    assert rep_pos.n_intervals == 32
    assert rep_pos.certified_force_max == pytest.approx(
        rep_32.best_rejected_force_max, rel=1e-12
    )
    assert rep_pos.edge_grad_max == pytest.approx(
        rep_32.best_rejected_edge_grad_max, rel=1e-12
    )


def test_issue71_atomic_force_assembly_constructive_cancellation_and_fd_parity() -> (
    None
):
    """Verify signed atomic force assembly handles repeated indices constructively,
    cancels opposite errors, and matches ``-dE/dR`` finite differences."""
    # Constructive accumulation on repeated indices: 3 edges (dst=0, src=1)
    dst = np.array([0, 0, 0], dtype=np.int64)
    src = np.array([1, 1, 1], dtype=np.int64)
    dg = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    f_con = _assemble_atomic_forces(dg, dst, src, n_atoms=3)
    np.testing.assert_allclose(f_con[0], [3.0, 0.0, 0.0])
    np.testing.assert_allclose(f_con[1], [-3.0, 0.0, 0.0])
    np.testing.assert_allclose(f_con[2], [0.0, 0.0, 0.0])

    # Cancellation on repeated indices: equal and opposite edge gradient errors
    dg_cancel = np.array([[2.0, -1.0, 0.5], [-2.0, 1.0, -0.5]], dtype=np.float64)
    f_can = _assemble_atomic_forces(
        dg_cancel,
        np.array([0, 0], dtype=np.int64),
        np.array([1, 1], dtype=np.int64),
        n_atoms=2,
    )
    np.testing.assert_allclose(f_can, np.zeros((2, 3), dtype=np.float64))

    # Exact parity with -dE/dR for directed edge_vec[e] = R[src[e]] - R[dst[e]]
    energy_fn, rcut = _make_issue71_radial_mlp(scale=1.0)
    traced, _ = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        edge_dtype="float64",
        trace_n_atoms=4,
        trace_n_edges=6,
        include_src_idx=False,
    )
    rng = np.random.default_rng(71)
    coords = rng.uniform(0.0, 2.5, size=(4, 3)).astype(np.float64)
    dst_i = np.array([0, 0, 1, 1, 2, 3], dtype=np.int64)
    src_i = np.array([1, 2, 2, 3, 3, 0], dtype=np.int64)

    def _eval_at(pos: np.ndarray) -> tuple[float, np.ndarray]:
        evec = pos[src_i] - pos[dst_i]
        feeds = {
            **{k: np.asarray(v) for k, v in traced.weight_feeds.items()},
            "edge_vec": evec,
            "dst_idx": dst_i,
            "bar_energy": np.ones((), dtype=np.float64),
        }
        return _eval_energy_and_grad(traced, feeds)

    _, g0 = _eval_at(coords)
    f_assembled = _assemble_atomic_forces(g0, dst_i, src_i, n_atoms=4)
    eps = 1e-6
    f_fd = np.zeros_like(coords)
    for a in range(4):
        for c in range(3):
            p_plus = coords.copy()
            p_minus = coords.copy()
            p_plus[a, c] += eps
            p_minus[a, c] -= eps
            e_plus, _ = _eval_at(p_plus)
            e_minus, _ = _eval_at(p_minus)
            f_fd[a, c] = -(e_plus - e_minus) / (2.0 * eps)
    np.testing.assert_allclose(f_assembled, f_fd, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("include_src_idx", (False, True))
def test_issue71_include_src_idx_modes_preserve_model_inputs(
    include_src_idx: bool,
) -> None:
    """Verify both ``include_src_idx=False`` and ``include_src_idx=True`` assemble
    full signed atomic forces without adding unused runtime inputs to the model."""
    energy_fn, rcut = _make_issue71_radial_mlp(scale=1.5, use_src_idx=include_src_idx)
    rep = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=7,
        trace_n_edges=25,
        include_src_idx=include_src_idx,
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
        candidate_intervals=(64,),
    )
    assert rep.compressed is True
    live_inputs = {
        nd.attrs["name"] for nd in rep.traced.program.live_nodes if nd.op == "input"
    }
    assert "dst_type" not in live_inputs
    if include_src_idx:
        assert "src_idx" in live_inputs
    else:
        assert "src_idx" not in live_inputs

    # Independently recompute assembled atomic force error on the exact calibration graph
    ref_traced, ref_spec = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=7,
        trace_n_edges=25,
        include_src_idx=include_src_idx,
    )
    cal = _make_calibration_sample(
        ref_traced, ref_spec, r_min_phys=0.6, n_atoms=7, seed=2026
    )
    _, g_ref = _eval_energy_and_grad(ref_traced, cal.feeds)
    cand_feeds = dict(cal.feeds)
    for k, v in rep.traced.weight_feeds.items():
        cand_feeds[k] = np.asarray(v)
    _, g_cand = _eval_energy_and_grad(rep.traced, cand_feeds)
    df_atom = _assemble_atomic_forces(g_cand - g_ref, cal.dst_idx, cal.src_idx, 7)
    assert rep.certified_force_max == pytest.approx(
        float(np.max(np.abs(df_atom))), rel=1e-12
    )
    assert rep.certified_force_rmse == pytest.approx(
        float(np.sqrt(np.mean(df_atom * df_atom))), rel=1e-12
    )


@pytest.mark.parametrize("trace_n_atoms", (2, 3, 11))
def test_issue71_pruned_dst_type_respects_trace_n_atoms_and_full_coverage(
    trace_n_atoms: int,
) -> None:
    """When ``dst_type`` is pruned, calibration must neither crash for small
    ``trace_n_atoms`` (2, 3) nor truncate atom coverage at 4 for ``trace_n_atoms=11``."""
    energy_fn, rcut = _make_issue71_radial_mlp(scale=1.0)
    ref_traced, ref_spec = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=37,
        include_src_idx=False,
    )
    live_inputs = {
        nd.attrs["name"] for nd in ref_traced.program.live_nodes if nd.op == "input"
    }
    assert "dst_type" not in live_inputs

    # Both explicit n_atoms and inferred n_atoms (when dst_type is pruned) must match!
    for explicit in (trace_n_atoms, None):
        cal = _make_calibration_sample(
            ref_traced, ref_spec, r_min_phys=0.6, n_atoms=explicit, seed=2026
        )
        assert cal.n_atoms == trace_n_atoms
        assert int(np.min(cal.dst_idx)) == 0
        assert int(np.max(cal.dst_idx)) == trace_n_atoms - 1
        assert int(np.min(cal.src_idx)) == 0
        assert int(np.max(cal.src_idx)) == trace_n_atoms - 1
        assert set(cal.dst_idx.tolist()) == set(range(trace_n_atoms))
        assert set(cal.src_idx.tolist()) == set(range(trace_n_atoms))

    # End-to-end auto_compress_edge_mlip succeeds without out-of-bounds index crash!
    rep = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=37,
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
        candidate_intervals=(64,),
    )
    assert rep.compressed is True
    assert rep.calibration_n_atoms == trace_n_atoms
    assert rep.calibration_n_edges == 37


def test_issue70_fp32_gemm_accum_dtype_does_not_mask_fp32_error() -> None:
    """``gemm_precision='fp32'`` with ``accum_dtype='float64'`` must still contract
    FP32 GEMMs in FP32 and escalate to ``fp64`` when FP32 GEMM error exceeds tolerance."""
    i_sp = Index("i", IndexSpace("_mp_fp32_i", "matrix", 4))
    k_sp = Index("k", IndexSpace("_mp_fp32_k", "matrix", 16))
    j_sp = Index("j", IndexSpace("_mp_fp32_j", "matrix", 4))
    x_in = input_tensor("x", TensorSpec((i_sp, k_sp), dtype="float32", role="input"))
    w_in = input_tensor("w", TensorSpec((k_sp, j_sp), dtype="float32", role="input"))
    y = einsum("ik,kj->ij", x_in, w_in)
    scale = broadcast(
        constant(
            (Fraction(100000, 1),), TensorSpec((), dtype="float32", role="constant")
        ),
        (i_sp, j_sp),
        (),
    )
    obs = multiply(y, scale)
    prog = Program({"energy": reduce_sum(y, axes=(0, 1)), "obs": obs})

    # Construct float32 inputs where FP32 vs FP64 dot product differs by ~1e-6,
    # amplified by 100000 -> ~0.1 error on ``obs`` (far above tol=1e-2).
    rng = np.random.default_rng(701)
    x_arr = rng.uniform(0.5, 1.5, size=(4, 16)).astype(np.float32)
    w_arr = rng.uniform(0.5, 1.5, size=(16, 4)).astype(np.float32)
    fp32_y = np.einsum("ik,kj->ij", x_arr, w_arr, optimize=False).astype(np.float32)
    fp64_y = np.einsum(
        "ik,kj->ij", x_arr.astype(np.float64), w_arr.astype(np.float64), optimize=False
    ).astype(np.float32)
    assert float(np.max(np.abs((fp32_y - fp64_y) * 100000.0))) > 1e-2

    # Confirm simulated ("fp32", "float64") preserves FP32 GEMM error on obs.
    sim_fp32, _, status_fp32 = _eval_program_precision(
        prog, {"x": x_arr, "w": w_arr}, gemm_precision="fp32", accum_dtype="float64"
    )
    assert status_fp32 == "ok" and sim_fp32 is not None
    assert float(np.max(np.abs(sim_fp32["obs"] - fp64_y * 100000.0))) > 1e-2

    plan = synthesize_mixed_precision_plan(
        prog,
        {"x": x_arr, "w": w_arr},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan.recommended_gemm_precision == "fp64"
    assert plan.recommended_accum_dtype == "float64"
    assert plan.validated is True
    assert plan.calibration_passed is True
    assert all(
        a.recommended_tier == "fp64_accum"
        for a in plan.op_assignments
        if a.op == "einsum"
    )


def test_issue70_float64_gemms_preserved_in_fp64() -> None:
    """Native float64 GEMMs must never be downgraded to fp16/bf16/fp32."""
    prog = _build_scaled_gemm_energy_program(
        16, 16, 16, scale_num=1, scale_den=256, dtype="float64"
    )
    rng = np.random.default_rng(702)
    x_f64 = rng.uniform(0.5, 1.5, size=(16, 16)).astype(np.float64)
    w_f64 = rng.uniform(0.05, 0.15, size=(16, 16)).astype(np.float64)

    plan = synthesize_mixed_precision_plan(
        prog,
        {"x": x_f64, "w": w_f64},
        target="sm_120",
        target_energy_tol=5e-2,
        target_force_tol=5e-2,
    )
    assert plan.recommended_gemm_precision == "fp64"
    assert plan.recommended_accum_dtype == "float64"
    assert plan.validated is True
    assert plan.calibration_passed is True
    assert plan.measured_energy_error == 0.0
    assert all(
        a.recommended_tier == "fp64_accum"
        for a in plan.op_assignments
        if a.op == "einsum"
    )


def test_issue70_incomparable_fp16_and_bf16_gemms_reconcile_assignments() -> None:
    """When one GEMM is FP16-only (precision) and another is BF16-only (range),
    global precision must promote to fp32 and reconcile all GEMM assignments."""
    i_sp = Index("i", IndexSpace("_mp_inc_i", "matrix", 16))
    k_sp = Index("k", IndexSpace("_mp_inc_k", "matrix", 16))
    j_sp = Index("j", IndexSpace("_mp_inc_j", "matrix", 16))
    x1 = input_tensor("x1", TensorSpec((i_sp, k_sp), dtype="float32", role="input"))
    w1 = input_tensor("w1", TensorSpec((k_sp, j_sp), dtype="float32", role="input"))
    x2 = input_tensor("x2", TensorSpec((i_sp, k_sp), dtype="float32", role="input"))
    w2 = input_tensor("w2", TensorSpec((k_sp, j_sp), dtype="float32", role="input"))
    y1 = einsum("ik,kj->ij", x1, w1)
    y2 = einsum("ik,kj->ij", x2, w2)
    scale = constant(
        (Fraction(1, 256),), TensorSpec((), dtype="float32", role="constant")
    )
    energy = multiply(reduce_sum(add(y1, y2), axes=(0, 1)), scale)
    prog = Program({"energy": energy})

    # GEMM 1: cancel_cond=7.0 -> passes FP16 (7*9.77e-4=6.84e-3 <= 1e-2) but fails BF16 (7*7.81e-3=5.47e-2 > 1e-2).
    x1_arr = np.zeros((16, 16), dtype=np.float32)
    x1_arr[:, 0] = 4.0
    x1_arr[:, 1] = -3.0
    w1_arr = np.zeros((16, 16), dtype=np.float32)
    w1_arr[:2, :] = 1.0

    # GEMM 2: x2 ~ 68000 overflows FP16 (>65504) but is well-conditioned in BF16 (cancel_cond=1.0).
    rng = np.random.default_rng(703)
    x2_arr = rng.uniform(66000.0, 72000.0, size=(16, 16)).astype(np.float32)
    w2_arr = np.full((16, 16), 1.0 / (16.0 * 68000.0), dtype=np.float32)

    plan = synthesize_mixed_precision_plan(
        prog,
        {"x1": x1_arr, "w1": w1_arr, "x2": x2_arr, "w2": w2_arr},
        target="sm_120",
        target_energy_tol=4e-2,
        target_force_tol=4e-2,
    )
    assert plan.recommended_gemm_precision == "fp32"
    assert plan.validated is True
    assert plan.calibration_passed is True
    gemm_assigns = [a for a in plan.op_assignments if a.op == "einsum"]
    assert len(gemm_assigns) == 2
    assert all(a.recommended_tier == "fp32" for a in gemm_assigns)
    assert "incompatib" in plan.rationale.lower()


def test_issue70_unvalidated_when_eval_fails_or_no_fp_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plans must set ``validated=False`` whenever end-to-end validation could not
    run (non-arithmetic eval error or no floating-point outputs)."""
    # 1. Program with no floating-point outputs
    n_sp = Index("n", IndexSpace("_mp_int_n", "matrix", 4))
    idx_in = input_tensor("idx", TensorSpec((n_sp,), dtype="int64", role="input"))
    prog_int = Program({"out": idx_in})
    plan_int = synthesize_mixed_precision_plan(
        prog_int,
        {"idx": np.arange(4, dtype=np.int64)},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    assert plan_int.validated is False
    assert plan_int.calibration_passed is False
    assert "unvalidated" in plan_int.rationale.lower()

    # 2. Non-arithmetic ValueError (e.g. unsupported primitive) classified as eval_error
    prog_fp = _build_scaled_gemm_energy_program(16, 16, 16, scale_num=1, scale_den=256)
    rng = np.random.default_rng(704)
    feeds_fp = {
        "x": rng.uniform(0.5, 1.5, size=(16, 16)).astype(np.float32),
        "w": rng.uniform(0.05, 0.15, size=(16, 16)).astype(np.float32),
    }

    import generative_compiler.tensor.interpreter as interp_mod

    orig_eval = interp_mod._evaluate

    def _boom_unsupported(
        node: Node,
        operands: Any,
        feeds: dict[str, np.ndarray],
        accumulation_dtype: Any = None,
    ) -> Any:
        if node.op == "multiply":
            raise ValueError("unsupported interpreter primitive: mock_op")
        return orig_eval(node, operands, feeds, accumulation_dtype)

    monkeypatch.setattr(interp_mod, "_evaluate", _boom_unsupported)
    outs, err_msg, status = _eval_program_precision(
        prog_fp, feeds_fp, gemm_precision="fp32", accum_dtype="float32"
    )
    assert outs is None
    assert status == "eval_error"
    assert err_msg is not None and "evaluation error" in err_msg

    # When _eval_program_precision fails on candidate validation (while _run works),
    # synthesize_mixed_precision_plan must return validated=False!
    monkeypatch.setattr(interp_mod, "_evaluate", orig_eval)
    import generative_compiler.mlip.auto_compress as ac_mod

    def _eval_ref_only(
        program: Program,
        feeds: dict[str, np.ndarray],
        *,
        gemm_precision: str,
        accum_dtype: str,
    ) -> tuple[dict[str, np.ndarray] | None, str | None, str]:
        if gemm_precision == "fp64":
            return {"energy": np.array(1.0, dtype=np.float32)}, None, "ok"
        return None, "evaluation error: unsupported op", "eval_error"

    monkeypatch.setattr(ac_mod, "_eval_program_precision", _eval_ref_only)
    plan_unval = synthesize_mixed_precision_plan(
        prog_fp,
        feeds_fp,
        target="sm_120",
        target_energy_tol=5e-2,
        target_force_tol=5e-2,
    )
    assert plan_unval.validated is False
    assert plan_unval.calibration_passed is False
    assert "unvalidated" in plan_unval.rationale.lower()


def test_issue71_self_edge_periodic_images_do_not_cancel_force_certification() -> None:
    """Periodic self-image edges (``trace_n_atoms=1`` or single-atom species)
    must not cancel ``+dg`` and ``-dg`` to zero and falsely pass certification."""
    # Direct unit test on self-edges
    dg = np.array([[0.1, -0.2, 0.3], [0.05, -0.1, 0.2]], dtype=np.float64)
    f_self = _assemble_atomic_forces(
        dg,
        np.array([0, 0], dtype=np.int64),
        np.array([0, 0], dtype=np.int64),
        n_atoms=1,
    )
    assert f_self.shape == (2, 3)
    np.testing.assert_allclose(f_self[0], np.sum(dg, axis=0))
    np.testing.assert_allclose(f_self[1], -np.sum(dg, axis=0))

    # Case A: single-species trace_n_atoms=1 -> all edges are (0, 0) self-edges!
    energy_fn, rcut = _make_issue71_radial_mlp(scale=2.0)
    rep_1 = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=1,
        trace_n_edges=37,
        target_energy_tol=1.0,
        target_force_tol=1e-12,
        candidate_intervals=(8,),
    )
    assert rep_1.compressed is False
    assert rep_1.best_rejected_force_max is not None
    assert rep_1.best_rejected_force_max > 1e-6

    # Case B: two-species ("O", "H") with trace_n_atoms=2 -> O-O and H-H are self-edges!
    # Mask cross-species edges to 0 so ONLY self-edges contribute to forces.
    w1 = np.array([[0.8, -0.6, 0.5, -0.4]], dtype=np.float32)
    w2 = np.array([[0.6], [-0.5], [0.4], [-0.3]], dtype=np.float32)

    def _same_species_only_mlip(
        g: EdgeGraphInputs,
    ) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        x = r / rcut
        env = (1.0 - x) * (1.0 - x) * (1.0 + 2.0 * x)
        h = tr.tanh(r[:, None] @ tr.asarray(w1, dtype="float32"))
        e_rad = (h @ tr.asarray(w2, dtype="float32"))[:, 0] * env
        same_sp = ((g.dst_type_e == 0) & (g.src_type_e == 0)) | (
            (g.dst_type_e == 1) & (g.src_type_e == 1)
        )
        e_ij = tr.where(same_sp, e_rad, 0.0)
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, e_ij, axis=0
        )
        return tr.sum(atom_e), atom_e

    rep_2 = auto_compress_edge_mlip(
        _same_species_only_mlip,
        rcut=rcut,
        species=("O", "H"),
        trace_n_atoms=2,
        trace_n_edges=37,
        target_energy_tol=1.0,
        target_force_tol=1e-12,
        candidate_intervals=(8,),
    )
    assert rep_2.compressed is False
    assert rep_2.best_rejected_force_max is not None
    assert rep_2.best_rejected_force_max > 1e-6


def test_issue71_best_rejected_ranks_by_normalized_tolerance_ratio() -> None:
    """When multiple candidates fail tolerance, ``best_rejected`` tracks the
    candidate with the lowest ``max(e_err / e_tol, f_max / f_tol)`` ratio."""
    energy_fn, rcut = _make_issue71_radial_mlp(scale=2.3)
    rep_16 = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=11,
        trace_n_edges=37,
        target_energy_tol=1e-12,
        target_force_tol=1.0,
        candidate_intervals=(16,),
    )
    rep_64 = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=11,
        trace_n_edges=37,
        target_energy_tol=1e-12,
        target_force_tol=1.0,
        candidate_intervals=(64,),
    )
    rep_both = auto_compress_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=("Ar",),
        trace_n_atoms=11,
        trace_n_edges=37,
        target_energy_tol=1e-12,
        target_force_tol=1.0,
        candidate_intervals=(16, 64),
    )
    assert rep_both.compressed is False
    assert rep_16.best_rejected_energy_err is not None
    assert rep_64.best_rejected_energy_err is not None
    assert rep_both.best_rejected_energy_err == pytest.approx(
        min(rep_16.best_rejected_energy_err, rep_64.best_rejected_energy_err), rel=1e-12
    )
