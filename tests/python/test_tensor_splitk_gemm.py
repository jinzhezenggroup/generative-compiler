"""Tests for shape-aware deterministic split-K GEMM lowering and arena reuse."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import Index, IndexSpace, Program, TensorSpec, einsum
from generative_compiler.tensor.cuda_emit import emit_cuda
from generative_compiler.tensor.cuda_gemm import (
    SPLITK_CUBLAS_WORKSPACE_THRESHOLD,
    SPLITK_DEFAULT_MAX_SPLITS,
    SPLITK_DEFAULT_MIN_CHUNK,
    select_splitk_splits,
)
from generative_compiler.tensor.cuda_plan import (
    ALIGNMENT,
    TensorSchedule,
    aligned,
    estimated_cuda_launches,
    plan_cuda,
)
from generative_compiler.tensor.ir import add, input_tensor

ROOT = Path(__file__).resolve().parents[2]


def _tall_skinny_program(
    m: int,
    n: int,
    k: int,
    *,
    a_trans: bool = False,
    b_trans: bool = False,
    dtype: str = "float64",
) -> Program:
    mi = Index("m", IndexSpace(f"m_{m}", "matrix", m))
    ni = Index("n", IndexSpace(f"n_{n}", "matrix", n))
    ki = Index("k", IndexSpace(f"k_{k}", "matrix", k))
    a_axes = (ki, mi) if a_trans else (mi, ki)
    b_axes = (ni, ki) if b_trans else (ki, ni)
    a = input_tensor("A", TensorSpec(a_axes, dtype=dtype, role="input"))
    b = input_tensor("B", TensorSpec(b_axes, dtype=dtype, role="input"))
    eq = f"{'km' if a_trans else 'mk'},{'nk' if b_trans else 'kn'}->mn"
    out = einsum(eq, a, b)
    return Program({"C": out})


def test_select_splitk_splits_boundaries() -> None:
    assert select_splitk_splits(0, 36, 100_000) == 1
    assert select_splitk_splits(36, 0, 100_000) == 1
    assert select_splitk_splits(36, 36, 0) == 1
    assert select_splitk_splits(36, 36, 100_000, batch=2) == 1
    assert select_splitk_splits(256, 256, 100_000) == 1  # output > 16384
    assert select_splitk_splits(36, 36, 2 * SPLITK_DEFAULT_MIN_CHUNK - 1) == 1
    assert select_splitk_splits(128, 128, 16 * 128 - 1, min_chunk=64) == 1
    assert select_splitk_splits(36, 36, 2 * SPLITK_DEFAULT_MIN_CHUNK) == 2
    assert select_splitk_splits(36, 36, 5 * SPLITK_DEFAULT_MIN_CHUNK + 77) == 5
    assert (
        select_splitk_splits(36, 36, 100 * SPLITK_DEFAULT_MIN_CHUNK)
        == SPLITK_DEFAULT_MAX_SPLITS
    )


@pytest.mark.parametrize(
    "a_trans,b_trans,expected_kind",
    [
        (False, False, "direct-NN"),
        (False, True, "direct-NT"),
        (True, False, "direct-TN"),
        (True, True, "direct-TT"),
    ],
)
def test_plan_enables_splitk_and_emits_splitk_gemm_for_all_transposes(
    a_trans: bool, b_trans: bool, expected_kind: str
) -> None:
    target = cuda_target_info("sm_120")
    program = _tall_skinny_program(36, 36, 65_539, a_trans=a_trans, b_trans=b_trans)
    plan = plan_cuda(program, target, library_bytes=0)
    gemm_steps = [s for s in plan.steps if s.gemm.startswith("direct-")]
    assert len(gemm_steps) == 1
    step = gemm_steps[0]
    assert step.gemm == expected_kind
    assert step.splitk_splits == 65_539 // SPLITK_DEFAULT_MIN_CHUNK
    assert step.splitk_offset >= 0
    assert step.splitk_offset % ALIGNMENT == 0

    # Verify scratch interval does not overlap live inputs or output.
    sk_start = step.splitk_offset
    sk_end = sk_start + aligned(step.splitk_splits * 36 * 36 * 8)
    for live_idx in (*step.inputs, plan.outputs[0][1]):
        live_step = plan.steps[live_idx]
        l_start = live_step.offset
        l_end = l_start + aligned(
            live_step.node.spec.size * live_step.node.spec.itemsize
        )
        assert sk_end <= l_start or l_end <= sk_start

    # Non-divisible K has batched GEMM + reduction + tail GEMM + post-check + error reset.
    assert estimated_cuda_launches(plan) == 5
    source = emit_cuda(plan)
    assert "splitk_gemm(" in source
    payload_steps = plan.to_payload()["steps"]
    assert isinstance(payload_steps, list)
    output_step_payload = payload_steps[plan.outputs[0][1]]
    assert isinstance(output_step_payload, dict)
    assert "splitk_splits" in output_step_payload


def test_splitk_scratch_reuses_dead_arena_hole_with_zero_extra_bytes() -> None:
    """Dead earlier intermediate buffers are reused for split-K partial scratch."""
    target = cuda_target_info("sm_120")
    m, k = 32, 32_768
    mi = Index("m", IndexSpace("m32", "matrix", m))
    ni = Index("n", IndexSpace("n32", "matrix", m))
    ki = Index("k", IndexSpace("k32k", "matrix", k))
    a = input_tensor("A", TensorSpec((mi, ki), dtype="float64", role="input"))
    b = input_tensor("B", TensorSpec((ki, ni), dtype="float64", role="input"))
    # Create an intermediate A1 of shape (32, 32768) = 8 MiB that is transformed
    # into A2 = A1 + A1 and dies before the split-K GEMM (which only needs 64 KiB).
    a1 = add(a, a)
    a2 = add(a1, a1)
    out = einsum("mk,kn->mn", a2, b)
    program = Program({"C": out})

    plan_plain = plan_cuda(
        program,
        target,
        schedule=TensorSchedule(views=False, fuse=False, splitk_gemm=False),
        library_bytes=0,
    )
    plan_splitk = plan_cuda(
        program,
        target,
        schedule=TensorSchedule(views=False, fuse=False, splitk_gemm=True),
        library_bytes=0,
    )
    gemm_step = next(s for s in plan_splitk.steps if s.gemm.startswith("direct-"))
    assert gemm_step.splitk_splits == k // SPLITK_DEFAULT_MIN_CHUNK
    assert gemm_step.splitk_offset >= 0
    # Zero extra arena bytes: split-K partial scratch fits inside dead A1's arena hole.
    assert plan_splitk.arena_bytes == plan_plain.arena_bytes


def test_splitk_shrinks_automatically_under_tight_budget() -> None:
    target = cuda_target_info("sm_120")
    program = _tall_skinny_program(36, 36, 131_072)
    plan_plain = plan_cuda(
        program, target, schedule=TensorSchedule(splitk_gemm=False), library_bytes=0
    )
    # Give exact budget of plain plan: split-K must fall back gracefully without raising.
    plan_tight = plan_cuda(
        program,
        target,
        schedule=TensorSchedule(splitk_gemm=True),
        library_bytes=0,
        max_bytes=plan_plain.peak_bytes,
    )
    gemm_step = next(s for s in plan_tight.steps if s.gemm.startswith("direct-"))
    assert gemm_step.splitk_splits == 1
    assert plan_tight.peak_bytes <= plan_plain.peak_bytes

    # Give enough headroom for 4 splits (but not 32): split-K should adaptively shrink.
    four_splits_bytes = aligned(4 * 36 * 36 * 8)
    plan_partial = plan_cuda(
        program,
        target,
        schedule=TensorSchedule(splitk_gemm=True),
        library_bytes=0,
        max_bytes=plan_plain.peak_bytes + four_splits_bytes,
    )
    partial_step = next(s for s in plan_partial.steps if s.gemm.startswith("direct-"))
    assert 2 <= partial_step.splitk_splits <= 4
    assert plan_partial.peak_bytes <= plan_plain.peak_bytes + four_splits_bytes


def test_splitk_disabled_workspace_and_non_tall_skinny_keep_plain_gemm() -> None:
    target = cuda_target_info("sm_120")
    tall = _tall_skinny_program(36, 36, 65_536)
    plan_off = plan_cuda(
        tall, target, schedule=TensorSchedule(splitk_gemm=False), library_bytes=0
    )
    step_off = next(s for s in plan_off.steps if s.gemm.startswith("direct-"))
    assert step_off.splitk_splits == 1
    assert "splitk_gemm(" not in emit_cuda(plan_off)

    # When cuBLAS has >= 256 KiB workspace, defer to cuBLAS's internal split-K kernel.
    plan_ws = plan_cuda(
        tall,
        target,
        schedule=TensorSchedule(splitk_gemm=True),
        library_bytes=SPLITK_CUBLAS_WORKSPACE_THRESHOLD,
    )
    step_ws = next(s for s in plan_ws.steps if s.gemm.startswith("direct-"))
    assert step_ws.splitk_splits == 1
    assert "splitk_gemm(" not in emit_cuda(plan_ws)

    # Square GEMM stays on plain cuBLAS GEMM even with zero workspace.
    square = _tall_skinny_program(256, 256, 256)
    plan_sq = plan_cuda(square, target, library_bytes=0)
    step_sq = next(s for s in plan_sq.steps if s.gemm.startswith("direct-"))
    assert step_sq.splitk_splits == 1
    assert "splitk_gemm(" not in emit_cuda(plan_sq)


@pytest.mark.parametrize("standard", ("c++17", "c++20"))
def test_splitk_column_gemm_selector_cpp_contract(
    tmp_path: Path, standard: str
) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None
    runtime = (ROOT / "src/tensor/cuda_runtime.cuh").read_text()
    marker = "inline int select_splitk_column_gemm_splits("
    start = runtime.index(marker)
    depth = 0
    end = start
    for idx in range(start, len(runtime)):
        if runtime[idx] == "{":
            depth += 1
        elif runtime[idx] == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    selector = runtime[start:end]
    probe = tmp_path / "splitk_selector.cpp"
    probe.write_text(
        "#include <algorithm>\n#include <cassert>\n#include <climits>\n#include <cstddef>\n"
        + selector
        + r"""
int main() {
  assert(select_splitk_column_gemm_splits(0, 36, 100000, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 0, 100000, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, -1, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(INT_MAX, INT_MAX, 100000, 1000000) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, 200000, 36 * 36 * 2 - 1) == 1);
  assert(select_splitk_column_gemm_splits(36, 36, 200000, 36 * 36 * 2) == 2);
  assert(select_splitk_column_gemm_splits(36, 36, 4096 * 7 + 5, 1000000) == 7);
  assert(select_splitk_column_gemm_splits(36, 36, 3500000, 1000000, 64, 4096) == 64);
  return 0;
}
"""
    )
    exe = tmp_path / f"splitk_selector_{standard}"
    subprocess.run(
        [
            compiler,
            f"-std={standard}",
            "-O0",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic-errors",
            str(probe),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(exe)], check=True, timeout=15)


@pytest.mark.skipif(
    os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") != "1",
    reason="requires explicit allocated-GPU opt-in",
)
@pytest.mark.parametrize("dtype", ("float64", "float32"))
@pytest.mark.parametrize(
    "a_trans,b_trans",
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_splitk_cuda_parity_and_determinism_all_transposes(
    tmp_path: Path, dtype: str, a_trans: bool, b_trans: bool
) -> None:
    from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generative_compiler.tensor.cuda_execute import PreparedCuda, compile_cuda

    nvcc = Path(os.environ.get("GENERATIVEQC_NVCC", shutil.which("nvcc") or ""))
    target = cuda_target_info(os.environ.get("GENERATIVEQC_TENSOR_ARCH", "sm_120"))
    compiler = CudaCompilerAdapter(nvcc, target)

    m, n, k = 36, 36, 65_539  # non-divisible K exercises tail GEMM
    rng = np.random.default_rng(42)
    np_dtype = np.float64 if dtype == "float64" else np.float32
    a_arr = rng.standard_normal((k, m) if a_trans else (m, k)).astype(np_dtype)
    b_arr = rng.standard_normal((n, k) if b_trans else (k, n)).astype(np_dtype)
    expected = (a_arr.T if a_trans else a_arr) @ (b_arr.T if b_trans else b_arr)

    program = _tall_skinny_program(
        m, n, k, a_trans=a_trans, b_trans=b_trans, dtype=dtype
    )
    plan = plan_cuda(
        program, target, schedule=TensorSchedule(splitk_gemm=True), library_bytes=0
    )
    gemm_step = next(s for s in plan.steps if s.gemm.startswith("direct-"))
    assert gemm_step.splitk_splits == k // SPLITK_DEFAULT_MIN_CHUNK

    artifact = compile_cuda(
        plan, compiler, tmp_path / f"cache_{dtype}_{int(a_trans)}{int(b_trans)}"
    )
    with PreparedCuda(plan, artifact) as prepared:
        out1 = prepared.execute({"A": a_arr, "B": b_arr}).outputs["C"]
        out2 = prepared.execute({"A": a_arr, "B": b_arr}).outputs["C"]
    # Bit-for-bit deterministic across repeated executions (no atomics).
    np.testing.assert_array_equal(out1, out2)
    if dtype == "float64":
        np.testing.assert_allclose(out1, expected, atol=1e-10, rtol=1e-11)
    else:
        np.testing.assert_allclose(out1, expected, atol=5e-3, rtol=1e-4)
