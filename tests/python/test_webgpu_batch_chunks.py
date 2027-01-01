"""Host-testable WebGPU device-limit batch chunking, subgroup gating, and parity tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    WEBGPU_DEFAULT_MAX_BUFFER_SIZE,
    WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE,
    WEBGPU_U32_MAX,
    Index,
    IndexSpace,
    Node,
    Program,
    TensorSpec,
    WebGPUDeviceCapabilities,
    WebGPUDeviceLimits,
    WebGPULimitError,
    add,
    broadcast,
    einsum,
    emit_webgpu_reduction_wgsl,
    execute,
    execute_webgpu_batch_chunks_reference,
    gather,
    indexed_gather,
    input_tensor,
    multiply,
    plan_webgpu_batch_chunks,
    prove_webgpu_batch_axis_independence,
    reduce_sum,
    reshape,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    scatter_add,
    segment_sum,
    slice_tensor,
    tanh,
    transpose,
    webgpu_plan_cache_key,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.dynamic_symbolic import propagate_symbolic_shapes
from generative_compiler.tensor.webgpu_emit import emit_webgpu_dynamic_bundle

if TYPE_CHECKING:
    from generative_compiler.tensor import WebGPUBatchChunkPlan

TARGET = cuda_target_info("sm_80")
NO_FUSE_SCHED = TensorSchedule(views=False, fuse=False, direct_gemm=False)
GEMM_SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _idx(
    name: str, size: int, *, space_name: str | None = None, kind: str = "batch"
) -> Index:
    return Index(name, IndexSpace(space_name or f"_extent_{name}_{size}", kind, size))


def _square_program(features: int, trace_rows: int = 4) -> Program:
    n = _idx("n", trace_rows, space_name="N", kind="batch")
    f = _idx("f", features, space_name="F", kind="matrix")
    x = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))
    y = multiply(x, x)
    return Program({"y": y})


def _mlp_reduce_program(in_f: int = 16, out_f: int = 8, trace_rows: int = 4) -> Program:
    n = _idx("n", trace_rows, space_name="N", kind="batch")
    f = _idx("f", in_f, space_name="F", kind="matrix")
    h = _idx("h", out_f, space_name="H", kind="matrix")
    x = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))
    w = input_tensor("W", TensorSpec((f, h), dtype="float32", role="parameter"))
    b = input_tensor("b", TensorSpec((h,), dtype="float32", role="parameter"))
    mm = einsum("nf,fh->nh", x, w)
    b_row = broadcast(b, (n, h), (1,))
    act = tanh(add(mm, b_row))
    row_sum = reduce_sum(act, (1,))
    return Program({"act": act, "row_sum": row_sum})


def _assert_all_chunk_limits(plan: WebGPUBatchChunkPlan) -> None:
    lim = plan.limits
    for ch in plan.chunks:
        assert ch.work_arena_bytes <= lim.max_storage_buffer_binding_size
        assert ch.work_arena_bytes <= lim.max_buffer_size
        assert ch.work_arena_bytes <= WEBGPU_U32_MAX
        assert ch.work_arena_words <= WEBGPU_U32_MAX
        assert ch.weights_arena_bytes <= lim.max_storage_buffer_binding_size
        assert ch.weights_arena_bytes <= lim.max_buffer_size
        assert ch.staging_bytes <= lim.max_buffer_size
        if lim.memory_budget_bytes is not None:
            assert ch.total_device_bytes <= lim.memory_budget_bytes
        for off in ch.slot_byte_offsets.values():
            assert off % lim.min_storage_buffer_offset_alignment == 0
            assert off % 4 == 0
        for d in ch.dispatches:
            gx, gy, gz = d.workgroups
            assert gx <= lim.max_compute_workgroups_per_dimension
            assert gy <= lim.max_compute_workgroups_per_dimension
            assert gz <= lim.max_compute_workgroups_per_dimension
            assert d.total_elements <= WEBGPU_U32_MAX
            assert d.workgroup_bytes <= lim.max_compute_workgroup_storage_size
            wx, wy, wz = d.workgroup_size
            assert wx <= lim.max_compute_workgroup_size_x
            assert wy <= lim.max_compute_workgroup_size_y
            assert wz <= lim.max_compute_workgroup_size_z
            assert wx * wy * wz <= lim.max_compute_invocations_per_workgroup


def test_exact_limit_fits_unchunked_and_one_row_over_chunks_128mib() -> None:
    """Exact 128 MiB fits unchunked (chunked=False); +1 row splits and matches CPU."""
    # Case A: 64 FP32 features/row -> 2 slots (x, y) = 2 * 64 * 4 = 512 B/row.
    # At N = 262,144: work_arena = 262,144 * 512 = 134,217,728 B = EXACT 128 MiB.
    prog_64 = _square_program(features=64)
    default_limits = WebGPUDeviceLimits()

    exact_plan = plan_webgpu_batch_chunks(
        prog_64,
        {"N": 262_144},
        limits=default_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert exact_plan.chunked is False
    assert exact_plan.chunk_size == 262_144
    assert len(exact_plan.chunks) == 1
    assert exact_plan.chunks[0].base_row == 0
    assert exact_plan.chunks[0].valid_length == 262_144
    assert exact_plan.chunks[0].is_tail is False
    assert (
        exact_plan.chunks[0].work_arena_bytes
        == WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
    )
    _assert_all_chunk_limits(exact_plan)

    # One row over: N = 262,145 -> work_arena = 134,218,240 B = 128 MiB + 512 B.
    over_plan_64 = plan_webgpu_batch_chunks(
        prog_64,
        {"N": 262_145},
        limits=default_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert over_plan_64.chunked is True
    assert over_plan_64.unchunked_failure is not None
    assert over_plan_64.unchunked_failure.required_bytes == 134_218_240
    assert (
        over_plan_64.unchunked_failure.limit_value
        == WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
    )
    assert [(c.base_row, c.valid_length, c.is_tail) for c in over_plan_64.chunks] == [
        (0, 262_144, False),
        (262_144, 1, True),
    ]
    _assert_all_chunk_limits(over_plan_64)

    # Case B (Motivating issue #82 capacity case):
    # FP32 y = x * x with 128 features/row at N = 262,145 rows.
    # Single slot alone needs 262,145 * 128 * 4 = 134,218,240 B (+512 B over 128 MiB).
    prog_128 = _square_program(features=128)
    # Exact 128 MiB work_arena limit for 128 features is N = 131,072 (64 MiB x + 64 MiB y).
    exact_128_default = plan_webgpu_batch_chunks(
        prog_128,
        {"N": 131_072},
        limits=default_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert exact_128_default.chunked is False
    assert (
        exact_128_default.chunks[0].work_arena_bytes
        == WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
    )
    _assert_all_chunk_limits(exact_128_default)

    # With 256 MiB storage binding limit, N = 262,144 fits unchunked and 262,145 splits.
    limits_256 = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=WEBGPU_DEFAULT_MAX_BUFFER_SIZE,
        max_buffer_size=WEBGPU_DEFAULT_MAX_BUFFER_SIZE,
    )
    exact_128_256 = plan_webgpu_batch_chunks(
        prog_128,
        {"N": 262_144},
        limits=limits_256,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert exact_128_256.chunked is False
    assert exact_128_256.chunks[0].work_arena_bytes == WEBGPU_DEFAULT_MAX_BUFFER_SIZE

    over_128 = plan_webgpu_batch_chunks(
        prog_128,
        {"N": 262_145},
        limits=default_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert over_128.chunked is True
    assert over_128.unchunked_failure is not None
    assert over_128.unchunked_failure.failing_resource == "work_slot_storage_binding"
    assert over_128.unchunked_failure.required_bytes == 134_218_240
    assert (
        over_128.unchunked_failure.limit_value
        == WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
    )
    assert [(c.base_row, c.valid_length, c.is_tail) for c in over_128.chunks] == [
        (0, 131_072, False),
        (131_072, 131_072, False),
        (262_144, 1, True),
    ]
    _assert_all_chunk_limits(over_128)

    # Full numerical parity against unchunked CPU reference for N = 262,145 x 128!
    rng = np.random.default_rng(82)
    x_full = rng.standard_normal((262_145, 128)).astype(np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog_128,
        over_128,
        {"x": x_full},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert sim.chunks_executed == 3
    assert sim.chunk_ranges == ((0, 131_072), (131_072, 131_072), (262_144, 1))
    np.testing.assert_array_equal(sim.outputs["y"], x_full * x_full)


def test_odd_tail_chunks_and_host_streaming_parity() -> None:
    """N=1000 with chunk size 300 yields 300,300,300,100 and bit-exact parity."""
    prog = _square_program(features=16)
    # 16 FP32 features/row -> 64 B/slot/row -> 128 B/row total for (x, y).
    # Alignment 256 B: 300 rows -> 300*64 = 19,200 B (exact multiple of 256 B) per slot -> 38,400 B arena.
    # Setting max_storage_buffer_binding_size = 38,400 B naturally yields chunk_size = 300!
    limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=38_400,
        max_buffer_size=65_536,
        min_storage_buffer_offset_alignment=256,
    )
    plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 1000},
        limits=limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert plan.chunked is True
    assert plan.chunk_size == 300
    assert [(c.base_row, c.valid_length, c.is_tail) for c in plan.chunks] == [
        (0, 300, False),
        (300, 300, False),
        (600, 300, False),
        (900, 100, True),
    ]
    _assert_all_chunk_limits(plan)

    # Verify params_u32 encodes (total_elems, grid_x, zm, base_row, valid_length)
    # so odd tails never touch out-of-bounds rows.
    tail = plan.chunks[-1]
    assert tail.dispatches[0].base_row == 900
    assert tail.dispatches[0].valid_length == 100
    assert tail.dispatches[0].total_elements == 100 * 16
    assert tail.dispatches[0].params_u32[0] == 100 * 16
    assert tail.dispatches[0].params_u32[3] == 900
    assert tail.dispatches[0].params_u32[4] == 100

    # Verify host streaming JS helper and JSON payload round-trip cleanly.
    js_src = plan.host_streaming_js()
    assert "executeChunkPlan" in js_src
    assert "slot_meta_u32" in js_src
    assert "paramsStaging" in js_src
    payload = plan.to_payload()
    assert payload["chunked"] is True
    assert len(payload["chunks"]) == 4

    rng = np.random.default_rng(7)
    x_full = rng.standard_normal((1000, 16)).astype(np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog,
        plan,
        {"x": x_full},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert sim.chunks_executed == 4
    assert sim.chunk_ranges == ((0, 300), (300, 300), (600, 300), (900, 100))
    np.testing.assert_array_equal(sim.outputs["y"], x_full * x_full)


def test_empty_batch_zero_dispatches_and_valid_empty_output() -> None:
    """N=0 emits 0 dispatches and reconstructs empty output with exact shape/dtype."""
    prog = _square_program(features=128)
    plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 0},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert plan.chunked is False
    assert plan.total_rows == 0
    assert plan.chunk_size == 0
    assert plan.chunks == ()
    assert plan.total_dispatches == 0

    x_empty = np.empty((0, 128), dtype=np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog,
        plan,
        {"x": x_empty},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert sim.chunks_executed == 0
    assert sim.total_dispatches == 0
    assert sim.outputs["y"].shape == (0, 128)
    assert sim.outputs["y"].dtype == np.float32


def test_shared_immutable_weights_unchanged_across_chunks_and_mlp_parity() -> None:
    """Shared immutable weights stay resident and unchanged while MLP+reduce chunks match CPU."""
    prog = _mlp_reduce_program(in_f=16, out_f=8, trace_rows=4)
    # Tighten memory budget so N=250 must split into multiple chunks with odd tail.
    limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=16_384,
        max_buffer_size=32_768,
        memory_budget_bytes=28_000,
    )
    plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 250},
        limits=limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("W", "b"),
    )
    assert plan.chunked is True
    assert len(plan.chunks) > 1
    assert plan.chunks[-1].is_tail is True
    _assert_all_chunk_limits(plan)

    # Immutable weights W and b stay in weights_arena (constant across chunks)
    # and never appear in per-chunk dynamic input_transfers.
    assert plan.weights_arena_bytes > 0
    for ch in plan.chunks:
        assert ch.weights_arena_bytes == plan.weights_arena_bytes
        transfer_names = {t.name for t in ch.input_transfers}
        assert transfer_names == {"x"}
        assert "W" not in transfer_names and "b" not in transfer_names

    rng = np.random.default_rng(123)
    x_full = rng.standard_normal((250, 16)).astype(np.float32)
    w_val = rng.standard_normal((16, 8)).astype(np.float32)
    b_val = rng.standard_normal((8,)).astype(np.float32)

    sim = execute_webgpu_batch_chunks_reference(
        prog,
        plan,
        {"x": x_full, "W": w_val, "b": b_val},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("W", "b"),
    )
    assert set(sim.immutable_weight_digests.keys()) == {"W", "b"}
    assert sim.chunks_executed == len(plan.chunks)

    # Compare against unchunked TensorIR CPU interpreter reference at N = 250.
    full_prog = _mlp_reduce_program(in_f=16, out_f=8, trace_rows=250)
    ref = execute(full_prog, {"x": x_full, "W": w_val, "b": b_val}).outputs
    np.testing.assert_allclose(sim.outputs["act"], ref["act"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        sim.outputs["row_sum"], ref["row_sum"], rtol=1e-6, atol=1e-6
    )


def test_offset_alignment_u32_overflow_and_dispatch_workgroup_limits() -> None:
    """Verify alignment, 32-bit u32 index range, and per-dimension workgroup limits."""
    prog = _square_program(features=3)

    # 1. Custom minStorageBufferOffsetAlignment = 1024 B respected on every slot.
    align_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=8192,
        max_buffer_size=16_384,
        min_storage_buffer_offset_alignment=1024,
    )
    align_plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 500},
        limits=align_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert align_plan.chunked is True
    _assert_all_chunk_limits(align_plan)
    for ch in align_plan.chunks:
        assert all(off % 1024 == 0 for off in ch.slot_byte_offsets.values())

    # 2. 32-bit u32 overflow triggers chunking even with huge synthetic memory limits!
    prog_128 = _square_program(features=128)
    huge_mem_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=64 * 1024**3,
        max_buffer_size=64 * 1024**3,
        max_compute_workgroups_per_dimension=65535,
    )
    # N = 2**25 = 33,554,432 rows * 128 features = 2**32 elements (exceeds u32!).
    u32_plan = plan_webgpu_batch_chunks(
        prog_128,
        {"N": 1 << 25},
        limits=huge_mem_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert u32_plan.chunked is True
    assert u32_plan.unchunked_failure is not None
    assert "u32" in u32_plan.unchunked_failure.failing_resource
    _assert_all_chunk_limits(u32_plan)

    # 3. Tight per-dimension dispatch workgroup limit triggers chunking on elementwise!
    # 128 features * N elements / 128 threads = N workgroups; 2D grid max = max_wg^2.
    # With max_wg = 4 -> max 16 workgroups -> max 16 rows per chunk!
    wg_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=128 * 1024 * 1024,
        max_buffer_size=256 * 1024 * 1024,
        max_compute_workgroups_per_dimension=4,
    )
    wg_plan = plan_webgpu_batch_chunks(
        prog_128,
        {"N": 50},
        limits=wg_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert wg_plan.chunked is True
    assert wg_plan.unchunked_failure is not None
    assert (
        wg_plan.unchunked_failure.failing_resource
        == "max_compute_workgroups_per_dimension"
    )
    assert wg_plan.chunk_size == 16
    _assert_all_chunk_limits(wg_plan)

    # 4. Batched GEMM gz = batch_n exceeds 65535 -> chunks even when memory fits!
    b = _idx("b", 4, space_name="B", kind="batch")
    m = _idx("m", 4, space_name="M", kind="matrix")
    k = _idx("k", 4, space_name="K", kind="matrix")
    n = _idx("n", 4, space_name="N", kind="matrix")
    a_t = input_tensor("a", TensorSpec((b, m, k), dtype="float32", role="input"))
    b_t = input_tensor("b", TensorSpec((b, k, n), dtype="float32", role="input"))
    gemm_prog = Program({"c": einsum("bmk,bkn->bmn", a_t, b_t)})
    gemm_plan = plan_webgpu_batch_chunks(
        gemm_prog,
        {"B": 70_000},
        limits=WebGPUDeviceLimits(),
        dynamic_axes={"a": {0: "B"}, "b": {0: "B"}},
        symbol_order=("B",),
    )
    assert gemm_plan.chunked is True
    assert gemm_plan.unchunked_failure is not None
    assert (
        gemm_plan.unchunked_failure.failing_resource
        == "max_compute_workgroups_per_dimension"
    )
    assert gemm_plan.chunk_size == 65_535
    assert [(c.base_row, c.valid_length, c.is_tail) for c in gemm_plan.chunks] == [
        (0, 65_535, False),
        (65_535, 4_465, True),
    ]
    _assert_all_chunk_limits(gemm_plan)


def test_immutable_weight_and_static_limit_failures_report_first_failing_resource() -> (
    None
):
    """Too-large immutable weight binding and static limits fail with exact diagnostics."""
    # Large immutable weight W (64 x 64 FP32 = 16,384 B).
    prog = _mlp_reduce_program(in_f=64, out_f=64, trace_rows=4)

    # 1. Immutable weight binding exceeds max_storage_buffer_binding_size (8,192 B).
    tight_weight_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=8_192,
        max_buffer_size=65_536,
    )
    with pytest.raises(WebGPULimitError) as exc_info:
        plan_webgpu_batch_chunks(
            prog,
            {"N": 16},
            limits=tight_weight_limits,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            static_input_names=("W", "b"),
        )
    err = exc_info.value
    assert err.failing_resource == "immutable_weights_storage_binding"
    assert err.required_bytes > 8_192
    assert err.limit_value == 8_192
    assert "immutable weights_arena" in err.reason

    # 2. Workgroup storage limit too small for 4096 B tiled GEMM kernel.
    with pytest.raises(WebGPULimitError) as wg_mem_exc:
        plan_webgpu_batch_chunks(
            prog,
            {"N": 16},
            limits=WebGPUDeviceLimits(max_compute_workgroup_storage_size=2048),
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            static_input_names=("W", "b"),
        )
    assert wg_mem_exc.value.failing_resource == "max_compute_workgroup_storage_size"
    assert wg_mem_exc.value.required_value == 4096
    assert wg_mem_exc.value.limit_value == 2048

    # 3. Invocations per workgroup too small (GEMM needs 16*16 = 256).
    with pytest.raises(WebGPULimitError) as invoc_exc:
        plan_webgpu_batch_chunks(
            prog,
            {"N": 16},
            limits=WebGPUDeviceLimits(max_compute_invocations_per_workgroup=64),
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            static_input_names=("W", "b"),
        )
    assert invoc_exc.value.failing_resource == "max_compute_invocations_per_workgroup"

    # 4. Storage buffers per shader stage too small (< 3).
    with pytest.raises(WebGPULimitError) as stage_exc:
        plan_webgpu_batch_chunks(
            prog,
            {"N": 16},
            limits=WebGPUDeviceLimits(max_storage_buffers_per_shader_stage=2),
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            static_input_names=("W", "b"),
        )
    assert stage_exc.value.failing_resource == "max_storage_buffers_per_shader_stage"

    # 5. Even chunk_rows = 1 cannot fit in tiny memory_budget_bytes.
    sq_prog = _square_program(features=128)
    with pytest.raises(WebGPULimitError) as budget_exc:
        plan_webgpu_batch_chunks(
            sq_prog,
            {"N": 100},
            limits=WebGPUDeviceLimits(memory_budget_bytes=512),
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert budget_exc.value.failing_resource == "memory_budget_bytes"


def test_rejects_unproven_gather_scatter_global_reduce_and_csr_segment() -> None:
    """Chunking rejects unproven gather, scatter-add, global batch reduction, and CSR segment."""
    n = _idx("n", 4, space_name="N", kind="batch")
    e = _idx("e", 6, space_name="E", kind="pair")
    f = _idx("f", 8, space_name="F", kind="matrix")
    tight_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=1024,
        max_buffer_size=4096,
    )

    # 1. Global reduction over batch axis (reduce_sum along axis 0).
    x = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))
    prog_global_red = Program({"s": reduce_sum(x, (0,))})
    # Fits unchunked at N=8 -> preserved unchunked (chunked=False)!
    fits_plan = plan_webgpu_batch_chunks(
        prog_global_red,
        {"N": 8},
        limits=WebGPUDeviceLimits(),
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert fits_plan.chunked is False
    # Exceeds tight limit -> chunking required -> REJECTED!
    with pytest.raises(WebGPULimitError) as red_exc:
        plan_webgpu_batch_chunks(
            prog_global_red,
            {"N": 100},
            limits=tight_limits,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert red_exc.value.failing_resource == "batch_axis_independence"
    assert red_exc.value.independence_proof is not None
    assert red_exc.value.independence_proof.failing_op == "reduce"

    # 2. Global contraction over batch axis via einsum("nf,nh->fh").
    y = input_tensor("y", TensorSpec((n, f), dtype="float32", role="input"))
    prog_ein_red = Program({"g": einsum("nf,ng->fg", x, y)})
    with pytest.raises(WebGPULimitError) as ein_exc:
        plan_webgpu_batch_chunks(
            prog_ein_red,
            {"N": 100},
            limits=tight_limits,
            dynamic_axes={"x": {0: "N"}, "y": {0: "N"}},
            symbol_order=("N",),
        )
    assert ein_exc.value.failing_resource == "batch_axis_independence"
    assert ein_exc.value.independence_proof is not None
    assert ein_exc.value.independence_proof.failing_op == "einsum"

    # 3. Unproven runtime_indexed_select gather across batch axis.
    idx_e = input_tensor("idx", TensorSpec((e,), dtype="int64", role="input"))
    prog_rt_sel = Program({"out": runtime_indexed_select(x, ((0, idx_e),), e)})
    with pytest.raises(WebGPULimitError) as sel_exc:
        plan_webgpu_batch_chunks(
            prog_rt_sel,
            {"N": 100, "E": 10},
            limits=tight_limits,
            batch_symbol="N",
            dynamic_axes={"x": {0: "N"}, "idx": {0: "E"}},
            symbol_order=("N", "E"),
            index_target_symbols={"idx": "N"},
        )
    assert sel_exc.value.failing_resource == "batch_axis_independence"
    assert sel_exc.value.independence_proof is not None
    assert sel_exc.value.independence_proof.splittable is False

    # 4. Unproven static gather / indexed_gather touching batch-carrying tensor.
    g_out = gather(x, 1, (0, 2, 1, 3))
    prog_gather = Program({"g": g_out})
    with pytest.raises(WebGPULimitError) as gath_exc:
        plan_webgpu_batch_chunks(
            prog_gather,
            {"N": 100},
            limits=tight_limits,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert gath_exc.value.failing_resource == "batch_axis_independence"
    assert gath_exc.value.independence_proof is not None
    assert gath_exc.value.independence_proof.failing_op == "gather"

    ig_out = indexed_gather(
        x, 1, (0, 1, 2, 3), _idx("ig", 4, space_name="IG", kind="matrix")
    )
    prog_ig = Program({"ig": ig_out})
    with pytest.raises(WebGPULimitError) as ig_exc:
        plan_webgpu_batch_chunks(
            prog_ig,
            {"N": 100},
            limits=tight_limits,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert ig_exc.value.failing_resource == "batch_axis_independence"
    assert ig_exc.value.independence_proof is not None
    assert ig_exc.value.independence_proof.failing_op == "indexed_gather"

    # 5. Scatter-add (static scatter_add and runtime_indexed_scatter_add).
    scat_static = scatter_add(
        x, 1, (0, 1, 0, 1, 2, 2, 3, 3), _idx("st", 4, space_name="ST", kind="matrix")
    )
    with pytest.raises(WebGPULimitError) as scat_exc:
        plan_webgpu_batch_chunks(
            Program({"s": scat_static}),
            {"N": 100},
            limits=tight_limits,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert scat_exc.value.failing_resource == "batch_axis_independence"
    assert scat_exc.value.independence_proof is not None
    assert scat_exc.value.independence_proof.failing_op == "scatter_add"

    src_e = input_tensor("src", TensorSpec((e, f), dtype="float32", role="input"))
    scat_rt = runtime_indexed_scatter_add(src_e, ((0, idx_e),), (n, f))
    with pytest.raises(WebGPULimitError) as rt_scat_exc:
        plan_webgpu_batch_chunks(
            Program({"s": scat_rt}),
            {"N": 100, "E": 20},
            limits=tight_limits,
            batch_symbol="N",
            dynamic_axes={"src": {0: "E"}, "idx": {0: "E"}},
            symbol_order=("N", "E"),
            index_target_symbols={"idx": "N"},
        )
    assert rt_scat_exc.value.failing_resource == "batch_axis_independence"
    assert rt_scat_exc.value.independence_proof is not None
    assert rt_scat_exc.value.independence_proof.splittable is False

    # 6. CSR / segment_sum operation.
    seg_out = segment_sum(
        x, 1, (0, 3, 5, 8), _idx("sg", 3, space_name="SG", kind="matrix")
    )
    with pytest.raises(WebGPULimitError) as seg_exc:
        plan_webgpu_batch_chunks(
            Program({"seg": seg_out}),
            {"N": 100},
            limits=tight_limits,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert seg_exc.value.failing_resource == "batch_axis_independence"
    assert seg_exc.value.independence_proof is not None
    assert seg_exc.value.independence_proof.failing_op == "segment_sum"


def test_subgroup_reduction_gating_f16_independence_and_cache_keys() -> None:
    """Subgroup WGSL is strictly capability-gated, f16 stays independent, cache keys vary."""
    n = _idx("n", 4, space_name="N", kind="batch")
    f = _idx("f", 64, space_name="F", kind="matrix")
    x = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))
    prog = Program({"s": reduce_sum(x, (1,))})
    plan = plan_cuda(prog, TARGET, schedule=NO_FUSE_SCHED)

    # 1. Portable baseline (subgroups=False): ZERO enable subgroups / enable f16.
    base_caps = WebGPUDeviceCapabilities(subgroups=False, shader_f16=False)
    base_bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        capabilities=base_caps,
    )
    assert "enable subgroups;" not in base_bundle.wgsl_source
    assert "enable f16;" not in base_bundle.wgsl_source
    assert "subgroupAdd" not in base_bundle.wgsl_source
    assert base_bundle.plan_json["uses_subgroups"] is False
    assert base_bundle.plan_json["uses_f16"] is False
    assert base_bundle.wgsl_source.count("{") == base_bundle.wgsl_source.count("}")

    # 2. Portable workgroup shared-memory fallback (no subgroups extension!).
    wg_fallback_bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        capabilities=base_caps,
        reduction_strategy="workgroup",
    )
    assert "enable subgroups;" not in wg_fallback_bundle.wgsl_source
    assert "enable f16;" not in wg_fallback_bundle.wgsl_source
    assert (
        "var<workgroup> gqc_red_smem: array<f32, 128>;"
        in wg_fallback_bundle.wgsl_source
    )
    assert "workgroupBarrier();" in wg_fallback_bundle.wgsl_source
    assert wg_fallback_bundle.plan_json["uses_subgroups"] is False
    assert (
        wg_fallback_bundle.plan_json["dispatches"][0]["kind"] == "workgroup_reduction"
    )
    assert wg_fallback_bundle.wgsl_source.count(
        "{"
    ) == wg_fallback_bundle.wgsl_source.count("}")

    # 3. Subgroup-enabled variant (subgroups=True, validated width bounds).
    sg_caps = WebGPUDeviceCapabilities(
        subgroups=True,
        subgroup_min_size=4,
        subgroup_max_size=64,
        shader_f16=False,
    )
    sg_bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        capabilities=sg_caps,
    )
    assert sg_bundle.wgsl_source.count("{") == sg_bundle.wgsl_source.count("}")
    assert sg_bundle.wgsl_source.count("(") == sg_bundle.wgsl_source.count(")")
    assert "enable subgroups;" in sg_bundle.wgsl_source
    assert "enable f16;" not in sg_bundle.wgsl_source
    assert "subgroupAdd(" in sg_bundle.wgsl_source
    assert "subgroupElect()" in sg_bundle.wgsl_source
    assert "atomicAdd(&gqc_sg_count, 1u)" in sg_bundle.wgsl_source
    assert "atomicStore(&gqc_sg_count, 0u)" in sg_bundle.wgsl_source
    assert "atomicLoad(&gqc_sg_count)" in sg_bundle.wgsl_source
    # Must NOT rely on non-portable linear tid/sg_size or sg_lane == 0u assumptions.
    assert "tid / sg_size" not in sg_bundle.wgsl_source
    assert "sg_lane == 0u" not in sg_bundle.wgsl_source
    assert sg_bundle.plan_json["uses_subgroups"] is True
    assert sg_bundle.plan_json["uses_f16"] is False
    assert sg_bundle.plan_json["max_workgroup_bytes"] == 132
    assert sg_bundle.plan_json["dispatches"][0]["kind"] == "subgroup_reduction"

    # 4. Standalone subgroupMax / portable max reduction generator (incl. small wg_size < sg_size).
    sg_max_wgsl = emit_webgpu_reduction_wgsl("max", capabilities=sg_caps)
    assert "enable subgroups;" in sg_max_wgsl
    assert "subgroupMax(" in sg_max_wgsl
    assert "subgroupElect()" in sg_max_wgsl
    assert "atomicAdd(&gqc_sg_count, 1u)" in sg_max_wgsl
    assert "tid / sg_size" not in sg_max_wgsl
    assert "sg_lane == 0u" not in sg_max_wgsl
    assert "out_idx >= valid_len" not in sg_max_wgsl
    assert "enable f16;" not in sg_max_wgsl
    assert sg_max_wgsl.count("{") == sg_max_wgsl.count("}")

    sg_small_wg = emit_webgpu_reduction_wgsl(
        "sum", capabilities=sg_caps, workgroup_size=16
    )
    assert "subgroupElect()" in sg_small_wg
    assert "array<f32, 4>" in sg_small_wg
    assert sg_small_wg.count("{") == sg_small_wg.count("}")

    base_max_wgsl = emit_webgpu_reduction_wgsl("max", capabilities=base_caps)
    assert "enable subgroups;" not in base_max_wgsl
    assert "subgroupMax" not in base_max_wgsl
    assert "out_idx >= valid_len" not in base_max_wgsl
    assert "workgroupBarrier();" in base_max_wgsl

    # 5. shader_f16 is independent: enabling it never forces enable f16 or subgroups.
    f16_only_caps = WebGPUDeviceCapabilities(subgroups=False, shader_f16=True)
    f16_bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        capabilities=f16_only_caps,
    )
    assert "enable subgroups;" not in f16_bundle.wgsl_source
    assert "enable f16;" not in f16_bundle.wgsl_source
    assert f16_bundle.plan_json["uses_subgroups"] is False
    assert f16_bundle.plan_json["uses_f16"] is False

    sg_and_f16_caps = WebGPUDeviceCapabilities(subgroups=True, shader_f16=True)
    sg_f16_bundle = emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        capabilities=sg_and_f16_caps,
    )
    assert "enable subgroups;" in sg_f16_bundle.wgsl_source
    assert "enable f16;" not in sg_f16_bundle.wgsl_source

    # 6. Validation rejects invalid subgroup bounds or unauthorized subgroup strategy.
    with pytest.raises(ValueError, match="power of 2"):
        WebGPUDeviceCapabilities(subgroups=True, subgroup_min_size=3)
    with pytest.raises(ValueError, match=r"\[4, 128\]"):
        WebGPUDeviceCapabilities(subgroups=True, subgroup_min_size=2)
    with pytest.raises(ValueError, match=r"\[4, 128\]"):
        WebGPUDeviceCapabilities(subgroups=True, subgroup_max_size=256)
    with pytest.raises(ValueError, match="<="):
        WebGPUDeviceCapabilities(
            subgroups=True, subgroup_min_size=32, subgroup_max_size=16
        )
    with pytest.raises(ValueError, match="subgroups=True"):
        emit_webgpu_dynamic_bundle(
            plan,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            capabilities=base_caps,
            reduction_strategy="subgroup",
        )

    # 7. Cache keys change across capabilities, limits, and extents (and stay deterministic).
    lim_a = WebGPUDeviceLimits()
    lim_b = WebGPUDeviceLimits(max_storage_buffer_binding_size=64 * 1024 * 1024)
    lim_c = WebGPUDeviceLimits(memory_budget_bytes=32 * 1024 * 1024)

    k_base = webgpu_plan_cache_key(
        prog, bound_extents={"N": 100}, limits=lim_a, capabilities=base_caps
    )
    k_base_repeat = webgpu_plan_cache_key(
        prog, bound_extents={"N": 100}, limits=lim_a, capabilities=base_caps
    )
    k_sg = webgpu_plan_cache_key(
        prog, bound_extents={"N": 100}, limits=lim_a, capabilities=sg_caps
    )
    k_sg_width = webgpu_plan_cache_key(
        prog,
        bound_extents={"N": 100},
        limits=lim_a,
        capabilities=WebGPUDeviceCapabilities(
            subgroups=True, subgroup_min_size=8, subgroup_max_size=64
        ),
    )
    k_f16 = webgpu_plan_cache_key(
        prog, bound_extents={"N": 100}, limits=lim_a, capabilities=f16_only_caps
    )
    k_lim_b = webgpu_plan_cache_key(
        prog, bound_extents={"N": 100}, limits=lim_b, capabilities=base_caps
    )
    k_lim_c = webgpu_plan_cache_key(
        prog, bound_extents={"N": 100}, limits=lim_c, capabilities=base_caps
    )
    k_ext = webgpu_plan_cache_key(
        prog, bound_extents={"N": 101}, limits=lim_a, capabilities=base_caps
    )
    k_max_chunk_10 = webgpu_plan_cache_key(
        prog,
        bound_extents={"N": 100},
        limits=lim_a,
        capabilities=base_caps,
        max_chunk_rows=10,
    )
    k_max_chunk_20 = webgpu_plan_cache_key(
        prog,
        bound_extents={"N": 100},
        limits=lim_a,
        capabilities=base_caps,
        max_chunk_rows=20,
    )

    assert k_base == k_base_repeat
    distinct_keys = {
        k_base,
        k_sg,
        k_sg_width,
        k_f16,
        k_lim_b,
        k_lim_c,
        k_ext,
        k_max_chunk_10,
        k_max_chunk_20,
    }
    assert len(distinct_keys) == 9

    plan_cap_none = plan_webgpu_batch_chunks(
        prog, {"N": 100}, limits=lim_a, capabilities=base_caps
    )
    plan_cap_10 = plan_webgpu_batch_chunks(
        prog, {"N": 100}, limits=lim_a, capabilities=base_caps, max_chunk_rows=10
    )
    assert plan_cap_none.cache_key != plan_cap_10.cache_key

    # 8. Pre-emitted subgroup bundle requires subgroups=True on target device and chunks cleanly.
    with pytest.raises(WebGPULimitError) as cap_exc:
        plan_webgpu_batch_chunks(
            sg_bundle,
            {"N": 100},
            limits=WebGPUDeviceLimits(),
            capabilities=base_caps,
        )
    assert cap_exc.value.failing_resource == "capability_subgroups"

    tight_red_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=16_384,
        max_buffer_size=32_768,
    )
    sg_chunk_plan = plan_webgpu_batch_chunks(
        sg_bundle,
        {"N": 200},
        limits=tight_red_limits,
        capabilities=sg_caps,
    )
    assert sg_chunk_plan.chunked is True
    _assert_all_chunk_limits(sg_chunk_plan)
    assert all(
        d.kind == "subgroup_reduction"
        for ch in sg_chunk_plan.chunks
        for d in ch.dispatches
    )
    rng = np.random.default_rng(99)
    x_red = rng.standard_normal((200, 64)).astype(np.float32)
    sim_red = execute_webgpu_batch_chunks_reference(
        prog,
        sg_chunk_plan,
        {"x": x_red},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    np.testing.assert_allclose(
        sim_red.outputs["s"], x_red.sum(axis=1), rtol=1e-5, atol=1e-5
    )


def test_webgpu_chunk_planner_is_numpy_free() -> None:
    """Core tensor imports and WebGPU chunk planning succeed without NumPy."""
    root = Path(__file__).resolve().parents[2]
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None\n"
        "from generative_compiler.tensor import (\n"
        "    Index, IndexSpace, Program, TensorSpec, WebGPUDeviceCapabilities,\n"
        "    WebGPUDeviceLimits, emit_webgpu_reduction_wgsl, input_tensor,\n"
        "    multiply, plan_webgpu_batch_chunks, webgpu_plan_cache_key,\n"
        ")\n"
        "n = Index('n', IndexSpace('N', 'batch', 4))\n"
        "f = Index('f', IndexSpace('F', 'matrix', 128))\n"
        "x = input_tensor('x', TensorSpec((n, f), dtype='float32', role='input'))\n"
        "prog = Program({'y': multiply(x, x)})\n"
        "plan = plan_webgpu_batch_chunks(prog, {'N': 262_145}, limits=WebGPUDeviceLimits())\n"
        "assert plan.chunked is True and len(plan.chunks) == 3\n"
        "wgsl = emit_webgpu_reduction_wgsl('sum', capabilities=WebGPUDeviceCapabilities(subgroups=True))\n"
        "assert 'enable subgroups;' in wgsl\n"
        "assert len(webgpu_plan_cache_key(prog, bound_extents={'N': 262_145})) == 64\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "python")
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


def test_transpose_batch_preserving_and_batch_moving_regression() -> None:
    """Regression #1: transpose reads node.attrs['axes'] cleanly without KeyError."""
    n = _idx("n", 4, space_name="N", kind="batch")
    a = _idx("a", 3, space_name="A", kind="matrix")
    b = _idx("b", 5, space_name="B", kind="matrix")
    x3 = input_tensor("x", TensorSpec((n, a, b), dtype="float32", role="input"))
    t_keep = transpose(x3, (0, 2, 1))
    prog_keep = Program({"y": multiply(t_keep, t_keep)})

    tight_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=4096,
        max_buffer_size=8192,
    )
    plan_keep = plan_webgpu_batch_chunks(
        prog_keep,
        {"N": 90},
        limits=tight_limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert plan_keep.chunked is True
    assert plan_keep.independence_proof is not None
    assert plan_keep.independence_proof.splittable is True
    _assert_all_chunk_limits(plan_keep)

    rng = np.random.default_rng(11)
    x_arr = rng.standard_normal((90, 3, 5)).astype(np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog_keep,
        plan_keep,
        {"x": x_arr},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    expected = np.transpose(x_arr, (0, 2, 1)) ** 2
    np.testing.assert_array_equal(sim.outputs["y"], expected)

    # Batch-moving transpose (1, 0): must emit cleanly (no KeyError), fit unchunked
    # when small, and reject chunking when output batch axis != 0.
    f = _idx("f", 8, space_name="F", kind="matrix")
    x2 = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))
    prog_move = Program({"y": transpose(x2, (1, 0))})
    plan_move_fits = plan_webgpu_batch_chunks(
        prog_move,
        {"N": 8},
        limits=WebGPUDeviceLimits(),
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert plan_move_fits.chunked is False

    with pytest.raises(WebGPULimitError) as move_exc:
        plan_webgpu_batch_chunks(
            prog_move,
            {"N": 200},
            limits=WebGPUDeviceLimits(
                max_storage_buffer_binding_size=2048, max_buffer_size=4096
            ),
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
    assert move_exc.value.failing_resource == "batch_axis_independence"
    assert move_exc.value.independence_proof is not None
    assert move_exc.value.independence_proof.splittable is False


def test_host_streaming_js_slot_meta_params_staging_and_non_f32_transfers() -> None:
    """Regression #2: slot_meta_u32 per chunk, paramsStaging copy, and host/device encoding."""
    prog = _mlp_reduce_program(in_f=16, out_f=8, trace_rows=4)
    limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=16_384,
        max_buffer_size=32_768,
    )
    plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 100},
        limits=limits,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("W", "b"),
        max_chunk_rows=40,
    )
    assert plan.chunked is True
    assert [(c.base_row, c.valid_length) for c in plan.chunks] == [
        (0, 40),
        (40, 40),
        (80, 20),
    ]
    # slot_meta_u32 must reflect each chunk's exact valid_length (40 vs 20) and word offsets.
    assert plan.chunks[0].slot_meta_u32[0] == 40
    assert plan.chunks[-1].slot_meta_u32[0] == 20
    for ch in plan.chunks:
        assert len(ch.slot_meta_u32) >= 4
        for slot_id, word_off in ch.slot_word_offsets.items():
            assert ch.slot_meta_u32[1 + slot_id] == word_off
        assert ch.to_payload()["slot_meta_u32"] == list(ch.slot_meta_u32)

    js = plan.host_streaming_js()
    # Must upload slotMeta per chunk and copy staged params inside command encoder
    # instead of calling queue.writeBuffer(buffers.params, ...) inside the pass loop.
    assert (
        "device.queue.writeBuffer(buffers.slotMeta, 0, new Uint32Array(chunk.slot_meta_u32));"
        in js
    )
    assert "device.queue.writeBuffer(buffers.paramsStaging, 0, packedParams);" in js
    assert (
        "encoder.copyBufferToBuffer(buffers.paramsStaging, paramIdx * 48, buffers.params, 0, 48);"
        in js
    )
    assert "device.queue.writeBuffer(buffers.params," not in js
    assert "packHostSliceToDevice" in js
    assert "unpackDeviceSliceToHost" in js

    # Non-32-bit host dtype (float64 -> ds_f32, int64 -> i32, bool -> u32) transfer descriptors.
    n = _idx("n", 4, space_name="N", kind="batch")
    f = _idx("f", 4, space_name="F", kind="matrix")
    x64 = input_tensor("x64", TensorSpec((n, f), dtype="float64", role="input"))
    prog64 = Program({"y64": multiply(x64, x64)})
    plan64 = plan_webgpu_batch_chunks(
        prog64,
        {"N": 25},
        dynamic_axes={"x64": {0: "N"}},
        symbol_order=("N",),
        max_chunk_rows=10,
    )
    tr_in = plan64.chunks[1].input_transfers[0]
    assert tr_in.dtype == "float64"
    assert tr_in.device_encoding == "ds_f32"
    assert tr_in.requires_host_conversion is True
    assert tr_in.host_itemsize == 8
    assert tr_in.element_count == 10 * 4
    assert tr_in.host_byte_offset == 10 * 4 * 8
    assert tr_in.host_byte_length == 10 * 4 * 8
    assert tr_in.byte_length == 10 * 4 * 8


def test_empty_batch_global_reduction_does_not_skip_or_return_garbage() -> None:
    """Regression #3: reduce_sum(x, (0,)) at N=0 executes and produces exact zeros."""
    n = _idx("n", 4, space_name="N", kind="batch")
    f = _idx("f", 8, space_name="F", kind="matrix")
    x = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))
    prog = Program({"s": reduce_sum(x, (0,))})

    plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 0},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    # Output s has shape (8,) (non-empty!) so 0-dispatch fast path MUST NOT trigger.
    assert plan.chunked is False
    assert len(plan.chunks) == 1
    assert plan.total_dispatches >= 1
    assert plan.chunks[0].slot_meta_u32[0] == 0

    x_empty = np.empty((0, 8), dtype=np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog,
        plan,
        {"x": x_empty},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    assert sim.chunks_executed == 1
    assert sim.outputs["s"].shape == (8,)
    assert sim.outputs["s"].dtype == np.float32
    np.testing.assert_array_equal(sim.outputs["s"], np.zeros((8,), dtype=np.float32))


def test_rank3_subgroup_reduction_and_u32_2d_wg_overflow_check() -> None:
    """Regressions #5 & #6: rank-3 (N,H,F)->(N,H) subgroup reduction + u32 2D WG overflow."""
    n = _idx("n", 4, space_name="N", kind="batch")
    h = _idx("h", 4, space_name="H", kind="matrix")
    f = _idx("f", 32, space_name="F", kind="matrix")
    x = input_tensor("x", TensorSpec((n, h, f), dtype="float32", role="input"))
    prog = Program({"s": reduce_sum(x, (2,))})
    sg_caps = WebGPUDeviceCapabilities(
        subgroups=True, subgroup_min_size=4, subgroup_max_size=64
    )

    plan = plan_webgpu_batch_chunks(
        prog,
        {"N": 35},
        limits=WebGPUDeviceLimits(
            max_storage_buffer_binding_size=16_384, max_buffer_size=32_768
        ),
        capabilities=sg_caps,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        max_chunk_rows=12,
    )
    assert plan.chunked is True
    assert [(c.base_row, c.valid_length) for c in plan.chunks] == [
        (0, 12),
        (12, 12),
        (24, 11),
    ]
    _assert_all_chunk_limits(plan)
    # Check params_u32 on rank-3 subgroup reduction: out_elems = valid_length * 4!
    tail_d = plan.chunks[-1].dispatches[0]
    assert tail_d.kind == "subgroup_reduction"
    assert tail_d.params_u32[0] == 11 * 4
    assert tail_d.params_u32[4] == 11
    assert tail_d.params_u32[5] == 32
    assert tail_d.params_u32[6] == plan.chunks[-1].slot_word_offsets[0]
    assert tail_d.params_u32[7] == plan.chunks[-1].slot_word_offsets[1]

    rng = np.random.default_rng(55)
    x_arr = rng.standard_normal((35, 4, 32)).astype(np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog,
        plan,
        {"x": x_arr},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    np.testing.assert_allclose(
        sim.outputs["s"], x_arr.sum(axis=2), rtol=1e-5, atol=1e-5
    )

    # Regression #6: 2D workgroup index gx * gy - 1 > WEBGPU_U32_MAX on reduction dispatch!
    # With max_wg = 100,000 and out_elems = 4,294,950,000 (<= U32_MAX):
    # gx = 100,000, gy = 42,950 -> gx * gy - 1 = 4,294,999,999 > WEBGPU_U32_MAX!
    f1 = _idx("f1", 1, space_name="F1", kind="matrix")
    x1 = input_tensor("x", TensorSpec((n, f1), dtype="float32", role="input"))
    prog_red1 = Program({"s": reduce_sum(x1, (1,))})
    huge_wg_limits = WebGPUDeviceLimits(
        max_storage_buffer_binding_size=64 * 1024**3,
        max_buffer_size=64 * 1024**3,
        max_compute_workgroups_per_dimension=100_000,
    )
    from generative_compiler.tensor.webgpu_chunking import _evaluate_chunk

    red_bundle = emit_webgpu_dynamic_bundle(
        plan_cuda(prog_red1, TARGET, schedule=NO_FUSE_SCHED),
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        capabilities=sg_caps,
    )
    # Construct a minimal synthetic plan_json with tiny work slots (so slot checks pass)
    # and a reduction dispatch whose out_elems = 4,294,950,000 triggers gx * gy - 1 > U32_MAX.
    synth_plan = dict(red_bundle.plan_json)
    synth_plan["work_slots"] = []
    synth_plan["inputs"] = {}
    synth_plan["outputs"] = {}
    ev_overflow = _evaluate_chunk(
        synth_plan,
        {"N": 4_294_950_000},
        limits=huge_wg_limits,
        weights_arena_bytes=16,
        slot_meta_bytes=16,
        chunk_index=0,
        base_row=0,
        valid_length=4_294_950_000,
        is_tail=False,
        batch_symbol="N",
        input_batch_axes={},
        output_batch_axes={},
    )
    assert ev_overflow.ok is False
    assert ev_overflow.failure is not None
    assert ev_overflow.failure.failing_resource == "dispatch_u32_index_range"
    assert "max 2D workgroup id" in ev_overflow.failure.reason


def test_defense_in_depth_floor_round_slice_reshape_and_simulator() -> None:
    """Regression #8: floor/round in proof, non-batch slice + reshape parity."""
    n = _idx("n", 4, space_name="N", kind="batch")
    f = _idx("f", 8, space_name="F", kind="matrix")
    x = input_tensor("x", TensorSpec((n, f), dtype="float32", role="input"))

    # 1. floor and round are recognized as row-independent elementwise ops in proof.
    inter_spec = TensorSpec(x.spec.indices, dtype="float32")
    fl = Node("floor", (x,), inter_spec)
    rd = Node("round", (fl,), inter_spec)
    prog_fr = Program({"y": rd})
    plan_fr = plan_cuda(prog_fr, TARGET, schedule=NO_FUSE_SCHED)
    sym_shapes_fr, _ = propagate_symbolic_shapes(plan_fr, {"x": {0: "N"}}, ("N",))
    proof_fr = prove_webgpu_batch_axis_independence(plan_fr, sym_shapes_fr, "N")
    assert proof_fr.splittable is True

    # 2. Non-batch slice x[:, 2:6] + row-preserving reshape (N, 4) -> (N, 2, 2) chunks & matches CPU!
    sl = slice_tensor(x, ((0, 4), (2, 6)))
    d0 = _idx("d0", 2, space_name="D0", kind="matrix")
    d1 = _idx("d1", 2, space_name="D1", kind="matrix")
    rs = reshape(sl, (n, d0, d1))
    prog_sr = Program({"y": multiply(rs, rs)})

    plan_sr = plan_webgpu_batch_chunks(
        prog_sr,
        {"N": 50},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        max_chunk_rows=17,
    )
    assert plan_sr.chunked is True
    assert [(c.base_row, c.valid_length) for c in plan_sr.chunks] == [
        (0, 17),
        (17, 17),
        (34, 16),
    ]
    rng = np.random.default_rng(77)
    x_arr = rng.standard_normal((50, 8)).astype(np.float32)
    sim = execute_webgpu_batch_chunks_reference(
        prog_sr,
        plan_sr,
        {"x": x_arr},
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )
    expected = x_arr[:, 2:6].reshape(50, 2, 2) ** 2
    np.testing.assert_array_equal(sim.outputs["y"], expected)
