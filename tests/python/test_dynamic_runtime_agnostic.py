"""Tests for hardware-agnostic dynamic runtime DAG scheduling and arena packing.

Verifies that :mod:`generative_compiler.backends.dynamic_runtime` is strictly
stdlib-only (no NumPy), strictly CUDA-free (no ``backends.cuda``,
``low_ir.emit_cuda``, ``tensor.cuda_*``, or ``common.cuda_target`` imports),
re-exported with object identity from the CUDA backwards-compatibility facades,
and functionally sound across arena interval packing and DAG coalescing/chunking.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest
from generative_compiler.backends.cuda import (
    cuda_dag_schedule,
    cuda_workspace_budget,
)
from generative_compiler.backends.dynamic_runtime import (
    ALIGNMENT,
    DEFAULT_BASELINE_TIER1_BPU,
    DEFAULT_BASELINE_TIER2_BPU,
    DEFAULT_MIN_CUT_TIER1_BPU,
    DEFAULT_MIN_CUT_TIER2_BPU,
    FP16_SCRATCH_RESOURCE,
    LOWP_SCRATCH_RESOURCE,
    MAX_INT64,
    MAX_UINT64,
    ArenaAllocationInterval,
    DagOp,
    DagSchedule,
    DynamicRematConfig,
    TargetWorkspacePolicy,
    WorkspaceBreakdown,
    WorkspaceBudgetExceededError,
    align_up,
    arena_packer,
    build_workspace_breakdown,
    coalesce_symbolic_dag_ops,
    dag_schedule,
    effective_scratch_producer,
    pack_first_fit_intervals,
    prepare_coalesce_targets,
    remap_reordered_dag_ops,
    schedule_cuda_dag_lanes,
    schedule_dag_lanes,
    select_chunked_segments,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
DYNAMIC_RUNTIME_DIR = (
    PYTHON_ROOT / "generative_compiler" / "backends" / "dynamic_runtime"
)


def test_dynamic_runtime_imports_without_numpy_or_cuda() -> None:
    """Fresh subprocess import succeeds with numpy blocked and never loads backends.cuda."""
    code = """
import sys
sys.modules["numpy"] = None

import generative_compiler.backends.dynamic_runtime as dr
import generative_compiler.backends.dynamic_runtime.arena_packer as ap
import generative_compiler.backends.dynamic_runtime.dag_schedule as ds

forbidden_loaded = [
    m
    for m in sys.modules
    if m == "generative_compiler.backends.cuda"
    or m.startswith("generative_compiler.backends.cuda.")
    or m == "generative_compiler.low_ir.emit_cuda"
    or m == "generative_compiler.common.cuda_target"
    or m.startswith("generative_compiler.tensor.cuda_")
]
assert not forbidden_loaded, f"CUDA modules unexpectedly imported: {forbidden_loaded}"
assert sys.modules["numpy"] is None

res = ap.pack_first_fit_intervals(
    [
        ap.ArenaAllocationInterval(slot_id=0, nbytes=100, first_step=0, last_step=1),
        ap.ArenaAllocationInterval(slot_id=1, nbytes=200, first_step=2, last_step=3),
    ]
)
assert res.peak_bytes == 256
assert res.offsets == {0: 0, 1: 0}

ops = [
    ds.DagOp(op_id=0, writes=(0,), reads=()),
    ds.DagOp(op_id=1, writes=(1,), reads=()),
    ds.DagOp(op_id=2, writes=(2,), reads=(0,)),
]
perm = ds.coalesce_symbolic_dag_ops(
    ops,
    ["E", "N", "E"],
    ["elem", "elem", "elem"],
    target_sym="E",
)
assert sorted(perm) == [0, 1, 2]
assert dr.schedule_dag_lanes is ds.schedule_cuda_dag_lanes
"""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing}" if existing else str(PYTHON_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"subprocess failed:\n{proc.stderr}"


def test_dynamic_runtime_ast_purity_no_cuda_no_numpy_no_global() -> None:
    """All modules in backends/dynamic_runtime are stdlib/layer-0 pure and CUDA-free."""
    forbidden_prefixes = (
        "numpy",
        "generative_compiler.backends.cuda",
        "generative_compiler.low_ir.emit_cuda",
        "generative_compiler.common.cuda_target",
        "generative_compiler.tensor.cuda_",
    )
    py_files = sorted(DYNAMIC_RUNTIME_DIR.rglob("*.py"))
    assert len(py_files) == 3

    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert "__global__" not in text, f"Found CUDA __global__ in {path}"
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden_prefixes:
                        assert not (
                            alias.name == bad or alias.name.startswith(f"{bad}.")
                        ), f"Forbidden import {alias.name!r} in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for bad in forbidden_prefixes:
                    assert not (mod == bad or mod.startswith(f"{bad}.")), (
                        f"Forbidden from-import {mod!r} in {path}"
                    )
                if node.level > 0:
                    assert "cuda" not in mod, f"Relative CUDA import {mod!r} in {path}"


def test_cuda_facades_reexport_identical_objects() -> None:
    """CUDA facades expose identical (`is`) objects from backends.dynamic_runtime."""
    assert cuda_dag_schedule.FP16_SCRATCH_RESOURCE is dag_schedule.FP16_SCRATCH_RESOURCE
    assert cuda_dag_schedule.LOWP_SCRATCH_RESOURCE is dag_schedule.LOWP_SCRATCH_RESOURCE
    assert FP16_SCRATCH_RESOURCE == LOWP_SCRATCH_RESOURCE
    assert cuda_dag_schedule.DagOp is dag_schedule.DagOp
    assert cuda_dag_schedule.DagSchedule is dag_schedule.DagSchedule
    assert (
        cuda_dag_schedule.effective_scratch_producer
        is dag_schedule.effective_scratch_producer
    )
    assert (
        cuda_dag_schedule.prepare_coalesce_targets
        is dag_schedule.prepare_coalesce_targets
    )
    assert (
        cuda_dag_schedule.remap_reordered_dag_ops
        is dag_schedule.remap_reordered_dag_ops
    )
    assert (
        cuda_dag_schedule.coalesce_symbolic_dag_ops
        is dag_schedule.coalesce_symbolic_dag_ops
    )
    assert (
        cuda_dag_schedule.select_chunked_segments
        is dag_schedule.select_chunked_segments
    )
    assert (
        cuda_dag_schedule.schedule_cuda_dag_lanes
        is dag_schedule.schedule_cuda_dag_lanes
    )
    assert cuda_dag_schedule.schedule_dag_lanes is dag_schedule.schedule_dag_lanes
    assert schedule_dag_lanes is schedule_cuda_dag_lanes
    assert cuda_dag_schedule._default_hazard is dag_schedule._default_hazard
    assert cuda_dag_schedule._resource_conflict is dag_schedule._resource_conflict

    assert cuda_workspace_budget.DynamicRematConfig is arena_packer.DynamicRematConfig
    assert cuda_workspace_budget.DynamicRematConfig is DynamicRematConfig
    assert (
        cuda_workspace_budget.WorkspaceBudgetExceededError
        is arena_packer.WorkspaceBudgetExceededError
    )
    assert (
        cuda_workspace_budget.WorkspaceBudgetExceededError
        is WorkspaceBudgetExceededError
    )
    assert cuda_workspace_budget._align_up is align_up
    assert cuda_workspace_budget.ALIGNMENT == ALIGNMENT == 256
    assert cuda_workspace_budget.MAX_INT64 == MAX_INT64
    assert cuda_workspace_budget.MAX_UINT64 == MAX_UINT64
    assert (
        cuda_workspace_budget.DEFAULT_BASELINE_TIER1_BPU == DEFAULT_BASELINE_TIER1_BPU
    )
    assert (
        cuda_workspace_budget.DEFAULT_BASELINE_TIER2_BPU == DEFAULT_BASELINE_TIER2_BPU
    )
    assert cuda_workspace_budget.DEFAULT_MIN_CUT_TIER1_BPU == DEFAULT_MIN_CUT_TIER1_BPU
    assert cuda_workspace_budget.DEFAULT_MIN_CUT_TIER2_BPU == DEFAULT_MIN_CUT_TIER2_BPU
    assert (
        cuda_workspace_budget.pack_first_fit_intervals
        is arena_packer.pack_first_fit_intervals
    )


def test_pack_first_fit_intervals_reuse_and_coalescing() -> None:
    """Non-overlapping intervals reuse freed slots and coalesce adjacent free blocks."""
    # Two adjacent 256B blocks live during [0, 1], both expire before step 2,
    # and coalesce into a single 512B block at offset 0 for slot 2.
    intervals = [
        ArenaAllocationInterval(slot_id=0, nbytes=1, first_step=0, last_step=1),
        ArenaAllocationInterval(slot_id=1, nbytes=256, first_step=0, last_step=1),
        ArenaAllocationInterval(slot_id=2, nbytes=500, first_step=2, last_step=4),
    ]
    res = pack_first_fit_intervals(intervals)
    assert res.alignment == 256
    assert res.aligned_sizes == {0: 256, 1: 256, 2: 512}
    assert res.offsets == {0: 0, 1: 256, 2: 0}
    assert res.peak_bytes == 512
    assert res.pinned_bytes == 0
    assert res.transient_bytes == 512


def test_pack_first_fit_intervals_overlapping_and_alignment() -> None:
    """Overlapping intervals stay disjoint and respect 256-byte and policy alignments."""
    intervals = [
        ArenaAllocationInterval(slot_id=10, nbytes=1, first_step=0, last_step=3),
        ArenaAllocationInterval(slot_id=20, nbytes=257, first_step=1, last_step=4),
        ArenaAllocationInterval(slot_id=30, nbytes=512, first_step=2, last_step=2),
    ]
    res = pack_first_fit_intervals(intervals)
    assert res.aligned_sizes == {10: 256, 20: 512, 30: 512}
    assert res.offsets == {10: 0, 20: 256, 30: 768}
    assert res.peak_bytes == 1280
    for off in res.offsets.values():
        assert off % 256 == 0

    cpu_policy = TargetWorkspacePolicy(target_name="cpu", alignment=64)
    res_cpu = pack_first_fit_intervals(intervals, policy=cpu_policy)
    assert res_cpu.alignment == 64
    assert res_cpu.aligned_sizes == {10: 64, 20: 320, 30: 512}
    assert res_cpu.peak_bytes == 896


def test_pack_first_fit_intervals_zero_byte_and_pinned_slots() -> None:
    """Zero-byte slots do not inflate peak; pinned slots hold full-lifetime ranges."""
    intervals = [
        # Transient slot before pinned slot's nominal first_step.
        ArenaAllocationInterval(slot_id=0, nbytes=256, first_step=0, last_step=1),
        # Pinned slot declared at [2, 3] must be held across the entire [0, 5] span.
        ArenaAllocationInterval(
            slot_id=1, nbytes=512, first_step=2, last_step=3, pinned=True
        ),
        # Zero-byte slot occupies 0 bytes and never inflates peak.
        ArenaAllocationInterval(slot_id=2, nbytes=0, first_step=1, last_step=4),
        # Late transient slot at [4, 5] may reuse slot 0's range, never slot 1's!
        ArenaAllocationInterval(slot_id=3, nbytes=256, first_step=4, last_step=5),
    ]
    res = pack_first_fit_intervals(intervals)
    assert res.aligned_sizes[2] == 0
    assert res.pinned_bytes == 512
    assert res.transient_bytes == 256
    assert res.peak_bytes == 768
    # Slot 1 (pinned) occupies [0, 512) or [256, 768), never overlapping slot 0 or slot 3.
    p_lo = res.offsets[1]
    p_hi = p_lo + res.aligned_sizes[1]
    for tid in (0, 3):
        t_lo = res.offsets[tid]
        t_hi = t_lo + res.aligned_sizes[tid]
        assert t_hi <= p_lo or p_hi <= t_lo
    # Slot 3 reuses slot 0's freed transient range.
    assert res.offsets[3] == res.offsets[0]


def test_pack_first_fit_intervals_budget_and_breakdown() -> None:
    """Exact workspace budget enforcement and target policy breakdown accounting."""
    intervals = [
        ArenaAllocationInterval(slot_id=0, nbytes=300, first_step=0, last_step=2),
        ArenaAllocationInterval(slot_id=1, nbytes=300, first_step=1, last_step=3),
    ]
    # Exact boundary fits (512 + 512 == 1024).
    ok = pack_first_fit_intervals(intervals, workspace_budget_bytes=1024)
    assert ok.peak_bytes == 1024

    metal_policy = TargetWorkspacePolicy(
        target_name="metal",
        alignment=256,
        max_workspace_bytes=1023,
        l2_reserve_bytes=128,
        scratch_reserve_bytes=256,
    )
    with pytest.raises(WorkspaceBudgetExceededError) as exc_info:
        pack_first_fit_intervals(
            intervals,
            policy=metal_policy,
            bound_extents={"N": 64, "E": 512},
            variant_name="baseline",
        )
    err = exc_info.value
    assert isinstance(err, MemoryError)
    assert isinstance(err, ValueError)
    assert err.available_workspace_bytes == 1023
    assert err.required_by_variant == {"baseline": 1024}
    assert err.bound_extents == {"N": 64, "E": 512}
    assert err.target_name == "metal"
    assert "Dynamic metal workspace budget exceeded" in str(err)

    hip_policy = TargetWorkspacePolicy(
        target_name="hip",
        alignment=256,
        max_workspace_bytes=2048,
        l2_reserve_bytes=128,
        scratch_reserve_bytes=256,
    )
    bd = build_workspace_breakdown(
        ok,
        policy=hip_policy,
        scratch_bytes=512,
        persistent_weight_bytes=4096,
        io_buffer_bytes=1024,
    )
    assert isinstance(bd, WorkspaceBreakdown)
    assert bd.target_name == "hip"
    assert bd.peak_arena_bytes == 1024
    assert bd.scratch_bytes == 512 + 128 + 256
    assert bd.required_workspace_bytes == 1024 + 512 + 128 + 256
    assert bd.fits_budget is True
    assert bd.persistent_weight_bytes == 4096
    assert bd.io_buffer_bytes == 1024


def test_dynamic_runtime_coalesce_chunk_and_lane_schedule() -> None:
    """Direct usage of coalesce_symbolic_dag_ops, select_chunked_segments, and schedule_dag_lanes."""
    # Fragmented E ops separated by an independent N op should coalesce into one E cluster.
    ops = [
        DagOp(op_id=0, writes=(0,), reads=(10,)),  # E op writing transient slot 0
        DagOp(op_id=1, writes=(11,), reads=(12,)),  # independent N op
        DagOp(op_id=2, writes=(1,), reads=(0,)),  # E op consuming slot 0 -> slot 1
        DagOp(op_id=3, writes=(13,), reads=(1,)),  # E accum consuming slot 1 -> node
    ]
    op_syms = ["E", "N", "E", "E"]
    op_kinds = ["elem", "elem", "elem", "accum"]

    coal_syms, coal_kinds = prepare_coalesce_targets(ops, op_syms, op_kinds)
    assert coal_syms == op_syms
    assert coal_kinds == op_kinds

    perm = coalesce_symbolic_dag_ops(
        ops,
        coal_syms,
        coal_kinds,
        target_sym="E",
        slot_bytes={0: 1024, 1: 1024},
    )
    assert sorted(perm) == [0, 1, 2, 3]
    reordered = remap_reordered_dag_ops(ops, perm)
    re_syms = [op_syms[k] for k in perm]
    re_kinds = [op_kinds[k] for k in perm]
    # All three E ops should now be contiguous.
    e_positions = [i for i, s in enumerate(re_syms) if s == "E"]
    assert e_positions == list(range(e_positions[0], e_positions[0] + 3))

    # Build slot first/last spans and select chunked segments.
    slot_first: dict[int, int] = {}
    slot_last: dict[int, int] = {}
    for op_i, op in enumerate(reordered):
        for sl in (*op.reads, *op.writes):
            if isinstance(sl, int):
                slot_first.setdefault(sl, op_i)
                slot_last[sl] = op_i

    dyn_slot_specs = [
        (0, 1024, slot_first[0], slot_last[0]),  # slot 0 (E, transient)
        (0, 1024, slot_first[1], slot_last[1]),  # slot 1 (E, transient)
    ]
    segs = select_chunked_segments(
        reordered,
        re_syms,
        re_kinds,
        target_sym="E",
        target_sid=0,
        dyn_slot_specs=dyn_slot_specs,
        pinned_full_slots=frozenset(),
        slot_op_first=slot_first,
        slot_op_last=slot_last,
        min_seg_bpu=512,
    )
    assert len(segs) == 1
    seg_lo, seg_hi, local_slots, local_bpu = segs[0]
    assert (seg_lo, seg_hi) == (e_positions[0], e_positions[-1])
    assert local_slots == {0, 1}
    assert local_bpu == 2048

    # Scratch producer/consumer transitive demotion.
    scratch_ops = [
        DagOp(op_id=0, writes=(0,), reads=(), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(1,),
            reads=(0,),
            reads_scratch=True,
            scratch_producer_op=0,
        ),
    ]
    assert effective_scratch_producer(scratch_ops, 1) == 0
    demoted_syms, demoted_kinds = prepare_coalesce_targets(
        scratch_ops, [None, "E"], ["none", "elem"]
    )
    assert demoted_syms == [None, None]
    assert demoted_kinds == ["none", "none"]

    # Multi-lane hardware-agnostic scheduling via schedule_dag_lanes.
    branch_ops = [DagOp(op_id=i, writes=(i,), reads=(), cost=10) for i in range(4)] + [
        DagOp(op_id=4, writes=(100,), reads=(0, 1, 2, 3), cost=5),
    ]
    sched = schedule_dag_lanes(branch_ops, n_lanes=4, min_ops=2)
    assert isinstance(sched, DagSchedule)
    assert sched.has_parallel_lanes is True
    assert len({sched.lane_of[i] for i in range(4)}) > 1
