"""Unit and integration tests for ``DynamicFusionPipeline`` and ``RegionClaimTable``."""

from __future__ import annotations

import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor._cuda_dynamic.fusion_pipeline import (
    DynamicFusionPass,
    DynamicFusionPipeline,
    PassDecision,
    RegionClaimConflictError,
    RegionClaimTable,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generative_compiler.tensor.ir import add, einsum, input_tensor, multiply, tanh
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec


def test_region_claim_table_enforces_disjoint_ownership() -> None:
    """Claim table blocks conflicting step ownership unless allow_overlap=True."""
    table = RegionClaimTable()
    claimed_a = table.claim("pass_a", [5, 2, 5, 3])
    assert claimed_a == (2, 3, 5)
    assert table.is_claimed(3)
    assert table.owner_of(3) == "pass_a"
    assert table.owner_of(99) is None
    assert table.unclaimed([1, 2, 3, 4]) == [1, 4]

    # Conflicting claim raises RegionClaimConflictError.
    with pytest.raises(RegionClaimConflictError, match="already owned by 'pass_a'"):
        table.claim("pass_b", [3, 6])

    # Explicit cooperative overlap succeeds while preserving primary owner.
    claimed_b = table.claim("pass_b", [3, 6], allow_overlap=True)
    assert claimed_b == (6,)
    assert table.owner_of(3) == "pass_a"
    assert table.owner_of(6) == "pass_b"
    assert table.claimed_by("pass_b") == frozenset({3, 6})

    # Releasing restores step availability.
    table.release("pass_a", [3])
    assert not table.is_claimed(3)
    assert table.summary() == {"pass_a": 2, "pass_b": 2}


def test_dynamic_fusion_pipeline_priority_and_manifest_format() -> None:
    """Pipeline executes passes stably by ascending priority and formats manifest audit data."""
    trace: list[str] = []

    def _run_low(_ctx: object, claims: RegionClaimTable) -> PassDecision:
        trace.append("low")
        steps = claims.claim("low", [10, 11])
        return PassDecision("low", 50, True, steps, "low priority match")

    def _run_high(_ctx: object, claims: RegionClaimTable) -> PassDecision:
        trace.append("high")
        steps = claims.claim("high", [1, 2])
        return PassDecision("high", 10, True, steps, "high priority match")

    def _run_noop(_ctx: object, _claims: RegionClaimTable) -> PassDecision:
        trace.append("noop")
        return PassDecision("noop", 20, False, (), "did not match")

    pipe = DynamicFusionPipeline(
        [
            DynamicFusionPass("low", 50, "Low priority pass", _run_low),
            DynamicFusionPass("high", 10, "High priority pass", _run_high),
            DynamicFusionPass("noop", 20, "No-op pass", _run_noop),
        ]
    )
    with pytest.raises(ValueError, match="Duplicate dynamic fusion pass_id"):
        pipe.register(DynamicFusionPass("high", 1, "dup", _run_high))

    claims, decisions = pipe.run(object())
    assert trace == ["high", "noop", "low"]
    manifest = DynamicFusionPipeline.format_manifest(claims, decisions)
    assert manifest["pass_count"] == 3
    assert manifest["matched_passes"] == ["high", "low"]
    assert manifest["claimed_steps_total"] == 4
    assert manifest["claimed_by_pass"] == {"high": 2, "low": 2}
    assert [d["pass_id"] for d in manifest["decisions"]] == ["high", "noop", "low"]


def test_emit_cuda_resident_dynamic_source_records_fusion_pipeline_manifest() -> None:
    """Dynamic CUDA emitter populates manifest['fusion_pipeline'] audit metadata."""
    n_sp = IndexSpace("N", "batch", 8)
    d_sp = IndexSpace("D", "component", 16)
    m_sp = IndexSpace("M", "auxiliary", 8)
    i = Index("i", n_sp)
    j = Index("j", d_sp)
    k = Index("k", m_sp)

    x = input_tensor("x", TensorSpec((i, j), "float32", role="input"))
    w = input_tensor("w", TensorSpec((j, k), "float32", role="input"))
    h = tanh(add(multiply(x, x), x))
    out = einsum("ij,jk->ik", h, w)
    prog = Program(outputs={"out": out})
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_120"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
    )

    src, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("w",),
        gemm_precision="fp32",
    )
    assert "__global__" in src
    fp = manifest["fusion_pipeline"]
    assert fp["pass_count"] >= 10
    assert isinstance(fp["matched_passes"], list)
    assert isinstance(fp["decisions"], list)
    assert "nodelocal_fusion" in fp["matched_passes"]
    assert fp["claimed_steps_total"] > 0
