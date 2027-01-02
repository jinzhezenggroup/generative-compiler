"""Unit and integration tests for ``DynamicFusionPipeline`` and ``RegionClaimTable``."""

from __future__ import annotations

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor._cuda_dynamic.fusion_pipeline import (
    DynamicFusionPass,
    DynamicFusionPipeline,
    FusionCostEstimate,
    FusionPassConfig,
    PassDecision,
    RegionClaimConflictError,
    RegionClaimTable,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.ir import add, einsum, input_tensor, multiply, tanh
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec


def _build_dynamic_mlp_and_ew_plan() -> tuple[object, dict[str, np.ndarray]]:
    """Build a representative dynamic (N, D) elementwise + GEMM TensorPlan."""
    n_sp = IndexSpace("N", "batch", 8)
    d_sp = IndexSpace("D", "component", 32)
    h_sp = IndexSpace("H", "auxiliary", 32)
    m_sp = IndexSpace("M", "auxiliary", 16)
    i = Index("i", n_sp)
    j = Index("j", d_sp)
    h_idx = Index("h", h_sp)
    k = Index("k", m_sp)

    x = input_tensor("x", TensorSpec((i, j), "float32", role="input"))
    w1 = input_tensor("w1", TensorSpec((j, h_idx), "float32", role="input"))
    w2 = input_tensor("w2", TensorSpec((h_idx, k), "float32", role="input"))
    z0 = tanh(add(multiply(x, x), x))
    z1 = tanh(einsum("ij,jh->ih", z0, w1))
    out = einsum("ih,hk->ik", z1, w2)
    prog = Program(outputs={"out": out})
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_120"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
    )
    rng = np.random.default_rng(42)
    weights = {
        "w1": rng.standard_normal((32, 32)).astype(np.float32),
        "w2": rng.standard_normal((32, 16)).astype(np.float32),
    }
    return plan, weights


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
        return PassDecision(
            "low",
            50,
            True,
            steps,
            "low priority match",
            cost=FusionCostEstimate(
                saved_hbm_bytes=2048,
                saved_launches=1,
                smem_bytes=512,
                benefit_score=12.0,
            ),
        )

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
    assert manifest["disabled_passes"] == []
    assert manifest["bisected_out_passes"] == []
    assert manifest["claimed_steps_total"] == 4
    assert manifest["claimed_by_pass"] == {"high": 2, "low": 2}
    assert [d["pass_id"] for d in manifest["decisions"]] == ["high", "noop", "low"]
    assert [d["status"] for d in manifest["decisions"]] == [
        "matched",
        "no_match",
        "matched",
    ]
    assert manifest["decisions"][2]["cost"] == {
        "saved_hbm_bytes": 2048,
        "saved_launches": 1,
        "smem_bytes": 512,
        "benefit_score": 12.0,
    }
    assert manifest["decisions"][1]["cost"] is None


def test_strict_primary_claims_vs_cooperative_epilogue_and_view() -> None:
    """Strict primary enforcement blocks primary overlap even with allow_overlap=True,
    while role='epilogue' and role='view' passes attach cooperatively."""

    def _primary_a(_ctx: object, claims: RegionClaimTable) -> PassDecision:
        steps = claims.claim("primary_a", [1, 2, 3])
        return PassDecision("primary_a", 10, True, steps, "owns 1..3", role="primary")

    def _primary_conflict(_ctx: object, claims: RegionClaimTable) -> PassDecision:
        # Even if a buggy primary pass passes allow_overlap=True, strict mode rejects it.
        steps = claims.claim("primary_conflict", [2, 4], allow_overlap=True)
        return PassDecision(
            "primary_conflict", 20, True, steps, "conflict", role="primary"
        )

    conflict_pipe = DynamicFusionPipeline(
        [
            DynamicFusionPass("primary_a", 10, "Primary A", _primary_a, role="primary"),
            DynamicFusionPass(
                "primary_conflict",
                20,
                "Conflicting primary",
                _primary_conflict,
                role="primary",
            ),
        ]
    )
    with pytest.raises(RegionClaimConflictError, match="already owned by 'primary_a'"):
        conflict_pipe.run(object(), config=FusionPassConfig(strict_primary_claims=True))

    # Opting out of strict_primary_claims permits the overlap explicitly.
    relaxed_claims, relaxed_decisions = conflict_pipe.run(
        object(), config=FusionPassConfig(strict_primary_claims=False)
    )
    assert relaxed_claims.owner_of(2) == "primary_a"
    assert relaxed_claims.owner_of(4) == "primary_conflict"
    assert [d.status for d in relaxed_decisions] == ["matched", "matched"]

    # Cooperative epilogue and view passes attach cleanly under strict_primary_claims=True.
    def _epilogue(_ctx: object, claims: RegionClaimTable) -> PassDecision:
        steps = claims.claim_for_role("epilogue_b", [3, 5], role="epilogue")
        return PassDecision("epilogue_b", 30, True, steps, "attached to step 3")

    def _view(_ctx: object, claims: RegionClaimTable) -> PassDecision:
        steps = claims.claim_for_role("view_c", [1, 6], role="view")
        return PassDecision("view_c", 40, True, steps, "view alias on step 1")

    coop_pipe = DynamicFusionPipeline(
        [
            DynamicFusionPass("primary_a", 10, "Primary A", _primary_a, role="primary"),
            DynamicFusionPass(
                "epilogue_b", 30, "Epilogue B", _epilogue, role="epilogue"
            ),
            DynamicFusionPass("view_c", 40, "View C", _view, role="view"),
        ]
    )
    coop_claims, coop_decisions = coop_pipe.run(
        object(), config=FusionPassConfig(strict_primary_claims=True)
    )
    assert coop_claims.owner_of(1) == "primary_a"
    assert coop_claims.owner_of(3) == "primary_a"
    assert coop_claims.owner_of(5) == "epilogue_b"
    assert coop_claims.owner_of(6) == "view_c"
    assert [d.role for d in coop_decisions] == ["primary", "epilogue", "view"]
    assert [d.status for d in coop_decisions] == ["matched", "matched", "matched"]

    with pytest.raises(ValueError, match="max_enabled_passes"):
        FusionPassConfig(max_enabled_passes=-1)


def test_emit_cuda_resident_dynamic_source_records_fusion_pipeline_manifest() -> None:
    """Dynamic CUDA emitter populates manifest['fusion_pipeline'] with roles, status, and cost."""
    plan, _weights = _build_dynamic_mlp_and_ew_plan()

    src, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("w1", "w2"),
        gemm_precision="fp32",
    )
    assert "__global__" in src
    fp = manifest["fusion_pipeline"]
    assert fp["pass_count"] >= 10
    assert isinstance(fp["matched_passes"], list)
    assert isinstance(fp["decisions"], list)
    assert fp["disabled_passes"] == []
    assert fp["bisected_out_passes"] == []
    assert "nodelocal_fusion" in fp["matched_passes"]
    assert fp["claimed_steps_total"] > 0

    by_id = {d["pass_id"]: d for d in fp["decisions"]}
    nl_dec = by_id["nodelocal_fusion"]
    assert nl_dec["role"] == "primary"
    assert nl_dec["status"] == "matched"
    assert nl_dec["cost"] is not None
    assert nl_dec["cost"]["saved_hbm_bytes"] >= 0
    assert nl_dec["cost"]["saved_launches"] >= 0
    assert nl_dec["cost"]["smem_bytes"] >= 0
    assert nl_dec["cost"]["benefit_score"] >= 0.0


def test_disabled_fusion_passes_skips_nodelocal_and_emits_valid_fallback() -> None:
    """Disabling nodelocal_fusion via disabled_fusion_passes genuinely skips NodeLocal codegen."""
    plan, weights = _build_dynamic_mlp_and_ew_plan()

    src_on, manifest_on = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("w1", "w2"),
        gemm_precision="fp32",
    )
    assert manifest_on["node_local_region_count"] > 0
    assert "nodelocal_fusion" in manifest_on["fusion_pipeline"]["matched_passes"]
    assert "gqc_nodelocal_r" in src_on

    # Disable nodelocal_fusion explicitly and verify real fallback CUDA codegen.
    bundle_off = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds=weights,
        gemm_precision="fp32",
        disabled_fusion_passes=("nodelocal_fusion",),
    )
    src_off = bundle_off.cuda_source
    manifest_off = bundle_off.manifest
    assert "__global__" in src_off
    assert "gqc_nodelocal_r" not in src_off
    assert manifest_off["node_local_region_count"] == 0
    fp_off = manifest_off["fusion_pipeline"]
    assert "nodelocal_fusion" not in fp_off["matched_passes"]
    assert "nodelocal_fusion" in fp_off["disabled_passes"]
    by_id_off = {d["pass_id"]: d for d in fp_off["decisions"]}
    nl_dec_off = by_id_off["nodelocal_fusion"]
    assert nl_dec_off["status"] == "disabled"
    assert nl_dec_off["matched"] is False
    assert nl_dec_off["claimed_count"] == 0
    assert nl_dec_off["cost"] is None

    # Disabling multiple passes records every requested pass as disabled cleanly.
    disabled_set = {
        "csr_edge_fusion",
        "bilinear_spline_scatter",
        "receiver_moment_csr",
        "sparse_static_gemm",
        "fused_mlp",
        "tile_cross_gemm",
        "fused_static_chain",
        "nodelocal_fusion",
    }
    src_multi, manifest_multi = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("w1", "w2"),
        gemm_precision="fp32",
        disabled_fusion_passes=disabled_set,
    )
    assert "__global__" in src_multi
    fp_multi = manifest_multi["fusion_pipeline"]
    by_id_multi = {d["pass_id"]: d for d in fp_multi["decisions"]}
    for pid in disabled_set:
        assert by_id_multi[pid]["status"] == "disabled"
        assert by_id_multi[pid]["matched"] is False


def test_max_fusion_passes_bisection_across_full_prefix_range() -> None:
    """Pass bisection via max_fusion_passes=k steps monotonically from 0..pass_count."""
    plan, _weights = _build_dynamic_mlp_and_ew_plan()

    _, full_manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("w1", "w2"),
        gemm_precision="fp32",
    )
    total_passes = full_manifest["fusion_pipeline"]["pass_count"]
    assert total_passes >= 10

    prev_executed = -1
    for k in range(total_passes + 1):
        src_k, man_k = emit_cuda_resident_dynamic_source(
            plan,
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            static_input_names=("w1", "w2"),
            gemm_precision="fp32",
            max_fusion_passes=k,
        )
        assert "__global__" in src_k
        fp_k = man_k["fusion_pipeline"]
        assert fp_k["pass_count"] == total_passes
        executed = sum(
            1
            for d in fp_k["decisions"]
            if d["status"] not in ("disabled", "bisected_out")
        )
        bisected = sum(1 for d in fp_k["decisions"] if d["status"] == "bisected_out")
        assert executed == k
        assert bisected == total_passes - k
        assert executed > prev_executed
        prev_executed = executed

        if k == 0:
            assert fp_k["matched_passes"] == []
            assert fp_k["claimed_steps_total"] == 0
            assert man_k["node_local_region_count"] == 0
        if k == total_passes:
            assert fp_k["bisected_out_passes"] == []
            assert (
                fp_k["matched_passes"]
                == full_manifest["fusion_pipeline"]["matched_passes"]
            )
            assert (
                fp_k["claimed_steps_total"]
                == full_manifest["fusion_pipeline"]["claimed_steps_total"]
            )
