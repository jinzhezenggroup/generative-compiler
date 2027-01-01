"""Comprehensive CPU tests for sensitivity-guided per-region precision search (#77)."""

from __future__ import annotations

import functools
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.tensor import (
    EMPIRICAL_VALIDATION_KIND,
    DerivativeEndpoint,
    DerivedObservable,
    Index,
    IndexSpace,
    ObservableTolerance,
    PrecisionErrorBudget,
    PrecisionQualificationCache,
    Program,
    TensorSpec,
    add,
    cast,
    compute_qualification_cache_key,
    compute_weight_digest,
    describe_precision,
    divide,
    einsum,
    execute,
    exp,
    input_tensor,
    multiply,
    partition_precision_regions,
    reduce_sum,
    search_per_region_precision,
    solve,
)
from generative_compiler.tensor.native_dynamic_common import (
    validate_dynamic_precision_schedule,
)

if TYPE_CHECKING:
    from generative_compiler.tensor import Node
    from generative_compiler.tensor.precision_search import PrecisionSearchResult


def _vec_input(
    name: str,
    size: int,
    *,
    dtype: str = "float64",
    role: str = "input",
    differentiable: bool = True,
    space_name: str | None = None,
) -> Node:
    sp = IndexSpace(space_name or f"sp_{name}", "batch", size)
    return input_tensor(
        name,
        TensorSpec(
            (Index("i", sp),),
            dtype=dtype,
            role=role,
            differentiable=differentiable,
        ),
    )


def _find_region_for_node(
    result: PrecisionSearchResult, program: Program, node: Node
) -> str:
    node_name = program.debug_names[node]
    for reg in result.regions:
        if node_name in reg.node_names:
            return reg.region_id
    raise AssertionError(f"node {node_name!r} not found in any precision region")


def test_motivating_value_vs_derivative_discriminating_branches() -> None:
    """E(x, y) = (a*x - b*x) + c*y with a = 1 + 2**-12, b = 1 at x = 0.

    - Energy-only tolerance (1e-6) allows FP16 on BOTH branches because E(0) == 0.
    - Adding force tolerance (1e-4) via VJP F = -dE/dx catches that FP16 rounds
      both a and b to 1.0 (force error = 2**-12 ~= 2.44e-4 > 1e-4), protecting
      the sensitive branch in FP32/FP64 while keeping the well-conditioned
      branch E_fast(y) in FP16!
    """
    sp = IndexSpace("coord", "batch", 1)
    idx = (Index("i", sp),)
    x = input_tensor("x", TensorSpec(idx, "float64", role="input", differentiable=True))
    y = input_tensor("y", TensorSpec(idx, "float64", role="input", differentiable=True))
    a = input_tensor(
        "a", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    b = input_tensor(
        "b", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    c = input_tensor(
        "c", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )

    ax = multiply(a, x)
    bx = multiply(b, x)
    e_sens = add(ax, bx, coefficients=(1, -1))
    e_fast = multiply(c, y)
    energy = reduce_sum(add(e_sens, e_fast), (0,))
    program = Program({"energy": energy})

    a_val = np.array([1.0 + 2.0**-12], dtype=np.float64)
    b_val = np.array([1.0], dtype=np.float64)
    c_val = np.array([1.5], dtype=np.float64)

    cal_feeds = [
        {
            "x": np.array([0.0], dtype=np.float64),
            "y": np.array([1.0], dtype=np.float64),
            "a": a_val,
            "b": b_val,
            "c": c_val,
        }
    ]
    val_feeds = [
        {
            "x": np.array([0.0], dtype=np.float64),
            "y": np.array([2.0], dtype=np.float64),
            "a": a_val,
            "b": b_val,
            "c": c_val,
        }
    ]

    # 1. Energy-only tolerance: FP16 passes on BOTH branches at x = 0.
    energy_only_budget = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("energy", norm="max", atol=1e-6, units="eV"),)
    )
    res_energy = search_per_region_precision(
        program,
        budget=energy_only_budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
    )
    assert res_energy.qualified
    assert res_energy.validation_kind == EMPIRICAL_VALIDATION_KIND
    assert res_energy.worst_observed_errors["energy"] <= 1e-6
    sens_rid = _find_region_for_node(res_energy, program, e_sens)
    fast_rid = _find_region_for_node(res_energy, program, e_fast)
    assert sens_rid != fast_rid
    assert res_energy.region_tiers[sens_rid] == "fp16_accum32"
    assert res_energy.region_tiers[fast_rid] == "fp16_accum32"

    # 2. Energy + Force (VJP) tolerance: sensitive branch MUST be protected in FP32/FP64
    #    while the well-conditioned branch stays in FP16!
    energy_and_force_budget = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("energy", norm="max", atol=1e-6, units="eV"),
            ObservableTolerance("forces", norm="max", atol=1e-4, units="eV/A"),
        ),
        derivatives=(
            DerivativeEndpoint(
                name="forces",
                kind="vjp",
                output_name="energy",
                input_name="x",
                scale=-1.0,
            ),
        ),
    )
    res_force = search_per_region_precision(
        program,
        budget=energy_and_force_budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
    )
    assert res_force.qualified
    assert res_force.worst_observed_errors["energy"] <= 1e-6
    assert res_force.worst_observed_errors["forces"] <= 1e-4
    assert res_force.region_tiers[sens_rid] in ("fp32", "fp64")
    assert res_force.region_tiers[fast_rid] == "fp16_accum32"
    # Verify the rejected FP16 candidate on the sensitive region recorded the exact 2**-12 force error.
    fp16_sens_rejects = [
        r
        for r in res_force.rejected_candidates
        if r.stage == "validation"
        and r.region_tiers.get(sens_rid) == "fp16_accum32"
        and "forces" in r.failed_observables
    ]
    assert fp16_sens_rejects
    assert fp16_sens_rejects[0].worst_observed_errors["forces"] == pytest.approx(
        2.0**-12, rel=1e-6
    )
    # Lowered TensorIR program carries real explicit cast nodes and matches schedule.
    assert res_force.cast_count > 0
    assert res_force.cast_traffic_bytes > 0
    assert res_force.selected_schedule == describe_precision(res_force.lowered_program)

    # 3. Also verify JVP derivative endpoint catches the exact same sensitivity.
    jvp_budget = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("energy", norm="max", atol=1e-6, units="eV"),
            ObservableTolerance("dE_dx", norm="max", atol=1e-4, units="eV/A"),
        ),
        derivatives=(
            DerivativeEndpoint(
                name="dE_dx",
                kind="jvp",
                output_name="energy",
                input_name="x",
                scale=1.0,
            ),
        ),
    )
    res_jvp = search_per_region_precision(
        program,
        budget=jvp_budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
    )
    assert res_jvp.qualified
    assert res_jvp.region_tiers[sens_rid] in ("fp32", "fp64")
    assert res_jvp.region_tiers[fast_rid] == "fp16_accum32"


def test_cancellation_heavy_reduction_protects_accumulation() -> None:
    """Cancellation-heavy reduction keeps FP64/FP32-accum64 while safe branch demotes."""
    v = _vec_input("v", 4, space_name="cancel_vec")
    y = _vec_input("y", 4, space_name="fast_vec")
    c = _vec_input(
        "c", 4, role="parameter", differentiable=False, space_name="fast_vec"
    )

    red_cancel = reduce_sum(v, (0,))
    fast_mul = multiply(c, y)
    red_fast = reduce_sum(fast_mul, (0,))
    total = add(red_cancel, red_fast)
    program = Program({"total": total})

    c_val = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    cal_feeds = [
        {
            "v": np.array([1.0e8, 1.0, -1.0e8, 1.0], dtype=np.float64),
            "y": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            "c": c_val,
        }
    ]
    val_feeds = [
        {
            "v": np.array([1.0e8, 1.0, -1.0e8, 1.0], dtype=np.float64),
            "y": np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            "c": c_val,
        }
    ]

    budget = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("total", norm="max", atol=1e-5),)
    )
    res = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
    )
    assert res.qualified
    assert res.worst_observed_errors["total"] <= 1e-5

    cancel_rid = _find_region_for_node(res, program, red_cancel)
    fast_rid = _find_region_for_node(res, program, fast_mul)
    # Cancellation reduction must preserve FP64 accumulation (fp32_accum64 or fp64).
    assert res.region_tiers[cancel_rid] in ("fp32_accum64", "fp64")
    # Safe branch demotes to FP16.
    assert res.region_tiers[fast_rid] == "fp16_accum32"
    # Verify lowered TensorIR execution preserves exact sum 2.0 + 2.5 = 4.5.
    assert float(
        execute(res.lowered_program, val_feeds[0]).outputs["total"]
    ) == pytest.approx(4.5, abs=1e-5)


def test_weight_change_invalidates_cache_and_adapts_precision() -> None:
    """Changing weights invalidates PrecisionQualificationCache and adapts tiers."""
    sp = IndexSpace("w_dim", "batch", 2)
    idx = (Index("i", sp),)
    x = input_tensor("x", TensorSpec(idx, "float64", role="input", differentiable=True))
    w = input_tensor(
        "w", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    scaled = multiply(w, x)
    energy = reduce_sum(scaled, (0,))
    program = Program({"energy": energy})

    budget = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("energy", norm="max", atol=1e-6),
            ObservableTolerance("grad_x", norm="max", atol=1e-4),
        ),
        derivatives=(DerivativeEndpoint("grad_x", "vjp", "energy", "x", scale=1.0),),
    )

    cache = PrecisionQualificationCache()
    w_good = np.array([1.0, -0.5], dtype=np.float64)
    w_bad = np.array([1.0 + 2.0**-12, -1.0], dtype=np.float64)

    cal_good = [{"x": np.array([0.0, 0.0]), "w": w_good}]
    val_good = [{"x": np.array([1.0, 2.0]), "w": w_good}]

    # 1. Well-conditioned weights -> cache miss, demotes to FP16.
    res1 = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_good,
        validation_feeds=val_good,
        cache=cache,
    )
    assert res1.qualified
    assert not res1.cache_hit
    assert cache.misses == 1
    assert len(cache) == 1
    mul_rid = _find_region_for_node(res1, program, scaled)
    assert res1.region_tiers[mul_rid] == "fp16_accum32"

    # 2. Same weights & regime -> cache hit!
    res2 = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_good,
        validation_feeds=val_good,
        cache=cache,
    )
    assert res2.cache_hit
    assert cache.hits == 1
    assert res2.cache_key == res1.cache_key
    assert res2.region_tiers == res1.region_tiers

    # 3. Changed weights (ill-conditioned) -> cache INVALIDATED and tier adapts to FP32/FP64!
    cal_bad = [{"x": np.array([0.0, 0.0]), "w": w_bad}]
    val_bad = [{"x": np.array([1.0, 1.0]), "w": w_bad}]
    res3 = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_bad,
        validation_feeds=val_bad,
        cache=cache,
    )
    assert res3.qualified
    assert not res3.cache_hit
    assert res3.weight_digest != res1.weight_digest
    assert res3.cache_key != res1.cache_key
    assert cache.misses == 2
    assert len(cache) == 2
    assert res3.region_tiers[mul_rid] in ("fp32", "fp64")
    assert res3.worst_observed_errors["grad_x"] <= 1e-4


def test_combination_failure_rejects_joint_demotion() -> None:
    """Two regions that pass individually in FP16 but fail jointly must not both demote."""
    sp = IndexSpace("comb", "batch", 1)
    idx = (Index("i", sp),)
    x = input_tensor("x", TensorSpec(idx, "float64", role="input", differentiable=True))
    y = input_tensor("y", TensorSpec(idx, "float64", role="input", differentiable=True))
    wa = input_tensor(
        "wa", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    wb = input_tensor(
        "wb", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )

    branch_a = multiply(wa, x)
    branch_b = multiply(wb, y)
    energy = reduce_sum(add(branch_a, branch_b), (0,))
    program = Program({"energy": energy})

    # Each branch alone has FP16 error = 2**-12 ~= 2.4414e-4 <= 3.5e-4.
    # Both branches demoted jointly have FP16 error = 2 * 2**-12 ~= 4.8828e-4 > 3.5e-4!
    w_val = np.array([1.0 + 2.0**-12], dtype=np.float64)
    cal_feeds = [
        {
            "x": np.array([0.5], dtype=np.float64),
            "y": np.array([0.5], dtype=np.float64),
            "wa": w_val,
            "wb": w_val,
        }
    ]
    val_feeds = [
        {
            "x": np.array([1.0], dtype=np.float64),
            "y": np.array([1.0], dtype=np.float64),
            "wa": w_val,
            "wb": w_val,
        }
    ]

    budget = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("energy", norm="max", atol=3.5e-4),)
    )
    res = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
        allowed_tiers=("fp64", "fp32", "fp16_accum32"),
    )
    assert res.qualified
    assert res.worst_observed_errors["energy"] <= 3.5e-4

    rid_a = _find_region_for_node(res, program, branch_a)
    rid_b = _find_region_for_node(res, program, branch_b)
    assert rid_a != rid_b

    # The joint {A: fp16, B: fp16} candidate MUST have been rejected!
    joint_rejects = [
        r
        for r in res.rejected_candidates
        if r.stage == "validation"
        and r.region_tiers.get(rid_a) == "fp16_accum32"
        and r.region_tiers.get(rid_b) == "fp16_accum32"
        and "energy" in r.failed_observables
    ]
    assert joint_rejects
    assert joint_rejects[0].worst_observed_errors["energy"] == pytest.approx(
        2.0 * 2.0**-12, rel=1e-5
    )

    # Planner must NOT demote both A and B to FP16 simultaneously; exactly one
    # stays in FP16 while the other is kept at FP32/FP64.
    tiers_ab = (res.region_tiers[rid_a], res.region_tiers[rid_b])
    assert tiers_ab != ("fp16_accum32", "fp16_accum32")
    assert "fp16_accum32" in tiers_ab
    assert any(t in ("fp32", "fp64") for t in tiers_ab)


def test_derived_observable_assembled_atomic_forces_and_norms() -> None:
    """DerivedObservable validates assembled atomic forces (dst - src scatter-add)."""
    n_edges = 4
    n_atoms = 3
    e_sp = IndexSpace("edge", "pair", n_edges)
    xyz_sp = IndexSpace("xyz", "cartesian", 3)
    idx_e3 = (Index("e", e_sp), Index("d", xyz_sp))

    edge_vec = input_tensor(
        "edge_vec", TensorSpec(idx_e3, "float64", role="input", differentiable=True)
    )
    k_a = input_tensor(
        "k_a", TensorSpec(idx_e3, "float64", role="parameter", differentiable=False)
    )
    k_b = input_tensor(
        "k_b", TensorSpec(idx_e3, "float64", role="parameter", differentiable=False)
    )
    fast_x = _vec_input("fast_x", 4, space_name="aux")
    fast_w = _vec_input(
        "fast_w", 4, role="parameter", differentiable=False, space_name="aux"
    )

    # Sensitive edge energy: sum((k_a * edge_vec) - (k_b * edge_vec))
    t1 = multiply(k_a, edge_vec)
    t2 = multiply(k_b, edge_vec)
    e_edge_sens = add(t1, t2, coefficients=(1, -1))
    e_sens_sum = reduce_sum(e_edge_sens, (0, 1))
    e_fast_term = multiply(fast_w, fast_x)
    e_fast_sum = reduce_sum(e_fast_term, (0,))
    energy = add(e_sens_sum, e_fast_sum)
    program = Program({"energy": energy})

    def _assemble_atomic_forces(
        observables: dict[str, np.ndarray] | object,
        feeds: dict[str, np.ndarray] | object,
    ) -> np.ndarray:
        assert isinstance(observables, dict) or hasattr(observables, "__getitem__")
        assert isinstance(feeds, dict) or hasattr(feeds, "__getitem__")
        edge_grad = np.asarray(observables["edge_grad"], dtype=np.float64)  # type: ignore[index]
        dst_idx = np.asarray(feeds["dst_idx"], dtype=np.int64)  # type: ignore[index]
        src_idx = np.asarray(feeds["src_idx"], dtype=np.int64)  # type: ignore[index]
        forces = np.zeros((n_atoms, 3), dtype=np.float64)
        np.add.at(forces, dst_idx, edge_grad)
        np.add.at(forces, src_idx, -edge_grad)
        return forces

    dst = np.array([0, 1, 2, 0], dtype=np.int64)
    src = np.array([1, 2, 0, 2], dtype=np.int64)
    ka_val = np.full((n_edges, 3), 1.0 + 2.0**-12, dtype=np.float64)
    kb_val = np.full((n_edges, 3), 1.0, dtype=np.float64)
    fw_val = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)

    cal_feeds = [
        {
            "edge_vec": np.zeros((n_edges, 3), dtype=np.float64),
            "k_a": ka_val,
            "k_b": kb_val,
            "fast_x": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
            "fast_w": fw_val,
            "dst_idx": dst,
            "src_idx": src,
            "atom_sites": np.zeros((n_atoms,), dtype=np.int64),
        }
    ]
    val_feeds = [
        {
            "edge_vec": np.zeros((n_edges, 3), dtype=np.float64),
            "k_a": ka_val,
            "k_b": kb_val,
            "fast_x": np.array([2.0, 1.5, 1.0, 0.5], dtype=np.float64),
            "fast_w": fw_val,
            "dst_idx": dst,
            "src_idx": src,
            "atom_sites": np.zeros((n_atoms,), dtype=np.int64),
        }
    ]

    budget = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance(
                "energy",
                norm="max",
                atol=1e-6,
                units="eV",
                normalization="per_site",
                site_count_input="atom_sites",
            ),
            # Loose raw edge_grad tolerance so the assembled force check is decisive.
            ObservableTolerance("edge_grad", norm="rmse", atol=1e-2, units="eV/A"),
            ObservableTolerance(
                "assembled_forces",
                norm="l2",
                atol=1e-4,
                units="eV/A",
                normalization="per_site",
                site_count=n_atoms,
            ),
        ),
        derivatives=(
            DerivativeEndpoint("edge_grad", "vjp", "energy", "edge_vec", scale=1.0),
        ),
        derived_observables=(
            DerivedObservable(
                name="assembled_forces",
                fn=_assemble_atomic_forces,
                description="Signed dst - src atomic force assembly",
            ),
        ),
    )

    res = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
    )
    assert res.qualified
    assert res.worst_observed_errors["assembled_forces"] <= 1e-4
    sens_rid = _find_region_for_node(res, program, e_edge_sens)
    fast_rid = _find_region_for_node(res, program, e_fast_term)
    assert res.region_tiers[sens_rid] in ("fp32", "fp64")
    assert res.region_tiers[fast_rid] == "fp16_accum32"
    # Verify per_observable_errors includes all three endpoints with correct source_kind.
    by_name = {s.name: s for s in res.per_observable_errors}
    assert by_name["energy"].source_kind == "output"
    assert by_name["edge_grad"].source_kind == "vjp"
    assert by_name["assembled_forces"].source_kind == "derived"
    assert by_name["assembled_forces"].units == "eV/A"


def test_native_dynamic_uniform_storage_fallback_and_backend_constraints() -> None:
    """Native dynamic backends enforce validate_dynamic_precision_schedule without bypass."""
    sp = IndexSpace("dyn", "batch", 4)
    idx = (Index("i", sp),)
    x = input_tensor("x", TensorSpec(idx, "float64", role="input", differentiable=True))
    y = input_tensor("y", TensorSpec(idx, "float64", role="input", differentiable=True))
    a = input_tensor(
        "a", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    b = input_tensor(
        "b", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    c = input_tensor(
        "c", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )

    # Sensitive branch needs FP64 (1 + 2**-25 loses precision in FP32 too!),
    # while fast branch can demote -> mixed storage triggers uniform-storage fallback.
    e_sens = add(multiply(a, x), multiply(b, x), coefficients=(1, -1))
    e_fast = multiply(c, y)
    energy = reduce_sum(add(e_sens, e_fast), (0,))
    program = Program({"energy": energy})

    a_val = np.full(4, 1.0 + 2.0**-25, dtype=np.float64)
    b_val = np.ones(4, dtype=np.float64)
    c_val = np.full(4, 1.5, dtype=np.float64)

    cal_feeds = [
        {
            "x": np.zeros(4, dtype=np.float64),
            "y": np.ones(4, dtype=np.float64),
            "a": a_val,
            "b": b_val,
            "c": c_val,
        }
    ]
    val_feeds = [
        {
            "x": np.zeros(4, dtype=np.float64),
            "y": np.full(4, 2.0, dtype=np.float64),
            "a": a_val,
            "b": b_val,
            "c": c_val,
        }
    ]

    budget = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("energy", norm="max", atol=1e-9),
            ObservableTolerance("forces", norm="max", atol=1e-9),
        ),
        derivatives=(DerivativeEndpoint("forces", "vjp", "energy", "x", scale=-1.0),),
    )

    # On native_dynamic: mixed float32/float64 storage MUST NOT bypass uniform check.
    res_dyn = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
        backend="native_dynamic",
    )
    assert res_dyn.qualified
    assert res_dyn.fallback_reasons
    assert any("uniform" in msg.lower() for msg in res_dyn.fallback_reasons)
    # Emitted lowered_program MUST pass validate_dynamic_precision_schedule cleanly!
    dyn_schedule = validate_dynamic_precision_schedule(res_dyn.lowered_program)
    assert dyn_schedule.identity == res_dyn.selected_schedule.identity
    # Backend decisions report both requested tier and effective fallback tier.
    assert any(not dec.supported for dec in res_dyn.backend_decisions)
    assert any(r.stage == "backend" for r in res_dyn.rejected_candidates)

    # On CUDA sm_70: BF16 Tensor Cores are unsupported and rejected at screening.
    res_sm70 = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
        backend="cuda",
        target="sm_70",
    )
    assert res_sm70.qualified
    assert any(
        r.stage == "screening" and "BF16" in r.reason
        for r in res_sm70.rejected_candidates
    )

    # On WebGPU: FP16/BF16 are rejected at screening and Dekker double-single fallback is noted.
    res_wgpu = search_per_region_precision(
        program,
        budget=budget,
        calibration_feeds=cal_feeds,
        validation_feeds=val_feeds,
        backend="webgpu",
    )
    assert res_wgpu.qualified
    assert any("Dekker" in msg for msg in res_wgpu.fallback_reasons)
    assert all(
        t not in ("fp16_accum32", "bf16_accum32")
        for t in res_wgpu.region_tiers.values()
    )


def test_nonfinite_overflow_unsupported_ops_and_empirical_provenance() -> None:
    """Verify overflow rejection, unsupported-op protection, independence, and provenance."""
    # 1. Overflow in FP16 (max = 65504.0) on one branch while second branch fits FP16.
    big_x = _vec_input("big_x", 2, space_name="big_sp")
    small_y = _vec_input("small_y", 2, space_name="small_sp")
    scale = _vec_input(
        "scale", 2, role="parameter", differentiable=False, space_name="small_sp"
    )
    big_sq = multiply(big_x, big_x)
    small_scaled = multiply(scale, small_y)
    out = add(reduce_sum(big_sq, (0,)), reduce_sum(small_scaled, (0,)))
    prog_ovf = Program({"out": out})

    cal_ovf = [
        {
            "big_x": np.array([1.0e5, 2.0e4], dtype=np.float64),
            "small_y": np.array([1.0, 2.0], dtype=np.float64),
            "scale": np.array([0.5, 0.5], dtype=np.float64),
        }
    ]
    val_ovf = [
        {
            "big_x": np.array([1.2e5, 3.0e4], dtype=np.float64),
            "small_y": np.array([1.5, 2.5], dtype=np.float64),
            "scale": np.array([0.5, 0.5], dtype=np.float64),
        }
    ]
    budget_ovf = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("out", norm="rel_max", rtol=1e-5),)
    )

    # Identical calibration & validation feeds MUST fail closed by default.
    with pytest.raises(ValueError, match="independent"):
        search_per_region_precision(
            prog_ovf,
            budget=budget_ovf,
            calibration_feeds=val_ovf,
            validation_feeds=val_ovf,
        )

    res_ovf = search_per_region_precision(
        prog_ovf,
        budget=budget_ovf,
        calibration_feeds=cal_ovf,
        validation_feeds=val_ovf,
    )
    assert res_ovf.qualified
    assert res_ovf.independent_validation
    assert res_ovf.validation_kind == "empirical_samples"
    assert "analytical" in res_ovf.validation_disclaimer.lower()
    assert "unseen" in res_ovf.validation_disclaimer.lower()
    big_rid = _find_region_for_node(res_ovf, prog_ovf, big_sq)
    small_rid = _find_region_for_node(res_ovf, prog_ovf, small_scaled)
    assert res_ovf.region_tiers[big_rid] != "fp16_accum32"
    assert res_ovf.region_tiers[small_rid] == "fp16_accum32"
    assert any(
        "overflow_risk" in r.reason and r.stage == "screening"
        for r in res_ovf.rejected_candidates
    )

    # Payload must be cleanly JSON-serializable and preserve provenance.
    payload = res_ovf.to_payload()
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["validation_kind"] == "empirical_samples"
    assert decoded["independent_validation"] is True

    # 2. Unsupported low-precision op (linear solve) is automatically protected.
    m_sp = IndexSpace("mat", "matrix", 2)
    i_ax = Index("i", m_sp)
    j_ax = Index("j", m_sp)
    a_mat = input_tensor(
        "A", TensorSpec((i_ax, j_ax), "float64", role="input", differentiable=True)
    )
    rhs = input_tensor(
        "rhs", TensorSpec((i_ax,), "float64", role="input", differentiable=True)
    )
    sol = solve(a_mat, rhs)
    prog_solve = Program({"sol": sol})
    cal_solve = [
        {
            "A": np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64),
            "rhs": np.array([1.0, 2.0], dtype=np.float64),
        }
    ]
    val_solve = [
        {
            "A": np.array([[5.0, 1.0], [1.0, 4.0]], dtype=np.float64),
            "rhs": np.array([2.0, 3.0], dtype=np.float64),
        }
    ]
    res_solve = search_per_region_precision(
        prog_solve,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("sol", norm="rel_l2", rtol=1e-4),)
        ),
        calibration_feeds=cal_solve,
        validation_feeds=val_solve,
    )
    assert res_solve.qualified
    solve_rid = _find_region_for_node(res_solve, prog_solve, sol)
    assert res_solve.region_tiers[solve_rid] not in ("fp16_accum32", "bf16_accum32")
    assert any("unsupported_lowp_op" in r.reason for r in res_solve.rejected_candidates)


def test_einsum_contraction_regions_and_custom_region_map() -> None:
    """Verify contraction partitioning and explicit caller-supplied region_map."""
    m = IndexSpace("m", "matrix", 3)
    k = IndexSpace("k", "matrix", 3)
    a = input_tensor(
        "A", TensorSpec((Index("i", m), Index("j", k)), "float64", role="parameter")
    )
    x = input_tensor(
        "x", TensorSpec((Index("j", k),), "float64", role="input", differentiable=True)
    )
    y = einsum("ij,j->i", a, x)
    prog = Program({"y": y})

    auto_regions = partition_precision_regions(prog)
    assert len(auto_regions) == 1
    assert "contraction" in auto_regions[0][0]

    y_name = prog.debug_names[y]
    res = search_per_region_precision(
        prog,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("y", norm="max", atol=1e-3),)
        ),
        calibration_feeds=[
            {
                "A": np.eye(3, dtype=np.float64),
                "x": np.array([1.0, 2.0, 3.0], dtype=np.float64),
            }
        ],
        validation_feeds=[
            {
                "A": np.eye(3, dtype=np.float64),
                "x": np.array([0.5, 1.5, 2.5], dtype=np.float64),
            }
        ],
        region_map={y_name: "my_gemv"},
    )
    assert res.qualified
    assert list(res.region_tiers) == ["my_gemv"]
    assert res.region_tiers["my_gemv"] == "fp16_accum32"


def test_runtime_nonfinite_exp_overflow_rejected_in_fp32_and_fp16() -> None:
    """exp(100.0) passes operand range checks in FP32/FP16 but overflows at runtime."""
    x = _vec_input("x", 2, space_name="exp_sp")
    y = _vec_input("y", 2, space_name="fast_exp_sp")
    c = _vec_input(
        "c", 2, role="parameter", differentiable=False, space_name="fast_exp_sp"
    )
    e_big = exp(x)
    e_fast = multiply(c, y)
    out = add(reduce_sum(e_big, (0,)), reduce_sum(e_fast, (0,)))
    prog = Program({"out": out})

    cal = [
        {
            "x": np.array([100.0, 95.0], dtype=np.float64),
            "y": np.array([1.0, 2.0], dtype=np.float64),
            "c": np.array([0.5, 1.0], dtype=np.float64),
        }
    ]
    val = [
        {
            "x": np.array([100.0, 98.0], dtype=np.float64),
            "y": np.array([1.5, 2.5], dtype=np.float64),
            "c": np.array([0.5, 1.0], dtype=np.float64),
        }
    ]
    res = search_per_region_precision(
        prog,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("out", norm="rel_max", rtol=1e-6),)
        ),
        calibration_feeds=cal,
        validation_feeds=val,
    )
    assert res.qualified
    exp_rid = _find_region_for_node(res, prog, e_big)
    fast_rid = _find_region_for_node(res, prog, e_fast)
    assert res.region_tiers[exp_rid] == "fp64"
    assert res.region_tiers[fast_rid] == "fp16_accum32"
    assert any(
        r.stage == "validation"
        and r.region_tiers.get(exp_rid) in ("fp32", "fp16_accum32", "bf16_accum32")
        and ("non-finite" in r.reason.lower() or "overflow" in r.reason.lower())
        for r in res.rejected_candidates
    )


def test_unsupported_cast_rejection_fails_closed() -> None:
    """Unsupported mixed-accumulation cast requests are rejected fail-closed."""
    from generative_compiler.tensor.precision_search import (
        _CandidateFailure,
        _lower_candidate_program,
    )

    x = _vec_input("x", 3, space_name="cast_sp")
    y = multiply(x, x)
    prog = Program({"y": y})
    y_name = prog.debug_names[y]

    # Direct lowering of fp32_accum64 on non-reduction op (multiply) fails closed.
    with pytest.raises(_CandidateFailure, match="unsupported mixed accumulation cast"):
        _lower_candidate_program(
            prog,
            {"r0": (y_name,)},
            {"r0": "fp32_accum64"},
            qualification_label="test-unsupported",
        )

    # Through search_per_region_precision, fp32_accum64 on multiply is rejected in
    # rejected_candidates while baseline fp64 qualifies cleanly.
    res = search_per_region_precision(
        prog,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("y", norm="max", atol=1e-12),)
        ),
        calibration_feeds=[{"x": np.array([1.0, 2.0, 3.0], dtype=np.float64)}],
        validation_feeds=[{"x": np.array([1.5, 2.5, 3.5], dtype=np.float64)}],
        allowed_tiers=("fp64", "fp32_accum64"),
    )
    assert res.qualified
    assert any(
        "fp32_accum64" in r.reason and r.stage == "screening"
        for r in res.rejected_candidates
    )
    assert all(t == "fp64" for t in res.region_tiers.values())


# ---------------------------------------------------------------------------
# Adversarial review regression tests (findings #1-#10)
# ---------------------------------------------------------------------------


def test_regression_lowp_vjp_and_jvp_divide_derivative_rounding() -> None:
    """Finding #1: non-reduction FP16/BF16 VJP and JVP must round outputs to comp_fmt."""
    sp = IndexSpace("div_sp", "batch", 1)
    idx = (Index("i", sp),)
    x = input_tensor("x", TensorSpec(idx, "float64", role="input", differentiable=True))
    y = input_tensor(
        "y", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    out = reduce_sum(divide(x, y), (0,))
    prog = Program({"out": out})

    cal = [{"x": np.array([0.0]), "y": np.array([3.0])}]
    val = [{"x": np.array([0.0]), "y": np.array([3.0])}]
    # Use distinct x in calibration so validation is strictly independent.
    cal = [{"x": np.array([1.5]), "y": np.array([3.0])}]

    for kind in ("vjp", "jvp"):
        budget = PrecisionErrorBudget(
            tolerances=(
                ObservableTolerance("out", norm="max", atol=1e-6),
                ObservableTolerance("dout_dx", norm="max", atol=1e-5),
            ),
            derivatives=(DerivativeEndpoint("dout_dx", kind, "out", "x", scale=1.0),),
        )
        res = search_per_region_precision(
            prog,
            budget=budget,
            calibration_feeds=cal,
            validation_feeds=val,
        )
        assert res.qualified
        div_node = next(n for n in prog.live_nodes if n.op == "divide")
        div_rid = _find_region_for_node(res, prog, div_node)
        # 1/3 rounded to FP16 is 0.333251953125 (err ~= 8.14e-5 > 1e-5), so
        # FP16 and BF16 MUST fail dout_dx and protect divide in FP32/FP64.
        assert res.region_tiers[div_rid] in ("fp32", "fp64")
        assert any(
            r.stage == "validation"
            and r.region_tiers.get(div_rid) == "fp16_accum32"
            and "dout_dx" in r.failed_observables
            for r in res.rejected_candidates
        )


def test_regression_rel_norm_zero_ref_scale_finite_and_json_safe() -> None:
    """Finding #2: rel_max/rel_l2 with ref==0 reports finite passing metric & JSON-safe payload."""
    from generative_compiler.tensor.precision_search import _evaluate_observable_error

    tol_pass = ObservableTolerance("z", norm="rel_max", atol=1e-6, rtol=1e-3)
    passed, rep, abs_err, thr = _evaluate_observable_error(
        np.array([1e-9]), np.array([0.0]), tol_pass, {}
    )
    assert passed
    assert np.isfinite(rep)
    assert rep == pytest.approx(1e-3)
    assert thr == pytest.approx(1.0)
    assert abs_err == pytest.approx(1e-9)

    tol_fail = ObservableTolerance("z", norm="rel_l2", atol=0.0, rtol=1e-3)
    passed_f, rep_f, _, _ = _evaluate_observable_error(
        np.array([1e-9]), np.array([0.0]), tol_fail, {}
    )
    assert not passed_f
    assert np.isinf(rep_f)

    # Also verify JSON serialization succeeds even on an unqualified result with inf error.
    x = _vec_input("x", 1, dtype="float32", space_name="zero_ref_sp")
    c = _vec_input(
        "c",
        1,
        dtype="float32",
        role="parameter",
        differentiable=False,
        space_name="zero_ref_sp",
    )
    out = reduce_sum(multiply(c, x), (0,))
    prog = Program({"out": out})
    # Force an unqualified baseline (tight 0 tol on float32 input with non-exact product).
    res = search_per_region_precision(
        prog,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("out", norm="rel_max", atol=0.0, rtol=0.0),)
        ),
        calibration_feeds=[
            {
                "x": np.array([1.0], dtype=np.float32),
                "c": np.array([0.3], dtype=np.float32),
            }
        ],
        validation_feeds=[
            {
                "x": np.array([0.3], dtype=np.float32),
                "c": np.array([0.3], dtype=np.float32),
            }
        ],
        allowed_tiers=("fp32",),
    )
    encoded = json.dumps(res.to_payload(), allow_nan=False)
    assert json.loads(encoded)["schema"] == "generativeqc.tensor.precision-search.v1"


def test_regression_rmse_and_l2_no_overflow_at_1e200() -> None:
    """Finding #3: rmse/l2/rel_l2 must not overflow diff*diff at >= 1e155."""
    from generative_compiler.tensor.precision_search import _evaluate_observable_error

    ref = np.array([1e200, 1e200], dtype=np.float64)
    cand = np.array([1e200, 1e200 * (1.0 + 1e-12)], dtype=np.float64)
    for norm in ("rmse", "l2", "rel_l2"):
        tol = ObservableTolerance("big", norm=norm, rtol=1e-6)
        passed, rep, abs_err, thr = _evaluate_observable_error(cand, ref, tol, {})
        assert passed, f"failed for norm={norm}: rep={rep}, thr={thr}"
        assert np.isfinite(rep)
        assert np.isfinite(abs_err)
        assert np.isfinite(thr)

    # Also verify _round_bf16 on 1e200 never raises under errstate(over="raise").
    from generative_compiler.tensor.precision_search import _round_bf16

    with np.errstate(over="raise", invalid="raise", under="raise"):
        q = _round_bf16(np.array([1e200], dtype=np.float64))
    assert np.isinf(q).all()


def test_regression_multi_sample_failing_sample_not_overwritten_by_passing_sample() -> (
    None
):
    """Finding #4: failing sample with smaller raw error must not be overwritten by passing sample."""
    sp = IndexSpace("ms", "batch", 1)
    idx = (Index("i", sp),)
    x = input_tensor("x", TensorSpec(idx, "float64", role="input", differentiable=True))
    w = input_tensor(
        "w", TensorSpec(idx, "float64", role="parameter", differentiable=False)
    )
    out = reduce_sum(multiply(w, x), (0,))
    prog = Program({"out": out})

    # w = 1 + 2**-12 -> FP16 relative error on w*x is ~2.44e-4.
    # Use a DerivedObservable that shifts sample 0 to tiny ref (failing) and sample 1
    # to huge ref (passing with larger raw error) under rtol=1e-4, atol=0.
    w_val = np.array([1.0 + 2.0**-12], dtype=np.float64)
    # Sample 0: x = 1.0 -> ref = 1.000244, FP16 err = 2.44e-4, thr = 1e-4 (FAIL, ratio=2.44)
    # Sample 1: x = 100.0 -> ref = 100.0244, FP16 err = 0.0244, thr = 0.01 (FAIL)
    # Instead use an observable where sample 0 fails (err=0.02 > thr=0.01) and
    # sample 1 passes (err=0.05 <= thr=1.0) directly via _validate_candidate!
    cal = [{"x": np.array([0.5]), "w": w_val}]
    val = [
        {"x": np.array([1.0]), "w": w_val},
        {"x": np.array([256.0]), "w": w_val},
    ]

    # Sample 0 has x=1.0 (w_q*1 - w*1 = -2.44e-4, threshold = 1e-4 -> FAIL).
    # Sample 1 has x=256.0, where DerivedObservable returns (out - 256.0)*0 + ... wait:
    # Make DerivedObservable return `out` on sample 0 (scale=1, ref=1, err=2.44e-4 > 1e-4)
    # and `out * 1000` with extra offset on sample 1 so sample 1 passes with raw err > 2.44e-4!
    def _two_regime_obs(
        observables: dict[str, np.ndarray] | object,
        feeds: dict[str, np.ndarray] | object,
    ) -> np.ndarray:
        out_v = float(np.asarray(observables["out"]).reshape(-1)[0])  # type: ignore[index]
        x_v = float(np.asarray(feeds["x"]).reshape(-1)[0])  # type: ignore[index]
        if x_v < 10.0:
            # Small ref (~1.0): FP16 err = 2.44e-4 > rtol(1e-4)*1.0 -> FAILS!
            return np.array([out_v], dtype=np.float64)
        # Large ref (~1e6): FP16 err = 0.0625 <= rtol(1e-4)*1e6 = 100.0 -> PASSES,
        # even though raw error 0.0625 >> 2.44e-4!
        return np.array([out_v + 1.0e6], dtype=np.float64)

    budget = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("out", norm="max", atol=1.0),
            ObservableTolerance("regime_obs", norm="max", atol=0.0, rtol=1e-4),
        ),
        derived_observables=(
            DerivedObservable("regime_obs", _two_regime_obs, "two-regime scale test"),
        ),
    )
    res = search_per_region_precision(
        prog,
        budget=budget,
        calibration_feeds=cal,
        validation_feeds=val,
        allowed_tiers=("fp64", "fp32", "fp16_accum32"),
    )
    assert res.qualified
    mul_node = next(n for n in prog.live_nodes if n.op == "multiply")
    mul_rid = _find_region_for_node(res, prog, mul_node)
    fp16_rej = [
        r
        for r in res.rejected_candidates
        if r.stage == "validation"
        and r.region_tiers.get(mul_rid) == "fp16_accum32"
        and "regime_obs" in r.failed_observables
    ]
    assert fp16_rej
    # Must report Sample 0's failing error (~2.44e-4), NOT Sample 1's passing error (0.0625)!
    assert fp16_rej[0].worst_observed_errors["regime_obs"] == pytest.approx(
        2.0**-12, rel=1e-4
    )


def test_regression_derived_observable_closure_and_opaque_cache_invalidation() -> None:
    """Finding #5: closure variables, partial bindings, and opaque state affect caching."""
    x = _vec_input("x", 1, space_name="clo_sp")
    w = _vec_input("w", 1, role="parameter", differentiable=False, space_name="clo_sp")
    out = reduce_sum(multiply(w, x), (0,))
    prog = Program({"out": out})

    w_val = np.array([1.0 + 2.0**-12], dtype=np.float64)
    cal = [{"x": np.array([0.5]), "w": w_val}]
    val = [{"x": np.array([1.0]), "w": w_val}]
    cache = PrecisionQualificationCache()

    def _make_scaled_obs(scale: float) -> DerivedObservable:
        return DerivedObservable(
            name="scaled_out",
            fn=lambda obs, feeds: scale * np.asarray(obs["out"], dtype=np.float64),
        )

    # scale=1.0 -> FP16 error = 2.44e-4 <= 1e-3 -> demotes to FP16.
    b1 = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("out", norm="max", atol=1e-2),
            ObservableTolerance("scaled_out", norm="max", atol=1e-3),
        ),
        derived_observables=(_make_scaled_obs(1.0),),
    )
    r1 = search_per_region_precision(
        prog, budget=b1, calibration_feeds=cal, validation_feeds=val, cache=cache
    )
    assert r1.qualified
    assert not r1.cache_hit
    mul_node = next(n for n in prog.live_nodes if n.op == "multiply")
    mul_rid = _find_region_for_node(r1, prog, mul_node)
    assert r1.region_tiers[mul_rid] == "fp16_accum32"

    # scale=1e6 -> same function code, different closure cell -> MUST invalidate cache
    # and protect in FP32/FP64!
    b2 = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("out", norm="max", atol=1e-2),
            ObservableTolerance("scaled_out", norm="max", atol=1e-3),
        ),
        derived_observables=(_make_scaled_obs(1.0e6),),
    )
    assert b1.policy_digest != b2.policy_digest
    r2 = search_per_region_precision(
        prog, budget=b2, calibration_feeds=cal, validation_feeds=val, cache=cache
    )
    assert r2.qualified
    assert not r2.cache_hit
    assert r2.cache_key != r1.cache_key
    assert r2.region_tiers[mul_rid] in ("fp32", "fp64")

    # functools.partial binding difference also changes digest.
    def _scale_fn(
        obs: dict[str, Any], feeds: dict[str, Any], factor: float = 1.0
    ) -> np.ndarray:
        return factor * np.asarray(obs["out"], dtype=np.float64)

    p1 = DerivedObservable("p", functools.partial(_scale_fn, factor=1.0))
    p2 = DerivedObservable("p", functools.partial(_scale_fn, factor=2.0))
    assert p1.is_cacheable and p2.is_cacheable
    assert p1.to_payload() != p2.to_payload()

    # Opaque unhashable closure (e.g. a Python lock) disables caching fail-closed
    # unless an explicit cache_key is supplied.
    import threading

    lock = threading.Lock()
    opaque = DerivedObservable(
        "opaque_obs",
        lambda obs, feeds: (
            np.asarray(obs["out"], dtype=np.float64)
            + (0.0 if lock is not None else 1.0)
        ),
    )
    assert not opaque.is_cacheable
    b_opaque = PrecisionErrorBudget(
        tolerances=(
            ObservableTolerance("out", norm="max", atol=1e-2),
            ObservableTolerance("opaque_obs", norm="max", atol=1e-2),
        ),
        derived_observables=(opaque,),
    )
    cache_opaque = PrecisionQualificationCache()
    r_op = search_per_region_precision(
        prog,
        budget=b_opaque,
        calibration_feeds=cal,
        validation_feeds=val,
        cache=cache_opaque,
    )
    assert r_op.qualified
    assert len(cache_opaque) == 0


def test_regression_cache_deep_clones_and_non_independent_no_pollution() -> None:
    """Findings #6 & #7: cache deep-clones mutable dicts & never caches non-independent runs."""
    x = _vec_input("x", 2, space_name="clone_sp")
    w = _vec_input(
        "w", 2, role="parameter", differentiable=False, space_name="clone_sp"
    )
    out = reduce_sum(multiply(w, x), (0,))
    prog = Program({"out": out})
    budget = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("out", norm="max", atol=1e-3),)
    )
    w_val = np.array([1.0, 0.5], dtype=np.float64)
    cal = [{"x": np.array([1.0, 2.0]), "w": w_val}]
    val = [{"x": np.array([2.0, 3.0]), "w": w_val}]

    cache = PrecisionQualificationCache()

    # Finding #7: non-independent run with allow_identical_validation_feeds=True
    # must NOT populate the cache.
    r_nonindep = search_per_region_precision(
        prog,
        budget=budget,
        calibration_feeds=val,
        validation_feeds=val,
        cache=cache,
        allow_identical_validation_feeds=True,
    )
    assert r_nonindep.qualified
    assert not r_nonindep.independent_validation
    assert len(cache) == 0

    # Independent run populates cache.
    r1 = search_per_region_precision(
        prog, budget=budget, calibration_feeds=cal, validation_feeds=val, cache=cache
    )
    assert r1.qualified and not r1.cache_hit and len(cache) == 1
    orig_tiers = dict(r1.region_tiers)
    orig_errs = dict(r1.worst_observed_errors)

    # Finding #6: mutate returned mutable dicts aggressively.
    for k in list(r1.region_tiers):
        r1.region_tiers[k] = "fp64"
    r1.worst_observed_errors["out"] = 999.0

    # Cache hit must return pristine unmutated values.
    r2 = search_per_region_precision(
        prog, budget=budget, calibration_feeds=cal, validation_feeds=val, cache=cache
    )
    assert r2.cache_hit
    assert r2.region_tiers == orig_tiers
    assert r2.worst_observed_errors == orig_errs

    # Mutating r2 must not corrupt subsequent r3.
    r2.worst_observed_errors["out"] = -123.0
    r3 = search_per_region_precision(
        prog, budget=budget, calibration_feeds=cal, validation_feeds=val, cache=cache
    )
    assert r3.cache_hit
    assert r3.worst_observed_errors == orig_errs


def test_regression_reordered_and_subset_validation_feeds_rejected() -> None:
    """Finding #8: reordered, subset, or partially overlapping validation feeds fail closed."""
    x = _vec_input("x", 1, space_name="indep_sp")
    out = reduce_sum(multiply(x, x), (0,))
    prog = Program({"out": out})
    budget = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("out", norm="max", atol=1e-3),)
    )
    s1 = {"x": np.array([1.0])}
    s2 = {"x": np.array([2.0])}
    s3 = {"x": np.array([3.0])}

    # Reordered
    with pytest.raises(ValueError, match="independent"):
        search_per_region_precision(
            prog, budget=budget, calibration_feeds=[s1, s2], validation_feeds=[s2, s1]
        )
    # Subset
    with pytest.raises(ValueError, match="independent"):
        search_per_region_precision(
            prog, budget=budget, calibration_feeds=[s1, s2], validation_feeds=[s1]
        )
    # Partial overlap
    with pytest.raises(ValueError, match="independent"):
        search_per_region_precision(
            prog, budget=budget, calibration_feeds=[s1, s2], validation_feeds=[s2, s3]
        )


def test_regression_cast_node_orig_to_ref_alignment_on_calibration() -> None:
    """Finding #9: programs with explicit cast nodes align calibration ranges accurately."""
    x32 = _vec_input("x32", 2, dtype="float32", space_name="cast_align_sp")
    x64 = cast(x32, "float64")
    sq = multiply(x64, x64)
    out = reduce_sum(sq, (0,))
    prog = Program({"out": out})

    cal = [{"x32": np.array([1.0e5, 2.0e4], dtype=np.float32)}]
    val = [{"x32": np.array([1.2e5, 3.0e4], dtype=np.float32)}]
    res = search_per_region_precision(
        prog,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("out", norm="rel_max", rtol=1e-5),)
        ),
        calibration_feeds=cal,
        validation_feeds=val,
    )
    assert res.qualified
    sq_rid = _find_region_for_node(res, prog, sq)
    sq_region = next(r for r in res.regions if r.region_id == sq_rid)
    # Alignment via orig_to_ref_map must record the real ~1e10 magnitude, NOT 0.0!
    assert sq_region.max_abs_operand >= 1.0e5
    assert res.region_tiers[sq_rid] != "fp16_accum32"
    assert any(
        "overflow_risk" in r.reason and r.stage == "screening"
        for r in res.rejected_candidates
    )


def test_regression_weight_dedup_topology_per_site_provenance_and_backtrack() -> None:
    """Finding #10: weight dedup, topology key, canonical tiers, strict per_site, provenance, backtrack."""
    x = _vec_input("x", 2, space_name="f10_sp")
    w = _vec_input("w", 2, role="parameter", differentiable=False, space_name="f10_sp")
    out = reduce_sum(multiply(w, x), (0,))
    prog = Program({"out": out})
    w_val = np.array([1.0, 0.5], dtype=np.float64)

    # 1. Constant weights deduplicate across 2 vs 3 samples.
    d2 = compute_weight_digest(
        prog,
        [
            {"x": np.array([1.0, 2.0]), "w": w_val},
            {"x": np.array([2.0, 3.0]), "w": w_val},
        ],
    )
    d3 = compute_weight_digest(
        prog,
        [
            {"x": np.array([1.0, 2.0]), "w": w_val},
            {"x": np.array([2.0, 3.0]), "w": w_val},
            {"x": np.array([3.0, 4.0]), "w": w_val},
        ],
    )
    assert d2 == d3

    # 2. Canonical allowed_tiers ordering & deduplication in cache key.
    budget = PrecisionErrorBudget(
        tolerances=(ObservableTolerance("out", norm="max", atol=1e-3),)
    )
    k1 = compute_qualification_cache_key(
        program=prog,
        weight_digest=d2,
        backend="cpu",
        target="generic",
        allowed_tiers=("fp64", "fp32"),
        input_regime="r",
        budget=budget,
    )
    k2 = compute_qualification_cache_key(
        program=prog,
        weight_digest=d2,
        backend="cpu",
        target="generic",
        allowed_tiers=("fp32", "fp64", "fp32"),
        input_regime="r",
        budget=budget,
    )
    assert k1 == k2

    # 3. Changing extra int64 topology inputs invalidates cache key.
    cache = PrecisionQualificationCache()
    res_topo1 = search_per_region_precision(
        prog,
        budget=budget,
        calibration_feeds=[
            {
                "x": np.array([1.0, 2.0]),
                "w": w_val,
                "dst_idx": np.array([0, 1], dtype=np.int64),
            }
        ],
        validation_feeds=[
            {
                "x": np.array([2.0, 3.0]),
                "w": w_val,
                "dst_idx": np.array([0, 1], dtype=np.int64),
            }
        ],
        cache=cache,
    )
    res_topo2 = search_per_region_precision(
        prog,
        budget=budget,
        calibration_feeds=[
            {
                "x": np.array([1.0, 2.0]),
                "w": w_val,
                "dst_idx": np.array([1, 0], dtype=np.int64),
            }
        ],
        validation_feeds=[
            {
                "x": np.array([2.0, 3.0]),
                "w": w_val,
                "dst_idx": np.array([1, 0], dtype=np.int64),
            }
        ],
        cache=cache,
    )
    assert not res_topo2.cache_hit
    assert res_topo1.cache_key != res_topo2.cache_key

    # 4. Sub-FP32 region tiers recorded in lowered_program.provenance and survive replay.
    assert "precision_search_region_tiers" in res_topo1.lowered_program.provenance
    replayed = Program.loads(res_topo1.lowered_program.dumps())
    assert (
        replayed.provenance["precision_search_region_tiers"]
        == res_topo1.lowered_program.provenance["precision_search_region_tiers"]
    )

    # 5. per_site with missing site_count_input fails closed with ValueError.
    with pytest.raises(ValueError, match="missing"):
        search_per_region_precision(
            prog,
            budget=PrecisionErrorBudget(
                tolerances=(
                    ObservableTolerance(
                        "out",
                        norm="max",
                        atol=1e-3,
                        normalization="per_site",
                        site_count_input="missing_sites",
                    ),
                )
            ),
            calibration_feeds=[{"x": np.array([1.0, 2.0]), "w": w_val}],
            validation_feeds=[{"x": np.array([2.0, 3.0]), "w": w_val}],
        )

    # 6. Float32 source program: Phase 2 backtracking preserves fp32_accum64 promotion.
    v32 = _vec_input("v32", 4, dtype="float32", space_name="bt_cancel")
    xa32 = _vec_input("xa32", 1, dtype="float32", space_name="bt_a")
    xb32 = _vec_input("xb32", 1, dtype="float32", space_name="bt_b")
    wa32 = _vec_input(
        "wa32",
        1,
        dtype="float32",
        role="parameter",
        differentiable=False,
        space_name="bt_a",
    )
    wb32 = _vec_input(
        "wb32",
        1,
        dtype="float32",
        role="parameter",
        differentiable=False,
        space_name="bt_b",
    )
    red32 = reduce_sum(v32, (0,))
    mul_a32 = multiply(wa32, xa32)
    mul_b32 = multiply(wb32, xb32)
    br_a32 = reduce_sum(mul_a32, (0,))
    br_b32 = reduce_sum(mul_b32, (0,))
    prog32 = Program({"total": add(red32, add(br_a32, br_b32))})
    # v32 cancels in fp32/bf16 (1e8 > 2**24) -> requires fp32_accum64;
    # br_a32 and br_b32 each pass alone in fp16 (err 2.44e-4 <= 3.5e-4) but
    # fail jointly (err 4.88e-4 > 3.5e-4), exercising Phase 2 backtracking!
    w_comb32 = np.array([1.0 + 2.0**-12], dtype=np.float32)
    res32 = search_per_region_precision(
        prog32,
        budget=PrecisionErrorBudget(
            tolerances=(ObservableTolerance("total", norm="max", atol=3.5e-4),)
        ),
        calibration_feeds=[
            {
                "v32": np.array([1.0e8, 1.0, -1.0e8, 1.0], dtype=np.float32),
                "xa32": np.array([0.5], dtype=np.float32),
                "xb32": np.array([0.5], dtype=np.float32),
                "wa32": w_comb32,
                "wb32": w_comb32,
            }
        ],
        validation_feeds=[
            {
                "v32": np.array([1.0e8, 1.0, -1.0e8, 1.0], dtype=np.float32),
                "xa32": np.array([1.0], dtype=np.float32),
                "xb32": np.array([1.0], dtype=np.float32),
                "wa32": w_comb32,
                "wb32": w_comb32,
            }
        ],
        allowed_tiers=("fp32_accum64", "fp32", "fp16_accum32"),
    )
    assert res32.qualified
    red32_rid = _find_region_for_node(res32, prog32, red32)
    a32_rid = _find_region_for_node(res32, prog32, mul_a32)
    b32_rid = _find_region_for_node(res32, prog32, mul_b32)
    assert res32.region_tiers[red32_rid] == "fp32_accum64"
    # Phase 2 backtracking keeps fp32_accum64 on red32 and demotes exactly one of A/B to FP16.
    tiers_ab32 = (res32.region_tiers[a32_rid], res32.region_tiers[b32_rid])
    assert tiers_ab32 != ("fp16_accum32", "fp16_accum32")
    assert "fp16_accum32" in tiers_ab32
