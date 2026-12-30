"""Comprehensive CPU tests for sensitivity-guided per-region precision search (#77)."""

from __future__ import annotations

import json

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
    describe_precision,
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


def _vec_input(
    name: str,
    size: int,
    *,
    dtype: str = "float64",
    role: str = "input",
    differentiable: bool = True,
    space_name: str | None = None,
):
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


def _find_region_for_node(result, program: Program, node) -> str:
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
