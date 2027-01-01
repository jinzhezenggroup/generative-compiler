"""Tests for generic incremental TensorIR contraction analysis, lowering, and runtime."""

from __future__ import annotations

import multiprocessing
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.liveness import EffectKind
from generative_compiler.tensor import (
    EpochInvalidatedError,
    IncrementalContractionSession,
    IncrementalCostModelConfig,
    Index,
    IndexSpace,
    Program,
    SparsePatch,
    StalePatchVersionError,
    TensorSpec,
    add,
    analyze_incremental_contraction,
    broadcast,
    einsum,
    execute,
    input_tensor,
    make_sparse_patch,
    multiply,
    reduce_sum,
)
from generative_compiler.tensor.df_coulomb import coulomb_program
from generative_compiler.tensor.native_jit import compile_and_load

if TYPE_CHECKING:
    from pathlib import Path


def _random_packed_update(
    rng: np.random.Generator,
    density: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch, npair = density.shape
    idx = rng.choice(npair, size=k, replace=False).astype(np.int64)
    new_vals = rng.normal(size=(batch, k))
    updated = density.copy()
    updated[:, idx] = new_vals
    return idx, new_vals, updated


def _random_unpacked_update(
    rng: np.random.Generator,
    density: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch, nbf, _ = density.shape
    flat = rng.choice(nbf * nbf, size=k, replace=False)
    coords = np.stack([flat // nbf, flat % nbf], axis=1).astype(np.int64)
    new_vals = rng.normal(size=(batch, k))
    updated = density.copy()
    updated[:, coords[:, 0], coords[:, 1]] = new_vals
    return coords, new_vals, updated


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize(
    "requested_outputs",
    [("charge",), ("charge", "coulomb"), ("coulomb",)],
)
def test_coulomb_incremental_long_sequence_and_output_pruning(
    packed: bool,
    batch: int,
    requested_outputs: tuple[str, ...],
) -> None:
    """Verify packed/unpacked, batched, and output-pruned Coulomb across 48 sparse steps."""
    nbf, naux = 10, 24
    prog = coulomb_program(batch, nbf, naux, packed=packed)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=requested_outputs,
    )
    assert plan.is_incremental
    assert len(plan.contractions) == 1
    assert plan.update_program is not None

    if requested_outputs == ("charge",):
        assert plan.downstream_dense_flops == 0
        assert set(plan.initial_program.outputs) == {"charge"}
        assert set(plan.update_program.outputs) == {"charge"}
    elif requested_outputs == ("charge", "coulomb"):
        assert plan.downstream_dense_flops > 0
        assert set(plan.initial_program.outputs) == {"charge", "coulomb"}
        assert set(plan.update_program.outputs) == {"charge", "coulomb"}
    else:
        # "charge" is retained internally as state when only "coulomb" is requested.
        assert plan.downstream_dense_flops > 0
        assert "coulomb" in plan.initial_program.outputs
        assert len(plan.initial_program.outputs) == 2

    rng = np.random.default_rng(2026 + batch + (100 if packed else 0))
    if packed:
        npair = nbf * (nbf + 1) // 2
        factor = rng.normal(size=(batch, npair, naux))
        density = rng.normal(size=(batch, npair))
    else:
        factor = rng.normal(size=(batch, nbf, nbf, naux))
        density = rng.normal(size=(batch, nbf, nbf))

    session = IncrementalContractionSession(plan)
    init_res = session.initialize({"factor": factor, "density": density})
    assert init_res.diagnostics.mode == "initial"
    assert init_res.diagnostics.epoch == 1
    assert init_res.diagnostics.version == 0
    assert set(init_res.outputs) == set(requested_outputs)

    ref_init = execute(prog, {"factor": factor, "density": density}).outputs
    for out_name in requested_outputs:
        np.testing.assert_allclose(
            init_res.outputs[out_name], ref_init[out_name], atol=1e-13, rtol=1e-13
        )

    # Run 48 consecutive sparse updates with varying small patch sizes (including an empty step).
    for step in range(1, 49):
        k = 0 if step == 20 else ((step % 4) + 1)
        if packed:
            idx, new_vals, density = _random_packed_update(rng, density, k)
        else:
            idx, new_vals, density = _random_unpacked_update(rng, density, k)
        res = session.apply_patch(
            SparsePatch(
                base_version=step - 1,
                indices=idx,
                new_values=new_vals,
            )
        )
        assert res.diagnostics.version == step
        assert res.diagnostics.epoch == 1
        if k == 0:
            assert res.diagnostics.mode == "noop"
        else:
            assert res.diagnostics.mode == "incremental"
            assert (
                res.diagnostics.estimated_executed_flops
                < res.diagnostics.estimated_full_flops
            )

        ref = execute(prog, {"factor": factor, "density": density}).outputs
        for out_name in requested_outputs:
            np.testing.assert_allclose(
                res.outputs[out_name], ref[out_name], atol=1e-13, rtol=1e-13
            )


def test_generic_non_chemistry_contractions_and_hoisted_invariant_frontier() -> None:
    """Prove 100% independence from SCF/chemistry names, axes, and contraction syntax."""
    m_ax = Index("m", IndexSpace("modes", "matrix", 5))
    k1_ax = Index("a", IndexSpace("grid_a", "component", 8))
    n_ax = Index("n", IndexSpace("channels", "matrix", 7))
    k2_ax = Index("c", IndexSpace("grid_c", "component", 6))
    r_ax = Index("r", IndexSpace("replicas", "batch", 2))

    # 1. Non-contiguous multi-axis einsum with hoisted invariant intermediate and rational coeff.
    w0 = input_tensor(
        "kernel_base", TensorSpec((m_ax, k1_ax, n_ax, k2_ax), role="input")
    )
    w1 = input_tensor(
        "kernel_shift", TensorSpec((m_ax, k1_ax, n_ax, k2_ax), role="input")
    )
    w_eff = add(w0, w1, coefficients=(1, Fraction(1, 2)))
    signal = input_tensor("signal", TensorSpec((k1_ax, r_ax, k2_ax), role="input"))
    response = einsum("manc,arc->mnr", w_eff, signal, coefficient=Fraction(3, 2))
    prog = Program({"response": response})

    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("kernel_base", "kernel_shift"),
        sparse_inputs=("signal",),
    )
    assert plan.is_incremental
    assert len(plan.invariant_frontier_outputs) == 1
    assert plan.sparse_contracts["signal"].contracted_axes == (0, 2)
    assert plan.sparse_contracts["signal"].patch_axis_position == 0

    rng = np.random.default_rng(77)
    k0 = rng.normal(size=(5, 8, 7, 6))
    k1 = rng.normal(size=(5, 8, 7, 6))
    sig = rng.normal(size=(8, 2, 6))

    session = IncrementalContractionSession(plan)
    session.initialize({"kernel_base": k0, "kernel_shift": k1, "signal": sig})

    for step in range(1, 10):
        next_sig = sig.copy()
        a_idx = rng.integers(0, 8, size=2)
        c_idx = rng.integers(0, 6, size=2)
        # Ensure unique coordinate pairs.
        while a_idx[0] == a_idx[1] and c_idx[0] == c_idx[1]:
            c_idx[1] = (c_idx[1] + 1) % 6
        for t in range(2):
            next_sig[a_idx[t], :, c_idx[t]] = rng.normal(size=(2,))
        patch = make_sparse_patch(
            plan, base_version=step - 1, old_array=sig, new_array=next_sig
        )
        res = session.apply_patch(patch)
        assert res.diagnostics.mode == "incremental"
        sig = next_sig
        ref = execute(
            prog, {"kernel_base": k0, "kernel_shift": k1, "signal": sig}
        ).outputs["response"]
        np.testing.assert_allclose(res.outputs["response"], ref, atol=1e-13, rtol=1e-13)


def test_reduce_sum_multiply_contraction_recognition_and_execution() -> None:
    """Recognize pure reduce_sum(multiply(invariant, broadcast(sparse))) contractions."""
    b_ax = Index("b", IndexSpace("batch_s", "batch", 2))
    p_ax = Index("p", IndexSpace("slots", "component", 40))
    q_ax = Index("q", IndexSpace("features", "matrix", 12))

    weights = input_tensor("weights", TensorSpec((b_ax, p_ax, q_ax), role="input"))
    vec = input_tensor("vec", TensorSpec((b_ax, p_ax), role="input"))
    vec_bcast = broadcast(vec, (b_ax, p_ax, q_ax), (0, 1))
    out = reduce_sum(multiply(weights, vec_bcast), (1,))
    prog = Program({"proj": out})

    plan = analyze_incremental_contraction(
        prog, invariant_inputs=("weights",), sparse_inputs=("vec",)
    )
    assert plan.is_incremental
    assert plan.contractions[0].source_op == "reduce_multiply"
    assert plan.downstream_dense_flops == 0

    rng = np.random.default_rng(1234)
    w = rng.normal(size=(2, 40, 12))
    v = rng.normal(size=(2, 40))

    session = IncrementalContractionSession(plan)
    session.initialize({"weights": w, "vec": v})

    for step in range(1, 12):
        idx = rng.choice(40, size=2, replace=False).astype(np.int64)
        new_vals = rng.normal(size=(2, 2))
        v[:, idx] = new_vals
        res = session.apply_patch(
            SparsePatch(base_version=step - 1, indices=idx, new_values=new_vals)
        )
        assert res.diagnostics.mode == "incremental"
        ref = execute(prog, {"weights": w, "vec": v}).outputs["proj"]
        np.testing.assert_allclose(res.outputs["proj"], ref, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("packed", [True, False])
def test_patch_validation_and_atomic_state_preservation(packed: bool) -> None:
    """Every invalid patch must raise without mutating state, version, or outputs."""
    batch, nbf, naux = 2, 8, 12
    prog = coulomb_program(batch, nbf, naux, packed=packed)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )

    rng = np.random.default_rng(999)
    if packed:
        npair = nbf * (nbf + 1) // 2
        factor = rng.normal(size=(batch, npair, naux))
        density = rng.normal(size=(batch, npair))
    else:
        factor = rng.normal(size=(batch, nbf, nbf, naux))
        density = rng.normal(size=(batch, nbf, nbf))

    session = IncrementalContractionSession(plan)
    session.initialize({"factor": factor, "density": density})

    # Apply one valid update first so version == 1.
    if packed:
        valid_idx = np.array([1, 4], dtype=np.int64)
    else:
        valid_idx = np.array([[0, 2], [3, 5]], dtype=np.int64)
    valid_vals = rng.normal(size=(batch, 2))
    session.apply_patch(
        SparsePatch(base_version=0, indices=valid_idx, new_values=valid_vals)
    )
    if packed:
        density[:, valid_idx] = valid_vals
    else:
        density[:, valid_idx[:, 0], valid_idx[:, 1]] = valid_vals

    # Snapshot exact state before firing a barrage of invalid updates.
    saved_version = session.version
    saved_epoch = session.epoch
    saved_out = session.current_outputs()["charge"].copy()
    saved_dense = session.current_sparse_input("density").copy()

    def _assert_untouched() -> None:
        assert session.version == saved_version
        assert session.epoch == saved_epoch
        np.testing.assert_array_equal(session.current_outputs()["charge"], saved_out)
        np.testing.assert_array_equal(
            session.current_sparse_input("density"), saved_dense
        )

    # 1. Stale version (base_version=0 instead of 1)
    with pytest.raises(StalePatchVersionError):
        session.apply_patch(
            SparsePatch(base_version=0, indices=valid_idx, new_values=valid_vals)
        )
    _assert_untouched()

    # 2. Out-of-bounds positive index
    oob_idx = (
        np.array([999], dtype=np.int64)
        if packed
        else np.array([[0, nbf]], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="out of bounds"):
        session.apply_patch(
            SparsePatch(
                base_version=1, indices=oob_idx, new_values=np.zeros((batch, 1))
            )
        )
    _assert_untouched()

    # 3. Negative index
    neg_idx = (
        np.array([-1], dtype=np.int64)
        if packed
        else np.array([[-1, 0]], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="out of bounds"):
        session.apply_patch(
            SparsePatch(
                base_version=1, indices=neg_idx, new_values=np.zeros((batch, 1))
            )
        )
    _assert_untouched()

    # 4. Duplicate coordinates
    dup_idx = (
        np.array([2, 2], dtype=np.int64)
        if packed
        else np.array([[1, 2], [1, 2]], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="duplicate"):
        session.apply_patch(
            SparsePatch(
                base_version=1, indices=dup_idx, new_values=np.zeros((batch, 2))
            )
        )
    _assert_untouched()

    # 5. Wrong new_values shape
    with pytest.raises(ValueError, match="shape mismatch"):
        session.apply_patch(
            SparsePatch(
                base_version=1, indices=valid_idx, new_values=np.zeros((batch, 3))
            )
        )
    _assert_untouched()

    # 6. Wrong indices rank
    bad_rank_idx = (
        np.array([0, 1], dtype=np.int64)
        if not packed
        else np.zeros((2, 2), dtype=np.int64)
    )
    with pytest.raises(ValueError):
        session.apply_patch(
            SparsePatch(
                base_version=1, indices=bad_rank_idx, new_values=np.zeros((batch, 2))
            )
        )
    _assert_untouched()

    # 7. Non-finite new_values
    nan_vals = np.full((batch, 2), np.nan)
    with pytest.raises(ValueError, match="non-finite"):
        session.apply_patch(
            SparsePatch(base_version=1, indices=valid_idx, new_values=nan_vals)
        )
    _assert_untouched()

    # 8. Mismatched old_values
    wrong_old = np.full((batch, 2), 12345.0)
    with pytest.raises(ValueError, match="old_values"):
        session.apply_patch(
            SparsePatch(
                base_version=1,
                indices=valid_idx,
                new_values=np.zeros((batch, 2)),
                old_values=wrong_old,
            )
        )
    _assert_untouched()

    # 9. Boolean indices rejected
    with pytest.raises(TypeError):
        session.apply_patch(
            SparsePatch(
                base_version=1,
                indices=np.array([True]),
                new_values=np.zeros((batch, 1)),
            )
        )
    _assert_untouched()

    # 10. Empty patch succeeds cleanly as a no-op with bit-identical outputs!
    empty_idx = (
        np.empty((0,), dtype=np.int64) if packed else np.empty((0, 2), dtype=np.int64)
    )
    empty_res = session.apply_patch(
        SparsePatch(base_version=1, indices=empty_idx, new_values=np.empty((batch, 0)))
    )
    assert empty_res.diagnostics.mode == "noop"
    assert empty_res.diagnostics.version == 2
    np.testing.assert_array_equal(empty_res.outputs["charge"], saved_out)

    # 11. Subsequent valid update on version 2 succeeds and matches full oracle!
    next_vals = rng.normal(size=(batch, 2))
    ok_res = session.apply_patch(
        SparsePatch(base_version=2, indices=valid_idx, new_values=next_vals)
    )
    if packed:
        density[:, valid_idx] = next_vals
    else:
        density[:, valid_idx[:, 0], valid_idx[:, 1]] = next_vals
    ref = execute(prog, {"factor": factor, "density": density}).outputs["charge"]
    np.testing.assert_allclose(ok_res.outputs["charge"], ref, atol=1e-13, rtol=1e-13)


def test_single_axis_patch_validation_and_cost_across_widths() -> None:
    """Short and general checks agree, and a width change re-evaluates cost."""
    plan = analyze_incremental_contraction(
        coulomb_program(2, 16, 32, packed=True),
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    rng = np.random.default_rng(41)
    factor = rng.normal(size=(2, 136, 32))
    density = rng.normal(size=(2, 136))
    config = IncrementalCostModelConfig(max_update_fraction=32 / 136)
    with IncrementalContractionSession(plan, cost_config=config) as session:
        session.initialize({"factor": factor, "density": density})
        for step, k in enumerate((32, 32, 33, 33, 32)):
            idx, vals, density = _random_packed_update(rng, density, k)
            idx = idx.astype(np.int32)[:, None]
            for bad, reason in ((idx[0, 0], "duplicate"), (-1, "out of bounds")):
                invalid = idx.copy()
                invalid[-1, 0] = bad
                with pytest.raises(ValueError, match=reason):
                    session.apply_patch(
                        SparsePatch(base_version=step, indices=invalid, new_values=vals)
                    )
                assert session.version == step

            result = session.apply_patch(
                SparsePatch(base_version=step, indices=idx, new_values=vals)
            )
            assert result.diagnostics.changed_entries == k
            assert result.diagnostics.mode == (
                "incremental" if k == 32 else "full_replay"
            )
            np.testing.assert_allclose(
                result.outputs["charge"],
                np.einsum("bp,bpa->ba", density, factor),
                rtol=1e-12,
                atol=1e-12,
            )


def test_invariant_change_ends_or_resets_epoch_and_respects_effects() -> None:
    """Changing any invariant input invalidates or resets the epoch; effects block reuse."""
    prog = coulomb_program(2, 8, 12, packed=True)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )

    rng = np.random.default_rng(55)
    npair = 8 * 9 // 2
    factor = rng.normal(size=(2, npair, 12))
    density = rng.normal(size=(2, npair))

    session = IncrementalContractionSession(plan)
    session.initialize({"factor": factor, "density": density})
    assert session.epoch == 1 and session.epoch_active

    # Mutating the caller's original factor array in-place (same shape, same pointer!)
    # must NOT silently corrupt the session, and passing it triggers EpochInvalidatedError.
    factor[0, 0, 0] += 1.0
    idx = np.array([0], dtype=np.int64)
    vals = rng.normal(size=(2, 1))
    with pytest.raises(EpochInvalidatedError):
        session.apply_patch(
            SparsePatch(base_version=0, indices=idx, new_values=vals),
            invariants={"factor": factor},
        )
    assert not session.epoch_active
    with pytest.raises(EpochInvalidatedError):
        session.apply_patch(SparsePatch(base_version=0, indices=idx, new_values=vals))

    # Re-initializing starts epoch 2 at version 0.
    init2 = session.initialize({"factor": factor, "density": density})
    assert init2.diagnostics.epoch == 2
    assert init2.diagnostics.version == 0
    assert session.epoch_active

    # Passing reset_on_invariant_change=True atomically starts epoch 3 with the patch applied.
    factor2 = factor + 0.5
    density_after = density.copy()
    density_after[:, idx] = vals
    reset_res = session.apply_patch(
        SparsePatch(base_version=0, indices=idx, new_values=vals),
        invariants={"factor": factor2},
        reset_on_invariant_change=True,
    )
    assert reset_res.diagnostics.epoch == 3
    assert reset_res.diagnostics.version == 0
    assert reset_res.diagnostics.mode == "initial"
    ref = execute(prog, {"factor": factor2, "density": density_after}).outputs["charge"]
    np.testing.assert_allclose(reset_res.outputs["charge"], ref, atol=1e-13, rtol=1e-13)

    # Effectful/opaque ops block incrementalization cleanly.
    for eff in (EffectKind.OPAQUE, EffectKind.EFFECTFUL):
        eff_plan = analyze_incremental_contraction(
            prog,
            invariant_inputs=("factor",),
            sparse_inputs=("density",),
            effects={"einsum": eff},
        )
        assert not eff_plan.is_incremental
        assert any(r.reason == "effectful_operation" for r in eff_plan.rejected_nodes)
        with pytest.raises(ValueError, match="effectful_operation"):
            analyze_incremental_contraction(
                prog,
                invariant_inputs=("factor",),
                sparse_inputs=("density",),
                effects={"einsum": eff},
                require_incremental=True,
            )


def test_bilinear_and_quadratic_dependence_rejected_for_incrementalization() -> None:
    """Reject bilinear/quadratic contractions (d*d, einsum(d,d), d*y) that have a ΔA ΔB cross term."""
    b_ax = Index("b", IndexSpace("batch_q", "batch", 2))
    p_ax = Index("p", IndexSpace("dim_q", "pair", 16))
    q_ax = Index("q", IndexSpace("out_q", "auxiliary", 8))

    factor = input_tensor("factor", TensorSpec((b_ax, p_ax, q_ax), role="input"))
    d = input_tensor("d", TensorSpec((b_ax, p_ax), role="input"))
    y = input_tensor("y", TensorSpec((b_ax, p_ax, q_ax), role="input"))

    # Case 1: Quadratic einsum(d, d)
    quad_einsum = Program({"norm2": einsum("bp,bp->b", d, d)})
    plan1 = analyze_incremental_contraction(
        quad_einsum, invariant_inputs=(), sparse_inputs=("d",)
    )
    assert not plan1.is_incremental
    assert any(
        r.reason == "bilinear_or_nonlinear_dependence" for r in plan1.rejected_nodes
    )
    with pytest.raises(ValueError, match="bilinear_or_nonlinear_dependence"):
        analyze_incremental_contraction(
            quad_einsum,
            invariant_inputs=(),
            sparse_inputs=("d",),
            require_incremental=True,
        )

    # Session on rejected quadratic program safely falls back to full replay (preserving Δd * Δd!).
    rng = np.random.default_rng(42)
    d0 = rng.normal(size=(2, 16))
    sess1 = IncrementalContractionSession(plan1)
    sess1.initialize({"d": d0})
    d1 = d0.copy()
    d1[0, 3] = 5.0
    res1 = sess1.apply_patch(
        SparsePatch(
            base_version=0,
            indices=np.array([[0, 3]], dtype=np.int64),
            new_values=np.array([5.0]),
        )
    )
    assert res1.diagnostics.mode == "full_replay"
    assert res1.diagnostics.reason == "no_incremental_contraction"
    ref1 = execute(quad_einsum, {"d": d1}).outputs["norm2"]
    np.testing.assert_allclose(res1.outputs["norm2"], ref1, atol=1e-13, rtol=1e-13)

    # Case 2: Nonlinear composition einsum(B, d * d)
    quad_comp = Program({"out": einsum("bpq,bp->bq", factor, multiply(d, d))})
    plan2 = analyze_incremental_contraction(
        quad_comp, invariant_inputs=("factor",), sparse_inputs=("d",)
    )
    assert not plan2.is_incremental
    assert any(
        r.reason == "bilinear_or_nonlinear_dependence" for r in plan2.rejected_nodes
    )

    # Case 3: Bilinear product with another non-invariant changing tensor (Δy Δd cross term)
    bilinear = Program({"out": einsum("bpq,bp->bq", y, d)})
    plan3 = analyze_incremental_contraction(
        bilinear, invariant_inputs=(), sparse_inputs=("d",)
    )
    assert not plan3.is_incremental
    assert any(
        r.reason == "bilinear_or_nonlinear_dependence" for r in plan3.rejected_nodes
    )


def test_strict_bitwise_rebuild_interval_and_cost_model_crossover() -> None:
    """Verify strict_bitwise, periodic drift rebuilds, and charge-only vs full crossover."""
    batch, nbf, naux = 2, 16, 48
    npair = nbf * (nbf + 1) // 2  # 136
    prog = coulomb_program(batch, nbf, naux, packed=True)

    plan_charge = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    plan_full = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge", "coulomb"),
    )

    # Charge-only has strictly higher crossover update fraction than charge+coulomb.
    cx_charge = plan_charge.crossover_fraction()
    cx_full = plan_full.crossover_fraction()
    assert 0.05 < cx_full < cx_charge < 0.8

    rng = np.random.default_rng(31415)
    factor = rng.normal(size=(batch, npair, naux))
    density = rng.normal(size=(batch, npair))

    # 1. strict_bitwise=True always runs full_replay with exact bit-identical outputs.
    strict_sess = IncrementalContractionSession(plan_charge, strict_bitwise=True)
    strict_sess.initialize({"factor": factor, "density": density})
    d_strict = density.copy()
    for step in range(1, 6):
        idx, vals, d_strict = _random_packed_update(rng, d_strict, 2)
        res = strict_sess.apply_patch(
            SparsePatch(base_version=step - 1, indices=idx, new_values=vals)
        )
        assert res.diagnostics.mode == "full_replay"
        assert res.diagnostics.reason == "strict_bitwise"
        ref = execute(prog, {"factor": factor, "density": d_strict}).outputs["charge"]
        np.testing.assert_array_equal(res.outputs["charge"], ref)

    # 2. rebuild_interval=4 triggers periodic_rebuild every 4th update and resets drift.
    drift_sess = IncrementalContractionSession(plan_charge, rebuild_interval=4)
    drift_sess.initialize({"factor": factor, "density": density})
    d_drift = density.copy()
    modes = []
    for step in range(1, 10):
        idx, vals, d_drift = _random_packed_update(rng, d_drift, 2)
        res = drift_sess.apply_patch(
            SparsePatch(base_version=step - 1, indices=idx, new_values=vals)
        )
        modes.append(res.diagnostics.mode)
        if res.diagnostics.mode == "periodic_rebuild":
            assert res.diagnostics.steps_since_rebuild == 0
            ref = execute(prog, {"factor": factor, "density": d_drift}).outputs[
                "charge"
            ]
            np.testing.assert_array_equal(res.outputs["charge"], ref)
    assert modes == [
        "incremental",
        "incremental",
        "incremental",
        "periodic_rebuild",
        "incremental",
        "incremental",
        "incremental",
        "periodic_rebuild",
        "incremental",
    ]
    assert drift_sess.drift_rebuild_count == 2

    # 3. Crossover check: pick k strictly between cx_full * P and cx_charge * P.
    k_small = 2
    k_mid = int(0.5 * (cx_full + cx_charge) * npair)
    k_large = int(0.75 * npair)
    assert k_small < k_mid < k_large

    s_charge = IncrementalContractionSession(plan_charge)
    s_full = IncrementalContractionSession(plan_full)
    s_charge.initialize({"factor": factor, "density": density})
    s_full.initialize({"factor": factor, "density": density})

    # Small k -> incremental for both
    idx_s, vals_s, _ = _random_packed_update(rng, density, k_small)
    r_c_s = s_charge.apply_patch(
        SparsePatch(base_version=0, indices=idx_s, new_values=vals_s)
    )
    r_f_s = s_full.apply_patch(
        SparsePatch(base_version=0, indices=idx_s, new_values=vals_s)
    )
    assert r_c_s.diagnostics.mode == "incremental"
    assert r_f_s.diagnostics.mode == "incremental"

    # Mid k -> incremental for charge-only, full_replay for charge+coulomb!
    idx_m, vals_m, _ = _random_packed_update(rng, density, k_mid)
    r_c_m = s_charge.apply_patch(
        SparsePatch(base_version=1, indices=idx_m, new_values=vals_m)
    )
    r_f_m = s_full.apply_patch(
        SparsePatch(base_version=1, indices=idx_m, new_values=vals_m)
    )
    assert r_c_m.diagnostics.mode == "incremental"
    assert r_f_m.diagnostics.mode == "full_replay"

    # Large k -> full_replay for both
    idx_l, vals_l, _ = _random_packed_update(rng, density, k_large)
    r_c_l = s_charge.apply_patch(
        SparsePatch(base_version=2, indices=idx_l, new_values=vals_l)
    )
    r_f_l = s_full.apply_patch(
        SparsePatch(base_version=2, indices=idx_l, new_values=vals_l)
    )
    assert r_c_l.diagnostics.mode == "full_replay"
    assert r_f_l.diagnostics.mode == "full_replay"

    # Hard max_update_fraction cap overrides cost model
    capped = IncrementalContractionSession(
        plan_charge,
        cost_config=IncrementalCostModelConfig(max_update_fraction=0.05),
    )
    capped.initialize({"factor": factor, "density": density})
    idx_cap, vals_cap, _ = _random_packed_update(rng, density, max(8, int(0.1 * npair)))
    r_cap = capped.apply_patch(
        SparsePatch(base_version=0, indices=idx_cap, new_values=vals_cap)
    )
    assert r_cap.diagnostics.mode == "full_replay"
    assert r_cap.diagnostics.reason == "update_fraction_exceeds_max_limit"


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
def test_native_cpu_jit_parity_and_varying_patch_sizes(
    packed: bool,
    batch: int,
    tmp_path: Path,
) -> None:
    """Compile generated initial & update TensorIR programs with native CPU JIT."""
    nbf, naux = 10, 24
    prog = coulomb_program(batch, nbf, naux, packed=packed)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge", "coulomb"),
    )

    rng = np.random.default_rng(707 + batch * 17 + (1 if packed else 0))
    if packed:
        npair = nbf * (nbf + 1) // 2
        factor = rng.normal(size=(batch, npair, naux))
        density = rng.normal(size=(batch, npair))
    else:
        factor = rng.normal(size=(batch, nbf, nbf, naux))
        density = rng.normal(size=(batch, nbf, nbf))

    with IncrementalContractionSession(
        plan, backend="cpu", cache_dir=tmp_path
    ) as session:
        init_res = session.initialize({"factor": factor, "density": density})
        assert init_res.diagnostics.backend == "cpu"
        ref0 = execute(prog, {"factor": factor, "density": density}).outputs
        np.testing.assert_allclose(
            init_res.outputs["charge"], ref0["charge"], atol=1e-13
        )
        np.testing.assert_allclose(
            init_res.outputs["coulomb"], ref0["coulomb"], atol=1e-13
        )

        # Run multiple varying patch sizes K=1, 4, 2, 5 through ONE compiled dynamic library.
        for step, k in enumerate((1, 4, 2, 5, 1), start=1):
            if packed:
                idx, new_vals, density = _random_packed_update(rng, density, k)
            else:
                idx, new_vals, density = _random_unpacked_update(rng, density, k)
            res = session.apply_patch(
                SparsePatch(base_version=step - 1, indices=idx, new_values=new_vals)
            )
            assert res.diagnostics.mode == "incremental"
            assert res.diagnostics.backend == "cpu"
            ref = execute(prog, {"factor": factor, "density": density}).outputs
            np.testing.assert_allclose(res.outputs["charge"], ref["charge"], atol=1e-13)
            np.testing.assert_allclose(
                res.outputs["coulomb"], ref["coulomb"], atol=1e-13
            )

        # Updating invariants on CPU JIT must rebind resident weights cleanly for epoch 2.
        factor_epoch2 = rng.normal(size=factor.shape)
        res_e2 = session.update_invariants({"factor": factor_epoch2})
        assert res_e2.diagnostics.epoch == 2
        assert res_e2.diagnostics.version == 0
        if packed:
            idx2, vals2, density = _random_packed_update(rng, density, 3)
        else:
            idx2, vals2, density = _random_unpacked_update(rng, density, 3)
        res_e2_step = session.apply_patch(
            SparsePatch(base_version=0, indices=idx2, new_values=vals2)
        )
        assert res_e2_step.diagnostics.mode == "incremental"
        ref_e2 = execute(prog, {"factor": factor_epoch2, "density": density}).outputs
        np.testing.assert_allclose(
            res_e2_step.outputs["charge"], ref_e2["charge"], atol=1e-13
        )
        np.testing.assert_allclose(
            res_e2_step.outputs["coulomb"], ref_e2["coulomb"], atol=1e-13
        )


def test_multi_contraction_serialization_and_input_validation() -> None:
    """Verify multiple contractions on one sparse input, IR serialization, and strict analysis validation."""
    b_ax = Index("b", IndexSpace("b_multi", "batch", 2))
    p_ax = Index("p", IndexSpace("p_multi", "component", 32))
    q1_ax = Index("q", IndexSpace("q1_multi", "matrix", 8))
    q2_ax = Index("r", IndexSpace("q2_multi", "matrix", 6))

    a1 = input_tensor("A1", TensorSpec((b_ax, p_ax, q1_ax), role="input"))
    a2 = input_tensor("A2", TensorSpec((b_ax, p_ax, q2_ax), role="input"))
    x = input_tensor("x", TensorSpec((b_ax, p_ax), role="input"))
    y1 = einsum("bpq,bp->bq", a1, x)
    y2 = einsum("bpr,bp->br", a2, x)
    prog = Program({"y1": y1, "y2": y2})

    plan_a = analyze_incremental_contraction(
        prog, invariant_inputs=("A1", "A2"), sparse_inputs=("x",)
    )
    plan_b = analyze_incremental_contraction(
        prog, invariant_inputs=("A2", "A1"), sparse_inputs=("x",)
    )
    assert plan_a.identity == plan_b.identity
    assert len(plan_a.contractions) == 2

    # Generated initial & update TensorIR programs round-trip cleanly through Program JSON.
    upd3 = plan_a.build_update_program(3)
    assert (
        Program.loads(plan_a.initial_program.dumps()).logical_hash
        == plan_a.initial_program.logical_hash
    )
    assert Program.loads(upd3.dumps()).logical_hash == upd3.logical_hash

    rng = np.random.default_rng(1357)
    arr_a1 = rng.normal(size=(2, 32, 8))
    arr_a2 = rng.normal(size=(2, 32, 6))
    arr_x = rng.normal(size=(2, 32))

    sess = IncrementalContractionSession(plan_a)
    sess.initialize({"A1": arr_a1, "A2": arr_a2, "x": arr_x})
    idx = np.array([1, 7, 19], dtype=np.int64)
    vals = rng.normal(size=(2, 3))
    arr_x[:, idx] = vals
    res = sess.apply_patch(SparsePatch(base_version=0, indices=idx, new_values=vals))
    assert res.diagnostics.mode == "incremental"
    ref = execute(prog, {"A1": arr_a1, "A2": arr_a2, "x": arr_x}).outputs
    np.testing.assert_allclose(res.outputs["y1"], ref["y1"], atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(res.outputs["y2"], ref["y2"], atol=1e-13, rtol=1e-13)

    # Explicit epoch invalidation blocks subsequent patches until re-initialized.
    sess.invalidate_epoch()
    assert not sess.epoch_active
    with pytest.raises(EpochInvalidatedError):
        sess.apply_patch(SparsePatch(base_version=1, indices=idx, new_values=vals))

    # Strict analysis input validation.
    with pytest.raises(ValueError, match="both invariant and sparse"):
        analyze_incremental_contraction(
            prog, invariant_inputs=("A1",), sparse_inputs=("A1",)
        )
    with pytest.raises(ValueError, match="absent"):
        analyze_incremental_contraction(
            prog, invariant_inputs=("missing",), sparse_inputs=("x",)
        )
    with pytest.raises(ValueError, match="requested outputs absent"):
        analyze_incremental_contraction(
            prog,
            invariant_inputs=("A1", "A2"),
            sparse_inputs=("x",),
            requested_outputs=("nope",),
        )
    with pytest.raises(TypeError):
        analyze_incremental_contraction(
            prog, invariant_inputs="A1", sparse_inputs=("x",)
        )


def test_native_cpu_jit_charge_only_sparse_speedup(tmp_path: Path) -> None:
    """Verify native CPU JIT incremental charge-only updates outperform full dense replay."""
    # Coverage tracing disproportionately times the Python patch validator
    # while the dense C++ kernel runs untraced. Benchmark both in the same
    # fresh interpreter, outside the pytest worker and its instrumentation.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        inc_elapsed, full_elapsed = pool.submit(_time_charge_updates, tmp_path).result()
    assert inc_elapsed < full_elapsed, (
        f"Expected incremental CPU JIT ({inc_elapsed:.4f}s) to be faster than "
        f"full dense replay ({full_elapsed:.4f}s)"
    )


def _time_charge_updates(tmp_path: Path) -> tuple[float, float]:
    batch, nbf, naux = 1, 64, 128
    npair = nbf * (nbf + 1) // 2  # 2080
    prog = coulomb_program(batch, nbf, naux, packed=True)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    assert plan.update_program is not None

    rng = np.random.default_rng(2027)
    factor = rng.normal(size=(batch, npair, naux))
    density = rng.normal(size=(batch, npair))

    # Compile full dense charge-only program and incremental update program directly.
    full_exe = compile_and_load(
        plan.initial_program,
        backend="cpu",
        weight_feeds={"factor": factor},
        weight_storage_dtype="float64",
        cache_dir=tmp_path,
    )
    with IncrementalContractionSession(
        plan, backend="cpu", cache_dir=tmp_path
    ) as inc_sess:
        try:
            inc_sess.initialize({"factor": factor, "density": density})
            # Prepare both JIT paths in round zero, then alternate their order.
            # Compare medians to reduce sensitivity to scheduling noise.
            inc_times: list[float] = []
            full_times: list[float] = []
            d_cur = density.copy()
            for trial in range(8):
                patches: list[tuple[SparsePatch, np.ndarray]] = []
                for step in range(25):
                    idx, vals, d_cur = _random_packed_update(rng, d_cur, 2)
                    patch = SparsePatch(
                        base_version=inc_sess.version + step,
                        indices=idx,
                        new_values=vals,
                    )
                    patches.append((patch, d_cur.copy()))

                last_inc = last_full = None
                order = ("inc", "full") if trial % 2 else ("full", "inc")
                for path in order:
                    if path == "inc":
                        t0 = time.perf_counter()
                        for patch, _ in patches:
                            last_inc = inc_sess.apply_patch(patch).outputs["charge"]
                        inc_times.append(time.perf_counter() - t0)
                    else:
                        t0 = time.perf_counter()
                        for _, d_full in patches:
                            last_full = full_exe.run({"density": d_full})["charge"]
                        full_times.append(time.perf_counter() - t0)

                assert last_inc is not None and last_full is not None
                np.testing.assert_allclose(last_inc, last_full, atol=1e-12, rtol=1e-12)

            return statistics.median(inc_times[1:]), statistics.median(full_times[1:])
        finally:
            full_exe.close()


def test_frontier_input_name_collisions_same_and_different_spec(
    tmp_path: Path,
) -> None:
    """Hoisted invariant frontier inputs must never collide with existing input names."""
    b_ax = Index("b", IndexSpace("b_col", "batch", 2))
    p_ax = Index("p", IndexSpace("p_col", "pair", 24))
    q_ax = Index("q", IndexSpace("q_col", "auxiliary", 8))

    # Case 1: Same-spec collision where a requested output shares the exact name "factor"
    # with an invariant input AND a downstream node still consumes raw "factor".
    factor = input_tensor("factor", TensorSpec((b_ax, p_ax, q_ax), role="input"))
    density = input_tensor("density", TensorSpec((b_ax, p_ax), role="input"))
    scaled_factor = add(factor, factor)  # invariant frontier: 2 * factor
    charge = einsum("bpq,bp->bq", scaled_factor, density)  # uses 2 * factor
    coulomb = einsum("bpq,bq->bp", factor, charge)  # uses raw 1 * factor!
    prog_same = Program({"factor": scaled_factor, "charge": charge, "coulomb": coulomb})

    plan_same = analyze_incremental_contraction(
        prog_same,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
    )
    assert plan_same.is_incremental
    assert plan_same.update_program is not None
    # Verify hoisted frontier input name is distinct from raw "factor".
    assert plan_same.contractions[0].invariant_feed_name != "factor"

    rng = np.random.default_rng(919)
    arr_f = rng.normal(size=(2, 24, 8))
    arr_d = rng.normal(size=(2, 24))
    for backend in ("interpreter", "cpu"):
        with IncrementalContractionSession(
            plan_same,
            backend=backend,
            cache_dir=tmp_path if backend == "cpu" else None,
        ) as sess:
            sess.initialize({"factor": arr_f, "density": arr_d})
            idx = np.array([2, 9], dtype=np.int64)
            vals = rng.normal(size=(2, 2))
            d_next = arr_d.copy()
            d_next[:, idx] = vals
            res = sess.apply_patch(
                SparsePatch(base_version=0, indices=idx, new_values=vals)
            )
            assert res.diagnostics.mode == "incremental"
            ref = execute(prog_same, {"factor": arr_f, "density": d_next}).outputs
            for out_name in ("factor", "charge", "coulomb"):
                np.testing.assert_allclose(
                    res.outputs[out_name], ref[out_name], atol=1e-13, rtol=1e-13
                )

    # Case 2: Different-spec collision where an input is literally named "__gc_inc_inv_0"
    # (and another requested frontier output has the same name as a different-shape input).
    lit_in = input_tensor("__gc_inc_inv_0", TensorSpec((b_ax, p_ax), role="input"))
    base_w = input_tensor("base_w", TensorSpec((b_ax, p_ax, q_ax), role="input"))
    bias_q = input_tensor("bias_q", TensorSpec((q_ax,), role="input"))
    w_hoist = add(base_w, broadcast(bias_q, (b_ax, p_ax, q_ax), (2,)))
    out_y = einsum("bpq,bp->bq", w_hoist, lit_in)
    # Requested output "bias_q" has shape (B, P, Q) while input "bias_q" has shape (Q,)!
    prog_diff = Program({"bias_q": w_hoist, "out": out_y})

    plan_diff = analyze_incremental_contraction(
        prog_diff,
        invariant_inputs=("base_w", "bias_q"),
        sparse_inputs=("__gc_inc_inv_0",),
    )
    assert plan_diff.is_incremental
    assert plan_diff.contractions[0].invariant_feed_name not in {
        "__gc_inc_inv_0",
        "base_w",
        "bias_q",
    }
    arr_bw = rng.normal(size=(2, 24, 8))
    arr_bq = rng.normal(size=(8,))
    arr_lit = rng.normal(size=(2, 24))
    sess_diff = IncrementalContractionSession(plan_diff)
    sess_diff.initialize(
        {"base_w": arr_bw, "bias_q": arr_bq, "__gc_inc_inv_0": arr_lit}
    )
    idx2 = np.array([0, 5], dtype=np.int64)
    vals2 = rng.normal(size=(2, 2))
    arr_lit2 = arr_lit.copy()
    arr_lit2[:, idx2] = vals2
    res_diff = sess_diff.apply_patch(
        SparsePatch(base_version=0, indices=idx2, new_values=vals2)
    )
    assert res_diff.diagnostics.mode == "incremental"
    ref_diff = execute(
        prog_diff, {"base_w": arr_bw, "bias_q": arr_bq, "__gc_inc_inv_0": arr_lit2}
    ).outputs
    np.testing.assert_allclose(res_diff.outputs["out"], ref_diff["out"], atol=1e-13)
    np.testing.assert_allclose(
        res_diff.outputs["bias_q"], ref_diff["bias_q"], atol=1e-13
    )


def test_cpu_initialize_compiles_once_and_closes_handles_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """First CPU initialize compiles initial_program once and closes handles on failure."""
    import generative_compiler.tensor.native_jit as native_jit_mod

    prog = coulomb_program(1, 8, 12, packed=True)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    rng = np.random.default_rng(101)
    npair = 8 * 9 // 2
    factor = rng.normal(size=(1, npair, 12))
    density = rng.normal(size=(1, npair))

    real_compile = native_jit_mod.compile_and_load
    calls: list[str] = []

    def spy_compile(program: Program, *args: object, **kwargs: object) -> object:
        label = (
            "initial"
            if program.logical_hash == plan.initial_program.logical_hash
            else "update"
        )
        calls.append(label)
        return real_compile(program, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(native_jit_mod, "compile_and_load", spy_compile)
    with IncrementalContractionSession(plan, backend="cpu", cache_dir=tmp_path) as sess:
        sess.initialize({"factor": factor, "density": density})
        assert calls == ["initial", "update"]
        # Re-initializing a fresh epoch reuses initial handle and only rebinds update handle.
        sess.initialize({"factor": factor + 0.25, "density": density})
        assert calls == ["initial", "update", "update"]

    # Failure during update compilation must close the freshly created initial handle.
    closed_handles: list[str] = []

    class _TrackedHandle:
        def __init__(self, inner: object, tag: str) -> None:
            self._inner = inner
            self._tag = tag

        def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            return self._inner.run(feeds)  # type: ignore[attr-defined]

        def close(self) -> None:
            closed_handles.append(self._tag)
            self._inner.close()  # type: ignore[attr-defined]

    def failing_update_compile(
        program: Program, *args: object, **kwargs: object
    ) -> object:
        if program.logical_hash == plan.initial_program.logical_hash:
            return _TrackedHandle(
                real_compile(program, *args, **kwargs),  # type: ignore[arg-type]
                "initial",
            )
        raise RuntimeError("simulated update compilation failure")

    monkeypatch.setattr(native_jit_mod, "compile_and_load", failing_update_compile)
    sess_fail = IncrementalContractionSession(plan, backend="cpu", cache_dir=tmp_path)
    with pytest.raises(RuntimeError, match="simulated update compilation failure"):
        sess_fail.initialize({"factor": factor, "density": density})
    assert closed_handles == ["initial"]
    assert not sess_fail.epoch_active
    assert sess_fail._cpu_init_exe is None
    assert sess_fail._cpu_update_exe is None


def test_make_sparse_patch_nan_detection_atol_and_old_array_shape() -> None:
    """make_sparse_patch must catch NaN transitions, validate atol, and validate old_array shape."""
    prog = coulomb_program(2, 6, 8, packed=True)
    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    npair = 6 * 7 // 2
    old = np.ones((2, npair), dtype=np.float64)

    # Invalid atol values rejected.
    for bad_atol in (-1e-6, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="atol"):
            make_sparse_patch(
                plan,
                base_version=0,
                old_array=old,
                new_array=old,
                atol=bad_atol,  # type: ignore[arg-type]
            )

    # Introducing NaN must NOT be silently dropped as an empty patch!
    new_nan = old.copy()
    new_nan[1, 7] = np.nan
    patch_nan = make_sparse_patch(
        plan, base_version=0, old_array=old, new_array=new_nan
    )
    assert patch_nan.indices.tolist() == [7]
    assert np.isnan(patch_nan.new_values[1, 0])

    # Passing that NaN patch to a check_finite=True session must fail instead of no-op.
    sess = IncrementalContractionSession(plan, check_finite=True)
    sess.initialize({"factor": np.ones((2, npair, 8)), "density": old})
    with pytest.raises(ValueError, match="non-finite"):
        sess.apply_patch(patch_nan)

    # Wrong old_array shape rejected even when explicit indices are supplied.
    with pytest.raises(ValueError, match="old_array shape"):
        make_sparse_patch(
            plan,
            base_version=0,
            old_array=np.ones((2, npair + 1)),
            new_array=old,
            indices=np.array([0], dtype=np.int64),
        )


def test_estimate_cost_validation_and_zero_zero_speedup() -> None:
    """estimate_cost validates inputs uniformly on incremental and non-incremental plans."""
    b_ax = Index("b", IndexSpace("b_ec", "batch", 1))
    p_ax = Index("p", IndexSpace("p_ec", "pair", 10))
    d = input_tensor("d", TensorSpec((b_ax, p_ax), role="input"))

    plan_noninc = analyze_incremental_contraction(
        Program({"out": einsum("bp,bp->b", d, d)}),
        invariant_inputs=(),
        sparse_inputs=("d",),
    )
    assert not plan_noninc.is_incremental

    prog_inc = coulomb_program(1, 6, 8, packed=True)
    plan_inc = analyze_incremental_contraction(
        prog_inc,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )

    for plan, valid_key in ((plan_noninc, "d"), (plan_inc, "density")):
        with pytest.raises(ValueError, match="nonnegative"):
            plan.estimate_cost(-1)
        with pytest.raises(TypeError):
            plan.estimate_cost(True)
        with pytest.raises(TypeError):
            plan.estimate_cost(1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="unknown sparse inputs"):
            plan.estimate_cost({"bogus": 1})
        with pytest.raises(TypeError):
            plan.estimate_cost({valid_key: True})
        with pytest.raises(ValueError, match="nonnegative"):
            plan.estimate_cost({valid_key: -2})

    # Verify 0/0 cost returns speedup 1.0 (not inf/nan).
    zero_cfg = IncrementalCostModelConfig(
        bytes_per_flop_weight=0.0,
        validation_cost_per_entry=0.0,
        fixed_dispatch_overhead=0.0,
    )
    est_noninc = plan_noninc.estimate_cost(0, config=zero_cfg)
    assert est_noninc.estimated_speedup == 1.0


def test_non_incremental_rank0_scalar_and_int64_dtype_validation() -> None:
    """Support rank-0 non-incremental sparse inputs and reject float truncation on int64."""
    # 1. Rank-0 scalar non-incremental sparse input
    x_scalar = input_tensor("x", TensorSpec((), dtype="float64", role="input"))
    prog_scalar = Program({"out": multiply(x_scalar, x_scalar)})
    plan_scalar = analyze_incremental_contraction(
        prog_scalar, invariant_inputs=(), sparse_inputs=("x",)
    )
    assert not plan_scalar.is_incremental

    sess_s = IncrementalContractionSession(plan_scalar)
    sess_s.initialize({"x": np.array(3.0, dtype=np.float64)})
    res_s = sess_s.apply_patch(
        SparsePatch(
            base_version=0,
            indices=np.empty((1, 0), dtype=np.int64),
            new_values=np.array([5.0]),
            old_values=np.array([3.0]),
        )
    )
    assert res_s.diagnostics.mode == "full_replay"
    assert res_s.diagnostics.changed_entries == 1
    np.testing.assert_allclose(res_s.outputs["out"], np.array(25.0))

    # Empty patch on rank-0 scalar -> clean noop
    res_empty = sess_s.apply_patch(
        SparsePatch(
            base_version=1,
            indices=np.empty((0,), dtype=np.int64),
            new_values=np.empty((0,)),
        )
    )
    assert res_empty.diagnostics.mode == "noop"

    # Duplicate coordinate (k=2) on rank-0 scalar rejected atomically
    with pytest.raises(ValueError, match="duplicate"):
        sess_s.apply_patch(
            SparsePatch(
                base_version=2,
                indices=np.empty((2, 0), dtype=np.int64),
                new_values=np.array([1.0, 2.0]),
            )
        )
    assert sess_s.version == 2

    # 2. Non-incremental int64 sparse input must reject floating-point patch values
    from generative_compiler.tensor import runtime_indexed_select

    n_ax = Index("n", IndexSpace("src_i64", "component", 8))
    k_ax = Index("k", IndexSpace("sel_i64", "pair", 3))
    table = input_tensor("table", TensorSpec((n_ax,), dtype="float64", role="input"))
    idx_in = input_tensor("idx", TensorSpec((k_ax,), dtype="int64", role="input"))
    prog_i64 = Program({"picked": runtime_indexed_select(table, ((0, idx_in),), k_ax)})
    plan_i64 = analyze_incremental_contraction(
        prog_i64, invariant_inputs=("table",), sparse_inputs=("idx",)
    )
    assert not plan_i64.is_incremental

    sess_i64 = IncrementalContractionSession(plan_i64)
    tbl = np.arange(8.0)
    sess_i64.initialize({"table": tbl, "idx": np.array([0, 1, 2], dtype=np.int64)})
    # Float new_values must raise TypeError rather than silently truncating 3.9 -> 3!
    with pytest.raises(TypeError, match="integer-typed"):
        sess_i64.apply_patch(
            SparsePatch(
                base_version=0,
                indices=np.array([1], dtype=np.int64),
                new_values=np.array([3.9], dtype=np.float64),
            )
        )
    assert sess_i64.version == 0
    # Valid int64 patch succeeds cleanly.
    res_i64 = sess_i64.apply_patch(
        SparsePatch(
            base_version=0,
            indices=np.array([1], dtype=np.int64),
            new_values=np.array([6], dtype=np.int64),
        )
    )
    np.testing.assert_array_equal(res_i64.outputs["picked"], np.array([0.0, 6.0, 2.0]))


def test_broadcast_effect_records_effectful_rejection() -> None:
    """Downgrading broadcast to OPAQUE records an effectful_operation rejection."""
    b_ax = Index("b", IndexSpace("b_eff", "batch", 2))
    p_ax = Index("p", IndexSpace("p_eff", "component", 16))
    q_ax = Index("q", IndexSpace("q_eff", "matrix", 6))

    weights = input_tensor("weights", TensorSpec((b_ax, p_ax, q_ax), role="input"))
    vec = input_tensor("vec", TensorSpec((b_ax, p_ax), role="input"))
    out = reduce_sum(
        multiply(weights, broadcast(vec, (b_ax, p_ax, q_ax), (0, 1))), (1,)
    )
    prog = Program({"proj": out})

    plan = analyze_incremental_contraction(
        prog,
        invariant_inputs=("weights",),
        sparse_inputs=("vec",),
        effects={"broadcast": EffectKind.OPAQUE},
    )
    assert not plan.is_incremental
    assert any(r.reason == "effectful_operation" for r in plan.rejected_nodes)


def test_native_cpu_jit_crossover_sweep_charge_vs_full(tmp_path: Path) -> None:
    """Sweep update fractions on native CPU JIT for charge-only vs charge+coulomb."""
    batch, nbf, naux = 1, 32, 64
    npair = nbf * (nbf + 1) // 2  # 528
    prog = coulomb_program(batch, nbf, naux, packed=True)

    plan_q = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    plan_qj = analyze_incremental_contraction(
        prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge", "coulomb"),
    )
    cx_q = plan_q.crossover_fraction()
    cx_qj = plan_qj.crossover_fraction()
    assert 0.05 < cx_qj < cx_q < 0.8

    k_low = 2
    k_mid = int(0.5 * (cx_qj + cx_q) * npair)
    k_high = int(0.65 * npair)
    assert k_low < k_mid < k_high

    rng = np.random.default_rng(4242)
    factor = rng.normal(size=(batch, npair, naux))
    d0 = rng.normal(size=(batch, npair))

    with (
        IncrementalContractionSession(plan_q, backend="cpu", cache_dir=tmp_path) as sq,
        IncrementalContractionSession(
            plan_qj, backend="cpu", cache_dir=tmp_path
        ) as sqj,
    ):
        sq.initialize({"factor": factor, "density": d0})
        sqj.initialize({"factor": factor, "density": d0})

        d_cur = d0.copy()
        expected_modes = [
            (k_low, "incremental", "incremental"),
            (k_mid, "incremental", "full_replay"),
            (k_high, "full_replay", "full_replay"),
            (k_low, "incremental", "incremental"),
        ]
        for step, (k, exp_q, exp_qj) in enumerate(expected_modes):
            idx, vals, d_cur = _random_packed_update(rng, d_cur, k)
            patch = SparsePatch(base_version=step, indices=idx, new_values=vals)
            rq = sq.apply_patch(patch)
            rqj = sqj.apply_patch(patch)

            assert rq.diagnostics.mode == exp_q
            assert rqj.diagnostics.mode == exp_qj
            assert rq.diagnostics.backend == "cpu"
            assert rqj.diagnostics.backend == "cpu"

            ref = execute(prog, {"factor": factor, "density": d_cur}).outputs
            np.testing.assert_allclose(rq.outputs["charge"], ref["charge"], atol=1e-12)
            np.testing.assert_allclose(rqj.outputs["charge"], ref["charge"], atol=1e-12)
            np.testing.assert_allclose(
                rqj.outputs["coulomb"], ref["coulomb"], atol=1e-12
            )


def test_native_cpu_jit_fast_path_validation_and_aliasing(tmp_path: Path) -> None:
    """Exercise cached CPU slot views, input validation, and caller output isolation."""
    # Dynamic symbolic CPU program: y[2*N, 3] = x[2*N, 4] @ w[4, 3]
    n_idx = Index("n", IndexSpace("dyn_n", "matrix", 4))
    m_idx = Index("m", IndexSpace("stat_m", "matrix", 4))
    k_idx = Index("k", IndexSpace("stat_k", "matrix", 3))
    x = input_tensor("x", TensorSpec((n_idx, m_idx), "float64", role="input"))
    w = input_tensor("w", TensorSpec((m_idx, k_idx), "float64", role="input"))
    y = einsum("nm,mk->nk", x, w)
    prog = Program({"y": y})

    rng = np.random.default_rng(123)
    w_val = rng.normal(size=(4, 3))
    exe = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: ("N", 2)}},
        symbol_order=("N",),
        weight_feeds={"w": w_val},
        weight_storage_dtype="float64",
        cache_dir=tmp_path,
    )
    try:
        x_val = rng.normal(size=(6, 4))
        out1 = exe.run({"x": x_val})["y"]
        np.testing.assert_allclose(out1, x_val @ w_val, atol=1e-12)
        # Mutating caller output must not corrupt cached slot views.
        out1[...] = -999.0
        out2 = exe.run({"x": np.asfortranarray(x_val)}, sym_extents={"N": 3})["y"]
        np.testing.assert_allclose(out2, x_val @ w_val, atol=1e-12)

        # Zero-sized dynamic extent.
        out_empty = exe.run({"x": np.empty((0, 4), dtype=np.float64)})["y"]
        assert out_empty.shape == (0, 3)

        # Validation error paths on the direct CPU fast path.
        with pytest.raises(KeyError, match="Missing required runtime input"):
            exe.run({})
        with pytest.raises(ValueError, match="rank mismatch"):
            exe.run({"x": np.zeros((6,), dtype=np.float64)})
        with pytest.raises(ValueError, match="static axis 1 mismatch"):
            exe.run({"x": np.zeros((6, 5), dtype=np.float64)})
        with pytest.raises(ValueError, match="not divisible by symbolic factor"):
            exe.run({"x": np.zeros((5, 4), dtype=np.float64)})
        with pytest.raises(ValueError, match="Inconsistent runtime extent"):
            exe.run({"x": np.zeros((6, 4), dtype=np.float64)}, sym_extents={"N": 2})
        exe.prepare((1,))
        with pytest.raises(ValueError, match="non-negative integer"):
            exe.prepare((True,))
    finally:
        exe.close()

    with pytest.raises(RuntimeError, match="closed"):
        exe.run({"x": np.zeros((2, 4), dtype=np.float64)})

    # Single-contract CPU session fast path: caller mutation isolation + fallbacks.
    c_prog = coulomb_program(1, 8, 12, packed=True)
    plan = analyze_incremental_contraction(
        c_prog,
        invariant_inputs=("factor",),
        sparse_inputs=("density",),
        requested_outputs=("charge",),
    )
    npair = 8 * 9 // 2
    factor = rng.normal(size=(1, npair, 12))
    d0 = rng.normal(size=(1, npair))
    with IncrementalContractionSession(
        plan, backend="cpu", rebuild_interval=2, cache_dir=tmp_path
    ) as sess:
        sess.initialize({"factor": factor, "density": d0})
        idx1, vals1, d1 = _random_packed_update(rng, d0, 2)
        res1 = sess.apply_patch(
            SparsePatch(base_version=0, indices=idx1, new_values=vals1)
        )
        assert res1.diagnostics.mode == "incremental"
        # Mutate returned output in place and verify retained state is unaffected.
        res1.outputs["charge"][...] = 0.0
        ref1 = execute(c_prog, {"factor": factor, "density": d1}).outputs["charge"]
        np.testing.assert_allclose(sess.current_outputs()["charge"], ref1, atol=1e-12)

        # Unknown input name must raise without mutating session version.
        with pytest.raises(ValueError, match="unknown sparse input"):
            sess.apply_patch(
                SparsePatch(
                    base_version=1,
                    indices=idx1,
                    new_values=vals1,
                    input_name="wrong",
                )
            )
        assert sess.version == 1

        # Empty patch falls through cleanly to noop.
        res_noop = sess.apply_patch(
            SparsePatch(
                base_version=1,
                indices=np.empty((0,), dtype=np.int64),
                new_values=np.empty((1, 0), dtype=np.float64),
            )
        )
        assert res_noop.diagnostics.mode == "noop"

        # Next non-empty step hits rebuild_interval=2 -> periodic_rebuild.
        idx2, vals2, d2 = _random_packed_update(rng, d1, 2)
        res2 = sess.apply_patch(
            SparsePatch(base_version=2, indices=idx2, new_values=vals2)
        )
        assert res2.diagnostics.mode == "periodic_rebuild"
        ref2 = execute(c_prog, {"factor": factor, "density": d2}).outputs["charge"]
        np.testing.assert_allclose(res2.outputs["charge"], ref2, atol=1e-12)
