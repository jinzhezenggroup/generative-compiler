"""Tests for bounded multi-root contraction e-graph search (Issue #76)."""

from __future__ import annotations

import time
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.common.lowering_selection import select_lowering_binding
from generative_compiler.common.schedule_cache import ScheduleCache, ScheduleCacheKey
from generative_compiler.tensor import (
    CONTRACTION_EGRAPH_SCHEMA,
    ContractionEGraph,
    ContractionSearchBudget,
    ContractionSearchPolicy,
    Index,
    IndexSpace,
    MathOptimizationPolicy,
    Node,
    PrecisionDirective,
    Program,
    TensorSpec,
    add,
    contraction_search_cache_identity,
    einsum,
    enumerate_shared_contraction_dags,
    execute,
    input_tensor,
    linearize,
    lower_precision,
    optimize,
    reduce_sum,
    search_shared_contraction_dags,
    stop_gradient,
    transpose,
    transpose_program,
    where,
)
from generative_compiler.tensor.contraction_egraph import (
    _ContractionENode,
    _EClassMeta,
    _LeafENode,
)
from generative_compiler.tensor.native_jit import compile_and_load
from test_joint_lowering import (
    COMPILATION,
    LIBRARY,
    TARGET,
    _cost,
    _offer,
    _request,
)

if TYPE_CHECKING:
    from pathlib import Path


def _make_matrix(
    name: str,
    rows: IndexSpace,
    cols: IndexSpace,
    r_lbl: str,
    c_lbl: str,
    *,
    dtype: str = "float32",
    differentiable: bool = True,
) -> Node:
    return input_tensor(
        name,
        TensorSpec(
            (Index(r_lbl, rows), Index(c_lbl, cols)),
            dtype=dtype,
            role="input",
            differentiable=differentiable,
        ),
    )


def _build_two_root_chain(
    *,
    m: int = 128,
    n: int = 96,
    dtype: str = "float32",
    pre_parenthesized_right: bool = False,
) -> Program:
    """Build Y_0 = A B C_0, Y_1 = A B C_1 with A,B: (m,m) and C_t: (m,n)."""
    s_m = IndexSpace("m", "matrix", m)
    s_n = IndexSpace("n", "matrix", n)
    a = _make_matrix("A", s_m, s_m, "i", "k", dtype=dtype)
    b = _make_matrix("B", s_m, s_m, "k", "l", dtype=dtype)
    c0 = _make_matrix("C0", s_m, s_n, "l", "j", dtype=dtype)
    c1 = _make_matrix("C1", s_m, s_n, "l", "j", dtype=dtype)
    if pre_parenthesized_right:
        bc0 = einsum("kl,lj->kj", b, c0)
        bc1 = einsum("kl,lj->kj", b, c1)
        y0 = einsum("ik,kj->ij", a, bc0)
        y1 = einsum("ik,kj->ij", a, bc1)
    else:
        y0 = einsum("ik,kl,lj->ij", a, b, c0)
        y1 = einsum("ik,kl,lj->ij", a, b, c1)
    return Program({"Y0": y0, "Y1": y1})


@pytest.mark.parametrize("pre_parenthesized_right", [False, True])
def test_two_root_shared_ab_beats_local_planner(
    pre_parenthesized_right: bool,
) -> None:
    """Two-root Y_t = A B C_t (128x128, 128x96 FP32): shared AB saves 16.7% MACs."""
    prog = _build_two_root_chain(
        m=128, n=96, dtype="float32", pre_parenthesized_right=pre_parenthesized_right
    )

    # 1. Strict defaults leave incumbent completely untouched.
    strict_opt = optimize(prog)
    assert strict_opt.logical_hash == prog.logical_hash
    assert "contraction_egraph" not in strict_opt.provenance

    strict_search = search_shared_contraction_dags(prog)
    assert strict_search.report.changed is False
    assert strict_search.program.logical_hash == prog.logical_hash
    assert "allow_fp_reassociation is False" in (
        strict_search.report.fallback_reason or ""
    )

    # 2. Local planner independently chooses A (B C_t) = 4 binary einsums, 6,291,456 MACs.
    local_opt = optimize(prog, reassociate_contractions=True)
    local_einsums = [n for n in local_opt.live_nodes if n.op == "einsum"]
    assert len(local_einsums) == 4
    local_cost = search_shared_contraction_dags(local_opt).report.cost_before
    assert local_cost.macs == 6_291_456
    assert local_cost.peak_scratch_bytes == 48 * 1024

    # 3. Opt-in shared DAG search selects shared AB: 3 binary einsums, 5,242,880 MACs (-16.7%).
    res = search_shared_contraction_dags(prog, allow_fp_reassociation=True)
    assert res.report.changed is True
    assert res.report.cost_after.binary_einsum_count == 3
    assert res.report.cost_after.einsum_count == 3
    assert res.report.cost_after.shared_intermediates == 1
    assert res.report.cost_after.macs == 5_242_880
    assert res.report.cost_after.peak_scratch_bytes == 64 * 1024
    # Schedule estimator ran on the shortlist.
    assert res.report.cost_after.schedule_estimator_status == "ok"
    assert res.report.cost_after.estimated_registers_per_thread is not None
    assert res.report.cost_after.estimated_traffic_bytes is not None

    # Same result via optimize(..., search_shared_contractions=True).
    opt_shared = optimize(prog, search_shared_contractions=True)
    assert sum(n.op == "einsum" for n in opt_shared.live_nodes) == 3
    prov = opt_shared.provenance["contraction_egraph"]
    assert prov["schema"] == CONTRACTION_EGRAPH_SCHEMA
    assert prov["changed"] is True
    assert prov["cost_after"]["macs"] == 5_242_880

    # Numerical parity against incumbent (FP32).
    rng = np.random.default_rng(7601)
    feeds = {
        "A": rng.normal(scale=0.1, size=(128, 128)).astype(np.float32),
        "B": rng.normal(scale=0.1, size=(128, 128)).astype(np.float32),
        "C0": rng.normal(scale=0.1, size=(128, 96)).astype(np.float32),
        "C1": rng.normal(scale=0.1, size=(128, 96)).astype(np.float32),
    }
    expected = execute(prog, feeds).outputs
    actual = execute(opt_shared, feeds).outputs
    for key in ("Y0", "Y1"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-5, atol=1e-5)


def test_single_root_projection_selects_right_association() -> None:
    """When projected to one root Y0, sharing vanishes and A (B C0) wins (3,145,728 MACs)."""
    prog = _build_two_root_chain(m=128, n=96, dtype="float32")
    res = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        requested_outputs=("Y0",),
    )
    assert res.report.changed is True
    assert tuple(res.program.outputs) == ("Y0",)
    assert res.report.cost_after.einsum_count == 2
    assert res.report.cost_after.binary_einsum_count == 2
    assert res.report.cost_after.macs == 3_145_728
    assert res.report.cost_after.peak_scratch_bytes == 48 * 1024

    # Also via optimize(..., requested_outputs=("Y0",), search_shared_contractions=True).
    opt_one = optimize(
        prog,
        requested_outputs=("Y0",),
        search_shared_contractions=True,
    )
    assert opt_one.provenance["contraction_egraph"]["cost_after"]["macs"] == 3_145_728


def test_tight_scratch_limit_rejects_shared_ab_and_selects_a_bc() -> None:
    """With max_scratch_bytes=56 KiB (between 48 KiB and 64 KiB), AB is rejected."""
    prog = _build_two_root_chain(m=128, n=96, dtype="float32")
    limit = 56 * 1024  # 57,344 bytes: > 48 KiB (BC_t) and < 64 KiB (AB)
    res = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        max_scratch_bytes=limit,
    )
    assert res.report.changed is True
    assert res.report.cost_after.feasible is True
    assert res.report.cost_after.peak_scratch_bytes == 48 * 1024
    assert res.report.cost_after.peak_scratch_bytes <= limit
    assert res.report.cost_after.binary_einsum_count == 4
    assert res.report.cost_after.macs == 6_291_456

    # Verify the 64 KiB shared-AB candidate (left_assoc) was explicitly rejected
    # with a max_scratch_bytes reason.
    scratch_rejections = [
        cand
        for cand in res.report.rejected_candidates
        if any("max_scratch_bytes" in r for r in cand.rejection_reasons)
    ]
    assert scratch_rejections, "expected 64 KiB shared-AB candidate to be rejected"
    assert any(c.cost.peak_scratch_bytes == 64 * 1024 for c in scratch_rejections)

    # Impossible scratch limit on a binary incumbent deterministically falls back
    # to incumbent with an explicit fallback_reason.
    bin_prog = _build_two_root_chain(
        m=128, n=96, dtype="float32", pre_parenthesized_right=True
    )
    impossible = search_shared_contraction_dags(
        bin_prog,
        allow_fp_reassociation=True,
        max_scratch_bytes=1024,
    )
    assert impossible.report.changed is False
    assert impossible.program.logical_hash == bin_prog.logical_hash
    assert impossible.report.fallback_reason is not None


def test_exhaustive_oracle_agreement_work_and_memory() -> None:
    """Verify e-graph matches the independent exhaustive oracle on work and scratch limits."""
    # Case A: 2-root asymmetric shapes (3 operands each -> 3^2 = 9 combos).
    prog_2 = _build_two_root_chain(m=16, n=12, dtype="float32")
    eg_work = search_shared_contraction_dags(prog_2, allow_fp_reassociation=True)
    or_work = enumerate_shared_contraction_dags(prog_2, allow_fp_reassociation=True)
    assert eg_work.report.cost_after.macs == or_work.report.cost_after.macs
    assert (
        eg_work.report.cost_after.peak_scratch_bytes
        == or_work.report.cost_after.peak_scratch_bytes
    )

    # Tight memory cap between BC (16*12*4 = 768 B) and AB (16*16*4 = 1024 B).
    eg_mem = search_shared_contraction_dags(
        prog_2, allow_fp_reassociation=True, max_scratch_bytes=896
    )
    or_mem = enumerate_shared_contraction_dags(
        prog_2, allow_fp_reassociation=True, max_scratch_bytes=896
    )
    assert eg_mem.report.cost_after.macs == or_mem.report.cost_after.macs
    assert (
        eg_mem.report.cost_after.peak_scratch_bytes
        == or_mem.report.cost_after.peak_scratch_bytes
        == 768
    )

    # Case B: 3-root multi-output graph (3^3 = 27 combos) where 2 roots share AB
    # and a 3rd root shares BC0 (non-trivial global trade-off).
    s8 = IndexSpace("d8", "matrix", 8)
    s6 = IndexSpace("d6", "matrix", 6)
    s5 = IndexSpace("d5", "matrix", 5)
    a = _make_matrix("A", s8, s8, "i", "k", dtype="float64")
    b = _make_matrix("B", s8, s8, "k", "l", dtype="float64")
    c0 = _make_matrix("C0", s8, s6, "l", "j", dtype="float64")
    c1 = _make_matrix("C1", s8, s6, "l", "j", dtype="float64")
    d = _make_matrix("D", s5, s8, "p", "k", dtype="float64")
    prog_3 = Program(
        {
            "Y0": einsum("ik,kl,lj->ij", a, b, c0),
            "Y1": einsum("ik,kl,lj->ij", a, b, c1),
            "Y2": einsum("pk,kl,lj->pj", d, b, c0),
        }
    )
    eg_3 = search_shared_contraction_dags(prog_3, allow_fp_reassociation=True)
    or_3 = enumerate_shared_contraction_dags(prog_3, allow_fp_reassociation=True)
    assert eg_3.report.cost_after.macs == or_3.report.cost_after.macs
    assert (
        eg_3.report.cost_after.peak_scratch_bytes
        == or_3.report.cost_after.peak_scratch_bytes
    )
    # Oracle enumerates all 27 combinations (+ incumbent = 28), while e-graph
    # explores a compact shortlisted set.
    assert or_3.report.total_candidates_explored == 28
    assert eg_3.report.total_candidates_explored < or_3.report.total_candidates_explored

    # Case C: 4-operand chain across 2 roots (15 * 15 = 225 combos).
    s4 = IndexSpace("d4", "matrix", 4)
    s7 = IndexSpace("d7", "matrix", 7)
    w = _make_matrix("W", s7, s7, "a", "b", dtype="float64")
    x = _make_matrix("X", s7, s7, "b", "c", dtype="float64")
    z0 = _make_matrix("Z0", s7, s4, "c", "d", dtype="float64")
    z1 = _make_matrix("Z1", s7, s4, "c", "d", dtype="float64")
    u = _make_matrix("U", s4, s4, "d", "e", dtype="float64")
    prog_4 = Program(
        {
            "R0": einsum("ab,bc,cd,de->ae", w, x, z0, u),
            "R1": einsum("ab,bc,cd,de->ae", w, x, z1, u),
        }
    )
    eg_4 = search_shared_contraction_dags(prog_4, allow_fp_reassociation=True)
    or_4 = enumerate_shared_contraction_dags(prog_4, allow_fp_reassociation=True)
    assert eg_4.report.cost_after.macs == or_4.report.cost_after.macs
    assert or_4.report.total_candidates_explored == 226
    assert eg_4.report.total_candidates_explored < 30

    rng = np.random.default_rng(7604)
    feeds_4 = {
        "W": rng.normal(size=(7, 7)),
        "X": rng.normal(size=(7, 7)),
        "Z0": rng.normal(size=(7, 4)),
        "Z1": rng.normal(size=(7, 4)),
        "U": rng.normal(size=(4, 4)),
    }
    ref_4 = execute(prog_4, feeds_4).outputs
    got_4 = execute(eg_4.program, feeds_4).outputs
    for key in ("R0", "R1"):
        np.testing.assert_allclose(got_4[key], ref_4[key], rtol=1e-12, atol=1e-12)


def test_duplication_lowers_peak_scratch_under_tight_memory() -> None:
    """Duplicating a small shared intermediate breaks long lifetimes to fit memory."""
    # Construct two roots sharing T = A @ B (8x8 = 256 B) with inner dim K=96:
    # - Reassociating to B @ E_t gives 96x4 = 1536 B > 1280 B (infeasible).
    # - Sharing T keeps T (256 B) live across S0 (128 B) + Big0 (1024 B) = 1408 B > 1280 B.
    # - Duplicating T per root lets T_0 die at S0 before Big0 is born -> 1152 B <= 1280 B!
    s4 = IndexSpace("s4", "matrix", 4)
    s8 = IndexSpace("s8", "matrix", 8)
    s32 = IndexSpace("s32", "matrix", 32)
    s96 = IndexSpace("s96", "matrix", 96)
    a = _make_matrix("A", s8, s96, "i", "k", dtype="float32")
    b = _make_matrix("B", s96, s8, "k", "j", dtype="float32")
    e0 = _make_matrix("E0", s8, s4, "j", "r", dtype="float32")
    e1 = _make_matrix("E1", s8, s4, "j", "r", dtype="float32")
    f0 = _make_matrix("F0", s4, s32, "r", "p", dtype="float32")
    f1 = _make_matrix("F1", s4, s32, "r", "p", dtype="float32")

    t = einsum("ik,kj->ij", a, b)  # 8x8x4 = 256 B
    s0 = stop_gradient(einsum("ij,jr->ir", t, e0))  # 8x4x4 = 128 B
    big0 = einsum("ir,rp->ip", s0, f0)  # 8x32x4 = 1024 B
    y0 = reduce_sum(big0, (1,))
    s1 = stop_gradient(einsum("ij,jr->ir", t, e1))  # 128 B
    big1 = einsum("ir,rp->ip", s1, f1)  # 1024 B
    y1 = reduce_sum(big1, (1,))
    prog = Program({"Y0": y0, "Y1": y1})

    # Shared T has peak 1408 B > 1280 B; duplicated T has peak 1152 B <= 1280 B.
    no_dup = search_shared_contraction_dags(
        prog,
        policy=ContractionSearchPolicy.enabled(
            max_scratch_bytes=1280,
            allow_duplication=False,
        ),
    )
    assert no_dup.report.cost_before.peak_scratch_bytes == 1408
    assert no_dup.report.changed is False

    with_dup = search_shared_contraction_dags(
        prog,
        policy=ContractionSearchPolicy.enabled(
            max_scratch_bytes=1280,
            allow_duplication=True,
        ),
    )
    assert with_dup.report.changed is True
    assert with_dup.report.cost_after.feasible is True
    assert with_dup.report.cost_after.duplicated_intermediates >= 1
    assert with_dup.report.cost_after.peak_scratch_bytes == 1152

    # Verify numerical equivalence of duplicated program!
    rng = np.random.default_rng(7605)
    feeds = {
        "A": rng.normal(scale=0.1, size=(8, 96)).astype(np.float32),
        "B": rng.normal(scale=0.1, size=(96, 8)).astype(np.float32),
        "E0": rng.normal(scale=0.1, size=(8, 4)).astype(np.float32),
        "E1": rng.normal(scale=0.1, size=(8, 4)).astype(np.float32),
        "F0": rng.normal(scale=0.1, size=(4, 32)).astype(np.float32),
        "F1": rng.normal(scale=0.1, size=(4, 32)).astype(np.float32),
    }
    ref = execute(prog, feeds).outputs
    got = execute(with_dup.program, feeds).outputs
    for key in ("Y0", "Y1"):
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_primal_vjp_and_jvp_parity_and_shared_reuse(dtype: str) -> None:
    """Generated primal + VJP and JVP contraction graphs preserve exact derivatives and share AB."""
    m, n = 24, 18
    primal = _build_two_root_chain(m=m, n=n, dtype=dtype)

    # 1. Primal + VJP combined graph (demand-driven reverse AD + primal outputs).
    vjp_bundle = transpose_program(primal, ("Y0", "Y1"))
    vjp_prog = Program({**primal.outputs, **vjp_bundle.program.outputs})

    local_vjp = optimize(vjp_prog, reassociate_contractions=True)
    shared_vjp_res = search_shared_contraction_dags(
        vjp_prog, allow_fp_reassociation=True
    )
    shared_vjp = optimize(vjp_prog, search_shared_contractions=True)

    local_cost = search_shared_contraction_dags(local_vjp).report.cost_before
    shared_cost = shared_vjp_res.report.cost_after
    # Joint e-graph shares AB across primal (Y0, Y1) and VJP (bar_C0, bar_C1),
    # strictly reducing MACs relative to local reassociate_contractions=True.
    assert shared_cost.macs < local_cost.macs
    assert shared_cost.shared_intermediates >= 1

    # 2. Primal + JVP combined graph (forward AD + primal outputs).
    jvp_bundle = linearize(primal, ("A", "B", "C0", "C1"))
    jvp_prog = Program({**primal.outputs, **jvp_bundle.program.outputs})
    shared_jvp = optimize(jvp_prog, search_shared_contractions=True)

    rng = np.random.default_rng(7606 if dtype == "float64" else 7607)
    np_dtype = np.float64 if dtype == "float64" else np.float32
    base_feeds = {
        "A": rng.normal(scale=0.2, size=(m, m)).astype(np_dtype),
        "B": rng.normal(scale=0.2, size=(m, m)).astype(np_dtype),
        "C0": rng.normal(scale=0.2, size=(m, n)).astype(np_dtype),
        "C1": rng.normal(scale=0.2, size=(m, n)).astype(np_dtype),
    }
    vjp_feeds = {
        **base_feeds,
        "bar_Y0": rng.normal(scale=0.2, size=(m, n)).astype(np_dtype),
        "bar_Y1": rng.normal(scale=0.2, size=(m, n)).astype(np_dtype),
    }
    jvp_feeds = {
        **base_feeds,
        "d_A": rng.normal(scale=0.2, size=(m, m)).astype(np_dtype),
        "d_B": rng.normal(scale=0.2, size=(m, m)).astype(np_dtype),
        "d_C0": rng.normal(scale=0.2, size=(m, n)).astype(np_dtype),
        "d_C1": rng.normal(scale=0.2, size=(m, n)).astype(np_dtype),
    }

    rtol = 1e-12 if dtype == "float64" else 1e-5
    atol = 1e-12 if dtype == "float64" else 1e-5

    ref_vjp = execute(vjp_prog, vjp_feeds).outputs
    got_vjp = execute(shared_vjp, vjp_feeds).outputs
    for key in ref_vjp:
        np.testing.assert_allclose(got_vjp[key], ref_vjp[key], rtol=rtol, atol=atol)

    ref_jvp = execute(jvp_prog, jvp_feeds).outputs
    got_jvp = execute(shared_jvp, jvp_feeds).outputs
    for key in ref_jvp:
        np.testing.assert_allclose(got_jvp[key], ref_jvp[key], rtol=rtol, atol=atol)


def test_ad_boundaries_rational_coeffs_transpose_and_precision_contracts() -> None:
    """Verify stop_gradient, where, rational coefficients, transposes, and precision contracts."""
    s = IndexSpace("n", "matrix", 8)
    s_small = IndexSpace("m", "matrix", 6)
    a = _make_matrix("A", s, s, "i", "k", dtype="float64")
    b = _make_matrix("B", s, s, "k", "l", dtype="float64")
    c0 = _make_matrix("C0", s, s_small, "l", "j", dtype="float64")
    c1 = _make_matrix("C1", s, s_small, "l", "j", dtype="float64")

    # 1. stop_gradient boundary must NEVER be crossed by reassociation.
    ab_blocked = stop_gradient(einsum("ik,kl->il", a, b))
    y_sg = einsum("il,lj->ij", ab_blocked, c0)
    sg_prog = Program({"Y": y_sg})
    sg_res = search_shared_contraction_dags(sg_prog, allow_fp_reassociation=True)
    # Must still contain stop_gradient and produce zero gradient wrt A and B.
    assert any(n.op == "stop_gradient" for n in sg_res.program.live_nodes)
    vjp_sg = transpose_program(sg_res.program, ("Y",)).program
    rng = np.random.default_rng(7608)
    sg_feeds = {
        "A": rng.normal(size=(8, 8)),
        "B": rng.normal(size=(8, 8)),
        "C0": rng.normal(size=(8, 6)),
        "bar_Y": rng.normal(size=(8, 6)),
    }
    sg_out = execute(vjp_sg, sg_feeds).outputs
    np.testing.assert_array_equal(sg_out["bar_A"], np.zeros((8, 8)))
    np.testing.assert_array_equal(sg_out["bar_B"], np.zeros((8, 8)))

    # 2. where boundary stays opaque.
    g_s = IndexSpace("_array_extent_8", "matrix", 8)
    g_n = IndexSpace("_array_extent_6", "matrix", 6)
    ga = input_tensor(
        "GA", TensorSpec((Index("i", g_s), Index("k", g_s)), role="input")
    )
    gb = input_tensor(
        "GB", TensorSpec((Index("k", g_s), Index("l", g_s)), role="input")
    )
    gc = input_tensor(
        "GC", TensorSpec((Index("l", g_s), Index("j", g_n)), role="input")
    )
    cond = input_tensor(
        "COND",
        TensorSpec((Index("i", g_s), Index("l", g_s)), dtype="bool", role="input"),
    )
    gab = einsum("ik,kl->il", ga, gb)
    gated = where(cond, gab, ga)
    where_prog = Program({"W": einsum("il,lj->ij", gated, gc)})
    where_res = search_shared_contraction_dags(where_prog, allow_fp_reassociation=True)
    assert any(n.op == "where" for n in where_res.program.live_nodes)

    # 3. Rational coefficients + transposed operand sharing across roots.
    # Root 0: (2/3) * (A @ B @ C0)
    # Root 1: (-5/7) * (transpose(A @ B) contracted with C1^T)
    y_rat0 = einsum("ik,kl,lj->ij", a, b, c0, coefficient=Fraction(2, 3))
    ab_t = transpose(einsum("ik,kl->il", a, b), (1, 0))
    y_rat1 = einsum("li,lj->ij", ab_t, c1, coefficient=Fraction(-5, 7))
    rat_prog = Program({"R0": y_rat0, "R1": y_rat1})
    rat_res = search_shared_contraction_dags(rat_prog, allow_fp_reassociation=True)
    assert rat_res.report.changed is True
    assert rat_res.report.cost_after.einsum_count == 3
    assert rat_res.report.cost_after.shared_intermediates == 1
    rat_feeds = {
        "A": rng.normal(size=(8, 8)),
        "B": rng.normal(size=(8, 8)),
        "C0": rng.normal(size=(8, 6)),
        "C1": rng.normal(size=(8, 6)),
    }
    ref_rat = execute(rat_prog, rat_feeds).outputs
    got_rat = execute(rat_res.program, rat_feeds).outputs
    for key in ("R0", "R1"):
        np.testing.assert_allclose(got_rat[key], ref_rat[key], rtol=1e-12, atol=1e-12)

    # 4. Explicit precision_execution contract prevents unsafe rewriting of bound nodes.
    base_prog = _build_two_root_chain(m=8, n=6, dtype="float64")
    names = base_prog.debug_names
    directives = {
        names[node]: PrecisionDirective(
            storage_dtype="float32",
            compute_dtype="float32",
            accumulation_dtype="float64",
            qualification="unit-test-q1",
        )
        for node in base_prog.live_nodes
        if node.op == "einsum"
    }
    prec_prog = lower_precision(base_prog, directives)
    prec_res = search_shared_contraction_dags(prec_prog, allow_fp_reassociation=True)
    assert prec_res.report.changed is False
    assert prec_res.program.logical_hash == prec_prog.logical_hash


def test_budget_exhaustion_provenance_and_cache_identity() -> None:
    """Budget caps deterministically return a valid fallback; cache keys distinguish configs."""
    prog = _build_two_root_chain(m=16, n=12, dtype="float32")

    # 1. Tiny region node cap -> deterministic incumbent fallback.
    tiny_region = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        budget=ContractionSearchBudget(max_region_nodes=1),
    )
    assert tiny_region.report.changed is False
    assert tiny_region.report.egraph_stats.budget_exhausted is True
    assert (
        tiny_region.report.egraph_stats.budget_reason
        == "max_region_nodes budget exceeded"
    )

    # 2. Tiny e-class / rewrite cap -> never hangs or crashes, deterministic output.
    tiny_eg = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        budget=ContractionSearchBudget(
            max_eclasses=8, max_rewrites=1, max_iterations=2
        ),
    )
    assert tiny_eg.report.egraph_stats.budget_exhausted is True
    assert tiny_eg.report.egraph_stats.budget_reason is not None
    # Verify numerical validity even after budget exhaustion!
    rng = np.random.default_rng(7609)
    feeds = {
        "A": rng.normal(size=(16, 16)).astype(np.float32),
        "B": rng.normal(size=(16, 16)).astype(np.float32),
        "C0": rng.normal(size=(16, 12)).astype(np.float32),
        "C1": rng.normal(size=(16, 12)).astype(np.float32),
    }
    ref = execute(prog, feeds).outputs
    got = execute(tiny_eg.program, feeds).outputs
    for key in ("Y0", "Y1"):
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-5, atol=1e-5)

    # 3. Provenance completeness check.
    full = search_shared_contraction_dags(prog, allow_fp_reassociation=True)
    payload = full.program.provenance["contraction_egraph"]
    assert payload["schema"] == CONTRACTION_EGRAPH_SCHEMA
    assert payload["selected_candidate"]
    assert payload["applied_rewrites"]
    assert payload["candidates"]
    assert payload["rejected_candidates"]
    assert payload["egraph_stats"]["eclasses"] > 0
    assert payload["egraph_stats"]["enodes"] > 0
    assert payload["egraph_stats"]["rewrites_applied"] > 0

    # 4. Cache identity distinguishes policy, extents, target, scratch limits, and outputs.
    p_off = ContractionSearchPolicy.disabled()
    p_on = ContractionSearchPolicy.enabled()
    p_mem = ContractionSearchPolicy.enabled(max_scratch_bytes=56 * 1024)

    id_off = contraction_search_cache_identity(
        p_off, bound_extents={"m": 128, "n": 96}, target="cpu"
    )
    id_on_cpu = contraction_search_cache_identity(
        p_on, bound_extents={"m": 128, "n": 96}, target="cpu"
    )
    id_on_sm80 = contraction_search_cache_identity(
        p_on, bound_extents={"m": 128, "n": 96}, target=cuda_target_info("sm_80")
    )
    id_on_sm120 = contraction_search_cache_identity(
        p_on, bound_extents={"m": 128, "n": 96}, target=cuda_target_info("sm_120")
    )
    id_on_diff_shape = contraction_search_cache_identity(
        p_on, bound_extents={"m": 64, "n": 96}, target="cpu"
    )
    id_mem = contraction_search_cache_identity(
        p_mem, bound_extents={"m": 128, "n": 96}, target="cpu"
    )
    id_one_root = contraction_search_cache_identity(
        p_on, bound_extents={"m": 128, "n": 96}, target="cpu", requested_outputs=("Y0",)
    )

    all_ids = {
        id_off,
        id_on_cpu,
        id_on_sm80,
        id_on_sm120,
        id_on_diff_shape,
        id_mem,
        id_one_root,
    }
    assert len(all_ids) == 7

    # ScheduleCacheKey incorporates contraction_policy_identity cleanly.
    k1 = ScheduleCacheKey(
        scientific_hash="a" * 64,
        semantic_identity="b" * 64,
        backend="cpu",
        target_identity="c" * 64,
        shape_bucket="default",
        expected_replays=1,
        precision_signature="d" * 64,
        provider_versions=(),
        contraction_policy_identity=id_on_cpu,
    )
    k2 = ScheduleCacheKey(
        scientific_hash="a" * 64,
        semantic_identity="b" * 64,
        backend="cpu",
        target_identity="c" * 64,
        shape_bucket="default",
        expected_replays=1,
        precision_signature="d" * 64,
        provider_versions=(),
        contraction_policy_identity=id_mem,
    )
    assert k1.digest != k2.digest


def test_native_cpu_jit_primal_vjp_parity_and_metrics(tmp_path: object) -> None:
    """Native CPU JIT execution on a contraction-heavy primal+VJP graph matches reference and beats local reassociation."""
    m, n = 64, 48
    s_m = IndexSpace("m", "matrix", m)
    s_n = IndexSpace("n", "matrix", n)
    a = _make_matrix("A", s_m, s_m, "i", "k", dtype="float32")
    b = _make_matrix("B", s_m, s_m, "k", "l", dtype="float32")
    c0 = _make_matrix("C0", s_m, s_n, "l", "j", dtype="float32")
    c1 = _make_matrix("C1", s_m, s_n, "l", "j", dtype="float32")
    c2 = _make_matrix("C2", s_m, s_n, "l", "j", dtype="float32")
    primal = Program(
        {
            "Y0": einsum("ik,kl,lj->ij", a, b, c0),
            "Y1": einsum("ik,kl,lj->ij", a, b, c1),
            "Y2": einsum("ik,kl,lj->ij", a, b, c2),
        }
    )
    # Combined primal + VJP (all 3 outputs + gradients wrt C0, C1, C2, A, B).
    vjp_bundle = transpose_program(primal, ("Y0", "Y1", "Y2"))
    vjp_prog = Program({**primal.outputs, **vjp_bundle.program.outputs})

    t0 = time.perf_counter()
    local_opt = optimize(vjp_prog, reassociate_contractions=True)
    local_opt_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    shared_opt = optimize(vjp_prog, search_shared_contractions=True)
    shared_opt_s = time.perf_counter() - t1

    local_cost = search_shared_contraction_dags(local_opt).report.cost_before
    shared_cost = shared_opt.provenance["contraction_egraph"]["cost_after"]
    assert shared_cost["macs"] < local_cost.macs
    assert shared_opt_s < 5.0

    # Compile and execute BOTH on native CPU JIT.
    local_jit = compile_and_load(local_opt, backend="cpu", cache_dir=str(tmp_path))
    shared_jit = compile_and_load(shared_opt, backend="cpu", cache_dir=str(tmp_path))

    rng = np.random.default_rng(7610)
    feeds = {
        "A": rng.normal(scale=0.1, size=(m, m)).astype(np.float32),
        "B": rng.normal(scale=0.1, size=(m, m)).astype(np.float32),
        "C0": rng.normal(scale=0.1, size=(m, n)).astype(np.float32),
        "C1": rng.normal(scale=0.1, size=(m, n)).astype(np.float32),
        "C2": rng.normal(scale=0.1, size=(m, n)).astype(np.float32),
        "bar_Y0": rng.normal(scale=0.1, size=(m, n)).astype(np.float32),
        "bar_Y1": rng.normal(scale=0.1, size=(m, n)).astype(np.float32),
        "bar_Y2": rng.normal(scale=0.1, size=(m, n)).astype(np.float32),
    }

    ref_out = execute(vjp_prog, feeds).outputs
    try:
        local_out = local_jit.run(feeds)
        shared_out = shared_jit.run(feeds)

        for key in ref_out:
            np.testing.assert_allclose(
                local_out[key], ref_out[key], rtol=1e-4, atol=1e-4
            )
            np.testing.assert_allclose(
                shared_out[key], ref_out[key], rtol=1e-4, atol=1e-4
            )

        # Timed native CPU runs (sanity check that execution completes quickly).
        t_loc = time.perf_counter()
        for _ in range(5):
            local_jit.run(feeds)
        loc_exec_s = (time.perf_counter() - t_loc) / 5.0

        t_shr = time.perf_counter()
        for _ in range(5):
            shared_jit.run(feeds)
        shr_exec_s = (time.perf_counter() - t_shr) / 5.0

        assert loc_exec_s > 0.0 and shr_exec_s > 0.0
        assert local_opt_s >= 0.0
    finally:
        local_jit.close()
        shared_jit.close()


def test_input_validation_errors() -> None:
    """Reject invalid flags, policy types, budgets, and requested outputs cleanly."""
    prog = _build_two_root_chain(m=4, n=4, dtype="float32")
    with pytest.raises(TypeError, match="search_shared_contractions"):
        optimize(prog, search_shared_contractions="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="contraction_search_policy"):
        optimize(prog, search_shared_contractions=True, contraction_search_policy="bad")
    with pytest.raises(ValueError, match="positive int"):
        ContractionSearchBudget(max_eclasses=0)
    with pytest.raises(ValueError, match="nonnegative int"):
        ContractionSearchPolicy(allow_fp_reassociation=True, max_scratch_bytes=-1)
    with pytest.raises(ValueError, match="unknown requested outputs"):
        search_shared_contraction_dags(
            prog, allow_fp_reassociation=True, requested_outputs=("NOPE",)
        )
    # Also ensure non-contraction programs pass through cleanly.
    s = IndexSpace("s", "matrix", 4)
    x = _make_matrix("X", s, s, "i", "j", dtype="float64")
    y = add(x, x)
    pure_add = Program({"Z": y})
    res = search_shared_contraction_dags(pure_add, allow_fp_reassociation=True)
    assert res.report.changed is False
    assert res.program.logical_hash == pure_add.logical_hash


# ---------------------------------------------------------------------------
# Adversarial Regression Tests (Findings 1-10)
# ---------------------------------------------------------------------------


def test_precision_bound_double_transpose_preserves_eclass_domain() -> None:
    """Finding 1: identity transpose collapse must not merge incompatible precision contracts."""
    s = IndexSpace("n", "matrix", 6)
    a = _make_matrix("A", s, s, "i", "k", dtype="float64")
    b = _make_matrix("B", s, s, "k", "l", dtype="float64")
    c = _make_matrix("C", s, s, "l", "j", dtype="float64")

    x = einsum("ik,kl->il", a, b)
    t1 = transpose(x, (1, 0))
    t2 = transpose(t1, (1, 0))
    y = einsum("il,lj->ij", t2, c)
    base = Program({"Y": y})

    # Attach an explicit mixed-accumulation precision directive ONLY to X.
    names = base.debug_names
    directives = {
        names[x]: PrecisionDirective(
            storage_dtype="float32",
            compute_dtype="float32",
            accumulation_dtype="float64",
            qualification="double-transpose-q1",
        )
    }
    prec_prog = lower_precision(base, directives)

    # Must not raise ValueError when composing transpose(transpose(X)) -> X.
    res = search_shared_contraction_dags(prec_prog, allow_fp_reassociation=True)
    assert "precision_execution" in res.program.provenance

    rng = np.random.default_rng(7611)
    feeds = {
        "A": rng.normal(size=(6, 6)),
        "B": rng.normal(size=(6, 6)),
        "C": rng.normal(size=(6, 6)),
    }
    ref = execute(prec_prog, feeds).outputs["Y"]
    got = execute(res.program, feeds).outputs["Y"]
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_egraph_repair_preserves_parents_and_congruence_across_midloop_unions() -> None:
    """Finding 2: _repair() merges parent maps across mid-loop unions and checks hashcons."""
    eg = ContractionEGraph(ContractionSearchBudget())
    s = IndexSpace("n", "matrix", 4)
    meta = _EClassMeta(
        indices=(Index("i", s), Index("j", s)),
        dtype="float64",
        representation="general",
        differentiable=True,
    )
    a = eg.add(_LeafENode(0), meta)
    b = eg.add(_LeafENode(1), meta)
    c = eg.add(_LeafENode(2), meta)
    d = eg.add(_LeafENode(3), meta)
    assert a is not None and b is not None and c is not None and d is not None

    # Two parent contractions over A and B that become congruent once union(a, b) runs.
    p1 = eg.add(_ContractionENode((a, c), ((0, 1), (1, 2)), (0, 2), (1, 1)), meta)
    p2 = eg.add(_ContractionENode((b, c), ((0, 1), (1, 2)), (0, 2), (1, 1)), meta)
    assert p1 is not None and p2 is not None
    # Two grandparent contractions over P1 and P2 that must ALSO merge via congruence!
    g1 = eg.add(_ContractionENode((p1, d), ((0, 1), (1, 2)), (0, 2), (1, 1)), meta)
    g2 = eg.add(_ContractionENode((p2, d), ((0, 1), (1, 2)), (0, 2), (1, 1)), meta)
    assert g1 is not None and g2 is not None

    eg.union(a, b)
    eg.rebuild()

    assert eg.find(a) == eg.find(b)
    assert eg.find(p1) == eg.find(p2)
    assert eg.find(g1) == eg.find(g2)
    # Parent pointer for grandparent must still be retained on canonical p1/p2 class.
    assert eg._parents_map[eg.find(p1)]


def test_hard_scratch_limit_enforced_against_actual_dependency_order() -> None:
    """Finding 3: max_scratch_bytes must be checked on program.dependency_order, not reversed outputs."""
    # Outputs are sorted alphabetically ("A_out" before "B_out") in Program.dependency_order.
    # - A_out computes T (256 B) -> S0 (128 B) -> Big0 (1024 B) -> reduce_sum.
    # - B_out computes T (256 B) -> reduce_sum(T).
    # In actual dependency_order (A_out then B_out): T stays live during S0 + Big0
    # -> peak_scratch_bytes = 256 + 128 + 1024 = 1408 B!
    # In reversed order (B_out then A_out): T dies before Big0 -> peak would be 1152 B.
    # With max_scratch_bytes=1280 and allow_duplication=False, the shared candidate
    # MUST be rejected rather than sneaking past via an unmaterialized permutation.
    s4 = IndexSpace("s4", "matrix", 4)
    s8 = IndexSpace("s8", "matrix", 8)
    s32 = IndexSpace("s32", "matrix", 32)
    s96 = IndexSpace("s96", "matrix", 96)
    a = _make_matrix("A", s8, s96, "i", "k", dtype="float32")
    b = _make_matrix("B", s96, s8, "k", "j", dtype="float32")
    e0 = _make_matrix("E0", s8, s4, "j", "r", dtype="float32")
    f0 = _make_matrix("F0", s4, s32, "r", "p", dtype="float32")

    t = einsum("ik,kj->ij", a, b)  # 256 B
    s0 = stop_gradient(einsum("ij,jr->ir", t, e0))  # 128 B
    big0 = einsum("ir,rp->ip", s0, f0)  # 1024 B
    a_out = reduce_sum(big0, (1,))
    b_out = reduce_sum(t, (1,))
    prog = Program({"A_out": a_out, "B_out": b_out})

    res = search_shared_contraction_dags(
        prog,
        policy=ContractionSearchPolicy.enabled(
            max_scratch_bytes=1280,
            allow_duplication=False,
        ),
    )
    assert res.report.cost_before.peak_scratch_bytes == 1408
    assert res.report.cost_before.feasible is False
    assert res.report.changed is False
    assert res.report.fallback_reason is not None


def test_optimize_preserves_duplication_when_math_policy_is_enabled() -> None:
    """Finding 4: optimize(search_shared_contractions=True, math_policy=...) preserves duplication."""
    s4 = IndexSpace("s4", "matrix", 4)
    s8 = IndexSpace("s8", "matrix", 8)
    s32 = IndexSpace("s32", "matrix", 32)
    s96 = IndexSpace("s96", "matrix", 96)
    a = _make_matrix("A", s8, s96, "i", "k", dtype="float32")
    b = _make_matrix("B", s96, s8, "k", "j", dtype="float32")
    e0 = _make_matrix("E0", s8, s4, "j", "r", dtype="float32")
    e1 = _make_matrix("E1", s8, s4, "j", "r", dtype="float32")
    f0 = _make_matrix("F0", s4, s32, "r", "p", dtype="float32")
    f1 = _make_matrix("F1", s4, s32, "r", "p", dtype="float32")

    t = einsum("ik,kj->ij", a, b)
    s0 = stop_gradient(einsum("ij,jr->ir", t, e0))
    big0 = einsum("ir,rp->ip", s0, f0)
    y0 = reduce_sum(big0, (1,))
    s1 = stop_gradient(einsum("ij,jr->ir", t, e1))
    big1 = einsum("ir,rp->ip", s1, f1)
    y1 = reduce_sum(big1, (1,))
    prog = Program({"Y0": y0, "Y1": y1})

    opt = optimize(
        prog,
        search_shared_contractions=True,
        contraction_search_policy=ContractionSearchPolicy.enabled(
            max_scratch_bytes=1280,
            allow_duplication=True,
        ),
        math_policy=MathOptimizationPolicy(),
    )
    # Re-evaluate peak scratch on the final optimized program: duplication must
    # still be intact (1152 B <= 1280 B), not collapsed back to 1408 B!
    final_cost = search_shared_contraction_dags(opt).report.cost_before
    assert final_cost.peak_scratch_bytes == 1152
    assert final_cost.peak_scratch_bytes <= 1280

    rng = np.random.default_rng(7614)
    feeds = {
        "A": rng.normal(scale=0.1, size=(8, 96)).astype(np.float32),
        "B": rng.normal(scale=0.1, size=(96, 8)).astype(np.float32),
        "E0": rng.normal(scale=0.1, size=(8, 4)).astype(np.float32),
        "E1": rng.normal(scale=0.1, size=(8, 4)).astype(np.float32),
        "F0": rng.normal(scale=0.1, size=(4, 32)).astype(np.float32),
        "F1": rng.normal(scale=0.1, size=(4, 32)).astype(np.float32),
    }
    ref = execute(prog, feeds).outputs
    got = execute(opt, feeds).outputs
    for key in ("Y0", "Y1"):
        np.testing.assert_allclose(got[key], ref[key], rtol=1e-5, atol=1e-5)


def test_select_lowering_binding_forwards_contraction_policy_identity(
    tmp_path: Path,
) -> None:
    """Finding 5: select_lowering_binding threads contraction_policy_identity into ScheduleCache."""
    cache = ScheduleCache(tmp_path / "contraction_sched_cache")
    request = _request()
    strict = _offer(request, cost=_cost(request.precisions[0], kernel=100))
    mixed = _offer(
        request,
        LIBRARY,
        dtype="float32",
        cost=_cost(request.precisions[1], kernel=20, cast=10, audit=5, prepare=100),
    )

    id_off = contraction_search_cache_identity(
        ContractionSearchPolicy.disabled(), bound_extents={"m": 128, "n": 96}
    )
    id_on = contraction_search_cache_identity(
        ContractionSearchPolicy.enabled(), bound_extents={"m": 128, "n": 96}
    )
    assert id_off != id_on

    first = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        contraction_policy_identity=id_off,
    )
    assert first.cache_hit is False
    assert cache.stats.misses == 1 and cache.stats.stores == 1

    # Same contraction_policy_identity -> cache hit.
    second = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        contraction_policy_identity=id_off,
    )
    assert second.cache_hit is True
    assert cache.stats.hits == 1

    # Different contraction_policy_identity -> clean cache miss.
    third = select_lowering_binding(
        request,
        TARGET,
        COMPILATION,
        (strict, mixed),
        expected_replays=50,
        schedule_cache=cache,
        contraction_policy_identity=id_on,
    )
    assert third.cache_hit is False
    assert cache.stats.misses == 2 and cache.stats.stores == 2


def test_bnb_enforces_max_intermediate_axes_on_four_root_graph() -> None:
    """Finding 6: BnB and coordinate descent enforce max_intermediate_axes and never prune feasible DAGs."""
    # 4-root contraction graph where unconstrained binary trees form 2-virtual
    # intermediates (V x V), while max_intermediate_axes={"virtual": 1} forces
    # contracting with the occupied factor (O x V) first!
    occ = IndexSpace("o", "occupied", 2)
    vir = IndexSpace("v", "virtual", 10)
    a = _make_matrix("A", occ, vir, "i", "a", dtype="float64")
    b = _make_matrix("B", vir, vir, "a", "b", dtype="float64")
    c0 = _make_matrix("C0", vir, vir, "b", "c", dtype="float64")
    c1 = _make_matrix("C1", vir, vir, "b", "c", dtype="float64")
    c2 = _make_matrix("C2", vir, vir, "b", "c", dtype="float64")
    c3 = _make_matrix("C3", vir, vir, "b", "c", dtype="float64")
    prog = Program(
        {
            "Y0": einsum("ia,ab,bc->ic", a, b, c0),
            "Y1": einsum("ia,ab,bc->ic", a, b, c1),
            "Y2": einsum("ia,ab,bc->ic", a, b, c2),
            "Y3": einsum("ia,ab,bc->ic", a, b, c3),
        }
    )

    res = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        max_intermediate_axes={"virtual": 1},
    )
    assert res.report.changed is True
    assert res.report.cost_after.feasible is True
    # Every newly materialized intermediate must have <= 1 virtual axis!
    outputs = set(res.program.outputs.values())
    for node in res.program.live_nodes:
        if node.op not in ("input", "constant") and node not in outputs:
            assert sum(idx.space.kind == "virtual" for idx in node.spec.indices) <= 1
    # Shared (A @ B) of shape (O, V) has 1 virtual axis and is reused across all 4 roots:
    # 1 shared (A @ B) + 4 outputs = 5 binary einsums!
    assert res.report.cost_after.binary_einsum_count == 5
    assert res.report.cost_after.shared_intermediates == 1

    # Also verify BnB with tight max_scratch_bytes does not let lower-MACs
    # overlapping infeasible plans prune a feasible higher-MACs DAG.
    s6 = IndexSpace("s6", "matrix", 6)
    s8 = IndexSpace("s8", "matrix", 8)
    m_a = _make_matrix("MA", s8, s8, "i", "k", dtype="float32")
    m_b = _make_matrix("MB", s8, s8, "k", "l", dtype="float32")
    m_c0 = _make_matrix("MC0", s8, s6, "l", "j", dtype="float32")
    m_c1 = _make_matrix("MC1", s8, s6, "l", "j", dtype="float32")
    m_prog = Program(
        {
            "R0": einsum("ik,kl,lj->ij", m_a, m_b, m_c0),
            "R1": einsum("ik,kl,lj->ij", m_a, m_b, m_c1),
        }
    )
    # BC_t = 8*6*4 = 192 B, AB = 8*8*4 = 256 B; cap at 224 B.
    res_cap = search_shared_contraction_dags(
        m_prog,
        allow_fp_reassociation=True,
        max_scratch_bytes=224,
        budget=ContractionSearchBudget(max_shortlist=2),
    )
    assert res_cap.report.changed is True
    assert res_cap.report.cost_after.feasible is True
    assert res_cap.report.cost_after.peak_scratch_bytes == 192


def test_enumerate_oracle_handles_transposed_contraction_output() -> None:
    """Finding 7: oracle must not KeyError when a pure contraction feeds a transposed output."""
    s8 = IndexSpace("s8", "matrix", 8)
    s6 = IndexSpace("s6", "matrix", 6)
    a = _make_matrix("A", s8, s8, "i", "k", dtype="float64")
    b = _make_matrix("B", s8, s8, "k", "l", dtype="float64")
    c0 = _make_matrix("C0", s8, s6, "l", "j", dtype="float64")
    c1 = _make_matrix("C1", s8, s6, "l", "j", dtype="float64")

    y0 = einsum("ik,kl,lj->ij", a, b, c0)
    y1 = transpose(y0, (1, 0))
    y2 = einsum("ik,kl,lj->ij", a, b, c1)
    prog = Program({"Y1": y1, "Y2": y2})

    oracle = enumerate_shared_contraction_dags(prog, allow_fp_reassociation=True)
    egraph = search_shared_contraction_dags(prog, allow_fp_reassociation=True)

    assert oracle.report.changed is True
    assert egraph.report.changed is True
    assert egraph.report.cost_after.macs == oracle.report.cost_after.macs

    rng = np.random.default_rng(7617)
    feeds = {
        "A": rng.normal(size=(8, 8)),
        "B": rng.normal(size=(8, 8)),
        "C0": rng.normal(size=(8, 6)),
        "C1": rng.normal(size=(8, 6)),
    }
    ref = execute(prog, feeds).outputs
    got_or = execute(oracle.program, feeds).outputs
    got_eg = execute(egraph.program, feeds).outputs
    for key in ("Y1", "Y2"):
        np.testing.assert_allclose(got_or[key], ref[key], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_eg[key], ref[key], rtol=1e-12, atol=1e-12)


def test_saturate_match_collection_is_bounded_under_small_rewrite_budget() -> None:
    """Finding 8: saturate() bounds per-epoch match collection cleanly."""
    s = IndexSpace("n", "matrix", 4)
    a = _make_matrix("A", s, s, "a", "b", dtype="float64")
    b = _make_matrix("B", s, s, "b", "c", dtype="float64")
    c = _make_matrix("C", s, s, "c", "d", dtype="float64")
    d = _make_matrix("D", s, s, "d", "e", dtype="float64")
    e = _make_matrix("E", s, s, "e", "f", dtype="float64")
    f0 = _make_matrix("F0", s, s, "f", "g", dtype="float64")
    f1 = _make_matrix("F1", s, s, "f", "g", dtype="float64")
    prog = Program(
        {
            "R0": einsum("ab,bc,cd,de,ef,fg->ag", a, b, c, d, e, f0),
            "R1": einsum("ab,bc,cd,de,ef,fg->ag", a, b, c, d, e, f1),
        }
    )
    t0 = time.perf_counter()
    res = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        budget=ContractionSearchBudget(
            max_rewrites=4, max_iterations=4, max_enodes=200
        ),
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert res.report.egraph_stats.budget_exhausted is True
    assert res.report.egraph_stats.rewrites_applied <= 4


def test_evaluation_extents_by_space_name_changes_cost_and_choice() -> None:
    """Finding 9: evaluation_extents honors IndexSpace.name overrides (not only kind)."""
    # Concrete spaces are both size=8 and kind="matrix", distinguished ONLY by name "m" vs "n".
    prog = _build_two_root_chain(m=8, n=8, dtype="float32")

    # Override m=64, n=4:
    # - A (B C_t) across 2 roots = 2 * (64*64*4 + 64*64*4) = 65,536 MACs, peak scratch = 64*4*4 = 1,024 B.
    # - Shared (A B) C_t = 64^3 + 2 * 64*64*4 = 294,912 MACs, peak scratch = 64*64*4 = 16,384 B.
    thin = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        evaluation_extents={"m": 64, "n": 4},
    )
    assert thin.report.changed is True
    assert thin.report.cost_after.macs == 65_536
    assert thin.report.cost_after.peak_scratch_bytes == 1024
    assert thin.report.cost_after.binary_einsum_count == 4

    # Override m=64, n=56:
    # - Shared (A B) C_t = 64^3 + 2 * 64*64*56 = 720,896 MACs, peak scratch = 16,384 B.
    # - A (B C_t) = 4 * 64*64*56 = 917,504 MACs.
    wide = search_shared_contraction_dags(
        prog,
        allow_fp_reassociation=True,
        evaluation_extents={"m": 64, "n": 56},
    )
    assert wide.report.changed is True
    assert wide.report.cost_after.macs == 720_896
    assert wide.report.cost_after.peak_scratch_bytes == 16_384
    assert wide.report.cost_after.binary_einsum_count == 3


def test_definitions_preserved_and_conflicting_optimize_policy_rejected() -> None:
    """Finding 10: preserve Program.definitions and reject enabled policy when search flag is False."""
    s = IndexSpace("n", "matrix", 8)
    s_small = IndexSpace("m", "matrix", 6)
    a = _make_matrix("A", s, s, "i", "k", dtype="float64")
    b = _make_matrix("B", s, s, "k", "l", dtype="float64")
    c0 = _make_matrix("C0", s, s_small, "l", "j", dtype="float64")
    c1 = _make_matrix("C1", s, s_small, "l", "j", dtype="float64")
    dead = add(a, b)

    prog = Program(
        {
            "Y0": einsum("ik,kl,lj->ij", a, b, c0),
            "Y1": einsum("ik,kl,lj->ij", a, b, c1),
        },
        definitions=(dead,),
    )
    eg_res = search_shared_contraction_dags(prog, allow_fp_reassociation=True)
    or_res = enumerate_shared_contraction_dags(prog, allow_fp_reassociation=True)
    assert eg_res.report.changed is True
    assert or_res.report.changed is True
    assert dead in eg_res.program.definitions
    assert dead in or_res.program.definitions

    # Passing an enabled ContractionSearchPolicy with search_shared_contractions=False
    # must fail loudly instead of silently ignoring the policy.
    with pytest.raises(ValueError, match="search_shared_contractions=True"):
        optimize(
            prog,
            search_shared_contractions=False,
            contraction_search_policy=ContractionSearchPolicy.enabled(),
        )
