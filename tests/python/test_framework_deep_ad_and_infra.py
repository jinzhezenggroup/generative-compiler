"""Phase 2 Deep AD & Core Compiler Infrastructure Test Suite.

Exercises uncovered high-value paths across:
- ``tensor/autodiff.py`` & ``tensor/ad_program.py`` (reference JVP/VJP/dot_test + symbolic AD for
  ``grouped_einsum``, ``scaled_bilinear``, runtime segment/indexed/cartesian ops, ``atan2``,
  ``cubic_spline_1d`` deriv=1..3, ``conv_nd``/``conv_nd_transpose``, linalg partial-active,
  ``_safe_mapped_axis_index``, ``_rebuild_node``, validation guards)
- Zero/low-coverage tensor modules: ``domain_ir.py``, ``ordered_history_gram.py``,
  ``cuda_ao_adjoint_tile.py``, ``checked_contraction.py``, ``native_lowering.py``,
  ``cuda_providers.py``
- Zero/low-coverage common modules: ``resources.py``, ``array_graph.py``,
  ``homogeneous_schedule.py``, ``structure.py``, ``special_functions.py``,
  ``materialization.py``, ``paths.py``
"""

from __future__ import annotations

import ctypes
import math
import typing
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from generative_compiler.common import (
    array_graph,
    homogeneous_schedule,
    resources,
    special_functions,
    structure,
)
from generative_compiler.common import (
    materialization as common_mat,
)
from generative_compiler.common import (
    paths as common_paths,
)
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.common.gpu_profitability import GpuProfitability
from generative_compiler.common.lowering_contract import LoweringCost
from generative_compiler.common.lowering_provider import LoweringCandidate
from generative_compiler.common.lowering_selection import (
    LoweringBinding,
    select_lowering_binding,
)
from generative_compiler.common.specialization import (
    CompilationIdentity,
    TargetCapabilities,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    atan2,
    cholesky,
    compare,
    constant,
    conv_nd,
    conv_nd_transpose,
    cos,
    cubic_spline_1d,
    divide,
    eigh_values,
    eigh_vectors,
    einsum,
    execute,
    grouped_einsum,
    input_tensor,
    linearize,
    multiply,
    power,
    prng_normal,
    prng_uniform,
    reduce_sum,
    reshape,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    scaled_bilinear,
    sin,
    solve,
    sqrt,
    stop_gradient,
    tanh,
    transpose,
    transpose_program,
    triangular_solve,
    where,
)
from generative_compiler.tensor.autodiff import dot_test, jvp, vjp
from generative_compiler.tensor.checked_contraction import (
    checked_contraction_request,
    checked_symmetric_right_request,
)
from generative_compiler.tensor.cuda_ao_adjoint_tile import (
    AoAdjointTile,
    emit_ao_tile_support,
)
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_providers import (
    CubReductionProvider,
    GeneratedReductionProvider,
    bind_reduction_lowering,
    reduction_provider_candidates,
    resolved_lowering_candidates,
    validate_reduction_bindings,
)
from generative_compiler.tensor.domain_ir import (
    BlockSparseSpec,
    RaggedAxisSpec,
    block_sparse_from_ao_grid_layout,
    block_sparse_from_screened_pairs,
    csr_offsets_from_sorted_groups,
    ragged_axis_from_segment_sizes,
)
from generative_compiler.tensor.ir import floor, round_nearest
from generative_compiler.tensor.lowering import TensorLoweringAdapter
from generative_compiler.tensor.native_lowering import (
    affine_contraction_initializer,
    contraction_initializer,
    emit_contraction_region_portfolio,
    projected_contraction_request,
    weighted_gram_candidate,
)
from generative_compiler.tensor.ordered_history import (
    ordered_history_program,
    retained_history_schedule,
)
from generative_compiler.tensor.ordered_history_emit import (
    CudaFlagFailure,
    CudaVisitCounter,
    ReturnStatusFailure,
)
from generative_compiler.tensor.ordered_history_gram import (
    GramBindings,
    emit_history_gram,
    emit_history_window,
)
from generative_compiler.tensor.weighted_gram import canonical_regions

if typing.TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# 1. autodiff.py & ad_program.py deep AD rules (reference + symbolic)
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_autodiff_and_ad_program_grouped_sparse_scaled_bilinear_and_specials() -> None:
    """Verify reference JVP/VJP/dot_test + symbolic linearize/transpose_program across sparse/special ops."""
    rng = np.random.default_rng(201)
    sp_e = IndexSpace("E", "matrix", 5)
    sp_g = IndexSpace("G", "matrix", 3)
    sp_off = IndexSpace("O", "matrix", 4)
    sp_m = IndexSpace("M", "matrix", 2)
    sp_k = IndexSpace("K", "matrix", 3)
    sp_n = IndexSpace("N", "matrix", 2)
    sp_a = IndexSpace("A", "matrix", 4)
    sp_l = IndexSpace("L", "matrix", 3)

    ie, ig, ioff = Index("e", sp_e), Index("g", sp_g), Index("o", sp_off)
    im, ik, in_ = Index("m", sp_m), Index("k", sp_k), Index("n", sp_n)
    ia, ib, il = Index("a", sp_a), Index("b", sp_a), Index("l", sp_l)

    lhs = input_tensor(
        "lhs",
        TensorSpec((ie, im, ik), dtype="float64", role="input", differentiable=True),
    )
    rhs = input_tensor(
        "rhs",
        TensorSpec((ie, ik, in_), dtype="float64", role="input", differentiable=True),
    )
    offs = input_tensor("offs", TensorSpec((ioff,), dtype="int64", role="input"))
    ge = grouped_einsum("mk,kn->mn", lhs, rhs, offs, ig)

    prog_ge = Program({"y": ge})
    feeds_ge = {
        "lhs": rng.normal(size=(5, 2, 3)),
        "rhs": rng.normal(size=(5, 3, 2)),
        "offs": np.array([0, 2, 2, 5], dtype=np.int64),  # includes empty group [2, 2)
    }
    tang_ge = {"lhs": rng.normal(size=(5, 2, 3)), "rhs": rng.normal(size=(5, 3, 2))}
    cot_ge = {"y": rng.normal(size=(3, 2, 2))}
    assert dot_test(prog_ge, feeds_ge, tang_ge, cot_ge).passed
    # Symbolic JVP & VJP (both full and partial active inputs)
    sym_jvp = linearize(prog_ge, ("lhs", "rhs"))
    sym_jvp_one = linearize(prog_ge, ("lhs",))
    sym_vjp = transpose_program(prog_ge, ("y",), inputs=("lhs", "rhs"))
    sym_vjp_one = transpose_program(prog_ge, ("y",), inputs=("lhs",))
    ref_j = jvp(prog_ge, feeds_ge, tang_ge).output_tangents["y"]
    ref_v = vjp(prog_ge, feeds_ge, cot_ge).input_cotangents
    got_j = execute(
        sym_jvp.program, {**feeds_ge, "d_lhs": tang_ge["lhs"], "d_rhs": tang_ge["rhs"]}
    ).outputs["d_y"]
    np.testing.assert_allclose(got_j, ref_j, rtol=1e-11, atol=1e-11)
    assert (
        "d_y" in sym_jvp_one.program.outputs
        and "bar_lhs" in sym_vjp_one.program.outputs
    )
    got_v = execute(sym_vjp.program, {**feeds_ge, "bar_y": cot_ge["y"]}).outputs
    np.testing.assert_allclose(got_v["bar_lhs"], ref_v["lhs"], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(got_v["bar_rhs"], ref_v["rhs"], rtol=1e-11, atol=1e-11)

    # scaled_bilinear: all-active and partial-active JVP/VJP/dot_test
    sb_inputs = {
        nm: input_tensor(
            nm, TensorSpec((ia,), dtype="float64", role="input", differentiable=True)
        )
        for nm in ("a", "b", "c", "d", "e", "f")
    }
    prog_sb = Program({"y": scaled_bilinear(*sb_inputs.values())})
    feeds_sb = {nm: rng.uniform(0.6, 1.8, size=(4,)) for nm in sb_inputs}
    tang_sb = {nm: rng.normal(size=(4,)) for nm in sb_inputs}
    cot_sb = {"y": rng.normal(size=(4,))}
    assert dot_test(prog_sb, feeds_sb, tang_sb, cot_sb).passed
    assert "a" in vjp(prog_sb, feeds_sb, cot_sb, inputs=("a",)).input_cotangents

    # runtime_segment_sum / runtime_segment_broadcast / runtime_indexed_select/scatter_add / runtime_cartesian_*
    x_e = input_tensor(
        "x_e", TensorSpec((ie, ik), dtype="float64", role="input", differentiable=True)
    )
    seg_s = runtime_segment_sum(x_e, offs, 0, ig)
    seg_b = runtime_segment_broadcast(seg_s, offs, 0, ie)
    idx_e = input_tensor("idx_e", TensorSpec((ie,), dtype="int64", role="input"))
    tbl = input_tensor(
        "tbl", TensorSpec((ia, ik), dtype="float64", role="input", differentiable=True)
    )
    sel = runtime_indexed_select(tbl, ((0, idx_e),), ie)
    scat = runtime_indexed_scatter_add(add(sel, seg_b), ((0, idx_e),), (ia, ik))
    mat = input_tensor(
        "mat", TensorSpec((ia, ib), dtype="float64", role="input", differentiable=True)
    )
    mp = input_tensor("mp", TensorSpec((il,), dtype="int64", role="input"))
    csel = runtime_cartesian_select(
        mat, ((0, mp, Index("l0", sp_l)), (1, mp, Index("l1", sp_l)))
    )
    cscat = runtime_cartesian_scatter_add(
        csel, ((0, mp), (1, mp)), (Index("a2", sp_a), Index("b2", sp_a))
    )

    prog_rt = Program({"scat": scat, "cscat": cscat})
    feeds_rt = {
        "x_e": rng.normal(size=(5, 3)),
        "offs": np.array([0, 2, 2, 5], dtype=np.int64),
        "idx_e": np.array([0, 2, 2, 1, 3], dtype=np.int64),
        "tbl": rng.normal(size=(4, 3)),
        "mat": rng.normal(size=(4, 4)),
        "mp": np.array([0, 2, 1], dtype=np.int64),
    }
    tang_rt = {
        "x_e": rng.normal(size=(5, 3)),
        "tbl": rng.normal(size=(4, 3)),
        "mat": rng.normal(size=(4, 4)),
    }
    cot_rt = {"scat": rng.normal(size=(4, 3)), "cscat": rng.normal(size=(4, 4))}
    assert dot_test(prog_rt, feeds_rt, tang_rt, cot_rt).passed
    lin_rt = linearize(prog_rt, ("x_e", "tbl", "mat"))
    vjp_rt = transpose_program(prog_rt, ("scat", "cscat"), inputs=("x_e", "tbl", "mat"))
    ref_rt_v = vjp(prog_rt, feeds_rt, cot_rt).input_cotangents
    got_rt_v = execute(
        vjp_rt.program,
        {**feeds_rt, "bar_scat": cot_rt["scat"], "bar_cscat": cot_rt["cscat"]},
    ).outputs
    for nm in ("x_e", "tbl", "mat"):
        np.testing.assert_allclose(
            got_rt_v[f"bar_{nm}"], ref_rt_v[nm], rtol=1e-11, atol=1e-11
        )
    assert "d_scat" in lin_rt.program.outputs

    # atan2, sin/cos/tanh, power(0/1), sqrt(0) guard, cubic_spline_1d deriv=1,2,3
    u = input_tensor(
        "u", TensorSpec((ia,), dtype="float64", role="input", differentiable=True)
    )
    v = input_tensor(
        "v", TensorSpec((ia,), dtype="float64", role="input", differentiable=True)
    )
    sp_int = IndexSpace("I", "matrix", 4)
    sp_4 = IndexSpace("P4", "matrix", 4)
    sp_1 = IndexSpace("P1", "matrix", 1)
    c_vals = tuple(Fraction(i + 1, 10) for i in range(4 * 1 * 4))
    coeffs = constant(
        c_vals,
        TensorSpec(
            (Index("iv", sp_int), Index("ch", sp_1), Index("p4", sp_4)),
            dtype="float64",
            role="constant",
        ),
    )
    sp1 = reduce_sum(
        cubic_spline_1d(u, coeffs, Fraction(0), Fraction(1), deriv=1), (1,)
    )
    sp2 = reduce_sum(
        cubic_spline_1d(u, coeffs, Fraction(0), Fraction(1), deriv=2), (1,)
    )
    sp3 = reduce_sum(
        cubic_spline_1d(u, coeffs, Fraction(0), Fraction(1), deriv=3), (1,)
    )
    y_tr = add(
        atan2(u, v),
        sin(u),
        cos(v),
        tanh(u),
        power(u, 0),
        power(u, 1),
        sp1,
        sp2,
        sp3,
    )
    prog_tr = Program({"y": y_tr})
    feeds_tr = {
        "u": np.array([0.4, 1.1, 1.8, 2.3]),
        "v": np.array([0.9, -0.7, 1.2, -1.5]),
    }
    assert dot_test(
        prog_tr,
        feeds_tr,
        {"u": rng.normal(size=(4,)), "v": rng.normal(size=(4,))},
        {"y": rng.normal(size=(4,))},
    ).passed
    with pytest.raises(ValueError, match="nonzero radius"):
        jvp(
            Program({"y": atan2(u, v)}),
            {"u": np.zeros(4), "v": np.zeros(4)},
            {"u": np.ones(4), "v": np.ones(4)},
        )
    with pytest.raises(ValueError):
        jvp(Program({"y": sqrt(u)}), {"u": np.zeros(4)}, {"u": np.ones(4)})


@pytest.mark.cross_backend
def test_ad_program_linalg_conv_rebuild_and_validation_branches() -> None:
    """Cover partial-active linalg/conv/prng/indexed_max AD, _rebuild_node, and validation errors."""
    rng = np.random.default_rng(202)
    sp3 = IndexSpace("_array_extent_3", "matrix", 3)
    i0, i1 = Index("i0", sp3), Index("i1", sp3)

    a = input_tensor(
        "a", TensorSpec((i0, i1), dtype="float64", role="input", differentiable=True)
    )
    b_vec = input_tensor(
        "b_vec", TensorSpec((i0,), dtype="float64", role="input", differentiable=True)
    )
    c_in = input_tensor(
        "c_in",
        TensorSpec((i0, i1), dtype="float64", role="input", differentiable=False),
    )
    cond = compare("greater", a, c_in)

    chol = cholesky(a)
    sol_v = solve(a, b_vec)
    tri_v = triangular_solve(chol, b_vec, lower=True)
    ev = eigh_values(a)
    evec = eigh_vectors(a)
    sp2k = IndexSpace("_array_extent_2", "matrix", 2)
    prng_key = input_tensor(
        "prng_key", TensorSpec((Index("k", sp2k),), dtype="int64", role="input")
    )
    u_rng = prng_uniform(prng_key, (i0,), dtype="float64", counter=1)
    n_rng = prng_normal(prng_key, (i0,), dtype="float64", counter=2)
    # Also exercise divide(const, y), transpose/reshape identity, concat, stop_gradient, floor, round
    div_r = divide(c_in, add(a, c_in))
    id_tr = transpose(a, (0, 1))
    id_rs = reshape(a, (i0, i1))
    fl_rd = add(floor(c_in), round_nearest(c_in), stop_gradient(a))
    sel_w = where(cond, add(id_tr, id_rs, div_r, fl_rd), c_in)

    # Einsum dropping an axis triggers _constant_ones_for_axes
    drop_e = einsum("ij->i", a)

    # Linearize & transpose with only b_vec active on linalg/prng (hits da=None / active[0]=False!)
    prog_la = Program(
        {
            "sol_v": sol_v,
            "tri_v": tri_v,
            "ev": ev,
            "evec": evec,
            "rng": add(u_rng, n_rng),
        }
    )
    lin_b = linearize(prog_la, ("b_vec",))
    vjp_b = transpose_program(prog_la, ("sol_v", "tri_v", "ev"), inputs=("b_vec",))
    m_spd = rng.normal(size=(3, 3))
    a_spd = m_spd @ m_spd.T + 2.0 * np.eye(3)
    b_v = rng.normal(size=(3,))
    db_v = rng.normal(size=(3,))
    c_sol = rng.normal(size=(3,))
    c_tri = rng.normal(size=(3,))
    f_la = {"a": a_spd, "b_vec": b_v, "prng_key": np.array([1, 2], dtype=np.int64)}
    ref_j_la = jvp(prog_la, f_la, {"b_vec": db_v}).output_tangents
    got_j_la = execute(lin_b.program, {**f_la, "d_b_vec": db_v}).outputs
    np.testing.assert_allclose(
        got_j_la["d_sol_v"], ref_j_la["sol_v"], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        got_j_la["d_tri_v"], ref_j_la["tri_v"], rtol=1e-10, atol=1e-10
    )
    ref_v_la = vjp(
        prog_la,
        f_la,
        {"sol_v": c_sol, "tri_v": c_tri, "ev": np.zeros(3)},
        inputs=("b_vec",),
    ).input_cotangents
    got_v_la = execute(
        vjp_b.program,
        {**f_la, "bar_sol_v": c_sol, "bar_tri_v": c_tri, "bar_ev": np.zeros(3)},
    ).outputs
    np.testing.assert_allclose(
        got_v_la["bar_b_vec"], ref_v_la["b_vec"], rtol=1e-10, atol=1e-10
    )

    # Linearize & transpose with comparison-where + drop_e active on a
    prog_w = Program({"sel_w": sel_w, "drop_e": drop_e})
    lin_a = linearize(
        prog_w,
        ("a",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    vjp_a = transpose_program(
        prog_w,
        ("sel_w", "drop_e"),
        inputs=("a",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    f_w = {"a": a_spd, "c_in": np.full((3, 3), 0.7)}
    da_w = rng.normal(size=(3, 3))
    got_j_w = execute(lin_a.program, {**f_w, "d_a": da_w}).outputs
    np.testing.assert_allclose(
        got_j_w["d_drop_e"], np.sum(da_w, axis=1), rtol=1e-11, atol=1e-11
    )
    got_v_w = execute(
        vjp_a.program, {**f_w, "bar_sel_w": np.zeros((3, 3)), "bar_drop_e": np.ones(3)}
    ).outputs
    np.testing.assert_allclose(
        got_v_w["bar_a"], np.ones((3, 3)), rtol=1e-11, atol=1e-11
    )

    # conv_nd & conv_nd_transpose edge stride (unused trailing spatial input elements)
    sp1 = IndexSpace("b1", "matrix", 1)
    sp5 = IndexSpace("w5", "matrix", 5)
    sp2 = IndexSpace("k2", "matrix", 2)
    x_c = input_tensor(
        "x_c",
        TensorSpec(
            (Index("b", sp1), Index("c", sp1), Index("x", sp5)),
            dtype="float64",
            role="input",
            differentiable=True,
        ),
    )
    w_c = input_tensor(
        "w_c",
        TensorSpec(
            (Index("co", sp1), Index("ci", sp1), Index("k", sp2)),
            dtype="float64",
            role="input",
            differentiable=True,
        ),
    )
    cv = conv_nd(x_c, w_c, strides=(3,), padding=(0,))
    cvt = conv_nd_transpose(cv, w_c, strides=(3,), padding=(0,), output_spatial=(5,))
    prog_cv = Program({"cv": cv, "cvt": cvt})
    feeds_cv = {"x_c": rng.normal(size=(1, 1, 5)), "w_c": rng.normal(size=(1, 1, 2))}
    assert dot_test(
        prog_cv,
        feeds_cv,
        {"x_c": rng.normal(size=(1, 1, 5)), "w_c": rng.normal(size=(1, 1, 2))},
        {"cv": rng.normal(size=cv.spec.shape), "cvt": rng.normal(size=cvt.spec.shape)},
    ).passed
    assert (
        "bar_w_c"
        in transpose_program(
            prog_cv, ("cv", "cvt"), inputs=("x_c", "w_c")
        ).program.outputs
    )

    # runtime_indexed_max partial active
    sp_e = IndexSpace("_array_extent_4", "matrix", 4)
    ie = Index("e", sp_e)
    init_m = input_tensor(
        "init_m", TensorSpec((i0,), dtype="float64", role="input", differentiable=True)
    )
    src_m = input_tensor(
        "src_m", TensorSpec((ie,), dtype="float64", role="input", differentiable=True)
    )
    idx_m = input_tensor("idx_m", TensorSpec((ie,), dtype="int64", role="input"))
    rmax = runtime_indexed_max(init_m, src_m, ((0, idx_m),))
    assert "d_m" in linearize(Program({"m": rmax}), ("src_m",)).program.outputs

    # Validation error branches in linearize / transpose_program / autodiff
    with pytest.raises(TypeError):
        linearize("bad", ("a",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        transpose_program("bad", ("sol_v",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        linearize(prog_la, "a")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        linearize(prog_la, ())
    with pytest.raises(ValueError):
        linearize(prog_la, ("missing_in",))
    with pytest.raises(TypeError):
        linearize(prog_la, ("a",), allow_comparison_where=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        linearize(prog_la, ("a",), max_elements=-1)
    with pytest.raises(ValueError):
        dot_test(prog_la, {}, {}, {}, rtol=-1.0)


# ---------------------------------------------------------------------------
# 2. Zero/low-coverage tensor modules: domain_ir, ordered_history_gram,
#    cuda_ao_adjoint_tile, checked_contraction, native_lowering, cuda_providers
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_domain_ir_ordered_history_gram_and_ao_adjoint_tile() -> None:
    """Exercise tensor/domain_ir.py, ordered_history_gram.py, and cuda_ao_adjoint_tile.py."""
    # domain_ir.py
    offs = csr_offsets_from_sorted_groups((0, 0, 2, 2, 2), 3)
    assert offs == (0, 2, 2, 5)
    with pytest.raises(ValueError):
        csr_offsets_from_sorted_groups((1, 0), 2)
    with pytest.raises(ValueError):
        csr_offsets_from_sorted_groups((0, 3), 2)

    r_spec, r_offs = ragged_axis_from_segment_sizes("pairs", (2, 0, 3))
    assert (
        r_spec.offsets_length == 4
        and r_spec.average_segment_extent == pytest.approx(5.0 / 3.0)
    )
    assert len(r_spec.identity) == 64 and r_spec.to_payload()["total_elements"] == 5
    r_empty, _ = ragged_axis_from_segment_sizes("empty", ())
    assert r_empty.average_segment_extent == 0.0
    with pytest.raises(ValueError):
        RaggedAxisSpec("bad", 2, 10, 3, 1)

    bs = block_sparse_from_screened_pairs(
        "shells", 4, ((0, 0), (0, 2), (1, 3)), block_extent=2, symmetric=True
    )
    assert (
        bs.active_elements == 12
        and bs.dense_elements == 40
        and bs.density == pytest.approx(12 / 40)
    )
    assert len(bs.identity) == 64 and bs.to_payload()["symmetric"] is True

    class _AoLayout:
        nao = 6
        nactive = 4
        npoint = 10
        basis_identity = "toy-basis"

    bs_ao = block_sparse_from_ao_grid_layout(_AoLayout())
    assert bs_ao.active_elements == 40
    with pytest.raises(ValueError):
        block_sparse_from_screened_pairs("dup", 4, ((0, 1), (1, 0)), symmetric=True)
    with pytest.raises(TypeError):
        BlockSparseSpec("bad", 2, 2, 1, symmetric=1)  # type: ignore[arg-type]

    # ordered_history_gram.py (CPU & CUDA schedules + visit counters + guards)
    oh_prog = ordered_history_program()
    cpu_sched = retained_history_schedule(oh_prog, "compact-cpu")
    cuda_sched = retained_history_schedule(oh_prog, "capacity-cuda")

    cpu_fail = ReturnStatusFailure(
        "fn", "st", "sys", "msg", "err", message_line="first"
    )
    cpu_bindings = GramBindings(
        delta_f="df",
        new_u="nu",
        residual="res",
        df_history="dfh",
        u_history="uh",
        weights="wts",
        new_weight="nw",
        capacity="cap",
        coefficients="coef",
        beta="beta",
        omega_zero="w0",
        coefficient_dot_failure=cpu_fail,
        coefficient_product_failure=cpu_fail,
        overlap_failure=cpu_fail,
        matrix_failure=cpu_fail,
        history_slots="hslots",
    )
    assert "history_count" in emit_history_window(oh_prog, cpu_sched, cpu_bindings)
    assert "coef" in emit_history_gram(oh_prog, cpu_sched, cpu_bindings)

    cu_fail = CudaFlagFailure("fn", "err_buf", "err_code", "valid")
    cu_visit = CudaVisitCounter("guard", "visits")
    cu_bindings = GramBindings(
        delta_f="df",
        new_u="nu",
        residual="res",
        df_history="dfh",
        u_history="uh",
        weights="wts",
        new_weight="nw",
        capacity="cap",
        coefficients="coef",
        beta="beta",
        omega_zero="w0",
        coefficient_dot_failure=cu_fail,
        coefficient_product_failure=cu_fail,
        overlap_failure=cu_fail,
        matrix_failure=cu_fail,
        weight_failure=cu_fail,
        coefficient_visit_counter=cu_visit,
        overlap_visit_counter=cu_visit,
    )
    assert "history_count" in emit_history_window(oh_prog, cuda_sched, cu_bindings)
    assert "visits" in emit_history_gram(oh_prog, cuda_sched, cu_bindings)
    with pytest.raises(ValueError, match="visit counters"):
        emit_history_gram(
            oh_prog,
            cpu_sched,
            GramBindings(
                **{**vars(cpu_bindings), "coefficient_visit_counter": cu_visit}
            ),
        )

    # cuda_ao_adjoint_tile.py (ao_first=True & False, varying vs non-varying, error guard)
    assert "__device__" in emit_ao_tile_support()
    sp_pt = IndexSpace("point", "matrix", 8)
    sp_ao = IndexSpace("ao", "orbital", 4)
    ipt, iao0, iao1 = Index("p", sp_pt), Index("u", sp_ao), Index("v", sp_ao)
    w_pt = input_tensor("w_pt", TensorSpec((ipt,), dtype="float64", role="input"))
    ao_m = input_tensor("ao_m", TensorSpec((ipt, iao0), dtype="float64", role="input"))
    dm = input_tensor("dm", TensorSpec((iao1, iao0), dtype="float64", role="input"))
    e_ao_first = einsum("p,pu,vu->pv", w_pt, ao_m, dm)
    e_mat_first = einsum("p,uv,pu->pv", w_pt, dm, ao_m)

    tile1 = AoAdjointTile("tile_a", (w_pt, ao_m, dm), varying=frozenset({dm}))
    tile1.add(e_ao_first, "out_a", "1.0")
    src1, counts1 = tile1.emit(["out_a[idx] = acc;"])
    assert "tile_a" in src1 and counts1[0] >= 1

    tile2 = AoAdjointTile("tile_b", (w_pt, ao_m, dm), varying=frozenset({w_pt, ao_m}))
    tile2.add(e_mat_first, "out_b", "-0.5")
    src2, counts2 = tile2.emit(["out_b[idx] = acc;"])
    assert "tile_b" in src2 and counts2[1] >= 1

    with pytest.raises(ValueError):
        tile1.add(add(ao_m, ao_m), "bad", "1.0")


@pytest.mark.cross_backend
def test_checked_contraction_native_lowering_and_cuda_providers() -> None:
    """Exercise checked_contraction.py, native_lowering.py, and cuda_providers.py."""
    sp_m = IndexSpace("m", "matrix", 4)
    sp_b = IndexSpace("b", "batch", 2)
    im, ik, in_, ib = (
        Index("i", sp_m),
        Index("k", sp_m),
        Index("j", sp_m),
        Index("b", sp_b),
    )
    sc_spec = TensorSpec((), dtype="float64", role="input")

    a = input_tensor("a", TensorSpec((im, ik), dtype="float64", role="input"))
    b = input_tensor("b", TensorSpec((ik, in_), dtype="float64", role="input"))
    ab = input_tensor("ab", TensorSpec((ib, im, ik), dtype="float64", role="input"))
    bb = input_tensor("bb", TensorSpec((ib, ik, in_), dtype="float64", role="input"))
    c_mm = einsum("ik,kj->ij", a, b)
    c_bmm = einsum("bik,bkj->bij", ab, bb)

    # checked_contraction_request
    acc_s = input_tensor("accumulator", sc_spec)
    lhs_s = input_tensor("left", sc_spec)
    rhs_s = input_tensor("right", sc_spec)
    upd_prog = Program({"updated": add(acc_s, multiply(lhs_s, rhs_s))})

    adapter = TensorLoweringAdapter(Program({"c": c_mm}))
    req = adapter.request(c_mm, backend="cuda")
    chk_req = checked_contraction_request(req, upd_prog, contraction=c_mm)
    assert dict(chk_req.semantics)["scalar_update_hash"] == upd_prog.logical_hash
    assert chk_req.constraints is not None

    # checked_symmetric_right_request
    bt = transpose(b, (1, 0))
    bsum = add(b, bt)
    c_sym = einsum("ik,kj->ij", a, bsum, coefficient=Fraction(1, 2))
    sa = input_tensor("sa", sc_spec)
    sb = input_tensor("sb", sc_spec)
    sbt = input_tensor("sbt", sc_spec)
    half = constant(Fraction(1, 2), TensorSpec((), dtype="float64", role="constant"))
    sym_upd = Program(
        {"updated": add(acc_s, multiply(multiply(sa, half), add(sb, sbt)))}
    )
    sym_adapter = TensorLoweringAdapter(Program({"c_sym": c_sym}))
    sym_req = checked_symmetric_right_request(
        sym_adapter, c_sym, sym_upd, scalar_inputs=("sa", "sb", "sbt"), backend="cuda"
    )
    assert dict(sym_req.semantics)["scalar_update_hash"] == sym_upd.logical_hash

    # native_lowering.py: projected_contraction_request, contraction_initializer, weighted_gram_candidate
    b_adapter = TensorLoweringAdapter(Program({"cb": c_bmm}))
    proj_noop = projected_contraction_request(b_adapter, c_bmm)
    assert proj_noop == b_adapter.request(c_bmm, backend="cuda")
    proj_lead = projected_contraction_request(
        b_adapter, c_bmm, fixed_modes=(0,), operand_order=(1, 0)
    )
    assert proj_lead != proj_noop
    with pytest.raises(ValueError, match="leading"):
        projected_contraction_request(b_adapter, c_bmm, fixed_modes=(1,))
    with pytest.raises(ValueError):
        emit_contraction_region_portfolio(
            req, "0" * 64, name="p", blas_context_contract="bad"
        )

    dim_fn = lambda idx: str(idx.extent)  # noqa: E731
    init_plain = contraction_initializer(
        adapter,
        c_mm,
        dim_fn,
        transpose=("N", "N"),
        extents=("1", "4", "4", "4"),
        coefficient="1.0",
    )
    assert "1.0" in init_plain
    init_aff = affine_contraction_initializer(adapter, c_mm, dim_fn, coefficient="1.0")
    assert "1.0" in init_aff
    init_chk = contraction_initializer(
        adapter,
        c_mm,
        dim_fn,
        transpose=("N", "N"),
        extents=("1", "4", "4", "4"),
        coefficient="1.0",
        checked_update=upd_prog,
    )
    assert "1.0" in init_chk and upd_prog.logical_hash in init_chk

    plain_wg, weighted_wg = canonical_regions("cuda", orbital_count=3)
    for sched_name in (
        "occupied-cpu",
        "occupied-cuda",
        "occupied-scalar-cuda",
        "column-scaled-cpu",
        "checked-pair-cuda",
    ):
        cand = weighted_gram_candidate(plain_wg, sched_name)  # type: ignore[arg-type]
        assert isinstance(cand, LoweringCandidate)
    assert isinstance(
        weighted_gram_candidate(weighted_wg, "occupied-cuda"), LoweringCandidate
    )
    with pytest.raises(ValueError):
        weighted_gram_candidate(weighted_wg, "occupied-scalar-cuda")  # type: ignore[arg-type]
    plain_nonsq, _ = canonical_regions("cuda", orbital_count=2)
    with pytest.raises(ValueError, match="square"):
        weighted_gram_candidate(plain_nonsq, "occupied-cuda")  # type: ignore[arg-type]

    # cuda_providers.py
    sp32 = IndexSpace("r32", "matrix", 32)
    xr = input_tensor(
        "xr", TensorSpec((im, Index("r", sp32)), dtype="float64", role="input")
    )
    prog_r = Program({"y": reduce_sum(xr, (1,))})
    t_info = cuda_target_info("sm_80")
    plan_r = plan_cuda(prog_r, t_info, schedule=TensorSchedule(threads=128, fuse=True))
    red_idx = next(i for i, st in enumerate(plan_r.steps) if st.node.op == "reduce")

    cands_default = reduction_provider_candidates(plan_r, red_idx)
    assert len(cands_default) >= 1
    base_target = cands_default[0].target
    assert base_target is not None
    caps_cub = TargetCapabilities(
        target=base_target.target,
        features=tuple(
            dict((*base_target.features, ("cub-block-reduce-header", True))).items()
        ),
    )
    cands_cub = reduction_provider_candidates(
        plan_r, red_idx, target_capabilities=caps_cub
    )
    assert sum(c.status == "ready" for c in cands_cub) > sum(
        c.status == "ready" for c in cands_default
    )
    assert resolved_lowering_candidates(plan_r)

    r_req = cands_default[0].request
    assert GeneratedReductionProvider().candidates(r_req, caps_cub)
    assert CubReductionProvider().candidates(r_req, caps_cub)

    assert r_req.scientific_identity is not None
    comp = CompilationIdentity(
        scientific_hash=r_req.scientific_identity, compiler_hash="a" * 64
    )
    full_cost = LoweringCost(
        source="unit-test",
        kind="estimated",
        prepare_ns=100,
        kernel_ns=500,
        cast_ns=0,
        pack_ns=0,
        refinement_ns=0,
        audit_ns=0,
        fallback_ns=0,
        launches=1,
    )
    stamped_cub = tuple(
        replace(
            c,
            providers=tuple(replace(p, version="1.0") for p in c.providers),
            cost=full_cost,
        )
        for c in cands_cub
    )
    binding = select_lowering_binding(r_req, caps_cub, comp, stamped_cub)
    bound_plan = bind_reduction_lowering(plan_r, red_idx, binding)
    validate_reduction_bindings(bound_plan)
    with pytest.raises(TypeError):
        resolved_lowering_candidates("not_a_plan")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bind_reduction_lowering(plan_r, red_idx, typing.cast("LoweringBinding", "bad"))


# ---------------------------------------------------------------------------
# 3. Zero/low-coverage common modules: resources, array_graph, homogeneous_schedule,
#    structure, special_functions, materialization, paths
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_common_resources_lifecycle_fallback_and_cpu_observation() -> None:
    """Exercise common/resources.py planning, from_dict, lower_memory_plans, ResourceSession, CpuResourceObservation."""
    budget = resources.ResourceBudget(
        host_bytes=10_000,
        pinned_host_bytes=4_000,
        per_device_bytes=((0, 2_000),),
        headroom_fraction=0.1,
    )
    ident = resources.ResourceIdentity(
        method="rhf",
        provider="toy",
        backend="cuda",
        precision="float64",
        topology='{"n": 4}',
        observables=("energy",),
        schedule="default",
    )
    assert len(ident.identity) == 64

    def _cand(
        name: str, dev_b: int, host_b: int, cost: int, p0: int = 0, p1: int = 0
    ) -> resources.ResourceCandidate:
        return resources.ResourceCandidate(
            name=name,
            mode="resident" if cost == 0 else "tiled",
            relative_cost=cost,
            estimates=(
                resources.ResourceEstimate(
                    name=f"{name}_dev",
                    space="device:0",
                    kind="workspace",
                    bytes=dev_b,
                    first_phase=p0,
                    last_phase=p1,
                    accounting="capacity_bound",
                ),
                resources.ResourceEstimate(
                    name=f"{name}_host",
                    space="pageable",
                    kind="workspace",
                    bytes=host_b,
                    first_phase=p0,
                    last_phase=p1,
                    accounting="capacity_bound",
                ),
            ),
        )

    req_a = resources.ResourceRequest(
        name="a",
        identity=ident,
        candidates=(_cand("hi", 1_500, 100, 0, 0, 0), _cand("lo", 600, 200, 1, 0, 0)),
    )
    req_b = resources.ResourceRequest(
        name="b",
        identity=ident,
        candidates=(_cand("b_hi", 1_200, 100, 0, 1, 1),),
    )

    plan = resources.plan_resources((req_a, req_b), budget)
    plan.require_feasible()
    payload = plan.to_dict()
    assert resources.ResourcePlan.from_dict(payload) == plan
    tampered = dict(payload)
    tampered["status"] = "infeasible"
    with pytest.raises(ValueError):
        resources.ResourcePlan.from_dict(tampered)

    lowered = resources.lower_memory_plans(plan, "device:0", phase=0)
    assert len(lowered) >= 1 and dict(lowered[0].selections)["a"] == "lo"

    # ResourceSession: advance phase 0 -> OOM fallback to "lo" -> advance phase 1 (releases phase 0)
    closed: list[str] = []

    class _Owner:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def close(self) -> None:
            closed.append(self.tag)

    attempts = {"a": 0}

    def _make_a(cur_plan: resources.ResourcePlan) -> _Owner:
        attempts["a"] += 1
        if dict(cur_plan.selections)["a"] == "hi":
            raise resources.ResourceAllocationError("device:0", "simulated oom")
        return _Owner("a_lo")

    with resources.ResourceSession(
        plan, {"a": _make_a, "b": lambda _p: _Owner("b_hi")}
    ) as sess:
        sess.advance(0)
        assert sess.provider("a").tag == "a_lo"
        assert len(sess.fallbacks) == 1
        sess.advance(1)
        assert "a_lo" in closed
        assert sess.provider("b").tag == "b_hi"
    assert "b_hi" in closed

    # CpuResourceObservation: available path + verify pass & fail + unavailable path
    def _begin(_workers: int) -> int:
        return 0

    def _end(peak_ptr: typing.Any, samples_ptr: typing.Any) -> int:
        ctypes.cast(peak_ptr, ctypes.POINTER(ctypes.c_uint64))[0] = 100
        ctypes.cast(samples_ptr, ctypes.POINTER(ctypes.c_uint64))[0] = 3
        return 0

    def _cuda(peak_ptr: typing.Any, samples_ptr: typing.Any) -> int:
        ctypes.cast(peak_ptr, ctypes.POINTER(ctypes.c_uint64))[0] = 200
        ctypes.cast(samples_ptr, ctypes.POINTER(ctypes.c_uint64))[0] = 2
        return 0

    fake_lib = SimpleNamespace(
        generativeqc_resource_tracking_begin_v1=_begin,
        generativeqc_resource_tracking_end_v1=_end,
        generativeqc_resource_tracking_cuda_v1=_cuda,
    )
    with resources.CpuResourceObservation(fake_lib) as obs:
        pass
    assert obs.to_dict()["status"] == "observed"
    obs.verify(plan)
    tiny_budget = resources.ResourceBudget(
        host_bytes=50,
        pinned_host_bytes=50,
        per_device_bytes=((0, 2_000),),
        headroom_fraction=0.0,
    )
    tiny_plan = resources.plan_resources(
        (
            resources.ResourceRequest(
                name="tiny",
                identity=ident,
                candidates=(_cand("t", 100, 10, 0, 0, 0),),
            ),
        ),
        tiny_budget,
    )
    with pytest.raises(RuntimeError):
        obs.verify(tiny_plan)

    with resources.CpuResourceObservation(object(), enabled=False) as obs_off:
        pass
    assert obs_off.to_dict()["status"] == "unavailable"
    with pytest.raises(ValueError):
        resources.CpuResourceObservation(object(), cpu_workers=2)


@pytest.mark.cross_backend
def test_common_array_graph_homogeneous_structure_special_mat_and_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise array_graph, homogeneous_schedule, structure, special_functions, materialization, paths."""
    # 1. common/special_functions.py
    assert special_functions.eval_erfcx(0.0) == pytest.approx(1.0, rel=1e-12)
    assert special_functions.eval_erfcx(1.0) == pytest.approx(
        math.erfc(1.0) * math.e, rel=1e-12
    )
    assert special_functions.eval_erfcx(25.0) == pytest.approx(
        1.0 / (math.sqrt(math.pi) * 25.0), rel=1e-2
    )
    assert special_functions.eval_erfcx(1e6) == pytest.approx(
        1.0 / (math.sqrt(math.pi) * 1e6), rel=1e-9
    )
    assert special_functions.eval_e1_scaled(1.0) == pytest.approx(
        0.5963473623231941, rel=1e-12
    )
    for x in (1e-4, 0.5, 1.5, 10.0, 100.0):
        val = special_functions.eval_e1_scaled(x)
        assert math.isfinite(val) and val > 0.0
        if x >= 10.0:
            assert (1.0 / (x + 1.0)) < val < (1.0 / x)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            special_functions.eval_e1_scaled(bad)

    # 2. common/array_graph.py (all scalar ops + lazy piecewise select_le + array_execution override)
    class _Node:
        def __init__(
            self,
            ident: int,
            op: str,
            payload: typing.Any = None,
            args: tuple[int, ...] = (),
        ) -> None:
            self.identifier = ident
            self.operation = op
            self.payload = payload
            self.arguments = args

    class _Graph:
        def __init__(self, nodes: list[_Node]) -> None:
            self.nodes = nodes

        def topological_order(self, _roots: typing.Sequence[_Node]) -> list[int]:
            return [n.identifier for n in self.nodes]

    n0 = _Node(0, "variable", "x")
    n1 = _Node(1, "constant", 2.0)
    n2 = _Node(2, "add", None, (0, 1))
    n3 = _Node(3, "multiply", None, (2, 1))
    n4 = _Node(4, "reciprocal", None, (3,))
    n5 = _Node(5, "power", 0.5, (2,))
    n6 = _Node(6, "exp", None, (4,))
    n7 = _Node(7, "cbrt", None, (2,))
    n8 = _Node(8, "log", None, (2,))
    n9 = _Node(9, "log1p", None, (4,))
    n10 = _Node(10, "expm1", None, (4,))
    n11 = _Node(11, "atan", None, (0,))
    n12 = _Node(12, "asinh", None, (0,))
    n13 = _Node(13, "erf", None, (0,))
    n14 = _Node(14, "erfcx", None, (0,))
    n15 = _Node(15, "e1_scaled", None, (2,))
    g = _Graph([n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15])
    xv = np.array([0.5, 1.5], dtype=np.float64)
    vals = array_graph.evaluate_array_graph(
        g, [n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15], {"x": xv}
    )
    n2_ref = xv + 2.0
    n4_ref = 1.0 / (n2_ref * 2.0)
    expected_ag = [
        np.sqrt(n2_ref),
        np.exp(n4_ref),
        np.cbrt(n2_ref),
        np.log(n2_ref),
        np.log1p(n4_ref),
        np.expm1(n4_ref),
        np.arctan(xv),
        np.arcsinh(xv),
        np.array([math.erf(float(v)) for v in xv]),
        np.array([special_functions.eval_erfcx(float(v)) for v in xv]),
        np.array([special_functions.eval_e1_scaled(float(v)) for v in n2_ref]),
    ]
    for got_v, exp_v in zip(vals, expected_ag, strict=True):
        np.testing.assert_allclose(got_v, exp_v, rtol=1e-12, atol=1e-12)

    # Piecewise select_le: inactive branch takes reciprocal of 0 only on unused lane
    p0 = _Node(0, "variable", "x")
    p1 = _Node(1, "constant", 0.0)
    p2 = _Node(2, "constant", 1.0)
    p3 = _Node(3, "reciprocal", None, (0,))
    p4 = _Node(4, "select_le", None, (0, 1, 2, 3))
    gp = _Graph([p0, p1, p2, p3, p4])
    pw = array_graph.evaluate_array_graph(gp, [p4], {"x": np.array([0.0, 2.0])})[0]
    np.testing.assert_allclose(pw, np.array([1.0, 0.5]))

    # 3. common/homogeneous_schedule.py
    r1 = homogeneous_schedule.HomogeneousTaskRange(
        (1, 0), (2,), task_count=3, work_per_task=4
    )
    r2 = homogeneous_schedule.HomogeneousTaskRange(
        (1, 1), (3,), task_count=2, work_per_task=10
    )
    assert r1.weighted_work == 12 and r2.to_payload()["work_per_task"] == 10
    sched = homogeneous_schedule.HomogeneousTaskSchedule(
        packet_capacity=1,
        execution=homogeneous_schedule.HomogeneousExecution.COOPERATIVE,
        profitability=GpuProfitability(),
        target_identity="sm_80",
    )
    assert sched.ordered((r1, r2)) == (r2, r1)
    assert len(sched.packets((r1, r2))) == 2 and len(sched.identity) == 64
    with pytest.raises(TypeError):
        sched.ordered(("bad",))  # type: ignore[arg-type]

    # 4. common/structure.py (synthetic package tree covering valid + invalid imports)
    pkg = tmp_path / "generative_compiler"
    (pkg / "common").mkdir(parents=True)
    (pkg / "tensor").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "common" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "common" / "bad.py").write_text(
        "from generative_compiler.tensor import ir\nimport torch\n", encoding="utf-8"
    )
    (pkg / "tensor" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "tensor" / "ok.py").write_text(
        "from ..common import paths\n", encoding="utf-8"
    )
    audit = structure.audit_structure(pkg)
    assert len(audit["errors"]) >= 2
    assert any("bad.py" in e and "tensor" in e for e in audit["errors"])
    assert any("bad.py" in e and "torch" in e for e in audit["errors"])
    assert not any("ok.py" in e for e in audit["errors"])

    # 5. common/materialization.py
    sid = common_mat.source_identity()
    assert len(sid) == 64
    req_m = common_mat.MaterializationRuleRequest(
        origin="tensor",
        source_identity=sid,
        subject={"name": "eri"},
        producer={"op": "einsum"},
        consumers=({"op": "add"},),
        retained_output=False,
        allow_reassociation=True,
        max_materialized_bytes=4096,
    )
    assert req_m.to_payload()["external_rule_families"] == [
        "factorized-source",
        "block-source",
    ]
    for sk in (
        "exact-address-domain",
        "full-domain",
        "union-upper-bound",
        "unknown",
        "missing-structured-ir",
    ):
        certified = sk in ("exact-address-domain", "full-domain", "union-upper-bound")
        diag = common_mat.materialization_diagnostic(
            origin="tensor",
            subject={"name": "eri"},
            dense_elements=100,
            support_kind=sk,
            written_elements="50" if certified else None,
            domains=({"kind": "triangle"},) if certified else (),
            certificate_scope="unit",
            unknown_reason="test" if sk == "unknown" else None,
            rule_request=req_m if sk == "exact-address-domain" else None,
        )
        assert diag["support"]["status"] == sk
    with pytest.raises(ValueError):
        common_mat.materialization_diagnostic(
            origin="tensor",
            subject={"name": "eri"},
            dense_elements=100,
            support_kind="bad_kind",  # type: ignore[arg-type]
            certificate_scope="unit",
        )

    # 6. common/paths.py
    f = tmp_path / "p.txt"
    f.write_text("v1", encoding="utf-8")
    h1 = common_paths.cached_file_hash(f)
    assert common_paths.cached_file_hash(f) == h1
    f.write_text("v2-longer", encoding="utf-8")
    assert common_paths.cached_file_hash(f) != h1
    assert common_paths.source_root().is_dir()
    assert common_paths.asset_path("src/tensor/cuda_resident.cuh").is_file()
    assert common_paths.source_hashes("tensor")
    with pytest.raises(ValueError):
        common_paths.asset_path("../escape.txt")
    with pytest.raises(ValueError):
        common_paths.source_hashes("nonexistent_family")
    monkeypatch.setattr(common_paths, "PACKAGE", tmp_path / "empty_pkg")
    with pytest.raises(ValueError):
        common_paths.source_root()
