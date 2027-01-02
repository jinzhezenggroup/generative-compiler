"""Comprehensive pure-Python/NumPy branch coverage tests for hessian_coloring and linear_map_push."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, cast

import numpy as np
import pytest
from generative_compiler.opt.linear_map_push import (
    LinearMapPushStats,
    _AxisTag,
    _is_cardinality_expanding_select,
    _is_cardinality_reducing_scatter,
    _propagate_view_tags,
    _unique_indices,
    push_linear_maps,
)
from generative_compiler.tensor import (
    HessianColoringCache,
    HessianColoringPlan,
    HessianSupport,
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    accumulate_compressed_hessian_training_gradients,
    clear_default_hessian_coloring_cache,
    color_column_intersection_graph,
    execute,
    infer_hessian_support,
    pack_hessian_targets,
    plan_hessian_coloring,
    transpose_program,
    validate_explicit_hessian_support,
    verify_support_coloring,
)
from generative_compiler.tensor.dynamic_symbolic import SymDim
from generative_compiler.tensor.hessian_coloring import (
    _DENSE_HESS,
    _AbstractTensor,
    _DenseFallback,
    _dsatur_color,
    _eval_int64_node,
    _expand_to_axes,
    _hess_add_outer,
    _hess_dict_to_adjacency,
    _hess_union,
    _resolve_energy_output,
    _smallest_last_order,
    _validate_control_feed,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    atan2,
    broadcast,
    compare,
    concat,
    constant,
    cubic_spline_1d,
    divide,
    einsum,
    erf,
    gather,
    grouped_einsum,
    indexed_gather,
    input_tensor,
    multiply,
    power,
    reduce_sum,
    reshape,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    sin,
    slice_tensor,
    stop_gradient,
    transpose,
    where,
)
from generative_compiler.tensor.ir import (
    cast as ir_cast,
)


def _idx(name: str, extent: int, space_name: str | None = None) -> Index:
    """Create a TensorIR Index with a deterministic extent-backed IndexSpace."""
    sname = space_name or f"_array_extent_{extent}"
    return Index(name, IndexSpace(sname, "matrix", extent))


def _inp(
    name: str,
    indices: tuple[Index, ...],
    *,
    dtype: str = "float64",
    differentiable: bool = False,
) -> Node:
    """Create a TensorIR input node."""
    role = "parameter" if differentiable else "input"
    return input_tensor(
        name,
        TensorSpec(indices, dtype=dtype, role=role, differentiable=differentiable),
    )


def _vjp_grad(
    program: Program,
    output_name: str,
    input_name: str,
    feeds: dict[str, np.ndarray],
) -> np.ndarray:
    """Evaluate exact reverse-mode gradient d(output)/d(input) via TensorIR VJP."""
    vjp = transpose_program(
        program,
        (output_name,),
        inputs=(input_name,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    seed_name = next(iter(vjp.input_map))
    grad_name = next(k for k, v in vjp.output_map.items() if v == input_name)
    out_dt = np.dtype(program.outputs[output_name].spec.dtype)
    full_feeds = {**feeds, seed_name: np.array(1.0, dtype=out_dt)}
    return np.asarray(execute(vjp.program, full_feeds).outputs[grad_name])


def _finite_diff_hessian(
    program: Program,
    feeds: dict[str, np.ndarray],
    coord_name: str = "coord",
    eps: float = 1e-5,
) -> np.ndarray:
    """Compute central-difference Hessian of scalar energy wrt ``coord_name``."""
    x0 = np.asarray(feeds[coord_name], dtype=np.float64)
    d = x0.size
    h = np.zeros((d, d), dtype=np.float64)
    out_name = next(iter(program.outputs))

    def _eval(x_flat: np.ndarray) -> float:
        f = dict(feeds)
        f[coord_name] = x_flat.reshape(x0.shape)
        return float(execute(program, f).outputs[out_name])

    base = x0.ravel()
    f0 = _eval(base)
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = eps
        h[i, i] = (_eval(base + ei) - 2.0 * f0 + _eval(base - ei)) / (eps * eps)
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = eps
            val = (
                _eval(base + ei + ej)
                - _eval(base + ei - ej)
                - _eval(base - ei + ej)
                + _eval(base - ei - ej)
            ) / (4.0 * eps * eps)
            h[i, j] = val
            h[j, i] = val
    return h


# ===========================================================================
# Part 1: hessian_coloring coverage tests
# ===========================================================================


def test_hessian_support_properties_covers_and_validation_errors() -> None:
    """Exercise HessianSupport validation, properties, to_coord_mask, and covers."""
    # Negative coord_shape dimension rejected.
    with pytest.raises(ValueError, match="non-negative"):
        HessianSupport((-1, 3), "atom", np.zeros((1, 1), dtype=np.bool_))

    # Invalid granularity rejected.
    with pytest.raises(ValueError, match="granularity"):
        HessianSupport((2, 3), cast("Any", "invalid"), np.zeros((2, 2), dtype=np.bool_))

    # Wrong adjacency shape rejected.
    with pytest.raises(ValueError, match="adjacency must have shape"):
        HessianSupport((2, 3), "atom", np.zeros((3, 3), dtype=np.bool_))

    # nnz_coord and density for atom vs coord vs empty (D=0).
    adj_atom = np.eye(4, dtype=np.bool_)
    sup_atom = HessianSupport((4, 3), "atom", adj_atom)
    assert sup_atom.nnz_coord == 4 * 9
    assert np.isclose(sup_atom.density, 36.0 / 144.0)
    assert sup_atom.n_blocks == 4 and sup_atom.n_atoms == 4
    assert sup_atom.block_size == 3 and sup_atom.coord_axis_size == 3

    sup_coord = HessianSupport((4, 3), "coord", sup_atom.to_coord_mask())
    assert sup_coord.nnz_coord == 36
    assert np.isclose(sup_coord.density, 36.0 / 144.0)
    np.testing.assert_array_equal(sup_coord.to_coord_mask(), sup_atom.to_coord_mask())

    # block_size == 1 fast path in to_coord_mask.
    sup_1d = HessianSupport((4,), "block", np.eye(4, dtype=np.bool_))
    np.testing.assert_array_equal(sup_1d.to_coord_mask(), np.eye(4, dtype=np.bool_))

    # Zero-size coord_shape -> density == 0.0.
    sup_empty = HessianSupport((0, 3), "atom", np.zeros((0, 0), dtype=np.bool_))
    assert sup_empty.full_directions == 0
    assert sup_empty.density == 0.0

    # covers(): mismatched coord_shape returns False; mixed atom/coord uses to_coord_mask.
    sup_other_shape = HessianSupport((3, 3), "atom", np.eye(3, dtype=np.bool_))
    assert sup_atom.covers(sup_other_shape) is False
    assert sup_atom.covers(sup_coord) is True
    assert sup_coord.covers(sup_atom) is True

    # Narrower coord support does NOT cover broader atom support.
    narrow_mask = sup_atom.to_coord_mask()
    narrow_mask[0, 1] = False
    sup_narrow = HessianSupport((4, 3), "coord", narrow_mask)
    assert sup_atom.covers(sup_narrow) is True
    assert sup_narrow.covers(sup_atom) is False


def test_hessian_coloring_plan_and_cache_edge_cases() -> None:
    """Exercise HessianColoringPlan edge properties/methods and HessianColoringCache."""
    # Empty support (0 active columns) -> num_colors=0 -> compression_ratio=inf.
    sup_zero = HessianSupport((3, 2), "atom", np.zeros((3, 3), dtype=np.bool_))
    plan_zero = plan_hessian_coloring(
        coord_shape=(3, 2), explicit_support=sup_zero, use_cache=False
    )
    assert plan_zero.used_coloring is True
    assert plan_zero.num_colors == 0
    assert plan_zero.num_block_colors == 0
    assert plan_zero.compression_ratio == float("inf")
    dirs_zero = plan_zero.build_directions(dtype="float64")
    assert dirs_zero.shape == (0, 3, 2)
    packed_zero, oos_zero = plan_zero.pack_targets(
        np.ones((6, 6), dtype=np.float64), hessian_weight=2.0
    )
    assert packed_zero.shape == (0, 3, 2)
    assert np.isclose(oos_zero, 0.5 * 2.0 * 36.0)

    # Zero full_directions -> compression_ratio == 1.0.
    sup_d0 = HessianSupport((0, 2), "atom", np.zeros((0, 0), dtype=np.bool_))
    plan_d0 = HessianColoringPlan(
        support=sup_d0,
        coord_shape=(0, 2),
        granularity="coord",
        colors=np.zeros((0,), dtype=np.int64),
        num_atom_colors=None,
        num_colors=0,
        full_directions=0,
        used_coloring=False,
        fallback_reason="empty",
        planning_time_s=0.0,
    )
    assert plan_d0.compression_ratio == 1.0
    assert plan_d0.coord_colors().shape == (0,)

    # Fallback plan coord_colors returns arange(D).
    sup_dense = HessianSupport((2, 2), "atom", np.ones((2, 2), dtype=np.bool_))
    plan_fb = plan_hessian_coloring(
        coord_shape=(2, 2), explicit_support=sup_dense, use_cache=False
    )
    assert plan_fb.used_coloring is False
    np.testing.assert_array_equal(plan_fb.coord_colors(), np.arange(4, dtype=np.int64))

    # Cache validation and LRU eviction + find_covering_superset (miss and best pick).
    with pytest.raises(ValueError, match="max_entries"):
        HessianColoringCache(max_entries=0)

    cache = HessianColoringCache(max_entries=2)
    # Two supersets with different tightness over a diagonal support on (6, 2).
    adj_diag = np.eye(6, dtype=np.bool_)
    adj_1hop = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]) <= 1
    adj_2hop = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]) <= 2
    p2 = plan_hessian_coloring(
        coord_shape=(6, 2), explicit_support=adj_2hop, cache=cache
    )
    p1 = plan_hessian_coloring(
        coord_shape=(6, 2), explicit_support=adj_1hop, cache=cache
    )
    assert cache.size == 2
    sup_diag = validate_explicit_hessian_support(adj_diag, (6, 2))
    best = cache.find_covering_superset(sup_diag)
    assert best is not None and best.num_colors == p1.num_colors < p2.num_colors

    # Miss when granularity mismatches.
    sup_diag_coord = validate_explicit_hessian_support(
        adj_diag, (6, 2), granularity="atom"
    )
    sup_coord_only = HessianSupport((6, 2), "coord", sup_diag_coord.to_coord_mask())
    assert cache.find_covering_superset(sup_coord_only) is None

    # LRU eviction on 3rd distinct entry.
    plan_hessian_coloring(coord_shape=(6, 2), explicit_support=adj_diag, cache=cache)
    assert cache.size == 2
    cache.clear()
    assert cache.size == 0


def test_validate_explicit_hessian_support_formats_and_errors() -> None:
    """Exercise every explicit support input format and validation error path."""
    # Invalid granularity / negative coord_shape.
    with pytest.raises(ValueError, match="granularity"):
        validate_explicit_hessian_support(
            np.eye(2), (2, 3), granularity=cast("Any", "bad")
        )
    with pytest.raises(ValueError, match="non-negative"):
        validate_explicit_hessian_support(np.eye(2), (-2, 3))

    # HessianSupport conversion paths.
    asym_atom = np.array([[True, True], [False, True]], dtype=np.bool_)
    sup_asym = HessianSupport((2, 3), "atom", asym_atom)
    with pytest.raises(ValueError, match="coord_shape"):
        validate_explicit_hessian_support(sup_asym, (3, 3))
    with pytest.raises(ValueError, match="symmetric"):
        validate_explicit_hessian_support(sup_asym, (2, 3), require_symmetric=True)

    # atom -> coord, atom -> block, symmetrize=False, and coord -> atom rejection.
    sup_to_coord = validate_explicit_hessian_support(
        sup_asym, (2, 3), granularity="coord", symmetrize=False
    )
    assert sup_to_coord.granularity == "coord"
    assert not np.array_equal(sup_to_coord.adjacency, sup_to_coord.adjacency.T)

    sup_to_block = validate_explicit_hessian_support(
        sup_asym, (2, 3), granularity="block", symmetrize=True
    )
    assert sup_to_block.granularity == "block"
    assert np.array_equal(sup_to_block.adjacency, sup_to_block.adjacency.T)

    with pytest.raises(ValueError, match="cannot narrow"):
        validate_explicit_hessian_support(sup_to_coord, (2, 3), granularity="atom")

    # CSR format: valid, empty size=0, and all error paths.
    csr_empty = validate_explicit_hessian_support(
        ("csr", np.array([0], dtype=np.int64), np.array([], dtype=np.int64)),
        (0, 3),
        granularity="atom",
    )
    assert csr_empty.adjacency.shape == (0, 0)

    with pytest.raises(ValueError, match="empty CSR"):
        validate_explicit_hessian_support(
            ("csr", np.array([1], dtype=np.int64), np.array([], dtype=np.int64)),
            (0, 3),
            granularity="atom",
        )
    with pytest.raises(ValueError, match="indptr must be a 1D integer"):
        validate_explicit_hessian_support(
            ("csr", np.array([0.0, 1.0]), np.array([0])),
            (1, 3),
            granularity="atom",
        )
    with pytest.raises(ValueError, match="indices must be a 1D integer"):
        validate_explicit_hessian_support(
            ("csr", np.array([0, 1]), np.array([0.0])),
            (1, 3),
            granularity="atom",
        )
    with pytest.raises(ValueError, match="indptr length"):
        validate_explicit_hessian_support(
            ("csr", np.array([0, 1, 2]), np.array([0, 1])),
            (4, 3),
            granularity="atom",
        )
    with pytest.raises(ValueError, match="endpoints"):
        validate_explicit_hessian_support(
            ("csr", np.array([1, 1, 1]), np.array([], dtype=np.int64)),
            (2, 3),
            granularity="atom",
        )
    with pytest.raises(ValueError, match="monotonically"):
        validate_explicit_hessian_support(
            ("csr", np.array([0, 2, 1]), np.array([0])),
            (2, 3),
            granularity="atom",
        )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_explicit_hessian_support(
            ("csr", np.array([0, 1, 1]), np.array([5])),
            (2, 3),
            granularity="atom",
        )

    # _resolve_size: coord-level CSR inferred automatically, block_size=1 auto, and ambiguous size error.
    csr_coord = validate_explicit_hessian_support(
        {"indptr": np.array([0, 1, 1, 1, 1, 1, 1]), "indices": np.array([0])},
        (2, 3),
    )
    assert csr_coord.granularity == "coord"
    csr_1d = validate_explicit_hessian_support(
        {"indptr": np.array([0, 1, 2, 2]), "indices": np.array([0, 1])},
        (3,),
    )
    assert csr_1d.granularity == "atom"
    with pytest.raises(ValueError, match="cannot infer support granularity"):
        validate_explicit_hessian_support(
            {
                "indptr": np.array([0, 0, 0, 0, 0]),
                "indices": np.array([], dtype=np.int64),
            },
            (2, 3),
        )

    # Mapping with rows/cols and invalid mapping.
    sup_rc = validate_explicit_hessian_support(
        {"rows": np.array([0, 1]), "cols": np.array([1, 0])},
        (3, 2),
        granularity="block",
    )
    assert sup_rc.granularity == "block" and sup_rc.adjacency[0, 1]
    with pytest.raises(ValueError, match="mapping support"):
        validate_explicit_hessian_support({"bad": [0]}, (3, 2))

    # Untagged 2-tuple (rows, cols) with explicit coord granularity + edge pair errors.
    sup_pair_coord = validate_explicit_hessian_support(
        (np.array([0, 2]), np.array([1, 3])),
        (2, 2),
        granularity="coord",
        symmetrize=False,
    )
    assert sup_pair_coord.granularity == "coord"
    assert sup_pair_coord.adjacency[0, 1] and not sup_pair_coord.adjacency[1, 0]

    # Empty edge pairs and invalid edge pairs.
    sup_empty_pairs = validate_explicit_hessian_support(
        {"rows": np.array([], dtype=np.int64), "cols": np.array([], dtype=np.int64)},
        (3, 2),
    )
    assert not np.any(sup_empty_pairs.adjacency)
    with pytest.raises(ValueError, match="matching shapes"):
        validate_explicit_hessian_support(
            {"rows": np.array([[0]]), "cols": np.array([0])}, (3, 2)
        )
    with pytest.raises(ValueError, match="integer dtype"):
        validate_explicit_hessian_support(
            {"rows": np.array([0.0]), "cols": np.array([1.0])}, (3, 2)
        )
    with pytest.raises(ValueError, match="col indices out of bounds"):
        validate_explicit_hessian_support(
            {"rows": np.array([0]), "cols": np.array([9])}, (3, 2)
        )
    with pytest.raises(ValueError, match="matching lengths"):
        validate_explicit_hessian_support((np.array([0, 1]), np.array([0])), (3, 2))

    # 4D array (*coord_shape, *coord_shape), pair list with coord granularity, empty list, unsupported shape.
    arr_4d = np.zeros((2, 3, 2, 3), dtype=np.bool_)
    arr_4d[0, 1, 1, 2] = True
    sup_4d = validate_explicit_hessian_support(arr_4d, (2, 3))
    assert sup_4d.granularity == "coord"
    assert sup_4d.adjacency[1, 5] and sup_4d.adjacency[5, 1]

    sup_pairs_coord = validate_explicit_hessian_support(
        [(0, 1), (2, 3)], (2, 2), granularity="coord"
    )
    assert sup_pairs_coord.granularity == "coord" and sup_pairs_coord.adjacency[0, 1]

    sup_empty_list_auto = validate_explicit_hessian_support([], (2, 2))
    assert sup_empty_list_auto.granularity == "atom"
    sup_empty_list_coord = validate_explicit_hessian_support(
        [], (2, 2), granularity="coord"
    )
    assert sup_empty_list_coord.granularity == "coord"

    with pytest.raises(ValueError, match="unsupported explicit support shape"):
        validate_explicit_hessian_support(np.ones((2, 3, 4)), (2, 2))


def test_abstract_helpers_and_control_feed_validation() -> None:
    """Directly exercise internal abstract helpers, output resolution, and control feed validation."""
    # _hess_union edge cases: _DENSE_HESS, identical dict, len(h1) < len(h2).
    d1 = {0: 0b01}
    d2 = {0: 0b10, 1: 0b11}
    assert _hess_union(_DENSE_HESS, d1) is _DENSE_HESS
    assert _hess_union(d1, _DENSE_HESS) is _DENSE_HESS
    assert _hess_union(d1, d1) is d1
    merged = _hess_union(d1, d2)
    assert merged == {0: 0b11, 1: 0b11}

    # _hess_add_outer edge cases: _DENSE_HESS, full_mask x full_mask, and saturation to _DENSE_HESS.
    assert _hess_add_outer(_DENSE_HESS, 0b1, 0b1, 0b11, 2) is _DENSE_HESS
    assert _hess_add_outer(None, 0b11, 0b11, 0b11, 2) is _DENSE_HESS
    partial = _hess_add_outer(None, 0b01, 0b11, 0b11, 2)
    saturated = _hess_add_outer(partial, 0b10, 0b10, 0b11, 2)
    assert saturated is _DENSE_HESS

    # _AbstractTensor.uniform with zero dep/hess returns constant.
    u_const = _AbstractTensor.uniform((3, 2), 0, None)
    assert u_const.is_const

    # _expand_to_axes: const (normal & budget exceeded), uniform, and partial broadcast (normal & budget).
    d_c, h_c = _expand_to_axes(u_const, (0,), 10)
    assert d_c == [0, 0, 0] and h_c == [None, None, None]
    with pytest.raises(_DenseFallback):
        _expand_to_axes(u_const, (0, 1), 2)
    u_active = _AbstractTensor.uniform((3, 2), 0b01, {0: 0b01})
    d_u, h_u = _expand_to_axes(u_active, (0,), 10)
    assert d_u == [1, 1, 1] and h_u == [{0: 1}] * 3
    with pytest.raises(_DenseFallback):
        _expand_to_axes(u_active, (0, 1), 2)
    t_ax0 = _AbstractTensor((2, 3), False, (0,), (0b01, 0b10), (None, None))
    d_b, _ = _expand_to_axes(t_ax0, (0, 1), 10)
    assert d_b == [1, 1, 1, 2, 2, 2]

    # _hess_dict_to_adjacency for None and _DENSE_HESS.
    np.testing.assert_array_equal(
        _hess_dict_to_adjacency(None, 3), np.zeros((3, 3), dtype=np.bool_)
    )
    np.testing.assert_array_equal(
        _hess_dict_to_adjacency(_DENSE_HESS, 3), np.ones((3, 3), dtype=np.bool_)
    )

    # _resolve_energy_output: missing explicit, "out", single custom, ambiguous multi-output.
    x = _inp("coord", (), differentiable=True)
    p_out = Program({"out": x})
    assert _resolve_energy_output(p_out, None) == "out"
    with pytest.raises(ValueError, match="not found"):
        _resolve_energy_output(p_out, "missing")
    p_custom = Program({"e_tot": x})
    assert _resolve_energy_output(p_custom, None) == "e_tot"
    p_ambig = Program({"e1": x, "e2": add(x, x)})
    with pytest.raises(ValueError, match="ambiguous"):
        _resolve_energy_output(p_ambig, None)

    # _validate_control_feed: bool valid/invalid, int64 invalid, float fallback.
    np.testing.assert_array_equal(
        _validate_control_feed("m", np.array([True, False]), "bool"),
        np.array([True, False]),
    )
    with pytest.raises(ValueError, match="bool dtype"):
        _validate_control_feed("m", np.array([1, 0]), "bool")
    with pytest.raises(ValueError, match="integer dtype"):
        _validate_control_feed("idx", np.array([True, False]), "int64")
    np.testing.assert_array_equal(
        _validate_control_feed("f", [1, 2], "float64"),
        np.array([1.0, 2.0]),
    )

    # _smallest_last_order and _dsatur_color with empty active_cols.
    assert _smallest_last_order([0, 0], []) == []
    assert _dsatur_color([0, 0], [], 2) == ([-1, -1], 0)


def test_infer_hessian_support_elementwise_transcendentals_and_special_ops() -> None:
    """Exercise cast, where, add(0), divide, power(0/1/2), atan2, cubic_spline_1d, scaled_bilinear."""
    n = 4
    a_i = _idx("a", n)
    c_i = _idx("c", 2)
    k_i = _idx("k", 4)
    w_i = _idx("w", 2)
    col_i = _idx("col", 4)
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    param = _inp("param", (a_i, c_i), differentiable=False)
    mask = _inp("mask", (a_i, c_i), dtype="bool")
    spline_tbl = _inp("tbl", (k_i, w_i, col_i), dtype="float64")

    # 1. Power(0) -> const, power(1) -> linear, power(2) -> diagonal Hessian;
    #    cast, where, sin(const), const/coord, coord/coord, atan2, cubic_spline_1d, scaled_bilinear!
    c0 = power(coord, 0)  # constant
    lin_c = power(coord, 1)  # linear
    p2 = power(coord, 2)  # nonlinear diagonal
    c_cast = ir_cast(coord, "float64")
    c_sel = where(mask, c_cast, param)
    sin_const = sin(param)
    inv_c = divide(param, coord)  # const / v -> nonlinear diagonal
    ratio_c = divide(coord, c_sel)  # u / v -> nonlinear diagonal
    ang = atan2(coord, param)  # diagonal
    # cubic_spline_1d on 1D reduced coord[:, 0]
    x0 = slice_tensor(coord, ((0, n), (0, 1)))
    x0_1d = reshape(x0, (a_i,))
    spl = cubic_spline_1d(x0_1d, spline_tbl, Fraction(0), Fraction(1))
    # scaled_bilinear: both all-const and coord-dependent!
    sb_const = scaled_bilinear(param, param, param, param, param, param)
    sb_active = scaled_bilinear(coord, param, param, coord, param, param)
    # add with a zero-coefficient term + all-const union
    const_sum = add(c0, sin_const, sb_const)
    combined = add(
        lin_c,
        p2,
        inv_c,
        ratio_c,
        ang,
        sb_active,
        const_sum,
        coefficients=(1, 1, 1, 1, 1, 1, 0),
    )
    energy = add(reduce_sum(combined, (0, 1)), reduce_sum(spl, (0, 1)))
    prog = Program({"energy": energy})

    feeds = {
        "coord": np.linspace(0.5, 2.0, n * 2).reshape(n, 2),
        "param": np.linspace(1.1, 2.5, n * 2).reshape(n, 2),
        "mask": np.array([[True, False]] * n, dtype=np.bool_),
        "tbl": np.ones((4, 2, 4), dtype=np.float64),
    }
    sup = infer_hessian_support(prog, feeds)
    assert sup.eligible is True
    # Purely per-atom operations -> exact diagonal atom adjacency!
    np.testing.assert_array_equal(sup.adjacency, np.eye(n, dtype=np.bool_))

    # 2. cubic_spline_1d with coord-dependent spline table triggers conservative fallback.
    #    Use a non-differentiable coord input (inferred by name) so IR accepts the table.
    coord_nd = _inp("coord", (a_i, c_i), differentiable=False)
    x0_nd = reshape(slice_tensor(coord_nd, ((0, n), (0, 1))), (a_i,))
    bad_tbl = broadcast(x0_nd, (a_i, w_i, col_i), (0,))
    spl_bad = cubic_spline_1d(x0_nd, bad_tbl, Fraction(0), Fraction(1))
    sup_bad = infer_hessian_support(
        Program({"energy": reduce_sum(spl_bad, (0, 1))}), feeds
    )
    assert sup_bad.eligible is False
    assert sup_bad.fallback_reason == "coord_dependent_spline_table"

    # 3. Elementwise union budget exceeded triggers fallback.
    e_hi = add(coord, param)
    sup_budget = infer_hessian_support(
        Program({"energy": reduce_sum(multiply(e_hi, coord), (0, 1))}),
        feeds,
        max_tracked_cells=2,
    )
    assert sup_budget.eligible is False
    assert sup_budget.fallback_reason == "atom_count_exceeds_tracked_budget"


def test_infer_hessian_support_layout_ops_transpose_broadcast_reduce_slice_reshape() -> (
    None
):
    """Exercise transpose, broadcast (with axis perm), partial reduce_sum, slice, and general reshape."""
    n = 4
    a_i = _idx("a", n)
    b_i = _idx("b", n)
    c_i = _idx("c", 2)
    two_i = _idx("two", 2)
    h_i = _idx("h", 2)
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    const_2d = _inp("const_2d", (a_i, c_i), differentiable=False)

    # 1. Pairwise tensor with TWO tracked axes (a_i, b_i), then transpose((1, 0)),
    #    broadcast with non-monotonic axis mapping, slice, and partial reduce_sum over axis 1!
    x1d = reshape(slice_tensor(coord, ((0, n), (0, 1))), (a_i,))  # (4,) tracked=(0,)
    # Permuting broadcast: (a,) -> (b, a) via axes=(1,)
    x_ba = broadcast(x1d, (b_i, a_i), (1,))
    x_ab = broadcast(x1d, (a_i, b_i), (0,))
    # Pairwise sum on (a, b) with 2 tracked axes -> slice to only first 2 pairs along b!
    pair_ab = add(x_ab, x_ba)  # tracked_axes=(0, 1)
    # Transpose 2 tracked axes (non-identity perm (1, 0))!
    pair_t = transpose(pair_ab, (1, 0))
    # Permuting broadcast of 2-tracked-axis tensor into 3D (2, a, b) with axes=(2, 1)!
    pair_3d = broadcast(pair_t, (c_i, a_i, b_i), (2, 1))
    # Slice along tracked axes so each atom only pairs with atoms {0, 1}.
    pair_sl = slice_tensor(pair_3d, ((0, 2), (0, n), (0, 2)))
    # Nonlinear square couples each atom i with {0, 1}, NOT with {2, 3}!
    pair_nl = multiply(pair_sl, pair_sl)
    # Partial reduce_sum over axis 2 (one of two tracked axes) and axis 0 (untracked)!
    red_partial = reduce_sum(pair_nl, (2,))
    # Transpose constant / untracked tensors too.
    t_const = transpose(const_2d, (1, 0))
    b_const = broadcast(reduce_sum(const_2d, (0, 1)), (c_i, a_i), ())
    sl_const = slice_tensor(const_2d, ((0, 2), (0, 2)))
    energy = add(
        reduce_sum(red_partial, (0, 1)),
        reduce_sum(t_const, (0, 1)),
        reduce_sum(b_const, (0, 1)),
        reduce_sum(sl_const, (0, 1)),
    )
    prog = Program({"energy": energy})
    feeds = {
        "coord": np.arange(1, n * 2 + 1, dtype=np.float64).reshape(n, 2),
        "const_2d": np.ones((n, 2), dtype=np.float64),
    }
    sup = infer_hessian_support(prog, feeds)
    assert sup.eligible is True
    # Atoms 2 and 3 never couple with each other because slice restricted the second axis to {0, 1}!
    assert sup.adjacency[2, 3] == False  # noqa: E712
    assert sup.adjacency[0, 2] == True  # noqa: E712
    # Verify inferred support covers numerical finite-difference Hessian!
    fd_h = _finite_diff_hessian(prog, feeds)
    mask = sup.to_coord_mask()
    assert np.max(np.abs(fd_h[~mask])) < 1e-8

    # 2. General reshape (splitting tracked axis (4, 2) -> (2, 2, 2) with untracked suffix,
    #    and merging back to (4, 2)) + same-shape reshape + untracked reshape + budget fallback!
    r_split = reshape(coord, (two_i, h_i, c_i))  # splits tracked axis 0 into (2, 2)
    r_same = reshape(r_split, (two_i, h_i, c_i))
    # Couple only within each 2-atom half (reduce over h_i=axis 1, square, then sum)!
    half_sum = reduce_sum(r_same, (1, 2))  # shape (2,): atom {0,1} and atom {2,3}
    e_half = reduce_sum(multiply(half_sum, half_sum), (0,))
    prog_half = Program({"energy": e_half})
    sup_half = infer_hessian_support(prog_half, feeds)
    assert sup_half.eligible is True
    expected_block = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ],
        dtype=np.bool_,
    )
    np.testing.assert_array_equal(sup_half.adjacency, expected_block)

    # Reshape with budget exceeded triggers fallback.
    sup_r_fb = infer_hessian_support(prog_half, feeds, max_tracked_cells=3)
    assert sup_r_fb.eligible is False

    # Zero-size reshape & zero-size partial reduce_sum (0 in out_shape).
    z_i = _idx("z", 0)
    sl_zero = slice_tensor(pair_ab, ((0, n), (0, 0)))  # (4, 0)
    r_zero = reshape(sl_zero, (z_i, a_i))
    red_zero = reduce_sum(r_zero, (1,))
    # Combine with normal diagonal term so coord is live.
    e_zero = add(reduce_sum(red_zero, (0,)), reduce_sum(multiply(coord, coord), (0, 1)))
    sup_z = infer_hessian_support(Program({"energy": e_zero}), feeds)
    assert sup_z.eligible is True
    np.testing.assert_array_equal(sup_z.adjacency, np.eye(n, dtype=np.bool_))


def test_infer_hessian_support_gather_scatter_segment_and_cartesian_ops() -> None:
    """Exercise gather, scatter_add, segment_sum, runtime_segment_sum/broadcast, runtime_indexed/cartesian select/scatter."""
    n = 4
    a_i = _idx("a", n, "atom")
    c_i = _idx("c", 2, "cart")
    e2_i = _idx("e2", 2)
    g2_i = _idx("g2", 2)
    off_i = _idx("off", 3)
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    const_a = _inp("const_a", (a_i, c_i), differentiable=False)
    offs_nd = _inp("offs", (off_i,), dtype="int64")
    idx_e = _inp("idx_e", (e2_i,), dtype="int64")
    idx_b = _inp("idx_b", (e2_i,), dtype="int64")

    # 1. Static gather & indexed_gather (on tracked and untracked axis) + scatter_add (1D and 2D tracked!).
    g_tracked = indexed_gather(coord, 0, (0, 1), e2_i)
    g_untracked = gather(coord, 1, (0, 0))
    sc_1d = scatter_add(g_tracked, 0, (0, 0), a_i)  # merges atoms 0 and 1 into slot 0
    # 2D tracked scatter_add: (a, e2) -> scatter axis 1 into (a, a)
    x1d = reshape(slice_tensor(coord, ((0, n), (0, 1))), (a_i,))
    x1d_g2 = reshape(gather(x1d, 0, (0, 1)), (e2_i,))
    pair_2d = add(
        broadcast(x1d, (a_i, e2_i), (0,)),
        broadcast(x1d_g2, (a_i, e2_i), (1,)),
    )
    sc_2d = scatter_add(pair_2d, 1, (0, 1), _idx("a2", n))  # 2D tracked scatter_add!
    sc_const = scatter_add(const_a, 0, (0, 1, 2, 3), a_i)

    # 2. Static segment_sum + runtime_segment_sum + runtime_segment_broadcast (1D and 2D tracked + const!).
    seg_s_1d = segment_sum(coord, 0, (0, 2, 4), g2_i)  # {0,1} and {2,3}
    seg_s_const = segment_sum(const_a, 0, (0, 2, 4), g2_i)
    rseg_b_1d = runtime_segment_broadcast(seg_s_1d, offs_nd, 0, a_i)
    rseg_b_const = runtime_segment_broadcast(seg_s_const, offs_nd, 0, a_i)
    # 2D tracked segment_sum and runtime_segment_broadcast (including an empty segment via offsets (0, 0, 2)!).
    seg_s_2d = runtime_segment_sum(pair_2d, offs_nd, 1, g2_i)
    rseg_b_2d = runtime_segment_broadcast(seg_s_2d, offs_nd, 1, e2_i)

    # 3. runtime_indexed_select & runtime_indexed_scatter_add:
    #    const, untracked, non-selected tracked axis, multi-axis general path!
    ris_const = runtime_indexed_select(const_a, ((0, idx_e),), e2_i)
    ris_non_sel = runtime_indexed_select(coord, ((1, idx_b),), e2_i)  # axis 1 untracked
    ris_2d = runtime_indexed_select(
        pair_2d, ((1, idx_b),), e2_i
    )  # remaining tracked axis 0!
    risc_const = runtime_indexed_scatter_add(ris_const, ((0, idx_e),), (a_i, c_i))
    risc_2d = runtime_indexed_scatter_add(ris_2d, ((1, idx_b),), (a_i, e2_i))

    # 4. runtime_cartesian_select & runtime_cartesian_scatter_add (tracked and const!).
    rcs_t = runtime_cartesian_select(coord, ((0, idx_e, e2_i),))
    rcsc_t = runtime_cartesian_scatter_add(rcs_t, ((0, idx_e),), (a_i, c_i))
    rcs_c = runtime_cartesian_select(const_a, ((0, idx_e, e2_i),))
    rcsc_c = runtime_cartesian_scatter_add(rcs_c, ((0, idx_e),), (a_i, c_i))

    # Combine nonlinear terms that preserve block-diagonal {0,1} vs {2,3} structure!
    e_parts = [
        reduce_sum(multiply(sc_1d, sc_1d), (0, 1)),
        reduce_sum(multiply(rseg_b_1d, rseg_b_1d), (0, 1)),
        reduce_sum(multiply(g_untracked, g_untracked), (0, 1)),
        reduce_sum(multiply(rcsc_t, rcsc_t), (0, 1)),
        reduce_sum(sc_2d, (0, 1)),  # linear in pair_2d -> no extra cross-block Hessian!
        reduce_sum(rseg_b_2d, (0, 1)),  # linear
        reduce_sum(risc_2d, (0, 1)),  # linear
        reduce_sum(ris_non_sel, (0, 1)),
        reduce_sum(sc_const, (0, 1)),
        reduce_sum(rseg_b_const, (0, 1)),
        reduce_sum(risc_const, (0, 1)),
        reduce_sum(rcsc_c, (0, 1)),
    ]
    prog = Program({"energy": add(*e_parts)})
    feeds = {
        "coord": np.arange(1, n * 2 + 1, dtype=np.float64).reshape(n, 2),
        "const_a": np.ones((n, 2), dtype=np.float64),
        "offs": np.array([0, 0, 2], dtype=np.int64),  # includes empty segment [0,0)!
        "idx_e": np.array([0, 1], dtype=np.int64),
        "idx_b": np.array([0, 1], dtype=np.int64),
    }
    # For rseg_b_1d, offsets has dst_len=4 while pair_2d has len=2 -> separate feeds for clean bounds.
    # Let's test rseg_b_1d with its own valid offsets [0, 2, 4] and 2D with [0, 0, 2].
    offs4_nd = _inp("offs4", (off_i,), dtype="int64")
    rseg_b_1d_ok = runtime_segment_broadcast(seg_s_1d, offs4_nd, 0, a_i)
    e_parts[1] = reduce_sum(multiply(rseg_b_1d_ok, rseg_b_1d_ok), (0, 1))
    prog = Program({"energy": add(*e_parts)})
    feeds["offs4"] = np.array([0, 2, 4], dtype=np.int64)

    sup = infer_hessian_support(prog, feeds)
    assert sup.eligible is True
    expected_block = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ],
        dtype=np.bool_,
    )
    np.testing.assert_array_equal(sup.adjacency, expected_block)

    # Error / out-of-bounds / budget-exceeded fallback paths for segment, select, scatter, cartesian!
    # Out-of-bounds runtime_segment_sum & runtime_segment_broadcast.
    p_rseg_oob = Program(
        {"energy": reduce_sum(runtime_segment_sum(coord, offs_nd, 0, g2_i), (0, 1))}
    )
    sup_oob1 = infer_hessian_support(
        p_rseg_oob, {**feeds, "offs": np.array([0, 5, 2], dtype=np.int64)}
    )
    assert (
        not sup_oob1.eligible
        and sup_oob1.fallback_reason == "segment_offsets_out_of_bounds"
    )

    p_rsegb_oob = Program(
        {
            "energy": reduce_sum(
                runtime_segment_broadcast(seg_s_1d, offs4_nd, 0, a_i), (0, 1)
            )
        }
    )
    sup_oob2 = infer_hessian_support(
        p_rsegb_oob, {**feeds, "offs4": np.array([0, 5, 4], dtype=np.int64)}
    )
    assert (
        not sup_oob2.eligible
        and sup_oob2.fallback_reason == "segment_offsets_out_of_bounds"
    )

    # Out-of-bounds runtime_indexed_select, runtime_indexed_scatter_add, cartesian select/scatter.
    p_sel_oob = Program(
        {
            "energy": reduce_sum(
                runtime_indexed_select(coord, ((0, idx_e),), e2_i), (0, 1)
            )
        }
    )
    sup_sel_oob = infer_hessian_support(
        p_sel_oob, {**feeds, "idx_e": np.array([0, 99], dtype=np.int64)}
    )
    assert (
        not sup_sel_oob.eligible
        and sup_sel_oob.fallback_reason == "runtime_indexed_select_out_of_bounds"
    )

    p_sc_oob = Program(
        {
            "energy": reduce_sum(
                runtime_indexed_scatter_add(g_tracked, ((0, idx_e),), (a_i, c_i)),
                (0, 1),
            )
        }
    )
    sup_sc_oob = infer_hessian_support(
        p_sc_oob, {**feeds, "idx_e": np.array([-1, 0], dtype=np.int64)}
    )
    assert (
        not sup_sc_oob.eligible
        and sup_sc_oob.fallback_reason == "runtime_indexed_scatter_add_out_of_bounds"
    )

    p_csel_oob = Program({"energy": reduce_sum(rcs_t, (0, 1))})
    sup_csel_oob = infer_hessian_support(
        p_csel_oob, {**feeds, "idx_e": np.array([0, 99], dtype=np.int64)}
    )
    assert (
        not sup_csel_oob.eligible
        and sup_csel_oob.fallback_reason == "runtime_cartesian_select_out_of_bounds"
    )

    # Direct runtime_cartesian_scatter_add OOB (without select tripping first).
    idx_a = _inp("idx_a", (a_i,), dtype="int64")
    p_csc_oob = Program(
        {
            "energy": reduce_sum(
                runtime_cartesian_scatter_add(coord, ((0, idx_a),), (a_i, c_i)),
                (0, 1),
            )
        }
    )
    sup_csc_oob = infer_hessian_support(
        p_csc_oob, {**feeds, "idx_a": np.array([0, 1, 2, 99], dtype=np.int64)}
    )
    assert (
        not sup_csc_oob.eligible
        and sup_csc_oob.fallback_reason == "runtime_cartesian_scatter_add_out_of_bounds"
    )

    # Missing index feed, index shape mismatch, and float-dependent index map fallback!
    sup_miss = infer_hessian_support(p_sel_oob, {"coord": feeds["coord"]})
    assert (
        not sup_miss.eligible and sup_miss.fallback_reason == "missing_index_feed:idx_e"
    )

    sup_sh = infer_hessian_support(
        p_sel_oob, {**feeds, "idx_e": np.array([0, 1, 2], dtype=np.int64)}
    )
    assert (
        not sup_sh.eligible
        and sup_sh.fallback_reason == "index_feed_shape_mismatch:idx_e"
    )

    # Derived int64 index subgraph evaluation (gather on idx_e) + direct _eval_int64_node fallbacks!
    idx_rev = gather(idx_e, 0, (1, 0))
    p_rev = Program(
        {
            "energy": reduce_sum(
                runtime_indexed_select(coord, ((0, idx_rev),), idx_rev.spec.indices[0]),
                (0, 1),
            )
        }
    )
    sup_rev = infer_hessian_support(p_rev, feeds)
    assert sup_rev.eligible is True

    # Direct _eval_int64_node checks: coord_dependent_index_map & float_dependent_index_map.
    with pytest.raises(_DenseFallback, match="coord_dependent_index_map"):
        _eval_int64_node(coord, feeds, {}, "coord")
    zero_1d = broadcast(
        constant(0, TensorSpec(dtype="float64", role="constant")), (a_i,), ()
    )
    cmp_node = compare("greater", x1d, zero_1d)
    with pytest.raises(_DenseFallback, match="float_dependent_index_map"):
        _eval_int64_node(cmp_node, feeds, {}, "coord")

    # Gather / scatter / cartesian cell budget exceeded.
    g_big = gather(coord, 0, (0, 1, 2, 3, 0, 1))
    sup_gb = infer_hessian_support(
        Program({"energy": reduce_sum(g_big, (0, 1))}), feeds, max_tracked_cells=4
    )
    assert (
        not sup_gb.eligible and sup_gb.fallback_reason == "gather_cell_budget_exceeded"
    )

    p_cart_big = Program(
        {
            "energy": reduce_sum(
                runtime_cartesian_select(
                    coord,
                    (
                        (
                            0,
                            _inp("idx6", (_idx("e6", 6),), dtype="int64"),
                            _idx("o6", 6),
                        ),
                    ),
                ),
                (0, 1),
            )
        }
    )
    sup_cb = infer_hessian_support(
        p_cart_big,
        {**feeds, "idx6": np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)},
        max_tracked_cells=4,
    )
    assert (
        not sup_cb.eligible
        and sup_cb.fallback_reason == "cartesian_select_cell_budget_exceeded"
    )


def test_infer_hessian_support_concat_einsum_grouped_einsum_and_fallbacks() -> None:
    """Exercise concat (const, untracked-axis, tracked-axis), einsum variants, grouped_einsum, and unsupported ops."""
    n = 4
    a_i = _idx("a", n)
    a2_i = _idx("a2", 2 * n)
    c_i = _idx("c", 2)
    c4_i = _idx("c4", 4)
    f_i = _idx("f", 2)
    g2_i = _idx("g2", 2)
    off_i = _idx("off", 3)
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    const_a = _inp("const_a", (a_i, c_i), differentiable=False)
    w_fc = _inp("w_fc", (c_i, f_i), differentiable=False)
    offs = _inp("offs", (off_i,), dtype="int64")

    # 1. Concat: all-const, non-tracked-axis (axis=1), and tracked-axis (axis=0 with const + active)!
    cat_const = concat((const_a, const_a), 1, c4_i)
    cat_feat = concat((coord, const_a), 1, c4_i)  # axis=1 not tracked -> fast path
    cat_atoms = concat((coord, const_a), 0, a2_i)  # axis=0 tracked -> explicit concat

    # 2. Einsum: all-const, single-active untracked, single-active permuted tracked axes,
    #    single-active reducing tracked axis, and 3-operand multilinear einsum!
    ein_const = einsum("ac,cf->af", const_a, w_fc)
    # Single-active untracked (scalar uniform coord sum * w_fc):
    u_sum = reduce_sum(slice_tensor(coord, ((0, 2), (0, 2))), (0, 1))
    u_vec = broadcast(u_sum, (c_i,), ())
    ein_untracked = einsum("c,cf->f", u_vec, w_fc)
    # Single-active permuted tracked axes: (a, f) where both axes are tracked -> "af->fa"
    x1d = reshape(slice_tensor(coord, ((0, n), (0, 1))), (a_i,))
    x1d_f = reshape(gather(x1d, 0, (0, 1)), (f_i,))
    pair_af = add(
        broadcast(x1d, (a_i, f_i), (0,)),
        broadcast(x1d_f, (a_i, f_i), (1,)),
    )
    ein_perm = einsum("af,fg->ga", pair_af, w_fc)  # tracked axes permuted!
    # 3-operand multilinear einsum on diagonal atoms: "ac,ac,ac->a"
    ein_3op = einsum("ac,ac,ac->a", coord, coord, coord)

    # 3. grouped_einsum: all-const AND active!
    ge_const = grouped_einsum("c,c->", const_a, const_a, offs, g2_i)
    ge_active = grouped_einsum(
        "c,c->", coord, coord, offs, g2_i
    )  # groups {0,1} and {2,3}

    # 4. Unsupported op on all-const (erf(const)) succeeds as constant!
    erf_const = erf(const_a)

    energy = add(
        reduce_sum(multiply(cat_feat, cat_feat), (0, 1)),
        reduce_sum(multiply(cat_atoms, cat_atoms), (0, 1)),
        reduce_sum(multiply(ge_active, ge_active), (0,)),  # couples {0,1} and {2,3}
        reduce_sum(ein_3op, (0,)),
        reduce_sum(ein_perm, (0, 1)),
        reduce_sum(ein_untracked, (0,)),
        reduce_sum(ein_const, (0, 1)),
        reduce_sum(cat_const, (0, 1)),
        reduce_sum(ge_const, (0,)),
        reduce_sum(erf_const, (0, 1)),
    )
    prog = Program({"energy": energy})
    feeds = {
        "coord": np.arange(1, n * 2 + 1, dtype=np.float64).reshape(n, 2),
        "const_a": np.ones((n, 2), dtype=np.float64),
        "w_fc": np.eye(2, dtype=np.float64),
        "offs": np.array([0, 2, 4], dtype=np.int64),
    }
    sup = infer_hessian_support(prog, feeds)
    assert sup.eligible is True
    expected_block = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ],
        dtype=np.bool_,
    )
    np.testing.assert_array_equal(sup.adjacency, expected_block)

    # Unsupported op on active coord (erf(coord)) falls back conservatively.
    sup_unsup = infer_hessian_support(
        Program({"energy": reduce_sum(erf(coord), (0, 1))}), feeds
    )
    assert not sup_unsup.eligible and sup_unsup.fallback_reason == "unsupported_op:erf"

    # Budget fallbacks for concat and einsum.
    sup_cat_b = infer_hessian_support(
        Program({"energy": reduce_sum(cat_atoms, (0, 1))}), feeds, max_tracked_cells=4
    )
    assert (
        not sup_cat_b.eligible
        and sup_cat_b.fallback_reason == "concat_cell_budget_exceeded"
    )

    sup_ein_b = infer_hessian_support(
        Program({"energy": reduce_sum(einsum("ac,bc->ab", coord, coord), (0, 1))}),
        feeds,
        max_tracked_cells=8,
    )
    assert (
        not sup_ein_b.eligible
        and sup_ein_b.fallback_reason == "einsum_cell_budget_exceeded"
    )


def test_infer_hessian_support_edge_cases_constant_scalar_and_dense() -> None:
    """Exercise non-scalar error, dead/missing coord, scalar coord, stop_gradient const root, and dense coupling."""
    a_i = _idx("a", 2, "atom")
    c_i = _idx("c", 2, "cart")
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    p = _inp("p", (), differentiable=True)

    # Non-scalar energy output raises ValueError.
    with pytest.raises(ValueError, match="scalar"):
        infer_hessian_support(Program({"energy": coord}), {"coord": np.ones((2, 2))})

    # Energy does NOT depend on coord: shape from feeds, from dead node, or missing -> ValueError.
    p_no_coord = Program({"energy": p})
    sup_from_feeds = infer_hessian_support(
        p_no_coord, {"p": np.array(1.0), "coord": np.ones((3, 2))}
    )
    assert sup_from_feeds.eligible is True
    assert sup_from_feeds.coord_shape == (3, 2)
    assert not np.any(sup_from_feeds.adjacency)

    with pytest.raises(ValueError, match="not found"):
        infer_hessian_support(p_no_coord, {"p": np.array(1.0)})

    # Dead coord node present in another output of Program (not reachable from energy).
    p_dead_coord = Program({"energy": p, "aux": coord})
    sup_from_dead = infer_hessian_support(p_dead_coord, {"p": np.array(1.0)})
    assert sup_from_dead.coord_shape == (2, 2)
    assert not np.any(sup_from_dead.adjacency)

    # Scalar coord_shape=()!
    s_coord = _inp("coord", (), differentiable=True)
    sup_scalar = infer_hessian_support(
        Program({"energy": multiply(s_coord, s_coord)}), {"coord": np.array(2.0)}
    )
    assert sup_scalar.coord_shape == ()
    assert (
        sup_scalar.eligible is False and sup_scalar.fallback_reason == "dense_coupling"
    )

    # root_state.is_const (stop_gradient on coord) -> empty support!
    e_sg = reduce_sum(stop_gradient(coord), (0, 1))
    sup_sg = infer_hessian_support(
        Program({"energy": e_sg}), {"coord": np.ones((2, 2))}
    )
    assert sup_sg.eligible is True and not np.any(sup_sg.adjacency)

    # Dense coupling across all 2 atoms without hitting _DENSE_HESS prematurely (e.g. (sum coord)^2).
    s_all = reduce_sum(coord, (0, 1))
    sup_dense = infer_hessian_support(
        Program({"energy": multiply(s_all, s_all)}), {"coord": np.ones((2, 2))}
    )
    assert sup_dense.eligible is False and sup_dense.fallback_reason == "dense_coupling"


def test_coloring_verification_and_planning_edge_cases() -> None:
    """Exercise verify_support_coloring, color_column_intersection_graph, and plan_hessian_coloring edges."""
    # verify_support_coloring validation errors.
    with pytest.raises(ValueError, match="must be 2D"):
        verify_support_coloring(np.array([True, False]), [0, 1])
    with pytest.raises(ValueError, match="1D integer array"):
        verify_support_coloring(np.eye(2, dtype=np.bool_), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="invalid color"):
        verify_support_coloring(np.eye(2, dtype=np.bool_), [-1, 0])
    with pytest.raises(ValueError, match="coloring collision"):
        verify_support_coloring(np.ones((2, 2), dtype=np.bool_), [0, 0])

    # color_column_intersection_graph errors & empty active columns with verify=False.
    with pytest.raises(ValueError, match="must be 2D"):
        color_column_intersection_graph(np.array([True]))
    c_empty, k_empty = color_column_intersection_graph(
        np.zeros((3, 3), dtype=np.bool_), verify=False
    )
    assert k_empty == 0 and np.all(c_empty == -1)

    # plan_hessian_coloring error paths and coord_shape resolution paths.
    clear_default_hessian_coloring_cache()
    with pytest.raises(ValueError, match="granularity"):
        plan_hessian_coloring(
            coord_shape=(2, 2),
            explicit_support=np.eye(2),
            granularity=cast("Any", "bad"),
        )
    with pytest.raises(ValueError, match="coord_shape is required"):
        plan_hessian_coloring(explicit_support=np.eye(2))
    with pytest.raises(ValueError, match="must provide either"):
        plan_hessian_coloring()

    a_i = _idx("a", 4, "atom")
    c_i = _idx("c", 2, "cart")
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    p_diag = Program({"energy": reduce_sum(multiply(coord, coord), (0, 1))})
    p_nocoord = Program({"energy": _inp("p", (), differentiable=True)})

    # explicit_support inferring coord_shape from program (found & not found) and from feeds.
    plan_from_prog = plan_hessian_coloring(
        program=p_diag, explicit_support=np.eye(4, dtype=np.bool_), use_cache=False
    )
    assert plan_from_prog.coord_shape == (4, 2) and plan_from_prog.used_coloring is True

    with pytest.raises(ValueError, match="not found in program"):
        plan_hessian_coloring(
            program=p_nocoord, explicit_support=np.eye(4, dtype=np.bool_)
        )

    plan_from_feeds = plan_hessian_coloring(
        feeds={"coord": np.zeros((4, 2))},
        explicit_support=np.eye(4, dtype=np.bool_),
        use_cache=False,
    )
    assert plan_from_feeds.coord_shape == (4, 2)

    # Inferred path when coord is dead/not live: resolved via coord_shape, feeds, dead node, or error.
    p_dead = Program({"energy": _inp("p", (), differentiable=True), "aux": coord})
    plan_nc_shape = plan_hessian_coloring(
        program=p_dead,
        feeds={"p": np.array(1.0)},
        coord_shape=(4, 2),
        use_cache=False,
    )
    assert plan_nc_shape.num_colors == 0 and plan_nc_shape.used_coloring is True

    plan_nc_feeds = plan_hessian_coloring(
        program=p_nocoord,
        feeds={"p": np.array(1.0), "coord": np.zeros((3, 2))},
        use_cache=False,
    )
    assert plan_nc_feeds.coord_shape == (3, 2)

    plan_nc_dead = plan_hessian_coloring(
        program=p_dead, feeds={"p": np.array(1.0)}, use_cache=False
    )
    assert plan_nc_dead.coord_shape == (4, 2)

    with pytest.raises(ValueError, match="not found in program"):
        plan_hessian_coloring(program=p_nocoord, feeds={"p": np.array(1.0)})

    # Inferred path with granularity="block" and granularity="coord", plus allow_superset_cache hit!
    cache = HessianColoringCache()
    p_blk = plan_hessian_coloring(
        program=p_diag,
        feeds={"coord": np.ones((4, 2))},
        granularity="block",
        cache=cache,
    )
    assert p_blk.granularity == "block" and p_blk.used_coloring is True

    p_crd = plan_hessian_coloring(
        program=p_diag,
        feeds={"coord": np.ones((4, 2))},
        granularity="coord",
        use_cache=False,
    )
    assert p_crd.granularity == "coord" and p_crd.used_coloring is True

    # Superset cache hit: store 1-hop plan, query diagonal with allow_superset_cache=True!
    adj_1hop = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :]) <= 1
    adj_diag6 = np.eye(6, dtype=np.bool_)
    sup_cache = HessianColoringCache()
    plan_1hop = plan_hessian_coloring(
        coord_shape=(6, 2), explicit_support=adj_1hop, cache=sup_cache
    )
    plan_sup_hit = plan_hessian_coloring(
        coord_shape=(6, 2),
        explicit_support=adj_diag6,
        cache=sup_cache,
        allow_superset_cache=True,
    )
    assert plan_sup_hit.cache_hit is True
    assert plan_sup_hit.num_colors == plan_1hop.num_colors


def test_pack_targets_and_accumulate_training_edge_cases() -> None:
    """Exercise _normalize_target_matrix errors, pack_hessian_targets, and accumulate_compressed_hessian_training_gradients."""
    from generative_compiler.torch_fx.backend import (
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    plan = plan_hessian_coloring(
        coord_shape=(3, 2), explicit_support=np.eye(3, dtype=np.bool_), use_cache=False
    )

    # Target layout validation errors & 4D (*coord_shape, *coord_shape) layout.
    t_4d = np.arange(36, dtype=np.float64).reshape(3, 2, 3, 2)
    packed_4d, oos_4d = pack_hessian_targets(t_4d, plan)
    packed_2d, oos_2d = pack_hessian_targets(t_4d.reshape(6, 6), plan)
    np.testing.assert_allclose(packed_4d, packed_2d)
    assert np.isclose(oos_4d, oos_2d)

    with pytest.raises(ValueError, match="incompatible"):
        pack_hessian_targets(np.zeros((5, 5)), plan)
    with pytest.raises(ValueError, match="unsupported target_layout"):
        pack_hessian_targets(np.zeros((6, 6)), plan, target_layout=cast("Any", "weird"))
    with pytest.raises(ValueError, match="target_layout='columns'"):
        pack_hessian_targets(np.zeros((2, 3, 2)), plan, target_layout="columns")
    with pytest.raises(ValueError, match="target_layout='matrix'"):
        pack_hessian_targets(np.zeros((6, 3, 2)), plan, target_layout="matrix")
    with pytest.raises(ValueError, match="hessian_weight"):
        pack_hessian_targets(np.zeros((6, 6)), plan, hessian_weight=-1.0)

    # hessian_weight == 0.0 gives zero out_of_support_loss.
    _, oos_w0 = pack_hessian_targets(t_4d, plan, hessian_weight=0.0)
    assert oos_w0 == 0.0

    # accumulate_compressed_hessian_training_gradients: validation errors and hessian_weight=0.0!
    a_i = _idx("a", 3, "atom")
    c_i = _idx("c", 2, "cart")
    coord = _inp("coord", (a_i, c_i), differentiable=True)
    w = _inp("w", (a_i,), differentiable=True)
    e = reduce_sum(
        multiply(broadcast(w, (a_i, c_i), (0,)), multiply(coord, coord)), (0, 1)
    )
    prog_e = Program({"energy": e})
    prog_ef = build_energy_force_program(
        prog_e, energy_output="energy", coord_input="coord"
    )
    prog_blk, active = build_batched_directional_training_program(
        prog_ef, ("w",), coord_input="coord", block_size=2, dtype="float64"
    )
    feeds = {
        "coord": np.array([[1.0, 2.0], [0.5, -1.0], [0.2, 0.3]], dtype=np.float64),
        "w": np.array([0.4, 0.5, 0.6], dtype=np.float64),
        "e_ref": np.array(0.0, dtype=np.float64),
        "f_ref": np.zeros((3, 2), dtype=np.float64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }

    with pytest.raises(ValueError, match="hessian_weight"):
        accumulate_compressed_hessian_training_gradients(
            prog_blk, active, feeds, hessian_target=t_4d, plan=plan, hessian_weight=-0.5
        )
    with pytest.raises(ValueError, match="must provide one of"):
        accumulate_compressed_hessian_training_gradients(
            prog_blk, active, feeds, hessian_target=t_4d
        )

    res_w0 = accumulate_compressed_hessian_training_gradients(
        prog_blk,
        active,
        feeds,
        hessian_target=t_4d,
        plan=plan,
        hessian_weight=0.0,
        block_size=2,
        dtype="float64",
    )
    assert res_w0.out_of_support_loss == 0.0
    assert res_w0.n_blocks == 1
    assert np.isfinite(res_w0.loss) and res_w0.loss > 0.0


# ===========================================================================
# Part 2: linear_map_push coverage tests
# ===========================================================================


def test_linear_map_push_stats_helpers_and_symbolic_inference() -> None:
    """Exercise LinearMapPushStats.total, _unique_indices collisions, symbolic inference edges, and matcher rejections."""
    st = LinearMapPushStats(
        scatter_pushes=1,
        gather_pushes=2,
        identity_residual_folds=3,
        linear_chain_contractions=4,
        batched_linear_slice_shrinks=5,
        shared_weight_batch_flattens=6,
    )
    assert st.total == 21

    # _unique_indices with duplicate names AND pre-existing "{nm}_{i}" collision!
    sp = IndexSpace("s", "matrix", 4)
    i0 = Index("x", sp)
    i1 = Index("x_2", sp)
    i2 = Index("x", sp)
    uniq = _unique_indices((i0, i1, i2))
    assert len({idx.name for idx in uniq}) == 3

    # _infer_symbolic_shapes when dynamic_axes only names dead inputs, and when a live symbol
    # is omitted from symbol_order.
    e_i = _idx("e", 6, "edges")
    k_i = _idx("k", 8)
    x = _inp("x", (e_i, k_i))
    w = _inp("w", (k_i, _idx("c", 8)))
    prog = Program({"o": einsum("ek,kc->ec", x, w)})
    _, _, st_dead = push_linear_maps(
        prog,
        {"w": np.ones((8, 8))},
        dynamic_axes={"nonexistent": {0: "E"}},
        symbol_order=(),
    )
    assert st_dead.total == 0

    # Non-float32/64 einsum (complex128), intra-operand diagonal ("ii,ij->ij"), rank-1 einsum,
    # and frozen broadcast node classification.
    n4a = _idx("n4a", 4)
    n4b = _idx("n4b", 4)
    xi = _inp("xi", (n4a, n4b), dtype="complex128")
    wi = _inp("wi", (n4a, n4b), dtype="complex128")
    p_int = Program({"o": einsum("ij,jk->ik", xi, wi)})
    _, _, st_int = push_linear_maps(p_int, {"wi": np.ones((4, 4), dtype=np.complex128)})
    assert st_int.total == 0

    xf = _inp("xf", (n4a, n4b))
    wf = _inp("wf", (n4a, n4b))
    # Broadcast of frozen constant/input + diagonal einsum + rank-1 einsum + elementwise einsum!
    wf_b = broadcast(_inp("wf1", (n4a,)), (n4a, n4b), (0,))
    e_diag = einsum("ii,ik->ik", wf_b, xf)
    e_vec = einsum("ij,j->i", xf, _inp("v", (n4b,)))
    e_elem = einsum("ij,ij->ij", xf, wf)
    p_misc = Program({"a": e_diag, "b": e_vec, "c": e_elem})
    _, _, st_misc = push_linear_maps(
        p_misc,
        {"wf": np.ones((4, 4)), "wf1": np.ones((4,)), "v": np.ones((4,))},
        dynamic_axes={"xf": {1: "N"}, "wf": {1: "N"}, "v": {0: "N"}},
        symbol_order=(),  # exercises appending missing live symbol "N"
    )
    assert st_misc.total == 0


def test_scatter_linear_push_variants_and_c_invariant_expressions() -> None:
    """Exercise direct scatter push, W@X, transposed X, unit-batch 3D, Case B reshape, transpose, unary add, and c-invariant ops."""
    rng = np.random.default_rng(101)
    n_nodes, n_edges, k_dim, c_dim, m_dim = 4, 15, 16, 16, 3
    e_i = _idx("e", n_edges, "edges")
    n_i = _idx("n", n_nodes, "nodes")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)
    m_i = _idx("m", m_dim)
    u1_i = _idx("u1", 1)
    dst = _inp("dst", (e_i,), dtype="int64")
    dst_vals = rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64)

    # 1. Direct scatter_add (no intermediate reshape), W@X order (w_side=0), transposed X ("ke"),
    #    transpose chain, unary add scaling!
    x_ke = _inp("x", (k_i, e_i), differentiable=True)
    w_ck = _inp("w", (c_i, k_i), differentiable=True)
    y = einsum("ck,ke->ec", w_ck, x_ke, coefficient=Fraction(5, 4))
    y_t1 = transpose(y, (1, 0))  # (C, E)
    y_t2 = transpose(y_t1, (1, 0))  # (E, C)
    y_sc = add(y_t2, coefficients=(Fraction(2, 1),))  # unary add scaling!
    sc = runtime_indexed_scatter_add(y_sc, ((0, dst),), (n_i, c_i))
    prog1 = Program({"o": sc})
    feeds1 = {
        "x": rng.normal(size=(k_dim, n_edges)),
        "w": rng.normal(size=(c_dim, k_dim)),
        "dst": dst_vals,
    }
    pushed1, _, st1 = push_linear_maps(
        prog1,
        {},
        dynamic_axes={"x": {1: "E"}, "dst": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"dst": "N"},
        exclude_names=("w",),
    )
    assert st1.scatter_pushes == 1
    np.testing.assert_allclose(
        execute(pushed1, feeds1).outputs["o"],
        execute(prog1, feeds1).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )
    # Direct unit checks of _is_cardinality_reducing_scatter static fallback & guards.
    assert _is_cardinality_reducing_scatter(sc, {}, False, None) is True
    assert _is_cardinality_reducing_scatter(y_sc, {}, False, None) is False
    assert (
        _is_cardinality_reducing_scatter(
            sc,
            {
                y_sc: (SymDim("E", n_edges), SymDim(None, c_dim)),
                sc: (SymDim("N", n_nodes), SymDim(None, c_dim)),
            },
            True,
            {"dst": "M"},
        )
        is False
    )

    # 2. Unit-batch 3D (E, 1, K) @ (1, C, K) -> (E, 1, C) -> Case B reshape (E, C) ->
    #    broadcast to (E, M, C) * compound c-invariant expr (add/mul/div/cast/stop_gradient/const) -> scatter!
    x_3d = _inp("x3", (e_i, u1_i, k_i), differentiable=True)
    w_3d = _inp("w3", (u1_i, c_i, k_i))
    u1_in = _inp("u1_in", (e_i, m_i), dtype="float32")
    u2_in = _inp("u2_in", (e_i, m_i), dtype="float64")
    y3 = einsum(
        "ebk,bck->ebc", x_3d, w_3d
    )  # unit batch with permuted axes & transposed W!
    y2 = reshape(y3, (e_i, c_i))  # Case B reshape preserving e_axis and c_axis!
    y_b = broadcast(y2, (e_i, m_i, c_i), (0, 2))
    # Build rich c-invariant multiplier using broadcast, constant, add, multiply, divide, cast, stop_gradient!
    u1_b = broadcast(u1_in, (e_i, m_i, c_i), (0, 1))
    u1_f64 = ir_cast(u1_b, "float64")
    u2_b = broadcast(u2_in, (e_i, m_i, c_i), (0, 1))
    u2_sg = stop_gradient(u2_b)
    c_two = broadcast(
        constant(2, TensorSpec(dtype="float64", role="constant")), (e_i, m_i, c_i), ()
    )
    scale_expr = divide(add(multiply(u1_f64, u2_sg), c_two), c_two)
    prod = multiply(scale_expr, y_b)
    sc2 = runtime_indexed_scatter_add(prod, ((0, dst),), (n_i, m_i, c_i))
    prog2 = Program({"o": sc2})
    feeds2 = {
        "x3": rng.normal(size=(n_edges, 1, k_dim)),
        "w3": rng.normal(size=(1, c_dim, k_dim)),
        "u1_in": rng.normal(size=(n_edges, m_dim)).astype(np.float32),
        "u2_in": rng.normal(size=(n_edges, m_dim)),
        "dst": dst_vals,
    }
    pushed2, _, st2 = push_linear_maps(
        prog2,
        {"w3": feeds2["w3"]},
        dynamic_axes={
            "x3": {0: "E"},
            "u1_in": {0: "E"},
            "u2_in": {0: "E"},
            "dst": {0: "E"},
        },
        symbol_order=("E", "N"),
        index_target_symbols={"dst": "N"},
        exclude_names=("w3",),
    )
    assert st2.scatter_pushes == 1
    np.testing.assert_allclose(
        execute(pushed2, feeds2).outputs["o"],
        execute(prog2, feeds2).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Guard rejections in scatter push:
    #    (a) quadratic multiply(y, y); (b) c-varying multiplier; (c) broadcast factor > 8;
    #    (d) non-axis-0 scatter; (e) index_target_symbols mismatch; (f) batched B=2 != 1!
    x_e = _inp("xe", (e_i, k_i))
    w_kc = _inp("wkc", (k_i, c_i))
    y_e = einsum("ek,kc->ec", x_e, w_kc)
    sc_quad = runtime_indexed_scatter_add(multiply(y_e, y_e), ((0, dst),), (n_i, c_i))
    _, _, st_q = push_linear_maps(
        Program({"o": sc_quad}),
        {"wkc": np.ones((k_dim, c_dim))},
        dynamic_axes={"xe": {0: "E"}, "dst": {0: "E"}},
        index_target_symbols={"dst": "N"},
    )
    assert st_q.scatter_pushes == 0

    c_var = _inp("cvar", (e_i, c_i))
    sc_cvar = runtime_indexed_scatter_add(multiply(y_e, c_var), ((0, dst),), (n_i, c_i))
    _, _, st_cv = push_linear_maps(
        Program({"o": sc_cvar}),
        {"wkc": np.ones((k_dim, c_dim))},
        dynamic_axes={"xe": {0: "E"}, "cvar": {0: "E"}, "dst": {0: "E"}},
        index_target_symbols={"dst": "N"},
    )
    assert st_cv.scatter_pushes == 0

    # Broadcast multiplier with c_axis IN broadcast axes -> rejected by _rebroadcast_c_invariant.
    c_only = broadcast(_inp("co", (c_i,)), (e_i, c_i), (1,))
    sc_co = runtime_indexed_scatter_add(multiply(y_e, c_only), ((0, dst),), (n_i, c_i))
    _, _, st_co = push_linear_maps(
        Program({"o": sc_co}),
        {"wkc": np.ones((k_dim, c_dim))},
        dynamic_axes={"xe": {0: "E"}, "dst": {0: "E"}},
        index_target_symbols={"dst": "N"},
    )
    assert st_co.scatter_pushes == 0

    # Broadcast factor > 8 rejected.
    m10 = _idx("m10", 10)
    sc_m10 = runtime_indexed_scatter_add(
        broadcast(y_e, (e_i, m10, c_i), (0, 2)), ((0, dst),), (n_i, m10, c_i)
    )
    _, _, st_m10 = push_linear_maps(
        Program({"o": sc_m10}),
        {"wkc": np.ones((k_dim, c_dim))},
        dynamic_axes={"xe": {0: "E"}, "dst": {0: "E"}},
        index_target_symbols={"dst": "N"},
    )
    assert st_m10.scatter_pushes == 0

    # Non-axis-0 scatter (target axis 1 from source axis 0) rejected.
    sc_ax1 = runtime_indexed_scatter_add(y_e, ((1, dst),), (c_i, n_i))
    _, _, st_ax1 = push_linear_maps(
        Program({"o": sc_ax1}),
        {"wkc": np.ones((k_dim, c_dim))},
        dynamic_axes={"xe": {0: "E"}, "dst": {0: "E"}},
        index_target_symbols={"dst": "N"},
    )
    assert st_ax1.scatter_pushes == 0

    # Batch B=2 > 1 skipped in scatter push.
    b2 = _idx("b2", 2)
    xb = _inp("xb", (b2, e_i, k_i))
    wb = _inp("wb", (b2, k_i, c_i))
    yb = einsum("bek,bkc->bec", xb, wb)
    _, _, st_b2 = push_linear_maps(
        Program({"o": yb}),
        {"wb": np.ones((2, k_dim, c_dim))},
        dynamic_axes={"xb": {1: "E"}},
    )
    assert st_b2.scatter_pushes == 0


def test_gather_linear_push_view_chains_frozen_and_guards() -> None:
    """Exercise gather push through reshape+transpose view chains, W@X, r_ax_out!=0, small frozen table, and guards."""
    rng = np.random.default_rng(109)
    n_nodes, n_edges, k_dim, c_dim = 5, 21, 32, 32
    n_i = _idx("n", n_nodes, "nodes")
    e_i = _idx("e", n_edges, "edges")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)
    u1_i = _idx("u1", 1)
    idx = _inp("idx", (e_i,), dtype="int64")
    idx_vals = rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64)

    # 1. View chain: select -> reshape((E, 1, K)) -> transpose((1, 0, 2)) -> W@X with r_ax_out=1!
    x_n = _inp("xn", (n_i, k_i), differentiable=True)
    w_3d = _inp("w3", (u1_i, k_i, c_i), differentiable=True)
    sel = runtime_indexed_select(x_n, ((0, idx),), e_i)
    sel_3d = reshape(sel, (e_i, u1_i, k_i))
    sel_t = transpose(sel_3d, (1, 0, 2))  # (1, E, K)
    y = einsum("bkc,bek->bec", w_3d, sel_t)  # w_side=0 AND r_ax_out=1 != 0!
    prog1 = Program({"o": y})
    feeds1 = {
        "xn": rng.normal(size=(n_nodes, k_dim)),
        "w3": rng.normal(size=(1, k_dim, c_dim)),
        "idx": idx_vals,
    }
    pushed1, _, st1 = push_linear_maps(
        prog1,
        {},
        dynamic_axes={"xn": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
        exclude_names=("w3",),
    )
    assert st1.gather_pushes == 1
    np.testing.assert_allclose(
        execute(pushed1, feeds1).outputs["o"],
        execute(prog1, feeds1).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Small static frozen embedding table (src_nd in frozen_nodes, allow_small_static_src=True)!
    emb_tbl = _inp("emb", (n_i, k_i))  # static frozen table of size 5 <= 256!
    w_emb = _inp("w_emb", (k_i, c_i))
    sel_emb = runtime_indexed_select(emb_tbl, ((0, idx),), e_i)
    y_emb = einsum("ek,kc->ce", sel_emb, w_emb)  # also tests r_ax_out=1 on 2D!
    prog_emb = Program({"o": y_emb})
    emb_feeds = {
        "emb": rng.normal(size=(n_nodes, k_dim)),
        "w_emb": rng.normal(size=(k_dim, c_dim)),
    }
    pushed_emb, pushed_emb_w, st_emb = push_linear_maps(
        prog_emb,
        emb_feeds,
        dynamic_axes={"idx": {0: "E"}},
        symbol_order=("E",),
    )
    assert st_emb.gather_pushes == 1
    np.testing.assert_allclose(
        execute(pushed_emb, {**pushed_emb_w, "idx": idx_vals}).outputs["o"],
        execute(prog_emb, {**emb_feeds, "idx": idx_vals}).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Multi-use select: passes when c_ext <= k_ext and k_ext >= 32; rejected when c_ext > k_ext or k_ext < 32!
    y_ok = einsum("ek,kc->ec", sel, _inp("w_ok", (k_i, c_i)))
    out_multi_ok = add(reduce_sum(y_ok, (0, 1)), reduce_sum(sel, (0, 1)))
    _, _, st_mok = push_linear_maps(
        Program({"o": out_multi_ok}),
        {"w_ok": np.ones((k_dim, c_dim))},
        dynamic_axes={"xn": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
    )
    assert st_mok.gather_pushes == 1

    # Multi-use select with small K=16 (< 32) rejected.
    k16 = _idx("k16", 16)
    c16 = _idx("c16", 16)
    sel16 = runtime_indexed_select(_inp("x16", (n_i, k16)), ((0, idx),), e_i)
    y16 = einsum("ek,kc->ec", sel16, _inp("w16", (k16, c16)))
    out_multi_rej = add(reduce_sum(y16, (0, 1)), reduce_sum(sel16, (0, 1)))
    _, _, st_mrej = push_linear_maps(
        Program({"o": out_multi_rej}),
        {"w16": np.ones((16, 16))},
        dynamic_axes={"x16": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
    )
    assert st_mrej.gather_pushes == 0

    # 4. Additional gather guards: same-symbol select, tiny K*C < 64, single-use C>K with K<16,
    #    frozen with C > 2*K, and static-shape fallback (no dynamic_axes)!
    perm = _inp("perm", (n_i,), dtype="int64")
    sel_same = runtime_indexed_select(x_n, ((0, perm),), n_i)
    _, _, st_same = push_linear_maps(
        Program({"o": einsum("nk,kc->nc", sel_same, _inp("ws", (k_i, c_i)))}),
        {"ws": np.ones((k_dim, c_dim))},
        dynamic_axes={"xn": {0: "N"}, "perm": {0: "N"}},
        symbol_order=("N",),
        index_target_symbols={"perm": "N"},
    )
    assert st_same.gather_pushes == 0

    # Single-use with K=12 < 16 and C=18 > K -> rejected.
    k12, c18 = _idx("k12", 12), _idx("c18", 18)
    sel12 = runtime_indexed_select(_inp("x12", (n_i, k12)), ((0, idx),), e_i)
    _, _, st_k12 = push_linear_maps(
        Program({"o": einsum("ek,kc->ec", sel12, _inp("w12", (k12, c18)))}),
        {"w12": np.ones((12, 18))},
        dynamic_axes={"x12": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
    )
    assert st_k12.gather_pushes == 0

    # Direct unit checks of _is_cardinality_expanding_select static fallback & target mismatch!
    assert _is_cardinality_expanding_select(sel, {}, False, None) is True
    assert _is_cardinality_expanding_select(x_n, {}, False, None) is False
    assert (
        _is_cardinality_expanding_select(
            sel,
            {
                x_n: (SymDim("N", n_nodes), SymDim(None, k_dim)),
                sel: (SymDim("E", n_edges), SymDim(None, k_dim)),
            },
            True,
            {"idx": "WRONG"},
        )
        is False
    )

    # 5. Batched B=2 gather push (now supported), plus tiny K*C < 64 and select on K-axis guards.
    b2 = _idx("b2", 2)
    xb_n = _inp("xbn", (n_i, b2, k_i))
    sel_b2 = transpose(runtime_indexed_select(xb_n, ((0, idx),), e_i), (1, 0, 2))
    prog_gb2 = Program(
        {"o": einsum("bek,bkc->bec", sel_b2, _inp("wb2", (b2, k_i, c_i)))}
    )
    pushed_gb2, pushed_gb2_w, st_gb2 = push_linear_maps(
        prog_gb2,
        {"wb2": np.ones((2, k_dim, c_dim))},
        dynamic_axes={"xbn": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
    )
    assert st_gb2.gather_pushes == 1
    xbn_vals = rng.normal(size=(n_nodes, 2, k_dim))
    np.testing.assert_allclose(
        execute(pushed_gb2, {**pushed_gb2_w, "xbn": xbn_vals, "idx": idx_vals}).outputs[
            "o"
        ],
        execute(
            prog_gb2,
            {"wb2": np.ones((2, k_dim, c_dim)), "xbn": xbn_vals, "idx": idx_vals},
        ).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    k4, c4 = _idx("k4", 4), _idx("c4", 4)
    sel4 = runtime_indexed_select(_inp("x4", (n_i, k4)), ((0, idx),), e_i)
    _, _, st_tiny = push_linear_maps(
        Program({"o": einsum("ek,kc->ec", sel4, _inp("w4", (k4, c4)))}),
        {"w4": np.ones((4, 4))},
        dynamic_axes={"x4": {0: "N"}, "idx": {0: "E"}},
        symbol_order=("E", "N"),
        index_target_symbols={"idx": "N"},
    )
    assert st_tiny.gather_pushes == 0

    # Frozen table with C > 2*K rejected.
    c96 = _idx("c96", 96)
    _, _, st_frz_rej = push_linear_maps(
        Program({"o": einsum("ek,kc->ec", sel_emb, _inp("w96", (k_i, c96)))}),
        {"emb": emb_feeds["emb"], "w96": np.ones((k_dim, 96))},
        dynamic_axes={"idx": {0: "E"}},
        symbol_order=("E",),
    )
    assert st_frz_rej.gather_pushes == 0


def test_identity_residual_fold_direct_and_partitioned_guards() -> None:
    """Exercise Form 1 direct 2D/3D (normal & transposed/permuted) and Form 2 partitioned concat guards."""
    rng = np.random.default_rng(123)
    n_ext, b_ext, k_dim = 7, 3, 8
    n_i = _idx("n", n_ext)
    b_i = _idx("b", b_ext)
    k_i = _idx("k", k_dim)
    k_out = _idx("ko", k_dim)

    # 1. Direct 2D normal: a * X + b * (X @ W) with reversed add operands (branch first, base second)!
    x2 = _inp("x2", (n_i, k_i), differentiable=True)
    w2 = _inp("w2", (k_i, k_out))
    y2 = einsum("nk,kc->nc", x2, w2, coefficient=Fraction(2, 3))
    out2 = add(y2, x2, coefficients=(Fraction(3, 2), Fraction(-1, 2)))
    prog2 = Program({"o": out2})
    f2 = {"x2": rng.normal(size=(n_ext, k_dim)), "w2": rng.normal(size=(k_dim, k_dim))}
    fold2, fw2, st2 = push_linear_maps(
        prog2, {"w2": f2["w2"]}, allow_weight_folding=True, allow_fp_reassociation=True
    )
    assert st2.identity_residual_folds == 1
    np.testing.assert_allclose(
        execute(fold2, {**fw2, "x2": f2["x2"]}).outputs["o"],
        execute(prog2, f2).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Direct 2D transposed layout: "kn,kc->cn" (exercises row_axis_x=1, k_axis_x=0)!
    x2t = _inp("x2t", (k_i, n_i), differentiable=True)
    y2t = einsum("kn,kc->cn", x2t, w2)
    out2t = add(x2t, y2t)
    prog2t = Program({"o": out2t})
    f2t = {"x2t": rng.normal(size=(k_dim, n_ext)), "w2": f2["w2"]}
    fold2t, fw2t, st2t = push_linear_maps(
        prog2t,
        {"w2": f2t["w2"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st2t.identity_residual_folds == 1
    np.testing.assert_allclose(
        execute(fold2t, {**fw2t, "x2t": f2t["x2t"]}).outputs["o"],
        execute(prog2t, f2t).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Direct 3D batched with non-canonical axis order: (N, B, K) @ (B, K, K) -> (N, B, K) + distinct slices!
    x3 = _inp("x3", (n_i, b_i, k_i), differentiable=True)
    w3 = _inp("w3", (b_i, k_i, k_out))
    y3 = einsum("nbk,bkc->nbc", x3, w3)
    out3 = add(x3, y3)
    prog3 = Program({"o": out3})
    f3 = {
        "x3": rng.normal(size=(n_ext, b_ext, k_dim)),
        "w3": rng.normal(size=(b_ext, k_dim, k_dim)),
    }
    fold3, fw3, st3 = push_linear_maps(
        prog3, {"w3": f3["w3"]}, allow_weight_folding=True, allow_fp_reassociation=True
    )
    assert st3.identity_residual_folds == 1
    np.testing.assert_allclose(
        execute(fold3, {**fw3, "x3": f3["x3"]}).outputs["o"],
        execute(prog3, f3).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 4. Non-finite weight (inf) must NOT fold (returns None safely).
    w_inf = np.full((k_dim, k_dim), np.inf, dtype=np.float64)
    _, _, st_inf = push_linear_maps(
        prog2, {"w2": w_inf}, allow_weight_folding=True, allow_fp_reassociation=True
    )
    assert st_inf.identity_residual_folds == 0

    # 5. Guards: axis-order mismatch ("nk,kc->cn" cannot fold with X(n,k)), multi-consumer branch,
    #    zero add coefficient, and non-contiguous partitioned concat!
    n_i2 = _idx("n2", n_ext)
    xm = _inp("xm", (n_i, n_i2))
    wm = _inp("wm", (n_i2, n_i))
    y_mis = einsum("nk,kc->cn", xm, wm)
    _, _, st_mis = push_linear_maps(
        Program({"o": add(xm, reshape(y_mis, (n_i, n_i2)))}),
        {"wm": np.eye(n_ext)},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_mis.identity_residual_folds == 0

    # Multi-consumer branch cannot fold.
    _, _, st_mc = push_linear_maps(
        Program({"o": out2, "y": y2}),
        {"w2": f2["w2"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_mc.identity_residual_folds == 0

    # Zero add coefficient skipped.
    _, _, st_z = push_linear_maps(
        Program({"o": add(x2, y2, coefficients=(0, 1))}),
        {"w2": f2["w2"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_z.identity_residual_folds == 0

    # Partitioned concat with 2D unbatched slices + cat_idx name collision!
    x_cat = _inp("xc", (n_i, k_i))
    s0 = slice_tensor(x_cat, ((0, n_ext), (0, 4)))
    s1 = slice_tensor(x_cat, ((0, n_ext), (4, 8)))
    w_s0 = _inp("ws0", (s0.spec.indices[1], _idx("o4a", 4)))
    w_s1 = _inp("ws1", (s1.spec.indices[1], _idx("o4b", 4)))
    p0 = einsum("nk,kc->nc", s0, w_s0)
    p1 = einsum("nk,kc->nc", s1, w_s1)
    # Also use a non-input frozen weight expression add(ws0, ws0) to exercise _eval_frozen_node subgraph eval!
    w_s0_expr = add(w_s0, w_s0, coefficients=(Fraction(1, 2), Fraction(1, 2)))
    p0 = einsum("nk,kc->nc", s0, w_s0_expr)
    p1 = einsum("nk,kc->nc", s1, w_s1)
    cat_dup = concat((p0, p1), 1, k_i)
    prog_cat = Program({"o": add(x_cat, cat_dup)})
    f_cat = {
        "xc": rng.normal(size=(n_ext, k_dim)),
        "ws0": rng.normal(size=(4, 4)),
        "ws1": rng.normal(size=(4, 4)),
    }
    fold_cat, fw_cat, st_cat = push_linear_maps(
        prog_cat,
        {"ws0": f_cat["ws0"], "ws1": f_cat["ws1"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_cat.identity_residual_folds == 1
    np.testing.assert_allclose(
        execute(fold_cat, {**fw_cat, "xc": f_cat["xc"]}).outputs["o"],
        execute(prog_cat, f_cat).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # Non-contiguous partitioned concat (both slices start at 0) and other Form 2 guards:
    # non-finite weight, non-slice part, partial non-cat slice, multi-use part!
    cat_bad = concat((p0, p0), 1, k_i)
    _, _, st_bad_cat = push_linear_maps(
        Program({"o": add(x_cat, cat_bad)}),
        {"ws0": f_cat["ws0"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_bad_cat.identity_residual_folds == 0

    # Put inf on ws1 (direct input) so _eval_frozen_node returns inf without interpreter input check!
    _, _, st_inf_cat = push_linear_maps(
        prog_cat,
        {"ws0": f_cat["ws0"], "ws1": np.full((4, 4), np.inf)},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_inf_cat.identity_residual_folds == 0

    # Non-slice input in part (add(s0, s0)) rejected.
    p0_ns = einsum("nk,kc->nc", add(s0, s0), w_s0)
    _, _, st_ns_cat = push_linear_maps(
        Program({"o": add(x_cat, concat((p0_ns, p1), 1, k_i))}),
        {"ws0": f_cat["ws0"], "ws1": f_cat["ws1"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_ns_cat.identity_residual_folds == 0

    # Multi-use part (p0 also exported as output) rejected.
    _, _, st_mu_cat = push_linear_maps(
        Program({"o": add(x_cat, cat_dup), "p0": p0}),
        {"ws0": f_cat["ws0"], "ws1": f_cat["ws1"]},
        allow_weight_folding=True,
        allow_fp_reassociation=True,
    )
    assert st_mu_cat.identity_residual_folds == 0


def test_linear_chain_contraction_2d_batched_fused_and_views() -> None:
    """Exercise 2D chain, 3D batched chain, B*D fused siblings, transposed outputs, single-slice 2D, and view tag ops."""
    rng = np.random.default_rng(137)
    n_ext, b_ext, k1, m1, c2 = 6, 3, 8, 24, 16
    n_i = _idx("n", n_ext)
    b_i = _idx("b", b_ext)
    k1_i = _idx("k1", k1)
    m1_i = _idx("m1", m1)
    m12_i = _idx("m12", 12)
    c2_i = _idx("c2", c2)
    u1_i = _idx("u1", 1)

    # 1. Pure 2D chain (all_contractible=True, new_flops < old_flops) with transposed X ("kn")
    #    and slice on CHAN + transposed output ("mc->cm")!
    x_kn = _inp("x_kn", (k1_i, n_i), differentiable=True)
    w1_2d = _inp("w1", (k1_i, m1_i))
    y_2d = einsum("kn,km->nm", x_kn, w1_2d)  # (N, 24)
    y_sl = slice_tensor(y_2d, ((0, n_ext), (4, 16)))  # slice CHAN -> (N, 12)
    w2_2d = _inp("w2", (y_sl.spec.indices[1], c2_i))
    z_2d = einsum("nm,mc->cn", y_sl, w2_2d)  # transposed output (C, N)!
    prog_2d = Program({"o": z_2d})
    f_2d = {
        "x_kn": rng.normal(size=(k1, n_ext)),
        "w1": rng.normal(size=(k1, m1)),
        "w2": rng.normal(size=(12, c2)),
    }
    opt_2d, opt_w2d, st_2d = push_linear_maps(
        prog_2d, {"w1": f_2d["w1"], "w2": f_2d["w2"]}, dynamic_axes={"x_kn": {1: "N"}}
    )
    assert st_2d.linear_chain_contractions == 1
    np.testing.assert_allclose(
        execute(opt_2d, {**opt_w2d, "x_kn": f_2d["x_kn"]}).outputs["o"],
        execute(prog_2d, f_2d).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. 3D batched chain: (N, B, K1) @ (B, K1, M1) -> gather CHAN -> 3D batched @ (B, M_sub, C2) -> permuted (N, B, C2)!
    x_nbk = _inp("x_nbk", (n_i, b_i, k1_i), differentiable=True)
    w1_b = _inp("w1_b", (b_i, k1_i, m1_i))
    y_nbm = einsum("nbk,bkm->nbm", x_nbk, w1_b)  # non-canonical (N, B, M)
    y_gch = gather(y_nbm, 2, tuple(range(0, 24, 2)))  # gather on CHAN!
    y_bnm = transpose(y_gch, (1, 0, 2))  # (B, N, 12)
    w2_b = _inp("w2_b", (b_i, y_bnm.spec.indices[2], c2_i))
    z_nbc = einsum(
        "bnm,bmc->nbc", y_bnm, w2_b
    )  # explicit 3D batched with permuted output!
    prog_3d = Program({"o": z_nbc})
    f_3d = {
        "x_nbk": rng.normal(size=(n_ext, b_ext, k1)),
        "w1_b": rng.normal(size=(b_ext, k1, m1)),
        "w2_b": rng.normal(size=(b_ext, 12, c2)),
    }
    opt_3d, opt_w3d, st_3d = push_linear_maps(
        prog_3d,
        {"w1_b": f_3d["w1_b"], "w2_b": f_3d["w2_b"]},
        dynamic_axes={"x_nbk": {0: "N"}},
    )
    assert st_3d.linear_chain_contractions == 1
    np.testing.assert_allclose(
        execute(opt_3d, {**opt_w3d, "x_nbk": f_3d["x_nbk"]}).outputs["o"],
        execute(prog_3d, f_3d).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Horizontally fused siblings with db_order=("B", "D"), subset b_pos=(0, 2),
    #    AND one sibling having transposed output ("rk,kc->cr"), PLUS single-batch 2D consumer!
    x_bnk = _inp("x_bnk", (b_i, n_i, k1_i), differentiable=True)
    y_bnm2 = einsum("bnk,bkm->bnm", x_bnk, w1_b)  # (3, N, 24)
    y_sub_b = gather(y_bnm2, 0, (0, 2))  # (2, N, 24) -> subset b_pos!
    y_bd = reshape(
        y_sub_b, (_idx("bd", 2 * n_ext), m1_i)
    )  # MERGED_DB order=("B", "D")!
    # Unmerge MERGED_DB back to (B, D) and re-merge to exercise unmerge path!
    y_unm = reshape(y_bd, (_idx("b2u", 2), n_i, m1_i))
    y_bd2 = reshape(y_unm, (_idx("bd2", 2 * n_ext), m1_i))
    s_a = slice_tensor(y_bd2, ((0, 2 * n_ext), (0, 12)))
    s_b = slice_tensor(y_bd2, ((0, 2 * n_ext), (12, 24)))
    wa = _inp("wa", (s_a.spec.indices[1], c2_i))
    wb = _inp("wb", (s_b.spec.indices[1], _idx("c2b", c2)))
    za = einsum("rk,kc->rc", s_a, wa)
    zb = einsum("rk,kc->cr", s_b, wb)  # transposed output in fused group!
    # Single batch slice b=1 -> reshape (1, N, 24) -> (N, 24) -> 2D einsum!
    y_b1 = reshape(slice_tensor(y_bnm2, ((1, 2), (0, n_ext), (0, m1))), (n_i, m1_i))
    w_single = _inp("ws", (m1_i, c2_i))
    z_single = einsum("nm,mc->nc", y_b1, w_single)
    prog_fuse = Program(
        {
            "o": add(
                reduce_sum(za, (0, 1)),
                reduce_sum(zb, (0, 1)),
                reduce_sum(z_single, (0, 1)),
            )
        }
    )
    f_fuse = {
        "x_bnk": rng.normal(size=(b_ext, n_ext, k1)),
        "w1_b": f_3d["w1_b"],
        "wa": rng.normal(size=(12, c2)),
        "wb": rng.normal(size=(12, c2)),
        "ws": rng.normal(size=(m1, c2)),
    }
    opt_f, opt_wf, st_f = push_linear_maps(
        prog_fuse,
        {k: f_fuse[k] for k in ("w1_b", "wa", "wb", "ws")},
        dynamic_axes={"x_bnk": {1: "N"}},
    )
    assert st_f.linear_chain_contractions == 3
    np.testing.assert_allclose(
        float(execute(opt_f, {**opt_wf, "x_bnk": f_fuse["x_bnk"]}).outputs["o"]),
        float(execute(prog_fuse, f_fuse).outputs["o"]),
        rtol=1e-12,
        atol=1e-12,
    )

    # Non-finite weight in fused sibling group safely skips contraction (falls back to singles and skips)!
    _, _, st_f_inf = push_linear_maps(
        prog_fuse,
        {
            "w1_b": f_3d["w1_b"],
            "wa": np.full((12, c2), np.inf),
            "wb": np.full((12, c2), np.inf),
            "ws": np.full((m1, c2), np.inf),
        },
        dynamic_axes={"x_bnk": {1: "N"}},
    )
    assert st_f_inf.linear_chain_contractions == 0

    # 4. Single merged-DB consumer (len(grp)==1 -> moves to singles!) with transposed output,
    #    AND unbatched 2D producer promoted to unit-batch 3D consumer!
    za_only = einsum("rk,kc->cr", s_a, wa)
    prog_one_db = Program({"o": za_only})
    opt_odb, opt_wodb, st_odb = push_linear_maps(
        prog_one_db,
        {"w1_b": f_3d["w1_b"], "wa": f_fuse["wa"]},
        dynamic_axes={"x_bnk": {1: "N"}},
    )
    assert st_odb.linear_chain_contractions == 1
    np.testing.assert_allclose(
        execute(opt_odb, {**opt_wodb, "x_bnk": f_fuse["x_bnk"]}).outputs["o"],
        execute(prog_one_db, {**f_fuse}).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 2D producer -> reshape((1, N, M)) -> unit-batch 3D consumer!
    x_2d_u = _inp("x2u", (n_i, k1_i))
    y_2d_u = einsum("nk,km->nm", x_2d_u, w1_2d)
    y_3d_u = reshape(y_2d_u, (u1_i, n_i, m1_i))
    w2_u = _inp("w2u", (u1_i, m1_i, c2_i))
    z_3d_u = einsum("bnm,bmc->bnc", y_3d_u, w2_u)
    prog_2to3 = Program({"o": z_3d_u})
    f_2to3 = {
        "x2u": rng.normal(size=(n_ext, k1)),
        "w1": f_2d["w1"],
        "w2u": rng.normal(size=(1, m1, c2)),
    }
    opt_23, opt_w23, st_23 = push_linear_maps(
        prog_2to3,
        {"w1": f_2to3["w1"], "w2u": f_2to3["w2u"]},
        dynamic_axes={"x2u": {0: "N"}},
    )
    assert st_23.linear_chain_contractions == 1
    np.testing.assert_allclose(
        execute(opt_23, {**opt_w23, "x2u": f_2to3["x2u"]}).outputs["o"],
        execute(prog_2to3, f_2to3).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 5. Direct unit tests for _propagate_view_tags edge cases:
    #    SPLIT_CHAN slice (slot 0 vs slot 1), SPLIT_CHAN gather staying SPLIT_CHAN,
    #    UNIT insertion, extent-1 BATCH merging with preceding/following/trailing DYN,
    #    unmerging ("D","B") MERGED_DB, and unsupported op returning None!
    sp_tags = (
        _AxisTag("DYN"),
        _AxisTag(
            "SPLIT_CHAN", positions=tuple(range(12)), split_dims=(3, 4), split_slot=0
        ),
        _AxisTag(
            "SPLIT_CHAN", positions=tuple(range(12)), split_dims=(3, 4), split_slot=1
        ),
    )
    src_sp = _inp("src_sp", (n_i, _idx("s3", 3), _idx("s4", 4)))
    sl_ok = slice_tensor(src_sp, ((0, n_ext), (1, 3), (0, 4)))
    res_sl = _propagate_view_tags(sp_tags, src_sp, sl_ok, n_ext)
    assert (
        res_sl is not None
        and res_sl[1].split_dims == (2, 4)
        and res_sl[2].split_dims == (2, 4)
    )

    # Slicing on non-zero split_slot or on DYN returns None.
    sl_bad1 = slice_tensor(src_sp, ((0, n_ext), (0, 3), (0, 2)))
    assert _propagate_view_tags(sp_tags, src_sp, sl_bad1, n_ext) is None
    sl_bad2 = slice_tensor(src_sp, ((0, 2), (0, 3), (0, 4)))
    assert _propagate_view_tags(sp_tags, src_sp, sl_bad2, n_ext) is None

    # Gather on SPLIT_CHAN leaving 2 non-unit dims stays SPLIT_CHAN!
    g_sp = gather(src_sp, 1, (0, 2))
    res_gsp = _propagate_view_tags(sp_tags, src_sp, g_sp, n_ext)
    assert (
        res_gsp is not None
        and res_gsp[1].kind == "SPLIT_CHAN"
        and res_gsp[1].split_dims == (2, 4)
    )

    # Reshape with trailing UNIT insertion and extent-1 BATCH merging with preceding DYN:
    # (N, 1, 12) -> (N, 12, 1)
    src_nb1 = _inp("src_nb1", (n_i, u1_i, m12_i))
    dst_nb1 = reshape(src_nb1, (n_i, m12_i, u1_i))
    tags_nb1 = (
        _AxisTag("DYN"),
        _AxisTag("BATCH", positions=(2,)),
        _AxisTag("CHAN", positions=tuple(range(12))),
    )
    res_nb1 = _propagate_view_tags(tags_nb1, src_nb1, dst_nb1, n_ext)
    assert (
        res_nb1 is not None
        and res_nb1[0].kind == "MERGED_DB"
        and res_nb1[2].kind == "UNIT"
    )

    # Trailing extent-1 BATCH: (N, 1) -> (N,)
    src_tr = _inp("src_tr", (n_i, u1_i))
    dst_tr = reshape(src_tr, (n_i,))
    tags_tr = (_AxisTag("DYN"), _AxisTag("BATCH", positions=(1,)))
    res_tr = _propagate_view_tags(tags_tr, src_tr, dst_tr, n_ext)
    assert res_tr is not None and res_tr[0].kind == "MERGED_DB"

    # Unmerging ("D", "B") MERGED_DB back to (D, B):
    src_mdb = _inp("src_mdb", (_idx("db", n_ext * 2), m12_i))
    dst_mdb = reshape(src_mdb, (n_i, _idx("b2m", 2), m12_i))
    tags_mdb = (
        _AxisTag("MERGED_DB", positions=(0, 2), order=("D", "B")),
        _AxisTag("CHAN", positions=tuple(range(12))),
    )
    res_mdb = _propagate_view_tags(tags_mdb, src_mdb, dst_mdb, n_ext)
    assert (
        res_mdb is not None
        and res_mdb[0].kind == "DYN"
        and res_mdb[1].positions == (0, 2)
    )

    # Unsupported op returns None.
    assert _propagate_view_tags(tags_tr, src_tr, add(src_tr, src_tr), n_ext) is None


def test_batched_linear_slice_shrink_multi_slice_and_guards() -> None:
    """Exercise batched slice shrink across multiple slices, channel slicing, axis orders, and rejection guards."""
    rng = np.random.default_rng(149)
    n_ext, b_ext, k_dim, m_dim = 5, 4, 8, 12
    n_i = _idx("n", n_ext)
    b_i = _idx("b", b_ext)
    k_i = _idx("k", k_dim)
    m_i = _idx("m", m_dim)

    # 1. Two consumers reading slices b=(1,) and b=(3,) with CHAN slice and different axis orders ->
    #    shrinks B=4 -> B_sub=2 (sorted_b=(1, 3))!
    x = _inp("x", (b_i, n_i, k_i), differentiable=True)
    w = _inp("w", (b_i, k_i, m_i))
    y = einsum("bnk,bkm->bnm", x, w)  # (4, N, 12)
    # Branch A: gather b=(1,) AND slice CHAN [0:6] (perm == (0, 1, 2))!
    ya = slice_tensor(gather(y, 0, (1,)), ((0, 1), (0, n_ext), (0, 6)))
    # Branch B: transpose to (N, B, M) then gather b=(3,)!
    yb = gather(transpose(y, (1, 0, 2)), 1, (3,))
    loss = add(
        reduce_sum(multiply(ya, ya), (0, 1, 2)), reduce_sum(multiply(yb, yb), (0, 1, 2))
    )
    prog = Program({"loss": loss})
    feeds = {
        "x": rng.normal(size=(b_ext, n_ext, k_dim)),
        "w": rng.normal(size=(b_ext, k_dim, m_dim)),
    }
    opt_p, opt_w, st = push_linear_maps(
        prog, {"w": feeds["w"]}, dynamic_axes={"x": {1: "N"}}
    )
    assert st.batched_linear_slice_shrinks == 1
    einsums = [nd for nd in opt_p.nodes if nd.op == "einsum"]
    assert len(einsums) == 1 and einsums[0].spec.shape == (2, n_ext, m_dim)
    np.testing.assert_allclose(
        float(execute(opt_p, {**opt_w, "x": feeds["x"]}).outputs["loss"]),
        float(execute(prog, feeds).outputs["loss"]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        _vjp_grad(opt_p, "loss", "x", {**opt_w, "x": feeds["x"]}),
        _vjp_grad(prog, "loss", "x", feeds),
        rtol=1e-11,
        atol=1e-11,
    )

    # 2. Guards:
    #    (a) All 4 slices used across 2 cuts (0, 1) and (2, 3) -> cannot shrink!
    y_01 = gather(y, 0, (0, 1))
    y_23 = gather(y, 0, (2, 3))
    prog_all = Program(
        {
            "o": add(
                reduce_sum(multiply(y_01, y_01), (0, 1, 2)),
                reduce_sum(multiply(y_23, y_23), (0, 1, 2)),
            )
        }
    )
    _, _, st_all = push_linear_maps(
        prog_all, {"w": feeds["w"]}, dynamic_axes={"x": {1: "N"}}
    )
    assert st_all.batched_linear_slice_shrinks == 0

    #    (b) Intermediate view exposed as program output -> cannot shrink!
    y_t = transpose(y, (1, 0, 2))
    prog_out = Program({"o": reduce_sum(gather(y_t, 1, (0,)), (0, 1, 2)), "mid": y_t})
    _, _, st_out = push_linear_maps(
        prog_out, {"w": feeds["w"]}, dynamic_axes={"x": {1: "N"}}
    )
    assert st_out.batched_linear_slice_shrinks == 0

    #    (c) Narrowed cut has SPLIT_CHAN tag (reshape to (B, N, 3, 4) -> gather b=(0,)) -> ok_emit=False!
    y_split = reshape(y, (b_i, n_i, _idx("s3", 3), _idx("s4", 4)))
    y_sp0 = gather(y_split, 0, (0,))
    prog_sp = Program({"o": reduce_sum(multiply(y_sp0, y_sp0), (0, 1, 2, 3))})
    _, _, st_sp = push_linear_maps(
        prog_sp, {"w": feeds["w"]}, dynamic_axes={"x": {1: "N"}}
    )
    assert st_sp.batched_linear_slice_shrinks == 0


def test_shared_weight_batch_flatten_variants_and_guards() -> None:
    """Exercise shared-weight flatten with W@X, transposed W, rank-4 X, and guard rejections."""
    rng = np.random.default_rng(163)
    b_ext, n_edges, k_dim, c_dim = 3, 9, 8, 12
    b_i = _idx("b", b_ext)
    e_i = _idx("e", n_edges, "edges")
    k_i = _idx("k", k_dim)
    c_i = _idx("c", c_dim)
    u1_i = _idx("u1", 1)

    # 1. W @ X operand order (st0 and not st1) AND transposed W (C, K) with non-unit coef!
    x = _inp("x", (b_i, e_i, k_i), differentiable=True)
    w_ck = _inp("w_ck", (c_i, k_i), differentiable=True)
    y = einsum("ck,bek->bec", w_ck, x, coefficient=Fraction(3, 5))
    prog = Program({"o": y})
    feeds = {
        "x": rng.normal(size=(b_ext, n_edges, k_dim)),
        "w_ck": rng.normal(size=(c_dim, k_dim)),
    }
    flat_p, _, st = push_linear_maps(
        prog, {}, dynamic_axes={"x": {1: "E"}}, exclude_names=("w_ck",)
    )
    assert st.shared_weight_batch_flattens == 1
    np.testing.assert_allclose(
        execute(flat_p, feeds).outputs["o"],
        execute(prog, feeds).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Guards:
    #    (a) Only unit static leading dim (1, E, K) -> skip flatten!
    x_u1 = _inp("xu1", (u1_i, e_i, k_i))
    _, _, st_u1 = push_linear_maps(
        Program({"o": einsum("bek,ck->bec", x_u1, w_ck)}),
        {},
        dynamic_axes={"xu1": {1: "E"}},
    )
    assert st_u1.shared_weight_batch_flattens == 0

    #    (b) Two dynamic leading symbols tested via direct pass call -> skip flatten!
    from generative_compiler.opt.linear_map_push import (
        _pass_shared_weight_batch_flatten,
    )

    y_2d_test = einsum("bek,ck->bec", x, w_ck)
    p_2d_test = Program({"o": y_2d_test})
    repl_2d, cnt_2d = _pass_shared_weight_batch_flatten(
        p_2d_test,
        {
            x: (SymDim("B", b_ext), SymDim("E", n_edges), SymDim(None, k_dim)),
            w_ck: (SymDim(None, c_dim), SymDim(None, k_dim)),
            y_2d_test: (SymDim("B", b_ext), SymDim("E", n_edges), SymDim(None, c_dim)),
        },
    )
    assert repl_2d == {} and cnt_2d == 0

    #    (c) Output leading labels permuted ("bek,kc->ebc") -> skip flatten!
    _, _, st_perm = push_linear_maps(
        Program({"o": einsum("bek,ck->ebc", x, w_ck)}),
        {},
        dynamic_axes={"x": {1: "E"}},
    )
    assert st_perm.shared_weight_batch_flattens == 0

    #    (d) Non-float32/64 dtype (complex128) -> skip flatten!
    xi = _inp("xi", (b_i, e_i, k_i), dtype="complex128")
    wi = _inp("wi", (k_i, c_i), dtype="complex128")
    _, _, st_int = push_linear_maps(
        Program({"o": einsum("bek,kc->bec", xi, wi)}),
        {},
        dynamic_axes={"xi": {1: "E"}},
    )
    assert st_int.shared_weight_batch_flattens == 0


def test_push_linear_maps_flags_and_round_control() -> None:
    """Exercise allow_weight_folding=False and multi-round fixpoint vs max_rounds=1."""
    rng = np.random.default_rng(179)
    n_ext, k1, m1, c2 = 6, 8, 24, 16
    n_i = _idx("n", n_ext)
    k1_i = _idx("k1", k1)
    m1_i = _idx("m1", m1)
    c2_i = _idx("c2", c2)

    x = _inp("x", (n_i, k1_i))
    w1 = _inp("w1", (k1_i, m1_i))
    w2 = _inp("w2", (m1_i, c2_i))
    y = einsum("nm,mc->nc", einsum("nk,km->nm", x, w1), w2)
    prog = Program({"o": y})
    feeds = {
        "x": rng.normal(size=(n_ext, k1)),
        "w1": rng.normal(size=(k1, m1)),
        "w2": rng.normal(size=(m1, c2)),
    }

    # allow_weight_folding=False skips phases 3-5 completely.
    _, _, st_nofold = push_linear_maps(
        prog,
        {"w1": feeds["w1"], "w2": feeds["w2"]},
        dynamic_axes={"x": {0: "N"}},
        allow_weight_folding=False,
    )
    assert st_nofold.total == 0

    # max_rounds=1 stops after 1 round even if another round could run.
    opt_p, opt_w, st_r1 = push_linear_maps(
        prog,
        {"w1": feeds["w1"], "w2": feeds["w2"]},
        dynamic_axes={"x": {0: "N"}},
        max_rounds=1,
    )
    assert st_r1.linear_chain_contractions == 1
    np.testing.assert_allclose(
        execute(opt_p, {**opt_w, "x": feeds["x"]}).outputs["o"],
        execute(prog, feeds).outputs["o"],
        rtol=1e-12,
        atol=1e-12,
    )
