"""Pure-Python / NumPy unit and integration tests for Pass 4 spatial cutoff lowering.

Covers:
- ``build_spatial_cell_list_csr`` (open & periodic orthorhombic boundaries, edge cases,
  exact brute-force O(N^2) parity, validation errors).
- ``detect_all_pairs_spatial_cutoff`` (algebraic pattern variants, periodic MIC box
  inference, fail-closed rejections).
- ``lower_all_pairs_o_n2_to_o_n`` (structural invariants, pairwise op replay,
  off-diagonal-uniform mask simplification, finite-support verification, and exact
  numerical energy + conservative force parity via TensorIR ``execute`` / ``vjp``).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from generative_compiler.mlip.spatial_cutoff_lowering import (
    AllPairsCutoffMatch,
    _const_scalar,
    _const_vec3,
    _is_pos_broadcast_axis,
    build_spatial_cell_list_csr,
    detect_all_pairs_spatial_cutoff,
    lower_all_pairs_o_n2_to_o_n,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Node,
    Program,
    TensorSpec,
    add,
    broadcast,
    constant,
    execute,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    vjp,
)
from generative_compiler.tensor import ir as tensor_ir

# ---------------------------------------------------------------------------
# Helpers for building pure-TensorIR O(N^2) all-pairs test programs
# ---------------------------------------------------------------------------


def _scalar_const(val: float | bool, dtype: str = "float64") -> Node:
    if dtype == "bool":
        return constant((bool(val),), TensorSpec((), dtype="bool", role="constant"))
    if dtype == "int64":
        return constant((int(val),), TensorSpec((), dtype="int64", role="constant"))
    return constant(
        (Fraction(float(val)),), TensorSpec((), dtype=dtype, role="constant")
    )


def _bcast_scalar(
    val: float | bool, indices: tuple[Index, ...], dtype: str = "float64"
) -> Node:
    return broadcast(_scalar_const(val, dtype=dtype), indices, axes=())


def _make_pair_spaces(
    n_atoms: int,
) -> tuple[Index, Index, Index, Index]:
    n_space = IndexSpace(f"_array_extent_{n_atoms}", "matrix", n_atoms)
    one_space = IndexSpace("_array_extent_1", "matrix", 1)
    d_space = IndexSpace("_array_extent_3", "matrix", 3)
    return (
        Index("i", n_space),
        Index("j", n_space),
        Index("u", one_space),
        Index("d", d_space),
    )


def _make_pos_broadcasts(
    pos: Node,
    i_idx: Index,
    j_idx: Index,
    one_idx: Index,
    d_idx: Index,
    *,
    mode: str = "direct",
) -> tuple[Node, Node]:
    """Return ``(pos_i, pos_j)`` of shape ``(N, N, 3)`` using different IR idioms."""
    if mode == "direct":
        pos_i = broadcast(pos, (i_idx, j_idx, d_idx), axes=(0, 2))
        pos_j = broadcast(pos, (i_idx, j_idx, d_idx), axes=(1, 2))
        return pos_i, pos_j
    if mode == "identity_reshape":
        pos_id = reshape(pos, (i_idx, d_idx))
        pos_i = broadcast(pos_id, (i_idx, j_idx, d_idx), axes=(0, 2))
        pos_j = broadcast(pos_id, (i_idx, j_idx, d_idx), axes=(1, 2))
        return pos_i, pos_j
    raise ValueError(f"Unknown broadcast mode: {mode}")


def _make_morse_all_pairs_program(
    n_atoms: int = 8,
    *,
    rcut: float = 3.5,
    dtype: str = "float64",
    pos_name: str = "pos",
    broadcast_mode: str = "direct",
    diff_order: str = "i_minus_j",
    mic_mode: str | None = None,
    box: float | tuple[float, float, float] = 10.0,
    r2_mode: str = "multiply",
    r_mode: str = "sqrt_eps",
    rcut_mode: str = "r2_lt",
    reduce_mode: str = "flat_01",
    scale_mode: str = "mul_left",
    extra_non_scalar_output: bool = False,
) -> tuple[Program, dict[str, np.ndarray]]:
    """Build a configurable smooth-cutoff Morse O(N^2) TensorIR ``Program``."""
    i_idx, j_idx, one_idx, d_idx = _make_pair_spaces(n_atoms)
    pair3 = (i_idx, j_idx, d_idx)
    pair2 = (i_idx, j_idx)
    wfeeds: dict[str, np.ndarray] = {}

    pos = input_tensor(
        pos_name,
        TensorSpec((i_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    pos_i, pos_j = _make_pos_broadcasts(
        pos, i_idx, j_idx, one_idx, d_idx, mode=broadcast_mode
    )

    if diff_order == "i_minus_j":
        raw_diff = add(pos_i, pos_j, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
    elif diff_order == "i_minus_j_swapped":
        raw_diff = add(pos_j, pos_i, coefficients=(Fraction(-1, 1), Fraction(1, 1)))
    elif diff_order == "j_minus_i":
        raw_diff = add(pos_j, pos_i, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
    elif diff_order == "j_minus_i_swapped":
        raw_diff = add(pos_i, pos_j, coefficients=(Fraction(-1, 1), Fraction(1, 1)))
    else:
        raise ValueError(f"Unknown diff_order: {diff_order}")

    diff = raw_diff
    if mic_mode == "floor_div_const_scalar":
        box_l = float(box) if isinstance(box, (int, float)) else float(box[0])
        b_nd = _bcast_scalar(box_l, pair3, dtype=dtype)
        half = _bcast_scalar(0.5, pair3, dtype=dtype)
        shifts = tensor_ir.floor(add(tensor_ir.divide(raw_diff, b_nd), half))
        diff = add(
            raw_diff,
            multiply(b_nd, shifts),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
    elif mic_mode == "floor_div_const_vec3":
        b_vals = (
            (float(box),) * 3
            if isinstance(box, (int, float))
            else tuple(float(v) for v in box)
        )
        b_c = constant(
            tuple(Fraction(v) for v in b_vals),
            TensorSpec((d_idx,), dtype=dtype, role="constant"),
        )
        b_nd = broadcast(b_c, pair3, axes=(2,))
        half = _bcast_scalar(0.5, pair3, dtype=dtype)
        shifts = tensor_ir.floor(add(tensor_ir.divide(raw_diff, b_nd), half))
        diff = add(
            raw_diff,
            multiply(b_nd, shifts),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
    elif mic_mode == "round_div_weight_vec3":
        b_vals = (
            (float(box),) * 3
            if isinstance(box, (int, float))
            else tuple(float(v) for v in box)
        )
        b_in = input_tensor(
            "box_w",
            TensorSpec((d_idx,), dtype=dtype, role="input", differentiable=False),
        )
        wfeeds["box_w"] = np.asarray(b_vals, dtype=np.dtype(dtype))
        b_nd = broadcast(b_in, pair3, axes=(2,))
        shifts = tensor_ir.round_nearest(tensor_ir.divide(raw_diff, b_nd))
        diff = add(
            raw_diff,
            multiply(b_nd, shifts),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
    elif mic_mode == "floor_mul_inv_box":
        b_vals = (
            (float(box),) * 3
            if isinstance(box, (int, float))
            else tuple(float(v) for v in box)
        )
        b_c = constant(
            tuple(Fraction(v) for v in b_vals),
            TensorSpec((d_idx,), dtype=dtype, role="constant"),
        )
        inv_b_c = constant(
            tuple(Fraction(1.0 / v) for v in b_vals),
            TensorSpec((d_idx,), dtype=dtype, role="constant"),
        )
        b_nd = broadcast(b_c, pair3, axes=(2,))
        inv_b_nd = broadcast(inv_b_c, pair3, axes=(2,))
        half = _bcast_scalar(0.5, pair3, dtype=dtype)
        shifts = tensor_ir.floor(add(multiply(raw_diff, inv_b_nd), half))
        diff = add(
            raw_diff,
            multiply(b_nd, shifts),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
    elif mic_mode == "round_dynamic_box":
        b_in = input_tensor(
            "box_dyn",
            TensorSpec((d_idx,), dtype=dtype, role="input", differentiable=False),
        )
        b_nd = broadcast(b_in, pair3, axes=(2,))
        shifts = tensor_ir.round_nearest(tensor_ir.divide(raw_diff, b_nd))
        diff = add(
            raw_diff,
            multiply(b_nd, shifts),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
    elif mic_mode is not None:
        raise ValueError(f"Unknown mic_mode: {mic_mode}")

    if r2_mode == "multiply":
        sq = multiply(diff, diff)
    elif r2_mode == "power":
        sq = tensor_ir.power(diff, Fraction(2, 1))
    else:
        raise ValueError(f"Unknown r2_mode: {r2_mode}")
    r2 = reduce_sum(sq, axes=(2,))

    if r_mode == "sqrt_eps":
        r = tensor_ir.sqrt(add(r2, _bcast_scalar(1e-12, pair2, dtype=dtype)))
    elif r_mode == "power_half":
        r = tensor_ir.power(
            add(r2, _bcast_scalar(1e-12, pair2, dtype=dtype)), Fraction(1, 2)
        )
    elif r_mode == "safe_mask_where":
        zero = _bcast_scalar(0.0, pair2, dtype=dtype)
        one = _bcast_scalar(1.0, pair2, dtype=dtype)
        pos_mask = tensor_ir.compare("greater", r2, zero)
        safe_r2 = tensor_ir.where(pos_mask, r2, one)
        r = tensor_ir.where(pos_mask, tensor_ir.sqrt(safe_r2), zero)
    elif r_mode == "none":
        r = None
    else:
        raise ValueError(f"Unknown r_mode: {r_mode}")

    # Smooth potential vanishing at r == rcut:
    if r is None:
        # Pure r2-based soft repulsive polynomial: (1 - r2 / rc^2)^2
        rc2_nd = _bcast_scalar(rcut * rcut, pair2, dtype=dtype)
        u_raw = add(
            _bcast_scalar(1.0, pair2, dtype=dtype),
            tensor_ir.divide(r2, rc2_nd),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        u_val = multiply(u_raw, u_raw)
    else:
        # Smooth Morse * (1 - r / rc)^2
        alpha = _bcast_scalar(-1.2, pair2, dtype=dtype)
        r0 = _bcast_scalar(1.8, pair2, dtype=dtype)
        ex = tensor_ir.exp(
            multiply(alpha, add(r, r0, coefficients=(Fraction(1, 1), Fraction(-1, 1))))
        )
        morse = multiply(
            _bcast_scalar(0.4, pair2, dtype=dtype),
            add(
                multiply(ex, ex),
                ex,
                coefficients=(Fraction(1, 1), Fraction(-2, 1)),
            ),
        )
        one_minus = add(
            _bcast_scalar(1.0, pair2, dtype=dtype),
            tensor_ir.divide(r, _bcast_scalar(rcut, pair2, dtype=dtype)),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        u_val = multiply(morse, multiply(one_minus, one_minus))

    eps_mask = tensor_ir.compare(
        "greater", r2, _bcast_scalar(1e-10, pair2, dtype=dtype)
    )
    if rcut_mode == "r2_lt":
        cut_mask = tensor_ir.compare(
            "less", r2, _bcast_scalar(rcut * rcut, pair2, dtype=dtype)
        )
    elif rcut_mode == "r2_gt_rev":
        cut_mask = tensor_ir.compare(
            "greater", _bcast_scalar(rcut * rcut, pair2, dtype=dtype), r2
        )
    elif rcut_mode == "r_lt":
        assert r is not None
        cut_mask = tensor_ir.compare("less", r, _bcast_scalar(rcut, pair2, dtype=dtype))
    elif rcut_mode == "r_le_piecewise":
        assert r is not None
        inner = tensor_ir.compare(
            "less_equal", r, _bcast_scalar(rcut * 0.4, pair2, dtype=dtype)
        )
        outer = tensor_ir.compare(
            "less_equal", r, _bcast_scalar(rcut, pair2, dtype=dtype)
        )
        # Inner core adds a small extra term, outer cutoff bounds total support.
        u_val = tensor_ir.where(
            inner, add(u_val, _bcast_scalar(0.05, pair2, dtype=dtype)), u_val
        )
        cut_mask = outer
    elif rcut_mode == "r_div_sigma":
        assert r is not None
        scaled = tensor_ir.divide(r, _bcast_scalar(rcut, pair2, dtype=dtype))
        cut_mask = tensor_ir.compare(
            "less", scaled, _bcast_scalar(1.0, pair2, dtype=dtype)
        )
    elif rcut_mode == "r_mul_inv_right":
        assert r is not None
        scaled = multiply(r, _bcast_scalar(1.0 / rcut, pair2, dtype=dtype))
        cut_mask = tensor_ir.compare(
            "less", scaled, _bcast_scalar(1.0, pair2, dtype=dtype)
        )
    elif rcut_mode == "r_mul_inv_left":
        assert r is not None
        scaled = multiply(_bcast_scalar(1.0 / rcut, pair2, dtype=dtype), r)
        cut_mask = tensor_ir.compare(
            "less", scaled, _bcast_scalar(1.0, pair2, dtype=dtype)
        )
    else:
        raise ValueError(f"Unknown rcut_mode: {rcut_mode}")

    valid = tensor_ir.logical_and(eps_mask, cut_mask)
    e_ij = tensor_ir.where(valid, u_val, _bcast_scalar(0.0, pair2, dtype=dtype))

    if reduce_mode == "flat_01":
        e_sum = reduce_sum(e_ij, axes=(0, 1))
    elif reduce_mode == "two_step":
        e_row = reduce_sum(e_ij, axes=(1,))
        e_sum = reduce_sum(e_row, axes=(0,))
    else:
        raise ValueError(f"Unknown reduce_mode: {reduce_mode}")

    if scale_mode == "mul_left":
        energy = multiply(_scalar_const(0.5, dtype=dtype), e_sum)
    elif scale_mode == "mul_right":
        energy = multiply(e_sum, _scalar_const(0.5, dtype=dtype))
    elif scale_mode == "scaled_add":
        energy = add(e_sum, coefficients=(Fraction(1, 2),))
    elif scale_mode == "unit":
        energy = e_sum
    elif scale_mode == "cast_reshape":
        half_e = multiply(_scalar_const(0.5, dtype=dtype), e_sum)
        energy = tensor_ir.cast(reshape(half_e, ()), dtype)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    outputs: dict[str, Node] = {}
    if extra_non_scalar_output:
        outputs["atom_e_aux"] = reduce_sum(e_ij, axes=(1,))
    outputs["energy"] = energy
    return Program(outputs), wfeeds


def _eval_lowered_program(
    traced: Any,
    positions: np.ndarray,
    rcut: float,
    *,
    box: np.ndarray | float | None = None,
    dtype: np.dtype[Any] | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate a lowered ``TracedMlipProgram`` via TensorIR ``execute`` (no C++ JIT)."""
    eval_dtype = np.dtype(np.float64) if dtype is None else dtype
    pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
        positions, rcut, box=box
    )
    n_local = int(positions.shape[0])
    dst_idx = np.repeat(np.arange(n_local, dtype=np.int64), np.diff(row_ptr))
    edge_vec = (pos_ext[col_idx] - pos_ext[dst_idx]).astype(eval_dtype)
    feeds = {
        **traced.weight_feeds,
        "edge_vec": edge_vec,
        "dst_idx": dst_idx,
        traced.seed_input_name: np.ones((), dtype=eval_dtype),
    }
    res = execute(traced.program, feeds).outputs
    energy = float(np.asarray(res["energy"]).reshape(-1)[0])
    atom_e = np.asarray(res["atom_energy"], dtype=np.float64)
    eg = np.asarray(res["edge_grad"], dtype=np.float64)
    grad_pos = np.zeros((n_local, 3), dtype=np.float64)
    np.add.at(grad_pos, dst_idx, -eg)
    np.add.at(grad_pos, owner[col_idx], eg)
    return energy, atom_e, grad_pos


def _brute_force_pairs(
    positions: np.ndarray, rcut: float, *, box: np.ndarray | float | None = None
) -> dict[int, dict[int, np.ndarray]]:
    """Reference O(N^2) neighbor table mapping i -> {j: dr_ij} (MIC if periodic)."""
    pos = np.asarray(positions, dtype=np.float64)
    n = int(pos.shape[0])
    rc2 = float(rcut) ** 2
    box_vec = (
        None
        if box is None
        else (
            np.full(3, float(box), dtype=np.float64)
            if np.ndim(box) == 0
            else np.asarray(box, dtype=np.float64).reshape(3)
        )
    )
    out: dict[int, dict[int, np.ndarray]] = {i: {} for i in range(n)}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dr = pos[j] - pos[i]
            if box_vec is not None:
                dr = dr - box_vec * np.round(dr / box_vec)
            d2 = float(np.dot(dr, dr))
            if 1e-24 < d2 < rc2:
                out[i][j] = dr
    return out


# ===========================================================================
# 1. Tests for build_spatial_cell_list_csr
# ===========================================================================


class TestBuildSpatialCellListCsr:
    """Verify O(N) 3D spatial cell-list CSR builder against O(N^2) reference."""

    @pytest.mark.parametrize("bad_rcut", [0.0, -1.5, float("nan"), float("inf")])
    def test_invalid_rcut_raises(self, bad_rcut: float) -> None:
        pos = np.zeros((3, 3), dtype=np.float64)
        with pytest.raises(ValueError, match="rcut must be finite and > 0"):
            build_spatial_cell_list_csr(pos, bad_rcut)

    @pytest.mark.parametrize("box", [None, 10.0, np.array([10.0, 12.0, 14.0])])
    def test_empty_point_cloud(self, box: Any) -> None:
        pos = np.empty((0, 3), dtype=np.float64)
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
            pos, 2.5, box=box
        )
        assert pos_ext.shape == (0, 3)
        np.testing.assert_array_equal(row_ptr, np.array([0], dtype=np.int32))
        assert col_idx.size == 0
        assert owner.size == 0

    @pytest.mark.parametrize("box", [None, 10.0])
    def test_single_atom_self_excluded(self, box: Any) -> None:
        pos = np.array([[1.2, 3.4, 5.6]], dtype=np.float64)
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
            pos, 2.5, box=box
        )
        np.testing.assert_array_equal(row_ptr, np.array([0, 0], dtype=np.int32))
        assert col_idx.size == 0
        assert owner[0] == 0
        assert pos_ext.shape[0] >= 1

    def test_open_coincident_and_isolated_atoms(self) -> None:
        # Two coincident atoms (d2 == 0 excluded) and one isolated atom far away.
        pos = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [100.0, 100.0, 100.0],
            ],
            dtype=np.float64,
        )
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(pos, 2.0)
        np.testing.assert_array_equal(pos_ext, pos)
        np.testing.assert_array_equal(row_ptr, np.zeros(4, dtype=np.int32))
        assert col_idx.size == 0
        np.testing.assert_array_equal(owner, np.arange(3, dtype=np.int32))

    @pytest.mark.parametrize(
        "name,n_atoms,scale,rcut",
        [
            ("clustered_single_cell", 12, 0.8, 2.0),
            ("medium_uniform", 64, 12.0, 3.2),
            ("sparse_stretched", 35, 25.0, 4.0),
        ],
    )
    def test_open_boundary_exact_parity(
        self, name: str, n_atoms: int, scale: float, rcut: float
    ) -> None:
        rng = np.random.default_rng(100 + n_atoms)
        pos = rng.uniform(-scale, scale, size=(n_atoms, 3))
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(pos, rcut)

        np.testing.assert_array_equal(pos_ext, pos)
        np.testing.assert_array_equal(owner, np.arange(n_atoms, dtype=np.int32))
        assert row_ptr.shape == (n_atoms + 1,)
        assert row_ptr[0] == 0
        assert row_ptr[-1] == col_idx.size

        ref = _brute_force_pairs(pos, rcut)
        for i in range(n_atoms):
            nbrs = col_idx[row_ptr[i] : row_ptr[i + 1]]
            assert i not in nbrs, f"{name}: self-loop on atom {i}"
            assert {int(j) for j in nbrs} == set(ref[i].keys())
            for j in nbrs:
                dr = pos_ext[int(j)] - pos_ext[i]
                np.testing.assert_allclose(dr, ref[i][int(j)], atol=1e-13)

    def test_periodic_scalar_and_anisotropic_orthorhombic_exact_parity(self) -> None:
        rng = np.random.default_rng(2025)
        # Include corner/edge/face atoms near all 26 ghost-shift boundaries + unwrapped coords.
        corners = np.array(
            [
                [0.2, 0.2, 0.2],
                [9.8, 0.2, 0.2],
                [0.2, 11.8, 0.2],
                [0.2, 0.2, 13.8],
                [9.8, 11.8, 13.8],
                [9.8, 11.8, 0.2],
                [9.8, 0.2, 13.8],
                [0.2, 11.8, 13.8],
                [-0.3, 12.4, 28.2],  # Outside [0, L), must wrap via mod
            ],
            dtype=np.float64,
        )
        interior = rng.uniform(0.0, 1.0, size=(36, 3)) * np.array([10.0, 12.0, 14.0])
        pos = np.vstack([corners, interior])
        rcut = 2.6

        # 1) Anisotropic orthorhombic 3-vector box
        box_vec = np.array([10.0, 12.0, 14.0], dtype=np.float64)
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
            pos, rcut, box=box_vec
        )
        n_local = pos.shape[0]
        # Verify ghost copies were created across boundaries
        assert pos_ext.shape[0] > n_local
        assert owner.shape == (pos_ext.shape[0],)
        np.testing.assert_array_equal(
            owner[:n_local], np.arange(n_local, dtype=np.int32)
        )
        assert np.all((owner >= 0) & (owner < n_local))

        ref = _brute_force_pairs(pos, rcut, box=box_vec)
        for i in range(n_local):
            nbrs = col_idx[row_ptr[i] : row_ptr[i + 1]]
            owners = [int(owner[int(j)]) for j in nbrs]
            assert len(owners) == len(set(owners)), "Duplicate periodic image detected"
            assert set(owners) == set(ref[i].keys())
            for j in nbrs:
                dr = pos_ext[int(j)] - pos_ext[i]
                np.testing.assert_allclose(dr, ref[i][int(owner[int(j)])], atol=1e-12)

        # 2) Scalar cubic box
        pos_cubic = rng.uniform(-2.0, 12.0, size=(30, 3))
        box_s = 10.0
        pos_ext_s, row_ptr_s, col_idx_s, owner_s = build_spatial_cell_list_csr(
            pos_cubic, 2.5, box=box_s
        )
        ref_s = _brute_force_pairs(pos_cubic, 2.5, box=box_s)
        for i in range(pos_cubic.shape[0]):
            nbrs = col_idx_s[row_ptr_s[i] : row_ptr_s[i + 1]]
            assert {int(owner_s[int(j)]) for j in nbrs} == set(ref_s[i].keys())
            for j in nbrs:
                dr = pos_ext_s[int(j)] - pos_ext_s[i]
                np.testing.assert_allclose(
                    dr, ref_s[i][int(owner_s[int(j)])], atol=1e-12
                )

    def test_periodic_validation_errors(self) -> None:
        pos = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float64)

        for bad_box in (
            0.0,
            -5.0,
            float("nan"),
            float("inf"),
            np.array([10.0, 0.0, 10.0]),
            np.array([10.0, -2.0, 10.0]),
            np.array([10.0, np.nan, 10.0]),
        ):
            with pytest.raises(ValueError, match="Periodic box lengths must be finite"):
                build_spatial_cell_list_csr(pos, 2.0, box=bad_box)

        # Cutoff violating minimum-image convention (L < 2 * rcut)
        with pytest.raises(ValueError, match="violates minimum-image convention"):
            build_spatial_cell_list_csr(pos, 3.0, box=5.5)
        with pytest.raises(ValueError, match="violates minimum-image convention"):
            build_spatial_cell_list_csr(
                pos, 3.0, box=np.array([10.0, 5.9, 10.0], dtype=np.float64)
            )

        # Triclinic 3x3 box matrix is rejected (cannot reshape to orthorhombic 3-vector)
        triclinic = np.array(
            [[10.0, 2.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float64
        )
        with pytest.raises(ValueError):
            build_spatial_cell_list_csr(pos, 2.0, box=triclinic)


# ===========================================================================
# 2. Tests for internal constant / broadcast helpers
# ===========================================================================


class TestInternalHelpers:
    """Exercise edge branches of ``_const_scalar``, ``_const_vec3``, and ``_is_pos_broadcast_axis``."""

    def test_const_scalar_and_vec3_variants(self) -> None:
        d_idx = Index("d", IndexSpace("_array_extent_3", "matrix", 3))
        two_idx = Index("t", IndexSpace("_array_extent_2", "matrix", 2))
        one_idx = Index("u", IndexSpace("_array_extent_1", "matrix", 1))

        # Bool non-tuple constant + float wrapper unwrapping (cast / stop_gradient)
        c_bool = _scalar_const(True, dtype="bool")
        c_f32_wrapped = tensor_ir.stop_gradient(
            tensor_ir.cast(_scalar_const(4.0, dtype="float32"), "float64")
        )
        assert _const_scalar(c_bool, {}) == 1.0
        assert _const_scalar(c_f32_wrapped, {}) == 4.0
        assert _const_vec3(c_f32_wrapped, {}) == (4.0, 4.0, 4.0)

        # Non-positive scalar falls through _const_vec3
        c_neg = _scalar_const(-2.0, dtype="float64")
        assert _const_scalar(c_neg, {}) == -2.0
        assert _const_vec3(c_neg, {}) is None

        # 3-vector constant (positive vs contains non-positive)
        c_vec_pos = constant(
            (Fraction(8, 1), Fraction(9, 1), Fraction(10, 1)),
            TensorSpec((d_idx,), dtype="float64", role="constant"),
        )
        assert _const_scalar(c_vec_pos, {}) is None
        assert _const_vec3(broadcast(c_vec_pos, (one_idx, d_idx), axes=(1,)), {}) == (
            8.0,
            9.0,
            10.0,
        )

        c_vec_neg = constant(
            (Fraction(8, 1), Fraction(-1, 1), Fraction(10, 1)),
            TensorSpec((d_idx,), dtype="float64", role="constant"),
        )
        assert _const_vec3(c_vec_neg, {}) is None

        # 2-element constant fails len == 3 check
        c_vec2 = constant(
            (Fraction(3, 1), Fraction(4, 1)),
            TensorSpec((two_idx,), dtype="float64", role="constant"),
        )
        assert _const_vec3(c_vec2, {}) is None

        # Static weight feeds: uniform scalar, 3-vec positive, 3-vec non-pos, 2-vec, differentiable
        w_s = input_tensor(
            "ws",
            TensorSpec((one_idx,), dtype="float64", role="input", differentiable=False),
        )
        w_3 = input_tensor(
            "w3",
            TensorSpec((d_idx,), dtype="float64", role="input", differentiable=False),
        )
        w_2 = input_tensor(
            "w2",
            TensorSpec((two_idx,), dtype="float64", role="input", differentiable=False),
        )
        w_diff = input_tensor(
            "wd",
            TensorSpec(
                (d_idx,), dtype="float64", role="parameter", differentiable=True
            ),
        )
        feeds = {
            "ws": np.array([6.0]),
            "w3": np.array([7.0, 8.0, 9.0]),
            "w2": np.array([7.0, 8.0]),
            "wd": np.array([7.0, 8.0, 9.0]),
        }
        assert _const_scalar(w_s, feeds) == 6.0
        assert _const_vec3(w_s, feeds) == (6.0, 6.0, 6.0)
        assert _const_vec3(w_3, feeds) == (7.0, 8.0, 9.0)
        assert _const_vec3(w_3, {"w3": np.array([7.0, 0.0, 9.0])}) is None
        assert _const_vec3(w_2, feeds) is None
        assert _const_vec3(w_diff, feeds) is None
        assert _const_scalar(w_3, feeds) is None

    def test_is_pos_broadcast_axis_negative_cases(self) -> None:
        i_idx, j_idx, _, d_idx = _make_pair_spaces(4)
        pos = input_tensor(
            "pos",
            TensorSpec(
                (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        other = input_tensor(
            "other",
            TensorSpec(
                (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        # Wrong shape
        assert _is_pos_broadcast_axis(pos, pos, 0, 4) is False
        # Not a broadcast op (e.g. add of shape (4, 4, 3))
        b0 = broadcast(pos, (i_idx, j_idx, d_idx), axes=(0, 2))
        added = add(b0, b0)
        assert _is_pos_broadcast_axis(added, pos, 0, 4) is False
        # Broadcast of a different tensor
        b_other = broadcast(other, (i_idx, j_idx, d_idx), axes=(0, 2))
        assert _is_pos_broadcast_axis(b_other, pos, 0, 4) is False
        # Direct broadcast with identity reshape in between
        pos_id = reshape(pos, (i_idx, d_idx))
        b_id = broadcast(pos_id, (i_idx, j_idx, d_idx), axes=(1, 2))
        assert _is_pos_broadcast_axis(b_id, pos, 1, 4) is True
        assert _is_pos_broadcast_axis(b_id, pos, 0, 4) is False


# ===========================================================================
# 3. Tests for detect_all_pairs_spatial_cutoff
# ===========================================================================


class TestDetectAllPairsSpatialCutoff:
    """Verify positive detection across algebraic variants and fail-closed rejections."""

    @pytest.mark.parametrize("broadcast_mode", ["direct", "identity_reshape"])
    @pytest.mark.parametrize(
        "diff_order,expected_sign",
        [
            ("j_minus_i", True),
            ("j_minus_i_swapped", True),
            ("i_minus_j", False),
            ("i_minus_j_swapped", False),
        ],
    )
    def test_broadcast_and_sign_variants(
        self, broadcast_mode: str, diff_order: str, expected_sign: bool
    ) -> None:
        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=5,
            rcut=3.0,
            broadcast_mode=broadcast_mode,
            diff_order=diff_order,
        )
        m = detect_all_pairs_spatial_cutoff(prog, weight_feeds=wfeeds)
        assert isinstance(m, AllPairsCutoffMatch)
        assert m.sign_j_minus_i is expected_sign
        assert m.is_periodic is False
        assert m.rcut == pytest.approx(3.0)
        assert m.energy_scale == pytest.approx(0.5)

    @pytest.mark.parametrize("r2_mode", ["multiply", "power"])
    @pytest.mark.parametrize(
        "r_mode", ["sqrt_eps", "power_half", "safe_mask_where", "none"]
    )
    def test_r2_and_r_variants(self, r2_mode: str, r_mode: str) -> None:
        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=5, rcut=4.0, r2_mode=r2_mode, r_mode=r_mode
        )
        m = detect_all_pairs_spatial_cutoff(prog, weight_feeds=wfeeds)
        assert m is not None
        assert m.rcut == pytest.approx(4.0)
        if r_mode == "none":
            assert m.r_node is None
        else:
            assert m.r_node is not None

    @pytest.mark.parametrize(
        "rcut_mode",
        [
            "r2_lt",
            "r2_gt_rev",
            "r_lt",
            "r_le_piecewise",
            "r_div_sigma",
            "r_mul_inv_right",
            "r_mul_inv_left",
        ],
    )
    def test_rcut_extraction_variants(self, rcut_mode: str) -> None:
        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=5, rcut=4.5, rcut_mode=rcut_mode
        )
        m = detect_all_pairs_spatial_cutoff(prog, weight_feeds=wfeeds)
        assert m is not None
        assert m.rcut == pytest.approx(4.5, rel=1e-6)

    @pytest.mark.parametrize("reduce_mode", ["flat_01", "two_step"])
    @pytest.mark.parametrize(
        "scale_mode,expected_scale",
        [
            ("mul_left", 0.5),
            ("mul_right", 0.5),
            ("scaled_add", 0.5),
            ("unit", 1.0),
            ("cast_reshape", 0.5),
        ],
    )
    def test_reduction_and_scale_variants(
        self, reduce_mode: str, scale_mode: str, expected_scale: float
    ) -> None:
        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=5,
            rcut=3.2,
            reduce_mode=reduce_mode,
            scale_mode=scale_mode,
            extra_non_scalar_output=True,
        )
        m = detect_all_pairs_spatial_cutoff(prog, weight_feeds=wfeeds)
        assert m is not None
        assert m.energy_output_name == "energy"
        assert m.energy_scale == pytest.approx(expected_scale)

    @pytest.mark.parametrize(
        "mic_mode,box,expected_box,expect_box_node",
        [
            ("floor_div_const_scalar", 12.0, (12.0, 12.0, 12.0), False),
            ("floor_div_const_vec3", (10.0, 11.0, 12.0), (10.0, 11.0, 12.0), False),
            ("round_div_weight_vec3", (9.0, 10.5, 12.0), (9.0, 10.5, 12.0), False),
            ("floor_mul_inv_box", (8.0, 10.0, 12.0), (8.0, 10.0, 12.0), False),
            ("round_dynamic_box", 10.0, None, True),
        ],
    )
    def test_periodic_mic_box_inference(
        self,
        mic_mode: str,
        box: Any,
        expected_box: tuple[float, float, float] | None,
        expect_box_node: bool,
    ) -> None:
        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=5, rcut=3.0, mic_mode=mic_mode, box=box
        )
        m = detect_all_pairs_spatial_cutoff(prog, weight_feeds=wfeeds)
        assert m is not None
        assert m.is_periodic is True
        if expected_box is None:
            assert m.inferred_box is None
        else:
            assert m.inferred_box is not None
            assert m.inferred_box == pytest.approx(expected_box, rel=1e-6)
        assert (m.box_node is not None) is expect_box_node

    def test_pos_input_name_and_rcut_hint(self) -> None:
        # Smooth potential without explicit r < rc comparison relies on rcut_hint
        i_idx, j_idx, _, d_idx = _make_pair_spaces(4)
        pos = input_tensor(
            "coords",
            TensorSpec(
                (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        pos_i = broadcast(pos, (i_idx, j_idx, d_idx), axes=(0, 2))
        pos_j = broadcast(pos, (i_idx, j_idx, d_idx), axes=(1, 2))
        diff = add(pos_j, pos_i, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
        r2 = reduce_sum(multiply(diff, diff), axes=(2,))
        e_ij = tensor_ir.exp(add(r2, coefficients=(Fraction(-1, 1),)))
        prog = Program({"energy": reduce_sum(e_ij, axes=(0, 1))})

        # Without rcut_hint -> None
        assert detect_all_pairs_spatial_cutoff(prog) is None
        # With non-positive rcut_hint -> None
        assert detect_all_pairs_spatial_cutoff(prog, rcut_hint=-1.0) is None
        # With wrong pos_input_name -> None
        assert (
            detect_all_pairs_spatial_cutoff(prog, pos_input_name="wrong", rcut_hint=3.0)
            is None
        )
        # With matching pos_input_name & valid rcut_hint -> Match
        m = detect_all_pairs_spatial_cutoff(
            prog, pos_input_name="coords", rcut_hint=3.0
        )
        assert m is not None
        assert m.rcut == pytest.approx(3.0)
        assert m.pos_node.attrs["name"] == "coords"

    def test_fail_closed_rejections(self) -> None:
        # 1) N == 1 (too few atoms)
        i1, _, _, d_idx = _make_pair_spaces(1)
        pos1 = input_tensor(
            "pos",
            TensorSpec(
                (i1, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(pos1, axes=(0, 1))})
            )
            is None
        )

        # 2) pos_i + pos_j (wrong coefficients, not a difference)
        i_idx, j_idx, _, d_idx = _make_pair_spaces(4)
        pos = input_tensor(
            "pos",
            TensorSpec(
                (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        pos_i = broadcast(pos, (i_idx, j_idx, d_idx), axes=(0, 2))
        pos_j = broadcast(pos, (i_idx, j_idx, d_idx), axes=(1, 2))
        pos_sum = add(pos_i, pos_j)
        r2_bad = reduce_sum(multiply(pos_sum, pos_sum), axes=(2,))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(r2_bad, axes=(0, 1))}), rcut_hint=3.0
            )
            is None
        )

        # 3) raw_diff exists but not squared into r2
        raw_diff = add(pos_j, pos_i, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
        not_r2 = reduce_sum(raw_diff, axes=(2,))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(not_r2, axes=(0, 1))}), rcut_hint=3.0
            )
            is None
        )

        # 4) Arbitrary non-MIC transform between raw_diff and r2 (e.g. raw_diff * 0.5)
        scaled_diff = multiply(
            raw_diff, _bcast_scalar(0.5, (i_idx, j_idx, d_idx), dtype="float64")
        )
        r2_scaled = reduce_sum(multiply(scaled_diff, scaled_diff), axes=(2,))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(r2_scaled, axes=(0, 1))}), rcut_hint=3.0
            )
            is None
        )

        # 5) Non-orthorhombic triclinic MIC using einsum with (3, 3) matrix
        d2_idx = Index("k", IndexSpace("_array_extent_3", "matrix", 3))
        tri_inv = input_tensor(
            "inv_box",
            TensorSpec(
                (d_idx, d2_idx), dtype="float64", role="input", differentiable=False
            ),
        )
        tri_box = input_tensor(
            "box_mat",
            TensorSpec(
                (d2_idx, d_idx), dtype="float64", role="input", differentiable=False
            ),
        )
        frac = tensor_ir.einsum("ijd,dk->ijk", raw_diff, tri_inv)
        wrapped = add(
            raw_diff,
            tensor_ir.einsum("ijk,kd->ijd", tensor_ir.round_nearest(frac), tri_box),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        r2_tri = reduce_sum(multiply(wrapped, wrapped), axes=(2,))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(r2_tri, axes=(0, 1))}),
                weight_feeds={"inv_box": np.eye(3), "box_mat": np.eye(3) * 10.0},
                rcut_hint=3.0,
            )
            is None
        )

        # 5b) 2D non-orthorhombic (N, N) weight matrix inside MIC subgraph (no einsum)
        box_2d = input_tensor(
            "box_2d",
            TensorSpec(
                (i_idx, j_idx), dtype="float64", role="input", differentiable=False
            ),
        )
        box_2d_b = broadcast(box_2d, (i_idx, j_idx, d_idx), axes=(0, 1))
        diff_2d = add(
            raw_diff,
            multiply(
                box_2d_b, tensor_ir.round_nearest(tensor_ir.divide(raw_diff, box_2d_b))
            ),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        r2_2d = reduce_sum(multiply(diff_2d, diff_2d), axes=(2,))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(r2_2d, axes=(0, 1))}),
                weight_feeds={"box_2d": np.full((4, 4), 10.0)},
                rcut_hint=3.0,
            )
            is None
        )

        # 6) No scalar sum output (only (N,) output)
        r2 = reduce_sum(multiply(raw_diff, raw_diff), axes=(2,))
        cut = tensor_ir.compare("less", r2, _bcast_scalar(9.0, (i_idx, j_idx)))
        e_ij = tensor_ir.where(cut, r2, _bcast_scalar(0.0, (i_idx, j_idx)))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"atom_e": reduce_sum(e_ij, axes=(1,))})
            )
            is None
        )

        # 7) Disallowed op in pairwise kernel (transpose across pair axes)
        e_trans = tensor_ir.transpose(e_ij, (1, 0))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(e_trans, axes=(0, 1))})
            )
            is None
        )

        # 8) Cross-pair reduce over pair axis 1 inside pairwise kernel
        row_sum = broadcast(reduce_sum(e_ij, axes=(1,)), (i_idx, j_idx), axes=(0,))
        e_cross = multiply(e_ij, row_sum)
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(e_cross, axes=(0, 1))})
            )
            is None
        )

        # 9) Dynamic per-atom (N,) tensor mixed into pairwise kernel
        charge = input_tensor(
            "q",
            TensorSpec((i_idx,), dtype="float64", role="input", differentiable=False),
        )
        q_sq = multiply(charge, charge)
        e_with_q = multiply(e_ij, broadcast(q_sq, (i_idx, j_idx), axes=(0,)))
        assert (
            detect_all_pairs_spatial_cutoff(
                Program({"energy": reduce_sum(e_with_q, axes=(0, 1))})
            )
            is None
        )

        # 10) Pair energy does not depend on diff_node (only constant/independent)
        indep = _bcast_scalar(1.0, (i_idx, j_idx))
        # Keep r2 live via another output so stage 1-3 succeed, while energy ignores diff_node
        assert (
            detect_all_pairs_spatial_cutoff(
                Program(
                    {
                        "r2_aux": r2,
                        "energy": reduce_sum(indep, axes=(0, 1)),
                    }
                ),
                rcut_hint=3.0,
            )
            is None
        )


# ===========================================================================
# 4. Tests for lower_all_pairs_o_n2_to_o_n
# ===========================================================================


class TestLowerAllPairsON2ToON:
    """Verify structural rewriting, op replay, safety checks, and exact energy/force parity."""

    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    @pytest.mark.parametrize("diff_order", ["j_minus_i", "i_minus_j"])
    def test_open_boundary_energy_and_force_parity(
        self, dtype: str, diff_order: str
    ) -> None:
        n_atoms = 10
        rcut = 3.6
        rng = np.random.default_rng(77 if dtype == "float64" else 88)
        pos = rng.uniform(0.0, 5.0, size=(n_atoms, 3)).astype(np.dtype(dtype))

        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=n_atoms,
            rcut=rcut,
            dtype=dtype,
            diff_order=diff_order,
            r_mode="sqrt_eps",
            rcut_mode="r2_lt",
        )
        _, _, col_idx, _ = build_spatial_cell_list_csr(pos, rcut)
        n_edges = int(col_idx.size)
        assert n_edges > 0

        traced, spec, match = lower_all_pairs_o_n2_to_o_n(
            prog,
            weight_feeds=wfeeds,
            species=("Ar",),
            architecture="test-morse",
            trace_n_atoms=n_atoms,
            trace_n_edges=n_edges,
        )

        # Structural assertions
        assert spec.architecture == "test-morse"
        assert spec.type_map == ("Ar",)
        assert spec.rcut == pytest.approx(rcut)
        assert match.is_periodic is False
        assert traced.symbol_order == ("N", "E")
        assert traced.dynamic_axes == {"edge_vec": {0: "E"}, "dst_idx": {0: "E"}}
        assert traced.index_target_symbols == {"dst_idx": "N"}
        assert {"energy", "atom_energy", "edge_grad"}.issubset(
            set(traced.program.outputs)
        )
        # Ensure no O(N^2) (N, N, ...) intermediate tensors remain in the lowered program
        for nd in traced.program.live_nodes:
            assert nd.spec.shape[:2] != (n_atoms, n_atoms)

        # Reference O(N^2) primal energy & exact VJP gradient
        ref_exec = execute(prog, {**wfeeds, "pos": pos})
        e_ref = float(np.asarray(ref_exec.outputs["energy"]).reshape(-1)[0])
        vjp_res = vjp(
            prog,
            {**wfeeds, "pos": pos},
            {"energy": np.ones((), dtype=np.dtype(dtype))},
            allow_comparison_where=True,
        )
        g_ref = np.asarray(vjp_res.input_cotangents["pos"], dtype=np.float64)

        # Evaluate lowered O(N) program via TensorIR interpreter
        e_got, atom_e_got, g_got = _eval_lowered_program(
            traced, pos, rcut, dtype=np.dtype(dtype)
        )

        tol = 1e-11 if dtype == "float64" else 2e-5
        assert e_got == pytest.approx(e_ref, rel=tol, abs=tol)
        assert float(np.sum(atom_e_got)) == pytest.approx(e_ref, rel=tol, abs=tol)
        np.testing.assert_allclose(g_got, g_ref, rtol=tol, atol=tol)

        # Cross-check forces against central finite differences in float64
        if dtype == "float64":
            eps = 1e-6
            g_fd = np.zeros_like(pos)
            for a in range(n_atoms):
                for c in range(3):
                    p_plus = pos.copy()
                    p_minus = pos.copy()
                    p_plus[a, c] += eps
                    p_minus[a, c] -= eps
                    ep = float(
                        execute(prog, {**wfeeds, "pos": p_plus}).outputs["energy"]
                    )
                    em = float(
                        execute(prog, {**wfeeds, "pos": p_minus}).outputs["energy"]
                    )
                    g_fd[a, c] = (ep - em) / (2.0 * eps)
            np.testing.assert_allclose(g_got, g_fd, rtol=1e-6, atol=1e-6)

    def test_periodic_orthorhombic_energy_and_force_parity(self) -> None:
        n_atoms = 12
        rcut = 3.2
        box = (9.0, 10.0, 11.0)
        rng = np.random.default_rng(314)
        # Place atoms across boundaries as well as interior
        pos = rng.uniform(0.0, 1.0, size=(n_atoms, 3)) * np.array(box)
        pos[0] = [0.2, 0.2, 0.2]
        pos[1] = [8.8, 9.8, 10.8]  # Periodic distance to atom 0 is sqrt(3)*0.4 < rcut

        prog, wfeeds = _make_morse_all_pairs_program(
            n_atoms=n_atoms,
            rcut=rcut,
            dtype="float64",
            mic_mode="floor_div_const_vec3",
            box=box,
            r_mode="power_half",
            rcut_mode="r_lt",
        )
        box_arr = np.asarray(box, dtype=np.float64)
        _, _, col_idx, _ = build_spatial_cell_list_csr(pos, rcut, box=box_arr)
        traced, _, match = lower_all_pairs_o_n2_to_o_n(
            prog,
            weight_feeds=wfeeds,
            trace_n_atoms=n_atoms,
            trace_n_edges=int(col_idx.size),
        )
        assert match.is_periodic is True
        assert match.inferred_box == pytest.approx(box)

        e_ref = float(execute(prog, {**wfeeds, "pos": pos}).outputs["energy"])
        g_ref = np.asarray(
            vjp(
                prog,
                {**wfeeds, "pos": pos},
                {"energy": np.ones((), dtype=np.float64)},
                allow_comparison_where=True,
            ).input_cotangents["pos"],
            dtype=np.float64,
        )
        e_got, _, g_got = _eval_lowered_program(
            traced, pos, rcut, box=box_arr, dtype=np.dtype(np.float64)
        )
        assert e_got == pytest.approx(e_ref, rel=1e-11, abs=1e-11)
        np.testing.assert_allclose(g_got, g_ref, rtol=1e-11, atol=1e-11)

    def test_rich_pairwise_ops_casts_and_unit_scale(self) -> None:
        """Exercise all pairwise TensorIR ops in ``lower_all_pairs_o_n2_to_o_n``."""
        n_atoms = 8
        rcut = 3.5
        rng = np.random.default_rng(512)
        pos = rng.uniform(0.0, 4.0, size=(n_atoms, 3)).astype(np.float32)

        i_idx, j_idx, one_idx, d_idx = _make_pair_spaces(n_atoms)
        pair3 = (i_idx, j_idx, d_idx)
        pair2 = (i_idx, j_idx)
        pair2_1 = (i_idx, j_idx, one_idx)

        pos_nd = input_tensor(
            "pos",
            TensorSpec(
                (i_idx, d_idx), dtype="float32", role="parameter", differentiable=True
            ),
        )
        pos_i = broadcast(pos_nd, pair3, axes=(0, 2))
        pos_j = broadcast(pos_nd, pair3, axes=(1, 2))
        raw_diff = add(pos_j, pos_i, coefficients=(Fraction(1, 1), Fraction(-1, 1)))
        # Cast diff to float64 inside pairwise path to exercise diff_e dtype cast &
        # float32->float64->float32 cast collapsing.
        diff_f32 = raw_diff
        r2 = reduce_sum(multiply(diff_f32, diff_f32), axes=(2,))
        r = tensor_ir.sqrt(add(r2, _bcast_scalar(1e-8, pair2, dtype="float32")))

        # Reshape (N, N) -> (N, N, 1) -> (N, N)
        r_3 = reshape(r, pair2_1)
        r_back = reshape(r_3, pair2)

        # Non-constant broadcast (N, N) -> (N, N, 3) multiplied with diff_f32, then reduced
        r_bcast3 = broadcast(r_back, pair3, axes=(0, 1))
        feat = reduce_sum(multiply(r_bcast3, multiply(diff_f32, diff_f32)), axes=(2,))

        # Cast round-trip float32 -> float64 -> float32 + identity cast
        r_f64 = tensor_ir.cast(r_back, "float64")
        r_rt = tensor_ir.cast(r_f64, "float32")
        r_id = tensor_ir.cast(r_rt, "float32")

        # Transcendental + stop_gradient + floor + round + atan2 + power + log + exp
        one = _bcast_scalar(1.0, pair2, dtype="float32")
        rc_nd = _bcast_scalar(rcut, pair2, dtype="float32")
        u_trig = add(tensor_ir.sin(r_id), tensor_ir.cos(r_id))
        u_tanh = tensor_ir.tanh(
            tensor_ir.divide(feat, _bcast_scalar(10.0, pair2, dtype="float32"))
        )
        u_log_exp = multiply(
            tensor_ir.log(add(one, r_id)),
            tensor_ir.exp(add(r_id, coefficients=(Fraction(-1, 2),))),
        )
        u_ang = tensor_ir.atan2(r_id, one)
        u_pow = tensor_ir.power(add(one, r_id), Fraction(2, 1))
        u_step = add(
            tensor_ir.stop_gradient(tensor_ir.floor(r_id)),
            tensor_ir.stop_gradient(tensor_ir.round_nearest(r_id)),
        )
        u_total = add(
            add(u_trig, u_tanh),
            add(add(u_log_exp, u_ang), add(u_pow, u_step)),
        )

        # Logical or + not + comparisons (use r in r_family so outer rcut=3.5 is extracted)
        lt_rc = tensor_ir.compare("less", r, rc_nd)
        le_zero = tensor_ir.compare(
            "less_equal", r2, _bcast_scalar(1e-8, pair2, dtype="float32")
        )
        nz = tensor_ir.logical_not(le_zero)
        eq_false = tensor_ir.compare(
            "equal", r2, _bcast_scalar(-1.0, pair2, dtype="float32")
        )
        valid = tensor_ir.logical_and(tensor_ir.logical_or(nz, eq_false), lt_rc)

        e_ij_f32 = tensor_ir.where(
            valid, u_total, _bcast_scalar(0.0, pair2, dtype="float32")
        )
        # Cast e_ij to float64 before sum -> triggers collapse back to float32 in lowering
        e_ij_f64 = tensor_ir.cast(e_ij_f32, "float64")
        prog = Program({"energy": reduce_sum(e_ij_f64, axes=(0, 1))})

        _, _, col_idx, _ = build_spatial_cell_list_csr(pos, rcut)
        traced, _, match = lower_all_pairs_o_n2_to_o_n(
            prog,
            trace_n_atoms=n_atoms,
            trace_n_edges=int(col_idx.size),
        )
        assert match.energy_scale == pytest.approx(1.0)

        e_ref = float(execute(prog, {"pos": pos}).outputs["energy"])
        e_got, _, _ = _eval_lowered_program(
            traced, pos, rcut, dtype=np.dtype(np.float32)
        )
        assert e_got == pytest.approx(e_ref, rel=1e-4, abs=1e-4)

    def test_diff_cast_to_f64_without_collapse(self) -> None:
        """Cover float32 pos with float64 diff_node (non-collapse cast back to float32)."""
        n_atoms = 6
        rcut = 3.5
        rng = np.random.default_rng(99)
        pos = rng.uniform(0.0, 4.0, size=(n_atoms, 3)).astype(np.float32)

        i_idx, j_idx, _, d_idx = _make_pair_spaces(n_atoms)
        pair3 = (i_idx, j_idx, d_idx)
        pair2 = (i_idx, j_idx)
        pos_nd = input_tensor(
            "pos",
            TensorSpec(
                (i_idx, d_idx), dtype="float32", role="parameter", differentiable=True
            ),
        )
        raw_diff = add(
            broadcast(pos_nd, pair3, axes=(1, 2)),
            broadcast(pos_nd, pair3, axes=(0, 2)),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        # Wrap with periodic floor in float64 so diff_node has dtype float64 != pos float32
        diff64 = tensor_ir.cast(raw_diff, "float64")
        box64 = _bcast_scalar(10.0, pair3, dtype="float64")
        diff_mic = add(
            diff64,
            multiply(box64, tensor_ir.round_nearest(tensor_ir.divide(diff64, box64))),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        r2 = reduce_sum(multiply(diff_mic, diff_mic), axes=(2,))
        valid = tensor_ir.logical_and(
            tensor_ir.compare(
                "greater", r2, _bcast_scalar(1e-10, pair2, dtype="float64")
            ),
            tensor_ir.compare(
                "less", r2, _bcast_scalar(rcut * rcut, pair2, dtype="float64")
            ),
        )
        e_ij = tensor_ir.where(
            valid,
            tensor_ir.exp(add(r2, coefficients=(Fraction(-1, 1),))),
            _bcast_scalar(0.0, pair2, dtype="float64"),
        )
        prog = Program({"energy": reduce_sum(e_ij, axes=(0, 1))})

        _, _, col_idx, _ = build_spatial_cell_list_csr(pos, rcut, box=10.0)
        traced, _, match = lower_all_pairs_o_n2_to_o_n(
            prog, trace_n_atoms=n_atoms, trace_n_edges=int(col_idx.size)
        )
        assert match.is_periodic is True
        e_ref = float(execute(prog, {"pos": pos}).outputs["energy"])
        e_got, _, _ = _eval_lowered_program(
            traced, pos, rcut, box=10.0, dtype=np.dtype(np.float32)
        )
        assert e_got == pytest.approx(e_ref, rel=1e-4, abs=1e-4)

    @pytest.mark.parametrize(
        "mask_kind", ["float_one_minus_eye", "bool_not_eye", "float_nonzero_diag"]
    )
    def test_off_diagonal_uniform_static_mask_simplification(
        self, mask_kind: str
    ) -> None:
        """Verify jax_md-style ``1 - eye(N)`` / ``~eye(N)`` self-interaction masks simplify on E."""
        n_atoms = 6
        rcut = 3.5
        rng = np.random.default_rng(7)
        pos = rng.uniform(0.0, 3.0, size=(n_atoms, 3)).astype(np.float64)

        i_idx, j_idx, _, d_idx = _make_pair_spaces(n_atoms)
        pair3 = (i_idx, j_idx, d_idx)
        pair2 = (i_idx, j_idx)
        pos_nd = input_tensor(
            "pos",
            TensorSpec(
                (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        diff = add(
            broadcast(pos_nd, pair3, axes=(1, 2)),
            broadcast(pos_nd, pair3, axes=(0, 2)),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        r2 = reduce_sum(multiply(diff, diff), axes=(2,))
        rc2 = _bcast_scalar(rcut * rcut, pair2, dtype="float64")
        cut_mask = tensor_ir.compare("less", r2, rc2)
        eps_mask = tensor_ir.compare("greater", r2, _bcast_scalar(1e-10, pair2))
        # Note: kernel is non-zero at r == 0 (exp(0) == 1.0), relying strictly on
        # the explicit off-diagonal mask to zero i == j (except float_nonzero_diag)!
        u = tensor_ir.exp(add(r2, coefficients=(Fraction(-1, 2),)))

        if mask_kind == "float_one_minus_eye":
            mask_in = input_tensor(
                "diag_mask",
                TensorSpec(pair2, dtype="float64", role="input", differentiable=False),
            )
            wfeeds = {"diag_mask": 1.0 - np.eye(n_atoms, dtype=np.float64)}
            e_ij = multiply(
                tensor_ir.where(cut_mask, u, _bcast_scalar(0.0, pair2)),
                mask_in,
            )
        elif mask_kind == "bool_not_eye":
            mask_in = input_tensor(
                "diag_mask",
                TensorSpec(pair2, dtype="bool", role="input", differentiable=False),
            )
            wfeeds = {"diag_mask": ~np.eye(n_atoms, dtype=bool)}
            e_ij = tensor_ir.where(
                tensor_ir.logical_and(mask_in, cut_mask),
                u,
                _bcast_scalar(0.0, pair2),
            )
        else:
            # Off-diagonal uniform (2.0) with non-zero diagonal (5.0): simplifies to 2.0 on E
            # while requiring explicit eps_mask for r == 0 finite-support verification.
            mask_in = input_tensor(
                "diag_mask",
                TensorSpec(pair2, dtype="float64", role="input", differentiable=False),
            )
            wfeeds = {
                "diag_mask": np.full((n_atoms, n_atoms), 2.0)
                + 3.0 * np.eye(n_atoms, dtype=np.float64)
            }
            e_ij = multiply(
                tensor_ir.where(
                    tensor_ir.logical_and(eps_mask, cut_mask),
                    u,
                    _bcast_scalar(0.0, pair2),
                ),
                mask_in,
            )

        prog = Program(
            {"energy": multiply(_scalar_const(0.5), reduce_sum(e_ij, axes=(0, 1)))}
        )
        _, _, col_idx, _ = build_spatial_cell_list_csr(pos, rcut)
        traced, _, _ = lower_all_pairs_o_n2_to_o_n(
            prog,
            weight_feeds=wfeeds,
            trace_n_atoms=n_atoms,
            trace_n_edges=int(col_idx.size),
        )
        e_ref = float(execute(prog, {**wfeeds, "pos": pos}).outputs["energy"])
        e_got, _, _ = _eval_lowered_program(traced, pos, rcut)
        assert e_got == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    @pytest.mark.parametrize("trace_n_edges", [1, 2])
    def test_small_trace_edge_count_probe(self, trace_n_edges: int) -> None:
        prog, wfeeds = _make_morse_all_pairs_program(n_atoms=4, rcut=3.0)
        traced, _, _ = lower_all_pairs_o_n2_to_o_n(
            prog, weight_feeds=wfeeds, trace_n_atoms=4, trace_n_edges=trace_n_edges
        )
        assert "energy" in traced.program.outputs

    def test_lowering_error_and_probe_rejection_paths(self) -> None:
        i_idx, j_idx, _, d_idx = _make_pair_spaces(4)
        pair3 = (i_idx, j_idx, d_idx)
        pair2 = (i_idx, j_idx)
        pos_nd = input_tensor(
            "pos",
            TensorSpec(
                (i_idx, d_idx), dtype="float64", role="parameter", differentiable=True
            ),
        )
        diff = add(
            broadcast(pos_nd, pair3, axes=(1, 2)),
            broadcast(pos_nd, pair3, axes=(0, 2)),
            coefficients=(Fraction(1, 1), Fraction(-1, 1)),
        )
        r2 = reduce_sum(multiply(diff, diff), axes=(2,))
        cut_mask = tensor_ir.compare("less", r2, _bcast_scalar(9.0, pair2))
        eps_mask = tensor_ir.compare("greater", r2, _bcast_scalar(1e-10, pair2))

        # 1) Unmatched program raises ValueError
        unmatched = Program({"energy": reduce_sum(pos_nd, axes=(0, 1))})
        with pytest.raises(ValueError, match="Could not detect"):
            lower_all_pairs_o_n2_to_o_n(unmatched)

        # 2) Non-uniform static (N, N) weight tensor raises ValueError
        non_unif = input_tensor(
            "w_mat",
            TensorSpec(pair2, dtype="float64", role="input", differentiable=False),
        )
        e_non_unif = multiply(
            tensor_ir.where(
                tensor_ir.logical_and(eps_mask, cut_mask),
                r2,
                _bcast_scalar(0.0, pair2),
            ),
            non_unif,
        )
        prog_non_unif = Program({"energy": reduce_sum(e_non_unif, axes=(0, 1))})
        with pytest.raises(ValueError, match="Unsupported non-uniform static"):
            lower_all_pairs_o_n2_to_o_n(
                prog_non_unif,
                weight_feeds={"w_mat": np.arange(16, dtype=np.float64).reshape(4, 4)},
            )

        # 3) Finite-support probe fails when kernel is non-zero at r == 0
        e_nonzero_r0 = tensor_ir.where(
            cut_mask,
            tensor_ir.exp(add(r2, coefficients=(Fraction(-1, 1),))),
            _bcast_scalar(0.0, pair2),
        )
        prog_r0 = Program({"energy": reduce_sum(e_nonzero_r0, axes=(0, 1))})
        with pytest.raises(ValueError, match="failed finite-support verification"):
            lower_all_pairs_o_n2_to_o_n(prog_r0)

        # 4) Finite-support probe fails when else-branch is non-zero for r > rcut
        e_nonzero_tail = tensor_ir.where(
            tensor_ir.logical_and(eps_mask, cut_mask),
            r2,
            _bcast_scalar(0.25, pair2),
        )
        prog_tail = Program({"energy": reduce_sum(e_nonzero_tail, axes=(0, 1))})
        with pytest.raises(ValueError, match="failed finite-support verification"):
            lower_all_pairs_o_n2_to_o_n(prog_tail)
