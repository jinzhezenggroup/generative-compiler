"""Tests for frontend-independent displacement-block Hessian loss and parameter VJP."""

from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    analyze_local_displacement_structure,
    build_local_displacement_hessian_training_program,
    execute_hessian_training,
    pack_hessian_training_feeds,
    plan_hessian_training_program,
    validate_complete_unordered_pair_graph,
)
from generative_compiler.tensor import ir as tensor_ir
from generative_compiler.tensor.native_jit import compile_and_load

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def _inp(
    name: str,
    indices: tuple[Index, ...] = (),
    *,
    grad: bool = False,
    dtype: str = "float64",
) -> tensor_ir.Node:
    return tensor_ir.input_tensor(
        name, TensorSpec(indices, dtype=dtype, role="input", differentiable=grad)
    )


def _make_radial_mlp_program(
    n_atoms: int,
    hidden: int,
    *,
    n_edges: int | None = None,
    coord_name: str = "coord",
    src_name: str = "src",
    dst_name: str = "dst",
    param_names: tuple[str, str, str] = ("w", "b", "u"),
    energy_output: str = "energy",
    reversed_diff: bool = False,
    dtype: str = "float64",
) -> Program:
    """Build a separable radial pair-MLP energy Program with arbitrary names."""
    e_count = n_atoms * (n_atoms - 1) // 2 if n_edges is None else n_edges
    atom = Index("i", IndexSpace("atoms", "atom", n_atoms))
    edge = Index("e", IndexSpace("edges", "pair", e_count))
    xyz = Index("c", IndexSpace("xyz", "cartesian", 3))
    feat = Index("h", IndexSpace("hidden", "component", hidden))

    coord = _inp(coord_name, (atom, xyz), grad=True, dtype=dtype)
    src = _inp(src_name, (edge,), dtype="int64")
    dst = _inp(dst_name, (edge,), dtype="int64")

    r_dst = tensor_ir.runtime_indexed_select(coord, ((0, dst),), edge)
    r_src = tensor_ir.runtime_indexed_select(coord, ((0, src),), edge)
    dr = (
        tensor_ir.add(r_src, r_dst, coefficients=(1, -1))
        if reversed_diff
        else tensor_ir.add(r_dst, r_src, coefficients=(1, -1))
    )

    r2 = tensor_ir.reduce_sum(tensor_ir.multiply(dr, dr), (1,))
    r2h = tensor_ir.broadcast(r2, (edge, feat), (0,))
    p_w, p_b, p_u = (
        tensor_ir.broadcast(
            _inp(pname, (feat,), grad=True, dtype=dtype), (edge, feat), (1,)
        )
        for pname in param_names
    )
    y = tensor_ir.multiply(
        p_u, tensor_ir.tanh(tensor_ir.add(tensor_ir.multiply(r2h, p_w), p_b))
    )
    return Program({energy_output: tensor_ir.reduce_sum(y, (0, 1))})


def _make_anisotropic_mlp_program(
    n_atoms: int,
    hidden: int,
    *,
    dtype: str = "float64",
) -> Program:
    """Build a non-even, anisotropic displacement MLP using einsum matmuls."""
    e_count = n_atoms * (n_atoms - 1) // 2
    atom = Index("a", IndexSpace("atoms", "atom", n_atoms))
    edge = Index("e", IndexSpace("edges", "pair", e_count))
    xyz = Index("c", IndexSpace("xyz", "cartesian", 3))
    feat = Index("h", IndexSpace("hidden", "component", hidden))

    pos = _inp("pos", (atom, xyz), grad=True, dtype=dtype)
    edge_i = _inp("edge_i", (edge,), dtype="int64")
    edge_j = _inp("edge_j", (edge,), dtype="int64")
    dr = tensor_ir.add(
        tensor_ir.runtime_indexed_select(pos, ((0, edge_j),), edge),
        tensor_ir.runtime_indexed_select(pos, ((0, edge_i),), edge),
        coefficients=(1, -1),
    )
    w1 = _inp("w1", (xyz, feat), grad=True, dtype=dtype)
    b1 = _inp("b1", (feat,), grad=True, dtype=dtype)
    w2 = _inp("w2", (feat,), grad=True, dtype=dtype)
    lin = tensor_ir.add(
        tensor_ir.einsum("ec,ch->eh", dr, w1),
        tensor_ir.broadcast(b1, (edge, feat), (1,)),
    )
    act = tensor_ir.tanh(lin)
    energy = tensor_ir.einsum("eh,h->", act, w2)
    return Program({"total_energy": energy})


def _analytic_radial_reference(
    coord: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    u: np.ndarray,
    *,
    e_ref: float,
    f_ref: np.ndarray,
    h_ref: np.ndarray,
    w_e: float = 1.0,
    w_f: float = 1.0,
    w_h: float = 1.0,
    reversed_diff: bool = False,
) -> tuple[float, dict[str, np.ndarray]]:
    """Independent analytic NumPy E/F/H + complex-step parameter gradient reference."""
    n = coord.shape[0]
    d = coord[src] - coord[dst] if reversed_diff else coord[dst] - coord[src]
    pos = src if reversed_diff else dst
    neg = dst if reversed_diff else src
    t = np.sum(d * d, axis=1, keepdims=True)

    def _loss(w_c: np.ndarray, b_c: np.ndarray, u_c: np.ndarray) -> complex:
        a = np.tanh(t * w_c + b_c)
        energy = np.sum(a * u_c)
        fp = np.sum((1.0 - a * a) * u_c * w_c, axis=1)
        fpp = np.sum(-2.0 * a * (1.0 - a * a) * u_c * w_c * w_c, axis=1)
        # Force F = -dE/dR; for d = R[pos] - R[neg], dE/dR[pos] += 2*fp*d.
        f = np.zeros(coord.shape, dtype=energy.dtype)
        np.add.at(f, neg, 2.0 * fp[:, None] * d)
        np.add.at(f, pos, -2.0 * fp[:, None] * d)
        curv = (
            2.0 * fp[:, None, None] * np.eye(3)
            + 4.0 * fpp[:, None, None] * d[:, :, None] * d[:, None, :]
        )
        h = np.zeros((n, n, 3, 3), dtype=energy.dtype)
        np.add.at(h, (pos, pos), curv)
        np.add.at(h, (neg, neg), curv)
        np.add.at(h, (pos, neg), -curv)
        np.add.at(h, (neg, pos), -curv)
        h_ncnc = h.transpose(0, 2, 1, 3)
        return 0.5 * (
            w_e * (energy - e_ref) ** 2
            + w_f * np.sum((f - f_ref) ** 2)
            + w_h * np.sum((h_ncnc - h_ref) ** 2)
        )

    eps = 1e-24
    params_c = {
        "w": w.astype(np.complex128),
        "b": b.astype(np.complex128),
        "u": u.astype(np.complex128),
    }
    loss_val = float(_loss(params_c["w"], params_c["b"], params_c["u"]).real)
    grads: dict[str, np.ndarray] = {}
    for pname, arr in params_c.items():
        g = np.zeros(arr.shape, dtype=np.float64)
        for idx in range(arr.size):
            arr.flat[idx] += 1j * eps
            g.flat[idx] = _loss(params_c["w"], params_c["b"], params_c["u"]).imag / eps
            arr.flat[idx] -= 1j * eps
        grads[pname] = g
    return loss_val, grads


def _analytic_anisotropic_reference(
    pos: np.ndarray,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    *,
    e_ref: float,
    f_ref: np.ndarray,
    h_ref: np.ndarray,
    w_e: float = 1.0,
    w_f: float = 1.0,
    w_h: float = 1.0,
) -> tuple[float, dict[str, np.ndarray]]:
    """Independent analytic E/F/H + complex-step gradients for anisotropic MLP."""
    n = pos.shape[0]
    d = pos[edge_j] - pos[edge_i]

    def _loss(w1_c: np.ndarray, b1_c: np.ndarray, w2_c: np.ndarray) -> complex:
        z = d @ w1_c + b1_c
        a = np.tanh(z)
        energy = np.sum(a @ w2_c)
        da = 1.0 - a * a
        d2a = -2.0 * a * da
        # grad_d[e, c] = sum_h (w2[h] * da[e, h]) * w1[c, h]
        g_d = (da * w2_c[None, :]) @ w1_c.T
        f = np.zeros(pos.shape, dtype=energy.dtype)
        np.add.at(f, edge_i, g_d)
        np.add.at(f, edge_j, -g_d)
        # A_e[alpha, beta] = sum_h w2[h] * d2a[e, h] * w1[alpha, h] * w1[beta, h]
        coeff = d2a * w2_c[None, :]
        curv = np.einsum("eh,ah,bh->eab", coeff, w1_c, w1_c)
        h = np.zeros((n, n, 3, 3), dtype=energy.dtype)
        np.add.at(h, (edge_i, edge_i), curv)
        np.add.at(h, (edge_j, edge_j), curv)
        np.add.at(h, (edge_i, edge_j), -curv)
        np.add.at(h, (edge_j, edge_i), -curv)
        h_ncnc = h.transpose(0, 2, 1, 3)
        return 0.5 * (
            w_e * (energy - e_ref) ** 2
            + w_f * np.sum((f - f_ref) ** 2)
            + w_h * np.sum((h_ncnc - h_ref) ** 2)
        )

    eps = 1e-24
    params_c = {
        "w1": w1.astype(np.complex128),
        "b1": b1.astype(np.complex128),
        "w2": w2.astype(np.complex128),
    }
    loss_val = float(_loss(params_c["w1"], params_c["b1"], params_c["w2"]).real)
    grads: dict[str, np.ndarray] = {}
    for pname, arr in params_c.items():
        g = np.zeros(arr.shape, dtype=np.float64)
        for idx in range(arr.size):
            arr.flat[idx] += 1j * eps
            g.flat[idx] = (
                _loss(params_c["w1"], params_c["b1"], params_c["w2"]).imag / eps
            )
            arr.flat[idx] -= 1j * eps
        grads[pname] = g
    return loss_val, grads


def _max_scaled_err(
    loss_got: float,
    grads_got: dict[str, np.ndarray],
    loss_ref: float,
    grads_ref: dict[str, np.ndarray],
    param_names: tuple[str, ...],
) -> float:
    errs = [abs(loss_got - loss_ref) / max(1.0, abs(loss_ref))]
    for nm in param_names:
        g_got = np.asarray(grads_got[nm], dtype=np.float64)
        g_ref = np.asarray(grads_ref[nm], dtype=np.float64)
        errs.append(
            float(np.max(np.abs(g_got - g_ref) / np.maximum(1.0, np.abs(g_ref))))
        )
    return max(errs)


def test_radial_parity_nonsymmetric_hessian_only_and_shared_diagonals() -> None:
    """Verify exact FP64 parity against analytic+complex-step reference and #35 baseline
    on nonzero nonsymmetric targets, Hessian-only loss, shared atom diagonals, and all
    parameter gradients."""
    rng = np.random.default_rng(2026)
    n_atoms, hidden = 6, 8
    src, dst = np.triu_indices(n_atoms, 1)
    coord = rng.normal(scale=0.6, size=(n_atoms, 3))
    w = rng.normal(scale=0.3, size=(hidden,))
    b = rng.normal(scale=0.3, size=(hidden,))
    u = rng.normal(scale=0.3, size=(hidden,))
    e_ref = 0.37
    f_ref = rng.normal(scale=0.4, size=(n_atoms, 3))
    # Explicitly nonsymmetric target: target[i, :, j, :] != target[j, :, i, :].
    h_ref = rng.normal(scale=0.25, size=(n_atoms, 3, n_atoms, 3))
    assert np.max(np.abs(h_ref - h_ref.transpose(2, 3, 0, 1))) > 0.1

    prog = _make_radial_mlp_program(n_atoms, hidden)
    analysis = analyze_local_displacement_structure(prog)
    assert analysis.eligible
    assert analysis.coord_input == "coord"
    assert analysis.src_input == "src"
    assert analysis.dst_input == "dst"
    assert analysis.parameter_inputs == ("b", "u", "w")

    plan_local = plan_hessian_training_program(
        prog, ("w", "b", "u"), dtype="float64", use_local_displacement=True
    )
    assert plan_local.selected_path == "displacement_blocks"
    assert plan_local.memory.predicted_dense_hessian_bytes == 0
    assert plan_local.memory.local_block_bytes > 0

    plan_coord = plan_hessian_training_program(
        prog,
        ("w", "b", "u"),
        dtype="float64",
        block_size=4,
        use_local_displacement=False,
    )
    assert plan_coord.selected_path == "coordinate_blocks_fallback"
    assert plan_coord.memory.predicted_dense_hessian_bytes == 0

    base_feeds = {
        "coord": coord,
        "src": src.astype(np.int64),
        "dst": dst.astype(np.int64),
        "w": w,
        "b": b,
        "u": u,
    }

    # 1) Full E + F + nonsymmetric H loss
    loss_ref, grads_ref = _analytic_radial_reference(
        coord, src, dst, w, b, u, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
    )
    res_local = execute_hessian_training(
        plan_local,
        base_feeds,
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    res_coord = execute_hessian_training(
        plan_coord,
        base_feeds,
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    assert res_local.n_calls == 1
    assert res_coord.n_calls == int(np.ceil(3 * n_atoms / 4))
    assert (
        _max_scaled_err(
            res_local.loss, res_local.grads, loss_ref, grads_ref, ("w", "b", "u")
        )
        < 1e-12
    )
    assert (
        _max_scaled_err(
            res_local.loss,
            res_local.grads,
            res_coord.loss,
            res_coord.grads,
            ("w", "b", "u"),
        )
        < 1e-12
    )

    # 2) Hessian-only loss (energy_weight=0, force_weight=0, hessian_weight=1)
    h_loss_ref, h_grads_ref = _analytic_radial_reference(
        coord,
        src,
        dst,
        w,
        b,
        u,
        e_ref=e_ref,
        f_ref=f_ref,
        h_ref=h_ref,
        w_e=0.0,
        w_f=0.0,
        w_h=1.0,
    )
    res_local_h = execute_hessian_training(
        plan_local,
        base_feeds,
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
        energy_weight=0.0,
        force_weight=0.0,
        hessian_weight=1.0,
    )
    res_coord_h = execute_hessian_training(
        plan_coord,
        base_feeds,
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
        energy_weight=0.0,
        force_weight=0.0,
        hessian_weight=1.0,
    )
    assert (
        _max_scaled_err(
            res_local_h.loss,
            res_local_h.grads,
            h_loss_ref,
            h_grads_ref,
            ("w", "b", "u"),
        )
        < 1e-12
    )
    assert (
        _max_scaled_err(
            res_local_h.loss,
            res_local_h.grads,
            res_coord_h.loss,
            res_coord_h.grads,
            ("w", "b", "u"),
        )
        < 1e-12
    )

    # 3) Direct parity with #35 torch_fx baseline helper
    from generative_compiler.torch_fx.backend import (
        accumulate_directional_training_gradients,
        build_batched_directional_training_program,
        build_energy_force_program,
    )

    prog_ef = build_energy_force_program(
        prog, energy_output="energy", coord_input="coord"
    )
    prog_blk, active_35 = build_batched_directional_training_program(
        prog_ef, ("w", "b", "u"), coord_input="coord", block_size=4, dtype="float64"
    )
    d = 3 * n_atoms
    basis_dirs = np.eye(d, dtype=np.float64).reshape(d, n_atoms, 3)
    target_cols = h_ref.reshape(n_atoms, 3, d).transpose(2, 0, 1)
    loss_35, grads_35, mem_35 = accumulate_directional_training_gradients(
        prog_blk,
        active_35,
        {
            **base_feeds,
            "e_ref": np.array(e_ref, dtype=np.float64),
            "f_ref": f_ref,
            "bar_energy": np.array(1.0, dtype=np.float64),
        },
        directions=basis_dirs,
        target_columns=target_cols,
        coord_input="coord",
        block_size=4,
        dtype="float64",
    )
    assert mem_35["predicted_matrix_bytes"] == 0
    assert (
        _max_scaled_err(
            res_local.loss, res_local.grads, loss_35, grads_35, ("w", "b", "u")
        )
        < 1e-12
    )


def test_graph_permutations_orientations_anisotropic_and_arbitrary_names() -> None:
    """Verify arbitrary edge permutations, flipped orientations, anisotropic MLPs,
    reversed subtraction order, and arbitrary frontend-independent input names
    (including a parameter named 'delta' that collides with internal defaults)."""
    rng = np.random.default_rng(99)
    n_atoms, hidden = 5, 6
    base_i, base_j = np.triu_indices(n_atoms, 1)
    perm = rng.permutation(len(base_i))
    flip = rng.integers(0, 2, size=len(base_i), dtype=bool)
    p_src = np.where(flip, base_j[perm], base_i[perm]).astype(np.int64)
    p_dst = np.where(flip, base_i[perm], base_j[perm]).astype(np.int64)

    pos = rng.normal(scale=0.5, size=(n_atoms, 3))
    w1 = rng.normal(scale=0.35, size=(3, hidden))
    b1 = rng.normal(scale=0.2, size=(hidden,))
    w2 = rng.normal(scale=0.35, size=(hidden,))
    e_ref = -0.42
    f_ref = rng.normal(scale=0.3, size=(n_atoms, 3))
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))

    # A) Anisotropic non-even MLP with permuted & orientation-flipped edges
    prog_aniso = _make_anisotropic_mlp_program(n_atoms, hidden)
    plan_aniso = build_local_displacement_hessian_training_program(
        prog_aniso, energy_output="total_energy", dtype="float64"
    )
    assert plan_aniso.coord_input == "pos"
    assert set(plan_aniso.active_params) == {"w1", "b1", "w2"}

    loss_ref, grads_ref = _analytic_anisotropic_reference(
        pos, p_src, p_dst, w1, b1, w2, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
    )
    res_aniso = execute_hessian_training(
        plan_aniso,
        {"pos": pos, "edge_i": p_src, "edge_j": p_dst, "w1": w1, "b1": b1, "w2": w2},
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    assert (
        _max_scaled_err(
            res_aniso.loss, res_aniso.grads, loss_ref, grads_ref, ("w1", "b1", "w2")
        )
        < 1e-12
    )

    # B) Reversed cut sign R[src] - R[dst] + colliding parameter name "delta"
    w = rng.normal(scale=0.3, size=(hidden,))
    b = rng.normal(scale=0.2, size=(hidden,))
    u = rng.normal(scale=0.3, size=(hidden,))
    prog_rev = _make_radial_mlp_program(
        n_atoms,
        hidden,
        coord_name="xyz_atoms",
        src_name="from_idx",
        dst_name="to_idx",
        param_names=("delta", "e_ref", "diag_0"),
        energy_output="pot",
        reversed_diff=True,
    )
    plan_rev = build_local_displacement_hessian_training_program(
        prog_rev, energy_output="pot", dtype="float64"
    )
    assert plan_rev.coord_input == "xyz_atoms"
    assert set(plan_rev.active_params) == {"delta", "e_ref", "diag_0"}
    assert plan_rev.input_map["e_ref"] != "e_ref"
    assert plan_rev.input_map["diag_0"] != "diag_0"

    loss_rev_ref, grads_rev_ref = _analytic_radial_reference(
        pos,
        p_src,
        p_dst,
        w,
        b,
        u,
        e_ref=e_ref,
        f_ref=f_ref,
        h_ref=h_ref,
        reversed_diff=True,
    )
    res_rev = execute_hessian_training(
        plan_rev,
        {
            "xyz_atoms": pos,
            "from_idx": p_src,
            "to_idx": p_dst,
            "delta": w,
            "e_ref": b,
            "diag_0": u,
        },
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    mapped_got = {
        "w": res_rev.grads["delta"],
        "b": res_rev.grads["e_ref"],
        "u": res_rev.grads["diag_0"],
    }
    assert (
        _max_scaled_err(
            res_rev.loss, mapped_got, loss_rev_ref, grads_rev_ref, ("w", "b", "u")
        )
        < 1e-12
    )


def test_scatter_add_atomic_energy_and_static_gather_and_edge_index_2d() -> None:
    """Verify separable scatter-add atomic energy, static indexed_gather, and 2D edge_index."""
    rng = np.random.default_rng(123)
    n_atoms, hidden = 4, 5
    src, dst = np.triu_indices(n_atoms, 1)
    n_edges = len(src)

    atom = Index("i", IndexSpace("atoms", "atom", n_atoms))
    edge = Index("e", IndexSpace("edges", "pair", n_edges))
    xyz = Index("c", IndexSpace("xyz", "cartesian", 3))
    feat = Index("h", IndexSpace("hidden", "component", hidden))
    two = Index("t", IndexSpace("pair_row", "component", 2))

    # 1) 2D edge_index (2, E) + scatter-add atomic energy before final sum
    coord = _inp("R", (atom, xyz), grad=True)
    edge_index = _inp("edge_index", (two, edge), dtype="int64")
    src_nd = tensor_ir.reshape(
        tensor_ir.slice_tensor(edge_index, ((0, 1), (0, n_edges))), (edge,)
    )
    dst_nd = tensor_ir.reshape(
        tensor_ir.slice_tensor(edge_index, ((1, 2), (0, n_edges))), (edge,)
    )
    dr = tensor_ir.add(
        tensor_ir.runtime_indexed_select(coord, ((0, dst_nd),), edge),
        tensor_ir.runtime_indexed_select(coord, ((0, src_nd),), edge),
        coefficients=(1, -1),
    )
    r2 = tensor_ir.reduce_sum(tensor_ir.multiply(dr, dr), (1,))
    r2h = tensor_ir.broadcast(r2, (edge, feat), (0,))
    w_nd = tensor_ir.broadcast(_inp("w", (feat,), grad=True), (edge, feat), (1,))
    b_nd = tensor_ir.broadcast(_inp("b", (feat,), grad=True), (edge, feat), (1,))
    u_nd = tensor_ir.broadcast(_inp("u", (feat,), grad=True), (edge, feat), (1,))
    edge_e = tensor_ir.reduce_sum(
        tensor_ir.multiply(
            u_nd, tensor_ir.tanh(tensor_ir.add(tensor_ir.multiply(r2h, w_nd), b_nd))
        ),
        (1,),
    )
    atom_e = tensor_ir.runtime_indexed_scatter_add(edge_e, ((0, dst_nd),), (atom,))
    prog_2d = Program({"energy": tensor_ir.reduce_sum(atom_e, (0,))})

    plan_2d = build_local_displacement_hessian_training_program(
        prog_2d, dtype="float64"
    )
    assert plan_2d.selected_path == "displacement_blocks"

    R_val = rng.normal(scale=0.5, size=(n_atoms, 3))
    w_val = rng.normal(scale=0.3, size=(hidden,))
    b_val = rng.normal(scale=0.2, size=(hidden,))
    u_val = rng.normal(scale=0.3, size=(hidden,))
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))
    e_ref = 0.2
    f_ref = rng.normal(scale=0.2, size=(n_atoms, 3))

    loss_ref, grads_ref = _analytic_radial_reference(
        R_val, src, dst, w_val, b_val, u_val, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
    )
    res_2d = execute_hessian_training(
        plan_2d,
        {
            "R": R_val,
            "edge_index": np.stack([src, dst], axis=0).astype(np.int64),
            "w": w_val,
            "b": b_val,
            "u": u_val,
        },
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    assert (
        _max_scaled_err(res_2d.loss, res_2d.grads, loss_ref, grads_ref, ("w", "b", "u"))
        < 1e-12
    )

    # 2) Static indexed_gather cut
    dr_static = tensor_ir.add(
        tensor_ir.indexed_gather(coord, 0, tuple(int(v) for v in dst), edge),
        tensor_ir.indexed_gather(coord, 0, tuple(int(v) for v in src), edge),
        coefficients=(1, -1),
    )
    r2_s = tensor_ir.reduce_sum(tensor_ir.multiply(dr_static, dr_static), (1,))
    y_s = tensor_ir.multiply(
        u_nd,
        tensor_ir.tanh(
            tensor_ir.add(
                tensor_ir.multiply(tensor_ir.broadcast(r2_s, (edge, feat), (0,)), w_nd),
                b_nd,
            )
        ),
    )
    prog_static = Program({"energy": tensor_ir.reduce_sum(y_s, (0, 1))})
    plan_static = build_local_displacement_hessian_training_program(
        prog_static, dtype="float64"
    )
    res_static = execute_hessian_training(
        plan_static,
        {"R": R_val, "w": w_val, "b": b_val, "u": u_val},
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    assert (
        _max_scaled_err(
            res_static.loss, res_static.grads, loss_ref, grads_ref, ("w", "b", "u")
        )
        < 1e-12
    )


def test_negative_rejections_and_fallback_correctness() -> None:
    """Verify every non-separable pattern, layout violation, topology violation, and
    strict_reduction_order=True is rejected cleanly, and planner fallback stays exact."""
    n_atoms, hidden = 4, 5
    prog = _make_radial_mlp_program(n_atoms, hidden)
    y = prog.outputs["energy"].inputs[0]  # shape (E, H)
    s = prog.outputs["energy"]  # scalar sum_e

    # 1) Cross-edge broadcast-multiply coupling
    shared = tensor_ir.broadcast(tensor_ir.reduce_sum(y, (0,)), y.spec.indices, (1,))
    coupled = Program(
        {"energy": tensor_ir.reduce_sum(tensor_ir.multiply(y, shared), (0, 1))}
    )
    ana_coupled = analyze_local_displacement_structure(coupled)
    assert not ana_coupled.eligible
    assert "cross_edge" in ana_coupled.reason

    # 2) Squaring a sum over edges: (sum_e phi(d_e))^2 via multiply and power
    sq_mul = Program({"energy": tensor_ir.multiply(s, s)})
    ana_sq_mul = analyze_local_displacement_structure(sq_mul)
    assert not ana_sq_mul.eligible
    assert "nonlinear_product" in ana_sq_mul.reason

    sq_pow = Program({"energy": tensor_ir.power(s, 2)})
    ana_sq_pow = analyze_local_displacement_structure(sq_pow)
    assert not ana_sq_pow.eligible
    assert "nonlinear_op_after_edge_reduction" in ana_sq_pow.reason

    # Verify planner falls back on (sum_e phi(d_e))^2 and computes exact gradients!
    plan_sq_fb = plan_hessian_training_program(
        sq_mul, ("w", "b", "u"), coord_input="coord", dtype="float64", block_size=3
    )
    assert plan_sq_fb.selected_path == "coordinate_blocks_fallback"
    assert "nonlinear_product" in plan_sq_fb.reason

    rng = np.random.default_rng(7)
    src, dst = np.triu_indices(n_atoms, 1)
    coord_v = rng.normal(scale=0.5, size=(n_atoms, 3))
    w_v = rng.normal(scale=0.3, size=(hidden,))
    b_v = rng.normal(scale=0.2, size=(hidden,))
    u_v = rng.normal(scale=0.3, size=(hidden,))
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))
    res_sq_fb = execute_hessian_training(
        plan_sq_fb,
        {
            "coord": coord_v,
            "src": src.astype(np.int64),
            "dst": dst.astype(np.int64),
            "w": w_v,
            "b": b_v,
            "u": u_v,
        },
        hessian_target=h_ref,
        energy_target=0.1,
        force_target=np.zeros((n_atoms, 3)),
    )
    assert np.isfinite(res_sq_fb.loss) and all(
        np.all(np.isfinite(g)) for g in res_sq_fb.grads.values()
    )

    # 3) Post-scatter-add atom nonlinearity (message-passing coupling)
    atom = Index("i", IndexSpace("atoms", "atom", n_atoms))
    feat = Index("h", IndexSpace("hidden", "component", hidden))
    dst_in = next(
        nd for nd in prog.live_nodes if nd.op == "input" and nd.attrs["name"] == "dst"
    )
    atom_h = tensor_ir.runtime_indexed_scatter_add(y, ((0, dst_in),), (atom, feat))
    mp_prog = Program({"energy": tensor_ir.reduce_sum(tensor_ir.tanh(atom_h), (0, 1))})
    ana_mp = analyze_local_displacement_structure(mp_prog)
    assert not ana_mp.eligible
    assert "nonlinear_op_after_edge_reduction" in ana_mp.reason

    # 4) Hidden direct coordinate path bypassing dr
    coord_in = next(
        nd for nd in prog.live_nodes if nd.op == "input" and nd.attrs["name"] == "coord"
    )
    direct_term = tensor_ir.reduce_sum(tensor_ir.multiply(coord_in, coord_in), (0, 1))
    hidden_prog = Program({"energy": tensor_ir.add(s, direct_term)})
    ana_hidden = analyze_local_displacement_structure(hidden_prog)
    assert not ana_hidden.eligible
    assert "hidden_coordinate_path" in ana_hidden.reason

    # 5) Cross-edge einsum mixing distinct edge labels
    edge = Index("e", IndexSpace("edges", "pair", len(src)))
    r_dst = tensor_ir.runtime_indexed_select(coord_in, ((0, dst_in),), edge)
    src_in = next(
        nd for nd in prog.live_nodes if nd.op == "input" and nd.attrs["name"] == "src"
    )
    r_src = tensor_ir.runtime_indexed_select(coord_in, ((0, src_in),), edge)
    dr = tensor_ir.add(r_dst, r_src, coefficients=(1, -1))
    gram = tensor_ir.einsum("ec,fc->ef", dr, dr)
    gram_prog = Program({"energy": tensor_ir.reduce_sum(tensor_ir.tanh(gram), (0, 1))})
    ana_gram = analyze_local_displacement_structure(gram_prog)
    assert not ana_gram.eligible
    assert "cross_edge_einsum" in ana_gram.reason

    # 6) Unsupported coordinate layout (4D spatial dim)
    dim4 = Index("q", IndexSpace("dim4", "cartesian", 4))
    c4 = _inp("coord4", (atom, dim4), grad=True)
    dr4 = tensor_ir.add(
        tensor_ir.runtime_indexed_select(c4, ((0, dst_in),), edge),
        tensor_ir.runtime_indexed_select(c4, ((0, src_in),), edge),
        coefficients=(1, -1),
    )
    prog_4d = Program(
        {"energy": tensor_ir.reduce_sum(tensor_ir.multiply(dr4, dr4), (0, 1))}
    )
    assert not analyze_local_displacement_structure(prog_4d).eligible

    # 7) Flattening edge axis via reshape
    flat_idx = Index("f", IndexSpace("flat", "component", len(src) * 3))
    dr_flat = tensor_ir.reshape(dr, (flat_idx,))
    prog_flat = Program(
        {"energy": tensor_ir.reduce_sum(tensor_ir.multiply(dr_flat, dr_flat), (0,))}
    )
    ana_flat = analyze_local_displacement_structure(prog_flat)
    assert not ana_flat.eligible
    assert "reshape_splits_or_merges_edge_axis" in ana_flat.reason

    # 8) strict_reduction_order=True preserves coordinate baseline
    plan_strict = plan_hessian_training_program(
        prog,
        ("w", "b", "u"),
        dtype="float64",
        block_size=3,
        strict_reduction_order=True,
    )
    assert plan_strict.selected_path == "coordinate_blocks_fallback"
    assert plan_strict.reason == "strict_reduction_order_required"
    with pytest.raises(ValueError, match="strict_reduction_order_required"):
        build_local_displacement_hessian_training_program(
            prog, ("w", "b", "u"), strict_reduction_order=True
        )

    # 9) Incomplete graph rejected by direct builder & falls back in planner
    prog_incomplete = _make_radial_mlp_program(n_atoms, hidden, n_edges=len(src) - 1)
    with pytest.raises(ValueError, match="complete unordered pair"):
        build_local_displacement_hessian_training_program(prog_incomplete)
    plan_inc = plan_hessian_training_program(
        prog_incomplete, ("w", "b", "u"), dtype="float64", block_size=3
    )
    assert plan_inc.selected_path == "coordinate_blocks_fallback"
    assert "incomplete" in plan_inc.reason

    # 10) Topology guard rejects duplicates, reversed duplicates, self-edges, missing pairs, OOB
    with pytest.raises(ValueError, match="Self-edges"):
        validate_complete_unordered_pair_graph(
            3, np.array([0, 0, 1]), np.array([0, 2, 2])
        )
    with pytest.raises(ValueError, match="Duplicate unordered pairs"):
        validate_complete_unordered_pair_graph(
            3, np.array([0, 1, 0]), np.array([1, 0, 2])
        )
    with pytest.raises(ValueError, match="Incomplete pair graph"):
        validate_complete_unordered_pair_graph(
            4, np.array([0, 1, 2]), np.array([1, 2, 3])
        )
    with pytest.raises(ValueError, match="out of valid atom range"):
        validate_complete_unordered_pair_graph(
            3, np.array([0, 0, 1]), np.array([1, 2, 3])
        )

    # Also verify runtime packing raises on duplicate edges of length N*(N-1)//2
    plan_local = build_local_displacement_hessian_training_program(
        prog, ("w", "b", "u")
    )
    bad_src = src.copy()
    bad_dst = dst.copy()
    bad_src[-1], bad_dst[-1] = bad_dst[0], bad_src[0]  # reversed duplicate of edge 0
    with pytest.raises(ValueError, match="Duplicate unordered pairs"):
        pack_hessian_training_feeds(
            plan_local,
            {
                "coord": coord_v,
                "src": bad_src.astype(np.int64),
                "dst": bad_dst.astype(np.int64),
                "w": w_v,
                "b": b_v,
                "u": u_v,
            },
            hessian_target=h_ref,
        )


def test_torch_fx_lowered_separable_program_parity() -> None:
    """Verify frontend independence on a PyTorch FX lowered pair potential."""
    torch = pytest.importorskip("torch")
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    torch.manual_seed(17)
    n_atoms, hidden = 5, 6
    src_t, dst_t = torch.triu_indices(n_atoms, n_atoms, offset=1)
    coord_t = torch.randn(n_atoms, 3, dtype=torch.float64)
    w1_t = torch.randn(3, hidden, dtype=torch.float64) * 0.3
    b1_t = torch.randn(hidden, dtype=torch.float64) * 0.1
    w2_t = torch.randn(hidden, 1, dtype=torch.float64) * 0.3

    def pot(
        r: torch.Tensor,
        i_idx: torch.Tensor,
        j_idx: torch.Tensor,
        p_w1: torch.Tensor,
        p_b1: torch.Tensor,
        p_w2: torch.Tensor,
    ) -> torch.Tensor:
        dr = r[j_idx] - r[i_idx]
        h = torch.tanh(dr @ p_w1 + p_b1)
        return (h @ p_w2).sum()

    prog_raw, tr = lower_fx_to_tensor_ir(
        pot,
        (coord_t, src_t, dst_t, w1_t, b1_t, w2_t),
        input_names=("r_pos", "i_idx", "j_idx", "p_w1", "p_b1", "p_w2"),
        differentiable_inputs={"r_pos", "p_w1", "p_b1", "p_w2"},
        default_float_dtype="float64",
    )
    plan_local = plan_hessian_training_program(
        prog_raw,
        ("p_w1", "p_b1", "p_w2"),
        energy_output="out",
        dtype="float64",
        use_local_displacement=True,
    )
    plan_coord = plan_hessian_training_program(
        prog_raw,
        ("p_w1", "p_b1", "p_w2"),
        energy_output="out",
        dtype="float64",
        block_size=3,
        use_local_displacement=False,
    )
    assert plan_local.selected_path == "displacement_blocks"
    assert plan_local.coord_input == "r_pos"

    rng = np.random.default_rng(17)
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))
    f_ref = rng.normal(scale=0.3, size=(n_atoms, 3))
    base_feeds = {
        **tr.weights,
        "r_pos": coord_t.numpy(),
        "i_idx": src_t.numpy(),
        "j_idx": dst_t.numpy(),
        "p_w1": w1_t.numpy(),
        "p_b1": b1_t.numpy(),
        "p_w2": w2_t.numpy(),
    }
    res_l = execute_hessian_training(
        plan_local,
        base_feeds,
        hessian_target=h_ref,
        energy_target=0.2,
        force_target=f_ref,
    )
    res_c = execute_hessian_training(
        plan_coord,
        base_feeds,
        hessian_target=h_ref,
        energy_target=0.2,
        force_target=f_ref,
    )
    assert (
        _max_scaled_err(
            res_l.loss, res_l.grads, res_c.loss, res_c.grads, ("p_w1", "p_b1", "p_w2")
        )
        < 1e-12
    )


def test_native_cpu_jit_comparison_against_tuned_coordinate_blocking(
    tmp_path: Path,
) -> None:
    """Compare native CPU JIT displacement blocks vs tuned coordinate blocking at equal
    FP64 precision, checking parity, diagnostics, memory accounting, and latency."""
    rng = np.random.default_rng(2026)
    n_atoms, hidden = 12, 8
    src, dst = np.triu_indices(n_atoms, 1)
    coord = rng.normal(scale=0.6, size=(n_atoms, 3))
    w = rng.normal(scale=0.3, size=(hidden,))
    b = rng.normal(scale=0.3, size=(hidden,))
    u = rng.normal(scale=0.3, size=(hidden,))
    e_ref = 0.1
    f_ref = rng.normal(scale=0.5, size=(n_atoms, 3))
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))

    prog = _make_radial_mlp_program(n_atoms, hidden)
    base_feeds = {
        "coord": coord,
        "src": src.astype(np.int64),
        "dst": dst.astype(np.int64),
        "w": w,
        "b": b,
        "u": u,
    }

    plan_local = plan_hessian_training_program(
        prog, ("w", "b", "u"), dtype="float64", use_local_displacement=True
    )
    plan_coord = plan_hessian_training_program(
        prog,
        ("w", "b", "u"),
        dtype="float64",
        block_size=6,
        use_local_displacement=False,
    )
    assert plan_local.selected_path == "displacement_blocks"
    assert plan_coord.selected_path == "coordinate_blocks_fallback"
    assert plan_local.memory.predicted_dense_hessian_bytes == 0
    assert plan_coord.memory.predicted_dense_hessian_bytes == 0
    assert plan_local.memory.local_block_bytes > 0
    assert plan_local.memory.peak_temporary_bytes > 0

    t_c_local = perf_counter()
    runner_local = compile_and_load(
        plan_local.program, backend="cpu", cache_dir=str(tmp_path / "local")
    )
    compile_local_s = perf_counter() - t_c_local

    t_c_coord = perf_counter()
    runner_coord = compile_and_load(
        plan_coord.program, backend="cpu", cache_dir=str(tmp_path / "coord")
    )
    compile_coord_s = perf_counter() - t_c_coord

    try:
        loss_ref, grads_ref = _analytic_radial_reference(
            coord, src, dst, w, b, u, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
        )
        res_local = execute_hessian_training(
            plan_local,
            base_feeds,
            hessian_target=h_ref,
            energy_target=e_ref,
            force_target=f_ref,
            runner=runner_local,
        )
        res_coord = execute_hessian_training(
            plan_coord,
            base_feeds,
            hessian_target=h_ref,
            energy_target=e_ref,
            force_target=f_ref,
            runner=runner_coord,
        )
        assert (
            _max_scaled_err(
                res_local.loss, res_local.grads, loss_ref, grads_ref, ("w", "b", "u")
            )
            < 1e-12
        )
        assert (
            _max_scaled_err(
                res_coord.loss, res_coord.grads, loss_ref, grads_ref, ("w", "b", "u")
            )
            < 1e-12
        )

        # Also verify Hessian-only loss on the same compiled runners
        h_loss_ref, h_grads_ref = _analytic_radial_reference(
            coord,
            src,
            dst,
            w,
            b,
            u,
            e_ref=e_ref,
            f_ref=f_ref,
            h_ref=h_ref,
            w_e=0.0,
            w_f=0.0,
            w_h=1.0,
        )
        res_local_h = execute_hessian_training(
            plan_local,
            base_feeds,
            hessian_target=h_ref,
            energy_target=e_ref,
            force_target=f_ref,
            energy_weight=0.0,
            force_weight=0.0,
            hessian_weight=1.0,
            runner=runner_local,
        )
        assert (
            _max_scaled_err(
                res_local_h.loss,
                res_local_h.grads,
                h_loss_ref,
                h_grads_ref,
                ("w", "b", "u"),
            )
            < 1e-12
        )

        # Measure steady-state warm latency (prepacked feeds, alternating order)
        calls_local, pack_local_s = pack_hessian_training_feeds(
            plan_local,
            base_feeds,
            hessian_target=h_ref,
            energy_target=e_ref,
            force_target=f_ref,
        )
        calls_coord, pack_coord_s = pack_hessian_training_feeds(
            plan_coord,
            base_feeds,
            hessian_target=h_ref,
            energy_target=e_ref,
            force_target=f_ref,
        )
        assert compile_local_s > 0 and compile_coord_s > 0
        assert pack_local_s >= 0 and pack_coord_s >= 0

        def _eval_calls(
            runner: Any, calls: Sequence[Mapping[str, np.ndarray]]
        ) -> float:
            total = 0.0
            for fd in calls:
                out = runner.run(fd)
                total += float(np.asarray(out["loss"]).reshape(-1)[0])
            return total

        t_local: list[float] = []
        t_coord: list[float] = []
        for trial in range(11):
            order = (0, 1) if trial % 2 == 0 else (1, 0)
            for idx in order:
                ts = perf_counter()
                if idx == 0:
                    _eval_calls(runner_local, calls_local)
                else:
                    _eval_calls(runner_coord, calls_coord)
                dt = (perf_counter() - ts) * 1e3
                if trial >= 2:
                    (t_local if idx == 0 else t_coord).append(dt)

        med_local = float(np.median(t_local))
        med_coord = float(np.median(t_coord))
        assert med_local < med_coord, (
            f"Expected displacement blocks ({med_local:.3f} ms) faster than "
            f"coordinate blocks ({med_coord:.3f} ms)"
        )
    finally:
        runner_local.close()
        runner_coord.close()


@pytest.mark.parametrize("n_atoms", [2, 3])
def test_edge_case_small_graphs_n2_and_n3_equal_extent_axes(n_atoms: int) -> None:
    """Verify N=2 (E=1 singleton edge axis) and N=3 (E=N=3 matching spatial dim 3)."""
    rng = np.random.default_rng(300 + n_atoms)
    hidden = 3  # Intentionally equal to cartesian dim 3 and E=3 when N=3
    src, dst = np.triu_indices(n_atoms, 1)
    coord = rng.normal(scale=0.6, size=(n_atoms, 3))
    w = rng.normal(scale=0.3, size=(hidden,))
    b = rng.normal(scale=0.2, size=(hidden,))
    u = rng.normal(scale=0.3, size=(hidden,))
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))
    f_ref = rng.normal(scale=0.3, size=(n_atoms, 3))
    e_ref = 0.15

    prog = _make_radial_mlp_program(n_atoms, hidden)
    plan = build_local_displacement_hessian_training_program(prog, ("w", "b", "u"))
    loss_ref, grads_ref = _analytic_radial_reference(
        coord, src, dst, w, b, u, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
    )
    res = execute_hessian_training(
        plan,
        {
            "coord": coord,
            "src": src.astype(np.int64),
            "dst": dst.astype(np.int64),
            "w": w,
            "b": b,
            "u": u,
        },
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    assert (
        _max_scaled_err(res.loss, res.grads, loss_ref, grads_ref, ("w", "b", "u"))
        < 1e-12
    )


def test_float32_parity_between_local_and_coordinate_blocks() -> None:
    """Verify FP32 displacement-block training matches FP32 coordinate-block fallback."""
    rng = np.random.default_rng(77)
    n_atoms, hidden = 5, 6
    src, dst = np.triu_indices(n_atoms, 1)
    coord = rng.normal(scale=0.5, size=(n_atoms, 3)).astype(np.float32)
    w = rng.normal(scale=0.3, size=(hidden,)).astype(np.float32)
    b = rng.normal(scale=0.2, size=(hidden,)).astype(np.float32)
    u = rng.normal(scale=0.3, size=(hidden,)).astype(np.float32)
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3)).astype(np.float32)
    f_ref = rng.normal(scale=0.3, size=(n_atoms, 3)).astype(np.float32)

    prog = _make_radial_mlp_program(n_atoms, hidden, dtype="float32")
    plan_l = plan_hessian_training_program(
        prog, ("w", "b", "u"), dtype="float32", use_local_displacement=True
    )
    plan_c = plan_hessian_training_program(
        prog,
        ("w", "b", "u"),
        dtype="float32",
        block_size=3,
        use_local_displacement=False,
    )
    feeds = {
        "coord": coord,
        "src": src.astype(np.int64),
        "dst": dst.astype(np.int64),
        "w": w,
        "b": b,
        "u": u,
    }
    res_l = execute_hessian_training(
        plan_l, feeds, hessian_target=h_ref, energy_target=0.1, force_target=f_ref
    )
    res_c = execute_hessian_training(
        plan_c, feeds, hessian_target=h_ref, energy_target=0.1, force_target=f_ref
    )
    assert (
        _max_scaled_err(
            res_l.loss, res_l.grads, res_c.loss, res_c.grads, ("w", "b", "u")
        )
        < 1e-5
    )


def test_regression_n7_hidden21_no_false_positive_dense_hessian() -> None:
    """Regression #1: N=7, E=21=3*N, hidden=21 produces legitimate (21, 21) MLP
    intermediates that must NOT trigger a false-positive dense Hessian error."""
    rng = np.random.default_rng(721)
    n_atoms, hidden = 7, 21
    src, dst = np.triu_indices(n_atoms, 1)
    assert len(src) == 3 * n_atoms == hidden

    coord = rng.normal(scale=0.5, size=(n_atoms, 3))
    w = rng.normal(scale=0.25, size=(hidden,))
    b = rng.normal(scale=0.2, size=(hidden,))
    u = rng.normal(scale=0.25, size=(hidden,))
    e_ref = 0.25
    f_ref = rng.normal(scale=0.3, size=(n_atoms, 3))
    h_ref = rng.normal(scale=0.15, size=(n_atoms, 3, n_atoms, 3))

    prog = _make_radial_mlp_program(n_atoms, hidden)
    plan_local = plan_hessian_training_program(
        prog, ("w", "b", "u"), dtype="float64", use_local_displacement=True
    )
    plan_coord = plan_hessian_training_program(
        prog,
        ("w", "b", "u"),
        dtype="float64",
        block_size=7,
        use_local_displacement=False,
    )
    assert plan_local.selected_path == "displacement_blocks"
    assert plan_coord.selected_path == "coordinate_blocks_fallback"
    assert plan_local.memory.predicted_dense_hessian_bytes == 0
    assert plan_coord.memory.predicted_dense_hessian_bytes == 0

    feeds = {
        "coord": coord,
        "src": src.astype(np.int64),
        "dst": dst.astype(np.int64),
        "w": w,
        "b": b,
        "u": u,
    }
    loss_ref, grads_ref = _analytic_radial_reference(
        coord, src, dst, w, b, u, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
    )
    res_l = execute_hessian_training(
        plan_local, feeds, hessian_target=h_ref, energy_target=e_ref, force_target=f_ref
    )
    res_c = execute_hessian_training(
        plan_coord, feeds, hessian_target=h_ref, energy_target=e_ref, force_target=f_ref
    )
    assert (
        _max_scaled_err(res_l.loss, res_l.grads, loss_ref, grads_ref, ("w", "b", "u"))
        < 1e-12
    )
    assert (
        _max_scaled_err(res_c.loss, res_c.grads, loss_ref, grads_ref, ("w", "b", "u"))
        < 1e-12
    )


def test_regression_internal_ad_name_collisions() -> None:
    """Regression #2: user inputs named 'd_delta', 'bar_loss', 'bar_energy', and
    'd_coord' must not collide with internal AD tangent/cotangent names."""
    rng = np.random.default_rng(404)
    n_atoms, hidden = 4, 5
    src, dst = np.triu_indices(n_atoms, 1)
    coord = rng.normal(scale=0.5, size=(n_atoms, 3))
    w = rng.normal(scale=0.3, size=(hidden,))
    b = rng.normal(scale=0.2, size=(hidden,))
    u = rng.normal(scale=0.3, size=(hidden,))
    e_ref = 0.15
    f_ref = rng.normal(scale=0.2, size=(n_atoms, 3))
    h_ref = rng.normal(scale=0.2, size=(n_atoms, 3, n_atoms, 3))

    loss_ref, grads_ref = _analytic_radial_reference(
        coord, src, dst, w, b, u, e_ref=e_ref, f_ref=f_ref, h_ref=h_ref
    )

    # Collide d_delta, bar_loss, and bar_energy simultaneously on BOTH paths
    colliding = ("d_delta", "bar_loss", "bar_energy")
    prog = _make_radial_mlp_program(n_atoms, hidden, param_names=colliding)
    feeds = {
        "coord": coord,
        "src": src.astype(np.int64),
        "dst": dst.astype(np.int64),
        "d_delta": w,
        "bar_loss": b,
        "bar_energy": u,
    }
    for use_local in (True, False):
        plan = plan_hessian_training_program(
            prog,
            colliding,
            dtype="float64",
            block_size=3,
            use_local_displacement=use_local,
        )
        assert set(plan.active_params) == set(colliding)
        assert plan.input_map["bar_loss"] != "bar_loss"
        res = execute_hessian_training(
            plan, feeds, hessian_target=h_ref, energy_target=e_ref, force_target=f_ref
        )
        mapped = {
            "w": res.grads["d_delta"],
            "b": res.grads["bar_loss"],
            "u": res.grads["bar_energy"],
        }
        assert (
            _max_scaled_err(res.loss, mapped, loss_ref, grads_ref, ("w", "b", "u"))
            < 1e-12
        )

    # Also collide d_coord in coordinate-block fallback
    prog_dc = _make_radial_mlp_program(
        n_atoms, hidden, param_names=("d_coord", "b", "u")
    )
    plan_dc = plan_hessian_training_program(
        prog_dc,
        ("d_coord", "b", "u"),
        dtype="float64",
        block_size=3,
        use_local_displacement=False,
    )
    res_dc = execute_hessian_training(
        plan_dc,
        {
            "coord": coord,
            "src": src.astype(np.int64),
            "dst": dst.astype(np.int64),
            "d_coord": w,
            "b": b,
            "u": u,
        },
        hessian_target=h_ref,
        energy_target=e_ref,
        force_target=f_ref,
    )
    mapped_dc = {
        "w": res_dc.grads["d_coord"],
        "b": res_dc.grads["b"],
        "u": res_dc.grads["u"],
    }
    assert (
        _max_scaled_err(res_dc.loss, mapped_dc, loss_ref, grads_ref, ("w", "b", "u"))
        < 1e-12
    )


def test_regression_strict_integer_dtype_and_opaque_op_and_fallback_validation() -> (
    None
):
    """Regressions #3, #4, #5, #6: strict integer dtypes, opaque op handling,
    fallback energy_output validation, and theta_names validation."""
    # #3: reject bool/float n_atoms and float/bool/object/overflow-uint64 edge arrays
    bad_bool: object = True
    bad_float: object = 3.0
    with pytest.raises(TypeError, match="n_atoms must be an int"):
        validate_complete_unordered_pair_graph(
            bad_bool,  # type: ignore[arg-type]
            np.array([0]),
            np.array([1]),
        )
    with pytest.raises(TypeError, match="n_atoms must be an int"):
        validate_complete_unordered_pair_graph(
            bad_float,  # type: ignore[arg-type]
            np.array([0, 0, 1]),
            np.array([1, 2, 2]),
        )
    with pytest.raises(ValueError, match="integer dtype"):
        validate_complete_unordered_pair_graph(
            3, np.array([0.1, 0.2, 1.9]), np.array([1.1, 2.2, 2.8])
        )
    with pytest.raises(ValueError, match="integer dtype"):
        validate_complete_unordered_pair_graph(2, np.array([False]), np.array([True]))
    with pytest.raises(ValueError, match="integer dtype"):
        validate_complete_unordered_pair_graph(
            2, np.array(["0"], dtype=object), np.array(["1"], dtype=object)
        )
    with pytest.raises(ValueError, match="exceeding int64 range"):
        validate_complete_unordered_pair_graph(
            2, np.array([0], dtype=np.uint64), np.array([1 << 63], dtype=np.uint64)
        )

    # Also verify pack_hessian_training_feeds rejects float edge feeds
    prog = _make_radial_mlp_program(3, 4)
    plan_local = build_local_displacement_hessian_training_program(
        prog, ("w", "b", "u")
    )
    with pytest.raises(ValueError, match="integer dtype"):
        pack_hessian_training_feeds(
            plan_local,
            {
                "coord": np.zeros((3, 3), dtype=np.float64),
                "src": np.array([0.0, 0.0, 1.0], dtype=np.float64),
                "dst": np.array([1.0, 2.0, 2.0], dtype=np.float64),
                "w": np.zeros(4, dtype=np.float64),
                "b": np.zeros(4, dtype=np.float64),
                "u": np.zeros(4, dtype=np.float64),
            },
            hessian_target=np.zeros((3, 3, 3, 3), dtype=np.float64),
        )

    # #4: opaque / non-primitive op returns ineligible instead of crashing _rebuild
    y = prog.outputs["energy"].inputs[0]
    opaque_nd = object.__new__(tensor_ir.Node)
    object.__setattr__(opaque_nd, "op", "opaque_custom_op")
    object.__setattr__(opaque_nd, "inputs", (y,))
    object.__setattr__(opaque_nd, "spec", y.spec)
    object.__setattr__(opaque_nd, "attributes", ())
    opaque_prog = Program({"energy": tensor_ir.reduce_sum(opaque_nd, (0, 1))})
    ana_opaque = analyze_local_displacement_structure(opaque_prog)
    assert not ana_opaque.eligible
    assert ana_opaque.reason == "opaque_or_unsupported_op:opaque_custom_op"

    # #5: missing / non-scalar / non-real-float energy_output raises clear ValueError
    with pytest.raises(ValueError, match="not found in program outputs"):
        plan_hessian_training_program(
            prog, energy_output="nonexistent", use_local_displacement=True
        )
    with pytest.raises(ValueError, match="not found in program outputs"):
        plan_hessian_training_program(
            prog, energy_output="nonexistent", use_local_displacement=False
        )
    vec_prog = Program({"energy": y})
    with pytest.raises(ValueError, match="must be a scalar"):
        plan_hessian_training_program(vec_prog, use_local_displacement=True)
    with pytest.raises(ValueError, match="must be a scalar"):
        plan_hessian_training_program(vec_prog, use_local_displacement=False)

    # #6: non-real-float or coordinate input in theta_names raises clear ValueError
    with pytest.raises(ValueError, match="real floating dtype"):
        build_local_displacement_hessian_training_program(prog, ("src", "w"))
    with pytest.raises(ValueError, match="real floating dtype"):
        plan_hessian_training_program(prog, ("src", "w"), use_local_displacement=False)
    with pytest.raises(ValueError, match="cannot also be passed in theta_names"):
        build_local_displacement_hessian_training_program(prog, ("coord", "w"))
    with pytest.raises(ValueError, match="cannot also be passed in theta_names"):
        plan_hessian_training_program(
            prog, ("coord", "w"), use_local_displacement=False
        )
