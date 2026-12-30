"""Reusable TensorIR program builders shared across CPU, codegen, and GPU suites."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    broadcast,
    constant,
    cubic_spline_1d,
    gather,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    reshape,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    transpose,
    transpose_program,
)


def build_bilinear_spline_scatter_program(
    *,
    dtype: str,
    n_atoms: int,
    n_edges: int,
    n_l: int,
    n_m: int,
    n_c: int,
    l_map: tuple[int, ...] | None,
    dynamic_h: bool,
    dacc_layout: str = "contiguous",
) -> tuple[Program, dict[str, dict[int, str]], dict[str, str]]:
    """Build a matched forward+backward Bilinear-Spline-Scatter TensorIR program.

    Uses a fixed RNG seed (`77`) for the spline coefficient tensor ``(8, n_l * n_c, 4)``
    and optional static ``h_table`` so reference programs at different runtime ``(N, E)``
    extents share identical weights for exact dynamic-shape numerical parity.
    """
    sp_n = IndexSpace("N", "matrix", n_atoms)
    sp_e = IndexSpace("E", "matrix", n_edges)
    sp_l = IndexSpace("L", "matrix", n_l)
    sp_m = IndexSpace("M", "matrix", n_m)
    sp_c = IndexSpace("C", "matrix", n_c)
    sp_lc = IndexSpace("LC", "matrix", n_l * n_c)
    sp_int = IndexSpace("I", "matrix", 8)
    sp_4 = IndexSpace("P4", "matrix", 4)
    sp_k = IndexSpace("K", "matrix", 4)

    i_n = Index("n", sp_n)
    i_e = Index("e", sp_e)
    i_l = Index("l", sp_l)
    i_m = Index("m", sp_m)
    i_c = Index("c", sp_c)
    i_lc = Index("lc", sp_lc)
    i_int = Index("iv", sp_int)
    i_4 = Index("p4", sp_4)
    i_k = Index("k", sp_k)

    x = input_tensor(
        "x", TensorSpec((i_e,), dtype=dtype, role="input", differentiable=True)
    )
    dst_idx = input_tensor("dst_idx", TensorSpec((i_e,), dtype="int64", role="input"))
    h_idx = input_tensor("h_idx", TensorSpec((i_e,), dtype="int64", role="input"))

    rng = np.random.default_rng(77)
    coeff_arr = rng.normal(scale=0.2, size=(8, n_l * n_c, 4))
    coeff_vals = tuple(
        Fraction(float(v)).limit_denominator(10_000) for v in coeff_arr.ravel()
    )
    coeffs = constant(
        coeff_vals, TensorSpec((i_int, i_lc, i_4), dtype=dtype, role="constant")
    )

    if dynamic_h:
        h_table = input_tensor(
            "h_table",
            TensorSpec((i_n, i_c), dtype=dtype, role="input", differentiable=True),
        )
    else:
        ht_arr = rng.normal(scale=0.3, size=(4, n_c))
        ht_vals = tuple(
            Fraction(float(v)).limit_denominator(10_000) for v in ht_arr.ravel()
        )
        h_table = constant(
            ht_vals, TensorSpec((i_k, i_c), dtype=dtype, role="constant")
        )

    spl_fwd = cubic_spline_1d(x, coeffs, Fraction(0), Fraction(1), deriv=0)
    if l_map is not None:
        r_3d = reshape(spl_fwd, (i_e, i_l, i_c))
        r_m = gather(r_3d, 1, l_map)
    elif n_l == 1:
        r_m = broadcast(reshape(spl_fwd, (i_e, i_c)), (i_e, i_m, i_c), (0, 2))
    else:
        r_m = reshape(spl_fwd, (i_e, i_m, i_c))

    rm_idx = r_m.spec.indices
    basis = input_tensor(
        "basis",
        TensorSpec((i_e, rm_idx[1]), dtype=dtype, role="input", differentiable=True),
    )
    b_bcast = broadcast(basis, rm_idx, (0, 1))
    h_sel = runtime_indexed_select(h_table, ((0, h_idx),), i_e)
    h_bcast = broadcast(h_sel, rm_idx, (0, 2))

    payload = multiply(multiply(r_m, b_bcast), h_bcast)
    acc = runtime_indexed_scatter_add(payload, ((0, dst_idx),), (i_n, rm_idx[1], i_c))

    if dacc_layout == "contiguous":
        fwd_out = acc
    elif dacc_layout == "transposed":
        fwd_out = transpose(acc, (0, 2, 1))
    elif dacc_layout == "broadcast_m":
        fwd_out = reduce_sum(acc, (1,))
    else:
        raise ValueError(dacc_layout)

    diff_in = ("x", "basis", "h_table") if dynamic_h else ("x", "basis")
    vjp = transpose_program(Program({"acc_out": fwd_out}), ("acc_out",), inputs=diff_in)
    outs = {
        "acc_out": fwd_out,
        **{f"bar_{k}": vjp.program.outputs[f"bar_{k}"] for k in diff_in},
    }
    prog = optimize(Program(outs))

    dyn_axes: dict[str, dict[int, str]] = {
        "x": {0: "E"},
        "basis": {0: "E"},
        "dst_idx": {0: "E"},
        "h_idx": {0: "E"},
        "bar_acc_out": {0: "N"},
    }
    idx_targets: dict[str, str] = {"dst_idx": "N"}
    if dynamic_h:
        dyn_axes["h_table"] = {0: "N"}
        idx_targets["h_idx"] = "N"
    return prog, dyn_axes, idx_targets
