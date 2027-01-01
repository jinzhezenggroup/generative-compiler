"""Tests for Tier 3 DeePMD & MLIP compiler optimizations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.mlip import (
    apply_conservative_amp_policy,
    build_dual_stream_short_long_program,
    build_flash_neighbor_attention_program,
    build_mlip_energy_force_virial_program,
    morton_reorder_atoms,
    pack_csr_neighbors,
    tabulate_radial_mlp_program,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    compile_and_load,
    constant,
    einsum,
    execute,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    tanh,
)

if TYPE_CHECKING:
    from generative_compiler.array_api.array import SymbolicArray


def test_tier3_radial_tabulation_and_derivative_accuracy() -> None:
    """Verify automatic C^1 cubic Hermite tabulation reproduces radial MLP value & force derivative."""
    rng = np.random.default_rng(11)
    e_ax = Index("e", IndexSpace("edges", "pair", 12))
    h_ax = Index("h", IndexSpace("hid", "matrix", 8))
    m_ax = Index("m", IndexSpace("out", "matrix", 5))
    s_in = input_tensor("s", TensorSpec((e_ax,), "float64", role="input"))
    w1 = input_tensor("W1", TensorSpec((h_ax,), "float64", role="input"))
    b1 = input_tensor("b1", TensorSpec((h_ax,), "float64", role="input"))
    w2 = input_tensor("W2", TensorSpec((h_ax, m_ax), "float64", role="input"))
    h = tanh(
        add(
            multiply(
                broadcast(s_in, (e_ax, h_ax), (0,)), broadcast(w1, (e_ax, h_ax), (1,))
            ),
            broadcast(b1, (e_ax, h_ax), (1,)),
        )
    )
    mlp_prog = Program({"G": einsum("eh,hm->em", h, w2)})
    wf = {
        "W1": rng.normal(size=(8,)) * 0.5,
        "b1": rng.normal(size=(8,)) * 0.2,
        "W2": rng.normal(size=(8, 5)) * 0.4,
    }

    tab = tabulate_radial_mlp_program(
        mlp_prog,
        radial_input="s",
        target_output="G",
        x_min=0.0,
        x_max=2.0,
        n_intervals=64,
        weight_feeds=wf,
        max_value_tol=1e-7,
        max_deriv_tol=1e-5,
    )
    s_test = rng.uniform(0.05, 1.95, size=(12,))
    g_ref = execute(mlp_prog, {**wf, "s": s_test}).outputs["G"]
    g_tab = execute(
        tab.program, {"s": s_test, tab.coeffs_input_name: tab.coeffs}
    ).outputs["G"]
    np.testing.assert_allclose(g_tab, g_ref, atol=1e-7)


def test_tier3_shared_force_virial_morton_csr_flash_attention_and_amp(
    tmp_path: Path,
) -> None:
    """Verify Morton reorder, zero-padding CSR, single-pass force+virial, flash attention, AMP, and dual-stream."""
    rng = np.random.default_rng(42)
    pos = rng.uniform(0.0, 6.0, size=(10, 3))
    box = np.array([6.0, 6.0, 6.0])
    types = np.array([0, 1] * 5, dtype=np.int64)

    perm, inv_perm, pos_sorted = morton_reorder_atoms(pos, box=box)
    np.testing.assert_allclose(pos_sorted[inv_perm], pos)
    nl = pack_csr_neighbors(
        pos_sorted,
        cutoff=3.2,
        box=box,
        types=types[perm],
        half_list=True,
        type_bucketed=True,
    )
    assert nl.edge_src.size > 0
    assert (
        nl.type_buckets is not None
        and sum(v.size for v in nl.type_buckets.values()) == nl.edge_src.size
    )

    e_cnt = nl.edge_src.size
    e_i = Index("e", IndexSpace("edges", "pair", e_cnt))
    xyz = Index("c", IndexSpace("xyz", "cartesian", 3))
    n_i = Index("n", IndexSpace("atoms", "atom", 10))
    dr_in = input_tensor("dr", TensorSpec((e_i, xyz), "float64", role="input"))
    r2 = reduce_sum(multiply(dr_in, dr_in), (1,))
    e_pair = exp(
        add(
            broadcast(
                constant(0, TensorSpec(dtype="float64", role="constant")), (e_i,), ()
            ),
            r2,
            coefficients=(0, "-1/2"),
        )
    )
    e_prog = Program({"energy": reduce_sum(e_pair, (0,))})

    efv_prog = build_mlip_energy_force_virial_program(
        e_prog, n_atoms_index=n_i, half_neighbor_list=True, include_atom_virial=True
    )
    efv = execute(
        efv_prog, {"dr": nl.edge_vec, "edge_src": nl.edge_src, "edge_dst": nl.edge_dst}
    ).outputs
    # Newton's 3rd law: total force sums to zero
    np.testing.assert_allclose(np.sum(efv["forces"], axis=0), 0.0, atol=1e-12)
    # Virial symmetry, exact per-atom conservation sum_i atom_virial[i] == virial, & FD parity
    np.testing.assert_allclose(efv["virial"], efv["virial"].T, atol=1e-12)
    assert efv["atom_virial"].shape == (10, 3, 3)
    np.testing.assert_allclose(
        np.sum(efv["atom_virial"], axis=0), efv["virial"], atol=1e-12
    )
    eps = 1e-6
    for a_c in range(3):
        s_p = np.eye(3)
        s_p[a_c, a_c] += eps
        s_m = np.eye(3)
        s_m[a_c, a_c] -= eps
        ep = float(execute(e_prog, {"dr": nl.edge_vec @ s_p.T}).outputs["energy"])
        em = float(execute(e_prog, {"dr": nl.edge_vec @ s_m.T}).outputs["energy"])
        np.testing.assert_allclose(
            efv["virial"][a_c, a_c], -(ep - em) / (2.0 * eps), atol=1e-7
        )

    # Flash online-softmax neighbor attention native CPU JIT
    att_prog = build_flash_neighbor_attention_program(
        n_atoms=10, n_edges=e_cnt, n_heads=2, head_dim=4, dtype="float64"
    )
    q_e = rng.normal(size=(e_cnt, 2, 4))
    k_e = rng.normal(size=(e_cnt, 2, 4))
    v_e = rng.normal(size=(e_cnt, 2, 4))
    att_ref = execute(
        att_prog, {"q_edge": q_e, "k_edge": k_e, "v_edge": v_e, "edge_src": nl.edge_src}
    ).outputs["out"]
    exe_att = compile_and_load(att_prog, backend="cpu", cache_dir=str(tmp_path))
    try:
        att_nat = exe_att.run(
            {"q_edge": q_e, "k_edge": k_e, "v_edge": v_e, "edge_src": nl.edge_src}
        )["out"]
        np.testing.assert_allclose(att_nat, att_ref, atol=1e-12)
    finally:
        exe_att.close()

    # Conservative AMP + dual-stream short/long merge
    amp = apply_conservative_amp_policy(efv_prog, compute_precision="tf32")
    assert amp.energy_dtype == "float64"
    dual = build_dual_stream_short_long_program(efv_prog, efv_prog)
    d_out = execute(
        dual, {"dr": nl.edge_vec, "edge_src": nl.edge_src, "edge_dst": nl.edge_dst}
    ).outputs
    np.testing.assert_allclose(d_out["energy"], 2.0 * efv["energy"], atol=1e-12)
    np.testing.assert_allclose(d_out["forces"], 2.0 * efv["forces"], atol=1e-12)


def test_tier3_cuda_mlip_atom_virial_abi_and_dpa4c_codegen() -> None:
    """Verify MLIP CUDA C ABI v1+ atom_virial extensions and DPA-4c coalesced atomic codegen."""
    from generative_compiler.mlip.cuda_export import _build_mlip_cuda_bridge
    from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
    from generative_compiler.tensor import compile_dynamic_program

    root = Path(__file__).resolve().parents[2]
    hdr = (
        root / "include" / "generative_compiler" / "c_api" / "mlip_cuda.h"
    ).read_text(encoding="utf-8")
    shim = (root / "include" / "generativeqc" / "c_api" / "mlip_cuda.h").read_text(
        encoding="utf-8"
    )
    assert "#include <generative_compiler/c_api/mlip_cuda.h>" in shim
    assert "GQC_MLIP_CUDA_CAP_ATOM_VIRIAL" in hdr
    assert "GQC_MLIP_CUDA_CAP_ASYNC_EV" in hdr
    assert "gqc_mlip_cuda_eval_device_ex" in hdr
    assert "gqc_mlip_cuda_eval_host_ex" in hdr
    assert "gqc_mlip_cuda_eval_device_async" in hdr
    assert "gc_mlip_cuda_info_t" in hdr

    w1 = np.ones((4, 8), dtype=np.float32) * 0.1
    w2 = np.ones((8, 1), dtype=np.float32) * 0.1

    def _simple_pot(
        graph: EdgeGraphInputs,
    ) -> tuple[SymbolicArray, SymbolicArray]:
        xp = graph.xp
        r = xp.sqrt(
            xp.add(
                xp.sum(
                    xp.multiply(graph.edge_vec, graph.edge_vec), axis=-1, keepdims=True
                ),
                1e-6,
            )
        )
        feat = xp.concat(
            [
                r,
                xp.multiply(r, r),
                xp.exp(xp.multiply(r, -0.5)),
                xp.exp(xp.multiply(r, -1.0)),
            ],
            axis=1,
        )
        agg = xp.scatter_add(
            xp.zeros((graph.n_atoms, 4), dtype="float32"), graph.dst_idx, feat, axis=0
        )
        h = xp.tanh(xp.matmul(agg, xp.asarray(w1, dtype="float32")))
        ae = xp.astype(
            xp.reshape(xp.matmul(h, xp.asarray(w2, dtype="float32")), (graph.n_atoms,)),
            "float64",
        )
        return xp.sum(ae), ae

    traced, spec = trace_edge_mlip(
        _simple_pot,
        rcut=3.5,
        species=("H", "O"),
        architecture="simple-av",
        edge_dtype="float32",
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
    )
    bridge = _build_mlip_cuda_bridge(
        spec,
        bundle.manifest,
        model_id="simple_av",
        precision_mode="fp32",
        species=("H", "O"),
    )
    assert "GQC_MLIP_CUDA_CAP_ATOM_VIRIAL" in bridge
    assert "GQC_MLIP_CUDA_CAP_ASYNC_EV" in bridge
    assert "gqc_mlip_cuda_eval_device_ex" in bridge
    assert "gqc_mlip_cuda_eval_host_ex" in bridge
    assert "gqc_mlip_cuda_eval_device_async" in bridge
    assert "copy_or_accum_ev7_kernel" in bridge
    assert "finalize_atom_virial_kernel" in bridge
    assert "d_atom_virial6" in bundle.cuda_source


def test_tier3_review_regressions_full_list_and_flash_ad() -> None:
    """Regression coverage for full-list force/virial scaling and flash-attention AD parity."""
    from generative_compiler.tensor import linearize, transpose_program

    # 1. Full neighbor list E = 0.25 * ||dr_0||^2 + 0.25 * ||dr_1||^2 == 0.5 * x^2
    e_i = Index("e", IndexSpace("edges", "pair", 2))
    xyz = Index("c", IndexSpace("xyz", "cartesian", 3))
    n_i = Index("n", IndexSpace("atoms", "atom", 2))
    dr = input_tensor("dr", TensorSpec((e_i, xyz), "float64", role="input"))
    e_prog = Program({"energy": einsum("ec,ec->", dr, dr, coefficient="1/4")})
    efv_full = build_mlip_energy_force_virial_program(
        e_prog, n_atoms_index=n_i, half_neighbor_list=False, include_atom_virial=True
    )
    out = execute(
        efv_full,
        {
            "dr": np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]),
            "edge_src": np.array([0, 1], dtype=np.int64),
            "edge_dst": np.array([1, 0], dtype=np.int64),
        },
    ).outputs
    np.testing.assert_allclose(out["energy"], 2.0, atol=1e-12)
    np.testing.assert_allclose(out["forces"][1, 0], -2.0, atol=1e-12)
    np.testing.assert_allclose(out["virial"][0, 0], -4.0, atol=1e-12)
    np.testing.assert_allclose(
        np.sum(out["atom_virial"], axis=0), out["virial"], atol=1e-12
    )

    # 2. Flash neighbor attention exact NumPy softmax parity + VJP & JVP differentiability
    rng = np.random.default_rng(17)
    att_prog = build_flash_neighbor_attention_program(
        n_atoms=4, n_edges=6, n_heads=2, head_dim=3, dtype="float64"
    )
    q_e = rng.normal(size=(6, 2, 3))
    k_e = rng.normal(size=(6, 2, 3))
    v_e = rng.normal(size=(6, 2, 3))
    src = np.array([0, 0, 1, 2, 2, 3], dtype=np.int64)
    got = execute(
        att_prog, {"q_edge": q_e, "k_edge": k_e, "v_edge": v_e, "edge_src": src}
    ).outputs["out"]
    scores_ref = np.einsum("ehd,ehd->eh", q_e, k_e) / np.sqrt(3.0)
    ref = np.zeros((4, 2, 3), dtype=np.float64)
    for atom in range(4):
        idx = np.where(src == atom)[0]
        s = scores_ref[idx]
        w = np.exp(s - np.max(s, axis=0, keepdims=True))
        w = w / np.sum(w, axis=0, keepdims=True)
        ref[atom] = np.einsum("eh,ehd->hd", w, v_e[idx])
    np.testing.assert_allclose(got, ref, atol=1e-11)

    vjp = transpose_program(att_prog, ("out",), inputs=("q_edge", "k_edge", "v_edge"))
    cot = next(iter(vjp.input_map))
    g_out = execute(
        vjp.program,
        {
            "q_edge": q_e,
            "k_edge": k_e,
            "v_edge": v_e,
            "edge_src": src,
            cot: np.ones_like(got),
        },
    ).outputs
    g_q_name = next(k for k, v in vjp.output_map.items() if v == "q_edge")
    dq = rng.normal(size=q_e.shape)
    eps = 1e-6
    ep = float(
        np.sum(
            execute(
                att_prog,
                {
                    "q_edge": q_e + eps * dq,
                    "k_edge": k_e,
                    "v_edge": v_e,
                    "edge_src": src,
                },
            ).outputs["out"]
        )
    )
    em = float(
        np.sum(
            execute(
                att_prog,
                {
                    "q_edge": q_e - eps * dq,
                    "k_edge": k_e,
                    "v_edge": v_e,
                    "edge_src": src,
                },
            ).outputs["out"]
        )
    )
    np.testing.assert_allclose(
        float(np.sum(g_out[g_q_name] * dq)), (ep - em) / (2.0 * eps), rtol=1e-6
    )
    jvp = linearize(att_prog, ("q_edge",))
    d_in = next(k for k, v in jvp.input_map.items() if v == "q_edge")
    d_out = next(k for k, v in jvp.output_map.items() if v == "out")
    jvp_out = execute(
        jvp.program,
        {"q_edge": q_e, "k_edge": k_e, "v_edge": v_e, "edge_src": src, d_in: dq},
    ).outputs
    np.testing.assert_allclose(
        float(np.sum(g_out[g_q_name] * dq)), (ep - em) / (2.0 * eps), rtol=1e-6
    )
    np.testing.assert_allclose(
        float(np.sum(jvp_out[d_out])), (ep - em) / (2.0 * eps), rtol=1e-6
    )


def test_tier3_certified_hermite_1d_table_and_dual_cutoff_planner() -> None:
    """Verify SFU-free 128-entry C^1 Hermite force table certification and dual-cutoff split rules."""
    import math

    import pytest
    from generative_compiler.mlip import (
        DualCutoffComponent,
        fit_certified_hermite_1d_table,
        fit_certified_rational_1d,
        plan_dual_cutoff_programs,
    )

    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)

    def ewald_g(u: np.ndarray) -> np.ndarray:
        erfc_u = np.vectorize(math.erfc)(u)
        return erfc_u + two_over_sqrt_pi * u * np.exp(-u * u)

    def ewald_dg(u: np.ndarray) -> np.ndarray:
        return -2.0 * two_over_sqrt_pi * (u * u) * np.exp(-u * u)

    tab = fit_certified_hermite_1d_table(
        ewald_g,
        ewald_dg,
        x_min=0.0,
        x_max=3.2,
        n_intervals=128,
        dtype="float32",
        max_value_tol=5e-7,
        max_deriv_tol=5e-5,
    )
    assert tab.coeffs.shape == (128, 4)
    assert tab.coeffs.dtype == np.float32
    assert tab.max_abs_value_error < 1e-7
    assert tab.max_abs_deriv_error < 5e-5

    # Verify derivative certification detects true interior extrema (dt = 0.5 +/- 1/(2*sqrt(3))),
    # not zero at the midpoint dt = 0.5 where leading cubic Hermite derivative error vanishes!
    quartic = fit_certified_hermite_1d_table(
        lambda x: x**4,
        lambda x: 4.0 * (x**3),
        x_min=0.0,
        x_max=1.0,
        n_intervals=1,
        dtype="float64",
    )
    assert quartic.max_abs_deriv_error > 0.15

    with pytest.raises(ValueError, match="finite"):
        fit_certified_hermite_1d_table(
            ewald_g, ewald_dg, x_min=0.0, x_max=float("inf"), n_intervals=8
        )

    with pytest.raises(ValueError, match="exceeds|Hermite table value error"):
        fit_certified_hermite_1d_table(
            ewald_g,
            ewald_dg,
            x_min=0.0,
            x_max=3.2,
            n_intervals=4,
            dtype="float32",
            max_value_tol=1e-9,
        )

    # Vashishta SiO2: 3-body at 2.6 A vs 2-body at 5.5 A -> split cuts edge work dramatically.
    plan_vash = plan_dual_cutoff_programs(
        [
            DualCutoffComponent("vashishta_2b", rcut=5.5, cost_weight=1.0),
            DualCutoffComponent("vashishta_3b", rcut=2.6, cost_weight=10.0),
        ]
    )
    assert plan_vash.should_split is True
    assert plan_vash.group_cutoffs == (2.6, 5.5)
    assert plan_vash.estimated_edge_work_ratio < 0.25

    # Nearly equal cutoffs stay merged in a single neighbor list.
    plan_same = plan_dual_cutoff_programs(
        [
            DualCutoffComponent("short_a", rcut=5.0),
            DualCutoffComponent("short_b", rcut=5.1),
        ]
    )
    assert plan_same.should_split is False
    assert plan_same.estimated_edge_work_ratio == 1.0

    # Analytic singularity-cancelled Ewald force factor Phi(s) in s = alpha^2 * r^2:
    # pole-free P5/Q5 hits < 1e-6 FP32 error across u = alpha*r in [0, 4.0] with zero SMEM!
    def ewald_phi(s: np.ndarray) -> np.ndarray:
        out = np.empty_like(s)
        for idx, sv in enumerate(s):
            if sv < 1e-8:
                out[idx] = (4.0 / (3.0 * math.sqrt(math.pi))) * (1.0 - 0.6 * sv)
            else:
                uv = math.sqrt(sv)
                out[idx] = (math.erf(uv) - two_over_sqrt_pi * uv * math.exp(-sv)) / (
                    uv * sv
                )
        return out

    rat = fit_certified_rational_1d(
        ewald_phi,
        x_min=0.0,
        x_max=16.0,
        deg_p=5,
        deg_q=5,
        weight_fn=lambda s: s**1.5,
        dtype="float32",
        max_error_tol=1e-6,
    )
    assert rat.p_coeffs.shape == (6,)
    assert rat.q_coeffs.shape == (5,)
    assert rat.pole_free_nonnegative is True
    assert rat.max_abs_error < 1e-6

    # On negative domains, pole_free_nonnegative must be False even if Q coeffs are positive.
    rat_neg = fit_certified_rational_1d(
        lambda x: np.exp(-0.25 * x),
        x_min=-1.0,
        x_max=1.0,
        deg_p=3,
        deg_q=2,
        dtype="float32",
        max_error_tol=1e-4,
    )
    assert rat_neg.pole_free_nonnegative is False

    # Non-finite cutoff inputs must be rejected by plan_dual_cutoff_programs.
    with pytest.raises(ValueError, match="finite"):
        plan_dual_cutoff_programs([DualCutoffComponent("bad", rcut=float("inf"))])
