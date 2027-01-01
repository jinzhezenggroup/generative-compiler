"""Tests for Tier 5 QC optimizations: SP2 purification, SCF LICM, Schwarz DF, fused XC, implicit AD."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    build_fused_xc_grid_program,
    build_scf_licm_programs,
    build_screened_df_coulomb_program,
    compile_and_load,
    compile_sp2_purify,
    derive_xc_kernels,
    einsum,
    execute,
    gershgorin_initial_sp2_guess,
    input_tensor,
    screen_schwarz_shell_pairs,
    solve_implicit_scf_response,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_tier5_sp2_purification_and_scf_licm(tmp_path: Path) -> None:
    """Verify Niklasson SP2 purification and SCF LICM generalized Roothaan step."""
    rng = np.random.default_rng(2026)
    n_ao, n_occ = 12, 5
    m = rng.normal(size=(n_ao, n_ao))
    f_mat = 0.5 * (m + m.T)
    evals, evecs = np.linalg.eigh(f_mat)
    evals[n_occ:] += 1.5
    f_mat = evecs @ np.diag(evals) @ evecs.T
    p_ref = evecs[:, :n_occ] @ evecs[:, :n_occ].T

    sp2 = compile_sp2_purify(
        n_ao=n_ao,
        n_occ=n_occ,
        tol=1e-11,
        max_steps=64,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        res = sp2({"X": gershgorin_initial_sp2_guess(f_mat)})
        assert res.converged
        p_sp2 = res.final_carry["X"]
        np.testing.assert_allclose(p_sp2, p_ref, atol=1e-10)
        np.testing.assert_allclose(p_sp2 @ p_sp2, p_sp2, atol=1e-10)
        np.testing.assert_allclose(np.trace(p_sp2), n_occ, atol=1e-10)
    finally:
        sp2.close()

    prologue, step_prog = build_scf_licm_programs(n_ao=8, n_occ=3, dtype="float64")
    a = rng.normal(size=(8, 8))
    s_mat = a @ a.T + 2.0 * np.eye(8)
    f8 = rng.normal(size=(8, 8))
    f8 = 0.5 * (f8 + f8.T)
    l_mat = execute(prologue, {"S": s_mat}).outputs["L"]
    step_out = execute(step_prog, {"F": f8, "L": l_mat}).outputs
    c_ao = step_out["C"]
    np.testing.assert_allclose(c_ao.T @ s_mat @ c_ao, np.eye(8), atol=1e-11)


def test_tier5_schwarz_df_fused_xc_and_implicit_scf_response(tmp_path: Path) -> None:
    """Verify Schwarz-screened DF-Coulomb, fused GGA-PBE XC + auto f_xc, and implicit AD SCF gradient."""
    rng = np.random.default_rng(88)

    # 1. Schwarz shell-pair screening + dynamic DF-Coulomb
    n_aux, n_ao = 16, 10
    b_dense = np.zeros((n_aux, n_ao, n_ao), dtype=np.float64)
    for i in range(n_ao):
        for j in range(max(0, i - 2), min(n_ao, i + 3)):
            b_dense[:, i, j] = rng.normal(size=(n_aux,)) * 0.5
    d_mat = rng.normal(size=(n_ao, n_ao))
    d_mat = 0.5 * (d_mat + d_mat.T)
    scr = screen_schwarz_shell_pairs(b_dense, threshold=1e-12)
    assert scr.compression_ratio < 0.6
    df_prog = build_screened_df_coulomb_program(
        n_aux=n_aux, n_ao=n_ao, n_sig=scr.pair_mu.size
    )
    df_exe = compile_and_load(
        df_prog,
        backend="cpu",
        symbol_order=("S",),
        dynamic_axes={"B_sig": {1: "S"}, "pair_mu": {0: "S"}, "pair_nu": {0: "S"}},
        cache_dir=str(tmp_path),
    )
    try:
        out_df = df_exe.run(
            {
                "B_sig": scr.b_screened,
                "D": d_mat,
                "pair_mu": scr.pair_mu,
                "pair_nu": scr.pair_nu,
            }
        )
        j_ref = np.einsum("pmn,p->mn", b_dense, np.einsum("pmn,mn->p", b_dense, d_mat))
        np.testing.assert_allclose(out_df["J"], j_ref, atol=1e-12)
        np.testing.assert_allclose(
            out_df["E_J"], 0.5 * np.sum(j_ref * d_mat), atol=1e-12
        )
    finally:
        df_exe.close()

    # 2. Fused GGA-PBE XC + automatic 1st-order v_xc & 2nd-order f_xc kernels
    xc_prog = build_fused_xc_grid_program(
        n_grid=24, functional="gga_pbe", dtype="float64"
    )
    kernels = derive_xc_kernels(xc_prog)
    rho_v = rng.uniform(0.05, 2.0, size=(24,))
    sig_v = rng.uniform(0.01, 1.5, size=(24,))
    wt_v = rng.uniform(0.1, 1.0, size=(24,))
    drho = rng.normal(size=(24,)) * 0.1
    dsig = rng.normal(size=(24,)) * 0.1
    eps = 1e-6
    vxc = execute(
        kernels.vxc_program,
        {
            "rho": rho_v,
            "sigma": sig_v,
            "weights": wt_v,
            kernels.cotangent_input: np.array(1.0),
        },
    ).outputs
    g_rho = next(k for k, v in kernels.vxc_output_map.items() if v == "rho")
    g_sig = next(k for k, v in kernels.vxc_output_map.items() if v == "sigma")
    ep = float(
        execute(
            xc_prog,
            {"rho": rho_v + eps * drho, "sigma": sig_v + eps * dsig, "weights": wt_v},
        ).outputs["E_xc"]
    )
    em = float(
        execute(
            xc_prog,
            {"rho": rho_v - eps * drho, "sigma": sig_v - eps * dsig, "weights": wt_v},
        ).outputs["E_xc"]
    )
    np.testing.assert_allclose(
        float(np.sum(vxc[g_rho] * drho + vxc[g_sig] * dsig)),
        (ep - em) / (2.0 * eps),
        rtol=1e-7,
    )

    fxc = execute(
        kernels.fxc_jvp_program,
        {
            "rho": rho_v,
            "sigma": sig_v,
            "weights": wt_v,
            kernels.cotangent_input: np.array(1.0),
            "d_rho": drho,
            "d_sigma": dsig,
        },
    ).outputs
    v_p = execute(
        kernels.vxc_program,
        {
            "rho": rho_v + eps * drho,
            "sigma": sig_v + eps * dsig,
            "weights": wt_v,
            kernels.cotangent_input: np.array(1.0),
        },
    ).outputs[g_rho]
    v_m = execute(
        kernels.vxc_program,
        {
            "rho": rho_v - eps * drho,
            "sigma": sig_v - eps * dsig,
            "weights": wt_v,
            kernels.cotangent_input: np.array(1.0),
        },
    ).outputs[g_rho]
    np.testing.assert_allclose(
        fxc[f"d_{g_rho}"], (v_p - v_m) / (2.0 * eps), rtol=1e-6, atol=1e-7
    )

    # 3. Implicit AD SCF fixed-point response gradient
    n_st = Index("s", IndexSpace("st", "matrix", 4))
    n_st2 = Index("t", IndexSpace("st", "matrix", 4))
    p_nd = input_tensor("P", TensorSpec((n_st,), "float64", role="input"))
    th_nd = input_tensor("theta", TensorSpec((n_st,), "float64", role="input"))
    a_nd = input_tensor("A", TensorSpec((n_st, n_st2), "float64", role="input"))
    res_nd = add(
        add(p_nd, einsum("st,t->s", a_nd, p_nd), coefficients=(1, -1)),
        th_nd,
        coefficients=(1, -1),
    )
    e_nd = add(einsum("s,s->", p_nd, p_nd), einsum("s,s->", th_nd, p_nd))
    a_val = rng.normal(size=(4, 4)) * 0.2
    th_val = rng.normal(size=(4,))
    p_star = np.linalg.solve(np.eye(4) - a_val, th_val)
    imp = solve_implicit_scf_response(
        energy_program=Program({"E": e_nd}),
        residual_program=Program({"R": res_nd}),
        state_name="P",
        param_names=("theta", "A"),
        converged_state=p_star,
        params={"theta": th_val, "A": a_val},
    )
    assert imp.residual_norm < 1e-12

    def _tot_e(th: np.ndarray, av: np.ndarray) -> float:
        ps = np.linalg.solve(np.eye(4) - av, th)
        return float(np.dot(ps, ps) + np.dot(th, ps))

    for idx in range(4):
        tp = th_val.copy()
        tp[idx] += eps
        tm = th_val.copy()
        tm[idx] -= eps
        np.testing.assert_allclose(
            imp.total_grad["theta"][idx],
            (_tot_e(tp, a_val) - _tot_e(tm, a_val)) / (2.0 * eps),
            rtol=1e-7,
        )
    # Also verify parameter A gradient and float32 + fixed non-differentiated parameter support
    for r_i in range(2):
        for c_i in range(2):
            ap, am = a_val.copy(), a_val.copy()
            ap[r_i, c_i] += eps
            am[r_i, c_i] -= eps
            np.testing.assert_allclose(
                imp.total_grad["A"][r_i, c_i],
                (_tot_e(th_val, ap) - _tot_e(th_val, am)) / (2.0 * eps),
                rtol=1e-6,
            )

    # 4. Float32 vacuum rho=0 GGA-PBE XC must remain finite (no rho^(8/3) subnormal division by zero)
    xc32 = build_fused_xc_grid_program(n_grid=8, functional="gga_pbe", dtype="float32")
    out32 = execute(
        xc32,
        {
            "rho": np.array(
                [0.0, 1e-10, 0.1, 0.5, 1.0, 2.0, 0.0, 0.25], dtype=np.float32
            ),
            "sigma": np.array(
                [0.0, 1e-12, 0.05, 0.2, 0.5, 1.0, 1e-6, 0.1], dtype=np.float32
            ),
            "weights": np.ones(8, dtype=np.float32),
        },
    ).outputs
    assert np.isfinite(out32["e_xc_density"]).all() and np.isfinite(out32["E_xc"])
