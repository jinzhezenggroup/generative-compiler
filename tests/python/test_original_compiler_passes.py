"""Tests for the three original scientific-computing compiler passes:

1. Pass 1: Singularity-Cancelling Hardware-Aware Surrogate Lowering
   (:mod:`generative_compiler.mlip.singularity_surrogate`)
2. Pass 2: Adjoint-Sensitivity Certified Auto-Compression & Mixed-Precision Synthesis
   (:mod:`generative_compiler.mlip.auto_compress`)
3. Pass 3: General E-Axis Dematerialization & Symbolic Rematerialization
   (:mod:`generative_compiler.tensor.cuda_dynamic_edge_demat`)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.mlip import (
    auto_compress_edge_mlip,
    lower_singularity_surrogate,
    synthesize_mixed_precision_plan,
)
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.interpreter import execute

if TYPE_CHECKING:
    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram


def test_pass1_singularity_cancelling_surrogate_ewald_and_yukawa() -> None:
    """Verify automatic Laurent pole extraction, hardware strategy selection,
    5-point error certification, CUDA device emitter, and TensorIR Program lowering."""
    alpha = 0.32
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)

    def ewald_force_over_r(r: np.ndarray) -> np.ndarray:
        u = alpha * r
        erfc_u = np.vectorize(math.erfc)(u)
        return (erfc_u + two_over_sqrt_pi * u * np.exp(-(u * u))) / (r**3)

    # 1. Default SM 120 budget: selects r^2-indexed SMEM Hermite (zero r, zero extra SFU, occ=1.0).
    surr_smem = lower_singularity_surrogate(
        ewald_force_over_r,
        r_min=0.0,
        r_max=9.0,
        target="sm_120",
        live_regs_per_thread=56,
        existing_smem_bytes=0,
        n_intervals=256,
        dtype="float32",
        max_error_tol=2e-6,
    )
    assert surr_smem.analysis.pole_order == 3
    assert abs(surr_smem.analysis.pole_coeff - 1.0) < 1e-4
    assert surr_smem.analysis.is_r2_smooth is True
    assert surr_smem.decision.strategy == "r2_smem_hermite"
    assert surr_smem.decision.extra_sfu_ops == 0
    assert surr_smem.max_reconstructed_error < 2e-6
    cu_smem = surr_smem.emit_cuda_device_fn("eval_ewald_r2_smem")
    assert "s_tab[idx]" in cu_smem
    assert "eval_ewald_r2_smem" in cu_smem

    # TensorIR Program built from the lowered surrogate matches exact Ewald force factor.
    prog, wfeeds = surr_smem.build_tensorir_program(n_edges=16)
    radii = np.linspace(0.8, 8.8, 16, dtype=np.float32)
    edge_vec = np.stack([radii, np.zeros_like(radii), np.zeros_like(radii)], axis=-1)
    out = execute(prog, {**wfeeds, "edge_vec": edge_vec}).outputs["surrogate"]
    ref = ewald_force_over_r(radii.astype(np.float64))
    assert float(np.max(np.abs(out.astype(np.float64) - ref) * (radii**3))) < 2e-6

    # 2. Tight SMEM budget: hardware cost model automatically flips to zero-SMEM rational P(r^2)/Q(r^2)!
    surr_rat = lower_singularity_surrogate(
        ewald_force_over_r,
        r_min=0.0,
        r_max=9.0,
        target="sm_120",
        live_regs_per_thread=40,
        existing_smem_bytes=32000,
        n_intervals=256,
        dtype="float32",
        max_error_tol=5e-6,
    )
    assert surr_rat.decision.strategy == "r2_rational_reg"
    assert surr_rat.decision.smem_bytes == 0
    assert surr_rat.max_reconstructed_error < 5e-6
    cu_rat = surr_rat.emit_cuda_device_fn("eval_ewald_r2_rat")
    assert "__frcp_rn(q)" in cu_rat

    # 3. Screened Yukawa has a subleading -kappa^2/(2r) pole after stripping 1/r^3:
    #    the curvature detector automatically catches it and picks r_smem_hermite (< 5e-7 error)!
    kappa = 0.4
    yukawa_fn = lambda r: np.exp(-kappa * r) * (1.0 + kappa * r) / (r**3)  # noqa: E731
    surr_yuk = lower_singularity_surrogate(
        yukawa_fn,
        r_min=0.5,
        r_max=8.0,
        target="sm_120",
        n_intervals=256,
        dtype="float32",
        max_error_tol=1e-5,
    )
    assert surr_yuk.analysis.pole_order == 3
    assert surr_yuk.decision.strategy == "r_smem_hermite"
    assert surr_yuk.max_reconstructed_error < 1e-5

    # 4. Gaussian-screened inverse-square (exp(-beta*r^2) / r^2) is entire in r^2 after
    #    stripping 1/r^2 -> automatically selects r2_smem_hermite!
    surr_gauss = lower_singularity_surrogate(
        lambda r: np.exp(-0.15 * r * r) / (r * r),
        r_min=0.0,
        r_max=7.0,
        target="sm_120",
        n_intervals=256,
        dtype="float32",
        max_error_tol=2e-6,
    )
    assert surr_gauss.analysis.pole_order == 2
    assert surr_gauss.analysis.is_r2_smooth is True
    assert surr_gauss.decision.strategy == "r2_smem_hermite"
    assert surr_gauss.max_reconstructed_error < 2e-6

    # 4. Non-analytic sqrt(r^2) cusp at r_min == 0 automatically falls back to r_smem_hermite!
    surr_cusp = lower_singularity_surrogate(
        lambda r: np.exp(-0.5 * r) / r,
        r_min=0.0,
        r_max=6.0,
        target="sm_120",
        n_intervals=128,
        dtype="float32",
        max_error_tol=1e-5,
    )
    assert surr_cusp.analysis.pole_order == 1
    assert surr_cusp.analysis.is_r2_smooth is False
    assert surr_cusp.decision.strategy == "r_smem_hermite"


def test_pass2_auto_compress_mlip_and_mixed_precision_unlocks_bss_inline() -> None:
    """Verify Pass 2 automatically compresses an uncompressed Bessel + 2-layer MLP
    radial MLIP with certified energy/force tolerances, synthesizes a mixed-precision
    plan, and automatically unlocks zero-HBM bss_inline_edge_fused CUDA lowering."""
    rcut = 5.0
    rng = np.random.default_rng(123)
    n_rbf = 8
    n_hid = 24
    n_out = 16  # 4 channels x 4 (1 + 3) angular basis
    centers = np.linspace(0.8, 4.6, n_rbf, dtype=np.float32)
    w1 = (rng.normal(scale=0.35, size=(n_rbf, n_hid))).astype(np.float32)
    b1 = (rng.normal(scale=0.05, size=(n_hid,))).astype(np.float32)
    w2 = (rng.normal(scale=0.25, size=(n_hid, n_out))).astype(np.float32)
    b2 = np.zeros((n_out,), dtype=np.float32)
    w_node = (rng.normal(scale=0.2, size=(4, n_out))).astype(np.float32)

    def uncompressed_radial_mlp_mlip(
        g: EdgeGraphInputs,
    ) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        one = ux * 0.0 + 1.0
        basis = tr.stack([one, ux, uy, uz], axis=-1)  # (E, 4)

        # Uncompressed 1D radial trunk: Gaussian RBF -> Linear -> tanh -> Linear * smooth cutoff
        dr = r[:, None] - tr.asarray(centers, dtype="float32")[None, :]
        rbf = tr.exp(-1.5 * dr * dr)
        h1 = tr.tanh(
            rbf @ tr.asarray(w1, dtype="float32") + tr.asarray(b1, dtype="float32")
        )
        rad_raw = h1 @ tr.asarray(w2, dtype="float32") + tr.asarray(b2, dtype="float32")
        u_c = tr.clip(r / rcut, 0.0, 1.0)
        env = (1.0 - u_c) * (1.0 - u_c) * (1.0 + 2.0 * u_c)
        rad = rad_raw * env[:, None]  # (E, 16)

        payload = tr.reshape(rad, (g.n_edges, 1, n_out)) * tr.reshape(
            basis, (g.n_edges, 4, 1)
        )
        acc = tr.scatter_add(
            tr.zeros((g.n_atoms, 4, n_out), dtype="float32"), g.dst_idx, payload, axis=0
        )
        atom_e = tr.sum(
            acc * acc * tr.asarray(w_node, dtype="float32")[None, :, :], axis=(1, 2)
        )
        return tr.sum(atom_e), atom_e

    report = auto_compress_edge_mlip(
        uncompressed_radial_mlp_mlip,
        rcut=rcut,
        species=("Si",),
        architecture="test-uncompressed-radial-mlp",
        edge_dtype="float32",
        trace_n_atoms=11,
        trace_n_edges=37,
        target="sm_120",
        target_energy_tol=1e-3,
        target_force_tol=5e-3,
        candidate_intervals=(64, 128, 256, 512),
    )
    assert report.compressed is True
    assert report.n_intervals in (64, 128, 256, 512)
    assert report.certified_energy_err <= 1e-3
    assert report.certified_force_max <= 5e-3
    assert report.spline_node_count >= 1
    assert report.precision_plan.recommended_gemm_precision in (
        "fp16",
        "bf16",
        "fp32",
        "fp64",
    )
    assert len(report.precision_plan.op_assignments) > 0

    # Key synergy: compiling the auto-compressed program automatically unlocks
    # BilinearSplineScatter + zero-HBM bss_inline_edge_fused CUDA codegen!
    bundle = compile_dynamic_program(
        report.traced.program,
        backend="cuda",
        dynamic_axes=report.traced.dynamic_axes,
        symbol_order=report.traced.symbol_order,
        weight_feeds=report.traced.weight_feeds,
        index_target_symbols=report.traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert bundle.manifest.get("csr_edge_fused") is True
    assert bundle.manifest.get("bss_inline_edge_fused") is True

    # Safety check: tiny cache budget forces safe fallback (compressed=False) instead of blowing cache.
    report_tiny = auto_compress_edge_mlip(
        uncompressed_radial_mlp_mlip,
        rcut=rcut,
        species=("Si",),
        edge_dtype="float32",
        trace_n_atoms=6,
        trace_n_edges=24,
        max_table_bytes=128,
    )
    assert report_tiny.compressed is False
    assert "cache budget" in report_tiny.reason


def test_pass3_general_edge_demat_analytical_and_feature_scatter() -> None:
    """Verify Pass 3 dematerializes 100% of E-axis HBM slots on non-BSS analytical
    pairwise and multi-channel continuous-filter scatter graphs."""
    rcut = 5.5

    # Case A: Direct analytical Morse pairwise potential (no spline, W=1, scalar bar_energy).
    def morse_fn(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        ex = tr.exp(-1.5 * (r - 2.6))
        u_raw = 0.35 * (ex * ex - 2.0 * ex)
        u_c = tr.clip(r / rcut, 0.0, 1.0)
        env = (1.0 - u_c) * (1.0 - u_c)
        e_ij = tr.where(r < rcut, 0.5 * u_raw * env, 0.0)
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, e_ij, axis=0
        )
        return tr.sum(atom_e), atom_e

    traced_morse, _ = trace_edge_mlip(
        morse_fn,
        rcut=rcut,
        species=("Cu",),
        architecture="test-morse-demat",
        edge_dtype="float32",
        trace_n_atoms=6,
        trace_n_edges=24,
        include_src_idx=False,
    )
    bundle_morse = compile_dynamic_program(
        traced_morse.program,
        backend="cuda",
        dynamic_axes=traced_morse.dynamic_axes,
        symbol_order=traced_morse.symbol_order,
        weight_feeds=traced_morse.weight_feeds,
        index_target_symbols=traced_morse.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert bundle_morse.manifest.get("edge_demat_fused") is True
    assert bundle_morse.manifest.get("csr_edge_fused") is True
    assert bundle_morse.manifest.get("edge_demat_saved_e_slots", 0) >= 5
    assert bundle_morse.manifest.get("edge_demat_saved_bytes_per_edge", 0) >= 64
    assert "edge_demat_fwd_csr" in bundle_morse.cuda_source
    assert "edge_demat_bwd_csr" in bundle_morse.cuda_source

    # Case B: Multi-channel (W=24 > 16 -> SMEM fwd path!) continuous-filter edge feature scatter + node readout.
    rng = np.random.default_rng(7)
    centers = np.linspace(1.0, 5.0, 8, dtype=np.float32)
    w_out = rng.normal(scale=0.15, size=(24,)).astype(np.float32)

    def cont_filter_scatter_fn(
        g: EdgeGraphInputs,
    ) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-12)
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        u_c = tr.clip(r / rcut, 0.0, 1.0)
        env = (1.0 - u_c) * (1.0 - u_c)
        cols = []
        for c in centers:
            g_c = tr.exp(-2.0 * (r - float(c)) * (r - float(c))) * env
            cols.extend([g_c * ux, g_c * uy, g_c * uz])
        msg_e = tr.stack(cols, axis=-1)  # (E, 24)
        node_h = tr.scatter_add(
            tr.zeros((g.n_atoms, 24), dtype="float32"), g.dst_idx, msg_e, axis=0
        )
        atom_e = tr.sum(
            tr.tanh(node_h) * node_h * tr.asarray(w_out, dtype="float32")[None, :],
            axis=-1,
        )
        return tr.sum(atom_e), atom_e

    traced_cf, _ = trace_edge_mlip(
        cont_filter_scatter_fn,
        rcut=rcut,
        species=("Si",),
        architecture="test-cf-demat-w24",
        edge_dtype="float32",
        trace_n_atoms=6,
        trace_n_edges=24,
        include_src_idx=False,
    )
    bundle_cf = compile_dynamic_program(
        traced_cf.program,
        backend="cuda",
        dynamic_axes=traced_cf.dynamic_axes,
        symbol_order=traced_cf.symbol_order,
        weight_feeds=traced_cf.weight_feeds,
        index_target_symbols=traced_cf.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert bundle_cf.manifest.get("edge_demat_fused") is True
    assert bundle_cf.manifest.get("csr_edge_fused") is True
    assert "smem_acc[" in bundle_cf.cuda_source
    assert bundle_cf.manifest.get("edge_demat_saved_bytes_per_edge", 0) >= 256

    # Also verify standalone synthesize_mixed_precision_plan works directly on traced_cf.
    mp = synthesize_mixed_precision_plan(
        traced_cf.program,
        {
            **traced_cf.weight_feeds,
            "edge_vec": np.full((24, 3), 1.2, dtype=np.float32),
            "dst_idx": np.arange(24, dtype=np.int64) % 6,
            "dst_type": np.zeros(6, dtype=np.int64),
            "dst_type_e": np.zeros(24, dtype=np.int64),
            "src_type_e": np.zeros(24, dtype=np.int64),
            "bar_energy": np.ones((), dtype=np.float32),
        },
        target="sm_120",
    )
    assert mp.target_arch == "sm_120"
    assert mp.max_adjoint_condition >= 1.0


def test_pass1_and_pass2_input_validation() -> None:
    """Verify strict validation of bad bounds and non-finite tolerances."""
    with pytest.raises(ValueError, match="finite"):
        lower_singularity_surrogate(lambda r: 1.0 / r, r_min=0.0, r_max=float("inf"))

    with pytest.raises(ValueError, match="target_force_tol"):
        auto_compress_edge_mlip(
            lambda g: tr_zero(g),
            rcut=4.0,
            species=("Ar",),
            target_force_tol=-1.0,
        )


def tr_zero(g: EdgeGraphInputs) -> SymbolicArray:
    return g.tracer.sum(g.edge_vec * 0.0)


def test_pass5_o_nd2_triplet_angular_factorization_to_o_e_bss() -> None:
    """Verify Pass 5 automatically reduces O(N * d^2) Stillinger-Weber 3-body angular
    double-sums into exact O(E) spherical-harmonic BSS (lmax=2, M=10 channels) that
    unlocks zero-HBM bss_inline_edge_fused CUDA lowering and matches brute-force O(N*d^2)."""
    from generative_compiler.mlip import (
        build_spatial_cell_list_csr,
        factorize_triplet_angular_to_o_e,
    )

    rcut = 3.77118
    sigma = 2.0951
    a_cut = 1.80
    gamma = 1.20
    lam_eps = 21.0 * 2.1683
    cos0 = -1.0 / 3.0

    def sw_w(r: np.ndarray) -> np.ndarray:
        rs = r / sigma
        mask = rs < (a_cut - 1e-4)
        denom = np.where(mask, rs - a_cut, -1.0)
        return np.where(mask, np.exp(gamma / denom), 0.0)

    def sw_dw(r: np.ndarray) -> np.ndarray:
        rs = r / sigma
        mask = rs < (a_cut - 1e-4)
        denom = np.where(mask, rs - a_cut, -1.0)
        w = np.where(mask, np.exp(gamma / denom), 0.0)
        return np.where(mask, w * (-gamma / (denom * denom)) / sigma, 0.0)

    def sw_ang(cos_t: np.ndarray) -> np.ndarray:
        return (cos_t - cos0) ** 2

    res = factorize_triplet_angular_to_o_e(
        sw_w,
        sw_ang,
        rcut=rcut,
        radial_dw_fn=sw_dw,
        prefactor=lam_eps,
        species=("Si",),
        max_lmax=8,
        angular_tol=1e-10,
        n_spline_intervals=256,
        edge_dtype="float32",
    )
    # Quadratic (cos - c0)^2 must auto-truncate at exact lmax=2 (10 basis channels: 1 + 9 Y_lm)!
    assert res.lmax == 2
    assert res.n_basis_channels == 10
    assert res.max_angular_approx_error < 1e-12

    # Compiling the O(E) factorized program automatically unlocks zero-HBM bss_inline_edge_fused!
    bundle = compile_dynamic_program(
        res.traced.program,
        backend="cuda",
        dynamic_axes=res.traced.dynamic_axes,
        symbol_order=res.traced.symbol_order,
        weight_feeds=res.traced.weight_feeds,
        index_target_symbols=res.traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert bundle.manifest.get("csr_edge_fused") is True
    assert bundle.manifest.get("bss_inline_edge_fused") is True

    # Exact energy parity against brute-force O(N * d^2) triplet double-loop on rattled Si cluster!
    rng = np.random.default_rng(7)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.35, 1.35, 1.35],
            [-1.35, -1.35, 1.35],
            [-1.35, 1.35, -1.35],
            [1.35, -1.35, -1.35],
            [2.70, 2.70, 0.0],
            [2.70, 0.0, 2.70],
            [0.0, 2.70, 2.70],
            [4.05, 1.35, 1.35],
            [1.35, 4.05, 1.35],
            [1.35, 1.35, 4.05],
        ],
        dtype=np.float64,
    )
    pos += rng.uniform(-0.15, 0.15, size=pos.shape)
    pos_ext, row_ptr, col_idx, _ = build_spatial_cell_list_csr(pos, rcut)
    # Brute-force O(N * d^2) reference
    e_ref = 0.0
    for i in range(len(pos)):
        nbrs = col_idx[row_ptr[i] : row_ptr[i + 1]]
        dr = pos_ext[nbrs] - pos[i]
        r = np.linalg.norm(dr, axis=-1)
        u = dr / r[:, None]
        w = sw_w(r)
        for a in range(len(nbrs)):
            for b in range(a + 1, len(nbrs)):
                ct = float(np.dot(u[a], u[b]))
                e_ref += lam_eps * w[a] * w[b] * ((ct - cos0) ** 2)

    # Evaluate O(E) factorized TensorIR program via compiled dynamic CPU runner (supports any N, E!)
    from generative_compiler.tensor.native_jit import compile_and_load

    dst_idx = np.repeat(np.arange(len(pos), dtype=np.int64), np.diff(row_ptr))
    evec = (pos_ext[col_idx] - pos_ext[dst_idx]).astype(np.float32)
    cpu_runner = compile_and_load(
        res.traced.program,
        backend="cpu",
        dynamic_axes=res.traced.dynamic_axes,
        symbol_order=res.traced.symbol_order,
        weight_feeds=res.traced.weight_feeds,
        index_target_symbols=res.traced.index_target_symbols,
    )
    out_e = cpu_runner.run(
        {
            "edge_vec": evec,
            "dst_idx": dst_idx,
            "dst_type": np.zeros(len(pos), dtype=np.int64),
            "dst_type_e": np.zeros(len(evec), dtype=np.int64),
            "src_type_e": np.zeros(len(evec), dtype=np.int64),
            "bar_energy": np.ones((), dtype=np.float32),
        },
        sym_extents={"N": len(pos)},
    )["energy"]
    assert (
        abs(float(np.asarray(out_e).reshape(-1)[0]) - e_ref) / max(abs(e_ref), 1.0)
        < 1e-4
    )


def test_pass4_spatial_cutoff_lowering_torch_and_jax_ir() -> None:
    """Verify pure Pass 4 (``O(N^2) -> O(N)`` spatial cutoff TensorIR lowering) on
    PyTorch FX and JAX Jaxpr graphs, including box inference, conservative force
    parity via TensorIR execution, Pass 3 CUDA codegen eligibility, and fail-closed
    rejection of triclinic 3x3 boxes and long-range 1/r interactions."""
    from generative_compiler.jax_jaxpr.lower import lower_jaxpr_to_tensor_ir
    from generative_compiler.mlip import (
        build_spatial_cell_list_csr,
        detect_all_pairs_spatial_cutoff,
        lower_all_pairs_o_n2_to_o_n,
    )
    from generative_compiler.tensor import Program, optimize
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
    from generative_compiler.tensor.native_jit import compile_and_load
    from generative_compiler.torch_fx.backend import lower_fx_to_tensor_ir

    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    rcut = 5.0
    box_l = 12.0

    def naive_torch_morse(pos: Any) -> Any:
        diff = pos[:, None, :] - pos[None, :, :]
        diff = diff - box_l * torch.floor(diff / box_l + 0.5)
        r2 = torch.sum(diff * diff, dim=-1)
        r = torch.sqrt(r2 + 1e-12)
        ex = torch.exp(-1.4 * (r - 2.5))
        u = 0.35 * (ex * ex - 2.0 * ex)
        uc = torch.clamp(r / rcut, 0.0, 1.0)
        env = (1.0 - uc) * (1.0 - uc)
        e_ij = torch.where(
            (r2 > 1e-10) & (r2 < rcut * rcut), u * env, torch.zeros_like(u)
        )
        return 0.5 * torch.sum(e_ij)

    def naive_jax_morse(pos: Any) -> Any:
        diff = pos[:, None, :] - pos[None, :, :]
        diff = diff - box_l * jnp.floor(diff / box_l + 0.5)
        r2 = jnp.sum(diff * diff, axis=-1)
        r = jnp.sqrt(r2 + 1e-12)
        ex = jnp.exp(-1.4 * (r - 2.5))
        u = 0.35 * (ex * ex - 2.0 * ex)
        uc = jnp.clip(r / rcut, 0.0, 1.0)
        env = (1.0 - uc) * (1.0 - uc)
        e_ij = jnp.where((r2 > 1e-10) & (r2 < rcut * rcut), u * env, 0.0)
        return 0.5 * jnp.sum(e_ij)

    rng = np.random.default_rng(42)
    gx, gy, gz = np.meshgrid(np.arange(3), np.arange(3), np.arange(3), indexing="ij")
    pos_small = (
        np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1) * 4.0
        + rng.uniform(-0.2, 0.2, (27, 3))
    ).astype(np.float32)

    p_ref = torch.tensor(pos_small, requires_grad=True)
    e_ref = float(naive_torch_morse(p_ref).detach())
    g_ref = torch.autograd.grad(naive_torch_morse(p_ref), p_ref)[0].detach().numpy()

    def _eval_traced_ir(
        traced: TracedMlipProgram, pos_np: np.ndarray
    ) -> tuple[float, np.ndarray]:
        runner = compile_and_load(
            traced.program,
            backend="cpu",
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            index_target_symbols=traced.index_target_symbols,
        )
        pos_ext, row_ptr, col_idx, owner = build_spatial_cell_list_csr(
            pos_np, rcut, box=np.full(3, box_l, dtype=np.float64)
        )
        n_loc = int(pos_np.shape[0])
        dst_idx = np.repeat(np.arange(n_loc, dtype=np.int64), np.diff(row_ptr))
        edge_vec = (pos_ext[col_idx] - pos_ext[dst_idx]).astype(np.float32)
        res = runner.run(
            {
                "edge_vec": edge_vec,
                "dst_idx": dst_idx,
                "bar_energy": np.ones((), dtype=np.float32),
            },
            sym_extents={"N": n_loc},
        )
        eg = np.asarray(res["edge_grad"], dtype=np.float64)
        grad_pos = np.zeros((n_loc, 3), dtype=np.float64)
        np.add.at(grad_pos, dst_idx, -eg)
        np.add.at(grad_pos, owner[col_idx], eg)
        return float(np.asarray(res["energy"]).reshape(-1)[0]), grad_pos

    # 1. PyTorch FX -> TensorIR -> Pass 4 O(N) lowering + Pass 3 CUDA AOT codegen
    prog_t, tr_t = lower_fx_to_tensor_ir(
        naive_torch_morse, (torch.tensor(pos_small[:12]),), input_names=("pos",)
    )
    traced_t, _, match_t = lower_all_pairs_o_n2_to_o_n(
        prog_t, weight_feeds=tr_t.weights
    )
    assert match_t.is_periodic is True
    assert abs(match_t.rcut - rcut) < 1e-5
    assert match_t.inferred_box == (12.0, 12.0, 12.0)
    e_got_t, g_got_t = _eval_traced_ir(traced_t, pos_small)
    assert abs(e_got_t - e_ref) / len(pos_small) < 1e-5
    assert float(np.sqrt(np.mean((g_got_t - g_ref) ** 2))) < 1e-4

    cuda_b = compile_dynamic_program(
        traced_t.program,
        backend="cuda",
        dynamic_axes=traced_t.dynamic_axes,
        symbol_order=traced_t.symbol_order,
        weight_feeds=traced_t.weight_feeds,
        index_target_symbols=traced_t.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert cuda_b.manifest.get("edge_demat_fused") is True

    # 2. JAX Jaxpr -> TensorIR -> Pass 4 O(N) lowering
    tr_j, out_j = lower_jaxpr_to_tensor_ir(
        naive_jax_morse, (jnp.asarray(pos_small[:12]),)
    )
    prog_j = optimize(Program({"out": out_j.node}))
    traced_j, _, match_j = lower_all_pairs_o_n2_to_o_n(
        prog_j, weight_feeds=tr_j.weights
    )
    assert match_j.is_periodic is True
    assert abs(match_j.rcut - rcut) < 1e-5
    assert match_j.inferred_box == (12.0, 12.0, 12.0)
    e_jref, g_jref = jax.value_and_grad(naive_jax_morse)(jnp.asarray(pos_small))
    e_got_j, g_got_j = _eval_traced_ir(traced_j, pos_small)
    assert abs(e_got_j - float(e_jref)) / len(pos_small) < 1e-5
    assert float(np.sqrt(np.mean((g_got_j - np.asarray(g_jref)) ** 2))) < 1e-4

    # 3. Fail-closed checks: triclinic 3x3 box MIC and long-range 1/r return None
    triclinic_box = jnp.array(
        [[12.0, 2.5, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]], dtype=jnp.float32
    )
    inv_tri = jnp.linalg.inv(triclinic_box)

    def manual_triclinic_morse(pos: Any) -> Any:
        raw = pos[:, None, :] - pos[None, :, :]
        diff = raw - jnp.round(raw @ inv_tri) @ triclinic_box
        r2 = jnp.sum(diff * diff, axis=-1)
        r = jnp.sqrt(r2 + 1e-12)
        ex = jnp.exp(-1.4 * (r - 2.5))
        u = 0.35 * (ex * ex - 2.0 * ex)
        e_ij = jnp.where((r2 > 1e-10) & (r2 < 25.0), u, 0.0)
        return 0.5 * jnp.sum(e_ij)

    tr_tri, out_tri = lower_jaxpr_to_tensor_ir(
        manual_triclinic_morse, (jnp.asarray(pos_small[:8]),)
    )
    assert (
        detect_all_pairs_spatial_cutoff(
            optimize(Program({"out": out_tri.node})), weight_feeds=tr_tri.weights
        )
        is None
    )

    def long_range_coulomb(pos: Any) -> Any:
        diff = pos[:, None, :] - pos[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        r = jnp.sqrt(r2 + 1e-8)
        e_ij = jnp.where(r2 > 1e-6, 1.0 / r, 0.0)
        return 0.5 * jnp.sum(e_ij)

    tr_lr, out_lr = lower_jaxpr_to_tensor_ir(
        long_range_coulomb, (jnp.asarray(pos_small[:8]),)
    )
    assert (
        detect_all_pairs_spatial_cutoff(
            optimize(Program({"out": out_lr.node})), weight_feeds=tr_lr.weights
        )
        is None
    )


def test_reviewer_regressions_and_training_mode_bypass() -> None:
    """Regression suite covering:
    1. Pass 1: exact rational TensorIR accuracy (no Fraction limit_denominator truncation)
       and SMEM-overflow occupancy returning 0.0.
    2. Pass 2: training-mode bypass (both ``training=True`` and ``fn.training=True``),
       plus real activation profiling in ``synthesize_mixed_precision_plan``.
    3. Pass 3: ``rcut_sq`` cutoff guard in emitted CUDA kernels and constant-seed AD
       (uniform_constants ``d_out_step``) without KeyError.
    """
    from generative_compiler.mlip import (
        auto_compress_edge_mlip,
        lower_singularity_surrogate,
        select_surrogate_strategy,
        synthesize_mixed_precision_plan,
    )
    from generative_compiler.mlip.spec import trace_edge_mlip
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        Program,
        TensorSpec,
        broadcast,
        constant,
        einsum,
        execute,
        input_tensor,
        reduce_sum,
        runtime_indexed_scatter_add,
    )
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

    # 1a. Pass 1 rational TensorIR accuracy (exact Fraction, no 1e-9 truncation!)
    alpha = 0.34
    r_max = 9.0

    def ewald_f(r: np.ndarray) -> np.ndarray:
        r_a = np.asarray(r, dtype=np.float64)
        e_vec = np.array([math.erfc(alpha * float(x)) for x in r_a], dtype=np.float64)
        return (
            e_vec
            + (2.0 * alpha / math.sqrt(math.pi)) * r_a * np.exp(-((alpha * r_a) ** 2))
        ) / (r_a**3)

    surr_rat = lower_singularity_surrogate(
        ewald_f,
        r_min=0.0,
        r_max=r_max,
        pole_order=3,
        pole_coeff=1.0,
        target="sm_120",
        prefer_zero_smem=True,
    )
    prog_rat, wf_rat = surr_rat.build_tensorir_program(n_edges=8)
    r_test = np.linspace(1.2, 8.5, 8, dtype=np.float64)
    ev = np.zeros((8, 3), dtype=np.float32)
    ev[:, 0] = r_test.astype(np.float32)
    out_ir = np.asarray(
        execute(prog_rat, {**wf_rat, "edge_vec": ev}).outputs["surrogate"],
        dtype=np.float64,
    )
    ref_vals = ewald_f(r_test)
    w_err_ir = float(np.max(np.abs((r_test**3) * (out_ir - ref_vals))))
    assert w_err_ir < 1e-4, f"Rational TensorIR accuracy degraded: {w_err_ir}"

    # 1b. Pass 1 SMEM overflow must report 0.0 occupancy and avoid unlaunchable SMEM table
    dec_ovf = select_surrogate_strategy(
        surr_rat.analysis,
        target="sm_120",
        existing_smem_bytes=200_000,  # exceeds shared_memory_per_sm
        n_intervals=256,
    )
    assert dec_ovf.predicted_occupancy == 0.0

    # 2a. Pass 2 training-mode bypass (explicit training=True and nn.Module-style .training=True)
    rng = np.random.default_rng(99)
    w1 = rng.normal(0.0, 0.3, (8, 16)).astype(np.float32)
    b1 = np.zeros(16, dtype=np.float32)
    w2 = rng.normal(0.0, 0.3, (16, 4)).astype(np.float32)
    b2 = np.zeros(4, dtype=np.float32)

    class _TrainableRadialMlip:
        def __init__(self, training: bool = False) -> None:
            self.training = training

        def __call__(self, g: EdgeGraphInputs) -> SymbolicArray:
            tr = g.tracer
            r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
            x = r / 5.0
            k = tr.asarray(np.arange(1, 9, dtype=np.float32), dtype="float32")
            feats = tr.sin(x[:, None] * (math.pi * k[None, :])) / (r[:, None] + 0.5)
            h = tr.tanh(
                feats @ tr.asarray(w1, dtype="float32")
                + tr.asarray(b1, dtype="float32")
            )
            h = h @ tr.asarray(w2, dtype="float32") + tr.asarray(b2, dtype="float32")
            env = (1.0 - x) * (1.0 - x)
            msg = h * env[:, None]
            agg = tr.scatter_add(
                tr.zeros((g.n_atoms, 4), dtype="float32"), g.dst_idx, msg, axis=0
            )
            return tr.sum(agg * agg)

    rep_flag = auto_compress_edge_mlip(
        _TrainableRadialMlip(training=False), rcut=5.0, species=("H",), training=True
    )
    assert rep_flag.compressed is False
    assert "training" in rep_flag.reason.lower()
    assert not any(
        nd.op == "cubic_spline_1d" for nd in rep_flag.traced.program.live_nodes
    )

    rep_mod = auto_compress_edge_mlip(
        _TrainableRadialMlip(training=True), rcut=5.0, species=("H",), training=False
    )
    assert rep_mod.compressed is False
    assert "training" in rep_mod.reason.lower()

    # 2b. Pass 2 mixed-precision planner actually profiles real activation magnitudes (FP16 overflow)
    e_sp = Index("e", IndexSpace("_array_extent_8", "matrix", 8))
    c_sp = Index("c", IndexSpace("_array_extent_4", "matrix", 4))
    o_sp = Index("o", IndexSpace("_array_extent_4", "matrix", 4))
    x_in = input_tensor("x", TensorSpec((e_sp, c_sp), dtype="float32", role="input"))
    w_in = input_tensor("w", TensorSpec((c_sp, o_sp), dtype="float32", role="input"))
    y_out = einsum("ec,co->eo", x_in, w_in)
    en_out = reduce_sum(y_out, axes=(0, 1))
    prog_mp = Program({"energy": en_out})
    mp_huge = synthesize_mixed_precision_plan(
        prog_mp,
        {"x": np.full((8, 4), 1e5, dtype=np.float32), "w": np.eye(4, dtype=np.float32)},
        target="sm_120",
        target_energy_tol=1e-2,
        target_force_tol=1e-2,
    )
    # Activation max_abs = 1e5 > 2e4 FP16 ceiling -> MUST NOT pick fp16!
    assert mp_huge.recommended_gemm_precision != "fp16"

    # 3. Pass 3: constant-seed AD (no bar_energy input) compiles without KeyError AND emits rcut_sq guard!
    def simple_pair_fn(g: EdgeGraphInputs) -> SymbolicArray:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        u = tr.exp(-0.5 * r2)
        return tr.sum(
            tr.scatter_add(
                tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, u, axis=0
            )
        )

    tr_p3, _ = trace_edge_mlip(
        simple_pair_fn, rcut=5.0, species=("Ar",), edge_dtype="float32"
    )
    b_p3 = compile_dynamic_program(
        tr_p3.program,
        backend="cuda",
        dynamic_axes=tr_p3.dynamic_axes,
        symbol_order=tr_p3.symbol_order,
        weight_feeds=tr_p3.weight_feeds,
        index_target_symbols=tr_p3.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert b_p3.manifest.get("edge_demat_fused") is True
    assert "r2 < rcut_sq" in b_p3.cuda_source
    # Also test constant-seed AD (d_out in uniform_constants) without KeyError!
    from fractions import Fraction

    from generative_compiler.tensor import exp as _exp
    from generative_compiler.tensor import multiply as _mul
    from generative_compiler.tensor.ir import runtime_indexed_select as _ris

    e_sp2 = Index("e", IndexSpace("_array_extent_37", "matrix", 37))
    n_sp2 = Index("n", IndexSpace("_array_extent_11", "matrix", 11))
    d_sp2 = Index("d", IndexSpace("_array_extent_3", "matrix", 3))
    ev2 = input_tensor(
        "edge_vec",
        TensorSpec(
            (e_sp2, d_sp2), dtype="float32", role="parameter", differentiable=True
        ),
    )
    di2 = input_tensor("dst_idx", TensorSpec((e_sp2,), dtype="int64", role="input"))
    r2_2 = reduce_sum(_mul(ev2, ev2), axes=(1,))
    half_neg = broadcast(
        constant((Fraction(-1, 2),), TensorSpec((), dtype="float32", role="constant")),
        (e_sp2,),
        (),
    )
    u2 = _exp(_mul(r2_2, half_neg))
    ae2 = runtime_indexed_scatter_add(u2, ((0, di2),), (n_sp2,))
    tot2 = reduce_sum(ae2, axes=(0,))
    # Uniform constant N-axis d_out = broadcast(1.0, (N,)) gathered via runtime_indexed_select!
    d_out_const = broadcast(
        constant((Fraction(1, 1),), TensorSpec((), dtype="float32", role="constant")),
        (n_sp2,),
        (),
    )
    d_u2 = _ris(d_out_const, ((0, di2),), e_sp2)
    eg2 = _mul(ev2, broadcast(_mul(d_u2, u2), (e_sp2, d_sp2), (0,)))
    comb2 = Program({"energy": tot2, "edge_grad": eg2})
    b_const = compile_dynamic_program(
        comb2,
        backend="cuda",
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert b_const.manifest.get("edge_demat_fused") is True
    assert "r2 < rcut_sq" in b_const.cuda_source
