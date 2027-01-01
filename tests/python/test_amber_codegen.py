"""Tests for Mode A build-time AOT AMBER/GROMACS CUDA header generation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from generative_compiler.mlip.amber_codegen import (
    generate_amber_cuda_headers,
    main,
    render_amber_cuda_headers,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_render_and_generate_amber_cuda_headers_roundtrip_and_drift(
    tmp_path: Path,
) -> None:
    """Verify deterministic rendering, incremental mtime preservation, and --check drift."""
    rendered = render_amber_cuda_headers()
    assert set(rendered.keys()) == {
        "gmd_gen_bonded.cuh",
        "gmd_gen_cluster_nb.cuh",
        "gmd_gen_constraints.cuh",
        "gmd_gen_csr_nb.cuh",
        "gmd_gen_ewald_rat44.cuh",
        "gmd_gen_pme.cuh",
        "gmd_gen_water_nb.cuh",
    }

    # Check key symbols in each generated header.
    bonded = rendered["gmd_gen_bonded.cuh"]
    for sym in (
        "harmonic_bonds_kernel",
        "harmonic_angles_kernel",
        "periodic_dihedrals_kernel",
        "harmonic_bonds_spfp_kernel",
        "harmonic_angles_spfp_kernel",
        "periodic_dihedrals_spfp_kernel",
    ):
        assert sym in bonded

    ewald = rendered["gmd_gen_ewald_rat44.cuh"]
    assert "struct EwaldRat44" in ewald
    assert "eval_ewald_phi_r2_rat44_fp32" in ewald
    assert "fit_ewald_rat44_host" in ewald
    assert "__fdividef(num, den)" in ewald

    water = rendered["gmd_gen_water_nb.cuh"]
    assert "nonbonded_water8x8_spfp_kernel" in water
    assert "nonbonded_solute_water8x8_spfp_kernel" in water
    assert "decode_canon_pbc_shift_f32" in water
    assert "accum_virial6_cta" in water

    pme = rendered["gmd_gen_pme.cuh"]
    for sym in (
        "bspline4_weights_and_derivs(",
        "bspline4_weights_only_f32(",
        "bspline4_weights_and_derivs_f32(",
        "pme_spread_bspline4_spfp_kernel",
        "pme_build_influence_cache_spfp_kernel",
        "pme_reciprocal_convolution_cached_spfp_kernel",
        "pme_reciprocal_convolution_spfp_kernel",
        "pme_gather_forces_bspline4_spfp_kernel",
        "pme_gather_forces_bspline4_spfp_f32_kernel",
        "pme_spread_bspline4_kernel",
        "pme_reciprocal_convolution_kernel",
        "pme_gather_forces_bspline4_kernel",
        "pme_eval_phi_and_efield_at_sites_kernel",
        "pme_excluded_erf_correction_spfp_kernel",
        "pme_excluded_erf_correction_spfp_f32_kernel",
        "pme_excluded_erf_correction_kernel",
    ):
        assert sym in pme

    constraints = rendered["gmd_gen_constraints.cuh"]
    for sym in (
        "settle_positions_kernel",
        "settle_velocities_kernel",
        "settle_positions_spfp_kernel",
        "settle_velocities_spfp_kernel",
        "rattle_positions_kernel",
        "rattle_velocities_kernel",
        "rattle_positions_spfp_kernel",
        "rattle_velocities_spfp_kernel",
    ):
        assert sym in constraints

    csr_nb = rendered["gmd_gen_csr_nb.cuh"]
    for sym in (
        "kNbErfcTabN",
        "eval_erfc_gauss_fp64",
        "eval_erfc_gauss_fp32",
        "nonbonded_csr_dsf_kernel",
        "nonbonded_csr_dsf_spfp_kernel",
    ):
        assert sym in csr_nb

    cluster_nb = rendered["gmd_gen_cluster_nb.cuh"]
    assert "eval_erfc_gauss_reg_fp32" in cluster_nb
    assert "nonbonded_cluster8x8_spfp_kernel" in cluster_nb

    # Every generated header must have balanced braces (catches f-string template errors).
    for name, src in rendered.items():
        assert src.count("{") == src.count("}"), f"Unbalanced braces in {name}"

    # Generate files and verify --check passes.
    written = generate_amber_cuda_headers(tmp_path)
    assert len(written) == 7
    assert main(["--out-dir", str(tmp_path), "--check"]) == 0

    # Second write must be idempotent (does not touch unchanged files).
    mtimes_before = {p.name: p.stat().st_mtime_ns for p in written}
    generate_amber_cuda_headers(tmp_path)
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in written}
    assert mtimes_before == mtimes_after

    # Modifying a generated header must trigger drift failure in check_only / CLI --check.
    target_f = tmp_path / "gmd_gen_bonded.cuh"
    target_f.write_text(
        target_f.read_text(encoding="utf-8") + "// drift\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="out of date"):
        generate_amber_cuda_headers(tmp_path, check_only=True)
    assert main(["--out-dir", str(tmp_path), "--check"]) == 1
