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
        "gmd_gen_ewald_rat44.cuh",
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

    # Generate files and verify --check passes.
    written = generate_amber_cuda_headers(tmp_path)
    assert len(written) == 3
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
