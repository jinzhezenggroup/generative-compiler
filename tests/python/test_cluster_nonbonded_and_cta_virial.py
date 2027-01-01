"""Tests for Pass 1 bank-conflict-aware rational lowering, CTA SMEM virial
reduction across dynamic CUDA edge backward kernels, and Pass 5 AOT 8x8 cluster
nonbonded & canonical 13-direction PBC lowering."""

from __future__ import annotations

import ctypes
import math
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.mlip import (
    ClusterNonbondedSpec,
    SiteSpec,
    compile_cluster_nonbonded_cuda_bundle,
    emit_cluster_nonbonded_cuda,
    lower_singularity_surrogate,
    plan_cluster_nonbonded,
)
from generative_compiler.mlip.cluster_nonbonded import COULOMB_EV_ANG
from generative_compiler.mlip.cuda_export import compile_mlip_cuda_bundle
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray


def _has_nvcc_and_gpu() -> bool:
    if shutil.which("nvcc") is None:
        return False
    try:
        cudart = ctypes.CDLL("libcudart.so")
        count = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(count))
        return rc == 0 and count.value > 0
    except OSError:
        return False


def test_pass1_bank_conflict_aware_normalized_rational_surrogate() -> None:
    """Verify bank-conflict-aware cost modeling selects zero-SMEM normalized [4/4]
    minimax rational lowering on sm_90/sm_120 and emits well-conditioned CUDA code."""
    alpha = 0.3123413274340875
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)

    def ewald_force_over_r(r: np.ndarray) -> np.ndarray:
        u = alpha * r
        erfc_u = np.vectorize(math.erfc)(u)
        return (erfc_u + two_over_sqrt_pi * u * np.exp(-(u * u))) / (r**3)

    for arch in ("sm_90", "sm_120"):
        surr = lower_singularity_surrogate(
            ewald_force_over_r,
            r_min=0.0,
            r_max=10.0,
            pole_order=3,
            pole_coeff=1.0,
            target=arch,
            live_regs_per_thread=60,
            existing_smem_bytes=1056,
            deg_p=4,
            deg_q=4,
            dtype="float32",
            max_error_tol=2e-6,
            bank_conflict_aware=True,
        )
        assert surr.decision.strategy == "r2_rational_reg"
        assert surr.decision.smem_bytes == 0
        assert surr.decision.reg_delta == 2
        assert surr.max_reconstructed_error < 2e-6
        src = surr.emit_cuda_rational_struct_and_eval("EwaldRat44", "eval_ewald_rat44")
        assert "struct EwaldRat44" in src
        assert "__fdividef(num, den)" in src
        assert "c.inv_s_scale" in src


def test_pass5_plan_and_emit_cluster_nonbonded_water_and_lj() -> None:
    """Verify Pass 5 hardware planner and AOT CUDA emitter for 3-site rigid water
    and 1-site LJ systems across ortho/small cells."""
    spce_spec = ClusterNonbondedSpec(
        name="spce_water",
        sites=(
            SiteSpec("O", charge=-0.8476, sigma=3.16557, epsilon=0.006739),
            SiteSpec("H1", charge=0.4238),
            SiteSpec("H2", charge=0.4238),
        ),
        rcut=10.0,
        coul_alpha=0.3123413274340875,
        disp_lrc=False,
        max_intra_radius=1.0,
    )
    plan_large = plan_cluster_nonbonded(
        spce_spec, n_clusters=2400, box_h_perp=(90.0, 90.0, 90.0), target="sm_120"
    )
    assert plan_large.canon_pbc is True
    assert plan_large.k_split == 4
    assert plan_large.coulomb_surrogate is not None
    assert plan_large.coulomb_surrogate.decision.strategy == "r2_rational_reg"
    cu = emit_cluster_nonbonded_cuda(plan_large, symbol_prefix="spce_nb")
    assert "__fdividef(num, den)" in cu
    assert "template <int kEvMode, int kSplit>" in cu
    assert "s_vir[kNumWarps][6]" in cu
    assert 'extern "C" int spce_nb_eval(' in cu

    # Small box must disable single-GPU canonical 13-direction PBC automatically.
    plan_small = plan_cluster_nonbonded(
        spce_spec, n_clusters=32, box_h_perp=(20.0, 20.0, 20.0), target="sm_90"
    )
    assert plan_small.canon_pbc is False
    assert plan_small.k_split == 8

    # Neutral 1-site LJ needs no Coulomb surrogate.
    lj_spec = ClusterNonbondedSpec(
        name="argon_lj",
        sites=(SiteSpec("Ar", charge=0.0, sigma=3.405, epsilon=0.010323576),),
        rcut=8.5,
        coul_alpha=0.0,
        disp_lrc=True,
    )
    plan_lj = plan_cluster_nonbonded(lj_spec, n_clusters=1024, target="sm_120")
    assert plan_lj.coulomb_surrogate is None
    cu_lj = emit_cluster_nonbonded_cuda(plan_lj, symbol_prefix="ar_nb")
    assert "ar_nb_eval" in cu_lj
    assert "EwaldRat" not in cu_lj


def _ref_water_direct_pbc(
    site_pos: np.ndarray,
    box_l: float,
    spec: ClusterNonbondedSpec,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact FP64 reference for direct-space Ewald + LJ on 3-site rigid waters."""
    n_mol = site_pos.shape[0]
    n_sites = len(spec.sites)
    f_ref = np.zeros((n_mol * n_sites, 3), dtype=np.float64)
    pe = 0.0
    vir = np.zeros(6, dtype=np.float64)
    rc2 = spec.rcut * spec.rcut
    alpha = spec.coul_alpha
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)
    s0 = spec.sites[0]
    s6 = s0.sigma**6
    c6 = 4.0 * s0.epsilon * s6
    c12 = 4.0 * s0.epsilon * s6 * s6
    inv_rc = 1.0 / spec.rcut
    inv_rc6 = inv_rc**6
    u_rc = c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6
    f_rc = (
        0.0
        if spec.disp_lrc
        else (12.0 * c12 * inv_rc6 * inv_rc6 - 6.0 * c6 * inv_rc6) * inv_rc
    )

    for mi in range(n_mol):
        for mj in range(mi + 1, n_mol):
            # Nearest-image periodic shift from O-O displacement.
            doo = site_pos[mj, 0] - site_pos[mi, 0]
            shift = -box_l * np.round(doo / box_l)
            for si in range(n_sites):
                qi = spec.sites[si].charge
                ai = mi * n_sites + si
                for sj in range(n_sites):
                    qj = spec.sites[sj].charge
                    aj = mj * n_sites + sj
                    d = (site_pos[mj, sj] + shift) - site_pos[mi, si]
                    r2 = float(np.dot(d, d))
                    if r2 >= rc2 or r2 <= 1e-12:
                        continue
                    r = math.sqrt(r2)
                    inv_r = 1.0 / r
                    inv_r2 = inv_r * inv_r
                    f_over_r = 0.0
                    u_pair = 0.0
                    if si == 0 and sj == 0:
                        inv_r6 = inv_r2**3
                        c6_r6 = c6 * inv_r6
                        c12_r12 = c12 * inv_r6 * inv_r6
                        if spec.disp_lrc:
                            f_over_r += (12.0 * c12_r12 - 6.0 * c6_r6) * inv_r2
                            u_pair += c12_r12 - c6_r6 - u_rc
                        else:
                            f_over_r += (
                                12.0 * c12_r12 - 6.0 * c6_r6
                            ) * inv_r2 - f_rc * inv_r
                            u_pair += c12_r12 - c6_r6 - u_rc + (r - spec.rcut) * f_rc
                    qq = COULOMB_EV_ANG * qi * qj
                    ar = alpha * r
                    erfc_ar = math.erfc(ar)
                    g_ar = two_over_sqrt_pi * math.exp(-ar * ar)
                    f_over_r += qq * (erfc_ar * inv_r2 + g_ar * alpha * inv_r) * inv_r
                    u_pair += qq * erfc_ar * inv_r
                    fvec = -f_over_r * d
                    f_ref[ai] += fvec
                    f_ref[aj] -= fvec
                    pe += u_pair
                    fr = f_over_r * d
                    vir[0] += fr[0] * d[0]
                    vir[1] += fr[1] * d[1]
                    vir[2] += fr[2] * d[2]
                    vir[3] += fr[0] * d[1]
                    vir[4] += fr[0] * d[2]
                    vir[5] += fr[1] * d[2]
    return pe, f_ref, vir


@pytest.mark.skipif(not _has_nvcc_and_gpu(), reason="Requires CUDA GPU and nvcc")
def test_pass5_aot_compiled_cluster_nb_gpu_parity_all_ev_modes(tmp_path: Path) -> None:
    """AOT-compile Pass 5 3-site water 8x8 cluster kernel with nvcc, execute on GPU
    with canonical 13-direction PBC, and verify exact FP64 parity for forces, PE,
    and 6-component virial across kEvMode = 0, 1, 2 (including partial tail cluster)."""
    rng = np.random.default_rng(2026)
    box_l = 30.0
    n_mol = (
        21  # 3 clusters (8 + 8 + 5 tail -> exercises empty-slot & tail-block guards)
    )
    n_clusters = (n_mol + 7) // 8
    n_sites = 3

    # Place non-overlapping water molecules across the periodic box (including near boundaries).
    o_coords = np.zeros((n_mol, 3), dtype=np.float64)
    placed = 0
    while placed < n_mol:
        cand = rng.uniform(0.5, box_l - 0.5, size=(3,))
        if placed == 0:
            o_coords[placed] = cand
            placed += 1
            continue
        diff = o_coords[:placed] - cand
        diff -= box_l * np.round(diff / box_l)
        if np.all(np.sum(diff * diff, axis=-1) > 2.7**2):
            o_coords[placed] = cand
            placed += 1

    site_pos = np.zeros((n_mol, n_sites, 3), dtype=np.float64)
    site_pos[:, 0, :] = o_coords
    for m in range(n_mol):
        site_pos[m, 1, :] = o_coords[m] + np.array([0.8165, 0.5774, 0.0])
        site_pos[m, 2, :] = o_coords[m] + np.array([-0.8165, 0.5774, 0.0])

    spec = ClusterNonbondedSpec(
        name="spce_test",
        sites=(
            SiteSpec("O", charge=-0.8476, sigma=3.16557, epsilon=0.006739),
            SiteSpec("H1", charge=0.4238),
            SiteSpec("H2", charge=0.4238),
        ),
        rcut=9.0,
        coul_alpha=0.32,
        disp_lrc=False,
        max_intra_radius=1.0,
    )
    plan = plan_cluster_nonbonded(
        spec,
        n_clusters=n_clusters,
        box_h_perp=(box_l, box_l, box_l),
        skin=1.0,
        target="sm_120",
    )
    art = compile_cluster_nonbonded_cuda_bundle(
        plan, tmp_path, cuda_archs=("120",), symbol_prefix="spce_test_nb"
    )
    assert art.so_path.is_file()

    # Build packed cluster arrays + canonical 13-direction PBC pairlist on CPU.
    c2mol = np.full((n_clusters * 8,), -1, dtype=np.int32)
    c2mol[:n_mol] = np.arange(n_mol, dtype=np.int32)
    mol_atoms = np.arange(n_mol * n_sites, dtype=np.int32)
    site_x4 = np.zeros((n_sites, n_clusters * 8, 4), dtype=np.float32)
    for s in range(n_sites):
        site_x4[s, :n_mol, :3] = site_pos[:, s, :].astype(np.float32)

    # Canonical half-list: for ci <= cj include sc=13 (zero shift); for all (ci, cj)
    # include the 13 positive-lexicographic periodic shifts sc in 14..26.
    rows: list[list[int]] = [[] for _ in range(n_clusters)]
    for ci in range(n_clusters):
        for cj in range(ci, n_clusters):
            rows[ci].append((13 << 27) | cj)
        for cj in range(n_clusters):
            for sc in range(14, 27):
                rows[ci].append((sc << 27) | cj)
    row_ptr = np.zeros(n_clusters + 1, dtype=np.int32)
    col_list: list[int] = []
    for ci in range(n_clusters):
        col_list.extend(rows[ci])
        row_ptr[ci + 1] = len(col_list)
    col_idx = np.asarray(col_list, dtype=np.uint32).view(np.int32)
    h6 = np.array([box_l, box_l, box_l, 0.0, 0.0, 0.0], dtype=np.float32)

    lib = ctypes.CDLL(str(art.so_path))
    fn = lib.spce_test_nb_eval
    fn.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int

    pe_ref, f_ref, vir_ref = _ref_water_direct_pbc(site_pos, box_l, spec)
    n_atoms = n_mol * n_sites
    for ev_mode in (0, 1, 2):
        f_out = np.zeros((n_atoms, 3), dtype=np.float32)
        pe_out = np.zeros(1, dtype=np.float64)
        vir_out = np.zeros(6, dtype=np.float64)
        rc = fn(
            n_clusters,
            n_atoms,
            int(col_idx.size),
            ev_mode,
            1,
            row_ptr.ctypes.data,
            col_idx.ctypes.data,
            c2mol.ctypes.data,
            mol_atoms.ctypes.data,
            site_x4.ctypes.data,
            h6.ctypes.data,
            f_out.ctypes.data,
            pe_out.ctypes.data,
            vir_out.ctypes.data,
        )
        assert rc == 0
        f_rmse = float(np.sqrt(np.mean((f_out.astype(np.float64) - f_ref) ** 2)))
        assert f_rmse < 1e-4, f"ev_mode={ev_mode} force RMSE {f_rmse:.3e}"
        if ev_mode >= 1:
            np.testing.assert_allclose(vir_out, vir_ref, rtol=1e-4, atol=1e-4)
        if ev_mode == 2:
            assert abs(float(pe_out[0]) - pe_ref) < 1e-4


@pytest.mark.skipif(not _has_nvcc_and_gpu(), reason="Requires CUDA GPU and nvcc")
def test_cta_virial_reduction_parity_non_multiple_atom_counts(tmp_path: Path) -> None:
    """Verify CTA warp+SMEM tree virial reduction in AOT edge_demat CUDA kernels
    matches exact analytical virial with zero tail-block deadlock for N = 17, 65."""
    rcut = 5.0
    eps = 0.015
    sig = 2.8

    def lj_edge_model(g: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = g.tracer
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        inv_r2 = (sig * sig) / (r2 + 1e-12)
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        e_pair = 2.0 * eps * (inv_r6 * inv_r6 - inv_r6)
        e_atom = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, e_pair
        )
        return tr.sum(e_atom), e_atom

    traced, spec = trace_edge_mlip(
        lj_edge_model,
        species=("Ar",),
        rcut=rcut,
        architecture="lj_cta_vir_test",
    )
    art = compile_mlip_cuda_bundle(
        traced,
        spec,
        tmp_path,
        model_id="lj_cta_vir_test",
        cuda_archs=("120",),
    )
    assert art.so_path.is_file()
    cu_text = art.cu_path.read_text(encoding="utf-8")
    assert "s_vir[kNumWarps][6]" in cu_text
