"""Tests for the engine-agnostic Bonded Topology IR Compiler (AD + CSE + sincos + CPU/CUDA)."""

from __future__ import annotations

import ctypes
import shutil
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.mlip.bonded_topology import (
    BondedTermSpec,
    bond_angle_cross_spec,
    compile_bonded_topology_bundle,
    differentiate_bonded_term_ir,
    emit_bonded_topology_source,
    harmonic_angle_spec,
    harmonic_bond_spec,
    harmonic_improper_spec,
    morse_bond_spec,
    periodic_dihedral_spec,
    quartic_bond_spec,
    ryckaert_bellemans_spec,
)
from generative_compiler.tensor.ir import add, constant, cos, input_tensor, multiply
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec

if TYPE_CHECKING:
    from pathlib import Path


def _triclinic_h_and_inv(
    h6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build upper-triangular H (3x3), its inverse H^{-1}, and packed hinv6."""
    lx, ly, lz, xy, xz, yz = (float(v) for v in h6)
    h_mat = np.array([[lx, xy, xz], [0.0, ly, yz], [0.0, 0.0, lz]], dtype=np.float64)
    hinv = np.linalg.inv(h_mat)
    hinv6 = np.array(
        [hinv[0, 0], hinv[1, 1], hinv[2, 2], hinv[0, 1], hinv[0, 2], hinv[1, 2]],
        dtype=np.float64,
    )
    return h_mat, hinv, hinv6


def _call_cpu_kernel(
    lib: ctypes.CDLL,
    sym: str,
    *,
    atoms: np.ndarray,
    params: np.ndarray,
    pos: np.ndarray,
    h6: np.ndarray,
    hinv6: np.ndarray,
    pbc_mask: int,
    spfp: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    fn = getattr(lib, sym)
    f_dtype = np.float32 if spfp else np.float64
    f_ptr_t = ctypes.POINTER(ctypes.c_float if spfp else ctypes.c_double)
    fn.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        f_ptr_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int

    n_terms = int(atoms.shape[0])
    atoms_c = np.ascontiguousarray(atoms, dtype=np.int32)
    params_c = np.ascontiguousarray(params, dtype=np.float64)
    pos_c = np.ascontiguousarray(pos, dtype=np.float64)
    h6_c = np.ascontiguousarray(h6, dtype=np.float64)
    hinv6_c = np.ascontiguousarray(hinv6, dtype=np.float64)
    forces = np.zeros_like(pos_c, dtype=f_dtype)
    pe = np.zeros(1, dtype=np.float64)
    vir6 = np.zeros(6, dtype=np.float64)

    rc = fn(
        n_terms,
        h6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        hinv6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pbc_mask,
        atoms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        params_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        forces.ctypes.data_as(f_ptr_t),
        pe.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vir6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
    )
    assert rc == 0
    return float(pe[0]), forces.astype(np.float64), vir6


def _custom_cosine_angle_spec() -> BondedTermSpec:
    """User-defined 3-body cosine-squared angle: ``E = 0.5 * k * (cos(theta) - c0)^2``."""
    theta = input_tensor(
        "theta", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    k = input_tensor("k", TensorSpec((), dtype="float64", role="input"))
    c0 = input_tensor("c0", TensorSpec((), dtype="float64", role="input"))
    diff = add(cos(theta), c0, coefficients=(1, -1))
    half = constant(Fraction(1, 2), TensorSpec((), dtype="float64", role="constant"))
    e = multiply(multiply(half, k), multiply(diff, diff))
    return BondedTermSpec(
        name="cosine_angle",
        kind="angle3",
        param_names=("k", "c0"),
        energy_program=Program({"energy": e}),
    )


def test_bonded_ir_compiler_passes_dead_zero_pruning_and_sincos_fusion() -> None:
    """Verify real IR AD dead-zero branch pruning, CUDA sincos/sincosf pairing, and zero engine coupling."""
    # 1. Pure angular potential must prune dE/dr1 and dE/dr2 to zero; cross term keeps all 3.
    ang_ir = differentiate_bonded_term_ir(harmonic_angle_spec())
    assert ang_ir.active_grads == ("theta",)

    cross_ir = differentiate_bonded_term_ir(bond_angle_cross_spec())
    assert cross_ir.active_grads == ("r1", "r2", "theta")

    # 2. Periodic dihedral & harmonic improper share sin(arg) + cos(arg) -> CUDA sincos/sincosf fusion.
    cuda_src, _, n_sincos = emit_bonded_topology_source(
        (
            harmonic_bond_spec(),
            harmonic_angle_spec(),
            bond_angle_cross_spec(),
            periodic_dihedral_spec(),
            harmonic_improper_spec(),
        ),
        target="cuda",
        precisions=("fp64", "spfp"),
    )
    # 2 terms x 2 precisions = 4 fused sincos/sincosf calls.
    assert n_sincos >= 4
    assert "sincos(" in cuda_src
    assert "sincosf(" in cuda_src
    # Strictly engine-agnostic: zero downstream engine types/constants.
    for forbidden in ("GmdBox", "generativemd", "kMvv2e", "kCoulombEvAng"):
        assert forbidden not in cuda_src


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++ for CPU AOT test")
def test_compiled_cpu_bonded_terms_match_finite_difference_forces_and_virials(
    tmp_path: Path,
) -> None:
    """Compile all 8 built-in + 1 custom bonded IRs to native CPU .so and verify FD forces & virials."""
    specs = (
        harmonic_bond_spec(),
        quartic_bond_spec(),
        morse_bond_spec(),
        harmonic_angle_spec(),
        bond_angle_cross_spec(),
        _custom_cosine_angle_spec(),
        periodic_dihedral_spec(),
        harmonic_improper_spec(),
        ryckaert_bellemans_spec(),
    )
    art = compile_bonded_topology_bundle(
        specs,
        tmp_path,
        target="cpp",
        precisions=("fp64", "spfp"),
        symbol_prefix="test_bonded",
    )
    assert art.so_path.is_file()
    lib = ctypes.CDLL(str(art.so_path))

    # Non-trivial triclinic box + well-conditioned molecular coordinates spanning periodic boundaries.
    h6 = np.array([12.5, 11.8, 13.1, 1.4, -0.9, 1.1], dtype=np.float64)
    h_mat, _, hinv6 = _triclinic_h_and_inv(h6)
    rng = np.random.default_rng(20270102)
    # 8 atoms forming 2 distinct 4-atom chains; shift some across periodic boundaries to test MIC.
    base_pos = np.array(
        [
            [0.2, 0.3, 0.4],
            [1.6, 0.5, 0.7],
            [2.4, 1.8, 1.1],
            [3.7, 2.2, 0.3],
            [12.1, 11.5, 12.8],
            [13.4, 11.9, 13.2],
            [14.3, 13.0, 12.6],
            [15.6, 12.7, 13.7],
        ],
        dtype=np.float64,
    )
    base_pos += rng.uniform(-0.08, 0.08, size=base_pos.shape)

    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "harmonic_bond",
            np.array([[0, 1], [1, 2], [4, 5]], dtype=np.int32),
            np.array([[18.5, 1.45], [22.0, 1.52], [15.0, 1.38]], dtype=np.float64),
        ),
        (
            "quartic_bond",
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array(
                [[1.42, 14.0, -3.5, 2.2], [1.35, 11.0, -2.1, 1.7]], dtype=np.float64
            ),
        ),
        (
            "morse_bond",
            np.array([[0, 1], [5, 6]], dtype=np.int32),
            np.array([[4.2, 1.9, 1.40], [3.5, 1.7, 1.48]], dtype=np.float64),
        ),
        (
            "harmonic_angle",
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array([[6.4, 1.91], [5.1, 2.04]], dtype=np.float64),
        ),
        (
            "bond_angle_cross",
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array(
                [[1.45, 1.52, 1.91, 2.3, -1.7], [1.38, 1.50, 2.04, 1.8, 2.1]],
                dtype=np.float64,
            ),
        ),
        (
            "cosine_angle",
            np.array([[0, 1, 2], [5, 6, 7]], dtype=np.int32),
            np.array([[7.2, -0.33], [4.8, -0.45]], dtype=np.float64),
        ),
        (
            "periodic_dihedral",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array(
                [[1.4, 3.0, 0.35], [0.9, 2.0, 3.141592653589793]], dtype=np.float64
            ),
        ),
        (
            "harmonic_improper",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array([[8.5, 0.25], [6.0, -0.40]], dtype=np.float64),
        ),
        (
            "ryckaert_bellemans",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array(
                [
                    [0.8, 1.2, -0.6, 0.4, -0.25, 0.15],
                    [0.5, -0.9, 0.7, -0.3, 0.2, -0.1],
                ],
                dtype=np.float64,
            ),
        ),
    ]

    eps_x = 1e-6
    eps_s = 1e-6
    for name, atoms, params in cases:
        sym_fp64 = f"test_bonded_{name}_fp64"
        sym_spfp = f"test_bonded_{name}_spfp"

        pe, f_ana, vir_ana = _call_cpu_kernel(
            lib,
            sym_fp64,
            atoms=atoms,
            params=params,
            pos=base_pos,
            h6=h6,
            hinv6=hinv6,
            pbc_mask=7,
            spfp=False,
        )

        # 1. Newton's 3rd law: sum of forces must vanish to FP64 precision.
        np.testing.assert_allclose(
            f_ana.sum(axis=0),
            np.zeros(3),
            atol=1e-12,
            err_msg=f"{name}: net force != 0",
        )

        # 2. Central finite-difference forces F = -dE/dr.
        f_fd = np.zeros_like(base_pos)
        for a in range(base_pos.shape[0]):
            for d in range(3):
                p_plus = base_pos.copy()
                p_minus = base_pos.copy()
                p_plus[a, d] += eps_x
                p_minus[a, d] -= eps_x
                ep, _, _ = _call_cpu_kernel(
                    lib,
                    sym_fp64,
                    atoms=atoms,
                    params=params,
                    pos=p_plus,
                    h6=h6,
                    hinv6=hinv6,
                    pbc_mask=7,
                )
                em, _, _ = _call_cpu_kernel(
                    lib,
                    sym_fp64,
                    atoms=atoms,
                    params=params,
                    pos=p_minus,
                    h6=h6,
                    hinv6=hinv6,
                    pbc_mask=7,
                )
                f_fd[a, d] = -(ep - em) / (2.0 * eps_x)
        np.testing.assert_allclose(
            f_ana, f_fd, rtol=1e-7, atol=1e-8, err_msg=f"{name}: force FD mismatch"
        )

        # 3. Exact 6-component molecular virial W_ab = -dE/d(eps_ab) under affine cell strain
        #    r' = (I + eps) r, H' = (I + eps) H (symmetric strain probes W_xx..W_yz).
        strain_pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        vir_fd = np.zeros(6, dtype=np.float64)
        for idx_v, (a, b) in enumerate(strain_pairs):

            def _eval_strain(delta: float) -> float:
                s_mat = np.eye(3, dtype=np.float64)
                if a == b:
                    s_mat[a, a] += delta
                else:
                    s_mat[a, b] += 0.5 * delta
                    s_mat[b, a] += 0.5 * delta
                # QR-align strained H back to upper-triangular cell matrix (rigid rotation invariance).
                h_str = s_mat @ h_mat
                q_rot, r_tri = np.linalg.qr(h_str)
                signs = np.sign(np.diag(r_tri))
                signs[signs == 0.0] = 1.0
                q_rot = q_rot * signs[None, :]
                r_tri = r_tri * signs[:, None]
                pos_str = (base_pos @ s_mat.T) @ q_rot
                h6_s = np.array(
                    [
                        r_tri[0, 0],
                        r_tri[1, 1],
                        r_tri[2, 2],
                        r_tri[0, 1],
                        r_tri[0, 2],
                        r_tri[1, 2],
                    ],
                    dtype=np.float64,
                )
                _, _, hinv6_s = _triclinic_h_and_inv(h6_s)
                e_s, _, _ = _call_cpu_kernel(
                    lib,
                    sym_fp64,
                    atoms=atoms,
                    params=params,
                    pos=pos_str,
                    h6=h6_s,
                    hinv6=hinv6_s,
                    pbc_mask=7,
                )
                return e_s

            e_p = _eval_strain(eps_s)
            e_m = _eval_strain(-eps_s)
            vir_fd[idx_v] = -(e_p - e_m) / (2.0 * eps_s)

        np.testing.assert_allclose(
            vir_ana, vir_fd, rtol=1e-6, atol=1e-7, err_msg=f"{name}: virial FD mismatch"
        )

        # 4. Triclinic PBC wrap invariance (shifting atoms by integer lattice vectors).
        shifts = rng.integers(-2, 3, size=(base_pos.shape[0], 3))
        pos_wrapped = base_pos + shifts @ h_mat.T
        pe_w, f_w, vir_w = _call_cpu_kernel(
            lib,
            sym_fp64,
            atoms=atoms,
            params=params,
            pos=pos_wrapped,
            h6=h6,
            hinv6=hinv6,
            pbc_mask=7,
        )
        np.testing.assert_allclose(pe_w, pe, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f_w, f_ana, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(vir_w, vir_ana, rtol=1e-12, atol=1e-12)

        # 5. SPFP precision parity against FP64 oracle.
        pe_sp, f_sp, vir_sp = _call_cpu_kernel(
            lib,
            sym_spfp,
            atoms=atoms,
            params=params,
            pos=base_pos,
            h6=h6,
            hinv6=hinv6,
            pbc_mask=7,
            spfp=True,
        )
        np.testing.assert_allclose(
            pe_sp, pe, rtol=1e-5, atol=1e-5, err_msg=f"{name}: SPFP PE"
        )
        np.testing.assert_allclose(
            f_sp, f_ana, rtol=1e-4, atol=1e-4, err_msg=f"{name}: SPFP F"
        )
        np.testing.assert_allclose(
            vir_sp, vir_ana, rtol=1e-4, atol=1e-4, err_msg=f"{name}: SPFP vir"
        )


def _has_cuda_device_and_nvcc() -> bool:
    if shutil.which("nvcc") is None:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(
    not _has_cuda_device_and_nvcc() or shutil.which("g++") is None,
    reason="Requires visible CUDA GPU, nvcc, and g++",
)
def test_compiled_cuda_bonded_bundle_matches_cpu_oracle_on_gpu(
    tmp_path: Path,
) -> None:
    """Compile all 9 bonded IRs to CUDA FP64 & SPFP .so and verify real-GPU parity vs CPU oracle."""
    import torch

    specs = (
        harmonic_bond_spec(),
        quartic_bond_spec(),
        morse_bond_spec(),
        harmonic_angle_spec(),
        bond_angle_cross_spec(),
        _custom_cosine_angle_spec(),
        periodic_dihedral_spec(),
        harmonic_improper_spec(),
        ryckaert_bellemans_spec(),
    )
    cpu_art = compile_bonded_topology_bundle(
        specs, tmp_path / "cpu", target="cpp", precisions=("fp64",), symbol_prefix="bc"
    )
    cuda_art = compile_bonded_topology_bundle(
        specs,
        tmp_path / "cuda",
        target="cuda",
        precisions=("fp64", "spfp"),
        symbol_prefix="bg",
        cuda_archs=("89", "90-virtual"),
    )
    assert cuda_art.sincos_fused_count >= 4
    cpu_lib = ctypes.CDLL(str(cpu_art.so_path))
    gpu_lib = ctypes.CDLL(str(cuda_art.so_path))

    h6 = np.array([12.5, 11.8, 13.1, 1.4, -0.9, 1.1], dtype=np.float64)
    _, _, hinv6 = _triclinic_h_and_inv(h6)
    base_pos = np.array(
        [
            [0.2, 0.3, 0.4],
            [1.6, 0.5, 0.7],
            [2.4, 1.8, 1.1],
            [3.7, 2.2, 0.3],
            [12.1, 11.5, 12.8],
            [13.4, 11.9, 13.2],
            [14.3, 13.0, 12.6],
            [15.6, 12.7, 13.7],
        ],
        dtype=np.float64,
    )
    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "harmonic_bond",
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array([[18.5, 1.45], [15.0, 1.38]], dtype=np.float64),
        ),
        (
            "quartic_bond",
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array(
                [[1.42, 14.0, -3.5, 2.2], [1.35, 11.0, -2.1, 1.7]], dtype=np.float64
            ),
        ),
        (
            "morse_bond",
            np.array([[0, 1], [5, 6]], dtype=np.int32),
            np.array([[4.2, 1.9, 1.40], [3.5, 1.7, 1.48]], dtype=np.float64),
        ),
        (
            "harmonic_angle",
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array([[6.4, 1.91], [5.1, 2.04]], dtype=np.float64),
        ),
        (
            "bond_angle_cross",
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array(
                [[1.45, 1.52, 1.91, 2.3, -1.7], [1.38, 1.50, 2.04, 1.8, 2.1]],
                dtype=np.float64,
            ),
        ),
        (
            "cosine_angle",
            np.array([[0, 1, 2], [5, 6, 7]], dtype=np.int32),
            np.array([[7.2, -0.33], [4.8, -0.45]], dtype=np.float64),
        ),
        (
            "periodic_dihedral",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array(
                [[1.4, 3.0, 0.35], [0.9, 2.0, 3.141592653589793]], dtype=np.float64
            ),
        ),
        (
            "harmonic_improper",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array([[8.5, 0.25], [6.0, -0.40]], dtype=np.float64),
        ),
        (
            "ryckaert_bellemans",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array(
                [[0.8, 1.2, -0.6, 0.4, -0.25, 0.15], [0.5, -0.9, 0.7, -0.3, 0.2, -0.1]],
                dtype=np.float64,
            ),
        ),
    ]

    d_pos = torch.tensor(base_pos, dtype=torch.float64, device="cuda").contiguous()
    h6_c = np.ascontiguousarray(h6, dtype=np.float64)
    hinv6_c = np.ascontiguousarray(hinv6, dtype=np.float64)

    for name, atoms, params in cases:
        pe_ref, f_ref, vir_ref = _call_cpu_kernel(
            cpu_lib,
            f"bc_{name}_fp64",
            atoms=atoms,
            params=params,
            pos=base_pos,
            h6=h6,
            hinv6=hinv6,
            pbc_mask=7,
        )
        d_atoms = torch.tensor(atoms, dtype=torch.int32, device="cuda").contiguous()
        d_params = torch.tensor(params, dtype=torch.float64, device="cuda").contiguous()

        for prec, f_dt, rtol, atol in (
            ("fp64", torch.float64, 1e-11, 1e-11),
            ("spfp", torch.float32, 1e-4, 1e-4),
        ):
            d_f = torch.zeros(base_pos.shape, dtype=f_dt, device="cuda").contiguous()
            d_pe = torch.zeros(1, dtype=torch.float64, device="cuda").contiguous()
            d_vir = torch.zeros(6, dtype=torch.float64, device="cuda").contiguous()
            fn = getattr(gpu_lib, f"bg_{name}_{prec}")
            fn.argtypes = [
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int32,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            rc = fn(
                int(atoms.shape[0]),
                h6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                hinv6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                7,
                d_atoms.data_ptr(),
                d_params.data_ptr(),
                d_pos.data_ptr(),
                d_f.data_ptr(),
                d_pe.data_ptr(),
                d_vir.data_ptr(),
                None,
            )
            assert rc == 0
            torch.cuda.synchronize()
            np.testing.assert_allclose(
                float(d_pe.cpu().item()),
                pe_ref,
                rtol=rtol,
                atol=atol,
                err_msg=f"CUDA {prec} {name} PE",
            )
            np.testing.assert_allclose(
                d_f.cpu().numpy().astype(np.float64),
                f_ref,
                rtol=rtol,
                atol=atol,
                err_msg=f"CUDA {prec} {name} F",
            )
            np.testing.assert_allclose(
                d_vir.cpu().numpy(),
                vir_ref,
                rtol=rtol,
                atol=atol,
                err_msg=f"CUDA {prec} {name} vir",
            )
