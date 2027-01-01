"""Tests for domain-agnostic 3D particle-mesh and holonomic distance constraint compilers."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.tensor.constraint_kernel import (
    ConstraintSuiteSpec,
    emit_constraint_header,
)
from generative_compiler.tensor.particle_mesh import (
    ParticleMeshSpec,
    emit_particle_mesh_header,
)


def _has_cuda_device() -> bool:
    if shutil.which("nvcc") is None:
        return False
    for name in ("libcudart.so", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        cnt = ctypes.c_int(0)
        if lib.cudaGetDeviceCount(ctypes.byref(cnt)) == 0 and cnt.value > 0:
            return True
    return False


def _select_launcher() -> list[str]:
    for tool in ("sccache", "ccache"):
        resolved = shutil.which(tool)
        if resolved is not None:
            res = subprocess.run(
                [resolved, "--version"], capture_output=True, text=True, check=False
            )
            if res.returncode == 0:
                return [resolved]
    return []


def test_zero_domain_leak_particle_mesh_and_constraints() -> None:
    """Enforce zero domain/MD/chemistry nouns in particle_mesh and constraint_kernel."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_re = re.compile(
        r"\b(pme|ewald|coulomb|charge|charges|water|waters|settle|rattle|shake|"
        r"amber|forcefield|gromacs|openmm|lammps|GmdBox|generativemd|"
        r"kMvv2e|kCoulombEvAng|tip3p|tip4p|ch2|ch3|nh2|nh3|oh|hh)\b",
        re.IGNORECASE,
    )
    for rel in (
        "python/generative_compiler/tensor/particle_mesh.py",
        "python/generative_compiler/tensor/constraint_kernel.py",
    ):
        src = (repo_root / rel).read_text(encoding="utf-8")
        hits = forbidden_re.findall(src)
        assert not hits, f"Domain leak in {rel}: {hits}"


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++")
def test_constraint_header_cpu_execution_all_topologies(tmp_path: Path) -> None:
    """Verify rigid triangle + 1/2/3/4-edge distance-graph pos/vel projection on CPU."""
    hdr = emit_constraint_header(
        ConstraintSuiteSpec(precisions=("fp64", "fp32_local_frame")),
        namespace="test_cons",
    )
    (tmp_path / "cons.hpp").write_text(hdr, encoding="utf-8")

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "cons.hpp"

extern "C" int run_cons_cpu(
    int32_t n_tri, const int32_t* tri_idx, const double* tri_len,
    int32_t n_cl, const int32_t* cl_ptr, const int32_t* edge_idx, const double* edge_len,
    const double* masses, const double* inv_m, const double* h6, const double* hinv6,
    const double* x_prev, double* x, double* v, double* stress6,
    const double* x_ref, double drift_thresh_sq, int32_t* drift_flag) {
  test_cons::eval_rigid_triangle_pos_fp64(
      n_tri, 1, 0.002, 1.0, h6, hinv6, 7, nullptr,
      tri_idx, tri_len, masses, x_prev, x, v, stress6,
      x_ref, drift_thresh_sq, drift_flag, 2);
  test_cons::eval_rigid_triangle_vel_fp64(
      n_tri, h6, hinv6, 7, nullptr, tri_idx, inv_m, x, v);
  test_cons::eval_distance_graph_pos_fp64(
      n_cl, 1, 0.002, 1.0, 1e-11, 300, h6, hinv6, 7, nullptr,
      cl_ptr, edge_idx, edge_len, inv_m, x_prev, x, v, stress6);
  test_cons::eval_distance_graph_vel_fp64(
      n_cl, 1e-11, 300, h6, hinv6, 7, nullptr,
      cl_ptr, edge_idx, edge_len, inv_m, x, v);
  return 0;
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "cons_cpu.so"
    cmd = [
        *_select_launcher(),
        "g++",
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-o",
        str(so_path),
        str(driver),
        "-lm",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    lib = ctypes.CDLL(str(so_path))
    fn = lib.run_cons_cpu
    fn.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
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
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int

    # Build a system with:
    # - 1 rigid isosceles triangle (vertices 0,1,2)
    # - 1 single-edge cluster (vertices 3,4)
    # - 1 two-edge star cluster (center 5, leaves 6,7)
    # - 1 three-edge star cluster (center 8, leaves 9,10,11)
    # - 1 four-edge chain cluster (vertices 12-13-14-15-16)
    x_prev = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.9572, 1.0, 1.0],
            [0.7600, 1.9266, 1.0],  # exact triangle sides ~0.9572, 0.9572, 1.5139
            [4.0, 4.0, 4.0],
            [5.09, 4.0, 4.0],
            [7.0, 7.0, 7.0],
            [8.09, 7.0, 7.0],
            [6.63, 8.03, 7.0],
            [10.0, 10.0, 10.0],
            [11.09, 10.0, 10.0],
            [9.63, 11.03, 10.0],
            [9.63, 9.48, 10.89],
            [13.0, 2.0, 2.0],
            [14.1, 2.1, 2.0],
            [15.2, 2.0, 2.2],
            [16.3, 2.2, 2.1],
            [17.4, 2.0, 2.3],
        ],
        dtype=np.float64,
    )
    # Measure exact reference edge lengths from x_prev
    d01 = float(np.linalg.norm(x_prev[1] - x_prev[0]))
    d12 = float(np.linalg.norm(x_prev[2] - x_prev[1]))
    tri_idx = np.array([[0, 1, 2]], dtype=np.int32)
    tri_len = np.array([[d01, d12]], dtype=np.float64)

    edges = [
        (3, 4),
        (5, 6),
        (5, 7),
        (8, 9),
        (8, 10),
        (8, 11),
        (12, 13),
        (13, 14),
        (14, 15),
        (15, 16),
    ]
    cl_ptr = np.array([0, 1, 3, 6, 10], dtype=np.int32)
    edge_idx = np.array(edges, dtype=np.int32)
    edge_len = np.array(
        [float(np.linalg.norm(x_prev[j] - x_prev[i])) for i, j in edges],
        dtype=np.float64,
    )

    rng = np.random.default_rng(42)
    x = x_prev + rng.uniform(-0.025, 0.025, size=x_prev.shape)
    v = rng.uniform(-0.5, 0.5, size=x_prev.shape)
    inv_m = np.array(
        [1.0 / 16.0, 1.0, 1.0]
        + [1.0 / 12.0 if i in (3, 5, 8, 12, 14, 16) else 1.0 for i in range(3, 17)],
        dtype=np.float64,
    )
    masses = 1.0 / inv_m
    com_tri_before = (masses[0] * x[0] + masses[1] * x[1] + masses[2] * x[2]) / np.sum(
        masses[:3]
    )

    h6 = np.array([25.0, 25.0, 25.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hinv6 = np.array(
        [1.0 / 25.0, 1.0 / 25.0, 1.0 / 25.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    stress6 = np.zeros(6, dtype=np.float64)
    x_ref = x_prev.copy()
    x_ref[0] += np.array([0.5, 0.0, 0.0])  # trigger drift flag on vertex 0
    drift_flag = np.zeros(1, dtype=np.int32)

    rc = fn(
        1,
        tri_idx.ctypes.data,
        tri_len.ctypes.data,
        4,
        cl_ptr.ctypes.data,
        edge_idx.ctypes.data,
        edge_len.ctypes.data,
        masses.ctypes.data,
        inv_m.ctypes.data,
        h6.ctypes.data,
        hinv6.ctypes.data,
        x_prev.ctypes.data,
        x.ctypes.data,
        v.ctypes.data,
        stress6.ctypes.data,
        x_ref.ctypes.data,
        0.01,
        drift_flag.ctypes.data,
    )
    assert rc == 0
    assert int(drift_flag[0]) == 2  # bit 1 set

    # Rigid triangle lengths, COM invariance, and velocity orthogonality
    np.testing.assert_allclose(np.linalg.norm(x[1] - x[0]), d01, atol=1e-11)
    np.testing.assert_allclose(np.linalg.norm(x[2] - x[0]), d01, atol=1e-11)
    np.testing.assert_allclose(np.linalg.norm(x[2] - x[1]), d12, atol=1e-11)
    com_tri_after = (masses[0] * x[0] + masses[1] * x[1] + masses[2] * x[2]) / np.sum(
        masses[:3]
    )
    np.testing.assert_allclose(com_tri_after, com_tri_before, atol=1e-12)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert abs(float(np.dot(x[b] - x[a], v[b] - v[a]))) < 1e-11

    # All distance-graph edges (1-edge, 2-edge star, 3-edge star, 4-edge chain)
    for (i, j), d_tgt in zip(edges, edge_len, strict=True):
        np.testing.assert_allclose(np.linalg.norm(x[j] - x[i]), d_tgt, atol=1e-10)
        assert abs(float(np.dot(x[j] - x[i], v[j] - v[i]))) < 1e-10


@pytest.mark.skipif(not _has_cuda_device(), reason="Requires nvcc + live CUDA GPU")
def test_cuda_particle_mesh_and_constraints_real_gpu(tmp_path: Path) -> None:
    """Compile & execute both emitted headers on a real GPU and verify numerical invariants."""
    pm_hdr = emit_particle_mesh_header(ParticleMeshSpec(), namespace="test_pm")
    cons_hdr = emit_constraint_header(
        ConstraintSuiteSpec(precisions=("fp64", "fp32_local_frame")),
        namespace="test_cons",
    )
    (tmp_path / "pm.cuh").write_text(pm_hdr, encoding="utf-8")
    (tmp_path / "cons.cuh").write_text(cons_hdr, encoding="utf-8")

    cu_src = tmp_path / "gpu_test.cu"
    cu_src.write_text(
        r"""
#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include "pm.cuh"
#include "cons.cuh"

extern "C" int test_pm_energy_and_grad_gpu(
    int32_t n_pts, int32_t k0, int32_t k1, int32_t k2,
    double alpha, double prefactor,
    const double* h_h6, const double* h_hinv6, const double* h_orig3,
    const double* h_coords, const double* h_weights,
    double* h_energy_out, double* h_grad_fp64_out, float* h_grad_f32_out,
    double* h_field_out, double* h_fgrad_out) {
  const int32_t n_real = k0 * k1 * k2;
  const int32_t n_cplx = k0 * k1 * (k2 / 2 + 1);
  double *d_coords = nullptr, *d_weights = nullptr, *d_grid = nullptr;
  double *d_g64 = nullptr, *d_e = nullptr, *d_s6 = nullptr;
  double *d_phi = nullptr, *d_fg = nullptr, *d_b0 = nullptr, *d_b1 = nullptr, *d_b2 = nullptr;
  float *d_grid_f = nullptr, *d_g32 = nullptr, *d_b0_f = nullptr, *d_b1_f = nullptr, *d_b2_f = nullptr;
  cufftDoubleComplex* d_kgrid = nullptr;
  cufftComplex* d_kgrid_f = nullptr;

  cudaMalloc(&d_coords, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_weights, sizeof(double) * n_pts);
  cudaMalloc(&d_grid, sizeof(double) * n_real);
  cudaMalloc(&d_grid_f, sizeof(float) * n_real);
  cudaMalloc(&d_kgrid, sizeof(cufftDoubleComplex) * n_cplx);
  cudaMalloc(&d_kgrid_f, sizeof(cufftComplex) * n_cplx);
  cudaMalloc(&d_g64, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_g32, sizeof(float) * 3 * n_pts);
  cudaMalloc(&d_e, sizeof(double));
  cudaMalloc(&d_s6, sizeof(double) * 6);
  cudaMalloc(&d_phi, sizeof(double) * n_pts);
  cudaMalloc(&d_fg, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_b0, sizeof(double) * k0);
  cudaMalloc(&d_b1, sizeof(double) * k1);
  cudaMalloc(&d_b2, sizeof(double) * k2);
  cudaMalloc(&d_b0_f, sizeof(float) * k0);
  cudaMalloc(&d_b1_f, sizeof(float) * k1);
  cudaMalloc(&d_b2_f, sizeof(float) * k2);

  cudaMemcpy(d_coords, h_coords, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_weights, h_weights, sizeof(double) * n_pts, cudaMemcpyHostToDevice);

  // Build uniform unit B-spline moduli on host (pure spectral test: b2=1.0)
  double ones[64];
  float ones_f[64];
  for (int i = 0; i < 64; ++i) { ones[i] = 1.0; ones_f[i] = 1.0f; }
  cudaMemcpy(d_b0, ones, sizeof(double) * k0, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b1, ones, sizeof(double) * k1, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b2, ones, sizeof(double) * k2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b0_f, ones_f, sizeof(float) * k0, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b1_f, ones_f, sizeof(float) * k1, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b2_f, ones_f, sizeof(float) * k2, cudaMemcpyHostToDevice);

  cufftHandle fwd64, inv64, fwd32, inv32;
  cufftPlan3d(&fwd64, k0, k1, k2, CUFFT_D2Z);
  cufftPlan3d(&inv64, k0, k1, k2, CUFFT_Z2D);
  cufftPlan3d(&fwd32, k0, k1, k2, CUFFT_R2C);
  cufftPlan3d(&inv32, k0, k1, k2, CUFFT_C2R);

  // FP64 path
  cudaMemset(d_grid, 0, sizeof(double) * n_real);
  cudaMemset(d_g64, 0, sizeof(double) * 3 * n_pts);
  cudaMemset(d_e, 0, sizeof(double));
  cudaMemset(d_s6, 0, sizeof(double) * 6);
  test_pm::launch_spread_fp64(
      n_pts, k0, k1, k2, h_h6, h_hinv6, h_orig3, nullptr, nullptr,
      d_coords, d_weights, d_grid);
  cufftExecD2Z(fwd64, d_grid, d_kgrid);
  test_pm::launch_spectral_convolve_fp64(
      k0, k1, k2, h_h6, h_hinv6, nullptr, prefactor, alpha,
      d_b0, d_b1, d_b2, d_kgrid, d_e, d_s6);
  cufftExecZ2D(inv64, d_kgrid, d_grid);
  test_pm::launch_gather_grad_fp64_to_fp64(
      n_pts, k0, k1, k2, h_h6, h_hinv6, h_orig3, nullptr, nullptr,
      d_coords, d_weights, d_grid, d_g64);
  test_pm::launch_eval_field_and_grad_fp64(
      n_pts, k0, k1, k2, h_h6, h_hinv6, h_orig3,
      d_coords, d_grid, d_phi, d_fg);

  // FP32 path (test overwrite mode in fp32_to_fp32!)
  cudaMemset(d_grid_f, 0, sizeof(float) * n_real);
  cudaMemset(d_g32, 0x7f, sizeof(float) * 3 * n_pts);  // poison to verify overwrite!
  test_pm::launch_spread_fp32(
      n_pts, k0, k1, k2, h_h6, h_hinv6, h_orig3, nullptr, nullptr,
      d_coords, d_weights, d_grid_f);
  cufftExecR2C(fwd32, d_grid_f, d_kgrid_f);
  test_pm::launch_spectral_convolve_fp32(
      k0, k1, k2, h_h6, h_hinv6, nullptr, static_cast<float>(prefactor), static_cast<float>(alpha),
      d_b0_f, d_b1_f, d_b2_f, d_kgrid_f, nullptr, nullptr);
  cufftExecC2R(inv32, d_kgrid_f, d_grid_f);
  test_pm::launch_gather_grad_fp32_to_fp32(
      n_pts, k0, k1, k2, h_h6, h_hinv6, h_orig3, nullptr, nullptr,
      d_coords, d_weights, d_grid_f, d_g32);

  cudaDeviceSynchronize();
  cudaMemcpy(h_energy_out, d_e, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_grad_fp64_out, d_g64, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_grad_f32_out, d_g32, sizeof(float) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_field_out, d_phi, sizeof(double) * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_fgrad_out, d_fg, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);

  cufftDestroy(fwd64); cufftDestroy(inv64); cufftDestroy(fwd32); cufftDestroy(inv32);
  cudaFree(d_coords); cudaFree(d_weights); cudaFree(d_grid); cudaFree(d_grid_f);
  cudaFree(d_kgrid); cudaFree(d_kgrid_f); cudaFree(d_g64); cudaFree(d_g32);
  cudaFree(d_e); cudaFree(d_s6); cudaFree(d_phi); cudaFree(d_fg);
  cudaFree(d_b0); cudaFree(d_b1); cudaFree(d_b2);
  cudaFree(d_b0_f); cudaFree(d_b1_f); cudaFree(d_b2_f);
  return 0;
}

extern "C" int test_cons_gpu_spfp(
    int32_t n_tri, const int32_t* h_tri_idx, const double* h_tri_len,
    int32_t n_cl, const int32_t* h_cl_ptr, const int32_t* h_edge_idx, const double* h_edge_len,
    int32_t n_pts, const double* h_masses, const double* h_inv_m, const double* h_h6, const double* h_hinv6,
    const double* h_x_prev, double* h_x, double* h_v, int32_t* h_flag) {
  int32_t *d_tri_idx = nullptr, *d_cl_ptr = nullptr, *d_edge_idx = nullptr, *d_flag = nullptr;
  double *d_tri_len = nullptr, *d_edge_len = nullptr, *d_masses = nullptr, *d_inv_m = nullptr;
  double *d_xp = nullptr, *d_x = nullptr, *d_v = nullptr, *d_s6 = nullptr;
  cudaMalloc(&d_tri_idx, sizeof(int32_t) * 3 * n_tri);
  cudaMalloc(&d_tri_len, sizeof(double) * 2 * n_tri);
  cudaMalloc(&d_cl_ptr, sizeof(int32_t) * (n_cl + 1));
  const int32_t n_edges = h_cl_ptr[n_cl];
  cudaMalloc(&d_edge_idx, sizeof(int32_t) * 2 * n_edges);
  cudaMalloc(&d_edge_len, sizeof(double) * n_edges);
  cudaMalloc(&d_masses, sizeof(double) * n_pts);
  cudaMalloc(&d_inv_m, sizeof(double) * n_pts);
  cudaMalloc(&d_xp, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_x, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_v, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_s6, sizeof(double) * 6);
  cudaMalloc(&d_flag, sizeof(int32_t));

  cudaMemcpy(d_tri_idx, h_tri_idx, sizeof(int32_t) * 3 * n_tri, cudaMemcpyHostToDevice);
  cudaMemcpy(d_tri_len, h_tri_len, sizeof(double) * 2 * n_tri, cudaMemcpyHostToDevice);
  cudaMemcpy(d_cl_ptr, h_cl_ptr, sizeof(int32_t) * (n_cl + 1), cudaMemcpyHostToDevice);
  cudaMemcpy(d_edge_idx, h_edge_idx, sizeof(int32_t) * 2 * n_edges, cudaMemcpyHostToDevice);
  cudaMemcpy(d_edge_len, h_edge_len, sizeof(double) * n_edges, cudaMemcpyHostToDevice);
  cudaMemcpy(d_masses, h_masses, sizeof(double) * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_inv_m, h_inv_m, sizeof(double) * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_xp, h_x_prev, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, h_x, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_v, h_v, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemset(d_s6, 0, sizeof(double) * 6);
  cudaMemset(d_flag, 0, sizeof(int32_t));

  test_cons::launch_rigid_triangle_pos_fp32_local_frame(
      n_tri, 1, 0.002, 1.0, h_h6, h_hinv6, 7, nullptr,
      d_tri_idx, d_tri_len, d_masses, d_xp, d_x, d_v, d_s6,
      d_xp, 1e-6, nullptr, d_flag, 1);
  test_cons::launch_rigid_triangle_vel_fp32_local_frame(
      n_tri, h_h6, h_hinv6, 7, nullptr, d_tri_idx, d_inv_m, d_x, d_v);
  test_cons::launch_distance_graph_pos_fp32_local_frame(
      n_cl, 1, 0.002, 1.0, 1e-6, 100, h_h6, h_hinv6, 7, nullptr,
      d_cl_ptr, d_edge_idx, d_edge_len, d_inv_m, d_xp, d_x, d_v, d_s6);
  test_cons::launch_distance_graph_vel_fp32_local_frame(
      n_cl, 1e-6, 100, h_h6, h_hinv6, 7, nullptr,
      d_cl_ptr, d_edge_idx, d_edge_len, d_inv_m, d_x, d_v);

  cudaDeviceSynchronize();
  cudaMemcpy(h_x, d_x, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_v, d_v, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_flag, d_flag, sizeof(int32_t), cudaMemcpyDeviceToHost);

  cudaFree(d_tri_idx); cudaFree(d_tri_len); cudaFree(d_cl_ptr); cudaFree(d_edge_idx);
  cudaFree(d_edge_len); cudaFree(d_masses); cudaFree(d_inv_m); cudaFree(d_xp); cudaFree(d_x);
  cudaFree(d_v); cudaFree(d_s6); cudaFree(d_flag);
  return 0;
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "gpu_test.so"
    cmd = [
        *_select_launcher(),
        "nvcc",
        "-O3",
        "-std=c++17",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-gencode",
        "arch=compute_89,code=sm_89",
        "-gencode",
        "arch=compute_90,code=compute_90",
        "-o",
        str(so_path),
        str(cu_src),
        "-lcufft",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    lib = ctypes.CDLL(str(so_path))

    # 1. Verify particle-mesh gradient == -dE/dr via finite difference on real GPU!
    fn_pm = lib.test_pm_energy_and_grad_gpu
    fn_pm.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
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
    fn_pm.restype = ctypes.c_int

    h6 = np.array([12.0, 12.0, 12.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hinv6 = np.array(
        [1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    orig3 = np.zeros(3, dtype=np.float64)
    coords = np.array(
        [[1.3, 2.7, 4.1], [5.8, 3.2, 7.9], [9.1, 8.4, 2.2], [4.4, 9.7, 6.5]],
        dtype=np.float64,
    )
    weights = np.array(
        [0.8, -0.5, 0.0, -0.3], dtype=np.float64
    )  # includes 0.0 to test zeroing!

    def eval_pm(
        x_arr: np.ndarray,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        e_out = np.zeros(1, dtype=np.float64)
        g64 = np.zeros_like(x_arr, dtype=np.float64)
        g32 = np.zeros_like(x_arr, dtype=np.float32)
        phi = np.zeros(x_arr.shape[0], dtype=np.float64)
        fg = np.zeros_like(x_arr, dtype=np.float64)
        assert (
            fn_pm(
                x_arr.shape[0],
                16,
                16,
                16,
                0.32,
                14.3996,
                h6.ctypes.data,
                hinv6.ctypes.data,
                orig3.ctypes.data,
                x_arr.ctypes.data,
                weights.ctypes.data,
                e_out.ctypes.data,
                g64.ctypes.data,
                g32.ctypes.data,
                phi.ctypes.data,
                fg.ctypes.data,
            )
            == 0
        )
        return float(e_out[0]), g64, g32, phi, fg

    e0, g64, g32, phi, fg = eval_pm(coords)
    assert np.isfinite(e0) and e0 > 0.0
    # Zero-weight point must have exact zero gradient in both FP64 and overwritten FP32!
    np.testing.assert_allclose(g64[2], 0.0, atol=1e-15)
    np.testing.assert_allclose(g32[2], 0.0, atol=1e-15)
    # FP32 gather matches FP64 gather to FP32 precision
    np.testing.assert_allclose(g32.astype(np.float64), g64, rtol=2e-4, atol=2e-4)
    # Query field+grad matches w_i * field_grad == g64
    np.testing.assert_allclose(weights[:, None] * fg, g64, rtol=1e-12, atol=1e-12)
    # Energy == 0.5 * sum_i w_i * phi_i
    np.testing.assert_allclose(0.5 * float(np.dot(weights, phi)), e0, rtol=1e-12)
    # Central finite difference check on point 0 & 1
    eps = 1e-5
    for p in (0, 1):
        for ax in range(3):
            xp = coords.copy()
            xm = coords.copy()
            xp[p, ax] += eps
            xm[p, ax] -= eps
            ep, *_ = eval_pm(xp)
            em, *_ = eval_pm(xm)
            fd_g = -(ep - em) / (2.0 * eps)
            np.testing.assert_allclose(g64[p, ax], fd_g, rtol=1e-6, atol=1e-6)

    # 2. Verify fp32_local_frame constraints on real GPU (rigid triangle + 1/2/3-edge stars)
    fn_cons = lib.test_cons_gpu_spfp
    fn_cons.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn_cons.restype = ctypes.c_int

    x_prev = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.9572, 1.0, 1.0],
            [0.7600, 1.9266, 1.0],
            [4.0, 4.0, 4.0],
            [5.09, 4.0, 4.0],
            [7.0, 7.0, 7.0],
            [8.09, 7.0, 7.0],
            [6.63, 8.03, 7.0],
            [10.0, 10.0, 10.0],
            [11.09, 10.0, 10.0],
            [9.63, 11.03, 10.0],
            [9.63, 9.48, 10.89],
        ],
        dtype=np.float64,
    )
    d01 = float(np.linalg.norm(x_prev[1] - x_prev[0]))
    d12 = float(np.linalg.norm(x_prev[2] - x_prev[1]))
    tri_idx = np.array([[0, 1, 2]], dtype=np.int32)
    tri_len = np.array([[d01, d12]], dtype=np.float64)
    edges = [(3, 4), (5, 6), (5, 7), (8, 9), (8, 10), (8, 11)]
    cl_ptr = np.array([0, 1, 3, 6], dtype=np.int32)
    edge_idx = np.array(edges, dtype=np.int32)
    edge_len = np.array(
        [float(np.linalg.norm(x_prev[j] - x_prev[i])) for i, j in edges],
        dtype=np.float64,
    )
    rng = np.random.default_rng(7)
    x = x_prev + rng.uniform(-0.02, 0.02, size=x_prev.shape)
    v = rng.uniform(-0.4, 0.4, size=x_prev.shape)
    inv_m = np.array(
        [
            1.0 / 16.0,
            1.0,
            1.0,
            1.0 / 12.0,
            1.0,
            1.0 / 12.0,
            1.0,
            1.0,
            1.0 / 12.0,
            1.0,
            1.0,
            1.0,
        ],
        dtype=np.float64,
    )
    masses_g = 1.0 / inv_m
    h6_c = np.array([25.0, 25.0, 25.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hinv6_c = np.array(
        [1.0 / 25.0, 1.0 / 25.0, 1.0 / 25.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    flag = np.zeros(1, dtype=np.int32)

    assert (
        fn_cons(
            1,
            tri_idx.ctypes.data,
            tri_len.ctypes.data,
            3,
            cl_ptr.ctypes.data,
            edge_idx.ctypes.data,
            edge_len.ctypes.data,
            x_prev.shape[0],
            masses_g.ctypes.data,
            inv_m.ctypes.data,
            h6_c.ctypes.data,
            hinv6_c.ctypes.data,
            x_prev.ctypes.data,
            x.ctypes.data,
            v.ctypes.data,
            flag.ctypes.data,
        )
        == 0
    )
    np.testing.assert_allclose(np.linalg.norm(x[1] - x[0]), d01, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(x[2] - x[0]), d01, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(x[2] - x[1]), d12, atol=1e-5)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert abs(float(np.dot(x[b] - x[a], v[b] - v[a]))) < 1e-5
    for (i, j), d_tgt in zip(edges, edge_len, strict=True):
        np.testing.assert_allclose(np.linalg.norm(x[j] - x[i]), d_tgt, atol=1e-5)
        assert abs(float(np.dot(x[j] - x[i], v[j] - v[i]))) < 1e-5
