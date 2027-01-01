"""Tests for domain-agnostic [4/4] rational surrogates and spatial tiled/CSR pair kernels."""

from __future__ import annotations

import ctypes
import math
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.tensor.ir import (
    Node,
    add,
    constant,
    divide,
    erfc,
    input_tensor,
    multiply,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.rational_surrogate import (
    fit_rat44_minimax,
)
from generative_compiler.tensor.spatial_tile_pair import (
    CsrPairSpec,
    RadialLawSpec,
    Tile8x8Block1x3Spec,
    Tile8x8Block3x3Spec,
    Tile8x8PairSpec,
    emit_spatial_tile_pair_header,
)
from generative_compiler.tensor.types import TensorSpec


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


def _in(name: str, *, diff: bool = False) -> Node:
    return input_tensor(
        name, TensorSpec((), dtype="float64", role="input", differentiable=diff)
    )


def _c(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction.from_float(float(val))
    return constant(frac, TensorSpec((), dtype="float64", role="constant"))


def _short_plus_screened_law(name: str = "short_screened") -> RadialLawSpec:
    """Pure mathematical pair law: ``tab1 / r^12 - tab0 / r^6 - tab2 + w_prod * erfc(alpha*r)/r``."""
    r = _in("r", diff=True)
    t0, t1, t2 = _in("tab0"), _in("tab1"), _in("tab2")
    wp = _in("w_prod")
    alpha = _in("alpha")
    inv_r = divide(_c(1), r)
    inv_r2 = multiply(inv_r, inv_r)
    inv_r6 = multiply(multiply(inv_r2, inv_r2), inv_r2)
    inv_r12 = multiply(inv_r6, inv_r6)
    u_short = add(
        add(multiply(t1, inv_r12), multiply(t0, inv_r6), coefficients=(1, -1)),
        t2,
        coefficients=(1, -1),
    )
    u_long = multiply(wp, multiply(erfc(multiply(alpha, r)), inv_r))

    # Fast surrogate gradient law: g_over_r = (12*t1/r^12 - 6*t0/r^6)/r^2 + wp*(1/r^3 + rat_val)
    inv_rf = _in("inv_r")
    t0f, t1f = _in("tab0"), _in("tab1")
    wpf, rat = _in("w_prod"), _in("rat_val")
    ir2 = multiply(inv_rf, inv_rf)
    ir6 = multiply(multiply(ir2, ir2), ir2)
    ir12 = multiply(ir6, ir6)
    g_short = multiply(
        add(multiply(t1f, ir12), multiply(t0f, ir6), coefficients=(12, -6)), ir2
    )
    g_long = multiply(wpf, add(multiply(inv_rf, ir2), rat))
    return RadialLawSpec(
        name=name,
        energy_program=Program({"value": add(u_short, u_long)}),
        uniform_names=("alpha",),
        fast_grad_program=Program({"g_over_r": add(g_short, g_long)}),
    )


def _pure_screened_law(name: str = "pure_screened") -> RadialLawSpec:
    """Pure mathematical screened inverse law: ``w_prod * erfc(alpha*r)/r``."""
    r = _in("r", diff=True)
    wp, alpha = _in("w_prod"), _in("alpha")
    val = divide(multiply(wp, erfc(multiply(alpha, r))), r)
    inv_rf, wpf, rat = _in("inv_r"), _in("w_prod"), _in("rat_val")
    g_fast = multiply(wpf, add(multiply(inv_rf, multiply(inv_rf, inv_rf)), rat))
    return RadialLawSpec(
        name=name,
        energy_program=Program({"value": val}),
        uniform_names=("alpha",),
        fast_grad_program=Program({"g_over_r": g_fast}),
    )


def _pole_cancelled_tail(r2: float, alpha: float) -> float:
    """Smooth pole-cancelled tail ``((erfc(a*r) + (2/sqrt(pi))*a*r*exp(-a^2*r^2)) - 1) / r^3``."""
    a2 = alpha * alpha
    x2 = a2 * r2
    if x2 < 1e-6:
        # Taylor series: -(2/sqrt(pi)) * a^3 * (2/3 - 2/5*x2 + 1/7*x2^2 - 1/27*x2^3)
        c = 2.0 / math.sqrt(math.pi)
        return -c * (alpha**3) * (2.0 / 3.0 - 0.4 * x2 + (1.0 / 7.0) * x2 * x2)
    r = math.sqrt(r2)
    x = alpha * r
    return (math.erfc(x) + (2.0 / math.sqrt(math.pi)) * x * math.exp(-x2) - 1.0) / (
        r2 * r
    )


def test_zero_domain_leak_and_rat44_minimax_accuracy() -> None:
    """Enforce zero domain nouns in rational_surrogate + spatial_tile_pair & verify [4/4] fit."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_re = re.compile(
        r"\b(nonbonded|lennard|coulomb|ewald|pme|dsf|water|waters|tip3p|tip4p|"
        r"solute|amber|charmm|gromacs|openmm|lammps|GmdBox|generativemd|"
        r"kCoulombEvAng|kMvv2e|virial|lj)\b",
        re.IGNORECASE,
    )
    for rel in (
        "python/generative_compiler/tensor/rational_surrogate.py",
        "python/generative_compiler/tensor/spatial_tile_pair.py",
    ):
        src = (repo_root / rel).read_text(encoding="utf-8")
        hits = forbidden_re.findall(src)
        assert not hits, f"Domain leak in {rel}: {hits}"

    alpha = 0.312
    rcut = 10.0
    coeffs = fit_rat44_minimax(lambda r2: _pole_cancelled_tail(r2, alpha), rcut * rcut)
    assert coeffs.max_rel_err < 2e-6
    for r in (0.01, 0.5, 1.5, 3.0, 6.0, 9.9):
        ref = _pole_cancelled_tail(r * r, alpha)
        got = coeffs.evaluate(r * r)
        assert abs(got - ref) / max(abs(ref), 1e-12) < 2e-6


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++")
def test_csr_pair_host_fd_gradients_and_exclusions(tmp_path: Path) -> None:
    """Compile CsrPairSpec for C++17 (-Wall -Wextra -Werror) and verify FD gradients & stress."""
    hdr = emit_spatial_tile_pair_header(
        (CsrPairSpec(name="csr_short_screened", law=_short_plus_screened_law()),),
        namespace="test_tp",
    )
    (tmp_path / "tp.hpp").write_text(hdr, encoding="utf-8")
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        r"""
#include <cstdint>
#include "tp.hpp"

extern "C" int run_csr(
    int32_t n_local, int32_t n_types,
    const double* h6, const double* hinv6, double rcut, double w_scale, double alpha,
    const int32_t* row_ptr, const int32_t* col_idx, const int32_t* excl_ptr, const int32_t* excl_idx,
    const int32_t* type_arr, const double* tab4, const double* w_arr,
    const double* x, double* grad, double* val, double* sym6) {
  return test_tp::eval_csr_short_screened_fp64(
      n_local, n_types, h6, hinv6, 7, rcut, w_scale, alpha,
      row_ptr, col_idx, nullptr, excl_ptr, excl_idx,
      type_arr, tab4, w_arr, x, grad, val, sym6);
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "csr_cpu.so"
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
    fn = lib.run_csr
    fn.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_double,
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
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int

    n = 5
    coords = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.4, 1.3, 1.1],
            [4.5, 2.2, 1.7],
            [2.1, 4.1, 2.3],
            [5.2, 4.6, 3.0],
        ],
        dtype=np.float64,
    )
    # Full CSR graph (j != i), with pair (0, 1) excluded!
    rows, cols = [0], []
    for i in range(n):
        for j in range(n):
            if i != j:
                cols.append(j)
        rows.append(len(cols))
    row_ptr = np.array(rows, dtype=np.int32)
    col_idx = np.array(cols, dtype=np.int32)
    excl_ptr = np.array([0, 1, 2, 2, 2, 2], dtype=np.int32)
    excl_idx = np.array([1, 0], dtype=np.int32)
    types = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    # 2x2 tab4 (c6, c12, u_rc, 0)
    tab4 = np.array(
        [
            [[0.025, 0.0004, 0.0, 0.0], [0.015, 0.0002, 0.0, 0.0]],
            [[0.015, 0.0002, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    ).reshape(-1)
    w_arr = np.array([-0.8, 0.4, -0.5, 0.6, 0.3], dtype=np.float64)
    h6 = np.array([30.0, 30.0, 30.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hinv6 = np.array(
        [1.0 / 30.0, 1.0 / 30.0, 1.0 / 30.0, 0.0, 0.0, 0.0], dtype=np.float64
    )

    def eval_fn(x_arr: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        g = np.zeros_like(x_arr)
        v = np.zeros(1, dtype=np.float64)
        s = np.zeros(6, dtype=np.float64)
        assert (
            fn(
                n,
                2,
                h6.ctypes.data,
                hinv6.ctypes.data,
                10.0,
                14.4,
                0.31,
                row_ptr.ctypes.data,
                col_idx.ctypes.data,
                excl_ptr.ctypes.data,
                excl_idx.ctypes.data,
                types.ctypes.data,
                tab4.ctypes.data,
                w_arr.ctypes.data,
                x_arr.ctypes.data,
                g.ctypes.data,
                v.ctypes.data,
                s.ctypes.data,
            )
            == 0
        )
        return float(v[0]), g, s

    val0, g0, s0 = eval_fn(coords)
    assert np.isfinite(val0)
    np.testing.assert_allclose(np.sum(g0, axis=0), 0.0, atol=1e-12)
    eps = 1e-6
    fd_g = np.zeros_like(coords)
    for a in range(n):
        for c in range(3):
            xp = coords.copy()
            xm = coords.copy()
            xp[a, c] += eps
            xm[a, c] -= eps
            fd_g[a, c] = -(eval_fn(xp)[0] - eval_fn(xm)[0]) / (2.0 * eps)
    np.testing.assert_allclose(g0, fd_g, rtol=1e-7, atol=1e-7)
    # Verify affine strain stress tensor
    for comp, (i_ax, j_ax) in enumerate(
        [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    ):
        d_mat = np.zeros((3, 3), dtype=np.float64)
        if i_ax == j_ax:
            d_mat[i_ax, i_ax] = 1.0
        else:
            d_mat[i_ax, j_ax] = 0.5
            d_mat[j_ax, i_ax] = 0.5
        vp = eval_fn(coords @ (np.eye(3) + eps * d_mat).T)[0]
        vm = eval_fn(coords @ (np.eye(3) - eps * d_mat).T)[0]
        np.testing.assert_allclose(
            s0[comp], -(vp - vm) / (2.0 * eps), rtol=1e-7, atol=1e-7
        )


@pytest.mark.skipif(not _has_cuda_device(), reason="Requires nvcc + live CUDA GPU")
def test_cuda_tile8x8_1x1_3x3_1x3_and_csr_real_gpu(tmp_path: Path) -> None:
    """Compile & execute all 4 spatial_tile_pair modes on a real GPU vs exact reference oracle."""
    law_full = _short_plus_screened_law("short_screened")
    law_cross = _pure_screened_law("pure_screened")
    hdr = emit_spatial_tile_pair_header(
        (
            Tile8x8PairSpec(name="pair_1x1", law=law_full),
            Tile8x8Block3x3Spec(
                name="block_3x3", anchor_law=law_full, cross_law=law_cross
            ),
            Tile8x8Block1x3Spec(
                name="block_1x3", anchor_law=law_full, cross_law=law_cross
            ),
            CsrPairSpec(name="csr_pair", law=law_full),
        ),
        namespace="test_tp",
    )
    (tmp_path / "tp.cuh").write_text(hdr, encoding="utf-8")

    cu_src = tmp_path / "gpu_tp.cu"
    cu_src.write_text(
        r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "tp.cuh"

static double pole_tail(double r2, double alpha) {
  const double x2 = alpha * alpha * r2;
  const double c = 1.12837916709551257390;
  if (x2 < 1e-6) {
    return -c * (alpha * alpha * alpha) * (2.0 / 3.0 - 0.4 * x2 + (1.0 / 7.0) * x2 * x2);
  }
  const double r = std::sqrt(r2);
  const double x = alpha * r;
  return (std::erfc(x) + c * x * std::exp(-x2) - 1.0) / (r2 * r);
}

extern "C" int run_tile_1x1_gpu(
    int32_t n_pts, float rcut, float w_scale, float alpha,
    const float* h_tab4, const float* h_cx4, const int32_t* h_ctype,
    const int32_t* h_c2a, const int32_t* h_rp, const int32_t* h_ci, const uint64_t* h_mask,
    int32_t n_ci, int32_t n_edges, int32_t ev_mode, int32_t split,
    double* h_grad_out, double* h_val_out, double* h_sym6_out) {
  auto rat = test_tp::fit_rat44_host([alpha](double r2) { return pole_tail(r2, alpha); },
                                     static_cast<double>(rcut) * rcut);
  float4 *d_tab = nullptr, *d_cx = nullptr;
  int32_t *d_ct = nullptr, *d_c2a = nullptr, *d_rp = nullptr, *d_ci = nullptr;
  uint64_t* d_mask = nullptr;
  float* d_gf32 = nullptr;
  double *d_gf64 = nullptr, *d_val = nullptr, *d_sym = nullptr;

  cudaMalloc(&d_tab, sizeof(float4) * 4);
  cudaMalloc(&d_cx, sizeof(float4) * 8 * n_ci);
  cudaMalloc(&d_ct, sizeof(int32_t) * 8 * n_ci);
  cudaMalloc(&d_c2a, sizeof(int32_t) * 8 * n_ci);
  cudaMalloc(&d_rp, sizeof(int32_t) * (n_ci + 1));
  cudaMalloc(&d_ci, sizeof(int32_t) * n_edges);
  cudaMalloc(&d_mask, sizeof(uint64_t) * n_edges);
  cudaMalloc(&d_gf32, sizeof(float) * 3 * n_pts);
  cudaMalloc(&d_gf64, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_val, sizeof(double));
  cudaMalloc(&d_sym, sizeof(double) * 6);

  cudaMemcpy(d_tab, h_tab4, sizeof(float4) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_cx, h_cx4, sizeof(float4) * 8 * n_ci, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ct, h_ctype, sizeof(int32_t) * 8 * n_ci, cudaMemcpyHostToDevice);
  cudaMemcpy(d_c2a, h_c2a, sizeof(int32_t) * 8 * n_ci, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rp, h_rp, sizeof(int32_t) * (n_ci + 1), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ci, h_ci, sizeof(int32_t) * n_edges, cudaMemcpyHostToDevice);
  cudaMemcpy(d_mask, h_mask, sizeof(uint64_t) * n_edges, cudaMemcpyHostToDevice);
  cudaMemset(d_gf32, 0, sizeof(float) * 3 * n_pts);
  cudaMemset(d_gf64, 0, sizeof(double) * 3 * n_pts);
  cudaMemset(d_val, 0, sizeof(double));
  cudaMemset(d_sym, 0, sizeof(double) * 6);

  test_tp::launch_pair_1x1(
      n_ci, 2, d_tab, rat, rcut, w_scale, alpha,
      d_rp, d_ci, d_mask, d_c2a, d_cx, d_ct,
      d_gf32, d_gf64, d_val, d_sym, nullptr, ev_mode, split);
  cudaDeviceSynchronize();

  float h_f32[64];
  cudaMemcpy(h_f32, d_gf32, sizeof(float) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_grad_out, d_gf64, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  for (int i = 0; i < 3 * n_pts; ++i) h_grad_out[i] += static_cast<double>(h_f32[i]);
  cudaMemcpy(h_val_out, d_val, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sym6_out, d_sym, sizeof(double) * 6, cudaMemcpyDeviceToHost);

  cudaFree(d_tab); cudaFree(d_cx); cudaFree(d_ct); cudaFree(d_c2a);
  cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_mask); cudaFree(d_gf32);
  cudaFree(d_gf64); cudaFree(d_val); cudaFree(d_sym);
  return 0;
}

extern "C" int run_block_3x3_gpu(
    int32_t n_blocks, float rcut, float alpha,
    const float* tab00_4, float w00, float w01, float w11,
    const float* h_bx0, const float* h_bx1, const float* h_bx2,
    const int32_t* h_batoms, int32_t ev_mode,
    float* h_grad_out, double* h_val_out, double* h_sym6_out) {
  auto rat = test_tp::fit_rat44_host([alpha](double r2) { return pole_tail(r2, alpha); },
                                     static_cast<double>(rcut) * rcut);
  const int32_t n_bi = 1;
  int32_t rp[2] = {0, 1};
  int32_t ci[1] = {0};
  int32_t bc2b[8];
  for (int k = 0; k < 8; ++k) bc2b[k] = (k < n_blocks) ? k : -1;

  float4 *d_b0 = nullptr, *d_b1 = nullptr, *d_b2 = nullptr;
  int32_t *d_rp = nullptr, *d_ci = nullptr, *d_bc2b = nullptr, *d_ba = nullptr;
  float* d_g = nullptr;
  double *d_val = nullptr, *d_sym = nullptr;
  cudaMalloc(&d_b0, sizeof(float4) * 8);
  cudaMalloc(&d_b1, sizeof(float4) * 8);
  cudaMalloc(&d_b2, sizeof(float4) * 8);
  cudaMalloc(&d_rp, sizeof(int32_t) * 2);
  cudaMalloc(&d_ci, sizeof(int32_t) * 1);
  cudaMalloc(&d_bc2b, sizeof(int32_t) * 8);
  cudaMalloc(&d_ba, sizeof(int32_t) * 3 * n_blocks);
  cudaMalloc(&d_g, sizeof(float) * 9 * n_blocks);
  cudaMalloc(&d_val, sizeof(double));
  cudaMalloc(&d_sym, sizeof(double) * 6);

  cudaMemcpy(d_b0, h_bx0, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b1, h_bx1, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b2, h_bx2, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rp, rp, sizeof(int32_t) * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ci, ci, sizeof(int32_t) * 1, cudaMemcpyHostToDevice);
  cudaMemcpy(d_bc2b, bc2b, sizeof(int32_t) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ba, h_batoms, sizeof(int32_t) * 3 * n_blocks, cudaMemcpyHostToDevice);
  cudaMemset(d_g, 0, sizeof(float) * 9 * n_blocks);
  cudaMemset(d_val, 0, sizeof(double));
  cudaMemset(d_sym, 0, sizeof(double) * 6);

  float4 tab00 = make_float4(tab00_4[0], tab00_4[1], tab00_4[2], tab00_4[3]);
  test_tp::launch_block_3x3(
      n_bi, tab00, w00, w01, w11, rat, rcut, (rcut + 2.5f) * (rcut + 2.5f), alpha,
      d_rp, d_ci, d_bc2b, d_ba, d_b0, d_b1, d_b2, d_g, d_val, d_sym,
      false, nullptr, nullptr, nullptr, nullptr, ev_mode, 1);
  cudaDeviceSynchronize();

  cudaMemcpy(h_grad_out, d_g, sizeof(float) * 9 * n_blocks, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_val_out, d_val, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sym6_out, d_sym, sizeof(double) * 6, cudaMemcpyDeviceToHost);
  cudaFree(d_b0); cudaFree(d_b1); cudaFree(d_b2); cudaFree(d_rp); cudaFree(d_ci);
  cudaFree(d_bc2b); cudaFree(d_ba); cudaFree(d_g); cudaFree(d_val); cudaFree(d_sym);
  return 0;
}

extern "C" int run_block_1x3_gpu(
    int32_t n_sol, int32_t n_blocks, float rcut, float w_scale, float alpha,
    float w_b0, float w_b1, const float* h_tab4,
    const float* h_scx4, const int32_t* h_sctype,
    const float* h_bx0, const float* h_bx1, const float* h_bx2,
    int32_t ev_mode, float* h_grad_out, double* h_val_out, double* h_sym6_out) {
  auto rat = test_tp::fit_rat44_host([alpha](double r2) { return pole_tail(r2, alpha); },
                                     static_cast<double>(rcut) * rcut);
  int32_t rp[2] = {0, 1};
  int32_t ci[1] = {0};
  int32_t sc2a[8], bc2b[8];
  for (int k = 0; k < 8; ++k) {
    sc2a[k] = (k < n_sol) ? k : -1;
    bc2b[k] = (k < n_blocks) ? k : -1;
  }
  int32_t batoms[24];
  for (int k = 0; k < 3 * n_blocks; ++k) batoms[k] = n_sol + k;
  const int32_t n_tot = n_sol + 3 * n_blocks;

  float4 *d_tab = nullptr, *d_scx = nullptr, *d_b0 = nullptr, *d_b1 = nullptr, *d_b2 = nullptr;
  int32_t *d_rp = nullptr, *d_ci = nullptr, *d_sc2a = nullptr, *d_sct = nullptr;
  int32_t *d_bc2b = nullptr, *d_ba = nullptr;
  float* d_g = nullptr;
  double *d_val = nullptr, *d_sym = nullptr;
  cudaMalloc(&d_tab, sizeof(float4) * 4);
  cudaMalloc(&d_scx, sizeof(float4) * 8);
  cudaMalloc(&d_b0, sizeof(float4) * 8);
  cudaMalloc(&d_b1, sizeof(float4) * 8);
  cudaMalloc(&d_b2, sizeof(float4) * 8);
  cudaMalloc(&d_rp, sizeof(int32_t) * 2);
  cudaMalloc(&d_ci, sizeof(int32_t) * 1);
  cudaMalloc(&d_sc2a, sizeof(int32_t) * 8);
  cudaMalloc(&d_sct, sizeof(int32_t) * 8);
  cudaMalloc(&d_bc2b, sizeof(int32_t) * 8);
  cudaMalloc(&d_ba, sizeof(int32_t) * 3 * n_blocks);
  cudaMalloc(&d_g, sizeof(float) * 3 * n_tot);
  cudaMalloc(&d_val, sizeof(double));
  cudaMalloc(&d_sym, sizeof(double) * 6);

  cudaMemcpy(d_tab, h_tab4, sizeof(float4) * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_scx, h_scx4, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b0, h_bx0, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b1, h_bx1, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b2, h_bx2, sizeof(float4) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rp, rp, sizeof(int32_t) * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ci, ci, sizeof(int32_t) * 1, cudaMemcpyHostToDevice);
  cudaMemcpy(d_sc2a, sc2a, sizeof(int32_t) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_sct, h_sctype, sizeof(int32_t) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_bc2b, bc2b, sizeof(int32_t) * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_ba, batoms, sizeof(int32_t) * 3 * n_blocks, cudaMemcpyHostToDevice);
  cudaMemset(d_g, 0, sizeof(float) * 3 * n_tot);
  cudaMemset(d_val, 0, sizeof(double));
  cudaMemset(d_sym, 0, sizeof(double) * 6);

  test_tp::launch_block_1x3(
      1, 2, 0, w_b0, w_b1, w_scale, d_tab, rat, rcut, (rcut + 2.5f) * (rcut + 2.5f), alpha,
      d_rp, d_ci, d_sc2a, d_scx, d_sct, d_bc2b, d_ba, d_b0, d_b1, d_b2,
      d_g, d_val, d_sym, false, nullptr, nullptr, nullptr, nullptr, ev_mode, 1);
  cudaDeviceSynchronize();

  cudaMemcpy(h_grad_out, d_g, sizeof(float) * 3 * n_tot, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_val_out, d_val, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sym6_out, d_sym, sizeof(double) * 6, cudaMemcpyDeviceToHost);
  cudaFree(d_tab); cudaFree(d_scx); cudaFree(d_b0); cudaFree(d_b1); cudaFree(d_b2);
  cudaFree(d_rp); cudaFree(d_ci); cudaFree(d_sc2a); cudaFree(d_sct);
  cudaFree(d_bc2b); cudaFree(d_ba); cudaFree(d_g); cudaFree(d_val); cudaFree(d_sym);
  return 0;
}

extern "C" int run_csr_gpu(
    int32_t n_pts, int32_t use_spfp, double rcut, double w_scale, double alpha,
    const double* h_tab4, const int32_t* h_type, const double* h_w, const double* h_x,
    const int32_t* h_rp, const int32_t* h_ci, int32_t n_edges,
    double* h_grad_out, double* h_val_out, double* h_sym6_out) {
  double *d_tab = nullptr, *d_w = nullptr, *d_x = nullptr, *d_g = nullptr;
  double *d_val = nullptr, *d_sym = nullptr;
  int32_t *d_t = nullptr, *d_rp = nullptr, *d_ci = nullptr;
  cudaMalloc(&d_tab, sizeof(double) * 16);
  cudaMalloc(&d_w, sizeof(double) * n_pts);
  cudaMalloc(&d_x, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_g, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_val, sizeof(double));
  cudaMalloc(&d_sym, sizeof(double) * 6);
  cudaMalloc(&d_t, sizeof(int32_t) * n_pts);
  cudaMalloc(&d_rp, sizeof(int32_t) * (n_pts + 1));
  cudaMalloc(&d_ci, sizeof(int32_t) * n_edges);

  cudaMemcpy(d_tab, h_tab4, sizeof(double) * 16, cudaMemcpyHostToDevice);
  cudaMemcpy(d_w, h_w, sizeof(double) * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, h_x, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_t, h_type, sizeof(int32_t) * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rp, h_rp, sizeof(int32_t) * (n_pts + 1), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ci, h_ci, sizeof(int32_t) * n_edges, cudaMemcpyHostToDevice);
  cudaMemset(d_g, 0, sizeof(double) * 3 * n_pts);
  cudaMemset(d_val, 0, sizeof(double));
  cudaMemset(d_sym, 0, sizeof(double) * 6);

  if (use_spfp) {
    test_tp::launch_csr_pair_fp32_accum_fp64(
        n_pts, 2, nullptr, nullptr, 0, nullptr, rcut, w_scale, alpha,
        d_rp, d_ci, nullptr, nullptr, nullptr, d_t, d_tab, d_w, d_x, d_g, d_val, d_sym);
  } else {
    test_tp::launch_csr_pair_fp64(
        n_pts, 2, nullptr, nullptr, 0, nullptr, rcut, w_scale, alpha,
        d_rp, d_ci, nullptr, nullptr, nullptr, d_t, d_tab, d_w, d_x, d_g, d_val, d_sym);
  }
  cudaDeviceSynchronize();

  cudaMemcpy(h_grad_out, d_g, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_val_out, d_val, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sym6_out, d_sym, sizeof(double) * 6, cudaMemcpyDeviceToHost);
  cudaFree(d_tab); cudaFree(d_w); cudaFree(d_x); cudaFree(d_g);
  cudaFree(d_val); cudaFree(d_sym); cudaFree(d_t); cudaFree(d_rp); cudaFree(d_ci);
  return 0;
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "gpu_tp.so"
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
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "warning #1046-D" not in proc.stderr, proc.stderr

    lib = ctypes.CDLL(str(so_path))

    # 1. Verify Tile8x8PairSpec (1x1) across ev_mode in {0, 1, 2} and split in {1, 2}
    #    against an independent Python O(N^2) oracle!
    fn11 = lib.run_tile_1x1_gpu
    fn11.argtypes = [
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn11.restype = ctypes.c_int

    rng = np.random.default_rng(123)
    n_pts = 12
    coords = rng.uniform(0.0, 5.5, size=(n_pts, 3))
    # Ensure well-separated points
    for i in range(n_pts):
        coords[i] = np.array(
            [1.8 * (i % 4), 1.9 * ((i // 4) % 3), 0.7 * i], dtype=np.float64
        )
    w_pts = np.array(
        [(-0.6 if i % 2 == 0 else 0.45) for i in range(n_pts)], dtype=np.float64
    )
    t_pts = np.array([i % 2 for i in range(n_pts)], dtype=np.int32)
    tab4 = np.array(
        [
            [0.02, 0.0003, 0.0, 0.0],
            [0.012, 0.00015, 0.0, 0.0],
            [0.012, 0.00015, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    rcut, w_scale, alpha = 10.0, 14.4, 0.312

    # Pack into 2 clusters of 8 (cluster 0: 0..7, cluster 1: 8..11 + 4 padding)
    cx4 = np.zeros((16, 4), dtype=np.float32)
    ctype = np.full(16, -1, dtype=np.int32)
    c2a = np.full(16, -1, dtype=np.int32)
    for i in range(n_pts):
        cx4[i, :3] = coords[i]
        cx4[i, 3] = w_pts[i]
        ctype[i] = t_pts[i]
        c2a[i] = i
    # Checkerboard half-list: cluster 0 sees (0, 1); cluster 1 sees (1,)
    rp = np.array([0, 2, 3], dtype=np.int32)
    ci = np.array([0, 1, 1], dtype=np.int32)
    # Build exclusion masks: self-cluster excludes diagonal + padding; (0,1) excludes padding & pair (0,8)
    masks = np.zeros(3, dtype=np.uint64)
    for e_i, (a_c, b_c) in enumerate([(0, 0), (0, 1), (1, 1)]):
        m = np.uint64(0)
        for ti in range(8):
            ai = c2a[a_c * 8 + ti]
            for tj in range(8):
                aj = c2a[b_c * 8 + tj]
                excl = (ai < 0) or (aj < 0) or (ai == aj) or (ai == 0 and aj == 8)
                if excl:
                    m |= np.uint64(1) << np.uint64(ti * 8 + tj)
        masks[e_i] = m

    # Exact O(N^2) Python oracle
    e_ref = 0.0
    g_ref = np.zeros((n_pts, 3), dtype=np.float64)
    s_ref = np.zeros(6, dtype=np.float64)
    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            if i == 0 and j == 8:
                continue
            d = coords[j] - coords[i]
            r2 = float(np.dot(d, d))
            if r2 >= rcut * rcut:
                continue
            r = math.sqrt(r2)
            t = tab4[int(t_pts[i]) * 2 + int(t_pts[j])]
            wp = w_scale * w_pts[i] * w_pts[j]
            u = (
                float(t[1]) / (r**12)
                - float(t[0]) / (r**6)
                + wp * math.erfc(alpha * r) / r
            )
            g_r = (
                12.0 * float(t[1]) / (r**12) - 6.0 * float(t[0]) / (r**6)
            ) / r2 + wp * (
                math.erfc(alpha * r) / (r2 * r)
                + (2.0 / math.sqrt(math.pi))
                * alpha
                * math.exp(-alpha * alpha * r2)
                / r2
            )
            e_ref += u
            fij = -g_r * d
            g_ref[i] += fij
            g_ref[j] -= fij
            s_ref[0] += g_r * d[0] * d[0]
            s_ref[1] += g_r * d[1] * d[1]
            s_ref[2] += g_r * d[2] * d[2]
            s_ref[3] += g_r * d[0] * d[1]
            s_ref[4] += g_r * d[0] * d[2]
            s_ref[5] += g_r * d[1] * d[2]

    for ev_mode, split in ((2, 1), (1, 1), (0, 1), (2, 2)):
        g_gpu = np.zeros((n_pts, 3), dtype=np.float64)
        v_gpu = np.zeros(1, dtype=np.float64)
        s_gpu = np.zeros(6, dtype=np.float64)
        assert (
            fn11(
                n_pts,
                rcut,
                w_scale,
                alpha,
                tab4.ctypes.data,
                cx4.ctypes.data,
                ctype.ctypes.data,
                c2a.ctypes.data,
                rp.ctypes.data,
                ci.ctypes.data,
                masks.ctypes.data,
                2,
                3,
                ev_mode,
                split,
                g_gpu.ctypes.data,
                v_gpu.ctypes.data,
                s_gpu.ctypes.data,
            )
            == 0
        )
        np.testing.assert_allclose(g_gpu, g_ref, rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(np.sum(g_gpu, axis=0), 0.0, atol=1e-4)
        if ev_mode == 2:
            np.testing.assert_allclose(float(v_gpu[0]), e_ref, rtol=2e-4, atol=2e-4)
        if ev_mode >= 1:
            np.testing.assert_allclose(s_gpu, s_ref, rtol=2e-4, atol=2e-4)

    # 2. Verify Tile8x8Block3x3Spec (3x3 rigid 3-site blocks) for ev_mode=2 AND ev_mode=0!
    fn33 = lib.run_block_3x3_gpu
    fn33.argtypes = [
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn33.restype = ctypes.c_int

    n_blk = 3
    b0 = np.zeros((8, 4), dtype=np.float32)
    b1 = np.zeros((8, 4), dtype=np.float32)
    b2 = np.zeros((8, 4), dtype=np.float32)
    centers = [[0.0, 0.0, 0.0], [3.1, 0.4, 0.2], [1.2, 3.0, 0.6]]
    for k, c in enumerate(centers):
        b0[k, :3] = c
        b1[k, :3] = [c[0] + 0.96, c[1], c[2]]
        b2[k, :3] = [c[0] - 0.24, c[1] + 0.93, c[2]]
    batoms = np.arange(3 * n_blk, dtype=np.int32)
    tab00 = np.array([0.025, 0.0004, 0.0, 0.0], dtype=np.float32)
    w00, w01, w11 = 14.4 * 0.64, -14.4 * 0.32, 14.4 * 0.16

    g33_ev2 = np.zeros((3 * n_blk, 3), dtype=np.float32)
    v33_ev2 = np.zeros(1, dtype=np.float64)
    s33_ev2 = np.zeros(6, dtype=np.float64)
    assert (
        fn33(
            n_blk,
            rcut,
            alpha,
            tab00.ctypes.data,
            w00,
            w01,
            w11,
            b0.ctypes.data,
            b1.ctypes.data,
            b2.ctypes.data,
            batoms.ctypes.data,
            2,
            g33_ev2.ctypes.data,
            v33_ev2.ctypes.data,
            s33_ev2.ctypes.data,
        )
        == 0
    )
    g33_ev0 = np.zeros((3 * n_blk, 3), dtype=np.float32)
    v33_ev0 = np.zeros(1, dtype=np.float64)
    s33_ev0 = np.zeros(6, dtype=np.float64)
    assert (
        fn33(
            n_blk,
            rcut,
            alpha,
            tab00.ctypes.data,
            w00,
            w01,
            w11,
            b0.ctypes.data,
            b1.ctypes.data,
            b2.ctypes.data,
            batoms.ctypes.data,
            0,
            g33_ev0.ctypes.data,
            v33_ev0.ctypes.data,
            s33_ev0.ctypes.data,
        )
        == 0
    )
    # Fast rational surrogate (ev_mode=0) matches full AD (ev_mode=2) and conserves momentum!
    np.testing.assert_allclose(g33_ev0, g33_ev2, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.sum(g33_ev2, axis=0), 0.0, atol=1e-5)
    assert np.isfinite(v33_ev2[0])

    # 3. Verify Tile8x8Block1x3Spec (1x3 heterogeneous) ev_mode=0 vs ev_mode=2 + momentum conservation!
    fn13 = lib.run_block_1x3_gpu
    fn13.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn13.restype = ctypes.c_int
    n_sol = 2
    scx4 = np.zeros((8, 4), dtype=np.float32)
    scx4[0] = [2.2, 1.8, 1.5, 0.5]
    scx4[1] = [-1.5, 2.1, -0.7, -0.35]
    sctype = np.full(8, -1, dtype=np.int32)
    sctype[0], sctype[1] = 0, 1
    g13_ev2 = np.zeros((n_sol + 3 * n_blk, 3), dtype=np.float32)
    v13_ev2 = np.zeros(1, dtype=np.float64)
    s13_ev2 = np.zeros(6, dtype=np.float64)
    assert (
        fn13(
            n_sol,
            n_blk,
            rcut,
            w_scale,
            alpha,
            -0.8,
            0.4,
            tab4.ctypes.data,
            scx4.ctypes.data,
            sctype.ctypes.data,
            b0.ctypes.data,
            b1.ctypes.data,
            b2.ctypes.data,
            2,
            g13_ev2.ctypes.data,
            v13_ev2.ctypes.data,
            s13_ev2.ctypes.data,
        )
        == 0
    )
    g13_ev0 = np.zeros((n_sol + 3 * n_blk, 3), dtype=np.float32)
    v13_ev0 = np.zeros(1, dtype=np.float64)
    s13_ev0 = np.zeros(6, dtype=np.float64)
    assert (
        fn13(
            n_sol,
            n_blk,
            rcut,
            w_scale,
            alpha,
            -0.8,
            0.4,
            tab4.ctypes.data,
            scx4.ctypes.data,
            sctype.ctypes.data,
            b0.ctypes.data,
            b1.ctypes.data,
            b2.ctypes.data,
            0,
            g13_ev0.ctypes.data,
            v13_ev0.ctypes.data,
            s13_ev0.ctypes.data,
        )
        == 0
    )
    np.testing.assert_allclose(g13_ev0, g13_ev2, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.sum(g13_ev2, axis=0), 0.0, atol=1e-5)
    assert np.isfinite(v13_ev2[0])

    # 4. Verify CsrPairSpec GPU (both fp64 and fp32_accum_fp64) vs O(N^2) Python oracle!
    fn_csr = lib.run_csr_gpu
    fn_csr.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn_csr.restype = ctypes.c_int
    csr_rp = [0]
    csr_ci = []
    for i in range(n_pts):
        for j in range(n_pts):
            if i == j or (i == 0 and j == 8) or (i == 8 and j == 0):
                continue
            csr_ci.append(j)
        csr_rp.append(len(csr_ci))
    csr_rp_a = np.asarray(csr_rp, dtype=np.int32)
    csr_ci_a = np.asarray(csr_ci, dtype=np.int32)
    tab4_f64 = tab4.astype(np.float64)
    for use_spfp, tol in ((0, 1e-10), (1, 2e-4)):
        g_c = np.zeros((n_pts, 3), dtype=np.float64)
        v_c = np.zeros(1, dtype=np.float64)
        s_c = np.zeros(6, dtype=np.float64)
        assert (
            fn_csr(
                n_pts,
                use_spfp,
                float(rcut),
                float(w_scale),
                float(alpha),
                tab4_f64.ctypes.data,
                t_pts.ctypes.data,
                w_pts.ctypes.data,
                coords.ctypes.data,
                csr_rp_a.ctypes.data,
                csr_ci_a.ctypes.data,
                len(csr_ci),
                g_c.ctypes.data,
                v_c.ctypes.data,
                s_c.ctypes.data,
            )
            == 0
        )
        np.testing.assert_allclose(g_c, g_ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(float(v_c[0]), e_ref, rtol=tol, atol=tol)
        np.testing.assert_allclose(s_c, s_ref, rtol=tol, atol=tol)

    # 5. Regression: partial tail warp (n_pts = 13 -> 13 % 4 == 1) must not deadlock!
    n_odd = 13
    coords_odd = np.vstack([coords, np.array([[2.5, -1.7, 3.1]], dtype=np.float64)])
    w_odd = np.append(w_pts, 0.35)
    t_odd = np.append(t_pts, np.int32(0))
    odd_rp = [0]
    odd_ci = []
    for i in range(n_odd):
        for j in range(n_odd):
            if i != j:
                odd_ci.append(j)
        odd_rp.append(len(odd_ci))
    g_odd = np.zeros((n_odd, 3), dtype=np.float64)
    v_odd = np.zeros(1, dtype=np.float64)
    s_odd = np.zeros(6, dtype=np.float64)
    assert (
        fn_csr(
            n_odd,
            0,
            float(rcut),
            float(w_scale),
            float(alpha),
            tab4_f64.ctypes.data,
            t_odd.ctypes.data,
            w_odd.ctypes.data,
            coords_odd.ctypes.data,
            np.asarray(odd_rp, dtype=np.int32).ctypes.data,
            np.asarray(odd_ci, dtype=np.int32).ctypes.data,
            len(odd_ci),
            g_odd.ctypes.data,
            v_odd.ctypes.data,
            s_odd.ctypes.data,
        )
        == 0
    )
    np.testing.assert_allclose(np.sum(g_odd, axis=0), 0.0, atol=1e-10)
    assert np.isfinite(float(v_odd[0]))
