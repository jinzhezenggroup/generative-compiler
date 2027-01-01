"""Tests for domain-agnostic tensor.frame_pullback and tensor.periodic_spline_2d compilers."""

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
from generative_compiler.tensor.frame_pullback import (
    FrameModeSpec,
    FramePullbackSpec,
    emit_frame_pullback_header,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    compare,
    constant,
    input_tensor,
    multiply,
    power,
    sqrt,
    where,
)
from generative_compiler.tensor.periodic_spline_2d import (
    TwistSpline2DSpec,
    emit_periodic_spline_2d_header,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec

_S_IN = TensorSpec((), dtype="float64", role="input")
_S_CONST = TensorSpec((), dtype="float64", role="constant")

_BANNED_DOMAIN_TOKENS = re.compile(
    r"\b(amber|charmm|gromacs|lammps|openmm|generativemd|gmd_|gmdbox|"
    r"water|tip3p|tip4p|spce|opc|vsite|virtual_site|cmap|dmff|"
    r"lennard|coulomb|ewald|verlet|langevin|settle|rattle|shake|pme|dsf|"
    r"dihedral|improper|urey|kmvv2e|kcoulomb|evang|kcal|angstrom|virial)\b",
    re.IGNORECASE,
)


def _select_launcher() -> list[str]:
    for cand in ("sccache", "ccache"):
        exe = shutil.which(cand)
        if exe is not None:
            return [exe]
    return []


def _has_cuda_device() -> bool:
    if shutil.which("nvcc") is None:
        return False
    proc = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, check=False
    )
    return proc.returncode == 0 and "GPU " in proc.stdout


def _in(name: str) -> Node:
    return input_tensor(name, _S_IN)


def _c(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction(str(val))
    return constant(frac, _S_CONST)


def _safe_inv_norm(x: Node, y: Node, z: Node) -> Node:
    r2 = add(add(multiply(x, x), multiply(y, y)), multiply(z, z))
    eps = _c(Fraction(1, 10**30))
    r2_safe = where(compare("greater", r2, eps), r2, eps)
    return power(sqrt(r2_safe), -1)


def _build_three_mode_frame_spec() -> FramePullbackSpec:
    """Build 3 canonical geometric modes: colinear-unit, unit-bisector, and affine-3."""
    neg1 = _c(-1)
    # Mode 1: d_v = w1 * (-u1) / ||u1||
    u1x, u1y, u1z = _in("u1_x"), _in("u1_y"), _in("u1_z")
    ux, uy, uz = multiply(neg1, u1x), multiply(neg1, u1y), multiply(neg1, u1z)
    ir = _safe_inv_norm(ux, uy, uz)
    s1 = multiply(_in("w1"), ir)
    mode1 = FrameModeSpec(
        mode_id=1,
        name="colinear_unit",
        num_parents=2,
        offset_program=Program(
            {"dx": multiply(s1, ux), "dy": multiply(s1, uy), "dz": multiply(s1, uz)}
        ),
        affine_covariant=False,
    )

    # Mode 2: b = -(u1/||u1|| + u2/||u2||), d_v = w1 * b / ||b||
    u2x, u2y, u2z = _in("u2_x"), _in("u2_y"), _in("u2_z")
    ir1 = _safe_inv_norm(u1x, u1y, u1z)
    ir2 = _safe_inv_norm(u2x, u2y, u2z)
    bx = multiply(neg1, add(multiply(u1x, ir1), multiply(u2x, ir2)))
    by = multiply(neg1, add(multiply(u1y, ir1), multiply(u2y, ir2)))
    bz = multiply(neg1, add(multiply(u1z, ir1), multiply(u2z, ir2)))
    irb = _safe_inv_norm(bx, by, bz)
    s2 = multiply(_in("w1"), irb)
    mode2 = FrameModeSpec(
        mode_id=2,
        name="unit_bisector",
        num_parents=3,
        offset_program=Program(
            {"dx": multiply(s2, bx), "dy": multiply(s2, by), "dz": multiply(s2, bz)}
        ),
        affine_covariant=False,
    )

    # Mode 3 (default): affine 3-point d_v = w1 * u1 + w2 * u2
    w1, w2 = _in("w1"), _in("w2")
    mode3 = FrameModeSpec(
        mode_id=3,
        name="affine_3",
        num_parents=3,
        offset_program=Program(
            {
                "dx": add(multiply(w1, u1x), multiply(w2, u2x)),
                "dy": add(multiply(w1, u1y), multiply(w2, u2y)),
                "dz": add(multiply(w1, u1z), multiply(w2, u2z)),
            }
        ),
        affine_covariant=True,
        is_default=True,
    )
    return FramePullbackSpec(name="local_frames", modes=(mode1, mode2, mode3))


def test_zero_domain_leak_frame_and_spline2d() -> None:
    """Enforce zero domain-specific identifiers in both new tensor compiler modules."""
    tensor_dir = (
        Path(__file__).resolve().parents[2]
        / "python"
        / "generative_compiler"
        / "tensor"
    )
    for mod in ("frame_pullback.py", "periodic_spline_2d.py"):
        text = (tensor_dir / mod).read_text(encoding="utf-8")
        leaks = sorted(set(_BANNED_DOMAIN_TOKENS.findall(text)))
        assert not leaks, f"Domain leak in {mod}: {leaks}"


def test_frame_pullback_and_spline2d_host_fd_exactness(tmp_path: Path) -> None:
    """Verify host C++17 (-Wall -Wextra -Werror) VJP pullback & 2D bicubic spline vs central FD."""
    fp_hdr = emit_frame_pullback_header(
        (_build_three_mode_frame_spec(),), namespace="test_fp"
    )
    sp_hdr = emit_periodic_spline_2d_header(
        (TwistSpline2DSpec(name="twist_spline"),), namespace="test_sp"
    )
    (tmp_path / "fp.cuh").write_text(fp_hdr, encoding="utf-8")
    (tmp_path / "sp.cuh").write_text(sp_hdr, encoding="utf-8")

    cpp_src = tmp_path / "host_test.cpp"
    cpp_src.write_text(
        r"""
#include <cstdint>
#include "fp.cuh"
#include "sp.cuh"

extern "C" void run_place_host(
    int32_t n_sites, const double* h6, const double* hinv6, int32_t pmask,
    const int32_t* mids, const int32_t* idx4, const double* params2, double* x) {
  test_fp::eval_place_local_frames_fp64(n_sites, h6, hinv6, pmask, mids, idx4, params2, x);
}

extern "C" void run_pullback_host(
    int32_t n_sites, const double* h6, const double* hinv6, int32_t pmask,
    const int32_t* mids, const int32_t* idx4, const double* params2,
    const double* x, double* grad, double* sym6) {
  test_fp::eval_pullback_local_frames_fp64(n_sites, h6, hinv6, pmask, mids, idx4, params2, x, grad, sym6);
}

extern "C" void run_spline2d_host(
    int32_t n_items, int32_t gdim, const double* h6, const double* hinv6, int32_t pmask,
    const int32_t* idx9, const double* tabs, const double* x,
    double* grad, double* val, double* sym6) {
  test_sp::eval_twist_spline_fp64(n_items, gdim, h6, hinv6, pmask, idx9, tabs, x, grad, val, sym6);
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "host_test.so"
    proc = subprocess.run(
        [
            *_select_launcher(),
            "g++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            str(so_path),
            str(cpp_src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lib = ctypes.CDLL(str(so_path))

    # 1. Verify VJP identity <J^T f_v, dx> == <f_v, d(x_v)> via central FD for all 3 modes!
    fn_place = lib.run_place_host
    fn_place.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn_pb = lib.run_pullback_host
    fn_pb.argtypes = [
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
    ]

    h6 = np.array([15.0, 15.0, 15.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hinv6 = np.array(
        [1.0 / 15.0, 1.0 / 15.0, 1.0 / 15.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    rng = np.random.default_rng(7)
    x0 = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.1, 2.4, 3.2],
            [0.6, 3.1, 2.7],
            [0.0, 0.0, 0.0],  # dependent site
        ],
        dtype=np.float64,
    )
    f_v = np.array([0.7, -1.2, 0.45], dtype=np.float64)
    eps = 1e-6

    for mode_id, params in (
        (1, [0.35, 0.0]),
        (2, [0.28, 0.0]),
        (3, [0.15, 0.22]),
    ):
        mids = np.array([mode_id], dtype=np.int32)
        idx4 = np.array([3, 0, 1, 2], dtype=np.int32)
        par2 = np.array(params, dtype=np.float64)

        x_run = x0.copy()
        fn_place(
            1,
            h6.ctypes.data,
            hinv6.ctypes.data,
            7,
            mids.ctypes.data,
            idx4.ctypes.data,
            par2.ctypes.data,
            x_run.ctypes.data,
        )
        g_pb = np.zeros_like(x_run)
        g_pb[3] = f_v
        sym6 = np.zeros(6, dtype=np.float64)
        fn_pb(
            1,
            h6.ctypes.data,
            hinv6.ctypes.data,
            7,
            mids.ctypes.data,
            idx4.ctypes.data,
            par2.ctypes.data,
            x_run.ctypes.data,
            g_pb.ctypes.data,
            sym6.ctypes.data,
        )
        # Dependent site gradient cleared & total force conserved!
        np.testing.assert_allclose(g_pb[3], 0.0, atol=1e-15)
        np.testing.assert_allclose(np.sum(g_pb[:3], axis=0), f_v, atol=1e-12)

        # Central FD of Phi(x_parents) = dot(f_v, x_v(x_parents))
        g_fd = np.zeros((3, 3), dtype=np.float64)
        for p_idx in range(3):
            for c_idx in range(3):
                xp = x0.copy()
                xp[p_idx, c_idx] += eps
                fn_place(
                    1,
                    h6.ctypes.data,
                    hinv6.ctypes.data,
                    7,
                    mids.ctypes.data,
                    idx4.ctypes.data,
                    par2.ctypes.data,
                    xp.ctypes.data,
                )
                xm = x0.copy()
                xm[p_idx, c_idx] -= eps
                fn_place(
                    1,
                    h6.ctypes.data,
                    hinv6.ctypes.data,
                    7,
                    mids.ctypes.data,
                    idx4.ctypes.data,
                    par2.ctypes.data,
                    xm.ctypes.data,
                )
                g_fd[p_idx, c_idx] = float(np.dot(f_v, xp[3] - xm[3])) / (2.0 * eps)
        np.testing.assert_allclose(g_pb[:3], g_fd, rtol=1e-8, atol=1e-8)

    # 2. Verify 2D periodic bicubic Catmull-Rom spline gradient & 6-comp stress vs central FD!
    fn_sp = lib.run_spline2d_host
    fn_sp.argtypes = [
        ctypes.c_int32,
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
    ]
    gdim = 12
    grid_vals = np.zeros((gdim, gdim), dtype=np.float64)
    for a in range(gdim):
        for b in range(gdim):
            pa = 2.0 * math.pi * a / gdim
            pb = 2.0 * math.pi * b / gdim
            grid_vals[a, b] = 0.4 * math.cos(pa - pb) + 0.25 * math.sin(2.0 * pa + pb)
    pts5 = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, 0.1],
            [2.2, 1.3, 0.4],
            [3.5, 1.1, 1.2],
            [4.3, 2.3, 0.6],
        ],
        dtype=np.float64,
    )
    idx9 = np.array([0, 1, 2, 3, 1, 2, 3, 4, 0], dtype=np.int32)
    g_sp = np.zeros_like(pts5)
    v_sp = np.zeros(1, dtype=np.float64)
    s_sp = np.zeros(6, dtype=np.float64)
    fn_sp(
        1,
        gdim,
        h6.ctypes.data,
        hinv6.ctypes.data,
        0,
        idx9.ctypes.data,
        grid_vals.ctypes.data,
        pts5.ctypes.data,
        g_sp.ctypes.data,
        v_sp.ctypes.data,
        s_sp.ctypes.data,
    )
    g_sp_fd = np.zeros_like(pts5)
    for i in range(5):
        for c in range(3):
            xp, xm = pts5.copy(), pts5.copy()
            xp[i, c] += eps
            xm[i, c] -= eps
            vp, vm = np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
            gp_d, gm_d = np.zeros_like(pts5), np.zeros_like(pts5)
            fn_sp(
                1,
                gdim,
                h6.ctypes.data,
                hinv6.ctypes.data,
                0,
                idx9.ctypes.data,
                grid_vals.ctypes.data,
                xp.ctypes.data,
                gp_d.ctypes.data,
                vp.ctypes.data,
                None,
            )
            fn_sp(
                1,
                gdim,
                h6.ctypes.data,
                hinv6.ctypes.data,
                0,
                idx9.ctypes.data,
                grid_vals.ctypes.data,
                xm.ctypes.data,
                gm_d.ctypes.data,
                vm.ctypes.data,
                None,
            )
            g_sp_fd[i, c] = -(float(vp[0]) - float(vm[0])) / (2.0 * eps)
    np.testing.assert_allclose(g_sp, g_sp_fd, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(np.sum(g_sp, axis=0), 0.0, atol=1e-12)
    # Verify affine strain stress s_ab = -dV / d(eps_ab)
    s_fd = np.zeros(6, dtype=np.float64)
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    for k_idx, (a, b) in enumerate(pairs):
        e_mat = np.zeros((3, 3), dtype=np.float64)
        e_mat[a, b] = eps
        xp = pts5 + pts5 @ e_mat.T
        xm = pts5 - pts5 @ e_mat.T
        vp, vm = np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
        gp_d, gm_d = np.zeros_like(pts5), np.zeros_like(pts5)
        fn_sp(
            1,
            gdim,
            h6.ctypes.data,
            hinv6.ctypes.data,
            0,
            idx9.ctypes.data,
            grid_vals.ctypes.data,
            xp.ctypes.data,
            gp_d.ctypes.data,
            vp.ctypes.data,
            None,
        )
        fn_sp(
            1,
            gdim,
            h6.ctypes.data,
            hinv6.ctypes.data,
            0,
            idx9.ctypes.data,
            grid_vals.ctypes.data,
            xm.ctypes.data,
            gm_d.ctypes.data,
            vm.ctypes.data,
            None,
        )
        s_fd[k_idx] = -(float(vp[0]) - float(vm[0])) / (2.0 * eps)
    np.testing.assert_allclose(s_sp, s_fd, rtol=1e-7, atol=1e-7)
    _ = rng


@pytest.mark.skipif(not _has_cuda_device(), reason="Requires nvcc + live CUDA GPU")
def test_frame_pullback_and_spline2d_cuda_real_gpu(tmp_path: Path) -> None:
    """Compile and verify CUDA vs host parity for both frame_pullback and periodic_spline_2d."""
    fp_hdr = emit_frame_pullback_header(
        (_build_three_mode_frame_spec(),), namespace="test_fp"
    )
    sp_hdr = emit_periodic_spline_2d_header(
        (TwistSpline2DSpec(name="twist_spline"),), namespace="test_sp"
    )
    (tmp_path / "fp.cuh").write_text(fp_hdr, encoding="utf-8")
    (tmp_path / "sp.cuh").write_text(sp_hdr, encoding="utf-8")

    cu_src = tmp_path / "gpu_test.cu"
    cu_src.write_text(
        r"""
#include <cuda_runtime.h>
#include <cstdint>
#include "fp.cuh"
#include "sp.cuh"

extern "C" int run_gpu_check(
    int32_t n_pts, int32_t n_sites, const double* h6, const double* hinv6,
    const int32_t* h_mids, const int32_t* h_idx4, const double* h_par2,
    double* h_x, double* h_grad, double* h_sym6,
    int32_t gdim, const int32_t* h_idx9, const double* h_tabs,
    double* h_sp_grad, double* h_sp_val, double* h_sp_sym6) {
  double *d_x = nullptr, *d_g = nullptr, *d_s = nullptr, *d_p = nullptr;
  int32_t *d_m = nullptr, *d_i4 = nullptr;
  cudaMalloc(&d_x, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_g, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_s, sizeof(double) * 6);
  cudaMalloc(&d_p, sizeof(double) * 2 * n_sites);
  cudaMalloc(&d_m, sizeof(int32_t) * n_sites);
  cudaMalloc(&d_i4, sizeof(int32_t) * 4 * n_sites);

  cudaMemcpy(d_x, h_x, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemcpy(d_g, h_grad, sizeof(double) * 3 * n_pts, cudaMemcpyHostToDevice);
  cudaMemset(d_s, 0, sizeof(double) * 6);
  cudaMemcpy(d_p, h_par2, sizeof(double) * 2 * n_sites, cudaMemcpyHostToDevice);
  cudaMemcpy(d_m, h_mids, sizeof(int32_t) * n_sites, cudaMemcpyHostToDevice);
  cudaMemcpy(d_i4, h_idx4, sizeof(int32_t) * 4 * n_sites, cudaMemcpyHostToDevice);

  test_fp::launch_place_local_frames(n_sites, 0, h6, hinv6, 7, nullptr, d_m, d_i4, d_p, d_x, nullptr);
  test_fp::launch_pullback_local_frames(n_sites, h6, hinv6, 7, nullptr, d_m, d_i4, d_p, d_x, d_g, d_s);
  cudaDeviceSynchronize();

  cudaMemcpy(h_x, d_x, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_grad, d_g, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sym6, d_s, sizeof(double) * 6, cudaMemcpyDeviceToHost);

  int32_t* d_i9 = nullptr;
  double *d_tabs = nullptr, *d_sg = nullptr, *d_sv = nullptr, *d_ss = nullptr;
  cudaMalloc(&d_i9, sizeof(int32_t) * 9);
  cudaMalloc(&d_tabs, sizeof(double) * gdim * gdim);
  cudaMalloc(&d_sg, sizeof(double) * 3 * n_pts);
  cudaMalloc(&d_sv, sizeof(double));
  cudaMalloc(&d_ss, sizeof(double) * 6);
  cudaMemcpy(d_i9, h_idx9, sizeof(int32_t) * 9, cudaMemcpyHostToDevice);
  cudaMemcpy(d_tabs, h_tabs, sizeof(double) * gdim * gdim, cudaMemcpyHostToDevice);
  cudaMemset(d_sg, 0, sizeof(double) * 3 * n_pts);
  cudaMemset(d_sv, 0, sizeof(double));
  cudaMemset(d_ss, 0, sizeof(double) * 6);

  test_sp::launch_twist_spline_fp64(1, gdim, h6, hinv6, 0, nullptr, d_i9, d_tabs, d_x, d_sg, d_sv, d_ss);
  cudaDeviceSynchronize();

  cudaMemcpy(h_sp_grad, d_sg, sizeof(double) * 3 * n_pts, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sp_val, d_sv, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_sp_sym6, d_ss, sizeof(double) * 6, cudaMemcpyDeviceToHost);

  cudaFree(d_x); cudaFree(d_g); cudaFree(d_s); cudaFree(d_p); cudaFree(d_m); cudaFree(d_i4);
  cudaFree(d_i9); cudaFree(d_tabs); cudaFree(d_sg); cudaFree(d_sv); cudaFree(d_ss);
  return 0;
}

extern "C" void run_host_ref(
    int32_t n_sites, const double* h6, const double* hinv6,
    const int32_t* h_mids, const int32_t* h_idx4, const double* h_par2,
    double* h_x, double* h_grad, double* h_sym6,
    int32_t gdim, const int32_t* h_idx9, const double* h_tabs,
    double* h_sp_grad, double* h_sp_val, double* h_sp_sym6) {
  test_fp::eval_place_local_frames_fp64(n_sites, h6, hinv6, 7, h_mids, h_idx4, h_par2, h_x);
  test_fp::eval_pullback_local_frames_fp64(n_sites, h6, hinv6, 7, h_mids, h_idx4, h_par2, h_x, h_grad, h_sym6);
  test_sp::eval_twist_spline_fp64(1, gdim, h6, hinv6, 0, h_idx9, h_tabs, h_x, h_sp_grad, h_sp_val, h_sp_sym6);
}
""",
        encoding="utf-8",
    )
    so_path = tmp_path / "gpu_test.so"
    proc = subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lib = ctypes.CDLL(str(so_path))

    h6 = np.array([15.0, 15.0, 15.0, 0.0, 0.0, 0.0], dtype=np.float64)
    hinv6 = np.array(
        [1.0 / 15.0, 1.0 / 15.0, 1.0 / 15.0, 0.0, 0.0, 0.0], dtype=np.float64
    )
    x_init = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, 0.1],
            [2.2, 1.3, 0.4],
            [3.5, 1.1, 1.2],
            [4.3, 2.3, 0.6],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    mids = np.array([1, 2, 3], dtype=np.int32)
    idx4 = np.array([5, 0, 1, 2, 6, 1, 2, 3, 7, 2, 3, 4], dtype=np.int32)
    par2 = np.array([0.35, 0.0, 0.28, 0.0, 0.15, 0.22], dtype=np.float64)
    g_init = np.zeros_like(x_init)
    g_init[5] = [0.5, -0.3, 0.2]
    g_init[6] = [-0.4, 0.7, -0.1]
    g_init[7] = [0.2, 0.1, -0.8]

    gdim = 12
    tabs = np.array(
        [
            [
                0.4 * math.cos(2.0 * math.pi * (a - b) / gdim)
                + 0.25 * math.sin(2.0 * math.pi * (2 * a + b) / gdim)
                for b in range(gdim)
            ]
            for a in range(gdim)
        ],
        dtype=np.float64,
    )
    idx9 = np.array([0, 1, 2, 3, 1, 2, 3, 4, 0], dtype=np.int32)

    xg, gg, sg = x_init.copy(), g_init.copy(), np.zeros(6, dtype=np.float64)
    spg_g, spv_g, sps_g = (
        np.zeros_like(x_init),
        np.zeros(1, dtype=np.float64),
        np.zeros(6, dtype=np.float64),
    )
    fn_g = lib.run_gpu_check
    fn_g.argtypes = [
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
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    assert (
        fn_g(
            len(x_init),
            3,
            h6.ctypes.data,
            hinv6.ctypes.data,
            mids.ctypes.data,
            idx4.ctypes.data,
            par2.ctypes.data,
            xg.ctypes.data,
            gg.ctypes.data,
            sg.ctypes.data,
            gdim,
            idx9.ctypes.data,
            tabs.ctypes.data,
            spg_g.ctypes.data,
            spv_g.ctypes.data,
            sps_g.ctypes.data,
        )
        == 0
    )

    xh, gh, sh = x_init.copy(), g_init.copy(), np.zeros(6, dtype=np.float64)
    spg_h, spv_h, sps_h = (
        np.zeros_like(x_init),
        np.zeros(1, dtype=np.float64),
        np.zeros(6, dtype=np.float64),
    )
    fn_h = lib.run_host_ref
    fn_h.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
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
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn_h(
        3,
        h6.ctypes.data,
        hinv6.ctypes.data,
        mids.ctypes.data,
        idx4.ctypes.data,
        par2.ctypes.data,
        xh.ctypes.data,
        gh.ctypes.data,
        sh.ctypes.data,
        gdim,
        idx9.ctypes.data,
        tabs.ctypes.data,
        spg_h.ctypes.data,
        spv_h.ctypes.data,
        sps_h.ctypes.data,
    )

    np.testing.assert_allclose(xg, xh, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gg, gh, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sg, sh, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(spg_g, spg_h, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(spv_g, spv_h, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sps_g, sps_h, rtol=1e-13, atol=1e-13)
