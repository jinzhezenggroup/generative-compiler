"""Tests for verified ``low_ir`` linear-algebra and cuFFT kernel migration."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from generative_compiler.backends._linalg_lowir import (
    build_all_linalg_and_fft_low_ir_kernels,
)
from generative_compiler.backends.fft_codegen import CUDA_CUFFT_SOURCE
from generative_compiler.backends.linalg_codegen import (
    CUDA_CUSOLVER_HELPERS,
    CUDA_LINALG_HELPERS,
)
from generative_compiler.low_ir import (
    AMD_MI300X_CAPABILITIES,
    APPLE_M3_CAPABILITIES,
    LowIrModule,
    compile_low_ir_for_target,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_linalg_and_fft_low_ir_kernels_emit_across_all_five_targets(
    tmp_path: Path,
) -> None:
    """Verify all 15 migrated linalg/FFT kernels emit cleanly across all 5 targets."""
    kernels = build_all_linalg_and_fft_low_ir_kernels()
    assert len(kernels) == 15
    mod = LowIrModule(kernels=kernels)

    art_cuda = compile_low_ir_for_target(mod, "cuda", emit_launch_wrappers=False)
    for k in kernels:
        assert f"void {k.name}(" in art_cuda.source
    assert "atomicCAS(" in art_cuda.source
    assert "isfinite(" in art_cuda.source

    art_hip = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_MI300X_CAPABILITIES, emit_launch_wrappers=False
    )
    for k in kernels:
        assert f"void {k.name}(" in art_hip.source

    art_metal = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_CAPABILITIES, emit_launch_wrappers=False
    )
    assert "atomic_compare_exchange_weak_explicit(" in art_metal.source
    for k in kernels:
        assert f"kernel void {k.name}(" in art_metal.source

    art_wgsl = compile_low_ir_for_target(mod, "wgsl", emit_launch_wrappers=False)
    for k in kernels:
        assert f"fn {k.name}(" in art_wgsl.source

    # Verify exported CUDA helper strings embed the low_ir-generated kernels
    for name in (
        "gc_cuda_batched_cholesky_kernel_f32",
        "gc_cuda_batched_cholesky_kernel_f64",
        "gc_cuda_batched_trsm_kernel_f32",
        "gc_cuda_batched_trsm_kernel_f64",
    ):
        assert f"void {name}(" in CUDA_LINALG_HELPERS
    for name in (
        "gc_cuda_symmetrize_copy_kernel_f32",
        "gc_cuda_symmetrize_copy_kernel_f64",
        "gc_cuda_zero_upper_rm_kernel_f32",
        "gc_cuda_zero_upper_rm_kernel_f64",
        "gc_cuda_transpose_2d_kernel_f32",
        "gc_cuda_transpose_2d_kernel_f64",
        "gc_cuda_eigh_cm_to_rm_canon_kernel_f32",
        "gc_cuda_eigh_cm_to_rm_canon_kernel_f64",
        "gc_cuda_propagate_info_err_kernel",
    ):
        assert f"void {name}(" in CUDA_CUSOLVER_HELPERS
    assert "void scale_complex_kernel_f32(" in CUDA_CUFFT_SOURCE
    assert "void scale_complex_kernel_f64(" in CUDA_CUFFT_SOURCE

    # Real NVCC compilation check when available
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        cu_p = tmp_path / "linalg_fft_lowir.cu"
        obj_p = tmp_path / "linalg_fft_lowir.o"
        cu_p.write_text(
            "#include <algorithm>\n#include <cmath>\n#include <cstdint>\n"
            "#include <type_traits>\n#include <cuda_runtime.h>\n"
            "#include <cublas_v2.h>\n#include <cusolverDn.h>\n"
            + CUDA_LINALG_HELPERS
            + "\n"
            + CUDA_CUSOLVER_HELPERS,
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "-arch=sm_80",
                "-O2",
                "-c",
                str(cu_p),
                "-o",
                str(obj_p),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"nvcc compile failed:\n{res.stderr}"

        cufft_p = tmp_path / "cufft_lowir.cu"
        cufft_obj = tmp_path / "cufft_lowir.o"
        cufft_p.write_text(CUDA_CUFFT_SOURCE, encoding="utf-8")
        res2 = subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "-arch=sm_80",
                "-O2",
                "-c",
                str(cufft_p),
                "-o",
                str(cufft_obj),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res2.returncode == 0, f"nvcc cuFFT compile failed:\n{res2.stderr}"

    # Real Apple Metal compilation check on macOS runners
    if sys.platform == "darwin" and shutil.which("xcrun") is not None:
        xcrun = shutil.which("xcrun")
        assert xcrun is not None
        probe = subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            msl_p = tmp_path / "linalg_fft_lowir.metal"
            air_p = tmp_path / "linalg_fft_lowir.air"
            msl_p.write_text(art_metal.source, encoding="utf-8")
            mres = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-c", str(msl_p), "-o", str(air_p)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert mres.returncode == 0, f"Metal compile failed:\n{mres.stderr}"


def test_linalg_and_fft_low_ir_kernels_execute_accurately_on_cpu_spmd(
    tmp_path: Path,
) -> None:
    """Compile and execute all 15 migrated linalg/FFT kernels on CPU C++17 SPMD."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++17 compiler available")
        return

    kernels = build_all_linalg_and_fft_low_ir_kernels()
    mod = LowIrModule(kernels=kernels)
    art_cpp = compile_low_ir_for_target(mod, "cpp", emit_launch_wrappers=False)

    driver = tmp_path / "run_linalg_spmd.cpp"
    driver.write_text(
        art_cpp.source
        + r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

static bool approx(double a, double b, double tol) {
  return std::fabs(a - b) <= tol;
}

int main() {
  // 1. Batched Cholesky (f64 & f32): 2 batches of 3x3 SPD (with asymmetric input to check symmetrization)
  {
    const int n = 3;
    const int64_t batch = 2;
    std::vector<double> a = {
      // batch 0: sym = [[4, 2, -2], [2, 5, 5], [-2, 5, 11]]
      4.0, 2.4, -1.6,
      1.6, 5.0,  5.2,
     -2.4, 4.8, 11.0,
      // batch 1: diag(9, 16, 25)
      9.0, 0.0, 0.0,
      0.0, 16.0, 0.0,
      0.0, 0.0, 25.0,
    };
    std::vector<double> l(batch * n * n, -99.0);
    int32_t err = 0;
    gc_cuda_batched_cholesky_kernel_f64(a.data(), l.data(), batch, n, &err);
    assert(err == 0);
    for (int b = 0; b < batch; ++b) {
      for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) assert(l[b * 9 + i * 3 + j] == 0.0);
      }
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          double dot = 0.0;
          for (int k = 0; k < n; ++k) dot += l[b * 9 + i * 3 + k] * l[b * 9 + j * 3 + k];
          double sym = 0.5 * (a[b * 9 + i * 3 + j] + a[b * 9 + j * 3 + i]);
          assert(approx(dot, sym, 1e-12));
        }
      }
    }
    // f32 variant
    std::vector<float> af(a.begin(), a.end());
    std::vector<float> lf(batch * n * n, -99.0f);
    err = 0;
    gc_cuda_batched_cholesky_kernel_f32(af.data(), lf.data(), batch, n, &err);
    assert(err == 0);
    for (int i = 0; i < batch * 9; ++i) assert(approx(lf[i], l[i], 1e-5));

    // Non-SPD sets d_err = 1 via CAS; nullptr d_err does not crash
    std::vector<double> bad = {-1.0, 0.0, 0.0, 1.0};
    std::vector<double> bad_l(4, 0.0);
    err = 0;
    gc_cuda_batched_cholesky_kernel_f64(bad.data(), bad_l.data(), 1, 2, &err);
    assert(err == 1);
    gc_cuda_batched_cholesky_kernel_f64(bad.data(), bad_l.data(), 1, 2, nullptr);
  }

  // 2. Batched TRSM (f64 & f32): forward, backward, transpose, unit_diag, and zero-diag error
  {
    const int n = 3;
    const int nrhs = 2;
    // Lower triangular L with non-unit diag
    std::vector<double> L = {
      2.0, 0.0, 0.0,
      3.0, 4.0, 0.0,
     -1.0, 2.0, 5.0,
    };
    // Upper triangular U = L^T
    std::vector<double> U = {
      2.0, 3.0, -1.0,
      0.0, 4.0,  2.0,
      0.0, 0.0,  5.0,
    };
    std::vector<double> X_true = {
      1.0, -2.0,
      3.0,  0.5,
     -4.0,  1.5,
    };
    auto check_trsm = [&](const std::vector<double>& A, int lower, int trans, int unit_diag) {
      std::vector<double> B(n * nrhs, 0.0);
      for (int i = 0; i < n; ++i) {
        for (int c = 0; c < nrhs; ++c) {
          double s = 0.0;
          for (int k = 0; k < n; ++k) {
            bool active = lower ? (trans ? (k >= i) : (k <= i)) : (trans ? (k <= i) : (k >= i));
            if (!active) continue;
            double a_ik = (unit_diag && i == k) ? 1.0 : (trans ? A[k * n + i] : A[i * n + k]);
            s += a_ik * X_true[k * nrhs + c];
          }
          B[i * nrhs + c] = s;
        }
      }
      std::vector<double> X(n * nrhs, 0.0);
      int32_t err = 0;
      gc_cuda_batched_trsm_kernel_f64(A.data(), B.data(), X.data(), 1, n, nrhs, lower, trans, unit_diag, &err);
      assert(err == 0);
      for (int idx = 0; idx < n * nrhs; ++idx) assert(approx(X[idx], X_true[idx], 1e-12));

      std::vector<float> Af(A.begin(), A.end()), Bf(B.begin(), B.end()), Xf(n * nrhs, 0.0f);
      gc_cuda_batched_trsm_kernel_f32(Af.data(), Bf.data(), Xf.data(), 1, n, nrhs, lower, trans, unit_diag, &err);
      assert(err == 0);
      for (int idx = 0; idx < n * nrhs; ++idx) assert(approx(Xf[idx], X_true[idx], 1e-5));
    };
    check_trsm(L, 1, 0, 0);
    check_trsm(L, 1, 1, 0);
    check_trsm(U, 0, 0, 0);
    check_trsm(U, 0, 1, 0);
    check_trsm(L, 1, 0, 1);

    // Zero diagonal -> d_err = 2
    std::vector<double> sing = {0.0, 0.0, 1.0, 2.0};
    std::vector<double> rhs = {1.0, 2.0};
    std::vector<double> out(2, 0.0);
    int32_t err = 0;
    gc_cuda_batched_trsm_kernel_f64(sing.data(), rhs.data(), out.data(), 1, 2, 1, 1, 0, 0, &err);
    assert(err == 2);
  }

  // 3. Symmetrize copy, zero_upper_rm, transpose_2d, eigh_cm_to_rm_canon
  {
    std::vector<double> a = {1.0, 2.0, 6.0, 4.0};
    std::vector<double> s(4, 0.0);
    gc_cuda_symmetrize_copy_kernel_f64(a.data(), s.data(), 2);
    assert(approx(s[0], 1.0, 1e-12) && approx(s[1], 4.0, 1e-12) &&
           approx(s[2], 4.0, 1e-12) && approx(s[3], 4.0, 1e-12));

    std::vector<float> af = {1.0f, 2.0f, 6.0f, 4.0f}, sf(4, 0.0f);
    gc_cuda_symmetrize_copy_kernel_f32(af.data(), sf.data(), 2);
    assert(approx(sf[1], 4.0, 1e-6) && approx(sf[2], 4.0, 1e-6));

    std::vector<double> m = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    gc_cuda_zero_upper_rm_kernel_f64(m.data(), 3);
    assert(m[0] == 1 && m[1] == 0 && m[2] == 0 && m[3] == 4 && m[4] == 5 && m[5] == 0 && m[8] == 9);
    std::vector<float> mf = {1, 2, 3, 4};
    gc_cuda_zero_upper_rm_kernel_f32(mf.data(), 2);
    assert(mf[0] == 1 && mf[1] == 0 && mf[2] == 3 && mf[3] == 4);

    // 2x3 -> 3x2 transpose
    std::vector<double> src = {1, 2, 3, 4, 5, 6};
    std::vector<double> dst(6, 0.0);
    gc_cuda_transpose_2d_kernel_f64(src.data(), dst.data(), 2, 3);
    std::vector<double> exp_t = {1, 4, 2, 5, 3, 6};
    for (int i = 0; i < 6; ++i) assert(dst[i] == exp_t[i]);
    std::vector<float> srcf = {1, 2, 3, 4, 5, 6}, dstf(6, 0.0f);
    gc_cuda_transpose_2d_kernel_f32(srcf.data(), dstf.data(), 2, 3);
    for (int i = 0; i < 6; ++i) assert(dstf[i] == exp_t[i]);

    // eigh_cm_to_rm_canon: col 0 = [0.2, -0.98] (max abs is -0.98 -> flip sign!), col 1 = [0.98, 0.2] (keep sign)
    std::vector<double> v_cm = {0.2, -0.98, 0.98, 0.2};
    std::vector<double> v_rm(4, 0.0);
    gc_cuda_eigh_cm_to_rm_canon_kernel_f64(v_cm.data(), v_rm.data(), 2);
    assert(approx(v_rm[0], -0.2, 1e-12) && approx(v_rm[1], 0.98, 1e-12) &&
           approx(v_rm[2], 0.98, 1e-12) && approx(v_rm[3], 0.2, 1e-12));
    std::vector<float> v_cmf = {0.2f, -0.98f, 0.98f, 0.2f}, v_rmf(4, 0.0f);
    gc_cuda_eigh_cm_to_rm_canon_kernel_f32(v_cmf.data(), v_rmf.data(), 2);
    assert(approx(v_rmf[0], -0.2, 1e-6) && approx(v_rmf[2], 0.98, 1e-6));
  }

  // 4. propagate_info_err_kernel (CAS preserves first non-zero error, null-safe)
  {
    int32_t info = 0, err = 0;
    gc_cuda_propagate_info_err_kernel(&info, &err, 4);
    assert(err == 0);
    info = 7;
    gc_cuda_propagate_info_err_kernel(&info, &err, 4);
    assert(err == 4);
    gc_cuda_propagate_info_err_kernel(&info, &err, 9);
    assert(err == 4);
    gc_cuda_propagate_info_err_kernel(nullptr, &err, 9);
    gc_cuda_propagate_info_err_kernel(&info, nullptr, 9);
    assert(err == 4);
  }

  // 5. scale_complex_kernel (f64 & f32)
  {
    std::vector<double> d = {1.0, -2.0, 3.0, 4.0, 99.0};
    scale_complex_kernel_f64(d.data(), 4, 0.25);
    assert(approx(d[0], 0.25, 1e-12) && approx(d[1], -0.5, 1e-12) &&
           approx(d[2], 0.75, 1e-12) && approx(d[3], 1.0, 1e-12) &&
           d[4] == 99.0);
    std::vector<float> df = {2.0f, -4.0f, 6.0f, 8.0f, 99.0f};
    scale_complex_kernel_f32(df.data(), 4, 0.5f);
    assert(approx(df[0], 1.0, 1e-6) && approx(df[1], -2.0, 1e-6) &&
           approx(df[2], 3.0, 1e-6) && approx(df[3], 4.0, 1e-6) &&
           df[4] == 99.0f);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "run_linalg_spmd"
    res = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(driver),
            "-o",
            str(exe),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CPU SPMD compile failed:\n{res.stderr}"
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, f"CPU SPMD execution failed:\n{run.stderr}"


def test_handwritten_cuda_global_ratchet_counts_non_docstring_strings(
    tmp_path: Path,
) -> None:
    """Verify the boundary AST ratchet ignores docstrings and counts CUDA __global__ strings."""
    import importlib.util
    from pathlib import Path as _Path

    tool_path = (
        _Path(__file__).resolve().parents[2] / "tools" / "check_compiler_boundaries.py"
    )
    spec = importlib.util.spec_from_file_location(
        "check_compiler_boundaries", tool_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample = tmp_path / "sample.py"
    sample.write_text(
        '"""Module docstring mentioning __global__ is ignored."""\n'
        "def f():\n"
        '    """Function docstring mentioning __global__ is ignored."""\n'
        '    return "__global__ void k1() {} __global__ void k2() {}"\n',
        encoding="utf-8",
    )
    assert mod._count_handwritten_cuda_globals(sample) == 2
    assert mod._check_handwritten_cuda_global_ratchet() == []
