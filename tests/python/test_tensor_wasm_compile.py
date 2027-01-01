"""Unit tests for generic TensorIR WASM32 SIMD128 compilation and runtime kernels.

Covers:
1. Generic ``tensor.wasm_compile`` API (``generic_wasm_exported_functions``,
   ``compile_wasm_cpp``, ``export_wasm_program``) with a stub ``em++`` driver.
2. Delegation from ``mlip.wasm_export.compile_mlip_wasm_bundle`` and
   ``export_traced_mlip_bundle(..., relaxed_simd=...)`` onto ``compile_wasm_cpp``.
3. Real C++17 compilation (``-Wall -Wextra -Werror -Wshadow -ffp-contract=off``)
   and bit-for-bit numerical verification of every ``__wasm_simd128__`` and
   ``__wasm_relaxed_simd__`` kernel in ``src/tensor/cpu_resident_runtime.hpp``
   (``validate_real_span``, ``gemv_rows<true/false>``, and BLIS
   ``gemm_rowmajor_ptrs`` across ``NN/NT/TN/TT`` in ``float32`` and ``float64``)
   against a spec-exact mock ``<wasm_simd128.h>``.
"""

from __future__ import annotations

import json
import platform
import shutil
import stat
import subprocess
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer, TracedMlipProgram
from generative_compiler.mlip.spec import MlipModelSpec
from generative_compiler.mlip.wasm_export import (
    compile_mlip_wasm_bundle,
    export_traced_mlip_bundle,
)
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    WasmProgramArtifact,
    compile_wasm_cpp,
    einsum,
    export_wasm_program,
    generic_wasm_exported_functions,
    input_tensor,
    tanh,
)

# Spec-exact C++17 mock of LLVM/Emscripten <wasm_simd128.h> covering every
# intrinsic used by src/tensor/cpu_resident_runtime.hpp so CI without emsdk
# still compiles and executes all WASM SIMD128 & Relaxed SIMD code paths.
_MOCK_WASM_SIMD128_H = r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

struct alignas(16) v128_t {
  unsigned char b[16];
};

static inline v128_t wasm_v128_load(const void* ptr) noexcept {
  v128_t out{};
  std::memcpy(out.b, ptr, 16);
  return out;
}

static inline void wasm_v128_store(void* ptr, v128_t v) noexcept {
  std::memcpy(ptr, v.b, 16);
}

static inline v128_t wasm_v128_load32_splat(const void* ptr) noexcept {
  std::uint32_t x = 0;
  std::memcpy(&x, ptr, 4);
  v128_t out{};
  for (int i = 0; i < 4; ++i) std::memcpy(out.b + i * 4, &x, 4);
  return out;
}

static inline v128_t wasm_v128_load64_splat(const void* ptr) noexcept {
  std::uint64_t x = 0;
  std::memcpy(&x, ptr, 8);
  v128_t out{};
  for (int i = 0; i < 2; ++i) std::memcpy(out.b + i * 8, &x, 8);
  return out;
}

static inline v128_t wasm_f32x4_splat(float x) noexcept {
  v128_t out{};
  for (int i = 0; i < 4; ++i) std::memcpy(out.b + i * 4, &x, 4);
  return out;
}

static inline v128_t wasm_f64x2_splat(double x) noexcept {
  v128_t out{};
  for (int i = 0; i < 2; ++i) std::memcpy(out.b + i * 8, &x, 8);
  return out;
}

static inline v128_t wasm_i32x4_splat(std::int32_t x) noexcept {
  v128_t out{};
  for (int i = 0; i < 4; ++i) std::memcpy(out.b + i * 4, &x, 4);
  return out;
}

static inline v128_t wasm_i64x2_splat(std::int64_t x) noexcept {
  v128_t out{};
  for (int i = 0; i < 2; ++i) std::memcpy(out.b + i * 8, &x, 8);
  return out;
}

static inline v128_t wasm_v128_and(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 16; ++i) out.b[i] = static_cast<unsigned char>(a.b[i] & b.b[i]);
  return out;
}

static inline v128_t wasm_v128_or(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 16; ++i) out.b[i] = static_cast<unsigned char>(a.b[i] | b.b[i]);
  return out;
}

static inline bool wasm_v128_any_true(v128_t a) noexcept {
  unsigned char acc = 0;
  for (int i = 0; i < 16; ++i) acc |= a.b[i];
  return acc != 0;
}

static inline v128_t wasm_i32x4_eq(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 4; ++i) {
    std::uint32_t x = 0, y = 0;
    std::memcpy(&x, a.b + i * 4, 4);
    std::memcpy(&y, b.b + i * 4, 4);
    const std::uint32_t m = (x == y) ? 0xffffffffu : 0u;
    std::memcpy(out.b + i * 4, &m, 4);
  }
  return out;
}

static inline v128_t wasm_i64x2_eq(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 2; ++i) {
    std::uint64_t x = 0, y = 0;
    std::memcpy(&x, a.b + i * 8, 8);
    std::memcpy(&y, b.b + i * 8, 8);
    const std::uint64_t m = (x == y) ? 0xffffffffffffffffULL : 0ULL;
    std::memcpy(out.b + i * 8, &m, 8);
  }
  return out;
}

static inline v128_t wasm_f32x4_add(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 4; ++i) {
    float x = 0.0f, y = 0.0f;
    std::memcpy(&x, a.b + i * 4, 4);
    std::memcpy(&y, b.b + i * 4, 4);
    const float r = x + y;
    std::memcpy(out.b + i * 4, &r, 4);
  }
  return out;
}

static inline v128_t wasm_f32x4_mul(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 4; ++i) {
    float x = 0.0f, y = 0.0f;
    std::memcpy(&x, a.b + i * 4, 4);
    std::memcpy(&y, b.b + i * 4, 4);
    const float r = x * y;
    std::memcpy(out.b + i * 4, &r, 4);
  }
  return out;
}

static inline v128_t wasm_f64x2_add(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 2; ++i) {
    double x = 0.0, y = 0.0;
    std::memcpy(&x, a.b + i * 8, 8);
    std::memcpy(&y, b.b + i * 8, 8);
    const double r = x + y;
    std::memcpy(out.b + i * 8, &r, 8);
  }
  return out;
}

static inline v128_t wasm_f64x2_mul(v128_t a, v128_t b) noexcept {
  v128_t out{};
  for (int i = 0; i < 2; ++i) {
    double x = 0.0, y = 0.0;
    std::memcpy(&x, a.b + i * 8, 8);
    std::memcpy(&y, b.b + i * 8, 8);
    const double r = x * y;
    std::memcpy(out.b + i * 8, &r, 8);
  }
  return out;
}

static inline v128_t wasm_f32x4_relaxed_madd(v128_t a, v128_t b, v128_t c) noexcept {
  v128_t out{};
  for (int i = 0; i < 4; ++i) {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    std::memcpy(&x, a.b + i * 4, 4);
    std::memcpy(&y, b.b + i * 4, 4);
    std::memcpy(&z, c.b + i * 4, 4);
    const float r = std::fma(x, y, z);
    std::memcpy(out.b + i * 4, &r, 4);
  }
  return out;
}

static inline v128_t wasm_f64x2_relaxed_madd(v128_t a, v128_t b, v128_t c) noexcept {
  v128_t out{};
  for (int i = 0; i < 2; ++i) {
    double x = 0.0, y = 0.0, z = 0.0;
    std::memcpy(&x, a.b + i * 8, 8);
    std::memcpy(&y, b.b + i * 8, 8);
    std::memcpy(&z, c.b + i * 8, 8);
    const double r = std::fma(x, y, z);
    std::memcpy(out.b + i * 8, &r, 8);
  }
  return out;
}

static inline v128_t wasm_i32x4_shuffle(v128_t a, v128_t b, int i0, int i1, int i2, int i3) noexcept {
  std::uint32_t src[8];
  std::memcpy(src + 0, a.b, 16);
  std::memcpy(src + 4, b.b, 16);
  std::uint32_t dst[4] = {src[i0], src[i1], src[i2], src[i3]};
  v128_t out{};
  std::memcpy(out.b, dst, 16);
  return out;
}

static inline v128_t wasm_i64x2_shuffle(v128_t a, v128_t b, int i0, int i1) noexcept {
  std::uint64_t src[4];
  std::memcpy(src + 0, a.b, 16);
  std::memcpy(src + 2, b.b, 16);
  std::uint64_t dst[2] = {src[i0], src[i1]};
  v128_t out{};
  std::memcpy(out.b, dst, 16);
  return out;
}
"""

_WASM_KERNEL_HARNESS_CPP = r"""
#if defined(__AVX2__) || defined(__AVX512F__)
#error "WASM SIMD128 harness must compile with AVX2/AVX-512 disabled so __wasm_simd128__ kernels execute"
#endif
#include "cpu_resident_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace generativeqc_tensor_cpu_resident;

template <class T>
static T fill_val(std::size_t idx, std::size_t salt) noexcept {
  // Deterministic non-trivial signed values exercising rounding across lanes.
  const std::int64_t s = static_cast<std::int64_t>((idx * 1315423911ULL + salt * 2654435761ULL) & 0xFFFFULL) - 32768;
  return static_cast<T>(static_cast<double>(s) / 4096.0);
}

template <class T, bool TransA, bool TransB>
static int verify_gemm(std::int64_t batch, std::int64_t m, std::int64_t n, std::int64_t k,
                       T alpha, bool relaxed) {
  const std::size_t sa = static_cast<std::size_t>(batch * m * k);
  const std::size_t sb = static_cast<std::size_t>(batch * k * n);
  const std::size_t sc = static_cast<std::size_t>(batch * m * n);
  std::vector<T> A(sa), B(sb), C(sc, static_cast<T>(0)), Ref(sc, static_cast<T>(0));
  for (std::size_t i = 0; i < sa; ++i) A[i] = fill_val<T>(i, 17);
  for (std::size_t i = 0; i < sb; ++i) B[i] = fill_val<T>(i, 31);

  for (std::int64_t b = 0; b < batch; ++b) {
    const T* a_ptr = A.data() + b * m * k;
    const T* b_ptr = B.data() + b * k * n;
    T* r_ptr = Ref.data() + b * m * n;
    for (std::int64_t i = 0; i < m; ++i) {
      for (std::int64_t j = 0; j < n; ++j) {
        T acc = static_cast<T>(0);
        for (std::int64_t p = 0; p < k; ++p) {
          const T av = TransA ? a_ptr[p * m + i] : a_ptr[i * k + p];
          const T bv = TransB ? b_ptr[j * k + p] : b_ptr[p * n + j];
          acc = relaxed ? std::fma(av, bv, acc) : (acc + av * bv);
        }
        r_ptr[i * n + j] = alpha * acc;
      }
    }
  }

  int err = 0;
  gemm_rowmajor_ptrs<T, TransA, TransB>(
      reinterpret_cast<unsigned char*>(A.data()), 0u,
      reinterpret_cast<unsigned char*>(B.data()), 0u,
      reinterpret_cast<unsigned char*>(C.data()), 0u,
      batch, m, n, k, alpha, &err, 7);
  if (err != 0) {
    std::fprintf(stderr, "unexpected gemm err=%d\n", err);
    return 1;
  }
  if (!relaxed) {
    if (std::memcmp(C.data(), Ref.data(), sc * sizeof(T)) != 0) {
      for (std::size_t i = 0; i < sc; ++i) {
        if (std::memcmp(&C[i], &Ref[i], sizeof(T)) != 0) {
          std::fprintf(stderr, "bit mismatch idx=%zu got=%.17g ref=%.17g (m=%lld n=%lld k=%lld)\n",
                       i, static_cast<double>(C[i]), static_cast<double>(Ref[i]),
                       static_cast<long long>(m), static_cast<long long>(n),
                       static_cast<long long>(k));
          return 2;
        }
      }
    }
  } else {
    const double tol = sizeof(T) == 4 ? 1e-4 : 1e-11;
    for (std::size_t i = 0; i < sc; ++i) {
      const double diff = std::fabs(static_cast<double>(C[i]) - static_cast<double>(Ref[i]));
      const double scale = 1.0 + std::fabs(static_cast<double>(Ref[i]));
      if (diff > tol * scale) {
        std::fprintf(stderr, "relaxed mismatch idx=%zu diff=%.17g\n", i, diff);
        return 3;
      }
    }
  }
  return 0;
}

template <class T>
static int verify_validate_span() {
  std::vector<T> vals(37, static_cast<T>(1.25));
  int err = 0;
  validate_real_span<T>(reinterpret_cast<const unsigned char*>(vals.data()), 0u, vals.size(), &err, 3);
  if (err != 0) return 10;
  const std::size_t bad_indices[] = {0, 1, 7, 8, 15, 16, 36};
  for (std::size_t idx : bad_indices) {
    std::vector<T> cur = vals;
    cur[idx] = std::numeric_limits<T>::quiet_NaN();
    int e1 = 0;
    validate_real_span<T>(reinterpret_cast<const unsigned char*>(cur.data()), 0u, cur.size(), &e1, 5);
    if (e1 != 6) return 11;
    cur[idx] = std::numeric_limits<T>::infinity();
    int e2 = 0;
    validate_real_span<T>(reinterpret_cast<const unsigned char*>(cur.data()), 0u, cur.size(), &e2, 9);
    if (e2 != 10) return 12;
  }
  return 0;
}

int main() {
#if defined(__wasm_relaxed_simd__) && defined(GENERATIVEQC_WASM_RELAXED_FMA)
  constexpr bool kRelaxed = true;
#else
  constexpr bool kRelaxed = false;
#endif
  if (int rc = verify_validate_span<float>()) return rc;
  if (int rc = verify_validate_span<double>()) return rc + 100;

  // Multi-KC (k=71 > KC=64) + non-multiple MR/NR (m=37, n=67) across all 4 layouts
  if (int rc = verify_gemm<float, false, false>(2, 37, 67, 71, 1.5f, kRelaxed)) return rc;
  if (int rc = verify_gemm<float, false, true>(1, 37, 67, 71, -0.75f, kRelaxed)) return rc;
  if (int rc = verify_gemm<float, true, false>(1, 37, 67, 71, 1.25f, kRelaxed)) return rc;
  if (int rc = verify_gemm<float, true, true>(2, 37, 67, 71, 0.5f, kRelaxed)) return rc;

  if (int rc = verify_gemm<double, false, false>(2, 37, 67, 71, 1.5, kRelaxed)) return rc;
  if (int rc = verify_gemm<double, false, true>(1, 37, 67, 71, -0.75, kRelaxed)) return rc;
  if (int rc = verify_gemm<double, true, false>(1, 37, 67, 71, 1.25, kRelaxed)) return rc;
  if (int rc = verify_gemm<double, true, true>(2, 37, 67, 71, 0.5, kRelaxed)) return rc;

  // GEMV paths: n == 1 (gemv_rows<T, TransA>) and m == 1 (gemv_rows<T, !TransB>)
  // with non-multiple row and k counts (13, 29, 69).
  if (int rc = verify_gemm<float, false, false>(1, 13, 1, 29, 1.25f, kRelaxed)) return rc;
  if (int rc = verify_gemm<float, true, false>(1, 19, 1, 29, -0.5f, kRelaxed)) return rc;
  if (int rc = verify_gemm<float, false, false>(1, 1, 19, 29, 1.25f, kRelaxed)) return rc;
  if (int rc = verify_gemm<float, false, true>(1, 1, 13, 29, -0.5f, kRelaxed)) return rc;

  if (int rc = verify_gemm<double, false, false>(1, 13, 1, 29, 1.25, kRelaxed)) return rc;
  if (int rc = verify_gemm<double, true, false>(1, 19, 1, 29, -0.5, kRelaxed)) return rc;
  if (int rc = verify_gemm<double, false, false>(1, 1, 19, 29, 1.25, kRelaxed)) return rc;
  if (int rc = verify_gemm<double, false, true>(1, 1, 13, 29, -0.5, kRelaxed)) return rc;

  return 0;
}
"""


def _make_fake_emxx(tmp_path: Path) -> tuple[Path, Path]:
    """Create an executable fake ``em++`` script that records each invocation's argv."""
    fake_emxx = tmp_path / "fake_emxx.sh"
    args_log = tmp_path / "emxx_invocations.jsonl"
    fake_emxx.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
argv = sys.argv[1:]
with open({str(args_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(argv) + "\\n")
out = None
is_compile_only = "-c" in argv
for idx, tok in enumerate(argv):
    if tok == "-o" and idx + 1 < len(argv):
        out = pathlib.Path(argv[idx + 1])
if out is not None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if is_compile_only:
        out.write_bytes(b"fake-obj")
    else:
        out.write_text("// fake mjs\\n", encoding="utf-8")
        out.with_suffix(".wasm").write_bytes(b"\\x00asm\\x01\\x00\\x00\\x00")
""",
        encoding="utf-8",
    )
    fake_emxx.chmod(fake_emxx.stat().st_mode | stat.S_IEXEC)
    return fake_emxx, args_log


def test_generic_wasm_exported_functions_and_validation(tmp_path: Path) -> None:
    syms = generic_wasm_exported_functions("custom_")
    assert "_malloc" in syms and "_free" in syms
    assert "_custom_model_create" in syms
    assert "_custom_model_run" in syms
    assert "_custom_model_run_bound" in syms
    assert "_custom_model_slot_ptr" in syms
    assert "_custom_model_slot_bytes" in syms

    dummy_cpp = tmp_path / "dummy.cpp"
    dummy_cpp.write_text("int main() { return 0; }\n", encoding="utf-8")

    with pytest.raises(ValueError, match="relaxed_simd=True requires simd=True"):
        compile_wasm_cpp(
            dummy_cpp,
            tmp_path / "out",
            stem="bad",
            simd=False,
            relaxed_simd=True,
        )
    with pytest.raises(ValueError, match="stack_size_bytes"):
        compile_wasm_cpp(
            dummy_cpp,
            tmp_path / "out",
            stem="bad_stack",
            stack_size_bytes=1024,
        )


def test_export_wasm_program_generic_st_mt_and_relaxed_simd(tmp_path: Path) -> None:
    b_idx = Index("b", IndexSpace("B", "batch", 4))
    k_idx = Index("k", IndexSpace("K", "matrix", 8))
    m_idx = Index("m", IndexSpace("M", "matrix", 6))
    x_in = input_tensor("X", TensorSpec((b_idx, k_idx), dtype="float32", role="input"))
    w_in = input_tensor("W", TensorSpec((k_idx, m_idx), dtype="float32", role="input"))
    y_out = tanh(einsum("bk,km->bm", x_in, w_in))
    prog = Program({"Y": y_out})
    w_val = np.linspace(-0.5, 0.5, 48, dtype=np.float32).reshape(8, 6)

    fake_emxx, args_log = _make_fake_emxx(tmp_path)
    out_dir = tmp_path / "generic_bundle"
    art = export_wasm_program(
        prog,
        out_dir,
        name="generic_mlp",
        dynamic_axes={"X": {0: "B"}},
        symbol_order=("B",),
        weight_feeds={"W": w_val},
        compile_wasm=True,
        compile_wasm_mt=True,
        relaxed_simd=False,
        pthread_pool_size=4,
        emxx=str(fake_emxx),
        compiler_cache=None,
        extra_exported_functions=("_gqc_model_run_bound", "_custom_hook"),
    )
    assert isinstance(art, WasmProgramArtifact)
    assert art.cpp_path.is_file()
    assert art.weights_path.is_file()
    assert art.manifest_path.is_file()
    assert art.wasm_path is not None and art.wasm_path.is_file()
    assert art.js_glue_path is not None and art.js_glue_path.is_file()
    assert art.wasm_mt_path is not None and art.wasm_mt_path.is_file()
    assert art.js_mt_glue_path is not None and art.js_mt_glue_path.is_file()
    assert art.wasm_mt_path.name == "generic_mlp_mt.wasm"

    invocations = [
        json.loads(line)
        for line in args_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(invocations) == 2
    st_args, mt_args = invocations
    assert "-msimd128" in st_args
    assert "-ffp-contract=off" in st_args
    assert "-mrelaxed-simd" not in st_args
    assert "-sSTACK_SIZE=1048576" in st_args
    exported_arg = next(a for a in st_args if a.startswith("-sEXPORTED_FUNCTIONS="))
    exported_syms = json.loads(exported_arg.split("=", 1)[1])
    assert "_gqc_model_run_bound" in exported_syms
    assert "_custom_hook" in exported_syms
    assert exported_syms.count("_gqc_model_run_bound") == 1

    assert "-pthread" in mt_args
    assert "-DGENERATIVEQC_CPU_RESIDENT_THREADS" in mt_args
    assert "-sUSE_PTHREADS=1" in mt_args
    assert "-sSHARED_MEMORY=1" in mt_args

    # Exercise relaxed_simd=True and >2 MB split compile+link path.
    args_log.unlink()
    big_cpp = tmp_path / "big_aot.cpp"
    big_cpp.write_text("//" + ("x" * 2_050_000) + "\n", encoding="utf-8")
    w_big, j_big = compile_wasm_cpp(
        big_cpp,
        tmp_path / "big_out",
        stem="big_model",
        emxx=str(fake_emxx),
        compiler_cache=None,
        relaxed_simd=True,
    )
    assert w_big.is_file() and j_big.is_file()
    big_invocations = [
        json.loads(line)
        for line in args_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(big_invocations) == 2
    compile_args, link_args = big_invocations
    assert "-c" in compile_args
    assert "-O3" in compile_args
    assert "-msimd128" in compile_args
    assert "-mrelaxed-simd" in compile_args
    assert "-DGENERATIVEQC_WASM_RELAXED_FMA" in compile_args
    assert "-ffp-contract=off" not in compile_args
    assert "-O1" in link_args
    assert "-mrelaxed-simd" in link_args


def test_mlip_wasm_export_delegates_relaxed_simd(tmp_path: Path) -> None:
    tr = ArrayApiTracer()
    coords = tr.register_input("coords", (3, 3), dtype="float32")
    atype = tr.register_input("atype", (3,), dtype="int64")
    src_idx = tr.register_input("src_idx", (4,), dtype="int64")
    dst_idx = tr.register_input("dst_idx", (4,), dtype="int64")
    e_bias = tr.register_input("e_bias", (2,), dtype="float32")
    with tr.activate():
        atom_bias = tr.take(e_bias, atype, axis=0)
        dvec = tr.take(coords, dst_idx, axis=0) - tr.take(coords, src_idx, axis=0)
        energy = tr.sum(dvec * dvec) + tr.sum(atom_bias)
        forces = coords * (-2.0)
    prog = Program({"energy": energy.node, "forces": forces.node})
    traced = TracedMlipProgram(
        program=prog,
        dynamic_axes={
            "coords": {0: "N"},
            "atype": {0: "N"},
            "src_idx": {0: "E"},
            "dst_idx": {0: "E"},
        },
        symbol_order=("N", "E"),
        weight_feeds={"e_bias": np.array([0.1, -0.2], dtype=np.float32)},
        seed_input_name="coords",
        index_target_symbols={"src_idx": "N", "dst_idx": "N"},
    )
    spec = MlipModelSpec(
        architecture="toy-mlip",
        type_map=("H", "O"),
        rcut=4.0,
        training_level="unit-test",
    )

    fake_emxx, args_log = _make_fake_emxx(tmp_path)
    art = export_traced_mlip_bundle(
        traced,
        spec,
        tmp_path / "mlip_relaxed",
        model_id="toy_relaxed",
        shard_mb=0,
        compile_wasm=True,
        relaxed_simd=True,
        emxx=str(fake_emxx),
        compiler_cache=None,
    )
    assert art.wasm_path is not None and art.wasm_path.is_file()
    # Direct compile_mlip_wasm_bundle without explicit tensor_include_dir also works.
    w2, j2 = compile_mlip_wasm_bundle(
        art.cpp_path,
        tmp_path / "mlip_relaxed_direct",
        model_id="toy_direct",
        emxx=str(fake_emxx),
        compiler_cache=None,
        relaxed_simd=True,
    )
    assert w2.is_file() and j2.is_file()
    invocations = [
        json.loads(line)
        for line in args_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(invocations) == 2
    for argv in invocations:
        assert "-msimd128" in argv
        assert "-mrelaxed-simd" in argv
        assert "-DGENERATIVEQC_WASM_RELAXED_FMA" in argv
        assert "-ffp-contract=off" not in argv


@pytest.mark.parametrize(
    ("relaxed", "threaded"), [(False, False), (True, False), (False, True)]
)
def test_wasm_simd128_runtime_kernels_compile_and_verify(
    tmp_path: Path, relaxed: bool, threaded: bool
) -> None:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No host C++17 compiler available for WASM SIMD128 kernel check")
    assert cxx is not None

    mock_inc = tmp_path / "mock_inc"
    mock_inc.mkdir()
    (mock_inc / "wasm_simd128.h").write_text(_MOCK_WASM_SIMD128_H, encoding="utf-8")

    harness = tmp_path / "wasm_simd_harness.cpp"
    harness.write_text(_WASM_KERNEL_HARNESS_CPP, encoding="utf-8")
    tag = f"{'relaxed' if relaxed else 'strict'}_{'mt' if threaded else 'st'}"
    exe = tmp_path / f"wasm_simd_{tag}"
    tensor_inc = Path(__file__).resolve().parents[2] / "src" / "tensor"

    cmd: list[str] = [
        cxx,
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wshadow",
        "-D__EMSCRIPTEN__",
        "-D__wasm_simd128__",
    ]
    # Disable host x86 AVX2/AVX-512 (enabled by default on x86-64-v3 toolchains
    # such as Ubuntu 26.04) so the harness exercises the #elif defined(__wasm_simd128__)
    # kernels rather than AVX2.
    if platform.machine().lower() in ("x86_64", "amd64", "i386", "i686"):
        cmd.extend(["-mno-avx2", "-mno-avx512f"])
    cmd.extend(
        [
            "-I",
            str(mock_inc),
            "-I",
            str(tensor_inc),
            str(harness),
            "-o",
            str(exe),
            "-lm",
        ]
    )
    if relaxed:
        cmd.extend(["-D__wasm_relaxed_simd__", "-DGENERATIVEQC_WASM_RELAXED_FMA"])
    else:
        cmd.append("-ffp-contract=off")
    if threaded:
        cmd.extend(
            [
                "-pthread",
                "-DGENERATIVEQC_CPU_RESIDENT_THREADS",
                "-DGENERATIVEQC_CPU_RESIDENT_MAX_THREADS=4u",
            ]
        )

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"WASM SIMD128 harness compile failed:\n{proc.stderr}"
    run_proc = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run_proc.returncode == 0, (
        f"WASM SIMD128 harness verification failed (rc={run_proc.returncode}):\n"
        f"{run_proc.stderr}"
    )
