"""Native O(N log N) CPU (Cooley-Tukey / Bluestein + OpenMP) and CUDA (cuFFT) N-D FFT engine.

Provides a high-throughput native FFT/IFFT backend complementing the algebraic
real-split DFT lowering in :mod:`generative_compiler.tensor.complex_lowering`:

- **CPU**: Self-contained C++17 Cooley-Tukey radix-2 FFT with Bluestein
  chirp-z fallback for arbitrary non-power-of-two lengths, parallelized across
  batch/outer slices via OpenMP when available.
- **CUDA**: Native ``cuFFT`` (``cufftPlanMany`` with cached plan handles per
  context, asynchronous stream execution, ``CUFFT_C2C`` / ``CUFFT_Z2Z``),
  delivering full GPU memory bandwidth for 3D PME grids (64^3--128^3+) and
  large-grid spectral PDE / FNO workloads.

Both backends support 1D/2D/3D (and arbitrary-rank) N-D transforms along any
tuple of axes, all three NumPy/PyTorch/Array-API normalization modes
(``"backward"``, ``"ortho"``, ``"forward"``), both ``complex64`` and
``complex128``, and both NumPy and zero-copy raw-pointer execution.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import math
import shutil
import threading
import typing
from pathlib import Path

from generative_compiler.common.cuda_target import normalize_cuda_architecture

from ._linalg_lowir import emit_cuda_scale_complex_low_ir_kernels
from .cpu.selfhosted_runtime import (
    HostTensor,
    _default_cache_dir,
    _find_cxx_compiler,
    _load_cdll,
)
from .cpu.selfhosted_runtime import (
    _atomic_build_shared as _cpu_atomic_build_shared,
)

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    import numpy as np  # noqa: TID251


CPU_FFT_SOURCE_HEADER = r"""
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gc_fft {

inline std::size_t next_pow2(std::size_t n) {
  std::size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

inline void fft_radix2_inplace(std::complex<double>* data, std::size_t n, bool inverse) {
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(data[i], data[j]);
  }
  const double sign = inverse ? 1.0 : -1.0;
  constexpr double kPi = 3.141592653589793238462643383279502884;
  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double ang = sign * 2.0 * kPi / static_cast<double>(len);
    const std::complex<double> wlen(std::cos(ang), std::sin(ang));
    const std::size_t half = len >> 1;
    for (std::size_t i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (std::size_t j = 0; j < half; ++j) {
        const std::complex<double> u = data[i + j];
        const std::complex<double> v = data[i + j + half] * w;
        data[i + j] = u + v;
        data[i + j + half] = u - v;
        w *= wlen;
      }
    }
  }
}

inline void fft_1d_general(std::complex<double>* data, std::size_t n, bool inverse,
                           std::vector<std::complex<double>>& a_buf,
                           std::vector<std::complex<double>>& b_buf) {
  if (n <= 1) return;
  if ((n & (n - 1)) == 0) {
    fft_radix2_inplace(data, n, inverse);
    return;
  }
  // Bluestein chirp-z O(N log N) transform for arbitrary composite/prime lengths.
  constexpr double kPi = 3.141592653589793238462643383279502884;
  const double sign = inverse ? 1.0 : -1.0;
  const std::size_t m = next_pow2(2 * n - 1);
  a_buf.assign(m, std::complex<double>(0.0, 0.0));
  b_buf.assign(m, std::complex<double>(0.0, 0.0));
  for (std::size_t k = 0; k < n; ++k) {
    const double angle = sign * kPi * static_cast<double>((k * k) % (2 * n)) / static_cast<double>(n);
    const std::complex<double> chirp(std::cos(angle), std::sin(angle));
    a_buf[k] = data[k] * chirp;
    b_buf[k] = std::conj(chirp);
    if (k > 0) b_buf[m - k] = b_buf[k];
  }
  fft_radix2_inplace(a_buf.data(), m, false);
  fft_radix2_inplace(b_buf.data(), m, false);
  for (std::size_t i = 0; i < m; ++i) a_buf[i] *= b_buf[i];
  fft_radix2_inplace(a_buf.data(), m, true);
  const double inv_m = 1.0 / static_cast<double>(m);
  for (std::size_t k = 0; k < n; ++k) {
    const double angle = sign * kPi * static_cast<double>((k * k) % (2 * n)) / static_cast<double>(n);
    const std::complex<double> chirp(std::cos(angle), std::sin(angle));
    data[k] = a_buf[k] * inv_m * chirp;
  }
}

template <typename T>
inline int run_cpu_fft_nd(const T* in_interleaved, T* out_interleaved,
                          const std::int64_t* shape, int ndim,
                          const int* axes, int naxes,
                          int inverse, double scale) {
  std::size_t total = 1;
  for (int d = 0; d < ndim; ++d) total *= static_cast<std::size_t>(shape[d]);
  if (total == 0) return 0;
  std::vector<std::complex<double>> work(total);
  for (std::size_t i = 0; i < total; ++i) {
    work[i] = std::complex<double>(
        static_cast<double>(in_interleaved[2 * i]),
        static_cast<double>(in_interleaved[2 * i + 1]));
  }
  std::vector<std::size_t> strides(static_cast<std::size_t>(ndim), 1);
  for (int d = ndim - 2; d >= 0; --d) {
    strides[static_cast<std::size_t>(d)] =
        strides[static_cast<std::size_t>(d + 1)] * static_cast<std::size_t>(shape[d + 1]);
  }
  const bool inv = (inverse != 0);
  for (int ai = 0; ai < naxes; ++ai) {
    const int ax = axes[ai];
    const std::size_t n_ax = static_cast<std::size_t>(shape[ax]);
    if (n_ax <= 1) continue;
    const std::size_t stride = strides[static_cast<std::size_t>(ax)];
    const std::size_t outer = total / (n_ax * stride);
    const std::size_t n_lines = outer * stride;
    #ifdef _OPENMP
    #pragma omp parallel if (n_lines >= 4)
    #endif
    {
      std::vector<std::complex<double>> line(n_ax);
      std::vector<std::complex<double>> a_buf;
      std::vector<std::complex<double>> b_buf;
      #ifdef _OPENMP
      #pragma omp for schedule(static)
      #endif
      for (std::int64_t l = 0; l < static_cast<std::int64_t>(n_lines); ++l) {
        const std::size_t o = static_cast<std::size_t>(l) / stride;
        const std::size_t s = static_cast<std::size_t>(l) % stride;
        const std::size_t base = o * (n_ax * stride) + s;
        for (std::size_t k = 0; k < n_ax; ++k) line[k] = work[base + k * stride];
        fft_1d_general(line.data(), n_ax, inv, a_buf, b_buf);
        for (std::size_t k = 0; k < n_ax; ++k) work[base + k * stride] = line[k];
      }
    }
  }
  for (std::size_t i = 0; i < total; ++i) {
    out_interleaved[2 * i] = static_cast<T>(work[i].real() * scale);
    out_interleaved[2 * i + 1] = static_cast<T>(work[i].imag() * scale);
  }
  return 0;
}

}  // namespace gc_fft

extern "C" {

int gc_fft_cpu_f32(const float* in_ptr, float* out_ptr,
                   const std::int64_t* shape, int ndim,
                   const int* axes, int naxes,
                   int inverse, double scale) {
  return gc_fft::run_cpu_fft_nd<float>(in_ptr, out_ptr, shape, ndim, axes, naxes, inverse, scale);
}

int gc_fft_cpu_f64(const double* in_ptr, double* out_ptr,
                   const std::int64_t* shape, int ndim,
                   const int* axes, int naxes,
                   int inverse, double scale) {
  return gc_fft::run_cpu_fft_nd<double>(in_ptr, out_ptr, shape, ndim, axes, naxes, inverse, scale);
}

}  // extern "C"
"""


CUDA_CUFFT_SOURCE = (
    r"""
#include <cuda_runtime.h>
#include <cufft.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gc_cufft {

"""
    + emit_cuda_scale_complex_low_ir_kernels()
    + r"""
struct AxisPlan {
  cufftHandle plan = 0;
  int64_t n_outer = 1;
  int64_t outer_stride = 0;
};

struct Context {
  int is_f64 = 0;
  int inverse = 0;
  double scale = 1.0;
  int64_t total_complex = 0;
  bool direct_nd = false;
  cufftHandle direct_plan = 0;
  std::vector<AxisPlan> axis_plans;
  void* d_buf = nullptr;
};

static int build_plans(Context* ctx, const int64_t* shape, int ndim,
                       const int* axes, int naxes) {
  int64_t total = 1;
  for (int d = 0; d < ndim; ++d) total *= shape[d];
  ctx->total_complex = total;
  if (total == 0) return 0;

  const cufftType ctype = ctx->is_f64 ? CUFFT_Z2Z : CUFFT_C2C;
  const size_t elem_bytes = ctx->is_f64 ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
  if (cudaMalloc(&ctx->d_buf, static_cast<size_t>(total) * elem_bytes) != cudaSuccess) {
    return -10;
  }

  // Fast path: trailing contiguous 1D/2D/3D axes -> single fused cufftPlanMany!
  bool trailing_contig = (naxes >= 1 && naxes <= 3);
  if (trailing_contig) {
    for (int k = 0; k < naxes; ++k) {
      if (axes[k] != ndim - naxes + k) {
        trailing_contig = false;
        break;
      }
    }
  }
  if (trailing_contig) {
    int n_dims[3] = {1, 1, 1};
    int64_t transform_elems = 1;
    for (int k = 0; k < naxes; ++k) {
      n_dims[k] = static_cast<int>(shape[axes[k]]);
      transform_elems *= shape[axes[k]];
    }
    const int batch = static_cast<int>(total / transform_elems);
    cufftResult r = cufftPlanMany(
        &ctx->direct_plan, naxes, n_dims,
        nullptr, 1, static_cast<int>(transform_elems),
        nullptr, 1, static_cast<int>(transform_elems),
        ctype, batch);
    if (r != CUFFT_SUCCESS) return -11;
    ctx->direct_nd = true;
    return 0;
  }

  // General path: one batched 1D cufftPlanMany per axis (arbitrary stride/rank).
  std::vector<int64_t> strides(static_cast<size_t>(ndim), 1);
  for (int d = ndim - 2; d >= 0; --d) {
    strides[static_cast<size_t>(d)] = strides[static_cast<size_t>(d + 1)] * shape[d + 1];
  }
  for (int ai = 0; ai < naxes; ++ai) {
    const int ax = axes[ai];
    const int n_ax = static_cast<int>(shape[ax]);
    if (n_ax <= 1) continue;
    const int64_t stride = strides[static_cast<size_t>(ax)];
    const int64_t outer = total / (static_cast<int64_t>(n_ax) * stride);
    AxisPlan ap;
    ap.n_outer = outer;
    ap.outer_stride = static_cast<int64_t>(n_ax) * stride;
    int n_arr[1] = {n_ax};
    int inembed[1] = {n_ax};
    // Batch across `stride` inner lines with distance 1 and intra-element stride `stride`.
    cufftResult r = cufftPlanMany(
        &ap.plan, 1, n_arr,
        inembed, static_cast<int>(stride), 1,
        inembed, static_cast<int>(stride), 1,
        ctype, static_cast<int>(stride));
    if (r != CUFFT_SUCCESS) return -12;
    ctx->axis_plans.push_back(ap);
  }
  return 0;
}

}  // namespace gc_cufft

extern "C" {

void* gc_cufft_create(const int64_t* shape, int ndim, const int* axes, int naxes,
                      int is_f64, int inverse, double scale) {
  auto* ctx = new gc_cufft::Context();
  ctx->is_f64 = is_f64;
  ctx->inverse = inverse;
  ctx->scale = scale;
  if (gc_cufft::build_plans(ctx, shape, ndim, axes, naxes) != 0) {
    if (ctx->direct_nd) cufftDestroy(ctx->direct_plan);
    for (auto& ap : ctx->axis_plans) cufftDestroy(ap.plan);
    if (ctx->d_buf) cudaFree(ctx->d_buf);
    delete ctx;
    return nullptr;
  }
  return static_cast<void*>(ctx);
}

void gc_cufft_destroy(void* ptr) {
  auto* ctx = static_cast<gc_cufft::Context*>(ptr);
  if (!ctx) return;
  if (ctx->direct_nd) cufftDestroy(ctx->direct_plan);
  for (auto& ap : ctx->axis_plans) cufftDestroy(ap.plan);
  if (ctx->d_buf) cudaFree(ctx->d_buf);
  delete ctx;
}

int gc_cufft_exec(void* ptr, const void* in_ptr, void* out_ptr,
                  int in_is_device, int out_is_device, void* stream_ptr, int sync) {
  auto* ctx = static_cast<gc_cufft::Context*>(ptr);
  if (!ctx) return -1;
  if (ctx->total_complex == 0) return 0;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  const size_t nbytes = static_cast<size_t>(ctx->total_complex) *
                        (ctx->is_f64 ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex));
  void* work = ctx->d_buf;
  cudaMemcpyKind in_kind = in_is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  if (cudaMemcpyAsync(work, in_ptr, nbytes, in_kind, stream) != cudaSuccess) return -2;

  const int dir = ctx->inverse ? CUFFT_INVERSE : CUFFT_FORWARD;
  if (ctx->direct_nd) {
    if (cufftSetStream(ctx->direct_plan, stream) != CUFFT_SUCCESS) return -3;
    cufftResult r = ctx->is_f64
        ? cufftExecZ2Z(ctx->direct_plan,
                       static_cast<cufftDoubleComplex*>(work),
                       static_cast<cufftDoubleComplex*>(work), dir)
        : cufftExecC2C(ctx->direct_plan,
                       static_cast<cufftComplex*>(work),
                       static_cast<cufftComplex*>(work), dir);
    if (r != CUFFT_SUCCESS) return -4;
  } else {
    for (auto& ap : ctx->axis_plans) {
      if (cufftSetStream(ap.plan, stream) != CUFFT_SUCCESS) return -3;
      for (int64_t o = 0; o < ap.n_outer; ++o) {
        if (ctx->is_f64) {
          auto* p = static_cast<cufftDoubleComplex*>(work) + o * ap.outer_stride;
          if (cufftExecZ2Z(ap.plan, p, p, dir) != CUFFT_SUCCESS) return -4;
        } else {
          auto* p = static_cast<cufftComplex*>(work) + o * ap.outer_stride;
          if (cufftExecC2C(ap.plan, p, p, dir) != CUFFT_SUCCESS) return -4;
        }
      }
    }
  }

  if (ctx->scale != 1.0) {
    const int64_t n_reals = ctx->total_complex * 2LL;
    const int blks = static_cast<int>((n_reals + 255LL) / 256LL);
    if (ctx->is_f64) {
      gc_cufft::scale_complex_kernel_f64<<<blks, 256, 0, stream>>>(
          static_cast<double*>(work), n_reals, ctx->scale);
    } else {
      gc_cufft::scale_complex_kernel_f32<<<blks, 256, 0, stream>>>(
          static_cast<float*>(work), n_reals, static_cast<float>(ctx->scale));
    }
  }

  cudaMemcpyKind out_kind = out_is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  if (cudaMemcpyAsync(out_ptr, work, nbytes, out_kind, stream) != cudaSuccess) return -5;
  if (sync) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -6;
  }
  return 0;
}

}  // extern "C"
"""
)


def _fft_norm_scale(
    shape: tuple[int, ...], axes: tuple[int, ...], *, inverse: bool, norm: str
) -> float:
    n_prod = math.prod(shape[ax] for ax in axes) if axes else 1
    if n_prod <= 0:
        return 1.0
    if norm == "backward":
        return (1.0 / n_prod) if inverse else 1.0
    if norm == "forward":
        return 1.0 if inverse else (1.0 / n_prod)
    if norm == "ortho":
        return 1.0 / math.sqrt(float(n_prod))
    raise ValueError(
        f"Unsupported FFT norm {norm!r}; expected 'backward', 'ortho', or 'forward'"
    )


class CompiledNativeFFT:
    """Compiled native CPU (Cooley-Tukey/Bluestein) or CUDA (cuFFT) N-D FFT handle."""

    def __init__(
        self,
        *,
        backend: typing.Literal["cpu", "cuda"],
        lib: ctypes.CDLL,
        shape: tuple[int, ...],
        axes: tuple[int, ...],
        inverse: bool,
        norm: str,
        dtype: str,
        scale: float,
        ctx: ctypes.c_void_p | None = None,
    ) -> None:
        self.backend = backend
        self._lib = lib
        self.shape = shape
        self.axes = axes
        self.inverse = inverse
        self.norm = norm
        self.dtype = dtype
        self.scale = scale
        self._ctx = ctx
        self._lock = threading.RLock()

        if backend == "cpu":
            fn_name = "gc_fft_cpu_f64" if dtype == "complex128" else "gc_fft_cpu_f32"
            self._cpu_fn = getattr(lib, fn_name)
            self._cpu_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_double,
            ]
            self._cpu_fn.restype = ctypes.c_int
            self._c_shape = (ctypes.c_int64 * len(shape))(*shape)
            self._c_axes = (ctypes.c_int * len(axes))(*axes)
        else:
            self._exec_fn = lib.gc_cufft_exec
            self._exec_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int,
            ]
            self._exec_fn.restype = ctypes.c_int
            self._destroy_fn = lib.gc_cufft_destroy
            self._destroy_fn.argtypes = [ctypes.c_void_p]
            self._destroy_fn.restype = None

    def run_raw_ptrs(
        self,
        in_ptr: int,
        out_ptr: int,
        *,
        in_is_device: bool = False,
        out_is_device: bool = False,
        stream: int = 0,
        sync: bool = True,
    ) -> None:
        """Execute FFT directly on raw host or device pointers."""
        with self._lock:
            if self.backend == "cpu":
                if in_is_device or out_is_device:
                    raise ValueError("CPU native FFT requires host pointers")
                rc = int(
                    self._cpu_fn(
                        ctypes.c_void_p(in_ptr),
                        ctypes.c_void_p(out_ptr),
                        self._c_shape,
                        len(self.shape),
                        self._c_axes,
                        len(self.axes),
                        1 if self.inverse else 0,
                        float(self.scale),
                    )
                )
            else:
                if self._ctx is None:
                    raise RuntimeError("CompiledNativeFFT handle has been closed")
                rc = int(
                    self._exec_fn(
                        self._ctx,
                        ctypes.c_void_p(in_ptr),
                        ctypes.c_void_p(out_ptr),
                        1 if in_is_device else 0,
                        1 if out_is_device else 0,
                        ctypes.c_void_p(stream),
                        1 if sync else 0,
                    )
                )
            if rc != 0:
                raise RuntimeError(f"Native {self.backend} FFT failed (rc={rc})")

    def run_host_tensor(self, x: HostTensor) -> HostTensor:
        """Execute native CPU N-D FFT directly on a zero-NumPy ``HostTensor``."""
        if self.backend != "cpu":
            raise ValueError("run_host_tensor currently supports backend='cpu'")
        if x.shape != self.shape:
            raise ValueError(
                f"FFT input shape mismatch: got {x.shape}, expected {self.shape}"
            )
        src = (
            x
            if x.dtype == self.dtype
            else HostTensor.from_flat(
                [complex(v) for v in x.flat()], self.shape, dtype=self.dtype
            )
        )
        out = HostTensor.zeros(self.shape, dtype=self.dtype)
        self.run_raw_ptrs(
            src.data_ptr,
            out.data_ptr,
            in_is_device=False,
            out_is_device=False,
            stream=0,
            sync=True,
        )
        return out

    def run(self, x: np.ndarray) -> np.ndarray:
        """Execute native N-D FFT on a NumPy complex or real array."""
        import numpy as np  # noqa: TID251

        np_dtype = np.complex128 if self.dtype == "complex128" else np.complex64
        arr = np.asarray(x, dtype=np_dtype)
        if arr.shape != self.shape:
            raise ValueError(
                f"FFT input shape mismatch: got {arr.shape}, expected {self.shape}"
            )
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        out = np.empty(self.shape, dtype=np_dtype)
        self.run_raw_ptrs(
            int(arr.ctypes.data),
            int(out.ctypes.data),
            in_is_device=False,
            out_is_device=False,
            stream=0,
            sync=True,
        )
        return out

    def close(self) -> None:
        with self._lock:
            if self.backend == "cuda" and self._ctx is not None:
                self._destroy_fn(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def compile_native_fft(
    shape: Sequence[int],
    axes: Sequence[int] | None = None,
    *,
    inverse: bool = False,
    norm: str = "backward",
    dtype: str = "complex64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_89",
    cache_dir: str | os.PathLike[str] | None = None,
    threaded_cpu: bool = True,
) -> CompiledNativeFFT:
    """Compile and load a cached native O(N log N) CPU or cuFFT CUDA FFT executor."""
    if dtype not in ("complex64", "complex128"):
        raise ValueError(f"dtype must be 'complex64' or 'complex128', got {dtype!r}")
    shape_t = tuple(int(d) for d in shape)
    ndim = len(shape_t)
    if ndim == 0:
        raise ValueError("FFT requires at least 1D tensor")
    raw_axes = tuple(range(ndim)) if axes is None else tuple(int(a) for a in axes)
    norm_axes = tuple(a + ndim if a < 0 else a for a in raw_axes)
    if any(not 0 <= a < ndim for a in norm_axes) or len(set(norm_axes)) != len(
        norm_axes
    ):
        raise ValueError(f"Invalid FFT axes {axes!r} for shape {shape_t}")
    scale = _fft_norm_scale(shape_t, norm_axes, inverse=inverse, norm=norm)

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    ccache = shutil.which("ccache")

    if backend == "cpu":
        cxx = _find_cxx_compiler()
        h = hashlib.sha256()
        h.update(b"native_fft_cpu_v1\0")
        h.update(cxx.encode("utf-8"))
        h.update(b"omp" if threaded_cpu else b"seq")
        h.update(CPU_FFT_SOURCE_HEADER.encode("utf-8"))
        build_key = "fft_cpu_" + h.hexdigest()[:20]

        def _cpu_cmd(src: Path, out: Path) -> list[str]:
            cmd: list[str] = []
            if ccache:
                cmd.append(ccache)
            cmd.extend([cxx, "-std=c++17", "-O3", "-shared", "-fPIC"])
            if threaded_cpu:
                cmd.append("-fopenmp")
            cmd.extend([str(src), "-o", str(out)])
            return cmd

        so_path = _cpu_atomic_build_shared(
            source_text=CPU_FFT_SOURCE_HEADER,
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cpu_cmd,
        )
        lib = _load_cdll(so_path)
        return CompiledNativeFFT(
            backend="cpu",
            lib=lib,
            shape=shape_t,
            axes=norm_axes,
            inverse=inverse,
            norm=norm,
            dtype=dtype,
            scale=scale,
        )

    if backend != "cuda":
        raise ValueError(f"Unsupported FFT backend {backend!r}")
    from .native_jit import (
        _atomic_build_shared,
        _find_nvcc,
        _resolve_nvcc_arch_flags,
    )

    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("No nvcc compiler found for native cuFFT compilation")
    norm_arch = normalize_cuda_architecture(target)
    arch_flags = _resolve_nvcc_arch_flags(nvcc, norm_arch)
    h = hashlib.sha256()
    h.update(b"native_cufft_v1\0")
    h.update(nvcc.encode("utf-8"))
    h.update(",".join(arch_flags).encode("utf-8"))
    h.update(CUDA_CUFFT_SOURCE.encode("utf-8"))
    build_key = "cufft_" + h.hexdigest()[:20]

    def _cuda_cmd(src: Path, out: Path) -> list[str]:
        return [
            nvcc,
            "-std=c++17",
            "-O2",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            *arch_flags,
            str(src),
            "-o",
            str(out),
            "-lcufft",
            "-lcudart",
        ]

    so_path = _atomic_build_shared(
        source_text=CUDA_CUFFT_SOURCE,
        suffix=".cu",
        build_key=build_key,
        cache_dir=cdir,
        compile_cmd_fn=_cuda_cmd,
    )
    lib = _load_cdll(so_path)
    create_fn = lib.gc_cufft_create
    create_fn.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    create_fn.restype = ctypes.c_void_p
    c_shape = (ctypes.c_int64 * len(shape_t))(*shape_t)
    c_axes = (ctypes.c_int * len(norm_axes))(*norm_axes)
    ctx_ptr = create_fn(
        c_shape,
        len(shape_t),
        c_axes,
        len(norm_axes),
        1 if dtype == "complex128" else 0,
        1 if inverse else 0,
        float(scale),
    )
    if not ctx_ptr:
        raise RuntimeError(
            f"cuFFT plan creation failed for shape={shape_t}, axes={norm_axes}, dtype={dtype}"
        )
    return CompiledNativeFFT(
        backend="cuda",
        lib=lib,
        shape=shape_t,
        axes=norm_axes,
        inverse=inverse,
        norm=norm,
        dtype=dtype,
        scale=scale,
        ctx=ctypes.c_void_p(ctx_ptr),
    )


__all__ = [
    "CPU_FFT_SOURCE_HEADER",
    "CUDA_CUFFT_SOURCE",
    "CompiledNativeFFT",
    "compile_native_fft",
]
