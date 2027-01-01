"""Compile Array-API traced MLIPs to single-file universal CPU (OpenMP) + CUDA shared libraries.

Produces ONE self-contained ``<model_id>.so`` + ONE shared ``<model_id>.weights.bin``
exporting the canonical ``mlip_cuda.h`` C ABI with **zero hard CUDA runtime dependencies**
(``ldd <model_id>.so`` contains NO ``libcudart``, ``libcublas``, or ``libcuda``):

- **Pure CPU / OpenMP nodes (even without NVIDIA drivers or CUDA installed)**:
  ``dlopen("<model_id>.so")`` succeeds cleanly; ``gqc_mlip_cuda_eval_host`` /
  ``eval_host_ex`` run natively on CPU with OpenMP C++17 and allocate zero GPU VRAM.
- **NVIDIA GPU nodes**:
  On the first ``gqc_mlip_cuda_eval_device`` / ``eval_device_ex`` /
  ``eval_device_async`` call, the embedded CUDA shared library payload is lazily
  loaded once per process via Linux ``memfd_create`` (in-memory, zero temp files;
  with secure ``mkstemp`` + immediate ``unlink`` fallback), initializes against the
  same ``.weights.bin``, and executes at 100% native CUDA / cuBLAS / CUDA-Graph speed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import typing
from dataclasses import dataclass
from pathlib import Path

from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import (
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)
from generative_compiler.common.provenance import atomic_json, file_hash
from generative_compiler.tensor.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
)
from generative_compiler.tensor.cuda_plan import plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    SUPPORTED_GEMM_PRECISIONS,
    pack_cuda_resident_dynamic_bundle,
)
from generative_compiler.tensor.dynamic_compile import DEFAULT_DYNAMIC_SCHEDULE

from ._cuda_export_bridge import _build_mlip_cuda_bridge, _escape_c_str
from .cpu_export import (
    _build_mlip_cpu_bridge,
    _cxx_supports_openmp,
    _find_cxx_compiler,
    _resolve_cpu_runtime_include_dir,
)
from .cuda_export import _resolve_mlip_cuda_include_dir
from .spec import MlipModelSpec, load_and_trace_mlip

if typing.TYPE_CHECKING:
    from .array_api_trace import TracedMlipProgram

_DEFAULT_UNIVERSAL_SCHEDULE = DEFAULT_DYNAMIC_SCHEDULE


def _build_payload_incbin_asm(
    payload_so_path: Path, *, sym_prefix: str = "gqc_u_"
) -> str:
    """Emit a tiny portable GNU/Clang `.S` file embedding ``payload_so_path`` in `.rodata`."""
    # Escape backslashes and double quotes for the assembler .incbin string literal.
    escaped = str(payload_so_path.resolve()).replace("\\", "\\\\").replace('"', '\\"')
    return (
        '.section .rodata, "a", %progbits\n'
        ".balign 16\n"
        f".globl {sym_prefix}cuda_payload_begin\n"
        f".hidden {sym_prefix}cuda_payload_begin\n"
        f".type {sym_prefix}cuda_payload_begin, %object\n"
        f"{sym_prefix}cuda_payload_begin:\n"
        f'  .incbin "{escaped}"\n'
        f".globl {sym_prefix}cuda_payload_end\n"
        f".hidden {sym_prefix}cuda_payload_end\n"
        f".type {sym_prefix}cuda_payload_end, %object\n"
        f"{sym_prefix}cuda_payload_end:\n"
        '.section .note.GNU-stack, "", %progbits\n'
    )


def _build_universal_version_script() -> str:
    """Linker version script exporting ONLY canonical `gqc_mlip_cuda_*` symbols."""
    return (
        "{\n"
        "  global:\n"
        "    gqc_mlip_cuda_get_info;\n"
        "    gqc_mlip_cuda_create;\n"
        "    gqc_mlip_cuda_destroy;\n"
        "    gqc_mlip_cuda_eval_device;\n"
        "    gqc_mlip_cuda_eval_device_ex;\n"
        "    gqc_mlip_cuda_eval_device_async;\n"
        "    gqc_mlip_cuda_eval_host;\n"
        "    gqc_mlip_cuda_eval_host_ex;\n"
        "    gqc_mlip_cuda_last_error;\n"
        "  local:\n"
        "    *;\n"
        "};\n"
    )


def _build_universal_dispatcher_cpp(
    spec: MlipModelSpec,
    cuda_manifest: dict[str, typing.Any],
    *,
    model_id: str,
    precision_mode: str,
    species: tuple[str, ...],
    weights_sha256: str,
    prefix: str = "gqc_u_",
) -> str:
    """Emit the zero-CUDA universal C ABI dispatcher routing host -> OpenMP CPU and device -> lazy CUDA."""
    dyn_in = cuda_manifest["dynamic_inputs"]
    outs = cuda_manifest["outputs"]
    is_dense_nlist = "extended_coord" in dyn_in and "coord_grad" in outs
    has_atom_energy = "atom_energy" in outs
    rcut = float(spec.rcut)
    n_types = len(species)
    type_list_c = ", ".join(f'"{_escape_c_str(sym)}"' for sym in species)
    weights_bytes = int(cuda_manifest["weights_bin"]["nbytes"])

    caps = (
        "(GQC_MLIP_CUDA_CAP_DEVICE_EVAL | GQC_MLIP_CUDA_CAP_HOST_EVAL | "
        "GQC_MLIP_CUDA_CAP_NATIVE_CPU | GQC_MLIP_CUDA_CAP_VIRIAL | "
        "GQC_MLIP_CUDA_CAP_CUDA_GRAPH | GQC_MLIP_CUDA_CAP_CELL_AUTO | "
        "GQC_MLIP_CUDA_CAP_ASYNC_EV"
        + (" | GQC_MLIP_CUDA_CAP_ATOM_VIRIAL" if not is_dense_nlist else "")
        + (" | GQC_MLIP_CUDA_CAP_ATOM_ENERGY" if has_atom_energy else "")
        + ")"
    )

    return f"""
// === GenerativeCompiler Universal (OpenMP CPU + Lazy CUDA) C ABI Dispatcher ===
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <new>
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#endif

extern "C" {{
extern const unsigned char {prefix}cuda_payload_begin[];
extern const unsigned char {prefix}cuda_payload_end[];
}}

namespace {prefix}universal {{

static const char* const kTypeNames[{max(1, n_types)}] = {{ {type_list_c if type_list_c else '""'} }};
static const gqc_mlip_cuda_info_t kUniversalInfo = {{
    GQC_MLIP_CUDA_ABI_VERSION,
    {caps},
    {rcut:.17e},
    {n_types},
    kTypeNames,
    "{_escape_c_str(model_id)}",
    "{_escape_c_str(spec.architecture)}",
    "{_escape_c_str(precision_mode)}",
    {weights_bytes}ULL,
    "{_escape_c_str(weights_sha256)}"
}};

static std::string discover_default_weights_path() {{
#if defined(__unix__) || defined(__APPLE__)
  Dl_info dl_info = {{}};
  if (dladdr(reinterpret_cast<const void*>(&kUniversalInfo), &dl_info) != 0 && dl_info.dli_fname) {{
    std::string p(dl_info.dli_fname);
    const std::size_t slash = p.rfind('/');
    const std::size_t dot = p.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) p.resize(dot);
    p += ".weights.bin";
    return p;
  }}
#endif
  return "{_escape_c_str(model_id)}.weights.bin";
}}

static bool write_all_fd(int fd, const unsigned char* data, std::size_t len) {{
  std::size_t written = 0;
  while (written < len) {{
    const ssize_t n = ::write(fd, data + written, len - written);
    if (n < 0) {{
      if (errno == EINTR) continue;
      return false;
    }}
    if (n == 0) return false;
    written += static_cast<std::size_t>(n);
  }}
  return true;
}}

struct CudaPayloadLib {{
  std::mutex mu;
  bool attempted = false;
  bool loaded = false;
  void* dl = nullptr;
  int keep_mfd = -1;  // Kept open while dl is alive so /proc/self/fd/<fd> is never reused by another model.
  gqc_mlip_cuda_create_fn create = nullptr;
  gqc_mlip_cuda_destroy_fn destroy = nullptr;
  gqc_mlip_cuda_eval_device_fn eval_device = nullptr;
  gqc_mlip_cuda_eval_device_ex_fn eval_device_ex = nullptr;
  gqc_mlip_cuda_eval_device_async_fn eval_device_async = nullptr;
  gqc_mlip_cuda_last_error_fn last_error = nullptr;
  std::string load_error;

  bool ensure_loaded(std::string& err_out) {{
    std::lock_guard<std::mutex> lock(mu);
    if (attempted) {{
      if (!loaded) err_out = load_error;
      return loaded;
    }}
    attempted = true;
    const unsigned char* beg = {prefix}cuda_payload_begin;
    const unsigned char* end = {prefix}cuda_payload_end;
    const std::size_t payload_len = (end > beg) ? static_cast<std::size_t>(end - beg) : 0u;
    if (payload_len == 0u) {{
      load_error = "Embedded CUDA payload is empty.";
      err_out = load_error;
      return false;
    }}

    void* handle = nullptr;
    int kept_fd = -1;
    std::string first_err;
    bool try_mkstemp = true;
#if defined(__linux__) && defined(SYS_memfd_create)
    {{
      const int mfd = static_cast<int>(::syscall(SYS_memfd_create, "gqc_cuda_payload", MFD_CLOEXEC));
      if (mfd >= 0) {{
        if (write_all_fd(mfd, beg, payload_len)) {{
          const std::string proc_path = "/proc/self/fd/" + std::to_string(mfd);
          handle = ::dlopen(proc_path.c_str(), RTLD_NOW | RTLD_LOCAL);
          if (handle) {{
            kept_fd = mfd;
            try_mkstemp = false;
          }} else {{
            const char* e = ::dlerror();
            if (e) first_err = e;
            ::close(mfd);
            // Skip mkstemp disk write when memfd succeeded and dlopen only failed due to
            // a missing CUDA runtime dependency (e.g. libcudart/libcublas on a CPU-only node).
            if (first_err.find("libcudart") != std::string::npos ||
                first_err.find("libcublas") != std::string::npos ||
                first_err.find("libcusolver") != std::string::npos ||
                first_err.find("libcuda") != std::string::npos) {{
              try_mkstemp = false;
            }}
          }}
        }} else {{
          ::close(mfd);
        }}
      }}
    }}
#endif
    if (!handle && try_mkstemp) {{
      const char* tmpdir_env = std::getenv("TMPDIR");
      std::string dir = (tmpdir_env && tmpdir_env[0]) ? std::string(tmpdir_env) : std::string("/tmp");
      if (!dir.empty() && dir.back() != '/') dir.push_back('/');
      std::string tmpl = dir + "gqc_cuda_payload_XXXXXX";
      std::vector<char> path_buf(tmpl.begin(), tmpl.end());
      path_buf.push_back('\\0');
      const int fd = ::mkstemp(path_buf.data());
      if (fd >= 0) {{
        const bool ok_w = write_all_fd(fd, beg, payload_len);
        (void)::fchmod(fd, 0700);
        ::close(fd);
        if (ok_w) {{
          handle = ::dlopen(path_buf.data(), RTLD_NOW | RTLD_LOCAL);
          if (!handle) {{
            const char* e = ::dlerror();
            if (e) first_err = e;
          }}
        }}
        // Unlink immediately: kernel retains the ELF mapping after dlopen succeeds.
        (void)::unlink(path_buf.data());
      }} else if (first_err.empty()) {{
        first_err = "mkstemp failed while unpacking embedded CUDA payload";
      }}
    }}
    if (!handle) {{
      load_error = "Unable to load embedded CUDA payload on this host (use eval_host / device='cpu' on CPU-only nodes): " + first_err;
      err_out = load_error;
      return false;
    }}

    create = reinterpret_cast<gqc_mlip_cuda_create_fn>(::dlsym(handle, "gqc_mlip_cuda_create"));
    destroy = reinterpret_cast<gqc_mlip_cuda_destroy_fn>(::dlsym(handle, "gqc_mlip_cuda_destroy"));
    eval_device = reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(::dlsym(handle, "gqc_mlip_cuda_eval_device"));
    eval_device_ex = reinterpret_cast<gqc_mlip_cuda_eval_device_ex_fn>(::dlsym(handle, "gqc_mlip_cuda_eval_device_ex"));
    eval_device_async = reinterpret_cast<gqc_mlip_cuda_eval_device_async_fn>(::dlsym(handle, "gqc_mlip_cuda_eval_device_async"));
    last_error = reinterpret_cast<gqc_mlip_cuda_last_error_fn>(::dlsym(handle, "gqc_mlip_cuda_last_error"));
    if (!create || !destroy || !eval_device || !eval_device_ex || !eval_device_async) {{
      load_error = "Embedded CUDA payload is missing required gqc_mlip_cuda_* symbols.";
      ::dlclose(handle);
      if (kept_fd >= 0) ::close(kept_fd);
      err_out = load_error;
      return false;
    }}
    dl = handle;
    keep_mfd = kept_fd;
    loaded = true;
    return true;
  }}
}};

static CudaPayloadLib& cuda_lib() {{
  // Intentionally leaked process-wide singleton so CUDA runtime teardown at process
  // exit never deadlocks inside dlclose() during static destruction.
  static CudaPayloadLib* inst = new CudaPayloadLib();
  return *inst;
}}

}}  // namespace {prefix}universal

struct gqc_mlip_cuda_context_t {{
  std::string weights_path;
  std::mutex init_mu;
  std::mutex err_mu;
  std::atomic<{prefix}cpu_context_t*> cpu_handle{{nullptr}};
  std::atomic<gqc_mlip_cuda_handle_t> cuda_handle{{nullptr}};
  std::string last_error;
}};

static thread_local std::string g_{prefix}universal_last_error;

namespace {prefix}universal {{

static void set_error(gqc_mlip_cuda_context_t* h, const std::string& msg) {{
  g_{prefix}universal_last_error = msg;
  if (h) {{
    std::lock_guard<std::mutex> lock(h->err_mu);
    h->last_error = msg;
  }}
}}

static void clear_error(gqc_mlip_cuda_context_t* h) {{
  if (h) {{
    std::lock_guard<std::mutex> lock(h->err_mu);
    if (!h->last_error.empty()) h->last_error.clear();
  }}
}}

static {prefix}cpu_context_t* ensure_cpu_handle(gqc_mlip_cuda_context_t* h) {{
  auto* ch = h->cpu_handle.load(std::memory_order_acquire);
  if (ch) return ch;
  std::lock_guard<std::mutex> lock(h->init_mu);
  ch = h->cpu_handle.load(std::memory_order_relaxed);
  if (ch) return ch;
  {prefix}cpu_context_t* created = nullptr;
  const int32_t rc = {prefix}cpu_impl::create(h->weights_path.c_str(), &created);
  if (rc != 0 || !created) {{
    const char* err = {prefix}cpu_impl::last_error(nullptr);
    set_error(
        h,
        (err && err[0] != '\\0') ? std::string(err)
                                 : ("CPU MLIP init failed with code " + std::to_string(rc)));
    return nullptr;
  }}
  h->cpu_handle.store(created, std::memory_order_release);
  return created;
}}

static gqc_mlip_cuda_handle_t ensure_cuda_handle(gqc_mlip_cuda_context_t* h) {{
  auto* dh = h->cuda_handle.load(std::memory_order_acquire);
  if (dh) return dh;
  std::lock_guard<std::mutex> lock(h->init_mu);
  dh = h->cuda_handle.load(std::memory_order_relaxed);
  if (dh) return dh;
  auto& lib = cuda_lib();
  std::string load_err;
  if (!lib.ensure_loaded(load_err)) {{
    set_error(h, load_err);
    return nullptr;
  }}
  gqc_mlip_cuda_handle_t created = nullptr;
  int32_t rc = 0;
  std::string create_err;
  {{
    // Serialize payload create + global last_error read across concurrent handles.
    std::lock_guard<std::mutex> lib_lock(lib.mu);
    rc = lib.create(h->weights_path.c_str(), &created);
    if (rc != 0 || !created) {{
      const char* err = lib.last_error ? lib.last_error(nullptr) : nullptr;
      create_err = (err && err[0] != '\\0')
                       ? std::string(err)
                       : ("CUDA MLIP init failed with code " + std::to_string(rc));
    }}
  }}
  if (rc != 0 || !created) {{
    set_error(h, create_err);
    return nullptr;
  }}
  h->cuda_handle.store(created, std::memory_order_release);
  return created;
}}

static int32_t eval_host_ex_impl(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6,
    double* h_atom_virial6) {{
  if (!h || !view) {{
    set_error(h, "null handle or host view");
    return -1;
  }}
  auto* ch = ensure_cpu_handle(h);
  if (!ch) return -10;
  const int32_t rc = {prefix}cpu_impl::eval_host_ex(ch, view, h_f, h_e_atom, h_etotal, h_virial6, h_atom_virial6);
  if (rc != 0) {{
    const char* err = {prefix}cpu_impl::last_error(ch);
    set_error(
        h,
        (err && err[0] != '\\0') ? std::string(err)
                                 : ("CPU eval_host_ex failed with code " + std::to_string(rc)));
  }} else {{
    clear_error(h);
  }}
  return rc;
}}

static int32_t eval_device_ex_impl(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    double* d_atom_virial6,
    void* cuda_stream) {{
  if (!h || !view) {{
    set_error(h, "null handle or device view");
    return -1;
  }}
  auto* dh = ensure_cuda_handle(h);
  if (!dh) return -10;
  auto& lib = cuda_lib();
  const int32_t rc = lib.eval_device_ex(dh, view, d_f, d_e_atom, h_etotal, h_virial6, d_atom_virial6, cuda_stream);
  if (rc != 0) {{
    const char* err = lib.last_error ? lib.last_error(dh) : nullptr;
    set_error(
        h,
        (err && err[0] != '\\0') ? std::string(err)
                                 : ("CUDA eval_device_ex failed with code " + std::to_string(rc)));
  }} else {{
    clear_error(h);
  }}
  return rc;
}}

}}  // namespace {prefix}universal

extern "C" {{

const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) {{
  return &{prefix}universal::kUniversalInfo;
}}

int32_t gqc_mlip_cuda_create(const char* weights_path, gqc_mlip_cuda_handle_t* out_handle) {{
  if (!out_handle) {{
    g_{prefix}universal_last_error = "out_handle is null";
    return -1;
  }}
  *out_handle = nullptr;
  std::string wpath =
      (weights_path && weights_path[0] != '\\0')
          ? std::string(weights_path)
          : {prefix}universal::discover_default_weights_path();

  // Eagerly validate weights file existence and byte size without allocating GPU memory.
  const std::size_t need_bytes = static_cast<std::size_t>({weights_bytes}ULL);
  if (need_bytes > 0u) {{
    std::ifstream ifs(wpath, std::ios::binary | std::ios::ate);
    if (!ifs) {{
      g_{prefix}universal_last_error = "failed to open MLIP weights file: " + wpath;
      return -4;
    }}
    const std::streamsize sz = ifs.tellg();
    if (sz < 0 || static_cast<std::size_t>(sz) != need_bytes) {{
      g_{prefix}universal_last_error = "MLIP weights file size mismatch: " + wpath;
      return -5;
    }}
#if defined(__unix__) || defined(__APPLE__)
    // Canonicalize relative paths so a later chdir() cannot break lazy CPU/CUDA init.
    char resolved[PATH_MAX];
    if (::realpath(wpath.c_str(), resolved) != nullptr) {{
      wpath = std::string(resolved);
    }}
#endif
  }}

  auto* h = new (std::nothrow) gqc_mlip_cuda_context_t();
  if (!h) {{
    g_{prefix}universal_last_error = "failed to allocate universal MLIP handle";
    return -2;
  }}
  h->weights_path = wpath;
  *out_handle = h;
  return 0;
}}

void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t handle) {{
  if (!handle) return;
  auto* ch = handle->cpu_handle.exchange(nullptr, std::memory_order_acq_rel);
  if (ch) {prefix}cpu_impl::destroy(ch);
  auto* dh = handle->cuda_handle.exchange(nullptr, std::memory_order_acq_rel);
  if (dh) {{
    auto& lib = {prefix}universal::cuda_lib();
    if (lib.destroy) lib.destroy(dh);
  }}
  delete handle;
}}

int32_t gqc_mlip_cuda_eval_host_ex(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6,
    double* h_atom_virial6) {{
  return {prefix}universal::eval_host_ex_impl(h, view, h_f, h_e_atom, h_etotal, h_virial6, h_atom_virial6);
}}

int32_t gqc_mlip_cuda_eval_host(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6) {{
  return {prefix}universal::eval_host_ex_impl(h, view, h_f, h_e_atom, h_etotal, h_virial6, nullptr);
}}

int32_t gqc_mlip_cuda_eval_device_ex(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    double* d_atom_virial6,
    void* cuda_stream) {{
  return {prefix}universal::eval_device_ex_impl(h, view, d_f, d_e_atom, h_etotal, h_virial6, d_atom_virial6, cuda_stream);
}}

int32_t gqc_mlip_cuda_eval_device(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    void* cuda_stream) {{
  return {prefix}universal::eval_device_ex_impl(h, view, d_f, d_e_atom, h_etotal, h_virial6, nullptr, cuda_stream);
}}

int32_t gqc_mlip_cuda_eval_device_async(
    gqc_mlip_cuda_handle_t h,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* d_ev7,
    int32_t ev7_accumulate,
    double* d_atom_virial6,
    void* cuda_stream) {{
  if (!h || !view) {{
    {prefix}universal::set_error(h, "null handle or device view");
    return -1;
  }}
  auto* dh = {prefix}universal::ensure_cuda_handle(h);
  if (!dh) return -10;
  auto& lib = {prefix}universal::cuda_lib();
  const int32_t rc = lib.eval_device_async(dh, view, d_f, d_e_atom, d_ev7, ev7_accumulate, d_atom_virial6, cuda_stream);
  if (rc != 0) {{
    const char* err = lib.last_error ? lib.last_error(dh) : nullptr;
    {prefix}universal::set_error(
        h,
        (err && err[0] != '\\0')
            ? std::string(err)
            : ("CUDA eval_device_async failed with code " + std::to_string(rc)));
  }} else {{
    {prefix}universal::clear_error(h);
  }}
  return rc;
}}

const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t handle) {{
  if (handle) {{
    std::lock_guard<std::mutex> lock(handle->err_mu);
    if (!handle->last_error.empty()) {{
      g_{prefix}universal_last_error = handle->last_error;
      return g_{prefix}universal_last_error.c_str();
    }}
  }}
  return g_{prefix}universal_last_error.c_str();
}}

}}  // extern "C"
"""


@dataclass(frozen=True)
class MlipUniversalArtifact:
    """Exported single-file universal (OpenMP CPU + lazy CUDA) MLIP library and shared weights."""

    out_dir: Path
    so_path: Path
    weights_path: Path
    cpp_path: Path
    cu_path: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]


def compile_mlip_universal_bundle(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    compress_fatbin: bool = True,
    nvcc: str = "nvcc",
    cxx: str | None = None,
    openmp: bool = True,
    strip_binary: bool = True,
    keep_sources: bool = True,
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
) -> MlipUniversalArtifact:
    """Compile any traced MLIP into a single zero-CUDA-dependency universal ``.so`` + shared ``.weights.bin``."""
    if precision_mode not in SUPPORTED_GEMM_PRECISIONS:
        raise ValueError(
            f"Unsupported precision_mode {precision_mode!r}; expected one of {SUPPORTED_GEMM_PRECISIONS}"
        )
    if precision_mode == "fp64" and weight_storage_dtype == "float32":
        weight_storage_dtype = "float64"
    cpu_precision_mode = "fp64" if precision_mode == "fp64" else "fp32"

    input_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    runtime_inputs = input_names - set(traced.weight_feeds.keys()) - {"bar_energy"}
    output_names = set(traced.program.outputs)
    supported_edge_inputs = {
        "edge_vec",
        "dst_idx",
        "src_idx",
        "dst_type",
        "dst_type_e",
        "src_type_e",
        "edge_mask",
        "pair_q",
        "pair_k",
        "pair_dst",
    }
    supported_dense_inputs = {
        "extended_coord",
        "extended_atype",
        "local_atype",
        "nlist",
        "nlist_mask",
        "mapping",
        "local_idx",
    }
    is_dense_nlist = "extended_coord" in runtime_inputs and "coord_grad" in output_names
    if is_dense_nlist:
        unsupported = sorted(runtime_inputs - supported_dense_inputs)
        if unsupported:
            raise ValueError(
                "compile_mlip_universal_bundle (dense-nlist mode) requires runtime inputs "
                f"to be a subset of {sorted(supported_dense_inputs)}; got {unsupported}"
            )
        if "energy" not in output_names or "coord_grad" not in output_names:
            raise ValueError(
                "compile_mlip_universal_bundle (dense-nlist mode) requires 'energy' + "
                f"'coord_grad' outputs; got {sorted(output_names)}"
            )
        if not spec.extra_metadata.get("nlist_sel"):
            raise ValueError(
                "compile_mlip_universal_bundle (dense-nlist mode) requires non-empty "
                "spec.extra_metadata['nlist_sel']"
            )
    else:
        unsupported = sorted(runtime_inputs - supported_edge_inputs)
        if unsupported:
            raise ValueError(
                "compile_mlip_universal_bundle requires an edge-graph trace whose runtime "
                f"inputs are a subset of {sorted(supported_edge_inputs)}; got {unsupported}"
            )
        if (
            "edge_vec" not in runtime_inputs
            or "energy" not in output_names
            or "edge_grad" not in output_names
        ):
            raise ValueError(
                "compile_mlip_universal_bundle requires an edge-graph trace with 'edge_vec' "
                "input and 'energy' + 'edge_grad' outputs; got "
                f"inputs={sorted(runtime_inputs)}, outputs={sorted(output_names)}"
            )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    active_species = tuple(species) if species is not None else tuple(spec.type_map)

    canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda_archs)
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in cuda_archs)
    primary_arch = (
        min(
            canonical_archs,
            key=lambda a: (
                int(a.removeprefix("sm_")) if a.removeprefix("sm_").isdigit() else 80
            ),
        )
        if canonical_archs
        else "sm_80"
    )
    primary_target = cuda_target_info(primary_arch)

    # 1. Plan once and emit CUDA bundle + canonical shared weights.bin layout.
    plan = plan_cuda(
        traced.program,
        primary_target,
        schedule=_DEFAULT_UNIVERSAL_SCHEDULE,
    )
    cuda_core_bundle = pack_cuda_resident_dynamic_bundle(
        plan,
        dynamic_axes=dict(traced.dynamic_axes),
        symbol_order=traced.symbol_order,
        weight_feeds=dict(traced.weight_feeds),
        index_target_symbols=traced.index_target_symbols,
        gemm_precision=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )
    weights_blob = cuda_core_bundle.weights_blob
    weights_sha256 = str(
        cuda_core_bundle.manifest["weights_bin"].get(
            "sha256", hashlib.sha256(weights_blob).hexdigest()
        )
    )
    bridge_cu = _build_mlip_cuda_bridge(
        spec,
        cuda_core_bundle.manifest,
        model_id=model_id,
        precision_mode=precision_mode,
        species=active_species,
        prefix="gqc_",
    )
    full_cu = cuda_core_bundle.cuda_source + "\n" + bridge_cu

    # 2. Emit OpenMP CPU backend sharing the EXACT byte offsets of CUDA's weights.bin.
    cpu_cpp_core, cpu_manifest = emit_cpu_resident_dynamic_source(
        plan,
        dynamic_axes=dict(traced.dynamic_axes),
        symbol_order=traced.symbol_order,
        static_input_names=traced.weight_feeds.keys(),
        index_target_symbols=traced.index_target_symbols,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_u_",
        shared_weights_layout=cuda_core_bundle.manifest["weights_bin"],
    )
    cpu_bridge_internal = _build_mlip_cpu_bridge(
        spec,
        cpu_manifest,
        model_id=model_id,
        precision_mode=cpu_precision_mode,
        species=active_species,
        weights_sha256=weights_sha256,
        prefix="gqc_u_",
        export_c_abi=False,
    )
    dispatcher_cpp = _build_universal_dispatcher_cpp(
        spec,
        cuda_core_bundle.manifest,
        model_id=model_id,
        precision_mode=precision_mode,
        species=active_species,
        weights_sha256=weights_sha256,
        prefix="gqc_u_",
    )
    full_cpp = cpu_cpp_core + "\n" + cpu_bridge_internal + "\n" + dispatcher_cpp

    cu_path = target_dir / f"{model_id}.cu"
    cpp_path = target_dir / f"{model_id}.cpp"
    weights_path = target_dir / f"{model_id}.weights.bin"
    so_path = target_dir / f"{model_id}.so"
    manifest_path = target_dir / f"{model_id}.manifest.json"

    stage_tag = f".tmp.{os.getpid()}.{id(cuda_core_bundle)}"
    tmp_cu = target_dir / f"{model_id}{stage_tag}.cu"
    tmp_payload_so = target_dir / f"{model_id}{stage_tag}.cuda_payload.so"
    tmp_payload_asm = target_dir / f"{model_id}{stage_tag}.payload.S"
    tmp_ver_script = target_dir / f"{model_id}{stage_tag}.exports.map"
    tmp_cpp = target_dir / f"{model_id}{stage_tag}.cpp"
    tmp_weights = target_dir / f"{model_id}{stage_tag}.weights.bin"
    tmp_so = target_dir / f"{model_id}{stage_tag}.so"

    abi_include_dir = _resolve_mlip_cuda_include_dir()
    runtime_include_dir = _resolve_cpu_runtime_include_dir()
    nvcc_resolved = shutil.which(nvcc) or (nvcc if Path(nvcc).is_file() else None)
    if not nvcc_resolved:
        raise FileNotFoundError(
            f"Universal CPU+CUDA compilation requires `nvcc` on PATH (got nvcc={nvcc!r}); "
            "use target='cpu' on CPU-only machines without CUDA Toolkit."
        )
    nvcc_path = Path(nvcc_resolved).resolve()
    cuda_lib64 = nvcc_path.parents[1] / "lib64"
    cxx_bin = _find_cxx_compiler(cxx)
    use_openmp = bool(openmp) and _cxx_supports_openmp(cxx_bin)

    arch_opts: list[str] = []
    for a in compile_archs:
        num = a.removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
    if include_ptx and compile_archs:
        last_num = compile_archs[-1].removesuffix("-real").removesuffix("-virtual")
        arch_opts.extend(
            ["-gencode", f"arch=compute_{last_num},code=compute_{last_num}"]
        )

    safe_model_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_id)
    payload_soname = f"gqc_cuda_payload_{safe_model_id}_{weights_sha256[:12]}.so"
    extra_nvcc_opts: list[str] = [
        "-diag-suppress",
        "177",
        "-Xcompiler",
        "-O3",
        "-Xlinker",
        f"-soname,{payload_soname}",
        "-Xlinker",
        "-Bsymbolic-functions",
    ]
    if compress_fatbin:
        from ..tensor.native_jit import _probe_nvcc_version

        if _probe_nvcc_version(str(nvcc_path)) >= (12, 8):
            extra_nvcc_opts.append("--compress-mode=size")
    if cuda_lib64.is_dir():
        extra_nvcc_opts.extend(
            ["-L", str(cuda_lib64), "-Xlinker", f"-rpath,{cuda_lib64}"]
        )

    try:
        tmp_cu.write_text(full_cu, encoding="utf-8")
        tmp_weights.write_bytes(weights_blob)

        # 3. Compile embedded CUDA payload .so via nvcc.
        adapter = CudaCompilerAdapter(nvcc=nvcc_path, target=primary_target)
        cuda_libs = (
            ("cublas", "cusolver", "dl")
            if cuda_core_bundle.manifest.get("uses_cusolver")
            else ("cublas", "dl")
        )
        nvcc_res = adapter.compile_shared(
            tmp_cu,
            tmp_payload_so,
            includes=(abi_include_dir,),
            libraries=cuda_libs,
            options=tuple(extra_nvcc_opts),
            architecture_options=tuple(arch_opts) if arch_opts else None,
        )
        if nvcc_res.returncode != 0:
            raise RuntimeError(
                f"nvcc compilation failed for universal CUDA payload {model_id} "
                f"(rc={nvcc_res.returncode}):\n{nvcc_res.stderr or nvcc_res.stdout}"
            )
        if strip_binary and shutil.which("strip"):
            subprocess.run(
                ["strip", "--strip-unneeded", str(tmp_payload_so)], check=True
            )
        payload_bytes = tmp_payload_so.stat().st_size

        # 4. Compile outer universal .so with pure C++17 + OpenMP (zero CUDA DT_NEEDED!).
        tmp_cpp.write_text(full_cpp, encoding="utf-8")
        tmp_payload_asm.write_text(
            _build_payload_incbin_asm(tmp_payload_so, sym_prefix="gqc_u_"),
            encoding="utf-8",
        )
        tmp_ver_script.write_text(_build_universal_version_script(), encoding="utf-8")
        cxx_cmd = [
            cxx_bin,
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-Wno-unused-function",
            f"-I{abi_include_dir}",
            f"-I{runtime_include_dir}",
        ]
        if sys.platform.startswith("linux"):
            cxx_cmd.extend(
                [
                    "-Wl,-Bsymbolic-functions",
                    f"-Wl,--version-script,{tmp_ver_script}",
                ]
            )
        if use_openmp:
            cxx_cmd.append("-fopenmp")
        cxx_cmd.extend([str(tmp_cpp), str(tmp_payload_asm), "-o", str(tmp_so), "-lm"])
        if os.name == "posix":
            cxx_cmd.append("-ldl")

        cxx_proc = subprocess.run(cxx_cmd, capture_output=True, text=True, check=False)
        if cxx_proc.returncode != 0:
            raise RuntimeError(
                f"C++ compilation failed for universal MLIP {model_id} "
                f"(rc={cxx_proc.returncode}):\n{cxx_proc.stderr or cxx_proc.stdout}"
            )
        if strip_binary and shutil.which("strip"):
            subprocess.run(["strip", "--strip-unneeded", str(tmp_so)], check=True)

        manifest = {
            "format": "gqc-mlip-universal-v1",
            "target": "both",
            "openmp": use_openmp,
            "model_id": model_id,
            "architecture": spec.architecture,
            "precision_mode": precision_mode,
            "cpu_precision_mode": cpu_precision_mode,
            "rcut_angstrom": spec.rcut,
            "species": list(active_species),
            "cuda_archs": list(canonical_archs),
            "so_file": so_path.name,
            "so_bytes": tmp_so.stat().st_size,
            "so_sha256": file_hash(tmp_so),
            "cuda_payload_bytes": payload_bytes,
            "weights_file": weights_path.name,
            "weights_bytes": len(weights_blob),
            "weights_sha256": weights_sha256,
            "compiler_plan": {
                "cuda_cublas_gemm_count": cuda_core_bundle.manifest.get(
                    "cublas_gemm_count", 0
                ),
                "cpu_gemm_steps": cpu_manifest.get("gemm_steps", 0),
                "cpu_emitted_steps": cpu_manifest.get("emitted_steps", 0),
            },
        }
        tmp_weights.replace(weights_path)
        tmp_so.replace(so_path)
        atomic_json(manifest_path, manifest)
        if keep_sources:
            tmp_cpp.replace(cpp_path)
            tmp_cu.replace(cu_path)
        else:
            tmp_cpp.unlink(missing_ok=True)
            tmp_cu.unlink(missing_ok=True)
    finally:
        for p in (
            tmp_cu,
            tmp_payload_so,
            tmp_payload_asm,
            tmp_ver_script,
            tmp_cpp,
            tmp_weights,
            tmp_so,
        ):
            p.unlink(missing_ok=True)

    return MlipUniversalArtifact(
        out_dir=target_dir,
        so_path=so_path,
        weights_path=weights_path,
        cpp_path=cpp_path,
        cu_path=cu_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def export_mlip_universal(
    source: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    frontend: str = "auto",
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    compress_fatbin: bool = True,
    nvcc: str = "nvcc",
    cxx: str | None = None,
    openmp: bool = True,
    strip_binary: bool = True,
    keep_sources: bool = True,
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    **frontend_kwargs: typing.Any,
) -> MlipUniversalArtifact:
    """Model-agnostic MLIP -> single universal OpenMP CPU + lazy CUDA ``.so`` compiler."""
    if precision_mode == "fp64":
        if "edge_dtype" not in frontend_kwargs:
            frontend_kwargs["edge_dtype"] = "float64"
        if weight_storage_dtype == "float32":
            weight_storage_dtype = "float64"
    traced, spec = load_and_trace_mlip(
        source, frontend=frontend, species=species, **frontend_kwargs
    )
    return compile_mlip_universal_bundle(
        traced,
        spec,
        out_dir,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        compress_fatbin=compress_fatbin,
        nvcc=nvcc,
        cxx=cxx,
        openmp=openmp,
        strip_binary=strip_binary,
        keep_sources=keep_sources,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", "--checkpoint", dest="source", required=True)
    parser.add_argument("--frontend", default="auto")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--species", nargs="+", default=None)
    parser.add_argument(
        "--precision", choices=SUPPORTED_GEMM_PRECISIONS, default="fp32"
    )
    parser.add_argument("--arch", nargs="+", default=["120"])
    parser.add_argument("--include-ptx", action="store_true")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--cxx", default=None)
    parser.add_argument("--no-openmp", action="store_true")
    args = parser.parse_args(argv)

    art = export_mlip_universal(
        args.source,
        args.out_dir,
        model_id=args.model_id,
        frontend=args.frontend,
        species=args.species,
        precision_mode=args.precision,
        cuda_archs=tuple(args.arch),
        include_ptx=args.include_ptx,
        nvcc=args.nvcc,
        cxx=args.cxx,
        openmp=not args.no_openmp,
    )
    print(json.dumps(art.manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
