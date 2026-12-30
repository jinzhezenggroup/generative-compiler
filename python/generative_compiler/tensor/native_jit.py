"""In-process native CPU and CUDA JIT compiler and ctypes runner for TensorIR.

Compiles any TensorIR :class:`~generative_compiler.tensor.program.Program`
through :func:`~generative_compiler.tensor.dynamic_compile.compile_dynamic_program`,
caches the resulting shared library on disk by content hash (using ``ccache``
when available and atomic renames for multiprocess safety), and exposes both a
NumPy ``run(feeds)`` API and a zero-copy raw-pointer ``run_raw_ptrs(...)`` API
for direct PyTorch / JAX / DLPack tensor interop without Python interpreter
loops.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import typing
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from generative_compiler.common.cuda_target import normalize_cuda_architecture
from generative_compiler.common.paths import asset_path

from .dynamic_compile import DEFAULT_DYNAMIC_SCHEDULE, compile_dynamic_program
from .dynamic_symbolic import _parse_dynamic_axis_spec

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from .cuda_plan import TensorSchedule
    from .dynamic_symbolic import DynamicAxisSpec
    from .program import Program


_MEM_CACHE_LOCK = threading.RLock()
_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_NVCC_VER_CACHE: dict[str, tuple[int, int]] = {}


def _probe_nvcc_version(nvcc: str) -> tuple[int, int]:
    """Return ``(major, minor)`` version parsed from ``nvcc --version``."""
    with _MEM_CACHE_LOCK:
        cached = _NVCC_VER_CACHE.get(nvcc)
        if cached is not None:
            return cached
    ver = (12, 0)
    try:
        proc = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, check=False, timeout=15
        )
        import re

        m = re.search(r"release\s+(\d+)\.(\d+)", proc.stdout + proc.stderr)
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass
    with _MEM_CACHE_LOCK:
        _NVCC_VER_CACHE[nvcc] = ver
    return ver


def _resolve_nvcc_arch_flags(nvcc: str, norm_arch: str) -> list[str]:
    """Return nvcc architecture flags, preserving Blackwell sm_120 compatibility on older CUDA toolkits."""
    digits = norm_arch.removeprefix("sm_")
    arch_num = int(digits) if digits.isdigit() else 80
    major, minor = _probe_nvcc_version(nvcc)
    if arch_num >= 100 and (major, minor) < (12, 8):
        # Emit forward-compatible sm_89 PTX that JIT-compiles cleanly on RTX 5090 / Blackwell drivers.
        return ["-gencode=arch=compute_89,code=compute_89"]
    return [f"-arch={norm_arch}"]


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("GENERATIVE_COMPILER_JIT_CACHE_DIR")
    if env_dir:
        base = Path(env_dir)
    else:
        base = Path(tempfile.gettempdir()) / "generative_compiler_native_jit"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_cxx_compiler() -> str | None:
    for candidate in (os.environ.get("CXX"), "g++", "clang++", "c++"):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    return None


def _find_nvcc() -> str | None:
    env_nvcc = os.environ.get("NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cuda_dir in sorted(Path("/usr/local").glob("cuda*"), reverse=True):
        cand = cuda_dir / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    return None


def _cuda_extern_c_shim(prefix: str) -> str:
    """Append an extern \"C\" ABI wrapper around the static CUDA bundle helpers.

    Includes a persistent two-tier CUDA Graph LRU cache (Tier 1: full bound
    copy-in + eval + copy-out graph; Tier 2: core eval graph with batched C++
    D2D copy-in/copy-out) so small dynamic graphs eliminate per-kernel host
    launch and per-tensor ctypes overhead while remaining 100% general.
    """
    return f"""
namespace {{

struct {prefix}JitHandle {{
  {prefix}CudaContext* ctx = nullptr;
  cudaStream_t graph_stream = nullptr;
  cudaEvent_t sync_ev_in = nullptr;
  cudaEvent_t sync_ev_out = nullptr;
  bool graph_disabled = false;

  static constexpr int kMaxFullGraphs = 8;
  static constexpr int kMaxCoreGraphs = 8;

  struct FullGraphEntry {{
    cudaGraphExec_t exec = nullptr;
    uint64_t lru_tick = 0;
    const void* dyn_arena = nullptr;
    uint64_t dyn_ver = 0;
    std::int64_t syms[{prefix}kNumSyms > 0 ? {prefix}kNumSyms : 1] = {{}};
    std::vector<int> in_slots;
    std::vector<const void*> in_ptrs;
    std::vector<std::size_t> in_bytes;
    std::vector<int> out_slots;
    std::vector<void*> out_ptrs;
    std::vector<std::size_t> out_bytes;
  }};
  struct CoreGraphEntry {{
    cudaGraphExec_t exec = nullptr;
    uint64_t lru_tick = 0;
    const void* dyn_arena = nullptr;
    uint64_t dyn_ver = 0;
    std::int64_t syms[{prefix}kNumSyms > 0 ? {prefix}kNumSyms : 1] = {{}};
  }};

  FullGraphEntry full_graphs[kMaxFullGraphs];
  CoreGraphEntry core_graphs[kMaxCoreGraphs];
  uint64_t lru_clock = 0;

  void invalidate_graphs() {{
    for (int k = 0; k < kMaxFullGraphs; ++k) {{
      if (full_graphs[k].exec) {{
        cudaGraphExecDestroy(full_graphs[k].exec);
        full_graphs[k].exec = nullptr;
      }}
    }}
    for (int k = 0; k < kMaxCoreGraphs; ++k) {{
      if (core_graphs[k].exec) {{
        cudaGraphExecDestroy(core_graphs[k].exec);
        core_graphs[k].exec = nullptr;
      }}
    }}
  }}

  bool ensure_graph_stream() {{
    if (graph_stream) return true;
    if (cudaStreamCreateWithFlags(&graph_stream, cudaStreamNonBlocking) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&sync_ev_in, cudaEventDisableTiming) != cudaSuccess) return false;
    if (cudaEventCreateWithFlags(&sync_ev_out, cudaEventDisableTiming) != cudaSuccess) return false;
    return true;
  }}

  ~{prefix}JitHandle() {{
    invalidate_graphs();
    if (sync_ev_out) cudaEventDestroy(sync_ev_out);
    if (sync_ev_in) cudaEventDestroy(sync_ev_in);
    if (graph_stream) cudaStreamDestroy(graph_stream);
    if (ctx) {prefix}cuda_destroy(ctx);
  }}
}};

static bool {prefix}syms_match(const {prefix}CudaContext* ctx, const std::int64_t* cached) {{
  for (int k = 0; k < {prefix}kNumSyms; ++k) {{
    if (ctx->sym_extents[k] != cached[k]) return false;
  }}
  return true;
}}

static void {prefix}syms_copy(const {prefix}CudaContext* ctx, std::int64_t* dst) {{
  for (int k = 0; k < {prefix}kNumSyms; ++k) dst[k] = ctx->sym_extents[k];
}}

static int {prefix}copy_in_batch(
    {prefix}CudaContext* ctx, int n_in, const int* in_slots,
    const void* const* in_ptrs, const std::size_t* in_bytes,
    const int* in_is_dev, cudaStream_t stream) {{
  for (int i = 0; i < n_in; ++i) {{
    const std::size_t nb = in_bytes[i];
    if (nb == 0) continue;
    void* dst = {prefix}cuda_slot_ptr(ctx, in_slots[i]);
    if (!dst || !in_ptrs[i]) return -11;
    const cudaMemcpyKind kind = in_is_dev[i] ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    if (cudaMemcpyAsync(dst, in_ptrs[i], nb, kind, stream) != cudaSuccess) return -12;
  }}
  return 0;
}}

static int {prefix}copy_out_batch(
    {prefix}CudaContext* ctx, int n_out, const int* out_slots,
    void* const* out_ptrs, const std::size_t* out_bytes,
    const int* out_is_dev, cudaStream_t stream) {{
  for (int i = 0; i < n_out; ++i) {{
    const std::size_t nb = out_bytes[i];
    if (nb == 0) continue;
    void* src = {prefix}cuda_slot_ptr(ctx, out_slots[i]);
    if (!src || !out_ptrs[i]) return -13;
    const cudaMemcpyKind kind = out_is_dev[i] ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    if (cudaMemcpyAsync(out_ptrs[i], src, nb, kind, stream) != cudaSuccess) return -14;
  }}
  return 0;
}}

}}  // namespace

extern "C" {{

void* {prefix}jit_create() {{
  auto* ctx = {prefix}cuda_create();
  if (!ctx) return nullptr;
  auto* h = new {prefix}JitHandle();
  h->ctx = ctx;
  const char* env_dis = std::getenv("GQC_DISABLE_JIT_CUDA_GRAPH");
  h->graph_disabled = (env_dis != nullptr && env_dis[0] == '1');
  return static_cast<void*>(h);
}}

void {prefix}jit_destroy(void* ptr) {{
  delete static_cast<{prefix}JitHandle*>(ptr);
}}

int {prefix}jit_load_weights(void* ptr, const void* blob, std::size_t nbytes) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  h->invalidate_graphs();
  return {prefix}cuda_load_weights(h->ctx, blob, nbytes);
}}

int {prefix}jit_prepare(void* ptr, const std::int64_t* sym_extents, int n_syms) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  const void* prev_arena = h->ctx->dynamic_arena;
  std::int64_t dummy = 0;
  const std::int64_t* syms =
      (sym_extents != nullptr) ? sym_extents : ((n_syms == 0) ? &dummy : nullptr);
  int rc = {prefix}cuda_prepare(h->ctx, syms, n_syms);
  if (rc != 0 || h->ctx->dynamic_arena != prev_arena) {{
    h->invalidate_graphs();
  }}
  return rc;
}}

void* {prefix}jit_slot_ptr(void* ptr, int slot_id) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? {prefix}cuda_slot_ptr(h->ctx, slot_id) : nullptr;
}}

std::size_t {prefix}jit_slot_bytes(void* ptr, int slot_id) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? {prefix}cuda_slot_bytes(h->ctx, slot_id) : 0;
}}

int {prefix}jit_copy_in(void* ptr, int slot_id, const void* src, std::size_t nbytes,
                        int is_device, void* stream_ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  if (nbytes == 0) return 0;
  void* dst = {prefix}cuda_slot_ptr(h->ctx, slot_id);
  if (!dst || !src) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  cudaMemcpyKind kind = is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  return (cudaMemcpyAsync(dst, src, nbytes, kind, stream) == cudaSuccess) ? 0 : -2;
}}

int {prefix}jit_copy_out(void* ptr, int slot_id, void* dst, std::size_t nbytes,
                         int is_device, void* stream_ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  if (nbytes == 0) return 0;
  void* src = {prefix}cuda_slot_ptr(h->ctx, slot_id);
  if (!dst || !src) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  cudaMemcpyKind kind = is_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
  return (cudaMemcpyAsync(dst, src, nbytes, kind, stream) == cudaSuccess) ? 0 : -2;
}}

int {prefix}jit_reset_err(void* ptr, void* stream_ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  auto* ctx = h ? h->ctx : nullptr;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  if (ctx && ctx->d_linalg_err) {{
    if (cudaMemsetAsync(ctx->d_linalg_err, 0, sizeof(int), stream) != cudaSuccess) return -1;
  }}
  return 0;
}}

int {prefix}jit_run(void* ptr, void* stream_ptr, int sync) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  auto* ctx = h ? h->ctx : nullptr;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  const bool reset_err = (sync >= 0);
  int rc = {prefix}cuda_eval(ctx, stream, true, reset_err);
  if (rc != 0) return rc;
  if (cudaGetLastError() != cudaSuccess) return -97;
  if (sync > 0) {{
    if (cudaStreamSynchronize(stream) != cudaSuccess) return -99;
    int lerr = {prefix}cuda_last_error(ctx);
    if (lerr != 0) return lerr;
  }}
  return 0;
}}

int {prefix}jit_run_bound(
    void* ptr,
    int n_in,
    const int* in_slots,
    const void* const* in_ptrs,
    const std::size_t* in_bytes,
    const int* in_is_dev,
    int n_out,
    const int* out_slots,
    void* const* out_ptrs,
    const std::size_t* out_bytes,
    const int* out_is_dev,
    void* stream_ptr,
    int sync) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  auto* ctx = h->ctx;
  for (int i = 0; i < n_in; ++i) {{
    if (in_bytes[i] != {prefix}cuda_slot_bytes(ctx, in_slots[i])) return -21;
  }}
  for (int i = 0; i < n_out; ++i) {{
    if (out_bytes[i] != {prefix}cuda_slot_bytes(ctx, out_slots[i])) return -22;
  }}
  cudaStream_t caller_stream = static_cast<cudaStream_t>(stream_ptr);
  bool all_dev = true;
  for (int i = 0; i < n_in && all_dev; ++i) {{
    if (in_bytes[i] > 0 && !in_is_dev[i]) all_dev = false;
  }}
  for (int i = 0; i < n_out && all_dev; ++i) {{
    if (out_bytes[i] > 0 && !out_is_dev[i]) all_dev = false;
  }}
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool ext_capturing =
      (cudaStreamIsCapturing(caller_stream, &cap_status) == cudaSuccess &&
       cap_status != cudaStreamCaptureStatusNone);
  const bool can_graph = !h->graph_disabled && !ext_capturing && (sync >= 0);

  if (can_graph) {{
    const bool use_internal = (caller_stream == nullptr);
    cudaStream_t run_stream = caller_stream;
    if (use_internal) {{
      if (!h->ensure_graph_stream()) return -30;
      run_stream = h->graph_stream;
      cudaEventRecord(h->sync_ev_in, nullptr);
      cudaStreamWaitEvent(run_stream, h->sync_ev_in, 0);
    }}

    if (all_dev) {{
      int hit = -1;
      for (int k = 0; k < {prefix}JitHandle::kMaxFullGraphs; ++k) {{
        const auto& ge = h->full_graphs[k];
        if (ge.exec != nullptr &&
            ge.dyn_arena == ctx->dynamic_arena &&
            ge.dyn_ver == ctx->dyn_offsets_ver &&
            {prefix}syms_match(ctx, ge.syms) &&
            static_cast<int>(ge.in_slots.size()) == n_in &&
            static_cast<int>(ge.out_slots.size()) == n_out &&
            std::memcmp(ge.in_slots.data(), in_slots, static_cast<size_t>(n_in) * sizeof(int)) == 0 &&
            std::memcmp(ge.in_ptrs.data(), in_ptrs, static_cast<size_t>(n_in) * sizeof(const void*)) == 0 &&
            std::memcmp(ge.in_bytes.data(), in_bytes, static_cast<size_t>(n_in) * sizeof(std::size_t)) == 0 &&
            std::memcmp(ge.out_slots.data(), out_slots, static_cast<size_t>(n_out) * sizeof(int)) == 0 &&
            std::memcmp(ge.out_ptrs.data(), out_ptrs, static_cast<size_t>(n_out) * sizeof(void*)) == 0 &&
            std::memcmp(ge.out_bytes.data(), out_bytes, static_cast<size_t>(n_out) * sizeof(std::size_t)) == 0) {{
          hit = k;
          break;
        }}
      }}
      if (hit >= 0) {{
        h->full_graphs[hit].lru_tick = ++h->lru_clock;
        if (cudaGraphLaunch(h->full_graphs[hit].exec, run_stream) != cudaSuccess) {{
          h->invalidate_graphs();
          return -31;
        }}
        if (use_internal) {{
          cudaEventRecord(h->sync_ev_out, run_stream);
          cudaStreamWaitEvent(nullptr, h->sync_ev_out, 0);
        }}
        if (sync > 0) {{
          if (cudaStreamSynchronize(use_internal ? run_stream : caller_stream) != cudaSuccess) return -99;
          int lerr = {prefix}cuda_last_error(ctx);
          if (lerr != 0) return lerr;
        }}
        return 0;
      }}
      int slot = 0;
      uint64_t best_tick = UINT64_MAX;
      for (int k = 0; k < {prefix}JitHandle::kMaxFullGraphs; ++k) {{
        if (h->full_graphs[k].exec == nullptr) {{ slot = k; break; }}
        if (h->full_graphs[k].lru_tick < best_tick) {{ best_tick = h->full_graphs[k].lru_tick; slot = k; }}
      }}
      if (h->full_graphs[slot].exec) {{
        cudaGraphExecDestroy(h->full_graphs[slot].exec);
        h->full_graphs[slot].exec = nullptr;
      }}
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(run_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {{
        int rc_cap = {prefix}copy_in_batch(ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, run_stream);
        if (rc_cap == 0) rc_cap = {prefix}cuda_eval(ctx, run_stream, true, true);
        if (rc_cap == 0) rc_cap = {prefix}copy_out_batch(ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, run_stream);
        if (cudaStreamEndCapture(run_stream, &graph) == cudaSuccess && graph != nullptr && rc_cap == 0) {{
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {{
            auto& ge = h->full_graphs[slot];
            ge.exec = exec;
            ge.lru_tick = ++h->lru_clock;
            ge.dyn_arena = ctx->dynamic_arena;
            ge.dyn_ver = ctx->dyn_offsets_ver;
            {prefix}syms_copy(ctx, ge.syms);
            ge.in_slots.assign(in_slots, in_slots + n_in);
            ge.in_ptrs.assign(in_ptrs, in_ptrs + n_in);
            ge.in_bytes.assign(in_bytes, in_bytes + n_in);
            ge.out_slots.assign(out_slots, out_slots + n_out);
            ge.out_ptrs.assign(out_ptrs, out_ptrs + n_out);
            ge.out_bytes.assign(out_bytes, out_bytes + n_out);
            cudaGraphDestroy(graph);
            if (cudaGraphLaunch(exec, run_stream) != cudaSuccess) {{
              h->invalidate_graphs();
              return -32;
            }}
            if (use_internal) {{
              cudaEventRecord(h->sync_ev_out, run_stream);
              cudaStreamWaitEvent(nullptr, h->sync_ev_out, 0);
            }}
            if (sync > 0) {{
              if (cudaStreamSynchronize(use_internal ? run_stream : caller_stream) != cudaSuccess) return -99;
              int lerr = {prefix}cuda_last_error(ctx);
              if (lerr != 0) return lerr;
            }}
            return 0;
          }}
        }}
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
      }}
    }}

    int rc = {prefix}copy_in_batch(ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, run_stream);
    if (rc != 0) return rc;
    int core_hit = -1;
    for (int k = 0; k < {prefix}JitHandle::kMaxCoreGraphs; ++k) {{
      const auto& ge = h->core_graphs[k];
      if (ge.exec != nullptr &&
          ge.dyn_arena == ctx->dynamic_arena &&
          ge.dyn_ver == ctx->dyn_offsets_ver &&
          {prefix}syms_match(ctx, ge.syms)) {{
        core_hit = k;
        break;
      }}
    }}
    bool ran_core = false;
    if (core_hit >= 0) {{
      h->core_graphs[core_hit].lru_tick = ++h->lru_clock;
      if (cudaGraphLaunch(h->core_graphs[core_hit].exec, run_stream) == cudaSuccess) {{
        ran_core = true;
      }} else {{
        h->invalidate_graphs();
      }}
    }} else {{
      int slot = 0;
      uint64_t best_tick = UINT64_MAX;
      for (int k = 0; k < {prefix}JitHandle::kMaxCoreGraphs; ++k) {{
        if (h->core_graphs[k].exec == nullptr) {{ slot = k; break; }}
        if (h->core_graphs[k].lru_tick < best_tick) {{ best_tick = h->core_graphs[k].lru_tick; slot = k; }}
      }}
      if (h->core_graphs[slot].exec) {{
        cudaGraphExecDestroy(h->core_graphs[slot].exec);
        h->core_graphs[slot].exec = nullptr;
      }}
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(run_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {{
        int rc_cap = {prefix}cuda_eval(ctx, run_stream, true, true);
        if (cudaStreamEndCapture(run_stream, &graph) == cudaSuccess && graph != nullptr && rc_cap == 0) {{
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {{
            auto& ge = h->core_graphs[slot];
            ge.exec = exec;
            ge.lru_tick = ++h->lru_clock;
            ge.dyn_arena = ctx->dynamic_arena;
            ge.dyn_ver = ctx->dyn_offsets_ver;
            {prefix}syms_copy(ctx, ge.syms);
            cudaGraphDestroy(graph);
            if (cudaGraphLaunch(exec, run_stream) == cudaSuccess) ran_core = true;
          }}
        }}
        if (!ran_core && graph) cudaGraphDestroy(graph);
        if (!ran_core) cudaGetLastError();
      }}
    }}
    if (!ran_core) {{
      rc = {prefix}cuda_eval(ctx, run_stream, true, true);
      if (rc != 0) return rc;
    }}
    rc = {prefix}copy_out_batch(ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, run_stream);
    if (rc != 0) return rc;
    if (use_internal) {{
      cudaEventRecord(h->sync_ev_out, run_stream);
      cudaStreamWaitEvent(nullptr, h->sync_ev_out, 0);
    }}
    if (sync > 0) {{
      if (cudaStreamSynchronize(use_internal ? run_stream : caller_stream) != cudaSuccess) return -99;
      int lerr = {prefix}cuda_last_error(ctx);
      if (lerr != 0) return lerr;
    }}
    return 0;
  }}

  int rc = {prefix}copy_in_batch(ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, caller_stream);
  if (rc != 0) return rc;
  rc = {prefix}cuda_eval(ctx, caller_stream, true, sync >= 0);
  if (rc != 0) return rc;
  rc = {prefix}copy_out_batch(ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, caller_stream);
  if (rc != 0) return rc;
  if (cudaGetLastError() != cudaSuccess) return -97;
  if (sync > 0) {{
    if (cudaStreamSynchronize(caller_stream) != cudaSuccess) return -99;
    int lerr = {prefix}cuda_last_error(ctx);
    if (lerr != 0) return lerr;
  }}
  return 0;
}}

int {prefix}jit_sync(void* ptr, void* stream_ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  auto* ctx = h ? h->ctx : nullptr;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  int lerr = {prefix}cuda_last_error(ctx);
  return lerr;
}}

}}  // extern "C"
"""


def _dtype_to_numpy(dtype: str) -> np.dtype[typing.Any]:
    mapping = {
        "float32": np.dtype(np.float32),
        "float64": np.dtype(np.float64),
        "int64": np.dtype(np.int64),
        "bool": np.dtype(np.bool_),
        "complex64": np.dtype(np.complex64),
        "complex128": np.dtype(np.complex128),
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported native JIT dtype: {dtype!r}")
    return mapping[dtype]


def _atomic_build_shared(
    *,
    source_text: str,
    suffix: str,
    build_key: str,
    cache_dir: Path,
    compile_cmd_fn: typing.Callable[[Path, Path], list[str]],
) -> Path:
    """Compile a shared library into ``cache_dir`` atomically by content key."""
    so_path = cache_dir / f"gc_jit_{build_key}.so"
    if so_path.is_file():
        return so_path

    # Build in a process-unique staging dir inside cache_dir and rename atomically.
    pid_tid = f"{os.getpid()}_{threading.get_ident()}"
    stage_dir = cache_dir / f".stage_{build_key}_{pid_tid}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    src_path = stage_dir / f"module{suffix}"
    tmp_so = stage_dir / "module.so"
    try:
        src_path.write_text(source_text, encoding="utf-8")
        cmd = compile_cmd_fn(src_path, tmp_so)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Native JIT compilation failed (exit {proc.returncode}):\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stderr:\n{proc.stderr[-4000:]}"
            )
        os.replace(tmp_so, so_path)
        return so_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _load_cdll(so_path: Path) -> ctypes.CDLL:
    key = str(so_path.resolve())
    with _MEM_CACHE_LOCK:
        lib = _LIB_CACHE.get(key)
        if lib is None:
            lib = ctypes.CDLL(key)
            _LIB_CACHE[key] = lib
        return lib


class CompiledDynamicProgram:
    """Live native CPU or CUDA handle backed by a compiled TensorIR shared library.

    Supports both NumPy dict execution (:meth:`run`) and zero-copy raw-pointer
    execution (:meth:`run_raw_ptrs`) for direct PyTorch / JAX / DLPack interop.
    """

    def __init__(
        self,
        *,
        backend: typing.Literal["cpu", "cuda"],
        lib: ctypes.CDLL,
        so_path: Path,
        prefix: str,
        manifest: dict[str, typing.Any],
        weights_blob: bytes,
        program_hash: str,
        input_specs: dict[str, tuple[tuple[int, ...], str]],
        output_specs: dict[str, tuple[tuple[int, ...], str]],
        dynamic_axes: Mapping[str, Mapping[int, tuple[str, int]]],
        symbol_order: tuple[str, ...],
    ) -> None:
        self.backend = backend
        self._lib = lib
        self.so_path = so_path
        self.prefix = prefix
        self.manifest = manifest
        self.program_hash = program_hash
        self.input_specs = input_specs
        self.output_specs = output_specs
        self.dynamic_axes = {k: dict(v) for k, v in dynamic_axes.items()}
        self.symbol_order = symbol_order
        self._lock = threading.RLock()
        self._ctx: int | None = None
        self._last_syms: tuple[int, ...] | None = None
        self._bind_symbols()
        self._init_context(weights_blob)

    def _bind_symbols(self) -> None:
        p = self.prefix
        lib = self._lib
        with _MEM_CACHE_LOCK:
            if self.backend == "cpu":
                self._fn_create = getattr(lib, f"{p}model_create")
                self._fn_create.argtypes = []
                self._fn_create.restype = ctypes.c_void_p
                self._fn_destroy = getattr(lib, f"{p}model_destroy")
                self._fn_destroy.argtypes = [ctypes.c_void_p]
                self._fn_destroy.restype = None
                self._fn_load_weights = getattr(lib, f"{p}model_load_weights")
                self._fn_load_weights.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                self._fn_load_weights.restype = ctypes.c_int
                self._fn_prepare = getattr(lib, f"{p}model_prepare")
                self._fn_prepare.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                self._fn_prepare.restype = ctypes.c_int
                self._fn_slot_ptr = getattr(lib, f"{p}model_slot_ptr")
                self._fn_slot_ptr.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                self._fn_slot_ptr.restype = ctypes.c_void_p
                self._fn_slot_bytes = getattr(lib, f"{p}model_slot_bytes")
                self._fn_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                self._fn_slot_bytes.restype = ctypes.c_size_t
                self._fn_run = getattr(lib, f"{p}model_run")
                self._fn_run.argtypes = [ctypes.c_void_p]
                self._fn_run.restype = ctypes.c_int
            else:
                self._fn_create = getattr(lib, f"{p}jit_create")
                self._fn_create.argtypes = []
                self._fn_create.restype = ctypes.c_void_p
                self._fn_destroy = getattr(lib, f"{p}jit_destroy")
                self._fn_destroy.argtypes = [ctypes.c_void_p]
                self._fn_destroy.restype = None
                self._fn_load_weights = getattr(lib, f"{p}jit_load_weights")
                self._fn_load_weights.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                self._fn_load_weights.restype = ctypes.c_int
                self._fn_prepare = getattr(lib, f"{p}jit_prepare")
                self._fn_prepare.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                ]
                self._fn_prepare.restype = ctypes.c_int
                self._fn_slot_bytes = getattr(lib, f"{p}jit_slot_bytes")
                self._fn_slot_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int]
                self._fn_slot_bytes.restype = ctypes.c_size_t
                self._fn_copy_in = getattr(lib, f"{p}jit_copy_in")
                self._fn_copy_in.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                self._fn_copy_in.restype = ctypes.c_int
                self._fn_copy_out = getattr(lib, f"{p}jit_copy_out")
                self._fn_copy_out.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                self._fn_copy_out.restype = ctypes.c_int
                self._fn_run = getattr(lib, f"{p}jit_run")
                self._fn_run.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                ]
                self._fn_run.restype = ctypes.c_int
                self._fn_sync = getattr(lib, f"{p}jit_sync")
                self._fn_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                self._fn_sync.restype = ctypes.c_int
                self._fn_run_bound = getattr(lib, f"{p}jit_run_bound", None)
                if self._fn_run_bound is not None:
                    self._fn_run_bound.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int),
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_int),
                        ctypes.c_int,
                        ctypes.POINTER(ctypes.c_int),
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_int),
                        ctypes.c_void_p,
                        ctypes.c_int,
                    ]
                    self._fn_run_bound.restype = ctypes.c_int
                self._bound_in_names: tuple[str, ...] = ()
                self._bound_out_names: tuple[str, ...] = ()
                self._bound_in_slots: typing.Any = None
                self._bound_in_ptrs: typing.Any = None
                self._bound_in_bytes: typing.Any = None
                self._bound_in_is_dev: typing.Any = None
                self._bound_out_slots: typing.Any = None
                self._bound_out_ptrs: typing.Any = None
                self._bound_out_bytes: typing.Any = None
                self._bound_out_is_dev: typing.Any = None

    def _init_context(self, weights_blob: bytes) -> None:
        ctx = self._fn_create()
        if not ctx:
            raise RuntimeError(f"Failed to create native {self.backend} context")
        self._ctx = int(ctx)
        if weights_blob:
            buf = (ctypes.c_ubyte * len(weights_blob)).from_buffer_copy(weights_blob)
            rc = self._fn_load_weights(self._ctx, buf, len(weights_blob))
            if rc != 0:
                self.close()
                raise RuntimeError(
                    f"Failed to load weights into native {self.backend} context (rc={rc})"
                )
        elif self.backend == "cuda":
            # Mark zero-weight CUDA context as loaded.
            rc = self._fn_load_weights(self._ctx, None, 0)
            if rc != 0:
                self.close()
                raise RuntimeError(
                    f"Failed to initialize empty weights on CUDA context (rc={rc})"
                )
        if not self.symbol_order:
            self._ensure_prepared(())

    def _ensure_prepared(self, sym_values: tuple[int, ...]) -> None:
        if self._last_syms == sym_values:
            return
        if len(sym_values) != len(self.symbol_order):
            raise ValueError(
                f"Expected {len(self.symbol_order)} symbol extents {self.symbol_order}, "
                f"got {sym_values}"
            )
        # Invalidate cached symbols before calling prepare so an OOM failure
        # cannot leave stale _last_syms after native arena deallocation.
        self._last_syms = None
        if self.backend == "cpu":
            if sym_values:
                arr = (ctypes.c_int32 * len(sym_values))(*sym_values)
                rc = self._fn_prepare(self._ctx, arr, len(sym_values))
            else:
                dummy = ctypes.c_int32(0)
                rc = self._fn_prepare(self._ctx, ctypes.byref(dummy), 0)
        else:
            if sym_values:
                arr64 = (ctypes.c_int64 * len(sym_values))(*sym_values)
                rc = self._fn_prepare(self._ctx, arr64, len(sym_values))
            else:
                dummy64 = ctypes.c_int64(0)
                rc = self._fn_prepare(self._ctx, ctypes.byref(dummy64), 0)
        if rc != 0:
            raise RuntimeError(
                f"Native {self.backend} prepare failed for symbols {sym_values} (rc={rc})"
            )
        self._last_syms = sym_values

    def infer_sym_extents(
        self,
        shapes: Mapping[str, Sequence[int]],
        explicit: Mapping[str, int] | None = None,
    ) -> tuple[int, ...]:
        """Resolve runtime values for ``symbol_order`` from input shapes."""
        if not self.symbol_order:
            return ()
        resolved: dict[str, int] = dict(explicit or {})
        for name, axis_map in self.dynamic_axes.items():
            if name not in shapes:
                continue
            shp = shapes[name]
            for ax, (sym, factor) in axis_map.items():
                raw_dim = int(shp[ax])
                if raw_dim % factor != 0:
                    raise ValueError(
                        f"Runtime extent {raw_dim} on input {name!r} axis {ax} is not "
                        f"divisible by symbolic factor {factor} for {sym!r}"
                    )
                val = raw_dim // factor
                if sym in resolved and resolved[sym] != val:
                    raise ValueError(
                        f"Inconsistent runtime extent for symbol {sym!r}: "
                        f"{resolved[sym]} vs {val} on input {name!r} axis {ax}"
                    )
                resolved[sym] = val
        missing = [s for s in self.symbol_order if s not in resolved]
        if missing:
            raise ValueError(f"Could not infer runtime extents for symbols {missing}")
        return tuple(resolved[s] for s in self.symbol_order)

    def output_shape(
        self, name: str, sym_values: tuple[int, ...] = ()
    ) -> tuple[int, ...]:
        """Compute concrete output shape for ``name`` given ``sym_values``."""
        out_meta = self.manifest["outputs"][name]
        sym_map = dict(zip(self.symbol_order, sym_values, strict=True))
        if "sym_shape" in out_meta:
            dims: list[int] = []
            for entry in out_meta["sym_shape"]:
                if isinstance(entry, int):
                    dims.append(entry)
                elif isinstance(entry, str):
                    if "*" in entry:
                        fac_s, sym_s = entry.split("*", 1)
                        dims.append(int(fac_s) * sym_map[sym_s])
                    elif entry in sym_map:
                        dims.append(sym_map[entry])
                    else:
                        dims.append(int(entry))
                elif isinstance(entry, dict):
                    sym = entry.get("sym")
                    fac = int(entry.get("factor", 1))
                    dims.append(fac if sym is None else fac * sym_map[sym])
                elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                    sym, fac = entry
                    dims.append(int(fac) if sym is None else int(fac) * sym_map[sym])
                else:
                    dims.append(int(typing.cast(typing.Any, entry)))
            return tuple(dims)
        return self.output_specs[name][0]

    def run_raw_ptrs(
        self,
        inputs: Mapping[str, tuple[int, int, bool]],
        outputs: Mapping[str, tuple[int, int, bool]],
        *,
        sym_extents: tuple[int, ...] = (),
        stream: int = 0,
        sync: bool = True,
    ) -> None:
        """Execute natively using raw ``(data_ptr, nbytes, is_device_ptr)`` tuples."""
        with self._lock:
            if self._ctx is None:
                raise RuntimeError("CompiledDynamicProgram has been closed")
            self._ensure_prepared(sym_extents)
            dyn_in = self.manifest["dynamic_inputs"]
            out_meta = self.manifest["outputs"]

            if self.backend == "cpu":
                for name, (ptr, nbytes, is_dev) in inputs.items():
                    if is_dev:
                        raise ValueError(
                            f"CPU native runner received device pointer for input {name!r}"
                        )
                    if name not in dyn_in:
                        continue
                    slot = int(dyn_in[name]["slot"])
                    expected = int(self._fn_slot_bytes(self._ctx, slot))
                    if nbytes != expected:
                        raise ValueError(
                            f"Input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                        )
                    if nbytes > 0:
                        dst = self._fn_slot_ptr(self._ctx, slot)
                        if not dst or not ptr:
                            raise RuntimeError(
                                f"Null buffer pointer copying input {name!r}"
                            )
                        ctypes.memmove(dst, ptr, nbytes)
                rc = self._fn_run(self._ctx)
                if rc != 0:
                    raise RuntimeError(f"Native CPU execution failed (rc={rc})")
                for name, (ptr, nbytes, is_dev) in outputs.items():
                    if is_dev:
                        raise ValueError(
                            f"CPU native runner received device pointer for output {name!r}"
                        )
                    slot = int(out_meta[name]["slot"])
                    expected = int(self._fn_slot_bytes(self._ctx, slot))
                    if nbytes != expected:
                        raise ValueError(
                            f"Output {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                        )
                    if nbytes > 0:
                        src = self._fn_slot_ptr(self._ctx, slot)
                        if not src or not ptr:
                            raise RuntimeError(
                                f"Null buffer pointer copying output {name!r}"
                            )
                        ctypes.memmove(ptr, src, nbytes)
            else:
                stream_arg = ctypes.c_void_p(stream)
                if self._fn_run_bound is not None:
                    in_names = tuple(name for name in inputs if name in dyn_in)
                    out_names = tuple(outputs.keys())
                    if in_names != self._bound_in_names:
                        n_in = len(in_names)
                        self._bound_in_names = in_names
                        self._bound_in_slots = (ctypes.c_int * max(1, n_in))(
                            *(int(dyn_in[n]["slot"]) for n in in_names)
                        )
                        self._bound_in_ptrs = (ctypes.c_void_p * max(1, n_in))()
                        self._bound_in_bytes = (ctypes.c_size_t * max(1, n_in))()
                        self._bound_in_is_dev = (ctypes.c_int * max(1, n_in))()
                    if out_names != self._bound_out_names:
                        n_out = len(out_names)
                        self._bound_out_names = out_names
                        self._bound_out_slots = (ctypes.c_int * max(1, n_out))(
                            *(int(out_meta[n]["slot"]) for n in out_names)
                        )
                        self._bound_out_ptrs = (ctypes.c_void_p * max(1, n_out))()
                        self._bound_out_bytes = (ctypes.c_size_t * max(1, n_out))()
                        self._bound_out_is_dev = (ctypes.c_int * max(1, n_out))()
                    in_ptrs = self._bound_in_ptrs
                    in_bytes = self._bound_in_bytes
                    in_is_dev = self._bound_in_is_dev
                    for idx, name in enumerate(in_names):
                        ptr, nbytes, is_dev = inputs[name]
                        in_ptrs[idx] = ptr
                        in_bytes[idx] = nbytes
                        in_is_dev[idx] = 1 if is_dev else 0
                    out_ptrs = self._bound_out_ptrs
                    out_bytes = self._bound_out_bytes
                    out_is_dev = self._bound_out_is_dev
                    for idx, name in enumerate(out_names):
                        ptr, nbytes, is_dev = outputs[name]
                        out_ptrs[idx] = ptr
                        out_bytes[idx] = nbytes
                        out_is_dev[idx] = 1 if is_dev else 0
                    rc = self._fn_run_bound(
                        self._ctx,
                        len(in_names),
                        self._bound_in_slots,
                        in_ptrs,
                        in_bytes,
                        in_is_dev,
                        len(out_names),
                        self._bound_out_slots,
                        out_ptrs,
                        out_bytes,
                        out_is_dev,
                        stream_arg,
                        1 if sync else 0,
                    )
                    if rc == -21:
                        for name in in_names:
                            _, nbytes, _ = inputs[name]
                            expected = int(
                                self._fn_slot_bytes(
                                    self._ctx, int(dyn_in[name]["slot"])
                                )
                            )
                            if nbytes != expected:
                                raise ValueError(
                                    f"CUDA input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                                )
                    elif rc == -22:
                        for name in out_names:
                            _, nbytes, _ = outputs[name]
                            expected = int(
                                self._fn_slot_bytes(
                                    self._ctx, int(out_meta[name]["slot"])
                                )
                            )
                            if nbytes != expected:
                                raise ValueError(
                                    f"CUDA output {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                                )
                    if rc != 0:
                        raise RuntimeError(
                            f"Native CUDA bound execution failed (rc={rc})"
                        )
                    return
                for name, (ptr, nbytes, is_dev) in inputs.items():
                    if name not in dyn_in:
                        continue
                    slot = int(dyn_in[name]["slot"])
                    expected = int(self._fn_slot_bytes(self._ctx, slot))
                    if nbytes != expected:
                        raise ValueError(
                            f"CUDA input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                        )
                    rc = self._fn_copy_in(
                        self._ctx,
                        slot,
                        ctypes.c_void_p(ptr),
                        nbytes,
                        1 if is_dev else 0,
                        stream_arg,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"CUDA copy-in failed for input {name!r} (rc={rc})"
                        )
                rc = self._fn_run(self._ctx, stream_arg, 0)
                if rc != 0:
                    raise RuntimeError(f"Native CUDA execution failed (rc={rc})")
                for name, (ptr, nbytes, is_dev) in outputs.items():
                    slot = int(out_meta[name]["slot"])
                    expected = int(self._fn_slot_bytes(self._ctx, slot))
                    if nbytes != expected:
                        raise ValueError(
                            f"CUDA output {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                        )
                    rc = self._fn_copy_out(
                        self._ctx,
                        slot,
                        ctypes.c_void_p(ptr),
                        nbytes,
                        1 if is_dev else 0,
                        stream_arg,
                    )
                    if rc != 0:
                        raise RuntimeError(
                            f"CUDA copy-out failed for output {name!r} (rc={rc})"
                        )
                if sync:
                    rc = self._fn_sync(self._ctx, stream_arg)
                    if rc != 0:
                        raise RuntimeError(
                            f"CUDA synchronize / device execution check failed (rc={rc})"
                        )

    def run(
        self,
        feeds: Mapping[str, typing.Any],
        *,
        sym_extents: Mapping[str, int] | None = None,
    ) -> dict[str, np.ndarray]:
        """Execute natively on NumPy inputs and return NumPy outputs."""
        dyn_in = self.manifest["dynamic_inputs"]
        arrays: dict[str, np.ndarray] = {}
        shapes: dict[str, tuple[int, ...]] = {}
        for name in dyn_in:
            if name not in feeds:
                raise KeyError(f"Missing required runtime input {name!r}")
            expected_shape, expected_dtype = self.input_specs[name]
            raw = np.asarray(feeds[name], dtype=_dtype_to_numpy(expected_dtype))
            if raw.ndim != len(expected_shape):
                raise ValueError(
                    f"Input {name!r} rank mismatch: got {raw.ndim} ({raw.shape}), "
                    f"expected rank {len(expected_shape)}"
                )
            dyn_ax_map = self.dynamic_axes.get(name, {})
            for ax, (got_d, exp_d) in enumerate(
                zip(raw.shape, expected_shape, strict=True)
            ):
                if ax not in dyn_ax_map and got_d != exp_d:
                    raise ValueError(
                        f"Input {name!r} static axis {ax} mismatch: got {got_d}, expected {exp_d}"
                    )
            arr = raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)
            arrays[name] = arr
            shapes[name] = raw.shape
        syms = self.infer_sym_extents(shapes, sym_extents)

        in_ptrs = {
            name: (int(arr.ctypes.data), int(arr.nbytes), False)
            for name, arr in arrays.items()
        }
        out_arrays: dict[str, np.ndarray] = {}
        out_ptrs: dict[str, tuple[int, int, bool]] = {}
        for name, (_, out_dtype) in self.output_specs.items():
            shape = self.output_shape(name, syms)
            arr = np.empty(shape, dtype=_dtype_to_numpy(out_dtype))
            out_arrays[name] = arr
            out_ptrs[name] = (int(arr.ctypes.data), int(arr.nbytes), False)

        self.run_raw_ptrs(in_ptrs, out_ptrs, sym_extents=syms, stream=0, sync=True)
        return out_arrays

    def close(self) -> None:
        with self._lock:
            if self._ctx is not None:
                self._fn_destroy(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def compile_and_load(
    program: Program,
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] = (),
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
    target: str = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    gemm_precision: str = "fp32",
    weight_storage_dtype: str = "float32",
    prefix: str = "gcjit_",
    cache_dir: str | Path | None = None,
    threaded_cpu: bool = False,
) -> CompiledDynamicProgram:
    """Compile a TensorIR ``Program`` to a cached native CPU or CUDA library and load it."""
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"compile_and_load supports 'cpu' or 'cuda', got {backend!r}")

    live_input_names = {
        nd.attrs["name"] for nd in program.live_nodes if nd.op == "input"
    }
    filtered_weights = (
        {k: v for k, v in weight_feeds.items() if k in live_input_names}
        if weight_feeds
        else None
    )
    extra_source = _cuda_extern_c_shim(prefix) if backend == "cuda" else ""
    bundle = compile_dynamic_program(
        program,
        backend=backend,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        weight_feeds=filtered_weights,
        index_target_symbols=index_target_symbols,
        target=target,
        schedule=schedule,
        gemm_precision=gemm_precision,
        weight_storage_dtype=weight_storage_dtype,
        prefix=prefix,
        extra_source=extra_source,
    )

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    ccache = shutil.which("ccache")
    tensor_inc = str(asset_path("src/tensor"))
    math_opt_prov = program.provenance.get("math_optimization")
    math_cache_id = (
        math_opt_prov.get("cache_identity")
        if isinstance(math_opt_prov, Mapping)
        else None
    )

    if backend == "cpu":
        from .cpu_resident_emit import CpuResidentBundle

        cxx = _find_cxx_compiler()
        if cxx is None:
            raise RuntimeError("No C++17 compiler (g++/clang++) found in PATH")
        assert isinstance(bundle, CpuResidentBundle)
        source_text = bundle.cpp_source
        manifest = bundle.manifest
        weights_blob = bundle.weights_blob
        h = hashlib.sha256()
        h.update(b"cpu_v3\0")
        h.update(cxx.encode("utf-8"))
        h.update(b"mt" if threaded_cpu else b"st")
        runtime_hdr = Path(tensor_inc) / "cpu_resident_runtime.hpp"
        if runtime_hdr.is_file():
            h.update(runtime_hdr.read_bytes())
        if isinstance(math_cache_id, str):
            h.update(b"\0math:")
            h.update(math_cache_id.encode("utf-8"))
        h.update(source_text.encode("utf-8"))
        build_key = h.hexdigest()[:24]

        def _cpu_cmd(src: Path, out: Path) -> list[str]:
            cmd: list[str] = []
            if ccache:
                cmd.append(ccache)
            cmd.extend(
                [
                    cxx,
                    "-std=c++17",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-ffp-contract=off",
                    "-I",
                    tensor_inc,
                ]
            )
            if threaded_cpu:
                cmd.extend(
                    ["-DGENERATIVEQC_CPU_RESIDENT_THREADS", "-fopenmp", "-pthread"]
                )
            if os.name == "posix":
                cmd.append("-DGENERATIVEQC_CPU_DYNAMIC_LAPACK")
            cmd.extend([str(src), "-o", str(out)])
            if os.name == "posix":
                cmd.append("-ldl")
            return cmd

        so_path = _atomic_build_shared(
            source_text=source_text,
            suffix=".cpp",
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cpu_cmd,
        )
    else:
        from .cuda_resident_dynamic_emit import CudaResidentDynamicBundle

        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("No nvcc compiler found for native CUDA JIT compilation")
        assert isinstance(bundle, CudaResidentDynamicBundle)
        source_text = bundle.cuda_source
        manifest = bundle.manifest
        weights_blob = bundle.weights_blob
        norm_arch = normalize_cuda_architecture(target)
        arch_flags = _resolve_nvcc_arch_flags(nvcc, norm_arch)
        uses_cusolver = bool(manifest.get("uses_cusolver", False))
        h = hashlib.sha256()
        h.update(b"cuda_v3\0")
        h.update(nvcc.encode("utf-8"))
        h.update(",".join(arch_flags).encode("utf-8"))
        h.update(b"cusolver" if uses_cusolver else b"nocs")
        if isinstance(math_cache_id, str):
            h.update(b"\0math:")
            h.update(math_cache_id.encode("utf-8"))
        h.update(source_text.encode("utf-8"))
        build_key = h.hexdigest()[:24]

        def _cuda_cmd(src: Path, out: Path) -> list[str]:
            cmd: list[str] = [
                nvcc,
                "-std=c++17",
                "-O2",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                *arch_flags,
                "-I",
                tensor_inc,
                str(src),
                "-o",
                str(out),
                "-lcublas",
            ]
            if uses_cusolver:
                cmd.append("-lcusolver")
            cmd.append("-lcudart")
            return cmd

        so_path = _atomic_build_shared(
            source_text=source_text,
            suffix=".cu",
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cuda_cmd,
        )

    lib = _load_cdll(so_path)
    input_specs = {
        nd.attrs["name"]: (tuple(nd.spec.shape), nd.spec.dtype)
        for nd in program.live_nodes
        if nd.op == "input"
    }
    output_specs = {
        name: (tuple(nd.spec.shape), nd.spec.dtype)
        for name, nd in program.outputs.items()
    }
    norm_dyn_axes: dict[str, dict[int, tuple[str, int]]] = {}
    for inp_name, ax_map in (dynamic_axes or {}).items():
        norm_dyn_axes[inp_name] = {
            int(ax): _parse_dynamic_axis_spec(spec) for ax, spec in ax_map.items()
        }
    return CompiledDynamicProgram(
        backend=backend,
        lib=lib,
        so_path=so_path,
        prefix=prefix,
        manifest=manifest,
        weights_blob=weights_blob,
        program_hash=program.logical_hash,
        input_specs=input_specs,
        output_specs=output_specs,
        dynamic_axes=norm_dyn_axes,
        symbol_order=tuple(symbol_order),
    )


__all__ = [
    "CompiledDynamicProgram",
    "compile_and_load",
]
