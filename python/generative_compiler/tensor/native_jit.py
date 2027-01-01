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

import contextlib
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
import threading
import typing
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from generative_compiler.common.cpu_dispatch import (
    detect_cpu_features,
    select_cpu_target,
)
from generative_compiler.common.cpu_target import CPU_TARGETS, cpu_target
from generative_compiler.common.cuda_target import normalize_cuda_architecture
from generative_compiler.common.paths import asset_path

from .cuda_workspace_budget import (
    DEFAULT_MIN_CUT_TIER1_BPU,
    DEFAULT_MIN_CUT_TIER2_BPU,
    DynamicCudaVariantSelector,
    PreparedDynamicCudaState,
    _normalize_bound_extents,
    _validate_budget,
    shape_bucket_hash_tag,
    variant_id_tag,
)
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
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        proc = subprocess.run(
            [nvcc, "--version"], capture_output=True, text=True, check=False, timeout=15
        )
        import re

        m = re.search(r"release\s+(\d+)\.(\d+)", proc.stdout + proc.stderr)
        if m:
            ver = (int(m.group(1)), int(m.group(2)))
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

struct {prefix}JitCopyDesc {{
  void* dst;
  const void* src;
  std::size_t nbytes;
}};

__global__ void {prefix}jit_batch_copy_d2d(
    const {prefix}JitCopyDesc* __restrict__ descs, int n_items) {{
  const int item = static_cast<int>(blockIdx.x);
  if (item >= n_items) return;
  const {prefix}JitCopyDesc d = descs[item];
  const std::size_t nb = d.nbytes;
  const int tid = static_cast<int>(threadIdx.x);
  uint8_t* __restrict__ dst = static_cast<uint8_t*>(d.dst);
  const uint8_t* __restrict__ src = static_cast<const uint8_t*>(d.src);
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {{
    const std::size_t n16 = nb >> 4;
    uint4* dst16 = reinterpret_cast<uint4*>(dst);
    const uint4* src16 = reinterpret_cast<const uint4*>(src);
    for (std::size_t i = static_cast<std::size_t>(tid); i < n16; i += 256) {{
      dst16[i] = src16[i];
    }}
    for (std::size_t i = (n16 << 4) + static_cast<std::size_t>(tid); i < nb; i += 256) {{
      dst[i] = src[i];
    }}
  }} else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {{
    const std::size_t n4 = nb >> 2;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* src4 = reinterpret_cast<const uint32_t*>(src);
    for (std::size_t i = static_cast<std::size_t>(tid); i < n4; i += 256) {{
      dst4[i] = src4[i];
    }}
    for (std::size_t i = (n4 << 2) + static_cast<std::size_t>(tid); i < nb; i += 256) {{
      dst[i] = src[i];
    }}
  }} else {{
    for (std::size_t i = static_cast<std::size_t>(tid); i < nb; i += 256) {{
      dst[i] = src[i];
    }}
  }}
}}

struct {prefix}JitHandle {{
  {prefix}CudaContext* ctx = nullptr;
  cudaStream_t graph_stream = nullptr;
  cudaEvent_t sync_ev_in = nullptr;
  cudaEvent_t sync_ev_out = nullptr;
  bool graph_disabled = false;
  uint64_t variant_id = 0;
  uint64_t shape_bucket_hash = 0;
  uint64_t graph_hits = 0;
  uint64_t graph_captures = 0;

  static constexpr int kMaxFullGraphs = 8;
  static constexpr int kMaxCoreGraphs = 8;

  struct FullGraphEntry {{
    cudaGraphExec_t exec = nullptr;
    uint64_t lru_tick = 0;
    const void* dyn_arena = nullptr;
    uint64_t dyn_ver = 0;
    uint64_t variant_id = 0;
    uint64_t shape_bucket_hash = 0;
    std::int64_t syms[{prefix}kNumSyms > 0 ? {prefix}kNumSyms : 1] = {{}};
    std::vector<int> in_slots;
    std::vector<const void*> in_ptrs;
    std::vector<std::size_t> in_bytes;
    std::vector<int> out_slots;
    std::vector<void*> out_ptrs;
    std::vector<std::size_t> out_bytes;
    {prefix}JitCopyDesc* d_in_descs = nullptr;
    {prefix}JitCopyDesc* d_out_descs = nullptr;
  }};
  struct CoreGraphEntry {{
    cudaGraphExec_t exec = nullptr;
    uint64_t lru_tick = 0;
    const void* dyn_arena = nullptr;
    uint64_t dyn_ver = 0;
    uint64_t variant_id = 0;
    uint64_t shape_bucket_hash = 0;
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
      if (full_graphs[k].d_in_descs) {{
        cudaFree(full_graphs[k].d_in_descs);
        full_graphs[k].d_in_descs = nullptr;
      }}
      if (full_graphs[k].d_out_descs) {{
        cudaFree(full_graphs[k].d_out_descs);
        full_graphs[k].d_out_descs = nullptr;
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

int {prefix}jit_prepare_budgeted(
    void* ptr,
    const std::int64_t* sym_extents,
    int n_syms,
    std::size_t max_workspace_bytes,
    int enforce_budget,
    std::uint64_t variant_id,
    std::uint64_t shape_bucket_hash) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  const void* prev_arena = h->ctx->dynamic_arena;
  std::int64_t dummy = 0;
  const std::int64_t* syms =
      (sym_extents != nullptr) ? sym_extents : ((n_syms == 0) ? &dummy : nullptr);
  int rc = {prefix}cuda_prepare(
      h->ctx, syms, n_syms, max_workspace_bytes, enforce_budget != 0);
  if (rc == 0) {{
    h->variant_id = variant_id;
    h->shape_bucket_hash = shape_bucket_hash;
  }}
  // Preserve valid cached graphs on pre-mutation rejections (-1, -2, -5, -6)
  // whenever dynamic_arena remained untouched.
  if ((rc != 0 && rc != -1 && rc != -2 && rc != -5 && rc != -6) ||
      h->ctx->dynamic_arena != prev_arena) {{
    h->invalidate_graphs();
  }}
  return rc;
}}

void {prefix}jit_release_workspace(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return;
  h->invalidate_graphs();
  if (h->ctx->dynamic_arena) {{
    cudaFree(h->ctx->dynamic_arena);
    h->ctx->dynamic_arena = nullptr;
  }}
  h->ctx->dynamic_capacity = 0;
  h->ctx->dynamic_workspace_bytes = 0;
  h->ctx->prepared = false;
  h->ctx->dyn_offsets_synced = false;
  h->ctx->chunk_prepared_extent = -1;
  h->ctx->host_chunk_offsets.clear();
}}

std::size_t {prefix}jit_dynamic_workspace_bytes(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? h->ctx->dynamic_workspace_bytes : 0;
}}

std::size_t {prefix}jit_dynamic_capacity(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? h->ctx->dynamic_capacity : 0;
}}

std::uint64_t {prefix}jit_graph_cache_hits(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return h ? h->graph_hits : 0;
}}

std::uint64_t {prefix}jit_graph_cache_captures(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return h ? h->graph_captures : 0;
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
            ge.variant_id == h->variant_id &&
            ge.shape_bucket_hash == h->shape_bucket_hash &&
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
        ++h->graph_hits;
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
      if (h->full_graphs[slot].d_in_descs) {{
        cudaFree(h->full_graphs[slot].d_in_descs);
        h->full_graphs[slot].d_in_descs = nullptr;
      }}
      if (h->full_graphs[slot].d_out_descs) {{
        cudaFree(h->full_graphs[slot].d_out_descs);
        h->full_graphs[slot].d_out_descs = nullptr;
      }}
      // Batch small (<= 256 KiB) device-to-device parameter/gradient copies into
      // one single-launch kernel node per direction instead of 100+ Memcpy nodes.
      constexpr std::size_t kBatchCopyMaxBytes = 262144ULL;
      std::vector<{prefix}JitCopyDesc> small_in, small_out;
      std::vector<int> large_in_idx, large_out_idx;
      bool desc_ok = true;
      for (int i = 0; i < n_in; ++i) {{
        const std::size_t nb = in_bytes[i];
        if (nb == 0) continue;
        void* dst = {prefix}cuda_slot_ptr(ctx, in_slots[i]);
        if (!dst || !in_ptrs[i]) {{ desc_ok = false; break; }}
        if (nb <= kBatchCopyMaxBytes) small_in.push_back({{dst, in_ptrs[i], nb}});
        else large_in_idx.push_back(i);
      }}
      for (int i = 0; i < n_out && desc_ok; ++i) {{
        const std::size_t nb = out_bytes[i];
        if (nb == 0) continue;
        void* src = {prefix}cuda_slot_ptr(ctx, out_slots[i]);
        if (!src || !out_ptrs[i]) {{ desc_ok = false; break; }}
        if (nb <= kBatchCopyMaxBytes) small_out.push_back({{out_ptrs[i], src, nb}});
        else large_out_idx.push_back(i);
      }}
      {prefix}JitCopyDesc* cap_d_in = nullptr;
      {prefix}JitCopyDesc* cap_d_out = nullptr;
      if (desc_ok && small_in.size() >= 4) {{
        const std::size_t db = small_in.size() * sizeof({prefix}JitCopyDesc);
        if (cudaMalloc(&cap_d_in, db) == cudaSuccess) {{
          if (cudaMemcpy(cap_d_in, small_in.data(), db, cudaMemcpyHostToDevice) != cudaSuccess) {{
            cudaFree(cap_d_in);
            cap_d_in = nullptr;
          }}
        }}
      }}
      if (desc_ok && small_out.size() >= 4) {{
        const std::size_t db = small_out.size() * sizeof({prefix}JitCopyDesc);
        if (cudaMalloc(&cap_d_out, db) == cudaSuccess) {{
          if (cudaMemcpy(cap_d_out, small_out.data(), db, cudaMemcpyHostToDevice) != cudaSuccess) {{
            cudaFree(cap_d_out);
            cap_d_out = nullptr;
          }}
        }}
      }}
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(run_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {{
        int rc_cap = 0;
        if (cap_d_in != nullptr) {{
          {prefix}jit_batch_copy_d2d<<<static_cast<unsigned int>(small_in.size()), 256, 0, run_stream>>>(
              cap_d_in, static_cast<int>(small_in.size()));
          for (int idx_l : large_in_idx) {{
            void* dst = {prefix}cuda_slot_ptr(ctx, in_slots[idx_l]);
            if (cudaMemcpyAsync(dst, in_ptrs[idx_l], in_bytes[idx_l], cudaMemcpyDeviceToDevice, run_stream) != cudaSuccess) {{
              rc_cap = -12;
              break;
            }}
          }}
        }} else {{
          rc_cap = {prefix}copy_in_batch(ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, run_stream);
        }}
        if (rc_cap == 0) rc_cap = {prefix}cuda_eval(ctx, run_stream, true, true);
        if (rc_cap == 0) {{
          if (cap_d_out != nullptr) {{
            {prefix}jit_batch_copy_d2d<<<static_cast<unsigned int>(small_out.size()), 256, 0, run_stream>>>(
                cap_d_out, static_cast<int>(small_out.size()));
            for (int idx_l : large_out_idx) {{
              void* src = {prefix}cuda_slot_ptr(ctx, out_slots[idx_l]);
              if (cudaMemcpyAsync(out_ptrs[idx_l], src, out_bytes[idx_l], cudaMemcpyDeviceToDevice, run_stream) != cudaSuccess) {{
                rc_cap = -14;
                break;
              }}
            }}
          }} else {{
            rc_cap = {prefix}copy_out_batch(ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, run_stream);
          }}
        }}
        if (cudaStreamEndCapture(run_stream, &graph) == cudaSuccess && graph != nullptr && rc_cap == 0) {{
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {{
            auto& ge = h->full_graphs[slot];
            ge.exec = exec;
            ge.d_in_descs = cap_d_in;
            ge.d_out_descs = cap_d_out;
            cap_d_in = nullptr;
            cap_d_out = nullptr;
            ge.lru_tick = ++h->lru_clock;
            ge.dyn_arena = ctx->dynamic_arena;
            ge.dyn_ver = ctx->dyn_offsets_ver;
            ge.variant_id = h->variant_id;
            ge.shape_bucket_hash = h->shape_bucket_hash;
            ++h->graph_captures;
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
      if (cap_d_in) cudaFree(cap_d_in);
      if (cap_d_out) cudaFree(cap_d_out);
    }}

    int rc = {prefix}copy_in_batch(ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, run_stream);
    if (rc != 0) return rc;
    int core_hit = -1;
    for (int k = 0; k < {prefix}JitHandle::kMaxCoreGraphs; ++k) {{
      const auto& ge = h->core_graphs[k];
      if (ge.exec != nullptr &&
          ge.dyn_arena == ctx->dynamic_arena &&
          ge.dyn_ver == ctx->dyn_offsets_ver &&
          ge.variant_id == h->variant_id &&
          ge.shape_bucket_hash == h->shape_bucket_hash &&
          {prefix}syms_match(ctx, ge.syms)) {{
        core_hit = k;
        break;
      }}
    }}
    bool ran_core = false;
    if (core_hit >= 0) {{
      h->core_graphs[core_hit].lru_tick = ++h->lru_clock;
      ++h->graph_hits;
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
            ge.variant_id = h->variant_id;
            ge.shape_bucket_hash = h->shape_bucket_hash;
            ++h->graph_captures;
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


_NUMPY_DTYPES: dict[str, np.dtype[typing.Any]] = {
    "float32": np.dtype(np.float32),
    "float64": np.dtype(np.float64),
    "int64": np.dtype(np.int64),
    "bool": np.dtype(np.bool_),
    "complex64": np.dtype(np.complex64),
    "complex128": np.dtype(np.complex128),
}


def _dtype_to_numpy(dtype: str) -> np.dtype[typing.Any]:
    if dtype not in _NUMPY_DTYPES:
        raise ValueError(f"Unsupported native JIT dtype: {dtype!r}")
    return _NUMPY_DTYPES[dtype]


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


class _CudaVariantRuntime:
    """Lazy-initialized native CUDA runtime handle for a single compiled variant."""

    def __init__(
        self,
        *,
        name: str,
        lib: ctypes.CDLL,
        so_path: Path,
        prefix: str,
        manifest: dict[str, typing.Any],
        weights_blob: bytes,
        symbol_order: tuple[str, ...],
    ) -> None:
        self.name = name
        self._lib = lib
        self.so_path = so_path
        self.prefix = prefix
        self.manifest = manifest
        self._weights_blob = weights_blob
        self.symbol_order = symbol_order
        self._ctx: int | None = None
        self._last_syms: tuple[int, ...] | None = None
        self._last_budget_cap: int | None = None
        self._last_bucket_hash: int = 0
        self._bind_symbols()

    def _bind_symbols(self) -> None:
        p = self.prefix
        lib = self._lib
        with _MEM_CACHE_LOCK:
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
            self._fn_prepare_budgeted = getattr(lib, f"{p}jit_prepare_budgeted", None)
            if self._fn_prepare_budgeted is not None:
                self._fn_prepare_budgeted.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                ]
                self._fn_prepare_budgeted.restype = ctypes.c_int
            self._fn_release_workspace = getattr(lib, f"{p}jit_release_workspace", None)
            if self._fn_release_workspace is not None:
                self._fn_release_workspace.argtypes = [ctypes.c_void_p]
                self._fn_release_workspace.restype = None
            self._fn_workspace_bytes = getattr(
                lib, f"{p}jit_dynamic_workspace_bytes", None
            )
            if self._fn_workspace_bytes is not None:
                self._fn_workspace_bytes.argtypes = [ctypes.c_void_p]
                self._fn_workspace_bytes.restype = ctypes.c_size_t
            self._fn_capacity_bytes = getattr(lib, f"{p}jit_dynamic_capacity", None)
            if self._fn_capacity_bytes is not None:
                self._fn_capacity_bytes.argtypes = [ctypes.c_void_p]
                self._fn_capacity_bytes.restype = ctypes.c_size_t
            self._fn_graph_hits = getattr(lib, f"{p}jit_graph_cache_hits", None)
            if self._fn_graph_hits is not None:
                self._fn_graph_hits.argtypes = [ctypes.c_void_p]
                self._fn_graph_hits.restype = ctypes.c_uint64
            self._fn_graph_captures = getattr(lib, f"{p}jit_graph_cache_captures", None)
            if self._fn_graph_captures is not None:
                self._fn_graph_captures.argtypes = [ctypes.c_void_p]
                self._fn_graph_captures.restype = ctypes.c_uint64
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

    def ensure_initialized(self) -> None:
        if self._ctx is not None:
            return
        ctx = self._fn_create()
        if not ctx:
            raise RuntimeError(
                f"Failed to create native cuda context for variant {self.name!r}"
            )
        self._ctx = int(ctx)
        if self._weights_blob:
            buf = (ctypes.c_ubyte * len(self._weights_blob)).from_buffer_copy(
                self._weights_blob
            )
            rc = self._fn_load_weights(self._ctx, buf, len(self._weights_blob))
            if rc != 0:
                self.close()
                raise RuntimeError(
                    f"Failed to load weights into native cuda variant {self.name!r} (rc={rc})"
                )
        else:
            rc = self._fn_load_weights(self._ctx, None, 0)
            if rc != 0:
                self.close()
                raise RuntimeError(
                    f"Failed to initialize empty weights on cuda variant {self.name!r} (rc={rc})"
                )

    def release_workspace(self) -> None:
        """Free this variant's dynamic workspace arena and invalidate its cached graphs."""
        if self._ctx is not None and self._fn_release_workspace is not None:
            self._fn_release_workspace(self._ctx)
        self._last_syms = None
        self._last_budget_cap = None
        self._last_bucket_hash = 0

    def prepare(
        self,
        sym_values: tuple[int, ...],
        *,
        max_workspace_bytes: int | None = None,
        variant_tag: int = 0,
        bucket_hash: int = 0,
    ) -> tuple[int, int]:
        self.ensure_initialized()
        assert self._ctx is not None
        enforce = max_workspace_bytes is not None
        budget_val = 0 if max_workspace_bytes is None else int(max_workspace_bytes)
        need_call = (
            self._last_syms != sym_values
            or self._last_bucket_hash != bucket_hash
            or (enforce and self.actual_capacity_bytes > budget_val)
            or (enforce and self._last_budget_cap is None)
        )
        if need_call:
            prev_syms = self._last_syms
            prev_cap = self._last_budget_cap
            prev_bucket = self._last_bucket_hash
            if sym_values:
                arr64 = (ctypes.c_int64 * len(sym_values))(*sym_values)
                arg_ptr = arr64
            else:
                dummy64 = ctypes.c_int64(0)
                arg_ptr = ctypes.byref(dummy64)
            if self._fn_prepare_budgeted is not None:
                rc = self._fn_prepare_budgeted(
                    self._ctx,
                    arg_ptr,
                    len(sym_values),
                    budget_val,
                    1 if enforce else 0,
                    int(variant_tag),
                    int(bucket_hash),
                )
            else:
                rc = self._fn_prepare(self._ctx, arg_ptr, len(sym_values))
            if rc != 0:
                # Preserve prior cached prepare metadata on pure pre-mutation rejections;
                # clear on allocation/upload errors that invalidated the native arena.
                if rc in (-1, -2, -5, -6):
                    self._last_syms = prev_syms
                    self._last_budget_cap = prev_cap
                    self._last_bucket_hash = prev_bucket
                else:
                    self._last_syms = None
                    self._last_budget_cap = None
                    self._last_bucket_hash = 0
                raise RuntimeError(
                    f"Native cuda prepare failed for variant {self.name!r}, "
                    f"symbols {sym_values} (rc={rc})"
                )
            self._last_syms = sym_values
            self._last_budget_cap = max_workspace_bytes
            self._last_bucket_hash = int(bucket_hash)
        return self.actual_workspace_bytes, self.actual_capacity_bytes

    @property
    def actual_workspace_bytes(self) -> int:
        if self._ctx is None or self._fn_workspace_bytes is None:
            return 0
        return int(self._fn_workspace_bytes(self._ctx))

    @property
    def actual_capacity_bytes(self) -> int:
        if self._ctx is None or self._fn_capacity_bytes is None:
            return 0
        return int(self._fn_capacity_bytes(self._ctx))

    def graph_cache_stats(self) -> dict[str, int]:
        if self._ctx is None:
            return {"hits": 0, "captures": 0}
        hits = (
            int(self._fn_graph_hits(self._ctx))
            if self._fn_graph_hits is not None
            else 0
        )
        caps = (
            int(self._fn_graph_captures(self._ctx))
            if self._fn_graph_captures is not None
            else 0
        )
        return {"hits": hits, "captures": caps}

    def run_raw_ptrs(
        self,
        inputs: Mapping[str, tuple[int, int, bool]],
        outputs: Mapping[str, tuple[int, int, bool]],
        *,
        stream: int = 0,
        sync: bool = True,
    ) -> None:
        if self._ctx is None:
            raise RuntimeError(f"CUDA variant runtime {self.name!r} is not initialized")
        dyn_in = self.manifest["dynamic_inputs"]
        out_meta = self.manifest["outputs"]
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
            for idx, name in enumerate(in_names):
                ptr, nbytes, is_dev = inputs[name]
                self._bound_in_ptrs[idx] = ptr
                self._bound_in_bytes[idx] = nbytes
                self._bound_in_is_dev[idx] = 1 if is_dev else 0
            for idx, name in enumerate(out_names):
                ptr, nbytes, is_dev = outputs[name]
                self._bound_out_ptrs[idx] = ptr
                self._bound_out_bytes[idx] = nbytes
                self._bound_out_is_dev[idx] = 1 if is_dev else 0
            rc = self._fn_run_bound(
                self._ctx,
                len(in_names),
                self._bound_in_slots,
                self._bound_in_ptrs,
                self._bound_in_bytes,
                self._bound_in_is_dev,
                len(out_names),
                self._bound_out_slots,
                self._bound_out_ptrs,
                self._bound_out_bytes,
                self._bound_out_is_dev,
                stream_arg,
                1 if sync else 0,
            )
            if rc == -21:
                for name in in_names:
                    _, nbytes, _ = inputs[name]
                    expected = int(
                        self._fn_slot_bytes(self._ctx, int(dyn_in[name]["slot"]))
                    )
                    if nbytes != expected:
                        raise ValueError(
                            f"CUDA input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                        )
            elif rc == -22:
                for name in out_names:
                    _, nbytes, _ = outputs[name]
                    expected = int(
                        self._fn_slot_bytes(self._ctx, int(out_meta[name]["slot"]))
                    )
                    if nbytes != expected:
                        raise ValueError(
                            f"CUDA output {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                        )
            if rc != 0:
                raise RuntimeError(f"Native CUDA bound execution failed (rc={rc})")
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
                raise RuntimeError(f"CUDA copy-in failed for input {name!r} (rc={rc})")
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

    def close(self) -> None:
        if self._ctx is not None:
            self._fn_destroy(self._ctx)
            self._ctx = None
            self._last_syms = None


class CompiledDynamicProgram:
    """Live native CPU or CUDA handle backed by a compiled TensorIR shared library.

    Supports both NumPy dict execution (:meth:`run`) and zero-copy raw-pointer
    execution (:meth:`run_raw_ptrs`) for direct PyTorch / JAX / DLPack interop.
    When compiled with ``workspace_budget_remat=True`` on CUDA, manages up to
    two deduplicated variants (``"baseline"`` and ``"min_cut"``) and selects
    the feasible variant at preparation time using bound extents and explicit
    workspace budgets without querying CUDA free memory or recompiling.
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
        variant_runtimes: Mapping[str, _CudaVariantRuntime] | None = None,
        deduplicated: bool = True,
        dedup_reason: str | None = None,
        default_workspace_budget_bytes: int | None = None,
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
        self._closed = False
        self._variant_runtimes: dict[str, _CudaVariantRuntime] | None = (
            dict(variant_runtimes) if variant_runtimes is not None else None
        )
        self.deduplicated = bool(deduplicated)
        self.dedup_reason = dedup_reason
        self.default_workspace_budget_bytes = default_workspace_budget_bytes
        self._selector: DynamicCudaVariantSelector | None = None

        dyn_in_manifest = manifest.get("dynamic_inputs", {})
        out_manifest = manifest.get("outputs", {})
        sym_to_idx = {sym: idx for idx, sym in enumerate(self.symbol_order)}
        if backend == "cpu" and self._variant_runtimes is None:
            self._dyn_in_plan: tuple[
                tuple[
                    str,
                    int,
                    tuple[int, ...],
                    np.dtype[typing.Any],
                    tuple[tuple[int, int], ...],
                    tuple[tuple[int, int, str, int], ...],
                    int,
                ],
                ...,
            ] = tuple(
                (
                    name,
                    int(dyn_in_manifest[name]["slot"]),
                    input_specs[name][0],
                    _dtype_to_numpy(input_specs[name][1]),
                    tuple(
                        (ax, exp_d)
                        for ax, exp_d in enumerate(input_specs[name][0])
                        if ax not in self.dynamic_axes.get(name, {})
                    ),
                    tuple(
                        (ax, sym_to_idx[sym], sym, factor)
                        for ax, (sym, factor) in self.dynamic_axes.get(name, {}).items()
                    ),
                    len(input_specs[name][0]),
                )
                for name in dyn_in_manifest
                if name in input_specs
            )
            self._out_plan: tuple[tuple[str, int, np.dtype[typing.Any]], ...] = tuple(
                (
                    name,
                    int(out_manifest[name]["slot"]),
                    _dtype_to_numpy(output_specs[name][1]),
                )
                for name in output_specs
                if name in out_manifest
            )
        else:
            self._dyn_in_plan = ()
            self._out_plan = ()
        self._cached_out_shapes: (
            tuple[tuple[int, ...], tuple[tuple[int, ...], ...]] | None
        ) = None
        # Cached per-symbol NumPy views over resident native CPU slot buffers.
        # Cleared before every prepare() reallocation and before close().
        self._cpu_slot_cache: (
            tuple[
                tuple[tuple[str, int, np.ndarray | None], ...],
                tuple[
                    tuple[
                        str,
                        int,
                        tuple[int, ...],
                        np.dtype[typing.Any],
                        np.ndarray | None,
                    ],
                    ...,
                ],
            ]
            | None
        ) = None
        self._cpu_slot_cache_syms: tuple[int, ...] | None = None
        # Preallocated ctypes argument buffers for zero-copy CPU model_run_bound().
        n_cpu_in = max(1, len(self._dyn_in_plan))
        n_cpu_out = max(1, len(self._out_plan))
        self._cpu_plan_in_slots = (ctypes.c_size_t * n_cpu_in)(
            *(entry[1] for entry in self._dyn_in_plan)
        )
        self._cpu_plan_in_ptrs = (ctypes.c_void_p * n_cpu_in)()
        self._cpu_plan_in_bytes = (ctypes.c_size_t * n_cpu_in)()
        self._cpu_plan_out_slots = (ctypes.c_size_t * n_cpu_out)(
            *(entry[1] for entry in self._out_plan)
        )
        self._cpu_plan_out_ptrs = (ctypes.c_void_p * n_cpu_out)()
        self._cpu_plan_out_bytes = (ctypes.c_size_t * n_cpu_out)()
        self._cpu_raw_in_names: tuple[str, ...] = ()
        self._cpu_raw_in_slots: typing.Any = None
        self._cpu_raw_in_ptrs: typing.Any = None
        self._cpu_raw_in_bytes: typing.Any = None
        self._cpu_raw_out_names: tuple[str, ...] = ()
        self._cpu_raw_out_slots: typing.Any = None
        self._cpu_raw_out_ptrs: typing.Any = None
        self._cpu_raw_out_bytes: typing.Any = None

        if self._variant_runtimes is not None:
            self.variants_available: tuple[str, ...] = tuple(
                self._variant_runtimes.keys()
            )
            self._selector = DynamicCudaVariantSelector(
                {k: rt.manifest for k, rt in self._variant_runtimes.items()},
                deduplicated=self.deduplicated,
                default_workspace_budget_bytes=default_workspace_budget_bytes,
            )
            if not self.symbol_order:
                self.prepare(())
        else:
            self.variants_available = ("baseline",)
            if backend == "cuda" and "workspace_layout" in manifest:
                self._selector = DynamicCudaVariantSelector(
                    {"baseline": manifest},
                    deduplicated=True,
                    default_workspace_budget_bytes=default_workspace_budget_bytes,
                )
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
                self._fn_run_bound = getattr(lib, f"{p}model_run_bound", None)
                if self._fn_run_bound is not None:
                    self._fn_run_bound.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_size_t,
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.c_size_t,
                        ctypes.POINTER(ctypes.c_size_t),
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(ctypes.c_size_t),
                    ]
                    self._fn_run_bound.restype = ctypes.c_int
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
                self._fn_prepare_budgeted = getattr(
                    lib, f"{p}jit_prepare_budgeted", None
                )
                if self._fn_prepare_budgeted is not None:
                    self._fn_prepare_budgeted.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_size_t,
                        ctypes.c_int,
                        ctypes.c_uint64,
                        ctypes.c_uint64,
                    ]
                    self._fn_prepare_budgeted.restype = ctypes.c_int
                self._fn_release_workspace = getattr(
                    lib, f"{p}jit_release_workspace", None
                )
                if self._fn_release_workspace is not None:
                    self._fn_release_workspace.argtypes = [ctypes.c_void_p]
                    self._fn_release_workspace.restype = None
                self._fn_workspace_bytes = getattr(
                    lib, f"{p}jit_dynamic_workspace_bytes", None
                )
                if self._fn_workspace_bytes is not None:
                    self._fn_workspace_bytes.argtypes = [ctypes.c_void_p]
                    self._fn_workspace_bytes.restype = ctypes.c_size_t
                self._fn_capacity_bytes = getattr(lib, f"{p}jit_dynamic_capacity", None)
                if self._fn_capacity_bytes is not None:
                    self._fn_capacity_bytes.argtypes = [ctypes.c_void_p]
                    self._fn_capacity_bytes.restype = ctypes.c_size_t
                self._fn_graph_hits = getattr(lib, f"{p}jit_graph_cache_hits", None)
                if self._fn_graph_hits is not None:
                    self._fn_graph_hits.argtypes = [ctypes.c_void_p]
                    self._fn_graph_hits.restype = ctypes.c_uint64
                self._fn_graph_captures = getattr(
                    lib, f"{p}jit_graph_cache_captures", None
                )
                if self._fn_graph_captures is not None:
                    self._fn_graph_captures.argtypes = [ctypes.c_void_p]
                    self._fn_graph_captures.restype = ctypes.c_uint64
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

    @property
    def prepared_state(self) -> PreparedDynamicCudaState | None:
        return None if self._selector is None else self._selector.prepared_state

    @property
    def last_execution_diagnostics(self) -> PreparedDynamicCudaState | None:
        return self.prepared_state

    @property
    def selected_variant(self) -> str:
        st = self.prepared_state
        return "baseline" if st is None else st.selected_variant

    @property
    def cuda_graph_cache_key(self) -> tuple[typing.Any, ...] | None:
        st = self.prepared_state
        return None if st is None else st.graph_cache_key

    @property
    def actual_workspace_bytes(self) -> int:
        if self._variant_runtimes is not None:
            rt = self._variant_runtimes.get(self.selected_variant)
            return 0 if rt is None else rt.actual_workspace_bytes
        fn = getattr(self, "_fn_workspace_bytes", None)
        if self.backend == "cuda" and self._ctx is not None and fn is not None:
            return int(fn(self._ctx))
        return 0

    @property
    def actual_capacity_bytes(self) -> int:
        if self._variant_runtimes is not None:
            rt = self._variant_runtimes.get(self.selected_variant)
            return 0 if rt is None else rt.actual_capacity_bytes
        fn = getattr(self, "_fn_capacity_bytes", None)
        if self.backend == "cuda" and self._ctx is not None and fn is not None:
            return int(fn(self._ctx))
        return 0

    @property
    def total_live_capacity_bytes(self) -> int:
        """Total live device dynamic workspace capacity across all compiled variants."""
        if self._variant_runtimes is not None:
            return sum(
                rt.actual_capacity_bytes for rt in self._variant_runtimes.values()
            )
        return self.actual_capacity_bytes

    def graph_cache_stats(self, variant: str | None = None) -> dict[str, int]:
        """Return ``{"hits": ..., "captures": ...}`` for a CUDA variant's graph cache."""
        if self.backend != "cuda":
            return {"hits": 0, "captures": 0}
        if self._variant_runtimes is not None:
            target_v = self.selected_variant if variant is None else variant
            rt = self._variant_runtimes.get(target_v)
            return {"hits": 0, "captures": 0} if rt is None else rt.graph_cache_stats()
        if self._ctx is None:
            return {"hits": 0, "captures": 0}
        fn_hits = getattr(self, "_fn_graph_hits", None)
        fn_caps = getattr(self, "_fn_graph_captures", None)
        hits = int(fn_hits(self._ctx)) if fn_hits is not None else 0
        caps = int(fn_caps(self._ctx)) if fn_caps is not None else 0
        return {"hits": hits, "captures": caps}

    def prepare(
        self,
        sym_extents: Mapping[str, int] | Sequence[int],
        *,
        workspace_budget_bytes: int | None = None,
        prefer_baseline: bool = False,
    ) -> PreparedDynamicCudaState | None:
        """Bind dynamic extents and select the feasible CUDA variant before launch.

        Raises :class:`WorkspaceBudgetExceededError` before touching any GPU
        kernel if no compiled variant fits ``workspace_budget_bytes``.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("CompiledDynamicProgram has been closed")
            norm_ext = _normalize_bound_extents(self.symbol_order, sym_extents)
            sym_values = tuple(norm_ext[s] for s in self.symbol_order)
            validated_budget = _validate_budget(workspace_budget_bytes)
            self._ensure_prepared(
                sym_values,
                workspace_budget_bytes=validated_budget,
                prefer_baseline=prefer_baseline,
            )
            return self.prepared_state

    def _ensure_prepared(
        self,
        sym_values: tuple[int, ...],
        *,
        workspace_budget_bytes: int | None = None,
        prefer_baseline: bool = False,
    ) -> None:
        if (
            self._variant_runtimes is None
            and self._selector is None
            and workspace_budget_bytes is None
            and self._last_syms == sym_values
            and all(type(v) is int for v in sym_values)
        ):
            return
        norm_ext = _normalize_bound_extents(self.symbol_order, sym_values)
        sym_values = tuple(norm_ext[s] for s in self.symbol_order)
        validated_budget = _validate_budget(workspace_budget_bytes)
        if self._variant_runtimes is not None:
            assert self._selector is not None
            prev_state = self._selector.prepared_state
            state, needs_prepare = self._selector.plan_prepare(
                sym_values,
                workspace_budget_bytes=validated_budget,
                prefer_baseline=prefer_baseline,
            )
            rt = self._variant_runtimes[state.selected_variant]
            enforce_budget = state.workspace_budget_bytes is not None
            inactive_live = [
                other_rt
                for v_name, other_rt in self._variant_runtimes.items()
                if v_name != state.selected_variant
                and other_rt.actual_capacity_bytes > 0
            ]
            # Release inactive variants' dynamic arenas before allocating the new
            # active variant whenever an explicit budget is active (or combined
            # live capacity would exceed the budget) so total live device workspace
            # across all variants stays within workspace_budget_bytes.
            released_prev_active = False
            if enforce_budget and inactive_live:
                for other_rt in inactive_live:
                    if (
                        prev_state is not None
                        and other_rt.name == prev_state.selected_variant
                    ):
                        released_prev_active = True
                    other_rt.release_workspace()
            need_rt = (
                needs_prepare
                or rt._ctx is None
                or rt._last_syms != sym_values
                or (
                    enforce_budget
                    and state.workspace_budget_bytes is not None
                    and rt.actual_capacity_bytes > state.workspace_budget_bytes
                )
            )
            if need_rt:
                try:
                    actual_ws, actual_cap = rt.prepare(
                        sym_values,
                        max_workspace_bytes=state.workspace_budget_bytes,
                        variant_tag=variant_id_tag(state.selected_variant),
                        bucket_hash=shape_bucket_hash_tag(state.shape_bucket),
                    )
                except Exception:
                    # If the previously prepared variant's arena was released or
                    # invalidated by an allocation failure, clear prepared_state;
                    # otherwise preserve the untouched prior valid state.
                    if released_prev_active or (
                        prev_state is not None
                        and prev_state.selected_variant == rt.name
                        and rt._last_syms is None
                    ):
                        self._selector.clear_prepared_state()
                    raise
                self._selector.commit_prepare(
                    state,
                    from_cache=not needs_prepare,
                    actual_workspace_bytes=actual_ws,
                    actual_capacity_bytes=actual_cap,
                )
            else:
                self._selector.commit_prepare(
                    state,
                    from_cache=not needs_prepare,
                    actual_workspace_bytes=rt.actual_workspace_bytes,
                    actual_capacity_bytes=rt.actual_capacity_bytes,
                )
            return

        eff_budget = (
            self.default_workspace_budget_bytes
            if validated_budget is None
            else validated_budget
        )
        if self.backend == "cuda" and self._selector is not None:
            prev_syms = self._last_syms
            state, needs_prepare = self._selector.plan_prepare(
                sym_values,
                workspace_budget_bytes=eff_budget,
                prefer_baseline=prefer_baseline,
            )
            enforce_budget = state.workspace_budget_bytes is not None
            need_native = (
                needs_prepare
                or self._last_syms != sym_values
                or (
                    enforce_budget
                    and state.workspace_budget_bytes is not None
                    and self.actual_capacity_bytes > state.workspace_budget_bytes
                )
            )
            if not need_native:
                self._selector.commit_prepare(
                    state,
                    from_cache=True,
                    actual_workspace_bytes=self.actual_workspace_bytes,
                    actual_capacity_bytes=self.actual_capacity_bytes,
                )
                return
            max_ws = (
                0
                if state.workspace_budget_bytes is None
                else int(state.workspace_budget_bytes)
            )
            if sym_values:
                arr64 = (ctypes.c_int64 * len(sym_values))(*sym_values)
                arg_ptr = arr64
            else:
                dummy64 = ctypes.c_int64(0)
                arg_ptr = ctypes.byref(dummy64)
            fn_prep_budget = getattr(self, "_fn_prepare_budgeted", None)
            if fn_prep_budget is not None:
                rc = fn_prep_budget(
                    self._ctx,
                    arg_ptr,
                    len(sym_values),
                    max_ws,
                    1 if enforce_budget else 0,
                    variant_id_tag(state.selected_variant),
                    shape_bucket_hash_tag(state.shape_bucket),
                )
            else:
                rc = self._fn_prepare(self._ctx, arg_ptr, len(sym_values))
            if rc != 0:
                if rc in (-1, -2, -5, -6):
                    self._last_syms = prev_syms
                else:
                    self._last_syms = None
                    self._selector.clear_prepared_state()
                raise RuntimeError(
                    f"Native {self.backend} prepare failed for symbols {sym_values} (rc={rc})"
                )
            self._last_syms = sym_values
            self._selector.commit_prepare(
                state,
                from_cache=not needs_prepare,
                actual_workspace_bytes=self.actual_workspace_bytes,
                actual_capacity_bytes=self.actual_capacity_bytes,
            )
            return

        if self._last_syms == sym_values:
            return
        # Invalidate cached symbols before calling prepare so an OOM failure
        # cannot leave stale _last_syms after native arena deallocation.
        self._last_syms = None
        self._cpu_slot_cache = None
        self._cpu_slot_cache_syms = None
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
                    dims.append(int(typing.cast("typing.Any", entry)))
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
        workspace_budget_bytes: int | None = None,
        prefer_baseline: bool = False,
    ) -> None:
        """Execute natively using raw ``(data_ptr, nbytes, is_device_ptr)`` tuples."""
        with self._lock:
            if self._closed or (self._variant_runtimes is None and self._ctx is None):
                raise RuntimeError("CompiledDynamicProgram has been closed")
            self._ensure_prepared(
                sym_extents,
                workspace_budget_bytes=workspace_budget_bytes,
                prefer_baseline=prefer_baseline,
            )
            if self._variant_runtimes is not None:
                rt = self._variant_runtimes[self.selected_variant]
                rt.run_raw_ptrs(inputs, outputs, stream=stream, sync=sync)
                return
            dyn_in = self.manifest["dynamic_inputs"]
            out_meta = self.manifest["outputs"]

            if self.backend == "cpu":
                if self._fn_run_bound is not None:
                    for name, (_ptr, _nbytes, is_dev) in inputs.items():
                        if is_dev:
                            raise ValueError(
                                f"CPU native runner received device pointer for input {name!r}"
                            )
                    for name, (_ptr, _nbytes, is_dev) in outputs.items():
                        if is_dev:
                            raise ValueError(
                                f"CPU native runner received device pointer for output {name!r}"
                            )
                    in_names = tuple(name for name in inputs if name in dyn_in)
                    out_names = tuple(outputs.keys())
                    if in_names != self._cpu_raw_in_names:
                        n_in = len(in_names)
                        self._cpu_raw_in_names = in_names
                        self._cpu_raw_in_slots = (ctypes.c_size_t * max(1, n_in))(
                            *(int(dyn_in[n]["slot"]) for n in in_names)
                        )
                        self._cpu_raw_in_ptrs = (ctypes.c_void_p * max(1, n_in))()
                        self._cpu_raw_in_bytes = (ctypes.c_size_t * max(1, n_in))()
                    if out_names != self._cpu_raw_out_names:
                        n_out = len(out_names)
                        self._cpu_raw_out_names = out_names
                        self._cpu_raw_out_slots = (ctypes.c_size_t * max(1, n_out))(
                            *(int(out_meta[n]["slot"]) for n in out_names)
                        )
                        self._cpu_raw_out_ptrs = (ctypes.c_void_p * max(1, n_out))()
                        self._cpu_raw_out_bytes = (ctypes.c_size_t * max(1, n_out))()
                    in_ptrs_buf = self._cpu_raw_in_ptrs
                    in_bytes_buf = self._cpu_raw_in_bytes
                    for idx, name in enumerate(in_names):
                        ptr, nbytes, _ = inputs[name]
                        in_ptrs_buf[idx] = ptr
                        in_bytes_buf[idx] = nbytes
                    out_ptrs_buf = self._cpu_raw_out_ptrs
                    out_bytes_buf = self._cpu_raw_out_bytes
                    for idx, name in enumerate(out_names):
                        ptr, nbytes, _ = outputs[name]
                        out_ptrs_buf[idx] = ptr
                        out_bytes_buf[idx] = nbytes
                    rc = self._fn_run_bound(
                        self._ctx,
                        len(in_names),
                        self._cpu_raw_in_slots,
                        in_ptrs_buf,
                        in_bytes_buf,
                        len(out_names),
                        self._cpu_raw_out_slots,
                        out_ptrs_buf,
                        out_bytes_buf,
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
                                    f"Input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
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
                                    f"Output {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                                )
                    elif rc == -23:
                        raise RuntimeError("Null buffer pointer in CPU bound execution")
                    if rc != 0:
                        raise RuntimeError(f"Native CPU execution failed (rc={rc})")
                    return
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

    def _run_cpu_ordered(
        self,
        in_arrs: Sequence[np.ndarray],
        syms: tuple[int, ...],
        *,
        force_prepare_check: bool = False,
    ) -> dict[str, np.ndarray]:
        """Execute a prepared CPU program on pre-validated, plan-ordered C-contiguous inputs.

        Internal helper shared by :meth:`run` and stateful runtimes (such as
        :class:`IncrementalContractionSession`) that have already validated input
        shapes, dtypes, and contiguity. Still enforces lifecycle, lock, byte-size,
        and return-code checks, and always returns freshly owned output copies.
        """
        with self._lock:
            if self._closed or self._ctx is None:
                raise RuntimeError("CompiledDynamicProgram has been closed")
            if force_prepare_check or self._last_syms != syms:
                self._ensure_prepared(syms)
            slot_cache = self._cpu_slot_cache
            if slot_cache is None or self._cpu_slot_cache_syms != syms:
                cached = self._cached_out_shapes
                if cached is not None and cached[0] == syms:
                    out_shapes = cached[1]
                else:
                    out_shapes = tuple(
                        self.output_shape(name, syms) for name, _, _ in self._out_plan
                    )
                    self._cached_out_shapes = (syms, out_shapes)
                in_views_list: list[tuple[str, int, np.ndarray | None]] = []
                cache_valid = True
                for (
                    name,
                    slot,
                    expected_shape,
                    np_dtype,
                    _static_checks,
                    dyn_checks,
                    _exp_ndim,
                ) in self._dyn_in_plan:
                    expected = int(self._fn_slot_bytes(self._ctx, slot))
                    ptr = int(self._fn_slot_ptr(self._ctx, slot) or 0)
                    if dyn_checks:
                        in_shape_list = list(expected_shape)
                        for ax, sym_idx, _sym, factor in dyn_checks:
                            in_shape_list[ax] = syms[sym_idx] * factor
                        in_shape = tuple(in_shape_list)
                    else:
                        in_shape = expected_shape
                    view: np.ndarray | None = None
                    if expected > 0:
                        if (
                            ptr != 0
                            and expected == math.prod(in_shape) * np_dtype.itemsize
                        ):
                            raw_buf = (ctypes.c_ubyte * expected).from_address(ptr)
                            view = np.frombuffer(raw_buf, dtype=np_dtype).reshape(
                                in_shape
                            )
                        else:
                            cache_valid = False
                    in_views_list.append((name, expected, view))
                out_views_list: list[
                    tuple[
                        str,
                        int,
                        tuple[int, ...],
                        np.dtype[typing.Any],
                        np.ndarray | None,
                    ]
                ] = []
                for (name, slot, np_dtype), out_shape in zip(
                    self._out_plan, out_shapes, strict=True
                ):
                    expected = int(self._fn_slot_bytes(self._ctx, slot))
                    ptr = int(self._fn_slot_ptr(self._ctx, slot) or 0)
                    out_nbytes = math.prod(out_shape) * np_dtype.itemsize
                    view = None
                    if expected > 0:
                        if ptr != 0 and expected == out_nbytes:
                            raw_buf = (ctypes.c_ubyte * expected).from_address(ptr)
                            view = np.frombuffer(raw_buf, dtype=np_dtype).reshape(
                                out_shape
                            )
                        else:
                            cache_valid = False
                    out_views_list.append((name, expected, out_shape, np_dtype, view))
                slot_cache = (tuple(in_views_list), tuple(out_views_list))
                if cache_valid:
                    self._cpu_slot_cache = slot_cache
                    self._cpu_slot_cache_syms = syms

            in_views, out_views = slot_cache
            # For larger I/O payloads (> 4 KiB), bind external NumPy buffers
            # directly via model_run_bound() to eliminate full-tensor arena copies;
            # for tiny sparse updates (<= 4 KiB), keep cached slot views to avoid
            # ctypes pointer-array setup overhead.
            if self._fn_run_bound is not None:
                total_io_bytes = 0
                for arr in in_arrs:
                    total_io_bytes += arr.nbytes
                for _, expected, _, _, _ in out_views:
                    total_io_bytes += expected
                if total_io_bytes > 4096:
                    in_ptrs_buf = self._cpu_plan_in_ptrs
                    in_bytes_buf = self._cpu_plan_in_bytes
                    for idx, (arr, (name, expected, _)) in enumerate(
                        zip(in_arrs, in_views, strict=True)
                    ):
                        nbytes = arr.nbytes
                        if nbytes != expected:
                            raise ValueError(
                                f"Input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                            )
                        in_ptrs_buf[idx] = arr.ctypes.data if nbytes > 0 else 0
                        in_bytes_buf[idx] = nbytes
                    out_arrays_zc: dict[str, np.ndarray] = {}
                    out_ptrs_buf = self._cpu_plan_out_ptrs
                    out_bytes_buf = self._cpu_plan_out_bytes
                    for idx, (name, expected, out_shape, np_dtype, _) in enumerate(
                        out_views
                    ):
                        out_arr = np.empty(out_shape, dtype=np_dtype)
                        out_nbytes = out_arr.nbytes
                        if out_nbytes != expected:
                            raise ValueError(
                                f"Output {name!r} byte size mismatch: got {out_nbytes}, expected {expected}"
                            )
                        out_arrays_zc[name] = out_arr
                        out_ptrs_buf[idx] = out_arr.ctypes.data if out_nbytes > 0 else 0
                        out_bytes_buf[idx] = out_nbytes
                    rc = self._fn_run_bound(
                        self._ctx,
                        len(in_arrs),
                        self._cpu_plan_in_slots,
                        in_ptrs_buf,
                        in_bytes_buf,
                        len(out_views),
                        self._cpu_plan_out_slots,
                        out_ptrs_buf,
                        out_bytes_buf,
                    )
                    if rc != 0:
                        raise RuntimeError(f"Native CPU execution failed (rc={rc})")
                    return out_arrays_zc

            for arr, (name, expected, view) in zip(in_arrs, in_views, strict=True):
                nbytes = arr.nbytes
                if nbytes != expected:
                    raise ValueError(
                        f"Input {name!r} byte size mismatch: got {nbytes}, expected {expected}"
                    )
                if nbytes > 0:
                    if view is None:
                        raise RuntimeError(
                            f"Null buffer pointer copying input {name!r}"
                        )
                    view[...] = arr
            rc = self._fn_run(self._ctx)
            if rc != 0:
                raise RuntimeError(f"Native CPU execution failed (rc={rc})")
            out_arrays: dict[str, np.ndarray] = {}
            for name, expected, out_shape, np_dtype, view in out_views:
                if expected == 0:
                    out_nbytes = math.prod(out_shape) * np_dtype.itemsize
                    if out_nbytes != 0:
                        raise ValueError(
                            f"Output {name!r} byte size mismatch: got {out_nbytes}, expected 0"
                        )
                    out_arrays[name] = np.empty(out_shape, dtype=np_dtype)
                elif view is not None:
                    # Always return a fresh owned copy; never expose slot view.
                    out_arrays[name] = view.copy()
                else:
                    out_nbytes = math.prod(out_shape) * np_dtype.itemsize
                    if out_nbytes != expected:
                        raise ValueError(
                            f"Output {name!r} byte size mismatch: got {out_nbytes}, expected {expected}"
                        )
                    raise RuntimeError(f"Null buffer pointer copying output {name!r}")
        return out_arrays

    def run(
        self,
        feeds: Mapping[str, typing.Any],
        *,
        sym_extents: Mapping[str, int] | None = None,
        workspace_budget_bytes: int | None = None,
        prefer_baseline: bool = False,
    ) -> dict[str, np.ndarray]:
        """Execute natively on NumPy inputs and return NumPy outputs."""
        # Fast direct CPU path using cached NumPy views over prepared native
        # slot buffers, avoiding per-call dict/ctypes wrapper allocations.
        if (
            self.backend == "cpu"
            and self._variant_runtimes is None
            and workspace_budget_bytes is None
        ):
            n_syms = len(self.symbol_order)
            resolved_syms: list[int | None] = [None] * n_syms
            if n_syms and sym_extents is not None:
                for idx, sym in enumerate(self.symbol_order):
                    if sym in sym_extents:
                        resolved_syms[idx] = sym_extents[sym]

            in_arrs: list[np.ndarray] = []
            for (
                name,
                _slot,
                _expected_shape,
                np_dtype,
                static_checks,
                dyn_checks,
                exp_ndim,
            ) in self._dyn_in_plan:
                if name not in feeds:
                    raise KeyError(f"Missing required runtime input {name!r}")
                val = feeds[name]
                if (
                    type(val) is np.ndarray
                    and val.dtype == np_dtype
                    and val.flags.c_contiguous
                ):
                    arr = val
                else:
                    raw = np.asarray(val, dtype=np_dtype)
                    arr = raw if raw.flags.c_contiguous else np.ascontiguousarray(raw)
                shp = arr.shape
                if len(shp) != exp_ndim:
                    raise ValueError(
                        f"Input {name!r} rank mismatch: got {len(shp)} ({shp}), "
                        f"expected rank {exp_ndim}"
                    )
                for ax, exp_d in static_checks:
                    if shp[ax] != exp_d:
                        raise ValueError(
                            f"Input {name!r} static axis {ax} mismatch: got {shp[ax]}, expected {exp_d}"
                        )
                if dyn_checks:
                    for ax, sym_idx, sym, factor in dyn_checks:
                        raw_dim = shp[ax]
                        if raw_dim % factor != 0:
                            raise ValueError(
                                f"Runtime extent {raw_dim} on input {name!r} axis {ax} is not "
                                f"divisible by symbolic factor {factor} for {sym!r}"
                            )
                        dim_val = raw_dim // factor
                        prev = resolved_syms[sym_idx]
                        if prev is not None and prev != dim_val:
                            raise ValueError(
                                f"Inconsistent runtime extent for symbol {sym!r}: "
                                f"{prev} vs {dim_val} on input {name!r} axis {ax}"
                            )
                        resolved_syms[sym_idx] = dim_val
                in_arrs.append(arr)

            if n_syms:
                if None in resolved_syms:
                    missing = [
                        s
                        for s, v in zip(self.symbol_order, resolved_syms, strict=True)
                        if v is None
                    ]
                    raise ValueError(
                        f"Could not infer runtime extents for symbols {missing}"
                    )
                syms = tuple(typing.cast("list[int]", resolved_syms))
            else:
                syms = ()

            return self._run_cpu_ordered(
                in_arrs, syms, force_prepare_check=(sym_extents is not None)
            )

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

        self.run_raw_ptrs(
            in_ptrs,
            out_ptrs,
            sym_extents=syms,
            stream=0,
            sync=True,
            workspace_budget_bytes=workspace_budget_bytes,
            prefer_baseline=prefer_baseline,
        )
        return out_arrays

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cpu_slot_cache = None
            self._cpu_slot_cache_syms = None
            if self._variant_runtimes is not None:
                for rt in self._variant_runtimes.values():
                    rt.close()
            if self._ctx is not None:
                self._fn_destroy(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def _compile_cuda_so(
    *,
    source_text: str,
    manifest: Mapping[str, typing.Any],
    target: str,
    cache_dir: Path,
    tensor_inc: str,
    math_cache_id: str | None = None,
    contraction_cache_id: str | None = None,
) -> Path:
    """Compile dynamic CUDA C++ source to a content-addressed shared library."""
    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("No nvcc compiler found for native CUDA JIT compilation")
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
    if isinstance(contraction_cache_id, str):
        h.update(b"\0contraction:")
        h.update(contraction_cache_id.encode("utf-8"))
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

    return _atomic_build_shared(
        source_text=source_text,
        suffix=".cu",
        build_key=build_key,
        cache_dir=cache_dir,
        compile_cmd_fn=_cuda_cmd,
    )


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
    workspace_budget_remat: bool = False,
    workspace_budget_bytes: int | None = None,
    min_cut_tier1_bpu: int = DEFAULT_MIN_CUT_TIER1_BPU,
    min_cut_tier2_bpu: int = DEFAULT_MIN_CUT_TIER2_BPU,
    enable_csr_edge_fusion: bool = True,
) -> CompiledDynamicProgram:
    """Compile a TensorIR ``Program`` to a cached native CPU or CUDA library and load it."""
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"compile_and_load supports 'cpu' or 'cuda', got {backend!r}")
    if workspace_budget_remat and backend != "cuda":
        raise ValueError(
            "workspace_budget_remat=True is supported only for backend='cuda'"
        )

    live_input_names = {
        nd.attrs["name"] for nd in program.live_nodes if nd.op == "input"
    }
    filtered_weights = (
        {k: v for k, v in weight_feeds.items() if k in live_input_names}
        if weight_feeds
        else None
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
    contraction_prov = program.provenance.get("contraction_egraph")
    contraction_cache_id = (
        contraction_prov.get("cache_identity")
        if isinstance(contraction_prov, Mapping)
        else None
    )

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

    if workspace_budget_remat:
        from .cuda_workspace_budget import compile_dynamic_cuda_budgeted

        budgeted = compile_dynamic_cuda_budgeted(
            program,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            weight_feeds=filtered_weights,
            index_target_symbols=index_target_symbols,
            target=target,
            schedule=schedule,
            gemm_precision=gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_source=_cuda_extern_c_shim(prefix),
            min_cut_tier1_bpu=min_cut_tier1_bpu,
            min_cut_tier2_bpu=min_cut_tier2_bpu,
        )
        variant_runtimes: dict[str, _CudaVariantRuntime] = {}
        for v_name, v_bundle in budgeted.variants.items():
            v_so = _compile_cuda_so(
                source_text=v_bundle.cuda_source,
                manifest=v_bundle.manifest,
                target=target,
                cache_dir=cdir,
                tensor_inc=tensor_inc,
                math_cache_id=math_cache_id if isinstance(math_cache_id, str) else None,
                contraction_cache_id=(
                    contraction_cache_id
                    if isinstance(contraction_cache_id, str)
                    else None
                ),
            )
            v_lib = _load_cdll(v_so)
            variant_runtimes[v_name] = _CudaVariantRuntime(
                name=v_name,
                lib=v_lib,
                so_path=v_so,
                prefix=prefix,
                manifest=v_bundle.manifest,
                weights_blob=v_bundle.weights_blob,
                symbol_order=tuple(symbol_order),
            )
        base_rt = variant_runtimes["baseline"]
        return CompiledDynamicProgram(
            backend="cuda",
            lib=base_rt._lib,
            so_path=base_rt.so_path,
            prefix=prefix,
            manifest=base_rt.manifest,
            weights_blob=base_rt._weights_blob,
            program_hash=program.logical_hash,
            input_specs=input_specs,
            output_specs=output_specs,
            dynamic_axes=norm_dyn_axes,
            symbol_order=tuple(symbol_order),
            variant_runtimes=variant_runtimes,
            deduplicated=budgeted.deduplicated,
            dedup_reason=budgeted.dedup_reason,
            default_workspace_budget_bytes=workspace_budget_bytes,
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
        enable_csr_edge_fusion=enable_csr_edge_fusion,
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
        # Use portable host ISA detection (respecting GENERATIVEQC_CPU_TARGET)
        # and -O3 so GEMM, GEMV, reduction, and elementwise kernels vectorize
        # with AVX2/AVX-512 while preserving -ffp-contract=off bit-exactness.
        cpu_decision = select_cpu_target(CPU_TARGETS, detect_cpu_features())
        selected_cpu = cpu_target(cpu_decision.selected_target)
        opt_level = "-O3"
        h = hashlib.sha256()
        h.update(b"cpu_v5\0")
        h.update(cxx.encode("utf-8"))
        h.update(opt_level.encode("ascii"))
        h.update(b"\0isa:")
        h.update(selected_cpu.name.encode("utf-8"))
        for flag in selected_cpu.compiler_options:
            h.update(b"\0")
            h.update(flag.encode("ascii"))
        h.update(b"\0mt" if threaded_cpu else b"\0st")
        runtime_hdr = Path(tensor_inc) / "cpu_resident_runtime.hpp"
        if runtime_hdr.is_file():
            h.update(runtime_hdr.read_bytes())
        if isinstance(math_cache_id, str):
            h.update(b"\0math:")
            h.update(math_cache_id.encode("utf-8"))
        if isinstance(contraction_cache_id, str):
            h.update(b"\0contraction:")
            h.update(contraction_cache_id.encode("utf-8"))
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
                    opt_level,
                    *selected_cpu.compiler_options,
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

        assert isinstance(bundle, CudaResidentDynamicBundle)
        manifest = bundle.manifest
        weights_blob = bundle.weights_blob
        so_path = _compile_cuda_so(
            source_text=bundle.cuda_source,
            manifest=manifest,
            target=target,
            cache_dir=cdir,
            tensor_inc=tensor_inc,
            math_cache_id=math_cache_id if isinstance(math_cache_id, str) else None,
            contraction_cache_id=(
                contraction_cache_id if isinstance(contraction_cache_id, str) else None
            ),
        )

    lib = _load_cdll(so_path)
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
        default_workspace_budget_bytes=workspace_budget_bytes,
    )


__all__ = [
    "CompiledDynamicProgram",
    "compile_and_load",
]
