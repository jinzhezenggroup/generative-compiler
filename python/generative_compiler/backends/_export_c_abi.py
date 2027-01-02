"""Canonical model-agnostic C ABI emitters for CPU, CUDA, and Universal exports.

Provides the single shared implementation of the ``<prefix>model_*`` C ABI
declared in ``include/generative_compiler/c_api/model.h`` (stdlib-only, zero
NumPy imports):

- CPU supplementary entry points (``model_load_weights_file``,
  ``model_manifest_json``, ``model_last_error``, ``model_run_device``).
- CUDA two-tier CUDA Graph LRU C ABI shim exporting ``<prefix>model_*`` (and
  optional ``<prefix>jit_*`` aliases reused by :mod:`native_jit`).
- Universal (zero-CUDA-``DT_NEEDED``) ``<prefix>model_*`` C++17 dispatcher with
  ``.incbin`` ``.rodata`` CUDA payload embedding, Linux ``memfd_create`` /
  ``mkstemp`` lazy ``dlopen``, and ELF linker version scripts.
"""

from __future__ import annotations

import json
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def escape_c_string(text: str) -> str:
    """Escape a Python string for embedding inside a C/C++ string literal."""
    return (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def generic_model_exported_symbols(
    prefix: str = "gqc_",
    *,
    include_file_io: bool = True,
) -> tuple[str, ...]:
    """Return un-underscored C symbol names for the canonical ``<prefix>model_*`` ABI."""
    base = [
        f"{prefix}model_create",
        f"{prefix}model_destroy",
        f"{prefix}model_static_arena_bytes",
        f"{prefix}model_dynamic_arena_bytes",
        f"{prefix}model_weights_bytes",
        f"{prefix}model_load_weights",
        f"{prefix}model_prepare",
        f"{prefix}model_slot_ptr",
        f"{prefix}model_slot_bytes",
        f"{prefix}model_run",
        f"{prefix}model_run_bound",
        f"{prefix}model_register_external_fn",
    ]
    if include_file_io:
        base.extend(
            [
                f"{prefix}model_load_weights_file",
                f"{prefix}model_manifest_json",
                f"{prefix}model_last_error",
                f"{prefix}model_run_device",
            ]
        )
    return tuple(base)


def build_payload_incbin_asm(
    payload_so_path: Path,
    *,
    sym_prefix: str = "gqc_u_",
) -> str:
    """Emit a portable GNU/Clang ``.S`` file embedding ``payload_so_path`` in ``.rodata``."""
    escaped = escape_c_string(str(payload_so_path.resolve()))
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


def build_linker_version_script(exported_symbols: Sequence[str]) -> str:
    """Emit a GNU/LLD linker version script exporting only ``exported_symbols``."""
    lines = ["{", "  global:"]
    seen: set[str] = set()
    for sym in exported_symbols:
        clean = sym.strip()
        if clean and clean not in seen:
            seen.add(clean)
            lines.append(f"    {clean};")
    lines.extend(["  local:", "    *;", "};", ""])
    return "\n".join(lines)


def _compact_manifest_c_literal(manifest: Mapping[str, typing.Any] | None) -> str:
    """Serialize a manifest mapping into an escaped compact C string literal."""
    if manifest is None:
        return "{}"
    # Omit bulky per-weight tensor offset tables to keep embedded string small.
    slim: dict[str, typing.Any] = {}
    for key in (
        "format",
        "prefix",
        "symbols",
        "symbol_order",
        "trace_extents",
        "static_arena_bytes",
        "external_call_symbols",
        "dynamic_inputs",
        "outputs",
    ):
        if key in manifest:
            slim[key] = manifest[key]
    if "symbols" in slim and "symbol_order" not in slim:
        slim["symbol_order"] = list(slim["symbols"])
    elif "symbol_order" in slim and "symbols" not in slim:
        slim["symbols"] = list(slim["symbol_order"])
    if "weights_bin" in manifest and isinstance(manifest["weights_bin"], dict):
        wb = manifest["weights_bin"]
        slim["weights_bin"] = {
            k: wb[k]
            for k in ("nbytes", "sha256", "weight_storage_dtype", "n_parameters")
            if k in wb
        }
    return escape_c_string(json.dumps(slim, separators=(",", ":")))


def emit_cpu_model_abi_extras(
    manifest: Mapping[str, typing.Any] | None,
    *,
    prefix: str = "gqc_",
    default_weights_filename: str = "model.weights.bin",
) -> str:
    """Emit supplementary ``model.h`` C ABI functions for standalone CPU shared libraries.

    Adds ``<prefix>model_load_weights_file``, ``<prefix>model_manifest_json``,
    ``<prefix>model_last_error``, and ``<prefix>model_run_device`` on top of
    the core ``<prefix>model_*`` symbols emitted by ``cpu_resident_dynamic_emit``.
    """
    manifest_lit = _compact_manifest_c_literal(manifest)
    default_w = escape_c_string(default_weights_filename)
    return f"""
// === GenerativeCompiler Canonical CPU model.h C ABI Supplements ===
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace {prefix}model_abi {{

static const char kManifestJson[] = "{manifest_lit}";

static std::string discover_default_weights_path() {{
#if defined(__unix__) || defined(__APPLE__)
  Dl_info dl_info = {{}};
  if (dladdr(reinterpret_cast<const void*>(kManifestJson), &dl_info) != 0 && dl_info.dli_fname) {{
    std::string p(dl_info.dli_fname);
    const std::size_t slash = p.rfind('/');
    const std::size_t dot = p.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) p.resize(dot);
    p += ".weights.bin";
    return p;
  }}
#endif
  return "{default_w}";
}}

static bool read_file_bytes(const std::string& path, std::vector<unsigned char>& out) {{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  const std::streamoff sz = ifs.tellg();
  if (sz < 0) return false;
  out.resize(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
  return true;
}}

}}  // namespace {prefix}model_abi

extern "C" {{

const char* {prefix}model_manifest_json() {{
  return {prefix}model_abi::kManifestJson;
}}

const char* {prefix}model_last_error(void* ptr) {{
  if (!ptr) return "null model context";
  auto* ctx = static_cast<generativeqc_tensor_cpu_resident::DynamicResidentContext*>(ptr);
  if (ctx->last_error == 0) return "";
  static thread_local std::string msg;
  msg = "model execution failed with code " + std::to_string(ctx->last_error);
  return msg.c_str();
}}

int {prefix}model_load_weights_file(void* ptr, const char* weights_path) {{
  if (!ptr) return -1;
  const std::size_t expected = {prefix}model_weights_bytes();
  if (expected == 0u) {{
    return {prefix}model_load_weights(ptr, nullptr, 0u);
  }}
  const std::string path =
      (weights_path && weights_path[0] != '\\0')
          ? std::string(weights_path)
          : {prefix}model_abi::discover_default_weights_path();
  std::vector<unsigned char> blob;
  if (!{prefix}model_abi::read_file_bytes(path, blob)) return -101;
  return {prefix}model_load_weights(ptr, blob.data(), blob.size());
}}

int {prefix}model_run_device(
    void* ptr,
    std::size_t n_in,
    const std::size_t* in_slots,
    const void* const* in_ptrs,
    const std::size_t* in_bytes,
    const int* in_is_device,
    std::size_t n_out,
    const std::size_t* out_slots,
    void* const* out_ptrs,
    const std::size_t* out_bytes,
    const int* out_is_device,
    void* /*cuda_stream*/,
    int /*sync*/) {{
  for (std::size_t i = 0; i < n_in; ++i) {{
    if (in_is_device && in_is_device[i] != 0) return -40;
  }}
  for (std::size_t j = 0; j < n_out; ++j) {{
    if (out_is_device && out_is_device[j] != 0) return -40;
  }}
  return {prefix}model_run_bound(
      ptr, n_in, in_slots, in_ptrs, in_bytes, n_out, out_slots, out_ptrs, out_bytes);
}}

}}  // extern "C"
"""


def emit_cuda_model_abi_shim(
    prefix: str = "gqc_",
    *,
    manifest: Mapping[str, typing.Any] | None = None,
    default_weights_filename: str = "model.weights.bin",
    include_jit_aliases: bool = False,
) -> str:
    """Emit the canonical CUDA ``<prefix>model_*`` C ABI with two-tier CUDA Graph LRU.

    Shared between in-process :mod:`native_jit` (``include_jit_aliases=True``)
    and standalone AOT CUDA/Universal exports (``include_jit_aliases=False``).
    """
    manifest_lit = _compact_manifest_c_literal(manifest)
    default_w = escape_c_string(default_weights_filename)

    jit_aliases = ""
    if include_jit_aliases:
        jit_aliases = f"""
// In-process native_jit compatibility entry points sharing the same handle.
void* {prefix}jit_create() {{
  return {prefix}model_create();
}}

void {prefix}jit_destroy(void* ptr) {{
  {prefix}model_destroy(ptr);
}}

int {prefix}jit_load_weights(void* ptr, const void* blob, std::size_t nbytes) {{
  return {prefix}model_load_weights(ptr, static_cast<const unsigned char*>(blob), nbytes);
}}

int {prefix}jit_register_external_fn(void* ptr, const char* symbol, void* fn_ptr) {{
  return {prefix}model_register_external_fn(ptr, symbol, fn_ptr);
}}

int {prefix}jit_prepare(void* ptr, const std::int64_t* sym_extents, int n_syms) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  const void* prev_arena = h->ctx->dynamic_arena;
  std::int64_t dummy = 0;
  const std::int64_t* syms =
      (sym_extents != nullptr) ? sym_extents : ((n_syms == 0) ? &dummy : nullptr);
  int rc = {prefix}cuda_prepare(h->ctx, syms, n_syms);
  if ((rc != 0 && rc != -7 && rc != -8) || h->ctx->dynamic_arena != prev_arena) {{
    h->invalidate_graphs();
  }}
  h->last_error = rc;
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
  if ((rc != 0 && rc != -1 && rc != -2 && rc != -5 && rc != -6 && rc != -7 && rc != -8) ||
      h->ctx->dynamic_arena != prev_arena) {{
    h->invalidate_graphs();
  }}
  h->last_error = rc;
  return rc;
}}

void {prefix}jit_release_workspace(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return;
  h->invalidate_graphs();
  if (h->ctx->dynamic_arena && !h->ctx->dynamic_arena_external) {{
    cudaFree(h->ctx->dynamic_arena);
  }}
  h->ctx->dynamic_arena = nullptr;
  h->ctx->dynamic_arena_external = false;
  h->ctx->dynamic_capacity = 0;
  h->ctx->dynamic_workspace_bytes = 0;
  h->ctx->prepared = false;
  h->ctx->dyn_offsets_synced = false;
  h->ctx->chunk_prepared_extent = -1;
  h->ctx->host_chunk_offsets.clear();
}}

int {prefix}jit_set_external_dynamic_arena(
    void* ptr, void* ext_arena, std::size_t capacity_bytes) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  auto* ctx = h->ctx;
  auto* next_ptr = static_cast<uint8_t*>(ext_arena);
  if (next_ptr == nullptr) {{
    if (ctx->dynamic_arena && !ctx->dynamic_arena_external) {{
      cudaFree(ctx->dynamic_arena);
    }}
    ctx->dynamic_arena = nullptr;
    ctx->dynamic_arena_external = false;
    ctx->dynamic_capacity = 0;
    ctx->dynamic_workspace_bytes = 0;
    ctx->prepared = false;
    ctx->dyn_offsets_synced = false;
    h->invalidate_graphs();
    return 0;
  }}
  if (!ctx->dynamic_arena_external && ctx->dynamic_arena) {{
    cudaFree(ctx->dynamic_arena);
  }}
  const bool changed = (!ctx->dynamic_arena_external || ctx->dynamic_arena != next_ptr);
  ctx->dynamic_arena = next_ptr;
  ctx->dynamic_capacity = capacity_bytes;
  ctx->dynamic_arena_external = true;
  if (changed) {{
    ctx->prepared = false;
    ctx->dyn_offsets_synced = false;
    h->invalidate_graphs();
  }}
  return 0;
}}

std::size_t {prefix}jit_last_prepare_peak_bytes(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? h->ctx->last_prepare_peak_bytes : 0u;
}}

std::size_t {prefix}jit_dynamic_workspace_bytes(void* ptr) {{
  return {prefix}model_dynamic_arena_bytes(ptr);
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
  return (slot_id >= 0) ? static_cast<void*>({prefix}model_slot_ptr(ptr, static_cast<std::size_t>(slot_id))) : nullptr;
}}

std::size_t {prefix}jit_slot_bytes(void* ptr, int slot_id) {{
  return (slot_id >= 0) ? {prefix}model_slot_bytes(ptr, static_cast<std::size_t>(slot_id)) : 0u;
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
  if (!ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  if (ctx->has_external_io_patch) {{
    {prefix}restore_device_io_offsets(ctx, stream);
  }}
  const bool reset_err = (sync >= 0);
  int rc = {prefix}cuda_eval(ctx, stream, true, reset_err);
  if (rc != 0) {{ h->last_error = rc; return rc; }}
  if (cudaGetLastError() != cudaSuccess) {{ h->last_error = -97; return -97; }}
  if (sync > 0) {{
    if (cudaStreamSynchronize(stream) != cudaSuccess) {{ h->last_error = -99; return -99; }}
    int lerr = {prefix}cuda_last_error(ctx);
    if (lerr != 0) {{ h->last_error = lerr; return lerr; }}
  }}
  h->last_error = 0;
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
  return {prefix}run_bound_impl(
      ptr, n_in, in_slots, in_ptrs, in_bytes, in_is_dev,
      n_out, out_slots, out_ptrs, out_bytes, out_is_dev, stream_ptr, sync);
}}

int {prefix}jit_sync(void* ptr, void* stream_ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  auto* ctx = h ? h->ctx : nullptr;
  if (!ctx) return -1;
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  if (cudaStreamSynchronize(stream) != cudaSuccess) return -1;
  return {prefix}cuda_last_error(ctx);
}}
"""

    return f"""
#include <fstream>
#include <string>
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace {{

static const char {prefix}kManifestJson[] = "{manifest_lit}";

static std::string {prefix}discover_default_weights_path() {{
#if defined(__unix__) || defined(__APPLE__)
  Dl_info dl_info = {{}};
  if (dladdr(reinterpret_cast<const void*>({prefix}kManifestJson), &dl_info) != 0 && dl_info.dli_fname) {{
    std::string p(dl_info.dli_fname);
    const std::size_t slash = p.rfind('/');
    const std::size_t dot = p.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) p.resize(dot);
    p += ".weights.bin";
    return p;
  }}
#endif
  return "{default_w}";
}}

static bool {prefix}read_file_bytes(const std::string& path, std::vector<unsigned char>& out) {{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  const std::streamoff sz = ifs.tellg();
  if (sz < 0) return false;
  out.resize(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
  return true;
}}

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
  int last_error = 0;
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

struct {prefix}IoPatchEntry {{
  int dyn_id;
  size_t base_off;
  size_t chunk_stride;
}};

struct {prefix}IoPatchBatch {{
  int count;
  {prefix}IoPatchEntry entries[128];
}};

__global__ void {prefix}patch_io_offsets_kernel(
    size_t* __restrict__ d_dyn_offsets,
    size_t* __restrict__ d_chunk_offsets,
    int n_chunks,
    int n_slots,
    {prefix}IoPatchBatch batch) {{
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < batch.count) {{
    const auto e = batch.entries[tid];
    d_dyn_offsets[e.dyn_id] = e.base_off;
    if (d_chunk_offsets != nullptr && n_chunks > 0) {{
      for (int c = 0; c < n_chunks; ++c) {{
        d_chunk_offsets[static_cast<size_t>(c) * static_cast<size_t>(n_slots) + static_cast<size_t>(e.dyn_id)] =
            e.base_off + static_cast<size_t>(c) * e.chunk_stride;
      }}
    }}
  }}
}}

static inline size_t {prefix}dyn_chunk_stride(int dyn_id) {{
  if ({prefix}kChunkSize == 0ULL || {prefix}kChunkSymId < 0) return 0ULL;
  const auto& sp = {prefix}kDynSpecs[dyn_id];
  return (sp.sym_id == {prefix}kChunkSymId && sp.max_extent_cap == 0)
      ? ({prefix}kChunkSize * sp.bytes_per_unit)
      : 0ULL;
}}

static void {prefix}apply_io_patches(
    {prefix}CudaContext* ctx,
    const std::vector<{prefix}IoPatchEntry>& patches,
    cudaStream_t stream) {{
  if (patches.empty()) return;
  const int n_slots = {prefix}kNumDynSlots;
  const int n_chunks =
      (ctx->host_chunk_offsets.empty() || n_slots <= 0)
          ? 0
          : static_cast<int>(ctx->host_chunk_offsets.size() / static_cast<size_t>(n_slots));
  for (const auto& e : patches) {{
    ctx->dyn_offsets[e.dyn_id] = e.base_off;
    if (n_chunks > 0) {{
      for (int c = 0; c < n_chunks; ++c) {{
        ctx->host_chunk_offsets[static_cast<size_t>(c) * static_cast<size_t>(n_slots) + static_cast<size_t>(e.dyn_id)] =
            e.base_off + static_cast<size_t>(c) * e.chunk_stride;
      }}
    }}
  }}
  for (std::size_t off = 0; off < patches.size(); off += 128u) {{
    {prefix}IoPatchBatch batch;
    const std::size_t rem = patches.size() - off;
    batch.count = static_cast<int>(rem < 128u ? rem : 128u);
    for (int i = 0; i < batch.count; ++i) {{
      batch.entries[i] = patches[off + static_cast<std::size_t>(i)];
    }}
    {prefix}patch_io_offsets_kernel<<<1, 128, 0, stream>>>(
        ctx->d_dyn_offsets, ctx->chunk_offsets_dev, n_chunks, n_slots, batch);
  }}
}}

static void {prefix}restore_host_io_offsets(
    {prefix}CudaContext* ctx,
    const std::vector<{prefix}IoPatchEntry>& patches) {{
  if (patches.empty()) return;
  const int n_slots = {prefix}kNumDynSlots;
  const int n_chunks =
      (ctx->host_chunk_offsets.empty() || n_slots <= 0)
          ? 0
          : static_cast<int>(ctx->host_chunk_offsets.size() / static_cast<size_t>(n_slots));
  for (const auto& e : patches) {{
    const size_t orig = ctx->base_dyn_offsets[e.dyn_id];
    ctx->dyn_offsets[e.dyn_id] = orig;
    if (n_chunks > 0) {{
      for (int c = 0; c < n_chunks; ++c) {{
        ctx->host_chunk_offsets[static_cast<size_t>(c) * static_cast<size_t>(n_slots) + static_cast<size_t>(e.dyn_id)] =
            orig + static_cast<size_t>(c) * e.chunk_stride;
      }}
    }}
  }}
}}

static void {prefix}restore_device_io_offsets(
    {prefix}CudaContext* ctx, cudaStream_t stream) {{
  if (!ctx || !ctx->has_external_io_patch || {prefix}kNumDynSlots <= 0) return;
  std::vector<{prefix}IoPatchEntry> restores;
  restores.reserve(static_cast<std::size_t>({prefix}kNumDynSlots));
  for (int d = 0; d < {prefix}kNumDynSlots; ++d) {{
    restores.push_back({{d, ctx->base_dyn_offsets[d], {prefix}dyn_chunk_stride(d)}});
  }}
  {prefix}apply_io_patches(ctx, restores, stream);
  ctx->has_external_io_patch = false;
}}

static void {prefix}build_zero_copy_plan(
    {prefix}CudaContext* ctx,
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
    std::vector<int>& zc_in_mask,
    std::vector<int>& zc_out_mask,
    std::vector<{prefix}IoPatchEntry>& patches,
    bool& any_ext_bound) {{
  zc_in_mask.assign(static_cast<std::size_t>(n_in), 0);
  zc_out_mask.assign(static_cast<std::size_t>(n_out), 0);
  patches.clear();
  any_ext_bound = false;
  if (!ctx || ctx->dynamic_arena == nullptr || ctx->band_staging_offset > 0ULL || {prefix}kNumDynSlots <= 0) {{
    return;
  }}
  const std::uintptr_t arena_base = reinterpret_cast<std::uintptr_t>(ctx->dynamic_arena);
  std::vector<int> in_cnt(static_cast<std::size_t>({prefix}kNumDynSlots), 0);
  std::vector<int> out_cnt(static_cast<std::size_t>({prefix}kNumDynSlots), 0);
  for (int i = 0; i < n_in; ++i) {{
    const int sid = in_slots[i];
    if (sid >= 0 && sid < {prefix}kNumPubSlots && {prefix}kPubSlots[sid].is_dyn) {{
      in_cnt[{prefix}kPubSlots[sid].off_or_id]++;
    }}
  }}
  for (int j = 0; j < n_out; ++j) {{
    const int sid = out_slots[j];
    if (sid >= 0 && sid < {prefix}kNumPubSlots && {prefix}kPubSlots[sid].is_dyn) {{
      out_cnt[{prefix}kPubSlots[sid].off_or_id]++;
    }}
  }}
  std::vector<uint8_t> patched(static_cast<std::size_t>({prefix}kNumDynSlots), 0);
  for (int i = 0; i < n_in; ++i) {{
    const std::size_t nb = in_bytes[i];
    if (nb == 0 || !in_is_dev || !in_is_dev[i] || !in_ptrs[i]) continue;
    const int sid = in_slots[i];
    if (sid < 0 || sid >= {prefix}kNumPubSlots) continue;
    const auto& ps = {prefix}kPubSlots[sid];
    if (!ps.is_dyn) continue;
    const int did = static_cast<int>(ps.off_or_id);
    if (in_cnt[did] != 1 || out_cnt[did] != 0) continue;
    const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(in_ptrs[i]);
    if ((p & 15ULL) != 0ULL) continue;
    zc_in_mask[i] = 1;
    patched[did] = 1;
    any_ext_bound = true;
    patches.push_back({{did, static_cast<size_t>(p - arena_base), {prefix}dyn_chunk_stride(did)}});
  }}
  for (int j = 0; j < n_out; ++j) {{
    const std::size_t nb = out_bytes[j];
    if (nb == 0 || !out_is_dev || !out_is_dev[j] || !out_ptrs[j]) continue;
    const int sid = out_slots[j];
    if (sid < 0 || sid >= {prefix}kNumPubSlots) continue;
    const auto& ps = {prefix}kPubSlots[sid];
    if (!ps.is_dyn) continue;
    const int did = static_cast<int>(ps.off_or_id);
    if (out_cnt[did] != 1 || in_cnt[did] != 0) continue;
    const std::uintptr_t p = reinterpret_cast<std::uintptr_t>(out_ptrs[j]);
    if ((p & 15ULL) != 0ULL) continue;
    bool alias_ptr = false;
    for (int i = 0; i < n_in; ++i) {{
      if (in_bytes[i] > 0 && in_ptrs[i] == out_ptrs[j]) {{ alias_ptr = true; break; }}
    }}
    for (int j2 = 0; j2 < j && !alias_ptr; ++j2) {{
      if (out_bytes[j2] > 0 && out_ptrs[j2] == out_ptrs[j]) {{ alias_ptr = true; break; }}
    }}
    if (alias_ptr) continue;
    zc_out_mask[j] = 1;
    patched[did] = 1;
    any_ext_bound = true;
    patches.push_back({{did, static_cast<size_t>(p - arena_base), {prefix}dyn_chunk_stride(did)}});
  }}
  if (ctx->has_external_io_patch) {{
    for (int d = 0; d < {prefix}kNumDynSlots; ++d) {{
      if (!patched[d]) {{
        patches.push_back({{d, ctx->base_dyn_offsets[d], {prefix}dyn_chunk_stride(d)}});
      }}
    }}
  }}
}}

struct {prefix}SmallCopyEntry {{
  void* dst;
  const void* src;
  size_t nbytes;
}};

struct {prefix}SmallCopyBatch {{
  int count;
  {prefix}SmallCopyEntry entries[64];
}};

__global__ void {prefix}batch_copy_small_d2d_kernel({prefix}SmallCopyBatch batch) {{
  const int b = static_cast<int>(blockIdx.x);
  if (b >= batch.count) return;
  const auto e = batch.entries[b];
  const size_t nb = e.nbytes;
  uint8_t* __restrict__ d = static_cast<uint8_t*>(e.dst);
  const uint8_t* __restrict__ s = static_cast<const uint8_t*>(e.src);
  if (((reinterpret_cast<uintptr_t>(d) | reinterpret_cast<uintptr_t>(s) | nb) & 7ULL) == 0ULL) {{
    uint64_t* __restrict__ d64 = reinterpret_cast<uint64_t*>(d);
    const uint64_t* __restrict__ s64 = reinterpret_cast<const uint64_t*>(s);
    const size_t n64 = nb >> 3;
    for (size_t i = static_cast<size_t>(threadIdx.x); i < n64; i += static_cast<size_t>(blockDim.x)) {{
      d64[i] = s64[i];
    }}
  }} else {{
    for (size_t i = static_cast<size_t>(threadIdx.x); i < nb; i += static_cast<size_t>(blockDim.x)) {{
      d[i] = s[i];
    }}
  }}
}}

static int {prefix}copy_in_batch_masked(
    {prefix}CudaContext* ctx, int n_in, const int* in_slots,
    const void* const* in_ptrs, const std::size_t* in_bytes,
    const int* in_is_dev, const int* skip_mask, cudaStream_t stream) {{
  constexpr std::size_t kSmallMax = 65536ULL;
  {prefix}SmallCopyBatch batch;
  batch.count = 0;
  for (int i = 0; i < n_in; ++i) {{
    if (skip_mask && skip_mask[i]) continue;
    const std::size_t nb = in_bytes[i];
    if (nb == 0) continue;
    void* dst = {prefix}cuda_slot_ptr(ctx, in_slots[i]);
    if (!dst || !in_ptrs[i]) return -11;
    const bool is_d2d = (in_is_dev && in_is_dev[i]);
    if (is_d2d && nb <= kSmallMax) {{
      batch.entries[batch.count++] = {{dst, in_ptrs[i], nb}};
      if (batch.count == 64) {{
        {prefix}batch_copy_small_d2d_kernel<<<64, 128, 0, stream>>>(batch);
        batch.count = 0;
      }}
      continue;
    }}
    const cudaMemcpyKind kind = is_d2d ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    if (cudaMemcpyAsync(dst, in_ptrs[i], nb, kind, stream) != cudaSuccess) return -12;
  }}
  if (batch.count > 0) {{
    {prefix}batch_copy_small_d2d_kernel<<<static_cast<unsigned int>(batch.count), 128, 0, stream>>>(batch);
  }}
  return 0;
}}

static int {prefix}copy_out_batch_masked(
    {prefix}CudaContext* ctx, int n_out, const int* out_slots,
    void* const* out_ptrs, const std::size_t* out_bytes,
    const int* out_is_dev, const int* skip_mask, cudaStream_t stream) {{
  constexpr std::size_t kSmallMax = 65536ULL;
  {prefix}SmallCopyBatch batch;
  batch.count = 0;
  for (int i = 0; i < n_out; ++i) {{
    if (skip_mask && skip_mask[i]) continue;
    const std::size_t nb = out_bytes[i];
    if (nb == 0) continue;
    void* src = {prefix}cuda_slot_ptr(ctx, out_slots[i]);
    if (!src || !out_ptrs[i]) return -13;
    const bool is_d2d = (out_is_dev && out_is_dev[i]);
    if (is_d2d && nb <= kSmallMax) {{
      batch.entries[batch.count++] = {{out_ptrs[i], src, nb}};
      if (batch.count == 64) {{
        {prefix}batch_copy_small_d2d_kernel<<<64, 128, 0, stream>>>(batch);
        batch.count = 0;
      }}
      continue;
    }}
    const cudaMemcpyKind kind = is_d2d ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    if (cudaMemcpyAsync(out_ptrs[i], src, nb, kind, stream) != cudaSuccess) return -14;
  }}
  if (batch.count > 0) {{
    {prefix}batch_copy_small_d2d_kernel<<<static_cast<unsigned int>(batch.count), 128, 0, stream>>>(batch);
  }}
  return 0;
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
    const cudaMemcpyKind kind = (in_is_dev && in_is_dev[i]) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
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
    const cudaMemcpyKind kind = (out_is_dev && out_is_dev[i]) ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    if (cudaMemcpyAsync(out_ptrs[i], src, nb, kind, stream) != cudaSuccess) return -14;
  }}
  return 0;
}}

static int {prefix}run_bound_impl(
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
    if (in_bytes[i] > 0 && (!in_is_dev || !in_is_dev[i])) all_dev = false;
  }}
  for (int i = 0; i < n_out && all_dev; ++i) {{
    if (out_bytes[i] > 0 && (!out_is_dev || !out_is_dev[i])) all_dev = false;
  }}
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool ext_capturing =
      (cudaStreamIsCapturing(caller_stream, &cap_status) == cudaSuccess &&
       cap_status != cudaStreamCaptureStatusNone);
  // When Receiver-Band partitioning is active at E > band_edge_cap without an
  // external CSR binding (auto_csr mode), run direct Mode 1 so arbitrary
  // sorted/unsorted/high-degree dst_idx inputs partition or fall back cleanly.
  const bool rb_needs_host_auto_csr =
      (ctx->band_staging_offset > 0ULL && ctx->csr.d_row_ptr == nullptr);
  const bool can_graph =
      !h->graph_disabled && !ext_capturing && !rb_needs_host_auto_csr && (sync >= 0);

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
        if (ctx->band_staging_offset == 0ULL && {prefix}kNumDynSlots > 0) {{
          ctx->has_external_io_patch = true;
        }}
        if (use_internal) {{
          cudaEventRecord(h->sync_ev_out, run_stream);
          cudaStreamWaitEvent(nullptr, h->sync_ev_out, 0);
        }}
        if (sync > 0) {{
          if (cudaStreamSynchronize(use_internal ? run_stream : caller_stream) != cudaSuccess) return -99;
          int lerr = {prefix}cuda_last_error(ctx);
          if (lerr != 0) {{ h->last_error = lerr; return lerr; }}
        }}
        h->last_error = 0;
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
      std::vector<int> zc_in_mask, zc_out_mask;
      std::vector<{prefix}IoPatchEntry> zc_patches;
      bool any_ext_bound = false;
      {prefix}build_zero_copy_plan(
          ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev,
          n_out, out_slots, out_ptrs, out_bytes, out_is_dev,
          zc_in_mask, zc_out_mask, zc_patches, any_ext_bound);
      cudaGraph_t graph = nullptr;
      if (cudaStreamBeginCapture(run_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {{
        int rc_cap = 0;
        {prefix}apply_io_patches(ctx, zc_patches, run_stream);
        rc_cap = {prefix}copy_in_batch_masked(
            ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, zc_in_mask.data(), run_stream);
        if (rc_cap == 0) rc_cap = {prefix}cuda_eval(ctx, run_stream, true, true);
        if (rc_cap == 0) {{
          rc_cap = {prefix}copy_out_batch_masked(
              ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, zc_out_mask.data(), run_stream);
        }}
        {prefix}restore_host_io_offsets(ctx, zc_patches);
        if (cudaStreamEndCapture(run_stream, &graph) == cudaSuccess && graph != nullptr && rc_cap == 0) {{
          cudaGraphExec_t exec = nullptr;
          if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {{
            auto& ge = h->full_graphs[slot];
            ge.exec = exec;
            ge.d_in_descs = nullptr;
            ge.d_out_descs = nullptr;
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
            ctx->has_external_io_patch = any_ext_bound;
            if (use_internal) {{
              cudaEventRecord(h->sync_ev_out, run_stream);
              cudaStreamWaitEvent(nullptr, h->sync_ev_out, 0);
            }}
            if (sync > 0) {{
              if (cudaStreamSynchronize(use_internal ? run_stream : caller_stream) != cudaSuccess) return -99;
              int lerr = {prefix}cuda_last_error(ctx);
              if (lerr != 0) {{ h->last_error = lerr; return lerr; }}
            }}
            h->last_error = 0;
            return 0;
          }}
        }}
        if (graph) cudaGraphDestroy(graph);
        cudaGetLastError();
      }}
    }}

    if (ctx->has_external_io_patch) {{
      {prefix}restore_device_io_offsets(ctx, run_stream);
    }}
    int rc = {prefix}copy_in_batch(ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, run_stream);
    if (rc != 0) {{ h->last_error = rc; return rc; }}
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
      if (rc != 0) {{ h->last_error = rc; return rc; }}
    }}
    rc = {prefix}copy_out_batch(ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, run_stream);
    if (rc != 0) {{ h->last_error = rc; return rc; }}
    if (use_internal) {{
      cudaEventRecord(h->sync_ev_out, run_stream);
      cudaStreamWaitEvent(nullptr, h->sync_ev_out, 0);
    }}
    if (sync > 0) {{
      if (cudaStreamSynchronize(use_internal ? run_stream : caller_stream) != cudaSuccess) return -99;
      int lerr = {prefix}cuda_last_error(ctx);
      if (lerr != 0) {{ h->last_error = lerr; return lerr; }}
    }}
    h->last_error = 0;
    return 0;
  }}

  std::vector<int> zc_in_mask, zc_out_mask;
  std::vector<{prefix}IoPatchEntry> zc_patches;
  bool any_ext_bound = false;
  {prefix}build_zero_copy_plan(
      ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev,
      n_out, out_slots, out_ptrs, out_bytes, out_is_dev,
      zc_in_mask, zc_out_mask, zc_patches, any_ext_bound);
  {prefix}apply_io_patches(ctx, zc_patches, caller_stream);
  int rc = {prefix}copy_in_batch_masked(
      ctx, n_in, in_slots, in_ptrs, in_bytes, in_is_dev, zc_in_mask.data(), caller_stream);
  if (rc != 0) {{
    {prefix}restore_host_io_offsets(ctx, zc_patches);
    h->last_error = rc;
    return rc;
  }}
  rc = {prefix}cuda_eval(ctx, caller_stream, true, sync >= 0);
  if (rc != 0) {{
    {prefix}restore_host_io_offsets(ctx, zc_patches);
    h->last_error = rc;
    return rc;
  }}
  rc = {prefix}copy_out_batch_masked(
      ctx, n_out, out_slots, out_ptrs, out_bytes, out_is_dev, zc_out_mask.data(), caller_stream);
  {prefix}restore_host_io_offsets(ctx, zc_patches);
  ctx->has_external_io_patch = any_ext_bound;
  if (rc != 0) {{ h->last_error = rc; return rc; }}
  if (cudaGetLastError() != cudaSuccess) {{ h->last_error = -97; return -97; }}
  if (sync > 0) {{
    if (cudaStreamSynchronize(caller_stream) != cudaSuccess) {{ h->last_error = -99; return -99; }}
    int lerr = {prefix}cuda_last_error(ctx);
    if (lerr != 0) {{ h->last_error = lerr; return lerr; }}
  }}
  h->last_error = 0;
  return 0;
}}

}}  // namespace

extern "C" {{

void* {prefix}model_create() {{
  auto* ctx = {prefix}cuda_create();
  if (!ctx) return nullptr;
  auto* h = new {prefix}JitHandle();
  h->ctx = ctx;
  const char* env_dis = std::getenv("GQC_DISABLE_JIT_CUDA_GRAPH");
  h->graph_disabled = (env_dis != nullptr && env_dis[0] == '1');
  return static_cast<void*>(h);
}}

void {prefix}model_destroy(void* ptr) {{
  delete static_cast<{prefix}JitHandle*>(ptr);
}}

std::size_t {prefix}model_static_arena_bytes() {{
  return {prefix}kStaticArenaBytes;
}}

std::size_t {prefix}model_dynamic_arena_bytes(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? h->ctx->dynamic_workspace_bytes : 0u;
}}

std::size_t {prefix}model_weights_bytes() {{
  return {prefix}kWeightsBlobBytes;
}}

int {prefix}model_load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  h->invalidate_graphs();
  int rc = {prefix}cuda_load_weights(h->ctx, blob, nbytes);
  h->last_error = rc;
  return rc;
}}

int {prefix}model_load_weights_file(void* ptr, const char* weights_path) {{
  if (!ptr) return -1;
  if ({prefix}kWeightsBlobBytes == 0u) {{
    return {prefix}model_load_weights(ptr, nullptr, 0u);
  }}
  const std::string path =
      (weights_path && weights_path[0] != '\\0')
          ? std::string(weights_path)
          : {prefix}discover_default_weights_path();
  std::vector<unsigned char> blob;
  if (!{prefix}read_file_bytes(path, blob)) return -101;
  return {prefix}model_load_weights(ptr, blob.data(), blob.size());
}}

int {prefix}model_prepare(void* ptr, const std::int32_t* sym_extents, std::size_t n_syms) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  std::vector<std::int64_t> syms64(n_syms);
  for (std::size_t k = 0; k < n_syms; ++k) {{
    if (!sym_extents) return -1;
    syms64[k] = static_cast<std::int64_t>(sym_extents[k]);
  }}
  const void* prev_arena = h->ctx->dynamic_arena;
  std::int64_t dummy = 0;
  const std::int64_t* sp = (n_syms > 0) ? syms64.data() : &dummy;
  int rc = {prefix}cuda_prepare(h->ctx, sp, static_cast<int>(n_syms));
  if (rc != 0 || h->ctx->dynamic_arena != prev_arena) {{
    h->invalidate_graphs();
  }}
  h->last_error = rc;
  return rc;
}}

unsigned char* {prefix}model_slot_ptr(void* ptr, std::size_t slot_id) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? static_cast<unsigned char*>({prefix}cuda_slot_ptr(h->ctx, static_cast<int>(slot_id))) : nullptr;
}}

std::size_t {prefix}model_slot_bytes(void* ptr, std::size_t slot_id) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  return (h && h->ctx) ? {prefix}cuda_slot_bytes(h->ctx, static_cast<int>(slot_id)) : 0u;
}}

const char* {prefix}model_manifest_json() {{
  return {prefix}kManifestJson;
}}

const char* {prefix}model_last_error(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h) return "null model context";
  if (h->last_error == 0) return "";
  static thread_local std::string msg;
  msg = "CUDA model error code " + std::to_string(h->last_error);
  return msg.c_str();
}}

int {prefix}model_run(void* ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  int rc = {prefix}cuda_eval(h->ctx, nullptr, true, true);
  if (rc != 0) {{ h->last_error = rc; return rc; }}
  if (cudaGetLastError() != cudaSuccess) {{ h->last_error = -97; return -97; }}
  if (cudaStreamSynchronize(nullptr) != cudaSuccess) {{ h->last_error = -99; return -99; }}
  int lerr = {prefix}cuda_last_error(h->ctx);
  h->last_error = lerr;
  return lerr;
}}

int {prefix}model_run_device(
    void* ptr,
    std::size_t n_in,
    const std::size_t* in_slots,
    const void* const* in_ptrs,
    const std::size_t* in_bytes,
    const int* in_is_device,
    std::size_t n_out,
    const std::size_t* out_slots,
    void* const* out_ptrs,
    const std::size_t* out_bytes,
    const int* out_is_device,
    void* cuda_stream,
    int sync) {{
  std::vector<int> islots(n_in);
  std::vector<int> oslots(n_out);
  for (std::size_t i = 0; i < n_in; ++i) islots[i] = static_cast<int>(in_slots[i]);
  for (std::size_t j = 0; j < n_out; ++j) oslots[j] = static_cast<int>(out_slots[j]);
  return {prefix}run_bound_impl(
      ptr,
      static_cast<int>(n_in),
      islots.data(),
      in_ptrs,
      in_bytes,
      in_is_device,
      static_cast<int>(n_out),
      oslots.data(),
      out_ptrs,
      out_bytes,
      out_is_device,
      cuda_stream,
      sync);
}}

int {prefix}model_run_bound(
    void* ptr,
    std::size_t n_in,
    const std::size_t* in_slots,
    const void* const* in_ptrs,
    const std::size_t* in_bytes,
    std::size_t n_out,
    const std::size_t* out_slots,
    void* const* out_ptrs,
    const std::size_t* out_bytes) {{
  std::vector<int> in_dev(n_in, 0);
  std::vector<int> out_dev(n_out, 0);
  return {prefix}model_run_device(
      ptr,
      n_in, in_slots, in_ptrs, in_bytes, in_dev.data(),
      n_out, out_slots, out_ptrs, out_bytes, out_dev.data(),
      nullptr, 1);
}}

int {prefix}model_register_external_fn(void* ptr, const char* symbol, void* fn_ptr) {{
  auto* h = static_cast<{prefix}JitHandle*>(ptr);
  if (!h || !h->ctx) return -1;
  int rc = {prefix}cuda_register_external_fn(h->ctx, symbol, fn_ptr);
  if (rc == 0) {{
    h->invalidate_graphs();
  }}
  h->last_error = rc;
  return rc;
}}
{jit_aliases}
}}  // extern "C"
"""


def emit_universal_model_dispatcher_cpp(
    manifest: Mapping[str, typing.Any],
    *,
    prefix: str = "gqc_",
    cpu_prefix: str = "gqc_u_cpu_",
    cuda_prefix: str = "gqc_u_cuda_",
    payload_sym_prefix: str = "gqc_u_",
    default_weights_filename: str = "model.weights.bin",
) -> str:
    """Emit the zero-CUDA-``DT_NEEDED`` generic universal ``<prefix>model_*`` dispatcher.

    Host calls execute natively on the embedded C++17/OpenMP ``<cpu_prefix>model_*``
    runtime with zero GPU VRAM allocation; any device call lazily loads the
    ``.rodata`` ``.incbin`` CUDA payload via Linux ``memfd_create`` (with
    ``mkstemp`` + immediate ``unlink`` fallback) against the same weights blob.
    """
    manifest_lit = _compact_manifest_c_literal(manifest)
    default_w = escape_c_string(default_weights_filename)
    return f"""
// === GenerativeCompiler Generic Universal (CPU + Lazy CUDA) model.h Dispatcher ===
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <new>
#include <string>
#include <vector>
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
extern const unsigned char {payload_sym_prefix}cuda_payload_begin[];
extern const unsigned char {payload_sym_prefix}cuda_payload_end[];
}}

namespace {prefix}universal_model {{

static const char kManifestJson[] = "{manifest_lit}";

static std::string discover_default_weights_path() {{
#if defined(__unix__) || defined(__APPLE__)
  Dl_info dl_info = {{}};
  if (dladdr(reinterpret_cast<const void*>(kManifestJson), &dl_info) != 0 && dl_info.dli_fname) {{
    std::string p(dl_info.dli_fname);
    const std::size_t slash = p.rfind('/');
    const std::size_t dot = p.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) p.resize(dot);
    p += ".weights.bin";
    return p;
  }}
#endif
  return "{default_w}";
}}

static bool read_file_bytes(const std::string& path, std::vector<unsigned char>& out) {{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return false;
  const std::streamoff sz = ifs.tellg();
  if (sz < 0) return false;
  out.resize(static_cast<std::size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
  return true;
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

struct CudaPayloadApi {{
  using create_fn = void* (*)();
  using destroy_fn = void (*)(void*);
  using load_weights_fn = int (*)(void*, const unsigned char*, std::size_t);
  using prepare_fn = int (*)(void*, const std::int32_t*, std::size_t);
  using run_device_fn = int (*)(
      void*, std::size_t, const std::size_t*, const void* const*, const std::size_t*, const int*,
      std::size_t, const std::size_t*, void* const*, const std::size_t*, const int*, void*, int);
  using last_error_fn = const char* (*)(void*);

  std::mutex mu;
  bool attempted = false;
  bool loaded = false;
  void* dl = nullptr;
  int keep_mfd = -1;
  create_fn create = nullptr;
  destroy_fn destroy = nullptr;
  load_weights_fn load_weights = nullptr;
  prepare_fn prepare = nullptr;
  run_device_fn run_device = nullptr;
  last_error_fn last_error = nullptr;
  std::string load_error;

  bool ensure_loaded(std::string& err_out) {{
    std::lock_guard<std::mutex> lock(mu);
    if (attempted) {{
      if (!loaded) err_out = load_error;
      return loaded;
    }}
    attempted = true;
    const unsigned char* beg = {payload_sym_prefix}cuda_payload_begin;
    const unsigned char* end = {payload_sym_prefix}cuda_payload_end;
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
      const int mfd = static_cast<int>(::syscall(SYS_memfd_create, "gqc_model_cuda_payload", MFD_CLOEXEC));
      if (mfd >= 0) {{
        if (write_all_fd(mfd, beg, payload_len)) {{
          const std::string proc_path = "/proc/self/fd/" + std::to_string(mfd);
          handle = ::dlopen(proc_path.c_str(), RTLD_NOW | RTLD_LOCAL);
          if (handle) {{
            kept_fd = mfd;
          }} else {{
            const char* e = ::dlerror();
            first_err = e ? std::string(e) : "dlopen(memfd) failed";
            if (first_err.find("cannot open shared object file") != std::string::npos &&
                first_err.find("/proc/self/fd/") == std::string::npos) {{
              try_mkstemp = false;
            }}
            ::close(mfd);
          }}
        }} else {{
          ::close(mfd);
        }}
      }}
    }}
#endif
#if defined(__unix__) || defined(__APPLE__)
    if (!handle && try_mkstemp) {{
      const char* tmpdir = std::getenv("TMPDIR");
      if (!tmpdir || !tmpdir[0]) tmpdir = "/tmp";
      std::string tmpl = std::string(tmpdir) + "/gqc_model_cuda_XXXXXX.so";
      std::vector<char> buf(tmpl.begin(), tmpl.end());
      buf.push_back('\\0');
      const int fd = ::mkstemps(buf.data(), 3);
      if (fd >= 0) {{
        (void)::fchmod(fd, 0700);
        const bool ok = write_all_fd(fd, beg, payload_len);
        ::close(fd);
        if (ok) {{
          handle = ::dlopen(buf.data(), RTLD_NOW | RTLD_LOCAL);
          if (!handle && first_err.empty()) {{
            const char* e = ::dlerror();
            first_err = e ? std::string(e) : "dlopen(tmp) failed";
          }}
        }}
        ::unlink(buf.data());
      }}
    }}
#endif
    if (!handle) {{
      load_error = "Failed to load embedded CUDA payload: " +
                   (first_err.empty() ? std::string("unknown dlopen error") : first_err);
      err_out = load_error;
      return false;
    }}
#if defined(__unix__) || defined(__APPLE__)
    create = reinterpret_cast<create_fn>(::dlsym(handle, "{cuda_prefix}model_create"));
    destroy = reinterpret_cast<destroy_fn>(::dlsym(handle, "{cuda_prefix}model_destroy"));
    load_weights = reinterpret_cast<load_weights_fn>(::dlsym(handle, "{cuda_prefix}model_load_weights"));
    prepare = reinterpret_cast<prepare_fn>(::dlsym(handle, "{cuda_prefix}model_prepare"));
    run_device = reinterpret_cast<run_device_fn>(::dlsym(handle, "{cuda_prefix}model_run_device"));
    last_error = reinterpret_cast<last_error_fn>(::dlsym(handle, "{cuda_prefix}model_last_error"));
#endif
    if (!create || !destroy || !load_weights || !prepare || !run_device) {{
      load_error = "Embedded CUDA payload missing required {cuda_prefix}model_* symbols.";
#if defined(__unix__) || defined(__APPLE__)
      ::dlclose(handle);
      if (kept_fd >= 0) ::close(kept_fd);
#endif
      err_out = load_error;
      return false;
    }}
    dl = handle;
    keep_mfd = kept_fd;
    loaded = true;
    return true;
  }}
}};

static CudaPayloadApi& payload_api() {{
  static CudaPayloadApi* api = new CudaPayloadApi();
  return *api;
}}

struct UniversalContext {{
  void* cpu_ctx = nullptr;
  void* cuda_ctx = nullptr;
  std::mutex cuda_mu;
  std::vector<unsigned char> weights_cache;
  bool weights_loaded = false;
  std::vector<std::int32_t> prepared_syms;
  bool prepared = false;
  bool cuda_prepared = false;
  std::string last_error;

  bool ensure_cuda_ready() {{
    std::lock_guard<std::mutex> lock(cuda_mu);
    auto& api = payload_api();
    if (!api.ensure_loaded(last_error)) return false;
    if (!cuda_ctx) {{
      cuda_ctx = api.create();
      if (!cuda_ctx) {{
        last_error = "Embedded CUDA payload model_create() failed.";
        return false;
      }}
      if (weights_loaded) {{
        const int rc = api.load_weights(
            cuda_ctx,
            weights_cache.empty() ? nullptr : weights_cache.data(),
            weights_cache.size());
        if (rc != 0) {{
          last_error = "Embedded CUDA payload model_load_weights() failed with code " + std::to_string(rc);
          api.destroy(cuda_ctx);
          cuda_ctx = nullptr;
          return false;
        }}
      }}
      cuda_prepared = false;
    }}
    if (prepared && !cuda_prepared) {{
      const int rc = api.prepare(
          cuda_ctx,
          prepared_syms.empty() ? nullptr : prepared_syms.data(),
          prepared_syms.size());
      if (rc != 0) {{
        last_error = "Embedded CUDA payload model_prepare() failed with code " + std::to_string(rc);
        return false;
      }}
      cuda_prepared = true;
    }}
    return true;
  }}

  ~UniversalContext() {{
    if (cuda_ctx) {{
      auto& api = payload_api();
      if (api.loaded && api.destroy) api.destroy(cuda_ctx);
      cuda_ctx = nullptr;
    }}
    if (cpu_ctx) {{
      {cpu_prefix}model_destroy(cpu_ctx);
      cpu_ctx = nullptr;
    }}
  }}
}};

}}  // namespace {prefix}universal_model

extern "C" {{

void* {prefix}model_create() {{
  void* c = {cpu_prefix}model_create();
  if (!c) return nullptr;
  auto* ctx = new (std::nothrow) {prefix}universal_model::UniversalContext();
  if (!ctx) {{
    {cpu_prefix}model_destroy(c);
    return nullptr;
  }}
  ctx->cpu_ctx = c;
  return static_cast<void*>(ctx);
}}

void {prefix}model_destroy(void* ptr) {{
  delete static_cast<{prefix}universal_model::UniversalContext*>(ptr);
}}

std::size_t {prefix}model_static_arena_bytes() {{
  return {cpu_prefix}model_static_arena_bytes();
}}

std::size_t {prefix}model_dynamic_arena_bytes(void* ptr) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  return (ctx && ctx->cpu_ctx) ? {cpu_prefix}model_dynamic_arena_bytes(ctx->cpu_ctx) : 0u;
}}

std::size_t {prefix}model_weights_bytes() {{
  return {cpu_prefix}model_weights_bytes();
}}

int {prefix}model_load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  const int rc = {cpu_prefix}model_load_weights(ctx->cpu_ctx, blob, nbytes);
  if (rc != 0) {{
    ctx->last_error = "CPU model_load_weights failed with code " + std::to_string(rc);
    return rc;
  }}
  if (blob && nbytes > 0u) {{
    ctx->weights_cache.assign(blob, blob + nbytes);
  }} else {{
    ctx->weights_cache.clear();
  }}
  ctx->weights_loaded = true;
  if (ctx->cuda_ctx) {{
    auto& api = {prefix}universal_model::payload_api();
    if (api.loaded && api.load_weights) {{
      const int crc = api.load_weights(ctx->cuda_ctx, blob, nbytes);
      if (crc != 0) {{
        ctx->last_error = "CUDA model_load_weights failed with code " + std::to_string(crc);
        return crc;
      }}
    }}
  }}
  ctx->last_error.clear();
  return 0;
}}

int {prefix}model_load_weights_file(void* ptr, const char* weights_path) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  const std::size_t expected = {cpu_prefix}model_weights_bytes();
  if (expected == 0u) {{
    return {prefix}model_load_weights(ptr, nullptr, 0u);
  }}
  const std::string path =
      (weights_path && weights_path[0] != '\\0')
          ? std::string(weights_path)
          : {prefix}universal_model::discover_default_weights_path();
  std::vector<unsigned char> blob;
  if (!{prefix}universal_model::read_file_bytes(path, blob)) {{
    ctx->last_error = "Failed to read weights file: " + path;
    return -101;
  }}
  return {prefix}model_load_weights(ptr, blob.data(), blob.size());
}}

int {prefix}model_prepare(void* ptr, const std::int32_t* sym_extents, std::size_t n_syms) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  const int rc = {cpu_prefix}model_prepare(ctx->cpu_ctx, sym_extents, n_syms);
  if (rc != 0) {{
    ctx->last_error = "CPU model_prepare failed with code " + std::to_string(rc);
    return rc;
  }}
  if (sym_extents && n_syms > 0u) {{
    ctx->prepared_syms.assign(sym_extents, sym_extents + n_syms);
  }} else {{
    ctx->prepared_syms.clear();
  }}
  ctx->prepared = true;
  ctx->cuda_prepared = false;
  ctx->last_error.clear();
  return 0;
}}

unsigned char* {prefix}model_slot_ptr(void* ptr, std::size_t slot_id) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  return (ctx && ctx->cpu_ctx) ? {cpu_prefix}model_slot_ptr(ctx->cpu_ctx, slot_id) : nullptr;
}}

std::size_t {prefix}model_slot_bytes(void* ptr, std::size_t slot_id) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  return (ctx && ctx->cpu_ctx) ? {cpu_prefix}model_slot_bytes(ctx->cpu_ctx, slot_id) : 0u;
}}

const char* {prefix}model_manifest_json() {{
  return {prefix}universal_model::kManifestJson;
}}

const char* {prefix}model_last_error(void* ptr) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx) return "null model context";
  return ctx->last_error.c_str();
}}

int {prefix}model_run(void* ptr) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  const int rc = {cpu_prefix}model_run(ctx->cpu_ctx);
  if (rc != 0) ctx->last_error = "CPU model_run failed with code " + std::to_string(rc);
  else ctx->last_error.clear();
  return rc;
}}

int {prefix}model_run_bound(
    void* ptr,
    std::size_t n_in,
    const std::size_t* in_slots,
    const void* const* in_ptrs,
    const std::size_t* in_bytes,
    std::size_t n_out,
    const std::size_t* out_slots,
    void* const* out_ptrs,
    const std::size_t* out_bytes) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  const int rc = {cpu_prefix}model_run_bound(
      ctx->cpu_ctx, n_in, in_slots, in_ptrs, in_bytes, n_out, out_slots, out_ptrs, out_bytes);
  if (rc != 0) ctx->last_error = "CPU model_run_bound failed with code " + std::to_string(rc);
  else ctx->last_error.clear();
  return rc;
}}

int {prefix}model_run_device(
    void* ptr,
    std::size_t n_in,
    const std::size_t* in_slots,
    const void* const* in_ptrs,
    const std::size_t* in_bytes,
    const int* in_is_device,
    std::size_t n_out,
    const std::size_t* out_slots,
    void* const* out_ptrs,
    const std::size_t* out_bytes,
    const int* out_is_device,
    void* cuda_stream,
    int sync) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  bool any_dev = false;
  for (std::size_t i = 0; i < n_in; ++i) {{
    if (in_is_device && in_is_device[i] != 0) {{ any_dev = true; break; }}
  }}
  for (std::size_t j = 0; j < n_out && !any_dev; ++j) {{
    if (out_is_device && out_is_device[j] != 0) {{ any_dev = true; break; }}
  }}
  if (!any_dev) {{
    return {prefix}model_run_bound(
        ptr, n_in, in_slots, in_ptrs, in_bytes, n_out, out_slots, out_ptrs, out_bytes);
  }}
  if (!ctx->ensure_cuda_ready()) return -50;
  auto& api = {prefix}universal_model::payload_api();
  const int rc = api.run_device(
      ctx->cuda_ctx,
      n_in, in_slots, in_ptrs, in_bytes, in_is_device,
      n_out, out_slots, out_ptrs, out_bytes, out_is_device,
      cuda_stream, sync);
  if (rc != 0) {{
    const char* sub = (api.last_error && ctx->cuda_ctx) ? api.last_error(ctx->cuda_ctx) : "";
    ctx->last_error = (sub && sub[0]) ? std::string(sub)
                                      : ("CUDA model_run_device failed with code " + std::to_string(rc));
  }} else {{
    ctx->last_error.clear();
  }}
  return rc;
}}

int {prefix}model_register_external_fn(void* ptr, const char* symbol, void* fn_ptr) {{
  auto* ctx = static_cast<{prefix}universal_model::UniversalContext*>(ptr);
  if (!ctx || !ctx->cpu_ctx) return -1;
  const int rc = {cpu_prefix}model_register_external_fn(ctx->cpu_ctx, symbol, fn_ptr);
  if (rc != 0) ctx->last_error = "CPU model_register_external_fn failed with code " + std::to_string(rc);
  else ctx->last_error.clear();
  return rc;
}}

}}  // extern "C"
"""


__all__ = [
    "build_linker_version_script",
    "build_payload_incbin_asm",
    "emit_cpu_model_abi_extras",
    "emit_cuda_model_abi_shim",
    "emit_universal_model_dispatcher_cpp",
    "escape_c_string",
    "generic_model_exported_symbols",
]
