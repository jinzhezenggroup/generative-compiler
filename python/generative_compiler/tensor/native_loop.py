"""Native C++17 and CUDA Graph resident loop compilation for ScanProgram and WhileLoopProgram.

Eliminates per-step Python/ctypes round-trips and host-device synchronization by
lowering the loop driver itself into compiled C++17 (CPU) or CUDA (with CUDA
Graph body capture for ``ScanProgram`` and CUDA 12.4 device-side
``cudaGraphConditionalHandle`` ``WHILE`` graphs for ``WhileLoopProgram``).

This unlocks zero-host-overhead multi-step execution for:
- Molecular dynamics Verlet integration + device-side skin checks;
- SHAKE / RATTLE / LINCS bond constraint iterations;
- Quantum chemistry SCF / DIIS / SP2 purification loops;
- Neural ODE / recurrent scientific rollouts.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import shutil
import subprocess
import threading
import typing
from pathlib import Path

import numpy as np

from generative_compiler.common.cuda_target import normalize_cuda_architecture
from generative_compiler.common.paths import asset_path

from .control_flow import (
    ScanExecutionResult,
    ScanProgram,
    WhileExecutionResult,
    WhileLoopProgram,
    _infer_scan_length,
)
from .dynamic_compile import DEFAULT_DYNAMIC_SCHEDULE, compile_dynamic_program
from .native_jit import (
    _cuda_extern_c_shim,
    _default_cache_dir,
    _dtype_to_numpy,
    _find_cxx_compiler,
    _find_nvcc,
    _load_cdll,
    _resolve_nvcc_arch_flags,
)

if typing.TYPE_CHECKING:
    from collections.abc import Mapping


def _atomic_build_multi_tu_shared(
    *,
    sources: Mapping[str, str],
    build_key: str,
    cache_dir: Path,
    compile_cmd_fn: typing.Callable[[list[Path], Path], list[str]],
) -> Path:
    """Compile multiple translation units into one shared library atomically."""
    so_path = cache_dir / f"gc_loop_{build_key}.so"
    if so_path.is_file():
        return so_path
    pid_tid = f"{os.getpid()}_{threading.get_ident()}"
    stage_dir = cache_dir / f".stage_loop_{build_key}_{pid_tid}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp_so = stage_dir / "module.so"
    try:
        src_paths: list[Path] = []
        for fname, content in sources.items():
            p = stage_dir / fname
            p.write_text(content, encoding="utf-8")
            src_paths.append(p)
        cmd = compile_cmd_fn(src_paths, tmp_so)
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=240
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Resident loop compilation failed (exit {proc.returncode}):\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stderr:\n{proc.stderr[-4000:]}"
            )
        os.replace(tmp_so, so_path)
        return so_path
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _slot_maps(
    manifest: dict[str, typing.Any],
) -> tuple[dict[str, int], dict[str, int]]:
    dyn_in = manifest.get("dynamic_inputs", {})
    out_meta = manifest.get("outputs", {})
    in_slots = {str(name): int(info["slot"]) for name, info in dyn_in.items()}
    out_slots = {str(name): int(info["slot"]) for name, info in out_meta.items()}
    return in_slots, out_slots


def _cpu_scan_driver_source(prefix: str) -> str:
    return f"""
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {{
void* {prefix}model_create();
void {prefix}model_destroy(void*);
int {prefix}model_load_weights(void*, const void*, std::size_t);
int {prefix}model_prepare(void*, const std::int32_t*, std::size_t);
unsigned char* {prefix}model_slot_ptr(void*, std::size_t);
int {prefix}model_run(void*);

int gc_resident_scan_cpu(
    void* ctx,
    std::int64_t T,
    int n_carry,
    const int* carry_in_slots,
    const int* carry_out_slots,
    const std::size_t* carry_bytes,
    const void* const* carry_init_ptrs,
    void* const* carry_final_ptrs,
    int n_xs,
    const int* xs_in_slots,
    const std::size_t* xs_step_bytes,
    const void* const* xs_ptrs,
    int n_ys,
    const int* ys_out_slots,
    const std::size_t* ys_step_bytes,
    void* const* ys_ptrs,
    int n_params,
    const int* param_in_slots,
    const std::size_t* param_bytes,
    const void* const* param_ptrs) {{
  if (!ctx || T < 0) return -1;
  for (int p = 0; p < n_params; ++p) {{
    if (param_in_slots[p] < 0 || param_bytes[p] == 0) continue;
    unsigned char* dst = {prefix}model_slot_ptr(ctx, static_cast<std::size_t>(param_in_slots[p]));
    if (!dst) return -2;
    std::memcpy(dst, param_ptrs[p], param_bytes[p]);
  }}
  // Stage carry states in a flat contiguous buffer so simultaneous carry swaps never alias.
  std::size_t total_carry = 0;
  for (int c = 0; c < n_carry; ++c) total_carry += carry_bytes[c];
  std::vector<unsigned char> carry_stage(total_carry > 0 ? total_carry : 1);
  std::vector<std::size_t> carry_offs(static_cast<std::size_t>(n_carry), 0);
  {{
    std::size_t off = 0;
    for (int c = 0; c < n_carry; ++c) {{
      carry_offs[static_cast<std::size_t>(c)] = off;
      if (carry_bytes[c] > 0) {{
        std::memcpy(carry_stage.data() + off, carry_init_ptrs[c], carry_bytes[c]);
      }}
      off += carry_bytes[c];
    }}
  }}
  for (std::int64_t t = 0; t < T; ++t) {{
    for (int c = 0; c < n_carry; ++c) {{
      if (carry_in_slots[c] < 0 || carry_bytes[c] == 0) continue;
      unsigned char* dst = {prefix}model_slot_ptr(ctx, static_cast<std::size_t>(carry_in_slots[c]));
      if (!dst) return -3;
      std::memcpy(dst, carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c]);
    }}
    for (int k = 0; k < n_xs; ++k) {{
      if (xs_in_slots[k] < 0 || xs_step_bytes[k] == 0) continue;
      unsigned char* dst = {prefix}model_slot_ptr(ctx, static_cast<std::size_t>(xs_in_slots[k]));
      if (!dst) return -4;
      const unsigned char* src = static_cast<const unsigned char*>(xs_ptrs[k]) + static_cast<std::size_t>(t) * xs_step_bytes[k];
      std::memcpy(dst, src, xs_step_bytes[k]);
    }}
    int rc = {prefix}model_run(ctx);
    if (rc != 0) return rc;
    for (int m = 0; m < n_ys; ++m) {{
      if (ys_out_slots[m] < 0 || ys_step_bytes[m] == 0) continue;
      const unsigned char* src = {prefix}model_slot_ptr(ctx, static_cast<std::size_t>(ys_out_slots[m]));
      if (!src) return -5;
      unsigned char* dst = static_cast<unsigned char*>(ys_ptrs[m]) + static_cast<std::size_t>(t) * ys_step_bytes[m];
      std::memcpy(dst, src, ys_step_bytes[m]);
    }}
    for (int c = 0; c < n_carry; ++c) {{
      if (carry_bytes[c] == 0) continue;
      const unsigned char* src = {prefix}model_slot_ptr(ctx, static_cast<std::size_t>(carry_out_slots[c]));
      if (!src) return -6;
      std::memcpy(carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], src, carry_bytes[c]);
    }}
  }}
  for (int c = 0; c < n_carry; ++c) {{
    if (carry_bytes[c] > 0) {{
      std::memcpy(carry_final_ptrs[c], carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c]);
    }}
  }}
  return 0;
}}

}}  // extern "C"
"""


def _cuda_scan_driver_source(prefix: str) -> str:
    return f"""
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

extern "C" {{
void* {prefix}jit_create();
void {prefix}jit_destroy(void*);
int {prefix}jit_load_weights(void*, const void*, std::size_t);
int {prefix}jit_prepare(void*, const std::int64_t*, int);
void* {prefix}jit_slot_ptr(void*, int);
int {prefix}jit_reset_err(void*, void*);
int {prefix}jit_run(void*, void*, int);
int {prefix}jit_sync(void*, void*);

int gc_resident_scan_cuda(
    void* ctx,
    std::int64_t T,
    int n_carry,
    const int* carry_in_slots,
    const int* carry_out_slots,
    const std::size_t* carry_bytes,
    const void* const* carry_init_ptrs,
    void* const* carry_final_ptrs,
    int n_xs,
    const int* xs_in_slots,
    const std::size_t* xs_step_bytes,
    const void* const* xs_ptrs,
    int n_ys,
    const int* ys_out_slots,
    const std::size_t* ys_step_bytes,
    void* const* ys_ptrs,
    int n_params,
    const int* param_in_slots,
    const std::size_t* param_bytes,
    const void* const* param_ptrs,
    int use_cuda_graph,
    int* out_used_graph) {{
  if (out_used_graph) *out_used_graph = 0;
  if (!ctx || T < 0) return -1;
  cudaStream_t stream = nullptr;
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return -10;

  // Upload static params once.
  for (int p = 0; p < n_params; ++p) {{
    if (param_in_slots[p] < 0 || param_bytes[p] == 0) continue;
    void* dst = {prefix}jit_slot_ptr(ctx, param_in_slots[p]);
    if (!dst) {{ cudaStreamDestroy(stream); return -2; }}
    if (cudaMemcpyAsync(dst, param_ptrs[p], param_bytes[p], cudaMemcpyHostToDevice, stream) != cudaSuccess) {{
      cudaStreamDestroy(stream); return -11;
    }}
  }}

  // Device carry staging buffer so carry swaps never alias.
  std::size_t total_carry = 0;
  for (int c = 0; c < n_carry; ++c) total_carry += (carry_bytes[c] + 255ULL) & ~255ULL;
  uint8_t* d_carry = nullptr;
  if (total_carry > 0) {{
    if (cudaMalloc(&d_carry, total_carry) != cudaSuccess) {{ cudaStreamDestroy(stream); return -12; }}
  }}
  std::vector<std::size_t> carry_offs(static_cast<std::size_t>(n_carry), 0);
  {{
    std::size_t off = 0;
    for (int c = 0; c < n_carry; ++c) {{
      carry_offs[static_cast<std::size_t>(c)] = off;
      if (carry_bytes[c] > 0) {{
        if (cudaMemcpyAsync(d_carry + off, carry_init_ptrs[c], carry_bytes[c], cudaMemcpyHostToDevice, stream) != cudaSuccess) {{
          if (d_carry) cudaFree(d_carry);
          cudaStreamDestroy(stream); return -13;
        }}
      }}
      off += (carry_bytes[c] + 255ULL) & ~255ULL;
    }}
  }}

  // Upload full xs arrays once to device and allocate device ys arrays once.
  std::vector<uint8_t*> d_xs(static_cast<std::size_t>(n_xs), nullptr);
  std::vector<uint8_t*> d_ys(static_cast<std::size_t>(n_ys), nullptr);
  auto cleanup = [&]() {{
    for (auto* p : d_xs) if (p) cudaFree(p);
    for (auto* p : d_ys) if (p) cudaFree(p);
    if (d_carry) cudaFree(d_carry);
    cudaStreamDestroy(stream);
  }};
  for (int k = 0; k < n_xs; ++k) {{
    const std::size_t nb = static_cast<std::size_t>(T) * xs_step_bytes[k];
    if (nb > 0) {{
      if (cudaMalloc(&d_xs[static_cast<std::size_t>(k)], nb) != cudaSuccess ||
          cudaMemcpyAsync(d_xs[static_cast<std::size_t>(k)], xs_ptrs[k], nb, cudaMemcpyHostToDevice, stream) != cudaSuccess) {{
        cleanup(); return -14;
      }}
    }}
  }}
  for (int m = 0; m < n_ys; ++m) {{
    const std::size_t nb = static_cast<std::size_t>(T) * ys_step_bytes[m];
    if (nb > 0) {{
      if (cudaMalloc(&d_ys[static_cast<std::size_t>(m)], nb) != cudaSuccess) {{
        cleanup(); return -15;
      }}
    }}
  }}

  // Try capturing the body step into a CUDA Graph once (after 1 warm-up step if T >= 2).
  cudaGraph_t body_graph = nullptr;
  cudaGraphExec_t body_exec = nullptr;
  bool graph_ready = false;

  // Reset sticky linalg error flag once before iterating over t = 0..T-1.
  if ({prefix}jit_reset_err(ctx, stream) != 0) {{ cleanup(); return -17; }}
  for (std::int64_t t = 0; t < T; ++t) {{
    for (int c = 0; c < n_carry; ++c) {{
      if (carry_in_slots[c] < 0 || carry_bytes[c] == 0) continue;
      void* dst = {prefix}jit_slot_ptr(ctx, carry_in_slots[c]);
      if (!dst) {{ if (body_exec) cudaGraphExecDestroy(body_exec); if (body_graph) cudaGraphDestroy(body_graph); cleanup(); return -3; }}
      cudaMemcpyAsync(dst, d_carry + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c], cudaMemcpyDeviceToDevice, stream);
    }}
    for (int k = 0; k < n_xs; ++k) {{
      if (xs_in_slots[k] < 0 || xs_step_bytes[k] == 0) continue;
      void* dst = {prefix}jit_slot_ptr(ctx, xs_in_slots[k]);
      if (!dst) {{ if (body_exec) cudaGraphExecDestroy(body_exec); if (body_graph) cudaGraphDestroy(body_graph); cleanup(); return -4; }}
      cudaMemcpyAsync(dst, d_xs[static_cast<std::size_t>(k)] + static_cast<std::size_t>(t) * xs_step_bytes[k],
                      xs_step_bytes[k], cudaMemcpyDeviceToDevice, stream);
    }}

    if (use_cuda_graph && !graph_ready && t == 1 && T >= 2) {{
      // Capture body execution into a reusable CUDA Graph for steps t=1..T-1.
      if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {{
        int rc_cap = {prefix}jit_run(ctx, stream, -1);
        cudaError_t end_st = cudaStreamEndCapture(stream, &body_graph);
        if (rc_cap == 0 && end_st == cudaSuccess && body_graph != nullptr) {{
          if (cudaGraphInstantiate(&body_exec, body_graph, nullptr, nullptr, 0) == cudaSuccess) {{
            graph_ready = true;
            if (out_used_graph) *out_used_graph = 1;
          }} else {{
            cudaGraphDestroy(body_graph);
            body_graph = nullptr;
          }}
        }} else {{
          if (body_graph) {{ cudaGraphDestroy(body_graph); body_graph = nullptr; }}
          cudaGetLastError();
        }}
      }}
    }}

    if (graph_ready) {{
      if (cudaGraphLaunch(body_exec, stream) != cudaSuccess) {{
        cudaGraphExecDestroy(body_exec); cudaGraphDestroy(body_graph); cleanup(); return -16;
      }}
    }} else {{
      int rc = {prefix}jit_run(ctx, stream, -1);
      if (rc != 0) {{
        if (body_exec) cudaGraphExecDestroy(body_exec);
        if (body_graph) cudaGraphDestroy(body_graph);
        cleanup(); return rc;
      }}
    }}

    for (int m = 0; m < n_ys; ++m) {{
      if (ys_out_slots[m] < 0 || ys_step_bytes[m] == 0) continue;
      void* src = {prefix}jit_slot_ptr(ctx, ys_out_slots[m]);
      if (!src) {{ if (body_exec) cudaGraphExecDestroy(body_exec); if (body_graph) cudaGraphDestroy(body_graph); cleanup(); return -5; }}
      cudaMemcpyAsync(d_ys[static_cast<std::size_t>(m)] + static_cast<std::size_t>(t) * ys_step_bytes[m],
                      src, ys_step_bytes[m], cudaMemcpyDeviceToDevice, stream);
    }}
    for (int c = 0; c < n_carry; ++c) {{
      if (carry_bytes[c] == 0) continue;
      void* src = {prefix}jit_slot_ptr(ctx, carry_out_slots[c]);
      if (!src) {{ if (body_exec) cudaGraphExecDestroy(body_exec); if (body_graph) cudaGraphDestroy(body_graph); cleanup(); return -6; }}
      cudaMemcpyAsync(d_carry + carry_offs[static_cast<std::size_t>(c)], src, carry_bytes[c], cudaMemcpyDeviceToDevice, stream);
    }}
  }}

  // Copy final carry and ys back to host once.
  for (int c = 0; c < n_carry; ++c) {{
    if (carry_bytes[c] > 0) {{
      cudaMemcpyAsync(carry_final_ptrs[c], d_carry + carry_offs[static_cast<std::size_t>(c)],
                      carry_bytes[c], cudaMemcpyDeviceToHost, stream);
    }}
  }}
  for (int m = 0; m < n_ys; ++m) {{
    const std::size_t nb = static_cast<std::size_t>(T) * ys_step_bytes[m];
    if (nb > 0) {{
      cudaMemcpyAsync(ys_ptrs[m], d_ys[static_cast<std::size_t>(m)], nb, cudaMemcpyDeviceToHost, stream);
    }}
  }}
  int sync_rc = {prefix}jit_sync(ctx, stream);
  if (body_exec) cudaGraphExecDestroy(body_exec);
  if (body_graph) cudaGraphDestroy(body_graph);
  cleanup();
  return sync_rc;
}}

}}  // extern "C"
"""


def _cpu_while_driver_source(cond_prefix: str, body_prefix: str) -> str:
    return f"""
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {{
void* {cond_prefix}model_create();
void {cond_prefix}model_destroy(void*);
int {cond_prefix}model_load_weights(void*, const void*, std::size_t);
int {cond_prefix}model_prepare(void*, const std::int32_t*, std::size_t);
unsigned char* {cond_prefix}model_slot_ptr(void*, std::size_t);
int {cond_prefix}model_run(void*);

void* {body_prefix}model_create();
void {body_prefix}model_destroy(void*);
int {body_prefix}model_load_weights(void*, const void*, std::size_t);
int {body_prefix}model_prepare(void*, const std::int32_t*, std::size_t);
unsigned char* {body_prefix}model_slot_ptr(void*, std::size_t);
int {body_prefix}model_run(void*);

int gc_resident_while_cpu(
    void* cond_ctx,
    void* body_ctx,
    int max_steps,
    int cond_out_slot,
    int n_carry,
    const int* cond_carry_in_slots,
    const int* body_carry_in_slots,
    const int* body_carry_out_slots,
    const std::size_t* carry_bytes,
    const void* const* carry_init_ptrs,
    void* const* carry_final_ptrs,
    int n_params,
    const int* cond_param_slots,
    const int* body_param_slots,
    const std::size_t* param_bytes,
    const void* const* param_ptrs,
    int* out_steps,
    int* out_converged) {{
  if (!cond_ctx || !body_ctx || max_steps < 0) return -1;
  for (int p = 0; p < n_params; ++p) {{
    if (param_bytes[p] == 0) continue;
    if (cond_param_slots[p] >= 0) {{
      unsigned char* dst = {cond_prefix}model_slot_ptr(cond_ctx, static_cast<std::size_t>(cond_param_slots[p]));
      if (!dst) return -2;
      std::memcpy(dst, param_ptrs[p], param_bytes[p]);
    }}
    if (body_param_slots[p] >= 0) {{
      unsigned char* dst = {body_prefix}model_slot_ptr(body_ctx, static_cast<std::size_t>(body_param_slots[p]));
      if (!dst) return -2;
      std::memcpy(dst, param_ptrs[p], param_bytes[p]);
    }}
  }}
  std::size_t total_carry = 0;
  for (int c = 0; c < n_carry; ++c) total_carry += carry_bytes[c];
  std::vector<unsigned char> carry_stage(total_carry > 0 ? total_carry : 1);
  std::vector<std::size_t> carry_offs(static_cast<std::size_t>(n_carry), 0);
  {{
    std::size_t off = 0;
    for (int c = 0; c < n_carry; ++c) {{
      carry_offs[static_cast<std::size_t>(c)] = off;
      if (carry_bytes[c] > 0) std::memcpy(carry_stage.data() + off, carry_init_ptrs[c], carry_bytes[c]);
      off += carry_bytes[c];
    }}
  }}
  int steps = 0;
  int converged = 0;
  while (steps < max_steps) {{
    for (int c = 0; c < n_carry; ++c) {{
      if (cond_carry_in_slots[c] < 0 || carry_bytes[c] == 0) continue;
      unsigned char* dst = {cond_prefix}model_slot_ptr(cond_ctx, static_cast<std::size_t>(cond_carry_in_slots[c]));
      if (!dst) return -3;
      std::memcpy(dst, carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c]);
    }}
    int rc = {cond_prefix}model_run(cond_ctx);
    if (rc != 0) return rc;
    const unsigned char* cptr = {cond_prefix}model_slot_ptr(cond_ctx, static_cast<std::size_t>(cond_out_slot));
    if (!cptr) return -4;
    if (*cptr == 0) {{
      converged = 1;
      break;
    }}
    for (int c = 0; c < n_carry; ++c) {{
      if (body_carry_in_slots[c] < 0 || carry_bytes[c] == 0) continue;
      unsigned char* dst = {body_prefix}model_slot_ptr(body_ctx, static_cast<std::size_t>(body_carry_in_slots[c]));
      if (!dst) return -5;
      std::memcpy(dst, carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c]);
    }}
    rc = {body_prefix}model_run(body_ctx);
    if (rc != 0) return rc;
    for (int c = 0; c < n_carry; ++c) {{
      if (carry_bytes[c] == 0) continue;
      const unsigned char* src = {body_prefix}model_slot_ptr(body_ctx, static_cast<std::size_t>(body_carry_out_slots[c]));
      if (!src) return -6;
      std::memcpy(carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], src, carry_bytes[c]);
    }}
    ++steps;
  }}
  for (int c = 0; c < n_carry; ++c) {{
    if (carry_bytes[c] > 0) {{
      std::memcpy(carry_final_ptrs[c], carry_stage.data() + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c]);
    }}
  }}
  if (out_steps) *out_steps = steps;
  if (out_converged) *out_converged = converged;
  return 0;
}}

}}  // extern "C"
"""


def _cuda_while_driver_source(cond_prefix: str, body_prefix: str) -> str:
    return f"""
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {{

#if CUDART_VERSION >= 12040
__global__ void gc_while_cond_update_kernel(
    const uint8_t* __restrict__ cond_flag,
    int* __restrict__ d_state,  // [0] = steps, [1] = converged
    int max_steps,
    int increment_step,
    cudaGraphConditionalHandle handle) {{
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (increment_step) {{
    d_state[0] += 1;
  }}
  const int cur_steps = d_state[0];
  const bool keep_going = (*cond_flag != 0) && (cur_steps < max_steps);
  // Match CPU/reference semantics: only mark converged when cond became false
  // before exhausting max_steps (not when stopping at cur_steps == max_steps).
  if (*cond_flag == 0 && (!increment_step || cur_steps < max_steps)) {{
    d_state[1] = 1;
  }}
  cudaGraphSetConditional(handle, keep_going ? 1u : 0u);
}}
#endif

}}  // namespace

extern "C" {{
void* {cond_prefix}jit_create();
void {cond_prefix}jit_destroy(void*);
int {cond_prefix}jit_load_weights(void*, const void*, std::size_t);
int {cond_prefix}jit_prepare(void*, const std::int64_t*, int);
void* {cond_prefix}jit_slot_ptr(void*, int);
int {cond_prefix}jit_reset_err(void*, void*);
int {cond_prefix}jit_run(void*, void*, int);
int {cond_prefix}jit_sync(void*, void*);

void* {body_prefix}jit_create();
void {body_prefix}jit_destroy(void*);
int {body_prefix}jit_load_weights(void*, const void*, std::size_t);
int {body_prefix}jit_prepare(void*, const std::int64_t*, int);
void* {body_prefix}jit_slot_ptr(void*, int);
int {body_prefix}jit_reset_err(void*, void*);
int {body_prefix}jit_run(void*, void*, int);
int {body_prefix}jit_sync(void*, void*);

int gc_resident_while_cuda(
    void* cond_ctx,
    void* body_ctx,
    int max_steps,
    int cond_out_slot,
    int n_carry,
    const int* cond_carry_in_slots,
    const int* body_carry_in_slots,
    const int* body_carry_out_slots,
    const std::size_t* carry_bytes,
    const void* const* carry_init_ptrs,
    void* const* carry_final_ptrs,
    int n_params,
    const int* cond_param_slots,
    const int* body_param_slots,
    const std::size_t* param_bytes,
    const void* const* param_ptrs,
    int use_conditional_graph,
    int* out_steps,
    int* out_converged,
    int* out_used_cond_graph) {{
  if (out_used_cond_graph) *out_used_cond_graph = 0;
  if (!cond_ctx || !body_ctx || max_steps < 0) return -1;

  cudaStream_t stream = nullptr;
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return -10;

  // Upload static params once.
  for (int p = 0; p < n_params; ++p) {{
    if (param_bytes[p] == 0) continue;
    if (cond_param_slots[p] >= 0) {{
      void* dst = {cond_prefix}jit_slot_ptr(cond_ctx, cond_param_slots[p]);
      if (!dst) {{ cudaStreamDestroy(stream); return -2; }}
      cudaMemcpyAsync(dst, param_ptrs[p], param_bytes[p], cudaMemcpyHostToDevice, stream);
    }}
    if (body_param_slots[p] >= 0) {{
      void* dst = {body_prefix}jit_slot_ptr(body_ctx, body_param_slots[p]);
      if (!dst) {{ cudaStreamDestroy(stream); return -2; }}
      cudaMemcpyAsync(dst, param_ptrs[p], param_bytes[p], cudaMemcpyHostToDevice, stream);
    }}
  }}

  std::size_t total_carry = 0;
  for (int c = 0; c < n_carry; ++c) total_carry += (carry_bytes[c] + 255ULL) & ~255ULL;
  uint8_t* d_carry = nullptr;
  if (total_carry > 0) {{
    if (cudaMalloc(&d_carry, total_carry) != cudaSuccess) {{ cudaStreamDestroy(stream); return -11; }}
  }}
  std::vector<std::size_t> carry_offs(static_cast<std::size_t>(n_carry), 0);
  {{
    std::size_t off = 0;
    for (int c = 0; c < n_carry; ++c) {{
      carry_offs[static_cast<std::size_t>(c)] = off;
      if (carry_bytes[c] > 0) {{
        cudaMemcpyAsync(d_carry + off, carry_init_ptrs[c], carry_bytes[c], cudaMemcpyHostToDevice, stream);
      }}
      off += (carry_bytes[c] + 255ULL) & ~255ULL;
    }}
  }}

  int* d_state = nullptr;
  if (cudaMalloc(&d_state, 2 * sizeof(int)) != cudaSuccess) {{
    if (d_carry) cudaFree(d_carry);
    cudaStreamDestroy(stream);
    return -12;
  }}
  cudaMemsetAsync(d_state, 0, 2 * sizeof(int), stream);
  const uint8_t* d_cond_out = static_cast<const uint8_t*>({cond_prefix}jit_slot_ptr(cond_ctx, cond_out_slot));
  if (!d_cond_out) {{
    cudaFree(d_state);
    if (d_carry) cudaFree(d_carry);
    cudaStreamDestroy(stream);
    return -4;
  }}

  auto emit_copy_carry_to_cond = [&]() -> int {{
    for (int c = 0; c < n_carry; ++c) {{
      if (cond_carry_in_slots[c] < 0 || carry_bytes[c] == 0) continue;
      void* dst = {cond_prefix}jit_slot_ptr(cond_ctx, cond_carry_in_slots[c]);
      if (!dst) return -3;
      cudaMemcpyAsync(dst, d_carry + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c], cudaMemcpyDeviceToDevice, stream);
    }}
    return 0;
  }};
  auto emit_copy_carry_to_body = [&]() -> int {{
    for (int c = 0; c < n_carry; ++c) {{
      if (body_carry_in_slots[c] < 0 || carry_bytes[c] == 0) continue;
      void* dst = {body_prefix}jit_slot_ptr(body_ctx, body_carry_in_slots[c]);
      if (!dst) return -5;
      cudaMemcpyAsync(dst, d_carry + carry_offs[static_cast<std::size_t>(c)], carry_bytes[c], cudaMemcpyDeviceToDevice, stream);
    }}
    return 0;
  }};
  auto emit_copy_body_to_carry = [&]() -> int {{
    for (int c = 0; c < n_carry; ++c) {{
      if (carry_bytes[c] == 0) continue;
      void* src = {body_prefix}jit_slot_ptr(body_ctx, body_carry_out_slots[c]);
      if (!src) return -6;
      cudaMemcpyAsync(d_carry + carry_offs[static_cast<std::size_t>(c)], src, carry_bytes[c], cudaMemcpyDeviceToDevice, stream);
    }}
    return 0;
  }};

  // Reset sticky linalg error flags once before entering the while loop.
  if ({cond_prefix}jit_reset_err(cond_ctx, stream) != 0 ||
      {body_prefix}jit_reset_err(body_ctx, stream) != 0) {{
    cudaFree(d_state); if (d_carry) cudaFree(d_carry); cudaStreamDestroy(stream); return -17;
  }}

  bool ran_cond_graph = false;
#if CUDART_VERSION >= 12040
  if (use_conditional_graph && max_steps > 0) {{
    // Build a single CUDA 12.4 device-side Conditional WHILE Graph (0 host syncs!).
    cudaGraph_t root_graph = nullptr;
    cudaGraph_t init_sub = nullptr;
    cudaGraph_t iter_sub = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphCreate(&root_graph, 0) == cudaSuccess) {{
      cudaGraphConditionalHandle handle;
      if (cudaGraphConditionalHandleCreate(&handle, root_graph, 0, cudaGraphCondAssignDefault) == cudaSuccess) {{
        // 1. Capture initial condition check.
        bool ok = true;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {{
          if (emit_copy_carry_to_cond() != 0 || {cond_prefix}jit_run(cond_ctx, stream, -1) != 0) ok = false;
          gc_while_cond_update_kernel<<<1, 1, 0, stream>>>(d_cond_out, d_state, max_steps, 0, handle);
          if (cudaStreamEndCapture(stream, &init_sub) != cudaSuccess || !init_sub) ok = false;
        }} else {{
          ok = false;
        }}
        // 2. Capture one iteration (body -> carry update -> next cond -> handle update).
        if (ok && cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {{
          if (emit_copy_carry_to_body() != 0 ||
              {body_prefix}jit_run(body_ctx, stream, -1) != 0 ||
              emit_copy_body_to_carry() != 0 ||
              emit_copy_carry_to_cond() != 0 ||
              {cond_prefix}jit_run(cond_ctx, stream, -1) != 0) {{
            ok = false;
          }}
          gc_while_cond_update_kernel<<<1, 1, 0, stream>>>(d_cond_out, d_state, max_steps, 1, handle);
          if (cudaStreamEndCapture(stream, &iter_sub) != cudaSuccess || !iter_sub) ok = false;
        }} else {{
          ok = false;
        }}
        // 3. Assemble root_graph = [init_node] -> [WHILE(handle) {{ iter_sub }}]
        if (ok) {{
          cudaGraphNode_t init_node = nullptr;
          cudaGraphNode_t while_node = nullptr;
          cudaGraphNode_t iter_child = nullptr;
          if (cudaGraphAddChildGraphNode(&init_node, root_graph, nullptr, 0, init_sub) == cudaSuccess) {{
            cudaGraphNodeParams cparams = {{}};
            cparams.type = cudaGraphNodeTypeConditional;
            cparams.conditional.handle = handle;
            cparams.conditional.type = cudaGraphCondTypeWhile;
            cparams.conditional.size = 1;
            if (cudaGraphAddNode(&while_node, root_graph, &init_node, 1, &cparams) == cudaSuccess) {{
              cudaGraph_t loop_body = cparams.conditional.phGraph_out[0];
              if (cudaGraphAddChildGraphNode(&iter_child, loop_body, nullptr, 0, iter_sub) == cudaSuccess &&
                  cudaGraphInstantiate(&exec, root_graph, nullptr, nullptr, 0) == cudaSuccess) {{
                // Sync initial uploads before launching the self-contained conditional graph.
                if (cudaGraphLaunch(exec, stream) == cudaSuccess) {{
                  ran_cond_graph = true;
                  if (out_used_cond_graph) *out_used_cond_graph = 1;
                }}
              }}
            }}
          }}
        }}
      }}
    }}
    if (exec) cudaGraphExecDestroy(exec);
    if (iter_sub) cudaGraphDestroy(iter_sub);
    if (init_sub) cudaGraphDestroy(init_sub);
    if (root_graph) cudaGraphDestroy(root_graph);
    if (!ran_cond_graph) cudaGetLastError();
  }}
#endif

  int h_state[2] = {{0, 0}};
  if (ran_cond_graph) {{
    cudaMemcpyAsync(h_state, d_state, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream);
  }} else {{
    // Fallback resident stream loop (supports arbitrary non-capturable ops like dynamic cuSOLVER).
    uint8_t h_cond = 0;
    while (h_state[0] < max_steps) {{
      int rc = emit_copy_carry_to_cond();
      if (rc == 0) rc = {cond_prefix}jit_run(cond_ctx, stream, -1);
      if (rc != 0) {{ cudaFree(d_state); if (d_carry) cudaFree(d_carry); cudaStreamDestroy(stream); return rc; }}
      cudaMemcpyAsync(&h_cond, d_cond_out, 1, cudaMemcpyDeviceToHost, stream);
      if (cudaStreamSynchronize(stream) != cudaSuccess) {{
        cudaFree(d_state); if (d_carry) cudaFree(d_carry); cudaStreamDestroy(stream); return -20;
      }}
      if (h_cond == 0) {{
        h_state[1] = 1;
        break;
      }}
      rc = emit_copy_carry_to_body();
      if (rc == 0) rc = {body_prefix}jit_run(body_ctx, stream, -1);
      if (rc == 0) rc = emit_copy_body_to_carry();
      if (rc != 0) {{ cudaFree(d_state); if (d_carry) cudaFree(d_carry); cudaStreamDestroy(stream); return rc; }}
      h_state[0] += 1;
    }}
  }}

  for (int c = 0; c < n_carry; ++c) {{
    if (carry_bytes[c] > 0) {{
      cudaMemcpyAsync(carry_final_ptrs[c], d_carry + carry_offs[static_cast<std::size_t>(c)],
                      carry_bytes[c], cudaMemcpyDeviceToHost, stream);
    }}
  }}
  int rc_c = {cond_prefix}jit_sync(cond_ctx, stream);
  int rc_b = {body_prefix}jit_sync(body_ctx, stream);
  cudaFree(d_state);
  if (d_carry) cudaFree(d_carry);
  cudaStreamDestroy(stream);
  if (rc_c != 0) return rc_c;
  if (rc_b != 0) return rc_b;
  if (out_steps) *out_steps = h_state[0];
  if (out_converged) *out_converged = h_state[1];
  return 0;
}}

}}  // extern "C"
"""


class CompiledResidentScan:
    """Zero-host-overhead compiled C++17 or CUDA Graph resident ``ScanProgram``."""

    def __init__(
        self,
        *,
        scan: ScanProgram,
        backend: typing.Literal["cpu", "cuda"],
        lib: ctypes.CDLL,
        prefix: str,
        manifest: dict[str, typing.Any],
        weights_blob: bytes,
        use_cuda_graph: bool = True,
    ) -> None:
        self.scan = scan
        self.backend = backend
        self._lib = lib
        self.prefix = prefix
        self.manifest = manifest
        self.use_cuda_graph = use_cuda_graph
        self.last_used_cuda_graph: bool = False
        self._lock = threading.RLock()
        self._in_slots, self._out_slots = _slot_maps(manifest)

        # Resolve per-input / per-output specs from scan.body
        self._in_specs = {
            nd.attrs["name"]: (tuple(nd.spec.shape), nd.spec.dtype)
            for nd in scan.body.live_nodes
            if nd.op == "input"
        }
        self._out_specs = {
            name: (tuple(nd.spec.shape), nd.spec.dtype)
            for name, nd in scan.body.outputs.items()
        }

        if backend == "cpu":
            create_fn = getattr(lib, f"{prefix}model_create")
            create_fn.restype = ctypes.c_void_p
            self._destroy_fn = getattr(lib, f"{prefix}model_destroy")
            self._destroy_fn.argtypes = [ctypes.c_void_p]
            load_fn = getattr(lib, f"{prefix}model_load_weights")
            load_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            load_fn.restype = ctypes.c_int
            prep_fn = getattr(lib, f"{prefix}model_prepare")
            prep_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_size_t,
            ]
            prep_fn.restype = ctypes.c_int
            self._ctx = ctypes.c_void_p(create_fn())
            if not self._ctx:
                raise RuntimeError("Failed to create resident CPU scan context")
            if weights_blob:
                w_buf = (ctypes.c_ubyte * len(weights_blob)).from_buffer_copy(
                    weights_blob
                )
                if load_fn(self._ctx, w_buf, len(weights_blob)) != 0:
                    raise RuntimeError("Failed to load weights for resident CPU scan")
            dummy = ctypes.c_int32(0)
            if prep_fn(self._ctx, ctypes.byref(dummy), 0) != 0:
                raise RuntimeError("Failed to prepare resident CPU scan context")
            self._run_fn = lib.gc_resident_scan_cpu
            self._run_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            self._run_fn.restype = ctypes.c_int
        else:
            create_fn = getattr(lib, f"{prefix}jit_create")
            create_fn.restype = ctypes.c_void_p
            self._destroy_fn = getattr(lib, f"{prefix}jit_destroy")
            self._destroy_fn.argtypes = [ctypes.c_void_p]
            load_fn = getattr(lib, f"{prefix}jit_load_weights")
            load_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            load_fn.restype = ctypes.c_int
            prep_fn = getattr(lib, f"{prefix}jit_prepare")
            prep_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int,
            ]
            prep_fn.restype = ctypes.c_int
            self._ctx = ctypes.c_void_p(create_fn())
            if not self._ctx:
                raise RuntimeError("Failed to create resident CUDA scan context")
            w_p = (
                (ctypes.c_ubyte * len(weights_blob)).from_buffer_copy(weights_blob)
                if weights_blob
                else ctypes.c_void_p(0)
            )
            if load_fn(self._ctx, w_p, len(weights_blob)) != 0:
                raise RuntimeError("Failed to load weights for resident CUDA scan")
            if prep_fn(self._ctx, None, 0) != 0:
                raise RuntimeError("Failed to prepare resident CUDA scan context")
            self._run_fn = lib.gc_resident_scan_cuda
            self._run_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            self._run_fn.restype = ctypes.c_int

    def __call__(
        self,
        init_carry: Mapping[str, typing.Any],
        xs: Mapping[str, typing.Any] | None = None,
        params: Mapping[str, typing.Any] | None = None,
        *,
        length: int | None = None,
    ) -> ScanExecutionResult:
        xs_in = {nm: np.asarray((xs or {})[nm]) for nm in self.scan.xs_inputs}
        T = _infer_scan_length(self.scan, xs_in, length)

        carry_in_arrs: list[np.ndarray] = []
        carry_final_arrs: dict[str, np.ndarray] = {}
        c_in_slots: list[int] = []
        c_out_slots: list[int] = []
        c_bytes: list[int] = []
        for ci, co in zip(self.scan.carry_inputs, self.scan.carry_outputs, strict=True):
            sh, dt = self._out_specs[co]
            np_dt = _dtype_to_numpy(dt)
            arr = np.asarray(init_carry[ci], dtype=np_dt)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            if arr.shape != sh:
                raise ValueError(
                    f"Carry {ci!r} shape mismatch: got {arr.shape}, expected {sh}"
                )
            out_a = np.empty(sh, dtype=np_dt)
            carry_in_arrs.append(arr)
            carry_final_arrs[ci] = out_a
            c_in_slots.append(self._in_slots.get(ci, -1))
            c_out_slots.append(self._out_slots[co])
            c_bytes.append(arr.nbytes)

        xs_arrs: list[np.ndarray] = []
        x_slots: list[int] = []
        x_step_bytes: list[int] = []
        for xn in self.scan.xs_inputs:
            if xn in self._in_specs:
                sh, dt = self._in_specs[xn]
                arr = np.asarray(xs_in[xn], dtype=_dtype_to_numpy(dt))
                if arr.shape != (T, *sh):
                    raise ValueError(
                        f"Scan input {xn!r} shape mismatch: got {arr.shape}, expected {(T, *sh)}"
                    )
            else:
                arr = np.asarray(xs_in[xn])
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            xs_arrs.append(arr)
            x_slots.append(self._in_slots.get(xn, -1))
            x_step_bytes.append(int(arr.nbytes // T) if T > 0 else 0)

        ys_arrs: dict[str, np.ndarray] = {}
        y_slots: list[int] = []
        y_step_bytes: list[int] = []
        for yn in self.scan.ys_outputs:
            sh, dt = self._out_specs[yn]
            arr = np.empty((T, *sh), dtype=_dtype_to_numpy(dt))
            ys_arrs[yn] = arr
            y_slots.append(self._out_slots[yn])
            y_step_bytes.append(int(arr.nbytes // T) if T > 0 else 0)

        param_arrs: list[np.ndarray] = []
        p_slots: list[int] = []
        p_bytes: list[int] = []
        for pn in self.scan.param_inputs:
            if pn not in (params or {}):
                continue
            if pn in self._in_specs:
                sh, dt = self._in_specs[pn]
                arr = np.asarray((params or {})[pn], dtype=_dtype_to_numpy(dt))
                if arr.shape != sh:
                    raise ValueError(
                        f"Scan parameter {pn!r} shape mismatch: got {arr.shape}, expected {sh}"
                    )
            else:
                arr = np.asarray((params or {})[pn])
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            param_arrs.append(arr)
            p_slots.append(self._in_slots.get(pn, -1))
            p_bytes.append(arr.nbytes)

        def _int_arr(vals: list[int]) -> ctypes.Array[ctypes.c_int]:
            return (ctypes.c_int * max(1, len(vals)))(*(vals or [0]))

        def _sz_arr(vals: list[int]) -> ctypes.Array[ctypes.c_size_t]:
            return (ctypes.c_size_t * max(1, len(vals)))(*(vals or [0]))

        def _ptr_arr(arrs: list[np.ndarray]) -> ctypes.Array[ctypes.c_void_p]:
            return (ctypes.c_void_p * max(1, len(arrs)))(
                *([int(a.ctypes.data) for a in arrs] or [0])
            )

        with self._lock:
            if self._ctx is None:
                raise RuntimeError("CompiledResidentScan has been closed")
            args: list[typing.Any] = [
                self._ctx,
                T,
                len(self.scan.carry_inputs),
                _int_arr(c_in_slots),
                _int_arr(c_out_slots),
                _sz_arr(c_bytes),
                _ptr_arr(carry_in_arrs),
                _ptr_arr([carry_final_arrs[ci] for ci in self.scan.carry_inputs]),
                len(self.scan.xs_inputs),
                _int_arr(x_slots),
                _sz_arr(x_step_bytes),
                _ptr_arr(xs_arrs),
                len(self.scan.ys_outputs),
                _int_arr(y_slots),
                _sz_arr(y_step_bytes),
                _ptr_arr([ys_arrs[yn] for yn in self.scan.ys_outputs]),
                len(param_arrs),
                _int_arr(p_slots),
                _sz_arr(p_bytes),
                _ptr_arr(param_arrs),
            ]
            if self.backend == "cuda":
                used_graph = ctypes.c_int(0)
                args.extend([1 if self.use_cuda_graph else 0, ctypes.byref(used_graph)])
                rc = int(self._run_fn(*args))
                self.last_used_cuda_graph = bool(used_graph.value)
            else:
                rc = int(self._run_fn(*args))
            if rc != 0:
                raise RuntimeError(
                    f"Resident {self.backend} scan execution failed (rc={rc})"
                )

        return ScanExecutionResult(final_carry=carry_final_arrs, ys=ys_arrs, steps=T)

    def close(self) -> None:
        with self._lock:
            if self._ctx is not None:
                self._destroy_fn(self._ctx)
                self._ctx = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class CompiledResidentWhile:
    """Zero-host-overhead C++17 or CUDA 12.4 Conditional-Graph ``WhileLoopProgram``."""

    def __init__(
        self,
        *,
        loop: WhileLoopProgram,
        backend: typing.Literal["cpu", "cuda"],
        lib: ctypes.CDLL,
        cond_prefix: str,
        body_prefix: str,
        cond_manifest: dict[str, typing.Any],
        body_manifest: dict[str, typing.Any],
        cond_weights: bytes,
        body_weights: bytes,
        use_conditional_graph: bool = True,
    ) -> None:
        self.loop = loop
        self.backend = backend
        self._lib = lib
        self.use_conditional_graph = use_conditional_graph
        self.last_used_conditional_graph: bool = False
        self._lock = threading.RLock()
        self._cond_in_slots, self._cond_out_slots = _slot_maps(cond_manifest)
        self._body_in_slots, self._body_out_slots = _slot_maps(body_manifest)
        self._body_out_specs = {
            name: (tuple(nd.spec.shape), nd.spec.dtype)
            for name, nd in loop.body.outputs.items()
        }
        self._param_specs = {
            nd.attrs["name"]: (tuple(nd.spec.shape), nd.spec.dtype)
            for prog in (loop.cond, loop.body)
            for nd in prog.live_nodes
            if nd.op == "input"
        }

        def _init_ctx(pfx: str, weights: bytes) -> tuple[ctypes.c_void_p, typing.Any]:
            if backend == "cpu":
                c_fn = getattr(lib, f"{pfx}model_create")
                c_fn.restype = ctypes.c_void_p
                d_fn = getattr(lib, f"{pfx}model_destroy")
                d_fn.argtypes = [ctypes.c_void_p]
                l_fn = getattr(lib, f"{pfx}model_load_weights")
                l_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
                l_fn.restype = ctypes.c_int
                p_fn = getattr(lib, f"{pfx}model_prepare")
                p_fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_size_t,
                ]
                p_fn.restype = ctypes.c_int
                ctx = ctypes.c_void_p(c_fn())
                if not ctx:
                    raise RuntimeError(
                        f"Failed to create resident CPU while sub-context {pfx}"
                    )
                if weights:
                    w_buf = (ctypes.c_ubyte * len(weights)).from_buffer_copy(weights)
                    if l_fn(ctx, w_buf, len(weights)) != 0:
                        raise RuntimeError(
                            f"Failed to load weights for resident CPU while {pfx}"
                        )
                dummy = ctypes.c_int32(0)
                if p_fn(ctx, ctypes.byref(dummy), 0) != 0:
                    raise RuntimeError(
                        f"Failed to prepare resident CPU while sub-context {pfx}"
                    )
                return ctx, d_fn
            c_fn = getattr(lib, f"{pfx}jit_create")
            c_fn.restype = ctypes.c_void_p
            d_fn = getattr(lib, f"{pfx}jit_destroy")
            d_fn.argtypes = [ctypes.c_void_p]
            l_fn = getattr(lib, f"{pfx}jit_load_weights")
            l_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            l_fn.restype = ctypes.c_int
            p_fn = getattr(lib, f"{pfx}jit_prepare")
            p_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int64),
                ctypes.c_int,
            ]
            p_fn.restype = ctypes.c_int
            ctx = ctypes.c_void_p(c_fn())
            w_p = (
                (ctypes.c_ubyte * len(weights)).from_buffer_copy(weights)
                if weights
                else ctypes.c_void_p(0)
            )
            if not ctx or l_fn(ctx, w_p, len(weights)) != 0 or p_fn(ctx, None, 0) != 0:
                raise RuntimeError(
                    f"Failed to initialize resident CUDA while sub-context {pfx}"
                )
            return ctx, d_fn

        self._cond_ctx, self._cond_destroy = _init_ctx(cond_prefix, cond_weights)
        self._body_ctx, self._body_destroy = _init_ctx(body_prefix, body_weights)

        if backend == "cpu":
            self._run_fn = lib.gc_resident_while_cpu
            self._run_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            self._run_fn.restype = ctypes.c_int
        else:
            self._run_fn = lib.gc_resident_while_cuda
            self._run_fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            self._run_fn.restype = ctypes.c_int

    def __call__(
        self,
        init_carry: Mapping[str, typing.Any],
        params: Mapping[str, typing.Any] | None = None,
        *,
        max_steps: int | None = None,
    ) -> WhileExecutionResult:
        limit = self.loop.max_steps if max_steps is None else int(max_steps)
        carry_in_arrs: list[np.ndarray] = []
        carry_final_arrs: dict[str, np.ndarray] = {}
        cc_slots: list[int] = []
        bc_slots: list[int] = []
        bo_slots: list[int] = []
        c_bytes: list[int] = []
        for ci, co in zip(self.loop.carry_inputs, self.loop.carry_outputs, strict=True):
            sh, dt = self._body_out_specs[co]
            np_dt = _dtype_to_numpy(dt)
            arr = np.asarray(init_carry[ci], dtype=np_dt)
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            if arr.shape != sh:
                raise ValueError(
                    f"Carry {ci!r} shape mismatch: got {arr.shape}, expected {sh}"
                )
            out_a = np.empty(sh, dtype=np_dt)
            carry_in_arrs.append(arr)
            carry_final_arrs[ci] = out_a
            cc_slots.append(self._cond_in_slots.get(ci, -1))
            bc_slots.append(self._body_in_slots.get(ci, -1))
            bo_slots.append(self._body_out_slots[co])
            c_bytes.append(arr.nbytes)

        param_arrs: list[np.ndarray] = []
        cp_slots: list[int] = []
        bp_slots: list[int] = []
        p_bytes: list[int] = []
        for pn in self.loop.param_inputs:
            if pn not in (params or {}):
                continue
            if pn in self._param_specs:
                sh, dt = self._param_specs[pn]
                arr = np.asarray((params or {})[pn], dtype=_dtype_to_numpy(dt))
                if arr.shape != sh:
                    raise ValueError(
                        f"While parameter {pn!r} shape mismatch: got {arr.shape}, expected {sh}"
                    )
            else:
                arr = np.asarray((params or {})[pn])
            if not arr.flags.c_contiguous:
                arr = np.ascontiguousarray(arr)
            param_arrs.append(arr)
            cp_slots.append(self._cond_in_slots.get(pn, -1))
            bp_slots.append(self._body_in_slots.get(pn, -1))
            p_bytes.append(arr.nbytes)

        def _int_arr(vals: list[int]) -> ctypes.Array[ctypes.c_int]:
            return (ctypes.c_int * max(1, len(vals)))(*(vals or [0]))

        def _sz_arr(vals: list[int]) -> ctypes.Array[ctypes.c_size_t]:
            return (ctypes.c_size_t * max(1, len(vals)))(*(vals or [0]))

        def _ptr_arr(arrs: list[np.ndarray]) -> ctypes.Array[ctypes.c_void_p]:
            return (ctypes.c_void_p * max(1, len(arrs)))(
                *([int(a.ctypes.data) for a in arrs] or [0])
            )

        out_steps = ctypes.c_int(0)
        out_conv = ctypes.c_int(0)
        cond_slot = self._cond_out_slots[self.loop.cond_output]

        with self._lock:
            if self._cond_ctx is None or self._body_ctx is None:
                raise RuntimeError("CompiledResidentWhile has been closed")
            args: list[typing.Any] = [
                self._cond_ctx,
                self._body_ctx,
                limit,
                cond_slot,
                len(self.loop.carry_inputs),
                _int_arr(cc_slots),
                _int_arr(bc_slots),
                _int_arr(bo_slots),
                _sz_arr(c_bytes),
                _ptr_arr(carry_in_arrs),
                _ptr_arr([carry_final_arrs[ci] for ci in self.loop.carry_inputs]),
                len(param_arrs),
                _int_arr(cp_slots),
                _int_arr(bp_slots),
                _sz_arr(p_bytes),
                _ptr_arr(param_arrs),
            ]
            if self.backend == "cuda":
                used_cg = ctypes.c_int(0)
                args.extend(
                    [
                        1 if self.use_conditional_graph else 0,
                        ctypes.byref(out_steps),
                        ctypes.byref(out_conv),
                        ctypes.byref(used_cg),
                    ]
                )
                rc = int(self._run_fn(*args))
                self.last_used_conditional_graph = bool(used_cg.value)
            else:
                args.extend([ctypes.byref(out_steps), ctypes.byref(out_conv)])
                rc = int(self._run_fn(*args))
            if rc != 0:
                raise RuntimeError(
                    f"Resident {self.backend} while execution failed (rc={rc})"
                )

        return WhileExecutionResult(
            final_carry=carry_final_arrs,
            steps=int(out_steps.value),
            converged=bool(out_conv.value),
        )

    def close(self) -> None:
        with self._lock:
            if self._cond_ctx is not None:
                self._cond_destroy(self._cond_ctx)
                self._cond_ctx = None
            if self._body_ctx is not None:
                self._body_destroy(self._body_ctx)
                self._body_ctx = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def compile_resident_scan(
    scan: ScanProgram,
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | os.PathLike[str] | None = None,
    use_cuda_graph: bool = True,
) -> CompiledResidentScan:
    """Compile a :class:`ScanProgram` into a zero-host-overhead native C++/CUDA resident loop."""
    prefix = "gcscan_"
    extra_src = _cuda_extern_c_shim(prefix) if backend == "cuda" else ""
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    tensor_inc = str(asset_path("src/tensor"))
    ccache = shutil.which("ccache")

    if backend == "cpu":
        cpu_bundle = compile_dynamic_program(
            scan.body,
            backend="cpu",
            dynamic_axes={},
            symbol_order=(),
            target=target,
            schedule=DEFAULT_DYNAMIC_SCHEDULE,
            prefix=prefix,
            extra_source="",
        )
        manifest = cpu_bundle.manifest
        weights_blob = cpu_bundle.weights_blob
        cxx = _find_cxx_compiler()
        if cxx is None:
            raise RuntimeError("No C++17 compiler found for resident CPU scan")
        body_src = cpu_bundle.cpp_source
        drv_src = _cpu_scan_driver_source(prefix)
        h = hashlib.sha256()
        h.update(b"res_scan_cpu_v1\0")
        h.update(cxx.encode("utf-8"))
        h.update(body_src.encode("utf-8"))
        h.update(drv_src.encode("utf-8"))
        build_key = "scan_cpu_" + h.hexdigest()[:20]

        def _cpu_cmd(srcs: list[Path], out: Path) -> list[str]:
            cmd: list[str] = []
            if ccache and len(srcs) == 1:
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
            if os.name == "posix":
                cmd.append("-DGENERATIVEQC_CPU_DYNAMIC_LAPACK")
            cmd.extend([str(p) for p in srcs])
            cmd.extend(["-o", str(out)])
            if os.name == "posix":
                cmd.append("-ldl")
            return cmd

        so_path = _atomic_build_multi_tu_shared(
            sources={"body.cpp": body_src, "driver.cpp": drv_src},
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cpu_cmd,
        )
    else:
        cuda_bundle = compile_dynamic_program(
            scan.body,
            backend="cuda",
            dynamic_axes={},
            symbol_order=(),
            target=target,
            schedule=DEFAULT_DYNAMIC_SCHEDULE,
            prefix=prefix,
            extra_source=extra_src,
        )
        manifest = cuda_bundle.manifest
        weights_blob = cuda_bundle.weights_blob
        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("No nvcc found for resident CUDA scan")
        body_src = cuda_bundle.cuda_source
        drv_src = _cuda_scan_driver_source(prefix)
        norm_arch = normalize_cuda_architecture(target)
        arch_flags = _resolve_nvcc_arch_flags(nvcc, norm_arch)
        uses_cusolver = bool(manifest.get("uses_cusolver", False))
        h = hashlib.sha256()
        h.update(b"res_scan_cuda_v1\0")
        h.update(nvcc.encode("utf-8"))
        h.update(",".join(arch_flags).encode("utf-8"))
        h.update(body_src.encode("utf-8"))
        h.update(drv_src.encode("utf-8"))
        build_key = "scan_cuda_" + h.hexdigest()[:20]

        def _cuda_cmd(srcs: list[Path], out: Path) -> list[str]:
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
                *[str(p) for p in srcs],
                "-o",
                str(out),
                "-lcublas",
            ]
            if uses_cusolver:
                cmd.append("-lcusolver")
            cmd.append("-lcudart")
            return cmd

        so_path = _atomic_build_multi_tu_shared(
            sources={"body.cu": body_src, "driver.cu": drv_src},
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cuda_cmd,
        )

    lib = _load_cdll(so_path)
    return CompiledResidentScan(
        scan=scan,
        backend=backend,
        lib=lib,
        prefix=prefix,
        manifest=manifest,
        weights_blob=weights_blob,
        use_cuda_graph=use_cuda_graph,
    )


def compile_resident_while(
    loop: WhileLoopProgram,
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | os.PathLike[str] | None = None,
    use_conditional_graph: bool = True,
) -> CompiledResidentWhile:
    """Compile a :class:`WhileLoopProgram` into a single native C++17 or CUDA 12.4 Conditional-Graph loop."""
    cond_prefix = "gcwc_"
    body_prefix = "gcwb_"
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    tensor_inc = str(asset_path("src/tensor"))

    if backend == "cpu":
        cond_cpu = compile_dynamic_program(
            loop.cond,
            backend="cpu",
            dynamic_axes={},
            symbol_order=(),
            target=target,
            schedule=DEFAULT_DYNAMIC_SCHEDULE,
            prefix=cond_prefix,
            extra_source="",
        )
        body_cpu = compile_dynamic_program(
            loop.body,
            backend="cpu",
            dynamic_axes={},
            symbol_order=(),
            target=target,
            schedule=DEFAULT_DYNAMIC_SCHEDULE,
            prefix=body_prefix,
            extra_source="",
        )
        cond_manifest = cond_cpu.manifest
        body_manifest = body_cpu.manifest
        cond_weights = cond_cpu.weights_blob
        body_weights = body_cpu.weights_blob
        cxx = _find_cxx_compiler()
        if cxx is None:
            raise RuntimeError("No C++17 compiler found for resident CPU while")
        c_src = cond_cpu.cpp_source
        b_src = body_cpu.cpp_source
        d_src = _cpu_while_driver_source(cond_prefix, body_prefix)
        h = hashlib.sha256()
        h.update(b"res_while_cpu_v1\0")
        h.update(cxx.encode("utf-8"))
        h.update(c_src.encode("utf-8"))
        h.update(b_src.encode("utf-8"))
        h.update(d_src.encode("utf-8"))
        build_key = "while_cpu_" + h.hexdigest()[:20]

        def _cpu_cmd(srcs: list[Path], out: Path) -> list[str]:
            cmd = [
                cxx,
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-ffp-contract=off",
                "-I",
                tensor_inc,
            ]
            if os.name == "posix":
                cmd.append("-DGENERATIVEQC_CPU_DYNAMIC_LAPACK")
            cmd.extend([str(p) for p in srcs])
            cmd.extend(["-o", str(out)])
            if os.name == "posix":
                cmd.append("-ldl")
            return cmd

        so_path = _atomic_build_multi_tu_shared(
            sources={"cond.cpp": c_src, "body.cpp": b_src, "driver.cpp": d_src},
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cpu_cmd,
        )
    else:
        cond_cuda = compile_dynamic_program(
            loop.cond,
            backend="cuda",
            dynamic_axes={},
            symbol_order=(),
            target=target,
            schedule=DEFAULT_DYNAMIC_SCHEDULE,
            prefix=cond_prefix,
            extra_source=_cuda_extern_c_shim(cond_prefix),
        )
        body_cuda = compile_dynamic_program(
            loop.body,
            backend="cuda",
            dynamic_axes={},
            symbol_order=(),
            target=target,
            schedule=DEFAULT_DYNAMIC_SCHEDULE,
            prefix=body_prefix,
            extra_source=_cuda_extern_c_shim(body_prefix),
        )
        cond_manifest = cond_cuda.manifest
        body_manifest = body_cuda.manifest
        cond_weights = cond_cuda.weights_blob
        body_weights = body_cuda.weights_blob
        nvcc = _find_nvcc()
        if nvcc is None:
            raise RuntimeError("No nvcc found for resident CUDA while")
        c_src = cond_cuda.cuda_source
        b_src = body_cuda.cuda_source
        d_src = _cuda_while_driver_source(cond_prefix, body_prefix)
        norm_arch = normalize_cuda_architecture(target)
        arch_flags = _resolve_nvcc_arch_flags(nvcc, norm_arch)
        uses_cusolver = bool(
            cond_manifest.get("uses_cusolver", False)
            or body_manifest.get("uses_cusolver", False)
        )
        h = hashlib.sha256()
        h.update(b"res_while_cuda_v1\0")
        h.update(nvcc.encode("utf-8"))
        h.update(",".join(arch_flags).encode("utf-8"))
        h.update(c_src.encode("utf-8"))
        h.update(b_src.encode("utf-8"))
        h.update(d_src.encode("utf-8"))
        build_key = "while_cuda_" + h.hexdigest()[:20]

        def _cuda_cmd(srcs: list[Path], out: Path) -> list[str]:
            cmd = [
                nvcc,
                "-std=c++17",
                "-O2",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                *arch_flags,
                "-I",
                tensor_inc,
                *[str(p) for p in srcs],
                "-o",
                str(out),
                "-lcublas",
            ]
            if uses_cusolver:
                cmd.append("-lcusolver")
            cmd.append("-lcudart")
            return cmd

        so_path = _atomic_build_multi_tu_shared(
            sources={"cond.cu": c_src, "body.cu": b_src, "driver.cu": d_src},
            build_key=build_key,
            cache_dir=cdir,
            compile_cmd_fn=_cuda_cmd,
        )

    lib = _load_cdll(so_path)
    return CompiledResidentWhile(
        loop=loop,
        backend=backend,
        lib=lib,
        cond_prefix=cond_prefix,
        body_prefix=body_prefix,
        cond_manifest=cond_manifest,
        body_manifest=body_manifest,
        cond_weights=cond_weights,
        body_weights=body_weights,
        use_conditional_graph=use_conditional_graph,
    )


__all__ = [
    "CompiledResidentScan",
    "CompiledResidentWhile",
    "compile_resident_scan",
    "compile_resident_while",
]
