"""Fused native C++17 (OpenMP) and CUDA cell-list + Verlet skin + edge-demat runtime.

Powers zero-code-change acceleration in :mod:`generative_compiler.mlip.framework_accel`
for arbitrary pairwise potentials lowered from unmodified PyTorch / JAX / JAX-MD
all-pairs graphs via Pass 4 (:func:`lower_all_pairs_o_n2_to_o_n`) and Pass 3
(:func:`match_general_edge_demat_csr`):

1. Extracts the single-pass forward + reverse-AD per-edge SSA scalar expression
   directly from the lowered TensorIR graph (reusing Pass 3's SSA scalar emitter).
2. Proves inversion symmetry (``edge_grad(-dr) == -edge_grad(dr)``) on random
   probe vectors inside ``rcut`` so symmetric pair potentials (Morse, LJ,
   SoftSphere, Yukawa, Buckingham, ...) run 100% atomic-free per atom.
3. Emits and caches (with ``ccache``) a standalone shared library containing:
   - **CPU backend**: C++17 + OpenMP flat counting-sort 3D cell-list, persistent
     Verlet skin cache (skipping rebuilds when max displacement ``<= skin/2``),
     register-resident edge-demat evaluation (zero ``edge_vec``/``edge_grad``
     allocations, zero ``np.add.at``), direct C ABI, and optional XLA FFI
     (``jax.ffi``) entry point for zero-callback ``jax.jit`` execution.
   - **CUDA backend**: GPU-resident 3D cell-list + Verlet skin cache + fused
     edge-demat kernel (zero host round-trips, zero ``E``-axis HBM buffers),
     direct device-pointer C ABI (for zero-copy PyTorch CUDA tensors), and
     optional XLA CUDA FFI entry point (for zero-copy GPU ``jax.jit``).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common.cuda_target import cuda_target_info, normalize_cuda_architecture
from ..tensor.cpu_resident_dynamic_emit import (
    _uniform_constant_value,
    propagate_symbolic_shapes,
)
from ..tensor.cuda_dynamic_bss_inline_edge import _emit_scalar_edge_subgraph
from ..tensor.cuda_dynamic_edge_demat import (
    GeneralEdgeDematMatch,
    match_general_edge_demat_csr,
)
from ..tensor.cuda_plan import TensorSchedule, plan_cuda
from ..tensor.interpreter import execute
from ..tensor.native_jit import (
    _find_cxx_compiler,
    _find_nvcc,
    _resolve_nvcc_arch_flags,
)


@dataclass
class FusedPairKernel:
    """Loaded native CPU or CUDA fused cell-list + Verlet + edge-demat runtime."""

    rcut: float
    backend: str
    is_periodic: bool
    is_symmetric: bool
    box: np.ndarray | None
    lib: ctypes.CDLL
    so_path: Path
    ffi_target_name: str | None
    ffi_platform: str | None
    manifest: dict[str, typing.Any]
    eval_np_fn: typing.Callable[[np.ndarray, np.ndarray | None], tuple[float, np.ndarray]]
    eval_cuda_ptrs_fn: (
        typing.Callable[[int, int, np.ndarray | None, int, int, int], None] | None
    ) = None


_REGISTERED_FFI_TARGETS: set[tuple[str, str]] = set()
_LOADED_LIBS: dict[str, ctypes.CDLL] = {}


def _cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        d = Path(cache_dir)
    else:
        env_d = os.environ.get("GENERATIVE_COMPILER_CACHE_DIR")
        d = Path(env_d) if env_d else Path(tempfile.gettempdir()) / "generative_compiler_pair_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _check_inversion_symmetry(traced: typing.Any, rcut: float) -> bool:
    """Empirically verify ``edge_grad(-dr) == -edge_grad(dr)`` on probe edges in ``(0, rcut)``."""
    rng = np.random.default_rng(12345)
    e_tr = int(
        next(
            nd.spec.shape[0]
            for nd in traced.program.live_nodes
            if nd.op == "input" and nd.attrs.get("name") == "edge_vec"
        )
    )
    edge_dt = np.dtype(
        next(
            nd.spec.dtype
            for nd in traced.program.live_nodes
            if nd.op == "input" and nd.attrs.get("name") == "edge_vec"
        )
    )
    n_tr = int(
        next(
            nd.spec.shape[0]
            for nd in traced.program.live_nodes
            if nd.op == "runtime_indexed_scatter_add"
        )
    )
    dirs = rng.normal(size=(e_tr, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12
    radii = rng.uniform(0.25 * rcut, 0.92 * rcut, size=(e_tr, 1))
    evec = (dirs * radii).astype(edge_dt)
    dst_idx = (np.arange(e_tr, dtype=np.int64) % max(n_tr, 1)).astype(np.int64)
    base = {
        **traced.weight_feeds,
        "dst_idx": dst_idx,
        "bar_energy": np.ones((), dtype=edge_dt),
    }
    res_pos = execute(traced.program, {**base, "edge_vec": evec}).outputs
    res_neg = execute(traced.program, {**base, "edge_vec": -evec}).outputs
    g_pos = np.asarray(res_pos["edge_grad"], dtype=np.float64)
    g_neg = np.asarray(res_neg["edge_grad"], dtype=np.float64)
    if not (np.all(np.isfinite(g_pos)) and np.all(np.isfinite(g_neg))):
        return False
    scale = max(float(np.max(np.abs(g_pos))), 1.0)
    return float(np.max(np.abs(g_pos + g_neg))) <= 1e-4 * scale + 1e-6


def _extract_scalar_pair_ssa(
    traced: typing.Any,
) -> tuple[
    GeneralEdgeDematMatch,
    list[str],
    str,
    tuple[str, str, str],
    bytes,
] | None:
    """Extract fused single-pass ``(u, egx, egy, egz)`` SSA C/CUDA code for a scalar pair graph."""
    plan = plan_cuda(
        traced.program,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(views=True, fuse=True, direct_gemm=True),
        max_bytes=4 * 1024**3,
    )
    sym_shapes, _ = propagate_symbolic_shapes(
        plan,
        traced.dynamic_axes,
        traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )
    output_step_set = {idx for _, idx in plan.outputs}
    uniform_constants: dict[int, typing.Any] = {}

    def _is_unif_zero(ch: int) -> bool:
        if ch not in uniform_constants:
            return False
        uv = uniform_constants[ch]
        return uv == (0, 1) or uv == 0 or uv == 0.0

    for i, step in enumerate(plan.steps):
        if i in output_step_set:
            continue
        op_i = step.node.op
        if op_i == "constant":
            is_unif, val = _uniform_constant_value(step.node)
            if is_unif:
                uniform_constants[i] = val
        elif op_i in (
            "reshape",
            "broadcast",
            "transpose",
            "slice",
            "stop_gradient",
            "gather",
            "indexed_gather",
        ):
            if step.inputs and step.inputs[0] in uniform_constants:
                uniform_constants[i] = uniform_constants[step.inputs[0]]
        elif op_i == "add":
            coeffs = step.node.attrs["coefficients"]
            if all(
                cf == (0, 1) or _is_unif_zero(ch)
                for ch, cf in zip(step.inputs, coeffs, strict=True)
            ):
                uniform_constants[i] = (0, 1)
        elif op_i == "multiply":
            if any(_is_unif_zero(ch) for ch in step.inputs):
                uniform_constants[i] = (0, 1)

    # Pack any non-uniform static weight tensors into an aligned static byte arena.
    weight_feeds = dict(traced.weight_feeds or {})
    static_offsets: dict[int, int] = {}
    arena_chunks: list[bytes] = []
    cursor = 0
    for i, step in enumerate(plan.steps):
        if i in uniform_constants:
            continue
        sh = sym_shapes[i]
        if any(d.sym is not None for d in sh):
            continue
        nd = step.node
        if nd.op == "input":
            nm = nd.attrs.get("name")
            if nm in weight_feeds:
                pad = (16 - (cursor % 16)) % 16
                if pad:
                    arena_chunks.append(b"\x00" * pad)
                    cursor += pad
                arr = np.ascontiguousarray(weight_feeds[nm], dtype=np.dtype(nd.spec.dtype))
                static_offsets[i] = cursor
                raw = arr.tobytes()
                arena_chunks.append(raw)
                cursor += len(raw)

    m = match_general_edge_demat_csr(
        plan,
        sym_shapes,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
    )
    if m is None or m.out_width != 1:
        return None
    if m.dst_type_e_step is not None or m.src_type_e_step is not None:
        return None

    # Verify d_out is either a uniform constant or broadcast(bar_energy, (N,)) (always 1.0f).
    bwd_extra: dict[int, list[str]] = {}
    if m.bwd_gather_step is not None:
        if m.d_out_uniform_const is not None:
            bwd_extra[m.bwd_gather_step] = [f"{m.d_out_uniform_const:.9e}f"]
        elif m.d_out_step is not None:
            dout_st = plan.steps[m.d_out_step]
            src_idx = m.d_out_step
            while plan.steps[src_idx].node.op in ("broadcast", "reshape") and plan.steps[src_idx].inputs:
                src_idx = plan.steps[src_idx].inputs[0]
            src_nd = plan.steps[src_idx].node
            if src_nd.op == "input" and src_nd.attrs.get("name") == "bar_energy":
                bwd_extra[m.bwd_gather_step] = ["1.0f"]
            elif dout_st.node.op == "constant":
                is_u, uv = _uniform_constant_value(dout_st.node)
                if not is_u:
                    return None
                fv = float(uv[0]) / float(uv[1]) if isinstance(uv, tuple) else float(uv)
                bwd_extra[m.bwd_gather_step] = [f"{fv:.9e}f"]
            else:
                return None
        else:
            return None

    # Emit ONE combined SSA DAG so forward & backward share all common intermediates!
    all_steps = tuple(sorted(set(m.fwd_edge_steps) | set(m.bwd_edge_steps)))
    stmts, exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        all_steps,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=None,
        src_type_e_step=None,
        extra_inputs=bwd_extra,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="pe",
    )
    pay_expr = exprs[m.payload_step][0]
    eg_exprs = exprs[m.edge_grad_step]
    return m, stmts, pay_expr, (eg_exprs[0], eg_exprs[1], eg_exprs[2]), b"".join(arena_chunks)


def _format_static_arena_bytes(arena_bytes: bytes) -> str:
    if not arena_bytes:
        return "alignas(16) static const uint8_t kStaticArena[16] = {0};"
    hex_vals = ", ".join(f"0x{b:02x}u" for b in arena_bytes)
    return f"alignas(16) static const uint8_t kStaticArena[{len(arena_bytes)}] = {{{hex_vals}}};"


def _emit_cpu_pair_source(
    *,
    stmts: list[str],
    pay_expr: str,
    eg_exprs: tuple[str, str, str],
    arena_bytes: bytes,
    rcut: float,
    is_symmetric: bool,
    enable_xla_ffi: bool,
) -> str:
    """Emit standalone C++17 + OpenMP cell-list + Verlet skin + fused edge-demat source."""
    body = "\n  ".join(stmts)
    arena_decl = _format_static_arena_bytes(arena_bytes)
    sym_flag = 1 if is_symmetric else 0

    ffi_block = ""
    if enable_xla_ffi:
        ffi_block = """
#include "xla/ffi/api/ffi.h"

static xla::ffi::Error gc_pair_xla_cpu_impl(
    xla::ffi::Buffer<xla::ffi::F32> pos,
    xla::ffi::ResultBuffer<xla::ffi::F32> out_e,
    xla::ffi::ResultBuffer<xla::ffi::F32> out_grad,
    double lx, double ly, double lz, int32_t is_periodic) {
  const auto dims = pos.dimensions();
  if (dims.size() != 2 || dims[1] != 3) {
    return xla::ffi::Error::InvalidArgument("pos must have shape (N, 3)");
  }
  const int32_t n_atoms = static_cast<int32_t>(dims[0]);
  const double box[3] = {lx, ly, lz};
  const int rc = gc_pair_cpu_eval(
      pos.typed_data(), n_atoms, box, is_periodic,
      out_e->typed_data(), out_grad->typed_data());
  if (rc != 0) {
    return xla::ffi::Error::Internal("gc_pair_cpu_eval failed");
  }
  return xla::ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    gc_pair_xla_cpu_ffi,
    gc_pair_xla_cpu_impl,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Attr<double>("lx")
        .Attr<double>("ly")
        .Attr<double>("lz")
        .Attr<int32_t>("is_periodic"));
"""

    return f"""#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef __ldg
#define __ldg(p) (*(p))
#endif

static inline float gqc_rsqrtf(float x) {{ return 1.0f / std::sqrt(x); }}
#ifndef rsqrtf
#define rsqrtf(x) gqc_rsqrtf(x)
#endif
static inline float gqc_safe_div(float a, float b) {{ return (b != 0.0f) ? (a / b) : 0.0f; }}
static inline float gqc_scaled_bilinear(
    float a, float b, float c, float d, float e, float f) {{
  const double den = static_cast<double>(e) * static_cast<double>(f);
  if (den == 0.0) return 0.0f;
  const double num =
      static_cast<double>(a) * static_cast<double>(b) -
      static_cast<double>(c) * static_cast<double>(d);
  return static_cast<float>(num / den);
}}

{arena_decl}

static constexpr float kRcut = {rcut:.9e}f;
static constexpr float kRcutSq = {rcut * rcut:.9e}f;
static constexpr int kIsSymmetric = {sym_flag};

static inline void eval_edge_fwd_bwd(
    float dx, float dy, float dz,
    const uint8_t* static_arena,
    float& out_u, float& egx, float& egy, float& egz) {{
  (void)static_arena;
  {body}
  out_u = {pay_expr};
  egx = {eg_exprs[0]};
  egy = {eg_exprs[1]};
  egz = {eg_exprs[2]};
}}
#ifdef rsqrtf
#undef rsqrtf
#endif

struct CpuVerletState {{
  std::mutex mu;
  int32_t cached_n = -1;
  int32_t cached_periodic = -1;
  double cached_box[3] = {{0.0, 0.0, 0.0}};
  float skin = 0.0f;
  std::vector<float> ref_pos;
  std::vector<int32_t> row_ptr;
  std::vector<int32_t> col_idx;
  // Scratch cell-list buffers reused across rebuilds.
  std::vector<int32_t> atom_cell;
  std::vector<int32_t> cell_count;
  std::vector<int32_t> cell_start;
  std::vector<int32_t> cell_cursor;
  std::vector<int32_t> sorted_idx;
  std::vector<float> sorted_pos;
  std::vector<int32_t> counts;
}};

static CpuVerletState g_cpu_state;

static inline float mic_delta(float d, float L, float invL) {{
  return d - L * std::rintf(d * invL);
}}

static inline int pair_omp_threads(int32_t n) {{
#ifdef _OPENMP
  const int max_t = omp_get_max_threads();
  const int want = std::max(1, static_cast<int>(n / 256));
  return std::min(max_t, want);
#else
  (void)n;
  return 1;
#endif
}}

static void rebuild_verlet_cpu(
    CpuVerletState& st,
    const float* pos,
    int32_t n,
    const double* box,
    int32_t is_periodic) {{
  const float Lx = is_periodic ? static_cast<float>(box[0]) : 0.0f;
  const float Ly = is_periodic ? static_cast<float>(box[1]) : 0.0f;
  const float Lz = is_periodic ? static_cast<float>(box[2]) : 0.0f;
  const float invLx = is_periodic ? (1.0f / Lx) : 0.0f;
  const float invLy = is_periodic ? (1.0f / Ly) : 0.0f;
  const float invLz = is_periodic ? (1.0f / Lz) : 0.0f;

  float skin = std::max(0.4f, 0.15f * kRcut);
  bool use_all_pairs = false;
  if (is_periodic) {{
    const float minL = std::min(Lx, std::min(Ly, Lz));
    if (minL < 2.0f * kRcut + 1e-4f) {{
      skin = 0.0f;
      use_all_pairs = true;
    }} else {{
      skin = std::min(skin, std::max(0.0f, 0.5f * minL - kRcut - 1e-3f));
    }}
  }}
  const float r_list = kRcut + skin;
  const float r_list_sq = r_list * r_list;

  st.skin = skin;
  st.cached_n = n;
  st.cached_periodic = is_periodic;
  if (is_periodic) {{
    st.cached_box[0] = box[0];
    st.cached_box[1] = box[1];
    st.cached_box[2] = box[2];
  }} else {{
    st.cached_box[0] = st.cached_box[1] = st.cached_box[2] = 0.0;
  }}
  st.ref_pos.assign(pos, pos + static_cast<size_t>(n) * 3);
  st.counts.assign(n, 0);
  st.row_ptr.resize(n + 1);

  if (use_all_pairs || n <= 64) {{
    #pragma omp parallel for if(n >= 512) num_threads(pair_omp_threads(n)) schedule(static)
    for (int32_t i = 0; i < n; ++i) {{
      const float xi = pos[3 * i + 0];
      const float yi = pos[3 * i + 1];
      const float zi = pos[3 * i + 2];
      int32_t cnt = 0;
      for (int32_t j = 0; j < n; ++j) {{
        if (j == i) continue;
        float dx = pos[3 * j + 0] - xi;
        float dy = pos[3 * j + 1] - yi;
        float dz = pos[3 * j + 2] - zi;
        if (is_periodic) {{
          dx = mic_delta(dx, Lx, invLx);
          dy = mic_delta(dy, Ly, invLy);
          dz = mic_delta(dz, Lz, invLz);
        }}
        if (dx * dx + dy * dy + dz * dz < r_list_sq) ++cnt;
      }}
      st.counts[i] = cnt;
    }}
    st.row_ptr[0] = 0;
    for (int32_t i = 0; i < n; ++i) st.row_ptr[i + 1] = st.row_ptr[i] + st.counts[i];
    st.col_idx.resize(st.row_ptr[n]);
    #pragma omp parallel for if(n >= 512) num_threads(pair_omp_threads(n)) schedule(static)
    for (int32_t i = 0; i < n; ++i) {{
      const float xi = pos[3 * i + 0];
      const float yi = pos[3 * i + 1];
      const float zi = pos[3 * i + 2];
      int32_t off = st.row_ptr[i];
      for (int32_t j = 0; j < n; ++j) {{
        if (j == i) continue;
        float dx = pos[3 * j + 0] - xi;
        float dy = pos[3 * j + 1] - yi;
        float dz = pos[3 * j + 2] - zi;
        if (is_periodic) {{
          dx = mic_delta(dx, Lx, invLx);
          dy = mic_delta(dy, Ly, invLy);
          dz = mic_delta(dz, Lz, invLz);
        }}
        if (dx * dx + dy * dy + dz * dz < r_list_sq) st.col_idx[off++] = j;
      }}
    }}
    return;
  }}

  float ox = 0.0f, oy = 0.0f, oz = 0.0f;
  float sx = Lx, sy = Ly, sz = Lz;
  if (!is_periodic) {{
    float x0 = pos[0], x1 = pos[0], y0 = pos[1], y1 = pos[1], z0 = pos[2], z1 = pos[2];
    for (int32_t i = 1; i < n; ++i) {{
      x0 = std::min(x0, pos[3 * i + 0]); x1 = std::max(x1, pos[3 * i + 0]);
      y0 = std::min(y0, pos[3 * i + 1]); y1 = std::max(y1, pos[3 * i + 1]);
      z0 = std::min(z0, pos[3 * i + 2]); z1 = std::max(z1, pos[3 * i + 2]);
    }}
    ox = x0; oy = y0; oz = z0;
    sx = std::max(x1 - x0 + 1e-3f, r_list);
    sy = std::max(y1 - y0 + 1e-3f, r_list);
    sz = std::max(z1 - z0 + 1e-3f, r_list);
  }}
  const int32_t min_nc = is_periodic ? 3 : 1;
  const int32_t ncx = std::max(min_nc, std::min(128, static_cast<int32_t>(sx / r_list)));
  const int32_t ncy = std::max(min_nc, std::min(128, static_cast<int32_t>(sy / r_list)));
  const int32_t ncz = std::max(min_nc, std::min(128, static_cast<int32_t>(sz / r_list)));
  const float inv_cx = static_cast<float>(ncx) / sx;
  const float inv_cy = static_cast<float>(ncy) / sy;
  const float inv_cz = static_cast<float>(ncz) / sz;
  const int32_t ncells = ncx * ncy * ncz;

  st.atom_cell.resize(n);
  st.cell_count.assign(ncells, 0);
  for (int32_t i = 0; i < n; ++i) {{
    float rx = pos[3 * i + 0] - ox;
    float ry = pos[3 * i + 1] - oy;
    float rz = pos[3 * i + 2] - oz;
    if (is_periodic) {{
      rx -= Lx * std::floor(rx * invLx);
      ry -= Ly * std::floor(ry * invLy);
      rz -= Lz * std::floor(rz * invLz);
    }}
    int32_t cx = std::max(0, std::min(ncx - 1, static_cast<int32_t>(rx * inv_cx)));
    int32_t cy = std::max(0, std::min(ncy - 1, static_cast<int32_t>(ry * inv_cy)));
    int32_t cz = std::max(0, std::min(ncz - 1, static_cast<int32_t>(rz * inv_cz)));
    const int32_t c = cx + ncx * (cy + ncy * cz);
    st.atom_cell[i] = c;
    st.cell_count[c] += 1;
  }}

  st.cell_start.resize(ncells + 1);
  st.cell_start[0] = 0;
  for (int32_t c = 0; c < ncells; ++c) st.cell_start[c + 1] = st.cell_start[c] + st.cell_count[c];
  st.cell_cursor.assign(st.cell_start.begin(), st.cell_start.begin() + ncells);
  st.sorted_idx.resize(n);
  st.sorted_pos.resize(static_cast<size_t>(n) * 3);
  for (int32_t i = 0; i < n; ++i) {{
    const int32_t p = st.cell_cursor[st.atom_cell[i]]++;
    st.sorted_idx[p] = i;
    st.sorted_pos[3 * p + 0] = pos[3 * i + 0];
    st.sorted_pos[3 * p + 1] = pos[3 * i + 1];
    st.sorted_pos[3 * p + 2] = pos[3 * i + 2];
  }}

  const int32_t* cell_start = st.cell_start.data();
  const int32_t* sorted_idx = st.sorted_idx.data();
  const float* sorted_pos = st.sorted_pos.data();
  const int32_t* atom_cell = st.atom_cell.data();

  #pragma omp parallel for if(n >= 512) num_threads(pair_omp_threads(n)) schedule(static)
  for (int32_t i = 0; i < n; ++i) {{
    const int32_t c = atom_cell[i];
    const int32_t cx = c % ncx;
    const int32_t cy = (c / ncx) % ncy;
    const int32_t cz = c / (ncx * ncy);
    const float xi = pos[3 * i + 0];
    const float yi = pos[3 * i + 1];
    const float zi = pos[3 * i + 2];
    int32_t cnt = 0;
    for (int32_t dz_c = -1; dz_c <= 1; ++dz_c) {{
      int32_t nz = cz + dz_c;
      if (is_periodic) {{
        if (nz < 0) nz += ncz;
        else if (nz >= ncz) nz -= ncz;
      }} else if (nz < 0 || nz >= ncz) continue;
      for (int32_t dy_c = -1; dy_c <= 1; ++dy_c) {{
        int32_t ny = cy + dy_c;
        if (is_periodic) {{
          if (ny < 0) ny += ncy;
          else if (ny >= ncy) ny -= ncy;
        }} else if (ny < 0 || ny >= ncy) continue;
        const int32_t base_yz = ncx * (ny + ncy * nz);
        for (int32_t dx_c = -1; dx_c <= 1; ++dx_c) {{
          int32_t nx = cx + dx_c;
          if (is_periodic) {{
            if (nx < 0) nx += ncx;
            else if (nx >= ncx) nx -= ncx;
          }} else if (nx < 0 || nx >= ncx) continue;
          const int32_t nc = nx + base_yz;
          const int32_t beg = cell_start[nc];
          const int32_t end = cell_start[nc + 1];
          for (int32_t p = beg; p < end; ++p) {{
            const int32_t j = sorted_idx[p];
            if (j == i) continue;
            float dx = sorted_pos[3 * p + 0] - xi;
            float dy = sorted_pos[3 * p + 1] - yi;
            float dz = sorted_pos[3 * p + 2] - zi;
            if (is_periodic) {{
              dx = mic_delta(dx, Lx, invLx);
              dy = mic_delta(dy, Ly, invLy);
              dz = mic_delta(dz, Lz, invLz);
            }}
            if (dx * dx + dy * dy + dz * dz < r_list_sq) ++cnt;
          }}
        }}
      }}
    }}
    st.counts[i] = cnt;
  }}

  st.row_ptr[0] = 0;
  for (int32_t i = 0; i < n; ++i) st.row_ptr[i + 1] = st.row_ptr[i] + st.counts[i];
  st.col_idx.resize(st.row_ptr[n]);
  int32_t* col_idx = st.col_idx.data();
  const int32_t* row_ptr = st.row_ptr.data();

  #pragma omp parallel for if(n >= 512) num_threads(pair_omp_threads(n)) schedule(static)
  for (int32_t i = 0; i < n; ++i) {{
    const int32_t c = atom_cell[i];
    const int32_t cx = c % ncx;
    const int32_t cy = (c / ncx) % ncy;
    const int32_t cz = c / (ncx * ncy);
    const float xi = pos[3 * i + 0];
    const float yi = pos[3 * i + 1];
    const float zi = pos[3 * i + 2];
    int32_t off = row_ptr[i];
    for (int32_t dz_c = -1; dz_c <= 1; ++dz_c) {{
      int32_t nz = cz + dz_c;
      if (is_periodic) {{
        if (nz < 0) nz += ncz;
        else if (nz >= ncz) nz -= ncz;
      }} else if (nz < 0 || nz >= ncz) continue;
      for (int32_t dy_c = -1; dy_c <= 1; ++dy_c) {{
        int32_t ny = cy + dy_c;
        if (is_periodic) {{
          if (ny < 0) ny += ncy;
          else if (ny >= ncy) ny -= ncy;
        }} else if (ny < 0 || ny >= ncy) continue;
        const int32_t base_yz = ncx * (ny + ncy * nz);
        for (int32_t dx_c = -1; dx_c <= 1; ++dx_c) {{
          int32_t nx = cx + dx_c;
          if (is_periodic) {{
            if (nx < 0) nx += ncx;
            else if (nx >= ncx) nx -= ncx;
          }} else if (nx < 0 || nx >= ncx) continue;
          const int32_t nc = nx + base_yz;
          const int32_t beg = cell_start[nc];
          const int32_t end = cell_start[nc + 1];
          for (int32_t p = beg; p < end; ++p) {{
            const int32_t j = sorted_idx[p];
            if (j == i) continue;
            float dx = sorted_pos[3 * p + 0] - xi;
            float dy = sorted_pos[3 * p + 1] - yi;
            float dz = sorted_pos[3 * p + 2] - zi;
            if (is_periodic) {{
              dx = mic_delta(dx, Lx, invLx);
              dy = mic_delta(dy, Ly, invLy);
              dz = mic_delta(dz, Lz, invLz);
            }}
            if (dx * dx + dy * dy + dz * dz < r_list_sq) col_idx[off++] = j;
          }}
        }}
      }}
    }}
  }}
}}

extern "C" int gc_pair_cpu_eval(
    const float* pos,
    int32_t n_atoms,
    const double* box,
    int32_t is_periodic,
    float* out_e,
    float* out_grad) {{
  if (n_atoms <= 0) {{
    out_e[0] = 0.0f;
    return 0;
  }}
  std::lock_guard<std::mutex> lock(g_cpu_state.mu);
  CpuVerletState& st = g_cpu_state;

  bool need_rebuild = (st.cached_n != n_atoms) || (st.cached_periodic != is_periodic);
  if (!need_rebuild && is_periodic) {{
    need_rebuild = (st.cached_box[0] != box[0] || st.cached_box[1] != box[1] || st.cached_box[2] != box[2]);
  }}
  if (!need_rebuild) {{
    const float half_skin_sq = (0.5f * st.skin) * (0.5f * st.skin);
    const float* ref = st.ref_pos.data();
    int hit_miss = 0;
    const float Lx = is_periodic ? static_cast<float>(box[0]) : 0.0f;
    const float Ly = is_periodic ? static_cast<float>(box[1]) : 0.0f;
    const float Lz = is_periodic ? static_cast<float>(box[2]) : 0.0f;
    const float invLx = is_periodic ? (1.0f / Lx) : 0.0f;
    const float invLy = is_periodic ? (1.0f / Ly) : 0.0f;
    const float invLz = is_periodic ? (1.0f / Lz) : 0.0f;
    #pragma omp parallel for if(n_atoms >= 512) num_threads(pair_omp_threads(n_atoms)) schedule(static) reduction(|:hit_miss)
    for (int32_t i = 0; i < n_atoms; ++i) {{
      float dx = pos[3 * i + 0] - ref[3 * i + 0];
      float dy = pos[3 * i + 1] - ref[3 * i + 1];
      float dz = pos[3 * i + 2] - ref[3 * i + 2];
      if (is_periodic) {{
        dx = mic_delta(dx, Lx, invLx);
        dy = mic_delta(dy, Ly, invLy);
        dz = mic_delta(dz, Lz, invLz);
      }}
      if (dx * dx + dy * dy + dz * dz > half_skin_sq) hit_miss = 1;
    }}
    need_rebuild = (hit_miss != 0);
  }}
  if (need_rebuild) {{
    rebuild_verlet_cpu(st, pos, n_atoms, box, is_periodic);
  }}

  const int32_t* row_ptr = st.row_ptr.data();
  const int32_t* col_idx = st.col_idx.data();
  const float Lx = is_periodic ? static_cast<float>(box[0]) : 0.0f;
  const float Ly = is_periodic ? static_cast<float>(box[1]) : 0.0f;
  const float Lz = is_periodic ? static_cast<float>(box[2]) : 0.0f;
  const float invLx = is_periodic ? (1.0f / Lx) : 0.0f;
  const float invLy = is_periodic ? (1.0f / Ly) : 0.0f;
  const float invLz = is_periodic ? (1.0f / Lz) : 0.0f;

  if (!kIsSymmetric) {{
    std::memset(out_grad, 0, static_cast<size_t>(n_atoms) * 3 * sizeof(float));
  }}

  double e_tot = 0.0;
  #pragma omp parallel for if(n_atoms >= 512) num_threads(pair_omp_threads(n_atoms)) schedule(static) reduction(+:e_tot)
  for (int32_t i = 0; i < n_atoms; ++i) {{
    const float xi = pos[3 * i + 0];
    const float yi = pos[3 * i + 1];
    const float zi = pos[3 * i + 2];
    const int32_t beg = row_ptr[i];
    const int32_t end = row_ptr[i + 1];
    double e_loc = 0.0;
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int32_t p = beg; p < end; ++p) {{
      const int32_t j = col_idx[p];
      float dx = pos[3 * j + 0] - xi;
      float dy = pos[3 * j + 1] - yi;
      float dz = pos[3 * j + 2] - zi;
      if (is_periodic) {{
        dx = mic_delta(dx, Lx, invLx);
        dy = mic_delta(dy, Ly, invLy);
        dz = mic_delta(dz, Lz, invLz);
      }}
      const float r2 = dx * dx + dy * dy + dz * dz;
      if (r2 <= 0.0f || r2 >= kRcutSq) continue;
      float u_val = 0.0f, egx = 0.0f, egy = 0.0f, egz = 0.0f;
      eval_edge_fwd_bwd(dx, dy, dz, kStaticArena, u_val, egx, egy, egz);
      e_loc += static_cast<double>(u_val);
      if (kIsSymmetric) {{
        gx += egx;
        gy += egy;
        gz += egz;
      }} else {{
        gx -= egx;
        gy -= egy;
        gz -= egz;
        #pragma omp atomic
        out_grad[3 * j + 0] += egx;
        #pragma omp atomic
        out_grad[3 * j + 1] += egy;
        #pragma omp atomic
        out_grad[3 * j + 2] += egz;
      }}
    }}
    e_tot += e_loc;
    if (kIsSymmetric) {{
      out_grad[3 * i + 0] = -2.0f * gx;
      out_grad[3 * i + 1] = -2.0f * gy;
      out_grad[3 * i + 2] = -2.0f * gz;
    }} else {{
      #pragma omp atomic
      out_grad[3 * i + 0] += gx;
      #pragma omp atomic
      out_grad[3 * i + 1] += gy;
      #pragma omp atomic
      out_grad[3 * i + 2] += gz;
    }}
  }}
  out_e[0] = static_cast<float>(e_tot);
  return 0;
}}
{ffi_block}
"""


def _emit_cuda_pair_source(
    *,
    stmts: list[str],
    pay_expr: str,
    eg_exprs: tuple[str, str, str],
    arena_bytes: bytes,
    rcut: float,
    is_symmetric: bool,
    enable_xla_ffi: bool,
) -> str:
    """Emit standalone GPU-resident CUDA cell-list + Verlet skin + Pass 3 edge-demat source."""
    body = "\n  ".join(stmts)
    arena_decl = (
        f"__constant__ uint8_t kStaticArena[{max(len(arena_bytes), 16)}] = {{"
        + (", ".join(f"0x{b:02x}u" for b in arena_bytes) if arena_bytes else "0")
        + "};"
    )
    sym_flag = 1 if is_symmetric else 0

    ffi_block = ""
    if enable_xla_ffi:
        ffi_block = """
#include "xla/ffi/api/ffi.h"

static xla::ffi::Error gc_pair_xla_cuda_impl(
    cudaStream_t stream,
    xla::ffi::Buffer<xla::ffi::F32> pos,
    xla::ffi::ResultBuffer<xla::ffi::F32> out_e,
    xla::ffi::ResultBuffer<xla::ffi::F32> out_grad,
    double lx, double ly, double lz, int32_t is_periodic) {
  const auto dims = pos.dimensions();
  if (dims.size() != 2 || dims[1] != 3) {
    return xla::ffi::Error::InvalidArgument("pos must have shape (N, 3)");
  }
  const int32_t n_atoms = static_cast<int32_t>(dims[0]);
  const double box[3] = {lx, ly, lz};
  const int rc = gc_pair_cuda_eval_device(
      pos.typed_data(), n_atoms, box, is_periodic,
      out_e->typed_data(), out_grad->typed_data(), stream);
  if (rc != 0) {
    return xla::ffi::Error::Internal("gc_pair_cuda_eval_device failed");
  }
  return xla::ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    gc_pair_xla_cuda_ffi,
    gc_pair_xla_cuda_impl,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
        .Arg<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Ret<xla::ffi::Buffer<xla::ffi::F32>>()
        .Attr<double>("lx")
        .Attr<double>("ly")
        .Attr<double>("lz")
        .Attr<int32_t>("is_periodic"));
"""

    return f"""#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

{arena_decl}

static constexpr float kRcut = {rcut:.9e}f;
static constexpr float kRcutSq = {rcut * rcut:.9e}f;
static constexpr int kIsSymmetric = {sym_flag};

__device__ __forceinline__ float gqc_safe_div(float a, float b) {{
  return (b != 0.0f) ? (a / b) : 0.0f;
}}
__device__ __forceinline__ float gqc_scaled_bilinear(
    float a, float b, float c, float d, float e, float f) {{
  const double den = static_cast<double>(e) * static_cast<double>(f);
  if (den == 0.0) return 0.0f;
  const double num =
      static_cast<double>(a) * static_cast<double>(b) -
      static_cast<double>(c) * static_cast<double>(d);
  return static_cast<float>(num / den);
}}
__device__ __forceinline__ float mic_delta_d(float d, float L, float invL) {{
  return d - L * rintf(d * invL);
}}

__device__ __forceinline__ void eval_edge_fwd_bwd_dev(
    float dx, float dy, float dz,
    const uint8_t* static_arena,
    float& out_u, float& egx, float& egy, float& egz) {{
  (void)static_arena;
  {body}
  out_u = {pay_expr};
  egx = {eg_exprs[0]};
  egy = {eg_exprs[1]};
  egz = {eg_exprs[2]};
}}

__global__ void prep_and_check_skin_k(
    const float* __restrict__ pos,
    const int32_t* __restrict__ sorted_idx,
    const float4* __restrict__ ref_sorted_pos4,
    float4* __restrict__ sorted_pos4,
    int32_t n,
    float Lx, float Ly, float Lz,
    float invLx, float invLy, float invLz,
    int32_t is_periodic,
    float half_skin_sq,
    int32_t* __restrict__ d_flag,
    float* __restrict__ out_e,
    float* __restrict__ out_grad) {{
  const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t == 0) {{
    out_e[0] = 0.0f;
  }}
  if (t >= n) return;
  const int32_t i = __ldg(sorted_idx + t);
  const float xi = __ldg(pos + 3 * i + 0);
  const float yi = __ldg(pos + 3 * i + 1);
  const float zi = __ldg(pos + 3 * i + 2);
  sorted_pos4[t] = make_float4(xi, yi, zi, 0.0f);
  if (!kIsSymmetric) {{
    out_grad[3 * t + 0] = 0.0f;
    out_grad[3 * t + 1] = 0.0f;
    out_grad[3 * t + 2] = 0.0f;
  }}
  const float4 ref = __ldg(ref_sorted_pos4 + t);
  float dx = xi - ref.x;
  float dy = yi - ref.y;
  float dz = zi - ref.z;
  if (is_periodic) {{
    dx = mic_delta_d(dx, Lx, invLx);
    dy = mic_delta_d(dy, Ly, invLy);
    dz = mic_delta_d(dz, Lz, invLz);
  }}
  if (dx * dx + dy * dy + dz * dz > half_skin_sq) {{
    d_flag[0] = 1;
  }}
}}

__global__ void assign_cells_pred_k(
    const int32_t* __restrict__ d_flag,
    const float* __restrict__ pos,
    int32_t n,
    float Lx, float Ly, float Lz,
    float invLx, float invLy, float invLz,
    float inv_cx, float inv_cy, float inv_cz,
    int32_t ncx, int32_t ncy, int32_t ncz,
    int32_t* __restrict__ atom_cell,
    int32_t* __restrict__ cell_count) {{
  if (__ldg(d_flag) == 0) return;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float rx = __ldg(pos + 3 * i + 0);
  float ry = __ldg(pos + 3 * i + 1);
  float rz = __ldg(pos + 3 * i + 2);
  rx -= Lx * floorf(rx * invLx);
  ry -= Ly * floorf(ry * invLy);
  rz -= Lz * floorf(rz * invLz);
  int32_t cx = max(0, min(ncx - 1, static_cast<int32_t>(rx * inv_cx)));
  int32_t cy = max(0, min(ncy - 1, static_cast<int32_t>(ry * inv_cy)));
  int32_t cz = max(0, min(ncz - 1, static_cast<int32_t>(rz * inv_cz)));
  const int32_t c = cx + ncx * (cy + ncy * cz);
  atom_cell[i] = c;
  atomicAdd(&cell_count[c], 1);
}}

// Single-block exact exclusive prefix sum over arbitrary ncells; also resets cell_count to 0.
__global__ void scan_cells_single_block_pred_k(
    const int32_t* __restrict__ d_flag,
    int32_t* __restrict__ cell_count,
    int32_t* __restrict__ cell_start,
    int32_t* __restrict__ cell_cursor,
    int32_t ncells) {{
  if (__ldg(d_flag) == 0) return;
  __shared__ int32_t warp_sums[32];
  __shared__ int32_t running_base;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (tid == 0) running_base = 0;
  __syncthreads();

  for (int32_t base = 0; base < ncells; base += 1024) {{
    const int32_t idx = base + tid;
    const int32_t val = (idx < ncells) ? cell_count[idx] : 0;
    if (idx < ncells) cell_count[idx] = 0;
    int32_t w = val;
    for (int off = 1; off < 32; off <<= 1) {{
      int32_t up = __shfl_up_sync(0xFFFFFFFFu, w, off);
      if (lane >= off) w += up;
    }}
    if (lane == 31) warp_sums[wid] = w;
    __syncthreads();
    if (wid == 0) {{
      int32_t ws = warp_sums[lane];
      for (int off = 1; off < 32; off <<= 1) {{
        int32_t up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
        if (lane >= off) ws += up;
      }}
      warp_sums[lane] = ws;
    }}
    __syncthreads();
    const int32_t warp_off = (wid > 0) ? warp_sums[wid - 1] : 0;
    const int32_t excl = running_base + warp_off + (w - val);
    if (idx < ncells) {{
      cell_start[idx] = excl;
      cell_cursor[idx] = excl;
    }}
    __syncthreads();
    if (tid == 0) running_base += warp_sums[31];
    __syncthreads();
  }}
  if (tid == 0) cell_start[ncells] = running_base;
}}

__global__ void scatter_sorted_pred_k(
    const int32_t* __restrict__ d_flag,
    const float* __restrict__ pos,
    const int32_t* __restrict__ atom_cell,
    int32_t* __restrict__ cell_cursor,
    int32_t* __restrict__ sorted_idx,
    int32_t* __restrict__ sorted_cell,
    float4* __restrict__ sorted_pos4,
    float4* __restrict__ ref_sorted_pos4,
    int32_t n) {{
  if (__ldg(d_flag) == 0) return;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int32_t c = atom_cell[i];
  const int32_t t = atomicAdd(&cell_cursor[c], 1);
  sorted_idx[t] = i;
  sorted_cell[t] = c;
  const float4 p4 = make_float4(
      __ldg(pos + 3 * i + 0), __ldg(pos + 3 * i + 1), __ldg(pos + 3 * i + 2), 0.0f);
  sorted_pos4[t] = p4;
  ref_sorted_pos4[t] = p4;
}}

__global__ void fill_coalesced_nl_pred_k(
    const int32_t* __restrict__ d_flag,
    const int32_t* __restrict__ sorted_cell,
    const int32_t* __restrict__ cell_start,
    const float4* __restrict__ sorted_pos4,
    int32_t n,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float Lx, float Ly, float Lz,
    float invLx, float invLy, float invLz,
    float r_list_sq,
    int32_t max_deg,
    int32_t* __restrict__ n_neigh,
    int32_t* __restrict__ col_sorted,
    int32_t* __restrict__ d_max_deg_seen) {{
  if (__ldg(d_flag) == 0) return;
  const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  const int32_t c = sorted_cell[t];
  const int32_t cx = c % ncx;
  const int32_t cy = (c / ncx) % ncy;
  const int32_t cz = c / (ncx * ncy);
  const float4 pi = __ldg(sorted_pos4 + t);
  int32_t cnt = 0;
  for (int32_t dz_c = -1; dz_c <= 1; ++dz_c) {{
    int32_t nz = cz + dz_c;
    if (nz < 0) nz += ncz;
    else if (nz >= ncz) nz -= ncz;
    for (int32_t dy_c = -1; dy_c <= 1; ++dy_c) {{
      int32_t ny = cy + dy_c;
      if (ny < 0) ny += ncy;
      else if (ny >= ncy) ny -= ncy;
      const int32_t base_yz = ncx * (ny + ncy * nz);
      for (int32_t dx_c = -1; dx_c <= 1; ++dx_c) {{
        int32_t nx = cx + dx_c;
        if (nx < 0) nx += ncx;
        else if (nx >= ncx) nx -= ncx;
        const int32_t nc = nx + base_yz;
        const int32_t beg = cell_start[nc];
        const int32_t end = cell_start[nc + 1];
        for (int32_t p = beg; p < end; ++p) {{
          if (p == t) continue;
          const float4 pj = __ldg(sorted_pos4 + p);
          float dx = mic_delta_d(pj.x - pi.x, Lx, invLx);
          float dy = mic_delta_d(pj.y - pi.y, Ly, invLy);
          float dz = mic_delta_d(pj.z - pi.z, Lz, invLz);
          if (dx * dx + dy * dy + dz * dz < r_list_sq) {{
            if (cnt < max_deg) {{
              col_sorted[static_cast<size_t>(cnt) * n + t] = p;
            }}
            ++cnt;
          }}
        }}
      }}
    }}
  }}
  if (cnt <= max_deg) {{
    n_neigh[t] = cnt;
  }} else {{
    n_neigh[t] = -1;
    atomicMax(d_max_deg_seen, cnt);
  }}
}}

__global__ void fill_all_pairs_pred_k(
    const int32_t* __restrict__ d_flag,
    const float* __restrict__ pos,
    int32_t* __restrict__ sorted_idx,
    float4* __restrict__ sorted_pos4,
    float4* __restrict__ ref_sorted_pos4,
    int32_t n,
    float Lx, float Ly, float Lz,
    float invLx, float invLy, float invLz,
    int32_t is_periodic,
    float r_list_sq,
    int32_t max_deg,
    int32_t* __restrict__ n_neigh,
    int32_t* __restrict__ col_sorted,
    int32_t* __restrict__ d_max_deg_seen) {{
  if (__ldg(d_flag) == 0) return;
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  sorted_idx[i] = i;
  const float xi = __ldg(pos + 3 * i + 0);
  const float yi = __ldg(pos + 3 * i + 1);
  const float zi = __ldg(pos + 3 * i + 2);
  const float4 p4 = make_float4(xi, yi, zi, 0.0f);
  sorted_pos4[i] = p4;
  ref_sorted_pos4[i] = p4;
  int32_t cnt = 0;
  for (int32_t j = 0; j < n; ++j) {{
    if (j == i) continue;
    float dx = __ldg(pos + 3 * j + 0) - xi;
    float dy = __ldg(pos + 3 * j + 1) - yi;
    float dz = __ldg(pos + 3 * j + 2) - zi;
    if (is_periodic) {{
      dx = mic_delta_d(dx, Lx, invLx);
      dy = mic_delta_d(dy, Ly, invLy);
      dz = mic_delta_d(dz, Lz, invLz);
    }}
    if (dx * dx + dy * dy + dz * dz < r_list_sq) {{
      if (cnt < max_deg) {{
        col_sorted[static_cast<size_t>(cnt) * n + i] = j;
      }}
      ++cnt;
    }}
  }}
  if (cnt <= max_deg) {{
    n_neigh[i] = cnt;
  }} else {{
    n_neigh[i] = -1;
    atomicMax(d_max_deg_seen, cnt);
  }}
}}

__global__ void __launch_bounds__(128) eval_fused_pair_demat_coalesced_k(
    const float4* __restrict__ sorted_pos4,
    const int32_t* __restrict__ sorted_idx,
    const int32_t* __restrict__ sorted_cell,
    const int32_t* __restrict__ cell_start,
    const int32_t* __restrict__ n_neigh,
    const int32_t* __restrict__ col_sorted,
    int32_t n,
    int32_t ncx, int32_t ncy, int32_t ncz,
    int32_t use_cell_list,
    float Lx, float Ly, float Lz,
    float invLx, float invLy, float invLz,
    int32_t is_periodic,
    int32_t* __restrict__ d_flag,
    float* __restrict__ out_e,
    float* __restrict__ out_grad) {{
  const int32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t == 0) {{
    d_flag[0] = 0;
  }}
  double e_loc = 0.0;
  if (t < n) {{
    const float4 pi = __ldg(sorted_pos4 + t);
    const int32_t orig_i = __ldg(sorted_idx + t);
    const int32_t deg = __ldg(n_neigh + t);
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;

    if (deg >= 0) {{
      // Fast path: 100% warp-coalesced col_sorted[k * n + t] + 128-bit float4 L1-cached loads.
      for (int32_t k = 0; k < deg; ++k) {{
        const int32_t p = __ldg(col_sorted + static_cast<size_t>(k) * n + t);
        const float4 pj = __ldg(sorted_pos4 + p);
        float dx = pj.x - pi.x;
        float dy = pj.y - pi.y;
        float dz = pj.z - pi.z;
        if (is_periodic) {{
          dx = mic_delta_d(dx, Lx, invLx);
          dy = mic_delta_d(dy, Ly, invLy);
          dz = mic_delta_d(dz, Lz, invLz);
        }}
        const float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= 0.0f || r2 >= kRcutSq) continue;
        float u_val = 0.0f, egx = 0.0f, egy = 0.0f, egz = 0.0f;
        eval_edge_fwd_bwd_dev(dx, dy, dz, kStaticArena, u_val, egx, egy, egz);
        e_loc += static_cast<double>(u_val);
        if (kIsSymmetric) {{
          gx += egx;
          gy += egy;
          gz += egz;
        }} else {{
          const int32_t orig_j = __ldg(sorted_idx + p);
          gx -= egx;
          gy -= egy;
          gz -= egz;
          atomicAdd(out_grad + 3 * orig_j + 0, egx);
          atomicAdd(out_grad + 3 * orig_j + 1, egy);
          atomicAdd(out_grad + 3 * orig_j + 2, egz);
        }}
      }}
    }} else if (use_cell_list) {{
      // Exact fallback if atom t exceeded max_deg during a density spike.
      const int32_t c = sorted_cell[t];
      const int32_t cx = c % ncx;
      const int32_t cy = (c / ncx) % ncy;
      const int32_t cz = c / (ncx * ncy);
      for (int32_t dz_c = -1; dz_c <= 1; ++dz_c) {{
        int32_t nz = cz + dz_c;
        if (nz < 0) nz += ncz;
        else if (nz >= ncz) nz -= ncz;
        for (int32_t dy_c = -1; dy_c <= 1; ++dy_c) {{
          int32_t ny = cy + dy_c;
          if (ny < 0) ny += ncy;
          else if (ny >= ncy) ny -= ncy;
          const int32_t base_yz = ncx * (ny + ncy * nz);
          for (int32_t dx_c = -1; dx_c <= 1; ++dx_c) {{
            int32_t nx = cx + dx_c;
            if (nx < 0) nx += ncx;
            else if (nx >= ncx) nx -= ncx;
            const int32_t nc = nx + base_yz;
            const int32_t beg = cell_start[nc];
            const int32_t end = cell_start[nc + 1];
            for (int32_t p = beg; p < end; ++p) {{
              if (p == t) continue;
              const float4 pj = __ldg(sorted_pos4 + p);
              float dx = mic_delta_d(pj.x - pi.x, Lx, invLx);
              float dy = mic_delta_d(pj.y - pi.y, Ly, invLy);
              float dz = mic_delta_d(pj.z - pi.z, Lz, invLz);
              const float r2 = dx * dx + dy * dy + dz * dz;
              if (r2 <= 0.0f || r2 >= kRcutSq) continue;
              float u_val = 0.0f, egx = 0.0f, egy = 0.0f, egz = 0.0f;
              eval_edge_fwd_bwd_dev(dx, dy, dz, kStaticArena, u_val, egx, egy, egz);
              e_loc += static_cast<double>(u_val);
              if (kIsSymmetric) {{
                gx += egx;
                gy += egy;
                gz += egz;
              }} else {{
                const int32_t orig_j = __ldg(sorted_idx + p);
                gx -= egx;
                gy -= egy;
                gz -= egz;
                atomicAdd(out_grad + 3 * orig_j + 0, egx);
                atomicAdd(out_grad + 3 * orig_j + 1, egy);
                atomicAdd(out_grad + 3 * orig_j + 2, egz);
              }}
            }}
          }}
        }}
      }}
    }} else {{
      for (int32_t p = 0; p < n; ++p) {{
        if (p == t) continue;
        const float4 pj = __ldg(sorted_pos4 + p);
        float dx = pj.x - pi.x;
        float dy = pj.y - pi.y;
        float dz = pj.z - pi.z;
        if (is_periodic) {{
          dx = mic_delta_d(dx, Lx, invLx);
          dy = mic_delta_d(dy, Ly, invLy);
          dz = mic_delta_d(dz, Lz, invLz);
        }}
        const float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= 0.0f || r2 >= kRcutSq) continue;
        float u_val = 0.0f, egx = 0.0f, egy = 0.0f, egz = 0.0f;
        eval_edge_fwd_bwd_dev(dx, dy, dz, kStaticArena, u_val, egx, egy, egz);
        e_loc += static_cast<double>(u_val);
        if (kIsSymmetric) {{
          gx += egx;
          gy += egy;
          gz += egz;
        }} else {{
          const int32_t orig_j = __ldg(sorted_idx + p);
          gx -= egx;
          gy -= egy;
          gz -= egz;
          atomicAdd(out_grad + 3 * orig_j + 0, egx);
          atomicAdd(out_grad + 3 * orig_j + 1, egy);
          atomicAdd(out_grad + 3 * orig_j + 2, egz);
        }}
      }}
    }}

    if (kIsSymmetric) {{
      out_grad[3 * orig_i + 0] = -2.0f * gx;
      out_grad[3 * orig_i + 1] = -2.0f * gy;
      out_grad[3 * orig_i + 2] = -2.0f * gz;
    }} else {{
      atomicAdd(out_grad + 3 * orig_i + 0, gx);
      atomicAdd(out_grad + 3 * orig_i + 1, gy);
      atomicAdd(out_grad + 3 * orig_i + 2, gz);
    }}
  }}
  // Block reduction for total energy (float32 output via double warp/block sum).
  for (int off = 16; off > 0; off >>= 1) {{
    e_loc += __shfl_down_sync(0xFFFFFFFFu, e_loc, off);
  }}
  __shared__ double sm_e[4];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) sm_e[wid] = e_loc;
  __syncthreads();
  if (wid == 0) {{
    double bsum = (lane < 4) ? sm_e[lane] : 0.0;
    for (int off = 2; off > 0; off >>= 1) {{
      bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off);
    }}
    if (lane == 0 && bsum != 0.0) {{
      atomicAdd(out_e, static_cast<float>(bsum));
    }}
  }}
}}

struct CudaVerletState {{
  std::mutex mu;
  int32_t cached_n = -1;
  int32_t cached_periodic = -1;
  double cached_box[3] = {{0.0, 0.0, 0.0}};
  float skin = 0.0f;
  int32_t ncx = 0, ncy = 0, ncz = 0;
  int32_t use_cell_list = 0;
  int32_t max_deg = 64;

  int32_t cap_n = 0;
  int32_t cap_cells = 0;
  size_t cap_col_elems = 0;

  int32_t* d_atom_cell = nullptr;
  int32_t* d_sorted_idx = nullptr;
  int32_t* d_sorted_cell = nullptr;
  float4* d_sorted_pos4 = nullptr;
  float4* d_ref_sorted_pos4 = nullptr;
  int32_t* d_n_neigh = nullptr;
  int32_t* d_col_sorted = nullptr;
  int32_t* d_cell_count = nullptr;
  int32_t* d_cell_start = nullptr;
  int32_t* d_cell_cursor = nullptr;
  int32_t* d_flag = nullptr;
  int32_t* d_max_deg_seen = nullptr;

  // Scratch buffers for host-eval fallback.
  float* d_host_pos = nullptr;
  float* d_host_e = nullptr;
  float* d_host_grad = nullptr;
  int32_t cap_host_n = 0;
}};

static CudaVerletState g_cuda_state;

static void ensure_col_sorted(CudaVerletState& st, int32_t n_atoms, int32_t max_deg) {{
  const size_t need = static_cast<size_t>(n_atoms) * static_cast<size_t>(max_deg);
  if (need > st.cap_col_elems) {{
    if (st.d_col_sorted) cudaFree(st.d_col_sorted);
    const size_t cap = std::max(need, static_cast<size_t>(1024));
    cudaMalloc(&st.d_col_sorted, cap * sizeof(int32_t));
    st.cap_col_elems = cap;
  }}
}}

extern "C" int gc_pair_cuda_eval_device(
    const float* d_pos,
    int32_t n_atoms,
    const double* box,
    int32_t is_periodic,
    float* d_out_e,
    float* d_out_grad,
    cudaStream_t stream) {{
  if (n_atoms <= 0) {{
    cudaMemsetAsync(d_out_e, 0, sizeof(float), stream);
    return 0;
  }}
  std::lock_guard<std::mutex> lock(g_cuda_state.mu);
  CudaVerletState& st = g_cuda_state;

  if (!st.d_flag) {{
    cudaMalloc(&st.d_flag, sizeof(int32_t));
    cudaMalloc(&st.d_max_deg_seen, sizeof(int32_t));
  }}
  if (n_atoms > st.cap_n) {{
    if (st.d_atom_cell) cudaFree(st.d_atom_cell);
    if (st.d_sorted_idx) cudaFree(st.d_sorted_idx);
    if (st.d_sorted_cell) cudaFree(st.d_sorted_cell);
    if (st.d_sorted_pos4) cudaFree(st.d_sorted_pos4);
    if (st.d_ref_sorted_pos4) cudaFree(st.d_ref_sorted_pos4);
    if (st.d_n_neigh) cudaFree(st.d_n_neigh);
    const int32_t cap = std::max(n_atoms, 256);
    cudaMalloc(&st.d_atom_cell, cap * sizeof(int32_t));
    cudaMalloc(&st.d_sorted_idx, cap * sizeof(int32_t));
    cudaMalloc(&st.d_sorted_cell, cap * sizeof(int32_t));
    cudaMalloc(&st.d_sorted_pos4, cap * sizeof(float4));
    cudaMalloc(&st.d_ref_sorted_pos4, cap * sizeof(float4));
    cudaMalloc(&st.d_n_neigh, cap * sizeof(int32_t));
    st.cap_n = cap;
  }}

  const float Lx = is_periodic ? static_cast<float>(box[0]) : 0.0f;
  const float Ly = is_periodic ? static_cast<float>(box[1]) : 0.0f;
  const float Lz = is_periodic ? static_cast<float>(box[2]) : 0.0f;
  const float invLx = is_periodic ? (1.0f / Lx) : 0.0f;
  const float invLy = is_periodic ? (1.0f / Ly) : 0.0f;
  const float invLz = is_periodic ? (1.0f / Lz) : 0.0f;
  const int32_t grid_n = (n_atoms + 255) / 256;

  bool is_init = (st.cached_n != n_atoms) || (st.cached_periodic != is_periodic);
  if (!is_init && is_periodic) {{
    is_init = (st.cached_box[0] != box[0] || st.cached_box[1] != box[1] || st.cached_box[2] != box[2]);
  }}

  if (is_init) {{
    float skin = std::max(0.4f, 0.15f * kRcut);
    bool use_all_pairs = (!is_periodic) || (n_atoms <= 64);
    if (is_periodic) {{
      const float minL = std::min(Lx, std::min(Ly, Lz));
      if (minL < 2.0f * kRcut + 1e-4f) {{
        skin = 0.0f;
        use_all_pairs = true;
      }} else {{
        skin = std::min(skin, std::max(0.0f, 0.5f * minL - kRcut - 1e-3f));
      }}
    }}
    const float r_list = kRcut + skin;
    const float r_list_sq = r_list * r_list;
    st.skin = skin;
    st.use_cell_list = use_all_pairs ? 0 : 1;
    st.cached_n = n_atoms;
    st.cached_periodic = is_periodic;
    if (is_periodic) {{
      st.cached_box[0] = box[0];
      st.cached_box[1] = box[1];
      st.cached_box[2] = box[2];
    }} else {{
      st.cached_box[0] = st.cached_box[1] = st.cached_box[2] = 0.0;
    }}

    if (st.use_cell_list) {{
      st.ncx = std::max(3, std::min(32, static_cast<int32_t>(Lx / r_list)));
      st.ncy = std::max(3, std::min(32, static_cast<int32_t>(Ly / r_list)));
      st.ncz = std::max(3, std::min(32, static_cast<int32_t>(Lz / r_list)));
      const int32_t ncells = st.ncx * st.ncy * st.ncz;
      if (ncells > st.cap_cells) {{
        if (st.d_cell_count) cudaFree(st.d_cell_count);
        if (st.d_cell_start) cudaFree(st.d_cell_start);
        if (st.d_cell_cursor) cudaFree(st.d_cell_cursor);
        cudaMalloc(&st.d_cell_count, ncells * sizeof(int32_t));
        cudaMalloc(&st.d_cell_start, (ncells + 1) * sizeof(int32_t));
        cudaMalloc(&st.d_cell_cursor, ncells * sizeof(int32_t));
        st.cap_cells = ncells;
      }}
      cudaMemsetAsync(st.d_cell_count, 0, ncells * sizeof(int32_t), stream);
    }}

    ensure_col_sorted(st, n_atoms, st.max_deg);
    const int32_t one = 1;
    cudaMemcpyAsync(st.d_flag, &one, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(st.d_max_deg_seen, 0, sizeof(int32_t), stream);
    cudaMemsetAsync(d_out_e, 0, sizeof(float), stream);
    if (!kIsSymmetric) {{
      cudaMemsetAsync(d_out_grad, 0, static_cast<size_t>(n_atoms) * 3 * sizeof(float), stream);
    }}

    if (st.use_cell_list) {{
      const int32_t ncells = st.ncx * st.ncy * st.ncz;
      assign_cells_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, d_pos, n_atoms, Lx, Ly, Lz, invLx, invLy, invLz,
          static_cast<float>(st.ncx) / Lx, static_cast<float>(st.ncy) / Ly, static_cast<float>(st.ncz) / Lz,
          st.ncx, st.ncy, st.ncz, st.d_atom_cell, st.d_cell_count);
      scan_cells_single_block_pred_k<<<1, 1024, 0, stream>>>(
          st.d_flag, st.d_cell_count, st.d_cell_start, st.d_cell_cursor, ncells);
      scatter_sorted_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, d_pos, st.d_atom_cell, st.d_cell_cursor,
          st.d_sorted_idx, st.d_sorted_cell, st.d_sorted_pos4, st.d_ref_sorted_pos4, n_atoms);
      fill_coalesced_nl_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, st.d_sorted_cell, st.d_cell_start, st.d_sorted_pos4,
          n_atoms, st.ncx, st.ncy, st.ncz, Lx, Ly, Lz, invLx, invLy, invLz,
          r_list_sq, st.max_deg, st.d_n_neigh, st.d_col_sorted, st.d_max_deg_seen);
    }} else {{
      fill_all_pairs_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, d_pos, st.d_sorted_idx, st.d_sorted_pos4, st.d_ref_sorted_pos4,
          n_atoms, Lx, Ly, Lz, invLx, invLy, invLz, is_periodic,
          r_list_sq, st.max_deg, st.d_n_neigh, st.d_col_sorted, st.d_max_deg_seen);
    }}

    // Init-only capacity check: if initial max degree exceeded max_deg, resize once and refill.
    int32_t seen_deg = 0;
    cudaMemcpyAsync(&seen_deg, st.d_max_deg_seen, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    if (seen_deg > st.max_deg) {{
      st.max_deg = seen_deg + seen_deg / 2 + 16;
      ensure_col_sorted(st, n_atoms, st.max_deg);
      if (st.use_cell_list) {{
        fill_coalesced_nl_pred_k<<<grid_n, 256, 0, stream>>>(
            st.d_flag, st.d_sorted_cell, st.d_cell_start, st.d_sorted_pos4,
            n_atoms, st.ncx, st.ncy, st.ncz, Lx, Ly, Lz, invLx, invLy, invLz,
            r_list_sq, st.max_deg, st.d_n_neigh, st.d_col_sorted, st.d_max_deg_seen);
      }} else {{
        fill_all_pairs_pred_k<<<grid_n, 256, 0, stream>>>(
            st.d_flag, d_pos, st.d_sorted_idx, st.d_sorted_pos4, st.d_ref_sorted_pos4,
            n_atoms, Lx, Ly, Lz, invLx, invLy, invLz, is_periodic,
            r_list_sq, st.max_deg, st.d_n_neigh, st.d_col_sorted, st.d_max_deg_seen);
      }}
    }}
  }} else {{
    // Steady-state MD path: ZERO cudaStreamSynchronize, ZERO D2H memcpy, ZERO cudaMemsetAsync!
    const float half_skin_sq = (0.5f * st.skin) * (0.5f * st.skin);
    const float r_list = kRcut + st.skin;
    const float r_list_sq = r_list * r_list;

    prep_and_check_skin_k<<<grid_n, 256, 0, stream>>>(
        d_pos, st.d_sorted_idx, st.d_ref_sorted_pos4, st.d_sorted_pos4,
        n_atoms, Lx, Ly, Lz, invLx, invLy, invLz, is_periodic,
        half_skin_sq, st.d_flag, d_out_e, d_out_grad);

    if (st.use_cell_list) {{
      const int32_t ncells = st.ncx * st.ncy * st.ncz;
      assign_cells_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, d_pos, n_atoms, Lx, Ly, Lz, invLx, invLy, invLz,
          static_cast<float>(st.ncx) / Lx, static_cast<float>(st.ncy) / Ly, static_cast<float>(st.ncz) / Lz,
          st.ncx, st.ncy, st.ncz, st.d_atom_cell, st.d_cell_count);
      scan_cells_single_block_pred_k<<<1, 1024, 0, stream>>>(
          st.d_flag, st.d_cell_count, st.d_cell_start, st.d_cell_cursor, ncells);
      scatter_sorted_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, d_pos, st.d_atom_cell, st.d_cell_cursor,
          st.d_sorted_idx, st.d_sorted_cell, st.d_sorted_pos4, st.d_ref_sorted_pos4, n_atoms);
      fill_coalesced_nl_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, st.d_sorted_cell, st.d_cell_start, st.d_sorted_pos4,
          n_atoms, st.ncx, st.ncy, st.ncz, Lx, Ly, Lz, invLx, invLy, invLz,
          r_list_sq, st.max_deg, st.d_n_neigh, st.d_col_sorted, st.d_max_deg_seen);
    }} else {{
      fill_all_pairs_pred_k<<<grid_n, 256, 0, stream>>>(
          st.d_flag, d_pos, st.d_sorted_idx, st.d_sorted_pos4, st.d_ref_sorted_pos4,
          n_atoms, Lx, Ly, Lz, invLx, invLy, invLz, is_periodic,
          r_list_sq, st.max_deg, st.d_n_neigh, st.d_col_sorted, st.d_max_deg_seen);
    }}
  }}

  const int32_t grid_eval = (n_atoms + 127) / 128;
  eval_fused_pair_demat_coalesced_k<<<grid_eval, 128, 0, stream>>>(
      st.d_sorted_pos4, st.d_sorted_idx, st.d_sorted_cell, st.d_cell_start,
      st.d_n_neigh, st.d_col_sorted, n_atoms,
      st.ncx, st.ncy, st.ncz, st.use_cell_list,
      Lx, Ly, Lz, invLx, invLy, invLz, is_periodic,
      st.d_flag, d_out_e, d_out_grad);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}}

extern "C" int gc_pair_cuda_eval_host(
    const float* h_pos,
    int32_t n_atoms,
    const double* box,
    int32_t is_periodic,
    float* h_out_e,
    float* h_out_grad) {{
  if (n_atoms <= 0) {{
    h_out_e[0] = 0.0f;
    return 0;
  }}
  CudaVerletState& st = g_cuda_state;
  {{
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.d_host_e) cudaMalloc(&st.d_host_e, sizeof(float));
    if (n_atoms > st.cap_host_n || !st.d_host_pos) {{
      if (st.d_host_pos) cudaFree(st.d_host_pos);
      if (st.d_host_grad) cudaFree(st.d_host_grad);
      const int32_t cap = std::max(n_atoms, 256);
      cudaMalloc(&st.d_host_pos, static_cast<size_t>(cap) * 3 * sizeof(float));
      cudaMalloc(&st.d_host_grad, static_cast<size_t>(cap) * 3 * sizeof(float));
      st.cap_host_n = cap;
    }}
  }}
  const size_t nbytes = static_cast<size_t>(n_atoms) * 3 * sizeof(float);
  cudaMemcpy(st.d_host_pos, h_pos, nbytes, cudaMemcpyHostToDevice);
  const int rc = gc_pair_cuda_eval_device(
      st.d_host_pos, n_atoms, box, is_periodic, st.d_host_e, st.d_host_grad, 0);
  if (rc != 0) return rc;
  cudaMemcpy(h_out_e, st.d_host_e, sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(h_out_grad, st.d_host_grad, nbytes, cudaMemcpyDeviceToHost);
  return 0;
}}
{ffi_block}
"""


def _get_jax_ffi_include_dir() -> str | None:
    try:
        import jax

        if hasattr(jax, "ffi") and hasattr(jax.ffi, "include_dir"):
            inc = jax.ffi.include_dir()
            if inc and Path(inc, "xla", "ffi", "api", "ffi.h").is_file():
                return str(inc)
    except Exception:
        return None
    return None


def compile_fused_pair_kernel(
    traced: typing.Any,
    spec: typing.Any,
    *,
    box: np.ndarray | None,
    is_periodic: bool,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    cuda_arch: str = "120",
    enable_jax_ffi: bool = True,
    cache_dir: str | Path | None = None,
) -> FusedPairKernel | None:
    """Try to compile a fused C++17(OpenMP) or CUDA cell-list + Verlet + edge-demat kernel.

    Returns ``None`` if the lowered graph is not a single-output FP32 edge-demat
    pair potential or the required compiler is unavailable, allowing callers to
    fall back cleanly to the general dynamic runner.
    """
    extracted = _extract_scalar_pair_ssa(traced)
    if extracted is None:
        return None
    demat_match, stmts, pay_expr, eg_exprs, arena_bytes = extracted
    rcut = float(spec.rcut)
    is_symmetric = _check_inversion_symmetry(traced, rcut)

    ffi_inc = _get_jax_ffi_include_dir() if enable_jax_ffi else None
    use_ffi = ffi_inc is not None

    cdir = _cache_dir(cache_dir)
    ccache = shutil.which("ccache")

    if backend == "cpu":
        cxx = _find_cxx_compiler()
        if cxx is None:
            return None
        src = _emit_cpu_pair_source(
            stmts=stmts,
            pay_expr=pay_expr,
            eg_exprs=eg_exprs,
            arena_bytes=arena_bytes,
            rcut=rcut,
            is_symmetric=is_symmetric,
            enable_xla_ffi=use_ffi,
        )
        key = hashlib.sha256(
            f"cpu_v1|cxx={cxx}|ffi={use_ffi}|{src}".encode()
        ).hexdigest()[:20]
        so_path = cdir / f"gc_pair_cpu_{key}.so"
        if not so_path.is_file():
            cpp_path = cdir / f"gc_pair_cpu_{key}.cpp"
            tmp_so = cdir / f"gc_pair_cpu_{key}.{os.getpid()}.tmp.so"
            cpp_path.write_text(src, encoding="utf-8")
            cmd: list[str] = []
            if ccache:
                cmd.append(ccache)
            cmd.extend([cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp"])
            if use_ffi and ffi_inc is not None:
                cmd.extend(["-I", ffi_inc])
            cmd.extend([str(cpp_path), "-o", str(tmp_so), "-lm"])
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                # Retry without -fopenmp if host compiler lacks OpenMP runtime.
                cmd_no_omp = [c for c in cmd if c != "-fopenmp"]
                res2 = subprocess.run(cmd_no_omp, capture_output=True, text=True)
                if res2.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile native CPU pair kernel:\n{res.stderr}\n{res2.stderr}"
                    )
            os.replace(tmp_so, so_path)

        lib_key = str(so_path)
        lib = _LOADED_LIBS.get(lib_key)
        if lib is None:
            lib = ctypes.CDLL(lib_key)
            _LOADED_LIBS[lib_key] = lib
        lib.gc_pair_cpu_eval.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.gc_pair_cpu_eval.restype = ctypes.c_int32

        ffi_name: str | None = None
        if use_ffi:
            import jax

            ffi_name = f"gc_pair_cpu_{key}"
            if (ffi_name, "cpu") not in _REGISTERED_FFI_TARGETS:
                sym = lib.gc_pair_xla_cpu_ffi
                jax.ffi.register_ffi_target(
                    ffi_name, jax.ffi.pycapsule(sym), platform="cpu"
                )
                _REGISTERED_FFI_TARGETS.add((ffi_name, "cpu"))

        box_default = (
            np.asarray(box, dtype=np.float64).reshape(3)
            if box is not None
            else np.zeros(3, dtype=np.float64)
        )

        def _eval_cpu_np(
            pos_np: np.ndarray, box_override: np.ndarray | None
        ) -> tuple[float, np.ndarray]:
            p_f32 = np.ascontiguousarray(pos_np, dtype=np.float32)
            n_loc = int(p_f32.shape[0])
            b_arr = (
                np.ascontiguousarray(box_override, dtype=np.float64).reshape(3)
                if box_override is not None
                else box_default
            )
            e_buf = np.zeros(1, dtype=np.float32)
            g_buf = np.empty((n_loc, 3), dtype=np.float32)
            rc = lib.gc_pair_cpu_eval(
                p_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_loc,
                b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                1 if is_periodic else 0,
                e_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"gc_pair_cpu_eval failed with rc={rc}")
            return float(e_buf[0]), g_buf.astype(np.float64)

        manifest = {
            "backend": "cpu",
            "edge_demat_fused": True,
            "native_cell_list": True,
            "verlet_skin_cache": True,
            "jax_ffi_enabled": ffi_name is not None,
            "is_inversion_symmetric": is_symmetric,
            "edge_demat_saved_e_slots": demat_match.cost.saved_e_slots,
            "edge_demat_saved_bytes_per_edge": demat_match.cost.saved_bytes_per_edge,
        }
        return FusedPairKernel(
            rcut=rcut,
            backend="cpu",
            is_periodic=is_periodic,
            is_symmetric=is_symmetric,
            box=box_default if is_periodic else None,
            lib=lib,
            so_path=so_path,
            ffi_target_name=ffi_name,
            ffi_platform="cpu" if ffi_name else None,
            manifest=manifest,
            eval_np_fn=_eval_cpu_np,
        )

    # CUDA GPU-resident fused cell-list + Verlet skin + Pass 3 edge-demat kernel
    nvcc = _find_nvcc()
    if nvcc is None:
        return None
    src = _emit_cuda_pair_source(
        stmts=stmts,
        pay_expr=pay_expr,
        eg_exprs=eg_exprs,
        arena_bytes=arena_bytes,
        rcut=rcut,
        is_symmetric=is_symmetric,
        enable_xla_ffi=use_ffi,
    )
    norm_arch = normalize_cuda_architecture(f"sm_{cuda_arch}" if not str(cuda_arch).startswith("sm_") else str(cuda_arch))
    arch_flags = _resolve_nvcc_arch_flags(nvcc, norm_arch)
    key = hashlib.sha256(
        f"cuda_v1|arch={' '.join(arch_flags)}|ffi={use_ffi}|{src}".encode()
    ).hexdigest()[:20]
    so_path = cdir / f"gc_pair_cuda_{norm_arch}_{key}.so"
    if not so_path.is_file():
        cu_path = cdir / f"gc_pair_cuda_{norm_arch}_{key}.cu"
        tmp_so = cdir / f"gc_pair_cuda_{norm_arch}_{key}.{os.getpid()}.tmp.so"
        cu_path.write_text(src, encoding="utf-8")
        cmd = []
        if ccache:
            cmd.append(ccache)
        cmd.extend(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                *arch_flags,
            ]
        )
        if use_ffi and ffi_inc is not None:
            cmd.extend(["-I", ffi_inc])
        cmd.extend([str(cu_path), "-o", str(tmp_so)])
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to compile native CUDA pair kernel:\n{res.stderr}")
        os.replace(tmp_so, so_path)

    lib_key = str(so_path)
    lib = _LOADED_LIBS.get(lib_key)
    if lib is None:
        lib = ctypes.CDLL(lib_key)
        _LOADED_LIBS[lib_key] = lib
    lib.gc_pair_cuda_eval_host.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.gc_pair_cuda_eval_host.restype = ctypes.c_int32
    lib.gc_pair_cuda_eval_device.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.gc_pair_cuda_eval_device.restype = ctypes.c_int32

    ffi_name = None
    if use_ffi:
        import jax

        ffi_name = f"gc_pair_cuda_{cuda_arch}_{key}"
        if (ffi_name, "CUDA") not in _REGISTERED_FFI_TARGETS:
            sym = lib.gc_pair_xla_cuda_ffi
            jax.ffi.register_ffi_target(
                ffi_name, jax.ffi.pycapsule(sym), platform="CUDA"
            )
            _REGISTERED_FFI_TARGETS.add((ffi_name, "CUDA"))

    box_default = (
        np.asarray(box, dtype=np.float64).reshape(3)
        if box is not None
        else np.zeros(3, dtype=np.float64)
    )

    def _eval_cuda_host(
        pos_np: np.ndarray, box_override: np.ndarray | None
    ) -> tuple[float, np.ndarray]:
        p_f32 = np.ascontiguousarray(pos_np, dtype=np.float32)
        n_loc = int(p_f32.shape[0])
        b_arr = (
            np.ascontiguousarray(box_override, dtype=np.float64).reshape(3)
            if box_override is not None
            else box_default
        )
        e_buf = np.zeros(1, dtype=np.float32)
        g_buf = np.empty((n_loc, 3), dtype=np.float32)
        rc = lib.gc_pair_cuda_eval_host(
            p_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_loc,
            b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1 if is_periodic else 0,
            e_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"gc_pair_cuda_eval_host failed with rc={rc}")
        return float(e_buf[0]), g_buf.astype(np.float64)

    def _eval_cuda_ptrs(
        d_pos_ptr: int,
        n_loc: int,
        box_override: np.ndarray | None,
        d_e_ptr: int,
        d_g_ptr: int,
        stream_ptr: int,
    ) -> None:
        b_arr = (
            np.ascontiguousarray(box_override, dtype=np.float64).reshape(3)
            if box_override is not None
            else box_default
        )
        rc = lib.gc_pair_cuda_eval_device(
            ctypes.c_void_p(d_pos_ptr),
            int(n_loc),
            b_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1 if is_periodic else 0,
            ctypes.c_void_p(d_e_ptr),
            ctypes.c_void_p(d_g_ptr),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"gc_pair_cuda_eval_device failed with rc={rc}")

    manifest = {
        "backend": "cuda",
        "edge_demat_fused": True,
        "native_cell_list": True,
        "verlet_skin_cache": True,
        "jax_ffi_enabled": ffi_name is not None,
        "is_inversion_symmetric": is_symmetric,
        "edge_demat_saved_e_slots": demat_match.cost.saved_e_slots,
        "edge_demat_saved_bytes_per_edge": demat_match.cost.saved_bytes_per_edge,
    }
    return FusedPairKernel(
        rcut=rcut,
        backend="cuda",
        is_periodic=is_periodic,
        is_symmetric=is_symmetric,
        box=box_default if is_periodic else None,
        lib=lib,
        so_path=so_path,
        ffi_target_name=ffi_name,
        ffi_platform="CUDA" if ffi_name else None,
        manifest=manifest,
        eval_np_fn=_eval_cuda_host,
        eval_cuda_ptrs_fn=_eval_cuda_ptrs,
    )
