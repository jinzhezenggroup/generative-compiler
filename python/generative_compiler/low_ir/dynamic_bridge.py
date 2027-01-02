"""Production dynamic compilation bridge from ``low_ir`` to CPU, CUDA, and WebGPU bundles.

Compiles a high-level ``TensorIR`` :class:`~generative_compiler.tensor.program.Program`
through :func:`~generative_compiler.low_ir.lower_tensor.lower_tensor_program`
(with target-aware GEMM schedule selection, structural verification, and
fixed-point ``low_ir`` optimization) into drop-in production bundle artifacts:

- :class:`~generative_compiler.tensor.cpu_resident_emit.CpuResidentBundle`
- :class:`~generative_compiler.tensor.cuda_resident_dynamic_plan.CudaResidentDynamicBundle`
- :class:`~generative_compiler.tensor.webgpu_emit.WebGpuDynamicBundle`

Each bundle shares the standard ``weights.bin`` serialization format via
:func:`~generative_compiler.tensor.dynamic_symbolic.pack_dynamic_weights_blob`,
exposes standard ``<prefix>`` C ABI entry points (``create``, ``destroy``,
``load_weights``, ``prepare``, ``slot_ptr``, ``slot_bytes``, ``eval``/``run``),
and records ``low_ir`` kernel statistics, pass optimization reports, and
selected GEMM schedules under ``manifest["low_ir"]`` (or ``plan_json["low_ir"]``).

This module stays strictly NumPy-free at import time and during NumPy-free AOT
codegen (when ``weight_feeds`` is empty).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import typing
from pathlib import Path

from generative_compiler.ir._index_tables import _index_table_values
from generative_compiler.ir.dynamic_symbolic import (
    _PTR_OPERAND_OPS,
    _parse_dynamic_axis_spec,
    pack_dynamic_weights_blob,
)
from generative_compiler.ir.ir import uniform_constant_raw

from .emit_cpp import _cpp_type, emit_cpp_module
from .emit_cuda import _cuda_type, emit_cuda_module
from .emit_cuda import _emit_expr as _emit_cuda_expr
from .ir import BufferParam, ScalarType, scalar_bytes
from .lower_tensor import (
    LoweredBufferSpec,
    LoweredLowIrProgram,
    lower_tensor_program,
)
from .schedule import TargetProfile

if typing.TYPE_CHECKING:
    from generative_compiler.common.cuda_target import CudaTargetInfo
    from generative_compiler.ir.dynamic_symbolic import DynamicAxisSpec
    from generative_compiler.ir.program import Program
    from generative_compiler.tensor.cpu_resident_emit import CpuResidentBundle
    from generative_compiler.tensor.cuda_resident_dynamic_plan import (
        CudaResidentDynamicBundle,
    )
    from generative_compiler.tensor.webgpu_emit import WebGpuDynamicBundle

_PREFIX_RE = re.compile(r"\A(?:[A-Za-z_][A-Za-z0-9_]*)?\Z")

_LOW_IR_TO_TENSOR_DTYPE: dict[ScalarType, str] = {
    "f16": "float16",
    "bf16": "bfloat16",
    "f32": "float32",
    "f64": "float64",
    "i32": "int32",
    "i64": "int64",
    "u32": "uint32",
    "u64": "uint64",
    "bool": "bool",
}


def _align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)


def _resolve_target_profile(
    backend: str,
    target: str | CudaTargetInfo | TargetProfile,
) -> TargetProfile:
    """Resolve the active ``TargetProfile`` for ``backend`` and ``target``."""
    if isinstance(target, TargetProfile):
        return target
    if backend == "cpu":
        if isinstance(target, str) and "avx512" in target.lower():
            return TargetProfile.cpu_avx512()
        return TargetProfile.cpu_avx2()
    if backend == "webgpu":
        return TargetProfile.webgpu_default()
    # CUDA backend
    if isinstance(target, str):
        return TargetProfile.from_name(target)
    return TargetProfile.from_name(target.architecture)


def _normalize_dynamic_axes_for_low_ir(
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]] | None,
) -> dict[str, dict[int, str]]:
    """Normalize ``DynamicAxisSpec`` mappings into ``input -> {axis: sym}`` for ``low_ir``."""
    out: dict[str, dict[int, str]] = {}
    if not dynamic_axes:
        return out
    for name, ax_map in dynamic_axes.items():
        norm_map: dict[int, str] = {}
        for ax, spec in ax_map.items():
            sym, factor = _parse_dynamic_axis_spec(spec)
            if factor != 1:
                raise ValueError(
                    f"low_ir dynamic bridge currently requires unit dynamic axis factor, "
                    f"got {name!r} axis {ax} factor={factor}"
                )
            norm_map[int(ax)] = sym
        out[str(name)] = norm_map
    return out


def _build_low_ir_manifest_section(
    lowered: LoweredLowIrProgram,
    target_profile: TargetProfile,
) -> dict[str, typing.Any]:
    """Serialize ``low_ir`` kernel statistics, optimization reports, and selected schedules."""
    return {
        "backend": target_profile.backend,
        "target": target_profile.name,
        "max_shared_bytes": target_profile.max_shared_bytes,
        "num_kernels": len(lowered.module.kernels),
        "kernel_names": [k.name for k in lowered.module.kernels],
        "kernels": {
            kname: {
                "num_params": st.num_params,
                "shared_bytes": st.shared_bytes,
                "num_lets": st.num_lets,
                "num_mutable_vars": st.num_mutable_vars,
                "num_loops": st.num_loops,
                "max_loop_depth": st.max_loop_depth,
                "num_barriers": st.num_barriers,
                "num_loads": st.num_loads,
                "num_stores": st.num_stores,
                "num_atomics": st.num_atomics,
                "num_raw_stmts": st.num_raw_stmts,
            }
            for kname, st in lowered.stats.items()
        },
        "pass_reports": {
            kname: {
                "iterations": rep.iterations,
                "simplified_exprs": rep.simplified_exprs,
                "fmas_contracted": rep.fmas_contracted,
                "hoisted_lets": rep.hoisted_lets,
                "cse_eliminated": rep.cse_eliminated,
                "dce_eliminated": rep.dce_eliminated,
            }
            for kname, rep in lowered.pass_reports.items()
        },
        "schedules": {
            kname: sel.to_manifest_dict() for kname, sel in lowered.schedules.items()
        },
    }


def _pack_constant_bytes(dtype: ScalarType, values: tuple[typing.Any, ...]) -> bytes:
    """Serialize constant node values into raw little-endian bytes without NumPy."""
    import struct
    from fractions import Fraction

    if dtype == "bool":
        return bytes(1 if v else 0 for v in values)
    if dtype == "i64":
        return struct.pack(f"<{len(values)}q", *(int(v) for v in values))
    if dtype == "i32":
        return struct.pack(f"<{len(values)}i", *(int(v) for v in values))
    if dtype == "f32":
        return struct.pack(
            f"<{len(values)}f",
            *(
                float(Fraction(*v)) if isinstance(v, tuple) else float(v)
                for v in values
            ),
        )
    if dtype == "f64":
        return struct.pack(
            f"<{len(values)}d",
            *(
                float(Fraction(*v)) if isinstance(v, tuple) else float(v)
                for v in values
            ),
        )
    raise ValueError(f"unsupported static constant dtype: {dtype!r}")


def _build_layout_and_weights(
    plan: typing.Any,
    lowered: LoweredLowIrProgram,
    *,
    weight_feeds: typing.Mapping[str, typing.Any],
    weight_storage_dtype: str,
    align: int,
) -> tuple[
    int,
    dict[str, int],
    dict[str, int],
    list[tuple[str, LoweredBufferSpec]],
    list[tuple[bool, int, int]],
    dict[str, dict[str, typing.Any]],
    dict[str, dict[str, typing.Any]],
    dict[str, typing.Any],
    list[tuple[int, int, int, bool]],
    bytes,
    list[tuple[int, int, int]],
    bytes,
]:
    """Compute static arena offsets, dynamic slot ids, public slots, and ``weights.bin``.

    Returns a tuple of layout tables plus the packed ``weights_blob`` (produced
    via :func:`pack_dynamic_weights_blob`) and any inline static constant bytes.
    """
    static_offsets: dict[str, int] = {}
    static_nbytes: dict[str, int] = {}
    static_cursor = 0
    dyn_bufs: list[tuple[str, LoweredBufferSpec]] = []
    dyn_id_by_name: dict[str, int] = {}
    buf_by_name: dict[str, LoweredBufferSpec] = {bs.name: bs for bs in lowered.buffers}

    for bs in lowered.buffers:
        if bs.dynamic_axes:
            dyn_id_by_name[bs.name] = len(dyn_bufs)
            dyn_bufs.append((bs.name, bs))
        else:
            nb = math.prod(bs.shape) * scalar_bytes(bs.dtype)
            static_cursor = _align_up(static_cursor, align)
            static_offsets[bs.name] = static_cursor
            static_nbytes[bs.name] = nb
            static_cursor += nb

    static_arena_bytes = _align_up(static_cursor, align)

    # Mirror pack_dynamic_weights_blob()'s exact blob cursor over plan.steps first.
    output_step_set = {idx for _, idx in plan.outputs}
    ptr_materialized_inputs = {
        ch for st in plan.steps if st.node.op in _PTR_OPERAND_OPS for ch in st.inputs
    }
    blob_cursor = 0
    static_entries: list[dict[str, typing.Any]] = []
    for step_idx, step in enumerate(plan.steps):
        node = step.node
        is_unif, _ = uniform_constant_raw(node)
        if (
            node.op == "constant"
            and node.spec.size
            and (
                not is_unif
                or step_idx in output_step_set
                or step_idx in ptr_materialized_inputs
            )
        ):
            dt = node.spec.dtype
            item_b = 1 if dt == "bool" else (4 if dt == "float32" else 8)
            nb = len(node.attrs["values"]) * item_b
            static_entries.append(
                {
                    "step": step_idx,
                    "blob_offset": blob_cursor,
                    "nbytes": nb,
                }
            )
            blob_cursor += nb
        table_vals = _index_table_values(node)
        if table_vals:
            nb = len(table_vals) * 8
            static_entries.append(
                {
                    "step": step_idx,
                    "blob_offset": blob_cursor,
                    "nbytes": nb,
                }
            )
            blob_cursor += nb

    # Weight entries for persistent static inputs present in weight_feeds.
    weight_entries: list[dict[str, typing.Any]] = []
    copy_specs: list[
        tuple[int, int, int, bool]
    ] = []  # (arena_off, blob_off, blob_nb, fp16_to_fp32)
    for bs in lowered.buffers:
        if bs.role != "input" or bs.name not in weight_feeds or bs.dynamic_axes:
            continue
        tensor_dt = _LOW_IR_TO_TENSOR_DTYPE[bs.dtype]
        use_fp16 = weight_storage_dtype == "float16" and tensor_dt == "float32"
        storage_dt = "float16" if use_fp16 else tensor_dt
        elem_cnt = math.prod(bs.shape)
        arena_nb = elem_cnt * scalar_bytes(bs.dtype)
        blob_nb = elem_cnt * (2 if use_fp16 else scalar_bytes(bs.dtype))
        arena_off = static_offsets[bs.name]
        weight_entries.append(
            {
                "name": bs.name,
                "dtype": tensor_dt,
                "storage_dtype": storage_dt,
                "shape": list(bs.shape),
                "arena_offset": arena_off,
                "nbytes": arena_nb,
                "blob_offset": blob_cursor,
                "blob_nbytes": blob_nb,
            }
        )
        copy_specs.append((arena_off, blob_cursor, blob_nb, use_fp16))
        blob_cursor += blob_nb

    # Inline raw bytes for multi-element TensorIR constant buffers lowered in low_ir.
    inline_chunks: list[bytes] = []
    inline_copies: list[tuple[int, int, int]] = []  # (arena_off, inline_off, nbytes)
    inline_cursor = 0
    for cname, (cdt, cvals) in lowered.static_constants.items():
        if cname not in static_offsets:
            continue
        raw = _pack_constant_bytes(cdt, cvals)
        inline_copies.append((static_offsets[cname], inline_cursor, len(raw)))
        inline_chunks.append(raw)
        inline_cursor += len(raw)
    inline_blob = b"".join(inline_chunks)

    weights_bin_meta: dict[str, typing.Any] = {
        "nbytes": int(blob_cursor),
        "weight_storage_dtype": weight_storage_dtype,
        "n_static_records": len(static_entries),
        "n_weight_tensors": len(weight_entries),
        "n_parameters": int(sum(math.prod(e["shape"]) for e in weight_entries)),
        "static_entries": static_entries,
        "weights": weight_entries,
    }
    tmp_manifest = {"weights_bin": weights_bin_meta}
    weights_blob = pack_dynamic_weights_blob(plan, tmp_manifest, weight_feeds)

    # Public slots for runtime inputs (non-weight) and outputs.
    public_slots: list[
        tuple[bool, int, int]
    ] = []  # (is_dyn, idx_or_off, static_nbytes)
    dynamic_inputs_meta: dict[str, dict[str, typing.Any]] = {}
    outputs_meta: dict[str, dict[str, typing.Any]] = {}

    for bs in lowered.buffers:
        if bs.role != "input" or bs.name in weight_feeds:
            continue
        slot_id = len(public_slots)
        if bs.dynamic_axes:
            public_slots.append((True, dyn_id_by_name[bs.name], 0))
        else:
            public_slots.append(
                (False, static_offsets[bs.name], static_nbytes[bs.name])
            )
        dynamic_inputs_meta[bs.name] = {
            "slot": slot_id,
            "dtype": _LOW_IR_TO_TENSOR_DTYPE[bs.dtype],
            "shape": list(bs.shape),
            "dynamic_axes": {str(ax): sym for ax, sym in bs.dynamic_axes},
        }

    for out_name, buf_name in lowered.output_aliases.items():
        bs = buf_by_name[buf_name]
        slot_id = len(public_slots)
        if bs.dynamic_axes:
            public_slots.append((True, dyn_id_by_name[buf_name], 0))
        else:
            public_slots.append(
                (False, static_offsets[buf_name], static_nbytes[buf_name])
            )
        outputs_meta[out_name] = {
            "slot": slot_id,
            "dtype": _LOW_IR_TO_TENSOR_DTYPE[bs.dtype],
            "shape": list(bs.shape),
            "dynamic_axes": {str(ax): sym for ax, sym in bs.dynamic_axes},
        }

    return (
        static_arena_bytes,
        static_offsets,
        dyn_id_by_name,
        dyn_bufs,
        public_slots,
        dynamic_inputs_meta,
        outputs_meta,
        weights_bin_meta,
        copy_specs,
        weights_blob,
        inline_copies,
        inline_blob,
    )


def _dyn_elem_expr(
    shape: tuple[int, ...],
    dynamic_axes: tuple[tuple[int, str], ...],
    sym_ids: typing.Mapping[str, int],
    ext_var: str,
) -> str:
    """Emit a C++ ``size_t`` element-count expression for a dynamic buffer or grid."""
    dyn_by_ax = dict(dynamic_axes)
    terms: list[str] = []
    static_prod = 1
    for ax, ext in enumerate(shape):
        if ax in dyn_by_ax:
            terms.append(
                f"static_cast<std::size_t>({ext_var}[{sym_ids[dyn_by_ax[ax]]}])"
            )
        else:
            static_prod *= int(ext)
    if static_prod != 1 or not terms:
        terms.append(f"{static_prod}ULL")
    return " * ".join(terms)


def _format_inline_blob_cpp(inline_blob: bytes, var_name: str) -> str:
    if not inline_blob:
        return f"static const unsigned char {var_name}[1] = {{0}};"
    lines: list[str] = []
    for off in range(0, len(inline_blob), 20):
        chunk = inline_blob[off : off + 20]
        lines.append("  " + ", ".join(str(b) for b in chunk))
    return (
        f"static const unsigned char {var_name}[{len(inline_blob)}] = {{\n"
        + ",\n".join(lines)
        + "\n};"
    )


def _emit_f16_to_f32_helper() -> str:
    return """inline float _lowir_f16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant != 0u) {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
      m &= 0x03FFu;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    } else {
      bits = sign;
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}"""


def _emit_cpu_bundle(
    plan: typing.Any,
    lowered: LoweredLowIrProgram,
    target_profile: TargetProfile,
    *,
    symbol_order: tuple[str, ...],
    trace_extents: dict[str, int],
    weight_feeds: typing.Mapping[str, typing.Any],
    weight_storage_dtype: str,
    prefix: str,
    extra_source: str,
    out_dir: str | Path | None,
) -> CpuResidentBundle:
    """Emit a self-contained C++17 ``CpuResidentBundle`` backed by verified ``low_ir`` kernels."""
    (
        static_arena_bytes,
        static_offsets,
        dyn_id_by_name,
        dyn_bufs,
        public_slots,
        dynamic_inputs_meta,
        outputs_meta,
        weights_bin_meta,
        copy_specs,
        weights_blob,
        inline_copies,
        inline_blob,
    ) = _build_layout_and_weights(
        plan,
        lowered,
        weight_feeds=weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
        align=64,
    )

    sym_ids = {s: i for i, s in enumerate(symbol_order)}
    buf_by_name = {bs.name: bs for bs in lowered.buffers}
    ns = f"_lowir_cpu_{prefix}detail"

    kernel_src = emit_cpp_module(
        lowered.module, standalone=False, extern_c=False, enable_openmp=True
    )

    # Emit dynamic size computation lines inside prepare().
    prep_lines: list[str] = []
    for idx, (_bname, bs) in enumerate(dyn_bufs):
        elem_e = _dyn_elem_expr(bs.shape, bs.dynamic_axes, sym_ids, "next_ext")
        nb_e = f"({elem_e}) * {scalar_bytes(bs.dtype)}ULL"
        prep_lines.append(f"  next_nbytes[{idx}] = {nb_e};")
        prep_lines.append("  peak = (peak + 63ULL) & ~63ULL;")
        prep_lines.append(f"  next_offs[{idx}] = peak;")
        prep_lines.append(f"  peak += next_nbytes[{idx}];")

    # Emit kernel invocation sequence inside run_plan().
    eval_lines: list[str] = []
    for call in lowered.calls:
        static_sc = dict(call.static_scalar_values)
        k_obj = next(k for k in lowered.module.kernels if k.name == call.kernel_name)
        arg_exprs: list[str] = []
        buf_i = 0
        for p in k_obj.params:
            if isinstance(p, BufferParam):
                bn = call.buffer_args[buf_i]
                buf_i += 1
                bs = buf_by_name[bn]
                ct = _cpp_type(bs.dtype)
                const_q = "const " if p.readonly else ""
                if bn in dyn_id_by_name:
                    did = dyn_id_by_name[bn]
                    ptr_e = f"(ctx->dyn_nbytes[{did}] ? (ctx->dynamic_arena.data() + ctx->dyn_offsets[{did}]) : nullptr)"
                else:
                    ptr_e = f"(ctx->static_arena.data() + {static_offsets[bn]}ULL)"
                arg_exprs.append(f"reinterpret_cast<{const_q}{ct}*>({ptr_e})")
            else:
                if p.name in static_sc:
                    arg_exprs.append(f"{static_sc[p.name]}LL")
                else:
                    arg_exprs.append(f"ctx->sym_extents[{sym_ids[p.name]}]")
        eval_lines.append(f"  {call.kernel_name}({', '.join(arg_exprs)});")

    copy_rows = ",\n  ".join(
        f"{{{aoff}ULL, {boff}ULL, {bnb}ULL, {'true' if fp16 else 'false'}}}"
        for aoff, boff, bnb, fp16 in copy_specs
    )
    inline_rows = ",\n  ".join(
        f"{{{aoff}ULL, {ioff}ULL, {nb}ULL}}" for aoff, ioff, nb in inline_copies
    )
    pub_rows = ",\n  ".join(
        f"{{{'true' if is_d else 'false'}, {idx_or_off}ULL, {st_nb}ULL}}"
        for is_d, idx_or_off, st_nb in public_slots
    )
    needs_blob = weights_bin_meta["nbytes"] > 0

    cpp_source = f"""// Auto-generated by generative_compiler.low_ir (CPU C++17 dynamic bundle)
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {ns} {{

{_emit_f16_to_f32_helper()}

{kernel_src}

struct CopySpec {{
  std::size_t arena_off;
  std::size_t blob_off;
  std::size_t blob_nbytes;
  bool fp16_to_fp32;
}};

struct InlineCopySpec {{
  std::size_t arena_off;
  std::size_t inline_off;
  std::size_t nbytes;
}};

struct PubSlotSpec {{
  bool is_dyn;
  std::size_t idx_or_off;
  std::size_t static_nbytes;
}};

static constexpr std::size_t kStaticArenaBytes = {static_arena_bytes}ULL;
static constexpr std::size_t kWeightsBlobBytes = {weights_bin_meta["nbytes"]}ULL;
static constexpr std::size_t kCopyCount = {len(copy_specs)}ULL;
static constexpr std::size_t kInlineCount = {len(inline_copies)}ULL;
static constexpr std::size_t kNumSyms = {len(symbol_order)}ULL;
static constexpr std::size_t kNumDynSlots = {len(dyn_bufs)}ULL;
static constexpr std::size_t kNumPubSlots = {len(public_slots)}ULL;

{_format_inline_blob_cpp(inline_blob, "kInlineBlob")}
static const CopySpec kCopySpecs[{max(1, len(copy_specs))}] = {{
  {copy_rows if copy_rows else "{0ULL, 0ULL, 0ULL, false}"}
}};
static const InlineCopySpec kInlineCopies[{max(1, len(inline_copies))}] = {{
  {inline_rows if inline_rows else "{0ULL, 0ULL, 0ULL}"}
}};
static const PubSlotSpec kPubSlots[{max(1, len(public_slots))}] = {{
  {pub_rows if pub_rows else "{false, 0ULL, 0ULL}"}
}};

struct Context {{
  std::vector<unsigned char> static_arena;
  std::vector<unsigned char> dynamic_arena;
  std::size_t dyn_offsets[{max(1, len(dyn_bufs))}] = {{}};
  std::size_t dyn_nbytes[{max(1, len(dyn_bufs))}] = {{}};
  std::int64_t sym_extents[{max(1, len(symbol_order))}] = {{}};
  std::size_t dynamic_used_bytes = 0ULL;
  bool weights_loaded = {"false" if needs_blob else "true"};
  bool prepared = {"false" if dyn_bufs else "true"};

  Context() : static_arena(kStaticArenaBytes, 0) {{
    for (std::size_t i = 0; i < kInlineCount; ++i) {{
      const auto& c = kInlineCopies[i];
      if (c.nbytes > 0ULL) {{
        std::memcpy(static_arena.data() + c.arena_off, kInlineBlob + c.inline_off, c.nbytes);
      }}
    }}
  }}
}};

static int prepare_i64(Context* ctx, const std::int64_t* sym_extents, std::size_t n_syms) {{
  if (!ctx || n_syms != kNumSyms || (n_syms > 0 && !sym_extents)) return -1;
  std::int64_t next_ext[{max(1, len(symbol_order))}] = {{}};
  for (std::size_t k = 0; k < kNumSyms; ++k) {{
    if (sym_extents[k] < 0) return -2;
    next_ext[k] = sym_extents[k];
  }}
  std::size_t next_offs[{max(1, len(dyn_bufs))}] = {{}};
  std::size_t next_nbytes[{max(1, len(dyn_bufs))}] = {{}};
  std::size_t peak = 0ULL;
{chr(10).join(prep_lines)}
  if (peak > ctx->dynamic_arena.size()) {{
    ctx->dynamic_arena.resize(peak, 0);
  }}
  for (std::size_t k = 0; k < kNumSyms; ++k) ctx->sym_extents[k] = next_ext[k];
  for (std::size_t i = 0; i < kNumDynSlots; ++i) {{
    ctx->dyn_offsets[i] = next_offs[i];
    ctx->dyn_nbytes[i] = next_nbytes[i];
  }}
  ctx->dynamic_used_bytes = peak;
  ctx->prepared = true;
  return 0;
}}

static int run_plan(Context* ctx) {{
  if (!ctx) return -1;
  if (!ctx->weights_loaded) return -2;
  if (!ctx->prepared) return -3;
{chr(10).join(eval_lines)}
  return 0;
}}

}}  // namespace {ns}

extern "C" {{

void* {prefix}model_create() {{
  return new {ns}::Context();
}}

void {prefix}model_destroy(void* ptr) {{
  delete static_cast<{ns}::Context*>(ptr);
}}

std::size_t {prefix}model_static_arena_bytes() {{
  return {ns}::kStaticArenaBytes;
}}

std::size_t {prefix}model_weights_bytes() {{
  return {ns}::kWeightsBlobBytes;
}}

std::size_t {prefix}model_dynamic_arena_bytes(void* ptr) {{
  if (!ptr) return 0ULL;
  return static_cast<{ns}::Context*>(ptr)->dynamic_used_bytes;
}}

int {prefix}model_load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
  if (!ptr) return -1;
  if (nbytes != {ns}::kWeightsBlobBytes) return -2;
  if (nbytes > 0ULL && !blob) return -3;
  auto* ctx = static_cast<{ns}::Context*>(ptr);
  for (std::size_t i = 0; i < {ns}::kCopyCount; ++i) {{
    const auto& c = {ns}::kCopySpecs[i];
    if (c.blob_nbytes == 0ULL) continue;
    if (!c.fp16_to_fp32) {{
      std::memcpy(ctx->static_arena.data() + c.arena_off, blob + c.blob_off, c.blob_nbytes);
    }} else {{
      const std::size_t n = c.blob_nbytes / 2ULL;
      const auto* hptr = reinterpret_cast<const std::uint16_t*>(blob + c.blob_off);
      auto* fptr = reinterpret_cast<float*>(ctx->static_arena.data() + c.arena_off);
      for (std::size_t k = 0; k < n; ++k) fptr[k] = {ns}::_lowir_f16_to_f32(hptr[k]);
    }}
  }}
  ctx->weights_loaded = true;
  return 0;
}}

int {prefix}model_prepare(void* ptr, const std::int32_t* sym_extents, std::size_t n_syms) {{
  if (!ptr || n_syms != {ns}::kNumSyms || (n_syms > 0 && !sym_extents)) return -1;
  std::int64_t ext64[{max(1, len(symbol_order))}] = {{}};
  for (std::size_t k = 0; k < n_syms; ++k) ext64[k] = static_cast<std::int64_t>(sym_extents[k]);
  return {ns}::prepare_i64(static_cast<{ns}::Context*>(ptr), ext64, n_syms);
}}

unsigned char* {prefix}model_slot_ptr(void* ptr, std::size_t slot_id) {{
  if (!ptr || slot_id >= {ns}::kNumPubSlots) return nullptr;
  auto* ctx = static_cast<{ns}::Context*>(ptr);
  const auto& d = {ns}::kPubSlots[slot_id];
  if (d.is_dyn) {{
    if (!ctx->prepared || ctx->dyn_nbytes[d.idx_or_off] == 0ULL) return nullptr;
    return ctx->dynamic_arena.data() + ctx->dyn_offsets[d.idx_or_off];
  }}
  return ctx->static_arena.data() + d.idx_or_off;
}}

std::size_t {prefix}model_slot_bytes(void* ptr, std::size_t slot_id) {{
  if (!ptr || slot_id >= {ns}::kNumPubSlots) return 0ULL;
  auto* ctx = static_cast<{ns}::Context*>(ptr);
  const auto& d = {ns}::kPubSlots[slot_id];
  if (d.is_dyn) return ctx->prepared ? ctx->dyn_nbytes[d.idx_or_off] : 0ULL;
  return d.static_nbytes;
}}

int {prefix}model_run(void* ptr) {{
  return {ns}::run_plan(static_cast<{ns}::Context*>(ptr));
}}

// Standard short-form C ABI aliases.
void* {prefix}create() {{ return {prefix}model_create(); }}
void {prefix}destroy(void* ptr) {{ {prefix}model_destroy(ptr); }}
std::size_t {prefix}weights_bytes() {{ return {prefix}model_weights_bytes(); }}
int {prefix}load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
  return {prefix}model_load_weights(ptr, blob, nbytes);
}}
int {prefix}prepare(void* ptr, const std::int64_t* sym_extents, std::size_t n_syms) {{
  return {ns}::prepare_i64(static_cast<{ns}::Context*>(ptr), sym_extents, n_syms);
}}
unsigned char* {prefix}slot_ptr(void* ptr, std::size_t slot_id) {{
  return {prefix}model_slot_ptr(ptr, slot_id);
}}
std::size_t {prefix}slot_bytes(void* ptr, std::size_t slot_id) {{
  return {prefix}model_slot_bytes(ptr, slot_id);
}}
int {prefix}eval(void* ptr) {{ return {prefix}model_run(ptr); }}

}}  // extern "C"
{extra_source}
"""

    manifest: dict[str, typing.Any] = {
        "format": "gqc-cpu-resident-v2-dynamic",
        "prefix": prefix,
        "symbols": list(symbol_order),
        "trace_extents": dict(trace_extents),
        "static_arena_bytes": int(static_arena_bytes),
        "num_dynamic_slots": len(dyn_bufs),
        "emitted_steps": len(lowered.calls),
        "gemm_steps": len(lowered.schedules),
        "weights_bin": weights_bin_meta,
        "dynamic_inputs": dynamic_inputs_meta,
        "outputs": outputs_meta,
        "low_ir": _build_low_ir_manifest_section(lowered, target_profile),
    }

    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "model.cpp").write_text(cpp_source, encoding="utf-8")
        (target_dir / "weights.bin").write_bytes(weights_blob)
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    from generative_compiler.tensor.cpu_resident_emit import CpuResidentBundle

    return CpuResidentBundle(
        cpp_source=cpp_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )


def _emit_cuda_bundle(
    plan: typing.Any,
    lowered: LoweredLowIrProgram,
    target_profile: TargetProfile,
    *,
    symbol_order: tuple[str, ...],
    trace_extents: dict[str, int],
    weight_feeds: typing.Mapping[str, typing.Any],
    weight_storage_dtype: str,
    gemm_precision: str,
    prefix: str,
    extra_source: str,
    out_dir: str | Path | None,
) -> CudaResidentDynamicBundle:
    """Emit a self-contained CUDA C++ ``CudaResidentDynamicBundle`` backed by ``low_ir``."""
    (
        static_arena_bytes,
        static_offsets,
        dyn_id_by_name,
        dyn_bufs,
        public_slots,
        dynamic_inputs_meta,
        outputs_meta,
        weights_bin_meta,
        copy_specs,
        weights_blob,
        inline_copies,
        inline_blob,
    ) = _build_layout_and_weights(
        plan,
        lowered,
        weight_feeds=weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
        align=256,
    )

    sym_ids = {s: i for i, s in enumerate(symbol_order)}
    buf_by_name = {bs.name: bs for bs in lowered.buffers}
    kernel_src = emit_cuda_module(
        lowered.module, standalone=False, emit_launch_wrappers=False
    )

    prep_lines: list[str] = []
    for idx, (_bname, bs) in enumerate(dyn_bufs):
        elem_e = _dyn_elem_expr(bs.shape, bs.dynamic_axes, sym_ids, "next_ext")
        nb_e = f"({elem_e}) * {scalar_bytes(bs.dtype)}ULL"
        prep_lines.append(f"  next_nbytes[{idx}] = {nb_e};")
        prep_lines.append("  peak = (peak + 255ULL) & ~255ULL;")
        prep_lines.append(f"  next_offs[{idx}] = peak;")
        prep_lines.append(f"  peak += next_nbytes[{idx}];")

    # Emit kernel launches inside cuda_eval().
    eval_lines: list[str] = []
    for call_idx, call in enumerate(lowered.calls):
        static_sc = dict(call.static_scalar_values)
        k_obj = next(k for k in lowered.module.kernels if k.name == call.kernel_name)
        eval_lines.append(f"  {{ // kernel {call_idx}: {call.kernel_name}")
        arg_exprs: list[str] = []
        buf_i = 0
        for p in k_obj.params:
            if isinstance(p, BufferParam):
                bn = call.buffer_args[buf_i]
                buf_i += 1
                bs = buf_by_name[bn]
                ct = _cuda_type(bs.dtype)
                const_q = "const " if p.readonly else ""
                if bn in dyn_id_by_name:
                    did = dyn_id_by_name[bn]
                    ptr_e = f"(ctx->dyn_nbytes[{did}] ? (ctx->dynamic_arena + ctx->dyn_offsets[{did}]) : nullptr)"
                else:
                    ptr_e = f"(ctx->static_arena + {static_offsets[bn]}ULL)"
                arg_exprs.append(f"reinterpret_cast<{const_q}{ct}*>({ptr_e})")
            else:
                if p.name in static_sc:
                    eval_lines.append(
                        f"    const int64_t {p.name} = {static_sc[p.name]}LL;"
                    )
                else:
                    eval_lines.append(
                        f"    const int64_t {p.name} = ctx->sym_extents[{sym_ids[p.name]}];"
                    )
                arg_exprs.append(p.name)

        wx, wy, wz = k_obj.workgroup_size
        if k_obj.grid_dims is not None:
            gx_e, gy_e, gz_e = (_emit_cuda_expr(d) for d in k_obj.grid_dims)
            eval_lines.append(f"    const int64_t _gx = static_cast<int64_t>({gx_e});")
            eval_lines.append(f"    const int64_t _gy = static_cast<int64_t>({gy_e});")
            eval_lines.append(f"    const int64_t _gz = static_cast<int64_t>({gz_e});")
            eval_lines.append("    if (_gx > 0 && _gy > 0 && _gz > 0) {")
            eval_lines.append(
                "      const dim3 _grid(static_cast<unsigned int>(_gx), "
                "static_cast<unsigned int>(_gy), static_cast<unsigned int>(_gz));"
            )
            eval_lines.append(f"      const dim3 _block({wx}u, {wy}u, {wz}u);")
            eval_lines.append(
                f"      {call.kernel_name}<<<_grid, _block, 0, stream>>>({', '.join(arg_exprs)});"
            )
            eval_lines.append("    }")
        else:
            grid_n_e = _dyn_elem_expr(
                call.grid_shape, call.grid_dynamic_axes, sym_ids, "ctx->sym_extents"
            )
            eval_lines.append(
                f"    const int64_t _gn = static_cast<int64_t>({grid_n_e});"
            )
            eval_lines.append("    if (_gn > 0) {")
            eval_lines.append(
                f"      const unsigned int _blocks = static_cast<unsigned int>((_gn + {wx - 1}) / {wx});"
            )
            eval_lines.append(
                f"      {call.kernel_name}<<<_blocks, {wx}u, 0, stream>>>({', '.join(arg_exprs)});"
            )
            eval_lines.append("    }")
        eval_lines.append("  }")

    copy_rows = ",\n  ".join(
        f"{{{aoff}ULL, {boff}ULL, {bnb}ULL, {'true' if fp16 else 'false'}}}"
        for aoff, boff, bnb, fp16 in copy_specs
    )
    inline_rows = ",\n  ".join(
        f"{{{aoff}ULL, {ioff}ULL, {nb}ULL}}" for aoff, ioff, nb in inline_copies
    )
    pub_rows = ",\n  ".join(
        f"{{{'true' if is_d else 'false'}, {idx_or_off}ULL, {st_nb}ULL}}"
        for is_d, idx_or_off, st_nb in public_slots
    )
    needs_blob = weights_bin_meta["nbytes"] > 0

    cuda_source = f"""// Auto-generated by generative_compiler.low_ir (CUDA dynamic bundle, {target_profile.name})
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {{

{_emit_f16_to_f32_helper()}

struct {prefix}CopySpec {{
  std::size_t arena_off;
  std::size_t blob_off;
  std::size_t blob_nbytes;
  bool fp16_to_fp32;
}};

struct {prefix}InlineCopySpec {{
  std::size_t arena_off;
  std::size_t inline_off;
  std::size_t nbytes;
}};

struct {prefix}PubSlotSpec {{
  bool is_dyn;
  std::size_t idx_or_off;
  std::size_t static_nbytes;
}};

static constexpr std::size_t {prefix}kStaticArenaBytes = {static_arena_bytes}ULL;
static constexpr std::size_t {prefix}kWeightsBlobBytes = {weights_bin_meta["nbytes"]}ULL;
static constexpr std::size_t {prefix}kCopyCount = {len(copy_specs)}ULL;
static constexpr std::size_t {prefix}kInlineCount = {len(inline_copies)}ULL;
static constexpr std::size_t {prefix}kNumSyms = {len(symbol_order)}ULL;
static constexpr std::size_t {prefix}kNumDynSlots = {len(dyn_bufs)}ULL;
static constexpr std::size_t {prefix}kNumPubSlots = {len(public_slots)}ULL;

{_format_inline_blob_cpp(inline_blob, f"{prefix}kInlineBlob")}
static const {prefix}CopySpec {prefix}kCopySpecs[{max(1, len(copy_specs))}] = {{
  {copy_rows if copy_rows else "{0ULL, 0ULL, 0ULL, false}"}
}};
static const {prefix}InlineCopySpec {prefix}kInlineCopies[{max(1, len(inline_copies))}] = {{
  {inline_rows if inline_rows else "{0ULL, 0ULL, 0ULL}"}
}};
static const {prefix}PubSlotSpec {prefix}kPubSlots[{max(1, len(public_slots))}] = {{
  {pub_rows if pub_rows else "{false, 0ULL, 0ULL}"}
}};

}}  // namespace

{kernel_src}

struct {prefix}CudaContext {{
  unsigned char* static_arena = nullptr;
  unsigned char* dynamic_arena = nullptr;
  std::size_t dynamic_capacity = 0ULL;
  std::size_t dynamic_workspace_bytes = 0ULL;
  std::size_t dyn_offsets[{max(1, len(dyn_bufs))}] = {{}};
  std::size_t dyn_nbytes[{max(1, len(dyn_bufs))}] = {{}};
  std::int64_t sym_extents[{max(1, len(symbol_order))}] = {{}};
  bool weights_loaded = {"false" if needs_blob else "true"};
  bool prepared = {"false" if dyn_bufs else "true"};
}};

static void {prefix}cuda_destroy({prefix}CudaContext* ctx);

static {prefix}CudaContext* {prefix}cuda_create() {{
  auto* ctx = new {prefix}CudaContext();
  if ({prefix}kStaticArenaBytes > 0ULL) {{
    if (cudaMalloc(&ctx->static_arena, {prefix}kStaticArenaBytes) != cudaSuccess) {{
      delete ctx;
      return nullptr;
    }}
    if (cudaMemset(ctx->static_arena, 0, {prefix}kStaticArenaBytes) != cudaSuccess) {{
      {prefix}cuda_destroy(ctx);
      return nullptr;
    }}
    if ({prefix}kInlineCount > 0ULL) {{
      std::vector<unsigned char> host_init({prefix}kStaticArenaBytes, 0);
      for (std::size_t i = 0; i < {prefix}kInlineCount; ++i) {{
        const auto& c = {prefix}kInlineCopies[i];
        if (c.nbytes > 0ULL) {{
          std::memcpy(host_init.data() + c.arena_off, {prefix}kInlineBlob + c.inline_off, c.nbytes);
        }}
      }}
      if (cudaMemcpy(ctx->static_arena, host_init.data(), {prefix}kStaticArenaBytes, cudaMemcpyHostToDevice) != cudaSuccess) {{
        {prefix}cuda_destroy(ctx);
        return nullptr;
      }}
    }}
  }}
  return ctx;
}}

static void {prefix}cuda_destroy({prefix}CudaContext* ctx) {{
  if (!ctx) return;
  if (ctx->dynamic_arena) cudaFree(ctx->dynamic_arena);
  if (ctx->static_arena) cudaFree(ctx->static_arena);
  delete ctx;
}}

static std::size_t {prefix}cuda_weights_bytes() {{
  return {prefix}kWeightsBlobBytes;
}}

static int {prefix}cuda_load_weights({prefix}CudaContext* ctx, const void* blob, std::size_t nbytes) {{
  if (!ctx || (nbytes > 0ULL && !blob) || nbytes != {prefix}kWeightsBlobBytes) return -1;
  if ({prefix}kStaticArenaBytes > 0ULL && ({prefix}kCopyCount > 0ULL || {prefix}kInlineCount > 0ULL)) {{
    std::vector<unsigned char> host_static({prefix}kStaticArenaBytes, 0);
    for (std::size_t i = 0; i < {prefix}kInlineCount; ++i) {{
      const auto& c = {prefix}kInlineCopies[i];
      if (c.nbytes > 0ULL) {{
        std::memcpy(host_static.data() + c.arena_off, {prefix}kInlineBlob + c.inline_off, c.nbytes);
      }}
    }}
    const auto* src = reinterpret_cast<const unsigned char*>(blob);
    for (std::size_t i = 0; i < {prefix}kCopyCount; ++i) {{
      const auto& c = {prefix}kCopySpecs[i];
      if (c.blob_nbytes == 0ULL) continue;
      if (!c.fp16_to_fp32) {{
        std::memcpy(host_static.data() + c.arena_off, src + c.blob_off, c.blob_nbytes);
      }} else {{
        const std::size_t n = c.blob_nbytes / 2ULL;
        const auto* hptr = reinterpret_cast<const std::uint16_t*>(src + c.blob_off);
        auto* fptr = reinterpret_cast<float*>(host_static.data() + c.arena_off);
        for (std::size_t k = 0; k < n; ++k) fptr[k] = _lowir_f16_to_f32(hptr[k]);
      }}
    }}
    if (cudaMemcpy(ctx->static_arena, host_static.data(), {prefix}kStaticArenaBytes, cudaMemcpyHostToDevice) != cudaSuccess) {{
      return -2;
    }}
  }}
  ctx->weights_loaded = true;
  return 0;
}}

static int {prefix}cuda_prepare(
    {prefix}CudaContext* ctx,
    const std::int64_t* sym_extents,
    int n_syms,
    std::size_t max_workspace_bytes = 0ULL,
    bool enforce_budget = false) {{
  if (!ctx || n_syms != static_cast<int>({prefix}kNumSyms) || (n_syms > 0 && !sym_extents)) return -1;
  std::int64_t next_ext[{max(1, len(symbol_order))}] = {{}};
  for (int k = 0; k < n_syms; ++k) {{
    if (sym_extents[k] < 0) return -2;
    next_ext[k] = sym_extents[k];
  }}
  std::size_t next_offs[{max(1, len(dyn_bufs))}] = {{}};
  std::size_t next_nbytes[{max(1, len(dyn_bufs))}] = {{}};
  std::size_t peak = 0ULL;
{chr(10).join(prep_lines)}
  if (enforce_budget && peak > max_workspace_bytes) return -6;
  if (peak > ctx->dynamic_capacity) {{
    if (ctx->dynamic_arena) cudaFree(ctx->dynamic_arena);
    ctx->dynamic_arena = nullptr;
    ctx->dynamic_capacity = 0ULL;
    ctx->prepared = false;
    if (peak > 0ULL) {{
      if (cudaMalloc(&ctx->dynamic_arena, peak) != cudaSuccess) {{
        (void)cudaGetLastError();
        return -3;
      }}
      ctx->dynamic_capacity = peak;
    }}
  }}
  for (std::size_t k = 0; k < {prefix}kNumSyms; ++k) ctx->sym_extents[k] = next_ext[k];
  for (std::size_t i = 0; i < {prefix}kNumDynSlots; ++i) {{
    ctx->dyn_offsets[i] = next_offs[i];
    ctx->dyn_nbytes[i] = next_nbytes[i];
  }}
  ctx->dynamic_workspace_bytes = peak;
  ctx->prepared = true;
  return 0;
}}

static void* {prefix}cuda_slot_ptr({prefix}CudaContext* ctx, int slot_id) {{
  if (!ctx || slot_id < 0 || slot_id >= static_cast<int>({prefix}kNumPubSlots)) return nullptr;
  const auto& ps = {prefix}kPubSlots[slot_id];
  if (ps.is_dyn) {{
    if (!ctx->prepared || ctx->dyn_nbytes[ps.idx_or_off] == 0ULL) return nullptr;
    return ctx->dynamic_arena + ctx->dyn_offsets[ps.idx_or_off];
  }}
  return ctx->static_arena + ps.idx_or_off;
}}

static std::size_t {prefix}cuda_slot_bytes({prefix}CudaContext* ctx, int slot_id) {{
  if (!ctx || slot_id < 0 || slot_id >= static_cast<int>({prefix}kNumPubSlots)) return 0ULL;
  const auto& ps = {prefix}kPubSlots[slot_id];
  if (ps.is_dyn) return ctx->prepared ? ctx->dyn_nbytes[ps.idx_or_off] : 0ULL;
  return ps.static_nbytes;
}}

static int {prefix}cuda_last_error({prefix}CudaContext* ctx) {{
  (void)ctx;
  const cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}}

static int {prefix}cuda_eval(
    {prefix}CudaContext* ctx,
    cudaStream_t stream = nullptr,
    bool run_topo = true,
    bool reset_err = true) {{
  (void)run_topo;
  (void)reset_err;
  if (!ctx || !ctx->weights_loaded) return -1;
  if ({prefix}kNumDynSlots > 0ULL && !ctx->prepared) return -2;
{chr(10).join(eval_lines)}
  const cudaError_t err = cudaGetLastError();
  return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}}

extern "C" {{

void* {prefix}create() {{
  return static_cast<void*>({prefix}cuda_create());
}}

void {prefix}destroy(void* ptr) {{
  {prefix}cuda_destroy(static_cast<{prefix}CudaContext*>(ptr));
}}

std::size_t {prefix}weights_bytes() {{
  return {prefix}cuda_weights_bytes();
}}

std::size_t {prefix}static_arena_bytes() {{
  return {prefix}kStaticArenaBytes;
}}

std::size_t {prefix}dynamic_arena_bytes(void* ptr) {{
  if (!ptr) return 0ULL;
  return static_cast<{prefix}CudaContext*>(ptr)->dynamic_workspace_bytes;
}}

int {prefix}load_weights(void* ptr, const unsigned char* blob, std::size_t nbytes) {{
  return {prefix}cuda_load_weights(static_cast<{prefix}CudaContext*>(ptr), blob, nbytes);
}}

int {prefix}prepare(void* ptr, const std::int64_t* sym_extents, std::size_t n_syms) {{
  return {prefix}cuda_prepare(static_cast<{prefix}CudaContext*>(ptr), sym_extents, static_cast<int>(n_syms));
}}

void* {prefix}slot_ptr(void* ptr, std::size_t slot_id) {{
  return {prefix}cuda_slot_ptr(static_cast<{prefix}CudaContext*>(ptr), static_cast<int>(slot_id));
}}

std::size_t {prefix}slot_bytes(void* ptr, std::size_t slot_id) {{
  return {prefix}cuda_slot_bytes(static_cast<{prefix}CudaContext*>(ptr), static_cast<int>(slot_id));
}}

int {prefix}copy_input(void* ptr, std::size_t slot_id, const void* host_src, std::size_t nbytes) {{
  auto* ctx = static_cast<{prefix}CudaContext*>(ptr);
  const std::size_t expected = {prefix}cuda_slot_bytes(ctx, static_cast<int>(slot_id));
  if (nbytes != expected) return -1;
  if (nbytes == 0ULL) return 0;
  void* dst = {prefix}cuda_slot_ptr(ctx, static_cast<int>(slot_id));
  if (!dst || !host_src) return -2;
  const cudaError_t err = cudaMemcpy(dst, host_src, nbytes, cudaMemcpyHostToDevice);
  return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}}

int {prefix}copy_output(void* ptr, std::size_t slot_id, void* host_dst, std::size_t nbytes) {{
  auto* ctx = static_cast<{prefix}CudaContext*>(ptr);
  const std::size_t expected = {prefix}cuda_slot_bytes(ctx, static_cast<int>(slot_id));
  if (nbytes != expected) return -1;
  if (nbytes == 0ULL) return 0;
  const void* src = {prefix}cuda_slot_ptr(ctx, static_cast<int>(slot_id));
  if (!src || !host_dst) return -2;
  const cudaError_t err = cudaMemcpy(host_dst, src, nbytes, cudaMemcpyDeviceToHost);
  return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}}

int {prefix}eval(void* ptr) {{
  auto* ctx = static_cast<{prefix}CudaContext*>(ptr);
  const int rc = {prefix}cuda_eval(ctx, nullptr, true, true);
  if (rc != 0) return rc;
  const cudaError_t sync_err = cudaDeviceSynchronize();
  return (sync_err == cudaSuccess) ? 0 : static_cast<int>(sync_err);
}}

}}  // extern "C"
{extra_source}
"""

    manifest: dict[str, typing.Any] = {
        "format": "gqc-tensor-cuda-dynamic-v1",
        "prefix": prefix,
        "gemm_precision": gemm_precision,
        "symbol_order": list(symbol_order),
        "trace_extents": dict(trace_extents),
        "static_arena_bytes": int(static_arena_bytes),
        "dyn_slot_count": len(dyn_bufs),
        "dynamic_inputs": dynamic_inputs_meta,
        "outputs": outputs_meta,
        "weights_bin": weights_bin_meta,
        "low_ir": _build_low_ir_manifest_section(lowered, target_profile),
    }

    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "model.cu").write_text(cuda_source, encoding="utf-8")
        (target_dir / "weights.bin").write_bytes(weights_blob)
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    from generative_compiler.tensor.cuda_resident_dynamic_plan import (
        CudaResidentDynamicBundle,
    )

    return CudaResidentDynamicBundle(
        cuda_source=cuda_source,
        weights_blob=weights_blob,
        manifest=manifest,
    )


def _emit_webgpu_bundle(
    plan: typing.Any,
    lowered: LoweredLowIrProgram,
    target_profile: TargetProfile,
    *,
    symbol_order: tuple[str, ...],
    trace_extents: dict[str, int],
    weight_feeds: typing.Mapping[str, typing.Any],
    weight_storage_dtype: str,
    out_dir: str | Path | None,
) -> WebGpuDynamicBundle:
    """Emit a ``WebGpuDynamicBundle`` from verified, optimized ``low_ir`` WGSL shaders."""
    (
        _static_arena_bytes,
        _static_offsets,
        _dyn_id_by_name,
        _dyn_bufs,
        _public_slots,
        dynamic_inputs_meta,
        outputs_meta,
        weights_bin_meta,
        _copy_specs,
        _weights_blob,
        _inline_copies,
        _inline_blob,
    ) = _build_layout_and_weights(
        plan,
        lowered,
        weight_feeds=weight_feeds,
        weight_storage_dtype=weight_storage_dtype,
        align=256,
    )

    shaders = lowered.emit_wgsl()
    sections: list[str] = []
    for k_name, wgsl in shaders.items():
        sections.append(f"// === WEBGPU MODULE: {k_name} ===\n{wgsl.rstrip()}")
    wgsl_source = (
        ("\n\n".join(sections) + "\n") if sections else "// empty low_ir module\n"
    )

    dispatches: list[dict[str, typing.Any]] = []
    for call in lowered.calls:
        k_obj = next(k for k in lowered.module.kernels if k.name == call.kernel_name)
        dispatches.append(
            {
                "kind": "gemm_tiled"
                if call.kernel_name in lowered.schedules
                else "low_ir",
                "module": call.kernel_name,
                "entry_point": call.kernel_name,
                "buffer_args": list(call.buffer_args),
                "scalar_args": list(call.scalar_args),
                "static_scalar_values": dict(call.static_scalar_values),
                "grid_shape": list(call.grid_shape),
                "grid_dynamic_axes": {
                    str(ax): sym for ax, sym in call.grid_dynamic_axes
                },
                "workgroup_size": list(k_obj.workgroup_size),
                "is_spmd": call.is_spmd,
            }
        )

    plan_json: dict[str, typing.Any] = {
        "format": "gqc-webgpu-lowir-v1",
        "symbols": list(symbol_order),
        "trace_extents": dict(trace_extents),
        "weights_blob_bytes": int(weights_bin_meta["nbytes"]),
        "weights_bin": weights_bin_meta,
        "inputs": dynamic_inputs_meta,
        "outputs": outputs_meta,
        "buffers": [
            {
                "name": bs.name,
                "dtype": _LOW_IR_TO_TENSOR_DTYPE[bs.dtype],
                "shape": list(bs.shape),
                "dynamic_axes": {str(ax): sym for ax, sym in bs.dynamic_axes},
                "role": bs.role,
            }
            for bs in lowered.buffers
        ],
        "dispatches": dispatches,
        "shader_count": len(shaders),
        "gemm_dispatches": len(lowered.schedules),
        "max_workgroup_bytes": max(
            (st.shared_bytes for st in lowered.stats.values()),
            default=0,
        ),
        "low_ir": _build_low_ir_manifest_section(lowered, target_profile),
    }

    wgsl_sha256 = hashlib.sha256(wgsl_source.encode("utf-8")).hexdigest()
    plan_bytes = (json.dumps(plan_json, indent=2) + "\n").encode("utf-8")
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()

    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "kernels.wgsl").write_text(wgsl_source, encoding="utf-8")
        (target_dir / "webgpu_plan.json").write_text(
            plan_bytes.decode("utf-8"), encoding="utf-8"
        )

    from generative_compiler.tensor.webgpu_emit import WebGpuDynamicBundle

    return WebGpuDynamicBundle(
        wgsl_source=wgsl_source,
        plan_json=plan_json,
        wgsl_sha256=wgsl_sha256,
        plan_sha256=plan_sha256,
    )


def compile_dynamic_program_via_low_ir(
    program: Program,
    plan: typing.Any,
    *,
    backend: typing.Literal["cuda", "cpu", "webgpu"],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] = (),
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo | TargetProfile = "sm_80",
    gemm_precision: str = "fp32",
    weight_storage_dtype: str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    out_dir: str | Path | None = None,
    autotune_cache_dir: str | Path | None = None,
) -> CpuResidentBundle | CudaResidentDynamicBundle | WebGpuDynamicBundle:
    """Compile a planned ``TensorIR`` ``Program`` end-to-end through ``low_ir``.

    Lowers ``program`` via :func:`lower_tensor_program` with schedule selection
    for the target hardware profile, verifies shared-memory and barrier safety,
    optimizes kernels, and packs a production-compatible bundle for ``backend``.
    """
    if not _PREFIX_RE.match(prefix):
        raise ValueError(f"invalid C identifier prefix: {prefix!r}")
    if backend not in ("cuda", "cpu", "webgpu"):
        raise ValueError(
            f"unsupported dynamic backend {backend!r}; expected 'cuda', 'cpu', or 'webgpu'"
        )

    target_profile = _resolve_target_profile(backend, target)
    norm_dyn = _normalize_dynamic_axes_for_low_ir(dynamic_axes)
    weights = dict(weight_feeds or {})
    lowered = lower_tensor_program(
        program,
        dynamic_axes=norm_dyn,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        kernel_prefix=f"{prefix}lowir_",
        workgroup_size=min(256, target_profile.max_threads_per_block),
        target=target_profile,
        autotune_cache_dir=autotune_cache_dir,
        verify=True,
        optimize=True,
    )

    sym_order = tuple(dict.fromkeys((*symbol_order, *lowered.symbol_order)))
    trace_extents: dict[str, int] = {}
    for bs in lowered.buffers:
        for ax, sym in bs.dynamic_axes:
            trace_extents.setdefault(sym, int(bs.shape[ax]))
    for sym in sym_order:
        trace_extents.setdefault(sym, 1)

    if backend == "cpu":
        return _emit_cpu_bundle(
            plan,
            lowered,
            target_profile,
            symbol_order=sym_order,
            trace_extents=trace_extents,
            weight_feeds=weights,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_source=extra_source,
            out_dir=out_dir,
        )
    if backend == "cuda":
        return _emit_cuda_bundle(
            plan,
            lowered,
            target_profile,
            symbol_order=sym_order,
            trace_extents=trace_extents,
            weight_feeds=weights,
            weight_storage_dtype=weight_storage_dtype,
            gemm_precision=gemm_precision,
            prefix=prefix,
            extra_source=extra_source,
            out_dir=out_dir,
        )
    return _emit_webgpu_bundle(
        plan,
        lowered,
        target_profile,
        symbol_order=sym_order,
        trace_extents=trace_extents,
        weight_feeds=weights,
        weight_storage_dtype=weight_storage_dtype,
        out_dir=out_dir,
    )


__all__ = ["compile_dynamic_program_via_low_ir"]
