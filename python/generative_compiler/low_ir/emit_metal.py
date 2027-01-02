"""Apple Silicon Metal Shading Language (MSL) emitter & runtime scaffold for ``low_ir``.

Translates verified, legalized :class:`~generative_compiler.low_ir.ir.KernelFunc`
and :class:`~generative_compiler.low_ir.ir.LowIrModule` trees into standalone
Metal Shading Language (``.metal``) compute kernels using ``device`` buffer
bindings, ``constant <name>_Params&`` scalar structs, ``threadgroup`` shared
memory, ``threadgroup_barrier(mem_flags::mem_threadgroup)``, and
``simd_sum`` / ``simd_max`` / ``simd_min`` simdgroup reductions.

Also provides:
- :data:`APPLE_M3_CAPABILITIES` (fast FP32 default, ``unified_memory=True``) and
  :data:`APPLE_M3_DF64_CAPABILITIES` (``fp64_policy="dekker_df64"`` for ~48-bit
  emulated double precision without hardware FP64).
- :func:`emit_metal_host_launcher`: generates a standalone Objective-C++
  (``.mm``) host launcher using ``MTLResourceStorageModeShared`` Unified Memory
  (zero-copy for page-aligned allocations, with automatic fallback for
  unaligned buffers) and configurable ``MTLMathModeSafe`` / ``-fno-fast-math``
  to preserve Knuth ``TwoSum`` rounding in Dekker ``df64`` mode.
- :func:`compile_metal_source_to_metallib`: invokes Apple's official
  ``xcrun -sdk macosx metal`` and ``xcrun -sdk macosx metallib`` AOT toolchain.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import typing
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    AtomicOp,
    Barrier,
    BinaryOp,
    BitCastOp,
    BreakStmt,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclArray,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    MathCall,
    RawStmt,
    ReturnStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
    VectorLoadUnpack,
    VectorStore,
    WarpBallot,
    WarpReduce,
    WarpScan,
    WarpShuffle,
    WarpVote,
    WhileLoop,
    is_float_type,
)
from .legalize import TargetCapabilities
from .mma import MMA_METAL_SIMDGROUP_F16, MMA_METAL_SIMDGROUP_F32

# ---------------------------------------------------------------------------
# Apple Silicon Hardware Capability Presets
# ---------------------------------------------------------------------------

APPLE_M3_CAPABILITIES = TargetCapabilities(
    supports_fp64=False,
    supports_fp16=True,
    supports_bf16=True,
    supports_shared_memory=True,
    max_shared_bytes=32768,
    supports_subgroup_reduce=True,
    subgroup_size=32,
    supports_async_copy=False,
    supports_mma=True,
    mma_shapes=(MMA_METAL_SIMDGROUP_F16, MMA_METAL_SIMDGROUP_F32),
    supports_atomics_f32=True,
    supports_atomics_f64=False,
    max_workgroup_size=1024,
    max_vec_width=4,
    fp64_policy="auto",
    unified_memory=True,
)

APPLE_M3_DF64_CAPABILITIES = replace(
    APPLE_M3_CAPABILITIES,
    fp64_policy="dekker_df64",
)

# Metal Shading Language lacks native 64-bit float (`double`); f64 is either
# demoted to f32 or lowered to Dekker df64 pairs during legalization.
_METAL_TYPES: dict[ScalarType, str] = {
    "f16": "half",
    "bf16": "bfloat",
    "f32": "float",
    "f64": "float",
    "i32": "int",
    "i64": "long",
    "u8": "uchar",
    "u32": "uint",
    "u64": "ulong",
    "bool": "bool",
}

_METAL_MATH: dict[str, str] = {
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "sin": "sin",
    "cos": "cos",
    "asin": "asin",
    "acos": "acos",
    "tanh": "tanh",
    "floor": "floor",
    "ceil": "ceil",
    "round": "rint",
    "pow": "pow",
    "min": "fmin",
    "max": "fmax",
    "copysign": "copysign",
    "atan2": "atan2",
    "isfinite": "isfinite",
    "popc": "popcount",
    "clz": "clz",
    "erf": "_gc_erf",
    "erfc": "_gc_erfc",
}

# Portable Abramowitz & Stegun 7.1.26 erf/erfc approximations for MSL
# (Metal's <metal_stdlib> omits erf/erfc).
_METAL_ERF_HELPERS = """\
static inline float _gc_erf(float x) {
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float y = 1.0f - poly * exp(-(ax * ax));
  return select(y, -y, x < 0.0f);
}

static inline float _gc_erfc(float x) {
  return 1.0f - _gc_erf(x);
}
"""

# Portable thread-safe float32 atomic CAS helpers for MSL 2.3+ / 3.x across both
# `device` and `threadgroup` address spaces (uses C-style pointer casts as required by MSL).
_METAL_F32_ATOMIC_HELPERS = """\
static inline float _gc_atomic_add_f32(device float* addr, float val) {
  device atomic<uint>* uaddr = (device atomic<uint>*)(addr);
  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(expected);
    const uint desired = as_type<uint>(cur + val);
    if (atomic_compare_exchange_weak_explicit(
            uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
      return cur;
    }
  }
}

static inline float _gc_atomic_add_f32(threadgroup float* addr, float val) {
  threadgroup atomic<uint>* uaddr = (threadgroup atomic<uint>*)(addr);
  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(expected);
    const uint desired = as_type<uint>(cur + val);
    if (atomic_compare_exchange_weak_explicit(
            uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
      return cur;
    }
  }
}

static inline float _gc_atomic_exch_f32(device float* addr, float val) {
  device atomic<uint>* uaddr = (device atomic<uint>*)(addr);
  return as_type<float>(
      atomic_exchange_explicit(uaddr, as_type<uint>(val), memory_order_relaxed));
}

static inline float _gc_atomic_exch_f32(threadgroup float* addr, float val) {
  threadgroup atomic<uint>* uaddr = (threadgroup atomic<uint>*)(addr);
  return as_type<float>(
      atomic_exchange_explicit(uaddr, as_type<uint>(val), memory_order_relaxed));
}

static inline float _gc_atomic_cas_f32(device float* addr, float cmp, float val) {
  device atomic<uint>* uaddr = (device atomic<uint>*)(addr);
  const uint cmp_u = as_type<uint>(cmp);
  uint expected = cmp_u;
  while (!atomic_compare_exchange_weak_explicit(
             uaddr, &expected, as_type<uint>(val), memory_order_relaxed, memory_order_relaxed) &&
         expected == cmp_u) {}
  return as_type<float>(expected);
}

static inline float _gc_atomic_cas_f32(threadgroup float* addr, float cmp, float val) {
  threadgroup atomic<uint>* uaddr = (threadgroup atomic<uint>*)(addr);
  const uint cmp_u = as_type<uint>(cmp);
  uint expected = cmp_u;
  while (!atomic_compare_exchange_weak_explicit(
             uaddr, &expected, as_type<uint>(val), memory_order_relaxed, memory_order_relaxed) &&
         expected == cmp_u) {}
  return as_type<float>(expected);
}

static inline float _gc_atomic_max_f32(device float* addr, float val) {
  device atomic<uint>* uaddr = (device atomic<uint>*)(addr);
  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(expected);
    const uint desired = as_type<uint>(fmax(cur, val));
    if (atomic_compare_exchange_weak_explicit(
            uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
      return cur;
    }
  }
}

static inline float _gc_atomic_max_f32(threadgroup float* addr, float val) {
  threadgroup atomic<uint>* uaddr = (threadgroup atomic<uint>*)(addr);
  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(expected);
    const uint desired = as_type<uint>(fmax(cur, val));
    if (atomic_compare_exchange_weak_explicit(
            uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
      return cur;
    }
  }
}

static inline float _gc_atomic_min_f32(device float* addr, float val) {
  device atomic<uint>* uaddr = (device atomic<uint>*)(addr);
  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(expected);
    const uint desired = as_type<uint>(fmin(cur, val));
    if (atomic_compare_exchange_weak_explicit(
            uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
      return cur;
    }
  }
}

static inline float _gc_atomic_min_f32(threadgroup float* addr, float val) {
  threadgroup atomic<uint>* uaddr = (threadgroup atomic<uint>*)(addr);
  uint expected = atomic_load_explicit(uaddr, memory_order_relaxed);
  while (true) {
    const float cur = as_type<float>(expected);
    const uint desired = as_type<uint>(fmin(cur, val));
    if (atomic_compare_exchange_weak_explicit(
            uaddr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
      return cur;
    }
  }
}
"""


def _metal_type(dt: ScalarType) -> str:
    return _METAL_TYPES[dt]


def _expr_uses_erf(expr: Expr) -> bool:
    if isinstance(expr, MathCall):
        if expr.fn in ("erf", "erfc"):
            return True
        return any(_expr_uses_erf(a) for a in expr.args)
    if isinstance(expr, UnaryOp):
        return _expr_uses_erf(expr.operand)
    if isinstance(expr, CastOp):
        return _expr_uses_erf(expr.value)
    if isinstance(expr, BinaryOp):
        return _expr_uses_erf(expr.lhs) or _expr_uses_erf(expr.rhs)
    if isinstance(expr, FmaOp):
        return (
            _expr_uses_erf(expr.a) or _expr_uses_erf(expr.b) or _expr_uses_erf(expr.c)
        )
    if isinstance(expr, SelectOp):
        return (
            _expr_uses_erf(expr.cond)
            or _expr_uses_erf(expr.true_val)
            or _expr_uses_erf(expr.false_val)
        )
    if isinstance(expr, (Load, VectorLoad)):
        return _expr_uses_erf(expr.index)
    if isinstance(expr, BitCastOp):
        return _expr_uses_erf(expr.value)
    return False


def _stmts_use_erf(stmts: typing.Sequence[Stmt]) -> bool:
    for st in stmts:
        if isinstance(st, Let) and _expr_uses_erf(st.value):
            return True
        if (
            isinstance(st, (DeclVar, DeclArray))
            and st.init is not None
            and _expr_uses_erf(st.init)
        ):
            return True
        if isinstance(st, Assign) and _expr_uses_erf(st.value):
            return True
        if isinstance(st, (Store, AtomicAdd)) and (
            _expr_uses_erf(st.index) or _expr_uses_erf(st.value)
        ):
            return True
        if isinstance(st, VectorStore) and (
            _expr_uses_erf(st.index) or any(_expr_uses_erf(v) for v in st.values)
        ):
            return True
        if isinstance(st, AtomicOp) and (
            _expr_uses_erf(st.index)
            or _expr_uses_erf(st.value)
            or (st.compare is not None and _expr_uses_erf(st.compare))
        ):
            return True
        if isinstance(st, (WarpBallot, WarpVote)) and _expr_uses_erf(st.pred):
            return True
        if isinstance(st, WarpShuffle) and (
            _expr_uses_erf(st.src) or _expr_uses_erf(st.lane_or_mask)
        ):
            return True
        if isinstance(st, VectorLoadUnpack) and _expr_uses_erf(st.index):
            return True
        if isinstance(st, VectorStore) and (
            _expr_uses_erf(st.index) or any(_expr_uses_erf(v) for v in st.values)
        ):
            return True
        if isinstance(st, ForLoop) and (
            _expr_uses_erf(st.start)
            or _expr_uses_erf(st.stop)
            or _expr_uses_erf(st.step)
            or _stmts_use_erf(st.body)
        ):
            return True
        if isinstance(st, IfStmt) and (
            _expr_uses_erf(st.cond)
            or _stmts_use_erf(st.then_body)
            or _stmts_use_erf(st.else_body)
        ):
            return True
        if isinstance(st, WhileLoop) and (
            _expr_uses_erf(st.cond) or _stmts_use_erf(st.body)
        ):
            return True
    return False


def _kernel_buf_dtypes(kernel: KernelFunc) -> dict[str, ScalarType]:
    dtypes: dict[str, ScalarType] = {
        p.name: p.dtype for p in kernel.params if isinstance(p, BufferParam)
    }
    for sb in kernel.shared_buffers:
        dtypes[sb.name] = sb.dtype
    return dtypes


def _stmts_use_f32_atomic(
    stmts: typing.Sequence[Stmt],
    buf_dtypes: typing.Mapping[str, ScalarType],
) -> bool:
    for st in stmts:
        if isinstance(st, AtomicAdd) and buf_dtypes.get(st.buf, "f32") in (
            "f32",
            "f64",
        ):
            return True
        if isinstance(st, AtomicOp) and st.dtype in ("f32", "f64"):
            return True
        if isinstance(st, (ForLoop, WhileLoop)) and _stmts_use_f32_atomic(
            st.body, buf_dtypes
        ):
            return True
        if isinstance(st, IfStmt) and (
            _stmts_use_f32_atomic(st.then_body, buf_dtypes)
            or _stmts_use_f32_atomic(st.else_body, buf_dtypes)
        ):
            return True
    return False


def _metal_const(c: Const) -> str:
    dt = c.dtype
    v = c.value
    if dt == "bool":
        return "true" if bool(v) else "false"
    if dt == "i32":
        return f"{int(v)}"
    if dt == "i64":
        return f"{int(v)}L"
    if dt == "u8":
        return f"static_cast<uchar>({int(v)}u)"
    if dt == "u32":
        return f"{int(v)}u"
    if dt == "u64":
        return f"{int(v)}UL"
    fv = float(v) if isinstance(v, (int, float, Fraction)) else float(int(v))
    if not math.isfinite(fv):
        if math.isnan(fv):
            return "NAN"
        return "-INFINITY" if fv < 0 else "INFINITY"
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    if dt in ("f32", "f64"):
        return f"{s}f"
    return f"static_cast<{_metal_type(dt)}>({s}f)"


def _metal_intrinsic(intr: IntrinsicIdx) -> str:
    ax = ("x", "y", "z")[intr.axis]
    mt = _metal_type(intr.dtype)
    if intr.kind == "thread_id":
        return f"static_cast<{mt}>(_tid3.{ax})"
    if intr.kind == "block_id":
        return f"static_cast<{mt}>(_bid3.{ax})"
    if intr.kind == "block_dim":
        return f"static_cast<{mt}>(_bdim3.{ax})"
    if intr.kind == "grid_dim":
        return f"static_cast<{mt}>(_gdim3.{ax})"
    if intr.kind == "global_id":
        return f"static_cast<{mt}>(_gid3.{ax})"
    if intr.kind == "lane_id":
        return f"static_cast<{mt}>(_tid3.x & 31u)"
    return f"static_cast<{mt}>(_tid3.x >> 5u)"


def _emit_expr(expr: Expr, scalar_params: frozenset[str]) -> str:
    if isinstance(expr, Var):
        return f"_params.{expr.name}" if expr.name in scalar_params else expr.name
    if isinstance(expr, Const):
        return _metal_const(expr)
    if isinstance(expr, IntrinsicIdx):
        return _metal_intrinsic(expr)
    if isinstance(expr, UnaryOp):
        inner = _emit_expr(expr.operand, scalar_params)
        if expr.op == "neg":
            return f"(-({inner}))"
        if expr.op == "abs":
            return f"abs({inner})"
        if expr.op == "not":
            return f"(!({inner}))"
        if expr.op == "bit_not":
            return f"(~({inner}))"
        raise ValueError(f"unsupported Metal UnaryOp: {expr.op!r}")
    if isinstance(expr, BinaryOp):
        lhs = _emit_expr(expr.lhs, scalar_params)
        rhs = _emit_expr(expr.rhs, scalar_params)
        return f"(({lhs}) {expr.op} ({rhs}))"
    if isinstance(expr, FmaOp):
        a = _emit_expr(expr.a, scalar_params)
        b = _emit_expr(expr.b, scalar_params)
        c = _emit_expr(expr.c, scalar_params)
        return f"fma({a}, {b}, {c})"
    if isinstance(expr, SelectOp):
        # Metal select(a, b, cond) returns b when cond is true, matching WGSL.
        c = _emit_expr(expr.cond, scalar_params)
        t = _emit_expr(expr.true_val, scalar_params)
        f = _emit_expr(expr.false_val, scalar_params)
        return f"select({f}, {t}, {c})"
    if isinstance(expr, CastOp):
        return f"static_cast<{_metal_type(expr.dtype)}>({_emit_expr(expr.value, scalar_params)})"
    if isinstance(expr, BitCastOp):
        return f"as_type<{_metal_type(expr.dtype)}>({_emit_expr(expr.value, scalar_params)})"
    if isinstance(expr, IsNull):
        return f"({expr.buf} == nullptr)"
    if isinstance(expr, MathCall):
        if expr.fn == "ffs":
            a0 = _emit_expr(expr.args[0], scalar_params)
            return f"select(static_cast<int>(ctz(static_cast<uint>({a0}))) + 1, 0, static_cast<uint>({a0}) == 0u)"
        if expr.fn == "expm1":
            a0 = _emit_expr(expr.args[0], scalar_params)
            return f"(exp({a0}) - 1.0f)"
        if expr.fn == "log1p":
            a0 = _emit_expr(expr.args[0], scalar_params)
            return f"log(1.0f + ({a0}))"
        if expr.fn in ("min", "max") and not is_float_type(expr.dtype):
            args = ", ".join(_emit_expr(a, scalar_params) for a in expr.args)
            return f"{expr.fn}({args})"
        fn = _METAL_MATH.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported Metal MathCall: {expr.fn!r}")
        args = ", ".join(_emit_expr(a, scalar_params) for a in expr.args)
        return f"{fn}({args})"
    if isinstance(expr, Load):
        return f"{expr.buf}[{_emit_expr(expr.index, scalar_params)}]"
    if isinstance(expr, VectorLoad):
        # Metal Shading Language disallows C++ reinterpret_cast; use C-style pointer cast.
        idx = _emit_expr(expr.index, scalar_params)
        space = "threadgroup" if expr.memspace == "shared" else "device"
        vtype = f"{_metal_type(expr.dtype)}{expr.lanes}"
        return f"(*(const {space} {vtype}*)(&{expr.buf}[{idx}]))"
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _emit_stmts(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    scalar_params: frozenset[str],
    buf_dtypes: typing.Mapping[str, ScalarType] | None = None,
) -> None:
    dtypes_map = buf_dtypes or {}
    for st in stmts:
        if isinstance(st, Let):
            out.append(
                f"{indent}const {_metal_type(st.dtype)} {st.name} = "
                f"{_emit_expr(st.value, scalar_params)};"
            )
        elif isinstance(st, DeclVar):
            if st.init is None:
                out.append(f"{indent}{_metal_type(st.dtype)} {st.name};")
            else:
                out.append(
                    f"{indent}{_metal_type(st.dtype)} {st.name} = "
                    f"{_emit_expr(st.init, scalar_params)};"
                )
        elif isinstance(st, DeclArray):
            mt = _metal_type(st.dtype)
            out.append(f"{indent}{mt} {st.name}[{st.num_elems}];")
            if st.init is not None:
                if isinstance(st.init, Const):
                    init_e = _metal_const(st.init)
                else:
                    init_e = f"_da_init_{st.name}"
                    out.append(
                        f"{indent}const {mt} {init_e} = "
                        f"{_emit_expr(st.init, scalar_params)};"
                    )
                out.append(f"{indent}#pragma unroll")
                out.append(
                    f"{indent}for (int _da_i = 0; _da_i < {st.num_elems}; ++_da_i) "
                    f"{{ {st.name}[_da_i] = {init_e}; }}"
                )
        elif isinstance(st, Assign):
            out.append(
                f"{indent}{st.name} {st.op} {_emit_expr(st.value, scalar_params)};"
            )
        elif isinstance(st, Store):
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index, scalar_params)}] = "
                f"{_emit_expr(st.value, scalar_params)};"
            )
        elif isinstance(st, VectorLoadUnpack):
            lanes = len(st.dst_names)
            mty = _metal_type(st.dtype)
            vty = f"{mty}{lanes}"
            space = "threadgroup" if st.memspace == "shared" else "device"
            idx = _emit_expr(st.index, scalar_params)
            vname = f"_vlu_{st.dst_names[0]}"
            out.append(
                f"{indent}const {vty} {vname} = (*(const {space} {vty}*)(&{st.buf}[{idx}]));"
            )
            for nm, comp in zip(st.dst_names, ("x", "y", "z", "w"), strict=False):
                out.append(f"{indent}const {mty} {nm} = {vname}.{comp};")
        elif isinstance(st, VectorStore):
            idx_e = _emit_expr(st.index, scalar_params)
            vals_e = [_emit_expr(v, scalar_params) for v in st.values]
            if st.memspace in ("global", "shared") and st.dtype in (
                "f32",
                "f16",
                "i32",
                "u32",
            ):
                space = "threadgroup" if st.memspace == "shared" else "device"
                vtype = f"{_metal_type(st.dtype)}{len(st.values)}"
                out.append(
                    f"{indent}(*({space} {vtype}*)(&{st.buf}[{idx_e}])) = "
                    f"{vtype}({', '.join(vals_e)});"
                )
            else:
                for k, ve in enumerate(vals_e):
                    k_idx = idx_e if k == 0 else f"({idx_e}) + {k}"
                    out.append(f"{indent}{st.buf}[{k_idx}] = {ve};")
        elif isinstance(st, AtomicAdd):
            idx_e = _emit_expr(st.index, scalar_params)
            val_e = _emit_expr(st.value, scalar_params)
            space = "threadgroup" if st.memspace == "shared" else "device"
            buf_dt = dtypes_map.get(st.buf, "f32")
            if buf_dt in ("i32", "u32"):
                mt = _metal_type(buf_dt)
                out.append(
                    f"{indent}(void)atomic_fetch_add_explicit("
                    f"({space} atomic<{mt}>*)(&{st.buf}[{idx_e}]), "
                    f"{val_e}, memory_order_relaxed);"
                )
            elif buf_dt in ("f32", "f64"):
                out.append(
                    f"{indent}(void)_gc_atomic_add_f32(&{st.buf}[{idx_e}], {val_e});"
                )
            else:
                out.append(f"{indent}{st.buf}[{idx_e}] += {val_e};")
        elif isinstance(st, AtomicOp):
            idx_e = _emit_expr(st.index, scalar_params)
            val_e = _emit_expr(st.value, scalar_params)
            space = "threadgroup" if st.memspace == "shared" else "device"
            mt = _metal_type(st.dtype)
            if st.dtype in ("i32", "u32"):
                if st.op == "cas":
                    assert st.compare is not None
                    cmp_e = _emit_expr(st.compare, scalar_params)
                    out.append(f"{indent}{{")
                    out.append(f"{indent}  const {mt} _cas_cmp = {cmp_e};")
                    out.append(f"{indent}  {mt} _cas_exp = _cas_cmp;")
                    out.append(
                        f"{indent}  while (!atomic_compare_exchange_weak_explicit("
                        f"({space} atomic<{mt}>*)(&{st.buf}[{idx_e}]), "
                        f"&_cas_exp, {val_e}, memory_order_relaxed, memory_order_relaxed) "
                        f"&& _cas_exp == _cas_cmp) {{}}"
                    )
                    if st.dst is not None:
                        out.append(f"{indent}  {st.dst} = _cas_exp;")
                    out.append(f"{indent}}}")
                else:
                    fn_map = {
                        "add": "atomic_fetch_add_explicit",
                        "or": "atomic_fetch_or_explicit",
                        "and": "atomic_fetch_and_explicit",
                        "max": "atomic_fetch_max_explicit",
                        "min": "atomic_fetch_min_explicit",
                        "exch": "atomic_exchange_explicit",
                    }
                    call = (
                        f"{fn_map[st.op]}(({space} atomic<{mt}>*)(&{st.buf}[{idx_e}]), "
                        f"{val_e}, memory_order_relaxed)"
                    )
                    if st.dst is not None:
                        out.append(f"{indent}{st.dst} = {call};")
                    else:
                        out.append(f"{indent}(void){call};")
            elif st.dtype in ("f32", "f64"):
                if st.op == "cas":
                    assert st.compare is not None
                    cmp_e = _emit_expr(st.compare, scalar_params)
                    call = f"_gc_atomic_cas_f32(&{st.buf}[{idx_e}], {cmp_e}, {val_e})"
                else:
                    f32_fn = {
                        "add": "_gc_atomic_add_f32",
                        "exch": "_gc_atomic_exch_f32",
                        "max": "_gc_atomic_max_f32",
                        "min": "_gc_atomic_min_f32",
                    }.get(st.op, "_gc_atomic_add_f32")
                    call = f"{f32_fn}(&{st.buf}[{idx_e}], {val_e})"
                if st.dst is not None:
                    out.append(f"{indent}{st.dst} = {call};")
                else:
                    out.append(f"{indent}(void){call};")
            else:
                if st.dst is not None:
                    out.append(f"{indent}{st.dst} = {st.buf}[{idx_e}];")
                if st.op == "exch":
                    out.append(f"{indent}{st.buf}[{idx_e}] = {val_e};")
                elif st.op == "cas":
                    assert st.compare is not None
                    cmp_e = _emit_expr(st.compare, scalar_params)
                    out.append(
                        f"{indent}if ({st.buf}[{idx_e}] == ({cmp_e})) {st.buf}[{idx_e}] = {val_e};"
                    )
                else:
                    out.append(f"{indent}{st.buf}[{idx_e}] += {val_e};")
        elif isinstance(st, WarpBallot):
            pred_e = _emit_expr(st.pred, scalar_params)
            if st.width == 32:
                out.append(
                    f"{indent}{st.dst} = static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot({pred_e})));"
                )
            else:
                mask_w = (1 << st.width) - 1
                base_e = f"((_tid3.x & 31u) & ~({st.width}u - 1u))"
                out.append(
                    f"{indent}{st.dst} = ((static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot({pred_e}))) >> "
                    f"{base_e}) & {mask_w}u) << {base_e};"
                )
        elif isinstance(st, WarpShuffle):
            shfl_fn = {
                "idx": "simd_shuffle",
                "down": "simd_shuffle_down",
                "up": "simd_shuffle_up",
                "xor": "simd_shuffle_xor",
            }[st.op]
            arg_e = _emit_expr(st.lane_or_mask, scalar_params)
            src_e = _emit_expr(st.src, scalar_params)
            if st.width < 32:
                # Keep sub-warp shuffles strictly within the caller's aligned `width`-lane segment.
                base_e = f"((_tid3.x & 31u) & ~({st.width}u - 1u))"
                seg_lane_e = f"(_tid3.x & ({st.width}u - 1u))"
                uarg_e = f"static_cast<uint>({arg_e})"
                if st.op == "idx":
                    lane_e = f"{base_e} + ({uarg_e} & ({st.width}u - 1u))"
                    out.append(
                        f"{indent}{st.dst} = simd_shuffle({src_e}, "
                        f"static_cast<ushort>({lane_e}));"
                    )
                elif st.op == "down":
                    lane_e = (
                        f"(({seg_lane_e} + {uarg_e}) < {st.width}u) "
                        f"? ((_tid3.x & 31u) + {uarg_e}) : (_tid3.x & 31u)"
                    )
                    out.append(
                        f"{indent}{st.dst} = simd_shuffle({src_e}, "
                        f"static_cast<ushort>({lane_e}));"
                    )
                elif st.op == "up":
                    lane_e = (
                        f"({seg_lane_e} >= {uarg_e}) "
                        f"? ((_tid3.x & 31u) - {uarg_e}) : (_tid3.x & 31u)"
                    )
                    out.append(
                        f"{indent}{st.dst} = simd_shuffle({src_e}, "
                        f"static_cast<ushort>({lane_e}));"
                    )
                else:
                    out.append(
                        f"{indent}{st.dst} = simd_shuffle_xor({src_e}, "
                        f"static_cast<ushort>({uarg_e} & ({st.width}u - 1u)));"
                    )
            else:
                out.append(
                    f"{indent}{st.dst} = {shfl_fn}({src_e}, "
                    f"static_cast<ushort>({arg_e}));"
                )
        elif isinstance(st, WarpVote):
            pred_e = _emit_expr(st.pred, scalar_params)
            if st.width == 32:
                fn = "simd_any" if st.op == "any" else "simd_all"
                out.append(f"{indent}{st.dst} = {fn}({pred_e});")
            else:
                mask_w = (1 << st.width) - 1
                sub_e = (
                    f"((static_cast<uint>(static_cast<simd_vote::vote_t>(simd_ballot({pred_e}))) >> "
                    f"((_tid3.x & 31u) & ~({st.width}u - 1u))) & {mask_w}u)"
                )
                cmp = "!= 0u" if st.op == "any" else f"== {mask_w}u"
                out.append(f"{indent}{st.dst} = ({sub_e} {cmp});")
        elif isinstance(st, WarpScan):
            if st.width == 32:
                fn = (
                    "simd_prefix_inclusive_sum"
                    if st.op == "inclusive_sum"
                    else "simd_prefix_exclusive_sum"
                )
                out.append(f"{indent}{st.dst} = {fn}({st.src});")
            else:
                mt = _metal_type(st.dtype)
                out.append(f"{indent}{{")
                out.append(f"{indent}  {mt} _ws_v = {st.src};")
                out.append(
                    f"{indent}  const uint _ws_lane = _tid3.x & ({st.width}u - 1u);"
                )
                out.append(
                    f"{indent}  for (uint _ws_off = 1u; _ws_off < {st.width}u; _ws_off <<= 1u) {{"
                )
                out.append(
                    f"{indent}    const {mt} _ws_n = simd_shuffle_up(_ws_v, static_cast<ushort>(_ws_off));"
                )
                out.append(f"{indent}    if (_ws_lane >= _ws_off) _ws_v += _ws_n;")
                out.append(f"{indent}  }}")
                if st.op == "exclusive_sum":
                    out.append(
                        f"{indent}  const {mt} _ws_prev = simd_shuffle_up(_ws_v, static_cast<ushort>(1u));"
                    )
                    out.append(
                        f"{indent}  {st.dst} = (_ws_lane == 0u) ? static_cast<{mt}>(0) : _ws_prev;"
                    )
                else:
                    out.append(f"{indent}  {st.dst} = _ws_v;")
                out.append(f"{indent}}}")
        elif isinstance(st, BreakStmt):
            out.append(f"{indent}break;")
        elif isinstance(st, ReturnStmt):
            out.append(f"{indent}return;")
        elif isinstance(st, ForLoop):
            vt = _metal_type(st.var_dtype)
            if st.parallel == "grid_stride":
                start_e = _emit_expr(st.start, scalar_params)
                stop_e = _emit_expr(st.stop, scalar_params)
                out.append(
                    f"{indent}for ({vt} {st.var} = ({start_e}) + "
                    f"static_cast<{vt}>(_gid3.x); "
                    f"{st.var} < ({stop_e}); "
                    f"{st.var} += static_cast<{vt}>(_gdim3.x) * static_cast<{vt}>(_bdim3.x)) {{"
                )
            else:
                if st.unroll is True:
                    out.append(f"{indent}#pragma unroll")
                elif isinstance(st.unroll, int) and st.unroll > 0:
                    out.append(f"{indent}#pragma unroll {st.unroll}")
                out.append(
                    f"{indent}for ({vt} {st.var} = {_emit_expr(st.start, scalar_params)}; "
                    f"{st.var} < {_emit_expr(st.stop, scalar_params)}; "
                    f"{st.var} += {_emit_expr(st.step, scalar_params)}) {{"
                )
            _emit_stmts(st.body, indent + "  ", out, scalar_params, dtypes_map)
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(f"{indent}if ({_emit_expr(st.cond, scalar_params)}) {{")
            _emit_stmts(st.then_body, indent + "  ", out, scalar_params, dtypes_map)
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(st.else_body, indent + "  ", out, scalar_params, dtypes_map)
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(f"{indent}while ({_emit_expr(st.cond, scalar_params)}) {{")
            _emit_stmts(st.body, indent + "  ", out, scalar_params, dtypes_map)
            out.append(f"{indent}}}")
        elif isinstance(st, Barrier):
            if st.kind == "block_sync":
                out.append(f"{indent}threadgroup_barrier(mem_flags::mem_threadgroup);")
            elif st.kind == "warp_sync":
                out.append(f"{indent}simdgroup_barrier(mem_flags::mem_none);")
            else:
                out.append(f"{indent}// barrier({st.kind}) is a no-op on Metal")
        elif isinstance(st, WarpReduce):
            if st.width == 32:
                simd_fn = {
                    "sum": "simd_sum",
                    "max": "simd_max",
                    "min": "simd_min",
                }[st.op]
                out.append(f"{indent}{st.dst} = {simd_fn}({st.src});")
            else:
                mt = _metal_type(st.dtype)
                out.append(f"{indent}{st.dst} = {st.src};")
                out.append(
                    f"{indent}for (uint _w_off = {st.width // 2}u; _w_off > 0u; _w_off >>= 1u) {{"
                )
                out.append(
                    f"{indent}  const {mt} _w_other = simd_shuffle_down({st.dst}, _w_off);"
                )
                if st.op == "sum":
                    out.append(f"{indent}  {st.dst} += _w_other;")
                elif st.op == "max":
                    out.append(f"{indent}  {st.dst} = max({st.dst}, _w_other);")
                elif st.op == "min":
                    out.append(f"{indent}  {st.dst} = min({st.dst}, _w_other);")
                out.append(f"{indent}}}")
        elif isinstance(st, AsyncCopy):
            out.append(
                f"{indent}{st.dst_shared}[{_emit_expr(st.dst_index, scalar_params)}] = "
                f"{st.src_global}[{_emit_expr(st.src_index, scalar_params)}];"
            )
        elif isinstance(st, Comment):
            out.append(f"{indent}// {st.text}")
        elif isinstance(st, RawStmt) and ("metal" in st.targets or "msl" in st.targets):
            for line in st.code.splitlines():
                out.append(f"{indent}{line}")


def emit_metal_kernel(kernel: KernelFunc) -> str:
    """Emit one ``KernelFunc`` as a Metal Shading Language ``kernel void`` function."""
    out: list[str] = []
    if kernel.doc:
        out.append(f"// {kernel.doc}")

    buf_params = [p for p in kernel.params if isinstance(p, BufferParam)]
    sca_params = [p for p in kernel.params if isinstance(p, ScalarParam)]
    scalar_names = frozenset(p.name for p in sca_params)

    if sca_params:
        out.append(f"struct {kernel.name}_Params {{")
        for sp in sca_params:
            out.append(f"  {_metal_type(sp.dtype)} {sp.name};")
        out.append("};")
        out.append("")

    sig_params: list[str] = []
    buf_slot = 0
    for bp in buf_params:
        const_q = "const " if bp.readonly else ""
        sig_params.append(
            f"device {const_q}{_metal_type(bp.dtype)}* {bp.name} [[buffer({buf_slot})]]"
        )
        buf_slot += 1

    if sca_params:
        sig_params.append(
            f"constant {kernel.name}_Params& _params [[buffer({buf_slot})]]"
        )

    tg_slot = 0
    for sb in kernel.shared_buffers:
        if sb.dynamic:
            sig_params.append(
                f"threadgroup {_metal_type(sb.dtype)}* {sb.name} [[threadgroup({tg_slot})]]"
            )
            tg_slot += 1

    sig_params.extend(
        (
            "uint3 _gid3 [[thread_position_in_grid]]",
            "uint3 _bid3 [[threadgroup_position_in_grid]]",
            "uint3 _tid3 [[thread_position_in_threadgroup]]",
            "uint3 _bdim3 [[threads_per_threadgroup]]",
            "uint3 _gdim3 [[threadgroups_per_grid]]",
        )
    )

    out.append(f"kernel void {kernel.name}(")
    for idx, sp_str in enumerate(sig_params):
        comma = "," if idx + 1 < len(sig_params) else ""
        out.append(f"    {sp_str}{comma}")
    out.append(") {")

    for sb in kernel.shared_buffers:
        if not sb.dynamic:
            out.append(
                f"  threadgroup {_metal_type(sb.dtype)} {sb.name}[{sb.num_elems}];"
            )

    _emit_stmts(kernel.body, "  ", out, scalar_names, _kernel_buf_dtypes(kernel))
    out.append("}")
    return "\n".join(out) + "\n"


def emit_metal_module(
    module: LowIrModule,
    *,
    standalone: bool = True,
) -> str:
    """Emit a full ``LowIrModule`` as standalone Metal Shading Language source."""
    parts: list[str] = []
    if standalone:
        parts.append(
            "// Auto-generated from generative_compiler.low_ir (Apple Metal MSL target)\n"
            "#include <metal_stdlib>\n"
            "using namespace metal;\n"
        )
    if any(_stmts_use_erf(k.body) for k in module.kernels):
        parts.append(_METAL_ERF_HELPERS)
    if any(
        _stmts_use_f32_atomic(k.body, _kernel_buf_dtypes(k)) for k in module.kernels
    ):
        parts.append(_METAL_F32_ATOMIC_HELPERS)
    if module.helper_code:
        parts.append(module.helper_code.rstrip() + "\n")
    for k in module.kernels:
        parts.append(emit_metal_kernel(k))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Apple Silicon Unified Memory Host Launcher & xcrun AOT Toolchain Helper
# ---------------------------------------------------------------------------


def emit_metal_host_launcher(
    module: LowIrModule,
    *,
    fast_math: bool = True,
    embed_msl_source: str | None = None,
) -> str:
    """Emit an Objective-C++ (``.mm``) Unified Memory Metal host launcher.

    The generated shared library (compiled on macOS via
    ``clang++ -ObjC++ -std=c++17 -fobjc-arc -shared -fPIC -framework Metal -framework Foundation``)
    uses ``MTLResourceStorageModeShared`` Unified Memory buffers (zero-copy
    via ``newBufferWithBytesNoCopy`` whenever caller pointers and byte lengths
    are ``vm_page_size`` aligned, with automatic shared-buffer fallback
    otherwise).

    Set ``fast_math=False`` for ``dekker_df64`` modules so Apple's Metal
    compiler uses ``MTLMathModeSafe`` / ``fastMathEnabled = NO`` and preserves
    exact IEEE-754 Knuth ``TwoSum`` rounding.
    """
    msl = (
        emit_metal_module(module, standalone=True)
        if embed_msl_source is None
        else embed_msl_source
    )
    fast_math_lit = "true" if fast_math else "false"
    lines: list[str] = [
        "// Auto-generated Apple Silicon Unified Memory Metal host launcher (.mm)",
        "#import <Foundation/Foundation.h>",
        "#import <Metal/Metal.h>",
        "#include <cstdint>",
        "#include <cstdio>",
        "#include <cstring>",
        "#include <mutex>",
        "#include <string>",
        "#include <unistd.h>",
        "#include <vector>",
        "",
        "namespace {",
        f"constexpr bool kGcMetalFastMath = {fast_math_lit};",
        'static const char* kGcMetalMslSource = R"GC_MSL_SRC(',
        msl.rstrip(),
        ')GC_MSL_SRC";',
        "",
        "struct GcMetalContext {",
        "  id<MTLDevice> device = nil;",
        "  id<MTLCommandQueue> queue = nil;",
        "  id<MTLLibrary> library = nil;",
        "  std::string device_name;",
        "  bool initialized = false;",
        "};",
        "",
        "GcMetalContext& gc_metal_ctx() {",
        "  static GcMetalContext ctx;",
        "  static std::once_flag once;",
        "  std::call_once(once, []() {",
        "    @autoreleasepool {",
        "      ctx.device = MTLCreateSystemDefaultDevice();",
        "      if (ctx.device == nil) {",
        "        ctx.initialized = false;",
        "        return;",
        "      }",
        "      if (ctx.device.name != nil) {",
        "        ctx.device_name = std::string([ctx.device.name UTF8String]);",
        "      }",
        "      ctx.queue = [ctx.device newCommandQueue];",
        "      MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];",
        "#if defined(__MAC_15_0)",
        "      if (@available(macOS 15.0, *)) {",
        "        opts.mathMode = kGcMetalFastMath ? MTLMathModeFast : MTLMathModeSafe;",
        "      } else {",
        "#pragma clang diagnostic push",
        '#pragma clang diagnostic ignored "-Wdeprecated-declarations"',
        "        opts.fastMathEnabled = kGcMetalFastMath ? YES : NO;",
        "#pragma clang diagnostic pop",
        "      }",
        "#else",
        "      opts.fastMathEnabled = kGcMetalFastMath ? YES : NO;",
        "#endif",
        "      NSString* src = [NSString stringWithUTF8String:kGcMetalMslSource];",
        "      NSError* err = nil;",
        "      ctx.library = [ctx.device newLibraryWithSource:src options:opts error:&err];",
        "      if (ctx.library == nil) {",
        '        std::fprintf(stderr, "gc_metal: MSL compile failed: %s\\n",',
        '                     err ? [[err localizedDescription] UTF8String] : "unknown");',
        "        ctx.initialized = false;",
        "        return;",
        "      }",
        "      ctx.initialized = (ctx.queue != nil);",
        "    }",
        "  });",
        "  return ctx;",
        "}",
        "",
        "int gc_metal_dispatch_kernel(",
        "    const char* kernel_name,",
        "    uint32_t num_bufs,",
        "    const bool* readonly_flags,",
        "    void* const* bufs,",
        "    const uint64_t* buf_nbytes,",
        "    const void* params_ptr,",
        "    uint64_t params_nbytes,",
        "    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,",
        "    uint32_t block_x, uint32_t block_y, uint32_t block_z) {",
        "  @autoreleasepool {",
        "    GcMetalContext& ctx = gc_metal_ctx();",
        "    if (!ctx.initialized) return -1;",
        "    NSString* fn_name = [NSString stringWithUTF8String:kernel_name];",
        "    id<MTLFunction> fn = [ctx.library newFunctionWithName:fn_name];",
        "    if (fn == nil) {",
        '      std::fprintf(stderr, "gc_metal: missing kernel function %s\\n", kernel_name);',
        "      return -2;",
        "    }",
        "    NSError* err = nil;",
        "    id<MTLComputePipelineState> pso =",
        "        [ctx.device newComputePipelineStateWithFunction:fn error:&err];",
        "    if (pso == nil) {",
        '      std::fprintf(stderr, "gc_metal: pipeline failed for %s: %s\\n", kernel_name,',
        '                   err ? [[err localizedDescription] UTF8String] : "unknown");',
        "      return -3;",
        "    }",
        "    const size_t page_sz = static_cast<size_t>(getpagesize());",
        "    NSMutableArray<id<MTLBuffer>>* mtl_bufs = [NSMutableArray arrayWithCapacity:num_bufs];",
        "    std::vector<bool> zero_copy(num_bufs, false);",
        "    for (uint32_t i = 0; i < num_bufs; ++i) {",
        "      void* ptr = bufs[i];",
        "      const size_t nbytes = static_cast<size_t>(buf_nbytes[i]);",
        "      const size_t alloc_len = (nbytes > 0) ? nbytes : 4;",
        "      const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);",
        "      id<MTLBuffer> mb = nil;",
        "      if (ptr != nullptr && nbytes > 0 && page_sz > 0 &&",
        "          (addr % page_sz) == 0 && (nbytes % page_sz) == 0) {",
        "        mb = [ctx.device newBufferWithBytesNoCopy:ptr",
        "                                           length:alloc_len",
        "                                          options:MTLResourceStorageModeShared",
        "                                      deallocator:nil];",
        "        if (mb != nil) zero_copy[i] = true;",
        "      }",
        "      if (mb == nil) {",
        "        mb = [ctx.device newBufferWithLength:alloc_len",
        "                                     options:MTLResourceStorageModeShared];",
        "        if (mb == nil) return -4;",
        "        if (ptr != nullptr && nbytes > 0) {",
        "          std::memcpy([mb contents], ptr, nbytes);",
        "        }",
        "      }",
        "      [mtl_bufs addObject:mb];",
        "    }",
        "    id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];",
        "    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];",
        "    [enc setComputePipelineState:pso];",
        "    for (uint32_t i = 0; i < num_bufs; ++i) {",
        "      [enc setBuffer:mtl_bufs[i] offset:0 atIndex:i];",
        "    }",
        "    if (params_ptr != nullptr && params_nbytes > 0) {",
        "      [enc setBytes:params_ptr length:static_cast<NSUInteger>(params_nbytes) atIndex:num_bufs];",
        "    }",
        "    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)",
        "        threadsPerThreadgroup:MTLSizeMake(block_x, block_y, block_z)];",
        "    [enc endEncoding];",
        "    [cmd commit];",
        "    [cmd waitUntilCompleted];",
        "    if ([cmd error] != nil) {",
        '      std::fprintf(stderr, "gc_metal: execution failed for %s: %s\\n", kernel_name,',
        "                   [[[cmd error] localizedDescription] UTF8String]);",
        "      return -5;",
        "    }",
        "    for (uint32_t i = 0; i < num_bufs; ++i) {",
        "      if (!readonly_flags[i] && !zero_copy[i] && bufs[i] != nullptr && buf_nbytes[i] > 0) {",
        "        std::memcpy(bufs[i], [mtl_bufs[i] contents], static_cast<size_t>(buf_nbytes[i]));",
        "      }",
        "    }",
        "    return 0;",
        "  }",
        "}",
        "}  // namespace",
        "",
        'extern "C" int gc_metal_is_available(void) {',
        "  return gc_metal_ctx().initialized ? 1 : 0;",
        "}",
        "",
        'extern "C" const char* gc_metal_device_name(void) {',
        "  return gc_metal_ctx().device_name.c_str();",
        "}",
        "",
    ]

    for k in module.kernels:
        buf_params = [p for p in k.params if isinstance(p, BufferParam)]
        n_bufs = len(buf_params)
        ro_init = ", ".join("true" if bp.readonly else "false" for bp in buf_params)
        lines.extend(
            (
                f'extern "C" int {k.name}_metal_launch(',
                "    void* const* bufs,",
                "    const uint64_t* buf_nbytes,",
                "    const void* params_ptr,",
                "    uint64_t params_nbytes,",
                "    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,",
                "    uint32_t block_x, uint32_t block_y, uint32_t block_z) {",
                f"  static constexpr bool kReadonly[{max(1, n_bufs)}] = {{{ro_init if n_bufs else 'true'}}};",
                f'  return gc_metal_dispatch_kernel("{k.name}", {n_bufs}u, kReadonly, bufs, buf_nbytes,',
                "      params_ptr, params_nbytes, grid_x, grid_y, grid_z, block_x, block_y, block_z);",
                "}",
                "",
            )
        )

    return "\n".join(lines)


def compile_metal_source_to_metallib(
    msl_source: str,
    output_path: str | Path,
    *,
    fast_math: bool = True,
) -> Path:
    """Compile MSL source to an Apple ``.metallib`` binary via ``xcrun metal``.

    Invokes Apple's official AOT shader toolchain:
    1. ``xcrun -sdk macosx metal [-fno-fast-math] -c <src.metal> -o <out.air>``
    2. ``xcrun -sdk macosx metallib <out.air> -o <output_path>``
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gc_metal_aot_") as tmp_dir:
        tmp = Path(tmp_dir)
        src_path = tmp / "kernels.metal"
        air_path = tmp / "kernels.air"
        src_path.write_text(msl_source, encoding="utf-8")

        metal_cmd = ["xcrun", "-sdk", "macosx", "metal"]
        if not fast_math:
            metal_cmd.append("-fno-fast-math")
        metal_cmd.extend(["-c", str(src_path), "-o", str(air_path)])
        proc_air = subprocess.run(
            metal_cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_air.returncode != 0:
            raise RuntimeError(
                f"xcrun metal failed (rc={proc_air.returncode}):\n"
                f"{proc_air.stderr}\n{proc_air.stdout}"
            )

        lib_cmd = ["xcrun", "-sdk", "macosx", "metallib", str(air_path), "-o", str(out)]
        proc_lib = subprocess.run(
            lib_cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_lib.returncode != 0:
            raise RuntimeError(
                f"xcrun metallib failed (rc={proc_lib.returncode}):\n"
                f"{proc_lib.stderr}\n{proc_lib.stdout}"
            )
    return out
