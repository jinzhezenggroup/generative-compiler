"""Apple Silicon Metal Shading Language (MSL) emitter for ``generative_compiler.low_ir``.

Translates verified, legalized :class:`~generative_compiler.low_ir.ir.KernelFunc`
and :class:`~generative_compiler.low_ir.ir.LowIrModule` trees into standalone
Metal Shading Language (``.metal``) compute kernels using ``device`` buffer
bindings, ``constant <name>_Params&`` scalar structs, ``threadgroup`` shared
memory, ``threadgroup_barrier(mem_flags::mem_threadgroup)``, and
``simd_sum`` / ``simd_max`` / ``simd_min`` simdgroup reductions.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import math
import typing
from fractions import Fraction

from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    MathCall,
    RawStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
    WarpReduce,
    WhileLoop,
)
from .legalize import TargetCapabilities
from .mma import MMA_METAL_SIMDGROUP_F16, MMA_METAL_SIMDGROUP_F32

# ---------------------------------------------------------------------------
# Apple Silicon Hardware Capability Preset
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
)

# Metal Shading Language lacks native 64-bit float (`double`); f64 is demoted
# to f32 during legalization and mapped defensively to `float` here.
_METAL_TYPES: dict[ScalarType, str] = {
    "f16": "half",
    "bf16": "bfloat",
    "f32": "float",
    "f64": "float",
    "i32": "int",
    "i64": "long",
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
}


def _metal_type(dt: ScalarType) -> str:
    return _METAL_TYPES[dt]


def _metal_const(c: Const) -> str:
    dt = c.dtype
    v = c.value
    if dt == "bool":
        return "true" if bool(v) else "false"
    if dt == "i32":
        return f"{int(v)}"
    if dt == "i64":
        return f"{int(v)}L"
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
    if isinstance(expr, MathCall):
        if expr.fn == "expm1":
            a0 = _emit_expr(expr.args[0], scalar_params)
            return f"(exp({a0}) - 1.0f)"
        if expr.fn == "log1p":
            a0 = _emit_expr(expr.args[0], scalar_params)
            return f"log(1.0f + ({a0}))"
        fn = _METAL_MATH.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported Metal MathCall: {expr.fn!r}")
        args = ", ".join(_emit_expr(a, scalar_params) for a in expr.args)
        return f"{fn}({args})"
    if isinstance(expr, Load):
        return f"{expr.buf}[{_emit_expr(expr.index, scalar_params)}]"
    if isinstance(expr, VectorLoad):
        idx = _emit_expr(expr.index, scalar_params)
        space = "threadgroup" if expr.memspace == "shared" else "device"
        vtype = f"{_metal_type(expr.dtype)}{expr.lanes}"
        return f"(*(reinterpret_cast<const {space} {vtype}*>(&{expr.buf}[{idx}])))"
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _emit_stmts(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    scalar_params: frozenset[str],
) -> None:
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
        elif isinstance(st, Assign):
            out.append(
                f"{indent}{st.name} {st.op} {_emit_expr(st.value, scalar_params)};"
            )
        elif isinstance(st, Store):
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index, scalar_params)}] = "
                f"{_emit_expr(st.value, scalar_params)};"
            )
        elif isinstance(st, AtomicAdd):
            idx_e = _emit_expr(st.index, scalar_params)
            val_e = _emit_expr(st.value, scalar_params)
            out.append(f"{indent}{st.buf}[{idx_e}] += {val_e};")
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
            _emit_stmts(st.body, indent + "  ", out, scalar_params)
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(f"{indent}if ({_emit_expr(st.cond, scalar_params)}) {{")
            _emit_stmts(st.then_body, indent + "  ", out, scalar_params)
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(st.else_body, indent + "  ", out, scalar_params)
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(f"{indent}while ({_emit_expr(st.cond, scalar_params)}) {{")
            _emit_stmts(st.body, indent + "  ", out, scalar_params)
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
        out.append(f"  threadgroup {_metal_type(sb.dtype)} {sb.name}[{sb.num_elems}];")

    _emit_stmts(kernel.body, "  ", out, scalar_names)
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
    if module.helper_code:
        parts.append(module.helper_code.rstrip() + "\n")
    for k in module.kernels:
        parts.append(emit_metal_kernel(k))
    return "\n".join(parts)
