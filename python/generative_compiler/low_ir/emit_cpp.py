"""CPU C++17 / OpenMP / WASM-compatible emitter for ``generative_compiler.low_ir``.

Translates the exact same :class:`~generative_compiler.low_ir.ir.KernelFunc`
and :class:`~generative_compiler.low_ir.ir.LowIrModule` trees into portable
host C++17 functions (zero CUDA headers) with optional OpenMP parallel loops
and ``extern "C"`` entry points.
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

_CPP_TYPES: dict[ScalarType, str] = {
    "f16": "float",
    "bf16": "float",
    "f32": "float",
    "f64": "double",
    "i32": "int32_t",
    "i64": "int64_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "bool": "bool",
}

_CPP_MATH: dict[str, str] = {
    "exp": "std::exp",
    "expm1": "std::expm1",
    "log": "std::log",
    "log1p": "std::log1p",
    "sqrt": "std::sqrt",
    "sin": "std::sin",
    "cos": "std::cos",
    "tanh": "std::tanh",
    "erf": "std::erf",
    "erfc": "std::erfc",
    "floor": "std::floor",
    "ceil": "std::ceil",
    "round": "std::rint",
    "pow": "std::pow",
    "min": "std::fmin",
    "max": "std::fmax",
    "copysign": "std::copysign",
    "atan2": "std::atan2",
    "isfinite": "std::isfinite",
}


def _cpp_type(dt: ScalarType) -> str:
    return _CPP_TYPES[dt]


def _cpp_const(c: Const) -> str:
    dt = c.dtype
    v = c.value
    if dt == "bool":
        return "true" if bool(v) else "false"
    if dt == "i32":
        return f"{int(v)}"
    if dt == "i64":
        return f"{int(v)}LL"
    if dt == "u32":
        return f"{int(v)}u"
    if dt == "u64":
        return f"{int(v)}ULL"
    fv = float(v) if isinstance(v, (int, float, Fraction)) else float(int(v))
    if not math.isfinite(fv):
        if math.isnan(fv):
            return f"std::numeric_limits<{_cpp_type(dt)}>::quiet_NaN()"
        sign = "-" if fv < 0 else ""
        return f"{sign}std::numeric_limits<{_cpp_type(dt)}>::infinity()"
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f" if dt == "f32" else s


def _emit_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        return _cpp_const(expr)
    if isinstance(expr, IntrinsicIdx):
        # Single-thread / host-loop lowering maps hardware indices cleanly.
        if expr.kind in ("block_dim", "grid_dim"):
            return f"static_cast<{_cpp_type(expr.dtype)}>(1)"
        return f"static_cast<{_cpp_type(expr.dtype)}>(0)"
    if isinstance(expr, UnaryOp):
        inner = _emit_expr(expr.operand)
        if expr.op == "neg":
            return f"(-({inner}))"
        if expr.op == "abs":
            return f"std::abs({inner})"
        if expr.op == "not":
            return f"(!({inner}))"
        if expr.op == "bit_not":
            return f"(~({inner}))"
        raise ValueError(f"unsupported UnaryOp: {expr.op!r}")
    if isinstance(expr, BinaryOp):
        return f"(({_emit_expr(expr.lhs)}) {expr.op} ({_emit_expr(expr.rhs)}))"
    if isinstance(expr, FmaOp):
        a, b, c = _emit_expr(expr.a), _emit_expr(expr.b), _emit_expr(expr.c)
        return f"std::fma({a}, {b}, {c})"
    if isinstance(expr, SelectOp):
        return (
            f"(({_emit_expr(expr.cond)}) ? "
            f"({_emit_expr(expr.true_val)}) : ({_emit_expr(expr.false_val)}))"
        )
    if isinstance(expr, CastOp):
        return f"static_cast<{_cpp_type(expr.dtype)}>({_emit_expr(expr.value)})"
    if isinstance(expr, MathCall):
        if expr.fn == "rsqrt":
            one = "1.0f" if expr.dtype == "f32" else "1.0"
            return f"({one} / std::sqrt({_emit_expr(expr.args[0])}))"
        fn = _CPP_MATH.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported C++ MathCall: {expr.fn!r}")
        args = ", ".join(_emit_expr(a) for a in expr.args)
        return f"{fn}({args})"
    if isinstance(expr, Load):
        return f"{expr.buf}[{_emit_expr(expr.index)}]"
    if isinstance(expr, VectorLoad):
        return f"{expr.buf}[{_emit_expr(expr.index)}]"
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _emit_stmts(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    *,
    enable_openmp: bool,
    in_parallel: bool = False,
) -> None:
    for st in stmts:
        if isinstance(st, Let):
            out.append(
                f"{indent}const {_cpp_type(st.dtype)} {st.name} = {_emit_expr(st.value)};"
            )
        elif isinstance(st, DeclVar):
            if st.init is None:
                out.append(f"{indent}{_cpp_type(st.dtype)} {st.name};")
            else:
                out.append(
                    f"{indent}{_cpp_type(st.dtype)} {st.name} = {_emit_expr(st.init)};"
                )
        elif isinstance(st, Assign):
            out.append(f"{indent}{st.name} {st.op} {_emit_expr(st.value)};")
        elif isinstance(st, Store):
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index)}] = {_emit_expr(st.value)};"
            )
        elif isinstance(st, AtomicAdd):
            if enable_openmp and in_parallel:
                out.append(f"{indent}#pragma omp atomic update")
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index)}] += {_emit_expr(st.value)};"
            )
        elif isinstance(st, ForLoop):
            vt = _cpp_type(st.var_dtype)
            is_par = st.parallel in ("parallel_omp", "grid_stride")
            if enable_openmp and is_par and not in_parallel:
                out.append(f"{indent}#ifdef _OPENMP")
                out.append(f"{indent}#pragma omp parallel for schedule(static)")
                out.append(f"{indent}#endif")
            out.append(
                f"{indent}for ({vt} {st.var} = {_emit_expr(st.start)}; "
                f"{st.var} < {_emit_expr(st.stop)}; "
                f"{st.var} += {_emit_expr(st.step)}) {{"
            )
            _emit_stmts(
                st.body,
                indent + "  ",
                out,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel or is_par,
            )
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(f"{indent}if ({_emit_expr(st.cond)}) {{")
            _emit_stmts(
                st.then_body,
                indent + "  ",
                out,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
            )
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(
                    st.else_body,
                    indent + "  ",
                    out,
                    enable_openmp=enable_openmp,
                    in_parallel=in_parallel,
                )
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(f"{indent}while ({_emit_expr(st.cond)}) {{")
            _emit_stmts(
                st.body,
                indent + "  ",
                out,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
            )
            out.append(f"{indent}}}")
        elif isinstance(st, Barrier):
            out.append(f"{indent}// barrier({st.kind}) is a no-op on scalar CPU host")
        elif isinstance(st, WarpReduce):
            out.append(f"{indent}{st.dst} = {st.src};")
        elif isinstance(st, AsyncCopy):
            out.append(
                f"{indent}{st.dst_shared}[{_emit_expr(st.dst_index)}] = "
                f"{st.src_global}[{_emit_expr(st.src_index)}];"
            )
        elif isinstance(st, Comment):
            out.append(f"{indent}// {st.text}")
        elif isinstance(st, RawStmt) and ("cpp" in st.targets or "cpu" in st.targets):
            for line in st.code.splitlines():
                out.append(f"{indent}{line}")


def _format_cpp_param(p: BufferParam | ScalarParam) -> str:
    if isinstance(p, BufferParam):
        const_q = "const " if p.readonly else ""
        restr = " __restrict__" if p.restrict else ""
        return f"{const_q}{_cpp_type(p.dtype)}*{restr} {p.name}"
    return f"{_cpp_type(p.dtype)} {p.name}"


def emit_cpp_kernel(
    kernel: KernelFunc,
    *,
    extern_c: bool = True,
    enable_openmp: bool = True,
) -> str:
    """Emit one ``KernelFunc`` as a portable C++17 host function."""
    out: list[str] = []
    if kernel.doc:
        out.append(f"// {kernel.doc}")
    linkage = 'extern "C" ' if extern_c else ""
    params_str = ", ".join(_format_cpp_param(p) for p in kernel.params)
    out.append(f"{linkage}void {kernel.name}({params_str}) {{")
    for sb in kernel.shared_buffers:
        out.append(
            f"  alignas({sb.align}) {_cpp_type(sb.dtype)} {sb.name}[{sb.num_elems}];"
        )
    _emit_stmts(kernel.body, "  ", out, enable_openmp=enable_openmp)
    out.append("}")
    return "\n".join(out) + "\n"


def emit_cpp_module(
    module: LowIrModule,
    *,
    standalone: bool = True,
    extern_c: bool = True,
    enable_openmp: bool = True,
) -> str:
    """Emit a full ``LowIrModule`` as standalone C++17 source."""
    parts: list[str] = []
    if standalone:
        parts.append(
            "// Auto-generated from generative_compiler.low_ir (CPU C++17 target)\n"
            "#include <cmath>\n"
            "#include <cstdint>\n"
            "#include <cstdlib>\n"
            "#include <limits>\n"
        )
    if module.helper_code:
        parts.append(module.helper_code.rstrip() + "\n")
    for k in module.kernels:
        parts.append(emit_cpp_kernel(k, extern_c=extern_c, enable_openmp=enable_openmp))
    return "\n".join(parts)
