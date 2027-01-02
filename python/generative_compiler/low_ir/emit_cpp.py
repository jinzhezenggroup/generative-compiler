"""CPU C++17 / OpenMP / WASM-compatible emitter for ``generative_compiler.low_ir``.

Translates the exact same :class:`~generative_compiler.low_ir.ir.KernelFunc`
and :class:`~generative_compiler.low_ir.ir.LowIrModule` trees into portable
host C++17 functions (zero CUDA headers) with optional OpenMP parallel loops
and ``extern "C"`` entry points.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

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
    kernel_is_spmd,
    stmt_has_sync,
)

_CPP_TYPES: dict[ScalarType, str] = {
    "f16": "float",
    "bf16": "float",
    "f32": "float",
    "f64": "double",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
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
    "asin": "std::asin",
    "acos": "std::acos",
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
    if dt == "u8":
        return f"static_cast<uint8_t>({int(v)}u)"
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


@dataclass(frozen=True)
class _SpmdEmitCtx:
    """Thread/CTA privatization context when lowering SPMD kernels to host C++17."""

    privatized: frozenset[str]
    uniform_eval: bool = False
    privatized_arrays: frozenset[str] = frozenset()


def _emit_expr(expr: Expr, spmd: _SpmdEmitCtx | None = None) -> str:
    if isinstance(expr, Var):
        if spmd is not None and expr.name in spmd.privatized:
            return (
                f"{expr.name}[0]" if spmd.uniform_eval else f"{expr.name}[_gc_spmd_tid]"
            )
        return expr.name
    if isinstance(expr, Const):
        return _cpp_const(expr)
    if isinstance(expr, IntrinsicIdx):
        ct = _cpp_type(expr.dtype)
        if spmd is not None:
            axes = ("x", "y", "z")
            ax = axes[expr.axis]
            if expr.kind == "block_id":
                return f"static_cast<{ct}>(_gc_spmd_b{ax})"
            if expr.kind == "block_dim":
                return f"static_cast<{ct}>(_gc_spmd_w{ax})"
            if expr.kind == "grid_dim":
                return f"static_cast<{ct}>(_gc_spmd_g{ax})"
            if spmd.uniform_eval:
                if expr.kind == "global_id":
                    return f"static_cast<{ct}>(_gc_spmd_b{ax} * _gc_spmd_w{ax})"
                return f"static_cast<{ct}>(0)"
            if expr.kind == "thread_id":
                return f"static_cast<{ct}>(_gc_spmd_t{ax})"
            if expr.kind == "lane_id":
                return f"static_cast<{ct}>(_gc_spmd_tx & 31)"
            if expr.kind == "warp_id":
                return f"static_cast<{ct}>(_gc_spmd_tx >> 5)"
            # global_id
            return (
                f"static_cast<{ct}>(_gc_spmd_b{ax} * _gc_spmd_w{ax} + _gc_spmd_t{ax})"
            )
        # Single-thread / host-loop lowering maps hardware indices cleanly.
        if expr.kind in ("block_dim", "grid_dim"):
            return f"static_cast<{ct}>(1)"
        return f"static_cast<{ct}>(0)"
    if isinstance(expr, UnaryOp):
        inner = _emit_expr(expr.operand, spmd)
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
        return (
            f"(({_emit_expr(expr.lhs, spmd)}) {expr.op} ({_emit_expr(expr.rhs, spmd)}))"
        )
    if isinstance(expr, FmaOp):
        a = _emit_expr(expr.a, spmd)
        b = _emit_expr(expr.b, spmd)
        c = _emit_expr(expr.c, spmd)
        return f"std::fma({a}, {b}, {c})"
    if isinstance(expr, SelectOp):
        return (
            f"(({_emit_expr(expr.cond, spmd)}) ? "
            f"({_emit_expr(expr.true_val, spmd)}) : ({_emit_expr(expr.false_val, spmd)}))"
        )
    if isinstance(expr, CastOp):
        return f"static_cast<{_cpp_type(expr.dtype)}>({_emit_expr(expr.value, spmd)})"
    if isinstance(expr, BitCastOp):
        dt = _cpp_type(expr.dtype)
        inner = _emit_expr(expr.value, spmd)
        return f"([&]() {{ {dt} _bc; auto _src = ({inner}); static_assert(sizeof(_bc) == sizeof(_src)); std::memcpy(&_bc, &_src, sizeof(_bc)); return _bc; }}())"
    if isinstance(expr, IsNull):
        return f"({expr.buf} == nullptr)"
    if isinstance(expr, MathCall):
        if expr.fn == "popc":
            a0 = _emit_expr(expr.args[0], spmd)
            return (
                f"static_cast<int32_t>(__builtin_popcount(static_cast<uint32_t>({a0})))"
            )
        if expr.fn == "clz":
            a0 = _emit_expr(expr.args[0], spmd)
            return (
                f"((static_cast<uint32_t>({a0}) == 0u) ? 32 : "
                f"static_cast<int32_t>(__builtin_clz(static_cast<uint32_t>({a0}))))"
            )
        if expr.fn == "ffs":
            a0 = _emit_expr(expr.args[0], spmd)
            return f"static_cast<int32_t>(__builtin_ffs(static_cast<int32_t>({a0})))"
        if expr.fn == "rsqrt":
            one = "1.0f" if expr.dtype == "f32" else "1.0"
            return f"({one} / std::sqrt({_emit_expr(expr.args[0], spmd)}))"
        if expr.fn in ("min", "max") and not is_float_type(expr.dtype):
            a0, a1 = _emit_expr(expr.args[0], spmd), _emit_expr(expr.args[1], spmd)
            cmp_op = "<" if expr.fn == "min" else ">"
            return f"((({a0}) {cmp_op} ({a1})) ? ({a0}) : ({a1}))"
        fn = _CPP_MATH.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported C++ MathCall: {expr.fn!r}")
        args = ", ".join(_emit_expr(a, spmd) for a in expr.args)
        return f"{fn}({args})"
    if isinstance(expr, (Load, VectorLoad)):
        idx_s = _emit_expr(expr.index, spmd)
        if spmd is not None and expr.buf in spmd.privatized_arrays:
            tid_s = "0" if spmd.uniform_eval else "_gc_spmd_tid"
            return f"{expr.buf}[{tid_s}][{idx_s}]"
        return f"{expr.buf}[{idx_s}]"
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _emit_stmts(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    *,
    enable_openmp: bool,
    in_parallel: bool = False,
    spmd: _SpmdEmitCtx | None = None,
    direct_privatized: frozenset[str] = frozenset(),
    direct_privatized_arrays: frozenset[str] = frozenset(),
) -> None:
    cur_spmd = spmd
    for st in stmts:
        if isinstance(st, Let):
            val_s = _emit_expr(st.value, cur_spmd)
            if cur_spmd is not None and st.name in direct_privatized:
                out.append(f"{indent}{st.name}[_gc_spmd_tid] = {val_s};")
            else:
                if cur_spmd is not None and st.name in cur_spmd.privatized:
                    cur_spmd = _SpmdEmitCtx(
                        cur_spmd.privatized - {st.name},
                        cur_spmd.uniform_eval,
                        cur_spmd.privatized_arrays,
                    )
                out.append(f"{indent}const {_cpp_type(st.dtype)} {st.name} = {val_s};")
        elif isinstance(st, DeclVar):
            if cur_spmd is not None and st.name in direct_privatized:
                if st.init is not None:
                    out.append(
                        f"{indent}{st.name}[_gc_spmd_tid] = {_emit_expr(st.init, cur_spmd)};"
                    )
            else:
                if cur_spmd is not None and st.name in cur_spmd.privatized:
                    cur_spmd = _SpmdEmitCtx(
                        cur_spmd.privatized - {st.name},
                        cur_spmd.uniform_eval,
                        cur_spmd.privatized_arrays,
                    )
                if st.init is None:
                    out.append(f"{indent}{_cpp_type(st.dtype)} {st.name};")
                else:
                    out.append(
                        f"{indent}{_cpp_type(st.dtype)} {st.name} = {_emit_expr(st.init, cur_spmd)};"
                    )
        elif isinstance(st, DeclArray):
            ct = _cpp_type(st.dtype)
            if cur_spmd is not None and st.name in direct_privatized_arrays:
                if st.init is not None:
                    init_e = f"_da_init_{st.name}"
                    out.append(
                        f"{indent}const {ct} {init_e} = {_emit_expr(st.init, cur_spmd)};"
                    )
                    out.append(
                        f"{indent}for (int _da_i = 0; _da_i < {st.num_elems}; ++_da_i) "
                        f"{{ {st.name}[_gc_spmd_tid][_da_i] = {init_e}; }}"
                    )
            else:
                if cur_spmd is not None and st.name in cur_spmd.privatized_arrays:
                    cur_spmd = _SpmdEmitCtx(
                        cur_spmd.privatized,
                        cur_spmd.uniform_eval,
                        cur_spmd.privatized_arrays - {st.name},
                    )
                out.append(f"{indent}{ct} {st.name}[{st.num_elems}];")
                if st.init is not None:
                    init_e = f"_da_init_{st.name}"
                    out.append(
                        f"{indent}const {ct} {init_e} = {_emit_expr(st.init, cur_spmd)};"
                    )
                    out.append(
                        f"{indent}for (int _da_i = 0; _da_i < {st.num_elems}; ++_da_i) "
                        f"{{ {st.name}[_da_i] = {init_e}; }}"
                    )
        elif isinstance(st, Assign):
            lhs_nm = (
                f"{st.name}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.name in cur_spmd.privatized)
                else st.name
            )
            out.append(f"{indent}{lhs_nm} {st.op} {_emit_expr(st.value, cur_spmd)};")
        elif isinstance(st, Store):
            buf_ref = (
                f"{st.buf}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.buf in cur_spmd.privatized_arrays)
                else st.buf
            )
            out.append(
                f"{indent}{buf_ref}[{_emit_expr(st.index, cur_spmd)}] = {_emit_expr(st.value, cur_spmd)};"
            )
        elif isinstance(st, VectorLoadUnpack):
            buf_ref = (
                f"{st.buf}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.buf in cur_spmd.privatized_arrays)
                else st.buf
            )
            idx_s = _emit_expr(st.index, cur_spmd)
            cty = _cpp_type(st.dtype)
            for lane_i, nm in enumerate(st.dst_names):
                lane_e = (
                    f"{buf_ref}[({idx_s}) + {lane_i}]"
                    if lane_i
                    else f"{buf_ref}[{idx_s}]"
                )
                if cur_spmd is not None and nm in direct_privatized:
                    out.append(f"{indent}{nm}[_gc_spmd_tid] = {lane_e};")
                else:
                    if cur_spmd is not None and nm in cur_spmd.privatized:
                        cur_spmd = _SpmdEmitCtx(
                            cur_spmd.privatized - {nm},
                            cur_spmd.uniform_eval,
                            cur_spmd.privatized_arrays,
                        )
                    out.append(f"{indent}const {cty} {nm} = {lane_e};")
        elif isinstance(st, VectorStore):
            buf_ref = (
                f"{st.buf}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.buf in cur_spmd.privatized_arrays)
                else st.buf
            )
            idx_e = _emit_expr(st.index, cur_spmd)
            for k, v in enumerate(st.values):
                k_idx = idx_e if k == 0 else f"({idx_e}) + {k}"
                out.append(f"{indent}{buf_ref}[{k_idx}] = {_emit_expr(v, cur_spmd)};")
        elif isinstance(st, AtomicAdd):
            if enable_openmp and in_parallel:
                out.append(f"{indent}#ifdef _OPENMP")
                out.append(f"{indent}#pragma omp atomic update")
                out.append(f"{indent}#endif")
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index, cur_spmd)}] += {_emit_expr(st.value, cur_spmd)};"
            )
        elif isinstance(st, AtomicOp):
            idx_e = _emit_expr(st.index, cur_spmd)
            val_e = _emit_expr(st.value, cur_spmd)
            dst_nm = (
                f"{st.dst}[_gc_spmd_tid]"
                if (
                    st.dst is not None
                    and cur_spmd is not None
                    and st.dst in cur_spmd.privatized
                )
                else st.dst
            )
            if dst_nm is not None:
                out.append(f"{indent}{dst_nm} = {st.buf}[{idx_e}];")
            if st.op == "add":
                out.append(f"{indent}{st.buf}[{idx_e}] += {val_e};")
            elif st.op == "or":
                out.append(f"{indent}{st.buf}[{idx_e}] |= {val_e};")
            elif st.op == "and":
                out.append(f"{indent}{st.buf}[{idx_e}] &= {val_e};")
            elif st.op == "exch":
                out.append(f"{indent}{st.buf}[{idx_e}] = {val_e};")
            elif st.op == "cas":
                assert st.compare is not None
                cmp_e = _emit_expr(st.compare, cur_spmd)
                out.append(
                    f"{indent}if ({st.buf}[{idx_e}] == ({cmp_e})) {st.buf}[{idx_e}] = ({val_e});"
                )
            elif st.op == "max":
                out.append(
                    f"{indent}if (({val_e}) > {st.buf}[{idx_e}]) {st.buf}[{idx_e}] = ({val_e});"
                )
            elif st.op == "min":
                out.append(
                    f"{indent}if (({val_e}) < {st.buf}[{idx_e}]) {st.buf}[{idx_e}] = ({val_e});"
                )
        elif isinstance(st, WarpBallot):
            dst_nm = (
                f"{st.dst}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.dst in cur_spmd.privatized)
                else st.dst
            )
            out.append(
                f"{indent}{dst_nm} = ({_emit_expr(st.pred, cur_spmd)}) ? 1u : 0u;"
            )
        elif isinstance(st, WarpShuffle):
            dst_nm = (
                f"{st.dst}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.dst in cur_spmd.privatized)
                else st.dst
            )
            out.append(f"{indent}{dst_nm} = {_emit_expr(st.src, cur_spmd)};")
        elif isinstance(st, WarpVote):
            dst_nm = (
                f"{st.dst}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.dst in cur_spmd.privatized)
                else st.dst
            )
            out.append(
                f"{indent}{dst_nm} = static_cast<bool>({_emit_expr(st.pred, cur_spmd)});"
            )
        elif isinstance(st, WarpScan):
            dst_nm = (
                f"{st.dst}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.dst in cur_spmd.privatized)
                else st.dst
            )
            src_nm = (
                f"{st.src}[_gc_spmd_tid]"
                if (cur_spmd is not None and st.src in cur_spmd.privatized)
                else st.src
            )
            if st.op == "exclusive_sum":
                out.append(f"{indent}{dst_nm} = static_cast<{_cpp_type(st.dtype)}>(0);")
            else:
                out.append(f"{indent}{dst_nm} = {src_nm};")
        elif isinstance(st, BreakStmt):
            out.append(f"{indent}break;")
        elif isinstance(st, ReturnStmt):
            out.append(f"{indent}return;")
        elif isinstance(st, ForLoop):
            vt = _cpp_type(st.var_dtype)
            is_par = cur_spmd is None and st.parallel in ("parallel_omp", "grid_stride")
            if enable_openmp and is_par and not in_parallel:
                out.append(f"{indent}#ifdef _OPENMP")
                out.append(f"{indent}#pragma omp parallel for schedule(static)")
                out.append(f"{indent}#endif")
            out.append(
                f"{indent}for ({vt} {st.var} = {_emit_expr(st.start, cur_spmd)}; "
                f"{st.var} < {_emit_expr(st.stop, cur_spmd)}; "
                f"{st.var} += {_emit_expr(st.step, cur_spmd)}) {{"
            )
            loop_spmd = (
                _SpmdEmitCtx(
                    cur_spmd.privatized - {st.var},
                    cur_spmd.uniform_eval,
                    cur_spmd.privatized_arrays,
                )
                if cur_spmd is not None
                else None
            )
            _emit_stmts(
                st.body,
                indent + "  ",
                out,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel or is_par,
                spmd=loop_spmd,
            )
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            cond_e = _emit_expr(st.cond, cur_spmd)
            if (
                isinstance(st.cond, BinaryOp)
                and cond_e.startswith("(")
                and cond_e.endswith(")")
            ):
                cond_e = cond_e[1:-1]
            out.append(f"{indent}if ({cond_e}) {{")
            _emit_stmts(
                st.then_body,
                indent + "  ",
                out,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
                spmd=cur_spmd,
            )
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(
                    st.else_body,
                    indent + "  ",
                    out,
                    enable_openmp=enable_openmp,
                    in_parallel=in_parallel,
                    spmd=cur_spmd,
                )
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            cond_e = _emit_expr(st.cond, cur_spmd)
            if (
                isinstance(st.cond, BinaryOp)
                and cond_e.startswith("(")
                and cond_e.endswith(")")
            ):
                cond_e = cond_e[1:-1]
            out.append(f"{indent}while ({cond_e}) {{")
            _emit_stmts(
                st.body,
                indent + "  ",
                out,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
                spmd=cur_spmd,
            )
            out.append(f"{indent}}}")
        elif isinstance(st, Barrier):
            out.append(f"{indent}// barrier({st.kind}) is a no-op on scalar CPU host")
        elif isinstance(st, WarpReduce):
            out.append(f"{indent}{st.dst} = {st.src};")
        elif isinstance(st, AsyncCopy):
            out.append(
                f"{indent}{st.dst_shared}[{_emit_expr(st.dst_index, cur_spmd)}] = "
                f"{st.src_global}[{_emit_expr(st.src_index, cur_spmd)}];"
            )
        elif isinstance(st, Comment):
            out.append(f"{indent}// {st.text}")
        elif isinstance(st, RawStmt) and ("cpp" in st.targets or "cpu" in st.targets):
            for line in st.code.splitlines():
                out.append(f"{indent}{line}")


def _stmts_contain_return(stmts: typing.Sequence[Stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ReturnStmt):
            return True
        if isinstance(st, ForLoop) and _stmts_contain_return(st.body):
            return True
        if isinstance(st, IfStmt) and (
            _stmts_contain_return(st.then_body) or _stmts_contain_return(st.else_body)
        ):
            return True
        if isinstance(st, WhileLoop) and _stmts_contain_return(st.body):
            return True
    return False


def _emit_spmd_phase(
    phase_stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    *,
    privatized: frozenset[str],
    direct_privatized: frozenset[str],
    privatized_arrays: frozenset[str] = frozenset(),
    direct_privatized_arrays: frozenset[str] = frozenset(),
    enable_openmp: bool,
    in_parallel: bool,
) -> None:
    """Emit a barrier-free SPMD phase as a loop over all simulated CTA threads."""
    if not phase_stmts:
        return
    has_ret = _stmts_contain_return(phase_stmts)
    out.append(
        f"{indent}for (int _gc_spmd_tid = 0; _gc_spmd_tid < _gc_spmd_nt; ++_gc_spmd_tid) {{"
    )
    out.append(f"{indent}  const int _gc_spmd_tx = _gc_spmd_tid % _gc_spmd_wx;")
    out.append(
        f"{indent}  const int _gc_spmd_ty = (_gc_spmd_tid / _gc_spmd_wx) % _gc_spmd_wy;"
    )
    out.append(
        f"{indent}  const int _gc_spmd_tz = _gc_spmd_tid / (_gc_spmd_wx * _gc_spmd_wy);"
    )
    out.append(f"{indent}  (void)_gc_spmd_tx; (void)_gc_spmd_ty; (void)_gc_spmd_tz;")
    body_indent = indent + "    " if has_ret else indent + "  "
    if has_ret:
        out.append(f"{indent}  [&]() {{")
    _emit_stmts(
        phase_stmts,
        body_indent,
        out,
        enable_openmp=enable_openmp,
        in_parallel=in_parallel,
        spmd=_SpmdEmitCtx(
            privatized=privatized,
            uniform_eval=False,
            privatized_arrays=privatized_arrays,
        ),
        direct_privatized=direct_privatized,
        direct_privatized_arrays=direct_privatized_arrays,
    )
    if has_ret:
        out.append(f"{indent}  }}();")
    out.append(f"{indent}}}")


def _emit_spmd_block(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    *,
    outer_privatized: frozenset[str],
    outer_privatized_arrays: frozenset[str] = frozenset(),
    enable_openmp: bool,
    in_parallel: bool,
) -> None:
    """Emit an SPMD statement block using barrier-driven phase splitting."""
    has_sync = any(stmt_has_sync(s) for s in stmts)
    if not has_sync:
        _emit_spmd_phase(
            stmts,
            indent,
            out,
            privatized=outer_privatized,
            direct_privatized=frozenset(),
            privatized_arrays=outer_privatized_arrays,
            direct_privatized_arrays=frozenset(),
            enable_openmp=enable_openmp,
            in_parallel=in_parallel,
        )
        return

    # Privatize direct Let/DeclVar/DeclArray bindings in this block so values survive barriers.
    direct_priv: set[str] = set()
    direct_priv_arr: set[str] = set()
    for st in stmts:
        if isinstance(st, (Let, DeclVar)):
            out.append(f"{indent}{_cpp_type(st.dtype)} {st.name}[_gc_spmd_nt];")
            direct_priv.add(st.name)
        elif isinstance(st, DeclArray):
            out.append(
                f"{indent}{_cpp_type(st.dtype)} {st.name}[_gc_spmd_nt][{st.num_elems}];"
            )
            direct_priv_arr.add(st.name)

    block_priv = outer_privatized | frozenset(direct_priv)
    block_priv_arr = outer_privatized_arrays | frozenset(direct_priv_arr)
    direct_priv_f = frozenset(direct_priv)
    direct_priv_arr_f = frozenset(direct_priv_arr)
    uniform_ctx = _SpmdEmitCtx(
        privatized=block_priv,
        uniform_eval=True,
        privatized_arrays=block_priv_arr,
    )

    pending: list[Stmt] = []
    for st in stmts:
        if not stmt_has_sync(st):
            pending.append(st)
            continue
        _emit_spmd_phase(
            pending,
            indent,
            out,
            privatized=block_priv,
            direct_privatized=direct_priv_f,
            privatized_arrays=block_priv_arr,
            direct_privatized_arrays=direct_priv_arr_f,
            enable_openmp=enable_openmp,
            in_parallel=in_parallel,
        )
        pending = []

        if isinstance(st, Barrier):
            out.append(f"{indent}// barrier({st.kind})")
        elif isinstance(st, WarpReduce):
            ct = _cpp_type(st.dtype)
            src_arr = st.src in block_priv
            dst_arr = st.dst in block_priv
            out.append(f"{indent}{{")
            out.append(
                f"{indent}  for (int _gc_w0 = 0; _gc_w0 < _gc_spmd_nt; _gc_w0 += {st.width}) {{"
            )
            out.append(f"{indent}    {ct} _gc_w_buf[{st.width}];")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            src_e = f"{st.src}[_gc_w0 + _gc_ln]" if src_arr else st.src
            out.append(f"{indent}      _gc_w_buf[_gc_ln] = {src_e};")
            out.append(f"{indent}    }}")
            out.append(
                f"{indent}    for (int _gc_w_off = {st.width // 2}; _gc_w_off > 0; _gc_w_off >>= 1) {{"
            )
            out.append(f"{indent}      {ct} _gc_w_next[{st.width}];")
            out.append(
                f"{indent}      for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            out.append(f"{indent}        _gc_w_next[_gc_ln] = _gc_w_buf[_gc_ln];")
            out.append(
                f"{indent}        if (_gc_ln + _gc_w_off < {st.width} && (_gc_w0 + _gc_ln + _gc_w_off) < _gc_spmd_nt) {{"
            )
            if st.op == "sum":
                out.append(
                    f"{indent}          _gc_w_next[_gc_ln] += _gc_w_buf[_gc_ln + _gc_w_off];"
                )
            elif st.op == "max":
                if st.dtype in ("f32", "f64"):
                    out.append(
                        f"{indent}          _gc_w_next[_gc_ln] = std::fmax(_gc_w_buf[_gc_ln], _gc_w_buf[_gc_ln + _gc_w_off]);"
                    )
                else:
                    out.append(
                        f"{indent}          _gc_w_next[_gc_ln] = (_gc_w_buf[_gc_ln] > _gc_w_buf[_gc_ln + _gc_w_off]) ? _gc_w_buf[_gc_ln] : _gc_w_buf[_gc_ln + _gc_w_off];"
                    )
            elif st.op == "min":
                if st.dtype in ("f32", "f64"):
                    out.append(
                        f"{indent}          _gc_w_next[_gc_ln] = std::fmin(_gc_w_buf[_gc_ln], _gc_w_buf[_gc_ln + _gc_w_off]);"
                    )
                else:
                    out.append(
                        f"{indent}          _gc_w_next[_gc_ln] = (_gc_w_buf[_gc_ln] < _gc_w_buf[_gc_ln + _gc_w_off]) ? _gc_w_buf[_gc_ln] : _gc_w_buf[_gc_ln + _gc_w_off];"
                    )
            out.append(f"{indent}        }}")
            out.append(f"{indent}      }}")
            out.append(
                f"{indent}      for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            out.append(f"{indent}        _gc_w_buf[_gc_ln] = _gc_w_next[_gc_ln];")
            out.append(f"{indent}      }}")
            out.append(f"{indent}    }}")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            if dst_arr:
                out.append(
                    f"{indent}      {st.dst}[_gc_w0 + _gc_ln] = _gc_w_buf[_gc_ln];"
                )
            else:
                out.append(
                    f"{indent}      if (_gc_w0 + _gc_ln == 0) {st.dst} = _gc_w_buf[_gc_ln];"
                )
            out.append(f"{indent}    }}")
            out.append(f"{indent}  }}")
            out.append(f"{indent}}}")
        elif isinstance(st, WarpBallot):
            lane_ctx = _SpmdEmitCtx(
                privatized=block_priv,
                uniform_eval=False,
                privatized_arrays=block_priv_arr,
            )
            dst_arr = st.dst in block_priv
            out.append(f"{indent}{{")
            out.append(
                f"{indent}  for (int _gc_w0 = 0; _gc_w0 < _gc_spmd_nt; _gc_w0 += {st.width}) {{"
            )
            out.append(f"{indent}    uint32_t _gc_bm = 0u;")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            out.append(f"{indent}      const int _gc_spmd_tid = _gc_w0 + _gc_ln;")
            out.append(
                f"{indent}      const int _gc_spmd_tx = _gc_spmd_tid % _gc_spmd_wx;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_ty = (_gc_spmd_tid / _gc_spmd_wx) % _gc_spmd_wy;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_tz = _gc_spmd_tid / (_gc_spmd_wx * _gc_spmd_wy);"
            )
            out.append(
                f"{indent}      (void)_gc_spmd_tx; (void)_gc_spmd_ty; (void)_gc_spmd_tz;"
            )
            out.append(
                f"{indent}      if ({_emit_expr(st.pred, lane_ctx)}) _gc_bm |= (1u << (_gc_spmd_tid & 31));"
            )
            out.append(f"{indent}    }}")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            if dst_arr:
                out.append(f"{indent}      {st.dst}[_gc_w0 + _gc_ln] = _gc_bm;")
            else:
                out.append(
                    f"{indent}      if (_gc_w0 + _gc_ln == 0) {st.dst} = _gc_bm;"
                )
            out.append(f"{indent}    }}")
            out.append(f"{indent}  }}")
            out.append(f"{indent}}}")
        elif isinstance(st, WarpVote):
            lane_ctx = _SpmdEmitCtx(
                privatized=block_priv,
                uniform_eval=False,
                privatized_arrays=block_priv_arr,
            )
            dst_arr = st.dst in block_priv
            init_v = "false" if st.op == "any" else "true"
            out.append(f"{indent}{{")
            out.append(
                f"{indent}  for (int _gc_w0 = 0; _gc_w0 < _gc_spmd_nt; _gc_w0 += {st.width}) {{"
            )
            out.append(f"{indent}    bool _gc_vr = {init_v};")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            out.append(f"{indent}      const int _gc_spmd_tid = _gc_w0 + _gc_ln;")
            out.append(
                f"{indent}      const int _gc_spmd_tx = _gc_spmd_tid % _gc_spmd_wx;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_ty = (_gc_spmd_tid / _gc_spmd_wx) % _gc_spmd_wy;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_tz = _gc_spmd_tid / (_gc_spmd_wx * _gc_spmd_wy);"
            )
            out.append(
                f"{indent}      (void)_gc_spmd_tx; (void)_gc_spmd_ty; (void)_gc_spmd_tz;"
            )
            comb = "||" if st.op == "any" else "&&"
            out.append(
                f"{indent}      _gc_vr = _gc_vr {comb} static_cast<bool>({_emit_expr(st.pred, lane_ctx)});"
            )
            out.append(f"{indent}    }}")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            if dst_arr:
                out.append(f"{indent}      {st.dst}[_gc_w0 + _gc_ln] = _gc_vr;")
            else:
                out.append(
                    f"{indent}      if (_gc_w0 + _gc_ln == 0) {st.dst} = _gc_vr;"
                )
            out.append(f"{indent}    }}")
            out.append(f"{indent}  }}")
            out.append(f"{indent}}}")
        elif isinstance(st, WarpShuffle):
            lane_ctx = _SpmdEmitCtx(
                privatized=block_priv,
                uniform_eval=False,
                privatized_arrays=block_priv_arr,
            )
            ct = _cpp_type(st.dtype)
            dst_arr = st.dst in block_priv
            out.append(f"{indent}{{")
            out.append(
                f"{indent}  for (int _gc_w0 = 0; _gc_w0 < _gc_spmd_nt; _gc_w0 += {st.width}) {{"
            )
            out.append(f"{indent}    {ct} _gc_sbuf[{st.width}];")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            out.append(f"{indent}      const int _gc_spmd_tid = _gc_w0 + _gc_ln;")
            out.append(
                f"{indent}      const int _gc_spmd_tx = _gc_spmd_tid % _gc_spmd_wx;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_ty = (_gc_spmd_tid / _gc_spmd_wx) % _gc_spmd_wy;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_tz = _gc_spmd_tid / (_gc_spmd_wx * _gc_spmd_wy);"
            )
            out.append(
                f"{indent}      (void)_gc_spmd_tx; (void)_gc_spmd_ty; (void)_gc_spmd_tz;"
            )
            out.append(
                f"{indent}      _gc_sbuf[_gc_ln] = {_emit_expr(st.src, lane_ctx)};"
            )
            out.append(f"{indent}    }}")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            out.append(f"{indent}      const int _gc_spmd_tid = _gc_w0 + _gc_ln;")
            out.append(
                f"{indent}      const int _gc_spmd_tx = _gc_spmd_tid % _gc_spmd_wx;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_ty = (_gc_spmd_tid / _gc_spmd_wx) % _gc_spmd_wy;"
            )
            out.append(
                f"{indent}      const int _gc_spmd_tz = _gc_spmd_tid / (_gc_spmd_wx * _gc_spmd_wy);"
            )
            out.append(
                f"{indent}      (void)_gc_spmd_tx; (void)_gc_spmd_ty; (void)_gc_spmd_tz;"
            )
            out.append(
                f"{indent}      const int _gc_arg = static_cast<int>({_emit_expr(st.lane_or_mask, lane_ctx)});"
            )
            if st.op == "idx":
                src_ln = f"(_gc_arg & ({st.width} - 1))"
            elif st.op == "down":
                src_ln = (
                    f"((_gc_ln + _gc_arg < {st.width}) ? (_gc_ln + _gc_arg) : _gc_ln)"
                )
            elif st.op == "up":
                src_ln = "((_gc_ln >= _gc_arg) ? (_gc_ln - _gc_arg) : _gc_ln)"
            else:
                src_ln = f"((_gc_ln ^ _gc_arg) & ({st.width} - 1))"
            out.append(f"{indent}      const int _gc_sl = {src_ln};")
            if dst_arr:
                out.append(f"{indent}      {st.dst}[_gc_spmd_tid] = _gc_sbuf[_gc_sl];")
            else:
                out.append(
                    f"{indent}      if (_gc_spmd_tid == 0) {st.dst} = _gc_sbuf[_gc_sl];"
                )
            out.append(f"{indent}    }}")
            out.append(f"{indent}  }}")
            out.append(f"{indent}}}")
        elif isinstance(st, WarpScan):
            ct = _cpp_type(st.dtype)
            src_arr = st.src in block_priv
            dst_arr = st.dst in block_priv
            out.append(f"{indent}{{")
            out.append(
                f"{indent}  for (int _gc_w0 = 0; _gc_w0 < _gc_spmd_nt; _gc_w0 += {st.width}) {{"
            )
            out.append(f"{indent}    {ct} _gc_acc = static_cast<{ct}>(0);")
            out.append(
                f"{indent}    for (int _gc_ln = 0; _gc_ln < {st.width} && (_gc_w0 + _gc_ln) < _gc_spmd_nt; ++_gc_ln) {{"
            )
            src_e = f"{st.src}[_gc_w0 + _gc_ln]" if src_arr else st.src
            out.append(f"{indent}      const {ct} _gc_cur = {src_e};")
            if st.op == "exclusive_sum":
                if dst_arr:
                    out.append(f"{indent}      {st.dst}[_gc_w0 + _gc_ln] = _gc_acc;")
                else:
                    out.append(
                        f"{indent}      if (_gc_w0 + _gc_ln == 0) {st.dst} = _gc_acc;"
                    )
                out.append(f"{indent}      _gc_acc += _gc_cur;")
            else:
                out.append(f"{indent}      _gc_acc += _gc_cur;")
                if dst_arr:
                    out.append(f"{indent}      {st.dst}[_gc_w0 + _gc_ln] = _gc_acc;")
                else:
                    out.append(
                        f"{indent}      if (_gc_w0 + _gc_ln == 0) {st.dst} = _gc_acc;"
                    )
            out.append(f"{indent}    }}")
            out.append(f"{indent}  }}")
            out.append(f"{indent}}}")
        elif isinstance(st, ForLoop):
            vt = _cpp_type(st.var_dtype)
            out.append(
                f"{indent}for ({vt} {st.var} = {_emit_expr(st.start, uniform_ctx)}; "
                f"{st.var} < {_emit_expr(st.stop, uniform_ctx)}; "
                f"{st.var} += {_emit_expr(st.step, uniform_ctx)}) {{"
            )
            _emit_spmd_block(
                st.body,
                indent + "  ",
                out,
                outer_privatized=block_priv - {st.var},
                outer_privatized_arrays=block_priv_arr,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
            )
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(f"{indent}if ({_emit_expr(st.cond, uniform_ctx)}) {{")
            _emit_spmd_block(
                st.then_body,
                indent + "  ",
                out,
                outer_privatized=block_priv,
                outer_privatized_arrays=block_priv_arr,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
            )
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_spmd_block(
                    st.else_body,
                    indent + "  ",
                    out,
                    outer_privatized=block_priv,
                    outer_privatized_arrays=block_priv_arr,
                    enable_openmp=enable_openmp,
                    in_parallel=in_parallel,
                )
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(f"{indent}while ({_emit_expr(st.cond, uniform_ctx)}) {{")
            _emit_spmd_block(
                st.body,
                indent + "  ",
                out,
                outer_privatized=block_priv,
                outer_privatized_arrays=block_priv_arr,
                enable_openmp=enable_openmp,
                in_parallel=in_parallel,
            )
            out.append(f"{indent}}}")

    _emit_spmd_phase(
        pending,
        indent,
        out,
        privatized=block_priv,
        direct_privatized=direct_priv_f,
        privatized_arrays=block_priv_arr,
        direct_privatized_arrays=direct_priv_arr_f,
        enable_openmp=enable_openmp,
        in_parallel=in_parallel,
    )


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
    if kernel_is_spmd(kernel):
        wx, wy, wz = kernel.workgroup_size
        nt = wx * wy * wz
        out.append(
            f"  constexpr int _gc_spmd_wx = {wx}, _gc_spmd_wy = {wy}, "
            f"_gc_spmd_wz = {wz}, _gc_spmd_nt = {nt};"
        )
        out.append(
            "  (void)_gc_spmd_wx; (void)_gc_spmd_wy; (void)_gc_spmd_wz; (void)_gc_spmd_nt;"
        )
        if kernel.grid_dims is not None:
            gx_e, gy_e, gz_e = (_emit_expr(d) for d in kernel.grid_dims)
            out.append(f"  const int64_t _gc_spmd_gx = static_cast<int64_t>({gx_e});")
            out.append(f"  const int64_t _gc_spmd_gy = static_cast<int64_t>({gy_e});")
            out.append(f"  const int64_t _gc_spmd_gz = static_cast<int64_t>({gz_e});")
        else:
            out.append(
                "  const int64_t _gc_spmd_gx = 1LL, _gc_spmd_gy = 1LL, _gc_spmd_gz = 1LL;"
            )
        out.append(
            "  if (_gc_spmd_gx <= 0 || _gc_spmd_gy <= 0 || _gc_spmd_gz <= 0) return;"
        )
        out.append(
            "  const int64_t _gc_spmd_total_ctas = _gc_spmd_gx * _gc_spmd_gy * _gc_spmd_gz;"
        )
        if enable_openmp:
            out.append("  #ifdef _OPENMP")
            out.append("  #pragma omp parallel for schedule(static)")
            out.append("  #endif")
        out.append(
            "  for (int64_t _gc_spmd_cta = 0LL; _gc_spmd_cta < _gc_spmd_total_ctas; ++_gc_spmd_cta) {"
        )
        out.append("    const int64_t _gc_spmd_bx = _gc_spmd_cta % _gc_spmd_gx;")
        out.append(
            "    const int64_t _gc_spmd_by = (_gc_spmd_cta / _gc_spmd_gx) % _gc_spmd_gy;"
        )
        out.append(
            "    const int64_t _gc_spmd_bz = _gc_spmd_cta / (_gc_spmd_gx * _gc_spmd_gy);"
        )
        out.append("    (void)_gc_spmd_bx; (void)_gc_spmd_by; (void)_gc_spmd_bz;")
        for sb in kernel.shared_buffers:
            out.append(
                f"    alignas({sb.align}) {_cpp_type(sb.dtype)} {sb.name}[{sb.num_elems}];"
            )
        _emit_spmd_block(
            kernel.body,
            "    ",
            out,
            outer_privatized=frozenset(),
            enable_openmp=enable_openmp,
            in_parallel=enable_openmp,
        )
        out.append("  }")
    else:
        for sb in kernel.shared_buffers:
            sz = max(1, sb.num_elems)
            out.append(f"  alignas({sb.align}) {_cpp_type(sb.dtype)} {sb.name}[{sz}];")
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
            "#include <cstring>\n"
            "#include <limits>\n"
        )
    if module.helper_code:
        parts.append(module.helper_code.rstrip() + "\n")
    for k in module.kernels:
        parts.append(emit_cpp_kernel(k, extern_c=extern_c, enable_openmp=enable_openmp))
    return "\n".join(parts)
