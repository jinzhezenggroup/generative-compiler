"""WebGPU WGSL compute shader emitter for ``generative_compiler.low_ir``.

Translates the exact same :class:`~generative_compiler.low_ir.ir.KernelFunc`
trees into valid WGSL compute shaders with ``@group(0) @binding(k)`` storage
buffers, uniform scalar parameter structs, ``var<workgroup>`` shared memory,
and ``@compute @workgroup_size(...)`` entry points.
"""

from __future__ import annotations

import math
import typing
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
)

# WGSL core spec operates natively on f32/i32/u32/bool (f64/i64/u8 narrow to f32/i32/u32).
_WGSL_TYPES: dict[ScalarType, str] = {
    "f16": "f32",
    "bf16": "f32",
    "f32": "f32",
    "f64": "f32",
    "i32": "i32",
    "i64": "i32",
    "u8": "u32",
    "u32": "u32",
    "u64": "u32",
    "bool": "bool",
}

_WGSL_MATH: dict[str, str] = {
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "rsqrt": "inverseSqrt",
    "sin": "sin",
    "cos": "cos",
    "asin": "asin",
    "acos": "acos",
    "tanh": "tanh",
    "floor": "floor",
    "ceil": "ceil",
    "round": "round",
    "pow": "pow",
    "min": "min",
    "max": "max",
    "atan2": "atan2",
    "popc": "countOneBits",
    "clz": "countLeadingZeros",
}


def _wgsl_type(dt: ScalarType) -> str:
    return _WGSL_TYPES[dt]


def _wgsl_const(c: Const) -> str:
    wt = _wgsl_type(c.dtype)
    v = c.value
    if wt == "bool":
        return "true" if bool(v) else "false"
    if wt == "i32":
        return f"{int(v)}i"
    if wt == "u32":
        return f"{int(v)}u"
    fv = float(v) if isinstance(v, (int, float, Fraction)) else float(int(v))
    if not math.isfinite(fv):
        return "0.0f"
    # Clamp f64 constants narrowed to WGSL f32 into the finite f32 range.
    max_f32 = 3.4028234e38
    if fv > max_f32:
        fv = max_f32
    elif fv < -max_f32:
        fv = -max_f32
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return f"{s}f"


def _emit_expr(
    expr: Expr,
    scalar_params: frozenset[str],
    workgroup_size: tuple[int, int, int] = (256, 1, 1),
) -> str:
    if isinstance(expr, Var):
        return f"_params.{expr.name}" if expr.name in scalar_params else expr.name
    if isinstance(expr, Const):
        return _wgsl_const(expr)
    if isinstance(expr, IntrinsicIdx):
        ax = ("x", "y", "z")[expr.axis]
        wt = _wgsl_type(expr.dtype)
        if expr.kind == "thread_id":
            return f"{wt}(_local_id.{ax})"
        if expr.kind == "block_id":
            return f"{wt}(_workgroup_id.{ax})"
        if expr.kind == "block_dim":
            return f"{wt}({workgroup_size[expr.axis]}u)"
        if expr.kind == "global_id":
            return f"{wt}(_global_id.{ax})"
        if expr.kind == "lane_id":
            return f"{wt}(_local_id.x & 31u)"
        if expr.kind == "warp_id":
            return f"{wt}(_local_id.x >> 5u)"
        return f"{wt}(_num_workgroups.{ax})"
    if isinstance(expr, UnaryOp):
        inner = _emit_expr(expr.operand, scalar_params, workgroup_size)
        if expr.op == "neg":
            return f"(-({inner}))"
        if expr.op == "abs":
            return f"abs({inner})"
        if expr.op == "not":
            return f"(!({inner}))"
        if expr.op == "bit_not":
            return f"(~({inner}))"
        raise ValueError(f"unsupported WGSL UnaryOp: {expr.op!r}")
    if isinstance(expr, BinaryOp):
        lhs = _emit_expr(expr.lhs, scalar_params, workgroup_size)
        rhs = _emit_expr(expr.rhs, scalar_params, workgroup_size)
        if expr.op in ("<<", ">>"):
            return f"(({lhs}) {expr.op} u32({rhs}))"
        return f"(({lhs}) {expr.op} ({rhs}))"
    if isinstance(expr, FmaOp):
        a = _emit_expr(expr.a, scalar_params, workgroup_size)
        b = _emit_expr(expr.b, scalar_params, workgroup_size)
        c = _emit_expr(expr.c, scalar_params, workgroup_size)
        return f"fma({a}, {b}, {c})"
    if isinstance(expr, SelectOp):
        # WGSL select(false_val, true_val, cond) has false_val first!
        c = _emit_expr(expr.cond, scalar_params, workgroup_size)
        t = _emit_expr(expr.true_val, scalar_params, workgroup_size)
        f = _emit_expr(expr.false_val, scalar_params, workgroup_size)
        return f"select({f}, {t}, {c})"
    if isinstance(expr, CastOp):
        return f"{_wgsl_type(expr.dtype)}({_emit_expr(expr.value, scalar_params, workgroup_size)})"
    if isinstance(expr, BitCastOp):
        return f"bitcast<{_wgsl_type(expr.dtype)}>({_emit_expr(expr.value, scalar_params, workgroup_size)})"
    if isinstance(expr, IsNull):
        return "false"
    if isinstance(expr, MathCall):
        if expr.fn == "ffs":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            return f"select(i32(countTrailingZeros(u32({a0}))) + 1, 0, u32({a0}) == 0u)"
        if expr.fn == "expm1":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            return f"(exp({a0}) - 1.0f)"
        if expr.fn == "log1p":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            return f"log(1.0f + ({a0}))"
        if expr.fn == "erf":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            return f"_gc_erf({a0})"
        if expr.fn == "erfc":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            return f"_gc_erfc({a0})"
        if expr.fn == "copysign":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            a1 = _emit_expr(expr.args[1], scalar_params, workgroup_size)
            return f"select(abs({a0}), -abs({a0}), ({a1}) < 0.0f)"
        if expr.fn == "isfinite":
            a0 = _emit_expr(expr.args[0], scalar_params, workgroup_size)
            return f"(({a0}) == ({a0}))"
        fn = _WGSL_MATH.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported WGSL MathCall: {expr.fn!r}")
        args = ", ".join(
            _emit_expr(a, scalar_params, workgroup_size) for a in expr.args
        )
        return f"{fn}({args})"
    if isinstance(expr, (Load, VectorLoad)):
        return (
            f"{expr.buf}[u32({_emit_expr(expr.index, scalar_params, workgroup_size)})]"
        )
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _collect_math_helpers(stmts: typing.Sequence[Stmt]) -> frozenset[str]:
    """Collect special math helpers (``erf`` / ``erfc``) referenced anywhere in ``stmts``."""
    found: set[str] = set()

    def _walk_expr(e: Expr) -> None:
        if isinstance(e, MathCall):
            if e.fn in ("erf", "erfc"):
                found.add(e.fn)
            for arg in e.args:
                _walk_expr(arg)
        elif isinstance(e, UnaryOp):
            _walk_expr(e.operand)
        elif isinstance(e, CastOp):
            _walk_expr(e.value)
        elif isinstance(e, BinaryOp):
            _walk_expr(e.lhs)
            _walk_expr(e.rhs)
        elif isinstance(e, FmaOp):
            _walk_expr(e.a)
            _walk_expr(e.b)
            _walk_expr(e.c)
        elif isinstance(e, SelectOp):
            _walk_expr(e.cond)
            _walk_expr(e.true_val)
            _walk_expr(e.false_val)
        elif isinstance(e, (Load, VectorLoad)):
            _walk_expr(e.index)
        elif isinstance(e, BitCastOp):
            _walk_expr(e.value)

    def _walk(body: typing.Sequence[Stmt]) -> None:
        for st in body:
            if isinstance(st, Let):
                _walk_expr(st.value)
            elif isinstance(st, (DeclVar, DeclArray)) and st.init is not None:
                _walk_expr(st.init)
            elif isinstance(st, Assign):
                _walk_expr(st.value)
            elif isinstance(st, (Store, AtomicAdd)):
                _walk_expr(st.index)
                _walk_expr(st.value)
            elif isinstance(st, VectorStore):
                _walk_expr(st.index)
                for v in st.values:
                    _walk_expr(v)
            elif isinstance(st, AtomicOp):
                _walk_expr(st.index)
                _walk_expr(st.value)
                if st.compare is not None:
                    _walk_expr(st.compare)
            elif isinstance(st, (WarpBallot, WarpVote)):
                _walk_expr(st.pred)
            elif isinstance(st, WarpShuffle):
                _walk_expr(st.src)
                _walk_expr(st.lane_or_mask)
            elif isinstance(st, VectorLoadUnpack):
                _walk_expr(st.index)
            elif isinstance(st, VectorStore):
                _walk_expr(st.index)
                for v in st.values:
                    _walk_expr(v)
            elif isinstance(st, AsyncCopy):
                _walk_expr(st.dst_index)
                _walk_expr(st.src_index)
            elif isinstance(st, ForLoop):
                _walk_expr(st.start)
                _walk_expr(st.stop)
                _walk_expr(st.step)
                _walk(st.body)
            elif isinstance(st, IfStmt):
                _walk_expr(st.cond)
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, WhileLoop):
                _walk_expr(st.cond)
                _walk(st.body)

    _walk(stmts)
    return frozenset(found)


def _collect_warp_reduce_types(stmts: typing.Sequence[Stmt]) -> list[str]:
    """Collect WGSL types used by any ``WarpReduce`` statement in ``stmts``."""
    found: list[str] = []

    def _walk(body: typing.Sequence[Stmt]) -> None:
        for st in body:
            if isinstance(st, WarpReduce):
                wt = _wgsl_type(st.dtype)
                if wt not in found:
                    found.append(wt)
            elif isinstance(st, ForLoop):
                _walk(st.body)
            elif isinstance(st, IfStmt):
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, WhileLoop):
                _walk(st.body)

    _walk(stmts)
    return found


def _emit_stmts(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    scalar_params: frozenset[str],
    workgroup_size: tuple[int, int, int] = (256, 1, 1),
) -> None:
    wx, wy, _wz = workgroup_size
    for st in stmts:
        if isinstance(st, Let):
            out.append(
                f"{indent}let {st.name}: {_wgsl_type(st.dtype)} = "
                f"{_emit_expr(st.value, scalar_params, workgroup_size)};"
            )
        elif isinstance(st, DeclVar):
            wt = _wgsl_type(st.dtype)
            if st.init is None:
                out.append(f"{indent}var {st.name}: {wt};")
            else:
                out.append(
                    f"{indent}var {st.name}: {wt} = {_emit_expr(st.init, scalar_params, workgroup_size)};"
                )
        elif isinstance(st, DeclArray):
            wt = _wgsl_type(st.dtype)
            out.append(f"{indent}var {st.name}: array<{wt}, {st.num_elems}>;")
            if st.init is not None:
                init_v = f"_da_init_{st.name}"
                out.append(
                    f"{indent}let {init_v}: {wt} = "
                    f"{_emit_expr(st.init, scalar_params, workgroup_size)};"
                )
                out.append(
                    f"{indent}for (var _da_i: u32 = 0u; _da_i < {st.num_elems}u; _da_i += 1u) "
                    f"{{ {st.name}[_da_i] = {init_v}; }}"
                )
        elif isinstance(st, Assign):
            out.append(
                f"{indent}{st.name} {st.op} {_emit_expr(st.value, scalar_params, workgroup_size)};"
            )
        elif isinstance(st, Store):
            out.append(
                f"{indent}{st.buf}[u32({_emit_expr(st.index, scalar_params, workgroup_size)})] = "
                f"{_emit_expr(st.value, scalar_params, workgroup_size)};"
            )
        elif isinstance(st, VectorLoadUnpack):
            idx_s = _emit_expr(st.index, scalar_params, workgroup_size)
            wty = _wgsl_type(st.dtype)
            for lane_i, nm in enumerate(st.dst_names):
                lane_idx = f"u32(({idx_s}) + {lane_i})" if lane_i else f"u32({idx_s})"
                out.append(f"{indent}let {nm}: {wty} = {st.buf}[{lane_idx}];")
        elif isinstance(st, VectorStore):
            idx_s = _emit_expr(st.index, scalar_params, workgroup_size)
            for lane_i, val_e in enumerate(st.values):
                lane_idx = f"u32(({idx_s}) + {lane_i})" if lane_i else f"u32({idx_s})"
                out.append(
                    f"{indent}{st.buf}[{lane_idx}] = "
                    f"{_emit_expr(val_e, scalar_params, workgroup_size)};"
                )
        elif isinstance(st, AtomicAdd):
            # Core WGSL lacks native float atomicAdd; emit explicit accumulation fallback.
            idx_e = _emit_expr(st.index, scalar_params, workgroup_size)
            val_e = _emit_expr(st.value, scalar_params, workgroup_size)
            out.append(f"{indent}{st.buf}[u32({idx_e})] += {val_e};")
        elif isinstance(st, AtomicOp):
            idx_e = _emit_expr(st.index, scalar_params, workgroup_size)
            val_e = _emit_expr(st.value, scalar_params, workgroup_size)
            if st.dst is not None:
                out.append(f"{indent}{st.dst} = {st.buf}[u32({idx_e})];")
            if st.op == "add":
                out.append(f"{indent}{st.buf}[u32({idx_e})] += {val_e};")
            elif st.op == "or":
                out.append(f"{indent}{st.buf}[u32({idx_e})] |= {val_e};")
            elif st.op == "and":
                out.append(f"{indent}{st.buf}[u32({idx_e})] &= {val_e};")
            elif st.op == "exch":
                out.append(f"{indent}{st.buf}[u32({idx_e})] = {val_e};")
            elif st.op == "cas":
                assert st.compare is not None
                cmp_e = _emit_expr(st.compare, scalar_params, workgroup_size)
                out.append(
                    f"{indent}if ({st.buf}[u32({idx_e})] == ({cmp_e})) {{ {st.buf}[u32({idx_e})] = {val_e}; }}"
                )
            elif st.op == "max":
                out.append(
                    f"{indent}{st.buf}[u32({idx_e})] = max({st.buf}[u32({idx_e})], {val_e});"
                )
            elif st.op == "min":
                out.append(
                    f"{indent}{st.buf}[u32({idx_e})] = min({st.buf}[u32({idx_e})], {val_e});"
                )
        elif isinstance(st, WarpBallot):
            out.append(
                f"{indent}{st.dst} = select(0u, 1u, {_emit_expr(st.pred, scalar_params, workgroup_size)});"
            )
        elif isinstance(st, WarpShuffle):
            out.append(
                f"{indent}{st.dst} = {_emit_expr(st.src, scalar_params, workgroup_size)};"
            )
        elif isinstance(st, WarpVote):
            out.append(
                f"{indent}{st.dst} = bool({_emit_expr(st.pred, scalar_params, workgroup_size)});"
            )
        elif isinstance(st, WarpScan):
            if st.op == "exclusive_sum":
                out.append(f"{indent}{st.dst} = {_wgsl_type(st.dtype)}(0);")
            else:
                out.append(f"{indent}{st.dst} = {st.src};")
        elif isinstance(st, BreakStmt):
            out.append(f"{indent}break;")
        elif isinstance(st, ReturnStmt):
            out.append(f"{indent}return;")
        elif isinstance(st, ForLoop):
            wt = _wgsl_type(st.var_dtype)
            if st.parallel == "grid_stride":
                start_e = _emit_expr(st.start, scalar_params, workgroup_size)
                stop_e = _emit_expr(st.stop, scalar_params, workgroup_size)
                out.append(
                    f"{indent}let {st.var}: {wt} = ({start_e}) + {wt}(_global_id.x);"
                )
                out.append(f"{indent}if ({st.var} < ({stop_e})) {{")
                _emit_stmts(st.body, indent + "  ", out, scalar_params, workgroup_size)
                out.append(f"{indent}}}")
            else:
                out.append(
                    f"{indent}for (var {st.var}: {wt} = {_emit_expr(st.start, scalar_params, workgroup_size)}; "
                    f"{st.var} < {_emit_expr(st.stop, scalar_params, workgroup_size)}; "
                    f"{st.var} += {_emit_expr(st.step, scalar_params, workgroup_size)}) {{"
                )
                _emit_stmts(st.body, indent + "  ", out, scalar_params, workgroup_size)
                out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(
                f"{indent}if ({_emit_expr(st.cond, scalar_params, workgroup_size)}) {{"
            )
            _emit_stmts(st.then_body, indent + "  ", out, scalar_params, workgroup_size)
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(
                    st.else_body, indent + "  ", out, scalar_params, workgroup_size
                )
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(
                f"{indent}while ({_emit_expr(st.cond, scalar_params, workgroup_size)}) {{"
            )
            _emit_stmts(st.body, indent + "  ", out, scalar_params, workgroup_size)
            out.append(f"{indent}}}")
        elif isinstance(st, Barrier):
            if st.kind == "block_sync" or st.kind == "warp_sync":
                out.append(f"{indent}workgroupBarrier();")
        elif isinstance(st, WarpReduce):
            wt = _wgsl_type(st.dtype)
            smem = f"_wred_smem_{wt}"
            out.append(f"{indent}{{")
            out.append(
                f"{indent}  let _wr_tid: u32 = (_local_id.z * {wy}u + _local_id.y) * {wx}u + _local_id.x;"
            )
            out.append(f"{indent}  let _wr_lane: u32 = _wr_tid % {st.width}u;")
            out.append(f"{indent}  {smem}[_wr_tid] = {st.src};")
            out.append(f"{indent}  workgroupBarrier();")
            out.append(
                f"{indent}  for (var _wr_off: u32 = {st.width // 2}u; _wr_off > 0u; _wr_off = _wr_off >> 1u) {{"
            )
            out.append(f"{indent}    var _wr_next: {wt} = {smem}[_wr_tid];")
            out.append(f"{indent}    if (_wr_lane + _wr_off < {st.width}u) {{")
            out.append(
                f"{indent}      let _wr_other: {wt} = {smem}[_wr_tid + _wr_off];"
            )
            if st.op == "sum":
                out.append(f"{indent}      _wr_next = _wr_next + _wr_other;")
            elif st.op == "max":
                out.append(f"{indent}      _wr_next = max(_wr_next, _wr_other);")
            elif st.op == "min":
                out.append(f"{indent}      _wr_next = min(_wr_next, _wr_other);")
            out.append(f"{indent}    }}")
            out.append(f"{indent}    workgroupBarrier();")
            out.append(f"{indent}    {smem}[_wr_tid] = _wr_next;")
            out.append(f"{indent}    workgroupBarrier();")
            out.append(f"{indent}  }}")
            out.append(f"{indent}  {st.dst} = {smem}[_wr_tid];")
            out.append(f"{indent}}}")
        elif isinstance(st, AsyncCopy):
            out.append(
                f"{indent}{st.dst_shared}[u32({_emit_expr(st.dst_index, scalar_params, workgroup_size)})] = "
                f"{st.src_global}[u32({_emit_expr(st.src_index, scalar_params, workgroup_size)})];"
            )
        elif isinstance(st, Comment):
            out.append(f"{indent}// {st.text}")
        elif isinstance(st, RawStmt) and (
            "wgsl" in st.targets or "webgpu" in st.targets
        ):
            for line in st.code.splitlines():
                out.append(f"{indent}{line}")


def emit_wgsl_kernel(kernel: KernelFunc) -> str:
    """Emit one ``KernelFunc`` as a standalone WebGPU WGSL compute shader."""
    out: list[str] = [
        f"// Auto-generated from generative_compiler.low_ir (WebGPU WGSL): {kernel.name}"
    ]
    if kernel.doc:
        out.append(f"// {kernel.doc}")

    buf_params = [p for p in kernel.params if isinstance(p, BufferParam)]
    sca_params = [p for p in kernel.params if isinstance(p, ScalarParam)]
    scalar_names = frozenset(p.name for p in sca_params)

    binding_idx = 0
    for bp in buf_params:
        access = "read" if bp.readonly else "read_write"
        out.append(
            f"@group(0) @binding({binding_idx}) var<storage, {access}> "
            f"{bp.name}: array<{_wgsl_type(bp.dtype)}>;"
        )
        binding_idx += 1

    if sca_params:
        out.append("struct _Params {")
        for sp in sca_params:
            out.append(f"  {sp.name}: {_wgsl_type(sp.dtype)},")
        out.append("};")
        out.append(f"@group(0) @binding({binding_idx}) var<uniform> _params: _Params;")

    wx, wy, wz = kernel.workgroup_size
    nt = wx * wy * wz
    for sb in kernel.shared_buffers:
        out.append(
            f"var<workgroup> {sb.name}: array<{_wgsl_type(sb.dtype)}, {sb.num_elems}>;"
        )
    for wr_wt in _collect_warp_reduce_types(kernel.body):
        out.append(f"var<workgroup> _wred_smem_{wr_wt}: array<{wr_wt}, {nt}>;")

    math_helpers = _collect_math_helpers(kernel.body)
    if math_helpers:
        # Abramowitz & Stegun 7.1.26 rational approximation (max error < 1.5e-7 in f32).
        out.extend(
            (
                "fn _gc_erfc(x: f32) -> f32 {",
                "  let ax: f32 = abs(x);",
                "  let t: f32 = 1.0f / (1.0f + 0.3275911f * ax);",
                (
                    "  let poly: f32 = t * (0.254829592f + t * (-0.284496736f + "
                    "t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));"
                ),
                "  let r: f32 = poly * exp(-(ax * ax));",
                "  return select(r, 2.0f - r, x < 0.0f);",
                "}",
            )
        )
        if "erf" in math_helpers:
            out.extend(
                (
                    "fn _gc_erf(x: f32) -> f32 {",
                    "  return 1.0f - _gc_erfc(x);",
                    "}",
                )
            )

    out.append(f"@compute @workgroup_size({wx}, {wy}, {wz})")
    out.append(
        f"fn {kernel.name}("
        "@builtin(global_invocation_id) _global_id: vec3<u32>, "
        "@builtin(local_invocation_id) _local_id: vec3<u32>, "
        "@builtin(workgroup_id) _workgroup_id: vec3<u32>, "
        "@builtin(num_workgroups) _num_workgroups: vec3<u32>) {"
    )
    _emit_stmts(kernel.body, "  ", out, scalar_names, kernel.workgroup_size)
    out.append("}")
    return "\n".join(out) + "\n"


def emit_wgsl_module(module: LowIrModule) -> dict[str, str]:
    """Emit each kernel in ``module`` as a named WGSL compute shader string."""
    return {k.name: emit_wgsl_kernel(k) for k in module.kernels}
