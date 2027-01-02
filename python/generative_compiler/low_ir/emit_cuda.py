"""CUDA C++ code emitter for ``generative_compiler.low_ir``.

Translates verified, optimized :class:`~generative_compiler.low_ir.ir.KernelFunc`
and :class:`~generative_compiler.low_ir.ir.LowIrModule` trees into standalone
CUDA C++17 source (with optional ``extern "C"`` launch wrappers).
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
    is_float_type,
)

_CUDA_TYPES: dict[ScalarType, str] = {
    "f16": "__half",
    "bf16": "__nv_bfloat16",
    "f32": "float",
    "f64": "double",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "bool": "bool",
}

_CUDA_MATH_F32: dict[str, str] = {
    "exp": "expf",
    "expm1": "expm1f",
    "log": "logf",
    "log1p": "log1pf",
    "sqrt": "sqrtf",
    "rsqrt": "rsqrtf",
    "sin": "sinf",
    "cos": "cosf",
    "asin": "asinf",
    "acos": "acosf",
    "tanh": "tanhf",
    "erf": "erff",
    "erfc": "erfcf",
    "floor": "floorf",
    "ceil": "ceilf",
    "round": "rintf",
    "pow": "powf",
    "min": "fminf",
    "max": "fmaxf",
    "copysign": "copysignf",
    "atan2": "atan2f",
    "isfinite": "isfinite",
    "popc": "__popc",
    "clz": "__clz",
    "ffs": "__ffs",
}

_CUDA_MATH_F64: dict[str, str] = {
    "exp": "exp",
    "expm1": "expm1",
    "log": "log",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "sin": "sin",
    "cos": "cos",
    "asin": "asin",
    "acos": "acos",
    "tanh": "tanh",
    "erf": "erf",
    "erfc": "erfc",
    "floor": "floor",
    "ceil": "ceil",
    "round": "rint",
    "pow": "pow",
    "min": "fmin",
    "max": "fmax",
    "copysign": "copysign",
    "atan2": "atan2",
    "isfinite": "isfinite",
    "popc": "__popc",
    "clz": "__clz",
    "ffs": "__ffs",
}


def _cuda_type(dt: ScalarType) -> str:
    return _CUDA_TYPES[dt]


def _cuda_const(c: Const) -> str:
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
            return "NAN" if dt == "f32" else "static_cast<double>(NAN)"
        sign = "-" if fv < 0 else ""
        return (
            f"{sign}INFINITY" if dt == "f32" else f"static_cast<double>({sign}INFINITY)"
        )
    if dt == "f32":
        s = repr(fv)
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return f"{s}f"
    if dt == "f64":
        s = repr(fv)
        if "." not in s and "e" not in s and "E" not in s:
            s += ".0"
        return s
    return f"static_cast<{_cuda_type(dt)}>({fv!r}f)"


def _cuda_intrinsic(intr: IntrinsicIdx) -> str:
    axes = ("x", "y", "z")
    ax = axes[intr.axis]
    if intr.kind == "thread_id":
        return f"static_cast<{_cuda_type(intr.dtype)}>(threadIdx.{ax})"
    if intr.kind == "block_id":
        return f"static_cast<{_cuda_type(intr.dtype)}>(blockIdx.{ax})"
    if intr.kind == "block_dim":
        return f"static_cast<{_cuda_type(intr.dtype)}>(blockDim.{ax})"
    if intr.kind == "grid_dim":
        return f"static_cast<{_cuda_type(intr.dtype)}>(gridDim.{ax})"
    if intr.kind == "lane_id":
        return f"static_cast<{_cuda_type(intr.dtype)}>(threadIdx.x & 31)"
    if intr.kind == "warp_id":
        return f"static_cast<{_cuda_type(intr.dtype)}>(threadIdx.x >> 5)"
    # global_id
    return (
        f"(static_cast<{_cuda_type(intr.dtype)}>(blockIdx.{ax}) * "
        f"static_cast<{_cuda_type(intr.dtype)}>(blockDim.{ax}) + "
        f"static_cast<{_cuda_type(intr.dtype)}>(threadIdx.{ax}))"
    )


def _emit_expr(expr: Expr) -> str:
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        return _cuda_const(expr)
    if isinstance(expr, IntrinsicIdx):
        return _cuda_intrinsic(expr)
    if isinstance(expr, UnaryOp):
        inner = _emit_expr(expr.operand)
        if expr.op == "neg":
            return f"(-({inner}))"
        if expr.op == "abs":
            if expr.dtype == "f32":
                return f"fabsf({inner})"
            if expr.dtype == "f64":
                return f"fabs({inner})"
            return f"llabs({inner})" if expr.dtype == "i64" else f"abs({inner})"
        if expr.op == "not":
            return f"(!({inner}))"
        if expr.op == "bit_not":
            return f"(~({inner}))"
        raise ValueError(f"unsupported UnaryOp: {expr.op!r}")
    if isinstance(expr, BinaryOp):
        lhs = _emit_expr(expr.lhs)
        rhs = _emit_expr(expr.rhs)
        if expr.rounding == "rn" and expr.dtype in ("f32", "f64"):
            rn_fn = {
                ("f32", "+"): "__fadd_rn",
                ("f32", "-"): "__fsub_rn",
                ("f32", "*"): "__fmul_rn",
                ("f32", "/"): "__fdiv_rn",
                ("f64", "+"): "__dadd_rn",
                ("f64", "-"): "__dsub_rn",
                ("f64", "*"): "__dmul_rn",
                ("f64", "/"): "__ddiv_rn",
            }.get((expr.dtype, expr.op))
            if rn_fn is not None:
                return f"{rn_fn}({lhs}, {rhs})"
        return f"(({lhs}) {expr.op} ({rhs}))"
    if isinstance(expr, FmaOp):
        a, b, c = _emit_expr(expr.a), _emit_expr(expr.b), _emit_expr(expr.c)
        if expr.rounding == "rn":
            fn = "__fmaf_rn" if expr.dtype == "f32" else "__fma_rn"
        else:
            fn = "fmaf" if expr.dtype == "f32" else "fma"
        return f"{fn}({a}, {b}, {c})"
    if isinstance(expr, SelectOp):
        c = _emit_expr(expr.cond)
        t = _emit_expr(expr.true_val)
        f = _emit_expr(expr.false_val)
        return f"(({c}) ? ({t}) : ({f}))"
    if isinstance(expr, CastOp):
        inner = _emit_expr(expr.value)
        if expr.rounding == "rn":
            if expr.value.dtype == "f64" and expr.dtype == "f32":
                return f"__double2float_rn({inner})"
            if expr.value.dtype == "f32" and expr.dtype == "f16":
                return f"__float2half_rn({inner})"
            if expr.value.dtype == "f16" and expr.dtype == "f32":
                return f"__half2float({inner})"
        return f"static_cast<{_cuda_type(expr.dtype)}>({inner})"
    if isinstance(expr, BitCastOp):
        inner = _emit_expr(expr.value)
        src_dt, dst_dt = expr.value.dtype, expr.dtype
        if src_dt == "f32" and dst_dt == "u32":
            return f"__float_as_uint({inner})"
        if src_dt == "u32" and dst_dt == "f32":
            return f"__uint_as_float({inner})"
        if src_dt == "f32" and dst_dt == "i32":
            return f"__float_as_int({inner})"
        if src_dt == "i32" and dst_dt == "f32":
            return f"__int_as_float({inner})"
        if src_dt == "f64" and dst_dt in ("u64", "i64"):
            return f"static_cast<{_cuda_type(dst_dt)}>(__double_as_longlong({inner}))"
        if src_dt in ("u64", "i64") and dst_dt == "f64":
            return f"__longlong_as_double(static_cast<long long>({inner}))"
        return f"static_cast<{_cuda_type(dst_dt)}>({inner})"
    if isinstance(expr, IsNull):
        return f"({expr.buf} == nullptr)"
    if isinstance(expr, MathCall):
        if expr.fn in ("min", "max") and not is_float_type(expr.dtype):
            a0, a1 = _emit_expr(expr.args[0]), _emit_expr(expr.args[1])
            cmp_op = "<" if expr.fn == "min" else ">"
            return f"((({a0}) {cmp_op} ({a1})) ? ({a0}) : ({a1}))"
        table = _CUDA_MATH_F64 if expr.dtype == "f64" else _CUDA_MATH_F32
        fn = table.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported CUDA MathCall: {expr.fn!r}")
        args = ", ".join(_emit_expr(a) for a in expr.args)
        return f"{fn}({args})"
    if isinstance(expr, Load):
        idx = _emit_expr(expr.index)
        if expr.readonly_cache and expr.memspace == "global":
            if expr.dtype == "bf16":
                return f"__ushort_as_bfloat16(__ldg(reinterpret_cast<const unsigned short*>(&{expr.buf}[{idx}])))"
            if expr.dtype == "f16":
                return f"__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(&{expr.buf}[{idx}])))"
            return f"__ldg(&{expr.buf}[{idx}])"
        return f"{expr.buf}[{idx}]"
    if isinstance(expr, VectorLoad):
        idx = _emit_expr(expr.index)
        vtype = f"{_cuda_type(expr.dtype)}{expr.lanes}"
        ptr = f"reinterpret_cast<const {vtype}*>(&{expr.buf}[{idx}])"
        return f"__ldg({ptr})" if expr.readonly_cache else f"(*({ptr}))"
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _emit_stmts(stmts: typing.Sequence[Stmt], indent: str, out: list[str]) -> None:
    for st in stmts:
        if isinstance(st, Let):
            out.append(
                f"{indent}const {_cuda_type(st.dtype)} {st.name} = {_emit_expr(st.value)};"
            )
        elif isinstance(st, DeclVar):
            if st.init is None:
                out.append(f"{indent}{_cuda_type(st.dtype)} {st.name};")
            else:
                out.append(
                    f"{indent}{_cuda_type(st.dtype)} {st.name} = {_emit_expr(st.init)};"
                )
        elif isinstance(st, DeclArray):
            ct = _cuda_type(st.dtype)
            out.append(f"{indent}{ct} {st.name}[{st.num_elems}];")
            if st.init is not None:
                if isinstance(st.init, Const):
                    init_e = _cuda_const(st.init)
                else:
                    init_e = f"_da_init_{st.name}"
                    out.append(f"{indent}const {ct} {init_e} = {_emit_expr(st.init)};")
                out.append(f"{indent}#pragma unroll")
                out.append(
                    f"{indent}for (int _da_i = 0; _da_i < {st.num_elems}; ++_da_i) "
                    f"{{ {st.name}[_da_i] = {init_e}; }}"
                )
        elif isinstance(st, Assign):
            out.append(f"{indent}{st.name} {st.op} {_emit_expr(st.value)};")
        elif isinstance(st, Store):
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index)}] = {_emit_expr(st.value)};"
            )
        elif isinstance(st, VectorLoadUnpack):
            lanes = len(st.dst_names)
            cty = _cuda_type(st.dtype)
            vty = f"{cty}{lanes}"
            idx = _emit_expr(st.index)
            ptr = f"reinterpret_cast<const {vty}*>(&{st.buf}[{idx}])"
            ld = (
                f"__ldg({ptr})"
                if (st.readonly_cache and st.memspace == "global")
                else f"(*({ptr}))"
            )
            vname = f"_vlu_{st.dst_names[0]}"
            out.append(f"{indent}const {vty} {vname} = {ld};")
            for nm, comp in zip(st.dst_names, ("x", "y", "z", "w"), strict=False):
                out.append(f"{indent}const {cty} {nm} = {vname}.{comp};")
        elif isinstance(st, VectorStore):
            idx_e = _emit_expr(st.index)
            vals_e = [_emit_expr(v) for v in st.values]
            vec_pfx = {
                "f32": "float",
                "f64": "double",
                "i32": "int",
                "u32": "uint",
            }.get(st.dtype)
            if st.memspace in ("global", "shared") and vec_pfx is not None:
                vtype = f"{vec_pfx}{len(st.values)}"
                out.append(
                    f"{indent}*reinterpret_cast<{vtype}*>(&{st.buf}[{idx_e}]) = "
                    f"make_{vtype}({', '.join(vals_e)});"
                )
            else:
                for k, ve in enumerate(vals_e):
                    k_idx = idx_e if k == 0 else f"({idx_e}) + {k}"
                    out.append(f"{indent}{st.buf}[{k_idx}] = {ve};")
        elif isinstance(st, AtomicAdd):
            out.append(
                f"{indent}atomicAdd(&{st.buf}[{_emit_expr(st.index)}], {_emit_expr(st.value)});"
            )
        elif isinstance(st, AtomicOp):
            idx_e = _emit_expr(st.index)
            val_e = _emit_expr(st.value)
            if st.op == "cas":
                assert st.compare is not None
                cmp_e = _emit_expr(st.compare)
                call = f"atomicCAS(&{st.buf}[{idx_e}], {cmp_e}, {val_e})"
            else:
                fn_map = {
                    "add": "atomicAdd",
                    "or": "atomicOr",
                    "and": "atomicAnd",
                    "max": "atomicMax",
                    "min": "atomicMin",
                    "exch": "atomicExch",
                }
                call = f"{fn_map[st.op]}(&{st.buf}[{idx_e}], {val_e})"
            if st.dst is not None:
                out.append(f"{indent}{st.dst} = {call};")
            else:
                out.append(f"{indent}{call};")
        elif isinstance(st, WarpBallot):
            if st.width == 32:
                out.append(
                    f"{indent}{st.dst} = __ballot_sync(0xFFFFFFFFu, {_emit_expr(st.pred)});"
                )
            else:
                m_expr = f"(((1u << {st.width}) - 1u) << ((threadIdx.x & 31) & ~({st.width} - 1)))"
                out.append(
                    f"{indent}{st.dst} = __ballot_sync({m_expr}, {_emit_expr(st.pred)});"
                )
        elif isinstance(st, WarpShuffle):
            shfl_fn = {
                "idx": "__shfl_sync",
                "down": "__shfl_down_sync",
                "up": "__shfl_up_sync",
                "xor": "__shfl_xor_sync",
            }[st.op]
            mask_e = (
                "0xFFFFFFFFu"
                if st.width == 32
                else f"(((1u << {st.width}) - 1u) << ((threadIdx.x & 31) & ~({st.width} - 1)))"
            )
            out.append(
                f"{indent}{st.dst} = {shfl_fn}({mask_e}, {_emit_expr(st.src)}, "
                f"{_emit_expr(st.lane_or_mask)}, {st.width});"
            )
        elif isinstance(st, WarpVote):
            vote_fn = "__any_sync" if st.op == "any" else "__all_sync"
            mask_e = (
                "0xFFFFFFFFu"
                if st.width == 32
                else f"(((1u << {st.width}) - 1u) << ((threadIdx.x & 31) & ~({st.width} - 1)))"
            )
            out.append(
                f"{indent}{st.dst} = ({vote_fn}({mask_e}, {_emit_expr(st.pred)}) != 0);"
            )
        elif isinstance(st, WarpScan):
            ct = _cuda_type(st.dtype)
            mask_e = (
                "0xFFFFFFFFu"
                if st.width == 32
                else f"(((1u << {st.width}) - 1u) << ((threadIdx.x & 31) & ~({st.width} - 1)))"
            )
            out.append(f"{indent}{{")
            out.append(f"{indent}  {ct} _ws_v = {st.src};")
            out.append(
                f"{indent}  const int _ws_lane = static_cast<int>(threadIdx.x) & ({st.width} - 1);"
            )
            out.append(
                f"{indent}  for (int _ws_off = 1; _ws_off < {st.width}; _ws_off <<= 1) {{"
            )
            out.append(
                f"{indent}    const {ct} _ws_n = __shfl_up_sync({mask_e}, _ws_v, _ws_off, {st.width});"
            )
            out.append(f"{indent}    if (_ws_lane >= _ws_off) _ws_v += _ws_n;")
            out.append(f"{indent}  }}")
            if st.op == "exclusive_sum":
                out.append(
                    f"{indent}  const {ct} _ws_prev = __shfl_up_sync({mask_e}, _ws_v, 1, {st.width});"
                )
                out.append(
                    f"{indent}  {st.dst} = (_ws_lane == 0) ? static_cast<{ct}>(0) : _ws_prev;"
                )
            else:
                out.append(f"{indent}  {st.dst} = _ws_v;")
            out.append(f"{indent}}}")
        elif isinstance(st, BreakStmt):
            out.append(f"{indent}break;")
        elif isinstance(st, ReturnStmt):
            out.append(f"{indent}return;")
        elif isinstance(st, ForLoop):
            vt = _cuda_type(st.var_dtype)
            if st.parallel == "grid_stride":
                start_e = _emit_expr(st.start)
                stop_e = _emit_expr(st.stop)
                out.append(
                    f"{indent}for ({vt} {st.var} = ({start_e}) + "
                    f"static_cast<{vt}>(blockIdx.x) * static_cast<{vt}>(blockDim.x) + "
                    f"static_cast<{vt}>(threadIdx.x); "
                    f"{st.var} < ({stop_e}); "
                    f"{st.var} += static_cast<{vt}>(gridDim.x) * static_cast<{vt}>(blockDim.x)) {{"
                )
            else:
                if st.unroll is True:
                    out.append(f"{indent}#pragma unroll")
                elif isinstance(st.unroll, int) and st.unroll > 0:
                    out.append(f"{indent}#pragma unroll {st.unroll}")
                out.append(
                    f"{indent}for ({vt} {st.var} = {_emit_expr(st.start)}; "
                    f"{st.var} < {_emit_expr(st.stop)}; "
                    f"{st.var} += {_emit_expr(st.step)}) {{"
                )
            _emit_stmts(st.body, indent + "  ", out)
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(f"{indent}if ({_emit_expr(st.cond)}) {{")
            _emit_stmts(st.then_body, indent + "  ", out)
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(st.else_body, indent + "  ", out)
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(f"{indent}while ({_emit_expr(st.cond)}) {{")
            _emit_stmts(st.body, indent + "  ", out)
            out.append(f"{indent}}}")
        elif isinstance(st, Barrier):
            if st.kind == "block_sync":
                out.append(f"{indent}__syncthreads();")
            elif st.kind == "warp_sync":
                out.append(f"{indent}__syncwarp();")
            elif st.kind == "cp_async_commit":
                out.append(f'{indent}asm volatile("cp.async.commit_group;\\n" ::);')
            elif st.kind == "cp_async_wait":
                out.append(
                    f'{indent}asm volatile("cp.async.wait_group {st.wait_groups};\\n" ::);'
                )
        elif isinstance(st, WarpReduce):
            out.append(f"{indent}{st.dst} = {st.src};")
            out.append(
                f"{indent}for (int _w_off = {st.width // 2}; _w_off > 0; _w_off >>= 1) {{"
            )
            out.append(
                f"{indent}  const {_cuda_type(st.dtype)} _w_other = "
                f"__shfl_down_sync(0xffffffffu, {st.dst}, _w_off, {st.width});"
            )
            if st.op == "sum":
                out.append(f"{indent}  {st.dst} += _w_other;")
            elif st.op == "max":
                if st.dtype in ("f32", "f64"):
                    fn = "fmax" if st.dtype == "f64" else "fmaxf"
                    out.append(f"{indent}  {st.dst} = {fn}({st.dst}, _w_other);")
                else:
                    out.append(
                        f"{indent}  {st.dst} = ({st.dst} > _w_other) ? {st.dst} : _w_other;"
                    )
            elif st.op == "min":
                if st.dtype in ("f32", "f64"):
                    fn = "fmin" if st.dtype == "f64" else "fminf"
                    out.append(f"{indent}  {st.dst} = {fn}({st.dst}, _w_other);")
                else:
                    out.append(
                        f"{indent}  {st.dst} = ({st.dst} < _w_other) ? {st.dst} : _w_other;"
                    )
            out.append(f"{indent}}}")
        elif isinstance(st, AsyncCopy):
            out.append(
                f"{indent}// cp.async ({st.num_bytes}B): {st.dst_shared}[{_emit_expr(st.dst_index)}] "
                f"<- {st.src_global}[{_emit_expr(st.src_index)}]"
            )
            out.append(
                f"{indent}asm volatile("
                f'"cp.async.cg.shared.global [%0], [%1], {st.num_bytes};\\n" '
                f':: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&{st.dst_shared}[{_emit_expr(st.dst_index)}]))), '
                f'"l"(&{st.src_global}[{_emit_expr(st.src_index)}]));'
            )
        elif isinstance(st, Comment):
            out.append(f"{indent}// {st.text}")
        elif isinstance(st, RawStmt) and "cuda" in st.targets:
            for line in st.code.splitlines():
                out.append(f"{indent}{line}")


def _format_cuda_param(p: BufferParam | ScalarParam) -> str:
    if isinstance(p, BufferParam):
        const_q = "const " if p.readonly else ""
        restr = " __restrict__" if p.restrict else ""
        return f"{const_q}{_cuda_type(p.dtype)}*{restr} {p.name}"
    return f"{_cuda_type(p.dtype)} {p.name}"


def emit_cuda_kernel(
    kernel: KernelFunc,
    *,
    emit_launch_wrapper: bool = False,
    static_linkage: bool = False,
) -> str:
    """Emit one ``KernelFunc`` as a CUDA C++ ``__global__`` kernel."""
    out: list[str] = []
    if kernel.doc:
        out.append(f"// {kernel.doc}")
    lb = ""
    if kernel.launch_bounds is not None:
        if len(kernel.launch_bounds) == 1:
            lb = f"__launch_bounds__({kernel.launch_bounds[0]}) "
        else:
            lb = f"__launch_bounds__({kernel.launch_bounds[0]}, {kernel.launch_bounds[1]}) "
    params_str = ", ".join(_format_cuda_param(p) for p in kernel.params)
    linkage = "static " if static_linkage else ""
    out.append(f"{linkage}__global__ {lb}void {kernel.name}({params_str}) {{")
    for sb in kernel.shared_buffers:
        if sb.dynamic:
            out.append(f"  extern __shared__ {_cuda_type(sb.dtype)} {sb.name}[];")
        else:
            out.append(
                f"  __shared__ alignas({sb.align}) {_cuda_type(sb.dtype)} {sb.name}[{sb.num_elems}];"
            )
    _emit_stmts(kernel.body, "  ", out)
    out.append("}")
    if emit_launch_wrapper:
        wx, wy, wz = kernel.workgroup_size
        arg_names = ", ".join(p.name for p in kernel.params)
        if kernel.grid_dims is not None:
            gx_e, gy_e, gz_e = (_emit_expr(d) for d in kernel.grid_dims)
            out.append("")
            out.append(f'extern "C" int launch_{kernel.name}({params_str}) {{')
            out.append(f"  const int64_t _gx = static_cast<int64_t>({gx_e});")
            out.append(f"  const int64_t _gy = static_cast<int64_t>({gy_e});")
            out.append(f"  const int64_t _gz = static_cast<int64_t>({gz_e});")
            out.append("  if (_gx <= 0 || _gy <= 0 || _gz <= 0) return 0;")
            out.append(
                "  const dim3 _grid(static_cast<unsigned int>(_gx), "
                "static_cast<unsigned int>(_gy), static_cast<unsigned int>(_gz));"
            )
            out.append(f"  const dim3 _block({wx}u, {wy}u, {wz}u);")
            out.append(f"  {kernel.name}<<<_grid, _block>>>({arg_names});")
            out.append("  const cudaError_t _err = cudaDeviceSynchronize();")
            out.append("  return (_err == cudaSuccess) ? 0 : static_cast<int>(_err);")
            out.append("}")
        else:
            tpb = wx
            wrap_params = ", ".join(
                [*(_format_cuda_param(p) for p in kernel.params), "int64_t _grid_elems"]
            )
            out.append("")
            out.append(f'extern "C" int launch_{kernel.name}({wrap_params}) {{')
            out.append("  if (_grid_elems <= 0) return 0;")
            out.append(
                f"  const int _blocks = static_cast<int>((_grid_elems + {tpb - 1}) / {tpb});"
            )
            out.append(f"  {kernel.name}<<<_blocks, {tpb}>>>({arg_names});")
            out.append("  const cudaError_t _err = cudaDeviceSynchronize();")
            out.append("  return (_err == cudaSuccess) ? 0 : static_cast<int>(_err);")
            out.append("}")
    return "\n".join(out) + "\n"


def emit_cuda_module(
    module: LowIrModule,
    *,
    standalone: bool = True,
    emit_launch_wrappers: bool = False,
) -> str:
    """Emit a full ``LowIrModule`` as CUDA C++ source."""
    parts: list[str] = []
    if standalone:
        parts.append(
            "// Auto-generated from generative_compiler.low_ir (CUDA target)\n"
            "#include <cmath>\n"
            "#include <cstdint>\n"
            "#include <cuda_runtime.h>\n"
        )
    if module.helper_code:
        parts.append(module.helper_code.rstrip() + "\n")
    for k in module.kernels:
        parts.append(emit_cuda_kernel(k, emit_launch_wrapper=emit_launch_wrappers))
    return "\n".join(parts)
