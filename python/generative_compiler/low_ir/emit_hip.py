"""AMD ROCm / HIP C++ code emitter for ``generative_compiler.low_ir``.

Translates verified, legalized :class:`~generative_compiler.low_ir.ir.KernelFunc`
and :class:`~generative_compiler.low_ir.ir.LowIrModule` trees into standalone
AMD HIP C++ source (supporting both 64-lane CDNA wavefronts such as MI300X and
32-lane RDNA3 wavefronts), with optional ``extern "C"`` launch wrappers using
``hipLaunchKernelGGL`` and ``hipDeviceSynchronize()``.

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
from .mma import MMA_HIP_CDNA_F16

# ---------------------------------------------------------------------------
# AMD Hardware Capability Presets
# ---------------------------------------------------------------------------

AMD_MI300X_CAPABILITIES = TargetCapabilities(
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=True,
    supports_shared_memory=True,
    max_shared_bytes=65536,
    supports_subgroup_reduce=True,
    subgroup_size=64,
    supports_async_copy=False,
    supports_mma=True,
    mma_shapes=(MMA_HIP_CDNA_F16,),
    supports_atomics_f32=True,
    supports_atomics_f64=True,
    max_workgroup_size=1024,
    max_vec_width=4,
)

AMD_RDNA3_CAPABILITIES = TargetCapabilities(
    supports_fp64=True,
    supports_fp16=True,
    supports_bf16=True,
    supports_shared_memory=True,
    max_shared_bytes=65536,
    supports_subgroup_reduce=True,
    subgroup_size=32,
    supports_async_copy=False,
    supports_mma=False,
    mma_shapes=(),
    supports_atomics_f32=True,
    supports_atomics_f64=False,
    max_workgroup_size=1024,
    max_vec_width=4,
)

_HIP_TYPES: dict[ScalarType, str] = {
    "f16": "__half",
    "bf16": "hip_bfloat16",
    "f32": "float",
    "f64": "double",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "bool": "bool",
}

_HIP_MATH_F32: dict[str, str] = {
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

_HIP_MATH_F64: dict[str, str] = {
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


def _hip_type(dt: ScalarType) -> str:
    return _HIP_TYPES[dt]


def _hip_const(c: Const) -> str:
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
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    if dt == "f32":
        return f"{s}f"
    if dt == "f64":
        return s
    return f"static_cast<{_hip_type(dt)}>({s}f)"


def _hip_intrinsic(intr: IntrinsicIdx, wavefront_size: int) -> str:
    ax = ("x", "y", "z")[intr.axis]
    ht = _hip_type(intr.dtype)
    if intr.kind == "thread_id":
        return f"static_cast<{ht}>(threadIdx.{ax})"
    if intr.kind == "block_id":
        return f"static_cast<{ht}>(blockIdx.{ax})"
    if intr.kind == "block_dim":
        return f"static_cast<{ht}>(blockDim.{ax})"
    if intr.kind == "grid_dim":
        return f"static_cast<{ht}>(gridDim.{ax})"
    if intr.kind == "lane_id":
        return f"static_cast<{ht}>(threadIdx.x & {wavefront_size - 1})"
    if intr.kind == "warp_id":
        shift = 6 if wavefront_size == 64 else 5
        return f"static_cast<{ht}>(threadIdx.x >> {shift})"
    return (
        f"(static_cast<{ht}>(blockIdx.{ax}) * static_cast<{ht}>(blockDim.{ax}) + "
        f"static_cast<{ht}>(threadIdx.{ax}))"
    )


def _emit_expr(expr: Expr, wavefront_size: int) -> str:
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        return _hip_const(expr)
    if isinstance(expr, IntrinsicIdx):
        return _hip_intrinsic(expr, wavefront_size)
    if isinstance(expr, UnaryOp):
        inner = _emit_expr(expr.operand, wavefront_size)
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
        raise ValueError(f"unsupported HIP UnaryOp: {expr.op!r}")
    if isinstance(expr, BinaryOp):
        lhs = _emit_expr(expr.lhs, wavefront_size)
        rhs = _emit_expr(expr.rhs, wavefront_size)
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
        a = _emit_expr(expr.a, wavefront_size)
        b = _emit_expr(expr.b, wavefront_size)
        c = _emit_expr(expr.c, wavefront_size)
        if expr.rounding == "rn":
            fn = "__fmaf_rn" if expr.dtype == "f32" else "__fma_rn"
        else:
            fn = "fmaf" if expr.dtype == "f32" else "fma"
        return f"{fn}({a}, {b}, {c})"
    if isinstance(expr, SelectOp):
        c = _emit_expr(expr.cond, wavefront_size)
        t = _emit_expr(expr.true_val, wavefront_size)
        f = _emit_expr(expr.false_val, wavefront_size)
        return f"(({c}) ? ({t}) : ({f}))"
    if isinstance(expr, CastOp):
        inner = _emit_expr(expr.value, wavefront_size)
        if expr.rounding == "rn":
            if expr.value.dtype == "f64" and expr.dtype == "f32":
                return f"__double2float_rn({inner})"
            if expr.value.dtype == "f32" and expr.dtype == "f16":
                return f"__float2half_rn({inner})"
            if expr.value.dtype == "f16" and expr.dtype == "f32":
                return f"__half2float({inner})"
        return f"static_cast<{_hip_type(expr.dtype)}>({inner})"
    if isinstance(expr, BitCastOp):
        inner = _emit_expr(expr.value, wavefront_size)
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
            return f"static_cast<{_hip_type(dst_dt)}>(__double_as_longlong({inner}))"
        if src_dt in ("u64", "i64") and dst_dt == "f64":
            return f"__longlong_as_double(static_cast<long long>({inner}))"
        return f"static_cast<{_hip_type(dst_dt)}>({inner})"
    if isinstance(expr, IsNull):
        return f"({expr.buf} == nullptr)"
    if isinstance(expr, MathCall):
        if expr.fn in ("min", "max") and not is_float_type(expr.dtype):
            a0 = _emit_expr(expr.args[0], wavefront_size)
            a1 = _emit_expr(expr.args[1], wavefront_size)
            cmp_op = "<" if expr.fn == "min" else ">"
            return f"((({a0}) {cmp_op} ({a1})) ? ({a0}) : ({a1}))"
        table = _HIP_MATH_F64 if expr.dtype == "f64" else _HIP_MATH_F32
        fn = table.get(expr.fn)
        if fn is None:
            raise ValueError(f"unsupported HIP MathCall: {expr.fn!r}")
        args = ", ".join(_emit_expr(a, wavefront_size) for a in expr.args)
        return f"{fn}({args})"
    if isinstance(expr, Load):
        idx = _emit_expr(expr.index, wavefront_size)
        if expr.readonly_cache and expr.memspace == "global":
            return f"__ldg(&{expr.buf}[{idx}])"
        return f"{expr.buf}[{idx}]"
    if isinstance(expr, VectorLoad):
        idx = _emit_expr(expr.index, wavefront_size)
        vtype = f"{_hip_type(expr.dtype)}{expr.lanes}"
        ptr = f"reinterpret_cast<const {vtype}*>(&{expr.buf}[{idx}])"
        return f"__ldg({ptr})" if expr.readonly_cache else f"(*({ptr}))"
    raise TypeError(f"unsupported Expr node: {type(expr).__name__}")


def _emit_stmts(
    stmts: typing.Sequence[Stmt],
    indent: str,
    out: list[str],
    wavefront_size: int,
) -> None:
    for st in stmts:
        if isinstance(st, Let):
            out.append(
                f"{indent}const {_hip_type(st.dtype)} {st.name} = "
                f"{_emit_expr(st.value, wavefront_size)};"
            )
        elif isinstance(st, DeclVar):
            if st.init is None:
                out.append(f"{indent}{_hip_type(st.dtype)} {st.name};")
            else:
                out.append(
                    f"{indent}{_hip_type(st.dtype)} {st.name} = "
                    f"{_emit_expr(st.init, wavefront_size)};"
                )
        elif isinstance(st, DeclArray):
            ht = _hip_type(st.dtype)
            out.append(f"{indent}{ht} {st.name}[{st.num_elems}];")
            if st.init is not None:
                if isinstance(st.init, Const):
                    init_e = _hip_const(st.init)
                else:
                    init_e = f"_da_init_{st.name}"
                    out.append(
                        f"{indent}const {ht} {init_e} = "
                        f"{_emit_expr(st.init, wavefront_size)};"
                    )
                out.append(f"{indent}#pragma unroll")
                out.append(
                    f"{indent}for (int _da_i = 0; _da_i < {st.num_elems}; ++_da_i) "
                    f"{{ {st.name}[_da_i] = {init_e}; }}"
                )
        elif isinstance(st, Assign):
            out.append(
                f"{indent}{st.name} {st.op} {_emit_expr(st.value, wavefront_size)};"
            )
        elif isinstance(st, Store):
            out.append(
                f"{indent}{st.buf}[{_emit_expr(st.index, wavefront_size)}] = "
                f"{_emit_expr(st.value, wavefront_size)};"
            )
        elif isinstance(st, VectorLoadUnpack):
            lanes = len(st.dst_names)
            cty = _hip_type(st.dtype)
            vty = f"{cty}{lanes}"
            idx = _emit_expr(st.index, wavefront_size)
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
            idx_e = _emit_expr(st.index, wavefront_size)
            vals_e = [_emit_expr(v, wavefront_size) for v in st.values]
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
                f"{indent}atomicAdd(&{st.buf}[{_emit_expr(st.index, wavefront_size)}], "
                f"{_emit_expr(st.value, wavefront_size)});"
            )
        elif isinstance(st, AtomicOp):
            idx_e = _emit_expr(st.index, wavefront_size)
            val_e = _emit_expr(st.value, wavefront_size)
            if st.op == "cas":
                assert st.compare is not None
                cmp_e = _emit_expr(st.compare, wavefront_size)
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
            pred_e = _emit_expr(st.pred, wavefront_size)
            if st.width == 32:
                out.append(
                    f"{indent}{st.dst} = static_cast<uint32_t>((__ballot({pred_e}) >> "
                    "((static_cast<int>(threadIdx.x) & (warpSize - 1)) & ~31)) & 0xFFFFFFFFull);"
                )
            else:
                mask_w = (1 << st.width) - 1
                out.append(
                    f"{indent}{st.dst} = static_cast<uint32_t>(((__ballot({pred_e}) >> "
                    f"((static_cast<int>(threadIdx.x) & (warpSize - 1)) & ~({st.width} - 1))) & {mask_w}ull) "
                    f"<< ((static_cast<int>(threadIdx.x) & 31) & ~({st.width} - 1)));"
                )
        elif isinstance(st, WarpShuffle):
            shfl_fn = {
                "idx": "__shfl",
                "down": "__shfl_down",
                "up": "__shfl_up",
                "xor": "__shfl_xor",
            }[st.op]
            out.append(
                f"{indent}{st.dst} = {shfl_fn}({_emit_expr(st.src, wavefront_size)}, "
                f"{_emit_expr(st.lane_or_mask, wavefront_size)}, {st.width});"
            )
        elif isinstance(st, WarpVote):
            pred_e = _emit_expr(st.pred, wavefront_size)
            mask_w = (1 << st.width) - 1
            sub_e = (
                f"((__ballot({pred_e}) >> "
                f"((static_cast<int>(threadIdx.x) & (warpSize - 1)) & ~({st.width} - 1))) & {mask_w}ull)"
            )
            if st.op == "any":
                out.append(f"{indent}{st.dst} = ({sub_e} != 0ull);")
            else:
                out.append(f"{indent}{st.dst} = ({sub_e} == {mask_w}ull);")
        elif isinstance(st, WarpScan):
            ht = _hip_type(st.dtype)
            out.append(f"{indent}{{")
            out.append(f"{indent}  {ht} _ws_v = {st.src};")
            out.append(
                f"{indent}  const int _ws_lane = static_cast<int>(threadIdx.x) & ({st.width} - 1);"
            )
            out.append(
                f"{indent}  for (int _ws_off = 1; _ws_off < {st.width}; _ws_off <<= 1) {{"
            )
            out.append(
                f"{indent}    const {ht} _ws_n = __shfl_up(_ws_v, _ws_off, {st.width});"
            )
            out.append(f"{indent}    if (_ws_lane >= _ws_off) _ws_v += _ws_n;")
            out.append(f"{indent}  }}")
            if st.op == "exclusive_sum":
                out.append(
                    f"{indent}  const {ht} _ws_prev = __shfl_up(_ws_v, 1, {st.width});"
                )
                out.append(
                    f"{indent}  {st.dst} = (_ws_lane == 0) ? static_cast<{ht}>(0) : _ws_prev;"
                )
            else:
                out.append(f"{indent}  {st.dst} = _ws_v;")
            out.append(f"{indent}}}")
        elif isinstance(st, BreakStmt):
            out.append(f"{indent}break;")
        elif isinstance(st, ReturnStmt):
            out.append(f"{indent}return;")
        elif isinstance(st, ForLoop):
            vt = _hip_type(st.var_dtype)
            if st.parallel == "grid_stride":
                start_e = _emit_expr(st.start, wavefront_size)
                stop_e = _emit_expr(st.stop, wavefront_size)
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
                    f"{indent}for ({vt} {st.var} = {_emit_expr(st.start, wavefront_size)}; "
                    f"{st.var} < {_emit_expr(st.stop, wavefront_size)}; "
                    f"{st.var} += {_emit_expr(st.step, wavefront_size)}) {{"
                )
            _emit_stmts(st.body, indent + "  ", out, wavefront_size)
            out.append(f"{indent}}}")
        elif isinstance(st, IfStmt):
            out.append(f"{indent}if ({_emit_expr(st.cond, wavefront_size)}) {{")
            _emit_stmts(st.then_body, indent + "  ", out, wavefront_size)
            if st.else_body:
                out.append(f"{indent}}} else {{")
                _emit_stmts(st.else_body, indent + "  ", out, wavefront_size)
            out.append(f"{indent}}}")
        elif isinstance(st, WhileLoop):
            out.append(f"{indent}while ({_emit_expr(st.cond, wavefront_size)}) {{")
            _emit_stmts(st.body, indent + "  ", out, wavefront_size)
            out.append(f"{indent}}}")
        elif isinstance(st, Barrier):
            if st.kind == "block_sync":
                out.append(f"{indent}__syncthreads();")
            elif st.kind == "warp_sync":
                out.append(f"{indent}__builtin_amdgcn_wave_barrier();")
            else:
                out.append(f"{indent}// barrier({st.kind}) is a no-op on HIP")
        elif isinstance(st, WarpReduce):
            # HIP __shfl_down operates directly on wavefront lanes without a warp-mask arg.
            out.append(f"{indent}{st.dst} = {st.src};")
            out.append(
                f"{indent}for (int _w_off = {st.width // 2}; _w_off > 0; _w_off >>= 1) {{"
            )
            out.append(
                f"{indent}  const {_hip_type(st.dtype)} _w_other = "
                f"__shfl_down({st.dst}, _w_off, {st.width});"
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
                f"{indent}{st.dst_shared}[{_emit_expr(st.dst_index, wavefront_size)}] = "
                f"{st.src_global}[{_emit_expr(st.src_index, wavefront_size)}];"
            )
        elif isinstance(st, Comment):
            out.append(f"{indent}// {st.text}")
        elif isinstance(st, RawStmt) and ("hip" in st.targets or "rocm" in st.targets):
            for line in st.code.splitlines():
                out.append(f"{indent}{line}")


def _format_hip_param(p: BufferParam | ScalarParam) -> str:
    if isinstance(p, BufferParam):
        const_q = "const " if p.readonly else ""
        restr = " __restrict__" if p.restrict else ""
        return f"{const_q}{_hip_type(p.dtype)}*{restr} {p.name}"
    return f"{_hip_type(p.dtype)} {p.name}"


def emit_hip_kernel(
    kernel: KernelFunc,
    *,
    wavefront_size: int = 64,
    emit_launch_wrapper: bool = False,
    static_linkage: bool = False,
) -> str:
    """Emit one ``KernelFunc`` as an AMD HIP ``__global__`` kernel."""
    if wavefront_size not in (32, 64):
        raise ValueError(
            f"HIP wavefront_size must be 32 (RDNA) or 64 (CDNA), got {wavefront_size}"
        )
    out: list[str] = []
    if kernel.doc:
        out.append(f"// {kernel.doc}")
    lb = ""
    if kernel.launch_bounds is not None:
        if len(kernel.launch_bounds) == 1:
            lb = f"__launch_bounds__({kernel.launch_bounds[0]}) "
        else:
            lb = f"__launch_bounds__({kernel.launch_bounds[0]}, {kernel.launch_bounds[1]}) "
    linkage = "static " if static_linkage else ""
    params_str = ", ".join(_format_hip_param(p) for p in kernel.params)
    out.append(f"{linkage}__global__ {lb}void {kernel.name}({params_str}) {{")
    for sb in kernel.shared_buffers:
        if sb.dynamic:
            out.append(f"  extern __shared__ {_hip_type(sb.dtype)} {sb.name}[];")
        else:
            out.append(
                f"  __shared__ alignas({sb.align}) {_hip_type(sb.dtype)} {sb.name}[{sb.num_elems}];"
            )
    _emit_stmts(kernel.body, "  ", out, wavefront_size)
    out.append("}")
    if emit_launch_wrapper:
        wx, wy, wz = kernel.workgroup_size
        arg_names = ", ".join(p.name for p in kernel.params)
        launch_args = f", {arg_names}" if arg_names else ""
        if kernel.grid_dims is not None:
            gx_e, gy_e, gz_e = (_emit_expr(d, wavefront_size) for d in kernel.grid_dims)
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
            out.append(
                f"  hipLaunchKernelGGL({kernel.name}, _grid, _block, 0, 0{launch_args});"
            )
            out.append("  const hipError_t _err = hipDeviceSynchronize();")
            out.append("  return (_err == hipSuccess) ? 0 : static_cast<int>(_err);")
            out.append("}")
        else:
            tpb = wx
            wrap_params = ", ".join(
                [*(_format_hip_param(p) for p in kernel.params), "int64_t _grid_elems"]
            )
            out.append("")
            out.append(f'extern "C" int launch_{kernel.name}({wrap_params}) {{')
            out.append("  if (_grid_elems <= 0) return 0;")
            out.append(
                f"  const unsigned int _blocks = static_cast<unsigned int>((_grid_elems + {tpb - 1}) / {tpb});"
            )
            out.append(
                f"  hipLaunchKernelGGL({kernel.name}, dim3(_blocks), dim3({tpb}u), 0, 0{launch_args});"
            )
            out.append("  const hipError_t _err = hipDeviceSynchronize();")
            out.append("  return (_err == hipSuccess) ? 0 : static_cast<int>(_err);")
            out.append("}")
    return "\n".join(out) + "\n"


def emit_hip_module(
    module: LowIrModule,
    *,
    standalone: bool = True,
    wavefront_size: int = 64,
    emit_launch_wrappers: bool = False,
) -> str:
    """Emit a full ``LowIrModule`` as standalone AMD HIP C++ source."""
    parts: list[str] = []
    if standalone:
        parts.append(
            f"// Auto-generated from generative_compiler.low_ir (AMD HIP target, wavefront={wavefront_size})\n"
            "#include <cmath>\n"
            "#include <cstdint>\n"
            "#include <hip/hip_runtime.h>\n"
        )
    if module.helper_code:
        parts.append(module.helper_code.rstrip() + "\n")
    for k in module.kernels:
        parts.append(
            emit_hip_kernel(
                k,
                wavefront_size=wavefront_size,
                emit_launch_wrapper=emit_launch_wrappers,
            )
        )
    return "\n".join(parts)
