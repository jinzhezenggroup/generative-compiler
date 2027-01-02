"""Verified, optimized ``low_ir`` WGSL kernel builders for dynamic WebGPU steps.

Translates eligible materialized TensorIR steps inside
:mod:`generative_compiler.backends.webgpu.webgpu_emit` into typed
:class:`~generative_compiler.low_ir.ir.KernelFunc` trees, runs
:func:`~generative_compiler.low_ir.verify.verify_kernel` and
:func:`~generative_compiler.low_ir.passes.optimize_kernel` (algebraic
simplification, FMA contraction, LICM, CSE, DCE), and emits portable WebGPU 1.0
WGSL code via :func:`~generative_compiler.low_ir.emit_wgsl.emit_wgsl_kernel`.

Migrated shaders integrate directly into the ``main`` 3-storage-buffer WebGPU
module (``@group(0) @binding(0..3)`` for ``params``, ``weights_arena``,
``work_arena``, ``slot_meta``) while keeping the exact ``plan_json["dispatches"]``
entry-point and ``eval_<step>`` / ``gqc_step_<step>`` contract intact.

Supported production kernel families (``float32``, ``int64`` -> ``i32``, ``bool`` -> ``u32``):
1. Contiguous pointwise / unary / binary / fused elementwise chains (``add``,
   ``multiply``, ``divide``, ``exp``, ``expm1``, ``log``, ``log1p``, ``sqrt``,
   ``sin``, ``cos``, ``tanh``, ``floor``, ``round``, ``abs``, ``atan2``,
   comparisons, logical ops, ``where``, ``cast``, ``stop_gradient``, ``reshape``,
   and scalar/last-axis/axis-0 ``broadcast``).
2. Contiguous inner-axis FP32 reductions (``reduce``/``reduce_sum``/``reduce_max``/
   ``reduce_min`` over trailing contiguous axes, including fused virtual producer
   chains).

``float64`` (Dekker double-single ``vec2<f32>``) steps stay on the specialized
Dekker DS emitter in :mod:`webgpu_emit`.

This module is strictly stdlib-only (zero NumPy and zero CUDA imports).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction

from ...ir.dynamic_symbolic import SymDim, _sym_product
from ...low_ir.emit_wgsl import emit_wgsl_kernel
from ...low_ir.ir import (
    Assign,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    MathCall,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
)
from ...low_ir.passes import LowIrPassReport, optimize_kernel
from ...low_ir.verify import verify_kernel
from ..cpu.cpu_resident_emit import _accumulation_dtype

_WGSL_SUPPORTED_DTYPES: frozenset[str] = frozenset(("float32", "int64", "bool"))

_WGSL_UNARY_MATH_OPS: dict[str, str] = {
    "exp": "exp",
    "expm1": "expm1",
    "log": "log",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tanh": "tanh",
    "floor": "floor",
    "round": "round",
}

_WGSL_COMPARE_OPS: dict[str, str] = {
    "equal": "==",
    "not_equal": "!=",
    "greater": ">",
    "greater_equal": ">=",
    "less": "<",
    "less_equal": "<=",
}

_WGSL_POINTWISE_ROOT_OPS: frozenset[str] = frozenset(
    (
        "add",
        "multiply",
        "divide",
        "atan2",
        "abs",
        "fabs",
        "where",
        "cast",
        "stop_gradient",
        "logical_not",
        "logical_and",
        "logical_or",
        *_WGSL_UNARY_MATH_OPS.keys(),
        *_WGSL_COMPARE_OPS.keys(),
    )
)

_WGSL_REDUCE_OPS: frozenset[str] = frozenset(
    ("reduce", "reduce_sum", "reduce_max", "reduce_min")
)

_F32_MAX: float = 3.4028234663852886e38
_LOAD_PREFIX = "__gqc_in_"
_OUT_PREFIX = "__gqc_out_"


@dataclass(frozen=True)
class EmittedLowIrWgslKernel:
    """Verified, optimized ``low_ir`` WGSL compute kernel for one WebGPU step."""

    kernel_name: str
    wgsl_source: str
    read_roots: tuple[int, ...]
    pass_report: LowIrPassReport


def _tensor_dtype_to_wgsl_low_ir(dtype: str) -> ScalarType:
    """Map TensorIR dtype to the exact WGSL ``low_ir`` scalar type."""
    if dtype == "float32":
        return "f32"
    if dtype == "int64":
        return "i32"
    if dtype == "bool":
        return "bool"
    raise ValueError(f"unsupported WebGPU low_ir dtype: {dtype!r}")


def _wgsl_storage_type(dtype: str) -> ScalarType:
    """Return the storage/return ``low_ir`` scalar type used in ``webgpu_emit``."""
    if dtype == "float32":
        return "f32"
    if dtype == "int64":
        return "i32"
    if dtype == "bool":
        return "u32"
    raise ValueError(f"unsupported WebGPU storage dtype: {dtype!r}")


def _wgsl_fn_ret_type(dtype: str) -> str:
    return {"float32": "f32", "int64": "i32", "bool": "u32"}[dtype]


def _const_from_raw_wgsl(dtype: str, raw_val: typing.Any) -> Const:
    dt = _tensor_dtype_to_wgsl_low_ir(dtype)
    if dt == "bool":
        return Const(bool(raw_val), "bool")
    if dt == "i32":
        if isinstance(raw_val, tuple) and len(raw_val) == 2:
            return Const(int(Fraction(raw_val[0], raw_val[1])), "i32")
        return Const(int(raw_val), "i32")
    if isinstance(raw_val, tuple) and len(raw_val) == 2:
        return Const(float(Fraction(raw_val[0], raw_val[1])), "f32")
    return Const(float(raw_val), "f32")


def _coeff_fraction(raw: typing.Any) -> Fraction:
    if isinstance(raw, tuple) and len(raw) == 2:
        return Fraction(int(raw[0]), int(raw[1]))
    if isinstance(raw, Fraction):
        return raw
    return Fraction(raw)


def _rewrite_placeholder_loads(src: str) -> str:
    """Rewrite ``__gqc_in_<step>[u32(<idx>)]`` emitted by ``low_ir`` to ``read_<step>(u32(<idx>))``."""
    out: list[str] = []
    pos = 0
    n = len(src)
    plen = len(_LOAD_PREFIX)
    while pos < n:
        hit = src.find(_LOAD_PREFIX, pos)
        if hit < 0:
            out.append(src[pos:])
            break
        out.append(src[pos:hit])
        j = hit + plen
        while j < n and src[j].isdigit():
            j += 1
        step_str = src[hit + plen : j]
        if not step_str or j >= n or src[j] != "[":
            out.append(src[hit:j])
            pos = j
            continue
        depth = 0
        k = j
        while k < n:
            if src[k] == "[":
                depth += 1
            elif src[k] == "]":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        inner_idx = src[j + 1 : k]
        out.append(f"read_{step_str}({inner_idx})")
        pos = k + 1
    return "".join(out)


def _extract_low_ir_eval_body(
    standalone_wgsl: str,
    *,
    out_buf_name: str,
) -> str:
    """Extract the verified, optimized body inside the top-level ``_li_z < _params.u0`` guard."""
    z_decl = standalone_wgsl.find("let _li_z: u32 =")
    assert z_decl >= 0, f"missing _li_z binding in emitted WGSL:\n{standalone_wgsl}"
    start = standalone_wgsl.find("if (", z_decl)
    assert start >= 0, (
        f"missing low_ir bounds guard in emitted WGSL:\n{standalone_wgsl}"
    )
    brace = standalone_wgsl.index("{", start)
    depth = 0
    end = brace
    for idx in range(brace, len(standalone_wgsl)):
        ch = standalone_wgsl[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    raw_block = standalone_wgsl[brace + 1 : end]
    rewritten_lines: list[str] = []
    store_prefix = f"{out_buf_name}[u32(_li_z)] = "
    for line in raw_block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # Remove two spaces of outer indentation from the `if` block so body aligns inside `eval_<i>`.
        dedented = line[2:] if line.startswith("    ") else "  " + stripped
        dedented = dedented.replace("_params.", "params.")
        dedented = _rewrite_placeholder_loads(dedented)
        if store_prefix in dedented:
            rhs = dedented.split(store_prefix, 1)[1].rstrip(";")
            indent = dedented[: len(dedented) - len(dedented.lstrip())]
            rewritten_lines.append(f"{indent}return {rhs};")
        else:
            rewritten_lines.append(dedented)
    return "\n".join(rewritten_lines)


def _wrap_main_wgsl_kernel(
    step_idx: int,
    *,
    dtype: str,
    out_meta_idx: int,
    eval_body: str,
    doc: str,
) -> str:
    """Wrap the ``low_ir``-generated body into ``main``'s 3-storage-buffer WebGPU ABI."""
    ret_ty = _wgsl_fn_ret_type(dtype)
    if dtype in ("float32", "int64"):
        store_stmt = (
            f"  work_arena[slot_meta[{out_meta_idx}u] + z] = bitcast<u32>(out_v);"
        )
    else:
        store_stmt = f"  work_arena[slot_meta[{out_meta_idx}u] + z] = out_v;"
    ep = f"gqc_step_{step_idx}"
    return (
        f"// {doc}\n"
        f"fn eval_{step_idx}(_li_z: u32) -> {ret_ty} {{\n"
        f"{eval_body}\n"
        "}\n"
        "@compute @workgroup_size(128, 1, 1)\n"
        f"fn {ep}(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{\n"
        "  let z: u32 = (wg_id.y * params.u1 + wg_id.x) * 128u + lid.x;\n"
        "  if (z >= params.u0) { return; }\n"
        f"  let out_v: {ret_ty} = eval_{step_idx}(z);\n"
        f"{store_stmt}\n"
        "}\n"
    )


class _WgslExprLowerer:
    """Lower a fusible virtual TensorIR expression DAG into WebGPU ``low_ir`` AST."""

    def __init__(
        self,
        plan: typing.Any,
        sym_shapes: list[tuple[SymDim, ...]],
        uniform_constants: typing.Mapping[int, typing.Any],
    ) -> None:
        self.plan = plan
        self.sym_shapes = sym_shapes
        self.uniform_constants = uniform_constants
        self.leaf_bufs: dict[int, tuple[str, ScalarType]] = {}
        self._var_counter: int = 0
        self._memo: dict[tuple[int, Expr], Expr] = {}
        self._use_counts: dict[int, int] = {}

    def _fresh(self, prefix: str = "_li_v") -> str:
        name = f"{prefix}{self._var_counter}"
        self._var_counter += 1
        return name

    def _broadcast_index_kind(self, step_idx: int) -> tuple[str, int] | None:
        step = self.plan.steps[step_idx]
        ch = step.inputs[0]
        src_sym = self.sym_shapes[ch]
        dst_sym = self.sym_shapes[step_idx]
        axes = tuple(step.node.attrs["axes"])
        if len(src_sym) == 0 or all(d.is_static and d.factor == 1 for d in src_sym):
            return ("scalar", 0)
        if (
            len(src_sym) == 1
            and axes == (len(dst_sym) - 1,)
            and src_sym[0].is_static
            and src_sym[0].factor > 0
        ):
            return ("mod", int(src_sym[0].factor))
        if len(src_sym) == 1 and axes == (0,):
            inner = _sym_product(dst_sym[1:])
            if inner.is_static and inner.factor > 0:
                return ("div", int(inner.factor))
        return None

    def count_uses(self, step_idx: int, *, is_root: bool = False) -> bool:
        step = self.plan.steps[step_idx]
        node = step.node
        if node.spec.dtype not in _WGSL_SUPPORTED_DTYPES:
            return False
        if step_idx in self.uniform_constants:
            return True
        if not is_root and not step.virtual:
            return True
        self._use_counts[step_idx] = self._use_counts.get(step_idx, 0) + 1
        if self._use_counts[step_idx] > 1:
            return True

        op = node.op
        if op in _WGSL_POINTWISE_ROOT_OPS:
            return all(self.count_uses(ch) for ch in step.inputs)
        if op == "reshape":
            return self.count_uses(step.inputs[0])
        if op == "broadcast":
            if not self._broadcast_index_kind(step_idx):
                return False
            return self.count_uses(step.inputs[0])
        return False

    def _leaf_load(self, step_idx: int, idx_expr: Expr, stmts: list[Stmt]) -> Expr:
        dtype = self.plan.steps[step_idx].node.spec.dtype
        stor_dt = _wgsl_storage_type(dtype)
        bname = f"{_LOAD_PREFIX}{step_idx}"
        self.leaf_bufs[step_idx] = (bname, stor_dt)
        raw = Load(bname, idx_expr, stor_dt)
        if dtype == "bool":
            return self._bind(
                BinaryOp("!=", raw, Const(0, "u32"), "bool"), "bool", stmts
            )
        return self._bind(raw, stor_dt, stmts)

    def _bind(self, expr: Expr, dt: ScalarType, stmts: list[Stmt]) -> Expr:
        if isinstance(expr, (Var, Const)):
            return expr
        nm = self._fresh()
        stmts.append(Let(nm, dt, expr))
        return Var(nm, dt)

    def lower(
        self,
        step_idx: int,
        idx_expr: Expr,
        stmts: list[Stmt],
        *,
        is_root: bool = False,
        inline_mul: bool = False,
    ) -> Expr:
        step = self.plan.steps[step_idx]
        node = step.node
        dtype = node.spec.dtype
        dt = _tensor_dtype_to_wgsl_low_ir(dtype)

        if step_idx in self.uniform_constants:
            return _const_from_raw_wgsl(dtype, self.uniform_constants[step_idx])
        if not is_root and not step.virtual:
            return self._leaf_load(step_idx, idx_expr, stmts)

        key = (step_idx, idx_expr)
        if not inline_mul and key in self._memo:
            return self._memo[key]

        op = node.op
        args = step.inputs
        res: Expr

        if op in ("stop_gradient", "reshape"):
            res = self.lower(args[0], idx_expr, stmts)
        elif op == "broadcast":
            kind = self._broadcast_index_kind(step_idx)
            assert kind is not None
            mode, val = kind
            if mode == "scalar":
                ch_idx: Expr = Const(0, "u32")
            elif mode == "mod":
                ch_idx = BinaryOp("%", idx_expr, Const(val, "u32"), "u32")
            else:
                ch_idx = BinaryOp("/", idx_expr, Const(val, "u32"), "u32")
            res = self.lower(args[0], ch_idx, stmts)
        elif op == "cast":
            src_dtype = self.plan.steps[args[0]].node.spec.dtype
            v = self.lower(args[0], idx_expr, stmts)
            if src_dtype == dtype:
                res = v
            elif dtype == "bool":
                z = Const(0.0, "f32") if src_dtype == "float32" else Const(0, "i32")
                res = self._bind(BinaryOp("!=", v, z, "bool"), "bool", stmts)
            elif src_dtype == "bool":
                one_c = Const(1.0, "f32") if dtype == "float32" else Const(1, "i32")
                zero_c = Const(0.0, "f32") if dtype == "float32" else Const(0, "i32")
                res = self._bind(SelectOp(v, one_c, zero_c, dt), dt, stmts)
            else:
                res = self._bind(CastOp(v, dt), dt, stmts)
        elif op == "where":
            cond = self.lower(args[0], idx_expr, stmts)
            tv = self.lower(args[1], idx_expr, stmts)
            fv = self.lower(args[2], idx_expr, stmts)
            res = self._bind(SelectOp(cond, tv, fv, dt), dt, stmts)
        elif op in _WGSL_COMPARE_OPS:
            lhs = self.lower(args[0], idx_expr, stmts)
            rhs = self.lower(args[1], idx_expr, stmts)
            res = self._bind(
                BinaryOp(_WGSL_COMPARE_OPS[op], lhs, rhs, "bool"), "bool", stmts
            )
        elif op == "logical_not":
            v = self.lower(args[0], idx_expr, stmts)
            res = self._bind(UnaryOp("not", v, "bool"), "bool", stmts)
        elif op in ("logical_and", "logical_or"):
            lhs = self.lower(args[0], idx_expr, stmts)
            rhs = self.lower(args[1], idx_expr, stmts)
            sym = "&&" if op == "logical_and" else "||"
            res = self._bind(BinaryOp(sym, lhs, rhs, "bool"), "bool", stmts)
        elif op == "multiply":
            lhs = self.lower(args[0], idx_expr, stmts)
            rhs = self.lower(args[1], idx_expr, stmts)
            prod_expr = BinaryOp("*", lhs, rhs, dt)
            if inline_mul and self._use_counts.get(step_idx, 0) <= 1:
                return prod_expr
            res = self._bind(prod_expr, dt, stmts)
        elif op == "add":
            # Build algebraic BinaryOp("+") tree with inline single-use multiplies
            # so low_ir's optimize_kernel contracts a * b + c -> FmaOp (WGSL fma).
            terms: list[Expr] = []
            for ch, raw_c in zip(args, node.attrs["coefficients"], strict=True):
                frac = _coeff_fraction(raw_c)
                ch_step = self.plan.steps[ch]
                can_inline = (
                    dtype == "float32"
                    and ch_step.virtual
                    and ch not in self.uniform_constants
                    and ch_step.node.op == "multiply"
                    and self._use_counts.get(ch, 0) <= 1
                )
                val_e = self.lower(ch, idx_expr, stmts, inline_mul=can_inline)
                if frac == 1:
                    terms.append(val_e)
                elif frac == -1:
                    if isinstance(val_e, BinaryOp) and val_e.op == "*":
                        terms.append(
                            BinaryOp("*", UnaryOp("neg", val_e.lhs, dt), val_e.rhs, dt)
                        )
                    else:
                        terms.append(UnaryOp("neg", val_e, dt))
                else:
                    c_lit = (
                        Const(float(frac), "f32")
                        if dt == "f32"
                        else Const(int(frac), "i32")
                    )
                    terms.append(BinaryOp("*", c_lit, val_e, dt))
            acc_e = terms[0]
            for t in terms[1:]:
                acc_e = BinaryOp("+", acc_e, t, dt)
            res = self._bind(acc_e, dt, stmts)
        elif op == "divide":
            num = self.lower(args[0], idx_expr, stmts)
            den = self.lower(args[1], idx_expr, stmts)
            if dt == "f32":
                res = self._bind(
                    SelectOp(
                        BinaryOp("==", den, Const(0.0, "f32"), "bool"),
                        Const(0.0, "f32"),
                        BinaryOp("/", num, den, "f32"),
                        "f32",
                    ),
                    "f32",
                    stmts,
                )
            else:
                safe_den = self._bind(
                    SelectOp(
                        BinaryOp("==", den, Const(0, "i32"), "bool"),
                        Const(1, "i32"),
                        den,
                        "i32",
                    ),
                    "i32",
                    stmts,
                )
                res = self._bind(
                    SelectOp(
                        BinaryOp("==", den, Const(0, "i32"), "bool"),
                        Const(0, "i32"),
                        BinaryOp("/", num, safe_den, "i32"),
                        "i32",
                    ),
                    "i32",
                    stmts,
                )
        elif op in ("abs", "fabs"):
            v = self.lower(args[0], idx_expr, stmts)
            res = self._bind(UnaryOp("abs", v, dt), dt, stmts)
        elif op == "atan2":
            yv = self.lower(args[0], idx_expr, stmts)
            xv = self.lower(args[1], idx_expr, stmts)
            res = self._bind(MathCall("atan2", (yv, xv), "f32"), "f32", stmts)
        elif op in _WGSL_UNARY_MATH_OPS:
            xv = self.lower(args[0], idx_expr, stmts)
            fn = _WGSL_UNARY_MATH_OPS[op]
            if op == "sqrt":
                arg = MathCall("max", (xv, Const(0.0, "f32")), "f32")
                res = self._bind(MathCall("sqrt", (arg,), "f32"), "f32", stmts)
            elif op == "log":
                arg = MathCall("max", (xv, Const(1.0e-30, "f32")), "f32")
                res = self._bind(MathCall("log", (arg,), "f32"), "f32", stmts)
            elif op == "tanh":
                lo = MathCall("max", (xv, Const(-20.0, "f32")), "f32")
                hi = MathCall("min", (lo, Const(20.0, "f32")), "f32")
                res = self._bind(MathCall("tanh", (hi,), "f32"), "f32", stmts)
            else:
                res = self._bind(MathCall(fn, (xv,), "f32"), "f32", stmts)
        else:
            raise ValueError(f"unexpected op in _WgslExprLowerer: {op!r}")

        self._memo[key] = res
        return res


def _build_grid_header() -> Let:
    """Build 2D-grid linear invocation index ``_li_z`` matching ``webgpu_emit``."""
    wg_lin = BinaryOp(
        "+",
        BinaryOp(
            "*",
            IntrinsicIdx("block_id", 1, "u32"),
            Var("u1", "u32"),
            "u32",
        ),
        IntrinsicIdx("block_id", 0, "u32"),
        "u32",
    )
    return Let(
        "_li_z",
        "u32",
        BinaryOp(
            "+",
            BinaryOp("*", wg_lin, Const(128, "u32"), "u32"),
            IntrinsicIdx("thread_id", 0, "u32"),
            "u32",
        ),
    )


def _try_emit_pointwise_wgsl(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    out_meta_idx: int,
) -> EmittedLowIrWgslKernel | None:
    step = plan.steps[step_idx]
    node = step.node
    if node.op not in _WGSL_POINTWISE_ROOT_OPS:
        return None
    dtype = node.spec.dtype
    if dtype not in _WGSL_SUPPORTED_DTYPES:
        return None

    lowerer = _WgslExprLowerer(plan, sym_shapes, uniform_constants)
    if not lowerer.count_uses(step_idx, is_root=True):
        return None

    body_stmts: list[Stmt] = []
    res_expr = lowerer.lower(step_idx, Var("_li_z", "u32"), body_stmts, is_root=True)
    out_stor_dt = _wgsl_storage_type(dtype)
    if dtype == "bool":
        store_val: Expr = SelectOp(res_expr, Const(1, "u32"), Const(0, "u32"), "u32")
    else:
        store_val = res_expr

    out_buf_name = f"{_OUT_PREFIX}{step_idx}"
    body_stmts.append(Store(out_buf_name, Var("_li_z", "u32"), store_val))

    params: list[KernelParam] = [
        BufferParam(bname, bdt, readonly=True)
        for bname, bdt in lowerer.leaf_bufs.values()
    ]
    params.append(BufferParam(out_buf_name, out_stor_dt, readonly=False))
    params.append(ScalarParam("u0", "u32"))
    params.append(ScalarParam("u1", "u32"))

    ep = f"gqc_step_{step_idx}"
    kernel = KernelFunc(
        name=ep,
        params=tuple(params),
        body=(
            Comment(f"WebGPU low_ir pointwise step {step_idx} ({node.op})"),
            _build_grid_header(),
            IfStmt(
                BinaryOp("<", Var("_li_z", "u32"), Var("u0", "u32"), "bool"),
                then_body=tuple(body_stmts),
            ),
        ),
        workgroup_size=(128, 1, 1),
        doc=f"Verified low_ir WebGPU pointwise kernel for step {step_idx} ({node.op})",
    )
    verify_kernel(kernel)
    opt_kernel, report = optimize_kernel(kernel)
    verify_kernel(opt_kernel)
    standalone_wgsl = emit_wgsl_kernel(opt_kernel)
    eval_body = _extract_low_ir_eval_body(standalone_wgsl, out_buf_name=out_buf_name)
    wgsl_src = _wrap_main_wgsl_kernel(
        step_idx,
        dtype=dtype,
        out_meta_idx=out_meta_idx,
        eval_body=eval_body,
        doc=f"Auto-generated via generative_compiler.low_ir (WebGPU WGSL): {ep}",
    )
    return EmittedLowIrWgslKernel(
        kernel_name=ep,
        wgsl_source=wgsl_src,
        read_roots=tuple(sorted(lowerer.leaf_bufs.keys())),
        pass_report=report,
    )


def _try_emit_inner_reduce_wgsl(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    out_meta_idx: int,
) -> EmittedLowIrWgslKernel | None:
    step = plan.steps[step_idx]
    node = step.node
    if node.op not in _WGSL_REDUCE_OPS:
        return None
    dtype = node.spec.dtype
    if dtype != "float32" or _accumulation_dtype(plan, step_idx) != "float32":
        return None

    if node.op == "reduce_sum":
        red_kind = "sum"
    elif node.op == "reduce_max":
        red_kind = "max"
    elif node.op == "reduce_min":
        red_kind = "min"
    else:
        red_kind = str(node.attrs.get("kind", "sum"))
    if red_kind not in ("sum", "max", "min"):
        return None

    child = step.inputs[0]
    src_sym = sym_shapes[child]
    rank = len(src_sym)
    red_axes = tuple(sorted(int(ax) for ax in node.attrs["axes"]))
    if not red_axes:
        return None
    k = rank - len(red_axes)
    if red_axes != tuple(range(k, rank)):
        return None
    if any(src_sym[ax].is_static and src_sym[ax].factor == 0 for ax in red_axes):
        return None

    lowerer = _WgslExprLowerer(plan, sym_shapes, uniform_constants)
    if not lowerer.count_uses(child, is_root=False):
        return None

    inner_dim = _sym_product(src_sym[k:])
    uses_slot_meta = False
    if inner_dim.is_static:
        inner_expr: Expr = Const(int(inner_dim.factor), "u32")
    else:
        assert inner_dim.sym is not None
        uses_slot_meta = True
        sid = sym_ids[inner_dim.sym]
        sym_load: Expr = Load("slot_meta", Const(sid, "u32"), "u32")
        if inner_dim.factor == 1:
            inner_expr = sym_load
        else:
            inner_expr = BinaryOp(
                "*", Const(int(inner_dim.factor), "u32"), sym_load, "u32"
            )

    inner_body: list[Stmt] = [
        Let(
            "_li_idx",
            "u32",
            BinaryOp("+", Var("_li_base", "u32"), Var("_li_r", "u32"), "u32"),
        ),
    ]
    val_expr = lowerer.lower(child, Var("_li_idx", "u32"), inner_body, is_root=False)
    if red_kind == "sum":
        init_c = Const(0.0, "f32")
        inner_body.append(Assign("_li_acc", val_expr, "+="))
    elif red_kind == "max":
        init_c = Const(-_F32_MAX, "f32")
        inner_body.append(
            Assign(
                "_li_acc",
                MathCall("max", (Var("_li_acc", "f32"), val_expr), "f32"),
                "=",
            )
        )
    else:
        init_c = Const(_F32_MAX, "f32")
        inner_body.append(
            Assign(
                "_li_acc",
                MathCall("min", (Var("_li_acc", "f32"), val_expr), "f32"),
                "=",
            )
        )

    out_buf_name = f"{_OUT_PREFIX}{step_idx}"
    body_stmts: list[Stmt] = []
    if uses_slot_meta:
        body_stmts.append(Let("_li_inner", "u32", inner_expr))
        stop_expr: Expr = Var("_li_inner", "u32")
    else:
        stop_expr = inner_expr
    body_stmts.extend(
        [
            Let(
                "_li_base", "u32", BinaryOp("*", Var("_li_z", "u32"), stop_expr, "u32")
            ),
            DeclVar("_li_acc", "f32", init_c),
            ForLoop(
                var="_li_r",
                start=Const(0, "u32"),
                stop=stop_expr,
                step=Const(1, "u32"),
                var_dtype="u32",
                parallel="serial",
                body=tuple(inner_body),
            ),
            Store(out_buf_name, Var("_li_z", "u32"), Var("_li_acc", "f32")),
        ]
    )

    params: list[KernelParam] = [
        BufferParam(bname, bdt, readonly=True)
        for bname, bdt in lowerer.leaf_bufs.values()
    ]
    if uses_slot_meta:
        params.append(BufferParam("slot_meta", "u32", readonly=True))
    params.append(BufferParam(out_buf_name, "f32", readonly=False))
    params.append(ScalarParam("u0", "u32"))
    params.append(ScalarParam("u1", "u32"))

    ep = f"gqc_step_{step_idx}"
    kernel = KernelFunc(
        name=ep,
        params=tuple(params),
        body=(
            Comment(f"WebGPU low_ir inner-axis {red_kind} reduction step {step_idx}"),
            _build_grid_header(),
            IfStmt(
                BinaryOp("<", Var("_li_z", "u32"), Var("u0", "u32"), "bool"),
                then_body=tuple(body_stmts),
            ),
        ),
        workgroup_size=(128, 1, 1),
        doc=f"Verified low_ir WebGPU inner-axis {red_kind} reduction kernel for step {step_idx}",
    )
    verify_kernel(kernel)
    opt_kernel, report = optimize_kernel(kernel)
    verify_kernel(opt_kernel)
    standalone_wgsl = emit_wgsl_kernel(opt_kernel)
    eval_body = _extract_low_ir_eval_body(standalone_wgsl, out_buf_name=out_buf_name)
    wgsl_src = _wrap_main_wgsl_kernel(
        step_idx,
        dtype="float32",
        out_meta_idx=out_meta_idx,
        eval_body=eval_body,
        doc=f"Auto-generated via generative_compiler.low_ir (WebGPU WGSL): {ep}",
    )
    return EmittedLowIrWgslKernel(
        kernel_name=ep,
        wgsl_source=wgsl_src,
        read_roots=tuple(sorted(lowerer.leaf_bufs.keys())),
        pass_report=report,
    )


def try_emit_low_ir_wgsl_step(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    out_meta_idx: int,
) -> EmittedLowIrWgslKernel | None:
    """Attempt to emit a verified, optimized ``low_ir`` WGSL shader for ``step_idx``.

    Returns ``None`` when the step requires Dekker double-single (``float64``)
    emulation or a specialized non-contiguous op, so :mod:`webgpu_emit` falls
    back cleanly to its existing emitter.
    """
    node = plan.steps[step_idx].node
    if node.op in _WGSL_REDUCE_OPS:
        return _try_emit_inner_reduce_wgsl(
            plan,
            step_idx,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            out_meta_idx=out_meta_idx,
        )
    if node.op in _WGSL_POINTWISE_ROOT_OPS:
        return _try_emit_pointwise_wgsl(
            plan,
            step_idx,
            sym_shapes=sym_shapes,
            uniform_constants=uniform_constants,
            out_meta_idx=out_meta_idx,
        )
    return None
