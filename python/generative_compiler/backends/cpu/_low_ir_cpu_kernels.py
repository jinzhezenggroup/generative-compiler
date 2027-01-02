"""Verified, optimized ``low_ir`` C++17 kernel builders for dynamic CPU/WASM steps.

Translates eligible materialized TensorIR steps inside
:mod:`generative_compiler.backends.cpu.cpu_resident_dynamic_emit` into typed
:class:`~generative_compiler.low_ir.ir.KernelFunc` trees, runs
:func:`~generative_compiler.low_ir.verify.verify_kernel` and
:func:`~generative_compiler.low_ir.passes.optimize_kernel` (algebraic
simplification, FMA contraction, LICM, CSE, DCE), and emits portable C++17
``static void <prefix>lowir_step_<idx>(...)`` functions via
:func:`~generative_compiler.low_ir.emit_cpp.emit_cpp_kernel`.

Supported production kernel families:
1. Contiguous dynamic/static pointwise & fused elementwise chains (unary math
   ``exp``/``expm1``/``log``/``log1p``/``sqrt``/``sin``/``cos``/``tanh``/
   ``erf``/``erfc``/``floor``/``round``/``abs``, binary ``add``/``multiply``/
   ``divide``/``atan2``, comparisons, logical ops, ``where``, ``cast``,
   ``stop_gradient``, ``reshape``, and scalar/last-axis/axis-0 ``broadcast``).
2. Contiguous dynamic-outer inner-axis reductions (``reduce``/``reduce_sum``/
   ``reduce_max``/``reduce_min`` over trailing contiguous axes, including fused
   virtual producer chains and mixed accumulation).
3. Contiguous axis-0 ``runtime_indexed_select`` gather kernels with runtime
   out-of-bounds error reporting.

This module is strictly stdlib-only (zero NumPy and zero CUDA imports).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace
from fractions import Fraction

from ...ir.dynamic_symbolic import SymDim, _sym_product
from ...low_ir.emit_cpp import emit_cpp_kernel
from ...low_ir.ir import (
    Assign,
    AtomicAdd,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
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
    expr_free_vars,
    expr_read_buffers,
    is_float_type,
    tensor_dtype_to_low_ir,
)
from ...low_ir.passes import LowIrPassReport, optimize_kernel
from ...low_ir.verify import verify_kernel
from .cpu_resident_emit import _accumulation_dtype, _ctype

_SUPPORTED_CPU_DTYPES: frozenset[str] = frozenset(
    ("float32", "float64", "int64", "int32", "bool")
)

_UNARY_MATH_OPS: dict[str, str] = {
    "exp": "exp",
    "expm1": "expm1",
    "log": "log",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tanh": "tanh",
    "erf": "erf",
    "erfc": "erfc",
    "floor": "floor",
    "round": "round",
}

_COMPARE_OPS: dict[str, str] = {
    "equal": "==",
    "not_equal": "!=",
    "greater": ">",
    "greater_equal": ">=",
    "less": "<",
    "less_equal": "<=",
}

_POINTWISE_ROOT_OPS: frozenset[str] = frozenset(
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
        *_UNARY_MATH_OPS.keys(),
        *_COMPARE_OPS.keys(),
    )
)

_REDUCE_OPS: frozenset[str] = frozenset(
    ("reduce", "reduce_sum", "reduce_max", "reduce_min")
)


@dataclass(frozen=True)
class EmittedLowIrCpuKernel:
    """Verified, optimized ``low_ir`` C++17 kernel and host wrapper for one step."""

    kernel_name: str
    cpp_source: str
    step_wrapper_cpp: str
    pass_report: LowIrPassReport


def _cpp_ptr_type(dt: ScalarType) -> str:
    """Map ``low_ir`` scalar type to the matching C++ pointer element type."""
    return {
        "f32": "float",
        "f64": "double",
        "i32": "std::int32_t",
        "i64": "std::int64_t",
        "u32": "std::uint32_t",
        "u64": "std::uint64_t",
        "bool": "bool",
    }[dt]


def _const_from_raw(dtype: str, raw_val: typing.Any) -> Const:
    """Build a typed ``low_ir.Const`` from a TensorIR scalar value or rational pair."""
    dt = tensor_dtype_to_low_ir(dtype)
    if dt == "bool":
        return Const(bool(raw_val), "bool")
    if dt in ("i32", "i64"):
        if isinstance(raw_val, tuple) and len(raw_val) == 2:
            return Const(int(Fraction(raw_val[0], raw_val[1])), dt)
        return Const(int(raw_val), dt)
    if isinstance(raw_val, tuple) and len(raw_val) == 2:
        return Const(float(Fraction(raw_val[0], raw_val[1])), dt)
    return Const(float(raw_val), dt)


def _coeff_fraction(raw: typing.Any) -> Fraction:
    if isinstance(raw, tuple) and len(raw) == 2:
        return Fraction(int(raw[0]), int(raw[1]))
    if isinstance(raw, Fraction):
        return raw
    return Fraction(raw)


def _collect_live_names(stmts: typing.Sequence[Stmt]) -> tuple[set[str], set[str]]:
    """Collect all variable names and buffer names actually referenced by ``stmts``."""
    used_vars: set[str] = set()
    used_bufs: set[str] = set()

    def _visit_expr(e: Expr) -> None:
        used_vars.update(expr_free_vars(e))
        used_bufs.update(expr_read_buffers(e))

    def _walk(body: typing.Sequence[Stmt]) -> None:
        for st in body:
            if isinstance(st, Let):
                _visit_expr(st.value)
            elif isinstance(st, DeclVar):
                if st.init is not None:
                    _visit_expr(st.init)
            elif isinstance(st, Assign):
                used_vars.add(st.name)
                _visit_expr(st.value)
            elif isinstance(st, (Store, AtomicAdd)):
                used_bufs.add(st.buf)
                _visit_expr(st.index)
                _visit_expr(st.value)
            elif isinstance(st, ForLoop):
                _visit_expr(st.start)
                _visit_expr(st.stop)
                _visit_expr(st.step)
                _walk(st.body)
            elif isinstance(st, IfStmt):
                _visit_expr(st.cond)
                _walk(st.then_body)
                _walk(st.else_body)

    _walk(stmts)
    return used_vars, used_bufs


def _prune_unused_params(
    kernel: KernelFunc,
    call_args: list[tuple[str, str]],
) -> tuple[KernelFunc, list[str]]:
    """Drop parameters eliminated by DCE so ``-Wunused-parameter -Werror`` stays clean."""
    used_vars, used_bufs = _collect_live_names(kernel.body)
    live_names = used_vars | used_bufs
    arg_by_name = dict(call_args)
    kept_params: list[KernelParam] = []
    kept_args: list[str] = []
    for p in kernel.params:
        if p.name in live_names:
            kept_params.append(p)
            kept_args.append(arg_by_name[p.name])
    return replace(kernel, params=tuple(kept_params)), kept_args


def _format_static_cpp_kernel(kernel: KernelFunc, *, enable_openmp: bool = True) -> str:
    """Emit ``kernel`` as a ``static void`` C++17 function (internal linkage)."""
    raw = emit_cpp_kernel(kernel, extern_c=False, enable_openmp=enable_openmp)
    sig = f"void {kernel.name}("
    assert sig in raw, f"expected signature {sig!r} in emitted C++ kernel"
    return raw.replace(sig, f"static void {kernel.name}(", 1)


def _safe_ptr_expr(
    arena_expr: str, off_expr: str, *, cpp_ty: str, readonly: bool
) -> str:
    """Return a null-safe typed pointer expression for a dynamic/static arena slot."""
    qual = "const " if readonly else ""
    return (
        f"(({arena_expr}) ? reinterpret_cast<{qual}{cpp_ty}*>(({arena_expr}) + ({off_expr})) "
        f": nullptr)"
    )


class _CpuExprLowerer:
    """Lower a fusible virtual TensorIR expression DAG into ``low_ir`` statements.

    Single-use ``multiply`` subexpressions are kept inline as ``BinaryOp("*", ...)``
    when feeding ``add`` so :func:`~generative_compiler.low_ir.passes.optimize_kernel`
    contracts ``a * b + c`` into :class:`~generative_compiler.low_ir.ir.FmaOp`
    (``std::fma``). Pure ``±1``-coefficient ``add`` nodes with no multiply terms
    accumulate from ``+0.0`` via a mutable ``DeclVar`` to preserve exact IEEE-754
    signed-zero parity.
    """

    def __init__(
        self,
        plan: typing.Any,
        sym_shapes: list[tuple[SymDim, ...]],
        uniform_constants: typing.Mapping[int, typing.Any],
        root_step: int,
    ) -> None:
        self.plan = plan
        self.sym_shapes = sym_shapes
        self.uniform_constants = uniform_constants
        self.root_step = root_step
        self.leaf_bufs: dict[int, tuple[str, ScalarType]] = {}
        self.needs_err: bool = False
        self.err_code: int | None = None
        self._var_counter: int = 0
        self._memo: dict[tuple[int, Expr], Expr] = {}
        self._use_counts: dict[int, int] = {}

    def _fresh(self, prefix: str = "_li_v") -> str:
        name = f"{prefix}{self._var_counter}"
        self._var_counter += 1
        return name

    def _record_error(self, code: int) -> None:
        self.needs_err = True
        if self.err_code is None:
            self.err_code = code

    def count_uses(self, step_idx: int, *, is_root: bool = False) -> bool:
        """Validate eligibility of the virtual DAG rooted at ``step_idx`` and count uses."""
        step = self.plan.steps[step_idx]
        node = step.node
        if node.spec.dtype not in _SUPPORTED_CPU_DTYPES:
            return False
        if step_idx in self.uniform_constants:
            return True
        if not is_root and not step.virtual:
            return True
        self._use_counts[step_idx] = self._use_counts.get(step_idx, 0) + 1
        if self._use_counts[step_idx] > 1:
            return True

        op = node.op
        if op in _POINTWISE_ROOT_OPS:
            return all(self.count_uses(ch) for ch in step.inputs)
        if op == "reshape":
            return self.count_uses(step.inputs[0])
        if op == "broadcast":
            ch = step.inputs[0]
            if not self._broadcast_index_kind(step_idx):
                return False
            return self.count_uses(ch)
        return False

    def _broadcast_index_kind(self, step_idx: int) -> tuple[str, int] | None:
        """Return how a virtual ``broadcast`` maps linear ``idx`` to child index."""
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

    def _leaf_load(self, step_idx: int, idx_expr: Expr) -> Expr:
        dt = tensor_dtype_to_low_ir(self.plan.steps[step_idx].node.spec.dtype)
        entry = self.leaf_bufs.get(step_idx)
        if entry is None:
            bname = f"_li_in{len(self.leaf_bufs)}"
            self.leaf_bufs[step_idx] = (bname, dt)
        else:
            bname = entry[0]
        return Load(bname, idx_expr, dt)

    def _bind(self, expr: Expr, dt: ScalarType, stmts: list[Stmt]) -> Expr:
        if isinstance(expr, (Var, Const)):
            return expr
        nm = self._fresh()
        stmts.append(Let(nm, dt, expr))
        return Var(nm, dt)

    def _is_fma_eligible_add(self, step: typing.Any) -> bool:
        """Return ``True`` when ``add`` can benefit from FMA contraction."""
        dtype = step.node.spec.dtype
        if dtype not in ("float32", "float64"):
            return False
        coeffs = step.node.attrs["coefficients"]
        for c in coeffs:
            frac = _coeff_fraction(c)
            if frac != 1 and frac != -1:
                return True
        for ch in step.inputs:
            ch_step = self.plan.steps[ch]
            if (
                ch_step.virtual
                and ch not in self.uniform_constants
                and ch_step.node.op == "multiply"
            ):
                return True
        return False

    def lower(
        self,
        step_idx: int,
        idx_expr: Expr,
        stmts: list[Stmt],
        *,
        is_root: bool = False,
        inline_mul: bool = False,
    ) -> Expr:
        """Emit statements computing ``step_idx`` at ``idx_expr`` and return its ``Expr``."""
        step = self.plan.steps[step_idx]
        node = step.node
        dtype = node.spec.dtype
        dt = tensor_dtype_to_low_ir(dtype)

        if step_idx in self.uniform_constants:
            return _const_from_raw(dtype, self.uniform_constants[step_idx])
        if not is_root and not step.virtual:
            return self._bind(self._leaf_load(step_idx, idx_expr), dt, stmts)

        key = (step_idx, idx_expr)
        if not inline_mul and key in self._memo:
            return self._memo[key]

        op = node.op
        args = step.inputs
        res: Expr

        if op == "stop_gradient" or op == "reshape":
            res = self.lower(args[0], idx_expr, stmts)
        elif op == "broadcast":
            kind = self._broadcast_index_kind(step_idx)
            assert kind is not None
            mode, val = kind
            if mode == "scalar":
                ch_idx: Expr = Const(0, "i64")
            elif mode == "mod":
                ch_idx = BinaryOp("%", idx_expr, Const(val, "i64"), "i64")
            else:
                ch_idx = BinaryOp("/", idx_expr, Const(val, "i64"), "i64")
            res = self.lower(args[0], ch_idx, stmts)
        elif op == "cast":
            v = self.lower(args[0], idx_expr, stmts)
            res = self._bind(CastOp(v, dt), dt, stmts)
        elif op == "where":
            cond = self.lower(args[0], idx_expr, stmts)
            tv = self.lower(args[1], idx_expr, stmts)
            fv = self.lower(args[2], idx_expr, stmts)
            res = self._bind(SelectOp(cond, tv, fv, dt), dt, stmts)
        elif op in _COMPARE_OPS:
            lhs = self.lower(args[0], idx_expr, stmts)
            rhs = self.lower(args[1], idx_expr, stmts)
            res = self._bind(
                BinaryOp(_COMPARE_OPS[op], lhs, rhs, "bool"), "bool", stmts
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
            coeffs = node.attrs["coefficients"]
            if self._is_fma_eligible_add(step):
                # Keep multiply terms directly inside BinaryOp("+") so low_ir's
                # simplify_kernel contracts a * b + c -> FmaOp (std::fma).
                terms: list[Expr] = []
                for ch, raw_c in zip(args, coeffs, strict=True):
                    frac = _coeff_fraction(raw_c)
                    ch_step = self.plan.steps[ch]
                    can_inline = (
                        ch_step.virtual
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
                                BinaryOp(
                                    "*", UnaryOp("neg", val_e.lhs, dt), val_e.rhs, dt
                                )
                            )
                        else:
                            terms.append(UnaryOp("neg", val_e, dt))
                    else:
                        c_lit = Const(float(frac), dt)
                        terms.append(BinaryOp("*", c_lit, val_e, dt))
                acc_e = terms[0]
                for t in terms[1:]:
                    acc_e = BinaryOp("+", acc_e, t, dt)
                res = self._bind(acc_e, dt, stmts)
            else:
                # Preserve IEEE-754 signed-zero parity (+0.0 + (-0.0) == +0.0)
                # for pure ±1 additions by accumulating from +0.0 in a DeclVar.
                acc_nm = self._fresh("_li_sum")
                init_c: Const = Const(0.0, dt) if is_float_type(dt) else Const(0, dt)
                stmts.append(DeclVar(acc_nm, dt, init_c))
                for ch, raw_c in zip(args, coeffs, strict=True):
                    frac = _coeff_fraction(raw_c)
                    val_e = self.lower(ch, idx_expr, stmts)
                    if frac == 1:
                        term_e = val_e
                    elif frac == -1:
                        term_e = UnaryOp("neg", val_e, dt)
                    else:
                        c_lit = _const_from_raw(dtype, raw_c)
                        term_e = BinaryOp("*", c_lit, val_e, dt)
                    stmts.append(Assign(acc_nm, term_e, "+="))
                res = Var(acc_nm, dt)
        elif op == "divide":
            num = self.lower(args[0], idx_expr, stmts)
            den = self.lower(args[1], idx_expr, stmts)
            self._record_error(-(self.root_step + 1))
            zero_c = Const(0.0, dt) if is_float_type(dt) else Const(0, dt)
            bad = BinaryOp("==", den, zero_c, "bool")
            res_nm = self._fresh("_li_div")
            stmts.append(DeclVar(res_nm, dt, zero_c))
            stmts.append(
                IfStmt(
                    bad,
                    then_body=(AtomicAdd("_li_err", Const(0, "i64"), Const(1, "i32")),),
                    else_body=(Assign(res_nm, BinaryOp("/", num, den, dt), "="),),
                )
            )
            res = Var(res_nm, dt)
        elif op in ("abs", "fabs"):
            v = self.lower(args[0], idx_expr, stmts)
            res = self._bind(UnaryOp("abs", v, dt), dt, stmts)
        elif op == "atan2":
            yv = self.lower(args[0], idx_expr, stmts)
            xv = self.lower(args[1], idx_expr, stmts)
            res = self._bind(MathCall("atan2", (yv, xv), dt), dt, stmts)
        elif op in _UNARY_MATH_OPS:
            xv = self.lower(args[0], idx_expr, stmts)
            fn = _UNARY_MATH_OPS[op]
            if op in ("log", "log1p", "sqrt"):
                self._record_error(-(len(self.plan.steps) + self.root_step + 1))
                zero_c = Const(0.0, dt)
                if op == "sqrt":
                    bad = BinaryOp("<", xv, zero_c, "bool")
                elif op == "log1p":
                    bad = BinaryOp("<=", xv, Const(-1.0, dt), "bool")
                else:
                    bad = BinaryOp("<=", xv, zero_c, "bool")
                res_nm = self._fresh("_li_m")
                stmts.append(DeclVar(res_nm, dt, zero_c))
                stmts.append(
                    IfStmt(
                        bad,
                        then_body=(
                            AtomicAdd("_li_err", Const(0, "i64"), Const(1, "i32")),
                        ),
                        else_body=(Assign(res_nm, MathCall(fn, (xv,), dt), "="),),
                    )
                )
                res = Var(res_nm, dt)
            else:
                res = self._bind(MathCall(fn, (xv,), dt), dt, stmts)
        else:
            raise ValueError(f"unexpected op in _CpuExprLowerer: {op!r}")

        self._memo[key] = res
        return res


def _try_emit_pointwise_cpu(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    step_arena_and_offset: typing.Callable[[int], tuple[str, str]],
    prefix: str,
) -> EmittedLowIrCpuKernel | None:
    step = plan.steps[step_idx]
    node = step.node
    if node.op not in _POINTWISE_ROOT_OPS:
        return None
    if node.spec.dtype not in _SUPPORTED_CPU_DTYPES:
        return None

    lowerer = _CpuExprLowerer(plan, sym_shapes, uniform_constants, step_idx)
    if not lowerer.count_uses(step_idx, is_root=True):
        return None

    out_dt = tensor_dtype_to_low_ir(node.spec.dtype)
    total_dim = _sym_product(sym_shapes[step_idx])
    loop_body: list[Stmt] = []
    res_expr = lowerer.lower(step_idx, Var("_li_z", "i64"), loop_body, is_root=True)
    loop_body.append(Store("_li_out", Var("_li_z", "i64"), res_expr))

    params: list[KernelParam] = []
    call_args: list[tuple[str, str]] = []
    for ch_idx, (bname, bdt) in lowerer.leaf_bufs.items():
        params.append(BufferParam(bname, bdt, readonly=True))
        ch_arena, ch_off = step_arena_and_offset(ch_idx)
        call_args.append(
            (
                bname,
                _safe_ptr_expr(
                    ch_arena, ch_off, cpp_ty=_cpp_ptr_type(bdt), readonly=True
                ),
            )
        )

    out_arena, out_off = step_arena_and_offset(step_idx)
    params.append(BufferParam("_li_out", out_dt, readonly=False))
    call_args.append(
        (
            "_li_out",
            _safe_ptr_expr(
                out_arena, out_off, cpp_ty=_cpp_ptr_type(out_dt), readonly=False
            ),
        )
    )
    if lowerer.needs_err:
        params.append(BufferParam("_li_err", "i32", readonly=False))
        call_args.append(("_li_err", "&lowir_err"))
    params.append(ScalarParam("_li_n", "i64"))
    call_args.append(("_li_n", "total"))

    kernel_name = f"{prefix}lowir_step_{step_idx}"
    kernel = KernelFunc(
        name=kernel_name,
        params=tuple(params),
        body=(
            Comment(f"CPU dynamic pointwise step {step_idx} ({node.op})"),
            ForLoop(
                var="_li_z",
                start=Const(0, "i64"),
                stop=Var("_li_n", "i64"),
                step=Const(1, "i64"),
                var_dtype="i64",
                parallel="parallel_omp",
                body=tuple(loop_body),
            ),
        ),
        doc=f"Verified low_ir CPU pointwise kernel for step {step_idx} ({node.op})",
    )
    verify_kernel(kernel)
    opt_kernel, report = optimize_kernel(kernel)
    opt_kernel, live_args = _prune_unused_params(opt_kernel, call_args)
    verify_kernel(opt_kernel)
    cpp_src = _format_static_cpp_kernel(opt_kernel, enable_openmp=True)

    ty = _ctype(node.spec.dtype)
    size_expr = total_dim.cpp_expr(sym_ids)
    wrap_lines = [
        f"static void step_{step_idx}(DynamicResidentContext* ctx, int* error) noexcept {{",
        "    (void)error;",
        f"    const std::int64_t total = {size_expr};",
        "    if (total <= 0LL) return;",
    ]
    if lowerer.needs_err:
        wrap_lines.append("    std::int32_t lowir_err = 0;")
    wrap_lines.append(f"    {kernel_name}({', '.join(live_args)});")
    if lowerer.needs_err:
        assert lowerer.err_code is not None
        wrap_lines.append(
            f"    if (lowir_err != 0) {{ if (*error == 0) *error = {lowerer.err_code}; return; }}"
        )
    if node.spec.dtype in ("float32", "float64"):
        wrap_lines.append(
            f"    validate_real_span<{ty}>({out_arena}, {out_off}, static_cast<std::size_t>(total), error, {step_idx});"
        )
    wrap_lines.append("}\n")
    return EmittedLowIrCpuKernel(
        kernel_name=kernel_name,
        cpp_source=cpp_src,
        step_wrapper_cpp="\n".join(wrap_lines),
        pass_report=report,
    )


def _try_emit_inner_reduce_cpu(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    step_arena_and_offset: typing.Callable[[int], tuple[str, str]],
    prefix: str,
) -> EmittedLowIrCpuKernel | None:
    step = plan.steps[step_idx]
    node = step.node
    if node.op not in _REDUCE_OPS:
        return None
    dtype = node.spec.dtype
    if dtype not in ("float32", "float64", "int64"):
        return None
    acc_dtype = _accumulation_dtype(plan, step_idx)
    if acc_dtype not in ("float32", "float64", "int64"):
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
    # Require contiguous trailing inner-axis suffix: (k, k+1, ..., rank-1).
    k = rank - len(red_axes)
    if red_axes != tuple(range(k, rank)):
        return None
    if any(src_sym[ax].is_static and src_sym[ax].factor == 0 for ax in red_axes):
        return None

    lowerer = _CpuExprLowerer(plan, sym_shapes, uniform_constants, step_idx)
    if not lowerer.count_uses(child, is_root=False):
        return None

    outer_dim = _sym_product(src_sym[:k])
    inner_dim = _sym_product(src_sym[k:])
    out_dt = tensor_dtype_to_low_ir(dtype)
    acc_dt = tensor_dtype_to_low_ir(acc_dtype)

    inner_stop_expr: Expr = (
        Const(int(inner_dim.factor), "i64")
        if inner_dim.is_static
        else Var("_li_inner", "i64")
    )

    inner_body: list[Stmt] = [
        Let(
            "_li_z",
            "i64",
            BinaryOp("+", Var("_li_base", "i64"), Var("_li_r", "i64"), "i64"),
        ),
    ]
    val_expr = lowerer.lower(child, Var("_li_z", "i64"), inner_body, is_root=False)
    if acc_dt != out_dt:
        val_acc: Expr = CastOp(val_expr, acc_dt)
    else:
        val_acc = val_expr

    if red_kind == "sum":
        init_c: Const = (
            Const(0.0, acc_dt) if is_float_type(acc_dt) else Const(0, acc_dt)
        )
        inner_body.append(Assign("_li_acc", val_acc, "+="))
    elif red_kind == "max":
        if is_float_type(acc_dt):
            init_c = Const(float("-inf"), acc_dt)
            inner_body.append(
                Assign(
                    "_li_acc",
                    MathCall("max", (Var("_li_acc", acc_dt), val_acc), acc_dt),
                    "=",
                )
            )
        else:
            init_c = Const(-(1 << 62), acc_dt)
            inner_body.append(
                Assign(
                    "_li_acc",
                    SelectOp(
                        BinaryOp(">", val_acc, Var("_li_acc", acc_dt), "bool"),
                        val_acc,
                        Var("_li_acc", acc_dt),
                        acc_dt,
                    ),
                    "=",
                )
            )
    else:  # min
        if is_float_type(acc_dt):
            init_c = Const(float("inf"), acc_dt)
            inner_body.append(
                Assign(
                    "_li_acc",
                    MathCall("min", (Var("_li_acc", acc_dt), val_acc), acc_dt),
                    "=",
                )
            )
        else:
            init_c = Const((1 << 62), acc_dt)
            inner_body.append(
                Assign(
                    "_li_acc",
                    SelectOp(
                        BinaryOp("<", val_acc, Var("_li_acc", acc_dt), "bool"),
                        val_acc,
                        Var("_li_acc", acc_dt),
                        acc_dt,
                    ),
                    "=",
                )
            )

    final_val: Expr = (
        CastOp(Var("_li_acc", acc_dt), out_dt)
        if acc_dt != out_dt
        else Var("_li_acc", acc_dt)
    )
    outer_body: tuple[Stmt, ...] = (
        Let(
            "_li_base",
            "i64",
            BinaryOp("*", Var("_li_o", "i64"), inner_stop_expr, "i64"),
        ),
        DeclVar("_li_acc", acc_dt, init_c),
        ForLoop(
            var="_li_r",
            start=Const(0, "i64"),
            stop=inner_stop_expr,
            step=Const(1, "i64"),
            var_dtype="i64",
            parallel="serial",
            body=tuple(inner_body),
        ),
        Store("_li_out", Var("_li_o", "i64"), final_val),
    )

    params: list[KernelParam] = []
    call_args: list[tuple[str, str]] = []
    for ch_idx, (bname, bdt) in lowerer.leaf_bufs.items():
        params.append(BufferParam(bname, bdt, readonly=True))
        ch_arena, ch_off = step_arena_and_offset(ch_idx)
        call_args.append(
            (
                bname,
                _safe_ptr_expr(
                    ch_arena, ch_off, cpp_ty=_cpp_ptr_type(bdt), readonly=True
                ),
            )
        )

    out_arena, out_off = step_arena_and_offset(step_idx)
    params.append(BufferParam("_li_out", out_dt, readonly=False))
    call_args.append(
        (
            "_li_out",
            _safe_ptr_expr(
                out_arena, out_off, cpp_ty=_cpp_ptr_type(out_dt), readonly=False
            ),
        )
    )
    if lowerer.needs_err:
        params.append(BufferParam("_li_err", "i32", readonly=False))
        call_args.append(("_li_err", "&lowir_err"))
    params.append(ScalarParam("_li_outer", "i64"))
    call_args.append(("_li_outer", "outer_n"))
    if not inner_dim.is_static:
        params.append(ScalarParam("_li_inner", "i64"))
        call_args.append(("_li_inner", "inner_n"))

    kernel_name = f"{prefix}lowir_step_{step_idx}"
    kernel = KernelFunc(
        name=kernel_name,
        params=tuple(params),
        body=(
            Comment(f"CPU dynamic inner-axis {red_kind} reduction step {step_idx}"),
            ForLoop(
                var="_li_o",
                start=Const(0, "i64"),
                stop=Var("_li_outer", "i64"),
                step=Const(1, "i64"),
                var_dtype="i64",
                parallel="parallel_omp",
                body=outer_body,
            ),
        ),
        doc=f"Verified low_ir CPU inner-axis {red_kind} reduction kernel for step {step_idx}",
    )
    verify_kernel(kernel)
    opt_kernel, report = optimize_kernel(kernel)
    opt_kernel, live_args = _prune_unused_params(opt_kernel, call_args)
    verify_kernel(opt_kernel)
    cpp_src = _format_static_cpp_kernel(opt_kernel, enable_openmp=True)

    ty = _ctype(dtype)
    outer_expr = outer_dim.cpp_expr(sym_ids)
    wrap_lines = [
        f"static void step_{step_idx}(DynamicResidentContext* ctx, int* error) noexcept {{",
        "    (void)error;",
        f"    const std::int64_t outer_n = {outer_expr};",
    ]
    if not inner_dim.is_static:
        wrap_lines.append(
            f"    const std::int64_t inner_n = {inner_dim.cpp_expr(sym_ids)};"
        )
    wrap_lines.append("    if (outer_n <= 0LL) return;")
    if lowerer.needs_err:
        wrap_lines.append("    std::int32_t lowir_err = 0;")
    wrap_lines.append(f"    {kernel_name}({', '.join(live_args)});")
    if lowerer.needs_err:
        assert lowerer.err_code is not None
        wrap_lines.append(
            f"    if (lowir_err != 0) {{ if (*error == 0) *error = {lowerer.err_code}; return; }}"
        )
    if dtype in ("float32", "float64"):
        wrap_lines.append(
            f"    validate_real_span<{ty}>({out_arena}, {out_off}, static_cast<std::size_t>(outer_n), error, {step_idx});"
        )
    wrap_lines.append("}\n")
    return EmittedLowIrCpuKernel(
        kernel_name=kernel_name,
        cpp_source=cpp_src,
        step_wrapper_cpp="\n".join(wrap_lines),
        pass_report=report,
    )


def _try_emit_indexed_select_cpu(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    step_arena_and_offset: typing.Callable[[int], tuple[str, str]],
    prefix: str,
) -> EmittedLowIrCpuKernel | None:
    step = plan.steps[step_idx]
    node = step.node
    if (
        node.op != "runtime_indexed_select"
        or tuple(node.attrs["axes"]) != (0,)
        or len(step.inputs) != 2
    ):
        return None
    src_step, map_step = step.inputs[0], step.inputs[1]
    if (
        plan.steps[src_step].virtual
        or src_step in uniform_constants
        or plan.steps[map_step].virtual
        or map_step in uniform_constants
    ):
        return None
    dtype = node.spec.dtype
    if dtype not in _SUPPORTED_CPU_DTYPES:
        return None
    if plan.steps[map_step].node.spec.dtype != "int64":
        return None

    dt = tensor_dtype_to_low_ir(dtype)
    src_sym = sym_shapes[src_step]
    dst_sym = sym_shapes[step_idx]
    domain_dim = dst_sym[0]
    inner_dim = _sym_product(dst_sym[1:])
    src_ax0_dim = src_sym[0]

    inner_expr: Expr = (
        Const(int(inner_dim.factor), "i64")
        if inner_dim.is_static
        else Var("_li_inner", "i64")
    )
    src0_expr: Expr = (
        Const(int(src_ax0_dim.factor), "i64")
        if src_ax0_dim.is_static
        else Var("_li_src0", "i64")
    )

    oob_cond = BinaryOp(
        "||",
        BinaryOp("<", Var("_li_raw", "i64"), Const(0, "i64"), "bool"),
        BinaryOp(">=", Var("_li_raw", "i64"), src0_expr, "bool"),
        "bool",
    )
    copy_body: tuple[Stmt, ...] = (
        Let(
            "_li_sbase", "i64", BinaryOp("*", Var("_li_raw", "i64"), inner_expr, "i64")
        ),
        Let("_li_dbase", "i64", BinaryOp("*", Var("_li_e", "i64"), inner_expr, "i64")),
        ForLoop(
            var="_li_f",
            start=Const(0, "i64"),
            stop=inner_expr,
            step=Const(1, "i64"),
            var_dtype="i64",
            parallel="serial",
            body=(
                Store(
                    "_li_out",
                    BinaryOp("+", Var("_li_dbase", "i64"), Var("_li_f", "i64"), "i64"),
                    Load(
                        "_li_src",
                        BinaryOp(
                            "+", Var("_li_sbase", "i64"), Var("_li_f", "i64"), "i64"
                        ),
                        dt,
                    ),
                ),
            ),
        ),
    )

    src_arena, src_off = step_arena_and_offset(src_step)
    map_arena, map_off = step_arena_and_offset(map_step)
    out_arena, out_off = step_arena_and_offset(step_idx)
    cpp_ty = _cpp_ptr_type(dt)

    params: list[KernelParam] = [
        BufferParam("_li_src", dt, readonly=True),
        BufferParam("_li_map", "i64", readonly=True),
        BufferParam("_li_out", dt, readonly=False),
        BufferParam("_li_err", "i32", readonly=False),
        ScalarParam("_li_dom", "i64"),
    ]
    call_args: list[tuple[str, str]] = [
        ("_li_src", _safe_ptr_expr(src_arena, src_off, cpp_ty=cpp_ty, readonly=True)),
        (
            "_li_map",
            _safe_ptr_expr(map_arena, map_off, cpp_ty="std::int64_t", readonly=True),
        ),
        ("_li_out", _safe_ptr_expr(out_arena, out_off, cpp_ty=cpp_ty, readonly=False)),
        ("_li_err", "&lowir_err"),
        ("_li_dom", "domain_len"),
    ]
    if not inner_dim.is_static:
        params.append(ScalarParam("_li_inner", "i64"))
        call_args.append(("_li_inner", "inner_len"))
    if not src_ax0_dim.is_static:
        params.append(ScalarParam("_li_src0", "i64"))
        call_args.append(("_li_src0", "src_ax0"))

    kernel_name = f"{prefix}lowir_step_{step_idx}"
    kernel = KernelFunc(
        name=kernel_name,
        params=tuple(params),
        body=(
            Comment(
                f"CPU dynamic axis-0 runtime_indexed_select gather step {step_idx}"
            ),
            ForLoop(
                var="_li_e",
                start=Const(0, "i64"),
                stop=Var("_li_dom", "i64"),
                step=Const(1, "i64"),
                var_dtype="i64",
                parallel="parallel_omp",
                body=(
                    Let("_li_raw", "i64", Load("_li_map", Var("_li_e", "i64"), "i64")),
                    IfStmt(
                        oob_cond,
                        then_body=(
                            AtomicAdd("_li_err", Const(0, "i64"), Const(1, "i32")),
                        ),
                        else_body=copy_body,
                    ),
                ),
            ),
        ),
        doc=f"Verified low_ir CPU runtime_indexed_select gather kernel for step {step_idx}",
    )
    verify_kernel(kernel)
    opt_kernel, report = optimize_kernel(kernel)
    opt_kernel, live_args = _prune_unused_params(opt_kernel, call_args)
    verify_kernel(opt_kernel)
    cpp_src = _format_static_cpp_kernel(opt_kernel, enable_openmp=True)

    err_code = -(2 * len(plan.steps) + step_idx + 1)
    wrap_lines = [
        f"static void step_{step_idx}(DynamicResidentContext* ctx, int* error) noexcept {{",
        f"    const std::int64_t domain_len = {domain_dim.cpp_expr(sym_ids)};",
    ]
    if not inner_dim.is_static:
        wrap_lines.append(
            f"    const std::int64_t inner_len = {inner_dim.cpp_expr(sym_ids)};"
        )
    if not src_ax0_dim.is_static:
        wrap_lines.append(
            f"    const std::int64_t src_ax0 = {src_ax0_dim.cpp_expr(sym_ids)};"
        )
    wrap_lines.extend(
        [
            "    if (domain_len <= 0LL) return;",
            "    std::int32_t lowir_err = 0;",
            f"    {kernel_name}({', '.join(live_args)});",
            f"    if (lowir_err != 0) {{ if (*error == 0) *error = {err_code}; }}",
            "}\n",
        ]
    )
    return EmittedLowIrCpuKernel(
        kernel_name=kernel_name,
        cpp_source=cpp_src,
        step_wrapper_cpp="\n".join(wrap_lines),
        pass_report=report,
    )


def try_emit_low_ir_cpu_step(
    plan: typing.Any,
    step_idx: int,
    *,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    step_arena_and_offset: typing.Callable[[int], tuple[str, str]],
    prefix: str,
) -> EmittedLowIrCpuKernel | None:
    """Attempt to emit a verified, optimized ``low_ir`` C++17 kernel for ``step_idx``.

    Returns ``None`` if ``step_idx`` belongs to a specialized/legacy op family
    so the caller seamlessly falls back to its existing emitter.
    """
    node = plan.steps[step_idx].node
    if node.op == "runtime_indexed_select":
        return _try_emit_indexed_select_cpu(
            plan,
            step_idx,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            step_arena_and_offset=step_arena_and_offset,
            prefix=prefix,
        )
    if node.op in _REDUCE_OPS:
        return _try_emit_inner_reduce_cpu(
            plan,
            step_idx,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            step_arena_and_offset=step_arena_and_offset,
            prefix=prefix,
        )
    if node.op in _POINTWISE_ROOT_OPS:
        return _try_emit_pointwise_cpu(
            plan,
            step_idx,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            step_arena_and_offset=step_arena_and_offset,
            prefix=prefix,
        )
    return None
