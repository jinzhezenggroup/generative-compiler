"""Verified, optimized ``low_ir`` CUDA kernel emitters for dynamic TensorIR pipelines.

Replaces hand-written CUDA C++ f-string templates inside
:mod:`generative_compiler.backends.cuda._cuda_dynamic` with structured
:class:`~generative_compiler.low_ir.ir.KernelFunc` ASTs that pass
:func:`~generative_compiler.low_ir.verify.verify_kernel` and
:func:`~generative_compiler.low_ir.passes.optimize_kernel` before target emission
via :func:`~generative_compiler.low_ir.emit_cuda.emit_cuda_kernel`.

This module is strictly stdlib-only (zero NumPy, PyTorch, JAX, or runtime CUDA
dependencies) so core AOT compilation satisfies ``tools/check_compiler_boundaries.py``.
"""

from __future__ import annotations

import math
import typing
from fractions import Fraction

from ....backends.cpu.cpu_resident_emit import _accumulation_dtype
from ....ir.dynamic_symbolic import SymDim, _sym_product
from ....low_ir import (
    Assign,
    AtomicAdd,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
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
    SharedBuffer,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoadUnpack,
    VectorStore,
    WarpReduce,
    WarpReduceOp,
    emit_cuda_kernel,
    optimize_kernel,
    tensor_dtype_to_low_ir,
    verify_kernel,
)
from ..cuda_resident_dynamic_plan import (
    _is_order_preserving_transpose,
    _leading_sym_axis,
)

if typing.TYPE_CHECKING:
    from .nodelocal_emitters.state import NodeLocalRegionState
    from .step_emitters.state import StepEmitContext


_SUPPORTED_SCALAR_DTYPES: frozenset[str] = frozenset(
    ("float32", "float64", "int64", "bool")
)
_LOW_IR_CUDA_PTR_TYPE: dict[ScalarType, str] = {
    "f16": "__half",
    "bf16": "__nv_bfloat16",
    "f32": "float",
    "f64": "double",
    "i32": "int32_t",
    "i64": "int64_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "bool": "bool",
}
_COMPARISON_OPS: dict[str, str] = {
    "equal": "==",
    "not_equal": "!=",
    "less": "<",
    "less_equal": "<=",
    "greater": ">",
    "greater_equal": ">=",
}
_UNARY_MATH_OPS: frozenset[str] = frozenset(
    (
        "exp",
        "expm1",
        "log",
        "log1p",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "erf",
        "erfc",
        "floor",
        "round",
    )
)


def _verify_optimize_emit(
    kernel: KernelFunc,
    *,
    enable_fma: bool = True,
) -> tuple[str, KernelFunc]:
    """Verify, optimize (FMA/LICM/CSE/DCE), re-verify, and emit a ``low_ir`` CUDA kernel."""
    verify_kernel(kernel)
    opt_kernel, _ = optimize_kernel(kernel, enable_fma=enable_fma)
    verify_kernel(opt_kernel)
    return emit_cuda_kernel(opt_kernel), opt_kernel


def _zero_const(dt: ScalarType) -> Const:
    if dt == "bool":
        return Const(False, "bool")
    if dt in ("i32", "i64", "u32", "u64"):
        return Const(0, dt)
    return Const(0.0, dt)


def _uniform_val_to_const(val: typing.Any, dtype: str) -> Const | None:
    """Convert a TensorIR uniform constant entry into a typed ``low_ir.Const``."""
    if dtype not in _SUPPORTED_SCALAR_DTYPES:
        return None
    dt = tensor_dtype_to_low_ir(dtype)
    if dt == "bool":
        if isinstance(val, bool):
            return Const(val, "bool")
        if isinstance(val, tuple) and len(val) == 2:
            return Const(int(val[0]) != 0, "bool")
        if isinstance(val, (int, float)):
            return Const(bool(val), "bool")
        return None
    if dt == "i64":
        if isinstance(val, bool):
            return None
        if isinstance(val, int):
            return Const(val, "i64")
        if isinstance(val, tuple) and len(val) == 2:
            num, den = int(val[0]), int(val[1])
            if den != 0 and (num % den) == 0:
                return Const(num // den, "i64")
        return None
    # float32 / float64
    if isinstance(val, tuple) and len(val) == 2:
        num, den = int(val[0]), int(val[1])
        if den == 0:
            return None
        fv = float(Fraction(num, den))
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
    else:
        return None
    if not math.isfinite(fv):
        return None
    return Const(fv, dt)


def _uniform_float_val(val: typing.Any) -> float | None:
    """Return finite float for a uniform constant entry, or ``None``."""
    if isinstance(val, tuple) and len(val) == 2:
        num, den = int(val[0]), int(val[1])
        if den == 0:
            return None
        fv = float(Fraction(num, den))
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
        fv = float(val)
    else:
        return None
    return fv if math.isfinite(fv) else None


def _allow_ldg(dt: ScalarType, *, readonly_static: bool) -> bool:
    """CUDA ``__ldg`` has no ``const bool*`` overload; disable it for ``bool``."""
    return readonly_static and dt != "bool"


# ---------------------------------------------------------------------------
# 1. Auto-CSR Utility Kernels (replaces f-strings in dynk_gemm_templates.py)
# ---------------------------------------------------------------------------


def emit_auto_csr_zero_init_via_low_ir(prefix: str) -> tuple[str, str]:
    """Emit ``{prefix}auto_csr_zero_init`` via verified, optimized ``low_ir``."""
    kname = f"{prefix}auto_csr_zero_init"
    idx = Var("idx", "i32")
    n_nodes = Var("n_nodes", "i32")
    n_edges = Var("n_edges", "i64")
    valid_cond = BinaryOp(
        "&&",
        BinaryOp(
            "&&",
            BinaryOp(">", n_nodes, Const(0, "i32"), "bool"),
            BinaryOp("<=", n_nodes, Const(1048576, "i32"), "bool"),
            "bool",
        ),
        BinaryOp(
            "&&",
            BinaryOp(">=", n_edges, Const(0, "i64"), "bool"),
            BinaryOp("<=", n_edges, Const(2147483647, "i64"), "bool"),
            "bool",
        ),
        "bool",
    )
    kernel = KernelFunc(
        name=kname,
        params=(
            BufferParam("row_ptr", "i32", readonly=False, restrict=True),
            ScalarParam("n_nodes", "i32"),
            ScalarParam("n_edges", "i64"),
            BufferParam("d_valid", "i32", readonly=False, restrict=True),
        ),
        body=(
            Let("idx", "i32", IntrinsicIdx("global_id", 0, "i32")),
            IfStmt(
                BinaryOp("==", idx, Const(0, "i32"), "bool"),
                (
                    Store(
                        "d_valid",
                        Const(0, "i32"),
                        SelectOp(
                            valid_cond,
                            Const(1, "i32"),
                            Const(0, "i32"),
                            "i32",
                        ),
                    ),
                ),
            ),
            IfStmt(
                BinaryOp("<=", idx, n_nodes, "bool"),
                (Store("row_ptr", idx, Const(0, "i32")),),
            ),
        ),
        launch_bounds=(256, 1),
        workgroup_size=(256, 1, 1),
        doc="Auto-CSR row_ptr zero-initialization and bounds validation (low_ir).",
    )
    src, _ = _verify_optimize_emit(kernel)
    return src, kname


def emit_auto_csr_mark_via_low_ir(prefix: str) -> tuple[str, str]:
    """Emit ``{prefix}auto_csr_mark`` via verified, optimized ``low_ir``."""
    kname = f"{prefix}auto_csr_mark"
    e = Var("e", "i64")
    n_edges = Var("n_edges", "i64")
    n_nodes = Var("n_nodes", "i32")
    d = Var("d", "i64")
    e_plus_1 = Var("e_plus_1", "i64")
    oob = BinaryOp(
        "||",
        BinaryOp("<", d, Const(0, "i64"), "bool"),
        BinaryOp(">=", d, CastOp(n_nodes, "i64"), "bool"),
        "bool",
    )
    kernel = KernelFunc(
        name=kname,
        params=(
            BufferParam("dst_idx", "i64", readonly=True, restrict=True),
            ScalarParam("n_edges", "i64"),
            ScalarParam("n_nodes", "i32"),
            BufferParam("row_ptr", "i32", readonly=False, restrict=True),
            BufferParam("d_valid", "i32", readonly=False, restrict=True),
        ),
        body=(
            Let("e", "i64", IntrinsicIdx("global_id", 0, "i64")),
            IfStmt(
                BinaryOp("<", e, n_edges, "bool"),
                (
                    Let("d", "i64", Load("dst_idx", e, "i64", readonly_cache=True)),
                    IfStmt(
                        oob,
                        (Store("d_valid", Const(0, "i32"), Const(0, "i32")),),
                        (
                            # Check non-decreasing order without relying on
                            # short-circuiting of an out-of-bounds memory load.
                            DeclVar("is_unsorted", "bool", Const(False, "bool")),
                            IfStmt(
                                BinaryOp(">", e, Const(0, "i64"), "bool"),
                                (
                                    Let(
                                        "prev_d",
                                        "i64",
                                        Load(
                                            "dst_idx",
                                            BinaryOp("-", e, Const(1, "i64"), "i64"),
                                            "i64",
                                            readonly_cache=True,
                                        ),
                                    ),
                                    IfStmt(
                                        BinaryOp("<", d, Var("prev_d", "i64"), "bool"),
                                        (Assign("is_unsorted", Const(True, "bool")),),
                                    ),
                                ),
                            ),
                            IfStmt(
                                Var("is_unsorted", "bool"),
                                (Store("d_valid", Const(0, "i32"), Const(0, "i32")),),
                                (
                                    Let(
                                        "e_plus_1",
                                        "i64",
                                        BinaryOp("+", e, Const(1, "i64"), "i64"),
                                    ),
                                    DeclVar(
                                        "is_last",
                                        "bool",
                                        BinaryOp("==", e_plus_1, n_edges, "bool"),
                                    ),
                                    IfStmt(
                                        UnaryOp("not", Var("is_last", "bool"), "bool"),
                                        (
                                            Let(
                                                "next_d",
                                                "i64",
                                                Load(
                                                    "dst_idx",
                                                    e_plus_1,
                                                    "i64",
                                                    readonly_cache=True,
                                                ),
                                            ),
                                            IfStmt(
                                                BinaryOp(
                                                    "!=",
                                                    d,
                                                    Var("next_d", "i64"),
                                                    "bool",
                                                ),
                                                (
                                                    Assign(
                                                        "is_last", Const(True, "bool")
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                    IfStmt(
                                        Var("is_last", "bool"),
                                        (
                                            Store(
                                                "row_ptr",
                                                BinaryOp(
                                                    "+",
                                                    CastOp(d, "i32"),
                                                    Const(1, "i32"),
                                                    "i32",
                                                ),
                                                CastOp(e_plus_1, "i32"),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
        launch_bounds=(256, 1),
        workgroup_size=(256, 1, 1),
        doc="Auto-CSR sorted dst_idx monotonicity validation and row-end marking (low_ir).",
    )
    src, _ = _verify_optimize_emit(kernel)
    return src, kname


def emit_auto_csr_apply_pfx_via_low_ir(prefix: str) -> tuple[str, str]:
    """Emit ``{prefix}auto_csr_apply_pfx`` via verified, optimized ``low_ir``."""
    kname = f"{prefix}auto_csr_apply_pfx"
    bid = Var("bid", "i32")
    valid = Var("valid", "i32")
    pfx = Var("pfx", "i32")
    base = Var("base", "i32")
    pos = Var("pos", "i32")
    cur = Var("cur", "i32")
    m_len = Var("m_len", "i32")
    kernel = KernelFunc(
        name=kname,
        params=(
            BufferParam("arr", "i32", readonly=False, restrict=True),
            ScalarParam("m_len", "i32"),
            BufferParam("blk_max", "i32", readonly=True, restrict=True),
            BufferParam("d_valid", "i32", readonly=True, restrict=True),
        ),
        body=(
            Let("valid", "i32", Load("d_valid", Const(0, "i32"), "i32")),
            Let("bid", "i32", IntrinsicIdx("block_id", 0, "i32")),
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp("!=", valid, Const(0, "i32"), "bool"),
                    BinaryOp("!=", bid, Const(0, "i32"), "bool"),
                    "bool",
                ),
                (
                    Let(
                        "pfx",
                        "i32",
                        Load(
                            "blk_max",
                            BinaryOp("-", bid, Const(1, "i32"), "i32"),
                            "i32",
                        ),
                    ),
                    Let(
                        "base",
                        "i32",
                        BinaryOp(
                            "+",
                            BinaryOp("*", bid, Const(1024, "i32"), "i32"),
                            BinaryOp(
                                "*",
                                IntrinsicIdx("thread_id", 0, "i32"),
                                Const(4, "i32"),
                                "i32",
                            ),
                            "i32",
                        ),
                    ),
                    ForLoop(
                        "k",
                        Const(0, "i32"),
                        Const(4, "i32"),
                        body=(
                            Let(
                                "pos",
                                "i32",
                                BinaryOp("+", base, Var("k", "i32"), "i32"),
                            ),
                            IfStmt(
                                BinaryOp("<", pos, m_len, "bool"),
                                (
                                    Let("cur", "i32", Load("arr", pos, "i32")),
                                    IfStmt(
                                        BinaryOp("<", cur, pfx, "bool"),
                                        (Store("arr", pos, pfx),),
                                    ),
                                ),
                            ),
                        ),
                        step=Const(1, "i32"),
                        var_dtype="i32",
                        unroll=True,
                    ),
                ),
            ),
        ),
        launch_bounds=(256, 1),
        workgroup_size=(256, 1, 1),
        doc="Auto-CSR block prefix propagation for row_ptr scan (low_ir).",
    )
    src, _ = _verify_optimize_emit(kernel)
    return src, kname


def emit_auto_csr_zero_if_invalid_via_low_ir(
    prefix: str, dtype: str = "float32"
) -> tuple[str, str]:
    """Emit ``{prefix}auto_csr_zero_if_invalid_{f32|f64}`` via verified ``low_ir``."""
    if dtype == "float32":
        dt: ScalarType = "f32"
        suffix = "f32"
    elif dtype == "float64":
        dt = "f64"
        suffix = "f64"
    else:
        raise ValueError(f"unsupported auto_csr_zero_if_invalid dtype: {dtype!r}")
    kname = f"{prefix}auto_csr_zero_if_invalid_{suffix}"
    kernel = KernelFunc(
        name=kname,
        params=(
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("n", "i64"),
            BufferParam("d_valid", "i32", readonly=True, restrict=True),
        ),
        body=(
            Let("valid", "i32", Load("d_valid", Const(0, "i32"), "i32")),
            IfStmt(
                BinaryOp("==", Var("valid", "i32"), Const(0, "i32"), "bool"),
                (
                    ForLoop(
                        "idx",
                        Const(0, "i64"),
                        Var("n", "i64"),
                        body=(Store("dst", Var("idx", "i64"), Const(0.0, dt)),),
                        var_dtype="i64",
                        parallel="grid_stride",
                    ),
                ),
            ),
        ),
        launch_bounds=(256, 1),
        workgroup_size=(256, 1, 1),
        doc=f"Auto-CSR invalid-fallback destination zeroing ({suffix}, low_ir).",
    )
    src, _ = _verify_optimize_emit(kernel)
    return src, kname


# ---------------------------------------------------------------------------
# 2. Batched Static-Arena Zeroing Kernel (replaces f-string in manifest_builder.py)
# ---------------------------------------------------------------------------


def emit_zero_static_batch_via_low_ir(
    prefix: str,
    z_items: typing.Sequence[tuple[int, int]],
) -> tuple[str, str] | None:
    """Emit ``{prefix}zero_static_batch`` via verified ``low_ir`` when 4B-aligned.

    Each CUDA block zeroes one static-arena byte range ``(off, nbytes)`` using
    coalesced 32-bit word stores across 128 threads. Falls back to ``None`` if
    any range is not 4-byte aligned or the batch exceeds 32 ranges.
    """
    if len(z_items) < 2 or len(z_items) > 32:
        return None
    if any((off % 4) != 0 or (nb % 4) != 0 for off, nb in z_items):
        return None
    kname = f"{prefix}zero_static_batch"
    item = Var("item", "i32")
    tid = Var("tid", "i64")
    stmts: list[Stmt] = [
        Let("item", "i32", IntrinsicIdx("block_id", 0, "i32")),
        Let("tid", "i64", IntrinsicIdx("thread_id", 0, "i64")),
    ]
    for idx_z, (z_off, z_nb) in enumerate(z_items):
        off_u32 = z_off // 4
        cnt_u32 = z_nb // 4
        stmts.append(
            IfStmt(
                BinaryOp("==", item, Const(idx_z, "i32"), "bool"),
                (
                    ForLoop(
                        "k",
                        tid,
                        Const(cnt_u32, "i64"),
                        body=(
                            Store(
                                "static_arena_u32",
                                BinaryOp(
                                    "+", Const(off_u32, "i64"), Var("k", "i64"), "i64"
                                ),
                                Const(0, "u32"),
                            ),
                        ),
                        step=Const(128, "i64"),
                        var_dtype="i64",
                    ),
                ),
            )
        )
    kernel = KernelFunc(
        name=kname,
        params=(BufferParam("static_arena_u32", "u32", readonly=False, restrict=True),),
        body=tuple(stmts),
        launch_bounds=(128, 1),
        workgroup_size=(128, 1, 1),
        doc="Batched static-arena zero initialization (low_ir).",
    )
    src, _ = _verify_optimize_emit(kernel)
    return src, kname


# ---------------------------------------------------------------------------
# Shared Pure-Pointwise Expression Lowering (TensorIR -> low_ir Expr + Stmts)
# ---------------------------------------------------------------------------


class _PointwiseLowerer:
    """Lower pure pointwise TensorIR step DAGs into verified ``low_ir`` expressions."""

    def __init__(
        self,
        *,
        plan: typing.Any,
        sym_shapes: typing.Sequence[tuple[SymDim, ...]],
        uniform_constants: typing.Mapping[int, typing.Any],
        static_offsets: typing.Mapping[int, int],
        table_offsets: typing.Mapping[int, int],
        mutable_static_steps: typing.AbstractSet[int],
        dyn_slot_id: typing.Mapping[int, int],
        node_invariant_widths: typing.Mapping[int, int],
        fp16_dyn_steps: typing.AbstractSet[int],
        transposed_ns_slots: typing.Mapping[int, typing.Any] | typing.AbstractSet[int],
        root_sym: str | None,
        root_row_width: int,
        row_var: Var | None,
        col_var: Expr | None,
        local_vars: typing.Mapping[int, Expr] | None = None,
        inline_steps: typing.AbstractSet[int] = frozenset(),
        vec4_base_idx: Expr | None = None,
        vec4_col_base: Expr | None = None,
        vec4_preload_stmts: list[Stmt] | None = None,
    ) -> None:
        self.plan = plan
        self.sym_shapes = sym_shapes
        self.uniform_constants = uniform_constants
        self.static_offsets = static_offsets
        self.table_offsets = table_offsets
        self.mutable_static_steps = mutable_static_steps
        self.dyn_slot_id = dyn_slot_id
        self.node_invariant_widths = node_invariant_widths
        self.fp16_dyn_steps = fp16_dyn_steps
        self.transposed_ns_slots = transposed_ns_slots
        self.root_sym = root_sym
        self.root_row_width = root_row_width
        self.row_var = row_var
        self.col_var = col_var
        self.local_vars: dict[int, Expr] = dict(local_vars) if local_vars else {}
        self.inline_steps = inline_steps
        self.vec4_lane: int | None = None
        self.vec4_lane_idx: Expr | None = None
        self.vec4_base_idx = vec4_base_idx
        self.vec4_col_base = vec4_col_base
        self.vec4_preload_stmts = vec4_preload_stmts
        self.vec4_cache: dict[tuple[str, str], tuple[Var, Var, Var, Var]] = {}
        self.in_params: dict[int, BufferParam] = {}
        self.in_params_order: list[int] = []
        self.in_host_ptrs: dict[int, str] = {}
        self.in_dyn_slots: set[int] = set()
        self.uses_row_var = False
        self.uses_col_var = False
        self._tmp_id = 0

    def _new_tmp(self) -> str:
        name = f"_t{self._tmp_id}"
        self._tmp_id += 1
        return name

    def _bind_input_buffer(self, step_idx: int) -> tuple[str, ScalarType, bool] | None:
        """Register materialized input ``step_idx`` as a typed ``BufferParam``."""
        if (
            step_idx in self.fp16_dyn_steps
            or step_idx in self.node_invariant_widths
            or step_idx in self.table_offsets
            or step_idx in self.transposed_ns_slots
        ):
            return None
        dtype = str(self.plan.steps[step_idx].node.spec.dtype)
        if dtype not in _SUPPORTED_SCALAR_DTYPES:
            return None
        dt = tensor_dtype_to_low_ir(dtype)
        ptr_ty = _LOW_IR_CUDA_PTR_TYPE[dt]
        if step_idx in self.dyn_slot_id:
            sl = self.dyn_slot_id[step_idx]
            if step_idx not in self.in_params:
                bname = f"in_{len(self.in_params_order)}"
                self.in_params[step_idx] = BufferParam(
                    bname, dt, readonly=True, restrict=True
                )
                self.in_params_order.append(step_idx)
                self.in_host_ptrs[step_idx] = (
                    f"reinterpret_cast<const {ptr_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{sl}])"
                )
                self.in_dyn_slots.add(sl)
            return (
                self.in_params[step_idx].name,
                dt,
                _allow_ldg(dt, readonly_static=True),
            )
        if step_idx in self.static_offsets:
            off = self.static_offsets[step_idx]
            is_ro_cache = step_idx not in self.mutable_static_steps
            if step_idx not in self.in_params:
                bname = f"in_{len(self.in_params_order)}"
                self.in_params[step_idx] = BufferParam(
                    bname, dt, readonly=True, restrict=True
                )
                self.in_params_order.append(step_idx)
                self.in_host_ptrs[step_idx] = (
                    f"reinterpret_cast<const {ptr_ty}*>(ctx->static_arena + {off}ULL)"
                )
            return (
                self.in_params[step_idx].name,
                dt,
                _allow_ldg(dt, readonly_static=is_ro_cache),
            )
        return None

    def _same_row_layout(self, shape: tuple[SymDim, ...]) -> bool:
        if self.root_sym is None or self.root_row_width < 1:
            return False
        if not shape or shape[0] != SymDim(self.root_sym, 1):
            return False
        if not all(d.is_static for d in shape[1:]):
            return False
        return int(_sym_product(shape[1:]).factor) == self.root_row_width

    def lower_read(
        self,
        step_idx: int,
        idx_expr: Expr,
        *,
        can_use_row_col: bool,
        stmts: list[Stmt],
    ) -> Expr | None:
        """Lower a read of ``step_idx`` (virtual or materialized) at flat ``idx_expr``."""
        if step_idx in self.local_vars:
            return self.local_vars[step_idx]
        step = self.plan.steps[step_idx]
        dtype = str(step.node.spec.dtype)
        if step_idx in self.uniform_constants:
            return _uniform_val_to_const(self.uniform_constants[step_idx], dtype)
        if not step.virtual and step_idx not in self.inline_steps:
            bound = self._bind_input_buffer(step_idx)
            if bound is None:
                return None
            bname, dt, use_ldg = bound
            if (
                self.vec4_lane is not None
                and self.vec4_preload_stmts is not None
                and dt == "f32"
            ):
                is_aligned_16 = (step_idx in self.dyn_slot_id) or (
                    step_idx in self.static_offsets
                    and (self.static_offsets[step_idx] % 16) == 0
                )
                if is_aligned_16:
                    if (
                        self.vec4_base_idx is not None
                        and idx_expr == self.vec4_lane_idx
                    ):
                        ck = (bname, "base")
                        cached = self.vec4_cache.get(ck)
                        if cached is None:
                            names = tuple(f"_v4_{bname}_{k}" for k in range(4))
                            self.vec4_preload_stmts.append(
                                VectorLoadUnpack(
                                    bname,
                                    self.vec4_base_idx,
                                    names,
                                    "f32",
                                    readonly_cache=use_ldg,
                                )
                            )
                            cached = (
                                Var(names[0], "f32"),
                                Var(names[1], "f32"),
                                Var(names[2], "f32"),
                                Var(names[3], "f32"),
                            )
                            self.vec4_cache[ck] = cached
                        return cached[self.vec4_lane]
                    if (
                        self.vec4_col_base is not None
                        and self.col_var is not None
                        and idx_expr == self.col_var
                    ):
                        ck = (bname, "col")
                        cached = self.vec4_cache.get(ck)
                        if cached is None:
                            names = tuple(f"_vc4_{bname}_{k}" for k in range(4))
                            self.vec4_preload_stmts.append(
                                VectorLoadUnpack(
                                    bname,
                                    self.vec4_col_base,
                                    names,
                                    "f32",
                                    readonly_cache=use_ldg,
                                )
                            )
                            cached = (
                                Var(names[0], "f32"),
                                Var(names[1], "f32"),
                                Var(names[2], "f32"),
                                Var(names[3], "f32"),
                            )
                            self.vec4_cache[ck] = cached
                        return cached[self.vec4_lane]
            return Load(bname, idx_expr, dt, readonly_cache=use_ldg)
        return self.lower_compute(
            step_idx, idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
        )

    def lower_compute(
        self,
        step_idx: int,
        idx_expr: Expr,
        *,
        can_use_row_col: bool,
        stmts: list[Stmt],
    ) -> Expr | None:
        """Lower the pointwise operation at ``step_idx`` into a ``low_ir.Expr``."""
        step = self.plan.steps[step_idx]
        node = step.node
        op = str(node.op)
        dtype = str(node.spec.dtype)
        if dtype not in _SUPPORTED_SCALAR_DTYPES:
            return None
        dt = tensor_dtype_to_low_ir(dtype)
        args = step.inputs
        attrs = node.attrs

        if op == "constant":
            if step_idx in self.uniform_constants:
                return _uniform_val_to_const(self.uniform_constants[step_idx], dtype)
            val = attrs.get("value")
            if isinstance(val, (bool, int, float)) or (
                isinstance(val, tuple) and len(val) == 2
            ):
                return _uniform_val_to_const(val, dtype)
            return None

        if op in ("reshape", "stop_gradient"):
            ch = args[0]
            ch_rc = can_use_row_col and self._same_row_layout(self.sym_shapes[ch])
            return self.lower_read(ch, idx_expr, can_use_row_col=ch_rc, stmts=stmts)

        if op == "transpose":
            ch = args[0]
            if not _is_order_preserving_transpose(self.sym_shapes[ch], attrs["axes"]):
                return None
            ch_rc = can_use_row_col and self._same_row_layout(self.sym_shapes[ch])
            return self.lower_read(ch, idx_expr, can_use_row_col=ch_rc, stmts=stmts)

        if op == "broadcast":
            ch = args[0]
            in_sh = self.sym_shapes[ch]
            out_sh = self.sym_shapes[step_idx]
            axes = tuple(int(ax) for ax in attrs["axes"])
            in_prod = _sym_product(in_sh)
            # Case 1: Scalar / 1-element static broadcast.
            if in_prod.is_static and int(in_prod.factor) == 1:
                return self.lower_read(
                    ch, Const(0, "i64"), can_use_row_col=False, stmts=stmts
                )
            # Case 2: Row-decomposed `(sym, W)` broadcast from `(sym, 1..)` or `(W,)`.
            if (
                can_use_row_col
                and self._same_row_layout(out_sh)
                and self.row_var is not None
                and self.col_var is not None
            ):
                # Subcase 2a: Per-row scalar broadcast `(sym,)` / `(sym, 1)` -> `(sym, W)`.
                if (
                    len(axes) >= 1
                    and axes[0] == 0
                    and in_sh
                    and in_sh[0] == out_sh[0]
                    and all(d == SymDim(None, 1) for d in in_sh[1:])
                ):
                    self.uses_row_var = True
                    return self.lower_read(
                        ch, self.row_var, can_use_row_col=False, stmts=stmts
                    )
                # Subcase 2b: Trailing static vector broadcast `(W,)` -> `(sym, W)`.
                non_unit_out = [
                    ax for ax in range(1, len(out_sh)) if out_sh[ax] != SymDim(None, 1)
                ]
                non_unit_in = [k for k, d in enumerate(in_sh) if d != SymDim(None, 1)]
                if (
                    0 not in axes
                    and all(d.is_static for d in in_sh)
                    and len(non_unit_in) == len(non_unit_out)
                    and all(
                        axes[k_in] == ax_out and in_sh[k_in] == out_sh[ax_out]
                        for k_in, ax_out in zip(non_unit_in, non_unit_out, strict=True)
                    )
                ):
                    self.uses_col_var = True
                    return self.lower_read(
                        ch, self.col_var, can_use_row_col=False, stmts=stmts
                    )
            return None

        if op == "cast":
            src_dt_s = str(self.plan.steps[args[0]].node.spec.dtype)
            if src_dt_s not in _SUPPORTED_SCALAR_DTYPES:
                return None
            src_e = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if src_e is None:
                return None
            return CastOp(src_e, dt)

        if op == "add":
            if dt == "bool":
                return None
            coeffs = attrs["coefficients"]
            terms: list[Expr] = []
            for ch, cf in zip(args, coeffs, strict=True):
                num, den = int(cf[0]), int(cf[1])
                if num == 0:
                    continue
                v = self.lower_read(
                    ch, idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
                )
                if v is None:
                    return None
                if (num, den) == (1, 1):
                    terms.append(v)
                elif (num, den) == (-1, 1):
                    terms.append(UnaryOp("neg", v, dt))
                else:
                    if dt == "i64":
                        if den == 0 or (num % den) != 0:
                            return None
                        cf_c = Const(num // den, "i64")
                    else:
                        if den == 0:
                            return None
                        cf_c = Const(float(Fraction(num, den)), dt)
                    terms.append(BinaryOp("*", cf_c, v, dt))
            if not terms:
                return _zero_const(dt)
            acc = terms[0]
            for term in terms[1:]:
                acc = BinaryOp("+", acc, term, dt)
            return acc

        if op == "multiply":
            if dt == "bool":
                return None
            lhs = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            rhs = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if lhs is None or rhs is None:
                return None
            return BinaryOp("*", lhs, rhs, dt)

        if op == "divide":
            if dt not in ("f32", "f64"):
                return None
            lhs = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if lhs is None:
                return None
            if args[1] in self.uniform_constants:
                c = _uniform_float_val(self.uniform_constants[args[1]])
                if c is not None and c != 0.0:
                    if dt == "f32":
                        return BinaryOp("*", lhs, Const(1.0 / c, "f32"), "f32")
                    return BinaryOp("/", lhs, Const(c, "f64"), "f64")
            rhs = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if rhs is None:
                return None
            # Bind denominator once so safe zero-guard does not re-evaluate rhs.
            if not isinstance(rhs, (Var, Const)):
                den_name = self._new_tmp()
                stmts.append(Let(den_name, dt, rhs))
                rhs = Var(den_name, dt)
            return SelectOp(
                BinaryOp("==", rhs, Const(0.0, dt), "bool"),
                Const(0.0, dt),
                BinaryOp("/", lhs, rhs, dt),
                dt,
            )

        if op in _UNARY_MATH_OPS:
            if dt not in ("f32", "f64"):
                return None
            arg_e = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if arg_e is None:
                return None
            return MathCall(op, (arg_e,), dt)

        if op == "power":
            if dt not in ("f32", "f64"):
                return None
            num, den = int(attrs["exponent"][0]), int(attrs["exponent"][1])
            arg_e = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if arg_e is None:
                return None
            if (num, den) == (0, 1):
                return Const(1.0, dt)
            if (num, den) == (1, 1):
                return arg_e
            if (num, den) == (2, 1):
                if not isinstance(arg_e, (Var, Const)):
                    tname = self._new_tmp()
                    stmts.append(Let(tname, dt, arg_e))
                    arg_e = Var(tname, dt)
                return BinaryOp("*", arg_e, arg_e, dt)
            if (num, den) == (3, 1):
                if not isinstance(arg_e, (Var, Const)):
                    tname = self._new_tmp()
                    stmts.append(Let(tname, dt, arg_e))
                    arg_e = Var(tname, dt)
                return BinaryOp("*", BinaryOp("*", arg_e, arg_e, dt), arg_e, dt)
            if (num, den) == (1, 2):
                return MathCall("sqrt", (arg_e,), dt)
            if (num, den) == (-1, 2):
                return MathCall("rsqrt", (arg_e,), dt)
            if (num, den) == (-1, 1):
                if not isinstance(arg_e, (Var, Const)):
                    tname = self._new_tmp()
                    stmts.append(Let(tname, dt, arg_e))
                    arg_e = Var(tname, dt)
                return SelectOp(
                    BinaryOp("==", arg_e, Const(0.0, dt), "bool"),
                    Const(0.0, dt),
                    BinaryOp("/", Const(1.0, dt), arg_e, dt),
                    dt,
                )
            return None

        if op == "atan2":
            if dt not in ("f32", "f64"):
                return None
            a0 = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            a1 = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if a0 is None or a1 is None:
                return None
            return MathCall("atan2", (a0, a1), dt)

        if op in _COMPARISON_OPS:
            a0 = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            a1 = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if a0 is None or a1 is None:
                return None
            return BinaryOp(_COMPARISON_OPS[op], a0, a1, "bool")

        if op == "logical_and":
            a0 = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            a1 = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if a0 is None or a1 is None:
                return None
            return BinaryOp("&&", a0, a1, "bool")

        if op == "logical_or":
            a0 = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            a1 = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if a0 is None or a1 is None:
                return None
            return BinaryOp("||", a0, a1, "bool")

        if op == "logical_not":
            a0 = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if a0 is None:
                return None
            return UnaryOp("not", a0, "bool")

        if op == "where":
            cond = self.lower_read(
                args[0], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            tv = self.lower_read(
                args[1], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            fv = self.lower_read(
                args[2], idx_expr, can_use_row_col=can_use_row_col, stmts=stmts
            )
            if cond is None or tv is None or fv is None:
                return None
            return SelectOp(cond, tv, fv, dt)

        return None


# ---------------------------------------------------------------------------
# 3. Standalone Generic Pointwise Kernels (replaces f-strings in generic_fallback_emit.py)
# ---------------------------------------------------------------------------


def try_emit_generic_pointwise_kernel_via_low_ir(
    ctx: StepEmitContext,
    i: int,
    step: typing.Any,
    *,
    kname: str,
    cnt_expr: str,
    is_load_time: bool,
) -> tuple[str, str] | None:
    """Try to emit standalone step ``i`` as a verified, optimized ``low_ir`` pointwise kernel.

    Returns ``(kernel_cuda_source, launch_stmt)`` on success, or ``None`` if the
    step requires specialized non-pointwise/lowp/transposed fallback codegen.
    """
    if (
        i in ctx.node_invariant_widths
        or i in ctx.fp16_dyn_steps
        or i in ctx.transposed_ns_slots
    ):
        return None
    dtype = str(step.node.spec.dtype)
    if dtype not in _SUPPORTED_SCALAR_DTYPES:
        return None
    out_dt = tensor_dtype_to_low_ir(dtype)
    out_ptr_ty = _LOW_IR_CUDA_PTR_TYPE[out_dt]

    if i in ctx.dyn_slot_id:
        out_slot: int | None = ctx.dyn_slot_id[i]
        out_host_ptr = f"reinterpret_cast<{out_ptr_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}])"
    elif i in ctx.static_offsets:
        out_slot = None
        out_host_ptr = f"reinterpret_cast<{out_ptr_ty}*>(ctx->static_arena + {ctx.static_offsets[i]}ULL)"
    else:
        return None

    out_sh = ctx.sym_shapes[i]
    total_sym = _sym_product(out_sh)
    lead_sym = (
        total_sym.sym
        if (total_sym.sym is not None and _leading_sym_axis(out_sh, total_sym.sym) == 0)
        else None
    )
    row_w = int(total_sym.factor) if lead_sym is not None else 0
    row_var = Var("row_i", "i64") if (lead_sym is not None and row_w >= 1) else None
    col_var = Var("col", "i64") if (lead_sym is not None and row_w >= 1) else None

    lowerer = _PointwiseLowerer(
        plan=ctx.plan,
        sym_shapes=ctx.sym_shapes,
        uniform_constants=ctx.uniform_constants,
        static_offsets=ctx.static_offsets,
        table_offsets=ctx.table_offsets,
        mutable_static_steps=ctx.mutable_static_steps,
        dyn_slot_id=ctx.dyn_slot_id,
        node_invariant_widths=ctx.node_invariant_widths,
        fp16_dyn_steps=ctx.fp16_dyn_steps,
        transposed_ns_slots=ctx.transposed_ns_slots,
        root_sym=lead_sym,
        root_row_width=row_w,
        row_var=row_var,
        col_var=col_var,
    )

    idx_v = Var("idx", "i64")
    inner_stmts: list[Stmt] = []
    val_expr = lowerer.lower_compute(
        i,
        idx_v,
        can_use_row_col=(row_var is not None),
        stmts=inner_stmts,
    )
    if val_expr is None:
        return None
    if out_slot is not None and out_slot in lowerer.in_dyn_slots:
        return None

    prefix_stmts: list[Stmt] = []
    if lowerer.uses_row_var:
        prefix_stmts.append(
            Let(
                "row_i",
                "i64",
                idx_v
                if row_w == 1
                else BinaryOp("/", idx_v, Const(row_w, "i64"), "i64"),
            )
        )
    if lowerer.uses_col_var:
        prefix_stmts.append(
            Let(
                "col",
                "i64",
                Const(0, "i64")
                if row_w == 1
                else BinaryOp("%", idx_v, Const(row_w, "i64"), "i64"),
            )
        )

    loop_body = (*prefix_stmts, *inner_stmts, Store("out", idx_v, val_expr))
    ordered_in_steps = lowerer.in_params_order
    params: tuple[KernelParam, ...] = (
        ScalarParam("count", "i64"),
        *(lowerer.in_params[s] for s in ordered_in_steps),
        BufferParam("out", out_dt, readonly=False, restrict=True),
    )
    kernel = KernelFunc(
        name=kname,
        params=params,
        body=(
            ForLoop(
                "idx",
                Const(0, "i64"),
                Var("count", "i64"),
                body=loop_body,
                var_dtype="i64",
                parallel="grid_stride",
            ),
        ),
        launch_bounds=(256, 1),
        workgroup_size=(256, 1, 1),
        doc=f"Standalone pointwise step {i} ({step.node.op}, low_ir).",
    )
    ksrc, opt_kernel = _verify_optimize_emit(kernel)
    # Defer pure constant-zero fills of dynamic buffers to generic_fallback_emit's
    # cudaMemsetAsync fast path rather than launching a fill kernel.
    if (
        i in ctx.dyn_slot_id
        and len(opt_kernel.body) == 1
        and isinstance(opt_kernel.body[0], ForLoop)
        and len(opt_kernel.body[0].body) == 1
        and isinstance(opt_kernel.body[0].body[0], Store)
        and isinstance(opt_kernel.body[0].body[0].value, Const)
        and not bool(opt_kernel.body[0].body[0].value.value)
    ):
        return None

    call_args = ", ".join(
        ["cnt", *(lowerer.in_host_ptrs[s] for s in ordered_in_steps), out_host_ptr]
    )
    launch_cfg = "blks, 256" if is_load_time else "blks, 256, 0, stream"
    launch_stmt = (
        f"  {{\n"
        f"    const int64_t cnt = {cnt_expr};\n"
        f"    if (cnt > 0) {{\n"
        f"      const int blks = static_cast<int>(std::min<int64_t>((cnt + 255LL) / 256LL, 2147483647LL));\n"
        f"      {kname}<<<{launch_cfg}>>>({call_args});\n"
        f"    }}\n"
        f"  }}"
    )
    return ksrc, launch_stmt


# ---------------------------------------------------------------------------
# 4. Standalone Row / Inner-Axis & Outer-Prefix Reduction Kernels
#    (replaces f-strings in step_emitters/reduction_einsum_emit.py)
# ---------------------------------------------------------------------------


def _reduction_identity(op: WarpReduceOp, dt: ScalarType) -> Const:
    if op == "sum":
        return Const(0.0, dt)
    if op == "max":
        return Const(float("-inf"), dt)
    return Const(float("inf"), dt)


def _reduction_combine(
    op: WarpReduceOp, acc_name: str, val: Expr, dt: ScalarType
) -> Stmt:
    if op == "sum":
        return Assign(acc_name, val, "+=")
    fn = "max" if op == "max" else "min"
    return Assign(acc_name, MathCall(fn, (Var(acc_name, dt), val), dt), "=")


def try_emit_row_reduction_kernel_via_low_ir(
    ctx: StepEmitContext,
    i: int,
    step: typing.Any,
) -> tuple[str, str, str, str, str, bool] | None:
    """Try to emit a standalone reduction step via verified, optimized ``low_ir``.

    Handles two contiguous production families:
    1. **Contiguous inner-axis reductions** (``sum`` / ``max`` / ``min`` over a
       trailing static suffix of extent ``K >= 1``):
       - ``K >= 512``: 128-thread block-cooperative reduction using ``WarpReduce``
         + ``SharedBuffer`` + ``Barrier("block_sync")``.
       - ``32 <= K < 512``: 1 warp per output row (8 rows per 256-thread block)
         using ``WarpReduce``.
       - ``1 <= K < 32``: 1 thread per output row with grid-stride loop and
         unrolled inner reduction loop (covers ``reduce_max`` / ``reduce_min``
         and small ``reduce_sum`` that previously fell back to ``step_gen``).
    2. **Contiguous outer-prefix dynamic ``reduce_sum``** (e.g. ``(N, W) -> (W,)``
       with static ``W >= 8``): 2D coalesced block-cooperative reduction with
       ``SharedBuffer``, ``Barrier("block_sync")``, and ``AtomicAdd``.

    Returns ``(kname, ksrc, full_stmt, chunk_stmt, pre_zero_stmt, is_outer_dyn)``
    or ``None`` if ineligible.
    """
    node = step.node
    if node.op != "reduce":
        return None
    red_op_s = str(node.attrs.get("operation", "sum"))
    if red_op_s == "sum":
        red_op: WarpReduceOp = "sum"
    elif red_op_s == "max":
        red_op = "max"
    elif red_op_s == "min":
        red_op = "min"
    else:
        return None
    dtype = str(node.spec.dtype)
    if dtype not in ("float32", "float64"):
        return None
    is_node_inv = i in ctx.node_invariant_widths
    is_load_time = (not ctx.is_dynamic_step[i]) and (not ctx.depends_on_dyn_input[i])
    if is_node_inv or is_load_time or i in ctx.fp16_dyn_steps:
        return None
    if i in ctx.transposed_ns_slots:
        return None

    child_r = step.inputs[0]
    src_s_r = ctx.sym_shapes[child_r]
    red_axes_r = tuple(int(ax) for ax in node.attrs["axes"])
    if not red_axes_r:
        return None
    red_shape_r = tuple(src_s_r[ax] for ax in red_axes_r)
    red_dim_r = _sym_product(red_shape_r)
    total_sym = _sym_product(ctx.sym_shapes[i])

    out_dt = tensor_dtype_to_low_ir(dtype)
    out_ptr_ty = _LOW_IR_CUDA_PTR_TYPE[out_dt]
    acc_dt_s = _accumulation_dtype(ctx.plan, i)
    acc_dt = tensor_dtype_to_low_ir(acc_dt_s)

    if i in ctx.dyn_slot_id:
        out_slot: int | None = ctx.dyn_slot_id[i]
        out_host_ptr = f"reinterpret_cast<{out_ptr_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_slot}])"
    elif i in ctx.static_offsets:
        out_slot = None
        out_host_ptr = f"reinterpret_cast<{out_ptr_ty}*>(ctx->static_arena + {ctx.static_offsets[i]}ULL)"
    else:
        return None

    cnt_expr = (
        f"{total_sym.factor}LL"
        if total_sym.sym is None
        else f"({total_sym.factor}LL * ctx->sym_extents[{ctx.sym_ids[total_sym.sym]}])"
    )

    # Case A: Contiguous trailing static inner-axis reduction.
    is_trailing_inner = red_axes_r == tuple(
        range(len(src_s_r) - len(red_axes_r), len(src_s_r))
    )
    if is_trailing_inner and red_dim_r.is_static and int(red_dim_r.factor) >= 1:
        k_len = int(red_dim_r.factor)
        src_flat_expr = BinaryOp(
            "+",
            BinaryOp("*", Var("idx", "i64"), Const(k_len, "i64"), "i64"),
            Var("red_r", "i64"),
            "i64",
        )
        lowerer = _PointwiseLowerer(
            plan=ctx.plan,
            sym_shapes=ctx.sym_shapes,
            uniform_constants=ctx.uniform_constants,
            static_offsets=ctx.static_offsets,
            table_offsets=ctx.table_offsets,
            mutable_static_steps=ctx.mutable_static_steps,
            dyn_slot_id=ctx.dyn_slot_id,
            node_invariant_widths=ctx.node_invariant_widths,
            fp16_dyn_steps=ctx.fp16_dyn_steps,
            transposed_ns_slots=ctx.transposed_ns_slots,
            root_sym=None,
            root_row_width=0,
            row_var=None,
            col_var=None,
        )
        elem_stmts: list[Stmt] = []
        elem_expr = lowerer.lower_read(
            child_r, src_flat_expr, can_use_row_col=False, stmts=elem_stmts
        )
        if elem_expr is None:
            return None
        if out_slot is not None and out_slot in lowerer.in_dyn_slots:
            return None

        val_for_acc = (
            CastOp(elem_expr, acc_dt) if elem_expr.dtype != acc_dt else elem_expr
        )
        acc_to_out = (
            CastOp(Var("acc", acc_dt), out_dt)
            if acc_dt != out_dt
            else Var("acc", acc_dt)
        )
        ordered_in_steps = lowerer.in_params_order
        params: tuple[KernelParam, ...] = (
            ScalarParam("count", "i64"),
            *(lowerer.in_params[s] for s in ordered_in_steps),
            BufferParam("out", out_dt, readonly=False, restrict=True),
        )
        call_args = ", ".join(
            ["cnt", *(lowerer.in_host_ptrs[s] for s in ordered_in_steps), out_host_ptr]
        )

        if k_len >= 512:
            # 1 block (128 threads = 4 warps) per output row.
            kname = f"{ctx.prefix}step_{i}_coop_red"
            tid = Var("tid", "i32")
            lane = Var("lane", "i32")
            warp = Var("warp", "i32")
            idx_v = Var("idx", "i64")
            sm_combine = _reduction_combine(
                red_op,
                "tot",
                Load("sm_w", Var("w", "i32"), acc_dt, memspace="shared"),
                acc_dt,
            )
            tot_to_out = (
                CastOp(Var("tot", acc_dt), out_dt)
                if acc_dt != out_dt
                else Var("tot", acc_dt)
            )
            kernel = KernelFunc(
                name=kname,
                params=params,
                shared_buffers=(SharedBuffer("sm_w", acc_dt, 4, align=16),),
                body=(
                    Let("idx", "i64", IntrinsicIdx("block_id", 0, "i64")),
                    # blockIdx.x < count is CTA-uniform so Barrier inside is safe.
                    IfStmt(
                        BinaryOp("<", idx_v, Var("count", "i64"), "bool"),
                        (
                            Let("tid", "i32", IntrinsicIdx("thread_id", 0, "i32")),
                            Let("lane", "i32", IntrinsicIdx("lane_id", 0, "i32")),
                            Let("warp", "i32", IntrinsicIdx("warp_id", 0, "i32")),
                            DeclVar("acc", acc_dt, _reduction_identity(red_op, acc_dt)),
                            ForLoop(
                                "red_r",
                                CastOp(tid, "i64"),
                                Const(k_len, "i64"),
                                body=(
                                    *elem_stmts,
                                    _reduction_combine(
                                        red_op, "acc", val_for_acc, acc_dt
                                    ),
                                ),
                                step=Const(128, "i64"),
                                var_dtype="i64",
                            ),
                            WarpReduce(red_op, "acc", "acc", width=32, dtype=acc_dt),
                            IfStmt(
                                BinaryOp("==", lane, Const(0, "i32"), "bool"),
                                (
                                    Store(
                                        "sm_w",
                                        warp,
                                        Var("acc", acc_dt),
                                        memspace="shared",
                                    ),
                                ),
                            ),
                            Barrier("block_sync"),
                            IfStmt(
                                BinaryOp("==", tid, Const(0, "i32"), "bool"),
                                (
                                    DeclVar(
                                        "tot",
                                        acc_dt,
                                        Load(
                                            "sm_w",
                                            Const(0, "i32"),
                                            acc_dt,
                                            memspace="shared",
                                        ),
                                    ),
                                    ForLoop(
                                        "w",
                                        Const(1, "i32"),
                                        Const(4, "i32"),
                                        body=(sm_combine,),
                                        step=Const(1, "i32"),
                                        var_dtype="i32",
                                        unroll=True,
                                    ),
                                    Store("out", idx_v, tot_to_out),
                                ),
                            ),
                        ),
                        uniform=True,
                    ),
                ),
                launch_bounds=(128, 1),
                workgroup_size=(128, 1, 1),
                doc=f"Block-cooperative inner-axis {red_op} reduction step {i} (low_ir).",
            )
            ksrc, _ = _verify_optimize_emit(kernel)
            launch_stmt = (
                f"  {{\n"
                f"    const int64_t cnt = {cnt_expr};\n"
                f"    if (cnt > 0) {{\n"
                f"      {kname}<<<static_cast<int>(cnt), 128, 0, stream>>>({call_args});\n"
                f"    }}\n"
                f"  }}"
            )
            return kname, ksrc, launch_stmt, "", "", False

        if k_len >= 32:
            # 1 warp (32 lanes) per output row, 8 rows per 256-thread block.
            kname = f"{ctx.prefix}step_{i}_coop_red"
            idx_v = Var("idx", "i64")
            lane = Var("lane", "i32")
            kernel = KernelFunc(
                name=kname,
                params=params,
                body=(
                    Let(
                        "idx",
                        "i64",
                        BinaryOp(
                            "+",
                            BinaryOp(
                                "*",
                                IntrinsicIdx("block_id", 0, "i64"),
                                Const(8, "i64"),
                                "i64",
                            ),
                            IntrinsicIdx("warp_id", 0, "i64"),
                            "i64",
                        ),
                    ),
                    IfStmt(
                        BinaryOp("<", idx_v, Var("count", "i64"), "bool"),
                        (
                            Let("lane", "i32", IntrinsicIdx("lane_id", 0, "i32")),
                            DeclVar("acc", acc_dt, _reduction_identity(red_op, acc_dt)),
                            ForLoop(
                                "red_r",
                                CastOp(lane, "i64"),
                                Const(k_len, "i64"),
                                body=(
                                    *elem_stmts,
                                    _reduction_combine(
                                        red_op, "acc", val_for_acc, acc_dt
                                    ),
                                ),
                                step=Const(32, "i64"),
                                var_dtype="i64",
                            ),
                            WarpReduce(red_op, "acc", "acc", width=32, dtype=acc_dt),
                            IfStmt(
                                BinaryOp("==", lane, Const(0, "i32"), "bool"),
                                (Store("out", idx_v, acc_to_out),),
                            ),
                        ),
                        uniform=True,
                    ),
                ),
                launch_bounds=(256, 1),
                workgroup_size=(256, 1, 1),
                doc=f"Warp-cooperative inner-axis {red_op} reduction step {i} (low_ir).",
            )
            ksrc, _ = _verify_optimize_emit(kernel)
            launch_stmt = (
                f"  {{\n"
                f"    const int64_t cnt = {cnt_expr};\n"
                f"    if (cnt > 0) {{\n"
                f"      const int blks = static_cast<int>((cnt + 7LL) / 8LL);\n"
                f"      {kname}<<<blks, 256, 0, stream>>>({call_args});\n"
                f"    }}\n"
                f"  }}"
            )
            return kname, ksrc, launch_stmt, "", "", False

        # Small static inner reduction (1 <= K < 32): 1 thread per row, unrolled.
        kname = f"{ctx.prefix}step_{i}_row_red"
        idx_v = Var("idx", "i64")
        kernel = KernelFunc(
            name=kname,
            params=params,
            body=(
                ForLoop(
                    "idx",
                    Const(0, "i64"),
                    Var("count", "i64"),
                    body=(
                        DeclVar("acc", acc_dt, _reduction_identity(red_op, acc_dt)),
                        ForLoop(
                            "red_r",
                            Const(0, "i64"),
                            Const(k_len, "i64"),
                            body=(
                                *elem_stmts,
                                _reduction_combine(red_op, "acc", val_for_acc, acc_dt),
                            ),
                            step=Const(1, "i64"),
                            var_dtype="i64",
                            unroll=(k_len <= 16),
                        ),
                        Store("out", idx_v, acc_to_out),
                    ),
                    var_dtype="i64",
                    parallel="grid_stride",
                ),
            ),
            launch_bounds=(256, 1),
            workgroup_size=(256, 1, 1),
            doc=f"Per-row unrolled inner-axis {red_op} reduction step {i} (low_ir).",
        )
        ksrc, _ = _verify_optimize_emit(kernel)
        launch_stmt = (
            f"  {{\n"
            f"    const int64_t cnt = {cnt_expr};\n"
            f"    if (cnt > 0) {{\n"
            f"      const int blks = static_cast<int>(std::min<int64_t>((cnt + 255LL) / 256LL, 2147483647LL));\n"
            f"      {kname}<<<blks, 256, 0, stream>>>({call_args});\n"
            f"    }}\n"
            f"  }}"
        )
        return kname, ksrc, launch_stmt, "", "", False

    # Case B: Contiguous leading dynamic outer-prefix sum reduction `(dyn, W) -> (W,)`.
    is_outer_prefix_sum = (
        red_op == "sum"
        and (not red_dim_r.is_static)
        and red_dim_r.sym is not None
        and red_axes_r == tuple(range(len(red_axes_r)))
        and total_sym.is_static
        and int(total_sym.factor) >= 8
    )
    if is_outer_prefix_sum:
        assert red_dim_r.sym is not None
        w_out = int(total_sym.factor)
        src_flat_expr = BinaryOp(
            "+",
            BinaryOp("*", Var("red_r", "i64"), Const(w_out, "i64"), "i64"),
            Var("idx", "i64"),
            "i64",
        )
        lowerer = _PointwiseLowerer(
            plan=ctx.plan,
            sym_shapes=ctx.sym_shapes,
            uniform_constants=ctx.uniform_constants,
            static_offsets=ctx.static_offsets,
            table_offsets=ctx.table_offsets,
            mutable_static_steps=ctx.mutable_static_steps,
            dyn_slot_id=ctx.dyn_slot_id,
            node_invariant_widths=ctx.node_invariant_widths,
            fp16_dyn_steps=ctx.fp16_dyn_steps,
            transposed_ns_slots=ctx.transposed_ns_slots,
            root_sym=None,
            root_row_width=0,
            row_var=None,
            col_var=None,
        )
        elem_stmts = []
        elem_expr = lowerer.lower_read(
            child_r, src_flat_expr, can_use_row_col=False, stmts=elem_stmts
        )
        if elem_expr is None:
            return None
        if out_slot is not None and out_slot in lowerer.in_dyn_slots:
            return None

        val_for_acc = (
            CastOp(elem_expr, acc_dt) if elem_expr.dtype != acc_dt else elem_expr
        )
        bx_r = (
            32
            if w_out <= 32
            else (64 if w_out <= 64 else (128 if w_out <= 128 else 256))
        )
        by_r = 256 // bx_r
        kname = f"{ctx.prefix}step_{i}_coop_red"
        tx = Var("tx", "i32")
        ty = Var("ty", "i32")
        idx_v = Var("idx", "i64")
        count_v = Var("count", "i64")
        red_end_v = Var("red_end", "i64")
        accum_only_v = Var("accum_only", "i32")
        direct_store_cond = BinaryOp(
            "&&",
            BinaryOp("==", accum_only_v, Const(0, "i32"), "bool"),
            BinaryOp("==", IntrinsicIdx("grid_dim", 1, "i32"), Const(1, "i32"), "bool"),
            "bool",
        )

        body_stmts: list[Stmt] = [
            Let("tx", "i32", IntrinsicIdx("thread_id", 0, "i32")),
            Let("ty", "i32", IntrinsicIdx("thread_id", 1, "i32")),
            Let(
                "idx",
                "i64",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "*",
                        IntrinsicIdx("block_id", 0, "i64"),
                        Const(bx_r, "i64"),
                        "i64",
                    ),
                    CastOp(tx, "i64"),
                    "i64",
                ),
            ),
            DeclVar("acc", acc_dt, Const(0.0, acc_dt)),
            IfStmt(
                BinaryOp("<", idx_v, count_v, "bool"),
                (
                    Let(
                        "stride",
                        "i64",
                        BinaryOp(
                            "*",
                            IntrinsicIdx("grid_dim", 1, "i64"),
                            Const(by_r, "i64"),
                            "i64",
                        ),
                    ),
                    ForLoop(
                        "red_r",
                        BinaryOp(
                            "+",
                            BinaryOp(
                                "*",
                                IntrinsicIdx("block_id", 1, "i64"),
                                Const(by_r, "i64"),
                                "i64",
                            ),
                            CastOp(ty, "i64"),
                            "i64",
                        ),
                        red_end_v,
                        body=(*elem_stmts, Assign("acc", val_for_acc, "+=")),
                        step=Var("stride", "i64"),
                        var_dtype="i64",
                    ),
                ),
            ),
        ]
        shared_bufs: tuple[SharedBuffer, ...] = ()
        if by_r > 1:
            shared_bufs = (SharedBuffer("sm_c", acc_dt, by_r * bx_r, align=16),)
            sum_to_out = (
                CastOp(Var("sum", acc_dt), out_dt)
                if acc_dt != out_dt
                else Var("sum", acc_dt)
            )
            body_stmts.extend(
                (
                    Store(
                        "sm_c",
                        BinaryOp(
                            "+",
                            BinaryOp("*", ty, Const(bx_r, "i32"), "i32"),
                            tx,
                            "i32",
                        ),
                        Var("acc", acc_dt),
                        memspace="shared",
                    ),
                    Barrier("block_sync"),
                    IfStmt(
                        BinaryOp(
                            "&&",
                            BinaryOp("==", ty, Const(0, "i32"), "bool"),
                            BinaryOp("<", idx_v, count_v, "bool"),
                            "bool",
                        ),
                        (
                            DeclVar(
                                "sum",
                                acc_dt,
                                Load("sm_c", tx, acc_dt, memspace="shared"),
                            ),
                            ForLoop(
                                "r",
                                Const(1, "i32"),
                                Const(by_r, "i32"),
                                body=(
                                    Assign(
                                        "sum",
                                        Load(
                                            "sm_c",
                                            BinaryOp(
                                                "+",
                                                BinaryOp(
                                                    "*",
                                                    Var("r", "i32"),
                                                    Const(bx_r, "i32"),
                                                    "i32",
                                                ),
                                                tx,
                                                "i32",
                                            ),
                                            acc_dt,
                                            memspace="shared",
                                        ),
                                        "+=",
                                    ),
                                ),
                                step=Const(1, "i32"),
                                var_dtype="i32",
                                unroll=True,
                            ),
                            Let("out_v", out_dt, sum_to_out),
                            IfStmt(
                                direct_store_cond,
                                (Store("out", idx_v, Var("out_v", out_dt)),),
                                (AtomicAdd("out", idx_v, Var("out_v", out_dt)),),
                            ),
                        ),
                    ),
                )
            )
        else:
            acc_to_out = (
                CastOp(Var("acc", acc_dt), out_dt)
                if acc_dt != out_dt
                else Var("acc", acc_dt)
            )
            body_stmts.append(
                IfStmt(
                    BinaryOp("<", idx_v, count_v, "bool"),
                    (
                        Let("out_v", out_dt, acc_to_out),
                        IfStmt(
                            direct_store_cond,
                            (Store("out", idx_v, Var("out_v", out_dt)),),
                            (AtomicAdd("out", idx_v, Var("out_v", out_dt)),),
                        ),
                    ),
                )
            )

        ordered_in_steps = lowerer.in_params_order
        params = (
            ScalarParam("count", "i64"),
            ScalarParam("red_end", "i64"),
            ScalarParam("accum_only", "i32"),
            *(lowerer.in_params[s] for s in ordered_in_steps),
            BufferParam("out", out_dt, readonly=False, restrict=True),
        )
        kernel = KernelFunc(
            name=kname,
            params=params,
            shared_buffers=shared_bufs,
            body=tuple(body_stmts),
            launch_bounds=(256, 1),
            workgroup_size=(bx_r, by_r, 1),
            doc=f"2D coalesced outer-prefix sum reduction step {i} (low_ir).",
        )
        ksrc, _ = _verify_optimize_emit(kernel)

        red_end_host = (
            f"ctx->sym_extents[{ctx.sym_ids[red_dim_r.sym]}]"
            if red_dim_r.factor == 1
            else f"({red_dim_r.factor}LL * ctx->sym_extents[{ctx.sym_ids[red_dim_r.sym]}])"
        )
        gx_r = (w_out + bx_r - 1) // bx_r
        tile_div_r = max(1, by_r * 32)
        ptr_args_tail = ", ".join(
            [*(lowerer.in_host_ptrs[s] for s in ordered_in_steps), out_host_ptr]
        )
        full_stmt = (
            f"  {{\n"
            f"    const int64_t cnt = {cnt_expr};\n"
            f"    const int64_t red_end = {red_end_host};\n"
            f"    if (cnt > 0) {{\n"
            f"      if (red_end <= 0) {{\n"
            f"        cudaMemsetAsync({out_host_ptr}, 0, static_cast<size_t>(cnt) * sizeof({out_ptr_ty}), stream);\n"
            f"      }} else {{\n"
            f"        int k_tiles = static_cast<int>((red_end + {tile_div_r - 1}LL) / {tile_div_r}LL);\n"
            f"        if (k_tiles < 1) k_tiles = 1;\n"
            f"        if (k_tiles > 256) k_tiles = 256;\n"
            f"        if (k_tiles > 1) {{\n"
            f"          cudaMemsetAsync({out_host_ptr}, 0, static_cast<size_t>(cnt) * sizeof({out_ptr_ty}), stream);\n"
            f"        }}\n"
            f"        dim3 grid_r({gx_r}u, static_cast<unsigned int>(k_tiles));\n"
            f"        dim3 blk_r({bx_r}u, {by_r}u);\n"
            f"        {kname}<<<grid_r, blk_r, 0, stream>>>(cnt, red_end, 0, {ptr_args_tail});\n"
            f"      }}\n"
            f"    }}\n"
            f"  }}"
        )
        chunk_stmt = (
            f"  {{\n"
            f"    const int64_t cnt = {cnt_expr};\n"
            f"    const int64_t red_end = {red_end_host};\n"
            f"    if (cnt > 0 && red_end > 0) {{\n"
            f"      int k_tiles = static_cast<int>((red_end + {tile_div_r - 1}LL) / {tile_div_r}LL);\n"
            f"      if (k_tiles < 1) k_tiles = 1;\n"
            f"      if (k_tiles > 256) k_tiles = 256;\n"
            f"      dim3 grid_r({gx_r}u, static_cast<unsigned int>(k_tiles));\n"
            f"      dim3 blk_r({bx_r}u, {by_r}u);\n"
            f"      {kname}<<<grid_r, blk_r, 0, stream>>>(cnt, red_end, 1, {ptr_args_tail});\n"
            f"    }}\n"
            f"  }}"
        )
        pre_zero_stmt = f"  {{ const int64_t cnt = {cnt_expr}; if (cnt > 0) cudaMemsetAsync({out_host_ptr}, 0, static_cast<size_t>(cnt) * sizeof({out_ptr_ty}), stream); }}"
        return kname, ksrc, full_stmt, chunk_stmt, pre_zero_stmt, True

    return None


# ---------------------------------------------------------------------------
# 5. Pure Uniform Elementwise NodeLocal Regions
#    (replaces f-strings in nodelocal_emitters/vec_ew_emit.py)
# ---------------------------------------------------------------------------


def try_emit_simple_nodelocal_ew_via_low_ir(
    rs: NodeLocalRegionState,
) -> tuple[str, str] | None:
    """Try to emit a pure uniform elementwise NodeLocal region via verified ``low_ir``.

    Fuses the entire per-row elementwise DAG on uniform ``(reg_sym, W)`` into a
    single grid-stride ``KernelFunc`` with zero shared memory and zero barriers.
    All internal intermediates become SSA ``Let`` bindings optimized by
    ``optimize_kernel`` (FMA contraction, CSE, DCE).
    """
    ctx = rs.ctx
    reg = rs.reg
    if (
        rs.fused_dot_info is not None
        or rs.fused_epi_info is not None
        or rs.fused_fp16_info is not None
        or rs.reg_scatters
        or not rs.all_eval_steps
    ):
        return None

    plan = ctx.plan
    sym_shapes = ctx.sym_shapes
    dyn_slot_id = ctx.dyn_slot_id
    reg_sym = rs.reg_sym
    live_reg_set = frozenset(rs.live_reg_steps)

    # Reject regions with inline MMA/SIMT GEMMs, low-precision dynamic slots,
    # sparse support overrides, or node-invariant compactions.
    for s in rs.all_eval_steps:
        if (
            s in ctx.inline_mma_absorbed
            or s in ctx.inline_simt_absorbed
            or s in ctx.fp16_dyn_steps
            or s in ctx.support_step_dep_overrides
            or s in ctx.node_invariant_widths
        ):
            return None

    # Verify uniform `(reg_sym, W)` shape and supported scalar dtype across all steps.
    first_sh = sym_shapes[rs.all_eval_steps[0]]
    if (
        not first_sh
        or first_sh[0] != SymDim(reg_sym, 1)
        or not all(d.is_static for d in first_sh[1:])
    ):
        return None
    row_w = int(_sym_product(first_sh[1:]).factor)
    if row_w < 1:
        return None

    out_steps: list[int] = []
    out_dyn_slots: set[int] = set()
    for s in rs.all_eval_steps:
        sh_s = sym_shapes[s]
        if (
            not sh_s
            or sh_s[0] != SymDim(reg_sym, 1)
            or not all(d.is_static for d in sh_s[1:])
            or int(_sym_product(sh_s[1:]).factor) != row_w
        ):
            return None
        dt_s = str(plan.steps[s].node.spec.dtype)
        if dt_s not in _SUPPORTED_SCALAR_DTYPES:
            return None
        if (
            s in live_reg_set
            and s in reg.external_outputs
            and s not in ctx.dynk_prologue_detached_outputs
        ):
            if s not in dyn_slot_id:
                return None
            sl = dyn_slot_id[s]
            if sl in out_dyn_slots:
                return None
            out_dyn_slots.add(sl)
            out_steps.append(s)

    if not out_steps:
        return None

    # Pre-seed known-zero external inputs as typed constants.
    init_locals: dict[int, Expr] = {}
    for zs in rs.zero_ins:
        z_dt_s = str(plan.steps[zs].node.spec.dtype)
        if z_dt_s not in _SUPPORTED_SCALAR_DTYPES:
            return None
        init_locals[zs] = _zero_const(tensor_dtype_to_low_ir(z_dt_s))

    row_var = Var("row_i", "i64")
    use_vec4 = (
        row_w >= 4
        and (row_w % 4) == 0
        and all(str(plan.steps[s].node.spec.dtype) == "float32" for s in out_steps)
    )
    out_step_set = frozenset(out_steps)
    body_stmts: list[Stmt] = []
    out_params: list[BufferParam] = []
    out_host_ptrs: list[str] = []
    out_bname_by_step: dict[int, str] = {}
    for s in out_steps:
        s_dt = tensor_dtype_to_low_ir(str(plan.steps[s].node.spec.dtype))
        bname = f"out_{len(out_params)}"
        ptr_ty = _LOW_IR_CUDA_PTR_TYPE[s_dt]
        sl = dyn_slot_id[s]
        out_params.append(BufferParam(bname, s_dt, readonly=False, restrict=True))
        out_host_ptrs.append(
            f"reinterpret_cast<{ptr_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{sl}])"
        )
        out_bname_by_step[s] = bname

    if use_vec4:
        idx4_v = Var("idx4", "i64")
        base_idx_v = Var("base_idx", "i64")
        col4_v = Var("col4", "i64")
        vec4_preloads: list[Stmt] = []
        lowerer = _PointwiseLowerer(
            plan=plan,
            sym_shapes=sym_shapes,
            uniform_constants=ctx.uniform_constants,
            static_offsets=ctx.static_offsets,
            table_offsets=ctx.table_offsets,
            mutable_static_steps=ctx.mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            node_invariant_widths=ctx.node_invariant_widths,
            fp16_dyn_steps=ctx.fp16_dyn_steps,
            transposed_ns_slots=frozenset(),
            root_sym=reg_sym,
            root_row_width=row_w,
            row_var=row_var,
            col_var=col4_v,
            local_vars=init_locals,
            inline_steps=frozenset(rs.all_eval_steps),
            vec4_base_idx=base_idx_v,
            vec4_col_base=col4_v,
            vec4_preload_stmts=vec4_preloads,
        )
        out_lane_vars: dict[int, list[Expr]] = {s: [] for s in out_steps}
        for lane_k in range(4):
            lowerer.local_vars = dict(init_locals)
            lowerer.vec4_lane = lane_k
            lane_idx = (
                base_idx_v
                if lane_k == 0
                else BinaryOp("+", base_idx_v, Const(lane_k, "i64"), "i64")
            )
            lane_col = (
                col4_v
                if lane_k == 0
                else BinaryOp("+", col4_v, Const(lane_k, "i64"), "i64")
            )
            lowerer.vec4_lane_idx = lane_idx
            lowerer.col_var = lane_col
            for v_ord, s in enumerate(rs.all_eval_steps):
                s_dt = tensor_dtype_to_low_ir(str(plan.steps[s].node.spec.dtype))
                val_e = lowerer.lower_compute(
                    s, lane_idx, can_use_row_col=True, stmts=body_stmts
                )
                if val_e is None:
                    return None
                vname = f"v_{v_ord}_{lane_k}"
                body_stmts.append(Let(vname, s_dt, val_e))
                lowerer.local_vars[s] = Var(vname, s_dt)
                if s in out_step_set:
                    out_lane_vars[s].append(Var(vname, s_dt))
        for s in out_steps:
            body_stmts.append(
                VectorStore(
                    out_bname_by_step[s],
                    base_idx_v,
                    tuple(out_lane_vars[s]),
                    "f32",
                )
            )
        if lowerer.in_dyn_slots & out_dyn_slots:
            return None

        w4 = row_w // 4
        prefix_stmts: list[Stmt] = [
            Let(
                "base_idx",
                "i64",
                BinaryOp("*", idx4_v, Const(4, "i64"), "i64"),
            )
        ]
        if lowerer.uses_row_var:
            prefix_stmts.append(
                Let(
                    "row_i",
                    "i64",
                    idx4_v
                    if w4 == 1
                    else BinaryOp("/", idx4_v, Const(w4, "i64"), "i64"),
                )
            )
        if lowerer.uses_col_var:
            prefix_stmts.append(
                Let(
                    "col4",
                    "i64",
                    Const(0, "i64")
                    if w4 == 1
                    else BinaryOp(
                        "*",
                        BinaryOp("%", idx4_v, Const(w4, "i64"), "i64"),
                        Const(4, "i64"),
                        "i64",
                    ),
                )
            )

        ordered_in_steps = lowerer.in_params_order
        params: tuple[KernelParam, ...] = (
            ScalarParam("total4", "i64"),
            *(lowerer.in_params[s] for s in ordered_in_steps),
            *out_params,
        )
        kernel = KernelFunc(
            name=rs.kname,
            params=params,
            body=(
                ForLoop(
                    "idx4",
                    Const(0, "i64"),
                    Var("total4", "i64"),
                    body=(*prefix_stmts, *vec4_preloads, *body_stmts),
                    var_dtype="i64",
                    parallel="grid_stride",
                ),
            ),
            launch_bounds=(256, 1),
            workgroup_size=(256, 1, 1),
            doc=f"Fused NodeLocal elementwise region {reg.region_id} (width={row_w}, vec4 low_ir).",
        )
        ksrc, _ = _verify_optimize_emit(kernel)
        call_args = ", ".join(
            [
                "total4",
                *(lowerer.in_host_ptrs[s] for s in ordered_in_steps),
                *out_host_ptrs,
            ]
        )
        total4_expr = "n_nodes" if w4 == 1 else f"(n_nodes * {w4}LL)"
        launch = (
            f"  {{\n"
            f"    const int64_t n_nodes = ctx->sym_extents[{rs.reg_sid}];\n"
            f"    if (n_nodes > 0) {{\n"
            f"      const int64_t total4 = {total4_expr};\n"
            f"      const int blocks = static_cast<int>(std::min<int64_t>((total4 + 255LL) / 256LL, 2147483647LL));\n"
            f"      {rs.kname}<<<blocks, 256, 0, stream>>>({call_args});\n"
            f"    }}\n"
            f"  }}"
        )
        return ksrc, launch

    col_var = Var("col", "i64")
    idx_v = Var("idx", "i64")

    lowerer = _PointwiseLowerer(
        plan=plan,
        sym_shapes=sym_shapes,
        uniform_constants=ctx.uniform_constants,
        static_offsets=ctx.static_offsets,
        table_offsets=ctx.table_offsets,
        mutable_static_steps=ctx.mutable_static_steps,
        dyn_slot_id=dyn_slot_id,
        node_invariant_widths=ctx.node_invariant_widths,
        fp16_dyn_steps=ctx.fp16_dyn_steps,
        transposed_ns_slots=frozenset(),
        root_sym=reg_sym,
        root_row_width=row_w,
        row_var=row_var,
        col_var=col_var,
        local_vars=init_locals,
        inline_steps=frozenset(rs.all_eval_steps),
    )

    for v_ord, s in enumerate(rs.all_eval_steps):
        s_dt = tensor_dtype_to_low_ir(str(plan.steps[s].node.spec.dtype))
        val_e = lowerer.lower_compute(s, idx_v, can_use_row_col=True, stmts=body_stmts)
        if val_e is None:
            return None
        vname = f"v_{v_ord}"
        body_stmts.append(Let(vname, s_dt, val_e))
        lowerer.local_vars[s] = Var(vname, s_dt)
        if s in out_step_set:
            body_stmts.append(Store(out_bname_by_step[s], idx_v, Var(vname, s_dt)))

    # Guarantee strict __restrict__ non-aliasing between inputs and outputs.
    if lowerer.in_dyn_slots & out_dyn_slots:
        return None

    prefix_stmts: list[Stmt] = []
    if lowerer.uses_row_var:
        prefix_stmts.append(
            Let(
                "row_i",
                "i64",
                idx_v
                if row_w == 1
                else BinaryOp("/", idx_v, Const(row_w, "i64"), "i64"),
            )
        )
    if lowerer.uses_col_var:
        prefix_stmts.append(
            Let(
                "col",
                "i64",
                Const(0, "i64")
                if row_w == 1
                else BinaryOp("%", idx_v, Const(row_w, "i64"), "i64"),
            )
        )

    ordered_in_steps = lowerer.in_params_order
    params: tuple[KernelParam, ...] = (
        ScalarParam("total", "i64"),
        *(lowerer.in_params[s] for s in ordered_in_steps),
        *out_params,
    )
    kernel = KernelFunc(
        name=rs.kname,
        params=params,
        body=(
            ForLoop(
                "idx",
                Const(0, "i64"),
                Var("total", "i64"),
                body=(*prefix_stmts, *body_stmts),
                var_dtype="i64",
                parallel="grid_stride",
            ),
        ),
        launch_bounds=(256, 1),
        workgroup_size=(256, 1, 1),
        doc=f"Fused NodeLocal elementwise region {reg.region_id} (width={row_w}, low_ir).",
    )
    ksrc, _ = _verify_optimize_emit(kernel)

    call_args = ", ".join(
        ["total", *(lowerer.in_host_ptrs[s] for s in ordered_in_steps), *out_host_ptrs]
    )
    total_expr = "n_nodes" if row_w == 1 else f"(n_nodes * {row_w}LL)"
    launch = (
        f"  {{\n"
        f"    const int64_t n_nodes = ctx->sym_extents[{rs.reg_sid}];\n"
        f"    if (n_nodes > 0) {{\n"
        f"      const int64_t total = {total_expr};\n"
        f"      const int blocks = static_cast<int>(std::min<int64_t>((total + 255LL) / 256LL, 2147483647LL));\n"
        f"      {rs.kname}<<<blocks, 256, 0, stream>>>({call_args});\n"
        f"    }}\n"
        f"  }}"
    )
    return ksrc, launch


__all__ = [
    "emit_auto_csr_apply_pfx_via_low_ir",
    "emit_auto_csr_mark_via_low_ir",
    "emit_auto_csr_zero_if_invalid_via_low_ir",
    "emit_auto_csr_zero_init_via_low_ir",
    "emit_zero_static_batch_via_low_ir",
    "try_emit_generic_pointwise_kernel_via_low_ir",
    "try_emit_row_reduction_kernel_via_low_ir",
    "try_emit_simple_nodelocal_ew_via_low_ir",
]
