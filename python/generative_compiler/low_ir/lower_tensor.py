"""Lower high-level ``TensorIR`` ``Program`` graphs into verified ``low_ir``.

Demonstrates and operationalizes the structured multi-target compilation flow:

    TensorIR Program
        │  lower_tensor_program()
        ▼
    low_ir.LowIrModule  (verified by verify_module, optimized by optimize_module)
        ├── emit_cuda_module()  ──▶  CUDA C++ (sm_70..sm_120)
        ├── emit_cpp_module()   ──▶  CPU C++17 / OpenMP / WASM
        └── emit_wgsl_module()  ──▶  WebGPU WGSL compute shaders

Supports arbitrary pointwise chains, broadcasts, reshapes, transposes, slices,
reductions (``reduce_sum``, ``reduce_max``, ``reduce_min``), ``take``/``gather``,
and ``einsum`` contractions over static or dynamic symbolic shapes, with
automatic elementwise producer-consumer fusion inside each lowered kernel.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass, field
from fractions import Fraction

from .autotune import AutotuneCache, make_autotune_key
from .emit_cpp import emit_cpp_module
from .emit_cuda import emit_cuda_module
from .emit_wgsl import emit_wgsl_module
from .ir import (
    Assign,
    AtomicAdd,
    BinaryOp,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    LowIrModule,
    MathCall,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    is_float_type,
    tensor_dtype_to_low_ir,
)
from .passes import LowIrPassReport, optimize_module
from .schedule import (
    GemmSchedule,
    ScheduleSelection,
    TargetProfile,
    _evaluate_gemm_candidate,
    build_dynk_gemm_kernel,
    build_tiled_gemm_kernel,
    select_best_gemm_schedule,
)
from .verify import LowIrKernelStats, verify_module

if typing.TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from generative_compiler.tensor.ir import Node
    from generative_compiler.tensor.program import Program

_POINTWISE_UNARY_MATH: dict[str, str] = {
    "exp": "exp",
    "expm1": "expm1",
    "log": "log",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "sin": "sin",
    "cos": "cos",
    "tanh": "tanh",
    "erf": "erf",
    "erfc": "erfc",
    "floor": "floor",
    "ceil": "ceil",
    "round": "round",
}

_COMPARE_OPS: dict[str, str] = {
    "equal": "==",
    "not_equal": "!=",
    "less": "<",
    "less_equal": "<=",
    "greater": ">",
    "greater_equal": ">=",
}

_FUSABLE_POINTWISE_OPS: frozenset[str] = frozenset(
    {
        "constant",
        "add",
        "subtract",
        "multiply",
        "divide",
        "safe_divide",
        "negate",
        "abs",
        "square",
        "power",
        "where",
        "cast",
        "clip",
        "maximum",
        "minimum",
        "compare",
        "logical_and",
        "logical_or",
        "logical_not",
        "stop_gradient",
        "broadcast",
        "reshape",
        "transpose",
        "slice",
        *_POINTWISE_UNARY_MATH.keys(),
    }
)


@dataclass(frozen=True)
class LoweredBufferSpec:
    """Logical buffer allocation and binding metadata for a lowered ``low_ir`` program."""

    name: str
    dtype: ScalarType
    shape: tuple[int, ...]
    dynamic_axes: tuple[tuple[int, str], ...]
    role: typing.Literal["input", "output", "workspace", "constant"]


@dataclass(frozen=True)
class LoweredKernelCall:
    """Host-side launch plan entry linking a ``KernelFunc`` to its logical buffers."""

    kernel_name: str
    buffer_args: tuple[str, ...]
    scalar_args: tuple[str, ...]
    grid_shape: tuple[int, ...]
    grid_dynamic_axes: tuple[tuple[int, str], ...]
    is_spmd: bool = False
    static_scalar_values: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class LoweredLowIrProgram:
    """Complete multi-target lowered program artifact produced from TensorIR."""

    module: LowIrModule
    buffers: tuple[LoweredBufferSpec, ...]
    calls: tuple[LoweredKernelCall, ...]
    symbol_order: tuple[str, ...]
    stats: dict[str, LowIrKernelStats]
    pass_reports: dict[str, LowIrPassReport]
    schedules: dict[str, ScheduleSelection] = field(default_factory=dict)
    static_constants: dict[str, tuple[ScalarType, tuple[typing.Any, ...]]] = field(
        default_factory=dict
    )
    output_aliases: dict[str, str] = field(default_factory=dict)

    def emit_cuda(
        self, *, standalone: bool = True, emit_launch_wrappers: bool = True
    ) -> str:
        """Emit CUDA C++ source for all lowered kernels."""
        return emit_cuda_module(
            self.module,
            standalone=standalone,
            emit_launch_wrappers=emit_launch_wrappers,
        )

    def emit_cpp(self, *, standalone: bool = True, enable_openmp: bool = True) -> str:
        """Emit CPU C++17 / OpenMP source for all lowered kernels."""
        return emit_cpp_module(
            self.module, standalone=standalone, enable_openmp=enable_openmp
        )

    def emit_wgsl(self) -> dict[str, str]:
        """Emit WebGPU WGSL compute shaders for all lowered kernels."""
        return emit_wgsl_module(self.module)


def _dim_expr(
    static_ext: int, sym_name: str | None, *, dtype: ScalarType = "i64"
) -> Expr:
    if sym_name is not None:
        return Var(sym_name, dtype)
    return Const(static_ext, dtype)


def _prod_expr(dims: typing.Sequence[Expr], *, dtype: ScalarType = "i64") -> Expr:
    if not dims:
        return Const(1, dtype)
    acc = dims[0]
    for d in dims[1:]:
        acc = BinaryOp("*", acc, d, dtype)
    return acc


def _unravel_expr(
    flat: Expr, dims: typing.Sequence[Expr], *, dtype: ScalarType = "i64"
) -> list[Expr]:
    if not dims:
        return []
    coords: list[Expr] = []
    rem = flat
    n = len(dims)
    for ax in range(n):
        stride = _prod_expr(dims[ax + 1 :], dtype=dtype)
        coords.append(BinaryOp("/", rem, stride, dtype))
        if ax < n - 1:
            rem = BinaryOp("%", rem, stride, dtype)
    return coords


def _ravel_expr(
    coords: typing.Sequence[Expr],
    dims: typing.Sequence[Expr],
    *,
    dtype: ScalarType = "i64",
) -> Expr:
    if not coords:
        return Const(0, dtype)
    acc = coords[0]
    for ax in range(1, len(coords)):
        acc = BinaryOp("+", BinaryOp("*", acc, dims[ax], dtype), coords[ax], dtype)
    return acc


_SUPPORTED_LOWER_OPS: frozenset[str] = frozenset(
    {
        "input",
        "reduce",
        "reduce_sum",
        "reduce_max",
        "reduce_min",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
        "runtime_segment_sum",
        "take",
        "einsum",
        *_FUSABLE_POINTWISE_OPS,
    }
)


def supports_low_ir_lowering(program: Program) -> bool:
    """Return ``True`` iff every node and dtype in ``program`` is cleanly supported by ``lower_tensor_program``."""
    for nd in program.nodes:
        if nd.op not in _SUPPORTED_LOWER_OPS:
            return False
        if nd.spec.symmetries:
            return False
        try:
            tensor_dtype_to_low_ir(nd.spec.dtype)
        except ValueError:
            return False
        if nd.op == "compare" and str(nd.attrs.get("operator", "")) not in _COMPARE_OPS:
            return False
        if nd.op == "reduce" and str(nd.attrs.get("kind", "sum")) not in (
            "sum",
            "max",
            "min",
        ):
            return False
    return True


def _resolve_target_axis_sym(
    nd: Node,
    ax: int,
    index_nd: Node,
    index_target_symbols: typing.Mapping[str, str] | None,
    known_sym_extents: typing.Mapping[str, int],
) -> str | None:
    """Resolve an optional dynamic symbol for a scatter/segment target axis."""
    if index_target_symbols and index_nd.op == "input":
        mapped = index_target_symbols.get(str(index_nd.attrs["name"]))
        if mapped:
            return str(mapped)
    space_name = nd.spec.indices[ax].space.name
    if space_name in known_sym_extents and known_sym_extents[space_name] == int(
        nd.spec.shape[ax]
    ):
        return space_name
    return None


def _infer_node_dynamic_axes(
    program: Program,
    input_dynamic_axes: typing.Mapping[str, typing.Mapping[int, str]] | None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
) -> dict[Node, dict[int, str]]:
    """Propagate symbolic dynamic axis labels from inputs through TensorIR nodes."""
    dyn: dict[Node, dict[int, str]] = {}
    in_map = input_dynamic_axes or {}
    known_sym_extents: dict[str, int] = {}
    for nd in program.nodes:
        if nd.op == "input":
            name = str(nd.attrs["name"])
            for ax, sym in in_map.get(name, {}).items():
                known_sym_extents.setdefault(str(sym), int(nd.spec.shape[int(ax)]))
    for nd in program.nodes:
        op = nd.op
        if op == "input":
            name = str(nd.attrs["name"])
            dyn[nd] = {int(ax): str(sym) for ax, sym in in_map.get(name, {}).items()}
        elif op == "constant":
            dyn[nd] = {}
        elif op == "broadcast":
            src = dyn[nd.inputs[0]]
            axes = tuple(int(a) for a in nd.attrs["axes"])
            dyn[nd] = {
                axes[src_ax]: sym for src_ax, sym in src.items() if src_ax < len(axes)
            }
        elif op == "transpose":
            src = dyn[nd.inputs[0]]
            axes = tuple(int(a) for a in nd.attrs["axes"])
            dyn[nd] = {
                out_ax: src[in_ax] for out_ax, in_ax in enumerate(axes) if in_ax in src
            }
        elif op == "reshape":
            src = dyn[nd.inputs[0]]
            in_shape = nd.inputs[0].spec.shape
            out_shape = nd.spec.shape
            # Match preserved leading/matching axis extents cleanly.
            out_d: dict[int, str] = {}
            if len(src) == 1:
                ((in_ax, sym),) = src.items()
                in_ext = in_shape[in_ax]
                matches = [i for i, e in enumerate(out_shape) if e == in_ext]
                if len(matches) == 1:
                    out_d[matches[0]] = sym
                elif in_ax == 0 and out_shape and out_shape[0] == in_ext:
                    out_d[0] = sym
            dyn[nd] = out_d
        elif op == "slice":
            src = dyn[nd.inputs[0]]
            ranges = tuple(nd.attrs["ranges"])
            in_shape = nd.inputs[0].spec.shape
            dyn[nd] = {
                ax: sym
                for ax, sym in src.items()
                if ranges[ax][0] == 0 and ranges[ax][1] == in_shape[ax]
            }
        elif op in ("reduce", "reduce_sum", "reduce_max", "reduce_min"):
            src = dyn[nd.inputs[0]]
            red_axes = {int(a) for a in nd.attrs["axes"]}
            out_d = {}
            out_i = 0
            for in_i in range(len(nd.inputs[0].spec.shape)):
                if in_i in red_axes:
                    continue
                if in_i in src:
                    out_d[out_i] = src[in_i]
                out_i += 1
            dyn[nd] = out_d
        elif op == "runtime_indexed_select":
            data_dyn = dyn[nd.inputs[0]]
            map_dyn = dyn[nd.inputs[1]]
            sel_axes = {int(a) for a in nd.attrs["axes"]}
            out_d = {}
            if 0 in map_dyn:
                out_d[0] = map_dyn[0]
            out_i = 1
            for ax in range(len(nd.inputs[0].spec.shape)):
                if ax in sel_axes:
                    continue
                if ax in data_dyn:
                    out_d[out_i] = data_dyn[ax]
                out_i += 1
            dyn[nd] = out_d
        elif op == "runtime_indexed_scatter_add":
            src_dyn = dyn[nd.inputs[0]]
            sel_axes = tuple(int(a) for a in nd.attrs["axes"])
            axis_to_map = dict(zip(sel_axes, nd.inputs[1:], strict=True))
            out_d = {}
            src_ax = 1
            for ax in range(len(nd.spec.shape)):
                if ax in axis_to_map:
                    t_sym = _resolve_target_axis_sym(
                        nd,
                        ax,
                        axis_to_map[ax],
                        index_target_symbols,
                        known_sym_extents,
                    )
                    if t_sym is not None:
                        out_d[ax] = t_sym
                else:
                    if src_ax in src_dyn:
                        out_d[ax] = src_dyn[src_ax]
                    src_ax += 1
            dyn[nd] = out_d
        elif op == "runtime_segment_sum":
            val_dyn = dyn[nd.inputs[0]]
            off_nd = nd.inputs[1]
            seg_axis = int(nd.attrs["axis"])
            out_d = {ax: sym for ax, sym in val_dyn.items() if ax != seg_axis}
            t_sym = _resolve_target_axis_sym(
                nd, seg_axis, off_nd, index_target_symbols, known_sym_extents
            )
            if t_sym is not None:
                out_d[seg_axis] = t_sym
            dyn[nd] = out_d
        elif op == "einsum":
            labels = nd.attrs["labels"]
            out_labels = nd.attrs["output"]
            lbl_sym: dict[int, str] = {}
            for inp, lbls in zip(nd.inputs, labels, strict=True):
                src = dyn[inp]
                for ax, lbl in enumerate(lbls):
                    if ax in src:
                        lbl_sym[int(lbl)] = src[ax]
            dyn[nd] = {
                ax: lbl_sym[int(lbl)]
                for ax, lbl in enumerate(out_labels)
                if int(lbl) in lbl_sym
            }
        elif op == "take":
            data_dyn = dyn[nd.inputs[0]]
            idx_dyn = dyn[nd.inputs[1]]
            axis = int(nd.attrs["axis"])
            idx_ndim = len(nd.inputs[1].spec.shape)
            out_d = {}
            for ax, sym in data_dyn.items():
                if ax < axis:
                    out_d[ax] = sym
                elif ax > axis:
                    out_d[ax - 1 + idx_ndim] = sym
            for ax, sym in idx_dyn.items():
                out_d[axis + ax] = sym
            dyn[nd] = out_d
        else:
            # Pointwise/elementwise: union dynamic axes from inputs.
            merged: dict[int, str] = {}
            for inp in nd.inputs:
                merged.update(dyn[inp])
            dyn[nd] = merged
    return dyn


def _node_dim_exprs(nd: Node, dyn_map: dict[Node, dict[int, str]]) -> list[Expr]:
    d = dyn_map.get(nd, {})
    return [_dim_expr(int(ext), d.get(ax)) for ax, ext in enumerate(nd.spec.shape)]


def _lower_scalar_op(
    nd: Node,
    arg_exprs: list[Expr],
    dtype: ScalarType,
    let_stmts: list[Stmt],
    next_tmp: typing.Callable[[str], str],
) -> Expr:
    """Lower one TensorIR scalar/pointwise op into a ``low_ir`` ``Expr``."""
    op = nd.op
    if op == "stop_gradient":
        return arg_exprs[0]
    if op == "add":
        coeffs = nd.attrs.get("coefficients")
        terms: list[Expr] = []
        for idx, a in enumerate(arg_exprs):
            if coeffs is not None:
                c = Fraction(*coeffs[idx])
                if c == 1:
                    terms.append(a)
                elif c == -1:
                    terms.append(UnaryOp("neg", a, dtype))
                else:
                    terms.append(BinaryOp("*", Const(c, dtype), a, dtype))
            else:
                terms.append(a)
        acc = terms[0]
        for t in terms[1:]:
            acc = BinaryOp("+", acc, t, dtype)
        return acc
    if op == "subtract":
        return BinaryOp("-", arg_exprs[0], arg_exprs[1], dtype)
    if op == "multiply":
        acc = arg_exprs[0]
        for t in arg_exprs[1:]:
            acc = BinaryOp("*", acc, t, dtype)
        return acc
    if op == "divide":
        return BinaryOp("/", arg_exprs[0], arg_exprs[1], dtype)
    if op == "safe_divide":
        num, den = arg_exprs[0], arg_exprs[1]
        zero = Const(0.0, dtype)
        cond = BinaryOp("!=", den, zero, "bool")
        return SelectOp(cond, BinaryOp("/", num, den, dtype), zero, dtype)
    if op == "negate":
        return UnaryOp("neg", arg_exprs[0], dtype)
    if op == "abs":
        return UnaryOp("abs", arg_exprs[0], dtype)
    if op == "square":
        tmp_nm = next_tmp("sq")
        let_stmts.append(Let(tmp_nm, dtype, arg_exprs[0]))
        v = Var(tmp_nm, dtype)
        return BinaryOp("*", v, v, dtype)
    if op == "power":
        exp_attr = nd.attrs.get("exponent")
        if exp_attr is not None:
            exp_f = Fraction(*exp_attr)
            if exp_f == 2:
                tmp_nm = next_tmp("pw")
                let_stmts.append(Let(tmp_nm, dtype, arg_exprs[0]))
                v = Var(tmp_nm, dtype)
                return BinaryOp("*", v, v, dtype)
            if exp_f == Fraction(1, 2):
                return MathCall("sqrt", (arg_exprs[0],), dtype)
            if exp_f == Fraction(-1, 2):
                return MathCall("rsqrt", (arg_exprs[0],), dtype)
            if exp_f == -1:
                return BinaryOp("/", Const(1.0, dtype), arg_exprs[0], dtype)
            return MathCall("pow", (arg_exprs[0], Const(exp_f, dtype)), dtype)
        return MathCall("pow", (arg_exprs[0], arg_exprs[1]), dtype)
    if op in _POINTWISE_UNARY_MATH:
        return MathCall(_POINTWISE_UNARY_MATH[op], (arg_exprs[0],), dtype)
    if op == "where":
        return SelectOp(arg_exprs[0], arg_exprs[1], arg_exprs[2], dtype)
    if op == "cast":
        return CastOp(arg_exprs[0], dtype)
    if op == "clip":
        lo = MathCall("max", (arg_exprs[0], arg_exprs[1]), dtype)
        return MathCall("min", (lo, arg_exprs[2]), dtype)
    if op == "maximum":
        return MathCall("max", (arg_exprs[0], arg_exprs[1]), dtype)
    if op == "minimum":
        return MathCall("min", (arg_exprs[0], arg_exprs[1]), dtype)
    if op == "compare":
        cmp_op = _COMPARE_OPS[str(nd.attrs["operator"])]
        return BinaryOp(cmp_op, arg_exprs[0], arg_exprs[1], "bool")
    if op == "logical_and":
        return BinaryOp("&&", arg_exprs[0], arg_exprs[1], "bool")
    if op == "logical_or":
        return BinaryOp("||", arg_exprs[0], arg_exprs[1], "bool")
    if op == "logical_not":
        return UnaryOp("not", arg_exprs[0], "bool")
    raise NotImplementedError(f"low_ir scalar lowering does not yet support op={op!r}")


@dataclass(frozen=True)
class _GemmMatch:
    """Classification of a 2D ``einsum`` node eligible for scheduled ``low_ir`` GEMM."""

    kind: typing.Literal["tiled_nn", "tiled_nt", "dynk_tn"]
    a_node: Node
    b_node: Node
    m_val: int
    n_val: int
    k_val: int
    dyn_sym: str | None


def _match_scheduled_gemm(
    nd: Node,
    dyn_map: dict[Node, dict[int, str]],
) -> _GemmMatch | None:
    """Match 2D float GEMM ``einsum`` nodes eligible for tiled/dyn-K ``low_ir`` schedules."""
    if nd.op != "einsum" or len(nd.inputs) != 2:
        return None
    coeff = Fraction(*nd.attrs["coefficient"])
    if coeff != 1:
        return None
    out_dt = tensor_dtype_to_low_ir(nd.spec.dtype)
    if out_dt not in ("f32", "f64"):
        return None
    a_nd, b_nd = nd.inputs
    if (
        tensor_dtype_to_low_ir(a_nd.spec.dtype) != out_dt
        or tensor_dtype_to_low_ir(b_nd.spec.dtype) != out_dt
    ):
        return None
    labels = tuple(tuple(int(x) for x in lbls) for lbls in nd.attrs["labels"])
    out_labels = tuple(int(x) for x in nd.attrs["output"])
    if len(labels[0]) != 2 or len(labels[1]) != 2 or len(out_labels) != 2:
        return None
    a_l, b_l = labels
    m_l, n_l = out_labels
    if m_l == n_l:
        return None
    a_dyn = dyn_map.get(a_nd, {})
    b_dyn = dyn_map.get(b_nd, {})

    # Standard NN: A[M, K] @ B[K, N] -> C[M, N] (N, K static; M static or dynamic).
    if (
        a_l[0] == m_l
        and b_l[1] == n_l
        and a_l[1] == b_l[0]
        and a_l[1] not in out_labels
        and 1 not in a_dyn
        and 0 not in b_dyn
        and 1 not in b_dyn
    ):
        m_val = int(a_nd.spec.shape[0])
        k_val = int(a_nd.spec.shape[1])
        n_val = int(b_nd.spec.shape[1])
        if m_val > 0 and n_val > 0 and k_val > 0:
            return _GemmMatch("tiled_nn", a_nd, b_nd, m_val, n_val, k_val, a_dyn.get(0))

    # Standard NT: A[M, K] @ B[N, K]^T -> C[M, N] (N, K static; M static or dynamic).
    if (
        a_l[0] == m_l
        and b_l[0] == n_l
        and a_l[1] == b_l[1]
        and a_l[1] not in out_labels
        and 1 not in a_dyn
        and 0 not in b_dyn
        and 1 not in b_dyn
    ):
        m_val = int(a_nd.spec.shape[0])
        k_val = int(a_nd.spec.shape[1])
        n_val = int(b_nd.spec.shape[0])
        if m_val > 0 and n_val > 0 and k_val > 0:
            return _GemmMatch("tiled_nt", a_nd, b_nd, m_val, n_val, k_val, a_dyn.get(0))

    # Dynamic-K TN: A[K, M]^T @ B[K, N] -> C[M, N] (M, N static; K dynamic or static).
    if (
        a_l[1] == m_l
        and b_l[1] == n_l
        and a_l[0] == b_l[0]
        and a_l[0] not in out_labels
        and 1 not in a_dyn
        and 1 not in b_dyn
        and a_dyn.get(0) == b_dyn.get(0)
    ):
        k_val = int(a_nd.spec.shape[0])
        m_val = int(a_nd.spec.shape[1])
        n_val = int(b_nd.spec.shape[1])
        if m_val > 0 and n_val > 0 and k_val > 0:
            return _GemmMatch("dynk_tn", a_nd, b_nd, m_val, n_val, k_val, a_dyn.get(0))

    return None


def lower_tensor_program(
    program: Program,
    *,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str]] | None = None,
    symbol_order: typing.Sequence[str] = (),
    index_target_symbols: typing.Mapping[str, str] | None = None,
    kernel_prefix: str = "gc_lowir_",
    workgroup_size: int = 256,
    target: TargetProfile | None = None,
    autotune_cache_dir: str | Path | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> LoweredLowIrProgram:
    """Lower a TensorIR ``Program`` into a verified, optimized multi-target ``LowIrModule``.

    Fuses contiguous pointwise/view producer chains directly into their consumer
    kernels so intermediate buffers are materialized only for program outputs,
    multi-consumer split points, or non-pointwise boundaries (reductions,
    contractions, gathers, scatters, segments). When ``target`` is provided,
    eligible 2D ``einsum`` contractions consult ``autotune_cache_dir`` (if given)
    or :func:`select_best_gemm_schedule` to emit shared-memory tiled or
    dynamic-K ``low_ir`` GEMM kernels.
    """
    dyn_map = _infer_node_dynamic_axes(program, dynamic_axes, index_target_symbols)
    at_cache = (
        AutotuneCache(autotune_cache_dir) if autotune_cache_dir is not None else None
    )
    output_node_to_names: dict[Node, list[str]] = {}
    for out_name, out_nd in program.outputs.items():
        output_node_to_names.setdefault(out_nd, []).append(out_name)

    consumer_count: dict[Node, int] = {nd: 0 for nd in program.nodes}
    for nd in program.nodes:
        for inp in nd.inputs:
            consumer_count[inp] = consumer_count.get(inp, 0) + 1

    gemm_matches: dict[Node, _GemmMatch] = {}
    if target is not None:
        for nd in program.nodes:
            gm = _match_scheduled_gemm(nd, dyn_map)
            if gm is not None:
                gemm_matches[nd] = gm

    # Decide which nodes materialize into a buffer vs inline into their consumer.
    materialized: set[Node] = set()
    for nd in program.nodes:
        is_multi_const = nd.op == "constant" and len(nd.attrs.get("values", ())) > 1
        if (
            nd.op == "input"
            or is_multi_const
            or nd in output_node_to_names
            or nd.op not in _FUSABLE_POINTWISE_OPS
            or (consumer_count[nd] > 1 and nd.op != "constant")
        ):
            materialized.add(nd)
    # Scheduled GEMM kernels read contiguous buffers for A and B.
    for gm in gemm_matches.values():
        materialized.add(gm.a_node)
        materialized.add(gm.b_node)

    buf_names: dict[Node, str] = {}
    buf_specs: list[LoweredBufferSpec] = []
    static_constants: dict[str, tuple[ScalarType, tuple[typing.Any, ...]]] = {}
    ws_counter = 0
    const_counter = 0
    for nd in program.nodes:
        if nd not in materialized:
            continue
        dt = tensor_dtype_to_low_ir(nd.spec.dtype)
        d_axes = tuple(sorted(dyn_map.get(nd, {}).items()))
        is_multi_const = nd.op == "constant" and len(nd.attrs.get("values", ())) > 1
        if nd.op == "input":
            nm = str(nd.attrs["name"])
            role: typing.Literal["input", "output", "workspace", "constant"] = "input"
        elif is_multi_const:
            nm = (
                output_node_to_names[nd][0]
                if nd in output_node_to_names
                else f"_const_{const_counter}"
            )
            const_counter += 1
            role = "constant"
            static_constants[nm] = (dt, tuple(nd.attrs["values"]))
        elif nd in output_node_to_names:
            nm = output_node_to_names[nd][0]
            role = "output"
        else:
            nm = f"_ws_{ws_counter}"
            ws_counter += 1
            role = "workspace"
        buf_names[nd] = nm
        buf_specs.append(
            LoweredBufferSpec(
                name=nm,
                dtype=dt,
                shape=tuple(int(d) for d in nd.spec.shape),
                dynamic_axes=d_axes,
                role=role,
            )
        )

    output_aliases: dict[str, str] = {
        out_name: buf_names[out_nd] for out_name, out_nd in program.outputs.items()
    }

    kernels: list[KernelFunc] = []
    calls: list[LoweredKernelCall] = []
    schedules: dict[str, ScheduleSelection] = {}
    sym_set = list(dict.fromkeys(symbol_order))
    for d in dyn_map.values():
        for sym in d.values():
            if sym not in sym_set:
                sym_set.append(sym)

    for k_idx, nd in enumerate(program.nodes):
        if nd not in materialized or nd.op == "input":
            continue
        if nd.op == "constant" and len(nd.attrs.get("values", ())) > 1:
            continue

        out_buf = buf_names[nd]
        out_dt = tensor_dtype_to_low_ir(nd.spec.dtype)
        out_dims = _node_dim_exprs(nd, dyn_map)
        out_total = _prod_expr(out_dims)
        k_name = f"{kernel_prefix}k{k_idx}_{out_buf}"

        if target is not None and nd in gemm_matches:
            gm = gemm_matches[nd]
            sel = select_best_gemm_schedule(
                gm.m_val, gm.n_val, gm.k_val, out_dt, target
            )
            if at_cache is not None:
                cached_at = at_cache.get(
                    make_autotune_key(
                        target, "gemm", (gm.m_val, gm.n_val, gm.k_val), out_dt
                    )
                )
                if cached_at is not None and isinstance(
                    cached_at.get("best_schedule"), dict
                ):
                    try:
                        cached_sched = GemmSchedule(**cached_at["best_schedule"])
                        cached_cand = _evaluate_gemm_candidate(
                            cached_sched,
                            m=gm.m_val,
                            n=gm.n_val,
                            k=gm.k_val,
                            dtype=out_dt,
                            target=target,
                        )
                        if cached_cand.feasible:
                            sel = ScheduleSelection(
                                target=sel.target,
                                dtype=sel.dtype,
                                m=sel.m,
                                n=sel.n,
                                k=sel.k,
                                best=cached_cand,
                                candidates=sel.candidates,
                                rejected=sel.rejected,
                            )
                    except (TypeError, ValueError):
                        pass
            schedules[k_name] = sel
            a_buf = buf_names[gm.a_node]
            b_buf = buf_names[gm.b_node]
            if gm.kind in ("tiled_nn", "tiled_nt"):
                m_sym_name = gm.dyn_sym if gm.dyn_sym is not None else "_static_M"
                gemm_k = build_tiled_gemm_kernel(
                    k_name,
                    out_dt,
                    m_sym=m_sym_name,
                    n_val=gm.n_val,
                    k_val=gm.k_val,
                    schedule=sel.schedule,
                    trans_b=(gm.kind == "tiled_nt"),
                    target=target,
                    verify=verify,
                    optimize=False,
                )
                scalar_args = (m_sym_name,) if gm.dyn_sym is not None else ()
                static_scalars = (
                    () if gm.dyn_sym is not None else ((m_sym_name, gm.m_val),)
                )
            else:
                k_sym_name = gm.dyn_sym if gm.dyn_sym is not None else "_static_K"
                gemm_k = build_dynk_gemm_kernel(
                    k_name,
                    out_dt,
                    m_val=gm.m_val,
                    n_val=gm.n_val,
                    k_sym=k_sym_name,
                    schedule=sel.schedule,
                    target=target,
                    verify=verify,
                    optimize=False,
                )
                scalar_args = (k_sym_name,) if gm.dyn_sym is not None else ()
                static_scalars = (
                    () if gm.dyn_sym is not None else ((k_sym_name, gm.k_val),)
                )
            kernels.append(gemm_k)
            calls.append(
                LoweredKernelCall(
                    kernel_name=k_name,
                    buffer_args=(out_buf, a_buf, b_buf),
                    scalar_args=scalar_args,
                    grid_shape=tuple(int(d) for d in nd.spec.shape),
                    grid_dynamic_axes=tuple(sorted(dyn_map.get(nd, {}).items())),
                    is_spmd=True,
                    static_scalar_values=static_scalars,
                )
            )
            continue

        read_bufs: list[Node] = []
        read_buf_set: set[Node] = set()
        used_syms: list[str] = []

        def _record_buf(src_nd: Node) -> str:
            if src_nd not in read_buf_set:
                read_buf_set.add(src_nd)
                read_bufs.append(src_nd)
            for sym in dyn_map.get(src_nd, {}).values():
                if sym not in used_syms:
                    used_syms.append(sym)
            return buf_names[src_nd]

        for sym in dyn_map.get(nd, {}).values():
            if sym not in used_syms:
                used_syms.append(sym)

        tmp_id = 0

        def _next_tmp(pfx: str) -> str:
            nonlocal tmp_id
            tmp_id += 1
            return f"_{pfx}_{tmp_id}"

        def _eval_node_at(cur: Node, coords: Sequence[Expr], stmts: list[Stmt]) -> Expr:
            if cur is not nd and cur in materialized:
                bn = _record_buf(cur)
                dims = _node_dim_exprs(cur, dyn_map)
                flat_i = _ravel_expr(coords, dims)
                return Load(
                    bn,
                    flat_i,
                    tensor_dtype_to_low_ir(cur.spec.dtype),
                    readonly_cache=True,
                )
            op = cur.op
            dt = tensor_dtype_to_low_ir(cur.spec.dtype)
            if op == "constant":
                vals = cur.attrs["values"]
                if len(vals) == 1:
                    v0 = vals[0]
                    if dt == "bool":
                        return Const(bool(v0), "bool")
                    val = Fraction(*v0) if isinstance(v0, tuple) else v0
                    return Const(val, dt)
                raise NotImplementedError(
                    "multi-element inline constant lowering requires externalized buffer"
                )
            if op == "broadcast":
                axes = tuple(int(a) for a in cur.attrs["axes"])
                src_coords = [coords[ax] for ax in axes]
                return _eval_node_at(cur.inputs[0], src_coords, stmts)
            if op == "transpose":
                axes = tuple(int(a) for a in cur.attrs["axes"])
                inv: list[Expr] = [Const(0, "i64")] * len(axes)
                for out_ax, in_ax in enumerate(axes):
                    inv[in_ax] = coords[out_ax]
                return _eval_node_at(cur.inputs[0], inv, stmts)
            if op == "reshape":
                cur_dims = _node_dim_exprs(cur, dyn_map)
                src_dims = _node_dim_exprs(cur.inputs[0], dyn_map)
                flat_v = _ravel_expr(coords, cur_dims)
                src_coords = _unravel_expr(flat_v, src_dims)
                return _eval_node_at(cur.inputs[0], src_coords, stmts)
            if op == "slice":
                ranges = tuple(cur.attrs["ranges"])
                src_coords = [
                    BinaryOp("+", coords[ax], Const(int(ranges[ax][0]), "i64"), "i64")
                    for ax in range(len(coords))
                ]
                return _eval_node_at(cur.inputs[0], src_coords, stmts)
            arg_vals = [_eval_node_at(inp, coords, stmts) for inp in cur.inputs]
            return _lower_scalar_op(cur, arg_vals, dt, stmts, _next_tmp)

        loop_body: list[Stmt] = []
        gid_var = Var("_gid", "i64")
        out_coords = _unravel_expr(gid_var, out_dims)

        if nd.op in _FUSABLE_POINTWISE_OPS:
            val_expr = _eval_node_at(nd, out_coords, loop_body)
            loop_body.append(Store(out_buf, gid_var, val_expr))
        elif nd.op in ("reduce", "reduce_sum", "reduce_max", "reduce_min"):
            src_nd = nd.inputs[0]
            src_dims = _node_dim_exprs(src_nd, dyn_map)
            for sym in dyn_map.get(src_nd, {}).values():
                if sym not in used_syms:
                    used_syms.append(sym)
            red_axes = tuple(sorted(int(a) for a in nd.attrs["axes"]))
            red_set = set(red_axes)
            red_kind = (
                str(nd.attrs.get("kind", "sum"))
                if nd.op == "reduce"
                else nd.op.removeprefix("reduce_")
            )
            if red_kind == "sum":
                init_c: Expr = Const(0.0 if is_float_type(out_dt) else 0, out_dt)
            elif red_kind == "max":
                init_c = Const(-1.0e30 if out_dt == "f32" else -1.0e300, out_dt)
            else:
                init_c = Const(1.0e30 if out_dt == "f32" else 1.0e300, out_dt)
            acc_name = "_acc"
            loop_body.append(DeclVar(acc_name, out_dt, init_c))
            red_vars = [Var(f"_r{k}", "i64") for k in range(len(red_axes))]
            src_coords: list[Expr] = []
            oi = 0
            ri = 0
            for ax in range(len(src_dims)):
                if ax in red_set:
                    src_coords.append(red_vars[ri])
                    ri += 1
                else:
                    src_coords.append(out_coords[oi])
                    oi += 1
            inner_stmts: list[Stmt] = []
            elem_e = _eval_node_at(src_nd, src_coords, inner_stmts)
            if red_kind == "sum":
                inner_stmts.append(Assign(acc_name, elem_e, "+="))
            elif red_kind == "max":
                inner_stmts.append(
                    Assign(
                        acc_name,
                        MathCall("max", (Var(acc_name, out_dt), elem_e), out_dt),
                        "=",
                    )
                )
            else:
                inner_stmts.append(
                    Assign(
                        acc_name,
                        MathCall("min", (Var(acc_name, out_dt), elem_e), out_dt),
                        "=",
                    )
                )
            wrapped: tuple[Stmt, ...] = tuple(inner_stmts)
            for k in range(len(red_axes) - 1, -1, -1):
                ax = red_axes[k]
                wrapped = (
                    ForLoop(
                        var=red_vars[k].name,
                        start=Const(0, "i64"),
                        stop=src_dims[ax],
                        body=wrapped,
                    ),
                )
            loop_body.extend(wrapped)
            loop_body.append(Store(out_buf, gid_var, Var(acc_name, out_dt)))
        elif nd.op == "runtime_indexed_select":
            data_nd = nd.inputs[0]
            map_nds = nd.inputs[1:]
            sel_axes = tuple(int(a) for a in nd.attrs["axes"])
            lead_coord = out_coords[0]
            sel_coord_by_ax: dict[int, Expr] = {}
            for ax, m_nd in zip(sel_axes, map_nds, strict=True):
                idx_v = _eval_node_at(m_nd, [lead_coord], loop_body)
                sel_coord_by_ax[ax] = (
                    idx_v if idx_v.dtype == "i64" else CastOp(idx_v, "i64")
                )
            data_coords: list[Expr] = []
            rem_i = 1
            for ax in range(len(data_nd.spec.shape)):
                if ax in sel_coord_by_ax:
                    data_coords.append(sel_coord_by_ax[ax])
                else:
                    data_coords.append(out_coords[rem_i])
                    rem_i += 1
            val_e = _eval_node_at(data_nd, data_coords, loop_body)
            loop_body.append(Store(out_buf, gid_var, val_e))
        elif nd.op == "runtime_indexed_scatter_add":
            # Emit a race-free zero-init kernel before the atomic scatter-add kernel
            # so output buffers are cleanly zeroed across CUDA/CPU/WebGPU boundaries.
            zero_syms = list(dict.fromkeys(dyn_map.get(nd, {}).values()))
            zero_k_name = f"{k_name}_zero"
            zero_val = Const(0.0 if is_float_type(out_dt) else 0, out_dt)
            zero_params: list[KernelParam] = [
                BufferParam(out_buf, out_dt, readonly=False),
                *(ScalarParam(sym, "i64") for sym in zero_syms),
            ]
            kernels.append(
                KernelFunc(
                    name=zero_k_name,
                    params=tuple(zero_params),
                    body=(
                        ForLoop(
                            var="_gid",
                            start=Const(0, "i64"),
                            stop=out_total,
                            body=(Store(out_buf, Var("_gid", "i64"), zero_val),),
                            parallel="grid_stride",
                        ),
                    ),
                    workgroup_size=(workgroup_size, 1, 1),
                    doc=f"Zero-initialize output for runtime_indexed_scatter_add -> {out_buf}",
                )
            )
            calls.append(
                LoweredKernelCall(
                    kernel_name=zero_k_name,
                    buffer_args=(out_buf,),
                    scalar_args=tuple(zero_syms),
                    grid_shape=tuple(int(d) for d in nd.spec.shape),
                    grid_dynamic_axes=tuple(sorted(dyn_map.get(nd, {}).items())),
                )
            )

            src_nd = nd.inputs[0]
            map_nds = nd.inputs[1:]
            sel_axes = tuple(int(a) for a in nd.attrs["axes"])
            src_dims = _node_dim_exprs(src_nd, dyn_map)
            src_total = _prod_expr(src_dims)
            for sym in dyn_map.get(src_nd, {}).values():
                if sym not in used_syms:
                    used_syms.append(sym)
            src_coords = _unravel_expr(gid_var, src_dims)
            lead_coord = src_coords[0]
            sel_coord_by_ax = {}
            for ax, m_nd in zip(sel_axes, map_nds, strict=True):
                idx_v = _eval_node_at(m_nd, [lead_coord], loop_body)
                sel_coord_by_ax[ax] = (
                    idx_v if idx_v.dtype == "i64" else CastOp(idx_v, "i64")
                )
            dst_coords: list[Expr] = []
            rem_i = 1
            for ax in range(len(out_dims)):
                if ax in sel_coord_by_ax:
                    dst_coords.append(sel_coord_by_ax[ax])
                else:
                    dst_coords.append(src_coords[rem_i])
                    rem_i += 1
            val_e = _eval_node_at(src_nd, src_coords, loop_body)
            dst_flat = _ravel_expr(dst_coords, out_dims)
            loop_body.append(AtomicAdd(out_buf, dst_flat, val_e))

            scatter_params: list[KernelParam] = [
                BufferParam(out_buf, out_dt, readonly=False),
                *(
                    BufferParam(
                        buf_names[rb],
                        tensor_dtype_to_low_ir(rb.spec.dtype),
                        readonly=True,
                    )
                    for rb in read_bufs
                ),
                *(ScalarParam(sym, "i64") for sym in used_syms),
            ]
            kernels.append(
                KernelFunc(
                    name=k_name,
                    params=tuple(scatter_params),
                    body=(
                        ForLoop(
                            var="_gid",
                            start=Const(0, "i64"),
                            stop=src_total,
                            body=tuple(loop_body),
                            parallel="grid_stride",
                        ),
                    ),
                    workgroup_size=(workgroup_size, 1, 1),
                    doc=f"Lowered TensorIR op=runtime_indexed_scatter_add -> {out_buf}",
                )
            )
            calls.append(
                LoweredKernelCall(
                    kernel_name=k_name,
                    buffer_args=(out_buf, *(buf_names[rb] for rb in read_bufs)),
                    scalar_args=tuple(used_syms),
                    grid_shape=tuple(int(d) for d in src_nd.spec.shape),
                    grid_dynamic_axes=tuple(sorted(dyn_map.get(src_nd, {}).items())),
                )
            )
            continue
        elif nd.op == "runtime_segment_sum":
            value_nd, offsets_nd = nd.inputs[0], nd.inputs[1]
            seg_axis = int(nd.attrs["axis"])
            for sym in dyn_map.get(value_nd, {}).values():
                if sym not in used_syms:
                    used_syms.append(sym)
            for sym in dyn_map.get(offsets_nd, {}).values():
                if sym not in used_syms:
                    used_syms.append(sym)
            seg_coord = out_coords[seg_axis]
            start_raw = _eval_node_at(offsets_nd, [seg_coord], loop_body)
            stop_raw = _eval_node_at(
                offsets_nd,
                [BinaryOp("+", seg_coord, Const(1, "i64"), "i64")],
                loop_body,
            )
            loop_body.append(
                Let(
                    "_seg_start",
                    "i64",
                    start_raw if start_raw.dtype == "i64" else CastOp(start_raw, "i64"),
                )
            )
            loop_body.append(
                Let(
                    "_seg_stop",
                    "i64",
                    stop_raw if stop_raw.dtype == "i64" else CastOp(stop_raw, "i64"),
                )
            )
            acc_name = "_acc"
            loop_body.append(
                DeclVar(
                    acc_name,
                    out_dt,
                    Const(0.0 if is_float_type(out_dt) else 0, out_dt),
                )
            )
            seg_e = Var("_se", "i64")
            seg_src_coords = [
                *out_coords[:seg_axis],
                seg_e,
                *out_coords[seg_axis + 1 :],
            ]
            seg_inner: list[Stmt] = []
            seg_val = _eval_node_at(value_nd, seg_src_coords, seg_inner)
            seg_inner.append(Assign(acc_name, seg_val, "+="))
            loop_body.append(
                ForLoop(
                    var="_se",
                    start=Var("_seg_start", "i64"),
                    stop=Var("_seg_stop", "i64"),
                    body=tuple(seg_inner),
                )
            )
            loop_body.append(Store(out_buf, gid_var, Var(acc_name, out_dt)))
        elif nd.op == "take":
            data_nd, idx_nd = nd.inputs[0], nd.inputs[1]
            axis = int(nd.attrs["axis"])
            idx_ndim = len(idx_nd.spec.shape)
            idx_coords = out_coords[axis : axis + idx_ndim]
            idx_val = _eval_node_at(idx_nd, idx_coords, loop_body)
            idx_i64 = idx_val if idx_val.dtype == "i64" else CastOp(idx_val, "i64")
            data_coords = [
                *out_coords[:axis],
                idx_i64,
                *out_coords[axis + idx_ndim :],
            ]
            val_e = _eval_node_at(data_nd, data_coords, loop_body)
            loop_body.append(Store(out_buf, gid_var, val_e))
        elif nd.op == "einsum":
            labels = nd.attrs["labels"]
            out_labels = tuple(int(lbl) for lbl in nd.attrs["output"])
            coeff = Fraction(*nd.attrs["coefficient"])
            lbl_dim: dict[int, Expr] = {}
            for inp, lbls in zip(nd.inputs, labels, strict=True):
                idims = _node_dim_exprs(inp, dyn_map)
                for sym in dyn_map.get(inp, {}).values():
                    if sym not in used_syms:
                        used_syms.append(sym)
                for ax, lbl in enumerate(lbls):
                    lbl_dim.setdefault(int(lbl), idims[ax])
            out_lbl_to_coord: dict[int, Expr] = {
                lbl: out_coords[ax] for ax, lbl in enumerate(out_labels)
            }
            contract_lbls = [
                lbl for lbl in sorted(lbl_dim) if lbl not in out_lbl_to_coord
            ]
            acc_name = "_acc"
            loop_body.append(DeclVar(acc_name, out_dt, Const(0.0, out_dt)))
            c_vars = {lbl: Var(f"_c{lbl}", "i64") for lbl in contract_lbls}
            lbl_coord = {**out_lbl_to_coord, **c_vars}
            ein_inner_stmts: list[Stmt] = []
            prod_terms: list[Expr] = []
            for inp, lbls in zip(nd.inputs, labels, strict=True):
                icoords = [lbl_coord[int(lbl)] for lbl in lbls]
                prod_terms.append(_eval_node_at(inp, icoords, ein_inner_stmts))
            term = prod_terms[0]
            for t in prod_terms[1:]:
                term = BinaryOp("*", term, t, out_dt)
            ein_inner_stmts.append(Assign(acc_name, term, "+="))
            wrapped = tuple(ein_inner_stmts)
            for lbl in reversed(contract_lbls):
                wrapped = (
                    ForLoop(
                        var=c_vars[lbl].name,
                        start=Const(0, "i64"),
                        stop=lbl_dim[lbl],
                        body=wrapped,
                    ),
                )
            loop_body.extend(wrapped)
            final_val: Expr = Var(acc_name, out_dt)
            if coeff != 1:
                final_val = BinaryOp("*", Const(coeff, out_dt), final_val, out_dt)
            loop_body.append(Store(out_buf, gid_var, final_val))
        else:
            raise NotImplementedError(
                f"low_ir program lowering does not yet support op={nd.op!r}"
            )

        kernel_body: tuple[Stmt, ...] = (
            ForLoop(
                var="_gid",
                start=Const(0, "i64"),
                stop=out_total,
                body=tuple(loop_body),
                parallel="grid_stride",
            ),
        )
        params: list[KernelParam] = [
            BufferParam(out_buf, out_dt, readonly=False),
            *(
                BufferParam(
                    buf_names[rb], tensor_dtype_to_low_ir(rb.spec.dtype), readonly=True
                )
                for rb in read_bufs
            ),
            *(ScalarParam(sym, "i64") for sym in used_syms),
        ]
        kernels.append(
            KernelFunc(
                name=k_name,
                params=tuple(params),
                body=kernel_body,
                workgroup_size=(workgroup_size, 1, 1),
                doc=f"Lowered TensorIR op={nd.op} -> {out_buf}",
            )
        )
        calls.append(
            LoweredKernelCall(
                kernel_name=k_name,
                buffer_args=(out_buf, *(buf_names[rb] for rb in read_bufs)),
                scalar_args=tuple(used_syms),
                grid_shape=tuple(int(d) for d in nd.spec.shape),
                grid_dynamic_axes=tuple(sorted(dyn_map.get(nd, {}).items())),
            )
        )

    module = LowIrModule(
        kernels=tuple(kernels),
        metadata=(("program_hash", program.logical_hash),),
    )
    pass_reports: dict[str, LowIrPassReport] = {}
    if optimize:
        module, pass_reports = optimize_module(module)
    stats: dict[str, LowIrKernelStats] = {}
    if verify:
        max_smem = target.max_shared_bytes if target is not None else None
        stats = verify_module(module, max_shared_bytes=max_smem)
    return LoweredLowIrProgram(
        module=module,
        buffers=tuple(buf_specs),
        calls=tuple(calls),
        symbol_order=tuple(sym_set),
        stats=stats,
        pass_reports=pass_reports,
        schedules=schedules,
        static_constants=static_constants,
        output_aliases=output_aliases,
    )


def estimate_grid_elements(
    call: LoweredKernelCall, sym_values: typing.Mapping[str, int]
) -> int:
    """Compute concrete element count for ``call`` given runtime dynamic symbol extents."""
    dyn_by_ax = dict(call.grid_dynamic_axes)
    return math.prod(
        sym_values[dyn_by_ax[ax]] if ax in dyn_by_ax else ext
        for ax, ext in enumerate(call.grid_shape)
    )
