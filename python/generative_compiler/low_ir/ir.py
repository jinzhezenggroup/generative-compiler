"""Structured Low-Level Tile / Loop IR (``low_ir``) for multi-target code generation.

``low_ir`` sits strictly between high-level ``TensorIR`` (and its target-agnostic
mid-end passes) and concrete target code emitters (CUDA C++, CPU C++17/OpenMP,
WebGPU WGSL). Instead of concatenating target source strings inside each fusion
pass, lowering constructs immutable, typed, verified ``KernelFunc`` trees that
undergo composable low-level optimizations (algebraic simplification, FMA
contraction, CSE, LICM, DCE) before thin target-specific emission.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

if typing.TYPE_CHECKING:
    from fractions import Fraction

ScalarType = typing.Literal[
    "f16", "bf16", "f32", "f64", "i32", "i64", "u8", "u32", "u64", "bool"
]
MemSpace = typing.Literal["global", "shared", "local", "constant"]
ParallelKind = typing.Literal["serial", "unroll", "parallel_omp", "grid_stride"]
BarrierKind = typing.Literal[
    "block_sync", "warp_sync", "cp_async_commit", "cp_async_wait"
]
WarpReduceOp = typing.Literal["sum", "max", "min"]
AtomicOpKind = typing.Literal["add", "or", "and", "max", "min", "exch", "cas"]
WarpShuffleOp = typing.Literal["idx", "down", "up", "xor"]
WarpVoteOp = typing.Literal["any", "all"]
WarpScanOp = typing.Literal["inclusive_sum", "exclusive_sum"]
RoundingMode = typing.Literal["default", "rn"]
IntrinsicKind = typing.Literal[
    "thread_id", "block_id", "block_dim", "grid_dim", "lane_id", "warp_id", "global_id"
]

_SCALAR_BYTES: dict[str, int] = {
    "bool": 1,
    "u8": 1,
    "f16": 2,
    "bf16": 2,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "f64": 8,
    "i64": 8,
    "u64": 8,
}

_TENSOR_IR_DTYPE_MAP: dict[str, ScalarType] = {
    "float16": "f16",
    "bfloat16": "bf16",
    "float32": "f32",
    "float64": "f64",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint32": "u32",
    "uint64": "u64",
    "bool": "bool",
    "f16": "f16",
    "bf16": "bf16",
    "f32": "f32",
    "f64": "f64",
    "i32": "i32",
    "i64": "i64",
    "u8": "u8",
    "u32": "u32",
    "u64": "u64",
}


def scalar_bytes(dtype: ScalarType) -> int:
    """Return element storage size in bytes for a ``low_ir`` scalar type."""
    return _SCALAR_BYTES[dtype]


def is_float_type(dtype: ScalarType) -> bool:
    """Return ``True`` for floating-point scalar types."""
    return dtype in ("f16", "bf16", "f32", "f64")


def is_int_type(dtype: ScalarType) -> bool:
    """Return ``True`` for signed or unsigned integer scalar types."""
    return dtype in ("i32", "i64", "u8", "u32", "u64")


def tensor_dtype_to_low_ir(dtype: str) -> ScalarType:
    """Map a TensorIR dtype string (e.g. ``'float32'``) to a ``ScalarType``."""
    mapped = _TENSOR_IR_DTYPE_MAP.get(dtype)
    if mapped is None:
        raise ValueError(f"unsupported low_ir scalar dtype: {dtype!r}")
    return mapped


# ---------------------------------------------------------------------------
# Kernel Parameters & Shared-Memory Declarations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferParam:
    """Pointer/storage buffer parameter passed to a ``KernelFunc``."""

    name: str
    dtype: ScalarType
    readonly: bool = False
    restrict: bool = True
    memspace: MemSpace = "global"
    alignment: int = 16


@dataclass(frozen=True)
class ScalarParam:
    """By-value scalar parameter (e.g. dynamic symbol extent) passed to a kernel."""

    name: str
    dtype: ScalarType = "i64"


KernelParam = BufferParam | ScalarParam


@dataclass(frozen=True)
class SharedBuffer:
    """Workgroup/CTA-local shared memory buffer declaration."""

    name: str
    dtype: ScalarType
    num_elems: int = 0
    align: int = 16
    dynamic: bool = False

    @property
    def nbytes(self) -> int:
        return 0 if self.dynamic else self.num_elems * scalar_bytes(self.dtype)


# ---------------------------------------------------------------------------
# Pure Scalar & Memory-Read Expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Var:
    """Reference to an immutable ``Let``, mutable ``DeclVar``, loop var, or param."""

    name: str
    dtype: ScalarType


@dataclass(frozen=True)
class Const:
    """Typed compile-time scalar constant."""

    value: int | float | bool | Fraction
    dtype: ScalarType


@dataclass(frozen=True)
class UnaryOp:
    """Unary arithmetic or logical operation."""

    op: typing.Literal["neg", "abs", "not", "bit_not"]
    operand: Expr
    dtype: ScalarType


@dataclass(frozen=True)
class BinaryOp:
    """Binary arithmetic, comparison, logical, or bitwise operation.

    Setting ``rounding="rn"`` enforces strict IEEE-754 round-to-nearest-even
    without FMA contraction (e.g. ``__dadd_rn`` / ``__dmul_rn`` on CUDA/HIP)
    for error-free transformations and bit-exact reductions.
    """

    op: str
    lhs: Expr
    rhs: Expr
    dtype: ScalarType
    rounding: RoundingMode = "default"


@dataclass(frozen=True)
class FmaOp:
    """Explicit fused multiply-add ``a * b + c``."""

    a: Expr
    b: Expr
    c: Expr
    dtype: ScalarType
    rounding: RoundingMode = "default"


@dataclass(frozen=True)
class SelectOp:
    """Ternary conditional selection ``cond ? true_val : false_val``."""

    cond: Expr
    true_val: Expr
    false_val: Expr
    dtype: ScalarType


@dataclass(frozen=True)
class CastOp:
    """Explicit scalar type conversion."""

    value: Expr
    dtype: ScalarType
    rounding: RoundingMode = "default"


@dataclass(frozen=True)
class BitCastOp:
    """Bit-preserving scalar reinterpretation (e.g. ``f32 <-> u32`` or ``f32 <-> i32``)."""

    value: Expr
    dtype: ScalarType


@dataclass(frozen=True)
class IsNull:
    """Test whether an optional pointer buffer parameter is null (``buf == nullptr``)."""

    buf: str
    dtype: ScalarType = "bool"


@dataclass(frozen=True)
class MathCall:
    """Portable elementary math builtin (``exp``, ``sqrt``, ``tanh``, etc.)."""

    fn: str
    args: tuple[Expr, ...]
    dtype: ScalarType


@dataclass(frozen=True)
class IntrinsicIdx:
    """Hardware execution-index intrinsic (thread/block/lane/global id)."""

    kind: IntrinsicKind
    axis: int = 0
    dtype: ScalarType = "i32"


@dataclass(frozen=True)
class Load:
    """Scalar element load ``buf[index]``."""

    buf: str
    index: Expr
    dtype: ScalarType
    readonly_cache: bool = False
    memspace: MemSpace = "global"


@dataclass(frozen=True)
class VectorLoad:
    """Contiguous vector load of ``lanes`` elements (``2`` or ``4``) starting at ``index``."""

    buf: str
    index: Expr
    dtype: ScalarType
    lanes: int = 4
    readonly_cache: bool = False
    memspace: MemSpace = "global"


Expr = (
    Var
    | Const
    | UnaryOp
    | BinaryOp
    | FmaOp
    | SelectOp
    | CastOp
    | BitCastOp
    | IsNull
    | MathCall
    | IntrinsicIdx
    | Load
    | VectorLoad
)


# ---------------------------------------------------------------------------
# Structured Statements
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Let:
    """Immutable SSA-style local variable binding."""

    name: str
    dtype: ScalarType
    value: Expr


@dataclass(frozen=True)
class DeclVar:
    """Mutable local variable declaration (e.g. loop accumulator)."""

    name: str
    dtype: ScalarType
    init: Expr | None = None


@dataclass(frozen=True)
class DeclArray:
    """Static-sized register-resident local array (``memspace="local"``).

    Indices into a ``DeclArray`` are verified statically in :mod:`verify` to be
    compile-time constants or unrolled ``ForLoop`` variables so hardware
    compilers (e.g. ``ptxas``) scalarize all elements into registers with zero
    local-memory stack spills.
    """

    name: str
    dtype: ScalarType
    num_elems: int
    init: Expr | None = None


@dataclass(frozen=True)
class Assign:
    """Assignment or compound update to a declared mutable variable."""

    name: str
    value: Expr
    op: typing.Literal["=", "+=", "-=", "*=", "|=", "&="] = "="


@dataclass(frozen=True)
class Store:
    """Scalar memory store ``buf[index] = value``."""

    buf: str
    index: Expr
    value: Expr
    memspace: MemSpace = "global"


@dataclass(frozen=True)
class VectorLoadUnpack:
    """Contiguous vector load of ``len(dst_names)`` elements (2 or 4) unpacked to SSA locals."""

    buf: str
    index: Expr
    dst_names: tuple[str, ...]
    dtype: ScalarType
    readonly_cache: bool = False
    memspace: MemSpace = "global"


@dataclass(frozen=True)
class VectorStore:
    """Contiguous vector store of ``len(values)`` elements (2 or 4) starting at ``index``."""

    buf: str
    index: Expr
    values: tuple[Expr, ...]
    dtype: ScalarType
    memspace: MemSpace = "global"

    @property
    def lanes(self) -> int:
        return len(self.values)


@dataclass(frozen=True)
class AtomicAdd:
    """Atomic floating-point or integer addition ``atomicAdd(&buf[index], value)``."""

    buf: str
    index: Expr
    value: Expr
    memspace: MemSpace = "global"


@dataclass(frozen=True)
class AtomicOp:
    """General atomic read-modify-write (``add``, ``or``, ``and``, ``max``, ``min``, ``exch``, ``cas``).

    When ``op == "cas"``, ``compare`` supplies the expected value for
    compare-and-swap (``atomicCAS`` / ``atomic_compare_exchange``).
    """

    op: AtomicOpKind
    buf: str
    index: Expr
    value: Expr
    dst: str | None = None
    dtype: ScalarType = "i32"
    memspace: MemSpace = "global"
    compare: Expr | None = None


@dataclass(frozen=True)
class ForLoop:
    """Structured counted loop ``for (var = start; var < stop; var += step)``."""

    var: str
    start: Expr
    stop: Expr
    body: tuple[Stmt, ...]
    step: Expr = Const(1, "i64")
    var_dtype: ScalarType = "i64"
    parallel: ParallelKind = "serial"
    unroll: int | bool | None = None


@dataclass(frozen=True)
class IfStmt:
    """Structured branch; ``uniform=True`` marks warp/workgroup-uniform predicates."""

    cond: Expr
    then_body: tuple[Stmt, ...]
    else_body: tuple[Stmt, ...] = ()
    uniform: bool = False


@dataclass(frozen=True)
class WhileLoop:
    """Structured while loop."""

    cond: Expr
    body: tuple[Stmt, ...]
    uniform: bool = False


@dataclass(frozen=True)
class Barrier:
    """Explicit synchronization or async-copy pipeline barrier."""

    kind: BarrierKind = "block_sync"
    wait_groups: int = 0


@dataclass(frozen=True)
class WarpReduce:
    """Subgroup/warp butterfly reduction of ``src`` into ``dst`` across ``width`` lanes."""

    op: WarpReduceOp
    src: str
    dst: str
    width: int = 32
    dtype: ScalarType = "f32"


@dataclass(frozen=True)
class WarpBallot:
    """32-lane virtual-warp ballot storing active predicate bitmask (``u32``) into ``dst``."""

    dst: str
    pred: Expr
    width: int = 32


@dataclass(frozen=True)
class WarpShuffle:
    """Explicit-width subgroup shuffle (``idx``, ``down``, ``up``, or ``xor``) storing into ``dst``."""

    op: WarpShuffleOp
    dst: str
    src: Expr
    lane_or_mask: Expr
    width: int = 32
    dtype: ScalarType = "f32"

    @property
    def mode(self) -> WarpShuffleOp:
        """Alias for ``op`` (``'idx'``, ``'down'``, ``'up'``, or ``'xor'``)."""
        return self.op


@dataclass(frozen=True)
class WarpVote:
    """Explicit-width subgroup predicate vote (``any`` or ``all``) storing ``bool`` into ``dst``."""

    op: WarpVoteOp
    dst: str
    pred: Expr
    width: int = 32


@dataclass(frozen=True)
class WarpScan:
    """Explicit-width subgroup prefix sum (``inclusive_sum`` or ``exclusive_sum``) storing into ``dst``."""

    op: WarpScanOp
    src: str
    dst: str
    width: int = 32
    dtype: ScalarType = "i32"


@dataclass(frozen=True)
class BreakStmt:
    """Structured loop break statement."""


@dataclass(frozen=True)
class ReturnStmt:
    """Structured early kernel return statement."""


@dataclass(frozen=True)
class AsyncCopy:
    """Asynchronous global-to-shared memory tile transfer (``cp.async`` on sm_80+)."""

    dst_shared: str
    dst_index: Expr
    src_global: str
    src_index: Expr
    num_bytes: int


@dataclass(frozen=True)
class Comment:
    """Non-semantic human-readable annotation emitted into target code."""

    text: str


@dataclass(frozen=True)
class RawStmt:
    """Explicit, auditable target-specific escape hatch (e.g. inline PTX MMA)."""

    code: str
    targets: tuple[str, ...] = ("cuda",)


Stmt = (
    Let
    | DeclVar
    | DeclArray
    | Assign
    | Store
    | VectorLoadUnpack
    | VectorStore
    | AtomicAdd
    | AtomicOp
    | ForLoop
    | IfStmt
    | WhileLoop
    | Barrier
    | WarpReduce
    | WarpBallot
    | WarpShuffle
    | WarpVote
    | WarpScan
    | BreakStmt
    | ReturnStmt
    | AsyncCopy
    | Comment
    | RawStmt
)


# ---------------------------------------------------------------------------
# Kernel & Module Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelFunc:
    """Self-contained low-level compute kernel executable on CUDA, HIP, Metal, CPU, or WebGPU."""

    name: str
    params: tuple[KernelParam, ...]
    body: tuple[Stmt, ...]
    shared_buffers: tuple[SharedBuffer, ...] = ()
    launch_bounds: tuple[int, ...] | None = None
    workgroup_size: tuple[int, int, int] = (256, 1, 1)
    grid_axis_param: str | None = None
    grid_dims: tuple[Expr, Expr, Expr] | None = None
    doc: str = ""


@dataclass(frozen=True)
class LowIrModule:
    """Collection of related ``KernelFunc`` definitions and deterministic metadata."""

    kernels: tuple[KernelFunc, ...]
    helper_code: str = ""
    metadata: tuple[tuple[str, str], ...] = ()


# ---------------------------------------------------------------------------
# Expression & Statement Tree Rewriters and Free-Variable Queries
# ---------------------------------------------------------------------------


def expr_free_vars(expr: Expr) -> frozenset[str]:
    """Return all variable names read by ``expr``."""
    if isinstance(expr, Var):
        return frozenset((expr.name,))
    if isinstance(expr, (Const, IntrinsicIdx, IsNull)):
        return frozenset()
    if isinstance(expr, (UnaryOp, CastOp, BitCastOp)):
        sub = expr.operand if isinstance(expr, UnaryOp) else expr.value
        return expr_free_vars(sub)
    if isinstance(expr, BinaryOp):
        return expr_free_vars(expr.lhs) | expr_free_vars(expr.rhs)
    if isinstance(expr, FmaOp):
        return expr_free_vars(expr.a) | expr_free_vars(expr.b) | expr_free_vars(expr.c)
    if isinstance(expr, SelectOp):
        return (
            expr_free_vars(expr.cond)
            | expr_free_vars(expr.true_val)
            | expr_free_vars(expr.false_val)
        )
    if isinstance(expr, MathCall):
        out: set[str] = set()
        for arg in expr.args:
            out.update(expr_free_vars(arg))
        return frozenset(out)
    if isinstance(expr, (Load, VectorLoad)):
        return expr_free_vars(expr.index)
    return frozenset()


def expr_read_buffers(expr: Expr) -> frozenset[str]:
    """Return all buffer names loaded by ``expr``."""
    if isinstance(expr, (Var, Const, IntrinsicIdx, IsNull)):
        return frozenset()
    if isinstance(expr, (Load, VectorLoad)):
        return frozenset((expr.buf,)) | expr_read_buffers(expr.index)
    if isinstance(expr, UnaryOp):
        return expr_read_buffers(expr.operand)
    if isinstance(expr, (CastOp, BitCastOp)):
        return expr_read_buffers(expr.value)
    if isinstance(expr, BinaryOp):
        return expr_read_buffers(expr.lhs) | expr_read_buffers(expr.rhs)
    if isinstance(expr, FmaOp):
        return (
            expr_read_buffers(expr.a)
            | expr_read_buffers(expr.b)
            | expr_read_buffers(expr.c)
        )
    if isinstance(expr, SelectOp):
        return (
            expr_read_buffers(expr.cond)
            | expr_read_buffers(expr.true_val)
            | expr_read_buffers(expr.false_val)
        )
    if isinstance(expr, MathCall):
        out: set[str] = set()
        for arg in expr.args:
            out.update(expr_read_buffers(arg))
        return frozenset(out)
    return frozenset()


def expr_has_intrinsic(expr: Expr) -> bool:
    """Return ``True`` if ``expr`` references a thread/lane/warp hardware index."""
    if isinstance(expr, IntrinsicIdx):
        return True
    if isinstance(expr, (Var, Const, IsNull)):
        return False
    if isinstance(expr, UnaryOp):
        return expr_has_intrinsic(expr.operand)
    if isinstance(expr, (CastOp, BitCastOp)):
        return expr_has_intrinsic(expr.value)
    if isinstance(expr, BinaryOp):
        return expr_has_intrinsic(expr.lhs) or expr_has_intrinsic(expr.rhs)
    if isinstance(expr, FmaOp):
        return (
            expr_has_intrinsic(expr.a)
            or expr_has_intrinsic(expr.b)
            or expr_has_intrinsic(expr.c)
        )
    if isinstance(expr, SelectOp):
        return (
            expr_has_intrinsic(expr.cond)
            or expr_has_intrinsic(expr.true_val)
            or expr_has_intrinsic(expr.false_val)
        )
    if isinstance(expr, MathCall):
        return any(expr_has_intrinsic(a) for a in expr.args)
    if isinstance(expr, (Load, VectorLoad)):
        return expr_has_intrinsic(expr.index)
    return False


def map_expr(expr: Expr, fn: typing.Callable[[Expr], Expr]) -> Expr:
    """Bottom-up recursive rewrite of ``expr`` applying ``fn`` to each node."""
    if isinstance(expr, (Var, Const, IntrinsicIdx, IsNull)):
        return fn(expr)
    if isinstance(expr, UnaryOp):
        new_op = map_expr(expr.operand, fn)
        rebuilt: Expr = (
            expr if new_op is expr.operand else UnaryOp(expr.op, new_op, expr.dtype)
        )
        return fn(rebuilt)
    if isinstance(expr, CastOp):
        new_v = map_expr(expr.value, fn)
        rebuilt = (
            expr if new_v is expr.value else CastOp(new_v, expr.dtype, expr.rounding)
        )
        return fn(rebuilt)
    if isinstance(expr, BitCastOp):
        new_v = map_expr(expr.value, fn)
        rebuilt = expr if new_v is expr.value else BitCastOp(new_v, expr.dtype)
        return fn(rebuilt)
    if isinstance(expr, BinaryOp):
        new_l = map_expr(expr.lhs, fn)
        new_r = map_expr(expr.rhs, fn)
        rebuilt = (
            expr
            if (new_l is expr.lhs and new_r is expr.rhs)
            else BinaryOp(expr.op, new_l, new_r, expr.dtype, expr.rounding)
        )
        return fn(rebuilt)
    if isinstance(expr, FmaOp):
        na, nb, nc = map_expr(expr.a, fn), map_expr(expr.b, fn), map_expr(expr.c, fn)
        rebuilt = (
            expr
            if (na is expr.a and nb is expr.b and nc is expr.c)
            else FmaOp(na, nb, nc, expr.dtype, expr.rounding)
        )
        return fn(rebuilt)
    if isinstance(expr, SelectOp):
        nc = map_expr(expr.cond, fn)
        nt = map_expr(expr.true_val, fn)
        nf = map_expr(expr.false_val, fn)
        rebuilt = (
            expr
            if (nc is expr.cond and nt is expr.true_val and nf is expr.false_val)
            else SelectOp(nc, nt, nf, expr.dtype)
        )
        return fn(rebuilt)
    if isinstance(expr, MathCall):
        new_args = tuple(map_expr(a, fn) for a in expr.args)
        rebuilt = (
            expr
            if all(a is b for a, b in zip(new_args, expr.args, strict=True))
            else MathCall(expr.fn, new_args, expr.dtype)
        )
        return fn(rebuilt)
    if isinstance(expr, Load):
        ni = map_expr(expr.index, fn)
        rebuilt = (
            expr
            if ni is expr.index
            else Load(expr.buf, ni, expr.dtype, expr.readonly_cache, expr.memspace)
        )
        return fn(rebuilt)
    if isinstance(expr, VectorLoad):
        ni = map_expr(expr.index, fn)
        rebuilt = (
            expr
            if ni is expr.index
            else VectorLoad(
                expr.buf, ni, expr.dtype, expr.lanes, expr.readonly_cache, expr.memspace
            )
        )
        return fn(rebuilt)
    return fn(expr)


def map_stmt_exprs(stmt: Stmt, fn: typing.Callable[[Expr], Expr]) -> Stmt:
    """Apply ``fn`` to every expression directly and recursively inside ``stmt``."""
    if isinstance(stmt, Let):
        return Let(stmt.name, stmt.dtype, map_expr(stmt.value, fn))
    if isinstance(stmt, DeclVar):
        return DeclVar(
            stmt.name,
            stmt.dtype,
            None if stmt.init is None else map_expr(stmt.init, fn),
        )
    if isinstance(stmt, DeclArray):
        return DeclArray(
            stmt.name,
            stmt.dtype,
            stmt.num_elems,
            None if stmt.init is None else map_expr(stmt.init, fn),
        )
    if isinstance(stmt, Assign):
        return Assign(stmt.name, map_expr(stmt.value, fn), stmt.op)
    if isinstance(stmt, Store):
        return Store(
            stmt.buf,
            map_expr(stmt.index, fn),
            map_expr(stmt.value, fn),
            stmt.memspace,
        )
    if isinstance(stmt, VectorLoadUnpack):
        return VectorLoadUnpack(
            stmt.buf,
            map_expr(stmt.index, fn),
            stmt.dst_names,
            stmt.dtype,
            stmt.readonly_cache,
            stmt.memspace,
        )
    if isinstance(stmt, VectorStore):
        return VectorStore(
            stmt.buf,
            map_expr(stmt.index, fn),
            tuple(map_expr(v, fn) for v in stmt.values),
            stmt.dtype,
            stmt.memspace,
        )
    if isinstance(stmt, AtomicAdd):
        return AtomicAdd(
            stmt.buf,
            map_expr(stmt.index, fn),
            map_expr(stmt.value, fn),
            stmt.memspace,
        )
    if isinstance(stmt, AtomicOp):
        return AtomicOp(
            stmt.op,
            stmt.buf,
            map_expr(stmt.index, fn),
            map_expr(stmt.value, fn),
            stmt.dst,
            stmt.dtype,
            stmt.memspace,
            None if stmt.compare is None else map_expr(stmt.compare, fn),
        )
    if isinstance(stmt, WarpBallot):
        return WarpBallot(stmt.dst, map_expr(stmt.pred, fn), stmt.width)
    if isinstance(stmt, WarpShuffle):
        return WarpShuffle(
            stmt.op,
            stmt.dst,
            map_expr(stmt.src, fn),
            map_expr(stmt.lane_or_mask, fn),
            stmt.width,
            stmt.dtype,
        )
    if isinstance(stmt, WarpVote):
        return WarpVote(stmt.op, stmt.dst, map_expr(stmt.pred, fn), stmt.width)
    if isinstance(stmt, WarpScan):
        return stmt
    if isinstance(stmt, ForLoop):
        return ForLoop(
            stmt.var,
            map_expr(stmt.start, fn),
            map_expr(stmt.stop, fn),
            tuple(map_stmt_exprs(s, fn) for s in stmt.body),
            map_expr(stmt.step, fn),
            stmt.var_dtype,
            stmt.parallel,
            stmt.unroll,
        )
    if isinstance(stmt, IfStmt):
        return IfStmt(
            map_expr(stmt.cond, fn),
            tuple(map_stmt_exprs(s, fn) for s in stmt.then_body),
            tuple(map_stmt_exprs(s, fn) for s in stmt.else_body),
            stmt.uniform,
        )
    if isinstance(stmt, WhileLoop):
        return WhileLoop(
            map_expr(stmt.cond, fn),
            tuple(map_stmt_exprs(s, fn) for s in stmt.body),
            stmt.uniform,
        )
    if isinstance(stmt, AsyncCopy):
        return AsyncCopy(
            stmt.dst_shared,
            map_expr(stmt.dst_index, fn),
            stmt.src_global,
            map_expr(stmt.src_index, fn),
            stmt.num_bytes,
        )
    return stmt


def stmt_has_sync(stmt: Stmt) -> bool:
    """Return ``True`` if ``stmt`` directly or transitively performs a barrier or subgroup op."""
    if isinstance(
        stmt, (Barrier, WarpReduce, WarpBallot, WarpShuffle, WarpVote, WarpScan)
    ):
        return True
    if isinstance(stmt, ForLoop):
        return any(stmt_has_sync(s) for s in stmt.body)
    if isinstance(stmt, IfStmt):
        return any(stmt_has_sync(s) for s in stmt.then_body) or any(
            stmt_has_sync(s) for s in stmt.else_body
        )
    if isinstance(stmt, WhileLoop):
        return any(stmt_has_sync(s) for s in stmt.body)
    return False


def stmt_has_intrinsic(stmt: Stmt) -> bool:
    """Return ``True`` if ``stmt`` references a hardware execution-index intrinsic."""
    if isinstance(stmt, Let):
        return expr_has_intrinsic(stmt.value)
    if isinstance(stmt, (DeclVar, DeclArray)):
        return stmt.init is not None and expr_has_intrinsic(stmt.init)
    if isinstance(stmt, Assign):
        return expr_has_intrinsic(stmt.value)
    if isinstance(stmt, (Store, AtomicAdd)):
        return expr_has_intrinsic(stmt.index) or expr_has_intrinsic(stmt.value)
    if isinstance(stmt, VectorStore):
        return expr_has_intrinsic(stmt.index) or any(
            expr_has_intrinsic(v) for v in stmt.values
        )
    if isinstance(stmt, AtomicOp):
        return (
            expr_has_intrinsic(stmt.index)
            or expr_has_intrinsic(stmt.value)
            or (stmt.compare is not None and expr_has_intrinsic(stmt.compare))
        )
    if isinstance(stmt, (WarpBallot, WarpVote)):
        return expr_has_intrinsic(stmt.pred)
    if isinstance(stmt, WarpShuffle):
        return expr_has_intrinsic(stmt.src) or expr_has_intrinsic(stmt.lane_or_mask)
    if isinstance(stmt, WarpScan):
        return False
    if isinstance(stmt, VectorLoadUnpack):
        return expr_has_intrinsic(stmt.index)
    if isinstance(stmt, VectorStore):
        return expr_has_intrinsic(stmt.index) or any(
            expr_has_intrinsic(v) for v in stmt.values
        )
    if isinstance(stmt, AsyncCopy):
        return expr_has_intrinsic(stmt.dst_index) or expr_has_intrinsic(stmt.src_index)
    if isinstance(stmt, ForLoop):
        return (
            expr_has_intrinsic(stmt.start)
            or expr_has_intrinsic(stmt.stop)
            or expr_has_intrinsic(stmt.step)
            or any(stmt_has_intrinsic(s) for s in stmt.body)
        )
    if isinstance(stmt, IfStmt):
        return (
            expr_has_intrinsic(stmt.cond)
            or any(stmt_has_intrinsic(s) for s in stmt.then_body)
            or any(stmt_has_intrinsic(s) for s in stmt.else_body)
        )
    if isinstance(stmt, WhileLoop):
        return expr_has_intrinsic(stmt.cond) or any(
            stmt_has_intrinsic(s) for s in stmt.body
        )
    return False


def kernel_is_spmd(kernel: KernelFunc) -> bool:
    """Return ``True`` if ``kernel`` uses CTA/workgroup intrinsics, barriers, or warp reductions."""
    if kernel.grid_dims is not None:
        return True
    return any(stmt_has_sync(s) or stmt_has_intrinsic(s) for s in kernel.body)
