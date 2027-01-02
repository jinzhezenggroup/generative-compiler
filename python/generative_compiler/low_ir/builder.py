"""Ergonomic, typed, stdlib-only builder API for ``generative_compiler.low_ir``.

Provides lightweight wrappers around immutable ``low_ir`` AST nodes so complex
multi-target GPU/CPU kernels can be authored concisely with full static type
safety and exact IR semantics:

- :class:`Val`: typed expression wrapper supporting Python arithmetic, bitwise,
  and comparison operators with automatic scalar literal coercion, plus math,
  cast, bitcast, FMA, and conditional-select helpers.
- :class:`BufRef`: typed handle for a global :class:`BufferParam` or workgroup
  :class:`SharedBuffer` supporting indexed loads (``buf[idx]``), indexed stores
  (``buf[idx] = val``), atomic operations, and null-pointer checks.
- :class:`KernelBuilder`: structured statement builder with context-managed
  control flow (``if_`` / ``elif_`` / ``else_``, ``for_``, ``while_``),
  hardware-index intrinsics, subgroup primitives, and automatic verification via
  :func:`verify_kernel`.

This module is strictly domain-agnostic and stdlib-only.
"""

from __future__ import annotations

import contextlib
import typing
from fractions import Fraction

from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    AtomicOp,
    AtomicOpKind,
    Barrier,
    BarrierKind,
    BinaryOp,
    BitCastOp,
    BreakStmt,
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
    IntrinsicKind,
    IsNull,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    MathCall,
    MemSpace,
    ParallelKind,
    RawStmt,
    ReturnStmt,
    RoundingMode,
    ScalarParam,
    ScalarType,
    SelectOp,
    SharedBuffer,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
    WarpBallot,
    WarpReduce,
    WarpReduceOp,
    WarpScan,
    WarpScanOp,
    WarpShuffle,
    WarpShuffleOp,
    WarpVote,
    WarpVoteOp,
    WhileLoop,
    is_float_type,
    is_int_type,
)
from .verify import verify_kernel

AssignOp = typing.Literal["=", "+=", "-=", "*=", "|=", "&="]
ScalarLiteral = int | float | bool | Fraction
ValLike = "Val | Expr | ScalarLiteral"

_SCALAR_TYPES: frozenset[str] = frozenset(
    ("f16", "bf16", "f32", "f64", "i32", "i64", "u8", "u32", "u64", "bool")
)

_EXPR_TYPES = (
    Var,
    Const,
    UnaryOp,
    BinaryOp,
    FmaOp,
    SelectOp,
    CastOp,
    BitCastOp,
    IsNull,
    MathCall,
    IntrinsicIdx,
    Load,
    VectorLoad,
)


def _is_val_like(obj: object) -> bool:
    """Return ``True`` if ``obj`` can be coerced to a ``low_ir.Expr``."""
    return isinstance(obj, (Val, *_EXPR_TYPES, bool, int, float, Fraction))


def _zero_const(dtype: ScalarType) -> Const:
    """Return the canonical zero/false ``Const`` for ``dtype``."""
    if dtype == "bool":
        return Const(False, "bool")
    if is_float_type(dtype):
        return Const(0.0, dtype)
    return Const(0, dtype)


def as_expr(value: Val | Expr | ScalarLiteral, dtype: ScalarType | None = None) -> Expr:
    """Coerce a :class:`Val`, raw :data:`Expr`, or Python scalar literal to :data:`Expr`.

    Existing :class:`Val` and :data:`Expr` inputs are returned verbatim without
    inserting implicit casts so IR semantics remain explicit. Python ``bool``,
    ``int``, ``float``, and :class:`~fractions.Fraction` literals are converted
    to typed :class:`Const` nodes using ``dtype`` when supplied (otherwise
    ``"bool"``, ``"i32"``, or ``"f64"``).
    """
    if isinstance(value, Val):
        return value.expr
    if isinstance(value, _EXPR_TYPES):
        return value
    # Check bool before int because bool is a subclass of int in Python.
    if isinstance(value, bool):
        if dtype is None or dtype == "bool":
            return Const(value, "bool")
        if is_float_type(dtype):
            return Const(float(int(value)), dtype)
        return Const(int(value), dtype)
    if isinstance(value, int):
        if dtype is None:
            return Const(value, "i32")
        if dtype == "bool":
            return Const(bool(value), "bool")
        if is_float_type(dtype):
            return Const(float(value), dtype)
        return Const(value, dtype)
    if isinstance(value, float):
        if dtype is None:
            return Const(value, "f64")
        if dtype == "bool":
            return Const(bool(value), "bool")
        if is_int_type(dtype):
            return Const(int(value), dtype)
        return Const(value, dtype)
    if isinstance(value, Fraction):
        if dtype is None:
            return Const(value, "f64")
        if dtype == "bool":
            return Const(bool(value), "bool")
        if is_int_type(dtype):
            return Const(int(value), dtype)
        return Const(value, dtype)
    raise TypeError(f"cannot convert {type(value).__name__!r} to low_ir.Expr")


def const(value: ScalarLiteral, dtype: ScalarType) -> Val:
    """Create a typed constant :class:`Val`."""
    return Val(as_expr(value, dtype))


class Val:
    """Lightweight typed wrapper around any immutable ``low_ir.Expr``.

    Supports full Python arithmetic, bitwise, and ordering operator overloading
    with automatic coercion of Python scalar literals to ``Const(..., self.dtype)``.
    Use :meth:`eq` / :meth:`ne` for IR equality predicates so Python identity,
    hashing, and container membership remain well-defined.
    """

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        if not isinstance(expr, _EXPR_TYPES):
            raise TypeError(f"Val requires a low_ir.Expr, got {type(expr).__name__!r}")
        self._expr = expr

    @property
    def expr(self) -> Expr:
        """Underlying immutable ``low_ir.Expr`` AST node."""
        return self._expr

    @property
    def dtype(self) -> ScalarType:
        """Static scalar type of the wrapped expression."""
        return self._expr.dtype

    @classmethod
    def const(cls, value: ScalarLiteral, dtype: ScalarType) -> Val:
        """Construct a typed constant :class:`Val`."""
        return cls(as_expr(value, dtype))

    def __repr__(self) -> str:
        return f"Val({self._expr!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Val):
            return self._expr == other._expr
        return False

    def __hash__(self) -> int:
        return hash(self._expr)

    def __bool__(self) -> typing.NoReturn:
        raise TypeError(
            "Val cannot be evaluated as a Python bool; use b.if_(cond), "
            "b.while_(cond), or cond.select(true_v, false_v)"
        )

    # ------------------------------------------------------------------
    # Binary arithmetic & bitwise helpers
    # ------------------------------------------------------------------

    def _binop(
        self,
        op: str,
        other: Val | Expr | ScalarLiteral,
        *,
        reverse: bool = False,
        rounding: RoundingMode = "default",
    ) -> Val:
        other_expr = as_expr(other, self.dtype)
        lhs, rhs = (other_expr, self._expr) if reverse else (self._expr, other_expr)
        return Val(BinaryOp(op, lhs, rhs, self.dtype, rounding=rounding))

    def add(
        self, other: Val | Expr | ScalarLiteral, *, rounding: RoundingMode = "default"
    ) -> Val:
        """Addition ``self + other`` with optional IEEE-754 ``rounding`` mode."""
        return self._binop("+", other, rounding=rounding)

    def sub(
        self, other: Val | Expr | ScalarLiteral, *, rounding: RoundingMode = "default"
    ) -> Val:
        """Subtraction ``self - other`` with optional IEEE-754 ``rounding`` mode."""
        return self._binop("-", other, rounding=rounding)

    def mul(
        self, other: Val | Expr | ScalarLiteral, *, rounding: RoundingMode = "default"
    ) -> Val:
        """Multiplication ``self * other`` with optional IEEE-754 ``rounding`` mode."""
        return self._binop("*", other, rounding=rounding)

    def div(
        self, other: Val | Expr | ScalarLiteral, *, rounding: RoundingMode = "default"
    ) -> Val:
        """Division ``self / other`` with optional IEEE-754 ``rounding`` mode."""
        return self._binop("/", other, rounding=rounding)

    def __add__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("+", other)

    def __radd__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("+", other, reverse=True)

    def __sub__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("-", other)

    def __rsub__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("-", other, reverse=True)

    def __mul__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("*", other)

    def __rmul__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("*", other, reverse=True)

    def __truediv__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("/", other)

    def __rtruediv__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("/", other, reverse=True)

    def __floordiv__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        q = self._binop("/", other)
        return q.floor() if is_float_type(self.dtype) else q

    def __rfloordiv__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        q = self._binop("/", other, reverse=True)
        return q.floor() if is_float_type(self.dtype) else q

    def __mod__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("%", other)

    def __rmod__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("%", other, reverse=True)

    def __and__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("&", other)

    def __rand__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("&", other, reverse=True)

    def __or__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("|", other)

    def __ror__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("|", other, reverse=True)

    def __xor__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("^", other)

    def __rxor__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("^", other, reverse=True)

    def __lshift__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("<<", other)

    def __rlshift__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop("<<", other, reverse=True)

    def __rshift__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop(">>", other)

    def __rrshift__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._binop(">>", other, reverse=True)

    # ------------------------------------------------------------------
    # Unary operators
    # ------------------------------------------------------------------

    def __neg__(self) -> Val:
        return Val(UnaryOp("neg", self._expr, self.dtype))

    def __pos__(self) -> Val:
        return self

    def __invert__(self) -> Val:
        return Val(UnaryOp("bit_not", self._expr, self.dtype))

    def __abs__(self) -> Val:
        return self.abs()

    # ------------------------------------------------------------------
    # Comparisons & boolean logic
    # ------------------------------------------------------------------

    def _cmp(self, op: str, other: Val | Expr | ScalarLiteral) -> Val:
        return Val(BinaryOp(op, self._expr, as_expr(other, self.dtype), "bool"))

    def __lt__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._cmp("<", other)

    def __le__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._cmp("<=", other)

    def __gt__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._cmp(">", other)

    def __ge__(self, other: Val | Expr | ScalarLiteral) -> Val:
        if not _is_val_like(other):
            return NotImplemented
        return self._cmp(">=", other)

    def eq(self, other: Val | Expr | ScalarLiteral) -> Val:
        """IR equality comparison ``self == other`` returning a ``bool`` :class:`Val`."""
        return self._cmp("==", other)

    def ne(self, other: Val | Expr | ScalarLiteral) -> Val:
        """IR inequality comparison ``self != other`` returning a ``bool`` :class:`Val`."""
        return self._cmp("!=", other)

    def and_(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Logical conjunction ``self && other`` returning a ``bool`` :class:`Val`."""
        return Val(BinaryOp("&&", self._expr, as_expr(other, "bool"), "bool"))

    def or_(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Logical disjunction ``self || other`` returning a ``bool`` :class:`Val`."""
        return Val(BinaryOp("||", self._expr, as_expr(other, "bool"), "bool"))

    def not_(self) -> Val:
        """Logical negation ``!self`` returning a ``bool`` :class:`Val`."""
        return Val(UnaryOp("not", self._expr, "bool"))

    # ------------------------------------------------------------------
    # Cast, FMA, select, math, and pointer helpers
    # ------------------------------------------------------------------

    def cast(self, dtype: ScalarType, *, rounding: RoundingMode = "default") -> Val:
        """Explicit scalar type conversion ``CastOp(self, dtype)``."""
        return Val(CastOp(self._expr, dtype, rounding=rounding))

    def bitcast(self, dtype: ScalarType) -> Val:
        """Bit-preserving scalar reinterpretation ``BitCastOp(self, dtype)``."""
        return Val(BitCastOp(self._expr, dtype))

    def fma(
        self,
        b: Val | Expr | ScalarLiteral,
        c: Val | Expr | ScalarLiteral,
        *,
        rounding: RoundingMode = "default",
    ) -> Val:
        """Explicit fused multiply-add ``self * b + c``."""
        return Val(
            FmaOp(
                self._expr,
                as_expr(b, self.dtype),
                as_expr(c, self.dtype),
                self.dtype,
                rounding=rounding,
            )
        )

    def select(
        self,
        true_v: Val | Expr | ScalarLiteral,
        false_v: Val | Expr | ScalarLiteral,
    ) -> Val:
        """Ternary conditional selection ``self ? true_v : false_v``.

        Infers the result dtype from ``true_v`` (or ``false_v`` when ``true_v``
        is a plain Python literal) so expressions like ``cond.select(x, 0.0)``
        and ``cond.select(0.0, x)`` preserve ``x.dtype``.
        """
        if isinstance(true_v, (Val, *_EXPR_TYPES)):
            res_dt = true_v.dtype
        elif isinstance(false_v, (Val, *_EXPR_TYPES)):
            res_dt = false_v.dtype
        else:
            res_dt = as_expr(true_v).dtype
        return Val(
            SelectOp(
                self._expr,
                as_expr(true_v, res_dt),
                as_expr(false_v, res_dt),
                res_dt,
            )
        )

    def abs(self) -> Val:
        """Absolute value ``UnaryOp('abs', self)``."""
        return Val(UnaryOp("abs", self._expr, self.dtype))

    def math(
        self,
        fn: str,
        *args: Val | Expr | ScalarLiteral,
        dtype: ScalarType | None = None,
    ) -> Val:
        """Invoke a portable ``low_ir.MathCall`` with ``self`` as the first argument."""
        out_dt = self.dtype if dtype is None else dtype
        call_args = (self._expr, *(as_expr(a, self.dtype) for a in args))
        return Val(MathCall(fn, call_args, out_dt))

    def sqrt(self) -> Val:
        """Square root ``MathCall('sqrt', (self,))``."""
        return Val(MathCall("sqrt", (self._expr,), self.dtype))

    def rsqrt(self) -> Val:
        """Reciprocal square root ``MathCall('rsqrt', (self,))``."""
        return Val(MathCall("rsqrt", (self._expr,), self.dtype))

    def exp(self) -> Val:
        """Exponential ``MathCall('exp', (self,))``."""
        return Val(MathCall("exp", (self._expr,), self.dtype))

    def expm1(self) -> Val:
        """``exp(self) - 1`` via ``MathCall('expm1', (self,))``."""
        return Val(MathCall("expm1", (self._expr,), self.dtype))

    def log(self) -> Val:
        """Natural logarithm ``MathCall('log', (self,))``."""
        return Val(MathCall("log", (self._expr,), self.dtype))

    def log1p(self) -> Val:
        """``log(1 + self)`` via ``MathCall('log1p', (self,))``."""
        return Val(MathCall("log1p", (self._expr,), self.dtype))

    def sin(self) -> Val:
        """Sine ``MathCall('sin', (self,))``."""
        return Val(MathCall("sin", (self._expr,), self.dtype))

    def cos(self) -> Val:
        """Cosine ``MathCall('cos', (self,))``."""
        return Val(MathCall("cos", (self._expr,), self.dtype))

    def asin(self) -> Val:
        """Arcsine ``MathCall('asin', (self,))``."""
        return Val(MathCall("asin", (self._expr,), self.dtype))

    def acos(self) -> Val:
        """Arccosine ``MathCall('acos', (self,))``."""
        return Val(MathCall("acos", (self._expr,), self.dtype))

    def tanh(self) -> Val:
        """Hyperbolic tangent ``MathCall('tanh', (self,))``."""
        return Val(MathCall("tanh", (self._expr,), self.dtype))

    def floor(self) -> Val:
        """Floor ``MathCall('floor', (self,))``."""
        return Val(MathCall("floor", (self._expr,), self.dtype))

    def ceil(self) -> Val:
        """Ceiling ``MathCall('ceil', (self,))``."""
        return Val(MathCall("ceil", (self._expr,), self.dtype))

    def round(self) -> Val:
        """Round-to-nearest integer ``MathCall('round', (self,))``."""
        return Val(MathCall("round", (self._expr,), self.dtype))

    def erf(self) -> Val:
        """Error function ``MathCall('erf', (self,))``."""
        return Val(MathCall("erf", (self._expr,), self.dtype))

    def erfc(self) -> Val:
        """Complementary error function ``MathCall('erfc', (self,))``."""
        return Val(MathCall("erfc", (self._expr,), self.dtype))

    def min(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Elementwise minimum ``MathCall('min', (self, other))``."""
        return Val(
            MathCall("min", (self._expr, as_expr(other, self.dtype)), self.dtype)
        )

    def max(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Elementwise maximum ``MathCall('max', (self, other))``."""
        return Val(
            MathCall("max", (self._expr, as_expr(other, self.dtype)), self.dtype)
        )

    def pow(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Power ``MathCall('pow', (self, other))``."""
        return Val(
            MathCall("pow", (self._expr, as_expr(other, self.dtype)), self.dtype)
        )

    def atan2(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Two-argument arctangent ``MathCall('atan2', (self, other))``."""
        return Val(
            MathCall("atan2", (self._expr, as_expr(other, self.dtype)), self.dtype)
        )

    def copysign(self, other: Val | Expr | ScalarLiteral) -> Val:
        """Copy sign ``MathCall('copysign', (self, other))``."""
        return Val(
            MathCall("copysign", (self._expr, as_expr(other, self.dtype)), self.dtype)
        )

    def isfinite(self) -> Val:
        """Finiteness predicate ``MathCall('isfinite', (self,), 'bool')``."""
        return Val(MathCall("isfinite", (self._expr,), "bool"))

    def popc(self) -> Val:
        """Population count ``MathCall('popc', (self,), 'i32')``."""
        return Val(MathCall("popc", (self._expr,), "i32"))

    def clz(self) -> Val:
        """Count leading zeros ``MathCall('clz', (self,), 'i32')``."""
        return Val(MathCall("clz", (self._expr,), "i32"))

    def ffs(self) -> Val:
        """Find first set bit (1-based) ``MathCall('ffs', (self,), 'i32')``."""
        return Val(MathCall("ffs", (self._expr,), "i32"))

    def is_null(self) -> Val:
        """Null-pointer check ``IsNull(name)`` when wrapping a buffer-name :class:`Var`."""
        if not isinstance(self._expr, Var):
            raise TypeError(
                "Val.is_null() is only valid on a Var referencing a buffer parameter; "
                "use BufRef.is_null() for buffer handles"
            )
        return Val(IsNull(self._expr.name))


class BufRef:
    """Typed buffer handle for a :class:`BufferParam` or :class:`SharedBuffer`.

    When created via :meth:`KernelBuilder.buf` or :meth:`KernelBuilder.shared`,
    indexed assignment (``buf[idx] = val``) and atomic methods emit statements
    directly into the active block of the owning :class:`KernelBuilder`.
    """

    __slots__ = (
        "_builder",
        "dtype",
        "memspace",
        "name",
        "readonly",
        "readonly_cache",
    )

    def __init__(
        self,
        name: str,
        dtype: ScalarType,
        *,
        memspace: MemSpace = "global",
        readonly: bool = False,
        readonly_cache: bool = False,
        builder: KernelBuilder | None = None,
    ) -> None:
        self.name = name
        self.dtype = dtype
        self.memspace = memspace
        self.readonly = readonly
        self.readonly_cache = readonly_cache
        self._builder = builder

    def __repr__(self) -> str:
        return (
            f"BufRef({self.name!r}, {self.dtype!r}, "
            f"memspace={self.memspace!r}, readonly={self.readonly!r})"
        )

    def _require_builder(self, action: str) -> KernelBuilder:
        if self._builder is None:
            raise RuntimeError(
                f"BufRef({self.name!r}) is not bound to a KernelBuilder; "
                f"cannot perform {action} without an active KernelBuilder"
            )
        return self._builder

    def load(
        self,
        idx: Val | Expr | ScalarLiteral,
        *,
        readonly_cache: bool | None = None,
    ) -> Val:
        """Return ``Val(Load(name, idx, dtype, ...))`` with optional cache hint override."""
        use_cache = self.readonly_cache if readonly_cache is None else readonly_cache
        return Val(
            Load(
                self.name,
                as_expr(idx, "i32"),
                self.dtype,
                readonly_cache=use_cache,
                memspace=self.memspace,
            )
        )

    def vload(
        self,
        idx: Val | Expr | ScalarLiteral,
        lanes: int = 4,
        *,
        readonly_cache: bool | None = None,
    ) -> Val:
        """Return ``Val(VectorLoad(name, idx, dtype, lanes=lanes, ...))``."""
        use_cache = self.readonly_cache if readonly_cache is None else readonly_cache
        return Val(
            VectorLoad(
                self.name,
                as_expr(idx, "i32"),
                self.dtype,
                lanes=lanes,
                readonly_cache=use_cache,
                memspace=self.memspace,
            )
        )

    def __getitem__(self, idx: Val | Expr | ScalarLiteral) -> Val:
        return self.load(idx)

    def __setitem__(
        self,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
    ) -> None:
        self._require_builder("store").store(self, idx, val)

    def store(
        self,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
    ) -> None:
        """Emit a scalar :class:`Store` into the owning :class:`KernelBuilder`."""
        self._require_builder("store").store(self, idx, val)

    def atomic_add(
        self,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
    ) -> None:
        """Emit an :class:`AtomicAdd` into the owning :class:`KernelBuilder`."""
        self._require_builder("atomic_add").atomic_add(self, idx, val)

    @typing.overload
    def atomic_op(
        self,
        op: AtomicOpKind,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        dst: None = None,
        compare: Val | Expr | ScalarLiteral | None = None,
    ) -> None: ...

    @typing.overload
    def atomic_op(
        self,
        op: AtomicOpKind,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        dst: Val | Var | str,
        compare: Val | Expr | ScalarLiteral | None = None,
    ) -> Val: ...

    def atomic_op(
        self,
        op: AtomicOpKind,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        dst: Val | Var | str | None = None,
        compare: Val | Expr | ScalarLiteral | None = None,
    ) -> Val | None:
        """Emit a general :class:`AtomicOp` into the owning :class:`KernelBuilder`.

        When ``dst`` is provided as a variable name not yet declared in the
        current scope, a mutable :class:`DeclVar` is automatically emitted
        before the atomic instruction and returned as a :class:`Val`.
        """
        builder = self._require_builder("atomic_op")
        if dst is None:
            builder.atomic_op(op, self, idx, val, dst=None, compare=compare)
            return None
        return builder.atomic_op(op, self, idx, val, dst=dst, compare=compare)

    def is_null(self) -> Val:
        """Return ``Val(IsNull(self.name))`` testing whether this buffer is null."""
        return Val(IsNull(self.name))


class IfBranch:
    """Handle yielded by :meth:`KernelBuilder.if_` for attaching ``elif_`` / ``else_``."""

    __slots__ = (
        "_builder",
        "_closed",
        "_cond",
        "_expected_parent_len",
        "_has_else",
        "_on_update",
        "_parent_stmts",
        "_then_body",
        "_uniform",
    )

    def __init__(
        self,
        builder: KernelBuilder,
        cond: Expr,
        then_body: tuple[Stmt, ...],
        uniform: bool,
        parent_stmts: list[Stmt],
        on_update: typing.Callable[[IfStmt], None],
    ) -> None:
        self._builder = builder
        self._cond = cond
        self._then_body = then_body
        self._uniform = uniform
        self._parent_stmts = parent_stmts
        self._on_update = on_update
        self._expected_parent_len: int | None = None
        self._closed = False
        self._has_else = False

    def _finalize_then(self, then_body: tuple[Stmt, ...], expected_len: int) -> None:
        self._then_body = then_body
        self._expected_parent_len = expected_len
        self._closed = True

    def _set_else(self, else_body: tuple[Stmt, ...]) -> None:
        self._on_update(
            IfStmt(
                cond=self._cond,
                then_body=self._then_body,
                else_body=else_body,
                uniform=self._uniform,
            )
        )

    def _validate_else_attach(self, kind: str) -> None:
        if not self._closed:
            raise RuntimeError(
                f"cannot call {kind}() while still inside the corresponding if/elif block"
            )
        if self._has_else:
            raise RuntimeError(
                f"cannot attach {kind}() more than once to the same if/elif branch"
            )
        if (
            self._builder._current_stmts() is not self._parent_stmts
            or len(self._parent_stmts) != self._expected_parent_len
        ):
            raise RuntimeError(
                f"{kind}() must immediately follow its matching if/elif block in the same scope"
            )

    @contextlib.contextmanager
    def else_(self) -> typing.Generator[None, None, None]:
        """Attach an ``else`` body to the preceding ``if_`` / ``elif_`` block."""
        self._validate_else_attach("else_")
        self._has_else = True
        self._builder._push_block()
        try:
            yield
        except BaseException:
            self._builder._pop_block()
            self._has_else = False
            raise
        else:
            else_stmts = self._builder._pop_block()
            self._set_else(tuple(else_stmts))

    @contextlib.contextmanager
    def elif_(
        self,
        cond: Val | Expr | ScalarLiteral,
        *,
        uniform: bool = False,
    ) -> typing.Generator[IfBranch, None, None]:
        """Attach a chained ``else if`` branch and yield a handle for further chaining."""
        self._validate_else_attach("elif_")
        self._has_else = True
        cond_e = as_expr(cond, "bool")
        self._builder._push_block()
        inner_branch = IfBranch(
            builder=self._builder,
            cond=cond_e,
            then_body=(),
            uniform=uniform,
            parent_stmts=self._parent_stmts,
            on_update=lambda updated: self._set_else((updated,)),
        )
        try:
            yield inner_branch
        except BaseException:
            self._builder._pop_block()
            self._has_else = False
            raise
        else:
            then_stmts = self._builder._pop_block()
            then_tuple = tuple(then_stmts)
            inner_stmt = IfStmt(
                cond=cond_e,
                then_body=then_tuple,
                else_body=(),
                uniform=uniform,
            )
            self._set_else((inner_stmt,))
            assert self._expected_parent_len is not None
            inner_branch._finalize_then(then_tuple, self._expected_parent_len)


class KernelBuilder:
    """Structured builder for constructing verified ``low_ir.KernelFunc`` kernels."""

    def __init__(
        self,
        name: str,
        *,
        launch_bounds: tuple[int, ...] | None = None,
        workgroup_size: tuple[int, int, int] = (256, 1, 1),
        grid_axis_param: str | None = None,
        grid_dims: tuple[
            Val | Expr | ScalarLiteral,
            Val | Expr | ScalarLiteral,
            Val | Expr | ScalarLiteral,
        ]
        | None = None,
        doc: str = "",
    ) -> None:
        self.name = name
        self.launch_bounds = launch_bounds
        self.workgroup_size = workgroup_size
        self.grid_axis_param = grid_axis_param
        self._grid_dims: tuple[Expr, Expr, Expr] | None = (
            None
            if grid_dims is None
            else (
                as_expr(grid_dims[0], "i32"),
                as_expr(grid_dims[1], "i32"),
                as_expr(grid_dims[2], "i32"),
            )
        )
        self.doc = doc
        self._params: list[KernelParam] = []
        self._shared_buffers: list[SharedBuffer] = []
        self._buffers: dict[str, BufRef] = {}
        self._stmt_stack: list[list[Stmt]] = [[]]
        # Scope stack maps variable name -> (dtype, is_mutable) for type coercion
        # and auto-declaration of subgroup/atomic destination variables.
        self._scope_stack: list[dict[str, tuple[ScalarType, bool]]] = [{}]
        self._used_names: set[str] = set()
        self._tmp_counter = 0

    def set_grid_dims(
        self,
        gx: Val | Expr | ScalarLiteral,
        gy: Val | Expr | ScalarLiteral = 1,
        gz: Val | Expr | ScalarLiteral = 1,
    ) -> None:
        """Set explicit 3D grid launch dimensions (may reference scalar params)."""
        self._grid_dims = (
            as_expr(gx, "i32"),
            as_expr(gy, "i32"),
            as_expr(gz, "i32"),
        )

    # ------------------------------------------------------------------
    # Internal block / scope management
    # ------------------------------------------------------------------

    def _current_stmts(self) -> list[Stmt]:
        return self._stmt_stack[-1]

    def _push_block(
        self,
        extra_vars: dict[str, tuple[ScalarType, bool]] | None = None,
    ) -> None:
        self._stmt_stack.append([])
        child_scope = dict(self._scope_stack[-1])
        if extra_vars:
            child_scope.update(extra_vars)
        self._scope_stack.append(child_scope)

    def _pop_block(self) -> list[Stmt]:
        self._scope_stack.pop()
        return self._stmt_stack.pop()

    def _fresh_name(self, prefix: str) -> str:
        while True:
            candidate = f"{prefix}_{self._tmp_counter}"
            self._tmp_counter += 1
            if candidate not in self._used_names:
                self._used_names.add(candidate)
                return candidate

    def _resolve_buf(
        self,
        buf: BufRef | str,
        *,
        dtype: ScalarType | None = None,
        memspace: MemSpace | None = None,
    ) -> tuple[str, ScalarType | None, MemSpace]:
        if isinstance(buf, BufRef):
            return (
                buf.name,
                dtype if dtype is not None else buf.dtype,
                memspace if memspace is not None else buf.memspace,
            )
        ref = self._buffers.get(buf)
        if ref is not None:
            return (
                buf,
                dtype if dtype is not None else ref.dtype,
                memspace if memspace is not None else ref.memspace,
            )
        return (buf, dtype, memspace if memspace is not None else "global")

    def _ensure_mut_dst(
        self,
        dst: Val | Var | str | None,
        dtype: ScalarType,
        *,
        prefix: str,
    ) -> tuple[str, Val]:
        """Resolve or auto-declare a mutable ``DeclVar`` destination."""
        if dst is None:
            name = self._fresh_name(prefix)
            self._current_stmts().append(DeclVar(name, dtype, _zero_const(dtype)))
            self._scope_stack[-1][name] = (dtype, True)
            return name, Val(Var(name, dtype))
        if isinstance(dst, Val):
            if not isinstance(dst.expr, Var):
                raise TypeError(
                    f"destination must be a variable, got {type(dst.expr).__name__!r}"
                )
            return dst.expr.name, dst
        if isinstance(dst, Var):
            return dst.name, Val(dst)
        if isinstance(dst, str):
            self._used_names.add(dst)
            if dst not in self._scope_stack[-1]:
                self._current_stmts().append(DeclVar(dst, dtype, _zero_const(dtype)))
                self._scope_stack[-1][dst] = (dtype, True)
            return dst, Val(Var(dst, dtype))
        raise TypeError(f"invalid destination type: {type(dst).__name__!r}")

    def _ensure_src_var(
        self,
        src: Val | Expr | ScalarLiteral | str,
        dtype: ScalarType | None,
        *,
        default_dtype: ScalarType,
        prefix: str,
    ) -> tuple[str, ScalarType]:
        """Resolve a variable name for subgroup ops requiring a named ``src``."""
        if isinstance(src, str):
            entry = self._scope_stack[-1].get(src)
            dt = (
                dtype
                if dtype is not None
                else (entry[0] if entry is not None else default_dtype)
            )
            return src, dt
        if isinstance(src, Var):
            return src.name, (dtype if dtype is not None else src.dtype)
        if isinstance(src, Val) and isinstance(src.expr, Var):
            return src.expr.name, (dtype if dtype is not None else src.dtype)
        expr = as_expr(src, dtype)
        dt = dtype if dtype is not None else expr.dtype
        tmp_name = self._fresh_name(prefix)
        self._current_stmts().append(Let(tmp_name, dt, expr))
        self._scope_stack[-1][tmp_name] = (dt, False)
        return tmp_name, dt

    # ------------------------------------------------------------------
    # Parameter, shared-memory, and constant declarations
    # ------------------------------------------------------------------

    def buf(
        self,
        name: str,
        dtype: ScalarType,
        readonly: bool = True,
        *,
        restrict: bool = True,
        memspace: MemSpace = "global",
        alignment: int = 16,
        readonly_cache: bool = False,
    ) -> BufRef:
        """Declare a :class:`BufferParam` and return a bound :class:`BufRef`."""
        self._params.append(
            BufferParam(
                name=name,
                dtype=dtype,
                readonly=readonly,
                restrict=restrict,
                memspace=memspace,
                alignment=alignment,
            )
        )
        ref = BufRef(
            name=name,
            dtype=dtype,
            memspace=memspace,
            readonly=readonly,
            readonly_cache=readonly_cache,
            builder=self,
        )
        self._buffers[name] = ref
        self._used_names.add(name)
        return ref

    def param(self, name: str, dtype: ScalarType = "i64") -> Val:
        """Declare a by-value :class:`ScalarParam` and return its :class:`Val`."""
        self._params.append(ScalarParam(name=name, dtype=dtype))
        self._scope_stack[0][name] = (dtype, False)
        if len(self._scope_stack) > 1:
            for scope in self._scope_stack[1:]:
                scope.setdefault(name, (dtype, False))
        self._used_names.add(name)
        return Val(Var(name, dtype))

    def shared(
        self,
        name: str,
        dtype: ScalarType,
        num_elems: int = 0,
        *,
        align: int = 16,
        dynamic: bool = False,
    ) -> BufRef:
        """Declare a workgroup :class:`SharedBuffer` and return a bound :class:`BufRef`."""
        self._shared_buffers.append(
            SharedBuffer(
                name=name,
                dtype=dtype,
                num_elems=num_elems,
                align=align,
                dynamic=dynamic,
            )
        )
        ref = BufRef(
            name=name,
            dtype=dtype,
            memspace="shared",
            readonly=False,
            readonly_cache=False,
            builder=self,
        )
        self._buffers[name] = ref
        self._used_names.add(name)
        return ref

    def const(self, value: ScalarLiteral, dtype: ScalarType) -> Val:
        """Return a typed constant :class:`Val`."""
        return Val(as_expr(value, dtype))

    # ------------------------------------------------------------------
    # SSA / mutable variable bindings & assignments
    # ------------------------------------------------------------------

    def let(
        self,
        name: str,
        val: Val | Expr | ScalarLiteral,
        *,
        dtype: ScalarType | None = None,
    ) -> Val:
        """Emit an immutable SSA :class:`Let` binding and return its :class:`Val`."""
        expr = as_expr(val, dtype)
        dt = dtype if dtype is not None else expr.dtype
        self._current_stmts().append(Let(name, dt, expr))
        self._scope_stack[-1][name] = (dt, False)
        self._used_names.add(name)
        return Val(Var(name, dt))

    @typing.overload
    def var(
        self,
        name: str,
        init_val_or_dtype: ScalarType,
        init: Val | Expr | ScalarLiteral | None = None,
    ) -> Val: ...

    @typing.overload
    def var(
        self,
        name: str,
        init_val_or_dtype: Val | Expr | ScalarLiteral,
        init: None = None,
    ) -> Val: ...

    def var(
        self,
        name: str,
        init_val_or_dtype: ScalarType | Val | Expr | ScalarLiteral,
        init: Val | Expr | ScalarLiteral | None = None,
    ) -> Val:
        """Emit a mutable :class:`DeclVar` and return its :class:`Val`.

        Supports both explicit-dtype form (``b.var("acc", "f32", 0.0)`` or
        ``b.var("tmp", "i32")``) and value-inferred form (``b.var("acc", x)``
        or ``b.var("count", 0)``).
        """
        if isinstance(init_val_or_dtype, str):
            if init_val_or_dtype not in _SCALAR_TYPES:
                raise ValueError(f"unsupported scalar dtype: {init_val_or_dtype!r}")
            dt = typing.cast("ScalarType", init_val_or_dtype)
            init_expr = None if init is None else as_expr(init, dt)
        else:
            if init is not None:
                raise TypeError(
                    "init cannot be specified when init_val_or_dtype is already a value"
                )
            init_expr = as_expr(init_val_or_dtype)
            dt = init_expr.dtype
        self._current_stmts().append(DeclVar(name, dt, init_expr))
        self._scope_stack[-1][name] = (dt, True)
        self._used_names.add(name)
        return Val(Var(name, dt))

    def assign(
        self,
        var: Val | Var | str,
        val: Val | Expr | ScalarLiteral,
        op: AssignOp = "=",
    ) -> None:
        """Emit an :class:`Assign` statement updating a declared mutable variable."""
        if isinstance(var, Val):
            if not isinstance(var.expr, Var):
                raise TypeError(
                    f"assign target must be a variable, got {type(var.expr).__name__!r}"
                )
            var_name = var.expr.name
            var_dtype: ScalarType | None = var.dtype
        elif isinstance(var, Var):
            var_name = var.name
            var_dtype = var.dtype
        elif isinstance(var, str):
            var_name = var
            entry = self._scope_stack[-1].get(var_name)
            var_dtype = None if entry is None else entry[0]
        else:
            raise TypeError(f"invalid assign target type: {type(var).__name__!r}")
        self._current_stmts().append(Assign(var_name, as_expr(val, var_dtype), op))

    # ------------------------------------------------------------------
    # Memory & atomic operations
    # ------------------------------------------------------------------

    def store(
        self,
        buf: BufRef | str,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        memspace: MemSpace | None = None,
    ) -> None:
        """Emit a scalar :class:`Store` statement ``buf[idx] = val``."""
        buf_name, buf_dt, resolved_ms = self._resolve_buf(buf, memspace=memspace)
        self._current_stmts().append(
            Store(
                buf_name,
                as_expr(idx, "i32"),
                as_expr(val, buf_dt),
                memspace=resolved_ms,
            )
        )

    def atomic_add(
        self,
        buf: BufRef | str,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        memspace: MemSpace | None = None,
    ) -> None:
        """Emit an :class:`AtomicAdd` statement ``atomicAdd(&buf[idx], val)``."""
        buf_name, buf_dt, resolved_ms = self._resolve_buf(buf, memspace=memspace)
        self._current_stmts().append(
            AtomicAdd(
                buf_name,
                as_expr(idx, "i32"),
                as_expr(val, buf_dt),
                memspace=resolved_ms,
            )
        )

    @typing.overload
    def atomic_op(
        self,
        op: AtomicOpKind,
        buf: BufRef | str,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        dst: None = None,
        dtype: ScalarType | None = None,
        memspace: MemSpace | None = None,
        compare: Val | Expr | ScalarLiteral | None = None,
    ) -> None: ...

    @typing.overload
    def atomic_op(
        self,
        op: AtomicOpKind,
        buf: BufRef | str,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        dst: Val | Var | str,
        dtype: ScalarType | None = None,
        memspace: MemSpace | None = None,
        compare: Val | Expr | ScalarLiteral | None = None,
    ) -> Val: ...

    def atomic_op(
        self,
        op: AtomicOpKind,
        buf: BufRef | str,
        idx: Val | Expr | ScalarLiteral,
        val: Val | Expr | ScalarLiteral,
        *,
        dst: Val | Var | str | None = None,
        dtype: ScalarType | None = None,
        memspace: MemSpace | None = None,
        compare: Val | Expr | ScalarLiteral | None = None,
    ) -> Val | None:
        """Emit a general :class:`AtomicOp` (``add``, ``or``, ``and``, ``max``, ``min``, ``exch``, ``cas``)."""
        buf_name, buf_dt, resolved_ms = self._resolve_buf(
            buf, dtype=dtype, memspace=memspace
        )
        val_expr = as_expr(val, buf_dt)
        resolved_dt: ScalarType = buf_dt if buf_dt is not None else val_expr.dtype
        cmp_expr = None if compare is None else as_expr(compare, resolved_dt)
        dst_name: str | None = None
        dst_val: Val | None = None
        if dst is not None:
            dst_name, dst_val = self._ensure_mut_dst(dst, resolved_dt, prefix="_atomic")
        self._current_stmts().append(
            AtomicOp(
                op=op,
                buf=buf_name,
                index=as_expr(idx, "i32"),
                value=val_expr,
                dst=dst_name,
                dtype=resolved_dt,
                memspace=resolved_ms,
                compare=cmp_expr,
            )
        )
        return dst_val

    def async_copy(
        self,
        dst_shared: BufRef | str,
        dst_idx: Val | Expr | ScalarLiteral,
        src_global: BufRef | str,
        src_idx: Val | Expr | ScalarLiteral,
        num_bytes: int,
    ) -> None:
        """Emit an :class:`AsyncCopy` transfer from global to shared memory."""
        dst_name = dst_shared.name if isinstance(dst_shared, BufRef) else dst_shared
        src_name = src_global.name if isinstance(src_global, BufRef) else src_global
        self._current_stmts().append(
            AsyncCopy(
                dst_shared=dst_name,
                dst_index=as_expr(dst_idx, "i32"),
                src_global=src_name,
                src_index=as_expr(src_idx, "i32"),
                num_bytes=num_bytes,
            )
        )

    # ------------------------------------------------------------------
    # Hardware execution-index intrinsics
    # ------------------------------------------------------------------

    def intrinsic(
        self,
        kind: IntrinsicKind,
        axis: int = 0,
        dtype: ScalarType = "i32",
    ) -> Val:
        """Return ``Val(IntrinsicIdx(kind, axis, dtype))``."""
        return Val(IntrinsicIdx(kind, axis, dtype))

    def gid(self, axis: int = 0, dtype: ScalarType = "i32") -> Val:
        """Global thread index ``global_id`` along ``axis``."""
        return Val(IntrinsicIdx("global_id", axis, dtype))

    def bid(self, axis: int = 0, dtype: ScalarType = "i32") -> Val:
        """Block / workgroup index ``block_id`` along ``axis``."""
        return Val(IntrinsicIdx("block_id", axis, dtype))

    def tid(self, axis: int = 0, dtype: ScalarType = "i32") -> Val:
        """Local thread index ``thread_id`` along ``axis``."""
        return Val(IntrinsicIdx("thread_id", axis, dtype))

    def bdim(self, axis: int = 0, dtype: ScalarType = "i32") -> Val:
        """Block / workgroup extent ``block_dim`` along ``axis``."""
        return Val(IntrinsicIdx("block_dim", axis, dtype))

    def gdim(self, axis: int = 0, dtype: ScalarType = "i32") -> Val:
        """Grid extent ``grid_dim`` along ``axis``."""
        return Val(IntrinsicIdx("grid_dim", axis, dtype))

    def lane_id(self, dtype: ScalarType = "i32") -> Val:
        """Subgroup lane index ``lane_id``."""
        return Val(IntrinsicIdx("lane_id", 0, dtype))

    def warp_id(self, dtype: ScalarType = "i32") -> Val:
        """Subgroup / warp index ``warp_id`` within the block."""
        return Val(IntrinsicIdx("warp_id", 0, dtype))

    # ------------------------------------------------------------------
    # Structured control flow
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def if_(
        self,
        cond: Val | Expr | ScalarLiteral,
        *,
        uniform: bool = False,
    ) -> typing.Generator[IfBranch, None, None]:
        """Structured ``if`` context manager yielding an :class:`IfBranch` handle.

        Example::

            with b.if_(x > 0.0) as br:
                out[i] = x
            with br.else_():
                out[i] = 0.0
        """
        cond_e = as_expr(cond, "bool")
        parent_stmts = self._current_stmts()
        stmt_idx: list[int] = []

        def _update(updated: IfStmt) -> None:
            parent_stmts[stmt_idx[0]] = updated

        branch = IfBranch(
            builder=self,
            cond=cond_e,
            then_body=(),
            uniform=uniform,
            parent_stmts=parent_stmts,
            on_update=_update,
        )
        self._push_block()
        try:
            yield branch
        except BaseException:
            self._pop_block()
            raise
        else:
            then_stmts = self._pop_block()
            then_tuple = tuple(then_stmts)
            stmt_idx.append(len(parent_stmts))
            parent_stmts.append(
                IfStmt(
                    cond=cond_e,
                    then_body=then_tuple,
                    else_body=(),
                    uniform=uniform,
                )
            )
            branch._finalize_then(then_tuple, len(parent_stmts))

    def if_else(
        self,
        cond: Val | Expr | ScalarLiteral,
        then_fn: typing.Callable[[], typing.Any],
        else_fn: typing.Callable[[], typing.Any] | None = None,
        *,
        uniform: bool = False,
    ) -> None:
        """Functional form of structured ``if`` / ``else``."""
        with self.if_(cond, uniform=uniform) as br:
            then_fn()
        if else_fn is not None:
            with br.else_():
                else_fn()

    @contextlib.contextmanager
    def for_(
        self,
        var: str,
        start: Val | Expr | ScalarLiteral,
        stop: Val | Expr | ScalarLiteral,
        step: Val | Expr | ScalarLiteral = 1,
        *,
        dtype: ScalarType = "i32",
        parallel: ParallelKind = "serial",
        unroll: int | bool | None = None,
    ) -> typing.Generator[Val, None, None]:
        """Structured counted loop ``for (var = start; var < stop; var += step)``."""
        start_e = as_expr(start, dtype)
        stop_e = as_expr(stop, dtype)
        step_e = as_expr(step, dtype)
        self._used_names.add(var)
        self._push_block({var: (dtype, False)})
        try:
            yield Val(Var(var, dtype))
        except BaseException:
            self._pop_block()
            raise
        else:
            body = self._pop_block()
            self._current_stmts().append(
                ForLoop(
                    var=var,
                    start=start_e,
                    stop=stop_e,
                    body=tuple(body),
                    step=step_e,
                    var_dtype=dtype,
                    parallel=parallel,
                    unroll=unroll,
                )
            )

    @contextlib.contextmanager
    def while_(
        self,
        cond: Val | Expr | ScalarLiteral,
        *,
        uniform: bool = False,
    ) -> typing.Generator[None, None, None]:
        """Structured ``while (cond)`` loop."""
        cond_e = as_expr(cond, "bool")
        self._push_block()
        try:
            yield
        except BaseException:
            self._pop_block()
            raise
        else:
            body = self._pop_block()
            self._current_stmts().append(
                WhileLoop(cond=cond_e, body=tuple(body), uniform=uniform)
            )

    def break_(self) -> None:
        """Emit a structured :class:`BreakStmt`."""
        self._current_stmts().append(BreakStmt())

    def return_(self) -> None:
        """Emit a structured early-exit :class:`ReturnStmt`."""
        self._current_stmts().append(ReturnStmt())

    def barrier(
        self,
        kind: BarrierKind = "block_sync",
        *,
        wait_groups: int = 0,
    ) -> None:
        """Emit a synchronization or async-copy pipeline :class:`Barrier`."""
        self._current_stmts().append(Barrier(kind=kind, wait_groups=wait_groups))

    # ------------------------------------------------------------------
    # Subgroup / warp primitives
    # ------------------------------------------------------------------

    def warp_reduce(
        self,
        op: WarpReduceOp,
        src: Val | Expr | ScalarLiteral | str,
        dst: Val | Var | str | None = None,
        *,
        width: int = 32,
        dtype: ScalarType | None = None,
    ) -> Val:
        """Emit a :class:`WarpReduce` and return the destination :class:`Val`."""
        src_name, resolved_dt = self._ensure_src_var(
            src, dtype, default_dtype="f32", prefix="_wred_src"
        )
        dst_name, dst_val = self._ensure_mut_dst(dst, resolved_dt, prefix="_wred")
        self._current_stmts().append(
            WarpReduce(
                op=op,
                src=src_name,
                dst=dst_name,
                width=width,
                dtype=resolved_dt,
            )
        )
        return dst_val

    def warp_ballot(
        self,
        pred: Val | Expr | ScalarLiteral,
        dst: Val | Var | str | None = None,
        *,
        width: int = 32,
    ) -> Val:
        """Emit a :class:`WarpBallot` returning the ``u32`` ballot bitmask :class:`Val`."""
        pred_e = as_expr(pred, "bool")
        dst_name, dst_val = self._ensure_mut_dst(dst, "u32", prefix="_wballot")
        self._current_stmts().append(WarpBallot(dst=dst_name, pred=pred_e, width=width))
        return dst_val

    def warp_shuffle(
        self,
        op: WarpShuffleOp,
        src: Val | Expr | ScalarLiteral,
        lane_or_mask: Val | Expr | ScalarLiteral,
        dst: Val | Var | str | None = None,
        *,
        width: int = 32,
        dtype: ScalarType | None = None,
    ) -> Val:
        """Emit a :class:`WarpShuffle` and return the destination :class:`Val`."""
        src_e = as_expr(src, dtype)
        resolved_dt = dtype if dtype is not None else src_e.dtype
        lane_e = as_expr(lane_or_mask, "i32")
        dst_name, dst_val = self._ensure_mut_dst(dst, resolved_dt, prefix="_wshfl")
        self._current_stmts().append(
            WarpShuffle(
                op=op,
                dst=dst_name,
                src=src_e,
                lane_or_mask=lane_e,
                width=width,
                dtype=resolved_dt,
            )
        )
        return dst_val

    def warp_vote(
        self,
        op: WarpVoteOp,
        pred: Val | Expr | ScalarLiteral,
        dst: Val | Var | str | None = None,
        *,
        width: int = 32,
    ) -> Val:
        """Emit a :class:`WarpVote` returning the ``bool`` vote result :class:`Val`."""
        pred_e = as_expr(pred, "bool")
        dst_name, dst_val = self._ensure_mut_dst(dst, "bool", prefix="_wvote")
        self._current_stmts().append(
            WarpVote(op=op, dst=dst_name, pred=pred_e, width=width)
        )
        return dst_val

    def warp_scan(
        self,
        op: WarpScanOp,
        src: Val | Expr | ScalarLiteral | str,
        dst: Val | Var | str | None = None,
        *,
        width: int = 32,
        dtype: ScalarType | None = None,
    ) -> Val:
        """Emit a :class:`WarpScan` and return the destination :class:`Val`."""
        src_name, resolved_dt = self._ensure_src_var(
            src, dtype, default_dtype="i32", prefix="_wscan_src"
        )
        dst_name, dst_val = self._ensure_mut_dst(dst, resolved_dt, prefix="_wscan")
        self._current_stmts().append(
            WarpScan(
                op=op,
                src=src_name,
                dst=dst_name,
                width=width,
                dtype=resolved_dt,
            )
        )
        return dst_val

    # ------------------------------------------------------------------
    # Annotations, escape hatches, and finalization
    # ------------------------------------------------------------------

    def comment(self, text: str) -> None:
        """Emit a non-semantic :class:`Comment`."""
        self._current_stmts().append(Comment(text))

    def raw(self, code: str, targets: tuple[str, ...] = ("cuda",)) -> None:
        """Emit an auditable target-specific :class:`RawStmt`."""
        self._current_stmts().append(RawStmt(code=code, targets=targets))

    def emit(self, stmt: Stmt) -> None:
        """Append any raw ``low_ir.Stmt`` directly to the active block."""
        self._current_stmts().append(stmt)

    def build(
        self,
        *,
        verify: bool = True,
        max_shared_bytes: int | None = None,
    ) -> KernelFunc:
        """Finalize and (by default) statically verify the constructed :class:`KernelFunc`."""
        if len(self._stmt_stack) != 1:
            raise RuntimeError(
                "cannot call build() while inside an open control-flow block"
            )
        kernel = KernelFunc(
            name=self.name,
            params=tuple(self._params),
            body=tuple(self._stmt_stack[0]),
            shared_buffers=tuple(self._shared_buffers),
            launch_bounds=self.launch_bounds,
            workgroup_size=self.workgroup_size,
            grid_axis_param=self.grid_axis_param,
            grid_dims=self._grid_dims,
            doc=self.doc,
        )
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_shared_bytes)
        return kernel


__all__ = [
    "AssignOp",
    "BufRef",
    "IfBranch",
    "KernelBuilder",
    "ScalarLiteral",
    "Val",
    "ValLike",
    "as_expr",
    "const",
]
