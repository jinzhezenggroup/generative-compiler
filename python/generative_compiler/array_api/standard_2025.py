"""Array API 2025.12 protocol, constants, dtype utilities, and extended operations.

Every operation lowers directly into immutable TensorIR primitives so that the
shared optimizer, composable higher-order AD, CPU reference interpreter, and
CUDA / CPU-WASM / WebGPU emitters work automatically without separate backends.
"""

from __future__ import annotations

import builtins
import math
import typing
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

from generative_compiler.tensor import ir as tensor_ir
from generative_compiler.tensor.types import TensorSpec

from . import namespace as _ns
from .array import SymbolicArray

__array_api_version__ = "2025.12"
_SUPPORTED_API_VERSIONS = frozenset(("2022.12", "2023.12", "2024.12", "2025.12"))

# Standard Array API constants & aliases
newaxis = None
pi = math.pi
e = math.e
inf = math.inf
nan = math.nan

# Standard dtype string aliases matching TensorIR dtype names
bool_dtype = "bool"
int64 = "int64"
float32 = "float32"
float64 = "float64"
complex64 = "complex64"
complex128 = "complex128"

_REAL_FLOAT_DTYPES = frozenset(("float32", "float64"))
_COMPLEX_FLOAT_DTYPES = frozenset(("complex64", "complex128"))
_NUMERIC_DTYPES = _REAL_FLOAT_DTYPES | _COMPLEX_FLOAT_DTYPES | frozenset(("int64",))
_ALL_DTYPES = _NUMERIC_DTYPES | frozenset(("bool",))

_DTYPE_KINDS: dict[str, frozenset[str]] = {
    "bool": frozenset(("bool",)),
    "signed integer": frozenset(("int64",)),
    "unsigned integer": frozenset(),
    "integral": frozenset(("int64",)),
    "real floating": _REAL_FLOAT_DTYPES,
    "complex floating": _COMPLEX_FLOAT_DTYPES,
    "numeric": _NUMERIC_DTYPES,
}

_PROMOTION_ORDER = (
    "bool",
    "int64",
    "float32",
    "float64",
    "complex64",
    "complex128",
)


@dataclass(frozen=True)
class FInfo:
    """IEEE-754 floating-point format limits returned by :func:`finfo`."""

    bits: int
    eps: float
    max: float
    min: float
    smallest_normal: float
    dtype: str


def finfo(type_: object, /) -> FInfo:
    """Return machine limits for ``float32``, ``float64``, ``complex64``, or ``complex128``."""
    dt = type_.dtype if isinstance(type_, SymbolicArray) else type_
    if dt in ("float32", "complex64"):
        return FInfo(
            bits=32,
            eps=1.1920928955078125e-07,
            max=3.4028234663852886e38,
            min=-3.4028234663852886e38,
            smallest_normal=1.1754943508222875e-38,
            dtype="float32",
        )
    if dt in ("float64", "complex128"):
        return FInfo(
            bits=64,
            eps=2.220446049250313e-16,
            max=1.7976931348623157e308,
            min=-1.7976931348623157e308,
            smallest_normal=2.2250738585072014e-308,
            dtype="float64",
        )
    raise ValueError(f"finfo requires a floating-point dtype, got {dt!r}")


def isdtype(dtype: object, kind: object, /) -> builtins.bool:
    """Return whether ``dtype`` matches one Array API 2025.12 dtype or kind tuple."""
    if not isinstance(dtype, str) or dtype not in _ALL_DTYPES:
        raise TypeError(f"unsupported dtype: {dtype!r}")
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for entry in kinds:
        if isinstance(entry, str) and entry in _DTYPE_KINDS:
            if dtype in _DTYPE_KINDS[entry]:
                return True
        elif entry in _ALL_DTYPES:
            if dtype == entry:
                return True
        else:
            raise ValueError(f"unsupported dtype kind: {entry!r}")
    return False


def _promote_two_dtypes(left: str, right: str) -> str:
    if left == right:
        return left
    pair = {left, right}
    if "bool" in pair:
        raise TypeError(f"cannot promote {left!r} and {right!r} under Array API rules")
    if pair == {"float32", "float64"}:
        return "float64"
    if pair == {"complex64", "complex128"}:
        return "complex128"
    if pair == {"float32", "complex64"}:
        return "complex64"
    if pair <= {"float32", "float64", "complex64", "complex128"}:
        return "complex128"
    raise TypeError(f"cannot promote {left!r} and {right!r}")


def result_type(*arrays_and_dtypes: object) -> str:
    """Return the promoted dtype for one or more symbolic arrays or dtype names."""
    if not arrays_and_dtypes:
        raise ValueError("result_type requires at least one argument")
    dtypes: list[str] = []
    for item in arrays_and_dtypes:
        if isinstance(item, SymbolicArray):
            dtypes.append(item.dtype)
        elif isinstance(item, str) and item in _ALL_DTYPES:
            dtypes.append(item)
        else:
            raise TypeError(f"unsupported result_type operand: {item!r}")
    acc = dtypes[0]
    for nxt in dtypes[1:]:
        acc = _promote_two_dtypes(acc, nxt)
    return acc


def can_cast(from_: object, to: object, /) -> builtins.bool:
    """Return whether ``from_`` can be safely cast to ``to`` under Array API rules."""
    src = from_.dtype if isinstance(from_, SymbolicArray) else from_
    if not isinstance(src, str) or src not in _ALL_DTYPES:
        raise TypeError(f"unsupported source dtype: {src!r}")
    if not isinstance(to, str) or to not in _ALL_DTYPES:
        raise TypeError(f"unsupported target dtype: {to!r}")
    if src == to:
        return True
    allowed = {
        ("float32", "float64"),
        ("float32", "complex64"),
        ("float32", "complex128"),
        ("float64", "complex128"),
        ("complex64", "complex128"),
    }
    return (src, to) in allowed


class ArrayNamespaceInfo:
    """Array API 2025.12 ``__array_namespace_info__()`` descriptor."""

    def capabilities(self) -> dict[str, object]:
        return {
            "boolean indexing": False,
            "data-dependent shapes": False,
            "max dimensions": 52,
        }

    def default_device(self) -> str:
        return "cpu"

    def default_dtypes(self, *, device: str | None = None) -> dict[str, str]:
        if device not in (None, "cpu"):
            raise ValueError(f"unsupported device: {device!r}")
        return {
            "real floating": "float64",
            "complex floating": "complex128",
            "integral": "int64",
            "indexing": "int64",
        }

    def devices(self) -> list[str]:
        return ["cpu"]

    def dtypes(
        self,
        *,
        device: str | None = None,
        kind: str | tuple[str, ...] | None = None,
    ) -> dict[str, str]:
        if device not in (None, "cpu"):
            raise ValueError(f"unsupported device: {device!r}")
        all_map = {
            "bool": "bool",
            "int64": "int64",
            "float32": "float32",
            "float64": "float64",
            "complex64": "complex64",
            "complex128": "complex128",
        }
        if kind is None:
            return all_map
        return {k: v for k, v in all_map.items() if isdtype(v, kind)}


def __array_namespace_info__() -> ArrayNamespaceInfo:
    """Return the Array API 2025.12 namespace capability descriptor."""
    return ArrayNamespaceInfo()


def _const_like(x: SymbolicArray, value: Fraction | int | float) -> SymbolicArray:
    """Build a scalar constant matching ``x``'s real floating dtype."""
    return _ns._generic_exact_scalar(value, dtype=x.dtype, name="constant")


def _broadcast_const(x: SymbolicArray, value: Fraction | int | float) -> SymbolicArray:
    return _ns._broadcast_generic(_const_like(x, value), x.shape)


def _require_generic_real(value: SymbolicArray, name: str) -> SymbolicArray:
    if value.dtype not in _REAL_FLOAT_DTYPES:
        raise TypeError(f"{name} requires float32 or float64")
    if not _ns._is_generic_array(value):
        raise TypeError(
            f"{name} requires generic arrays without scientific annotations"
        )
    return value


# ---------------------------------------------------------------------------
# Complex elementwise operations
# ---------------------------------------------------------------------------


def real(x: object, /) -> SymbolicArray:
    """Return the real component of a complex or real symbolic array."""
    value = _ns._array(x, "real")
    if value.dtype in _COMPLEX_FLOAT_DTYPES:
        return _ns._canonical_generic(SymbolicArray(tensor_ir.real_part(value.node)))
    if value.dtype in _REAL_FLOAT_DTYPES:
        return value
    raise TypeError("real requires floating-point arrays")


def imag(x: object, /) -> SymbolicArray:
    """Return the imaginary component of a complex or real symbolic array."""
    value = _ns._array(x, "imag")
    if value.dtype in _COMPLEX_FLOAT_DTYPES:
        return _ns._canonical_generic(SymbolicArray(tensor_ir.imag_part(value.node)))
    if value.dtype in _REAL_FLOAT_DTYPES:
        return _ns.zeros_like(value)
    raise TypeError("imag requires floating-point arrays")


def conj(x: object, /) -> SymbolicArray:
    """Return the elementwise complex conjugate of ``x``."""
    value = _ns._array(x, "conj")
    if value.dtype in _COMPLEX_FLOAT_DTYPES:
        return _ns._canonical_generic(SymbolicArray(tensor_ir.conjugate(value.node)))
    if value.dtype in _REAL_FLOAT_DTYPES:
        return value
    raise TypeError("conj requires floating-point arrays")


def angle(x: object, /) -> SymbolicArray:
    """Return the elementwise phase angle ``atan2(imag(x), real(x))``."""
    value = _ns._array(x, "angle")
    return _ns.atan2(imag(value), real(value))


# ---------------------------------------------------------------------------
# Extended real & complex elementwise mathematical functions
# ---------------------------------------------------------------------------


def abs(x: object, /) -> SymbolicArray:
    """Elementwise absolute value (magnitude for complex arrays)."""
    value = _ns._array(x, "abs")
    if value.dtype in _COMPLEX_FLOAT_DTYPES:
        re = real(value)
        im = imag(value)
        return _ns.sqrt(_ns.add(_ns.square(re), _ns.square(im)))
    _require_generic_real(value, "abs")
    zero = _broadcast_const(value, 0)
    return _ns.where(_ns.greater_equal(value, zero), value, _ns.negative(value))


def sign(x: object, /) -> SymbolicArray:
    """Elementwise sign (-1, 0, +1 for real arrays)."""
    value = _require_generic_real(_ns._array(x, "sign"), "sign")
    zero = _broadcast_const(value, 0)
    one = _broadcast_const(value, 1)
    neg_one = _broadcast_const(value, -1)
    return _ns.where(
        _ns.greater(value, zero),
        one,
        _ns.where(_ns.less(value, zero), neg_one, zero),
    )


def signbit(x: object, /) -> SymbolicArray:
    """Return boolean mask indicating negative elements (``x < 0``)."""
    value = _require_generic_real(_ns._array(x, "signbit"), "signbit")
    return _ns.less(value, _broadcast_const(value, 0))


def copysign(x1: object, x2: object, /) -> SymbolicArray:
    """Compose an array with magnitude of ``x1`` and sign of ``x2``."""
    left, right = _ns._binary_arrays(x1, x2, "copysign")
    left, right = _ns._promote_generic_arrays(left, right)
    shape = _ns._broadcast_shape(left.shape, right.shape)
    left = _ns._broadcast_generic(left, shape)
    right = _ns._broadcast_generic(right, shape)
    mag = abs(left)
    return _ns.where(signbit(right), _ns.negative(mag), mag)


def tan(x: object, /) -> SymbolicArray:
    """Elementwise tangent ``sin(x) / cos(x)``."""
    value = _ns._array(x, "tan")
    return _ns.divide(_ns.sin(value), _ns.cos(value))


def sinh(x: object, /) -> SymbolicArray:
    """Elementwise hyperbolic sine ``(exp(x) - exp(-x)) / 2``."""
    value = _ns._array(x, "sinh")
    pos = _ns.exp(value)
    neg = _ns.exp(_ns.negative(value))
    return _ns._canonical_generic(
        SymbolicArray(
            tensor_ir.add(
                pos.node, neg.node, coefficients=(Fraction(1, 2), Fraction(-1, 2))
            )
        )
    )


def cosh(x: object, /) -> SymbolicArray:
    """Elementwise hyperbolic cosine ``(exp(x) + exp(-x)) / 2``."""
    value = _ns._array(x, "cosh")
    pos = _ns.exp(value)
    neg = _ns.exp(_ns.negative(value))
    return _ns._canonical_generic(
        SymbolicArray(
            tensor_ir.add(
                pos.node, neg.node, coefficients=(Fraction(1, 2), Fraction(1, 2))
            )
        )
    )


def asin(x: object, /) -> SymbolicArray:
    """Elementwise arcsine ``atan2(x, sqrt(1 - x^2))``."""
    value = _require_generic_real(_ns._array(x, "asin"), "asin")
    return _ns.atan2(value, _ns.sqrt(_ns.subtract(1, _ns.square(value))))


def acos(x: object, /) -> SymbolicArray:
    """Elementwise arccosine ``atan2(sqrt(1 - x^2), x)``."""
    value = _require_generic_real(_ns._array(x, "acos"), "acos")
    return _ns.atan2(_ns.sqrt(_ns.subtract(1, _ns.square(value))), value)


def atan(x: object, /) -> SymbolicArray:
    """Elementwise arctangent ``atan2(x, 1)``."""
    value = _require_generic_real(_ns._array(x, "atan"), "atan")
    return _ns.atan2(value, 1)


def asinh(x: object, /) -> SymbolicArray:
    """Elementwise inverse hyperbolic sine using sign-preserving cancellation-free form."""
    value = _require_generic_real(_ns._array(x, "asinh"), "asinh")
    ax = abs(value)
    mag = _ns.log(_ns.add(ax, _ns.sqrt(_ns.add(_ns.square(ax), 1))))
    return _ns.where(signbit(value), _ns.negative(mag), mag)


def acosh(x: object, /) -> SymbolicArray:
    """Elementwise inverse hyperbolic cosine ``log(x + sqrt((x - 1)(x + 1)))``."""
    value = _require_generic_real(_ns._array(x, "acosh"), "acosh")
    return _ns.log(
        _ns.add(
            value, _ns.sqrt(_ns.multiply(_ns.subtract(value, 1), _ns.add(value, 1)))
        )
    )


def atanh(x: object, /) -> SymbolicArray:
    """Elementwise inverse hyperbolic tangent ``0.5 * log((1 + x) / (1 - x))``."""
    value = _require_generic_real(_ns._array(x, "atanh"), "atanh")
    ratio = _ns.divide(_ns.add(1, value), _ns.subtract(1, value))
    return _ns._canonical_generic(
        SymbolicArray(
            tensor_ir.add(_ns.log(ratio).node, coefficients=(Fraction(1, 2),))
        )
    )


def expm1(x: object, /) -> SymbolicArray:
    """Elementwise ``exp(x) - 1`` lowered natively to TensorIR ``expm1``."""
    value = _require_generic_real(_ns._array(x, "expm1"), "expm1")
    return SymbolicArray(tensor_ir.expm1(value.node))


def log1p(x: object, /) -> SymbolicArray:
    """Elementwise ``log(1 + x)`` lowered natively to TensorIR ``log1p``."""
    value = _require_generic_real(_ns._array(x, "log1p"), "log1p")
    return SymbolicArray(tensor_ir.log1p(value.node))


def log2(x: object, /) -> SymbolicArray:
    """Elementwise base-2 logarithm ``log(x) / log(2)``."""
    value = _require_generic_real(_ns._array(x, "log2"), "log2")
    ln2 = _ns.log(_broadcast_const(value, 2))
    return _ns.divide(_ns.log(value), ln2)


def log10(x: object, /) -> SymbolicArray:
    """Elementwise base-10 logarithm ``log(x) / log(10)``."""
    value = _require_generic_real(_ns._array(x, "log10"), "log10")
    ln10 = _ns.log(_broadcast_const(value, 10))
    return _ns.divide(_ns.log(value), ln10)


def logaddexp(x1: object, x2: object, /) -> SymbolicArray:
    """Overflow-free ``log(exp(x1) + exp(x2))`` via max-shift."""
    left, right = _ns._binary_arrays(x1, x2, "logaddexp")
    left, right = _ns._promote_generic_arrays(left, right)
    shape = _ns._broadcast_shape(left.shape, right.shape)
    left = _ns._broadcast_generic(left, shape)
    right = _ns._broadcast_generic(right, shape)
    m = _ns.maximum(left, right)
    return _ns.add(
        m,
        _ns.log(
            _ns.add(_ns.exp(_ns.subtract(left, m)), _ns.exp(_ns.subtract(right, m)))
        ),
    )


def hypot(x1: object, x2: object, /) -> SymbolicArray:
    """Elementwise Euclidean hypotenuse ``sqrt(x1^2 + x2^2)``."""
    left, right = _ns._binary_arrays(x1, x2, "hypot")
    left, right = _ns._promote_generic_arrays(left, right)
    return _ns.sqrt(_ns.add(_ns.square(left), _ns.square(right)))


def cbrt(x: object, /) -> SymbolicArray:
    """Elementwise real cube root (Array API 2025.12), zero-safe and sign-preserving."""
    value = _require_generic_real(_ns._array(x, "cbrt"), "cbrt")
    zero = _broadcast_const(value, 0)
    one = _broadcast_const(value, 1)
    is_zero = _ns.equal(value, zero)
    safe_mag = _ns.where(is_zero, one, abs(value))
    root = _ns.pow(safe_mag, Fraction(1, 3))
    signed = _ns.where(signbit(value), _ns.negative(root), root)
    return _ns.where(is_zero, zero, signed)


def rsqrt(x: object, /) -> SymbolicArray:
    """Elementwise reciprocal square root ``x^(-1/2)``."""
    value = _ns._array(x, "rsqrt")
    return _ns.pow(value, Fraction(-1, 2))


def logical_xor(x1: object, x2: object, /) -> SymbolicArray:
    """Elementwise Boolean exclusive-or."""
    left, right = _ns._binary_arrays(x1, x2, "logical_xor")
    return _ns.logical_and(
        _ns.logical_or(left, right),
        _ns.logical_not(_ns.logical_and(left, right)),
    )


def isfinite(x: object, /) -> SymbolicArray:
    """Return boolean mask (all True on finite TensorIR domains via ``x == x``)."""
    value = _require_generic_real(_ns._array(x, "isfinite"), "isfinite")
    return _ns.equal(value, value)


def isnan(x: object, /) -> SymbolicArray:
    """Return boolean mask of NaN entries via ``x != x``."""
    value = _require_generic_real(_ns._array(x, "isnan"), "isnan")
    return _ns.not_equal(value, value)


def isinf(x: object, /) -> SymbolicArray:
    """Return boolean mask of infinite entries (``not isfinite(x) and not isnan(x)``)."""
    value = _require_generic_real(_ns._array(x, "isinf"), "isinf")
    return _ns.logical_and(
        _ns.logical_not(isfinite(value)), _ns.logical_not(isnan(value))
    )


# ---------------------------------------------------------------------------
# Statistical, boolean-reduction, cumulative, and difference operations
# ---------------------------------------------------------------------------


def std(
    x: object,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    correction: float = 0.0,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Standard deviation ``sqrt(var(x, axis=axis, correction=correction, keepdims=keepdims))``."""
    return _ns.sqrt(_ns.var(x, axis=axis, correction=correction, keepdims=keepdims))


def _reduce_boolean(
    x: object,
    *,
    axis: int | tuple[int, ...] | None,
    keepdims: builtins.bool,
    identity_val: builtins.bool,
    combine: typing.Callable[[SymbolicArray, SymbolicArray], SymbolicArray],
    name: str,
) -> SymbolicArray:
    value = _ns._array(x, name)
    if value.dtype in _REAL_FLOAT_DTYPES:
        value = _ns.not_equal(value, _broadcast_const(value, 0))
    elif value.dtype != "bool":
        raise TypeError(f"{name} requires bool or real float arrays")
    if type(keepdims) is not builtins.bool:
        raise TypeError("keepdims must be a bool")
    axes = _ns._reduction_axes(axis, value.ndim, name)
    output = (
        tuple(1 if i in axes else n for i, n in enumerate(value.shape))
        if keepdims
        else tuple(n for i, n in enumerate(value.shape) if i not in axes)
    )
    if builtins.any(value.shape[i] == 0 for i in axes):
        return _ns.full(output, identity_val, dtype="bool")
    if value.size == 0:
        return _ns.reshape(value, output)
    result = value
    for position in reversed(axes):
        while result.shape[position] > 1:
            extent = result.shape[position]
            left = _ns.take(result, tuple(range(0, extent, 2)), axis=position)
            right = _ns.take(
                result,
                tuple(builtins.min(i + 1, extent - 1) for i in range(0, extent, 2)),
                axis=position,
            )
            result = combine(left, right)
    return _ns.reshape(result, output)


def all(
    x: object,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Test whether all elements along ``axis`` evaluate to True."""
    return _reduce_boolean(
        x,
        axis=axis,
        keepdims=keepdims,
        identity_val=True,
        combine=_ns.logical_and,
        name="all",
    )


def any(
    x: object,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Test whether any element along ``axis`` evaluates to True."""
    return _reduce_boolean(
        x,
        axis=axis,
        keepdims=keepdims,
        identity_val=False,
        combine=_ns.logical_or,
        name="any",
    )


def count_nonzero(
    x: object,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
) -> SymbolicArray:
    """Count nonzero elements along ``axis`` (returned as float64 count in TensorIR)."""
    value = _ns._array(x, "count_nonzero")
    if value.dtype == "bool":
        mask = value
    elif value.dtype in _REAL_FLOAT_DTYPES:
        mask = _ns.not_equal(value, _broadcast_const(value, 0))
    else:
        raise TypeError("count_nonzero requires bool or real float arrays")
    ones = _ns.ones(mask.shape, dtype="float64")
    zeros = _ns.zeros(mask.shape, dtype="float64")
    indicator = _ns.where(mask, ones, zeros)
    return _ns.sum(indicator, axis=axis, keepdims=keepdims)


def _cumulative_scan(
    x: object,
    *,
    axis: int | None,
    dtype: object,
    include_initial: builtins.bool,
    identity: int,
    op: typing.Callable[[SymbolicArray, SymbolicArray], SymbolicArray],
    name: str,
) -> SymbolicArray:
    """Log-depth Hillis-Steele prefix scan along a static axis."""
    value = _require_generic_real(_ns._array(x, name), name)
    if type(include_initial) is not builtins.bool:
        raise TypeError("include_initial must be a bool")
    if axis is None:
        if value.ndim != 1:
            raise ValueError(f"{name} requires explicit axis when ndim != 1")
        pos = 0
    else:
        pos = _ns._axis(axis, value.ndim, name)
    if dtype is not None:
        target = _ns._reduction_dtype(value, dtype, name)
        if target != value.dtype:
            value = _ns.astype(value, target, copy=False)
    extent = value.shape[pos]
    if extent > 1024:
        raise ValueError(f"{name} static axis length {extent} exceeds scan limit 1024")
    result = value
    step = 1
    while step < extent:
        head_ranges = tuple(
            (0, step) if a == pos else (0, result.shape[a]) for a in range(result.ndim)
        )
        lo_ranges = tuple(
            (0, extent - step) if a == pos else (0, result.shape[a])
            for a in range(result.ndim)
        )
        hi_ranges = tuple(
            (step, extent) if a == pos else (0, result.shape[a])
            for a in range(result.ndim)
        )
        head = _ns.slice(result, head_ranges)
        lo = _ns.slice(result, lo_ranges)
        hi = _ns.slice(result, hi_ranges)
        result = _ns.concat((head, op(hi, lo)), axis=pos)
        step *= 2
    if include_initial:
        init_shape = tuple(
            1 if a == pos else result.shape[a] for a in range(result.ndim)
        )
        init = _ns.full(init_shape, identity, dtype=result.dtype)
        result = _ns.concat((init, result), axis=pos)
    return result


def cumulative_sum(
    x: object,
    /,
    *,
    axis: int | None = None,
    dtype: object = None,
    include_initial: builtins.bool = False,
) -> SymbolicArray:
    """Cumulative sum along ``axis`` (Array API 2023.12 / 2025.12)."""
    return _cumulative_scan(
        x,
        axis=axis,
        dtype=dtype,
        include_initial=include_initial,
        identity=0,
        op=_ns.add,
        name="cumulative_sum",
    )


def cumulative_prod(
    x: object,
    /,
    *,
    axis: int | None = None,
    dtype: object = None,
    include_initial: builtins.bool = False,
) -> SymbolicArray:
    """Cumulative product along ``axis`` (Array API 2024.12 / 2025.12)."""
    return _cumulative_scan(
        x,
        axis=axis,
        dtype=dtype,
        include_initial=include_initial,
        identity=1,
        op=_ns.multiply,
        name="cumulative_prod",
    )


def diff(
    x: object,
    /,
    *,
    axis: int = -1,
    n: int = 1,
    prepend: object = None,
    append: object = None,
) -> SymbolicArray:
    """Calculate the ``n``-th discrete difference along ``axis`` (Array API 2024.12 / 2025.12)."""
    value = _require_generic_real(_ns._array(x, "diff"), "diff")
    if type(n) is not int or n < 0:
        raise ValueError("diff order n must be a nonnegative integer")
    pos = _ns._axis(axis, value.ndim, "diff")
    parts: list[SymbolicArray] = []
    if prepend is not None:
        parts.append(_ns._array(prepend, "diff prepend"))
    parts.append(value)
    if append is not None:
        parts.append(_ns._array(append, "diff append"))
    work = _ns.concat(tuple(parts), axis=pos) if len(parts) > 1 else value
    for _ in range(n):
        extent = work.shape[pos]
        if extent == 0:
            return work
        if extent == 1:
            empty_shape = tuple(
                0 if a == pos else work.shape[a] for a in range(work.ndim)
            )
            return _ns.zeros(empty_shape, dtype=work.dtype)
        lo = _ns.slice(
            work,
            tuple(
                (0, extent - 1) if a == pos else (0, work.shape[a])
                for a in range(work.ndim)
            ),
        )
        hi = _ns.slice(
            work,
            tuple(
                (1, extent) if a == pos else (0, work.shape[a])
                for a in range(work.ndim)
            ),
        )
        work = _ns.subtract(hi, lo)
    return work


# ---------------------------------------------------------------------------
# Creation, matrix-triangle, shape, and linalg operations
# ---------------------------------------------------------------------------


def linspace(
    start: int | float | Fraction,
    stop: int | float | Fraction,
    num: int,
    /,
    *,
    dtype: str | None = None,
    device: str | None = None,
    endpoint: builtins.bool = True,
) -> SymbolicArray:
    """Return ``num`` evenly spaced values over ``[start, stop]``."""
    if device not in (None, "cpu"):
        raise ValueError(f"unsupported device: {device!r}")
    if type(num) is not int or num < 0:
        raise ValueError("linspace num must be a nonnegative integer")
    if type(endpoint) is not builtins.bool:
        raise TypeError("linspace endpoint must be a bool")
    dt = "float64" if dtype is None else dtype
    if dt not in _REAL_FLOAT_DTYPES:
        raise TypeError("linspace dtype must be float32 or float64")
    a = _ns._generic_scalar(start, "linspace start")
    b = _ns._generic_scalar(stop, "linspace stop")
    if num == 0:
        return _ns.zeros((0,), dtype=dt)
    if num == 1:
        values = (a,)
    else:
        div = (num - 1) if endpoint else num
        step = (b - a) / div
        values = tuple(
            b if (endpoint and i == num - 1) else (a + step * i) for i in range(num)
        )
    spec = TensorSpec(_ns._generic_indices((num,)), dtype=dt, role="constant")
    return SymbolicArray(tensor_ir.constant(values, spec))


def _triangular(x: object, k: int, *, upper: builtins.bool, name: str) -> SymbolicArray:
    value = _require_generic_real(_ns._array(x, name), name)
    if value.ndim < 2:
        raise ValueError(f"{name} requires an array with at least two dimensions")
    if type(k) is not int:
        raise TypeError(f"{name} diagonal offset k must be an integer")
    rows, cols = value.shape[-2:]
    mask_values = tuple(
        (c - r >= k) if upper else (c - r <= k)
        for r in range(rows)
        for c in range(cols)
    )
    mask_2d = SymbolicArray(
        tensor_ir.constant(
            mask_values,
            TensorSpec(
                _ns._generic_indices((rows, cols)), dtype="bool", role="constant"
            ),
        )
    )
    mask = _ns._broadcast_generic(mask_2d, value.shape)
    return _ns.where(mask, value, _broadcast_const(value, 0))


def tril(x: object, /, *, k: int = 0) -> SymbolicArray:
    """Return the lower triangular part of a matrix (or stack of matrices)."""
    return _triangular(x, k, upper=False, name="tril")


def triu(x: object, /, *, k: int = 0) -> SymbolicArray:
    """Return the upper triangular part of a matrix (or stack of matrices)."""
    return _triangular(x, k, upper=True, name="triu")


def unstack(x: object, /, *, axis: int = 0) -> tuple[SymbolicArray, ...]:
    """Split ``x`` into a tuple of arrays along ``axis`` (Array API 2023.12 / 2025.12)."""
    value = _ns._array(x, "unstack")
    pos = _ns._axis(axis, value.ndim, "unstack")
    extent = value.shape[pos]
    out_shape = value.shape[:pos] + value.shape[pos + 1 :]
    items: list[SymbolicArray] = []
    for idx in range(extent):
        sliced = _ns.take(value, (idx,), axis=pos)
        items.append(_ns.reshape(sliced, out_shape))
    return tuple(items)


def meshgrid(*arrays: object, indexing: str = "xy") -> tuple[SymbolicArray, ...]:
    """Return coordinate matrices from 1D coordinate vectors."""
    if indexing not in ("xy", "ij"):
        raise ValueError("meshgrid indexing must be 'xy' or 'ij'")
    vecs = tuple(_ns._array(a, "meshgrid") for a in arrays)
    if builtins.any(v.ndim != 1 for v in vecs):
        raise ValueError("meshgrid inputs must be one-dimensional arrays")
    n = len(vecs)
    if n == 0:
        return ()
    if n == 1:
        return (vecs[0],)
    shapes = [v.shape[0] for v in vecs]
    if indexing == "xy":
        shapes[0], shapes[1] = shapes[1], shapes[0]
    target = tuple(shapes)
    result: list[SymbolicArray] = []
    for idx, vec in enumerate(vecs):
        axis = (1 - idx) if (indexing == "xy" and idx < 2) else idx
        view_shape = tuple(vec.shape[0] if a == axis else 1 for a in range(n))
        result.append(_ns._broadcast_generic(_ns.reshape(vec, view_shape), target))
    return tuple(result)


# ---------------------------------------------------------------------------
# linalg sub-namespace extensions
# ---------------------------------------------------------------------------


def cross(x1: object, x2: object, /, *, axis: int = -1) -> SymbolicArray:
    """Return the 3D cross product of vectors along ``axis``."""
    left, right = _ns._binary_arrays(x1, x2, "linalg.cross")
    left, right = _ns._promote_generic_arrays(left, right)
    shape = _ns._broadcast_shape(left.shape, right.shape)
    left = _ns._broadcast_generic(left, shape)
    right = _ns._broadcast_generic(right, shape)
    pos = _ns._axis(axis, left.ndim, "linalg.cross")
    if left.shape[pos] != 3:
        raise ValueError("linalg.cross requires axis dimension equal to 3")
    a0, a1, a2 = unstack(left, axis=pos)
    b0, b1, b2 = unstack(right, axis=pos)
    c0 = _ns.subtract(_ns.multiply(a1, b2), _ns.multiply(a2, b1))
    c1 = _ns.subtract(_ns.multiply(a2, b0), _ns.multiply(a0, b2))
    c2 = _ns.subtract(_ns.multiply(a0, b1), _ns.multiply(a1, b0))
    return _ns.stack((c0, c1, c2), axis=pos)


def vector_norm(
    x: object,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: builtins.bool = False,
    ord: int | float | Fraction = 2,
) -> SymbolicArray:
    """Compute vector norm along ``axis`` for ``ord`` in {2, 1, inf, -inf, 0, p > 0}."""
    value = _ns._array(x, "linalg.vector_norm")
    if ord == 2:
        sq = (
            _ns.square(abs(value))
            if value.dtype in _COMPLEX_FLOAT_DTYPES
            else _ns.square(value)
        )
        return _ns.sqrt(_ns.sum(sq, axis=axis, keepdims=keepdims))
    if ord == 1:
        return _ns.sum(abs(value), axis=axis, keepdims=keepdims)
    if ord == math.inf:
        return _ns.max(abs(value), axis=axis, keepdims=keepdims)
    if ord == -math.inf:
        return _ns.min(abs(value), axis=axis, keepdims=keepdims)
    if ord == 0:
        return count_nonzero(value, axis=axis, keepdims=keepdims)
    if isinstance(ord, (int, float, Fraction)) and ord > 0:
        p = _ns._generic_scalar(ord, "vector_norm ord")
        powered = _ns.pow(abs(value), p)
        return _ns.pow(
            _ns.sum(powered, axis=axis, keepdims=keepdims), Fraction(1, 1) / p
        )
    raise ValueError(f"unsupported vector_norm ord: {ord!r}")


def matrix_norm(
    x: object,
    /,
    *,
    keepdims: builtins.bool = False,
    ord: str | int | float = "fro",
) -> SymbolicArray:
    """Compute matrix norm over the last two axes (``'fro'``, ``1``, ``-1``, ``inf``, ``-inf``)."""
    value = _ns._array(x, "linalg.matrix_norm")
    if value.ndim < 2:
        raise ValueError("linalg.matrix_norm requires rank >= 2")
    axes = (value.ndim - 2, value.ndim - 1)
    if ord == "fro":
        return vector_norm(value, axis=axes, keepdims=keepdims, ord=2)
    if ord == 1:
        col_sums = _ns.sum(abs(value), axis=-2, keepdims=True)
        res = _ns.max(col_sums, axis=-1, keepdims=True)
        return res if keepdims else _ns.reshape(res, value.shape[:-2])
    if ord == -1:
        col_sums = _ns.sum(abs(value), axis=-2, keepdims=True)
        res = _ns.min(col_sums, axis=-1, keepdims=True)
        return res if keepdims else _ns.reshape(res, value.shape[:-2])
    if ord == math.inf:
        row_sums = _ns.sum(abs(value), axis=-1, keepdims=True)
        res = _ns.max(row_sums, axis=-2, keepdims=True)
        return res if keepdims else _ns.reshape(res, value.shape[:-2])
    if ord == -math.inf:
        row_sums = _ns.sum(abs(value), axis=-1, keepdims=True)
        res = _ns.min(row_sums, axis=-2, keepdims=True)
        return res if keepdims else _ns.reshape(res, value.shape[:-2])
    raise ValueError(f"unsupported matrix_norm ord: {ord!r}")


def _fft_impl(
    x: object,
    *,
    axes: tuple[int, ...] | None,
    norm: str,
    inverse: bool,
) -> SymbolicArray:
    arr = _ns._array(x)
    fn = tensor_ir.ifft if inverse else tensor_ir.fft
    return SymbolicArray(fn(arr.node, axes=axes, norm=norm))


def fft_1d(x: object, /, *, axis: int = -1, norm: str = "backward") -> SymbolicArray:
    """1-D discrete Fourier transform along ``axis``."""
    return _fft_impl(x, axes=(axis,), norm=norm, inverse=False)


def ifft_1d(x: object, /, *, axis: int = -1, norm: str = "backward") -> SymbolicArray:
    """1-D inverse discrete Fourier transform along ``axis``."""
    return _fft_impl(x, axes=(axis,), norm=norm, inverse=True)


def fftn(
    x: object,
    /,
    *,
    axes: typing.Sequence[int] | None = None,
    norm: str = "backward",
) -> SymbolicArray:
    """N-D discrete Fourier transform along ``axes`` (default: all axes)."""
    arr = _ns._array(x)
    resolved = tuple(range(arr.ndim)) if axes is None else tuple(axes)
    return _fft_impl(arr, axes=resolved, norm=norm, inverse=False)


def ifftn(
    x: object,
    /,
    *,
    axes: typing.Sequence[int] | None = None,
    norm: str = "backward",
) -> SymbolicArray:
    """N-D inverse discrete Fourier transform along ``axes`` (default: all axes)."""
    arr = _ns._array(x)
    resolved = tuple(range(arr.ndim)) if axes is None else tuple(axes)
    return _fft_impl(arr, axes=resolved, norm=norm, inverse=True)


def rfft_1d(x: object, /, *, axis: int = -1, norm: str = "backward") -> SymbolicArray:
    """1-D real-input discrete Fourier transform returning the non-negative frequencies."""
    arr = _ns._array(x)
    ax = axis + arr.ndim if axis < 0 else axis
    full = _fft_impl(arr, axes=(ax,), norm=norm, inverse=False)
    half = arr.shape[ax] // 2 + 1
    ranges = tuple((0, half) if d == ax else (0, arr.shape[d]) for d in range(arr.ndim))
    return SymbolicArray(tensor_ir.slice_tensor(full.node, ranges))


def irfft_1d(
    x: object,
    /,
    *,
    n: int | None = None,
    axis: int = -1,
    norm: str = "backward",
) -> SymbolicArray:
    """1-D inverse real discrete Fourier transform from Hermitian half-spectrum."""
    arr = _ns._array(x)
    ax = axis + arr.ndim if axis < 0 else axis
    m = arr.shape[ax]
    full_n = (2 * (m - 1)) if n is None else int(n)
    if full_n < 1:
        raise ValueError(f"irfft output length must be >= 1, got {full_n}")
    if not arr.node.spec.is_complex:
        c_dt = "complex64" if arr.dtype == "float32" else "complex128"
        arr = SymbolicArray(tensor_ir.cast(arr.node, c_dt))
    work = (
        arr
        if _ns._is_generic_array(arr)
        else SymbolicArray(tensor_ir.reshape(arr.node, _ns._generic_indices(arr.shape)))
    )
    half = full_n // 2 + 1
    if m > half:
        ranges = tuple(
            (0, half) if d == ax else (0, work.shape[d]) for d in range(work.ndim)
        )
        work = SymbolicArray(tensor_ir.slice_tensor(work.node, ranges))
    elif m < half:
        pad_len = half - m
        pad_shape = tuple(
            pad_len if d == ax else work.shape[d] for d in range(work.ndim)
        )
        z_real = tensor_ir.constant(
            0, TensorSpec(dtype=work.node.spec.real_dtype, role="constant")
        )
        z_c = tensor_ir.cast(z_real, work.dtype)
        z_pad = tensor_ir.broadcast(z_c, _ns._generic_indices(pad_shape), ())
        half_idx = tensor_ir.Index(
            f"irfft_half_{half}",
            _ns._generic_space(half),
        )
        work = SymbolicArray(tensor_ir.concat((work.node, z_pad), ax, half_idx))

    tail_len = full_n - half
    if tail_len == 0:
        spec = work
    else:
        # Hermitian mirror: X[full_n - k] = conj(X[k]) for k = 1 .. tail_len
        pos = tuple(range(tail_len, 0, -1))
        tail_idx = tensor_ir.Index(
            f"irfft_tail_{tail_len}",
            _ns._generic_space(tail_len),
        )
        mirrored = SymbolicArray(
            tensor_ir.conjugate(tensor_ir.indexed_gather(work.node, ax, pos, tail_idx))
        )
        full_idx = tensor_ir.Index(
            f"irfft_full_{full_n}",
            _ns._generic_space(full_n),
        )
        spec = SymbolicArray(tensor_ir.concat((work.node, mirrored.node), ax, full_idx))
    inv = _fft_impl(spec, axes=(ax,), norm=norm, inverse=True)
    return real(inv)


def philox_uniform(
    key: object,
    shape: tuple[int, ...],
    /,
    *,
    dtype: str = "float64",
    counter: int = 0,
) -> SymbolicArray:
    """Stateless Philox-4x32-10 uniform ``(0, 1)`` draws from a 2-word int64 key."""
    k = _ns._array(key)
    return SymbolicArray(
        tensor_ir.prng_uniform(
            k.node, _ns._generic_indices(tuple(shape)), dtype=dtype, counter=counter
        )
    )


def philox_normal(
    key: object,
    shape: tuple[int, ...],
    /,
    *,
    dtype: str = "float64",
    counter: int = 0,
) -> SymbolicArray:
    """Stateless Philox-4x32-10 standard normal ``N(0, 1)`` draws via Box-Muller."""
    k = _ns._array(key)
    return SymbolicArray(
        tensor_ir.prng_normal(
            k.node, _ns._generic_indices(tuple(shape)), dtype=dtype, counter=counter
        )
    )


def nn_conv_nd(
    x: object,
    weight: object,
    /,
    *,
    strides: int | typing.Sequence[int] = 1,
    padding: int | typing.Sequence[int | tuple[int, int]] = 0,
    dilations: int | typing.Sequence[int] = 1,
) -> SymbolicArray:
    """Batched 1D/2D/3D cross-correlation / stencil operator."""
    xa = _ns._array(x)
    wa = _ns._array(weight)
    return SymbolicArray(
        tensor_ir.conv_nd(
            xa.node, wa.node, strides=strides, padding=padding, dilations=dilations
        )
    )


def nn_conv_nd_transpose(
    y: object,
    weight: object,
    /,
    *,
    output_spatial: typing.Sequence[int],
    strides: int | typing.Sequence[int] = 1,
    padding: int | typing.Sequence[int | tuple[int, int]] = 0,
    dilations: int | typing.Sequence[int] = 1,
) -> SymbolicArray:
    """Batched 1D/2D/3D transposed convolution."""
    ya = _ns._array(y)
    wa = _ns._array(weight)
    return SymbolicArray(
        tensor_ir.conv_nd_transpose(
            ya.node,
            wa.node,
            output_spatial=output_spatial,
            strides=strides,
            padding=padding,
            dilations=dilations,
        )
    )


nn = SimpleNamespace(
    conv_nd=nn_conv_nd,
    conv_nd_transpose=nn_conv_nd_transpose,
)


random = SimpleNamespace(
    philox_uniform=philox_uniform,
    philox_normal=philox_normal,
)


fft = SimpleNamespace(
    fft=fft_1d,
    ifft=ifft_1d,
    fftn=fftn,
    ifftn=ifftn,
    rfft=rfft_1d,
    irfft=irfft_1d,
)


def linalg_cholesky(x: object, /, *, upper: bool = False) -> SymbolicArray:
    """Batched Cholesky decomposition of symmetrized SPD matrices."""
    arr = _ns._array(x)
    L = SymbolicArray(tensor_ir.cholesky(arr.node))
    return _ns.matrix_transpose(L) if upper else L


def linalg_triangular_solve(
    a: object,
    b: object,
    /,
    *,
    lower: bool = True,
    transpose_a: bool = False,
    unit_diagonal: bool = False,
) -> SymbolicArray:
    """Batched triangular linear solve ``op(T) X = B``."""
    aa = _ns._array(a)
    bb = _ns._array(b)
    return SymbolicArray(
        tensor_ir.triangular_solve(
            aa.node,
            bb.node,
            lower=lower,
            transpose_a=transpose_a,
            unit_diagonal=unit_diagonal,
        )
    )


def linalg_solve(x1: object, x2: object, /) -> SymbolicArray:
    """Batched dense linear solve ``x1 @ X = x2``."""
    aa = _ns._array(x1)
    bb = _ns._array(x2)
    return SymbolicArray(tensor_ir.solve(aa.node, bb.node))


def linalg_eigvalsh(x: object, /) -> SymbolicArray:
    """Ascending eigenvalues of batched symmetrized real matrices."""
    arr = _ns._array(x)
    return SymbolicArray(tensor_ir.eigh_values(arr.node))


def linalg_eigh(x: object, /) -> tuple[SymbolicArray, SymbolicArray]:
    """Eigenvalues and canonical orthonormal eigenvectors of batched symmetric matrices."""
    arr = _ns._array(x)
    return (
        SymbolicArray(tensor_ir.eigh_values(arr.node)),
        SymbolicArray(tensor_ir.eigh_vectors(arr.node)),
    )


def linalg_inv(x: object, /) -> SymbolicArray:
    """Batched matrix inverse via dense linear solve against the identity matrix."""
    arr = _ns._array(x)
    n = arr.shape[-1]
    eye_vals = tuple(1 if r == c else 0 for r in range(n) for c in range(n))
    base_spec = TensorSpec(arr.node.spec.indices[-2:], dtype=arr.dtype, role="constant")
    eye_2d = tensor_ir.constant(eye_vals, base_spec)
    rank = arr.ndim
    eye = (
        eye_2d
        if rank == 2
        else tensor_ir.broadcast(eye_2d, arr.node.spec.indices, (rank - 2, rank - 1))
    )
    return SymbolicArray(tensor_ir.solve(arr.node, eye))


linalg = SimpleNamespace(
    cholesky=linalg_cholesky,
    cross=cross,
    diagonal=_ns.diagonal,
    eigh=linalg_eigh,
    eigvalsh=linalg_eigvalsh,
    inv=linalg_inv,
    matmul=_ns.matmul,
    matrix_norm=matrix_norm,
    matrix_transpose=_ns.matrix_transpose,
    outer=_ns.outer,
    solve=linalg_solve,
    tensordot=_ns.tensordot,
    trace=_ns.matrix_trace,
    triangular_solve=linalg_triangular_solve,
    vecdot=_ns.vecdot,
    vector_norm=vector_norm,
)

# Public 2025.12 functions exported onto namespace (excluding Python builtin names
# 'abs', 'all', 'any', 'bool' which namespace exposes via module __getattr__).
EXTENSION_EXPORTS: dict[str, object] = {
    "__array_api_version__": __array_api_version__,
    "__array_namespace_info__": __array_namespace_info__,
    "newaxis": newaxis,
    "pi": pi,
    "e": e,
    "inf": inf,
    "nan": nan,
    "int64": int64,
    "float32": float32,
    "float64": float64,
    "complex64": complex64,
    "complex128": complex128,
    "FInfo": FInfo,
    "ArrayNamespaceInfo": ArrayNamespaceInfo,
    "finfo": finfo,
    "isdtype": isdtype,
    "result_type": result_type,
    "can_cast": can_cast,
    "real": real,
    "imag": imag,
    "conj": conj,
    "angle": angle,
    "sign": sign,
    "signbit": signbit,
    "copysign": copysign,
    "tan": tan,
    "sinh": sinh,
    "cosh": cosh,
    "asin": asin,
    "acos": acos,
    "atan": atan,
    "asinh": asinh,
    "acosh": acosh,
    "atanh": atanh,
    "expm1": expm1,
    "log1p": log1p,
    "log2": log2,
    "log10": log10,
    "logaddexp": logaddexp,
    "hypot": hypot,
    "cbrt": cbrt,
    "rsqrt": rsqrt,
    "logical_xor": logical_xor,
    "isfinite": isfinite,
    "isnan": isnan,
    "isinf": isinf,
    "std": std,
    "count_nonzero": count_nonzero,
    "cumulative_sum": cumulative_sum,
    "cumulative_prod": cumulative_prod,
    "diff": diff,
    "linspace": linspace,
    "tril": tril,
    "triu": triu,
    "unstack": unstack,
    "meshgrid": meshgrid,
    "fft": fft,
    "linalg": linalg,
    "nn": nn,
    "random": random,
}

BUILTIN_SHADOWED_EXPORTS: dict[str, object] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool_dtype,
}
