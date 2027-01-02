"""Deferred symbolic integer-index expressions for Array API symbolic tracing."""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

import numpy as np

from generative_compiler.array_api.array import SymbolicArray

if typing.TYPE_CHECKING:
    import builtins

    from .tracer import ArrayApiTracer


@dataclass(frozen=True)
class _SymbolicIntStack:
    """Array-API-compatible axis-0 stack of symbolic ``int64`` control arrays.

    Because TensorIR restricts ``int64`` tensors to immutable inputs, stacking
    symbolic index vectors (such as ``edge_index = xp.stack((src, dst), axis=0)``)
    keeps each constituent array intact and returns it zero-copy on integer
    indexing (``edge_index[0]``, ``edge_index[1]``).
    """

    items: tuple[SymbolicArray | _DeferredIntGather, ...]
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.items[0]).__array_namespace__(
            api_version=api_version
        )

    def __getitem__(self, key: object) -> SymbolicArray | _DeferredIntGather:
        if isinstance(key, tuple):
            row, rest = key[0], key[1:]
            if isinstance(row, int) and all(
                s is Ellipsis or (isinstance(s, slice) and s == slice(None))
                for s in rest
            ):
                return self.items[row]
        elif isinstance(key, int):
            return self.items[key]
        raise IndexError(f"unsupported symbolic int64 stack selector: {key!r}")


def _is_int64_like(x: object) -> builtins.bool:
    return isinstance(
        x,
        (
            _DeferredIntGather,
            _DeferredIntSlice,
            _DeferredIntTile,
            _DeferredIntMasked,
            _DeferredIntStaticTake,
            _DeferredPairIndex,
        ),
    ) or (isinstance(x, SymbolicArray) and x.dtype == "int64")


def _compute_sliced_shape(shape: tuple[int, ...], key: object) -> tuple[int, ...]:
    """Compute exact NumPy-compatible output shape for ``arr[key]``."""
    dummy = np.empty(shape, dtype=np.int8)
    return tuple(int(d) for d in dummy[typing.cast("typing.Any", key)].shape)


class _IntExprMixin:
    """Array-API dunder forwarding for lazy ``int64`` control-array views."""

    @property
    def ndim(self) -> int:
        shape = typing.cast("tuple[int, ...]", typing.cast("typing.Any", self).shape)
        return len(shape)

    @property
    def size(self) -> int:
        shape = typing.cast("tuple[int, ...]", typing.cast("typing.Any", self).shape)
        return math.prod(shape)

    def _ns(self) -> ArrayApiTracer:
        return typing.cast(
            "ArrayApiTracer", typing.cast("typing.Any", self).__array_namespace__()
        )

    def __getitem__(self, key: object) -> typing.Any:
        return self._ns()._int_getitem(self, key)

    def __mul__(self, other: object) -> typing.Any:
        return self._ns().multiply(self, other)

    def __rmul__(self, other: object) -> typing.Any:
        return self._ns().multiply(other, self)

    def __add__(self, other: object) -> typing.Any:
        return self._ns().add(self, other)

    def __radd__(self, other: object) -> typing.Any:
        return self._ns().add(other, self)

    def __eq__(self, other: object) -> typing.Any:
        return self._ns().equal(self, other)

    def __ne__(self, other: object) -> typing.Any:
        return self._ns().not_equal(self, other)

    def __lt__(self, other: object) -> typing.Any:
        return self._ns().less(self, other)

    def __le__(self, other: object) -> typing.Any:
        return self._ns().less_equal(self, other)

    def __gt__(self, other: object) -> typing.Any:
        return self._ns().greater(self, other)

    def __ge__(self, other: object) -> typing.Any:
        return self._ns().greater_equal(self, other)


@dataclass(frozen=True, eq=False)
class DeferredIntGather(_IntExprMixin):
    """Lazy composition ``source[index]`` or shape view for int64 control arrays.

    Because TensorIR restricts ``int64`` tensors to immutable inputs, gathering
    a floating table by ``atype[src_idx]`` is lowered identically as
    ``take(take(table, atype), src_idx)`` without materializing an ``int64``
    intermediate. When ``index is None``, this represents a pure shape view
    (for example ``reshape(atype, (1, N))``).
    """

    source: object
    index: object | None
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        base = self.index if self.index is not None else self.source
        return typing.cast("typing.Any", base).__array_namespace__(
            api_version=api_version
        )


# Backwards-compatible alias for legacy callers importing ``_DeferredIntGather``.
_DeferredIntGather = DeferredIntGather


@dataclass(frozen=True, eq=False)
class _DeferredIntSlice(_IntExprMixin):
    """Lazy slice/newaxis view ``base[key]`` over an ``int64`` control array."""

    base: object
    key: object
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntTile(_IntExprMixin):
    """Lazy ``tile(base, reps)`` view over an ``int64`` control array."""

    base: object
    reps: tuple[int, ...]
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntStaticTake(_IntExprMixin):
    """Lazy static-index ``take(base, indices, axis=axis)`` over an ``int64`` control array."""

    base: object
    indices: tuple[int, ...]
    axis: int
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredIntMasked(_IntExprMixin):
    """Lazy ``-1``-masked ``int64`` control array carrying its symbolic validity mask."""

    base: object
    mask: SymbolicArray
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.base).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredBoolAsInt:
    """Lazy ``astype(bool_mask, int64/int32)`` sentinel for mask-clamping & metadata."""

    mask: SymbolicArray
    dtype: str = "int64"
    device: str = "cpu"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.mask.shape

    @property
    def ndim(self) -> int:
        return self.mask.ndim

    @property
    def size(self) -> int:
        return self.mask.size

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.mask).__array_namespace__(
            api_version=api_version
        )


@dataclass(frozen=True, eq=False)
class _DeferredPairIndex(_IntExprMixin):
    """Lazy flattened 2D int64 index ``i_idx * stride + j_idx`` for pair-table lookup.

    Lowers ``take(table_2d_flat, i * S + j, axis=0)`` directly to O(E)
    ``indexed_select(reshape(table, (S, S, ...)), ((0, i), (1, j)))`` without
    materializing int64 arithmetic intermediates in TensorIR.
    """

    i_idx: object
    j_idx: object | None
    stride: int
    shape: tuple[int, ...]
    dtype: str = "int64"
    device: str = "cpu"

    def __array_namespace__(self, *, api_version: str | None = None) -> object:
        return typing.cast("typing.Any", self.i_idx).__array_namespace__(
            api_version=api_version
        )
