"""Generic Array API 2025.12 symbolic tracer lowering array programs to TensorIR.

Array-API-compatible models and framework frontends (PyTorch FX, JAX Jaxpr,
TensorFlow GraphDef, or direct ``array_api_compat`` callers) bind
:class:`ArrayApiTracer` via :meth:`ArrayApiTracer.activate` to capture dynamic
``TensorIR`` graphs with automatic static-weight externalization.
"""

from __future__ import annotations

import builtins
import math
import threading
import typing
from contextlib import contextmanager
from fractions import Fraction

import numpy as np

from generative_compiler.array_api import namespace as ns
from generative_compiler.array_api.array import SymbolicArray
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    TensorSpec,
)
from generative_compiler.tensor import ir as tensor_ir

from ._symbolic_int import (
    DeferredIntGather as DeferredIntGather,
)
from ._symbolic_int import (
    _compute_sliced_shape as _compute_sliced_shape,
)
from ._symbolic_int import (
    _DeferredBoolAsInt as _DeferredBoolAsInt,
)
from ._symbolic_int import (
    _DeferredIntGather as _DeferredIntGather,
)
from ._symbolic_int import (
    _DeferredIntMasked as _DeferredIntMasked,
)
from ._symbolic_int import (
    _DeferredIntSlice as _DeferredIntSlice,
)
from ._symbolic_int import (
    _DeferredIntStaticTake as _DeferredIntStaticTake,
)
from ._symbolic_int import (
    _DeferredIntTile as _DeferredIntTile,
)
from ._symbolic_int import (
    _DeferredPairIndex as _DeferredPairIndex,
)
from ._symbolic_int import (
    _IntExprMixin as _IntExprMixin,
)
from ._symbolic_int import (
    _is_int64_like as _is_int64_like,
)
from ._symbolic_int import (
    _SymbolicIntStack as _SymbolicIntStack,
)

# Finite sentinel replacing ``-inf`` masks inside softmax/log-sum-exp so
# TensorIR's strict IEEE finite checks stay green while ``exp(-1e30) == 0``.
_FINITE_NEG_INF_F32 = -1.0e30
_FINITE_NEG_INF_F64 = -1.0e300

# Shared reentrant lock serializing global SymbolicArray / frontend helper
# monkey-patches across threads while allowing nested same-thread activation.
TRACE_PATCH_LOCK = threading.RLock()
_TRACE_PATCH_LOCK = TRACE_PATCH_LOCK
_MISSING = object()


def _norm_dtype(dtype: object, default: str = "float32") -> str:
    if dtype is None:
        return default
    if isinstance(dtype, str):
        if dtype in ("float32", "float64", "int64", "bool"):
            return dtype
        return np.dtype(dtype).name
    name = np.dtype(typing.cast("typing.Any", dtype)).name
    if name in ("int32", "int16", "int8", "uint8", "uint16", "uint32"):
        return "int64"
    return name


def _to_exact_scalar(value: object, dtype: str) -> Fraction | bool:
    if dtype == "bool":
        return builtins.bool(value)
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if not math.isfinite(fval):
            mag = -_FINITE_NEG_INF_F32 if dtype == "float32" else -_FINITE_NEG_INF_F64
            fval = -mag if fval < 0 else mag
        return Fraction(fval)
    if isinstance(value, np.integer):
        return Fraction(int(value))
    return Fraction(str(value))


def normalize_axis(ax: int, ndim: int) -> int:
    """Normalize a possibly negative axis index against ``ndim``."""
    return ax + ndim if ax < 0 else ax


def resolve_view_shape(
    in_shape: tuple[int, ...], target: typing.Sequence[int]
) -> tuple[int, ...]:
    """Resolve a reshape/view target shape containing at most one ``-1`` dimension."""
    total = math.prod(in_shape) if in_shape else 1
    out = [int(d) for d in target]
    neg_idx = [i for i, d in enumerate(out) if d == -1]
    if neg_idx:
        if len(neg_idx) != 1:
            raise ValueError(f"Only one -1 dimension allowed in view target {target}")
        known = math.prod(d for d in out if d != -1) if len(out) > 1 else 1
        out[neg_idx[0]] = total // known
    return tuple(out)


def anchor_filled_shape(
    tr: ArrayApiTracer,
    sym_zero_anchors: typing.Sequence[SymbolicArray],
    shape: tuple[int, ...],
    fill_val: typing.Any,
    dtype: str,
) -> SymbolicArray:
    """Create a filled tensor anchoring any traced dynamic dimension to its SymDim."""
    if dtype in ("float32", "float64"):
        for sym_z in sym_zero_anchors:
            dim_sz = sym_z.shape[0]
            if dim_sz in shape:
                ax = shape.index(dim_sz)
                z = sym_z if str(sym_z.dtype) == dtype else tr.astype(sym_z, dtype)
                view_shape = tuple(dim_sz if i == ax else 1 for i in range(len(shape)))
                base = tr.broadcast_to(tr.reshape(z, view_shape), shape)
                return base if float(fill_val) == 0.0 else (base + float(fill_val))
    return tr.full(shape, fill_val, dtype=dtype)


class _TracerLinalg:
    """Minimal Array API ``linalg`` namespace backed by :class:`ArrayApiTracer`."""

    def __init__(self, tracer: ArrayApiTracer) -> None:
        self._tracer = tracer

    def vector_norm(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
        ord: float = 2,
    ) -> SymbolicArray:
        if ord != 2:
            raise NotImplementedError(
                f"ArrayApiTracer.linalg.vector_norm only supports ord=2, got {ord!r}"
            )
        v = self._tracer._as_vibe(x)
        return self._tracer.sqrt(
            self._tracer.sum(self._tracer.square(v), axis=axis, keepdims=keepdims)
        )


class ArrayApiTracer:
    """Array API 2025.12 symbolic namespace capturing TensorIR + external weights.

    Parameters
    ----------
    weight_min_elements
        NumPy floating arrays with at least this many elements passed to
        :meth:`asarray` are externalized into ``self.weights`` as static
        TensorIR inputs rather than inlined as IR constant payloads.
    """

    __array_api_version__ = "2025.12"
    __name__ = "generative_compiler.array_api.tracer"

    bool = "bool"
    int64 = "int64"
    int32 = "int64"
    float32 = "float32"
    float64 = "float64"
    newaxis = None
    pi: float = math.pi
    e: float = math.e
    inf: float = math.inf
    nan: float = math.nan

    def __init__(self, *, weight_min_elements: int = 1) -> None:
        self.weight_min_elements = int(weight_min_elements)
        self.weights: dict[str, np.ndarray] = {}
        self._weight_cache: dict[tuple[int, str], SymbolicArray] = {}
        self._kept_refs: list[np.ndarray] = []
        self._const_int_arrays: dict[int, np.ndarray] = {}
        self._gather_aliases: dict[tuple[int, int], SymbolicArray] = {}
        self._prefix_slices: dict[tuple[int, int], SymbolicArray] = {}
        self._int_value_bounds: dict[int, int] = {}
        self._int_valid_masks: dict[int, SymbolicArray] = {}
        self._weight_counter = 0
        self.linalg = _TracerLinalg(self)

    def register_gather_alias(
        self,
        source: SymbolicArray,
        index: SymbolicArray,
        materialized: SymbolicArray,
    ) -> None:
        """Register an exact algebraic identity ``take(source, index, axis=0) == materialized``.

        Used for edge-graph inputs where ``atype[dst_idx] == dst_type_e`` and
        ``atype[src_idx] == src_type_e``, avoiding redundant indirect gathers
        and enabling O(E) 2D ``indexed_select`` on pair-type tables.
        """
        self._gather_aliases[(id(source.node), id(index.node))] = materialized

    def register_prefix_slice(self, src_extent: int, dst_idx: SymbolicArray) -> None:
        """Lower ``arr[..., :dst_len, ...]`` on an axis of extent ``src_extent`` to ``take(arr, dst_idx, axis)``.

        Allows dynamic ``(N, M)`` slicing (such as ``extended_coord[:, :nloc, :]``)
        to lower to ``runtime_indexed_select`` and differentiate cleanly via
        ``runtime_indexed_scatter_add`` without slicing a symbolic axis.
        """
        self._prefix_slices[(int(src_extent), int(dst_idx.shape[0]))] = dst_idx

    def _try_prefix_slice(self, arr: object, key: object) -> object | None:
        if not self._prefix_slices:
            return None
        shp = typing.cast("typing.Any", arr).shape
        keys = key if isinstance(key, tuple) else (key,)
        if any(_is_int64_like(k) for k in keys):
            return None
        expanded: list[object] = []
        n_ell = sum(1 for k in keys if k is Ellipsis)
        if n_ell > 1:
            return None
        n_real = sum(1 for k in keys if k is not None and k is not Ellipsis)
        for k in keys:
            if k is Ellipsis:
                expanded.extend([slice(None)] * (len(shp) - n_real))
            else:
                expanded.append(k)
        if n_real < len(shp) and n_ell == 0:
            expanded.extend([slice(None)] * (len(shp) - n_real))
        in_ax = 0
        out_ax = 0
        new_keys: list[object] = []
        takes: list[tuple[int, SymbolicArray]] = []
        for k in expanded:
            if k is None:
                new_keys.append(None)
                out_ax += 1
            elif isinstance(k, (int, np.integer)):
                new_keys.append(k)
                in_ax += 1
            elif isinstance(k, slice):
                if (
                    in_ax < len(shp)
                    and k.start in (None, 0)
                    and k.step in (None, 1)
                    and isinstance(k.stop, (int, np.integer))
                    and (int(shp[in_ax]), int(k.stop)) in self._prefix_slices
                ):
                    takes.append(
                        (out_ax, self._prefix_slices[(int(shp[in_ax]), int(k.stop))])
                    )
                    new_keys.append(slice(None))
                else:
                    new_keys.append(k)
                in_ax += 1
                out_ax += 1
            else:
                return None
        if not takes:
            return None
        res = arr
        if not all(isinstance(k, slice) and k == slice(None) for k in new_keys):
            res = typing.cast("typing.Any", arr)[tuple(new_keys)]
        for ax_t, idx_t in takes:
            res = self.take(res, idx_t, axis=ax_t)
        return res

    def register_input(
        self,
        name: str,
        shape: tuple[int, ...],
        *,
        dtype: str,
        differentiable: builtins.bool = False,
        axis_spaces: typing.Sequence[IndexSpace | None] | None = None,
        value_bound: int | None = None,
        valid_mask: SymbolicArray | None = None,
    ) -> SymbolicArray:
        """Create a named symbolic input tensor.

        Parameters
        ----------
        value_bound
            Optional static exclusive upper bound ``K`` for non-negative
            categorical ``int64`` inputs taking values in ``[0, K)``, enabling
            exact lowering of ``x == k`` / ``x < k`` / ``x >= k`` via LUT take.
        valid_mask
            Optional boolean mask input paired with a ``-1``-padded ``int64``
            index input whose runtime values have ``-1`` pre-clamped to ``0``.
        """
        indices: list[Index] = []
        for ax, ext in enumerate(shape):
            sp = axis_spaces[ax] if axis_spaces is not None else None
            if sp is None:
                sp = ns._generic_space(ext)
            indices.append(Index(f"axis_{ax}", sp))
        spec = TensorSpec(
            tuple(indices),
            dtype=_norm_dtype(dtype),
            role="parameter" if differentiable else "input",
            differentiable=differentiable,
        )
        sym = SymbolicArray(tensor_ir.input_tensor(name, spec))
        if value_bound is not None:
            self._int_value_bounds[id(sym.node)] = int(value_bound)
        if valid_mask is not None:
            self._int_valid_masks[id(sym.node)] = valid_mask
        return sym

    def _externalize_weight(self, arr: np.ndarray, dtype: str) -> SymbolicArray:
        key = (id(arr), dtype)
        cached = self._weight_cache.get(key)
        if cached is not None:
            return cached
        concrete = (
            np.asarray(arr, dtype=np.dtype(dtype))
            if arr.ndim == 0
            else np.ascontiguousarray(arr, dtype=np.dtype(dtype))
        )
        name = f"w_{self._weight_counter}"
        self._weight_counter += 1
        self.weights[name] = concrete
        # Keep the original array alive for the trace lifetime so Python cannot
        # recycle ``id(arr)`` onto a different temporary array and alias weights.
        self._kept_refs.append(arr)
        spec = TensorSpec(
            ns._generic_indices(tuple(int(d) for d in concrete.shape)),
            dtype=dtype,
            role="input",
            differentiable=False,
        )
        va = SymbolicArray(tensor_ir.input_tensor(name, spec))
        self._weight_cache[key] = va
        return va

    def _as_vibe(self, x: object, *, dtype: str | None = None) -> SymbolicArray:
        if isinstance(x, SymbolicArray):
            if dtype is not None and x.dtype != _norm_dtype(dtype):
                return ns.astype(x, _norm_dtype(dtype))
            return x
        return self.asarray(x, dtype=dtype)

    # --- Creation & conversion ---

    def asarray(
        self,
        obj: object,
        /,
        *,
        dtype: object = None,
        device: object = None,
        copy: builtins.bool | None = None,
    ) -> typing.Any:
        del device, copy
        if isinstance(
            obj,
            (
                _DeferredIntGather,
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntMasked,
                _DeferredIntStaticTake,
                _DeferredPairIndex,
                _DeferredBoolAsInt,
            ),
        ):
            if dtype is None or _norm_dtype(dtype) == "int64":
                return obj
            return self.astype(obj, dtype)
        if isinstance(obj, SymbolicArray):
            if dtype is not None:
                target = _norm_dtype(dtype)
                if target != obj.dtype:
                    return ns.astype(obj, target)
            return obj
        if isinstance(obj, (builtins.bool, np.bool_)):
            target = _norm_dtype(dtype, "bool")
            if target == "bool":
                return SymbolicArray(
                    tensor_ir.constant(
                        builtins.bool(obj), TensorSpec(dtype="bool", role="constant")
                    )
                )
            return SymbolicArray(
                tensor_ir.constant(
                    Fraction(1 if obj else 0), TensorSpec(dtype=target, role="constant")
                )
            )
        if isinstance(obj, (int, float, Fraction, np.integer, np.floating)):
            default_dt = (
                "int64"
                if isinstance(obj, (int, np.integer))
                else ("float32" if isinstance(obj, np.float32) else "float64")
            )
            target = _norm_dtype(dtype, default_dt)
            if target == "int64":
                arr = np.asarray(int(obj), dtype=np.int64)
                va = self._externalize_weight(arr, "int64")
                self._const_int_arrays[id(va.node)] = arr
                return va
            val = _to_exact_scalar(obj, target)
            return SymbolicArray(
                tensor_ir.constant(val, TensorSpec(dtype=target, role="constant"))
            )
        if isinstance(obj, (complex, np.complexfloating)):
            c = complex(obj)
            target_c = _norm_dtype(dtype) if dtype is not None else "complex128"
            real_dt = "float32" if target_c == "complex64" else "float64"
            return self.complex_compose(
                self.asarray(c.real, dtype=real_dt),
                self.asarray(c.imag, dtype=real_dt),
            )
        arr = np.asarray(obj)
        if dtype is not None:
            target = _norm_dtype(dtype)
        else:
            if arr.dtype == np.bool_:
                target = "bool"
            elif np.issubdtype(arr.dtype, np.integer):
                target = "int64"
            elif arr.dtype == np.complex64:
                target = "complex64"
            elif np.issubdtype(arr.dtype, np.complexfloating):
                target = "complex128"
            elif arr.dtype == np.float32:
                target = "float32"
            else:
                target = "float64"
        if target in ("complex64", "complex128"):
            real_dt = "float32" if target == "complex64" else "float64"
            c_arr = np.asarray(arr, dtype=np.dtype(target))
            return self.complex_compose(
                self.asarray(np.ascontiguousarray(c_arr.real), dtype=real_dt),
                self.asarray(np.ascontiguousarray(c_arr.imag), dtype=real_dt),
            )
        concrete = (
            np.asarray(arr, dtype=np.dtype(target))
            if arr.ndim == 0
            else np.ascontiguousarray(arr, dtype=np.dtype(target))
        )
        if target == "int64":
            va = self._externalize_weight(concrete, "int64")
            self._const_int_arrays[id(va.node)] = concrete
            return va
        if concrete.ndim == 0:
            val = _to_exact_scalar(concrete.item(), target)
            return SymbolicArray(
                tensor_ir.constant(val, TensorSpec(dtype=target, role="constant"))
            )
        if (
            target in ("float32", "float64")
            and concrete.size >= self.weight_min_elements
        ):
            return self._externalize_weight(concrete, target)
        vals = tuple(_to_exact_scalar(v, target) for v in concrete.ravel().tolist())
        spec = TensorSpec(
            ns._generic_indices(tuple(int(d) for d in concrete.shape)),
            dtype=target,
            role="constant",
        )
        return SymbolicArray(tensor_ir.constant(vals, spec))

    def astype(
        self,
        x: object,
        dtype: object,
        /,
        *,
        copy: builtins.bool = True,
        device: object = None,
    ) -> typing.Any:
        del device
        target = _norm_dtype(dtype)
        if isinstance(x, _DeferredBoolAsInt):
            if target == "int64":
                return x
            return self.astype(x.mask, target)
        if isinstance(
            x,
            (
                _DeferredPairIndex,
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntMasked,
                _DeferredIntStaticTake,
            ),
        ):
            if target == "int64":
                return x
            if isinstance(x, _DeferredIntSlice) and target == "bool":
                return self.astype(x.base, "bool")[x.key]
            if isinstance(x, _DeferredIntTile) and target == "bool":
                return self.tile(self.astype(x.base, "bool"), x.reps)
            if isinstance(x, _DeferredIntMasked) and target == "bool":
                return self.logical_and(x.mask, self.astype(x.base, "bool"))
            raise TypeError(f"cannot cast deferred int64 view to {target!r}")
        if isinstance(x, _DeferredIntGather):
            if target == "int64":
                return x
            if (
                isinstance(x.source, SymbolicArray)
                and id(x.source.node) in self._const_int_arrays
            ):
                tbl = self._const_int_arrays[id(x.source.node)]
                if target == "bool":
                    if not np.any(tbl):
                        return self.zeros(x.shape, dtype="bool")
                    if np.all(tbl):
                        return self.ones(x.shape, dtype="bool")
                    f_tbl = self.asarray(tbl.astype(np.float32), dtype="float32")
                    gathered = self.take(f_tbl, x.index, axis=0)
                    return self.reshape(self.not_equal(gathered, 0.0), x.shape)
                if target in ("float32", "float64"):
                    f_tbl = self.asarray(tbl.astype(np.dtype(target)), dtype=target)
                    return self.reshape(self.take(f_tbl, x.index, axis=0), x.shape)
            raise TypeError("cannot cast deferred int64 gather to non-int64")
        val = self._as_vibe(x)
        if val.dtype == target:
            return val
        if target in ("complex64", "complex128") and val.dtype in (
            "float32",
            "float64",
            "complex64",
            "complex128",
        ):
            return SymbolicArray(tensor_ir.cast(val.node, target))
        if val.dtype in ("complex64", "complex128") and target in (
            "float32",
            "float64",
        ):
            re = tensor_ir.real_part(val.node)
            return SymbolicArray(
                re if re.spec.dtype == target else tensor_ir.cast(re, target)
            )
        if val.dtype == "bool" and target == "int64":
            return _DeferredBoolAsInt(val)
        if val.dtype == "bool" and target in ("float32", "float64"):
            one = ns.full(val.shape, Fraction(1), dtype=target)
            zero = ns.full(val.shape, Fraction(0), dtype=target)
            return ns.where(val, one, zero)
        if val.dtype in ("float32", "float64") and target == "bool":
            zero = ns.full(val.shape, Fraction(0), dtype=val.dtype)
            return ns.not_equal(val, zero)
        if val.dtype == "int64" and target == "int64":
            return val
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(self._const_int_arrays[id(val.node)], dtype=target)
        return ns.astype(val, target, copy=copy)

    def full(
        self,
        shape: int | tuple[int, ...],
        fill_value: object,
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        del device
        shp = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
        if dtype is None:
            if isinstance(fill_value, (builtins.bool, np.bool_)):
                target = "bool"
            elif isinstance(fill_value, (int, np.integer)):
                target = "int64"
            else:
                target = "float32"
        else:
            target = _norm_dtype(dtype)
        if target == "int64":
            arr = np.full(
                shp, int(typing.cast("typing.Any", fill_value)), dtype=np.int64
            )
            va = self._externalize_weight(arr, "int64")
            self._const_int_arrays[id(va.node)] = arr
            return va
        scalar = _to_exact_scalar(fill_value, target)
        return ns.full(shp, scalar, dtype=target)

    def zeros(
        self,
        shape: int | tuple[int, ...],
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        target = _norm_dtype(dtype, "float32")
        return self.full(
            shape, False if target == "bool" else 0, dtype=target, device=device
        )

    def ones(
        self,
        shape: int | tuple[int, ...],
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        target = _norm_dtype(dtype, "float32")
        return self.full(
            shape, True if target == "bool" else 1, dtype=target, device=device
        )

    def full_like(
        self,
        x: object,
        /,
        fill_value: object,
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        if _is_int64_like(x):
            target = "int64" if dtype is None else _norm_dtype(dtype)
            shp = typing.cast("typing.Any", x).shape
            return self.full(shp, fill_value, dtype=target, device=device)
        val = self._as_vibe(x)
        target = val.dtype if dtype is None else _norm_dtype(dtype)
        return self.full(val.shape, fill_value, dtype=target, device=device)

    def zeros_like(
        self, x: object, /, *, dtype: object = None, device: object = None
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        target = val.dtype if dtype is None else _norm_dtype(dtype)
        return self.zeros(val.shape, dtype=target, device=device)

    def ones_like(
        self, x: object, /, *, dtype: object = None, device: object = None
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        target = val.dtype if dtype is None else _norm_dtype(dtype)
        return self.ones(val.shape, dtype=target, device=device)

    def arange(
        self,
        start: object,
        /,
        stop: object = None,
        step: object = 1,
        *,
        dtype: object = None,
        device: object = None,
    ) -> SymbolicArray:
        del device
        if stop is None:
            start, stop = 0, start
        arr = np.arange(
            typing.cast("typing.Any", start),
            typing.cast("typing.Any", stop),
            typing.cast("typing.Any", step),
        )
        target = _norm_dtype(
            dtype, "int64" if np.issubdtype(arr.dtype, np.integer) else "float32"
        )
        return self.asarray(arr, dtype=target)

    def finfo(self, type_: object, /) -> np.finfo:
        return np.finfo(np.dtype(_norm_dtype(type_)))

    def isdtype(self, dtype: object, kind: object) -> builtins.bool:
        name = _norm_dtype(dtype)
        if isinstance(kind, tuple):
            return any(self.isdtype(name, k) for k in kind)
        if kind == "real floating":
            return name in ("float32", "float64")
        if kind == "integral":
            return name == "int64"
        if kind == "bool":
            return name == "bool"
        if kind == "numeric":
            return name in ("float32", "float64", "int64")
        return name == _norm_dtype(kind)

    def result_type(self, *arrays_and_dtypes: object) -> str:
        names = [
            _norm_dtype(v.dtype if isinstance(v, SymbolicArray) else v)
            for v in arrays_and_dtypes
            if not isinstance(v, (int, float))
        ]
        if "float64" in names:
            return "float64"
        if "float32" in names:
            return "float32"
        if "int64" in names:
            return "int64"
        return "bool"

    # --- Elementwise arithmetic & math ---

    def _binary(
        self, fn: typing.Callable[..., SymbolicArray], x1: object, x2: object
    ) -> SymbolicArray:
        # Handle constant int64 arithmetic on CPU (e.g. static index math) cleanly.
        if (
            isinstance(x1, SymbolicArray)
            and x1.dtype == "int64"
            and id(x1.node) in self._const_int_arrays
            and not isinstance(x2, SymbolicArray)
        ):
            pass
        if isinstance(x1, SymbolicArray) and isinstance(
            x2, (int, float, np.floating, np.integer)
        ):
            return fn(x1, _to_exact_scalar(x2, x1.dtype))
        if isinstance(x2, SymbolicArray) and isinstance(
            x1, (int, float, np.floating, np.integer)
        ):
            return fn(_to_exact_scalar(x1, x2.dtype), x2)
        return fn(self._as_vibe(x1), self._as_vibe(x2))

    def _const_int_scalar(self, x: object) -> int | None:
        """Return integer scalar if ``x`` is a Python/NumPy int or constant int64 array."""
        if isinstance(x, (int, np.integer)) and not isinstance(x, builtins.bool):
            return int(x)
        if isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays:
            arr = self._const_int_arrays[id(x.node)]
            if arr.size == 1 or np.all(arr == arr.flat[0]):
                return int(arr.flat[0])
        return None

    def _int_value_bound(self, x: object) -> int | None:
        """Return known static exclusive upper bound ``K`` for non-negative int64 ``x``."""
        if isinstance(x, SymbolicArray):
            if id(x.node) in self._int_value_bounds:
                return self._int_value_bounds[id(x.node)]
            if id(x.node) in self._const_int_arrays:
                arr = self._const_int_arrays[id(x.node)]
                if arr.size > 0 and int(np.min(arr)) >= 0:
                    return int(np.max(arr)) + 1
            return None
        if isinstance(x, _DeferredIntGather):
            return self._int_value_bound(x.source)
        if isinstance(
            x,
            (
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntMasked,
                _DeferredIntStaticTake,
            ),
        ):
            return self._int_value_bound(x.base)
        return None

    def _int_valid_mask(self, x: object) -> SymbolicArray | None:
        """Return symbolic boolean validity mask (entries ``!= -1`` / ``>= 0``) for int64 ``x``."""
        if isinstance(x, SymbolicArray):
            return self._int_valid_masks.get(id(x.node))
        if isinstance(x, _DeferredIntMasked):
            return x.mask
        if isinstance(x, _DeferredIntGather):
            if x.index is None:
                m = self._int_valid_mask(x.source)
                return self.reshape(m, x.shape) if m is not None else None
            ms = self._int_valid_mask(x.source)
            mi = self._int_valid_mask(x.index)
            if ms is not None:
                mg = self.reshape(self.take(ms, x.index, axis=0), x.shape)
                return (
                    self.logical_and(mg, self.reshape(mi, x.shape))
                    if mi is not None
                    else mg
                )
            return self.reshape(mi, x.shape) if mi is not None else None
        if isinstance(x, _DeferredIntSlice):
            m = self._int_valid_mask(x.base)
            return typing.cast("typing.Any", m)[x.key] if m is not None else None
        if isinstance(x, _DeferredIntTile):
            m = self._int_valid_mask(x.base)
            return self.tile(m, x.reps) if m is not None else None
        if isinstance(x, _DeferredIntStaticTake):
            m = self._int_valid_mask(x.base)
            return (
                typing.cast("SymbolicArray", self.take(m, x.indices, axis=x.axis))
                if m is not None
                else None
            )
        return None

    def _int_getitem(self, x: object, key: object) -> object:
        """Lazy slice/newaxis/gather indexing on any ``int64`` control array."""
        if _is_int64_like(key):
            return self.take(x, key, axis=0)
        if isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays:
            sub = self._const_int_arrays[id(x.node)][typing.cast("typing.Any", key)]
            return self.asarray(np.asarray(sub, dtype=np.int64), dtype="int64")
        shp = typing.cast("typing.Any", x).shape
        # Handle fancy indexing on single-batch int64 array: arr[zeros_b, idx_arr]
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and len(shp) == 2
            and shp[0] == 1
            and isinstance(key[0], SymbolicArray)
            and id(key[0].node) in self._const_int_arrays
            and np.all(self._const_int_arrays[id(key[0].node)] == 0)
            and _is_int64_like(key[1])
        ):
            src_1d = self.reshape(x, (int(shp[1]),))
            idx_obj = key[1]
            idx_shp = typing.cast("typing.Any", idx_obj).shape
            return _DeferredIntGather(source=src_1d, index=idx_obj, shape=idx_shp)
        pref = self._try_prefix_slice(x, key)
        if pref is not None:
            return pref
        out_shape = _compute_sliced_shape(shp, key)
        keys = key if isinstance(key, tuple) else (key,)
        if out_shape == shp and all(
            k is Ellipsis or (isinstance(k, slice) and k == slice(None)) for k in keys
        ):
            return x
        if all(
            k is None or k is Ellipsis or (isinstance(k, slice) and k == slice(None))
            for k in keys
        ):
            return self.reshape(x, out_shape)
        return _DeferredIntSlice(base=x, key=key, shape=out_shape)

    def _int_compare(self, op: str, x1: object, x2: object) -> SymbolicArray:
        """Lower ``int64`` control-array comparisons against integer constants."""
        c1 = self._const_int_scalar(x1)
        c2 = self._const_int_scalar(x2)
        if c1 is not None and c2 is not None:
            fn_map = {
                "eq": c1 == c2,
                "ne": c1 != c2,
                "lt": c1 < c2,
                "le": c1 <= c2,
                "gt": c1 > c2,
                "ge": c1 >= c2,
            }
            return self.asarray(fn_map[op], dtype="bool")
        if c2 is None and c1 is not None:
            flip = {
                "eq": "eq",
                "ne": "ne",
                "lt": "gt",
                "le": "ge",
                "gt": "lt",
                "ge": "le",
            }
            return self._int_compare(flip[op], x2, c1)
        assert c2 is not None
        shp = typing.cast("typing.Any", x1).shape
        vm = self._int_valid_mask(x1)
        bound = self._int_value_bound(x1)

        if (
            (op == "ge" and c2 == 0)
            or (op == "ne" and c2 == -1)
            or (op == "gt" and c2 == -1)
        ):
            return vm if vm is not None else self.ones(shp, dtype="bool")
        if (
            (op == "lt" and c2 == 0)
            or (op == "eq" and c2 == -1)
            or (op == "le" and c2 == -1)
        ):
            return (
                self.logical_not(vm)
                if vm is not None
                else self.zeros(shp, dtype="bool")
            )

        if bound is not None:
            k_arr = np.arange(bound, dtype=np.int64)
            cmp_map = {
                "eq": k_arr == c2,
                "ne": k_arr != c2,
                "lt": k_arr < c2,
                "le": k_arr <= c2,
                "gt": k_arr > c2,
                "ge": k_arr >= c2,
            }
            lut = cmp_map[op]
            if np.all(lut):
                res = self.ones(shp, dtype="bool")
            elif not np.any(lut):
                res = self.zeros(shp, dtype="bool")
            else:
                f_lut = self.asarray(lut.astype(np.float32), dtype="float32")
                gathered = self.take(f_lut, x1, axis=0)
                assert isinstance(gathered, SymbolicArray)
                res = self.greater(self.reshape(gathered, shp), 0.5)
            if vm is not None:
                neg_val = {
                    "eq": -1 == c2,
                    "ne": -1 != c2,
                    "lt": -1 < c2,
                    "le": -1 <= c2,
                    "gt": -1 > c2,
                    "ge": -1 >= c2,
                }[op]
                return (
                    self.logical_or(self.logical_not(vm), res)
                    if neg_val
                    else self.logical_and(vm, res)
                )
            return res

        raise ValueError(
            f"unsupported int64 comparison {op!r} against {c2} without registered value_bound or valid_mask"
        )

    def add(self, x1: object, x2: object, /) -> typing.Any:
        if (
            isinstance(x1, _DeferredPairIndex)
            and x1.j_idx is None
            and _is_int64_like(x2)
        ):
            return _DeferredPairIndex(
                i_idx=x1.i_idx, j_idx=x2, stride=x1.stride, shape=x1.shape
            )
        if (
            isinstance(x2, _DeferredPairIndex)
            and x2.j_idx is None
            and _is_int64_like(x1)
        ):
            return _DeferredPairIndex(
                i_idx=x2.i_idx, j_idx=x1, stride=x2.stride, shape=x2.shape
            )
        return self._binary(ns.add, x1, x2)

    def subtract(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.subtract, x1, x2)

    def multiply(self, x1: object, x2: object, /) -> typing.Any:
        if _is_int64_like(x1) and (
            isinstance(x2, _DeferredBoolAsInt)
            or (isinstance(x2, SymbolicArray) and x2.dtype == "bool")
        ):
            m = x2.mask if isinstance(x2, _DeferredBoolAsInt) else x2
            return _DeferredIntMasked(
                base=x1.base if isinstance(x1, _DeferredIntMasked) else x1,
                mask=m,
                shape=typing.cast("typing.Any", x1).shape,
            )
        if _is_int64_like(x2) and (
            isinstance(x1, _DeferredBoolAsInt)
            or (isinstance(x1, SymbolicArray) and x1.dtype == "bool")
        ):
            m = x1.mask if isinstance(x1, _DeferredBoolAsInt) else x1
            return _DeferredIntMasked(
                base=x2.base if isinstance(x2, _DeferredIntMasked) else x2,
                mask=m,
                shape=typing.cast("typing.Any", x2).shape,
            )
        if _is_int64_like(x1) and isinstance(x2, (int, np.integer)):
            return _DeferredPairIndex(
                i_idx=x1,
                j_idx=None,
                stride=int(x2),
                shape=typing.cast("typing.Any", x1).shape,
            )
        if _is_int64_like(x2) and isinstance(x1, (int, np.integer)):
            return _DeferredPairIndex(
                i_idx=x2,
                j_idx=None,
                stride=int(x1),
                shape=typing.cast("typing.Any", x2).shape,
            )
        return self._binary(ns.multiply, x1, x2)

    def divide(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.divide, x1, x2)

    def negative(self, x: object, /) -> SymbolicArray:
        return ns.negative(self._as_vibe(x))

    def positive(self, x: object, /) -> SymbolicArray:
        return ns.positive(self._as_vibe(x))

    def abs(self, x: object, /) -> SymbolicArray:
        v = self._as_vibe(x)
        return ns.where(ns.greater_equal(v, Fraction(0)), v, ns.negative(v))

    def square(self, x: object, /) -> SymbolicArray:
        v = self._as_vibe(x)
        return ns.multiply(v, v)

    def pow(self, x1: object, x2: object, /) -> SymbolicArray:
        v = self._as_vibe(x1)
        if isinstance(x2, (int, np.integer)) and 0 <= int(x2) <= 16:
            n = int(x2)
            if n == 0:
                # Preserve dynamic shape dependency (and any named axis_spaces)
                # on v with exact zero derivative; integer/boolean inputs have no
                # real gradient and cannot use stop_gradient or int64 constants.
                if v.dtype not in ("float32", "float64", "complex64", "complex128"):
                    return self.ones(v.shape, dtype=v.dtype)
                zero_c = tensor_ir.broadcast(
                    tensor_ir.constant(
                        Fraction(0), TensorSpec(dtype=v.dtype, role="constant")
                    ),
                    v.node.spec.indices,
                    (),
                )
                one_c = tensor_ir.broadcast(
                    tensor_ir.constant(
                        Fraction(1), TensorSpec(dtype=v.dtype, role="constant")
                    ),
                    v.node.spec.indices,
                    (),
                )
                return SymbolicArray(
                    tensor_ir.add(
                        tensor_ir.multiply(tensor_ir.stop_gradient(v.node), zero_c),
                        one_c,
                    )
                )
            if n == 1:
                return v
            acc: SymbolicArray | None = None
            base = v
            while n > 0:
                if n & 1:
                    acc = base if acc is None else ns.multiply(acc, base)
                n >>= 1
                if n > 0:
                    base = ns.multiply(base, base)
            assert acc is not None
            return acc
        if isinstance(x2, SymbolicArray):
            if x2.dtype == "bool":
                raise TypeError("pow exponent must be numeric, not bool")
            # Constant 0-D int64 exponent tracked in _const_int_arrays.
            if (
                x2.dtype == "int64"
                and x2.shape == ()
                and id(x2.node) in self._const_int_arrays
            ):
                return self.pow(v, int(self._const_int_arrays[id(x2.node)].item()))
            if x2.dtype == "int64":
                raise TypeError("runtime int64 pow exponent is unsupported")
            # Constant 0-D real floating exponent: promote base if needed and route
            # small integer values through repeated squaring so negative/zero/complex
            # bases remain valid.
            if (
                x2.node.op == "constant"
                and x2.node.spec.shape == ()
                and x2.dtype in ("float32", "float64")
                and len(x2.node.attrs.get("values", ())) == 1
            ):
                if x2.dtype == "float64":
                    if v.dtype == "float32":
                        v = self.astype(v, "float64")
                    elif v.dtype == "complex64":
                        v = self.astype(v, "complex128")
                num, den = x2.node.attrs["values"][0]
                if den == 1 and 0 <= num <= 16:
                    return self.pow(v, int(num))
                if den == 1 and -16 <= num < 0:
                    denom = self.pow(v, int(-num))
                    one_scalar = tensor_ir.constant(
                        Fraction(1), TensorSpec(dtype=denom.dtype, role="constant")
                    )
                    one_c = (
                        one_scalar
                        if not denom.node.spec.indices
                        else tensor_ir.broadcast(
                            one_scalar, denom.node.spec.indices, ()
                        )
                    )
                    return SymbolicArray(tensor_ir.divide(one_c, denom.node))
                return self.pow(v, Fraction(num, den))
            # Runtime tensor exponent: widen real base precision before log(v)
            # (tensor_ir.log requires real floating inputs), then cast log_v and x2
            # to the promoted target dtype so mixed dtypes and named IndexSpaces work.
            # Lowers via exp(x2 * log(v)) (requires strictly positive real base v > 0;
            # supports forward and reverse symbolic AD).
            dts = {v.dtype, x2.dtype}
            if dts & {"complex64", "complex128"}:
                target_dt = (
                    "complex128" if (dts & {"float64", "complex128"}) else "complex64"
                )
            else:
                target_dt = "float64" if "float64" in dts else "float32"
            if v.dtype == "float32" and target_dt in ("float64", "complex128"):
                v = self.astype(v, "float64")
            log_v = self.log(v)
            if log_v.dtype != target_dt:
                log_v = self.astype(log_v, target_dt)
            if x2.dtype != target_dt:
                x2 = self.astype(x2, target_dt)
            return self.exp(self.multiply(x2, log_v))
        return ns.pow(v, _to_exact_scalar(x2, v.dtype))

    def exp(self, x: object, /) -> SymbolicArray:
        return ns.exp(self._as_vibe(x))

    def log(self, x: object, /) -> SymbolicArray:
        return ns.log(self._as_vibe(x))

    def log1p(self, x: object, /) -> SymbolicArray:
        return self.log(self.add(1.0, x))

    def logaddexp(self, x1: object, x2: object, /) -> SymbolicArray:
        """Overflow-safe differentiable ``log(exp(x1) + exp(x2))`` (Array API 2023.12+)."""
        a = self._as_vibe(x1)
        b = self._as_vibe(x2)
        m = self.maximum(a, b)
        return self.add(
            m, self.log1p(self.exp(self.negative(self.abs(self.subtract(a, b)))))
        )

    def asinh(self, x: object, /) -> SymbolicArray:
        """Numerically stable differentiable inverse hyperbolic sine (Array API 2022.12+)."""
        v = self._as_vibe(x)
        r = self.sqrt(self.add(self.multiply(v, v), 1.0))
        return self.where(
            self.greater_equal(v, 0.0),
            self.log(self.add(v, r)),
            self.negative(self.log(self.add(self.negative(v), r))),
        )

    def arcsinh(self, x: object, /) -> SymbolicArray:
        """NumPy-compatible alias for :meth:`asinh`."""
        return self.asinh(x)

    def _as7126_pos_erfc(self, ax: SymbolicArray) -> SymbolicArray:
        """Abramowitz-Stegun 7.1.26 approximation of ``erfc(ax)`` for ``ax >= 0``.

        Evaluates ``(poly(t) * t) * exp(-ax^2)`` directly with max absolute error
        ``< 1.5e-7`` on ``[0, inf)`` and without catastrophic cancellation in the
        positive tail of ``erfc``.
        """
        t = self.divide(1.0, self.add(1.0, self.multiply(0.3275911, ax)))
        poly = self.add(
            self.multiply(
                self.add(
                    self.multiply(
                        self.add(
                            self.multiply(
                                self.add(
                                    self.multiply(1.061405429, t),
                                    -1.453152027,
                                ),
                                t,
                            ),
                            1.421413741,
                        ),
                        t,
                    ),
                    -0.284496736,
                ),
                t,
            ),
            0.254829592,
        )
        return self.multiply(
            self.multiply(poly, t),
            self.exp(self.negative(self.multiply(ax, ax))),
        )

    def erf(self, x: object, /) -> SymbolicArray:
        """Error function via Abramowitz-Stegun 7.1.26 (max abs error < 1.5e-7).

        Lowered purely through TensorIR primitives (``add``, ``multiply``,
        ``divide``, ``exp``, ``where``) so ``torch_fx`` (``aten.erf.default``)
        and ``jax_jaxpr`` (``erf``) work across CPU/CUDA/WASM backends without a
        bespoke erf IR op. Note that the approximation uses ``where(x >= 0, ...)``
        so direct TensorIR AD requires ``allow_comparison_where=True`` (1st order)
        and ``allow_higher_order_where=True`` (2nd order), and ``erf(0.0)`` has a
        ~1e-9 polynomial residual.
        """
        v = self._as_vibe(x)
        nonneg = self.greater_equal(v, 0.0)
        ax = self.where(nonneg, v, self.negative(v))
        pos_erfc = self._as7126_pos_erfc(ax)
        pos_erf = self.subtract(1.0, pos_erfc)
        return self.where(nonneg, pos_erf, self.negative(pos_erf))

    def erfc(self, x: object, /) -> SymbolicArray:
        """Complementary error function via direct A&S 7.1.26 tail evaluation.

        For ``x >= 0``, returns ``_as7126_pos_erfc(x)`` directly rather than
        ``1 - erf(x)`` to avoid catastrophic cancellation in the positive tail;
        for ``x < 0``, returns ``2 - _as7126_pos_erfc(-x)``.
        """
        v = self._as_vibe(x)
        nonneg = self.greater_equal(v, 0.0)
        ax = self.where(nonneg, v, self.negative(v))
        pos_erfc = self._as7126_pos_erfc(ax)
        return self.where(nonneg, pos_erfc, self.subtract(2.0, pos_erfc))

    def cumulative_sum(
        self,
        x: object,
        /,
        *,
        axis: int | None = None,
        dtype: object = None,
        include_initial: builtins.bool = False,
    ) -> typing.Any:
        """Prefix sum along ``axis`` (Array API 2024.12+).

        Constant integer arrays fold directly at trace time; floating arrays lower
        via a static lower-triangular contraction so both forward and AD stay exact.
        """
        if isinstance(x, np.ndarray) or (
            isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays
        ):
            arr = x if isinstance(x, np.ndarray) else self._const_int_arrays[id(x.node)]
            ax = 0 if axis is None else (axis + arr.ndim if axis < 0 else axis)
            out = np.cumsum(arr, axis=ax)
            if include_initial:
                pad_shape = list(out.shape)
                pad_shape[ax] = 1
                out = np.concatenate(
                    [np.zeros(pad_shape, dtype=out.dtype), out], axis=ax
                )
            target_dt = _norm_dtype(dtype) if dtype is not None else str(out.dtype)
            return self.asarray(out, dtype=target_dt)
        v = self._as_vibe(x)
        if dtype is not None:
            v = self.astype(v, dtype)
        if v.ndim == 0:
            v = self.reshape(v, (1,))
        ax = 0 if axis is None else (axis + v.ndim if axis < 0 else axis)
        n = int(v.shape[ax])
        tril = np.tril(np.ones((n, n), dtype=np.dtype(v.dtype)))
        tril_sym = self.asarray(tril, dtype=v.dtype)
        # Contract axis `ax` against lower-triangular matrix: out[..., i, ...] = sum_{j<=i} v[..., j, ...].
        if v.ndim == 1:
            out_v = self.matmul(tril_sym, v)
        else:
            perm = [i for i in range(v.ndim) if i != ax] + [ax]
            inv_perm = [0] * v.ndim
            for dst_i, src_i in enumerate(perm):
                inv_perm[src_i] = dst_i
            vt = self.permute_dims(v, tuple(perm))
            # (..., n) @ (n, n)^T = (..., n)
            triu_sym = self.asarray(tril.T.copy(), dtype=v.dtype)
            out_v = self.permute_dims(self.matmul(vt, triu_sym), tuple(inv_perm))
        if include_initial:
            z_shape = tuple(1 if i == ax else int(d) for i, d in enumerate(out_v.shape))
            out_v = self.concat(
                (self.zeros(z_shape, dtype=out_v.dtype), out_v), axis=ax
            )
        return out_v

    def sqrt(self, x: object, /) -> SymbolicArray:
        return ns.sqrt(self._as_vibe(x))

    def sin(self, x: object, /) -> SymbolicArray:
        return ns.sin(self._as_vibe(x))

    def cos(self, x: object, /) -> SymbolicArray:
        return ns.cos(self._as_vibe(x))

    def tanh(self, x: object, /) -> SymbolicArray:
        return ns.tanh(self._as_vibe(x))

    def floor(self, x: object, /) -> SymbolicArray:
        return ns.floor(self._as_vibe(x))

    def round(self, x: object, /) -> SymbolicArray:
        return ns.round(self._as_vibe(x))

    def remainder(self, x1: object, x2: object, /) -> SymbolicArray:
        a = self._as_vibe(x1)
        b = self._as_vibe(x2)
        return a - b * self.floor(a / b)

    def atan2(self, x1: object, x2: object, /) -> SymbolicArray:
        return ns.atan2(self._as_vibe(x1), self._as_vibe(x2))

    def real(self, x: object, /) -> SymbolicArray:
        arr = self._as_vibe(x)
        return (
            SymbolicArray(tensor_ir.real_part(arr.node))
            if arr.node.spec.is_complex
            else arr
        )

    def imag(self, x: object, /) -> SymbolicArray:
        arr = self._as_vibe(x)
        if arr.node.spec.is_complex:
            return SymbolicArray(tensor_ir.imag_part(arr.node))
        return self.zeros(arr.shape, dtype=arr.dtype)

    def conj(self, x: object, /) -> SymbolicArray:
        arr = self._as_vibe(x)
        return (
            SymbolicArray(tensor_ir.conjugate(arr.node))
            if arr.node.spec.is_complex
            else arr
        )

    def complex_compose(self, re: object, im: object, /) -> SymbolicArray:
        return SymbolicArray(
            tensor_ir.complex_compose(self._as_vibe(re).node, self._as_vibe(im).node)
        )

    def fft(
        self,
        x: object,
        /,
        *,
        axes: typing.Sequence[int] | None = None,
        norm: str = "backward",
    ) -> SymbolicArray:
        arr = self._as_vibe(x)
        return SymbolicArray(tensor_ir.fft(arr.node, axes=axes, norm=norm))

    def ifft(
        self,
        x: object,
        /,
        *,
        axes: typing.Sequence[int] | None = None,
        norm: str = "backward",
    ) -> SymbolicArray:
        arr = self._as_vibe(x)
        return SymbolicArray(tensor_ir.ifft(arr.node, axes=axes, norm=norm))

    def cholesky(self, a: object, /) -> SymbolicArray:
        return SymbolicArray(tensor_ir.cholesky(self._as_vibe(a).node))

    def triangular_solve(
        self,
        a: object,
        b: object,
        /,
        *,
        lower: builtins.bool = True,
        transpose_a: builtins.bool = False,
        unit_diagonal: builtins.bool = False,
    ) -> SymbolicArray:
        return SymbolicArray(
            tensor_ir.triangular_solve(
                self._as_vibe(a).node,
                self._as_vibe(b).node,
                lower=lower,
                transpose_a=transpose_a,
                unit_diagonal=unit_diagonal,
            )
        )

    def solve(self, a: object, b: object, /) -> SymbolicArray:
        return SymbolicArray(
            tensor_ir.solve(self._as_vibe(a).node, self._as_vibe(b).node)
        )

    def eigh_values(self, a: object, /) -> SymbolicArray:
        return SymbolicArray(tensor_ir.eigh_values(self._as_vibe(a).node))

    def eigh_vectors(self, a: object, /) -> SymbolicArray:
        return SymbolicArray(tensor_ir.eigh_vectors(self._as_vibe(a).node))

    def conv_nd(
        self,
        x: object,
        w: object,
        /,
        *,
        strides: int | typing.Sequence[int] = 1,
        padding: int | typing.Sequence[int | tuple[int, int]] = 0,
        dilations: int | typing.Sequence[int] = 1,
    ) -> SymbolicArray:
        return SymbolicArray(
            tensor_ir.conv_nd(
                self._as_vibe(x).node,
                self._as_vibe(w).node,
                strides=strides,
                padding=padding,
                dilations=dilations,
            )
        )

    def conv_nd_transpose(
        self,
        y: object,
        w: object,
        /,
        *,
        output_spatial: typing.Sequence[int],
        strides: int | typing.Sequence[int] = 1,
        padding: int | typing.Sequence[int | tuple[int, int]] = 0,
        dilations: int | typing.Sequence[int] = 1,
    ) -> SymbolicArray:
        return SymbolicArray(
            tensor_ir.conv_nd_transpose(
                self._as_vibe(y).node,
                self._as_vibe(w).node,
                output_spatial=output_spatial,
                strides=strides,
                padding=padding,
                dilations=dilations,
            )
        )

    def equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("eq", x1, x2)
        return self._binary(ns.equal, x1, x2)

    def not_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("ne", x1, x2)
        return self._binary(ns.not_equal, x1, x2)

    def greater(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("gt", x1, x2)
        return self._binary(ns.greater, x1, x2)

    def greater_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("ge", x1, x2)
        return self._binary(ns.greater_equal, x1, x2)

    def less(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("lt", x1, x2)
        return self._binary(ns.less, x1, x2)

    def less_equal(self, x1: object, x2: object, /) -> SymbolicArray:
        if _is_int64_like(x1) or _is_int64_like(x2):
            return self._int_compare("le", x1, x2)
        return self._binary(ns.less_equal, x1, x2)

    def logical_and(self, x1: object, x2: object, /) -> SymbolicArray:
        return ns.logical_and(self._as_vibe(x1), self._as_vibe(x2))

    def logical_or(self, x1: object, x2: object, /) -> SymbolicArray:
        return ns.logical_or(self._as_vibe(x1), self._as_vibe(x2))

    def logical_not(self, x: object, /) -> SymbolicArray:
        return ns.logical_not(self._as_vibe(x))

    def isinf(self, x: object, /) -> SymbolicArray:
        """Detect finite sentinel infinities (``±1e30`` in FP32 / ``±1e300`` in FP64)."""
        v = self._as_vibe(x)
        thresh = (
            Fraction(5, 10) * Fraction(10**30)
            if v.dtype == "float32"
            else Fraction(5, 10) * Fraction(10**300)
        )
        return ns.greater_equal(self.abs(v), thresh)

    def isfinite(self, x: object, /) -> SymbolicArray:
        return self.logical_not(self.isinf(x))

    def where(self, condition: object, x1: object, x2: object, /) -> typing.Any:
        cond = self._as_vibe(condition)
        if _is_int64_like(x1):
            c2 = self._const_int_scalar(x2)
            if c2 == -1:
                old_m = self._int_valid_mask(x1)
                new_m = self.logical_and(old_m, cond) if old_m is not None else cond
                base = x1.base if isinstance(x1, _DeferredIntMasked) else x1
                return _DeferredIntMasked(
                    base=base,
                    mask=new_m,
                    shape=typing.cast("typing.Any", x1).shape,
                )
            if c2 == 0:
                return x1.base if isinstance(x1, _DeferredIntMasked) else x1
        if _is_int64_like(x2):
            c1 = self._const_int_scalar(x1)
            if c1 == -1:
                old_m = self._int_valid_mask(x2)
                inv_c = self.logical_not(cond)
                new_m = self.logical_and(old_m, inv_c) if old_m is not None else inv_c
                base = x2.base if isinstance(x2, _DeferredIntMasked) else x2
                return _DeferredIntMasked(
                    base=base,
                    mask=new_m,
                    shape=typing.cast("typing.Any", x2).shape,
                )
            if c1 == 0:
                return x2.base if isinstance(x2, _DeferredIntMasked) else x2
        # Handle boolean branch operands via exact boolean algebra (ns.where is float-only).
        if (
            (isinstance(x1, SymbolicArray) and x1.dtype == "bool")
            or (isinstance(x2, SymbolicArray) and x2.dtype == "bool")
            or (
                isinstance(x1, (builtins.bool, np.bool_))
                and isinstance(x2, (builtins.bool, np.bool_))
            )
        ):
            b1 = (
                self.full(cond.shape, builtins.bool(x1), dtype="bool")
                if isinstance(x1, (builtins.bool, np.bool_))
                else self._as_vibe(x1, dtype="bool")
            )
            b2 = (
                self.full(cond.shape, builtins.bool(x2), dtype="bool")
                if isinstance(x2, (builtins.bool, np.bool_))
                else self._as_vibe(x2, dtype="bool")
            )
            return self.logical_or(
                self.logical_and(cond, b1),
                self.logical_and(self.logical_not(cond), b2),
            )
        if (
            isinstance(x1, SymbolicArray)
            and x1.dtype in ("float32", "float64")
            and isinstance(x2, SymbolicArray)
            and x2.dtype == "int64"
            and id(x2.node) in self._const_int_arrays
        ):
            c2 = self._const_int_scalar(x2)
            x2 = (
                _to_exact_scalar(c2, x1.dtype)
                if c2 is not None
                else self.astype(x2, x1.dtype)
            )
        elif (
            isinstance(x2, SymbolicArray)
            and x2.dtype in ("float32", "float64")
            and isinstance(x1, SymbolicArray)
            and x1.dtype == "int64"
            and id(x1.node) in self._const_int_arrays
        ):
            c1 = self._const_int_scalar(x1)
            x1 = (
                _to_exact_scalar(c1, x2.dtype)
                if c1 is not None
                else self.astype(x1, x2.dtype)
            )
        if isinstance(x1, SymbolicArray) and isinstance(
            x2, (int, float, np.floating, np.integer)
        ):
            x2 = _to_exact_scalar(x2, x1.dtype)
        elif isinstance(x2, SymbolicArray) and isinstance(
            x1, (int, float, np.floating, np.integer)
        ):
            x1 = _to_exact_scalar(x1, x2.dtype)
        elif (
            isinstance(x1, (int, float, np.floating, np.integer))
            and isinstance(x2, (int, float, np.floating, np.integer))
            and cond.node.op == "compare"
            and cond.node.inputs
            and cond.node.inputs[0].spec.dtype == "float32"
        ):
            # Preserve FP32 graphs when masking with scalar float literals
            # (e.g. `tr.where(r < rcut, 1.0, 0.0)`) instead of promoting to FP64.
            x1 = _to_exact_scalar(x1, "float32")
            x2 = _to_exact_scalar(x2, "float32")
        else:
            x1 = self._as_vibe(x1)
            x2 = self._as_vibe(x2)
        return ns.where(cond, x1, x2)

    def minimum(self, x1: object, x2: object, /) -> SymbolicArray:
        return self._binary(ns.minimum, x1, x2)

    def maximum(self, x1: object, x2: object, /) -> typing.Any:
        # Clamping non-negative valid index arrays against 0 is an identity on
        # materialized valid indices (matches clip(idx, 0, None)).
        if _is_int64_like(x1) and self._const_int_scalar(x2) == 0:
            return x1.base if isinstance(x1, _DeferredIntMasked) else x1
        if _is_int64_like(x2) and self._const_int_scalar(x1) == 0:
            return x2.base if isinstance(x2, _DeferredIntMasked) else x2
        return self._binary(ns.maximum, x1, x2)

    def clip(self, x: object, /, min: object = None, max: object = None) -> typing.Any:
        if (
            _is_int64_like(x)
            and min is not None
            and int(typing.cast("typing.Any", min)) == 0
        ):
            base = x.base if isinstance(x, _DeferredIntMasked) else x
            if max is None:
                return base
            # Bounded valid index arrays (e.g. species indices in [0, ntypes-1])
            # stay unchanged when clipped to [0, max_hi] with max_hi >= bound - 1.
            hi_int = int(typing.cast("typing.Any", max))
            bound = (
                self._int_value_bounds.get(id(base.node))
                if isinstance(base, SymbolicArray)
                else None
            )
            if bound is None or hi_int >= bound - 1:
                return base
        v = self._as_vibe(x)
        lo = (
            None
            if min is None
            else (
                min
                if isinstance(min, SymbolicArray)
                else _to_exact_scalar(min, v.dtype)
            )
        )
        hi = (
            None
            if max is None
            else (
                max
                if isinstance(max, SymbolicArray)
                else _to_exact_scalar(max, v.dtype)
            )
        )
        return ns.clip(v, lo, hi)

    # --- Shape, manipulation, linear algebra, reductions ---

    def reshape(
        self, x: object, /, shape: tuple[int, ...], *, copy: builtins.bool | None = None
    ) -> typing.Any:
        del copy
        if isinstance(x, _DeferredIntMasked):
            target = ns._reshape_shape(tuple(int(d) for d in shape), x.size)
            if x.shape == target:
                return x
            return _DeferredIntMasked(
                base=self.reshape(x.base, target),
                mask=self.reshape(x.mask, target),
                shape=target,
            )
        if isinstance(
            x,
            (
                _DeferredIntSlice,
                _DeferredIntTile,
                _DeferredIntStaticTake,
                _DeferredPairIndex,
            ),
        ):
            target = ns._reshape_shape(tuple(int(d) for d in shape), x.size)
            if x.shape == target:
                return x
            return _DeferredIntGather(source=x, index=None, shape=target)
        if isinstance(x, _DeferredIntGather):
            target = ns._reshape_shape(tuple(int(d) for d in shape), x.size)
            if x.shape == target:
                return x
            return _DeferredIntGather(source=x.source, index=x.index, shape=target)
        val = self._as_vibe(x)
        target = ns._reshape_shape(tuple(int(d) for d in shape), val.size)
        if val.shape == target:
            return val
        if val.dtype == "int64":
            if id(val.node) in self._const_int_arrays:
                return self.asarray(
                    self._const_int_arrays[id(val.node)].reshape(target), dtype="int64"
                )
            return _DeferredIntGather(source=val, index=None, shape=target)
        return ns.reshape(val, target)

    def permute_dims(self, x: object, /, axes: typing.Sequence[int]) -> SymbolicArray:
        perm = tuple(int(a) for a in axes)
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.transpose(self._const_int_arrays[id(val.node)], perm),
                dtype="int64",
            )
        return ns.permute_dims(val, perm)

    def matrix_transpose(self, x: object, /) -> SymbolicArray:
        return ns.matrix_transpose(self._as_vibe(x))

    def broadcast_to(self, x: object, /, shape: tuple[int, ...]) -> SymbolicArray:
        target = tuple(int(d) for d in shape)
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.broadcast_to(self._const_int_arrays[id(val.node)], target),
                dtype="int64",
            )
        return ns.broadcast_to(val, target)

    def tile(self, x: object, reps: int | typing.Sequence[int], /) -> typing.Any:
        rep_tuple = (
            (int(reps),) if isinstance(reps, int) else tuple(int(r) for r in reps)
        )
        if _is_int64_like(x):
            if isinstance(x, SymbolicArray) and id(x.node) in self._const_int_arrays:
                return self.asarray(
                    np.tile(self._const_int_arrays[id(x.node)], rep_tuple),
                    dtype="int64",
                )
            cur_x = x
            cur_shp = typing.cast("typing.Any", cur_x).shape
            if isinstance(cur_x, _DeferredPairIndex):
                eff_reps = (
                    (1,) * (len(cur_shp) - len(rep_tuple)) + rep_tuple
                    if len(rep_tuple) < len(cur_shp)
                    else rep_tuple
                )
                padded_shp = (
                    (1,) * (len(eff_reps) - len(cur_shp))
                    + tuple(int(d) for d in cur_shp)
                    if len(eff_reps) > len(cur_shp)
                    else tuple(int(d) for d in cur_shp)
                )
                out_shape = tuple(
                    int(d) * int(r) for d, r in zip(padded_shp, eff_reps, strict=True)
                )
                return _DeferredPairIndex(
                    i_idx=self.tile(cur_x.i_idx, eff_reps),
                    j_idx=(
                        None
                        if cur_x.j_idx is None
                        else self.tile(cur_x.j_idx, eff_reps)
                    ),
                    stride=cur_x.stride,
                    shape=out_shape,
                )
            if len(rep_tuple) > len(cur_shp):
                pad = (1,) * (len(rep_tuple) - len(cur_shp))
                cur_x = self.reshape(cur_x, pad + tuple(int(d) for d in cur_shp))
                cur_shp = cur_x.shape
            elif len(rep_tuple) < len(cur_shp):
                rep_tuple = (1,) * (len(cur_shp) - len(rep_tuple)) + rep_tuple
            out_shape = tuple(
                int(d) * int(r) for d, r in zip(cur_shp, rep_tuple, strict=True)
            )
            return _DeferredIntTile(base=cur_x, reps=rep_tuple, shape=out_shape)
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.tile(self._const_int_arrays[id(val.node)], rep_tuple),
                dtype="int64",
            )
        # Align ranks per Array API specification.
        if len(rep_tuple) > val.ndim:
            pad = (1,) * (len(rep_tuple) - val.ndim)
            val = self._as_vibe(
                self.reshape(val, pad + tuple(int(d) for d in val.shape))
            )
        elif len(rep_tuple) < val.ndim:
            rep_tuple = (1,) * (val.ndim - len(rep_tuple)) + rep_tuple
        cur: SymbolicArray = val
        # Broadcast unit-extent axes directly so dynamic symbolic axes upgrade cleanly.
        bcast_shape = [int(d) for d in cur.shape]
        concat_axes: list[tuple[int, int]] = []
        for ax, (d, r) in enumerate(zip(cur.shape, rep_tuple, strict=True)):
            if r == 1:
                continue
            if int(d) == 1:
                bcast_shape[ax] = r
            else:
                concat_axes.append((ax, r))
        if tuple(bcast_shape) != tuple(int(d) for d in cur.shape):
            cur = ns.broadcast_to(cur, tuple(bcast_shape))
        for ax, r in concat_axes:
            cur = ns.concat(tuple(cur for _ in range(r)), axis=ax)
        return cur

    def expand_dims(self, x: object, /, *, axis: int = 0) -> object:
        if _is_int64_like(x):
            shp = list(typing.cast("typing.Any", x).shape)
            pos = axis if axis >= 0 else len(shp) + 1 + axis
            shp.insert(pos, 1)
            return self.reshape(x, tuple(shp))
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.expand_dims(self._const_int_arrays[id(val.node)], axis=axis),
                dtype="int64",
            )
        return ns.expand_dims(val, axis=axis)

    def squeeze(self, x: object, /, axis: int | tuple[int, ...]) -> object:
        if _is_int64_like(x):
            shp = tuple(typing.cast("typing.Any", x).shape)
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            norm = {a % len(shp) for a in axes}
            out_shp = tuple(d for i, d in enumerate(shp) if i not in norm)
            return self.reshape(x, out_shp)
        val = self._as_vibe(x)
        if val.dtype == "int64" and id(val.node) in self._const_int_arrays:
            return self.asarray(
                np.squeeze(self._const_int_arrays[id(val.node)], axis=axis),
                dtype="int64",
            )
        return ns.squeeze(val, axis=axis)

    def concat(
        self, arrays: typing.Sequence[object], /, *, axis: int | None = 0
    ) -> SymbolicArray:
        return ns.concat(tuple(self._as_vibe(a) for a in arrays), axis=axis)

    def stack(
        self, arrays: typing.Sequence[object], /, *, axis: int = 0
    ) -> SymbolicArray | _SymbolicIntStack:
        if (
            axis == 0
            and arrays
            and all(
                isinstance(a, (SymbolicArray, _DeferredIntGather))
                and a.dtype == "int64"
                for a in arrays
            )
        ):
            items = tuple(
                typing.cast("SymbolicArray | _DeferredIntGather", a) for a in arrays
            )
            first_shape = items[0].shape
            if all(a.shape == first_shape for a in items):
                return _SymbolicIntStack(items=items, shape=(len(items), *first_shape))
        return ns.stack(tuple(self._as_vibe(a) for a in arrays), axis=axis)

    def unstack(self, x: object, /, *, axis: int = 0) -> tuple[SymbolicArray, ...]:
        v = self._as_vibe(x)
        ndim = len(v.shape)
        ax = axis if axis >= 0 else ndim + axis
        if ax < 0 or ax >= ndim:
            raise ValueError(f"unstack axis {axis} out of range for ndim={ndim}")
        n = int(v.shape[ax])
        out: list[SymbolicArray] = []
        for idx in range(n):
            sl: list[slice | int] = [slice(None)] * ndim
            sl[ax] = idx
            out.append(v[tuple(sl)])
        return tuple(out)

    def matmul(self, x1: object, x2: object, /) -> SymbolicArray:
        a = self._as_vibe(x1)
        b = self._as_vibe(x2)
        # Flatten batched linear projections (..., K) @ (K, N) into a single 2D GEMM
        # so TensorIR never broadcasts a 2D weight matrix across batch/neighbor axes.
        if a.ndim > 2 and b.ndim == 2:
            m = math.prod(int(d) for d in a.shape[:-1])
            k = int(a.shape[-1])
            n = int(b.shape[-1])
            out_2d = ns.matmul(ns.reshape(a, (m, k)), b)
            return ns.reshape(out_2d, (*a.shape[:-1], n))
        return ns.matmul(a, b)

    def tensordot(
        self, x1: object, x2: object, /, *, axes: object = 2
    ) -> SymbolicArray:
        return ns.tensordot(self._as_vibe(x1), self._as_vibe(x2), axes=axes)

    def sum(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        dtype: object = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        target = None if dtype is None else _norm_dtype(dtype)
        return ns.sum(self._as_vibe(x), axis=axis, dtype=target, keepdims=keepdims)

    def mean(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        val = self._as_vibe(x)
        axes = ns._reduction_axes(axis, val.ndim, "mean")
        count_static = math.prod(val.shape[pos] for pos in axes)
        if count_static == 0:
            raise ValueError("mean of an empty reduction is unsupported")
        if (
            val.node.op == "constant"
            or not axes
            or val.dtype not in ("float32", "float64")
        ):
            return ns.mean(val, axis=axes, keepdims=keepdims)
        total = ns.sum(val, axis=axes, keepdims=keepdims)
        # Derive the reduction divisor from val's runtime shape rather than
        # baking in trace-time extents so dynamic symbolic axes (and reverse-mode
        # AD through divide) use the true runtime reduction count.
        zero_c = tensor_ir.broadcast(
            tensor_ir.constant(
                Fraction(0), TensorSpec(dtype=val.dtype, role="constant")
            ),
            val.node.spec.indices,
            (),
        )
        one_c = tensor_ir.broadcast(
            tensor_ir.constant(
                Fraction(1), TensorSpec(dtype=val.dtype, role="constant")
            ),
            val.node.spec.indices,
            (),
        )
        ones = SymbolicArray(
            tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(val.node), zero_c),
                one_c,
            )
        )
        runtime_count = ns.stop_gradient(ns.sum(ones, axis=axes, keepdims=keepdims))
        return ns.divide(total, runtime_count)

    def var(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        correction: float = 0.0,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        v = self._as_vibe(x)
        mu = self.mean(v, axis=axis, keepdims=True)
        diff = self.subtract(v, mu)
        sq = self.multiply(diff, diff)
        if float(correction) == 0.0:
            return self.mean(sq, axis=axis, keepdims=keepdims)
        axes = ns._reduction_axes(axis, v.ndim, "var")
        count = max(
            1.0, float(math.prod(v.shape[ax] for ax in axes)) - float(correction)
        )
        return ns.divide(
            self.sum(sq, axis=axis, keepdims=keepdims),
            _to_exact_scalar(count, v.dtype),
        )

    def std(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        correction: float = 0.0,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        return self.sqrt(
            self.var(x, axis=axis, correction=correction, keepdims=keepdims)
        )

    def max(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        return ns.max(self._as_vibe(x), axis=axis, keepdims=keepdims)

    def min(
        self,
        x: object,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: builtins.bool = False,
    ) -> SymbolicArray:
        return ns.min(self._as_vibe(x), axis=axis, keepdims=keepdims)

    def _materialize_int64_slice(self, sl: _DeferredIntSlice) -> SymbolicArray | None:
        """Lower a contiguous unit-step ``_DeferredIntSlice`` directly to TensorIR int64 views.

        Avoids gathering the entire multi-dimensional index tensor (such as
        ``edge_index`` of shape ``(2, E)``) only to discard unselected rows.
        Returns ``None`` when the slice uses non-unit steps or a non-SymbolicArray
        base so callers can fall back to commuting the slice after ``take``.
        """
        base = sl.base
        if isinstance(base, _DeferredIntSlice):
            base = self._materialize_int64_slice(base)
        elif isinstance(base, _DeferredIntGather) and base.index is None:
            # Materialize pure reshape views over an int64 SymbolicArray/slice so
            # expressions like `flat_edges.reshape(2, E)[0]` lower directly.
            inner = base.source
            if isinstance(inner, _DeferredIntSlice):
                inner = self._materialize_int64_slice(inner)
            if isinstance(inner, SymbolicArray) and inner.dtype == "int64":
                base = ns.reshape(inner, base.shape)
        if not (isinstance(base, SymbolicArray) and base.dtype == "int64"):
            return None
        raw_keys = sl.key if isinstance(sl.key, tuple) else (sl.key,)
        # Expand at most one Ellipsis into full-axis slices.
        n_explicit = sum(1 for k in raw_keys if k is not None and k is not Ellipsis)
        expanded: list[object] = []
        ellipsis_seen = False
        for k in raw_keys:
            if k is Ellipsis:
                if ellipsis_seen:
                    return None
                ellipsis_seen = True
                expanded.extend([slice(None)] * (base.ndim - n_explicit))
            else:
                expanded.append(k)
        ranges: list[tuple[int, int]] = []
        ax = 0
        for k in expanded:
            if k is None:
                continue
            if ax >= base.ndim:
                return None
            dim = int(base.shape[ax])
            if isinstance(k, (int, np.integer)) and not isinstance(k, builtins.bool):
                idx = int(k)
                if idx < 0:
                    idx += dim
                if not 0 <= idx < dim:
                    return None
                ranges.append((idx, idx + 1))
            elif isinstance(k, slice):
                if k.step not in (None, 1):
                    return None
                start, stop, _ = k.indices(dim)
                # Clamp empty slices where start > stop (e.g. arr[3:1]) so TensorIR's
                # `0 <= start <= stop <= extent` invariant holds.
                ranges.append((start, max(start, stop)))
            else:
                return None
            ax += 1
        while ax < base.ndim:
            ranges.append((0, int(base.shape[ax])))
            ax += 1
        sliced = ns.slice(base, tuple(ranges))
        if sliced.shape != sl.shape:
            sliced = ns.reshape(sliced, sl.shape)
        return sliced

    def take(
        self, x: object, indices: object, /, *, axis: int | None = None
    ) -> typing.Any:
        # Unwrap _DeferredIntMasked before gathering (runtime indices are pre-clamped valid).
        if isinstance(indices, _DeferredIntMasked):
            return self.take(x, indices.base, axis=axis)
        # Commute or materialize _DeferredIntSlice:
        # - For int64 targets (e.g. node_types[edge_index[0]]), defer as _DeferredIntGather.
        # - For floating targets on contiguous unit-step int64 slices (e.g. pos[edge_index[0]]),
        #   materialize the TensorIR int64 slice+reshape directly to avoid gathering unused rows.
        if isinstance(indices, _DeferredIntSlice):
            if _is_int64_like(x):
                return _DeferredIntGather(source=x, index=indices, shape=indices.shape)
            mat_idx = self._materialize_int64_slice(indices)
            if mat_idx is not None:
                return self.take(x, mat_idx, axis=axis)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            gathered = self.take(val, indices.base, axis=pos)
            assert isinstance(gathered, SymbolicArray)
            base_keys = (
                indices.key if isinstance(indices.key, tuple) else (indices.key,)
            )
            full_key = (
                (slice(None),) * pos + base_keys + (slice(None),) * (val.ndim - pos - 1)
            )
            return gathered[full_key]
        # Commute _DeferredIntTile: take(x, tile(base, reps), axis=pos) == tile(take(x, base, axis=pos), ...).
        if isinstance(indices, _DeferredIntTile):
            if _is_int64_like(x):
                return _DeferredIntGather(source=x, index=indices, shape=indices.shape)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            gathered = self.take(val, indices.base, axis=pos)
            assert isinstance(gathered, SymbolicArray)
            full_reps = (1,) * pos + indices.reps + (1,) * (val.ndim - pos - 1)
            return self.tile(gathered, full_reps)
        # Commute _DeferredIntStaticTake: take(x, take(base, idxs, ax)) == take(take(x, base), idxs, ...).
        if isinstance(indices, _DeferredIntStaticTake):
            if _is_int64_like(x):
                return _DeferredIntGather(source=x, index=indices, shape=indices.shape)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            gathered = self.take(val, indices.base, axis=pos)
            assert isinstance(gathered, SymbolicArray)
            return self.take(gathered, indices.indices, axis=pos + indices.axis)
        # Static-index take on a deferred/symbolic int64 array (e.g. hybrid nlist slicing).
        if _is_int64_like(x) and not _is_int64_like(indices):
            idx_np = np.asarray(indices, dtype=np.int64)
            if idx_np.ndim == 1:
                x_shp = typing.cast("typing.Any", x).shape
                pos = ns._take_axis(axis, len(x_shp))
                out_shp = x_shp[:pos] + (int(idx_np.shape[0]),) + x_shp[pos + 1 :]
                return _DeferredIntStaticTake(
                    base=x,
                    indices=tuple(int(v) for v in idx_np.tolist()),
                    axis=pos,
                    shape=out_shp,
                )
        # Support runtime gather on bool tensors via float32 cast + threshold.
        if (
            isinstance(x, SymbolicArray)
            and x.dtype == "bool"
            and _is_int64_like(indices)
        ):
            f_src = self.astype(x, "float32")
            f_out = self.take(f_src, indices, axis=axis)
            assert isinstance(f_out, SymbolicArray)
            return self.greater(f_out, 0.5)
        # Resolve exact registered gather aliases (e.g. take(atype, dst) == dst_type_e).
        if (
            axis in (0, -1, None)
            and isinstance(x, SymbolicArray)
            and isinstance(indices, SymbolicArray)
            and (id(x.node), id(indices.node)) in self._gather_aliases
        ):
            return self._gather_aliases[(id(x.node), id(indices.node))]
        if (
            axis == 1
            and isinstance(x, _DeferredIntGather)
            and len(x.shape) == 2
            and x.shape[0] == 1
            and isinstance(indices, SymbolicArray)
        ):
            if (
                x.index is None
                and isinstance(x.source, SymbolicArray)
                and (id(x.source.node), id(indices.node)) in self._gather_aliases
            ):
                aliased = self._gather_aliases[(id(x.source.node), id(indices.node))]
                return self.reshape(aliased, (1, *aliased.shape))
            if x.index is not None:
                sub_ax = 0 if len(typing.cast("typing.Any", x.index).shape) == 1 else 1
                sub_idx = self.take(x.index, indices, axis=sub_ax)
                out = self.take(x.source, sub_idx, axis=0)
                return self.reshape(out, (1, *indices.shape))
        # Resolve deferred 2D pair-table index `take(table, i * S + j, axis=0)`.
        if isinstance(indices, _DeferredPairIndex) and indices.j_idx is not None:
            pos = ns._take_axis(axis, self._as_vibe(x).ndim)
            if pos != 0:
                raise NotImplementedError(
                    "deferred pair-index take only supports axis=0"
                )
            tbl = self._as_vibe(x)
            stride = int(indices.stride)
            if tbl.shape[0] != stride * stride:
                raise ValueError(
                    f"pair-index table leading dim {tbl.shape[0]} != stride^2 ({stride * stride})"
                )
            tbl_2d = self.reshape(tbl, (stride, stride, *tbl.shape[1:]))
            idx_i: object = indices.i_idx
            idx_j: object = indices.j_idx
            # Fold constant species-subset maps on either axis before O(E) indexed_select.
            if (
                isinstance(idx_i, _DeferredIntGather)
                and idx_i.index is not None
                and isinstance(idx_i.source, SymbolicArray)
                and id(idx_i.source.node) in self._const_int_arrays
            ):
                tbl_2d = self.take(tbl_2d, idx_i.source, axis=0)
                idx_i = idx_i.index
            if (
                isinstance(idx_j, _DeferredIntGather)
                and idx_j.index is not None
                and isinstance(idx_j.source, SymbolicArray)
                and id(idx_j.source.node) in self._const_int_arrays
            ):
                tbl_2d = self.take(tbl_2d, idx_j.source, axis=1)
                idx_j = idx_j.index
            if (
                not isinstance(idx_i, SymbolicArray)
                or not isinstance(idx_j, SymbolicArray)
                or idx_i.ndim != 1
                or idx_j.ndim != 1
            ):
                # General exact fallback for chained/multi-D deferred int64 gathers.
                t1 = self.take(tbl_2d, idx_i, axis=0)
                assert isinstance(t1, SymbolicArray)
                s_j = int(tbl_2d.shape[1])
                oh_j = self.take(
                    self.asarray(np.eye(s_j, dtype=t1.dtype), dtype=t1.dtype),
                    idx_j,
                    axis=0,
                )
                assert isinstance(oh_j, SymbolicArray)
                oh_shape = oh_j.shape + (1,) * (t1.ndim - oh_j.ndim)
                return self.sum(
                    self.multiply(t1, self.reshape(oh_j, oh_shape)),
                    axis=oh_j.ndim - 1,
                )
            return self.indexed_select(tbl_2d, ((0, idx_i), (1, idx_j)))
        # Fold chained constant int64 remapping: take(const_tbl, take(const_map, idx))
        # -> take(const_tbl[const_map], idx) so species subsetting needs no frontend hack.
        if (
            axis in (0, -1, None)
            and isinstance(x, SymbolicArray)
            and x.dtype == "int64"
            and id(x.node) in self._const_int_arrays
            and isinstance(indices, _DeferredIntGather)
        ):
            base_idx = indices.source if indices.index is None else indices
            if (
                isinstance(base_idx, _DeferredIntGather)
                and isinstance(base_idx.source, SymbolicArray)
                and id(base_idx.source.node) in self._const_int_arrays
            ):
                tbl = self._const_int_arrays[id(x.node)]
                rmap = self._const_int_arrays[id(base_idx.source.node)]
                composed = self.asarray(tbl[rmap], dtype="int64")
                res = self.take(composed, base_idx.index, axis=0)
                if res.shape != indices.shape:
                    return self.reshape(res, indices.shape)
                return res
        # Chained deferred int64 gather (e.g. atype_full[src_idx] where atype_full is deferred).
        if (
            isinstance(x, _DeferredIntGather)
            and x.ndim == 1
            and axis in (0, -1, None)
            and isinstance(indices, (SymbolicArray, _DeferredIntGather))
        ):
            eff_idx = (
                indices.source
                if (
                    isinstance(indices, _DeferredIntGather)
                    and indices.index is None
                    and isinstance(indices.source, SymbolicArray)
                    and indices.source.ndim == 1
                )
                else indices
            )
            if (
                isinstance(eff_idx, SymbolicArray)
                and eff_idx.ndim == 1
                and x.index is not None
                and isinstance(x.index, SymbolicArray)
                and (id(x.index.node), id(eff_idx.node)) in self._gather_aliases
            ):
                aliased = self._gather_aliases[(id(x.index.node), id(eff_idx.node))]
                return _DeferredIntGather(
                    source=x.source, index=aliased, shape=indices.shape
                )
            if _is_int64_like(eff_idx):
                return _DeferredIntGather(source=x, index=eff_idx, shape=indices.shape)
        if (
            isinstance(x, SymbolicArray)
            and x.dtype == "int64"
            and _is_int64_like(indices)
        ):
            pos = ns._take_axis(axis, x.ndim)
            if pos == 0 and x.ndim == 1:
                idx_shp = tuple(
                    int(d) for d in typing.cast("typing.Any", indices).shape
                )
                eff_idx = (
                    indices.source
                    if (
                        isinstance(indices, _DeferredIntGather)
                        and indices.index is None
                        and isinstance(indices.source, SymbolicArray)
                        and indices.source.ndim == 1
                    )
                    else indices
                )
                return _DeferredIntGather(source=x, index=eff_idx, shape=idx_shp)
        if isinstance(indices, _DeferredIntGather):
            if indices.index is None:
                # Pure shape view over indices.source (e.g. (1, N) over (N,)).
                gathered = self.take(x, indices.source, axis=axis)
                val = self._as_vibe(x)
                pos = ns._take_axis(axis, val.ndim)
                out_shape = val.shape[:pos] + indices.shape + val.shape[pos + 1 :]
                return self.reshape(gathered, out_shape)
            first = self.take(x, indices.source, axis=axis)
            res = self.take(first, indices.index, axis=axis)
            val = self._as_vibe(x)
            pos = ns._take_axis(axis, val.ndim)
            out_shape = val.shape[:pos] + indices.shape + val.shape[pos + 1 :]
            if res.shape != out_shape:
                return self.reshape(res, out_shape)
            return res
        val = self._as_vibe(x)
        if (
            isinstance(indices, SymbolicArray)
            and id(indices.node) in self._const_int_arrays
        ):
            idx_arr = self._const_int_arrays[id(indices.node)]
            if idx_arr.ndim == 1:
                return ns.take(val, tuple(int(v) for v in idx_arr.tolist()), axis=axis)
        if isinstance(indices, SymbolicArray):
            if indices.ndim == 1:
                return ns.take(val, indices, axis=axis)
            # Multi-dimensional runtime index gather: flatten indices, gather, reshape.
            pos = ns._take_axis(axis, val.ndim)
            flat_idx = ns.reshape(indices, (-1,))
            gathered = ns.take(val, flat_idx, axis=pos)
            out_shape = val.shape[:pos] + indices.shape + val.shape[pos + 1 :]
            return ns.reshape(gathered, out_shape)
        arr = np.asarray(indices, dtype=np.int64)
        if arr.ndim == 1:
            return ns.take(val, tuple(int(v) for v in arr.tolist()), axis=axis)
        pos = ns._take_axis(axis, val.ndim)
        gathered = ns.take(val, tuple(int(v) for v in arr.ravel().tolist()), axis=pos)
        out_shape = (
            val.shape[:pos] + tuple(int(d) for d in arr.shape) + val.shape[pos + 1 :]
        )
        return ns.reshape(gathered, out_shape)

    def take_along_axis(
        self, arr: object, indices: object, /, *, axis: int = -1
    ) -> object:
        """Lower static-index or single-batch broadcast-invariant ``take_along_axis``."""
        # Handle dynamic int64 take_along_axis along axis=1 when leading batch dim == 1
        # and trailing dims of indices are tiled copies of a 1D/2D index (e.g. neighbor gathers).
        if _is_int64_like(indices) and not (
            isinstance(indices, SymbolicArray)
            and id(indices.node) in self._const_int_arrays
        ):
            arr_shp = typing.cast("typing.Any", arr).shape
            pos = axis + len(arr_shp) if axis < 0 else axis
            idx_eff: object = indices
            while isinstance(idx_eff, (_DeferredIntTile, _DeferredIntMasked)):
                if isinstance(idx_eff, _DeferredIntTile):
                    if not all(r == 1 for r in idx_eff.reps[: pos + 1]):
                        break
                    idx_eff = idx_eff.base
                else:
                    idx_eff = idx_eff.base
            idx_shp = typing.cast("typing.Any", idx_eff).shape
            if pos == 0 and all(d == 1 for d in idx_shp[1:]):
                idx_1d = self.reshape(idx_eff, (int(idx_shp[0]),))
                return self.take(arr, idx_1d, axis=0)
            if (
                pos == 1
                and arr_shp[0] == 1
                and idx_shp[0] == 1
                and all(d == 1 for d in idx_shp[2:])
            ):
                k_len = int(idx_shp[1])
                idx_1d = self.reshape(idx_eff, (k_len,))
                if _is_int64_like(arr):
                    src_1d = self.reshape(arr, (int(arr_shp[1]),))
                    return _DeferredIntGather(
                        source=src_1d, index=idx_1d, shape=(1, k_len)
                    )
                val_arr = self._as_vibe(arr)
                gathered = self.take(val_arr, idx_1d, axis=1)
                assert isinstance(gathered, SymbolicArray)
                return gathered
        val = self._as_vibe(arr)
        pos = axis + val.ndim if axis < 0 else axis
        if (
            isinstance(indices, SymbolicArray)
            and id(indices.node) in self._const_int_arrays
        ):
            idx_np = self._const_int_arrays[id(indices.node)]
        elif not isinstance(indices, SymbolicArray):
            idx_np = np.asarray(indices, dtype=np.int64)
        else:
            raise NotImplementedError(
                "dynamic runtime take_along_axis is not supported; use take() along a 1D index"
            )
        if idx_np.ndim != val.ndim:
            raise ValueError(
                f"take_along_axis rank mismatch: arr.ndim={val.ndim}, indices.ndim={idx_np.ndim}"
            )
        # Validate and apply NumPy/Array-API broadcasting across non-target axes
        # so size-1 extents on ``arr`` expand to match ``indices`` before gathering.
        val_bcast_shape: list[int] = []
        for ax in range(val.ndim):
            if ax == pos:
                val_bcast_shape.append(int(val.shape[ax]))
            else:
                d_val = int(val.shape[ax])
                d_idx = int(idx_np.shape[ax])
                if d_val != d_idx and d_val != 1 and d_idx != 1:
                    raise ValueError(
                        f"take_along_axis non-target dim {ax} mismatch: arr={val.shape}, indices={idx_np.shape}"
                    )
                val_bcast_shape.append(max(d_val, d_idx))
        target_val_shape = tuple(val_bcast_shape)
        if target_val_shape != tuple(int(d) for d in val.shape):
            val = ns.broadcast_to(val, target_val_shape)
        # Check if idx_np is constant across all non-target axes (e.g. wignerd power selection).
        reduced_axes = tuple(ax for ax in range(idx_np.ndim) if ax != pos)
        if reduced_axes:
            sl = tuple(0 if ax != pos else slice(None) for ax in range(idx_np.ndim))
            first = idx_np[sl]
            bcast_shape = tuple(
                1 if ax != pos else idx_np.shape[pos] for ax in range(idx_np.ndim)
            )
            if np.array_equal(
                idx_np, np.broadcast_to(first.reshape(bcast_shape), idx_np.shape)
            ):
                return ns.take(val, tuple(int(v) for v in first.tolist()), axis=pos)
            # Handle static index tables that vary along one leading/static axis while
            # remaining constant across dynamic axes (e.g. Wigner-D l>=3 monomial tables).
            vary_axes = [
                ax
                for ax in reduced_axes
                if not np.all(idx_np == np.take(idx_np, [0], axis=ax))
            ]
            if len(vary_axes) == 1:
                vax = vary_axes[0]
                v_len = int(idx_np.shape[vax])
                sub_pos = pos - 1 if vax < pos else pos
                slices: list[SymbolicArray] = []
                for k in range(v_len):
                    idx_k = np.take(idx_np, k, axis=vax)
                    sl_k = tuple(
                        slice(None) if ax == sub_pos else 0 for ax in range(idx_k.ndim)
                    )
                    vec_k = tuple(int(v) for v in idx_k[sl_k].tolist())
                    val_sl = tuple(
                        k if ax == vax else slice(None) for ax in range(val.ndim)
                    )
                    slices.append(ns.take(val[val_sl], vec_k, axis=sub_pos))
                return ns.stack(tuple(slices), axis=vax)
        # General static index map when all non-axis dims are static: gather along flattened array.
        if val.shape == idx_np.shape or all(
            idx_np.shape[ax] == val.shape[ax] or idx_np.shape[ax] == 1
            for ax in range(val.ndim)
            if ax != pos
        ):
            # Broadcast idx_np to output shape on static non-pos dims where possible.
            raise NotImplementedError(
                f"non-uniform static take_along_axis with arr={val.shape}, indices={idx_np.shape}, axis={pos}"
            )
        raise NotImplementedError("unsupported take_along_axis shape")

    def _prepare_scatter_idx_and_updates(
        self,
        tgt: SymbolicArray,
        idx_arr: SymbolicArray,
        upd_arr: SymbolicArray,
        pos: int,
    ) -> tuple[SymbolicArray, SymbolicArray]:
        """Flatten multi-D runtime scatter indices and matching multi-D update axes."""
        if idx_arr.ndim == 1:
            return idx_arr, upd_arr
        orig_idx_shape = idx_arr.shape
        expected_multi_upd = tgt.shape[:pos] + orig_idx_shape + tgt.shape[pos + 1 :]
        flat_idx = ns.reshape(idx_arr, (-1,))
        if upd_arr.shape == expected_multi_upd:
            flat_upd_shape = (
                tgt.shape[:pos] + (flat_idx.shape[0],) + tgt.shape[pos + 1 :]
            )
            upd_arr = ns.reshape(upd_arr, flat_upd_shape)
        return flat_idx, upd_arr

    def scatter_add(
        self,
        target: object,
        indices: object,
        updates: object,
        *,
        axis: int = 0,
    ) -> SymbolicArray:
        if isinstance(indices, _DeferredIntMasked):
            return self.scatter_add(target, indices.base, updates, axis=axis)
        if isinstance(indices, _DeferredIntSlice):
            mat_idx = self._materialize_int64_slice(indices)
            if mat_idx is not None:
                return self.scatter_add(target, mat_idx, updates, axis=axis)
        if isinstance(indices, _DeferredIntGather):
            if indices.index is None:
                return self.scatter_add(target, indices.source, updates, axis=axis)
            # Commute composed scatter_add(dst, src_map[edge_idx], updates) into
            # two associative scatter_adds so no int64 gather intermediate is needed.
            tgt = self._as_vibe(target)
            pos = ns._take_axis(axis, tgt.ndim)
            src_map = indices.source
            while isinstance(src_map, _DeferredIntGather) and src_map.index is None:
                src_map = src_map.source
            src_shape = tuple(int(d) for d in typing.cast("typing.Any", src_map).shape)
            if len(src_shape) != 1:
                raise ValueError(
                    f"composed scatter_add requires a 1D source index map, got shape {src_shape}"
                )
            src_len = src_shape[0]
            mid_shape = tgt.shape[:pos] + (src_len,) + tgt.shape[pos + 1 :]
            mid = self.scatter_add(
                self.zeros(mid_shape, dtype=tgt.dtype),
                indices.index,
                updates,
                axis=pos,
            )
            return self.scatter_add(tgt, src_map, mid, axis=pos)
        tgt = self._as_vibe(target)
        pos = ns._take_axis(axis, tgt.ndim)
        idx_arr, upd_arr = self._prepare_scatter_idx_and_updates(
            tgt, self._as_vibe(indices), self._as_vibe(updates), pos
        )
        return ns.scatter_add(tgt, idx_arr, upd_arr, axis=axis)

    def scatter_max(
        self,
        target: object,
        indices: object,
        updates: object,
        *,
        axis: int = 0,
    ) -> SymbolicArray:
        # Preserve exact scatter_max semantics without unconditionally stopping
        # gradients; callers using scatter_max strictly as a gradient-invariant
        # shift (such as DPA4 softmax stabilization) must apply stop_gradient
        # explicitly so generic differentiable models never get silent zero forces.
        if isinstance(indices, _DeferredIntMasked):
            return self.scatter_max(target, indices.base, updates, axis=axis)
        if isinstance(indices, _DeferredIntSlice):
            mat_idx = self._materialize_int64_slice(indices)
            if mat_idx is not None:
                return self.scatter_max(target, mat_idx, updates, axis=axis)
        if isinstance(indices, _DeferredIntGather) and indices.index is None:
            return self.scatter_max(target, indices.source, updates, axis=axis)
        tgt = self._as_vibe(target)
        pos = ns._take_axis(axis, tgt.ndim)
        idx_arr, upd_arr = self._prepare_scatter_idx_and_updates(
            tgt, self._as_vibe(indices), self._as_vibe(updates), pos
        )
        return ns.scatter_max(tgt, idx_arr, upd_arr, axis=axis)

    def stop_gradient(self, x: object, /) -> SymbolicArray:
        return ns.stop_gradient(self._as_vibe(x))

    def cubic_spline_1d(
        self,
        x: object,
        coeffs: object,
        *,
        lower: float | Fraction,
        inv_step: float | Fraction,
        deriv: int = 0,
    ) -> SymbolicArray:
        """Evaluate a uniform 1D piecewise-cubic Hermite spline in TensorIR."""
        x_arr = self._as_vibe(x)
        c_arr = self._as_vibe(coeffs, dtype=x_arr.dtype)

        def _as_fraction(val: float | Fraction, name: str) -> Fraction:
            if isinstance(val, Fraction):
                return val
            if isinstance(val, (int, np.integer)):
                return Fraction(int(val))
            if isinstance(val, (float, np.floating)):
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"cubic_spline_1d {name} must be finite")
                return Fraction(fval)
            raise TypeError(
                f"cubic_spline_1d {name} must be a float or Fraction, got {type(val).__name__}"
            )

        return SymbolicArray(
            tensor_ir.cubic_spline_1d(
                x_arr.node,
                c_arr.node,
                _as_fraction(lower, "lower"),
                _as_fraction(inv_step, "inv_step"),
                deriv=deriv,
            )
        )

    def indexed_select(
        self,
        table: object,
        axes_and_indices: typing.Sequence[tuple[int, object]],
    ) -> SymbolicArray:
        """Multi-axis runtime gather ``table[idx0[e], idx1[e], ...]`` along one shared domain."""
        tbl = self._as_vibe(table)
        pairs: list[tuple[int, tensor_ir.Node]] = []
        domain_index: Index | None = None
        for ax, idx in axes_and_indices:
            if isinstance(idx, _DeferredIntGather):
                raise TypeError(
                    "indexed_select requires materialized 1D int64 index inputs"
                )
            idx_arr = self._as_vibe(idx, dtype="int64")
            if domain_index is None:
                domain_index = idx_arr.node.spec.indices[0]
            pairs.append((int(ax), idx_arr.node))
        assert domain_index is not None
        return SymbolicArray(
            tensor_ir.runtime_indexed_select(tbl.node, tuple(pairs), domain_index)
        )

    def external_call(
        self,
        symbol: str,
        inputs: typing.Sequence[object],
        *,
        output_shape: typing.Sequence[int] | None = None,
        output_dtype: object = "float32",
        output_indices: typing.Sequence[Index] | None = None,
        output_sym_shape: typing.Sequence[typing.Any] | None = None,
        opaque: bytes = b"",
        vjp_symbol: str | typing.Sequence[str] | None = None,
        vjp_input_indices: typing.Sequence[int] | None = None,
        name: str | None = None,
    ) -> SymbolicArray:
        """Trace a single-output opaque ``external_call`` node into TensorIR."""
        in_nodes = tuple(self._as_vibe(inp).node for inp in inputs)
        resolved_indices = (
            tuple(output_indices)
            if output_indices is not None
            else (
                ns._generic_indices(tuple(int(d) for d in output_shape))
                if output_shape is not None
                else None
            )
        )
        return SymbolicArray(
            tensor_ir.external_call(
                symbol,
                in_nodes,
                output_shape=output_shape,
                output_dtype=_norm_dtype(output_dtype),
                output_indices=resolved_indices,
                output_sym_shape=output_sym_shape,
                opaque=opaque,
                vjp_symbol=vjp_symbol,
                vjp_input_indices=vjp_input_indices,
                name=name,
            )
        )

    def external_call_multi(
        self,
        symbol: str,
        inputs: typing.Sequence[object],
        *,
        output_specs: typing.Sequence[tensor_ir.ExternalCallOutputSpec],
        opaque: bytes = b"",
        vjp_symbol: str | typing.Sequence[str] | None = None,
        vjp_input_indices: typing.Sequence[int] | None = None,
        name: str | None = None,
    ) -> tuple[SymbolicArray, ...]:
        """Trace a multi-output opaque ``external_call_multi`` call into TensorIR."""
        in_nodes = tuple(self._as_vibe(inp).node for inp in inputs)
        norm_specs = tuple(
            tensor_ir.ExternalCallOutputSpec(
                shape=sp.shape,
                dtype=_norm_dtype(sp.dtype),
                indices=(
                    sp.indices
                    if sp.indices is not None
                    else (
                        ns._generic_indices(tuple(int(d) for d in sp.shape))
                        if sp.shape is not None
                        else None
                    )
                ),
                sym_shape=sp.sym_shape,
            )
            for sp in output_specs
        )
        nodes = tensor_ir.external_call_multi(
            symbol,
            in_nodes,
            output_specs=norm_specs,
            opaque=opaque,
            vjp_symbol=vjp_symbol,
            vjp_input_indices=vjp_input_indices,
            name=name,
        )
        return tuple(SymbolicArray(nd) for nd in nodes)

    @contextmanager
    def activate(self) -> typing.Generator[ArrayApiTracer, None, None]:
        """Temporarily bind ``__array_namespace__`` and ``device`` on ``SymbolicArray`` during tracing."""

        def _array_namespace(
            _self: SymbolicArray, *, api_version: str | None = None
        ) -> ArrayApiTracer:
            del api_version
            return self

        with _TRACE_PATCH_LOCK:
            orig_getitem = SymbolicArray.__getitem__

            def _getitem(arr_self: SymbolicArray, key: object) -> object:
                if arr_self.dtype == "int64":
                    return self._int_getitem(arr_self, key)
                # Fancy indexing of float tensor by int64 symbolic index (e.g. tbl[atype]).
                if _is_int64_like(key):
                    return self.take(arr_self, key, axis=0)
                # Handle leading constant-zero + runtime int64 index, e.g.
                # coords[arange(1)[:, None, None], masked_nlist] when shape[0] == 1.
                if (
                    isinstance(key, tuple)
                    and len(key) == 2
                    and arr_self.shape[0] == 1
                    and isinstance(key[0], SymbolicArray)
                    and id(key[0].node) in self._const_int_arrays
                    and np.all(self._const_int_arrays[id(key[0].node)] == 0)
                    and _is_int64_like(key[1])
                ):
                    return self.take(orig_getitem(arr_self, 0), key[1], axis=0)
                pref = self._try_prefix_slice(arr_self, key)
                if pref is not None:
                    return pref
                return orig_getitem(arr_self, typing.cast("typing.Any", key))

            patches: tuple[tuple[str, object], ...] = (
                ("__array_namespace__", _array_namespace),
                ("__array_ufunc__", None),
                ("device", "cpu"),
                ("__getitem__", _getitem),
                ("__add__", lambda a, b: self.add(a, b)),
                ("__radd__", lambda a, b: self.add(b, a)),
                ("__sub__", lambda a, b: self.subtract(a, b)),
                ("__rsub__", lambda a, b: self.subtract(b, a)),
                ("__mul__", lambda a, b: self.multiply(a, b)),
                ("__rmul__", lambda a, b: self.multiply(b, a)),
                ("__truediv__", lambda a, b: self.divide(a, b)),
                ("__rtruediv__", lambda a, b: self.divide(b, a)),
                ("__pow__", lambda a, b: self.pow(a, b)),
                ("__eq__", lambda a, b: self.equal(a, b)),
                ("__ne__", lambda a, b: self.not_equal(a, b)),
                ("__lt__", lambda a, b: self.less(a, b)),
                ("__le__", lambda a, b: self.less_equal(a, b)),
                ("__gt__", lambda a, b: self.greater(a, b)),
                ("__ge__", lambda a, b: self.greater_equal(a, b)),
                ("__and__", lambda a, b: self.logical_and(a, b)),
                ("__or__", lambda a, b: self.logical_or(a, b)),
                ("__invert__", lambda a: self.logical_not(a)),
            )
            previous = {
                name: SymbolicArray.__dict__.get(name, _MISSING) for name, _ in patches
            }
            for name, value in patches:
                setattr(SymbolicArray, name, value)
            try:
                yield self
            finally:
                for name, old in previous.items():
                    if old is _MISSING:
                        delattr(SymbolicArray, name)
                    else:
                        setattr(SymbolicArray, name, old)
