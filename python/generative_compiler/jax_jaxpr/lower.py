"""Core JAX ``ClosedJaxpr`` -> TensorIR lowering via :class:`ArrayApiTracer`.

Translates JAX primitive equations (arithmetic, math, comparisons, reductions,
``dot_general``, ``broadcast_in_dim``, ``gather``, ``scatter-add``, ``slice``,
``pad``, ``rev``, ``concatenate``, ``transpose``, ``reshape``, ``squeeze``,
``iota``, ``select_n``, ``stop_gradient``, and nested ``jit`` / ``pjit`` /
``custom_jvp_call`` / ``custom_vjp_call`` / ``scan`` sub-jaxprs) directly into
symbolic dynamic-shape TensorIR without requiring any manual Array-API rewrite.
"""

from __future__ import annotations

import math
import operator
import typing

import numpy as np

from ..array_api.array import SymbolicArray
from ..mlip.array_api_trace import ArrayApiTracer
from ..tensor import ir as tensor_ir


def _require_jax() -> typing.Any:
    try:
        import jax as _jax
    except ImportError as exc:
        raise ImportError(
            "generative_compiler.jax_jaxpr requires JAX "
            "(`pip install 'generative-compiler[jax]'`)."
        ) from exc
    return _jax


def _jax_dtype_to_str(dt: typing.Any, default: str = "float32") -> str:
    if dt is None:
        return default
    np_dt = np.dtype(dt)
    if np_dt == np.float64:
        return "float64"
    if np_dt == np.complex128:
        return "complex128"
    if np_dt == np.complex64:
        return "complex64"
    if np_dt.kind == "f":
        return "float32"
    if np_dt.kind == "b":
        return "bool"
    if np_dt.kind in ("i", "u"):
        return "int64"
    raise ValueError(f"Unsupported JAX dtype: {dt!r}")


def _is_sym(x: typing.Any) -> bool:
    return isinstance(x, SymbolicArray)


def _is_int_expr(x: typing.Any) -> bool:
    """True for ArrayApiTracer deferred integer views (_DeferredIntGather, etc.)."""
    return (
        not isinstance(x, (SymbolicArray, np.ndarray, int, float, bool))
        and hasattr(x, "_ns")
        and getattr(x, "dtype", None) == "int64"
    )


def _split_scan_args(
    params: typing.Mapping[str, typing.Any],
    invals: typing.Sequence[typing.Any],
) -> tuple[list[typing.Any], list[typing.Any], list[typing.Any], int]:
    """Normalize both legacy (``num_consts``/``num_carry``) and JAX 0.12+ (``ft_in``/``ft_out``) scan layouts.

    Returns ``(consts, carry, xs, num_carry)``. Rejects unrecognized parameter
    layouts with an actionable diagnostic rather than guessing zero counts.
    """
    if "num_consts" in params and "num_carry" in params:
        num_consts = int(params["num_consts"])
        num_carry = int(params["num_carry"])
        if num_consts < 0 or num_carry < 0 or num_consts + num_carry > len(invals):
            raise ValueError(
                f"Invalid JAX scan counts num_consts={num_consts}, num_carry={num_carry} "
                f"for {len(invals)} operands"
            )
        consts = list(invals[:num_consts])
        carry = list(invals[num_consts : num_consts + num_carry])
        xs = list(invals[num_consts + num_carry :])
        return consts, carry, xs, num_carry

    if "ft_in" in params and "ft_out" in params:
        ft_in = params["ft_in"]
        ft_out = params["ft_out"]
        if not (
            hasattr(ft_in, "update")
            and hasattr(ft_in, "unpack")
            and hasattr(ft_out, "unpack")
        ):
            raise ValueError(
                f"Unsupported JAX scan ft_in/ft_out container types: "
                f"{type(ft_in).__name__}, {type(ft_out).__name__}"
            )
        unpacked_in = tuple(ft_in.update(invals).unpack())
        if len(unpacked_in) != 3:
            raise ValueError(
                f"Expected JAX scan ft_in to unpack into 3 groups (consts, carry, xs), "
                f"got {len(unpacked_in)}"
            )
        consts, carry, xs = (list(group) for group in unpacked_in)
        unpacked_out = tuple(ft_out.unpack())
        if len(unpacked_out) != 2:
            raise ValueError(
                f"Expected JAX scan ft_out to unpack into 2 groups (carry, ys), "
                f"got {len(unpacked_out)}"
            )
        num_carry = len(list(unpacked_out[0]))
        if num_carry != len(carry):
            raise ValueError(
                f"JAX scan carry arity mismatch: ft_in has {len(carry)} carry leaves, "
                f"ft_out has {num_carry}"
            )
        return consts, carry, xs, num_carry

    raise ValueError(
        "Unrecognized JAX scan parameter layout: expected ('num_consts', 'num_carry') "
        f"or ('ft_in', 'ft_out'), got keys {sorted(params.keys())}"
    )


def _as_np_array(val: typing.Any) -> np.ndarray:
    """Convert a JAX array, NumPy array, or Python scalar to a host NumPy array."""
    if isinstance(val, np.ndarray):
        return val
    return np.asarray(val)


def _reject_leaked_int_shift(x: typing.Any) -> None:
    if isinstance(x, tuple) and len(x) == 3 and x[0] == "_nonneg_shifted":
        raise NotImplementedError(
            f"Runtime integer arithmetic on int64 index tensors (offset {x[2]:+d}) "
            "is not supported outside JAX's negative-index normalization guard."
        )


def _ensure_sym(
    tr: ArrayApiTracer, x: typing.Any, *, dtype: str | None = None
) -> typing.Any:
    _reject_leaked_int_shift(x)
    if isinstance(x, SymbolicArray):
        if dtype is not None and str(x.dtype) != dtype:
            return tr.astype(x, dtype)
        return x
    if _is_int_expr(x):
        if dtype is not None and dtype != "int64":
            return tr.astype(x, dtype)
        return x
    if isinstance(x, (bool, np.bool_)):
        return tr.asarray(bool(x), dtype=dtype or "bool")
    if isinstance(x, (int, np.integer)):
        return tr.asarray(int(x), dtype=dtype or "int64")
    if isinstance(x, (complex, np.complexfloating)):
        c = complex(x)
        real_dt = "float64" if dtype == "complex128" else "float32"
        return tr.complex_compose(
            tr.asarray(c.real, dtype=real_dt),
            tr.asarray(c.imag, dtype=real_dt),
        )
    if isinstance(x, (float, np.floating)):
        if dtype in ("complex64", "complex128"):
            real_dt = "float64" if dtype == "complex128" else "float32"
            return tr.complex_compose(
                tr.asarray(float(x), dtype=real_dt),
                tr.asarray(0.0, dtype=real_dt),
            )
        return tr.asarray(float(x), dtype=dtype or "float64")
    arr = _as_np_array(x)
    return tr.asarray(arr, dtype=dtype or _jax_dtype_to_str(arr.dtype))


def _is_scalar_const(x: typing.Any) -> bool:
    return isinstance(x, (bool, int, float, np.bool_, np.integer, np.floating))


def _scalar_val(x: typing.Any) -> bool | int | float:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    return float(x)


class JaxprLowerer:
    """Lower a JAX ``ClosedJaxpr`` (or ``Jaxpr``) directly into TensorIR.

    Handles dynamic ``(N, E)`` shape anchoring through ``sym_zero_anchors``,
    folds JAX's negative-index normalization (``select_n(idx < 0, idx, idx + D)``)
    back to the original non-negative graph index tensors so dynamic ``N``/``E``
    target symbols are preserved, and lowers ``jax.nn.one_hot`` / constant integer
    array comparisons via fused lookup-table gathers.
    """

    def __init__(
        self,
        closed_jaxpr: typing.Any,
        tracer: ArrayApiTracer,
        *,
        default_float_dtype: str = "float32",
        sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
        nonneg_indices: typing.Sequence[typing.Any] = (),
    ) -> None:
        self.closed_jaxpr = closed_jaxpr
        self.tr = tracer
        self.default_float_dtype = default_float_dtype
        self.sym_zero_anchors: tuple[SymbolicArray, ...] = tuple(sym_zero_anchors)
        self._const_arrays: dict[int, np.ndarray] = {}
        self._const_scalar_fill: dict[int, int] = {}
        # Maps id(sym_int_view) -> underlying 1D SymbolicArray index tensor so
        # broadcast_in_dim(idx, (E, 1)) or reshape(idx, (N, 1)) keeps its origin.
        self._int_1d_origin: dict[int, typing.Any] = {}
        self._nonneg_ids: set[int] = set()
        # Maps id(bool_sym) -> index tensor x whenever bool_sym == (x < 0) and x is non-negative.
        self._lt_zero_nonneg: dict[int, typing.Any] = {}
        # Maps id(bool_sym) -> int64 index tensor x whenever bool_sym == (x < 0)
        # so JAX's canonical negative-index wrap guard `select_n(x < 0, x, x + D)`
        # folds cleanly back to `x` even when `nonneg_indices` was not passed.
        self._lt_zero_int: dict[int, typing.Any] = {}
        for idx in nonneg_indices:
            self._mark_nonneg(idx, origin_1d=idx)

    def _mark_nonneg(
        self, val: typing.Any, *, origin_1d: typing.Any | None = None
    ) -> None:
        self._nonneg_ids.add(id(val))
        if origin_1d is not None:
            self._int_1d_origin[id(val)] = origin_1d

    def _register_const(self, sym: typing.Any, arr: np.ndarray) -> typing.Any:
        self._const_arrays[id(sym)] = np.asarray(arr)
        return sym

    def _get_const(self, val: typing.Any) -> np.ndarray | None:
        if id(val) in self._const_arrays:
            return self._const_arrays[id(val)]
        if _is_scalar_const(val):
            return np.asarray(val)
        return None

    def _anchor_shape(
        self, shape: tuple[int, ...], fill_val: typing.Any, dtype: str
    ) -> SymbolicArray:
        """Create a filled tensor anchoring any traced dynamic dimension to its SymDim."""
        tr = self.tr
        if dtype in ("float32", "float64"):
            for sym_z in self.sym_zero_anchors:
                dim_sz = sym_z.shape[0]
                if dim_sz in shape:
                    ax = shape.index(dim_sz)
                    z = sym_z if str(sym_z.dtype) == dtype else tr.astype(sym_z, dtype)
                    view_shape = tuple(
                        dim_sz if i == ax else 1 for i in range(len(shape))
                    )
                    base = tr.broadcast_to(tr.reshape(z, view_shape), shape)
                    return base if float(fill_val) == 0.0 else (base + float(fill_val))
        return tr.full(shape, fill_val, dtype=dtype)

    def _has_dynamic_anchor(self, dim_sz: int) -> bool:
        return any(sym_z.shape[0] == dim_sz for sym_z in self.sym_zero_anchors)

    def _cast_sym(self, x: typing.Any, target_dt: str) -> typing.Any:
        _reject_leaked_int_shift(x)
        tr = self.tr
        c = self._get_const(x)
        if c is not None:
            if c.ndim == 0:
                if target_dt == "bool":
                    return bool(c.item())
                if target_dt == "int64":
                    return int(c.item())
                if target_dt in ("complex64", "complex128"):
                    return complex(c.item())
                return float(c.item())
            np_dt = {
                "float64": np.float64,
                "float32": np.float32,
                "complex64": np.complex64,
                "complex128": np.complex128,
                "bool": np.bool_,
                "int64": np.int64,
            }[target_dt]
            cast_arr = c.astype(np_dt)
            sym = tr.asarray(cast_arr, dtype=target_dt)
            return self._register_const(sym, cast_arr)
        if _is_sym(x):
            x_dt = str(x.dtype)
            if x_dt == target_dt:
                return x
            if x_dt == "bool" and target_dt in ("float32", "float64"):
                return tr.where(
                    x,
                    tr.asarray(1.0, dtype=target_dt),
                    tr.asarray(0.0, dtype=target_dt),
                )
            res = tr.astype(x, target_dt)
            if id(x) in self._nonneg_ids and target_dt == "int64":
                self._mark_nonneg(res, origin_1d=self._int_1d_origin.get(id(x), x))
            if id(x) in self._const_scalar_fill and target_dt == "int64":
                self._const_scalar_fill[id(res)] = self._const_scalar_fill[id(x)]
            return res
        return _ensure_sym(tr, x, dtype=target_dt)

    def _promote_bin(
        self, a: typing.Any, b: typing.Any
    ) -> tuple[SymbolicArray, SymbolicArray]:
        if _is_sym(a) and _is_sym(b):
            a_dt, b_dt = str(a.dtype), str(b.dtype)
            if a_dt == b_dt:
                return a, b
            if "complex128" in (a_dt, b_dt) or (
                "complex64" in (a_dt, b_dt) and "float64" in (a_dt, b_dt)
            ):
                return self._cast_sym(a, "complex128"), self._cast_sym(b, "complex128")
            if "complex64" in (a_dt, b_dt):
                return self._cast_sym(a, "complex64"), self._cast_sym(b, "complex64")
            if "float64" in (a_dt, b_dt):
                return self._cast_sym(a, "float64"), self._cast_sym(b, "float64")
            if "float32" in (a_dt, b_dt):
                return self._cast_sym(a, "float32"), self._cast_sym(b, "float32")
            return a, b
        if _is_sym(a):
            a_dt = str(a.dtype)
            if a_dt in ("int64", "bool") and isinstance(b, (float, np.floating)):
                dt = self.default_float_dtype
                return self._cast_sym(a, dt), _ensure_sym(self.tr, b, dtype=dt)
            return a, _ensure_sym(self.tr, b, dtype=a_dt)
        if _is_sym(b):
            b_dt = str(b.dtype)
            if b_dt in ("int64", "bool") and isinstance(a, (float, np.floating)):
                dt = self.default_float_dtype
                return _ensure_sym(self.tr, a, dtype=dt), self._cast_sym(b, dt)
            return _ensure_sym(self.tr, a, dtype=b_dt), b
        if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
            dt = self.default_float_dtype
            return _ensure_sym(self.tr, a, dtype=dt), _ensure_sym(self.tr, b, dtype=dt)
        return _ensure_sym(self.tr, a), _ensure_sym(self.tr, b)

    def _const_to_value(self, raw: typing.Any) -> typing.Any:
        arr = _as_np_array(raw)
        if arr.ndim == 0:
            if arr.dtype.kind == "b":
                return bool(arr.item())
            if arr.dtype.kind in ("i", "u"):
                return int(arr.item())
            if arr.dtype.kind == "c":
                return complex(arr.item())
            return float(arr.item())
        dt = _jax_dtype_to_str(arr.dtype, self.default_float_dtype)
        sym = self.tr.asarray(arr, dtype=dt)
        return self._register_const(sym, arr)

    def _unwrap_1d_idx(self, idx_obj: typing.Any) -> typing.Any:
        _reject_leaked_int_shift(idx_obj)
        if id(idx_obj) in self._int_1d_origin:
            return self._int_1d_origin[id(idx_obj)]
        cur = idx_obj
        # Only unwrap pure shape views (`index is None`); preserve deferred gathers.
        while hasattr(cur, "source") and getattr(cur, "index", None) is None:
            cur = cur.source
        if _is_sym(cur):
            return cur if cur.ndim == 1 else self.tr.reshape(cur, (-1,))
        if hasattr(cur, "shape"):
            return cur if len(cur.shape) == 1 else self.tr.reshape(cur, (-1,))
        return _ensure_sym(self.tr, cur, dtype="int64")

    def run(self, *args: typing.Any) -> typing.Any:
        """Execute the root ``ClosedJaxpr`` against symbolic/array arguments."""
        outs = self._eval_jaxpr(
            self.closed_jaxpr.jaxpr,
            self.closed_jaxpr.consts,
            args,
        )
        for val in outs:
            _reject_leaked_int_shift(val)
        if len(outs) == 1:
            return outs[0]
        return tuple(outs)

    def _eval_jaxpr(
        self,
        jaxpr: typing.Any,
        consts: typing.Sequence[typing.Any],
        args: typing.Sequence[typing.Any],
    ) -> list[typing.Any]:
        from jax.extend.core import Literal

        env: dict[typing.Any, typing.Any] = {}
        for var, cval in zip(jaxpr.constvars, consts, strict=True):
            env[var] = self._const_to_value(cval)
        for var, aval in zip(jaxpr.invars, args, strict=True):
            env[var] = aval

        def _read(atom: typing.Any) -> typing.Any:
            if isinstance(atom, Literal):
                return self._const_to_value(atom.val)
            return env[atom]

        for eqn in jaxpr.eqns:
            invals = [_read(v) for v in eqn.invars]
            outvals = self._eval_eqn(eqn, invals)
            if not eqn.primitive.multiple_results:
                outvals = [outvals]
            for var, val in zip(eqn.outvars, outvals, strict=True):
                env[var] = val

        return [_read(v) for v in jaxpr.outvars]

    def _lower_int_array_compare(
        self,
        op_name: str,
        sym_int: typing.Any,
        const_arr: np.ndarray,
        out_shape: tuple[int, ...],
    ) -> SymbolicArray:
        """Lower comparison between a bounded symbolic int64 tensor and a constant int array."""
        tr = self.tr
        origin = self._int_1d_origin.get(id(sym_int), sym_int)
        bound = tr._int_value_bound(origin)
        if bound is None:
            raise ValueError(
                f"Cannot compare symbolic int64 tensor against non-scalar constant array "
                f"with shape {const_arr.shape} without a registered value_bound."
            )
        cmp_fn = {
            "eq": operator.eq,
            "ne": operator.ne,
            "lt": operator.lt,
            "le": operator.le,
            "gt": operator.gt,
            "ge": operator.ge,
        }[op_name]
        # Construct LUT of shape (bound, *trailing) where trailing dims match const_arr.
        sym_shape = tuple(sym_int.shape)
        # Find which axis in sym_shape carries the 1D origin length.
        orig_len = origin.shape[0]
        dyn_axis = sym_shape.index(orig_len)
        # Reshape const_arr to match out_shape with axis dyn_axis collapsed to 1.
        c_bc = np.broadcast_to(
            const_arr, tuple(1 if i == dyn_axis else d for i, d in enumerate(out_shape))
        )
        vals = np.arange(bound, dtype=np.int64)
        v_shape = tuple(bound if i == dyn_axis else 1 for i in range(len(out_shape)))
        lut_bool = cmp_fn(vals.reshape(v_shape), c_bc)
        # Move dyn_axis to axis 0 so tr.take(lut, origin, axis=0) gathers along axis 0.
        lut_axis0 = np.moveaxis(lut_bool, dyn_axis, 0).astype(np.float32)
        lut_sym = tr.asarray(lut_axis0, dtype="float32")
        gathered = tr.take(lut_sym, origin, axis=0)
        if dyn_axis != 0:
            perm = (
                list(range(1, dyn_axis + 1))
                + [0]
                + list(range(dyn_axis + 1, len(out_shape)))
            )
            gathered = tr.permute_dims(gathered, tuple(perm))
        return tr.greater(gathered, 0.5)

    def _lower_dot_general(
        self,
        lhs: typing.Any,
        rhs: typing.Any,
        dimension_numbers: typing.Any,
        out_shape: tuple[int, ...],
        preferred_element_type: typing.Any = None,
    ) -> SymbolicArray:
        tr = self.tr
        (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
        lhs_s, rhs_s = self._promote_bin(lhs, rhs)
        if preferred_element_type is not None:
            pref_dt = _jax_dtype_to_str(
                preferred_element_type, self.default_float_dtype
            )
            lhs_s = self._cast_sym(lhs_s, pref_dt)
            rhs_s = self._cast_sym(rhs_s, pref_dt)

        if not lhs_batch and not rhs_batch:
            if (
                lhs_s.ndim == 2
                and rhs_s.ndim == 2
                and tuple(lhs_contract) == (1,)
                and tuple(rhs_contract) == (0,)
            ):
                return tr.matmul(lhs_s, rhs_s)
            res = tr.tensordot(
                lhs_s, rhs_s, axes=(tuple(lhs_contract), tuple(rhs_contract))
            )
            if tuple(res.shape) != out_shape:
                res = tr.reshape(res, out_shape)
            return res

        # Batched general contraction: permute to (batch..., free..., contract...)
        # and (batch..., contract..., free...), invoke batched tr.matmul, reshape.
        lhs_free = tuple(
            i for i in range(lhs_s.ndim) if i not in lhs_batch and i not in lhs_contract
        )
        rhs_free = tuple(
            i for i in range(rhs_s.ndim) if i not in rhs_batch and i not in rhs_contract
        )
        lhs_perm = tuple(lhs_batch) + lhs_free + tuple(lhs_contract)
        rhs_perm = tuple(rhs_batch) + tuple(rhs_contract) + rhs_free
        if lhs_perm != tuple(range(lhs_s.ndim)):
            lhs_s = tr.permute_dims(lhs_s, lhs_perm)
        if rhs_perm != tuple(range(rhs_s.ndim)):
            rhs_s = tr.permute_dims(rhs_s, rhs_perm)

        batch_shape = tuple(lhs_s.shape[i] for i in range(len(lhs_batch)))
        n_b = len(batch_shape)
        m_dim = math.prod(lhs_s.shape[n_b : n_b + len(lhs_free)]) if lhs_free else 1
        k_dim = math.prod(lhs_s.shape[n_b + len(lhs_free) :]) if lhs_contract else 1
        n_dim = math.prod(rhs_s.shape[n_b + len(rhs_contract) :]) if rhs_free else 1

        lhs_3d = tr.reshape(lhs_s, batch_shape + (m_dim, k_dim))
        rhs_3d = tr.reshape(rhs_s, batch_shape + (k_dim, n_dim))
        out = tr.matmul(lhs_3d, rhs_3d)
        if tuple(out.shape) != out_shape:
            out = tr.reshape(out, out_shape)
        return out

    def _lower_broadcast_in_dim(
        self,
        x: typing.Any,
        shape: tuple[int, ...],
        broadcast_dimensions: tuple[int, ...],
        out_dtype: str | None = None,
    ) -> typing.Any:
        tr = self.tr
        c = self._get_const(x)
        if c is not None and not any(self._has_dynamic_anchor(d) for d in shape):
            # Pure constant broadcast with no dynamic axes -> fold in NumPy!
            if not broadcast_dimensions:
                arr = np.broadcast_to(c, shape).copy()
            else:
                src = c
                bdims = list(broadcast_dimensions)
                if bdims != sorted(bdims):
                    order = tuple(int(i) for i in np.argsort(bdims))
                    src = np.transpose(src, order)
                    bdims = [bdims[i] for i in order]
                vshape = [1] * len(shape)
                for i, d in enumerate(bdims):
                    vshape[d] = src.shape[i]
                arr = np.broadcast_to(src.reshape(vshape), shape).copy()
            dt = out_dtype or _jax_dtype_to_str(arr.dtype, self.default_float_dtype)
            arr = arr.astype(np.dtype(dt), copy=False)
            sym = tr.asarray(arr, dtype=dt)
            return self._register_const(sym, arr)

        if _is_scalar_const(x):
            val = _scalar_val(x)
            if isinstance(val, bool):
                dt = "bool"
            elif isinstance(val, int):
                dt = "int64"
            else:
                dt = self.default_float_dtype
            res = self._anchor_shape(shape, val, dt)
            if isinstance(val, int) and not isinstance(val, bool):
                self._const_scalar_fill[id(res)] = val
            return res

        sym = _ensure_sym(tr, x)
        bdims = tuple(int(d) for d in broadcast_dimensions)
        if bdims and list(bdims) != sorted(bdims):
            order = tuple(int(i) for i in np.argsort(bdims))
            sym = tr.permute_dims(sym, order)
            bdims = tuple(bdims[i] for i in order)

        vshape = [1] * len(shape)
        for i, d in enumerate(bdims):
            vshape[d] = sym.shape[i]
        vshape_t = tuple(vshape)
        reshaped = sym if tuple(sym.shape) == vshape_t else tr.reshape(sym, vshape_t)

        # Propagate 1D int64 index origin when expanding (E,) -> (E, 1) etc.
        is_nonneg = id(x) in self._nonneg_ids
        is_1d_int = (
            (_is_sym(x) or _is_int_expr(x))
            and str(x.dtype) == "int64"
            and getattr(x, "ndim", 0) == 1
        )
        origin_1d = self._int_1d_origin.get(id(x), x if is_1d_int else None)

        if vshape_t == shape:
            res = reshaped
        else:
            # Check if any newly-broadcast axis matches a dynamic SymDim anchor (N or E).
            new_dyn = any(
                vshape_t[i] == 1
                and shape[i] != 1
                and self._has_dynamic_anchor(shape[i])
                for i in range(len(shape))
            )
            if new_dyn and str(reshaped.dtype) in ("float32", "float64"):
                anchor = self._anchor_shape(shape, 0.0, str(reshaped.dtype))
                res = reshaped + anchor
            else:
                res = tr.broadcast_to(reshaped, shape)

        if is_nonneg:
            self._mark_nonneg(res, origin_1d=origin_1d)
        elif origin_1d is not None:
            self._int_1d_origin[id(res)] = origin_1d
        if id(x) in self._const_scalar_fill:
            self._const_scalar_fill[id(res)] = self._const_scalar_fill[id(x)]
        return res

    def _lower_gather(
        self,
        operand: typing.Any,
        start_indices: typing.Any,
        params: dict[str, typing.Any],
        out_shape: tuple[int, ...],
    ) -> typing.Any:
        tr = self.tr
        dnums = params["dimension_numbers"]
        slice_sizes = tuple(int(s) for s in params["slice_sizes"])
        op_s = _ensure_sym(tr, operand)

        # Multi-axis index gather produced by concatenating index columns, e.g.
        # w_pair[dte, 0] or w_pair[dte, ste].
        if isinstance(start_indices, tuple) and start_indices[0] == "_multi_idx":
            cols = start_indices[1]
            if len(cols) == len(dnums.start_index_map):
                cur = op_s
                # Map original operand axes to current axes as we collapse static slices.
                axis_map = list(range(op_s.ndim))
                dyn_axes: list[tuple[int, typing.Any]] = []
                for orig_ax, col in zip(dnums.start_index_map, cols, strict=True):
                    c_col = self._get_const(col)
                    cur_ax = axis_map.index(orig_ax)
                    if id(col) in self._const_scalar_fill:
                        idx_val = self._const_scalar_fill[id(col)]
                        sl = tuple(
                            idx_val if d == cur_ax else slice(None)
                            for d in range(cur.ndim)
                        )
                        cur = cur[sl]
                        axis_map.pop(cur_ax)
                    elif c_col is not None and np.all(c_col == c_col.flat[0]):
                        idx_val = int(c_col.flat[0])
                        sl = tuple(
                            idx_val if d == cur_ax else slice(None)
                            for d in range(cur.ndim)
                        )
                        cur = cur[sl]
                        axis_map.pop(cur_ax)
                    else:
                        dyn_axes.append((orig_ax, self._unwrap_1d_idx(col)))

                if len(dyn_axes) == 1:
                    orig_ax, idx_1d = dyn_axes[0]
                    cur_ax = axis_map.index(orig_ax)
                    res = tr.take(cur, idx_1d, axis=cur_ax)
                    if tuple(res.shape) != out_shape:
                        res = tr.reshape(res, out_shape)
                    return res
                if len(dyn_axes) >= 2:
                    axes_and_indices = [
                        (axis_map.index(orig_ax), idx_1d)
                        for orig_ax, idx_1d in dyn_axes
                    ]
                    res = tr.indexed_select(cur, axes_and_indices)
                    if tuple(res.shape) != out_shape:
                        res = tr.reshape(res, out_shape)
                    return res

        # Constant single-element / static slice gather (e.g. x[:, 0] or x[2]).
        c_idx = self._get_const(start_indices)
        if c_idx is not None and c_idx.size == len(dnums.start_index_map):
            flat_starts = [int(v) for v in c_idx.reshape(-1)]
            starts = [0] * op_s.ndim
            for dim, s_val in zip(dnums.start_index_map, flat_starts, strict=True):
                starts[dim] = s_val
            slices = tuple(
                slice(starts[d], starts[d] + slice_sizes[d]) for d in range(op_s.ndim)
            )
            sliced = op_s[slices]
            if tuple(sliced.shape) != out_shape:
                sliced = tr.reshape(sliced, out_shape)
            return sliced

        # Standard single-axis gather: h[si], h[di], w[dt], jnp.take(x, idx, axis=ax).
        if (
            len(dnums.start_index_map) == 1
            and len(dnums.collapsed_slice_dims) == 1
            and dnums.start_index_map == dnums.collapsed_slice_dims
            and not dnums.operand_batching_dims
            and not dnums.start_indices_batching_dims
        ):
            axis = int(dnums.start_index_map[0])
            if slice_sizes[axis] == 1 and all(
                slice_sizes[d] == op_s.shape[d] for d in range(op_s.ndim) if d != axis
            ):
                idx = self._unwrap_1d_idx(start_indices)
                res = tr.take(op_s, idx, axis=axis)
                # Ensure output axis order matches dnums.offset_dims.
                if tuple(res.shape) != out_shape:
                    res = tr.reshape(res, out_shape)
                return res

        # Multi-index / flattened constant gather fallback.
        if c_idx is not None and len(dnums.start_index_map) == 1:
            axis = int(dnums.start_index_map[0])
            idx_1d = tr.asarray(c_idx.reshape(-1).astype(np.int64), dtype="int64")
            res = tr.take(op_s, idx_1d, axis=axis)
            if tuple(res.shape) != out_shape:
                res = tr.reshape(res, out_shape)
            return res

        raise NotImplementedError(
            f"Unsupported JAX gather pattern: dnums={dnums}, slice_sizes={slice_sizes}, "
            f"operand_shape={op_s.shape}, indices_shape={getattr(start_indices, 'shape', ())}"
        )

    def _lower_scatter(
        self,
        op_name: str,
        operand: typing.Any,
        scatter_indices: typing.Any,
        updates: typing.Any,
        params: dict[str, typing.Any],
    ) -> SymbolicArray:
        tr = self.tr
        dnums = params["dimension_numbers"]
        op_s = _ensure_sym(tr, operand)
        upd_s = _ensure_sym(tr, updates, dtype=str(op_s.dtype))

        if (
            len(dnums.scatter_dims_to_operand_dims) == 1
            and len(dnums.inserted_window_dims) == 1
            and dnums.scatter_dims_to_operand_dims == dnums.inserted_window_dims
            and not dnums.operand_batching_dims
            and not dnums.scatter_indices_batching_dims
        ):
            axis = int(dnums.scatter_dims_to_operand_dims[0])
            idx = self._unwrap_1d_idx(scatter_indices)
            if op_name == "scatter-add":
                return tr.scatter_add(op_s, idx, upd_s, axis=axis)
            if op_name == "scatter-max":
                return tr.scatter_max(op_s, idx, upd_s, axis=axis)

        raise NotImplementedError(
            f"Unsupported JAX {op_name} pattern: dnums={dnums}, "
            f"operand_shape={op_s.shape}, updates_shape={upd_s.shape}"
        )

    def _eval_eqn(self, eqn: typing.Any, invals: list[typing.Any]) -> typing.Any:
        tr = self.tr
        name = eqn.primitive.name
        params = eqn.params
        out_aval = eqn.outvars[0].aval if len(eqn.outvars) == 1 else None
        out_shape = (
            tuple(int(d) for d in out_aval.shape)
            if out_aval is not None and hasattr(out_aval, "shape")
            else ()
        )

        # --- Sub-jaxprs (jit / pjit / custom_jvp / custom_vjp / remat / scan) ---
        if name in ("jit", "pjit"):
            sub = params["jaxpr"]
            if params.get("name") == "solve" and len(invals) == 2:
                # Only recognize JAX's own linalg.solve wrapper (which contains an LU
                # or triangular_solve sub-equation), never arbitrary user functions named `solve`.
                def _has_lu_or_trsm(jpr: typing.Any) -> bool:
                    for eq in jpr.eqns:
                        pn = eq.primitive.name
                        if pn in ("lu", "triangular_solve", "getrf"):
                            return True
                        for sub_k in ("jaxpr", "call_jaxpr"):
                            if sub_k in eq.params:
                                nested = eq.params[sub_k]
                                nested_j = (
                                    nested.jaxpr if hasattr(nested, "jaxpr") else nested
                                )
                                if _has_lu_or_trsm(nested_j):
                                    return True
                    return False

                if _has_lu_or_trsm(sub.jaxpr):
                    return [
                        tr.solve(_ensure_sym(tr, invals[0]), _ensure_sym(tr, invals[1]))
                    ]
            return self._eval_jaxpr(sub.jaxpr, sub.consts, invals)

        if name in ("xla_call", "custom_jvp_call", "custom_vjp_call"):
            sub = params["call_jaxpr"]
            return self._eval_jaxpr(sub.jaxpr, sub.consts, invals)

        if name in ("remat2", "checkpoint"):
            sub = params["jaxpr"]
            if hasattr(sub, "jaxpr"):
                return self._eval_jaxpr(sub.jaxpr, sub.consts, invals)
            return self._eval_jaxpr(sub, (), invals)

        if name == "scan":
            sub = params["jaxpr"]
            length = int(params["length"])
            reverse = bool(params.get("reverse", False))
            consts, carry, xs, num_carry = _split_scan_args(params, invals)
            ys_accum: list[list[typing.Any]] | None = None
            steps = range(length - 1, -1, -1) if reverse else range(length)
            for i in steps:
                x_i = [_ensure_sym(tr, x)[i] for x in xs]
                step_outs = self._eval_jaxpr(
                    sub.jaxpr, sub.consts, list(consts) + carry + x_i
                )
                carry = list(step_outs[:num_carry])
                y_i = step_outs[num_carry:]
                if ys_accum is None:
                    ys_accum = [[] for _ in y_i]
                for k, yk in enumerate(y_i):
                    ys_accum[k].append(yk)
            stacked_ys: list[typing.Any] = []
            if ys_accum:
                for ys_k in ys_accum:
                    if reverse:
                        ys_k.reverse()
                    stacked_ys.append(tr.stack(ys_k, axis=0))
            return carry + stacked_ys

        # --- Alias / copy / stop_gradient / dtype conversion ---
        if name == "copy":
            return invals[0]

        if name == "stop_gradient":
            if _is_sym(invals[0]):
                return tr.stop_gradient(invals[0])
            return invals[0]

        if name == "convert_element_type":
            target_dt = _jax_dtype_to_str(params["new_dtype"], self.default_float_dtype)
            return self._cast_sym(invals[0], target_dt)

        if name == "iota":
            dim = int(params["dimension"])
            shape = tuple(int(d) for d in params["shape"])
            dt = _jax_dtype_to_str(params["dtype"], self.default_float_dtype)
            np_dt = {
                "float64": np.float64,
                "float32": np.float32,
                "bool": np.bool_,
                "int64": np.int64,
            }[dt]
            vec = np.arange(shape[dim], dtype=np_dt)
            vshape = tuple(shape[dim] if i == dim else 1 for i in range(len(shape)))
            arr = np.broadcast_to(vec.reshape(vshape), shape).copy()
            sym = tr.asarray(arr, dtype=dt)
            return self._register_const(sym, arr)

        # --- Arithmetic & binary ops ---
        if name == "add":
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            if ca is not None and cb is not None:
                res_arr = ca + cb
                return self._const_to_value(res_arr)
            # Preserve int64 + scalar_const (such as JAX's negative-index wrap
            # guard `idx + D`) as a deferred sentinel so `select_n(idx < 0, idx, idx + D)`
            # can fold back to `idx` without pushing int64 into floating arithmetic.
            if (
                id(a) in self._nonneg_ids
                or _is_int_expr(a)
                or (_is_sym(a) and str(a.dtype) == "int64")
            ) and _is_scalar_const(b):
                return ("_nonneg_shifted", a, int(b))
            if (
                id(b) in self._nonneg_ids
                or _is_int_expr(b)
                or (_is_sym(b) and str(b.dtype) == "int64")
            ) and _is_scalar_const(a):
                return ("_nonneg_shifted", b, int(a))
            sa, sb = self._promote_bin(a, b)
            return sa + sb

        if name == "sub":
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            if ca is not None and cb is not None:
                return self._const_to_value(ca - cb)
            sa, sb = self._promote_bin(a, b)
            return sa - sb

        if name == "mul":
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            if ca is not None and cb is not None:
                return self._const_to_value(ca * cb)
            sa, sb = self._promote_bin(a, b)
            return sa * sb

        if name == "div":
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            if ca is not None and cb is not None:
                return self._const_to_value(ca / cb)
            sa, sb = self._promote_bin(a, b)
            return sa / sb

        if name == "pow":
            a, b = invals
            if _is_scalar_const(b):
                x = _ensure_sym(tr, a)
                exp = float(b)
                if exp == 2.0:
                    return x * x
                if exp == 3.0:
                    return x * x * x
                if exp == 0.5:
                    return tr.sqrt(x)
                if exp == -1.0:
                    return 1.0 / x
                return x**exp
            sa, sb = self._promote_bin(a, b)
            return sa**sb

        if name == "integer_pow":
            y = int(params["y"])
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.power(ca, y))
            x = _ensure_sym(tr, invals[0])
            if y == 0:
                return tr.ones_like(x)
            if y == 1:
                return x
            if y == 2:
                return x * x
            if y == 3:
                return x * x * x
            if y == -1:
                return 1.0 / x
            if y == -2:
                return 1.0 / (x * x)
            return x ** float(y)

        if name == "max":
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            if ca is not None and cb is not None:
                return self._const_to_value(np.maximum(ca, cb))
            sa, sb = self._promote_bin(a, b)
            return tr.maximum(sa, sb)

        if name == "min":
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            if ca is not None and cb is not None:
                return self._const_to_value(np.minimum(ca, cb))
            sa, sb = self._promote_bin(a, b)
            return tr.minimum(sa, sb)

        if name == "atan2":
            sa, sb = self._promote_bin(invals[0], invals[1])
            return tr.atan2(sa, sb)

        # --- Unary math ---
        if name == "neg":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(-ca)
            return -_ensure_sym(tr, invals[0])

        if name == "abs":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.abs(ca))
            return tr.abs(_ensure_sym(tr, invals[0]))

        if name == "square":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.square(ca))
            x = _ensure_sym(tr, invals[0])
            return x * x

        if name == "sqrt":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.sqrt(ca))
            return tr.sqrt(_ensure_sym(tr, invals[0]))

        if name == "rsqrt":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(1.0 / np.sqrt(ca))
            return 1.0 / tr.sqrt(_ensure_sym(tr, invals[0]))

        if name == "cbrt":
            x = _ensure_sym(tr, invals[0])
            return tr.where(
                tr.greater_equal(x, 0.0),
                tr.abs(x) ** (1.0 / 3.0),
                -(tr.abs(x) ** (1.0 / 3.0)),
            )

        if name == "exp":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.exp(ca))
            return tr.exp(_ensure_sym(tr, invals[0]))

        if name == "exp2":
            x = _ensure_sym(tr, invals[0])
            return tr.exp(x * math.log(2.0))

        if name == "expm1":
            return tr.exp(_ensure_sym(tr, invals[0])) - 1.0

        if name == "log":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.log(ca))
            return tr.log(_ensure_sym(tr, invals[0]))

        if name == "log1p":
            return tr.log1p(_ensure_sym(tr, invals[0]))

        if name == "sin":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.sin(ca))
            return tr.sin(_ensure_sym(tr, invals[0]))

        if name == "cos":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.cos(ca))
            return tr.cos(_ensure_sym(tr, invals[0]))

        if name == "tan":
            x = _ensure_sym(tr, invals[0])
            return tr.sin(x) / tr.cos(x)

        if name == "sinh":
            x = _ensure_sym(tr, invals[0])
            return 0.5 * (tr.exp(x) - tr.exp(-x))

        if name == "cosh":
            x = _ensure_sym(tr, invals[0])
            return 0.5 * (tr.exp(x) + tr.exp(-x))

        if name == "tanh":
            return tr.tanh(_ensure_sym(tr, invals[0]))

        if name == "floor":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.floor(ca))
            return tr.floor(_ensure_sym(tr, invals[0]))

        if name == "round":
            method = params.get("rounding_method", 0)
            is_away_from_zero = (
                isinstance(method, int) and method == 0
            ) or "AWAY_FROM_ZERO" in str(method)
            ca = self._get_const(invals[0])
            if ca is not None:
                if is_away_from_zero:
                    return self._const_to_value(
                        np.sign(ca) * np.floor(np.abs(ca) + 0.5)
                    )
                return self._const_to_value(np.round(ca))
            x = _ensure_sym(tr, invals[0])
            if is_away_from_zero:
                return tr.where(
                    tr.greater_equal(x, 0.0),
                    tr.floor(x + 0.5),
                    -tr.floor(-x + 0.5),
                )
            return tr.round(x)

        if name == "rem":
            # XLA/JAX lax.rem is C-style truncated remainder (fmod: sign matches dividend).
            ca = self._get_const(invals[0])
            cb = self._get_const(invals[1])
            if ca is not None and cb is not None:
                return self._const_to_value(np.fmod(ca, cb))
            a, b = self._promote_bin(invals[0], invals[1])
            q = a / b
            q_trunc = tr.where(tr.greater_equal(q, 0.0), tr.floor(q), -tr.floor(-q))
            return a - b * q_trunc

        if name == "logistic":
            x = _ensure_sym(tr, invals[0])
            return 0.5 * (1.0 + tr.tanh(0.5 * x))

        if name == "erf":
            return tr.erf(_ensure_sym(tr, invals[0]))

        if name == "erfc":
            return tr.erfc(_ensure_sym(tr, invals[0]))

        if name == "sign":
            x = _ensure_sym(tr, invals[0])
            dt = str(x.dtype)
            return tr.where(
                tr.greater(x, 0.0),
                tr.asarray(1.0, dtype=dt),
                tr.where(
                    tr.less(x, 0.0),
                    tr.asarray(-1.0, dtype=dt),
                    tr.asarray(0.0, dtype=dt),
                ),
            )

        if name == "is_finite":
            return tr.isfinite(_ensure_sym(tr, invals[0]))

        # --- Comparisons & logic ---
        if name in ("eq", "ne", "lt", "le", "gt", "ge"):
            a, b = invals
            ca, cb = self._get_const(a), self._get_const(b)
            op_map = {
                "eq": operator.eq,
                "ne": operator.ne,
                "lt": operator.lt,
                "le": operator.le,
                "gt": operator.gt,
                "ge": operator.ge,
            }
            if ca is not None and cb is not None:
                return self._const_to_value(op_map[name](ca, cb))

            # Recognize JAX's negative-index normalization: lt(nonneg_idx, 0)
            if (
                name == "lt"
                and id(a) in self._nonneg_ids
                and _is_scalar_const(b)
                and int(b) == 0
            ):
                res = ("_lt_zero_false", a)
                self._lt_zero_nonneg[id(res)] = a
                return res
            if (
                name == "lt"
                and (_is_sym(a) or _is_int_expr(a))
                and str(a.dtype) == "int64"
                and _is_scalar_const(b)
                and int(b) == 0
            ):
                # Materialize the boolean comparison for general consumers while
                # tagging `a` so `select_n(a < 0, a, a + D)` folds back to `a`.
                res = tr.less(a, 0)
                self._lt_zero_int[id(res)] = a
                return res

            # Handle symbolic int64 array vs constant int array (e.g. jax.nn.one_hot).
            if (
                (_is_sym(a) or _is_int_expr(a))
                and str(a.dtype) == "int64"
                and cb is not None
                and cb.ndim > 0
            ):
                return self._lower_int_array_compare(name, a, cb, out_shape)
            if (
                (_is_sym(b) or _is_int_expr(b))
                and str(b.dtype) == "int64"
                and ca is not None
                and ca.ndim > 0
            ):
                flip = {
                    "eq": "eq",
                    "ne": "ne",
                    "lt": "gt",
                    "le": "ge",
                    "gt": "lt",
                    "ge": "le",
                }
                return self._lower_int_array_compare(flip[name], b, ca, out_shape)

            tr_cmp = {
                "eq": tr.equal,
                "ne": tr.not_equal,
                "lt": tr.less,
                "le": tr.less_equal,
                "gt": tr.greater,
                "ge": tr.greater_equal,
            }[name]
            sa, sb = self._promote_bin(a, b)
            if str(sa.dtype) == "bool" and str(sb.dtype) == "bool":
                if name == "ne":
                    return tr.logical_or(
                        tr.logical_and(sa, tr.logical_not(sb)),
                        tr.logical_and(tr.logical_not(sa), sb),
                    )
                if name == "eq":
                    return tr.logical_or(
                        tr.logical_and(sa, sb),
                        tr.logical_and(tr.logical_not(sa), tr.logical_not(sb)),
                    )
            return tr_cmp(sa, sb)

        if name == "not":
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.logical_not(ca))
            return tr.logical_not(_ensure_sym(tr, invals[0], dtype="bool"))

        if name == "and":
            ca, cb = self._get_const(invals[0]), self._get_const(invals[1])
            if ca is not None and cb is not None:
                return self._const_to_value(np.logical_and(ca, cb))
            return tr.logical_and(
                _ensure_sym(tr, invals[0], dtype="bool"),
                _ensure_sym(tr, invals[1], dtype="bool"),
            )

        if name == "or":
            ca, cb = self._get_const(invals[0]), self._get_const(invals[1])
            if ca is not None and cb is not None:
                return self._const_to_value(np.logical_or(ca, cb))
            return tr.logical_or(
                _ensure_sym(tr, invals[0], dtype="bool"),
                _ensure_sym(tr, invals[1], dtype="bool"),
            )

        if name == "xor":
            a = _ensure_sym(tr, invals[0], dtype="bool")
            b = _ensure_sym(tr, invals[1], dtype="bool")
            return tr.logical_or(
                tr.logical_and(a, tr.logical_not(b)),
                tr.logical_and(tr.logical_not(a), b),
            )

        if name == "select_n":
            which = invals[0]
            cases = invals[1:]
            # Constant-fold scalar boolean/integer predicate immediately.
            if _is_scalar_const(which):
                return cases[int(which)]
            # Fold JAX negative-index wrap-around: select_n(idx < 0, idx, idx + D) -> idx
            if id(which) in self._lt_zero_nonneg and len(cases) == 2:
                idx_ref = self._lt_zero_nonneg[id(which)]
                if cases[0] is idx_ref:
                    return idx_ref
            if id(which) in self._lt_zero_int and len(cases) == 2:
                idx_ref = self._lt_zero_int[id(which)]
                if (
                    cases[0] is idx_ref
                    and isinstance(cases[1], tuple)
                    and len(cases[1]) == 3
                    and cases[1][0] == "_nonneg_shifted"
                    and cases[1][1] is idx_ref
                    and cases[1][2] > 0
                ):
                    return idx_ref
            if len(cases) == 2:
                cond = _ensure_sym(tr, which, dtype="bool")
                # Fold uniform constant bool predicates before branch promotion so
                # int64 branches selected by a known-false/known-true mask succeed.
                const_node = (
                    cond.node
                    if cond.node.op == "constant"
                    else (
                        cond.node.inputs[0]
                        if cond.node.op == "broadcast"
                        and cond.node.inputs[0].op == "constant"
                        else None
                    )
                )
                if const_node is not None:
                    vals = const_node.attrs.get("values", ())
                    if vals and all(not v for v in vals):
                        return cases[0]
                    if vals and all(v for v in vals):
                        return cases[1]
                # JAX select_n(cond, on_false, on_true) -> where(cond, on_true, on_false)
                on_false, on_true = self._promote_bin(cases[0], cases[1])
                return tr.where(cond, on_true, on_false)
            # Multi-way select_n(int_idx, c0, c1, ..., c_{k-1})
            idx_s = _ensure_sym(tr, which, dtype="int64")
            acc = _ensure_sym(tr, cases[-1])
            for k in range(len(cases) - 2, -1, -1):
                ck, acc = self._promote_bin(cases[k], acc)
                acc = tr.where(tr.equal(idx_s, k), ck, acc)
            return acc

        # --- Reductions ---
        if name == "reduce_sum":
            axes = tuple(int(a) for a in params["axes"])
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.sum(ca, axis=axes))
            return tr.sum(_ensure_sym(tr, invals[0]), axis=axes if axes else None)

        if name == "reduce_max":
            axes = tuple(int(a) for a in params["axes"])
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.max(ca, axis=axes))
            return tr.max(_ensure_sym(tr, invals[0]), axis=axes if axes else None)

        if name == "reduce_min":
            axes = tuple(int(a) for a in params["axes"])
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.min(ca, axis=axes))
            return tr.min(_ensure_sym(tr, invals[0]), axis=axes if axes else None)

        if name == "reduce_prod":
            axes = tuple(int(a) for a in params["axes"])
            x = _ensure_sym(tr, invals[0])
            # Unroll static small product axes into multiplications.
            cur: typing.Any = x
            for ax in sorted(axes, reverse=True):
                sz = cur.shape[ax]
                if sz == 1:
                    cur = typing.cast("typing.Any", tr.squeeze(cur, axis=ax))
                else:
                    parts: list[typing.Any] = [
                        tr.squeeze(
                            cur[
                                tuple(
                                    slice(i, i + 1) if d == ax else slice(None)
                                    for d in range(cur.ndim)
                                )
                            ],
                            axis=ax,
                        )
                        for i in range(sz)
                    ]
                    prod = parts[0]
                    for p in parts[1:]:
                        prod = prod * p
                    cur = prod
            return cur

        # --- Linear algebra ---
        if name == "dot_general":
            return self._lower_dot_general(
                invals[0],
                invals[1],
                params["dimension_numbers"],
                out_shape,
                preferred_element_type=params.get("preferred_element_type"),
            )

        # --- Shape, layout, slicing, padding, concatenation ---
        if name == "broadcast_in_dim":
            out_dt = (
                _jax_dtype_to_str(eqn.outvars[0].aval.dtype, self.default_float_dtype)
                if eqn.outvars and hasattr(eqn.outvars[0], "aval")
                else None
            )
            return self._lower_broadcast_in_dim(
                invals[0],
                tuple(int(d) for d in params["shape"]),
                tuple(int(d) for d in params["broadcast_dimensions"]),
                out_dtype=out_dt,
            )

        if name == "reshape":
            new_sizes = tuple(int(d) for d in params["new_sizes"])
            dims = params.get("dimensions")
            x = invals[0]
            ca = self._get_const(x)
            if ca is not None:
                arr = np.transpose(ca, dims) if dims is not None else ca
                return self._const_to_value(arr.reshape(new_sizes))
            sym = _ensure_sym(tr, x)
            if dims is not None and tuple(dims) != tuple(range(sym.ndim)):
                sym = tr.permute_dims(sym, tuple(int(d) for d in dims))
            res = tr.reshape(sym, new_sizes)
            if id(x) in self._nonneg_ids:
                self._mark_nonneg(res, origin_1d=self._int_1d_origin.get(id(x), x))
            return res

        if name == "squeeze":
            dims = tuple(int(d) for d in params["dimensions"])
            x = invals[0]
            ca = self._get_const(x)
            if ca is not None:
                return self._const_to_value(np.squeeze(ca, axis=dims))
            sym = _ensure_sym(tr, x)
            res = tr.squeeze(sym, axis=dims)
            if id(x) in self._nonneg_ids:
                self._mark_nonneg(res, origin_1d=self._int_1d_origin.get(id(x), x))
            return res

        if name == "transpose":
            perm = tuple(int(d) for d in params["permutation"])
            ca = self._get_const(invals[0])
            if ca is not None:
                return self._const_to_value(np.transpose(ca, perm))
            return tr.permute_dims(_ensure_sym(tr, invals[0]), perm)

        if name == "concatenate":
            axis = int(params["dimension"])
            if all(self._get_const(v) is not None for v in invals):
                arrs = [self._get_const(v) for v in invals]
                return self._const_to_value(np.concatenate(arrs, axis=axis))
            # Multi-index column pack for JAX multi-axis gather (e.g. w[dte, ste]).
            if any(
                _is_int_expr(v) or (_is_sym(v) and str(v.dtype) == "int64")
                for v in invals
            ):
                return ("_multi_idx", tuple(invals))
            syms = [_ensure_sym(tr, v) for v in invals]
            return tr.concat(syms, axis=axis)

        if name == "split":
            sizes = tuple(int(s) for s in params["sizes"])
            axis = int(params["axis"])
            x = _ensure_sym(tr, invals[0])
            outs = []
            offset = 0
            for sz in sizes:
                slices = tuple(
                    slice(offset, offset + sz) if d == axis else slice(None)
                    for d in range(x.ndim)
                )
                outs.append(x[slices])
                offset += sz
            return outs

        if name == "slice":
            starts = tuple(int(s) for s in params["start_indices"])
            limits = tuple(int(s) for s in params["limit_indices"])
            strides = params.get("strides")
            strides_t = (
                tuple(int(s) for s in strides)
                if strides is not None
                else (1,) * len(starts)
            )
            ca = self._get_const(invals[0])
            if ca is not None:
                sl = tuple(
                    slice(a, b, s)
                    for a, b, s in zip(starts, limits, strides_t, strict=True)
                )
                return self._const_to_value(ca[sl].copy())
            x = _ensure_sym(tr, invals[0])
            sl = tuple(
                slice(a, b, s)
                for a, b, s in zip(starts, limits, strides_t, strict=True)
            )
            return x[sl]

        if name == "rev":
            dims = tuple(int(d) for d in params["dimensions"])
            ca = self._get_const(invals[0])
            if ca is not None:
                arr = ca
                for d in dims:
                    arr = np.flip(arr, axis=d)
                return self._const_to_value(arr.copy())
            x = _ensure_sym(tr, invals[0])
            cur = x
            for d in dims:
                idx = tr.asarray(
                    np.arange(cur.shape[d] - 1, -1, -1, dtype=np.int64), dtype="int64"
                )
                cur = tr.take(cur, idx, axis=d)
            return cur

        if name == "pad":
            x = _ensure_sym(tr, invals[0])
            pad_val = invals[1]
            padding_config = params["padding_config"]
            cur = x
            for ax, (lo, hi, interior) in enumerate(padding_config):
                if interior != 0:
                    raise NotImplementedError(
                        f"Interior padding ({interior}) is not supported"
                    )
                if lo == 0 and hi == 0:
                    continue
                pieces = []
                if lo > 0:
                    p_shape = tuple(
                        lo if d == ax else cur.shape[d] for d in range(cur.ndim)
                    )
                    pieces.append(
                        self._anchor_shape(
                            p_shape, _scalar_val(pad_val), str(cur.dtype)
                        )
                    )
                pieces.append(cur)
                if hi > 0:
                    p_shape = tuple(
                        hi if d == ax else cur.shape[d] for d in range(cur.ndim)
                    )
                    pieces.append(
                        self._anchor_shape(
                            p_shape, _scalar_val(pad_val), str(cur.dtype)
                        )
                    )
                cur = tr.concat(pieces, axis=ax)
            return cur

        # --- Complex & FFT ---
        if name == "real":
            return tr.real(_ensure_sym(tr, invals[0]))
        if name == "imag":
            return tr.imag(_ensure_sym(tr, invals[0]))
        if name == "conj":
            return tr.conj(_ensure_sym(tr, invals[0]))
        if name == "complex":
            return tr.complex_compose(
                _ensure_sym(tr, invals[0]), _ensure_sym(tr, invals[1])
            )
        if name == "fft":
            x = _ensure_sym(tr, invals[0])
            fft_type = params["fft_type"]
            fft_lengths = tuple(int(v) for v in params["fft_lengths"])
            n_axes = len(fft_lengths)
            axes = tuple(range(x.ndim - n_axes, x.ndim))
            ft_str = str(fft_type).upper()
            # JAX FftType enum: 0=FFT, 1=IFFT, 2=RFFT, 3=IRFFT
            if fft_type == 0 or ft_str.endswith(".FFT") or ft_str == "FFT":
                return tr.fft(x, axes=axes, norm="backward")
            if fft_type == 1 or ft_str.endswith(".IFFT") or ft_str == "IFFT":
                return tr.ifft(x, axes=axes, norm="backward")
            if fft_type == 2 or ft_str.endswith(".RFFT") or ft_str == "RFFT":
                full = tr.fft(x, axes=axes, norm="backward")
                last_ax = axes[-1]
                half = fft_lengths[-1] // 2 + 1
                ranges = tuple(
                    (0, half) if d == last_ax else (0, x.shape[d])
                    for d in range(x.ndim)
                )
                return SymbolicArray(tensor_ir.slice_tensor(full.node, ranges))
            if fft_type == 3 or ft_str.endswith(".IRFFT") or ft_str == "IRFFT":
                last_ax = axes[-1]
                full_n = fft_lengths[-1]
                m = x.shape[last_ax]
                tail_len = full_n - m
                spec = x
                if tail_len > 0:
                    from ..tensor.types import Index, IndexSpace

                    pos = tuple(range(tail_len, 0, -1))
                    tail_idx = Index(
                        f"irfft_tail_{tail_len}",
                        IndexSpace(f"_array_extent_{tail_len}", "matrix", tail_len),
                    )
                    mirrored_node = tensor_ir.conjugate(
                        tensor_ir.indexed_gather(x.node, last_ax, pos, tail_idx)
                    )
                    for other_ax in axes[:-1]:
                        n_other = x.shape[other_ax]
                        if n_other > 1:
                            neg_pos = (0, *range(n_other - 1, 0, -1))
                            other_idx = Index(
                                f"irfft_neg_{other_ax}_{n_other}",
                                IndexSpace(
                                    f"_array_extent_{n_other}", "matrix", n_other
                                ),
                            )
                            mirrored_node = tensor_ir.indexed_gather(
                                mirrored_node, other_ax, neg_pos, other_idx
                            )
                    full_idx = Index(
                        f"irfft_full_{full_n}",
                        IndexSpace(f"_array_extent_{full_n}", "matrix", full_n),
                    )
                    spec = SymbolicArray(
                        tensor_ir.concat((x.node, mirrored_node), last_ax, full_idx)
                    )
                return tr.real(tr.ifft(spec, axes=axes, norm="backward"))

        # --- Dense Linear Algebra ---
        if name == "cholesky":
            return tr.cholesky(_ensure_sym(tr, invals[0]))
        if name == "triangular_solve":
            a = _ensure_sym(tr, invals[0])
            b = _ensure_sym(tr, invals[1])
            left_side = bool(params.get("left_side", True))
            lower = bool(params.get("lower", True))
            transpose_a = bool(params.get("transpose_a", False))
            unit_diagonal = bool(params.get("unit_diagonal", False))
            if not left_side:
                return tr.matrix_transpose(
                    tr.triangular_solve(
                        a,
                        tr.matrix_transpose(b),
                        lower=lower,
                        transpose_a=not transpose_a,
                        unit_diagonal=unit_diagonal,
                    )
                )
            return tr.triangular_solve(
                a,
                b,
                lower=lower,
                transpose_a=transpose_a,
                unit_diagonal=unit_diagonal,
            )
        if name == "eigh":
            a = _ensure_sym(tr, invals[0])
            lower = bool(params.get("lower", True))
            n = a.shape[-1]
            tri_vals = tuple(
                (1 if r >= c else 0) if lower else (1 if r <= c else 0)
                for r in range(n)
                for c in range(n)
            )
            strict_vals = tuple(
                (1 if r > c else 0) if lower else (1 if r < c else 0)
                for r in range(n)
                for c in range(n)
            )
            tri_spec = tensor_ir.TensorSpec(
                a.node.spec.indices[-2:], dtype=a.dtype, role="constant"
            )
            tri_m = SymbolicArray(tensor_ir.constant(tri_vals, tri_spec))
            strict_m = SymbolicArray(tensor_ir.constant(strict_vals, tri_spec))
            a_sym = a * tri_m + tr.matrix_transpose(a * strict_m)
            # JAX's eigh primitive returns (eigenvectors, eigenvalues).
            return [tr.eigh_vectors(a_sym), tr.eigh_values(a_sym)]

        # --- N-D Convolution / Stencil ---
        if name == "conv_general_dilated":
            x = _ensure_sym(tr, invals[0])
            w = _ensure_sym(tr, invals[1])
            window_strides = tuple(int(v) for v in params["window_strides"])
            padding = tuple((int(lo), int(hi)) for lo, hi in params["padding"])
            lhs_dil = params.get("lhs_dilation")
            rhs_dil = params.get("rhs_dilation")
            if lhs_dil is not None and any(int(v) != 1 for v in lhs_dil):
                raise NotImplementedError(
                    f"conv_general_dilated lhs_dilation={lhs_dil}"
                )
            if (
                int(params.get("feature_group_count", 1)) != 1
                or int(params.get("batch_group_count", 1)) != 1
            ):
                raise NotImplementedError(
                    "Grouped conv_general_dilated is not supported"
                )
            dilations = (
                tuple(int(v) for v in rhs_dil)
                if rhs_dil is not None
                else (1,) * len(window_strides)
            )
            dn = params["dimension_numbers"]
            lhs_spec = tuple(int(v) for v in dn.lhs_spec)
            rhs_spec = tuple(int(v) for v in dn.rhs_spec)
            out_spec = tuple(int(v) for v in dn.out_spec)
            # Permute inputs to canonical NCHW / OIHW layout, run conv_nd, permute back.
            if lhs_spec != tuple(range(x.ndim)):
                x = tr.permute_dims(x, lhs_spec)
            if rhs_spec != tuple(range(w.ndim)):
                w = tr.permute_dims(w, rhs_spec)
            y = tr.conv_nd(
                x, w, strides=window_strides, padding=padding, dilations=dilations
            )
            if out_spec != tuple(range(y.ndim)):
                inv_out = [0] * y.ndim
                for i_ax, dst_ax in enumerate(out_spec):
                    inv_out[dst_ax] = i_ax
                y = tr.permute_dims(y, tuple(inv_out))
            return y

        # --- Gather & Scatter ---
        if name == "gather":
            return self._lower_gather(invals[0], invals[1], params, out_shape)

        if name in ("scatter-add", "scatter-max"):
            return self._lower_scatter(name, invals[0], invals[1], invals[2], params)

        raise NotImplementedError(
            f"Unsupported JAX primitive {name!r} with params={params!r}"
        )


def lower_jaxpr_to_tensor_ir(
    fn: typing.Callable[..., typing.Any],
    example_inputs: typing.Sequence[typing.Any],
    *,
    tracer: ArrayApiTracer | None = None,
    sym_inputs: typing.Sequence[SymbolicArray] | None = None,
    default_float_dtype: str = "float32",
    sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
    nonneg_indices: typing.Sequence[typing.Any] = (),
) -> tuple[ArrayApiTracer, typing.Any]:
    """Trace ``fn(*example_inputs)`` via ``jax.make_jaxpr`` and lower into TensorIR."""
    jax = _require_jax()
    closed_jaxpr = jax.make_jaxpr(fn)(*example_inputs)
    tr = tracer if tracer is not None else ArrayApiTracer()
    if sym_inputs is None:
        sym_in: list[SymbolicArray] = []
        for idx, ex in enumerate(example_inputs):
            arr = _as_np_array(ex)
            dt = _jax_dtype_to_str(arr.dtype, default_float_dtype)
            sym_in.append(tr.register_input(f"arg_{idx}", tuple(arr.shape), dtype=dt))
        sym_inputs_t = tuple(sym_in)
    else:
        sym_inputs_t = tuple(sym_inputs)

    with tr.activate():
        lowerer = JaxprLowerer(
            closed_jaxpr,
            tr,
            default_float_dtype=default_float_dtype,
            sym_zero_anchors=sym_zero_anchors,
            nonneg_indices=nonneg_indices,
        )
        out = lowerer.run(*sym_inputs_t)
    return tr, out


def compile_jax_function(
    fn: typing.Callable[..., typing.Any],
    example_inputs: typing.Sequence[typing.Any],
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    default_float_dtype: str = "float32",
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> typing.Callable[..., typing.Any]:
    """Compile a pure JAX function into a standalone zero-XLA native CPU/CUDA callable.

    Traces ``fn(*example_inputs)`` via ``jax.make_jaxpr``, lowers it into
    optimized TensorIR, compiles a cached native shared library via
    :func:`~generative_compiler.tensor.native_jit.compile_and_load`, and returns
    a callable accepting NumPy / JAX arrays directly without invoking XLA at
    runtime.

    Notes
    -----
    Runtime integer index arrays used in gathers or ``.at[idx].add(...)`` /
    ``.at[idx].max(...)`` must contain non-negative indices ``0 <= idx < extent``.
    JAX's negative-index wrap guard is folded to preserve direct TensorIR
    indexing, and out-of-range or negative runtime indices are rejected by
    native bounds checks.
    """
    from ..tensor import (
        Program,
        combine_complex_outputs,
        lower_complex_to_real,
        optimize,
        split_complex_feeds,
    )
    from ..tensor.native_jit import compile_and_load

    tr, out = lower_jaxpr_to_tensor_ir(
        fn,
        example_inputs,
        default_float_dtype=default_float_dtype,
    )
    is_tuple_out = isinstance(out, (tuple, list))
    out_items = tuple(out) if is_tuple_out else (out,)
    out_names = tuple(f"out_{i}" for i in range(len(out_items)))
    outputs = {
        nm: (
            item.node
            if isinstance(item, SymbolicArray)
            else _ensure_sym(tr, item, dtype=default_float_dtype).node
        )
        for nm, item in zip(out_names, out_items, strict=True)
    }
    prog = optimize(Program(outputs))
    has_complex = any(nd.spec.is_complex for nd in prog.live_nodes)
    exec_prog = optimize(lower_complex_to_real(prog)) if has_complex else prog
    runner = compile_and_load(
        exec_prog,
        backend=backend,
        weight_feeds=dict(tr.weights),
        target=target,
        cache_dir=cache_dir,
    )
    in_names = tuple(f"arg_{i}" for i in range(len(example_inputs)))

    def _call(*args: typing.Any) -> typing.Any:
        if len(args) != len(in_names):
            raise TypeError(f"Expected {len(in_names)} arguments, got {len(args)}")
        raw_feeds = {
            nm: _as_np_array(val) for nm, val in zip(in_names, args, strict=True)
        }
        if has_complex:
            real_feeds = split_complex_feeds(prog, raw_feeds)
            feeds = {
                k: v
                for k, v in real_feeds.items()
                if k in runner.manifest["dynamic_inputs"]
            }
            res = combine_complex_outputs(prog, runner.run(feeds))
        else:
            feeds = {
                nm: val
                for nm, val in raw_feeds.items()
                if nm in runner.manifest["dynamic_inputs"]
            }
            res = runner.run(feeds)
        vals = tuple(res[nm] for nm in out_names)
        return vals if is_tuple_out else vals[0]

    _call_any: typing.Any = _call
    _call_any._generative_compiler_runner = runner
    _call_any._generative_compiler_program = prog
    return _call
