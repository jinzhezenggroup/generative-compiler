"""Core ATen FX -> TensorIR lowering, composable higher-order AD, and torch.compile backend.

This module bridges PyTorch's functional Core ATen FX IR directly into Generative
Compiler's symbolic TensorIR without requiring any manual Array-API model rewrite.
"""

from __future__ import annotations

import operator
import typing
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction

import numpy as np

from ..array_api.array import SymbolicArray
from ..array_api.tracer import (
    ArrayApiTracer,
    anchor_filled_shape,
    normalize_axis,
    resolve_view_shape,
)
from ..tensor import (
    Program,
    TensorSpec,
    ad_program,
    execute,
    linearize,
    optimize,
    transpose_program,
)
from ..tensor import ir as tensor_ir
from ..tensor.optimize import prune_ad_zero_branches as _prune_ad_zero_branches


def _require_torch() -> typing.Any:
    try:
        import torch as _torch
    except ImportError as exc:
        raise ImportError(
            "generative_compiler.torch_fx requires PyTorch (`pip install 'generative-compiler[torch]'`)."
        ) from exc
    return _torch


def _tensor_ir_decompositions(torch: typing.Any) -> dict[typing.Any, typing.Any]:
    """Preserve ATen ops whose semantics the TensorIR frontend needs."""
    from torch._decomp import core_aten_decompositions

    decomps = dict(core_aten_decompositions())
    decomps.pop(torch.ops.aten.stack.default, None)
    # Preserve logaddexp directly so CoreAtenFxLowerer emits overflow-safe float
    # TensorIR instead of PyTorch's bool-mask decomposition.
    decomps.pop(torch.ops.aten.logaddexp.default, None)
    # TensorIR differentiates after tracing. Decomposing detach to alias loses
    # the gradient boundary before CoreAtenFxLowerer can see it.
    decomps.pop(torch.ops.aten.detach.default, None)
    return decomps


def _torch_dtype_to_str(dt: typing.Any, default: str = "float64") -> str:
    torch = _require_torch()
    if dt is None:
        return default
    if dt == torch.float64:
        return "float64"
    if dt in (torch.float32, torch.float16, torch.bfloat16):
        return "float32"
    if dt == torch.complex128:
        return "complex128"
    if dt == torch.complex64:
        return "complex64"
    if dt == torch.bool:
        return "bool"
    if dt in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        return "int64"
    raise ValueError(f"Unsupported torch dtype: {dt}")


def _is_sym(x: typing.Any) -> bool:
    return isinstance(x, SymbolicArray)


def _ensure_sym(
    tr: ArrayApiTracer, x: typing.Any, *, dtype: str | None = None
) -> SymbolicArray:
    torch = _require_torch()
    if isinstance(x, SymbolicArray):
        if dtype is not None and x.dtype != dtype:
            return tr.astype(x, dtype)
        return x
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
        return tr.asarray(arr, dtype=dtype or _torch_dtype_to_str(x.dtype))
    if isinstance(x, (bool, np.bool_)):
        return tr.asarray(bool(x), dtype=dtype or "bool")
    if isinstance(x, (int, np.integer)):
        return tr.asarray(int(x), dtype=dtype or "int64")
    if isinstance(x, (float, np.floating)):
        return tr.asarray(float(x), dtype=dtype or "float64")
    return tr.asarray(x, dtype=dtype)


_normalize_axis = normalize_axis
_resolve_view_shape = resolve_view_shape


class CoreAtenFxLowerer:
    """Lower a functional Core ATen FX ``GraphModule`` directly into TensorIR.

    Supports dense neighbor-list MLIPs and sparse edge-graph equivariant MLIPs,
    including static-index constant folding, dynamic ``(N, E)`` shape
    anchoring, scatter-add, and stop-gradient segmented-max softmax
    stabilization.
    """

    def __init__(
        self,
        gm: typing.Any,
        tracer: ArrayApiTracer,
        *,
        default_float_dtype: str = "float32",
        sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
        const_int_tensors: dict[int, np.ndarray] | None = None,
    ) -> None:
        torch = _require_torch()

        class _Interpreter(torch.fx.Interpreter):
            def __init__(self, owner: CoreAtenFxLowerer, module: typing.Any) -> None:
                super().__init__(module)
                self._owner = owner

            def get_attr(self, target: str, args: tuple, kwargs: dict) -> typing.Any:
                val = super().get_attr(target, args, kwargs)
                return self._owner._handle_get_attr(val)

            def call_function(
                self, target: typing.Any, args: tuple, kwargs: dict
            ) -> typing.Any:
                return self._owner._handle_call_function(target, args, kwargs)

        self.gm = gm
        self.tr = tracer
        self.default_float_dtype = default_float_dtype
        # Ordered symbolic zero 1D tensors carrying dynamic axes (e.g. (E,), (N,)).
        self.sym_zero_anchors: tuple[SymbolicArray, ...] = tuple(sym_zero_anchors)
        self._const_int_vals: dict[int, np.ndarray] = dict(const_int_tensors or {})
        self._interp = _Interpreter(self, gm)

    def run(self, *args: typing.Any) -> typing.Any:
        return self._interp.run(*args)

    def _anchor_shape(
        self, shape: tuple[int, ...], fill_val: typing.Any, dtype: str
    ) -> SymbolicArray:
        """Create a filled tensor anchoring any traced dynamic dimension to its SymDim."""
        return anchor_filled_shape(
            self.tr, self.sym_zero_anchors, shape, fill_val, dtype
        )

    def _cast_sym(self, x: typing.Any, target_dt: str) -> SymbolicArray:
        """Cast a SymbolicArray or constant integer tensor to ``target_dt``."""
        tr = self.tr
        if id(x) in self._const_int_vals:
            arr = self._const_int_vals[id(x)]
            if target_dt in ("float32", "float64"):
                np_dt = np.float64 if target_dt == "float64" else np.float32
                return tr.asarray(arr.astype(np_dt), dtype=target_dt)
            if target_dt == "bool":
                return tr.asarray(arr.astype(bool), dtype="bool")
            return tr.asarray(arr.astype(np.int64), dtype="int64")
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
            return tr.astype(x, target_dt)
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
            if a_dt in ("int64", "int32", "bool") and isinstance(
                b, (float, np.floating)
            ):
                dt = self.default_float_dtype
                return self._cast_sym(a, dt), _ensure_sym(self.tr, b, dtype=dt)
            return a, _ensure_sym(self.tr, b, dtype=a_dt)
        if _is_sym(b):
            b_dt = str(b.dtype)
            if b_dt in ("int64", "int32", "bool") and isinstance(
                a, (float, np.floating)
            ):
                dt = self.default_float_dtype
                return _ensure_sym(self.tr, a, dtype=dt), self._cast_sym(b, dt)
            return _ensure_sym(self.tr, a, dtype=b_dt), b
        if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
            dt = self.default_float_dtype
            return _ensure_sym(self.tr, a, dtype=dt), _ensure_sym(self.tr, b, dtype=dt)
        return _ensure_sym(self.tr, a), _ensure_sym(self.tr, b)

    def _unwrap_1d_idx(self, idx_obj: typing.Any) -> typing.Any:
        cur = idx_obj
        if isinstance(cur, tuple) and len(cur) == 3 and cur[0] == "_expanded_int_idx":
            cur = cur[1]
        # Only unwrap pure reshape views (`index is None`); never discard a real
        # deferred gather (`index is not None`, e.g. `node_types[edge_index[0]]`).
        while hasattr(cur, "source") and getattr(cur, "index", None) is None:
            cur = cur.source
        if _is_sym(cur):
            return cur
        if hasattr(cur, "shape"):
            return cur if len(cur.shape) == 1 else self.tr.reshape(cur, (-1,))
        return _ensure_sym(self.tr, cur, dtype="int64")

    def _handle_get_attr(self, val: typing.Any) -> typing.Any:
        torch = _require_torch()
        if isinstance(val, torch.Tensor):
            arr = val.detach().cpu().numpy()
            if arr.ndim == 0:
                if arr.dtype.kind == "b":
                    return bool(arr.item())
                if arr.dtype.kind in ("i", "u"):
                    return int(arr.item())
                if arr.dtype.kind == "c":
                    return complex(arr.item())
                return float(arr.item())
            sym = _ensure_sym(self.tr, val)
            if arr.dtype.kind in ("i", "u"):
                self._const_int_vals[id(sym)] = arr.astype(np.int64)
            return sym
        return val

    def _handle_call_function(
        self, target: typing.Any, args: tuple, kwargs: dict
    ) -> typing.Any:
        tr = self.tr
        name = str(target)

        if target is operator.getitem:
            return args[0][args[1]]

        if name == "aten.sym_size.int":
            return int(args[0].shape[int(args[1])])

        if name == "aten.sym_numel.default":
            prod = 1
            for d in args[0].shape:
                prod *= int(d)
            return prod

        # --- Alias / clone / dtype cast ---
        if name in (
            "aten.alias.default",
            "aten.clone.default",
            "aten.detach.default",
            "aten.lift_fresh_copy.default",
        ):
            if (
                name == "aten.detach.default"
                and _is_sym(args[0])
                and args[0].dtype in ("float32", "float64", "complex64", "complex128")
            ):
                return tr.stop_gradient(args[0])
            if isinstance(args[0], tuple) and args[0][0] == "_int_stack":
                return args[0]
            if id(args[0]) in self._const_int_vals:
                arr = self._const_int_vals[id(args[0])]
                sym = tr.asarray(arr, dtype="int64")
                self._const_int_vals[id(sym)] = arr
                return sym
            return args[0]

        if name == "aten._to_copy.default":
            x = args[0]
            dt = kwargs.get("dtype")
            if dt is None:
                return x
            target_dt = _torch_dtype_to_str(dt, self.default_float_dtype)
            return self._cast_sym(x, target_dt)

        if name in ("aten.copy.default", "aten.copy_.default"):
            dst = _ensure_sym(tr, args[0])
            src = _ensure_sym(tr, args[1], dtype=dst.dtype)
            return src if src.shape == dst.shape else tr.broadcast_to(src, dst.shape)

        # --- Constants / factory ops ---
        if name == "aten.empty.memory_format":
            shape = tuple(int(d) for d in args[0])
            dt = _torch_dtype_to_str(kwargs.get("dtype"), self.default_float_dtype)
            return self._anchor_shape(shape, 0.0, dt)

        if name in ("aten.zeros.default", "aten.ones.default"):
            shape = tuple(int(d) for d in args[0])
            fill_val = 0.0 if name == "aten.zeros.default" else 1.0
            dt = _torch_dtype_to_str(kwargs.get("dtype"), self.default_float_dtype)
            return self._anchor_shape(shape, fill_val, dt)

        if name in ("aten.zeros_like.default", "aten.ones_like.default"):
            ref = _ensure_sym(tr, args[0]) if _is_sym(args[0]) else args[0]
            fill_val = 0.0 if name == "aten.zeros_like.default" else 1.0
            ref_dt = (
                str(ref.dtype) if hasattr(ref, "dtype") else self.default_float_dtype
            )
            dt = _torch_dtype_to_str(kwargs.get("dtype"), ref_dt)
            if dt == "int64":
                dt = self.default_float_dtype
            return self._anchor_shape(tuple(ref.shape), fill_val, dt)

        if name in (
            "aten.new_zeros.default",
            "aten.new_ones.default",
            "aten.new_full.default",
            "aten.new_empty.default",
        ):
            ref = _ensure_sym(tr, args[0]) if _is_sym(args[0]) else args[0]
            shape = tuple(int(d) for d in args[1])
            if name == "aten.new_full.default":
                fill_val = args[2]
            else:
                fill_val = 1.0 if name == "aten.new_ones.default" else 0.0
            ref_dt = (
                str(ref.dtype) if hasattr(ref, "dtype") else self.default_float_dtype
            )
            dt = _torch_dtype_to_str(kwargs.get("dtype"), ref_dt)
            return self._anchor_shape(shape, fill_val, dt)

        if name == "aten.full.default":
            shape = tuple(int(d) for d in args[0])
            fill_val = args[1]
            dt = _torch_dtype_to_str(kwargs.get("dtype"), self.default_float_dtype)
            if isinstance(fill_val, bool):
                dt = (
                    _torch_dtype_to_str(kwargs["dtype"])
                    if kwargs.get("dtype")
                    else "bool"
                )
            elif isinstance(fill_val, int) and kwargs.get("dtype") is None:
                dt = "int64"
            return self._anchor_shape(shape, fill_val, dt)

        if name == "aten.full_like.default":
            ref = _ensure_sym(tr, args[0]) if _is_sym(args[0]) else args[0]
            fill_val = args[1]
            ref_dt = (
                str(ref.dtype) if hasattr(ref, "dtype") else self.default_float_dtype
            )
            dt = _torch_dtype_to_str(kwargs.get("dtype"), ref_dt)
            if dt == "int64":
                dt = self.default_float_dtype
            return self._anchor_shape(tuple(ref.shape), fill_val, dt)

        if name == "aten.scalar_tensor.default":
            dt = _torch_dtype_to_str(kwargs.get("dtype"), self.default_float_dtype)
            if dt == "int64":
                return int(args[0])
            if dt == "bool":
                return bool(args[0])
            return float(args[0])

        if name in (
            "aten.arange.default",
            "aten.arange.start",
            "aten.arange.start_step",
        ):
            if name == "aten.arange.default":
                start, end, step = 0, int(args[0]), 1
            elif name == "aten.arange.start":
                start, end, step = int(args[0]), int(args[1]), 1
            else:
                start, end = int(args[0]), int(args[1])
                step = int(args[2]) if len(args) > 2 else 1
            dt = _torch_dtype_to_str(kwargs.get("dtype"), "int64")
            arr = np.arange(start, end, step)
            sym = tr.asarray(arr, dtype=dt)
            if dt == "int64":
                self._const_int_vals[id(sym)] = arr.astype(np.int64)
            return sym

        # --- Arithmetic & unary math ---
        if name in (
            "aten.add.Tensor",
            "aten.add_.Tensor",
            "aten.add.Scalar",
            "aten.add_.Scalar",
        ):
            if isinstance(args[0], tuple) and args[0][0] == "_dummy_tail":
                return args[0]
            alpha = kwargs.get("alpha", 1)
            if isinstance(
                args[0], (int, float, np.integer, np.floating)
            ) and isinstance(args[1], (int, float, np.integer, np.floating)):
                return args[0] + args[1] * alpha
            a, b = self._promote_bin(args[0], args[1])
            if alpha != 1:
                b = b * alpha
            return a + b

        if name in (
            "aten.sub.Tensor",
            "aten.sub_.Tensor",
            "aten.sub.Scalar",
            "aten.sub_.Scalar",
        ):
            alpha = kwargs.get("alpha", 1)
            if isinstance(
                args[0], (int, float, np.integer, np.floating)
            ) and isinstance(args[1], (int, float, np.integer, np.floating)):
                return args[0] - args[1] * alpha
            a, b = self._promote_bin(args[0], args[1])
            if alpha != 1:
                b = b * alpha
            return a - b

        if name in (
            "aten.mul.Tensor",
            "aten.mul_.Tensor",
            "aten.mul.Scalar",
            "aten.mul_.Scalar",
        ):
            if isinstance(
                args[0], (int, float, np.integer, np.floating)
            ) and isinstance(args[1], (int, float, np.integer, np.floating)):
                return args[0] * args[1]
            a, b = self._promote_bin(args[0], args[1])
            if str(a.dtype) == "bool" and str(b.dtype) == "bool":
                return tr.logical_and(a, b)
            return a * b

        if name in (
            "aten.div.Tensor",
            "aten.div_.Tensor",
            "aten.div.Scalar",
            "aten.div_.Scalar",
        ):
            if isinstance(
                args[0], (int, float, np.integer, np.floating)
            ) and isinstance(args[1], (int, float, np.integer, np.floating)):
                return args[0] / args[1]
            a, b = self._promote_bin(args[0], args[1])
            return a / b

        if name == "aten.rsub.Scalar":
            alpha = kwargs.get("alpha", 1)
            a, b = self._promote_bin(args[1], args[0])
            if alpha != 1:
                b = b * alpha
            return a - b

        if name == "aten.sigmoid_backward.default":
            g, y = self._promote_bin(args[0], args[1])
            return g * y * (1.0 - y)

        if name == "aten.tanh_backward.default":
            g, y = self._promote_bin(args[0], args[1])
            return g * (1.0 - y * y)

        if name == "aten.silu_backward.default":
            g, x = self._promote_bin(args[0], args[1])
            s = 0.5 * (1.0 + tr.tanh(0.5 * x))
            return g * s * (1.0 + x * (1.0 - s))

        if name == "aten.neg.default":
            return -_ensure_sym(tr, args[0])

        if name == "aten.reciprocal.default":
            return 1.0 / _ensure_sym(tr, args[0])

        if name == "aten.pow.Tensor_Scalar":
            x = _ensure_sym(tr, args[0])
            exp = float(args[1])
            if exp == 2.0:
                return x * x
            if exp == 3.0:
                return x * x * x
            if exp == 0.5:
                return tr.sqrt(x)
            if exp == -1.0:
                return 1.0 / x
            return x**exp

        if name == "aten.pow.Tensor_Tensor":
            # Fast path when exponent is a Python scalar or 0-D constant.
            if isinstance(args[1], (int, float, np.integer, np.floating)):
                x = _ensure_sym(tr, args[0])
                exp = float(args[1])
                if exp == 2.0:
                    return x * x
                if exp == 3.0:
                    return x * x * x
                if exp == 0.5:
                    return tr.sqrt(x)
                if exp == -1.0:
                    return 1.0 / x
                return x**exp
            a, b = self._promote_bin(args[0], args[1])
            return a**b

        if name == "aten.maximum.default":
            a, b = self._promote_bin(args[0], args[1])
            return tr.maximum(a, b)

        if name == "aten.minimum.default":
            a, b = self._promote_bin(args[0], args[1])
            return tr.minimum(a, b)

        if name == "aten.relu.default":
            x = _ensure_sym(tr, args[0])
            return tr.maximum(x, 0.0)

        if name == "aten.silu.default":
            x = _ensure_sym(tr, args[0])
            return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))

        if name == "aten.softplus.default":
            x = _ensure_sym(tr, args[0])
            beta = float(args[1]) if len(args) > 1 else 1.0
            bx = x * beta if beta != 1.0 else x
            # Numerically stable softplus: max(bx, 0) + log1p(exp(-|bx|))
            sp = tr.maximum(bx, 0.0) + tr.log(1.0 + tr.exp(-tr.abs(bx)))
            return sp / beta if beta != 1.0 else sp

        if name == "aten.expm1.default":
            return tr.exp(_ensure_sym(tr, args[0])) - 1.0

        if name == "aten.erf.default":
            return tr.erf(_ensure_sym(tr, args[0]))

        if name == "aten.erfc.default":
            return tr.erfc(_ensure_sym(tr, args[0]))

        if name == "aten.sinh.default":
            x = _ensure_sym(tr, args[0])
            return 0.5 * (tr.exp(x) - tr.exp(-x))

        if name == "aten.cosh.default":
            x = _ensure_sym(tr, args[0])
            return 0.5 * (tr.exp(x) + tr.exp(-x))

        if name == "aten.tan.default":
            x = _ensure_sym(tr, args[0])
            return tr.sin(x) / tr.cos(x)

        if name == "aten.atan2.default":
            a, b = self._promote_bin(args[0], args[1])
            return tr.atan2(a, b)

        if name == "aten.sqrt.default":
            return tr.sqrt(_ensure_sym(tr, args[0]))

        if name == "aten.rsqrt.default":
            return 1.0 / tr.sqrt(_ensure_sym(tr, args[0]))

        if name == "aten.exp.default":
            return tr.exp(_ensure_sym(tr, args[0]))

        if name == "aten.log.default":
            return tr.log(_ensure_sym(tr, args[0]))

        if name == "aten.log1p.default":
            return tr.log(1.0 + _ensure_sym(tr, args[0]))

        if name == "aten.asinh.default":
            return tr.asinh(_ensure_sym(tr, args[0]))

        if name == "aten.logaddexp.default":
            a, b = self._promote_bin(args[0], args[1])
            return tr.logaddexp(a, b)

        if name == "aten.cumsum.default":
            src = args[0]
            dim = int(args[1])
            dt_kw = kwargs.get("dtype")
            target_dt = (
                _torch_dtype_to_str(dt_kw, self.default_float_dtype)
                if dt_kw is not None
                else None
            )
            if id(src) in self._const_int_vals:
                arr = self._const_int_vals[id(src)]
                ax = _normalize_axis(dim, arr.ndim)
                out_arr = np.cumsum(arr, axis=ax)
                out_dt = target_dt or "int64"
                if out_dt == "int64":
                    sym = tr.asarray(out_arr.astype(np.int64), dtype="int64")
                    self._const_int_vals[id(sym)] = out_arr.astype(np.int64)
                    return sym
                return tr.asarray(out_arr.astype(np.dtype(out_dt)), dtype=out_dt)
            x = _ensure_sym(tr, src)
            return tr.cumulative_sum(x, axis=dim, dtype=target_dt)

        if name == "aten.tanh.default":
            return tr.tanh(_ensure_sym(tr, args[0]))

        if name == "aten.sigmoid.default":
            x = _ensure_sym(tr, args[0])
            return 0.5 * (1.0 + tr.tanh(0.5 * x))

        if name == "aten.sin.default":
            return tr.sin(_ensure_sym(tr, args[0]))

        if name == "aten.cos.default":
            return tr.cos(_ensure_sym(tr, args[0]))

        if name == "aten.abs.default":
            return tr.abs(_ensure_sym(tr, args[0]))

        if name == "aten.floor.default":
            return tr.floor(_ensure_sym(tr, args[0]))

        if name == "aten.round.default":
            return tr.round(_ensure_sym(tr, args[0]))

        if name in ("aten.remainder.Scalar", "aten.remainder.Tensor"):
            a, b = self._promote_bin(args[0], args[1])
            return tr.remainder(a, b)

        if name == "aten.clamp.Tensor":
            x = _ensure_sym(tr, args[0])
            lo = args[1] if len(args) > 1 else None
            hi = args[2] if len(args) > 2 else None
            if lo is not None:
                x, lo_s = self._promote_bin(x, lo)
                x = tr.maximum(x, lo_s)
            if hi is not None:
                x, hi_s = self._promote_bin(x, hi)
                x = tr.minimum(x, hi_s)
            return x

        if name == "aten.clamp.default":
            x = _ensure_sym(tr, args[0])
            lo = args[1] if len(args) > 1 else kwargs.get("min")
            hi = args[2] if len(args) > 2 else kwargs.get("max")
            if lo is not None:
                x = tr.maximum(x, lo)
            if hi is not None:
                x = tr.minimum(x, hi)
            return x

        if name == "aten.linalg_vector_norm.default":
            x = _ensure_sym(tr, args[0])
            ord_val = args[1] if len(args) > 1 else 2
            dims = args[2] if len(args) > 2 else None
            keepdim = bool(args[3]) if len(args) > 3 else False
            if ord_val not in (2, 2.0):
                raise NotImplementedError(
                    f"Only L2 norm is supported, got ord={ord_val}"
                )
            axis = tuple(_normalize_axis(d, x.ndim) for d in dims) if dims else None
            # Branch-safe smooth L2 norm avoids 0/0 in 1st/2nd/3rd-order AD at zero edges.
            sq = tr.sum(x * x, axis=axis, keepdims=keepdim)
            pos = tr.greater(sq, 0.0)
            safe_sq = tr.where(pos, sq, 1.0)
            return tr.where(pos, tr.sqrt(safe_sq), 0.0)

        # --- Comparisons & masks ---
        if name in (
            "aten.eq.Scalar",
            "aten.ne.Scalar",
            "aten.ge.Scalar",
            "aten.gt.Scalar",
            "aten.lt.Scalar",
            "aten.le.Scalar",
        ):
            a0 = args[0]
            if id(a0) in self._const_int_vals:
                arr = self._const_int_vals[id(a0)]
                sc = int(args[1])
                op_map = {
                    "aten.eq.Scalar": operator.eq,
                    "aten.ne.Scalar": operator.ne,
                    "aten.ge.Scalar": operator.ge,
                    "aten.gt.Scalar": operator.gt,
                    "aten.lt.Scalar": operator.lt,
                    "aten.le.Scalar": operator.le,
                }
                return tr.asarray(op_map[name](arr, sc), dtype="bool")
            fn_map = {
                "aten.eq.Scalar": tr.equal,
                "aten.ne.Scalar": tr.not_equal,
                "aten.ge.Scalar": tr.greater_equal,
                "aten.gt.Scalar": tr.greater,
                "aten.lt.Scalar": tr.less,
                "aten.le.Scalar": tr.less_equal,
            }
            if (
                hasattr(a0, "dtype")
                and str(a0.dtype) == "int64"
                and hasattr(a0, "shape")
                and len(a0.shape) > 1
            ):
                orig_shape = tuple(a0.shape)
                flat = self._unwrap_1d_idx(a0)
                return tr.reshape(fn_map[name](flat, args[1]), orig_shape)
            return fn_map[name](a0, args[1])

        if name in (
            "aten.eq.Tensor",
            "aten.ne.Tensor",
            "aten.lt.Tensor",
            "aten.le.Tensor",
            "aten.gt.Tensor",
            "aten.ge.Tensor",
        ):
            cmp_map = {
                "aten.eq.Tensor": tr.equal,
                "aten.ne.Tensor": tr.not_equal,
                "aten.lt.Tensor": tr.less,
                "aten.le.Tensor": tr.less_equal,
                "aten.gt.Tensor": tr.greater,
                "aten.ge.Tensor": tr.greater_equal,
            }
            a, b = self._promote_bin(args[0], args[1])
            return cmp_map[name](a, b)

        if name in ("aten.bitwise_not.default", "aten.logical_not.default"):
            return tr.logical_not(_ensure_sym(tr, args[0]))

        if name in (
            "aten.bitwise_and.Tensor",
            "aten.logical_and.default",
            "aten.logical_and_.default",
        ):
            return tr.logical_and(
                _ensure_sym(tr, args[0], dtype="bool"),
                _ensure_sym(tr, args[1], dtype="bool"),
            )

        if name in ("aten.masked_fill.Scalar", "aten.masked_fill_.Scalar"):
            x = _ensure_sym(tr, args[0])
            mask = _ensure_sym(tr, args[1], dtype="bool")
            val = _ensure_sym(tr, args[2], dtype=x.dtype)
            return tr.where(mask, val, x)

        if name in ("aten.bitwise_or.Tensor", "aten.logical_or.default"):
            return tr.logical_or(
                _ensure_sym(tr, args[0], dtype="bool"),
                _ensure_sym(tr, args[1], dtype="bool"),
            )

        if name == "aten.where.self":
            cond = _ensure_sym(tr, args[0], dtype="bool")
            if hasattr(args[1], "dtype") and str(args[1].dtype) == "int64":
                return args[1]
            if hasattr(args[2], "dtype") and str(args[2].dtype) == "int64":
                return args[2]
            return tr.where(cond, args[1], args[2])

        # --- Reductions ---
        if name == "aten.sum.default":
            x = _ensure_sym(tr, args[0])
            out = tr.sum(x, axis=None, keepdims=False)
            dt_kw = kwargs.get("dtype")
            if dt_kw is not None:
                out = self._cast_sym(out, _torch_dtype_to_str(dt_kw, x.dtype))
            return out

        if name == "aten.sum.dim_IntList":
            x = _ensure_sym(tr, args[0])
            dims = args[1] if len(args) > 1 else None
            keepdim = bool(args[2]) if len(args) > 2 else False
            axis = tuple(_normalize_axis(d, x.ndim) for d in dims) if dims else None
            return tr.sum(x, axis=axis, keepdims=keepdim)

        if name == "aten.mean.dim":
            x = _ensure_sym(tr, args[0])
            dims = args[1] if len(args) > 1 else None
            keepdim = bool(args[2]) if len(args) > 2 else False
            axis = tuple(_normalize_axis(d, x.ndim) for d in dims) if dims else None
            return tr.mean(x, axis=axis, keepdims=keepdim)

        # --- Linear algebra ---
        if name in ("aten.mm.default", "aten.bmm.default"):
            a, b = self._promote_bin(args[0], args[1])
            return tr.matmul(a, b)

        if name == "aten.addmm.default":
            bias, mat1, mat2 = args[0], args[1], args[2]
            beta = kwargs.get("beta", 1)
            alpha = kwargs.get("alpha", 1)
            m1, m2 = self._promote_bin(mat1, mat2)
            prod = tr.matmul(m1, m2)
            if alpha != 1:
                prod = prod * alpha
            b_sym = _ensure_sym(tr, bias, dtype=prod.dtype)
            if beta != 1:
                b_sym = b_sym * beta
            return prod + b_sym

        # --- Shape / layout ops ---
        if name in (
            "aten.view.default",
            "aten.reshape.default",
            "aten._unsafe_view.default",
        ):
            if isinstance(args[0], tuple) and args[0][0] == "_int_stack":
                return args[0]
            if id(args[0]) in self._const_int_vals:
                arr = self._const_int_vals[id(args[0])]
                arr = arr.reshape(_resolve_view_shape(arr.shape, args[1]))
                sym = tr.asarray(arr, dtype="int64")
                self._const_int_vals[id(sym)] = arr
                return sym
            if not _is_sym(args[0]) and hasattr(args[0], "shape"):
                return tr.reshape(
                    args[0], _resolve_view_shape(tuple(args[0].shape), args[1])
                )
            x = _ensure_sym(tr, args[0])
            return tr.reshape(x, _resolve_view_shape(x.shape, args[1]))

        if name == "aten.unsqueeze.default":
            if id(args[0]) in self._const_int_vals:
                arr = self._const_int_vals[id(args[0])]
                ax = _normalize_axis(int(args[1]), arr.ndim + 1)
                new_arr = np.expand_dims(arr, axis=ax)
                sym = tr.asarray(new_arr, dtype="int64")
                self._const_int_vals[id(sym)] = new_arr
                return sym
            if hasattr(args[0], "dtype") and str(args[0].dtype) == "int64":
                if not hasattr(args[0], "node") and hasattr(args[0], "mask"):
                    ax = _normalize_axis(int(args[1]), len(args[0].shape) + 1)
                    return tr.expand_dims(args[0].mask, axis=ax)
                sh = list(args[0].shape)
                ax = _normalize_axis(int(args[1]), len(sh) + 1)
                sh.insert(ax, 1)
                return tr.reshape(args[0], tuple(sh))
            x = _ensure_sym(tr, args[0])
            ax = _normalize_axis(int(args[1]), x.ndim + 1)
            return tr.expand_dims(x, axis=ax)

        if name in ("aten.squeeze.dims", "aten.squeeze.dim", "aten.squeeze.default"):
            if name == "aten.squeeze.dim":
                raw_dims = (int(args[1]),)
            elif name == "aten.squeeze.default":
                sh0 = tuple(args[0].shape)
                raw_dims = tuple(i for i, s in enumerate(sh0) if s == 1)
            else:
                raw_dims = tuple(int(d) for d in args[1])
            if hasattr(args[0], "dtype") and str(args[0].dtype) == "int64":
                sh = list(args[0].shape)
                dims = tuple(_normalize_axis(d, len(sh)) for d in raw_dims)
                new_sh = tuple(
                    s for i, s in enumerate(sh) if not (i in dims and s == 1)
                )
                if id(args[0]) in self._const_int_vals:
                    new_arr = self._const_int_vals[id(args[0])].reshape(new_sh)
                    sym = tr.asarray(new_arr, dtype="int64")
                    self._const_int_vals[id(sym)] = new_arr
                    return sym
                return tr.reshape(args[0], new_sh)
            x = _ensure_sym(tr, args[0])
            dims = tuple(_normalize_axis(d, x.ndim) for d in raw_dims)
            new_shape = tuple(
                s for i, s in enumerate(x.shape) if not (i in dims and s == 1)
            )
            return tr.reshape(x, new_shape)

        if name == "aten.t.default":
            x = _ensure_sym(tr, args[0])
            return x if x.ndim < 2 else tr.permute_dims(x, (1, 0))

        if name == "aten.transpose.int":
            x = _ensure_sym(tr, args[0])
            d0 = _normalize_axis(int(args[1]), x.ndim)
            d1 = _normalize_axis(int(args[2]), x.ndim)
            axes = list(range(x.ndim))
            axes[d0], axes[d1] = axes[d1], axes[d0]
            return tr.permute_dims(x, tuple(axes))

        if name == "aten.permute.default":
            x = _ensure_sym(tr, args[0])
            axes = tuple(_normalize_axis(int(d), x.ndim) for d in args[1])
            return tr.permute_dims(x, axes)

        if name in ("aten.expand.default", "aten.expand_copy.default"):
            if not _is_sym(args[0]) and hasattr(args[0], "shape"):
                tgt = [int(d) for d in args[1]]
                pad = len(tgt) - len(args[0].shape)
                resolved = tuple(
                    args[0].shape[i - pad] if d == -1 else d for i, d in enumerate(tgt)
                )
                return ("_expanded_int_idx", args[0], resolved)
            x = _ensure_sym(tr, args[0])
            if str(x.dtype) == "int64":
                tgt = [int(d) for d in args[1]]
                pad = len(tgt) - x.ndim
                resolved = tuple(
                    x.shape[i - pad] if d == -1 else d for i, d in enumerate(tgt)
                )
                return ("_expanded_int_idx", x, resolved)
            tgt = [int(d) for d in args[1]]
            pad = len(tgt) - x.ndim
            resolved = tuple(
                x.shape[i - pad] if d == -1 else d for i, d in enumerate(tgt)
            )
            return tr.broadcast_to(x, resolved)

        if name == "aten.repeat.default":
            x = _ensure_sym(tr, args[0])
            reps = tuple(int(r) for r in args[1])
            cur = x
            if len(reps) > cur.ndim:
                cur = tr.reshape(cur, (1,) * (len(reps) - cur.ndim) + cur.shape)
            for ax, r in enumerate(reps):
                if r > 1:
                    cur = tr.concat([cur] * r, axis=ax)
            return cur

        if name == "aten.stack.default":
            raw_list = list(args[0])
            ax_raw = int(args[1]) if len(args) > 1 else 0
            if (
                all(hasattr(t, "dtype") and str(t.dtype) == "int64" for t in raw_list)
                and ax_raw == 0
            ):
                return ("_int_stack", [tr.reshape(t, (-1,)) for t in raw_list])
            tensors = [_ensure_sym(tr, t) for t in raw_list]
            ax = _normalize_axis(ax_raw, tensors[0].ndim + 1)
            return tr.concat([tr.expand_dims(t, axis=ax) for t in tensors], axis=ax)

        if name == "aten.cat.default":
            raw_list = list(args[0])
            ax_raw = int(args[1]) if len(args) > 1 else 0
            if (
                all(hasattr(t, "dtype") and str(t.dtype) == "int64" for t in raw_list)
                and ax_raw == 0
            ):
                return ("_int_stack", [tr.reshape(t, (-1,)) for t in raw_list])
            if (
                len(raw_list) == 2
                and isinstance(raw_list[1], tuple)
                and raw_list[1][0] == "_dummy_tail"
            ):
                return _ensure_sym(tr, raw_list[0])
            tensors = [_ensure_sym(tr, t) for t in raw_list]
            ax = _normalize_axis(ax_raw, tensors[0].ndim)
            return tr.concat(tensors, axis=ax)

        if name == "aten.select.int":
            if (
                isinstance(args[0], tuple)
                and args[0][0] == "_int_stack"
                and int(args[1]) == 0
            ):
                return args[0][1][int(args[2])]
            x = _ensure_sym(tr, args[0])
            ax = _normalize_axis(int(args[1]), x.ndim)
            idx = int(args[2])
            if idx < 0:
                idx += x.shape[ax]
            sl: list[typing.Any] = [slice(None)] * x.ndim
            sl[ax] = idx
            return x[tuple(sl)]

        if name == "aten.slice.Tensor":
            x = _ensure_sym(tr, args[0])
            ax = _normalize_axis(int(args[1]), x.ndim)
            start = args[2] if len(args) > 2 else 0
            end = args[3] if len(args) > 3 else x.shape[ax]
            step = args[4] if len(args) > 4 else 1
            if start is None:
                start = 0
            if end is None:
                end = x.shape[ax]
            if start < 0:
                start = max(0, x.shape[ax] + start)
            if end > x.shape[ax]:
                end = x.shape[ax]
            elif end < 0:
                end = max(0, x.shape[ax] + end)
            if start == 0 and end == x.shape[ax] and step == 1:
                return x
            raw_start = args[2] if len(args) > 2 else 0
            if (
                ax == 1
                and x.ndim == 3
                and x.shape[0] == 1
                and raw_start == -1
                and end == x.shape[ax]
            ):
                return ("_dummy_tail", x.shape)
            sl = [slice(None)] * x.ndim
            sl[ax] = slice(start, end, step)
            return x[tuple(sl)]

        if name == "aten.split.Tensor":
            x = _ensure_sym(tr, args[0])
            sz = int(args[1])
            ax = _normalize_axis(int(args[2]) if len(args) > 2 else 0, x.ndim)
            total = x.shape[ax]
            parts = []
            for off in range(0, total, sz):
                sl = [slice(None)] * x.ndim
                sl[ax] = slice(off, min(off + sz, total))
                parts.append(x[tuple(sl)])
            return tuple(parts)

        if name == "aten.split_with_sizes.default":
            x = _ensure_sym(tr, args[0])
            sizes = [int(s) for s in args[1]]
            ax = _normalize_axis(int(args[2]) if len(args) > 2 else 0, x.ndim)
            parts = []
            off = 0
            for sz in sizes:
                sl = [slice(None)] * x.ndim
                sl[ax] = slice(off, off + sz)
                parts.append(x[tuple(sl)])
                off += sz
            return tuple(parts)

        if name == "aten.constant_pad_nd.default":
            x = _ensure_sym(tr, args[0])
            pad = [int(p) for p in args[1]]
            val = float(args[2]) if len(args) > 2 else 0.0
            cur = x
            for k in range(0, len(pad), 2):
                ax = cur.ndim - 1 - (k // 2)
                pl, pr = pad[k], pad[k + 1]
                parts = []
                if pl > 0:
                    s_l = list(cur.shape)
                    s_l[ax] = pl
                    parts.append(self._anchor_shape(tuple(s_l), val, cur.dtype))
                parts.append(cur)
                if pr > 0:
                    s_r = list(cur.shape)
                    s_r[ax] = pr
                    parts.append(self._anchor_shape(tuple(s_r), val, cur.dtype))
                if len(parts) > 1:
                    cur = tr.concat(parts, axis=ax)
            return cur

        if name == "aten.unbind.int":
            x = _ensure_sym(tr, args[0])
            ax = _normalize_axis(int(args[1]) if len(args) > 1 else 0, x.ndim)
            parts = []
            for idx_u in range(x.shape[ax]):
                sl_u: list[typing.Any] = [slice(None)] * x.ndim
                sl_u[ax] = idx_u
                parts.append(x[tuple(sl_u)])
            return tuple(parts)

        if name == "aten.slice_backward.default":
            g = _ensure_sym(tr, args[0])
            sizes = tuple(int(d) for d in args[1])
            dim = _normalize_axis(int(args[2]), len(sizes))
            full_len = sizes[dim]
            start = int(args[3]) if args[3] is not None else 0
            end = int(args[4]) if args[4] is not None else full_len
            step = int(args[5]) if len(args) > 5 and args[5] is not None else 1
            if step != 1:
                raise NotImplementedError(f"slice_backward step={step} unsupported")
            if start < 0:
                start = max(0, full_len + start)
            start = min(start, full_len)
            if end < 0:
                end = max(0, full_len + end)
            end = min(end, full_len)
            parts = []
            if start > 0:
                s_l = list(sizes)
                s_l[dim] = start
                parts.append(self._anchor_shape(tuple(s_l), 0.0, g.dtype))
            parts.append(g)
            if end < full_len:
                s_r = list(sizes)
                s_r[dim] = full_len - end
                parts.append(self._anchor_shape(tuple(s_r), 0.0, g.dtype))
            return parts[0] if len(parts) == 1 else tr.concat(parts, axis=dim)

        if name == "aten.select_backward.default":
            g = _ensure_sym(tr, args[0])
            sizes = tuple(int(d) for d in args[1])
            dim = _normalize_axis(int(args[2]), len(sizes))
            full_len = sizes[dim]
            idx_s = int(args[3])
            if idx_s < 0:
                idx_s += full_len
            g_exp = tr.expand_dims(g, axis=dim)
            parts = []
            if idx_s > 0:
                s_l = list(sizes)
                s_l[dim] = idx_s
                parts.append(self._anchor_shape(tuple(s_l), 0.0, g.dtype))
            parts.append(g_exp)
            if idx_s + 1 < full_len:
                s_r = list(sizes)
                s_r[dim] = full_len - (idx_s + 1)
                parts.append(self._anchor_shape(tuple(s_r), 0.0, g.dtype))
            return parts[0] if len(parts) == 1 else tr.concat(parts, axis=dim)

        if name == "aten.slice_scatter.default":
            dst = _ensure_sym(tr, args[0])
            src = _ensure_sym(tr, args[1], dtype=dst.dtype)
            dim = _normalize_axis(int(args[2]) if len(args) > 2 else 0, dst.ndim)
            start = int(args[3]) if len(args) > 3 and args[3] is not None else 0
            end = (
                int(args[4])
                if len(args) > 4 and args[4] is not None
                else dst.shape[dim]
            )
            step = int(args[5]) if len(args) > 5 and args[5] is not None else 1
            if step != 1:
                raise NotImplementedError(f"slice_scatter step={step} unsupported")
            if start < 0:
                start = max(0, dst.shape[dim] + start)
            if end > dst.shape[dim]:
                end = dst.shape[dim]
            elif end < 0:
                end = max(0, dst.shape[dim] + end)
            parts = []
            if start > 0:
                sl = [slice(None)] * dst.ndim
                sl[dim] = slice(0, start)
                parts.append(dst[tuple(sl)])
            parts.append(src)
            if end < dst.shape[dim]:
                sl = [slice(None)] * dst.ndim
                sl[dim] = slice(end, dst.shape[dim])
                parts.append(dst[tuple(sl)])
            return parts[0] if len(parts) == 1 else tr.concat(parts, axis=dim)

        # --- Indexing, gather, scatter ---
        if name == "aten.embedding.default":
            weight = _ensure_sym(tr, args[0])
            indices = _ensure_sym(tr, args[1], dtype="int64")
            return tr.take(weight, indices, axis=0)

        if name == "aten.index_select.default":
            x = _ensure_sym(tr, args[0])
            dim = _normalize_axis(int(args[1]), x.ndim)
            idx = self._unwrap_1d_idx(args[2])
            return tr.take(x, idx, axis=dim)

        if name == "aten.index.Tensor":
            x = _ensure_sym(tr, args[0])
            idx_list = list(args[1])
            non_none = [(ax, ind) for ax, ind in enumerate(idx_list) if ind is not None]
            if len(non_none) == 1:
                ax, ind = non_none[0]
                if (
                    isinstance(ind, tuple)
                    and len(ind) == 3
                    and ind[0] == "_expanded_int_idx"
                ):
                    ind = ind[1]
                # Preserve multi-dimensional index shapes (e.g. neighbor lists
                # or deferred int64 gathers) instead of flattening them to 1D.
                idx_arg = (
                    ind
                    if (hasattr(ind, "dtype") and str(ind.dtype) == "int64")
                    else self._unwrap_1d_idx(ind)
                )
                return tr.take(x, idx_arg, axis=ax)
            if len(non_none) >= 2 and all(
                id(ind) in self._const_int_vals for _, ind in non_none
            ):
                axes = [ax for ax, _ in non_none]
                arrs = [self._const_int_vals[id(ind)] for _, ind in non_none]
                bcast_arrs = np.broadcast_arrays(*arrs)
                out_idx_shape = bcast_arrs[0].shape
                if axes == list(range(axes[0], axes[0] + len(axes))):
                    a0 = axes[0]
                    flat = np.zeros(out_idx_shape, dtype=np.int64)
                    prod = 1
                    for ax, arr in zip(
                        reversed(axes), reversed(bcast_arrs), strict=True
                    ):
                        flat = flat + (arr % x.shape[ax]) * prod
                        prod *= x.shape[ax]
                    new_sh = x.shape[:a0] + (prod,) + x.shape[axes[-1] + 1 :]
                    taken = tr.take(
                        tr.reshape(x, new_sh),
                        tr.asarray(flat.reshape(-1), dtype="int64"),
                        axis=a0,
                    )
                    final_sh = x.shape[:a0] + out_idx_shape + x.shape[axes[-1] + 1 :]
                    return tr.reshape(taken, final_sh)
            raise NotImplementedError(
                f"Multi-tensor aten.index.Tensor not yet supported: {idx_list}"
            )

        if name == "aten.gather.default":
            x = _ensure_sym(tr, args[0])
            dim = _normalize_axis(int(args[1]), x.ndim)
            raw_idx = args[2]
            if (
                isinstance(raw_idx, tuple)
                and len(raw_idx) == 3
                and raw_idx[0] == "_expanded_int_idx"
            ):
                base_idx, exp_shape = raw_idx[1], raw_idx[2]
                idx_1d = tr.reshape(base_idx, (-1,))
                if (
                    dim == 0
                    and x.shape[1:] == exp_shape[1:]
                    and idx_1d.shape == (exp_shape[0],)
                ):
                    return tr.take(x, idx_1d, axis=0)
                if dim == 1 and x.ndim == 3 and x.shape[0] == 1 and exp_shape[0] == 1:
                    gathered = tr.take(x[0], idx_1d, axis=0)
                    return tr.reshape(gathered, (1, exp_shape[1], x.shape[2]))
            idx = _ensure_sym(tr, raw_idx, dtype="int64")
            if (
                dim == 0
                and x.ndim == idx.ndim
                and x.shape[1:] == idx.shape[1:]
                and all(d == 1 for d in idx.shape[1:])
            ):
                idx_1d = tr.reshape(idx, (-1,))
                return tr.take(x, idx_1d, axis=0)
            if dim == 1 and x.ndim == 3 and x.shape[0] == 1 and idx.shape[0] == 1:
                idx_1d = tr.reshape(idx[0, :, 0], (-1,))
                gathered = tr.take(x[0], idx_1d, axis=0)
                return tr.reshape(gathered, (1, idx.shape[1], x.shape[2]))
            if dim == 1 and x.ndim == 2 and x.shape[0] == 1 and idx.shape[0] == 1:
                idx_1d = tr.reshape(idx[0], (-1,))
                gathered = tr.take(x[0], idx_1d, axis=0)
                return tr.reshape(gathered, (1, idx.shape[1]))
            raise NotImplementedError(
                f"aten.gather shape={x.shape}, dim={dim}, idx={idx.shape}"
            )

        if name in ("aten.index_add.default", "aten.index_add_.default"):
            dst = _ensure_sym(tr, args[0])
            dim = _normalize_axis(int(args[1]), dst.ndim)
            idx_1d = self._unwrap_1d_idx(args[2])
            src = _ensure_sym(tr, args[3], dtype=dst.dtype)
            alpha = kwargs.get("alpha", 1)
            if alpha != 1:
                src = src * alpha
            return tr.scatter_add(dst, idx_1d, src, axis=dim)

        if name == "aten.scatter_add.default":
            dst = _ensure_sym(tr, args[0])
            dim = _normalize_axis(int(args[1]), dst.ndim)
            idx_1d = self._unwrap_1d_idx(args[2])
            src = _ensure_sym(tr, args[3], dtype=dst.dtype)
            return tr.scatter_add(dst, idx_1d, src, axis=dim)

        if name == "aten.scatter_reduce.two":
            dst = _ensure_sym(tr, args[0])
            dim = _normalize_axis(int(args[1]), dst.ndim)
            idx_1d = self._unwrap_1d_idx(args[2])
            src = _ensure_sym(tr, args[3], dtype=dst.dtype)
            reduce = str(args[4])
            if reduce == "amax" and dim == 0:
                if hasattr(tr, "scatter_max"):
                    res = tr.scatter_max(dst, idx_1d, src, axis=0)
                    return SymbolicArray(tensor_ir.stop_gradient(res.node))
                idx_node = (
                    idx_1d.node if hasattr(idx_1d, "node") else idx_1d.source.node
                )
                out_node = tensor_ir.stop_gradient(
                    tensor_ir.runtime_indexed_max(dst.node, src.node, [(0, idx_node)])
                )
                return SymbolicArray(out_node)
            raise NotImplementedError(f"scatter_reduce reduce={reduce}, dim={dim}")

        if name == "aten.index_put.default":
            dst = _ensure_sym(tr, args[0])
            indices = list(args[1])
            values = _ensure_sym(tr, args[2], dtype=dst.dtype)
            accumulate = bool(args[3]) if len(args) > 3 else False
            non_none = [(ax, ind) for ax, ind in enumerate(indices) if ind is not None]
            if len(non_none) == 1:
                ax, ind = non_none[0]
                if accumulate:
                    return tr.scatter_add(
                        dst, self._unwrap_1d_idx(ind), values, axis=ax
                    )
                if id(ind) in self._const_int_vals:
                    pos_arr = self._const_int_vals[id(ind)].reshape(-1)
                    dim_len = dst.shape[ax]
                    if np.array_equal(
                        pos_arr, np.arange(pos_arr[0], pos_arr[0] + len(pos_arr))
                    ):
                        s0 = int(pos_arr[0])
                        s1 = s0 + len(pos_arr)
                        parts = []
                        if s0 > 0:
                            sl = [slice(None)] * dst.ndim
                            sl[ax] = slice(0, s0)
                            parts.append(dst[tuple(sl)])
                        parts.append(values)
                        if s1 < dim_len:
                            sl = [slice(None)] * dst.ndim
                            sl[ax] = slice(s1, dim_len)
                            parts.append(dst[tuple(sl)])
                        return (
                            parts[0] if len(parts) == 1 else tr.concat(parts, axis=ax)
                        )
                    p_mat = np.zeros(
                        (len(pos_arr), dim_len),
                        dtype=np.float64 if dst.dtype == "float64" else np.float32,
                    )
                    for r_i, c_i in enumerate(pos_arr):
                        p_mat[r_i, int(c_i)] = 1.0
                    keep = np.ones((dim_len,), dtype=p_mat.dtype)
                    keep[pos_arr] = 0.0
                    keep_shape = tuple(
                        dim_len if i == ax else 1 for i in range(dst.ndim)
                    )
                    dst_masked = dst * tr.asarray(
                        keep.reshape(keep_shape), dtype=dst.dtype
                    )
                    perm = [i for i in range(dst.ndim) if i != ax] + [ax]
                    inv_perm = [0] * dst.ndim
                    for i, p_ax in enumerate(perm):
                        inv_perm[p_ax] = i
                    v_last = tr.permute_dims(values, tuple(perm))
                    scattered_last = tr.matmul(
                        v_last, tr.asarray(p_mat, dtype=dst.dtype)
                    )
                    return dst_masked + tr.permute_dims(scattered_last, tuple(inv_perm))
            raise NotImplementedError(
                f"index_put indices={indices}, accumulate={accumulate}, dst={dst.shape}"
            )

        if name in ("aten.real.default",):
            return tr.real(_ensure_sym(tr, args[0]))
        if name in ("aten.imag.default",):
            return tr.imag(_ensure_sym(tr, args[0]))
        if name in ("aten.conj_physical.default", "aten._conj.default"):
            return tr.conj(_ensure_sym(tr, args[0]))
        if name == "aten.complex.default":
            return tr.complex_compose(
                _ensure_sym(tr, args[0]), _ensure_sym(tr, args[1])
            )
        if name == "aten.view_as_real.default":
            z = _ensure_sym(tr, args[0])
            return tr.stack((tr.real(z), tr.imag(z)), axis=-1)
        if name == "aten.view_as_complex.default":
            ri = _ensure_sym(tr, args[0])
            re_ranges = tuple(
                (0, 1) if d == ri.ndim - 1 else (0, ri.shape[d]) for d in range(ri.ndim)
            )
            im_ranges = tuple(
                (1, 2) if d == ri.ndim - 1 else (0, ri.shape[d]) for d in range(ri.ndim)
            )
            re_s = tr.reshape(
                SymbolicArray(tensor_ir.slice_tensor(ri.node, re_ranges)),
                ri.shape[:-1],
            )
            im_s = tr.reshape(
                SymbolicArray(tensor_ir.slice_tensor(ri.node, im_ranges)),
                ri.shape[:-1],
            )
            return tr.complex_compose(re_s, im_s)
        if name == "aten._fft_c2c.default":
            x = _ensure_sym(tr, args[0])
            dims = tuple(_normalize_axis(int(d), x.ndim) for d in args[1])
            norm_code = int(args[2])
            forward = bool(args[3])
            norm = (
                {0: "backward", 1: "ortho", 2: "forward"}
                if forward
                else {0: "forward", 1: "ortho", 2: "backward"}
            )[norm_code]
            return (
                tr.fft(x, axes=dims, norm=norm)
                if forward
                else tr.ifft(x, axes=dims, norm=norm)
            )
        if name == "aten._fft_r2c.default":
            x = _ensure_sym(tr, args[0])
            dims = tuple(_normalize_axis(int(d), x.ndim) for d in args[1])
            norm_code = int(args[2])
            norm = {0: "backward", 1: "ortho", 2: "forward"}[norm_code]
            onesided = bool(args[3])
            full = tr.fft(x, axes=dims, norm=norm)
            if not onesided:
                return full
            last_ax = dims[-1]
            half = x.shape[last_ax] // 2 + 1
            ranges = tuple(
                (0, half) if d == last_ax else (0, x.shape[d]) for d in range(x.ndim)
            )
            return SymbolicArray(tensor_ir.slice_tensor(full.node, ranges))
        if name == "aten._fft_c2r.default":
            x = _ensure_sym(tr, args[0])
            dims = tuple(_normalize_axis(int(d), x.ndim) for d in args[1])
            norm_code = int(args[2])
            norm = {0: "forward", 1: "ortho", 2: "backward"}[norm_code]
            last_dim_size = int(args[3])
            last_ax = dims[-1]
            m = x.shape[last_ax]
            tail_len = last_dim_size - m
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
                # For N-D irfft, Hermitian symmetry negates indices modulo length
                # on all other transformed axes: F[(-k_0)%N_0, ..., N_d - k_d] = conj(F[k_0, ..., k_d]).
                for other_ax in dims[:-1]:
                    n_other = x.shape[other_ax]
                    if n_other > 1:
                        neg_pos = (0, *range(n_other - 1, 0, -1))
                        other_idx = Index(
                            f"irfft_neg_{other_ax}_{n_other}",
                            IndexSpace(f"_array_extent_{n_other}", "matrix", n_other),
                        )
                        mirrored_node = tensor_ir.indexed_gather(
                            mirrored_node, other_ax, neg_pos, other_idx
                        )
                full_idx = Index(
                    f"irfft_full_{last_dim_size}",
                    IndexSpace(
                        f"_array_extent_{last_dim_size}", "matrix", last_dim_size
                    ),
                )
                spec = SymbolicArray(
                    tensor_ir.concat((x.node, mirrored_node), last_ax, full_idx)
                )
            return tr.real(tr.ifft(spec, axes=dims, norm=norm))

        if name == "aten._linalg_check_errors.default":
            return None
        if name == "aten.linalg_cholesky_ex.default":
            a = _ensure_sym(tr, args[0])
            upper = bool(kwargs.get("upper", args[1] if len(args) > 1 else False))
            L = tr.cholesky(a)
            res = tr.matrix_transpose(L) if upper else L
            return (res, tr.zeros((), dtype="int64"))
        if name in ("aten._linalg_solve_ex.default", "aten.linalg_solve_ex.default"):
            a = _ensure_sym(tr, args[0])
            b = _ensure_sym(tr, args[1])
            left = bool(kwargs.get("left", args[2] if len(args) > 2 else True))
            if not left:
                a_t = tr.matrix_transpose(a)
                b_t = tr.matrix_transpose(b)
                x = tr.matrix_transpose(tr.solve(a_t, b_t))
            else:
                x = tr.solve(a, b)
            return (x, None, None, tr.zeros((), dtype="int64"))
        if name == "aten.linalg_solve_triangular.default":
            a = _ensure_sym(tr, args[0])
            b = _ensure_sym(tr, args[1])
            upper = bool(kwargs.get("upper", args[2] if len(args) > 2 else False))
            left = bool(kwargs.get("left", args[3] if len(args) > 3 else True))
            unit = bool(
                kwargs.get("unitriangular", args[4] if len(args) > 4 else False)
            )
            if not left:
                return tr.matrix_transpose(
                    tr.triangular_solve(
                        a,
                        tr.matrix_transpose(b),
                        lower=not upper,
                        transpose_a=True,
                        unit_diagonal=unit,
                    )
                )
            return tr.triangular_solve(
                a, b, lower=not upper, transpose_a=False, unit_diagonal=unit
            )
        if name == "aten._linalg_eigh.default":
            a = _ensure_sym(tr, args[0])
            uplo = str(kwargs.get("UPLO", args[1] if len(args) > 1 else "L")).upper()
            n = a.shape[-1]
            # Mirror the selected triangle via pure IR constants to match PyTorch's UPLO semantics.
            tri_vals = tuple(
                (1 if r <= c else 0) if uplo == "U" else (1 if r >= c else 0)
                for r in range(n)
                for c in range(n)
            )
            strict_vals = tuple(
                (1 if r < c else 0) if uplo == "U" else (1 if r > c else 0)
                for r in range(n)
                for c in range(n)
            )
            tri_spec = tensor_ir.TensorSpec(
                a.node.spec.indices[-2:], dtype=a.dtype, role="constant"
            )
            tri_m = SymbolicArray(tensor_ir.constant(tri_vals, tri_spec))
            strict_m = SymbolicArray(tensor_ir.constant(strict_vals, tri_spec))
            a_sym = a * tri_m + tr.matrix_transpose(a * strict_m)
            return (tr.eigh_values(a_sym), tr.eigh_vectors(a_sym))
        if name == "aten.linalg_inv_ex.default":
            a = _ensure_sym(tr, args[0])
            n = a.shape[-1]
            eye = tr.asarray(np.broadcast_to(np.eye(n), a.shape), dtype=a.dtype)
            return (tr.solve(a, eye), tr.zeros((), dtype="int64"))
        if name == "aten.convolution.default":
            x = _ensure_sym(tr, args[0])
            w = _ensure_sym(tr, args[1])
            bias = args[2]
            stride = tuple(int(v) for v in args[3])
            padding = tuple(int(v) for v in args[4])
            dilation = tuple(int(v) for v in args[5])
            transposed = bool(args[6])
            output_padding = tuple(int(v) for v in args[7])
            groups = int(args[8])
            if groups != 1:
                raise NotImplementedError(
                    f"Grouped convolution (groups={groups}) is not yet supported"
                )
            if transposed:
                # PyTorch ConvTranspose output size:
                # out_d = (in_d - 1) * stride - 2 * pad + dilation * (k - 1) + output_padding + 1
                out_sp = tuple(
                    (x.shape[2 + d] - 1) * stride[d]
                    - 2 * padding[d]
                    + dilation[d] * (w.shape[2 + d] - 1)
                    + output_padding[d]
                    + 1
                    for d in range(x.ndim - 2)
                )
                out = tr.conv_nd_transpose(
                    x,
                    w,
                    output_spatial=out_sp,
                    strides=stride,
                    padding=padding,
                    dilations=dilation,
                )
            else:
                out = tr.conv_nd(
                    x, w, strides=stride, padding=padding, dilations=dilation
                )
            if bias is not None:
                b = _ensure_sym(tr, bias, dtype=out.dtype)
                b_shape = (1, out.shape[1], *((1,) * (out.ndim - 2)))
                out = out + tr.reshape(b, b_shape)
            return out

        raise NotImplementedError(
            f"Unsupported Core ATen op in CoreAtenFxLowerer: {name} (args={len(args)})"
        )


def enable_differentiable_inputs(
    prog: Program, diff_names: typing.AbstractSet[str]
) -> Program:
    """Rebuild a TensorIR ``Program`` with fresh provenance and ``differentiable=True`` on selected inputs."""
    repl = {}
    for nd in prog.nodes:
        if nd.op == "input":
            is_diff = nd.attrs["name"] in diff_names
            if nd.spec.differentiable != is_diff:
                repl[nd] = tensor_ir.input_tensor(
                    nd.attrs["name"], replace(nd.spec, differentiable=is_diff)
                )
    rebuilt = ad_program._rebuild(prog, repl) if repl else prog
    return Program(rebuilt.outputs, rebuilt.nodes)


@contextmanager
def _fx_trace_compat_context(
    torch: typing.Any,
    *,
    specialize_static_int_scalars: bool = True,
    disallowed_placeholder_indices: typing.AbstractSet[int] = frozenset(),
) -> typing.Generator[None, None, None]:
    """Compatibility context for tracing unmodified PyTorch modules via ``make_fx(functionalize(fn))``.

    1. Intercepts in-place ``Tensor.requires_grad_()`` as a no-op returning ``self``.
       Unmodified MLIPs (such as ``mace-torch``'s ``prepare_graph``) call
       ``positions.requires_grad_(True)`` inside ``forward()`` even when
       ``compute_force=False``, which functorch's ``functionalize`` otherwise rejects.
       TensorIR performs all differentiation symbolically post-trace.
    2. When ``specialize_static_int_scalars=True`` (``tracing_mode="real"``),
       intercepts ``aten._local_scalar_dense.default`` (``.item()``, ``int()``,
       ``bool()``) and ``Tensor.tolist()`` on non-floating, non-complex tensors
       whose FX proxy ancestors do not depend on any disallowed (floating,
       complex, or differentiable) placeholder. This allows static graph-count
       metadata checks (such as ``MatterSim``'s ``num_bonds`` / ``num_three_body``)
       to specialize cleanly while continuing to reject data-dependent scalar
       extraction from floating/differentiable tensors.
    """
    from torch.fx.experimental.proxy_tensor import (
        ProxyTorchDispatchMode,
        get_proxy_slot,
    )
    from torch.overrides import TorchFunctionMode
    from torch.utils._python_dispatch import (
        TorchDispatchMode,
        _get_current_dispatch_mode_stack,
    )

    def _inspect_static_int_tensor(t: typing.Any) -> typing.Any | None:
        if not isinstance(t, torch.Tensor) or t.is_floating_point() or t.is_complex():
            return None
        # Flush any pending in-place functional mutations with dispatch enabled
        # so both the concrete tensor values and the proxy graph reflect mutations.
        if torch._is_functional_tensor(t):
            torch._sync(t)
        modes = [
            m
            for m in _get_current_dispatch_mode_stack()
            if isinstance(m, ProxyTorchDispatchMode)
        ]
        with torch._C._DisableTorchDispatch():
            layers: list[typing.Any] = []
            cur: typing.Any = t
            seen: set[int] = set()
            while id(cur) not in seen:
                seen.add(id(cur))
                layers.append(cur)
                if torch._C._functorch.is_functorch_wrapped_tensor(cur):
                    cur = torch._C._functorch.get_unwrapped(cur)
                elif hasattr(cur, "elem"):
                    cur = cur.elem
                elif torch._is_functional_tensor(cur):
                    cur = torch._from_functional_tensor(cur)
                else:
                    break
            real_t = layers[-1]
            if isinstance(real_t, torch._subclasses.FakeTensor):
                return None
            proxy_nodes: list[typing.Any] = []
            for mode in modes:
                for layer in layers:
                    slot = get_proxy_slot(layer, mode.tracer, None)
                    if slot is not None:
                        if hasattr(slot, "proxy") and hasattr(slot.proxy, "node"):
                            proxy_nodes.append(slot.proxy.node)
                        elif hasattr(slot, "node"):
                            proxy_nodes.append(slot.node)
            # Fail closed for wrapped tensors inside ProxyTorchDispatchMode when
            # their proxy lineage cannot be recovered; unwrapped closure constants
            # and module buffers have len(layers) == 1.
            if modes and len(layers) > 1 and not proxy_nodes:
                return None
            if proxy_nodes:
                graph = proxy_nodes[0].graph
                phs = [nd for nd in graph.nodes if nd.op == "placeholder"]
                disallowed_nodes = {
                    phs[i] for i in disallowed_placeholder_indices if i < len(phs)
                }
                visited: set[typing.Any] = set()
                stack = list(proxy_nodes)
                while stack:
                    nd = stack.pop()
                    if nd in visited:
                        continue
                    visited.add(nd)
                    if nd in disallowed_nodes:
                        return None
                    stack.extend(nd.all_input_nodes)
            return real_t

    class _CompatFunctionMode(TorchFunctionMode):
        def __torch_function__(
            self,
            func: typing.Any,
            types: typing.Any,
            args: tuple[typing.Any, ...] = (),
            kwargs: dict[str, typing.Any] | None = None,
        ) -> typing.Any:
            if func is torch.Tensor.requires_grad_:
                return args[0]
            if specialize_static_int_scalars and func is torch.Tensor.tolist and args:
                real_t = _inspect_static_int_tensor(args[0])
                if real_t is not None:
                    with torch._C._DisableTorchDispatch():
                        return real_t.tolist()
            return func(*args, **(kwargs or {}))

    class _StaticIntScalarDispatchMode(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: typing.Any,
            types: typing.Any,
            args: tuple[typing.Any, ...] = (),
            kwargs: dict[str, typing.Any] | None = None,
        ) -> typing.Any:
            if func is torch.ops.aten._local_scalar_dense.default and args:
                real_t = _inspect_static_int_tensor(args[0])
                if real_t is not None:
                    with torch._C._DisableTorchDispatch():
                        return func(real_t)
            return func(*args, **(kwargs or {}))

    if specialize_static_int_scalars:
        with _CompatFunctionMode(), _StaticIntScalarDispatchMode():
            yield
    else:
        with _CompatFunctionMode():
            yield


def lower_fx_to_tensor_ir(
    fn: typing.Callable[..., typing.Any],
    example_inputs: tuple[typing.Any, ...],
    *,
    input_names: typing.Sequence[str],
    differentiable_inputs: typing.AbstractSet[str] = frozenset(),
    default_float_dtype: str = "float32",
    sym_zero_anchors_fn: typing.Callable[
        [ArrayApiTracer, dict[str, SymbolicArray]], typing.Sequence[SymbolicArray]
    ]
    | None = None,
    tracing_mode: typing.Literal["real", "fake", "symbolic"] = "real",
    static_inputs: typing.AbstractSet[str] = frozenset(),
) -> tuple[Program, ArrayApiTracer]:
    """Capture a pure PyTorch function via ``make_fx(functionalize(fn))`` into TensorIR.

    Parameters
    ----------
    tracing_mode:
        Proxy-tensor tracing mode forwarded to ``torch.fx.experimental.proxy_tensor.make_fx``
        (``"real"``, ``"fake"``, or ``"symbolic"``). Defaults to ``"real"``, which
        also allows safe scalar-count specialization (``.item()`` / ``.tolist()``)
        on non-differentiable integer/bool metadata tensors.
    static_inputs:
        Optional subset of ``input_names`` (disjoint from ``differentiable_inputs``)
        to bind as concrete compile-time constants rather than traced placeholders,
        allowing arbitrary Python metadata inspection during tracing.
    """
    torch = _require_torch()
    from torch.func import functionalize
    from torch.fx.experimental.proxy_tensor import make_fx

    if tracing_mode not in ("real", "fake", "symbolic"):
        raise ValueError(
            f"tracing_mode must be 'real', 'fake', or 'symbolic'; got {tracing_mode!r}"
        )
    if len(input_names) != len(example_inputs):
        raise ValueError(
            f"input_names length ({len(input_names)}) must match example_inputs length ({len(example_inputs)})"
        )
    unknown_static = set(static_inputs) - set(input_names)
    if unknown_static:
        raise ValueError(
            f"static_inputs contains unknown names: {sorted(unknown_static)}"
        )
    overlap = set(static_inputs) & set(differentiable_inputs)
    if overlap:
        raise ValueError(
            f"static_inputs must be disjoint from differentiable_inputs: {sorted(overlap)}"
        )

    static_set = frozenset(static_inputs)
    traced_positions = [
        idx for idx, name in enumerate(input_names) if name not in static_set
    ]
    traced_names = [input_names[idx] for idx in traced_positions]
    traced_examples = tuple(example_inputs[idx] for idx in traced_positions)

    # Disallow specializing .item()/tolist() on any tensor derived from a
    # differentiable, floating, or complex placeholder.
    disallowed_ph_indices = {
        pos
        for pos, (name, ex) in enumerate(
            zip(traced_names, traced_examples, strict=True)
        )
        if (
            name in differentiable_inputs
            or (
                isinstance(ex, torch.Tensor)
                and (ex.is_floating_point() or ex.is_complex())
            )
        )
    }

    def _traced_fn(*traced_args: typing.Any) -> typing.Any:
        with _fx_trace_compat_context(
            torch,
            specialize_static_int_scalars=(tracing_mode == "real"),
            disallowed_placeholder_indices=disallowed_ph_indices,
        ):
            if not static_set:
                return fn(*traced_args)
            full_args = list(example_inputs)
            for orig_idx, val in zip(traced_positions, traced_args, strict=True):
                full_args[orig_idx] = val
            return fn(*full_args)

    gm = make_fx(
        functionalize(_traced_fn),
        decomposition_table=_tensor_ir_decompositions(torch),
        tracing_mode=tracing_mode,
        _allow_non_fake_inputs=(tracing_mode != "real"),
    )(*traced_examples)
    # Prune dead integer metadata ops (e.g. `num_three_body.sum() > 0` consumed
    # only by a specialized `.item()` guard) before lowering into TensorIR.
    gm.graph.eliminate_dead_code()
    gm.recompile()

    tr = ArrayApiTracer()
    sym_inputs: list[SymbolicArray] = []
    sym_by_name: dict[str, SymbolicArray] = {}
    for name, ex in zip(traced_names, traced_examples, strict=True):
        dt = _torch_dtype_to_str(ex.dtype, default_float_dtype)
        sym = tr.register_input(
            name,
            tuple(int(d) for d in ex.shape),
            dtype=dt,
            differentiable=(name in differentiable_inputs),
        )
        sym_inputs.append(sym)
        sym_by_name[name] = sym
    anchors = sym_zero_anchors_fn(tr, sym_by_name) if sym_zero_anchors_fn else ()
    lowerer = CoreAtenFxLowerer(
        gm,
        tr,
        default_float_dtype=default_float_dtype,
        sym_zero_anchors=anchors,
    )
    with tr.activate():
        out = lowerer.run(*sym_inputs)
    if isinstance(out, SymbolicArray):
        outputs = {"out": out.node}
    elif isinstance(out, tuple):
        outputs = {f"out_{i}": _ensure_sym(tr, x).node for i, x in enumerate(out)}
    elif isinstance(out, dict):
        outputs = {str(k): _ensure_sym(tr, v).node for k, v in out.items()}
    else:
        outputs = {"out": _ensure_sym(tr, out).node}
    return optimize(Program(outputs)), tr


def build_energy_force_program(
    prog_energy: Program,
    *,
    energy_output: str = "energy",
    coord_input: str = "coord",
) -> Program:
    """Derive a joint ``(energy, grad_coord)`` TensorIR program via reverse-mode VJP."""
    vjp = transpose_program(
        prog_energy,
        (energy_output,),
        inputs=(coord_input,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    rev = vjp.program
    rev_ins = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
    rebuilt_e = ad_program._rebuild(
        prog_energy,
        {
            nd: rev_ins[nd.attrs["name"]]
            for nd in prog_energy.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_ins
        },
    )
    return optimize(
        _prune_ad_zero_branches(
            Program(
                {
                    "energy": rebuilt_e.outputs[energy_output],
                    "grad_coord": rev.outputs[f"bar_{coord_input}"],
                },
                tuple(dict.fromkeys((*rebuilt_e.nodes, *rev.nodes))),
            )
        )
    )


def build_hvp_program(
    prog_ef: Program,
    *,
    coord_input: str = "coord",
    theta_names: typing.Iterable[str] = (),
) -> Program:
    """Derive a joint ``(energy, grad_coord, d_grad_coord = H @ v)`` program via JVP-over-VJP."""
    prog_diff = enable_differentiable_inputs(prog_ef, {coord_input, *theta_names})
    jvp = linearize(
        prog_diff,
        (coord_input,),
        outputs=("grad_coord",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    jvp_prog = jvp.program
    jvp_ins = {nd.attrs["name"]: nd for nd in jvp_prog.nodes if nd.op == "input"}
    rebuilt = ad_program._rebuild(
        prog_diff,
        {
            nd: jvp_ins[nd.attrs["name"]]
            for nd in prog_diff.nodes
            if nd.op == "input" and nd.attrs["name"] in jvp_ins
        },
    )
    return optimize(
        _prune_ad_zero_branches(
            Program(
                {
                    "energy": rebuilt.outputs["energy"],
                    "grad_coord": rebuilt.outputs["grad_coord"],
                    "d_grad_coord": jvp_prog.outputs["d_grad_coord"],
                },
                tuple(dict.fromkeys((*rebuilt.nodes, *jvp_prog.nodes))),
            )
        )
    )


def build_ef_training_program(
    prog_ef: Program,
    theta_names: typing.Sequence[str],
    *,
    dtype: str = "float32",
) -> tuple[Program, tuple[str, ...]]:
    """Build 2nd-order ``E + F`` training program ``(loss, bar_theta_*)``."""
    prog_diff = enable_differentiable_inputs(prog_ef, set(theta_names))
    e_raw = prog_diff.outputs["energy"]
    e_nd = e_raw if e_raw.spec.dtype == dtype else tensor_ir.cast(e_raw, dtype)
    g_nd = prog_diff.outputs["grad_coord"]
    e_ref = tensor_ir.input_tensor(
        "e_ref",
        TensorSpec(
            indices=e_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    f_ref = tensor_ir.input_tensor(
        "f_ref",
        TensorSpec(
            indices=g_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    half_c = tensor_ir.constant(
        Fraction(1, 2), TensorSpec(dtype=dtype, role="constant")
    )
    de = tensor_ir.add(e_nd, e_ref, coefficients=(1, -1))
    le = tensor_ir.multiply(de, de)
    df = tensor_ir.add(g_nd, f_ref, coefficients=(1, 1))
    lf = tensor_ir.reduce_sum(
        tensor_ir.multiply(df, df), tuple(range(len(g_nd.spec.indices)))
    )
    loss_nd = tensor_ir.multiply(tensor_ir.add(le, lf), half_c)
    prog_loss = Program(
        {"loss": loss_nd},
        tuple(
            dict.fromkeys(
                (*prog_diff.nodes, e_nd, e_ref, f_ref, half_c, de, le, df, lf, loss_nd)
            )
        ),
    )
    live_in = {nd.attrs["name"] for nd in prog_loss.nodes if nd.op == "input"}
    active = tuple(t for t in theta_names if t in live_in)
    vjp = transpose_program(
        prog_loss,
        ("loss",),
        inputs=active,
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    rev = vjp.program
    rev_ins = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
    rebuilt = ad_program._rebuild(
        prog_loss,
        {
            nd: rev_ins[nd.attrs["name"]]
            for nd in prog_loss.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_ins
        },
    )
    prog_train = optimize(
        _prune_ad_zero_branches(
            Program(
                {"loss": rebuilt.outputs["loss"], **rev.outputs},
                tuple(dict.fromkeys((*rebuilt.nodes, *rev.nodes))),
            )
        )
    )
    return prog_train, active


def build_efh_training_program(
    prog_efh_fwd: Program,
    theta_names: typing.Sequence[str],
    *,
    dtype: str = "float32",
) -> tuple[Program, tuple[str, ...]]:
    """Build 3rd-order joint ``E + F + H`` training program ``(loss, bar_theta_*)``."""
    prog_diff = enable_differentiable_inputs(prog_efh_fwd, set(theta_names))
    e_raw = prog_diff.outputs["energy"]
    e_nd = e_raw if e_raw.spec.dtype == dtype else tensor_ir.cast(e_raw, dtype)
    g_nd = prog_diff.outputs["grad_coord"]
    h_nd = prog_diff.outputs["d_grad_coord"]
    e_ref = tensor_ir.input_tensor(
        "e_ref",
        TensorSpec(
            indices=e_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    f_ref = tensor_ir.input_tensor(
        "f_ref",
        TensorSpec(
            indices=g_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    h_ref = tensor_ir.input_tensor(
        "h_ref",
        TensorSpec(
            indices=h_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    w_ef = tensor_ir.input_tensor(
        "w_ef",
        TensorSpec(indices=(), dtype=dtype, role="input", differentiable=False),
    )
    half_c = tensor_ir.constant(
        Fraction(1, 2), TensorSpec(dtype=dtype, role="constant")
    )
    de = tensor_ir.add(e_nd, e_ref, coefficients=(1, -1))
    le = tensor_ir.multiply(de, de)
    df = tensor_ir.add(g_nd, f_ref, coefficients=(1, 1))
    lf = tensor_ir.reduce_sum(
        tensor_ir.multiply(df, df), tuple(range(len(g_nd.spec.indices)))
    )
    dh = tensor_ir.add(h_nd, h_ref, coefficients=(1, -1))
    lh = tensor_ir.reduce_sum(
        tensor_ir.multiply(dh, dh), tuple(range(len(h_nd.spec.indices)))
    )
    loss_nd = tensor_ir.multiply(
        tensor_ir.add(tensor_ir.multiply(tensor_ir.add(le, lf), w_ef), lh),
        half_c,
    )
    prog_loss = Program(
        {"loss": loss_nd},
        tuple(
            dict.fromkeys(
                (
                    *prog_diff.nodes,
                    e_nd,
                    e_ref,
                    f_ref,
                    h_ref,
                    w_ef,
                    half_c,
                    de,
                    le,
                    df,
                    lf,
                    dh,
                    lh,
                    loss_nd,
                )
            )
        ),
    )
    live_in = {nd.attrs["name"] for nd in prog_loss.nodes if nd.op == "input"}
    active = tuple(t for t in theta_names if t in live_in)
    vjp = transpose_program(
        prog_loss,
        ("loss",),
        inputs=active,
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    rev = vjp.program
    rev_ins = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
    rebuilt = ad_program._rebuild(
        prog_loss,
        {
            nd: rev_ins[nd.attrs["name"]]
            for nd in prog_loss.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_ins
        },
    )
    prog_train = optimize(
        _prune_ad_zero_branches(
            Program(
                {"loss": rebuilt.outputs["loss"], **rev.outputs},
                tuple(dict.fromkeys((*rebuilt.nodes, *rev.nodes))),
            )
        )
    )
    return prog_train, active


def build_batched_directional_training_program(
    prog_ef: Program,
    theta_names: typing.Sequence[str],
    *,
    coord_input: str = "coord",
    block_size: int = 1,
    dtype: str = "float32",
) -> tuple[Program, tuple[str, ...]]:
    """Build a block-batched 2nd-order directional training program.

    Evaluates ``block_size`` forward-over-reverse directional second-derivative
    probes in one shared primal/force forward pass and one reverse-mode VJP
    pass, without materializing the full dense ``(d, d)`` predicted matrix.
    Each column slot ``k`` accepts direction ``d_<coord_input>_k``, reference
    column ``target_col_k``, and scalar mask ``w_dir_k`` (``1.0`` for active
    columns, ``0.0`` for padded tail columns on a partial final block). Scalar
    input ``w_ef`` weights the energy and force loss terms (``1.0`` on the
    first block, ``0.0`` on subsequent blocks).
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    prog_diff = enable_differentiable_inputs(prog_ef, {coord_input, *theta_names})
    jvp = linearize(
        prog_diff,
        (coord_input,),
        outputs=("grad_coord",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    jvp_prog = jvp.program

    # Share primal input nodes across prog_diff and all block_size JVP probes
    # so optimize() CSE reuses one primal/force evaluation per block.
    tangent_name = f"d_{coord_input}"
    shared_ins: dict[str, typing.Any] = {}
    tangent_in_nd = None
    for nd in jvp_prog.nodes:
        if nd.op == "input":
            nm = nd.attrs["name"]
            if nm == tangent_name:
                tangent_in_nd = nd
            else:
                shared_ins[nm] = nd
    if tangent_in_nd is None:
        raise ValueError(f"Linearized program missing tangent input {tangent_name!r}")

    rebuilt_base = ad_program._rebuild(
        prog_diff,
        {
            nd: shared_ins[nd.attrs["name"]]
            for nd in prog_diff.nodes
            if nd.op == "input" and nd.attrs["name"] in shared_ins
        },
    )
    e_raw = rebuilt_base.outputs["energy"]
    e_nd = e_raw if e_raw.spec.dtype == dtype else tensor_ir.cast(e_raw, dtype)
    g_raw = rebuilt_base.outputs["grad_coord"]
    g_nd = g_raw if g_raw.spec.dtype == dtype else tensor_ir.cast(g_raw, dtype)

    e_ref = tensor_ir.input_tensor(
        "e_ref",
        TensorSpec(
            indices=e_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    f_ref = tensor_ir.input_tensor(
        "f_ref",
        TensorSpec(
            indices=g_nd.spec.indices, dtype=dtype, role="input", differentiable=False
        ),
    )
    w_ef = tensor_ir.input_tensor(
        "w_ef",
        TensorSpec(indices=(), dtype=dtype, role="input", differentiable=False),
    )
    half_c = tensor_ir.constant(
        Fraction(1, 2), TensorSpec(dtype=dtype, role="constant")
    )

    de = tensor_ir.add(e_nd, e_ref, coefficients=(1, -1))
    le = tensor_ir.multiply(de, de)
    df = tensor_ir.add(g_nd, f_ref, coefficients=(1, 1))
    lf = tensor_ir.reduce_sum(
        tensor_ir.multiply(df, df), tuple(range(len(g_nd.spec.indices)))
    )

    all_nodes: list[typing.Any] = list(rebuilt_base.nodes)
    all_nodes.extend([e_nd, g_nd, e_ref, f_ref, w_ef, half_c, de, le, df, lf])

    l_dir_total = None
    for k in range(block_size):
        v_k = tensor_ir.input_tensor(
            f"d_{coord_input}_{k}",
            TensorSpec(
                indices=tangent_in_nd.spec.indices,
                dtype=tangent_in_nd.spec.dtype,
                role="input",
                differentiable=False,
            ),
        )
        repl_k = {
            nd: shared_ins[nd.attrs["name"]]
            for nd in jvp_prog.nodes
            if nd.op == "input" and nd.attrs["name"] in shared_ins
        }
        repl_k[tangent_in_nd] = v_k
        jvp_k = ad_program._rebuild(jvp_prog, repl_k)
        d_raw = jvp_k.outputs["d_grad_coord"]
        d_k = d_raw if d_raw.spec.dtype == dtype else tensor_ir.cast(d_raw, dtype)
        t_k = tensor_ir.input_tensor(
            f"target_col_{k}",
            TensorSpec(
                indices=d_k.spec.indices,
                dtype=dtype,
                role="input",
                differentiable=False,
            ),
        )
        w_k = tensor_ir.input_tensor(
            f"w_dir_{k}",
            TensorSpec(indices=(), dtype=dtype, role="input", differentiable=False),
        )
        diff_k = tensor_ir.add(d_k, t_k, coefficients=(1, -1))
        sq_k = tensor_ir.reduce_sum(
            tensor_ir.multiply(diff_k, diff_k), tuple(range(len(d_k.spec.indices)))
        )
        l_k = tensor_ir.multiply(sq_k, w_k)
        all_nodes.extend(jvp_k.nodes)
        all_nodes.extend([v_k, d_k, t_k, w_k, diff_k, sq_k, l_k])
        l_dir_total = l_k if l_dir_total is None else tensor_ir.add(l_dir_total, l_k)
        if l_dir_total is not l_k:
            all_nodes.append(l_dir_total)

    assert l_dir_total is not None
    ef_term = tensor_ir.multiply(tensor_ir.add(le, lf), w_ef)
    loss_nd = tensor_ir.multiply(tensor_ir.add(ef_term, l_dir_total), half_c)
    all_nodes.extend([ef_term, loss_nd])

    prog_loss = Program({"loss": loss_nd}, tuple(dict.fromkeys(all_nodes)))
    live_in = {nd.attrs["name"] for nd in prog_loss.nodes if nd.op == "input"}
    active = tuple(t for t in theta_names if t in live_in)
    vjp = transpose_program(
        prog_loss,
        ("loss",),
        inputs=active,
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    rev = vjp.program
    rev_ins = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
    rebuilt = ad_program._rebuild(
        prog_loss,
        {
            nd: rev_ins[nd.attrs["name"]]
            for nd in prog_loss.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_ins
        },
    )
    prog_train = optimize(
        _prune_ad_zero_branches(
            Program(
                {"loss": rebuilt.outputs["loss"], **rev.outputs},
                tuple(dict.fromkeys((*rebuilt.nodes, *rev.nodes))),
            )
        )
    )
    return prog_train, active


def accumulate_directional_training_gradients(
    prog_block: Program,
    active_params: typing.Sequence[str],
    base_feeds: typing.Mapping[str, typing.Any],
    *,
    directions: typing.Any,
    target_columns: typing.Any,
    coord_input: str = "coord",
    block_size: int = 1,
    dtype: str = "float32",
    runner: typing.Any = None,
    use_compiled: bool = False,
    backend: str = "cpu",
    cache_dir: str | None = None,
    sym_extents: typing.Mapping[str, int] | None = None,
) -> tuple[float, dict[str, np.ndarray], dict[str, int]]:
    """Accumulate loss and parameter gradients across directional column blocks.

    Processes ``directions`` and ``target_columns`` in blocks of ``block_size``
    (zero-masking unused tail slots when ``n_directions % block_size != 0``) so
    no dense ``(n_directions, d)`` predicted matrix is ever allocated.

    Returns ``(total_loss, param_grads, memory_accounting)`` where
    ``memory_accounting`` separates ``predicted_matrix_bytes`` (always ``0``),
    ``reference_label_bytes`` (caller-provided target storage), and
    ``workspace_bytes`` (block buffer + accumulated gradient storage).
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    np_dt = np.dtype(dtype)
    dirs_arr = np.asarray(directions, dtype=np_dt)
    tgts_arr = np.asarray(target_columns, dtype=np_dt)
    if dirs_arr.shape != tgts_arr.shape:
        raise ValueError(
            f"directions shape {dirs_arr.shape} != target_columns shape {tgts_arr.shape}"
        )
    if dirs_arr.ndim < 2:
        raise ValueError(
            f"directions must have leading column axis (K, *coord_shape), got {dirs_arr.shape}"
        )

    n_dirs = int(dirs_arr.shape[0])
    col_shape = dirs_arr.shape[1:]
    zero_dir = np.zeros(col_shape, dtype=np_dt)
    zero_col = np.zeros(col_shape, dtype=np_dt)
    one_s = np.array(1.0, dtype=np_dt)
    zero_s = np.array(0.0, dtype=np_dt)

    live_inputs = {
        nd.attrs["name"]: nd for nd in prog_block.live_nodes if nd.op == "input"
    }
    owned_runner = None
    active_runner = runner
    if active_runner is None and use_compiled:
        from ..tensor.native_jit import compile_and_load

        if backend == "cpu":
            resolved_backend: typing.Literal["cpu", "cuda"] = "cpu"
        elif backend == "cuda":
            resolved_backend = "cuda"
        else:
            raise ValueError(
                f"accumulate_directional_training_gradients supports 'cpu' or 'cuda', got {backend!r}"
            )
        owned_runner = compile_and_load(
            prog_block,
            backend=resolved_backend,
            cache_dir=cache_dir,
        )
        active_runner = owned_runner

    total_loss = 0.0
    grads: dict[str, np.ndarray] = {}
    starts = list(range(0, n_dirs, block_size)) if n_dirs > 0 else [0]
    try:
        for block_idx, start in enumerate(starts):
            end = min(start + block_size, n_dirs)
            feeds: dict[str, typing.Any] = {
                k: v for k, v in base_feeds.items() if k in live_inputs
            }
            if "bar_loss" in live_inputs and "bar_loss" not in feeds:
                feeds["bar_loss"] = one_s
            if "w_ef" in live_inputs:
                feeds["w_ef"] = one_s if block_idx == 0 else zero_s
            for k in range(block_size):
                idx = start + k
                d_key = f"d_{coord_input}_{k}"
                t_key = f"target_col_{k}"
                w_key = f"w_dir_{k}"
                if idx < end:
                    if d_key in live_inputs:
                        feeds[d_key] = dirs_arr[idx]
                    if t_key in live_inputs:
                        feeds[t_key] = tgts_arr[idx]
                    if w_key in live_inputs:
                        feeds[w_key] = one_s
                else:
                    if d_key in live_inputs:
                        feeds[d_key] = zero_dir
                    if t_key in live_inputs:
                        feeds[t_key] = zero_col
                    if w_key in live_inputs:
                        feeds[w_key] = zero_s

            if active_runner is not None:
                out = active_runner.run(feeds, sym_extents=sym_extents)
            else:
                out = execute(prog_block, feeds).outputs

            total_loss += float(np.asarray(out["loss"]).reshape(-1)[0])
            for nm in active_params:
                g_val = np.asarray(out[f"bar_{nm}"], dtype=np_dt)
                if nm not in grads:
                    grads[nm] = np.array(g_val, copy=True)
                else:
                    grads[nm] = grads[nm] + g_val
    finally:
        if owned_runner is not None:
            owned_runner.close()

    workspace_bytes = int(
        block_size * (zero_dir.nbytes + zero_col.nbytes)
        + sum(g.nbytes for g in grads.values())
    )
    mem_info = {
        "predicted_matrix_bytes": 0,
        "reference_label_bytes": int(tgts_arr.nbytes),
        "workspace_bytes": workspace_bytes,
        "n_directions": n_dirs,
        "block_size": int(block_size),
        "n_blocks": len(starts),
    }
    return total_loss, grads, mem_info


_LAST_TORCH_COMPILE_EXECUTION: dict[str, dict[str, typing.Any]] = {}


def get_last_torch_compile_execution() -> dict[str, dict[str, typing.Any]]:
    """Return effective backend/precision metadata from the most recent ``torch.compile`` run."""
    return {phase: dict(info) for phase, info in _LAST_TORCH_COMPILE_EXECUTION.items()}


def _parse_symint_dim(dim: typing.Any, torch: typing.Any) -> tuple[str, int] | None:
    """Return ``(symbol_name, factor)`` if ``dim`` is a linear ``SymInt``, ``None`` if static int.

    Raises ``NotImplementedError`` for unsupported nonlinear/affine symbolic expressions
    (e.g. ``s0 + 1`` or ``s0 * s1``) so Dynamo fails cleanly rather than miscompiling.
    """
    if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool):
        return None
    if not isinstance(dim, torch.SymInt):
        raise NotImplementedError(
            f"Unsupported non-integer dimension {dim!r} ({type(dim).__name__}) "
            "in generative_compiler torch.compile backend"
        )
    node = getattr(dim, "node", None)
    expr = getattr(node, "expr", None)
    if expr is None:
        return (str(dim), 1)
    # Try constant integer hint when SymInt has already simplified to a constant.
    if getattr(expr, "is_Integer", False):
        return None
    if getattr(expr, "is_Symbol", False):
        return (str(expr), 1)
    if getattr(expr, "is_Mul", False):
        coeff, rest = expr.as_coeff_Mul()
        if (
            getattr(coeff, "is_Integer", False)
            and int(coeff) > 0
            and getattr(rest, "is_Symbol", False)
        ):
            return (str(rest), int(coeff))
    raise NotImplementedError(
        f"Unsupported symbolic dimension expression {expr!r} in generative_compiler "
        "torch.compile backend (only pure SymInt symbols or positive integer multiples k*s are supported)"
    )


def _is_scalar_shape_arg(val: typing.Any, torch: typing.Any) -> bool:
    """Return True if ``val`` is a scalar SymInt or Python int shape argument from Dynamo."""
    return isinstance(val, torch.SymInt) or (
        isinstance(val, (int, np.integer)) and not isinstance(val, bool)
    )


def _pick_distinct_primes(count: int, forbidden: set[int]) -> list[int]:
    """Return ``count`` distinct primes >= 7 disjoint from ``forbidden``."""
    out: list[int] = []
    cand = 7
    while len(out) < count:
        if cand not in forbidden and all(
            cand % d != 0 for d in range(2, int(cand**0.5) + 1)
        ):
            out.append(cand)
        cand += 2
    return out


def _infer_index_target_symbols(
    prog: Program,
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]],
    prime_to_sym: dict[int, str],
) -> dict[str, str]:
    """Infer ``index_target_symbols`` for int64 dynamic index inputs used in scatter/select ops."""
    idx_targets: dict[str, str] = {}
    if not dynamic_axes or not prime_to_sym:
        return idx_targets

    def _root_input(nd: tensor_ir.Node) -> tensor_ir.Node:
        cur = nd
        while cur.op in tensor_ir.INT64_VIEWS and cur.inputs:
            cur = cur.inputs[0]
        return cur

    for nd in prog.live_nodes:
        if nd.op == "runtime_indexed_scatter_add" and len(nd.inputs) >= 2:
            axes = tuple(int(a) for a in nd.attrs.get("axes", (0,)))
            for ax, idx_nd in zip(axes, nd.inputs[1:], strict=True):
                root_idx = _root_input(idx_nd)
                if root_idx.op == "input":
                    target_dim = int(nd.spec.shape[ax])
                    if target_dim in prime_to_sym:
                        idx_targets[root_idx.attrs["name"]] = prime_to_sym[target_dim]
        elif nd.op == "runtime_indexed_select" and len(nd.inputs) >= 2:
            axes = tuple(int(a) for a in nd.attrs.get("axes", (0,)))
            src_nd = nd.inputs[0]
            for ax, idx_nd in zip(axes, nd.inputs[1:], strict=True):
                root_idx = _root_input(idx_nd)
                if root_idx.op == "input":
                    target_dim = int(src_nd.spec.shape[ax])
                    if target_dim in prime_to_sym:
                        idx_targets[root_idx.attrs["name"]] = prime_to_sym[target_dim]
        elif nd.op == "runtime_indexed_max" and len(nd.inputs) >= 3:
            axes = tuple(int(a) for a in nd.attrs.get("axes", (0,)))
            for ax, idx_nd in zip(axes, nd.inputs[2:], strict=True):
                root_idx = _root_input(idx_nd)
                if root_idx.op == "input":
                    target_dim = int(nd.spec.shape[ax])
                    if target_dim in prime_to_sym:
                        idx_targets[root_idx.attrs["name"]] = prime_to_sym[target_dim]
    return idx_targets


def _build_native_torch_callable(
    prog: Program,
    weights: dict[str, np.ndarray],
    input_names: tuple[str, ...],
    out_names: tuple[str, ...],
    *,
    returns_tuple: bool,
    execution: str = "auto",
    enable_autograd: bool = True,
    target: str = "sm_80",
    gemm_precision: str = "fp32",
    cache_dir: str | None = None,
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]] | None = None,
    symbol_order: tuple[str, ...] = (),
    index_target_symbols: dict[str, str] | None = None,
    tensor_positions: tuple[int, ...] | None = None,
    sym_arg_positions: dict[int, str] | None = None,
    total_orig_args: int | None = None,
    shared_workspace: typing.Any = None,
    interpreter_relower_fn: typing.Callable[
        [tuple[typing.Any, ...]], tuple[Program, dict[str, np.ndarray]]
    ]
    | None = None,
) -> typing.Callable[..., typing.Any]:
    """Build a native CPU/CUDA compiled PyTorch callable with recursive autograd VJP bridge."""
    torch = _require_torch()
    from ..tensor.native_jit import CompiledDynamicProgram, compile_and_load

    opt_prog = optimize(prog)
    dyn_axes_map: dict[str, dict[int, str | tuple[str, int]]] = dict(dynamic_axes or {})
    sym_order_t: tuple[str, ...] = tuple(symbol_order)
    idx_tgt_map: dict[str, str] = dict(index_target_symbols or {})
    t_positions: tuple[int, ...] = (
        tuple(tensor_positions)
        if tensor_positions is not None
        else tuple(range(len(input_names)))
    )
    s_positions: dict[int, str] = dict(sym_arg_positions or {})
    n_expected_args = (
        int(total_orig_args)
        if total_orig_args is not None
        else len(t_positions) + len(s_positions)
    )

    # Track compiled forward, backward, higher-order backward, and execution provenance.
    fwd_cache: dict[str, CompiledDynamicProgram | None] = {}
    fwd_fallback_reason: dict[str, str | None] = {}
    bwd_cache: dict[
        tuple[str, tuple[int, ...], tuple[int, ...]],
        tuple[
            Program,
            CompiledDynamicProgram | None,
            tuple[str, ...],
            tuple[str, ...],
            dict[str, dict[int, str | tuple[str, int]]],
        ],
    ] = {}
    bwd_fallback_reason: dict[
        tuple[str, tuple[int, ...], tuple[int, ...]], str | None
    ] = {}
    bwd_diff_callable_cache: dict[
        tuple[str, tuple[int, ...], tuple[int, ...]],
        typing.Callable[..., typing.Any],
    ] = {}
    interp_shape_cache: dict[
        tuple[typing.Any, ...], tuple[Program, dict[str, np.ndarray]]
    ] = {}
    last_execution: dict[str, dict[str, typing.Any]] = {}

    def _effective_precision(program_ref: Program) -> str:
        dts = sorted(
            {
                nd.spec.dtype
                for nd in program_ref.live_nodes
                if nd.spec.dtype in ("float32", "float64", "complex64", "complex128")
            }
        )
        return ",".join(dts) if dts else "none"

    def _get_fwd_runner(dev_kind: str) -> CompiledDynamicProgram | None:
        if execution == "interpreter":
            fwd_fallback_reason[dev_kind] = "requested_interpreter"
            return None
        chosen: typing.Literal["cpu", "cuda"] = (
            ("cuda" if dev_kind == "cuda" else "cpu")
            if execution == "auto"
            else ("cuda" if execution == "native_cuda" else "cpu")
        )
        if chosen in fwd_cache:
            return fwd_cache[chosen]
        try:
            runner = compile_and_load(
                opt_prog,
                backend=chosen,
                dynamic_axes=dyn_axes_map or None,
                symbol_order=sym_order_t,
                weight_feeds=weights,
                index_target_symbols=idx_tgt_map or None,
                target=target,
                gemm_precision=gemm_precision,
                cache_dir=cache_dir,
            )
            fwd_fallback_reason[chosen] = None
        except Exception as exc:
            if execution != "auto":
                raise
            runner = None
            fwd_fallback_reason[chosen] = f"{type(exc).__name__}: {exc}"
        fwd_cache[chosen] = runner
        return runner

    def _run_compiled(
        runner: CompiledDynamicProgram | None,
        program_ref: Program,
        feed_names: tuple[str, ...],
        feed_tensors: tuple[typing.Any, ...],
        req_out_names: tuple[str, ...],
        dev: typing.Any,
        *,
        sym_overrides: dict[str, int] | None = None,
        phase: str = "forward",
        fallback_reason: str | None = None,
        orig_runtime_args: tuple[typing.Any, ...] | None = None,
    ) -> list[typing.Any]:
        if runner is None:
            active_prog = program_ref
            active_weights = weights
            if (
                phase == "forward"
                and sym_order_t
                and interpreter_relower_fn is not None
                and orig_runtime_args is not None
            ):
                shape_key = tuple(
                    (tuple(int(d) for d in a.shape), str(a.dtype))
                    if isinstance(a, torch.Tensor)
                    else ("scalar", int(a))
                    for a in orig_runtime_args
                )
                if shape_key not in interp_shape_cache:
                    interp_shape_cache[shape_key] = interpreter_relower_fn(
                        orig_runtime_args
                    )
                active_prog, active_weights = interp_shape_cache[shape_key]

            in_dtypes = {
                nd.attrs["name"]: nd.spec.dtype
                for nd in active_prog.live_nodes
                if nd.op == "input"
            }
            feeds: dict[str, np.ndarray] = dict(active_weights)
            for nm, arg in zip(feed_names, feed_tensors, strict=True):
                if nm not in in_dtypes:
                    continue
                exp_dt = in_dtypes[nm]
                if isinstance(arg, torch.Tensor):
                    t_cpu = arg.detach().cpu()
                    if t_cpu.dtype == torch.bfloat16:
                        t_cpu = t_cpu.to(torch.float32)
                    feeds[nm] = np.asarray(t_cpu.numpy(), dtype=np.dtype(exp_dt))
                else:
                    feeds[nm] = np.asarray(arg, dtype=np.dtype(exp_dt))
            res = execute(active_prog, feeds)
            exec_info = {
                "selected_backend": "interpreter",
                "fallback_reason": fallback_reason,
                "effective_precision": _effective_precision(active_prog),
            }
            last_execution[phase] = exec_info
            if phase == "forward":
                _LAST_TORCH_COMPILE_EXECUTION.clear()
            _LAST_TORCH_COMPILE_EXECUTION[phase] = dict(exec_info)
            return [
                torch.as_tensor(np.asarray(res.outputs[k]), device=dev)
                for k in req_out_names
            ]

        is_cuda_runner = runner.backend == "cuda"
        keepalive: list[typing.Any] = []
        in_ptrs: dict[str, tuple[int, int, bool]] = {}
        runtime_shapes: dict[str, tuple[int, ...]] = {}
        for nm, arg in zip(feed_names, feed_tensors, strict=True):
            if nm not in runner.manifest["dynamic_inputs"]:
                continue
            _, exp_dtype = runner.input_specs[nm]
            torch_dt = {
                "float32": torch.float32,
                "float64": torch.float64,
                "int64": torch.int64,
                "bool": torch.bool,
            }[exp_dtype]
            if isinstance(arg, torch.Tensor):
                t = arg.detach()
                runtime_shapes[nm] = tuple(int(d) for d in t.shape)
                if is_cuda_runner and t.is_cuda:
                    if t.dtype != torch_dt:
                        t = t.to(dtype=torch_dt)
                    t = t.contiguous()
                    keepalive.append(t)
                    in_ptrs[nm] = (
                        int(t.data_ptr()),
                        int(t.numel() * t.element_size()),
                        True,
                    )
                else:
                    t = t.to(device="cpu", dtype=torch_dt).contiguous()
                    keepalive.append(t)
                    in_ptrs[nm] = (
                        int(t.data_ptr()),
                        int(t.numel() * t.element_size()),
                        False,
                    )
            else:
                arr = np.ascontiguousarray(arg, dtype=np.dtype(exp_dtype))
                runtime_shapes[nm] = tuple(int(d) for d in arr.shape)
                keepalive.append(arr)
                in_ptrs[nm] = (int(arr.ctypes.data), int(arr.nbytes), False)

        sym_vals = (
            runner.infer_sym_extents(runtime_shapes, sym_overrides)
            if runner.symbol_order
            else ()
        )
        out_tensors: list[typing.Any] = []
        out_ptrs: dict[str, tuple[int, int, bool]] = {}
        out_dev = (
            dev
            if (is_cuda_runner and dev is not None and dev.type == "cuda")
            else torch.device("cpu")
        )
        for k in req_out_names:
            _, exp_dtype = runner.output_specs[k]
            shp = runner.output_shape(k, sym_vals)
            torch_dt = {
                "float32": torch.float32,
                "float64": torch.float64,
                "int64": torch.int64,
                "bool": torch.bool,
            }[exp_dtype]
            t = torch.empty(shp, dtype=torch_dt, device=out_dev)
            out_tensors.append(t)
            out_ptrs[k] = (
                int(t.data_ptr()),
                int(t.numel() * t.element_size()),
                bool(t.is_cuda),
            )

        stream = 0
        all_device_inputs = (
            is_cuda_runner
            and out_dev.type == "cuda"
            and all(is_dev for _, _, is_dev in in_ptrs.values())
        )
        if is_cuda_runner and out_dev.type == "cuda":
            stream = int(torch.cuda.current_stream(out_dev).cuda_stream)
        # Keep execution asynchronous on PyTorch's active CUDA stream when every
        # input and output lives on device (PyTorch's stream-ordered allocator
        # preserves live buffers until queued ops finish). Synchronize only when
        # staging from host buffers so temporary host memory stays valid.
        runner.run_raw_ptrs(
            in_ptrs,
            out_ptrs,
            sym_extents=sym_vals,
            stream=stream,
            sync=not all_device_inputs,
            shared_workspace=(
                (shared_workspace.set_device(out_dev) or shared_workspace)
                if shared_workspace is not None
                and is_cuda_runner
                and out_dev.type == "cuda"
                else None
            ),
        )
        exec_info = {
            "selected_backend": f"native_{runner.backend}",
            "fallback_reason": None,
            "effective_precision": _effective_precision(program_ref),
        }
        last_execution[phase] = exec_info
        if phase == "forward":
            _LAST_TORCH_COMPILE_EXECUTION.clear()
        _LAST_TORCH_COMPILE_EXECUTION[phase] = dict(exec_info)
        if dev is not None and out_dev != dev:
            out_tensors = [t.to(device=dev) for t in out_tensors]
        return out_tensors

    def _get_bwd_plan(
        dev_kind: str,
        diff_indices: tuple[int, ...],
        active_out_indices: tuple[int, ...],
    ) -> tuple[
        Program,
        CompiledDynamicProgram | None,
        tuple[str, ...],
        tuple[str, ...],
        dict[str, dict[int, str | tuple[str, int]]],
    ]:
        key = (dev_kind, diff_indices, active_out_indices)
        if key in bwd_cache:
            return bwd_cache[key]
        diff_names = tuple(input_names[i] for i in diff_indices)
        seed_out_names = tuple(out_names[i] for i in active_out_indices)
        diff_prog = enable_differentiable_inputs(opt_prog, set(diff_names))
        vjp_res = transpose_program(
            diff_prog,
            seed_out_names,
            inputs=diff_names,
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        bwd_prog = optimize(_prune_ad_zero_branches(vjp_res.program))
        seed_names = tuple(
            next(s for s, orig in vjp_res.input_map.items() if orig == o)
            for o in seed_out_names
        )
        grad_out_names = tuple(
            next(g for g, orig in vjp_res.output_map.items() if orig == nm)
            for nm in diff_names
        )
        # Propagate dynamic axes onto both primal inputs and seed inputs in bwd_prog.
        bwd_dyn_axes: dict[str, dict[int, str | tuple[str, int]]] = {}
        live_bwd_ins = {
            nd.attrs["name"]: nd for nd in bwd_prog.live_nodes if nd.op == "input"
        }
        for nm, ax_map in dyn_axes_map.items():
            if nm in live_bwd_ins:
                bwd_dyn_axes[nm] = dict(ax_map)
        # Also map any dynamic axes on seed inputs by matching prime extents from fwd outputs.
        if sym_order_t:
            fwd_runner_ref = fwd_cache.get(
                dev_kind
                if execution == "auto"
                else ("cuda" if execution == "native_cuda" else "cpu")
            )
            if fwd_runner_ref is not None:
                for seed_nm, orig_out_nm in zip(
                    seed_names, seed_out_names, strict=True
                ):
                    if seed_nm not in live_bwd_ins:
                        continue
                    out_meta = fwd_runner_ref.manifest["outputs"].get(orig_out_nm, {})
                    sym_shp = out_meta.get("sym_shape", ())
                    ax_m: dict[int, str | tuple[str, int]] = {}
                    for ax_i, entry in enumerate(sym_shp):
                        if isinstance(entry, str):
                            if "*" in entry:
                                fac_s, sym_s = entry.split("*", 1)
                                ax_m[ax_i] = (sym_s, int(fac_s))
                            else:
                                ax_m[ax_i] = entry
                    if ax_m:
                        bwd_dyn_axes[seed_nm] = ax_m

        bwd_runner: CompiledDynamicProgram | None = None
        bwd_fb: str | None = (
            "requested_interpreter" if execution == "interpreter" else None
        )
        if execution != "interpreter":
            chosen: typing.Literal["cpu", "cuda"] = (
                ("cuda" if dev_kind == "cuda" else "cpu")
                if execution == "auto"
                else ("cuda" if execution == "native_cuda" else "cpu")
            )
            try:
                bwd_runner = compile_and_load(
                    bwd_prog,
                    backend=chosen,
                    dynamic_axes=bwd_dyn_axes or None,
                    symbol_order=sym_order_t,
                    weight_feeds=weights,
                    index_target_symbols=idx_tgt_map or None,
                    target=target,
                    gemm_precision=gemm_precision,
                    cache_dir=cache_dir,
                )
                bwd_fb = None
            except Exception as exc:
                if execution != "auto":
                    raise
                bwd_runner = None
                bwd_fb = f"{type(exc).__name__}: {exc}"
        bwd_fallback_reason[key] = bwd_fb
        entry = (bwd_prog, bwd_runner, seed_names, grad_out_names, bwd_dyn_axes)
        bwd_cache[key] = entry
        return entry

    def _split_runtime_args(
        runtime_args: tuple[typing.Any, ...],
    ) -> tuple[tuple[typing.Any, ...], dict[str, int]]:
        if not s_positions and len(t_positions) == len(runtime_args):
            return runtime_args, {}
        tensor_vals = tuple(runtime_args[i] for i in t_positions)
        sym_ovr = {
            sym: int(runtime_args[pos])
            for pos, sym in s_positions.items()
            if sym in sym_order_t
        }
        return tensor_vals, sym_ovr

    class _TensorIRAutogradFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: typing.Any, *runtime_args: typing.Any) -> typing.Any:
            tensor_vals, sym_ovr = _split_runtime_args(runtime_args)
            dev = next(
                (a.device for a in tensor_vals if isinstance(a, torch.Tensor)),
                torch.device("cpu"),
            )
            dev_kind = "cuda" if dev.type == "cuda" else "cpu"
            runner = _get_fwd_runner(dev_kind)
            chosen_key = (
                dev_kind
                if execution == "auto"
                else ("cuda" if execution == "native_cuda" else "cpu")
            )
            outs = _run_compiled(
                runner,
                opt_prog,
                input_names,
                tensor_vals,
                out_names,
                dev,
                sym_overrides=sym_ovr or None,
                phase="forward",
                fallback_reason=fwd_fallback_reason.get(chosen_key),
                orig_runtime_args=runtime_args,
            )
            ctx.dev = dev
            ctx.dev_kind = dev_kind
            ctx.sym_ovr = sym_ovr
            live_opt_ins = {
                nd.attrs["name"] for nd in opt_prog.nodes if nd.op == "input"
            }
            ctx.diff_indices = tuple(
                i
                for i, a in enumerate(tensor_vals)
                if isinstance(a, torch.Tensor)
                and a.requires_grad
                and input_names[i] in live_opt_ins
            )
            ctx.n_tensor_args = len(tensor_vals)
            ctx.n_orig_args = len(runtime_args)
            ctx.save_for_backward(
                *(a for a in tensor_vals if isinstance(a, torch.Tensor))
            )
            ctx.inner_tensor_positions = tuple(
                i for i, a in enumerate(tensor_vals) if isinstance(a, torch.Tensor)
            )
            ctx.inner_non_tensor_args = {
                i: a
                for i, a in enumerate(tensor_vals)
                if not isinstance(a, torch.Tensor)
            }
            return tuple(outs)

        @staticmethod
        def backward(
            ctx: typing.Any, *grad_outputs: typing.Any
        ) -> tuple[typing.Any, ...]:
            diff_indices: tuple[int, ...] = ctx.diff_indices
            if not diff_indices:
                return tuple(None for _ in range(ctx.n_orig_args))
            active_out_indices = tuple(
                i for i, g in enumerate(grad_outputs) if g is not None
            )
            if not active_out_indices:
                return tuple(None for _ in range(ctx.n_orig_args))

            try:
                bwd_prog, bwd_runner, seed_names, grad_out_names, bwd_dyn_axes = (
                    _get_bwd_plan(ctx.dev_kind, diff_indices, active_out_indices)
                )
            except Exception as exc:
                raise RuntimeError(
                    f"generative_compiler backward derivation failed: {exc}"
                ) from exc

            saved = ctx.saved_tensors
            reconstructed: list[typing.Any] = [None] * ctx.n_tensor_args
            for pos, t in zip(ctx.inner_tensor_positions, saved, strict=True):
                reconstructed[pos] = t
            for pos, v in ctx.inner_non_tensor_args.items():
                reconstructed[pos] = v

            bwd_feed_names = (*input_names, *seed_names)
            bwd_feed_vals = (
                *reconstructed,
                *(grad_outputs[i] for i in active_out_indices),
            )

            # Issue #32: when create_graph=True, PyTorch enables grad inside backward().
            # Recurse through a compiled differentiable TensorIR callable for bwd_prog so
            # both primal inputs and upstream cotangents keep full higher-order autograd!
            if torch.is_grad_enabled() and any(
                isinstance(v, torch.Tensor) and v.requires_grad for v in bwd_feed_vals
            ):
                bwd_key = (ctx.dev_kind, diff_indices, active_out_indices)
                bwd_callable = bwd_diff_callable_cache.get(bwd_key)
                if bwd_callable is None:
                    bwd_callable = _build_native_torch_callable(
                        bwd_prog,
                        weights,
                        bwd_feed_names,
                        grad_out_names,
                        returns_tuple=True,
                        execution=execution,
                        enable_autograd=True,
                        target=target,
                        gemm_precision=gemm_precision,
                        cache_dir=cache_dir,
                        dynamic_axes=bwd_dyn_axes or None,
                        symbol_order=sym_order_t,
                        index_target_symbols=idx_tgt_map or None,
                    )
                    bwd_diff_callable_cache[bwd_key] = bwd_callable
                try:
                    grads = list(bwd_callable(*bwd_feed_vals))
                except Exception as exc:
                    raise RuntimeError(
                        "generative_compiler higher-order backward (create_graph=True) "
                        f"failed: {exc}"
                    ) from exc
                bwd_exec = getattr(
                    bwd_callable, "_generative_compiler_last_execution", {}
                )
                if "forward" in bwd_exec:
                    last_execution["backward"] = dict(bwd_exec["forward"])
                    _LAST_TORCH_COMPILE_EXECUTION["backward"] = dict(
                        bwd_exec["forward"]
                    )
            else:
                bwd_key = (ctx.dev_kind, diff_indices, active_out_indices)
                grads = _run_compiled(
                    bwd_runner,
                    bwd_prog,
                    bwd_feed_names,
                    bwd_feed_vals,
                    grad_out_names,
                    ctx.dev,
                    sym_overrides=ctx.sym_ovr or None,
                    phase="backward",
                    fallback_reason=bwd_fallback_reason.get(bwd_key),
                )

            out_grads_orig: list[typing.Any] = [None] * ctx.n_orig_args
            for idx, raw_g in zip(diff_indices, grads, strict=True):
                orig = reconstructed[idx]
                g = (
                    raw_g.to(dtype=orig.dtype)
                    if isinstance(orig, torch.Tensor) and raw_g.dtype != orig.dtype
                    else raw_g
                )
                out_grads_orig[t_positions[idx]] = g
            return tuple(out_grads_orig)

    def _compiled(*runtime_args: typing.Any) -> typing.Any:
        if len(runtime_args) != n_expected_args:
            raise ValueError(
                f"Expected {n_expected_args} arguments, got {len(runtime_args)}"
            )
        tensor_vals, sym_ovr = _split_runtime_args(runtime_args)
        needs_grad = (
            enable_autograd
            and torch.is_grad_enabled()
            and any(
                isinstance(a, torch.Tensor) and a.requires_grad for a in tensor_vals
            )
        )
        if needs_grad:
            outs = list(_TensorIRAutogradFn.apply(*runtime_args))
        else:
            dev = next(
                (a.device for a in tensor_vals if isinstance(a, torch.Tensor)),
                torch.device("cpu"),
            )
            dev_kind = "cuda" if dev.type == "cuda" else "cpu"
            runner = _get_fwd_runner(dev_kind)
            chosen_key = (
                dev_kind
                if execution == "auto"
                else ("cuda" if execution == "native_cuda" else "cpu")
            )
            outs = _run_compiled(
                runner,
                opt_prog,
                input_names,
                tensor_vals,
                out_names,
                dev,
                sym_overrides=sym_ovr or None,
                phase="forward",
                fallback_reason=fwd_fallback_reason.get(chosen_key),
                orig_runtime_args=runtime_args,
            )
        if returns_tuple:
            return tuple(outs)
        return outs[0] if len(outs) == 1 else tuple(outs)

    _compiled_any = typing.cast("typing.Any", _compiled)
    _compiled_any._generative_compiler_program = opt_prog
    _compiled_any._generative_compiler_fwd_cache = fwd_cache
    _compiled_any._generative_compiler_last_execution = last_execution
    return _compiled


def make_torch_compile_backend(
    *,
    default_float_dtype: str = "float32",
    execution: str = "auto",
    enable_autograd: bool = True,
    target: str = "sm_80",
    gemm_precision: str = "fp32",
    cache_dir: str | None = None,
    allow_external_ops: bool = True,
    min_cluster_ops: int = 3,
) -> typing.Callable[[typing.Any, list[typing.Any]], typing.Callable[..., typing.Any]]:
    """Return a ``torch.compile(model, backend=...)`` callable backed by TensorIR.

    Parameters
    ----------
    default_float_dtype:
        Default floating dtype (``"float32"`` or ``"float64"``) used when FX
        tensors do not carry an explicit floating dtype.
    execution:
        Execution engine for compiled graphs:

        - ``"auto"`` (default): compile & cache native CUDA (for CUDA inputs) or
          native C++17 CPU (for CPU inputs), falling back cleanly to the
          reference interpreter if an operator or toolchain is unavailable.
        - ``"native_cpu"``: require native C++17 compiled execution.
        - ``"native_cuda"``: require native CUDA compiled execution.
        - ``"interpreter"``: execute via the NumPy reference interpreter.

    enable_autograd:
        When ``True`` (default), inputs with ``requires_grad=True`` run through
        a ``torch.autograd.Function`` bridge backed by compiled reverse-mode
        TensorIR VJP programs (supporting ``create_graph=True`` higher-order AD).
    """
    if execution not in ("auto", "native_cpu", "native_cuda", "interpreter"):
        raise ValueError(
            "execution must be one of 'auto', 'native_cpu', 'native_cuda', "
            f"'interpreter'; got {execution!r}"
        )

    def _backend(
        gm: typing.Any, example_inputs: list[typing.Any]
    ) -> typing.Callable[..., typing.Any]:
        torch = _require_torch()

        if allow_external_ops:
            from .hybrid import (
                compile_fx_hybrid,
                has_custom_op_nodes,
                has_external_ops,
                is_core_aten_graph,
            )

            if is_core_aten_graph(gm) and has_external_ops(gm):
                return compile_fx_hybrid(
                    gm,
                    example_inputs,
                    default_float_dtype=default_float_dtype,
                    execution=execution,
                    enable_autograd=enable_autograd,
                    target=target,
                    gemm_precision=gemm_precision,
                    cache_dir=cache_dir,
                    min_cluster_ops=min_cluster_ops,
                )
            if has_custom_op_nodes(gm):
                from torch.fx.experimental.proxy_tensor import make_fx

                aten_gm = make_fx(
                    gm, tracing_mode="symbolic", _allow_non_fake_inputs=True
                )(*example_inputs)
                return compile_fx_hybrid(
                    aten_gm,
                    example_inputs,
                    default_float_dtype=default_float_dtype,
                    execution=execution,
                    enable_autograd=enable_autograd,
                    target=target,
                    gemm_precision=gemm_precision,
                    cache_dir=cache_dir,
                    min_cluster_ops=min_cluster_ops,
                )

        # Issue #31: Separate scalar SymInt/int shape inputs from tensor buffers while
        # preserving original argument order, and map symbolic tensor dimensions onto
        # distinct prime trace extents + TensorIR dynamic_axes!
        sym_arg_positions: dict[int, str] = {}
        tensor_positions: list[int] = []
        raw_tensor_examples: list[typing.Any] = []
        seen_symbols: list[str] = []
        static_dims: set[int] = set()
        tensor_sym_dims: list[dict[int, tuple[str, int]]] = []

        # Inspect FX placeholder FakeTensor metadata (`node.meta["val"].shape`) when available,
        # because TorchDynamo passes concrete shapes on `example_inputs` while placing the
        # true `torch.SymInt` dimensions on the placeholder `FakeTensor`s!
        placeholders = (
            [nd for nd in gm.graph.nodes if nd.op == "placeholder"]
            if hasattr(gm, "graph")
            else []
        )

        for pos, ex in enumerate(example_inputs):
            meta = (
                placeholders[pos].meta
                if pos < len(placeholders) and hasattr(placeholders[pos], "meta")
                else {}
            )
            meta_val = meta.get("example_value", meta.get("val"))
            if _is_scalar_shape_arg(ex, torch) or _is_scalar_shape_arg(meta_val, torch):
                src_sym = meta_val if _is_scalar_shape_arg(meta_val, torch) else ex
                parsed = _parse_symint_dim(src_sym, torch)
                if parsed is not None:
                    sym_name, fac = parsed
                    if fac != 1:
                        raise NotImplementedError(
                            f"Scaled scalar SymInt argument {src_sym!r} is not supported"
                        )
                    sym_arg_positions[pos] = sym_name
                    if sym_name not in seen_symbols:
                        seen_symbols.append(sym_name)
                else:
                    sym_name = f"const_arg_{pos}"
                    sym_arg_positions[pos] = sym_name
            elif isinstance(ex, torch.Tensor):
                tensor_positions.append(pos)
                raw_tensor_examples.append(ex)
                shp_src = (
                    meta_val.shape
                    if isinstance(meta_val, torch.Tensor)
                    and len(meta_val.shape) == len(ex.shape)
                    else ex.shape
                )
                ax_map: dict[int, tuple[str, int]] = {}
                for ax, dim in enumerate(shp_src):
                    parsed = _parse_symint_dim(dim, torch)
                    if parsed is None:
                        static_dims.add(int(dim))
                    else:
                        sym_name, fac = parsed
                        ax_map[ax] = (sym_name, fac)
                        if sym_name not in seen_symbols:
                            seen_symbols.append(sym_name)
                tensor_sym_dims.append(ax_map)
            else:
                raise NotImplementedError(
                    f"Unsupported example input type {type(ex).__name__} at position {pos} "
                    "in generative_compiler torch.compile backend"
                )

        input_names = tuple(f"in_{i}" for i in range(len(tensor_positions)))
        used_tensor_syms = {
            sname for ax_map in tensor_sym_dims for (sname, _fac) in ax_map.values()
        }
        symbol_order = tuple(s for s in seen_symbols if s in used_tensor_syms)

        if not symbol_order and not sym_arg_positions:
            prog, tr = lower_fx_to_tensor_ir(
                gm,
                tuple(raw_tensor_examples),
                input_names=input_names,
                default_float_dtype=default_float_dtype,
            )
            returns_tuple = "out_0" in prog.outputs
            out_names = (
                tuple(f"out_{i}" for i in range(len(prog.outputs)))
                if returns_tuple
                else tuple(prog.outputs.keys())
            )
            return _build_native_torch_callable(
                prog,
                dict(tr.weights),
                input_names,
                out_names,
                returns_tuple=returns_tuple,
                execution=execution,
                enable_autograd=enable_autograd,
                target=target,
                gemm_precision=gemm_precision,
                cache_dir=cache_dir,
            )

        # When a single tensor carries >= 2 distinct symbolic dimensions (e.g. Conv2d
        # input `(B, C, H, W)` with symbolic B, H, W), linear dynamic resident lowering
        # cannot represent non-linear `B * H * W` products in a single bundle. Dispatch
        # soundly by caching a compiled native callable per concrete runtime shape signature.
        has_multi_sym_tensor = any(len(ax_map) > 1 for ax_map in tensor_sym_dims)
        if has_multi_sym_tensor:
            total_args_ms = len(example_inputs)
            specialized_cache: dict[
                tuple[typing.Any, ...], typing.Callable[..., typing.Any]
            ] = {}

            def _multi_sym_dispatch(*rt_args: typing.Any) -> typing.Any:
                shape_key = tuple(
                    (tuple(int(d) for d in a.shape), str(a.dtype), a.device.type)
                    if isinstance(a, torch.Tensor)
                    else ("scalar", int(a))
                    for a in rt_args
                )
                fn_spec = specialized_cache.get(shape_key)
                if fn_spec is None:
                    rt_scalars = {pos: int(rt_args[pos]) for pos in sym_arg_positions}
                    rt_tensors = tuple(
                        torch.zeros(
                            tuple(int(d) for d in rt_args[pos].shape),
                            dtype=rt_args[pos].dtype,
                            device="cpu",
                        )
                        for pos in tensor_positions
                    )

                    def _rt_wrapped(*t_args: typing.Any) -> typing.Any:
                        full: list[typing.Any] = [None] * total_args_ms
                        for pos, val in rt_scalars.items():
                            full[pos] = val
                        for pos, tv in zip(tensor_positions, t_args, strict=True):
                            full[pos] = tv
                        return gm(*full)

                    p_spec, tr_spec = lower_fx_to_tensor_ir(
                        _rt_wrapped,
                        rt_tensors,
                        input_names=input_names,
                        default_float_dtype=default_float_dtype,
                    )
                    ret_tup = "out_0" in p_spec.outputs
                    o_names = (
                        tuple(f"out_{i}" for i in range(len(p_spec.outputs)))
                        if ret_tup
                        else tuple(p_spec.outputs.keys())
                    )
                    fn_spec = _build_native_torch_callable(
                        p_spec,
                        dict(tr_spec.weights),
                        input_names,
                        o_names,
                        returns_tuple=ret_tup,
                        execution=execution,
                        enable_autograd=enable_autograd,
                        target=target,
                        gemm_precision=gemm_precision,
                        cache_dir=cache_dir,
                    )
                    specialized_cache[shape_key] = fn_spec
                t_vals = tuple(rt_args[pos] for pos in tensor_positions)
                return fn_spec(*t_vals)

            return _multi_sym_dispatch

        # Assign a distinct prime concrete trace extent to each symbolic dimension.
        primes = _pick_distinct_primes(len(symbol_order), static_dims)
        sym_to_prime = dict(zip(symbol_order, primes, strict=True))
        prime_to_sym = {p: s for s, p in sym_to_prime.items()}

        dynamic_axes: dict[str, dict[int, str | tuple[str, int]]] = {}
        concrete_tensor_examples: list[typing.Any] = []
        for t_idx, (ex, ax_map) in enumerate(
            zip(raw_tensor_examples, tensor_sym_dims, strict=True)
        ):
            t_name = input_names[t_idx]
            concrete_shape: list[int] = []
            for ax, dim in enumerate(ex.shape):
                if ax in ax_map:
                    sname, fac = ax_map[ax]
                    concrete_shape.append(sym_to_prime[sname] * fac)
                else:
                    concrete_shape.append(int(dim))
            if ax_map:
                dynamic_axes[t_name] = {
                    ax: (sname if fac == 1 else (sname, fac))
                    for ax, (sname, fac) in ax_map.items()
                }
            # Construct concrete CPU trace tensors with valid zero values (valid indices for int64!).
            concrete_tensor_examples.append(
                torch.zeros(tuple(concrete_shape), dtype=ex.dtype, device="cpu")
            )

        const_scalar_vals = {
            pos: (
                sym_to_prime[sname]
                if sname in sym_to_prime
                else int(example_inputs[pos])
            )
            for pos, sname in sym_arg_positions.items()
        }
        total_args = len(example_inputs)

        def _wrapped_gm(*t_args: typing.Any) -> typing.Any:
            full_args: list[typing.Any] = [None] * total_args
            for pos, val in const_scalar_vals.items():
                full_args[pos] = val
            for pos, t_val in zip(tensor_positions, t_args, strict=True):
                full_args[pos] = t_val
            return gm(*full_args)

        prog, tr = lower_fx_to_tensor_ir(
            _wrapped_gm,
            tuple(concrete_tensor_examples),
            input_names=input_names,
            default_float_dtype=default_float_dtype,
        )
        index_target_symbols = _infer_index_target_symbols(
            prog, dynamic_axes, prime_to_sym
        )

        def _relower_for_interpreter(
            rt_args: tuple[typing.Any, ...],
        ) -> tuple[Program, dict[str, np.ndarray]]:
            rt_scalars = {pos: int(rt_args[pos]) for pos in sym_arg_positions}
            rt_tensors = tuple(
                torch.zeros(
                    tuple(int(d) for d in rt_args[pos].shape),
                    dtype=rt_args[pos].dtype,
                    device="cpu",
                )
                for pos in tensor_positions
            )

            def _rt_wrapped(*t_args: typing.Any) -> typing.Any:
                full: list[typing.Any] = [None] * total_args
                for pos, val in rt_scalars.items():
                    full[pos] = val
                for pos, t_val in zip(tensor_positions, t_args, strict=True):
                    full[pos] = t_val
                return gm(*full)

            p_rt, tr_rt = lower_fx_to_tensor_ir(
                _rt_wrapped,
                rt_tensors,
                input_names=input_names,
                default_float_dtype=default_float_dtype,
            )
            return optimize(p_rt), dict(tr_rt.weights)

        returns_tuple = "out_0" in prog.outputs
        out_names = (
            tuple(f"out_{i}" for i in range(len(prog.outputs)))
            if returns_tuple
            else tuple(prog.outputs.keys())
        )
        return _build_native_torch_callable(
            prog,
            dict(tr.weights),
            input_names,
            out_names,
            returns_tuple=returns_tuple,
            execution=execution,
            enable_autograd=enable_autograd,
            target=target,
            gemm_precision=gemm_precision,
            cache_dir=cache_dir,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            tensor_positions=tuple(tensor_positions),
            sym_arg_positions={
                pos: sname
                for pos, sname in sym_arg_positions.items()
                if sname in sym_to_prime
            },
            total_orig_args=total_args,
            interpreter_relower_fn=_relower_for_interpreter,
        )

    return _backend


_SUPPORTED_TORCH_COMPILE_OPTIONS = frozenset(
    {
        "default_float_dtype",
        "execution",
        "enable_autograd",
        "target",
        "gemm_precision",
        "cache_dir",
        "allow_external_ops",
        "min_cluster_ops",
    }
)


def torch_compile_backend(
    gm: typing.Any,
    example_inputs: list[typing.Any],
    *,
    options: dict[str, typing.Any] | None = None,
    mode: str | None = None,
) -> typing.Callable[..., typing.Any]:
    """Entry-point ``torch.compile`` backend registered under ``torch_dynamo_backends``.

    Allows callers to write ``torch.compile(model, backend="generative_compiler")``
    without manually importing :func:`make_torch_compile_backend`. Optional backend
    settings may be passed via ``options=``, including:

    - ``default_float_dtype``: ``"float32"`` or ``"float64"``
    - ``execution``: ``"auto"`` (default), ``"native_cpu"``, ``"native_cuda"``,
      or ``"interpreter"``
    - ``enable_autograd``: ``True`` (default) or ``False``
    - ``target``: CUDA architecture target (default ``"sm_80"``)
    - ``cache_dir``: optional directory for compiled native shared libraries
    """
    if mode is not None and mode != "default":
        raise ValueError(
            f"Unsupported torch.compile mode for generative_compiler: {mode!r} "
            "(expected None or 'default')"
        )
    default_float_dtype = "float32"
    execution = "auto"
    enable_autograd = True
    target = "sm_80"
    gemm_precision = "fp32"
    cache_dir: str | None = None
    allow_external_ops = True
    min_cluster_ops = 3
    if options is not None:
        unknown = sorted(set(options) - _SUPPORTED_TORCH_COMPILE_OPTIONS)
        if unknown:
            raise ValueError(
                f"Unsupported generative_compiler torch.compile option(s): {unknown}; "
                f"supported options: {sorted(_SUPPORTED_TORCH_COMPILE_OPTIONS)}"
            )
        if "default_float_dtype" in options:
            default_float_dtype = str(options["default_float_dtype"])
            if default_float_dtype not in ("float32", "float64"):
                raise ValueError(
                    "default_float_dtype must be 'float32' or 'float64', "
                    f"got {default_float_dtype!r}"
                )
        if "execution" in options:
            execution = str(options["execution"])
        if "enable_autograd" in options:
            enable_autograd = bool(options["enable_autograd"])
        if "target" in options:
            target = str(options["target"])
        if "gemm_precision" in options:
            gemm_precision = str(options["gemm_precision"])
        if "cache_dir" in options and options["cache_dir"] is not None:
            cache_dir = str(options["cache_dir"])
        if "allow_external_ops" in options:
            allow_external_ops = bool(options["allow_external_ops"])
        if "min_cluster_ops" in options:
            min_cluster_ops = int(options["min_cluster_ops"])
    return make_torch_compile_backend(
        default_float_dtype=default_float_dtype,
        execution=execution,
        enable_autograd=enable_autograd,
        target=target,
        gemm_precision=gemm_precision,
        cache_dir=cache_dir,
        allow_external_ops=allow_external_ops,
        min_cluster_ops=min_cluster_ops,
    )(gm, example_inputs)
