"""Zero-PyTorch Core ATen ``ExportedProgram`` (``.pt2`` / ``.pte``) -> TensorIR lowerer.

Translates serialized ``torch.export.save`` ATen FX graphs directly into
symbolic dynamic-shape TensorIR via :class:`ArrayApiTracer` — with zero
runtime dependency on ``torch`` — enabling exact symbolic AD forces/virials
and native CPU / CUDA / WASM / WebGPU AOT code generation.
"""

from __future__ import annotations

import math
import re
import typing

import numpy as np

from ..array_api import namespace as array_ns
from ..array_api import standard_2025 as array_std
from ..array_api.array import SymbolicArray
from ..mlip._symbolic_int import _IntExprMixin
from ..mlip.array_api_trace import ArrayApiTracer, TracedMlipProgram
from ..mlip.export_common import (
    finalize_edge_mlip_program,
    init_edge_mlip_tracer,
    pick_distinct_prime,
    validate_edge_mlip_config,
)
from .archive import (
    Pt2Archive,
    Pt2Node,
    load_pt2_archive,
    pt2_scalar_type_to_ir_str,
)

if typing.TYPE_CHECKING:
    from pathlib import Path

    from typing_extensions import Self

    from ..mlip.spec import MlipModelSpec

CustomOpHandler = typing.Callable[
    ["Pt2Lowerer", Pt2Node, list[typing.Any], dict[str, typing.Any]],
    typing.Any,
]

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)

# Normalized base op names (e.g. ``torch.ops.aten.add.Tensor`` -> ``aten.add``).
SUPPORTED_ATEN_OPS: frozenset[str] = frozenset(
    {
        # Binary arithmetic & bitwise / logical
        "aten.add",
        "aten.sub",
        "aten.rsub",
        "aten.mul",
        "aten.div",
        "aten.true_divide",
        "aten.floor_divide",
        "aten.fmod",
        "aten.remainder",
        "aten.pow",
        "aten.maximum",
        "aten.minimum",
        "aten.atan2",
        "aten.hypot",
        "aten.logaddexp",
        "aten.bitwise_and",
        "aten.bitwise_or",
        "aten.bitwise_xor",
        "aten.__and__",
        "aten.__or__",
        "aten.__xor__",
        "aten.logical_and",
        "aten.logical_or",
        "aten.logical_xor",
        # Comparisons
        "aten.eq",
        "aten.ne",
        "aten.lt",
        "aten.le",
        "aten.gt",
        "aten.ge",
        # Unary & activations
        "aten.neg",
        "aten.abs",
        "aten.sign",
        "aten.exp",
        "aten.expm1",
        "aten.exp2",
        "aten.log",
        "aten.log1p",
        "aten.log2",
        "aten.log10",
        "aten.sqrt",
        "aten.rsqrt",
        "aten.reciprocal",
        "aten.sin",
        "aten.cos",
        "aten.tan",
        "aten.asin",
        "aten.acos",
        "aten.atan",
        "aten.sinh",
        "aten.cosh",
        "aten.tanh",
        "aten.asinh",
        "aten.acosh",
        "aten.atanh",
        "aten.erf",
        "aten.erfc",
        "aten.floor",
        "aten.ceil",
        "aten.round",
        "aten.trunc",
        "aten.isnan",
        "aten.isinf",
        "aten.isfinite",
        "aten.logical_not",
        "aten.bitwise_not",
        "aten.relu",
        "aten.leaky_relu",
        "aten.elu",
        "aten.gelu",
        "aten.silu",
        "aten.sigmoid",
        "aten.softplus",
        "aten.hardtanh",
        "aten.hardsigmoid",
        "aten.hardswish",
        "aten.clamp",
        "aten.clamp_min",
        "aten.clamp_max",
        "aten.where",
        # Linear algebra
        "aten.mm",
        "aten.bmm",
        "aten.matmul",
        "aten.addmm",
        "aten.linear",
        "aten.mv",
        "aten.dot",
        "aten.outer",
        "aten.einsum",
        # Reductions & normalization
        "aten.sum",
        "aten.mean",
        "aten.prod",
        "aten.amax",
        "aten.amin",
        "aten.max",
        "aten.min",
        "aten.any",
        "aten.all",
        "aten.var",
        "aten.std",
        "aten.softmax",
        "aten._softmax",
        "aten.log_softmax",
        "aten._log_softmax",
        "aten.layer_norm",
        "aten.native_layer_norm",
        "aten.rms_norm",
        # Shape, view, slice, concat
        "aten.view",
        "aten._unsafe_view",
        "aten.reshape",
        "aten.squeeze",
        "aten.unsqueeze",
        "aten.permute",
        "aten.transpose",
        "aten.t",
        "aten.expand",
        "aten.repeat",
        "aten.contiguous",
        "aten.clone",
        "aten.alias",
        "aten.detach",
        "aten.copy",
        "aten.copy_",
        "aten.slice",
        "aten.select",
        "aten.narrow",
        "aten.split",
        "aten.split_with_sizes",
        "aten.chunk",
        "aten.unbind",
        "aten.cat",
        "aten.stack",
        "aten.constant_pad_nd",
        "aten.pad",
        "aten.flip",
        # Indexing & scatter
        "aten.index",
        "aten.index_select",
        "aten.gather",
        "aten.embedding",
        "aten.index_add",
        "aten.scatter_add",
        "aten.index_put",
        "aten._index_put_impl",
        "aten.masked_fill",
        # Creation & casting
        "aten.zeros",
        "aten.ones",
        "aten.full",
        "aten.empty",
        "aten.zeros_like",
        "aten.ones_like",
        "aten.full_like",
        "aten.empty_like",
        "aten.new_zeros",
        "aten.new_ones",
        "aten.new_full",
        "aten.new_empty",
        "aten.arange",
        "aten.linspace",
        "aten.eye",
        "aten.scalar_tensor",
        "aten.lift_fresh_copy",
        "aten._to_copy",
        "aten.to",
        "aten.type_as",
        # Shape / symbolic scalar helpers & no-op assertions
        "aten.sym_size",
        "aten.sym_numel",
        "aten.sym_stride",
        "aten._assert_scalar",
        "aten._assert_tensor_metadata",
        "aten.sym_constrain_range",
        "aten.sym_constrain_range_for_size",
        "operator.add",
        "operator.sub",
        "operator.mul",
        "operator.floordiv",
        "operator.truediv",
        "operator.mod",
        "operator.eq",
        "operator.ne",
        "operator.lt",
        "operator.le",
        "operator.gt",
        "operator.ge",
        "operator.neg",
        "operator.getitem",
    }
)


class _SymIntDim(int):
    """Concrete trace-time extent carrying optional symbolic dynamic-axis provenance.

    Subclassing ``int`` allows seamless interop with Python shape math while
    letting ``_anchor_shape`` and ``aten.expand`` distinguish a true dynamic
    axis (originating from ``aten.sym_size`` on a symbolic tensor) from an
    incidental static dimension that happens to share the same integer extent.
    """

    anchor: SymbolicArray | None

    def __new__(cls, value: int, *, anchor: SymbolicArray | None = None) -> Self:
        obj = super().__new__(cls, int(value))
        obj.anchor = anchor
        return obj


def normalize_aten_target(target: str) -> str:
    """Normalize a serialized PT2 node target to a canonical op key.

    Examples
    --------
    - ``"torch.ops.aten.add.Tensor"`` -> ``"aten.add"``
    - ``"torch.ops.aten.sum.dim_IntList"`` -> ``"aten.sum"``
    - ``"_operator.mul"`` -> ``"operator.mul"``
    - ``"torch.ops.prims.convert_element_type.default"`` -> ``"prims.convert_element_type"``
    """
    t = target.strip()
    if t.startswith("_operator."):
        return "operator." + t[len("_operator.") :]
    if t.startswith("torch.ops."):
        rest = t[len("torch.ops.") :]
        parts = rest.split(".")
        if len(parts) >= 2:
            return f"{parts[0]}.{parts[1]}"
        return rest
    return t


def inspect_unsupported_ops(
    source: str | Path | Pt2Archive,
    *,
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
) -> list[str]:
    """Return sorted list of ATen/custom ops in ``source`` not supported by :class:`Pt2Lowerer`."""
    archive = load_pt2_archive(source)
    custom = custom_op_handlers or {}
    unsupported: set[str] = set()
    for node in archive.graph.nodes:
        norm = normalize_aten_target(node.target)
        if node.target in custom or norm in custom:
            continue
        if norm in SUPPORTED_ATEN_OPS or norm == "prims.convert_element_type":
            continue
        unsupported.add(node.target)
    return sorted(unsupported)


def _is_sym(x: typing.Any) -> bool:
    return isinstance(x, (SymbolicArray, _IntExprMixin))


def _normalize_axis(ax: int, ndim: int) -> int:
    return ax + ndim if ax < 0 else ax


def _resolve_view_shape(
    in_shape: tuple[int, ...], target: typing.Sequence[int]
) -> tuple[int, ...]:
    total = math.prod(in_shape) if in_shape else 1
    out = [int(d) for d in target]
    neg_idx = [i for i, d in enumerate(out) if d == -1]
    if neg_idx:
        if len(neg_idx) != 1:
            raise ValueError(f"Only one -1 dimension allowed in view target {target}")
        known = math.prod(d for d in out if d != -1) if len(out) > 1 else 1
        out[neg_idx[0]] = total // known
    return tuple(out)


def _sanitize_ir_name(raw: str, used: set[str]) -> str:
    base = re.sub(r"[^0-9A-Za-z_]", "_", raw).strip("_") or "arg"
    if base[0].isdigit():
        base = f"in_{base}"
    cand = base
    suffix = 1
    while cand in used:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _ir_dtype_to_np(dt: str) -> np.dtype[typing.Any]:
    return np.dtype(
        {
            "float32": np.float32,
            "float64": np.float64,
            "int64": np.int64,
            "bool": np.bool_,
            "complex64": np.complex64,
            "complex128": np.complex128,
        }[dt]
    )


def _collect_referenced_names(archive: Pt2Archive) -> set[str]:
    """Return every tensor/sym name read by any node input or output_spec."""
    used: set[str] = set()
    for ospec in archive.graph.output_specs:
        if ospec.arg_name is not None:
            used.add(ospec.arg_name)
    for node in archive.graph.nodes:
        for inp in node.inputs:
            arg = inp.arg
            if "as_tensor" in arg:
                used.add(str(arg["as_tensor"]["name"]))
            elif "as_tensors" in arg:
                for t in arg["as_tensors"]:
                    used.add(str(t["name"]))
            elif "as_optional_tensors" in arg:
                for item in arg["as_optional_tensors"]:
                    if isinstance(item, dict) and "as_tensor" in item:
                        used.add(str(item["as_tensor"]["name"]))
            elif "as_optional_tensor" in arg:
                sub = arg["as_optional_tensor"]
                if isinstance(sub, dict) and "as_tensor" in sub:
                    used.add(str(sub["as_tensor"]["name"]))
    return used


class Pt2Lowerer:
    """Lower a zero-PyTorch :class:`Pt2Archive` graph directly into TensorIR."""

    def __init__(
        self,
        archive: Pt2Archive,
        tracer: ArrayApiTracer,
        *,
        default_float_dtype: str = "float32",
        float_dtype_override: str | None = None,
        custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
        sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
        allow_buffer_mutations: bool = False,
    ) -> None:
        self.archive = archive
        self.tr = tracer
        self.default_float_dtype = default_float_dtype
        self.float_dtype_override = float_dtype_override
        self.custom_op_handlers: dict[str, CustomOpHandler] = dict(
            custom_op_handlers or {}
        )
        self.sym_zero_anchors: tuple[SymbolicArray, ...] = tuple(sym_zero_anchors)
        self.allow_buffer_mutations = allow_buffer_mutations
        self.env: dict[str, typing.Any] = {}
        self._const_int_vals: dict[int, np.ndarray] = {}
        # Maps id(broadcasted_int_tensor) -> (base_1d_idx, base_axis_in_broadcast)
        # so aten.scatter_add / aten.gather only lower provably uniform 1D broadcasts.
        self._uniform_int_1d: dict[int, tuple[typing.Any, int]] = {}
        self._referenced_names: set[str] = _collect_referenced_names(archive)
        # Maps ExportedProgram symbolic dim names (e.g. "s0", "s1" from tensor_values)
        # to their exact registered 1D zero-anchor (zero IndexSpace/extent collisions).
        self._sym_name_to_anchor: dict[str, SymbolicArray] = {}

    def _effective_float_dtype(self, dt: str) -> str:
        if self.float_dtype_override is not None and dt in ("float32", "float64"):
            return self.float_dtype_override
        return dt

    def as_symbolic(self, x: typing.Any, *, dtype: str | None = None) -> typing.Any:
        tr = self.tr
        if isinstance(x, _IntExprMixin):
            if dtype is None or dtype == "int64":
                return x
            return self._cast_sym(x, dtype)
        if isinstance(x, SymbolicArray):
            if dtype is not None and str(x.dtype) != dtype:
                return self._cast_sym(x, dtype)
            return x
        if isinstance(x, np.ndarray):
            if dtype is not None:
                sym = tr.asarray(x, dtype=dtype)
                if dtype == "int64":
                    self._const_int_vals[id(sym)] = np.asarray(x, dtype=np.int64)
                return sym
            if x.dtype == np.bool_:
                dt = "bool"
            elif np.issubdtype(x.dtype, np.integer):
                dt = "int64"
            elif x.dtype == np.float64:
                dt = self._effective_float_dtype("float64")
            elif np.issubdtype(x.dtype, np.floating):
                dt = self._effective_float_dtype("float32")
            elif x.dtype == np.complex128:
                dt = "complex128"
            elif x.dtype == np.complex64:
                dt = "complex64"
            else:
                dt = self.default_float_dtype
            sym = tr.asarray(x, dtype=dt)
            if dt == "int64":
                self._const_int_vals[id(sym)] = np.asarray(x, dtype=np.int64)
            return sym
        if isinstance(x, (bool, np.bool_)):
            return tr.asarray(bool(x), dtype=dtype or "bool")
        if isinstance(x, (int, np.integer)):
            sym = tr.asarray(int(x), dtype=dtype or "int64")
            if (dtype or "int64") == "int64":
                self._const_int_vals[id(sym)] = np.asarray(int(x), dtype=np.int64)
            return sym
        if isinstance(x, (float, np.floating)):
            return tr.asarray(
                float(x),
                dtype=dtype or self._effective_float_dtype(self.default_float_dtype),
            )
        return tr.asarray(x, dtype=dtype or self.default_float_dtype)

    def _cast_sym(self, x: typing.Any, target_dt: str) -> typing.Any:
        tr = self.tr
        target_dt = self._effective_float_dtype(target_dt)
        if id(x) in self._const_int_vals:
            arr = self._const_int_vals[id(x)]
            if target_dt in ("float32", "float64"):
                np_dt = np.float64 if target_dt == "float64" else np.float32
                return tr.asarray(arr.astype(np_dt), dtype=target_dt)
            if target_dt == "bool":
                return tr.asarray(arr.astype(bool), dtype="bool")
            sym = tr.asarray(arr.astype(np.int64), dtype="int64")
            self._const_int_vals[id(sym)] = arr.astype(np.int64)
            return sym
        if isinstance(x, _IntExprMixin):
            if target_dt == "int64":
                return x
            return tr.astype(x, target_dt)
        if isinstance(x, SymbolicArray):
            x_dt = str(x.dtype)
            if x_dt == target_dt:
                return x
            if x_dt == "bool" and target_dt in ("float32", "float64"):
                return tr.where(
                    x,
                    tr.asarray(1.0, dtype=target_dt),
                    tr.asarray(0.0, dtype=target_dt),
                )
            # Delegate bool -> int64 to ArrayApiTracer.astype (_DeferredBoolAsInt)
            # instead of tr.where(..., 1, 0), which hits a scalar shortcut.
            return tr.astype(x, target_dt)
        return self.as_symbolic(x, dtype=target_dt)

    def _tensor_input_name(
        self, node: Pt2Node, param_name: str, pos_idx: int = 0
    ) -> str | None:
        """Return the PT2 graph tensor name for a node input argument, if any."""
        pos = 0
        for named in node.inputs:
            if (
                named.name == param_name or (named.kind != 2 and pos == pos_idx)
            ) and "as_tensor" in named.arg:
                return str(named.arg["as_tensor"]["name"])
            if named.kind != 2:
                pos += 1
        return None

    def _anchor_for_graph_tensor_dim(
        self, tensor_name: str | None, dim: int
    ) -> SymbolicArray | None:
        """Return the dynamic zero-anchor for ``tensor_name``'s axis ``dim`` from PT2 metadata."""
        if tensor_name is None:
            return None
        meta = self.archive.graph.tensor_values.get(tensor_name)
        if meta is None or dim < 0 or dim >= len(meta.sizes):
            return None
        sz = meta.sizes[dim]
        if isinstance(sz, str) and sz in self._sym_name_to_anchor:
            return self._sym_name_to_anchor[sz]
        return None

    def _anchor_shape(
        self,
        shape: typing.Sequence[int],
        fill_val: typing.Any,
        dtype: str,
        *,
        axis_anchors: typing.Sequence[SymbolicArray | None] | None = None,
    ) -> SymbolicArray:
        """Create a filled tensor anchoring EVERY dynamic axis to its SymDim anchor.

        Uses explicit ``_SymIntDim.anchor`` provenance (never matching plain
        static ``int`` dims by value), so a static dimension like ``7`` never
        collides with a traced dynamic dimension ``N = 7``, and multi-dynamic
        shapes like ``(N, E)`` or ``(N, N)`` anchor every dynamic axis.
        """
        tr = self.tr
        dtype = self._effective_float_dtype(dtype)
        concrete_shape = tuple(int(d) for d in shape)
        if dtype not in ("float32", "float64"):
            return tr.full(concrete_shape, fill_val, dtype=dtype)

        anchors: list[tuple[int, SymbolicArray]] = []
        if axis_anchors is not None:
            for ax, anc in enumerate(axis_anchors):
                if anc is not None:
                    anchors.append((ax, anc))
        else:
            for ax, d in enumerate(shape):
                if isinstance(d, _SymIntDim) and d.anchor is not None:
                    anchors.append((ax, d.anchor))

        if not anchors:
            return tr.full(concrete_shape, fill_val, dtype=dtype)

        acc: SymbolicArray | None = None
        for ax, sym_z in anchors:
            dim_sz = sym_z.shape[0]
            if concrete_shape[ax] != dim_sz:
                continue
            z = sym_z if str(sym_z.dtype) == dtype else tr.astype(sym_z, dtype)
            view_shape = tuple(
                dim_sz if i == ax else 1 for i in range(len(concrete_shape))
            )
            bcast = tr.broadcast_to(tr.reshape(z, view_shape), concrete_shape)
            acc = bcast if acc is None else (acc + bcast)
        if acc is None:
            return tr.full(concrete_shape, fill_val, dtype=dtype)
        fv = float(fill_val)
        return acc if fv == 0.0 else (acc + tr.asarray(fv, dtype=dtype))

    def _decode_arg(self, arg: dict[str, typing.Any]) -> typing.Any:
        if not arg or "as_none" in arg:
            return None
        if "as_tensor" in arg:
            name = str(arg["as_tensor"]["name"])
            if name not in self.env:
                raise KeyError(f"PT2 graph references undefined tensor {name!r}")
            return self.env[name]
        if "as_tensors" in arg:
            return [self.env[str(t["name"])] for t in arg["as_tensors"]]
        if "as_optional_tensors" in arg:
            res: list[typing.Any] = []
            for item in arg["as_optional_tensors"]:
                if isinstance(item, dict) and "as_tensor" in item:
                    res.append(self.env[str(item["as_tensor"]["name"])])
                elif isinstance(item, dict) and "as_none" in item:
                    res.append(None)
                else:
                    res.append(None)
            return res
        if "as_int" in arg:
            return int(arg["as_int"])
        if "as_ints" in arg:
            return [int(v) for v in arg["as_ints"]]
        if "as_float" in arg:
            return float(arg["as_float"])
        if "as_floats" in arg:
            return [float(v) for v in arg["as_floats"]]
        if "as_bool" in arg:
            return bool(arg["as_bool"])
        if "as_bools" in arg:
            return [bool(v) for v in arg["as_bools"]]
        if "as_string" in arg:
            return str(arg["as_string"])
        if "as_strings" in arg:
            return [str(v) for v in arg["as_strings"]]
        if "as_sym_int" in arg:
            return self._resolve_sym_int(arg["as_sym_int"])
        if "as_sym_ints" in arg:
            return [self._resolve_sym_int(v) for v in arg["as_sym_ints"]]
        if "as_sym_float" in arg:
            return self._resolve_sym_scalar(arg["as_sym_float"], float)
        if "as_sym_bool" in arg:
            return self._resolve_sym_scalar(arg["as_sym_bool"], bool)
        if "as_scalar_type" in arg:
            return int(arg["as_scalar_type"])
        if "as_memory_format" in arg:
            return int(arg["as_memory_format"])
        if "as_layout" in arg:
            return int(arg["as_layout"])
        if "as_device" in arg:
            return dict(arg["as_device"])
        if "as_optional_tensor" in arg:
            sub = arg["as_optional_tensor"]
            if isinstance(sub, dict) and "as_tensor" in sub:
                return self.env[str(sub["as_tensor"]["name"])]
            return None
        return arg

    def _resolve_sym_int(self, item: typing.Any) -> int:
        if isinstance(item, int) and not isinstance(item, bool):
            return item
        if isinstance(item, dict):
            if "as_int" in item:
                return int(item["as_int"])
            if "as_name" in item:
                nm = str(item["as_name"])
                if nm in self.env:
                    val = self.env[nm]
                    # Preserve _SymIntDim provenance!
                    return val if isinstance(val, _SymIntDim) else int(val)
                sym_info = self.archive.graph.sym_int_values.get(nm)
                if isinstance(sym_info, dict) and "as_expr" in sym_info:
                    hint = sym_info["as_expr"].get("hint")
                    if isinstance(hint, dict) and "as_int" in hint:
                        return int(hint["as_int"])
                raise KeyError(f"Unresolved symbolic int {nm!r}")
            if "as_expr" in item:
                hint = item["as_expr"].get("hint")
                if isinstance(hint, dict) and "as_int" in hint:
                    return int(hint["as_int"])
        raise ValueError(f"Unsupported PT2 SymInt payload: {item!r}")

    def _resolve_sym_scalar(self, item: typing.Any, cast_fn: type) -> typing.Any:
        if isinstance(item, dict):
            for k in ("as_float", "as_bool", "as_int"):
                if k in item:
                    return cast_fn(item[k])
            if "as_name" in item and str(item["as_name"]) in self.env:
                return cast_fn(self.env[str(item["as_name"])])
        return cast_fn(item)

    def _bind_outputs(self, node: Pt2Node, val: typing.Any) -> None:
        if not node.outputs:
            return
        if len(node.outputs) == 1:
            out_desc = node.outputs[0]
            if "as_tensor" in out_desc:
                self.env[str(out_desc["as_tensor"]["name"])] = val
                return
            if "as_tensors" in out_desc:
                items = list(val)
                t_descs = out_desc["as_tensors"]
                if len(items) != len(t_descs):
                    raise ValueError(
                        f"Node {node.target!r} returned {len(items)} tensors, "
                        f"expected {len(t_descs)}"
                    )
                for desc, item in zip(t_descs, items, strict=True):
                    self.env[str(desc["name"])] = item
                return
            if "as_sym_int" in out_desc:
                si = out_desc["as_sym_int"]
                if isinstance(si, dict) and "as_name" in si:
                    self.env[str(si["as_name"])] = (
                        val if isinstance(val, _SymIntDim) else int(val)
                    )
                return
            if "as_sym_float" in out_desc:
                sf = out_desc["as_sym_float"]
                if isinstance(sf, dict) and "as_name" in sf:
                    self.env[str(sf["as_name"])] = float(val)
                return
            if "as_sym_bool" in out_desc:
                sb = out_desc["as_sym_bool"]
                if isinstance(sb, dict) and "as_name" in sb:
                    self.env[str(sb["as_name"])] = bool(val)
                return
            if "as_none" in out_desc:
                return
            if node.name:
                self.env[node.name] = val
            return

        items = list(val) if isinstance(val, (tuple, list)) else [val]
        for idx, out_desc in enumerate(node.outputs):
            item = items[idx] if idx < len(items) else None
            if "as_tensor" in out_desc:
                self.env[str(out_desc["as_tensor"]["name"])] = item
            elif "as_sym_int" in out_desc and isinstance(out_desc["as_sym_int"], dict):
                nm = out_desc["as_sym_int"].get("as_name")
                if nm is not None and item is not None:
                    self.env[str(nm)] = (
                        item if isinstance(item, _SymIntDim) else int(item)
                    )

    def _bind_initial_inputs(
        self,
        user_inputs: typing.Sequence[typing.Any] | typing.Mapping[str, typing.Any],
    ) -> None:
        graph = self.archive.graph
        # Fail closed on unsupported input kinds or stateful mutations.
        for spec in graph.input_specs:
            if spec.kind in ("token", "custom_obj"):
                raise NotImplementedError(
                    f"PT2 graph input {spec.arg_name!r} has unsupported kind {spec.kind!r}"
                )
        for ospec in graph.output_specs:
            if ospec.kind == "user_input_mutation":
                raise NotImplementedError(
                    f"PT2 graph mutates user input ({ospec.arg_name!r}); "
                    "functionalize in-place input mutations before exporting."
                )
            if ospec.kind == "buffer_mutation" and not self.allow_buffer_mutations:
                raise NotImplementedError(
                    f"PT2 graph mutates module buffer ({ospec.arg_name!r}); "
                    "export with `model.eval()` or pass `allow_buffer_mutations=True` "
                    "to ignore buffer mutations."
                )

        user_specs = [s for s in graph.input_specs if s.kind == "user_input"]
        if isinstance(user_inputs, typing.Mapping):
            user_map = dict(user_inputs)
            for spec in user_specs:
                if spec.arg_name is None:
                    continue
                if spec.arg_name not in user_map:
                    raise KeyError(
                        f"Missing required user input {spec.arg_name!r} "
                        f"(expected {[s.arg_name for s in user_specs]})"
                    )
                self.env[spec.arg_name] = user_map[spec.arg_name]
        else:
            vals = list(user_inputs)
            if len(vals) != len(user_specs):
                raise ValueError(
                    f"PT2 graph expects {len(user_specs)} user inputs "
                    f"({[s.arg_name for s in user_specs]}), got {len(vals)}"
                )
            for spec, val in zip(user_specs, vals, strict=True):
                if spec.arg_name is not None:
                    self.env[spec.arg_name] = val

        for spec in graph.input_specs:
            if spec.arg_name is None:
                continue
            if spec.kind in ("parameter", "buffer"):
                fqn = spec.target_name or spec.arg_name
                if fqn in self.archive.weights:
                    arr = self.archive.weights[fqn]
                elif fqn in self.archive.constants:
                    arr = self.archive.constants[fqn]
                else:
                    raise KeyError(
                        f"PT2 archive missing weight/buffer {fqn!r} for graph input {spec.arg_name!r}"
                    )
                self.env[spec.arg_name] = self.as_symbolic(arr)
            elif spec.kind == "tensor_constant":
                fqn = spec.target_name or spec.arg_name
                if fqn in self.archive.constants:
                    arr = self.archive.constants[fqn]
                elif fqn in self.archive.weights:
                    arr = self.archive.weights[fqn]
                else:
                    raise KeyError(
                        f"PT2 archive missing tensor constant {fqn!r} for graph input {spec.arg_name!r}"
                    )
                self.env[spec.arg_name] = self.as_symbolic(arr)
            elif spec.kind == "constant_input":
                self.env[spec.arg_name] = spec.constant_value

    def run(
        self,
        user_inputs: typing.Sequence[typing.Any] | typing.Mapping[str, typing.Any],
    ) -> list[typing.Any]:
        """Execute symbolic lowering over the PT2 graph and return user outputs."""
        self.env.clear()
        self._uniform_int_1d.clear()
        self._bind_initial_inputs(user_inputs)
        for node in self.archive.graph.nodes:
            val = self._eval_node(node)
            self._bind_outputs(node, val)

        results: list[typing.Any] = []
        for ospec in self.archive.graph.output_specs:
            if ospec.kind != "user_output":
                continue
            if ospec.arg_name is not None:
                results.append(self.env[ospec.arg_name])
            else:
                results.append(ospec.constant_value)
        return results

    def _eval_node(self, node: Pt2Node) -> typing.Any:
        args: list[typing.Any] = []
        by_name: dict[str, typing.Any] = {}
        for named in node.inputs:
            val = self._decode_arg(named.arg)
            by_name[named.name] = val
            if named.kind != 2:
                args.append(val)

        norm = normalize_aten_target(node.target)
        handler = self.custom_op_handlers.get(
            node.target
        ) or self.custom_op_handlers.get(norm)
        if handler is not None:
            return handler(self, node, args, by_name)

        return self._dispatch_aten(norm, node, args, by_name)

    def _promote_pair(
        self, a: typing.Any, b: typing.Any
    ) -> tuple[typing.Any, typing.Any]:
        sa = self.as_symbolic(a)
        sb = self.as_symbolic(b)
        da, db = str(sa.dtype), str(sb.dtype)
        if da == db:
            return sa, sb
        if "complex128" in (da, db):
            return self._cast_sym(sa, "complex128"), self._cast_sym(sb, "complex128")
        if "complex64" in (da, db):
            return self._cast_sym(sa, "complex64"), self._cast_sym(sb, "complex64")
        if "float64" in (da, db):
            return self._cast_sym(sa, "float64"), self._cast_sym(sb, "float64")
        if "float32" in (da, db):
            return self._cast_sym(sa, "float32"), self._cast_sym(sb, "float32")
        if "int64" in (da, db):
            return self._cast_sym(sa, "int64"), self._cast_sym(sb, "int64")
        return sa, sb

    def _dispatch_aten(
        self,
        op: str,
        node: Pt2Node,
        args: list[typing.Any],
        by_name: dict[str, typing.Any],
    ) -> typing.Any:
        tr = self.tr
        raw_target = node.target

        # --- Symbolic scalar / assertion / metadata ops ---
        if op == "aten.sym_size":
            x = by_name.get("self", args[0])
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            tname = self._tensor_input_name(node, "self", 0)
            anc = self._anchor_for_graph_tensor_dim(tname, dim)
            return _SymIntDim(int(x.shape[dim]), anchor=anc)
        if op == "aten.sym_numel":
            x = by_name.get("self", args[0])
            return int(math.prod(x.shape) if x.shape else 1)
        if op == "aten.sym_stride":
            x = by_name.get("self", args[0])
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            return int(math.prod(x.shape[dim + 1 :]) if dim + 1 < len(x.shape) else 1)
        if op in (
            "aten._assert_scalar",
            "aten._assert_tensor_metadata",
            "aten.sym_constrain_range",
            "aten.sym_constrain_range_for_size",
        ):
            return None
        if op == "operator.getitem":
            return args[0][args[1]]
        if op.startswith("operator."):
            a = args[0]
            if op == "operator.neg":
                return -a
            b = args[1]
            if not (_is_sym(a) or _is_sym(b)):
                return {
                    "operator.add": lambda u, v: u + v,
                    "operator.sub": lambda u, v: u - v,
                    "operator.mul": lambda u, v: u * v,
                    "operator.floordiv": lambda u, v: u // v,
                    "operator.truediv": lambda u, v: u / v,
                    "operator.mod": lambda u, v: u % v,
                    "operator.eq": lambda u, v: u == v,
                    "operator.ne": lambda u, v: u != v,
                    "operator.lt": lambda u, v: u < v,
                    "operator.le": lambda u, v: u <= v,
                    "operator.gt": lambda u, v: u > v,
                    "operator.ge": lambda u, v: u >= v,
                }[op](a, b)
            op = {
                "operator.truediv": "aten.true_divide",
                "operator.floordiv": "aten.floor_divide",
                "operator.mod": "aten.remainder",
            }.get(op, "aten." + op.split(".", 1)[1])

        # --- Binary arithmetic ---
        if op == "aten.add":
            a = by_name.get("self", args[0])
            b = by_name.get("other", args[1])
            alpha = by_name.get("alpha", 1)
            if alpha is not None and alpha != 1:
                b = self.as_symbolic(b) * alpha
            sa, sb = self._promote_pair(a, b)
            return sa + sb
        if op == "aten.sub":
            a = by_name.get("self", args[0])
            b = by_name.get("other", args[1])
            alpha = by_name.get("alpha", 1)
            if alpha is not None and alpha != 1:
                b = self.as_symbolic(b) * alpha
            sa, sb = self._promote_pair(a, b)
            return sa - sb
        if op == "aten.rsub":
            a = by_name.get("self", args[0])
            b = by_name.get("other", args[1])
            alpha = by_name.get("alpha", 1)
            if alpha is not None and alpha != 1:
                a = self.as_symbolic(a) * alpha
            sa, sb = self._promote_pair(a, b)
            return sb - sa
        if op == "aten.mul":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            return sa * sb
        if op in ("aten.div", "aten.true_divide"):
            a = by_name.get("self", args[0])
            b = by_name.get("other", args[1])
            rmode = by_name.get("rounding_mode")
            sa, sb = self._promote_pair(a, b)
            if str(sa.dtype) == "int64":
                if rmode in ("floor", "trunc"):
                    if (
                        id(sa) in self._const_int_vals
                        and id(sb) in self._const_int_vals
                    ):
                        ca, cb = (
                            self._const_int_vals[id(sa)],
                            self._const_int_vals[id(sb)],
                        )
                        res_np = (
                            np.floor_divide(ca, cb)
                            if rmode == "floor"
                            else np.trunc(ca / cb).astype(np.int64)
                        )
                        return self.as_symbolic(res_np.astype(np.int64), dtype="int64")
                    raise NotImplementedError(
                        f"Runtime int64 {op}(rounding_mode={rmode!r}) is not supported in TensorIR"
                    )
                fdt = self._effective_float_dtype(self.default_float_dtype)
                sa = self._cast_sym(sa, fdt)
                sb = self._cast_sym(sb, fdt)
            q = sa / sb
            if rmode == "floor":
                return tr.floor(q)
            if rmode == "trunc":
                zero = tr.asarray(0.0, dtype=str(q.dtype))
                return tr.where(q >= zero, tr.floor(q), -tr.floor(-q))
            return q
        if op == "aten.floor_divide":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            if str(sa.dtype) == "int64":
                if id(sa) in self._const_int_vals and id(sb) in self._const_int_vals:
                    res_np = np.floor_divide(
                        self._const_int_vals[id(sa)], self._const_int_vals[id(sb)]
                    )
                    return self.as_symbolic(res_np.astype(np.int64), dtype="int64")
                raise NotImplementedError(
                    "Runtime non-constant int64 aten.floor_divide is not supported in TensorIR"
                )
            return tr.floor(sa / sb)
        if op in ("aten.remainder", "aten.fmod"):
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            if str(sa.dtype) == "int64":
                if id(sa) in self._const_int_vals and id(sb) in self._const_int_vals:
                    ca, cb = self._const_int_vals[id(sa)], self._const_int_vals[id(sb)]
                    res_np = (
                        np.remainder(ca, cb)
                        if op == "aten.remainder"
                        else np.fmod(ca, cb)
                    )
                    return self.as_symbolic(res_np.astype(np.int64), dtype="int64")
                raise NotImplementedError(
                    f"Runtime non-constant int64 {op} is not supported in TensorIR"
                )
            if op == "aten.remainder":
                return sa - sb * tr.floor(sa / sb)
            q = sa / sb
            zero = tr.asarray(0.0, dtype=str(q.dtype))
            tq = tr.where(q >= zero, tr.floor(q), -tr.floor(-q))
            return sa - sb * tq
        if op == "aten.pow":
            a = by_name.get("self", args[0])
            b = by_name.get("exponent", by_name.get("other", args[1]))
            if isinstance(b, (int, float)) and not isinstance(b, bool):
                sa = self.as_symbolic(a)
                if b == 2 or b == 2.0:
                    return sa * sa
                if b == 0.5:
                    return tr.sqrt(sa)
                if b == -0.5:
                    return tr.asarray(1.0, dtype=str(sa.dtype)) / tr.sqrt(sa)
                if b == -1 or b == -1.0:
                    return tr.asarray(1.0, dtype=str(sa.dtype)) / sa
                return sa**b
            sa, sb = self._promote_pair(a, b)
            return sa**sb
        if op == "aten.maximum":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            return tr.maximum(sa, sb)
        if op == "aten.minimum":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            return tr.minimum(sa, sb)
        if op == "aten.atan2":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            return tr.atan2(sa, sb)
        if op == "aten.hypot":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            return tr.sqrt(sa * sa + sb * sb)
        if op == "aten.logaddexp":
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            m = tr.maximum(sa, sb)
            return m + tr.log1p(tr.exp(-tr.abs(sa - sb)))

        # --- Comparisons & logical ---
        if op in ("aten.eq", "aten.ne", "aten.lt", "aten.le", "aten.gt", "aten.ge"):
            sa, sb = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("other", args[1])
            )
            return {
                "aten.eq": lambda u, v: u == v,
                "aten.ne": lambda u, v: u != v,
                "aten.lt": lambda u, v: u < v,
                "aten.le": lambda u, v: u <= v,
                "aten.gt": lambda u, v: u > v,
                "aten.ge": lambda u, v: u >= v,
            }[op](sa, sb)
        if op in ("aten.logical_and", "aten.bitwise_and", "aten.__and__"):
            a = self.as_symbolic(by_name.get("self", args[0]))
            b = self.as_symbolic(by_name.get("other", args[1]))
            if op in ("aten.bitwise_and", "aten.__and__") and (
                str(a.dtype) != "bool" or str(b.dtype) != "bool"
            ):
                raise NotImplementedError(
                    f"Integer {op} (dtypes {a.dtype}, {b.dtype}) is not supported in TensorIR"
                )
            return tr.logical_and(self._cast_sym(a, "bool"), self._cast_sym(b, "bool"))
        if op in ("aten.logical_or", "aten.bitwise_or", "aten.__or__"):
            a = self.as_symbolic(by_name.get("self", args[0]))
            b = self.as_symbolic(by_name.get("other", args[1]))
            if op in ("aten.bitwise_or", "aten.__or__") and (
                str(a.dtype) != "bool" or str(b.dtype) != "bool"
            ):
                raise NotImplementedError(
                    f"Integer {op} (dtypes {a.dtype}, {b.dtype}) is not supported in TensorIR"
                )
            return tr.logical_or(self._cast_sym(a, "bool"), self._cast_sym(b, "bool"))
        if op in ("aten.logical_xor", "aten.bitwise_xor", "aten.__xor__"):
            a = self.as_symbolic(by_name.get("self", args[0]))
            b = self.as_symbolic(by_name.get("other", args[1]))
            if op in ("aten.bitwise_xor", "aten.__xor__") and (
                str(a.dtype) != "bool" or str(b.dtype) != "bool"
            ):
                raise NotImplementedError(
                    f"Integer {op} (dtypes {a.dtype}, {b.dtype}) is not supported in TensorIR"
                )
            ba = self._cast_sym(a, "bool")
            bb = self._cast_sym(b, "bool")
            return tr.logical_or(
                tr.logical_and(ba, tr.logical_not(bb)),
                tr.logical_and(tr.logical_not(ba), bb),
            )
        if op in ("aten.logical_not", "aten.bitwise_not"):
            a = self.as_symbolic(by_name.get("self", args[0]))
            if op == "aten.bitwise_not" and str(a.dtype) != "bool":
                raise NotImplementedError(
                    f"Integer aten.bitwise_not (dtype {a.dtype}) is not supported in TensorIR"
                )
            return tr.logical_not(self._cast_sym(a, "bool"))

        # --- Unary math & activations ---
        def _sign(x: SymbolicArray) -> SymbolicArray:
            dt = str(x.dtype)
            if dt not in ("float32", "float64"):
                raise NotImplementedError(
                    f"aten.sign for dtype {dt!r} is not supported"
                )
            z = tr.asarray(0.0, dtype=dt)
            p1 = tr.asarray(1.0, dtype=dt)
            m1 = tr.asarray(-1.0, dtype=dt)
            return tr.where(x > z, p1, tr.where(x < z, m1, z))

        def _atan(x: SymbolicArray) -> SymbolicArray:
            return tr.atan2(x, tr.asarray(1.0, dtype=str(x.dtype)))

        def _trunc(x: SymbolicArray) -> SymbolicArray:
            z = tr.asarray(0.0, dtype=str(x.dtype))
            return tr.where(x >= z, tr.floor(x), -tr.floor(-x))

        unary_map: dict[str, typing.Callable[[SymbolicArray], SymbolicArray]] = {
            "aten.neg": lambda x: -x,
            "aten.abs": tr.abs,
            "aten.sign": _sign,
            "aten.exp": tr.exp,
            "aten.expm1": lambda x: tr.exp(x) - tr.asarray(1.0, dtype=str(x.dtype)),
            "aten.exp2": lambda x: tr.exp(
                x * tr.asarray(math.log(2.0), dtype=str(x.dtype))
            ),
            "aten.log": tr.log,
            "aten.log1p": tr.log1p,
            "aten.log2": lambda x: (
                tr.log(x) * tr.asarray(1.0 / math.log(2.0), dtype=str(x.dtype))
            ),
            "aten.log10": lambda x: (
                tr.log(x) * tr.asarray(1.0 / math.log(10.0), dtype=str(x.dtype))
            ),
            "aten.sqrt": tr.sqrt,
            "aten.rsqrt": lambda x: tr.asarray(1.0, dtype=str(x.dtype)) / tr.sqrt(x),
            "aten.reciprocal": lambda x: tr.asarray(1.0, dtype=str(x.dtype)) / x,
            "aten.sin": tr.sin,
            "aten.cos": tr.cos,
            "aten.tan": lambda x: tr.sin(x) / tr.cos(x),
            "aten.asin": lambda x: tr.atan2(
                x,
                tr.sqrt(
                    tr.maximum(
                        tr.asarray(1.0, dtype=str(x.dtype)) - x * x,
                        tr.asarray(1e-12, dtype=str(x.dtype)),
                    )
                ),
            ),
            "aten.acos": lambda x: tr.atan2(
                tr.sqrt(
                    tr.maximum(
                        tr.asarray(1.0, dtype=str(x.dtype)) - x * x,
                        tr.asarray(1e-12, dtype=str(x.dtype)),
                    )
                ),
                x,
            ),
            "aten.atan": _atan,
            "aten.sinh": lambda x: (
                tr.asarray(0.5, dtype=str(x.dtype)) * (tr.exp(x) - tr.exp(-x))
            ),
            "aten.cosh": lambda x: (
                tr.asarray(0.5, dtype=str(x.dtype)) * (tr.exp(x) + tr.exp(-x))
            ),
            "aten.tanh": tr.tanh,
            "aten.asinh": tr.asinh,
            "aten.acosh": lambda x: tr.log(
                x
                + tr.sqrt(
                    tr.maximum(
                        x * x - tr.asarray(1.0, dtype=str(x.dtype)),
                        tr.asarray(0.0, dtype=str(x.dtype)),
                    )
                )
            ),
            "aten.atanh": lambda x: (
                tr.asarray(0.5, dtype=str(x.dtype))
                * tr.log(
                    (tr.asarray(1.0, dtype=str(x.dtype)) + x)
                    / (tr.asarray(1.0, dtype=str(x.dtype)) - x)
                )
            ),
            "aten.erf": tr.erf,
            "aten.erfc": tr.erfc,
            "aten.floor": tr.floor,
            "aten.ceil": lambda x: -tr.floor(-x),
            "aten.round": tr.round,
            "aten.trunc": _trunc,
            "aten.isnan": lambda x: array_ns.not_equal(x, x),
            "aten.isinf": tr.isinf,
            "aten.isfinite": tr.isfinite,
            "aten.relu": lambda x: tr.maximum(x, tr.asarray(0.0, dtype=str(x.dtype))),
            "aten.sigmoid": lambda x: (
                tr.asarray(1.0, dtype=str(x.dtype))
                / (tr.asarray(1.0, dtype=str(x.dtype)) + tr.exp(-x))
            ),
            "aten.silu": lambda x: (
                x / (tr.asarray(1.0, dtype=str(x.dtype)) + tr.exp(-x))
            ),
            "aten.hardsigmoid": lambda x: tr.minimum(
                tr.maximum(
                    (x + tr.asarray(3.0, dtype=str(x.dtype)))
                    * tr.asarray(1.0 / 6.0, dtype=str(x.dtype)),
                    tr.asarray(0.0, dtype=str(x.dtype)),
                ),
                tr.asarray(1.0, dtype=str(x.dtype)),
            ),
            "aten.hardswish": lambda x: (
                x
                * tr.minimum(
                    tr.maximum(
                        (x + tr.asarray(3.0, dtype=str(x.dtype)))
                        * tr.asarray(1.0 / 6.0, dtype=str(x.dtype)),
                        tr.asarray(0.0, dtype=str(x.dtype)),
                    ),
                    tr.asarray(1.0, dtype=str(x.dtype)),
                )
            ),
        }
        if op in unary_map:
            return unary_map[op](self.as_symbolic(by_name.get("self", args[0])))

        if op == "aten.leaky_relu":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            slope = tr.asarray(float(by_name.get("negative_slope", 0.01)), dtype=dt)
            return tr.where(x >= tr.asarray(0.0, dtype=dt), x, x * slope)
        if op == "aten.elu":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            alpha = tr.asarray(float(by_name.get("alpha", 1.0)), dtype=dt)
            return tr.where(
                x > tr.asarray(0.0, dtype=dt),
                x,
                alpha * (tr.exp(x) - tr.asarray(1.0, dtype=dt)),
            )
        if op == "aten.gelu":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            half = tr.asarray(0.5, dtype=dt)
            one = tr.asarray(1.0, dtype=dt)
            approx = str(by_name.get("approximate", "none") or "none")
            if approx == "tanh":
                c0 = tr.asarray(_SQRT_2_OVER_PI, dtype=dt)
                c1 = tr.asarray(0.044715, dtype=dt)
                return half * x * (one + tr.tanh(c0 * (x + c1 * x * x * x)))
            return half * x * (one + tr.erf(x * tr.asarray(_INV_SQRT_2, dtype=dt)))
        if op == "aten.softplus":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            beta = tr.asarray(float(by_name.get("beta", 1.0)), dtype=dt)
            thresh = tr.asarray(float(by_name.get("threshold", 20.0)), dtype=dt)
            bx = beta * x
            return tr.where(
                bx > thresh, x, tr.log1p(tr.exp(tr.minimum(bx, thresh))) / beta
            )
        if op == "aten.hardtanh":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            lo = tr.asarray(float(by_name.get("min_val", -1.0)), dtype=dt)
            hi = tr.asarray(float(by_name.get("max_val", 1.0)), dtype=dt)
            return tr.minimum(tr.maximum(x, lo), hi)
        if op == "aten.clamp":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            lo = by_name.get("min")
            hi = by_name.get("max")
            if lo is not None:
                x = tr.maximum(x, self._cast_sym(lo, dt))
            if hi is not None:
                x = tr.minimum(x, self._cast_sym(hi, dt))
            return x
        if op == "aten.clamp_min":
            x = self.as_symbolic(by_name.get("self", args[0]))
            return tr.maximum(
                x, self._cast_sym(by_name.get("min", args[1]), str(x.dtype))
            )
        if op == "aten.clamp_max":
            x = self.as_symbolic(by_name.get("self", args[0]))
            return tr.minimum(
                x, self._cast_sym(by_name.get("max", args[1]), str(x.dtype))
            )
        if op == "aten.where":
            cond = self._cast_sym(by_name.get("condition", args[0]), "bool")
            x = by_name.get("self", args[1])
            y = by_name.get("other", args[2])
            sx, sy = self._promote_pair(x, y)
            return tr.where(cond, sx, sy)

        # --- Linear algebra ---
        if op in ("aten.mm", "aten.bmm", "aten.matmul"):
            a = self.as_symbolic(by_name.get("self", args[0]))
            b = self.as_symbolic(by_name.get("mat2", by_name.get("other", args[1])))
            sa, sb = self._promote_pair(a, b)
            return tr.matmul(sa, sb)
        if op == "aten.addmm":
            bias = self.as_symbolic(by_name.get("self", args[0]))
            m1 = self.as_symbolic(by_name.get("mat1", args[1]))
            m2 = self.as_symbolic(by_name.get("mat2", args[2]))
            beta = float(by_name.get("beta", 1.0))
            alpha = float(by_name.get("alpha", 1.0))
            sm1, sm2 = self._promote_pair(m1, m2)
            prod = tr.matmul(sm1, sm2)
            dt = str(prod.dtype)
            if alpha != 1.0:
                prod = prod * tr.asarray(alpha, dtype=dt)
            sb = self._cast_sym(bias, dt)
            if beta != 1.0:
                sb = sb * tr.asarray(beta, dtype=dt)
            return prod + sb
        if op == "aten.linear":
            x = self.as_symbolic(by_name.get("input", args[0]))
            w = self.as_symbolic(by_name.get("weight", args[1]))
            bias = by_name.get("bias", args[2] if len(args) > 2 else None)
            sx, sw = self._promote_pair(x, w)
            out = tr.matmul(sx, tr.matrix_transpose(sw))
            if bias is not None:
                out = out + self._cast_sym(bias, str(out.dtype))
            return out
        if op == "aten.mv":
            a = self.as_symbolic(by_name.get("self", args[0]))
            v = self.as_symbolic(by_name.get("vec", args[1]))
            sa, sv = self._promote_pair(a, v)
            return tr.squeeze(tr.matmul(sa, tr.expand_dims(sv, axis=-1)), axis=-1)
        if op == "aten.dot":
            a, b = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("tensor", args[1])
            )
            return tr.sum(a * b)
        if op == "aten.outer":
            a, b = self._promote_pair(
                by_name.get("self", args[0]), by_name.get("vec2", args[1])
            )
            return tr.multiply(tr.expand_dims(a, axis=-1), tr.expand_dims(b, axis=0))
        if op == "aten.einsum":
            eq = str(by_name.get("equation", args[0]))
            tensors = [self.as_symbolic(t) for t in by_name.get("tensors", args[1])]
            return array_ns.einsum(eq, *tensors)

        # --- Reductions & normalization ---
        if op in (
            "aten.sum",
            "aten.mean",
            "aten.prod",
            "aten.amax",
            "aten.amin",
            "aten.any",
            "aten.all",
        ):
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = by_name.get("dim")
            keepdim = bool(by_name.get("keepdim", False))
            dtype_code = by_name.get("dtype")
            if dtype_code is not None:
                x = self._cast_sym(x, pt2_scalar_type_to_ir_str(int(dtype_code)))
            axis: int | tuple[int, ...] | None
            if dim is None or dim == []:
                axis = None
            elif isinstance(dim, (list, tuple)):
                axis = tuple(_normalize_axis(int(d), len(x.shape)) for d in dim)
            else:
                axis = _normalize_axis(int(dim), len(x.shape))
            if op == "aten.sum":
                return tr.sum(x, axis=axis, keepdims=keepdim)
            if op == "aten.mean":
                return tr.mean(x, axis=axis, keepdims=keepdim)
            if op == "aten.prod":
                return array_ns.prod(x, axis=axis, keepdims=keepdim)
            if op == "aten.amax":
                return tr.max(x, axis=axis, keepdims=keepdim)
            if op == "aten.amin":
                return tr.min(x, axis=axis, keepdims=keepdim)
            if op == "aten.any":
                return array_std.any(
                    self._cast_sym(x, "bool"), axis=axis, keepdims=keepdim
                )
            return array_std.all(self._cast_sym(x, "bool"), axis=axis, keepdims=keepdim)

        if op in ("aten.max", "aten.min"):
            x = self.as_symbolic(by_name.get("self", args[0]))
            if "other" in by_name and by_name["other"] is not None:
                sx, sy = self._promote_pair(x, by_name["other"])
                return tr.maximum(sx, sy) if op == "aten.max" else tr.minimum(sx, sy)
            dim = by_name.get("dim")
            keepdim = bool(by_name.get("keepdim", False))
            if dim is None:
                return tr.max(x) if op == "aten.max" else tr.min(x)
            ax = _normalize_axis(int(dim), len(x.shape))
            vals = (
                tr.max(x, axis=ax, keepdims=keepdim)
                if op == "aten.max"
                else tr.min(x, axis=ax, keepdims=keepdim)
            )
            # Check if the argmax/argmin index output (output #1) is actually consumed.
            idx_out_used = False
            if len(node.outputs) >= 2 and "as_tensor" in node.outputs[1]:
                idx_name = str(node.outputs[1]["as_tensor"]["name"])
                idx_out_used = idx_name in self._referenced_names
            if idx_out_used:
                raise NotImplementedError(
                    f"{raw_target} argmax/argmin index output is not supported in TensorIR"
                )
            return (vals, None)

        if op in ("aten.var", "aten.std"):
            x = self.as_symbolic(by_name.get("self", args[0]))
            dt = str(x.dtype)
            dim = by_name.get("dim")
            keepdim = bool(by_name.get("keepdim", False))
            corr_raw = by_name.get("correction")
            if corr_raw is None:
                unbiased_raw = by_name.get("unbiased")
                unbiased = True if unbiased_raw is None else bool(unbiased_raw)
                corr = 1.0 if unbiased else 0.0
            else:
                corr = float(corr_raw)
            if dim is None or dim == []:
                axes = tuple(range(len(x.shape)))
            elif isinstance(dim, (list, tuple)):
                axes = tuple(_normalize_axis(int(d), len(x.shape)) for d in dim)
            else:
                axes = (_normalize_axis(int(dim), len(x.shape)),)
            mean_x = tr.mean(x, axis=axes, keepdims=True)
            diff = x - mean_x
            if corr == 0.0:
                v = tr.mean(diff * diff, axis=axes, keepdims=keepdim)
            else:
                # Compute dynamic count directly from x so dynamic SymDims are never
                # baked as static trace-time constants!
                ones_x = tr.stop_gradient(x) * tr.asarray(0.0, dtype=dt) + tr.asarray(
                    1.0, dtype=dt
                )
                count = tr.sum(ones_x, axis=axes, keepdims=keepdim)
                denom = count - tr.asarray(corr, dtype=dt)
                v = tr.sum(diff * diff, axis=axes, keepdims=keepdim) / denom
            return tr.sqrt(v) if op == "aten.std" else v

        if op in (
            "aten.softmax",
            "aten._softmax",
            "aten.log_softmax",
            "aten._log_softmax",
        ):
            x = self.as_symbolic(by_name.get("self", args[0]))
            ax = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            m = tr.stop_gradient(tr.max(x, axis=ax, keepdims=True))
            shifted = x - m
            exp_s = tr.exp(shifted)
            sum_e = tr.sum(exp_s, axis=ax, keepdims=True)
            if "log_softmax" in op:
                return shifted - tr.log(sum_e)
            return exp_s / sum_e

        if op in ("aten.layer_norm", "aten.native_layer_norm"):
            x = self.as_symbolic(by_name.get("input", by_name.get("self", args[0])))
            dt = str(x.dtype)
            norm_shape = tuple(int(d) for d in by_name.get("normalized_shape", args[1]))
            weight = by_name.get("weight", args[2] if len(args) > 2 else None)
            bias = by_name.get("bias", args[3] if len(args) > 3 else None)
            eps = tr.asarray(float(by_name.get("eps", 1e-5)), dtype=dt)
            k = len(norm_shape)
            axes = tuple(range(len(x.shape) - k, len(x.shape)))
            mean = tr.mean(x, axis=axes, keepdims=True)
            diff = x - mean
            var = tr.mean(diff * diff, axis=axes, keepdims=True)
            rstd = tr.asarray(1.0, dtype=dt) / tr.sqrt(var + eps)
            y = diff * rstd
            if weight is not None:
                y = y * self._cast_sym(weight, dt)
            if bias is not None:
                y = y + self._cast_sym(bias, dt)
            if op == "aten.native_layer_norm":
                return (y, mean, rstd)
            return y

        if op == "aten.rms_norm":
            x = self.as_symbolic(by_name.get("input", by_name.get("self", args[0])))
            dt = str(x.dtype)
            norm_shape = tuple(int(d) for d in by_name.get("normalized_shape", args[1]))
            weight = by_name.get("weight")
            eps = tr.asarray(float(by_name.get("eps") or 1e-6), dtype=dt)
            k = len(norm_shape)
            axes = tuple(range(len(x.shape) - k, len(x.shape)))
            y = x / tr.sqrt(tr.mean(x * x, axis=axes, keepdims=True) + eps)
            if weight is not None:
                y = y * self._cast_sym(weight, dt)
            return y

        # --- Shape, views, slices, concat ---
        if op in ("aten.view", "aten._unsafe_view", "aten.reshape"):
            x = self.as_symbolic(by_name.get("self", args[0]))
            raw_shape = by_name.get("size", by_name.get("shape", args[1]))
            target_shape = _resolve_view_shape(x.shape, [int(d) for d in raw_shape])
            out = tr.reshape(x, target_shape)
            if str(x.dtype) == "int64" and len(x.shape) == 1:
                non_one = [i for i, d in enumerate(target_shape) if d != 1]
                if len(non_one) == 1 and target_shape[non_one[0]] == x.shape[0]:
                    self._uniform_int_1d[id(out)] = (x, non_one[0])
            return out
        if op == "aten.squeeze":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = by_name.get("dim", by_name.get("dims"))
            if dim is None:
                axes = tuple(i for i, d in enumerate(x.shape) if d == 1)
                return tr.squeeze(x, axis=axes) if axes else x
            if isinstance(dim, (list, tuple)):
                axes = tuple(
                    _normalize_axis(int(d), len(x.shape))
                    for d in dim
                    if x.shape[_normalize_axis(int(d), len(x.shape))] == 1
                )
                return tr.squeeze(x, axis=axes) if axes else x
            ax = _normalize_axis(int(dim), len(x.shape))
            return tr.squeeze(x, axis=ax) if x.shape[ax] == 1 else x
        if op == "aten.unsqueeze":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = int(by_name.get("dim", args[1]))
            ax = dim + len(x.shape) + 1 if dim < 0 else dim
            out = tr.expand_dims(x, axis=ax)
            if str(x.dtype) == "int64":
                if len(x.shape) == 1:
                    self._uniform_int_1d[id(out)] = (x, 1 if ax == 0 else 0)
                elif id(x) in self._uniform_int_1d:
                    base, bax = self._uniform_int_1d[id(x)]
                    self._uniform_int_1d[id(out)] = (
                        base,
                        bax + (1 if ax <= bax else 0),
                    )
            return out
        if op == "aten.permute":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dims = tuple(
                _normalize_axis(int(d), len(x.shape))
                for d in by_name.get("dims", args[1])
            )
            return tr.permute_dims(x, dims)
        if op == "aten.transpose":
            x = self.as_symbolic(by_name.get("self", args[0]))
            d0 = _normalize_axis(int(by_name.get("dim0", args[1])), len(x.shape))
            d1 = _normalize_axis(int(by_name.get("dim1", args[2])), len(x.shape))
            axes_list = list(range(len(x.shape)))
            axes_list[d0], axes_list[d1] = axes_list[d1], axes_list[d0]
            return tr.permute_dims(x, tuple(axes_list))
        if op == "aten.t":
            x = self.as_symbolic(by_name.get("self", args[0]))
            return tr.matrix_transpose(x) if len(x.shape) == 2 else x
        if op == "aten.expand":
            x = self.as_symbolic(by_name.get("self", args[0]))
            raw_req = list(by_name.get("size", args[1]))
            pad = len(raw_req) - len(x.shape)
            if pad < 0:
                raise ValueError(
                    f"aten.expand target rank {len(raw_req)} < input rank {len(x.shape)}"
                )
            full_shape_list: list[int] = []
            new_dyn_anchors: list[tuple[int, SymbolicArray]] = []
            for i, d_raw in enumerate(raw_req):
                d = int(d_raw)
                if d == -1:
                    if i < pad:
                        raise ValueError(
                            f"aten.expand cannot use -1 for new leading dimension {i} "
                            f"(input shape {x.shape}, target {raw_req})"
                        )
                    full_shape_list.append(int(x.shape[i - pad]))
                else:
                    full_shape_list.append(d)
                    if (
                        isinstance(d_raw, _SymIntDim)
                        and d_raw.anchor is not None
                        and (i < pad or x.shape[i - pad] == 1)
                    ):
                        new_dyn_anchors.append((i, d_raw.anchor))
            full_shape = tuple(full_shape_list)
            # Deferred int64 views (e.g. dst_idx.unsqueeze(-1).expand(-1, D)) cannot go
            # through tr.broadcast_to; preserve their expanded shape and uniform 1D
            # provenance directly for scatter_add / gather.
            if str(x.dtype) == "int64" and id(x) in self._uniform_int_1d:
                base, bax = self._uniform_int_1d[id(x)]
                if full_shape[bax + pad] == int(base.shape[0]):
                    from ..mlip._symbolic_int import _DeferredIntGather

                    out_view = _DeferredIntGather(
                        source=base, index=None, shape=full_shape
                    )
                    self._uniform_int_1d[id(out_view)] = (base, bax + pad)
                    return out_view
            out = tr.broadcast_to(x, full_shape)
            if new_dyn_anchors and str(out.dtype) in ("float32", "float64"):
                axis_ancs: list[SymbolicArray | None] = [None] * len(full_shape)
                for ax, anc in new_dyn_anchors:
                    axis_ancs[ax] = anc
                out = out + self._anchor_shape(
                    full_shape, 0.0, str(out.dtype), axis_anchors=axis_ancs
                )
            return out
        if op == "aten.repeat":
            x = self.as_symbolic(by_name.get("self", args[0]))
            reps = [int(r) for r in by_name.get("repeats", args[1])]
            while len(x.shape) < len(reps):
                x = self.as_symbolic(tr.expand_dims(x, axis=0))
            for ax, r in enumerate(reps):
                if r != 1:
                    x = tr.concat([x] * r, axis=ax)
            return x
        if op in ("aten.copy", "aten.copy_"):
            dst = self.as_symbolic(by_name.get("self", args[0]))
            src = self._cast_sym(by_name.get("src", args[1]), str(dst.dtype))
            return tr.broadcast_to(src, dst.shape)
        if op in (
            "aten.contiguous",
            "aten.clone",
            "aten.alias",
            "aten.lift_fresh_copy",
        ):
            return self.as_symbolic(by_name.get("self", args[0]))
        if op == "aten.detach":
            return tr.stop_gradient(self.as_symbolic(by_name.get("self", args[0])))
        if op == "aten.slice":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", 0)), len(x.shape))
            start = by_name.get("start")
            end = by_name.get("end")
            step = int(by_name.get("step", 1) or 1)
            dim_sz = x.shape[dim]
            if end is not None and int(end) > dim_sz and int(end) >= (1 << 60):
                end = dim_sz
            sl = slice(
                None if start is None else int(start),
                None if end is None else int(end),
                step,
            )
            idx = tuple(sl if i == dim else slice(None) for i in range(len(x.shape)))
            return x[idx]
        if op == "aten.select":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            index = int(by_name.get("index", args[2]))
            if index < 0:
                index += x.shape[dim]
            sl = slice(index, index + 1)
            idx = tuple(sl if i == dim else slice(None) for i in range(len(x.shape)))
            return tr.squeeze(x[idx], axis=dim)
        if op == "aten.narrow":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            start = int(by_name.get("start", args[2]))
            length = int(by_name.get("length", args[3]))
            if start < 0:
                start += int(x.shape[dim])
            if start < 0 or length < 0 or start + length > int(x.shape[dim]):
                raise ValueError(
                    f"aten.narrow out of bounds: dim={dim}, extent={x.shape[dim]}, "
                    f"start={start}, length={length}"
                )
            idx = tuple(
                slice(start, start + length) if i == dim else slice(None)
                for i in range(len(x.shape))
            )
            return x[idx]
        if op in ("aten.split", "aten.split_with_sizes", "aten.chunk"):
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", 0)), len(x.shape))
            dim_sz = int(x.shape[dim])
            if op == "aten.split_with_sizes":
                sizes = [int(s) for s in by_name.get("split_sizes", args[1])]
            elif op == "aten.chunk":
                chunks = int(by_name.get("chunks", args[1]))
                if chunks <= 0:
                    raise ValueError(f"aten.chunk requires chunks > 0, got {chunks}")
                if dim_sz == 0:
                    sizes = [0] * chunks
                else:
                    step = (dim_sz + chunks - 1) // chunks
                    sizes = []
                    rem = dim_sz
                    while rem > 0:
                        sizes.append(min(step, rem))
                        rem -= step
            else:
                sp = by_name.get(
                    "split_size", by_name.get("split_size_or_sections", args[1])
                )
                if isinstance(sp, (list, tuple)):
                    sizes = [int(s) for s in sp]
                else:
                    step = int(sp)
                    if step <= 0:
                        raise ValueError(
                            f"aten.split requires split_size > 0, got {step}"
                        )
                    if dim_sz == 0:
                        sizes = [0]
                    else:
                        sizes = []
                        rem = dim_sz
                        while rem > 0:
                            sizes.append(min(step, rem))
                            rem -= step
            outs: list[typing.Any] = []
            cur = 0
            for sz in sizes:
                idx = tuple(
                    slice(cur, cur + sz) if i == dim else slice(None)
                    for i in range(len(x.shape))
                )
                outs.append(x[idx])
                cur += sz
            return outs
        if op == "aten.unbind":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", 0)), len(x.shape))
            outs = []
            for k in range(x.shape[dim]):
                idx = tuple(
                    slice(k, k + 1) if i == dim else slice(None)
                    for i in range(len(x.shape))
                )
                outs.append(self.as_symbolic(tr.squeeze(x[idx], axis=dim)))
            return outs
        if op == "aten.cat":
            tensors = [self.as_symbolic(t) for t in by_name.get("tensors", args[0])]
            dim = _normalize_axis(int(by_name.get("dim", 0)), len(tensors[0].shape))
            return tr.concat(tensors, axis=dim)
        if op == "aten.stack":
            tensors = [self.as_symbolic(t) for t in by_name.get("tensors", args[0])]
            dim = int(by_name.get("dim", 0))
            ax = dim + len(tensors[0].shape) + 1 if dim < 0 else dim
            return tr.stack(tensors, axis=ax)
        if op in ("aten.constant_pad_nd", "aten.pad"):
            x = self.as_symbolic(by_name.get("self", args[0]))
            mode = by_name.get("mode", "constant")
            if mode is not None and str(mode) != "constant":
                raise NotImplementedError(
                    f"aten.pad mode={mode!r} is not supported (only mode='constant')"
                )
            pad = [int(p) for p in by_name.get("pad", args[1])]
            if len(pad) % 2 != 0:
                raise ValueError(f"aten.pad length must be even, got {len(pad)}")
            ndim = len(x.shape)
            if len(pad) // 2 > ndim:
                raise ValueError(
                    f"aten.pad specifies {len(pad) // 2} padded dims for rank-{ndim} tensor"
                )
            val = by_name.get("value", 0.0)
            if val is None:
                val = 0.0
            cur = x
            for pair_idx in range(len(pad) // 2):
                lo_p = pad[2 * pair_idx]
                hi_p = pad[2 * pair_idx + 1]
                ax = ndim - 1 - pair_idx
                # Handle negative pad (cropping) before positive padding.
                if lo_p < 0 or hi_p < 0:
                    start = max(0, -lo_p)
                    stop = int(cur.shape[ax]) - max(0, -hi_p)
                    if stop < start:
                        raise ValueError(
                            f"Negative pad ({lo_p}, {hi_p}) exceeds extent {cur.shape[ax]}"
                        )
                    sl_idx = tuple(
                        slice(start, stop) if i == ax else slice(None)
                        for i in range(ndim)
                    )
                    cur = cur[sl_idx]
                    lo_p = max(0, lo_p)
                    hi_p = max(0, hi_p)
                pieces: list[SymbolicArray] = []
                src_tname = self._tensor_input_name(node, "self", 0)
                if lo_p > 0:
                    sh = list(cur.shape)
                    sh[ax] = lo_p
                    axis_ancs = [
                        None
                        if i == ax
                        else self._anchor_for_graph_tensor_dim(src_tname, i)
                        for i in range(ndim)
                    ]
                    pieces.append(
                        self._anchor_shape(
                            sh, val, str(cur.dtype), axis_anchors=axis_ancs
                        )
                    )
                pieces.append(cur)
                if hi_p > 0:
                    sh = list(cur.shape)
                    sh[ax] = hi_p
                    axis_ancs = [
                        None
                        if i == ax
                        else self._anchor_for_graph_tensor_dim(src_tname, i)
                        for i in range(ndim)
                    ]
                    pieces.append(
                        self._anchor_shape(
                            sh, val, str(cur.dtype), axis_anchors=axis_ancs
                        )
                    )
                if len(pieces) > 1:
                    cur = tr.concat(pieces, axis=ax)
            return cur
        if op == "aten.flip":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dims = [
                _normalize_axis(int(d), len(x.shape))
                for d in by_name.get("dims", args[1])
            ]
            cur = x
            for ax in dims:
                rev_idx = tr.asarray(
                    np.arange(cur.shape[ax] - 1, -1, -1, dtype=np.int64), dtype="int64"
                )
                cur = tr.take(cur, rev_idx, axis=ax)
            return cur

        # --- Indexing & scatter ---
        if op == "aten.embedding":
            weight = self.as_symbolic(by_name.get("weight", args[0]))
            indices = self._cast_sym(by_name.get("indices", args[1]), "int64")
            return tr.take(weight, indices, axis=0)
        if op == "aten.index_select":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            index = self._cast_sym(by_name.get("index", args[2]), "int64")
            return tr.take(x, index, axis=dim)
        if op == "aten.index":
            x = self.as_symbolic(by_name.get("self", args[0]))
            indices = list(by_name.get("indices", args[1]))
            non_none = [(i, idx) for i, idx in enumerate(indices) if idx is not None]
            if not non_none:
                return x
            for _, idx_t in non_none:
                s_idx = self.as_symbolic(idx_t)
                if str(s_idx.dtype) == "bool":
                    raise NotImplementedError(
                        "Boolean-mask aten.index is not supported in static-rank TensorIR"
                    )
            if len(non_none) == 1:
                ax, idx_t = non_none[0]
                return tr.take(x, self._cast_sym(idx_t, "int64"), axis=ax)
            if len(non_none) == 2:
                (ax0, i0), (ax1, i1) = non_none
                s0 = self._cast_sym(i0, "int64")
                s1 = self._cast_sym(i1, "int64")
                if ax1 == ax0 + 1:
                    flat_shape = (
                        x.shape[:ax0]
                        + (x.shape[ax0] * x.shape[ax1],)
                        + x.shape[ax1 + 1 :]
                    )
                    flat_x = tr.reshape(x, flat_shape)
                    flat_i = s0 * x.shape[ax1] + s1
                    return tr.take(flat_x, flat_i, axis=ax0)
            raise NotImplementedError(
                f"aten.index with {len(non_none)} non-None tensor indices is not yet supported"
            )
        if op == "aten.gather":
            x = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(x.shape))
            raw_idx = by_name.get("index", args[2])
            index = self._cast_sym(raw_idx, "int64")
            if dim == 0 and len(x.shape) == 1 and len(index.shape) == 1:
                return tr.take(x, index, axis=0)
            if (
                dim == 1
                and len(x.shape) == 2
                and x.shape[0] == 1
                and index.shape[0] == 1
            ):
                idx_1d = tr.reshape(index[0], (-1,))
                gathered = tr.take(x[0], idx_1d, axis=0)
                return tr.reshape(gathered, (1, index.shape[1]))
            # Allow 3D (1, M, D) gather ONLY when index is provably broadcast from 1D (M,)
            # and index.shape[2] == x.shape[2].
            prov = self._uniform_int_1d.get(id(raw_idx)) or self._uniform_int_1d.get(
                id(index)
            )
            if (
                prov is not None
                and dim == 1
                and len(x.shape) == 3
                and x.shape[0] == 1
                and index.shape[0] == 1
                and index.shape[2] == x.shape[2]
                and prov[1] == 1
            ):
                base_1d = prov[0]
                gathered = tr.take(x[0], base_1d, axis=0)
                return tr.reshape(gathered, (1, index.shape[1], x.shape[2]))
            raise NotImplementedError(
                f"General aten.gather (shape={x.shape}, dim={dim}, index={index.shape}) "
                "is not supported unless index is 1D or broadcast uniformly from 1D"
            )
        if op == "aten.index_add":
            dst = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(dst.shape))
            index = self._cast_sym(by_name.get("index", args[2]), "int64")
            src = self._cast_sym(by_name.get("source", args[3]), str(dst.dtype))
            alpha = by_name.get("alpha", 1)
            if alpha is not None and float(alpha) != 1.0:
                src = src * tr.asarray(float(alpha), dtype=str(dst.dtype))
            return tr.scatter_add(dst, index, src, axis=dim)
        if op == "aten.scatter_add":
            dst = self.as_symbolic(by_name.get("self", args[0]))
            dim = _normalize_axis(int(by_name.get("dim", args[1])), len(dst.shape))
            raw_idx = by_name.get("index", args[2])
            index = self._cast_sym(raw_idx, "int64")
            src = self._cast_sym(by_name.get("src", args[3]), str(dst.dtype))
            if index.shape != src.shape:
                raise NotImplementedError(
                    f"aten.scatter_add with index.shape {index.shape} != src.shape {src.shape} is not supported"
                )
            if len(dst.shape) == 1 and dim == 0:
                return tr.scatter_add(dst, index, src, axis=0)
            # Only lower multi-D scatter_add when index is provably broadcast uniformly
            # from a 1D index along `dim` across all remaining axes.
            prov = self._uniform_int_1d.get(id(raw_idx)) or self._uniform_int_1d.get(
                id(index)
            )
            if (
                prov is not None
                and prov[1] == dim
                and all(
                    index.shape[a] == dst.shape[a]
                    for a in range(len(dst.shape))
                    if a != dim
                )
            ):
                return tr.scatter_add(dst, prov[0], src, axis=dim)
            raise NotImplementedError(
                f"General elementwise aten.scatter_add (dst={dst.shape}, dim={dim}, "
                f"index={index.shape}) is not supported unless index is 1D or broadcast "
                "uniformly from 1D along `dim`"
            )
        if op in ("aten.index_put", "aten._index_put_impl"):
            dst = self.as_symbolic(by_name.get("self", args[0]))
            indices = list(by_name.get("indices", args[1]))
            values = self._cast_sym(by_name.get("values", args[2]), str(dst.dtype))
            accumulate = bool(by_name.get("accumulate", False))
            non_none = [(i, idx) for i, idx in enumerate(indices) if idx is not None]
            if accumulate and len(non_none) == 1:
                ax, idx_t = non_none[0]
                s_idx = self.as_symbolic(idx_t)
                if str(s_idx.dtype) == "bool":
                    raise NotImplementedError(
                        f"Boolean-mask {op} is not supported in TensorIR"
                    )
                return tr.scatter_add(
                    dst, self._cast_sym(s_idx, "int64"), values, axis=ax
                )
            raise NotImplementedError(
                f"{op} requires accumulate=True with a single integer index tensor"
            )
        if op == "aten.masked_fill":
            x = self.as_symbolic(by_name.get("self", args[0]))
            mask = self._cast_sym(by_name.get("mask", args[1]), "bool")
            val = self._cast_sym(by_name.get("value", args[2]), str(x.dtype))
            return tr.where(mask, val, x)

        # --- Creation & casts ---
        if op in ("aten.zeros", "aten.ones", "aten.full", "aten.empty"):
            raw_shape = list(by_name.get("size", args[0]))
            fill_val = (
                by_name.get("fill_value", args[1])
                if op == "aten.full"
                else (1.0 if op == "aten.ones" else 0.0)
            )
            dt_code = by_name.get("dtype")
            if dt_code is not None:
                dt = pt2_scalar_type_to_ir_str(int(dt_code))
            elif isinstance(fill_val, bool):
                dt = "bool"
            elif isinstance(fill_val, int) and op == "aten.full":
                dt = "int64"
            else:
                dt = self.default_float_dtype
            return self._anchor_shape(raw_shape, fill_val, dt)

        if op in (
            "aten.zeros_like",
            "aten.ones_like",
            "aten.full_like",
            "aten.empty_like",
        ):
            ref = self.as_symbolic(by_name.get("self", args[0]))
            fill_val = (
                by_name.get("fill_value", args[1])
                if op == "aten.full_like"
                else (1.0 if op == "aten.ones_like" else 0.0)
            )
            dt_code = by_name.get("dtype")
            dt = (
                pt2_scalar_type_to_ir_str(int(dt_code))
                if dt_code is not None
                else str(ref.dtype)
            )
            ref_tname = self._tensor_input_name(node, "self", 0)
            axis_ancs = [
                self._anchor_for_graph_tensor_dim(ref_tname, i)
                for i in range(len(ref.shape))
            ]
            return self._anchor_shape(ref.shape, fill_val, dt, axis_anchors=axis_ancs)

        if op in ("aten.new_zeros", "aten.new_ones", "aten.new_full", "aten.new_empty"):
            ref = self.as_symbolic(by_name.get("self", args[0]))
            raw_shape = list(by_name.get("size", args[1]))
            fill_val = (
                by_name.get("fill_value", args[2])
                if op == "aten.new_full"
                else (1.0 if op == "aten.new_ones" else 0.0)
            )
            dt_code = by_name.get("dtype")
            dt = (
                pt2_scalar_type_to_ir_str(int(dt_code))
                if dt_code is not None
                else str(ref.dtype)
            )
            return self._anchor_shape(raw_shape, fill_val, dt)

        if op == "aten.arange":
            start = by_name.get("start", 0)
            end = by_name.get("end")
            step = by_name.get("step", 1)
            if end is None:
                end = start
                start = 0
            dt_code = by_name.get("dtype")
            dt = (
                pt2_scalar_type_to_ir_str(int(dt_code))
                if dt_code is not None
                else (
                    "int64"
                    if all(isinstance(v, int) for v in (start, end, step))
                    else self.default_float_dtype
                )
            )
            eff_dt = self._effective_float_dtype(dt)
            arr = np.arange(start, end, step, dtype=_ir_dtype_to_np(eff_dt))
            return self.as_symbolic(arr, dtype=eff_dt)

        if op == "aten.linspace":
            start = float(by_name.get("start", args[0]))
            end = float(by_name.get("end", args[1]))
            steps = int(by_name.get("steps", args[2]))
            dt_code = by_name.get("dtype")
            dt = (
                pt2_scalar_type_to_ir_str(int(dt_code))
                if dt_code is not None
                else self.default_float_dtype
            )
            eff_dt = self._effective_float_dtype(dt)
            arr = np.linspace(start, end, steps, dtype=_ir_dtype_to_np(eff_dt))
            return self.as_symbolic(arr, dtype=eff_dt)

        if op == "aten.eye":
            n = int(by_name.get("n", args[0]))
            m = int(by_name.get("m", n))
            dt_code = by_name.get("dtype")
            dt = (
                pt2_scalar_type_to_ir_str(int(dt_code))
                if dt_code is not None
                else self.default_float_dtype
            )
            eff_dt = self._effective_float_dtype(dt)
            arr = np.eye(n, m, dtype=_ir_dtype_to_np(eff_dt))
            return self.as_symbolic(arr, dtype=eff_dt)

        if op == "aten.scalar_tensor":
            val = by_name.get("s", args[0])
            dt_code = by_name.get("dtype")
            dt = (
                pt2_scalar_type_to_ir_str(int(dt_code))
                if dt_code is not None
                else self.default_float_dtype
            )
            return self.as_symbolic(val, dtype=self._effective_float_dtype(dt))

        if op in ("aten._to_copy", "aten.to", "prims.convert_element_type"):
            x = self.as_symbolic(by_name.get("self", by_name.get("a", args[0])))
            dt_code = by_name.get("dtype")
            if dt_code is None:
                return x
            return self._cast_sym(x, pt2_scalar_type_to_ir_str(int(dt_code)))

        if op == "aten.type_as":
            x = self.as_symbolic(by_name.get("self", args[0]))
            other = self.as_symbolic(by_name.get("other", args[1]))
            return self._cast_sym(x, str(other.dtype))

        raise NotImplementedError(
            f"Unsupported PT2 ATen op {raw_target!r} (normalized {op!r}). "
            "Pass a custom handler via `custom_op_handlers={target: fn}`."
        )


def lower_pt2_to_tensor_ir(
    source: str | Path | Pt2Archive,
    input_specs: typing.Sequence[typing.Any] | typing.Mapping[str, typing.Any],
    *,
    tracer: ArrayApiTracer | None = None,
    differentiable_inputs: typing.AbstractSet[str] = frozenset(),
    default_float_dtype: str = "float32",
    float_dtype_override: str | None = None,
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
    sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
    allow_buffer_mutations: bool = False,
) -> tuple[ArrayApiTracer, list[typing.Any]]:
    """Lower a ``torch.export.save`` ``.pt2`` / ``.pte`` archive into TensorIR without PyTorch."""
    archive = load_pt2_archive(source)
    tr = tracer if tracer is not None else ArrayApiTracer()
    user_specs = [s for s in archive.graph.input_specs if s.kind == "user_input"]
    used_ir_names: set[str] = set()

    def _bind_spec(name: str, spec: typing.Any, arg_kind: str) -> typing.Any:
        if arg_kind in ("as_sym_int", "as_sym_float", "as_sym_bool"):
            return spec
        if isinstance(spec, (SymbolicArray, _IntExprMixin, np.ndarray)):
            return spec
        if (
            isinstance(spec, tuple)
            and len(spec) == 2
            and isinstance(spec[0], (tuple, list))
            and isinstance(spec[1], str)
        ):
            shape = tuple(int(d) for d in spec[0])
            dt = spec[1]
            if float_dtype_override is not None and dt in ("float32", "float64"):
                dt = float_dtype_override
            ir_name = _sanitize_ir_name(name, used_ir_names)
            return tr.register_input(
                ir_name,
                shape,
                dtype=dt,
                differentiable=name in differentiable_inputs,
            )
        return np.asarray(spec)

    if isinstance(input_specs, typing.Mapping):
        spec_kind_by_name = {
            s.arg_name: s.arg_kind for s in user_specs if s.arg_name is not None
        }
        bound: typing.Sequence[typing.Any] | typing.Mapping[str, typing.Any] = {
            str(k): _bind_spec(str(k), v, spec_kind_by_name.get(str(k), "as_tensor"))
            for k, v in input_specs.items()
        }
    else:
        seq = list(input_specs)
        if len(seq) != len(user_specs):
            raise ValueError(
                f"Expected {len(user_specs)} user inputs "
                f"({[s.arg_name for s in user_specs]}), got {len(seq)}"
            )
        bound = [
            _bind_spec(spec.arg_name or f"in_{i}", val, spec.arg_kind)
            for i, (spec, val) in enumerate(zip(user_specs, seq, strict=True))
        ]

    with tr.activate():
        lowerer = Pt2Lowerer(
            archive,
            tr,
            default_float_dtype=default_float_dtype,
            float_dtype_override=float_dtype_override,
            custom_op_handlers=custom_op_handlers,
            sym_zero_anchors=sym_zero_anchors,
            allow_buffer_mutations=allow_buffer_mutations,
        )
        results = lowerer.run(bound)
    return tr, results


def compile_pt2_function(
    source: str | Path | Pt2Archive,
    example_inputs: typing.Sequence[np.ndarray] | typing.Mapping[str, np.ndarray],
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    default_float_dtype: str = "float32",
    float_dtype_override: str | None = None,
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
    allow_buffer_mutations: bool = False,
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> typing.Callable[..., typing.Any]:
    """Compile a ``torch.export.save`` ``.pt2`` archive into a zero-PyTorch native callable."""
    from ..tensor import (
        Program,
        combine_complex_outputs,
        lower_complex_to_real,
        optimize,
        split_complex_feeds,
    )
    from ..tensor.native_jit import compile_and_load

    archive = load_pt2_archive(source)
    user_specs = [s for s in archive.graph.input_specs if s.kind == "user_input"]
    for spec in user_specs:
        if spec.arg_kind != "as_tensor":
            raise NotImplementedError(
                f"compile_pt2_function requires tensor user inputs; got "
                f"{spec.arg_name!r} with kind {spec.arg_kind!r}"
            )
    tr = ArrayApiTracer()
    used_ir_names: set[str] = set()
    user_to_ir: dict[str, str] = {}
    ir_dtypes: dict[str, np.dtype[typing.Any]] = {}
    in_names: list[str] = []
    bound_inputs: dict[str, SymbolicArray] = {}

    if isinstance(example_inputs, typing.Mapping):
        example_map = typing.cast("typing.Mapping[str, np.ndarray]", example_inputs)
        pairs = [
            (spec.arg_name or f"in_{i}", example_map[spec.arg_name or f"in_{i}"])
            for i, spec in enumerate(user_specs)
        ]
    else:
        ex_list = list(example_inputs)
        if len(ex_list) != len(user_specs):
            raise ValueError(
                f"Expected {len(user_specs)} example inputs, got {len(ex_list)}"
            )
        pairs = [
            (spec.arg_name or f"in_{i}", arr)
            for i, (spec, arr) in enumerate(zip(user_specs, ex_list, strict=True))
        ]

    for nm, arr in pairs:
        np_arr = np.asarray(arr)
        if np_arr.dtype == np.bool_:
            dt = "bool"
        elif np.issubdtype(np_arr.dtype, np.integer):
            dt = "int64"
        elif np_arr.dtype == np.float64:
            dt = float_dtype_override or "float64"
        elif np.issubdtype(np_arr.dtype, np.floating):
            dt = float_dtype_override or "float32"
        elif np_arr.dtype == np.complex128:
            dt = "complex128"
        elif np_arr.dtype == np.complex64:
            dt = "complex64"
        else:
            dt = float_dtype_override or default_float_dtype
        ir_name = _sanitize_ir_name(nm, used_ir_names)
        user_to_ir[nm] = ir_name
        ir_dtypes[ir_name] = _ir_dtype_to_np(dt)
        bound_inputs[nm] = tr.register_input(ir_name, tuple(np_arr.shape), dtype=dt)
        in_names.append(nm)

    tr, lowered = lower_pt2_to_tensor_ir(
        archive,
        bound_inputs,
        tracer=tr,
        default_float_dtype=default_float_dtype,
        float_dtype_override=float_dtype_override,
        custom_op_handlers=custom_op_handlers,
        allow_buffer_mutations=allow_buffer_mutations,
    )
    single_out = len(lowered) == 1
    out_keys: list[str] = []
    out_slots: list[str | None] = []
    helper = Pt2Lowerer(
        archive,
        tr,
        default_float_dtype=default_float_dtype,
        float_dtype_override=float_dtype_override,
        allow_buffer_mutations=allow_buffer_mutations,
    )
    outputs = {}
    with tr.activate():
        for idx, item in enumerate(lowered):
            if item is None:
                out_slots.append(None)
                continue
            key = f"out_{idx}"
            out_keys.append(key)
            out_slots.append(key)
            outputs[key] = helper.as_symbolic(item).node

    if not outputs:
        raise ValueError("PT2 graph produced no tensor outputs to compile")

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

    def _call(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
        if args and kwargs:
            raise TypeError(
                "Pass either positional arguments or keyword feed dict, not both"
            )
        if args:
            if len(args) != len(in_names):
                raise TypeError(f"Expected {len(in_names)} arguments, got {len(args)}")
            raw_by_user = {
                nm: np.asarray(val) for nm, val in zip(in_names, args, strict=True)
            }
        else:
            raw_by_user = {k: np.asarray(v) for k, v in kwargs.items()}
        raw_feeds: dict[str, np.ndarray] = {}
        for nm, val in raw_by_user.items():
            ir_nm = user_to_ir.get(nm, nm)
            expected_dt = ir_dtypes.get(ir_nm)
            raw_feeds[ir_nm] = (
                val.astype(expected_dt, copy=False) if expected_dt is not None else val
            )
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
        vals = tuple(None if slot is None else res[slot] for slot in out_slots)
        return vals[0] if single_out else vals

    _call_any: typing.Any = _call
    _call_any._generative_compiler_runner = runner
    _call_any._generative_compiler_program = prog
    return _call


def trace_pt2_edge_mlip(
    source: str | Path | Pt2Archive,
    *,
    rcut: float | None = None,
    species: typing.Sequence[str] | None = None,
    architecture: str = "pt2-edge-mlip",
    trace_n_atoms: int | None = None,
    trace_n_edges: int | None = None,
    edge_dtype: str = "float32",
    include_src_idx: bool = True,
    weight_min_elements: int = 1,
    training_level: str = "",
    auto_tabulate_radial_rcut: float | None = None,
    auto_tabulate_spline_step: float = 0.01,
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
    extra_metadata: dict[str, typing.Any] | None = None,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a ``torch.export.save`` edge-graph MLIP ``.pt2`` / ``.pte`` into dynamic ``(N, E)`` TensorIR."""
    archive = load_pt2_archive(source)
    embedded_meta = archive.read_extra_json("metadata.json") or {}

    resolved_rcut = rcut if rcut is not None else embedded_meta.get("rcut")
    if resolved_rcut is None:
        raise ValueError(
            "trace_pt2_edge_mlip requires `rcut` (either passed explicitly or "
            "embedded in extra/metadata.json under key 'rcut')"
        )
    resolved_species = (
        species
        if species is not None
        else (embedded_meta.get("type_map") or embedded_meta.get("species"))
    )
    if resolved_species is None:
        raise ValueError(
            "trace_pt2_edge_mlip requires `species` (either passed explicitly or "
            "embedded in extra/metadata.json under key 'type_map' or 'species')"
        )

    user_specs = [s for s in archive.graph.input_specs if s.kind == "user_input"]
    arity = len(user_specs)
    if arity not in (4, 6):
        raise ValueError(
            f"PT2 edge-MLIP archive expects {arity} user inputs "
            f"({[s.arg_name for s in user_specs]}); expected 4 "
            "(edge_vec, dst_idx, src_idx, dst_type) or 6 "
            "(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)."
        )

    # Auto-pick prime trace dimensions that avoid ALL concrete static dimensions
    # in the archive (weights, constants, and tensor_values) so TensorIR CSE never
    # conflates a static hidden width with dynamic N or E.
    static_dims: set[int] = {len(resolved_species)}
    for arr in (*archive.weights.values(), *archive.constants.values()):
        static_dims.update(int(d) for d in arr.shape)
    for tmeta in archive.graph.tensor_values.values():
        for sz in tmeta.sizes:
            if isinstance(sz, int):
                static_dims.add(sz)
    auto_n = (
        trace_n_atoms
        if trace_n_atoms is not None
        else pick_distinct_prime(static_dims, min_val=7)
    )
    auto_e = (
        trace_n_edges
        if trace_n_edges is not None
        else pick_distinct_prime(static_dims | {auto_n}, min_val=17)
    )

    species_tuple, rc, n_tr, e_tr = validate_edge_mlip_config(
        species=resolved_species,
        rcut=float(resolved_rcut),
        edge_dtype=edge_dtype,
        trace_n_atoms=auto_n,
        trace_n_edges=auto_e,
    )
    n_species = len(species_tuple)

    tracer, edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e = (
        init_edge_mlip_tracer(
            n_tr=n_tr,
            e_tr=e_tr,
            n_species=n_species,
            edge_dtype=edge_dtype,
            weight_min_elements=weight_min_elements,
        )
    )

    sym_args = (
        [edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e]
        if arity == 6
        else [edge_vec, dst_idx, src_idx, dst_type]
    )

    with tracer.activate():
        zero_e = tracer.sum(edge_vec, axis=-1) * tracer.asarray(0.0, dtype=edge_dtype)
        zero_n = tracer.scatter_add(
            tracer.zeros((n_tr,), dtype=edge_dtype), dst_idx, zero_e, axis=0
        )
        lowerer = Pt2Lowerer(
            archive,
            tracer,
            default_float_dtype=edge_dtype,
            float_dtype_override=edge_dtype,
            custom_op_handlers=custom_op_handlers,
            sym_zero_anchors=(zero_e, zero_n),
        )
        # Bind symbolic dim names from ExportedProgram tensor_values ("s0", "s1", ...)
        # directly to zero_e (inputs 0,1,2,4,5) and zero_n (input 3: dst_type).
        for idx_pos, uspec in enumerate(user_specs):
            if uspec.arg_name is None:
                continue
            tmeta = archive.graph.tensor_values.get(uspec.arg_name)
            if tmeta is None or not tmeta.sizes:
                continue
            dim0 = tmeta.sizes[0]
            if isinstance(dim0, str):
                lowerer._sym_name_to_anchor[dim0] = zero_n if idx_pos == 3 else zero_e
        out_list = lowerer.run(sym_args)

    out: typing.Any = out_list[0] if len(out_list) == 1 else tuple(out_list)

    def _ensure(
        tr: ArrayApiTracer, x: typing.Any, *, dtype: str | None = None
    ) -> SymbolicArray:
        return lowerer.as_symbolic(x, dtype=dtype)

    merged_meta = dict(embedded_meta)
    if extra_metadata:
        merged_meta.update(extra_metadata)

    return finalize_edge_mlip_program(
        tracer,
        out,
        ensure_sym=_ensure,
        framework_label="PT2 ExportedProgram",
        edge_dtype=edge_dtype,
        include_src_idx=include_src_idx,
        auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        auto_tabulate_spline_step=auto_tabulate_spline_step,
        architecture=architecture,
        species_tuple=species_tuple,
        rcut=rc,
        training_level=training_level,
        extra_metadata=merged_meta or None,
    )
