"""Core TensorFlow ``GraphDef`` -> TensorIR lowering via :class:`ArrayApiTracer`.

Translates frozen TensorFlow ``.pb`` graphs (and TF2 ``ConcreteFunction``
``GraphDef``s) directly into symbolic dynamic-shape TensorIR without requiring
TensorFlow or ``google.protobuf`` at runtime.

Pure-constant subgraphs (including shape expressions such as
``Shape -> StridedSlice -> Pack`` and static weight networks such as
type-embedding MLPs) are folded eagerly in NumPy while dynamic symbolic tensors
are lowered onto :class:`~generative_compiler.array_api.tracer.ArrayApiTracer`
with automatic externalization of model weights into ``weights.bin``.
"""

from __future__ import annotations

import math
import re
import string
import typing

import numpy as np

from ..array_api import namespace as array_ns
from ..array_api import standard_2025 as array_std
from ..array_api.array import SymbolicArray
from ..array_api.tracer import ArrayApiTracer, _is_int64_like
from .proto import (
    TfAttrValue,
    TfDataType,
    TfFunctionDef,
    TfGraphDef,
    TfNodeDef,
    load_graph_def,
    parse_tensor_name,
    tf_dtype_to_ir_str,
)

CustomOpHandler = typing.Callable[
    ["TfGraphDefLowerer", TfNodeDef, list[typing.Any]],
    typing.Any,
]

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)

SUPPORTED_TF_OPS: frozenset[str] = frozenset(
    {
        "Abs",
        "Acos",
        "Acosh",
        "Add",
        "AddN",
        "AddV2",
        "All",
        "Any",
        "Asin",
        "Asinh",
        "Atan",
        "Atan2",
        "Atanh",
        "BatchMatMul",
        "BatchMatMulV2",
        "BiasAdd",
        "BroadcastTo",
        "Cast",
        "Ceil",
        "CheckNumerics",
        "ClipByValue",
        "Concat",
        "ConcatV2",
        "Const",
        "Cos",
        "Cosh",
        "Div",
        "DivNoNan",
        "Einsum",
        "Elu",
        "EnsureShape",
        "Equal",
        "Erf",
        "Erfc",
        "Exp",
        "ExpandDims",
        "Expm1",
        "Fill",
        "Floor",
        "FloorDiv",
        "FloorMod",
        "Gather",
        "GatherV2",
        "Gelu",
        "GeluCustom",
        "Greater",
        "GreaterEqual",
        "Identity",
        "IdentityN",
        "LeakyRelu",
        "Less",
        "LessEqual",
        "Log",
        "Log1p",
        "LogSoftmax",
        "LogicalAnd",
        "LogicalNot",
        "LogicalOr",
        "MatMul",
        "Max",
        "Maximum",
        "Mean",
        "Min",
        "Minimum",
        "Mul",
        "MulNoNan",
        "Neg",
        "NoOp",
        "NotEqual",
        "OneHot",
        "OnesLike",
        "Pack",
        "Pad",
        "PadV2",
        "PartitionedCall",
        "Placeholder",
        "Pow",
        "PreventGradient",
        "Prod",
        "Range",
        "Rank",
        "RealDiv",
        "Reciprocal",
        "Relu",
        "Relu6",
        "Reshape",
        "Rsqrt",
        "SegmentMax",
        "SegmentSum",
        "Select",
        "SelectV2",
        "Shape",
        "Sigmoid",
        "Sign",
        "Sin",
        "Sinh",
        "Size",
        "Slice",
        "Snapshot",
        "Softmax",
        "Softplus",
        "Softsign",
        "Split",
        "SplitV",
        "Sqrt",
        "Square",
        "SquaredDifference",
        "Squeeze",
        "StatefulPartitionedCall",
        "StopGradient",
        "StridedSlice",
        "Sub",
        "Sum",
        "Tan",
        "Tanh",
        "Tile",
        "Transpose",
        "Unpack",
        "UnsortedSegmentMax",
        "UnsortedSegmentSum",
        "ZerosLike",
    }
)


def inspect_unsupported_ops(
    graph_source: TfGraphDef | bytes | bytearray | str | typing.Any,
    output_names: typing.Sequence[str] | str,
    *,
    input_names: typing.AbstractSet[str] = frozenset(),
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
    node_overrides: typing.Mapping[str, typing.Any] | None = None,
) -> dict[str, list[str]]:
    """Return ``{op_name: [node_names...]}`` for unsupported ops reachable from ``output_names``.

    Performs dead-code pruning from ``output_names`` (stopping at bound
    ``input_names`` and ``node_overrides``) so callers can validate custom-op
    coverage up front before lowering.
    """
    graph = load_graph_def(graph_source)
    outs_list = [output_names] if isinstance(output_names, str) else list(output_names)
    stop_nodes = {parse_tensor_name(k)[0] for k in input_names} | {
        parse_tensor_name(k)[0] for k in (node_overrides or {})
    }
    supported = SUPPORTED_TF_OPS | set(custom_op_handlers or {})

    def _scan_graph(
        cur_graph: TfGraphDef,
        cur_outputs: list[str],
        cur_stops: set[str],
        visited_fns: set[str],
    ) -> None:
        ordered = cur_graph.prune_to_outputs(cur_outputs, stop_nodes=cur_stops)
        for node in ordered:
            if node.name in cur_stops:
                continue
            if node.op not in supported:
                missing.setdefault(node.op, []).append(node.name)
            elif node.op in ("PartitionedCall", "StatefulPartitionedCall"):
                fn_name, _ = _extract_func_attr(node)
                if fn_name and fn_name not in visited_fns:
                    fn_def = cur_graph.functions.get(fn_name)
                    if fn_def is not None:
                        visited_fns.add(fn_name)
                        sub_g, sub_outs = _build_function_subgraph(
                            fn_def, {}, cur_graph.functions
                        )
                        _scan_graph(
                            sub_g,
                            sub_outs,
                            set(fn_def.input_args),
                            visited_fns,
                        )

    missing: dict[str, list[str]] = {}
    _scan_graph(graph, outs_list, stop_nodes, set())
    return missing


def _extract_func_attr(node: TfNodeDef) -> tuple[str, dict[str, TfAttrValue]]:
    av = node.attrs.get("f")
    if av is None or av.kind != "func":
        return "", {}
    if isinstance(av.value, str):
        return av.value, {}
    fn_name, call_attrs = av.value
    return str(fn_name), dict(call_attrs)


def _normalize_fn_tensor_ref(
    raw: str, out_arg_index: typing.Mapping[tuple[str, str], int]
) -> str:
    parts = raw.split(":")
    if len(parts) == 3 and parts[2].isascii() and parts[2].isdigit():
        node_nm, out_arg, sub_idx = parts[0], parts[1], int(parts[2])
        base_idx = out_arg_index.get((node_nm, out_arg))
        if base_idx is not None:
            return f"{node_nm}:{base_idx + sub_idx}"
        return f"{node_nm}:{sub_idx}"
    return raw


def _build_function_subgraph(
    fn_def: TfFunctionDef,
    call_attrs: typing.Mapping[str, TfAttrValue],
    functions: dict[str, TfFunctionDef],
) -> tuple[TfGraphDef, list[str]]:
    """Build a standalone :class:`TfGraphDef` for ``fn_def`` with input stubs and resolved attrs."""
    # Map (node_name, out_arg) -> positional offset for multi-arg FunctionDef nodes.
    out_arg_index: dict[tuple[str, str], int] = {}
    arg_order_by_node: dict[str, list[str]] = {}
    for nd in fn_def.nodes:
        for raw in nd.inputs:
            parts = raw.split(":")
            if len(parts) == 3:
                lst = arg_order_by_node.setdefault(parts[0], [])
                if parts[1] not in lst:
                    lst.append(parts[1])
    for raw_ret in fn_def.ret.values():
        parts = raw_ret.split(":")
        if len(parts) == 3:
            lst = arg_order_by_node.setdefault(parts[0], [])
            if parts[1] not in lst:
                lst.append(parts[1])
    for nd_nm, args in arg_order_by_node.items():
        for pos, a_nm in enumerate(args):
            out_arg_index[(nd_nm, a_nm)] = pos

    stub_nodes: list[TfNodeDef] = [
        TfNodeDef(name=arg, op="Placeholder") for arg in fn_def.input_args
    ]
    remapped_nodes: list[TfNodeDef] = list(stub_nodes)
    for fn_node in fn_def.nodes:
        fixed_inps = tuple(
            _normalize_fn_tensor_ref(raw, out_arg_index) for raw in fn_node.inputs
        )
        resolved_attrs: dict[str, TfAttrValue] = {}
        for k, av in fn_node.attrs.items():
            if av.kind == "placeholder" and av.value in call_attrs:
                resolved_attrs[k] = call_attrs[av.value]
            else:
                resolved_attrs[k] = av
        remapped_nodes.append(
            TfNodeDef(
                name=fn_node.name,
                op=fn_node.op,
                inputs=fixed_inps,
                control_inputs=fn_node.control_inputs,
                device=fn_node.device,
                attrs=resolved_attrs,
            )
        )
    sub_outputs = [
        _normalize_fn_tensor_ref(fn_def.ret[out_arg], out_arg_index)
        for out_arg in fn_def.output_args
    ]
    return TfGraphDef(nodes=tuple(remapped_nodes), functions=functions), sub_outputs


def _sanitize_ir_name(raw: str, used: set[str]) -> str:
    """Map an arbitrary TF node name (e.g. ``'import/x'``) to a unique valid Python identifier."""
    clean = re.sub(r"[^0-9A-Za-z_]", "_", raw)
    if not clean or clean[0].isdigit():
        clean = f"tf_{clean}"
    cand = clean
    suffix = 1
    while cand in used:
        cand = f"{clean}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _canonicalize_einsum(
    equation: str, shapes: typing.Sequence[tuple[int, ...]]
) -> str:
    """Expand ``'...'`` ellipses and implicit outputs into explicit ASCII ``lhs->rhs``."""
    eq = equation.replace(" ", "")
    has_arrow = "->" in eq
    if has_arrow:
        lhs_raw, rhs_raw = eq.split("->", 1)
    else:
        lhs_raw, rhs_raw = eq, ""
    terms = lhs_raw.split(",")
    if len(terms) != len(shapes):
        raise ValueError(
            f"Einsum equation {equation!r} expects {len(terms)} operands, got {len(shapes)}"
        )
    used_letters = {ch for ch in eq if ch in string.ascii_letters}
    free_letters = [ch for ch in string.ascii_letters if ch not in used_letters]

    # Determine broadcast ellipsis rank across operands.
    ell_ndim = 0
    for term, shp in zip(terms, shapes, strict=True):
        if "..." in term:
            fixed = len(term) - 3
            ell_ndim = max(ell_ndim, len(shp) - fixed)
    if len(free_letters) < ell_ndim:
        raise ValueError(f"Einsum equation {equation!r} exceeds available ASCII labels")
    ell_labels = "".join(free_letters[:ell_ndim])

    expanded_terms: list[str] = []
    for term, shp in zip(terms, shapes, strict=True):
        if "..." in term:
            need = len(shp) - (len(term) - 3)
            # Right-align broadcast ellipsis labels.
            sub = ell_labels[ell_ndim - need :] if need > 0 else ""
            expanded_terms.append(term.replace("...", sub, 1))
        else:
            expanded_terms.append(term)

    if has_arrow:
        rhs = rhs_raw.replace("...", ell_labels, 1) if "..." in rhs_raw else rhs_raw
    else:
        counts: dict[str, int] = {}
        for t in expanded_terms:
            for ch in t:
                counts[ch] = counts.get(ch, 0) + 1
        non_ell = sorted(
            ch for ch, c in counts.items() if c == 1 and ch not in ell_labels
        )
        rhs = ell_labels + "".join(non_ell)
    return ",".join(expanded_terms) + "->" + rhs


def _is_symbolic(val: typing.Any) -> bool:
    return isinstance(val, SymbolicArray) or (
        not isinstance(
            val, (np.ndarray, np.generic, int, float, bool, str, bytes, type(None))
        )
        and hasattr(val, "__array_namespace__")
    )


def _as_np(val: typing.Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val
    return np.asarray(val)


def static_int_scalar(val: typing.Any) -> int:
    """Extract a concrete Python ``int`` from a scalar constant or 1-element array."""
    if _is_symbolic(val):
        raise TypeError(
            f"Expected a static integer value during GraphDef lowering, got symbolic {type(val).__name__}"
        )
    arr = np.asarray(val)
    if arr.size != 1:
        raise ValueError(f"Expected scalar integer, got shape {arr.shape}")
    return int(arr.reshape(()).item())


_static_int = static_int_scalar


def _static_int_tuple(val: typing.Any) -> tuple[int, ...]:
    if _is_symbolic(val):
        raise TypeError(
            f"Expected a static integer sequence during GraphDef lowering, got symbolic {type(val).__name__}"
        )
    arr = np.asarray(val)
    if arr.ndim == 0:
        return (int(arr.item()),)
    return tuple(int(v) for v in arr.ravel().tolist())


def _normalize_axis(axis: int, ndim: int) -> int:
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if ax < 0 or ax >= ndim:
        raise ValueError(f"Axis {axis} out of range for rank-{ndim} tensor")
    return ax


def _normalize_axes(axes: typing.Sequence[int], ndim: int) -> tuple[int, ...]:
    return tuple(_normalize_axis(a, ndim) for a in axes)


def resolve_reshape_shape(target: tuple[int, ...], total_size: int) -> tuple[int, ...]:
    """Resolve a TensorFlow ``Reshape`` target shape containing at most one ``-1``."""
    unknown_idx: int | None = None
    known_prod = 1
    out = list(target)
    for idx, d in enumerate(out):
        if d == -1:
            if unknown_idx is not None:
                raise ValueError(f"Reshape target has multiple -1 dims: {target}")
            unknown_idx = idx
        elif d < 0:
            raise ValueError(f"Invalid negative reshape dim {d} in {target}")
        else:
            known_prod *= d
    if unknown_idx is not None:
        if known_prod == 0 or total_size % known_prod != 0:
            raise ValueError(
                f"Cannot reshape size {total_size} into target shape {target}"
            )
        out[unknown_idx] = total_size // known_prod
    return tuple(out)


_resolve_reshape_shape = resolve_reshape_shape


def _build_strided_slice_spec(
    in_shape: tuple[int, ...],
    begin: tuple[int, ...],
    end: tuple[int, ...],
    strides: tuple[int, ...],
    *,
    begin_mask: int,
    end_mask: int,
    ellipsis_mask: int,
    new_axis_mask: int,
    shrink_axis_mask: int,
) -> tuple[typing.Any, ...]:
    """Translate TensorFlow ``StridedSlice`` bitmasks into a NumPy/tracer index tuple."""
    n_spec = len(begin)
    if len(end) != n_spec or len(strides) != n_spec:
        raise ValueError(
            f"StridedSlice begin/end/strides length mismatch: {begin}, {end}, {strides}"
        )

    # Count non-new-axis, non-ellipsis specs to determine how many axes an ellipsis spans.
    has_ellipsis = False
    n_consumed = 0
    for i in range(n_spec):
        if ellipsis_mask & (1 << i):
            if has_ellipsis:
                raise ValueError("StridedSlice supports at most one ellipsis")
            has_ellipsis = True
        elif not (new_axis_mask & (1 << i)):
            n_consumed += 1

    ndim = len(in_shape)
    if n_consumed > ndim:
        raise ValueError(
            f"StridedSlice consumes {n_consumed} axes from rank-{ndim} tensor"
        )
    ellipsis_span = ndim - n_consumed if has_ellipsis else 0

    indices: list[typing.Any] = []
    in_axis = 0
    for i in range(n_spec):
        bit = 1 << i
        if ellipsis_mask & bit:
            for _ in range(ellipsis_span):
                indices.append(slice(None))
                in_axis += 1
            continue
        if new_axis_mask & bit:
            indices.append(None)
            continue
        stride = int(strides[i])
        if stride == 0:
            raise ValueError("StridedSlice stride must be non-zero")
        dim_len = in_shape[in_axis]
        if shrink_axis_mask & bit:
            if begin_mask & bit:
                idx = 0 if stride > 0 else dim_len - 1
            else:
                idx = int(begin[i])
                if idx < 0:
                    idx += dim_len
            if idx < 0 or idx >= dim_len:
                raise IndexError(
                    f"StridedSlice shrink index {begin[i]} out of range for axis size {dim_len}"
                )
            indices.append(idx)
            in_axis += 1
            continue
        b: int | None = None if (begin_mask & bit) else int(begin[i])
        e: int | None = None if (end_mask & bit) else int(end[i])
        if stride == 1:
            if b == 0:
                b = None
            if e == dim_len:
                e = None
            indices.append(slice(b, e))
        else:
            indices.append(slice(b, e, stride))
        in_axis += 1

    while in_axis < ndim:
        indices.append(slice(None))
        in_axis += 1
    return tuple(indices)


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _np_select_v1(cond: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = np.asarray(cond, dtype=bool)
    if c.ndim == 1 and x.ndim > 1 and c.shape[0] == x.shape[0]:
        c = c.reshape((c.shape[0],) + (1,) * (x.ndim - 1))
    return np.where(c, x, y)


class TfGraphDefLowerer:
    """Topological ``TfGraphDef`` -> TensorIR lowerer backed by :class:`ArrayApiTracer`.

    Parameters
    ----------
    graph
        Decoded :class:`TfGraphDef` (or any source accepted by :func:`load_graph_def`).
    tracer
        Active :class:`ArrayApiTracer` that constructs TensorIR nodes and
        collects externalized static weight arrays in ``tracer.weights``.
    default_float_dtype
        Fallback floating dtype when an op does not declare one explicitly.
    float_dtype_override
        Optional ``"float32"`` or ``"float64"`` override. When set, all
        floating constants, casts, and operations are coerced to this precision
        (e.g. lowering a ``float64`` frozen ``.pb`` cleanly into ``float32``
        CUDA kernels, or vice versa). When ``None``, the graph's native float
        precisions are preserved.
    custom_op_handlers
        Optional mapping from TensorFlow op name (e.g. ``"ProdEnvMatAMix"``)
        to a callable ``handler(lowerer, node, inputs) -> value | Sequence[value]``.
    node_overrides
        Optional mapping from TensorFlow node name to either a pre-bound value
        (or sequence of output values) or a callable ``fn(lowerer, node)``.
        Nodes present in ``node_overrides`` act as graph cut points whose
        upstream dependencies are not traversed.
    sym_zero_anchors
        Optional 1D symbolic zero arrays carrying dynamic axes (e.g. ``(E,)``,
        ``(N,)``) so dynamic ``Fill`` / ``UnsortedSegmentSum`` buffers inherit
        symbolic dimensions rather than freezing to static constants.
    """

    def __init__(
        self,
        graph: TfGraphDef | bytes | bytearray | typing.Any,
        tracer: ArrayApiTracer,
        *,
        default_float_dtype: str = "float32",
        float_dtype_override: str | None = None,
        custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
        node_overrides: typing.Mapping[str, typing.Any] | None = None,
        sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
    ) -> None:
        self.graph: TfGraphDef = load_graph_def(graph)
        self.tracer = tracer
        self.default_float_dtype = default_float_dtype
        if float_dtype_override not in (None, "float32", "float64"):
            raise ValueError(
                f"float_dtype_override must be None, 'float32', or 'float64', "
                f"got {float_dtype_override!r}"
            )
        self.float_dtype_override = float_dtype_override
        self.custom_op_handlers: dict[str, CustomOpHandler] = dict(
            custom_op_handlers or {}
        )
        self.node_overrides: dict[str, typing.Any] = {
            parse_tensor_name(k)[0]: v for k, v in (node_overrides or {}).items()
        }
        self._zero_anchor_by_extent: dict[int, SymbolicArray] = {}
        for anchor in sym_zero_anchors:
            if isinstance(anchor, SymbolicArray) and anchor.ndim == 1:
                self._zero_anchor_by_extent.setdefault(int(anchor.shape[0]), anchor)
        self._values: dict[str, list[typing.Any]] = {}

    # ------------------------------------------------------------------
    # Public helpers (also useful inside custom_op_handlers)
    # ------------------------------------------------------------------
    def resolve_float_dtype(self, dtype: str | None = None) -> str:
        """Apply ``float_dtype_override`` if configured."""
        if self.float_dtype_override is not None and dtype in (
            None,
            "float32",
            "float64",
        ):
            return self.float_dtype_override
        return dtype if dtype is not None else self.default_float_dtype

    def coerce_np_array(self, arr: np.ndarray) -> np.ndarray:
        """Coerce a static NumPy array's float precision when ``float_dtype_override`` is set."""
        if self.float_dtype_override is not None and np.issubdtype(
            arr.dtype, np.floating
        ):
            target = (
                np.float64 if self.float_dtype_override == "float64" else np.float32
            )
            return np.asarray(arr, dtype=target)
        return arr

    def as_symbolic(
        self, val: typing.Any, *, dtype: str | None = None
    ) -> SymbolicArray:
        """Convert a static array/scalar or symbolic value to a :class:`SymbolicArray`."""
        tr = self.tracer
        if isinstance(val, SymbolicArray):
            if dtype is not None:
                eff = self.resolve_float_dtype(dtype)
                if val.dtype != eff:
                    return tr.astype(val, eff)
            return val
        if _is_symbolic(val):
            sym = tr._as_vibe(val)
            if dtype is not None:
                eff = self.resolve_float_dtype(dtype)
                if sym.dtype != eff:
                    return tr.astype(sym, eff)
            return sym
        arr = self.coerce_np_array(_as_np(val))
        if dtype is None:
            if arr.dtype == np.bool_:
                eff_dt = "bool"
            elif np.issubdtype(arr.dtype, np.integer):
                eff_dt = "int64"
            elif arr.dtype == np.complex128:
                eff_dt = "complex128"
            elif arr.dtype == np.complex64:
                eff_dt = "complex64"
            elif arr.dtype == np.float64:
                eff_dt = self.resolve_float_dtype("float64")
            elif np.issubdtype(arr.dtype, np.floating):
                eff_dt = self.resolve_float_dtype("float32")
            else:
                eff_dt = self.resolve_float_dtype(self.default_float_dtype)
        else:
            eff_dt = self.resolve_float_dtype(dtype)
        return tr.asarray(arr, dtype=eff_dt)

    def make_dynamic_zeros(self, shape: tuple[int, ...], dtype: str) -> SymbolicArray:
        """Construct a zero buffer that preserves dynamic symbolic axes when available."""
        tr = self.tracer
        eff_dt = self.resolve_float_dtype(dtype)
        base = tr.zeros(shape, dtype=eff_dt)
        if not self._zero_anchor_by_extent or eff_dt not in ("float32", "float64"):
            return base
        for ax, ext in enumerate(shape):
            anchor = self._zero_anchor_by_extent.get(int(ext))
            if anchor is not None:
                a_dt = tr.astype(anchor, eff_dt) if anchor.dtype != eff_dt else anchor
                view_shape = tuple(
                    int(ext) if i == ax else 1 for i in range(len(shape))
                )
                base = base + tr.reshape(a_dt, view_shape)
        return base

    def get_tensor(self, tensor_spec: str) -> typing.Any:
        """Retrieve an already-lowered tensor value by ``'node'`` or ``'node:idx'``."""
        name, idx = parse_tensor_name(tensor_spec)
        outs = self._values.get(name)
        if outs is None:
            raise KeyError(f"Tensor {tensor_spec!r} has not been lowered yet")
        if idx >= len(outs):
            raise IndexError(
                f"Output index {idx} out of range for node {name!r} "
                f"(produced {len(outs)} output(s))"
            )
        return outs[idx]

    # ------------------------------------------------------------------
    # Graph execution
    # ------------------------------------------------------------------
    def run(
        self,
        inputs: typing.Mapping[str, typing.Any],
        output_names: typing.Sequence[str],
    ) -> list[typing.Any]:
        """Lower the subgraph reachable from ``output_names`` and return lowered outputs."""
        self._values.clear()
        bound: dict[str, typing.Any] = {}
        for k, v in inputs.items():
            name, _ = parse_tensor_name(k)
            bound[name] = v

        stop_nodes = set(bound) | set(self.node_overrides)
        ordered = self.graph.prune_to_outputs(output_names, stop_nodes=stop_nodes)

        supported = SUPPORTED_TF_OPS | set(self.custom_op_handlers)
        unsupported: dict[str, list[str]] = {}
        for node in ordered:
            if node.name not in stop_nodes and node.op not in supported:
                unsupported.setdefault(node.op, []).append(node.name)
        if unsupported:
            detail = ", ".join(
                f"{op} ({len(names)}x, e.g. {names[0]!r})"
                for op, names in sorted(unsupported.items())
            )
            raise NotImplementedError(
                f"Unsupported TensorFlow op(s) in reachable subgraph: {detail}. "
                "Register domain handlers via custom_op_handlers={op: fn} or "
                "cut points via node_overrides={node_name: fn}."
            )

        for node in ordered:
            if node.name in self.node_overrides:
                ov = self.node_overrides[node.name]
                res = ov(self, node) if callable(ov) else ov
                self._store(node.name, res)
                continue
            if node.name in bound:
                self._store(node.name, bound[node.name])
                continue
            in_vals = [self.get_tensor(inp) for inp in node.inputs]
            if node.op in self.custom_op_handlers:
                res = self.custom_op_handlers[node.op](self, node, in_vals)
            else:
                res = self._lower_node(node, in_vals)
            self._store(node.name, res)

        return [self.get_tensor(out) for out in output_names]

    def _store(self, name: str, result: typing.Any) -> None:
        if isinstance(result, (list, tuple)):
            self._values[name] = list(result)
        else:
            self._values[name] = [result]

    # ------------------------------------------------------------------
    # Standard TensorFlow op lowering
    # ------------------------------------------------------------------
    def _lower_node(self, node: TfNodeDef, invals: list[typing.Any]) -> typing.Any:
        op = node.op
        tr = self.tracer

        # --- Constants & passthroughs ---
        if op == "Const":
            tensor = node.attr_tensor("value")
            if tensor is None:
                raise ValueError(f"Const node {node.name!r} is missing 'value' tensor")
            return self.coerce_np_array(tensor)

        if op == "Placeholder":
            raise KeyError(
                f"Unbound TensorFlow Placeholder {node.name!r}; pass it in inputs="
            )

        if op in (
            "Identity",
            "Snapshot",
            "CheckNumerics",
            "EnsureShape",
            "PreventGradient",
        ):
            return invals[0]

        if op == "IdentityN":
            return list(invals)

        if op == "NoOp":
            return None

        if op == "StopGradient":
            x = invals[0]
            return tr.stop_gradient(self.as_symbolic(x)) if _is_symbolic(x) else x

        # --- Embedded FunctionDef calls (TF2 ConcreteFunction) ---
        if op in ("PartitionedCall", "StatefulPartitionedCall"):
            return self._lower_function_call(node, invals)

        # --- Metadata / shape queries (always concrete at trace time) ---
        if op == "Shape":
            x = invals[0]
            out_t = node.attr_type("out_type", TfDataType.DT_INT32)
            np_dt = np.int64 if out_t == TfDataType.DT_INT64 else np.int32
            return np.asarray(x.shape, dtype=np_dt)

        if op == "Size":
            x = invals[0]
            out_t = node.attr_type("out_type", TfDataType.DT_INT32)
            np_dt = np.int64 if out_t == TfDataType.DT_INT64 else np.int32
            return np.asarray(int(math.prod(x.shape)), dtype=np_dt)

        if op == "Rank":
            x = invals[0]
            return np.asarray(len(x.shape), dtype=np.int32)

        if op == "Range":
            t_idx = node.attr_type("Tidx", TfDataType.DT_INVALID)
            if t_idx in (
                TfDataType.DT_FLOAT,
                TfDataType.DT_DOUBLE,
                TfDataType.DT_HALF,
            ) or any(np.issubdtype(_as_np(v).dtype, np.floating) for v in invals[:3]):
                start_f = float(_as_np(invals[0]).reshape(()).item())
                limit_f = float(_as_np(invals[1]).reshape(()).item())
                delta_f = float(_as_np(invals[2]).reshape(()).item())
                ir_dt = self.resolve_float_dtype(
                    "float64" if t_idx == TfDataType.DT_DOUBLE else "float32"
                )
                np_dt = np.float64 if ir_dt == "float64" else np.float32
                return np.arange(start_f, limit_f, delta_f, dtype=np_dt)
            start = _static_int(invals[0])
            limit = _static_int(invals[1])
            delta = _static_int(invals[2])
            np_dt_i = np.int64 if t_idx == TfDataType.DT_INT64 else np.int32
            return np.arange(start, limit, delta, dtype=np_dt_i)

        # --- Creation ops ---
        if op in ("ZerosLike", "OnesLike"):
            x = invals[0]
            fill_val = 0 if op == "ZerosLike" else 1
            if not _is_symbolic(x):
                arr = _as_np(x)
                return np.zeros_like(arr) if fill_val == 0 else np.ones_like(arr)
            dt = getattr(x, "dtype", self.default_float_dtype)
            if dt == "int64":
                return np.full(x.shape, fill_val, dtype=np.int64)
            if fill_val == 0:
                return tr.zeros_like(x)
            return tr.ones_like(x)

        if op == "Fill":
            dims = _static_int_tuple(invals[0])
            val = invals[1]
            if not _is_symbolic(val):
                val_np = self.coerce_np_array(_as_np(val))
                scalar = val_np.reshape(()).item()
                if (
                    np.issubdtype(val_np.dtype, np.floating)
                    and scalar == 0.0
                    and any(int(d) in self._zero_anchor_by_extent for d in dims)
                ):
                    ir_dt = "float64" if val_np.dtype == np.float64 else "float32"
                    return self.make_dynamic_zeros(dims, ir_dt)
                return np.full(dims, scalar, dtype=val_np.dtype)
            v_sym = self.as_symbolic(val)
            if v_sym.ndim == 0:
                v_sym = tr.reshape(v_sym, (1,) * len(dims))
            return tr.broadcast_to(v_sym, dims)

        # --- Pure-static NumPy fast path for remaining standard ops ---
        if all(not _is_symbolic(v) for v in invals):
            static_res = self._try_eval_static(node, [_as_np(v) for v in invals])
            if static_res is not _NOT_HANDLED:
                return static_res

        # --- Shape / view / slicing / concatenation ops ---
        if op == "Reshape":
            x = invals[0]
            raw_shape = _static_int_tuple(invals[1])
            target = _resolve_reshape_shape(raw_shape, int(math.prod(x.shape)))
            return tr.reshape(x, target)

        if op == "ExpandDims":
            x = invals[0]
            axis = _static_int(invals[1])
            if axis < 0:
                axis += len(x.shape) + 1
            return tr.expand_dims(x, axis=axis)

        if op == "Squeeze":
            x = invals[0]
            sq = tuple(int(a) for a in node.attr_list("squeeze_dims"))
            if not sq:
                sq = tuple(i for i, d in enumerate(x.shape) if d == 1)
            else:
                sq = _normalize_axes(sq, len(x.shape))
            return tr.squeeze(x, axis=sq) if sq else x

        if op == "Transpose":
            x = self.as_symbolic(invals[0])
            perm = _normalize_axes(_static_int_tuple(invals[1]), x.ndim)
            return tr.permute_dims(x, perm)

        if op == "Tile":
            x = invals[0]
            reps = _static_int_tuple(invals[1])
            return tr.tile(x, reps)

        if op == "BroadcastTo":
            x = self.as_symbolic(invals[0])
            shape = _static_int_tuple(invals[1])
            return tr.broadcast_to(x, shape)

        if op == "Slice":
            x = invals[0]
            begin = _static_int_tuple(invals[1])
            size = _static_int_tuple(invals[2])
            slices: list[slice] = []
            for b, sz, dim in zip(begin, size, x.shape, strict=True):
                end = dim if sz == -1 else b + sz
                s_b = None if b == 0 else b
                s_e = None if end == dim else end
                slices.append(slice(s_b, s_e))
            return x[tuple(slices)]

        if op == "StridedSlice":
            x = invals[0]
            begin = _static_int_tuple(invals[1])
            end = _static_int_tuple(invals[2])
            strides = _static_int_tuple(invals[3])
            spec = _build_strided_slice_spec(
                tuple(x.shape),
                begin,
                end,
                strides,
                begin_mask=node.attr_i("begin_mask", 0),
                end_mask=node.attr_i("end_mask", 0),
                ellipsis_mask=node.attr_i("ellipsis_mask", 0),
                new_axis_mask=node.attr_i("new_axis_mask", 0),
                shrink_axis_mask=node.attr_i("shrink_axis_mask", 0),
            )
            return x[spec]

        if op in ("ConcatV2", "Concat"):
            if op == "ConcatV2":
                vals = invals[:-1]
                axis = _static_int(invals[-1])
            else:
                axis = _static_int(invals[0])
                vals = invals[1:]
            if len(vals) == 1:
                return vals[0]
            sym_vals = [self.as_symbolic(v) for v in vals]
            ax = _normalize_axis(axis, sym_vals[0].ndim)
            return tr.concat(sym_vals, axis=ax)

        if op == "Pack":
            axis = node.attr_i("axis", 0)
            sym_vals = [self.as_symbolic(v) for v in invals]
            if axis < 0:
                axis += sym_vals[0].ndim + 1
            return tr.stack(sym_vals, axis=axis)

        if op == "Unpack":
            x = invals[0]
            axis = _normalize_axis(node.attr_i("axis", 0), len(x.shape))
            num = node.attr_i("num", x.shape[axis])
            outs: list[typing.Any] = []
            for i in range(num):
                idx: list[slice | int] = [slice(None)] * len(x.shape)
                idx[axis] = i
                outs.append(x[tuple(idx)])
            return outs

        if op == "Split":
            axis = _normalize_axis(_static_int(invals[0]), len(invals[1].shape))
            x = invals[1]
            num_split = node.attr_i("num_split", 1)
            dim = x.shape[axis]
            if dim % num_split != 0:
                raise ValueError(f"Split cannot divide axis size {dim} by {num_split}")
            step = dim // num_split
            return self._slice_splits(x, axis, (step,) * num_split)

        if op == "SplitV":
            x = invals[0]
            raw_splits = list(_static_int_tuple(invals[1]))
            axis = _normalize_axis(_static_int(invals[2]), len(x.shape))
            dim = x.shape[axis]
            neg = [i for i, s in enumerate(raw_splits) if s == -1]
            if len(neg) == 1:
                known = sum(s for s in raw_splits if s >= 0)
                raw_splits[neg[0]] = dim - known
            elif len(neg) > 1:
                raise ValueError(f"SplitV has multiple -1 entries: {raw_splits}")
            return self._slice_splits(x, axis, tuple(raw_splits))

        if op in ("Pad", "PadV2"):
            x = self.as_symbolic(invals[0])
            if _is_symbolic(invals[1]):
                raise TypeError(f"{op} paddings must be static integers")
            paddings_arr = np.asarray(invals[1], dtype=np.int64)
            pad_width = tuple((int(r[0]), int(r[1])) for r in paddings_arr)
            cval: typing.Any = (
                False if x.dtype == "bool" else (0 if x.dtype == "int64" else 0.0)
            )
            if op == "PadV2" and len(invals) >= 3:
                if _is_symbolic(invals[2]):
                    raise TypeError("PadV2 constant_values must be static")
                raw_cv = np.asarray(invals[2]).reshape(()).item()
                cval = (
                    bool(raw_cv)
                    if x.dtype == "bool"
                    else (int(raw_cv) if x.dtype == "int64" else float(raw_cv))
                )
            return self._lower_pad(x, pad_width, cval)

        # --- Type casting ---
        if op == "Cast":
            x = invals[0]
            dst_tf = node.attr_type("DstT")
            dst_ir = tf_dtype_to_ir_str(dst_tf, self.default_float_dtype)
            eff_dst = self.resolve_float_dtype(dst_ir)
            if getattr(x, "dtype", None) == eff_dst:
                return x
            return tr.astype(x, eff_dst)

        # --- Gather / OneHot / Scatter ---
        if op in ("Gather", "GatherV2"):
            params = invals[0]
            indices = invals[1]
            axis = (
                _static_int(invals[2]) if op == "GatherV2" and len(invals) >= 3 else 0
            )
            batch_dims = node.attr_i("batch_dims", 0)
            if batch_dims != 0:
                raise NotImplementedError(
                    f"GatherV2 with batch_dims={batch_dims} is not yet supported"
                )
            p_sym = self.as_symbolic(params)
            ax = _normalize_axis(axis, p_sym.ndim)
            idx_val = (
                indices
                if _is_symbolic(indices)
                else tr.asarray(np.asarray(indices, dtype=np.int64), dtype="int64")
            )
            return tr.take(p_sym, idx_val, axis=ax)

        if op == "OneHot":
            indices = invals[0]
            depth = _static_int(invals[1])
            on_raw = invals[2]
            off_raw = invals[3]
            axis = node.attr_i("axis", -1)
            dt_t = node.attr_type("T", TfDataType.DT_FLOAT)
            ir_dt = self.resolve_float_dtype(
                tf_dtype_to_ir_str(dt_t, self.default_float_dtype)
            )
            eye_np = np.eye(
                depth, dtype=np.float64 if ir_dt == "float64" else np.float32
            )
            eye_sym = tr.asarray(
                eye_np, dtype="float64" if ir_dt == "float64" else "float32"
            )
            # Mask negative indices via greater_equal(indices, 0); only emit upper-bound
            # comparison when a static value_bound > depth is registered on the index array
            # (ArrayApiTracer._int_compare requires value_bound for positive constants).
            ge0 = tr.greater_equal(indices, 0)
            bound = self._int_value_bound(indices)
            if bound is not None and bound > depth:
                valid = tr.logical_and(ge0, tr.less(indices, depth))
            else:
                valid = ge0
            safe_idx = tr.where(valid, indices, 0)
            oh_mask = tr.take(eye_sym, safe_idx, axis=0)
            valid_b = tr.expand_dims(valid, axis=-1)
            oh_bool = tr.logical_and(valid_b, tr.greater(oh_mask, 0.5))
            if ir_dt == "bool":
                on_b = self.as_symbolic(on_raw, dtype="bool")
                off_b = self.as_symbolic(off_raw, dtype="bool")
                res: typing.Any = tr.where(oh_bool, on_b, off_b)
            elif ir_dt == "int64":
                if _is_symbolic(on_raw) or _is_symbolic(off_raw):
                    raise NotImplementedError(
                        "OneHot int64 with symbolic on/off values"
                    )
                on_i = _static_int(on_raw)
                off_i = _static_int(off_raw)
                tbl_i = np.full((depth, depth), off_i, dtype=np.int64)
                np.fill_diagonal(tbl_i, on_i)
                res = tr.where(
                    valid_b,
                    tr.take(tr.asarray(tbl_i, dtype="int64"), safe_idx, axis=0),
                    off_i,
                )
            else:
                on_s = self.as_symbolic(on_raw, dtype=ir_dt)
                off_s = self.as_symbolic(off_raw, dtype=ir_dt)
                res = tr.where(oh_bool, on_s, off_s)
            out_ndim = len(res.shape)
            norm_ax = axis if axis >= 0 else axis + out_ndim
            if norm_ax != out_ndim - 1:
                perm = list(range(out_ndim - 1))
                perm.insert(norm_ax, out_ndim - 1)
                res = tr.permute_dims(res, tuple(perm))
            return res

        if op in ("UnsortedSegmentSum", "SegmentSum"):
            data = self.as_symbolic(invals[0])
            seg_ids = invals[1]
            if op == "UnsortedSegmentSum":
                num_seg = _static_int(invals[2])
            else:
                if _is_symbolic(seg_ids):
                    raise TypeError(
                        "SegmentSum requires static segment_ids so num_segments is known at trace time; "
                        "use UnsortedSegmentSum for dynamic segment_ids."
                    )
                seg_arr = _as_np(seg_ids)
                num_seg = int(np.max(seg_arr)) + 1 if seg_arr.size > 0 else 0
            init = self.make_dynamic_zeros((num_seg, *data.shape[1:]), data.dtype)
            return tr.scatter_add(init, seg_ids, data, axis=0)

        if op in ("UnsortedSegmentMax", "SegmentMax"):
            data = self.as_symbolic(invals[0])
            seg_ids = invals[1]
            if op == "UnsortedSegmentMax":
                num_seg = _static_int(invals[2])
            else:
                if _is_symbolic(seg_ids):
                    raise TypeError(
                        "SegmentMax requires static segment_ids so num_segments is known at trace time; "
                        "use UnsortedSegmentMax for dynamic segment_ids."
                    )
                seg_arr = _as_np(seg_ids)
                num_seg = int(np.max(seg_arr)) + 1 if seg_arr.size > 0 else 0
            neg_big = -1.0e30 if data.dtype == "float32" else -1.0e300
            init = tr.full((num_seg, *data.shape[1:]), neg_big, dtype=data.dtype)
            return tr.scatter_max(init, seg_ids, data, axis=0)

        # --- Linear algebra ---
        if op == "MatMul":
            a = self.as_symbolic(invals[0])
            b = self.as_symbolic(invals[1])
            if node.attr_b("transpose_a", False):
                a = tr.permute_dims(a, (1, 0))
            if node.attr_b("transpose_b", False):
                b = tr.permute_dims(b, (1, 0))
            return tr.matmul(a, b)

        if op in ("BatchMatMul", "BatchMatMulV2"):
            x = self.as_symbolic(invals[0])
            y = self.as_symbolic(invals[1])
            if node.attr_b("adj_x", False):
                perm = (*range(x.ndim - 2), x.ndim - 1, x.ndim - 2)
                x = tr.permute_dims(x, perm)
                if x.dtype in ("complex64", "complex128"):
                    x = tr.conj(x)
            if node.attr_b("adj_y", False):
                perm = (*range(y.ndim - 2), y.ndim - 1, y.ndim - 2)
                y = tr.permute_dims(y, perm)
                if y.dtype in ("complex64", "complex128"):
                    y = tr.conj(y)
            return tr.matmul(x, y)

        if op == "BiasAdd":
            val = self.as_symbolic(invals[0])
            bias = self.as_symbolic(invals[1], dtype=val.dtype)
            df = node.attr_s("data_format", b"NHWC").decode("ascii", errors="ignore")
            if df == "NCHW" and val.ndim >= 3:
                shape = (1, bias.shape[0]) + (1,) * (val.ndim - 2)
                bias = tr.reshape(bias, shape)
            return tr.add(val, bias)

        if op == "Einsum":
            eq = node.attr_s("equation").decode("utf-8")
            syms = [self.as_symbolic(v) for v in invals]
            canon_eq = _canonicalize_einsum(eq, [tuple(s.shape) for s in syms])
            return array_ns.einsum(canon_eq, *syms)

        # --- Binary arithmetic ---
        if op in ("Add", "AddV2"):
            if _is_int64_like(invals[0]) or _is_int64_like(invals[1]):
                return tr.add(
                    self._unwrap_int_scalar(invals[0]),
                    self._unwrap_int_scalar(invals[1]),
                )
            return self._binary_arith(tr.add, invals[0], invals[1])

        if op == "AddN":
            acc = self.as_symbolic(invals[0])
            for v in invals[1:]:
                acc = tr.add(acc, self.as_symbolic(v, dtype=acc.dtype))
            return acc

        if op == "Sub":
            if _is_int64_like(invals[0]) or _is_int64_like(invals[1]):
                return tr.subtract(
                    self._unwrap_int_scalar(invals[0]),
                    self._unwrap_int_scalar(invals[1]),
                )
            return self._binary_arith(tr.subtract, invals[0], invals[1])

        if op == "Mul":
            if _is_int64_like(invals[0]) or _is_int64_like(invals[1]):
                return tr.multiply(
                    self._unwrap_int_scalar(invals[0]),
                    self._unwrap_int_scalar(invals[1]),
                )
            return self._binary_arith(tr.multiply, invals[0], invals[1])

        if op == "MulNoNan":
            x, y = self._align_binary(invals[0], invals[1])
            return tr.where(tr.equal(y, 0.0), tr.zeros_like(x), tr.multiply(x, y))

        if op == "RealDiv":
            return self._binary_arith(tr.divide, invals[0], invals[1])

        if op == "Div":
            if _is_int64_like(invals[0]) or _is_int64_like(invals[1]):
                x, y = self._align_binary(invals[0], invals[1])
                return tr.floor(tr.divide(x, y))
            return self._binary_arith(tr.divide, invals[0], invals[1])

        if op == "DivNoNan":
            x, y = self._align_binary(invals[0], invals[1])
            safe_y = tr.where(tr.equal(y, 0.0), tr.ones_like(y), y)
            return tr.where(tr.equal(y, 0.0), tr.zeros_like(x), tr.divide(x, safe_y))

        if op == "FloorDiv":
            x, y = self._align_binary(invals[0], invals[1])
            return tr.floor(tr.divide(x, y))

        if op == "FloorMod":
            x, y = self._align_binary(invals[0], invals[1])
            return tr.subtract(x, tr.multiply(y, tr.floor(tr.divide(x, y))))

        if op == "Pow":
            x = self.as_symbolic(invals[0])
            y = invals[1]
            if not _is_symbolic(y) and _as_np(y).size == 1:
                return tr.pow(x, float(_as_np(y).item()))
            return tr.pow(x, self.as_symbolic(y, dtype=x.dtype))

        if op == "SquaredDifference":
            diff = self._binary_arith(tr.subtract, invals[0], invals[1])
            return tr.square(diff)

        if op == "Maximum":
            # Preserve exact identity on non-negative integer index arrays (e.g. clip_by_value).
            if _is_int64_like(invals[0]) or _is_int64_like(invals[1]):
                a0 = self._unwrap_int_scalar(invals[0])
                a1 = self._unwrap_int_scalar(invals[1])
                return tr.maximum(a0, a1)
            return self._binary_arith(tr.maximum, invals[0], invals[1])

        if op == "Minimum":
            # Upper-clamping a bounded valid index array (e.g. atype in [0, ntypes-1])
            # is an identity when hi >= bound - 1.
            for idx_cand, hi_cand in ((invals[0], invals[1]), (invals[1], invals[0])):
                if _is_int64_like(idx_cand) and not _is_symbolic(hi_cand):
                    hi = _static_int(hi_cand)
                    bound = self._int_value_bound(idx_cand)
                    if bound is not None and hi >= bound - 1:
                        return idx_cand
            return self._binary_arith(tr.minimum, invals[0], invals[1])

        if op == "ClipByValue":
            x = invals[0]
            lo, hi = invals[1], invals[2]
            if _is_int64_like(x) and not _is_symbolic(lo) and not _is_symbolic(hi):
                return tr.clip(x, _static_int(lo), _static_int(hi))
            xs = self.as_symbolic(x)
            lo_s = (
                float(_as_np(lo).item())
                if not _is_symbolic(lo) and _as_np(lo).size == 1
                else self.as_symbolic(lo, dtype=xs.dtype)
            )
            hi_s = (
                float(_as_np(hi).item())
                if not _is_symbolic(hi) and _as_np(hi).size == 1
                else self.as_symbolic(hi, dtype=xs.dtype)
            )
            return tr.clip(xs, lo_s, hi_s)

        if op == "Atan2":
            y, x = self._align_binary(invals[0], invals[1])
            return tr.atan2(y, x)

        # --- Unary math & activations ---
        if op == "Neg":
            return tr.negative(self.as_symbolic(invals[0]))
        if op == "Abs":
            return tr.abs(self.as_symbolic(invals[0]))
        if op == "Sign":
            return array_std.sign(self.as_symbolic(invals[0]))
        if op == "Square":
            return tr.square(self.as_symbolic(invals[0]))
        if op == "Sqrt":
            return tr.sqrt(self.as_symbolic(invals[0]))
        if op == "Rsqrt":
            x = self.as_symbolic(invals[0])
            return tr.divide(1.0, tr.sqrt(x))
        if op == "Reciprocal":
            x = self.as_symbolic(invals[0])
            return tr.divide(1.0, x)
        if op == "Exp":
            return tr.exp(self.as_symbolic(invals[0]))
        if op == "Expm1":
            return tr.subtract(tr.exp(self.as_symbolic(invals[0])), 1.0)
        if op == "Log":
            return tr.log(self.as_symbolic(invals[0]))
        if op == "Log1p":
            return tr.log1p(self.as_symbolic(invals[0]))
        if op == "Sin":
            return tr.sin(self.as_symbolic(invals[0]))
        if op == "Cos":
            return tr.cos(self.as_symbolic(invals[0]))
        if op == "Tan":
            x = self.as_symbolic(invals[0])
            return tr.divide(tr.sin(x), tr.cos(x))
        if op == "Sinh":
            return array_std.sinh(self.as_symbolic(invals[0]))
        if op == "Cosh":
            return array_std.cosh(self.as_symbolic(invals[0]))
        if op == "Tanh":
            return tr.tanh(self.as_symbolic(invals[0]))
        if op == "Asin":
            return array_std.asin(self.as_symbolic(invals[0]))
        if op == "Acos":
            return array_std.acos(self.as_symbolic(invals[0]))
        if op == "Atan":
            return array_std.atan(self.as_symbolic(invals[0]))
        if op == "Asinh":
            return tr.asinh(self.as_symbolic(invals[0]))
        if op == "Acosh":
            return array_std.acosh(self.as_symbolic(invals[0]))
        if op == "Atanh":
            return array_std.atanh(self.as_symbolic(invals[0]))
        if op == "Erf":
            return tr.erf(self.as_symbolic(invals[0]))
        if op == "Erfc":
            return tr.erfc(self.as_symbolic(invals[0]))
        if op == "Floor":
            return tr.floor(self.as_symbolic(invals[0]))
        if op == "Ceil":
            return tr.negative(tr.floor(tr.negative(self.as_symbolic(invals[0]))))
        if op in ("Gelu", "GeluCustom"):
            x = self.as_symbolic(invals[0])
            approx = node.attr_b("approximate", True)
            if not approx:
                return tr.multiply(
                    0.5,
                    tr.multiply(x, tr.add(1.0, tr.erf(tr.multiply(x, _INV_SQRT_2)))),
                )
            x3 = tr.multiply(tr.square(x), x)
            inner = tr.multiply(_SQRT_2_OVER_PI, tr.add(x, tr.multiply(0.044715, x3)))
            return tr.multiply(0.5, tr.multiply(x, tr.add(1.0, tr.tanh(inner))))
        if op == "Sigmoid":
            x = self.as_symbolic(invals[0])
            bound = 80.0 if x.dtype == "float32" else 700.0
            xs = tr.clip(x, -bound, bound)
            return tr.divide(1.0, tr.add(1.0, tr.exp(tr.negative(xs))))
        if op == "Relu":
            x = self.as_symbolic(invals[0])
            return tr.maximum(x, 0.0)
        if op == "Relu6":
            x = self.as_symbolic(invals[0])
            return tr.clip(x, 0.0, 6.0)
        if op == "LeakyRelu":
            x = self.as_symbolic(invals[0])
            alpha = node.attr_f("alpha", 0.2)
            return tr.where(tr.greater_equal(x, 0.0), x, tr.multiply(x, alpha))
        if op == "Elu":
            x = self.as_symbolic(invals[0])
            return tr.where(
                tr.greater_equal(x, 0.0),
                x,
                tr.subtract(tr.exp(tr.minimum(x, 0.0)), 1.0),
            )
        if op == "Softplus":
            x = self.as_symbolic(invals[0])
            return tr.add(tr.maximum(x, 0.0), tr.log1p(tr.exp(tr.negative(tr.abs(x)))))
        if op == "Softsign":
            x = self.as_symbolic(invals[0])
            return tr.divide(x, tr.add(1.0, tr.abs(x)))
        if op in ("Softmax", "LogSoftmax"):
            x = self.as_symbolic(invals[0])
            m = tr.stop_gradient(tr.max(x, axis=-1, keepdims=True))
            shifted = tr.subtract(x, m)
            # shifted <= 0 everywhere, so exp(shifted) cannot overflow and masked logits underflow cleanly to 0.
            ex = tr.exp(shifted)
            denom = tr.sum(ex, axis=-1, keepdims=True)
            if op == "Softmax":
                return tr.divide(ex, denom)
            return tr.subtract(shifted, tr.log(denom))

        # --- Comparisons, logic & selection ---
        if op in (
            "Equal",
            "NotEqual",
            "Less",
            "LessEqual",
            "Greater",
            "GreaterEqual",
        ):
            cmp_map = {
                "Equal": tr.equal,
                "NotEqual": tr.not_equal,
                "Less": tr.less,
                "LessEqual": tr.less_equal,
                "Greater": tr.greater,
                "GreaterEqual": tr.greater_equal,
            }
            if _is_int64_like(invals[0]) or _is_int64_like(invals[1]):
                a0 = self._unwrap_int_scalar(invals[0])
                a1 = self._unwrap_int_scalar(invals[1])
                return cmp_map[op](a0, a1)
            a0, a1 = self._align_binary(invals[0], invals[1])
            return cmp_map[op](a0, a1)
        if op == "LogicalAnd":
            return tr.logical_and(invals[0], invals[1])
        if op == "LogicalOr":
            return tr.logical_or(invals[0], invals[1])
        if op == "LogicalNot":
            return tr.logical_not(invals[0])

        if op in ("Select", "SelectV2"):
            cond = invals[0]
            if _is_int64_like(invals[1]) or _is_int64_like(invals[2]):
                cond_s = self.as_symbolic(cond, dtype="bool")
                raw_shape = getattr(invals[1], "shape", ()) or getattr(
                    invals[2], "shape", ()
                )
                ref_shape: tuple[int, ...] = tuple(int(d) for d in raw_shape)
                if (
                    op == "Select"
                    and cond_s.ndim == 1
                    and len(ref_shape) > 1
                    and cond_s.shape[0] == ref_shape[0]
                ):
                    cond_s = tr.reshape(
                        cond_s, (cond_s.shape[0],) + (1,) * (len(ref_shape) - 1)
                    )
                x1 = self._unwrap_int_scalar(invals[1], allow_uniform_fill=True)
                x2 = self._unwrap_int_scalar(invals[2], allow_uniform_fill=True)
                if isinstance(x1, int) and isinstance(x2, int):
                    # Preserve symbolic tensor shape when both branches are uniform fills.
                    x1 = self._unwrap_int_scalar(invals[1])
                    x2 = self._unwrap_int_scalar(invals[2])
                return tr.where(cond_s, x1, x2)
            x, y = self._align_binary(invals[1], invals[2])
            if (
                op == "Select"
                and len(cond.shape) == 1
                and x.ndim > 1
                and cond.shape[0] == x.shape[0]
            ):
                cond = tr.reshape(
                    self.as_symbolic(cond, dtype="bool"),
                    (cond.shape[0],) + (1,) * (x.ndim - 1),
                )
            else:
                cond = self.as_symbolic(cond, dtype="bool")
            return tr.where(cond, x, y)

        # --- Reductions ---
        if op in ("Sum", "Mean", "Prod", "Max", "Min", "All", "Any"):
            x = self.as_symbolic(invals[0])
            raw_axes = _static_int_tuple(invals[1])
            keep_dims = node.attr_b("keep_dims", False)
            if not raw_axes:
                return x
            axes = _normalize_axes(raw_axes, x.ndim)
            if op == "Sum":
                return tr.sum(x, axis=axes, keepdims=keep_dims)
            if op == "Mean":
                return tr.mean(x, axis=axes, keepdims=keep_dims)
            if op == "Prod":
                return array_ns.prod(x, axis=axes, keepdims=keep_dims)
            if op == "Max":
                return tr.max(x, axis=axes, keepdims=keep_dims)
            if op == "Min":
                return tr.min(x, axis=axes, keepdims=keep_dims)
            if op == "All":
                return array_std.all(x, axis=axes, keepdims=keep_dims)
            return array_std.any(x, axis=axes, keepdims=keep_dims)

        raise NotImplementedError(
            f"Unsupported TensorFlow op {op!r} on node {node.name!r} "
            f"(inputs={node.inputs!r})"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _unwrap_int_scalar(
        self, val: typing.Any, *, allow_uniform_fill: bool = False
    ) -> typing.Any:
        if not _is_symbolic(val):
            arr = _as_np(val)
            if np.issubdtype(arr.dtype, np.integer):
                if arr.size == 1:
                    return int(arr.reshape(()).item())
                if allow_uniform_fill and arr.size > 0:
                    first = int(arr.flat[0])
                    if bool(np.all(arr == first)):
                        return first
            return val
        if (
            allow_uniform_fill
            and isinstance(val, SymbolicArray)
            and val.dtype == "int64"
            and val.node.op == "fill"
        ):
            raw = dict(val.node.attributes).get("value")
            if isinstance(raw, (int, np.integer)) and not isinstance(raw, bool):
                return int(raw)
            if isinstance(raw, float) and raw.is_integer():
                return int(raw)
            if isinstance(raw, str):
                try:
                    return int(raw)
                except ValueError:
                    pass
        return val

    def _int_value_bound(self, val: typing.Any) -> int | None:
        tr = self.tracer
        cur = val
        while True:
            if isinstance(cur, SymbolicArray):
                return tr._int_value_bounds.get(id(cur.node))
            if hasattr(cur, "source") and getattr(cur, "index", None) is None:
                cur = cur.source
                continue
            if hasattr(cur, "base"):
                cur = cur.base
                continue
            return None

    def _align_binary(
        self, a: typing.Any, b: typing.Any
    ) -> tuple[SymbolicArray, SymbolicArray]:
        sa = self.as_symbolic(a) if _is_symbolic(a) else None
        sb = self.as_symbolic(b) if _is_symbolic(b) else None
        if sa is not None and sb is None:
            sb = self.as_symbolic(b, dtype=sa.dtype)
        elif sb is not None and sa is None:
            sa = self.as_symbolic(a, dtype=sb.dtype)
        elif sa is None and sb is None:
            sa = self.as_symbolic(a)
            sb = self.as_symbolic(b, dtype=sa.dtype)
        assert sa is not None and sb is not None
        # Promote float32 + float64 -> float64 unless float_dtype_override applies.
        if sa.dtype != sb.dtype and "float64" in (sa.dtype, sb.dtype):
            dt = self.resolve_float_dtype("float64")
            sa = self.as_symbolic(sa, dtype=dt)
            sb = self.as_symbolic(sb, dtype=dt)
        return sa, sb

    def _binary_arith(
        self,
        fn: typing.Callable[[SymbolicArray, SymbolicArray], SymbolicArray],
        a: typing.Any,
        b: typing.Any,
    ) -> SymbolicArray:
        sa, sb = self._align_binary(a, b)
        return fn(sa, sb)

    def _slice_splits(
        self, x: typing.Any, axis: int, sizes: tuple[int, ...]
    ) -> list[typing.Any]:
        outs: list[typing.Any] = []
        offset = 0
        for sz in sizes:
            idx = [slice(None)] * len(x.shape)
            idx[axis] = slice(offset, offset + sz)
            outs.append(x[tuple(idx)])
            offset += sz
        return outs

    def _lower_pad(
        self,
        x: SymbolicArray,
        pad_width: tuple[tuple[int, int], ...],
        cval: typing.Any,
    ) -> SymbolicArray:
        tr = self.tracer
        cur = x
        for ax, (lo, hi) in enumerate(pad_width):
            if lo == 0 and hi == 0:
                continue
            pieces: list[SymbolicArray] = []
            if lo > 0:
                shp = (*cur.shape[:ax], lo, *cur.shape[ax + 1 :])
                pieces.append(tr.full(shp, cval, dtype=cur.dtype))
            pieces.append(cur)
            if hi > 0:
                shp = (*cur.shape[:ax], hi, *cur.shape[ax + 1 :])
                pieces.append(tr.full(shp, cval, dtype=cur.dtype))
            cur = tr.concat(pieces, axis=ax)
        return cur

    def _lower_function_call(
        self, node: TfNodeDef, invals: list[typing.Any]
    ) -> typing.Any:
        fn_name, call_attrs = _extract_func_attr(node)
        fn_def: TfFunctionDef | None = self.graph.functions.get(fn_name)
        if fn_def is None:
            raise KeyError(
                f"{node.op} node {node.name!r} references unknown FunctionDef {fn_name!r}"
            )
        if len(invals) != len(fn_def.input_args):
            raise ValueError(
                f"FunctionDef {fn_name!r} expects {len(fn_def.input_args)} args, "
                f"got {len(invals)}"
            )
        sub_inputs = {
            arg: val for arg, val in zip(fn_def.input_args, invals, strict=True)
        }
        sub_graph, sub_outputs = _build_function_subgraph(
            fn_def, call_attrs, self.graph.functions
        )
        sub_lowerer = TfGraphDefLowerer(
            sub_graph,
            self.tracer,
            default_float_dtype=self.default_float_dtype,
            float_dtype_override=self.float_dtype_override,
            custom_op_handlers=self.custom_op_handlers,
            sym_zero_anchors=tuple(self._zero_anchor_by_extent.values()),
        )
        outs = sub_lowerer.run(sub_inputs, sub_outputs)
        return outs[0] if len(outs) == 1 else outs

    def _try_eval_static(self, node: TfNodeDef, invals: list[np.ndarray]) -> typing.Any:
        """Eagerly fold pure-NumPy static subgraphs (shapes, type-embedding tables, etc.)."""
        op = node.op
        if op == "Reshape":
            raw = tuple(int(v) for v in invals[1].ravel().tolist())
            target = _resolve_reshape_shape(raw, invals[0].size)
            return invals[0].reshape(target)
        if op == "ExpandDims":
            return np.expand_dims(invals[0], axis=int(invals[1].item()))
        if op == "Squeeze":
            sq = tuple(int(a) for a in node.attr_list("squeeze_dims"))
            return np.squeeze(invals[0], axis=sq) if sq else np.squeeze(invals[0])
        if op == "Transpose":
            perm = tuple(int(v) for v in invals[1].ravel().tolist())
            return np.transpose(invals[0], perm)
        if op == "Tile":
            reps = tuple(int(v) for v in invals[1].ravel().tolist())
            return np.tile(invals[0], reps)
        if op == "BroadcastTo":
            shp = tuple(int(v) for v in invals[1].ravel().tolist())
            return np.broadcast_to(invals[0], shp).copy()
        if op == "Slice":
            begin = tuple(int(v) for v in invals[1].ravel().tolist())
            size = tuple(int(v) for v in invals[2].ravel().tolist())
            slices = tuple(
                slice(b, dim if sz == -1 else b + sz)
                for b, sz, dim in zip(begin, size, invals[0].shape, strict=True)
            )
            return invals[0][slices]
        if op == "StridedSlice":
            begin = tuple(int(v) for v in invals[1].ravel().tolist())
            end = tuple(int(v) for v in invals[2].ravel().tolist())
            strides = tuple(int(v) for v in invals[3].ravel().tolist())
            spec = _build_strided_slice_spec(
                invals[0].shape,
                begin,
                end,
                strides,
                begin_mask=node.attr_i("begin_mask", 0),
                end_mask=node.attr_i("end_mask", 0),
                ellipsis_mask=node.attr_i("ellipsis_mask", 0),
                new_axis_mask=node.attr_i("new_axis_mask", 0),
                shrink_axis_mask=node.attr_i("shrink_axis_mask", 0),
            )
            return np.asarray(invals[0][spec])
        if op == "Pack":
            return np.stack(invals, axis=node.attr_i("axis", 0))
        if op == "Unpack":
            axis = _normalize_axis(node.attr_i("axis", 0), invals[0].ndim)
            num = node.attr_i("num", invals[0].shape[axis])
            return [np.take(invals[0], i, axis=axis) for i in range(num)]
        if op in ("ConcatV2", "Concat"):
            if op == "ConcatV2":
                return np.concatenate(invals[:-1], axis=int(invals[-1].item()))
            return np.concatenate(invals[1:], axis=int(invals[0].item()))
        if op == "Cast":
            dst_tf = node.attr_type("DstT")
            dst_ir = self.resolve_float_dtype(
                tf_dtype_to_ir_str(dst_tf, self.default_float_dtype)
            )
            dt_map = {
                "float32": np.float32,
                "float64": np.float64,
                "int64": np.int64,
                "bool": np.bool_,
                "complex64": np.complex64,
                "complex128": np.complex128,
            }
            return invals[0].astype(dt_map[dst_ir])
        if op in ("Gather", "GatherV2"):
            batch_dims = node.attr_i("batch_dims", 0)
            if batch_dims != 0:
                raise NotImplementedError(
                    f"GatherV2 with batch_dims={batch_dims} is not yet supported"
                )
            axis = int(invals[2].item()) if op == "GatherV2" and len(invals) >= 3 else 0
            return np.take(invals[0], invals[1], axis=axis)
        if op == "OneHot":
            idx = np.asarray(invals[0], dtype=np.int64)
            depth = int(invals[1].reshape(()).item())
            on_v = invals[2].reshape(()).item()
            off_v = invals[3].reshape(()).item()
            axis = node.attr_i("axis", -1)
            dt_t = node.attr_type("T", TfDataType.DT_FLOAT)
            ir_dt = self.resolve_float_dtype(
                tf_dtype_to_ir_str(dt_t, self.default_float_dtype)
            )
            dt_map = {
                "float32": np.float32,
                "float64": np.float64,
                "int64": np.int64,
                "bool": np.bool_,
            }
            np_dt = dt_map.get(ir_dt, np.float32)
            out = np.full((*idx.shape, depth), off_v, dtype=np_dt)
            valid = (idx >= 0) & (idx < depth)
            if np.any(valid):
                out[valid, idx[valid]] = on_v
            norm_ax = axis if axis >= 0 else axis + out.ndim
            if norm_ax != out.ndim - 1:
                out = np.moveaxis(out, -1, norm_ax)
            return out
        if op == "MatMul":
            a = invals[0].T if node.attr_b("transpose_a", False) else invals[0]
            b = invals[1].T if node.attr_b("transpose_b", False) else invals[1]
            return self.coerce_np_array(np.matmul(a, b))
        if op in ("BatchMatMul", "BatchMatMulV2"):
            a, b = invals[0], invals[1]
            if node.attr_b("adj_x", False):
                a = np.swapaxes(a, -1, -2)
                if np.iscomplexobj(a):
                    a = np.conj(a)
            if node.attr_b("adj_y", False):
                b = np.swapaxes(b, -1, -2)
                if np.iscomplexobj(b):
                    b = np.conj(b)
            return self.coerce_np_array(np.matmul(a, b))
        if op == "BiasAdd":
            val, bias = invals[0], invals[1]
            df = node.attr_s("data_format", b"NHWC").decode("ascii", errors="ignore")
            if df == "NCHW" and val.ndim >= 3:
                bias = bias.reshape((1, bias.shape[0]) + (1,) * (val.ndim - 2))
            return self.coerce_np_array(val + bias)
        if op == "Einsum":
            eq = node.attr_s("equation").decode("utf-8")
            return self.coerce_np_array(np.einsum(eq, *invals))
        if op in ("Add", "AddV2"):
            return self.coerce_np_array(np.add(invals[0], invals[1]))
        if op == "AddN":
            acc = invals[0]
            for v in invals[1:]:
                acc = np.add(acc, v)
            return self.coerce_np_array(acc)
        if op == "Sub":
            return self.coerce_np_array(np.subtract(invals[0], invals[1]))
        if op == "Mul":
            return self.coerce_np_array(np.multiply(invals[0], invals[1]))
        if op == "RealDiv":
            return self.coerce_np_array(np.true_divide(invals[0], invals[1]))
        if op == "Div":
            if np.issubdtype(invals[0].dtype, np.integer) and np.issubdtype(
                invals[1].dtype, np.integer
            ):
                return np.floor_divide(invals[0], invals[1])
            return self.coerce_np_array(np.true_divide(invals[0], invals[1]))
        if op == "FloorDiv":
            return np.floor_divide(invals[0], invals[1])
        if op == "FloorMod":
            return np.mod(invals[0], invals[1])
        if op == "Pow":
            return self.coerce_np_array(np.power(invals[0], invals[1]))
        if op == "Maximum":
            return self.coerce_np_array(np.maximum(invals[0], invals[1]))
        if op == "Minimum":
            return self.coerce_np_array(np.minimum(invals[0], invals[1]))
        if op == "ClipByValue":
            return self.coerce_np_array(np.clip(invals[0], invals[1], invals[2]))
        if op == "Neg":
            return self.coerce_np_array(np.negative(invals[0]))
        if op == "Abs":
            return self.coerce_np_array(np.abs(invals[0]))
        if op == "Square":
            return self.coerce_np_array(np.square(invals[0]))
        if op == "Sqrt":
            return self.coerce_np_array(np.sqrt(invals[0]))
        if op == "Rsqrt":
            return self.coerce_np_array(1.0 / np.sqrt(invals[0]))
        if op == "Reciprocal":
            return self.coerce_np_array(1.0 / invals[0])
        if op == "Exp":
            return self.coerce_np_array(np.exp(invals[0]))
        if op == "Log":
            return self.coerce_np_array(np.log(invals[0]))
        if op == "Tanh":
            return self.coerce_np_array(np.tanh(invals[0]))
        if op in ("Gelu", "GeluCustom"):
            x = invals[0]
            if not node.attr_b("approximate", True):
                erf_v = np.vectorize(math.erf, otypes=[np.float64])(x * _INV_SQRT_2)
                return self.coerce_np_array(0.5 * x * (1.0 + erf_v))
            return self.coerce_np_array(
                0.5 * x * (1.0 + np.tanh(_SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)))
            )
        if op == "Sigmoid":
            x = np.clip(invals[0], -80.0, 80.0)
            return self.coerce_np_array(1.0 / (1.0 + np.exp(-x)))
        if op == "Relu":
            return self.coerce_np_array(np.maximum(invals[0], 0))
        if op == "Softmax":
            return self.coerce_np_array(_np_softmax(invals[0], axis=-1))
        if op == "Equal":
            return np.equal(invals[0], invals[1])
        if op == "NotEqual":
            return np.not_equal(invals[0], invals[1])
        if op == "Less":
            return np.less(invals[0], invals[1])
        if op == "LessEqual":
            return np.less_equal(invals[0], invals[1])
        if op == "Greater":
            return np.greater(invals[0], invals[1])
        if op == "GreaterEqual":
            return np.greater_equal(invals[0], invals[1])
        if op == "LogicalAnd":
            return np.logical_and(invals[0], invals[1])
        if op == "LogicalOr":
            return np.logical_or(invals[0], invals[1])
        if op == "LogicalNot":
            return np.logical_not(invals[0])
        if op == "Select":
            return self.coerce_np_array(_np_select_v1(invals[0], invals[1], invals[2]))
        if op == "SelectV2":
            return self.coerce_np_array(np.where(invals[0], invals[1], invals[2]))
        if op in ("Sum", "Mean", "Prod", "Max", "Min", "All", "Any"):
            axes = tuple(int(v) for v in invals[1].ravel().tolist())
            kd = node.attr_b("keep_dims", False)
            if not axes:
                return invals[0]
            fn_map = {
                "Sum": np.sum,
                "Mean": np.mean,
                "Prod": np.prod,
                "Max": np.max,
                "Min": np.min,
                "All": np.all,
                "Any": np.any,
            }
            return self.coerce_np_array(fn_map[op](invals[0], axis=axes, keepdims=kd))
        return _NOT_HANDLED


_NOT_HANDLED = object()


def lower_graphdef_to_tensor_ir(
    graph_source: TfGraphDef | bytes | bytearray | str | typing.Any,
    input_specs: typing.Mapping[str, typing.Any],
    output_names: typing.Sequence[str] | str,
    *,
    tracer: ArrayApiTracer | None = None,
    differentiable_inputs: typing.AbstractSet[str] = frozenset(),
    default_float_dtype: str = "float32",
    float_dtype_override: str | None = None,
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
    node_overrides: typing.Mapping[str, typing.Any] | None = None,
    sym_zero_anchors: typing.Sequence[SymbolicArray] = (),
) -> tuple[ArrayApiTracer, list[typing.Any]]:
    """Lower a TensorFlow ``GraphDef`` (``.pb`` / bytes / live TF graph) into TensorIR.

    Parameters
    ----------
    graph_source
        Path to a frozen ``.pb`` file, raw protobuf ``bytes``, :class:`TfGraphDef`,
        or a live ``tf.Graph`` / ``tf.compat.v1.GraphDef`` / TF2 ``ConcreteFunction``.
    input_specs
        Mapping from TensorFlow placeholder name to either:
        - a pre-registered :class:`SymbolicArray` on ``tracer``;
        - a static NumPy array (e.g. ``t_natoms``) to keep concrete; or
        - a ``(shape, dtype)`` tuple to register as a symbolic input on ``tracer``.
    output_names
        Single output tensor name or sequence of output tensor names to lower.
    differentiable_inputs
        Set of placeholder names to mark ``differentiable=True`` when auto-registered.
    """
    graph = load_graph_def(graph_source)
    tr = tracer if tracer is not None else ArrayApiTracer()
    outs_list = [output_names] if isinstance(output_names, str) else list(output_names)
    diff_norm = {parse_tensor_name(d)[0] for d in differentiable_inputs}

    bound_inputs: dict[str, typing.Any] = {}
    used_ir_names: set[str] = set()
    for raw_name, spec in input_specs.items():
        name, _ = parse_tensor_name(raw_name)
        if _is_symbolic(spec) or isinstance(spec, np.ndarray):
            bound_inputs[name] = spec
        elif (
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
            bound_inputs[name] = tr.register_input(
                ir_name,
                shape,
                dtype=dt,
                differentiable=name in diff_norm,
            )
        else:
            bound_inputs[name] = np.asarray(spec)

    with tr.activate():
        lowerer = TfGraphDefLowerer(
            graph,
            tr,
            default_float_dtype=default_float_dtype,
            float_dtype_override=float_dtype_override,
            custom_op_handlers=custom_op_handlers,
            node_overrides=node_overrides,
            sym_zero_anchors=sym_zero_anchors,
        )
        results = lowerer.run(bound_inputs, outs_list)
    return tr, results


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


def compile_graphdef_function(
    graph_source: TfGraphDef | bytes | bytearray | str | typing.Any,
    example_inputs: typing.Mapping[str, np.ndarray],
    output_names: typing.Sequence[str] | str,
    *,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    default_float_dtype: str = "float32",
    float_dtype_override: str | None = None,
    custom_op_handlers: typing.Mapping[str, CustomOpHandler] | None = None,
    node_overrides: typing.Mapping[str, typing.Any] | None = None,
    target: str = "sm_80",
    cache_dir: str | None = None,
) -> typing.Callable[..., typing.Any]:
    """Compile a frozen TensorFlow ``GraphDef`` into a zero-TF native CPU/CUDA callable."""
    from ..tensor import (
        Program,
        combine_complex_outputs,
        lower_complex_to_real,
        optimize,
        split_complex_feeds,
    )
    from ..tensor.native_jit import compile_and_load

    single_out = isinstance(output_names, str)
    outs_seq: list[str] = (
        [output_names] if isinstance(output_names, str) else list(output_names)
    )
    tr = ArrayApiTracer()
    used_ir_names: set[str] = set()
    tf_to_ir: dict[str, str] = {}
    ir_dtypes: dict[str, np.dtype[typing.Any]] = {}
    input_specs: dict[str, typing.Any] = {}
    in_names: list[str] = []
    for raw_name, arr in example_inputs.items():
        name, _ = parse_tensor_name(raw_name)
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
        ir_name = _sanitize_ir_name(name, used_ir_names)
        tf_to_ir[name] = ir_name
        ir_dtypes[ir_name] = _ir_dtype_to_np(dt)
        input_specs[name] = tr.register_input(ir_name, tuple(np_arr.shape), dtype=dt)
        in_names.append(name)

    tr, lowered = lower_graphdef_to_tensor_ir(
        graph_source,
        input_specs,
        outs_seq,
        tracer=tr,
        default_float_dtype=default_float_dtype,
        float_dtype_override=float_dtype_override,
        custom_op_handlers=custom_op_handlers,
        node_overrides=node_overrides,
    )
    out_keys = tuple(f"out_{i}" for i in range(len(lowered)))
    outputs = {}
    helper = TfGraphDefLowerer(
        TfGraphDef(nodes=()),
        tr,
        default_float_dtype=default_float_dtype,
        float_dtype_override=float_dtype_override,
    )
    with tr.activate():
        for key, item in zip(out_keys, lowered, strict=True):
            outputs[key] = helper.as_symbolic(item).node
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
            raw_by_tf = {
                nm: np.asarray(val) for nm, val in zip(in_names, args, strict=True)
            }
        else:
            raw_by_tf = {
                parse_tensor_name(k)[0]: np.asarray(v) for k, v in kwargs.items()
            }
        raw_feeds: dict[str, np.ndarray] = {}
        for tf_nm, val in raw_by_tf.items():
            ir_nm = tf_to_ir.get(tf_nm, tf_nm)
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
        vals = tuple(res[k] for k in out_keys)
        return vals[0] if single_out else vals

    _call_any: typing.Any = _call
    _call_any._generative_compiler_runner = runner
    _call_any._generative_compiler_program = prog
    return _call
