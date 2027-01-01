"""Zero-dependency pure-Python TensorFlow ``GraphDef`` protobuf wire-format parser.

Decodes frozen TensorFlow ``.pb`` files (``tensorflow.GraphDef``) and in-memory
serialized ``GraphDef`` bytes using only Python's standard library and NumPy —
requiring neither ``tensorflow`` nor ``google.protobuf`` at runtime.

Field numbers follow TensorFlow's canonical proto definitions:
``graph.proto``, ``node_def.proto``, ``attr_value.proto``, ``tensor.proto``,
``tensor_shape.proto``, ``types.proto``, ``function.proto``, and ``op_def.proto``.
"""

from __future__ import annotations

import enum
import math
import struct
import typing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class TfDataType(enum.IntEnum):
    """TensorFlow ``DataType`` enum values from ``tensorflow/core/framework/types.proto``."""

    DT_INVALID = 0
    DT_FLOAT = 1
    DT_DOUBLE = 2
    DT_INT32 = 3
    DT_UINT8 = 4
    DT_INT16 = 5
    DT_INT8 = 6
    DT_STRING = 7
    DT_COMPLEX64 = 8
    DT_INT64 = 9
    DT_BOOL = 10
    DT_QINT8 = 11
    DT_QUINT8 = 12
    DT_QINT32 = 13
    DT_BFLOAT16 = 14
    DT_QINT16 = 15
    DT_QUINT16 = 16
    DT_UINT16 = 17
    DT_COMPLEX128 = 18
    DT_HALF = 19
    DT_RESOURCE = 20
    DT_VARIANT = 21
    DT_UINT32 = 22
    DT_UINT64 = 23


_TF_DTYPE_TO_NP: dict[int, np.dtype[typing.Any]] = {
    TfDataType.DT_FLOAT: np.dtype("<f4"),
    TfDataType.DT_DOUBLE: np.dtype("<f8"),
    TfDataType.DT_INT32: np.dtype("<i4"),
    TfDataType.DT_UINT8: np.dtype("<u1"),
    TfDataType.DT_INT16: np.dtype("<i2"),
    TfDataType.DT_INT8: np.dtype("<i1"),
    TfDataType.DT_COMPLEX64: np.dtype("<c8"),
    TfDataType.DT_INT64: np.dtype("<i8"),
    TfDataType.DT_BOOL: np.dtype("?"),
    TfDataType.DT_UINT16: np.dtype("<u2"),
    TfDataType.DT_COMPLEX128: np.dtype("<c16"),
    TfDataType.DT_HALF: np.dtype("<f2"),
    TfDataType.DT_UINT32: np.dtype("<u4"),
    TfDataType.DT_UINT64: np.dtype("<u8"),
}

_NP_DTYPE_TO_TF: dict[np.dtype[typing.Any], TfDataType] = {
    np.dtype("float32"): TfDataType.DT_FLOAT,
    np.dtype("float64"): TfDataType.DT_DOUBLE,
    np.dtype("int32"): TfDataType.DT_INT32,
    np.dtype("uint8"): TfDataType.DT_UINT8,
    np.dtype("int16"): TfDataType.DT_INT16,
    np.dtype("int8"): TfDataType.DT_INT8,
    np.dtype("complex64"): TfDataType.DT_COMPLEX64,
    np.dtype("int64"): TfDataType.DT_INT64,
    np.dtype("bool"): TfDataType.DT_BOOL,
    np.dtype("uint16"): TfDataType.DT_UINT16,
    np.dtype("complex128"): TfDataType.DT_COMPLEX128,
    np.dtype("float16"): TfDataType.DT_HALF,
    np.dtype("uint32"): TfDataType.DT_UINT32,
    np.dtype("uint64"): TfDataType.DT_UINT64,
}


def tf_dtype_to_ir_str(dtype: int, default_float: str = "float32") -> str:
    """Map a TensorFlow ``DataType`` integer to a TensorIR dtype string."""
    if dtype == TfDataType.DT_DOUBLE:
        return "float64"
    if dtype in (TfDataType.DT_FLOAT, TfDataType.DT_HALF, TfDataType.DT_BFLOAT16):
        return "float32"
    if dtype == TfDataType.DT_COMPLEX128:
        return "complex128"
    if dtype == TfDataType.DT_COMPLEX64:
        return "complex64"
    if dtype == TfDataType.DT_BOOL:
        return "bool"
    if dtype in (
        TfDataType.DT_INT64,
        TfDataType.DT_INT32,
        TfDataType.DT_INT16,
        TfDataType.DT_INT8,
        TfDataType.DT_UINT8,
        TfDataType.DT_UINT16,
        TfDataType.DT_UINT32,
        TfDataType.DT_UINT64,
    ):
        return "int64"
    if dtype == TfDataType.DT_INVALID:
        return default_float
    raise ValueError(f"Unsupported TensorFlow DataType: {dtype!r}")


@dataclass(frozen=True)
class TfTensorShape:
    """Decoded ``tensorflow.TensorShapeProto``."""

    dims: tuple[int, ...] = ()
    unknown_rank: bool = False


@dataclass(frozen=True)
class TfAttrValue:
    """Decoded ``tensorflow.AttrValue`` (oneof scalar, tensor, shape, or list)."""

    kind: str
    value: typing.Any


@dataclass(frozen=True)
class TfNodeDef:
    """Decoded ``tensorflow.NodeDef``."""

    name: str
    op: str
    inputs: tuple[str, ...] = ()
    control_inputs: tuple[str, ...] = ()
    device: str = ""
    attrs: dict[str, TfAttrValue] = field(default_factory=dict)

    def attr_i(self, key: str, default: int = 0) -> int:
        av = self.attrs.get(key)
        return int(av.value) if av is not None and av.kind == "i" else default

    def attr_f(self, key: str, default: float = 0.0) -> float:
        av = self.attrs.get(key)
        return float(av.value) if av is not None and av.kind == "f" else default

    def attr_b(self, key: str, default: bool = False) -> bool:
        av = self.attrs.get(key)
        return bool(av.value) if av is not None and av.kind == "b" else default

    def attr_s(self, key: str, default: bytes = b"") -> bytes:
        av = self.attrs.get(key)
        return bytes(av.value) if av is not None and av.kind == "s" else default

    def attr_type(self, key: str, default: int = TfDataType.DT_INVALID) -> int:
        av = self.attrs.get(key)
        return int(av.value) if av is not None and av.kind == "type" else default

    def attr_shape(self, key: str) -> TfTensorShape | None:
        av = self.attrs.get(key)
        return av.value if av is not None and av.kind == "shape" else None

    def attr_tensor(self, key: str) -> np.ndarray | None:
        av = self.attrs.get(key)
        return av.value if av is not None and av.kind == "tensor" else None

    def attr_list(self, key: str) -> tuple[typing.Any, ...]:
        av = self.attrs.get(key)
        if av is None or not av.kind.startswith("list"):
            return ()
        return tuple(av.value)


@dataclass(frozen=True)
class TfFunctionDef:
    """Decoded ``tensorflow.FunctionDef`` from ``GraphDef.library``."""

    name: str
    input_args: tuple[str, ...]
    output_args: tuple[str, ...]
    nodes: tuple[TfNodeDef, ...]
    ret: dict[str, str]


@dataclass(frozen=True)
class TfGraphDef:
    """Decoded ``tensorflow.GraphDef`` with indexed lookup and DCE pruning."""

    nodes: tuple[TfNodeDef, ...]
    functions: dict[str, TfFunctionDef] = field(default_factory=dict)

    def node_map(self) -> dict[str, TfNodeDef]:
        return {node.name: node for node in self.nodes}

    def prune_to_outputs(
        self,
        output_names: typing.Sequence[str],
        *,
        stop_nodes: typing.AbstractSet[str] = frozenset(),
    ) -> list[TfNodeDef]:
        """Return data-reachable nodes in topological order for ``output_names``.

        Control dependencies (``^node``) are ignored so training/force/summary
        branches that are not needed for ``output_names`` are automatically
        pruned. Nodes listed in ``stop_nodes`` are treated as graph cut points:
        they are included in the result without traversing their inputs.
        """
        by_name = self.node_map()
        visited: set[str] = set()
        visiting: set[str] = set()
        order: list[TfNodeDef] = []

        # Iterative post-order DFS avoids Python RecursionError on deep graphs (>1000 ops).
        for out in output_names:
            root_name, _ = parse_tensor_name(out)
            if root_name in visited:
                continue
            stack: list[tuple[str, bool]] = [(root_name, False)]
            while stack:
                nm, expanded = stack.pop()
                if expanded:
                    visiting.discard(nm)
                    if nm not in visited:
                        visited.add(nm)
                        order.append(by_name[nm])
                    continue
                if nm in visited:
                    continue
                if nm in visiting:
                    raise ValueError(
                        f"Cycle detected in TensorFlow GraphDef at node {nm!r}"
                    )
                node = by_name.get(nm)
                if node is None:
                    raise KeyError(
                        f"TensorFlow GraphDef references missing node {nm!r}"
                    )
                visiting.add(nm)
                stack.append((nm, True))
                if nm not in stop_nodes:
                    for raw_inp in reversed(node.inputs):
                        src_name, _ = parse_tensor_name(raw_inp)
                        if src_name in visiting:
                            raise ValueError(
                                f"Cycle detected in TensorFlow GraphDef at node {src_name!r}"
                            )
                        if src_name not in visited:
                            stack.append((src_name, False))
        return order


def parse_tensor_name(spec: str) -> tuple[str, int]:
    """Split ``'node_name:idx'`` or ``'node_name'`` into ``(node_name, output_index)``."""
    s = spec.lstrip("^")
    if ":" in s:
        name, idx_str = s.rsplit(":", 1)
        if idx_str.isascii() and idx_str.isdigit():
            return name, int(idx_str)
    return s, 0


# ============================================================================
# Low-level Protobuf Wire-Format Reader (Stdlib Only)
# ============================================================================
def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Malformed protobuf varint (>10 bytes)")
    raise ValueError("Truncated protobuf varint")


def _to_signed64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - 0x10000000000000000 if val >= 0x8000000000000000 else val


def _to_signed32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def _skip_field(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == 1:
        nxt = pos + 8
        if nxt > end:
            raise ValueError("Truncated 64-bit protobuf field")
        return nxt
    if wire_type == 2:
        length, pos = _read_varint(buf, pos, end)
        nxt = pos + length
        if nxt > end:
            raise ValueError("Truncated length-delimited protobuf field")
        return nxt
    if wire_type == 3:
        # Deprecated start-group: scan until matching end-group (wire_type == 4).
        depth = 1
        while depth > 0:
            if pos >= end:
                raise ValueError("Unterminated protobuf group")
            tag, pos = _read_varint(buf, pos, end)
            wt = tag & 0x7
            if wt == 3:
                depth += 1
            elif wt == 4:
                depth -= 1
            else:
                pos = _skip_field(buf, pos, end, wt)
        return pos
    if wire_type == 5:
        nxt = pos + 4
        if nxt > end:
            raise ValueError("Truncated 32-bit protobuf field")
        return nxt
    raise ValueError(f"Invalid protobuf wire type {wire_type}")


def _iter_fields(
    buf: memoryview, start: int, end: int
) -> typing.Iterator[tuple[int, int, int, int]]:
    """Yield ``(field_number, wire_type, val_start, val_end)`` for each field.

    For wire_type == 0 (varint), ``val_start`` holds the decoded unsigned int
    and ``val_end`` is unused (0). For wire types 1, 2, 5, ``[val_start:val_end]``
    is the exact payload slice inside ``buf``.
    """
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos, end)
            yield field_num, 0, val, 0
        elif wire_type == 1:
            nxt = pos + 8
            if nxt > end:
                raise ValueError("Truncated 64-bit protobuf field")
            yield field_num, 1, pos, nxt
            pos = nxt
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos, end)
            nxt = pos + length
            if nxt > end:
                raise ValueError("Truncated length-delimited protobuf field")
            yield field_num, 2, pos, nxt
            pos = nxt
        elif wire_type == 5:
            nxt = pos + 4
            if nxt > end:
                raise ValueError("Truncated 32-bit protobuf field")
            yield field_num, 5, pos, nxt
            pos = nxt
        else:
            pos = _skip_field(buf, pos, end, wire_type)


def _read_packed_varints(buf: memoryview, start: int, end: int) -> list[int]:
    out: list[int] = []
    pos = start
    while pos < end:
        v, pos = _read_varint(buf, pos, end)
        out.append(v)
    return out


# ============================================================================
# TensorFlow Proto Message Decoders
# ============================================================================
def _parse_tensor_shape(buf: memoryview, start: int, end: int) -> TfTensorShape:
    dims: list[int] = []
    unknown_rank = False
    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 2 and wt == 2:
            dim_size = 0
            for df, dwt, ds, _ in _iter_fields(buf, s, e):
                if df == 1 and dwt == 0:
                    dim_size = _to_signed64(ds)
            dims.append(dim_size)
        elif fnum == 3 and wt == 0:
            unknown_rank = bool(s)
    return TfTensorShape(dims=tuple(dims), unknown_rank=unknown_rank)


def _broadcast_tf_values(vals: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Apply TensorFlow's TensorProto repeat-last-element rule for short ``*_val`` lists."""
    expected = int(math.prod(shape)) if shape else 1
    if vals.size == expected:
        return vals.reshape(shape)
    if expected == 0:
        return np.empty(shape, dtype=vals.dtype)
    if vals.size == 0:
        if vals.dtype == object:
            out = np.empty(expected, dtype=object)
            out[:] = b""
            return out.reshape(shape)
        return np.zeros(shape, dtype=vals.dtype)
    if vals.size == 1:
        return np.full(shape, vals.item(), dtype=vals.dtype)
    if vals.size < expected:
        out = np.empty(expected, dtype=vals.dtype)
        out[: vals.size] = vals
        out[vals.size :] = vals[-1]
        return out.reshape(shape)
    return vals[:expected].reshape(shape)


def _decode_tf_string_content(
    content: memoryview, shape: tuple[int, ...]
) -> np.ndarray:
    """Decode TF ``DT_STRING`` ``tensor_content`` (varint-length-prefixed bytes)."""
    items: list[bytes] = []
    pos = 0
    end = len(content)
    while pos < end:
        slen, pos = _read_varint(content, pos, end)
        nxt = pos + slen
        if nxt > end:
            raise ValueError("Truncated DT_STRING element in tensor_content")
        items.append(bytes(content[pos:nxt]))
        pos = nxt
    arr = np.empty(len(items), dtype=object)
    arr[:] = items
    return _broadcast_tf_values(arr, shape)


def _bfloat16_u16_to_float32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _parse_tensor_proto(buf: memoryview, start: int, end: int) -> np.ndarray:
    dtype = int(TfDataType.DT_INVALID)
    shape = TfTensorShape()
    tensor_content: memoryview | None = None
    float_vals: list[float] = []
    double_vals: list[float] = []
    int_vals: list[int] = []
    int64_vals: list[int] = []
    bool_vals: list[bool] = []
    half_vals: list[int] = []
    uint32_vals: list[int] = []
    uint64_vals: list[int] = []
    scomplex_vals: list[float] = []
    dcomplex_vals: list[float] = []
    string_vals: list[bytes] = []

    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 1 and wt == 0:
            dtype = int(s)
        elif fnum == 2 and wt == 2:
            shape = _parse_tensor_shape(buf, s, e)
        elif fnum == 4 and wt == 2:
            tensor_content = buf[s:e]
        elif fnum == 5:
            if wt == 5:
                float_vals.append(struct.unpack_from("<f", buf, s)[0])
            elif wt == 2:
                float_vals.extend(np.frombuffer(buf[s:e], dtype="<f4").tolist())
        elif fnum == 6:
            if wt == 1:
                double_vals.append(struct.unpack_from("<d", buf, s)[0])
            elif wt == 2:
                double_vals.extend(np.frombuffer(buf[s:e], dtype="<f8").tolist())
        elif fnum == 7:
            if wt == 0:
                int_vals.append(_to_signed32(s))
            elif wt == 2:
                int_vals.extend(
                    _to_signed32(v) for v in _read_packed_varints(buf, s, e)
                )
        elif fnum == 8 and wt == 2:
            string_vals.append(bytes(buf[s:e]))
        elif fnum == 9:
            if wt == 5:
                scomplex_vals.append(struct.unpack_from("<f", buf, s)[0])
            elif wt == 2:
                scomplex_vals.extend(np.frombuffer(buf[s:e], dtype="<f4").tolist())
        elif fnum == 10:
            if wt == 0:
                int64_vals.append(_to_signed64(s))
            elif wt == 2:
                int64_vals.extend(
                    _to_signed64(v) for v in _read_packed_varints(buf, s, e)
                )
        elif fnum == 11:
            if wt == 0:
                bool_vals.append(bool(s))
            elif wt == 2:
                bool_vals.extend(bool(v) for v in _read_packed_varints(buf, s, e))
        elif fnum == 12:
            if wt == 1:
                dcomplex_vals.append(struct.unpack_from("<d", buf, s)[0])
            elif wt == 2:
                dcomplex_vals.extend(np.frombuffer(buf[s:e], dtype="<f8").tolist())
        elif fnum == 13:
            if wt == 0:
                half_vals.append(s & 0xFFFF)
            elif wt == 2:
                half_vals.extend(v & 0xFFFF for v in _read_packed_varints(buf, s, e))
        elif fnum == 16:
            if wt == 0:
                uint32_vals.append(s & 0xFFFFFFFF)
            elif wt == 2:
                uint32_vals.extend(
                    v & 0xFFFFFFFF for v in _read_packed_varints(buf, s, e)
                )
        elif fnum == 17:
            if wt == 0:
                uint64_vals.append(s & 0xFFFFFFFFFFFFFFFF)
            elif wt == 2:
                uint64_vals.extend(
                    v & 0xFFFFFFFFFFFFFFFF for v in _read_packed_varints(buf, s, e)
                )

    dims = shape.dims
    if dtype == TfDataType.DT_STRING:
        if tensor_content is not None:
            return _decode_tf_string_content(tensor_content, dims)
        arr = np.empty(len(string_vals), dtype=object)
        arr[:] = string_vals
        return _broadcast_tf_values(arr, dims)

    if dtype == TfDataType.DT_BFLOAT16:
        if tensor_content is not None:
            u16 = np.frombuffer(tensor_content, dtype="<u2").copy()
        else:
            u16 = np.asarray(half_vals, dtype=np.uint16)
        return _broadcast_tf_values(_bfloat16_u16_to_float32(u16), dims)

    np_dt = _TF_DTYPE_TO_NP.get(dtype)
    if np_dt is None:
        # Non-numeric metadata tensor (e.g. resource/variant) not used in math.
        return np.empty(0, dtype=np.uint8)

    if tensor_content is not None and len(tensor_content) > 0:
        raw = np.frombuffer(tensor_content, dtype=np_dt).copy()
        return _broadcast_tf_values(raw, dims)

    if dtype == TfDataType.DT_FLOAT:
        return _broadcast_tf_values(np.asarray(float_vals, dtype=np.float32), dims)
    if dtype == TfDataType.DT_DOUBLE:
        return _broadcast_tf_values(np.asarray(double_vals, dtype=np.float64), dims)
    if dtype in (
        TfDataType.DT_INT32,
        TfDataType.DT_INT16,
        TfDataType.DT_INT8,
        TfDataType.DT_UINT8,
        TfDataType.DT_UINT16,
    ):
        return _broadcast_tf_values(np.asarray(int_vals, dtype=np_dt), dims)
    if dtype == TfDataType.DT_INT64:
        return _broadcast_tf_values(np.asarray(int64_vals, dtype=np.int64), dims)
    if dtype == TfDataType.DT_BOOL:
        return _broadcast_tf_values(np.asarray(bool_vals, dtype=np.bool_), dims)
    if dtype == TfDataType.DT_HALF:
        u16 = np.asarray(half_vals, dtype=np.uint16)
        return _broadcast_tf_values(u16.view(np.dtype(np.float16)).copy(), dims)
    if dtype == TfDataType.DT_COMPLEX64:
        f = np.asarray(scomplex_vals, dtype=np.float32)
        c = f[0::2] + 1j * f[1::2] if f.size else np.empty(0, dtype=np.complex64)
        return _broadcast_tf_values(c.astype(np.complex64), dims)
    if dtype == TfDataType.DT_COMPLEX128:
        d = np.asarray(dcomplex_vals, dtype=np.float64)
        c = d[0::2] + 1j * d[1::2] if d.size else np.empty(0, dtype=np.complex128)
        return _broadcast_tf_values(c.astype(np.complex128), dims)
    if dtype == TfDataType.DT_UINT32:
        return _broadcast_tf_values(np.asarray(uint32_vals, dtype=np.uint32), dims)
    if dtype == TfDataType.DT_UINT64:
        return _broadcast_tf_values(np.asarray(uint64_vals, dtype=np.uint64), dims)
    return np.zeros(dims, dtype=np_dt)


def _parse_name_attr_list(
    buf: memoryview, start: int, end: int
) -> tuple[str, dict[str, TfAttrValue]]:
    name = ""
    attrs: dict[str, TfAttrValue] = {}
    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 1 and wt == 2:
            name = bytes(buf[s:e]).decode("utf-8")
        elif fnum == 2 and wt == 2:
            k = ""
            v = TfAttrValue("empty", None)
            for mf, mwt, ms, me in _iter_fields(buf, s, e):
                if mf == 1 and mwt == 2:
                    k = bytes(buf[ms:me]).decode("utf-8")
                elif mf == 2 and mwt == 2:
                    v = _parse_attr_value(buf, ms, me)
            if k:
                attrs[k] = v
    return name, attrs


def _parse_list_value(buf: memoryview, start: int, end: int) -> TfAttrValue:
    s_list: list[bytes] = []
    i_list: list[int] = []
    f_list: list[float] = []
    b_list: list[bool] = []
    t_list: list[int] = []
    sh_list: list[TfTensorShape] = []
    ten_list: list[np.ndarray] = []
    fn_list: list[tuple[str, dict[str, TfAttrValue]]] = []

    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 2 and wt == 2:
            s_list.append(bytes(buf[s:e]))
        elif fnum == 3:
            if wt == 0:
                i_list.append(_to_signed64(s))
            elif wt == 2:
                i_list.extend(_to_signed64(v) for v in _read_packed_varints(buf, s, e))
        elif fnum == 4:
            if wt == 5:
                f_list.append(struct.unpack_from("<f", buf, s)[0])
            elif wt == 2:
                f_list.extend(np.frombuffer(buf[s:e], dtype="<f4").tolist())
        elif fnum == 5:
            if wt == 0:
                b_list.append(bool(s))
            elif wt == 2:
                b_list.extend(bool(v) for v in _read_packed_varints(buf, s, e))
        elif fnum == 6:
            if wt == 0:
                t_list.append(int(s))
            elif wt == 2:
                t_list.extend(int(v) for v in _read_packed_varints(buf, s, e))
        elif fnum == 7 and wt == 2:
            sh_list.append(_parse_tensor_shape(buf, s, e))
        elif fnum == 8 and wt == 2:
            ten_list.append(_parse_tensor_proto(buf, s, e))
        elif fnum == 9 and wt == 2:
            fn_list.append(_parse_name_attr_list(buf, s, e))

    for kind, lst in (
        ("list_i", i_list),
        ("list_f", f_list),
        ("list_b", b_list),
        ("list_type", t_list),
        ("list_s", s_list),
        ("list_shape", sh_list),
        ("list_tensor", ten_list),
        ("list_func", fn_list),
    ):
        if lst:
            return TfAttrValue(kind, tuple(lst))
    return TfAttrValue("list_empty", ())


def _parse_attr_value(buf: memoryview, start: int, end: int) -> TfAttrValue:
    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 1 and wt == 2:
            return _parse_list_value(buf, s, e)
        if fnum == 2 and wt == 2:
            return TfAttrValue("s", bytes(buf[s:e]))
        if fnum == 3 and wt == 0:
            return TfAttrValue("i", _to_signed64(s))
        if fnum == 4 and wt == 5:
            return TfAttrValue("f", struct.unpack_from("<f", buf, s)[0])
        if fnum == 5 and wt == 0:
            return TfAttrValue("b", bool(s))
        if fnum == 6 and wt == 0:
            return TfAttrValue("type", int(s))
        if fnum == 7 and wt == 2:
            return TfAttrValue("shape", _parse_tensor_shape(buf, s, e))
        if fnum == 8 and wt == 2:
            return TfAttrValue("tensor", _parse_tensor_proto(buf, s, e))
        if fnum == 9 and wt == 2:
            return TfAttrValue("placeholder", bytes(buf[s:e]).decode("utf-8"))
        if fnum == 10 and wt == 2:
            return TfAttrValue("func", _parse_name_attr_list(buf, s, e))
    return TfAttrValue("empty", None)


def _parse_node_def(buf: memoryview, start: int, end: int) -> TfNodeDef:
    name = ""
    op = ""
    inputs: list[str] = []
    control_inputs: list[str] = []
    device = ""
    attrs: dict[str, TfAttrValue] = {}

    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 1 and wt == 2:
            name = bytes(buf[s:e]).decode("utf-8")
        elif fnum == 2 and wt == 2:
            op = bytes(buf[s:e]).decode("utf-8")
        elif fnum == 3 and wt == 2:
            inp = bytes(buf[s:e]).decode("utf-8")
            if inp.startswith("^"):
                control_inputs.append(inp[1:])
            else:
                inputs.append(inp)
        elif fnum == 4 and wt == 2:
            device = bytes(buf[s:e]).decode("utf-8")
        elif fnum == 5 and wt == 2:
            k = ""
            v = TfAttrValue("empty", None)
            for mf, mwt, ms, me in _iter_fields(buf, s, e):
                if mf == 1 and mwt == 2:
                    k = bytes(buf[ms:me]).decode("utf-8")
                elif mf == 2 and mwt == 2:
                    v = _parse_attr_value(buf, ms, me)
            attrs[k] = v

    return TfNodeDef(
        name=name,
        op=op,
        inputs=tuple(inputs),
        control_inputs=tuple(control_inputs),
        device=device,
        attrs=attrs,
    )


def _parse_op_def_signature(
    buf: memoryview, start: int, end: int
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    name = ""
    in_args: list[str] = []
    out_args: list[str] = []
    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 1 and wt == 2:
            name = bytes(buf[s:e]).decode("utf-8")
        elif fnum in (2, 3) and wt == 2:
            arg_name = ""
            for af, awt, a_s, a_e in _iter_fields(buf, s, e):
                if af == 1 and awt == 2:
                    arg_name = bytes(buf[a_s:a_e]).decode("utf-8")
            if fnum == 2:
                in_args.append(arg_name)
            else:
                out_args.append(arg_name)
    return name, tuple(in_args), tuple(out_args)


def _parse_function_def(buf: memoryview, start: int, end: int) -> TfFunctionDef:
    name = ""
    in_args: tuple[str, ...] = ()
    out_args: tuple[str, ...] = ()
    nodes: list[TfNodeDef] = []
    ret: dict[str, str] = {}
    for fnum, wt, s, e in _iter_fields(buf, start, end):
        if fnum == 1 and wt == 2:
            name, in_args, out_args = _parse_op_def_signature(buf, s, e)
        elif fnum == 3 and wt == 2:
            nodes.append(_parse_node_def(buf, s, e))
        elif fnum == 4 and wt == 2:
            rk = ""
            rv = ""
            for mf, mwt, ms, me in _iter_fields(buf, s, e):
                if mf == 1 and mwt == 2:
                    rk = bytes(buf[ms:me]).decode("utf-8")
                elif mf == 2 and mwt == 2:
                    rv = bytes(buf[ms:me]).decode("utf-8")
            ret[rk] = rv
    return TfFunctionDef(
        name=name,
        input_args=in_args,
        output_args=out_args,
        nodes=tuple(nodes),
        ret=ret,
    )


def parse_graph_def(data: bytes | bytearray | memoryview) -> TfGraphDef:
    """Decode serialized ``tensorflow.GraphDef`` protobuf bytes into :class:`TfGraphDef`."""
    mv = memoryview(data)
    nodes: list[TfNodeDef] = []
    functions: dict[str, TfFunctionDef] = {}
    for fnum, wt, s, e in _iter_fields(mv, 0, len(mv)):
        if fnum == 1 and wt == 2:
            nodes.append(_parse_node_def(mv, s, e))
        elif fnum == 2 and wt == 2:
            for lf, lwt, ls, le in _iter_fields(mv, s, e):
                if lf == 1 and lwt == 2:
                    fn = _parse_function_def(mv, ls, le)
                    if fn.name:
                        functions[fn.name] = fn
    return TfGraphDef(nodes=tuple(nodes), functions=functions)


def load_graph_def(
    source: TfGraphDef | bytes | bytearray | str | Path | typing.Any,
) -> TfGraphDef:
    """Load a :class:`TfGraphDef` from a ``.pb`` file, bytes, or live TF graph object.

    Accepts:
    - an already-decoded :class:`TfGraphDef`;
    - raw serialized protobuf ``bytes`` / ``bytearray``;
    - a filesystem path (``str`` or :class:`pathlib.Path`) to a frozen ``.pb`` file;
    - a live ``tf.compat.v1.GraphDef`` (via ``.SerializeToString()``);
    - a live ``tf.Graph`` (via ``.as_graph_def().SerializeToString()``); or
    - a live TF2 ``ConcreteFunction`` (via ``.graph.as_graph_def().SerializeToString()``).
    """
    if isinstance(source, TfGraphDef):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        return parse_graph_def(source)
    if isinstance(source, (str, Path)):
        return parse_graph_def(Path(source).read_bytes())
    if hasattr(source, "SerializeToString") and callable(source.SerializeToString):
        return parse_graph_def(source.SerializeToString())
    if hasattr(source, "as_graph_def") and callable(source.as_graph_def):
        return parse_graph_def(source.as_graph_def().SerializeToString())
    if hasattr(source, "graph") and hasattr(source.graph, "as_graph_def"):
        return parse_graph_def(source.graph.as_graph_def().SerializeToString())
    raise TypeError(
        f"Unsupported TensorFlow GraphDef source {type(source).__name__!r}; "
        "expected TfGraphDef, .pb path, serialized bytes, tf.GraphDef, tf.Graph, "
        "or TF ConcreteFunction."
    )


# ============================================================================
# Minimal Zero-Dependency Protobuf Wire-Format Encoder (for Tests & Tools)
# ============================================================================
def _encode_varint(val: int) -> bytes:
    val &= 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_tag(field_num: int, wire_type: int) -> bytes:
    return _encode_varint((field_num << 3) | wire_type)


def _encode_len_delim(field_num: int, payload: bytes) -> bytes:
    return _encode_tag(field_num, 2) + _encode_varint(len(payload)) + payload


def _encode_tensor_shape(shape: TfTensorShape | tuple[int, ...]) -> bytes:
    if isinstance(shape, TfTensorShape):
        if shape.unknown_rank:
            return _encode_tag(3, 0) + _encode_varint(1)
        dims = shape.dims
    else:
        dims = shape
    parts: list[bytes] = []
    for d in dims:
        dim_msg = _encode_tag(1, 0) + _encode_varint(int(d))
        parts.append(_encode_len_delim(2, dim_msg))
    return b"".join(parts)


def _encode_tensor_proto(arr: np.ndarray) -> bytes:
    arr_np = np.asarray(arr)
    if arr_np.ndim > 0:
        arr_np = np.ascontiguousarray(arr_np)
    if arr_np.dtype == object or arr_np.dtype.kind in ("S", "U"):
        tf_dt = TfDataType.DT_STRING
        parts = [
            _encode_tag(1, 0) + _encode_varint(int(tf_dt)),
            _encode_len_delim(2, _encode_tensor_shape(arr_np.shape)),
        ]
        for item in arr_np.ravel():
            b = item.encode("utf-8") if isinstance(item, str) else bytes(item)
            parts.append(_encode_len_delim(8, b))
        return b"".join(parts)
    native_dt = arr_np.dtype.newbyteorder("=")
    tf_dt = _NP_DTYPE_TO_TF[native_dt]
    le_dt = _TF_DTYPE_TO_NP[tf_dt]
    content = (
        arr_np.astype(le_dt, copy=False).tobytes()
        if arr_np.ndim == 0
        else np.ascontiguousarray(arr_np, dtype=le_dt).tobytes()
    )
    return b"".join(
        (
            _encode_tag(1, 0) + _encode_varint(int(tf_dt)),
            _encode_len_delim(2, _encode_tensor_shape(arr_np.shape)),
            _encode_len_delim(4, content),
        )
    )


def _encode_name_attr_list(
    val: str | tuple[str, typing.Mapping[str, TfAttrValue]],
) -> bytes:
    if isinstance(val, str):
        fn_name, fn_attrs = val, {}
    else:
        fn_name, fn_attrs = val
    parts = [_encode_len_delim(1, fn_name.encode("utf-8"))]
    for k, av in fn_attrs.items():
        entry = _encode_len_delim(1, k.encode("utf-8")) + _encode_len_delim(
            2, _encode_attr_value(av)
        )
        parts.append(_encode_len_delim(2, entry))
    return b"".join(parts)


def _encode_attr_value(av: TfAttrValue) -> bytes:
    if av.kind == "s":
        b = av.value.encode("utf-8") if isinstance(av.value, str) else bytes(av.value)
        return _encode_len_delim(2, b)
    if av.kind == "i":
        return _encode_tag(3, 0) + _encode_varint(int(av.value))
    if av.kind == "f":
        return _encode_tag(4, 5) + struct.pack("<f", float(av.value))
    if av.kind == "b":
        return _encode_tag(5, 0) + _encode_varint(1 if av.value else 0)
    if av.kind == "type":
        return _encode_tag(6, 0) + _encode_varint(int(av.value))
    if av.kind == "shape":
        sh = (
            av.value
            if isinstance(av.value, TfTensorShape)
            else TfTensorShape(tuple(av.value))
        )
        return _encode_len_delim(7, _encode_tensor_shape(sh))
    if av.kind == "tensor":
        return _encode_len_delim(8, _encode_tensor_proto(np.asarray(av.value)))
    if av.kind == "placeholder":
        return _encode_len_delim(9, str(av.value).encode("utf-8"))
    if av.kind == "func":
        return _encode_len_delim(10, _encode_name_attr_list(av.value))
    if av.kind == "list_i":
        packed = b"".join(_encode_varint(int(v)) for v in av.value)
        return _encode_len_delim(1, _encode_len_delim(3, packed))
    if av.kind == "list_f":
        packed = struct.pack(f"<{len(av.value)}f", *(float(v) for v in av.value))
        return _encode_len_delim(1, _encode_len_delim(4, packed))
    if av.kind == "list_b":
        packed = b"".join(_encode_varint(1 if v else 0) for v in av.value)
        return _encode_len_delim(1, _encode_len_delim(5, packed))
    if av.kind == "list_type":
        packed = b"".join(_encode_varint(int(v)) for v in av.value)
        return _encode_len_delim(1, _encode_len_delim(6, packed))
    if av.kind == "list_s":
        inner = b"".join(
            _encode_len_delim(2, v.encode() if isinstance(v, str) else bytes(v))
            for v in av.value
        )
        return _encode_len_delim(1, inner)
    if av.kind == "list_shape":
        inner = b"".join(
            _encode_len_delim(
                7,
                _encode_tensor_shape(
                    v if isinstance(v, TfTensorShape) else TfTensorShape(tuple(v))
                ),
            )
            for v in av.value
        )
        return _encode_len_delim(1, inner)
    if av.kind == "list_tensor":
        inner = b"".join(
            _encode_len_delim(8, _encode_tensor_proto(np.asarray(v))) for v in av.value
        )
        return _encode_len_delim(1, inner)
    if av.kind == "list_func":
        inner = b"".join(
            _encode_len_delim(9, _encode_name_attr_list(v)) for v in av.value
        )
        return _encode_len_delim(1, inner)
    if av.kind == "list_empty":
        return _encode_len_delim(1, b"")
    if av.kind == "empty":
        return b""
    raise ValueError(f"Unsupported TfAttrValue kind for encoding: {av.kind!r}")


def _encode_node_def(node: TfNodeDef) -> bytes:
    parts = [
        _encode_len_delim(1, node.name.encode("utf-8")),
        _encode_len_delim(2, node.op.encode("utf-8")),
    ]
    for inp in node.inputs:
        parts.append(_encode_len_delim(3, inp.encode("utf-8")))
    for cinp in node.control_inputs:
        parts.append(_encode_len_delim(3, f"^{cinp}".encode()))
    if node.device:
        parts.append(_encode_len_delim(4, node.device.encode("utf-8")))
    for k, av in node.attrs.items():
        entry = _encode_len_delim(1, k.encode("utf-8")) + _encode_len_delim(
            2, _encode_attr_value(av)
        )
        parts.append(_encode_len_delim(5, entry))
    return b"".join(parts)


def _encode_function_def(fn: TfFunctionDef) -> bytes:
    sig_parts = [_encode_len_delim(1, fn.name.encode("utf-8"))]
    for arg in fn.input_args:
        sig_parts.append(
            _encode_len_delim(2, _encode_len_delim(1, arg.encode("utf-8")))
        )
    for arg in fn.output_args:
        sig_parts.append(
            _encode_len_delim(3, _encode_len_delim(1, arg.encode("utf-8")))
        )
    parts = [_encode_len_delim(1, b"".join(sig_parts))]
    for nd in fn.nodes:
        parts.append(_encode_len_delim(3, _encode_node_def(nd)))
    for rk, rv in fn.ret.items():
        entry = _encode_len_delim(1, rk.encode("utf-8")) + _encode_len_delim(
            2, rv.encode("utf-8")
        )
        parts.append(_encode_len_delim(4, entry))
    return b"".join(parts)


def encode_graph_def(graph: TfGraphDef) -> bytes:
    """Serialize a :class:`TfGraphDef` back to standard TensorFlow protobuf bytes."""
    msgs: list[bytes] = [_encode_len_delim(1, _encode_node_def(n)) for n in graph.nodes]
    if graph.functions:
        lib_parts = [
            _encode_len_delim(1, _encode_function_def(fn))
            for fn in graph.functions.values()
        ]
        msgs.append(_encode_len_delim(2, b"".join(lib_parts)))
    return b"".join(msgs)
