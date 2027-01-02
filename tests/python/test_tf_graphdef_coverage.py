"""Comprehensive branch-coverage tests for ``generative_compiler.tf_graphdef``."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.array_api.tracer import ArrayApiTracer
from generative_compiler.tf_graphdef import (
    TfAttrValue,
    TfDataType,
    TfFunctionDef,
    TfGraphDef,
    TfGraphDefLowerer,
    TfNodeDef,
    TfTensorShape,
    compile_graphdef_function,
    encode_graph_def,
    inspect_unsupported_ops,
    load_graph_def,
    lower_graphdef_to_tensor_ir,
    parse_graph_def,
    parse_tensor_name,
    tf_dtype_to_ir_str,
)
from generative_compiler.tf_graphdef.lower import (
    _build_strided_slice_spec,
    _canonicalize_einsum,
    _extract_func_attr,
    _normalize_axis,
    _normalize_fn_tensor_ref,
    _resolve_reshape_shape,
    _sanitize_ir_name,
    _static_int,
    _static_int_tuple,
)
from generative_compiler.tf_graphdef.proto import (
    _broadcast_tf_values,
    _encode_len_delim,
    _encode_tag,
    _encode_tensor_shape,
    _encode_varint,
    _iter_fields,
    _read_varint,
    _skip_field,
)

if TYPE_CHECKING:
    from pathlib import Path


def _const(name: str, arr: Any) -> TfNodeDef:
    return TfNodeDef(
        name=name,
        op="Const",
        attrs={"value": TfAttrValue("tensor", np.asarray(arr))},
    )


def _ph(
    name: str,
    dtype: TfDataType = TfDataType.DT_DOUBLE,
    shape: tuple[int, ...] = (),
) -> TfNodeDef:
    return TfNodeDef(
        name=name,
        op="Placeholder",
        attrs={
            "dtype": TfAttrValue("type", int(dtype)),
            "shape": TfAttrValue("shape", TfTensorShape(shape)),
        },
    )


def _wrap_tensor_proto_in_graph(tensor_msg: bytes, node_name: str = "c") -> bytes:
    """Wrap raw TensorProto bytes into a single-Const GraphDef wire message."""
    attr_val = _encode_len_delim(8, tensor_msg)
    map_entry = _encode_len_delim(1, b"value") + _encode_len_delim(2, attr_val)
    node_msg = (
        _encode_len_delim(1, node_name.encode("utf-8"))
        + _encode_len_delim(2, b"Const")
        + _encode_len_delim(5, map_entry)
    )
    return _encode_len_delim(1, node_msg)


def _float32_to_bfloat16_u16(arr: np.ndarray) -> np.ndarray:
    return (np.asarray(arr, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )


# ============================================================================
# proto.py coverage
# ============================================================================


def test_tf_dtype_to_ir_str_all_variants() -> None:
    """Cover every DataType mapping branch and invalid/unsupported errors."""
    assert tf_dtype_to_ir_str(TfDataType.DT_DOUBLE) == "float64"
    for dt in (TfDataType.DT_FLOAT, TfDataType.DT_HALF, TfDataType.DT_BFLOAT16):
        assert tf_dtype_to_ir_str(dt) == "float32"
    assert tf_dtype_to_ir_str(TfDataType.DT_COMPLEX128) == "complex128"
    assert tf_dtype_to_ir_str(TfDataType.DT_COMPLEX64) == "complex64"
    assert tf_dtype_to_ir_str(TfDataType.DT_BOOL) == "bool"
    for dt in (
        TfDataType.DT_INT64,
        TfDataType.DT_INT32,
        TfDataType.DT_INT16,
        TfDataType.DT_INT8,
        TfDataType.DT_UINT8,
        TfDataType.DT_UINT16,
        TfDataType.DT_UINT32,
        TfDataType.DT_UINT64,
    ):
        assert tf_dtype_to_ir_str(dt) == "int64"
    assert tf_dtype_to_ir_str(TfDataType.DT_INVALID) == "float32"
    assert tf_dtype_to_ir_str(TfDataType.DT_INVALID, "float64") == "float64"
    with pytest.raises(ValueError, match="Unsupported TensorFlow DataType"):
        tf_dtype_to_ir_str(TfDataType.DT_STRING)
    with pytest.raises(ValueError, match="Unsupported TensorFlow DataType"):
        tf_dtype_to_ir_str(999)


def test_node_attr_getters_and_parse_tensor_name() -> None:
    """Exercise all TfNodeDef.attr_* getters (hit, missing, wrong kind) and parse_tensor_name."""
    shape = TfTensorShape((2, 3))
    arr = np.array([1.0, 2.0], dtype=np.float32)
    node = TfNodeDef(
        name="n",
        op="TestOp",
        attrs={
            "i": TfAttrValue("i", -7),
            "f": TfAttrValue("f", 1.5),
            "b": TfAttrValue("b", True),
            "s": TfAttrValue("s", b"abc"),
            "t": TfAttrValue("type", int(TfDataType.DT_INT64)),
            "sh": TfAttrValue("shape", shape),
            "ten": TfAttrValue("tensor", arr),
            "li": TfAttrValue("list_i", (1, 2, 3)),
        },
    )
    assert node.attr_i("i") == -7
    assert node.attr_i("missing", 99) == 99
    assert node.attr_i("f", 42) == 42
    assert node.attr_f("f") == pytest.approx(1.5)
    assert node.attr_f("missing", 3.5) == pytest.approx(3.5)
    assert node.attr_b("b") is True
    assert node.attr_b("missing", False) is False
    assert node.attr_s("s") == b"abc"
    assert node.attr_s("missing", b"def") == b"def"
    assert node.attr_type("t") == int(TfDataType.DT_INT64)
    assert node.attr_type("missing") == int(TfDataType.DT_INVALID)
    assert node.attr_shape("sh") == shape
    assert node.attr_shape("missing") is None
    assert node.attr_shape("i") is None
    assert np.array_equal(node.attr_tensor("ten"), arr)
    assert node.attr_tensor("missing") is None
    assert node.attr_list("li") == (1, 2, 3)
    assert node.attr_list("missing") == ()
    assert node.attr_list("i") == ()

    assert parse_tensor_name("node:2") == ("node", 2)
    assert parse_tensor_name("^ctrl:1") == ("ctrl", 1)
    assert parse_tensor_name("node:non_digit") == ("node:non_digit", 0)
    assert parse_tensor_name("plain") == ("plain", 0)


def test_prune_to_outputs_diamond_cycles_and_missing() -> None:
    """Cover duplicate outputs, diamond DAG, stop_nodes, cycle errors, and missing nodes."""
    diamond = TfGraphDef(
        nodes=(
            _ph("a"),
            TfNodeDef("b", "Identity", inputs=("a",)),
            TfNodeDef("c", "Identity", inputs=("a",)),
            TfNodeDef("d", "Add", inputs=("b", "c"), control_inputs=("unused",)),
            TfNodeDef("unused", "NoOp"),
        )
    )
    ordered = diamond.prune_to_outputs(["d:0", "d"])
    assert [n.name for n in ordered] == ["a", "b", "c", "d"]

    # Repeated input to same node triggers visited check on stack pop.
    dup_inp = TfGraphDef(
        nodes=(
            _ph("x"),
            TfNodeDef("y", "Add", inputs=("x", "x")),
        )
    )
    assert [n.name for n in dup_inp.prune_to_outputs(["y"])] == ["x", "y"]

    # Stop node prevents traversal into missing upstream input.
    with_stop = TfGraphDef(
        nodes=(
            TfNodeDef("cut", "Identity", inputs=("nonexistent",)),
            TfNodeDef("out", "Identity", inputs=("cut",)),
        )
    )
    assert [
        n.name for n in with_stop.prune_to_outputs(["out"], stop_nodes={"cut"})
    ] == ["cut", "out"]

    # Cycle detection (2-node cycle and self-cycle).
    cyc = TfGraphDef(
        nodes=(
            TfNodeDef("u", "Identity", inputs=("v",)),
            TfNodeDef("v", "Identity", inputs=("u",)),
        )
    )
    with pytest.raises(ValueError, match="Cycle detected"):
        cyc.prune_to_outputs(["u"])

    self_cyc = TfGraphDef(nodes=(TfNodeDef("s", "Identity", inputs=("s",)),))
    with pytest.raises(ValueError, match="Cycle detected"):
        self_cyc.prune_to_outputs(["s"])

    # Missing node reference.
    missing = TfGraphDef(nodes=(TfNodeDef("o", "Identity", inputs=("ghost",)),))
    with pytest.raises(KeyError, match="missing node"):
        missing.prune_to_outputs(["o"])


def test_wire_format_skip_field_and_malformed_errors() -> None:
    """Exercise _read_varint, _skip_field (all wire types & groups), and _iter_fields errors."""
    # _read_varint errors: >10 bytes and truncated
    with pytest.raises(ValueError, match=">10 bytes"):
        _read_varint(memoryview(b"\x80" * 11), 0, 11)
    with pytest.raises(ValueError, match="Truncated protobuf varint"):
        _read_varint(memoryview(b"\x80"), 0, 1)

    # _skip_field across wire types 0, 1, 2, 3 (nested group with 0,1,2,5,3/4), 5
    # Build a group (field 9, wt=3) containing:
    #   field 1 wt=0 (varint 42)
    #   field 2 wt=1 (8 bytes)
    #   field 3 wt=2 (len 3: b"abc")
    #   field 4 wt=5 (4 bytes)
    #   nested group field 5 wt=3 .. field 5 wt=4
    # terminated by field 9 wt=4.
    group_payload = (
        _encode_tag(1, 0)
        + _encode_varint(42)
        + _encode_tag(2, 1)
        + b"\x00" * 8
        + _encode_len_delim(3, b"abc")
        + _encode_tag(4, 5)
        + b"\x00" * 4
        + _encode_tag(5, 3)
        + _encode_tag(6, 0)
        + _encode_varint(1)
        + _encode_tag(5, 4)
        + _encode_tag(9, 4)
    )
    msg_with_group = (
        _encode_tag(9, 3) + group_payload + _encode_tag(1, 0) + _encode_varint(7)
    )
    fields = list(_iter_fields(memoryview(msg_with_group), 0, len(msg_with_group)))
    assert fields == [(1, 0, 7, 0)]

    # Direct _skip_field truncation and invalid wire type checks
    assert _skip_field(memoryview(b"\x05"), 0, 1, 0) == 1
    assert _skip_field(memoryview(b"\x00" * 8), 0, 8, 1) == 8
    assert _skip_field(memoryview(b"\x02ab"), 0, 3, 2) == 3
    assert _skip_field(memoryview(b"\x00" * 4), 0, 4, 5) == 4

    with pytest.raises(ValueError, match="Truncated 64-bit"):
        _skip_field(memoryview(b"\x00" * 4), 0, 4, 1)
    with pytest.raises(ValueError, match="Truncated length-delimited"):
        _skip_field(memoryview(b"\x05ab"), 0, 3, 2)
    with pytest.raises(ValueError, match="Unterminated protobuf group"):
        _skip_field(memoryview(_encode_tag(1, 0) + _encode_varint(1)), 0, 2, 3)
    with pytest.raises(ValueError, match="Truncated 32-bit"):
        _skip_field(memoryview(b"\x00" * 2), 0, 2, 5)
    with pytest.raises(ValueError, match="Invalid protobuf wire type"):
        _skip_field(memoryview(b""), 0, 0, 6)

    # _iter_fields truncation checks for wire types 1, 2, 5
    bad_wt1 = _encode_tag(1, 1) + b"\x00" * 4
    with pytest.raises(ValueError, match="Truncated 64-bit"):
        list(_iter_fields(memoryview(bad_wt1), 0, len(bad_wt1)))
    bad_wt2 = _encode_tag(1, 2) + _encode_varint(10) + b"abc"
    with pytest.raises(ValueError, match="Truncated length-delimited"):
        list(_iter_fields(memoryview(bad_wt2), 0, len(bad_wt2)))
    bad_wt5 = _encode_tag(1, 5) + b"\x00" * 2
    with pytest.raises(ValueError, match="Truncated 32-bit"):
        list(_iter_fields(memoryview(bad_wt5), 0, len(bad_wt5)))


def test_tensor_proto_all_dtypes_packed_unpacked_and_broadcast() -> None:
    """Cover every TensorProto dtype, packed & unpacked *_val fields, bfloat16, string, and broadcast rules."""
    # 1. Roundtrip via encode_graph_def for all NumPy dtypes + string types + 0-size tensors
    arrays: dict[str, np.ndarray] = {
        "f32": np.array([[1.5, -2.5], [3.0, 0.0]], dtype=np.float32),
        "f64": np.array([1.25, -3.5], dtype=np.float64),
        "f16": np.array([0.5, -1.5], dtype=np.float16),
        "i8": np.array([-128, 0, 127], dtype=np.int8),
        "u8": np.array([0, 128, 255], dtype=np.uint8),
        "i16": np.array([-32000, 32000], dtype=np.int16),
        "u16": np.array([0, 65000], dtype=np.uint16),
        "i32": np.array([-100, 200], dtype=np.int32),
        "u32": np.array([0, 3_000_000_000], dtype=np.uint32),
        "i64": np.array([-(1 << 40), 1 << 40], dtype=np.int64),
        "u64": np.array([0, 1 << 60], dtype=np.uint64),
        "bool": np.array([True, False, True], dtype=np.bool_),
        "c64": np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex64),
        "c128": np.array([1.0 - 2.0j, 4.0 + 5.0j], dtype=np.complex128),
        "str_u": np.array(["hello", "world"]),
        "str_s": np.array([b"foo", b"bar"]),
        "empty_f32": np.empty((0, 3), dtype=np.float32),
    }
    g = TfGraphDef(nodes=tuple(_const(k, v) for k, v in arrays.items()))
    decoded = parse_graph_def(encode_graph_def(g)).node_map()
    for k, expected in arrays.items():
        got = decoded[k].attr_tensor("value")
        assert got is not None
        assert got.shape == expected.shape
        if expected.dtype.kind in ("U", "S"):
            exp_bytes = [
                x.encode("utf-8") if isinstance(x, str) else bytes(x)
                for x in expected.ravel()
            ]
            assert list(got.ravel()) == exp_bytes
        else:
            assert got.dtype == expected.dtype
            np.testing.assert_array_equal(got, expected)

    # 2. Direct _broadcast_tf_values edge cases
    empty_num = _broadcast_tf_values(np.empty(0, dtype=np.float32), (2, 2))
    assert empty_num.shape == (2, 2) and np.all(empty_num == 0.0)
    empty_obj = _broadcast_tf_values(np.empty(0, dtype=object), (2,))
    assert list(empty_obj) == [b"", b""]
    repeat_last = _broadcast_tf_values(np.array([1, 2], dtype=np.int32), (4,))
    np.testing.assert_array_equal(repeat_last, np.array([1, 2, 2, 2], dtype=np.int32))
    trunc = _broadcast_tf_values(np.array([1, 2, 3, 4], dtype=np.int32), (2,))
    np.testing.assert_array_equal(trunc, np.array([1, 2], dtype=np.int32))
    zero_exp = _broadcast_tf_values(np.array([1, 2], dtype=np.int32), (0, 2))
    assert zero_exp.shape == (0, 2)

    # 3. Hand-crafted TensorProto for EVERY *_val field (unpacked AND packed),
    #    DT_BFLOAT16 (tensor_content & half_val), DT_STRING (tensor_content & truncated),
    #    and DT_RESOURCE (unsupported non-numeric fallback).
    def _decode_single(tensor_msg: bytes) -> np.ndarray:
        gd = parse_graph_def(_wrap_tensor_proto_in_graph(tensor_msg))
        out = gd.node_map()["c"].attr_tensor("value")
        assert out is not None
        return out

    sh2 = _encode_len_delim(2, _encode_tensor_shape((2,)))
    sh3 = _encode_len_delim(2, _encode_tensor_shape((3,)))

    # float_val unpacked (field 5, wt=5) and packed (wt=2)
    f_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_FLOAT)
        + sh2
        + _encode_tag(5, 5)
        + struct.pack("<f", 0.25)
        + _encode_tag(5, 5)
        + struct.pack("<f", -0.75)
    )
    np.testing.assert_allclose(
        _decode_single(f_unp), np.array([0.25, -0.75], dtype=np.float32)
    )
    f_packed = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_FLOAT)
        + sh2
        + _encode_len_delim(5, struct.pack("<2f", 1.25, -2.5))
    )
    np.testing.assert_allclose(
        _decode_single(f_packed), np.array([1.25, -2.5], dtype=np.float32)
    )

    # double_val unpacked (field 6, wt=1) and packed (wt=2)
    d_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_DOUBLE)
        + sh2
        + _encode_tag(6, 1)
        + struct.pack("<d", 3.25)
        + _encode_tag(6, 1)
        + struct.pack("<d", -4.5)
    )
    np.testing.assert_allclose(
        _decode_single(d_unp), np.array([3.25, -4.5], dtype=np.float64)
    )
    d_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_DOUBLE)
        + sh2
        + _encode_len_delim(6, struct.pack("<2d", 0.5, 1.5))
    )
    np.testing.assert_allclose(
        _decode_single(d_pk), np.array([0.5, 1.5], dtype=np.float64)
    )

    # int_val unpacked (field 7, wt=0) and packed (wt=2) across DT_INT32, DT_INT8, DT_UINT8, DT_INT16
    i_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_INT32)
        + sh2
        + _encode_tag(7, 0)
        + _encode_varint(-5)
        + _encode_tag(7, 0)
        + _encode_varint(12)
    )
    np.testing.assert_array_equal(
        _decode_single(i_unp), np.array([-5, 12], dtype=np.int32)
    )
    i_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_INT8)
        + sh2
        + _encode_len_delim(7, _encode_varint(-3) + _encode_varint(7))
    )
    np.testing.assert_array_equal(
        _decode_single(i_pk), np.array([-3, 7], dtype=np.int8)
    )

    # scomplex_val unpacked (field 9, wt=5), packed (wt=2), and empty
    sc_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_COMPLEX64)
        + sh2
        + _encode_tag(9, 5)
        + struct.pack("<f", 1.0)
        + _encode_tag(9, 5)
        + struct.pack("<f", 2.0)
        + _encode_tag(9, 5)
        + struct.pack("<f", 3.0)
        + _encode_tag(9, 5)
        + struct.pack("<f", -4.0)
    )
    np.testing.assert_allclose(
        _decode_single(sc_unp), np.array([1 + 2j, 3 - 4j], dtype=np.complex64)
    )
    sc_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_COMPLEX64)
        + sh2
        + _encode_len_delim(9, struct.pack("<4f", 5.0, 6.0, 7.0, 8.0))
    )
    np.testing.assert_allclose(
        _decode_single(sc_pk), np.array([5 + 6j, 7 + 8j], dtype=np.complex64)
    )
    sc_empty = _encode_tag(1, 0) + _encode_varint(TfDataType.DT_COMPLEX64) + sh2
    np.testing.assert_allclose(
        _decode_single(sc_empty), np.zeros(2, dtype=np.complex64)
    )

    # int64_val unpacked (field 10, wt=0) and packed (wt=2)
    i64_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_INT64)
        + sh2
        + _encode_tag(10, 0)
        + _encode_varint(-1000)
        + _encode_tag(10, 0)
        + _encode_varint(2000)
    )
    np.testing.assert_array_equal(
        _decode_single(i64_unp), np.array([-1000, 2000], dtype=np.int64)
    )
    i64_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_INT64)
        + sh2
        + _encode_len_delim(10, _encode_varint(-7) + _encode_varint(9))
    )
    np.testing.assert_array_equal(
        _decode_single(i64_pk), np.array([-7, 9], dtype=np.int64)
    )

    # bool_val unpacked (field 11, wt=0) and packed (wt=2)
    b_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_BOOL)
        + sh2
        + _encode_tag(11, 0)
        + _encode_varint(1)
        + _encode_tag(11, 0)
        + _encode_varint(0)
    )
    np.testing.assert_array_equal(_decode_single(b_unp), np.array([True, False]))
    b_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_BOOL)
        + sh2
        + _encode_len_delim(11, _encode_varint(0) + _encode_varint(1))
    )
    np.testing.assert_array_equal(_decode_single(b_pk), np.array([False, True]))

    # dcomplex_val unpacked (field 12, wt=1), packed (wt=2), and empty
    dc_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_COMPLEX128)
        + sh2
        + _encode_tag(12, 1)
        + struct.pack("<d", 1.0)
        + _encode_tag(12, 1)
        + struct.pack("<d", -1.0)
        + _encode_tag(12, 1)
        + struct.pack("<d", 2.0)
        + _encode_tag(12, 1)
        + struct.pack("<d", 3.0)
    )
    np.testing.assert_allclose(
        _decode_single(dc_unp), np.array([1 - 1j, 2 + 3j], dtype=np.complex128)
    )
    dc_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_COMPLEX128)
        + sh2
        + _encode_len_delim(12, struct.pack("<4d", 2.0, 4.0, 6.0, 8.0))
    )
    np.testing.assert_allclose(
        _decode_single(dc_pk), np.array([2 + 4j, 6 + 8j], dtype=np.complex128)
    )
    dc_empty = _encode_tag(1, 0) + _encode_varint(TfDataType.DT_COMPLEX128) + sh2
    np.testing.assert_allclose(
        _decode_single(dc_empty), np.zeros(2, dtype=np.complex128)
    )

    # half_val unpacked (field 13, wt=0) and packed (wt=2) for DT_HALF and DT_BFLOAT16
    f16_bits = np.array([1.5, -2.0], dtype=np.float16).view(np.uint16)
    h_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_HALF)
        + sh2
        + _encode_tag(13, 0)
        + _encode_varint(int(f16_bits[0]))
        + _encode_tag(13, 0)
        + _encode_varint(int(f16_bits[1]))
    )
    np.testing.assert_allclose(
        _decode_single(h_unp), np.array([1.5, -2.0], dtype=np.float16)
    )
    h_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_HALF)
        + sh2
        + _encode_len_delim(
            13, _encode_varint(int(f16_bits[0])) + _encode_varint(int(f16_bits[1]))
        )
    )
    np.testing.assert_allclose(
        _decode_single(h_pk), np.array([1.5, -2.0], dtype=np.float16)
    )

    bf16_u16 = _float32_to_bfloat16_u16(np.array([1.5, -2.0, 4.0], dtype=np.float32))
    bf16_content = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_BFLOAT16)
        + sh3
        + _encode_len_delim(4, bf16_u16.astype("<u2").tobytes())
    )
    np.testing.assert_allclose(
        _decode_single(bf16_content), np.array([1.5, -2.0, 4.0], dtype=np.float32)
    )
    bf16_halfval = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_BFLOAT16)
        + sh2
        + _encode_len_delim(
            13, _encode_varint(int(bf16_u16[0])) + _encode_varint(int(bf16_u16[1]))
        )
    )
    np.testing.assert_allclose(
        _decode_single(bf16_halfval), np.array([1.5, -2.0], dtype=np.float32)
    )

    # uint32_val (field 16) and uint64_val (field 17) unpacked & packed
    u32_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_UINT32)
        + sh2
        + _encode_tag(16, 0)
        + _encode_varint(10)
        + _encode_tag(16, 0)
        + _encode_varint(20)
    )
    np.testing.assert_array_equal(
        _decode_single(u32_unp), np.array([10, 20], dtype=np.uint32)
    )
    u32_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_UINT32)
        + sh2
        + _encode_len_delim(16, _encode_varint(30) + _encode_varint(40))
    )
    np.testing.assert_array_equal(
        _decode_single(u32_pk), np.array([30, 40], dtype=np.uint32)
    )
    u64_unp = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_UINT64)
        + sh2
        + _encode_tag(17, 0)
        + _encode_varint(100)
        + _encode_tag(17, 0)
        + _encode_varint(200)
    )
    np.testing.assert_array_equal(
        _decode_single(u64_unp), np.array([100, 200], dtype=np.uint64)
    )
    u64_pk = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_UINT64)
        + sh2
        + _encode_len_delim(17, _encode_varint(300) + _encode_varint(400))
    )
    np.testing.assert_array_equal(
        _decode_single(u64_pk), np.array([300, 400], dtype=np.uint64)
    )

    # DT_STRING via tensor_content (valid and truncated)
    str_content = _encode_varint(2) + b"hi" + _encode_varint(3) + b"bye"
    s_msg = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_STRING)
        + sh2
        + _encode_len_delim(4, str_content)
    )
    assert list(_decode_single(s_msg)) == [b"hi", b"bye"]

    s_trunc = (
        _encode_tag(1, 0)
        + _encode_varint(TfDataType.DT_STRING)
        + sh2
        + _encode_len_delim(4, _encode_varint(10) + b"short")
    )
    with pytest.raises(ValueError, match="Truncated DT_STRING"):
        _decode_single(s_trunc)

    # Non-numeric metadata tensor (DT_RESOURCE) -> empty uint8
    res_msg = _encode_tag(1, 0) + _encode_varint(TfDataType.DT_RESOURCE)
    res_arr = _decode_single(res_msg)
    assert res_arr.dtype == np.uint8 and res_arr.size == 0


def test_attr_value_all_kinds_roundtrip_and_unpacked_lists() -> None:
    """Roundtrip every TfAttrValue kind, unknown_rank shapes, node.device, and unpacked list fields."""
    node = TfNodeDef(
        name="all_attrs",
        op="CustomAttrs",
        inputs=("in0",),
        control_inputs=("ctrl_dep",),
        device="/job:localhost/replica:0/task:0/device:CPU:0",
        attrs={
            "s_bytes": TfAttrValue("s", b"bytes_val"),
            "s_str": TfAttrValue("s", "str_val"),
            "i_neg": TfAttrValue("i", -123456),
            "f_val": TfAttrValue("f", 2.25),
            "b_true": TfAttrValue("b", True),
            "b_false": TfAttrValue("b", False),
            "dt": TfAttrValue("type", int(TfDataType.DT_FLOAT)),
            "sh_known": TfAttrValue("shape", TfTensorShape((2, -1, 4))),
            "sh_unknown": TfAttrValue("shape", TfTensorShape(unknown_rank=True)),
            "sh_tuple": TfAttrValue("shape", (3, 5)),
            "ten": TfAttrValue("tensor", np.array([1, 2], dtype=np.int32)),
            "ph": TfAttrValue("placeholder", "T"),
            "fn_str": TfAttrValue("func", "my_fn"),
            "fn_full": TfAttrValue("func", ("my_fn2", {"k": TfAttrValue("i", 5)})),
            "list_i": TfAttrValue("list_i", (-1, 0, 7)),
            "list_f": TfAttrValue("list_f", (0.5, -1.5)),
            "list_b": TfAttrValue("list_b", (True, False, True)),
            "list_type": TfAttrValue(
                "list_type", (int(TfDataType.DT_FLOAT), int(TfDataType.DT_INT32))
            ),
            "list_s": TfAttrValue("list_s", (b"a", "b")),
            "list_shape": TfAttrValue(
                "list_shape",
                (TfTensorShape((1, 2)), (3, 4), TfTensorShape(unknown_rank=True)),
            ),
            "list_tensor": TfAttrValue(
                "list_tensor",
                (np.array([1.0], dtype=np.float32), np.array([2.0], dtype=np.float32)),
            ),
            "list_func": TfAttrValue(
                "list_func",
                ("f1", ("f2", {"alpha": TfAttrValue("f", 0.25)})),
            ),
            "list_empty": TfAttrValue("list_empty", ()),
            "empty": TfAttrValue("empty", None),
        },
    )
    rt = parse_graph_def(encode_graph_def(TfGraphDef(nodes=(node,)))).node_map()[
        "all_attrs"
    ]
    assert rt.device == "/job:localhost/replica:0/task:0/device:CPU:0"
    assert rt.inputs == ("in0",)
    assert rt.control_inputs == ("ctrl_dep",)
    assert rt.attr_s("s_bytes") == b"bytes_val"
    assert rt.attr_s("s_str") == b"str_val"
    assert rt.attr_i("i_neg") == -123456
    assert rt.attr_f("f_val") == pytest.approx(2.25)
    assert rt.attr_b("b_true") is True
    assert rt.attr_b("b_false") is False
    assert rt.attr_type("dt") == int(TfDataType.DT_FLOAT)
    assert rt.attr_shape("sh_known") == TfTensorShape((2, -1, 4))
    assert rt.attr_shape("sh_unknown") == TfTensorShape(unknown_rank=True)
    assert rt.attr_shape("sh_tuple") == TfTensorShape((3, 5))
    assert rt.attrs["ph"] == TfAttrValue("placeholder", "T")
    assert rt.attrs["fn_str"] == TfAttrValue("func", ("my_fn", {}))
    assert rt.attrs["fn_full"] == TfAttrValue(
        "func", ("my_fn2", {"k": TfAttrValue("i", 5)})
    )
    assert rt.attr_list("list_i") == (-1, 0, 7)
    assert rt.attr_list("list_f") == pytest.approx((0.5, -1.5))
    assert rt.attr_list("list_b") == (True, False, True)
    assert rt.attr_list("list_type") == (
        int(TfDataType.DT_FLOAT),
        int(TfDataType.DT_INT32),
    )
    assert rt.attr_list("list_s") == (b"a", b"b")
    assert rt.attr_list("list_shape") == (
        TfTensorShape((1, 2)),
        TfTensorShape((3, 4)),
        TfTensorShape(unknown_rank=True),
    )
    assert len(rt.attr_list("list_tensor")) == 2
    assert rt.attr_list("list_func")[0] == ("f1", {})
    assert rt.attr_list("list_func")[1][0] == "f2"
    assert rt.attrs["list_empty"] == TfAttrValue("list_empty", ())
    assert rt.attrs["empty"] == TfAttrValue("empty", None)

    # Unsupported TfAttrValue kind raises ValueError during encode.
    bad_node = TfNodeDef("bad", "Op", attrs={"x": TfAttrValue("bogus", 1)})
    with pytest.raises(ValueError, match="Unsupported TfAttrValue kind"):
        encode_graph_def(TfGraphDef(nodes=(bad_node,)))

    # Manually craft unpacked ListValue fields (3:i, 4:f, 5:b, 6:type) to cover unpacked decoder paths.
    def _wrap_list_attr(key: str, list_payload: bytes) -> bytes:
        av = _encode_len_delim(1, list_payload)
        entry = _encode_len_delim(1, key.encode()) + _encode_len_delim(2, av)
        return _encode_len_delim(5, entry)

    node_raw = (
        _encode_len_delim(1, b"unp_lists")
        + _encode_len_delim(2, b"Op")
        + _wrap_list_attr(
            "li",
            _encode_tag(3, 0)
            + _encode_varint(-2)
            + _encode_tag(3, 0)
            + _encode_varint(5),
        )
        + _wrap_list_attr(
            "lf",
            _encode_tag(4, 5)
            + struct.pack("<f", 1.5)
            + _encode_tag(4, 5)
            + struct.pack("<f", -0.5),
        )
        + _wrap_list_attr(
            "lb",
            _encode_tag(5, 0)
            + _encode_varint(1)
            + _encode_tag(5, 0)
            + _encode_varint(0),
        )
        + _wrap_list_attr(
            "lt",
            _encode_tag(6, 0)
            + _encode_varint(TfDataType.DT_DOUBLE)
            + _encode_tag(6, 0)
            + _encode_varint(TfDataType.DT_BOOL),
        )
    )
    unp_node = parse_graph_def(_encode_len_delim(1, node_raw)).node_map()["unp_lists"]
    assert unp_node.attr_list("li") == (-2, 5)
    assert unp_node.attr_list("lf") == pytest.approx((1.5, -0.5))
    assert unp_node.attr_list("lb") == (True, False)
    assert unp_node.attr_list("lt") == (
        int(TfDataType.DT_DOUBLE),
        int(TfDataType.DT_BOOL),
    )


def test_load_graph_def_all_sources_and_errors(tmp_path: Path) -> None:
    """Cover every source type accepted by load_graph_def plus TypeError fallback."""
    g = TfGraphDef(nodes=(_const("k", np.int32(3)),))
    raw = encode_graph_def(g)
    pb_path = tmp_path / "g.pb"
    pb_path.write_bytes(raw)

    assert load_graph_def(g) is g
    assert "k" in load_graph_def(raw).node_map()
    assert "k" in load_graph_def(bytearray(raw)).node_map()
    assert "k" in load_graph_def(memoryview(raw)).node_map()
    assert "k" in load_graph_def(str(pb_path)).node_map()
    assert "k" in load_graph_def(pb_path).node_map()

    class _FakeGraphDef:
        def SerializeToString(self) -> bytes:
            return raw

    class _FakeGraph:
        def as_graph_def(self) -> _FakeGraphDef:
            return _FakeGraphDef()

    class _FakeConcreteFn:
        graph = _FakeGraph()

    assert "k" in load_graph_def(_FakeGraphDef()).node_map()
    assert "k" in load_graph_def(_FakeGraph()).node_map()
    assert "k" in load_graph_def(_FakeConcreteFn()).node_map()

    with pytest.raises(TypeError, match="Unsupported TensorFlow GraphDef source"):
        load_graph_def(12345)


# ============================================================================
# lower.py helper & validation coverage
# ============================================================================


def test_lower_helpers_einsum_strided_slice_and_validation() -> None:
    """Exercise helper functions in lower.py across all edge cases and error branches."""
    # _extract_func_attr
    assert _extract_func_attr(TfNodeDef("n", "PartitionedCall")) == ("", {})
    assert _extract_func_attr(
        TfNodeDef("n", "PartitionedCall", attrs={"f": TfAttrValue("s", b"bad")})
    ) == ("", {})
    assert _extract_func_attr(
        TfNodeDef("n", "PartitionedCall", attrs={"f": TfAttrValue("func", "fn_only")})
    ) == ("fn_only", {})

    # _normalize_fn_tensor_ref
    assert _normalize_fn_tensor_ref("nd:out:0", {("nd", "out"): 2}) == "nd:2"
    assert _normalize_fn_tensor_ref("nd:out:1", {}) == "nd:1"
    assert _normalize_fn_tensor_ref("plain:0", {}) == "plain:0"

    # _sanitize_ir_name
    used: set[str] = set()
    assert _sanitize_ir_name("0digit", used) == "tf_0digit"
    assert _sanitize_ir_name("", used) == "tf_"
    assert _sanitize_ir_name("a/b", used) == "a_b"
    assert _sanitize_ir_name("a-b", used) == "a_b_1"
    assert _sanitize_ir_name("a:b", used) == "a_b_2"

    # _canonicalize_einsum
    assert _canonicalize_einsum(" ij , jk -> ik ", [(2, 3), (3, 4)]) == "ij,jk->ik"
    assert _canonicalize_einsum("ij,jk", [(2, 3), (3, 4)]) == "ij,jk->ik"
    assert (
        _canonicalize_einsum("...ij,...jk->...ik", [(2, 5, 3, 4), (4, 6)])
        == "abij,jk->abik"
    )
    assert _canonicalize_einsum("...ij,...jk", [(2, 3, 4), (4, 5)]) == "aij,jk->aik"
    with pytest.raises(ValueError, match="expects 2 operands"):
        _canonicalize_einsum("ij,jk->ik", [(2, 3)])
    with pytest.raises(ValueError, match="exceeds available ASCII labels"):
        _canonicalize_einsum("...i->...i", [(1,) * 54])

    # _static_int / _static_int_tuple / _normalize_axis / _resolve_reshape_shape
    tr = ArrayApiTracer()
    sym = tr.register_input("x", (2,), dtype="float64")
    with pytest.raises(TypeError, match="static integer value"):
        _static_int(sym)
    with pytest.raises(ValueError, match="Expected scalar integer"):
        _static_int(np.array([1, 2]))
    with pytest.raises(TypeError, match="static integer sequence"):
        _static_int_tuple(sym)
    assert _static_int_tuple(np.array(5, dtype=np.int32)) == (5,)
    assert _normalize_axis(-1, 3) == 2
    with pytest.raises(ValueError, match="out of range"):
        _normalize_axis(3, 3)
    with pytest.raises(ValueError, match="out of range"):
        _normalize_axis(-4, 3)
    assert _resolve_reshape_shape((2, -1), 12) == (2, 6)
    with pytest.raises(ValueError, match="multiple -1"):
        _resolve_reshape_shape((-1, -1), 12)
    with pytest.raises(ValueError, match="Invalid negative reshape dim"):
        _resolve_reshape_shape((-2, 6), 12)
    with pytest.raises(ValueError, match="Cannot reshape size"):
        _resolve_reshape_shape((5, -1), 12)

    # _build_strided_slice_spec: all masks, negative strides, shrink axis, and error paths
    spec_ell = _build_strided_slice_spec(
        (2, 3, 4, 5),
        (0, 1),
        (0, 4),
        (1, 2),
        begin_mask=0,
        end_mask=0,
        ellipsis_mask=1,
        new_axis_mask=0,
        shrink_axis_mask=0,
    )
    assert spec_ell == (slice(None), slice(None), slice(None), slice(1, 4, 2))

    spec_new_shrink = _build_strided_slice_spec(
        (4, 5),
        (0, -1),
        (0, 0),
        (1, 1),
        begin_mask=0,
        end_mask=0,
        ellipsis_mask=0,
        new_axis_mask=1,
        shrink_axis_mask=2,
    )
    assert spec_new_shrink == (None, 3, slice(None))

    # shrink_axis with begin_mask=1 and positive vs negative stride
    spec_shrink_pos = _build_strided_slice_spec(
        (4, 5),
        (0,),
        (0,),
        (1,),
        begin_mask=1,
        end_mask=1,
        ellipsis_mask=0,
        new_axis_mask=0,
        shrink_axis_mask=1,
    )
    assert spec_shrink_pos == (0, slice(None))
    spec_shrink_neg = _build_strided_slice_spec(
        (4, 5),
        (0,),
        (0,),
        (-1,),
        begin_mask=1,
        end_mask=1,
        ellipsis_mask=0,
        new_axis_mask=0,
        shrink_axis_mask=1,
    )
    assert spec_shrink_neg == (3, slice(None))

    # Error branches
    with pytest.raises(ValueError, match="length mismatch"):
        _build_strided_slice_spec(
            (4,),
            (0,),
            (2, 3),
            (1,),
            begin_mask=0,
            end_mask=0,
            ellipsis_mask=0,
            new_axis_mask=0,
            shrink_axis_mask=0,
        )
    with pytest.raises(ValueError, match="at most one ellipsis"):
        _build_strided_slice_spec(
            (4, 5),
            (0, 0),
            (1, 1),
            (1, 1),
            begin_mask=0,
            end_mask=0,
            ellipsis_mask=3,
            new_axis_mask=0,
            shrink_axis_mask=0,
        )
    with pytest.raises(ValueError, match="consumes 3 axes"):
        _build_strided_slice_spec(
            (4, 5),
            (0, 0, 0),
            (1, 1, 1),
            (1, 1, 1),
            begin_mask=0,
            end_mask=0,
            ellipsis_mask=0,
            new_axis_mask=0,
            shrink_axis_mask=0,
        )
    with pytest.raises(ValueError, match="stride must be non-zero"):
        _build_strided_slice_spec(
            (4,),
            (0,),
            (2,),
            (0,),
            begin_mask=0,
            end_mask=0,
            ellipsis_mask=0,
            new_axis_mask=0,
            shrink_axis_mask=0,
        )
    with pytest.raises(IndexError, match="shrink index"):
        _build_strided_slice_spec(
            (4,),
            (5,),
            (6,),
            (1,),
            begin_mask=0,
            end_mask=0,
            ellipsis_mask=0,
            new_axis_mask=0,
            shrink_axis_mask=1,
        )


def test_inspect_unsupported_ops_and_function_recursion() -> None:
    """Cover inspect_unsupported_ops with PartitionedCall, missing/repeated functions, overrides, custom ops."""
    bad_fn = TfFunctionDef(
        name="inner_fn",
        input_args=("a",),
        output_args=("y",),
        nodes=(
            TfNodeDef("bn", "FusedBatchNormV3", inputs=("a",)),
            TfNodeDef("selu", "Selu", inputs=("bn:y:0",)),
        ),
        ret={"y": "selu:activations:0"},
    )
    g = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_FLOAT, (2, 3)),
            TfNodeDef(
                "c1",
                "PartitionedCall",
                inputs=("x",),
                attrs={"f": TfAttrValue("func", ("inner_fn", {}))},
            ),
            # Second call to same function hits visited_fns guard.
            TfNodeDef(
                "c2",
                "StatefulPartitionedCall",
                inputs=("c1",),
                attrs={"f": TfAttrValue("func", ("inner_fn", {}))},
            ),
            # Call referencing a function absent from graph.functions.
            TfNodeDef(
                "c3",
                "PartitionedCall",
                inputs=("c2",),
                attrs={"f": TfAttrValue("func", ("missing_fn", {}))},
            ),
        ),
        functions={"inner_fn": bad_fn},
    )
    missing = inspect_unsupported_ops(g, ["c3"], input_names={"x"})
    assert missing == {"FusedBatchNormV3": ["bn"], "Selu": ["selu"]}

    # Providing custom_op_handlers clears them.
    assert (
        inspect_unsupported_ops(
            g,
            "c3",
            input_names={"x"},
            custom_op_handlers={
                "FusedBatchNormV3": lambda *_: None,
                "Selu": lambda *_: None,
            },
        )
        == {}
    )
    # Cutting at c2 via node_overrides skips both c1 and c2 (and inner_fn).
    assert (
        inspect_unsupported_ops(g, "c3", input_names={"x"}, node_overrides={"c2": None})
        == {}
    )


# ============================================================================
# Static-eval fast path (_try_eval_static) + metadata ops
# ============================================================================


def test_static_eval_fast_path_all_ops() -> None:
    """Exercise every branch in _try_eval_static and metadata/creation ops in pure NumPy."""
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    b = np.array([[2.0, 1.0, 0.5], [1.0, 2.0, 3.0]], dtype=np.float64)
    ia = np.array([7, 9, 11], dtype=np.int32)
    ib = np.array([2, 4, 3], dtype=np.int32)
    c_mat = np.array(
        [[[1.0 + 2.0j, 3.0 - 1.0j], [0.0 + 1.0j, 2.0 + 0.0j]]], dtype=np.complex128
    )
    nchw = np.arange(2 * 3 * 2 * 2, dtype=np.float64).reshape(2, 3, 2, 2)
    bias3 = np.array([10.0, 20.0, 30.0], dtype=np.float64)

    nodes: list[TfNodeDef] = [
        _const("a", a),
        _const("b", b),
        _const("ia", ia),
        _const("ib", ib),
        _const("c_mat", c_mat),
        _const("nchw", nchw),
        _const("bias3", bias3),
        _const("neg_a", -a),
        _const("bool1", np.array([True, False], dtype=np.bool_)),
        _const("bool2", np.array([True, True], dtype=np.bool_)),
        # Passthroughs & metadata
        TfNodeDef("id1", "Identity", inputs=("a",)),
        TfNodeDef("snap", "Snapshot", inputs=("a",)),
        TfNodeDef("chk", "CheckNumerics", inputs=("a",)),
        TfNodeDef("ens", "EnsureShape", inputs=("a",)),
        TfNodeDef("pgrad", "PreventGradient", inputs=("a",)),
        TfNodeDef("idn", "IdentityN", inputs=("a", "b")),
        TfNodeDef("noop", "NoOp"),
        TfNodeDef("sg_stat", "StopGradient", inputs=("a",)),
        TfNodeDef(
            "shp32",
            "Shape",
            inputs=("a",),
            attrs={"out_type": TfAttrValue("type", int(TfDataType.DT_INT32))},
        ),
        TfNodeDef(
            "shp64",
            "Shape",
            inputs=("a",),
            attrs={"out_type": TfAttrValue("type", int(TfDataType.DT_INT64))},
        ),
        TfNodeDef(
            "sz32",
            "Size",
            inputs=("a",),
            attrs={"out_type": TfAttrValue("type", int(TfDataType.DT_INT32))},
        ),
        TfNodeDef(
            "sz64",
            "Size",
            inputs=("a",),
            attrs={"out_type": TfAttrValue("type", int(TfDataType.DT_INT64))},
        ),
        TfNodeDef("rk", "Rank", inputs=("a",)),
        _const("r0", np.int32(0)),
        _const("r5", np.int32(5)),
        _const("r1", np.int32(1)),
        TfNodeDef("rng_i32", "Range", inputs=("r0", "r5", "r1")),
        TfNodeDef(
            "rng_i64",
            "Range",
            inputs=("r0", "r5", "r1"),
            attrs={"Tidx": TfAttrValue("type", int(TfDataType.DT_INT64))},
        ),
        TfNodeDef(
            "rng_f64",
            "Range",
            inputs=("r0", "r5", "r1"),
            attrs={"Tidx": TfAttrValue("type", int(TfDataType.DT_DOUBLE))},
        ),
        TfNodeDef("zl_stat", "ZerosLike", inputs=("a",)),
        TfNodeDef("ol_stat", "OnesLike", inputs=("a",)),
        # Shape / slicing / pack / unpack / concat / cast
        _const("sh_32", np.array([3, -1], dtype=np.int32)),
        TfNodeDef("s_reshape", "Reshape", inputs=("a", "sh_32")),
        _const("ax0", np.int32(0)),
        _const("ax1", np.int32(1)),
        TfNodeDef("s_expand", "ExpandDims", inputs=("a", "ax0")),
        TfNodeDef("s_sq_all", "Squeeze", inputs=("s_expand",)),
        TfNodeDef(
            "s_sq_dim",
            "Squeeze",
            inputs=("s_expand",),
            attrs={"squeeze_dims": TfAttrValue("list_i", (0,))},
        ),
        _const("perm10", np.array([1, 0], dtype=np.int32)),
        TfNodeDef("s_trans", "Transpose", inputs=("a", "perm10")),
        _const("reps", np.array([2, 1], dtype=np.int32)),
        TfNodeDef("s_tile", "Tile", inputs=("a", "reps")),
        _const("bcast_sh", np.array([2, 2, 3], dtype=np.int32)),
        TfNodeDef("s_bcast", "BroadcastTo", inputs=("a", "bcast_sh")),
        _const("sl_b", np.array([0, 1], dtype=np.int32)),
        _const("sl_sz", np.array([-1, 2], dtype=np.int32)),
        TfNodeDef("s_slice", "Slice", inputs=("a", "sl_b", "sl_sz")),
        _const("ss_e", np.array([2, 3], dtype=np.int32)),
        _const("ss_st", np.array([1, 1], dtype=np.int32)),
        TfNodeDef("s_sslice", "StridedSlice", inputs=("a", "sl_b", "ss_e", "ss_st")),
        TfNodeDef(
            "s_pack", "Pack", inputs=("a", "b"), attrs={"axis": TfAttrValue("i", 0)}
        ),
        TfNodeDef(
            "s_unpack",
            "Unpack",
            inputs=("s_pack",),
            attrs={"axis": TfAttrValue("i", 0), "num": TfAttrValue("i", 2)},
        ),
        TfNodeDef("s_catv2", "ConcatV2", inputs=("a", "b", "ax0")),
        TfNodeDef("s_cat", "Concat", inputs=("ax1", "a", "b")),
        TfNodeDef(
            "s_cast_i64",
            "Cast",
            inputs=("a",),
            attrs={"DstT": TfAttrValue("type", int(TfDataType.DT_INT64))},
        ),
        TfNodeDef(
            "s_cast_f32",
            "Cast",
            inputs=("a",),
            attrs={"DstT": TfAttrValue("type", int(TfDataType.DT_FLOAT))},
        ),
        # Gather / OneHot
        _const("g_idx", np.array([1, 0], dtype=np.int32)),
        TfNodeDef("s_g1", "Gather", inputs=("a", "g_idx")),
        TfNodeDef("s_g2", "GatherV2", inputs=("a", "g_idx", "ax1")),
        _const("oh_d", np.int32(3)),
        _const("oh_on_i", np.int64(1)),
        _const("oh_off_i", np.int64(0)),
        TfNodeDef(
            "s_oh_ax0",
            "OneHot",
            inputs=("g_idx", "oh_d", "oh_on_i", "oh_off_i"),
            attrs={
                "axis": TfAttrValue("i", 0),
                "T": TfAttrValue("type", int(TfDataType.DT_INT64)),
            },
        ),
        _const("oh_oob", np.array([-1, 9], dtype=np.int32)),
        TfNodeDef(
            "s_oh_oob",
            "OneHot",
            inputs=("oh_oob", "oh_d", "oh_on_i", "oh_off_i"),
            attrs={"T": TfAttrValue("type", int(TfDataType.DT_INT64))},
        ),
        # Linalg
        TfNodeDef(
            "s_mm",
            "MatMul",
            inputs=("a", "b"),
            attrs={
                "transpose_a": TfAttrValue("b", False),
                "transpose_b": TfAttrValue("b", True),
            },
        ),
        TfNodeDef(
            "s_mm_ta",
            "MatMul",
            inputs=("a", "b"),
            attrs={
                "transpose_a": TfAttrValue("b", True),
                "transpose_b": TfAttrValue("b", False),
            },
        ),
        TfNodeDef(
            "s_bmm",
            "BatchMatMulV2",
            inputs=("c_mat", "c_mat"),
            attrs={"adj_x": TfAttrValue("b", True), "adj_y": TfAttrValue("b", True)},
        ),
        TfNodeDef(
            "s_bias_nhwc",
            "BiasAdd",
            inputs=("a", "bias3"),
            attrs={"data_format": TfAttrValue("s", b"NHWC")},
        ),
        TfNodeDef(
            "s_bias_nchw",
            "BiasAdd",
            inputs=("nchw", "bias3"),
            attrs={"data_format": TfAttrValue("s", b"NCHW")},
        ),
        TfNodeDef(
            "s_ein",
            "Einsum",
            inputs=("a", "b"),
            attrs={"equation": TfAttrValue("s", b"ij,ij->i")},
        ),
        # Binary & unary math
        TfNodeDef("s_add", "Add", inputs=("a", "b")),
        TfNodeDef("s_addn", "AddN", inputs=("a", "b", "a")),
        TfNodeDef("s_sub", "Sub", inputs=("a", "b")),
        TfNodeDef("s_mul", "Mul", inputs=("a", "b")),
        TfNodeDef("s_rdiv", "RealDiv", inputs=("a", "b")),
        TfNodeDef("s_div_f", "Div", inputs=("a", "b")),
        TfNodeDef("s_div_i", "Div", inputs=("ia", "ib")),
        TfNodeDef("s_fdiv", "FloorDiv", inputs=("ia", "ib")),
        TfNodeDef("s_fmod", "FloorMod", inputs=("ia", "ib")),
        TfNodeDef("s_pow", "Pow", inputs=("a", "b")),
        TfNodeDef("s_max2", "Maximum", inputs=("a", "b")),
        TfNodeDef("s_min2", "Minimum", inputs=("a", "b")),
        _const("clip_lo", np.float64(2.0)),
        _const("clip_hi", np.float64(4.0)),
        TfNodeDef("s_clip", "ClipByValue", inputs=("a", "clip_lo", "clip_hi")),
        TfNodeDef("s_neg", "Neg", inputs=("a",)),
        TfNodeDef("s_abs", "Abs", inputs=("neg_a",)),
        TfNodeDef("s_sq", "Square", inputs=("a",)),
        TfNodeDef("s_sqrt", "Sqrt", inputs=("a",)),
        TfNodeDef("s_rsqrt", "Rsqrt", inputs=("a",)),
        TfNodeDef("s_recip", "Reciprocal", inputs=("a",)),
        TfNodeDef("s_exp", "Exp", inputs=("a",)),
        TfNodeDef("s_log", "Log", inputs=("a",)),
        TfNodeDef("s_tanh", "Tanh", inputs=("a",)),
        TfNodeDef(
            "s_gelu_a",
            "Gelu",
            inputs=("a",),
            attrs={"approximate": TfAttrValue("b", True)},
        ),
        TfNodeDef(
            "s_gelu_e",
            "Gelu",
            inputs=("a",),
            attrs={"approximate": TfAttrValue("b", False)},
        ),
        TfNodeDef("s_sig", "Sigmoid", inputs=("a",)),
        TfNodeDef("s_relu", "Relu", inputs=("neg_a",)),
        TfNodeDef("s_sm", "Softmax", inputs=("a",)),
        # Comparisons, logic, select
        TfNodeDef("s_eq", "Equal", inputs=("a", "b")),
        TfNodeDef("s_ne", "NotEqual", inputs=("a", "b")),
        TfNodeDef("s_lt", "Less", inputs=("a", "b")),
        TfNodeDef("s_le", "LessEqual", inputs=("a", "b")),
        TfNodeDef("s_gt", "Greater", inputs=("a", "b")),
        TfNodeDef("s_ge", "GreaterEqual", inputs=("a", "b")),
        TfNodeDef("s_and", "LogicalAnd", inputs=("bool1", "bool2")),
        TfNodeDef("s_or", "LogicalOr", inputs=("bool1", "bool2")),
        TfNodeDef("s_not", "LogicalNot", inputs=("bool1",)),
        TfNodeDef("s_sel1", "Select", inputs=("bool1", "a", "b")),
        TfNodeDef("s_sel2", "SelectV2", inputs=("s_gt", "a", "b")),
        # Reductions (with axes and empty axes)
        _const("empty_ax", np.array([], dtype=np.int32)),
        TfNodeDef(
            "s_sum",
            "Sum",
            inputs=("a", "ax1"),
            attrs={"keep_dims": TfAttrValue("b", True)},
        ),
        TfNodeDef("s_sum_empty", "Sum", inputs=("a", "empty_ax")),
        TfNodeDef("s_mean", "Mean", inputs=("a", "ax0")),
        TfNodeDef("s_prod", "Prod", inputs=("a", "ax1")),
        TfNodeDef("s_rmax", "Max", inputs=("a", "ax0")),
        TfNodeDef("s_rmin", "Min", inputs=("a", "ax0")),
        TfNodeDef("s_all", "All", inputs=("bool1", "ax0")),
        TfNodeDef("s_any", "Any", inputs=("bool1", "ax0")),
        # Static op NOT in _try_eval_static falls through to symbolic lowering
        # (MulNoNan also exercises _align_binary(static, static)).
        TfNodeDef("s_sin_fallthrough", "Sin", inputs=("a",)),
        TfNodeDef("s_mulnn_static", "MulNoNan", inputs=("a", "b")),
    ]

    out_names = [
        "id1",
        "snap",
        "chk",
        "ens",
        "pgrad",
        "idn:0",
        "idn:1",
        "noop",
        "sg_stat",
        "shp32",
        "shp64",
        "sz32",
        "sz64",
        "rk",
        "rng_i32",
        "rng_i64",
        "rng_f64",
        "zl_stat",
        "ol_stat",
        "s_reshape",
        "s_expand",
        "s_sq_all",
        "s_sq_dim",
        "s_trans",
        "s_tile",
        "s_bcast",
        "s_slice",
        "s_sslice",
        "s_pack",
        "s_unpack:0",
        "s_unpack:1",
        "s_catv2",
        "s_cat",
        "s_cast_i64",
        "s_cast_f32",
        "s_g1",
        "s_g2",
        "s_oh_ax0",
        "s_oh_oob",
        "s_mm",
        "s_mm_ta",
        "s_bmm",
        "s_bias_nhwc",
        "s_bias_nchw",
        "s_ein",
        "s_add",
        "s_addn",
        "s_sub",
        "s_mul",
        "s_rdiv",
        "s_div_f",
        "s_div_i",
        "s_fdiv",
        "s_fmod",
        "s_pow",
        "s_max2",
        "s_min2",
        "s_clip",
        "s_neg",
        "s_abs",
        "s_sq",
        "s_sqrt",
        "s_rsqrt",
        "s_recip",
        "s_exp",
        "s_log",
        "s_tanh",
        "s_gelu_a",
        "s_gelu_e",
        "s_sig",
        "s_relu",
        "s_sm",
        "s_eq",
        "s_ne",
        "s_lt",
        "s_le",
        "s_gt",
        "s_ge",
        "s_and",
        "s_or",
        "s_not",
        "s_sel1",
        "s_sel2",
        "s_sum",
        "s_sum_empty",
        "s_mean",
        "s_prod",
        "s_rmax",
        "s_rmin",
        "s_all",
        "s_any",
        "s_sin_fallthrough",
        "s_mulnn_static",
    ]
    _, outs = lower_graphdef_to_tensor_ir(
        TfGraphDef(nodes=tuple(nodes)),
        input_specs={},
        output_names=out_names,
        default_float_dtype="float64",
    )
    by_out = dict(zip(out_names, outs, strict=True))
    assert by_out["noop"] is None
    assert by_out["shp32"].dtype == np.int32 and list(by_out["shp32"]) == [2, 3]
    assert by_out["shp64"].dtype == np.int64 and int(by_out["sz64"]) == 6
    assert int(by_out["rk"]) == 2
    assert by_out["rng_i64"].dtype == np.int64
    assert by_out["rng_f64"].dtype == np.float64
    assert by_out["s_reshape"].shape == (3, 2)
    assert by_out["s_oh_ax0"].shape == (3, 2)
    assert np.all(by_out["s_oh_oob"] == 0)
    np.testing.assert_allclose(by_out["s_mm"], a @ b.T)
    np.testing.assert_allclose(by_out["s_mm_ta"], a.T @ b)
    np.testing.assert_allclose(
        by_out["s_bmm"],
        np.conj(np.swapaxes(c_mat, -1, -2)) @ np.conj(np.swapaxes(c_mat, -1, -2)),
    )
    np.testing.assert_allclose(by_out["s_bias_nchw"], nchw + bias3.reshape(1, 3, 1, 1))
    np.testing.assert_array_equal(by_out["s_div_i"], ia // ib)
    np.testing.assert_allclose(by_out["s_sel1"], np.array([a[0], b[1]]))
    np.testing.assert_allclose(by_out["s_sum_empty"], a)
    assert by_out["s_sin_fallthrough"].shape == (2, 3)
    assert by_out["s_mulnn_static"].shape == (2, 3)

    # Static GatherV2 with batch_dims != 0 raises NotImplementedError
    bad_g = TfGraphDef(
        nodes=(
            _const("p", a),
            _const("i", np.array([0, 1], dtype=np.int32)),
            _const("ax", np.int32(0)),
            TfNodeDef(
                "g",
                "GatherV2",
                inputs=("p", "i", "ax"),
                attrs={"batch_dims": TfAttrValue("i", 1)},
            ),
        )
    )
    with pytest.raises(NotImplementedError, match="batch_dims"):
        lower_graphdef_to_tensor_ir(bad_g, {}, "g")


# ============================================================================
# Compiled symbolic op execution & numerical parity
# ============================================================================


def test_compiled_unary_binary_activations_and_reductions() -> None:
    """Compile and numerically verify symbolic binary, unary, activation, logic, select, and reduction ops."""
    nodes: list[TfNodeDef] = [
        _ph("x", TfDataType.DT_DOUBLE, (2, 3)),
        _ph("y", TfDataType.DT_DOUBLE, (2, 3)),
        _ph("b1", TfDataType.DT_BOOL, (2,)),
        _ph("b2", TfDataType.DT_BOOL, (2,)),
        _const("z0", np.float64(0.0)),
        _const("c_two", np.float64(2.0)),
        _const("c_lo", np.float64(-0.5)),
        _const("c_hi", np.float64(1.5)),
        _const("c_lo_t", np.full((2, 3), -0.5, dtype=np.float64)),
        _const("c_hi_t", np.full((2, 3), 1.5, dtype=np.float64)),
        _const("ax1", np.array([1], dtype=np.int32)),
        _const("empty_ax", np.array([], dtype=np.int32)),
        # Binary arithmetic
        TfNodeDef("add", "Add", inputs=("x", "y")),
        TfNodeDef("sub", "Sub", inputs=("x", "y")),
        TfNodeDef("mul", "Mul", inputs=("x", "y")),
        TfNodeDef("mul_nn", "MulNoNan", inputs=("x", "y")),
        TfNodeDef("rdiv", "RealDiv", inputs=("x", "y")),
        TfNodeDef("div", "Div", inputs=("x", "y")),
        TfNodeDef("div_nn", "DivNoNan", inputs=("x", "y")),
        TfNodeDef("fdiv", "FloorDiv", inputs=("x", "y")),
        TfNodeDef("fmod", "FloorMod", inputs=("x", "y")),
        TfNodeDef("pow_s", "Pow", inputs=("y", "c_two")),
        TfNodeDef("pow_t", "Pow", inputs=("y", "y")),
        TfNodeDef("sqdiff", "SquaredDifference", inputs=("x", "y")),
        TfNodeDef("max2", "Maximum", inputs=("x", "y")),
        TfNodeDef("min2", "Minimum", inputs=("x", "y")),
        TfNodeDef("clip_s", "ClipByValue", inputs=("x", "c_lo", "c_hi")),
        TfNodeDef("clip_t", "ClipByValue", inputs=("x", "c_lo_t", "c_hi_t")),
        TfNodeDef("atan2", "Atan2", inputs=("x", "y")),
        # Unary math & activations
        TfNodeDef("neg", "Neg", inputs=("x",)),
        TfNodeDef("abs", "Abs", inputs=("x",)),
        TfNodeDef("sq", "Square", inputs=("x",)),
        TfNodeDef("sqrt", "Sqrt", inputs=("y",)),
        TfNodeDef("rsqrt", "Rsqrt", inputs=("y",)),
        TfNodeDef("recip", "Reciprocal", inputs=("y",)),
        TfNodeDef("exp", "Exp", inputs=("x",)),
        TfNodeDef("expm1", "Expm1", inputs=("x",)),
        TfNodeDef("log", "Log", inputs=("y",)),
        TfNodeDef("log1p", "Log1p", inputs=("y",)),
        TfNodeDef("sin", "Sin", inputs=("x",)),
        TfNodeDef("cos", "Cos", inputs=("x",)),
        TfNodeDef("tan", "Tan", inputs=("x",)),
        TfNodeDef("asinh", "Asinh", inputs=("x",)),
        TfNodeDef("erf", "Erf", inputs=("x",)),
        TfNodeDef("floor", "Floor", inputs=("x",)),
        TfNodeDef("sig", "Sigmoid", inputs=("x",)),
        TfNodeDef("relu", "Relu", inputs=("x",)),
        TfNodeDef("relu6", "Relu6", inputs=("x",)),
        TfNodeDef(
            "lrelu", "LeakyRelu", inputs=("x",), attrs={"alpha": TfAttrValue("f", 0.1)}
        ),
        TfNodeDef("elu", "Elu", inputs=("x",)),
        TfNodeDef("softplus", "Softplus", inputs=("x",)),
        TfNodeDef("softsign", "Softsign", inputs=("x",)),
        TfNodeDef("lsm", "LogSoftmax", inputs=("x",)),
        # Comparisons, logic, selection
        TfNodeDef("eq", "Equal", inputs=("x", "y")),
        TfNodeDef("ne", "NotEqual", inputs=("x", "y")),
        TfNodeDef("lt", "Less", inputs=("x", "y")),
        TfNodeDef("le", "LessEqual", inputs=("x", "y")),
        TfNodeDef("ge", "GreaterEqual", inputs=("x", "y")),
        TfNodeDef("land", "LogicalAnd", inputs=("b1", "b2")),
        TfNodeDef("lor", "LogicalOr", inputs=("b1", "b2")),
        TfNodeDef("lnot", "LogicalNot", inputs=("b1",)),
        TfNodeDef("sel1", "Select", inputs=("b1", "x", "y")),
        TfNodeDef("sel1_full", "Select", inputs=("lt", "x", "y")),
        TfNodeDef("sel2", "SelectV2", inputs=("lt", "x", "y")),
        # Reductions
        TfNodeDef(
            "r_mean",
            "Mean",
            inputs=("x", "ax1"),
            attrs={"keep_dims": TfAttrValue("b", True)},
        ),
        TfNodeDef("r_max", "Max", inputs=("x", "ax1")),
        TfNodeDef("r_min", "Min", inputs=("x", "ax1")),
        TfNodeDef("r_empty", "Sum", inputs=("x", "empty_ax")),
        # Also test float32 Sigmoid branch (bound=80.0)
        TfNodeDef(
            "x32",
            "Cast",
            inputs=("x",),
            attrs={"DstT": TfAttrValue("type", int(TfDataType.DT_FLOAT))},
        ),
        TfNodeDef("sig32", "Sigmoid", inputs=("x32",)),
        # Static + sym ordering in _align_binary (triggers sb is not None and sa is None)
        TfNodeDef("static_plus_sym", "Sub", inputs=("c_two", "x")),
    ]
    outs = [
        "add",
        "sub",
        "mul",
        "mul_nn",
        "rdiv",
        "div",
        "div_nn",
        "fdiv",
        "fmod",
        "pow_s",
        "pow_t",
        "sqdiff",
        "max2",
        "min2",
        "clip_s",
        "clip_t",
        "atan2",
        "neg",
        "abs",
        "sq",
        "sqrt",
        "rsqrt",
        "recip",
        "exp",
        "expm1",
        "log",
        "log1p",
        "sin",
        "cos",
        "tan",
        "asinh",
        "erf",
        "floor",
        "sig",
        "relu",
        "relu6",
        "lrelu",
        "elu",
        "softplus",
        "softsign",
        "lsm",
        "eq",
        "ne",
        "lt",
        "le",
        "ge",
        "land",
        "lor",
        "lnot",
        "sel1",
        "sel1_full",
        "sel2",
        "r_mean",
        "r_max",
        "r_min",
        "r_empty",
        "sig32",
        "static_plus_sym",
    ]
    x_np = np.array([[-1.2, 0.3, 7.5], [0.0, 2.0, -0.4]], dtype=np.float64)
    y_np = np.array([[0.5, 2.0, 1.5], [0.5, 2.0, 0.8]], dtype=np.float64)
    b1_np = np.array([True, False], dtype=np.bool_)
    b2_np = np.array([False, False], dtype=np.bool_)

    fn = compile_graphdef_function(
        TfGraphDef(nodes=tuple(nodes)),
        {"x": x_np, "y": y_np, "b1": b1_np, "b2": b2_np},
        outs,
        backend="cpu",
        default_float_dtype="float64",
    )
    res = dict(zip(outs, fn(x_np, y_np, b1_np, b2_np), strict=True))

    np.testing.assert_allclose(res["add"], x_np + y_np)
    np.testing.assert_allclose(res["sub"], x_np - y_np)
    np.testing.assert_allclose(res["mul"], x_np * y_np)
    np.testing.assert_allclose(res["mul_nn"], x_np * y_np)
    np.testing.assert_allclose(res["rdiv"], x_np / y_np)
    np.testing.assert_allclose(res["div"], x_np / y_np)
    np.testing.assert_allclose(res["div_nn"], x_np / y_np)
    np.testing.assert_allclose(res["fdiv"], np.floor(x_np / y_np))
    np.testing.assert_allclose(res["fmod"], x_np - y_np * np.floor(x_np / y_np))
    np.testing.assert_allclose(res["pow_s"], y_np**2.0)
    np.testing.assert_allclose(res["pow_t"], y_np**y_np)
    np.testing.assert_allclose(res["sqdiff"], (x_np - y_np) ** 2)
    np.testing.assert_allclose(res["max2"], np.maximum(x_np, y_np))
    np.testing.assert_allclose(res["min2"], np.minimum(x_np, y_np))
    np.testing.assert_allclose(res["clip_s"], np.clip(x_np, -0.5, 1.5))
    np.testing.assert_allclose(res["clip_t"], np.clip(x_np, -0.5, 1.5))
    np.testing.assert_allclose(res["atan2"], np.arctan2(x_np, y_np))
    np.testing.assert_allclose(res["neg"], -x_np)
    np.testing.assert_allclose(res["abs"], np.abs(x_np))
    np.testing.assert_allclose(res["sq"], x_np**2)
    np.testing.assert_allclose(res["sqrt"], np.sqrt(y_np))
    np.testing.assert_allclose(res["rsqrt"], 1.0 / np.sqrt(y_np))
    np.testing.assert_allclose(res["recip"], 1.0 / y_np)
    np.testing.assert_allclose(res["exp"], np.exp(x_np))
    np.testing.assert_allclose(res["expm1"], np.expm1(x_np))
    np.testing.assert_allclose(res["log"], np.log(y_np))
    np.testing.assert_allclose(res["log1p"], np.log1p(y_np))
    np.testing.assert_allclose(res["sin"], np.sin(x_np))
    np.testing.assert_allclose(res["cos"], np.cos(x_np))
    np.testing.assert_allclose(res["tan"], np.tan(x_np))
    np.testing.assert_allclose(res["asinh"], np.arcsinh(x_np))
    np.testing.assert_allclose(res["floor"], np.floor(x_np))
    np.testing.assert_allclose(res["sig"], 1.0 / (1.0 + np.exp(-x_np)))
    np.testing.assert_allclose(
        res["sig32"], (1.0 / (1.0 + np.exp(-x_np))).astype(np.float32), rtol=1e-6
    )
    np.testing.assert_allclose(res["relu"], np.maximum(x_np, 0.0))
    np.testing.assert_allclose(res["relu6"], np.clip(x_np, 0.0, 6.0))
    np.testing.assert_allclose(res["lrelu"], np.where(x_np >= 0.0, x_np, 0.1 * x_np))
    np.testing.assert_allclose(
        res["elu"], np.where(x_np >= 0.0, x_np, np.exp(np.minimum(x_np, 0.0)) - 1.0)
    )
    np.testing.assert_allclose(
        res["softplus"], np.log1p(np.exp(-np.abs(x_np))) + np.maximum(x_np, 0.0)
    )
    np.testing.assert_allclose(res["softsign"], x_np / (1.0 + np.abs(x_np)))
    shifted = x_np - x_np.max(axis=-1, keepdims=True)
    np.testing.assert_allclose(
        res["lsm"], shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    )
    np.testing.assert_array_equal(res["eq"], x_np == y_np)
    np.testing.assert_array_equal(res["ne"], x_np != y_np)
    np.testing.assert_array_equal(res["lt"], x_np < y_np)
    np.testing.assert_array_equal(res["le"], x_np <= y_np)
    np.testing.assert_array_equal(res["ge"], x_np >= y_np)
    np.testing.assert_array_equal(res["land"], b1_np & b2_np)
    np.testing.assert_array_equal(res["lor"], b1_np | b2_np)
    np.testing.assert_array_equal(res["lnot"], ~b1_np)
    np.testing.assert_allclose(res["sel1"], np.array([x_np[0], y_np[1]]))
    np.testing.assert_allclose(res["sel1_full"], np.where(x_np < y_np, x_np, y_np))
    np.testing.assert_allclose(res["sel2"], np.where(x_np < y_np, x_np, y_np))
    np.testing.assert_allclose(res["r_mean"], np.mean(x_np, axis=1, keepdims=True))
    np.testing.assert_allclose(res["r_max"], np.max(x_np, axis=1))
    np.testing.assert_allclose(res["r_min"], np.min(x_np, axis=1))
    np.testing.assert_allclose(res["r_empty"], x_np)
    np.testing.assert_allclose(res["static_plus_sym"], 2.0 - x_np)


def test_compiled_shape_slice_concat_pad_linalg_and_segments() -> None:
    """Compile and numerically verify symbolic shape, slice, concat, split, pad, linalg, and segment ops."""
    nodes: list[TfNodeDef] = [
        _ph("x", TfDataType.DT_DOUBLE, (2, 4)),
        _ph("y", TfDataType.DT_DOUBLE, (2, 4)),
        _ph("bmat", TfDataType.DT_DOUBLE, (2, 2, 3)),
        _ph("img", TfDataType.DT_DOUBLE, (1, 2, 2, 2)),
        _ph("s", TfDataType.DT_DOUBLE, ()),
        _ph("seg", TfDataType.DT_INT32, (4,)),
        _const("sh_42", np.array([4, -1], dtype=np.int32)),
        _const("ax_neg1", np.int32(-1)),
        _const("ax0", np.int32(0)),
        _const("ax1", np.int32(1)),
        _const("perm10", np.array([1, 0], dtype=np.int32)),
        _const("reps", np.array([2, 1], dtype=np.int32)),
        _const("bcast_sh", np.array([2, 2, 4], dtype=np.int32)),
        _const("sl_b", np.array([0, 1], dtype=np.int32)),
        _const("sl_sz", np.array([-1, 2], dtype=np.int32)),
        _const("ss_b", np.array([0, 0], dtype=np.int32)),
        _const("ss_e", np.array([2, 4], dtype=np.int32)),
        _const("ss_st", np.array([1, 2], dtype=np.int32)),
        _const("splitv_sz", np.array([1, -1], dtype=np.int32)),
        _const("pad_w", np.array([[0, 0], [1, 2]], dtype=np.int32)),
        _const("pad_cv", np.float64(9.0)),
        _const("g_idx", np.array([2, 0], dtype=np.int32)),
        _const("bias2", np.array([10.0, 20.0], dtype=np.float64)),
        _const("fill_dims", np.array([2, 2], dtype=np.int32)),
        _const("seg_static", np.array([0, 0, 1, 2], dtype=np.int32)),
        _const("num_seg", np.int32(3)),
        # Passthroughs & creation
        TfNodeDef("id_n", "IdentityN", inputs=("x", "y")),
        TfNodeDef("sg_sym", "StopGradient", inputs=("x",)),
        TfNodeDef("zl_sym", "ZerosLike", inputs=("x",)),
        TfNodeDef("ol_sym", "OnesLike", inputs=("x",)),
        TfNodeDef("fill_sym_scalar", "Fill", inputs=("fill_dims", "s")),
        TfNodeDef("fill_sym_1d", "Fill", inputs=("bcast_sh", "x")),
        # Shape / view / slice / concat / split / pad
        TfNodeDef("reshaped", "Reshape", inputs=("x", "sh_42")),
        TfNodeDef("exp_neg", "ExpandDims", inputs=("x", "ax_neg1")),
        TfNodeDef(
            "sq_exp",
            "Squeeze",
            inputs=("exp_neg",),
            attrs={"squeeze_dims": TfAttrValue("list_i", (-1,))},
        ),
        TfNodeDef("sq_auto", "Squeeze", inputs=("exp_neg",)),
        TfNodeDef("sq_noop", "Squeeze", inputs=("x",)),
        TfNodeDef("trans", "Transpose", inputs=("x", "perm10")),
        TfNodeDef("tiled", "Tile", inputs=("x", "reps")),
        TfNodeDef("bcast", "BroadcastTo", inputs=("x", "bcast_sh")),
        TfNodeDef("sliced", "Slice", inputs=("x", "sl_b", "sl_sz")),
        TfNodeDef("strided", "StridedSlice", inputs=("x", "ss_b", "ss_e", "ss_st")),
        TfNodeDef("catv2", "ConcatV2", inputs=("x", "y", "ax0")),
        TfNodeDef("catv2_single", "ConcatV2", inputs=("x", "ax0")),
        TfNodeDef("cat_v1", "Concat", inputs=("ax1", "x", "y")),
        TfNodeDef(
            "packed", "Pack", inputs=("x", "y"), attrs={"axis": TfAttrValue("i", -1)}
        ),
        TfNodeDef(
            "unpacked",
            "Unpack",
            inputs=("packed",),
            attrs={"axis": TfAttrValue("i", -1), "num": TfAttrValue("i", 2)},
        ),
        TfNodeDef(
            "spl",
            "Split",
            inputs=("ax1", "x"),
            attrs={"num_split": TfAttrValue("i", 2)},
        ),
        TfNodeDef("splv", "SplitV", inputs=("x", "splitv_sz", "ax1")),
        TfNodeDef("padded", "Pad", inputs=("x", "pad_w")),
        TfNodeDef("padded2", "PadV2", inputs=("x", "pad_w", "pad_cv")),
        TfNodeDef(
            "cast_noop",
            "Cast",
            inputs=("x",),
            attrs={"DstT": TfAttrValue("type", int(TfDataType.DT_DOUBLE))},
        ),
        TfNodeDef("gath1", "Gather", inputs=("x", "ax0")),
        TfNodeDef("gath2", "GatherV2", inputs=("x", "g_idx", "ax1")),
        # Linalg
        TfNodeDef(
            "mm_t",
            "MatMul",
            inputs=("x", "y"),
            attrs={
                "transpose_a": TfAttrValue("b", True),
                "transpose_b": TfAttrValue("b", False),
            },
        ),
        TfNodeDef(
            "mm_tb",
            "MatMul",
            inputs=("x", "y"),
            attrs={
                "transpose_a": TfAttrValue("b", False),
                "transpose_b": TfAttrValue("b", True),
            },
        ),
        TfNodeDef(
            "bmm",
            "BatchMatMulV2",
            inputs=("bmat", "bmat"),
            attrs={"adj_x": TfAttrValue("b", True), "adj_y": TfAttrValue("b", False)},
        ),
        TfNodeDef(
            "bmm_ay",
            "BatchMatMul",
            inputs=("bmat", "bmat"),
            attrs={"adj_x": TfAttrValue("b", False), "adj_y": TfAttrValue("b", True)},
        ),
        TfNodeDef(
            "bias_nchw",
            "BiasAdd",
            inputs=("img", "bias2"),
            attrs={"data_format": TfAttrValue("s", b"NCHW")},
        ),
        TfNodeDef(
            "ein_sym",
            "Einsum",
            inputs=("bmat", "bmat"),
            attrs={"equation": TfAttrValue("s", b"...ij,...kj->...ik")},
        ),
        # Segments (both Unsorted* and static-seg Segment*)
        TfNodeDef("useg_sum", "UnsortedSegmentSum", inputs=("trans", "seg", "num_seg")),
        TfNodeDef("seg_sum", "SegmentSum", inputs=("trans", "seg_static")),
        TfNodeDef("useg_max", "UnsortedSegmentMax", inputs=("trans", "seg", "num_seg")),
        TfNodeDef("seg_max", "SegmentMax", inputs=("trans", "seg_static")),
    ]
    outs = [
        "id_n:1",
        "sg_sym",
        "zl_sym",
        "ol_sym",
        "fill_sym_scalar",
        "fill_sym_1d",
        "reshaped",
        "sq_exp",
        "sq_auto",
        "sq_noop",
        "trans",
        "tiled",
        "bcast",
        "sliced",
        "strided",
        "catv2",
        "catv2_single",
        "cat_v1",
        "packed",
        "unpacked:0",
        "unpacked:1",
        "spl:0",
        "spl:1",
        "splv:0",
        "splv:1",
        "padded",
        "padded2",
        "cast_noop",
        "gath1",
        "gath2",
        "mm_t",
        "mm_tb",
        "bmm",
        "bmm_ay",
        "bias_nchw",
        "ein_sym",
        "useg_sum",
        "seg_sum",
        "useg_max",
        "seg_max",
    ]
    x_np = np.arange(8, dtype=np.float64).reshape(2, 4)
    y_np = (np.arange(8, dtype=np.float64) + 1.0).reshape(2, 4)
    bmat_np = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    img_np = np.arange(8, dtype=np.float64).reshape(1, 2, 2, 2)
    s_np = np.asarray(3.5, dtype=np.float64)
    seg_np = np.array([2, 0, 2, 1], dtype=np.int64)

    # Verify NumPy 2.x np.generic scalars are never misclassified as symbolic.
    from generative_compiler.tf_graphdef.lower import _is_symbolic

    assert not _is_symbolic(np.int32(5))
    assert not _is_symbolic(np.float64(3.5))

    fn = compile_graphdef_function(
        TfGraphDef(nodes=tuple(nodes)),
        {
            "x": x_np,
            "y": y_np,
            "bmat": bmat_np,
            "img": img_np,
            "s": s_np,
            "seg": seg_np,
        },
        outs,
        backend="cpu",
        default_float_dtype="float64",
    )
    res = dict(zip(outs, fn(x_np, y_np, bmat_np, img_np, s_np, seg_np), strict=True))

    np.testing.assert_allclose(res["id_n:1"], y_np)
    np.testing.assert_allclose(res["zl_sym"], np.zeros_like(x_np))
    np.testing.assert_allclose(res["ol_sym"], np.ones_like(x_np))
    np.testing.assert_allclose(res["fill_sym_scalar"], np.full((2, 2), 3.5))
    np.testing.assert_allclose(res["fill_sym_1d"], np.broadcast_to(x_np, (2, 2, 4)))
    np.testing.assert_allclose(res["reshaped"], x_np.reshape(4, 2))
    np.testing.assert_allclose(res["sq_exp"], x_np)
    np.testing.assert_allclose(res["sq_auto"], x_np)
    np.testing.assert_allclose(res["sq_noop"], x_np)
    np.testing.assert_allclose(res["trans"], x_np.T)
    np.testing.assert_allclose(res["tiled"], np.tile(x_np, (2, 1)))
    np.testing.assert_allclose(res["bcast"], np.broadcast_to(x_np, (2, 2, 4)))
    np.testing.assert_allclose(res["sliced"], x_np[:, 1:3])
    np.testing.assert_allclose(res["strided"], x_np[:, ::2])
    np.testing.assert_allclose(res["catv2"], np.concatenate([x_np, y_np], axis=0))
    np.testing.assert_allclose(res["catv2_single"], x_np)
    np.testing.assert_allclose(res["cat_v1"], np.concatenate([x_np, y_np], axis=1))
    np.testing.assert_allclose(res["packed"], np.stack([x_np, y_np], axis=-1))
    np.testing.assert_allclose(res["unpacked:0"], x_np)
    np.testing.assert_allclose(res["unpacked:1"], y_np)
    np.testing.assert_allclose(res["spl:0"], x_np[:, :2])
    np.testing.assert_allclose(res["spl:1"], x_np[:, 2:])
    np.testing.assert_allclose(res["splv:0"], x_np[:, :1])
    np.testing.assert_allclose(res["splv:1"], x_np[:, 1:])
    np.testing.assert_allclose(res["padded"], np.pad(x_np, ((0, 0), (1, 2))))
    np.testing.assert_allclose(
        res["padded2"], np.pad(x_np, ((0, 0), (1, 2)), constant_values=9.0)
    )
    np.testing.assert_allclose(res["gath1"], x_np[0])
    np.testing.assert_allclose(res["gath2"], x_np[:, [2, 0]])
    np.testing.assert_allclose(res["mm_t"], x_np.T @ y_np)
    np.testing.assert_allclose(res["mm_tb"], x_np @ y_np.T)
    np.testing.assert_allclose(res["bmm"], np.swapaxes(bmat_np, -1, -2) @ bmat_np)
    np.testing.assert_allclose(res["bmm_ay"], bmat_np @ np.swapaxes(bmat_np, -1, -2))
    np.testing.assert_allclose(
        res["bias_nchw"], img_np + np.array([10.0, 20.0]).reshape(1, 2, 1, 1)
    )
    np.testing.assert_allclose(
        res["ein_sym"], np.einsum("...ij,...kj->...ik", bmat_np, bmat_np)
    )
    # Segment verification against x_np.T (shape (4, 2))
    xt = x_np.T
    exp_usum = np.zeros((3, 2))
    np.add.at(exp_usum, seg_np, xt)
    np.testing.assert_allclose(res["useg_sum"], exp_usum)
    exp_ssum = np.zeros((3, 2))
    np.add.at(exp_ssum, np.array([0, 0, 1, 2]), xt)
    np.testing.assert_allclose(res["seg_sum"], exp_ssum)
    exp_umax = np.full((3, 2), -np.inf)
    np.maximum.at(exp_umax, seg_np, xt)
    np.testing.assert_allclose(res["useg_max"], exp_umax)
    exp_smax = np.full((3, 2), -np.inf)
    np.maximum.at(exp_smax, np.array([0, 0, 1, 2]), xt)
    np.testing.assert_allclose(res["seg_max"], exp_smax)


def test_int64_ops_onehot_value_bounds_and_sym_zero_anchors() -> None:
    """Cover int64 symbolic ops, bounded OneHot/Minimum, Pad int64/bool, sym_zero_anchors, float32+float64 promo."""
    tr = ArrayApiTracer()
    idx_bounded = tr.register_input("idx_b", (4,), dtype="int64", value_bound=5)
    idx_b2 = tr.register_input("idx_b2", (4,), dtype="int64", value_bound=5)
    idx_2d = tr.register_input("idx_2d", (2, 3), dtype="int64", value_bound=4)
    cond1d = tr.register_input("cond1d", (2,), dtype="bool")
    cond4 = tr.register_input("cond4", (4,), dtype="bool")
    f32_in = tr.register_input("f32_in", (4,), dtype="float32")
    f64_in = tr.register_input("f64_in", (4,), dtype="float64")
    anchor = tr.zeros((4,), dtype="float32")

    g = TfGraphDef(
        nodes=(
            _ph("idx_b", TfDataType.DT_INT64, (4,)),
            _ph("idx_b2", TfDataType.DT_INT64, (4,)),
            _ph("idx_2d", TfDataType.DT_INT64, (2, 3)),
            _ph("cond1d", TfDataType.DT_BOOL, (2,)),
            _ph("cond4", TfDataType.DT_BOOL, (4,)),
            _ph("f32_in", TfDataType.DT_FLOAT, (4,)),
            _ph("f64_in", TfDataType.DT_DOUBLE, (4,)),
            _ph("static_val", TfDataType.DT_INT32, ()),
            _const("one_i", np.int32(1)),
            _const("stride_i", np.int32(5)),
            _const("zero_i", np.int32(0)),
            _const("hi_i", np.int32(4)),
            _const("depth3", np.int32(3)),
            _const("on_b", np.bool_(True)),
            _const("off_b", np.bool_(False)),
            _const("fill_sh4", np.array([4, 2], dtype=np.int32)),
            _const("zero_f64", np.float64(0.0)),
            # int64 ops (Mul -> _DeferredPairIndex, AddV2 -> pair index, Mul with bool -> _DeferredIntMasked)
            TfNodeDef("zl_i", "ZerosLike", inputs=("idx_b",)),
            TfNodeDef("ol_i", "OnesLike", inputs=("idx_b",)),
            TfNodeDef("mul_stride", "Mul", inputs=("idx_b", "stride_i")),
            TfNodeDef("pair_idx", "AddV2", inputs=("mul_stride", "idx_b2")),
            TfNodeDef("masked_i", "Mul", inputs=("idx_b", "cond4")),
            TfNodeDef("max_i", "Maximum", inputs=("idx_b", "zero_i")),
            # Minimum with bounded _DeferredIntMasked (walks .base in _int_value_bound!)
            TfNodeDef("min_i_id", "Minimum", inputs=("masked_i", "hi_i")),
            TfNodeDef("clip_i", "ClipByValue", inputs=("idx_b", "zero_i", "hi_i")),
            TfNodeDef("eq_i", "Equal", inputs=("idx_b", "one_i")),
            TfNodeDef("sel_i_1d", "Select", inputs=("cond1d", "idx_2d", "zero_i")),
            TfNodeDef("sel_i_v2", "SelectV2", inputs=("eq_i", "idx_b", "zero_i")),
            # OneHot with value_bound > depth (5 > 3), bool, and non-last axis=0
            TfNodeDef(
                "oh_b",
                "OneHot",
                inputs=("idx_b", "depth3", "on_b", "off_b"),
                attrs={
                    "T": TfAttrValue("type", int(TfDataType.DT_BOOL)),
                    "axis": TfAttrValue("i", 0),
                },
            ),
            # Fill(0.0) with sym_zero_anchors (cast anchor from float32 -> float64)
            TfNodeDef("dyn_fill0", "Fill", inputs=("fill_sh4", "zero_f64")),
            # Mixed float32 + float64 promotion in _align_binary
            TfNodeDef("mixed_add", "Add", inputs=("f32_in", "f64_in")),
            # Node override with direct non-callable value
            TfNodeDef("direct_ov", "UnknownCustomOp", inputs=()),
        )
    )
    outs = [
        "zl_i",
        "ol_i",
        "pair_idx",
        "max_i",
        "min_i_id",
        "clip_i",
        "eq_i",
        "sel_i_1d",
        "sel_i_v2",
        "oh_b",
        "dyn_fill0",
        "mixed_add",
        "direct_ov",
        "static_val",
    ]
    _, lowered = lower_graphdef_to_tensor_ir(
        g,
        input_specs={
            "idx_b": idx_bounded,
            "idx_b2": idx_b2,
            "idx_2d": idx_2d,
            "cond1d": cond1d,
            "cond4": cond4,
            "f32_in": f32_in,
            "f64_in": f64_in,
            # Plain Python scalar exercises else-branch of input_specs
            "static_val": 42,
        },
        output_names=outs,
        tracer=tr,
        default_float_dtype="float64",
        node_overrides={"direct_ov": np.array([1.0, 2.0])},
        sym_zero_anchors=(anchor,),
    )
    by_out = dict(zip(outs, lowered, strict=True))
    assert isinstance(by_out["zl_i"], np.ndarray) and by_out["zl_i"].dtype == np.int64
    assert isinstance(by_out["ol_i"], np.ndarray) and np.all(by_out["ol_i"] == 1)
    assert by_out["min_i_id"] is not None
    assert by_out["oh_b"].shape == (3, 4) and by_out["oh_b"].dtype == "bool"
    assert (
        by_out["dyn_fill0"].shape == (4, 2) and by_out["dyn_fill0"].dtype == "float64"
    )
    assert by_out["mixed_add"].dtype == "float64"
    assert int(by_out["static_val"]) == 42

    # Also cover (shape, dtype) tuple spec with float_dtype_override & differentiable_inputs
    tr2, res2 = lower_graphdef_to_tensor_ir(
        TfGraphDef(
            nodes=(
                _ph("p", TfDataType.DT_DOUBLE, (3,)),
                TfNodeDef("y", "Neg", inputs=("p",)),
            )
        ),
        input_specs={"p": ((3,), "float64")},
        output_names="y",
        differentiable_inputs={"p"},
        float_dtype_override="float32",
    )
    assert res2[0].dtype == "float32"
    assert tr2 is not None


def test_complex_compile_kwargs_and_function_calls() -> None:
    """Cover complex64/complex128 compile_graphdef_function, kwargs calling, and multi-output FunctionDef."""
    # 1. Complex BatchMatMulV2 with adj_x & adj_y + complex64/complex128 input inference
    g_cplx = TfGraphDef(
        nodes=(
            _ph("a", TfDataType.DT_COMPLEX128, (2, 2, 2)),
            _ph("b", TfDataType.DT_COMPLEX64, (2, 2, 2)),
            TfNodeDef(
                "b128",
                "Cast",
                inputs=("b",),
                attrs={"DstT": TfAttrValue("type", int(TfDataType.DT_COMPLEX128))},
            ),
            TfNodeDef(
                "out",
                "BatchMatMulV2",
                inputs=("a", "b128"),
                attrs={
                    "adj_x": TfAttrValue("b", True),
                    "adj_y": TfAttrValue("b", True),
                },
            ),
        )
    )
    a_np = np.array(
        [[[1 + 2j, 3 - 1j], [0 + 1j, 2 + 0j]], [[2 - 1j, 1 + 1j], [3 + 0j, -1 + 2j]]],
        dtype=np.complex128,
    )
    b_np = np.array(
        [[[1 + 0j, 2 - 1j], [0 + 2j, 1 + 1j]], [[1 - 1j, 0 + 1j], [2 + 1j, 3 - 2j]]],
        dtype=np.complex64,
    )
    fn_c = compile_graphdef_function(
        g_cplx, {"a": a_np, "b": b_np}, "out", backend="cpu"
    )
    expected = np.conj(np.swapaxes(a_np, -1, -2)) @ np.conj(
        np.swapaxes(b_np.astype(np.complex128), -1, -2)
    )
    # Invoke via keyword arguments
    got = fn_c(a=a_np, b=b_np)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    # Error branches on compiled callable
    with pytest.raises(TypeError, match="not both"):
        fn_c(a_np, b=b_np)
    with pytest.raises(TypeError, match="Expected 2 arguments"):
        fn_c(a_np)

    # 2. Multi-output FunctionDef + placeholder attr + wire roundtrip + StatefulPartitionedCall
    fn_def = TfFunctionDef(
        name="split_and_scale",
        input_args=("x",),
        output_args=("out_a", "out_b"),
        nodes=(
            _const("ax0", np.int32(0)),
            TfNodeDef(
                "sp",
                "Split",
                inputs=("ax0", "x"),
                attrs={"num_split": TfAttrValue("i", 2)},
            ),
            TfNodeDef("n0", "Neg", inputs=("sp:output:0",)),
            TfNodeDef("n1", "Abs", inputs=("sp:output:1",)),
            TfNodeDef(
                "c1",
                "Cast",
                inputs=("n1:y:0",),
                attrs={"DstT": TfAttrValue("placeholder", "OutT")},
            ),
        ),
        ret={"out_a": "n0:y:0", "out_b": "c1:y:0"},
    )
    g_fn = parse_graph_def(
        encode_graph_def(
            TfGraphDef(
                nodes=(
                    _ph("x", TfDataType.DT_DOUBLE, (4,)),
                    TfNodeDef(
                        "call",
                        "StatefulPartitionedCall",
                        inputs=("x",),
                        attrs={
                            "f": TfAttrValue(
                                "func",
                                (
                                    "split_and_scale",
                                    {
                                        "OutT": TfAttrValue(
                                            "type", int(TfDataType.DT_DOUBLE)
                                        )
                                    },
                                ),
                            )
                        },
                    ),
                ),
                functions={"split_and_scale": fn_def},
            )
        )
    )
    x_in = np.array([-1.0, 2.0, -3.0, 4.0], dtype=np.float64)
    fn_call = compile_graphdef_function(
        g_fn,
        {"x": x_in},
        ["call:0", "call:1"],
        backend="cpu",
        default_float_dtype="float64",
    )
    out0, out1 = fn_call(x_in)
    np.testing.assert_allclose(out0, np.array([1.0, -2.0]))
    np.testing.assert_allclose(out1, np.array([3.0, 4.0]))


def test_lowerer_error_paths() -> None:
    """Cover error validation branches in TfGraphDefLowerer."""
    tr = ArrayApiTracer()
    empty_g = TfGraphDef(nodes=())

    # Invalid float_dtype_override
    with pytest.raises(ValueError, match="float_dtype_override"):
        TfGraphDefLowerer(empty_g, tr, float_dtype_override="float16")

    low = TfGraphDefLowerer(empty_g, tr, default_float_dtype="float64")
    # get_tensor missing & OOB
    with pytest.raises(KeyError, match="has not been lowered"):
        low.get_tensor("missing:0")
    low._store("one", np.array([1.0]))
    with pytest.raises(IndexError, match="out of range"):
        low.get_tensor("one:1")

    # as_symbolic with static complex64, complex128, bool, int, and fallback dtype
    with tr.activate():
        assert low.as_symbolic(np.array([True])).dtype == "bool"
        assert low.as_symbolic(np.array([1], dtype=np.int32)).dtype == "int64"
        assert (
            low.as_symbolic(np.array([1 + 2j], dtype=np.complex64)).dtype == "complex64"
        )
        assert (
            low.as_symbolic(np.array([1 + 2j], dtype=np.complex128)).dtype
            == "complex128"
        )
        sym_f64 = tr.register_input("sf", (2,), dtype="float64")
        assert low.as_symbolic(sym_f64, dtype="float32").dtype == "float32"

    # Const missing value
    with pytest.raises(ValueError, match="missing 'value'"):
        lower_graphdef_to_tensor_ir(
            TfGraphDef(nodes=(TfNodeDef("c", "Const"),)), {}, "c"
        )

    # Unbound Placeholder
    with pytest.raises(KeyError, match="Unbound TensorFlow Placeholder"):
        lower_graphdef_to_tensor_ir(TfGraphDef(nodes=(_ph("p"),)), {}, "p")

    # Split non-divisible
    g_split = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (5,)),
            _const("ax", np.int32(0)),
            TfNodeDef(
                "sp",
                "Split",
                inputs=("ax", "x"),
                attrs={"num_split": TfAttrValue("i", 2)},
            ),
        )
    )
    with pytest.raises(ValueError, match="cannot divide"):
        lower_graphdef_to_tensor_ir(g_split, {"x": ((5,), "float64")}, "sp")

    # SplitV multiple -1
    g_splitv = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (5,)),
            _const("sz", np.array([-1, -1], dtype=np.int32)),
            _const("ax", np.int32(0)),
            TfNodeDef("spv", "SplitV", inputs=("x", "sz", "ax")),
        )
    )
    with pytest.raises(ValueError, match="multiple -1"):
        lower_graphdef_to_tensor_ir(g_splitv, {"x": ((5,), "float64")}, "spv")

    # Pad with symbolic paddings & PadV2 with symbolic constant_values
    g_pad_sym = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (2,)),
            _ph("p", TfDataType.DT_INT64, (1, 2)),
            TfNodeDef("pd", "Pad", inputs=("x", "p")),
        )
    )
    with pytest.raises(TypeError, match="paddings must be static"):
        lower_graphdef_to_tensor_ir(
            g_pad_sym, {"x": ((2,), "float64"), "p": ((1, 2), "int64")}, "pd"
        )
    g_pad2_sym = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (2,)),
            _const("p", np.array([[1, 1]], dtype=np.int32)),
            _ph("cv", TfDataType.DT_DOUBLE, ()),
            TfNodeDef("pd", "PadV2", inputs=("x", "p", "cv")),
        )
    )
    with pytest.raises(TypeError, match="constant_values must be static"):
        lower_graphdef_to_tensor_ir(
            g_pad2_sym, {"x": ((2,), "float64"), "cv": ((), "float64")}, "pd"
        )

    # Symbolic GatherV2 with batch_dims != 0
    g_gath_bd = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (2, 3)),
            _const("idx", np.array([0, 1], dtype=np.int32)),
            _const("ax", np.int32(0)),
            TfNodeDef(
                "g",
                "GatherV2",
                inputs=("x", "idx", "ax"),
                attrs={"batch_dims": TfAttrValue("i", 1)},
            ),
        )
    )
    with pytest.raises(NotImplementedError, match="batch_dims"):
        lower_graphdef_to_tensor_ir(g_gath_bd, {"x": ((2, 3), "float64")}, "g")

    # OneHot int64 with symbolic on/off
    g_oh_sym = TfGraphDef(
        nodes=(
            _ph("idx", TfDataType.DT_INT64, (2,)),
            _const("d", np.int32(3)),
            _ph("on", TfDataType.DT_INT64, ()),
            _const("off", np.int64(0)),
            TfNodeDef(
                "oh",
                "OneHot",
                inputs=("idx", "d", "on", "off"),
                attrs={"T": TfAttrValue("type", int(TfDataType.DT_INT64))},
            ),
        )
    )
    with pytest.raises(NotImplementedError, match="OneHot int64"):
        lower_graphdef_to_tensor_ir(
            g_oh_sym, {"idx": ((2,), "int64"), "on": ((), "int64")}, "oh"
        )

    # SegmentSum & SegmentMax with symbolic segment_ids
    for seg_op in ("SegmentSum", "SegmentMax"):
        g_seg = TfGraphDef(
            nodes=(
                _ph("x", TfDataType.DT_DOUBLE, (4, 2)),
                _ph("s", TfDataType.DT_INT64, (4,)),
                TfNodeDef("o", seg_op, inputs=("x", "s")),
            )
        )
        with pytest.raises(TypeError, match="requires static segment_ids"):
            lower_graphdef_to_tensor_ir(
                g_seg, {"x": ((4, 2), "float64"), "s": ((4,), "int64")}, "o"
            )

    # FunctionDef call errors: unknown function & arg count mismatch
    g_unk_fn = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (2,)),
            TfNodeDef(
                "c",
                "PartitionedCall",
                inputs=("x",),
                attrs={"f": TfAttrValue("func", ("nope", {}))},
            ),
        )
    )
    with pytest.raises(KeyError, match="unknown FunctionDef"):
        lower_graphdef_to_tensor_ir(g_unk_fn, {"x": ((2,), "float64")}, "c")

    fn_2args = TfFunctionDef(
        name="two_args",
        input_args=("a", "b"),
        output_args=("y",),
        nodes=(TfNodeDef("add", "Add", inputs=("a", "b")),),
        ret={"y": "add:z:0"},
    )
    g_arg_mm = TfGraphDef(
        nodes=(
            _ph("x", TfDataType.DT_DOUBLE, (2,)),
            TfNodeDef(
                "c",
                "PartitionedCall",
                inputs=("x",),
                attrs={"f": TfAttrValue("func", ("two_args", {}))},
            ),
        ),
        functions={"two_args": fn_2args},
    )
    with pytest.raises(ValueError, match="expects 2 args, got 1"):
        lower_graphdef_to_tensor_ir(g_arg_mm, {"x": ((2,), "float64")}, "c")

    # Direct _lower_node call on an unsupported op
    with pytest.raises(NotImplementedError, match="Unsupported TensorFlow op"):
        low._lower_node(TfNodeDef("bad", "CompletelyFakeOp"), [])
