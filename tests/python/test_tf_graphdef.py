"""Tests for the zero-dependency TensorFlow ``GraphDef`` -> TensorIR frontend."""

from __future__ import annotations

import struct
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.mlip.spec import DenseNlistInputs, trace_dense_nlist_mlip
from generative_compiler.tensor.native_jit import compile_and_load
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
    resolve_reshape_shape,
    static_int_scalar,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray


def _const(name: str, arr: np.ndarray | np.generic | list | float | bool) -> TfNodeDef:
    np_arr = np.asarray(arr)
    return TfNodeDef(
        name=name,
        op="Const",
        attrs={"value": TfAttrValue("tensor", np_arr)},
    )


def _placeholder(
    name: str, dtype: TfDataType = TfDataType.DT_DOUBLE, shape: tuple[int, ...] = ()
) -> TfNodeDef:
    return TfNodeDef(
        name=name,
        op="Placeholder",
        attrs={
            "dtype": TfAttrValue("type", int(dtype)),
            "shape": TfAttrValue("shape", TfTensorShape(shape)),
        },
    )


def test_graphdef_protobuf_roundtrip_and_dce_zero_dep(tmp_path: Path) -> None:
    """Verify pure-Python protobuf round-trip and DCE without TF or google.protobuf."""
    graph = TfGraphDef(
        nodes=(
            _placeholder("x", TfDataType.DT_DOUBLE, (4, 3)),
            _const("w", np.arange(12, dtype=np.float64).reshape(3, 4)),
            _const("b", np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float64)),
            _const("label", np.array([b"O H"], dtype=object)),
            TfNodeDef(
                name="mm",
                op="MatMul",
                inputs=("x", "w"),
                attrs={
                    "transpose_a": TfAttrValue("b", False),
                    "transpose_b": TfAttrValue("b", False),
                },
            ),
            TfNodeDef(
                name="out",
                op="BiasAdd",
                inputs=("mm", "b"),
                control_inputs=("dead_op",),
                attrs={"data_format": TfAttrValue("s", b"NHWC")},
            ),
            # Unreachable custom op that DCE must drop when targeting "out".
            TfNodeDef(
                name="dead_op",
                op="NonExistentCustomGradOp",
                inputs=("out",),
                attrs={
                    "sel": TfAttrValue("list_i", (12, 24)),
                    "rcut": TfAttrValue("f", 6.0),
                },
            ),
        )
    )
    raw = encode_graph_def(graph)
    pb_file = tmp_path / "sample.pb"
    pb_file.write_bytes(raw)

    decoded = load_graph_def(pb_file)
    by_name = decoded.node_map()
    assert np.array_equal(
        by_name["w"].attr_tensor("value"),
        np.arange(12, dtype=np.float64).reshape(3, 4),
    )
    # 0-d scalar Const round-trip must preserve () shape (not promote to (1,)).
    scalar_gd = parse_graph_def(
        encode_graph_def(TfGraphDef(nodes=(_const("s", np.int32(7)),)))
    )
    s_arr = scalar_gd.node_map()["s"].attr_tensor("value")
    assert s_arr is not None and s_arr.shape == () and int(s_arr.item()) == 7
    label_arr = by_name["label"].attr_tensor("value")
    assert label_arr is not None and label_arr.item() == b"O H"
    assert by_name["dead_op"].attr_list("sel") == (12, 24)
    assert by_name["dead_op"].attr_f("rcut") == pytest.approx(6.0)
    assert by_name["out"].control_inputs == ("dead_op",)

    pruned = decoded.prune_to_outputs(["out"])
    pruned_names = [n.name for n in pruned]
    assert pruned_names == ["x", "w", "mm", "b", "out"]
    assert "dead_op" not in pruned_names


def test_tensor_proto_scalar_broadcast_rule() -> None:
    """TensorFlow TensorProto repeats the last *_val element to fill tensor_shape."""
    # Manually craft a TensorProto with dtype=DT_FLOAT(1), shape=(2, 3), float_val=[2.5].
    dim2 = b"\x08\x02"
    dim3 = b"\x08\x03"
    shape_msg = (
        b"\x12" + bytes([len(dim2)]) + dim2 + b"\x12" + bytes([len(dim3)]) + dim3
    )
    tensor_msg = (
        b"\x08\x01"  # dtype = DT_FLOAT
        + b"\x12"
        + bytes([len(shape_msg)])
        + shape_msg
        + b"\x2d"
        + struct.pack("<f", 2.5)  # float_val (field 5, fixed32)
    )
    attr_val = b"\x42" + bytes([len(tensor_msg)]) + tensor_msg  # field 8: tensor
    map_entry = b"\x0a\x05value\x12" + bytes([len(attr_val)]) + attr_val
    node_msg = b"\x0a\x01c\x12\x05Const\x2a" + bytes([len(map_entry)]) + map_entry
    gd_bytes = b"\x0a" + bytes([len(node_msg)]) + node_msg

    gd = parse_graph_def(gd_bytes)
    arr = gd.node_map()["c"].attr_tensor("value")
    assert arr is not None
    assert arr.shape == (2, 3)
    assert arr.dtype == np.float32
    np.testing.assert_allclose(arr, np.full((2, 3), 2.5, dtype=np.float32))


def test_compile_graphdef_mlp_softmax_and_dtype_override() -> None:
    """Compile a synthetic GraphDef (MLP + Softmax + GatherV2 + StridedSlice) to native CPU."""
    rng = np.random.default_rng(123)
    w1 = rng.normal(size=(4, 6)).astype(np.float64)
    b1 = rng.normal(size=(6,)).astype(np.float64)
    w2 = rng.normal(size=(6, 3)).astype(np.float64)
    emb = rng.normal(size=(2, 4)).astype(np.float64)

    graph = TfGraphDef(
        nodes=(
            _placeholder("x", TfDataType.DT_DOUBLE, (5, 4)),
            _placeholder("t", TfDataType.DT_INT32, (5,)),
            _const("emb", emb),
            _const("axis0", np.int32(0)),
            TfNodeDef("e_t", "GatherV2", inputs=("emb", "t", "axis0")),
            TfNodeDef("x_plus_e", "AddV2", inputs=("x", "e_t")),
            _const("w1", w1),
            _const("b1", b1),
            TfNodeDef("mm1", "MatMul", inputs=("x_plus_e", "w1")),
            TfNodeDef("h1", "BiasAdd", inputs=("mm1", "b1")),
            TfNodeDef("a1", "Tanh", inputs=("h1",)),
            _const("w2", w2),
            TfNodeDef("logits", "MatMul", inputs=("a1", "w2")),
            TfNodeDef("probs", "Softmax", inputs=("logits",)),
            _const("ss_begin", np.array([0, 1], dtype=np.int32)),
            _const("ss_end", np.array([5, 3], dtype=np.int32)),
            _const("ss_strides", np.array([1, 1], dtype=np.int32)),
            TfNodeDef(
                "sliced",
                "StridedSlice",
                inputs=("probs", "ss_begin", "ss_end", "ss_strides"),
                attrs={
                    "begin_mask": TfAttrValue("i", 1),
                    "end_mask": TfAttrValue("i", 1),
                },
            ),
            _const("red_ax", np.array([1], dtype=np.int32)),
            TfNodeDef("out", "Sum", inputs=("sliced", "red_ax")),
        )
    )
    raw_pb = encode_graph_def(graph)

    x_in = rng.normal(size=(5, 4)).astype(np.float64)
    t_in = np.array([0, 1, 0, 1, 0], dtype=np.int64)

    # Expected NumPy reference
    h = np.tanh((x_in + emb[t_in]) @ w1 + b1)
    logits = h @ w2
    logits_s = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits_s) / np.sum(np.exp(logits_s), axis=-1, keepdims=True)
    expected = np.sum(probs[:, 1:3], axis=1)

    fn64 = compile_graphdef_function(
        raw_pb,
        {"x": x_in, "t": t_in},
        "out",
        backend="cpu",
        default_float_dtype="float64",
    )
    got64 = fn64(x_in, t_in)
    np.testing.assert_allclose(got64, expected, rtol=1e-13, atol=1e-13)

    # Lower the exact same float64 .pb into float32 via float_dtype_override.
    fn32 = compile_graphdef_function(
        raw_pb,
        {"x": x_in.astype(np.float32), "t": t_in},
        "out",
        backend="cpu",
        default_float_dtype="float32",
        float_dtype_override="float32",
    )
    got32 = fn32(x_in.astype(np.float32), t_in)
    assert got32.dtype == np.float32
    np.testing.assert_allclose(got32, expected.astype(np.float32), rtol=1e-5, atol=1e-5)


def test_custom_op_handler_dynamic_dense_nlist_with_ad() -> None:
    """Verify custom_op_handlers + trace_dense_nlist_mlip dynamic (N, M) energy & force AD."""
    rng = np.random.default_rng(7)
    w_e = rng.normal(size=(4, 1)).astype(np.float64)
    b_e = rng.normal(size=(1,)).astype(np.float64)
    # Graph: CustomEnvOp -> Reshape -> Tanh -> MatMul(w_e) + b_e -> Sum -> o_energy
    graph = TfGraphDef(
        nodes=(
            _placeholder("t_coord", TfDataType.DT_DOUBLE),
            _placeholder("t_type", TfDataType.DT_INT32),
            _placeholder("t_natoms", TfDataType.DT_INT32, (4,)),
            TfNodeDef(
                "env",
                "CustomPairEnv",
                inputs=("t_coord", "t_type", "t_natoms"),
                attrs={"rcut": TfAttrValue("f", 4.0)},
            ),
            TfNodeDef("act", "Tanh", inputs=("env:0",)),
            _const("w_e", w_e),
            _const("b_e", b_e),
            TfNodeDef("mm", "MatMul", inputs=("act", "w_e")),
            TfNodeDef("ea_raw", "BiasAdd", inputs=("mm", "b_e")),
            _const("ax_last", np.array([1], dtype=np.int32)),
            TfNodeDef("o_atom_energy", "Sum", inputs=("ea_raw", "ax_last")),
            _const("ax0", np.array([0], dtype=np.int32)),
            TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "ax0")),
        )
    )

    def _energy_fn(d: DenseNlistInputs) -> tuple[SymbolicArray, SymbolicArray]:
        tr = d.tracer

        def _pair_env_handler(
            lowerer: TfGraphDefLowerer, node: TfNodeDef, invals: list[Any]
        ) -> list[SymbolicArray]:
            del lowerer, invals
            rc = float(node.attr_f("rcut"))
            nloc, nnei = d.n_atoms, d.nsel
            coord_m = tr.reshape(d.extended_coord, (d.n_all, 3))
            nlist_flat = tr.reshape(d.nlist, (nloc * nnei,))
            coord_r = tr.reshape(tr.take(coord_m, nlist_flat, axis=0), (nloc, nnei, 3))
            coord_l = tr.reshape(d.extended_coord[:, :nloc, :], (nloc, 1, 3))
            diff = coord_r - coord_l
            mask_f = tr.reshape(tr.astype(d.nlist_mask, "float64"), (nloc, nnei, 1))
            r = tr.sqrt(
                tr.sum(tr.square(diff), axis=-1, keepdims=True) + (1.0 - mask_f)
            )
            sw = tr.clip(1.0 - r / rc, 0.0, 1.0) * mask_f
            feat = tr.sum(tr.concat([sw, diff * sw], axis=-1), axis=1)  # (nloc, 4)
            return [feat]

        lowerer = TfGraphDefLowerer(
            graph,
            tr,
            default_float_dtype="float64",
            custom_op_handlers={"CustomPairEnv": _pair_env_handler},
        )
        o_e, o_ae = lowerer.run(
            inputs={
                "t_coord": tr.reshape(d.extended_coord, (d.n_all * 3,)),
                "t_type": tr.reshape(d.extended_atype, (d.n_all,)),
                "t_natoms": np.array(
                    [d.n_atoms, d.n_all, d.n_atoms, 0], dtype=np.int32
                ),
            },
            output_names=["o_energy", "o_atom_energy"],
        )
        return tr.reshape(o_e, ()), tr.reshape(o_ae, (d.n_atoms,))

    # Trace at N=5, M=7; evaluate at N=3, M=3 (different dynamic shape!)
    traced, _ = trace_dense_nlist_mlip(
        _energy_fn,
        rcut=4.0,
        species=["Ar"],
        sel=[4],
        mixed_types=True,
        trace_n_atoms=5,
        trace_n_all=7,
        edge_dtype="float64",
    )
    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )

    coords = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.3, -0.4], [0.4, 1.5, 0.6]], dtype=np.float64
    )
    nlist = np.array([[1, 2, 0, 0], [0, 2, 0, 0], [0, 1, 0, 0]], dtype=np.int64)
    mask = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [True, True, False, False],
        ],
        dtype=bool,
    )

    def _eval(c: np.ndarray) -> dict[str, np.ndarray]:
        feeds = {
            "extended_coord": c,
            "extended_atype": np.zeros(3, dtype=np.int64),
            "local_atype": np.zeros(3, dtype=np.int64),
            "nlist": nlist.reshape(-1),
            "nlist_mask": mask.reshape(-1),
            "mapping": np.arange(3, dtype=np.int64),
            "local_idx": np.arange(3, dtype=np.int64),
        }
        return runner.run(
            {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
        )

    out = _eval(coords)
    grad_ad = np.asarray(out["coord_grad"]).reshape(3, 3)

    # Central finite-difference check on conservative gradient.
    eps = 1e-6
    grad_fd = np.zeros_like(coords)
    for i in range(3):
        for j in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[i, j] += eps
            cm[i, j] -= eps
            ep = float(np.asarray(_eval(cp)["energy"]).reshape(-1)[0])
            em = float(np.asarray(_eval(cm)["energy"]).reshape(-1)[0])
            grad_fd[i, j] = (ep - em) / (2.0 * eps)

    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-7)


def test_node_overrides_cut_point() -> None:
    """Nodes in node_overrides act as graph cut points whose upstream inputs are skipped."""
    graph = TfGraphDef(
        nodes=(
            TfNodeDef("upstream_unsupported", "UnsupportedOp", inputs=()),
            _const("scale", np.array([2.0, 3.0], dtype=np.float64)),
            TfNodeDef("y", "Mul", inputs=("upstream_unsupported", "scale")),
        )
    )
    tr, outs = lower_graphdef_to_tensor_ir(
        graph,
        input_specs={},
        output_names=["y"],
        default_float_dtype="float64",
        node_overrides={
            "upstream_unsupported": lambda low, _node: low.tracer.register_input(
                "x_cut", (2,), dtype="float64"
            )
        },
    )
    assert len(outs) == 1
    assert outs[0].shape == (2,)
    assert (
        "x_cut" in {inp.name for inp in outs[0].node.inputs[0].inputs or ()}
        or outs[0].node.op == "multiply"
    )
    assert tr is not None


@pytest.mark.frontend
def test_live_tf2_concrete_function_parity() -> None:
    """Verify live TF2 ConcreteFunction lowering against TensorFlow eager execution."""
    tf = pytest.importorskip("tensorflow")
    rng = np.random.default_rng(99)
    w1 = tf.constant(rng.normal(size=(4, 8)).astype(np.float64))
    b1 = tf.constant(rng.normal(size=(8,)).astype(np.float64))
    w2 = tf.constant(rng.normal(size=(8, 3)).astype(np.float64))

    @tf.function
    def model(x: Any, seg_ids: Any) -> Any:
        h = tf.nn.tanh(tf.matmul(x, w1) + b1)
        p = tf.nn.softmax(tf.matmul(h, w2), axis=-1)
        return tf.math.unsorted_segment_sum(p, seg_ids, num_segments=3)

    x_np = rng.normal(size=(6, 4)).astype(np.float64)
    seg_np = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
    cf = model.get_concrete_function(
        tf.TensorSpec([6, 4], tf.float64, name="x"),
        tf.TensorSpec([6], tf.int32, name="seg_ids"),
    )
    ref = cf(tf.constant(x_np), tf.constant(seg_np)).numpy()
    compiled = compile_graphdef_function(
        cf,
        {"x": x_np, "seg_ids": seg_np.astype(np.int64)},
        cf.outputs[0].name,
        backend="cpu",
        default_float_dtype="float64",
    )
    got = compiled(x_np, seg_np.astype(np.int64))
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_gelu_custom_and_unsupported_op_preflight() -> None:
    """Verify Gelu/GeluCustom lowering and upfront inspect_unsupported_ops preflight."""
    graph = TfGraphDef(
        nodes=(
            _placeholder("x", TfDataType.DT_DOUBLE, (4,)),
            TfNodeDef("g", "GeluCustom", inputs=("x",)),
            TfNodeDef("bad", "MysteryCustomOp", inputs=("g",)),
        )
    )
    assert inspect_unsupported_ops(graph, "g", input_names={"x"}) == {}
    assert inspect_unsupported_ops(graph, "bad", input_names={"x"}) == {
        "MysteryCustomOp": ["bad"]
    }
    with pytest.raises(NotImplementedError, match="MysteryCustomOp"):
        lower_graphdef_to_tensor_ir(graph, {"x": ((4,), "float64")}, "bad")

    x_in = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float64)
    expected = (
        0.5 * x_in * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x_in + 0.044715 * x_in**3)))
    )
    fn = compile_graphdef_function(
        graph, {"x": x_in}, "g", backend="cpu", default_float_dtype="float64"
    )
    np.testing.assert_allclose(fn(x_in), expected, rtol=1e-13, atol=1e-13)


def test_review_regressions_ops_functiondef_einsum_and_scoped_names() -> None:
    """Regression coverage for review findings: extended math/reductions, FunctionDef, Einsum, scoped names, deep DFS."""
    # 1. Extended unary math & reductions (Sign, Sinh, Cosh, Asin, Acos, Atan, Acosh, Atanh, Ceil, Erfc, Prod, All, Any)
    graph_math = TfGraphDef(
        nodes=(
            _placeholder("import/x", TfDataType.DT_DOUBLE, (4,)),
            _placeholder("import/idx", TfDataType.DT_INT32, (4,)),
            TfNodeDef("s_sign", "Sign", inputs=("import/x",)),
            TfNodeDef("s_sinh", "Sinh", inputs=("import/x",)),
            TfNodeDef("s_cosh", "Cosh", inputs=("import/x",)),
            TfNodeDef("s_asin", "Asin", inputs=("import/x",)),
            TfNodeDef("s_acos", "Acos", inputs=("import/x",)),
            TfNodeDef("s_atan", "Atan", inputs=("import/x",)),
            _const("two", np.float64(2.0)),
            TfNodeDef("x_ge1", "AddV2", inputs=("import/x", "two")),
            TfNodeDef("s_acosh", "Acosh", inputs=("x_ge1",)),
            TfNodeDef("s_atanh", "Atanh", inputs=("import/x",)),
            TfNodeDef("s_ceil", "Ceil", inputs=("import/x",)),
            TfNodeDef("s_erfc", "Erfc", inputs=("import/x",)),
            TfNodeDef(
                "s_gelu_exact",
                "Gelu",
                inputs=("import/x",),
                attrs={"approximate": TfAttrValue("b", False)},
            ),
            _const("ax0", np.array([0], dtype=np.int32)),
            TfNodeDef("s_prod", "Prod", inputs=("x_ge1", "ax0")),
            TfNodeDef(
                "s_sum",
                "AddN",
                inputs=(
                    "s_sign",
                    "s_sinh",
                    "s_cosh",
                    "s_asin",
                    "s_acos",
                    "s_atan",
                    "s_acosh",
                    "s_atanh",
                    "s_ceil",
                    "s_erfc",
                    "s_gelu_exact",
                ),
            ),
            _const("zero", np.float64(0.0)),
            TfNodeDef("pos", "Greater", inputs=("import/x", "zero")),
            TfNodeDef("s_all", "All", inputs=("pos", "ax0")),
            TfNodeDef("s_any", "Any", inputs=("pos", "ax0")),
            # Einsum with ellipsis and implicit output
            _const("m_a", np.arange(12, dtype=np.float64).reshape(2, 2, 3)),
            TfNodeDef(
                "ein_ell",
                "Einsum",
                inputs=("m_a", "m_a"),
                attrs={"equation": TfAttrValue("s", b"...ij,...kj->...ik")},
            ),
            # OneHot static OOB (-1) masking
            _const("oh_idx", np.array([0, -1, 2, 5], dtype=np.int32)),
            _const("oh_depth", np.int32(3)),
            _const("oh_on", np.float64(1.0)),
            _const("oh_off", np.float64(0.0)),
            TfNodeDef(
                "oh_static",
                "OneHot",
                inputs=("oh_idx", "oh_depth", "oh_on", "oh_off"),
                attrs={"T": TfAttrValue("type", int(TfDataType.DT_DOUBLE))},
            ),
            # Symbolic OneHot on dynamic placeholder without registered value_bound
            TfNodeDef(
                "oh_sym",
                "OneHot",
                inputs=("import/idx", "oh_depth", "oh_on", "oh_off"),
                attrs={"T": TfAttrValue("type", int(TfDataType.DT_DOUBLE))},
            ),
            # Float Range & float32 Fill dtype preservation
            _const("r_s", np.float32(0.0)),
            _const("r_l", np.float32(1.0)),
            _const("r_d", np.float32(0.25)),
            TfNodeDef(
                "f_range",
                "Range",
                inputs=("r_s", "r_l", "r_d"),
                attrs={"Tidx": TfAttrValue("type", int(TfDataType.DT_FLOAT))},
            ),
            _const("f_dims", np.array([2, 2], dtype=np.int32)),
            _const("f_val", np.float32(1.5)),
            TfNodeDef("f_fill", "Fill", inputs=("f_dims", "f_val")),
        )
    )
    x_in = np.array([-0.4, -0.1, 0.2, 0.5], dtype=np.float64)
    idx_in = np.array([0, 1, 2, 0], dtype=np.int32)
    fn = compile_graphdef_function(
        graph_math,
        {"import/x": x_in, "import/idx": idx_in},
        ["s_sum", "s_prod", "s_all", "s_any", "oh_sym"],
        backend="cpu",
        default_float_dtype="float64",
    )
    got_sum, got_prod, got_all, got_any, got_oh_sym = fn(x_in, idx_in)
    assert np.all(np.isfinite(got_sum))
    np.testing.assert_allclose(got_prod, np.prod(x_in + 2.0), rtol=1e-12, atol=1e-12)
    assert bool(got_all) is False
    assert bool(got_any) is True
    np.testing.assert_allclose(
        got_oh_sym,
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64),
    )

    # Verify static OneHot OOB, float Range, and float32 Fill
    _, static_outs = lower_graphdef_to_tensor_ir(
        graph_math,
        {"import/x": ((4,), "float64"), "import/idx": ((4,), "int64")},
        ["oh_static", "f_range", "f_fill", "ein_ell"],
        default_float_dtype="float64",
    )
    np.testing.assert_allclose(
        static_outs[0],
        np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float64),
    )
    assert static_outs[1].dtype == np.float32
    np.testing.assert_allclose(
        static_outs[1], np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float32)
    )
    assert static_outs[2].dtype == np.float32

    # 2. FunctionDef round-trip encoding, placeholder attr substitution, and inspect_unsupported_ops recursion
    fn_def = TfFunctionDef(
        name="scale_cast",
        input_args=("a",),
        output_args=("res",),
        nodes=(
            _const("k", np.float64(3.0)),
            TfNodeDef("m", "Mul", inputs=("a", "k")),
            TfNodeDef(
                "c",
                "Cast",
                inputs=("m:z:0",),
                attrs={"DstT": TfAttrValue("placeholder", "OutT")},
            ),
        ),
        ret={"res": "c:y:0"},
    )
    call_graph = TfGraphDef(
        nodes=(
            _placeholder("x", TfDataType.DT_DOUBLE, (3,)),
            TfNodeDef(
                "call",
                "PartitionedCall",
                inputs=("x",),
                attrs={
                    "f": TfAttrValue(
                        "func",
                        (
                            "scale_cast",
                            {"OutT": TfAttrValue("type", int(TfDataType.DT_DOUBLE))},
                        ),
                    )
                },
            ),
        ),
        functions={"scale_cast": fn_def},
    )
    roundtripped = parse_graph_def(encode_graph_def(call_graph))
    assert "scale_cast" in roundtripped.functions
    assert inspect_unsupported_ops(roundtripped, "call", input_names={"x"}) == {}
    fn_call = compile_graphdef_function(
        roundtripped,
        {"x": np.array([1.0, 2.0, 3.0], dtype=np.float64)},
        "call",
        backend="cpu",
        default_float_dtype="float64",
    )
    np.testing.assert_allclose(
        fn_call(np.array([1.0, 2.0, 3.0], dtype=np.float64)),
        np.array([3.0, 6.0, 9.0], dtype=np.float64),
    )

    # 3. Iterative prune_to_outputs handles >1200 chained nodes without RecursionError
    chain = [_placeholder("n0", TfDataType.DT_FLOAT, (2,))]
    for i in range(1, 1250):
        chain.append(TfNodeDef(f"n{i}", "Identity", inputs=(f"n{i - 1}",)))
    pruned = TfGraphDef(nodes=tuple(chain)).prune_to_outputs(["n1249"])
    assert len(pruned) == 1250


def test_import_has_no_tensorflow_or_protobuf_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing and parsing via tf_graphdef succeeds with tensorflow & google blocked."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)
    g = TfGraphDef(nodes=(_const("a", np.array([1.0, 2.0], dtype=np.float32)),))
    raw = encode_graph_def(g)
    decoded = parse_graph_def(raw)
    val = decoded.node_map()["a"].attr_tensor("value")
    assert val is not None
    np.testing.assert_allclose(val, np.array([1.0, 2.0], dtype=np.float32))


def test_public_shape_helpers_and_select_uniform_int64_fill() -> None:
    """Verify public static_int_scalar/resolve_reshape_shape and SelectV2 with int64 Fill."""
    assert static_int_scalar(7) == 7
    assert static_int_scalar(np.array([[3]], dtype=np.int32)) == 3
    with pytest.raises(ValueError, match="scalar integer"):
        static_int_scalar(np.array([1, 2], dtype=np.int32))

    assert resolve_reshape_shape((2, -1, 3), 24) == (2, 4, 3)
    with pytest.raises(ValueError, match="multiple -1"):
        resolve_reshape_shape((-1, -1), 6)
    with pytest.raises(ValueError, match="Cannot reshape"):
        resolve_reshape_shape((5, -1), 12)

    # SelectV2(t >= 0, t, Fill(Shape(t), 0)) followed by GatherV2 (mirrors TF zeros_like pattern)
    emb = np.array([[1.5, -0.5], [2.0, 3.0], [-1.0, 4.5]], dtype=np.float64)
    graph = TfGraphDef(
        nodes=(
            _placeholder("t", TfDataType.DT_INT32, (4,)),
            _const("emb", emb),
            _const("zero", np.int32(0)),
            _const("axis0", np.int32(0)),
            TfNodeDef("shp", "Shape", inputs=("t",)),
            TfNodeDef("zeros_sym", "Fill", inputs=("shp", "zero")),
            TfNodeDef("cond", "GreaterEqual", inputs=("t", "zero")),
            TfNodeDef("safe_t", "SelectV2", inputs=("cond", "t", "zeros_sym")),
            TfNodeDef("out", "GatherV2", inputs=("emb", "safe_t", "axis0")),
        )
    )
    fn = compile_graphdef_function(
        graph,
        {"t": np.array([0, 1, 2, 1], dtype=np.int64)},
        "out",
        backend="cpu",
        default_float_dtype="float64",
    )
    t_in = np.array([2, 0, 1, 2], dtype=np.int64)
    np.testing.assert_allclose(fn(t_in), emb[t_in])
