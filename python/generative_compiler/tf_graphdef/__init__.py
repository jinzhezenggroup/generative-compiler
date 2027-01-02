"""Zero-dependency TensorFlow ``GraphDef`` (``.pb``) -> TensorIR frontend.

Parses frozen TensorFlow ``.pb`` protobuf graphs (and live TF ``GraphDef`` /
``Graph`` / ``ConcreteFunction`` objects) using a pure-Python wire-format
decoder — requiring neither ``tensorflow`` nor ``google.protobuf`` — and
lowers reachable subgraphs into symbolic dynamic-shape TensorIR for automatic
differentiation and native CPU / CUDA / WASM / WebGPU AOT code generation.
"""

from __future__ import annotations

from .lower import (
    SUPPORTED_TF_OPS,
    CustomOpHandler,
    TfGraphDefLowerer,
    compile_graphdef_function,
    inspect_unsupported_ops,
    lower_graphdef_to_tensor_ir,
    resolve_reshape_shape,
    static_int_scalar,
)
from .proto import (
    TfAttrValue,
    TfDataType,
    TfFunctionDef,
    TfGraphDef,
    TfNodeDef,
    TfTensorShape,
    encode_graph_def,
    load_graph_def,
    parse_graph_def,
    parse_tensor_name,
    tf_dtype_to_ir_str,
)

__all__ = [
    "SUPPORTED_TF_OPS",
    "CustomOpHandler",
    "TfAttrValue",
    "TfDataType",
    "TfFunctionDef",
    "TfGraphDef",
    "TfGraphDefLowerer",
    "TfNodeDef",
    "TfTensorShape",
    "compile_graphdef_function",
    "encode_graph_def",
    "inspect_unsupported_ops",
    "load_graph_def",
    "lower_graphdef_to_tensor_ir",
    "parse_graph_def",
    "parse_tensor_name",
    "resolve_reshape_shape",
    "static_int_scalar",
    "tf_dtype_to_ir_str",
]
