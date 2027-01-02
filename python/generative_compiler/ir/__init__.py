"""Layer 1: Core TensorIR types, graph primitives, programs, and symbolic shapes.

Provides the canonical top-level entry point for constructing, hashing,
rebuilding, and symbolically propagating ``TensorIR`` programs without pulling
in automatic differentiation, optimization, backend emitters, or NumPy.

The reference NumPy ``execute`` interpreter is exposed lazily via
``__getattr__`` so importing ``generative_compiler.ir`` remains strictly
NumPy-free for ahead-of-time compilation.
"""

from __future__ import annotations

import importlib
import typing

from .complex_lowering import (
    combine_complex_outputs,
    lower_complex_to_real,
    split_complex_feeds,
)
from .conv_codegen import conv_nd_output_spatial
from .dynamic_symbolic import (
    DynamicAxisSpec,
    SymDim,
    propagate_symbolic_shapes,
)
from .ir import (
    Node,
    PrimitiveContract,
    add,
    atan2,
    broadcast,
    cast,
    cholesky,
    compare,
    complex_compose,
    concat,
    concat_ranges,
    conjugate,
    constant,
    conv_nd,
    conv_nd_transpose,
    cos,
    cubic_spline_1d,
    divide,
    eigh,
    eigh_values,
    eigh_vectors,
    einsum,
    erf,
    erfc,
    exp,
    expm1,
    fft,
    floor,
    gather,
    grouped_einsum,
    ifft,
    imag_part,
    indexed_gather,
    input_tensor,
    is_uniform_constant,
    log,
    log1p,
    logical_and,
    logical_not,
    logical_or,
    multiply,
    power,
    prng_normal,
    prng_uniform,
    rational,
    real_part,
    reduce_sum,
    reshape,
    round_nearest,
    runtime_cartesian_scatter_add,
    runtime_cartesian_select,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    runtime_segment_broadcast,
    runtime_segment_sum,
    sampled_contract,
    scaled_bilinear,
    scatter_add,
    segment_sum,
    sin,
    slice_tensor,
    solve,
    sqrt,
    stop_gradient,
    tanh,
    transpose,
    triangular_solve,
    uniform_constant_raw,
    where,
)
from .program import Program, hash_node, node_hashes, rebuild_program
from .transpose_lowering import coalesce_symbolic_transpose, coalesce_transpose
from .types import (
    MAX_ELEMENTS,
    SPACE_KINDS,
    Index,
    IndexSpace,
    Symmetry,
    TensorSpec,
    checked_shape,
    checked_size,
    spec_from_payload,
    spec_to_payload,
)

if typing.TYPE_CHECKING:
    from .conv_codegen import conv_nd_numpy, conv_nd_transpose_numpy
    from .interpreter import Execution, evaluate_nodes, execute
    from .prng import philox4x32_10_u32, philox_normal, philox_uniform

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Execution": ("generative_compiler.ir.interpreter", "Execution"),
    "conv_nd_numpy": ("generative_compiler.ir.conv_codegen", "conv_nd_numpy"),
    "conv_nd_transpose_numpy": (
        "generative_compiler.ir.conv_codegen",
        "conv_nd_transpose_numpy",
    ),
    "evaluate_nodes": ("generative_compiler.ir.interpreter", "evaluate_nodes"),
    "execute": ("generative_compiler.ir.interpreter", "execute"),
    "philox4x32_10_u32": ("generative_compiler.ir.prng", "philox4x32_10_u32"),
    "philox_normal": ("generative_compiler.ir.prng", "philox_normal"),
    "philox_uniform": ("generative_compiler.ir.prng", "philox_uniform"),
}


def __getattr__(name: str) -> typing.Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr = target
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MAX_ELEMENTS",
    "SPACE_KINDS",
    "DynamicAxisSpec",
    "Execution",
    "Index",
    "IndexSpace",
    "Node",
    "PrimitiveContract",
    "Program",
    "SymDim",
    "Symmetry",
    "TensorSpec",
    "add",
    "atan2",
    "broadcast",
    "cast",
    "checked_shape",
    "checked_size",
    "cholesky",
    "coalesce_symbolic_transpose",
    "coalesce_transpose",
    "combine_complex_outputs",
    "compare",
    "complex_compose",
    "concat",
    "concat_ranges",
    "conjugate",
    "constant",
    "conv_nd",
    "conv_nd_numpy",
    "conv_nd_output_spatial",
    "conv_nd_transpose",
    "conv_nd_transpose_numpy",
    "cos",
    "cubic_spline_1d",
    "divide",
    "eigh",
    "eigh_values",
    "eigh_vectors",
    "einsum",
    "erf",
    "erfc",
    "evaluate_nodes",
    "execute",
    "exp",
    "expm1",
    "fft",
    "floor",
    "gather",
    "grouped_einsum",
    "hash_node",
    "ifft",
    "imag_part",
    "indexed_gather",
    "input_tensor",
    "is_uniform_constant",
    "log",
    "log1p",
    "logical_and",
    "logical_not",
    "logical_or",
    "lower_complex_to_real",
    "multiply",
    "node_hashes",
    "philox4x32_10_u32",
    "philox_normal",
    "philox_uniform",
    "power",
    "prng_normal",
    "prng_uniform",
    "propagate_symbolic_shapes",
    "rational",
    "real_part",
    "rebuild_program",
    "reduce_sum",
    "reshape",
    "round_nearest",
    "runtime_cartesian_scatter_add",
    "runtime_cartesian_select",
    "runtime_indexed_max",
    "runtime_indexed_scatter_add",
    "runtime_indexed_select",
    "runtime_segment_broadcast",
    "runtime_segment_sum",
    "sampled_contract",
    "scaled_bilinear",
    "scatter_add",
    "segment_sum",
    "sin",
    "slice_tensor",
    "solve",
    "spec_from_payload",
    "spec_to_payload",
    "split_complex_feeds",
    "sqrt",
    "stop_gradient",
    "tanh",
    "transpose",
    "triangular_solve",
    "uniform_constant_raw",
    "where",
]
