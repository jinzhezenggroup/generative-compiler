"""Zero-dependency PyTorch PT2 ExportedProgram (``.pt2`` / ``.pte``) -> TensorIR frontend.

Parses ``torch.export.save`` PT2 archives using pure Python stdlib + lazy NumPy
(zero ``torch`` import, zero ``pickle``), lowers Core ATen FX graphs directly
into symbolic dynamic-shape TensorIR for exact symbolic AD forces/virials and
native CPU / CUDA / WASM / WebGPU AOT code generation.

Importing :func:`inspect_pt2_archive` from this package stays completely
NumPy-free; lowering symbols are loaded lazily on first attribute access.
"""

from __future__ import annotations

import typing

from .archive import (
    PT2_SCALAR_TYPE_TO_STR,
    Pt2Archive,
    Pt2ArchiveInfo,
    Pt2Graph,
    Pt2InputSpec,
    Pt2NamedArg,
    Pt2Node,
    Pt2OutputSpec,
    Pt2TensorMeta,
    find_entry_by_suffix,
    inspect_pt2_archive,
    load_pt2_archive,
    pt2_scalar_type_to_ir_str,
    validate_relative_zip_subpath,
)

if typing.TYPE_CHECKING:
    from .lower import (
        SUPPORTED_ATEN_OPS,
        CustomOpHandler,
        Pt2Lowerer,
        compile_pt2_function,
        inspect_unsupported_ops,
        lower_pt2_to_tensor_ir,
        normalize_aten_target,
        trace_pt2_edge_mlip,
    )

_LAZY_LOWER_EXPORTS = frozenset(
    {
        "SUPPORTED_ATEN_OPS",
        "CustomOpHandler",
        "Pt2Lowerer",
        "compile_pt2_function",
        "inspect_unsupported_ops",
        "lower_pt2_to_tensor_ir",
        "normalize_aten_target",
        "trace_pt2_edge_mlip",
    }
)


def __getattr__(name: str) -> typing.Any:
    if name in _LAZY_LOWER_EXPORTS:
        from . import lower

        return getattr(lower, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PT2_SCALAR_TYPE_TO_STR",
    "SUPPORTED_ATEN_OPS",
    "CustomOpHandler",
    "Pt2Archive",
    "Pt2ArchiveInfo",
    "Pt2Graph",
    "Pt2InputSpec",
    "Pt2Lowerer",
    "Pt2NamedArg",
    "Pt2Node",
    "Pt2OutputSpec",
    "Pt2TensorMeta",
    "compile_pt2_function",
    "find_entry_by_suffix",
    "inspect_pt2_archive",
    "inspect_unsupported_ops",
    "load_pt2_archive",
    "lower_pt2_to_tensor_ir",
    "normalize_aten_target",
    "pt2_scalar_type_to_ir_str",
    "trace_pt2_edge_mlip",
    "validate_relative_zip_subpath",
]
