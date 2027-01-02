"""Backwards-compatibility shim for :mod:`generative_compiler.ir.dynamic_symbolic`.

The canonical implementation lives in :mod:`generative_compiler.ir.dynamic_symbolic`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.dynamic_symbolic``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ir import dynamic_symbolic as _impl
from ..ir.dynamic_symbolic import (
    _PTR_OPERAND_OPS,  # noqa: F401
    DynamicAxisSpec,
    SymDim,
    _gemm_sym_dims,  # noqa: F401
    _pack_static_arena,  # noqa: F401
    _parse_dynamic_axis_spec,  # noqa: F401
    _propagate_reshape,  # noqa: F401
    _sym_coordinate,  # noqa: F401
    _sym_flat,  # noqa: F401
    _sym_product,  # noqa: F401
    _sym_strides,  # noqa: F401
    pack_dynamic_weights_blob,
    propagate_symbolic_shapes,
)

__all__ = [
    "DynamicAxisSpec",
    "SymDim",
    "pack_dynamic_weights_blob",
    "propagate_symbolic_shapes",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
