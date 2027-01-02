"""Backwards-compatibility shim for :mod:`generative_compiler.ir.types`.

The canonical implementation lives in :mod:`generative_compiler.ir.types`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.types``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ir import types as _impl
from ..ir.types import (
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

__all__ = [
    "MAX_ELEMENTS",
    "SPACE_KINDS",
    "Index",
    "IndexSpace",
    "Symmetry",
    "TensorSpec",
    "checked_shape",
    "checked_size",
    "spec_from_payload",
    "spec_to_payload",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
