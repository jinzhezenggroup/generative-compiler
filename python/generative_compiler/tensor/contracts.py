"""Backwards-compatibility shim for :mod:`generative_compiler.ir.contracts`.

The canonical implementation lives in :mod:`generative_compiler.ir.contracts`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.contracts``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ir import contracts as _impl
from ..ir.contracts import (
    DynamicBackendName,
    DynamicBufferManifest,
    DynamicProgramManifest,
    DynamicWeightEntry,
    DynamicWeightsBinManifest,
    GemmPrecisionMode,
    SymbolicExtentSpec,
    WeightStorageDtype,
)

__all__ = [
    "DynamicBackendName",
    "DynamicBufferManifest",
    "DynamicProgramManifest",
    "DynamicWeightEntry",
    "DynamicWeightsBinManifest",
    "GemmPrecisionMode",
    "SymbolicExtentSpec",
    "WeightStorageDtype",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
