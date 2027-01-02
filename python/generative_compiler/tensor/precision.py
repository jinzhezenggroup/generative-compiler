"""Backwards-compatibility shim for :mod:`generative_compiler.opt.precision`.

The canonical implementation lives in :mod:`generative_compiler.opt.precision`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.precision``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import precision as _impl
from ..opt.precision import (
    AUTO_FP32_OPS,
    MIXED_ACCUMULATION_OPS,
    MIXED_ACCUMULATION_SCHEMA,
    REDUCTION_OPS,
    SENSITIVE_OPS,
    CastBoundary,  # noqa: F401
    PrecisionDirective,  # noqa: F401
    PrecisionSchedule,
    ValuePrecision,
    _sensitivity,  # noqa: F401
    check_homogeneous_strict_precision,
    conservative_precision_variants,
    derivative_precision_provenance,
    describe_precision,
    lower_precision,
    precision_execution_contracts,
    remap_precision_execution,
)

__all__ = [
    "AUTO_FP32_OPS",
    "MIXED_ACCUMULATION_OPS",
    "MIXED_ACCUMULATION_SCHEMA",
    "REDUCTION_OPS",
    "SENSITIVE_OPS",
    "PrecisionSchedule",
    "ValuePrecision",
    "check_homogeneous_strict_precision",
    "conservative_precision_variants",
    "derivative_precision_provenance",
    "describe_precision",
    "lower_precision",
    "precision_execution_contracts",
    "remap_precision_execution",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
