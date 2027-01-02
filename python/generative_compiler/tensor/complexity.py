"""Backwards-compatibility shim for :mod:`generative_compiler.opt.complexity`.

The canonical implementation lives in :mod:`generative_compiler.opt.complexity`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.complexity``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import complexity as _impl
from ..opt.complexity import (
    ComplexityEntry,
    ComplexityMonomial,
    ComplexityReport,
    NodeComplexity,
    _effective_extent,  # noqa: F401
    _einsum_domains,  # noqa: F401
    _monomial,  # noqa: F401
    _reassociate_node,  # noqa: F401
    analyze_complexity,
    node_complexity,
    reassociate_einsums,
)

__all__ = [
    "ComplexityEntry",
    "ComplexityMonomial",
    "ComplexityReport",
    "NodeComplexity",
    "analyze_complexity",
    "node_complexity",
    "reassociate_einsums",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
