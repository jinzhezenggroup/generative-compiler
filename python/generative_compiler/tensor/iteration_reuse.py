"""Backwards-compatibility shim for :mod:`generative_compiler.opt.iteration_reuse`.

The canonical implementation lives in :mod:`generative_compiler.opt.iteration_reuse`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.iteration_reuse``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import iteration_reuse as _impl
from ..opt.iteration_reuse import (
    IterationReusePlan,
    analyze_iteration_reuse,
    invariant_frontier,
)

__all__ = [
    "IterationReusePlan",
    "analyze_iteration_reuse",
    "invariant_frontier",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
