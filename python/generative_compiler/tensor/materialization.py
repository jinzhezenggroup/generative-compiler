"""Backwards-compatibility shim for :mod:`generative_compiler.opt.materialization`.

The canonical implementation lives in :mod:`generative_compiler.opt.materialization`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.materialization``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import materialization as _impl
from ..opt.materialization import (
    RESOURCE_SCOPE,
    RULE,
    RULES,
    SUM_RULE,
    MaterializationDecision,
    MaterializationFootprint,
    MaterializationPlan,
    materialization_footprint,
    plan_materializations,
)

__all__ = [
    "RESOURCE_SCOPE",
    "RULE",
    "RULES",
    "SUM_RULE",
    "MaterializationDecision",
    "MaterializationFootprint",
    "MaterializationPlan",
    "materialization_footprint",
    "plan_materializations",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
