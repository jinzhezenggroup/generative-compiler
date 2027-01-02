"""Backwards-compatibility shim for :mod:`generative_compiler.opt.fusion`.

The canonical implementation lives in :mod:`generative_compiler.opt.fusion`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.fusion``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import fusion as _impl
from ..opt.fusion import (
    FUSIBLE_ELEMENTWISE_OPS,
    ElementwiseFusionPlan,
    FusedElementwiseGroup,
    plan_elementwise_fusion,
)

__all__ = [
    "FUSIBLE_ELEMENTWISE_OPS",
    "ElementwiseFusionPlan",
    "FusedElementwiseGroup",
    "plan_elementwise_fusion",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
