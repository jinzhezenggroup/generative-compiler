"""Backwards-compatibility shim for :mod:`generative_compiler.opt.lowering`.

The canonical implementation lives in :mod:`generative_compiler.opt.lowering`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.lowering``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import lowering as _impl
from ..opt.lowering import (
    TensorLoweringAdapter,
    plan_lowering_request,
    tensor_lowering_request,
)

__all__ = [
    "TensorLoweringAdapter",
    "plan_lowering_request",
    "tensor_lowering_request",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
