"""Backwards-compatibility shim for :mod:`generative_compiler.ad.implicit_ad`.

The canonical implementation lives in :mod:`generative_compiler.ad.implicit_ad`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.implicit_ad``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ad import implicit_ad as _impl
from ..ad.implicit_ad import (
    CoupledImplicitSpec,
    ImplicitFirstOrderPlan,
    ImplicitSecondOrderPlan,
    compile_implicit_first_order,
    compile_implicit_second_order,
    evaluate_implicit_first_order,
    evaluate_implicit_second_order,
    synthesize_lagrangian,
)

__all__ = [
    "CoupledImplicitSpec",
    "ImplicitFirstOrderPlan",
    "ImplicitSecondOrderPlan",
    "compile_implicit_first_order",
    "compile_implicit_second_order",
    "evaluate_implicit_first_order",
    "evaluate_implicit_second_order",
    "synthesize_lagrangian",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
