"""Backwards-compatibility shim for :mod:`generative_compiler.ad.special_ad`.

The canonical implementation lives in :mod:`generative_compiler.ad.special_ad`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.special_ad``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ad import special_ad as _impl
from ..ad.special_ad import (
    SpecialDerivativeMatch,
    StationarityReport,
    analyze_polynomial_degrees,
    detect_variational_stationarity,
    emit_special_jvp,
    emit_special_vjp,
    hellmann_feynman_derivative,
    recognize_special_derivatives,
)

__all__ = [
    "SpecialDerivativeMatch",
    "StationarityReport",
    "analyze_polynomial_degrees",
    "detect_variational_stationarity",
    "emit_special_jvp",
    "emit_special_vjp",
    "hellmann_feynman_derivative",
    "recognize_special_derivatives",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
