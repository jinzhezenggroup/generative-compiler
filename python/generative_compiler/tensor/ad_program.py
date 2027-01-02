"""Backwards-compatibility shim for :mod:`generative_compiler.ad.ad_program`.

The canonical implementation lives in :mod:`generative_compiler.ad.ad_program`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.ad_program``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ad import ad_program as _impl
from ..ad.ad_program import (
    ALPHABET,
    COTANGENT_PREFIX,
    DEFAULT_MAX_ELEMENTS,
    GENERATION_SCHEMA,
    GENERATION_VERSION,
    TANGENT_PREFIX,
    JVPProgram,
    VJPProgram,
    _rebuild,  # noqa: F401
    _select_names,  # noqa: F401
    hessian_program,
    linearize,
    transpose_program,
)

__all__ = [
    "ALPHABET",
    "COTANGENT_PREFIX",
    "DEFAULT_MAX_ELEMENTS",
    "GENERATION_SCHEMA",
    "GENERATION_VERSION",
    "TANGENT_PREFIX",
    "JVPProgram",
    "VJPProgram",
    "hessian_program",
    "linearize",
    "transpose_program",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
