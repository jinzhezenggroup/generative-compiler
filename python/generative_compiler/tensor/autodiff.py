"""Backwards-compatibility shim for :mod:`generative_compiler.ad.autodiff`.

The canonical implementation lives in :mod:`generative_compiler.ad.autodiff`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.autodiff``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ad import autodiff as _impl
from ..ad.autodiff import (
    _JVP_RULES,  # noqa: F401
    _VJP_RULES,  # noqa: F401
    AD_PRIMITIVES,
    AD_RULE_VERSION,
    AD_RULES,
    AD_SCHEMA,
    AD_VERSION,
    BACKEND,
    DEFAULT_MAX_BYTES,
    DotTestResult,
    JVPResult,
    VJPResult,
    _jvp_node,  # noqa: F401
    _real_derivative_nodes,  # noqa: F401
    _validate_reference_context,  # noqa: F401
    _vjp_arrays,  # noqa: F401
    _vjp_node,  # noqa: F401
    capabilities,
    dot_test,
    jvp,
    vjp,
)

__all__ = [
    "AD_PRIMITIVES",
    "AD_RULES",
    "AD_RULE_VERSION",
    "AD_SCHEMA",
    "AD_VERSION",
    "BACKEND",
    "DEFAULT_MAX_BYTES",
    "DotTestResult",
    "JVPResult",
    "VJPResult",
    "capabilities",
    "dot_test",
    "jvp",
    "vjp",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
