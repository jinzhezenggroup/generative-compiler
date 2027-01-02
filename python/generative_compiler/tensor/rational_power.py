"""Backwards-compatibility shim for :mod:`generative_compiler.backends.rational_power`.

The canonical implementation lives in :mod:`generative_compiler.backends.rational_power`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.rational_power``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import rational_power as _impl
from ..backends.rational_power import (
    SUPPORTED_RATIONAL_DENOMINATORS,
    emit_rational_power_statements,
)

__all__ = [
    "SUPPORTED_RATIONAL_DENOMINATORS",
    "emit_rational_power_statements",
]

sys.modules[__name__] = _impl
