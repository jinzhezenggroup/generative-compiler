"""Backwards-compatibility shim for :mod:`generative_compiler.backends.weighted_gram_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.weighted_gram_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.weighted_gram_emit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import weighted_gram_emit as _impl
from ..backends.weighted_gram_emit import (
    CheckedPairBindings,
    emit_checked_pair,
    emit_native_header,
    emit_occupied,
    emit_scalar_stages,
)

__all__ = [
    "CheckedPairBindings",
    "emit_checked_pair",
    "emit_native_header",
    "emit_occupied",
    "emit_scalar_stages",
]

sys.modules[__name__] = _impl
