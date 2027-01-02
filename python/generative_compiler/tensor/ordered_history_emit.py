"""Backwards-compatibility shim for :mod:`generative_compiler.backends.ordered_history_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.ordered_history_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.ordered_history_emit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import ordered_history_emit as _impl
from ..backends.ordered_history_emit import (
    CorrectionBindings,
    CudaFlagFailure,
    CudaVisitCounter,
    FailureEffect,
    ReturnFalseFailure,
    ReturnStatusFailure,
    emit_cholesky,
    emit_correction,
    emit_cpu_dot,
    emit_dot_loop,
)

__all__ = [
    "CorrectionBindings",
    "CudaFlagFailure",
    "CudaVisitCounter",
    "FailureEffect",
    "ReturnFalseFailure",
    "ReturnStatusFailure",
    "emit_cholesky",
    "emit_correction",
    "emit_cpu_dot",
    "emit_dot_loop",
]

sys.modules[__name__] = _impl
