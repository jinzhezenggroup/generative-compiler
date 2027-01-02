"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.scalar_cpp`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.scalar_cpp`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.scalar_cpp``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.cpu import scalar_cpp as _impl
from ..backends.cpu.scalar_cpp import (
    SCALAR_CPP_PRIMITIVES,
    SCALAR_CPP_WHERE_PRIMITIVES,
    _schedule_min_register,  # noqa: F401
    emit_scalar_cpp,
    emit_scalar_cpp_statement,
    emit_scalar_pointwise_kernel,
    measure_peak_live_vars,
    native_scalar_read,
)

__all__ = [
    "SCALAR_CPP_PRIMITIVES",
    "SCALAR_CPP_WHERE_PRIMITIVES",
    "emit_scalar_cpp",
    "emit_scalar_cpp_statement",
    "emit_scalar_pointwise_kernel",
    "measure_peak_live_vars",
    "native_scalar_read",
]

sys.modules[__name__] = _impl
