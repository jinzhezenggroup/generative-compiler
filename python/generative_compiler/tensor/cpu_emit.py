"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.cpu_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.cpu_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cpu_emit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.cpu import cpu_emit as _impl
from ..backends.cpu.cpu_emit import (
    emit_cpu,
)

__all__ = [
    "emit_cpu",
]

sys.modules[__name__] = _impl
