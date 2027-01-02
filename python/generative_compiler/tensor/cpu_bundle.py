"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.cpu_bundle`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.cpu_bundle`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cpu_bundle``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.cpu import cpu_bundle as _impl
from ..backends.cpu.cpu_bundle import (
    NativeTensorProgramBundle,
)

__all__ = [
    "NativeTensorProgramBundle",
]

sys.modules[__name__] = _impl
