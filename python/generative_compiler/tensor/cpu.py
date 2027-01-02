"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.cpu`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.cpu`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cpu``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.cpu import cpu as _impl
from ..backends.cpu.cpu import (
    CPU_PRIMITIVES,
    NativeTensorProgram,
    _cpu_codegen_policy,  # noqa: F401
    _plan_arena_slots,  # noqa: F401
    describe_cpu_compilation,
    emit_cpu,
)

__all__ = [
    "CPU_PRIMITIVES",
    "NativeTensorProgram",
    "describe_cpu_compilation",
    "emit_cpu",
]

sys.modules[__name__] = _impl
