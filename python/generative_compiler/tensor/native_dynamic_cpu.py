"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.native_dynamic_cpu`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.native_dynamic_cpu`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.native_dynamic_cpu``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.cpu import native_dynamic_cpu as _impl
from ..backends.cpu.native_dynamic_cpu import (
    _classify_cpu_gemm,  # noqa: F401
    _emit_cpu_einsum_gemm,  # noqa: F401
    cpu_linalg_include_guard,
    emit_cpu_function,
    emit_cpu_node,
    emit_independent_cpu,
)

__all__ = [
    "cpu_linalg_include_guard",
    "emit_cpu_function",
    "emit_cpu_node",
    "emit_independent_cpu",
]

sys.modules[__name__] = _impl
