"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.runtime_aot_cpu`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.runtime_aot_cpu`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.runtime_aot_cpu``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.cpu import runtime_aot_cpu as _impl
from ..backends.cpu.runtime_aot_cpu import (
    _emit_cpu_bundle_declarations,  # noqa: F401
    _emit_cpu_function_definition,  # noqa: F401
    _emit_cpu_fused_group,  # noqa: F401
    _emit_cpu_gemm_helper,  # noqa: F401
    _emit_cpu_node,  # noqa: F401
    _emit_cpu_program_body,  # noqa: F401
    _emit_nested_loops,  # noqa: F401
    emit_runtime_aot_cpu,
    emit_runtime_aot_cpu_split,
)

__all__ = [
    "emit_runtime_aot_cpu",
    "emit_runtime_aot_cpu_split",
]

sys.modules[__name__] = _impl
