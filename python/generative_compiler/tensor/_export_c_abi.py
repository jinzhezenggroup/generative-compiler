"""Backwards-compatibility shim for :mod:`generative_compiler.backends._export_c_abi`.

The canonical implementation lives in :mod:`generative_compiler.backends._export_c_abi`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._export_c_abi``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import _export_c_abi as _impl
from ..backends._export_c_abi import (
    build_linker_version_script,
    build_payload_incbin_asm,
    emit_cpu_model_abi_extras,
    emit_cuda_model_abi_shim,
    emit_universal_model_dispatcher_cpp,
    escape_c_string,
    generic_model_exported_symbols,
)

__all__ = [
    "build_linker_version_script",
    "build_payload_incbin_asm",
    "emit_cpu_model_abi_extras",
    "emit_cuda_model_abi_shim",
    "emit_universal_model_dispatcher_cpp",
    "escape_c_string",
    "generic_model_exported_symbols",
]

sys.modules[__name__] = _impl
