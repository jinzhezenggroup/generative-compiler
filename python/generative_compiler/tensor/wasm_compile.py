"""Backwards-compatibility shim for :mod:`generative_compiler.backends.wasm.wasm_compile`.

The canonical implementation lives in :mod:`generative_compiler.backends.wasm.wasm_compile`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.wasm_compile``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.wasm import wasm_compile as _impl
from ..backends.wasm.wasm_compile import (
    WasmProgramArtifact,
    compile_wasm_cpp,
    export_wasm_program,
    generic_wasm_exported_functions,
)

__all__ = [
    "WasmProgramArtifact",
    "compile_wasm_cpp",
    "export_wasm_program",
    "generic_wasm_exported_functions",
]

sys.modules[__name__] = _impl
