"""WebAssembly (WASM32 / SIMD128 / Emscripten) ahead-of-time compiler backend.

Target-isolated from CUDA: never imports ``backends.cuda`` or CUDA emitters.
"""

from __future__ import annotations

import importlib
import typing

from ...low_ir.emit_cpp import emit_cpp_kernel, emit_cpp_module
from ..cpu.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from ..cpu.cpu_resident_emit import CpuResidentBundle
from .wasm_compile import (
    WasmProgramArtifact,
    compile_wasm_cpp,
    export_wasm_program,
    generic_wasm_exported_functions,
)

if typing.TYPE_CHECKING:
    from ..export import WasmCompileOptions


def __getattr__(name: str) -> typing.Any:
    if name == "WasmCompileOptions":
        val = importlib.import_module(
            "generative_compiler.backends.export"
        ).WasmCompileOptions
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CpuResidentBundle",
    "WasmCompileOptions",
    "WasmProgramArtifact",
    "compile_wasm_cpp",
    "emit_cpp_kernel",
    "emit_cpp_module",
    "emit_cpu_resident_dynamic_source",
    "export_wasm_program",
    "generic_wasm_exported_functions",
    "pack_cpu_resident_dynamic_bundle",
]
