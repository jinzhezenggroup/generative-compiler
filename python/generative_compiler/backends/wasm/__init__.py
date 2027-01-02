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

if typing.TYPE_CHECKING:
    from ...tensor.export import WasmCompileOptions


def __getattr__(name: str) -> typing.Any:
    if name == "WasmCompileOptions":
        val = importlib.import_module(
            "generative_compiler.tensor.export"
        ).WasmCompileOptions
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CpuResidentBundle",
    "WasmCompileOptions",
    "emit_cpp_kernel",
    "emit_cpp_module",
    "emit_cpu_resident_dynamic_source",
    "pack_cpu_resident_dynamic_bundle",
]
