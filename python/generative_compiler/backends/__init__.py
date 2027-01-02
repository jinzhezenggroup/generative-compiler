"""Layer 5: Target-isolated AOT and native JIT compiler backends.

Subpackages isolate target-specific code generation and scheduling:

- :mod:`generative_compiler.backends.cpu` — Portable C++17 / OpenMP host codegen
- :mod:`generative_compiler.backends.cuda` — Dynamic CUDA / cuBLAS / WMMA codegen
- :mod:`generative_compiler.backends.wasm` — WebAssembly SIMD128 / Emscripten export
- :mod:`generative_compiler.backends.webgpu` — WebGPU WGSL compute shader codegen

Importing ``generative_compiler.backends`` is lightweight and strictly lazy:
it never imports NumPy, CUDA toolkits, or optional ML frameworks.
"""

from __future__ import annotations

import importlib
import typing

if typing.TYPE_CHECKING:
    from ..tensor.dynamic_compile import compile_dynamic_program
    from ..tensor.export import (
        AbiBridge,
        AbiBridgeOutput,
        AbiBridgeProvider,
        CompanionProgram,
        CpuCompileOptions,
        CudaCompileOptions,
        DynamicProgram,
        DynamicProgramLike,
        ExportArtifact,
        ExportTarget,
        WasmCompileOptions,
        WebGpuCompileOptions,
        export_program,
    )
    from ..tensor.native_jit import compile_and_load, load_exported_program
    from . import cpu, cuda, wasm, webgpu

_LAZY_SUBMODULES = frozenset({"cpu", "cuda", "wasm", "webgpu"})
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "AbiBridge": ("generative_compiler.tensor.export", "AbiBridge"),
    "AbiBridgeOutput": ("generative_compiler.tensor.export", "AbiBridgeOutput"),
    "AbiBridgeProvider": ("generative_compiler.tensor.export", "AbiBridgeProvider"),
    "CompanionProgram": ("generative_compiler.tensor.export", "CompanionProgram"),
    "CpuCompileOptions": ("generative_compiler.tensor.export", "CpuCompileOptions"),
    "CudaCompileOptions": ("generative_compiler.tensor.export", "CudaCompileOptions"),
    "DynamicProgram": ("generative_compiler.tensor.export", "DynamicProgram"),
    "DynamicProgramLike": ("generative_compiler.tensor.export", "DynamicProgramLike"),
    "ExportArtifact": ("generative_compiler.tensor.export", "ExportArtifact"),
    "ExportTarget": ("generative_compiler.tensor.export", "ExportTarget"),
    "WasmCompileOptions": ("generative_compiler.tensor.export", "WasmCompileOptions"),
    "WebGpuCompileOptions": (
        "generative_compiler.tensor.export",
        "WebGpuCompileOptions",
    ),
    "compile_and_load": ("generative_compiler.tensor.native_jit", "compile_and_load"),
    "compile_dynamic_program": (
        "generative_compiler.tensor.dynamic_compile",
        "compile_dynamic_program",
    ),
    "export_program": ("generative_compiler.tensor.export", "export_program"),
    "load_exported_program": (
        "generative_compiler.tensor.native_jit",
        "load_exported_program",
    ),
}


def __getattr__(name: str) -> typing.Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        mod_name, attr = target
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AbiBridge",
    "AbiBridgeOutput",
    "AbiBridgeProvider",
    "CompanionProgram",
    "CpuCompileOptions",
    "CudaCompileOptions",
    "DynamicProgram",
    "DynamicProgramLike",
    "ExportArtifact",
    "ExportTarget",
    "WasmCompileOptions",
    "WebGpuCompileOptions",
    "compile_and_load",
    "compile_dynamic_program",
    "cpu",
    "cuda",
    "export_program",
    "load_exported_program",
    "wasm",
    "webgpu",
]
