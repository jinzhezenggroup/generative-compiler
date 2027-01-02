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
    from . import cpu, cuda, wasm, webgpu
    from .export import (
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
    from .fused_loop import (
        FusedLoopArtifact,
        FusedLoopSpec,
        compile_fused_loop_bundle,
        emit_fused_loop_header,
        emit_fused_loop_source,
        fuse_loop_stages,
    )
    from .native_jit import compile_and_load, load_exported_program
    from .schedule_estimator import install_cuda_schedule_estimator

_LAZY_SUBMODULES = frozenset({"cpu", "cuda", "wasm", "webgpu"})
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "AbiBridge": ("generative_compiler.backends.export", "AbiBridge"),
    "AbiBridgeOutput": ("generative_compiler.backends.export", "AbiBridgeOutput"),
    "AbiBridgeProvider": ("generative_compiler.backends.export", "AbiBridgeProvider"),
    "CompanionProgram": ("generative_compiler.backends.export", "CompanionProgram"),
    "CpuCompileOptions": ("generative_compiler.backends.export", "CpuCompileOptions"),
    "CudaCompileOptions": (
        "generative_compiler.backends.export",
        "CudaCompileOptions",
    ),
    "DynamicProgram": ("generative_compiler.backends.export", "DynamicProgram"),
    "DynamicProgramLike": (
        "generative_compiler.backends.export",
        "DynamicProgramLike",
    ),
    "ExportArtifact": ("generative_compiler.backends.export", "ExportArtifact"),
    "ExportTarget": ("generative_compiler.backends.export", "ExportTarget"),
    "FusedLoopArtifact": (
        "generative_compiler.backends.fused_loop",
        "FusedLoopArtifact",
    ),
    "FusedLoopSpec": ("generative_compiler.backends.fused_loop", "FusedLoopSpec"),
    "WasmCompileOptions": (
        "generative_compiler.backends.export",
        "WasmCompileOptions",
    ),
    "WebGpuCompileOptions": (
        "generative_compiler.backends.export",
        "WebGpuCompileOptions",
    ),
    "compile_and_load": (
        "generative_compiler.backends.native_jit",
        "compile_and_load",
    ),
    "compile_dynamic_program": (
        "generative_compiler.tensor.dynamic_compile",
        "compile_dynamic_program",
    ),
    "compile_fused_loop_bundle": (
        "generative_compiler.backends.fused_loop",
        "compile_fused_loop_bundle",
    ),
    "emit_fused_loop_header": (
        "generative_compiler.backends.fused_loop",
        "emit_fused_loop_header",
    ),
    "emit_fused_loop_source": (
        "generative_compiler.backends.fused_loop",
        "emit_fused_loop_source",
    ),
    "export_program": ("generative_compiler.backends.export", "export_program"),
    "fuse_loop_stages": (
        "generative_compiler.backends.fused_loop",
        "fuse_loop_stages",
    ),
    "install_cuda_schedule_estimator": (
        "generative_compiler.backends.schedule_estimator",
        "install_cuda_schedule_estimator",
    ),
    "load_exported_program": (
        "generative_compiler.backends.native_jit",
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
    "FusedLoopArtifact",
    "FusedLoopSpec",
    "WasmCompileOptions",
    "WebGpuCompileOptions",
    "compile_and_load",
    "compile_dynamic_program",
    "compile_fused_loop_bundle",
    "cpu",
    "cuda",
    "emit_fused_loop_header",
    "emit_fused_loop_source",
    "export_program",
    "fuse_loop_stages",
    "install_cuda_schedule_estimator",
    "load_exported_program",
    "wasm",
    "webgpu",
]
