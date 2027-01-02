"""Generative Compiler: domain-agnostic TensorIR, composable automatic
differentiation, Array API 2025.12, PyTorch FX (`torch.compile`), JAX Jaxpr,
and dynamic CUDA/CPU/WASM/WebGPU AOT compiler for scientific computing and
machine learning.

Importing this package never loads a native library or probes a GPU.
"""

from __future__ import annotations

import importlib
import typing

if typing.TYPE_CHECKING:
    from . import (
        ad,
        array_api,
        backends,
        common,
        ir,
        jax_jaxpr,
        low_ir,
        mlip,
        opt,
        pt2_export,
        rules,
        tensor,
        tf_graphdef,
        torch_fx,
    )
    from .tensor.dynamic_compile import compile_dynamic_program
    from .tensor.export import (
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
    from .tensor.native_jit import compile_and_load, load_exported_program
    from .tensor.program import Program

__version__ = "0.1.8"

_LAZY_ROOT_EXPORTS: dict[str, tuple[str, str]] = {
    "Program": ("tensor.program", "Program"),
    "DynamicProgram": ("tensor.export", "DynamicProgram"),
    "DynamicProgramLike": ("tensor.export", "DynamicProgramLike"),
    "ExportArtifact": ("tensor.export", "ExportArtifact"),
    "ExportTarget": ("tensor.export", "ExportTarget"),
    "AbiBridge": ("tensor.export", "AbiBridge"),
    "AbiBridgeOutput": ("tensor.export", "AbiBridgeOutput"),
    "AbiBridgeProvider": ("tensor.export", "AbiBridgeProvider"),
    "CompanionProgram": ("tensor.export", "CompanionProgram"),
    "CpuCompileOptions": ("tensor.export", "CpuCompileOptions"),
    "CudaCompileOptions": ("tensor.export", "CudaCompileOptions"),
    "WasmCompileOptions": ("tensor.export", "WasmCompileOptions"),
    "WebGpuCompileOptions": ("tensor.export", "WebGpuCompileOptions"),
    "compile_dynamic_program": ("tensor.dynamic_compile", "compile_dynamic_program"),
    "compile_and_load": ("tensor.native_jit", "compile_and_load"),
    "export_program": ("tensor.export", "export_program"),
    "load_exported_program": ("tensor.native_jit", "load_exported_program"),
}


def __getattr__(name: str) -> typing.Any:
    target = _LAZY_ROOT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr = target
        mod = importlib.import_module(f".{mod_rel}", __name__)
        val = getattr(mod, attr)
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
    "Program",
    "WasmCompileOptions",
    "WebGpuCompileOptions",
    "__version__",
    "ad",
    "array_api",
    "backends",
    "common",
    "compile_and_load",
    "compile_dynamic_program",
    "export_program",
    "ir",
    "jax_jaxpr",
    "load_exported_program",
    "low_ir",
    "mlip",
    "opt",
    "pt2_export",
    "rules",
    "tensor",
    "tf_graphdef",
    "torch_fx",
]
