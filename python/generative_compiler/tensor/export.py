"""Backwards-compatibility shim for :mod:`generative_compiler.backends.export`.

The canonical implementation lives in :mod:`generative_compiler.backends.export`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.export``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import export as _impl
from ..backends.export import (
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
    WeightShardInfo,
    coerce_dynamic_program,
    compile_cpu_shared_library,
    compile_cuda_shared_library,
    cxx_supports_openmp,
    export_program,
    find_cxx_compiler,
    generic_model_exported_symbols,
    generic_wasm_exported_functions,
    write_weight_shards,
)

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
    "WeightShardInfo",
    "coerce_dynamic_program",
    "compile_cpu_shared_library",
    "compile_cuda_shared_library",
    "cxx_supports_openmp",
    "export_program",
    "find_cxx_compiler",
    "generic_model_exported_symbols",
    "generic_wasm_exported_functions",
    "write_weight_shards",
]

sys.modules[__name__] = _impl
