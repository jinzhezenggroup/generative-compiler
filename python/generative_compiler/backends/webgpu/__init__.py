"""WebGPU WGSL dynamic compute shader ahead-of-time compiler backend.

Target-isolated from CUDA: never imports ``backends.cuda`` or CUDA emitters.
"""

from __future__ import annotations

import importlib
import typing

from ...low_ir.emit_wgsl import emit_wgsl_kernel, emit_wgsl_module
from .webgpu_emit import (
    WebGpuDynamicBundle,
    emit_webgpu_dynamic_bundle,
    pack_webgpu_dynamic_bundle,
)

if typing.TYPE_CHECKING:
    from ...tensor.export import WebGpuCompileOptions


def __getattr__(name: str) -> typing.Any:
    if name == "WebGpuCompileOptions":
        val = importlib.import_module(
            "generative_compiler.tensor.export"
        ).WebGpuCompileOptions
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "WebGpuCompileOptions",
    "WebGpuDynamicBundle",
    "emit_webgpu_dynamic_bundle",
    "emit_wgsl_kernel",
    "emit_wgsl_module",
    "pack_webgpu_dynamic_bundle",
]
