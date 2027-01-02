"""WebGPU WGSL dynamic compute shader ahead-of-time compiler backend.

Target-isolated from CUDA: never imports ``backends.cuda`` or CUDA emitters.
"""

from __future__ import annotations

from ...low_ir.emit_wgsl import emit_wgsl_kernel, emit_wgsl_module
from ...tensor.export import WebGpuCompileOptions
from ...tensor.webgpu_emit import (
    WebGpuDynamicBundle,
    emit_webgpu_dynamic_bundle,
    pack_webgpu_dynamic_bundle,
)

__all__ = [
    "WebGpuCompileOptions",
    "WebGpuDynamicBundle",
    "emit_webgpu_dynamic_bundle",
    "emit_wgsl_kernel",
    "emit_wgsl_module",
    "pack_webgpu_dynamic_bundle",
]
