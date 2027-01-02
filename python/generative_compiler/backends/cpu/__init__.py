"""CPU C++17 / OpenMP ahead-of-time and dynamic resident compiler backend.

Target-isolated from CUDA: never imports ``backends.cuda`` or CUDA emitters.
"""

from __future__ import annotations

from ...low_ir.emit_cpp import emit_cpp_kernel, emit_cpp_module
from ...tensor.cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from ...tensor.cpu_resident_emit import CpuResidentBundle
from ...tensor.export import CpuCompileOptions

__all__ = [
    "CpuCompileOptions",
    "CpuResidentBundle",
    "emit_cpp_kernel",
    "emit_cpp_module",
    "emit_cpu_resident_dynamic_source",
    "pack_cpu_resident_dynamic_bundle",
]
