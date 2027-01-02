"""CPU C++17 / OpenMP ahead-of-time and dynamic resident compiler backend.

Target-isolated from CUDA: never imports ``backends.cuda`` or CUDA emitters.
"""

from __future__ import annotations

import importlib
import typing

from ...low_ir.emit_cpp import emit_cpp_kernel, emit_cpp_module
from .cpu_resident_dynamic_emit import (
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
)
from .cpu_resident_emit import CpuResidentBundle

if typing.TYPE_CHECKING:
    from ...tensor.export import CpuCompileOptions


def __getattr__(name: str) -> typing.Any:
    if name == "CpuCompileOptions":
        val = importlib.import_module(
            "generative_compiler.tensor.export"
        ).CpuCompileOptions
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CpuCompileOptions",
    "CpuResidentBundle",
    "emit_cpp_kernel",
    "emit_cpp_module",
    "emit_cpu_resident_dynamic_source",
    "pack_cpu_resident_dynamic_bundle",
]
