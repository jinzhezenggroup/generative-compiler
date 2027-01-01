"""Bounded symbolic Array API frontend for TensorIR.

This package intentionally advertises the explicitly listed capability subset,
lowers every captured value to ordinary TensorIR, and exposes
:class:`ArrayApiTracer` for dynamic symbolic graph tracing with automatic
weight externalization.
"""

from __future__ import annotations

import importlib
import typing

from . import namespace
from .array import ExactScalar, SymbolicArray
from .capabilities import FRONTEND_VERSION, SUPPORTED_FUNCTIONS, capabilities
from .interop import (
    DLPACK_INTEROP_VERSION,
    DLPackDevice,
    DLPackImport,
    DLPackInteropError,
    dlpack_device,
    import_dlpack,
)
from .trace import input_array, trace

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import ArrayApiTracer


def __getattr__(name: str) -> typing.Any:
    if name == "ArrayApiTracer":
        mod = importlib.import_module("generative_compiler.mlip.array_api_trace")
        val = mod.ArrayApiTracer
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DLPACK_INTEROP_VERSION",
    "FRONTEND_VERSION",
    "SUPPORTED_FUNCTIONS",
    "ArrayApiTracer",
    "DLPackDevice",
    "DLPackImport",
    "DLPackInteropError",
    "ExactScalar",
    "SymbolicArray",
    "capabilities",
    "dlpack_device",
    "import_dlpack",
    "input_array",
    "namespace",
    "trace",
]
