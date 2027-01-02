"""Bounded symbolic Array API frontend for TensorIR.

This package intentionally advertises the explicitly listed capability subset,
lowers every captured value to ordinary TensorIR, and exposes
:class:`ArrayApiTracer` for dynamic symbolic graph tracing with automatic
weight externalization.
"""

from __future__ import annotations

import importlib
import typing

from . import namespace, validation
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
    from ._symbolic_int import DeferredIntGather
    from .tracer import TRACE_PATCH_LOCK, ArrayApiTracer


def __getattr__(name: str) -> typing.Any:
    if name in ("ArrayApiTracer", "TRACE_PATCH_LOCK"):
        mod = importlib.import_module("generative_compiler.array_api.tracer")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "DeferredIntGather":
        mod = importlib.import_module("generative_compiler.array_api._symbolic_int")
        val = mod.DeferredIntGather
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DLPACK_INTEROP_VERSION",
    "FRONTEND_VERSION",
    "SUPPORTED_FUNCTIONS",
    "TRACE_PATCH_LOCK",
    "ArrayApiTracer",
    "DLPackDevice",
    "DLPackImport",
    "DLPackInteropError",
    "DeferredIntGather",
    "ExactScalar",
    "SymbolicArray",
    "capabilities",
    "dlpack_device",
    "import_dlpack",
    "input_array",
    "namespace",
    "trace",
    "validation",
]
