"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.cpu_resident_dynamic_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.cpu_resident_dynamic_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cpu_resident_dynamic_emit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..backends.cpu import cpu_resident_dynamic_emit as _impl
from ..backends.cpu.cpu_resident_dynamic_emit import (
    SymDim,  # noqa: F401
    _coalesce_sym_transpose,  # noqa: F401
    _pack_static_arena,  # noqa: F401
    _uniform_constant_value,  # noqa: F401
    emit_cpu_resident_dynamic_source,
    pack_cpu_resident_dynamic_bundle,
    propagate_symbolic_shapes,  # noqa: F401
)

__all__ = [
    "emit_cpu_resident_dynamic_source",
    "pack_cpu_resident_dynamic_bundle",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
