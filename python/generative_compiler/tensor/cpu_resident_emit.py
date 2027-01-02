"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cpu.cpu_resident_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.cpu.cpu_resident_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cpu_resident_emit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..backends.cpu import cpu_resident_emit as _impl
from ..backends.cpu.cpu_resident_emit import (
    _PREFIX_RE,  # noqa: F401
    CpuResidentBundle,
    _accumulation_dtype,  # noqa: F401
    _cast_expr,  # noqa: F401
    _collect_static_records,  # noqa: F401
    _ctype,  # noqa: F401
    _literal,  # noqa: F401
    _zero,  # noqa: F401
    emit_cpu_resident_source,
    pack_cpu_resident_bundle,
)

__all__ = [
    "CpuResidentBundle",
    "emit_cpu_resident_source",
    "pack_cpu_resident_bundle",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
