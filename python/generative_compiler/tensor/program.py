"""Backwards-compatibility shim for :mod:`generative_compiler.ir.program`.

The canonical implementation lives in :mod:`generative_compiler.ir.program`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.program``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ir import program as _impl
from ..ir.program import (
    CONVENTIONS,
    PRIMITIVE_VERSION,
    SCHEMA,
    VERSION,
    Program,
    _hash,  # noqa: F401
    _topological,  # noqa: F401
    hash_node,
    node_hashes,
    rebuild_program,
)

__all__ = [
    "CONVENTIONS",
    "PRIMITIVE_VERSION",
    "SCHEMA",
    "VERSION",
    "Program",
    "hash_node",
    "node_hashes",
    "rebuild_program",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
