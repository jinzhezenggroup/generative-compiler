"""Backwards-compatibility shim for :mod:`generative_compiler.ir.interpreter`.

The canonical implementation lives in :mod:`generative_compiler.ir.interpreter`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.interpreter``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ir import interpreter as _impl
from ..ir.interpreter import (
    Execution,
    _evaluate,  # noqa: F401
    _run,  # noqa: F401
    evaluate_nodes,
    execute,
)

__all__ = [
    "Execution",
    "evaluate_nodes",
    "execute",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
