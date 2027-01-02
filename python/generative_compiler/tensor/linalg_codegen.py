"""Backwards-compatibility shim for :mod:`generative_compiler.backends.linalg_codegen`.

The canonical implementation lives in :mod:`generative_compiler.backends.linalg_codegen`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.linalg_codegen``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import linalg_codegen as _impl
from ..backends.linalg_codegen import (
    CPU_LINALG_HELPERS,
    CUDA_CUSOLVER_HELPERS,
    CUDA_LINALG_HELPERS,
)

__all__ = [
    "CPU_LINALG_HELPERS",
    "CUDA_CUSOLVER_HELPERS",
    "CUDA_LINALG_HELPERS",
]

sys.modules[__name__] = _impl
