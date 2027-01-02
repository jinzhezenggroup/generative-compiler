"""Backwards-compatibility shim for :mod:`generative_compiler.ir.prng`.

The canonical implementation lives in :mod:`generative_compiler.ir.prng`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.prng``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..ir import prng as _impl
from ..ir.prng import (
    CPU_PRNG_HELPERS,
    CUDA_PRNG_HELPERS,
    philox4x32_10_u32,
    philox_normal,
    philox_uniform,
)

__all__ = [
    "CPU_PRNG_HELPERS",
    "CUDA_PRNG_HELPERS",
    "philox4x32_10_u32",
    "philox_normal",
    "philox_uniform",
]

sys.modules[__name__] = _impl
