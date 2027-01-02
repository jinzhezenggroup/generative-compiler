"""Backwards-compatibility shim for :mod:`generative_compiler.ir.conv_codegen`.

The canonical implementation lives in :mod:`generative_compiler.ir.conv_codegen`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.conv_codegen``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..ir import conv_codegen as _impl
from ..ir.conv_codegen import (
    CPU_CONV_HELPERS,
    CUDA_CONV_HELPERS,
    CUDA_CONV_IM2COL_HELPERS,
    conv_nd_numpy,
    conv_nd_output_spatial,
    conv_nd_transpose_numpy,
)

__all__ = [
    "CPU_CONV_HELPERS",
    "CUDA_CONV_HELPERS",
    "CUDA_CONV_IM2COL_HELPERS",
    "conv_nd_numpy",
    "conv_nd_output_spatial",
    "conv_nd_transpose_numpy",
]

sys.modules[__name__] = _impl
