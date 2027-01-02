"""Backwards-compatibility shim for :mod:`generative_compiler.backends.fft_codegen`.

The canonical implementation lives in :mod:`generative_compiler.backends.fft_codegen`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.fft_codegen``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import fft_codegen as _impl
from ..backends.fft_codegen import (
    CPU_FFT_SOURCE_HEADER,
    CUDA_CUFFT_SOURCE,
    CompiledNativeFFT,
    compile_native_fft,
)

__all__ = [
    "CPU_FFT_SOURCE_HEADER",
    "CUDA_CUFFT_SOURCE",
    "CompiledNativeFFT",
    "compile_native_fft",
]

sys.modules[__name__] = _impl
