"""Backwards-compatibility shim for :mod:`generative_compiler.backends.native_jit`.

The canonical implementation lives in :mod:`generative_compiler.backends.native_jit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.native_jit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import native_jit as _impl
from ..backends.native_jit import (
    CompiledDynamicProgram,
    _cuda_extern_c_shim,  # noqa: F401
    _default_cache_dir,  # noqa: F401
    _dtype_to_numpy,  # noqa: F401
    _find_cxx_compiler,  # noqa: F401
    _find_nvcc,  # noqa: F401
    _load_cdll,  # noqa: F401
    _probe_nvcc_version,  # noqa: F401
    _resolve_nvcc_arch_flags,  # noqa: F401
    compile_and_load,
    compile_dynamic_program,  # noqa: F401
    load_exported_program,
)

__all__ = [
    "CompiledDynamicProgram",
    "compile_and_load",
    "load_exported_program",
]

sys.modules[__name__] = _impl
