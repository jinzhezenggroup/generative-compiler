"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_cublaslt`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_cublaslt`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_cublaslt``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_cublaslt as _canonical
from ..backends.cuda.cuda_cublaslt import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
