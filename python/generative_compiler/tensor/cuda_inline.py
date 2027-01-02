"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_inline`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_inline`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_inline``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_inline as _canonical
from ..backends.cuda.cuda_inline import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
