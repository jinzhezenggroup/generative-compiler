"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_dynamic_edge_demat_subwarp`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_dynamic_edge_demat_subwarp`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_dynamic_edge_demat_subwarp``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_dynamic_edge_demat_subwarp as _canonical
from ..backends.cuda.cuda_dynamic_edge_demat_subwarp import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
