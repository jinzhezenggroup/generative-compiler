"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda._cuda_dynamic.tile_gemm_fusion`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda._cuda_dynamic.tile_gemm_fusion`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._cuda_dynamic.tile_gemm_fusion``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ...backends.cuda._cuda_dynamic import tile_gemm_fusion as _canonical
from ...backends.cuda._cuda_dynamic.tile_gemm_fusion import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
