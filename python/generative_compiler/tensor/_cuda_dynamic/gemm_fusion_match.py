"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda._cuda_dynamic.gemm_fusion_match`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda._cuda_dynamic.gemm_fusion_match`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._cuda_dynamic.gemm_fusion_match``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ...backends.cuda._cuda_dynamic import gemm_fusion_match as _canonical
from ...backends.cuda._cuda_dynamic.gemm_fusion_match import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
