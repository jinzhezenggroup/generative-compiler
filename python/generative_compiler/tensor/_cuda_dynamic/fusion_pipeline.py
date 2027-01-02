"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._cuda_dynamic.fusion_pipeline``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ...backends.cuda._cuda_dynamic import fusion_pipeline as _canonical
from ...backends.cuda._cuda_dynamic.fusion_pipeline import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
