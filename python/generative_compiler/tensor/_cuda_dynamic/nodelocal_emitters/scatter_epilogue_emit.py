"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda._cuda_dynamic.nodelocal_emitters.scatter_epilogue_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda._cuda_dynamic.nodelocal_emitters.scatter_epilogue_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._cuda_dynamic.nodelocal_emitters.scatter_epilogue_emit``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ....backends.cuda._cuda_dynamic.nodelocal_emitters import (
    scatter_epilogue_emit as _canonical,
)
from ....backends.cuda._cuda_dynamic.nodelocal_emitters.scatter_epilogue_emit import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
