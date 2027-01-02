"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda._cuda_dynamic.nodelocal_opt`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda._cuda_dynamic.nodelocal_opt`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._cuda_dynamic.nodelocal_opt``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ...backends.cuda._cuda_dynamic import nodelocal_opt as _canonical
from ...backends.cuda._cuda_dynamic.nodelocal_opt import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
