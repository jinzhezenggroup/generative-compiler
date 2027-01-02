"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda._cuda_dynamic.receiver_moment_csr`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda._cuda_dynamic.receiver_moment_csr`.
This module remains on disk to preserve legacy ``generative_compiler.tensor._cuda_dynamic.receiver_moment_csr``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ...backends.cuda._cuda_dynamic import receiver_moment_csr as _canonical
from ...backends.cuda._cuda_dynamic.receiver_moment_csr import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
