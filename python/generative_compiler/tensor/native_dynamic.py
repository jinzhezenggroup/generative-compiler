"""Backwards-compatibility shim for :mod:`generative_compiler.backends.native_dynamic`.

The canonical implementation lives in :mod:`generative_compiler.backends.native_dynamic`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.native_dynamic``
imports and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends import native_dynamic as _impl
from ..backends.native_dynamic import *  # noqa: F403


def __getattr__(name: str) -> _typing.Any:
    return getattr(_impl, name)


_sys.modules[__name__] = _impl
