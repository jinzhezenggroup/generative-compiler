"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_workspace_budget`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_workspace_budget`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_workspace_budget``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_workspace_budget as _canonical
from ..backends.cuda.cuda_workspace_budget import *  # noqa: F403
from ..backends.cuda.cuda_workspace_budget import (
    DEFAULT_DYNAMIC_SCHEDULE,  # noqa: F401
    _min_cut_reduces_workspace,  # noqa: F401
    _normalize_bound_extents,  # noqa: F401
    _validate_budget,  # noqa: F401
)


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
