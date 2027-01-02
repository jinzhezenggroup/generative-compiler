"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_tune`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_tune`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_tune``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_tune as _canonical
from ..backends.cuda.cuda_tune import *  # noqa: F403
from ..backends.cuda.cuda_tune import (
    _compile_cost_calibration,  # noqa: F401
    _paired_seconds,  # noqa: F401
    _parity,  # noqa: F401
    _screening_plan,  # noqa: F401
    _screening_speedup,  # noqa: F401
    _timing_evidence,  # noqa: F401
)


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
