"""Backwards-compatibility shim for :mod:`generative_compiler.opt.precision_search`.

The canonical implementation lives in :mod:`generative_compiler.opt.precision_search`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.precision_search``
imports and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..opt import precision_search as _impl
from ..opt.precision_search import *  # noqa: F403
from ..opt.precision_search import (
    _CandidateFailure,  # noqa: F401
    _evaluate_observable_error,  # noqa: F401
    _lower_candidate_program,  # noqa: F401
    _round_bf16,  # noqa: F401
)


def __getattr__(name: str) -> _typing.Any:
    return getattr(_impl, name)


_sys.modules[__name__] = _impl
