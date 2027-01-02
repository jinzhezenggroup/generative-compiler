"""Backwards-compatibility shim for :mod:`generative_compiler.opt.woodbury`.

The canonical implementation lives in :mod:`generative_compiler.opt.woodbury`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.woodbury``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import woodbury as _impl
from ..opt.woodbury import (
    WoodburyProjectedSolver,
    build_woodbury_apply_program,
    build_woodbury_factor_program,
    build_woodbury_solve_program,
    factor_woodbury_operator,
)

__all__ = [
    "WoodburyProjectedSolver",
    "build_woodbury_apply_program",
    "build_woodbury_factor_program",
    "build_woodbury_solve_program",
    "factor_woodbury_operator",
]

sys.modules[__name__] = _impl
