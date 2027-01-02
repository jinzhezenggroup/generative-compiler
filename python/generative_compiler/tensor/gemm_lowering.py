"""Backwards-compatibility shim for :mod:`generative_compiler.opt.gemm_lowering`.

The canonical implementation lives in :mod:`generative_compiler.opt.gemm_lowering`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.gemm_lowering``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import gemm_lowering as _impl
from ..opt.gemm_lowering import (
    DirectGemmMatch,
    match_direct_gemm,
    match_direct_gemm_axes,
)

__all__ = [
    "DirectGemmMatch",
    "match_direct_gemm",
    "match_direct_gemm_axes",
]

sys.modules[__name__] = _impl
