"""Backwards-compatibility shim for :mod:`generative_compiler.ir.transpose_lowering`.

The canonical implementation lives in :mod:`generative_compiler.ir.transpose_lowering`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.transpose_lowering``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..ir import transpose_lowering as _impl
from ..ir.transpose_lowering import (
    D,
    coalesce_symbolic_transpose,
    coalesce_transpose,
)

__all__ = [
    "D",
    "coalesce_symbolic_transpose",
    "coalesce_transpose",
]

sys.modules[__name__] = _impl
