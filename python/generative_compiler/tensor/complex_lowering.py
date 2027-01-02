"""Backwards-compatibility shim for :mod:`generative_compiler.ir.complex_lowering`.

The canonical implementation lives in :mod:`generative_compiler.ir.complex_lowering`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.complex_lowering``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..ir import complex_lowering as _impl
from ..ir.complex_lowering import (
    MAX_COMPLEX_EINSUM_OPERANDS,
    combine_complex_outputs,
    lower_complex_to_real,
    split_complex_feeds,
)

__all__ = [
    "MAX_COMPLEX_EINSUM_OPERANDS",
    "combine_complex_outputs",
    "lower_complex_to_real",
    "split_complex_feeds",
]

sys.modules[__name__] = _impl
