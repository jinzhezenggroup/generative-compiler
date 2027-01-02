"""Backwards-compatibility shim for :mod:`generative_compiler.opt.separable_contraction`.

The canonical implementation lives in :mod:`generative_compiler.opt.separable_contraction`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.separable_contraction``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import separable_contraction as _impl
from ..opt.separable_contraction import (
    build_separable_hankel_contraction_program,
    naive_hankel_flops,
    separable_hankel_contraction_node,
    separable_hankel_flops,
)

__all__ = [
    "build_separable_hankel_contraction_program",
    "naive_hankel_flops",
    "separable_hankel_contraction_node",
    "separable_hankel_flops",
]

sys.modules[__name__] = _impl
