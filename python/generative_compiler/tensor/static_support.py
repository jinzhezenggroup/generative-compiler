"""Backwards-compatibility shim for :mod:`generative_compiler.opt.static_support`.

The canonical implementation lives in :mod:`generative_compiler.opt.static_support`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.static_support``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import static_support as _impl
from ..opt.static_support import (
    ONE_ENTRY,
    SP_DYN,
    SP_ONE,
    SP_ZERO,
    ZERO_ENTRY,
    AffineEntry,
    SparseStaticMatrix2D,
    StaticSupport,
    T,
    _program_sym_shapes,  # noqa: F401
    _propagate_support_over_steps,  # noqa: F401
    add_affine,
    analyze_plan_static_support,
    analyze_primal_sparse_matrix_pairs,
    analyze_sparse_static_matrix_2d,
    compact_static_linear_chains,
    const_entry,
    mul_affine,
    nd_broadcast,
    nd_concat,
    nd_scatter_add_affine,
    nd_slice,
    nd_strides,
    nd_take,
    nd_transpose,
    scale_affine,
    src_entry,
)

__all__ = [
    "ONE_ENTRY",
    "SP_DYN",
    "SP_ONE",
    "SP_ZERO",
    "ZERO_ENTRY",
    "AffineEntry",
    "SparseStaticMatrix2D",
    "StaticSupport",
    "T",
    "add_affine",
    "analyze_plan_static_support",
    "analyze_primal_sparse_matrix_pairs",
    "analyze_sparse_static_matrix_2d",
    "compact_static_linear_chains",
    "const_entry",
    "mul_affine",
    "nd_broadcast",
    "nd_concat",
    "nd_scatter_add_affine",
    "nd_slice",
    "nd_strides",
    "nd_take",
    "nd_transpose",
    "scale_affine",
    "src_entry",
]

sys.modules[__name__] = _impl
