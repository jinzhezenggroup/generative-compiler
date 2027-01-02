"""Backwards-compatibility shim for :mod:`generative_compiler.ir.domain_ir`.

The canonical implementation lives in :mod:`generative_compiler.ir.domain_ir`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.domain_ir``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ir import domain_ir as _impl
from ..ir.domain_ir import (
    BlockSparseSpec,
    RaggedAxisSpec,
    block_sparse_from_ao_grid_layout,
    block_sparse_from_screened_pairs,
    csr_offsets_from_sorted_groups,
    ragged_axis_from_segment_sizes,
)

__all__ = [
    "BlockSparseSpec",
    "RaggedAxisSpec",
    "block_sparse_from_ao_grid_layout",
    "block_sparse_from_screened_pairs",
    "csr_offsets_from_sorted_groups",
    "ragged_axis_from_segment_sizes",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
