"""Backwards-compatibility shim for :mod:`generative_compiler.opt.packed_symmetric`.

The canonical implementation lives in :mod:`generative_compiler.opt.packed_symmetric`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.packed_symmetric``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import packed_symmetric as _impl
from ..opt.packed_symmetric import (
    PackedSymmetricSpec,
    build_pack_symmetric_program,
    build_packed_symmetric_contraction_program,
    build_unpack_symmetric_program,
    emit_packed_symmetric_cuda_helpers,
    lower_triangle_gather_tables,
    lower_triangle_pair_index,
    pack_symmetric_node,
    packed_symmetric_bytes,
    packed_symmetric_size,
    unpack_symmetric_node,
)

__all__ = [
    "PackedSymmetricSpec",
    "build_pack_symmetric_program",
    "build_packed_symmetric_contraction_program",
    "build_unpack_symmetric_program",
    "emit_packed_symmetric_cuda_helpers",
    "lower_triangle_gather_tables",
    "lower_triangle_pair_index",
    "pack_symmetric_node",
    "packed_symmetric_bytes",
    "packed_symmetric_size",
    "unpack_symmetric_node",
]

sys.modules[__name__] = _impl
