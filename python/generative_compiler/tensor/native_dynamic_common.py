"""Backwards-compatibility shim for :mod:`generative_compiler.backends.native_dynamic_common`.

The canonical implementation lives in :mod:`generative_compiler.backends.native_dynamic_common`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.native_dynamic_common``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import native_dynamic_common as _impl
from ..backends.native_dynamic_common import (
    DEFAULT_INPUT_NAMES,
    MATERIALIZATION_EVALUATION_EXTENTS,
    REPRESENTATIVE,
    REPRESENTATIVE_ORBITALS,
    TRIPLES_RESPONSE_INPUTS,
    PackedDirectGemm,
    add_cross_size_arena_argument,
    arena_plan,
    canonical_d2_consumer,
    cross_size_arena_candidate,
    cross_size_arena_selected,
    default_input_access,
    device_size_expr,
    dim_expr,
    emit_contraction_query,
    emit_independent_admission,
    emit_required_function,
    emit_work_query,
    execution_nodes,
    flat_coords,
    flat_index,
    fraction_literal,
    label_dims,
    occupied_pair_declaration,
    packed_batched_matrix_gemm,
    packed_direct_gemm,
    packed_matrix_gemm,
    prepare_production,
    prepare_program_indices,
    reassociated_independent,
    resolve_output_fields,
    runtime_bound,
    runtime_constant,
    scaled_bilinear_cpp,
    size_expr,
    uses_occupied_pairs,
    validate_dynamic_precision_schedule,
)

__all__ = [
    "DEFAULT_INPUT_NAMES",
    "MATERIALIZATION_EVALUATION_EXTENTS",
    "REPRESENTATIVE",
    "REPRESENTATIVE_ORBITALS",
    "TRIPLES_RESPONSE_INPUTS",
    "PackedDirectGemm",
    "add_cross_size_arena_argument",
    "arena_plan",
    "canonical_d2_consumer",
    "cross_size_arena_candidate",
    "cross_size_arena_selected",
    "default_input_access",
    "device_size_expr",
    "dim_expr",
    "emit_contraction_query",
    "emit_independent_admission",
    "emit_required_function",
    "emit_work_query",
    "execution_nodes",
    "flat_coords",
    "flat_index",
    "fraction_literal",
    "label_dims",
    "occupied_pair_declaration",
    "packed_batched_matrix_gemm",
    "packed_direct_gemm",
    "packed_matrix_gemm",
    "prepare_production",
    "prepare_program_indices",
    "reassociated_independent",
    "resolve_output_fields",
    "runtime_bound",
    "runtime_constant",
    "scaled_bilinear_cpp",
    "size_expr",
    "uses_occupied_pairs",
    "validate_dynamic_precision_schedule",
]

sys.modules[__name__] = _impl
