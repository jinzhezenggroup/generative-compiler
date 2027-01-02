"""Backwards-compatibility shim for :mod:`generative_compiler.opt.affine_passes`.

The canonical implementation lives in :mod:`generative_compiler.opt.affine_passes`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.affine_passes``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import affine_passes as _impl
from ..opt.affine_passes import (
    AFFINE_BASELINE_POLICY,
    AFFINE_PRIMITIVES,
    AFFINE_SCHEDULE_PASSES,
    AFFINE_STANDARD_CUDA_POLICY,
    AFFINE_STANDARD_HOST_POLICY,
    AffineArenaPlan,
    AffineArenaSlot,
    AffineProgramSchedule,
    AffineSchedulePolicy,
    AffineTargetConfig,
    AoAdjointTileGroup,
    AoAdjointTileSpec,
    CooperativeReductionSpec,
    EpilogueSplitSpec,
    MatrixTileSpec,
    PanelAdjointTileGroup,
    PanelAdjointTileSpec,
    affine_address,
    affine_product,
    decompose_linear_offset,
    format_scaled_term,
    matrix_axes,
    matrix_extents,
    plan_affine_schedule,
    sum_weighted_terms,
)

__all__ = [
    "AFFINE_BASELINE_POLICY",
    "AFFINE_PRIMITIVES",
    "AFFINE_SCHEDULE_PASSES",
    "AFFINE_STANDARD_CUDA_POLICY",
    "AFFINE_STANDARD_HOST_POLICY",
    "AffineArenaPlan",
    "AffineArenaSlot",
    "AffineProgramSchedule",
    "AffineSchedulePolicy",
    "AffineTargetConfig",
    "AoAdjointTileGroup",
    "AoAdjointTileSpec",
    "CooperativeReductionSpec",
    "EpilogueSplitSpec",
    "MatrixTileSpec",
    "PanelAdjointTileGroup",
    "PanelAdjointTileSpec",
    "affine_address",
    "affine_product",
    "decompose_linear_offset",
    "format_scaled_term",
    "matrix_axes",
    "matrix_extents",
    "plan_affine_schedule",
    "sum_weighted_terms",
]

sys.modules[__name__] = _impl
