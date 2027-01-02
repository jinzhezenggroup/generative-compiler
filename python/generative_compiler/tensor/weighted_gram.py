"""Backwards-compatibility shim for :mod:`generative_compiler.backends.weighted_gram`.

The canonical implementation lives in :mod:`generative_compiler.backends.weighted_gram`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.weighted_gram``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import weighted_gram as _impl
from ..backends.weighted_gram import (
    Schedule,
    WeightedGram,
    canonical_regions,
    checked_scalar_programs,
    density_template_hash,
    recognize_weighted_gram,
    require_candidate,
    require_pair,
    scalar_programs,
    template_hash,
    weighted_density_template_hash,
)

__all__ = [
    "Schedule",
    "WeightedGram",
    "canonical_regions",
    "checked_scalar_programs",
    "density_template_hash",
    "recognize_weighted_gram",
    "require_candidate",
    "require_pair",
    "scalar_programs",
    "template_hash",
    "weighted_density_template_hash",
]

sys.modules[__name__] = _impl
