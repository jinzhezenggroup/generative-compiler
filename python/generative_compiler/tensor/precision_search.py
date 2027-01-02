"""Backwards-compatibility shim for :mod:`generative_compiler.opt.precision_search`.

The canonical implementation lives in :mod:`generative_compiler.opt.precision_search`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.precision_search``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import precision_search as _impl
from ..opt.precision_search import (
    EMPIRICAL_VALIDATION_DISCLAIMER,
    EMPIRICAL_VALIDATION_KIND,
    PRECISION_CACHE_SCHEMA,
    PRECISION_SEARCH_SCHEMA,
    BackendPrecisionDecision,
    DerivativeEndpoint,
    DerivativeKind,
    DerivedObservable,
    ObservableErrorSummary,
    ObservableNorm,
    ObservableNormalization,
    ObservableTolerance,
    PrecisionErrorBudget,
    PrecisionQualificationCache,
    PrecisionRegion,
    PrecisionSearchResult,
    RegionFormat,
    RegionKind,
    RegionPrecisionTier,
    RejectedCandidate,
    _CandidateFailure,  # noqa: F401
    _evaluate_observable_error,  # noqa: F401
    _lower_candidate_program,  # noqa: F401
    _round_bf16,  # noqa: F401
    compute_qualification_cache_key,
    compute_weight_digest,
    partition_precision_regions,
    search_per_region_precision,
)

__all__ = [
    "EMPIRICAL_VALIDATION_DISCLAIMER",
    "EMPIRICAL_VALIDATION_KIND",
    "PRECISION_CACHE_SCHEMA",
    "PRECISION_SEARCH_SCHEMA",
    "BackendPrecisionDecision",
    "DerivativeEndpoint",
    "DerivativeKind",
    "DerivedObservable",
    "ObservableErrorSummary",
    "ObservableNorm",
    "ObservableNormalization",
    "ObservableTolerance",
    "PrecisionErrorBudget",
    "PrecisionQualificationCache",
    "PrecisionRegion",
    "PrecisionSearchResult",
    "RegionFormat",
    "RegionKind",
    "RegionPrecisionTier",
    "RejectedCandidate",
    "compute_qualification_cache_key",
    "compute_weight_digest",
    "partition_precision_regions",
    "search_per_region_precision",
]

sys.modules[__name__] = _impl
