"""Backwards-compatibility shim for :mod:`generative_compiler.opt.contraction_egraph`.

The canonical implementation lives in :mod:`generative_compiler.opt.contraction_egraph`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.contraction_egraph``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends.schedule_estimator import install_cuda_schedule_estimator
from ..opt import contraction_egraph as _impl
from ..opt.contraction_egraph import (
    CONTRACTION_EGRAPH_SCHEMA,
    DEFAULT_CONTRACTION_SEARCH_BUDGET,
    CandidateCostBreakdown,
    CandidateRecord,
    ContractionEGraph,
    ContractionSearchBudget,
    ContractionSearchPolicy,
    ContractionSearchReport,
    ContractionSearchResult,
    EGraphStats,
    _ContractionENode,  # noqa: F401
    _EClassMeta,  # noqa: F401
    _LeafENode,  # noqa: F401
    contraction_search_cache_identity,
    enumerate_shared_contraction_dags,
    search_shared_contraction_dags,
)

__all__ = [
    "CONTRACTION_EGRAPH_SCHEMA",
    "DEFAULT_CONTRACTION_SEARCH_BUDGET",
    "CandidateCostBreakdown",
    "CandidateRecord",
    "ContractionEGraph",
    "ContractionSearchBudget",
    "ContractionSearchPolicy",
    "ContractionSearchReport",
    "ContractionSearchResult",
    "EGraphStats",
    "contraction_search_cache_identity",
    "enumerate_shared_contraction_dags",
    "search_shared_contraction_dags",
]

install_cuda_schedule_estimator()

sys.modules[__name__] = _impl
