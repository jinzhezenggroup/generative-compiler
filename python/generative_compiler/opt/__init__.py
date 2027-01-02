"""Layer 3: High-level TensorIR optimization, complexity, precision, and fusion passes.

Provides the canonical top-level entry point for target-independent graph
rewrites, algebraic simplification, static weight folding, contraction
reassociation, precision lowering, materialization planning, and rule catalog
introspection.

Depends strictly on Layers 0–2 (``common``, ``ir``, ``ad``) and remains
NumPy-free and backend-independent on import.
"""

from __future__ import annotations

from ..tensor.complexity import (
    ComplexityEntry,
    ComplexityMonomial,
    ComplexityReport,
    NodeComplexity,
    analyze_complexity,
    node_complexity,
    reassociate_einsums,
)
from ..tensor.materialization import (
    MaterializationDecision,
    MaterializationFootprint,
    MaterializationPlan,
    materialization_footprint,
    plan_materializations,
)
from ..tensor.optimize import (
    canonicalize_rational_powers,
    fold_static_weight_subgraphs,
    optimize,
    prepare_for_backend,
    prune_ad_zero_branches,
    rewrite,
)
from ..tensor.precision import (
    PrecisionSchedule,
    ValuePrecision,
    check_homogeneous_strict_precision,
    conservative_precision_variants,
    derivative_precision_provenance,
    describe_precision,
    lower_precision,
    precision_execution_contracts,
    remap_precision_execution,
)

__all__ = [
    "ComplexityEntry",
    "ComplexityMonomial",
    "ComplexityReport",
    "MaterializationDecision",
    "MaterializationFootprint",
    "MaterializationPlan",
    "NodeComplexity",
    "PrecisionSchedule",
    "ValuePrecision",
    "analyze_complexity",
    "canonicalize_rational_powers",
    "check_homogeneous_strict_precision",
    "conservative_precision_variants",
    "derivative_precision_provenance",
    "describe_precision",
    "fold_static_weight_subgraphs",
    "lower_precision",
    "materialization_footprint",
    "node_complexity",
    "optimize",
    "plan_materializations",
    "precision_execution_contracts",
    "prepare_for_backend",
    "prune_ad_zero_branches",
    "reassociate_einsums",
    "remap_precision_execution",
    "rewrite",
]
