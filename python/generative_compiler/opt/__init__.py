"""Layer 3: High-level TensorIR optimization, complexity, precision, and fusion passes.

Provides the canonical top-level entry point for target-independent graph
rewrites, algebraic simplification, static weight folding, contraction
reassociation, precision lowering, materialization planning, and rule catalog
introspection.

Depends strictly on Layers 0–2 (``common``, ``ir``, ``ad``) and remains
NumPy-free and backend-independent on import.
"""

from __future__ import annotations

import importlib
import typing

from .affine_passes import (
    AFFINE_BASELINE_POLICY,
    AFFINE_SCHEDULE_PASSES,
    AFFINE_STANDARD_CUDA_POLICY,
    AFFINE_STANDARD_HOST_POLICY,
    AffineProgramSchedule,
    AffineSchedulePolicy,
    plan_affine_schedule,
)
from .batch_schedule import (
    BATCH_SCHEDULE_SCHEMA,
    BatchScheduleIR,
    RaggedStepSchedule,
    analyze_batch_schedule,
)
from .complexity import (
    ComplexityEntry,
    ComplexityMonomial,
    ComplexityReport,
    NodeComplexity,
    analyze_complexity,
    node_complexity,
    reassociate_einsums,
)
from .contraction_egraph import (
    CONTRACTION_EGRAPH_SCHEMA,
    ContractionEGraph,
    ContractionSearchBudget,
    ContractionSearchPolicy,
    ContractionSearchReport,
    ContractionSearchResult,
    contraction_search_cache_identity,
    enumerate_shared_contraction_dags,
    register_schedule_estimator,
    search_shared_contraction_dags,
)
from .gemm_lowering import DirectGemmMatch, match_direct_gemm, match_direct_gemm_axes
from .graph_macro_tile import (
    GraphMessageMacroTile,
    MacroTileRematPlan,
    ReceiverBandReduction,
    analyze_graph_message_macro_tiles,
    plan_and_apply_macro_tile_remat,
)
from .linear_map_push import (
    LinearMapPushStats,
    push_linear_maps,
)
from .materialization import (
    MaterializationDecision,
    MaterializationFootprint,
    MaterializationPlan,
    materialization_footprint,
    plan_materializations,
)
from .math_ir import (
    MATH_IR_SCHEMA,
    MathDomain,
    MathOptimizationPolicy,
    MathOptimizationReport,
    differentiate_with_math_opt,
    optimize_tensor_math,
)
from .optimize import (
    canonicalize_rational_powers,
    fold_static_weight_subgraphs,
    optimize,
    prepare_for_backend,
    prune_ad_zero_branches,
    rewrite,
)
from .precision import (
    PrecisionSchedule,
    ValuePrecision,
    check_homogeneous_strict_precision,
    conservative_precision_variants,
    derivative_precision_provenance,
    describe_precision,
    lower_precision,
    precision_execution_contracts,
    remap_precision_execution,
    validate_dynamic_precision_schedule,
)
from .region_outline import outline_csr_regions
from .static_support import (
    AffineEntry,
    StaticSupport,
    analyze_plan_static_support,
    compact_static_linear_chains,
)

if typing.TYPE_CHECKING:
    from .precision_search import (
        PrecisionErrorBudget,
        PrecisionQualificationCache,
        PrecisionRegion,
        PrecisionSearchResult,
        partition_precision_regions,
        search_per_region_precision,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PrecisionErrorBudget": (
        "generative_compiler.opt.precision_search",
        "PrecisionErrorBudget",
    ),
    "PrecisionQualificationCache": (
        "generative_compiler.opt.precision_search",
        "PrecisionQualificationCache",
    ),
    "PrecisionRegion": (
        "generative_compiler.opt.precision_search",
        "PrecisionRegion",
    ),
    "PrecisionSearchResult": (
        "generative_compiler.opt.precision_search",
        "PrecisionSearchResult",
    ),
    "partition_precision_regions": (
        "generative_compiler.opt.precision_search",
        "partition_precision_regions",
    ),
    "search_per_region_precision": (
        "generative_compiler.opt.precision_search",
        "search_per_region_precision",
    ),
}


def __getattr__(name: str) -> typing.Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr = target
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AFFINE_BASELINE_POLICY",
    "AFFINE_SCHEDULE_PASSES",
    "AFFINE_STANDARD_CUDA_POLICY",
    "AFFINE_STANDARD_HOST_POLICY",
    "BATCH_SCHEDULE_SCHEMA",
    "CONTRACTION_EGRAPH_SCHEMA",
    "MATH_IR_SCHEMA",
    "AffineEntry",
    "AffineProgramSchedule",
    "AffineSchedulePolicy",
    "BatchScheduleIR",
    "ComplexityEntry",
    "ComplexityMonomial",
    "ComplexityReport",
    "ContractionEGraph",
    "ContractionSearchBudget",
    "ContractionSearchPolicy",
    "ContractionSearchReport",
    "ContractionSearchResult",
    "DirectGemmMatch",
    "GraphMessageMacroTile",
    "LinearMapPushStats",
    "MacroTileRematPlan",
    "MaterializationDecision",
    "MaterializationFootprint",
    "MaterializationPlan",
    "MathDomain",
    "MathOptimizationPolicy",
    "MathOptimizationReport",
    "NodeComplexity",
    "PrecisionErrorBudget",
    "PrecisionQualificationCache",
    "PrecisionRegion",
    "PrecisionSchedule",
    "PrecisionSearchResult",
    "RaggedStepSchedule",
    "ReceiverBandReduction",
    "StaticSupport",
    "ValuePrecision",
    "analyze_batch_schedule",
    "analyze_complexity",
    "analyze_graph_message_macro_tiles",
    "analyze_plan_static_support",
    "canonicalize_rational_powers",
    "check_homogeneous_strict_precision",
    "compact_static_linear_chains",
    "conservative_precision_variants",
    "contraction_search_cache_identity",
    "derivative_precision_provenance",
    "describe_precision",
    "differentiate_with_math_opt",
    "enumerate_shared_contraction_dags",
    "fold_static_weight_subgraphs",
    "lower_precision",
    "match_direct_gemm",
    "match_direct_gemm_axes",
    "materialization_footprint",
    "node_complexity",
    "optimize",
    "optimize_tensor_math",
    "outline_csr_regions",
    "partition_precision_regions",
    "plan_affine_schedule",
    "plan_and_apply_macro_tile_remat",
    "plan_materializations",
    "precision_execution_contracts",
    "prepare_for_backend",
    "prune_ad_zero_branches",
    "push_linear_maps",
    "reassociate_einsums",
    "register_schedule_estimator",
    "remap_precision_execution",
    "rewrite",
    "search_per_region_precision",
    "search_shared_contraction_dags",
    "validate_dynamic_precision_schedule",
]
