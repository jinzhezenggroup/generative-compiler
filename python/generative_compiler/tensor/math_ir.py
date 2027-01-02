"""Backwards-compatibility shim for :mod:`generative_compiler.opt.math_ir`.

The canonical implementation lives in :mod:`generative_compiler.opt.math_ir`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.math_ir``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import math_ir as _impl
from ..opt.math_ir import (
    BOUNDARY_OPS,
    DEFAULT_MATH_BUDGET,
    ELEMENTARY_BINARY_OPS,
    ELEMENTARY_UNARY_OPS,
    MATH_IR_SCHEMA,
    POLY_ONE,
    POLY_ZERO,
    REAL_FLOAT_DTYPES,
    DomainAssumption,
    IntPoly,
    MathAdd,
    MathBudget,
    MathConst,
    MathCostEstimate,
    MathDomain,
    MathElem,
    MathExpr,
    MathMul,
    MathOpaque,
    MathOptimizationPolicy,
    MathOptimizationReport,
    MathProgram,
    MathRuleApplication,
    MathSymbol,
    Monomial,
    RatFunc,
    _BudgetTracker,  # noqa: F401
    _poly_const,  # noqa: F401
    _poly_gcd,  # noqa: F401
    _poly_scale,  # noqa: F401
    _poly_var,  # noqa: F401
    differentiate_with_math_opt,
    math_add,
    math_atan2,
    math_const,
    math_cos,
    math_div,
    math_exp,
    math_log,
    math_mul,
    math_opaque,
    math_optimization_cache_identity,
    math_pow,
    math_recip,
    math_sin,
    math_sqrt,
    math_symbol,
    math_tanh,
    optimize_math_program,
    optimize_tensor_math,
)

__all__ = [
    "BOUNDARY_OPS",
    "DEFAULT_MATH_BUDGET",
    "ELEMENTARY_BINARY_OPS",
    "ELEMENTARY_UNARY_OPS",
    "MATH_IR_SCHEMA",
    "POLY_ONE",
    "POLY_ZERO",
    "REAL_FLOAT_DTYPES",
    "DomainAssumption",
    "IntPoly",
    "MathAdd",
    "MathBudget",
    "MathConst",
    "MathCostEstimate",
    "MathDomain",
    "MathElem",
    "MathExpr",
    "MathMul",
    "MathOpaque",
    "MathOptimizationPolicy",
    "MathOptimizationReport",
    "MathProgram",
    "MathRuleApplication",
    "MathSymbol",
    "Monomial",
    "RatFunc",
    "differentiate_with_math_opt",
    "math_add",
    "math_atan2",
    "math_const",
    "math_cos",
    "math_div",
    "math_exp",
    "math_log",
    "math_mul",
    "math_opaque",
    "math_optimization_cache_identity",
    "math_pow",
    "math_recip",
    "math_sin",
    "math_sqrt",
    "math_symbol",
    "math_tanh",
    "optimize_math_program",
    "optimize_tensor_math",
]

sys.modules[__name__] = _impl
