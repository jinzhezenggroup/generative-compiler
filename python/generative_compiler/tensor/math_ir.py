"""Opt-in domain-aware mathematical expression IR and rational optimization layer.

This module provides :class:`MathExpr` / :class:`MathProgram` for pure scalar
and elementwise real regions, supporting both direct construction and lossless
extraction from / lowering back to TensorIR :class:`~generative_compiler.tensor.program.Program`.

Design principles:

1. **Strict floating-point preservation by default**: real-algebra rewrites
   (combining fractions, canceling common factors, lifting shared reciprocals)
   are opt-in via :class:`MathOptimizationPolicy` with
   ``enabled=True, allow_real_algebra=True``.
2. **Explicit caller-supplied domain assumptions**: no implicit positivity or
   nonzero assumptions are invented. Every denominator polynomial and every
   cancelled factor must be provably nonzero under the caller's
   :class:`MathDomain` before a rewrite is admitted.
3. **Zero heavy runtime dependencies**: exact multivariate polynomial GCD
   (Primitive PRS over ``Z[x_1, ..., x_k]``) and multivariate square-free
   factorization (Musser's algorithm) are implemented in pure Python using
   exact integer and :class:`fractions.Fraction` arithmetic. Neither SymPy nor
   NumPy is imported.
4. **Boundary preservation**: ``where``, ``stop_gradient``, comparisons,
   reductions, contractions, casts, and non-elementwise ops are wrapped as
   opaque boundary atoms (:class:`MathOpaque`) and are never crossed or dropped.
5. **Bounded compile work, scale safety, provenance, and cache identity**:
   explicit polynomial degree/term/node/step budgets guarantee clean fallback
   to the original graph; lowering avoids unnecessary intermediate overflow or
   underflow of high denominator powers; and policy + domain digests participate
   in compiler cache identities.
"""

from __future__ import annotations

import math
import time
import typing
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cmp_to_key
from types import MappingProxyType

from generative_compiler.common.provenance import canonical_hash

from .ir import (
    Node,
    add,
    atan2,
    broadcast,
    constant,
    cos,
    divide,
    exp,
    expm1,
    input_tensor,
    log,
    log1p,
    multiply,
    power,
    sin,
    sqrt,
    tanh,
    uniform_constant_raw,
)
from .program import Program
from .types import Index, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

MATH_IR_SCHEMA = "generativeqc.tensor.math-optimization.v1"

ELEMENTARY_UNARY_OPS = frozenset(
    {"exp", "expm1", "log", "log1p", "sqrt", "sin", "cos", "tanh"}
)
ELEMENTARY_BINARY_OPS = frozenset({"atan2"})
REAL_FLOAT_DTYPES = frozenset({"float32", "float64"})

# Ops that are hard optimization boundaries and must never be crossed or dropped.
BOUNDARY_OPS = frozenset({"where", "stop_gradient"})


# ---------------------------------------------------------------------------
# Exact rational helper
# ---------------------------------------------------------------------------


def _exact_fraction(value: typing.Any, *, label: str = "value") -> Fraction:
    """Convert an exact int, Fraction, or rational string to :class:`Fraction`."""
    if isinstance(value, Fraction):
        return value
    if type(value) is int:
        return Fraction(value)
    if type(value) is str:
        return Fraction(value)
    raise TypeError(
        f"{label} must be an int, Fraction, or rational string (never an approximate float)"
    )


def _fraction_payload(value: Fraction | None) -> list[int] | None:
    if value is None:
        return None
    return [value.numerator, value.denominator]


# ---------------------------------------------------------------------------
# Explicit domain assumptions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainAssumption:
    """Explicit mathematical domain assumption for one named real symbol/input.

    Attributes:
        name: Symbol or TensorIR input name.
        positive: Strict positivity ``x > 0``.
        nonnegative: Nonnegativity ``x >= 0``.
        nonzero: Nonzero guarantee ``x != 0``.
        finite: Finite real guarantee ``|x| < inf`` (default ``True``).
        lower_bound: Optional exact rational lower bound.
        upper_bound: Optional exact rational upper bound.
        lower_strict: If ``True``, bound is ``x > lower_bound`` else ``x >= lower_bound``.
        upper_strict: If ``True``, bound is ``x < upper_bound`` else ``x <= upper_bound``.
    """

    name: str
    positive: bool = False
    nonnegative: bool = False
    nonzero: bool = False
    finite: bool = True
    lower_bound: Fraction | None = None
    upper_bound: Fraction | None = None
    lower_strict: bool = False
    upper_strict: bool = False

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("DomainAssumption.name must be a nonempty string")
        for flag in (
            "positive",
            "nonnegative",
            "nonzero",
            "finite",
            "lower_strict",
            "upper_strict",
        ):
            if type(getattr(self, flag)) is not bool:
                raise TypeError(f"DomainAssumption.{flag} must be a bool")

        lo = (
            None
            if self.lower_bound is None
            else _exact_fraction(self.lower_bound, label="lower_bound")
        )
        hi = (
            None
            if self.upper_bound is None
            else _exact_fraction(self.upper_bound, label="upper_bound")
        )
        lo_strict = self.lower_strict
        hi_strict = self.upper_strict

        pos = self.positive
        nonneg = self.nonnegative or pos
        nz = self.nonzero or pos

        if pos:
            if lo is None or lo < 0 or (lo == 0 and not lo_strict):
                lo = Fraction(0)
                lo_strict = True
        elif nonneg:
            if lo is None or lo < 0:
                lo = Fraction(0)
                lo_strict = False

        if lo is not None:
            if lo > 0 or (lo == 0 and lo_strict):
                pos = True
                nonneg = True
                nz = True
            elif lo == 0:
                nonneg = True
        if hi is not None:
            if hi < 0 or (hi == 0 and hi_strict):
                nz = True

        if lo is not None and hi is not None:
            if lo > hi or (lo == hi and (lo_strict or hi_strict)):
                raise ValueError(f"empty domain interval for {self.name!r}")
            if lo == 0 and hi == 0 and nz:
                raise ValueError(
                    f"contradictory zero/nonzero assumption for {self.name!r}"
                )

        object.__setattr__(self, "positive", pos)
        object.__setattr__(self, "nonnegative", nonneg)
        object.__setattr__(self, "nonzero", nz)
        object.__setattr__(self, "lower_bound", lo)
        object.__setattr__(self, "upper_bound", hi)
        object.__setattr__(self, "lower_strict", lo_strict)
        object.__setattr__(self, "upper_strict", hi_strict)

    @property
    def negative(self) -> bool:
        """True when the assumption provably implies ``x < 0``."""
        return self.upper_bound is not None and (
            self.upper_bound < 0 or (self.upper_bound == 0 and self.upper_strict)
        )

    @property
    def nonpositive(self) -> bool:
        """True when the assumption provably implies ``x <= 0``."""
        return self.upper_bound is not None and self.upper_bound <= 0

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "name": self.name,
            "positive": self.positive,
            "nonnegative": self.nonnegative,
            "nonzero": self.nonzero,
            "finite": self.finite,
            "lower_bound": _fraction_payload(self.lower_bound),
            "upper_bound": _fraction_payload(self.upper_bound),
            "lower_strict": self.lower_strict,
            "upper_strict": self.upper_strict,
        }


@dataclass(frozen=True)
class MathDomain:
    """Explicit collection of domain assumptions for math optimization.

    Assumptions are canonicalized and sorted by symbol name so provenance and
    cache identities are deterministic.
    """

    assumptions: tuple[DomainAssumption, ...] = ()
    positive_sums: tuple[tuple[str, ...], ...] = ()
    nonzero_sums: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        seen: dict[str, DomainAssumption] = {}
        for item in self.assumptions:
            if not isinstance(item, DomainAssumption):
                raise TypeError("MathDomain.assumptions must contain DomainAssumption")
            if item.name in seen:
                raise ValueError(f"duplicate DomainAssumption for {item.name!r}")
            seen[item.name] = item
        ordered = tuple(seen[k] for k in sorted(seen))
        object.__setattr__(self, "assumptions", ordered)

        norm_pos_sums: list[tuple[str, ...]] = []
        for group in self.positive_sums:
            names = tuple(sorted(group))
            if not names or any(type(n) is not str or not n.strip() for n in names):
                raise ValueError("positive_sums entries must be nonempty name tuples")
            if len(set(names)) != len(names):
                raise ValueError(
                    f"duplicate variable name in positive_sums group: {group!r}"
                )
            norm_pos_sums.append(names)
        object.__setattr__(self, "positive_sums", tuple(sorted(set(norm_pos_sums))))

        norm_nz_sums: list[tuple[str, ...]] = []
        for group in self.nonzero_sums:
            names = tuple(sorted(group))
            if not names or any(type(n) is not str or not n.strip() for n in names):
                raise ValueError("nonzero_sums entries must be nonempty name tuples")
            if len(set(names)) != len(names):
                raise ValueError(
                    f"duplicate variable name in nonzero_sums group: {group!r}"
                )
            norm_nz_sums.append(names)
        object.__setattr__(self, "nonzero_sums", tuple(sorted(set(norm_nz_sums))))

    @classmethod
    def positive(cls, *names: str) -> MathDomain:
        """Declare strictly positive finite real assumptions ``x > 0`` for ``names``."""
        return cls(tuple(DomainAssumption(name, positive=True) for name in names))

    @classmethod
    def nonnegative(
        cls,
        *names: str,
        positive_sums: Sequence[Sequence[str]] = (),
    ) -> MathDomain:
        """Declare nonnegative finite real assumptions ``x >= 0`` for ``names``."""
        return cls(
            tuple(DomainAssumption(name, nonnegative=True) for name in names),
            positive_sums=tuple(tuple(g) for g in positive_sums),
        )

    @classmethod
    def nonzero(cls, *names: str) -> MathDomain:
        """Declare nonzero finite real assumptions ``x != 0`` for ``names``."""
        return cls(tuple(DomainAssumption(name, nonzero=True) for name in names))

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, str | DomainAssumption],
        *,
        positive_sums: Sequence[Sequence[str]] = (),
        nonzero_sums: Sequence[Sequence[str]] = (),
    ) -> MathDomain:
        """Build a :class:`MathDomain` from ``{name: kind_or_assumption}``."""
        items: list[DomainAssumption] = []
        for name, spec in mapping.items():
            if isinstance(spec, DomainAssumption):
                if spec.name != name:
                    raise ValueError(
                        f"DomainAssumption name {spec.name!r} does not match key {name!r}"
                    )
                items.append(spec)
            elif spec == "positive":
                items.append(DomainAssumption(name, positive=True))
            elif spec == "nonnegative":
                items.append(DomainAssumption(name, nonnegative=True))
            elif spec == "nonzero":
                items.append(DomainAssumption(name, nonzero=True))
            elif spec == "finite":
                items.append(DomainAssumption(name, finite=True))
            elif spec == "unbounded":
                items.append(DomainAssumption(name, finite=False))
            else:
                raise ValueError(f"unsupported domain shorthand: {spec!r}")
        return cls(
            tuple(items),
            positive_sums=tuple(tuple(g) for g in positive_sums),
            nonzero_sums=tuple(tuple(g) for g in nonzero_sums),
        )

    def assumption_for(self, name: str) -> DomainAssumption | None:
        for item in self.assumptions:
            if item.name == name:
                return item
        return None

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "assumptions": [item.to_payload() for item in self.assumptions],
            "positive_sums": [list(group) for group in self.positive_sums],
            "nonzero_sums": [list(group) for group in self.nonzero_sums],
        }

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_payload())


# ---------------------------------------------------------------------------
# Policy, compile-work budget, and provenance report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MathBudget:
    """Explicit compile-work limits for bounded math optimization."""

    max_region_nodes: int = 256
    max_poly_degree: int = 12
    max_poly_terms: int = 128
    max_rewrite_steps: int = 4096
    max_denominator_factors: int = 16
    max_coeff_bits: int = 512

    def __post_init__(self) -> None:
        for field_name in (
            "max_region_nodes",
            "max_poly_degree",
            "max_poly_terms",
            "max_rewrite_steps",
            "max_denominator_factors",
            "max_coeff_bits",
        ):
            val = getattr(self, field_name)
            if type(val) is not int or val < 1:
                raise ValueError(f"MathBudget.{field_name} must be a positive int")

    def to_payload(self) -> dict[str, int]:
        return {
            "max_region_nodes": self.max_region_nodes,
            "max_poly_degree": self.max_poly_degree,
            "max_poly_terms": self.max_poly_terms,
            "max_rewrite_steps": self.max_rewrite_steps,
            "max_denominator_factors": self.max_denominator_factors,
            "max_coeff_bits": self.max_coeff_bits,
        }


DEFAULT_MATH_BUDGET = MathBudget()


@dataclass(frozen=True)
class MathOptimizationPolicy:
    """Opt-in policy controlling domain-aware math optimization before/after AD.

    The default configuration keeps strict floating-point semantics untouched:
    ``enabled=False, pre_ad=False, post_ad=False, allow_real_algebra=False``.
    """

    enabled: bool = False
    pre_ad: bool = False
    post_ad: bool = False
    allow_real_algebra: bool = False
    share_reciprocals: bool = True
    scale_safe_powers: bool = True
    assume_reciprocal_safe: bool = False
    budget: MathBudget = DEFAULT_MATH_BUDGET

    def __post_init__(self) -> None:
        for flag in (
            "enabled",
            "pre_ad",
            "post_ad",
            "allow_real_algebra",
            "share_reciprocals",
            "scale_safe_powers",
            "assume_reciprocal_safe",
        ):
            if type(getattr(self, flag)) is not bool:
                raise TypeError(f"MathOptimizationPolicy.{flag} must be a bool")
        if not isinstance(self.budget, MathBudget):
            raise TypeError("MathOptimizationPolicy.budget must be a MathBudget")

    @classmethod
    def disabled(cls) -> MathOptimizationPolicy:
        """Default strict-FP policy with all math rewrites disabled."""
        return cls()

    @classmethod
    def pre_ad_only(
        cls,
        *,
        budget: MathBudget = DEFAULT_MATH_BUDGET,
        share_reciprocals: bool = True,
        scale_safe_powers: bool = True,
        assume_reciprocal_safe: bool = False,
    ) -> MathOptimizationPolicy:
        """Enable real-algebra math optimization before AD only."""
        return cls(
            enabled=True,
            pre_ad=True,
            post_ad=False,
            allow_real_algebra=True,
            share_reciprocals=share_reciprocals,
            scale_safe_powers=scale_safe_powers,
            assume_reciprocal_safe=assume_reciprocal_safe,
            budget=budget,
        )

    @classmethod
    def post_ad_only(
        cls,
        *,
        budget: MathBudget = DEFAULT_MATH_BUDGET,
        share_reciprocals: bool = True,
        scale_safe_powers: bool = True,
        assume_reciprocal_safe: bool = False,
    ) -> MathOptimizationPolicy:
        """Enable real-algebra math optimization after AD only."""
        return cls(
            enabled=True,
            pre_ad=False,
            post_ad=True,
            allow_real_algebra=True,
            share_reciprocals=share_reciprocals,
            scale_safe_powers=scale_safe_powers,
            assume_reciprocal_safe=assume_reciprocal_safe,
            budget=budget,
        )

    @classmethod
    def pre_and_post_ad(
        cls,
        *,
        budget: MathBudget = DEFAULT_MATH_BUDGET,
        share_reciprocals: bool = True,
        scale_safe_powers: bool = True,
        assume_reciprocal_safe: bool = False,
    ) -> MathOptimizationPolicy:
        """Enable real-algebra math optimization both before and after AD."""
        return cls(
            enabled=True,
            pre_ad=True,
            post_ad=True,
            allow_real_algebra=True,
            share_reciprocals=share_reciprocals,
            scale_safe_powers=scale_safe_powers,
            assume_reciprocal_safe=assume_reciprocal_safe,
            budget=budget,
        )

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "enabled": self.enabled,
            "pre_ad": self.pre_ad,
            "post_ad": self.post_ad,
            "allow_real_algebra": self.allow_real_algebra,
            "share_reciprocals": self.share_reciprocals,
            "scale_safe_powers": self.scale_safe_powers,
            "assume_reciprocal_safe": self.assume_reciprocal_safe,
            "budget": self.budget.to_payload(),
        }

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_payload())


def math_optimization_cache_identity(
    policy: MathOptimizationPolicy | None,
    domain: MathDomain | None = None,
) -> str:
    """Return a deterministic SHA-256 cache key fragment for math policy + domain."""
    eff_policy = MathOptimizationPolicy.disabled() if policy is None else policy
    eff_domain = MathDomain() if domain is None else domain
    if not isinstance(eff_policy, MathOptimizationPolicy):
        raise TypeError("policy must be a MathOptimizationPolicy or None")
    if not isinstance(eff_domain, MathDomain):
        raise TypeError("domain must be a MathDomain or None")
    return canonical_hash(
        {
            "schema": MATH_IR_SCHEMA,
            "policy": eff_policy.to_payload(),
            "domain": eff_domain.to_payload(),
        }
    )


@dataclass(frozen=True)
class MathCostEstimate:
    """Deterministic structural and numerical-stability cost summary."""

    nodes: int
    ops: int
    divisions: int
    cancellation_risk: int

    def to_payload(self) -> dict[str, int]:
        return {
            "nodes": self.nodes,
            "ops": self.ops,
            "divisions": self.divisions,
            "cancellation_risk": self.cancellation_risk,
        }


@dataclass(frozen=True)
class MathRuleApplication:
    """Record of one verified math optimization rewrite."""

    rule: str
    target: str
    detail: str

    def to_payload(self) -> dict[str, str]:
        return {"rule": self.rule, "target": self.target, "detail": self.detail}


@dataclass(frozen=True)
class MathOptimizationReport:
    """Structured provenance for one math optimization pass."""

    changed: bool
    stage: str
    policy: MathOptimizationPolicy
    domain: MathDomain
    cache_identity: str
    applied_rules: tuple[MathRuleApplication, ...]
    verified_assumptions: tuple[str, ...]
    rejected_reasons: tuple[str, ...]
    fallback_reason: str | None
    cost_before: MathCostEstimate
    cost_after: MathCostEstimate
    compile_time_seconds: float

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "schema": MATH_IR_SCHEMA,
            "stage": self.stage,
            "changed": self.changed,
            "cache_identity": self.cache_identity,
            "policy": self.policy.to_payload(),
            "domain": self.domain.to_payload(),
            "applied_rules": [rule.to_payload() for rule in self.applied_rules],
            "verified_assumptions": list(self.verified_assumptions),
            "rejected_reasons": list(self.rejected_reasons),
            "fallback_reason": self.fallback_reason,
            "cost_before": self.cost_before.to_payload(),
            "cost_after": self.cost_after.to_payload(),
            "compile_time_seconds": round(self.compile_time_seconds, 9),
        }


# ---------------------------------------------------------------------------
# Opt-in MathIR Expression AST
# ---------------------------------------------------------------------------


def _coerce_math(value: MathExpr | int | Fraction | str) -> MathExpr:
    if isinstance(value, MathExpr):
        return value
    return MathConst(_exact_fraction(value, label="math operand"))


class MathExpr:
    """Base class for immutable scalar/elementwise MathIR expressions."""

    def __add__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_add(self, _coerce_math(other))

    def __radd__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_add(_coerce_math(other), self)

    def __sub__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_add(self, _coerce_math(other), coefficients=(1, -1))

    def __rsub__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_add(_coerce_math(other), self, coefficients=(1, -1))

    def __neg__(self) -> MathExpr:
        return math_add(self, coefficients=(-1,))

    def __pos__(self) -> MathExpr:
        return self

    def __mul__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_mul(self, _coerce_math(other))

    def __rmul__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_mul(_coerce_math(other), self)

    def __truediv__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_div(self, _coerce_math(other))

    def __rtruediv__(self, other: MathExpr | int | Fraction | str) -> MathExpr:
        return math_div(_coerce_math(other), self)

    def __pow__(self, exponent: int | Fraction | str) -> MathExpr:
        return math_pow(self, exponent)


@dataclass(frozen=True)
class MathConst(MathExpr):
    """Exact rational constant."""

    value: Fraction

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "value", _exact_fraction(self.value, label="MathConst.value")
        )


@dataclass(frozen=True)
class MathSymbol(MathExpr):
    """Named scalar or elementwise real symbol."""

    name: str
    spec: TensorSpec | None = None

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("MathSymbol.name must be a nonempty string")
        if self.spec is not None and not isinstance(self.spec, TensorSpec):
            raise TypeError("MathSymbol.spec must be a TensorSpec or None")


@dataclass(frozen=True)
class MathOpaque(MathExpr):
    """Opaque boundary atom wrapping ``where``, ``stop_gradient``, or non-elementwise ops."""

    key: str
    node: Node | None = None
    spec: TensorSpec | None = None
    op: str = "opaque"

    def __post_init__(self) -> None:
        if type(self.key) is not str or not self.key:
            raise ValueError("MathOpaque.key must be a nonempty string")


@dataclass(frozen=True, eq=False)
class MathAdd(MathExpr):
    """Exact rational-weighted linear combination ``sum_i coeff_i * expr_i``.

    Caches its structural hash lazily so hashing shared DAGs (e.g., repeated
    doubling chains) stays ``O(|DAG|)`` rather than exponential.
    """

    terms: tuple[tuple[Fraction, MathExpr], ...]

    def __post_init__(self) -> None:
        if not self.terms:
            raise ValueError("MathAdd requires at least one term")
        norm: list[tuple[Fraction, MathExpr]] = []
        for coeff, expr in self.terms:
            c = _exact_fraction(coeff, label="MathAdd coefficient")
            if not isinstance(expr, MathExpr):
                raise TypeError("MathAdd term expression must be a MathExpr")
            norm.append((c, expr))
        object.__setattr__(self, "terms", tuple(norm))
        object.__setattr__(self, "_cached_hash", None)

    def __hash__(self) -> int:
        cached = getattr(self, "_cached_hash", None)
        if cached is not None:
            return cached
        h = hash(("MathAdd", self.terms))
        object.__setattr__(self, "_cached_hash", h)
        return h

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not MathAdd:
            return False
        return hash(self) == hash(other) and self.terms == other.terms


@dataclass(frozen=True, eq=False)
class MathMul(MathExpr):
    """Exact rational coefficient times integer-power product ``coeff * prod_i base_i**exp_i``."""

    coeff: Fraction
    factors: tuple[tuple[MathExpr, int], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "coeff", _exact_fraction(self.coeff, label="MathMul.coeff")
        )
        norm: list[tuple[MathExpr, int]] = []
        for base, exp_val in self.factors:
            if not isinstance(base, MathExpr):
                raise TypeError("MathMul factor base must be a MathExpr")
            if type(exp_val) is not int or exp_val == 0:
                raise ValueError("MathMul factor exponent must be a nonzero int")
            norm.append((base, exp_val))
        object.__setattr__(self, "factors", tuple(norm))
        object.__setattr__(self, "_cached_hash", None)

    def __hash__(self) -> int:
        cached = getattr(self, "_cached_hash", None)
        if cached is not None:
            return cached
        h = hash(("MathMul", self.coeff, self.factors))
        object.__setattr__(self, "_cached_hash", h)
        return h

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not MathMul:
            return False
        return (
            hash(self) == hash(other)
            and self.coeff == other.coeff
            and self.factors == other.factors
        )


@dataclass(frozen=True, eq=False)
class MathElem(MathExpr):
    """Pure scalar/elementwise elementary operation (e.g., ``exp``, ``log``, ``sqrt``)."""

    op: str
    args: tuple[MathExpr, ...]
    attrs: tuple[tuple[str, typing.Any], ...] = ()

    def __post_init__(self) -> None:
        valid = ELEMENTARY_UNARY_OPS | ELEMENTARY_BINARY_OPS | {"power"}
        if self.op not in valid:
            raise ValueError(f"unsupported MathElem op: {self.op!r}")
        if any(not isinstance(arg, MathExpr) for arg in self.args):
            raise TypeError("MathElem args must be MathExpr")
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(self, "attrs", tuple(sorted(self.attrs)))
        object.__setattr__(self, "_cached_hash", None)

    def __hash__(self) -> int:
        cached = getattr(self, "_cached_hash", None)
        if cached is not None:
            return cached
        h = hash(("MathElem", self.op, self.args, self.attrs))
        object.__setattr__(self, "_cached_hash", h)
        return h

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not MathElem:
            return False
        return (
            hash(self) == hash(other)
            and self.op == other.op
            and self.attrs == other.attrs
            and self.args == other.args
        )


def math_const(value: int | Fraction | str) -> MathConst:
    """Create an exact rational :class:`MathConst`."""
    return MathConst(_exact_fraction(value, label="math_const"))


def math_symbol(name: str, spec: TensorSpec | None = None) -> MathSymbol:
    """Create a named :class:`MathSymbol`."""
    return MathSymbol(name, spec=spec)


def math_opaque(
    key: str,
    *,
    node: Node | None = None,
    spec: TensorSpec | None = None,
    op: str = "opaque",
) -> MathOpaque:
    """Create a :class:`MathOpaque` boundary atom."""
    return MathOpaque(key=key, node=node, spec=spec, op=op)


def math_add(
    *exprs: MathExpr | int | Fraction | str,
    coefficients: Sequence[int | Fraction | str] | None = None,
) -> MathAdd:
    """Create a rational-scaled sum ``sum_i coefficients[i] * exprs[i]``."""
    if not exprs:
        raise ValueError("math_add requires at least one operand")
    coeffs = (
        tuple(Fraction(1) for _ in exprs)
        if coefficients is None
        else tuple(_exact_fraction(c, label="coefficient") for c in coefficients)
    )
    if len(coeffs) != len(exprs):
        raise ValueError("math_add coefficients must match operand count")
    return MathAdd(
        tuple((c, _coerce_math(e)) for c, e in zip(coeffs, exprs, strict=True))
    )


def math_mul(*exprs: MathExpr | int | Fraction | str) -> MathMul:
    """Create a product of expressions."""
    if not exprs:
        return MathMul(Fraction(1), ())
    return MathMul(Fraction(1), tuple((_coerce_math(e), 1) for e in exprs))


def math_div(
    num: MathExpr | int | Fraction | str,
    den: MathExpr | int | Fraction | str,
) -> MathMul:
    """Create a quotient ``num / den``."""
    return MathMul(Fraction(1), ((_coerce_math(num), 1), (_coerce_math(den), -1)))


def math_recip(expr: MathExpr | int | Fraction | str) -> MathMul:
    """Create a reciprocal ``1 / expr``."""
    return MathMul(Fraction(1), ((_coerce_math(expr), -1),))


def math_pow(
    base: MathExpr | int | Fraction | str,
    exponent: int | Fraction | str,
) -> MathExpr:
    """Create an exact integer power (in :class:`MathMul`) or rational power (:class:`MathElem`)."""
    b = _coerce_math(base)
    exp_frac = _exact_fraction(exponent, label="exponent")
    if exp_frac.denominator == 1:
        exp_int = exp_frac.numerator
        if exp_int == 0:
            return MathConst(Fraction(1))
        if exp_int == 1:
            return b
        return MathMul(Fraction(1), ((b, exp_int),))
    return MathElem(
        "power", (b,), (("exponent", (exp_frac.numerator, exp_frac.denominator)),)
    )


def math_exp(x: MathExpr | int | Fraction | str) -> MathElem:
    return MathElem("exp", (_coerce_math(x),))


def math_log(x: MathExpr | int | Fraction | str) -> MathElem:
    return MathElem("log", (_coerce_math(x),))


def math_sqrt(x: MathExpr | int | Fraction | str) -> MathElem:
    return MathElem("sqrt", (_coerce_math(x),))


def math_sin(x: MathExpr | int | Fraction | str) -> MathElem:
    return MathElem("sin", (_coerce_math(x),))


def math_cos(x: MathExpr | int | Fraction | str) -> MathElem:
    return MathElem("cos", (_coerce_math(x),))


def math_tanh(x: MathExpr | int | Fraction | str) -> MathElem:
    return MathElem("tanh", (_coerce_math(x),))


def math_atan2(
    y: MathExpr | int | Fraction | str,
    x: MathExpr | int | Fraction | str,
) -> MathElem:
    return MathElem("atan2", (_coerce_math(y), _coerce_math(x)))


def _infer_expr_spec(
    expr: MathExpr,
    spec_map: Mapping[str, TensorSpec],
) -> tuple[tuple[Index, ...], str] | None:
    """Infer ``(indices, dtype)`` from the first typed symbol or opaque node in ``expr``."""
    visited: set[int] = set()
    stack: list[MathExpr] = [expr]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in visited:
            continue
        visited.add(cid)
        if isinstance(cur, MathSymbol):
            sp = spec_map.get(cur.name) or cur.spec
            if sp is not None:
                return sp.indices, sp.dtype
        elif isinstance(cur, MathOpaque):
            sp = cur.spec or (cur.node.spec if cur.node is not None else None)
            if sp is not None:
                return sp.indices, sp.dtype
        elif isinstance(cur, MathAdd):
            stack.extend(sub for _, sub in cur.terms)
        elif isinstance(cur, MathMul):
            stack.extend(base for base, _ in cur.factors)
        elif isinstance(cur, MathElem):
            stack.extend(cur.args)
    return None


@dataclass(frozen=True, init=False)
class MathProgram:
    """Named outputs in MathIR together with explicit domain assumptions."""

    outputs: Mapping[str, MathExpr]
    domain: MathDomain
    output_specs: Mapping[str, TensorSpec]

    def __init__(
        self,
        outputs: Mapping[str, MathExpr],
        domain: MathDomain | None = None,
        *,
        output_specs: Mapping[str, TensorSpec] | None = None,
    ) -> None:
        if not isinstance(outputs, Mapping) or not outputs:
            raise ValueError("MathProgram requires nonempty named outputs")
        if any(not isinstance(k, str) or not k.isidentifier() for k in outputs):
            raise ValueError("MathProgram output names must be valid identifiers")
        if any(not isinstance(v, MathExpr) for v in outputs.values()):
            raise TypeError("MathProgram outputs must be MathExpr instances")
        dom = MathDomain() if domain is None else domain
        if not isinstance(dom, MathDomain):
            raise TypeError("MathProgram.domain must be a MathDomain")
        out_specs: dict[str, TensorSpec] = {}
        if output_specs is not None:
            for k, sp in output_specs.items():
                if k not in outputs:
                    raise ValueError(f"output_specs contains unknown output {k!r}")
                if not isinstance(sp, TensorSpec):
                    raise TypeError("output_specs values must be TensorSpec")
                out_specs[k] = sp
        object.__setattr__(
            self, "outputs", MappingProxyType(dict(sorted(outputs.items())))
        )
        object.__setattr__(self, "domain", dom)
        object.__setattr__(
            self, "output_specs", MappingProxyType(dict(sorted(out_specs.items())))
        )

    @classmethod
    def from_tensor_program(
        cls,
        program: Program,
        *,
        domain: MathDomain | None = None,
    ) -> MathProgram:
        """Extract a :class:`MathProgram` from a TensorIR :class:`Program`."""
        if not isinstance(program, Program):
            raise TypeError("from_tensor_program requires a TensorIR Program")
        extracted, _ = _extract_program_to_math(program, domain=domain)
        out_specs = {name: node.spec for name, node in program.outputs.items()}
        return cls(extracted, domain=domain, output_specs=out_specs)

    def to_tensor_program(
        self,
        *,
        specs: Mapping[str, TensorSpec] | None = None,
        dtype: str = "float64",
        indices: tuple[Index, ...] = (),
        differentiable: bool = True,
        provenance: Mapping[str, typing.Any] | None = None,
    ) -> Program:
        """Lower this :class:`MathProgram` directly to a TensorIR :class:`Program`.

        Preserves per-output shapes and dtypes recorded from
        :meth:`from_tensor_program` (or inferred from typed :class:`MathSymbol` /
        :class:`MathOpaque` operands), falling back to ``(indices, dtype)`` for
        untyped direct-constructed scalar/elementwise expressions.
        """
        if dtype not in REAL_FLOAT_DTYPES:
            raise ValueError(
                f"MathProgram lowering requires float32/float64, got {dtype!r}"
            )
        spec_map = dict(specs) if specs is not None else {}
        input_nodes: dict[str, Node] = {}
        memo: dict[tuple[int, tuple[Index, ...], str], Node] = {}

        def _lower_with_target(
            root: MathExpr,
            target_indices: tuple[Index, ...],
            target_dtype: str,
        ) -> Node:
            def _const_node(val: Fraction) -> Node:
                c = constant(val, TensorSpec(dtype=target_dtype, role="constant"))
                if target_indices:
                    return broadcast(c, target_indices, ())
                return c

            def _emit(expr: MathExpr) -> Node:
                key = (id(expr), target_indices, target_dtype)
                cached = memo.get(key)
                if cached is not None:
                    return cached
                if isinstance(expr, MathConst):
                    out = _const_node(expr.value)
                elif isinstance(expr, MathSymbol):
                    if expr.name not in input_nodes:
                        sp = spec_map.get(expr.name) or expr.spec
                        if sp is None:
                            sp = TensorSpec(
                                target_indices,
                                dtype=target_dtype,
                                role="input",
                                differentiable=differentiable,
                            )
                        input_nodes[expr.name] = input_tensor(expr.name, sp)
                    out = input_nodes[expr.name]
                elif isinstance(expr, MathOpaque):
                    if expr.node is None:
                        raise ValueError(
                            f"cannot lower MathOpaque {expr.key!r} without an attached TensorIR Node"
                        )
                    out = expr.node
                elif isinstance(expr, MathAdd):
                    nodes = [_emit(sub) for _, sub in expr.terms]
                    coeffs = [c for c, _ in expr.terms]
                    out = add(*nodes, coefficients=coeffs)
                elif isinstance(expr, MathMul):
                    out = _emit_math_mul(expr, _emit, _const_node)
                elif isinstance(expr, MathElem):
                    args = tuple(_emit(a) for a in expr.args)
                    out = _emit_elementary(expr.op, args, dict(expr.attrs))
                else:
                    raise TypeError(f"unsupported MathExpr: {type(expr)!r}")
                memo[key] = out
                return out

            return _emit(root)

        outputs: dict[str, Node] = {}
        for name, expr in self.outputs.items():
            rec_spec = self.output_specs.get(name)
            if rec_spec is not None:
                out_indices, out_dtype = rec_spec.indices, rec_spec.dtype
            else:
                inferred = _infer_expr_spec(expr, spec_map)
                if inferred is not None:
                    out_indices, out_dtype = inferred
                else:
                    out_indices, out_dtype = indices, dtype
            outputs[name] = _lower_with_target(expr, out_indices, out_dtype)
        return Program(outputs, provenance=provenance)


def _emit_int_pow_node(base: Node, exp_pos: int) -> Node:
    """Emit ``base ** exp_pos`` (``exp_pos >= 1``) using multiply binary exponentiation."""
    assert exp_pos >= 1
    if exp_pos == 1:
        return base
    result: Node | None = None
    cur = base
    rem = exp_pos
    while rem > 0:
        if rem & 1:
            result = cur if result is None else multiply(result, cur)
        rem >>= 1
        if rem > 0:
            cur = multiply(cur, cur)
    assert result is not None
    return result


def _emit_math_mul(
    expr: MathMul,
    emit_fn: typing.Callable[[MathExpr], Node],
    const_fn: typing.Callable[[Fraction], Node],
) -> Node:
    pos_nodes: list[Node] = []
    neg_nodes: list[Node] = []
    for base, exp_val in expr.factors:
        bn = emit_fn(base)
        if exp_val > 0:
            pos_nodes.append(_emit_int_pow_node(bn, exp_val))
        else:
            neg_nodes.append(_emit_int_pow_node(bn, -exp_val))

    if not pos_nodes and not neg_nodes:
        return const_fn(expr.coeff)

    num_node: Node | None = None
    for n in pos_nodes:
        num_node = n if num_node is None else multiply(num_node, n)

    if neg_nodes:
        den_node = neg_nodes[0]
        for d in neg_nodes[1:]:
            den_node = multiply(den_node, d)
        if num_node is None:
            out = divide(const_fn(expr.coeff), den_node)
            return out
        out = divide(num_node, den_node)
    else:
        assert num_node is not None
        out = num_node

    if expr.coeff != 1:
        out = add(out, coefficients=(expr.coeff,))
    return out


def _emit_elementary(
    op: str, args: tuple[Node, ...], attrs: Mapping[str, typing.Any]
) -> Node:
    if op == "exp":
        return exp(args[0])
    if op == "log":
        return log(args[0])
    if op == "sqrt":
        return sqrt(args[0])
    if op == "sin":
        return sin(args[0])
    if op == "cos":
        return cos(args[0])
    if op == "tanh":
        return tanh(args[0])
    if op == "expm1":
        return expm1(args[0])
    if op == "log1p":
        return log1p(args[0])
    if op == "atan2":
        return atan2(args[0], args[1])
    if op == "power":
        pair = attrs["exponent"]
        return power(args[0], Fraction(pair[0], pair[1]))
    raise ValueError(f"unsupported elementary op: {op!r}")


# ---------------------------------------------------------------------------
# Pure-Python Exact Multivariate Polynomial & Rational Function Engine
# ---------------------------------------------------------------------------

Monomial = tuple[tuple[int, int], ...]


class _BudgetExceeded(Exception):
    """Internal control-flow signal when a compile-work budget is reached."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _BudgetTracker:
    """Mutable per-pass budget counter enforcing :class:`MathBudget`."""

    __slots__ = ("budget", "steps")

    def __init__(self, budget: MathBudget) -> None:
        self.budget = budget
        self.steps = 0

    def step(self, count: int = 1) -> None:
        self.steps += count
        if self.steps > self.budget.max_rewrite_steps:
            raise _BudgetExceeded(
                f"exceeded max_rewrite_steps ({self.budget.max_rewrite_steps})"
            )

    def check_degree(self, degree: int) -> None:
        if degree > self.budget.max_poly_degree:
            raise _BudgetExceeded(
                f"exceeded max_poly_degree ({self.budget.max_poly_degree})"
            )

    def check_terms(self, n_terms: int) -> None:
        if n_terms > self.budget.max_poly_terms:
            raise _BudgetExceeded(
                f"exceeded max_poly_terms ({self.budget.max_poly_terms})"
            )

    def check_coeff(self, value: int) -> None:
        if value.bit_length() > self.budget.max_coeff_bits:
            raise _BudgetExceeded(
                f"exceeded max_coeff_bits ({self.budget.max_coeff_bits})"
            )


def _cmp_monomial_lex(a: Monomial, b: Monomial) -> int:
    """Strict lexicographic monomial comparator (var 0 > var 1 > ...)."""
    i = 0
    j = 0
    na = len(a)
    nb = len(b)
    while i < na and j < nb:
        va, ea = a[i]
        vb, eb = b[j]
        if va < vb:
            return 1
        if va > vb:
            return -1
        if ea != eb:
            return 1 if ea > eb else -1
        i += 1
        j += 1
    if i < na:
        return 1
    if j < nb:
        return -1
    return 0


def _cmp_monomial_lex_desc(a: Monomial, b: Monomial) -> int:
    return -_cmp_monomial_lex(a, b)


_MONOMIAL_DESC_KEY = cmp_to_key(_cmp_monomial_lex_desc)


def _monomial_degree(m: Monomial) -> int:
    return sum(e for _, e in m)


def _monomial_mul(a: Monomial, b: Monomial) -> Monomial:
    if not a:
        return b
    if not b:
        return a
    out: list[tuple[int, int]] = []
    i = j = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        va, ea = a[i]
        vb, eb = b[j]
        if va == vb:
            out.append((va, ea + eb))
            i += 1
            j += 1
        elif va < vb:
            out.append((va, ea))
            i += 1
        else:
            out.append((vb, eb))
            j += 1
    if i < na:
        out.extend(a[i:])
    if j < nb:
        out.extend(b[j:])
    return tuple(out)


def _monomial_div(a: Monomial, b: Monomial) -> Monomial | None:
    """Return ``a / b`` if ``b`` divides ``a``, else ``None``."""
    if not b:
        return a
    out: list[tuple[int, int]] = []
    i = j = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        va, ea = a[i]
        vb, eb = b[j]
        if va == vb:
            if ea < eb:
                return None
            if ea > eb:
                out.append((va, ea - eb))
            i += 1
            j += 1
        elif va < vb:
            out.append((va, ea))
            i += 1
        else:
            return None
    if j < nb:
        return None
    if i < na:
        out.extend(a[i:])
    return tuple(out)


def _monomial_gcd(a: Monomial, b: Monomial) -> Monomial:
    if not a or not b:
        return ()
    out: list[tuple[int, int]] = []
    i = j = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        va, ea = a[i]
        vb, eb = b[j]
        if va == vb:
            out.append((va, min(ea, eb)))
            i += 1
            j += 1
        elif va < vb:
            i += 1
        else:
            j += 1
    return tuple(out)


@dataclass(frozen=True)
class IntPoly:
    """Exact multivariate polynomial over ``Z[x_0, ..., x_{k-1}]``.

    ``terms`` is stored in strictly descending lexicographic monomial order with
    only nonzero integer coefficients. The zero polynomial has ``terms == ()``.
    """

    terms: tuple[tuple[Monomial, int], ...]

    @property
    def is_zero(self) -> bool:
        return not self.terms

    @property
    def is_const(self) -> bool:
        return not self.terms or (len(self.terms) == 1 and not self.terms[0][0])

    @property
    def const_value(self) -> int:
        if not self.terms:
            return 0
        if len(self.terms) == 1 and not self.terms[0][0]:
            return self.terms[0][1]
        raise ValueError("polynomial is not constant")

    @property
    def leading_monomial(self) -> Monomial:
        return self.terms[0][0]

    @property
    def leading_coeff(self) -> int:
        return self.terms[0][1]

    @property
    def total_degree(self) -> int:
        if not self.terms:
            return 0
        return max(_monomial_degree(m) for m, _ in self.terms)

    def variables(self) -> frozenset[int]:
        out: set[int] = set()
        for m, _ in self.terms:
            for v, _ in m:
                out.add(v)
        return frozenset(out)

    def degree_in(self, var: int) -> int:
        deg = 0
        for m, _ in self.terms:
            for v, e in m:
                if v == var:
                    if e > deg:
                        deg = e
                    break
                if v > var:
                    break
        return deg


POLY_ZERO = IntPoly(())
POLY_ONE = IntPoly((((), 1),))


def _poly_from_dict(
    acc: Mapping[Monomial, int],
    tracker: _BudgetTracker,
) -> IntPoly:
    nonzero = [(m, c) for m, c in acc.items() if c != 0]
    tracker.check_terms(len(nonzero))
    for m, c in nonzero:
        tracker.check_degree(_monomial_degree(m))
        tracker.check_coeff(c)
    if not nonzero:
        return POLY_ZERO
    nonzero.sort(key=lambda item: _MONOMIAL_DESC_KEY(item[0]))
    return IntPoly(tuple(nonzero))


def _poly_const(c: int, tracker: _BudgetTracker | None = None) -> IntPoly:
    if c == 0:
        return POLY_ZERO
    if tracker is not None:
        tracker.check_coeff(c)
    return IntPoly((((), c),))


def _poly_var(v: int) -> IntPoly:
    return IntPoly(((((v, 1),), 1),))


def _poly_neg(p: IntPoly) -> IntPoly:
    if p.is_zero:
        return POLY_ZERO
    return IntPoly(tuple((m, -c) for m, c in p.terms))


def _poly_scale(p: IntPoly, k: int, tracker: _BudgetTracker) -> IntPoly:
    if k == 0 or p.is_zero:
        return POLY_ZERO
    if k == 1:
        return p
    if k == -1:
        return _poly_neg(p)
    out: list[tuple[Monomial, int]] = []
    for m, c in p.terms:
        nc = c * k
        tracker.check_coeff(nc)
        out.append((m, nc))
    return IntPoly(tuple(out))


def _poly_add(p: IntPoly, q: IntPoly, tracker: _BudgetTracker) -> IntPoly:
    if p.is_zero:
        return q
    if q.is_zero:
        return p
    tracker.step()
    acc: dict[Monomial, int] = dict(p.terms)
    for m, c in q.terms:
        acc[m] = acc.get(m, 0) + c
    return _poly_from_dict(acc, tracker)


def _poly_sub(p: IntPoly, q: IntPoly, tracker: _BudgetTracker) -> IntPoly:
    if q.is_zero:
        return p
    if p.is_zero:
        return _poly_neg(q)
    tracker.step()
    acc: dict[Monomial, int] = dict(p.terms)
    for m, c in q.terms:
        acc[m] = acc.get(m, 0) - c
    return _poly_from_dict(acc, tracker)


def _poly_mul(p: IntPoly, q: IntPoly, tracker: _BudgetTracker) -> IntPoly:
    if p.is_zero or q.is_zero:
        return POLY_ZERO
    if p.is_const:
        return _poly_scale(q, p.const_value, tracker)
    if q.is_const:
        return _poly_scale(p, q.const_value, tracker)
    tracker.step()
    tracker.check_degree(p.total_degree + q.total_degree)
    acc: dict[Monomial, int] = {}
    max_terms = tracker.budget.max_poly_terms
    for mp, cp in p.terms:
        for mq, cq in q.terms:
            m = _monomial_mul(mp, mq)
            acc[m] = acc.get(m, 0) + cp * cq
            if len(acc) > max_terms * 2:
                # Prune zeros before checking hard limit.
                acc = {k: v for k, v in acc.items() if v != 0}
                tracker.check_terms(len(acc))
    return _poly_from_dict(acc, tracker)


def _poly_pow(p: IntPoly, exp_pos: int, tracker: _BudgetTracker) -> IntPoly:
    if exp_pos < 0:
        raise ValueError("_poly_pow requires nonnegative exponent")
    if exp_pos == 0:
        return POLY_ONE
    if p.is_zero:
        return POLY_ZERO
    if exp_pos == 1:
        return p
    if not p.is_const:
        tracker.check_degree(p.total_degree * exp_pos)
    result = POLY_ONE
    base = p
    rem = exp_pos
    while rem > 0:
        if rem & 1:
            result = _poly_mul(result, base, tracker)
        rem >>= 1
        if rem > 0:
            base = _poly_mul(base, base, tracker)
    return result


def _poly_int_content(p: IntPoly) -> int:
    """Positive integer GCD of all coefficients (with sign of leading coeff)."""
    if p.is_zero:
        return 0
    g = 0
    for _, c in p.terms:
        g = math.gcd(g, abs(c))
        if g == 1:
            break
    return -g if p.leading_coeff < 0 else g


def _poly_primitive(p: IntPoly) -> tuple[int, IntPoly]:
    """Return ``(signed_content, primitive_poly)`` with ``primitive_poly.leading_coeff > 0``."""
    if p.is_zero:
        return 0, POLY_ZERO
    c = _poly_int_content(p)
    if c == 1:
        return 1, p
    return c, IntPoly(tuple((m, coeff // c) for m, coeff in p.terms))


def _poly_monomial_content(p: IntPoly) -> Monomial:
    if p.is_zero:
        return ()
    g = p.terms[0][0]
    for m, _ in p.terms[1:]:
        g = _monomial_gcd(g, m)
        if not g:
            break
    return g


def _poly_div_monomial(p: IntPoly, mono: Monomial) -> IntPoly:
    if not mono or p.is_zero:
        return p
    out: list[tuple[Monomial, int]] = []
    for m, c in p.terms:
        dm = _monomial_div(m, mono)
        assert dm is not None
        out.append((dm, c))
    return IntPoly(tuple(out))


def _poly_mul_monomial(p: IntPoly, mono: Monomial, tracker: _BudgetTracker) -> IntPoly:
    if not mono or p.is_zero:
        return p
    tracker.check_degree(p.total_degree + _monomial_degree(mono))
    return IntPoly(tuple((_monomial_mul(m, mono), c) for m, c in p.terms))


def _poly_exact_div(p: IntPoly, q: IntPoly, tracker: _BudgetTracker) -> IntPoly | None:
    """Exact multivariate division over ``Z``; returns ``None`` if ``q`` does not divide ``p``."""
    if q.is_zero:
        raise ZeroDivisionError("polynomial division by zero")
    if p.is_zero:
        return POLY_ZERO
    if q.is_const:
        qc = q.const_value
        if any(c % qc != 0 for _, c in p.terms):
            return None
        return IntPoly(tuple((m, c // qc) for m, c in p.terms))
    if p.total_degree < q.total_degree:
        return None
    if p == q:
        return POLY_ONE
    if p == _poly_neg(q):
        return _poly_const(-1)

    qm = q.leading_monomial
    qc = q.leading_coeff
    rem = p
    quot_acc: dict[Monomial, int] = {}
    while not rem.is_zero:
        tracker.step()
        rm = rem.leading_monomial
        rc = rem.leading_coeff
        if rc % qc != 0:
            return None
        dm = _monomial_div(rm, qm)
        if dm is None:
            return None
        dc = rc // qc
        quot_acc[dm] = quot_acc.get(dm, 0) + dc
        # Subtract dc * dm * q from rem.
        sub_acc: dict[Monomial, int] = dict(rem.terms)
        for m, c in q.terms:
            prod_m = _monomial_mul(m, dm)
            sub_acc[prod_m] = sub_acc.get(prod_m, 0) - dc * c
        rem = _poly_from_dict(sub_acc, tracker)
    return _poly_from_dict(quot_acc, tracker)


def _poly_split_var(p: IntPoly, var: int) -> dict[int, IntPoly]:
    """View ``p`` as a univariate polynomial in ``var`` with ``IntPoly`` coefficients."""
    buckets: dict[int, list[tuple[Monomial, int]]] = defaultdict(list)
    for m, c in p.terms:
        exp_v = 0
        rest: list[tuple[int, int]] = []
        for v, e in m:
            if v == var:
                exp_v = e
            else:
                rest.append((v, e))
        buckets[exp_v].append((tuple(rest), c))
    return {deg: IntPoly(tuple(items)) for deg, items in buckets.items()}


def _poly_from_var_coeffs(
    coeffs: Mapping[int, IntPoly],
    var: int,
    tracker: _BudgetTracker,
) -> IntPoly:
    acc: dict[Monomial, int] = {}
    for deg, poly_c in coeffs.items():
        if poly_c.is_zero:
            continue
        mono_v = ((var, deg),) if deg > 0 else ()
        for m, c in poly_c.terms:
            mm = _monomial_mul(m, mono_v)
            acc[mm] = acc.get(mm, 0) + c
    return _poly_from_dict(acc, tracker)


def _poly_content_in_var(p: IntPoly, var: int, tracker: _BudgetTracker) -> IntPoly:
    """Compute polynomial content of ``p`` with respect to variable ``var``."""
    coeffs = _poly_split_var(p, var)
    items = [c for c in coeffs.values() if not c.is_zero]
    if not items:
        return POLY_ZERO
    g = items[0]
    for item in items[1:]:
        g = _poly_gcd(g, item, tracker)
        if g.is_const and abs(g.const_value) == 1:
            return POLY_ONE
    _, g_prim = _poly_primitive(g)
    return g_prim


def _poly_pseudo_rem(
    u: IntPoly, v: IntPoly, var: int, tracker: _BudgetTracker
) -> IntPoly:
    """Compute pseudo-remainder of ``u`` divided by ``v`` viewed in variable ``var``."""
    dv = v.degree_in(var)
    v_coeffs = _poly_split_var(v, var)
    lc_v = v_coeffs[dv]
    cur = u
    while not cur.is_zero:
        du = cur.degree_in(var)
        if du < dv:
            break
        tracker.step()
        u_coeffs = _poly_split_var(cur, var)
        lc_u = u_coeffs[du]
        # Reduce lc_u and lc_v by their GCD to curb coefficient swell.
        g_lc = _poly_gcd(lc_u, lc_v, tracker)
        if not (g_lc.is_const and abs(g_lc.const_value) == 1):
            lc_u_red = _poly_exact_div(lc_u, g_lc, tracker)
            lc_v_red = _poly_exact_div(lc_v, g_lc, tracker)
            assert lc_u_red is not None and lc_v_red is not None
        else:
            lc_u_red, lc_v_red = lc_u, lc_v
        shift = du - dv
        v_shifted = _poly_mul_monomial(v, ((var, shift),) if shift > 0 else (), tracker)
        term1 = _poly_mul(cur, lc_v_red, tracker)
        term2 = _poly_mul(v_shifted, lc_u_red, tracker)
        cur = _poly_sub(term1, term2, tracker)
    return cur


def _poly_gcd(p: IntPoly, q: IntPoly, tracker: _BudgetTracker) -> IntPoly:
    """Exact multivariate polynomial GCD over ``Z`` via Primitive PRS."""
    tracker.step()
    if p.is_zero:
        if q.is_zero:
            return POLY_ZERO
        return _poly_neg(q) if q.leading_coeff < 0 else q
    if q.is_zero:
        return _poly_neg(p) if p.leading_coeff < 0 else p

    cp, pp = _poly_primitive(p)
    cq, qq = _poly_primitive(q)
    c_gcd = math.gcd(abs(cp), abs(cq))

    mp = _poly_monomial_content(pp)
    mq = _poly_monomial_content(qq)
    m_gcd = _monomial_gcd(mp, mq)
    pp = _poly_div_monomial(pp, mp)
    qq = _poly_div_monomial(qq, mq)

    def _finish(core: IntPoly) -> IntPoly:
        _, core_p = _poly_primitive(core)
        out = _poly_mul_monomial(core_p, m_gcd, tracker)
        return _poly_scale(out, c_gcd, tracker)

    if pp.is_const or qq.is_const:
        return _finish(POLY_ONE)
    if pp == qq:
        return _finish(pp)

    shared = pp.variables() & qq.variables()
    if not shared:
        return _finish(POLY_ONE)

    # Fast exact-divisibility short-circuits.
    if (
        pp.total_degree >= qq.total_degree
        and _poly_exact_div(pp, qq, tracker) is not None
    ):
        return _finish(qq)
    if (
        qq.total_degree >= pp.total_degree
        and _poly_exact_div(qq, pp, tracker) is not None
    ):
        return _finish(pp)

    # Pick shared variable minimizing maximum degree to keep PRS shallow.
    main_var = min(shared, key=lambda v: (max(pp.degree_in(v), qq.degree_in(v)), v))

    cont_p = _poly_content_in_var(pp, main_var, tracker)
    cont_q = _poly_content_in_var(qq, main_var, tracker)
    g_cont = _poly_gcd(cont_p, cont_q, tracker)

    u = _poly_exact_div(pp, cont_p, tracker)
    v = _poly_exact_div(qq, cont_q, tracker)
    assert u is not None and v is not None

    if u.degree_in(main_var) < v.degree_in(main_var):
        u, v = v, u

    while not v.is_zero:
        if v.degree_in(main_var) == 0:
            u = POLY_ONE
            break
        rem = _poly_pseudo_rem(u, v, main_var, tracker)
        if rem.is_zero:
            u = v
            break
        if rem.degree_in(main_var) == 0:
            u = POLY_ONE
            break
        cont_r = _poly_content_in_var(rem, main_var, tracker)
        rem_prim = _poly_exact_div(rem, cont_r, tracker)
        assert rem_prim is not None
        _, rem_prim = _poly_primitive(rem_prim)
        u, v = v, rem_prim

    return _finish(_poly_mul(g_cont, u, tracker))


def _poly_deriv(p: IntPoly, var: int, tracker: _BudgetTracker) -> IntPoly:
    """Exact partial derivative ``dp / d(var)``."""
    acc: dict[Monomial, int] = {}
    for m, c in p.terms:
        exp_v = 0
        rest: list[tuple[int, int]] = []
        for v, e in m:
            if v == var:
                exp_v = e
                if e > 1:
                    rest.append((v, e - 1))
            else:
                rest.append((v, e))
        if exp_v > 0:
            nm = tuple(rest)
            acc[nm] = acc.get(nm, 0) + c * exp_v
    return _poly_from_dict(acc, tracker)


def _poly_squarefree_factors(
    p: IntPoly, tracker: _BudgetTracker
) -> list[tuple[IntPoly, int]]:
    """Exact multivariate square-free decomposition of primitive ``p`` in ``Z[vars]``.

    Returns a list of ``(factor, multiplicity)`` pairs with ``multiplicity >= 1``
    and each non-constant factor primitive with positive leading coefficient.
    """
    _, p = _poly_primitive(p)
    if p.is_zero or p.is_const:
        return []

    factors: dict[IntPoly, int] = {}

    def _record(fac: IntPoly, mult: int) -> None:
        _, fac = _poly_primitive(fac)
        if fac.is_const:
            return
        factors[fac] = factors.get(fac, 0) + mult

    mono = _poly_monomial_content(p)
    for v, e in mono:
        _record(_poly_var(v), e)
    p = _poly_div_monomial(p, mono)
    if p.is_const:
        return sorted(
            factors.items(), key=lambda item: (item[0].total_degree, item[0].terms)
        )

    def _decompose(poly: IntPoly, outer_mult: int) -> None:
        _, poly = _poly_primitive(poly)
        if poly.is_const:
            return
        vars_in = sorted(poly.variables())
        if not vars_in:
            return
        v = vars_in[0]
        cont = _poly_content_in_var(poly, v, tracker)
        if not cont.is_const:
            _decompose(cont, outer_mult)
            prim_v = _poly_exact_div(poly, cont, tracker)
            assert prim_v is not None
        else:
            prim_v = poly
        if prim_v.is_const:
            return

        # Musser's square-free decomposition in variable v.
        dp = _poly_deriv(prim_v, v, tracker)
        g = _poly_gcd(prim_v, dp, tracker)
        w = _poly_exact_div(prim_v, g, tracker)
        assert w is not None
        i = 1
        while not w.is_const:
            tracker.step()
            y = _poly_gcd(w, g, tracker)
            z = _poly_exact_div(w, y, tracker)
            assert z is not None
            if not z.is_const:
                _record(z, i * outer_mult)
            w = y
            g_next = _poly_exact_div(g, y, tracker)
            assert g_next is not None
            g = g_next
            i += 1

    _decompose(p, 1)
    return sorted(
        factors.items(),
        key=lambda item: (item[0].total_degree, len(item[0].terms), item[0].terms),
    )


def _refine_factor_list(
    factors: list[tuple[IntPoly, int]],
    basis: Sequence[IntPoly],
    tracker: _BudgetTracker,
) -> list[tuple[IntPoly, int]]:
    """Split factors using known candidate factors and pairwise GCDs."""
    refined: dict[IntPoly, int] = {}
    queue: list[tuple[IntPoly, int]] = list(factors)
    clean_basis = [
        _poly_primitive(b)[1] for b in basis if not b.is_zero and not b.is_const
    ]
    while queue:
        fac, mult = queue.pop()
        _, fac = _poly_primitive(fac)
        if fac.is_const:
            continue
        split_done = False
        for cand in clean_basis:
            if cand.total_degree >= fac.total_degree or cand == fac:
                continue
            q = _poly_exact_div(fac, cand, tracker)
            if q is not None and not q.is_const:
                queue.append((cand, mult))
                queue.append((q, mult))
                split_done = True
                break
        if not split_done:
            refined[fac] = refined.get(fac, 0) + mult
        if len(refined) + len(queue) > tracker.budget.max_denominator_factors * 2:
            raise _BudgetExceeded(
                f"exceeded max_denominator_factors ({tracker.budget.max_denominator_factors})"
            )
    if len(refined) > tracker.budget.max_denominator_factors:
        raise _BudgetExceeded(
            f"exceeded max_denominator_factors ({tracker.budget.max_denominator_factors})"
        )
    return sorted(
        refined.items(),
        key=lambda item: (item[0].total_degree, len(item[0].terms), item[0].terms),
    )


# ---------------------------------------------------------------------------
# Exact Rational Function with Soundness Evidence Tracking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RatFunc:
    """Reduced exact rational function ``num / den`` over ``Z[vars]``."""

    num: IntPoly
    den: IntPoly  # nonzero, leading_coeff > 0


class _AlgebraEvidence:
    """Tracks every denominator, cancelled factor, and finite-var requirement."""

    def __init__(self) -> None:
        self.original_denominators: list[IntPoly] = []
        self.cancelled_factors: list[IntPoly] = []
        self.finite_var_ids: set[int] = set()

    def record_den(self, den: IntPoly) -> None:
        if not den.is_const:
            _, prim = _poly_primitive(den)
            self.original_denominators.append(prim)

    def record_cancel(self, factor: IntPoly) -> None:
        if not factor.is_const:
            _, prim = _poly_primitive(factor)
            self.cancelled_factors.append(prim)

    def record_finite_vars(self, vars_set: frozenset[int]) -> None:
        self.finite_var_ids.update(vars_set)


def _rat_reduce(
    num: IntPoly,
    den: IntPoly,
    tracker: _BudgetTracker,
    evidence: _AlgebraEvidence,
) -> RatFunc:
    if den.is_zero:
        raise ZeroDivisionError("exact rational denominator is identically zero")
    if num.is_zero:
        evidence.record_cancel(den)
        evidence.record_finite_vars(den.variables())
        return RatFunc(POLY_ZERO, POLY_ONE)
    if den.leading_coeff < 0:
        num = _poly_neg(num)
        den = _poly_neg(den)
    g = _poly_gcd(num, den, tracker)
    if not (g.is_const and g.const_value == 1):
        if not g.is_const:
            evidence.record_cancel(g)
            evidence.record_finite_vars(g.variables())
        num_r = _poly_exact_div(num, g, tracker)
        den_r = _poly_exact_div(den, g, tracker)
        assert num_r is not None and den_r is not None
        num, den = num_r, den_r
        if den.leading_coeff < 0:
            num = _poly_neg(num)
            den = _poly_neg(den)
    return RatFunc(num, den)


def _rat_add(
    a: RatFunc, b: RatFunc, tracker: _BudgetTracker, evidence: _AlgebraEvidence
) -> RatFunc:
    if a.num.is_zero:
        return b
    if b.num.is_zero:
        return a
    g = _poly_gcd(a.den, b.den, tracker)
    b_over_g = _poly_exact_div(b.den, g, tracker)
    a_over_g = _poly_exact_div(a.den, g, tracker)
    assert b_over_g is not None and a_over_g is not None
    t1 = _poly_mul(a.num, b_over_g, tracker)
    t2 = _poly_mul(b.num, a_over_g, tracker)
    num = _poly_add(t1, t2, tracker)
    # Any opposite-sign combination on the same monomial (total or partial
    # cancellation, e.g., x - x or 2*x - x) requires finiteness to avoid inf - inf.
    t1_map = dict(t1.terms)
    for m, c2 in t2.terms:
        c1 = t1_map.get(m, 0)
        if c1 != 0 and ((c1 > 0) != (c2 > 0)):
            for v, _ in m:
                evidence.finite_var_ids.add(v)
    den = _poly_mul(a.den, b_over_g, tracker)
    return _rat_reduce(num, den, tracker, evidence)


def _rat_mul(
    a: RatFunc, b: RatFunc, tracker: _BudgetTracker, evidence: _AlgebraEvidence
) -> RatFunc:
    if a.num.is_zero:
        evidence.record_finite_vars(b.num.variables())
        evidence.record_finite_vars(b.den.variables())
        evidence.record_cancel(b.den)
        return RatFunc(POLY_ZERO, POLY_ONE)
    if b.num.is_zero:
        evidence.record_finite_vars(a.num.variables())
        evidence.record_finite_vars(a.den.variables())
        evidence.record_cancel(a.den)
        return RatFunc(POLY_ZERO, POLY_ONE)
    # Cross-cancel before multiplying to keep intermediate degrees minimal.
    g1 = _poly_gcd(a.num, b.den, tracker)
    g2 = _poly_gcd(b.num, a.den, tracker)
    a_num, b_den = a.num, b.den
    b_num, a_den = b.num, a.den
    if not (g1.is_const and g1.const_value == 1):
        if not g1.is_const:
            evidence.record_cancel(g1)
            evidence.record_finite_vars(g1.variables())
        a_num_r = _poly_exact_div(a_num, g1, tracker)
        b_den_r = _poly_exact_div(b_den, g1, tracker)
        assert a_num_r is not None and b_den_r is not None
        a_num, b_den = a_num_r, b_den_r
    if not (g2.is_const and g2.const_value == 1):
        if not g2.is_const:
            evidence.record_cancel(g2)
            evidence.record_finite_vars(g2.variables())
        b_num_r = _poly_exact_div(b_num, g2, tracker)
        a_den_r = _poly_exact_div(a_den, g2, tracker)
        assert b_num_r is not None and a_den_r is not None
        b_num, a_den = b_num_r, a_den_r
    num = _poly_mul(a_num, b_num, tracker)
    den = _poly_mul(a_den, b_den, tracker)
    if den.leading_coeff < 0:
        num = _poly_neg(num)
        den = _poly_neg(den)
    return RatFunc(num, den)


def _rat_inv(
    a: RatFunc, tracker: _BudgetTracker, evidence: _AlgebraEvidence
) -> RatFunc:
    if a.num.is_zero:
        raise ZeroDivisionError("exact rational inversion of zero")
    evidence.record_den(a.num)
    if not a.den.is_const:
        # Moving a.den from denominator to numerator (e.g., 1 / (1 / a) -> a)
        # requires finiteness of a.den so a = +inf cannot turn 1 / (1 / +inf) = 1/0 into +inf.
        evidence.record_finite_vars(a.den.variables())
    num, den = a.den, a.num
    if den.leading_coeff < 0:
        num = _poly_neg(num)
        den = _poly_neg(den)
    return RatFunc(num, den)


def _rat_pow(
    a: RatFunc, exp_int: int, tracker: _BudgetTracker, evidence: _AlgebraEvidence
) -> RatFunc:
    if exp_int == 0:
        evidence.record_finite_vars(a.num.variables())
        evidence.record_finite_vars(a.den.variables())
        evidence.record_cancel(a.den)
        evidence.record_cancel(a.num)
        return RatFunc(POLY_ONE, POLY_ONE)
    if exp_int < 0:
        inv = _rat_inv(a, tracker, evidence)
        return _rat_pow(inv, -exp_int, tracker, evidence)
    return RatFunc(
        _poly_pow(a.num, exp_int, tracker),
        _poly_pow(a.den, exp_int, tracker),
    )


def _rat_scale(
    a: RatFunc, frac: Fraction, tracker: _BudgetTracker, evidence: _AlgebraEvidence
) -> RatFunc:
    if frac == 0:
        evidence.record_finite_vars(a.num.variables())
        evidence.record_finite_vars(a.den.variables())
        evidence.record_cancel(a.den)
        return RatFunc(POLY_ZERO, POLY_ONE)
    if frac == 1:
        return a
    num = _poly_scale(a.num, frac.numerator, tracker)
    den = _poly_scale(a.den, frac.denominator, tracker)
    return _rat_reduce(num, den, tracker, evidence)


# ---------------------------------------------------------------------------
# Sound Domain Sign / Nonzero / Interval Deduction
# ---------------------------------------------------------------------------

# Sign lattice: "pos" (>0), "neg" (<0), "nonneg" (>=0), "nonpos" (<=0),
# "zero" (==0), "nonzero" (!=0), "unknown".


@dataclass(frozen=True)
class _AtomDomainInfo:
    """Resolved domain facts for one polynomial variable atom."""

    var_id: int
    name: str | None
    expr: MathExpr
    assumption: DomainAssumption | None


def _atom_sign(info: _AtomDomainInfo) -> str:
    assump = info.assumption
    if assump is not None:
        if assump.positive:
            return "pos"
        if assump.negative:
            return "neg"
        if assump.nonnegative:
            return "nonneg"
        if assump.nonpositive:
            return "nonpos"
        if assump.nonzero:
            return "nonzero"
    # Conservative elementary facts (accounting for FP underflow):
    # exp(u) >= 0 (can underflow to 0 in FP64 for very negative u),
    # sqrt(u) >= 0. Neither is declared strictly > 0 without explicit bounds.
    if isinstance(info.expr, MathElem) and info.expr.op in ("exp", "sqrt"):
        return "nonneg"
    return "unknown"


def _expr_is_provably_finite(
    expr: MathExpr,
    domain: MathDomain,
    memo: dict[int, bool] | None = None,
) -> bool:
    """Return True only when ``expr`` is provably total and finite on ``domain``.

    Never assumes finiteness for unannotated symbols, opaque boundary atoms
    (``stop_gradient``, ``where``, reductions, etc.), division, or partial /
    overflowing elementary ops (``log``, ``sqrt``, ``power``, ``exp``, ``atan2``).
    """
    cache = {} if memo is None else memo
    eid = id(expr)
    cached = cache.get(eid)
    if cached is not None:
        return cached
    if isinstance(expr, MathConst):
        res = True
    elif isinstance(expr, MathSymbol):
        assump = domain.assumption_for(expr.name)
        res = assump is not None and assump.finite
    elif isinstance(expr, MathOpaque):
        # Opaque boundaries may carry stop_gradient/where semantics or runtime
        # domain checks and must never be cancelled or dropped.
        res = False
    elif isinstance(expr, MathElem):
        # Only globally total, bounded ops (sin/cos/tanh) are finite-preserving
        # without runtime domain checks or overflow risks.
        if expr.op in ("sin", "cos", "tanh"):
            res = all(_expr_is_provably_finite(a, domain, cache) for a in expr.args)
        else:
            res = False
    elif isinstance(expr, MathAdd):
        res = all(_expr_is_provably_finite(sub, domain, cache) for _, sub in expr.terms)
    elif isinstance(expr, MathMul):
        if any(e < 0 for _, e in expr.factors):
            res = False
        else:
            res = all(
                _expr_is_provably_finite(base, domain, cache)
                for base, _ in expr.factors
            )
    else:
        res = False
    cache[eid] = res
    return res


def _atom_is_finite(info: _AtomDomainInfo, domain: MathDomain) -> bool:
    if isinstance(info.expr, MathConst):
        return True
    if isinstance(info.expr, MathOpaque):
        return False
    if isinstance(info.expr, MathSymbol):
        return info.assumption is not None and info.assumption.finite
    return _expr_is_provably_finite(info.expr, domain)


def _mul_sign(s1: str, s2: str) -> str:
    if s1 == "zero" or s2 == "zero":
        return "zero"
    if s1 == "pos":
        return s2
    if s2 == "pos":
        return s1
    if s1 == "neg":
        return {
            "neg": "pos",
            "nonneg": "nonpos",
            "nonpos": "nonneg",
            "nonzero": "nonzero",
            "unknown": "unknown",
        }[s2]
    if s2 == "neg":
        return _mul_sign(s2, s1)
    if s1 == "nonneg" and s2 == "nonneg":
        return "nonneg"
    if s1 == "nonpos" and s2 == "nonpos":
        return "nonneg"
    if {s1, s2} == {"nonneg", "nonpos"}:
        return "nonpos"
    if s1 == "nonzero" and s2 == "nonzero":
        return "nonzero"
    return "unknown"


def _pow_sign(s: str, exp_pos: int) -> str:
    assert exp_pos >= 1
    if exp_pos % 2 == 0:
        if s in ("pos", "neg", "nonzero"):
            return "pos"
        if s == "zero":
            return "zero"
        return "nonneg"
    return s


def _add_sign(s1: str, s2: str) -> str:
    if s1 == "zero":
        return s2
    if s2 == "zero":
        return s1
    if s1 == "pos" and s2 in ("pos", "nonneg"):
        return "pos"
    if s2 == "pos" and s1 in ("pos", "nonneg"):
        return "pos"
    if s1 == "neg" and s2 in ("neg", "nonpos"):
        return "neg"
    if s2 == "neg" and s1 in ("neg", "nonpos"):
        return "neg"
    if s1 == "nonneg" and s2 == "nonneg":
        return "nonneg"
    if s1 == "nonpos" and s2 == "nonpos":
        return "nonpos"
    return "unknown"


def _signs_can_cancel(s1: str, s2: str) -> bool:
    """Return True if adding two terms with signs ``s1, s2`` can suffer cancellation."""
    if s1 == "zero" or s2 == "zero":
        return False
    if s1 in ("pos", "nonneg") and s2 in ("pos", "nonneg"):
        return False
    if s1 in ("neg", "nonpos") and s2 in ("neg", "nonpos"):
        return False
    return True


def _monomial_sign(
    mono: Monomial,
    coeff: int,
    atoms: Sequence[_AtomDomainInfo],
) -> str:
    if coeff == 0:
        return "zero"
    cur = "pos" if coeff > 0 else "neg"
    for var_id, exp_pos in mono:
        vs = _pow_sign(_atom_sign(atoms[var_id]), exp_pos)
        cur = _mul_sign(cur, vs)
    return cur


def _poly_sign(
    poly: IntPoly,
    atoms: Sequence[_AtomDomainInfo],
    domain: MathDomain,
    tracker: _BudgetTracker | None = None,
) -> tuple[str, list[str]]:
    """Deduce the sign of ``poly`` under ``domain`` and return proof notes.

    Returns ``(sign, verified_notes)`` where ``sign in {"pos", "neg", "nonzero",
    "nonneg", "nonpos", "zero", "unknown"}``.
    """
    if poly.is_zero:
        return "zero", []
    if poly.is_const:
        return ("pos" if poly.const_value > 0 else "neg"), []

    notes: list[str] = []
    # 1. Direct term-by-term sign sum (handles a + b > 0 from a > 0, b > 0,
    #    as well as a^2 + 2ab + b^2 > 0, exp(x) + 1 > 0, etc.).
    term_signs = [_monomial_sign(m, c, atoms) for m, c in poly.terms]
    cur = term_signs[0]
    for s in term_signs[1:]:
        cur = _add_sign(cur, s)
    if cur in ("pos", "neg", "nonzero"):
        used_names = sorted(
            {name for v in poly.variables() if (name := atoms[v].name) is not None}
        )
        notes.append(f"sign({cur}) deduced from domain on {used_names}")
        return cur, notes

    # 2. Check explicit positive_sums / nonzero_sums declared by caller
    #    (e.g., a >= 0, b >= 0 with positive_sums=(("a", "b"),)).
    name_to_var = {a.name: a.var_id for a in atoms if a.name is not None}
    if len(poly.terms) >= 2 and poly.total_degree == 1:
        linear_coeffs: dict[int, int] = {}
        const_c = 0
        for m, c in poly.terms:
            if not m:
                const_c += c
            elif len(m) == 1 and m[0][1] == 1:
                linear_coeffs[m[0][0]] = c
        if const_c >= 0 and all(c > 0 for c in linear_coeffs.values()):
            for group in domain.positive_sums:
                if all(
                    n in name_to_var and name_to_var[n] in linear_coeffs for n in group
                ):
                    # Peel off c_min * sum(group) > 0; EVERY remaining residual
                    # term (c_i - c_min) * x_i (inside group) and c_j * x_j
                    # (outside group) must be provably nonnegative (>= 0).
                    group_ids = {name_to_var[n] for n in group}
                    c_min = min(linear_coeffs[vid] for vid in group_ids)
                    residual_ok = True
                    for vid, coeff_v in linear_coeffs.items():
                        rem_v = coeff_v - c_min if vid in group_ids else coeff_v
                        if rem_v > 0 and _atom_sign(atoms[vid]) not in (
                            "pos",
                            "nonneg",
                        ):
                            residual_ok = False
                            break
                    if residual_ok:
                        notes.append(f"positive_sum({' + '.join(group)})")
                        return "pos", notes
        if const_c == 0:
            # Check exact match with a nonzero_sum (up to common scalar factor).
            for group in domain.nonzero_sums:
                if len(group) == len(linear_coeffs) and all(
                    n in name_to_var and name_to_var[n] in linear_coeffs for n in group
                ):
                    vals = set(linear_coeffs.values())
                    if len(vals) == 1:
                        notes.append(f"nonzero_sum({' + '.join(group)})")
                        return "nonzero", notes

    # 3. Exact interval arithmetic when explicit lower/upper bounds are present.
    iv = _poly_interval(poly, atoms)
    if iv is not None:
        lo, lo_strict, hi, hi_strict = iv
        if lo is not None and (lo > 0 or (lo == 0 and lo_strict)):
            notes.append("interval lower bound > 0")
            return "pos", notes
        if hi is not None and (hi < 0 or (hi == 0 and hi_strict)):
            notes.append("interval upper bound < 0")
            return "neg", notes

    # 4. Factor-wise sign check (e.g., (a + b)^2 when positive_sum(("a", "b"))).
    if tracker is not None and poly.total_degree >= 2:
        sqf = _poly_squarefree_factors(poly, tracker)
        if len(sqf) > 1 or (len(sqf) == 1 and sqf[0][1] > 1):
            prod_sign = "pos" if _poly_int_content(poly) > 0 else "neg"
            fac_notes: list[str] = []
            for fac, mult in sqf:
                fs, fn = _poly_sign(fac, atoms, domain, tracker=None)
                prod_sign = _mul_sign(prod_sign, _pow_sign(fs, mult))
                fac_notes.extend(fn)
            if prod_sign in ("pos", "neg", "nonzero"):
                return prod_sign, fac_notes

    return cur, notes


def _poly_interval(
    poly: IntPoly,
    atoms: Sequence[_AtomDomainInfo],
) -> tuple[Fraction | None, bool, Fraction | None, bool] | None:
    """Conservative exact rational interval ``(lo, lo_strict, hi, hi_strict)``."""
    # Only evaluate if at least one variable has an explicit numeric bound.
    if not any(
        (assump := atoms[v].assumption) is not None
        and (assump.lower_bound is not None or assump.upper_bound is not None)
        for v in poly.variables()
    ):
        return None

    def _iv_add(
        a: tuple[Fraction | None, bool, Fraction | None, bool],
        b: tuple[Fraction | None, bool, Fraction | None, bool],
    ) -> tuple[Fraction | None, bool, Fraction | None, bool]:
        lo = None if (a[0] is None or b[0] is None) else a[0] + b[0]
        lo_s = (a[1] or b[1]) if lo is not None else False
        hi = None if (a[2] is None or b[2] is None) else a[2] + b[2]
        hi_s = (a[3] or b[3]) if hi is not None else False
        return (lo, lo_s, hi, hi_s)

    def _iv_mul_const(
        iv: tuple[Fraction | None, bool, Fraction | None, bool],
        c: int,
    ) -> tuple[Fraction | None, bool, Fraction | None, bool]:
        if c == 0:
            return (Fraction(0), False, Fraction(0), False)
        if c > 0:
            return (
                None if iv[0] is None else iv[0] * c,
                iv[1],
                None if iv[2] is None else iv[2] * c,
                iv[3],
            )
        return (
            None if iv[2] is None else iv[2] * c,
            iv[3],
            None if iv[0] is None else iv[0] * c,
            iv[1],
        )

    def _corner_mul(
        av: Fraction, a_s: bool, bv: Fraction, b_s: bool
    ) -> tuple[Fraction, bool]:
        # If one factor can attain exact 0 (closed endpoint at 0), then 0 * y == 0
        # is attainable for any y in the nonempty other interval, so the product
        # endpoint 0 is closed (strict=False) even if the other endpoint is open!
        if (av == 0 and not a_s) or (bv == 0 and not b_s):
            return (Fraction(0), False)
        return (av * bv, a_s or b_s)

    def _iv_mul_nonneg_bounded(
        a: tuple[Fraction | None, bool, Fraction | None, bool],
        b: tuple[Fraction | None, bool, Fraction | None, bool],
    ) -> tuple[Fraction | None, bool, Fraction | None, bool]:
        # Handle multiplicative identity / exact scalar intervals first so
        # degree-1 terms with negative lower bounds retain their exact bounds.
        if (
            a[0] is not None
            and a[2] is not None
            and a[0] == a[2]
            and not a[1]
            and not a[3]
        ):
            c = a[0]
            if c == 1:
                return b
            if c == 0:
                return (Fraction(0), False, Fraction(0), False)
            if c > 0:
                return (
                    None if b[0] is None else b[0] * c,
                    b[1],
                    None if b[2] is None else b[2] * c,
                    b[3],
                )
            return (
                None if b[2] is None else b[2] * c,
                b[3],
                None if b[0] is None else b[0] * c,
                b[1],
            )
        # Handle both bounded intervals and nonnegative half-lines cleanly.
        if (
            a[0] is not None
            and a[2] is not None
            and b[0] is not None
            and b[2] is not None
        ):
            corners = [
                _corner_mul(a[0], a[1], b[0], b[1]),
                _corner_mul(a[0], a[1], b[2], b[3]),
                _corner_mul(a[2], a[3], b[0], b[1]),
                _corner_mul(a[2], a[3], b[2], b[3]),
            ]
            min_v = min(v for v, _ in corners)
            max_v = max(v for v, _ in corners)
            min_s = all(s for v, s in corners if v == min_v)
            max_s = all(s for v, s in corners if v == max_v)
            return (min_v, min_s, max_v, max_s)
        if a[0] is not None and a[0] >= 0 and b[0] is not None and b[0] >= 0:
            lo, lo_s = _corner_mul(a[0], a[1], b[0], b[1])
            if a[2] is not None and b[2] is not None:
                hi, hi_s = _corner_mul(a[2], a[3], b[2], b[3])
            else:
                hi, hi_s = None, False
            return (lo, lo_s, hi, hi_s)
        return (None, False, None, False)

    total: tuple[Fraction | None, bool, Fraction | None, bool] = (
        Fraction(0),
        False,
        Fraction(0),
        False,
    )
    for m, c in poly.terms:
        term_iv: tuple[Fraction | None, bool, Fraction | None, bool] = (
            Fraction(1),
            False,
            Fraction(1),
            False,
        )
        for v, e in m:
            assump = atoms[v].assumption
            if assump is None:
                v_iv: tuple[Fraction | None, bool, Fraction | None, bool] = (
                    None,
                    False,
                    None,
                    False,
                )
            else:
                v_iv = (
                    assump.lower_bound,
                    assump.lower_strict,
                    assump.upper_bound,
                    assump.upper_strict,
                )
            for _ in range(e):
                term_iv = _iv_mul_nonneg_bounded(term_iv, v_iv)
        total = _iv_add(total, _iv_mul_const(term_iv, c))
    return total


def _is_provably_nonzero(
    poly: IntPoly,
    atoms: Sequence[_AtomDomainInfo],
    domain: MathDomain,
    tracker: _BudgetTracker,
) -> tuple[bool, list[str]]:
    if poly.is_zero:
        return False, []
    if poly.is_const:
        return True, []
    sign, notes = _poly_sign(poly, atoms, domain, tracker=tracker)
    if sign in ("pos", "neg", "nonzero"):
        return True, notes
    return False, []


# ---------------------------------------------------------------------------
# Stability & Cost Estimation on MathExpr
# ---------------------------------------------------------------------------


def _expr_sign(
    expr: MathExpr,
    domain: MathDomain,
    memo: dict[int, str] | None = None,
) -> str:
    """Memoized ``O(|DAG|)`` sign deduction for a :class:`MathExpr`."""
    cache = {} if memo is None else memo
    eid = id(expr)
    cached = cache.get(eid)
    if cached is not None:
        return cached
    if isinstance(expr, MathConst):
        if expr.value > 0:
            res = "pos"
        elif expr.value < 0:
            res = "neg"
        else:
            res = "zero"
    elif isinstance(expr, MathSymbol):
        assump = domain.assumption_for(expr.name)
        if assump is None:
            res = "unknown"
        elif assump.positive:
            res = "pos"
        elif assump.negative:
            res = "neg"
        elif assump.nonnegative:
            res = "nonneg"
        elif assump.nonpositive:
            res = "nonpos"
        elif assump.nonzero:
            res = "nonzero"
        else:
            res = "unknown"
    elif isinstance(expr, MathOpaque):
        res = "unknown"
    elif isinstance(expr, MathElem):
        res = "nonneg" if expr.op in ("exp", "sqrt") else "unknown"
    elif isinstance(expr, MathMul):
        cur = "pos" if expr.coeff > 0 else ("neg" if expr.coeff < 0 else "zero")
        for base, exp_val in expr.factors:
            bs = _expr_sign(base, domain, cache)
            ps = _pow_sign(bs, abs(exp_val))
            cur = _mul_sign(cur, ps)
        res = cur
    elif isinstance(expr, MathAdd):
        cur = "zero"
        for c, sub in expr.terms:
            cs = "pos" if c > 0 else ("neg" if c < 0 else "zero")
            ts = _mul_sign(cs, _expr_sign(sub, domain, cache))
            cur = _add_sign(cur, ts)
        res = cur
    else:
        res = "unknown"
    cache[eid] = res
    return res


def _estimate_math_cost(
    exprs: Sequence[MathExpr], domain: MathDomain
) -> MathCostEstimate:
    """Compute structural op/division counts and cancellation risk in ``O(|DAG|)``."""
    seen_ids: set[int] = set()
    sign_memo: dict[int, str] = {}
    ops = 0
    divisions = 0
    risk = 0

    def _visit(expr: MathExpr) -> None:
        nonlocal ops, divisions, risk
        eid = id(expr)
        if eid in seen_ids:
            return
        seen_ids.add(eid)
        if isinstance(expr, (MathConst, MathSymbol, MathOpaque)):
            return
        if isinstance(expr, MathAdd):
            term_signs: list[str] = []
            for c, sub in expr.terms:
                _visit(sub)
                cs = "pos" if c > 0 else ("neg" if c < 0 else "zero")
                term_signs.append(_mul_sign(cs, _expr_sign(sub, domain, sign_memo)))
            ops += max(1, len(expr.terms) - 1)
            if len(expr.terms) >= 2:
                # Count cancellation-prone mixed/unknown-sign additions.
                running = term_signs[0]
                for ts in term_signs[1:]:
                    if _signs_can_cancel(running, ts):
                        risk += 1
                    running = _add_sign(running, ts)
        elif isinstance(expr, MathMul):
            pos_count = 0
            neg_count = 0
            for base, exp_val in expr.factors:
                _visit(base)
                if exp_val > 0:
                    pos_count += exp_val
                else:
                    neg_count += -exp_val
            if neg_count > 0:
                divisions += 1
                ops += 1 + max(0, neg_count - 1)
            if pos_count > 1:
                ops += pos_count - 1
            if expr.coeff != 1:
                ops += 1
        elif isinstance(expr, MathElem):
            for arg in expr.args:
                _visit(arg)
            ops += 1

    for e in exprs:
        _visit(e)
    return MathCostEstimate(
        nodes=len(seen_ids), ops=ops, divisions=divisions, cancellation_risk=risk
    )


def _estimate_tensor_cost(
    nodes: Sequence[Node],
    root_exprs: Sequence[MathExpr],
    domain: MathDomain,
) -> MathCostEstimate:
    """Estimate cost of a TensorIR Program combining live node/op counts and cancellation risk."""
    live_ops = 0
    divisions = 0
    for node in nodes:
        if node.op in ("input", "constant", "broadcast"):
            continue
        live_ops += 1
        if node.op == "divide":
            divisions += 1
    expr_cost = _estimate_math_cost(root_exprs, domain)
    return MathCostEstimate(
        nodes=len(nodes),
        ops=live_ops,
        divisions=divisions,
        cancellation_risk=expr_cost.cancellation_risk,
    )


# ---------------------------------------------------------------------------
# TensorIR <-> MathIR Extraction
# ---------------------------------------------------------------------------


def _uniform_constant_fraction(node: Node) -> Fraction | None:
    """Return exact rational value if ``node`` is a uniform scalar or broadcast constant."""
    cur = node
    if cur.op == "broadcast" and len(cur.inputs) == 1:
        cur = cur.inputs[0]
    if cur.op != "constant" or cur.attrs.get("structure") is not None:
        return None
    if cur.spec.dtype not in REAL_FLOAT_DTYPES:
        return None
    ok, pair = uniform_constant_raw(cur)
    return Fraction(*pair) if ok else None


def _extract_program_to_math(
    program: Program,
    *,
    domain: MathDomain | None = None,
) -> tuple[dict[str, MathExpr], dict[str, Node]]:
    """Extract pure scalar/elementwise regions of ``program`` into MathIR.

    Non-elementwise ops, ``where``, ``stop_gradient``, and cross-shape/cross-dtype
    boundaries are wrapped as :class:`MathOpaque` atoms preserving their exact
    origin :class:`Node`.
    """
    eff_domain = MathDomain() if domain is None else domain
    opaque_nodes: dict[str, Node] = {}
    opaque_keys: dict[Node, str] = {}
    memo: dict[tuple[Node, tuple[Index, ...], str], MathExpr] = {}

    def _opaque_for(node: Node) -> MathOpaque:
        key = opaque_keys.get(node)
        if key is None:
            key = f"opaque_{len(opaque_keys)}"
            opaque_keys[node] = key
            opaque_nodes[key] = node
        return MathOpaque(key=key, node=node, spec=node.spec, op=node.op)

    def _extract(
        node: Node, target_indices: tuple[Index, ...], target_dtype: str
    ) -> MathExpr:
        cache_key = (node, target_indices, target_dtype)
        cached = memo.get(cache_key)
        if cached is not None:
            return cached

        # 1. Hard boundaries are NEVER crossed or dissolved.
        if node.op in BOUNDARY_OPS:
            res: MathExpr = _opaque_for(node)
            memo[cache_key] = res
            return res

        # 2. Uniform scalar/broadcast real constants become exact MathConst.
        const_val = _uniform_constant_fraction(node)
        if const_val is not None and node.spec.dtype == target_dtype:
            res = MathConst(const_val)
            memo[cache_key] = res
            return res

        # 3. Any dtype or shape mismatch forms an opaque boundary.
        if (
            node.spec.dtype != target_dtype
            or node.spec.indices != target_indices
            or node.spec.dtype not in REAL_FLOAT_DTYPES
        ):
            res = _opaque_for(node)
            memo[cache_key] = res
            return res

        # 4. Pure elementwise real ops.
        if node.op == "input":
            res = MathSymbol(node.attrs["name"], spec=node.spec)
        elif node.op == "add":
            coeffs = [Fraction(*pair) for pair in node.attrs["coefficients"]]
            terms = tuple(
                (c, _extract(child, target_indices, target_dtype))
                for c, child in zip(coeffs, node.inputs, strict=True)
            )
            res = MathAdd(terms)
        elif node.op == "multiply":
            left = _extract(node.inputs[0], target_indices, target_dtype)
            right = _extract(node.inputs[1], target_indices, target_dtype)
            res = MathMul(Fraction(1), ((left, 1), (right, 1)))
        elif node.op == "divide":
            num = _extract(node.inputs[0], target_indices, target_dtype)
            den = _extract(node.inputs[1], target_indices, target_dtype)
            res = MathMul(Fraction(1), ((num, 1), (den, -1)))
        elif node.op == "scaled_bilinear":
            # TensorIR AD emits scaled_bilinear(a, b, c, d, e, f) = (a*b - c*d)/(e*f)
            # for quotient derivatives. Extract as an exact rational expression so
            # post-AD simplification can cancel common factors when e*f != 0 is proved.
            ea, eb, ec, ed, ee, ef = (
                _extract(child, target_indices, target_dtype) for child in node.inputs
            )
            num_sb = MathAdd(
                (
                    (Fraction(1), MathMul(Fraction(1), ((ea, 1), (eb, 1)))),
                    (Fraction(-1), MathMul(Fraction(1), ((ec, 1), (ed, 1)))),
                )
            )
            den_sb = MathMul(Fraction(1), ((ee, 1), (ef, 1)))
            res = MathMul(Fraction(1), ((num_sb, 1), (den_sb, -1)))
        elif node.op in ELEMENTARY_UNARY_OPS:
            arg = _extract(node.inputs[0], target_indices, target_dtype)
            res = MathElem(node.op, (arg,))
        elif node.op in ELEMENTARY_BINARY_OPS:
            a0 = _extract(node.inputs[0], target_indices, target_dtype)
            a1 = _extract(node.inputs[1], target_indices, target_dtype)
            res = MathElem(node.op, (a0, a1))
        elif node.op == "power":
            pair = node.attrs["exponent"]
            exp_frac = Fraction(pair[0], pair[1])
            arg = _extract(node.inputs[0], target_indices, target_dtype)
            # TensorIR `power(x, n)` checks strictly `x > 0` even for integer n!
            # Only convert integer `power(x, n)` into algebraic `x**n` when x > 0
            # is provably guaranteed by the caller's domain assumptions.
            if exp_frac.denominator == 1 and _expr_sign(arg, eff_domain) == "pos":
                res = math_pow(arg, exp_frac.numerator)
            else:
                res = MathElem("power", (arg,), (("exponent", pair),))
        else:
            res = _opaque_for(node)

        memo[cache_key] = res
        return res

    extracted: dict[str, MathExpr] = {}
    for name, root in program.outputs.items():
        if root.spec.dtype in REAL_FLOAT_DTYPES:
            extracted[name] = _extract(root, root.spec.indices, root.spec.dtype)
        else:
            extracted[name] = _opaque_for(root)
    return extracted, opaque_nodes


# ---------------------------------------------------------------------------
# Conversion from MathExpr -> Exact RatFunc + Factorized Scale-Safe Lowering
# ---------------------------------------------------------------------------


class _AtomTable:
    """Deterministic registry mapping base MathExpr atoms to integer variable IDs."""

    def __init__(self, domain: MathDomain) -> None:
        self.domain = domain
        self._expr_to_id: dict[MathExpr, int] = {}
        self.atoms: list[_AtomDomainInfo] = []

    def intern(self, expr: MathExpr) -> int:
        existing = self._expr_to_id.get(expr)
        if existing is not None:
            return existing
        var_id = len(self.atoms)
        name = expr.name if isinstance(expr, MathSymbol) else None
        assump = self.domain.assumption_for(name) if name is not None else None
        self.atoms.append(
            _AtomDomainInfo(var_id=var_id, name=name, expr=expr, assumption=assump)
        )
        self._expr_to_id[expr] = var_id
        return var_id


def _expr_to_rat(
    expr: MathExpr,
    atom_table: _AtomTable,
    tracker: _BudgetTracker,
    evidence: _AlgebraEvidence,
    *,
    memo: dict[
        MathExpr,
        tuple[RatFunc, tuple[IntPoly, ...], tuple[IntPoly, ...], frozenset[int]],
    ],
) -> RatFunc:
    """Convert one :class:`MathExpr` into a reduced :class:`RatFunc` with shared DAG memoization."""
    cached = memo.get(expr)
    if cached is not None:
        rat, dens, cancels, fvars = cached
        evidence.original_denominators.extend(dens)
        evidence.cancelled_factors.extend(cancels)
        evidence.finite_var_ids.update(fvars)
        return rat

    tracker.step()
    local_ev = _AlgebraEvidence()
    if isinstance(expr, MathConst):
        f = expr.value
        res = RatFunc(
            _poly_const(f.numerator, tracker),
            _poly_const(f.denominator, tracker),
        )
    elif isinstance(expr, (MathSymbol, MathOpaque, MathElem)):
        vid = atom_table.intern(expr)
        res = RatFunc(_poly_var(vid), POLY_ONE)
    elif isinstance(expr, MathAdd):
        acc = RatFunc(POLY_ZERO, POLY_ONE)
        for coeff, sub in expr.terms:
            sub_r = _expr_to_rat(sub, atom_table, tracker, local_ev, memo=memo)
            scaled = _rat_scale(sub_r, coeff, tracker, local_ev)
            acc = _rat_add(acc, scaled, tracker, local_ev)
        res = acc
    elif isinstance(expr, MathMul):
        acc = RatFunc(
            _poly_const(expr.coeff.numerator, tracker),
            _poly_const(expr.coeff.denominator, tracker),
        )
        for base, exp_val in expr.factors:
            base_r = _expr_to_rat(base, atom_table, tracker, local_ev, memo=memo)
            pw = _rat_pow(base_r, exp_val, tracker, local_ev)
            acc = _rat_mul(acc, pw, tracker, local_ev)
        res = acc
    else:
        raise TypeError(f"unsupported MathExpr: {type(expr)!r}")

    dens_t = tuple(dict.fromkeys(local_ev.original_denominators))
    cancels_t = tuple(dict.fromkeys(local_ev.cancelled_factors))
    fvars_t = frozenset(local_ev.finite_var_ids)
    memo[expr] = (res, dens_t, cancels_t, fvars_t)
    evidence.original_denominators.extend(dens_t)
    evidence.cancelled_factors.extend(cancels_t)
    evidence.finite_var_ids.update(fvars_t)
    return res


def _verify_rational_soundness(
    rat: RatFunc,
    evidence: _AlgebraEvidence,
    atom_table: _AtomTable,
    domain: MathDomain,
    tracker: _BudgetTracker,
) -> tuple[bool, list[str], list[str]]:
    """Verify domain soundness for both original and candidate rational forms.

    Checks:
    1. Every variable whose terms cancelled in subtraction/addition is provably finite.
    2. Every original denominator polynomial is provably nonzero under ``domain``.
    3. Every cancelled common factor is provably nonzero under ``domain``.
    4. Every candidate denominator factor is provably nonzero under ``domain``.
    """
    verified: list[str] = []
    rejected: list[str] = []

    for vid in sorted(evidence.finite_var_ids):
        info = atom_table.atoms[vid]
        if not _atom_is_finite(info, domain):
            rejected.append(f"unproven_finite_operand:{info.name or f'atom_{vid}'}")
            return False, verified, rejected
        verified.append(f"finite({info.name or f'atom_{vid}'})")

    checked_polys: set[IntPoly] = set()
    to_check: list[tuple[str, IntPoly]] = []
    for d in evidence.original_denominators:
        to_check.append(("original_denominator", d))
    for g in evidence.cancelled_factors:
        to_check.append(("cancelled_factor", g))
    if not rat.den.is_const:
        _, den_prim = _poly_primitive(rat.den)
        to_check.append(("candidate_denominator", den_prim))

    for role, poly in to_check:
        if poly.is_const or poly in checked_polys:
            continue
        checked_polys.add(poly)
        ok, notes = _is_provably_nonzero(poly, atom_table.atoms, domain, tracker)
        if not ok:
            rejected.append(f"unproven_nonzero_{role}")
            return False, verified, rejected
        verified.extend(f"{role}:{n}" for n in notes)

    return True, verified, rejected


def _poly_to_math_expr(
    poly: IntPoly,
    atom_table: _AtomTable,
    tracker: _BudgetTracker,
) -> MathExpr:
    """Convert an :class:`IntPoly` into a compact, square-free factored :class:`MathExpr`."""
    if poly.is_zero:
        return MathConst(Fraction(0))
    if poly.is_const:
        return MathConst(Fraction(poly.const_value))

    content, prim = _poly_primitive(poly)

    def _raw_poly_expr(p: IntPoly) -> MathExpr:
        if p.is_const:
            return MathConst(Fraction(p.const_value))
        terms: list[tuple[Fraction, MathExpr]] = []
        for m, c in p.terms:
            if not m:
                terms.append((Fraction(c), MathConst(Fraction(1))))
            elif len(m) == 1 and m[0][1] == 1:
                terms.append((Fraction(c), atom_table.atoms[m[0][0]].expr))
            else:
                facs = tuple((atom_table.atoms[v].expr, e) for v, e in m)
                terms.append((Fraction(c), MathMul(Fraction(1), facs)))
        if len(terms) == 1:
            c0, e0 = terms[0]
            if c0 == 1:
                return e0
            return MathAdd(((c0, e0),))
        return MathAdd(tuple(terms))

    # Factor out monomials and repeated square-free factors (e.g., (a + b)^2, (a - b)^2).
    sqf = _poly_squarefree_factors(prim, tracker)
    if len(sqf) == 1 and sqf[0][1] == 1:
        core = _raw_poly_expr(sqf[0][0])
    else:
        facs = tuple((_raw_poly_expr(f), mult) for f, mult in sqf)
        core = MathMul(Fraction(1), facs)

    if content == 1:
        return core
    if isinstance(core, MathMul):
        return MathMul(core.coeff * content, core.factors)
    return MathAdd(((Fraction(content), core),))


def _rat_to_factored_math_expr(
    rat: RatFunc,
    den_factors: list[tuple[IntPoly, int]],
    atom_table: _AtomTable,
    tracker: _BudgetTracker,
) -> MathExpr:
    """Build a canonical factored :class:`MathExpr` from reduced ``rat`` and denominator factors."""
    if rat.num.is_zero:
        return MathConst(Fraction(0))

    num_content, num_prim = _poly_primitive(rat.num)
    den_content, _ = _poly_primitive(rat.den)
    scale = Fraction(num_content, den_content)

    num_factors = _poly_squarefree_factors(num_prim, tracker)

    mul_factors: list[tuple[MathExpr, int]] = []
    for f, mult in num_factors:
        mul_factors.append((_poly_to_math_expr(f, atom_table, tracker), mult))
    for d, mult in den_factors:
        mul_factors.append((_poly_to_math_expr(d, atom_table, tracker), -mult))

    if not mul_factors:
        return MathConst(scale)
    if len(mul_factors) == 1 and mul_factors[0][1] == 1:
        base = mul_factors[0][0]
        if scale == 1:
            return base
        return MathAdd(((scale, base),))
    return MathMul(scale, tuple(mul_factors))


# ---------------------------------------------------------------------------
# Joint Optimization of MathProgram
# ---------------------------------------------------------------------------


def _optimize_elementary_subexprs(
    expr: MathExpr,
    domain: MathDomain,
    policy: MathOptimizationPolicy,
    tracker: _BudgetTracker,
    applied_rules: list[MathRuleApplication],
    verified_assumptions: list[str],
    rejected_reasons: list[str],
    *,
    memo: dict[int, MathExpr] | None = None,
) -> MathExpr:
    """Recursively optimize arguments inside pure elementary calls in ``O(|DAG|)``."""
    cache = {} if memo is None else memo
    eid = id(expr)
    cached = cache.get(eid)
    if cached is not None:
        return cached
    tracker.step()
    if isinstance(expr, (MathConst, MathSymbol, MathOpaque)):
        res: MathExpr = expr
    elif isinstance(expr, MathAdd):
        new_terms = tuple(
            (
                c,
                _optimize_elementary_subexprs(
                    sub,
                    domain,
                    policy,
                    tracker,
                    applied_rules,
                    verified_assumptions,
                    rejected_reasons,
                    memo=cache,
                ),
            )
            for c, sub in expr.terms
        )
        res = (
            expr
            if all(nt[1] is ot[1] for nt, ot in zip(new_terms, expr.terms, strict=True))
            else MathAdd(new_terms)
        )
    elif isinstance(expr, MathMul):
        new_factors = tuple(
            (
                _optimize_elementary_subexprs(
                    base,
                    domain,
                    policy,
                    tracker,
                    applied_rules,
                    verified_assumptions,
                    rejected_reasons,
                    memo=cache,
                ),
                e,
            )
            for base, e in expr.factors
        )
        res = (
            expr
            if all(
                nf[0] is of[0] for nf, of in zip(new_factors, expr.factors, strict=True)
            )
            else MathMul(expr.coeff, new_factors)
        )
    elif isinstance(expr, MathElem):
        new_args: list[MathExpr] = []
        for idx, arg in enumerate(expr.args):
            opt_arg, _, _ = _simplify_math_expr_group(
                {f"{expr.op}_arg{idx}": arg},
                domain=domain,
                policy=policy,
                tracker=tracker,
                applied_rules=applied_rules,
                verified_assumptions=verified_assumptions,
                rejected_reasons=rejected_reasons,
            )
            new_args.append(opt_arg[f"{expr.op}_arg{idx}"])
        res = (
            expr
            if all(na is oa for na, oa in zip(new_args, expr.args, strict=True))
            else MathElem(expr.op, tuple(new_args), expr.attrs)
        )
    else:
        res = expr
    cache[eid] = res
    return res


def _simplify_math_expr_group(
    exprs: Mapping[str, MathExpr],
    *,
    domain: MathDomain,
    policy: MathOptimizationPolicy,
    tracker: _BudgetTracker,
    applied_rules: list[MathRuleApplication],
    verified_assumptions: list[str],
    rejected_reasons: list[str],
) -> tuple[
    dict[str, MathExpr],
    dict[str, tuple[RatFunc, list[tuple[IntPoly, int]]]],
    _AtomTable,
]:
    """Jointly simplify a group of same-shape/same-dtype MathExpr outputs.

    Returns ``(new_exprs, accepted_rats, atom_table)`` where ``accepted_rats``
    maps each accepted output name to its reduced ``(RatFunc, den_factors)``
    for shared-reciprocal scale-safe TensorIR lowering.
    """
    # Step 1: Simplify inside pure elementary arguments first (with shared DAG memo)
    # so e.g. exp(1 - (a - b)/(a + b)) simplifies its argument cleanly in O(|DAG|).
    elem_memo: dict[int, MathExpr] = {}
    prepped: dict[str, MathExpr] = {}
    for name, expr in exprs.items():
        prepped[name] = _optimize_elementary_subexprs(
            expr,
            domain,
            policy,
            tracker,
            applied_rules,
            verified_assumptions,
            rejected_reasons,
            memo=elem_memo,
        )

    atom_table = _AtomTable(domain)
    rat_results: dict[str, tuple[RatFunc, _AlgebraEvidence]] = {}
    known_den_basis: list[IntPoly] = []

    shared_memo: dict[
        MathExpr,
        tuple[RatFunc, tuple[IntPoly, ...], tuple[IntPoly, ...], frozenset[int]],
    ] = {}
    for name, expr in prepped.items():
        # Skip trivial atoms (constants, symbols, opaque boundaries).
        if isinstance(expr, (MathConst, MathSymbol, MathOpaque)):
            continue
        ev = _AlgebraEvidence()
        try:
            rat = _expr_to_rat(expr, atom_table, tracker, ev, memo=shared_memo)
        except ZeroDivisionError:
            rejected_reasons.append(f"{name}:identically_zero_denominator")
            continue
        rat_results[name] = (rat, ev)
        known_den_basis.extend(ev.original_denominators)

    # Step 2: Soundness-verify every output and compute refined denominator factors.
    verified_candidates: dict[
        str, tuple[RatFunc, list[tuple[IntPoly, int]], MathExpr]
    ] = {}
    all_den_factors: list[IntPoly] = list(known_den_basis)

    raw_sqf: dict[str, list[tuple[IntPoly, int]]] = {}
    for name, (rat, ev) in rat_results.items():
        ok, v_notes, r_notes = _verify_rational_soundness(
            rat, ev, atom_table, domain, tracker
        )
        if not ok:
            rejected_reasons.extend(f"{name}:{r}" for r in r_notes)
            continue
        verified_assumptions.extend(v_notes)
        den_sqf = _poly_squarefree_factors(rat.den, tracker)
        raw_sqf[name] = den_sqf
        for f, _ in den_sqf:
            all_den_factors.append(f)

    # Cross-output pairwise GCD refinement of denominator factors so shared
    # denominators across multiple outputs are discovered automatically.
    unique_basis: list[IntPoly] = []
    seen_basis: set[IntPoly] = set()
    for b in all_den_factors:
        _, bp = _poly_primitive(b)
        if not bp.is_const and bp not in seen_basis:
            seen_basis.add(bp)
            unique_basis.append(bp)
    pairwise_extras: list[IntPoly] = []
    for i in range(len(unique_basis)):
        for j in range(i + 1, len(unique_basis)):
            g = _poly_gcd(unique_basis[i], unique_basis[j], tracker)
            if not g.is_const:
                _, gp = _poly_primitive(g)
                if gp not in seen_basis:
                    seen_basis.add(gp)
                    pairwise_extras.append(gp)
    full_basis = unique_basis + pairwise_extras

    # Count denominator factor reuse across verified outputs.
    refined_dens: dict[str, list[tuple[IntPoly, int]]] = {}
    den_use_counts: dict[IntPoly, int] = defaultdict(int)
    for name, sqf in raw_sqf.items():
        ref = _refine_factor_list(sqf, full_basis, tracker)
        refined_dens[name] = ref
        for f, mult in ref:
            den_use_counts[f] += mult

    for name, den_facs in refined_dens.items():
        rat = rat_results[name][0]
        cand_expr = _rat_to_factored_math_expr(rat, den_facs, atom_table, tracker)
        verified_candidates[name] = (rat, den_facs, cand_expr)

    # Step 3: Stability & cost acceptance gate.
    # Never accept a rewrite that worsens an individual output's cancellation risk!
    final_exprs: dict[str, MathExpr] = dict(prepped)
    accepted_rats: dict[str, tuple[RatFunc, list[tuple[IntPoly, int]]]] = {}

    for name, (rat, den_facs, cand_expr) in verified_candidates.items():
        orig_expr = prepped[name]
        orig_cost = _estimate_math_cost((orig_expr,), domain)
        cand_cost = _estimate_math_cost((cand_expr,), domain)

        # Reject if cancellation risk increases.
        if cand_cost.cancellation_risk > orig_cost.cancellation_risk:
            rejected_reasons.append(f"{name}:higher_cancellation_risk")
            continue

        improves_stability = cand_cost.cancellation_risk < orig_cost.cancellation_risk
        improves_divs = cand_cost.divisions < orig_cost.divisions
        improves_ops = cand_cost.ops < orig_cost.ops
        shares_common_den = policy.share_reciprocals and any(
            den_use_counts[f] >= 2 for f, _ in den_facs
        )
        # Accept when cancellation risk improves, cost strictly improves, or
        # shared reciprocal factoring applies without worsening risk/ops.
        if (
            improves_stability
            or improves_divs
            or improves_ops
            or (
                shares_common_den
                and cand_cost.cancellation_risk <= orig_cost.cancellation_risk
                and cand_cost.ops <= orig_cost.ops + 2
            )
        ):
            final_exprs[name] = cand_expr
            accepted_rats[name] = (rat, den_facs)
            if improves_stability:
                applied_rules.append(
                    MathRuleApplication(
                        rule="rational_cancellation_elimination",
                        target=name,
                        detail=(
                            f"cancellation_risk {orig_cost.cancellation_risk} -> "
                            f"{cand_cost.cancellation_risk}"
                        ),
                    )
                )
            elif shares_common_den and len(den_facs) > 0:
                applied_rules.append(
                    MathRuleApplication(
                        rule="shared_reciprocal_canonicalization",
                        target=name,
                        detail=f"shared {len(den_facs)} denominator factor(s)",
                    )
                )
            else:
                applied_rules.append(
                    MathRuleApplication(
                        rule="rational_algebraic_simplification",
                        target=name,
                        detail=f"ops {orig_cost.ops} -> {cand_cost.ops}",
                    )
                )
        else:
            # Do not record a misleading rejection if an inner elementary
            # subexpression already improved this output.
            if prepped[name] == exprs[name]:
                rejected_reasons.append(f"{name}:no_cost_or_stability_improvement")

    return final_exprs, accepted_rats, atom_table


def optimize_math_program(
    math_program: MathProgram,
    *,
    policy: MathOptimizationPolicy | None = None,
    stage: str = "math",
) -> tuple[MathProgram, MathOptimizationReport]:
    """Optimize a :class:`MathProgram` directly under explicit policy and domain."""
    if not isinstance(math_program, MathProgram):
        raise TypeError("optimize_math_program requires a MathProgram")
    eff_policy = MathOptimizationPolicy.disabled() if policy is None else policy
    if not isinstance(eff_policy, MathOptimizationPolicy):
        raise TypeError("policy must be a MathOptimizationPolicy or None")

    started = time.perf_counter()
    domain = math_program.domain
    cache_id = math_optimization_cache_identity(eff_policy, domain)

    if not eff_policy.enabled:
        zero_cost = MathCostEstimate(nodes=0, ops=0, divisions=0, cancellation_risk=0)
        return math_program, MathOptimizationReport(
            changed=False,
            stage=stage,
            policy=eff_policy,
            domain=domain,
            cache_identity=cache_id,
            applied_rules=(),
            verified_assumptions=(),
            rejected_reasons=("policy_disabled",),
            fallback_reason="policy_disabled",
            cost_before=zero_cost,
            cost_after=zero_cost,
            compile_time_seconds=time.perf_counter() - started,
        )

    cost_before = _estimate_math_cost(tuple(math_program.outputs.values()), domain)

    if not eff_policy.allow_real_algebra:
        return math_program, MathOptimizationReport(
            changed=False,
            stage=stage,
            policy=eff_policy,
            domain=domain,
            cache_identity=cache_id,
            applied_rules=(),
            verified_assumptions=(),
            rejected_reasons=("real_algebra_disabled",),
            fallback_reason="real_algebra_disabled",
            cost_before=cost_before,
            cost_after=cost_before,
            compile_time_seconds=time.perf_counter() - started,
        )

    if cost_before.nodes > eff_policy.budget.max_region_nodes:
        reason = f"exceeded max_region_nodes ({eff_policy.budget.max_region_nodes})"
        return math_program, MathOptimizationReport(
            changed=False,
            stage=stage,
            policy=eff_policy,
            domain=domain,
            cache_identity=cache_id,
            applied_rules=(),
            verified_assumptions=(),
            rejected_reasons=(reason,),
            fallback_reason=reason,
            cost_before=cost_before,
            cost_after=cost_before,
            compile_time_seconds=time.perf_counter() - started,
        )

    tracker = _BudgetTracker(eff_policy.budget)
    applied_rules: list[MathRuleApplication] = []
    verified_assumptions: list[str] = []
    rejected_reasons: list[str] = []

    try:
        new_outputs, _, _ = _simplify_math_expr_group(
            math_program.outputs,
            domain=domain,
            policy=eff_policy,
            tracker=tracker,
            applied_rules=applied_rules,
            verified_assumptions=verified_assumptions,
            rejected_reasons=rejected_reasons,
        )
    except _BudgetExceeded as exc:
        return math_program, MathOptimizationReport(
            changed=False,
            stage=stage,
            policy=eff_policy,
            domain=domain,
            cache_identity=cache_id,
            applied_rules=(),
            verified_assumptions=tuple(dict.fromkeys(verified_assumptions)),
            rejected_reasons=(exc.reason,),
            fallback_reason=exc.reason,
            cost_before=cost_before,
            cost_after=cost_before,
            compile_time_seconds=time.perf_counter() - started,
        )

    changed = any(
        new_outputs[k] != math_program.outputs[k] for k in math_program.outputs
    )
    result_prog = (
        MathProgram(
            new_outputs,
            domain=domain,
            output_specs=math_program.output_specs or None,
        )
        if changed
        else math_program
    )
    cost_after = _estimate_math_cost(tuple(result_prog.outputs.values()), domain)
    report = MathOptimizationReport(
        changed=changed,
        stage=stage,
        policy=eff_policy,
        domain=domain,
        cache_identity=cache_id,
        applied_rules=tuple(applied_rules),
        verified_assumptions=tuple(dict.fromkeys(verified_assumptions)),
        rejected_reasons=tuple(dict.fromkeys(rejected_reasons)),
        fallback_reason=None,
        cost_before=cost_before,
        cost_after=cost_after,
        compile_time_seconds=time.perf_counter() - started,
    )
    return result_prog, report


# ---------------------------------------------------------------------------
# Scale-Safe Joint TensorIR Lowering for Simplified Rational Outputs
# ---------------------------------------------------------------------------


def _den_factor_interval_safe_for_reciprocal(
    den_factor: IntPoly,
    atom_table: _AtomTable,
    target_dtype: str,
) -> bool:
    """Return True if ``den_factor`` has an explicit bound safely away from 1/d overflow."""
    iv = _poly_interval(den_factor, atom_table.atoms)
    if iv is None:
        return False
    floor = Fraction(1, 10**300) if target_dtype == "float64" else Fraction(1, 10**30)
    lo, _, hi, _ = iv
    if lo is not None and lo >= floor:
        return True
    if hi is not None and hi <= -floor:
        return True
    return False


class _RationalRegionEmitter:
    """Shared-DAG, scale-safe TensorIR emitter for a same-spec group of rational outputs.

    Key numerical and structural properties:
    - Hoists a shared reciprocal ``inv_d = 1 / d`` only when ``share_reciprocals``
      is enabled, ``d`` is reused across outputs/powers, AND either (a) ``d`` is
      proven bounded away from subnormal reciprocal overflow, (b) the caller
      opts in via ``assume_reciprocal_safe=True``, or (c) at least one output
      already divides by ``d**k`` (``k >= 2``) with strictly lower numerator
      degree (so the output itself overflows mathematically whenever ``1 / d``
      would overflow). Pure degree-1 quotients (e.g., ``2*b/s`` and ``2*a/s``)
      use direct ``divide`` so subnormal scales like ``1e-315`` (FP64) and
      ``1e-40`` (FP32) stay finite.
    - Interleaves numerator factors and denominator factors when lowering higher
      powers so ``4 * b / s^3`` at ``1e120`` / ``1e-120`` and ``(a * b) / s^2``
      at ``1e160`` / ``1e-315`` avoid intermediate overflow or underflow.
    - Memoizes every emitted sub-expression so shared prefixes such as
      ``b * inv_s`` and ``(b * inv_s) * inv_s`` are computed once across primal
      and derivative outputs.
    """

    def __init__(
        self,
        *,
        atom_table: _AtomTable,
        symbol_nodes: Mapping[str, Node],
        opaque_nodes: Mapping[str, Node],
        target_indices: tuple[Index, ...],
        target_dtype: str,
        policy: MathOptimizationPolicy,
        den_total_uses: Mapping[IntPoly, int],
        hoistable_reciprocals: frozenset[IntPoly],
        tracker: _BudgetTracker,
    ) -> None:
        self.atom_table = atom_table
        self.symbol_nodes = symbol_nodes
        self.opaque_nodes = opaque_nodes
        self.target_indices = target_indices
        self.target_dtype = target_dtype
        self.policy = policy
        self.den_total_uses = den_total_uses
        self.hoistable_reciprocals = hoistable_reciprocals
        self.tracker = tracker

        self._const_cache: dict[Fraction, Node] = {}
        self._expr_cache: dict[int, Node] = {}
        self._poly_cache: dict[IntPoly, Node] = {}
        self._inv_cache: dict[IntPoly, Node] = {}
        self._mul_cache: dict[tuple[Node, Node], Node] = {}
        self._div_cache: dict[tuple[Node, Node], Node] = {}
        self._scale_cache: dict[tuple[Node, Fraction], Node] = {}

    def _const(self, val: Fraction) -> Node:
        cached = self._const_cache.get(val)
        if cached is not None:
            return cached
        c = constant(val, TensorSpec(dtype=self.target_dtype, role="constant"))
        if self.target_indices:
            c = broadcast(c, self.target_indices, ())
        self._const_cache[val] = c
        return c

    def _mul(self, a: Node, b: Node) -> Node:
        key = (a, b)
        cached = self._mul_cache.get(key)
        if cached is not None:
            return cached
        # Also check commutative reuse to maximize CSE across outputs.
        rev = self._mul_cache.get((b, a))
        if rev is not None:
            return rev
        node = multiply(a, b)
        self._mul_cache[key] = node
        return node

    def _div(self, a: Node, b: Node) -> Node:
        key = (a, b)
        cached = self._div_cache.get(key)
        if cached is not None:
            return cached
        node = divide(a, b)
        self._div_cache[key] = node
        return node

    def _scale(self, a: Node, coeff: Fraction) -> Node:
        if coeff == 1:
            return a
        key = (a, coeff)
        cached = self._scale_cache.get(key)
        if cached is not None:
            return cached
        node = add(a, coefficients=(coeff,))
        self._scale_cache[key] = node
        return node

    def emit_math_expr(self, expr: MathExpr) -> Node:
        eid = id(expr)
        cached = self._expr_cache.get(eid)
        if cached is not None:
            return cached
        if isinstance(expr, MathConst):
            out = self._const(expr.value)
        elif isinstance(expr, MathSymbol):
            out = self.symbol_nodes[expr.name]
        elif isinstance(expr, MathOpaque):
            out = self.opaque_nodes[expr.key]
        elif isinstance(expr, MathAdd):
            nodes = [self.emit_math_expr(sub) for _, sub in expr.terms]
            coeffs = [c for c, _ in expr.terms]
            out = add(*nodes, coefficients=coeffs)
        elif isinstance(expr, MathMul):
            out = _emit_math_mul(expr, self.emit_math_expr, self._const)
        elif isinstance(expr, MathElem):
            args = tuple(self.emit_math_expr(a) for a in expr.args)
            out = _emit_elementary(expr.op, args, dict(expr.attrs))
        else:
            raise TypeError(f"unsupported MathExpr: {type(expr)!r}")
        self._expr_cache[eid] = out
        return out

    def _emit_monomial(self, mono: Monomial) -> Node:
        if not mono:
            return self._const(Fraction(1))
        cur: Node | None = None
        for vid, exp_pos in mono:
            base = self.emit_math_expr(self.atom_table.atoms[vid].expr)
            pw = base
            for _ in range(exp_pos - 1):
                pw = self._mul(pw, base)
            cur = pw if cur is None else self._mul(cur, pw)
        assert cur is not None
        return cur

    def emit_poly(self, poly: IntPoly) -> Node:
        """Emit a primitive (or general) :class:`IntPoly` with memoized sharing."""
        if poly.is_zero:
            return self._const(Fraction(0))
        if poly.is_const:
            return self._const(Fraction(poly.const_value))
        cached = self._poly_cache.get(poly)
        if cached is not None:
            return cached

        content, prim = _poly_primitive(poly)
        if content != 1:
            base = self.emit_poly(prim)
            out = self._scale(base, Fraction(content))
            self._poly_cache[poly] = out
            return out

        sqf = _poly_squarefree_factors(prim, self.tracker)
        if len(sqf) > 1 or (len(sqf) == 1 and sqf[0][1] > 1):
            cur: Node | None = None
            for fac, mult in sqf:
                fn = self.emit_poly(fac)
                for _ in range(mult):
                    cur = fn if cur is None else self._mul(cur, fn)
            assert cur is not None
            self._poly_cache[poly] = cur
            return cur

        # Irreducible/square-free primitive polynomial: emit as linear combination of monomials.
        term_nodes: list[Node] = []
        term_coeffs: list[Fraction] = []
        for m, c in prim.terms:
            term_nodes.append(self._emit_monomial(m))
            term_coeffs.append(Fraction(c))
        if len(term_nodes) == 1:
            out = self._scale(term_nodes[0], term_coeffs[0])
        else:
            out = add(*term_nodes, coefficients=term_coeffs)
        self._poly_cache[poly] = out
        return out

    def _emit_inv_factor(self, den_factor: IntPoly) -> Node:
        cached = self._inv_cache.get(den_factor)
        if cached is not None:
            return cached
        den_node = self.emit_poly(den_factor)
        inv_node = self._div(self._const(Fraction(1)), den_node)
        self._inv_cache[den_factor] = inv_node
        return inv_node

    def emit_rational(
        self,
        rat: RatFunc,
        den_factors: list[tuple[IntPoly, int]],
    ) -> Node:
        """Emit reduced rational function ``rat`` with shared reciprocals and scale safety."""
        if rat.num.is_zero:
            return self._const(Fraction(0))

        num_content, num_prim = _poly_primitive(rat.num)
        den_content, _ = _poly_primitive(rat.den)
        scale = Fraction(num_content, den_content)
        if not math.isfinite(float(scale)):
            raise _BudgetExceeded("nonfinite_rational_scale")

        # Expand numerator into primitive factors (each emitted once and memoized).
        num_sqf = _poly_squarefree_factors(num_prim, self.tracker)
        num_factor_nodes: list[Node] = []
        for nf, mult in num_sqf:
            fn = self.emit_poly(nf)
            for _ in range(mult):
                num_factor_nodes.append(fn)

        # Expand denominator factors.
        den_flat: list[IntPoly] = []
        for df, mult in den_factors:
            for _ in range(mult):
                den_flat.append(df)

        if not den_flat:
            # Pure polynomial.
            if not num_factor_nodes:
                return self._const(scale)
            cur = num_factor_nodes[0]
            for fn in num_factor_nodes[1:]:
                cur = self._mul(cur, fn)
            return self._scale(cur, scale)

        # Degree-1 denominator that is NOT hoistable: emit direct divide(num, d)
        # so subnormal inputs (e.g., 1e-315 in FP64 or 1e-40 in FP32) never
        # overflow an intermediate 1 / d.
        if len(den_flat) == 1 and den_flat[0] not in self.hoistable_reciprocals:
            den_node = self.emit_poly(den_flat[0])
            if not num_factor_nodes:
                return self._div(self._const(scale), den_node)
            cur = num_factor_nodes[0]
            for fn in num_factor_nodes[1:]:
                cur = self._mul(cur, fn)
            quot = self._div(cur, den_node)
            return self._scale(quot, scale)

        # Shared or higher-power denominator:
        # Use shared inv_d = 1 / d only for factors in hoistable_reciprocals;
        # otherwise use direct scale-safe divisions (pairing fn / dn when possible).
        if self.policy.scale_safe_powers:
            cur_node: Node | None = None
            n_idx = 0
            d_idx = 0
            n_len = len(num_factor_nodes)
            d_len = len(den_flat)
            while n_idx < n_len or d_idx < d_len:
                if (
                    n_idx < n_len
                    and d_idx < d_len
                    and den_flat[d_idx] not in self.hoistable_reciprocals
                ):
                    # Pair fn / dn directly (e.g. (a / s) * (b / s)) so scale
                    # cancels without forming 1/s or overflowing a*b / s^2.
                    fn = num_factor_nodes[n_idx]
                    dn = self.emit_poly(den_flat[d_idx])
                    n_idx += 1
                    d_idx += 1
                    ratio = self._div(fn, dn)
                    cur_node = ratio if cur_node is None else self._mul(cur_node, ratio)
                    continue
                if n_idx < n_len:
                    fn = num_factor_nodes[n_idx]
                    n_idx += 1
                    cur_node = fn if cur_node is None else self._mul(cur_node, fn)
                if d_idx < d_len:
                    df = den_flat[d_idx]
                    d_idx += 1
                    if df in self.hoistable_reciprocals:
                        inv_d = self._emit_inv_factor(df)
                        cur_node = (
                            inv_d if cur_node is None else self._mul(cur_node, inv_d)
                        )
                    else:
                        dn = self.emit_poly(df)
                        cur_node = (
                            self._div(self._const(Fraction(1)), dn)
                            if cur_node is None
                            else self._div(cur_node, dn)
                        )
            assert cur_node is not None
            return self._scale(cur_node, scale)

        # Non-interleaved reciprocal power lowering (still shares hoistable inv_d).
        all_hoist = all(df in self.hoistable_reciprocals for df in den_flat)
        den_prod: Node | None = None
        for df in den_flat:
            if all_hoist:
                inv_d = self._emit_inv_factor(df)
                den_prod = inv_d if den_prod is None else self._mul(den_prod, inv_d)
            else:
                dn = self.emit_poly(df)
                den_prod = dn if den_prod is None else self._mul(den_prod, dn)
        assert den_prod is not None
        if not num_factor_nodes:
            res = (
                den_prod if all_hoist else self._div(self._const(Fraction(1)), den_prod)
            )
            return self._scale(res, scale)
        num_prod = num_factor_nodes[0]
        for fn in num_factor_nodes[1:]:
            num_prod = self._mul(num_prod, fn)
        res = (
            self._mul(num_prod, den_prod)
            if all_hoist
            else self._div(num_prod, den_prod)
        )
        return self._scale(res, scale)


# ---------------------------------------------------------------------------
# TensorIR Program Math Optimization Pass
# ---------------------------------------------------------------------------


def optimize_tensor_math(
    program: Program,
    *,
    domain: MathDomain | None = None,
    policy: MathOptimizationPolicy | None = None,
    stage: str = "math",
) -> tuple[Program, MathOptimizationReport]:
    """Optimize pure scalar/elementwise regions of a TensorIR :class:`Program`.

    Returns ``(optimized_program, report)``. When the policy is disabled,
    ``allow_real_algebra=False``, domain evidence is insufficient, or a
    compile-work budget is exceeded, the original graph equations are preserved
    untouched while attaching structured provenance and cache identity when a
    policy is explicitly supplied.
    """
    if not isinstance(program, Program):
        raise TypeError("optimize_tensor_math requires a TensorIR Program")
    eff_policy = MathOptimizationPolicy.disabled() if policy is None else policy
    eff_domain = MathDomain() if domain is None else domain
    if not isinstance(eff_policy, MathOptimizationPolicy):
        raise TypeError("policy must be a MathOptimizationPolicy or None")
    if not isinstance(eff_domain, MathDomain):
        raise TypeError("domain must be a MathDomain or None")

    started = time.perf_counter()
    cache_id = math_optimization_cache_identity(eff_policy, eff_domain)
    live_nodes = program.live_nodes

    def _quick_cost() -> MathCostEstimate:
        live_ops = 0
        divisions = 0
        for node in live_nodes:
            if node.op in ("input", "constant", "broadcast"):
                continue
            live_ops += 1
            if node.op == "divide":
                divisions += 1
        return MathCostEstimate(
            nodes=len(live_nodes),
            ops=live_ops,
            divisions=divisions,
            cancellation_risk=0,
        )

    def _finish_unchanged(
        reason: str, cost: MathCostEstimate | None = None
    ) -> tuple[Program, MathOptimizationReport]:
        c = _quick_cost() if cost is None else cost
        report = MathOptimizationReport(
            changed=False,
            stage=stage,
            policy=eff_policy,
            domain=eff_domain,
            cache_identity=cache_id,
            applied_rules=(),
            verified_assumptions=(),
            rejected_reasons=(reason,),
            fallback_reason=reason,
            cost_before=c,
            cost_after=c,
            compile_time_seconds=time.perf_counter() - started,
        )
        tagged = _attach_math_provenance(program, report)
        return tagged, report

    # Fast-path guards BEFORE any extraction or expression-level analysis so
    # disabled or oversized graphs never pay extraction/traversal overhead.
    if not eff_policy.enabled:
        return _finish_unchanged("policy_disabled")

    if not eff_policy.allow_real_algebra:
        return _finish_unchanged("real_algebra_disabled")

    # Preserve explicit mixed-precision execution contracts untouched.
    if program.provenance.get("precision_execution") is not None:
        return _finish_unchanged("precision_execution_preserved")

    if len(live_nodes) > eff_policy.budget.max_region_nodes:
        return _finish_unchanged(
            f"exceeded max_region_nodes ({eff_policy.budget.max_region_nodes})"
        )

    extracted, opaque_nodes = _extract_program_to_math(program, domain=eff_domain)
    cost_before = _estimate_tensor_cost(
        live_nodes, tuple(extracted.values()), eff_domain
    )

    # Group real floating-point outputs by (indices, dtype) so each group shares
    # common reciprocals and intermediate factors cleanly.
    groups: dict[tuple[tuple[Index, ...], str], dict[str, MathExpr]] = defaultdict(dict)
    symbol_nodes_by_group: dict[tuple[tuple[Index, ...], str], dict[str, Node]] = (
        defaultdict(dict)
    )
    for node in live_nodes:
        if node.op == "input" and node.spec.dtype in REAL_FLOAT_DTYPES:
            symbol_nodes_by_group[(node.spec.indices, node.spec.dtype)][
                node.attrs["name"]
            ] = node

    for name, root in program.outputs.items():
        if root.spec.dtype in REAL_FLOAT_DTYPES:
            groups[(root.spec.indices, root.spec.dtype)][name] = extracted[name]

    tracker = _BudgetTracker(eff_policy.budget)
    applied_rules: list[MathRuleApplication] = []
    verified_assumptions: list[str] = []
    rejected_reasons: list[str] = []
    new_outputs: dict[str, Node] = dict(program.outputs)
    any_changed = False

    try:
        for (target_indices, target_dtype), group_exprs in groups.items():
            opt_exprs, accepted_rats, atom_table = _simplify_math_expr_group(
                group_exprs,
                domain=eff_domain,
                policy=eff_policy,
                tracker=tracker,
                applied_rules=applied_rules,
                verified_assumptions=verified_assumptions,
                rejected_reasons=rejected_reasons,
            )
            if not accepted_rats and all(
                opt_exprs[k] == group_exprs[k] for k in group_exprs
            ):
                continue

            # Count total denominator factor occurrences and identify factors
            # that are provably safe to hoist as shared inv_d = 1 / d without
            # introducing subnormal reciprocal overflow.
            den_total_uses: dict[IntPoly, int] = defaultdict(int)
            den_has_neg_scaling_higher_power: set[IntPoly] = set()
            for _, (rat, den_facs) in accepted_rats.items():
                total_den_deg = sum(df.total_degree * mult for df, mult in den_facs)
                num_deg = rat.num.total_degree
                for df, mult in den_facs:
                    den_total_uses[df] += mult
                    if mult >= 2 and num_deg < total_den_deg:
                        den_has_neg_scaling_higher_power.add(df)

            hoistable: set[IntPoly] = set()
            if eff_policy.share_reciprocals:
                for df, total_uses in den_total_uses.items():
                    if total_uses < 2:
                        continue
                    if (
                        eff_policy.assume_reciprocal_safe
                        or df in den_has_neg_scaling_higher_power
                        or _den_factor_interval_safe_for_reciprocal(
                            df, atom_table, target_dtype
                        )
                    ):
                        hoistable.add(df)

            emitter = _RationalRegionEmitter(
                atom_table=atom_table,
                symbol_nodes=symbol_nodes_by_group[(target_indices, target_dtype)],
                opaque_nodes=opaque_nodes,
                target_indices=target_indices,
                target_dtype=target_dtype,
                policy=eff_policy,
                den_total_uses=den_total_uses,
                hoistable_reciprocals=frozenset(hoistable),
                tracker=tracker,
            )

            for name in group_exprs:
                if name in accepted_rats:
                    rat, den_facs = accepted_rats[name]
                    new_outputs[name] = emitter.emit_rational(rat, den_facs)
                    any_changed = True
                elif opt_exprs[name] != group_exprs[name]:
                    new_outputs[name] = emitter.emit_math_expr(opt_exprs[name])
                    any_changed = True
    except _BudgetExceeded as exc:
        report = MathOptimizationReport(
            changed=False,
            stage=stage,
            policy=eff_policy,
            domain=eff_domain,
            cache_identity=cache_id,
            applied_rules=(),
            verified_assumptions=tuple(dict.fromkeys(verified_assumptions)),
            rejected_reasons=(exc.reason,),
            fallback_reason=exc.reason,
            cost_before=cost_before,
            cost_after=cost_before,
            compile_time_seconds=time.perf_counter() - started,
        )
        return _attach_math_provenance(program, report), report

    if any_changed:
        # Preserve original program.definitions plus any original input nodes
        # that algebraic simplification eliminated from live outputs so
        # downstream AD (linearize/transpose_program) can still differentiate
        # w.r.t. eliminated inputs (producing exact structural zeros).
        orig_inputs = tuple(n for n in program.nodes if n.op == "input")
        preserved_defs = tuple(dict.fromkeys((*program.definitions, *orig_inputs)))
        candidate_prog = Program(
            new_outputs, definitions=preserved_defs, provenance=program.provenance
        )
    else:
        candidate_prog = program
    after_extracted, _ = _extract_program_to_math(candidate_prog, domain=eff_domain)
    cost_after = _estimate_tensor_cost(
        candidate_prog.live_nodes, tuple(after_extracted.values()), eff_domain
    )
    changed = candidate_prog.logical_hash != program.logical_hash or (
        len(candidate_prog.live_nodes) != len(program.live_nodes)
    )
    report = MathOptimizationReport(
        changed=changed,
        stage=stage,
        policy=eff_policy,
        domain=eff_domain,
        cache_identity=cache_id,
        applied_rules=tuple(applied_rules),
        verified_assumptions=tuple(dict.fromkeys(verified_assumptions)),
        rejected_reasons=tuple(dict.fromkeys(rejected_reasons)),
        fallback_reason=None,
        cost_before=cost_before,
        cost_after=cost_after,
        compile_time_seconds=time.perf_counter() - started,
    )
    return _attach_math_provenance(candidate_prog, report), report


def _attach_math_provenance(
    program: Program,
    report: MathOptimizationReport,
) -> Program:
    """Attach structured ``math_optimization`` provenance onto ``program``."""
    prov = program.provenance
    existing = prov.get("math_optimization")
    stages: dict[str, typing.Any] = {}
    if isinstance(existing, Mapping) and isinstance(existing.get("stages"), Mapping):
        stages = dict(existing["stages"])
    stages[report.stage] = report.to_payload()
    prov["math_optimization"] = {
        "schema": MATH_IR_SCHEMA,
        "cache_identity": report.cache_identity,
        "policy": report.policy.to_payload(),
        "domain": report.domain.to_payload(),
        "stages": stages,
    }
    return Program(program.outputs, definitions=program.definitions, provenance=prov)


# ---------------------------------------------------------------------------
# High-Level Pre-AD + TensorIR AD + Joint Post-AD Orchestration Helper
# ---------------------------------------------------------------------------


def _substitute_inputs_with_constants(
    program: Program,
    substitutions: Mapping[str, int | Fraction],
) -> Program:
    """Specialize named TensorIR inputs to exact uniform scalar/broadcast constants."""
    from .ir import _infer

    replacements: dict[Node, Node] = {}
    for node in program.nodes:
        if node.op == "input" and node.attrs["name"] in substitutions:
            val = _exact_fraction(substitutions[node.attrs["name"]])
            c = constant(val, TensorSpec(dtype=node.spec.dtype, role="constant"))
            replacements[node] = (
                broadcast(c, node.spec.indices, ()) if node.spec.indices else c
            )
            continue
        new_inputs = tuple(replacements[child] for child in node.inputs)
        if new_inputs != node.inputs:
            spec = _infer(node.op, new_inputs, node.attrs, node.spec)
            replacements[node] = Node(node.op, new_inputs, spec, node.attributes)
        else:
            replacements[node] = node
    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    # Retain original non-substituted input definitions so higher-order AD can
    # still differentiate w.r.t. inputs whose first derivative simplified to 0.
    preserved_defs = tuple(
        dict.fromkeys(
            replacements[n]
            for n in (
                *program.definitions,
                *(nd for nd in program.nodes if nd.op == "input"),
            )
            if not (n.op == "input" and n.attrs["name"] in substitutions)
        )
    )
    return Program(outputs, definitions=preserved_defs, provenance=program.provenance)


def _merge_programs(programs: Mapping[str, tuple[Program, str]]) -> Program:
    """Combine named outputs from multiple TensorIR programs sharing input names.

    ``programs`` maps ``merged_output_name -> (source_program, source_output_name)``.
    Shared inputs with the same name and compatible specs are unified to a single
    :class:`Node` instance so joint CSE and math optimization see one unified DAG.
    """
    from .ir import _infer

    canonical_inputs: dict[str, Node] = {}
    outputs: dict[str, Node] = {}

    for out_name, (src_prog, src_out_name) in programs.items():
        remap: dict[Node, Node] = {}
        for node in src_prog.nodes:
            if node.op == "input":
                name = node.attrs["name"]
                existing = canonical_inputs.get(name)
                if existing is None:
                    canonical_inputs[name] = node
                    remap[node] = node
                else:
                    remap[node] = existing
                continue
            new_inputs = tuple(remap[child] for child in node.inputs)
            if new_inputs != node.inputs:
                spec = _infer(node.op, new_inputs, node.attrs, node.spec)
                remap[node] = Node(node.op, new_inputs, spec, node.attributes)
            else:
                remap[node] = node
        outputs[out_name] = remap[src_prog.outputs[src_out_name]]
    return Program(outputs)


def differentiate_with_math_opt(
    program: Program,
    *,
    output: str,
    wrt: Sequence[str],
    order: int = 1,
    mode: str = "vjp",
    domain: MathDomain | None = None,
    policy: MathOptimizationPolicy | None = None,
    include_primal: bool = True,
) -> tuple[Program, dict[str, MathOptimizationReport]]:
    """Build a joint primal + derivative TensorIR :class:`Program` with pre/post-AD math opt.

    Reuses TensorIR's :func:`~generative_compiler.tensor.ad_program.linearize`
    and :func:`~generative_compiler.tensor.ad_program.transpose_program` directly:
    - Order 1: ``mode="vjp"`` uses :func:`transpose_program`; ``mode="jvp"`` uses
      :func:`linearize` per variable.
    - Order 2: computes first derivatives via ``mode`` and second derivatives by
      applying :func:`linearize` (forward-over-reverse or forward-over-forward)
      to each first derivative, yielding all upper-triangular second partials
      ``d2_{output}_d{x}_d{y}``.

    Returns ``(joint_program, reports)`` where ``reports`` contains ``"pre_ad"``
    and ``"post_ad"`` :class:`MathOptimizationReport` entries.
    """
    from .ad_program import linearize, transpose_program

    if order not in (1, 2):
        raise ValueError("differentiate_with_math_opt supports order 1 or 2")
    if mode not in ("vjp", "jvp"):
        raise ValueError("mode must be 'vjp' or 'jvp'")
    if output not in program.outputs:
        raise ValueError(f"unknown output {output!r}")
    wrt_tuple = tuple(wrt)
    if not wrt_tuple:
        raise ValueError("wrt must contain at least one input name")

    eff_policy = MathOptimizationPolicy.disabled() if policy is None else policy
    eff_domain = MathDomain() if domain is None else domain

    # 1. Pre-AD optimization (opt-in and independently switchable).
    pre_policy = replace(
        eff_policy,
        enabled=eff_policy.enabled and eff_policy.pre_ad,
    )
    primal, pre_report = optimize_tensor_math(
        program, domain=eff_domain, policy=pre_policy, stage="pre_ad"
    )

    pieces: dict[str, tuple[Program, str]] = {}
    if include_primal:
        pieces[output] = (primal, output)

    # 2. First derivatives via TensorIR AD.
    first_deriv_progs: dict[str, tuple[Program, str]] = {}
    if mode == "vjp":
        vjp_res = transpose_program(primal, (output,), inputs=wrt_tuple)
        vjp_unit = _substitute_inputs_with_constants(
            vjp_res.program, {f"bar_{output}": 1}
        )
        for name in wrt_tuple:
            d_key = f"d_{output}_d_{name}"
            pieces[d_key] = (vjp_unit, f"bar_{name}")
            first_deriv_progs[name] = (vjp_unit, f"bar_{name}")
    else:
        for name in wrt_tuple:
            jvp_res = linearize(primal, (name,), outputs=(output,))
            jvp_unit = _substitute_inputs_with_constants(
                jvp_res.program, {f"d_{name}": 1}
            )
            d_key = f"d_{output}_d_{name}"
            pieces[d_key] = (jvp_unit, f"d_{output}")
            first_deriv_progs[name] = (jvp_unit, f"d_{output}")

    # 3. Second derivatives via forward-mode linearize over first derivatives.
    if order == 2:
        for i, name_i in enumerate(wrt_tuple):
            first_prog, first_out = first_deriv_progs[name_i]
            for name_j in wrt_tuple[i:]:
                jvp2_res = linearize(first_prog, (name_j,), outputs=(first_out,))
                jvp2_unit = _substitute_inputs_with_constants(
                    jvp2_res.program, {f"d_{name_j}": 1}
                )
                d2_key = f"d2_{output}_d_{name_i}_d_{name_j}"
                pieces[d2_key] = (jvp2_unit, f"d_{first_out}")

    joint_raw = _merge_programs(pieces)

    # 4. Joint post-AD optimization (opt-in and independently switchable).
    post_policy = replace(
        eff_policy,
        enabled=eff_policy.enabled and eff_policy.post_ad,
    )
    joint_opt, post_report = optimize_tensor_math(
        joint_raw, domain=eff_domain, policy=post_policy, stage="post_ad"
    )

    # Record the full caller policy + both pre_ad & post_ad reports in provenance.
    full_cache_id = math_optimization_cache_identity(eff_policy, eff_domain)
    prov = joint_opt.provenance
    prov["math_optimization"] = {
        "schema": MATH_IR_SCHEMA,
        "cache_identity": full_cache_id,
        "policy": eff_policy.to_payload(),
        "domain": eff_domain.to_payload(),
        "stages": {
            "pre_ad": pre_report.to_payload(),
            "post_ad": post_report.to_payload(),
        },
        "pre_post_ad_raw_live_nodes": len(joint_raw.live_nodes),
    }
    final_prog = Program(
        joint_opt.outputs, definitions=joint_opt.definitions, provenance=prov
    )
    return final_prog, {"pre_ad": pre_report, "post_ad": post_report}
